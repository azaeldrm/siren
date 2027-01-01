// SPDX-License-Identifier: MIT

//! Per-stage and per-block NPU vs CPU diagnostic runner for Kokoro.
//!
//! Never logs spoken text or phonemes — only sentence indices, counts, stage
//! names, numerical error statistics, and pass/fail flags.

use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;

use siren_core::package::load_package;
use siren_core::sentences::split_sentences_for_language;
use siren_core::split::{split_text_by, split_text_once};
use siren_core::wav::{float_to_pcm16, write_pcm16_wav_file};
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::stft::StftPlan;
use siren_hexagon::{
    DEFAULT_NPU_CALL_TIMEOUT, NpuOwner, acquire_global_npu_owner,
    set_global_test_disable_auto_dcache,
};

use crate::NpuDiagConfig;

use super::decoder;
use super::family::{
    KOKORO_DEFAULT_SEED, KOKORO_PIECE_MAX_FRAMES, KOKORO_PIECE_MAX_PHONEMES, KokoroTextFrontend,
    classify_package_voices, has_spoken_phoneme, load_external_voices,
};
use super::npu::NpuStageRunner;
use super::runner::KokoroStageRunner;
use super::stages;
use super::weights::{
    KOKORO_HOP, KOKORO_N_FFT, KOKORO_STFT_CHANNELS, KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM,
    KokoroWeights,
};

struct CompareStats {
    len: usize,
    max_abs_err: f64,
    rmse: f64,
    corr: f64,
    non_finite: usize,
    frame_diff: isize,
}

fn compare_tensors(got: &[f32], reference: &[f32], frame_diff: isize) -> CompareStats {
    let n = got.len().min(reference.len());
    let mut non_finite = 0usize;
    for &v in got {
        if !v.is_finite() {
            non_finite += 1;
        }
    }
    for &v in reference {
        if !v.is_finite() {
            non_finite += 1;
        }
    }
    if n == 0 {
        return CompareStats {
            len: 0,
            max_abs_err: 0.0,
            rmse: 0.0,
            corr: if got.is_empty() && reference.is_empty() {
                1.0
            } else {
                0.0
            },
            non_finite,
            frame_diff,
        };
    }

    let mut max_err = 0.0f64;
    let mut sq_sum = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut finite_n = 0usize;

    for (&g, &r) in got.iter().zip(reference.iter()).take(n) {
        if !g.is_finite() || !r.is_finite() {
            continue;
        }
        let gd = g as f64;
        let rd = r as f64;
        let diff = (gd - rd).abs();
        if diff > max_err {
            max_err = diff;
        }
        sq_sum += diff * diff;
        sum_g += gd;
        sum_r += rd;
        finite_n += 1;
    }

    if finite_n == 0 {
        return CompareStats {
            len: n,
            max_abs_err: f64::NAN,
            rmse: f64::NAN,
            corr: 0.0,
            non_finite,
            frame_diff,
        };
    }

    let mean_g = sum_g / finite_n as f64;
    let mean_r = sum_r / finite_n as f64;
    let mut cov = 0.0f64;
    let mut var_g = 0.0f64;
    let mut var_r = 0.0f64;
    for (&g, &r) in got.iter().zip(reference.iter()).take(n) {
        if !g.is_finite() || !r.is_finite() {
            continue;
        }
        let dg = (g as f64) - mean_g;
        let dr = (r as f64) - mean_r;
        cov += dg * dr;
        var_g += dg * dg;
        var_r += dr * dr;
    }
    let rmse = (sq_sum / finite_n as f64).sqrt();
    let denom = (var_g.max(0.0) * var_r.max(0.0)).sqrt();
    let corr = if denom <= 1e-24 {
        if max_err <= 1e-6 { 1.0 } else { 0.0 }
    } else {
        (cov / denom).clamp(-1.0, 1.0)
    };

    CompareStats {
        len: n,
        max_abs_err: max_err,
        rmse,
        corr,
        non_finite,
        frame_diff,
    }
}

/// Compares time-major STFT `har` `[T_har, 22]` on its magnitude channels `ch in 0..11`
/// (phase channels `11..22` integrate tiny F0 differences over multi-second sentences).
fn compare_har_mag(got: &[f32], reference: &[f32], frame_diff: isize) -> CompareStats {
    let half = KOKORO_STFT_CHANNELS / 2;
    let n = got.len().min(reference.len());
    let mut mag_got = Vec::with_capacity(n / 2 + 1);
    let mut mag_ref = Vec::with_capacity(n / 2 + 1);
    for (i, (&g, &r)) in got.iter().zip(reference.iter()).take(n).enumerate() {
        if i % KOKORO_STFT_CHANNELS < half {
            mag_got.push(g);
            mag_ref.push(r);
        }
    }
    let mut stats = compare_tensors(&mag_got, &mag_ref, frame_diff);
    // Still report any non-finite value across all 22 channels (mag + phase).
    stats.non_finite = got.iter().filter(|v| !v.is_finite()).count()
        + reference.iter().filter(|v| !v.is_finite()).count();
    stats
}

fn fmt_f64_json(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".to_string()
    }
}

#[derive(Default)]
struct DiagTracker {
    all_ok: bool,
    failed_count: usize,
    first_failure: Option<String>,
    records: Vec<String>,
}

impl DiagTracker {
    fn new() -> Self {
        Self {
            all_ok: true,
            failed_count: 0,
            first_failure: None,
            records: Vec::new(),
        }
    }

    fn emit(&mut self, sent: usize, mode: &str, stage: &str, stats: &CompareStats, ok: bool) {
        let line = format!(
            "{{\"sent\":{sent},\"mode\":\"{mode}\",\"stage\":\"{stage}\",\"len\":{},\"max_abs_err\":{},\"rmse\":{},\"corr\":{},\"non_finite\":{},\"frame_diff\":{},\"ok\":{ok}}}",
            stats.len,
            fmt_f64_json(stats.max_abs_err),
            fmt_f64_json(stats.rmse),
            fmt_f64_json(stats.corr),
            stats.non_finite,
            stats.frame_diff,
        );
        println!("{line}");
        let _ = io::stdout().flush();
        self.records.push(line);
        if !ok {
            self.all_ok = false;
            self.failed_count += 1;
            if self.first_failure.is_none() {
                self.first_failure = Some(format!("sent={sent} mode={mode} stage={stage}"));
            }
        }
    }
}

fn open_diag_owner(cfg: &NpuDiagConfig) -> SirenResult<Arc<NpuOwner>> {
    if cfg.use_host_sim {
        #[cfg(all(unix, not(target_os = "android")))]
        {
            let transport = match cfg.dsp_lib_dir.as_deref() {
                Some(dir) => siren_hexagon::HostSimTransport::open(dir),
                None => siren_hexagon::HostSimTransport::open_default(),
            }?;
            let owner = Arc::new(NpuOwner::new(
                Box::new(transport),
                std::time::Duration::from_secs(600),
            )?);
            owner.init_dsp_once()?;
            if cfg.test_no_dsp_dcache {
                owner.set_test_disable_auto_dcache(true);
            }
            Ok(owner)
        }
        #[cfg(not(all(unix, not(target_os = "android"))))]
        {
            let _ = cfg;
            Err(SirenError::model_invalid(
                "npu-diag: --sim is not supported on this platform",
            ))
        }
    } else {
        if cfg.test_no_dsp_dcache {
            set_global_test_disable_auto_dcache(true);
        }
        let owner = acquire_global_npu_owner(cfg.dsp_lib_dir.as_deref(), DEFAULT_NPU_CALL_TIMEOUT)?;
        if cfg.test_no_dsp_dcache {
            owner.set_test_disable_auto_dcache(true);
        }
        Ok(owner)
    }
}

fn check_stage_ok(stage: &str, mode: &str, stats: &CompareStats) -> bool {
    if stats.non_finite > 0 || !stats.max_abs_err.is_finite() || !stats.rmse.is_finite() {
        return false;
    }
    match stage {
        "prosody_dur" => stats.frame_diff == 0 && stats.max_abs_err <= 1.0,
        "f0" | "n" => stats.frame_diff == 0 && stats.corr >= 0.99,
        "har" => stats.frame_diff == 0 && stats.corr >= 0.98,
        "audio" => {
            if mode == "teacher_forced" {
                stats.frame_diff == 0 && stats.corr >= 0.98
            } else {
                stats.frame_diff == 0 && stats.corr >= 0.95
            }
        }
        "dec_encode" | "dec_decode_0" | "dec_decode_1" | "dec_decode_2" | "dec_decode_3"
        | "dec_ups_0" | "dec_res_0_2" | "dec_ups_1" | "dec_res_3_5" | "dec_spec"
        | "dec_spec_batch" => stats.frame_diff == 0 && stats.corr >= 0.98,
        _ => stats.frame_diff == 0 && stats.corr >= 0.99,
    }
}

fn dump_sentence_wavs(
    dump_dir: &Path,
    sent_idx: usize,
    sample_rate: i32,
    cpu_audio: &[f32],
    npu_audio: &[f32],
) -> SirenResult<()> {
    fs::create_dir_all(dump_dir)
        .map_err(|e| SirenError::internal(format!("npu-diag: failed to create dump dir: {e}")))?;
    let cpu_pcm: Vec<i16> = cpu_audio.iter().map(|&s| float_to_pcm16(s)).collect();
    let npu_pcm: Vec<i16> = npu_audio.iter().map(|&s| float_to_pcm16(s)).collect();
    write_pcm16_wav_file(
        &dump_dir.join(format!("cpu_sent_{sent_idx}.wav")),
        &cpu_pcm,
        sample_rate,
    )?;
    write_pcm16_wav_file(
        &dump_dir.join(format!("npu_chained_sent_{sent_idx}.wav")),
        &npu_pcm,
        sample_rate,
    )?;
    Ok(())
}

/// Runs per-stage and per-block NPU vs CPU diagnostics for Kokoro.
pub(crate) fn run_npu_diag(cfg: &NpuDiagConfig) -> SirenResult<bool> {
    let package = load_package(&cfg.model_dir)?;
    let model_file = package.find_file("model").ok_or_else(|| {
        SirenError::model_invalid("kokoro: package is missing required file 'model'")
    })?;
    let voice_id = cfg
        .voice
        .as_deref()
        .unwrap_or(&package.default_voice)
        .to_string();
    let voice_meta = package
        .voices
        .iter()
        .find(|v| v.id == voice_id)
        .ok_or_else(|| SirenError::invalid_use(format!("kokoro: unknown voice '{voice_id}'")))?;
    let classified = classify_package_voices(&package)?;
    let external_voices = load_external_voices(&classified.external_voice_files)?;
    let threads = cfg.threads.clamp(1, 8) as usize;

    let frontend = KokoroTextFrontend::load_package(&package)?;
    let mut cpu_weights = KokoroWeights::load(&model_file.resolved_path)?;
    for (id, table) in external_voices.clone() {
        cpu_weights.assets.insert_voice(id, table)?;
    }
    let pool = CpuPool::new(threads);
    let stft_plan = StftPlan::new(KOKORO_N_FFT, KOKORO_HOP);

    let owner = open_diag_owner(cfg)?;
    let res = (|| -> SirenResult<bool> {
        let mut npu = NpuStageRunner::load_from_path(
            &model_file.resolved_path,
            &classified.gguf_voice_ids,
            Arc::clone(&owner),
            threads,
        )?;
        npu.insert_external_voices(external_voices)?;
        let sample_rate = npu.assets().sample_rate as i32;
        let spans = split_sentences_for_language(&cfg.text, &voice_meta.language);
        let mut tracker = DiagTracker::new();

        for (sent_idx, span) in spans.iter().enumerate() {
            let sent_text = span.slice(&cfg.text);
            let (phonemes, _g2p_unk) =
                frontend.phonemize_for_language(sent_text, &voice_meta.language)?;
            if !has_spoken_phoneme(&phonemes) {
                continue;
            }
            let assets = npu.assets();
            let mut pieces: Vec<String> = split_text_by(&phonemes, |piece| {
                assets.recognized_count(piece) <= KOKORO_PIECE_MAX_PHONEMES
            })
            .into_iter()
            .map(|sp| sp.slice(&phonemes))
            .filter(|piece| assets.recognized_count(piece) > 0 && has_spoken_phoneme(piece))
            .map(ToOwned::to_owned)
            .collect();

            let want_diag = cfg
                .sentences
                .as_ref()
                .is_none_or(|list| list.contains(&sent_idx));

            let mut cpu_sent_audio = Vec::new();
            let mut npu_sent_audio = Vec::new();

            let mut p_idx = 0usize;
            while p_idx < pieces.len() {
                let piece = pieces[p_idx].clone();
                let (tokens, _) = assets.tokenize_with_pads(&piece)?;
                let n_tok = tokens.len();
                let phoneme_len = n_tok - 2;
                let style_row = assets.select_style(&voice_id, phoneme_len)?;
                let style_dec = &style_row[..KOKORO_STYLE_DIM];
                let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

                // Always run chained NPU on every sentence so workspace slab reuse matches production.
                let npu_bert = npu.run_bert(&tokens)?;
                let npu_text_cnn = npu.run_text_cnn(&tokens)?;
                let npu_pros =
                    npu.run_prosody(&npu_bert, &npu_text_cnn, n_tok, style_pred, cfg.speed)?;
                if npu_pros.n_frames > KOKORO_PIECE_MAX_FRAMES
                    && let Some(pair) = split_text_once(&piece)
                {
                    let first = pair.first.slice(&piece);
                    let second = pair.second.slice(&piece);
                    if assets.recognized_count(first) >= 1
                        && has_spoken_phoneme(first)
                        && assets.recognized_count(second) >= 1
                        && has_spoken_phoneme(second)
                    {
                        pieces[p_idx] = first.to_string();
                        pieces.insert(p_idx + 1, second.to_string());
                        continue;
                    }
                }
                let (npu_f0, npu_n) =
                    npu.run_f0n(&npu_pros.shared, npu_pros.n_frames, style_pred)?;
                let npu_har_out = npu.run_har_source(&npu_f0, None, KOKORO_DEFAULT_SEED)?;
                let npu_spec_batch = npu.run_decoder_to_spec(
                    &npu_pros.asr,
                    npu_pros.n_frames,
                    &npu_f0,
                    &npu_n,
                    &npu_har_out.har,
                    npu_har_out.n_har,
                    style_dec,
                )?;
                let npu_audio = npu.run_istft(&npu_spec_batch, npu_har_out.n_har)?;

                if want_diag {
                    // Run CPU reference stages for this piece.
                    let cpu_bert = stages::run_bert(&pool, &cpu_weights.bert, &tokens);
                    let cpu_text_cnn = stages::run_text_cnn(&pool, &cpu_weights.text, &tokens);
                    let cpu_pros = stages::run_prosody(
                        &pool,
                        &cpu_weights.prosody,
                        &cpu_weights.text,
                        &cpu_bert,
                        &cpu_text_cnn,
                        n_tok,
                        style_pred,
                        cfg.speed,
                    )?;
                    let (cpu_f0, cpu_n) = stages::run_f0n(
                        &pool,
                        &cpu_weights.f0n,
                        &cpu_pros.shared,
                        cpu_pros.n_frames,
                        style_pred,
                    );
                    let (_cpu_har_src, cpu_har, cpu_n_har) = stages::run_har_source(
                        &pool,
                        &stft_plan,
                        &cpu_weights.decoder.generator.m_source_weight,
                        cpu_weights.decoder.generator.m_source_bias,
                        &cpu_f0,
                        None,
                        KOKORO_DEFAULT_SEED,
                    )?;
                    let cpu_cp = decoder::run_decoder_with_checkpoints(
                        &pool,
                        &cpu_weights.decoder,
                        &cpu_pros.asr,
                        cpu_pros.n_frames,
                        &cpu_f0,
                        &cpu_n,
                        &cpu_har,
                        cpu_n_har,
                        style_dec,
                    );
                    let cpu_audio = decoder::run_istft(&pool, &stft_plan, &cpu_cp.spec, cpu_n_har);

                    let frame_diff = (npu_pros.n_frames as isize) - (cpu_pros.n_frames as isize);
                    let npu_dur_f32: Vec<f32> =
                        npu_pros.durations.iter().map(|&d| d as f32).collect();
                    let cpu_dur_f32: Vec<f32> =
                        cpu_pros.durations.iter().map(|&d| d as f32).collect();

                    // Emit chained comparisons.
                    let st = compare_tensors(&npu_bert, &cpu_bert, 0);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "bert",
                        &st,
                        check_stage_ok("bert", "chained", &st),
                    );

                    let st = compare_tensors(&npu_text_cnn, &cpu_text_cnn, 0);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "text_cnn",
                        &st,
                        check_stage_ok("text_cnn", "chained", &st),
                    );

                    let st = compare_tensors(&npu_dur_f32, &cpu_dur_f32, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "prosody_dur",
                        &st,
                        check_stage_ok("prosody_dur", "chained", &st),
                    );

                    let st = compare_tensors(&npu_pros.shared, &cpu_pros.shared, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "prosody_shared",
                        &st,
                        check_stage_ok("prosody_shared", "chained", &st),
                    );

                    let st = compare_tensors(&npu_pros.asr, &cpu_pros.asr, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "prosody_asr",
                        &st,
                        check_stage_ok("prosody_asr", "chained", &st),
                    );

                    let st = compare_tensors(&npu_f0, &cpu_f0, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "f0",
                        &st,
                        check_stage_ok("f0", "chained", &st),
                    );

                    let st = compare_tensors(&npu_n, &cpu_n, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "n",
                        &st,
                        check_stage_ok("n", "chained", &st),
                    );

                    let st = compare_har_mag(&npu_har_out.har, &cpu_har, frame_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "har",
                        &st,
                        check_stage_ok("har", "chained", &st),
                    );

                    let npu_cp_chained = npu.run_decoder_with_checkpoints(
                        &npu_pros.asr,
                        npu_pros.n_frames,
                        &npu_f0,
                        &npu_n,
                        &npu_har_out.har,
                        npu_har_out.n_har,
                        style_dec,
                    )?;
                    for (name, got, ref_t) in [
                        ("dec_encode", &npu_cp_chained.encode, &cpu_cp.encode),
                        ("dec_decode_0", &npu_cp_chained.decode[0], &cpu_cp.decode[0]),
                        ("dec_decode_1", &npu_cp_chained.decode[1], &cpu_cp.decode[1]),
                        ("dec_decode_2", &npu_cp_chained.decode[2], &cpu_cp.decode[2]),
                        ("dec_decode_3", &npu_cp_chained.decode[3], &cpu_cp.decode[3]),
                        ("dec_ups_0", &npu_cp_chained.ups_0, &cpu_cp.ups_0),
                        ("dec_res_0_2", &npu_cp_chained.res_0_2, &cpu_cp.res_0_2),
                        ("dec_ups_1", &npu_cp_chained.ups_1, &cpu_cp.ups_1),
                        ("dec_res_3_5", &npu_cp_chained.res_3_5, &cpu_cp.res_3_5),
                        ("dec_spec", &npu_cp_chained.spec, &cpu_cp.spec),
                        ("dec_spec_batch", &npu_spec_batch, &cpu_cp.spec),
                    ] {
                        let st = compare_tensors(got, ref_t, frame_diff);
                        tracker.emit(
                            sent_idx,
                            "chained",
                            name,
                            &st,
                            check_stage_ok(name, "chained", &st),
                        );
                    }

                    let audio_diff = (npu_audio.len() as isize) - (cpu_audio.len() as isize);
                    let st = compare_tensors(&npu_audio, &cpu_audio, audio_diff);
                    tracker.emit(
                        sent_idx,
                        "chained",
                        "audio",
                        &st,
                        check_stage_ok("audio", "chained", &st),
                    );

                    // Teacher-forced NPU: feed CPU's exact inputs to each stage independently.
                    let tf_bert = npu.run_bert(&tokens)?;
                    let st = compare_tensors(&tf_bert, &cpu_bert, 0);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "bert",
                        &st,
                        check_stage_ok("bert", "teacher_forced", &st),
                    );

                    let tf_text_cnn = npu.run_text_cnn(&tokens)?;
                    let st = compare_tensors(&tf_text_cnn, &cpu_text_cnn, 0);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "text_cnn",
                        &st,
                        check_stage_ok("text_cnn", "teacher_forced", &st),
                    );

                    let tf_pros =
                        npu.run_prosody(&cpu_bert, &cpu_text_cnn, n_tok, style_pred, cfg.speed)?;
                    let tf_frame_diff = (tf_pros.n_frames as isize) - (cpu_pros.n_frames as isize);
                    let tf_dur_f32: Vec<f32> =
                        tf_pros.durations.iter().map(|&d| d as f32).collect();
                    let st = compare_tensors(&tf_dur_f32, &cpu_dur_f32, tf_frame_diff);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "prosody_dur",
                        &st,
                        check_stage_ok("prosody_dur", "teacher_forced", &st),
                    );
                    let st = compare_tensors(&tf_pros.shared, &cpu_pros.shared, tf_frame_diff);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "prosody_shared",
                        &st,
                        check_stage_ok("prosody_shared", "teacher_forced", &st),
                    );
                    let st = compare_tensors(&tf_pros.asr, &cpu_pros.asr, tf_frame_diff);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "prosody_asr",
                        &st,
                        check_stage_ok("prosody_asr", "teacher_forced", &st),
                    );

                    let (tf_f0, tf_n) =
                        npu.run_f0n(&cpu_pros.shared, cpu_pros.n_frames, style_pred)?;
                    let st = compare_tensors(&tf_f0, &cpu_f0, 0);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "f0",
                        &st,
                        check_stage_ok("f0", "teacher_forced", &st),
                    );
                    let st = compare_tensors(&tf_n, &cpu_n, 0);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "n",
                        &st,
                        check_stage_ok("n", "teacher_forced", &st),
                    );

                    let tf_cp = npu.run_decoder_with_checkpoints(
                        &cpu_pros.asr,
                        cpu_pros.n_frames,
                        &cpu_f0,
                        &cpu_n,
                        &cpu_har,
                        cpu_n_har,
                        style_dec,
                    )?;
                    for (name, got, ref_t) in [
                        ("dec_encode", &tf_cp.encode, &cpu_cp.encode),
                        ("dec_decode_0", &tf_cp.decode[0], &cpu_cp.decode[0]),
                        ("dec_decode_1", &tf_cp.decode[1], &cpu_cp.decode[1]),
                        ("dec_decode_2", &tf_cp.decode[2], &cpu_cp.decode[2]),
                        ("dec_decode_3", &tf_cp.decode[3], &cpu_cp.decode[3]),
                        ("dec_ups_0", &tf_cp.ups_0, &cpu_cp.ups_0),
                        ("dec_res_0_2", &tf_cp.res_0_2, &cpu_cp.res_0_2),
                        ("dec_ups_1", &tf_cp.ups_1, &cpu_cp.ups_1),
                        ("dec_res_3_5", &tf_cp.res_3_5, &cpu_cp.res_3_5),
                        ("dec_spec", &tf_cp.spec, &cpu_cp.spec),
                    ] {
                        let st = compare_tensors(got, ref_t, 0);
                        tracker.emit(
                            sent_idx,
                            "teacher_forced",
                            name,
                            &st,
                            check_stage_ok(name, "teacher_forced", &st),
                        );
                    }

                    let tf_audio = npu.run_istft(&tf_cp.spec, cpu_n_har)?;
                    let tf_audio_diff = (tf_audio.len() as isize) - (cpu_audio.len() as isize);
                    let st = compare_tensors(&tf_audio, &cpu_audio, tf_audio_diff);
                    tracker.emit(
                        sent_idx,
                        "teacher_forced",
                        "audio",
                        &st,
                        check_stage_ok("audio", "teacher_forced", &st),
                    );

                    cpu_sent_audio.extend_from_slice(&cpu_audio);
                    npu_sent_audio.extend_from_slice(&npu_audio);
                }

                p_idx += 1;
            }

            if want_diag
                && let Some(ref dump_dir) = cfg.dump_dir
                && !cpu_sent_audio.is_empty()
            {
                dump_sentence_wavs(
                    dump_dir,
                    sent_idx,
                    sample_rate,
                    &cpu_sent_audio,
                    &npu_sent_audio,
                )?;
            }
        }

        let first_failure_json = match tracker.first_failure {
            Some(ref s) => format!("\"{s}\""),
            None => "null".to_string(),
        };
        let summary_line = format!(
            "{{\"summary\":true,\"all_ok\":{},\"failed_count\":{},\"first_failure\":{first_failure_json}}}",
            tracker.all_ok, tracker.failed_count,
        );
        println!("{summary_line}");
        let _ = io::stdout().flush();

        if let Some(ref dump_dir) = cfg.dump_dir {
            fs::create_dir_all(dump_dir).map_err(|e| {
                SirenError::internal(format!("npu-diag: failed to create dump dir: {e}"))
            })?;
            let mut body = String::new();
            for rec in &tracker.records {
                body.push_str(rec);
                body.push('\n');
            }
            body.push_str(&summary_line);
            body.push('\n');
            fs::write(dump_dir.join("diag.jsonl"), body).map_err(|e| {
                SirenError::internal(format!("npu-diag: failed to write diag.jsonl: {e}"))
            })?;
        }

        Ok(tracker.all_ok)
    })();

    if cfg.test_no_dsp_dcache {
        owner.set_test_disable_auto_dcache(false);
        if !cfg.use_host_sim {
            set_global_test_disable_auto_dcache(false);
        }
    }
    res
}
