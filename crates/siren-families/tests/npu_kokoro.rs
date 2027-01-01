// SPDX-License-Identifier: MIT

#![cfg(all(feature = "kokoro", unix, not(target_os = "android")))]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use siren_core::SirenStatus;
use siren_core::family::{AudioSink, Model, ModelInfo, Phone, Route, Sentence, StepKind, Voice};
use siren_core::json::parse_json;
use siren_core::package::{Package, PackageVoice};
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
use siren_cpu::CpuPool;
use siren_cpu::stft::StftPlan;
use siren_families::kokoro::NpuStageRunner;
use siren_families::kokoro::family::{
    KOKORO_MAX_SPEED, KOKORO_MIN_SPEED, KokoroEngineModel, KokoroTextFrontend, family,
};
use siren_families::kokoro::npu::NpuInjectNonFinite;
use siren_families::kokoro::runner::{CpuStageRunner, KokoroStageRunner};
use siren_families::kokoro::weights::{KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM, KokoroWeights};
use siren_hexagon::{HostSimTransport, NpuOwner};

const FALLBACK_TINY_PHONEMES: &str = "həlˈO.";
const FALLBACK_SHORT_PHONEMES: &str = "ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvəɹ ðə lˈAzɪ dˈɔɡ.";

struct CollectSink(Vec<i16>);

impl AudioSink for CollectSink {
    fn emit(&mut self, samples: &[i16]) {
        self.0.extend_from_slice(samples);
    }
}

fn find_model_path() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
        "../../../../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
    ] {
        let p = manifest_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn find_stage_meta(case: &str) -> Option<(String, String, f32, u64)> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        format!("../../.local/scratch/kokoro-ref/stages/{case}/meta.json"),
        format!("../../../../../.local/scratch/kokoro-ref/stages/{case}/meta.json"),
    ] {
        let p = manifest_dir.join(rel);
        if p.is_file() {
            let text = fs::read_to_string(&p).ok()?;
            let meta = parse_json(&text).ok()?;
            let phonemes = meta.get("phonemes")?.as_str()?.to_string();
            let voice = meta.get("voice")?.as_str()?.to_string();
            let speed = meta.get("speed")?.as_f64()? as f32;
            let seed = meta.get("seed")?.as_u64()?;
            return Some((phonemes, voice, speed, seed));
        }
    }
    None
}

fn case_inputs(case: &str) -> (String, String, f32, u64) {
    if let Some(m) = find_stage_meta(case) {
        return m;
    }
    let ph = if case == "tiny" {
        FALLBACK_TINY_PHONEMES
    } else {
        FALLBACK_SHORT_PHONEMES
    };
    (ph.to_string(), "af_heart".to_string(), 1.0, 42)
}

fn metrics(actual: &[f32], expected: &[f32]) -> (f64, f64, f64) {
    assert_eq!(actual.len(), expected.len());
    let n = actual.len() as f64;
    let mut max_abs = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut exp_sq = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        assert!(a.is_finite(), "actual contains non-finite value");
        let af = a as f64;
        let bf = b as f64;
        let d = (af - bf).abs();
        if d > max_abs {
            max_abs = d;
        }
        diff_sq += d * d;
        exp_sq += bf * bf;
        sum_a += af;
        sum_b += bf;
    }
    let rel_l2 = if exp_sq > 0.0 {
        (diff_sq / exp_sq).sqrt()
    } else {
        diff_sq.sqrt()
    };
    let mean_a = sum_a / n;
    let mean_b = sum_b / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected.iter()) {
        let da = a as f64 - mean_a;
        let db = b as f64 - mean_b;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    let corr = if va > 0.0 && vb > 0.0 {
        cov / (va * vb).sqrt()
    } else {
        1.0
    };
    (corr, rel_l2, max_abs)
}

fn log_stft_diff_db(pool: &CpuPool, a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let len = a.len().min(b.len());
    let plan = StftPlan::new(512, 128);
    let sa = plan.stft_mag_phase_par(pool, &a[..len]);
    let sb = plan.stft_mag_phase_par(pool, &b[..len]);
    let n_bins = plan.n_bins();
    let row_len = 2 * n_bins;
    let n_fr = (sa.len() / row_len).min(sb.len() / row_len);
    let mut ma = Vec::with_capacity(n_fr * n_bins);
    let mut mb = Vec::with_capacity(n_fr * n_bins);
    let mut sum_db_60 = 0.0f64;
    let mut sum_db_100 = 0.0f64;
    let mut count = 0usize;
    for fr in 0..n_fr {
        let ra = &sa[fr * row_len..fr * row_len + n_bins];
        let rb = &sb[fr * row_len..fr * row_len + n_bins];
        ma.extend_from_slice(ra);
        mb.extend_from_slice(rb);
        for k in 0..n_bins {
            let da60 = (ra[k] as f64).max(1e-3);
            let db60 = (rb[k] as f64).max(1e-3);
            sum_db_60 += (20.0 * (da60 / db60).log10()).abs();
            let da100 = (ra[k] as f64).max(1e-5);
            let db100 = (rb[k] as f64).max(1e-5);
            sum_db_100 += (20.0 * (da100 / db100).log10()).abs();
            count += 1;
        }
    }
    let avg_db_60 = if count > 0 {
        sum_db_60 / count as f64
    } else {
        0.0
    };
    let avg_db_100 = if count > 0 {
        sum_db_100 / count as f64
    } else {
        0.0
    };
    let mag_corr = metrics(&ma, &mb).0;
    (avg_db_60, avg_db_100, mag_corr)
}

fn make_test_info(sample_rate: u32, voice_id: &str) -> ModelInfo {
    ModelInfo {
        id: "kokoro-test".to_string(),
        name: "Kokoro Test".to_string(),
        family: "kokoro".to_string(),
        license: "Apache-2.0".to_string(),
        sample_rate: sample_rate as i32,
        min_speed: KOKORO_MIN_SPEED,
        max_speed: KOKORO_MAX_SPEED,
        default_voice: voice_id.to_string(),
        memory_bytes: 0,
        voices: vec![Voice {
            id: voice_id.to_string(),
            name: voice_id.to_string(),
            language: "en-US".to_string(),
        }],
    }
}

fn make_host_sim_owner() -> Arc<NpuOwner> {
    let sim = HostSimTransport::open_default().expect("open host-sim");
    let owner =
        Arc::new(NpuOwner::new(Box::new(sim), Duration::from_secs(300)).expect("npu owner"));
    owner.init_dsp_once().expect("init dsp");
    owner
}

fn check_case(cpu: &CpuStageRunner, npu: &NpuStageRunner, pool: &CpuPool, case: &str) {
    let (phonemes, voice, speed, seed) = case_inputs(case);
    let (tokens, _) = cpu
        .assets()
        .tokenize_with_pads(&phonemes)
        .expect("tokenize");
    let n_tok = tokens.len();
    let style_row = cpu
        .assets()
        .select_style(&voice, n_tok - 2)
        .expect("select style");
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    // CPU reference stages
    let cpu_bert = cpu.run_bert(&tokens).expect("cpu bert");
    let cpu_tcnn = cpu.run_text_cnn(&tokens).expect("cpu text_cnn");
    let cpu_pros = cpu
        .run_prosody(&cpu_bert, &cpu_tcnn, n_tok, style_pred, speed)
        .expect("cpu prosody");
    let (cpu_f0, cpu_n) = cpu
        .run_f0n(&cpu_pros.shared, cpu_pros.n_frames, style_pred)
        .expect("cpu f0n");
    let cpu_har = cpu
        .run_har_source(&cpu_f0, None, seed)
        .expect("cpu har_source");
    let cpu_spec = cpu
        .run_decoder_to_spec(
            &cpu_pros.asr,
            cpu_pros.n_frames,
            &cpu_f0,
            &cpu_n,
            &cpu_har.har,
            cpu_har.n_har,
            style_dec,
        )
        .expect("cpu decoder");
    let cpu_audio = cpu.run_istft(&cpu_spec, cpu_har.n_har).expect("cpu istft");

    // Stage-by-stage NPU vs CPU (isolated with CPU inputs)
    let t0 = Instant::now();
    let npu_bert = npu.run_bert(&tokens).expect("npu bert");
    let bert_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let npu_tcnn = npu.run_text_cnn(&tokens).expect("npu text_cnn");
    let tcnn_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let npu_pros_iso = npu
        .run_prosody(&cpu_bert, &cpu_tcnn, n_tok, style_pred, speed)
        .expect("npu prosody iso");
    let pros_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let (npu_f0, npu_n) = npu
        .run_f0n(&cpu_pros.shared, cpu_pros.n_frames, style_pred)
        .expect("npu f0n iso");
    let f0n_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let npu_spec_iso = npu
        .run_decoder_to_spec(
            &cpu_pros.asr,
            cpu_pros.n_frames,
            &cpu_f0,
            &cpu_n,
            &cpu_har.har,
            cpu_har.n_har,
            style_dec,
        )
        .expect("npu decoder iso");
    let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let t0 = Instant::now();
    let npu_audio_iso = npu
        .run_istft(&npu_spec_iso, cpu_har.n_har)
        .expect("npu istft iso");
    let istft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let (bert_c, bert_r, bert_m) = metrics(&npu_bert, &cpu_bert);
    let (tcnn_c, tcnn_r, tcnn_m) = metrics(&npu_tcnn, &cpu_tcnn);
    let pros_frame_diff = (npu_pros_iso.n_frames as isize - cpu_pros.n_frames as isize).abs();
    let (f0_c, f0_r, f0_m) = metrics(&npu_f0, &cpu_f0);
    let (n_c, n_r, n_m) = metrics(&npu_n, &cpu_n);
    let (spec_c, spec_r, spec_m) = metrics(&npu_spec_iso, &cpu_spec);
    let (aud_c, aud_r, aud_m) = metrics(&npu_audio_iso, &cpu_audio);

    println!(
        "[{case}] n_tok={n_tok} cpu_frames={} npu_iso_frames={} (diff={pros_frame_diff})\n\
         [{case}] slab sizes: front={} B dec={} B ws={} B\n\
         [{case}] bert:     corr={bert_c:.6} rel_l2={bert_r:.3e} max_abs={bert_m:.3e} ({bert_ms:.1} ms)\n\
         [{case}] text_cnn: corr={tcnn_c:.6} rel_l2={tcnn_r:.3e} max_abs={tcnn_m:.3e} ({tcnn_ms:.1} ms)\n\
         [{case}] prosody:  frame_diff={pros_frame_diff} ({pros_ms:.1} ms)\n\
         [{case}] f0:       corr={f0_c:.6} rel_l2={f0_r:.3e} max_abs={f0_m:.3e} ({f0n_ms:.1} ms)\n\
         [{case}] n:        corr={n_c:.6} rel_l2={n_r:.3e} max_abs={n_m:.3e}\n\
         [{case}] spec_iso: corr={spec_c:.6} rel_l2={spec_r:.3e} max_abs={spec_m:.3e} ({dec_ms:.1} ms)\n\
         [{case}] aud_iso:  corr={aud_c:.6} rel_l2={aud_r:.3e} max_abs={aud_m:.3e} ({istft_ms:.1} ms)",
        cpu_pros.n_frames,
        npu_pros_iso.n_frames,
        npu.front_weights_bytes(),
        npu.dec_weights_bytes(),
        npu.workspace_bytes(),
    );

    assert!(bert_c >= 0.995, "{case}: bert corr={bert_c} < 0.995");
    assert!(tcnn_c >= 0.995, "{case}: text_cnn corr={tcnn_c} < 0.995");
    assert!(
        pros_frame_diff <= 1,
        "{case}: prosody frame diff {pros_frame_diff} > 1"
    );
    if npu_pros_iso.n_frames == cpu_pros.n_frames {
        let (sh_c, sh_r, sh_m) = metrics(&npu_pros_iso.shared, &cpu_pros.shared);
        let (asr_c, asr_r, asr_m) = metrics(&npu_pros_iso.asr, &cpu_pros.asr);
        println!(
            "[{case}] shared:   corr={sh_c:.6} rel_l2={sh_r:.3e} max_abs={sh_m:.3e}\n\
             [{case}] asr:      corr={asr_c:.6} rel_l2={asr_r:.3e} max_abs={asr_m:.3e}"
        );
        assert!(sh_c >= 0.99, "{case}: shared corr={sh_c} < 0.99");
        assert!(asr_c >= 0.99, "{case}: asr corr={asr_c} < 0.99");
    }
    assert!(f0_c >= 0.99, "{case}: f0 corr={f0_c} < 0.99");
    assert!(n_c >= 0.99, "{case}: n corr={n_c} < 0.99");
    assert!(spec_c >= 0.995, "{case}: spec corr={spec_c} < 0.995");
    assert!(aud_c >= 0.99, "{case}: aud_iso corr={aud_c} < 0.99");

    // Full end-to-end NPU pipeline
    let e2e_t0 = Instant::now();
    let e2e_pros = npu
        .run_prosody(&npu_bert, &npu_tcnn, n_tok, style_pred, speed)
        .expect("npu e2e prosody");
    let (e2e_f0, e2e_n) = npu
        .run_f0n(&e2e_pros.shared, e2e_pros.n_frames, style_pred)
        .expect("npu e2e f0n");
    let e2e_har = npu
        .run_har_source(&e2e_f0, None, seed)
        .expect("npu e2e har");
    let e2e_spec = npu
        .run_decoder_to_spec(
            &e2e_pros.asr,
            e2e_pros.n_frames,
            &e2e_f0,
            &e2e_n,
            &e2e_har.har,
            e2e_har.n_har,
            style_dec,
        )
        .expect("npu e2e decoder");
    let e2e_audio = npu
        .run_istft(&e2e_spec, e2e_har.n_har)
        .expect("npu e2e istft");
    let e2e_ms = e2e_t0.elapsed().as_secs_f64() * 1000.0;

    let e2e_frame_diff = (e2e_pros.n_frames as isize - cpu_pros.n_frames as isize).abs();
    let e2e_max_abs = e2e_audio.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let (iso_db60, iso_db100, iso_mag_corr) = log_stft_diff_db(pool, &npu_audio_iso, &cpu_audio);
    let (avg_db60, avg_db100, mag_corr) = log_stft_diff_db(pool, &e2e_audio, &cpu_audio);

    println!(
        "[{case}] iso_stft: avg_log_stft_diff(-60dB)={iso_db60:.3} dB (-100dB)={iso_db100:.3} dB mag_corr={iso_mag_corr:.6}\n\
         [{case}] e2e:      frames={} (diff={e2e_frame_diff}) max_abs={e2e_max_abs:.4} avg_log_stft_diff(-60dB)={avg_db60:.3} dB (-100dB)={avg_db100:.3} dB stft_mag_corr={mag_corr:.6} ({e2e_ms:.1} ms)",
        e2e_pros.n_frames
    );

    assert!(
        e2e_audio.iter().all(|v| v.is_finite()),
        "{case}: e2e audio non-finite"
    );
    assert!(
        e2e_max_abs <= 1.2,
        "{case}: e2e audio clipped/excessive max_abs={e2e_max_abs}"
    );
    assert!(
        e2e_frame_diff <= 1,
        "{case}: e2e frame diff {e2e_frame_diff} > 1"
    );
    assert!(
        avg_db60 <= 1.5,
        "{case}: avg log-STFT diff (-60dB floor) {avg_db60:.3} dB > 1.5 dB"
    );
    assert!(
        mag_corr >= 0.995,
        "{case}: e2e stft_mag_corr {mag_corr:.6} < 0.995"
    );
}

#[test]
fn npu_kokoro_multi_sentence_coherency_before_and_after_fix() {
    let Some(model_path) = find_model_path() else {
        eprintln!(
            "skipping npu_kokoro_multi_sentence_coherency_before_and_after_fix: model absent"
        );
        return;
    };

    let owner = make_host_sim_owner();
    let npu = NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
        .expect("streaming load");

    let run_two_sentences = |label: &str| -> Vec<String> {
        owner.reset_sim_cache().expect("reset sim cache");
        let (ph_short, voice1, speed1, seed1) = case_inputs("tiny");
        let voice2 = npu
            .assets()
            .voice_names
            .iter()
            .find(|v| v.as_str() != voice1.as_str())
            .cloned()
            .unwrap_or_else(|| voice1.clone());

        // Run sentence 0 (longer) then sentence 1 (shorter) to force workspace slab reuse!
        let sentences = [
            (FALLBACK_SHORT_PHONEMES, voice1.as_str(), speed1, seed1),
            (ph_short.as_str(), voice2.as_str(), 1.0f32, seed1 + 1),
        ];
        for (idx, (ph, voice, speed, seed)) in sentences.iter().enumerate() {
            let (tokens, _) = npu.assets().tokenize_with_pads(ph).expect("tokenize");
            let n_tok = tokens.len();
            let style_row = npu
                .assets()
                .select_style(voice, n_tok - 2)
                .expect("select style");
            let style_dec = &style_row[..KOKORO_STYLE_DIM];
            let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

            let bert = npu.run_bert(&tokens).expect("bert");
            let tcnn = npu.run_text_cnn(&tokens).expect("text_cnn");
            let pros = npu
                .run_prosody(&bert, &tcnn, n_tok, style_pred, *speed)
                .expect("prosody");
            let (f0, n) = npu
                .run_f0n(&pros.shared, pros.n_frames, style_pred)
                .expect("f0n");
            let har = npu.run_har_source(&f0, None, *seed).expect("har");
            let _spec = npu
                .run_decoder_to_spec(
                    &pros.asr,
                    pros.n_frames,
                    &f0,
                    &n,
                    &har.har,
                    har.n_har,
                    style_dec,
                )
                .expect("decoder");
            let cur = owner.coherency_violations().expect("violations");
            println!(
                "[{label}] after sent_{idx} (voice={voice}, n_tok={n_tok}, ws={} B): {} violations",
                npu.workspace_bytes(),
                cur.len()
            );
        }
        owner.coherency_violations().expect("final violations")
    };

    // BEFORE-FIX proof: emulate 31c7c5d cache behavior (SIREN_KFLAG_TEST_NO_AUTO_DCACHE).
    owner.set_test_disable_auto_dcache(true);
    let before_viols = run_two_sentences("pre-fix-31c7c5d");
    println!(
        "[pre-fix-31c7c5d] total recorded violations: {}",
        before_viols.len()
    );
    for (i, v) in before_viols.iter().take(25).enumerate() {
        println!("  [pre-fix #{i}] {v}");
    }
    assert!(
        !before_viols.is_empty(),
        "HostSim non-coherent tracker MUST catch violations under pre-fix 31c7c5d behavior!"
    );

    // AFTER-FIX proof: normal buffer-list-driven DSP cache coherency.
    owner.set_test_disable_auto_dcache(false);
    // Re-register RO weight slabs after switching back from pre-fix mode.
    let (front_sz, dec_sz) = npu.weight_slab_sizes();
    drop(npu);
    let npu_fixed =
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("streaming load fixed");
    assert_eq!(npu_fixed.weight_slab_sizes(), (front_sz, dec_sz));
    owner.reset_sim_cache().expect("reset sim cache");

    let (ph_short, voice1, speed1, seed1) = case_inputs("tiny");
    let voice2 = npu_fixed
        .assets()
        .voice_names
        .iter()
        .find(|v| v.as_str() != voice1.as_str())
        .cloned()
        .unwrap_or_else(|| voice1.clone());
    for (idx, (ph, voice, speed, seed)) in [
        (FALLBACK_SHORT_PHONEMES, voice1.as_str(), speed1, seed1),
        (ph_short.as_str(), voice2.as_str(), 1.0f32, seed1 + 1),
        (FALLBACK_SHORT_PHONEMES, voice1.as_str(), speed1, seed1 + 2),
    ]
    .iter()
    .enumerate()
    {
        let (tokens, _) = npu_fixed.assets().tokenize_with_pads(ph).expect("tokenize");
        let n_tok = tokens.len();
        let style_row = npu_fixed
            .assets()
            .select_style(voice, n_tok - 2)
            .expect("select style");
        let style_dec = &style_row[..KOKORO_STYLE_DIM];
        let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

        let bert = npu_fixed.run_bert(&tokens).expect("bert");
        let tcnn = npu_fixed.run_text_cnn(&tokens).expect("text_cnn");
        let pros = npu_fixed
            .run_prosody(&bert, &tcnn, n_tok, style_pred, *speed)
            .expect("prosody");
        let (f0, n) = npu_fixed
            .run_f0n(&pros.shared, pros.n_frames, style_pred)
            .expect("f0n");
        let har = npu_fixed.run_har_source(&f0, None, *seed).expect("har");
        let _spec = npu_fixed
            .run_decoder_to_spec(
                &pros.asr,
                pros.n_frames,
                &f0,
                &n,
                &har.har,
                har.n_har,
                style_dec,
            )
            .expect("decoder");
        let cur = owner.coherency_violations().expect("violations");
        println!(
            "[post-fix] after sent_{idx} (voice={voice}, n_tok={n_tok}, ws={} B): {} violations",
            npu_fixed.workspace_bytes(),
            cur.len()
        );
    }
    let after_viols = owner.coherency_violations().expect("after violations");
    assert!(
        after_viols.is_empty(),
        "expected 0 coherency violations after fix, got {}: {:?}",
        after_viols.len(),
        after_viols
    );
}

#[test]
fn npu_kokoro_stages_and_audio_match_cpu_in_host_sim() {
    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_stages_and_audio_match_cpu_in_host_sim: model absent");
        return;
    };

    let cpu_weights = KokoroWeights::load(&model_path).expect("load cpu weights");
    let npu_weights = KokoroWeights::load(&model_path).expect("load npu weights");
    let cpu = CpuStageRunner::new(cpu_weights, 2);
    let owner = make_host_sim_owner();
    let npu = NpuStageRunner::new(npu_weights, owner, 2).expect("create NpuStageRunner");
    let pool = CpuPool::new(2);

    let cases: &[&str] = if cfg!(debug_assertions) {
        &["tiny"]
    } else {
        &["tiny", "short"]
    };
    for &case in cases {
        check_case(&cpu, &npu, &pool, case);
    }
}

#[test]
fn npu_kokoro_engine_yield_resume_and_fallback() {
    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_engine_yield_resume_and_fallback: model absent");
        return;
    };

    // Verify KokoroFamily::routes ordering.
    let fam = family();
    let dummy_pkg = Package {
        dir: PathBuf::from("."),
        format: 1,
        id: "k".to_string(),
        family: "kokoro".to_string(),
        name: "K".to_string(),
        license: "Apache-2.0".to_string(),
        languages: vec!["en-US".to_string()],
        default_voice: "af_heart".to_string(),
        files: Default::default(),
        optional_missing_files: Default::default(),
        voices: vec![PackageVoice {
            id: "af_heart".to_string(),
            name: "Heart".to_string(),
            language: "en-US".to_string(),
            file_role: None,
        }],
    };
    assert_eq!(
        fam.routes(
            &dummy_pkg,
            &Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            }
        ),
        vec![Route::Npu, Route::Cpu]
    );
    assert_eq!(
        fam.routes(
            &dummy_pkg,
            &Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 73,
            }
        ),
        vec![Route::Cpu]
    );

    let cpu_weights = KokoroWeights::load(&model_path).expect("load cpu weights");
    let npu_weights = KokoroWeights::load(&model_path).expect("load npu weights");
    let sr = cpu_weights.assets.sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();

    let cpu_runner: Arc<dyn KokoroStageRunner> = Arc::new(CpuStageRunner::new(cpu_weights, 2));
    let owner = make_host_sim_owner();
    let npu_runner = Arc::new(
        NpuStageRunner::new(npu_weights, Arc::clone(&owner), 2).expect("create NpuStageRunner"),
    );

    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let text = "Hello.";
    let sent = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };

    // Baseline uninterrupted synthesis.
    let mut npu_model = KokoroEngineModel::new(info.clone(), npu_runner.clone(), frontend.clone());
    let mut speech_base = npu_model.start(&sent, &voice, 1.0).expect("start baseline");
    let mut sink_base = CollectSink(Vec::new());
    while speech_base
        .next(&mut sink_base)
        .expect("next baseline")
        .kind
        == StepKind::More
    {}
    assert!(!sink_base.0.is_empty());

    // Yield / resume mid-speech produces identical audio.
    let mut speech_yr = npu_model.start(&sent, &voice, 1.0).expect("start yr");
    let mut sink_yr = CollectSink(Vec::new());
    let step1 = speech_yr.next(&mut sink_yr).expect("phase A");
    assert_eq!(step1.kind, StepKind::More);
    npu_model.on_yield().expect("npu_model on_yield");
    npu_model.on_resume().expect("on_resume healthy");
    let step2 = speech_yr.next(&mut sink_yr).expect("phase B after resume");
    assert_eq!(step2.kind, StepKind::Done);
    assert_eq!(sink_yr.0, sink_base.0, "yield/resume altered audio");

    // Poison owner mid-speech -> Backend error + seamless CPU fallback from Progress.
    let mut speech_fb = npu_model.start(&sent, &voice, 1.0).expect("start fallback");
    let mut sink_fb = CollectSink(Vec::new());
    let step1 = speech_fb.next(&mut sink_fb).expect("phase A before poison");
    assert_eq!(step1.kind, StepKind::More);
    let snap = speech_fb.progress();

    owner.mark_failed();
    let err = match speech_fb.next(&mut sink_fb) {
        Ok(_) => panic!("expected Backend error after owner.mark_failed()"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert!(npu_model.on_resume().is_err());

    let mut cpu_model = KokoroEngineModel::new(info, cpu_runner, frontend);
    let mut speech_cpu = cpu_model.resume(&snap).expect("resume on cpu");
    let mut cpu_steps = 0usize;
    loop {
        let st = speech_cpu.next(&mut sink_fb).expect("cpu phase B");
        cpu_steps += 1;
        if st.kind == StepKind::Done {
            break;
        }
        assert!(cpu_steps <= 128, "cpu fallback did not finish in 128 steps");
    }
    assert!(
        cpu_steps > 1,
        "expected incremental CPU decode steps after fallback"
    );
    assert_eq!(
        sink_fb.0.len(),
        sink_base.0.len(),
        "fallback lost or duplicated samples"
    );
}

fn digest_hex(d: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in d {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[test]
fn npu_streaming_load_produces_byte_identical_slabs_and_assets() {
    let Some(model_path) = find_model_path() else {
        eprintln!(
            "skipping npu_streaming_load_produces_byte_identical_slabs_and_assets: model absent"
        );
        return;
    };

    // Pre-Commit-2 baseline hashes from legacy NpuStageRunner::new(KokoroWeights::load(..)).
    const BASELINE_FRONT_BYTES: usize = 52_494_336;
    const BASELINE_DEC_BYTES: usize = 98_230_272;
    const BASELINE_FRONT_SHA256: &str =
        "58c0c35c8e5c428b99f120ae83c447523b67ebab32557ff4f9e5be2cead488a4";
    const BASELINE_DEC_SHA256: &str =
        "10fdd0a797fd8044e462ddfbdc94b475d7ba66eb3b362f9eeb0d38b9d31b19fa";

    let owner = make_host_sim_owner();
    let runner_stream =
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("streaming load");
    let (stream_front_sz, stream_dec_sz) = runner_stream.weight_slab_sizes();
    let (stream_front_sha, stream_dec_sha) = runner_stream.weight_slab_sha256();
    assert_eq!(stream_front_sz, BASELINE_FRONT_BYTES);
    assert_eq!(stream_dec_sz, BASELINE_DEC_BYTES);
    assert_eq!(digest_hex(&stream_front_sha), BASELINE_FRONT_SHA256);
    assert_eq!(digest_hex(&stream_dec_sha), BASELINE_DEC_SHA256);

    let (phonemes, voice, speed, seed) = case_inputs("tiny");
    let (tokens, _) = runner_stream
        .assets()
        .tokenize_with_pads(&phonemes)
        .expect("tokenize");
    let n_tok = tokens.len();
    let style_row = runner_stream
        .assets()
        .select_style(&voice, n_tok - 2)
        .expect("style");
    let style_dec = style_row[..KOKORO_STYLE_DIM].to_vec();
    let style_pred = style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM].to_vec();

    let s_bert = runner_stream.run_bert(&tokens).expect("stream bert");
    let s_tcnn = runner_stream.run_text_cnn(&tokens).expect("stream tcnn");
    let s_pros = runner_stream
        .run_prosody(&s_bert, &s_tcnn, n_tok, &style_pred, speed)
        .expect("stream prosody");
    let (s_f0, s_n) = runner_stream
        .run_f0n(&s_pros.shared, s_pros.n_frames, &style_pred)
        .expect("stream f0n");
    let s_har = runner_stream
        .run_har_source(&s_f0, None, seed)
        .expect("stream har");
    let s_spec = runner_stream
        .run_decoder_to_spec(
            &s_pros.asr,
            s_pros.n_frames,
            &s_f0,
            &s_n,
            &s_har.har,
            s_har.n_har,
            &style_dec,
        )
        .expect("stream spec");

    let s_sr = runner_stream.assets().sample_rate;
    let s_default = runner_stream.assets().default_voice.clone();
    let s_names = runner_stream.assets().voice_names.clone();
    let s_vocab = runner_stream.assets().vocab_map.clone();
    let s_voices = runner_stream.assets().voices.clone();
    drop(runner_stream);

    // Compare against legacy NpuStageRunner::new(KokoroWeights::load(..)).
    let legacy_weights = KokoroWeights::load(&model_path).expect("legacy weights");
    let runner_legacy =
        NpuStageRunner::new(legacy_weights, Arc::clone(&owner), 2).expect("legacy load");
    assert_eq!(
        runner_legacy.weight_slab_sizes(),
        (stream_front_sz, stream_dec_sz)
    );
    assert_eq!(
        runner_legacy.weight_slab_sha256(),
        (stream_front_sha, stream_dec_sha)
    );

    assert_eq!(s_sr, runner_legacy.assets().sample_rate);
    assert_eq!(s_default, runner_legacy.assets().default_voice);
    assert_eq!(s_names, runner_legacy.assets().voice_names);
    assert_eq!(s_vocab, runner_legacy.assets().vocab_map);
    assert_eq!(s_voices.len(), runner_legacy.assets().voices.len());
    for (name, s_vec) in &s_voices {
        let l_vec = runner_legacy
            .assets()
            .voices
            .get(name)
            .expect("legacy voice missing");
        assert_eq!(s_vec.len(), l_vec.len(), "voice '{name}' length mismatch");
        for (i, (&a, &b)) in s_vec.iter().zip(l_vec.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "voice '{name}'[{i}] mismatch");
        }
    }

    let l_bert = runner_legacy.run_bert(&tokens).expect("legacy bert");
    let l_tcnn = runner_legacy.run_text_cnn(&tokens).expect("legacy tcnn");
    let l_pros = runner_legacy
        .run_prosody(&l_bert, &l_tcnn, n_tok, &style_pred, speed)
        .expect("legacy prosody");
    let (l_f0, l_n) = runner_legacy
        .run_f0n(&l_pros.shared, l_pros.n_frames, &style_pred)
        .expect("legacy f0n");
    let l_har = runner_legacy
        .run_har_source(&l_f0, None, seed)
        .expect("legacy har");
    let l_spec = runner_legacy
        .run_decoder_to_spec(
            &l_pros.asr,
            l_pros.n_frames,
            &l_f0,
            &l_n,
            &l_har.har,
            l_har.n_har,
            &style_dec,
        )
        .expect("legacy spec");

    for (label, a, b) in [
        ("bert", s_bert.as_slice(), l_bert.as_slice()),
        ("text_cnn", s_tcnn.as_slice(), l_tcnn.as_slice()),
        ("shared", s_pros.shared.as_slice(), l_pros.shared.as_slice()),
        ("asr", s_pros.asr.as_slice(), l_pros.asr.as_slice()),
        ("f0", s_f0.as_slice(), l_f0.as_slice()),
        ("n", s_n.as_slice(), l_n.as_slice()),
        ("spec", s_spec.as_slice(), l_spec.as_slice()),
    ] {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: bit mismatch");
        }
    }
}

#[test]
fn npu_streaming_load_rejects_damaged_files() {
    use siren_core::gguf::{GGUF_MAGIC, GgufStream, GgufType};
    use siren_families::kokoro::weights::{
        KOKORO_CONTEXT_LEN, KOKORO_EMBD_DIM, KOKORO_FFN_DIM, KOKORO_N_HEADS, KOKORO_N_LAYERS,
        KOKORO_SAMPLE_RATE, KOKORO_VOCAB_SIZE,
    };
    use std::io::{Read, Seek, SeekFrom, Write};

    struct TempFileGuard(PathBuf);
    impl Drop for TempFileGuard {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    let tmp_path = |tag: &str| {
        std::env::temp_dir().join(format!(
            "siren-npu-damaged-{}-{tag}.gguf",
            std::process::id()
        ))
    };

    let owner = make_host_sim_owner();

    // 1. Bad magic
    let bad_magic = TempFileGuard(tmp_path("bad-magic"));
    fs::write(
        &bad_magic.0,
        b"BADM\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    )
    .expect("write bad magic");
    assert!(
        NpuStageRunner::load_from_path(&bad_magic.0, &["af_heart"], Arc::clone(&owner), 1).is_err()
    );

    // 2. Truncated tensor payload (synthetic valid header, payload cut by 1 byte)
    let trunc_payload = TempFileGuard(tmp_path("trunc-payload"));
    {
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&14u64.to_le_bytes());

        let tok_strings: Vec<String> = (0..KOKORO_VOCAB_SIZE)
            .map(|i| if i == 0 { "<pad>".into() } else { "a".into() })
            .collect();
        let mut tok_types = vec![1i32; KOKORO_VOCAB_SIZE];
        tok_types[0] = 3;

        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            push_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };

        kv_u32(&mut buf, "siren.format_version", 1);
        kv_str(&mut buf, "siren.family", "kokoro");
        kv_str(&mut buf, "general.architecture", "kokoro");
        kv_u32(&mut buf, "kokoro.block_count", KOKORO_N_LAYERS as u32);
        kv_u32(&mut buf, "kokoro.context_length", KOKORO_CONTEXT_LEN as u32);
        kv_u32(&mut buf, "kokoro.embedding_length", KOKORO_EMBD_DIM as u32);
        kv_u32(
            &mut buf,
            "kokoro.feed_forward_length",
            KOKORO_FFN_DIM as u32,
        );
        kv_u32(
            &mut buf,
            "kokoro.attention.head_count",
            KOKORO_N_HEADS as u32,
        );
        kv_f32(&mut buf, "kokoro.attention.layer_norm_epsilon", 1e-12);
        kv_u32(&mut buf, "kokoro.sample_rate", KOKORO_SAMPLE_RATE);
        kv_str(&mut buf, "kokoro.default_voice", "af_heart");

        push_str(&mut buf, "kokoro.voices");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_str(&mut buf, "af_heart");

        push_str(&mut buf, "tokenizer.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(tok_strings.len() as u64).to_le_bytes());
        for s in &tok_strings {
            push_str(&mut buf, s);
        }

        push_str(&mut buf, "tokenizer.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(tok_types.len() as u64).to_le_bytes());
        for t in &tok_types {
            buf.extend_from_slice(&t.to_le_bytes());
        }

        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(KOKORO_EMBD_DIM as u64).to_le_bytes());
        buf.extend_from_slice(&(KOKORO_VOCAB_SIZE as u64).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        let aligned = (buf.len() + 31) & !31;
        buf.resize(aligned + KOKORO_EMBD_DIM * KOKORO_VOCAB_SIZE * 4 - 1, 0);
        fs::write(&trunc_payload.0, &buf).expect("write truncated payload");
    }
    assert!(
        NpuStageRunner::load_from_path(&trunc_payload.0, &["af_heart"], Arc::clone(&owner), 1)
            .is_err()
    );

    let Some(model_path) = find_model_path() else {
        return;
    };

    // 3. Missing required voice on real model
    let err = match NpuStageRunner::load_from_path(
        &model_path,
        &["af_does_not_exist"],
        Arc::clone(&owner),
        1,
    ) {
        Ok(_) => panic!("missing required voice must fail"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    // 4. Truncated real header
    let trunc_hdr = TempFileGuard(tmp_path("real-trunc-hdr"));
    {
        let mut f = fs::File::open(&model_path).expect("open real model");
        let mut prefix = vec![0u8; 512 * 1024];
        f.read_exact(&mut prefix).expect("read prefix");
        fs::write(&trunc_hdr.0, &prefix).expect("write trunc hdr");
    }
    let err =
        match NpuStageRunner::load_from_path(&trunc_hdr.0, &["af_heart"], Arc::clone(&owner), 1) {
            Ok(_) => panic!("truncated header must fail"),
            Err(e) => e,
        };
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    // 5. Corrupted NaN float inside a weight tensor
    let nan_copy = TempFileGuard(tmp_path("real-nan-weight"));
    fs::copy(&model_path, &nan_copy.0).expect("copy model for nan test");
    {
        let stream = GgufStream::open(&nan_copy.0).expect("open copy");
        let info = stream
            .tensor_info("token_embd_proj.bias")
            .expect("tensor info");
        let byte_off = stream.data_offset() + info.offset;
        let dtype = info.dtype;
        drop(stream);

        let mut f = fs::OpenOptions::new()
            .write(true)
            .open(&nan_copy.0)
            .expect("open copy for write");
        f.seek(SeekFrom::Start(byte_off)).expect("seek tensor");
        match dtype {
            GgufType::F32 => f.write_all(&f32::NAN.to_le_bytes()).expect("write f32 nan"),
            GgufType::F16 => f
                .write_all(&0x7E00u16.to_le_bytes())
                .expect("write f16 nan"),
            other => panic!("unexpected dtype {other:?}"),
        }
    }
    let err =
        match NpuStageRunner::load_from_path(&nan_copy.0, &["af_heart"], Arc::clone(&owner), 1) {
            Ok(_) => panic!("NaN weight must fail"),
            Err(e) => e,
        };
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    assert!(
        err.message.contains("non-finite"),
        "expected non-finite error, got: {}",
        err.message
    );
}

#[test]
fn npu_kokoro_slab_accounting_flat_across_lifecycle() {
    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_slab_accounting_flat_across_lifecycle: model absent");
        return;
    };
    let model_dir = model_path.parent().expect("model dir");
    let us_lex_path = model_dir.join("en-us/lexicon_full.json");
    let gb_lex_path = model_dir.join("en-gb/lexicon_full.json");
    let ph_us = if us_lex_path.is_file() {
        let bytes = fs::read(&us_lex_path).expect("read us lexicon");
        let lex = Lexicon::from_json_bytes(&bytes).expect("parse us lexicon");
        Some(Arc::new(EnglishPhonemizer::from_parts(
            EnglishAccent::Us,
            lex,
            None,
        )))
    } else {
        let lex =
            Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("mock us lex");
        Some(Arc::new(EnglishPhonemizer::from_parts(
            EnglishAccent::Us,
            lex,
            None,
        )))
    };
    let ph_gb = if gb_lex_path.is_file() {
        let bytes = fs::read(&gb_lex_path).expect("read gb lexicon");
        let lex = Lexicon::from_json_bytes(&bytes).expect("parse gb lexicon");
        Some(Arc::new(EnglishPhonemizer::from_parts(
            EnglishAccent::Gb,
            lex,
            None,
        )))
    } else {
        None
    };
    let frontend = KokoroTextFrontend::new(ph_us, ph_gb);

    let owner = make_host_sim_owner();
    owner.reset_sim_cache().expect("reset sim cache");

    let initial = owner.live_slab_stats().expect("initial slab stats");
    println!(
        "[lifecycle] initial: slabs={} bytes={}",
        initial.0, initial.1
    );
    assert_eq!(initial, (0, 0), "expected (0, 0) before model load");

    let use_gb = gb_lex_path.is_file();
    let voice_ids: &[&str] = if use_gb {
        &["af_heart", "bm_george", "bf_emma"]
    } else {
        &["af_heart", "am_adam", "af_bella"]
    };
    let make_voice = |id: &str| Voice {
        id: id.to_string(),
        name: id.to_string(),
        language: if id.starts_with('b') {
            "en-GB".to_string()
        } else {
            "en-US".to_string()
        },
    };
    let speak_once = |model: &mut KokoroEngineModel, text: &str, voice_id: &str| {
        let sent = Sentence {
            text: text.to_string(),
            text_start: 0,
            text_end: text.len(),
            segment: 0,
        };
        let voice = make_voice(voice_id);
        let mut speech = model.start(&sent, &voice, 1.0).expect("start speech");
        let mut sink = CollectSink(Vec::new());
        while speech.next(&mut sink).expect("next step").kind == StepKind::More {}
        assert!(
            !sink.0.is_empty(),
            "expected non-empty audio for {voice_id}"
        );
    };

    // 1. Load model and verify 2 weight slabs (front + decoder).
    let runner1 = NpuStageRunner::load_from_path(&model_path, voice_ids, Arc::clone(&owner), 2)
        .expect("load runner1");
    let (front_b, dec_b) = runner1.weight_slab_sizes();
    let after_load = owner.live_slab_stats().expect("after load stats");
    println!(
        "[lifecycle] after_load: slabs={} bytes={} (front={front_b} dec={dec_b})",
        after_load.0, after_load.1
    );
    assert_eq!(after_load, (2, front_b + dec_b));

    let info = ModelInfo {
        id: "kokoro-test".to_string(),
        name: "Kokoro Test".to_string(),
        family: "kokoro".to_string(),
        license: "Apache-2.0".to_string(),
        sample_rate: runner1.assets().sample_rate as i32,
        min_speed: KOKORO_MIN_SPEED,
        max_speed: KOKORO_MAX_SPEED,
        default_voice: voice_ids[0].to_string(),
        memory_bytes: 0,
        voices: voice_ids.iter().map(|id| make_voice(id)).collect(),
    };
    let mut model1 = KokoroEngineModel::new(info.clone(), Arc::new(runner1), frontend.clone());

    // 2. Repeated speaks (5 speaks of short text with af_heart).
    let mut steady = (0usize, 0usize);
    for i in 1..=5 {
        speak_once(&mut model1, "Hello.", voice_ids[0]);
        let st = owner.live_slab_stats().expect("speak stats");
        println!(
            "[lifecycle] speak_{i} ({}): slabs={} bytes={}",
            voice_ids[0], st.0, st.1
        );
        if i == 1 {
            assert_eq!(st.0, 3, "expected front + dec + workspace after speak 1");
            assert!(st.1 > after_load.1, "workspace slab should increase bytes");
            steady = st;
        } else {
            assert_eq!(
                st, steady,
                "slab stats drifted on repeated speak {i}: {st:?} != {steady:?}"
            );
        }
    }

    // 3. Voice switches (af_heart -> bm_george -> af_heart -> bf_emma).
    let switch_seq = [voice_ids[0], voice_ids[1], voice_ids[0], voice_ids[2]];
    for (idx, &vid) in switch_seq.iter().enumerate() {
        speak_once(&mut model1, "Hello.", vid);
        let st = owner.live_slab_stats().expect("voice switch stats");
        println!(
            "[lifecycle] voice_switch_{} ({vid}): slabs={} bytes={}",
            idx + 1,
            st.0,
            st.1
        );
        assert_eq!(
            st, steady,
            "slab stats drifted on voice switch {vid}: {st:?} != {steady:?}"
        );
    }

    // 4. Give-way / resume mid-speech, then speak again.
    {
        let text = "Hello.";
        let sent = Sentence {
            text: text.to_string(),
            text_start: 0,
            text_end: text.len(),
            segment: 0,
        };
        let voice = make_voice(voice_ids[0]);
        let mut speech = model1.start(&sent, &voice, 1.0).expect("start yr");
        let mut sink = CollectSink(Vec::new());
        let s1 = speech.next(&mut sink).expect("phase A");
        assert_eq!(s1.kind, StepKind::More);
        model1.on_yield().expect("model1 on_yield");
        let st_yield = owner.live_slab_stats().expect("yield stats");
        println!(
            "[lifecycle] during_yield: slabs={} bytes={}",
            st_yield.0, st_yield.1
        );
        assert_eq!(st_yield, steady);
        model1.on_resume().expect("on_resume");
        let s2 = speech.next(&mut sink).expect("phase B");
        assert_eq!(s2.kind, StepKind::Done);
        speak_once(&mut model1, "Hello.", voice_ids[0]);
        let st_after = owner.live_slab_stats().expect("after resume stats");
        println!(
            "[lifecycle] after_yield_resume: slabs={} bytes={}",
            st_after.0, st_after.1
        );
        assert_eq!(st_after, steady);
    }

    // 5. Model reload: drop -> (0, 0), reload fresh runner -> speak -> steady, drop -> (0, 0).
    drop(model1);
    let after_drop1 = owner.live_slab_stats().expect("after drop1 stats");
    println!(
        "[lifecycle] after_drop1: slabs={} bytes={}",
        after_drop1.0, after_drop1.1
    );
    assert_eq!(after_drop1, (0, 0), "expected (0, 0) after dropping model1");

    let runner2 = NpuStageRunner::load_from_path(&model_path, voice_ids, Arc::clone(&owner), 2)
        .expect("load runner2");
    let after_reload = owner.live_slab_stats().expect("after reload stats");
    println!(
        "[lifecycle] after_reload: slabs={} bytes={}",
        after_reload.0, after_reload.1
    );
    assert_eq!(after_reload, after_load);

    let mut model2 = KokoroEngineModel::new(info, Arc::new(runner2), frontend);
    speak_once(&mut model2, "Hello.", voice_ids[0]);
    let after_reload_speak = owner.live_slab_stats().expect("after reload speak stats");
    println!(
        "[lifecycle] after_reload_speak: slabs={} bytes={}",
        after_reload_speak.0, after_reload_speak.1
    );
    assert_eq!(after_reload_speak, steady);

    drop(model2);
    let after_drop2 = owner.live_slab_stats().expect("after drop2 stats");
    println!(
        "[lifecycle] after_drop2: slabs={} bytes={}",
        after_drop2.0, after_drop2.1
    );
    assert_eq!(after_drop2, (0, 0), "expected (0, 0) after dropping model2");

    let viols = owner.coherency_violations().expect("violations");
    println!("[lifecycle] coherency_violations={}", viols.len());
    assert!(
        viols.is_empty(),
        "expected 0 coherency/slab-bounds violations across lifecycle, got {}: {viols:#?}",
        viols.len()
    );
}

#[test]
fn kokoro_auto_nonfinite_inject_fails_over_cleanly() {
    let Some(model_path) = find_model_path() else {
        eprintln!("skipping kokoro_auto_nonfinite_inject_fails_over_cleanly: model absent");
        return;
    };

    let cpu_weights = KokoroWeights::load(&model_path).expect("load cpu weights");
    let sr = cpu_weights.assets.sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let cpu_runner: Arc<dyn KokoroStageRunner> = Arc::new(CpuStageRunner::new(cpu_weights, 2));

    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let text = "Hello.";
    let sent = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };

    for mode in [NpuInjectNonFinite::Inf, NpuInjectNonFinite::Nan] {
        let owner = make_host_sim_owner();
        let npu_runner = Arc::new(
            NpuStageRunner::load_from_path(&model_path, &["af_heart"], owner, 2)
                .expect("load NpuStageRunner")
                .with_test_inject_nonfinite(mode),
        );
        let mut npu_model = KokoroEngineModel::new(info.clone(), npu_runner, frontend.clone());
        let mut speech = npu_model.start(&sent, &voice, 1.0).expect("start");
        let mut sink = CollectSink(Vec::new());
        let step1 = speech.next(&mut sink).expect("phase A frontend");
        assert_eq!(step1.kind, StepKind::More);
        let snap = speech.progress();

        let err = match speech.next(&mut sink) {
            Ok(_) => panic!("expected Backend non-finite error for {mode:?}"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
        assert!(
            err.message.contains("non-finite"),
            "expected non-finite message for {mode:?}, got: {}",
            err.message
        );

        let mut cpu_model =
            KokoroEngineModel::new(info.clone(), Arc::clone(&cpu_runner), frontend.clone());
        let mut speech_cpu = cpu_model.resume(&snap).expect("cpu resume");
        while speech_cpu.next(&mut sink).expect("cpu step").kind == StepKind::More {}
        assert!(
            !sink.0.is_empty(),
            "expected non-empty fallback audio for {mode:?}"
        );
    }
}

#[test]
fn npu_kokoro_single_engine_vtcm_handover_idle_and_mid_speech() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!(
            "skipping npu_kokoro_single_engine_vtcm_handover_idle_and_mid_speech: model absent"
        );
        return;
    };

    let owner = make_host_sim_owner();
    let runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load NpuStageRunner"),
    );
    let sr = runner.assets().sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let text = "Hello.";
    let sent0 = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };
    let sent1 = Sentence {
        text: text.to_string(),
        text_start: 7,
        text_end: 13,
        segment: 1,
    };

    // Addendum: freshly loaded-but-silent Siren MUST NOT hold VTCM!
    assert!(
        !is_sim_vtcm_held(),
        "loaded-but-silent Siren must not hold VTCM"
    );
    assert_eq!(owner.active_client_count(), 0);
    {
        let ext_silent =
            SimExternalVtcmLease::try_acquire().expect("external lease must succeed after load");
        drop(ext_silent);
    }

    let mut model = KokoroEngineModel::new(info, runner, frontend);

    // Baseline uninterrupted synthesis using on_speak_start/on_speak_end.
    let t_acq = Instant::now();
    model.on_speak_start().expect("on_speak_start baseline");
    let reacquire_free_ms = t_acq.elapsed().as_secs_f64() * 1000.0;
    assert!(is_sim_vtcm_held());
    assert!(SimExternalVtcmLease::try_acquire().is_none());
    let init_after_start = owner.dsp_init_count();

    let mut base_speech = model.start(&sent0, &voice, 1.0).expect("baseline start");
    let mut base_sink = CollectSink(Vec::new());
    while base_speech
        .next(&mut base_sink)
        .expect("baseline next")
        .kind
        == StepKind::More
    {}
    assert!(!base_sink.0.is_empty());
    drop(base_speech);

    // Keep VTCM warm BETWEEN sentence 0 and sentence 1 of the SAME speak!
    assert!(
        is_sim_vtcm_held(),
        "VTCM must stay held between sentences of one speak"
    );
    assert_eq!(
        owner.dsp_init_count(),
        init_after_start,
        "must not re-acquire VTCM between sentences of one speak"
    );
    let mut sp_s1 = model.start(&sent1, &voice, 1.0).expect("sent1 start");
    let mut sink_s1 = CollectSink(Vec::new());
    while sp_s1.next(&mut sink_s1).expect("sent1 next").kind == StepKind::More {}
    assert_eq!(owner.dsp_init_count(), init_after_start);
    drop(sp_s1);

    // End of speak frees VTCM immediately!
    let t_free = Instant::now();
    model.on_speak_end();
    let free_ms = t_free.elapsed().as_secs_f64() * 1000.0;
    assert!(
        !is_sim_vtcm_held(),
        "VTCM must be freed immediately at end of speak"
    );
    assert_eq!(owner.active_client_count(), 0);
    assert!(owner.coherency_violations().unwrap().is_empty());
    eprintln!(
        "HOSTSIM_HANDOVER_TIMING reacquire_free_ms={reacquire_free_ms:.2} speak_end_free_ms={free_ms:.2}"
    );

    // Repeated idle yield is harmless and never underflows.
    model.on_yield().expect("model on_yield");
    model.on_yield().expect("model on_yield");
    assert!(!is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 0);

    // Idle resume keeps VTCM free until next on_speak_start().
    model.on_resume().expect("idle resume");
    assert!(
        !is_sim_vtcm_held(),
        "idle resume must stay lazy until on_speak_start"
    );

    // External client holds VTCM for 150 ms then drops; on_speak_start waits and succeeds cleanly.
    let ext = SimExternalVtcmLease::try_acquire().expect("external lease must succeed when silent");
    let dropper = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(150));
        drop(ext);
    });
    let t_resume = Instant::now();
    model
        .on_speak_start()
        .expect("on_speak_start after external lease drops");
    let reacquire_after_150ms_ms = t_resume.elapsed().as_secs_f64() * 1000.0;
    dropper.join().unwrap();
    eprintln!(
        "HOSTSIM_HANDOVER_TIMING reacquire_after_150ms_hold_ms={reacquire_after_150ms_ms:.2}"
    );
    assert!(is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 1);
    assert!(SimExternalVtcmLease::try_acquire().is_none());

    // Mid-speech yield -> external acquire/drop -> resume -> bit-identical audio & 0 violations.
    owner.clear_coherency_violations().unwrap();
    let mut speech_yr = model.start(&sent0, &voice, 1.0).expect("yr start");
    let mut sink_yr = CollectSink(Vec::new());
    let step1 = speech_yr.next(&mut sink_yr).expect("phase A");
    assert_eq!(step1.kind, StepKind::More);

    let t_yield = Instant::now();
    model.on_yield().expect("model on_yield");
    let yield_ms = t_yield.elapsed().as_secs_f64() * 1000.0;
    assert!(!is_sim_vtcm_held());
    let ext_mid = SimExternalVtcmLease::try_acquire().expect("external lease mid-speech");
    drop(ext_mid);

    let t_res_free = Instant::now();
    model.on_resume().expect("resume mid-speech");
    let resume_free_ms = t_res_free.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "HOSTSIM_HANDOVER_TIMING mid_speech_yield_ms={yield_ms:.2} mid_speech_resume_free_ms={resume_free_ms:.2}"
    );
    assert!(is_sim_vtcm_held());

    while speech_yr.next(&mut sink_yr).expect("phase B").kind == StepKind::More {}
    assert_eq!(
        sink_yr.0, base_sink.0,
        "handover altered synthesized audio samples"
    );
    let viols = owner.coherency_violations().unwrap();
    assert!(
        viols.is_empty(),
        "HostSim coherency violations after handover: {viols:?}"
    );
    drop(speech_yr);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());

    // Cancel mid-speech -> on_speak_end frees VTCM immediately.
    model.on_speak_start().expect("cancel speak start");
    let mut speech_c = model.start(&sent0, &voice, 1.0).expect("cancel start");
    let mut sink_c = CollectSink(Vec::new());
    assert_eq!(
        speech_c.next(&mut sink_c).expect("cancel step1").kind,
        StepKind::More
    );
    assert!(is_sim_vtcm_held());
    drop(speech_c);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held(), "cancelled speak must free VTCM");

    // Failed speak (injected non-finite error) -> on_speak_end frees VTCM immediately.
    let fail_runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load fail runner")
            .with_test_inject_nonfinite(NpuInjectNonFinite::Nan),
    );
    let mut fail_model = KokoroEngineModel::new(
        make_test_info(sr, "af_heart"),
        fail_runner,
        KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).unwrap(),
                None,
            ))),
            None,
        ),
    );
    fail_model.on_speak_start().expect("fail speak start");
    let mut fail_sp = fail_model.start(&sent0, &voice, 1.0).expect("fail start");
    let mut fail_sink = CollectSink(Vec::new());
    let _ = fail_sp.next(&mut fail_sink).expect("fail step1");
    assert!(fail_sp.next(&mut fail_sink).is_err());
    drop(fail_sp);
    fail_model.on_speak_end();
    assert!(!is_sim_vtcm_held(), "failed speak must free VTCM");

    // L2: Direct non-Engine stage call lazily acquires and immediately releases VTCM.
    {
        let mut sp_direct = model.start(&sent0, &voice, 1.0).expect("direct start");
        let mut sink_direct = CollectSink(Vec::new());
        assert_eq!(
            sp_direct.next(&mut sink_direct).expect("direct step").kind,
            StepKind::More
        );
        assert!(
            !is_sim_vtcm_held(),
            "L2: direct NpuStageRunner call outside on_speak_start must release VTCM on return"
        );
        assert_eq!(owner.active_client_count(), 0);
        drop(sp_direct);
    }

    // Drop models -> VTCM remains free and RO slabs cleaned up.
    drop(fail_model);
    drop(model);
    assert!(!is_sim_vtcm_held());
    assert!(SimExternalVtcmLease::try_acquire().is_some());
}

#[test]
fn npu_kokoro_two_engines_shared_owner_vtcm_handover() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_two_engines_shared_owner_vtcm_handover: model absent");
        return;
    };

    let owner = make_host_sim_owner();
    let runner_a = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load runner A"),
    );
    let runner_b = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load runner B"),
    );
    // Both loaded-but-silent engines hold zero active leases and zero VTCM.
    assert_eq!(owner.active_client_count(), 0);
    assert!(!is_sim_vtcm_held());

    let sr = runner_a.assets().sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let sent = Sentence {
        text: "Hello.".to_string(),
        text_start: 0,
        text_end: 6,
        segment: 0,
    };

    let mut model_a = KokoroEngineModel::new(info.clone(), runner_a, frontend.clone());
    let mut model_b = KokoroEngineModel::new(info, runner_b, frontend);

    // Baseline audio on A.
    model_a.on_speak_start().expect("A speak start");
    let mut base_speech = model_a.start(&sent, &voice, 1.0).expect("baseline start");
    let mut base_sink = CollectSink(Vec::new());
    while base_speech
        .next(&mut base_sink)
        .expect("baseline next")
        .kind
        == StepKind::More
    {}
    drop(base_speech);
    model_a.on_speak_end();
    assert!(!is_sim_vtcm_held());

    // A and B both start speaking -> A yields while B is speaking -> VTCM stays held, B finishes bit-identically.
    model_a.on_speak_start().expect("A start");
    model_b.on_speak_start().expect("B start");
    assert_eq!(owner.active_client_count(), 2);
    assert!(is_sim_vtcm_held());

    let mut sp_b = model_b.start(&sent, &voice, 1.0).expect("start B");
    let mut sink_b = CollectSink(Vec::new());
    assert_eq!(
        sp_b.next(&mut sink_b).expect("B step1").kind,
        StepKind::More
    );
    model_a.on_yield().expect("model_a on_yield");
    assert!(is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 1);
    assert!(SimExternalVtcmLease::try_acquire().is_none());
    while sp_b.next(&mut sink_b).expect("B rest").kind == StepKind::More {}
    assert_eq!(sink_b.0, base_sink.0);
    assert!(owner.coherency_violations().unwrap().is_empty());
    drop(sp_b);

    // B finishes speak -> VTCM is freed and external client succeeds.
    model_b.on_speak_end();
    assert!(!is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 0);
    let ext = SimExternalVtcmLease::try_acquire().expect("external lease after A+B release");
    drop(ext);

    // A resumes after yield, starts speaking again, and speaks bit-identically (all live RO slabs re-registered).
    model_a.on_resume().expect("A resume after yield");
    model_a.on_speak_start().expect("A speak start 2");
    let mut sp_a = model_a.start(&sent, &voice, 1.0).expect("start A");
    let mut sink_a = CollectSink(Vec::new());
    while sp_a.next(&mut sink_a).expect("A next").kind == StepKind::More {}
    assert_eq!(sink_a.0, base_sink.0);
    assert!(owner.coherency_violations().unwrap().is_empty());
    drop(sp_a);
    model_a.on_speak_end();

    // B acquires, A yields, then B UNLOADS -> VTCM must be freed immediately!
    model_b.on_speak_start().expect("B start 2");
    model_a.on_yield().expect("model_a on_yield");
    assert!(is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 1);
    drop(model_b);
    assert!(!is_sim_vtcm_held());
    assert_eq!(owner.active_client_count(), 0);
    let ext2 = SimExternalVtcmLease::try_acquire().expect("external lease after B unload");
    drop(ext2);

    // A resumes cleanly after B unloaded (no dangling VA re-registration!).
    model_a.on_resume().expect("A resume after B unload");
    model_a.on_speak_start().expect("A start after B unload");
    let mut sp_a2 = model_a.start(&sent, &voice, 1.0).expect("start A2");
    let mut sink_a2 = CollectSink(Vec::new());
    while sp_a2.next(&mut sink_a2).expect("A2 next").kind == StepKind::More {}
    assert_eq!(sink_a2.0, base_sink.0);
    assert!(owner.coherency_violations().unwrap().is_empty());
    drop(sp_a2);
    model_a.on_speak_end();
    assert!(!is_sim_vtcm_held());
}

#[test]
fn npu_kokoro_resume_while_vtcm_held_times_out_and_auto_falls_back() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!(
            "skipping npu_kokoro_resume_while_vtcm_held_times_out_and_auto_falls_back: model absent"
        );
        return;
    };

    let cpu_weights = KokoroWeights::load(&model_path).expect("load cpu weights");
    let owner = make_host_sim_owner();
    let runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load NpuStageRunner"),
    );
    let sr = cpu_weights.assets.sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let sent = Sentence {
        text: "Hello.".to_string(),
        text_start: 0,
        text_end: 6,
        segment: 0,
    };

    let cpu_runner: Arc<dyn KokoroStageRunner> = Arc::new(CpuStageRunner::new(cpu_weights, 2));
    let mut npu_model = KokoroEngineModel::new(info.clone(), runner, frontend.clone());

    // Capture baseline audio length.
    npu_model.on_speak_start().expect("baseline speak start");
    let mut base_sp = npu_model.start(&sent, &voice, 1.0).expect("baseline start");
    let mut base_sink = CollectSink(Vec::new());
    while base_sp.next(&mut base_sink).expect("baseline next").kind == StepKind::More {}
    drop(base_sp);
    npu_model.on_speak_end();
    assert!(!is_sim_vtcm_held());

    // Mid-speech yield, then external client HOLDS VTCM across resume attempt.
    npu_model.on_speak_start().expect("yr speak start");
    let mut sp = npu_model.start(&sent, &voice, 1.0).expect("start");
    let mut sink = CollectSink(Vec::new());
    assert_eq!(sp.next(&mut sink).expect("phase A").kind, StepKind::More);
    let snap = sp.progress();
    npu_model.on_yield().expect("npu_model on_yield");
    assert!(!is_sim_vtcm_held());

    let ext = SimExternalVtcmLease::try_acquire().expect("external client acquires VTCM");
    let t0 = Instant::now();
    let err = npu_model
        .on_resume()
        .expect_err("resume must fail while VTCM held");
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(
        elapsed < Duration::from_millis(1_200),
        "resume wait exceeded bound: {elapsed:?}"
    );
    assert!(
        !owner.is_poisoned(),
        "VTCM busy timeout must NOT poison shared NpuOwner"
    );

    // Fallback to CPU finishes cleanly with zero lost/repeated samples.
    let mut cpu_model = KokoroEngineModel::new(info, cpu_runner, frontend);
    let mut cpu_sp = cpu_model.resume(&snap).expect("cpu resume");
    while cpu_sp.next(&mut sink).expect("cpu step").kind == StepKind::More {}
    assert_eq!(sink.0.len(), base_sink.0.len());
    drop(sp);
    npu_model.on_speak_end();

    // Once external client releases VTCM, clear the latched yield flag (as Engine
    // does after fallback exit / before re-probe) and start cleanly on the same owner.
    drop(ext);
    npu_model.on_clear_yield_idle();
    npu_model
        .on_speak_start()
        .expect("on_speak_start succeeds once VTCM freed");
    assert!(is_sim_vtcm_held());
    let mut sp_after = npu_model.start(&sent, &voice, 1.0).expect("start after");
    let mut sink_after = CollectSink(Vec::new());
    while sp_after.next(&mut sink_after).expect("next after").kind == StepKind::More {}
    assert_eq!(sink_after.0, base_sink.0);
    assert!(owner.coherency_violations().unwrap().is_empty());
    drop(sp_after);
    npu_model.on_speak_end();
    assert!(!is_sim_vtcm_held());
}

#[test]
fn npu_kokoro_yield_racing_depth2_prefetch() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_yield_racing_depth2_prefetch: model absent");
        return;
    };

    let owner = make_host_sim_owner();
    let runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load NpuStageRunner"),
    );
    let sr = runner.assets().sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let sent0 = Sentence {
        text: "Hello.".to_string(),
        text_start: 0,
        text_end: 6,
        segment: 0,
    };
    let sent1 = Sentence {
        text: "Hello.".to_string(),
        text_start: 7,
        text_end: 13,
        segment: 1,
    };

    let mut model = KokoroEngineModel::new(info, runner, frontend).with_npu_depth2(true);
    model.on_speak_start().expect("depth2 speak start");
    model.set_next_sentence(Some(&sent1), &voice, 1.0);
    model.set_next_next_sentence(Some("Hello."), "af_heart", 1.0);
    let mut sp = model.start(&sent0, &voice, 1.0).expect("start with depth2");
    let mut sink = CollectSink(Vec::new());
    let st = sp.next(&mut sink).expect("step0");
    assert_eq!(st.kind, StepKind::More);

    // Yield immediately while depth-2 background prefetch may be active.
    model.on_yield().expect("model on_yield");
    assert!(!is_sim_vtcm_held());
    assert!(SimExternalVtcmLease::try_acquire().is_some());
    assert!(!owner.is_poisoned());
    assert!(owner.coherency_violations().unwrap().is_empty());

    // Resume and confirm synthesis completes cleanly with 0 violations.
    model.on_resume().expect("resume after depth2 yield");
    while sp.next(&mut sink).expect("resume step").kind == StepKind::More {}
    assert!(!sink.0.is_empty());
    assert!(owner.coherency_violations().unwrap().is_empty());
    drop(sp);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());
}

#[test]
fn npu_kokoro_idle_yield_holds_speak_until_resume_or_cancel() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!(
            "skipping npu_kokoro_idle_yield_holds_speak_until_resume_or_cancel: model absent"
        );
        return;
    };

    let owner = make_host_sim_owner();
    let runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load NpuStageRunner"),
    );
    let sr = runner.assets().sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let sent = Sentence {
        text: "Hello.".to_string(),
        text_start: 0,
        text_end: 6,
        segment: 0,
    };

    // Baseline PCM.
    let runner_dyn: Arc<dyn KokoroStageRunner> = Arc::clone(&runner) as Arc<dyn KokoroStageRunner>;
    let mut model = KokoroEngineModel::new(info, runner_dyn, frontend);
    model.on_speak_start().expect("baseline speak start");
    let mut sp_base = model.start(&sent, &voice, 1.0).expect("baseline start");
    let mut base_sink = CollectSink(Vec::new());
    while sp_base.next(&mut base_sink).expect("baseline next").kind == StepKind::More {}
    drop(sp_base);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());

    // Direct runner.on_speak_start() while runner.on_yield() is active must fail
    // without initializing DSP or acquiring VTCM.
    runner.on_yield().expect("runner yield");
    let err = runner
        .on_speak_start()
        .expect_err("runner.on_speak_start must fail while yielded");
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());
    assert!(SimExternalVtcmLease::try_acquire().is_some());

    // Same through KokoroEngineModel: on_speak_start fails while yielded, stays free until on_resume.
    model.on_yield().expect("model yield");
    assert!(model.on_speak_start().is_err());
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());

    // H1: non-acquiring on_clear_yield_idle clears yielded flag without taking VTCM,
    // allowing a subsequent on_speak_start() to succeed.
    model.on_clear_yield_idle();
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());
    model
        .on_speak_start()
        .expect("on_speak_start after on_clear_yield_idle");
    assert!(is_sim_vtcm_held());
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());

    // Explicit on_yield -> on_resume clears yielded flag (lazily on idle resume), then on_speak_start
    // succeeds and produces bit-identical PCM.
    model.on_yield().expect("model yield 2");
    assert!(model.on_speak_start().is_err());
    model.on_resume().expect("model idle resume");
    assert!(!is_sim_vtcm_held());
    model
        .on_speak_start()
        .expect("on_speak_start after explicit on_resume");
    assert!(is_sim_vtcm_held());
    let mut sp = model.start(&sent, &voice, 1.0).expect("start after resume");
    let mut sink = CollectSink(Vec::new());
    while sp.next(&mut sink).expect("next after resume").kind == StepKind::More {}
    assert_eq!(sink.0, base_sink.0);
    drop(sp);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());
    assert!(!owner.is_poisoned());
    assert!(owner.coherency_violations().unwrap().is_empty());
}

#[test]
fn npu_kokoro_busy_wait_limits_and_recovery_hostsim() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let Some(model_path) = find_model_path() else {
        eprintln!("skipping npu_kokoro_busy_wait_limits_and_recovery_hostsim: model absent");
        return;
    };
    let owner = make_host_sim_owner();
    let runner = Arc::new(
        NpuStageRunner::load_from_path(&model_path, &["af_heart"], Arc::clone(&owner), 2)
            .expect("load NpuStageRunner"),
    );
    let sr = runner.assets().sample_rate;
    let info = make_test_info(sr, "af_heart");
    let voice = info.voices[0].clone();
    let lex =
        Lexicon::from_json_bytes(br#"{"hello": "h\u0259l\u02c8O"}"#).expect("tiny mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    let frontend = KokoroTextFrontend::new(Some(ph), None);
    let sent = Sentence {
        text: "Hello.".to_string(),
        text_start: 0,
        text_end: 6,
        segment: 0,
    };
    let runner_dyn: Arc<dyn KokoroStageRunner> = Arc::clone(&runner) as Arc<dyn KokoroStageRunner>;
    let mut model = KokoroEngineModel::new(info, runner_dyn, frontend);

    // Baseline PCM on free NPU (warms lazy workspace slab before recording baseline).
    model.on_speak_start().expect("baseline on_speak_start");
    let mut sp0 = model.start(&sent, &voice, 1.0).expect("baseline start");
    let mut base_sink = CollectSink(Vec::new());
    while sp0.next(&mut base_sink).expect("baseline next").kind == StepKind::More {}
    drop(sp0);
    model.on_speak_end();
    assert!(!is_sim_vtcm_held());
    let slab_baseline = owner.live_slab_stats().expect("slab stats baseline");

    // Measure HostSim busy wait timings for 0.5 / 1.0 / 2.0 / 3.0 s caps.
    let ext = SimExternalVtcmLease::try_acquire().expect("external VTCM hold");
    for cap_ms in [500u64, 1_000, 2_000, 3_000] {
        let cap = Duration::from_millis(cap_ms);
        let t0 = Instant::now();
        let err = model
            .on_speak_start_with_wait(Some(cap))
            .expect_err("must return Busy while external VTCM lease is held");
        let elapsed = t0.elapsed();
        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        eprintln!(
            "hostsim_busy_wait cap_ms={cap_ms} status={} elapsed_ms={elapsed_ms:.2}",
            err.status.as_str(),
        );
        assert_eq!(err.status, SirenStatus::NpuBusy);
        assert!(
            elapsed_ms >= (cap_ms as f64 - 20.0) && elapsed_ms <= (cap_ms as f64 + 350.0),
            "hostsim busy wait cap_ms={cap_ms} out of bounds: {elapsed_ms:.2} ms"
        );
        assert!(!owner.is_poisoned());
    }
    drop(ext);

    // Recovery after release: bit-identical PCM, flat slabs, 0 coherency violations.
    model.on_speak_start().expect("recovery on_speak_start");
    let mut sp1 = model.start(&sent, &voice, 1.0).expect("recovery start");
    let mut rec_sink = CollectSink(Vec::new());
    while sp1.next(&mut rec_sink).expect("recovery next").kind == StepKind::More {}
    drop(sp1);
    model.on_speak_end();

    assert_eq!(
        rec_sink.0, base_sink.0,
        "PCM must be bit-identical after busy recovery"
    );
    assert_eq!(
        owner.live_slab_stats().expect("slab stats after"),
        slab_baseline
    );
    assert!(owner.coherency_violations().unwrap().is_empty());
    assert!(!is_sim_vtcm_held());
}
