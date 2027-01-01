// SPDX-License-Identifier: MIT

//! Standalone 1D convolution microbenchmark on real captured Kokoro decoder activations.
//!
//! Never logs spoken text or phonemes — only layer names, shapes, timings, and
//! numerical error statistics against an exact FP64 reference.

use std::fs;
use std::time::Instant;

use siren_core::package::load_package;
use siren_core::sentences::split_sentences_for_language;
use siren_core::split::split_text_by;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::conv::fast_1d::{
    FastConvMode, FastConvScratch, conv1d_fast_1d_streaming_with_scratch, fast_conv1d_gemm_macs,
};
use siren_cpu::conv::{Conv1dParams, conv1d_f32};
use siren_cpu::stft::StftPlan;

use crate::ConvBenchConfig;

use super::decoder;
use super::family::{
    KOKORO_DEFAULT_SEED, KOKORO_PIECE_MAX_PHONEMES, KokoroTextFrontend, classify_package_voices,
    has_spoken_phoneme, load_external_voices,
};
use super::stages;
use super::weights::{
    KOKORO_HOP, KOKORO_N_FFT, KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM, KokoroWeights,
};

struct ErrorStats {
    max_abs_err: f64,
    rmse: f64,
    rel_l2: f64,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn compute_f64_ref_slice(
    cap: &decoder::CapturedConv1d,
    t_start: usize,
    t_ref: usize,
    threads: usize,
) -> Vec<f64> {
    let c_in = cap.c_in;
    let c_out = cap.c_out;
    let t = cap.t;
    let k = cap.kernel;
    let p = cap.padding;
    let d = cap.dilation;
    let mut ref_out = vec![0.0f64; c_out * t_ref];
    let x = &cap.x;
    let w = &cap.weight;
    let bias = cap.bias.as_deref();

    let n_threads = threads.clamp(1, 8).min(c_out.max(1));
    let oc_per_thread = c_out.div_ceil(n_threads);
    let chunk_elems = oc_per_thread * t_ref;

    std::thread::scope(|s| {
        for (ti_idx, slice) in ref_out.chunks_mut(chunk_elems).enumerate() {
            let oc_base = ti_idx * oc_per_thread;
            s.spawn(move || {
                for (oc_local, row) in slice.chunks_mut(t_ref).enumerate() {
                    let oc = oc_base + oc_local;
                    let bv = bias.map_or(0.0f64, |b| b[oc] as f64);
                    let w_oc = &w[oc * c_in * k..(oc + 1) * c_in * k];
                    for (r, slot) in row.iter_mut().enumerate() {
                        let to = t_start + r;
                        let mut acc = bv;
                        for ic in 0..c_in {
                            let x_ic = &x[ic * t..(ic + 1) * t];
                            let w_ic = &w_oc[ic * k..(ic + 1) * k];
                            for ki in 0..k {
                                let pos = to + ki * d;
                                if pos >= p {
                                    let ti = pos - p;
                                    if ti < t {
                                        acc += (x_ic[ti] as f64) * (w_ic[ki] as f64);
                                    }
                                }
                            }
                        }
                        *slot = acc;
                    }
                }
            });
        }
    });
    ref_out
}

fn compare_slice_vs_f64(
    got: &[f32],
    c: usize,
    t: usize,
    t_start: usize,
    t_ref: usize,
    ref_f64: &[f64],
) -> ErrorStats {
    let mut max_abs = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let count = (c * t_ref).max(1) as f64;
    for oc in 0..c {
        let g_row = &got[oc * t + t_start..oc * t + t_start + t_ref];
        let r_row = &ref_f64[oc * t_ref..(oc + 1) * t_ref];
        for (&gv, &rv) in g_row.iter().zip(r_row.iter()) {
            let diff = gv as f64 - rv;
            let ad = diff.abs();
            if ad > max_abs {
                max_abs = ad;
            }
            err_sq += diff * diff;
            ref_sq += rv * rv;
        }
    }
    let rmse = (err_sq / count).sqrt();
    let rel_l2 = if ref_sq > 0.0 {
        (err_sq / ref_sq).sqrt()
    } else {
        err_sq.sqrt()
    };
    ErrorStats {
        max_abs_err: max_abs,
        rmse,
        rel_l2,
    }
}

fn has_non_finite(values: &[f32]) -> bool {
    values.iter().any(|v| !v.is_finite())
}

fn emit_summary(
    all_accuracy_passed: bool,
    has_non_finite: bool,
    failed_count: usize,
    elapsed_ms: f64,
    n_frames: usize,
) {
    println!(
        "{{\"conv_bench_summary\":true,\"all_accuracy_passed\":{},\"has_non_finite\":{},\"failed_count\":{},\"elapsed_ms\":{:.3},\"n_frames\":{}}}",
        all_accuracy_passed, has_non_finite, failed_count, elapsed_ms, n_frames,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_row(
    cap: &decoder::CapturedConv1d,
    mode_name: &str,
    direct_gmac: f64,
    gemm_gmac: f64,
    cache_kb: f64,
    w_prep_ms: f64,
    xform_ms: f64,
    gemm_ms: f64,
    wall_steady_ms: f64,
    is_cached: bool,
    direct_wall_ms: f64,
    err: &ErrorStats,
    row_pass: bool,
    row_has_non_finite: bool,
) {
    let wall_1call_incl_prep_ms = if is_cached {
        wall_steady_ms + w_prep_ms
    } else {
        wall_steady_ms
    };
    let wall_4sent_incl_prep_ms = if is_cached {
        wall_steady_ms + w_prep_ms / 4.0
    } else {
        wall_steady_ms
    };
    let eff_gmac_s_1call_incl_prep = if wall_1call_incl_prep_ms > 0.0 {
        direct_gmac / (wall_1call_incl_prep_ms * 1e-3)
    } else {
        0.0
    };
    let eff_gmac_s_4sent_incl_prep = if wall_4sent_incl_prep_ms > 0.0 {
        direct_gmac / (wall_4sent_incl_prep_ms * 1e-3)
    } else {
        0.0
    };
    let eff_gmac_s_steady = if wall_steady_ms > 0.0 {
        direct_gmac / (wall_steady_ms * 1e-3)
    } else {
        0.0
    };
    let gemm_gmac_s = if gemm_ms > 0.0 {
        gemm_gmac / (gemm_ms * 1e-3)
    } else {
        0.0
    };
    let speedup_1call_incl_prep = if wall_1call_incl_prep_ms > 0.0 {
        direct_wall_ms / wall_1call_incl_prep_ms
    } else {
        0.0
    };
    let speedup_4sent_incl_prep = if wall_4sent_incl_prep_ms > 0.0 {
        direct_wall_ms / wall_4sent_incl_prep_ms
    } else {
        0.0
    };
    let speedup_steady = if wall_steady_ms > 0.0 {
        direct_wall_ms / wall_steady_ms
    } else {
        0.0
    };
    println!(
        "{{\"conv_bench\":true,\"layer\":\"{}\",\"c_in\":{},\"c_out\":{},\"t\":{},\"k\":{},\"d\":{},\"mode\":\"{}\",\"direct_gmac\":{:.6},\"gemm_gmac\":{:.6},\"cache_kb\":{:.1},\"w_prep_ms\":{:.3},\"xform_ms\":{:.3},\"gemm_ms\":{:.3},\"wall_steady_ms\":{:.3},\"wall_1call_incl_prep_ms\":{:.3},\"wall_4sent_incl_prep_ms\":{:.3},\"eff_gmac_s_1call_incl_prep\":{:.3},\"eff_gmac_s_4sent_incl_prep\":{:.3},\"eff_gmac_s_steady\":{:.3},\"gemm_gmac_s\":{:.3},\"speedup_1call_incl_prep\":{:.3},\"speedup_4sent_incl_prep\":{:.3},\"speedup_steady\":{:.3},\"max_abs_err_fp64\":{:.6e},\"rmse_fp64\":{:.6e},\"rel_l2_fp64\":{:.6e},\"pass\":{},\"has_non_finite\":{}}}",
        cap.layer,
        cap.c_in,
        cap.c_out,
        cap.t,
        cap.kernel,
        cap.dilation,
        mode_name,
        direct_gmac,
        gemm_gmac,
        cache_kb,
        w_prep_ms,
        xform_ms,
        gemm_ms,
        wall_steady_ms,
        wall_1call_incl_prep_ms,
        wall_4sent_incl_prep_ms,
        eff_gmac_s_1call_incl_prep,
        eff_gmac_s_4sent_incl_prep,
        eff_gmac_s_steady,
        gemm_gmac_s,
        speedup_1call_incl_prep,
        speedup_4sent_incl_prep,
        speedup_steady,
        err.max_abs_err,
        err.rmse,
        err.rel_l2,
        row_pass,
        row_has_non_finite,
    );
}

pub(crate) fn run_conv_bench(cfg: &ConvBenchConfig) -> SirenResult<bool> {
    let t_total = Instant::now();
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
    let text = fs::read_to_string(&cfg.text_file).map_err(|e| {
        SirenError::model_invalid(format!(
            "failed to read text file '{}': {e}",
            cfg.text_file.display()
        ))
    })?;
    let threads = cfg.threads.clamp(1, 8) as usize;
    let repeats = cfg.repeats.max(1);

    let classified = classify_package_voices(&package)?;
    let external_voices = load_external_voices(&classified.external_voice_files)?;
    let frontend = KokoroTextFrontend::load_package(&package)?;
    let mut weights = KokoroWeights::load(&model_file.resolved_path)?;
    for (id, table) in external_voices {
        weights.assets.insert_voice(id, table)?;
    }
    let pool = CpuPool::new(threads);
    let stft_plan = StftPlan::new(KOKORO_N_FFT, KOKORO_HOP);

    let spans = split_sentences_for_language(&text, &voice_meta.language);
    let mut best_piece: Option<(usize, String)> = None;
    for span in &spans {
        let sent_text = span.slice(&text);
        let (phonemes, _) = frontend.phonemize_for_language(sent_text, &voice_meta.language)?;
        if !has_spoken_phoneme(&phonemes) {
            continue;
        }
        let pieces: Vec<String> = split_text_by(&phonemes, |piece| {
            weights.assets.recognized_count(piece) <= KOKORO_PIECE_MAX_PHONEMES
        })
        .into_iter()
        .map(|sp| sp.slice(&phonemes))
        .filter(|piece| weights.assets.recognized_count(piece) > 0 && has_spoken_phoneme(piece))
        .map(ToOwned::to_owned)
        .collect();
        for p in pieces {
            let cnt = weights.assets.recognized_count(&p);
            if best_piece
                .as_ref()
                .is_none_or(|(best_cnt, _)| cnt > *best_cnt)
            {
                best_piece = Some((cnt, p));
            }
        }
    }
    let piece = best_piece
        .map(|(_, p)| p)
        .ok_or_else(|| SirenError::invalid_use("no spoken phonemes found in --text-file"))?;

    let (tokens, _) = weights.assets.tokenize_with_pads(&piece)?;
    let n_tok = tokens.len();
    let style_row = weights.assets.select_style(&voice_id, n_tok - 2)?;
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    let bert = stages::run_bert(&pool, &weights.bert, &tokens);
    let text_cnn = stages::run_text_cnn(&pool, &weights.text, &tokens);
    let pros = stages::run_prosody(
        &pool,
        &weights.prosody,
        &weights.text,
        &bert,
        &text_cnn,
        n_tok,
        style_pred,
        1.0,
    )?;
    let (f0, n) = stages::run_f0n(&pool, &weights.f0n, &pros.shared, pros.n_frames, style_pred);
    let (_har_src, har, n_har) = stages::run_har_source(
        &pool,
        &stft_plan,
        &weights.decoder.generator.m_source_weight,
        weights.decoder.generator.m_source_bias,
        &f0,
        None,
        KOKORO_DEFAULT_SEED,
    )?;

    let captures = decoder::run_decoder_with_conv_captures(
        &pool,
        &weights.decoder,
        &pros.asr,
        pros.n_frames,
        &f0,
        &n,
        &har,
        n_har,
        style_dec,
    );
    if captures.is_empty() {
        return Err(SirenError::internal("no decoder conv layers were captured"));
    }

    let mut all_accuracy_passed = true;
    let mut failed_count = 0usize;
    let mut scratch = FastConvScratch::new();

    for cap in &captures {
        let params = Conv1dParams {
            stride: 1,
            padding: cap.padding,
            dilation: cap.dilation,
            groups: 1,
        };
        let t_ref = 128usize.min(cap.t);
        let t_start = (cap.t - t_ref) / 2;
        let ref_f64 = compute_f64_ref_slice(cap, t_start, t_ref, threads);
        let direct_gmac =
            (cap.c_in as f64) * (cap.c_out as f64) * (cap.kernel as f64) * (cap.t as f64) / 1e9;
        let mut out = vec![0.0f32; cap.c_out * cap.t];

        // 1. Direct FP32 baseline.
        conv1d_f32(
            &pool,
            &cap.x,
            cap.c_in,
            cap.t,
            &cap.weight,
            cap.bias.as_deref(),
            cap.c_out,
            cap.kernel,
            params,
            &mut out,
        );
        let mut direct_times = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let t0 = Instant::now();
            conv1d_f32(
                &pool,
                &cap.x,
                cap.c_in,
                cap.t,
                &cap.weight,
                cap.bias.as_deref(),
                cap.c_out,
                cap.kernel,
                params,
                &mut out,
            );
            direct_times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let direct_wall_ms = median(&mut direct_times);
        let direct_err = compare_slice_vs_f64(&out, cap.c_out, cap.t, t_start, t_ref, &ref_f64);
        let direct_nf = has_non_finite(&out)
            || !direct_err.rel_l2.is_finite()
            || !direct_err.max_abs_err.is_finite();
        let direct_pass = !direct_nf && direct_err.rel_l2 < 1e-4;
        if !direct_pass {
            all_accuracy_passed = false;
            failed_count += 1;
        }
        emit_row(
            cap,
            "direct_fp32",
            direct_gmac,
            direct_gmac,
            0.0,
            0.0,
            0.0,
            direct_wall_ms,
            direct_wall_ms,
            false,
            direct_wall_ms,
            &direct_err,
            direct_pass,
            direct_nf,
        );
        if direct_nf {
            emit_summary(
                false,
                true,
                failed_count,
                t_total.elapsed().as_secs_f64() * 1000.0,
                pros.n_frames,
            );
            return Err(SirenError::internal(
                "conv-bench produced non-finite output",
            ));
        }

        // 2. Streaming modes using reused `FastConvScratch` (wall_steady_ms includes w_prep_ms).
        let stream_modes: Vec<(&str, FastConvMode)> = if cap.kernel == 3 {
            vec![
                ("stream_fp32", FastConvMode::Fp32),
                ("stream_fp16", FastConvMode::Fp16),
            ]
        } else {
            vec![
                ("stream_fp32", FastConvMode::Fp32),
                ("stream_fp16_3m", FastConvMode::Fp16),
            ]
        };

        for (mode_name, mode) in stream_modes {
            let gemm_gmac =
                fast_conv1d_gemm_macs(cap.c_in, cap.c_out, cap.t, cap.kernel, cap.dilation, mode)
                    as f64
                    / 1e9;
            // Warmup (also warms reused `scratch`).
            let _ = conv1d_fast_1d_streaming_with_scratch(
                &pool,
                &cap.x,
                cap.c_in,
                cap.t,
                &cap.weight,
                cap.bias.as_deref(),
                cap.c_out,
                cap.kernel,
                params,
                mode,
                &mut scratch,
                &mut out,
            );
            let mut wall_v = Vec::with_capacity(repeats);
            let mut wp_v = Vec::with_capacity(repeats);
            let mut xf_v = Vec::with_capacity(repeats);
            let mut gm_v = Vec::with_capacity(repeats);
            for _ in 0..repeats {
                let tm = conv1d_fast_1d_streaming_with_scratch(
                    &pool,
                    &cap.x,
                    cap.c_in,
                    cap.t,
                    &cap.weight,
                    cap.bias.as_deref(),
                    cap.c_out,
                    cap.kernel,
                    params,
                    mode,
                    &mut scratch,
                    &mut out,
                );
                wall_v.push(tm.total_ms);
                wp_v.push(tm.w_prep_ms);
                xf_v.push(tm.xform_ms);
                gm_v.push(tm.gemm_ms);
            }
            let wall_ms = median(&mut wall_v);
            let w_prep_ms = median(&mut wp_v);
            let xform_ms = median(&mut xf_v);
            let gemm_ms = median(&mut gm_v);
            let err = compare_slice_vs_f64(&out, cap.c_out, cap.t, t_start, t_ref, &ref_f64);
            let limit = if mode.is_fp16() { 5e-3 } else { 1e-4 };
            let row_nf =
                has_non_finite(&out) || !err.rel_l2.is_finite() || !err.max_abs_err.is_finite();
            let row_pass = !row_nf && err.rel_l2 < limit;
            if !row_pass {
                all_accuracy_passed = false;
                failed_count += 1;
            }
            emit_row(
                cap,
                mode_name,
                direct_gmac,
                gemm_gmac,
                0.0,
                w_prep_ms,
                xform_ms,
                gemm_ms,
                wall_ms,
                false,
                direct_wall_ms,
                &err,
                row_pass,
                row_nf,
            );
            if row_nf {
                emit_summary(
                    false,
                    true,
                    failed_count,
                    t_total.elapsed().as_secs_f64() * 1000.0,
                    pros.n_frames,
                );
                return Err(SirenError::internal(
                    "conv-bench produced non-finite output",
                ));
            }
        }
    }

    emit_summary(
        all_accuracy_passed,
        false,
        failed_count,
        t_total.elapsed().as_secs_f64() * 1000.0,
        pros.n_frames,
    );
    Ok(all_accuracy_passed)
}
