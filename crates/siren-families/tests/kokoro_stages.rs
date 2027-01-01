#![cfg(feature = "kokoro")]

use std::fs;
use std::path::{Path, PathBuf};

use siren_core::json::parse_json;
use siren_cpu::CpuPool;
use siren_families::kokoro::KokoroModel;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 4,
        0,
        "f32 file {} size not multiple of 4",
        path.display()
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn read_i32_file(path: &Path) -> Vec<i32> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 4,
        0,
        "i32 file {} size not multiple of 4",
        path.display()
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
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

fn har_split_metrics(actual: &[f32], expected: &[f32], n_har: usize) -> ((f64, f64, f64), f64) {
    let n_bins = 11;
    let row_len = 22;
    let mut act_mag = Vec::with_capacity(n_har * n_bins);
    let mut exp_mag = Vec::with_capacity(n_har * n_bins);
    let mut max_wrap_phase = 0.0f64;
    let two_pi = 2.0 * std::f64::consts::PI;
    for fr in 0..n_har {
        let a = &actual[fr * row_len..(fr + 1) * row_len];
        let b = &expected[fr * row_len..(fr + 1) * row_len];
        act_mag.extend_from_slice(&a[..n_bins]);
        exp_mag.extend_from_slice(&b[..n_bins]);
        for k in 0..n_bins {
            let mut d = (a[n_bins + k] as f64 - b[n_bins + k] as f64).abs();
            while d > std::f64::consts::PI {
                d = (d - two_pi).abs();
            }
            if d > max_wrap_phase {
                max_wrap_phase = d;
            }
        }
    }
    (metrics(&act_mag, &exp_mag), max_wrap_phase)
}

fn check_case(model: &KokoroModel, pool: &CpuPool, name: &str, dir: &Path) {
    let meta_str = fs::read_to_string(dir.join("meta.json")).expect("read meta.json");
    let meta = parse_json(&meta_str).expect("parse meta.json");
    let phonemes = meta.get("phonemes").unwrap().as_str().unwrap();
    let voice = meta.get("voice").unwrap().as_str().unwrap();
    let speed = meta.get("speed").unwrap().as_f64().unwrap() as f32;
    let seed = meta.get("seed").unwrap().as_u64().unwrap();

    let ref_tokens = read_i32_file(&dir.join("tokens.i32"));
    let ref_style = read_f32_file(&dir.join("style.f32"));
    let ref_bert = read_f32_file(&dir.join("bert.f32"));
    let ref_text_cnn = read_f32_file(&dir.join("text_cnn.f32"));
    let ref_durations = read_i32_file(&dir.join("durations.i32"));
    let ref_shared = read_f32_file(&dir.join("shared.f32"));
    let ref_asr = read_f32_file(&dir.join("asr.f32"));
    let ref_f0 = read_f32_file(&dir.join("f0.f32"));
    let ref_n = read_f32_file(&dir.join("n.f32"));
    let ref_noise = read_f32_file(&dir.join("har_noise.f32"));
    let ref_har_src = read_f32_file(&dir.join("har_src.f32"));
    let ref_har = read_f32_file(&dir.join("har.f32"));

    let out = model
        .run_stages_for_test(pool, phonemes, voice, speed, Some(&ref_noise), seed, false)
        .expect("run stages");

    assert_eq!(out.tokens, ref_tokens, "{name}: tokens mismatch");
    assert_eq!(out.durations, ref_durations, "{name}: durations mismatch");
    let ref_n_frames: usize = ref_durations.iter().map(|&d| d as usize).sum();
    assert_eq!(out.n_frames, ref_n_frames, "{name}: n_frames mismatch");

    let (style_c, style_r, style_m) = metrics(&out.style, &ref_style);
    let (bert_c, bert_r, bert_m) = metrics(&out.bert, &ref_bert);
    let (tcnn_c, tcnn_r, tcnn_m) = metrics(&out.text_cnn, &ref_text_cnn);
    let (sh_c, sh_r, sh_m) = metrics(&out.shared, &ref_shared);
    let (asr_c, asr_r, asr_m) = metrics(&out.asr, &ref_asr);
    let (f0_c, f0_r, f0_m) = metrics(&out.f0, &ref_f0);
    let (n_c, n_r, n_m) = metrics(&out.n, &ref_n);
    let (hsrc_c, hsrc_r, hsrc_m) = metrics(&out.har_src, &ref_har_src);
    let ((hmag_c, hmag_r, hmag_m), hph_max) = har_split_metrics(&out.har, &ref_har, out.n_har);

    println!(
        "[{name}] style:    corr={style_c:.8} rel_l2={style_r:.3e} max_abs={style_m:.3e}\n\
         [{name}] bert:     corr={bert_c:.8} rel_l2={bert_r:.3e} max_abs={bert_m:.3e}\n\
         [{name}] text_cnn: corr={tcnn_c:.8} rel_l2={tcnn_r:.3e} max_abs={tcnn_m:.3e}\n\
         [{name}] shared:   corr={sh_c:.8} rel_l2={sh_r:.3e} max_abs={sh_m:.3e}\n\
         [{name}] asr:      corr={asr_c:.8} rel_l2={asr_r:.3e} max_abs={asr_m:.3e}\n\
         [{name}] f0:       corr={f0_c:.8} rel_l2={f0_r:.3e} max_abs={f0_m:.3e}\n\
         [{name}] n:        corr={n_c:.8} rel_l2={n_r:.3e} max_abs={n_m:.3e}\n\
         [{name}] har_src:  corr={hsrc_c:.8} rel_l2={hsrc_r:.3e} max_abs={hsrc_m:.3e}\n\
         [{name}] har_mag:  corr={hmag_c:.8} rel_l2={hmag_r:.3e} max_abs={hmag_m:.3e} (phase_wrap_max={hph_max:.3e})\n\
         [{name}] timings:  bert={:.2}ms text_cnn={:.2}ms prosody={:.2}ms f0n={:.2}ms har={:.2}ms",
        out.timings.bert_ms,
        out.timings.text_cnn_ms,
        out.timings.prosody_ms,
        out.timings.f0n_ms,
        out.timings.har_ms,
    );

    assert!(style_m < 1e-6, "{name}: style max_abs={style_m}");
    assert!(
        bert_c > 0.9999 && bert_r < 1e-2,
        "{name}: bert corr={bert_c} rel_l2={bert_r}"
    );
    assert!(
        tcnn_c > 0.9999 && tcnn_r < 1e-2,
        "{name}: text_cnn corr={tcnn_c} rel_l2={tcnn_r}"
    );
    assert!(
        sh_c > 0.999 && sh_r < 2e-2,
        "{name}: shared corr={sh_c} rel_l2={sh_r}"
    );
    assert!(
        asr_c > 0.999 && asr_r < 2e-2,
        "{name}: asr corr={asr_c} rel_l2={asr_r}"
    );
    assert!(
        f0_c > 0.999 && f0_r < 2e-2,
        "{name}: f0 corr={f0_c} rel_l2={f0_r}"
    );
    assert!(
        n_c > 0.999 && n_r < 2e-2,
        "{name}: n corr={n_c} rel_l2={n_r}"
    );
    let is_long_case = out.n_frames >= 300;
    if !is_long_case {
        assert!(
            hsrc_c > 0.99 && hsrc_r < 0.1,
            "{name}: har_src corr={hsrc_c} rel_l2={hsrc_r}"
        );
    } else {
        // Over ~9s, even a 0.005 Hz F0 drift (from F16 im2col/GELU in reference) rotates harmonic phase.
        assert!(
            hsrc_c > 0.75,
            "{name}: har_src corr={hsrc_c} rel_l2={hsrc_r}"
        );
    }
    assert!(
        hmag_c > 0.95 && hmag_r < 0.25,
        "{name}: har_mag corr={hmag_c} rel_l2={hmag_r}"
    );
}

#[test]
fn kokoro_stages_tiny_short_and_long() {
    let root = repo_root();
    let model_path = root.join(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf");
    let stages_root = root.join(".local/scratch/kokoro-ref/stages");
    if !model_path.exists() || !stages_root.exists() {
        eprintln!("skipping kokoro_stages_tiny_short_and_long: model or ref dumps not present");
        return;
    }
    let model = KokoroModel::load(&model_path).expect("load kokoro model");
    let pool = CpuPool::new(2);

    for case in ["tiny", "short", "long"] {
        check_case(&model, &pool, case, &stages_root.join(case));
    }
}
