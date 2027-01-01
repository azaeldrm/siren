#![cfg(feature = "kokoro")]

use std::fs;
use std::path::{Path, PathBuf};

use siren_core::json::parse_json;
use siren_cpu::CpuPool;
use siren_cpu::stft::StftPlan;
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

fn stft_mag_corr(pool: &CpuPool, a: &[f32], b: &[f32]) -> f64 {
    let plan = StftPlan::new(512, 128);
    let sa = plan.stft_mag_phase_par(pool, a);
    let sb = plan.stft_mag_phase_par(pool, b);
    let row_len = 2 * plan.n_bins();
    let n_bins = plan.n_bins();
    let n_fr = sa.len() / row_len;
    let mut ma = Vec::with_capacity(n_fr * n_bins);
    let mut mb = Vec::with_capacity(n_fr * n_bins);
    for fr in 0..n_fr {
        ma.extend_from_slice(&sa[fr * row_len..fr * row_len + n_bins]);
        mb.extend_from_slice(&sb[fr * row_len..fr * row_len + n_bins]);
    }
    metrics(&ma, &mb).0
}

fn check_audio_case(model: &KokoroModel, pool: &CpuPool, name: &str, dir: &Path) {
    let meta_str = fs::read_to_string(dir.join("meta.json")).expect("read meta.json");
    let meta = parse_json(&meta_str).expect("parse meta.json");
    let phonemes = meta.get("phonemes").unwrap().as_str().unwrap();
    let voice = meta.get("voice").unwrap().as_str().unwrap();
    let speed = meta.get("speed").unwrap().as_f64().unwrap() as f32;
    let seed = meta.get("seed").unwrap().as_u64().unwrap();
    let audio_seconds = meta.get("audio_seconds").unwrap().as_f64().unwrap();

    let ref_noise = read_f32_file(&dir.join("har_noise.f32"));
    let ref_spec = read_f32_file(&dir.join("spec.f32"));
    let ref_audio = read_f32_file(&dir.join("audio.f32"));

    let out = model
        .run_stages_for_test(pool, phonemes, voice, speed, Some(&ref_noise), seed, true)
        .expect("run full kokoro synthesis");

    let (spec_c, spec_r, spec_m) = metrics(&out.spec, &ref_spec);
    let (aud_c, aud_r, aud_m) = metrics(&out.audio, &ref_audio);
    let mag_c = stft_mag_corr(pool, &out.audio, &ref_audio);
    let rtf = (out.timings.total_ms / 1000.0) / audio_seconds;

    if !cfg!(debug_assertions) {
        // Also run decoder+iSTFT with reference f0/n/asr to isolate cumulative F0 phase drift.
        let ref_asr = read_f32_file(&dir.join("asr.f32"));
        let ref_f0 = read_f32_file(&dir.join("f0.f32"));
        let ref_n = read_f32_file(&dir.join("n.f32"));
        let ref_style = read_f32_file(&dir.join("style.f32"));
        let ref_har_src = read_f32_file(&dir.join("har_src.f32"));
        let (hsrc2, _har2, spec2, aud2) = model
            .run_from_f0_for_test(
                pool,
                &ref_asr,
                out.n_frames,
                &ref_f0,
                &ref_n,
                &ref_style[..128],
                &ref_noise,
            )
            .expect("run from ref f0");
        let (hsrc2_c, hsrc2_r, _) = metrics(&hsrc2, &ref_har_src);
        let (spec2_c, spec2_r, _) = metrics(&spec2, &ref_spec);
        let (aud2_c, aud2_r, _) = metrics(&aud2, &ref_audio);

        println!(
            "[{name}] ref-f0 hsrc:  corr={hsrc2_c:.8} rel_l2={hsrc2_r:.3e}\n\
             [{name}] ref-f0 spec:  corr={spec2_c:.8} rel_l2={spec2_r:.3e}\n\
             [{name}] ref-f0 audio: corr={aud2_c:.8} rel_l2={aud2_r:.3e}"
        );
        assert!(
            hsrc2_r < 1e-4,
            "{name}: ref-f0 har_src rel_l2={hsrc2_r} >= 1e-4"
        );
        assert!(aud2_c >= 0.99, "{name}: ref-f0 audio corr={aud2_c} < 0.99");
    }

    println!(
        "[{name}] audio_s={audio_seconds:.3} n_frames={} n_har={} n_samples={}\n\
         [{name}] e2e    spec:  corr={spec_c:.8} rel_l2={spec_r:.3e} max_abs={spec_m:.3e}\n\
         [{name}] e2e    audio: corr={aud_c:.8} rel_l2={aud_r:.3e} max_abs={aud_m:.3e} stft_mag_corr={mag_c:.8}\n\
         [{name}] time:  bert={:.2}ms text_cnn={:.2}ms prosody={:.2}ms f0n={:.2}ms har={:.2}ms dec={:.2}ms istft={:.2}ms total={:.2}ms (RTF={rtf:.3})",
        out.n_frames,
        out.n_har,
        out.audio.len(),
        out.timings.bert_ms,
        out.timings.text_cnn_ms,
        out.timings.prosody_ms,
        out.timings.f0n_ms,
        out.timings.har_ms,
        out.timings.decoder_ms,
        out.timings.istft_ms,
        out.timings.total_ms,
    );

    assert!(spec_c >= 0.999, "{name}: e2e spec corr={spec_c} < 0.999");
    assert!(mag_c >= 0.995, "{name}: e2e stft_mag_corr={mag_c} < 0.995");
    if out.n_frames < 300 {
        assert!(aud_c >= 0.99, "{name}: e2e audio corr={aud_c} < 0.99");
    }
}

#[test]
fn kokoro_audio_matches_prototype_short_and_long() {
    let root = repo_root();
    let model_path = root.join(".local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf");
    let stages_root = root.join(".local/scratch/kokoro-ref/stages");
    if !model_path.exists() || !stages_root.exists() {
        eprintln!(
            "skipping kokoro_audio_matches_prototype_short_and_long: model or ref dumps not present"
        );
        return;
    }
    let model = KokoroModel::load(&model_path).expect("load kokoro model");
    let pool = CpuPool::new(2);

    // In unoptimized debug builds, run `tiny` to keep default test suite fast;
    // in release builds verify every captured utterance end-to-end.
    let cases: &[&str] = if cfg!(debug_assertions) {
        &["tiny"]
    } else {
        &["tiny", "short", "sent_1", "long", "sent_3"]
    };

    for &case in cases {
        let dir = stages_root.join(case);
        if dir.exists() {
            check_audio_case(&model, &pool, case, &dir);
        }
    }

    // Sanity check internal PRNG noise path in release mode.
    if !cfg!(debug_assertions) {
        let sanity_case = "short";
        let meta = parse_json(
            &fs::read_to_string(stages_root.join(sanity_case).join("meta.json"))
                .expect("read meta"),
        )
        .expect("parse meta");
        let phonemes = meta.get("phonemes").unwrap().as_str().unwrap();
        let syn = model
            .synthesize_phonemes(&pool, phonemes, "af_heart", 1.0, 42)
            .expect("synthesize with internal seed");
        assert!(!syn.audio.is_empty());
        let rms = (syn
            .audio
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / syn.audio.len() as f64)
            .sqrt();
        assert!(
            rms > 0.01 && rms < 0.5 && syn.audio.iter().all(|v| v.is_finite()),
            "unexpected internal-seed audio rms={rms}"
        );
        println!(
            "[{sanity_case}/internal-seed] n_samples={} rms={rms:.5}",
            syn.audio.len()
        );
    }
}
