//! Windowed Vocos decoder parity, invariance, timing, and end-to-end pipeline tests.

#![cfg(feature = "soprano")]

use std::fs;
use std::path::{Path, PathBuf};

use siren_cpu::CpuPool;
use siren_cpu::dwconv_tm::DwConv1dK3TmWeights;
use siren_families::soprano::{
    SOPRANO_SAMPLE_RATE, SopranoAssets, SopranoDecoderConfig, SopranoSamplingConfig,
    SopranoSynthesisConfig, VocosBlockWeights, VocosDecodeOptions, VocosDecoder, VocosInputWeight,
    VocosLinear, VocosLinearStorage, VocosTimings, VocosWeightMode, VocosWeights,
    WindowedVocosDecoder, context_input_frames, decode_raw_spectrum_to_complex, receptive_field_up,
    synthesize_to_pcm16,
};

fn find_scratch_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../.local/scratch/soprano",
        "../../../../../.local/scratch/soprano",
    ] {
        let candidate = manifest.join(rel);
        if candidate.join("Soprano-1.1-80M-Q8_0.gguf").is_file()
            && candidate.join("mmproj-Soprano-1.1-80M-F16.gguf").is_file()
        {
            return Some(candidate);
        }
    }
    None
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/soprano")
        .join(name)
}

fn read_f32_fixture(name: &str) -> Vec<f32> {
    let bytes = fs::read(fixture_path(name)).expect("read f32 fixture");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn compare_f32(actual: &[f32], expected: &[f32]) -> (f32, f64) {
    assert_eq!(actual.len(), expected.len(), "slice length mismatch");
    let n = actual.len() as f64;
    let mut max_abs = 0.0f32;
    let mut sum_a = 0.0f64;
    let mut sum_e = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let d = (a - e).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_a += f64::from(a);
        sum_e += f64::from(e);
    }
    let mean_a = sum_a / n;
    let mean_e = sum_e / n;
    let mut num = 0.0f64;
    let mut den_a = 0.0f64;
    let mut den_e = 0.0f64;
    for (&a, &e) in actual.iter().zip(expected.iter()) {
        let da = f64::from(a) - mean_a;
        let de = f64::from(e) - mean_e;
        num += da * de;
        den_a += da * da;
        den_e += de * de;
    }
    let r = if den_a > 0.0 && den_e > 0.0 {
        num / (den_a * den_e).sqrt()
    } else {
        0.0
    };
    (max_abs, r)
}

fn next_rand(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 33) as u32) & 0x00FF_FFFF;
    ((bits as f32) / 8_388_608.0) - 1.0
}

fn rand_vec(state: &mut u64, len: usize, scale: f32) -> Vec<f32> {
    (0..len).map(|_| next_rand(state) * scale).collect()
}

fn run_windowed(
    weights: &VocosWeights,
    pool: &CpuPool,
    hidden_states: &[f32],
    n_frames: usize,
    first_window: usize,
    window: usize,
    options: VocosDecodeOptions,
) -> (Vec<f32>, VocosTimings) {
    let p_dim = weights.config.projection_dim;
    let mut dec = WindowedVocosDecoder::new(weights, first_window, window, options)
        .expect("create WindowedVocosDecoder");
    let mut pcm = Vec::new();
    for t in 0..n_frames {
        dec.push_hidden_state(&hidden_states[t * p_dim..(t + 1) * p_dim])
            .expect("push_hidden_state");
        dec.decode_ready(weights, pool, &mut pcm)
            .expect("decode_ready");
    }
    dec.finish(weights, pool, &mut pcm).expect("finish");
    (pcm, dec.timings())
}

fn make_synthetic_vocos(seed: u64) -> VocosWeights {
    let mut rng = seed;
    let projection_dim = 16;
    let dim = 32;
    let ffn_dim = 64;
    let n_blocks = 8;
    let n_fft = 256;
    let n_bins = n_fft / 2 + 1;
    let hop_length = 64;
    let upscale = 4;

    let config = SopranoDecoderConfig {
        projection_dim,
        dim,
        ffn_dim,
        n_blocks,
        norm_eps: 1e-6,
        n_fft,
        n_bins,
        hop_length,
        upscale,
        input_kernel_size: 1,
    };

    let input = VocosInputWeight::Linear(VocosLinear {
        rows: dim,
        cols: projection_dim,
        weight: VocosLinearStorage::F32(rand_vec(&mut rng, dim * projection_dim, 0.2)),
        bias: rand_vec(&mut rng, dim, 0.05),
    });

    let mut blocks = Vec::with_capacity(n_blocks);
    for _ in 0..n_blocks {
        let dw_w = rand_vec(&mut rng, dim * 3, 0.2);
        let dw_b = rand_vec(&mut rng, dim, 0.05);
        blocks.push(VocosBlockWeights {
            dwconv: DwConv1dK3TmWeights::from_c_major(&dw_w, Some(&dw_b), dim).unwrap(),
            norm_weight: vec![1.0f32; dim],
            norm_bias: rand_vec(&mut rng, dim, 0.02),
            pw1: VocosLinear {
                rows: ffn_dim,
                cols: dim,
                weight: VocosLinearStorage::F32(rand_vec(&mut rng, ffn_dim * dim, 0.15)),
                bias: rand_vec(&mut rng, ffn_dim, 0.02),
            },
            pw2: VocosLinear {
                rows: dim,
                cols: ffn_dim,
                weight: VocosLinearStorage::F32(rand_vec(&mut rng, dim * ffn_dim, 0.15)),
                bias: rand_vec(&mut rng, dim, 0.02),
            },
            gamma: rand_vec(&mut rng, dim, 0.25),
        });
    }

    let out_rows = n_fft + 2;
    VocosWeights {
        config,
        weight_mode: VocosWeightMode::F32,
        input,
        norm_weight: vec![1.0f32; dim],
        norm_bias: rand_vec(&mut rng, dim, 0.02),
        blocks,
        output_norm_weight: vec![1.0f32; dim],
        output_norm_bias: rand_vec(&mut rng, dim, 0.02),
        output: VocosLinear {
            rows: out_rows,
            cols: dim,
            weight: VocosLinearStorage::F32(rand_vec(&mut rng, out_rows * dim, 0.05)),
            bias: rand_vec(&mut rng, out_rows, 0.05),
        },
    }
}

fn print_timings(label: &str, n_frames: usize, t: &VocosTimings) {
    let steps = n_frames.saturating_sub(1).max(1) as f64;
    println!(
        "[{label}] frames={n_frames} steps={} windows={} up_computed={} \
         total={:.2}ms ({:.3}ms/step) | upsample={:.3} input={:.3} dwconv={:.3} \
         norm={:.3} pw_gelu={:.3} head={:.3} istft={:.3} ms/step",
        n_frames - 1,
        t.windows_run,
        t.up_frames_computed,
        t.total_ms,
        t.total_ms / steps,
        t.upsample_ms / steps,
        t.input_ms / steps,
        t.dwconv_ms / steps,
        t.norm_ms / steps,
        t.pw_gelu_ms / steps,
        t.head_ms / steps,
        t.istft_ms / steps,
    );
}

#[test]
fn synthetic_vocos_window_invariance() {
    let weights = make_synthetic_vocos(0x509A_4001);
    assert_eq!(receptive_field_up(&weights), 8);
    assert_eq!(context_input_frames(&weights), 2);

    let pool = CpuPool::new(2);
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let n_frames = 37;
    let hidden = rand_vec(&mut rng, n_frames * weights.config.projection_dim, 0.5);
    let opts = VocosDecodeOptions::default();

    let whole = VocosDecoder::decode_all(&weights, &pool, &hidden, n_frames, opts, false)
        .expect("whole decode");
    let expected_samples = (n_frames - 1) * weights.config.upscale * weights.config.hop_length;
    assert_eq!(whole.pcm.len(), expected_samples);

    for &(first_w, steady_w) in &[(4usize, 4usize), (8, 8), (16, 16), (4, 16)] {
        let (win_pcm, _) =
            run_windowed(&weights, &pool, &hidden, n_frames, first_w, steady_w, opts);
        assert_eq!(
            win_pcm.len(),
            expected_samples,
            "first_w={first_w} steady_w={steady_w}"
        );
        let (max_err, r) = compare_f32(&win_pcm, &whole.pcm);
        println!(
            "[synthetic] W=({first_w},{steady_w}) len={} max_abs_err={max_err:.3e} r={r:.9}",
            win_pcm.len()
        );
        assert!(
            max_err < 1e-5,
            "synthetic window invariance failed for ({first_w},{steady_w}): max_err={max_err}"
        );
    }
}

#[test]
fn synthetic_vocos_conv1d_input_fallback() {
    let mut w = make_synthetic_vocos(0x509A_4002);
    let p_dim = w.config.projection_dim;
    let dim = w.config.dim;
    let k = 3usize;
    let mut rng = 0xCAFE_1234u64;
    let conv_w = rand_vec(&mut rng, dim * p_dim * k, 0.1);
    let conv_b = rand_vec(&mut rng, dim, 0.05);
    w.config.input_kernel_size = k;
    w.input = VocosInputWeight::Conv1d {
        kernel_size: k,
        in_channels: p_dim,
        out_channels: dim,
        weight: VocosLinearStorage::F32(conv_w),
        bias: conv_b,
    };
    assert_eq!(receptive_field_up(&w), 1 + 8);
    assert_eq!(context_input_frames(&w), 3);

    let pool = CpuPool::new(2);
    let n_frames = 25;
    let hidden = rand_vec(&mut rng, n_frames * p_dim, 0.5);
    let opts = VocosDecodeOptions::default();
    let whole = VocosDecoder::decode_all(&w, &pool, &hidden, n_frames, opts, false)
        .expect("conv1d whole decode");
    let (streamed, _) = run_windowed(&w, &pool, &hidden, n_frames, 4, 8, opts);
    assert_eq!(streamed.len(), whole.pcm.len());
    let (err, _) = compare_f32(&streamed, &whole.pcm);
    assert!(err < 1e-5, "conv1d fallback invariance err={err}");
}

#[test]
fn real_vocos_parity_window_invariance_and_timings() {
    let Some(dir) = find_scratch_dir() else {
        eprintln!("skipping real_vocos_parity_window_invariance_and_timings: GGUF files missing");
        return;
    };
    let backbone = dir.join("Soprano-1.1-80M-Q8_0.gguf");
    let decoder = dir.join("mmproj-Soprano-1.1-80M-F16.gguf");
    let pool = CpuPool::new(2);

    let hello_h = read_f32_fixture("hello_h_states.f32");
    let hello_spec_ref = read_f32_fixture("hello_vocos_spec.f32");
    let hello_audio_ref = read_f32_fixture("hello_audio.f32");
    let fox_h = read_f32_fixture("fox_h_states.f32");
    let fox_audio_ref = read_f32_fixture("fox_audio.f32");

    let hello_frames = 23;
    let fox_frames = 42;
    assert_eq!(hello_audio_ref.len(), 45_056);
    assert_eq!(fox_audio_ref.len(), 83_968);

    for mode in [VocosWeightMode::F16, VocosWeightMode::F32] {
        let mode_name = match mode {
            VocosWeightMode::F16 => "F16",
            VocosWeightMode::F32 => "F32",
        };
        let assets = SopranoAssets::load_files_with_mode(&backbone, &decoder, mode)
            .expect("load soprano assets");
        assert_eq!(receptive_field_up(&assets.vocos), 8);
        assert_eq!(context_input_frames(&assets.vocos), 2);
        let n_bins = assets.decoder_config.n_bins;
        // Raw parity check against upstream hello_audio.f32 / fox_audio.f32 (which retain
        // DC and the ~-64 dBFS 16 kHz Nyquist tone); default siren synthesis uses
        // `VocosDecodeOptions::default()` (`zero_dc_nyquist: true`), tested below.
        let opts = VocosDecodeOptions {
            zero_dc_nyquist: false,
        };

        // Hello whole-sentence parity (spectrum + audio).
        let hello_out =
            VocosDecoder::decode_all(&assets.vocos, &pool, &hello_h, hello_frames, opts, true)
                .expect("hello decode_all");
        let n_up_hello = (hello_frames - 1) * assets.decoder_config.upscale + 1;
        if mode == VocosWeightMode::F16 {
            let mut istft = siren_cpu::streaming_istft::StreamingIstft::new(
                assets.decoder_config.n_fft,
                assets.decoder_config.hop_length,
            )
            .unwrap();
            let mut re = vec![0.0f32; n_bins];
            let mut im = vec![0.0f32; n_bins];
            let mut ref_istft_out = Vec::new();
            for t in 0..n_up_hello {
                for k in 0..n_bins {
                    let idx = (t * n_bins + k) * 2;
                    re[k] = hello_spec_ref[idx];
                    im[k] = hello_spec_ref[idx + 1];
                }
                istft
                    .push_frame_complex(&re, &im, &mut ref_istft_out)
                    .unwrap();
            }
            istft.flush(&mut ref_istft_out);
            let (istft_err, istft_r) = compare_f32(&ref_istft_out, &hello_audio_ref);
            println!(
                "[ISTFT-only on ref spec] len={} max_abs_err={istft_err:.3e} r={istft_r:.9}",
                ref_istft_out.len()
            );
            assert!(istft_err < 1e-6);
        }

        let raw_spec = hello_out.raw_spec.as_ref().expect("raw_spec");
        let spec_complex = decode_raw_spectrum_to_complex(raw_spec, n_up_hello, n_bins, false)
            .expect("decode_raw_spectrum_to_complex");
        let (spec_err, spec_r) = compare_f32(&spec_complex, &hello_spec_ref);
        let (hello_err, hello_r) = compare_f32(&hello_out.pcm, &hello_audio_ref);
        let hello_rmse = (hello_out
            .pcm
            .iter()
            .zip(hello_audio_ref.iter())
            .map(|(&a, &e)| f64::from(a - e).powi(2))
            .sum::<f64>()
            / hello_out.pcm.len() as f64)
            .sqrt();
        let hello_rms = (hello_audio_ref
            .iter()
            .map(|&e| f64::from(e).powi(2))
            .sum::<f64>()
            / hello_audio_ref.len() as f64)
            .sqrt();
        let hello_snr_db = 20.0 * (hello_rms / hello_rmse.max(1e-12)).log10();
        println!(
            "[{mode_name}] hello spec: max_abs_err={spec_err:.3e} r={spec_r:.8} | \
             audio: len={} max_abs_err={hello_err:.3e} rmse={hello_rmse:.3e} snr={hello_snr_db:.2}dB r={hello_r:.8}",
            hello_out.pcm.len(),
        );
        print_timings(
            &format!("{mode_name} hello whole"),
            hello_frames,
            &hello_out.timings,
        );
        assert_eq!(hello_out.pcm.len(), hello_audio_ref.len());
        assert!(spec_r > 0.9999, "{mode_name} hello spec r={spec_r}");
        assert!(hello_r > 0.9999, "{mode_name} hello audio r={hello_r}");
        assert!(
            hello_rmse < 5e-4,
            "{mode_name} hello audio rmse={hello_rmse}"
        );
        assert!(
            hello_err < 5e-3,
            "{mode_name} hello audio max_err={hello_err}"
        );

        // Measure zero_dc_nyquist = true vs false on hello.
        let hello_zero = VocosDecoder::decode_all(
            &assets.vocos,
            &pool,
            &hello_h,
            hello_frames,
            VocosDecodeOptions {
                zero_dc_nyquist: true,
            },
            false,
        )
        .expect("hello zero_dc_nyquist decode");
        let (zd_vs_false_err, zd_vs_false_r) = compare_f32(&hello_zero.pcm, &hello_out.pcm);
        let (zd_vs_ref_err, zd_vs_ref_r) = compare_f32(&hello_zero.pcm, &hello_audio_ref);
        println!(
            "[{mode_name}] hello zero_dc_nyquist=true: vs_false max_err={zd_vs_false_err:.3e} r={zd_vs_false_r:.8} | \
             vs_ref max_err={zd_vs_ref_err:.3e} r={zd_vs_ref_r:.8}"
        );

        // Fox whole-sentence parity.
        let fox_out =
            VocosDecoder::decode_all(&assets.vocos, &pool, &fox_h, fox_frames, opts, false)
                .expect("fox decode_all");
        assert_eq!(fox_out.pcm.len(), fox_audio_ref.len());
        let (fox_err, fox_r) = compare_f32(&fox_out.pcm, &fox_audio_ref);
        println!(
            "[{mode_name}] fox audio: len={} max_abs_err={fox_err:.3e} r={fox_r:.8}",
            fox_out.pcm.len()
        );
        print_timings(
            &format!("{mode_name} fox whole"),
            fox_frames,
            &fox_out.timings,
        );
        assert!(fox_r > 0.9999, "{mode_name} fox audio r={fox_r}");

        // Window invariance on both hello and fox for W=4, 8, 16 and mixed (4, 16).
        for &(name, h, n_frames, ref_pcm) in &[
            (
                "hello",
                hello_h.as_slice(),
                hello_frames,
                hello_out.pcm.as_slice(),
            ),
            ("fox", fox_h.as_slice(), fox_frames, fox_out.pcm.as_slice()),
        ] {
            let expected_len = (n_frames - 1) * 2048;
            for &(first_w, steady_w) in &[(4usize, 4usize), (8, 8), (16, 16), (4, 16)] {
                let (win_pcm, win_t) =
                    run_windowed(&assets.vocos, &pool, h, n_frames, first_w, steady_w, opts);
                assert_eq!(win_pcm.len(), expected_len);
                let (err, r) = compare_f32(&win_pcm, ref_pcm);
                println!(
                    "[{mode_name} {name}] W=({first_w},{steady_w}) max_abs_err={err:.3e} r={r:.9}"
                );
                if first_w == 4 && steady_w == 16 {
                    print_timings(&format!("{mode_name} {name} W=(4,16)"), n_frames, &win_t);
                }
                assert!(
                    err < 1e-4,
                    "{mode_name} {name} W=({first_w},{steady_w}) max_abs_err={err}"
                );
            }
        }
    }
}

#[test]
fn real_pipeline_end_to_end() {
    let Some(dir) = find_scratch_dir() else {
        eprintln!("skipping real_pipeline_end_to_end: GGUF files missing");
        return;
    };
    let backbone = dir.join("Soprano-1.1-80M-Q8_0.gguf");
    let decoder = dir.join("mmproj-Soprano-1.1-80M-F16.gguf");
    let assets = SopranoAssets::load_files_with_mode(&backbone, &decoder, VocosWeightMode::F16)
        .expect("load soprano assets");
    let pool = CpuPool::new(2);
    let cfg = SopranoSynthesisConfig {
        sampling: SopranoSamplingConfig::greedy(),
        ..SopranoSynthesisConfig::default()
    };

    for (idx, text) in ["Hello world.", "$5 on 3 May."].iter().enumerate() {
        let (pcm, t) = synthesize_to_pcm16(&assets, &pool, text, &cfg).expect("synthesize");
        assert_eq!(t.sample_rate, SOPRANO_SAMPLE_RATE);
        assert!(!pcm.is_empty(), "case {idx} produced empty audio");
        assert_eq!(pcm.len(), t.total_samples);
        assert!(t.first_audio_ms > 0.0 && t.first_audio_ms <= t.total_ms + 1.0);
        let peak = pcm.iter().map(|&s| s.unsigned_abs()).max().unwrap_or(0);
        let clipped = pcm
            .iter()
            .filter(|&&s| s == i16::MAX || s == i16::MIN)
            .count();
        println!(
            "[pipeline case={idx}] samples={} audio_s={:.2} first={:.1}ms total={:.1}ms \
             cpu={:.1}ms lm_steps={} vocos_ms={:.1} peak={} clipped={}",
            pcm.len(),
            pcm.len() as f64 / f64::from(SOPRANO_SAMPLE_RATE),
            t.first_audio_ms,
            t.total_ms,
            t.cpu_ms,
            t.lm_steps,
            t.vocos.total_ms,
            peak,
            clipped
        );
        assert!(peak > 100, "case {idx} audio appears silent (peak={peak})");
        assert!(
            clipped * 100 < pcm.len(),
            "case {idx} excessive clipping ({clipped}/{})",
            pcm.len()
        );
    }
}

#[test]
fn vocos_defensive_bounds_and_huge_window_no_panic() {
    // decode_raw_spectrum_to_complex returns Err instead of panicking on overflow or short input.
    assert!(decode_raw_spectrum_to_complex(&[], 1, usize::MAX, false).is_err());
    assert!(decode_raw_spectrum_to_complex(&[0.0; 2], 1, 4, false).is_err());

    // Huge window sizes do not overflow in decode_ready, and finish() resets buffered frames.
    let w = make_synthetic_vocos(0x509A_4099);
    let pool = CpuPool::new(1);
    let opts = VocosDecodeOptions::default();
    let mut dec = WindowedVocosDecoder::new(&w, usize::MAX, usize::MAX, opts)
        .expect("huge window constructs cleanly");
    let frame = vec![0.1f32; w.config.projection_dim];
    dec.push_hidden_state(&frame).unwrap();
    let mut pcm = Vec::new();
    assert_eq!(dec.decode_ready(&w, &pool, &mut pcm).unwrap(), 0);
    assert_eq!(dec.finish(&w, &pool, &mut pcm).unwrap(), 0);
    assert_eq!(dec.hidden_frames(), 0);
    assert!(pcm.is_empty());

    // With 3 frames and huge window, decode_ready emits 0 and finish decodes all remaining frames
    // and clears hidden_states.
    for _ in 0..3 {
        dec.push_hidden_state(&frame).unwrap();
        assert_eq!(dec.decode_ready(&w, &pool, &mut pcm).unwrap(), 0);
    }
    let emitted = dec.finish(&w, &pool, &mut pcm).unwrap();
    assert_eq!(emitted, 2 * w.config.upscale * w.config.hop_length);
    assert_eq!(dec.hidden_frames(), 0);
    assert_eq!(dec.emitted_input_steps(), 0);
}

/// Measures the exact Nyquist (`fs / 2`) tone level (dBFS) and its prominence above
/// surrounding high-frequency bins (`0.4375..0.46875 * fs`, i.e. 14–15 kHz at 32 kHz)
/// separately across quiet frames (bottom 25% RMS) and loud frames (top 25% RMS).
fn measure_nyquist_quiet_loud(pcm: &[f32]) -> (f64, f64, f64, f64, f64) {
    let win_len = 2048usize;
    assert!(pcm.len() >= win_len, "pcm too short for Nyquist check");
    let mut win = vec![0.0f64; win_len];
    let mut w_sum = 0.0f64;
    for (i, w) in win.iter_mut().enumerate() {
        let v = 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / win_len as f64).cos());
        *w = v;
        w_sum += v;
    }
    // Exact bins on both n_fft=256 (synthetic) and n_fft=2048 (real Soprano: 14.0..15.0 kHz).
    let sur_freqs = [112.0 / 256.0, 115.0 / 256.0, 118.0 / 256.0, 120.0 / 256.0];
    let sur_cs: Vec<(Vec<f64>, Vec<f64>)> = sur_freqs
        .iter()
        .map(|&freq| {
            let mut c = vec![0.0f64; win_len];
            let mut s = vec![0.0f64; win_len];
            for i in 0..win_len {
                let ph = 2.0 * std::f64::consts::PI * freq * i as f64;
                c[i] = ph.cos() * win[i];
                s[i] = ph.sin() * win[i];
            }
            (c, s)
        })
        .collect();

    let mut nyq_dbs = Vec::new();
    let mut sur_dbs = Vec::new();
    let mut rms_dbs = Vec::new();
    let hop = 512usize;
    let mut start = 0usize;
    while start + win_len <= pcm.len() {
        let seg = &pcm[start..start + win_len];
        let mut sq = 0.0f64;
        let mut nyq_acc = 0.0f64;
        for k in 0..win_len {
            let v = f64::from(seg[k]);
            sq += v * v;
            nyq_acc += if (k & 1) == 0 { v } else { -v } * win[k];
        }
        let mut sur_pow = 0.0f64;
        for (c, s) in &sur_cs {
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for k in 0..win_len {
                let v = f64::from(seg[k]);
                re += v * c[k];
                im += v * s[k];
            }
            // Single-sided interior-bin amplitude is 2 * hypot(re, im) / w_sum.
            sur_pow += 4.0 * (re * re + im * im);
        }
        let rms = (sq / win_len as f64).sqrt();
        let nyq = nyq_acc.abs() / w_sum;
        let sur = (sur_pow / sur_cs.len() as f64).sqrt() / w_sum;
        rms_dbs.push(20.0 * rms.max(1e-12).log10());
        nyq_dbs.push(20.0 * nyq.max(1e-12).log10());
        sur_dbs.push(20.0 * sur.max(1e-12).log10());
        start += hop;
    }

    let whole_nyq = pcm
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if (i & 1) == 0 {
                f64::from(v)
            } else {
                -f64::from(v)
            }
        })
        .sum::<f64>()
        .abs()
        / pcm.len() as f64;
    let whole_db = 20.0 * whole_nyq.max(1e-12).log10();

    let mut order: Vec<usize> = (0..rms_dbs.len()).collect();
    order.sort_by(|&a, &b| rms_dbs[a].total_cmp(&rms_dbs[b]));
    let q_count = (order.len() / 4).max(1);
    let median = |vals: &mut Vec<f64>| {
        vals.sort_by(f64::total_cmp);
        vals[vals.len() / 2]
    };
    let q_nyq = median(&mut order[..q_count].iter().map(|&i| nyq_dbs[i]).collect());
    let q_sur = median(&mut order[..q_count].iter().map(|&i| sur_dbs[i]).collect());
    let l_nyq = median(
        &mut order[order.len() - q_count..]
            .iter()
            .map(|&i| nyq_dbs[i])
            .collect(),
    );
    let l_sur = median(
        &mut order[order.len() - q_count..]
            .iter()
            .map(|&i| sur_dbs[i])
            .collect(),
    );
    (whole_db, q_nyq, q_nyq - q_sur, l_nyq, l_nyq - l_sur)
}

#[test]
fn soprano_nyquist_tone_suppressed_default_and_streaming() {
    // 1. Default VocosDecodeOptions must suppress DC and Nyquist.
    assert!(VocosDecodeOptions::default().zero_dc_nyquist);

    // 2. Synthetic test (always runs even without scratch GGUF files):
    //    Inject a constant Nyquist bias into the Vocos head bias so old default
    //    (`zero_dc_nyquist: false`) emits a strong constant Nyquist tone while
    //    the new default (`zero_dc_nyquist: true`, both whole and streaming) suppresses it.
    {
        let mut w = make_synthetic_vocos(0x509A_F001);
        let n_bins = w.config.n_bins;
        // Shape synthetic output head like real speech Vocos: active speech in lower half,
        // -90 dBFS-like upper band (0.44-0.47 fs), steep rolloff right next to Nyquist,
        // plus a constant positive Nyquist bias (`k = n_bins - 1`).
        for k in 0..n_bins {
            w.output.bias[k] = if k == n_bins - 1 {
                -2.0
            } else if k < n_bins / 2 {
                -3.0
            } else if k < n_bins - 4 {
                -6.0
            } else {
                -11.0
            };
        }
        w.output.bias[2 * n_bins - 1] = 0.0;
        let pool = CpuPool::new(2);
        let mut rng = 0x509A_F002u64;
        let n_frames = 40;
        let mut hidden = rand_vec(&mut rng, n_frames * w.config.projection_dim, 0.2);
        // Make first half quiet, second half loud so quiet & loud bands are well-separated.
        for v in &mut hidden[..(n_frames / 2) * w.config.projection_dim] {
            *v *= 0.05;
        }
        let old_opts = VocosDecodeOptions {
            zero_dc_nyquist: false,
        };
        let new_opts = VocosDecodeOptions::default();

        let old_pcm = VocosDecoder::decode_all(&w, &pool, &hidden, n_frames, old_opts, false)
            .expect("synthetic old decode")
            .pcm;
        let new_pcm = VocosDecoder::decode_all(&w, &pool, &hidden, n_frames, new_opts, false)
            .expect("synthetic new decode")
            .pcm;
        let (stream_pcm, _) = run_windowed(&w, &pool, &hidden, n_frames, 4, 16, new_opts);

        let (old_w, old_q, old_q_prom, old_l, old_l_prom) = measure_nyquist_quiet_loud(&old_pcm);
        let (new_w, new_q, new_q_prom, new_l, new_l_prom) = measure_nyquist_quiet_loud(&new_pcm);
        let (st_w, st_q, st_q_prom, st_l, st_l_prom) = measure_nyquist_quiet_loud(&stream_pcm);

        // Old output fails the Nyquist gate (proves test catches regression).
        assert!(
            old_w > -80.0 && old_q > -80.0 && old_l > -80.0,
            "expected synthetic old output to have strong Nyquist tone: whole={old_w:.1} q={old_q:.1} l={old_l:.1}"
        );
        assert!(
            old_q_prom > 10.0 || old_l_prom > 10.0,
            "expected synthetic old output Nyquist prominence > 10 dB: q_prom={old_q_prom:.1} l_prom={old_l_prom:.1}"
        );

        // New default (whole & streaming) crushes Nyquist in both quiet and loud speech.
        assert!(
            new_w < -110.0 && new_q < -110.0 && new_l < -110.0,
            "new whole Nyquist too high: whole={new_w:.1} q={new_q:.1} l={new_l:.1}"
        );
        assert!(
            st_w < -110.0 && st_q < -110.0 && st_l < -110.0,
            "new streaming Nyquist too high: whole={st_w:.1} q={st_q:.1} l={st_l:.1}"
        );
        assert!(
            new_q_prom < 0.0 && new_l_prom < 0.0 && st_q_prom < 0.0 && st_l_prom < 0.0,
            "new Nyquist should sit below surrounding band: new=({new_q_prom:.1},{new_l_prom:.1}) stream=({st_q_prom:.1},{st_l_prom:.1})"
        );
        let (st_err, _) = compare_f32(&stream_pcm, &new_pcm);
        assert!(st_err < 1e-5, "streaming vs whole mismatch: {st_err}");
    }

    // 3. Real Soprano Vocos test on fox fixture (whole + streaming, quiet + loud):
    let Some(dir) = find_scratch_dir() else {
        return;
    };
    let backbone = dir.join("Soprano-1.1-80M-Q8_0.gguf");
    let decoder = dir.join("mmproj-Soprano-1.1-80M-F16.gguf");
    let assets = SopranoAssets::load_files_with_mode(&backbone, &decoder, VocosWeightMode::F16)
        .expect("load soprano assets");
    let pool = CpuPool::new(2);
    let fox_h = read_f32_fixture("fox_h_states.f32");
    let fox_frames = fox_h.len() / assets.decoder_config.projection_dim;

    let old_opts = VocosDecodeOptions {
        zero_dc_nyquist: false,
    };
    let new_opts = VocosDecodeOptions::default();

    let old_pcm =
        VocosDecoder::decode_all(&assets.vocos, &pool, &fox_h, fox_frames, old_opts, false)
            .expect("real fox old decode")
            .pcm;
    let new_pcm =
        VocosDecoder::decode_all(&assets.vocos, &pool, &fox_h, fox_frames, new_opts, false)
            .expect("real fox new decode")
            .pcm;
    let (stream_pcm, _) = run_windowed(&assets.vocos, &pool, &fox_h, fox_frames, 4, 16, new_opts);

    let (old_w, old_q, old_qp, old_l, old_lp) = measure_nyquist_quiet_loud(&old_pcm);
    let (new_w, new_q, new_qp, new_l, new_lp) = measure_nyquist_quiet_loud(&new_pcm);
    let (st_w, st_q, st_qp, st_l, st_lp) = measure_nyquist_quiet_loud(&stream_pcm);
    println!(
        "[real fox Nyquist] OLD: whole={old_w:.1}dB q={old_q:.1} (+{old_qp:.1}) l={old_l:.1} (+{old_lp:.1}) | \
         NEW whole: whole={new_w:.1}dB q={new_q:.1} (+{new_qp:.1}) l={new_l:.1} (+{new_lp:.1}) | \
         NEW stream: whole={st_w:.1}dB q={st_q:.1} (+{st_qp:.1}) l={st_l:.1} (+{st_lp:.1})"
    );

    // Old real Soprano output clearly exhibits the ~-64 dBFS Nyquist tone in quiet & loud speech.
    assert!(
        old_w > -72.0 && old_q > -72.0 && old_l > -72.0 && old_qp > 15.0 && old_lp > 8.0,
        "expected old real Soprano output to fail Nyquist gate: whole={old_w:.1} q={old_q:.1} ({old_qp:+.1}) l={old_l:.1} ({old_lp:+.1})"
    );
    // New default (whole & streaming) removes the 16 kHz tone completely in both quiet and loud speech.
    assert!(
        new_w < -100.0 && new_q < -105.0 && new_l < -95.0 && new_qp < -15.0 && new_lp < -15.0,
        "new real whole Nyquist failed: whole={new_w:.1} q={new_q:.1} ({new_qp:+.1}) l={new_l:.1} ({new_lp:+.1})"
    );
    assert!(
        st_w < -100.0 && st_q < -105.0 && st_l < -95.0 && st_qp < -15.0 && st_lp < -15.0,
        "new real stream Nyquist failed: whole={st_w:.1} q={st_q:.1} ({st_qp:+.1}) l={st_l:.1} ({st_lp:+.1})"
    );
    // Rest of the sound stays unchanged: verify waveform correlation, exact streaming invariance,
    // and that interior speech-band bins (156 Hz .. 15 kHz) are unchanged to float32 precision.
    let (diff_err, diff_r) = compare_f32(&new_pcm, &old_pcm);
    let (st_err, st_r) = compare_f32(&stream_pcm, &new_pcm);
    assert!(
        diff_r > 0.9995 && diff_err < 5e-3,
        "rest of speech changed unexpectedly: r={diff_r} max_err={diff_err}"
    );
    assert!(
        st_err < 1e-5 && st_r > 0.999999,
        "streaming invariance broken with zero_dc_nyquist=true: err={st_err} r={st_r}"
    );
    let win_len = 2048usize;
    let win: Vec<f64> = (0..win_len)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / win_len as f64).cos()))
        .collect();
    // Verify both low-frequency (47 Hz..156 Hz, proving DC zeroing is inaudible) and
    // mid/high speech-band bins (156 Hz..15 kHz) are unchanged.
    for &(bin, min_snr_db) in &[
        (3usize, 30.0f64),
        (4, 45.0),
        (10, 80.0),
        (64, 80.0),
        (256, 80.0),
        (512, 80.0),
        (960, 80.0),
    ] {
        let mut sig_p = 0.0f64;
        let mut err_p = 0.0f64;
        let mut s = 0usize;
        while s + win_len <= old_pcm.len() {
            let (mut ro, mut io, mut rd, mut id) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..win_len {
                let ph = -2.0 * std::f64::consts::PI * (bin * i) as f64 / win_len as f64;
                let c = ph.cos() * win[i];
                let sn = ph.sin() * win[i];
                let xo = f64::from(old_pcm[s + i]);
                let xd = f64::from(new_pcm[s + i] - old_pcm[s + i]);
                ro += xo * c;
                io += xo * sn;
                rd += xd * c;
                id += xd * sn;
            }
            sig_p += ro * ro + io * io;
            err_p += rd * rd + id * id;
            s += 1024;
        }
        let snr_db = 10.0 * (sig_p / err_p.max(1e-30)).log10();
        assert!(
            snr_db > min_snr_db,
            "speech-band bin {bin} changed unexpectedly: SNR={snr_db:.1} dB (min {min_snr_db:.1} dB)"
        );
    }
}
