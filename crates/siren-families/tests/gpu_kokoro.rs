// SPDX-License-Identifier: MIT

//! Integration and CPU-parity tests for Kokoro's Vulkan `GpuStageRunner` and forced `Route::Gpu`.

#![cfg(feature = "kokoro")]

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

use siren_core::family::{
    AudioSink, Family, Phone, Route, RouteAbortSignal, RouteContext, Sentence, StepKind,
};
use siren_core::package::load_package;
use siren_families::kokoro::family::{KokoroFamily, KokoroTextFrontend};
use siren_families::kokoro::gpu::GpuStageRunner;
use siren_families::kokoro::runner::{CpuStageRunner, KokoroStageRunner};
use siren_families::kokoro::weights::{KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM, KokoroWeights};
use siren_vulkan::{MAX_GPU_BUFFER_BYTES, MAX_SLAB_BYTES, VkConfig};

fn find_kokoro_package() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("../../.local/scratch/kokoro-model/siren.json"),
        manifest_dir.join("../../../../scratch/kokoro-model/siren.json"),
        PathBuf::from(".local/scratch/kokoro-model/siren.json"),
        PathBuf::from("../../scratch/kokoro-model/siren.json"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn metrics(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    if a.is_empty() {
        return (1.0, 0.0, 0.0);
    }
    let n = a.len() as f64;
    let mean_a = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_b = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut den_a = 0.0f64;
    let mut den_b = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sq_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        let diff = (xd - yd).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sq_err += diff * diff;
        let da = xd - mean_a;
        let db = yd - mean_b;
        num += da * db;
        den_a += da * da;
        den_b += db * db;
    }
    let rmse = (sq_err / n).sqrt();
    let r = if den_a > 0.0 && den_b > 0.0 {
        num / (den_a.sqrt() * den_b.sqrt())
    } else if max_abs == 0.0 {
        1.0
    } else {
        0.0
    };
    (r, max_abs, rmse)
}

fn test_vk_config() -> VkConfig {
    VkConfig {
        low_priority: false,
        priority_mode: None,
        pipeline_cache_dir: None,
        prefer_fp16: true,
        max_buffer_bytes: MAX_GPU_BUFFER_BYTES,
        fence_timeout: Duration::from_secs(30),
        abort_signal: Some(RouteAbortSignal::new()),
    }
}

struct VecSink {
    pcm: Vec<i16>,
}

impl AudioSink for VecSink {
    fn emit(&mut self, samples: &[i16]) {
        self.pcm.extend_from_slice(samples);
    }
}

#[test]
fn gpu_kokoro_route_order_prefers_npu_then_gpu_then_cpu() {
    let pkg = match find_kokoro_package() {
        Some(manifest_path) => {
            load_package(manifest_path.parent().unwrap()).expect("load kokoro package")
        }
        None => siren_core::package::Package {
            dir: PathBuf::from("."),
            format: 1,
            id: "kokoro-route-order".to_string(),
            family: "kokoro".to_string(),
            name: "Kokoro Route Order".to_string(),
            license: "Apache-2.0".to_string(),
            languages: vec!["en-US".to_string()],
            default_voice: "af_heart".to_string(),
            files: Default::default(),
            optional_missing_files: Default::default(),
            voices: vec![siren_core::package::PackageVoice {
                id: "af_heart".to_string(),
                name: "Heart".to_string(),
                language: "en-US".to_string(),
                file_role: None,
            }],
        },
    };
    let fam = KokoroFamily::new();

    let cases: &[(Phone, &[Route], &str)] = &[
        (
            Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            },
            &[Route::Npu, Route::Gpu, Route::Cpu],
            "all capabilities with supported NPU arch",
        ),
        (
            Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: false,
                npu_arch: 0,
            },
            &[Route::Gpu, Route::Cpu],
            "no NPU",
        ),
        (
            Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 68,
            },
            &[Route::Gpu, Route::Cpu],
            "unsupported NPU arch 68",
        ),
        (
            Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 73,
            },
            &[Route::Gpu, Route::Cpu],
            "unsupported NPU arch 73",
        ),
        (
            Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            },
            &[Route::Npu, Route::Cpu],
            "no GPU",
        ),
        (
            Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            },
            &[Route::Cpu],
            "CPU only",
        ),
        (
            Phone {
                has_cpu: false,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            },
            &[],
            "no routes available",
        ),
        (
            Phone {
                has_cpu: false,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            },
            &[Route::Npu, Route::Gpu],
            "NPU and GPU without CPU",
        ),
        (
            Phone {
                has_cpu: false,
                has_gpu: true,
                has_npu: false,
                npu_arch: 0,
            },
            &[Route::Gpu],
            "GPU only",
        ),
        (
            Phone {
                has_cpu: false,
                has_gpu: false,
                has_npu: true,
                npu_arch: 75,
            },
            &[Route::Npu],
            "NPU only with supported arch",
        ),
    ];

    for (phone, expected, label) in cases {
        assert_eq!(fam.routes(&pkg, phone), *expected, "case: {label}");
    }
}

#[test]
fn gpu_kokoro_stage_parity_vs_cpu() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let model_file = pkg.find_file("model").expect("model role");
    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load frontend");
    let voice_ids: Vec<&str> = pkg.voices.iter().map(|v| v.id.as_str()).collect();
    let voice = &pkg.voices[0];

    let cpu_weights = KokoroWeights::load(&model_file.resolved_path).expect("load cpu weights");
    let cpu = CpuStageRunner::new(cpu_weights, 4);

    let phrases = [
        "Hello world.",
        "The quick brown fox jumps over the lazy dog.",
    ];

    for (act_fp16, use_winograd, mode_label) in [
        (false, false, "direct-act-f32"),
        (true, false, "direct-act-f16"),
        (true, true, "wino-act-f16"),
    ] {
        let gpu = GpuStageRunner::load_from_path_with_modes(
            &model_file.resolved_path,
            &voice_ids,
            test_vk_config(),
            4,
            None,
            act_fp16,
            use_winograd,
        )
        .expect("load gpu runner");
        assert!(!gpu.use_gpu_har(), "default use_gpu_har must be false");
        let gpu = gpu.with_gpu_har(true);
        assert_eq!(gpu.use_winograd(), act_fp16 && use_winograd);
        assert!(gpu.use_fp16());

        let slab_bytes = gpu.all_slab_bytes();
        let max_buf = gpu.ctx().max_buffer_allocated_bytes();
        eprintln!(
            "[gpu_kokoro] mode={mode_label} (active_fp16={}, act_fp16={}, wino={}) device='{}' slabs=[{:.2}, {:.2}, {:.2}, {:.2}, {:.2}] MiB",
            gpu.use_fp16(),
            gpu.act_fp16(),
            gpu.use_winograd(),
            gpu.ctx().info.device_name,
            slab_bytes[0] as f64 / (1024.0 * 1024.0),
            slab_bytes[1] as f64 / (1024.0 * 1024.0),
            slab_bytes[2] as f64 / (1024.0 * 1024.0),
            slab_bytes[3] as f64 / (1024.0 * 1024.0),
            slab_bytes[4] as f64 / (1024.0 * 1024.0),
        );
        for (i, &sb) in slab_bytes.iter().enumerate() {
            assert!(
                sb <= MAX_SLAB_BYTES,
                "slab {i} bytes {sb} exceeds MAX_SLAB_BYTES {MAX_SLAB_BYTES}"
            );
        }
        assert!(max_buf <= MAX_GPU_BUFFER_BYTES);

        let min_r = if gpu.use_fp16() { 0.995 } else { 0.999 };
        let baseline_live = gpu.ctx().live_buffer_allocated_bytes();

        for text in phrases {
            let (phonemes, _) = frontend
                .phonemize_for_language(text, &voice.language)
                .expect("phonemize");
            let (tokens, _) = cpu
                .assets()
                .tokenize_with_pads(&phonemes)
                .expect("tokenize");
            let n_tok = tokens.len();
            let style_row = cpu
                .assets()
                .select_style(&voice.id, n_tok - 2)
                .expect("style");
            let style_dec = &style_row[..KOKORO_STYLE_DIM];
            let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

            let c_bert = cpu.run_bert(&tokens).expect("cpu bert");
            let g_bert = gpu.run_bert(&tokens).expect("gpu bert");
            let (r_bert, ma_bert, rmse_bert) = metrics(&c_bert, &g_bert);

            let c_tcnn = cpu.run_text_cnn(&tokens).expect("cpu text_cnn");
            let g_tcnn = gpu.run_text_cnn(&tokens).expect("gpu text_cnn");
            let (r_tcnn, ma_tcnn, rmse_tcnn) = metrics(&c_tcnn, &g_tcnn);

            let c_pros = cpu
                .run_prosody(&c_bert, &c_tcnn, n_tok, style_pred, 1.0)
                .expect("cpu prosody");
            let g_pros = gpu
                .run_prosody(&g_bert, &g_tcnn, n_tok, style_pred, 1.0)
                .expect("gpu prosody");
            assert_eq!(
                c_pros.durations, g_pros.durations,
                "duration mismatch for '{mode_label}'"
            );
            assert_eq!(c_pros.n_frames, g_pros.n_frames, "n_frames mismatch");

            let (c_f0, c_n) = cpu
                .run_f0n(&c_pros.shared, c_pros.n_frames, style_pred)
                .expect("cpu f0n");
            let (g_f0, g_n) = gpu
                .run_f0n(&g_pros.shared, g_pros.n_frames, style_pred)
                .expect("gpu f0n");
            let (r_f0, ma_f0, rmse_f0) = metrics(&c_f0, &g_f0);
            let (r_n, ma_n, rmse_n) = metrics(&c_n, &g_n);

            // Verify GPU har_source matches CPU har_source with identical external noise.
            let n_wav = c_f0.len() * siren_families::kokoro::weights::KOKORO_UPS_TOTAL;
            let ext_noise: Vec<f32> = (0..n_wav * siren_families::kokoro::weights::KOKORO_N_HARM)
                .map(|i| (i as f32 * 0.371).sin() * 0.7)
                .collect();
            let c_har_ext = cpu
                .run_har_source(&c_f0, Some(&ext_noise), 42)
                .expect("cpu har ext");
            let g_har_ext = gpu
                .run_har_source(&c_f0, Some(&ext_noise), 42)
                .expect("gpu har ext");
            let (r_hsrc, ma_hsrc, _) = metrics(&c_har_ext.har_src, &g_har_ext.har_src);
            let c_mags: Vec<f32> = c_har_ext
                .har
                .as_chunks::<22>()
                .0
                .iter()
                .flat_map(|row| row[..11].iter().copied())
                .collect();
            let g_mags: Vec<f32> = g_har_ext
                .har
                .as_chunks::<22>()
                .0
                .iter()
                .flat_map(|row| row[..11].iter().copied())
                .collect();
            let (r_hmag, ma_hmag, _) = metrics(&c_mags, &g_mags);
            // GPU uses exact integer frame position + Sterbenz-safe phase reduction
            // (|gpu - f64| ~ 3e-6), whereas CPU stages.rs rounds (t+0.5)/300-0.5 in f32
            // (up to ~1e-3 drift at large phase). Check tight correlation and bound.
            assert!(
                r_hsrc >= 0.999999 && ma_hsrc <= 1e-3,
                "har_src mismatch ({mode_label}): r={r_hsrc}, max={ma_hsrc}"
            );
            assert!(
                r_hmag >= 0.999999 && ma_hmag <= 1e-3,
                "har_mag mismatch ({mode_label}): r={r_hmag}, max={ma_hmag}"
            );

            // Compare decoder/audio using identical CPU har_source input to isolate GPU error cleanly.
            let har_out = c_har_ext;
            let c_spec = cpu
                .run_decoder_to_spec(
                    &c_pros.asr,
                    c_pros.n_frames,
                    &c_f0,
                    &c_n,
                    &har_out.har,
                    har_out.n_har,
                    style_dec,
                )
                .expect("cpu spec");
            let g_spec = gpu
                .run_decoder_to_spec(
                    &g_pros.asr,
                    g_pros.n_frames,
                    &g_f0,
                    &g_n,
                    &har_out.har,
                    har_out.n_har,
                    style_dec,
                )
                .expect("gpu spec");
            let (r_spec, ma_spec, rmse_spec) = metrics(&c_spec, &g_spec);

            let c_audio = cpu.run_istft(&c_spec, har_out.n_har).expect("cpu istft");
            let g_audio = gpu.run_istft(&g_spec, har_out.n_har).expect("gpu istft");
            let (r_audio, ma_audio, rmse_audio) = metrics(&c_audio, &g_audio);

            eprintln!(
                "[gpu_kokoro] {mode_label} len_tok={n_tok} frames={} | \
                 bert(r={r_bert:.6}, max={ma_bert:.5}, rmse={rmse_bert:.5}) | \
                 tcnn(r={r_tcnn:.6}, max={ma_tcnn:.5}, rmse={rmse_tcnn:.5}) | \
                 f0(r={r_f0:.6}, max={ma_f0:.5}, rmse={rmse_f0:.5}) | \
                 n(r={r_n:.6}, max={ma_n:.5}, rmse={rmse_n:.5}) | \
                 har(src_r={r_hsrc:.6}, src_max={ma_hsrc:.2e}, mag_r={r_hmag:.6}, mag_max={ma_hmag:.2e}) | \
                 spec(r={r_spec:.6}, max={ma_spec:.5}, rmse={rmse_spec:.5}) | \
                 audio(r={r_audio:.6}, max={ma_audio:.5}, rmse={rmse_audio:.5})",
                c_pros.n_frames
            );

            assert!(r_bert >= min_r, "bert r={r_bert} < {min_r}");
            assert!(r_tcnn >= min_r, "text_cnn r={r_tcnn} < {min_r}");
            assert!(r_f0 >= min_r, "f0 r={r_f0} < {min_r}");
            assert!(r_n >= min_r, "n r={r_n} < {min_r}");
            assert!(r_spec >= min_r, "spec r={r_spec} < {min_r}");
            assert!(r_audio >= min_r, "audio r={r_audio} < {min_r}");

            assert_eq!(
                gpu.ctx().live_buffer_allocated_bytes(),
                baseline_live + gpu.workspace_allocated_bytes(),
                "temporary GPU buffer leak detected after synthesis"
            );
        }

        gpu.on_yield().expect("gpu on_yield");
        assert_eq!(
            gpu.workspace_allocated_bytes(),
            0,
            "on_yield must free all workspace buffers"
        );
        assert_eq!(
            gpu.ctx().live_buffer_allocated_bytes(),
            baseline_live,
            "GPU buffer leak detected after on_yield"
        );

        let peak_buf = gpu.ctx().max_buffer_allocated_bytes();
        eprintln!(
            "[gpu_kokoro] mode={mode_label} peak_single_buffer={:.2} MiB",
            peak_buf as f64 / (1024.0 * 1024.0)
        );
        assert!(
            peak_buf <= MAX_GPU_BUFFER_BYTES,
            "peak buffer {peak_buf} exceeds cap {MAX_GPU_BUFFER_BYTES}"
        );

        // Explicitly drop runner and verify zero live tracked allocations via context?
        // GpuStageRunner owns VkContext, so check baseline equality above before drop;
        // Drop frees all slabs and destroys all pipelines before VkContext drops.
        drop(gpu);
    }
}

#[test]
fn gpu_kokoro_forced_route_through_model_lifecycle() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let fam = KokoroFamily::new();
    let ctx = RouteContext {
        route: Route::Gpu,
        threads: 4,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: false,
        call_timeout: Duration::from_secs(30),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    };

    let mut model = fam.open(&pkg, &ctx).expect("open kokoro on Route::Gpu");
    let voice = model.info().voices[0].clone();
    let text = "Hello world.";
    let sent = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };

    let mut speech = model.start(&sent, &voice, 1.0).expect("start speech");
    let mut sink = VecSink { pcm: Vec::new() };
    let mut steps = 0usize;
    loop {
        let step = speech.next(&mut sink).expect("speech step");
        steps += 1;
        if step.kind == StepKind::Done {
            break;
        }
        assert!(steps < 64, "too many steps");
    }
    assert!(!sink.pcm.is_empty(), "expected non-empty PCM output");
    let peak = sink.pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak > 100, "expected audible PCM signal, peak={peak}");

    model.on_yield().expect("model on_yield");
    model.on_resume().expect("on_resume after on_yield");
    eprintln!(
        "[gpu_kokoro] forced Route::Gpu lifecycle OK: steps={steps}, samples={}, peak={peak}",
        sink.pcm.len()
    );
}

#[test]
fn gpu_streaming_load_matches_weights_and_rejects_damaged() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let model_file = pkg.find_file("model").expect("model role");
    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load frontend");
    let voice_ids: Vec<&str> = pkg.voices.iter().map(|v| v.id.as_str()).collect();
    let voice = &pkg.voices[0];

    // Missing voice must be rejected cleanly.
    let missing_err = GpuStageRunner::load_from_path_with_fp16(
        &model_file.resolved_path,
        &["nonexistent_voice_xyz"],
        test_vk_config(),
        4,
        None,
    );
    assert!(
        missing_err.is_err(),
        "expected missing voice to fail streaming load"
    );

    // Truncated GGUF must be rejected cleanly.
    let trunc_path =
        std::env::temp_dir().join(format!("siren_gpu_trunc_test_{}.gguf", std::process::id()));
    {
        use std::io::{Read, Write};
        let mut src = std::fs::File::open(&model_file.resolved_path).expect("open model");
        let mut prefix = vec![0u8; 4096];
        let n = src.read(&mut prefix).expect("read prefix");
        prefix.truncate(n);
        let mut dst = std::fs::File::create(&trunc_path).expect("create trunc file");
        dst.write_all(&prefix).expect("write trunc file");
    }
    let trunc_err = GpuStageRunner::load_from_path_with_fp16(
        &trunc_path,
        &voice_ids,
        test_vk_config(),
        4,
        None,
    );
    let _ = std::fs::remove_file(&trunc_path);
    assert!(
        trunc_err.is_err(),
        "expected truncated GGUF to fail streaming load"
    );

    // Streaming load must match from_weights_with_fp16 identically.
    let streamed = GpuStageRunner::load_from_path_with_fp16(
        &model_file.resolved_path,
        &voice_ids,
        test_vk_config(),
        4,
        None,
    )
    .expect("streaming load");
    let baseline_live = streamed.ctx().live_buffer_allocated_bytes();

    let weights = KokoroWeights::load(&model_file.resolved_path).expect("load weights");
    let from_w = GpuStageRunner::from_weights_with_fp16(weights, test_vk_config(), 4, None)
        .expect("from_weights load");

    assert_eq!(streamed.slab_bytes(), from_w.slab_bytes());

    let (phonemes, _) = frontend
        .phonemize_for_language("Hello world.", &voice.language)
        .expect("phonemize");
    let (tokens, _) = streamed
        .assets()
        .tokenize_with_pads(&phonemes)
        .expect("tokenize");
    let n_tok = tokens.len();
    let style_row = streamed
        .assets()
        .select_style(&voice.id, n_tok - 2)
        .expect("style");
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    let s_bert = streamed.run_bert(&tokens).expect("streamed bert");
    let w_bert = from_w.run_bert(&tokens).expect("weights bert");
    let (r_bert, ma_bert, _) = metrics(&s_bert, &w_bert);
    assert!(
        r_bert > 0.99999 && ma_bert < 1e-4,
        "bert mismatch: r={r_bert}, max_abs={ma_bert}"
    );

    let s_tcnn = streamed.run_text_cnn(&tokens).expect("streamed tcnn");
    let w_tcnn = from_w.run_text_cnn(&tokens).expect("weights tcnn");
    let (r_tcnn, ma_tcnn, _) = metrics(&s_tcnn, &w_tcnn);
    assert!(
        r_tcnn > 0.99999 && ma_tcnn < 1e-4,
        "tcnn mismatch: r={r_tcnn}, max_abs={ma_tcnn}"
    );

    let s_pros = streamed
        .run_prosody(&s_bert, &s_tcnn, n_tok, style_pred, 1.0)
        .expect("streamed prosody");
    let w_pros = from_w
        .run_prosody(&w_bert, &w_tcnn, n_tok, style_pred, 1.0)
        .expect("weights prosody");
    assert_eq!(s_pros.durations, w_pros.durations);
    assert_eq!(s_pros.n_frames, w_pros.n_frames);

    let (s_f0, s_n) = streamed
        .run_f0n(&s_pros.shared, s_pros.n_frames, style_pred)
        .expect("streamed f0n");
    let (w_f0, w_n) = from_w
        .run_f0n(&w_pros.shared, w_pros.n_frames, style_pred)
        .expect("weights f0n");
    let (r_f0, ma_f0, _) = metrics(&s_f0, &w_f0);
    let (r_n, ma_n, _) = metrics(&s_n, &w_n);
    assert!(
        r_f0 > 0.99999 && ma_f0 < 1e-4,
        "f0 mismatch: r={r_f0}, max_abs={ma_f0}"
    );
    assert!(
        r_n > 0.99999 && ma_n < 1e-4,
        "n mismatch: r={r_n}, max_abs={ma_n}"
    );

    let har = streamed.run_har_source(&s_f0, None, 42).expect("har");
    let s_spec = streamed
        .run_decoder_to_spec(
            &s_pros.asr,
            s_pros.n_frames,
            &s_f0,
            &s_n,
            &har.har,
            har.n_har,
            style_dec,
        )
        .expect("streamed spec");
    let w_spec = from_w
        .run_decoder_to_spec(
            &w_pros.asr,
            w_pros.n_frames,
            &w_f0,
            &w_n,
            &har.har,
            har.n_har,
            style_dec,
        )
        .expect("weights spec");
    let (r_spec, ma_spec, _) = metrics(&s_spec, &w_spec);
    assert!(
        r_spec > 0.99999 && ma_spec < 1e-4,
        "spec mismatch: r={r_spec}, max_abs={ma_spec}"
    );

    streamed.on_yield().expect("streamed on_yield");
    assert_eq!(streamed.workspace_allocated_bytes(), 0);
    assert_eq!(streamed.ctx().live_buffer_allocated_bytes(), baseline_live);
    drop(streamed);
    drop(from_w);
    eprintln!(
        "[gpu_kokoro] streaming load matches from_weights (bert max={ma_bert:.6}, tcnn max={ma_tcnn:.6}, f0 max={ma_f0:.6}, n max={ma_n:.6}, spec max={ma_spec:.6})"
    );
}

#[test]
fn gpu_workspace_zero_allocs_on_settled_repeat_and_yield_frees() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let model_file = pkg.find_file("model").expect("model role");
    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load frontend");
    let voice_ids: Vec<&str> = pkg.voices.iter().map(|v| v.id.as_str()).collect();
    let voice = &pkg.voices[0];

    let gpu = GpuStageRunner::load_from_path_with_fp16(
        &model_file.resolved_path,
        &voice_ids,
        test_vk_config(),
        4,
        None,
    )
    .expect("load gpu runner");
    assert!(!gpu.use_gpu_har(), "default use_gpu_har must be false");
    let baseline_live = gpu.ctx().live_buffer_allocated_bytes();

    let (phonemes, _) = frontend
        .phonemize_for_language(
            "The quick brown fox jumps over the lazy dog.",
            &voice.language,
        )
        .expect("phonemize");
    let (tokens, _) = gpu
        .assets()
        .tokenize_with_pads(&phonemes)
        .expect("tokenize");
    let n_tok = tokens.len();
    let style_row = gpu
        .assets()
        .select_style(&voice.id, n_tok - 2)
        .expect("style");
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    let run_once = || -> Vec<f32> {
        let bert = gpu.run_bert(&tokens).expect("bert");
        let tcnn = gpu.run_text_cnn(&tokens).expect("tcnn");
        let pros = gpu
            .run_prosody(&bert, &tcnn, n_tok, style_pred, 1.0)
            .expect("prosody");
        let (f0, n) = gpu
            .run_f0n(&pros.shared, pros.n_frames, style_pred)
            .expect("f0n");
        let har = gpu.run_har_source(&f0, None, 42).expect("cpu har default");
        let spec = gpu
            .run_decoder_to_spec(
                &pros.asr,
                pros.n_frames,
                &f0,
                &n,
                &har.har,
                har.n_har,
                style_dec,
            )
            .expect("spec");
        gpu.run_istft(&spec, har.n_har).expect("istft")
    };

    // Warmup speak populates persistent workspace slots.
    let audio1 = run_once();
    let ws_after_1 = gpu.workspace_allocated_bytes();
    assert!(ws_after_1 > 0, "expected workspace allocations after run 1");
    let snap1 = gpu.ctx().profile_snapshot();

    // Settled repeat must perform ZERO new GPU buffer allocations or frees.
    let audio2 = run_once();
    let snap2 = gpu.ctx().profile_snapshot();
    let delta = snap2.delta_since(&snap1);
    assert_eq!(
        delta.alloc_calls, 0,
        "settled repeat must do 0 GPU allocs, got {}",
        delta.alloc_calls
    );
    assert_eq!(
        delta.free_calls, 0,
        "settled repeat must do 0 GPU frees, got {}",
        delta.free_calls
    );
    assert_eq!(gpu.workspace_allocated_bytes(), ws_after_1);
    let (r12, ma12, _) = metrics(&audio1, &audio2);
    assert!(r12 > 0.99999 && ma12 < 1e-5, "repeat mismatch r={r12}");

    // Yield must release all workspace buffers.
    gpu.on_yield().expect("gpu on_yield");
    assert_eq!(
        gpu.workspace_allocated_bytes(),
        0,
        "on_yield must free all workspace buffers"
    );
    assert_eq!(
        gpu.ctx().live_buffer_allocated_bytes(),
        baseline_live,
        "live bytes must return to slab baseline after on_yield"
    );

    // Resume and synthesize cleanly again.
    gpu.on_resume().expect("on_resume");
    let audio3 = run_once();
    assert!(gpu.workspace_allocated_bytes() > 0);
    let (r13, ma13, _) = metrics(&audio1, &audio3);
    assert!(r13 > 0.99999 && ma13 < 1e-5, "post-resume mismatch r={r13}");
    eprintln!(
        "[gpu_kokoro] zero-alloc repeat OK: ws={:.2} MiB, repeat2 allocs={}, frees={}, submits={}, post-resume r={r13:.6}",
        ws_after_1 as f64 / (1024.0 * 1024.0),
        delta.alloc_calls,
        delta.free_calls,
        delta.submits,
    );
}

#[test]
fn gpu_kokoro_fused_har_resume_on_cpu_materializes_har() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let fam = KokoroFamily::new();
    let gpu_ctx = RouteContext {
        route: Route::Gpu,
        threads: 2,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: false,
        call_timeout: Duration::from_secs(30),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    };
    let cpu_ctx = RouteContext {
        route: Route::Cpu,
        threads: 2,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: false,
        call_timeout: Duration::from_secs(30),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    };

    struct CliGpuHarGuard;
    impl Drop for CliGpuHarGuard {
        fn drop(&mut self) {
            siren_families::set_cli_gpu_har_override(None);
        }
    }
    siren_families::set_cli_gpu_har_override(Some(true));
    let _har_guard = CliGpuHarGuard;

    let mut gpu_model = fam.open(&pkg, &gpu_ctx).expect("open gpu");
    let mut cpu_model = fam.open(&pkg, &cpu_ctx).expect("open cpu");
    let voice = gpu_model.info().voices[0].clone();
    let text = "Hello world, testing resume.";
    let sent = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };

    // Step 1 on GPU prepares the piece with fused empty `har`.
    let mut gpu_speech = gpu_model.start(&sent, &voice, 1.0).expect("start gpu");
    let mut sink = VecSink { pcm: Vec::new() };
    let step = gpu_speech.next(&mut sink).expect("gpu prepare step");
    assert_eq!(step.kind, StepKind::More);
    assert!(sink.pcm.is_empty(), "expected no audio after prepare step");
    let prog = gpu_speech.progress();
    let state = prog
        .state_as::<siren_families::kokoro::family::KokoroProgressState>()
        .expect("kokoro progress state");
    let prep = state.prepared.as_ref().expect("prepared piece");
    assert!(
        prep.har.is_empty(),
        "expected GPU-fused prepare to store empty har"
    );

    // Resume on CPU must lazily compute `har` and finish cleanly with audible PCM.
    let mut cpu_speech = cpu_model.resume(&prog).expect("cpu resume");
    let mut steps = 0usize;
    loop {
        let s = cpu_speech.next(&mut sink).expect("cpu resumed step");
        steps += 1;
        if s.kind == StepKind::Done {
            break;
        }
        assert!(steps < 64, "too many resumed steps");
    }
    let peak = sink.pcm.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(!sink.pcm.is_empty() && peak > 100, "peak={peak}");
    eprintln!(
        "[gpu_kokoro] GPU->CPU fused-har resume OK: samples={}, peak={peak}, steps={steps}",
        sink.pcm.len()
    );
}

#[test]
fn gpu_kokoro_istft_and_fused_decoder_pcm_parity() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[gpu_kokoro] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[gpu_kokoro] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let model_file = pkg.find_file("model").expect("model role");
    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load frontend");
    let voice_ids: Vec<&str> = pkg.voices.iter().map(|v| v.id.as_str()).collect();
    let voice = &pkg.voices[0];

    let gpu = GpuStageRunner::load_from_path_with_fp16(
        &model_file.resolved_path,
        &voice_ids,
        test_vk_config(),
        4,
        None,
    )
    .expect("load gpu runner");
    assert!(!gpu.use_gpu_har(), "default use_gpu_har must be false");
    let gpu = gpu.with_gpu_har(true);
    let baseline_live = gpu.ctx().live_buffer_allocated_bytes();

    let (phonemes, _) = frontend
        .phonemize_for_language(
            "The quick brown fox jumps over the lazy dog.",
            &voice.language,
        )
        .expect("phonemize");
    let (tokens, _) = gpu
        .assets()
        .tokenize_with_pads(&phonemes)
        .expect("tokenize");
    let n_tok = tokens.len();
    let style_row = gpu
        .assets()
        .select_style(&voice.id, n_tok - 2)
        .expect("style");
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    let bert = gpu.run_bert(&tokens).expect("bert");
    let tcnn = gpu.run_text_cnn(&tokens).expect("tcnn");
    let pros = gpu
        .run_prosody(&bert, &tcnn, n_tok, style_pred, 1.0)
        .expect("prosody");
    let (f0, n) = gpu
        .run_f0n(&pros.shared, pros.n_frames, style_pred)
        .expect("f0n");
    let n_har = f0.len() * siren_families::kokoro::weights::KOKORO_UPS_TOTAL
        / siren_families::kokoro::weights::KOKORO_HOP
        + 1;

    let spec = gpu
        .run_decoder_to_spec(&pros.asr, pros.n_frames, &f0, &n, &[], n_har, style_dec)
        .expect("spec");
    let cpu_pool = siren_cpu::CpuPool::new(4);
    let stft_plan = siren_cpu::stft::StftPlan::new(
        siren_families::kokoro::weights::KOKORO_N_FFT,
        siren_families::kokoro::weights::KOKORO_HOP,
    );
    let cpu_istft_ref = stft_plan.istft_logmag_sinphase_par(&cpu_pool, &spec, n_har);
    let gpu_istft = gpu.run_istft(&spec, n_har).expect("gpu istft");
    let (r_st, ma_st, _) = metrics(&cpu_istft_ref, &gpu_istft);
    eprintln!("[gpu_kokoro] standalone run_istft vs CPU: r={r_st:.9}, max_abs={ma_st:.3e}");
    assert!(
        r_st >= 0.999999 && ma_st <= 1e-4,
        "standalone run_istft mismatch r={r_st} max_abs={ma_st}"
    );

    let pcm1 = gpu
        .run_decoder_to_pcm(&pros.asr, pros.n_frames, &f0, &n, &[], n_har, style_dec)
        .expect("fused pcm enabled")
        .expect("run_decoder_to_pcm");
    let (r_f, ma_f, _) = metrics(&cpu_istft_ref, &pcm1);
    eprintln!(
        "[gpu_kokoro] fused run_decoder_to_pcm vs spec+CPU istft: r={r_f:.9}, max_abs={ma_f:.3e}"
    );
    assert!(
        r_f >= 0.999999 && ma_f <= 1e-4,
        "fused run_decoder_to_pcm mismatch r={r_f} max_abs={ma_f}"
    );

    // Settled repeat on run_decoder_to_pcm must perform ZERO allocs/frees.
    let snap1 = gpu.ctx().profile_snapshot();
    let pcm2 = gpu
        .run_decoder_to_pcm(&pros.asr, pros.n_frames, &f0, &n, &[], n_har, style_dec)
        .expect("fused pcm enabled")
        .expect("run_decoder_to_pcm repeat");
    let delta = gpu.ctx().profile_snapshot().delta_since(&snap1);
    assert_eq!(delta.alloc_calls, 0, "expected 0 allocs on settled repeat");
    assert_eq!(delta.free_calls, 0, "expected 0 frees on settled repeat");
    assert_eq!(delta.submits, 1, "expected exactly 1 fused decoder submit");
    let (r12, ma12, _) = metrics(&pcm1, &pcm2);
    assert!(r12 > 0.999999 && ma12 < 1e-6, "repeat mismatch r={r12}");

    gpu.on_yield().expect("gpu on_yield");
    assert_eq!(gpu.workspace_allocated_bytes(), 0);
    assert_eq!(gpu.ctx().live_buffer_allocated_bytes(), baseline_live);
    eprintln!(
        "[gpu_kokoro] fused decoder+istft zero-alloc repeat OK: submits={}, allocs={}, frees={}",
        delta.submits, delta.alloc_calls, delta.free_calls
    );
}
