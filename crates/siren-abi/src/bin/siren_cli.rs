//! Family-agnostic command-line runner for synthesis, WAV output, and JSON timings.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren::siren_abi_version;
use siren_core::SirenStatus;
use siren_core::family::Route;
use siren_core::timing as stage_timing;
use siren_core::wav::write_pcm16_wav_file;
use siren_engine::engine::route_skip_bit;
use siren_engine::{Engine, EngineConfig, SpeakRequest, SpeakResult};
use siren_families::CliPhonemeRunner;

enum InputSpec {
    Text(String),
    TextFile(PathBuf),
    Phonemes(String),
    PhonemesFile(PathBuf),
}

struct CliArgs {
    family: Option<String>,
    route: Route,
    skip_routes: i32,
    model_dir: PathBuf,
    input: InputSpec,
    voice: Option<String>,
    speed: f32,
    threads: i32,
    npu_wait_ms: i32,
    dsp_lib_dir: Option<PathBuf>,
    pipeline_cache_dir: Option<PathBuf>,
    warmup: usize,
    repeats: usize,
    loop_secs: Option<f64>,
    out_wav: Option<PathBuf>,
    out_sentences_dir: Option<PathBuf>,
    all_voices_dir: Option<PathBuf>,
    voices: Option<Vec<String>>,
    pronunciation_rules: bool,
    short_opening: Option<bool>,
    first_group: Option<usize>,
    later_group: Option<usize>,
    gpu_no_fp16: bool,
    gpu_act_fp16: Option<bool>,
    gpu_winograd: Option<bool>,
    gpu_merge_frontend: Option<bool>,
    gpu_merge_decoder: Option<bool>,
    gpu_har: Option<bool>,
    gpu_istft: Option<bool>,
    gpu_priority: Option<siren_vulkan::VkQueuePriorityMode>,
    npu_depth2: Option<bool>,
    npu_fast_kernels: Option<bool>,
    npu_c3: Option<bool>,
    test_npu_inject_nonfinite: Option<siren_families::CliNpuInjectNonFinite>,
    cpu_fast_conv: Option<bool>,
    cpu_fast_conv_fp16: Option<bool>,
    cpu_fused_ops: Option<bool>,
    stage_timings: bool,
    op_timings: bool,
    timeline: bool,
    op_summary: bool,
    sentence_gaps: bool,
    test_yield: bool,
    test_no_dsp_dcache: bool,
}

fn print_usage() {
    let abi = abi_version();
    println!("siren-cli {} (abi {abi})", env!("CARGO_PKG_VERSION"));
    println!("usage:");
    println!("  siren-cli --help | --version");
    println!("  siren-cli bench [options]");
    println!("  siren-cli speak [options]");
    println!(
        "  siren-cli npu-bench [--dsp-dir <dir>] [--suite <name>] [--map-mode <mode>] [--sim] [--quick]"
    );
    println!("  siren-cli npu-diag [options]");
    println!(
        "  siren-cli gpu-check [--pipeline-cache-dir <dir>] [--no-fp16] [--gpu-priority <low|default|none>] [--no-low-priority]"
    );
    println!(
        "  siren-cli gpu-bench [--pipeline-cache-dir <dir>] [--gpu-priority <low|default|none>] [--quick]"
    );
    println!("  siren-cli cpu-check [--fp64-audit]");
    println!(
        "  siren-cli conv-bench --model-dir <dir> --text-file <txt> [--voice <id>] [--threads <n>] [--repeats <n>]"
    );
    println!(
        "  siren-cli teacher-check --model-dir <dir> [--voice <id>] [--threads <n>] (--dump <trace> --text-file <txt> | --verify <trace> [--out-wav <wav>])"
    );
    println!();
    println!("options:");
    println!("  --model-dir <dir>           Folder containing siren.json");
    println!("  --model <dir>               Alias for --model-dir");
    println!("  --family <name>             Optional family assertion checked after load");
    println!("  --route <auto|npu|gpu|cpu>  Execution route (default: cpu)");
    println!(
        "  --skip-route <r[,r...]>     Skip concrete route(s) in auto mode: npu, gpu, cpu (repeatable)"
    );
    println!(
        "  --threads <n>               Worker threads: 0 (engine picks 2) or 1..=8 (default: 0)"
    );
    println!("  --npu-wait-ms <ms>          Wall-clock ms to wait for a busy NPU (default: 1000)");
    println!("  --dsp-lib-dir <dir>         Optional NPU DSP library directory");
    println!("  --pipeline-cache-dir <dir>  Optional GPU pipeline cache directory");
    println!("  --voice <id>                Voice id (defaults to model default voice)");
    println!("  --speed <f32>               Speaking speed multiplier (default: 1.0)");
    println!("  --pronunciation-rules       Enable context pronunciation rules (default)");
    println!(
        "  --no-pronunciation-rules    Disable context pronunciation rules (exact lexicon/G2P)"
    );
    println!("  --text <str>                Plain text to synthesize");
    println!("  --text-file <path>          File containing plain text to synthesize");
    println!("  --phonemes <str>            Raw phoneme sequence (test/comparison mode)");
    println!("  --phonemes-file <path>      One phoneme sequence per line (test/comparison mode)");
    println!("  --warmup <n>                Untimed warmup runs (default: 0)");
    println!("  --repeats <n>               Timed runs (default: 1)");
    println!("  --loop-secs <f64>           Repeat timed runs until elapsed seconds >= value");
    println!("  --out <path.wav>            Output mono PCM16 WAV path");
    println!("  --out-sentences-dir <dir>   Optional dir to write sent_0.wav, sent_1.wav, ...");
    println!(
        "  --all-voices-dir <dir>      Synthesize all (or --voices) voices to <dir>/<voice>.wav"
    );
    println!("  --voices <v1,v2,...>        Comma-separated subset of voices for --all-voices-dir");
    println!("  --short-opening             Enable short-opening decode override");
    println!("  --no-short-opening          Disable short-opening decode override");
    println!(
        "  --first-group <n>           Override streaming first-group size (frames/steps >= 1)"
    );
    println!(
        "  --later-group <n>           Override streaming later-group size (frames/steps >= 1)"
    );
    println!(
        "  --gpu-no-fp16               Unsupported on direct TC4 GPU route (use --gpu-act-f32)"
    );
    println!("  --gpu-act-f16               Use FP16 decoder activations on GPU route (default)");
    println!("  --gpu-act-f32               Use FP32 decoder activations on GPU route");
    println!(
        "  --gpu-winograd              Use 1D Winograd in GPU Generator resblocks (default with F16 act)"
    );
    println!("  --no-gpu-winograd           Disable 1D Winograd in GPU Generator resblocks");
    println!(
        "  --gpu-merge-frontend        Merge GPU frontend into 2 submits per sentence (default)"
    );
    println!("  --no-gpu-merge-frontend     Disable merged GPU frontend (use separate submits)");
    println!(
        "  --gpu-merge-decoder         Merge GPU decoder into 1 submit and precompute AdaIN style (default)"
    );
    println!("  --no-gpu-merge-decoder      Disable merged GPU decoder (use 3 separate submits)");
    println!("  --gpu-har                   Generate harmonic source on GPU fused into decoder");
    println!("  --no-gpu-har                Generate harmonic source on CPU (default)");
    println!("  --gpu-istft                 Run inverse STFT on GPU fused into decoder (default)");
    println!("  --no-gpu-istft              Run inverse STFT on CPU");
    println!(
        "  --npu-depth2                Enable NPU depth-2 non-blocking overlap + style cache (default)"
    );
    println!(
        "  --no-npu-depth2             Disable NPU depth-2 overlap + style cache (v1 blocking path)"
    );
    println!("  --npu-fast-kernels          Enable NPU v75 fast HMX/HVX kernels (default)");
    println!(
        "  --no-npu-fast-kernels       Disable NPU v75 fast HMX/HVX kernels (baseline A/B path)"
    );
    println!("  --npu-c3                    Enable Batch 2 C3 4-thread BiLSTM (default)");
    println!("  --no-npu-c3                 Disable Batch 2 C3 4-thread BiLSTM");
    println!(
        "  --test-npu-inject-nonfinite <none|inf|nan>  Test-only: inject Inf/NaN into first decoder HMX conv"
    );
    println!(
        "  --cpu-fast-conv             Enable CPU streaming fast 1D convs (default on aarch64)"
    );
    println!(
        "  --no-cpu-fast-conv          Disable CPU streaming fast 1D convs (use direct conv1d)"
    );
    println!(
        "  --cpu-fast-conv-fp16        Allow FP16 in CPU decoder convs (default on aarch64 with FEAT_FP16)"
    );
    println!("  --no-cpu-fast-conv-fp16     Force FP32 in CPU decoder convs (Option B fallback)");
    println!(
        "  --cpu-fused-ops             Enable fused AdaIN+Snake, par residual, hw F16 unpack (default)"
    );
    println!("  --no-cpu-fused-ops          Disable fused CPU ops (use separate unfused paths)");
    println!("  --gpu-priority <mode>       GPU queue priority override: low, default, or none");
    println!("  --stage-timings             Print per-stage wall/DSP timing JSONL to stderr");
    println!("  --op-timings                Print per-op DSP batch timing JSONL to stderr");
    println!(
        "  --timeline                  Print unified monotonic CPU+GPU timeline JSONL to stderr"
    );
    println!(
        "  --sentence-gaps             Include emit_ms, max_delta_ms, and max_gap_ms in bench JSON"
    );
    println!(
        "  --test-yield                Exercise mid-speech yield (<1s) + resume on timed runs"
    );
    println!(
        "  --test-no-dsp-dcache        Test-only: disable automatic DSP batch D-cache maintenance"
    );
    println!("  --sim                       (npu-bench/npu-diag) Run on host DSP simulator");
    println!(
        "  --sentences <i,j,...>       (npu-diag) Emit detailed diagnostics only for listed sentence indices"
    );
    println!(
        "  --dump-dir <dir>            (npu-diag) Optional directory for diag.jsonl and per-sentence WAVs"
    );
}

fn abi_version() -> i32 {
    // SAFETY: Pure constant C ABI call with no pointer arguments.
    unsafe { siren_abi_version() }
}

fn next_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_gpu_priority(s: &str) -> Result<siren_vulkan::VkQueuePriorityMode, String> {
    match s {
        "low" => Ok(siren_vulkan::VkQueuePriorityMode::Low),
        "default" => Ok(siren_vulkan::VkQueuePriorityMode::Default),
        "none" => Ok(siren_vulkan::VkQueuePriorityMode::None),
        other => Err(format!(
            "unsupported --gpu-priority '{other}' (expected low, default, or none)"
        )),
    }
}

fn parse_npu_inject_nonfinite(s: &str) -> Result<siren_families::CliNpuInjectNonFinite, String> {
    match s {
        "none" => Ok(siren_families::CliNpuInjectNonFinite::None),
        "inf" => Ok(siren_families::CliNpuInjectNonFinite::Inf),
        "nan" => Ok(siren_families::CliNpuInjectNonFinite::Nan),
        other => Err(format!(
            "unsupported --test-npu-inject-nonfinite '{other}' (expected none, inf, or nan)"
        )),
    }
}

fn parse_route(s: &str) -> Result<Route, String> {
    match s {
        "auto" => Ok(Route::Auto),
        "npu" => Ok(Route::Npu),
        "gpu" => Ok(Route::Gpu),
        "cpu" => Ok(Route::Cpu),
        other => Err(format!(
            "unsupported --route '{other}' (expected auto, npu, gpu, or cpu)"
        )),
    }
}

fn parse_skip_routes(s: &str) -> Result<i32, String> {
    let mut mask = 0i32;
    let mut any = false;
    for part in s.split(',') {
        let name = part.trim();
        if name.is_empty() {
            continue;
        }
        let r = match name {
            "npu" => Route::Npu,
            "gpu" => Route::Gpu,
            "cpu" => Route::Cpu,
            other => {
                return Err(format!(
                    "unsupported --skip-route '{other}' (expected npu, gpu, or cpu)"
                ));
            }
        };
        mask |= route_skip_bit(r);
        any = true;
    }
    if !any {
        return Err("empty --skip-route value (expected npu, gpu, or cpu)".to_string());
    }
    Ok(mask)
}

fn parse_args(raw: &[String]) -> Result<Option<CliArgs>, String> {
    let Some(first) = raw.first().map(String::as_str) else {
        print_usage();
        return Ok(None);
    };

    match first {
        "--version" | "-V" => {
            println!(
                "siren-cli {} (abi {})",
                env!("CARGO_PKG_VERSION"),
                abi_version()
            );
            return Ok(None);
        }
        "--help" | "-h" => {
            print_usage();
            return Ok(None);
        }
        "bench" | "speak" => {}
        other => {
            return Err(format!(
                "unknown command '{other}' (expected bench or speak)"
            ));
        }
    }

    let mut family: Option<String> = None;
    let mut route = Route::Cpu;
    let mut skip_routes = 0i32;
    let mut model_dir: Option<PathBuf> = None;
    let mut input: Option<InputSpec> = None;
    let mut voice: Option<String> = None;
    let mut speed = 1.0f32;
    let mut threads = 0i32;
    let mut npu_wait_ms = 1000i32;
    let mut dsp_lib_dir: Option<PathBuf> = None;
    let mut pipeline_cache_dir: Option<PathBuf> = None;
    let mut warmup = 0usize;
    let mut repeats = 1usize;
    let mut loop_secs: Option<f64> = None;
    let mut out_wav: Option<PathBuf> = None;
    let mut out_sentences_dir: Option<PathBuf> = None;
    let mut all_voices_dir: Option<PathBuf> = None;
    let mut voices: Option<Vec<String>> = None;
    let mut pronunciation_rules = true;
    let mut short_opening: Option<bool> = None;
    let mut first_group: Option<usize> = None;
    let mut later_group: Option<usize> = None;
    let gpu_no_fp16 = false;
    let mut gpu_act_fp16: Option<bool> = None;
    let mut gpu_winograd: Option<bool> = None;
    let mut gpu_merge_frontend: Option<bool> = None;
    let mut gpu_merge_decoder: Option<bool> = None;
    let mut gpu_har: Option<bool> = None;
    let mut gpu_istft: Option<bool> = None;
    let mut gpu_priority: Option<siren_vulkan::VkQueuePriorityMode> = None;
    let mut npu_depth2: Option<bool> = None;
    let mut npu_fast_kernels: Option<bool> = None;
    let mut npu_c3: Option<bool> = None;
    let mut test_npu_inject_nonfinite: Option<siren_families::CliNpuInjectNonFinite> = None;
    let mut cpu_fast_conv: Option<bool> = None;
    let mut cpu_fast_conv_fp16: Option<bool> = None;
    let mut cpu_fused_ops: Option<bool> = None;
    let mut stage_timings = false;
    let mut op_timings = false;
    let mut timeline = false;
    let mut op_summary = false;
    let mut sentence_gaps = false;
    let mut test_yield = false;
    let mut test_no_dsp_dcache = false;

    let set_input = |slot: &mut Option<InputSpec>, spec: InputSpec| -> Result<(), String> {
        if slot.is_some() {
            return Err(
                "pass exactly one of --text, --text-file, --phonemes, or --phonemes-file"
                    .to_string(),
            );
        }
        *slot = Some(spec);
        Ok(())
    };

    let mut i = 1usize;
    while i < raw.len() {
        let flag = raw[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            "--family" => family = Some(next_value(raw, &mut i, flag)?),
            "--route" => route = parse_route(&next_value(raw, &mut i, flag)?)?,
            "--skip-route" => {
                skip_routes |= parse_skip_routes(&next_value(raw, &mut i, flag)?)?;
            }
            "--model" | "--model-dir" => {
                model_dir = Some(PathBuf::from(next_value(raw, &mut i, flag)?));
            }
            "--text" => set_input(&mut input, InputSpec::Text(next_value(raw, &mut i, flag)?))?,
            "--text-file" => set_input(
                &mut input,
                InputSpec::TextFile(PathBuf::from(next_value(raw, &mut i, flag)?)),
            )?,
            "--phonemes" => set_input(
                &mut input,
                InputSpec::Phonemes(next_value(raw, &mut i, flag)?),
            )?,
            "--phonemes-file" => set_input(
                &mut input,
                InputSpec::PhonemesFile(PathBuf::from(next_value(raw, &mut i, flag)?)),
            )?,
            "--voice" => voice = Some(next_value(raw, &mut i, flag)?),
            "--speed" => {
                let v = next_value(raw, &mut i, flag)?;
                speed = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --speed '{v}'"))?;
                if !speed.is_finite() || speed <= 0.0 {
                    return Err(format!("--speed must be finite and > 0, got {speed}"));
                }
            }
            "--threads" => {
                let v = next_value(raw, &mut i, flag)?;
                let parsed = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --threads '{v}'"))?;
                threads = if parsed == 0 { 0 } else { parsed.clamp(1, 8) };
            }
            "--npu-wait-ms" => {
                let v = next_value(raw, &mut i, flag)?;
                let parsed = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --npu-wait-ms '{v}'"))?;
                if parsed < 0 {
                    return Err(format!("--npu-wait-ms must be >= 0, got {parsed}"));
                }
                npu_wait_ms = parsed;
            }
            "--dsp-lib-dir" => {
                dsp_lib_dir = Some(PathBuf::from(next_value(raw, &mut i, flag)?));
            }
            "--pipeline-cache-dir" => {
                pipeline_cache_dir = Some(PathBuf::from(next_value(raw, &mut i, flag)?));
            }
            "--warmup" => {
                let v = next_value(raw, &mut i, flag)?;
                warmup = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warmup '{v}'"))?;
            }
            "--repeats" => {
                let v = next_value(raw, &mut i, flag)?;
                repeats = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --repeats '{v}'"))?;
            }
            "--loop-secs" => {
                let v = next_value(raw, &mut i, flag)?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --loop-secs '{v}'"))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!("--loop-secs must be finite and >= 0, got {parsed}"));
                }
                loop_secs = Some(parsed);
            }
            "--out" => out_wav = Some(PathBuf::from(next_value(raw, &mut i, flag)?)),
            "--out-sentences-dir" => {
                out_sentences_dir = Some(PathBuf::from(next_value(raw, &mut i, flag)?));
            }
            "--all-voices-dir" => {
                all_voices_dir = Some(PathBuf::from(next_value(raw, &mut i, flag)?));
            }
            "--voices" => {
                let v = next_value(raw, &mut i, flag)?;
                let mut list = Vec::new();
                for part in v.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() {
                        list.push(trimmed.to_string());
                    }
                }
                if list.is_empty() {
                    return Err("--voices must contain at least one voice id".to_string());
                }
                voices = Some(list);
            }
            "--pronunciation-rules" => pronunciation_rules = true,
            "--no-pronunciation-rules" => pronunciation_rules = false,
            "--short-opening" => short_opening = Some(true),
            "--no-short-opening" => short_opening = Some(false),
            "--first-group" => {
                let v = next_value(raw, &mut i, flag)?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --first-group '{v}'"))?;
                if parsed == 0 {
                    return Err("--first-group must be >= 1".to_string());
                }
                first_group = Some(parsed);
            }
            "--later-group" => {
                let v = next_value(raw, &mut i, flag)?;
                let parsed = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --later-group '{v}'"))?;
                if parsed == 0 {
                    return Err("--later-group must be >= 1".to_string());
                }
                later_group = Some(parsed);
            }
            "--gpu-no-fp16" => {
                return Err(
                    "--gpu-no-fp16 is unsupported: direct TC4 GPU kernels require FP16 weights (with FP32 accumulation). Use --gpu-act-f32 for FP32 activations."
                        .to_string(),
                );
            }
            "--gpu-act-f16" => gpu_act_fp16 = Some(true),
            "--gpu-act-f32" => gpu_act_fp16 = Some(false),
            "--gpu-winograd" => gpu_winograd = Some(true),
            "--no-gpu-winograd" => gpu_winograd = Some(false),
            "--gpu-merge-frontend" => gpu_merge_frontend = Some(true),
            "--no-gpu-merge-frontend" => gpu_merge_frontend = Some(false),
            "--gpu-merge-decoder" => gpu_merge_decoder = Some(true),
            "--no-gpu-merge-decoder" => gpu_merge_decoder = Some(false),
            "--gpu-har" => gpu_har = Some(true),
            "--no-gpu-har" => gpu_har = Some(false),
            "--gpu-istft" => gpu_istft = Some(true),
            "--no-gpu-istft" => gpu_istft = Some(false),
            "--gpu-priority" => {
                gpu_priority = Some(parse_gpu_priority(&next_value(raw, &mut i, flag)?)?);
            }
            "--npu-depth2" => npu_depth2 = Some(true),
            "--no-npu-depth2" => npu_depth2 = Some(false),
            "--npu-fast-kernels" => npu_fast_kernels = Some(true),
            "--no-npu-fast-kernels" => npu_fast_kernels = Some(false),
            "--npu-c3" => npu_c3 = Some(true),
            "--no-npu-c3" => npu_c3 = Some(false),
            "--test-npu-inject-nonfinite" => {
                test_npu_inject_nonfinite =
                    Some(parse_npu_inject_nonfinite(&next_value(raw, &mut i, flag)?)?);
            }
            "--cpu-fast-conv" => cpu_fast_conv = Some(true),
            "--no-cpu-fast-conv" => cpu_fast_conv = Some(false),
            "--cpu-fast-conv-fp16" => cpu_fast_conv_fp16 = Some(true),
            "--no-cpu-fast-conv-fp16" => cpu_fast_conv_fp16 = Some(false),
            "--cpu-fused-ops" => cpu_fused_ops = Some(true),
            "--no-cpu-fused-ops" => cpu_fused_ops = Some(false),
            "--stage-timings" => stage_timings = true,
            "--op-timings" => op_timings = true,
            "--timeline" => timeline = true,
            "--op-summary" => op_summary = true,
            "--sentence-gaps" => sentence_gaps = true,
            "--test-yield" => test_yield = true,
            "--test-no-dsp-dcache" => test_no_dsp_dcache = true,
            other => return Err(format!("unknown option '{other}'")),
        }
        i += 1;
    }

    let model_dir =
        model_dir.ok_or_else(|| "missing required --model-dir / --model".to_string())?;
    let input = input.ok_or_else(|| {
        "missing required input (--text, --text-file, --phonemes, or --phonemes-file)".to_string()
    })?;

    if voices.is_some() && all_voices_dir.is_none() {
        return Err("--voices requires --all-voices-dir".to_string());
    }
    if all_voices_dir.is_some() && voice.is_some() {
        return Err("pass either --voice or --all-voices-dir, not both".to_string());
    }

    Ok(Some(CliArgs {
        family,
        route,
        skip_routes,
        model_dir,
        input,
        voice,
        speed,
        threads,
        npu_wait_ms,
        dsp_lib_dir,
        pipeline_cache_dir,
        warmup,
        repeats,
        loop_secs,
        out_wav,
        out_sentences_dir,
        all_voices_dir,
        voices,
        pronunciation_rules,
        short_opening,
        first_group,
        later_group,
        gpu_no_fp16,
        gpu_act_fp16,
        gpu_winograd,
        gpu_merge_frontend,
        gpu_merge_decoder,
        gpu_har,
        gpu_istft,
        gpu_priority,
        npu_depth2,
        npu_fast_kernels,
        npu_c3,
        test_npu_inject_nonfinite,
        cpu_fast_conv,
        cpu_fast_conv_fp16,
        cpu_fused_ops,
        stage_timings,
        op_timings,
        timeline,
        op_summary,
        sentence_gaps,
        test_yield,
        test_no_dsp_dcache,
    }))
}

fn load_phoneme_lines(spec: &InputSpec) -> Result<Option<Vec<String>>, String> {
    match spec {
        InputSpec::Phonemes(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("empty --phonemes input".to_string());
            }
            Ok(Some(vec![trimmed.to_string()]))
        }
        InputSpec::PhonemesFile(path) => {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("failed to read phonemes file {}: {e}", path.display()))?;
            let lines: Vec<String> = text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            if lines.is_empty() {
                return Err(format!("no non-empty lines in {}", path.display()));
            }
            Ok(Some(lines))
        }
        InputSpec::Text(_) | InputSpec::TextFile(_) => Ok(None),
    }
}

fn load_input_text(spec: &InputSpec) -> Result<String, String> {
    match spec {
        InputSpec::Text(s) => {
            if s.trim().is_empty() {
                return Err("empty --text input".to_string());
            }
            Ok(s.clone())
        }
        InputSpec::TextFile(path) => {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("failed to read text file {}: {e}", path.display()))?;
            if text.trim().is_empty() {
                return Err(format!("empty text file {}", path.display()));
            }
            Ok(text)
        }
        InputSpec::Phonemes(_) | InputSpec::PhonemesFile(_) => {
            Err("internal error: phoneme input routed through plain-text loader".to_string())
        }
    }
}

/// Read a KiB memory counter field (e.g. `VmRSS:` or `VmHWM:`) from `/proc/self/status`.
fn read_proc_status_kb(prefix: &str) -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(prefix)
            && let Some(num) = rest.split_whitespace().next()
            && let Ok(kb) = num.parse::<u64>()
        {
            return kb;
        }
    }
    0
}

/// Read process live RSS (`VmRSS`) in KiB via `/proc/self/status`.
fn read_current_rss_kb() -> u64 {
    read_proc_status_kb("VmRSS:")
}

/// Read process peak RSS (`VmHWM`) in KiB via `/proc/self/status`.
fn read_peak_rss_kb() -> u64 {
    read_proc_status_kb("VmHWM:")
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

struct RunResult {
    pcm_all: Vec<i16>,
    pcm_sents: Vec<Vec<i16>>,
    sample_rate: i32,
    sentences: usize,
    speak: SpeakResult,
    emit_ms: Vec<f64>,
    audio_ms: Vec<f64>,
    step_count: u64,
    max_step_ms: f64,
    steps_over_800ms: u64,
    rss_kb: u64,
    peak_rss_kb: u64,
}

static PRINT_STAGE_TIMINGS: AtomicBool = AtomicBool::new(false);
static STEP_COUNT: AtomicU64 = AtomicU64::new(0);
static STEP_MAX_US: AtomicU64 = AtomicU64::new(0);
static STEP_OVER_800MS: AtomicU64 = AtomicU64::new(0);

fn reset_step_stats() {
    STEP_COUNT.store(0, Ordering::Relaxed);
    STEP_MAX_US.store(0, Ordering::Relaxed);
    STEP_OVER_800MS.store(0, Ordering::Relaxed);
}

fn snapshot_step_stats() -> (u64, f64, u64) {
    let count = STEP_COUNT.load(Ordering::Relaxed);
    let max_us = STEP_MAX_US.load(Ordering::Relaxed);
    let over_800 = STEP_OVER_800MS.load(Ordering::Relaxed);
    (count, max_us as f64 / 1000.0, over_800)
}

fn observe_stage_timing(stage: &str, wall_ms: f64, dsp_ms: f64, count: usize) {
    if stage == "speech_step" {
        STEP_COUNT.fetch_add(1, Ordering::Relaxed);
        let us = if wall_ms.is_finite() && wall_ms > 0.0 {
            (wall_ms * 1000.0).round() as u64
        } else {
            0
        };
        STEP_MAX_US.fetch_max(us, Ordering::Relaxed);
        if wall_ms > 800.0 {
            STEP_OVER_800MS.fetch_add(1, Ordering::Relaxed);
        }
    }
    if PRINT_STAGE_TIMINGS.load(Ordering::Relaxed) {
        print_stage_timing(stage, wall_ms, dsp_ms, count);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PlaybackGapStats {
    max_delta_ms: f64,
    max_gap_ms: f64,
    playback_gap_count: usize,
    playback_max_gap_ms: f64,
    playback_gap_total_ms: f64,
}

fn compute_playback_gaps(emit_ms: &[f64], audio_ms: &[f64]) -> PlaybackGapStats {
    let mut max_delta_ms = 0.0f64;
    let mut max_gap_ms = 0.0f64;
    let mut playback_gap_count = 0usize;
    let mut playback_max_gap_ms = 0.0f64;
    let mut playback_gap_total_ms = 0.0f64;

    if emit_ms.is_empty() {
        return PlaybackGapStats {
            max_delta_ms,
            max_gap_ms,
            playback_gap_count,
            playback_max_gap_ms,
            playback_gap_total_ms,
        };
    }

    let mut play_cursor_ms = emit_ms[0] + audio_ms.first().copied().unwrap_or(0.0);
    for i in 1..emit_ms.len() {
        let delta = (emit_ms[i] - emit_ms[i - 1]).max(0.0);
        let prev_audio = audio_ms.get(i - 1).copied().unwrap_or(0.0);
        let gap = (delta - prev_audio).max(0.0);
        if delta > max_delta_ms {
            max_delta_ms = delta;
        }
        if gap > max_gap_ms {
            max_gap_ms = gap;
        }

        let cur_audio = audio_ms.get(i).copied().unwrap_or(0.0);
        if emit_ms[i] > play_cursor_ms {
            let underrun = emit_ms[i] - play_cursor_ms;
            playback_gap_count += 1;
            playback_gap_total_ms += underrun;
            if underrun > playback_max_gap_ms {
                playback_max_gap_ms = underrun;
            }
            play_cursor_ms = emit_ms[i] + cur_audio;
        } else {
            play_cursor_ms += cur_audio;
        }
    }

    PlaybackGapStats {
        max_delta_ms,
        max_gap_ms,
        playback_gap_count,
        playback_max_gap_ms,
        playback_gap_total_ms,
    }
}

fn print_stage_timing(stage: &str, wall_ms: f64, dsp_ms: f64, count: usize) {
    eprintln!(
        "{{\"stage\":\"{}\",\"wall_ms\":{:.3},\"dsp_ms\":{:.3},\"count\":{}}}",
        json_escape(stage),
        wall_ms,
        dsp_ms,
        count,
    );
}

fn print_op_timing(rec: &stage_timing::OpTimingRecord<'_>) {
    eprintln!(
        "{{\"op_stage\":\"{}\",\"idx\":{},\"op\":{},\"op_name\":\"{}\",\"m\":{},\"n\":{},\"k\":{},\"kernel\":{},\"stride\":{},\"dilation\":{},\"flags\":{},\"us\":{}}}",
        json_escape(rec.stage),
        rec.index,
        rec.op,
        json_escape(rec.op_name),
        rec.m,
        rec.n,
        rec.k,
        rec.kernel,
        rec.stride,
        rec.dilation,
        rec.flags,
        rec.elapsed_us,
    );
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn query_clock_ns(clk_id: std::ffi::c_int) -> Option<u128> {
    use std::ffi::{c_int, c_long};

    #[repr(C)]
    struct Timespec {
        tv_sec: c_long,
        tv_nsec: c_long,
    }

    // SAFETY: `clock_gettime` is a standard POSIX/libc function in libc.so on Linux/Android.
    unsafe extern "C" {
        fn clock_gettime(clk_id: c_int, tp: *mut Timespec) -> c_int;
    }

    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `&mut ts` is valid and aligned for `clock_gettime`; `clk_id` is a valid Linux clock ID.
    let rc = unsafe { clock_gettime(clk_id, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return None;
    }
    u128::from(ts.tv_sec as u64)
        .checked_mul(1_000_000_000)?
        .checked_add(u128::from(ts.tv_nsec as u64))
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn query_clock_ns(_clk_id: i32) -> Option<u128> {
    None
}

fn query_mono_and_boot_ms() -> (f64, f64) {
    // Linux & Android (Bionic) define CLOCK_MONOTONIC = 1, CLOCK_BOOTTIME = 7.
    let mono_ms = query_clock_ns(1).map_or(0.0, |ns| ns as f64 / 1_000_000.0);
    let boot_ms = query_clock_ns(7).map_or(mono_ms, |ns| ns as f64 / 1_000_000.0);
    (mono_ms, boot_ms)
}

fn run_clock_sleep_ms_cli() -> Result<ExitCode, String> {
    let Some(mono_ns) = query_clock_ns(1) else {
        return Err("clock_gettime(CLOCK_MONOTONIC) unavailable".to_string());
    };
    let Some(boot_ns) = query_clock_ns(7) else {
        return Err("clock_gettime(CLOCK_BOOTTIME) unavailable".to_string());
    };
    let sleep_ms = boot_ns.saturating_sub(mono_ns) / 1_000_000;
    println!("{sleep_ms}");
    Ok(ExitCode::SUCCESS)
}

fn read_sysfs_trimmed(path: &str) -> String {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "-1".to_string())
}

fn run_sysfs_sample_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut interval_ms: u64 = 50;
    let mut out_path: Option<PathBuf> = None;
    let mut max_secs: u64 = 600;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--interval-ms" => {
                interval_ms = next_value(args, &mut i, "--interval-ms")?
                    .parse::<u64>()
                    .map_err(|_| "--interval-ms must be an integer".to_string())?
                    .max(10);
            }
            "--out" => {
                out_path = Some(PathBuf::from(next_value(args, &mut i, "--out")?));
            }
            "--max-secs" => {
                max_secs = next_value(args, &mut i, "--max-secs")?
                    .parse::<u64>()
                    .map_err(|_| "--max-secs must be an integer".to_string())?
                    .max(1);
            }
            other => return Err(format!("unknown sysfs-sample option '{other}'")),
        }
        i += 1;
    }

    let mut out: Box<dyn std::io::Write> = match out_path {
        Some(p) => Box::new(
            fs::File::create(&p).map_err(|e| format!("failed to create {}: {e}", p.display()))?,
        ),
        None => Box::new(std::io::stdout()),
    };
    let _ = writeln!(
        out,
        "mono_ms\tboot_ms\tgpu_freq_hz\tgpu_busy_pct\tgpubusy_raw\tgpu_pwr\tp0_khz\tp2_khz\tp5_khz\tp7_khz"
    );
    let _ = out.flush();

    let start = Instant::now();
    let max_dur = Duration::from_secs(max_secs);
    let step = Duration::from_millis(interval_ms);
    while start.elapsed() < max_dur {
        let (mono_ms, boot_ms) = query_mono_and_boot_ms();
        let gf = {
            let v = read_sysfs_trimmed("/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq");
            if v != "-1" {
                v
            } else {
                read_sysfs_trimmed("/sys/class/kgsl/kgsl-3d0/gpuclk")
            }
        };
        let gbp = read_sysfs_trimmed("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage")
            .replace('%', "")
            .trim()
            .to_string();
        let gbr_raw = read_sysfs_trimmed("/sys/class/kgsl/kgsl-3d0/gpubusy");
        let gbr = {
            let mut it = gbr_raw.split_whitespace();
            match (it.next(), it.next()) {
                (Some(a), Some(b)) => format!("{a}/{b}"),
                _ => "-1".to_string(),
            }
        };
        let gpwr = read_sysfs_trimmed("/sys/class/kgsl/kgsl-3d0/thermal_pwrlevel");
        let p0 = read_sysfs_trimmed("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq");
        let p2 = read_sysfs_trimmed("/sys/devices/system/cpu/cpufreq/policy2/scaling_cur_freq");
        let p5 = read_sysfs_trimmed("/sys/devices/system/cpu/cpufreq/policy5/scaling_cur_freq");
        let p7 = read_sysfs_trimmed("/sys/devices/system/cpu/cpufreq/policy7/scaling_cur_freq");
        if writeln!(
            out,
            "{mono_ms:.2}\t{boot_ms:.2}\t{gf}\t{gbp}\t{gbr}\t{gpwr}\t{p0}\t{p2}\t{p5}\t{p7}"
        )
        .is_err()
        {
            break;
        }
        let _ = out.flush();
        thread::sleep(step);
    }
    Ok(ExitCode::SUCCESS)
}

fn proc_uptime_ms() -> f64 {
    let Ok(content) = fs::read_to_string("/proc/uptime") else {
        return 0.0;
    };
    content
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<f64>().ok())
        .map_or(0.0, |secs| secs * 1000.0)
}

fn emit_timeline_sync(run_idx: i64) {
    let (mono_ms, boot_ms) = query_mono_and_boot_ms();
    eprintln!(
        "{{\"timeline_sync\":true,\"run_idx\":{},\"tl_ms\":{:.3},\"mono_ms\":{:.3},\"boot_ms\":{:.3},\"uptime_ms\":{:.3}}}",
        run_idx,
        stage_timing::timeline_now_ms(),
        mono_ms,
        boot_ms,
        proc_uptime_ms(),
    );
}

fn print_timeline_span(span: &stage_timing::TimelineSpan<'_>) {
    eprintln!(
        "{{\"timeline\":true,\"track\":\"{}\",\"label\":\"{}\",\"t0_ms\":{:.3},\"t1_ms\":{:.3},\"dur_ms\":{:.3},\"hw_ms\":{:.3},\"count\":{}}}",
        json_escape(span.track),
        json_escape(span.label),
        span.t0_ms,
        span.t1_ms,
        span.t1_ms - span.t0_ms,
        span.hw_ms,
        span.count,
    );
}

const OP_SLOT_NAMES: &[&str] = &[
    "conv1d_f32",
    "conv1d_fast_f63",
    "conv1d_fast_rfft64",
    "conv_t1d_f32",
    "dwconv_k3_tm",
    "linear_f32",
    "linear_f16",
    "linear_f16_fast",
    "matvec_f16_fast",
    "linear_q8_0",
    "quantize_q8_0",
    "encoder_mha",
    "bilstm_f32",
    "snake_1d_par",
    "adain_1d_par",
    "adain_snake_1d_par",
    "layer_norm",
    "rms_norm_rows",
    "silu_inplace",
    "elu_inplace",
    "gelu_erf_inplace",
    "other",
];

struct AtomicOpSlot {
    calls: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
}

impl AtomicOpSlot {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
        }
    }
}

static OP_SUMMARY_SLOTS: [AtomicOpSlot; OP_SLOT_NAMES.len()] =
    [const { AtomicOpSlot::new() }; OP_SLOT_NAMES.len()];

fn op_slot_index(name: &str) -> usize {
    for (i, &slot) in OP_SLOT_NAMES.iter().enumerate() {
        if slot == name {
            return i;
        }
    }
    OP_SLOT_NAMES.len() - 1
}

fn record_op_summary(rec: &stage_timing::OpTimingRecord<'_>) {
    let slot = &OP_SUMMARY_SLOTS[op_slot_index(rec.op_name)];
    slot.calls.fetch_add(1, Ordering::Relaxed);
    let us = u64::from(rec.elapsed_us);
    slot.total_us.fetch_add(us, Ordering::Relaxed);
    slot.max_us.fetch_max(us, Ordering::Relaxed);
}

fn reset_op_summary() {
    for slot in &OP_SUMMARY_SLOTS {
        slot.calls.store(0, Ordering::Relaxed);
        slot.total_us.store(0, Ordering::Relaxed);
        slot.max_us.store(0, Ordering::Relaxed);
    }
}

fn flush_op_summary(segment: Option<usize>) {
    let mut rows: Vec<(&'static str, u64, u64, u64)> = Vec::new();
    for (i, slot) in OP_SUMMARY_SLOTS.iter().enumerate() {
        let calls = slot.calls.swap(0, Ordering::Relaxed);
        let total_us = slot.total_us.swap(0, Ordering::Relaxed);
        let max_us = slot.max_us.swap(0, Ordering::Relaxed);
        if calls > 0 {
            rows.push((OP_SLOT_NAMES[i], calls, total_us, max_us));
        }
    }
    if rows.is_empty() {
        return;
    }
    rows.sort_by_key(|a| std::cmp::Reverse(a.2));
    for (name, calls, total_us, max_us) in rows {
        if let Some(seg) = segment {
            println!(
                "{{\"op_summary\":true,\"segment\":{},\"op_name\":\"{}\",\"calls\":{},\"total_ms\":{:.3},\"max_ms\":{:.3}}}",
                seg,
                json_escape(name),
                calls,
                total_us as f64 / 1000.0,
                max_us as f64 / 1000.0,
            );
        } else {
            println!(
                "{{\"op_summary\":true,\"op_name\":\"{}\",\"calls\":{},\"total_ms\":{:.3},\"max_ms\":{:.3}}}",
                json_escape(name),
                calls,
                total_us as f64 / 1000.0,
                max_us as f64 / 1000.0,
            );
        }
    }
    let _ = io::stdout().flush();
}

struct YieldOutcome {
    triggered: bool,
    yield_ms: f64,
    yield_status: SirenStatus,
    resume_status: SirenStatus,
}

#[allow(clippy::too_many_arguments)]
fn execute_run(
    engine: &Arc<Engine>,
    text: &str,
    voice: Option<&str>,
    speed: f32,
    job: i64,
    pronunciation_rules: bool,
    keep_sentences: bool,
    sentence_gaps: bool,
    test_yield: bool,
) -> Result<(RunResult, Option<YieldOutcome>), String> {
    let req = SpeakRequest {
        text,
        voice,
        speed,
        job,
        route: Route::Auto,
        pronunciation_rules,
    };
    let mut pcm_all = Vec::new();
    let mut pcm_sents: Vec<Vec<i16>> = Vec::new();
    let mut sample_rate = engine.model_info().sample_rate;
    let mut max_segment: Option<usize> = None;
    let mut emit_ms: Vec<f64> = Vec::new();
    let mut audio_ms: Vec<f64> = Vec::new();

    let yield_triggered = Arc::new(AtomicBool::new(false));
    let yield_result: Arc<Mutex<Option<(f64, SirenStatus, SirenStatus)>>> =
        Arc::new(Mutex::new(None));
    let mut yield_handle: Option<thread::JoinHandle<()>> = None;

    let mut last_seg: Option<usize> = None;
    let op_summary_active = stage_timing::is_op_enabled();
    let speak_t0 = sentence_gaps.then(Instant::now);
    if sentence_gaps {
        reset_step_stats();
    }

    let (status, speak) = engine.speak(&req, |chunk| {
        if let Some(t0) = speak_t0 {
            let t_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let dur_ms = if chunk.sample_rate > 0 {
                chunk.samples.len() as f64 / chunk.sample_rate as f64 * 1000.0
            } else {
                0.0
            };
            emit_ms.push(t_ms);
            audio_ms.push(dur_ms);
        }
        sample_rate = chunk.sample_rate;
        pcm_all.extend_from_slice(chunk.samples);
        if chunk.segment >= 0 {
            let seg = chunk.segment as usize;
            if op_summary_active
                && let Some(prev) = last_seg
                && seg != prev
            {
                flush_op_summary(Some(prev));
            }
            last_seg = Some(seg);
            max_segment = Some(max_segment.map_or(seg, |m| m.max(seg)));
            if keep_sentences {
                if seg >= pcm_sents.len() {
                    pcm_sents.resize_with(seg + 1, Vec::new);
                }
                pcm_sents[seg].extend_from_slice(chunk.samples);
            }
        }
        if test_yield && !yield_triggered.swap(true, Ordering::AcqRel) {
            let eng = Arc::clone(engine);
            let out = Arc::clone(&yield_result);
            yield_handle = Some(thread::spawn(move || {
                thread::sleep(Duration::from_millis(10));
                let t0 = Instant::now();
                let y_st = eng.yield_hardware(1000);
                let yield_ms = t0.elapsed().as_secs_f64() * 1000.0;
                thread::sleep(Duration::from_millis(50));
                let r_st = eng.resume_hardware();
                *out.lock().unwrap_or_else(|e| e.into_inner()) = Some((yield_ms, y_st, r_st));
            }));
        }
        1
    });

    if let Some(h) = yield_handle {
        let _ = h.join();
    }

    if op_summary_active {
        flush_op_summary(last_seg);
    }

    if status != SirenStatus::Ok {
        return Err(format!("speak failed: {}", status.as_str()));
    }

    let yield_outcome = if test_yield {
        let triggered = yield_triggered.load(Ordering::Acquire);
        let guard = yield_result.lock().unwrap_or_else(|e| e.into_inner());
        let (yield_ms, yield_status, resume_status) =
            guard.unwrap_or((0.0, SirenStatus::Internal, SirenStatus::Internal));
        Some(YieldOutcome {
            triggered,
            yield_ms,
            yield_status,
            resume_status,
        })
    } else {
        None
    };

    let (step_count, max_step_ms, steps_over_800ms) = if sentence_gaps {
        snapshot_step_stats()
    } else {
        (0, 0.0, 0)
    };
    let sentences = max_segment.map_or(0, |m| m + 1);
    Ok((
        RunResult {
            pcm_all,
            pcm_sents,
            sample_rate,
            sentences,
            speak,
            emit_ms,
            audio_ms,
            step_count,
            max_step_ms,
            steps_over_800ms,
            rss_kb: read_current_rss_kb(),
            peak_rss_kb: read_peak_rss_kb(),
        },
        yield_outcome,
    ))
}

fn write_outputs(args: &CliArgs, run: &RunResult) -> Result<(), String> {
    if let Some(ref out_path) = args.out_wav {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
        write_pcm16_wav_file(out_path, &run.pcm_all, run.sample_rate).map_err(|e| e.message)?;
    }

    if let Some(ref dir) = args.out_sentences_dir {
        fs::create_dir_all(dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
        for (i, pcm) in run.pcm_sents.iter().enumerate() {
            let p = dir.join(format!("sent_{i}.wav"));
            write_pcm16_wav_file(&p, pcm, run.sample_rate).map_err(|e| e.message)?;
        }
    }

    Ok(())
}

struct LoadDetails {
    load_ms: f64,
    speed_test_rtf: Option<f64>,
    speed_test_ms: Option<f64>,
    detail: String,
}

fn format_load_details_json(load: &LoadDetails) -> String {
    let st_ms = match load.speed_test_ms {
        Some(v) => format!("{v:.3}"),
        None => "null".to_string(),
    };
    let st_rtf = match load.speed_test_rtf {
        Some(v) => format!("{v:.6}"),
        None => "null".to_string(),
    };
    format!(
        "{{\"load_ms\":{:.3},\"speed_test_ms\":{st_ms},\"speed_test_rtf\":{st_rtf},\"detail\":\"{}\"}}",
        load.load_ms,
        json_escape(&load.detail),
    )
}

fn print_run_json(args: &CliArgs, family: &str, voice: &str, run: &RunResult, load: &LoadDetails) {
    let audio_s = if run.sample_rate > 0 {
        run.pcm_all.len() as f64 / run.sample_rate as f64
    } else {
        0.0
    };
    let rtf = if audio_s > 0.0 {
        (run.speak.total_ms / 1000.0) / audio_s
    } else {
        0.0
    };

    if args.sentence_gaps {
        let gaps = compute_playback_gaps(&run.emit_ms, &run.audio_ms);
        let emit_list: Vec<String> = run.emit_ms.iter().map(|t| format!("{t:.3}")).collect();
        let audio_list: Vec<String> = run.audio_ms.iter().map(|t| format!("{t:.3}")).collect();
        let load_json = format_load_details_json(load);
        println!(
            "{{\"route\":\"{}\",\"family\":\"{}\",\"threads\":{},\"voice\":\"{}\",\"speed\":{:.4},\"sentences\":{},\"samples\":{},\"sample_rate\":{},\"audio_s\":{:.6},\"first_output_ms\":{:.3},\"total_ms\":{:.3},\"cpu_ms\":{:.3},\"hardware_wait_ms\":{:.3},\"fell_back\":{},\"fallback_reason\":\"{}\",\"stopped\":{},\"rtf\":{:.6},\"rss_kb\":{},\"peak_rss_kb\":{},\"unknown_symbols\":{},\"fallbacks\":{},\"emit_ms\":[{}],\"chunk_audio_ms\":[{}],\"max_delta_ms\":{:.3},\"max_gap_ms\":{:.3},\"playback_gap_count\":{},\"playback_max_gap_ms\":{:.3},\"playback_gap_total_ms\":{:.3},\"step_count\":{},\"max_step_ms\":{:.3},\"steps_over_800ms\":{},\"load\":{}}}",
            json_escape(run.speak.route.as_str()),
            json_escape(family),
            args.threads,
            json_escape(voice),
            args.speed,
            run.sentences,
            run.pcm_all.len(),
            run.sample_rate,
            audio_s,
            run.speak.first_output_ms,
            run.speak.total_ms,
            run.speak.cpu_ms,
            run.speak.hardware_wait_ms,
            run.speak.fell_back,
            run.speak.fallback_reason.as_str(),
            run.speak.stopped,
            rtf,
            run.rss_kb,
            run.peak_rss_kb,
            run.speak.unknown_symbols,
            run.speak.fallbacks,
            emit_list.join(","),
            audio_list.join(","),
            gaps.max_delta_ms,
            gaps.max_gap_ms,
            gaps.playback_gap_count,
            gaps.playback_max_gap_ms,
            gaps.playback_gap_total_ms,
            run.step_count,
            run.max_step_ms,
            run.steps_over_800ms,
            load_json,
        );
    } else {
        let load_json = format_load_details_json(load);
        println!(
            "{{\"route\":\"{}\",\"family\":\"{}\",\"threads\":{},\"voice\":\"{}\",\"speed\":{:.4},\"sentences\":{},\"samples\":{},\"sample_rate\":{},\"audio_s\":{:.6},\"first_output_ms\":{:.3},\"total_ms\":{:.3},\"cpu_ms\":{:.3},\"hardware_wait_ms\":{:.3},\"fell_back\":{},\"fallback_reason\":\"{}\",\"stopped\":{},\"rtf\":{:.6},\"rss_kb\":{},\"peak_rss_kb\":{},\"unknown_symbols\":{},\"fallbacks\":{},\"load\":{}}}",
            json_escape(run.speak.route.as_str()),
            json_escape(family),
            args.threads,
            json_escape(voice),
            args.speed,
            run.sentences,
            run.pcm_all.len(),
            run.sample_rate,
            audio_s,
            run.speak.first_output_ms,
            run.speak.total_ms,
            run.speak.cpu_ms,
            run.speak.hardware_wait_ms,
            run.speak.fell_back,
            run.speak.fallback_reason.as_str(),
            run.speak.stopped,
            rtf,
            run.rss_kb,
            run.peak_rss_kb,
            run.speak.unknown_symbols,
            run.speak.fallbacks,
            load_json,
        );
    }
}

fn run_npu_bench_cli(args: &[String]) -> Result<(), String> {
    let mut dsp_dir: Option<PathBuf> = None;
    let mut use_sim = false;
    let mut quick = false;
    let mut suite = siren_hexagon::BenchSuite::All;
    let mut map_mode: Option<siren_hexagon::SlabMapMode> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(());
            }
            "--dsp-dir" => {
                dsp_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--suite" => {
                let v = next_value(args, &mut i, flag)?;
                suite = siren_hexagon::BenchSuite::parse(&v)?;
            }
            "--map-mode" => {
                let v = next_value(args, &mut i, flag)?;
                map_mode = Some(siren_hexagon::SlabMapMode::parse(&v)?);
            }
            "--sim" => use_sim = true,
            "--quick" => quick = true,
            other => return Err(format!("unknown option '{other}' for npu-bench")),
        }
        i += 1;
    }

    let cfg = siren_hexagon::BenchConfig {
        quick,
        suite,
        map_mode,
    };
    if use_sim {
        #[cfg(all(unix, not(target_os = "android")))]
        {
            let transport = match dsp_dir.as_deref() {
                Some(dir) => siren_hexagon::HostSimTransport::open(dir),
                None => siren_hexagon::HostSimTransport::open_default(),
            }
            .map_err(|e| e.message)?;
            siren_hexagon::run_npu_bench(&transport, &cfg).map_err(|e| e.message)
        }
        #[cfg(not(all(unix, not(target_os = "android"))))]
        {
            let _ = dsp_dir;
            let _ = cfg;
            return Err("--sim is not supported on this platform".to_string());
        }
    } else {
        let transport =
            siren_hexagon::FastRpcTransport::open(dsp_dir.as_deref()).map_err(|e| e.message)?;
        siren_hexagon::run_npu_bench(&transport, &cfg).map_err(|e| e.message)
    }
}

fn run_phonemes_mode(args: &CliArgs, lines: &[String]) -> Result<(), String> {
    let t_load = Instant::now();
    let runner = CliPhonemeRunner::load_with_route(
        &args.model_dir,
        args.family.as_deref(),
        args.threads,
        args.route,
        args.pipeline_cache_dir.clone(),
    )
    .map_err(|e| e.message)?;
    let load_details = LoadDetails {
        load_ms: t_load.elapsed().as_secs_f64() * 1000.0,
        speed_test_rtf: None,
        speed_test_ms: None,
        detail: String::new(),
    };
    let keep_sents = args.out_sentences_dir.is_some();

    for _ in 0..args.warmup {
        let _ = runner
            .run_lines(lines, args.voice.as_deref(), args.speed, false)
            .map_err(|e| e.message)?;
    }

    let bench_start = Instant::now();
    let mut last_run: Option<RunResult> = None;
    let mut timed_done = 0usize;

    while timed_done < args.repeats
        || args
            .loop_secs
            .is_some_and(|secs| bench_start.elapsed().as_secs_f64() < secs)
    {
        let ph_run = runner
            .run_lines(lines, args.voice.as_deref(), args.speed, keep_sents)
            .map_err(|e| e.message)?;
        let sentences = if keep_sents {
            ph_run.pcm_sents.len()
        } else {
            lines.len()
        };
        let samples = ph_run.pcm_all.len() as i64;
        let res = RunResult {
            pcm_all: ph_run.pcm_all,
            pcm_sents: ph_run.pcm_sents,
            sample_rate: ph_run.sample_rate,
            sentences,
            speak: SpeakResult {
                route: ph_run.route,
                first_output_ms: ph_run.first_audio_ms,
                total_ms: ph_run.total_ms,
                cpu_ms: ph_run.cpu_ms,
                samples,
                unknown_symbols: ph_run.unknown_symbols,
                text_done: 0,
                fallbacks: 0,
                ..SpeakResult::default()
            },
            emit_ms: Vec::new(),
            audio_ms: Vec::new(),
            step_count: 0,
            max_step_ms: 0.0,
            steps_over_800ms: 0,
            rss_kb: read_current_rss_kb(),
            peak_rss_kb: read_peak_rss_kb(),
        };
        print_run_json(args, &ph_run.family, &ph_run.voice, &res, &load_details);
        last_run = Some(res);
        timed_done += 1;
    }

    if let Some(ref res) = last_run {
        write_outputs(args, res)?;
    }
    Ok(())
}

fn parse_npu_diag_args(args: &[String]) -> Result<Option<siren_families::NpuDiagConfig>, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut dsp_lib_dir: Option<PathBuf> = None;
    let mut use_host_sim = false;
    let mut text: Option<String> = None;
    let mut text_file: Option<PathBuf> = None;
    let mut voice: Option<String> = None;
    let mut speed = 1.0f32;
    let mut threads = 2i32;
    let mut sentences: Option<Vec<usize>> = None;
    let mut dump_dir: Option<PathBuf> = None;
    let mut test_no_dsp_dcache = false;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            "--model-dir" | "--model" => {
                model_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--dsp-lib-dir" | "--dsp-dir" => {
                dsp_lib_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--sim" => use_host_sim = true,
            "--text" => {
                if text.is_some() || text_file.is_some() {
                    return Err("pass exactly one of --text or --text-file".to_string());
                }
                text = Some(next_value(args, &mut i, flag)?);
            }
            "--text-file" => {
                if text.is_some() || text_file.is_some() {
                    return Err("pass exactly one of --text or --text-file".to_string());
                }
                text_file = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--voice" => voice = Some(next_value(args, &mut i, flag)?),
            "--speed" => {
                let v = next_value(args, &mut i, flag)?;
                speed = v
                    .parse::<f32>()
                    .map_err(|_| format!("invalid --speed '{v}'"))?;
                if !speed.is_finite() || speed <= 0.0 {
                    return Err(format!("--speed must be finite and > 0, got {speed}"));
                }
            }
            "--threads" => {
                let v = next_value(args, &mut i, flag)?;
                threads = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --threads '{v}'"))?
                    .clamp(1, 8);
            }
            "--sentences" => {
                let v = next_value(args, &mut i, flag)?;
                let mut list = Vec::new();
                for part in v.split(',') {
                    let trimmed = part.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let idx = trimmed
                        .parse::<usize>()
                        .map_err(|_| format!("invalid sentence index '{trimmed}'"))?;
                    list.push(idx);
                }
                if list.is_empty() {
                    return Err("--sentences must contain at least one index".to_string());
                }
                sentences = Some(list);
            }
            "--dump-dir" => {
                dump_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--test-no-dsp-dcache" => test_no_dsp_dcache = true,
            other => return Err(format!("unknown option '{other}' for npu-diag")),
        }
        i += 1;
    }

    let model_dir = model_dir
        .ok_or_else(|| "missing required --model-dir / --model for npu-diag".to_string())?;
    let input_text = match (text, text_file) {
        (Some(t), None) => {
            if t.trim().is_empty() {
                return Err("empty --text input".to_string());
            }
            t
        }
        (None, Some(path)) => {
            let t = fs::read_to_string(&path)
                .map_err(|e| format!("failed to read text file {}: {e}", path.display()))?;
            if t.trim().is_empty() {
                return Err(format!("empty text file {}", path.display()));
            }
            t
        }
        _ => return Err("missing required --text or --text-file for npu-diag".to_string()),
    };

    Ok(Some(siren_families::NpuDiagConfig {
        model_dir,
        dsp_lib_dir,
        use_host_sim,
        text: input_text,
        voice,
        speed,
        threads,
        sentences,
        dump_dir,
        test_no_dsp_dcache,
    }))
}

fn run_npu_diag_cli(args: &[String]) -> Result<ExitCode, String> {
    let cfg = match parse_npu_diag_args(args) {
        Ok(Some(c)) => c,
        Ok(None) => return Ok(ExitCode::SUCCESS),
        Err(msg) => {
            eprintln!("error: {msg}");
            return Ok(ExitCode::from(2));
        }
    };
    if cfg.test_no_dsp_dcache {
        siren_hexagon::set_global_test_disable_auto_dcache(true);
    }
    let diag_res = siren_families::run_npu_stage_diag(&cfg);
    if cfg.test_no_dsp_dcache {
        siren_hexagon::set_global_test_disable_auto_dcache(false);
    }
    match diag_res {
        Ok(true) => Ok(ExitCode::SUCCESS),
        Ok(false) => Ok(ExitCode::from(1)),
        Err(e) => Err(e.message),
    }
}

fn cache_outcome_str(outcome: siren_vulkan::CacheLoadOutcome) -> &'static str {
    match outcome {
        siren_vulkan::CacheLoadOutcome::Disabled => "disabled",
        siren_vulkan::CacheLoadOutcome::CreatedFresh => "created_fresh",
        siren_vulkan::CacheLoadOutcome::Loaded => "loaded",
        siren_vulkan::CacheLoadOutcome::RebuiltCorrupt => "rebuilt_corrupt",
        siren_vulkan::CacheLoadOutcome::RebuiltMismatch => "rebuilt_mismatch",
    }
}

fn fmt_json_f64(v: f64, sci: bool) -> String {
    if !v.is_finite() {
        return "null".to_string();
    }
    if sci {
        format!("{v:.6e}")
    } else {
        format!("{v:.6}")
    }
}

fn parse_teacher_check_args(
    args: &[String],
) -> Result<Option<siren_families::TeacherDiagConfig>, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut voice: Option<String> = None;
    let mut threads = 2i32;
    let mut dump_path: Option<PathBuf> = None;
    let mut text_file: Option<PathBuf> = None;
    let mut verify_path: Option<PathBuf> = None;
    let mut out_wav: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(None);
            }
            "--model-dir" | "--model" => {
                model_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--voice" => voice = Some(next_value(args, &mut i, flag)?),
            "--threads" => {
                let v = next_value(args, &mut i, flag)?;
                threads = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --threads '{v}'"))?
                    .clamp(1, 8);
            }
            "--dump" => dump_path = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            "--text-file" => text_file = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            "--verify" => verify_path = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            "--out-wav" => out_wav = Some(PathBuf::from(next_value(args, &mut i, flag)?)),
            other => return Err(format!("unknown option '{other}' for teacher-check")),
        }
        i += 1;
    }

    let model_dir = model_dir
        .ok_or_else(|| "missing required --model-dir / --model for teacher-check".to_string())?;
    let mode = match (dump_path, verify_path) {
        (Some(trace_path), None) => {
            if out_wav.is_some() {
                return Err("--out-wav is only valid with --verify".to_string());
            }
            let text_file = text_file.ok_or_else(|| {
                "missing required --text-file for teacher-check --dump".to_string()
            })?;
            siren_families::TeacherDiagMode::Dump {
                trace_path,
                text_file,
            }
        }
        (None, Some(trace_path)) => {
            if text_file.is_some() {
                return Err("--text-file is only valid with --dump".to_string());
            }
            siren_families::TeacherDiagMode::Verify {
                trace_path,
                out_wav,
            }
        }
        _ => {
            return Err("pass exactly one of --dump <trace> or --verify <trace>".to_string());
        }
    };

    Ok(Some(siren_families::TeacherDiagConfig {
        model_dir,
        voice,
        threads,
        mode,
    }))
}

fn run_teacher_check_cli(args: &[String]) -> Result<ExitCode, String> {
    let cfg = match parse_teacher_check_args(args) {
        Ok(Some(c)) => c,
        Ok(None) => return Ok(ExitCode::SUCCESS),
        Err(msg) => {
            eprintln!("error: {msg}");
            return Ok(ExitCode::from(2));
        }
    };
    match siren_families::run_teacher_diag(&cfg) {
        Ok(()) => Ok(ExitCode::SUCCESS),
        Err(e) => Err(e.message),
    }
}

fn run_conv_bench_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut text_file: Option<PathBuf> = None;
    let mut voice: Option<String> = None;
    let mut threads = 2i32;
    let mut repeats = 3usize;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                println!(
                    "usage: siren-cli conv-bench --model-dir <dir> --text-file <txt> [--voice <id>] [--threads <n>] [--repeats <n>]"
                );
                return Ok(ExitCode::SUCCESS);
            }
            "--model-dir" | "--model" => {
                model_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--text-file" => {
                text_file = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--voice" => voice = Some(next_value(args, &mut i, flag)?),
            "--threads" => {
                let v = next_value(args, &mut i, flag)?;
                threads = v
                    .parse::<i32>()
                    .map_err(|_| format!("invalid --threads '{v}'"))?
                    .clamp(1, 8);
            }
            "--repeats" => {
                let v = next_value(args, &mut i, flag)?;
                repeats = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --repeats '{v}'"))?
                    .max(1);
            }
            other => {
                eprintln!("error: unknown option '{other}' for conv-bench");
                return Ok(ExitCode::from(2));
            }
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or_else(|| "conv-bench requires --model-dir <dir>".to_string())?;
    let text_file = text_file.ok_or_else(|| "conv-bench requires --text-file <txt>".to_string())?;
    let cfg = siren_families::ConvBenchConfig {
        model_dir,
        text_file,
        voice,
        threads,
        repeats,
    };
    let ok = siren_families::run_conv_bench(&cfg).map_err(|e| e.message)?;
    if ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn run_cpu_check_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut run_fp64 = false;
    for a in args {
        match a.as_str() {
            "-h" | "--help" => {
                println!("usage: siren-cli cpu-check [--fp64-audit]");
                return Ok(ExitCode::SUCCESS);
            }
            "--fp64-audit" => run_fp64 = true,
            other => {
                eprintln!("error: unknown option '{other}' for cpu-check");
                return Ok(ExitCode::from(2));
            }
        }
    }
    let t0 = Instant::now();
    let report = siren_cpu::self_check::run_cpu_self_check();
    let feats_json: Vec<String> = report
        .features
        .iter()
        .map(|f| format!("\"{}\"", json_escape(f)))
        .collect();
    println!(
        "{{\"cpu_info\":true,\"arch\":\"{}\",\"features\":[{}]}}",
        json_escape(report.arch),
        feats_json.join(","),
    );
    let mut failures: Vec<String> = Vec::new();
    for c in &report.checks {
        if let Some(ref err_msg) = c.error {
            println!(
                "{{\"cpu_kernel\":\"{}\",\"pass\":{},\"has_non_finite\":{},\"max_abs_err\":{},\"error\":\"{}\"}}",
                json_escape(c.name),
                c.passed,
                c.has_non_finite,
                fmt_json_f64(f64::from(c.max_abs_err), true),
                json_escape(err_msg),
            );
        } else {
            println!(
                "{{\"cpu_kernel\":\"{}\",\"pass\":{},\"has_non_finite\":{},\"max_abs_err\":{}}}",
                json_escape(c.name),
                c.passed,
                c.has_non_finite,
                fmt_json_f64(f64::from(c.max_abs_err), true),
            );
        }
        if !c.passed {
            failures.push(format!(
                "{}: {}",
                c.name,
                c.error.as_deref().unwrap_or("failed")
            ));
        }
    }
    let mut all_ok = report.all_passed;
    let mut has_non_finite = report.has_non_finite;
    let mut total_checks = report.checks.len();
    if run_fp64 {
        let fp64 = siren_cpu::self_check::run_cpu_fp64_audit();
        for c in &fp64.checks {
            let ratio = if c.old_err_fp64 > 0.0 {
                c.new_err_fp64 / c.old_err_fp64
            } else if c.new_err_fp64 == 0.0 {
                1.0
            } else {
                f64::INFINITY
            };
            println!(
                "{{\"fp64_audit\":true,\"kernel\":\"{}\",\"old_err_fp64\":{},\"new_err_fp64\":{},\"ratio\":{},\"diagnostic_only\":{},\"pass\":{}}}",
                json_escape(c.name),
                fmt_json_f64(c.old_err_fp64, true),
                fmt_json_f64(c.new_err_fp64, true),
                fmt_json_f64(ratio, false),
                c.diagnostic_only,
                c.passed,
            );
            if !c.diagnostic_only && !c.passed {
                if !c.new_err_fp64.is_finite() {
                    has_non_finite = true;
                }
                failures.push(format!(
                    "fp64:{}: old={:.3e} new={:.3e}",
                    c.name, c.old_err_fp64, c.new_err_fp64
                ));
            }
        }
        total_checks += fp64.checks.len();
        all_ok &= fp64.all_passed;
    }
    println!(
        "{{\"cpu_check_summary\":true,\"all_passed\":{},\"has_non_finite\":{},\"kernels_run\":{},\"failed_count\":{},\"failures\":{},\"elapsed_ms\":{:.3}}}",
        all_ok,
        has_non_finite,
        total_checks,
        failures.len(),
        fmt_json_str_array(&failures),
        t0.elapsed().as_secs_f64() * 1000.0,
    );
    if has_non_finite {
        Ok(ExitCode::from(2))
    } else if !all_ok {
        Ok(ExitCode::from(1))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn fmt_json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(item));
        out.push('"');
    }
    out.push(']');
    out
}

fn run_gpu_check_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut pipeline_cache_dir: Option<PathBuf> = None;
    let mut prefer_fp16 = true;
    let mut low_priority = true;
    let mut priority_mode: Option<siren_vulkan::VkQueuePriorityMode> = None;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(ExitCode::SUCCESS);
            }
            "--pipeline-cache-dir" => {
                pipeline_cache_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--no-fp16" => prefer_fp16 = false,
            "--no-low-priority" => {
                low_priority = false;
                priority_mode = Some(siren_vulkan::VkQueuePriorityMode::None);
            }
            "--gpu-priority" => {
                let mode = parse_gpu_priority(&next_value(args, &mut i, flag)?)?;
                priority_mode = Some(mode);
                low_priority = mode == siren_vulkan::VkQueuePriorityMode::Low;
            }
            other => {
                eprintln!("error: unknown option '{other}' for gpu-check");
                return Ok(ExitCode::from(2));
            }
        }
        i += 1;
    }

    let cfg = siren_vulkan::GpuCheckConfig {
        pipeline_cache_dir,
        prefer_fp16,
        low_priority,
        priority_mode,
    };

    let report = siren_vulkan::run_gpu_check_with_observer(
        &cfg,
        |info| {
            let api_version = format!("{}.{}.{}", info.api_major, info.api_minor, info.api_patch);
            let coop_shapes = fmt_json_str_array(&info.cooperative_matrix_shapes);
            let mem_types = fmt_json_str_array(&info.memory_types);
            println!(
                "{{\"gpu_info\":true,\"device_name\":\"{}\",\"device_type\":{},\"api_version\":\"{}\",\"driver_version\":{},\"vendor_id\":{},\"device_id\":{},\"is_uma\":{},\"queue_family_index\":{},\"requested_priority_mode\":\"{}\",\"active_priority_mode\":\"{}\",\"timestamp_valid_bits\":{},\"timestamp_period_ns\":{:.3},\"max_image_dimension_2d\":{},\"max_texel_buffer_elements\":{},\"max_storage_buffer_range\":{},\"max_push_constants_size\":{},\"max_compute_shared_memory_size\":{},\"max_compute_workgroup_count\":[{},{},{}],\"max_compute_workgroup_invocations\":{},\"max_compute_workgroup_size\":[{},{},{}],\"min_storage_buffer_offset_alignment\":{},\"non_coherent_atom_size\":{},\"subgroup_size\":{},\"subgroup_supported_stages\":{},\"subgroup_supported_operations\":{},\"has_subgroup_size_control\":{},\"min_subgroup_size\":{},\"max_subgroup_size\":{},\"max_compute_workgroup_subgroups\":{},\"required_subgroup_size_stages\":{},\"has_fp16_compute\":{},\"has_16bit_storage\":{},\"has_texel_rgba16f\":{},\"has_texel_rgba32f\":{},\"has_texel_rgba32u\":{},\"has_int8_dot_product\":{},\"has_int8_dot_product_4x8\":{},\"has_8bit_storage\":{},\"has_buffer_device_address\":{},\"has_push_descriptor\":{},\"has_cooperative_matrix\":{},\"cooperative_matrix_shapes\":{},\"memory_types\":{},\"has_low_priority\":{},\"cache_outcome\":\"{}\"}}",
                json_escape(&info.device_name),
                info.device_type,
                json_escape(&api_version),
                info.driver_version,
                info.vendor_id,
                info.device_id,
                info.is_uma,
                info.queue_family_index,
                info.requested_priority_mode.as_str(),
                info.active_priority_mode.as_str(),
                info.timestamp_valid_bits,
                info.timestamp_period_ns,
                info.max_image_dimension_2d,
                info.max_texel_buffer_elements,
                info.max_storage_buffer_range,
                info.max_push_constants_size,
                info.max_compute_shared_memory_size,
                info.max_compute_workgroup_count[0],
                info.max_compute_workgroup_count[1],
                info.max_compute_workgroup_count[2],
                info.max_compute_workgroup_invocations,
                info.max_compute_workgroup_size[0],
                info.max_compute_workgroup_size[1],
                info.max_compute_workgroup_size[2],
                info.min_storage_buffer_offset_alignment,
                info.non_coherent_atom_size,
                info.subgroup_size,
                info.subgroup_supported_stages,
                info.subgroup_supported_operations,
                info.has_subgroup_size_control,
                info.min_subgroup_size,
                info.max_subgroup_size,
                info.max_compute_workgroup_subgroups,
                info.required_subgroup_size_stages,
                info.has_fp16_compute,
                info.has_16bit_storage,
                info.has_texel_rgba16f,
                info.has_texel_rgba32f,
                info.has_texel_rgba32u,
                info.has_int8_dot_product,
                info.has_int8_dot_product_4x8,
                info.has_8bit_storage,
                info.has_buffer_device_address,
                info.has_push_descriptor,
                info.has_cooperative_matrix,
                coop_shapes,
                mem_types,
                info.has_low_priority,
                cache_outcome_str(info.cache_outcome),
            );
        },
        |k| {
            println!(
                "{{\"gpu_kernel\":\"{}\",\"pass\":{},\"max_abs_err\":{},\"pearson_r\":{},\"elapsed_ms\":{:.3},\"detail\":\"{}\"}}",
                json_escape(k.kernel),
                k.pass,
                fmt_json_f64(k.max_abs_err, true),
                fmt_json_f64(k.pearson_r, false),
                k.elapsed_ms,
                json_escape(&k.detail),
            );
        },
    )
    .map_err(|e| e.message)?;

    let ok = report.all_passed
        && report.peak_buffer_bytes <= siren_vulkan::MAX_GPU_BUFFER_BYTES
        && report.live_buffer_bytes == 0;
    println!(
        "{{\"gpu_check_summary\":true,\"all_passed\":{},\"kernels_run\":{},\"peak_buffer_bytes\":{},\"live_buffer_bytes\":{}}}",
        ok,
        report.kernels.len(),
        report.peak_buffer_bytes,
        report.live_buffer_bytes,
    );

    if ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

fn fmt_json_opt_u32(v: Option<u32>) -> String {
    v.map_or_else(|| "null".to_string(), |n| n.to_string())
}

fn fmt_json_opt_f64(v: Option<f64>) -> String {
    v.map_or_else(|| "null".to_string(), |n| fmt_json_f64(n, false))
}

fn run_gpu_bench_cli(args: &[String]) -> Result<ExitCode, String> {
    let mut pipeline_cache_dir: Option<PathBuf> = None;
    let mut low_priority = true;
    let mut priority_mode: Option<siren_vulkan::VkQueuePriorityMode> = None;
    let mut quick = false;

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--help" | "-h" => {
                print_usage();
                return Ok(ExitCode::SUCCESS);
            }
            "--pipeline-cache-dir" => {
                pipeline_cache_dir = Some(PathBuf::from(next_value(args, &mut i, flag)?));
            }
            "--gpu-priority" => {
                let mode = parse_gpu_priority(&next_value(args, &mut i, flag)?)?;
                priority_mode = Some(mode);
                low_priority = mode == siren_vulkan::VkQueuePriorityMode::Low;
            }
            "--quick" => quick = true,
            other => {
                eprintln!("error: unknown option '{other}' for gpu-bench");
                return Ok(ExitCode::from(2));
            }
        }
        i += 1;
    }

    let cfg = siren_vulkan::GpuBenchConfig {
        pipeline_cache_dir,
        prefer_fp16: true,
        low_priority,
        priority_mode,
        quick,
    };

    let report = siren_vulkan::run_gpu_bench(
        &cfg,
        |info| {
            let api_version = format!("{}.{}.{}", info.api_major, info.api_minor, info.api_patch);
            println!(
                "{{\"gpu_bench_info\":true,\"device_name\":\"{}\",\"api_version\":\"{}\",\"driver_version\":{},\"is_uma\":{},\"active_priority_mode\":\"{}\",\"timestamp_valid_bits\":{},\"timestamp_period_ns\":{:.3},\"max_texel_buffer_elements\":{},\"subgroup_size\":{},\"has_subgroup_size_control\":{},\"has_subgroup_size_control_enabled\":{},\"has_compute_full_subgroups_enabled\":{},\"min_subgroup_size\":{},\"max_subgroup_size\":{},\"required_subgroup_size_stages\":{},\"has_fp16_compute\":{},\"has_16bit_storage\":{},\"quick\":{}}}",
                json_escape(&info.device_name),
                json_escape(&api_version),
                info.driver_version,
                info.is_uma,
                info.active_priority_mode.as_str(),
                info.timestamp_valid_bits,
                info.timestamp_period_ns,
                info.max_texel_buffer_elements,
                info.subgroup_size,
                info.has_subgroup_size_control,
                info.has_subgroup_size_control_enabled,
                info.has_compute_full_subgroups_enabled,
                info.min_subgroup_size,
                info.max_subgroup_size,
                info.required_subgroup_size_stages,
                info.has_fp16_compute,
                info.has_16bit_storage,
                quick,
            );
        },
        |r| {
            println!(
                "{{\"gpu_bench_row\":true,\"case\":\"{}\",\"shape\":\"{}\",\"kernel\":\"{}\",\"tile\":\"{}\",\"act\":\"{}\",\"acc\":\"{}\",\"sg_req\":{},\"sg_active\":{},\"sg_note\":\"{}\",\"iters\":{},\"gmac_per_iter\":{:.6},\"hw_gpu_ms\":{},\"wall_ms\":{:.3},\"gmac_per_s\":{:.2},\"eff_gb_per_s\":{:.2},\"max_abs_err\":{},\"pearson_r\":{},\"pass\":{},\"skipped\":{},\"detail\":\"{}\"}}",
                json_escape(r.case),
                json_escape(r.shape),
                json_escape(r.kernel),
                json_escape(r.tile),
                json_escape(r.act),
                json_escape(r.acc),
                fmt_json_opt_u32(r.sg_req),
                fmt_json_opt_u32(r.sg_active),
                json_escape(r.sg_note),
                r.iters,
                r.gmac_per_iter,
                fmt_json_opt_f64(r.hw_gpu_ms),
                r.wall_ms,
                r.gmac_per_s,
                r.eff_gb_per_s,
                fmt_json_f64(r.max_abs_err, true),
                fmt_json_f64(r.pearson_r, false),
                r.pass,
                r.skipped,
                json_escape(&r.detail),
            );
        },
    )
    .map_err(|e| e.message)?;

    let ok = report.all_passed
        && report.peak_buffer_bytes <= siren_vulkan::MAX_GPU_BUFFER_BYTES
        && report.live_buffer_bytes == 0;
    println!(
        "{{\"gpu_bench_summary\":true,\"all_passed\":{},\"rows_run\":{},\"peak_buffer_bytes\":{},\"live_buffer_bytes\":{}}}",
        ok,
        report.rows.len(),
        report.peak_buffer_bytes,
        report.live_buffer_bytes,
    );

    if ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(1))
    }
}

struct CliOverrideGuard {
    reset_short_opening: bool,
    reset_first_group: bool,
    reset_later_group: bool,
    reset_gpu_fp16: bool,
    reset_gpu_act_fp16: bool,
    reset_gpu_winograd: bool,
    reset_gpu_merge_frontend: bool,
    reset_gpu_merge_decoder: bool,
    reset_gpu_har: bool,
    reset_gpu_istft: bool,
    reset_gpu_priority: bool,
    reset_npu_depth2: bool,
    reset_npu_fast_kernels: bool,
    reset_npu_c3: bool,
    reset_test_npu_inject_nonfinite: bool,
    reset_cpu_fast_conv: bool,
    reset_cpu_fast_conv_fp16: bool,
    reset_cpu_fused_ops: bool,
    reset_no_dsp_dcache: bool,
}

impl Drop for CliOverrideGuard {
    fn drop(&mut self) {
        if self.reset_short_opening {
            siren_families::set_cli_short_opening_override(None);
        }
        if self.reset_first_group {
            siren_families::set_cli_first_group_override(None);
        }
        if self.reset_later_group {
            siren_families::set_cli_later_group_override(None);
        }
        if self.reset_gpu_fp16 {
            siren_families::set_cli_gpu_prefer_fp16_override(None);
        }
        if self.reset_gpu_act_fp16 {
            siren_families::set_cli_gpu_act_fp16_override(None);
        }
        if self.reset_gpu_winograd {
            siren_families::set_cli_gpu_winograd_override(None);
        }
        if self.reset_gpu_merge_frontend {
            siren_families::set_cli_gpu_merge_frontend_override(None);
        }
        if self.reset_gpu_merge_decoder {
            siren_families::set_cli_gpu_merge_decoder_override(None);
        }
        if self.reset_gpu_har {
            siren_families::set_cli_gpu_har_override(None);
        }
        if self.reset_gpu_istft {
            siren_families::set_cli_gpu_istft_override(None);
        }
        if self.reset_gpu_priority {
            siren_families::set_cli_gpu_priority_override(None);
        }
        if self.reset_npu_depth2 {
            siren_families::set_cli_npu_depth2_override(None);
        }
        if self.reset_npu_fast_kernels {
            siren_families::set_cli_npu_fast_kernels_override(None);
        }
        if self.reset_npu_c3 {
            siren_families::set_cli_npu_c3_override(None);
        }
        if self.reset_test_npu_inject_nonfinite {
            siren_families::set_cli_test_npu_inject_nonfinite_override(
                siren_families::CliNpuInjectNonFinite::None,
            );
        }
        if self.reset_cpu_fast_conv {
            siren_families::set_cli_cpu_fast_conv_override(None);
        }
        if self.reset_cpu_fast_conv_fp16 {
            siren_families::set_cli_cpu_fast_conv_fp16_override(None);
        }
        if self.reset_cpu_fused_ops {
            siren_families::set_cli_cpu_fused_ops_override(None);
        }
        if self.reset_no_dsp_dcache {
            siren_hexagon::set_global_test_disable_auto_dcache(false);
        }
    }
}

fn run() -> Result<ExitCode, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    if raw.first().map(String::as_str) == Some("npu-bench") {
        run_npu_bench_cli(&raw[1..])?;
        return Ok(ExitCode::SUCCESS);
    }
    if raw.first().map(String::as_str) == Some("npu-diag") {
        return run_npu_diag_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("gpu-check") {
        return run_gpu_check_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("gpu-bench") {
        return run_gpu_bench_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("clock-sleep-ms") {
        return run_clock_sleep_ms_cli();
    }
    if raw.first().map(String::as_str) == Some("sysfs-sample") {
        return run_sysfs_sample_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("cpu-check") {
        return run_cpu_check_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("conv-bench") {
        return run_conv_bench_cli(&raw[1..]);
    }
    if raw.first().map(String::as_str) == Some("teacher-check") {
        return run_teacher_check_cli(&raw[1..]);
    }
    let Some(args) = parse_args(&raw)? else {
        return Ok(ExitCode::SUCCESS);
    };

    let mut override_guard = CliOverrideGuard {
        reset_short_opening: false,
        reset_first_group: false,
        reset_later_group: false,
        reset_gpu_fp16: false,
        reset_gpu_act_fp16: false,
        reset_gpu_winograd: false,
        reset_gpu_merge_frontend: false,
        reset_gpu_merge_decoder: false,
        reset_gpu_har: false,
        reset_gpu_istft: false,
        reset_gpu_priority: false,
        reset_npu_depth2: false,
        reset_npu_fast_kernels: false,
        reset_npu_c3: false,
        reset_test_npu_inject_nonfinite: false,
        reset_cpu_fast_conv: false,
        reset_cpu_fast_conv_fp16: false,
        reset_cpu_fused_ops: false,
        reset_no_dsp_dcache: false,
    };
    if let Some(enabled) = args.short_opening {
        siren_families::set_cli_short_opening_override(Some(enabled));
        override_guard.reset_short_opening = true;
    }
    if let Some(size) = args.first_group {
        siren_families::set_cli_first_group_override(Some(size));
        override_guard.reset_first_group = true;
    }
    if let Some(size) = args.later_group {
        siren_families::set_cli_later_group_override(Some(size));
        override_guard.reset_later_group = true;
    }
    if args.gpu_no_fp16 {
        siren_families::set_cli_gpu_prefer_fp16_override(Some(false));
        override_guard.reset_gpu_fp16 = true;
    }
    if let Some(enabled) = args.gpu_act_fp16 {
        siren_families::set_cli_gpu_act_fp16_override(Some(enabled));
        override_guard.reset_gpu_act_fp16 = true;
    }
    if let Some(enabled) = args.gpu_winograd {
        siren_families::set_cli_gpu_winograd_override(Some(enabled));
        override_guard.reset_gpu_winograd = true;
    }
    if let Some(enabled) = args.gpu_merge_frontend {
        siren_families::set_cli_gpu_merge_frontend_override(Some(enabled));
        override_guard.reset_gpu_merge_frontend = true;
    }
    if let Some(enabled) = args.gpu_merge_decoder {
        siren_families::set_cli_gpu_merge_decoder_override(Some(enabled));
        override_guard.reset_gpu_merge_decoder = true;
    }
    if let Some(enabled) = args.gpu_har {
        siren_families::set_cli_gpu_har_override(Some(enabled));
        override_guard.reset_gpu_har = true;
    }
    if let Some(enabled) = args.gpu_istft {
        siren_families::set_cli_gpu_istft_override(Some(enabled));
        override_guard.reset_gpu_istft = true;
    }
    if let Some(mode) = args.gpu_priority {
        let cli_mode = match mode {
            siren_vulkan::VkQueuePriorityMode::Low => siren_families::CliGpuPriorityMode::Low,
            siren_vulkan::VkQueuePriorityMode::Default => {
                siren_families::CliGpuPriorityMode::Default
            }
            siren_vulkan::VkQueuePriorityMode::None => siren_families::CliGpuPriorityMode::None,
        };
        siren_families::set_cli_gpu_priority_override(Some(cli_mode));
        override_guard.reset_gpu_priority = true;
    }
    if let Some(enabled) = args.npu_depth2 {
        siren_families::set_cli_npu_depth2_override(Some(enabled));
        override_guard.reset_npu_depth2 = true;
    }
    if let Some(enabled) = args.npu_fast_kernels {
        siren_families::set_cli_npu_fast_kernels_override(Some(enabled));
        override_guard.reset_npu_fast_kernels = true;
    }
    if let Some(enabled) = args.npu_c3 {
        siren_families::set_cli_npu_c3_override(Some(enabled));
        override_guard.reset_npu_c3 = true;
    }
    if let Some(mode) = args.test_npu_inject_nonfinite {
        siren_families::set_cli_test_npu_inject_nonfinite_override(mode);
        override_guard.reset_test_npu_inject_nonfinite = true;
    }
    if let Some(enabled) = args.cpu_fast_conv {
        siren_families::set_cli_cpu_fast_conv_override(Some(enabled));
        override_guard.reset_cpu_fast_conv = true;
    }
    if let Some(enabled) = args.cpu_fast_conv_fp16 {
        siren_families::set_cli_cpu_fast_conv_fp16_override(Some(enabled));
        override_guard.reset_cpu_fast_conv_fp16 = true;
    }
    if let Some(enabled) = args.cpu_fused_ops {
        siren_families::set_cli_cpu_fused_ops_override(Some(enabled));
        override_guard.reset_cpu_fused_ops = true;
    }
    if args.test_no_dsp_dcache {
        siren_hexagon::set_global_test_disable_auto_dcache(true);
        override_guard.reset_no_dsp_dcache = true;
    }

    if let Some(lines) = load_phoneme_lines(&args.input)? {
        if args.all_voices_dir.is_some() {
            return Err(
                "--all-voices-dir is not supported with --phonemes / --phonemes-file".to_string(),
            );
        }
        run_phonemes_mode(&args, &lines)?;
        return Ok(ExitCode::SUCCESS);
    }

    let input_text = load_input_text(&args.input)?;

    if args.stage_timings && args.route == Route::Gpu {
        stage_timing::set_observer(Some(print_stage_timing));
    }

    let cfg = EngineConfig {
        model_dir: args.model_dir.clone(),
        route: args.route,
        skip_routes: args.skip_routes,
        threads: args.threads,
        npu_wait_ms: args.npu_wait_ms,
        dsp_lib_dir: args.dsp_lib_dir.clone(),
        pipeline_cache_dir: args.pipeline_cache_dir.clone(),
        ..Default::default()
    };
    let t_load = Instant::now();
    let loaded = Engine::load(cfg).map_err(|e| {
        if args.stage_timings {
            stage_timing::set_observer(None);
        }
        format!("load failed: {}: {}", e.status.as_str(), e.message)
    })?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    if args.stage_timings && args.warmup > 0 {
        stage_timing::set_observer(None);
    }
    let (speed_test_rtf, speed_test_ms) = match loaded.engine.load_speed_test() {
        Some((rtf, ms)) => (Some(rtf), Some(ms)),
        None => (None, None),
    };
    let load_details = LoadDetails {
        load_ms,
        speed_test_rtf,
        speed_test_ms,
        detail: loaded.detail,
    };
    let engine = Arc::new(loaded.engine);
    let info = engine.model_info().clone();

    if let Some(ref expected_family) = args.family
        && &info.family != expected_family
    {
        engine.shutdown();
        return Err(format!(
            "requested family '{expected_family}' does not match model family '{}'",
            info.family
        ));
    }

    let keep_sents = args.out_sentences_dir.is_some();
    let mut job: i64 = 1;

    let result = if let Some(ref all_dir) = args.all_voices_dir {
        let selected_voices: Vec<String> = if let Some(ref requested) = args.voices {
            for vid in requested {
                if info.find_voice(vid).is_none() {
                    engine.shutdown();
                    return Err(format!(
                        "unknown voice '{vid}' for model '{}' (available: {})",
                        info.id,
                        info.voices.len()
                    ));
                }
            }
            requested.clone()
        } else {
            let all: Vec<String> = info.voices.iter().map(|v| v.id.clone()).collect();
            if all.is_empty() {
                engine.shutdown();
                return Err(format!("model '{}' exposes no voices", info.id));
            }
            all
        };

        if let Err(e) = fs::create_dir_all(all_dir) {
            engine.shutdown();
            return Err(format!("failed to create {}: {e}", all_dir.display()));
        }

        (|| -> Result<Option<RunResult>, String> {
            let first_voice = selected_voices[0].as_str();
            for _ in 0..args.warmup {
                let _ = execute_run(
                    &engine,
                    &input_text,
                    Some(first_voice),
                    args.speed,
                    job,
                    args.pronunciation_rules,
                    false,
                    false,
                    false,
                )?;
                job += 1;
            }

            if args.stage_timings || args.sentence_gaps {
                PRINT_STAGE_TIMINGS.store(args.stage_timings, Ordering::Release);
                stage_timing::set_observer(Some(observe_stage_timing));
            }
            if args.op_timings {
                stage_timing::set_op_observer(Some(print_op_timing));
            } else if args.op_summary {
                reset_op_summary();
                stage_timing::set_op_observer(Some(record_op_summary));
            }
            if args.timeline {
                stage_timing::set_timeline_observer(Some(print_timeline_span));
                emit_timeline_sync(-1);
            }

            let mut last_run: Option<RunResult> = None;
            let mut timed_idx: i64 = 0;
            for voice_id in &selected_voices {
                let mut voice_last: Option<RunResult> = None;
                for _ in 0..args.repeats.max(1) {
                    drop(voice_last.take());
                    if args.timeline {
                        emit_timeline_sync(timed_idx);
                    }
                    let (res, yield_out) = execute_run(
                        &engine,
                        &input_text,
                        Some(voice_id.as_str()),
                        args.speed,
                        job,
                        args.pronunciation_rules,
                        keep_sents,
                        args.sentence_gaps,
                        args.test_yield,
                    )?;
                    job += 1;
                    timed_idx += 1;
                    print_run_json(&args, &info.family, voice_id, &res, &load_details);
                    if let Some(yo) = yield_out {
                        let pass = yo.triggered
                            && yo.yield_status == SirenStatus::Ok
                            && yo.resume_status == SirenStatus::Ok
                            && yo.yield_ms < 1000.0;
                        println!(
                            "{{\"test_yield\":true,\"triggered\":{},\"yield_ms\":{:.3},\"yield_status\":\"{}\",\"resume_status\":\"{}\",\"pass\":{}}}",
                            yo.triggered,
                            yo.yield_ms,
                            json_escape(yo.yield_status.as_str()),
                            json_escape(yo.resume_status.as_str()),
                            pass,
                        );
                        if !pass {
                            return Err(format!(
                                "yield check failed: triggered={} yield_ms={:.3} yield_status={} resume_status={}",
                                yo.triggered,
                                yo.yield_ms,
                                yo.yield_status.as_str(),
                                yo.resume_status.as_str(),
                            ));
                        }
                    }
                    voice_last = Some(res);
                }
                if let Some(res) = voice_last {
                    let wav_path = all_dir.join(format!("{voice_id}.wav"));
                    write_pcm16_wav_file(&wav_path, &res.pcm_all, res.sample_rate)
                        .map_err(|e| e.message)?;
                    last_run = Some(res);
                }
            }
            Ok(last_run)
        })()
    } else {
        let voice_name = args
            .voice
            .clone()
            .unwrap_or_else(|| info.default_voice.clone());
        (|| -> Result<Option<RunResult>, String> {
            for _ in 0..args.warmup {
                let _ = execute_run(
                    &engine,
                    &input_text,
                    args.voice.as_deref(),
                    args.speed,
                    job,
                    args.pronunciation_rules,
                    false,
                    false,
                    false,
                )?;
                job += 1;
            }

            if args.stage_timings || args.sentence_gaps {
                PRINT_STAGE_TIMINGS.store(args.stage_timings, Ordering::Release);
                stage_timing::set_observer(Some(observe_stage_timing));
            }
            if args.op_timings {
                stage_timing::set_op_observer(Some(print_op_timing));
            } else if args.op_summary {
                reset_op_summary();
                stage_timing::set_op_observer(Some(record_op_summary));
            }
            if args.timeline {
                stage_timing::set_timeline_observer(Some(print_timeline_span));
                emit_timeline_sync(-1);
            }

            let bench_start = Instant::now();
            let mut last_run: Option<RunResult> = None;
            let mut timed_done = 0usize;
            while timed_done < args.repeats
                || args
                    .loop_secs
                    .is_some_and(|secs| bench_start.elapsed().as_secs_f64() < secs)
            {
                drop(last_run.take());
                if args.timeline {
                    emit_timeline_sync(timed_done as i64);
                }
                let (res, yield_out) = execute_run(
                    &engine,
                    &input_text,
                    args.voice.as_deref(),
                    args.speed,
                    job,
                    args.pronunciation_rules,
                    keep_sents,
                    args.sentence_gaps,
                    args.test_yield,
                )?;
                job += 1;
                print_run_json(&args, &info.family, &voice_name, &res, &load_details);
                if let Some(yo) = yield_out {
                    let pass = yo.triggered
                        && yo.yield_status == SirenStatus::Ok
                        && yo.resume_status == SirenStatus::Ok
                        && yo.yield_ms < 1000.0;
                    println!(
                        "{{\"test_yield\":true,\"triggered\":{},\"yield_ms\":{:.3},\"yield_status\":\"{}\",\"resume_status\":\"{}\",\"pass\":{}}}",
                        yo.triggered,
                        yo.yield_ms,
                        json_escape(yo.yield_status.as_str()),
                        json_escape(yo.resume_status.as_str()),
                        pass,
                    );
                    if !pass {
                        return Err(format!(
                            "yield check failed: triggered={} yield_ms={:.3} yield_status={} resume_status={}",
                            yo.triggered,
                            yo.yield_ms,
                            yo.yield_status.as_str(),
                            yo.resume_status.as_str(),
                        ));
                    }
                }
                last_run = Some(res);
                timed_done += 1;
            }

            Ok(last_run)
        })()
    };

    if args.stage_timings || args.sentence_gaps {
        stage_timing::set_observer(None);
        PRINT_STAGE_TIMINGS.store(false, Ordering::Release);
    }
    if args.op_timings || args.op_summary {
        stage_timing::set_op_observer(None);
    }
    if args.timeline {
        stage_timing::set_timeline_observer(None);
    }
    if args.op_summary {
        flush_op_summary(None);
    }
    engine.shutdown();
    drop(override_guard);

    let last_run = result?;
    if let Some(ref res) = last_run {
        write_outputs(&args, res)?;
    }

    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_skip_routes_handles_single_csv_and_rejects_invalid() {
        assert_eq!(
            parse_skip_routes("npu").unwrap(),
            route_skip_bit(Route::Npu)
        );
        assert_eq!(
            parse_skip_routes("npu,gpu").unwrap(),
            route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu)
        );
        assert_eq!(
            parse_skip_routes(" cpu , npu ").unwrap(),
            route_skip_bit(Route::Cpu) | route_skip_bit(Route::Npu)
        );
        assert!(parse_skip_routes("auto").is_err());
        assert!(parse_skip_routes("").is_err());
        assert!(parse_skip_routes("dsp").is_err());
    }

    #[test]
    fn format_load_details_json_emits_speed_test_or_null() {
        let with_st = LoadDetails {
            load_ms: 412.5,
            speed_test_ms: Some(183.25),
            speed_test_rtf: Some(0.123456),
            detail: "npu: skipped".to_string(),
        };
        assert_eq!(
            format_load_details_json(&with_st),
            "{\"load_ms\":412.500,\"speed_test_ms\":183.250,\"speed_test_rtf\":0.123456,\"detail\":\"npu: skipped\"}"
        );

        let without_st = LoadDetails {
            load_ms: 210.0,
            speed_test_ms: None,
            speed_test_rtf: None,
            detail: String::new(),
        };
        assert_eq!(
            format_load_details_json(&without_st),
            "{\"load_ms\":210.000,\"speed_test_ms\":null,\"speed_test_rtf\":null,\"detail\":\"\"}"
        );
    }

    #[test]
    fn compute_playback_gaps_tracks_cumulative_buffer_and_underruns() {
        let g = compute_playback_gaps(&[50.0, 200.0, 380.0, 450.0], &[200.0, 80.0, 100.0, 100.0]);
        assert_eq!(g.playback_gap_count, 1);
        assert!((g.playback_max_gap_ms - 50.0).abs() < 1e-6);
        assert!((g.playback_gap_total_ms - 50.0).abs() < 1e-6);
        let g2 = compute_playback_gaps(&[100.0, 150.0, 500.0], &[500.0, 80.0, 80.0]);
        assert_eq!(g2.playback_gap_count, 0);
        assert!((g2.playback_max_gap_ms - 0.0).abs() < 1e-6);
    }

    #[test]
    fn parse_group_overrides_rejects_zero() {
        let ok = parse_args(&[
            "bench".into(),
            "--model-dir".into(),
            "m".into(),
            "--text".into(),
            "hi".into(),
            "--first-group".into(),
            "2".into(),
            "--later-group".into(),
            "8".into(),
        ])
        .unwrap()
        .unwrap();
        assert_eq!(ok.first_group, Some(2));
        assert_eq!(ok.later_group, Some(8));

        let err = parse_args(&[
            "bench".into(),
            "--model-dir".into(),
            "m".into(),
            "--text".into(),
            "hi".into(),
            "--first-group".into(),
            "0".into(),
        ]);
        assert!(err.is_err());
    }
}
