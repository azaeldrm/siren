//! Test and benchmark-only CLI runner for the Soprano family pipeline.
//!
//! Privacy: never prints spoken text or token IDs to stdout or stderr.

#[cfg(feature = "soprano")]
mod app {
    use std::env;
    use std::fs;
    use std::path::PathBuf;
    use std::process::ExitCode;
    use std::time::Instant;

    use siren_core::wav::write_pcm16_wav_file;
    use siren_cpu::CpuPool;
    use siren_families::soprano::{
        SOPRANO_SAMPLE_RATE, SopranoAssets, SopranoPipelineTimings, SopranoSamplingConfig,
        SopranoSynthesisConfig, VocosDecodeOptions, VocosWeightMode, synthesize_to_pcm16,
    };

    struct CliArgs {
        backbone: PathBuf,
        decoder: PathBuf,
        text: Option<String>,
        text_file: Option<PathBuf>,
        lines: bool,
        out: Option<PathBuf>,
        threads: usize,
        temp: f32,
        top_p: f32,
        rep_penalty: f32,
        penalty_include_prompt: bool,
        seed: u64,
        first_window: usize,
        window: usize,
        vocos_mode: VocosWeightMode,
        zero_dc_nyquist: bool,
        no_normalize: bool,
        no_split: bool,
        warmup: usize,
        repeat: usize,
    }

    fn next_val(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
        args.next()
            .ok_or_else(|| format!("missing value for {flag}"))
    }

    fn parse_args() -> Result<CliArgs, String> {
        let mut iter = env::args().skip(1);
        let mut backbone: Option<PathBuf> = None;
        let mut decoder: Option<PathBuf> = None;
        let mut text: Option<String> = None;
        let mut text_file: Option<PathBuf> = None;
        let mut lines = false;
        let mut out: Option<PathBuf> = None;
        let mut threads = 2usize;
        let mut temp = 0.0f32;
        let mut top_p = 0.95f32;
        let mut rep_penalty = 1.0f32;
        let mut penalty_include_prompt = false;
        let mut seed = 42u64;
        let mut first_window = 4usize;
        let mut window = 16usize;
        let mut vocos_mode = VocosWeightMode::F16;
        let mut zero_dc_nyquist = true;
        let mut no_normalize = false;
        let mut no_split = false;
        let mut warmup = 0usize;
        let mut repeat = 1usize;

        while let Some(flag) = iter.next() {
            match flag.as_str() {
                "--backbone" => backbone = Some(PathBuf::from(next_val(&mut iter, &flag)?)),
                "--decoder" => decoder = Some(PathBuf::from(next_val(&mut iter, &flag)?)),
                "--text" => text = Some(next_val(&mut iter, &flag)?),
                "--text-file" => text_file = Some(PathBuf::from(next_val(&mut iter, &flag)?)),
                "--lines" => lines = true,
                "--out" => out = Some(PathBuf::from(next_val(&mut iter, &flag)?)),
                "--threads" => {
                    threads = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --threads".to_string())?;
                }
                "--temp" => {
                    temp = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --temp".to_string())?;
                }
                "--top-p" => {
                    top_p = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --top-p".to_string())?;
                }
                "--rep-penalty" => {
                    rep_penalty = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --rep-penalty".to_string())?;
                }
                "--penalty-include-prompt" => penalty_include_prompt = true,
                "--seed" => {
                    seed = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --seed".to_string())?;
                }
                "--first-window" => {
                    first_window = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --first-window".to_string())?;
                }
                "--window" => {
                    window = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --window".to_string())?;
                }
                "--vocos-mode" => match next_val(&mut iter, &flag)?.as_str() {
                    "f16" => vocos_mode = VocosWeightMode::F16,
                    "f32" => vocos_mode = VocosWeightMode::F32,
                    _ => return Err("invalid --vocos-mode (expected f16 or f32)".to_string()),
                },
                "--zero-dc-nyquist" => zero_dc_nyquist = true,
                "--keep-dc-nyquist" => zero_dc_nyquist = false,
                "--no-normalize" => no_normalize = true,
                "--no-split" => no_split = true,
                "--warmup" => {
                    warmup = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --warmup".to_string())?;
                }
                "--repeat" => {
                    repeat = next_val(&mut iter, &flag)?
                        .parse()
                        .map_err(|_| "invalid --repeat".to_string())?;
                }
                "--help" | "-h" => {
                    return Err(
                    "usage: soprano_run --backbone <gguf> --decoder <gguf> (--text <s> | --text-file <p>) [--lines] [--out <wav>] [--threads n] [--temp f] [--top-p f] [--rep-penalty f] [--penalty-include-prompt] [--seed u64] [--first-window n] [--window n] [--vocos-mode f16|f32] [--zero-dc-nyquist] [--no-normalize] [--no-split] [--warmup n] [--repeat n]"
                        .to_string(),
                );
                }
                other => return Err(format!("unknown flag: {other}")),
            }
        }

        let backbone = backbone.ok_or_else(|| "missing --backbone".to_string())?;
        let decoder = decoder.ok_or_else(|| "missing --decoder".to_string())?;
        if text.is_none() && text_file.is_none() {
            return Err("missing --text or --text-file".to_string());
        }
        if text.is_some() && text_file.is_some() {
            return Err("specify only one of --text or --text-file".to_string());
        }
        if threads == 0 {
            return Err("--threads must be >= 1".to_string());
        }
        if repeat == 0 {
            return Err("--repeat must be >= 1".to_string());
        }
        if first_window == 0 || window == 0 {
            return Err("--first-window and --window must be >= 1".to_string());
        }
        SopranoSamplingConfig {
            temperature: temp,
            top_p,
            repetition_penalty: rep_penalty,
            penalty_last_n: 64,
            penalty_include_prompt,
            seed,
        }
        .validate()
        .map_err(|e| format!("invalid sampling parameters: {e}"))?;

        Ok(CliArgs {
            backbone,
            decoder,
            text,
            text_file,
            lines,
            out,
            threads,
            temp,
            top_p,
            rep_penalty,
            penalty_include_prompt,
            seed,
            first_window,
            window,
            vocos_mode,
            zero_dc_nyquist,
            no_normalize,
            no_split,
            warmup,
            repeat,
        })
    }

    fn read_proc_mem_kb() -> (u64, u64) {
        let Ok(status) = fs::read_to_string("/proc/self/status") else {
            return (0, 0);
        };
        let mut rss = 0u64;
        let mut hwm = 0u64;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(tok) = rest.split_whitespace().next()
            {
                rss = tok.parse().unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(tok) = rest.split_whitespace().next()
            {
                hwm = tok.parse().unwrap_or(0);
            }
        }
        (rss, hwm)
    }

    fn run_once(
        assets: &SopranoAssets,
        pool: &CpuPool,
        items: &[String],
        cfg: &SopranoSynthesisConfig,
    ) -> Result<(Vec<i16>, SopranoPipelineTimings), String> {
        let mut all_pcm = Vec::new();
        let mut agg = SopranoPipelineTimings {
            sample_rate: SOPRANO_SAMPLE_RATE,
            ..SopranoPipelineTimings::default()
        };
        let mut first_set = false;
        for item in items {
            let (pcm, t) = synthesize_to_pcm16(assets, pool, item, cfg).map_err(|e| e.message)?;
            if !first_set {
                agg.first_audio_ms = t.first_audio_ms;
                first_set = true;
            }
            agg.total_ms += t.total_ms;
            agg.cpu_ms += t.cpu_ms;
            agg.lm_prefill_ms += t.lm_prefill_ms;
            agg.lm_decode_ms += t.lm_decode_ms;
            agg.lm_steps += t.lm_steps;
            agg.vocos.upsample_ms += t.vocos.upsample_ms;
            agg.vocos.input_ms += t.vocos.input_ms;
            agg.vocos.dwconv_ms += t.vocos.dwconv_ms;
            agg.vocos.norm_ms += t.vocos.norm_ms;
            agg.vocos.pw_gelu_ms += t.vocos.pw_gelu_ms;
            agg.vocos.head_ms += t.vocos.head_ms;
            agg.vocos.istft_ms += t.vocos.istft_ms;
            agg.vocos.total_ms += t.vocos.total_ms;
            agg.vocos.windows_run += t.vocos.windows_run;
            agg.vocos.input_steps_decoded += t.vocos.input_steps_decoded;
            agg.vocos.up_frames_computed += t.vocos.up_frames_computed;
            agg.chunks_run += t.chunks_run;
            agg.split_retries += t.split_retries;
            agg.unknown_symbols += t.unknown_symbols;
            agg.total_samples += t.total_samples;
            all_pcm.extend_from_slice(&pcm);
        }
        Ok((all_pcm, agg))
    }

    fn run() -> Result<(), String> {
        let args = parse_args()?;
        let raw_input = if let Some(t) = args.text {
            t
        } else if let Some(path) = args.text_file {
            fs::read_to_string(&path).map_err(|e| format!("failed reading text file: {e}"))?
        } else {
            unreachable!()
        };

        let items: Vec<String> = if args.lines {
            raw_input
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(ToOwned::to_owned)
                .collect()
        } else {
            vec![raw_input]
        };
        if items.is_empty() {
            return Err("no input items".to_string());
        }

        let t_load = Instant::now();
        let assets =
            SopranoAssets::load_files_with_mode(&args.backbone, &args.decoder, args.vocos_mode)
                .map_err(|e| e.message)?;
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
        let (rss_after_load_kb, hwm_after_load_kb) = read_proc_mem_kb();
        let pool = CpuPool::new(args.threads);
        let cfg = SopranoSynthesisConfig {
            sampling: SopranoSamplingConfig {
                temperature: args.temp,
                top_p: args.top_p,
                repetition_penalty: args.rep_penalty,
                penalty_last_n: 64,
                penalty_include_prompt: args.penalty_include_prompt,
                seed: args.seed,
            },
            vocos: VocosDecodeOptions {
                zero_dc_nyquist: args.zero_dc_nyquist,
            },
            first_window_steps: args.first_window,
            window_steps: args.window,
            normalize_text: !args.no_normalize,
            split_sentences: !args.no_split,
        };

        for _ in 0..args.warmup {
            let _ = run_once(&assets, &pool, &items, &cfg)?;
        }

        let mut last_pcm = Vec::new();
        let mut last_timings = SopranoPipelineTimings::default();
        for _ in 0..args.repeat {
            let (pcm, t) = run_once(&assets, &pool, &items, &cfg)?;
            last_pcm = pcm;
            last_timings = t;
        }

        if let Some(ref wav_path) = args.out {
            write_pcm16_wav_file(wav_path, &last_pcm, SOPRANO_SAMPLE_RATE)
                .map_err(|e| e.message)?;
        }

        let (rss_after_synth_kb, hwm_after_synth_kb) = read_proc_mem_kb();
        let mode_str = match args.vocos_mode {
            VocosWeightMode::F16 => "f16",
            VocosWeightMode::F32 => "f32",
        };
        let audio_s = last_timings.total_samples as f64 / f64::from(SOPRANO_SAMPLE_RATE);
        println!(
            "{{\"sample_rate\":{},\"samples\":{},\"audio_s\":{:.4},\"load_ms\":{:.3},\"rss_after_load_kb\":{},\"hwm_after_load_kb\":{},\"rss_after_synth_kb\":{},\"hwm_after_synth_kb\":{},\"first_audio_ms\":{:.3},\"total_ms\":{:.3},\"cpu_ms\":{:.3},\"lm_prefill_ms\":{:.3},\"lm_decode_ms\":{:.3},\"lm_steps\":{},\"vocos_ms\":{:.3},\"vocos_upsample_ms\":{:.3},\"vocos_input_ms\":{:.3},\"vocos_dwconv_ms\":{:.3},\"vocos_norm_ms\":{:.3},\"vocos_pw_gelu_ms\":{:.3},\"vocos_head_ms\":{:.3},\"vocos_istft_ms\":{:.3},\"vocos_windows\":{},\"vocos_mode\":\"{}\",\"chunks\":{},\"unknown_symbols\":{}}}",
            SOPRANO_SAMPLE_RATE,
            last_timings.total_samples,
            audio_s,
            load_ms,
            rss_after_load_kb,
            hwm_after_load_kb,
            rss_after_synth_kb,
            hwm_after_synth_kb,
            last_timings.first_audio_ms,
            last_timings.total_ms,
            last_timings.cpu_ms,
            last_timings.lm_prefill_ms,
            last_timings.lm_decode_ms,
            last_timings.lm_steps,
            last_timings.vocos.total_ms,
            last_timings.vocos.upsample_ms,
            last_timings.vocos.input_ms,
            last_timings.vocos.dwconv_ms,
            last_timings.vocos.norm_ms,
            last_timings.vocos.pw_gelu_ms,
            last_timings.vocos.head_ms,
            last_timings.vocos.istft_ms,
            last_timings.vocos.windows_run,
            mode_str,
            last_timings.chunks_run,
            last_timings.unknown_symbols,
        );
        Ok(())
    }

    pub fn main() -> ExitCode {
        match run() {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("soprano_run error: {msg}");
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(feature = "soprano")]
fn main() -> std::process::ExitCode {
    app::main()
}

#[cfg(not(feature = "soprano"))]
fn main() -> std::process::ExitCode {
    eprintln!("soprano_run error: built without 'soprano' feature");
    std::process::ExitCode::FAILURE
}
