//! Compiled-in model families and the single family registration list.
//!
//! Each family is gated behind its own Cargo feature so consumers can omit
//! families they do not ship.

#![forbid(unsafe_code)]

#[cfg(feature = "kokoro")]
pub mod kokoro;
#[cfg(feature = "phonon")]
pub mod phonon;
#[cfg(feature = "soprano")]
pub mod soprano;
#[cfg(any(feature = "phonon", feature = "soprano"))]
pub(crate) mod teacher_trace;

/// Names of model families compiled into this build.
pub fn compiled_families() -> &'static [&'static str] {
    &[
        #[cfg(feature = "kokoro")]
        "kokoro",
        #[cfg(feature = "phonon")]
        "phonon",
        #[cfg(feature = "soprano")]
        "soprano",
    ]
}

/// Result of running raw phoneme sequences directly through a family that supports them.
pub struct CliPhonemeRun {
    pub family: String,
    pub route: siren_core::family::Route,
    pub voice: String,
    pub sample_rate: i32,
    pub pcm_all: Vec<i16>,
    pub pcm_sents: Vec<Vec<i16>>,
    pub unknown_symbols: i32,
    pub first_audio_ms: f64,
    pub total_ms: f64,
    pub cpu_ms: f64,
}

#[cfg(feature = "kokoro")]
enum CliKokoroBackend {
    Cpu(Box<kokoro::KokoroModel>),
    Gpu(Box<kokoro::GpuStageRunner>),
}

/// Family-agnostic CLI helper for `--phonemes` / `--phonemes-file` comparison mode.
pub struct CliPhonemeRunner {
    family: String,
    route: siren_core::family::Route,
    default_voice: String,
    #[cfg_attr(not(feature = "kokoro"), allow(dead_code))]
    threads: usize,
    #[cfg(feature = "kokoro")]
    kokoro: Option<CliKokoroBackend>,
}

impl CliPhonemeRunner {
    /// Loads a model package that supports raw phoneme input on the CPU route.
    pub fn load(
        model_dir: &std::path::Path,
        family_override: Option<&str>,
        threads: i32,
    ) -> siren_core::SirenResult<Self> {
        Self::load_with_route(
            model_dir,
            family_override,
            threads,
            siren_core::family::Route::Cpu,
            None,
        )
    }

    /// Loads a model package that supports raw phoneme input on `route` (`cpu` or `gpu`).
    #[cfg_attr(not(feature = "kokoro"), allow(unused_variables))]
    pub fn load_with_route(
        model_dir: &std::path::Path,
        family_override: Option<&str>,
        threads: i32,
        route: siren_core::family::Route,
        pipeline_cache_dir: Option<std::path::PathBuf>,
    ) -> siren_core::SirenResult<Self> {
        let package = siren_core::package::load_package(model_dir)?;
        if let Some(expected) = family_override
            && package.family != expected
        {
            return Err(siren_core::SirenError::model_invalid(format!(
                "requested family '{expected}' does not match model family '{}'",
                package.family
            )));
        }
        #[cfg_attr(not(feature = "kokoro"), allow(unused_variables))]
        let threads = threads.clamp(1, 8) as usize;
        match package.family.as_str() {
            #[cfg(feature = "kokoro")]
            "kokoro" => {
                let backend = match route {
                    siren_core::family::Route::Cpu => {
                        let model_file = package.find_file("model").ok_or_else(|| {
                            siren_core::SirenError::model_invalid(
                                "kokoro: package is missing required file 'model'",
                            )
                        })?;
                        let classified = kokoro::family::classify_package_voices(&package)?;
                        let external_voices =
                            kokoro::family::load_external_voices(&classified.external_voice_files)?;
                        let mut model = kokoro::KokoroModel::load(&model_file.resolved_path)?;
                        for (id, table) in external_voices {
                            model.insert_voice(id, table)?;
                        }
                        CliKokoroBackend::Cpu(Box::new(model))
                    }
                    siren_core::family::Route::Gpu => {
                        let runner = kokoro::family::load_gpu_runner_from_package(
                            &package,
                            threads,
                            false,
                            pipeline_cache_dir,
                            std::time::Duration::from_secs(30),
                            None,
                        )?;
                        CliKokoroBackend::Gpu(Box::new(runner))
                    }
                    other => {
                        return Err(siren_core::SirenError::invalid_use(format!(
                            "phonemes mode does not support route '{other}' (use cpu or gpu)"
                        )));
                    }
                };
                Ok(Self {
                    family: package.family,
                    route,
                    default_voice: package.default_voice,
                    threads,
                    kokoro: Some(backend),
                })
            }
            other => Err(siren_core::SirenError::model_invalid(format!(
                "family '{other}' does not support raw phoneme input"
            ))),
        }
    }

    pub fn family(&self) -> &str {
        &self.family
    }

    pub fn route(&self) -> siren_core::family::Route {
        self.route
    }

    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    /// Synthesizes each non-empty raw phoneme line in order.
    #[cfg_attr(not(feature = "kokoro"), allow(unused_variables))]
    pub fn run_lines(
        &self,
        lines: &[String],
        voice: Option<&str>,
        speed: f32,
        keep_sentences: bool,
    ) -> siren_core::SirenResult<CliPhonemeRun> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(siren_core::SirenError::invalid_use(format!(
                "speed must be finite and > 0, got {speed}"
            )));
        }
        let voice_id = voice.unwrap_or(&self.default_voice);
        let t_start = std::time::Instant::now();
        let cpu_start = siren_core::cpu_time::ProcessCpuTime::now();

        match self.family.as_str() {
            #[cfg(feature = "kokoro")]
            "kokoro" => {
                use kokoro::runner::KokoroStageRunner;

                let backend = self.kokoro.as_ref().ok_or_else(|| {
                    siren_core::SirenError::internal("kokoro model not initialized")
                })?;
                let pool = matches!(backend, CliKokoroBackend::Cpu(_))
                    .then(|| siren_cpu::CpuPool::new(self.threads));
                let sample_rate = match backend {
                    CliKokoroBackend::Cpu(model) => model.sample_rate() as i32,
                    CliKokoroBackend::Gpu(runner) => runner.assets().sample_rate as i32,
                };
                let mut pcm_all = Vec::new();
                let mut pcm_sents = Vec::new();
                let mut unknown_symbols = 0i32;
                let mut first_audio_ms: Option<f64> = None;

                for line in lines {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let (audio, unk) = match backend {
                        CliKokoroBackend::Cpu(model) => {
                            let pool = pool.as_ref().ok_or_else(|| {
                                siren_core::SirenError::internal("cpu pool not initialized")
                            })?;
                            let syn = model.synthesize_phonemes(
                                pool,
                                trimmed,
                                voice_id,
                                speed,
                                kokoro::family::KOKORO_DEFAULT_SEED,
                            )?;
                            (syn.audio, syn.unknown_symbols)
                        }
                        CliKokoroBackend::Gpu(runner) => {
                            kokoro::family::synthesize_phonemes_on_runner(
                                runner.as_ref(),
                                trimmed,
                                voice_id,
                                speed,
                                kokoro::family::KOKORO_DEFAULT_SEED,
                            )?
                        }
                    };
                    let sent_pcm: Vec<i16> = audio
                        .into_iter()
                        .map(siren_core::wav::float_to_pcm16)
                        .collect();
                    if first_audio_ms.is_none() && !sent_pcm.is_empty() {
                        first_audio_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    unknown_symbols = unknown_symbols.saturating_add(unk as i32);
                    pcm_all.extend_from_slice(&sent_pcm);
                    if keep_sentences {
                        pcm_sents.push(sent_pcm);
                    }
                }

                let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let cpu_ms = cpu_start.map_or(0.0, |c| c.elapsed_ms());
                Ok(CliPhonemeRun {
                    family: self.family.clone(),
                    route: self.route,
                    voice: voice_id.to_string(),
                    sample_rate,
                    pcm_all,
                    pcm_sents,
                    unknown_symbols,
                    first_audio_ms: first_audio_ms.unwrap_or(total_ms),
                    total_ms,
                    cpu_ms,
                })
            }
            other => Err(siren_core::SirenError::model_invalid(format!(
                "family '{other}' does not support raw phoneme input"
            ))),
        }
    }
}

/// Configuration for family-agnostic per-stage/per-block NPU vs CPU diagnostics.
pub struct NpuDiagConfig {
    pub model_dir: std::path::PathBuf,
    pub dsp_lib_dir: Option<std::path::PathBuf>,
    pub use_host_sim: bool,
    pub text: String,
    pub voice: Option<String>,
    pub speed: f32,
    pub threads: i32,
    pub sentences: Option<Vec<usize>>,
    pub dump_dir: Option<std::path::PathBuf>,
    pub test_no_dsp_dcache: bool,
}

/// Runs per-stage and per-block NPU vs CPU diagnostics for the model in `cfg.model_dir`.
///
/// Returns `Ok(true)` if all checked stages pass, `Ok(false)` if any stage fails.
pub fn run_npu_stage_diag(cfg: &NpuDiagConfig) -> siren_core::SirenResult<bool> {
    if !cfg.speed.is_finite() || cfg.speed <= 0.0 {
        return Err(siren_core::SirenError::invalid_use(format!(
            "speed must be finite and > 0, got {}",
            cfg.speed
        )));
    }
    let package = siren_core::package::load_package(&cfg.model_dir)?;
    match package.family.as_str() {
        #[cfg(feature = "kokoro")]
        "kokoro" => kokoro::diag::run_npu_diag(cfg),
        other => Err(siren_core::SirenError::model_invalid(format!(
            "family '{other}' does not support npu-diag"
        ))),
    }
}

/// Mode for family-agnostic teacher-forced per-layer and output diagnostics.
pub enum TeacherDiagMode {
    Dump {
        trace_path: std::path::PathBuf,
        text_file: std::path::PathBuf,
    },
    Verify {
        trace_path: std::path::PathBuf,
        out_wav: Option<std::path::PathBuf>,
    },
}

/// Configuration for family-agnostic teacher-forced diagnostics.
pub struct TeacherDiagConfig {
    pub model_dir: std::path::PathBuf,
    pub voice: Option<String>,
    pub threads: i32,
    pub mode: TeacherDiagMode,
}

/// Runs teacher-forced per-layer and output diagnostics for the model in `cfg.model_dir`.
pub fn run_teacher_diag(cfg: &TeacherDiagConfig) -> siren_core::SirenResult<()> {
    let package = siren_core::package::load_package(&cfg.model_dir)?;
    match package.family.as_str() {
        #[cfg(feature = "phonon")]
        "phonon" => phonon::teacher_diag::run_teacher_diag(cfg, &package),
        #[cfg(feature = "soprano")]
        "soprano" => soprano::teacher_diag::run_teacher_diag(cfg, &package),
        other => Err(siren_core::SirenError::model_invalid(format!(
            "family '{other}' does not support teacher-check"
        ))),
    }
}

/// Configuration for family-agnostic 1D convolution microbenchmarking.
pub struct ConvBenchConfig {
    pub model_dir: std::path::PathBuf,
    pub text_file: std::path::PathBuf,
    pub voice: Option<String>,
    pub threads: i32,
    pub repeats: usize,
}

/// Runs the standalone 1D convolution accuracy and throughput microbenchmark on
/// real captured activations for the model in `cfg.model_dir`.
///
/// Returns `Ok(true)` if all accuracy checks pass, `Ok(false)` otherwise.
pub fn run_conv_bench(cfg: &ConvBenchConfig) -> siren_core::SirenResult<bool> {
    let package = siren_core::package::load_package(&cfg.model_dir)?;
    match package.family.as_str() {
        #[cfg(feature = "kokoro")]
        "kokoro" => kokoro::conv_bench::run_conv_bench(cfg),
        other => Err(siren_core::SirenError::model_invalid(format!(
            "family '{other}' does not support conv-bench"
        ))),
    }
}

/// CLI-only override for short-opening decoding in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_short_opening_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_short_opening_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// CLI-only override for preferring FP16 GPU compute in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_prefer_fp16_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_prefer_fp16_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// CLI-only GPU queue priority override mode (avoids requiring `siren-vulkan`
/// in `siren-families` when no GPU-capable family feature is enabled).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliGpuPriorityMode {
    Low,
    Default,
    None,
}

/// CLI-only override for GPU queue priority mode in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_priority_override(mode: Option<CliGpuPriorityMode>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_priority_override(mode.map(|m| match m {
        CliGpuPriorityMode::Low => siren_vulkan::VkQueuePriorityMode::Low,
        CliGpuPriorityMode::Default => siren_vulkan::VkQueuePriorityMode::Default,
        CliGpuPriorityMode::None => siren_vulkan::VkQueuePriorityMode::None,
    }));
    #[cfg(not(feature = "kokoro"))]
    let _ = mode;
}

/// CLI-only override for decoder activation precision (`false`/default = F32, `true` = F16)
/// in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_act_fp16_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_act_fp16_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro GPU 1D Winograd.
pub fn set_cli_gpu_winograd_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_winograd_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro merged 2-submit GPU frontend.
pub fn set_cli_gpu_merge_frontend_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_merge_frontend_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro merged 1-submit GPU decoder.
pub fn set_cli_gpu_merge_decoder_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_merge_decoder_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro GPU harmonic source generation.
pub fn set_cli_gpu_har_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_har_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro GPU inverse STFT fused into the decoder.
pub fn set_cli_gpu_istft_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_gpu_istft_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro NPU depth-2 non-blocking overlap and
/// off-path decoder AdaIN style caching.
pub fn set_cli_npu_depth2_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_npu_depth2_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for Kokoro NPU fast DSP kernels (C2).
pub fn set_cli_npu_fast_kernels_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::npu::set_cli_npu_fast_kernels_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// CLI-only non-finite HMX output injection mode (avoids naming a family in `siren-cli`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliNpuInjectNonFinite {
    None,
    Inf,
    Nan,
}

/// Sets a process-wide CLI-only override for NPU Batch 2 C3 4-thread v75 BiLSTM.
pub fn set_cli_npu_c3_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::npu::set_cli_npu_c3_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide test-only non-finite HMX output injection mode (`none`/`inf`/`nan`).
pub fn set_cli_test_npu_inject_nonfinite_override(mode: CliNpuInjectNonFinite) {
    #[cfg(feature = "kokoro")]
    kokoro::npu::set_cli_test_npu_inject_nonfinite_override(match mode {
        CliNpuInjectNonFinite::None => kokoro::npu::NpuInjectNonFinite::None,
        CliNpuInjectNonFinite::Inf => kokoro::npu::NpuInjectNonFinite::Inf,
        CliNpuInjectNonFinite::Nan => kokoro::npu::NpuInjectNonFinite::Nan,
    });
    #[cfg(not(feature = "kokoro"))]
    let _ = mode;
}

/// Sets a process-wide CLI-only override for CPU streaming fast 1D convolutions.
pub fn set_cli_cpu_fast_conv_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_cpu_fast_conv_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for scaled FP16 GEMM inside CPU `F(6,3)` (`c >= 256, k = 3`).
pub fn set_cli_cpu_fast_conv_fp16_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_cpu_fast_conv_fp16_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for CPU fused AdaIN+Snake, parallel residual add/scale,
/// and hardware F16->F32 weight unpack.
pub fn set_cli_cpu_fused_ops_override(enabled: Option<bool>) {
    #[cfg(feature = "kokoro")]
    kokoro::family::set_cli_cpu_fused_ops_override(enabled);
    #[cfg(not(feature = "kokoro"))]
    let _ = enabled;
}

/// Sets a process-wide CLI-only override for streaming first-group size in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_first_group_override(size: Option<usize>) {
    #[cfg(feature = "phonon")]
    phonon::family::set_cli_first_group_override(size);
    #[cfg(feature = "soprano")]
    soprano::family::set_cli_first_group_override(size);
    #[cfg(not(any(feature = "phonon", feature = "soprano")))]
    let _ = size;
}

/// Sets a process-wide CLI-only override for streaming later-group size in families that support it.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_later_group_override(size: Option<usize>) {
    #[cfg(feature = "phonon")]
    phonon::family::set_cli_later_group_override(size);
    #[cfg(feature = "soprano")]
    soprano::family::set_cli_later_group_override(size);
    #[cfg(not(any(feature = "phonon", feature = "soprano")))]
    let _ = size;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_families_matches_enabled_features() {
        let families = compiled_families();
        assert_eq!(families.contains(&"kokoro"), cfg!(feature = "kokoro"));
        assert_eq!(families.contains(&"phonon"), cfg!(feature = "phonon"));
        assert_eq!(families.contains(&"soprano"), cfg!(feature = "soprano"));
    }
}
