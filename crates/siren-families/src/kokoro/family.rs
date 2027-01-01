// SPDX-License-Identifier: MIT

//! Kokoro implementation of `siren_core::family::{Family, Model, Speech}`.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use siren_core::cancel::Canceller;
use siren_core::family::{
    AudioSink, Family, HardwareWaitHook, Model, ModelInfo, Phone, Progress, Route, RouteContext,
    Sentence, Speech, Step, Voice,
};
use siren_core::gguf::GgufStream;
use siren_core::normalize::{NormalizeOptions, normalize_english, normalize_for_language};
use siren_core::package::Package;
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Language, NeuralPhonemizer};
use siren_core::split::{split_text_by, split_text_once};
use siren_core::timing as stage_timing;
use siren_core::wav::float_to_pcm16;
use siren_core::{SirenError, SirenResult};

use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, acquire_global_npu_owner_with_abort};
use siren_vulkan::{MAX_GPU_BUFFER_BYTES, VkConfig, VkQueuePriorityMode};

use super::gpu::GpuStageRunner;
use super::npu::NpuStageRunner;
use super::runner::{
    CpuStageRunner, DecodeStep, FrontendMergedOutcome, KokoroDecodeSession, KokoroStageRunner,
    ProsodyOutput,
};
use super::weights::{
    KOKORO_HIDDEN_DIM, KOKORO_HOP, KOKORO_MAX_FRAMES, KOKORO_MAX_PHONEMES, KOKORO_STFT_CHANNELS,
    KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM, KOKORO_UPS_TOTAL, KokoroWeights,
    load_external_voice_bin, validate_external_voice_bin,
};

pub const KOKORO_PIECE_MAX_PHONEMES: usize = KOKORO_MAX_PHONEMES;
/// 10 s at 40 frames/s.
pub const KOKORO_PIECE_MAX_FRAMES: usize = 400;
pub const KOKORO_MIN_SPEED: f32 = 0.5;
pub const KOKORO_MAX_SPEED: f32 = 2.0;
pub const KOKORO_DEFAULT_SEED: u64 = 42;
pub const KOKORO_DEFAULT_CONTEXT_RULES: bool = true;

/// Default short-opening toggle (off until the owner approves the join by ear).
pub const KOKORO_OPENING_DEFAULT_ENABLED: bool = false;

/// CLI-only override for short opening: `0 = None`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_SHORT_OPENING_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU FP16 preference: `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_PREFER_FP16_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU queue priority: `0 = None`, `1 = Low`, `2 = Default`, `3 = None_explicit`.
static CLI_GPU_PRIORITY_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU decoder activation precision: `0 = None (true/F16)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_ACT_FP16_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU 1D Winograd: `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_WINOGRAD_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for merged 2-submit GPU frontend: `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_MERGE_FRONTEND_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for merged 1-submit GPU decoder: `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_MERGE_DECODER_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU harmonic source generation: `0 = None (false)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_HAR_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for GPU inverse STFT fused into decoder: `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_GPU_ISTFT_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for NPU depth-2 non-blocking overlap + off-path decoder style cache:
/// `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_NPU_DEPTH2_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for CPU fast 1D conv (`F(6,3)` + `RFFT-64`):
/// `0 = None (true on aarch64, false on other arches)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_CPU_FAST_CONV_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for FP16 compute inside Kokoro CPU decoder fast/direct convs:
/// `0 = None (true on aarch64 CPUs with FEAT_FP16, false otherwise)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_CPU_FAST_CONV_FP16_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// CLI-only override for CPU fused AdaIN+Snake, parallel residual add/scale, and NEON/F16C F16 unpack:
/// `0 = None (true)`, `1 = Some(false)`, `2 = Some(true)`.
static CLI_CPU_FUSED_OPS_OVERRIDE: AtomicU8 = AtomicU8::new(0);

/// Sets a process-wide CLI-only override for Kokoro short-opening decode.
///
/// Only affects [`KokoroFamily::new`]; explicit [`KokoroFamily::with_opening`]
/// callers are unaffected. Callers should reset to `None` before returning.
pub fn set_cli_short_opening_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_SHORT_OPENING_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU FP16 preference.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_prefer_fp16_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_PREFER_FP16_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU queue priority mode.
///
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_priority_override(mode: Option<VkQueuePriorityMode>) {
    let val = match mode {
        None => 0,
        Some(VkQueuePriorityMode::Low) => 1,
        Some(VkQueuePriorityMode::Default) => 2,
        Some(VkQueuePriorityMode::None) => 3,
    };
    CLI_GPU_PRIORITY_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU decoder activation precision.
///
/// Defaults to `true` (FP16 decoder activations, FP32 accumulation). Only affects
/// Decoder/Generator; BERT, TextCNN, Prosody/BiLSTM, and F0N always keep FP32 activations.
/// Callers should reset to `None` before returning.
pub fn set_cli_gpu_act_fp16_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_ACT_FP16_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU 1D Winograd in Generator resblocks.
///
/// Effective only when `act_fp16` is also enabled. Callers should reset to `None` before returning.
pub fn set_cli_gpu_winograd_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_WINOGRAD_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro merged 2-submit GPU frontend.
///
/// Defaults to `true` on `Route::Gpu`. Callers should reset to `None` before returning.
pub fn set_cli_gpu_merge_frontend_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_MERGE_FRONTEND_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro merged 1-submit GPU decoder.
///
/// Defaults to `true` on `Route::Gpu`. Callers should reset to `None` before returning.
pub fn set_cli_gpu_merge_decoder_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_MERGE_DECODER_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU harmonic source generation.
///
/// Defaults to `false` on `Route::Gpu`. Callers should reset to `None` before returning.
pub fn set_cli_gpu_har_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_HAR_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro GPU inverse STFT fused into the decoder.
///
/// Defaults to `true` on `Route::Gpu`. Callers should reset to `None` before returning.
pub fn set_cli_gpu_istft_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_GPU_ISTFT_OVERRIDE.store(val, Ordering::Release);
}

/// Sets a process-wide CLI-only override for Kokoro NPU depth-2 non-blocking overlap and
/// off-path decoder AdaIN style caching.
///
/// Defaults to `true` on `Route::Npu`. Callers should reset to `None` before returning.
pub fn set_cli_npu_depth2_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_NPU_DEPTH2_OVERRIDE.store(val, Ordering::Release);
}

#[inline]
pub(crate) fn npu_depth2_enabled() -> bool {
    CLI_NPU_DEPTH2_OVERRIDE.load(Ordering::Acquire) != 1
}

/// Sets a process-wide CLI-only override for Kokoro CPU streaming fast 1D convolutions
/// (`F(6,3)` for `k=3`, `RFFT-64` 3-mul for `k=7,11`).
///
/// Defaults to enabled on `aarch64` and disabled on `x86_64` (preserving exact PC reference output).
pub fn set_cli_cpu_fast_conv_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_CPU_FAST_CONV_OVERRIDE.store(val, Ordering::Release);
}

#[inline]
fn store_bool_override(slot: &AtomicU8, enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    slot.store(val, Ordering::Release);
}

#[inline]
fn load_cpu_fast_conv_fp16(slot: &AtomicU8, has_hw_fp16: bool) -> bool {
    match slot.load(Ordering::Acquire) {
        1 => false,
        2 => true,
        _ => has_hw_fp16,
    }
}

/// Sets a process-wide CLI-only override for Option A FP16 compute inside Kokoro CPU decoder
/// fast (`F(6,3)` on `c <= 256`, `RFFT-64` 3-mul on `k = 7, 11`) and opt-in direct convs
/// (`ups`, `conv_post`, `noise_convs`, `asr_res`, decoder `1x1` shortcuts).
///
/// Defaults to `true` on `aarch64` CPUs exposing `FEAT_FP16` (14.7% measured end-to-end gain on
/// phone, 0.31 dB spectral diff), and `false` (FP32 fallback) on ARMv8.0 without `FEAT_FP16` and
/// non-`aarch64` targets. BERT, Prosody, TextCNN, and F0N always stay FP32.
pub fn set_cli_cpu_fast_conv_fp16_override(enabled: Option<bool>) {
    store_bool_override(&CLI_CPU_FAST_CONV_FP16_OVERRIDE, enabled);
}

#[inline]
pub(crate) fn cpu_fast_conv_enabled() -> bool {
    match CLI_CPU_FAST_CONV_OVERRIDE.load(Ordering::Acquire) {
        1 => false,
        2 => true,
        _ => cfg!(target_arch = "aarch64"),
    }
}

#[inline]
pub(crate) fn cpu_fast_conv_fp16_enabled() -> bool {
    #[cfg(target_arch = "aarch64")]
    let has_hw_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    #[cfg(not(target_arch = "aarch64"))]
    let has_hw_fp16 = false;
    load_cpu_fast_conv_fp16(&CLI_CPU_FAST_CONV_FP16_OVERRIDE, has_hw_fp16)
}

/// Sets a process-wide CLI-only override for bit-exact CPU fused AdaIN+Snake,
/// parallel SIMD residual add/scale, and hardware F16->F32 weight unpack.
pub fn set_cli_cpu_fused_ops_override(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_CPU_FUSED_OPS_OVERRIDE.store(val, Ordering::Release);
}

#[inline]
pub(crate) fn cpu_fused_ops_enabled() -> bool {
    CLI_CPU_FUSED_OPS_OVERRIDE.load(Ordering::Acquire) != 1
}
/// Opening length in Kokoro frames (40 frames = 1.0 s at 40 fps).
pub const KOKORO_OPENING_DEFAULT_FRAMES: usize = 40;
/// Context frames decoded on each side of the cut (8 frames = 0.2 s).
pub const KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES: usize = 8;
/// Crossfade width in audio samples (480 samples = 20 ms at 24 kHz).
pub const KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES: usize = 480;
/// Audio samples per Kokoro duration frame (24,000 Hz / 40 fps = 600).
pub const KOKORO_SAMPLES_PER_FRAME: usize = 600;
/// STFT hops per Kokoro duration frame (120 hops * 5 hop_len = 600 samples).
pub const KOKORO_HAR_PER_FRAME: usize = 120;

/// Configuration for Kokoro's short-opening overlapped decode and crossfade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KokoroOpeningConfig {
    pub enabled: bool,
    pub opening_frames: usize,
    pub context_frames: usize,
    pub crossfade_samples: usize,
}

impl Default for KokoroOpeningConfig {
    fn default() -> Self {
        Self {
            enabled: KOKORO_OPENING_DEFAULT_ENABLED,
            opening_frames: KOKORO_OPENING_DEFAULT_FRAMES,
            context_frames: KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES,
            crossfade_samples: KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES,
        }
    }
}

impl KokoroOpeningConfig {
    /// Returns a configuration with short opening disabled (whole-sentence decode).
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            opening_frames: KOKORO_OPENING_DEFAULT_FRAMES,
            context_frames: KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES,
            crossfade_samples: KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES,
        }
    }

    /// Returns the default enabled short-opening configuration (40 + 8 context, 20 ms fade).
    pub const fn enabled_default() -> Self {
        Self {
            enabled: true,
            opening_frames: KOKORO_OPENING_DEFAULT_FRAMES,
            context_frames: KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES,
            crossfade_samples: KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES,
        }
    }

    /// Returns `true` iff a prepared piece of `n_frames` should be split into an opening
    /// pass and a rest pass with context overlap.
    pub fn should_split(&self, n_frames: usize) -> bool {
        self.enabled
            && self.opening_frames > 0
            && self.opening_frames >= self.context_frames
            && n_frames
                > self
                    .opening_frames
                    .saturating_add(self.context_frames.saturating_mul(2))
    }
}

/// Applies a raised-cosine crossfade (exact partition of unity) between `tail_a` and `head_b`,
/// appending the blended samples to `out`.
pub fn crossfade_join(tail_a: &[f32], head_b: &[f32], out: &mut Vec<f32>) {
    let fade = tail_a.len().min(head_b.len());
    out.reserve(fade);
    if fade == 0 {
        return;
    }
    let inv_fade = 1.0 / fade as f32;
    for i in 0..fade {
        let w = 0.5 * (1.0 - (std::f32::consts::PI * (i as f32 + 0.5) * inv_fade).cos());
        out.push(tail_a[i] * (1.0 - w) + head_b[i] * w);
    }
}

/// Built-in ~1 s plain-text phrase for engine speed checks.
const KOKORO_SPEED_TEST_TEXT: &str = "The quick brown fox jumps.";

/// Applies Kokoro vocabulary substitutions to English phonemizer output:
/// `'ɾ'` (`U+027E`) -> `'T'` and `'ʔ'` (`U+0294`) -> `'t'`.
pub fn fix_kokoro_phonemes(phonemes: &str) -> String {
    let mut out = String::with_capacity(phonemes.len());
    for ch in phonemes.chars() {
        match ch {
            '\u{027E}' => out.push('T'),
            '\u{0294}' => out.push('t'),
            other => out.push(other),
        }
    }
    out
}

/// Adapts phonemizer output to Kokoro's vocabulary for `lang`.
///
/// English (`EnUs`/`EnGb`) delegates verbatim to [`fix_kokoro_phonemes`].
/// Other supported languages keep native Kokoro IPA symbols `'ɾ'` (`U+027E`) and
/// `'ʔ'` (`U+0294`) intact while normalizing guillemets, stripping inverted
/// opening punctuation (`¿`/`¡`), and folding `'ʑ'` (`U+0291`) to `'ʒ'`.
pub fn adapt_kokoro_phonemes(phonemes: &str, lang: Language) -> String {
    if lang.is_english() {
        return fix_kokoro_phonemes(phonemes);
    }
    let mut out = String::with_capacity(phonemes.len());
    for ch in phonemes.chars() {
        match ch {
            '\u{00AB}' => out.push('\u{201C}'),
            '\u{00BB}' => out.push('\u{201D}'),
            '\u{00BF}' | '\u{00A1}' => {}
            '\u{0291}' => out.push('\u{0292}'),
            other => out.push(other),
        }
    }
    out
}

/// Returns `true` iff `phonemes` contains at least one non-whitespace, non-punctuation
/// phoneme character.
pub fn has_spoken_phoneme(phonemes: &str) -> bool {
    phonemes.chars().any(|ch| {
        !ch.is_whitespace()
            && !matches!(
                ch,
                ';' | ':' | ',' | '.' | '!' | '?' | '—' | '…' | '"' | '(' | ')' | '“' | '”'
            )
    })
}

const NEURAL_G2P_ROLES: [(Language, &str); 1] = [(Language::Es, "g2p.es")];

fn package_has_language(package: &Package, language: &str) -> bool {
    match Language::from_bcp47(language) {
        Some(Language::EnUs) => {
            package.find_file("lexicon.en-us").is_some() && package.find_file("g2p.en-us").is_some()
        }
        Some(Language::EnGb) => {
            package.find_file("lexicon.en-gb").is_some() && package.find_file("g2p.en-gb").is_some()
        }
        Some(Language::Es) => package.find_file("g2p.es").is_some(),
        None => false,
    }
}

pub(crate) struct ClassifiedVoices<'a> {
    pub(crate) gguf_voice_ids: Vec<&'a str>,
    pub(crate) external_voice_files: Vec<(&'a str, &'a Path)>,
}

pub(crate) fn classify_package_voices<'a>(
    package: &'a Package,
) -> SirenResult<ClassifiedVoices<'a>> {
    let mut gguf_voice_ids = Vec::new();
    let mut external_voice_files = Vec::new();
    for v in &package.voices {
        match v.file_role.as_deref() {
            None => gguf_voice_ids.push(v.id.as_str()),
            Some(role) => match package.find_file(role) {
                Some(pf) => external_voice_files.push((v.id.as_str(), pf.resolved_path.as_path())),
                None if package.is_optional_file_missing(role) => {}
                None => {
                    return Err(SirenError::model_invalid(format!(
                        "kokoro: voice '{}' references missing required file role '{role}'",
                        v.id
                    )));
                }
            },
        }
    }
    Ok(ClassifiedVoices {
        gguf_voice_ids,
        external_voice_files,
    })
}

pub(crate) fn load_external_voices(
    external_voice_files: &[(&str, &Path)],
) -> SirenResult<Vec<(String, Vec<f32>)>> {
    let mut out = Vec::with_capacity(external_voice_files.len());
    for &(id, path) in external_voice_files {
        out.push((id.to_string(), load_external_voice_bin(path)?));
    }
    Ok(out)
}

fn build_model_info(
    package: &Package,
    sample_rate: i32,
    assets: &super::weights::KokoroAssets,
    frontend: &KokoroTextFrontend,
) -> SirenResult<ModelInfo> {
    let mut info =
        ModelInfo::from_package(package, sample_rate, KOKORO_MIN_SPEED, KOKORO_MAX_SPEED);
    info.voices
        .retain(|v| assets.voices.contains_key(&v.id) && frontend.supports_language(&v.language));
    if info.voices.is_empty() {
        return Err(SirenError::model_invalid(
            "kokoro: package has no usable voices (need both voice weights and language phoneme files)",
        ));
    }
    if !info.voices.iter().any(|v| v.id == info.default_voice) {
        info.default_voice = info.voices[0].id.clone();
    }
    Ok(info)
}

/// Multi-language text normalization and G2P frontend for Kokoro voices.
#[derive(Clone)]
pub struct KokoroTextFrontend {
    us: Option<Arc<EnglishPhonemizer>>,
    gb: Option<Arc<EnglishPhonemizer>>,
    es: Option<Arc<NeuralPhonemizer>>,
    norm_opts: NormalizeOptions,
    context_rules: bool,
}

impl fmt::Debug for KokoroTextFrontend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KokoroTextFrontend")
            .field("has_us", &self.us.is_some())
            .field("has_gb", &self.gb.is_some())
            .field("has_es", &self.es.is_some())
            .field("context_rules", &self.context_rules)
            .finish()
    }
}

impl KokoroTextFrontend {
    /// Creates a frontend from optional US and UK English phonemizers.
    pub fn new(us: Option<Arc<EnglishPhonemizer>>, gb: Option<Arc<EnglishPhonemizer>>) -> Self {
        Self {
            us,
            gb,
            es: None,
            norm_opts: NormalizeOptions::english_default(),
            context_rules: KOKORO_DEFAULT_CONTEXT_RULES,
        }
    }

    fn set_neural(&mut self, lang: Language, model: Arc<NeuralPhonemizer>) {
        if lang == Language::Es {
            self.es = Some(model);
        }
    }

    fn neural_for(&self, lang: Language) -> Option<&NeuralPhonemizer> {
        match lang {
            Language::Es => self.es.as_deref(),
            Language::EnUs | Language::EnGb => None,
        }
    }

    /// Enables or disables context-sensitive English pronunciation rules.
    #[inline]
    pub fn with_context_rules(mut self, enabled: bool) -> Self {
        self.context_rules = enabled;
        self
    }

    /// Updates whether context-sensitive English pronunciation rules are enabled.
    #[inline]
    pub fn set_context_rules(&mut self, enabled: bool) {
        self.context_rules = enabled;
    }

    /// Returns whether context-sensitive English pronunciation rules are enabled.
    #[inline]
    pub fn context_rules(&self) -> bool {
        self.context_rules
    }

    /// Returns `true` if phoneme files for `language` are loaded.
    pub fn supports_language(&self, language: &str) -> bool {
        match Language::from_bcp47(language) {
            Some(Language::EnUs) => self.us.is_some(),
            Some(Language::EnGb) => self.gb.is_some(),
            Some(Language::Es) => self.es.is_some(),
            None => false,
        }
    }

    fn resolve_pair<'a>(
        package: &'a Package,
        lex_role: &str,
        g2p_role: &str,
    ) -> SirenResult<
        Option<(
            &'a siren_core::package::PackageFile,
            &'a siren_core::package::PackageFile,
        )>,
    > {
        match (package.find_file(lex_role), package.find_file(g2p_role)) {
            (Some(lex), Some(g2p)) => Ok(Some((lex, g2p))),
            (Some(_), None) => Err(SirenError::model_invalid(format!(
                "kokoro: package provides '{lex_role}' without matching '{g2p_role}'"
            ))),
            (None, Some(_)) => Err(SirenError::model_invalid(format!(
                "kokoro: package provides '{g2p_role}' without matching '{lex_role}'"
            ))),
            (None, None) => Ok(None),
        }
    }

    /// Validates phoneme file roles and headers in `package` with bounded memory.
    pub fn check_package(package: &Package) -> SirenResult<()> {
        let us = Self::resolve_pair(package, "lexicon.en-us", "g2p.en-us")?;
        let gb = Self::resolve_pair(package, "lexicon.en-gb", "g2p.en-gb")?;
        let mut any_found = us.is_some() || gb.is_some();
        if let Some((lex, g2p)) = us {
            EnglishPhonemizer::validate_files(&lex.resolved_path, &g2p.resolved_path)?;
        }
        if let Some((lex, g2p)) = gb {
            EnglishPhonemizer::validate_files(&lex.resolved_path, &g2p.resolved_path)?;
        }
        for &(_lang, role) in &NEURAL_G2P_ROLES {
            if let Some(pf) = package.find_file(role) {
                NeuralPhonemizer::validate_file(&pf.resolved_path)?;
                any_found = true;
            }
        }
        if !any_found {
            return Err(SirenError::model_invalid(
                "kokoro: package missing required phoneme files (none of en-us, en-gb, es found)",
            ));
        }
        Ok(())
    }

    /// Loads available phoneme files declared in `package`.
    pub fn load_package(package: &Package) -> SirenResult<Self> {
        let us_pair = Self::resolve_pair(package, "lexicon.en-us", "g2p.en-us")?;
        let gb_pair = Self::resolve_pair(package, "lexicon.en-gb", "g2p.en-gb")?;
        let us = match us_pair {
            Some((lex, g2p)) => Some(Arc::new(EnglishPhonemizer::load(
                EnglishAccent::Us,
                &lex.resolved_path,
                &g2p.resolved_path,
            )?)),
            None => None,
        };
        let gb = match gb_pair {
            Some((lex, g2p)) => Some(Arc::new(EnglishPhonemizer::load(
                EnglishAccent::Gb,
                &lex.resolved_path,
                &g2p.resolved_path,
            )?)),
            None => None,
        };
        let mut frontend = Self::new(us, gb);
        let mut any_found = frontend.us.is_some() || frontend.gb.is_some();
        for &(lang, role) in &NEURAL_G2P_ROLES {
            if let Some(pf) = package.find_file(role) {
                let model = Arc::new(NeuralPhonemizer::load(lang, &pf.resolved_path)?);
                frontend.set_neural(lang, model);
                any_found = true;
            }
        }
        if !any_found {
            return Err(SirenError::model_invalid(
                "kokoro: package missing required phoneme files (none of en-us, en-gb, es found)",
            ));
        }
        Ok(frontend)
    }

    /// Normalizes and phonemizes `text` for the given BCP-47 `language` tag,
    /// returning `(kokoro_phonemes, unknown_symbols)`.
    pub fn phonemize_for_language(
        &self,
        text: &str,
        language: &str,
    ) -> SirenResult<(String, usize)> {
        let lang = Language::from_bcp47(language);
        match lang {
            Some(Language::EnUs) | Some(Language::EnGb) => {
                let phonemizer = if lang == Some(Language::EnUs) {
                    self.us.as_deref()
                } else {
                    self.gb.as_deref()
                }
                .ok_or_else(|| {
                    SirenError::invalid_use(format!(
                        "kokoro: phoneme files for language '{language}' were not supplied"
                    ))
                })?;
                let norm = normalize_english(text, &self.norm_opts);
                let ph = phonemizer.phonemize_normalized_with_rules(&norm, self.context_rules);
                Ok((fix_kokoro_phonemes(&ph.phonemes), ph.unknown_symbols))
            }
            Some(Language::Es) => {
                let phonemizer = self.neural_for(Language::Es).ok_or_else(|| {
                    SirenError::invalid_use(format!(
                        "kokoro: phoneme files for language '{language}' were not supplied"
                    ))
                })?;
                let norm = normalize_for_language(text, Language::Es, &self.norm_opts);
                let ph = phonemizer.phonemize_normalized(&norm);
                Ok((
                    adapt_kokoro_phonemes(&ph.phonemes, Language::Es),
                    ph.unknown_symbols,
                ))
            }
            None => Err(SirenError::invalid_use(format!(
                "kokoro: phoneme files for language '{language}' were not supplied"
            ))),
        }
    }
}

/// Returns the singleton Kokoro [`Family`] implementation for engine registration.
pub fn family() -> Arc<dyn Family> {
    Arc::new(KokoroFamily::new())
}

/// Returns a Kokoro [`Family`] implementation configured with `opening`.
pub fn family_with_opening(opening: KokoroOpeningConfig) -> Arc<dyn Family> {
    Arc::new(KokoroFamily::with_opening(opening))
}

/// Kokoro family descriptor registered in `siren-engine`.
pub struct KokoroFamily {
    opening: KokoroOpeningConfig,
}

impl Default for KokoroFamily {
    fn default() -> Self {
        Self::new()
    }
}

impl KokoroFamily {
    pub fn new() -> Self {
        let opening = match CLI_SHORT_OPENING_OVERRIDE.load(Ordering::Acquire) {
            2 => KokoroOpeningConfig::enabled_default(),
            1 => KokoroOpeningConfig::disabled(),
            _ => KokoroOpeningConfig::default(),
        };
        Self { opening }
    }

    pub fn with_opening(opening: KokoroOpeningConfig) -> Self {
        Self { opening }
    }
}

impl Family for KokoroFamily {
    fn id(&self) -> &'static str {
        "kokoro"
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        if package.family != "kokoro" {
            return Err(SirenError::model_invalid(format!(
                "kokoro: package family '{}' does not match 'kokoro'",
                package.family
            )));
        }
        let model_file = package.find_file("model").ok_or_else(|| {
            SirenError::model_invalid("kokoro: package is missing required file 'model'")
        })?;
        let gguf = GgufStream::open(&model_file.resolved_path)?;
        let classified = classify_package_voices(package)?;
        KokoroWeights::check_stream(&gguf, &classified.gguf_voice_ids)?;
        for &(_, path) in &classified.external_voice_files {
            validate_external_voice_bin(path)?;
        }
        KokoroTextFrontend::check_package(package)?;
        let has_usable_voice = classified.gguf_voice_ids.iter().any(|&id| {
            package
                .find_voice(id)
                .is_some_and(|v| package_has_language(package, &v.language))
        }) || classified.external_voice_files.iter().any(|&(id, _)| {
            package
                .find_voice(id)
                .is_some_and(|v| package_has_language(package, &v.language))
        });
        if !has_usable_voice {
            return Err(SirenError::model_invalid(
                "kokoro: package has no usable voices (need both voice weights and language phoneme files)",
            ));
        }
        Ok(())
    }

    fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
        let mut out = Vec::new();
        if phone.has_npu
            && u32::try_from(phone.npu_arch).is_ok_and(siren_hexagon::is_supported_dsp_arch)
        {
            out.push(Route::Npu);
        }
        if phone.has_gpu {
            out.push(Route::Gpu);
        }
        if phone.has_cpu {
            out.push(Route::Cpu);
        }
        out
    }

    fn memory_bytes(&self, _package: &Package, route: Route) -> u64 {
        const MIB: u64 = 1024 * 1024;
        // Phone load-peak RAM measurements so callers can decide what fits:
        // - NPU: ~144.4 MiB process VmRSS load peak (app S2) + 143.7 MiB DMA-BUF weight slabs
        //   (50.1 MiB front + 93.7 MiB decoder) + 21.3 MiB load speed-test workspace = ~309.4 MiB.
        // - GPU: 416.6..486.1 MiB (437..510 MB) load peak in app S2 (settles ~200..216 MB after first speak).
        // - CPU: 384.0 MiB CLI peak VmHWM (pure Rust heap, no GPU/NPU driver overhead).
        match route {
            Route::Npu => 310 * MIB,
            Route::Gpu => 490 * MIB,
            Route::Cpu => 384 * MIB,
            Route::Auto => 0,
        }
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        self.open_with_busy_wait(package, ctx, None)
    }

    fn open_with_busy_wait(
        &self,
        package: &Package,
        ctx: &RouteContext,
        busy_wait_override: Option<Duration>,
    ) -> SirenResult<Box<dyn Model>> {
        let threads = ctx.threads.clamp(1, 8) as usize;
        match ctx.route {
            Route::Cpu => {
                let (weights, info, frontend) = load_weights_and_info(package)?;
                let runner = CpuStageRunner::new(weights, threads);
                Ok(Box::new(
                    KokoroEngineModel::new(info, Arc::new(runner), frontend)
                        .with_opening(self.opening),
                ))
            }
            Route::Npu => {
                let model_file = package.find_file("model").ok_or_else(|| {
                    SirenError::model_invalid("kokoro: package is missing required file 'model'")
                })?;
                let classified = classify_package_voices(package)?;
                let timeout = if ctx.call_timeout.is_zero() {
                    DEFAULT_NPU_CALL_TIMEOUT
                } else {
                    ctx.call_timeout
                };
                let owner = acquire_global_npu_owner_with_abort(
                    ctx.dsp_lib_dir.as_deref(),
                    timeout,
                    Some(&ctx.abort_signal),
                )?;
                let npu_depth2 = npu_depth2_enabled();
                let busy_wait = busy_wait_override.unwrap_or(ctx.npu_wait_limit);
                let mut runner = NpuStageRunner::load_from_path_with_abort_wait_and_hook(
                    &model_file.resolved_path,
                    &classified.gguf_voice_ids,
                    owner,
                    threads,
                    Some(&ctx.abort_signal),
                    busy_wait,
                    ctx.on_npu_waiting.as_ref(),
                )?
                .with_abort_signal(Arc::clone(&ctx.abort_signal))
                .with_style_cache(npu_depth2);
                runner.set_npu_wait_limit(ctx.npu_wait_limit);
                if let Some(ref hook) = ctx.on_npu_waiting {
                    runner.set_waiting_hook(Some(hook.clone()));
                }
                let external_voices = load_external_voices(&classified.external_voice_files)?;
                runner.insert_external_voices(external_voices)?;
                let frontend = KokoroTextFrontend::load_package(package)?;
                let info = build_model_info(
                    package,
                    runner.assets().sample_rate as i32,
                    runner.assets(),
                    &frontend,
                )?;
                Ok(Box::new(
                    KokoroEngineModel::new(info, Arc::new(runner), frontend)
                        .with_opening(self.opening)
                        .with_npu_depth2(npu_depth2),
                ))
            }
            Route::Gpu => {
                let fence_timeout = if ctx.call_timeout.is_zero() {
                    Duration::from_secs(30)
                } else {
                    ctx.call_timeout
                };
                let runner = load_gpu_runner_from_package(
                    package,
                    threads,
                    ctx.low_priority,
                    ctx.pipeline_cache_dir.clone(),
                    fence_timeout,
                    Some(Arc::clone(&ctx.abort_signal)),
                )?;
                let frontend = KokoroTextFrontend::load_package(package)?;
                let info = build_model_info(
                    package,
                    runner.assets().sample_rate as i32,
                    runner.assets(),
                    &frontend,
                )?;
                Ok(Box::new(
                    KokoroEngineModel::new(info, Arc::new(runner), frontend)
                        .with_opening(self.opening),
                ))
            }
            Route::Auto => Err(SirenError::hardware_failed(format!(
                "kokoro: route '{}' is not supported by this build",
                ctx.route
            ))),
        }
    }
}

pub(crate) fn load_gpu_runner_from_package(
    package: &Package,
    threads: usize,
    low_priority: bool,
    pipeline_cache_dir: Option<std::path::PathBuf>,
    fence_timeout: Duration,
    abort_signal: Option<Arc<siren_core::family::RouteAbortSignal>>,
) -> SirenResult<GpuStageRunner> {
    let model_file = package.find_file("model").ok_or_else(|| {
        SirenError::model_invalid("kokoro: package is missing required file 'model'")
    })?;
    let classified = classify_package_voices(package)?;
    let prefer_fp16 = CLI_GPU_PREFER_FP16_OVERRIDE.load(Ordering::Acquire) != 1;
    if !prefer_fp16 {
        return Err(SirenError::invalid_use(
            "kokoro gpu: FP16 weight storage is required by direct TC4 kernels (with FP32 accumulation); use --gpu-act-f32 for FP32 activations",
        ));
    }
    let act_fp16 = CLI_GPU_ACT_FP16_OVERRIDE.load(Ordering::Acquire) != 1;
    let use_winograd = act_fp16 && CLI_GPU_WINOGRAD_OVERRIDE.load(Ordering::Acquire) != 1;
    let use_merge_frontend = CLI_GPU_MERGE_FRONTEND_OVERRIDE.load(Ordering::Acquire) != 1;
    let use_merge_decoder = CLI_GPU_MERGE_DECODER_OVERRIDE.load(Ordering::Acquire) != 1;
    let use_gpu_har = CLI_GPU_HAR_OVERRIDE.load(Ordering::Acquire) == 2;
    let use_gpu_istft = CLI_GPU_ISTFT_OVERRIDE.load(Ordering::Acquire) != 1;
    let priority_mode = match CLI_GPU_PRIORITY_OVERRIDE.load(Ordering::Acquire) {
        1 => Some(VkQueuePriorityMode::Low),
        2 => Some(VkQueuePriorityMode::Default),
        3 => Some(VkQueuePriorityMode::None),
        _ => None,
    };
    let vk_cfg = VkConfig {
        low_priority,
        priority_mode,
        pipeline_cache_dir,
        prefer_fp16: true,
        max_buffer_bytes: MAX_GPU_BUFFER_BYTES,
        fence_timeout,
        abort_signal,
    };
    let mut runner = GpuStageRunner::load_from_path_with_modes(
        &model_file.resolved_path,
        &classified.gguf_voice_ids,
        vk_cfg,
        threads,
        None,
        act_fp16,
        use_winograd,
    )?
    .with_merge_frontend(use_merge_frontend)
    .with_merge_decoder(use_merge_decoder)
    .with_gpu_har(use_gpu_har)
    .with_gpu_istft(use_gpu_istft);
    let external_voices = load_external_voices(&classified.external_voice_files)?;
    runner.insert_external_voices(external_voices)?;
    Ok(runner)
}

/// Synthesizes one raw phoneme sequence on any [`KokoroStageRunner`], returning `(pcm_f32, unknown_symbols)`.
pub(crate) fn synthesize_phonemes_on_runner(
    runner: &dyn KokoroStageRunner,
    phonemes: &str,
    voice_id: &str,
    speed: f32,
    seed: u64,
) -> SirenResult<(Vec<f32>, usize)> {
    let assets = runner.assets();
    let (tokens, unknown_symbols) = assets.tokenize_with_pads(phonemes)?;
    let n_tok = tokens.len();
    let style_row = assets.select_style(voice_id, n_tok - 2)?;
    let style_dec = &style_row[..KOKORO_STYLE_DIM];
    let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

    let (asr, n_frames, f0, n) = match runner.run_frontend_merged(
        &tokens,
        style_pred,
        speed,
        KOKORO_MAX_FRAMES,
        &|| false,
    ) {
        Some(res) => match res? {
            FrontendMergedOutcome::Ready(out) => (out.asr, out.n_frames, out.f0, out.n),
            FrontendMergedOutcome::ExceededMaxFrames(frames) => {
                return Err(SirenError::invalid_use(format!(
                    "kokoro: phoneme line exceeded max frames ({frames} > {KOKORO_MAX_FRAMES})"
                )));
            }
            FrontendMergedOutcome::Aborted => {
                return Err(SirenError::cancelled());
            }
        },
        None => {
            let bert = runner.run_bert(&tokens)?;
            let text_cnn = runner.run_text_cnn(&tokens)?;
            let pros = runner.run_prosody(&bert, &text_cnn, n_tok, style_pred, speed)?;
            let (f0, n) = runner.run_f0n(&pros.shared, pros.n_frames, style_pred)?;
            (pros.asr, pros.n_frames, f0, n)
        }
    };

    let (har, n_har) = if runner.fuses_har_in_decoder() {
        let n_har = f0.len() * KOKORO_UPS_TOTAL / KOKORO_HOP + 1;
        (Vec::new(), n_har)
    } else {
        let h = runner.run_har_source(&f0, None, seed)?;
        (h.har, h.n_har)
    };

    let audio = match runner.run_decoder_to_pcm(&asr, n_frames, &f0, &n, &har, n_har, style_dec) {
        Some(pcm_res) => pcm_res?,
        None => {
            let spec =
                runner.run_decoder_to_spec(&asr, n_frames, &f0, &n, &har, n_har, style_dec)?;
            runner.run_istft(&spec, n_har)?
        }
    };
    Ok((audio, unknown_symbols))
}

fn load_weights_and_info(
    package: &Package,
) -> SirenResult<(KokoroWeights, ModelInfo, KokoroTextFrontend)> {
    let model_file = package.find_file("model").ok_or_else(|| {
        SirenError::model_invalid("kokoro: package is missing required file 'model'")
    })?;
    let classified = classify_package_voices(package)?;
    let mut weights = KokoroWeights::load(&model_file.resolved_path)?;
    for &id in &classified.gguf_voice_ids {
        if !weights.assets.voices.contains_key(id) {
            return Err(SirenError::model_invalid(format!(
                "kokoro: package voice '{id}' is missing from model weights"
            )));
        }
    }
    for (id, table) in load_external_voices(&classified.external_voice_files)? {
        weights.assets.insert_voice(id, table)?;
    }
    let frontend = KokoroTextFrontend::load_package(package)?;
    let info = build_model_info(
        package,
        weights.assets.sample_rate as i32,
        &weights.assets,
        &frontend,
    )?;
    Ok((weights, info, frontend))
}

#[inline]
fn lock_unpoison<T>(mu: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mu.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, PartialEq, Eq)]
struct LookaheadKey {
    segment: i32,
    text_start: usize,
    text_end: usize,
    voice_id: String,
    voice_language: String,
    speed_bits: u32,
    text: String,
}

impl LookaheadKey {
    fn new(sentence: &Sentence, voice: &Voice, speed: f32) -> Self {
        Self {
            segment: sentence.segment,
            text_start: sentence.text_start,
            text_end: sentence.text_end,
            voice_id: voice.id.clone(),
            voice_language: voice.language.clone(),
            speed_bits: speed.to_bits(),
            text: sentence.text.clone(),
        }
    }

    fn matches(&self, sentence: &Sentence, voice: &Voice, speed: f32) -> bool {
        self.segment == sentence.segment
            && self.text_start == sentence.text_start
            && self.text_end == sentence.text_end
            && self.speed_bits == speed.to_bits()
            && self.voice_id == voice.id
            && self.voice_language == voice.language
            && self.text == sentence.text
    }
}

#[derive(Clone, PartialEq, Eq)]
struct NextNextKey {
    text: String,
    voice_id: String,
    speed_bits: u32,
}

impl NextNextKey {
    fn new(text: &str, voice_id: &str, speed: f32) -> Self {
        Self {
            text: text.to_string(),
            voice_id: voice_id.to_string(),
            speed_bits: speed.to_bits(),
        }
    }

    fn matches(&self, text: &str, voice_id: &str, speed: f32) -> bool {
        self.speed_bits == speed.to_bits() && self.voice_id == voice_id && self.text == text
    }
}

#[derive(Clone)]
struct NextNextHint {
    key: NextNextKey,
    speed: f32,
    skipped: bool,
}

struct PrefetchedNextNext {
    key: NextNextKey,
    language: String,
    stage: PrefetchedStage,
}

struct PhonemizedNext {
    piece: String,
    unknown_pending: usize,
    n_tok: usize,
    tokens: Vec<i32>,
    style_dec: Vec<f32>,
    style_pred: Vec<f32>,
}

enum DecodedOutput {
    Spec(Vec<f32>),
    Pcm(Vec<f32>),
}

enum PrefetchedStage {
    Phonemized(PhonemizedNext),
    BertAndTextCnn {
        base: PhonemizedNext,
        bert: Vec<f32>,
        text_cnn: Vec<f32>,
    },
    ProsodyReady {
        piece: String,
        unknown_pending: usize,
        style_dec: Vec<f32>,
        style_pred: Vec<f32>,
        pros: ProsodyOutput,
    },
    FrontendReady {
        piece: String,
        unknown_pending: usize,
        style_dec: Vec<f32>,
        pros: ProsodyOutput,
        f0: Vec<f32>,
        n: Vec<f32>,
    },
    Prepared {
        piece: String,
        unknown_pending: usize,
        prepared: Arc<PreparedPiece>,
    },
    Decoded {
        piece: String,
        unknown_pending: usize,
        prepared: Arc<PreparedPiece>,
        output: DecodedOutput,
    },
}

struct PrefetchedNext {
    key: LookaheadKey,
    stage: PrefetchedStage,
}

#[derive(Clone)]
struct NextHint {
    key: LookaheadKey,
    speed: f32,
    skipped: bool,
}

#[derive(Default)]
struct NpuLookahead {
    hint: Option<NextHint>,
    cached: Option<PrefetchedNext>,
    next_next_hint: Option<NextNextHint>,
    cached_next_next: Option<PrefetchedNextNext>,
    bg_task: Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)>,
}

/// Joins any in-flight hand-off background prefetch task outside the mutex so
/// the worker thread can acquire the lock to store its outcome without deadlock.
fn join_lookahead_bg(lookahead: &Mutex<NpuLookahead>) {
    let task = lock_unpoison(lookahead).bg_task.take();
    if let Some((_bg_cancel, h)) = task {
        let _ = h.join();
    }
}

/// Cooperatively cancels any in-flight hand-off background prefetch task before
/// joining it outside the mutex (used on clear, yield, resume, and model drop so
/// stale speculative work aborts promptly even when the old job's `Canceller`
/// was never triggered).
fn cancel_and_join_lookahead_bg(lookahead: &Mutex<NpuLookahead>) {
    let task = lock_unpoison(lookahead).bg_task.take();
    if let Some((bg_cancel, h)) = task {
        bg_cancel.store(true, Ordering::Release);
        let _ = h.join();
    }
}

fn split_into_pieces(
    frontend: &KokoroTextFrontend,
    assets: &super::weights::KokoroAssets,
    text: &str,
    language: &str,
) -> SirenResult<(Vec<String>, usize)> {
    let (phonemes, g2p_unk) = frontend.phonemize_for_language(text, language)?;
    let vocab_unk = assets.unknown_count(&phonemes);
    let unknown_pending = g2p_unk + vocab_unk;
    let pieces: Vec<String> = if has_spoken_phoneme(&phonemes) {
        let spans = split_text_by(&phonemes, |piece| {
            assets.recognized_count(piece) <= KOKORO_PIECE_MAX_PHONEMES
        });
        spans
            .into_iter()
            .map(|sp| sp.slice(&phonemes))
            .filter(|piece| assets.recognized_count(piece) > 0 && has_spoken_phoneme(piece))
            .map(ToOwned::to_owned)
            .collect()
    } else {
        Vec::new()
    };
    Ok((pieces, unknown_pending))
}

fn phonemize_single_piece_raw(
    frontend: &KokoroTextFrontend,
    assets: &super::weights::KokoroAssets,
    text: &str,
    voice_id: &str,
    language: &str,
) -> SirenResult<Option<PhonemizedNext>> {
    if !assets.voices.contains_key(voice_id) || !frontend.supports_language(language) {
        return Ok(None);
    }
    let (pieces, unknown_pending) = split_into_pieces(frontend, assets, text, language)?;
    if pieces.len() != 1 {
        return Ok(None);
    }
    let piece = pieces.into_iter().next().expect("checked len == 1");
    let (tokens, _piece_unk) = assets.tokenize_with_pads(&piece)?;
    let n_tok = tokens.len();
    let phoneme_len = n_tok - 2;
    let style_row = assets.select_style(voice_id, phoneme_len)?;
    let style_dec = style_row[..KOKORO_STYLE_DIM].to_vec();
    let style_pred = style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM].to_vec();
    Ok(Some(PhonemizedNext {
        piece,
        unknown_pending,
        n_tok,
        tokens,
        style_dec,
        style_pred,
    }))
}

fn phonemize_single_piece(
    frontend: &KokoroTextFrontend,
    assets: &super::weights::KokoroAssets,
    key: &LookaheadKey,
) -> SirenResult<Option<PhonemizedNext>> {
    phonemize_single_piece_raw(
        frontend,
        assets,
        &key.text,
        &key.voice_id,
        &key.voice_language,
    )
}

fn run_bert_timed(
    runner: &dyn KokoroStageRunner,
    tokens: &[i32],
    track: &str,
) -> SirenResult<Vec<f32>> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_bert(tokens)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_bert", track, tl0, 0.0, tokens.len());
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_bert",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            tokens.len(),
        );
    }
    Ok(out)
}

fn run_text_cnn_timed(
    runner: &dyn KokoroStageRunner,
    tokens: &[i32],
    track: &str,
) -> SirenResult<Vec<f32>> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_text_cnn(tokens)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_text_cnn", track, tl0, 0.0, tokens.len());
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_text_cnn",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            tokens.len(),
        );
    }
    Ok(out)
}

fn run_prosody_timed(
    runner: &dyn KokoroStageRunner,
    bert: &[f32],
    text_cnn: &[f32],
    n_tok: usize,
    style_pred: &[f32],
    speed: f32,
    track: &str,
) -> SirenResult<ProsodyOutput> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_prosody(bert, text_cnn, n_tok, style_pred, speed)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_prosody", track, tl0, 0.0, out.n_frames);
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_prosody",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            out.n_frames,
        );
    }
    Ok(out)
}

fn run_f0n_timed(
    runner: &dyn KokoroStageRunner,
    shared: &[f32],
    n_frames: usize,
    style_pred: &[f32],
    track: &str,
) -> SirenResult<(Vec<f32>, Vec<f32>)> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_f0n(shared, n_frames, style_pred)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_f0n", track, tl0, 0.0, n_frames);
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_f0n",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            n_frames,
        );
    }
    Ok(out)
}

fn run_frontend_merged_timed(
    runner: &dyn KokoroStageRunner,
    tokens: &[i32],
    style_pred: &[f32],
    speed: f32,
    max_frames: usize,
    track: &str,
    should_abort: &dyn Fn() -> bool,
) -> Option<SirenResult<FrontendMergedOutcome>> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let res = runner.run_frontend_merged(tokens, style_pred, speed, max_frames, should_abort)?;
    let n_frames = match &res {
        Ok(FrontendMergedOutcome::Ready(out)) => out.n_frames,
        Ok(FrontendMergedOutcome::ExceededMaxFrames(n)) => *n,
        _ => 0,
    };
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_frontend", track, tl0, 0.0, n_frames);
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_frontend",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            n_frames,
        );
    }
    Some(res)
}

fn run_har_timed(
    runner: &dyn KokoroStageRunner,
    f0: &[f32],
    track: &str,
) -> SirenResult<super::runner::HarSourceOutput> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_har_source(f0, None, KOKORO_DEFAULT_SEED)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_har", track, tl0, 0.0, out.n_har);
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_har",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            out.n_har,
        );
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_timed(
    runner: &dyn KokoroStageRunner,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
    track: &str,
) -> SirenResult<DecodedOutput> {
    let t_dec = stage_timing::is_enabled().then(Instant::now);
    let tl_dec = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = if let Some(pcm_res) =
        runner.run_decoder_to_pcm(asr, n_frames, f0, n, har, n_har, style_dec)
    {
        DecodedOutput::Pcm(pcm_res?)
    } else {
        DecodedOutput::Spec(
            runner.run_decoder_to_spec(asr, n_frames, f0, n, har, n_har, style_dec)?,
        )
    };
    if let Some(t0) = tl_dec {
        stage_timing::record_span("stage_decoder", track, t0, 0.0, n_frames);
    }
    if let Some(t0) = t_dec {
        stage_timing::record(
            "stage_decoder",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            n_frames,
        );
    }
    Ok(out)
}

fn run_istft_timed(
    runner: &dyn KokoroStageRunner,
    spec: &[f32],
    n_har: usize,
    track: &str,
) -> SirenResult<Vec<f32>> {
    let t0 = stage_timing::is_enabled().then(Instant::now);
    let tl0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
    let out = runner.run_istft(spec, n_har)?;
    if let Some(tl0) = tl0 {
        stage_timing::record_span("stage_istft", track, tl0, 0.0, out.len());
    }
    if let Some(t0) = t0 {
        stage_timing::record(
            "stage_istft",
            t0.elapsed().as_secs_f64() * 1000.0,
            0.0,
            out.len(),
        );
    }
    Ok(out)
}

#[inline]
fn record_audio_emit(samples: usize) {
    if stage_timing::is_timeline_enabled() {
        let t = stage_timing::timeline_now_ms();
        stage_timing::record_timeline(&stage_timing::TimelineSpan {
            label: "audio_emit",
            track: "cpu_main",
            t0_ms: t,
            t1_ms: t,
            hw_ms: 0.0,
            count: samples,
        });
    }
}

fn advance_next_to_bert_tcnn(
    frontend: &KokoroTextFrontend,
    runner: &dyn KokoroStageRunner,
    hint: &NextHint,
    stage: Option<PrefetchedStage>,
    track: &str,
) -> Option<PrefetchedStage> {
    let base = match stage {
        None => phonemize_single_piece(frontend, runner.assets(), &hint.key).ok()??,
        Some(PrefetchedStage::Phonemized(ph)) => ph,
        Some(other) => return Some(other),
    };
    let bert = run_bert_timed(runner, &base.tokens, track).ok()?;
    let text_cnn = run_text_cnn_timed(runner, &base.tokens, track).ok()?;
    Some(PrefetchedStage::BertAndTextCnn {
        base,
        bert,
        text_cnn,
    })
}

#[derive(Clone, Default)]
struct CancelSignal {
    canceller: Option<Arc<Canceller>>,
    job: i64,
}

impl CancelSignal {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.canceller
            .as_ref()
            .is_some_and(|c| c.is_cancelled(self.job))
    }
}

enum AdvanceOutcome {
    Advanced(PrefetchedStage),
    Cancelled(Option<PrefetchedStage>),
    Failed,
}

fn advance_bert_tcnn_to_prosody_abortable(
    runner: &dyn KokoroStageRunner,
    hint: &NextHint,
    base: PhonemizedNext,
    bert: Vec<f32>,
    text_cnn: Vec<f32>,
    track: &str,
    should_abort: &dyn Fn() -> bool,
) -> AdvanceOutcome {
    if should_abort() {
        return AdvanceOutcome::Cancelled(Some(PrefetchedStage::BertAndTextCnn {
            base,
            bert,
            text_cnn,
        }));
    }
    let Ok(pros) = run_prosody_timed(
        runner,
        &bert,
        &text_cnn,
        base.n_tok,
        &base.style_pred,
        hint.speed,
        track,
    ) else {
        return AdvanceOutcome::Failed;
    };
    if pros.n_frames > KOKORO_PIECE_MAX_FRAMES {
        return AdvanceOutcome::Failed;
    }
    AdvanceOutcome::Advanced(PrefetchedStage::ProsodyReady {
        piece: base.piece,
        unknown_pending: base.unknown_pending,
        style_dec: base.style_dec,
        style_pred: base.style_pred,
        pros,
    })
}

fn advance_prosody_to_frontend_abortable(
    runner: &dyn KokoroStageRunner,
    piece: String,
    unknown_pending: usize,
    style_dec: Vec<f32>,
    style_pred: Vec<f32>,
    pros: ProsodyOutput,
    track: &str,
    should_abort: &dyn Fn() -> bool,
) -> AdvanceOutcome {
    if should_abort() {
        return AdvanceOutcome::Cancelled(Some(PrefetchedStage::ProsodyReady {
            piece,
            unknown_pending,
            style_dec,
            style_pred,
            pros,
        }));
    }
    let Ok((f0, n)) = run_f0n_timed(runner, &pros.shared, pros.n_frames, &style_pred, track) else {
        return AdvanceOutcome::Failed;
    };
    AdvanceOutcome::Advanced(PrefetchedStage::FrontendReady {
        piece,
        unknown_pending,
        style_dec,
        pros,
        f0,
        n,
    })
}

fn advance_next_to_frontend(
    frontend: &KokoroTextFrontend,
    runner: &dyn KokoroStageRunner,
    hint: &NextHint,
    stage: Option<PrefetchedStage>,
    track: &str,
    should_abort: &dyn Fn() -> bool,
) -> AdvanceOutcome {
    let (piece, unknown_pending, style_dec, style_pred, pros) = match stage {
        Some(PrefetchedStage::ProsodyReady {
            piece,
            unknown_pending,
            style_dec,
            style_pred,
            pros,
        }) => (piece, unknown_pending, style_dec, style_pred, pros),
        Some(
            s @ (PrefetchedStage::FrontendReady { .. }
            | PrefetchedStage::Prepared { .. }
            | PrefetchedStage::Decoded { .. }),
        ) => {
            return AdvanceOutcome::Advanced(s);
        }
        other => {
            let (base, bert, text_cnn) = match other {
                None | Some(PrefetchedStage::Phonemized(_)) => {
                    let ph = match other {
                        None => {
                            if should_abort() {
                                return AdvanceOutcome::Cancelled(None);
                            }
                            let Ok(Some(ph)) =
                                phonemize_single_piece(frontend, runner.assets(), &hint.key)
                            else {
                                return AdvanceOutcome::Failed;
                            };
                            ph
                        }
                        Some(PrefetchedStage::Phonemized(ph)) => ph,
                        _ => unreachable!(),
                    };
                    if should_abort() {
                        return AdvanceOutcome::Cancelled(Some(PrefetchedStage::Phonemized(ph)));
                    }
                    if let Some(merged_res) = run_frontend_merged_timed(
                        runner,
                        &ph.tokens,
                        &ph.style_pred,
                        hint.speed,
                        KOKORO_PIECE_MAX_FRAMES,
                        track,
                        should_abort,
                    ) {
                        return match merged_res {
                            Ok(FrontendMergedOutcome::Ready(out)) => {
                                AdvanceOutcome::Advanced(PrefetchedStage::FrontendReady {
                                    piece: ph.piece,
                                    unknown_pending: ph.unknown_pending,
                                    style_dec: ph.style_dec,
                                    pros: ProsodyOutput {
                                        durations: out.durations,
                                        n_frames: out.n_frames,
                                        shared: Vec::new(),
                                        asr: out.asr,
                                    },
                                    f0: out.f0,
                                    n: out.n,
                                })
                            }
                            Ok(FrontendMergedOutcome::Aborted) => {
                                AdvanceOutcome::Cancelled(Some(PrefetchedStage::Phonemized(ph)))
                            }
                            Ok(FrontendMergedOutcome::ExceededMaxFrames(_)) | Err(_) => {
                                AdvanceOutcome::Failed
                            }
                        };
                    }
                    let Ok(bert) = run_bert_timed(runner, &ph.tokens, track) else {
                        return AdvanceOutcome::Failed;
                    };
                    if should_abort() {
                        return AdvanceOutcome::Cancelled(Some(PrefetchedStage::Phonemized(ph)));
                    }
                    let Ok(text_cnn) = run_text_cnn_timed(runner, &ph.tokens, track) else {
                        return AdvanceOutcome::Failed;
                    };
                    (ph, bert, text_cnn)
                }
                Some(PrefetchedStage::BertAndTextCnn {
                    base,
                    bert,
                    text_cnn,
                }) => (base, bert, text_cnn),
                _ => unreachable!("handled above"),
            };
            match advance_bert_tcnn_to_prosody_abortable(
                runner,
                hint,
                base,
                bert,
                text_cnn,
                track,
                should_abort,
            ) {
                AdvanceOutcome::Advanced(PrefetchedStage::ProsodyReady {
                    piece,
                    unknown_pending,
                    style_dec,
                    style_pred,
                    pros,
                }) => (piece, unknown_pending, style_dec, style_pred, pros),
                AdvanceOutcome::Cancelled(restore) => return AdvanceOutcome::Cancelled(restore),
                AdvanceOutcome::Failed => return AdvanceOutcome::Failed,
                _ => unreachable!("advance_bert_tcnn_to_prosody_abortable returns ProsodyReady"),
            }
        }
    };
    advance_prosody_to_frontend_abortable(
        runner,
        piece,
        unknown_pending,
        style_dec,
        style_pred,
        pros,
        track,
        should_abort,
    )
}

fn advance_next_next_to_frontend(
    frontend: &KokoroTextFrontend,
    runner: &dyn KokoroStageRunner,
    hint: &NextNextHint,
    language: &str,
    track: &str,
    should_abort: &dyn Fn() -> bool,
) -> AdvanceOutcome {
    if should_abort() {
        return AdvanceOutcome::Cancelled(None);
    }
    let Ok(Some(base)) = phonemize_single_piece_raw(
        frontend,
        runner.assets(),
        &hint.key.text,
        &hint.key.voice_id,
        language,
    ) else {
        return AdvanceOutcome::Failed;
    };
    if should_abort() {
        return AdvanceOutcome::Cancelled(None);
    }
    if let Some(merged_res) = run_frontend_merged_timed(
        runner,
        &base.tokens,
        &base.style_pred,
        hint.speed,
        KOKORO_PIECE_MAX_FRAMES,
        track,
        should_abort,
    ) {
        return match merged_res {
            Ok(FrontendMergedOutcome::Ready(out)) => {
                AdvanceOutcome::Advanced(PrefetchedStage::FrontendReady {
                    piece: base.piece,
                    unknown_pending: base.unknown_pending,
                    style_dec: base.style_dec,
                    pros: ProsodyOutput {
                        durations: out.durations,
                        n_frames: out.n_frames,
                        shared: Vec::new(),
                        asr: out.asr,
                    },
                    f0: out.f0,
                    n: out.n,
                })
            }
            Ok(FrontendMergedOutcome::Aborted) => AdvanceOutcome::Cancelled(None),
            Ok(FrontendMergedOutcome::ExceededMaxFrames(_)) | Err(_) => AdvanceOutcome::Failed,
        };
    }
    let Ok(bert) = run_bert_timed(runner, &base.tokens, track) else {
        return AdvanceOutcome::Failed;
    };
    if should_abort() {
        return AdvanceOutcome::Cancelled(None);
    }
    let Ok(text_cnn) = run_text_cnn_timed(runner, &base.tokens, track) else {
        return AdvanceOutcome::Failed;
    };
    if should_abort() {
        return AdvanceOutcome::Cancelled(None);
    }
    let Ok(pros) = run_prosody_timed(
        runner,
        &bert,
        &text_cnn,
        base.n_tok,
        &base.style_pred,
        hint.speed,
        track,
    ) else {
        return AdvanceOutcome::Failed;
    };
    if pros.n_frames > KOKORO_PIECE_MAX_FRAMES {
        return AdvanceOutcome::Failed;
    }
    if should_abort() {
        return AdvanceOutcome::Cancelled(None);
    }
    advance_prosody_to_frontend_abortable(
        runner,
        base.piece,
        base.unknown_pending,
        base.style_dec,
        base.style_pred,
        pros,
        track,
        should_abort,
    )
}

fn store_lookahead_outcome(
    lookahead: &Mutex<NpuLookahead>,
    hint_key: &LookaheadKey,
    outcome: AdvanceOutcome,
) {
    match outcome {
        AdvanceOutcome::Advanced(stage) => {
            store_lookahead_result(lookahead, hint_key, Some(stage));
        }
        AdvanceOutcome::Cancelled(Some(restore)) => {
            store_lookahead_result(lookahead, hint_key, Some(restore));
        }
        AdvanceOutcome::Cancelled(None) => {
            // Do not mark hint.skipped = true on cancellation.
        }
        AdvanceOutcome::Failed => {
            store_lookahead_result(lookahead, hint_key, None);
        }
    }
}

fn store_next_next_outcome(
    lookahead: &Mutex<NpuLookahead>,
    hint_key: &NextNextKey,
    language: &str,
    outcome: AdvanceOutcome,
) {
    match outcome {
        AdvanceOutcome::Advanced(stage) => {
            store_next_next_result(lookahead, hint_key, language, Some(stage));
        }
        AdvanceOutcome::Cancelled(_) => {
            // Do not mark next_next_hint.skipped = true or pollute cached_next_next on cancellation.
        }
        AdvanceOutcome::Failed => {
            store_next_next_result(lookahead, hint_key, language, None);
        }
    }
}

fn store_lookahead_result(
    lookahead: &Mutex<NpuLookahead>,
    hint_key: &LookaheadKey,
    stage: Option<PrefetchedStage>,
) {
    let mut la = lock_unpoison(lookahead);
    let matches_hint = la.hint.as_ref().is_some_and(|h| &h.key == hint_key);
    if !matches_hint {
        return;
    }
    match stage {
        Some(stage) => {
            la.cached = Some(PrefetchedNext {
                key: hint_key.clone(),
                stage,
            });
        }
        None => {
            la.cached = None;
            if let Some(h) = la.hint.as_mut() {
                h.skipped = true;
            }
        }
    }
}

fn store_next_next_result(
    lookahead: &Mutex<NpuLookahead>,
    hint_key: &NextNextKey,
    language: &str,
    stage: Option<PrefetchedStage>,
) {
    let mut la = lock_unpoison(lookahead);
    let matches_hint = la
        .next_next_hint
        .as_ref()
        .is_some_and(|h| &h.key == hint_key);
    if !matches_hint {
        return;
    }
    match stage {
        Some(stage) => {
            la.cached_next_next = Some(PrefetchedNextNext {
                key: hint_key.clone(),
                language: language.to_string(),
                stage,
            });
        }
        None => {
            la.cached_next_next = None;
            if let Some(h) = la.next_next_hint.as_mut() {
                h.skipped = true;
            }
        }
    }
}

/// Kokoro [`Model`] backed by any [`KokoroStageRunner`] and a [`KokoroTextFrontend`].
pub struct KokoroEngineModel {
    info: ModelInfo,
    runner: Arc<dyn KokoroStageRunner>,
    frontend: KokoroTextFrontend,
    opening: KokoroOpeningConfig,
    npu_depth2: bool,
    lookahead: Arc<Mutex<NpuLookahead>>,
    cancel_signal: CancelSignal,
    in_speak: bool,
    active_speeches: Arc<AtomicUsize>,
}

impl KokoroEngineModel {
    pub fn new(
        info: ModelInfo,
        runner: Arc<dyn KokoroStageRunner>,
        frontend: KokoroTextFrontend,
    ) -> Self {
        Self {
            info,
            runner,
            frontend,
            opening: KokoroOpeningConfig::default(),
            npu_depth2: true,
            lookahead: Arc::new(Mutex::new(NpuLookahead::default())),
            cancel_signal: CancelSignal::default(),
            in_speak: false,
            active_speeches: Arc::new(AtomicUsize::new(0)),
        }
    }

    #[inline]
    fn is_mid_speech(&self) -> bool {
        self.in_speak || self.active_speeches.load(Ordering::Acquire) > 0
    }

    fn new_speech_guard(&self) -> ActiveSpeechGuard {
        self.active_speeches.fetch_add(1, Ordering::AcqRel);
        ActiveSpeechGuard(Arc::clone(&self.active_speeches))
    }

    /// Configures short-opening overlapped decoding for this model.
    pub fn with_opening(mut self, opening: KokoroOpeningConfig) -> Self {
        self.opening = opening;
        self
    }

    /// Enables or disables depth-2 non-blocking overlap and short-first guards on `Route::Npu`.
    ///
    /// Defaults to `true`. Setting `false` reverts `Route::Npu` to the v1 blocking overlap path.
    pub fn with_npu_depth2(mut self, enabled: bool) -> Self {
        self.npu_depth2 = enabled;
        self
    }

    #[inline]
    fn uses_depth2_overlap(&self) -> bool {
        match self.runner.route() {
            Route::Gpu => true,
            Route::Npu => self.npu_depth2,
            _ => false,
        }
    }

    #[inline]
    fn is_lookahead_enabled(&self) -> bool {
        matches!(self.runner.route(), Route::Npu | Route::Gpu) && !self.opening.enabled
    }

    fn validate_request(&self, voice: &Voice, speed: f32) -> SirenResult<()> {
        self.info.validate_speed(speed)?;
        if !self.runner.assets().voices.contains_key(&voice.id) {
            return Err(SirenError::invalid_use(format!(
                "kokoro: unknown voice '{}'",
                voice.id
            )));
        }
        if !self.frontend.supports_language(&voice.language) {
            return Err(SirenError::invalid_use(format!(
                "kokoro: phoneme files for language '{}' were not supplied",
                voice.language
            )));
        }
        Ok(())
    }
}

impl Drop for KokoroEngineModel {
    fn drop(&mut self) {
        cancel_and_join_lookahead_bg(&self.lookahead);
    }
}

impl Model for KokoroEngineModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn speed_test_text(&self) -> &str {
        let lang = self
            .info
            .find_voice(&self.info.default_voice)
            .and_then(|v| Language::from_bcp47(&v.language));
        match lang {
            Some(Language::Es) => "El zorro marrón salta rápido.",
            Some(Language::EnUs | Language::EnGb) | None => KOKORO_SPEED_TEST_TEXT,
        }
    }

    fn set_next_sentence(&mut self, sentence: Option<&Sentence>, voice: &Voice, speed: f32) {
        if !self.is_lookahead_enabled() {
            return;
        }
        join_lookahead_bg(&self.lookahead);
        let mut la = lock_unpoison(&self.lookahead);
        la.hint = sentence.map(|s| NextHint {
            key: LookaheadKey::new(s, voice, speed),
            speed,
            skipped: false,
        });
        la.next_next_hint = None;
        if sentence.is_none() {
            la.cached_next_next = None;
        }
        // Keep `la.cached` and `la.cached_next_next` intact because `la.cached` may
        // match the sentence about to be started and `la.cached_next_next` may match
        // the new `la.hint`; `start()` consumes the first and promotes the second.
    }

    fn set_next_next_sentence(&mut self, text: Option<&str>, voice_id: &str, speed: f32) {
        if !self.is_lookahead_enabled() || !self.uses_depth2_overlap() {
            return;
        }
        join_lookahead_bg(&self.lookahead);
        let mut la = lock_unpoison(&self.lookahead);
        la.next_next_hint = text.map(|t| NextNextHint {
            key: NextNextKey::new(t, voice_id, speed),
            speed,
            skipped: false,
        });
        // Keep `la.cached_next_next` intact so `start()` can promote it to `la.cached`
        // if it matches `la.hint` (drop on mismatch happens in `start()`).
    }

    fn clear_lookahead(&mut self) {
        cancel_and_join_lookahead_bg(&self.lookahead);
        if !self.is_lookahead_enabled() {
            return;
        }
        let mut la = lock_unpoison(&self.lookahead);
        la.hint = None;
        la.cached = None;
        la.next_next_hint = None;
        la.cached_next_next = None;
    }

    fn set_cancel_signal(&mut self, canceller: Option<Arc<Canceller>>, job: i64) {
        let check: Option<Arc<dyn Fn() -> bool + Send + Sync>> = canceller.as_ref().map(|c| {
            let c = Arc::clone(c);
            let f: Arc<dyn Fn() -> bool + Send + Sync> = Arc::new(move || c.is_cancelled(job));
            f
        });
        self.runner.set_cancel_check(check);
        self.cancel_signal = CancelSignal { canceller, job };
    }

    fn set_waiting_hook(&mut self, hook: Option<HardwareWaitHook>) {
        self.runner.set_waiting_hook(hook);
    }

    fn set_npu_wait_limit(&mut self, limit: Duration) {
        self.runner.set_npu_wait_limit(limit);
    }

    fn set_pronunciation_rules(&mut self, enabled: bool) {
        if self.frontend.context_rules() != enabled {
            self.frontend.set_context_rules(enabled);
            self.clear_lookahead();
        }
    }

    fn on_yield(&mut self) -> SirenResult<()> {
        self.cancel_signal = CancelSignal::default();
        self.runner.set_cancel_check(None);
        cancel_and_join_lookahead_bg(&self.lookahead);
        if self.is_lookahead_enabled() {
            let mut la = lock_unpoison(&self.lookahead);
            la.hint = None;
            la.cached = None;
            la.next_next_hint = None;
            la.cached_next_next = None;
        }
        self.runner.on_yield()
    }

    fn on_yield_with_timeout(&mut self, max_wait: std::time::Duration) -> SirenResult<()> {
        self.cancel_signal = CancelSignal::default();
        self.runner.set_cancel_check(None);
        cancel_and_join_lookahead_bg(&self.lookahead);
        if self.is_lookahead_enabled() {
            let mut la = lock_unpoison(&self.lookahead);
            la.hint = None;
            la.cached = None;
            la.next_next_hint = None;
            la.cached_next_next = None;
        }
        self.runner.on_yield_with_timeout(max_wait)
    }

    fn on_resume(&mut self) -> SirenResult<()> {
        if self.is_mid_speech() {
            self.runner.on_resume()
        } else {
            self.runner.on_idle_resume()
        }
    }

    fn on_clear_yield_idle(&mut self) {
        self.runner.on_clear_yield_idle();
    }

    fn on_speak_start(&mut self) -> SirenResult<()> {
        self.on_speak_start_with_wait(None)
    }

    fn on_speak_start_with_wait(&mut self, max_wait: Option<Duration>) -> SirenResult<()> {
        self.on_speak_start_with_options(max_wait, true)
    }

    fn on_speak_start_with_options(
        &mut self,
        max_wait: Option<Duration>,
        allow_rule8_increment: bool,
    ) -> SirenResult<()> {
        self.in_speak = true;
        match self
            .runner
            .on_speak_start_with_options(max_wait, allow_rule8_increment)
        {
            Ok(()) => Ok(()),
            Err(err) => {
                self.in_speak = false;
                Err(err)
            }
        }
    }

    fn on_speak_end(&mut self) {
        self.in_speak = false;
        self.runner.on_speak_end();
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        self.validate_request(voice, speed)?;

        let cached_stage = if self.is_lookahead_enabled() {
            join_lookahead_bg(&self.lookahead);
            let mut la = lock_unpoison(&self.lookahead);
            let cur = match la.cached.take() {
                Some(entry) if entry.key.matches(sentence, voice, speed) => Some(entry.stage),
                _ => None,
            };
            // Promote depth-2 prefetch into `la.cached` when it matches the new `la.hint`.
            if let Some(nn) = la.cached_next_next.take()
                && let Some(ref hint) = la.hint
                && nn
                    .key
                    .matches(&hint.key.text, &hint.key.voice_id, hint.speed)
                && nn.language == hint.key.voice_language
            {
                la.cached = Some(PrefetchedNext {
                    key: hint.key.clone(),
                    stage: nn.stage,
                });
            }
            cur
        } else {
            None
        };

        let lookahead = self
            .is_lookahead_enabled()
            .then(|| Arc::clone(&self.lookahead));

        if let Some(PrefetchedStage::Decoded {
            piece,
            unknown_pending,
            prepared,
            output,
        }) = cached_stage
        {
            return Ok(Box::new(KokoroSpeech {
                runner: Arc::clone(&self.runner),
                frontend: self.frontend.clone(),
                sentence: sentence.clone(),
                voice: voice.clone(),
                speed,
                opening: self.opening,
                npu_depth2: self.npu_depth2,
                lookahead,
                cancel_signal: self.cancel_signal.clone(),
                prefetched_current: None,
                prefetched_decoded: Some(output),
                state: KokoroProgressState {
                    pieces: vec![piece],
                    piece_idx: 0,
                    unknown_pending,
                    prepared: Some(prepared),
                    opening_join: None,
                    samples_delivered: 0,
                },
                prepare_step: None,
                decode_step: None,
                _active_guard: self.new_speech_guard(),
            }));
        }

        if let Some(PrefetchedStage::Prepared {
            piece,
            unknown_pending,
            prepared,
        }) = cached_stage
        {
            return Ok(Box::new(KokoroSpeech {
                runner: Arc::clone(&self.runner),
                frontend: self.frontend.clone(),
                sentence: sentence.clone(),
                voice: voice.clone(),
                speed,
                opening: self.opening,
                npu_depth2: self.npu_depth2,
                lookahead,
                cancel_signal: self.cancel_signal.clone(),
                prefetched_current: None,
                prefetched_decoded: None,
                state: KokoroProgressState {
                    pieces: vec![piece],
                    piece_idx: 0,
                    unknown_pending,
                    prepared: Some(prepared),
                    opening_join: None,
                    samples_delivered: 0,
                },
                prepare_step: None,
                decode_step: None,
                _active_guard: self.new_speech_guard(),
            }));
        }

        let (pieces, unknown_pending, prefetched_current) = match cached_stage {
            Some(PrefetchedStage::Phonemized(ph)) => {
                let piece = ph.piece.clone();
                let unk = ph.unknown_pending;
                (vec![piece], unk, Some(PrefetchedStage::Phonemized(ph)))
            }
            Some(PrefetchedStage::BertAndTextCnn {
                base,
                bert,
                text_cnn,
            }) => {
                let piece = base.piece.clone();
                let unk = base.unknown_pending;
                (
                    vec![piece],
                    unk,
                    Some(PrefetchedStage::BertAndTextCnn {
                        base,
                        bert,
                        text_cnn,
                    }),
                )
            }
            Some(PrefetchedStage::ProsodyReady {
                piece,
                unknown_pending,
                style_dec,
                style_pred,
                pros,
            }) => {
                let p = piece.clone();
                (
                    vec![p],
                    unknown_pending,
                    Some(PrefetchedStage::ProsodyReady {
                        piece,
                        unknown_pending,
                        style_dec,
                        style_pred,
                        pros,
                    }),
                )
            }
            Some(PrefetchedStage::FrontendReady {
                piece,
                unknown_pending,
                style_dec,
                pros,
                f0,
                n,
            }) => {
                let p = piece.clone();
                (
                    vec![p],
                    unknown_pending,
                    Some(PrefetchedStage::FrontendReady {
                        piece,
                        unknown_pending,
                        style_dec,
                        pros,
                        f0,
                        n,
                    }),
                )
            }
            _ => {
                let assets = self.runner.assets();
                let (pieces, unknown_pending) =
                    split_into_pieces(&self.frontend, assets, &sentence.text, &voice.language)?;
                (pieces, unknown_pending, None)
            }
        };

        Ok(Box::new(KokoroSpeech {
            runner: Arc::clone(&self.runner),
            frontend: self.frontend.clone(),
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            opening: self.opening,
            npu_depth2: self.npu_depth2,
            lookahead,
            cancel_signal: self.cancel_signal.clone(),
            prefetched_current,
            prefetched_decoded: None,
            state: KokoroProgressState {
                pieces,
                piece_idx: 0,
                unknown_pending,
                prepared: None,
                opening_join: None,
                samples_delivered: 0,
            },
            prepare_step: None,
            decode_step: None,
            _active_guard: self.new_speech_guard(),
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        if progress.family_id != "kokoro" {
            return Err(SirenError::invalid_use(format!(
                "kokoro: cannot resume progress from family '{}'",
                progress.family_id
            )));
        }
        self.clear_lookahead();
        self.validate_request(&progress.voice, progress.speed)?;
        match progress.state_as::<KokoroProgressState>() {
            Some(saved) => Ok(Box::new(KokoroSpeech {
                runner: Arc::clone(&self.runner),
                frontend: self.frontend.clone(),
                sentence: progress.sentence.clone(),
                voice: progress.voice.clone(),
                speed: progress.speed,
                opening: self.opening,
                npu_depth2: self.npu_depth2,
                lookahead: None,
                cancel_signal: self.cancel_signal.clone(),
                prefetched_current: None,
                prefetched_decoded: None,
                state: saved.clone(),
                prepare_step: None,
                decode_step: None,
                _active_guard: self.new_speech_guard(),
            })),
            None => {
                if progress.samples_delivered > 0 {
                    return Err(SirenError::invalid_use(
                        "kokoro: cannot resume mid-sentence without progress state",
                    ));
                }
                self.start(&progress.sentence, &progress.voice, progress.speed)
            }
        }
    }
}

/// Processor-independent intermediate outputs saved after Phase A (prepare).
///
/// If a route fails during Phase B (decode), a fallback route decodes straight
/// from this snapshot without re-running BERT, prosody, F0/N, or harmonic source.
pub struct PreparedPiece {
    pub n_frames: usize,
    pub asr: Vec<f32>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
    pub har: Vec<f32>,
    pub n_har: usize,
    pub style_dec: Vec<f32>,
}

/// Processor-independent join state saved after emitting the opening pass so
/// any resumed route finishes the remainder from the join without re-running prepare.
#[derive(Clone)]
pub struct OpeningJoinState {
    pub cut_frame: usize,
    pub context_frames: usize,
    pub tail: Arc<[f32]>,
}

/// Processor-independent progress state snapshotted into [`Progress`].
#[derive(Clone)]
pub struct KokoroProgressState {
    pub pieces: Vec<String>,
    pub piece_idx: usize,
    pub unknown_pending: usize,
    pub prepared: Option<Arc<PreparedPiece>>,
    pub opening_join: Option<OpeningJoinState>,
    pub samples_delivered: i64,
}

struct PreparedSlice<'a> {
    n_frames: usize,
    asr: &'a [f32],
    f0: &'a [f32],
    n: &'a [f32],
    har: &'a [f32],
    n_har: usize,
}

impl<'a> PreparedSlice<'a> {
    fn whole(prep: &'a PreparedPiece) -> Self {
        Self {
            n_frames: prep.n_frames,
            asr: &prep.asr,
            f0: &prep.f0,
            n: &prep.n,
            har: &prep.har,
            n_har: prep.n_har,
        }
    }

    fn range(prep: &'a PreparedPiece, frame_start: usize, frame_end: usize) -> SirenResult<Self> {
        if frame_start >= frame_end || frame_end > prep.n_frames {
            return Err(SirenError::internal(format!(
                "kokoro: invalid frame slice [{frame_start}..{frame_end}) for {} frames",
                prep.n_frames
            )));
        }
        let m = frame_end - frame_start;
        let asr_start = frame_start
            .checked_mul(KOKORO_HIDDEN_DIM)
            .ok_or_else(|| SirenError::internal("kokoro: asr slice offset overflow"))?;
        let asr_end = frame_end
            .checked_mul(KOKORO_HIDDEN_DIM)
            .ok_or_else(|| SirenError::internal("kokoro: asr slice end overflow"))?;
        let f0_start = frame_start
            .checked_mul(2)
            .ok_or_else(|| SirenError::internal("kokoro: f0 slice offset overflow"))?;
        let f0_end = frame_end
            .checked_mul(2)
            .ok_or_else(|| SirenError::internal("kokoro: f0 slice end overflow"))?;
        let har_start = frame_start
            .checked_mul(KOKORO_HAR_PER_FRAME)
            .ok_or_else(|| SirenError::internal("kokoro: har slice offset overflow"))?;
        let n_har = m
            .checked_mul(KOKORO_HAR_PER_FRAME)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| SirenError::internal("kokoro: har slice length overflow"))?;
        let har_end = har_start
            .checked_add(n_har)
            .ok_or_else(|| SirenError::internal("kokoro: har slice end overflow"))?;
        let har_flat_start = har_start
            .checked_mul(KOKORO_STFT_CHANNELS)
            .ok_or_else(|| SirenError::internal("kokoro: har flat offset overflow"))?;
        let har_flat_end = har_end
            .checked_mul(KOKORO_STFT_CHANNELS)
            .ok_or_else(|| SirenError::internal("kokoro: har flat end overflow"))?;

        if asr_end > prep.asr.len()
            || f0_end > prep.f0.len()
            || f0_end > prep.n.len()
            || har_end > prep.n_har
            || har_flat_end > prep.har.len()
        {
            return Err(SirenError::internal(format!(
                "kokoro: prepared piece buffers too small for frame slice [{frame_start}..{frame_end})"
            )));
        }

        Ok(Self {
            n_frames: m,
            asr: &prep.asr[asr_start..asr_end],
            f0: &prep.f0[f0_start..f0_end],
            n: &prep.n[f0_start..f0_end],
            har: &prep.har[har_flat_start..har_flat_end],
            n_har,
        })
    }
}

#[derive(Clone, Copy)]
enum DecodeMode {
    Whole,
    OpeningPass {
        cut_frame: usize,
        context_frames: usize,
        crossfade_samples: usize,
    },
    RestPass {
        context_frames: usize,
    },
}

struct CpuPrepareState {
    n_tok: usize,
    style_dec: Vec<f32>,
    style_pred: Vec<f32>,
    phase: CpuPreparePhase,
}

enum CpuPreparePhase {
    TextAndProsody { tokens: Vec<i32>, bert: Vec<f32> },
    F0nAndHar { pros: ProsodyOutput },
}

struct ActiveDecode {
    session: Box<dyn KokoroDecodeSession>,
    mode: DecodeMode,
    n_frames: usize,
    n_har: usize,
    wall_ms: f64,
}

struct ActiveSpeechGuard(Arc<AtomicUsize>);

impl Drop for ActiveSpeechGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct KokoroSpeech {
    runner: Arc<dyn KokoroStageRunner>,
    frontend: KokoroTextFrontend,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    opening: KokoroOpeningConfig,
    npu_depth2: bool,
    lookahead: Option<Arc<Mutex<NpuLookahead>>>,
    cancel_signal: CancelSignal,
    prefetched_current: Option<PrefetchedStage>,
    prefetched_decoded: Option<DecodedOutput>,
    state: KokoroProgressState,
    prepare_step: Option<CpuPrepareState>,
    decode_step: Option<ActiveDecode>,
    _active_guard: ActiveSpeechGuard,
}

impl KokoroSpeech {
    #[inline]
    fn is_cancelled_or_aborted(&self) -> bool {
        self.runner.is_aborted() || self.cancel_signal.is_cancelled()
    }

    #[inline]
    fn uses_depth2_overlap(&self) -> bool {
        match self.runner.route() {
            Route::Gpu => true,
            Route::Npu => self.npu_depth2,
            _ => false,
        }
    }

    #[inline]
    fn can_overlap_lookahead(&self) -> bool {
        self.lookahead.is_some()
            && !self.opening.enabled
            && matches!(self.runner.route(), Route::Npu | Route::Gpu)
            && self.state.piece_idx.saturating_add(1) == self.state.pieces.len()
    }

    fn plan_decode<'a>(
        &self,
        prep: &'a PreparedPiece,
    ) -> SirenResult<(DecodeMode, PreparedSlice<'a>)> {
        if let Some(ref join) = self.state.opening_join {
            let start = join
                .cut_frame
                .checked_sub(join.context_frames)
                .ok_or_else(|| SirenError::internal("kokoro: opening join start underflow"))?;
            let slice = PreparedSlice::range(prep, start, prep.n_frames)?;
            return Ok((
                DecodeMode::RestPass {
                    context_frames: join.context_frames,
                },
                slice,
            ));
        }

        if self.opening.should_split(prep.n_frames) {
            let cut_frame = self.opening.opening_frames;
            let context_frames = self.opening.context_frames;
            let end = cut_frame
                .checked_add(context_frames)
                .ok_or_else(|| SirenError::internal("kokoro: opening pass end overflow"))?;
            let slice = PreparedSlice::range(prep, 0, end)?;
            return Ok((
                DecodeMode::OpeningPass {
                    cut_frame,
                    context_frames,
                    crossfade_samples: self.opening.crossfade_samples,
                },
                slice,
            ));
        }

        Ok((DecodeMode::Whole, PreparedSlice::whole(prep)))
    }

    fn finish_decoded_piece(
        &mut self,
        decoded: DecodedOutput,
        n_har: usize,
        mode: DecodeMode,
        sink: &mut dyn AudioSink,
    ) -> SirenResult<Step> {
        let audio = match decoded {
            DecodedOutput::Pcm(pcm) => pcm,
            DecodedOutput::Spec(spec) => {
                let uses_depth2_whole_overlap = self.uses_depth2_overlap()
                    && matches!(mode, DecodeMode::Whole)
                    && self.can_overlap_lookahead();
                if uses_depth2_whole_overlap {
                    return self.finish_decoded_piece_async_overlap(&spec, n_har, sink);
                }
                self.run_istft_with_overlap(&spec, n_har)?
            }
        };

        match mode {
            DecodeMode::Whole => {
                let pcm: Vec<i16> = audio.iter().map(|&s| float_to_pcm16(s)).collect();
                sink.emit(&pcm);
                record_audio_emit(pcm.len());
                self.state.prepared = None;
                self.state.opening_join = None;
                self.state.samples_delivered = self
                    .state
                    .samples_delivered
                    .saturating_add(pcm.len() as i64);
                self.state.piece_idx += 1;
                let unk = std::mem::take(&mut self.state.unknown_pending) as i32;
                if self.state.piece_idx >= self.state.pieces.len() {
                    Ok(Step::done(unk))
                } else {
                    Ok(Step::more(unk))
                }
            }
            DecodeMode::OpeningPass {
                cut_frame,
                context_frames,
                crossfade_samples,
            } => {
                let cut_sample = cut_frame
                    .checked_mul(KOKORO_SAMPLES_PER_FRAME)
                    .ok_or_else(|| SirenError::internal("kokoro: opening cut sample overflow"))?;
                let max_fade = context_frames
                    .saturating_mul(2)
                    .saturating_mul(KOKORO_SAMPLES_PER_FRAME)
                    .min(cut_sample.saturating_mul(2));
                let fade = crossfade_samples.min(max_fade);
                let half_left = fade / 2;
                let half_right = fade - half_left;
                let emit_end = cut_sample
                    .checked_sub(half_left)
                    .ok_or_else(|| SirenError::internal("kokoro: opening emit end underflow"))?;
                let tail_end = cut_sample
                    .checked_add(half_right)
                    .ok_or_else(|| SirenError::internal("kokoro: opening tail end overflow"))?;
                if tail_end > audio.len() {
                    return Err(SirenError::internal(format!(
                        "kokoro: opening audio too short ({} < {tail_end})",
                        audio.len()
                    )));
                }
                let pcm: Vec<i16> = audio[..emit_end]
                    .iter()
                    .map(|&s| float_to_pcm16(s))
                    .collect();
                sink.emit(&pcm);
                record_audio_emit(pcm.len());
                self.state.opening_join = Some(OpeningJoinState {
                    cut_frame,
                    context_frames,
                    tail: Arc::<[f32]>::from(&audio[emit_end..tail_end]),
                });
                self.state.samples_delivered = self
                    .state
                    .samples_delivered
                    .saturating_add(pcm.len() as i64);
                let unk = std::mem::take(&mut self.state.unknown_pending) as i32;
                Ok(Step::more(unk))
            }
            DecodeMode::RestPass { context_frames } => {
                let tail =
                    self.state.opening_join.as_ref().ok_or_else(|| {
                        SirenError::internal("kokoro: missing opening join state")
                    })?;
                let fade = tail.tail.len();
                let half_left = fade / 2;
                let ctx_samples = context_frames
                    .checked_mul(KOKORO_SAMPLES_PER_FRAME)
                    .ok_or_else(|| SirenError::internal("kokoro: rest context samples overflow"))?;
                let b_fade_start = ctx_samples
                    .checked_sub(half_left)
                    .ok_or_else(|| SirenError::internal("kokoro: rest fade start underflow"))?;
                let b_fade_end = b_fade_start
                    .checked_add(fade)
                    .ok_or_else(|| SirenError::internal("kokoro: rest fade end overflow"))?;
                if b_fade_end > audio.len() {
                    return Err(SirenError::internal(format!(
                        "kokoro: rest audio too short ({} < {b_fade_end})",
                        audio.len()
                    )));
                }

                let rest_len = audio.len() - b_fade_end;
                let mut joined = Vec::with_capacity(fade + rest_len);
                crossfade_join(&tail.tail, &audio[b_fade_start..b_fade_end], &mut joined);
                joined.extend_from_slice(&audio[b_fade_end..]);

                let pcm: Vec<i16> = joined.iter().map(|&s| float_to_pcm16(s)).collect();
                sink.emit(&pcm);
                record_audio_emit(pcm.len());
                self.state.opening_join = None;
                self.state.prepared = None;
                self.state.samples_delivered = self
                    .state
                    .samples_delivered
                    .saturating_add(pcm.len() as i64);
                self.state.piece_idx += 1;
                if self.state.piece_idx >= self.state.pieces.len() {
                    Ok(Step::done(0))
                } else {
                    Ok(Step::more(0))
                }
            }
        }
    }

    fn finish_decoded_piece_async_overlap(
        &mut self,
        spec: &[f32],
        n_har: usize,
        sink: &mut dyn AudioSink,
    ) -> SirenResult<Step> {
        enum IstftBgWork {
            LookaheadFrontend {
                la_arc: Arc<Mutex<NpuLookahead>>,
                hint: NextNextHint,
                language: String,
            },
            SpeculativeDecoder {
                la_arc: Arc<Mutex<NpuLookahead>>,
                hint_key: LookaheadKey,
                piece: String,
                unknown_pending: usize,
                prepared: Arc<PreparedPiece>,
            },
            ImmediateFrontend {
                la_arc: Arc<Mutex<NpuLookahead>>,
                hint: NextHint,
                stage: Option<PrefetchedStage>,
            },
        }

        // Hand speculative GPU/NPU work off to `la.bg_task` and return immediately after
        // istft(i) + emit(i) without joining, so neither sent_0's first_audio_ms nor any
        // mid-stream short sentence's audio delivery waits on following speculative work.
        if let Some(la_arc) = self.lookahead.as_ref() {
            join_lookahead_bg(la_arc);
        }
        let work = if self.is_cancelled_or_aborted() {
            None
        } else {
            self.lookahead.as_ref().and_then(|la_arc| {
                let mut la = lock_unpoison(la_arc);
                let next_ready_meta = la.hint.as_ref().and_then(|h| {
                    la.cached.as_ref().and_then(|c| {
                        if c.key != h.key {
                            return None;
                        }
                        match &c.stage {
                            PrefetchedStage::FrontendReady { pros, .. } => {
                                Some((h.key.text.len(), pros.n_frames))
                            }
                            PrefetchedStage::Prepared { prepared, .. }
                            | PrefetchedStage::Decoded { prepared, .. } => {
                                Some((h.key.text.len(), prepared.n_frames))
                            }
                            _ => None,
                        }
                    })
                });
                // Guard Priority 1 (LookaheadFrontend): don't clog the device with a long
                // sent_{i+2} frontend right before decoding a short sent_{i+1}.
                let allow_lookahead_frontend =
                    next_ready_meta.is_some_and(|(next_text_len, next_frames)| {
                        next_frames >= 80
                            && la.next_next_hint.as_ref().is_some_and(|nn| {
                                nn.key.text.len() <= next_text_len.saturating_mul(2).max(40)
                            })
                    });
                // Priority 1: when sent_{i+1} already has its frontend ready (and is not
                // short relative to sent_{i+2}), overlap istft(i) + emit(i) with front(i+2)
                // (GPU/NPU) so dec(i+1) can hide har(i+2).
                if allow_lookahead_frontend
                    && let Some(nn_hint) = la.next_next_hint.as_ref().filter(|h| !h.skipped)
                    && nn_hint.key.voice_id == self.voice.id
                    && nn_hint.speed.to_bits() == self.speed.to_bits()
                    && !la
                        .cached_next_next
                        .as_ref()
                        .is_some_and(|c| c.key == nn_hint.key && c.language == self.voice.language)
                {
                    return Some(IstftBgWork::LookaheadFrontend {
                        la_arc: Arc::clone(la_arc),
                        hint: nn_hint.clone(),
                        language: self.voice.language.clone(),
                    });
                }
                // Priority 2: when there is no sent_{i+2} and sent_{i+1} is already Prepared,
                // overlap istft(i) + emit(i) with dec(i+1) (GPU/NPU). Cancelled emit drops output safely.
                let hint = la.hint.as_ref().filter(|h| !h.skipped)?.clone();
                let current = match la.cached.take() {
                    Some(entry) if entry.key == hint.key => Some(entry.stage),
                    _ => None,
                };
                match current {
                    Some(PrefetchedStage::Prepared {
                        piece,
                        unknown_pending,
                        prepared,
                    }) if la.next_next_hint.is_none() => Some(IstftBgWork::SpeculativeDecoder {
                        la_arc: Arc::clone(la_arc),
                        hint_key: hint.key,
                        piece,
                        unknown_pending,
                        prepared,
                    }),
                    Some(
                        stage
                        @ (PrefetchedStage::Prepared { .. } | PrefetchedStage::Decoded { .. }),
                    ) => {
                        la.cached = Some(PrefetchedNext {
                            key: hint.key,
                            stage,
                        });
                        None
                    }
                    stage => Some(IstftBgWork::ImmediateFrontend {
                        la_arc: Arc::clone(la_arc),
                        hint,
                        stage,
                    }),
                }
            })
        };

        let emit_audio = |this: &mut Self, audio: &[f32], sink: &mut dyn AudioSink| -> Step {
            let pcm: Vec<i16> = audio.iter().map(|&s| float_to_pcm16(s)).collect();
            sink.emit(&pcm);
            record_audio_emit(pcm.len());
            this.state.prepared = None;
            this.state.opening_join = None;
            this.state.samples_delivered = this
                .state
                .samples_delivered
                .saturating_add(pcm.len() as i64);
            this.state.piece_idx += 1;
            let unk = std::mem::take(&mut this.state.unknown_pending) as i32;
            if this.state.piece_idx >= this.state.pieces.len() {
                Step::done(unk)
            } else {
                Step::more(unk)
            }
        };

        let Some(work) = work else {
            let audio = run_istft_timed(self.runner.as_ref(), spec, n_har, "cpu_main")?;
            return Ok(emit_audio(self, &audio, sink));
        };

        let runner = Arc::clone(&self.runner);
        let frontend = self.frontend.clone();
        let cancel = self.cancel_signal.clone();
        let bg_cancel = Arc::new(AtomicBool::new(false));
        let bg_cancel_task = Arc::clone(&bg_cancel);
        let la_store = match &work {
            IstftBgWork::LookaheadFrontend { la_arc, .. }
            | IstftBgWork::SpeculativeDecoder { la_arc, .. }
            | IstftBgWork::ImmediateFrontend { la_arc, .. } => Arc::clone(la_arc),
        };
        let handle = match work {
            IstftBgWork::LookaheadFrontend {
                la_arc,
                hint,
                language,
            } => std::thread::spawn(move || {
                let should_abort = || {
                    bg_cancel_task.load(Ordering::Acquire)
                        || runner.is_aborted()
                        || cancel.is_cancelled()
                };
                let outcome = advance_next_next_to_frontend(
                    &frontend,
                    runner.as_ref(),
                    &hint,
                    &language,
                    "cpu_bg",
                    &should_abort,
                );
                store_next_next_outcome(&la_arc, &hint.key, &language, outcome);
            }),
            IstftBgWork::SpeculativeDecoder {
                la_arc,
                hint_key,
                piece,
                unknown_pending,
                prepared,
            } => std::thread::spawn(move || {
                let dec_res = if bg_cancel_task.load(Ordering::Acquire)
                    || runner.is_aborted()
                    || cancel.is_cancelled()
                {
                    Ok(None)
                } else {
                    run_decoder_timed(
                        runner.as_ref(),
                        &prepared.asr,
                        prepared.n_frames,
                        &prepared.f0,
                        &prepared.n,
                        &prepared.har,
                        prepared.n_har,
                        &prepared.style_dec,
                        "cpu_bg",
                    )
                    .map(Some)
                };
                let next_stage = match dec_res {
                    Ok(Some(next_out)) => Some(PrefetchedStage::Decoded {
                        piece,
                        unknown_pending,
                        prepared,
                        output: next_out,
                    }),
                    // Preserve Prepared on cancellation or speculative decoder failure so
                    // sent_{i+1} retries (and surfaces real errors) at its own segment boundary.
                    Ok(None) | Err(_) => Some(PrefetchedStage::Prepared {
                        piece,
                        unknown_pending,
                        prepared,
                    }),
                };
                store_lookahead_result(&la_arc, &hint_key, next_stage);
            }),
            IstftBgWork::ImmediateFrontend {
                la_arc,
                hint,
                stage,
            } => std::thread::spawn(move || {
                let should_abort = || {
                    bg_cancel_task.load(Ordering::Acquire)
                        || runner.is_aborted()
                        || cancel.is_cancelled()
                };
                let outcome = advance_next_to_frontend(
                    &frontend,
                    runner.as_ref(),
                    &hint,
                    stage,
                    "cpu_bg",
                    &should_abort,
                );
                store_lookahead_outcome(&la_arc, &hint.key, outcome);
            }),
        };
        lock_unpoison(&la_store).bg_task = Some((bg_cancel, handle));

        let audio = run_istft_timed(self.runner.as_ref(), spec, n_har, "cpu_main")?;
        Ok(emit_audio(self, &audio, sink))
    }

    fn run_har_with_overlap(
        &self,
        f0: &[f32],
        style_dec: &[f32],
    ) -> SirenResult<super::runner::HarSourceOutput> {
        if self.runner.fuses_har_in_decoder() {
            self.runner.prepare_decoder_style(style_dec);
            let n_har = f0.len() * KOKORO_UPS_TOTAL / KOKORO_HOP + 1;
            return Ok(super::runner::HarSourceOutput {
                har_src: Vec::new(),
                har: Vec::new(),
                n_har,
            });
        }
        let advance_to_bert_only = self.runner.route() == Route::Npu && self.sentence.segment == 0;
        let cur_frames = f0.len() / 2;
        let work = if self.can_overlap_lookahead() && !self.is_cancelled_or_aborted() {
            self.lookahead.as_ref().and_then(|la_arc| {
                let mut la = lock_unpoison(la_arc);
                let hint = la.hint.as_ref().filter(|h| !h.skipped)?.clone();
                let current = match la.cached.take() {
                    Some(entry) if entry.key == hint.key => Some(entry.stage),
                    _ => None,
                };
                // On non-fused GPU/NPU paths (with depth-2 enabled), don't let a short sent_i
                // (segment 0 or mid-stream) wait on a long sent_{i+1}'s full device frontend during har(i).
                // On NPU segment 0 (`advance_to_bert_only`), only BERT+TextCNN runs, so `cur_frames < 80`
                // suffices and avoids dropping prefetch when sent_1 is ~2.1x longer than a normal sent_0.
                let limit_to_phonemize = self.uses_depth2_overlap()
                    && (cur_frames < 80
                        || (!advance_to_bert_only
                            && hint.key.text.len()
                                > self.sentence.text.len().saturating_mul(2).max(40)));
                let should_advance = if limit_to_phonemize {
                    current.is_none()
                } else if advance_to_bert_only {
                    matches!(current, None | Some(PrefetchedStage::Phonemized(_)))
                } else {
                    !matches!(
                        current,
                        Some(
                            PrefetchedStage::FrontendReady { .. }
                                | PrefetchedStage::Prepared { .. }
                        )
                    )
                };
                if should_advance {
                    Some((Arc::clone(la_arc), hint, current, limit_to_phonemize))
                } else {
                    if let Some(stage) = current {
                        la.cached = Some(PrefetchedNext {
                            key: hint.key,
                            stage,
                        });
                    }
                    None
                }
            })
        } else {
            None
        };

        let Some((la_arc, hint, stage, phonemize_only)) = work else {
            return run_har_timed(self.runner.as_ref(), f0, "cpu_main");
        };

        let runner = self.runner.as_ref();
        let frontend = &self.frontend;
        let cancel = &self.cancel_signal;
        let should_abort = || runner.is_aborted() || cancel.is_cancelled();
        let (har_res, outcome) = std::thread::scope(|s| {
            let har_handle = s.spawn(|| {
                let res = run_har_timed(runner, f0, "cpu_bg");
                if res.is_ok() && !should_abort() {
                    runner.prepare_decoder_style(style_dec);
                }
                res
            });
            let outcome = if phonemize_only {
                if should_abort() {
                    AdvanceOutcome::Cancelled(None)
                } else {
                    let t0 =
                        stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                    let res = phonemize_single_piece(frontend, runner.assets(), &hint.key);
                    if let Some(t0) = t0 {
                        stage_timing::record_span("stage_phonemize", "cpu_main", t0, 0.0, 1);
                    }
                    match res {
                        Ok(Some(ph)) => AdvanceOutcome::Advanced(PrefetchedStage::Phonemized(ph)),
                        Ok(None) | Err(_) => AdvanceOutcome::Failed,
                    }
                }
            } else if advance_to_bert_only {
                match advance_next_to_bert_tcnn(frontend, runner, &hint, stage, "cpu_main") {
                    Some(st) => AdvanceOutcome::Advanced(st),
                    None => AdvanceOutcome::Failed,
                }
            } else {
                advance_next_to_frontend(frontend, runner, &hint, stage, "cpu_main", &should_abort)
            };
            let t_join = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
            let har_res = har_handle.join().unwrap_or_else(|_| {
                Err(SirenError::internal("kokoro: har prefetch thread panicked"))
            });
            if let Some(t0) = t_join {
                stage_timing::record_span("scope_join_bg", "cpu_main", t0, 0.0, 0);
            }
            (har_res, outcome)
        });
        let har_out = har_res?;
        store_lookahead_outcome(&la_arc, &hint.key, outcome);
        Ok(har_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_with_overlap(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<DecodedOutput> {
        enum DecoderOverlap {
            Har {
                la_arc: Arc<Mutex<NpuLookahead>>,
                hint_key: LookaheadKey,
                piece: String,
                unknown_pending: usize,
                style_dec: Vec<f32>,
                pros: ProsodyOutput,
                f0: Vec<f32>,
                n: Vec<f32>,
            },
            Phonemize {
                la_arc: Arc<Mutex<NpuLookahead>>,
                hint: NextHint,
            },
        }

        let overlap = if self.can_overlap_lookahead() && !self.is_cancelled_or_aborted() {
            self.lookahead.as_ref().and_then(|la_arc| {
                let mut la = lock_unpoison(la_arc);
                let hint = la.hint.as_ref().filter(|h| !h.skipped)?.clone();
                let current = match la.cached.take() {
                    Some(entry) if entry.key == hint.key => Some(entry.stage),
                    _ => None,
                };
                match current {
                    Some(PrefetchedStage::FrontendReady {
                        piece,
                        unknown_pending,
                        style_dec,
                        pros,
                        f0: next_f0,
                        n: next_n,
                    }) => {
                        if self.uses_depth2_overlap()
                            && !self.runner.fuses_har_in_decoder()
                            && next_f0.len() > f0.len().saturating_mul(2).max(200)
                        {
                            la.cached = Some(PrefetchedNext {
                                key: hint.key,
                                stage: PrefetchedStage::FrontendReady {
                                    piece,
                                    unknown_pending,
                                    style_dec,
                                    pros,
                                    f0: next_f0,
                                    n: next_n,
                                },
                            });
                            None
                        } else {
                            Some(DecoderOverlap::Har {
                                la_arc: Arc::clone(la_arc),
                                hint_key: hint.key,
                                piece,
                                unknown_pending,
                                style_dec,
                                pros,
                                f0: next_f0,
                                n: next_n,
                            })
                        }
                    }
                    None => Some(DecoderOverlap::Phonemize {
                        la_arc: Arc::clone(la_arc),
                        hint,
                    }),
                    Some(other) => {
                        la.cached = Some(PrefetchedNext {
                            key: hint.key,
                            stage: other,
                        });
                        None
                    }
                }
            })
        } else {
            None
        };

        let run_dec = || -> SirenResult<DecodedOutput> {
            run_decoder_timed(
                self.runner.as_ref(),
                asr,
                n_frames,
                f0,
                n,
                har,
                n_har,
                style_dec,
                "cpu_main",
            )
        };

        match overlap {
            None => run_dec(),
            Some(DecoderOverlap::Har {
                la_arc,
                hint_key,
                piece,
                unknown_pending,
                style_dec: next_style_dec,
                pros,
                f0: next_f0,
                n: next_n,
            }) => {
                let runner = self.runner.as_ref();
                let cancel = &self.cancel_signal;
                let (dec_res, har_res) = std::thread::scope(|s| {
                    let har_handle = s.spawn(|| {
                        if runner.is_aborted() || cancel.is_cancelled() {
                            return Ok(None);
                        }
                        if runner.fuses_har_in_decoder() {
                            runner.prepare_decoder_style(&next_style_dec);
                            let n_har = next_f0.len() * KOKORO_UPS_TOTAL / KOKORO_HOP + 1;
                            return Ok(Some(super::runner::HarSourceOutput {
                                har_src: Vec::new(),
                                har: Vec::new(),
                                n_har,
                            }));
                        }
                        let res = run_har_timed(runner, &next_f0, "cpu_bg").map(Some);
                        if matches!(res, Ok(Some(_)))
                            && !runner.is_aborted()
                            && !cancel.is_cancelled()
                        {
                            runner.prepare_decoder_style(&next_style_dec);
                        }
                        res
                    });
                    let dec_res = run_dec();
                    let t_join =
                        stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                    let har_res = har_handle.join().unwrap_or_else(|_| {
                        Err(SirenError::internal("kokoro: next har thread panicked"))
                    });
                    if let Some(t0) = t_join {
                        stage_timing::record_span("scope_join_bg", "cpu_main", t0, 0.0, 0);
                    }
                    (dec_res, har_res)
                });
                let spec = dec_res?;
                let next_stage = match har_res {
                    Ok(Some(har_out)) => Some(PrefetchedStage::Prepared {
                        piece,
                        unknown_pending,
                        prepared: Arc::new(PreparedPiece {
                            n_frames: pros.n_frames,
                            asr: pros.asr,
                            f0: next_f0,
                            n: next_n,
                            har: har_out.har,
                            n_har: har_out.n_har,
                            style_dec: next_style_dec,
                        }),
                    }),
                    Ok(None) => Some(PrefetchedStage::FrontendReady {
                        piece,
                        unknown_pending,
                        style_dec: next_style_dec,
                        pros,
                        f0: next_f0,
                        n: next_n,
                    }),
                    Err(_) => None,
                };
                store_lookahead_result(&la_arc, &hint_key, next_stage);
                Ok(spec)
            }
            Some(DecoderOverlap::Phonemize { la_arc, hint }) => {
                let runner = self.runner.as_ref();
                let frontend = &self.frontend;
                let cancel = &self.cancel_signal;
                let (dec_res, ph_res) = std::thread::scope(|s| {
                    let ph_handle = s.spawn(|| {
                        if runner.is_aborted() || cancel.is_cancelled() {
                            return None;
                        }
                        let t0 =
                            stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                        let res = phonemize_single_piece(frontend, runner.assets(), &hint.key);
                        if let Some(t0) = t0 {
                            stage_timing::record_span("stage_phonemize", "cpu_bg", t0, 0.0, 1);
                        }
                        if let Ok(Some(ref ph)) = res
                            && !runner.is_aborted()
                            && !cancel.is_cancelled()
                        {
                            runner.prepare_decoder_style(&ph.style_dec);
                        }
                        Some(res)
                    });
                    let dec_res = run_dec();
                    let t_join =
                        stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                    let ph_res = ph_handle.join().unwrap_or_else(|_| {
                        Some(Err(SirenError::internal(
                            "kokoro: next phonemize thread panicked",
                        )))
                    });
                    if let Some(t0) = t_join {
                        stage_timing::record_span("scope_join_bg", "cpu_main", t0, 0.0, 0);
                    }
                    (dec_res, ph_res)
                });
                let spec = dec_res?;
                if let Some(res) = ph_res {
                    let next_stage = res.ok().flatten().map(PrefetchedStage::Phonemized);
                    store_lookahead_result(&la_arc, &hint.key, next_stage);
                }
                Ok(spec)
            }
        }
    }

    fn run_istft_with_overlap(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        let is_gpu = self.runner.route() == Route::Gpu;
        let work = if self.can_overlap_lookahead()
            && self.sentence.segment >= 1
            && !self.is_cancelled_or_aborted()
        {
            self.lookahead.as_ref().and_then(|la_arc| {
                let mut la = lock_unpoison(la_arc);
                let hint = la.hint.as_ref().filter(|h| !h.skipped)?.clone();
                let current = match la.cached.take() {
                    Some(entry) if entry.key == hint.key => Some(entry.stage),
                    _ => None,
                };
                let should_advance = if is_gpu {
                    // On GPU, only promote ProsodyReady -> FrontendReady (GPU f0n)
                    // so CPU prosody never contends with CPU istft.
                    matches!(current, Some(PrefetchedStage::ProsodyReady { .. }))
                } else {
                    !matches!(
                        current,
                        Some(
                            PrefetchedStage::FrontendReady { .. }
                                | PrefetchedStage::Prepared { .. }
                        )
                    )
                };
                if should_advance {
                    Some((Arc::clone(la_arc), hint, current))
                } else {
                    if let Some(stage) = current {
                        la.cached = Some(PrefetchedNext {
                            key: hint.key,
                            stage,
                        });
                    }
                    None
                }
            })
        } else {
            None
        };

        let Some((la_arc, hint, stage)) = work else {
            return run_istft_timed(self.runner.as_ref(), spec, n_har, "cpu_main");
        };

        let runner = self.runner.as_ref();
        let frontend = &self.frontend;
        let cancel = &self.cancel_signal;
        let should_abort = || runner.is_aborted() || cancel.is_cancelled();
        let (istft_res, outcome) = std::thread::scope(|s| {
            let istft_handle = s.spawn(|| run_istft_timed(runner, spec, n_har, "cpu_bg"));
            let outcome =
                advance_next_to_frontend(frontend, runner, &hint, stage, "cpu_main", &should_abort);
            let t_join = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
            let istft_res = istft_handle
                .join()
                .unwrap_or_else(|_| Err(SirenError::internal("kokoro: istft thread panicked")));
            if let Some(t0) = t_join {
                stage_timing::record_span("scope_join_bg", "cpu_main", t0, 0.0, 0);
            }
            (istft_res, outcome)
        });
        let audio = istft_res?;
        store_lookahead_outcome(&la_arc, &hint.key, outcome);
        Ok(audio)
    }

    fn try_split_current_piece(&mut self, n_frames: usize) -> bool {
        if n_frames <= KOKORO_PIECE_MAX_FRAMES {
            return false;
        }
        let assets = self.runner.assets();
        let piece = &self.state.pieces[self.state.piece_idx];
        if let Some(pair) = split_text_once(piece) {
            let first = pair.first.slice(piece);
            let second = pair.second.slice(piece);
            if assets.recognized_count(first) >= 1
                && has_spoken_phoneme(first)
                && assets.recognized_count(second) >= 1
                && has_spoken_phoneme(second)
            {
                let first_owned = first.to_string();
                let second_owned = second.to_string();
                self.state.pieces[self.state.piece_idx] = first_owned;
                self.state
                    .pieces
                    .insert(self.state.piece_idx + 1, second_owned);
                return true;
            }
        }
        false
    }

    fn step_prepare_incremental(&mut self) -> SirenResult<Step> {
        let timing_on = stage_timing::is_enabled();
        let Some(prep_state) = self.prepare_step.take() else {
            // Step A1: tokenize, select style, run BERT.
            let assets = self.runner.assets();
            let piece = &self.state.pieces[self.state.piece_idx];
            let (tokens, _piece_unk) = assets.tokenize_with_pads(piece)?;
            let n_tok = tokens.len();
            let phoneme_len = n_tok - 2;
            let style_row = assets.select_style(&self.voice.id, phoneme_len)?;
            let style_dec = style_row[..KOKORO_STYLE_DIM].to_vec();
            let style_pred = style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM].to_vec();

            let t_bert = timing_on.then(Instant::now);
            let tl_bert = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
            let bert = self.runner.run_bert(&tokens)?;
            if let Some(t0) = tl_bert {
                stage_timing::record_span("stage_bert", "cpu_main", t0, 0.0, n_tok);
            }
            if let Some(t0) = t_bert {
                stage_timing::record(
                    "stage_bert",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    0.0,
                    n_tok,
                );
            }

            self.prepare_step = Some(CpuPrepareState {
                n_tok,
                style_dec,
                style_pred,
                phase: CpuPreparePhase::TextAndProsody { tokens, bert },
            });
            return Ok(Step::more(0));
        };

        let CpuPrepareState {
            n_tok,
            style_dec,
            style_pred,
            phase,
        } = prep_state;

        match phase {
            CpuPreparePhase::TextAndProsody { tokens, bert } => {
                // Step A2: run text CNN and prosody, splitting if over frame limit.
                let t_tcnn = timing_on.then(Instant::now);
                let tl_tcnn =
                    stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                let text_cnn = self.runner.run_text_cnn(&tokens)?;
                if let Some(t0) = tl_tcnn {
                    stage_timing::record_span("stage_text_cnn", "cpu_main", t0, 0.0, n_tok);
                }
                if let Some(t0) = t_tcnn {
                    stage_timing::record(
                        "stage_text_cnn",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        0.0,
                        n_tok,
                    );
                }
                let t_pros = timing_on.then(Instant::now);
                let tl_pros =
                    stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                let pros =
                    self.runner
                        .run_prosody(&bert, &text_cnn, n_tok, &style_pred, self.speed)?;
                if let Some(t0) = tl_pros {
                    stage_timing::record_span("stage_prosody", "cpu_main", t0, 0.0, pros.n_frames);
                }
                if let Some(t0) = t_pros {
                    stage_timing::record(
                        "stage_prosody",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        0.0,
                        pros.n_frames,
                    );
                }

                if self.try_split_current_piece(pros.n_frames) {
                    return Ok(Step::more(0));
                }

                self.prepare_step = Some(CpuPrepareState {
                    n_tok,
                    style_dec,
                    style_pred,
                    phase: CpuPreparePhase::F0nAndHar { pros },
                });
                Ok(Step::more(0))
            }
            CpuPreparePhase::F0nAndHar { pros } => {
                // Step A3: run F0/N and harmonic source, commit PreparedPiece.
                let t_f0n = timing_on.then(Instant::now);
                let tl_f0n =
                    stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                let (f0, n) = self
                    .runner
                    .run_f0n(&pros.shared, pros.n_frames, &style_pred)?;
                if let Some(t0) = tl_f0n {
                    stage_timing::record_span("stage_f0n", "cpu_main", t0, 0.0, pros.n_frames);
                }
                if let Some(t0) = t_f0n {
                    stage_timing::record(
                        "stage_f0n",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        0.0,
                        pros.n_frames,
                    );
                }
                let t_har = timing_on.then(Instant::now);
                let tl_har =
                    stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
                let har_out = self.runner.run_har_source(&f0, None, KOKORO_DEFAULT_SEED)?;
                if let Some(t0) = tl_har {
                    stage_timing::record_span("stage_har", "cpu_main", t0, 0.0, har_out.n_har);
                }
                if let Some(t0) = t_har {
                    stage_timing::record(
                        "stage_har",
                        t0.elapsed().as_secs_f64() * 1000.0,
                        0.0,
                        har_out.n_har,
                    );
                }

                self.state.prepared = Some(Arc::new(PreparedPiece {
                    n_frames: pros.n_frames,
                    asr: pros.asr,
                    f0,
                    n,
                    har: har_out.har,
                    n_har: har_out.n_har,
                    style_dec,
                }));

                let unk = std::mem::take(&mut self.state.unknown_pending);
                Ok(Step::more(unk as i32))
            }
        }
    }
}

impl Speech for KokoroSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        if let Some(decoded) = self.prefetched_decoded.take() {
            let n_har = self
                .state
                .prepared
                .as_ref()
                .ok_or_else(|| {
                    SirenError::internal("kokoro: missing prepared state for decoded output")
                })?
                .n_har;
            return self.finish_decoded_piece(decoded, n_har, DecodeMode::Whole, sink);
        }

        if self.state.prepared.is_some() {
            // Lazily materialize CPU `har` if a resumed/fallback runner doesn't fuse it,
            // or if short-opening slicing needs a contiguous full-piece `har`.
            let need_har = self.state.prepared.as_ref().is_some_and(|prep| {
                prep.har.is_empty()
                    && (!self.runner.fuses_har_in_decoder()
                        || self.state.opening_join.is_some()
                        || self.opening.should_split(prep.n_frames))
            });
            if need_har {
                let prep = Arc::clone(self.state.prepared.as_ref().expect("checked is_some"));
                let har_out = run_har_timed(self.runner.as_ref(), &prep.f0, "cpu_main")?;
                self.state.prepared = Some(Arc::new(PreparedPiece {
                    n_frames: prep.n_frames,
                    asr: prep.asr.clone(),
                    f0: prep.f0.clone(),
                    n: prep.n.clone(),
                    har: har_out.har,
                    n_har: har_out.n_har,
                    style_dec: prep.style_dec.clone(),
                }));
            }
            let prep = self.state.prepared.as_ref().expect("prepared is Some");
            // Phase B: decode prepared intermediates (whole, opening pass, or rest pass) and emit PCM.
            let timing_on = stage_timing::is_enabled();

            if let Some(mut active) = self.decode_step.take() {
                let t_step = timing_on.then(Instant::now);
                let res = active.session.step()?;
                if let Some(t0) = t_step {
                    active.wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
                return match res {
                    DecodeStep::More => {
                        self.decode_step = Some(active);
                        Ok(Step::more(0))
                    }
                    DecodeStep::Done(spec) => {
                        if timing_on {
                            stage_timing::record(
                                "stage_decoder",
                                active.wall_ms,
                                0.0,
                                active.n_frames,
                            );
                        }
                        self.finish_decoded_piece(
                            DecodedOutput::Spec(spec),
                            active.n_har,
                            active.mode,
                            sink,
                        )
                    }
                };
            }

            let (mode, slice) = self.plan_decode(prep)?;
            let slice_frames = slice.n_frames;
            let slice_har = slice.n_har;

            let t_start = timing_on.then(Instant::now);
            if let Some(session) = self.runner.start_decoder_session(
                slice.asr,
                slice.n_frames,
                slice.f0,
                slice.n,
                slice.har,
                slice.n_har,
                &prep.style_dec,
            ) {
                let wall_ms = t_start
                    .map(|t0| t0.elapsed().as_secs_f64() * 1000.0)
                    .unwrap_or(0.0);
                let mut active = ActiveDecode {
                    session,
                    mode,
                    n_frames: slice_frames,
                    n_har: slice_har,
                    wall_ms,
                };
                let t_step = timing_on.then(Instant::now);
                let res = active.session.step()?;
                if let Some(t0) = t_step {
                    active.wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                }
                return match res {
                    DecodeStep::More => {
                        self.decode_step = Some(active);
                        Ok(Step::more(0))
                    }
                    DecodeStep::Done(spec) => {
                        if timing_on {
                            stage_timing::record(
                                "stage_decoder",
                                active.wall_ms,
                                0.0,
                                active.n_frames,
                            );
                        }
                        self.finish_decoded_piece(
                            DecodedOutput::Spec(spec),
                            active.n_har,
                            active.mode,
                            sink,
                        )
                    }
                };
            }

            let decoded = self.run_decoder_with_overlap(
                slice.asr,
                slice.n_frames,
                slice.f0,
                slice.n,
                slice.har,
                slice.n_har,
                &prep.style_dec,
            )?;
            return self.finish_decoded_piece(decoded, slice_har, mode, sink);
        }

        if self.state.piece_idx >= self.state.pieces.len() {
            let unk = std::mem::take(&mut self.state.unknown_pending);
            return Ok(Step::done(unk as i32));
        }

        if self.runner.supports_incremental_steps() {
            return self.step_prepare_incremental();
        }

        // Phase A: prepare current piece (splitting further if n_frames exceeds limit).
        loop {
            let prefetched = self.prefetched_current.take();
            let (style_dec, pros, f0, n) = match prefetched {
                Some(PrefetchedStage::FrontendReady {
                    style_dec,
                    pros,
                    f0,
                    n,
                    ..
                }) => (style_dec, pros, f0, n),
                Some(PrefetchedStage::ProsodyReady {
                    style_dec,
                    style_pred,
                    pros,
                    ..
                }) => {
                    let (f0, n) = run_f0n_timed(
                        self.runner.as_ref(),
                        &pros.shared,
                        pros.n_frames,
                        &style_pred,
                        "cpu_main",
                    )?;
                    (style_dec, pros, f0, n)
                }
                other => {
                    let (base, bert, text_cnn) = match other {
                        Some(PrefetchedStage::BertAndTextCnn {
                            base,
                            bert,
                            text_cnn,
                        }) => (base, bert, text_cnn),
                        other_ph => {
                            let ph = match other_ph {
                                Some(PrefetchedStage::Phonemized(ph)) => ph,
                                _ => {
                                    let assets = self.runner.assets();
                                    let piece = &self.state.pieces[self.state.piece_idx];
                                    let (tokens, _piece_unk) = assets.tokenize_with_pads(piece)?;
                                    let n_tok = tokens.len();
                                    let phoneme_len = n_tok - 2;
                                    let style_row =
                                        assets.select_style(&self.voice.id, phoneme_len)?;
                                    let style_dec = style_row[..KOKORO_STYLE_DIM].to_vec();
                                    let style_pred =
                                        style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM].to_vec();
                                    PhonemizedNext {
                                        piece: piece.clone(),
                                        unknown_pending: 0,
                                        n_tok,
                                        tokens,
                                        style_dec,
                                        style_pred,
                                    }
                                }
                            };
                            let never_abort = || false;
                            if let Some(merged_res) = run_frontend_merged_timed(
                                self.runner.as_ref(),
                                &ph.tokens,
                                &ph.style_pred,
                                self.speed,
                                KOKORO_PIECE_MAX_FRAMES,
                                "cpu_main",
                                &never_abort,
                            ) {
                                let out = match merged_res? {
                                    FrontendMergedOutcome::Ready(out) => out,
                                    FrontendMergedOutcome::ExceededMaxFrames(n_frames) => {
                                        if self.try_split_current_piece(n_frames) {
                                            continue;
                                        }
                                        let retry = run_frontend_merged_timed(
                                            self.runner.as_ref(),
                                            &ph.tokens,
                                            &ph.style_pred,
                                            self.speed,
                                            KOKORO_MAX_FRAMES,
                                            "cpu_main",
                                            &never_abort,
                                        )
                                        .expect("merged frontend unexpectedly disabled on retry")?;
                                        match retry {
                                            FrontendMergedOutcome::Ready(out) => out,
                                            FrontendMergedOutcome::ExceededMaxFrames(_) => {
                                                return Err(SirenError::invalid_use(format!(
                                                    "kokoro: utterance has {n_frames} frames, max is {KOKORO_MAX_FRAMES}"
                                                )));
                                            }
                                            FrontendMergedOutcome::Aborted => {
                                                return Err(SirenError::internal(
                                                    "kokoro: aborted",
                                                ));
                                            }
                                        }
                                    }
                                    FrontendMergedOutcome::Aborted => {
                                        return Err(SirenError::internal("kokoro: aborted"));
                                    }
                                };
                                let pros = ProsodyOutput {
                                    durations: out.durations,
                                    n_frames: out.n_frames,
                                    shared: Vec::new(),
                                    asr: out.asr,
                                };
                                let har_out = self.run_har_with_overlap(&out.f0, &ph.style_dec)?;
                                self.state.prepared = Some(Arc::new(PreparedPiece {
                                    n_frames: pros.n_frames,
                                    asr: pros.asr,
                                    f0: out.f0,
                                    n: out.n,
                                    har: har_out.har,
                                    n_har: har_out.n_har,
                                    style_dec: ph.style_dec,
                                }));
                                let unk = std::mem::take(&mut self.state.unknown_pending);
                                return Ok(Step::more(unk as i32));
                            }
                            let bert =
                                run_bert_timed(self.runner.as_ref(), &ph.tokens, "cpu_main")?;
                            let text_cnn =
                                run_text_cnn_timed(self.runner.as_ref(), &ph.tokens, "cpu_main")?;
                            (ph, bert, text_cnn)
                        }
                    };

                    let pros = run_prosody_timed(
                        self.runner.as_ref(),
                        &bert,
                        &text_cnn,
                        base.n_tok,
                        &base.style_pred,
                        self.speed,
                        "cpu_main",
                    )?;

                    if self.try_split_current_piece(pros.n_frames) {
                        continue;
                    }

                    let (f0, n) = run_f0n_timed(
                        self.runner.as_ref(),
                        &pros.shared,
                        pros.n_frames,
                        &base.style_pred,
                        "cpu_main",
                    )?;
                    (base.style_dec, pros, f0, n)
                }
            };

            let har_out = self.run_har_with_overlap(&f0, &style_dec)?;

            self.state.prepared = Some(Arc::new(PreparedPiece {
                n_frames: pros.n_frames,
                asr: pros.asr,
                f0,
                n,
                har: har_out.har,
                n_har: har_out.n_har,
                style_dec,
            }));

            let unk = std::mem::take(&mut self.state.unknown_pending);
            return Ok(Step::more(unk as i32));
        }
    }

    fn progress(&self) -> Progress {
        Progress {
            family_id: "kokoro".to_string(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.state.samples_delivered,
            state: Some(Arc::new(self.state.clone())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fix_kokoro_phonemes_replaces_flap_and_glottal_stop() {
        assert_eq!(fix_kokoro_phonemes("wˈɔɾɚ"), "wˈɔTɚ");
        assert_eq!(fix_kokoro_phonemes("bˈʌʔən"), "bˈʌtən");
        assert_eq!(fix_kokoro_phonemes("ɾʔɾ"), "TtT");
    }

    #[test]
    fn has_spoken_phoneme_rejects_punct_and_whitespace() {
        assert!(!has_spoken_phoneme(""));
        assert!(!has_spoken_phoneme("   \t\n "));
        assert!(!has_spoken_phoneme("...!?—…\"()“”;:,. "));
        assert!(has_spoken_phoneme("həlˈO."));
        assert!(has_spoken_phoneme("... a ..."));
    }

    #[test]
    fn opening_config_defaults_and_threshold() {
        let cfg = KokoroOpeningConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.opening_frames, 40);
        assert_eq!(cfg.context_frames, 8);
        assert_eq!(cfg.crossfade_samples, 480);
        assert!(!cfg.should_split(200));

        let on = KokoroOpeningConfig::enabled_default();
        assert!(on.enabled);
        assert!(!on.should_split(0));
        assert!(!on.should_split(40));
        assert!(!on.should_split(56));
        assert!(on.should_split(57));

        let bad = KokoroOpeningConfig {
            enabled: true,
            opening_frames: 4,
            context_frames: 8,
            crossfade_samples: 480,
        };
        assert!(!bad.should_split(100));
    }

    #[test]
    fn crossfade_join_preserves_identical_signal_and_endpoints() {
        let a: Vec<f32> = (0..480).map(|i| (i as f32 * 0.03).sin() * 0.7).collect();
        let mut out = Vec::new();
        crossfade_join(&a, &a, &mut out);
        assert_eq!(out.len(), 480);
        for (x, y) in a.iter().zip(out.iter()) {
            assert!((x - y).abs() <= 1e-6, "{x} vs {y}");
        }

        let b: Vec<f32> = vec![1.0; 480];
        let z: Vec<f32> = vec![0.0; 480];
        out.clear();
        crossfade_join(&z, &b, &mut out);
        assert!(out[0] < 1e-4);
        assert!(out[479] > 1.0 - 1e-4);
        assert!((out[239] + out[240] - 1.0).abs() < 1e-5);
        for w in out.windows(2) {
            assert!(w[1] >= w[0]);
        }
    }

    #[test]
    fn cpu_fast_conv_fp16_default_and_override_switch() {
        // Test the exact AtomicU8 override/default logic on a private atomic so
        // parallel tests never observe mutated process-wide state.
        let slot = AtomicU8::new(0);
        assert!(!load_cpu_fast_conv_fp16(&slot, false));
        assert!(load_cpu_fast_conv_fp16(&slot, true));

        store_bool_override(&slot, Some(true));
        assert!(load_cpu_fast_conv_fp16(&slot, false));
        assert!(load_cpu_fast_conv_fp16(&slot, true));

        store_bool_override(&slot, Some(false));
        assert!(!load_cpu_fast_conv_fp16(&slot, false));
        assert!(!load_cpu_fast_conv_fp16(&slot, true));

        store_bool_override(&slot, None);
        assert!(!load_cpu_fast_conv_fp16(&slot, false));
        assert!(load_cpu_fast_conv_fp16(&slot, true));
    }

    #[test]
    #[ignore = "generates PC CPU forced-duration reference WAVs for timing-tie verification"]
    fn generate_forced_duration_refs() {
        use std::fs;
        use std::path::PathBuf;

        use siren_cpu::CpuPool;
        use siren_cpu::stft::StftPlan;

        use super::super::decoder::{run_decoder_to_spec, run_istft};
        use super::super::stages;
        use super::super::weights::{
            KOKORO_HOP, KOKORO_N_FFT, KOKORO_SAMPLE_RATE, KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM,
            KokoroWeights,
        };

        const SHORT_TEXT: &str =
            "The quick brown fox jumps over the lazy dog near the quiet river.";

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model_dir = std::env::var_os("SIREN_KOKORO_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".local/scratch/kokoro-model"));
        let out_dir = std::env::var_os("SIREN_FORCED_REF_OUT_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".local/scratch/pc_cpu_forced_refs"));
        fs::create_dir_all(&out_dir).expect("create forced ref out dir");

        let gguf = model_dir.join("siren-kokoro-82m-f16.gguf");
        let weights = KokoroWeights::load(&gguf).expect("load kokoro weights");
        let pool = CpuPool::new(4);
        let stft = StftPlan::new(KOKORO_N_FFT, KOKORO_HOP);

        let ph_us = Arc::new(
            EnglishPhonemizer::load(
                EnglishAccent::Us,
                &model_dir.join("en-us/lexicon_full.json"),
                &model_dir.join("en-us/phonemizer_en_us.bin"),
            )
            .expect("load en-us phonemizer"),
        );
        let ph_gb = Arc::new(
            EnglishPhonemizer::load(
                EnglishAccent::Gb,
                &model_dir.join("en-gb/lexicon_full.json"),
                &model_dir.join("en-gb/phonemizer_en_gb.bin"),
            )
            .expect("load en-gb phonemizer"),
        );
        let fe = KokoroTextFrontend::new(Some(ph_us), Some(ph_gb));

        let write_wav = |path: &PathBuf, pcm: &[f32]| {
            let mut bytes = Vec::with_capacity(44 + pcm.len() * 2);
            let data_bytes = (pcm.len() * 2) as u32;
            bytes.extend_from_slice(b"RIFF");
            bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            bytes.extend_from_slice(b"WAVEfmt ");
            bytes.extend_from_slice(&16u32.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&1u16.to_le_bytes());
            bytes.extend_from_slice(&KOKORO_SAMPLE_RATE.to_le_bytes());
            bytes.extend_from_slice(&(KOKORO_SAMPLE_RATE * 2).to_le_bytes());
            bytes.extend_from_slice(&2u16.to_le_bytes());
            bytes.extend_from_slice(&16u16.to_le_bytes());
            bytes.extend_from_slice(b"data");
            bytes.extend_from_slice(&data_bytes.to_le_bytes());
            for &s in pcm {
                let q = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                bytes.extend_from_slice(&q.to_le_bytes());
            }
            fs::write(path, bytes).expect("write wav");
        };

        // Generalized single-case mode via env vars:
        //   SIREN_FORCED_VOICE=<voice_id>
        //   SIREN_FORCED_LANG=<en-US|en-GB> (optional; defaults to en-GB for b*, else en-US)
        //   SIREN_FORCED_TEXT=<text> (or SIREN_FORCED_TEXT_FILE=<path>; default SHORT_TEXT)
        //   SIREN_FORCED_TOKEN_IDX=<usize> (optional; auto-picks tightest edge token matching DELTA sign)
        //   SIREN_FORCED_DELTA_FRAMES=<i32> (non-zero, default -1)
        //   SIREN_FORCED_MAX_MARGIN=<f32> (default 0.01)
        //   SIREN_FORCED_OUT_WAV=<filename> (optional)
        let custom_cases: Vec<(String, String, Option<usize>, i32, Option<String>)> =
            if let Ok(voice) = std::env::var("SIREN_FORCED_VOICE") {
                let text = if let Ok(p) = std::env::var("SIREN_FORCED_TEXT_FILE") {
                    fs::read_to_string(&p).expect("read SIREN_FORCED_TEXT_FILE")
                } else {
                    std::env::var("SIREN_FORCED_TEXT").unwrap_or_else(|_| SHORT_TEXT.to_string())
                };
                let tok = std::env::var("SIREN_FORCED_TOKEN_IDX")
                    .ok()
                    .map(|s| s.parse::<usize>().expect("parse SIREN_FORCED_TOKEN_IDX"));
                let delta = std::env::var("SIREN_FORCED_DELTA_FRAMES")
                    .ok()
                    .map(|s| s.parse::<i32>().expect("parse SIREN_FORCED_DELTA_FRAMES"))
                    .unwrap_or(-1);
                let out_wav = std::env::var("SIREN_FORCED_OUT_WAV").ok();
                vec![(voice, text, tok, delta, out_wav)]
            } else {
                vec![
                    (
                        "af_kore".to_string(),
                        SHORT_TEXT.to_string(),
                        Some(19),
                        -1,
                        Some("af_kore_tok19_3to2.wav".to_string()),
                    ),
                    (
                        "af_sky".to_string(),
                        SHORT_TEXT.to_string(),
                        Some(20),
                        -1,
                        Some("af_sky_tok20_6to5.wav".to_string()),
                    ),
                    (
                        "am_liam".to_string(),
                        SHORT_TEXT.to_string(),
                        Some(20),
                        1,
                        Some("am_liam_tok20_2to3.wav".to_string()),
                    ),
                ]
            };

        let max_margin: f32 = std::env::var("SIREN_FORCED_MAX_MARGIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.01);

        let mut entries = Vec::new();
        let lang_override = std::env::var("SIREN_FORCED_LANG").ok();
        for (voice, text, tok_opt, delta_frames, wav_opt) in custom_cases {
            assert!(
                delta_frames != 0,
                "SIREN_FORCED_DELTA_FRAMES must be non-zero"
            );
            let lang = lang_override
                .as_deref()
                .unwrap_or(if voice.starts_with('b') {
                    "en-GB"
                } else {
                    "en-US"
                });
            let (phonemes, _) = fe
                .phonemize_for_language(text.trim(), lang)
                .expect("phonemize");
            let (tokens, _) = weights
                .assets
                .tokenize_with_pads(&phonemes)
                .expect("tokenize");
            let ph_chars: Vec<char> = phonemes.chars().collect();
            let n_tok = tokens.len();

            let bert = stages::run_bert(&pool, &weights.bert, &tokens);
            let tcnn = stages::run_text_cnn(&pool, &weights.text, &tokens);

            let style_row = weights
                .assets
                .select_style(&voice, n_tok - 2)
                .expect("select style");
            let style_dec = &style_row[..KOKORO_STYLE_DIM];
            let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

            let (pros_cpu, unrounded) = stages::run_prosody_with_forced_durations(
                &pool,
                &weights.prosody,
                &weights.text,
                &bert,
                &tcnn,
                n_tok,
                style_pred,
                1.0,
                None,
            )
            .expect("cpu prosody");

            let tok_idx = tok_opt.unwrap_or_else(|| {
                unrounded
                    .iter()
                    .enumerate()
                    .filter(|&(_, &u)| {
                        let frac = u - u.floor();
                        if delta_frames < 0 {
                            u >= 1.5 && frac >= 0.5
                        } else {
                            u >= 1.0 && frac < 0.5
                        }
                    })
                    .min_by(|(_, a), (_, b)| {
                        let ma = ((*a - a.floor()) - 0.5).abs();
                        let mb = ((*b - b.floor()) - 0.5).abs();
                        ma.total_cmp(&mb)
                    })
                    .map(|(i, _)| i)
                    .expect("no edge token found")
            });

            let cpu_dur = pros_cpu.durations[tok_idx];
            let forced_dur = (cpu_dur + delta_frames).max(1);
            let cpu_u = unrounded[tok_idx];
            let margin = ((cpu_u - cpu_u.floor()) - 0.5).abs();
            assert!(
                margin <= max_margin,
                "{voice} tok {tok_idx} margin {margin:.6} > {max_margin:.6}"
            );

            let mut forced = pros_cpu.durations.clone();
            forced[tok_idx] = forced_dur;
            let (pros_f, _) = stages::run_prosody_with_forced_durations(
                &pool,
                &weights.prosody,
                &weights.text,
                &bert,
                &tcnn,
                n_tok,
                style_pred,
                1.0,
                Some(&forced),
            )
            .expect("forced prosody");
            let (f0, n) = stages::run_f0n(
                &pool,
                &weights.f0n,
                &pros_f.shared,
                pros_f.n_frames,
                style_pred,
            );
            let (_, har, n_har) = stages::run_har_source(
                &pool,
                &stft,
                &weights.decoder.generator.m_source_weight,
                weights.decoder.generator.m_source_bias,
                &f0,
                None,
                42,
            )
            .expect("har");
            let spec = run_decoder_to_spec(
                &pool,
                &weights.decoder,
                &pros_f.asr,
                pros_f.n_frames,
                &f0,
                &n,
                &har,
                n_har,
                style_dec,
            );
            let pcm = run_istft(&pool, &stft, &spec, n_har);
            let wav_name = wav_opt
                .unwrap_or_else(|| format!("{voice}_tok{tok_idx}_{cpu_dur}to{forced_dur}.wav"));
            let wav_path = out_dir.join(&wav_name);
            write_wav(&wav_path, &pcm);

            let ph_ch = ph_chars
                .get(tok_idx.saturating_sub(1))
                .copied()
                .unwrap_or('?');
            let ref_samples = pros_cpu.n_frames * 600;
            let forced_samples = pcm.len();
            eprintln!(
                "wrote {} (voice={voice}, tok={tok_idx} '{ph_ch}', cpu_u={cpu_u:.6}, margin={margin:.6}, dur {cpu_dur}->{forced_dur}, samples={forced_samples}/{ref_samples})",
                wav_path.display()
            );
            entries.push(format!(
                "  {{\n    \"voice\": \"{voice}\",\n    \"token_idx\": {tok_idx},\n    \"token_id\": {},\n    \"phoneme\": \"{ph_ch}\",\n    \"cpu_unrounded\": {cpu_u:.6},\n    \"margin\": {margin:.6},\n    \"cpu_dur\": {cpu_dur},\n    \"forced_dur\": {forced_dur},\n    \"delta_frames\": {delta_frames},\n    \"ref_samples\": {ref_samples},\n    \"forced_samples\": {forced_samples},\n    \"wav\": \"{wav_name}\"\n  }}",
                tokens[tok_idx]
            ));
        }

        let json_path = out_dir.join("forced_refs.json");
        fs::write(&json_path, format!("[\n{}\n]\n", entries.join(",\n")))
            .expect("write forced_refs.json");
    }
}
