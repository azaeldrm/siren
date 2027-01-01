//! Soprano implementation of `siren_core::family::{Family, Model, Speech}`.
//!
//! Privacy: never logs or formats spoken text, normalized text, or token IDs.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteAbortSignal, RouteContext,
    Sentence, Speech, Step, Voice,
};
use siren_core::package::Package;
use siren_core::split::split_text_once;
use siren_core::timing;
use siren_core::wav::float_to_pcm16;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;

use super::lm::{
    SOPRANO_MAX_CHUNK_CHARS, SOPRANO_MAX_PROMPT_TEXT_TOKENS, SopranoLmSession,
    SopranoSamplingConfig, build_prompt_tokens, detect_hidden_state_loop, normalize_for_soprano,
    split_soprano_chunks, step_budget,
};
use super::pipeline::{SOPRANO_DEFAULT_FIRST_WINDOW_STEPS, SOPRANO_DEFAULT_WINDOW_STEPS};
use super::vocos::{VocosDecodeOptions, WindowedVocosDecoder};
use super::weights::{SOPRANO_FIXED_SPEED, SOPRANO_SAMPLE_RATE, SopranoAssets};

const SOPRANO_SPEED_TEST_TEXT: &str = "The quick brown fox jumps.";

static CLI_FIRST_GROUP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
static CLI_LATER_GROUP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Sets a process-wide CLI-only override for Soprano's first Vocos window size (steps).
///
/// Pass `None` to restore the default. Callers should reset to `None` before returning.
pub fn set_cli_first_group_override(steps: Option<usize>) {
    CLI_FIRST_GROUP_OVERRIDE.store(steps.unwrap_or(0), Ordering::Release);
}

/// Sets a process-wide CLI-only override for Soprano's steady-state Vocos window size (steps).
///
/// Pass `None` to restore the default. Callers should reset to `None` before returning.
pub fn set_cli_later_group_override(steps: Option<usize>) {
    CLI_LATER_GROUP_OVERRIDE.store(steps.unwrap_or(0), Ordering::Release);
}

fn effective_window_steps() -> (usize, usize) {
    let first = match CLI_FIRST_GROUP_OVERRIDE.load(Ordering::Acquire) {
        0 => SOPRANO_DEFAULT_FIRST_WINDOW_STEPS,
        n => n,
    };
    let later = match CLI_LATER_GROUP_OVERRIDE.load(Ordering::Acquire) {
        0 => SOPRANO_DEFAULT_WINDOW_STEPS,
        n => n,
    };
    (first, later)
}

/// Returns the singleton Soprano [`Family`] implementation for engine registration.
pub fn family() -> Arc<dyn Family> {
    Arc::new(SopranoFamily)
}

/// Soprano family descriptor registered in `siren-engine`.
pub struct SopranoFamily;

impl Family for SopranoFamily {
    fn id(&self) -> &'static str {
        "soprano"
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        SopranoAssets::check_package(package)
    }

    fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
        let mut out = Vec::new();
        if phone.has_cpu {
            out.push(Route::Cpu);
        }
        out
    }

    fn memory_bytes(&self, _package: &Package, route: Route) -> u64 {
        const MIB: u64 = 1024 * 1024;
        // Phone load-peak RAM measurement (out-accept-speed CLI peak VmHWM = 169.6 MiB).
        match route {
            Route::Cpu => 170 * MIB,
            Route::Npu | Route::Gpu | Route::Auto => 0,
        }
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        match ctx.route {
            Route::Cpu => {
                if ctx.abort_signal.is_aborted() {
                    return Err(SirenError::cancelled());
                }
                let assets = Arc::new(SopranoAssets::load_package(package)?);
                if ctx.abort_signal.is_aborted() {
                    return Err(SirenError::cancelled());
                }
                let info = ModelInfo::from_package(
                    package,
                    SOPRANO_SAMPLE_RATE,
                    SOPRANO_FIXED_SPEED,
                    SOPRANO_FIXED_SPEED,
                );
                let threads = ctx.threads.clamp(1, 8) as usize;
                let runner = Arc::new(CpuSopranoRunner::new(
                    assets,
                    threads,
                    Arc::clone(&ctx.abort_signal),
                ));
                Ok(Box::new(SopranoEngineModel::from_runner(info, runner)))
            }
            Route::Npu | Route::Gpu | Route::Auto => Err(SirenError::hardware_failed(format!(
                "soprano: route '{}' is not supported by this build",
                ctx.route
            ))),
        }
    }
}

/// One normalized, tokenized synthesis chunk queued for Soprano generation.
///
/// Its `Debug` implementation intentionally omits `text` and `prompt_tokens`
/// values to preserve privacy.
#[derive(Clone, PartialEq, Eq)]
pub struct SopranoChunk {
    pub text: String,
    pub prompt_tokens: Vec<i32>,
    pub max_steps: usize,
    pub retried_split: bool,
}

impl fmt::Debug for SopranoChunk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SopranoChunk")
            .field("text_len", &self.text.len())
            .field("prompt_len", &self.prompt_tokens.len())
            .field("max_steps", &self.max_steps)
            .field("retried_split", &self.retried_split)
            .finish()
    }
}

/// Stateful per-chunk LM + windowed Vocos execution session behind [`SopranoRunner`].
pub trait SopranoChunkSession: Send {
    /// Generates one LM token and writes its predicting hidden state into `h_out[..d_model]`.
    /// Returns `Ok(None)` when EOS or KV capacity is reached.
    fn step_lm(&mut self, h_out: &mut [f32]) -> SirenResult<Option<i32>>;

    /// Pushes one hidden-state frame into the streaming Vocos decoder and appends any newly
    /// ready finalized PCM samples to `out_pcm`. Returns samples appended.
    fn push_and_decode_ready(&mut self, h: &[f32], out_pcm: &mut Vec<f32>) -> SirenResult<usize>;

    /// Flushes all remaining Vocos frames and the streaming ISTFT tail into `out_pcm`.
    fn finish_chunk(&mut self, out_pcm: &mut Vec<f32>) -> SirenResult<usize>;

    /// Number of input steps already emitted through Vocos in the current chunk.
    fn emitted_input_steps(&self) -> usize;
}

/// Execution backend abstraction for [`SopranoEngineModel`] (CPU implementation and test mocks).
pub trait SopranoRunner: Send + Sync {
    /// Hidden-state dimension (`d_model`) emitted by each LM step.
    fn hidden_dim(&self) -> usize;

    /// Returns `true` when the engine has requested cooperative route abort.
    fn is_aborted(&self) -> bool {
        false
    }

    /// Normalizes and splits one sentence into bounded Soprano chunks.
    /// Returns `(chunks, unknown_symbols_count)`.
    fn prepare_chunks(&self, sentence_text: &str) -> SirenResult<(Vec<SopranoChunk>, usize)>;

    /// Builds a single chunk from an already-normalized sub-piece (used on split-retry).
    /// Returns `Ok(None)` if the piece produces no valid prompt tokens or zero step budget.
    fn build_chunk(&self, text: &str, retried_split: bool) -> SirenResult<Option<SopranoChunk>>;

    /// Starts a fresh LM + Vocos session for `chunk`.
    fn new_session(&self, chunk: &SopranoChunk) -> SirenResult<Box<dyn SopranoChunkSession>>;

    /// Rebuilds an exact LM + Vocos session from saved tokens and hidden states for bit-identical
    /// mid-sentence resume.
    fn rebuild_session(
        &self,
        chunk: &SopranoChunk,
        prior_gen_tokens: &[i32],
        prior_hidden_states: &[f32],
        expected_emitted_input_steps: usize,
    ) -> SirenResult<Box<dyn SopranoChunkSession>>;
}

/// CPU [`SopranoRunner`] using Qwen3 Q8_0 LM + windowed F16 Vocos decoder.
pub struct CpuSopranoRunner {
    assets: Arc<SopranoAssets>,
    pool: Arc<CpuPool>,
    sampling: SopranoSamplingConfig,
    vocos_opts: VocosDecodeOptions,
    first_window_steps: usize,
    window_steps: usize,
    abort_signal: Arc<RouteAbortSignal>,
}

impl CpuSopranoRunner {
    pub fn new(
        assets: Arc<SopranoAssets>,
        threads: usize,
        abort_signal: Arc<RouteAbortSignal>,
    ) -> Self {
        let (first_window_steps, window_steps) = effective_window_steps();
        Self {
            assets,
            pool: Arc::new(CpuPool::new(threads.max(1))),
            sampling: SopranoSamplingConfig::publisher_default(),
            vocos_opts: VocosDecodeOptions::default(),
            first_window_steps,
            window_steps,
            abort_signal,
        }
    }

    fn build_chunk_inner(
        &self,
        text: &str,
        retried_split: bool,
    ) -> SirenResult<Option<SopranoChunk>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let encoded = self.assets.tokenizer.encode(trimmed);
        if encoded.is_empty() {
            return Ok(None);
        }
        let prompt_tokens = build_prompt_tokens(&self.assets, trimmed)?;
        let text_tok_len = prompt_tokens.len().saturating_sub(3);
        let max_steps = step_budget(
            text_tok_len,
            prompt_tokens.len(),
            self.assets.backbone_config.context_length,
        );
        if max_steps == 0 {
            return Ok(None);
        }
        Ok(Some(SopranoChunk {
            text: trimmed.to_owned(),
            prompt_tokens,
            max_steps,
            retried_split,
        }))
    }
}

struct CpuSopranoChunkSession {
    assets: Arc<SopranoAssets>,
    pool: Arc<CpuPool>,
    lm: SopranoLmSession,
    decoder: WindowedVocosDecoder,
}

impl SopranoChunkSession for CpuSopranoChunkSession {
    fn step_lm(&mut self, h_out: &mut [f32]) -> SirenResult<Option<i32>> {
        self.lm.step_into(&self.assets, &self.pool, h_out)
    }

    fn push_and_decode_ready(&mut self, h: &[f32], out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
        self.decoder.push_hidden_state(h)?;
        self.decoder
            .decode_ready(&self.assets.vocos, &self.pool, out_pcm)
    }

    fn finish_chunk(&mut self, out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
        self.decoder.finish(&self.assets.vocos, &self.pool, out_pcm)
    }

    fn emitted_input_steps(&self) -> usize {
        self.decoder.emitted_input_steps()
    }
}

impl SopranoRunner for CpuSopranoRunner {
    fn hidden_dim(&self) -> usize {
        self.assets.backbone_config.d_model
    }

    fn is_aborted(&self) -> bool {
        self.abort_signal.is_aborted()
    }

    fn prepare_chunks(&self, sentence_text: &str) -> SirenResult<(Vec<SopranoChunk>, usize)> {
        let trimmed = sentence_text.trim();
        if trimmed.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let (norm, unknown_symbols) = normalize_for_soprano(trimmed);
        if norm.trim().is_empty() {
            return Ok((Vec::new(), unknown_symbols));
        }
        let pieces = split_soprano_chunks(
            &norm,
            &self.assets.tokenizer,
            SOPRANO_MAX_CHUNK_CHARS,
            SOPRANO_MAX_PROMPT_TEXT_TOKENS,
        );
        let mut chunks = Vec::with_capacity(pieces.len());
        for piece in pieces {
            if let Some(chunk) = self.build_chunk_inner(&piece, false)? {
                chunks.push(chunk);
            }
        }
        Ok((chunks, unknown_symbols))
    }

    fn build_chunk(&self, text: &str, retried_split: bool) -> SirenResult<Option<SopranoChunk>> {
        self.build_chunk_inner(text, retried_split)
    }

    fn new_session(&self, chunk: &SopranoChunk) -> SirenResult<Box<dyn SopranoChunkSession>> {
        let ctx_len = self.assets.backbone_config.context_length;
        let kv_cap = chunk
            .prompt_tokens
            .len()
            .saturating_add(chunk.max_steps)
            .min(ctx_len);
        let lm = SopranoLmSession::prefill_with_capacity(
            &self.assets,
            &self.pool,
            &chunk.prompt_tokens,
            self.sampling,
            kv_cap,
        )?;
        timing::record(
            "soprano_lm_prefill",
            lm.prefill_ms(),
            0.0,
            chunk.prompt_tokens.len(),
        );
        let decoder = WindowedVocosDecoder::new(
            &self.assets.vocos,
            self.first_window_steps,
            self.window_steps,
            self.vocos_opts,
        )?;
        Ok(Box::new(CpuSopranoChunkSession {
            assets: Arc::clone(&self.assets),
            pool: Arc::clone(&self.pool),
            lm,
            decoder,
        }))
    }

    fn rebuild_session(
        &self,
        chunk: &SopranoChunk,
        prior_gen_tokens: &[i32],
        prior_hidden_states: &[f32],
        expected_emitted_input_steps: usize,
    ) -> SirenResult<Box<dyn SopranoChunkSession>> {
        let d = self.assets.backbone_config.d_model;
        let expected_len = prior_gen_tokens
            .len()
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("soprano: resume hidden state size overflow"))?;
        if prior_hidden_states.len() != expected_len {
            return Err(SirenError::invalid_use(format!(
                "soprano: resume hidden state length ({}) != tokens ({}) * d_model ({d})",
                prior_hidden_states.len(),
                prior_gen_tokens.len()
            )));
        }
        let ctx_len = self.assets.backbone_config.context_length;
        let kv_cap = chunk
            .prompt_tokens
            .len()
            .saturating_add(chunk.max_steps)
            .min(ctx_len);
        let lm = SopranoLmSession::rebuild_from_tokens_with_capacity(
            &self.assets,
            &self.pool,
            &chunk.prompt_tokens,
            prior_gen_tokens,
            self.sampling,
            kv_cap,
        )?;
        timing::record(
            "soprano_lm_prefill",
            lm.prefill_ms(),
            0.0,
            chunk.prompt_tokens.len() + prior_gen_tokens.len(),
        );
        let mut decoder = WindowedVocosDecoder::new(
            &self.assets.vocos,
            self.first_window_steps,
            self.window_steps,
            self.vocos_opts,
        )?;
        let mut discard_pcm = Vec::new();
        for frame in prior_hidden_states.chunks_exact(d) {
            decoder.push_hidden_state(frame)?;
        }
        decoder.decode_ready(&self.assets.vocos, &self.pool, &mut discard_pcm)?;
        if decoder.emitted_input_steps() != expected_emitted_input_steps {
            return Err(SirenError::invalid_use(format!(
                "soprano: resume emitted_input_steps ({}) != expected ({expected_emitted_input_steps})",
                decoder.emitted_input_steps()
            )));
        }
        Ok(Box::new(CpuSopranoChunkSession {
            assets: Arc::clone(&self.assets),
            pool: Arc::clone(&self.pool),
            lm,
            decoder,
        }))
    }
}

/// Soprano [`Model`] backed by any [`SopranoRunner`] implementation.
pub struct SopranoEngineModel {
    info: ModelInfo,
    runner: Arc<dyn SopranoRunner>,
}

impl SopranoEngineModel {
    pub fn from_runner(info: ModelInfo, runner: Arc<dyn SopranoRunner>) -> Self {
        Self { info, runner }
    }

    fn validate_request(&self, voice: &Voice, speed: f32) -> SirenResult<()> {
        self.info.validate_speed(speed)?;
        if self.info.find_voice(&voice.id).is_none() {
            return Err(SirenError::invalid_use(format!(
                "soprano: unknown voice '{}'",
                voice.id
            )));
        }
        Ok(())
    }
}

impl Model for SopranoEngineModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn speed_test_text(&self) -> &str {
        SOPRANO_SPEED_TEST_TEXT
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        self.validate_request(voice, speed)?;
        let (chunks, unknown_pending) = self.runner.prepare_chunks(&sentence.text)?;
        let d_model = self.runner.hidden_dim();
        Ok(Box::new(SopranoSpeech {
            runner: Arc::clone(&self.runner),
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            state: SopranoProgressState {
                chunks,
                chunk_idx: 0,
                gen_tokens: Vec::new(),
                hidden_states: Vec::new(),
                emitted_input_steps: 0,
                chunk_emitted_audio: false,
                unknown_pending,
                samples_delivered: 0,
            },
            session: None,
            h_step: vec![0.0f32; d_model],
            pcm_f32: Vec::new(),
            pcm_i16: Vec::new(),
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        if progress.family_id != "soprano" {
            return Err(SirenError::invalid_use(format!(
                "soprano: cannot resume progress from family '{}'",
                progress.family_id
            )));
        }
        self.validate_request(&progress.voice, progress.speed)?;
        if progress.samples_delivered < 0 {
            return Err(SirenError::invalid_use(format!(
                "soprano: negative progress samples_delivered ({})",
                progress.samples_delivered
            )));
        }
        let d_model = self.runner.hidden_dim();
        let state = match progress.state_as::<SopranoProgressState>() {
            Some(s) => {
                if s.samples_delivered != progress.samples_delivered {
                    return Err(SirenError::invalid_use(format!(
                        "soprano: resume samples_delivered mismatch ({} != {})",
                        s.samples_delivered, progress.samples_delivered
                    )));
                }
                s.clone()
            }
            None => {
                if progress.state.is_some() {
                    return Err(SirenError::invalid_use(
                        "soprano: mismatched progress payload type",
                    ));
                }
                if progress.samples_delivered > 0 {
                    return Err(SirenError::invalid_use(
                        "soprano: missing progress payload for mid-sentence resume",
                    ));
                }
                let (chunks, unknown_pending) =
                    self.runner.prepare_chunks(&progress.sentence.text)?;
                SopranoProgressState {
                    chunks,
                    chunk_idx: 0,
                    gen_tokens: Vec::new(),
                    hidden_states: Vec::new(),
                    emitted_input_steps: 0,
                    chunk_emitted_audio: false,
                    unknown_pending,
                    samples_delivered: 0,
                }
            }
        };

        if state.chunk_idx > state.chunks.len() {
            return Err(SirenError::invalid_use(format!(
                "soprano: resume chunk_idx ({}) exceeds chunk count ({})",
                state.chunk_idx,
                state.chunks.len()
            )));
        }
        let expected_h = state
            .gen_tokens
            .len()
            .checked_mul(d_model)
            .ok_or_else(|| SirenError::invalid_use("soprano: resume hidden state overflow"))?;
        if state.hidden_states.len() != expected_h {
            return Err(SirenError::invalid_use(format!(
                "soprano: inconsistent resume hidden state length ({} != {expected_h})",
                state.hidden_states.len()
            )));
        }
        if state.gen_tokens.is_empty() && state.emitted_input_steps > 0 {
            return Err(SirenError::invalid_use(
                "soprano: resume emitted_input_steps > 0 with no generated tokens",
            ));
        }
        if state.emitted_input_steps > 0 && !state.chunk_emitted_audio {
            return Err(SirenError::invalid_use(
                "soprano: resume emitted_input_steps > 0 without chunk_emitted_audio",
            ));
        }

        let session = if !state.gen_tokens.is_empty() && state.chunk_idx < state.chunks.len() {
            let chunk = &state.chunks[state.chunk_idx];
            Some(self.runner.rebuild_session(
                chunk,
                &state.gen_tokens,
                &state.hidden_states,
                state.emitted_input_steps,
            )?)
        } else {
            None
        };

        Ok(Box::new(SopranoSpeech {
            runner: Arc::clone(&self.runner),
            sentence: progress.sentence.clone(),
            voice: progress.voice.clone(),
            speed: progress.speed,
            state,
            session,
            h_step: vec![0.0f32; d_model],
            pcm_f32: Vec::new(),
            pcm_i16: Vec::new(),
        }))
    }
}

/// Processor-independent state snapshot enabling bit-identical mid-sentence resume.
///
/// Its `Debug` implementation intentionally omits spoken text and token values.
#[derive(Clone)]
pub struct SopranoProgressState {
    pub chunks: Vec<SopranoChunk>,
    pub chunk_idx: usize,
    pub gen_tokens: Vec<i32>,
    pub hidden_states: Vec<f32>,
    pub emitted_input_steps: usize,
    pub chunk_emitted_audio: bool,
    pub unknown_pending: usize,
    pub samples_delivered: i64,
}

impl fmt::Debug for SopranoProgressState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SopranoProgressState")
            .field("chunks_len", &self.chunks.len())
            .field("chunk_idx", &self.chunk_idx)
            .field("gen_tokens_len", &self.gen_tokens.len())
            .field("hidden_states_len", &self.hidden_states.len())
            .field("emitted_input_steps", &self.emitted_input_steps)
            .field("chunk_emitted_audio", &self.chunk_emitted_audio)
            .field("unknown_pending", &self.unknown_pending)
            .field("samples_delivered", &self.samples_delivered)
            .finish()
    }
}

struct SopranoSpeech {
    runner: Arc<dyn SopranoRunner>,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    state: SopranoProgressState,
    session: Option<Box<dyn SopranoChunkSession>>,
    h_step: Vec<f32>,
    pcm_f32: Vec<f32>,
    pcm_i16: Vec<i16>,
}

impl SopranoSpeech {
    fn reset_chunk_runtime(&mut self) {
        self.state.gen_tokens.clear();
        self.state.hidden_states.clear();
        self.state.emitted_input_steps = 0;
        self.state.chunk_emitted_audio = false;
        self.session = None;
    }

    fn emit_f32_samples(&mut self, sink: &mut dyn AudioSink) {
        if self.pcm_f32.is_empty() {
            return;
        }
        self.pcm_i16.clear();
        self.pcm_i16.reserve(self.pcm_f32.len());
        for &s in &self.pcm_f32 {
            self.pcm_i16.push(float_to_pcm16(s));
        }
        sink.emit(&self.pcm_i16);
        let added = i64::try_from(self.pcm_i16.len()).unwrap_or(i64::MAX);
        self.state.samples_delivered = self.state.samples_delivered.saturating_add(added);
        self.state.chunk_emitted_audio = true;
    }

    fn try_split_current_chunk(&mut self) -> SirenResult<bool> {
        let chunk = &self.state.chunks[self.state.chunk_idx];
        if chunk.retried_split
            || self.state.chunk_emitted_audio
            || self.state.emitted_input_steps > 0
        {
            return Ok(false);
        }
        let Some(pair) = split_text_once(&chunk.text) else {
            return Ok(false);
        };
        let left_text = pair.first.slice(&chunk.text).trim();
        let right_text = pair.second.slice(&chunk.text).trim();
        if left_text.is_empty() || right_text.is_empty() {
            return Ok(false);
        }
        let Some(left_chunk) = self.runner.build_chunk(left_text, true)? else {
            return Ok(false);
        };
        let Some(right_chunk) = self.runner.build_chunk(right_text, true)? else {
            return Ok(false);
        };
        let idx = self.state.chunk_idx;
        self.state.chunks[idx] = left_chunk;
        self.state.chunks.insert(idx + 1, right_chunk);
        self.reset_chunk_runtime();
        Ok(true)
    }

    fn finish_current_chunk(
        &mut self,
        sink: &mut dyn AudioSink,
        unk: i32,
        record_timing: bool,
    ) -> SirenResult<Step> {
        if let Some(session) = self.session.as_mut() {
            self.pcm_f32.clear();
            let t_vocos = record_timing.then(Instant::now);
            let n_tail = session.finish_chunk(&mut self.pcm_f32)?;
            if let Some(t0) = t_vocos {
                timing::record(
                    "soprano_vocos",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    0.0,
                    n_tail,
                );
            }
            if n_tail > 0 {
                self.emit_f32_samples(sink);
            }
        }
        self.state.chunk_idx += 1;
        self.reset_chunk_runtime();
        self.state.unknown_pending = 0;
        if self.state.chunk_idx >= self.state.chunks.len() {
            Ok(Step::done(unk))
        } else {
            Ok(Step::more(unk))
        }
    }
}

impl Speech for SopranoSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        let unk = i32::try_from(self.state.unknown_pending).unwrap_or(i32::MAX);
        if self.state.chunk_idx >= self.state.chunks.len() {
            self.state.unknown_pending = 0;
            return Ok(Step::done(unk));
        }

        if self.runner.is_aborted() {
            return Err(SirenError::cancelled());
        }

        if self.session.is_none() {
            let chunk = &self.state.chunks[self.state.chunk_idx];
            self.session = Some(self.runner.new_session(chunk)?);
        }

        let max_steps = self.state.chunks[self.state.chunk_idx].max_steps;
        let record_timing = timing::is_enabled();
        let mut lm_steps_run = 0usize;
        let mut lm_ms = 0.0f64;

        loop {
            if self.runner.is_aborted() {
                return Err(SirenError::cancelled());
            }

            if self.state.gen_tokens.len() >= max_steps {
                if record_timing && lm_steps_run > 0 {
                    timing::record("soprano_lm", lm_ms, 0.0, lm_steps_run);
                }
                if self.try_split_current_chunk()? {
                    self.state.unknown_pending = 0;
                    return Ok(Step::more(unk));
                }
                return self.finish_current_chunk(sink, unk, record_timing);
            }

            let t_lm = record_timing.then(Instant::now);
            let next_tok = {
                let session = self
                    .session
                    .as_mut()
                    .ok_or_else(|| SirenError::internal("soprano: missing active chunk session"))?;
                session.step_lm(&mut self.h_step)?
            };
            if let Some(t0) = t_lm {
                lm_ms += t0.elapsed().as_secs_f64() * 1000.0;
                lm_steps_run += 1;
            }

            match next_tok {
                Some(tok) => {
                    self.pcm_f32.clear();
                    let t_vocos = record_timing.then(Instant::now);
                    let (n_samples, emitted_steps) = {
                        let session = self.session.as_mut().ok_or_else(|| {
                            SirenError::internal("soprano: missing active chunk session")
                        })?;
                        let n = session.push_and_decode_ready(&self.h_step, &mut self.pcm_f32)?;
                        (n, session.emitted_input_steps())
                    };
                    if let Some(t0) = t_vocos
                        && n_samples > 0
                    {
                        timing::record(
                            "soprano_vocos",
                            t0.elapsed().as_secs_f64() * 1000.0,
                            0.0,
                            n_samples,
                        );
                    }

                    // Commit LM + Vocos progress together only after both succeed so any
                    // route failure before emission replays cleanly on resume().
                    self.state.gen_tokens.push(tok);
                    self.state.hidden_states.extend_from_slice(&self.h_step);
                    self.state.emitted_input_steps = emitted_steps;

                    let d_model = self.h_step.len();
                    let loop_detected = if d_model >= 64 && self.state.gen_tokens.len() >= 18 {
                        let tail_start = (self.state.gen_tokens.len() - 18) * d_model;
                        detect_hidden_state_loop(&self.state.hidden_states[tail_start..], d_model)
                    } else {
                        false
                    };

                    if loop_detected {
                        if record_timing && lm_steps_run > 0 {
                            timing::record("soprano_lm", lm_ms, 0.0, lm_steps_run);
                        }
                        if n_samples > 0 {
                            self.emit_f32_samples(sink);
                        }
                        if self.try_split_current_chunk()? {
                            self.state.unknown_pending = 0;
                            return Ok(Step::more(unk));
                        }
                        return self.finish_current_chunk(sink, unk, record_timing);
                    }

                    if n_samples > 0 {
                        if record_timing && lm_steps_run > 0 {
                            timing::record("soprano_lm", lm_ms, 0.0, lm_steps_run);
                        }
                        self.emit_f32_samples(sink);
                        self.state.unknown_pending = 0;
                        return Ok(Step::more(unk));
                    }
                }
                None => {
                    if record_timing && lm_steps_run > 0 {
                        timing::record("soprano_lm", lm_ms, 0.0, lm_steps_run);
                    }
                    return self.finish_current_chunk(sink, unk, record_timing);
                }
            }
        }
    }

    fn progress(&self) -> Progress {
        Progress {
            family_id: "soprano".to_string(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.state.samples_delivered,
            state: Some(Arc::new(self.state.clone())),
        }
    }
}
