//! Phonon implementation of `siren_core::family::{Family, Model, Speech}`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteContext, Sentence, Speech,
    Step, Voice,
};
use siren_core::package::Package;
use siren_core::split::split_text_once;
use siren_core::wav::float_to_pcm16;
use siren_core::{SirenError, SirenResult};

use super::model::{
    CpuPhononRunner, PHONON_LATENT_DIM, PhononChunk, PhononChunkSession, PhononRunner,
    chunk_budget, count_words, frames_after_eos, sample_gaussian_noise,
};
use super::weights::PhononAssets;

/// Phonon operates at fixed speed `1.0`.
pub const PHONON_FIXED_SPEED: f32 = 1.0;
const PHONON_SPEED_TEST_TEXT: &str = "The quick brown fox jumps.";
/// Default frame count decoded in the first streaming group (80 ms/frame).
/// Two frames (160 ms of initial audio) give a ~3.3x buffer-to-step margin on phone CPU
/// with zero playback gaps while keeping first-audio latency under 40 ms.
pub const PHONON_DEFAULT_FIRST_GROUP_FRAMES: usize = 2;
/// Default frame count decoded in subsequent streaming groups.
pub const PHONON_DEFAULT_LATER_GROUP_FRAMES: usize = 4;

static CLI_FIRST_GROUP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);
static CLI_LATER_GROUP_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Sets a process-wide CLI-only override for Phonon's first streaming group size (frames).
///
/// Pass `None` to restore the default. Callers should reset to `None` before returning.
pub fn set_cli_first_group_override(frames: Option<usize>) {
    CLI_FIRST_GROUP_OVERRIDE.store(frames.unwrap_or(0), Ordering::Release);
}

/// Sets a process-wide CLI-only override for Phonon's steady-state streaming group size (frames).
///
/// Pass `None` to restore the default. Callers should reset to `None` before returning.
pub fn set_cli_later_group_override(frames: Option<usize>) {
    CLI_LATER_GROUP_OVERRIDE.store(frames.unwrap_or(0), Ordering::Release);
}

pub(crate) fn effective_group_sizes() -> (usize, usize) {
    let first = match CLI_FIRST_GROUP_OVERRIDE.load(Ordering::Acquire) {
        0 => PHONON_DEFAULT_FIRST_GROUP_FRAMES,
        n => n,
    };
    let later = match CLI_LATER_GROUP_OVERRIDE.load(Ordering::Acquire) {
        0 => PHONON_DEFAULT_LATER_GROUP_FRAMES,
        n => n,
    };
    (first, later)
}

/// Returns the singleton Phonon [`Family`] implementation for engine registration.
pub fn family() -> Arc<dyn Family> {
    Arc::new(PhononFamily)
}

/// Phonon family descriptor registered in `siren-engine`.
pub struct PhononFamily;

impl Family for PhononFamily {
    fn id(&self) -> &'static str {
        "phonon"
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        PhononAssets::check_package(package)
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
        // Phone load-peak RAM measurement (out-accept-speed CLI peak VmHWM = 186.4 MiB).
        match route {
            Route::Cpu => 187 * MIB,
            Route::Npu | Route::Gpu | Route::Auto => 0,
        }
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        match ctx.route {
            Route::Cpu => {
                let assets = Arc::new(PhononAssets::load_package(package)?);
                let info = ModelInfo::from_package(
                    package,
                    assets.config.sample_rate as i32,
                    PHONON_FIXED_SPEED,
                    PHONON_FIXED_SPEED,
                );
                let threads = ctx.threads.clamp(1, 8) as usize;
                let runner = Arc::new(CpuPhononRunner::new(assets, threads));
                Ok(Box::new(PhononEngineModel::from_runner(info, runner)))
            }
            Route::Npu | Route::Gpu | Route::Auto => Err(SirenError::hardware_failed(format!(
                "phonon: route '{}' is not supported by this build",
                ctx.route
            ))),
        }
    }
}

/// Phonon [`Model`] backed by any [`PhononRunner`] implementation.
pub struct PhononEngineModel {
    info: ModelInfo,
    runner: Arc<dyn PhononRunner>,
}

impl PhononEngineModel {
    pub fn from_runner(info: ModelInfo, runner: Arc<dyn PhononRunner>) -> Self {
        Self { info, runner }
    }

    fn validate_request(&self, voice: &Voice, speed: f32) -> SirenResult<()> {
        self.info.validate_speed(speed)?;
        if !self.runner.has_voice(&voice.id) {
            return Err(SirenError::invalid_use(format!(
                "phonon: unknown voice '{}'",
                voice.id
            )));
        }
        Ok(())
    }
}

impl Model for PhononEngineModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn speed_test_text(&self) -> &str {
        PHONON_SPEED_TEST_TEXT
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        self.validate_request(voice, speed)?;
        let (chunks, unknown_pending) = self.runner.prepare_and_tokenize(&sentence.text);
        Ok(Box::new(PhononSpeech {
            runner: Arc::clone(&self.runner),
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            state: PhononProgressState {
                chunks,
                chunk_idx: 0,
                generated_latents: Vec::new(),
                step_idx: 0,
                eos_step: None,
                frames_delivered_in_chunk: 0,
                emitted_first_group: false,
                unknown_pending,
                samples_delivered: 0,
            },
            session: None,
            noise_buf: [0.0f32; PHONON_LATENT_DIM],
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        if progress.family_id != "phonon" {
            return Err(SirenError::invalid_use(format!(
                "phonon: cannot resume progress from family '{}'",
                progress.family_id
            )));
        }
        self.validate_request(&progress.voice, progress.speed)?;
        let state = match progress.state_as::<PhononProgressState>() {
            Some(s) => s.clone(),
            None => {
                if progress.samples_delivered > 0 {
                    return Err(SirenError::invalid_use(
                        "phonon: missing progress payload for mid-sentence resume",
                    ));
                }
                let (chunks, unknown_pending) =
                    self.runner.prepare_and_tokenize(&progress.sentence.text);
                PhononProgressState {
                    chunks,
                    chunk_idx: 0,
                    generated_latents: Vec::new(),
                    step_idx: 0,
                    eos_step: None,
                    frames_delivered_in_chunk: 0,
                    emitted_first_group: false,
                    unknown_pending,
                    samples_delivered: 0,
                }
            }
        };
        let session = if !state.generated_latents.is_empty() && state.chunk_idx < state.chunks.len()
        {
            let chunk = &state.chunks[state.chunk_idx];
            Some(self.runner.rebuild_session(
                &progress.voice.id,
                &chunk.tokens,
                &state.generated_latents,
                state.frames_delivered_in_chunk,
            )?)
        } else {
            None
        };
        Ok(Box::new(PhononSpeech {
            runner: Arc::clone(&self.runner),
            sentence: progress.sentence.clone(),
            voice: progress.voice.clone(),
            speed: progress.speed,
            state,
            session,
            noise_buf: [0.0f32; PHONON_LATENT_DIM],
        }))
    }
}

/// Processor-independent state snapshot enabling bit-identical resume.
#[derive(Debug, Clone)]
pub struct PhononProgressState {
    pub chunks: Vec<PhononChunk>,
    pub chunk_idx: usize,
    pub generated_latents: Vec<f32>,
    pub step_idx: usize,
    pub eos_step: Option<usize>,
    pub frames_delivered_in_chunk: usize,
    pub emitted_first_group: bool,
    pub unknown_pending: usize,
    pub samples_delivered: i64,
}

struct PhononSpeech {
    runner: Arc<dyn PhononRunner>,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    state: PhononProgressState,
    session: Option<Box<dyn PhononChunkSession>>,
    noise_buf: [f32; PHONON_LATENT_DIM],
}

impl PhononSpeech {
    fn reset_chunk_runtime(&mut self) {
        self.state.generated_latents.clear();
        self.state.step_idx = 0;
        self.state.eos_step = None;
        self.state.frames_delivered_in_chunk = 0;
        self.state.emitted_first_group = false;
        self.session = None;
    }

    fn flush_buffered(&mut self, sink: &mut dyn AudioSink) -> SirenResult<()> {
        let total_kept = self.state.generated_latents.len() / PHONON_LATENT_DIM;
        let delivered = self.state.frames_delivered_in_chunk;
        if delivered >= total_kept {
            return Ok(());
        }
        let n_frames = total_kept - delivered;
        let start = delivered * PHONON_LATENT_DIM;
        let end = total_kept * PHONON_LATENT_DIM;
        let session = self
            .session
            .as_mut()
            .ok_or_else(|| SirenError::internal("phonon: missing session while decoding"))?;
        let pcm_f32 = session.decode_frames(&self.state.generated_latents[start..end], n_frames)?;
        let pcm_i16: Vec<i16> = pcm_f32.into_iter().map(float_to_pcm16).collect();
        sink.emit(&pcm_i16);
        self.state.samples_delivered += pcm_i16.len() as i64;
        self.state.frames_delivered_in_chunk = total_kept;
        self.state.emitted_first_group = true;
        Ok(())
    }

    fn try_split_current_chunk(&mut self) -> bool {
        let chunk = &self.state.chunks[self.state.chunk_idx];
        if chunk.retried_split || self.state.frames_delivered_in_chunk > 0 {
            return false;
        }
        let Some(pair) = split_text_once(&chunk.text) else {
            return false;
        };
        let left_text = pair.first.slice(&chunk.text).to_owned();
        let right_text = pair.second.slice(&chunk.text).to_owned();
        let left_tokens = self.runner.tokenize_text(&left_text);
        let right_tokens = self.runner.tokenize_text(&right_text);
        if left_tokens.is_empty() || right_tokens.is_empty() {
            return false;
        }
        let idx = self.state.chunk_idx;
        self.state.chunks[idx] = PhononChunk {
            text: left_text,
            tokens: left_tokens,
            retried_split: true,
        };
        self.state.chunks.insert(
            idx + 1,
            PhononChunk {
                text: right_text,
                tokens: right_tokens,
                retried_split: true,
            },
        );
        self.reset_chunk_runtime();
        true
    }
}

impl Speech for PhononSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        let unk = self.state.unknown_pending as i32;
        if self.state.chunk_idx >= self.state.chunks.len() {
            self.state.unknown_pending = 0;
            return Ok(Step::done(unk));
        }

        let (first_group, later_group) = effective_group_sizes();
        let target_group = if !self.state.emitted_first_group {
            first_group
        } else {
            later_group
        };
        let chunk_idx = self.state.chunk_idx;
        let chunk_tokens = self.state.chunks[chunk_idx].tokens.clone();
        let budget = chunk_budget(chunk_tokens.len());
        let tail_frames = frames_after_eos(count_words(&self.state.chunks[chunk_idx].text));
        let noise_std = self.runner.default_temp().max(0.0).sqrt();
        let seed = self.runner.default_seed();

        if self.session.is_none() {
            self.session = Some(self.runner.new_session(&self.voice.id, &chunk_tokens)?);
        }

        let mut chunk_finished = false;
        while (self.state.generated_latents.len() / PHONON_LATENT_DIM)
            - self.state.frames_delivered_in_chunk
            < target_group
        {
            if self.state.step_idx >= budget {
                if self.try_split_current_chunk() {
                    // Restart cleanly on the left half within the next bounded step.
                    self.state.unknown_pending = 0;
                    return Ok(Step::more(unk));
                }
                chunk_finished = true;
                break;
            }

            let step_idx = self.state.step_idx;
            sample_gaussian_noise(seed, chunk_idx, step_idx, noise_std, &mut self.noise_buf);
            let session = self
                .session
                .as_mut()
                .ok_or_else(|| SirenError::internal("phonon: missing active chunk session"))?;
            let out = session.step_frame(&self.noise_buf)?;
            self.state.step_idx += 1;

            if self.state.eos_step.is_none() && out.is_eos {
                self.state.eos_step = Some(step_idx);
            }
            if let Some(es) = self.state.eos_step
                && step_idx >= es + tail_frames
            {
                // Stopping frame is discarded.
                chunk_finished = true;
                break;
            }
            self.state.generated_latents.extend_from_slice(&out.latent);
        }

        self.flush_buffered(sink)?;
        self.state.unknown_pending = 0;

        if chunk_finished {
            self.state.chunk_idx += 1;
            self.reset_chunk_runtime();
        }

        if self.state.chunk_idx >= self.state.chunks.len() {
            Ok(Step::done(unk))
        } else {
            Ok(Step::more(unk))
        }
    }

    fn progress(&self) -> Progress {
        Progress {
            family_id: "phonon".to_owned(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.state.samples_delivered,
            state: Some(Arc::new(self.state.clone())),
        }
    }
}
