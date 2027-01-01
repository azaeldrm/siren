// SPDX-License-Identifier: MIT

//! Stage execution boundary for Kokoro.
//!
//! Splitting stage execution ([`KokoroStageRunner`]) from family orchestration
//! (`KokoroFamily`, `KokoroEngineModel`, `KokoroSpeech`) lets CPU, NPU, and GPU
//! backends share piece splitting, alignment, `Progress` snapshots, and `Speech`
//! state without duplicating logic.

use std::sync::Arc;

use siren_core::SirenResult;
use siren_core::family::{HardwareWaitHook, Route};
use siren_cpu::CpuPool;
use siren_cpu::stft::StftPlan;

pub use super::decoder::DecodeStep;
use super::decoder::{self, CpuDecodeSession};
use super::stages;
pub use super::stages::ProsodyOutput;
use super::weights::{KOKORO_HOP, KOKORO_N_FFT, KokoroAssets, KokoroWeights};

/// Incremental decoder handle returned by [`KokoroStageRunner::start_decoder_session`].
pub trait KokoroDecodeSession: Send {
    fn step(&mut self) -> SirenResult<DecodeStep>;
}

impl KokoroDecodeSession for CpuDecodeSession {
    fn step(&mut self) -> SirenResult<DecodeStep> {
        Ok(CpuDecodeSession::step(self))
    }
}

/// Output of harmonic-plus-noise source generation.
pub struct HarSourceOutput {
    pub har_src: Vec<f32>,
    pub har: Vec<f32>,
    pub n_har: usize,
}

/// Output of a merged frontend execution (BERT + TextCNN + Prosody + F0N).
pub struct FrontendOutput {
    pub durations: Vec<i32>,
    pub n_frames: usize,
    pub asr: Vec<f32>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
}

/// Result of [`KokoroStageRunner::run_frontend_merged`].
pub enum FrontendMergedOutcome {
    Ready(FrontendOutput),
    ExceededMaxFrames(usize),
    Aborted,
}

/// Backend-agnostic executor for the individual Kokoro inference stages.
pub trait KokoroStageRunner: Send + Sync {
    fn route(&self) -> Route;
    fn assets(&self) -> &KokoroAssets;
    fn supports_incremental_steps(&self) -> bool {
        false
    }
    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>>;
    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>>;
    fn run_prosody(
        &self,
        bert: &[f32],
        text_cnn: &[f32],
        n_tok: usize,
        style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput>;
    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)>;
    fn run_frontend_merged(
        &self,
        _tokens: &[i32],
        _style_pred: &[f32],
        _speed: f32,
        _max_frames: usize,
        _should_abort: &dyn Fn() -> bool,
    ) -> Option<SirenResult<FrontendMergedOutcome>> {
        None
    }
    /// Returns `true` when `run_decoder_to_spec` generates `har` on-device from `f0`,
    /// allowing orchestration to skip CPU `run_har_source` and pass an empty `har` slice.
    fn fuses_har_in_decoder(&self) -> bool {
        false
    }
    fn run_har_source(
        &self,
        f0: &[f32],
        external_noise: Option<&[f32]>,
        seed: u64,
    ) -> SirenResult<HarSourceOutput>;
    /// Optional hook to precompute CPU-side decoder style parameters off the critical path.
    fn prepare_decoder_style(&self, _style_dec: &[f32]) {}
    #[allow(clippy::too_many_arguments)]
    fn start_decoder_session(
        &self,
        _asr: &[f32],
        _n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        _n_har: usize,
        _style_dec: &[f32],
    ) -> Option<Box<dyn KokoroDecodeSession>> {
        None
    }
    #[allow(clippy::too_many_arguments)]
    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<Vec<f32>>;
    /// Optional fused decoder + iSTFT returning `f32` PCM directly.
    /// Returns `None` when the runner uses separate `run_decoder_to_spec` + `run_istft`.
    #[allow(clippy::too_many_arguments)]
    fn run_decoder_to_pcm(
        &self,
        _asr: &[f32],
        _n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        _n_har: usize,
        _style_dec: &[f32],
    ) -> Option<SirenResult<Vec<f32>>> {
        None
    }
    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>>;
    fn on_yield(&self) -> SirenResult<()> {
        Ok(())
    }
    fn on_yield_with_timeout(&self, _max_wait: std::time::Duration) -> SirenResult<()> {
        self.on_yield()
    }
    fn on_resume(&self) -> SirenResult<()> {
        Ok(())
    }
    fn on_idle_resume(&self) -> SirenResult<()> {
        self.on_resume()
    }
    fn on_clear_yield_idle(&self) {}
    fn on_speak_start(&self) -> SirenResult<()> {
        Ok(())
    }
    fn on_speak_start_with_wait(&self, max_wait: Option<std::time::Duration>) -> SirenResult<()> {
        let _ = max_wait;
        self.on_speak_start()
    }
    fn on_speak_start_with_options(
        &self,
        max_wait: Option<std::time::Duration>,
        allow_rule8_increment: bool,
    ) -> SirenResult<()> {
        let _ = allow_rule8_increment;
        self.on_speak_start_with_wait(max_wait)
    }
    fn on_speak_end(&self) {}
    fn set_cancel_check(&self, _check: Option<Arc<dyn Fn() -> bool + Send + Sync>>) {}
    fn set_waiting_hook(&self, _hook: Option<HardwareWaitHook>) {}
    fn set_npu_wait_limit(&self, _limit: std::time::Duration) {}
    fn is_aborted(&self) -> bool {
        false
    }
}

/// Pure-Rust CPU implementation of [`KokoroStageRunner`].
pub struct CpuStageRunner {
    weights: Arc<KokoroWeights>,
    stft_plan: StftPlan,
    pool: Arc<CpuPool>,
}

impl CpuStageRunner {
    pub fn new(weights: KokoroWeights, threads: usize) -> Self {
        Self {
            weights: Arc::new(weights),
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
            pool: Arc::new(CpuPool::new(threads.clamp(1, 8))),
        }
    }
}

impl KokoroStageRunner for CpuStageRunner {
    fn route(&self) -> Route {
        Route::Cpu
    }

    fn assets(&self) -> &KokoroAssets {
        &self.weights.assets
    }

    fn supports_incremental_steps(&self) -> bool {
        true
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        Ok(stages::run_bert(&self.pool, &self.weights.bert, tokens))
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        Ok(stages::run_text_cnn(&self.pool, &self.weights.text, tokens))
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        text_cnn: &[f32],
        n_tok: usize,
        style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        stages::run_prosody(
            &self.pool,
            &self.weights.prosody,
            &self.weights.text,
            bert,
            text_cnn,
            n_tok,
            style_pred,
            speed,
        )
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        Ok(stages::run_f0n(
            &self.pool,
            &self.weights.f0n,
            shared,
            n_frames,
            style_pred,
        ))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        external_noise: Option<&[f32]>,
        seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        let (har_src, har, n_har) = stages::run_har_source(
            &self.pool,
            &self.stft_plan,
            &self.weights.decoder.generator.m_source_weight,
            self.weights.decoder.generator.m_source_bias,
            f0,
            external_noise,
            seed,
        )?;
        Ok(HarSourceOutput {
            har_src,
            har,
            n_har,
        })
    }

    fn start_decoder_session(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> Option<Box<dyn KokoroDecodeSession>> {
        Some(Box::new(CpuDecodeSession::new(
            Arc::clone(&self.pool),
            Arc::clone(&self.weights),
            asr,
            n_frames,
            f0,
            n,
            har,
            n_har,
            style_dec,
        )))
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        Ok(decoder::run_decoder_to_spec(
            &self.pool,
            &self.weights.decoder,
            asr,
            n_frames,
            f0,
            n,
            har,
            n_har,
            style_dec,
        ))
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        Ok(decoder::run_istft(&self.pool, &self.stft_plan, spec, n_har))
    }
}
