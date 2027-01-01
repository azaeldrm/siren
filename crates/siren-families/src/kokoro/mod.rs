//! Kokoro 82M pure-Rust CPU text-to-speech model.

pub(crate) mod conv_bench;
mod decoder;
pub(crate) mod diag;
pub mod family;
pub mod gpu;
pub mod npu;
pub mod runner;
mod stages;
pub mod weights;

pub use family::family;
pub use gpu::GpuStageRunner;
pub use npu::NpuStageRunner;

use std::path::Path;
use std::time::Instant;

use siren_core::SirenResult;
use siren_core::gguf::GgufFile;
use siren_cpu::CpuPool;
use siren_cpu::stft::StftPlan;

use weights::{KOKORO_HOP, KOKORO_N_FFT, KOKORO_STYLE_DIM, KOKORO_STYLE_FULL_DIM, KokoroWeights};

#[derive(Debug, Clone, Copy, Default)]
pub struct KokoroTimings {
    pub bert_ms: f64,
    pub text_cnn_ms: f64,
    pub prosody_ms: f64,
    pub f0n_ms: f64,
    pub har_ms: f64,
    pub decoder_ms: f64,
    pub istft_ms: f64,
    pub total_ms: f64,
}

pub struct KokoroSynthesis {
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub unknown_symbols: usize,
    pub n_tokens: usize,
    pub n_frames: usize,
    pub timings: KokoroTimings,
}

pub struct KokoroStageOutputs {
    pub tokens: Vec<i32>,
    pub unknown_symbols: usize,
    pub style: Vec<f32>,
    pub bert: Vec<f32>,
    pub text_cnn: Vec<f32>,
    pub durations: Vec<i32>,
    pub n_frames: usize,
    pub shared: Vec<f32>,
    pub asr: Vec<f32>,
    pub f0: Vec<f32>,
    pub n: Vec<f32>,
    pub har_src: Vec<f32>,
    pub har: Vec<f32>,
    pub n_har: usize,
    pub spec: Vec<f32>,
    pub audio: Vec<f32>,
    pub timings: KokoroTimings,
}

pub struct KokoroModel {
    weights: KokoroWeights,
    stft_plan: StftPlan,
}

impl KokoroModel {
    pub fn load(path: &Path) -> SirenResult<Self> {
        let weights = KokoroWeights::load(path)?;
        Ok(Self {
            weights,
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
        })
    }

    pub fn load_from_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        let weights = KokoroWeights::load_from_gguf(gguf)?;
        Ok(Self {
            weights,
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
        })
    }

    pub fn voices(&self) -> &[String] {
        &self.weights.assets.voice_names
    }

    pub fn default_voice(&self) -> &str {
        &self.weights.assets.default_voice
    }

    pub fn sample_rate(&self) -> u32 {
        self.weights.assets.sample_rate
    }

    pub fn assets(&self) -> &weights::KokoroAssets {
        &self.weights.assets
    }

    pub(crate) fn insert_voice(&mut self, id: String, table: Vec<f32>) -> SirenResult<()> {
        self.weights.assets.insert_voice(id, table)
    }

    /// Tokenize a phoneme string into `[0, ...ids..., 0]`, returning `(tokens, unknown_symbols)`.
    pub fn tokenize_phonemes(&self, phonemes: &str) -> SirenResult<(Vec<i32>, usize)> {
        self.weights.assets.tokenize_with_pads(phonemes)
    }

    pub fn select_style(&self, voice: &str, phoneme_len: usize) -> SirenResult<&[f32]> {
        self.weights.assets.select_style(voice, phoneme_len)
    }

    pub fn synthesize_phonemes(
        &self,
        pool: &CpuPool,
        phonemes: &str,
        voice: &str,
        speed: f32,
        seed: u64,
    ) -> SirenResult<KokoroSynthesis> {
        self.synthesize_phonemes_with_noise(pool, phonemes, voice, speed, None, seed)
    }

    /// Synthesize phonemes with a scoped [`CpuPool`] sized to `threads` (clamped to `1..=8`).
    pub fn synthesize_phonemes_with_threads(
        &self,
        threads: usize,
        phonemes: &str,
        voice: &str,
        speed: f32,
        seed: u64,
    ) -> SirenResult<KokoroSynthesis> {
        let pool = CpuPool::new(threads.clamp(1, 8));
        self.synthesize_phonemes(&pool, phonemes, voice, speed, seed)
    }

    pub fn synthesize_phonemes_with_noise(
        &self,
        pool: &CpuPool,
        phonemes: &str,
        voice: &str,
        speed: f32,
        external_noise: Option<&[f32]>,
        seed: u64,
    ) -> SirenResult<KokoroSynthesis> {
        let out =
            self.run_stages_for_test(pool, phonemes, voice, speed, external_noise, seed, true)?;
        Ok(KokoroSynthesis {
            audio: out.audio,
            sample_rate: self.weights.assets.sample_rate,
            unknown_symbols: out.unknown_symbols,
            n_tokens: out.tokens.len(),
            n_frames: out.n_frames,
            timings: out.timings,
        })
    }

    pub fn run_stages_for_test(
        &self,
        pool: &CpuPool,
        phonemes: &str,
        voice: &str,
        speed: f32,
        external_noise: Option<&[f32]>,
        seed: u64,
        run_decoder: bool,
    ) -> SirenResult<KokoroStageOutputs> {
        let t_total = Instant::now();
        let (tokens, unknown_symbols) = self.tokenize_phonemes(phonemes)?;
        let n_tok = tokens.len();
        let phoneme_len = n_tok - 2;
        let style_row = self.select_style(voice, phoneme_len)?;
        let style_dec = &style_row[..KOKORO_STYLE_DIM];
        let style_pred = &style_row[KOKORO_STYLE_DIM..KOKORO_STYLE_FULL_DIM];

        let t0 = Instant::now();
        let bert = stages::run_bert(pool, &self.weights.bert, &tokens);
        let bert_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let text_cnn = stages::run_text_cnn(pool, &self.weights.text, &tokens);
        let text_cnn_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let pros = stages::run_prosody(
            pool,
            &self.weights.prosody,
            &self.weights.text,
            &bert,
            &text_cnn,
            n_tok,
            style_pred,
            speed,
        )?;
        let prosody_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let (f0, n) = stages::run_f0n(
            pool,
            &self.weights.f0n,
            &pros.shared,
            pros.n_frames,
            style_pred,
        );
        let f0n_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t0 = Instant::now();
        let (har_src, har, n_har) = stages::run_har_source(
            pool,
            &self.stft_plan,
            &self.weights.decoder.generator.m_source_weight,
            self.weights.decoder.generator.m_source_bias,
            &f0,
            external_noise,
            seed,
        )?;
        let har_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (spec, audio, decoder_ms, istft_ms) = if run_decoder {
            let t0 = Instant::now();
            let spec = decoder::run_decoder_to_spec(
                pool,
                &self.weights.decoder,
                &pros.asr,
                pros.n_frames,
                &f0,
                &n,
                &har,
                n_har,
                style_dec,
            );
            let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let t0 = Instant::now();
            let audio = decoder::run_istft(pool, &self.stft_plan, &spec, n_har);
            let istft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            (spec, audio, dec_ms, istft_ms)
        } else {
            (Vec::new(), Vec::new(), 0.0, 0.0)
        };

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

        Ok(KokoroStageOutputs {
            tokens,
            unknown_symbols,
            style: style_row.to_vec(),
            bert,
            text_cnn,
            durations: pros.durations,
            n_frames: pros.n_frames,
            shared: pros.shared,
            asr: pros.asr,
            f0,
            n,
            har_src,
            har,
            n_har,
            spec,
            audio,
            timings: KokoroTimings {
                bert_ms,
                text_cnn_ms,
                prosody_ms,
                f0n_ms,
                har_ms,
                decoder_ms,
                istft_ms,
                total_ms,
            },
        })
    }

    pub fn run_from_f0_for_test(
        &self,
        pool: &CpuPool,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        style_dec: &[f32],
        external_noise: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let (har_src, har, n_har) = stages::run_har_source(
            pool,
            &self.stft_plan,
            &self.weights.decoder.generator.m_source_weight,
            self.weights.decoder.generator.m_source_bias,
            f0,
            Some(external_noise),
            0,
        )?;
        let spec = decoder::run_decoder_to_spec(
            pool,
            &self.weights.decoder,
            asr,
            n_frames,
            f0,
            n,
            &har,
            n_har,
            style_dec,
        );
        let audio = decoder::run_istft(pool, &self.stft_plan, &spec, n_har);
        Ok((har_src, har, spec, audio))
    }
}
