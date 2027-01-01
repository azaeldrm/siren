//! End-to-end streaming synthesis pipeline for the Soprano model family.
//!
//! Privacy: never logs or formats spoken text, normalized text, or token IDs.

use std::collections::VecDeque;
use std::time::Instant;

use siren_core::cpu_time::ProcessCpuTime;
use siren_core::sentences::split_sentences;
use siren_core::split::split_text_once;
use siren_core::wav::float_to_pcm16;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;

use super::lm::{
    SOPRANO_MAX_CHUNK_CHARS, SOPRANO_MAX_PROMPT_TEXT_TOKENS, SopranoLmSession,
    SopranoSamplingConfig, build_prompt_tokens, normalize_for_soprano, split_soprano_chunks,
    step_budget,
};
use super::vocos::{VocosDecodeOptions, VocosTimings, WindowedVocosDecoder};
use super::weights::{SOPRANO_SAMPLE_RATE, SopranoAssets};

/// Default first-window step count for low time-to-first-audio.
pub const SOPRANO_DEFAULT_FIRST_WINDOW_STEPS: usize = 4;
/// Default steady-state window step count balancing latency and overlap overhead.
pub const SOPRANO_DEFAULT_WINDOW_STEPS: usize = 16;

/// Configuration for streaming Soprano synthesis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SopranoSynthesisConfig {
    pub sampling: SopranoSamplingConfig,
    pub vocos: VocosDecodeOptions,
    /// Input steps emitted by the first Vocos window (`first_window_steps + n_ctx + 1` LM steps).
    pub first_window_steps: usize,
    /// Input steps emitted by each steady-state Vocos window.
    pub window_steps: usize,
    /// Apply English text normalization and vocabulary cleanup before chunking.
    pub normalize_text: bool,
    /// Split input into sentences/clauses up to [`SOPRANO_MAX_CHUNK_CHARS`].
    pub split_sentences: bool,
}

impl Default for SopranoSynthesisConfig {
    fn default() -> Self {
        Self {
            sampling: SopranoSamplingConfig::default(),
            vocos: VocosDecodeOptions::default(),
            first_window_steps: SOPRANO_DEFAULT_FIRST_WINDOW_STEPS,
            window_steps: SOPRANO_DEFAULT_WINDOW_STEPS,
            normalize_text: true,
            split_sentences: true,
        }
    }
}

/// Timings and counters produced by a streaming Soprano synthesis call.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SopranoPipelineTimings {
    pub first_audio_ms: f64,
    pub total_ms: f64,
    pub cpu_ms: f64,
    pub lm_prefill_ms: f64,
    pub lm_decode_ms: f64,
    pub lm_steps: usize,
    pub vocos: VocosTimings,
    pub chunks_run: usize,
    pub split_retries: usize,
    pub unknown_symbols: usize,
    pub total_samples: usize,
    pub sample_rate: i32,
}

fn prepare_chunks(
    assets: &SopranoAssets,
    text: &str,
    cfg: &SopranoSynthesisConfig,
) -> (VecDeque<(String, bool)>, usize) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return (VecDeque::new(), 0);
    }

    let initial_pieces: Vec<&str> = if cfg.split_sentences {
        let spans = split_sentences(trimmed);
        if spans.is_empty() {
            vec![trimmed]
        } else {
            spans
                .into_iter()
                .map(|sp| sp.slice(trimmed).trim())
                .filter(|s| !s.is_empty())
                .collect()
        }
    } else {
        vec![trimmed]
    };

    let mut unknown_symbols = 0usize;
    let mut chunks = VecDeque::new();
    for piece in initial_pieces {
        let prepared = if cfg.normalize_text {
            let (norm, unk) = normalize_for_soprano(piece);
            unknown_symbols += unk;
            norm
        } else {
            piece.to_owned()
        };
        if prepared.trim().is_empty() {
            continue;
        }
        if cfg.split_sentences {
            for ch in split_soprano_chunks(
                &prepared,
                &assets.tokenizer,
                SOPRANO_MAX_CHUNK_CHARS,
                SOPRANO_MAX_PROMPT_TEXT_TOKENS,
            ) {
                if !ch.trim().is_empty() {
                    chunks.push_back((ch, false));
                }
            }
        } else {
            chunks.push_back((prepared, false));
        }
    }

    (chunks, unknown_symbols)
}

fn emit_pcm16(
    pcm_f32: &[f32],
    pcm_i16: &mut Vec<i16>,
    first_audio_ms: &mut Option<f64>,
    t_start: Instant,
    total_samples: &mut usize,
    on_pcm: &mut impl FnMut(&[i16]) -> bool,
) -> SirenResult<()> {
    if pcm_f32.is_empty() {
        return Ok(());
    }
    pcm_i16.clear();
    pcm_i16.reserve(pcm_f32.len());
    for &s in pcm_f32 {
        pcm_i16.push(float_to_pcm16(s));
    }
    if first_audio_ms.is_none() {
        *first_audio_ms = Some(t_start.elapsed().as_secs_f64() * 1000.0);
    }
    *total_samples += pcm_i16.len();
    if !on_pcm(pcm_i16) {
        return Err(SirenError::cancelled());
    }
    Ok(())
}

/// Runs end-to-end streaming Soprano synthesis, delivering finalized 32 kHz mono PCM16
/// chunks to `on_pcm` as soon as each Vocos window completes.
///
/// Returning `false` from `on_pcm` cancels synthesis and returns `SirenStatus::Cancelled`.
pub fn synthesize_streaming(
    assets: &SopranoAssets,
    pool: &CpuPool,
    text: &str,
    cfg: &SopranoSynthesisConfig,
    mut on_pcm: impl FnMut(&[i16]) -> bool,
) -> SirenResult<SopranoPipelineTimings> {
    if cfg.first_window_steps == 0 || cfg.window_steps == 0 {
        return Err(SirenError::invalid_use(
            "soprano: first_window_steps and window_steps must be >= 1",
        ));
    }
    cfg.sampling.validate()?;

    let t_start = Instant::now();
    let cpu_start = ProcessCpuTime::now();

    let (mut queue, unknown_symbols) = prepare_chunks(assets, text, cfg);
    if queue.is_empty() {
        return Err(SirenError::input("soprano: no speakable text"));
    }

    let d_model = assets.backbone_config.d_model;
    let ctx_len = assets.backbone_config.context_length;
    let mut decoder = WindowedVocosDecoder::new(
        &assets.vocos,
        cfg.first_window_steps,
        cfg.window_steps,
        cfg.vocos,
    )?;
    let mut h_step = vec![0.0f32; d_model];
    let mut pcm_f32 = Vec::new();
    let mut pcm_i16 = Vec::new();

    let mut first_audio_ms: Option<f64> = None;
    let mut lm_prefill_ms = 0.0f64;
    let mut lm_decode_ms = 0.0f64;
    let mut lm_steps = 0usize;
    let mut chunks_run = 0usize;
    let mut split_retries = 0usize;
    let mut total_samples = 0usize;

    while let Some((chunk, retried)) = queue.pop_front() {
        let prompt = build_prompt_tokens(assets, &chunk)?;
        let text_tok_len = prompt.len().saturating_sub(3);
        let max_steps = step_budget(text_tok_len, prompt.len(), ctx_len);
        if max_steps == 0 {
            return Err(SirenError::invalid_use(
                "soprano: prompt leaves no room for acoustic generation",
            ));
        }

        let kv_cap = prompt.len().saturating_add(max_steps).min(ctx_len);
        let mut session =
            SopranoLmSession::prefill_with_capacity(assets, pool, &prompt, cfg.sampling, kv_cap)?;
        decoder.reset();

        let mut stopped_by_eos = false;
        let mut chunk_emitted_audio = false;

        for _ in 0..max_steps {
            match session.step_into(assets, pool, &mut h_step)? {
                Some(_) => {
                    decoder.push_hidden_state(&h_step)?;
                    pcm_f32.clear();
                    let n = decoder.decode_ready(&assets.vocos, pool, &mut pcm_f32)?;
                    if n > 0 {
                        chunk_emitted_audio = true;
                        emit_pcm16(
                            &pcm_f32,
                            &mut pcm_i16,
                            &mut first_audio_ms,
                            t_start,
                            &mut total_samples,
                            &mut on_pcm,
                        )?;
                    }
                }
                None => {
                    stopped_by_eos = session
                        .gen_tokens()
                        .last()
                        .is_some_and(|&t| t == assets.special_tokens.stop_id);
                    break;
                }
            }
        }

        lm_prefill_ms += session.prefill_ms();
        lm_decode_ms += session.decode_ms();
        lm_steps += session.n_steps();
        chunks_run += 1;

        if !stopped_by_eos
            && !chunk_emitted_audio
            && !retried
            && let Some(pair) = split_text_once(&chunk)
        {
            let first = pair.first.slice(&chunk).trim();
            let second = pair.second.slice(&chunk).trim();
            if !first.is_empty() && !second.is_empty() {
                split_retries += 1;
                queue.push_front((second.to_owned(), true));
                queue.push_front((first.to_owned(), true));
                continue;
            }
        }

        pcm_f32.clear();
        let n_tail = decoder.finish(&assets.vocos, pool, &mut pcm_f32)?;
        if n_tail > 0 {
            emit_pcm16(
                &pcm_f32,
                &mut pcm_i16,
                &mut first_audio_ms,
                t_start,
                &mut total_samples,
                &mut on_pcm,
            )?;
        }
    }

    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let cpu_ms = cpu_start.map_or(0.0, |c| c.elapsed_ms());

    Ok(SopranoPipelineTimings {
        first_audio_ms: first_audio_ms.unwrap_or(total_ms),
        total_ms,
        cpu_ms,
        lm_prefill_ms,
        lm_decode_ms,
        lm_steps,
        vocos: decoder.timings(),
        chunks_run,
        split_retries,
        unknown_symbols,
        total_samples,
        sample_rate: SOPRANO_SAMPLE_RATE,
    })
}

/// Convenience wrapper returning complete 32 kHz mono PCM16 audio and pipeline timings.
pub fn synthesize_to_pcm16(
    assets: &SopranoAssets,
    pool: &CpuPool,
    text: &str,
    cfg: &SopranoSynthesisConfig,
) -> SirenResult<(Vec<i16>, SopranoPipelineTimings)> {
    let mut out = Vec::new();
    let timings = synthesize_streaming(assets, pool, text, cfg, |chunk| {
        out.extend_from_slice(chunk);
        true
    })?;
    Ok((out, timings))
}
