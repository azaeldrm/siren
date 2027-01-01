//! Text preparation, chunking, deterministic Gaussian noise, voice KV cache reuse,
//! and the `PhononRunner` / `PhononChunkSession` execution boundary.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use siren_core::normalize::{NormalizeOptions, normalize_english};
use siren_core::rng::SplitMix64;
use siren_core::timing;
use siren_core::tokenizer_unigram::UnigramTokenizer;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::transformer::{KvCache, TransformerScratch};

use super::flow::FlowScratch;
use super::mimi::MimiState;
use super::weights::PhononAssets;

pub const PHONON_LATENT_DIM: usize = 32;
pub const PHONON_MAX_CHUNK_TOKENS: usize = 50;
pub const PHONON_FRAME_RATE: f64 = 12.5;
pub const PHONON_SAMPLE_RATE: i32 = 24_000;
pub const PHONON_SAMPLES_PER_FRAME: usize = 1_920;
pub const PHONON_DEFAULT_TEMP: f32 = 0.3;
pub const PHONON_DEFAULT_SEED: u64 = 42;
pub const PHONON_SHORT_MAX_WORDS: usize = 4;
pub const PHONON_FRAMES_AFTER_EOS_SHORT: usize = 4;
pub const PHONON_FRAMES_AFTER_EOS: usize = 2;

const EOS_MARKS: &[&str] = &[".", "!", "...", "?", "。", "！", "？", "।", "؟"];
const MID_MARKS: &[&str] = &[",", ";", ":"];

/// One tokenized synthesis chunk.
#[derive(Clone, PartialEq, Eq)]
pub struct PhononChunk {
    pub text: String,
    pub tokens: Vec<i32>,
    pub retried_split: bool,
}

impl std::fmt::Debug for PhononChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhononChunk")
            .field("text_len", &self.text.len())
            .field("tokens_len", &self.tokens.len())
            .field("retried_split", &self.retried_split)
            .finish()
    }
}

/// Output of one autoregressive latent generation step.
#[derive(Debug, Clone, Copy)]
pub struct FrameStepOutput {
    pub eos_score: f32,
    pub latent: [f32; PHONON_LATENT_DIM],
    pub is_eos: bool,
}

/// Stage timing breakdown for profiling/tests.
#[derive(Debug, Clone, Default)]
pub struct SynthesisTimings {
    pub prefill_ms: f64,
    pub backbone_ms: f64,
    pub flow_ms: f64,
    pub quant_up_ms: f64,
    pub mimi_tfm_ms: f64,
    pub seanet_ms: f64,
    pub total_ms: f64,
    pub n_frames_generated: usize,
    pub n_frames_kept: usize,
}

/// Full debug output for golden fixture validation.
#[derive(Debug, Clone)]
pub struct SynthesisDebugOutput {
    pub prefill_h: Vec<f32>,
    pub h_states: Vec<f32>,
    pub eos_scores: Vec<f32>,
    pub feats_kept: Vec<f32>,
    pub gen_embd: Vec<f32>,
    pub audio: Vec<f32>,
    pub timings: SynthesisTimings,
}

/// Phonon's English normalization configuration.
pub fn phonon_normalize_options() -> NormalizeOptions {
    NormalizeOptions::english_default()
}

fn is_phonon_allowed_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric()
        || matches!(
            ch,
            '\u{00C0}'..='\u{00D6}'
                | '\u{00D8}'..='\u{00F6}'
                | '\u{00F8}'..='\u{024F}'
                | '\u{1E00}'..='\u{1EFF}'
        )
        || ch.is_whitespace()
        || matches!(
            ch,
            '.' | ',' | '!' | '?' | ';' | ':' | '\'' | '"' | '-' | '(' | ')' | '…' | '—'
        )
}

/// Normalizes English text for Phonon, filters unpronounceable non-Latin/emoji/symbol
/// characters (returning their count), and applies [`prepare_text`].
///
/// Returns `(String::new(), dropped_unknown)` when the filtered text contains no
/// alphabetic or numeric characters so the engine reports `NO_SPEECH`.
pub fn normalize_for_phonon(text: &str) -> (String, usize) {
    let norm = normalize_english(text, &phonon_normalize_options());
    let mut filtered = String::with_capacity(norm.text.len());
    let mut dropped_unknown = 0usize;
    let mut has_alnum = false;
    for ch in norm.text.chars() {
        if is_phonon_allowed_char(ch) {
            if ch.is_alphanumeric() {
                has_alnum = true;
            }
            if ch.is_whitespace() {
                if !filtered.is_empty() && !filtered.ends_with(' ') {
                    filtered.push(' ');
                }
            } else {
                filtered.push(ch);
            }
        } else if !ch.is_whitespace() {
            dropped_unknown += 1;
            if !filtered.is_empty() && !filtered.ends_with(' ') {
                filtered.push(' ');
            }
        }
    }
    if !has_alnum {
        return (String::new(), dropped_unknown);
    }
    (prepare_text(&filtered), dropped_unknown)
}

/// Prepares raw input text for tokenization.
///
/// Replaces `\n` and `\r` with `' '`, replaces `;` with `','`, trims ASCII spaces,
/// capitalizes a leading ASCII lowercase letter, and appends `'.'` if the last byte
/// is ASCII alphanumeric.
pub fn prepare_text(input: &str) -> String {
    let mut s = String::with_capacity(input.len() + 1);
    for ch in input.chars() {
        match ch {
            '\n' | '\r' => s.push(' '),
            ';' => s.push(','),
            c => s.push(c),
        }
    }
    let trimmed = s.trim_matches(' ');
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = trimmed.to_owned();
    // Replacing an ASCII lowercase byte with its ASCII uppercase byte preserves UTF-8.
    let bytes = out.as_bytes();
    if let Some(&first) = bytes.first()
        && first.is_ascii_lowercase()
    {
        let upper = first.to_ascii_uppercase() as char;
        out.replace_range(..1, &upper.to_string());
    }
    if out.as_bytes().last().is_some_and(u8::is_ascii_alphanumeric) {
        out.push('.');
    }
    out
}

fn parse_byte_token_str(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() != 6 || &b[..3] != b"<0x" || b[5] != b'>' {
        return None;
    }
    let hex = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    Some((hex(b[3])? << 4) | hex(b[4])?)
}

fn token_piece_matches_mark(tokenizer: &UnigramTokenizer, id: i32, mark: &str) -> bool {
    let Some(piece) = tokenizer.decode_piece(id) else {
        return false;
    };
    if piece == mark {
        return true;
    }
    if mark.len() == 1
        && let Some(byte) = parse_byte_token_str(piece)
    {
        return byte == mark.as_bytes()[0];
    }
    false
}

fn resolve_mark_ids(tokenizer: &UnigramTokenizer, marks: &[&str]) -> Vec<i32> {
    let mut ids = Vec::new();
    for &mark in marks {
        let enc = tokenizer.encode(mark);
        let candidate = if enc.len() == 1 {
            Some(enc[0])
        } else if enc.len() == 2 && token_piece_matches_mark(tokenizer, enc[1], mark) {
            Some(enc[1])
        } else {
            None
        };
        if let Some(id) = candidate
            && !ids.contains(&id)
        {
            ids.push(id);
        }
    }
    ids
}

fn split_on_boundaries<'a>(ids: &'a [i32], boundaries: &[i32]) -> Vec<&'a [i32]> {
    let mut segments = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if boundaries.contains(&ids[i]) {
            let mut j = i + 1;
            while j < ids.len() && boundaries.contains(&ids[j]) {
                j += 1;
            }
            segments.push(&ids[seg_start..j]);
            seg_start = j;
            i = j;
        } else {
            i += 1;
        }
    }
    if seg_start < ids.len() {
        segments.push(&ids[seg_start..]);
    }
    segments
}

fn is_word_start_token(tokenizer: &UnigramTokenizer, id: i32) -> bool {
    tokenizer
        .decode_piece(id)
        .is_some_and(|p| p.starts_with('\u{2581}'))
}

fn split_oversized_segment(
    tokenizer: &UnigramTokenizer,
    seg: &[i32],
    max_chunk_tokens: usize,
    out: &mut Vec<Vec<i32>>,
) {
    let mut start = 0usize;
    while start < seg.len() {
        let remaining = seg.len() - start;
        if remaining <= max_chunk_tokens {
            out.push(seg[start..].to_vec());
            break;
        }
        let parts_left = remaining.div_ceil(max_chunk_tokens);
        let max_tail = (parts_left - 1).saturating_mul(max_chunk_tokens);
        let min_cut = seg.len().saturating_sub(max_tail).max(start + 1);
        let max_cut = (start + max_chunk_tokens).min(seg.len());
        let target = (start + remaining.div_ceil(parts_left)).clamp(min_cut, max_cut);

        // Prefer cutting at a word-start token nearest the balanced target so long
        // unpunctuated runs do not leave tiny orphan tails.
        let mut best_cut: Option<usize> = None;
        let mut best_dist = usize::MAX;
        for idx in min_cut..=max_cut {
            if idx < seg.len() && is_word_start_token(tokenizer, seg[idx]) {
                let dist = idx.abs_diff(target);
                if dist < best_dist {
                    best_dist = dist;
                    best_cut = Some(idx);
                }
            }
        }
        let cut = best_cut.unwrap_or(target);
        out.push(seg[start..cut].to_vec());
        start = cut;
    }
}

fn pack_segments(
    tokenizer: &UnigramTokenizer,
    segments: Vec<&[i32]>,
    limit: usize,
    hard_limit: usize,
    fallback_mid: Option<&[i32]>,
    out: &mut Vec<Vec<i32>>,
) {
    let mut cur: Vec<i32> = Vec::new();
    for seg in segments {
        if seg.len() > limit {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if let Some(mid_bounds) = fallback_mid {
                let sub = split_on_boundaries(seg, mid_bounds);
                if sub.len() > 1 {
                    pack_segments(tokenizer, sub, limit, hard_limit, None, out);
                    continue;
                }
            }
            if seg.len() <= hard_limit {
                out.push(seg.to_vec());
            } else {
                split_oversized_segment(tokenizer, seg, limit, out);
            }
            continue;
        }
        if !cur.is_empty() && cur.len() + seg.len() > limit {
            out.push(std::mem::take(&mut cur));
        }
        cur.extend_from_slice(seg);
    }
    if !cur.is_empty() {
        out.push(cur);
    }
}

/// Splits token IDs into chunks targeting at most `max_chunk_tokens` tokens.
///
/// Packs full sentences ending on EOS punctuation first. Sentences that exceed
/// `max_chunk_tokens` fall back to mid-sentence punctuation. Moderately oversized
/// single clauses (up to `1.6x` `max_chunk_tokens`, i.e., `80` tokens at the
/// default limit of `50`) stay intact to avoid mid-phrase splits and orphan-word
/// chunks, matching the reference chunker; longer punctuation-free runs split
/// into balanced word-aligned chunks of at most `max_chunk_tokens` tokens.
pub fn split_chunks(
    tokenizer: &UnigramTokenizer,
    ids: &[i32],
    max_chunk_tokens: usize,
) -> Vec<Vec<i32>> {
    if ids.is_empty() {
        return Vec::new();
    }
    let limit = max_chunk_tokens.max(1);
    let hard_limit = limit.saturating_add((limit * 3) / 5).max(limit);
    let eos_bounds = resolve_mark_ids(tokenizer, EOS_MARKS);
    let mid_bounds = resolve_mark_ids(tokenizer, MID_MARKS);
    let sentences = split_on_boundaries(ids, &eos_bounds);
    let mut chunks = Vec::new();
    pack_segments(
        tokenizer,
        sentences,
        limit,
        hard_limit,
        Some(&mid_bounds),
        &mut chunks,
    );
    chunks
}

/// Decodes a token slice back to a plain string (used for word counts and split retries).
pub fn decode_tokens_text(tokenizer: &UnigramTokenizer, ids: &[i32]) -> String {
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for &id in ids {
        if let Some(raw) = tokenizer.decode_piece(id) {
            if let Some(b) = parse_byte_token_str(raw) {
                bytes.push(b);
            } else {
                bytes.extend_from_slice(raw.replace('\u{2581}', " ").as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).trim().to_owned()
}

/// Counts space-separated words in chunk text.
#[inline]
pub fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

/// Maximum generated frames allowed for a chunk of `n_tok` tokens.
#[inline]
pub fn chunk_budget(n_tok: usize) -> usize {
    ((n_tok as f64 / 3.0 + 2.0) * PHONON_FRAME_RATE).ceil() as usize
}

/// Number of extra frames kept after EOS is first triggered.
#[inline]
pub fn frames_after_eos(word_count: usize) -> usize {
    if word_count <= PHONON_SHORT_MAX_WORDS {
        PHONON_FRAMES_AFTER_EOS_SHORT
    } else {
        PHONON_FRAMES_AFTER_EOS
    }
}

#[inline]
fn uniform_open_01(bits: u64) -> f64 {
    // 53-bit uniform in (0, 1].
    let u = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    u.max(1.0e-12)
}

/// Stateless Gaussian noise keyed on `(seed, chunk_idx, step_idx, pair_idx)`.
///
/// Guarantees that resuming from any frame produces the exact same noise sequence
/// without storing mutable RNG state in progress snapshots.
pub fn sample_gaussian_noise(
    seed: u64,
    chunk_idx: usize,
    step_idx: usize,
    std: f32,
    out: &mut [f32],
) {
    if std == 0.0 {
        out.fill(0.0);
        return;
    }
    let key_base = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (chunk_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (step_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let std64 = f64::from(std);
    let mut i = 0usize;
    let mut pair_idx = 0u64;
    while i < out.len() {
        let u1 = uniform_open_01(SplitMix64::mix(key_base ^ pair_idx.wrapping_mul(2)));
        let u2 = uniform_open_01(SplitMix64::mix(
            key_base ^ pair_idx.wrapping_mul(2).wrapping_add(1),
        ));
        let r = (-2.0 * u1.ln()).sqrt() * std64;
        let theta = 2.0 * std::f64::consts::PI * u2;
        out[i] = (r * theta.cos()) as f32;
        if i + 1 < out.len() {
            out[i + 1] = (r * theta.sin()) as f32;
        }
        i += 2;
        pair_idx += 1;
    }
}

/// One active streaming generation session for a single chunk.
pub trait PhononChunkSession: Send {
    /// Generates one latent frame using `noise` (`[PHONON_LATENT_DIM]`).
    fn step_frame(&mut self, noise: &[f32]) -> SirenResult<FrameStepOutput>;

    /// Decodes `n_frames` buffered latent frames (`[n_frames * PHONON_LATENT_DIM]`) to PCM.
    fn decode_frames(&mut self, latents: &[f32], n_frames: usize) -> SirenResult<Vec<f32>>;
}

/// Execution boundary between `family.rs` orchestration and backend execution.
pub trait PhononRunner: Send + Sync {
    fn sample_rate(&self) -> i32;
    fn has_voice(&self, id: &str) -> bool;
    fn default_temp(&self) -> f32;
    fn default_seed(&self) -> u64;
    fn eos_threshold(&self) -> f32;
    fn prepare_and_tokenize(&self, text: &str) -> (Vec<PhononChunk>, usize);
    fn tokenize_text(&self, text: &str) -> Vec<i32>;
    fn new_session(
        &self,
        voice_id: &str,
        chunk_tokens: &[i32],
    ) -> SirenResult<Box<dyn PhononChunkSession>>;
    fn rebuild_session(
        &self,
        voice_id: &str,
        chunk_tokens: &[i32],
        prior_latents: &[f32],
        frames_already_decoded: usize,
    ) -> SirenResult<Box<dyn PhononChunkSession>>;
}

fn lookup_token_embs(
    assets: &PhononAssets,
    tokens: &[i32],
    append_bos: bool,
) -> SirenResult<Vec<f32>> {
    let d = assets.config.d_model;
    let extra = usize::from(append_bos);
    let mut buf = Vec::with_capacity((tokens.len() + extra) * d);
    for &id in tokens {
        if id < 0 || (id as usize) >= assets.vocab_size {
            return Err(SirenError::invalid_use(format!(
                "phonon: token id {id} out of vocab range {}",
                assets.vocab_size
            )));
        }
        let off = (id as usize) * d;
        buf.extend_from_slice(&assets.token_embd[off..off + d]);
    }
    if append_bos {
        buf.extend_from_slice(&assets.audio_bos);
    }
    Ok(buf)
}

/// CPU implementation of [`PhononRunner`] with cached voice KV prefixes.
pub struct CpuPhononRunner {
    assets: Arc<PhononAssets>,
    pool: Arc<CpuPool>,
    voice_kv_cache: Mutex<HashMap<String, KvCache>>,
    temp: f32,
    seed: u64,
}

impl CpuPhononRunner {
    pub fn new(assets: Arc<PhononAssets>, n_threads: usize) -> Self {
        let pool = Arc::new(CpuPool::new(n_threads.max(1)));
        Self {
            assets,
            pool,
            voice_kv_cache: Mutex::new(HashMap::new()),
            temp: PHONON_DEFAULT_TEMP,
            seed: PHONON_DEFAULT_SEED,
        }
    }

    pub fn with_temp_and_seed(mut self, temp: f32, seed: u64) -> Self {
        self.temp = temp;
        self.seed = seed;
        self
    }

    pub fn assets(&self) -> &PhononAssets {
        &self.assets
    }

    pub fn pool(&self) -> &CpuPool {
        &self.pool
    }

    fn cloned_voice_kv(&self, voice_id: &str) -> SirenResult<KvCache> {
        {
            let guard = self
                .voice_kv_cache
                .lock()
                .map_err(|_| SirenError::internal("phonon: voice kv lock poisoned"))?;
            if let Some(cached) = guard.get(voice_id) {
                return Ok(cached.clone());
            }
        }
        let voice = self.assets.voices.get(voice_id).ok_or_else(|| {
            SirenError::invalid_use(format!("phonon: unknown voice '{voice_id}'"))
        })?;
        let mut kv = self.assets.backbone.new_kv_cache();
        let mut scratch = self.assets.backbone.new_scratch(voice.n_frames);
        let mut dummy = vec![0.0f32; self.assets.config.d_model];
        self.assets.backbone.forward_last(
            &self.pool,
            &voice.data,
            voice.n_frames,
            &mut kv,
            &mut scratch,
            &mut dummy,
        )?;
        let mut guard = self
            .voice_kv_cache
            .lock()
            .map_err(|_| SirenError::internal("phonon: voice kv lock poisoned"))?;
        guard.insert(voice_id.to_owned(), kv.clone());
        Ok(kv)
    }

    /// Runs a single chunk end-to-end with externally provided per-step noise vectors
    /// and collects intermediate tensors and stage timings for verification.
    pub fn synthesize_chunk_with_noise(
        &self,
        voice_id: &str,
        tokens: &[i32],
        noise_all: &[f32],
        max_steps: usize,
        frames_after: usize,
        decode_group: usize,
    ) -> SirenResult<SynthesisDebugOutput> {
        let d = self.assets.config.d_model;
        let ldim = self.assets.config.latent_dim;
        if noise_all.len() < max_steps * ldim {
            return Err(SirenError::invalid_use(
                "phonon: noise buffer too short for max_steps",
            ));
        }

        let t_total = Instant::now();
        let mut kv = self.cloned_voice_kv(voice_id)?;
        let text_bos = lookup_token_embs(&self.assets, tokens, true)?;
        let seq_len = tokens.len() + 1;
        let mut tfm_scratch = self.assets.backbone.new_scratch(seq_len.max(1));
        let mut h_cur = vec![0.0f32; d];

        let t_prefill = Instant::now();
        let t0 = timing::is_enabled().then(Instant::now);
        self.assets.backbone.forward_last(
            &self.pool,
            &text_bos,
            seq_len,
            &mut kv,
            &mut tfm_scratch,
            &mut h_cur,
        )?;
        if let Some(t0) = t0 {
            timing::record(
                "phonon_prefill",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                seq_len,
            );
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let prefill_h = h_cur.clone();

        let mut flow_scratch = self.assets.flow.new_scratch();
        let mut latent = vec![0.0f32; ldim];
        let mut next_embd = vec![0.0f32; d];
        let mut h_states = Vec::with_capacity(max_steps * d);
        let mut eos_scores = Vec::with_capacity(max_steps);
        let mut feats_kept = Vec::with_capacity(max_steps * ldim);
        let mut gen_embd = Vec::with_capacity(max_steps * d);
        let mut eos_step: Option<usize> = None;
        let mut backbone_ms = 0.0;
        let mut flow_ms = 0.0;
        let mut n_frames_generated = 0usize;

        for step_idx in 0..max_steps {
            h_states.extend_from_slice(&h_cur);
            let noise = &noise_all[step_idx * ldim..(step_idx + 1) * ldim];

            let tf = Instant::now();
            let eos = self.assets.flow.step(
                &self.pool,
                &h_cur,
                noise,
                &mut flow_scratch,
                &mut latent,
                &mut next_embd,
            )?;
            flow_ms += tf.elapsed().as_secs_f64() * 1000.0;

            eos_scores.push(eos);
            gen_embd.extend_from_slice(&next_embd);
            n_frames_generated += 1;

            if eos_step.is_none() && eos > self.assets.config.eos_threshold {
                eos_step = Some(step_idx);
            }
            if let Some(es) = eos_step
                && step_idx >= es + frames_after
            {
                break;
            }
            feats_kept.extend_from_slice(&latent);

            let tb = Instant::now();
            self.assets.backbone.forward_last(
                &self.pool,
                &next_embd,
                1,
                &mut kv,
                &mut tfm_scratch,
                &mut h_cur,
            )?;
            backbone_ms += tb.elapsed().as_secs_f64() * 1000.0;
        }

        let n_frames_kept = feats_kept.len() / ldim;
        let mut mimi_state = self.assets.mimi.new_state();
        let mut audio = Vec::with_capacity(n_frames_kept * self.assets.mimi.samples_per_frame());
        let mut quant_up_ms = 0.0;
        let mut mimi_tfm_ms = 0.0;
        let mut seanet_ms = 0.0;
        let group = decode_group.max(1);
        let mut off = 0usize;
        while off < n_frames_kept {
            let take = (n_frames_kept - off).min(group);
            let (chunk_pcm, mt) = self.assets.mimi.decode_frames_timed(
                &self.pool,
                &feats_kept[off * ldim..(off + take) * ldim],
                take,
                &mut mimi_state,
            )?;
            quant_up_ms += mt.quant_up_ms;
            mimi_tfm_ms += mt.tfm_ms;
            seanet_ms += mt.seanet_ms;
            audio.extend_from_slice(&chunk_pcm);
            off += take;
        }

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok(SynthesisDebugOutput {
            prefill_h,
            h_states,
            eos_scores,
            feats_kept,
            gen_embd,
            audio,
            timings: SynthesisTimings {
                prefill_ms,
                backbone_ms,
                flow_ms,
                quant_up_ms,
                mimi_tfm_ms,
                seanet_ms,
                total_ms,
                n_frames_generated,
                n_frames_kept,
            },
        })
    }
}

struct CpuChunkSession {
    assets: Arc<PhononAssets>,
    pool: Arc<CpuPool>,
    kv: KvCache,
    tfm_scratch: TransformerScratch,
    flow_scratch: FlowScratch,
    mimi_state: MimiState,
    h_cur: Vec<f32>,
    next_embd: Vec<f32>,
    latent_buf: Vec<f32>,
    has_pending_embd: bool,
}

impl PhononChunkSession for CpuChunkSession {
    fn step_frame(&mut self, noise: &[f32]) -> SirenResult<FrameStepOutput> {
        let ldim = self.assets.config.latent_dim;
        if noise.len() != ldim {
            return Err(SirenError::invalid_use(format!(
                "phonon: noise len {} != expected {ldim}",
                noise.len()
            )));
        }
        if self.has_pending_embd {
            let t0 = timing::is_enabled().then(Instant::now);
            self.assets.backbone.forward_last(
                &self.pool,
                &self.next_embd,
                1,
                &mut self.kv,
                &mut self.tfm_scratch,
                &mut self.h_cur,
            )?;
            if let Some(t0) = t0 {
                timing::record(
                    "phonon_backbone",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    0.0,
                    1,
                );
            }
            self.has_pending_embd = false;
        }
        let t_flow = timing::is_enabled().then(Instant::now);
        let eos_score = self.assets.flow.step(
            &self.pool,
            &self.h_cur,
            noise,
            &mut self.flow_scratch,
            &mut self.latent_buf,
            &mut self.next_embd,
        )?;
        if let Some(t0) = t_flow {
            timing::record("phonon_flow", t0.elapsed().as_secs_f64() * 1000.0, 0.0, 1);
        }
        self.has_pending_embd = true;
        let mut latent = [0.0f32; PHONON_LATENT_DIM];
        latent.copy_from_slice(&self.latent_buf[..PHONON_LATENT_DIM]);
        let is_eos = eos_score > self.assets.config.eos_threshold;
        Ok(FrameStepOutput {
            eos_score,
            latent,
            is_eos,
        })
    }

    fn decode_frames(&mut self, latents: &[f32], n_frames: usize) -> SirenResult<Vec<f32>> {
        let t0 = timing::is_enabled().then(Instant::now);
        let out =
            self.assets
                .mimi
                .decode_frames(&self.pool, latents, n_frames, &mut self.mimi_state)?;
        if let Some(t0) = t0 {
            timing::record(
                "phonon_mimi",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                n_frames,
            );
        }
        Ok(out)
    }
}

impl PhononRunner for CpuPhononRunner {
    fn sample_rate(&self) -> i32 {
        self.assets.config.sample_rate as i32
    }

    fn has_voice(&self, id: &str) -> bool {
        self.assets.voices.contains_key(id)
    }

    fn default_temp(&self) -> f32 {
        self.temp
    }

    fn default_seed(&self) -> u64 {
        self.seed
    }

    fn eos_threshold(&self) -> f32 {
        self.assets.config.eos_threshold
    }

    fn prepare_and_tokenize(&self, text: &str) -> (Vec<PhononChunk>, usize) {
        let (prepared, norm_unk) = normalize_for_phonon(text);
        if prepared.is_empty() {
            return (Vec::new(), norm_unk);
        }
        let (ids, tok_unk) = self.assets.tokenizer.encode_with_unknowns(&prepared);
        let raw_chunks = split_chunks(&self.assets.tokenizer, &ids, PHONON_MAX_CHUNK_TOKENS);
        let chunks = raw_chunks
            .into_iter()
            .filter(|t| !t.is_empty())
            .map(|tokens| PhononChunk {
                text: decode_tokens_text(&self.assets.tokenizer, &tokens),
                tokens,
                retried_split: false,
            })
            .collect();
        (chunks, norm_unk + tok_unk)
    }

    fn tokenize_text(&self, text: &str) -> Vec<i32> {
        let prepared = prepare_text(text);
        if prepared.is_empty() {
            return Vec::new();
        }
        self.assets.tokenizer.encode(&prepared)
    }

    fn new_session(
        &self,
        voice_id: &str,
        chunk_tokens: &[i32],
    ) -> SirenResult<Box<dyn PhononChunkSession>> {
        let d = self.assets.config.d_model;
        let ldim = self.assets.config.latent_dim;
        let mut kv = self.cloned_voice_kv(voice_id)?;
        let text_bos = lookup_token_embs(&self.assets, chunk_tokens, true)?;
        let seq_len = chunk_tokens.len() + 1;
        let mut tfm_scratch = self.assets.backbone.new_scratch(seq_len.max(1));
        let mut h_cur = vec![0.0f32; d];
        let t0 = timing::is_enabled().then(Instant::now);
        self.assets.backbone.forward_last(
            &self.pool,
            &text_bos,
            seq_len,
            &mut kv,
            &mut tfm_scratch,
            &mut h_cur,
        )?;
        if let Some(t0) = t0 {
            timing::record(
                "phonon_prefill",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                seq_len,
            );
        }
        let flow_scratch = self.assets.flow.new_scratch();
        let mimi_state = self.assets.mimi.new_state();
        Ok(Box::new(CpuChunkSession {
            assets: Arc::clone(&self.assets),
            pool: Arc::clone(&self.pool),
            kv,
            tfm_scratch,
            flow_scratch,
            mimi_state,
            h_cur,
            next_embd: vec![0.0f32; d],
            latent_buf: vec![0.0f32; ldim],
            has_pending_embd: false,
        }))
    }

    fn rebuild_session(
        &self,
        voice_id: &str,
        chunk_tokens: &[i32],
        prior_latents: &[f32],
        frames_already_decoded: usize,
    ) -> SirenResult<Box<dyn PhononChunkSession>> {
        let ldim = self.assets.config.latent_dim;
        if !prior_latents.len().is_multiple_of(ldim) {
            return Err(SirenError::invalid_use(
                "phonon: prior_latents length not divisible by latent_dim",
            ));
        }
        let n_prior = prior_latents.len() / ldim;
        if frames_already_decoded > n_prior {
            return Err(SirenError::invalid_use(
                "phonon: frames_already_decoded exceeds prior latent count",
            ));
        }

        let d = self.assets.config.d_model;
        let mut kv = self.cloned_voice_kv(voice_id)?;
        let text_bos = lookup_token_embs(&self.assets, chunk_tokens, true)?;
        let seq_len = chunk_tokens.len() + 1;
        let mut tfm_scratch = self.assets.backbone.new_scratch(seq_len.max(1));
        let mut h_cur = vec![0.0f32; d];
        let t0 = timing::is_enabled().then(Instant::now);
        self.assets.backbone.forward_last(
            &self.pool,
            &text_bos,
            seq_len,
            &mut kv,
            &mut tfm_scratch,
            &mut h_cur,
        )?;
        if let Some(t0) = t0 {
            timing::record(
                "phonon_prefill",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                seq_len,
            );
        }

        // Replay each prior latent step-by-step (seq_len=1) so backbone KV and hidden
        // state are bit-identical to an uninterrupted streaming run.
        let mut embd = vec![0.0f32; d];
        for f in 0..n_prior {
            self.assets.flow.project_latent(
                &self.pool,
                &prior_latents[f * ldim..(f + 1) * ldim],
                &mut embd,
            )?;
            self.assets.backbone.forward_last(
                &self.pool,
                &embd,
                1,
                &mut kv,
                &mut tfm_scratch,
                &mut h_cur,
            )?;
        }

        // Replay decoded frames using the active group cadence so Mimi state
        // is bit-identical to an uninterrupted streaming run.
        let (first_group_sz, later_group_sz) = super::family::effective_group_sizes();
        let mut mimi_state = self.assets.mimi.new_state();
        let mut off = 0usize;
        let mut first_group = true;
        while off < frames_already_decoded {
            let group = if first_group {
                first_group_sz
            } else {
                later_group_sz
            };
            let take = (frames_already_decoded - off).min(group);
            let _ = self.assets.mimi.decode_frames(
                &self.pool,
                &prior_latents[off * ldim..(off + take) * ldim],
                take,
                &mut mimi_state,
            )?;
            off += take;
            first_group = false;
        }

        Ok(Box::new(CpuChunkSession {
            assets: Arc::clone(&self.assets),
            pool: Arc::clone(&self.pool),
            kv,
            tfm_scratch,
            flow_scratch: self.assets.flow.new_scratch(),
            mimi_state,
            h_cur,
            next_embd: embd,
            latent_buf: vec![0.0f32; ldim],
            has_pending_embd: false,
        }))
    }
}
