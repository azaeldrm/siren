//! Soprano text preparation, chunking, sampling, and Qwen3 autoregressive LM session.
//!
//! Privacy: never logs or formats spoken text, normalized text, or token IDs.

use std::fmt;
use std::time::Instant;

use siren_core::normalize::{NormalizeOptions, fold_latin_to_ascii, normalize_english};
use siren_core::rng::SplitMix64;
use siren_core::sentences::split_sentences;
use siren_core::split::split_text_once;
use siren_core::tokenizer_bpe::BpeTokenizer;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::kernels::{QuantizedMatrix, softmax_inplace};
use siren_cpu::transformer::{KvCache, TransformerScratch};

use super::weights::SopranoAssets;

/// Maximum target character length per synthesis chunk (clauses stay whole under this limit).
pub const SOPRANO_MAX_CHUNK_CHARS: usize = 300;
/// Maximum text token count per prompt so substantial context remains for acoustic frames.
pub const SOPRANO_MAX_PROMPT_TEXT_TOKENS: usize = 256;
/// Upper bound on generated acoustic steps per chunk.
pub const SOPRANO_DEFAULT_MAX_STEPS: usize = 512;

/// Sampling parameters for the Soprano LM.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SopranoSamplingConfig {
    /// Sampling temperature (`<= 0.0` selects deterministic greedy argmax).
    pub temperature: f32,
    /// Nucleus sampling cutoff in `(0, 1]`, applied when `temperature > 0.0`.
    pub top_p: f32,
    /// Repetition penalty (`1.0` disables the penalty).
    pub repetition_penalty: f32,
    /// Number of most-recent tokens considered for repetition penalty (`0` = all tokens).
    pub penalty_last_n: usize,
    /// Whether prompt tokens are included in the repetition penalty window.
    pub penalty_include_prompt: bool,
    /// Seed for deterministic SplitMix64 sampling.
    pub seed: u64,
}

impl SopranoSamplingConfig {
    /// Deterministic greedy decoding with repetition penalty disabled.
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            penalty_last_n: 64,
            penalty_include_prompt: false,
            seed: 0,
        }
    }

    /// Publisher default decoding (greedy with repetition penalty across prompt + generated).
    pub const fn publisher_default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            repetition_penalty: 1.2,
            penalty_last_n: 64,
            penalty_include_prompt: true,
            seed: 0,
        }
    }

    /// Deterministic seeded stochastic decoding with nucleus sampling.
    pub const fn stochastic(seed: u64) -> Self {
        Self {
            temperature: 0.3,
            top_p: 0.95,
            repetition_penalty: 1.2,
            penalty_last_n: 64,
            penalty_include_prompt: false,
            seed,
        }
    }
    /// Validates sampling hyperparameters, rejecting non-finite, out-of-range, or
    /// sub-normal scaling values that would overflow logits or softmax.
    pub fn validate(&self) -> SirenResult<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SirenError::invalid_use(format!(
                "soprano: invalid temperature ({})",
                self.temperature
            )));
        }
        if self.temperature > 0.0 && self.temperature < 1e-6 {
            return Err(SirenError::invalid_use(format!(
                "soprano: positive temperature ({}) must be >= 1e-6",
                self.temperature
            )));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SirenError::invalid_use(format!(
                "soprano: top_p ({}) must be finite and in (0, 1]",
                self.top_p
            )));
        }
        if !self.repetition_penalty.is_finite()
            || self.repetition_penalty < 1e-6
            || self.repetition_penalty > 1e6
        {
            return Err(SirenError::invalid_use(format!(
                "soprano: repetition_penalty ({}) must be finite and in [1e-6, 1e6]",
                self.repetition_penalty
            )));
        }
        Ok(())
    }
}

impl Default for SopranoSamplingConfig {
    fn default() -> Self {
        Self::publisher_default()
    }
}

const SOPRANO_TITLES: &[(&str, &str)] = &[
    ("Prof.", "Professor"),
    ("Capt.", "Captain"),
    ("Ms.", "Mizz"),
    ("Gen.", "General"),
    ("Col.", "Colonel"),
    ("Lt.", "Lieutenant"),
    ("Sgt.", "Sergeant"),
    ("Rev.", "Reverend"),
    ("Sen.", "Senator"),
    ("Gov.", "Governor"),
    ("Rep.", "Representative"),
    ("Hon.", "Honorable"),
    ("Jr.", "Junior"),
    ("Sr.", "Senior"),
];

const SOPRANO_DOTTED_INITIALISMS: &[(&str, &str)] = &[
    ("a.m.", "a m"),
    ("A.M.", "a m"),
    ("p.m.", "p m"),
    ("P.M.", "p m"),
    ("U.S.", "u s"),
    ("u.s.", "u s"),
    ("U.K.", "u k"),
    ("u.k.", "u k"),
    ("E.U.", "e u"),
    ("e.u.", "e u"),
    ("U.N.", "u n"),
    ("u.n.", "u n"),
];

const SOPRANO_CAPS_INITIALISMS: &[(&str, &str)] = &[
    ("AM", "a m"),
    ("PM", "p m"),
    ("US", "u s"),
    ("UK", "u k"),
    ("EU", "e u"),
    ("UN", "u n"),
    ("EST", "e s t"),
    ("EDT", "e d t"),
    ("CST", "c s t"),
    ("CDT", "c d t"),
    ("MST", "m s t"),
    ("MDT", "m d t"),
    ("PST", "p s t"),
    ("PDT", "p d t"),
    ("UTC", "u t c"),
    ("GMT", "g m t"),
    ("BST", "b s t"),
    ("CET", "c e t"),
    ("CEST", "c e s t"),
    ("IST", "i s t"),
    ("JST", "j s t"),
    ("BC", "b c"),
    ("BCE", "b c e"),
    ("AD", "a d"),
    ("CE", "c e"),
    ("AA", "a a"),
    ("AAA", "a a a"),
];

fn adjacent_ascii_word(slice: &str, from_end: bool) -> Option<&str> {
    let bytes = slice.as_bytes();
    if from_end {
        let mut end = bytes.len();
        while end > 0 && !bytes[end - 1].is_ascii_alphanumeric() {
            end -= 1;
        }
        let mut start = end;
        while start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'-') {
            start -= 1;
        }
        (start < end).then_some(&slice[start..end])
    } else {
        let mut start = 0usize;
        while start < bytes.len() && !bytes[start].is_ascii_alphanumeric() {
            start += 1;
        }
        let mut end = start;
        while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'-') {
            end += 1;
        }
        (start < end).then_some(&slice[start..end])
    }
}

fn is_plain_all_caps_word(word: &str) -> bool {
    word.len() >= 2
        && word.bytes().all(|b| b.is_ascii_uppercase())
        && !SOPRANO_CAPS_INITIALISMS.iter().any(|&(k, _)| k == word)
}

fn is_number_word_token(word: &str) -> bool {
    if word.bytes().any(|b| b.is_ascii_digit()) {
        return true;
    }
    let last = word.rsplit('-').next().unwrap_or(word);
    matches!(
        last.to_ascii_lowercase().as_str(),
        "zero"
            | "oh"
            | "one"
            | "two"
            | "three"
            | "four"
            | "five"
            | "six"
            | "seven"
            | "eight"
            | "nine"
            | "ten"
            | "eleven"
            | "twelve"
            | "thirteen"
            | "fourteen"
            | "fifteen"
            | "sixteen"
            | "seventeen"
            | "eighteen"
            | "nineteen"
            | "twenty"
            | "thirty"
            | "forty"
            | "fifty"
            | "sixty"
            | "seventy"
            | "eighty"
            | "ninety"
            | "hundred"
            | "thousand"
            | "o'clock"
    )
}

fn should_expand_caps_initialism(pat: &str, before: &str, after: &str) -> bool {
    let prev = adjacent_ascii_word(before, true);
    let next = adjacent_ascii_word(after, false);
    let standalone = prev.is_none() && next.is_none();
    if standalone {
        return true;
    }
    let in_shouting_context =
        prev.is_some_and(is_plain_all_caps_word) || next.is_some_and(is_plain_all_caps_word);
    match pat {
        // Common English words or eras: require numeric context unless standalone,
        // and never rewrite inside ALL-CAPS prose like "I AM SURE" or "AN AD FOR SALE".
        "AM" | "PM" | "AD" | "BC" | "BCE" | "CE" => {
            !in_shouting_context && prev.is_some_and(is_number_word_token)
        }
        // "US" collides with the pronoun "us" inside ALL-CAPS headings ("TELL US NOW").
        "US" | "AA" | "AAA" => !in_shouting_context,
        _ => true,
    }
}

fn needs_trailing_sentence_period(pat: &str, after: &str) -> bool {
    let trimmed = after.trim_start_matches(|c: char| c.is_whitespace());
    if trimmed.is_empty() {
        return true;
    }
    let is_time_suffix = matches!(pat, "a.m." | "A.M." | "p.m." | "P.M.");
    is_time_suffix
        && trimmed.len() < after.len()
        && trimmed
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
}

fn expand_soprano_tokens(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let bytes = input.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let prev_boundary = i == 0
            || input[..i]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '.');

        if prev_boundary {
            let rest = &input[i..];

            if let Some(&(pat, rep)) = SOPRANO_DOTTED_INITIALISMS.iter().find(|&&(pat, _)| {
                rest.starts_with(pat)
                    && rest[pat.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_ascii_alphanumeric() && c != '.')
            }) {
                out.push_str(rep);
                let after = &rest[pat.len()..];
                if needs_trailing_sentence_period(pat, after) {
                    out.push('.');
                }
                i += pat.len();
                continue;
            }

            if let Some(&(pat, rep)) = SOPRANO_TITLES.iter().find(|&&(pat, _)| {
                rest.starts_with(pat)
                    && rest[pat.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_ascii_alphanumeric())
            }) {
                out.push_str(rep);
                i += pat.len();
                continue;
            }

            if let Some(&(pat, rep)) = SOPRANO_CAPS_INITIALISMS.iter().find(|&&(pat, _)| {
                rest.starts_with(pat)
                    && rest[pat.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_ascii_alphanumeric())
                    && should_expand_caps_initialism(pat, &input[..i], &rest[pat.len()..])
            }) {
                out.push_str(rep);
                i += pat.len();
                continue;
            }
        }

        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Normalizes English text for Soprano's vocabulary and strips unsupported characters.
///
/// Returns `(cleaned_text, unknown_symbols_count)`. If no ASCII alphanumeric characters remain,
/// `cleaned_text` is empty so callers can emit no-speech cleanly.
pub fn normalize_for_soprano(text: &str) -> (String, usize) {
    let norm = normalize_english(text, &NormalizeOptions::english_default()).text;
    let expanded = expand_soprano_tokens(&norm);
    let mut filtered = String::with_capacity(expanded.len());
    let mut unknown_symbols = 0usize;

    for ch in expanded.chars() {
        if ch.is_ascii_alphanumeric() {
            filtered.push(ch);
        } else if let Some(folded) = fold_latin_to_ascii(ch) {
            if ch.is_uppercase() {
                let mut chars = folded.chars();
                if let Some(first) = chars.next() {
                    filtered.push(first.to_ascii_uppercase());
                    filtered.push_str(chars.as_str());
                }
            } else {
                filtered.push_str(folded);
            }
        } else if ch.is_whitespace() {
            filtered.push(' ');
        } else {
            match ch {
                '.' | ',' | '!' | '?' | '\'' | '"' | '-' | '$' | '%' | '&' | '/' | '+' => {
                    filtered.push(ch);
                }
                // Map punctuation absent from Soprano's vocabulary to natural pauses/spaces
                // without inflating unknown symbol counts.
                ';' | ':' => filtered.push(','),
                '(' | ')' | '[' | ']' | '{' | '}' | '*' => filtered.push(' '),
                '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => filtered.push('\''),
                '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => filtered.push('"'),
                '\u{2013}' | '\u{2014}' | '\u{2212}' => filtered.push('-'),
                '\u{2026}' => filtered.push_str("..."),
                _ => {
                    unknown_symbols += 1;
                    filtered.push(' ');
                }
            }
        }
    }

    // Deduplicate repeated punctuation (preserving `...`) and collapse triple+ ASCII letters.
    let mut deduped = String::with_capacity(filtered.len());
    let chars: Vec<char> = filtered.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '.' {
            let start = i;
            while i < chars.len() && chars[i] == '.' {
                i += 1;
            }
            let run = i - start;
            if run >= 3 {
                deduped.push_str("...");
            } else {
                deduped.push('.');
            }
            continue;
        }
        if matches!(ch, ',' | '!' | '?' | '-') {
            while i < chars.len() && chars[i] == ch {
                i += 1;
            }
            deduped.push(ch);
            continue;
        }
        if ch.is_ascii_alphabetic() {
            let lower = ch.to_ascii_lowercase();
            let start = i;
            while i < chars.len() && chars[i].to_ascii_lowercase() == lower {
                i += 1;
            }
            let take = (i - start).min(2);
            for &c in &chars[start..start + take] {
                deduped.push(c);
            }
            continue;
        }
        deduped.push(ch);
        i += 1;
    }

    // Collapse whitespace runs to a single ASCII space and trim.
    let mut cleaned = String::with_capacity(deduped.len());
    let mut prev_space = true;
    for ch in deduped.chars() {
        if ch == ' ' {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(ch);
            prev_space = false;
        }
    }
    if cleaned.ends_with(' ') {
        cleaned.pop();
    }

    if !cleaned.chars().any(|c| c.is_ascii_alphanumeric()) {
        return (String::new(), unknown_symbols);
    }

    (cleaned, unknown_symbols)
}

/// Splits text into Soprano synthesis chunks, keeping sentences and clauses whole whenever
/// they fit within `max_chars` and `max_text_tokens`.
pub fn split_soprano_chunks(
    text: &str,
    tokenizer: &BpeTokenizer,
    max_chars: usize,
    max_text_tokens: usize,
) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let char_limit = max_chars.max(1);
    let tok_limit = max_text_tokens.max(1);

    let fits = |s: &str| -> bool {
        s.chars().count() <= char_limit && tokenizer.encode(s).len() <= tok_limit
    };

    let mut chunks = Vec::new();
    let sentence_spans = split_sentences(trimmed);
    let initial: Vec<&str> = if sentence_spans.is_empty() {
        vec![trimmed]
    } else {
        sentence_spans
            .into_iter()
            .map(|sp| sp.slice(trimmed).trim())
            .filter(|s| !s.is_empty())
            .collect()
    };

    let mut pending: Vec<String> = Vec::new();
    for sent in initial {
        if fits(sent) {
            chunks.push(sent.to_owned());
        } else {
            pending.push(sent.to_owned());
            while let Some(piece) = pending.pop() {
                if fits(&piece) {
                    chunks.push(piece);
                } else if let Some(pair) = split_text_once(&piece) {
                    let first = pair.first.slice(&piece).trim();
                    let second = pair.second.slice(&piece).trim();
                    if !second.is_empty() {
                        pending.push(second.to_owned());
                    }
                    if !first.is_empty() {
                        pending.push(first.to_owned());
                    }
                } else {
                    chunks.push(piece);
                }
            }
        }
    }

    chunks
}

/// Computes a safe acoustic step budget for a prompt with `text_token_len` text tokens.
pub fn step_budget(text_token_len: usize, prompt_len: usize, ctx_len: usize) -> usize {
    let base = text_token_len
        .saturating_mul(4)
        .saturating_add(64)
        .clamp(64, SOPRANO_DEFAULT_MAX_STEPS);
    base.min(ctx_len.saturating_sub(prompt_len))
}

/// Builds the framed Soprano prompt `[STOP, TEXT, ...encoded..., START]`.
pub fn build_prompt_tokens(assets: &SopranoAssets, text: &str) -> SirenResult<Vec<i32>> {
    let encoded = assets.tokenizer.encode(text);
    if encoded.is_empty() {
        return Err(SirenError::invalid_use(
            "soprano: text produced no prompt tokens",
        ));
    }
    let total = encoded
        .len()
        .checked_add(3)
        .ok_or_else(|| SirenError::invalid_use("soprano: prompt length overflow"))?;
    let ctx_len = assets.backbone_config.context_length;
    if total >= ctx_len {
        return Err(SirenError::invalid_use(format!(
            "soprano: prompt length ({total}) exceeds context length ({ctx_len})"
        )));
    }
    let mut prompt = Vec::with_capacity(total);
    prompt.push(assets.special_tokens.stop_id);
    prompt.push(assets.special_tokens.text_id);
    prompt.extend_from_slice(&encoded);
    prompt.push(assets.special_tokens.start_id);
    Ok(prompt)
}

/// Detects degenerate hidden-state loops (L1 step difference `< 300.0` for `> 16` consecutive steps).
pub fn detect_hidden_state_loop(h_states: &[f32], d_model: usize) -> bool {
    if d_model == 0 {
        return false;
    }
    let n_frames = h_states.len() / d_model;
    if n_frames < 2 {
        return false;
    }
    let mut streak = 0usize;
    for t in 1..n_frames {
        let prev = &h_states[(t - 1) * d_model..t * d_model];
        let cur = &h_states[t * d_model..(t + 1) * d_model];
        let mut l1 = 0.0f32;
        for (&a, &b) in prev.iter().zip(cur.iter()) {
            l1 += (a - b).abs();
        }
        if l1 < 300.0 {
            streak += 1;
            if streak > 16 {
                return true;
            }
        } else {
            streak = 0;
        }
    }
    false
}

/// Output of a complete autoregressive LM generation run.
pub struct LmGenerationOutput {
    pub prompt_tokens: Vec<i32>,
    pub gen_tokens: Vec<i32>,
    /// Flat row-major `[n_frames, d_model]` post-`output_norm` hidden states for non-EOS tokens.
    pub h_states: Vec<f32>,
    pub n_frames: usize,
    pub stopped_by_eos: bool,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

impl fmt::Debug for LmGenerationOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LmGenerationOutput")
            .field("prompt_len", &self.prompt_tokens.len())
            .field("gen_len", &self.gen_tokens.len())
            .field("n_frames", &self.n_frames)
            .field("stopped_by_eos", &self.stopped_by_eos)
            .field("prefill_ms", &self.prefill_ms)
            .field("decode_ms", &self.decode_ms)
            .finish()
    }
}

/// Stateful autoregressive Qwen3 LM session with reusable KV cache and scratch buffers.
pub struct SopranoLmSession {
    cache: KvCache,
    max_seq_len: usize,
    scratch: TransformerScratch,
    q8_act: QuantizedMatrix,
    logits_buf: Vec<f32>,
    penalty_buf: Vec<f32>,
    seen_stamp: Vec<u32>,
    stamp_gen: u32,
    sort_buf: Vec<(f32, usize)>,
    emb_buf: Vec<f32>,
    h_next: Vec<f32>,
    prompt_tokens: Vec<i32>,
    gen_tokens: Vec<i32>,
    sampling: SopranoSamplingConfig,
    rng: SplitMix64,
    finished: bool,
    prefill_ms: f64,
    decode_ms: f64,
    n_steps: usize,
}

impl fmt::Debug for SopranoLmSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SopranoLmSession")
            .field("prompt_len", &self.prompt_tokens.len())
            .field("gen_len", &self.gen_tokens.len())
            .field("kv_pos", &self.cache.pos())
            .field("n_steps", &self.n_steps)
            .field("finished", &self.finished)
            .field("sampling", &self.sampling)
            .field("prefill_ms", &self.prefill_ms)
            .field("decode_ms", &self.decode_ms)
            .finish()
    }
}

fn validate_tokens(tokens: &[i32], vocab_size: usize, label: &str) -> SirenResult<()> {
    for &tok in tokens {
        if tok < 0 || (tok as usize) >= vocab_size {
            return Err(SirenError::invalid_use(format!(
                "soprano: {label} contains out-of-range token id (vocab {vocab_size})"
            )));
        }
    }
    Ok(())
}

impl SopranoLmSession {
    /// Prefills `prompt_tokens` and prepares logits and hidden state for the first decode step.
    pub fn prefill(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        sampling: SopranoSamplingConfig,
    ) -> SirenResult<Self> {
        Self::build_internal(
            assets,
            pool,
            prompt_tokens,
            &[],
            sampling,
            assets.backbone_config.context_length,
        )
    }

    /// Prefills `prompt_tokens` with an explicit KV cache capacity capped to `context_length`.
    pub fn prefill_with_capacity(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        sampling: SopranoSamplingConfig,
        kv_capacity: usize,
    ) -> SirenResult<Self> {
        Self::build_internal(assets, pool, prompt_tokens, &[], sampling, kv_capacity)
    }

    /// Rebuilds an exact LM session state from saved `prompt_tokens` and `prior_gen_tokens`
    /// in a single prefill pass (for deterministic resume).
    pub fn rebuild_from_tokens(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        prior_gen_tokens: &[i32],
        sampling: SopranoSamplingConfig,
    ) -> SirenResult<Self> {
        Self::build_internal(
            assets,
            pool,
            prompt_tokens,
            prior_gen_tokens,
            sampling,
            assets.backbone_config.context_length,
        )
    }

    /// Rebuilds an exact LM session state with an explicit KV cache capacity capped to
    /// `context_length`.
    pub fn rebuild_from_tokens_with_capacity(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        prior_gen_tokens: &[i32],
        sampling: SopranoSamplingConfig,
        kv_capacity: usize,
    ) -> SirenResult<Self> {
        Self::build_internal(
            assets,
            pool,
            prompt_tokens,
            prior_gen_tokens,
            sampling,
            kv_capacity,
        )
    }

    fn build_internal(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        prior_gen_tokens: &[i32],
        sampling: SopranoSamplingConfig,
        kv_capacity: usize,
    ) -> SirenResult<Self> {
        if prompt_tokens.is_empty() {
            return Err(SirenError::invalid_use(
                "soprano: prompt_tokens must be non-empty",
            ));
        }
        sampling.validate()?;
        let cfg = &assets.backbone_config;
        let vocab = cfg.vocab_size;
        let d = cfg.d_model;
        let ctx = cfg.context_length;
        validate_tokens(prompt_tokens, vocab, "prompt_tokens")?;
        validate_tokens(prior_gen_tokens, vocab, "prior_gen_tokens")?;

        let total_len = prompt_tokens
            .len()
            .checked_add(prior_gen_tokens.len())
            .ok_or_else(|| SirenError::invalid_use("soprano: total token length overflow"))?;
        if total_len > ctx {
            return Err(SirenError::invalid_use(format!(
                "soprano: total token length ({total_len}) exceeds context length ({ctx})"
            )));
        }
        let max_seq_len = kv_capacity.clamp(total_len, ctx);

        let t0 = Instant::now();
        let mut cache = assets.backbone.new_kv_cache_with_capacity(max_seq_len);
        let mut scratch = assets.backbone.new_scratch(total_len);
        let mut q8_act = QuantizedMatrix::new();
        let emb_len = total_len
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("soprano: embedding buffer size overflow"))?;
        let mut emb_buf = vec![0.0f32; emb_len];
        let mut h_next = vec![0.0f32; d];
        let mut logits_buf = vec![0.0f32; vocab];

        for (i, &tok) in prompt_tokens
            .iter()
            .chain(prior_gen_tokens.iter())
            .enumerate()
        {
            assets
                .token_embd
                .lookup_row(tok as usize, &mut emb_buf[i * d..(i + 1) * d])?;
        }

        assets.backbone.forward_last(
            pool,
            &emb_buf,
            total_len,
            &mut cache,
            &mut scratch,
            &mut h_next,
        )?;
        assets.output_proj().linear_with_bias_scratch(
            pool,
            &h_next,
            None,
            1,
            &mut logits_buf,
            &mut q8_act,
        )?;
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let finished = prior_gen_tokens
            .last()
            .is_some_and(|&t| t == assets.special_tokens.stop_id)
            || cache.pos() >= max_seq_len;

        let mut rng = SplitMix64::new(sampling.seed);
        if sampling.temperature > 0.0 {
            for _ in 0..prior_gen_tokens.len() {
                let _ = rng.next_f32();
            }
        }

        Ok(Self {
            cache,
            max_seq_len,
            scratch,
            q8_act,
            logits_buf,
            penalty_buf: vec![0.0f32; vocab],
            seen_stamp: vec![0u32; vocab],
            stamp_gen: 0,
            sort_buf: Vec::with_capacity(vocab),
            emb_buf,
            h_next,
            prompt_tokens: prompt_tokens.to_vec(),
            gen_tokens: prior_gen_tokens.to_vec(),
            sampling,
            rng,
            finished,
            prefill_ms,
            decode_ms: 0.0,
            n_steps: prior_gen_tokens.len(),
        })
    }

    /// Returns the logits produced by the most recent forward pass.
    #[inline]
    pub fn current_logits(&self) -> &[f32] {
        &self.logits_buf
    }

    /// Alias for [`Self::current_logits`] immediately after prefill.
    #[inline]
    pub fn prefill_logits(&self) -> &[f32] {
        &self.logits_buf
    }

    /// Returns the current post-`output_norm` hidden state (`[d_model]`).
    #[inline]
    pub fn current_hidden(&self) -> &[f32] {
        &self.h_next
    }

    #[inline]
    pub fn kv_pos(&self) -> usize {
        self.cache.pos()
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    #[inline]
    pub fn gen_tokens(&self) -> &[i32] {
        &self.gen_tokens
    }

    #[inline]
    pub fn prompt_tokens(&self) -> &[i32] {
        &self.prompt_tokens
    }

    #[inline]
    pub fn prefill_ms(&self) -> f64 {
        self.prefill_ms
    }

    #[inline]
    pub fn decode_ms(&self) -> f64 {
        self.decode_ms
    }

    #[inline]
    pub fn n_steps(&self) -> usize {
        self.n_steps
    }

    fn next_stamp(&mut self) -> u32 {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.seen_stamp.fill(0);
            self.stamp_gen = 1;
        }
        self.stamp_gen
    }

    fn sample_next_token(&mut self, vocab_size: usize) -> SirenResult<i32> {
        let cfg = self.sampling;
        let use_penalty = cfg.repetition_penalty.is_finite()
            && cfg.repetition_penalty > 0.0
            && (cfg.repetition_penalty - 1.0).abs() > f32::EPSILON;

        if use_penalty {
            self.penalty_buf[..vocab_size].copy_from_slice(&self.logits_buf[..vocab_size]);
            let penalty = cfg.repetition_penalty;
            let stamp = self.next_stamp();
            let prompt_len = if cfg.penalty_include_prompt {
                self.prompt_tokens.len()
            } else {
                0
            };
            let gen_len = self.gen_tokens.len();
            let total = prompt_len + gen_len;
            let skip = if cfg.penalty_last_n == 0 || cfg.penalty_last_n >= total {
                0
            } else {
                total - cfg.penalty_last_n
            };

            if cfg.penalty_include_prompt && skip < prompt_len {
                for &tok in &self.prompt_tokens[skip..] {
                    let idx = tok as usize;
                    if idx < vocab_size && self.seen_stamp[idx] != stamp {
                        self.seen_stamp[idx] = stamp;
                        let v = &mut self.penalty_buf[idx];
                        if *v > 0.0 {
                            *v /= penalty;
                        } else {
                            *v *= penalty;
                        }
                    }
                }
            }
            let gen_skip = skip.saturating_sub(prompt_len);
            if gen_skip < gen_len {
                for &tok in &self.gen_tokens[gen_skip..] {
                    let idx = tok as usize;
                    if idx < vocab_size && self.seen_stamp[idx] != stamp {
                        self.seen_stamp[idx] = stamp;
                        let v = &mut self.penalty_buf[idx];
                        if *v > 0.0 {
                            *v /= penalty;
                        } else {
                            *v *= penalty;
                        }
                    }
                }
            }
        }

        if cfg.temperature <= 0.0 {
            let logits = if use_penalty {
                &self.penalty_buf[..vocab_size]
            } else {
                &self.logits_buf[..vocab_size]
            };
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in logits.iter().enumerate() {
                // Strict '>' preserves the lowest token ID on ties.
                if val > best_val {
                    best_val = val;
                    best_id = i;
                }
            }
            return Ok(best_id as i32);
        }

        let inv_temp = 1.0 / cfg.temperature;
        if use_penalty {
            for v in &mut self.penalty_buf[..vocab_size] {
                *v *= inv_temp;
            }
        } else {
            self.penalty_buf[..vocab_size]
                .iter_mut()
                .zip(self.logits_buf[..vocab_size].iter())
                .for_each(|(dst, &src)| *dst = src * inv_temp);
        }
        softmax_inplace(&mut self.penalty_buf[..vocab_size]);

        let top_p = cfg.top_p.clamp(f32::EPSILON, 1.0);
        if top_p >= 1.0 {
            let r = self.rng.next_f32();
            let mut cdf = 0.0f32;
            for (i, &p) in self.penalty_buf[..vocab_size].iter().enumerate() {
                cdf += p;
                if r < cdf {
                    return Ok(i as i32);
                }
            }
            return Ok((vocab_size - 1) as i32);
        }

        self.sort_buf.clear();
        for (i, &p) in self.penalty_buf[..vocab_size].iter().enumerate() {
            self.sort_buf.push((p, i));
        }
        self.sort_buf
            .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut keep = 0usize;
        let mut mass = 0.0f32;
        for &(p, _) in &self.sort_buf {
            keep += 1;
            mass += p;
            if mass >= top_p {
                break;
            }
        }
        let target = self.rng.next_f32() * mass;
        let mut cdf = 0.0f32;
        for &(p, id) in &self.sort_buf[..keep] {
            cdf += p;
            if target < cdf {
                return Ok(id as i32);
            }
        }
        Ok(self.sort_buf[keep.saturating_sub(1)].1 as i32)
    }

    /// Samples the next token, emits the predicting hidden state into `h_out[..d_model]`,
    /// and advances the KV cache by one token. Returns `Ok(None)` on EOS or context exhaustion.
    pub fn step_into(
        &mut self,
        assets: &SopranoAssets,
        pool: &CpuPool,
        h_out: &mut [f32],
    ) -> SirenResult<Option<i32>> {
        if self.finished {
            return Ok(None);
        }
        let cfg = &assets.backbone_config;
        let d = cfg.d_model;
        if h_out.len() < d {
            return Err(SirenError::invalid_use(format!(
                "soprano: h_out buffer too short ({} < {d})",
                h_out.len()
            )));
        }

        let t0 = Instant::now();
        let tok = self.sample_next_token(cfg.vocab_size)?;
        self.gen_tokens.push(tok);
        self.n_steps += 1;

        if tok == assets.special_tokens.stop_id || self.cache.pos() >= self.max_seq_len {
            self.finished = true;
            self.decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(None);
        }

        // Emit the post-output_norm hidden state that predicted `tok`.
        h_out[..d].copy_from_slice(&self.h_next[..d]);

        assets
            .token_embd
            .lookup_row(tok as usize, &mut self.emb_buf[..d])?;
        assets.backbone.forward_last(
            pool,
            &self.emb_buf[..d],
            1,
            &mut self.cache,
            &mut self.scratch,
            &mut self.h_next,
        )?;
        assets.output_proj().linear_with_bias_scratch(
            pool,
            &self.h_next,
            None,
            1,
            &mut self.logits_buf,
            &mut self.q8_act,
        )?;

        self.decode_ms += t0.elapsed().as_secs_f64() * 1000.0;
        Ok(Some(tok))
    }

    /// Samples the next token and returns `(token_id, hidden_state)` for non-EOS tokens.
    pub fn step(
        &mut self,
        assets: &SopranoAssets,
        pool: &CpuPool,
    ) -> SirenResult<Option<(i32, Vec<f32>)>> {
        if self.finished {
            return Ok(None);
        }
        let d = assets.backbone_config.d_model;
        let mut h = vec![0.0f32; d];
        match self.step_into(assets, pool, &mut h)? {
            Some(tok) => Ok(Some((tok, h))),
            None => Ok(None),
        }
    }

    /// Runs a full autoregressive generation from `prompt_tokens` up to `max_steps` tokens.
    pub fn generate_all(
        assets: &SopranoAssets,
        pool: &CpuPool,
        prompt_tokens: &[i32],
        sampling: SopranoSamplingConfig,
        max_steps: usize,
    ) -> SirenResult<LmGenerationOutput> {
        let mut session = Self::prefill(assets, pool, prompt_tokens, sampling)?;
        let d = assets.backbone_config.d_model;
        let mut h_states = Vec::with_capacity(max_steps.saturating_mul(d));
        let mut h_step = vec![0.0f32; d];
        let mut n_frames = 0usize;
        let mut stopped_by_eos = false;

        for _ in 0..max_steps {
            match session.step_into(assets, pool, &mut h_step)? {
                Some(_) => {
                    h_states.extend_from_slice(&h_step);
                    n_frames += 1;
                }
                None => {
                    stopped_by_eos = session
                        .gen_tokens
                        .last()
                        .is_some_and(|&t| t == assets.special_tokens.stop_id);
                    break;
                }
            }
        }

        Ok(LmGenerationOutput {
            prompt_tokens: session.prompt_tokens,
            gen_tokens: session.gen_tokens,
            h_states,
            n_frames,
            stopped_by_eos,
            prefill_ms: session.prefill_ms,
            decode_ms: session.decode_ms,
        })
    }
}
