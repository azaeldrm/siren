// SPDX-License-Identifier: MIT

//! Pure-Rust Unigram SentencePiece tokenizer (`tokenizer.json` and format-agnostic loader).
//!
//! Clean-room implementation supporting Hugging Face Unigram `tokenizer.json`,
//! optional XCDA `precompiled_charsmap` rewriting, whitespace escaping,
//! user-defined tokens, `<0x00>`..`<0xFF>` byte fallback, consecutive unknown
//! collapsing, and exact `f64` Viterbi dynamic programming with strict `>` tie-breaking.
//!
//! Privacy: never logs input text or tokens.

use std::collections::HashMap;

use crate::error::{SirenError, SirenResult};
use crate::json::{self, JsonValue};

/// Escaped space marker U+2581 (Lower One Eighth Block).
const ESCAPED_SPACE: &str = "\u{2581}";
const ESCAPED_SPACE_BYTES: &[u8] = ESCAPED_SPACE.as_bytes();
const UNKNOWN_TOKEN_SCORE_PENALTY: f32 = 10.0;

/// Token role used by [`UnigramTokenizer::from_vocab_parts`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnigramTokenKind {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
    Undefined,
}

/// Normalization options for [`UnigramTokenizer::from_vocab_parts`].
#[derive(Debug, Clone, Copy)]
pub struct UnigramOptions<'a> {
    pub add_space_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub escape_whitespaces: bool,
    pub treat_whitespace_as_suffix: bool,
    pub precompiled_charsmap: Option<&'a [u8]>,
}

impl Default for UnigramOptions<'_> {
    fn default() -> Self {
        Self {
            add_space_prefix: false,
            remove_extra_whitespaces: false,
            escape_whitespaces: true,
            treat_whitespace_as_suffix: false,
            precompiled_charsmap: None,
        }
    }
}

struct TrieNode {
    /// Sorted `(byte, child_index)` transitions for compact memory and binary search.
    children: Vec<(u8, u32)>,
    value: Option<i32>,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: Vec::new(),
            value: None,
        }
    }
}

/// Non-recursive byte prefix trie safe for arbitrarily long untrusted tokens.
struct ByteTrie {
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::new()],
        }
    }

    fn insert(&mut self, key: &[u8], value: i32) -> SirenResult<()> {
        let mut node_idx = 0usize;
        for &b in key {
            let next = match self.nodes[node_idx]
                .children
                .binary_search_by_key(&b, |&(ch, _)| ch)
            {
                Ok(pos) => self.nodes[node_idx].children[pos].1 as usize,
                Err(pos) => {
                    let new_idx = u32::try_from(self.nodes.len()).map_err(|_| {
                        SirenError::model_invalid("unigram tokenizer: trie node count overflow")
                    })?;
                    self.nodes.push(TrieNode::new());
                    self.nodes[node_idx].children.insert(pos, (b, new_idx));
                    new_idx as usize
                }
            };
            node_idx = next;
        }
        self.nodes[node_idx].value = Some(value);
        Ok(())
    }

    #[inline]
    fn step(&self, node_idx: usize, byte: u8) -> Option<usize> {
        let children = &self.nodes[node_idx].children;
        let pos = if children.len() <= 8 {
            children.iter().position(|&(ch, _)| ch == byte)?
        } else {
            children.binary_search_by_key(&byte, |&(ch, _)| ch).ok()?
        };
        Some(children[pos].1 as usize)
    }

    #[inline]
    fn value(&self, node_idx: usize) -> Option<i32> {
        self.nodes[node_idx].value
    }

    fn longest_match_len(&self, input: &[u8]) -> usize {
        let mut node_idx = 0usize;
        let mut best = 0usize;
        for (i, &b) in input.iter().enumerate() {
            let Some(next) = self.step(node_idx, b) else {
                break;
            };
            node_idx = next;
            if self.nodes[node_idx].value.is_some() {
                best = i + 1;
            }
        }
        best
    }
}

/// XOR-compressed compact double-array (XCDA) trie for precompiled normalization maps.
struct PrecompiledCharsmap {
    xcda: Vec<u32>,
    replacements: Vec<u8>,
}

impl PrecompiledCharsmap {
    fn parse(bytes: &[u8]) -> SirenResult<Self> {
        if bytes.len() < 4 {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: precompiled_charsmap too small for header",
            ));
        }
        let xcda_blob_size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        if !xcda_blob_size.is_multiple_of(4) {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: precompiled_charsmap xcda size not multiple of 4",
            ));
        }
        let repl_start = 4usize.checked_add(xcda_blob_size).ok_or_else(|| {
            SirenError::model_invalid("unigram tokenizer: precompiled_charsmap size overflow")
        })?;
        if repl_start >= bytes.len() {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: precompiled_charsmap xcda exceeds blob length",
            ));
        }
        let n_entries = xcda_blob_size / 4;
        let mut xcda = Vec::with_capacity(n_entries);
        for &chunk in bytes[4..repl_start].as_chunks::<4>().0 {
            xcda.push(u32::from_le_bytes(chunk));
        }
        let replacements = bytes[repl_start..].to_vec();
        let map = Self { xcda, replacements };
        map.validate()?;
        Ok(map)
    }

    fn validate(&self) -> SirenResult<()> {
        if self.xcda.is_empty() {
            return Ok(());
        }
        let root_base = self.get_base(0).ok_or_else(|| {
            SirenError::model_invalid("unigram tokenizer: precompiled_charsmap missing root node")
        })?;
        let mut visited = vec![false; self.xcda.len()];
        let root_idx = root_base as usize;
        if root_idx < visited.len() {
            visited[root_idx] = true;
        }
        let mut stack = vec![root_idx];
        while let Some(base) = stack.pop() {
            for c in 1u8..=255u8 {
                let child = base ^ usize::from(c);
                if child >= self.xcda.len() {
                    continue;
                }
                if self.get_lcheck(child) != Some(u32::from(c)) {
                    continue;
                }
                let is_leaf = self.get_leaf(child).unwrap_or(false);
                let Some(child_base) = self.get_base(child) else {
                    continue;
                };
                let next = child ^ (child_base as usize);
                if is_leaf {
                    let val_offset = self.get_value(next).ok_or_else(|| {
                        SirenError::model_invalid(
                            "unigram tokenizer: precompiled_charsmap leaf value out of bounds",
                        )
                    })? as usize;
                    if self.replacement_at(val_offset).is_none() {
                        return Err(SirenError::model_invalid(
                            "unigram tokenizer: precompiled_charsmap replacement out of bounds or unterminated",
                        ));
                    }
                } else if next < self.xcda.len() && !visited[next] {
                    visited[next] = true;
                    stack.push(next);
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn get_base(&self, index: usize) -> Option<u32> {
        let packed = *self.xcda.get(index)?;
        Some((packed >> 10).wrapping_shl((packed & (1u32 << 9)) >> 6))
    }

    #[inline]
    fn get_lcheck(&self, index: usize) -> Option<u32> {
        let packed = *self.xcda.get(index)?;
        Some(packed & ((1u32 << 31) | 0xff))
    }

    #[inline]
    fn get_leaf(&self, index: usize) -> Option<bool> {
        let packed = *self.xcda.get(index)?;
        Some(((packed >> 8) & 1) != 0)
    }

    #[inline]
    fn get_value(&self, index: usize) -> Option<u32> {
        let packed = *self.xcda.get(index)?;
        Some(packed & ((1u32 << 31) - 1))
    }

    #[inline]
    fn replacement_at(&self, offset: usize) -> Option<&[u8]> {
        let tail = self.replacements.get(offset..)?;
        let len = tail.iter().position(|&b| b == 0)?;
        Some(&tail[..len])
    }

    fn longest_prefix(&self, input: &[u8]) -> Option<(&[u8], usize)> {
        if self.xcda.is_empty() {
            return None;
        }
        let mut node_index = self.get_base(0)? as usize;
        let mut best: Option<(&[u8], usize)> = None;
        for (i, &c) in input.iter().enumerate() {
            if c == 0 {
                break;
            }
            node_index ^= usize::from(c);
            if self.get_lcheck(node_index) != Some(u32::from(c)) {
                break;
            }
            let is_leaf = self.get_leaf(node_index).unwrap_or(false);
            let Some(base) = self.get_base(node_index) else {
                break;
            };
            node_index ^= base as usize;
            if is_leaf {
                let Some(val_offset) = self.get_value(node_index) else {
                    break;
                };
                if let Some(repl) = self.replacement_at(val_offset as usize) {
                    best = Some((repl, i + 1));
                }
            }
        }
        best
    }
}

/// Pure-Rust Unigram SentencePiece tokenizer.
pub struct UnigramTokenizer {
    tokens: Vec<String>,
    token_kinds: Vec<UnigramTokenKind>,
    scores: Vec<f32>,
    token_to_id: HashMap<String, i32>,
    token_matcher: ByteTrie,
    user_defined_matcher: ByteTrie,
    byte_tokens: Option<[i32; 256]>,
    unk_id: i32,
    unknown_token_score: f32,
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
    precompiled_charsmap: Option<PrecompiledCharsmap>,
}

struct TokenizerConfig {
    add_space_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    treat_whitespace_as_suffix: bool,
    precompiled_charsmap: Option<PrecompiledCharsmap>,
}

impl UnigramTokenizer {
    /// Builds a Unigram tokenizer from raw vocabulary pieces, scores, optional token
    /// roles, optional unknown token ID, and normalization options.
    pub fn from_vocab_parts(
        tokens: Vec<String>,
        scores: Vec<f32>,
        token_kinds: Option<Vec<UnigramTokenKind>>,
        unknown_token_id: Option<u32>,
        options: UnigramOptions<'_>,
    ) -> SirenResult<Self> {
        if tokens.is_empty() {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: tokens list is empty",
            ));
        }
        if i32::try_from(tokens.len()).is_err() {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: vocab size exceeds i32::MAX",
            ));
        }
        if scores.len() != tokens.len() {
            return Err(SirenError::model_invalid(format!(
                "unigram tokenizer: scores length {} != tokens length {}",
                scores.len(),
                tokens.len()
            )));
        }
        for (idx, &s) in scores.iter().enumerate() {
            if !s.is_finite() {
                return Err(SirenError::model_invalid(format!(
                    "unigram tokenizer: non-finite score at token index {idx}"
                )));
            }
        }

        let kinds = match token_kinds {
            Some(v) => {
                if v.len() != tokens.len() {
                    return Err(SirenError::model_invalid(format!(
                        "unigram tokenizer: token_kinds length {} != tokens length {}",
                        v.len(),
                        tokens.len()
                    )));
                }
                v
            }
            None => vec![UnigramTokenKind::Normal; tokens.len()],
        };

        let explicit_unk = match unknown_token_id {
            Some(id) => {
                if (id as usize) >= tokens.len() {
                    return Err(SirenError::model_invalid(format!(
                        "unigram tokenizer: unknown_token_id {id} out of range for vocab size {}",
                        tokens.len()
                    )));
                }
                Some(id as i32)
            }
            None => None,
        };

        let precompiled_charsmap = match options.precompiled_charsmap {
            None | Some(&[]) => None,
            Some(bytes) => Some(PrecompiledCharsmap::parse(bytes)?),
        };

        let unk_id = resolve_unk_id(explicit_unk, &tokens, &kinds);
        let cfg = TokenizerConfig {
            add_space_prefix: options.add_space_prefix,
            remove_extra_whitespaces: options.remove_extra_whitespaces,
            escape_whitespaces: options.escape_whitespaces,
            treat_whitespace_as_suffix: options.treat_whitespace_as_suffix,
            precompiled_charsmap,
        };
        Self::build(tokens, kinds, scores, unk_id, cfg)
    }

    /// Loads a Unigram tokenizer from Hugging Face `tokenizer.json` bytes.
    pub fn from_hf_json(bytes: &[u8]) -> SirenResult<Self> {
        let root = json::parse_json_bytes(bytes)?;
        let _root_obj = root.as_object().ok_or_else(|| {
            SirenError::model_invalid("unigram tokenizer: root JSON must be an object")
        })?;

        let model = root.get("model").ok_or_else(|| {
            SirenError::model_invalid("unigram tokenizer: missing 'model' object")
        })?;
        let model_type = model
            .get("type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                SirenError::model_invalid("unigram tokenizer: missing string 'model.type'")
            })?;
        if model_type != "Unigram" {
            return Err(SirenError::model_invalid(format!(
                "unigram tokenizer: unsupported model.type '{model_type}'"
            )));
        }

        let vocab = model
            .get("vocab")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                SirenError::model_invalid("unigram tokenizer: missing array 'model.vocab'")
            })?;
        if vocab.is_empty() {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: model.vocab is empty",
            ));
        }
        if i32::try_from(vocab.len()).is_err() {
            return Err(SirenError::model_invalid(
                "unigram tokenizer: vocab size exceeds i32::MAX",
            ));
        }

        let byte_fallback = match model.get("byte_fallback") {
            None | Some(JsonValue::Null) => false,
            Some(v) => v.as_bool().ok_or_else(|| {
                SirenError::model_invalid("unigram tokenizer: model.byte_fallback must be a bool")
            })?,
        };

        let mut tokens = Vec::with_capacity(vocab.len());
        let mut scores = Vec::with_capacity(vocab.len());
        let mut token_kinds = Vec::with_capacity(vocab.len());

        for (idx, entry) in vocab.iter().enumerate() {
            let pair = entry.as_array().ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "unigram tokenizer: model.vocab[{idx}] must be a [piece, score] array"
                ))
            })?;
            if pair.len() != 2 {
                return Err(SirenError::model_invalid(format!(
                    "unigram tokenizer: model.vocab[{idx}] must have length 2"
                )));
            }
            let piece = pair[0].as_str().ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "unigram tokenizer: model.vocab[{idx}][0] must be a string"
                ))
            })?;
            let score_f64 = pair[1].as_f64().ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "unigram tokenizer: model.vocab[{idx}][1] must be a number"
                ))
            })?;
            let score = score_f64 as f32;
            if !score_f64.is_finite() || !score.is_finite() {
                return Err(SirenError::model_invalid(format!(
                    "unigram tokenizer: non-finite score at model.vocab[{idx}]"
                )));
            }
            let kind = if byte_fallback && parse_byte_token(piece).is_some() {
                UnigramTokenKind::Byte
            } else {
                UnigramTokenKind::Normal
            };
            tokens.push(piece.to_owned());
            scores.push(score);
            token_kinds.push(kind);
        }

        let explicit_unk = match model.get("unk_id") {
            None | Some(JsonValue::Null) => None,
            Some(v) => {
                let id_u64 = v.as_u64().ok_or_else(|| {
                    SirenError::model_invalid(
                        "unigram tokenizer: model.unk_id must be a non-negative int",
                    )
                })?;
                if id_u64 >= tokens.len() as u64 {
                    return Err(SirenError::model_invalid(format!(
                        "unigram tokenizer: model.unk_id {id_u64} out of range for vocab size {}",
                        tokens.len()
                    )));
                }
                Some(id_u64 as i32)
            }
        };

        let unk_id = resolve_unk_id(explicit_unk, &tokens, &token_kinds);
        token_kinds[unk_id as usize] = UnigramTokenKind::Unknown;

        if let Some(added) = root.get("added_tokens")
            && !added.is_null()
        {
            let added_arr = added.as_array().ok_or_else(|| {
                SirenError::model_invalid("unigram tokenizer: added_tokens must be an array")
            })?;
            for (idx, item) in added_arr.iter().enumerate() {
                let id_u64 = item.get("id").and_then(JsonValue::as_u64).ok_or_else(|| {
                    SirenError::model_invalid(format!(
                        "unigram tokenizer: added_tokens[{idx}].id must be a non-negative int"
                    ))
                })?;
                if id_u64 >= tokens.len() as u64 {
                    return Err(SirenError::model_invalid(format!(
                        "unigram tokenizer: added_tokens[{idx}].id {id_u64} out of range"
                    )));
                }
                let is_special = match item.get("special") {
                    None | Some(JsonValue::Null) => false,
                    Some(v) => v.as_bool().ok_or_else(|| {
                        SirenError::model_invalid(format!(
                            "unigram tokenizer: added_tokens[{idx}].special must be a bool"
                        ))
                    })?,
                };
                if is_special && (id_u64 as i32) != unk_id {
                    token_kinds[id_u64 as usize] = UnigramTokenKind::Control;
                }
            }
        }

        let mut add_space_prefix = false;
        let mut escape_whitespaces = true;

        if let Some(normalizer) = root.get("normalizer") {
            inspect_normalizer(normalizer, &mut add_space_prefix);
        }
        if let Some(pre_tokenizer) = root.get("pre_tokenizer") {
            inspect_pre_tokenizer(
                pre_tokenizer,
                &mut add_space_prefix,
                &mut escape_whitespaces,
            );
        }

        let cfg = TokenizerConfig {
            add_space_prefix,
            remove_extra_whitespaces: false,
            escape_whitespaces,
            treat_whitespace_as_suffix: false,
            precompiled_charsmap: None,
        };
        Self::build(tokens, token_kinds, scores, unk_id, cfg)
    }

    fn build(
        tokens: Vec<String>,
        token_kinds: Vec<UnigramTokenKind>,
        scores: Vec<f32>,
        unk_id: i32,
        cfg: TokenizerConfig,
    ) -> SirenResult<Self> {
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        let mut token_matcher = ByteTrie::new();
        let mut user_defined_matcher = ByteTrie::new();
        let mut min_score: Option<f32> = None;
        let mut n_byte_tokens = 0usize;

        for (idx, ((piece, &kind), &score)) in tokens
            .iter()
            .zip(token_kinds.iter())
            .zip(scores.iter())
            .enumerate()
        {
            let id = idx as i32;
            token_to_id.insert(piece.clone(), id);

            if kind == UnigramTokenKind::Normal {
                min_score = Some(min_score.map_or(score, |m| m.min(score)));
            }
            if matches!(
                kind,
                UnigramTokenKind::Normal | UnigramTokenKind::UserDefined | UnigramTokenKind::Unused
            ) {
                token_matcher.insert(piece.as_bytes(), id)?;
            }
            if kind == UnigramTokenKind::UserDefined {
                user_defined_matcher.insert(piece.as_bytes(), id)?;
            }
            if kind == UnigramTokenKind::Byte {
                n_byte_tokens += 1;
            }
        }

        let byte_tokens = if n_byte_tokens == 256 {
            let mut table = [0i32; 256];
            for (b, slot) in table.iter_mut().enumerate() {
                let hex_name = format!("<0x{b:02X}>");
                if let Some(&id) = token_to_id.get(&hex_name) {
                    *slot = id;
                } else {
                    let single = char::from(b as u8);
                    let mut buf = [0u8; 4];
                    let single_str = single.encode_utf8(&mut buf);
                    let Some(&id) = token_to_id.get(single_str) else {
                        return Err(SirenError::model_invalid(format!(
                            "unigram tokenizer: missing byte fallback token {hex_name}"
                        )));
                    };
                    *slot = id;
                }
            }
            Some(table)
        } else {
            None
        };

        let unknown_token_score = min_score.unwrap_or(0.0) - UNKNOWN_TOKEN_SCORE_PENALTY;

        Ok(Self {
            tokens,
            token_kinds,
            scores,
            token_to_id,
            token_matcher,
            user_defined_matcher,
            byte_tokens,
            unk_id,
            unknown_token_score,
            add_space_prefix: cfg.add_space_prefix,
            remove_extra_whitespaces: cfg.remove_extra_whitespaces,
            escape_whitespaces: cfg.escape_whitespaces,
            treat_whitespace_as_suffix: cfg.treat_whitespace_as_suffix,
            precompiled_charsmap: cfg.precompiled_charsmap,
        })
    }

    /// Encodes `text` into token IDs using Unigram normalization and Viterbi DP.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        self.encode_with_unknowns(text).0
    }

    /// Encodes `text` into `(tokens, unknown_char_count)`.
    ///
    /// When byte fallback (`<0x00>`..`<0xFF>`) is unavailable, `unknown_char_count`
    /// counts each code point that fell back to `unk_id` (before consecutive `unk_id`
    /// collapsing). When byte fallback handles an out-of-vocabulary span losslessly,
    /// `unk_id` is not emitted and `unknown_char_count` is not incremented.
    pub fn encode_with_unknowns(&self, text: &str) -> (Vec<i32>, usize) {
        if text.is_empty() {
            return (Vec::new(), 0);
        }

        let normalized = self.normalize(text.as_bytes());
        let input_len = normalized.len();
        if input_len == 0 {
            return (Vec::new(), 0);
        }

        // Best `(token_id, start_offset, score_sum)` ending at each byte offset.
        let mut best = vec![(self.unk_id, 0usize, -f64::MAX); input_len + 1];
        best[0] = (self.unk_id, 0, 0.0);

        let mut input_offset = 0usize;
        while input_offset < input_len {
            let n_utf8 = utf8_code_units(normalized[input_offset]).min(input_len - input_offset);
            let mut single_codepoint_token_found = false;
            let current_score = best[input_offset].2;

            let mut prefix_offset = input_offset;
            let mut node_idx = 0usize;
            while prefix_offset < input_len {
                let Some(next) = self.token_matcher.step(node_idx, normalized[prefix_offset])
                else {
                    break;
                };
                node_idx = next;
                prefix_offset += 1;

                if let Some(token_id) = self.token_matcher.value(node_idx) {
                    if prefix_offset - input_offset == n_utf8 {
                        single_codepoint_token_found = true;
                    }
                    let idx = token_id as usize;
                    let token_score = if self.token_kinds[idx] == UnigramTokenKind::UserDefined {
                        0.0
                    } else {
                        f64::from(self.scores[idx])
                    };
                    let challenger_score = current_score + token_score;
                    if challenger_score > best[prefix_offset].2 {
                        best[prefix_offset] = (token_id, input_offset, challenger_score);
                    }
                }
            }

            if !single_codepoint_token_found {
                let end = input_offset + n_utf8;
                let challenger_score = current_score + f64::from(self.unknown_token_score);
                if challenger_score > best[end].2 {
                    best[end] = (self.unk_id, input_offset, challenger_score);
                }
            }

            input_offset += n_utf8;
        }

        // Backtrack from the end: emit byte fallback tokens for unknown spans when
        // available, otherwise collapse consecutive unknown tokens into one `unk_id`.
        let mut output = Vec::new();
        let mut unknown_chars = 0usize;
        let mut span_end = input_len;
        let mut is_prev_unknown = false;
        loop {
            let (token_id, start, _) = best[span_end];
            let is_unknown = token_id == self.unk_id;
            if is_unknown {
                if let Some(byte_map) = &self.byte_tokens {
                    for &b in normalized[start..span_end].iter().rev() {
                        output.push(byte_map[usize::from(b)]);
                    }
                } else {
                    unknown_chars += 1;
                    if !is_prev_unknown {
                        output.push(token_id);
                    }
                }
            } else {
                output.push(token_id);
            }
            if start == 0 {
                break;
            }
            is_prev_unknown = is_unknown;
            span_end = start;
        }

        output.reverse();
        (output, unknown_chars)
    }

    /// Returns the raw vocabulary piece string for `id`.
    pub fn decode_piece(&self, id: i32) -> Option<&str> {
        let idx = usize::try_from(id).ok()?;
        self.tokens.get(idx).map(String::as_str)
    }

    /// Returns the vocabulary piece string for `id` with `▁` (U+2581) replaced by `' '`.
    pub fn token_to_piece(&self, id: i32) -> Option<String> {
        self.decode_piece(id)
            .map(|piece| piece.replace(ESCAPED_SPACE, " "))
    }

    /// Looks up the token ID for a raw vocabulary piece string.
    pub fn token_to_id(&self, piece: &str) -> Option<i32> {
        self.token_to_id.get(piece).copied()
    }

    /// Returns the total number of tokens in the vocabulary.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the unknown token ID.
    pub fn unk_id(&self) -> i32 {
        self.unk_id
    }

    fn normalize(&self, input: &[u8]) -> Vec<u8> {
        let mut normalized = Vec::with_capacity(input.len().saturating_mul(3));
        let space = if self.escape_whitespaces {
            ESCAPED_SPACE_BYTES
        } else {
            b" "
        };

        let shall_prepend_space = !self.treat_whitespace_as_suffix && self.add_space_prefix;
        let shall_append_space = self.treat_whitespace_as_suffix && self.add_space_prefix;
        let shall_merge_spaces = self.remove_extra_whitespaces;

        let mut is_space_prepended = false;
        let mut processing_non_ws = false;

        let mut input_offset = 0usize;
        while input_offset < input.len() {
            let (norm_slice, consumed) = self.normalize_prefix(&input[input_offset..]);
            for &c in norm_slice {
                if c != b' ' {
                    if !processing_non_ws {
                        processing_non_ws = true;
                        if (shall_prepend_space && !is_space_prepended) || shall_merge_spaces {
                            normalized.extend_from_slice(space);
                            is_space_prepended = true;
                        }
                    }
                    normalized.push(c);
                } else {
                    if processing_non_ws {
                        processing_non_ws = false;
                    }
                    if !shall_merge_spaces {
                        normalized.extend_from_slice(space);
                    }
                }
            }
            input_offset += consumed;
        }

        if shall_append_space {
            normalized.extend_from_slice(space);
        }
        normalized
    }

    fn normalize_prefix<'a>(&'a self, input: &'a [u8]) -> (&'a [u8], usize) {
        let ud_len = self.user_defined_matcher.longest_match_len(input);
        if ud_len > 0 {
            return (&input[..ud_len], ud_len);
        }

        if let Some(charsmap) = &self.precompiled_charsmap
            && let Some((repl, consumed)) = charsmap.longest_prefix(input)
        {
            return (repl, consumed);
        }

        let len = utf8_code_units(input[0]).min(input.len());
        if std::str::from_utf8(&input[..len]).is_ok() {
            (&input[..len], len)
        } else {
            // U+FFFD replacement character for invalid UTF-8 byte sequence.
            (b"\xEF\xBF\xBD", 1)
        }
    }
}

fn resolve_unk_id(
    explicit: Option<i32>,
    tokens: &[String],
    token_kinds: &[UnigramTokenKind],
) -> i32 {
    if let Some(id) = explicit {
        return id;
    }
    if let Some(idx) = token_kinds
        .iter()
        .position(|&t| t == UnigramTokenKind::Unknown)
    {
        return idx as i32;
    }
    if let Some(idx) = tokens.iter().position(|t| t == "<unk>") {
        return idx as i32;
    }
    0
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    let bytes = piece.as_bytes();
    if bytes.len() != 6 || &bytes[..3] != b"<0x" || bytes[5] != b'>' {
        return None;
    }
    let hi = upper_hex_digit(bytes[3])?;
    let lo = upper_hex_digit(bytes[4])?;
    Some((hi << 4) | lo)
}

#[inline]
fn upper_hex_digit(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[inline]
fn utf8_code_units(lead: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[usize::from(lead >> 4)]
}

fn inspect_normalizer(node: &JsonValue, add_space_prefix: &mut bool) {
    match node.get("type").and_then(JsonValue::as_str) {
        Some("Prepend") => {
            if let Some(p) = node.get("prepend").and_then(JsonValue::as_str)
                && (p == ESCAPED_SPACE || p == " ")
            {
                *add_space_prefix = true;
            }
        }
        Some("Sequence") => {
            if let Some(items) = node.get("normalizers").and_then(JsonValue::as_array) {
                for item in items {
                    inspect_normalizer(item, add_space_prefix);
                }
            }
        }
        _ => {}
    }
}

fn inspect_pre_tokenizer(
    node: &JsonValue,
    add_space_prefix: &mut bool,
    escape_whitespaces: &mut bool,
) {
    match node.get("type").and_then(JsonValue::as_str) {
        Some("Metaspace") => {
            if let Some(repl) = node.get("replacement").and_then(JsonValue::as_str) {
                if repl == ESCAPED_SPACE {
                    *escape_whitespaces = true;
                } else if repl == " " {
                    *escape_whitespaces = false;
                }
            }
            match node.get("prepend_scheme").and_then(JsonValue::as_str) {
                Some("always" | "first") => *add_space_prefix = true,
                Some("never") => {}
                _ => {
                    if node.get("add_prefix_space").and_then(JsonValue::as_bool) == Some(true) {
                        *add_space_prefix = true;
                    }
                }
            }
        }
        Some("Sequence") => {
            if let Some(items) = node.get("pretokenizers").and_then(JsonValue::as_array) {
                for item in items {
                    inspect_pre_tokenizer(item, add_space_prefix, escape_whitespaces);
                }
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SirenStatus;

    fn owned(tokens: &[&str]) -> Vec<String> {
        tokens.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn viterbi_picks_highest_score_and_breaks_ties_consistently() {
        let tokens = owned(&["<unk>", "▁", "a", "b", "c", "ab", "bc"]);
        let scores = vec![0.0, -5.0, -1.0, -1.0, -1.0, -1.5, -1.5];
        let kinds = vec![
            UnigramTokenKind::Unknown,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
        ];
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens,
            scores,
            Some(kinds),
            None,
            UnigramOptions::default(),
        )
        .unwrap();

        // "abc": "a"+"bc" (-2.5) vs "ab"+"c" (-2.5) -> tie!
        // At offset 1 ("a"), "bc" reaches offset 3 FIRST (-2.5).
        // At offset 2 ("ab"), "c" reaches offset 3 with -2.5, which is NOT strictly > -2.5.
        assert_eq!(tok.encode("abc"), vec![2, 6]);
        assert_eq!(tok.decode_piece(1), Some("▁"));
        assert_eq!(tok.token_to_piece(1), Some(" ".to_owned()));
        assert_eq!(tok.token_to_id("ab"), Some(5));
        assert_eq!(tok.vocab_size(), 7);
        assert_eq!(tok.unk_id(), 0);
    }

    #[test]
    fn viterbi_user_defined_gets_zero_score_and_wins() {
        let tokens = owned(&["<unk>", "<", "s", ">", "<s>"]);
        let scores = vec![0.0, -0.1, -0.1, -0.1, -50.0];
        let kinds = vec![
            UnigramTokenKind::Unknown,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::UserDefined,
        ];
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens,
            scores,
            Some(kinds),
            None,
            UnigramOptions::default(),
        )
        .unwrap();

        // UserDefined score is forced to 0.0, beating -0.3.
        assert_eq!(tok.encode("<s>"), vec![4]);
    }

    #[test]
    fn control_tokens_are_never_matched() {
        let tokens = owned(&["<unk>", "<s>", "<", "s", ">"]);
        let scores = vec![0.0, 0.0, -1.0, -1.0, -1.0];
        let kinds = vec![
            UnigramTokenKind::Unknown,
            UnigramTokenKind::Control,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
        ];
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens,
            scores,
            Some(kinds),
            None,
            UnigramOptions::default(),
        )
        .unwrap();

        assert_eq!(tok.encode("<s>"), vec![2, 3, 4]);
    }

    #[test]
    fn unknown_collapsing_without_byte_fallback() {
        let tokens = owned(&["<unk>", "a"]);
        let scores = vec![0.0, -1.0];
        let kinds = vec![UnigramTokenKind::Unknown, UnigramTokenKind::Normal];
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens,
            scores,
            Some(kinds),
            None,
            UnigramOptions::default(),
        )
        .unwrap();

        // Three consecutive unknown chars collapse into a single unk_id,
        // while unknown_char_count reports all 3 code points.
        let (ids, unk_count) = tok.encode_with_unknowns("xyz");
        assert_eq!(ids, vec![0]);
        assert_eq!(unk_count, 3);

        let (ids, unk_count) = tok.encode_with_unknowns("axya");
        assert_eq!(ids, vec![1, 0, 1]);
        assert_eq!(unk_count, 2);
    }

    #[test]
    fn byte_fallback_encodes_unknown_utf8_bytes() {
        let mut tokens = vec!["<unk>".to_owned(), "a".to_owned()];
        let mut scores = vec![0.0, -1.0];
        let mut kinds = vec![UnigramTokenKind::Unknown, UnigramTokenKind::Normal];
        for b in 0u8..=255u8 {
            tokens.push(format!("<0x{b:02X}>"));
            scores.push(0.0);
            kinds.push(UnigramTokenKind::Byte);
        }
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens,
            scores,
            Some(kinds),
            None,
            UnigramOptions::default(),
        )
        .unwrap();

        // "😀" = F0 9F 98 80 -> byte token IDs are 2 + byte.
        let (ids, unk_count) = tok.encode_with_unknowns("a😀");
        assert_eq!(ids, vec![1, 2 + 0xF0, 2 + 0x9F, 2 + 0x98, 2 + 0x80]);
        assert_eq!(unk_count, 0);
    }

    #[test]
    fn whitespace_normalization_handles_leading_extra_and_control_chars() {
        let tokens = owned(&["<unk>", "▁", "a", "b", "\t", "\n"]);
        let scores = vec![0.0, -1.0, -1.0, -1.0, -1.0, -1.0];
        let kinds = vec![
            UnigramTokenKind::Unknown,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
            UnigramTokenKind::Normal,
        ];

        let opts = UnigramOptions {
            add_space_prefix: true,
            remove_extra_whitespaces: false,
            ..UnigramOptions::default()
        };
        let tok = UnigramTokenizer::from_vocab_parts(
            tokens.clone(),
            scores.clone(),
            Some(kinds.clone()),
            None,
            opts,
        )
        .unwrap();
        assert_eq!(tok.encode(""), Vec::<i32>::new());
        assert_eq!(tok.encode("   "), vec![1, 1, 1]);
        // Leading space -> ▁, then first non-ws 'a' triggers prepended ▁ -> ▁▁a▁▁b▁
        assert_eq!(tok.encode(" a  b "), vec![1, 1, 2, 1, 1, 3, 1]);
        assert_eq!(tok.encode("\ta\n"), vec![1, 4, 2, 5]);

        let opts2 = UnigramOptions {
            add_space_prefix: false,
            remove_extra_whitespaces: true,
            ..UnigramOptions::default()
        };
        let tok2 =
            UnigramTokenizer::from_vocab_parts(tokens, scores, Some(kinds), None, opts2).unwrap();
        assert_eq!(tok2.encode("   "), Vec::<i32>::new());
        assert_eq!(tok2.encode(" a  b "), vec![1, 2, 1, 3]);
    }

    #[test]
    fn hf_json_loader_works_and_marks_specials_and_bytes() {
        let mut vocab_entries = vec![
            r#"["<unk>", 0.0]"#.to_owned(),
            r#"["<s>", 0.0]"#.to_owned(),
            r#"["▁", -1.0]"#.to_owned(),
            r#"["a", -1.0]"#.to_owned(),
            r#"["b", -1.0]"#.to_owned(),
        ];
        for b in 0u8..=255u8 {
            vocab_entries.push(format!(r#"["<0x{b:02X}>", 0.0]"#));
        }
        let doc = format!(
            r#"{{
                "added_tokens": [
                    {{"id": 0, "content": "<unk>", "special": true}},
                    {{"id": 1, "content": "<s>", "special": true}}
                ],
                "normalizer": {{"type": "Prepend", "prepend": "▁"}},
                "pre_tokenizer": {{"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"}},
                "model": {{
                    "type": "Unigram",
                    "unk_id": 0,
                    "byte_fallback": true,
                    "vocab": [{}]
                }}
            }}"#,
            vocab_entries.join(",")
        );
        let tok = UnigramTokenizer::from_hf_json(doc.as_bytes()).unwrap();
        assert_eq!(tok.encode("a b"), vec![2, 3, 2, 4]);
        // <s> is marked Control so Viterbi byte-falls back instead of matching id 1.
        assert_eq!(
            tok.encode("<s>"),
            vec![2, 5 + b'<' as i32, 5 + b's' as i32, 5 + b'>' as i32]
        );
    }

    #[test]
    fn rejects_malformed_parts_and_json_without_panicking() {
        // Empty vocab
        assert_eq!(
            UnigramTokenizer::from_vocab_parts(
                vec![],
                vec![],
                None,
                None,
                UnigramOptions::default(),
            )
            .err()
            .unwrap()
            .status,
            SirenStatus::ModelInvalid
        );

        // NaN score
        assert_eq!(
            UnigramTokenizer::from_vocab_parts(
                owned(&["<unk>", "a"]),
                vec![0.0, f32::NAN],
                None,
                None,
                UnigramOptions::default(),
            )
            .err()
            .unwrap()
            .status,
            SirenStatus::ModelInvalid
        );

        // Length mismatch
        assert_eq!(
            UnigramTokenizer::from_vocab_parts(
                owned(&["<unk>", "a"]),
                vec![0.0],
                None,
                None,
                UnigramOptions::default(),
            )
            .err()
            .unwrap()
            .status,
            SirenStatus::ModelInvalid
        );

        // Out-of-range unknown_token_id
        assert_eq!(
            UnigramTokenizer::from_vocab_parts(
                owned(&["<unk>"]),
                vec![0.0],
                None,
                Some(99),
                UnigramOptions::default(),
            )
            .err()
            .unwrap()
            .status,
            SirenStatus::ModelInvalid
        );

        // Malformed precompiled_charsmap (too short)
        let bad_map = UnigramOptions {
            precompiled_charsmap: Some(&[1, 2]),
            ..UnigramOptions::default()
        };
        assert_eq!(
            UnigramTokenizer::from_vocab_parts(owned(&["<unk>"]), vec![0.0], None, None, bad_map)
                .err()
                .unwrap()
                .status,
            SirenStatus::ModelInvalid
        );

        // Malformed JSON inputs
        for bad in [
            b"not json".as_slice(),
            br#"{"model":{"type":"BPE","vocab":[]}}"#.as_slice(),
            br#"{"model":{"type":"Unigram","vocab":[]}}"#.as_slice(),
            br#"{"model":{"type":"Unigram","vocab":[["a",0.0]],"unk_id":5}}"#.as_slice(),
            br#"{"model":{"type":"Unigram","vocab":[["a","bad"]]}}"#.as_slice(),
            br#"{"model":{"type":"Unigram","vocab":[["a",0.0]]},"added_tokens":[{"id":99,"special":true}]}"#.as_slice(),
        ] {
            assert_eq!(
                UnigramTokenizer::from_hf_json(bad).err().unwrap().status,
                SirenStatus::ModelInvalid
            );
        }
    }

    #[test]
    fn xcda_precompiled_charsmap_rewrites_input() {
        // Build a minimal XCDA trie mapping 'A' (0x41) -> "a\0".
        // Root at index 0 with base = 0.
        // Child for byte 0x41 sits at index 0 ^ 0x41 = 0x41.
        // Mark child as leaf (bit 8 = 1), lcheck = 0x41, base = 1 -> value node at 0x41 ^ 1 = 0x40.
        // Value node at 0x40 has bit 31 set and offset 0 into replacements "a\0".
        let mut xcda = vec![0u32; 0x42];
        xcda[0] = 0; // root base = 0
        let child_base = 1u32 << 10;
        xcda[0x41] = child_base | (1u32 << 8) | 0x41;
        xcda[0x40] = 1u32 << 31; // value node, replacement offset 0

        let xcda_bytes_len = (xcda.len() * 4) as u32;
        let mut blob = Vec::new();
        blob.extend_from_slice(&xcda_bytes_len.to_le_bytes());
        for entry in xcda {
            blob.extend_from_slice(&entry.to_le_bytes());
        }
        blob.extend_from_slice(b"a\0");

        let opts = UnigramOptions {
            precompiled_charsmap: Some(&blob),
            ..UnigramOptions::default()
        };
        let tok = UnigramTokenizer::from_vocab_parts(
            owned(&["<unk>", "a"]),
            vec![0.0, -1.0],
            Some(vec![UnigramTokenKind::Unknown, UnigramTokenKind::Normal]),
            None,
            opts,
        )
        .unwrap();
        assert_eq!(tok.encode("A"), vec![1]);
    }

    #[test]
    fn zero_normal_tokens_uses_finite_unknown_penalty() {
        let tok = UnigramTokenizer::from_vocab_parts(
            owned(&["<unk>", "hi"]),
            vec![0.0, 0.0],
            Some(vec![
                UnigramTokenKind::Unknown,
                UnigramTokenKind::UserDefined,
            ]),
            Some(0),
            UnigramOptions {
                add_space_prefix: false,
                escape_whitespaces: false,
                remove_extra_whitespaces: false,
                ..UnigramOptions::default()
            },
        )
        .unwrap();
        assert_eq!(tok.encode("hi"), vec![1]);
        assert_eq!(tok.encode("z"), vec![0]);
    }

    #[test]
    fn xcda_leaf_value_node_not_traversed_as_branch() {
        // Put a leaf value node at index 0x40 whose low byte happens to match an
        // edge transition in the trie if erroneously interpreted as a branch base.
        // Replacements pool has "a\0" at offset 0 and "b\0" at offset 2.
        let mut xcda = vec![0u32; 0x82];
        xcda[0] = 0; // root base = 0
        // 'A' (0x41) -> leaf value node at 0x40 with replacement offset 0 ("a\0")
        xcda[0x41] = (1u32 << 10) | (1u32 << 8) | 0x41;
        xcda[0x40] = (1u32 << 31) | 2; // value node with replacement offset 2 ("b\0")
        // Place a decoy leaf entry at 0x40 ^ 0x02 = 0x42 pointing out of bounds;
        // if validate() erroneously treated 0x40 as a branch base, it would visit
        // child 0x42 with lcheck 0x02 and reject a completely valid charsmap.
        xcda[0x42] = (0x7fffu32 << 10) | (1u32 << 8) | 0x02;

        let xcda_bytes_len = (xcda.len() * 4) as u32;
        let mut blob = Vec::new();
        blob.extend_from_slice(&xcda_bytes_len.to_le_bytes());
        for entry in xcda {
            blob.extend_from_slice(&entry.to_le_bytes());
        }
        blob.extend_from_slice(b"a\0b\0");

        let opts = UnigramOptions {
            precompiled_charsmap: Some(&blob),
            ..UnigramOptions::default()
        };
        let tok = UnigramTokenizer::from_vocab_parts(
            owned(&["<unk>", "b"]),
            vec![0.0, -1.0],
            Some(vec![UnigramTokenKind::Unknown, UnigramTokenKind::Normal]),
            None,
            opts,
        )
        .unwrap();
        assert_eq!(tok.encode("A"), vec![1]);
    }
}
