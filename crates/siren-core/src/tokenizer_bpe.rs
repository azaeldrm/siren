// SPDX-License-Identifier: MIT

//! Pure-Rust Byte-Pair Encoding (BPE) tokenizer loaded from GGUF metadata or raw parts.
//!
//! Family-agnostic implementation supporting raw UTF-8 vocabularies, configurable
//! pre-tokenization modes, min-heap merge ranking with left-index tie-breaking, and
//! strict validation of untrusted metadata.
//!
//! Privacy: never logs or dumps input text, tokens, or vocabulary entries.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fmt;

use crate::error::{SirenError, SirenResult};
use crate::gguf::{GgufFile, GgufMeta};

const MAX_VOCAB_SIZE: usize = 1_000_000;
const MAX_MERGES: usize = 1_000_000;
const TOKEN_TYPE_CONTROL: i32 = 3;

const KEY_MODEL: &str = "tokenizer.ggml.model";
const KEY_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";
const KEY_BOS_TOKEN_ID: &str = "tokenizer.ggml.bos_token_id";
const KEY_EOS_TOKEN_ID: &str = "tokenizer.ggml.eos_token_id";
const KEY_UNKNOWN_TOKEN_ID: &str = "tokenizer.ggml.unknown_token_id";
const KEY_PADDING_TOKEN_ID: &str = "tokenizer.ggml.padding_token_id";
const KEY_NORMALIZER_LOWERCASE: &str = "tokenizer.ggml.normalizer.lowercase";
const KEY_CLEAN_SPACES: &str = "tokenizer.ggml.clean_spaces";

/// Pre-tokenization strategy applied before BPE merging.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BpePreTokenizer {
    /// Normalizes contiguous Unicode whitespace runs (including leading/trailing) to a single
    /// ASCII space, lowercases text (expanding `U+0130` to `"i\u{0307}"`), then isolates every
    /// Unicode numeric character (`char::is_numeric`, matching `\p{N}`) and splits remaining
    /// spans into contiguous runs of whitespace, word characters (`is_alphabetic` / `'_'`),
    /// or other punctuation/symbols. Tokens use raw UTF-8 (no byte-level remapping).
    /// Unknown merged symbols fall back to `unknown_token_id` when configured.
    LowercaseDigitWordPunct,
    /// Splits on Unicode whitespace and discards whitespace spans without lowercasing.
    Whitespace,
    /// Applies BPE merges across the entire input string without pre-splitting.
    Raw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CharClass {
    Space,
    Word,
    Other,
}

impl CharClass {
    #[inline]
    fn classify(ch: char) -> Self {
        if ch.is_whitespace() {
            Self::Space
        } else if ch.is_alphabetic() || ch.is_numeric() || ch == '_' {
            Self::Word
        } else {
            Self::Other
        }
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Bigram {
    rank: u32,
    left: usize,
    right: usize,
    size: usize,
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank
            .cmp(&other.rank)
            .then_with(|| self.left.cmp(&other.left))
            .then_with(|| self.right.cmp(&other.right))
            .then_with(|| self.size.cmp(&other.size))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Optional configuration fields when constructing [`BpeTokenizer`] via [`BpeTokenizer::from_parts`].
#[derive(Debug, Clone, Default)]
pub struct BpeOptions {
    pub model_name: Option<String>,
    pub pre_tokenizer_name: Option<String>,
    pub token_types: Option<Vec<i32>>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub unk_id: Option<u32>,
    pub pad_id: Option<u32>,
    pub lowercase: bool,
    pub clean_spaces: bool,
}

/// Compact merge table keyed by left symbol with sorted `(right, rank)` buckets
/// for zero-allocation lookup and bounded worst-case behavior.
type MergeTable = HashMap<Box<str>, Box<[(Box<str>, u32)]>>;

/// Pure-Rust BPE tokenizer with raw UTF-8 vocabulary entries.
pub struct BpeTokenizer {
    tokens: Vec<String>,
    token_types: Option<Vec<i32>>,
    token_to_id: HashMap<String, i32>,
    merges: MergeTable,
    merge_count: usize,
    pre_tokenizer: BpePreTokenizer,
    pre_tokenizer_name: Option<String>,
    model_name: Option<String>,
    bos_id: Option<i32>,
    eos_id: Option<i32>,
    unk_id: Option<i32>,
    pad_id: Option<i32>,
    lowercase: bool,
    clean_spaces: bool,
}

impl fmt::Debug for BpeTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BpeTokenizer")
            .field("model_name", &self.model_name)
            .field("pre_tokenizer", &self.pre_tokenizer)
            .field("pre_tokenizer_name", &self.pre_tokenizer_name)
            .field("vocab_size", &self.tokens.len())
            .field("has_token_types", &self.token_types.is_some())
            .field("merge_count", &self.merge_count)
            .field("bos_id", &self.bos_id)
            .field("eos_id", &self.eos_id)
            .field("unk_id", &self.unk_id)
            .field("pad_id", &self.pad_id)
            .field("lowercase", &self.lowercase)
            .field("clean_spaces", &self.clean_spaces)
            .finish()
    }
}

impl BpeTokenizer {
    /// Loads a BPE tokenizer from GGUF metadata using the requested pre-tokenizer strategy.
    pub fn from_gguf(gguf: &GgufFile, pre_tokenizer: BpePreTokenizer) -> SirenResult<Self> {
        Self::from_meta(gguf, pre_tokenizer)
    }

    /// Loads a BPE tokenizer from any [`GgufMeta`] provider using the requested pre-tokenizer strategy.
    pub fn from_meta<M: GgufMeta>(meta: &M, pre_tokenizer: BpePreTokenizer) -> SirenResult<Self> {
        let model_name = meta.kv_str(KEY_MODEL)?;
        if model_name.is_empty() {
            return Err(SirenError::bad_file("bpe tokenizer: empty model name"));
        }

        let pre_tokenizer_name = if meta.has_kv(KEY_PRE) {
            Some(meta.kv_str(KEY_PRE)?.to_owned())
        } else {
            None
        };

        let tokens_slice = meta.kv_str_array(KEY_TOKENS)?;
        if tokens_slice.len() > MAX_VOCAB_SIZE {
            return Err(SirenError::bad_file(format!(
                "bpe tokenizer: vocab size {} exceeds limit {MAX_VOCAB_SIZE}",
                tokens_slice.len()
            )));
        }
        let tokens = tokens_slice.to_vec();

        let token_types = if meta.has_kv(KEY_TOKEN_TYPE) {
            Some(meta.kv_i32_array(KEY_TOKEN_TYPE)?)
        } else {
            None
        };

        let merges = if meta.has_kv(KEY_MERGES) {
            let m = meta.kv_str_array(KEY_MERGES)?;
            if m.len() > MAX_MERGES {
                return Err(SirenError::bad_file(format!(
                    "bpe tokenizer: merge count {} exceeds limit {MAX_MERGES}",
                    m.len()
                )));
            }
            m
        } else {
            &[]
        };

        let bos_id = read_optional_u32(meta, KEY_BOS_TOKEN_ID)?;
        let eos_id = read_optional_u32(meta, KEY_EOS_TOKEN_ID)?;
        let unk_id = read_optional_u32(meta, KEY_UNKNOWN_TOKEN_ID)?;
        let pad_id = read_optional_u32(meta, KEY_PADDING_TOKEN_ID)?;
        let lowercase = read_optional_bool(meta, KEY_NORMALIZER_LOWERCASE, false)?;
        let clean_spaces = read_optional_bool(meta, KEY_CLEAN_SPACES, false)?;

        Self::from_parts(
            tokens,
            merges,
            pre_tokenizer,
            BpeOptions {
                model_name: Some(model_name.to_owned()),
                pre_tokenizer_name,
                token_types,
                bos_id,
                eos_id,
                unk_id,
                pad_id,
                lowercase,
                clean_spaces,
            },
        )
    }

    /// Constructs a BPE tokenizer from explicit vocabulary tokens and merge rules.
    ///
    /// Each merge rule must be `"<left> <right>"` with a single ASCII space separating two
    /// non-empty strings. Rules are ranked by slice index (`0..merges.len()`).
    pub fn from_parts(
        tokens: Vec<String>,
        merge_rules: &[String],
        pre_tokenizer: BpePreTokenizer,
        options: BpeOptions,
    ) -> SirenResult<Self> {
        if tokens.is_empty() {
            return Err(SirenError::bad_file("bpe tokenizer: empty token list"));
        }
        if tokens.len() > MAX_VOCAB_SIZE {
            return Err(SirenError::bad_file(format!(
                "bpe tokenizer: vocab size {} exceeds limit {MAX_VOCAB_SIZE}",
                tokens.len()
            )));
        }
        i32::try_from(tokens.len())
            .map_err(|_| SirenError::bad_file("bpe tokenizer: vocab size overflows i32"))?;

        if let Some(ref types) = options.token_types
            && types.len() != tokens.len()
        {
            return Err(SirenError::bad_file(format!(
                "bpe tokenizer: token_type length {} does not match vocab size {}",
                types.len(),
                tokens.len()
            )));
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            let id = i32::try_from(idx)
                .map_err(|_| SirenError::bad_file("bpe tokenizer: token id overflows i32"))?;
            let is_control = options
                .token_types
                .as_ref()
                .is_some_and(|t| t[idx] == TOKEN_TYPE_CONTROL);
            if let Some(&prev_id) = token_to_id.get(tok.as_str()) {
                let prev_is_control = options
                    .token_types
                    .as_ref()
                    .and_then(|t| t.get(prev_id as usize))
                    .is_some_and(|&ty| ty == TOKEN_TYPE_CONTROL);
                if is_control || prev_is_control {
                    return Err(SirenError::bad_file(
                        "bpe tokenizer: duplicate control token in vocabulary",
                    ));
                }
            } else {
                token_to_id.insert(tok.clone(), id);
            }
        }

        let vocab_len = tokens.len();
        let bos_id = validate_special_id(options.bos_id, vocab_len, "bos_token_id")?;
        let eos_id = validate_special_id(options.eos_id, vocab_len, "eos_token_id")?;
        let unk_id = validate_special_id(options.unk_id, vocab_len, "unknown_token_id")?;
        let pad_id = validate_special_id(options.pad_id, vocab_len, "padding_token_id")?;

        let (merges, merge_count) = build_merge_table(merge_rules)?;

        Ok(Self {
            tokens,
            token_types: options.token_types,
            token_to_id,
            merges,
            merge_count,
            pre_tokenizer,
            pre_tokenizer_name: options.pre_tokenizer_name,
            model_name: options.model_name,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            lowercase: options.lowercase,
            clean_spaces: options.clean_spaces,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn merge_count(&self) -> usize {
        self.merge_count
    }

    #[inline]
    pub fn model_name(&self) -> Option<&str> {
        self.model_name.as_deref()
    }

    #[inline]
    pub fn pre_tokenizer(&self) -> BpePreTokenizer {
        self.pre_tokenizer
    }

    #[inline]
    pub fn pre_tokenizer_name(&self) -> Option<&str> {
        self.pre_tokenizer_name.as_deref()
    }

    #[inline]
    pub fn bos_id(&self) -> Option<i32> {
        self.bos_id
    }

    #[inline]
    pub fn eos_id(&self) -> Option<i32> {
        self.eos_id
    }

    #[inline]
    pub fn unk_id(&self) -> Option<i32> {
        self.unk_id
    }

    #[inline]
    pub fn pad_id(&self) -> Option<i32> {
        self.pad_id
    }

    #[inline]
    pub fn lowercase(&self) -> bool {
        self.lowercase
    }

    #[inline]
    pub fn clean_spaces(&self) -> bool {
        self.clean_spaces
    }

    /// Exact vocabulary lookup for any piece, including special/control tokens.
    #[inline]
    pub fn token_id(&self, piece: &str) -> Option<i32> {
        self.token_to_id.get(piece).copied()
    }

    /// Returns the raw vocabulary piece for `id`, or `None` if out of range.
    #[inline]
    pub fn token_to_piece(&self, id: i32) -> Option<&str> {
        if id < 0 {
            return None;
        }
        self.tokens.get(id as usize).map(String::as_str)
    }

    /// Returns the optional GGUF token type for `id`.
    #[inline]
    pub fn token_type(&self, id: i32) -> Option<i32> {
        if id < 0 {
            return None;
        }
        self.token_types.as_ref()?.get(id as usize).copied()
    }

    /// Encodes `text` into token IDs according to the configured pre-tokenizer and merge rules.
    ///
    /// Does not automatically prepend BOS or append EOS; callers add control tokens explicitly.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }

        let mut output = Vec::new();
        let mut symbols = Vec::new();
        let mut heap = BinaryHeap::new();

        match self.pre_tokenizer {
            BpePreTokenizer::LowercaseDigitWordPunct => {
                let normalized = normalize_lowercase_collapse_ws(text);
                for_each_digit_word_punct_piece(&normalized, |word| {
                    self.encode_word(word, &mut symbols, &mut heap, &mut output);
                });
            }
            BpePreTokenizer::Whitespace => {
                for word in text.split_whitespace() {
                    self.encode_word(word, &mut symbols, &mut heap, &mut output);
                }
            }
            BpePreTokenizer::Raw => {
                self.encode_word(text, &mut symbols, &mut heap, &mut output);
            }
        }

        output
    }

    /// Concatenates the raw vocabulary pieces for valid token IDs.
    ///
    /// Intended for tests and debugging; callers must never log decoded user text.
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        for &id in ids {
            if let Some(piece) = self.token_to_piece(id) {
                out.push_str(piece);
            }
        }
        out
    }

    #[inline]
    fn find_merge_rank(&self, left: &str, right: &str) -> Option<u32> {
        let bucket = self.merges.get(left)?;
        let pos = bucket
            .binary_search_by(|(candidate, _)| candidate.as_ref().cmp(right))
            .ok()?;
        Some(bucket[pos].1)
    }

    fn encode_word(
        &self,
        word: &str,
        symbols: &mut Vec<Symbol>,
        heap: &mut BinaryHeap<Reverse<Bigram>>,
        output: &mut Vec<i32>,
    ) {
        if word.is_empty() {
            return;
        }

        symbols.clear();
        heap.clear();

        let mut indices = word.char_indices().peekable();
        while let Some((start, ch)) = indices.next() {
            let len = ch.len_utf8();
            let idx = symbols.len();
            let prev = idx.checked_sub(1);
            let next = if indices.peek().is_some() {
                Some(idx + 1)
            } else {
                None
            };
            symbols.push(Symbol {
                start,
                len,
                prev,
                next,
            });
        }

        if symbols.len() >= 2 {
            for i in 1..symbols.len() {
                self.push_bigram(word, symbols, heap, Some(i - 1), Some(i));
            }

            while let Some(Reverse(bigram)) = heap.pop() {
                let left_len = symbols[bigram.left].len;
                let right_len = symbols[bigram.right].len;
                if left_len == 0 || right_len == 0 || left_len + right_len != bigram.size {
                    continue;
                }

                symbols[bigram.left].len = left_len + right_len;
                symbols[bigram.right].len = 0;

                let new_next = symbols[bigram.right].next;
                symbols[bigram.left].next = new_next;
                if let Some(nn) = new_next {
                    symbols[nn].prev = Some(bigram.left);
                }

                let left_prev = symbols[bigram.left].prev;
                self.push_bigram(word, symbols, heap, left_prev, Some(bigram.left));
                self.push_bigram(word, symbols, heap, Some(bigram.left), new_next);
            }
        }

        let mut cursor = Some(0usize);
        while let Some(idx) = cursor {
            let sym = symbols[idx];
            cursor = sym.next;
            if sym.len == 0 {
                continue;
            }
            let piece = &word[sym.start..sym.start + sym.len];
            if let Some(id) = self.token_to_id.get(piece).copied() {
                output.push(id);
            } else if let Some(unk) = self.unk_id {
                output.push(unk);
            }
        }
    }

    #[inline]
    fn push_bigram(
        &self,
        word: &str,
        symbols: &[Symbol],
        heap: &mut BinaryHeap<Reverse<Bigram>>,
        left: Option<usize>,
        right: Option<usize>,
    ) {
        let (Some(l), Some(r)) = (left, right) else {
            return;
        };
        let ls = symbols[l];
        let rs = symbols[r];
        if ls.len == 0 || rs.len == 0 {
            return;
        }
        let left_str = &word[ls.start..ls.start + ls.len];
        let right_str = &word[rs.start..rs.start + rs.len];
        if let Some(rank) = self.find_merge_rank(left_str, right_str) {
            heap.push(Reverse(Bigram {
                rank,
                left: l,
                right: r,
                size: ls.len + rs.len,
            }));
        }
    }
}

fn read_optional_u32<M: GgufMeta>(meta: &M, key: &str) -> SirenResult<Option<u32>> {
    if meta.has_kv(key) {
        Ok(Some(meta.kv_u32(key)?))
    } else {
        Ok(None)
    }
}

fn read_optional_bool<M: GgufMeta>(meta: &M, key: &str, default: bool) -> SirenResult<bool> {
    if meta.has_kv(key) {
        meta.kv_bool(key)
    } else {
        Ok(default)
    }
}

fn validate_special_id(id: Option<u32>, vocab_len: usize, label: &str) -> SirenResult<Option<i32>> {
    let Some(raw) = id else {
        return Ok(None);
    };
    let idx = usize::try_from(raw)
        .map_err(|_| SirenError::bad_file(format!("bpe tokenizer: {label} overflows usize")))?;
    if idx >= vocab_len {
        return Err(SirenError::bad_file(format!(
            "bpe tokenizer: {label} {raw} out of range for vocab size {vocab_len}"
        )));
    }
    i32::try_from(raw)
        .map(Some)
        .map_err(|_| SirenError::bad_file(format!("bpe tokenizer: {label} overflows i32")))
}

fn build_merge_table(merge_rules: &[String]) -> SirenResult<(MergeTable, usize)> {
    if merge_rules.len() > MAX_MERGES {
        return Err(SirenError::bad_file(format!(
            "bpe tokenizer: merge count {} exceeds limit {MAX_MERGES}",
            merge_rules.len()
        )));
    }
    let mut staging: HashMap<Box<str>, HashMap<Box<str>, u32>> = HashMap::new();
    let mut merge_count = 0usize;

    for (rank_idx, entry) in merge_rules.iter().enumerate() {
        let rank = u32::try_from(rank_idx)
            .map_err(|_| SirenError::bad_file("bpe tokenizer: merge rank overflows u32"))?;
        let Some((left, right)) = entry.split_once(' ') else {
            return Err(SirenError::bad_file(format!(
                "bpe tokenizer: invalid merge entry at index {rank_idx} (missing space separator)"
            )));
        };
        if left.is_empty() || right.is_empty() {
            return Err(SirenError::bad_file(format!(
                "bpe tokenizer: invalid merge entry at index {rank_idx} (empty operand)"
            )));
        }
        let bucket = staging.entry(Box::from(left)).or_default();
        if !bucket.contains_key(right) {
            bucket.insert(Box::from(right), rank);
            merge_count += 1;
        }
    }

    let mut table = HashMap::with_capacity(staging.len());
    for (left, bucket) in staging {
        let mut pairs: Vec<(Box<str>, u32)> = bucket.into_iter().collect();
        pairs.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        table.insert(left, pairs.into_boxed_slice());
    }

    Ok((table, merge_count))
}

fn normalize_lowercase_collapse_ws(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            if ch == '\u{0130}' {
                out.push_str("i\u{0307}");
            } else {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
            prev_space = false;
        }
    }
    out
}

/// Applies the two-step split (`\p{N}` then `\s+|[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]+`)
/// in a single streaming pass with identical piece boundaries.
fn for_each_digit_word_punct_piece<'a>(text: &'a str, mut emit: impl FnMut(&'a str)) {
    let mut run: Option<(CharClass, usize)> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_numeric() {
            if let Some((_, start)) = run.take() {
                emit(&text[start..idx]);
            }
            emit(&text[idx..idx + ch.len_utf8()]);
            continue;
        }

        let class = CharClass::classify(ch);
        match run {
            Some((cur_class, _)) if cur_class == class => {}
            Some((_, start)) => {
                emit(&text[start..idx]);
                run = Some((class, idx));
            }
            None => {
                run = Some((class, idx));
            }
        }
    }

    if let Some((_, start)) = run {
        emit(&text[start..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufArray, GgufValue};

    struct MapMeta {
        map: HashMap<String, GgufValue>,
    }

    impl MapMeta {
        fn new() -> Self {
            Self {
                map: HashMap::new(),
            }
        }

        fn insert(&mut self, key: &str, value: GgufValue) {
            self.map.insert(key.to_owned(), value);
        }
    }

    impl GgufMeta for MapMeta {
        fn get_kv(&self, key: &str) -> Option<&GgufValue> {
            self.map.get(key)
        }
    }

    fn strs(items: &[&str]) -> Vec<String> {
        items.iter().map(|&s| s.to_owned()).collect()
    }

    fn sample_tokenizer(pre: BpePreTokenizer) -> BpeTokenizer {
        let tokens = strs(&[
            "[UNK]", "[TEXT]", "[START]", "[STOP]", " ", "a", "b", "c", "h", "e", "l", "o", "i",
            "t", "n", "g", "1", "2", "3", "!", ".", "th", "he", "the", "..", "...", "aa", "ab",
            "bc", "abc",
        ]);
        let merges = strs(&[
            "t h", "th e", "h e", ". .", ".. .", "a b", "b c", "ab c", "a a",
        ]);
        BpeTokenizer::from_parts(
            tokens,
            &merges,
            pre,
            BpeOptions {
                model_name: Some("gpt2".to_owned()),
                pre_tokenizer_name: Some("custom-lower".to_owned()),
                token_types: Some(vec![
                    3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    1, 1, 1, 1,
                ]),
                bos_id: Some(3),
                eos_id: Some(3),
                unk_id: Some(0),
                pad_id: Some(3),
                lowercase: true,
                clean_spaces: false,
            },
        )
        .unwrap()
    }

    #[test]
    fn normalizes_and_splits_lowercase_digit_word_punct() {
        let norm = normalize_lowercase_collapse_ws("\t\n  HeLLo\u{00A0}\r\nW\u{0130}rld123!!  ");
        assert_eq!(norm, " hello wi\u{0307}rld123!! ");

        let mut pieces = Vec::new();
        for_each_digit_word_punct_piece(" hello_world123!!...  ", |p| pieces.push(p));
        assert_eq!(
            pieces,
            vec![" ", "hello_world", "1", "2", "3", "!!...", "  "]
        );

        let mut unicode_num_pieces = Vec::new();
        for_each_digit_word_punct_piece("a²Ⅳb", |p| unicode_num_pieces.push(p));
        assert_eq!(unicode_num_pieces, vec!["a", "²", "Ⅳ", "b"]);
    }

    #[test]
    fn encodes_priority_order_and_multi_step_merges() {
        let tok = sample_tokenizer(BpePreTokenizer::LowercaseDigitWordPunct);

        // "the" -> "t"+"h" (rank 0) -> "th"+"e" (rank 1) -> "the" (before "h"+"e" rank 2).
        let ids = tok.encode("The");
        assert_eq!(ids, vec![tok.token_id("the").unwrap()]);
        assert_eq!(tok.decode(&ids), "the");

        // "..." -> "."+"." (rank 3) -> ".."+"." (rank 4) -> "...".
        let dots = tok.encode("...");
        assert_eq!(dots, vec![tok.token_id("...").unwrap()]);

        // "abc" -> "a"+"b" (rank 5) -> "ab"+"c" (rank 7) -> "abc".
        let abc = tok.encode("abc");
        assert_eq!(abc, vec![tok.token_id("abc").unwrap()]);
    }

    #[test]
    fn tie_breaks_by_leftmost_index() {
        // Both adjacent pairs in "aaa" have rank 0 ("a a").
        // Leftmost pair (0, 1) must merge first -> ["aa", "a"].
        let tok = sample_tokenizer(BpePreTokenizer::Raw);
        let ids = tok.encode("aaa");
        assert_eq!(
            ids,
            vec![tok.token_id("aa").unwrap(), tok.token_id("a").unwrap()]
        );
    }

    #[test]
    fn digits_never_merge_and_whitespace_collapses_without_trimming() {
        let mut merges = strs(&["1 2"]);
        merges.push("t h".to_owned());
        let tok = BpeTokenizer::from_parts(
            strs(&["[UNK]", " ", "1", "2", "12", "t", "h", "th", "!"]),
            &merges,
            BpePreTokenizer::LowercaseDigitWordPunct,
            BpeOptions {
                unk_id: Some(0),
                ..BpeOptions::default()
            },
        )
        .unwrap();

        let ids = tok.encode("  12\t\nTH! ");
        let pieces: Vec<&str> = ids
            .iter()
            .map(|&id| tok.token_to_piece(id).unwrap())
            .collect();
        assert_eq!(pieces, vec![" ", "1", "2", " ", "th", "!", " "]);
    }

    #[test]
    fn handles_empty_whitespace_and_unknown_chars() {
        let tok = sample_tokenizer(BpePreTokenizer::LowercaseDigitWordPunct);
        assert!(tok.encode("").is_empty());
        assert_eq!(tok.encode("   \t\n  "), vec![tok.token_id(" ").unwrap()]);

        // U+0130 expands to "i" + combining dot above U+0307 (not in vocab -> UNK).
        let ids = tok.encode("\u{0130}");
        assert_eq!(ids, vec![tok.token_id("i").unwrap(), 0]);

        let unk_ids = tok.encode("z");
        assert_eq!(unk_ids, vec![0]);
    }

    #[test]
    fn whitespace_and_raw_modes_work() {
        let tok_ws = sample_tokenizer(BpePreTokenizer::Whitespace);
        let ids_ws = tok_ws.encode("  the   abc  ");
        assert_eq!(
            ids_ws,
            vec![
                tok_ws.token_id("the").unwrap(),
                tok_ws.token_id("abc").unwrap()
            ]
        );

        let tok_raw = sample_tokenizer(BpePreTokenizer::Raw);
        let ids_raw = tok_raw.encode("the abc");
        assert_eq!(
            ids_raw,
            vec![
                tok_raw.token_id("the").unwrap(),
                tok_raw.token_id(" ").unwrap(),
                tok_raw.token_id("abc").unwrap(),
            ]
        );
    }

    #[test]
    fn debug_impl_hides_vocab_and_merges() {
        let tok = sample_tokenizer(BpePreTokenizer::LowercaseDigitWordPunct);
        let dbg = format!("{tok:?}");
        assert!(dbg.contains("vocab_size: 30"));
        assert!(dbg.contains("merge_count: 9"));
        assert!(!dbg.contains("[START]"));
        assert!(!dbg.contains("the"));
    }

    #[test]
    fn from_meta_reads_metadata_and_validates_errors() {
        let mut meta = MapMeta::new();
        meta.insert(KEY_MODEL, GgufValue::String("gpt2".to_owned()));
        meta.insert(KEY_PRE, GgufValue::String("custom-pre".to_owned()));
        meta.insert(
            KEY_TOKENS,
            GgufValue::Array(GgufArray::String(strs(&[
                "[UNK]", "[STOP]", "a", "b", "ab",
            ]))),
        );
        meta.insert(
            KEY_TOKEN_TYPE,
            GgufValue::Array(GgufArray::I32(vec![3, 3, 1, 1, 1])),
        );
        meta.insert(
            KEY_MERGES,
            GgufValue::Array(GgufArray::String(strs(&["a b"]))),
        );
        meta.insert(KEY_BOS_TOKEN_ID, GgufValue::U32(1));
        meta.insert(KEY_EOS_TOKEN_ID, GgufValue::U32(1));
        meta.insert(KEY_UNKNOWN_TOKEN_ID, GgufValue::U32(0));
        meta.insert(KEY_PADDING_TOKEN_ID, GgufValue::U32(1));
        meta.insert(KEY_NORMALIZER_LOWERCASE, GgufValue::Bool(true));
        meta.insert(KEY_CLEAN_SPACES, GgufValue::Bool(false));

        let tok = BpeTokenizer::from_meta(&meta, BpePreTokenizer::LowercaseDigitWordPunct).unwrap();
        assert_eq!(tok.model_name(), Some("gpt2"));
        assert_eq!(tok.pre_tokenizer_name(), Some("custom-pre"));
        assert_eq!(tok.vocab_size(), 5);
        assert_eq!(tok.merge_count(), 1);
        assert_eq!(tok.bos_id(), Some(1));
        assert_eq!(tok.eos_id(), Some(1));
        assert_eq!(tok.unk_id(), Some(0));
        assert_eq!(tok.pad_id(), Some(1));
        assert!(tok.lowercase());
        assert!(!tok.clean_spaces());
        assert_eq!(tok.token_type(1), Some(3));
        assert_eq!(tok.token_type(2), Some(1));
        assert_eq!(tok.token_type(-1), None);
        assert_eq!(tok.token_type(99), None);
        assert_eq!(tok.encode("AB"), vec![4]);

        // Missing tokens key.
        let mut missing = MapMeta::new();
        missing.insert(KEY_MODEL, GgufValue::String("gpt2".to_owned()));
        assert!(BpeTokenizer::from_meta(&missing, BpePreTokenizer::Raw).is_err());

        // Empty token list.
        assert!(
            BpeTokenizer::from_parts(Vec::new(), &[], BpePreTokenizer::Raw, BpeOptions::default())
                .is_err()
        );

        // token_type length mismatch.
        let mut bad_types = MapMeta::new();
        bad_types.insert(KEY_MODEL, GgufValue::String("gpt2".to_owned()));
        bad_types.insert(
            KEY_TOKENS,
            GgufValue::Array(GgufArray::String(strs(&["a", "b"]))),
        );
        bad_types.insert(KEY_TOKEN_TYPE, GgufValue::Array(GgufArray::I32(vec![1])));
        assert!(BpeTokenizer::from_meta(&bad_types, BpePreTokenizer::Raw).is_err());

        // Invalid merge syntax (missing space / empty operand).
        for bad_merge in ["ab", " a", "a ", ""] {
            assert!(
                BpeTokenizer::from_parts(
                    strs(&["a", "b"]),
                    &strs(&[bad_merge]),
                    BpePreTokenizer::Raw,
                    BpeOptions::default()
                )
                .is_err(),
                "expected error for merge {bad_merge:?}"
            );
        }

        // Out-of-range special token IDs.
        for bad_opt in [
            BpeOptions {
                bos_id: Some(2),
                ..BpeOptions::default()
            },
            BpeOptions {
                eos_id: Some(2),
                ..BpeOptions::default()
            },
            BpeOptions {
                unk_id: Some(2),
                ..BpeOptions::default()
            },
            BpeOptions {
                pad_id: Some(2),
                ..BpeOptions::default()
            },
        ] {
            assert!(
                BpeTokenizer::from_parts(strs(&["a", "b"]), &[], BpePreTokenizer::Raw, bad_opt)
                    .is_err()
            );
        }

        // Duplicate control token.
        assert!(
            BpeTokenizer::from_parts(
                strs(&["[STOP]", "[STOP]"]),
                &[],
                BpePreTokenizer::Raw,
                BpeOptions {
                    token_types: Some(vec![3, 3]),
                    ..BpeOptions::default()
                },
            )
            .is_err()
        );

        // Many rules sharing the same left operand must stay O(M log M) and keep earliest rank.
        let mut same_left_merges: Vec<String> = (0..2_000).map(|i| format!("a r{i}")).collect();
        same_left_merges.push("a r0".to_owned());
        let tok = BpeTokenizer::from_parts(
            strs(&["a", "r0", "ar0"]),
            &same_left_merges,
            BpePreTokenizer::Raw,
            BpeOptions::default(),
        )
        .unwrap();
        assert_eq!(tok.merge_count(), 2_000);
        assert_eq!(tok.find_merge_rank("a", "r0"), Some(0));
        assert_eq!(tok.find_merge_rank("a", "r1999"), Some(1999));
    }
}
