//! Pure-Rust text normalization with exact UTF-8 byte-range provenance tracking.

mod numbers;
mod spanish;
mod spanish_tables;
mod spans;
mod symbols;
mod tables;
mod terms;
mod text_util;
mod unicode_norm;

use std::fmt;

use crate::phonemes::Language;
use crate::sentences::TextSpan;
use spans::{Doc, SpanRun, lookup_source_span};

pub use spanish::normalize_spanish;
pub use unicode_norm::fold_latin_to_ascii;

/// Options controlling which normalization passes run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormalizeOptions {
    pub normalize_unicode: bool,
    pub expand_terms: bool,
    pub expand_web: bool,
    pub expand_numbers: bool,
    pub expand_symbols: bool,
    pub trim_whitespace: bool,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self::english_default()
    }
}

impl NormalizeOptions {
    /// Returns the default English normalization configuration (all passes enabled).
    pub const fn english_default() -> Self {
        Self {
            normalize_unicode: true,
            expand_terms: true,
            expand_web: true,
            expand_numbers: true,
            expand_symbols: true,
            trim_whitespace: true,
        }
    }
}

/// A spoken word/token in normalized text paired with its UTF-8 byte range
/// `[start, end)` in the original caller input string.
#[derive(Clone, PartialEq, Eq)]
pub struct WordSpan {
    pub text: String,
    pub span: TextSpan,
}

impl fmt::Debug for WordSpan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WordSpan")
            .field("text_len", &self.text.len())
            .field("span", &self.span)
            .finish()
    }
}

/// Result of normalizing an input string.
#[derive(Clone, PartialEq, Eq)]
pub struct NormalizedText {
    /// Normalized text ready for tokenization or phonemization.
    pub text: String,
    /// Spoken words/tokens in order, each linked to its original UTF-8 byte range.
    pub words: Vec<WordSpan>,
    runs: Vec<SpanRun>,
    orig_len: usize,
}

impl fmt::Debug for NormalizedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NormalizedText")
            .field("text_len", &self.text.len())
            .field("word_count", &self.words.len())
            .field("orig_len", &self.orig_len)
            .finish()
    }
}

impl NormalizedText {
    /// Maps a UTF-8 byte range `[norm_start, norm_end)` in `self.text` back to the
    /// exact UTF-8 byte range in the original input string.
    pub fn source_span_for(&self, norm_start: usize, norm_end: usize) -> TextSpan {
        lookup_source_span(
            &self.runs,
            self.text.len(),
            self.orig_len,
            norm_start,
            norm_end,
        )
    }
}

/// Normalizes English text according to `opts`, preserving exact UTF-8 byte-range provenance.
pub fn normalize_english(input: &str, opts: &NormalizeOptions) -> NormalizedText {
    if input.is_empty() {
        return NormalizedText {
            text: String::new(),
            words: Vec::new(),
            runs: Vec::new(),
            orig_len: 0,
        };
    }

    let mut doc = Doc::new(input);

    if opts.normalize_unicode {
        unicode_norm::apply_normalize(&mut doc);
    }
    if opts.trim_whitespace {
        unicode_norm::apply_trim(&mut doc);
    }
    if (opts.expand_web || opts.expand_terms) && !doc.is_empty() {
        terms::apply_terms(&mut doc, opts.expand_web, opts.expand_terms);
    }
    if opts.expand_symbols && !doc.is_empty() {
        symbols::apply_symbols(&mut doc, true);
    }
    if opts.expand_numbers && !doc.is_empty() {
        numbers::apply_numbers(&mut doc);
    }
    if opts.normalize_unicode && !doc.is_empty() {
        unicode_norm::apply_guillemets(&mut doc);
    }
    if opts.expand_symbols && !doc.is_empty() {
        symbols::apply_symbols(&mut doc, false);
    }

    let (text, raw_words, runs, orig_len) = doc.into_parts();
    let words = raw_words
        .into_iter()
        .map(|(w, span)| WordSpan { text: w, span })
        .collect();

    NormalizedText {
        text,
        words,
        runs,
        orig_len,
    }
}

/// Normalizes text using the appropriate normalizer for `lang`.
///
/// English dispatches directly to [`normalize_english`] and Spanish to
/// [`normalize_spanish`].
pub fn normalize_for_language(
    input: &str,
    lang: Language,
    opts: &NormalizeOptions,
) -> NormalizedText {
    match lang {
        Language::EnUs | Language::EnGb => normalize_english(input, opts),
        Language::Es => normalize_spanish(input, opts),
    }
}
