//! Pure-Rust grapheme-to-phoneme conversion (lexicon, rules, and Protophone G2P).

mod context_rules;
mod english;
mod lexicon;
mod neural;
mod protophone;
mod stress;
mod tokenizer;

use std::fmt;
use std::path::Path;

use crate::SirenResult;
use crate::normalize::NormalizedText;
use crate::sentences::TextSpan;

pub use lexicon::Lexicon;
pub use neural::NeuralPhonemizer;
pub(crate) use neural::compose_common_latin_nfc as compose_common_latin_nfc_str;
pub use protophone::ProtophoneModel;

/// Supported TTS language identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    EnUs,
    EnGb,
    Es,
}

impl Language {
    /// Parses a BCP-47 language tag (case-insensitive, trimmed).
    pub fn from_bcp47(tag: &str) -> Option<Self> {
        let t = tag.trim();
        if t.eq_ignore_ascii_case("en")
            || t.eq_ignore_ascii_case("en-us")
            || t.eq_ignore_ascii_case("en_us")
        {
            Some(Self::EnUs)
        } else if t.eq_ignore_ascii_case("en-gb") || t.eq_ignore_ascii_case("en_gb") {
            Some(Self::EnGb)
        } else if is_lang_or_prefix(t, "es") {
            Some(Self::Es)
        } else {
            None
        }
    }

    /// Lowercase short language code (`"en-us"`, `"en-gb"`, `"es"`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::EnUs => "en-us",
            Self::EnGb => "en-gb",
            Self::Es => "es",
        }
    }

    /// Canonical BCP-47 tag (`"en-US"`, `"en-GB"`, `"es"`).
    pub const fn bcp47(self) -> &'static str {
        match self {
            Self::EnUs => "en-US",
            Self::EnGb => "en-GB",
            Self::Es => "es",
        }
    }

    /// Returns `true` for US or British English.
    pub const fn is_english(self) -> bool {
        matches!(self, Self::EnUs | Self::EnGb)
    }
}

fn is_lang_or_prefix(tag: &str, code: &str) -> bool {
    if tag.eq_ignore_ascii_case(code) {
        return true;
    }
    let bytes = tag.as_bytes();
    bytes.len() > code.len()
        && bytes[..code.len()].eq_ignore_ascii_case(code.as_bytes())
        && matches!(bytes[code.len()], b'-' | b'_')
}

/// Supported English accents for rule-based and neural grapheme-to-phoneme conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EnglishAccent {
    Us,
    Gb,
}

impl EnglishAccent {
    /// Parses BCP-47 tags like `"en-US"`, `"en-us"`, `"en_US"`, `"en"` -> `Us`;
    /// `"en-GB"`, `"en-gb"`, `"en_GB"` -> `Gb`.
    pub fn from_language_tag(tag: &str) -> Option<Self> {
        let trimmed = tag.trim();
        if trimmed.eq_ignore_ascii_case("en")
            || trimmed.eq_ignore_ascii_case("en-us")
            || trimmed.eq_ignore_ascii_case("en_us")
        {
            Some(Self::Us)
        } else if trimmed.eq_ignore_ascii_case("en-gb") || trimmed.eq_ignore_ascii_case("en_gb") {
            Some(Self::Gb)
        } else {
            None
        }
    }
}

/// One phonemized word/token linked back to its original UTF-8 byte span.
#[derive(Clone, PartialEq, Eq)]
pub struct PhonemeWord {
    pub phonemes: String,
    pub span: TextSpan,
}

impl fmt::Debug for PhonemeWord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhonemeWord")
            .field("phonemes_len", &self.phonemes.len())
            .field("span", &self.span)
            .finish()
    }
}

/// Full output of phonemizing an English utterance.
#[derive(Clone, PartialEq, Eq)]
pub struct PhonemizedText {
    pub phonemes: String,
    pub words: Vec<PhonemeWord>,
    pub unknown_symbols: usize,
}

impl fmt::Debug for PhonemizedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PhonemizedText")
            .field("phonemes_len", &self.phonemes.len())
            .field("word_count", &self.words.len())
            .field("unknown_symbols", &self.unknown_symbols)
            .finish()
    }
}

/// Hybrid English phonemizer combining a compact lexicon, morphological rules,
/// and an optional Protophone neural G2P fallback model.
pub struct EnglishPhonemizer {
    accent: EnglishAccent,
    lexicon: Lexicon,
    g2p: Option<ProtophoneModel>,
    context_rules: bool,
}

impl fmt::Debug for EnglishPhonemizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnglishPhonemizer")
            .field("accent", &self.accent)
            .field("lexicon_entries", &self.lexicon.len())
            .field("has_g2p", &self.g2p.is_some())
            .field("context_rules", &self.context_rules)
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl EnglishPhonemizer {
    /// Loads a lexicon and Protophone neural G2P model for `accent`.
    pub fn load(accent: EnglishAccent, lexicon_path: &Path, g2p_path: &Path) -> SirenResult<Self> {
        let lexicon = Lexicon::load(lexicon_path)?;
        let g2p = ProtophoneModel::load(g2p_path)?;
        Ok(Self {
            accent,
            lexicon,
            g2p: Some(g2p),
            context_rules: false,
        })
    }

    /// Constructs a phonemizer from already-loaded components.
    pub fn from_parts(
        accent: EnglishAccent,
        lexicon: Lexicon,
        g2p: Option<ProtophoneModel>,
    ) -> Self {
        Self {
            accent,
            lexicon,
            g2p,
            context_rules: false,
        }
    }

    /// Enables or disables context-sensitive English pronunciation rules.
    #[inline]
    pub fn with_context_rules(mut self, enabled: bool) -> Self {
        self.context_rules = enabled;
        self
    }

    /// Returns whether context-sensitive English pronunciation rules are enabled by default.
    #[inline]
    pub fn context_rules(&self) -> bool {
        self.context_rules
    }

    /// Validates lexicon and G2P model files with minimal memory allocation.
    pub fn validate_files(lexicon_path: &Path, g2p_path: &Path) -> SirenResult<()> {
        Lexicon::validate_file(lexicon_path)?;
        ProtophoneModel::validate_file(g2p_path)?;
        Ok(())
    }

    /// Returns the configured English accent.
    #[inline]
    pub fn accent(&self) -> EnglishAccent {
        self.accent
    }

    /// Total heap memory owned by the lexicon and optional G2P model in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.lexicon.memory_bytes() + self.g2p.as_ref().map_or(0, ProtophoneModel::memory_bytes)
    }

    /// Phonemizes pre-normalized text, tracking UTF-8 byte spans into `text`.
    pub fn phonemize_str(&self, text: &str) -> PhonemizedText {
        self.phonemize_str_with_rules(text, self.context_rules)
    }

    /// Phonemizes pre-normalized text with an explicit context-rules toggle.
    pub fn phonemize_str_with_rules(&self, text: &str, context_rules: bool) -> PhonemizedText {
        english::phonemize_text(
            self.accent,
            &self.lexicon,
            self.g2p.as_ref(),
            text,
            context_rules,
        )
    }

    /// Phonemizes normalized text produced by [`crate::normalize::normalize_english`],
    /// preserving every spoken word's [`TextSpan`] back to the original unnormalized text.
    pub fn phonemize_normalized(&self, norm: &NormalizedText) -> PhonemizedText {
        self.phonemize_normalized_with_rules(norm, self.context_rules)
    }

    /// Phonemizes normalized text with an explicit context-rules toggle, preserving spans.
    pub fn phonemize_normalized_with_rules(
        &self,
        norm: &NormalizedText,
        context_rules: bool,
    ) -> PhonemizedText {
        let mut out = self.phonemize_str_with_rules(&norm.text, context_rules);
        for word in &mut out.words {
            word.span = norm.source_span_for(word.span.start, word.span.end);
        }
        out
    }
}
