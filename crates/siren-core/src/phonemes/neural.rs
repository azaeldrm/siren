//! Language-agnostic neural grapheme-to-phoneme pipeline matching Phonemis.
//!
//! Used for languages backed directly by a [`ProtophoneModel`] (`es`).

use std::fmt;
use std::path::Path;

use crate::SirenResult;
use crate::normalize::{NormalizedText, fold_latin_to_ascii};
use crate::phonemes::protophone::{ProtophoneModel, char_to_token};
use crate::phonemes::tokenizer::{Token, is_eos_char, is_unicode_space, to_lower_cow};
use crate::phonemes::{Language, PhonemeWord, PhonemizedText};
use crate::sentences::TextSpan;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitRule {
    KeepWithRight,
    TotalDivide,
}

#[inline]
const fn soft_separator_rule(c: char) -> Option<SplitRule> {
    match c {
        '\'' => Some(SplitRule::KeepWithRight),
        '-' | '.' | ':' => Some(SplitRule::TotalDivide),
        _ => None,
    }
}

#[inline]
fn is_alnum(c: char) -> bool {
    c.is_alphabetic() || c.is_ascii_digit() || ('\u{0300}'..='\u{036F}').contains(&c)
}

#[inline]
fn is_hard_separator(c: char) -> bool {
    !is_alnum(c) && !is_unicode_space(c) && soft_separator_rule(c).is_none()
}

/// Punctuation characters passed straight through from input to phoneme output,
/// matching Phonemis `base/phonemizer/constants.h` plus smart quotes and parentheses.
#[inline]
const fn is_passthrough_punct(c: char) -> bool {
    matches!(
        c,
        ';' | ':'
            | ','
            | '.'
            | '!'
            | '?'
            | '-'
            | '\''
            | '\u{2026}' // …
            | '|'
            | '\u{00BF}' // ¿
            | '\u{00A1}' // ¡
            | '\u{2014}' // —
            | '\u{00AB}' // «
            | '\u{00BB}' // »
            | '"'
            | '('
            | ')'
            | '\u{201C}' // “
            | '\u{201D}' // ”
    )
}

/// Composes common Latin NFD `(base, combining mark)` sequences into NFC code points
/// so decomposed Unicode input never drops accents before G2P lookup.
pub(crate) fn compose_common_latin_nfc(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        let mut combined = c;
        while let Some(&mark) = chars.peek() {
            if let Some(next) = combine_latin_mark(combined, mark) {
                combined = next;
                chars.next();
            } else {
                break;
            }
        }
        out.push(combined);
    }
    out
}

#[inline]
const fn combine_latin_mark(base: char, mark: char) -> Option<char> {
    match (base, mark) {
        // Acute (U+0301)
        ('a', '\u{0301}') => Some('á'),
        ('A', '\u{0301}') => Some('Á'),
        ('e', '\u{0301}') => Some('é'),
        ('E', '\u{0301}') => Some('É'),
        ('i', '\u{0301}') => Some('í'),
        ('I', '\u{0301}') => Some('Í'),
        ('o', '\u{0301}') => Some('ó'),
        ('O', '\u{0301}') => Some('Ó'),
        ('u', '\u{0301}') => Some('ú'),
        ('U', '\u{0301}') => Some('Ú'),
        ('y', '\u{0301}') => Some('ý'),
        ('Y', '\u{0301}') => Some('Ý'),
        ('c', '\u{0301}') => Some('ć'),
        ('C', '\u{0301}') => Some('Ć'),
        ('n', '\u{0301}') => Some('ń'),
        ('N', '\u{0301}') => Some('Ń'),
        ('s', '\u{0301}') => Some('ś'),
        ('S', '\u{0301}') => Some('Ś'),
        ('z', '\u{0301}') => Some('ź'),
        ('Z', '\u{0301}') => Some('Ź'),
        // Grave (U+0300)
        ('a', '\u{0300}') => Some('à'),
        ('A', '\u{0300}') => Some('À'),
        ('e', '\u{0300}') => Some('è'),
        ('E', '\u{0300}') => Some('È'),
        ('i', '\u{0300}') => Some('ì'),
        ('I', '\u{0300}') => Some('Ì'),
        ('o', '\u{0300}') => Some('ò'),
        ('O', '\u{0300}') => Some('Ò'),
        ('u', '\u{0300}') => Some('ù'),
        ('U', '\u{0300}') => Some('Ù'),
        // Circumflex (U+0302)
        ('a', '\u{0302}') => Some('â'),
        ('A', '\u{0302}') => Some('Â'),
        ('e', '\u{0302}') => Some('ê'),
        ('E', '\u{0302}') => Some('Ê'),
        ('i', '\u{0302}') => Some('î'),
        ('I', '\u{0302}') => Some('Î'),
        ('o', '\u{0302}') => Some('ô'),
        ('O', '\u{0302}') => Some('Ô'),
        ('u', '\u{0302}') => Some('û'),
        ('U', '\u{0302}') => Some('Û'),
        // Tilde (U+0303)
        ('a', '\u{0303}') => Some('ã'),
        ('A', '\u{0303}') => Some('Ã'),
        ('n', '\u{0303}') => Some('ñ'),
        ('N', '\u{0303}') => Some('Ñ'),
        ('o', '\u{0303}') => Some('õ'),
        ('O', '\u{0303}') => Some('Õ'),
        ('i', '\u{0303}') => Some('ĩ'),
        ('I', '\u{0303}') => Some('Ĩ'),
        ('u', '\u{0303}') => Some('ũ'),
        ('U', '\u{0303}') => Some('Ũ'),
        // Diaeresis (U+0308)
        ('a', '\u{0308}') => Some('ä'),
        ('A', '\u{0308}') => Some('Ä'),
        ('e', '\u{0308}') => Some('ë'),
        ('E', '\u{0308}') => Some('Ë'),
        ('i', '\u{0308}') => Some('ï'),
        ('I', '\u{0308}') => Some('Ï'),
        ('o', '\u{0308}') => Some('ö'),
        ('O', '\u{0308}') => Some('Ö'),
        ('u', '\u{0308}') => Some('ü'),
        ('U', '\u{0308}') => Some('Ü'),
        ('y', '\u{0308}') => Some('ÿ'),
        ('Y', '\u{0308}') => Some('Ÿ'),
        // Cedilla (U+0327)
        ('c', '\u{0327}') => Some('ç'),
        ('C', '\u{0327}') => Some('Ç'),
        // Ring above (U+030A)
        ('a', '\u{030A}') => Some('å'),
        ('A', '\u{030A}') => Some('Å'),
        ('u', '\u{030A}') => Some('ů'),
        ('U', '\u{030A}') => Some('Ů'),
        // Caron (U+030C)
        ('c', '\u{030C}') => Some('č'),
        ('C', '\u{030C}') => Some('Č'),
        ('s', '\u{030C}') => Some('š'),
        ('S', '\u{030C}') => Some('Š'),
        ('z', '\u{030C}') => Some('ž'),
        ('Z', '\u{030C}') => Some('Ž'),
        // Macron (U+0304)
        ('a', '\u{0304}') => Some('ā'),
        ('A', '\u{0304}') => Some('Ā'),
        ('e', '\u{0304}') => Some('ē'),
        ('E', '\u{0304}') => Some('Ē'),
        ('i', '\u{0304}') => Some('ī'),
        ('I', '\u{0304}') => Some('Ī'),
        ('o', '\u{0304}') => Some('ō'),
        ('O', '\u{0304}') => Some('Ō'),
        ('u', '\u{0304}') => Some('ū'),
        ('U', '\u{0304}') => Some('Ū'),
        _ => None,
    }
}

fn tokenize_neural(input: &str) -> Vec<Token<'_>> {
    let mut tokens: Vec<Token<'_>> = Vec::with_capacity(input.len() / 5 + 1);
    let mut word_start: Option<usize> = None;

    for (byte_idx, ch) in input.char_indices() {
        if is_unicode_space(ch) {
            if let Some(start) = word_start.take() {
                process_phrase(&input[start..byte_idx], start, &mut tokens);
                if let Some(last) = tokens.last_mut() {
                    last.whitespace = true;
                }
            }
        } else if word_start.is_none() {
            word_start = Some(byte_idx);
        }
    }

    if let Some(start) = word_start {
        process_phrase(&input[start..], start, &mut tokens);
    }

    let mut next_is_first = true;
    for tok in &mut tokens {
        if next_is_first {
            tok.first = true;
            next_is_first = false;
        }
        let mut chars = tok.text.chars();
        if let (Some(ch), None) = (chars.next(), chars.next())
            && is_hard_separator(ch)
            && is_eos_char(ch)
        {
            next_is_first = true;
        }
    }

    tokens
}

fn process_phrase<'a>(word: &'a str, base_off: usize, out: &mut Vec<Token<'a>>) {
    let mut chunk_start: Option<usize> = None;

    for (rel_idx, ch) in word.char_indices() {
        if is_hard_separator(ch) {
            if let Some(start) = chunk_start.take() {
                process_chunk(&word[start..rel_idx], base_off + start, out);
            }
            let end = rel_idx + ch.len_utf8();
            out.push(Token {
                text: &word[rel_idx..end],
                span: TextSpan::new(base_off + rel_idx, base_off + end),
                whitespace: false,
                first: false,
            });
        } else if chunk_start.is_none() {
            chunk_start = Some(rel_idx);
        }
    }

    if let Some(start) = chunk_start {
        process_chunk(&word[start..], base_off + start, out);
    }
}

fn process_chunk<'a>(chunk: &'a str, base_off: usize, out: &mut Vec<Token<'a>>) {
    enum Work<'a> {
        Chunk(&'a str, usize),
        Emit(Token<'a>),
    }

    let mut stack: Vec<Work<'a>> = vec![Work::Chunk(chunk, base_off)];
    while let Some(item) = stack.pop() {
        let (cur, off) = match item {
            Work::Emit(tok) => {
                out.push(tok);
                continue;
            }
            Work::Chunk(cur, off) => (cur, off),
        };

        if cur.is_empty() {
            continue;
        }

        let mut special: Option<(usize, char, SplitRule)> = None;
        for (rel_idx, ch) in cur.char_indices() {
            if !is_alnum(ch) {
                let rule = soft_separator_rule(ch).unwrap_or(SplitRule::TotalDivide);
                special = Some((rel_idx, ch, rule));
                break;
            }
        }

        let Some((pos, ch, rule)) = special else {
            out.push(Token {
                text: cur,
                span: TextSpan::new(off, off + cur.len()),
                whitespace: false,
                first: false,
            });
            continue;
        };

        let ch_end = pos + ch.len_utf8();
        let left = &cur[..pos];
        let right = &cur[ch_end..];

        match rule {
            SplitRule::KeepWithRight => {
                if !left.is_empty() {
                    stack.push(Work::Chunk(&cur[pos..], off + pos));
                    stack.push(Work::Chunk(left, off));
                } else if let Some(rel) = cur[ch_end..].find(|c: char| !is_alnum(c)) {
                    let next_pos = ch_end + rel;
                    stack.push(Work::Chunk(&cur[next_pos..], off + next_pos));
                    stack.push(Work::Chunk(&cur[..next_pos], off));
                } else {
                    out.push(Token {
                        text: cur,
                        span: TextSpan::new(off, off + cur.len()),
                        whitespace: false,
                        first: false,
                    });
                }
            }
            SplitRule::TotalDivide => {
                if !right.is_empty() {
                    stack.push(Work::Chunk(right, off + ch_end));
                }
                stack.push(Work::Emit(Token {
                    text: &cur[pos..ch_end],
                    span: TextSpan::new(off + pos, off + ch_end),
                    whitespace: false,
                    first: false,
                }));
                if !left.is_empty() {
                    stack.push(Work::Chunk(left, off));
                }
            }
        }
    }
}

/// Pure-neural grapheme-to-phoneme pipeline backed by a [`ProtophoneModel`].
pub struct NeuralPhonemizer {
    language: Language,
    g2p: ProtophoneModel,
}

impl fmt::Debug for NeuralPhonemizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NeuralPhonemizer")
            .field("language", &self.language)
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl NeuralPhonemizer {
    /// Loads a neural G2P model for `language` from `g2p_path`.
    pub fn load(language: Language, g2p_path: &Path) -> SirenResult<Self> {
        let g2p = ProtophoneModel::load(g2p_path)?;
        Ok(Self { language, g2p })
    }

    /// Constructs a neural phonemizer from an already-loaded [`ProtophoneModel`].
    pub fn from_model(language: Language, g2p: ProtophoneModel) -> Self {
        Self { language, g2p }
    }

    /// Validates a G2P model file header and exact size with minimal memory allocation.
    pub fn validate_file(g2p_path: &Path) -> SirenResult<()> {
        ProtophoneModel::validate_file(g2p_path)
    }

    /// Total heap memory owned by the G2P model in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.g2p.memory_bytes()
    }

    /// Returns the configured language.
    #[inline]
    pub fn language(&self) -> Language {
        self.language
    }

    /// Phonemizes pre-normalized text using this language's own pronunciation model,
    /// tracking exact UTF-8 byte spans into `text`.
    pub fn phonemize_str(&self, text: &str) -> PhonemizedText {
        if text.is_empty() {
            return PhonemizedText {
                phonemes: String::new(),
                words: Vec::new(),
                unknown_symbols: 0,
            };
        }

        let tokens = tokenize_neural(text);
        let mut phonemes = String::with_capacity(text.len() * 2);
        let mut words = Vec::with_capacity(tokens.len());
        let mut unknown_symbols = 0usize;

        for (idx, tok) in tokens.iter().enumerate() {
            let mut chars = tok.text.chars();
            let single_char = match (chars.next(), chars.next()) {
                (Some(c), None) => Some(c),
                _ => None,
            };

            let is_punct = single_char.is_some_and(is_passthrough_punct);
            let is_last = idx + 1 == tokens.len();

            if is_punct {
                if let Some(ch) = single_char {
                    let is_soft_punct = matches!(ch, '.' | '-');
                    if !is_soft_punct || tok.whitespace || is_last {
                        phonemes.push(ch);
                        words.push(PhonemeWord {
                            phonemes: ch.to_string(),
                            span: tok.span,
                        });
                    }
                }
            } else {
                let (prepared, unmapped) = prepare_token(tok.text);
                unknown_symbols += unmapped;
                let ph = if unmapped == 0 {
                    language_word_phoneme_override(self.language, tok.text)
                        .map(str::to_owned)
                        .or_else(|| self.g2p.phonemize_word(&prepared))
                } else {
                    self.g2p.phonemize_word(&prepared)
                };
                if let Some(ph) = ph {
                    if !ph.is_empty() {
                        phonemes.push_str(&ph);
                        words.push(PhonemeWord {
                            phonemes: ph,
                            span: tok.span,
                        });
                    }
                } else if unmapped == 0 {
                    unknown_symbols += 1;
                }
            }

            if tok.whitespace {
                phonemes.push(' ');
            }
        }

        PhonemizedText {
            phonemes,
            words,
            unknown_symbols,
        }
    }

    /// Phonemizes normalized text, mapping every spoken word's [`TextSpan`] back to
    /// the original unnormalized caller input string.
    pub fn phonemize_normalized(&self, norm: &NormalizedText) -> PhonemizedText {
        let mut out = self.phonemize_str(&norm.text);
        for word in &mut out.words {
            word.span = norm.source_span_for(word.span.start, word.span.end);
        }
        out
    }
}

/// Language-specific phoneme overrides for common words where the neural G2P
/// emits a defective pronunciation (e.g. Spanish standalone `"y"` as bare
/// palatal stop `'ɟ'` instead of vowel `"ˈi"`).
#[inline]
fn language_word_phoneme_override(language: Language, raw_token: &str) -> Option<&'static str> {
    match (language, raw_token) {
        (Language::Es, "y" | "Y") => Some("ˈi"),
        _ => None,
    }
}

/// Composes common Latin accents, falls back to ASCII folding for Latin characters
/// absent from the default table, and counts unmapped characters.
fn prepare_token(token: &str) -> (String, usize) {
    let composed = if token.is_ascii() {
        String::new()
    } else {
        compose_common_latin_nfc(token)
    };
    let src = if composed.is_empty() {
        token
    } else {
        composed.as_str()
    };
    let lower = to_lower_cow(src);

    let mut out = String::with_capacity(lower.len());
    let mut unmapped = 0usize;
    for ch in lower.chars() {
        if char_to_token(ch).is_some() {
            out.push(ch);
        } else if let Some(folded) = fold_latin_to_ascii(ch) {
            for fc in folded.chars() {
                if char_to_token(fc).is_some() {
                    out.push(fc);
                } else {
                    unmapped += 1;
                }
            }
        } else if !is_unicode_space(ch) {
            unmapped += 1;
        }
    }
    (out, unmapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_spanish_and_french_rules() {
        let es = tokenize_neural("¿Cómo estás? ¡Muy bien!");
        let texts: Vec<&str> = es.iter().map(|t| t.text).collect();
        assert_eq!(
            texts,
            vec!["¿", "Cómo", "estás", "?", "¡", "Muy", "bien", "!"]
        );
        for tok in &es {
            assert_eq!(tok.span.slice("¿Cómo estás? ¡Muy bien!"), tok.text);
        }

        let fr = tokenize_neural("l'homme aujourd'hui.");
        let fr_texts: Vec<&str> = fr.iter().map(|t| t.text).collect();
        assert_eq!(fr_texts, vec!["l", "'homme", "aujourd", "'hui", "."]);
        assert!(fr[1].whitespace);

        let lead_hyph = tokenize_neural("'foo-bar");
        let lead_texts: Vec<&str> = lead_hyph.iter().map(|t| t.text).collect();
        assert_eq!(lead_texts, vec!["'foo", "-", "bar"]);
        for tok in &lead_hyph {
            assert_eq!(tok.span.slice("'foo-bar"), tok.text);
        }

        let fr_hyph = tokenize_neural("l'auto-école");
        let fr_hyph_texts: Vec<&str> = fr_hyph.iter().map(|t| t.text).collect();
        assert_eq!(fr_hyph_texts, vec!["l", "'auto", "-", "école"]);
        for tok in &fr_hyph {
            assert_eq!(tok.span.slice("l'auto-école"), tok.text);
        }
    }

    #[test]
    fn compose_nfd_latin_accents_and_fold_fallback() {
        let nfd = "cafe\u{0301} nin\u{0303}o pin\u{0303}ata gu\u{0308}ero";
        assert_eq!(compose_common_latin_nfc(nfd), "café niño piñata güero");

        let (prepared, unmapped) = prepare_token("cafe\u{0301}");
        assert_eq!(prepared, "café");
        assert_eq!(unmapped, 0);

        let (folded, unmapped) = prepare_token("łódź");
        assert_eq!(folded, "łódź");
        assert_eq!(unmapped, 0);

        let (extra_latin, unmapped) = prepare_token("việt");
        assert_eq!(extra_latin, "viet");
        assert_eq!(unmapped, 0);

        let (_, unmapped) = prepare_token("αβγ");
        assert_eq!(unmapped, 3);
    }

    #[test]
    fn spanish_word_override_matches_exact_standalone_y_only() {
        assert_eq!(
            language_word_phoneme_override(Language::Es, "y"),
            Some("ˈi")
        );
        assert_eq!(
            language_word_phoneme_override(Language::Es, "Y"),
            Some("ˈi")
        );
        assert_eq!(language_word_phoneme_override(Language::EnUs, "y"), None);
        assert_eq!(language_word_phoneme_override(Language::EnGb, "y"), None);
        for non_match in ["ya", "yo", "muy", "hoy", "ý", "ÿ", "'y", ""] {
            assert_eq!(
                language_word_phoneme_override(Language::Es, non_match),
                None,
                "unexpected override for {non_match:?}"
            );
        }
    }
}
