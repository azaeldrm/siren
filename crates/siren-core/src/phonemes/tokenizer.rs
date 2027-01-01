//! English word/punctuation tokenizer mirroring Phonemis's split rules,
//! with exact UTF-8 byte spans into the input slice.

use crate::sentences::TextSpan;
use std::borrow::Cow;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SplitRule {
    KeepWithRight,
    TotalDivide,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Token<'a> {
    pub text: &'a str,
    pub span: TextSpan,
    pub whitespace: bool,
    pub first: bool,
}

#[inline]
pub(crate) fn is_unicode_space(c: char) -> bool {
    c.is_ascii_whitespace()
        || matches!(
            c,
            '\u{0085}' | '\u{00A0}' | '\u{1680}' | '\u{2000}'
                ..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}' | '\u{205F}' | '\u{3000}'
        )
}

#[inline]
pub(crate) fn is_alpha(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
pub(crate) fn is_alnum(c: char) -> bool {
    c.is_alphabetic() || c.is_ascii_digit()
}

#[inline]
pub(crate) fn is_latin_letter(c: char) -> bool {
    matches!(
        c,
        'A'..='Z'
            | 'a'..='z'
            | '\u{00C0}'..='\u{00D6}'
            | '\u{00D8}'..='\u{00F6}'
            | '\u{00F8}'..='\u{024F}'
            | '\u{1E00}'..='\u{1EFF}'
    )
}

#[inline]
pub(crate) fn is_all_lower(s: &str) -> bool {
    s.chars().all(|c| c.is_alphabetic() && c.is_lowercase())
}

#[inline]
pub(crate) fn is_all_upper(s: &str) -> bool {
    s.chars().all(|c| c.is_alphabetic() && c.is_uppercase())
}

#[inline]
pub(crate) fn to_lower_cow(s: &str) -> Cow<'_, str> {
    if s.bytes().all(|b| !b.is_ascii_uppercase() && b < 0x80) {
        Cow::Borrowed(s)
    } else if s.is_ascii() {
        Cow::Owned(s.to_ascii_lowercase())
    } else {
        Cow::Owned(s.to_lowercase())
    }
}

#[inline]
fn soft_separator_rule(c: char) -> Option<SplitRule> {
    match c {
        '\'' => Some(SplitRule::KeepWithRight),
        '-' | '.' | ':' => Some(SplitRule::TotalDivide),
        _ => None,
    }
}

#[inline]
pub(crate) fn is_hard_separator(c: char) -> bool {
    !is_alnum(c) && !is_unicode_space(c) && soft_separator_rule(c).is_none()
}

#[inline]
pub(crate) fn is_eos_char(c: char) -> bool {
    matches!(c, '.' | '?' | '!' | ';' | '…' | '|' | '।' | '॥' | '¿' | '¡')
}

/// Sorted lowercase exception words kept intact during chunk splitting.
const EXCEPTIONS_LOWER: &[&str] = &[
    "'bout",
    "'d",
    "'em",
    "'ll",
    "'m",
    "'re",
    "'s",
    "'ve",
    "aren't",
    "can't",
    "couldn't",
    "didn't",
    "doesn't",
    "don't",
    "goin'",
    "hadn't",
    "hasn't",
    "haven't",
    "he'd",
    "he'll",
    "he's",
    "here's",
    "how's",
    "i'd",
    "i'll",
    "i'm",
    "i've",
    "isn't",
    "it'd",
    "it'll",
    "it's",
    "let's",
    "ma'am",
    "mr.",
    "mrs.",
    "mustn't",
    "n't",
    "nothin'",
    "o'clock",
    "o'er",
    "shan't",
    "she'd",
    "she'll",
    "she's",
    "shouldn't",
    "somethin'",
    "that's",
    "there's",
    "they'd",
    "they'll",
    "they're",
    "they've",
    "wasn't",
    "we'd",
    "we'll",
    "we're",
    "we've",
    "weren't",
    "what's",
    "where's",
    "who's",
    "won't",
    "wouldn't",
    "y'all",
    "y'know",
    "you'd",
    "you'll",
    "you're",
    "you've",
];

#[inline]
fn is_exception(chunk: &str) -> bool {
    if !chunk.is_ascii() || chunk.len() > 16 {
        return false;
    }
    let mut buf = [0u8; 16];
    let bytes = chunk.as_bytes();
    for (dst, &b) in buf.iter_mut().zip(bytes.iter()) {
        *dst = b.to_ascii_lowercase();
    }
    let lower = match std::str::from_utf8(&buf[..bytes.len()]) {
        Ok(s) => s,
        Err(_) => return false,
    };
    EXCEPTIONS_LOWER.binary_search(&lower).is_ok()
}

pub(crate) fn tokenize(input: &str) -> Vec<Token<'_>> {
    let mut tokens: Vec<Token<'_>> = Vec::with_capacity(input.len() / 5 + 1);
    let mut word_start: Option<usize> = None;

    for (byte_idx, ch) in input.char_indices() {
        if is_unicode_space(ch) {
            if let Some(start) = word_start.take() {
                let slice = &input[start..byte_idx];
                process_phrase(slice, start, &mut tokens);
                if let Some(last) = tokens.last_mut() {
                    last.whitespace = true;
                }
            }
        } else if word_start.is_none() {
            word_start = Some(byte_idx);
        }
    }

    if let Some(start) = word_start {
        let slice = &input[start..];
        process_phrase(slice, start, &mut tokens);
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

        if is_exception(cur) {
            out.push(Token {
                text: cur,
                span: TextSpan::new(off, off + cur.len()),
                whitespace: false,
                first: false,
            });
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
                } else if let Some(dot_pos) = cur.find('.') {
                    stack.push(Work::Chunk(&cur[dot_pos..], off + dot_pos));
                    stack.push(Work::Chunk(&cur[..dot_pos], off));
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
