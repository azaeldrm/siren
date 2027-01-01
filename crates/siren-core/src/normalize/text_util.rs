//! Unicode character classification, scanning, and context helpers over `&[char]`.

/// Punctuation stripped from words around matches.
pub(crate) const PUNCTUATION: &[char] = &[
    '.', ',', ';', ':', '!', '?', '"', '\'', '(', ')', '[', ']', '\u{00AB}', '\u{00BB}',
    '\u{201E}', '\u{201C}', '\u{201D}', '\u{2026}',
];

/// Marks of minutes or feet.
pub(crate) const PRIMES: &[char] = &['\'', '\u{2032}', '\u{2019}', '\u{00B4}'];

/// Marks of seconds or inches.
pub(crate) const DOUBLE_PRIMES: &[char] = &['"', '\u{2033}', '\u{201D}'];

/// Closing quotation marks that may immediately follow an inch mark.
pub(crate) const CLOSING_QUOTES: &[char] = &['"', '\u{201D}', '\u{00BB}'];

/// Dash characters other than ASCII `-`.
pub(crate) const DASHES: &[char] = &['\u{2014}', '\u{2013}', '\u{2012}', '\u{2015}'];

#[inline]
pub(crate) fn is_latin(c: char) -> bool {
    matches!(
        c,
        'A'..='Z'
            | 'a'..='z'
            | '\u{00C0}'..='\u{00D6}'
            | '\u{00D8}'..='\u{00F6}'
            | '\u{00F8}'..='\u{024F}'
    )
}

#[inline]
pub(crate) fn is_alpha(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
pub(crate) fn is_digit(c: char) -> bool {
    c.is_ascii_digit()
}

#[inline]
pub(crate) fn is_alnum(c: char) -> bool {
    is_alpha(c) || is_digit(c)
}

#[inline]
pub(crate) fn is_word(c: char) -> bool {
    is_alnum(c) || c == '_'
}

#[inline]
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace()
}

#[inline]
pub(crate) fn is_lower(c: char) -> bool {
    is_alpha(c) && c.is_lowercase()
}

#[inline]
pub(crate) fn is_upper(c: char) -> bool {
    is_alpha(c) && c.is_uppercase()
}

#[inline]
pub(crate) fn to_lower_char(c: char) -> char {
    if c.is_ascii() {
        c.to_ascii_lowercase()
    } else {
        c.to_lowercase().next().unwrap_or(c)
    }
}

pub(crate) fn to_lower_string(chars: &[char]) -> String {
    let mut s = String::with_capacity(chars.len());
    for &c in chars {
        s.push(to_lower_char(c));
    }
    s
}

pub(crate) fn to_string(chars: &[char]) -> String {
    chars.iter().collect()
}

pub(crate) fn starts_with_str(text: &[char], pos: usize, s: &str) -> bool {
    let Some(mut rest) = text.get(pos..) else {
        return false;
    };
    for expected in s.chars() {
        match rest.first() {
            Some(&ch) if ch == expected => rest = &rest[1..],
            _ => return false,
        }
    }
    true
}

#[inline]
pub(crate) fn contains_char(set: &[char], c: char) -> bool {
    set.contains(&c)
}

#[inline]
pub(crate) fn is_clear_before(text: &[char], pos: usize, also: &[char]) -> bool {
    if pos == 0 {
        return true;
    }
    match text.get(pos - 1) {
        Some(&c) => !is_word(c) && !contains_char(also, c),
        None => true,
    }
}

#[inline]
pub(crate) fn is_clear_after(text: &[char], pos: usize, also: &[char]) -> bool {
    match text.get(pos) {
        Some(&c) => !is_word(c) && !contains_char(also, c),
        None => true,
    }
}

#[inline]
pub(crate) fn is_digit_after(text: &[char], mut pos: usize, marks: &[char]) -> bool {
    if let Some(&c) = text.get(pos)
        && contains_char(marks, c)
    {
        pos += 1;
    }
    matches!(text.get(pos), Some(&c) if is_digit(c))
}

pub(crate) fn is_sentence_end(text: &[char], mut pos: usize, capital: bool) -> bool {
    while let Some(&c) = text.get(pos) {
        if !is_space(c) {
            break;
        }
        pos += 1;
    }
    match text.get(pos) {
        None => true,
        Some(&c) => capital && is_upper(c),
    }
}

pub(crate) fn digits_end(text: &[char], mut pos: usize) -> usize {
    while let Some(&c) = text.get(pos) {
        if !is_digit(c) {
            break;
        }
        pos += 1;
    }
    pos
}

#[inline]
pub(crate) fn skip_space(text: &[char], pos: usize) -> usize {
    if matches!(text.get(pos), Some(&c) if is_space(c)) {
        pos + 1
    } else {
        pos
    }
}

pub(crate) fn strip_punct(word: &[char]) -> &[char] {
    let mut start = 0;
    while start < word.len() && contains_char(PUNCTUATION, word[start]) {
        start += 1;
    }
    let mut end = word.len();
    while end > start && contains_char(PUNCTUATION, word[end - 1]) {
        end -= 1;
    }
    word.get(start..end).unwrap_or(&[])
}

const MAX_WORD_SCAN: usize = 128;

pub(crate) fn last_word(text: &[char]) -> &[char] {
    let mut end = text.len();
    while end > 0 && is_space(text[end - 1]) {
        end -= 1;
    }
    let floor = end.saturating_sub(MAX_WORD_SCAN);
    let mut start = end;
    while start > floor && !is_space(text[start - 1]) {
        start -= 1;
    }
    if start > 0 && !is_space(text[start - 1]) {
        return &[];
    }
    text.get(start..end).unwrap_or(&[])
}

pub(crate) fn first_word(text: &[char]) -> &[char] {
    let mut start = 0usize;
    while start < text.len() && is_space(text[start]) {
        start += 1;
    }
    let limit = text.len().min(start.saturating_add(MAX_WORD_SCAN));
    let mut end = start;
    while end < limit && !is_space(text[end]) {
        end += 1;
    }
    if end < text.len() && !is_space(text[end]) {
        return &[];
    }
    text.get(start..end).unwrap_or(&[])
}

pub(crate) fn last_two_words(text: &[char]) -> Option<(&[char], &[char])> {
    let mut end1 = text.len();
    while end1 > 0 && is_space(text[end1 - 1]) {
        end1 -= 1;
    }
    if end1 == 0 {
        return None;
    }
    let floor1 = end1.saturating_sub(MAX_WORD_SCAN);
    let mut start1 = end1;
    while start1 > floor1 && !is_space(text[start1 - 1]) {
        start1 -= 1;
    }
    if start1 > 0 && !is_space(text[start1 - 1]) {
        return None;
    }
    let mut end2 = start1;
    while end2 > 0 && is_space(text[end2 - 1]) {
        end2 -= 1;
    }
    if end2 == 0 {
        return None;
    }
    let floor2 = end2.saturating_sub(MAX_WORD_SCAN);
    let mut start2 = end2;
    while start2 > floor2 && !is_space(text[start2 - 1]) {
        start2 -= 1;
    }
    if start2 > 0 && !is_space(text[start2 - 1]) {
        return None;
    }
    Some((text.get(start2..end2)?, text.get(start1..end1)?))
}

/// Returns matching keys at `pos` sorted longest-first, along with their char lengths.
pub(crate) fn keys_at<'a>(text: &[char], pos: usize, keys: &[&'a str]) -> Vec<(&'a str, usize)> {
    let mut found = Vec::new();
    for &key in keys {
        if starts_with_str(text, pos, key) {
            found.push((key, key.chars().count()));
        }
    }
    found.sort_by_key(|a| std::cmp::Reverse(a.1));
    found
}

/// Joins non-empty parts with `sep`.
pub(crate) fn join_non_empty(parts: &[String], sep: &str) -> String {
    let mut out = String::new();
    for part in parts {
        if part.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push_str(sep);
        }
        out.push_str(part);
    }
    out
}

/// Context around a char span `[begin, end)` inside a slice.
#[derive(Clone, Copy)]
pub(crate) struct Context<'a> {
    pub text: &'a [char],
    pub begin: usize,
    pub end: usize,
}

impl<'a> Context<'a> {
    #[inline]
    pub fn new(text: &'a [char], begin: usize, end: usize) -> Self {
        Self { text, begin, end }
    }

    #[inline]
    pub fn head(&self) -> &'a [char] {
        self.text.get(..self.begin).unwrap_or(&[])
    }

    #[inline]
    pub fn tail(&self) -> &'a [char] {
        self.text.get(self.end..).unwrap_or(&[])
    }

    #[inline]
    pub fn span_chars(&self) -> &'a [char] {
        self.text.get(self.begin..self.end).unwrap_or(&[])
    }

    /// Returns the k-th word before the span, lowercased and stripped of surrounding punctuation.
    pub fn before(&self, mut k: usize) -> String {
        let head = self.head();
        let mut end = head.len();
        while k > 0 {
            while end > 0 && is_space(head[end - 1]) {
                end -= 1;
            }
            if end == 0 {
                return String::new();
            }
            let floor = end.saturating_sub(MAX_WORD_SCAN);
            let mut begin = end;
            while begin > floor && !is_space(head[begin - 1]) {
                begin -= 1;
            }
            if begin > 0 && !is_space(head[begin - 1]) {
                return String::new();
            }
            if k == 1 {
                return to_lower_string(strip_punct(head.get(begin..end).unwrap_or(&[])));
            }
            end = begin;
            k -= 1;
        }
        String::new()
    }

    /// Returns the k-th word after the span, preserving case, stripped of surrounding punctuation.
    /// Returns empty if punctuation directly follows the span.
    pub fn after(&self, mut k: usize) -> String {
        let tail = self.tail();
        if let Some(&first) = tail.first()
            && contains_char(PUNCTUATION, first)
        {
            return String::new();
        }
        let mut begin = 0usize;
        while k > 0 {
            while begin < tail.len() && is_space(tail[begin]) {
                begin += 1;
            }
            if begin == tail.len() {
                return String::new();
            }
            let limit = tail.len().min(begin.saturating_add(MAX_WORD_SCAN));
            let mut end = begin;
            while end < limit && !is_space(tail[end]) {
                end += 1;
            }
            if end < tail.len() && !is_space(tail[end]) {
                return String::new();
            }
            if k == 1 {
                return to_string(strip_punct(tail.get(begin..end).unwrap_or(&[])));
            }
            begin = end;
            k -= 1;
        }
        String::new()
    }
}

pub(crate) fn before_number(ctx: &Context<'_>) -> bool {
    let tail = ctx.tail();
    is_digit_after(tail, skip_space(tail, 0), &[])
}

pub(crate) fn before_name(ctx: &Context<'_>) -> bool {
    let word = ctx.after(1);
    matches!(word.chars().next(), Some(c) if is_upper(c))
}

pub(crate) fn before_value(ctx: &Context<'_>) -> bool {
    let head = ctx.head();
    let tail = ctx.tail();
    if let Some(&last) = head.last()
        && (is_digit(last) || last == '-' || last == '=')
    {
        return false;
    }
    let mut back = head.len();
    while back > 0 && !is_space(head[back - 1]) {
        if head[back - 1] == '<' {
            return false;
        }
        back -= 1;
    }

    let span = ctx.span_chars();
    let is_gt_or_tilde = span == ['>'] || span == ['~'];
    let mut i = 0usize;
    if let Some(&c) = tail.get(i)
        && is_space(c)
    {
        if let Some(&prev) = head.last()
            && is_space(prev)
            && is_gt_or_tilde
        {
            return false;
        }
        i += 1;
    }
    if let Some(&c) = tail.get(i)
        && matches!(c, '$' | '\u{20AC}' | '\u{00A3}')
    {
        i += 1;
    }
    let number = i;
    while let Some(&c) = tail.get(i) {
        let is_sep = i > number
            && matches!(c, '.' | ',')
            && matches!(tail.get(i + 1), Some(&n) if is_digit(n));
        if is_digit(c) || is_sep {
            i += 1;
        } else {
            break;
        }
    }
    let closed = matches!(tail.get(i), Some('>'));
    let is_lt = span == ['<'];
    let heart = is_lt && number == 0 && tail.get(number..i) == Some(&['3'][..]);
    i > number && !closed && !heart
}
