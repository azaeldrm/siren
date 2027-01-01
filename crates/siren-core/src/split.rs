//! Iterative text splitting with clause, word, and character boundary priority.

use crate::sentences::TextSpan;

/// A pair of trimmed, non-overlapping spans returned by [`split_text_once`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitPair {
    pub first: TextSpan,
    pub second: TextSpan,
}

#[inline]
const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C)
}

fn trim_span(bytes: &[u8], mut start: usize, mut end: usize) -> TextSpan {
    while start < end && is_ascii_ws(bytes[start]) {
        start += 1;
    }
    while end > start && is_ascii_ws(bytes[end - 1]) {
        end -= 1;
    }
    TextSpan::new(start, end)
}

#[derive(Clone, Copy)]
struct BestCandidate {
    first: TextSpan,
    second: TextSpan,
    score: usize,
}

impl BestCandidate {
    fn consider(
        slot: &mut Option<Self>,
        text: &str,
        base_start: usize,
        base_end: usize,
        first_end_raw: usize,
        second_start_raw: usize,
        first_char_end: usize,
        second_char_start: usize,
        total_chars: usize,
    ) {
        let bytes = text.as_bytes();
        let mut fe = first_end_raw;
        while fe > base_start && is_ascii_ws(bytes[fe - 1]) {
            fe -= 1;
        }
        let mut ss = second_start_raw;
        while ss < base_end && is_ascii_ws(bytes[ss]) {
            ss += 1;
        }

        if fe <= base_start || ss >= base_end || fe > ss {
            return;
        }
        if !text.is_char_boundary(fe) || !text.is_char_boundary(ss) {
            return;
        }

        // Trimmed bytes are ASCII whitespace, so 1 byte equals 1 char.
        let first_chars = first_char_end - (first_end_raw - fe);
        let second_chars = total_chars - second_char_start - (ss - second_start_raw);
        let score = first_chars.abs_diff(second_chars);

        let should_replace = match slot {
            None => true,
            Some(prev) => score < prev.score,
        };
        if should_replace {
            *slot = Some(Self {
                first: TextSpan::new(base_start, fe),
                second: TextSpan::new(ss, base_end),
                score,
            });
        }
    }

    fn into_pair_checked(self, base_len: usize) -> Option<SplitPair> {
        if self.first.is_empty()
            || self.second.is_empty()
            || self.first.len() >= base_len
            || self.second.len() >= base_len
            || self.first.end > self.second.start
        {
            return None;
        }
        Some(SplitPair {
            first: self.first,
            second: self.second,
        })
    }
}

/// Splits `text` once into two balanced, trimmed spans using clause, word, then character priority.
///
/// Returns `None` if `text` is empty, whitespace-only, or contains at most one character after trimming.
pub fn split_text_once(text: &str) -> Option<SplitPair> {
    let bytes = text.as_bytes();
    let trimmed = trim_span(bytes, 0, bytes.len());
    if trimmed.is_empty() {
        return None;
    }

    let base_start = trimmed.start;
    let base_end = trimmed.end;
    let base_len = trimmed.len();
    let total_chars = text[base_start..base_end].chars().count();
    if total_chars <= 1 {
        return None;
    }

    let mut clause_best: Option<BestCandidate> = None;
    let mut word_best: Option<BestCandidate> = None;
    let mut char_best: Option<BestCandidate> = None;

    let mut pos = base_start;
    let mut ch_idx = 0usize;

    while let Some(ch) = text[pos..base_end].chars().next() {
        let step_len = ch.len_utf8();
        let next = pos + step_len;

        // Tier 1: clause breaks.
        if matches!(
            ch,
            ';' | ':' | ',' | '\u{FF0C}' | '\u{FF1B}' | '\u{FF1A}' | '\u{3001}'
        ) {
            BestCandidate::consider(
                &mut clause_best,
                text,
                base_start,
                base_end,
                next,
                next,
                ch_idx + 1,
                ch_idx + 1,
                total_chars,
            );
        } else if matches!(ch, '\u{2014}' | '\u{2013}') {
            // Em-dash (U+2014) or en-dash (U+2013): exclude separator from both halves.
            BestCandidate::consider(
                &mut clause_best,
                text,
                base_start,
                base_end,
                pos,
                next,
                ch_idx,
                ch_idx + 1,
                total_chars,
            );
        } else if ch == '-' {
            if next < base_end
                && bytes[next] == b'-'
                && (pos == base_start || bytes[pos - 1] != b'-')
            {
                // Double (or longer) hyphen run: "--", "---", ...
                let mut dash_end = next;
                let mut dash_chars = 1usize;
                while dash_end < base_end && bytes[dash_end] == b'-' {
                    dash_end += 1;
                    dash_chars += 1;
                }
                BestCandidate::consider(
                    &mut clause_best,
                    text,
                    base_start,
                    base_end,
                    pos,
                    dash_end,
                    ch_idx,
                    ch_idx + dash_chars,
                    total_chars,
                );
            } else if pos > base_start
                && is_ascii_ws(bytes[pos - 1])
                && next < base_end
                && is_ascii_ws(bytes[next])
            {
                // Spaced hyphen: " - ".
                BestCandidate::consider(
                    &mut clause_best,
                    text,
                    base_start,
                    base_end,
                    pos,
                    next,
                    ch_idx,
                    ch_idx + 1,
                    total_chars,
                );
            }
        }

        // Tier 2: word break (contiguous ASCII whitespace run).
        if step_len == 1 && is_ascii_ws(bytes[pos]) {
            let mut ws_end = next;
            let mut ws_chars = 1usize;
            while ws_end < base_end && is_ascii_ws(bytes[ws_end]) {
                ws_end += 1;
                ws_chars += 1;
            }
            BestCandidate::consider(
                &mut word_best,
                text,
                base_start,
                base_end,
                pos,
                ws_end,
                ch_idx,
                ch_idx + ws_chars,
                total_chars,
            );
            pos = ws_end;
            ch_idx += ws_chars;
            continue;
        }

        // Tier 3: UTF-8 char boundary strictly inside the trimmed span.
        if next < base_end {
            BestCandidate::consider(
                &mut char_best,
                text,
                base_start,
                base_end,
                next,
                next,
                ch_idx + 1,
                ch_idx + 1,
                total_chars,
            );
        }

        pos = next;
        ch_idx += 1;
    }

    if let Some(candidate) = clause_best
        && let Some(pair) = candidate.into_pair_checked(base_len)
    {
        return Some(pair);
    }
    if let Some(candidate) = word_best
        && let Some(pair) = candidate.into_pair_checked(base_len)
    {
        return Some(pair);
    }
    char_best.and_then(|candidate| candidate.into_pair_checked(base_len))
}

/// Splits `text` into trimmed spans of at most `max_chars` Unicode scalar values.
///
/// Treats `max_chars == 0` as `1`.
pub fn split_text(text: &str, max_chars: usize) -> Vec<TextSpan> {
    let limit = max_chars.max(1);
    split_text_by(text, |piece| piece.chars().count() <= limit)
}

/// Iteratively splits `text` until every emitted span satisfies `fits`, or cannot be split further.
///
/// Uses an explicit stack so deeply nested splits cannot overflow the call stack.
pub fn split_text_by<F>(text: &str, mut fits: F) -> Vec<TextSpan>
where
    F: FnMut(&str) -> bool,
{
    let mut result = Vec::new();
    let root = trim_span(text.as_bytes(), 0, text.len());
    if root.is_empty() {
        return result;
    }

    let mut stack = vec![root];
    while let Some(cur) = stack.pop() {
        let piece = cur.slice(text);
        if fits(piece) {
            result.push(cur);
            continue;
        }

        let Some(pair) = split_text_once(piece) else {
            result.push(cur);
            continue;
        };

        let left = TextSpan::new(cur.start + pair.first.start, cur.start + pair.first.end);
        let right = TextSpan::new(cur.start + pair.second.start, cur.start + pair.second.end);
        if left.is_empty()
            || right.is_empty()
            || left.len() >= cur.len()
            || right.len() >= cur.len()
        {
            result.push(cur);
            continue;
        }

        // Push right first so left is emitted first (preserves document order).
        stack.push(right);
        stack.push(left);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_valid_spans(text: &str, spans: &[TextSpan]) {
        for (idx, &sp) in spans.iter().enumerate() {
            assert!(sp.start < sp.end, "span must be non-empty: {sp:?}");
            assert!(sp.end <= text.len(), "span out of bounds: {sp:?}");
            assert!(
                text.is_char_boundary(sp.start),
                "bad start boundary: {sp:?}"
            );
            assert!(text.is_char_boundary(sp.end), "bad end boundary: {sp:?}");
            if idx > 0 {
                assert!(
                    spans[idx - 1].end <= sp.start,
                    "overlapping or unordered spans: {:?} vs {sp:?}",
                    spans[idx - 1]
                );
            }
        }
    }

    fn concat_spans(text: &str, spans: &[TextSpan]) -> String {
        let mut out = String::new();
        for &sp in spans {
            out.push_str(sp.slice(text));
        }
        out
    }

    #[test]
    fn split_clause_priority_nearest_middle() {
        let cases = [
            ("alpha, beta, gamma; delta", "alpha, beta,", "gamma; delta"),
            ("one two three; four five", "one two three;", "four five"),
            ("heading: body text here", "heading:", "body text here"),
            ("alpha \u{2014} beta", "alpha", "beta"),
            ("alpha\u{2013}beta", "alpha", "beta"),
            ("alpha--beta", "alpha", "beta"),
            ("alpha---beta", "alpha", "beta"),
            ("a - b - c - d", "a - b", "c - d"),
            // Hyphenated words without spaces must not be treated as clause breaks.
            ("well-known fact", "well-known", "fact"),
        ];

        for (input, want_first, want_second) in cases {
            let pair = split_text_once(input).expect("expected split pair");
            assert_eq!(pair.first.slice(input), want_first, "input: {input:?}");
            assert_eq!(pair.second.slice(input), want_second, "input: {input:?}");
            assert!(pair.first.end <= pair.second.start);
        }
    }

    #[test]
    fn split_word_break_fallback_nearest_middle() {
        let text = "one two three four five";
        let pair = split_text_once(text).expect("expected split pair");
        assert_eq!(pair.first.slice(text), "one two three");
        assert_eq!(pair.second.slice(text), "four five");
    }

    #[test]
    fn split_character_break_fallback_single_long_word() {
        let text = "supercalifragilistic";
        let pair = split_text_once(text).expect("expected split pair");
        assert_eq!(pair.first.slice(text), "supercalif");
        assert_eq!(pair.second.slice(text), "ragilistic");
    }

    #[test]
    fn split_ten_thousand_letter_word_terminates_cleanly() {
        let word = "a".repeat(10_000);
        let max_chars = 64;
        let spans = split_text(&word, max_chars);
        assert!(!spans.is_empty());
        check_valid_spans(&word, &spans);
        for &sp in &spans {
            assert!(sp.slice(&word).chars().count() <= max_chars);
        }
        assert_eq!(concat_spans(&word, &spans), word);
    }

    #[test]
    fn split_multibyte_accents_and_emoji_preserve_boundaries() {
        let emojis = "\u{1F600}".repeat(200);
        let espans = split_text(&emojis, 7);
        assert!(!espans.is_empty());
        check_valid_spans(&emojis, &espans);
        for &sp in &espans {
            assert!(sp.slice(&emojis).chars().count() <= 7);
        }
        assert_eq!(concat_spans(&emojis, &espans), emojis);

        let accented = "Caf\u{00E9}R\u{00E9}sum\u{00E9}sNa\u{00EF}vet\u{00E9}";
        let aspans = split_text(accented, 5);
        assert!(!aspans.is_empty());
        check_valid_spans(accented, &aspans);
        for &sp in &aspans {
            assert!(sp.slice(accented).chars().count() <= 5);
        }
        assert_eq!(concat_spans(accented, &aspans), accented);
    }

    #[test]
    fn split_by_byte_limit_and_always_false_terminate() {
        let text = "short, a bit longer; tiny";
        let spans = split_text_by(text, |piece| piece.len() <= 10);
        check_valid_spans(text, &spans);
        for &sp in &spans {
            assert!(sp.len() <= 10);
        }

        let multi = "a \u{1F600} b caf\u{00E9}";
        let single_chars = split_text_by(multi, |_| false);
        check_valid_spans(multi, &single_chars);
        assert_eq!(single_chars.len(), 7);
        for &sp in &single_chars {
            assert_eq!(sp.slice(multi).chars().count(), 1);
        }
        assert_eq!(concat_spans(multi, &single_chars), "a\u{1F600}bcaf\u{00E9}");
    }

    #[test]
    fn split_empty_whitespace_single_char_and_zero_max() {
        assert!(split_text("", 10).is_empty());
        assert!(split_text("   \t\n  ", 10).is_empty());
        assert_eq!(split_text_once(""), None);
        assert_eq!(split_text_once("   "), None);
        assert_eq!(split_text_once("  x  "), None);
        assert_eq!(split_text_once("\u{1F600}"), None);

        let text = "a\u{1F600}b";
        let spans = split_text(text, 0);
        check_valid_spans(text, &spans);
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].slice(text), "a");
        assert_eq!(spans[1].slice(text), "\u{1F600}");
        assert_eq!(spans[2].slice(text), "b");

        // All-dash and leading-dash strings must still fall back to character splits.
        let dashes = split_text("------", 2);
        check_valid_spans("------", &dashes);
        assert_eq!(dashes.len(), 4);
        for &sp in &dashes {
            assert!(sp.slice("------").chars().count() <= 2);
        }
        assert_eq!(concat_spans("------", &dashes), "------");

        let leading_dash = split_text_once("---a").expect("leading dash must split");
        assert_eq!(leading_dash.first.slice("---a"), "--");
        assert_eq!(leading_dash.second.slice("---a"), "-a");
    }
}
