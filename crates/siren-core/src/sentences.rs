//! Sentence boundary segmentation over UTF-8 text slices.

/// A byte range `[start, end)` referencing a valid UTF-8 slice of a source string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSpan {
    pub start: usize,
    pub end: usize,
}

impl TextSpan {
    /// Creates a new span covering byte range `[start, end)`.
    pub const fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }

    /// Returns the length of this span in bytes.
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Returns `true` if this span contains zero bytes.
    pub const fn is_empty(self) -> bool {
        self.end <= self.start
    }

    /// Returns the substring of `text` covered by this span.
    pub fn slice(self, text: &str) -> &str {
        &text[self.start..self.end]
    }
}

const ABBREVIATIONS: &[&[u8]] = &[
    b"mr.", b"mrs.", b"ms.", b"mx.", b"dr.", b"prof.", b"sr.", b"jr.", b"st.", b"vs.", b"etc.",
    b"e.g.", b"i.e.", b"fig.", b"no.", b"inc.", b"ltd.", b"corp.", b"co.", b"dept.", b"est.",
    b"vol.", b"jan.", b"feb.", b"mar.", b"apr.", b"jun.", b"jul.", b"aug.", b"sep.", b"sept.",
    b"oct.", b"nov.", b"dec.", b"mon.", b"tue.", b"wed.", b"thu.", b"fri.", b"sat.", b"sun.",
    b"a.m.", b"p.m.", b"u.s.", b"u.k.", b"u.n.", b"e.u.", b"ph.d.", b"m.d.", b"b.a.", b"m.a.",
    b"d.c.", b"ave.", b"blvd.", b"rd.", b"ln.", b"mt.", b"ft.", b"gen.", b"col.", b"lt.", b"sgt.",
    b"capt.", b"rev.", b"hon.", b"sen.", b"rep.", b"gov.",
];

const SPANISH_ABBREVIATIONS: &[&str] = &[
    "sr.", "sra.", "srta.", "dr.", "dra.", "prof.", "ing.", "lic.", "ud.", "uds.", "dña.", "av.",
    "avda.", "pág.", "núm.", "art.", "tel.", "ext.", "aprox.", "pza.", "esq.", "calz.", "col.",
    "pp.", "a.c.", "d.c.", "ee.uu.", "n.º", "n.°",
];

const SPANISH_DIGIT_GATED_ABBREVS: &[&str] = &[
    "no.", "p.", "km.", "ene.", "feb.", "mar.", "abr.", "may.", "jun.", "jul.", "ago.", "sep.",
    "sept.", "oct.", "nov.", "dic.", "lun.", "mié.", "miér.", "jue.", "vie.", "vier.", "sáb.",
    "dom.",
];

#[inline]
const fn is_newline_char(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}

#[inline]
fn is_horizontal_ws_char(ch: char) -> bool {
    ch.is_whitespace() && !is_newline_char(ch)
}

#[inline]
const fn is_script_terminal_char(ch: char) -> bool {
    matches!(ch, '\u{3002}' | '\u{FF01}' | '\u{FF1F}')
}

#[inline]
const fn is_terminal_char(ch: char) -> bool {
    matches!(ch, '.' | '!' | '?' | '\u{2026}') || is_script_terminal_char(ch)
}

#[inline]
const fn is_closing_quote(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '\u{201D}' | '\u{2019}' | '\u{00BB}')
}

#[inline]
const fn is_closing_punct(ch: char) -> bool {
    is_closing_quote(ch)
        || matches!(
            ch,
            ')' | ']' | '}' | '\u{300D}' | '\u{300F}' | '\u{FF09}' | '\u{300B}' | '\u{3011}'
        )
}

#[inline]
const fn is_opening_punct(ch: char) -> bool {
    matches!(
        ch,
        '"' | '\''
            | '\u{201C}'
            | '\u{2018}'
            | '\u{00AB}'
            | '\u{00BF}'
            | '\u{00A1}'
            | '\u{300C}'
            | '\u{300E}'
            | '\u{FF08}'
            | '\u{300A}'
            | '\u{3010}'
            | '('
            | '['
            | '{'
    )
}

fn is_dotted_acronym(token: &[u8]) -> bool {
    if token.len() < 4 || !token.len().is_multiple_of(2) {
        return false;
    }
    token
        .as_chunks::<2>()
        .0
        .iter()
        .all(|pair| pair[0].is_ascii_alphabetic() && pair[1] == b'.')
}

fn is_spanish_tag(language: &str) -> bool {
    let trimmed = language.trim();
    trimmed.eq_ignore_ascii_case("es")
        || trimmed
            .get(..3)
            .is_some_and(|p| p.eq_ignore_ascii_case("es-") || p.eq_ignore_ascii_case("es_"))
}

#[inline]
fn is_spanish_abbrev_word_char(ch: char) -> bool {
    ch.is_alphabetic() || ch == '.' || ch == '\u{00BA}' || ch == '\u{00B0}'
}

fn spanish_token_ending_at(text: &str, term_end: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if term_end == 0 || bytes[term_end - 1] != b'.' {
        return None;
    }
    let term_start = term_end - 1;
    let mut tok_start = term_start;
    for (rel, ch) in text[..term_start].char_indices().rev() {
        if is_spanish_abbrev_word_char(ch) {
            tok_start = rel;
        } else {
            break;
        }
    }
    if tok_start == term_start {
        return None;
    }
    if tok_start > 0 && bytes[tok_start - 1].is_ascii_digit() {
        return None;
    }
    Some(&text[tok_start..term_end])
}

fn spanish_token_starting_at(text: &str, start: usize) -> Option<&str> {
    let rest = &text[start..];
    let mut end = 0usize;
    let mut has_alpha = false;
    let mut has_dot = false;
    for (rel, ch) in rest.char_indices() {
        if ch == '.' {
            if !has_alpha {
                return None;
            }
            end = rel + ch.len_utf8();
            has_dot = true;
            if let Some(next_ch) = rest[end..].chars().next()
                && (next_ch == '\u{00BA}' || next_ch == '\u{00B0}')
            {
                end += next_ch.len_utf8();
            }
            break;
        } else if ch.is_alphabetic() {
            has_alpha = true;
            end = rel + ch.len_utf8();
        } else {
            break;
        }
    }
    if has_alpha && has_dot {
        Some(&rest[..end])
    } else {
        None
    }
}

fn spanish_prev_token_before(text: &str, tok_start: usize) -> Option<&str> {
    let mut prev_end = tok_start;
    let mut saw_ws = false;
    for (rel, ch) in text[..tok_start].char_indices().rev() {
        if is_horizontal_ws_char(ch) {
            saw_ws = true;
            prev_end = rel;
        } else {
            break;
        }
    }
    if !saw_ws || prev_end == 0 {
        return None;
    }
    let mut prev_start = prev_end;
    for (rel, ch) in text[..prev_end].char_indices().rev() {
        if is_spanish_abbrev_word_char(ch) {
            prev_start = rel;
        } else {
            break;
        }
    }
    if prev_start == prev_end {
        return None;
    }
    Some(&text[prev_start..prev_end])
}

fn is_spanish_sentence_start_after(text: &str, next_non_ws: usize) -> bool {
    let Some(next_ch) = text[next_non_ws..].chars().next() else {
        return false;
    };
    if next_ch.is_uppercase() || matches!(next_ch, '\u{00BF}' | '\u{00A1}') {
        return true;
    }
    if is_opening_punct(next_ch)
        && let Some(inner_ch) = text[next_non_ws + next_ch.len_utf8()..].chars().next()
    {
        return inner_ch.is_uppercase() || matches!(inner_ch, '\u{00BF}' | '\u{00A1}');
    }
    false
}

/// Evaluates whether a single period in Spanish mode should split.
/// Returns `Some(true)` to force a split, `Some(false)` to suppress splitting,
/// or `None` to fall back to default rules.
fn spanish_period_split_override(
    text: &str,
    term_end: usize,
    next_non_ws: usize,
    has_ws_after: bool,
    no_ws_bare: bool,
    next_is_lower: bool,
) -> Option<bool> {
    if no_ws_bare {
        return Some(false);
    }
    let token = spanish_token_ending_at(text, term_end)?;
    let tok_start = term_end - token.len();
    let lower = token.to_lowercase();

    // First token of a multi-token spaced Spanish abbreviation (never split between parts).
    if has_ws_after && let Some(next_tok) = spanish_token_starting_at(text, next_non_ws) {
        let next_lower = next_tok.to_lowercase();
        let is_spaced_pair = (lower == "a." && matches!(next_lower.as_str(), "m." | "c." | "e."))
            || (lower == "p." && next_lower == "m.")
            || (lower == "d." && next_lower == "c.")
            || (lower == "e." && next_lower == "c.")
            || (lower == "ee." && next_lower == "uu.");
        if is_spaced_pair {
            return Some(false);
        }
    }

    // Closing token of a multi-token spaced Spanish abbreviation:
    // suppress before continuation/lowercase/punctuation; split before uppercase / ¿ / ¡.
    if let Some(prev_tok) = spanish_prev_token_before(text, tok_start) {
        let prev_lower = prev_tok.to_lowercase();
        let is_spaced_close = (lower == "m." && matches!(prev_lower.as_str(), "a." | "p."))
            || (lower == "c." && matches!(prev_lower.as_str(), "a." | "d." | "e."))
            || (lower == "uu." && prev_lower == "ee.")
            || (lower == "b." && matches!(prev_lower.as_str(), "c.º" | "c.°"));
        if is_spaced_close {
            return Some(has_ws_after && is_spanish_sentence_start_after(text, next_non_ws));
        }
    }

    if is_dotted_acronym(token.as_bytes()) || SPANISH_ABBREVIATIONS.contains(&lower.as_str()) {
        return Some(false);
    }

    let next_ch = text[next_non_ws..].chars().next();

    if lower == "etc." || matches!(lower.as_str(), "hrs." | "hs.") {
        return Some(!(has_ws_after && next_is_lower));
    }

    if token == "Da." {
        return Some(!(has_ws_after && next_ch.is_some_and(char::is_uppercase)));
    }

    if SPANISH_DIGIT_GATED_ABBREVS.contains(&lower.as_str()) {
        return Some(!(has_ws_after && next_ch.is_some_and(|c| c.is_ascii_digit())));
    }

    None
}

fn is_abbreviation_before(bytes: &[u8], term_start: usize, term_end: usize) -> bool {
    if term_start == 0 || term_end <= term_start || bytes[term_start] != b'.' {
        return false;
    }

    let mut tok_start = term_start;
    while tok_start > 0 {
        let prev = bytes[tok_start - 1];
        if prev.is_ascii_alphabetic() || prev == b'.' {
            tok_start -= 1;
        } else {
            break;
        }
    }
    if tok_start == term_start {
        return false;
    }
    // Exclude numeric prefixes like "3.14." or "v0.1." from matching an abbreviation suffix.
    if tok_start > 0 && bytes[tok_start - 1].is_ascii_digit() {
        return false;
    }

    let token = &bytes[tok_start..term_end];
    ABBREVIATIONS
        .iter()
        .any(|abbrev| token.eq_ignore_ascii_case(abbrev))
        || is_dotted_acronym(token)
}

fn is_initial_before(text: &str, term_start: usize, next_non_ws: usize) -> bool {
    let bytes = text.as_bytes();
    if term_start == 0 || bytes[term_start] != b'.' {
        return false;
    }
    if !bytes[term_start - 1].is_ascii_uppercase() {
        return false;
    }
    if term_start >= 2
        && let Some(prev_ch) = text[..term_start - 1].chars().next_back()
        && (prev_ch.is_alphanumeric() || prev_ch == '.')
    {
        return false;
    }
    match text[next_non_ws..].chars().next() {
        Some(next_ch) => next_ch.is_uppercase() || next_ch.is_lowercase(),
        None => false,
    }
}

fn is_url_or_code_token_around(
    text: &str,
    sent_start: usize,
    term_start: usize,
    next_non_ws: usize,
) -> bool {
    // Find the whitespace-delimited token enclosing `term_start..next_non_ws`.
    let mut tok_start = term_start;
    for (rel, ch) in text[sent_start..term_start].char_indices().rev() {
        if ch.is_whitespace() {
            tok_start = sent_start + rel + ch.len_utf8();
            break;
        }
        tok_start = sent_start;
    }
    let mut tok_end = next_non_ws;
    for (rel, ch) in text[next_non_ws..].char_indices() {
        if ch.is_whitespace() {
            break;
        }
        tok_end = next_non_ws + rel + ch.len_utf8();
    }
    let tok = &text[tok_start..tok_end];
    tok.contains("://") || tok.contains('=') || tok.contains('/')
}

fn emit_trimmed(out: &mut Vec<TextSpan>, text: &str, mut start: usize, mut end: usize) {
    while start < end
        && let Some(ch) = text[start..end].chars().next()
        && ch.is_whitespace()
    {
        start += ch.len_utf8();
    }
    while end > start
        && let Some(ch) = text[start..end].chars().next_back()
        && ch.is_whitespace()
    {
        end -= ch.len_utf8();
    }
    if start < end {
        out.push(TextSpan::new(start, end));
    }
}

/// Splits `text` into trimmed, non-overlapping sentence spans in document order.
pub fn split_sentences(text: &str) -> Vec<TextSpan> {
    split_sentences_inner(text, false)
}

/// Splits `text` into trimmed, non-overlapping sentence spans using language-specific
/// abbreviation rules when available.
pub fn split_sentences_for_language(text: &str, language: &str) -> Vec<TextSpan> {
    split_sentences_inner(text, is_spanish_tag(language))
}

fn split_sentences_inner(text: &str, spanish: bool) -> Vec<TextSpan> {
    let mut out = Vec::new();
    if text.is_empty() {
        return out;
    }

    let bytes = text.as_bytes();
    let mut sent_start = 0;
    let mut i = 0;

    while i < bytes.len() {
        let Some(ch) = text[i..].chars().next() else {
            break;
        };
        if is_newline_char(ch) {
            emit_trimmed(&mut out, text, sent_start, i);
            if ch == '\r' && bytes.get(i + 1) == Some(&b'\n') {
                i += 2;
            } else {
                i += ch.len_utf8();
            }
            sent_start = i;
            continue;
        }
        if !is_terminal_char(ch) {
            i += ch.len_utf8();
            continue;
        }

        let term_start = i;
        let mut term_end = i;
        let mut dot_count = 0usize;
        let mut has_ellipsis_char = false;
        let mut last_term_char = ch;

        while let Some(mch) = text[term_end..].chars().next() {
            if !is_terminal_char(mch) {
                break;
            }
            if mch == '.' {
                dot_count += 1;
            } else if mch == '\u{2026}' {
                has_ellipsis_char = true;
            }
            last_term_char = mch;
            term_end += mch.len_utf8();
        }

        let mut close_end = term_end;
        let mut has_closing_quote = false;
        while let Some(cch) = text[close_end..].chars().next() {
            if !is_closing_punct(cch) {
                break;
            }
            if is_closing_quote(cch) {
                has_closing_quote = true;
            }
            close_end += cch.len_utf8();
        }

        let mut next_non_ws = close_end;
        while let Some(wch) = text[next_non_ws..].chars().next() {
            if !is_horizontal_ws_char(wch) {
                break;
            }
            next_non_ws += wch.len_utf8();
        }

        let at_hard_break = text[next_non_ws..]
            .chars()
            .next()
            .is_none_or(is_newline_char);
        let has_ws_after = next_non_ws > close_end;

        let mut should_split = true;
        if !at_hard_break && !is_script_terminal_char(last_term_char) {
            let is_ellipsis = (has_ellipsis_char && last_term_char == '\u{2026}')
                || (dot_count >= 2 && last_term_char == '.');
            let is_single_period = !is_ellipsis && dot_count == 1 && (term_end - term_start) == 1;
            let is_bang_or_q = matches!(last_term_char, '!' | '?');
            let no_ws_bare = !has_ws_after && close_end == term_end;

            let mut next_is_lower = false;
            let mut next_is_upper = false;
            if let Some(next_ch) = text[next_non_ws..].chars().next() {
                next_is_lower = next_ch.is_lowercase();
                next_is_upper = next_ch.is_uppercase();
                if is_opening_punct(next_ch)
                    && let Some(inner_ch) = text[next_non_ws + next_ch.len_utf8()..].chars().next()
                {
                    if inner_ch.is_uppercase() {
                        next_is_upper = true;
                    } else if inner_ch.is_lowercase() {
                        next_is_lower = true;
                    }
                }
            }

            if is_ellipsis {
                should_split = has_ws_after && (next_is_upper || !next_is_lower);
            } else if has_closing_quote && is_bang_or_q && has_ws_after && next_is_lower {
                // Dialogue tag rule: e.g. "Wait!" she said.
                should_split = false;
            } else if (is_bang_or_q || (last_term_char == '.' && !is_single_period))
                && no_ws_bare
                && (!next_is_upper
                    || is_url_or_code_token_around(text, sent_start, term_start, next_non_ws))
            {
                // URLs (e.g. ?q=rust&page=2, ?Query=1) and code (e.g. !=, println!(, vec![, opt?.unwrap()),
                // while preserving missing-space prose splits like "Hello!World.".
                should_split = false;
            } else if is_single_period {
                let is_initial = has_ws_after
                    && close_end == term_end
                    && is_initial_before(text, term_start, next_non_ws);
                // Decimals, version numbers, dotted acronyms, domains (e.g. 3.14, v0.1.0, U.S.A.),
                // known abbreviations, or single-letter initials.
                should_split = if spanish {
                    match spanish_period_split_override(
                        text,
                        term_end,
                        next_non_ws,
                        has_ws_after,
                        no_ws_bare,
                        next_is_lower,
                    ) {
                        Some(force) => force,
                        None => !(no_ws_bare || is_initial),
                    }
                } else {
                    let is_abbrev = is_abbreviation_before(bytes, term_start, term_end);
                    !(no_ws_bare || is_abbrev || is_initial)
                };
            }
        }

        if should_split {
            emit_trimmed(&mut out, text, sent_start, close_end);
            sent_start = next_non_ws;
            i = next_non_ws;
        } else {
            i = close_end;
        }
    }

    if sent_start < bytes.len() {
        emit_trimmed(&mut out, text, sent_start, bytes.len());
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slice_all<'a>(text: &'a str, spans: &[TextSpan]) -> Vec<&'a str> {
        let mut out = Vec::with_capacity(spans.len());
        for (idx, &sp) in spans.iter().enumerate() {
            assert!(sp.start < sp.end, "span must be non-empty: {sp:?}");
            assert!(!sp.is_empty());
            assert_eq!(sp.len(), sp.end - sp.start);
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
            out.push(sp.slice(text));
        }
        out
    }

    #[test]
    fn sentences_basic_terminal_punctuation() {
        let text = "Hello world. How are you? Great! And then\u{2026} Done.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Hello world.",
                "How are you?",
                "Great!",
                "And then\u{2026}",
                "Done."
            ]
        );
    }

    #[test]
    fn sentences_consecutive_terminal_marks_stay_together() {
        let text = "Wait?! Whoa!!! Are you sure?.. Yes.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(got, vec!["Wait?!", "Whoa!!!", "Are you sure?..", "Yes."]);
    }

    #[test]
    fn sentences_abbreviations_do_not_split() {
        let text = "Dr. Smith met Mr. and Mrs. Jones vs. Prof. Lee, e.g. at 5 p.m. in the U.S.A. \
                    See Fig. 3, i.e. Ph.D. work, etc. and more. Next sentence.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Dr. Smith met Mr. and Mrs. Jones vs. Prof. Lee, e.g. at 5 p.m. in the U.S.A. \
                 See Fig. 3, i.e. Ph.D. work, etc. and more.",
                "Next sentence.",
            ]
        );
    }

    #[test]
    fn sentences_extended_abbreviations_and_dotted_acronyms() {
        let text = "On Mon. Jan. 5, Sen. Doe and Gen. Roe visited Mt. Hood Rd. via Ave. A. \
                    The A.B.C. Co. Ltd. met Hon. Rep. Lee, Capt. Wu, Sgt. Ray, Lt. Poe, Rev. Fox. Done.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(got.len(), 2);
        assert_eq!(got[1], "Done.");
    }

    #[test]
    fn sentences_abbreviation_at_hard_break_splits() {
        let text = "We saw Dr.\nHe lives in the U.S.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(got, vec!["We saw Dr.", "He lives in the U.S."]);
    }

    #[test]
    fn sentences_decimals_versions_and_domains_do_not_split() {
        let text =
            "Pi is 3.14. Price is $12.50! Running v0.1.0 today. Visit example.com now. Done.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Pi is 3.14.",
                "Price is $12.50!",
                "Running v0.1.0 today.",
                "Visit example.com now.",
                "Done.",
            ]
        );
    }

    #[test]
    fn sentences_numeric_prefix_before_abbreviation_still_splits() {
        let text = "Version v0.1. Next release. Item 3.14. Final note.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Version v0.1.",
                "Next release.",
                "Item 3.14.",
                "Final note."
            ]
        );
    }

    #[test]
    fn sentences_initials_do_not_split() {
        let text = "J. R. R. Tolkien wrote books. A. Smith met John F. Kennedy. End.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "J. R. R. Tolkien wrote books.",
                "A. Smith met John F. Kennedy.",
                "End.",
            ]
        );
    }

    #[test]
    fn sentences_quotes_brackets_and_dialogue_tags() {
        let t1 = "\"Hello.\" Next. \u{201C}World.\u{201D} (Sure.) [Okay!] {Yes?} Again.";
        let s1 = slice_all(t1, &split_sentences(t1));
        assert_eq!(
            s1,
            vec![
                "\"Hello.\"",
                "Next.",
                "\u{201C}World.\u{201D}",
                "(Sure.)",
                "[Okay!]",
                "{Yes?}",
                "Again.",
            ]
        );

        let t2 = "\"Wait!\" she said. 'Really?' he asked. \u{201C}Stop!\u{201D} \u{00E9}l dijo. \"Wait!\" She ran.";
        let s2 = slice_all(t2, &split_sentences(t2));
        assert_eq!(
            s2,
            vec![
                "\"Wait!\" she said.",
                "'Really?' he asked.",
                "\u{201C}Stop!\u{201D} \u{00E9}l dijo.",
                "\"Wait!\"",
                "She ran.",
            ]
        );
    }

    #[test]
    fn sentences_ellipses_mid_vs_end() {
        let text = "Wait... really? Wait\u{2026} really? Wait...now! And then... Next sentence. \
                    And then\u{2026} Next one. Pause... \"Look!\" \u{00C9}l dijo...";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Wait... really?",
                "Wait\u{2026} really?",
                "Wait...now!",
                "And then...",
                "Next sentence.",
                "And then\u{2026}",
                "Next one.",
                "Pause...",
                "\"Look!\"",
                "\u{00C9}l dijo...",
            ]
        );
    }

    #[test]
    fn sentences_ellipses_before_quoted_accented_uppercase_splits() {
        let text = "Pause... \"\u{00C9}coute!\" Done.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(got, vec!["Pause...", "\"\u{00C9}coute!\"", "Done."]);
    }

    #[test]
    fn sentences_newlines_and_blank_lines() {
        let text = "\n\nFirst line\r\n\r\nSecond line.\n   \nThird\rFourth!\n\n";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(got, vec!["First line", "Second line.", "Third", "Fourth!"]);
    }

    #[test]
    fn sentences_accents_emoji_and_zwj_preserve_byte_boundaries() {
        let text = "Caf\u{00E9}. \u{00C9}l y \u{00F1}u \u{00FC}ber! Na\u{00EF}ve? Oui. \
                    Party \u{1F389}! Family \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}. End.";
        let spans = split_sentences(text);
        let got = slice_all(text, &spans);
        assert_eq!(
            got,
            vec![
                "Caf\u{00E9}.",
                "\u{00C9}l y \u{00F1}u \u{00FC}ber!",
                "Na\u{00EF}ve?",
                "Oui.",
                "Party \u{1F389}!",
                "Family \u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}.",
                "End.",
            ]
        );
        assert_eq!(spans[0], TextSpan::new(0, 6));
    }

    #[test]
    fn sentences_empty_whitespace_and_untrimmed_edges() {
        assert!(split_sentences("").is_empty());
        assert!(split_sentences("   \t\r\n\x0B\x0C  ").is_empty());

        let no_punct = "  Hello without punctuation  ";
        let s1 = split_sentences(no_punct);
        assert_eq!(s1, vec![TextSpan::new(2, 27)]);
        assert_eq!(slice_all(no_punct, &s1), vec!["Hello without punctuation"]);

        let trailing = "   First.   Second!   ";
        let s2 = split_sentences(trailing);
        assert_eq!(slice_all(trailing, &s2), vec!["First.", "Second!"]);
    }

    #[test]
    fn sentences_urls_and_code_keep_bare_bang_and_q() {
        let url = "Visit https://example.com/search?q=rust&page=2#top today. Next.";
        assert_eq!(
            slice_all(url, &split_sentences(url)),
            vec![
                "Visit https://example.com/search?q=rust&page=2#top today.",
                "Next.",
            ]
        );

        let code = "if (x != 0) { println!(\"hi\"); } or vec![1, 2] and opt?.unwrap(). Done.";
        assert_eq!(
            slice_all(code, &split_sentences(code)),
            vec![
                "if (x != 0) { println!(\"hi\"); } or vec![1, 2] and opt?.unwrap().",
                "Done.",
            ]
        );

        // Quoted/bracketed tight breaks, missing-space prose, and whitespace-separated breaks still split.
        let tight = "\"Hello!\"Next. (Okay!)[Yes?] Hello!World. Wait?! Whoa!!!";
        assert_eq!(
            slice_all(tight, &split_sentences(tight)),
            vec![
                "\"Hello!\"",
                "Next.",
                "(Okay!)",
                "[Yes?]",
                "Hello!",
                "World.",
                "Wait?!",
                "Whoa!!!"
            ]
        );

        let url_cap = "Open https://example.com/search?Query=Rust&Page=2 now. Done.";
        assert_eq!(
            slice_all(url_cap, &split_sentences(url_cap)),
            vec![
                "Open https://example.com/search?Query=Rust&Page=2 now.",
                "Done.",
            ]
        );
    }

    #[test]
    fn sentences_guillemets_behave_like_quotes() {
        let g1 = "\u{00AB}Hello.\u{00BB} Next.";
        assert_eq!(
            slice_all(g1, &split_sentences(g1)),
            vec!["\u{00AB}Hello.\u{00BB}", "Next."]
        );

        let g2 = "\u{00AB}Wait!\u{00BB} she said. \u{00AB}Stop!\u{00BB} She ran.";
        assert_eq!(
            slice_all(g2, &split_sentences(g2)),
            vec![
                "\u{00AB}Wait!\u{00BB} she said.",
                "\u{00AB}Stop!\u{00BB}",
                "She ran.",
            ]
        );

        let g3 = "Pause... \u{00AB}Look!\u{00BB} End.";
        assert_eq!(
            slice_all(g3, &split_sentences(g3)),
            vec!["Pause...", "\u{00AB}Look!\u{00BB}", "End."]
        );
    }

    #[test]
    fn sentences_unicode_whitespace_line_breaks_and_control_chars() {
        assert!(split_sentences("\u{00A0}\u{2003}\u{3000}\u{2028}\u{2029}").is_empty());

        let ws = "\u{00A0}First.\u{2003}Second!\u{3000}Third?\u{2028}Fourth\u{2029}\u{00A0}Fifth.\u{3000}";
        assert_eq!(
            slice_all(ws, &split_sentences(ws)),
            vec!["First.", "Second!", "Third?", "Fourth", "Fifth."]
        );

        let ctrl = "Hello\x00\x01\x07\x1B\x7Fworld. Next\x08line!";
        assert_eq!(
            slice_all(ctrl, &split_sentences(ctrl)),
            vec!["Hello\x00\x01\x07\x1B\x7Fworld.", "Next\x08line!"]
        );
    }
}
