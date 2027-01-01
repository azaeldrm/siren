//! Clean-room pure-Rust Spanish text normalization with exact UTF-8 byte-range provenance.

use super::spanish_tables::{
    ACRONYM_EXCLUSIONS, CURRENCY_KEYS, DATE_WORDS, EVENING_SUFFIXES, FEMININE_ENDINGS,
    FEMININE_NOUNS, FEMININE_ORDINAL_ARTICLES, FEMININE_ROMAN_NAMES, FEMININE_ROMAN_NOUNS,
    FRACTION_WORDS, Forms, HEIGHT_CUES, HOUR_SUFFIXES, HUNDREDS, INCH_FORMS, INCH_MARKS, LAWS,
    MASCULINE_IN_A, MINUTE_CUES, MONTHS, MORNING_SUFFIXES, ONES, ORDINAL_ARTICLES,
    ORDINAL_HUNDREDS, ORDINAL_NOUNS, ORDINAL_ONES, ORDINAL_SIGNS, ORDINAL_SUFFIXES, ORDINAL_TENS,
    PHONE_WORDS, PREFIXED_CURRENCY_WORDS, PRIME_CUES, ROMAN_AFTER, ROMAN_BEFORE, ROMAN_NAMES,
    SCALE_KEYS, SPELLED_ACRONYMS, SPORT_WORD_PREFIXES, STOP_WORDS, TENS, TIME_WORDS, TIME_ZONES,
    UNIT_KEYS, YEAR_WORDS, lookup_cents, lookup_currency, lookup_month, lookup_per, lookup_scale,
    lookup_unit, spanish_letter_name,
};
use super::spans::Doc;
use super::text_util::{
    Context, PUNCTUATION, before_name, before_number, before_value, contains_char, digits_end,
    is_alnum, is_alpha, is_clear_after, is_clear_before, is_digit, is_digit_after, is_lower,
    is_sentence_end, is_space, is_upper, is_word, keys_at, skip_space, starts_with_str,
    to_lower_string,
};
use super::{NormalizeOptions, NormalizedText, unicode_norm};

/// How `"uno"` ends a Spanish cardinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum One {
    Uno,
    Un,
    Una,
}

/// Normalizes Spanish text according to `opts`, preserving exact UTF-8 byte-range provenance.
pub fn normalize_spanish(input: &str, opts: &NormalizeOptions) -> NormalizedText {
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
        unicode_norm::apply_common_latin_nfc(&mut doc);
        unicode_norm::apply_normalize(&mut doc);
    }
    if opts.trim_whitespace {
        unicode_norm::apply_trim(&mut doc);
    }
    if (opts.expand_web || opts.expand_terms) && !doc.is_empty() {
        apply_spanish_terms(&mut doc, opts.expand_web, opts.expand_terms);
    }
    if opts.expand_symbols && !doc.is_empty() {
        apply_spanish_symbols(&mut doc, true);
        if opts.trim_whitespace {
            unicode_norm::apply_trim(&mut doc);
        }
    }
    if opts.expand_numbers && !doc.is_empty() {
        apply_spanish_numbers(&mut doc);
    }
    if opts.normalize_unicode && !doc.is_empty() {
        unicode_norm::apply_guillemets(&mut doc);
    }
    if opts.expand_symbols && !doc.is_empty() {
        apply_spanish_symbols(&mut doc, false);
        if opts.trim_whitespace {
            unicode_norm::apply_trim(&mut doc);
        }
    }
    if opts.expand_terms && !doc.is_empty() {
        apply_spanish_acronyms(&mut doc);
    }

    let (text, raw_words, runs, orig_len) = doc.into_parts();
    let words = raw_words
        .into_iter()
        .map(|(w, span)| super::WordSpan { text: w, span })
        .collect();

    NormalizedText {
        text,
        words,
        runs,
        orig_len,
    }
}

// =========================================================================
// Number words
// =========================================================================

fn below_hundred(n: u64, one: One) -> String {
    let mut words = if n < 30 {
        ONES[n as usize].to_string()
    } else {
        TENS[(n / 10) as usize].to_string()
    };
    if n >= 30 && !n.is_multiple_of(10) {
        words.push_str(" y ");
        words.push_str(ONES[(n % 10) as usize]);
    }
    if words.ends_with("uno") && one != One::Uno {
        words.truncate(words.len() - 3);
        match one {
            One::Una => words.push_str("una"),
            One::Un => {
                if words == "veinti" {
                    words.push_str("ún");
                } else {
                    words.push_str("un");
                }
            }
            One::Uno => {}
        }
    }
    words
}

fn below_thousand(n: u64, one: One) -> String {
    let h = n / 100;
    let r = n % 100;
    if h == 0 {
        return below_hundred(r, one);
    }
    if n == 100 {
        return "cien".to_string();
    }
    let mut head = HUNDREDS[h as usize].to_string();
    if one == One::Una && h > 1 {
        let new_len = head.len() - 2;
        head.truncate(new_len);
        head.push_str("as");
    }
    if r != 0 {
        head.push(' ');
        head.push_str(&below_hundred(r, one));
    }
    head
}

fn cardinal(n: u64, one: One) -> String {
    if n < 1000 {
        return below_thousand(n, one);
    }
    if n < 1_000_000 {
        let t = n / 1000;
        let r = n % 1000;
        let mut head = if t == 1 {
            "mil".to_string()
        } else {
            let t_one = if one == One::Una { One::Una } else { One::Un };
            format!("{} mil", below_thousand(t, t_one))
        };
        if r != 0 {
            head.push(' ');
            head.push_str(&below_thousand(r, one));
        }
        return head;
    }
    let billions = n >= 1_000_000_000_000;
    let scale = if billions {
        1_000_000_000_000
    } else {
        1_000_000
    };
    let q = n / scale;
    let r = n % scale;
    let mut head = if q == 1 {
        if billions {
            "un billón".to_string()
        } else {
            "un millón".to_string()
        }
    } else {
        let suffix = if billions { "billones" } else { "millones" };
        format!("{} {suffix}", cardinal(q, One::Un))
    };
    if r != 0 {
        head.push(' ');
        head.push_str(&cardinal(r, one));
    }
    head
}

fn ordinal(n: u64, feminine: bool) -> String {
    let ending = if feminine { "a" } else { "o" };
    if n >= 1000 {
        let mut head = if n / 1000 == 1 {
            String::new()
        } else {
            below_thousand(n / 1000, if feminine { One::Una } else { One::Un })
        };
        head.retain(|c| c != ' ');
        head.push_str("milésim");
        head.push_str(ending);
        let r = n % 1000;
        if r != 0 {
            head.push(' ');
            head.push_str(&ordinal(r, feminine));
        }
        return head;
    }
    let mut words = Vec::new();
    let h = (n / 100) % 10;
    if h != 0 {
        words.push(format!("{}{ending}", ORDINAL_HUNDREDS[h as usize]));
    }
    let r = n % 100;
    if r == 11 || r == 12 {
        let stem = if r == 11 { "undécim" } else { "duodécim" };
        words.push(format!("{stem}{ending}"));
    } else if r > 12 && r < 30 && !r.is_multiple_of(10) {
        let mut head = if r < 20 {
            "decimo".to_string()
        } else {
            "vigesimo".to_string()
        };
        let unit = format!("{}{ending}", ORDINAL_ONES[(r % 10) as usize]);
        if unit.starts_with('o') {
            head.pop();
        }
        head.push_str(&unit);
        words.push(head);
    } else {
        let t = (r / 10) % 10;
        if t != 0 {
            words.push(format!("{}{ending}", ORDINAL_TENS[t as usize]));
        }
        let u = r % 10;
        if u != 0 {
            words.push(format!("{}{ending}", ORDINAL_ONES[u as usize]));
        }
    }
    words.join(" ")
}

fn avo(n: u64) -> String {
    let mut words = cardinal(n, One::Uno);
    if let Some(pos) = words.find(" y ") {
        words.replace_range(pos..pos + 3, "i");
    }
    let mut out = String::with_capacity(words.len() + 3);
    for c in words.chars() {
        out.push(match c {
            'é' => 'e',
            'ó' => 'o',
            _ => c,
        });
    }
    if out.ends_with("uno") || out.ends_with('a') {
        out.pop();
    }
    out.push_str("avo");
    out
}

fn first_word_str(s: &str) -> &str {
    s.split(' ').next().unwrap_or(s)
}

fn fraction_words(a: u64, b: u64, parts: bool) -> String {
    let round = |n: u64, ending: &str| -> String {
        let mut w = if n == 1 {
            String::new()
        } else {
            cardinal(n, One::Un)
        };
        w.retain(|c| c != ' ');
        w.push_str(ending);
        w
    };
    let mut denom = if b <= 10 {
        match b {
            2 => "medio".to_string(),
            3 => "tercio".to_string(),
            _ => ordinal(b, false),
        }
    } else if b < 100 {
        avo(b)
    } else if b < 1000 && b.is_multiple_of(100) {
        ordinal(b, false)
    } else if b.is_multiple_of(1_000_000) {
        round(b / 1_000_000, "millonésimo")
    } else if b.is_multiple_of(1000) && b < 1_000_000 {
        round(b / 1000, "milésimo")
    } else {
        return format!("{} sobre {}", cardinal(a, One::Uno), cardinal(b, One::Uno));
    };
    if parts {
        if denom == "tercio" {
            denom = "tercera".to_string();
        } else {
            denom.pop();
            denom.push('a');
        }
    }
    let num = cardinal(a, if parts { One::Una } else { One::Un });
    if a == 1 {
        format!("{num} {denom}")
    } else {
        format!("{num} {denom}s")
    }
}

fn digits_words(s: &str) -> String {
    let mut out = Vec::new();
    for c in s.chars() {
        if is_digit(c) {
            out.push(ONES[(c as u8 - b'0') as usize]);
        }
    }
    out.join(" ")
}

fn parse_u64_digits(s: &str) -> Option<u64> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u64>().ok()
}

fn long_cardinal(digs: &str, one: One) -> String {
    const SCALES: [(&str, &str); 5] = [
        ("", ""),
        ("millón", "millones"),
        ("billón", "billones"),
        ("trillón", "trillones"),
        ("cuatrillón", "cuatrillones"),
    ];
    let mut words = Vec::new();
    let count = digs.len().div_ceil(6);
    for i in (0..count).rev() {
        let end = digs.len() - 6 * i;
        let start = end.saturating_sub(6);
        let group = parse_u64_digits(&digs[start..end]).unwrap_or(0);
        if group == 0 {
            continue;
        }
        if i == 0 {
            words.push(cardinal(group, one));
        } else if i < SCALES.len() {
            let (one_scale, many_scales) = SCALES[i];
            if group == 1 {
                words.push(format!("un {one_scale}"));
            } else {
                words.push(format!("{} {many_scales}", cardinal(group, One::Un)));
            }
        }
    }
    words.join(" ")
}

// =========================================================================
// Number representation and parsing helpers
// =========================================================================

#[derive(Clone, Default)]
struct Num {
    integer: String,
    fraction: String,
    grouped: bool,
    decimal_mark: char,
    end: usize,
}

impl Num {
    fn value(&self) -> u64 {
        parse_u64_digits(&self.integer).unwrap_or(0)
    }

    fn is_one(&self) -> bool {
        self.fraction.is_empty() && parse_u64_digits(&self.integer) == Some(1)
    }

    fn is_spoken_digits(&self, max_len: usize) -> bool {
        if self.grouped {
            return false;
        }
        (self.integer.len() > 1 && self.integer.starts_with('0')) || self.integer.len() > max_len
    }
}

fn number_with(num: &Num, one: One) -> String {
    if num.fraction.is_empty() {
        let n = parse_u64_digits(&num.integer);
        if n.is_none() && num.grouped && !num.integer.starts_with('0') && num.integer.len() <= 30 {
            return long_cardinal(&num.integer, one);
        }
        return match n {
            Some(v) if !num.is_spoken_digits(7) => cardinal(v, one),
            _ => digits_words(&num.integer),
        };
    }

    let frac_words = if num.fraction.len() > 2 {
        digits_words(&num.fraction)
    } else {
        let zeros = num.fraction.bytes().take_while(|&b| b == b'0').count();
        let mut parts = Vec::new();
        for _ in 0..zeros {
            parts.push("cero".to_string());
        }
        if zeros < num.fraction.len() {
            parts.push(cardinal(parse_u64_digits(&num.fraction).unwrap_or(0), one));
        }
        parts.join(" ")
    };

    let sep = if num.decimal_mark == ',' {
        "coma "
    } else {
        "punto "
    };
    if num.integer.is_empty() {
        format!("{sep}{frac_words}")
    } else {
        let head_one = if one == One::Un { One::Uno } else { one };
        format!("{} {sep}{frac_words}", cardinal(num.value(), head_one))
    }
}

fn digits_at(text: &[char], pos: usize) -> Num {
    let end = digits_end(text, pos);
    Num {
        integer: text[pos..end].iter().collect(),
        end,
        ..Default::default()
    }
}

/// Parses a single Spanish number starting at `pos` allowing group separators
/// (`.`, `,`, space, NBSP, NNBSP) and decimal separators (`.`, `,`).
fn parse_number_at(text: &[char], pos: usize) -> Option<Num> {
    let d1_end = digits_end(text, pos);
    if d1_end == pos {
        return None;
    }

    // Check grouped thousands: 1.234, 1.000.000, 860 000, 1,234
    let mut integer: String = text[pos..d1_end].iter().collect();
    let mut end = d1_end;
    let mut grouped = false;
    let mut group_sep: Option<char> = None;

    let first_sep = text.get(end).copied();
    if let Some(sep @ ('.' | ',' | ' ' | '\u{00A0}' | '\u{202F}')) = first_sep
        && !integer.starts_with('0')
        && integer.len() <= 3
    {
        let mut cursor = end;
        let mut groups = Vec::new();
        while text.get(cursor) == Some(&sep) {
            let g_start = cursor + 1;
            let g_end = digits_end(text, g_start);
            if g_end - g_start != 3 {
                break;
            }
            // For space thousands separator, ensure not a 3-3-3 phone number like 600 123 456
            // unless we handle phones before generic numbers (which we do!).
            groups.push(&text[g_start..g_end]);
            cursor = g_end;
        }
        if !groups.is_empty() {
            // Check ambiguity: single '.' with 3 digits like "1.123" is thousands in Spanish,
            // while "3.8.10" has a dot followed by non-3 digits so version pattern catches it first.
            let next_char = text.get(cursor).copied();
            let followed_by_more_dot_digits = sep == '.'
                && next_char == Some('.')
                && text.get(cursor + 1).is_some_and(|&c| is_digit(c));
            if !followed_by_more_dot_digits {
                for g in groups {
                    for &ch in g {
                        integer.push(ch);
                    }
                }
                end = cursor;
                grouped = true;
                group_sep = Some(sep);
            }
        }
    }

    // Check decimal fraction.
    let mut fraction = String::new();
    let mut decimal_mark = '\0';
    if let Some(&sep @ (',' | '.')) = text.get(end)
        && group_sep != Some(sep)
        && text.get(end + 1).is_some_and(|&c| is_digit(c))
    {
        let f_start = end + 1;
        let f_end = digits_end(text, f_start);
        // Ensure not followed by another dot + digit (version number like 3.8.10).
        let more_dots = sep == '.'
            && text.get(f_end) == Some(&'.')
            && text.get(f_end + 1).is_some_and(|&c| is_digit(c));
        if !more_dots {
            fraction = text[f_start..f_end].iter().collect();
            decimal_mark = sep;
            end = f_end;
        }
    }

    Some(Num {
        integer,
        fraction,
        grouped,
        decimal_mark,
        end,
    })
}

fn is_year_value(n: u64, lo: u64, hi: u64) -> bool {
    n >= lo && n <= hi
}

fn roman_value(s: &str) -> Option<u64> {
    if s.is_empty() {
        return None;
    }
    let val = |b: u8| -> Option<u64> {
        match b {
            b'I' => Some(1),
            b'V' => Some(5),
            b'X' => Some(10),
            b'L' => Some(50),
            b'C' => Some(100),
            b'D' => Some(500),
            b'M' => Some(1000),
            _ => None,
        }
    };
    let bytes = s.as_bytes();
    let mut total = 0u64;
    let mut prev = 0u64;
    for &b in bytes.iter().rev() {
        let v = val(b)?;
        if v < prev {
            total = total.checked_sub(v)?;
        } else {
            total = total.checked_add(v)?;
            prev = v;
        }
    }
    if total == 0 || total > 3999 {
        return None;
    }
    // Validate canonical form.
    if to_roman(total) == s {
        Some(total)
    } else {
        None
    }
}

fn to_roman(mut n: u64) -> String {
    const TABLE: [(u64, &str); 13] = [
        (1000, "M"),
        (900, "CM"),
        (500, "D"),
        (400, "CD"),
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut out = String::new();
    for &(v, sym) in &TABLE {
        while n >= v {
            out.push_str(sym);
            n -= v;
        }
    }
    out
}

// =========================================================================
// Grammatical context helpers
// =========================================================================

fn is_feminine_noun(noun: &str) -> bool {
    let word = noun.to_lowercase();
    let singular = if let Some(stem) = word.strip_suffix("iones") {
        format!("{stem}ión")
    } else if word.ends_with("as") || word.ends_with("es") {
        let mut chars = word.chars();
        chars.next_back();
        chars.as_str().to_string()
    } else {
        word.clone()
    };
    if FEMININE_NOUNS.contains(&word.as_str()) || FEMININE_NOUNS.contains(&singular.as_str()) {
        return true;
    }
    let fem_ending = FEMININE_ENDINGS.iter().any(|e| singular.ends_with(e));
    fem_ending && !MASCULINE_IN_A.contains(&singular.as_str())
}

fn one_of_context(ctx: &Context<'_>) -> One {
    let mut word = ctx.after(1);
    let prev = ctx.before(1);
    if word == "y" || word == "o" {
        let next2 = ctx.after(2);
        if next2.chars().next().is_some_and(is_digit) {
            word = ctx.after(3);
        }
    }
    if prev == "la" || prev == "las" {
        return One::Una;
    }
    let first_ch = match word.chars().next() {
        Some(c) if is_alpha(c) => c,
        _ => return One::Uno,
    };
    let lower = word.to_lowercase();
    if STOP_WORDS.contains(&lower.as_str()) {
        return One::Uno;
    }
    if !is_feminine_noun(&word) {
        return One::Un;
    }
    let _ = first_ch;
    let tail = ctx.tail();
    let mut idx = 0usize;
    while tail.get(idx).is_some_and(|&c| is_space(c)) {
        idx += 1;
    }
    if tail.get(idx).is_some_and(|&c| is_lower(c)) {
        One::Una
    } else {
        One::Uno
    }
}

fn is_number_word(word: &str) -> bool {
    word == "número" || word == "expediente" || LAWS.contains(&word)
}

fn is_counted_noun(ctx: &Context<'_>) -> bool {
    let word = ctx.after(1);
    word.chars().count() > 2 && word.chars().all(is_lower) && !STOP_WORDS.contains(&word.as_str())
}

fn is_ordinal_degree(text: &[char], begin: usize, end: usize) -> bool {
    let ctx = Context::new(text, begin, end);
    let prev = ctx.before(1);
    if ORDINAL_ARTICLES.contains(&prev.as_str()) {
        return true;
    }
    let next = ctx.after(1).to_lowercase();
    ORDINAL_NOUNS.contains(&next.as_str())
}

fn is_sport_context(ctx: &Context<'_>) -> bool {
    for k in 1..=5 {
        let w = ctx.before(k);
        if w.is_empty() {
            break;
        }
        if SPORT_WORD_PREFIXES.iter().any(|p| w.starts_with(p)) {
            return true;
        }
    }
    for k in 1..=3 {
        let w = ctx.after(k).to_lowercase();
        if w.is_empty() {
            break;
        }
        if SPORT_WORD_PREFIXES.iter().any(|p| w.starts_with(p)) {
            return true;
        }
    }
    false
}

fn has_any_cue(text: &[char], cues: &[&str]) -> bool {
    let mut i = 0usize;
    while i < text.len() {
        while i < text.len() && !is_alpha(text[i]) {
            i += 1;
        }
        let start = i;
        while i < text.len() && is_alpha(text[i]) {
            i += 1;
        }
        if i > start {
            let w = to_lower_string(&text[start..i]);
            if cues.contains(&w.as_str()) {
                return true;
            }
        }
    }
    false
}

fn has_nearby_cue(ctx: &Context<'_>, cues: &[&str]) -> bool {
    for k in 1..=4 {
        let w = ctx.before(k);
        if cues.contains(&w.as_str()) {
            return true;
        }
        let wa = ctx.after(k).to_lowercase();
        if cues.contains(&wa.as_str()) {
            return true;
        }
    }
    false
}

fn words_before_is_digits(head: &[char]) -> bool {
    let mut end = head.len();
    if end == 0 || !is_space(head[end - 1]) {
        return false;
    }
    while end > 0 && is_space(head[end - 1]) {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && !is_space(head[start - 1]) {
        start -= 1;
    }
    end > start && head[start..end].iter().all(|&c| is_digit(c))
}

fn is_head_empty(head: &[char]) -> bool {
    head.iter().all(|&c| is_space(c))
}

fn is_tail_empty(tail: &[char]) -> bool {
    tail.iter().all(|&c| is_space(c))
}

// =========================================================================
// Web, emails, abbreviations, time zones
// =========================================================================

fn is_domain_es(labels: &[&[char]]) -> bool {
    let n = labels.len();
    if n < 2 {
        return false;
    }
    let last = to_lower_string(labels[n - 1]);
    matches!(
        last.as_str(),
        "com"
            | "org"
            | "net"
            | "edu"
            | "gov"
            | "io"
            | "es"
            | "mx"
            | "ar"
            | "co"
            | "cl"
            | "pe"
            | "fr"
            | "it"
            | "pt"
            | "de"
            | "uk"
            | "eu"
            | "info"
            | "tv"
            | "us"
            | "br"
            | "me"
    )
}

fn is_label_char(c: char) -> bool {
    is_word(c) || c == '-'
}

fn dotted_es(part: &[char]) -> String {
    let mut out = String::new();
    for (i, &c) in part.iter().enumerate() {
        let word = match c {
            '.' => "punto",
            '-' => "guion",
            '_' => "guion bajo",
            _ => "",
        };
        if !word.is_empty() {
            out.push(' ');
            out.push_str(word);
            if i + 1 < part.len() {
                out.push(' ');
            }
        } else if is_digit(c) {
            if i > 0 && is_digit(part[i - 1]) {
                out.push(' ');
            }
            out.push_str(ONES[(c as u8 - b'0') as usize]);
        } else {
            out.push(c);
        }
    }
    out
}

fn read_web_es(text: &[char], pos: usize) -> Option<(usize, String)> {
    // Email: user@example.com
    if text[pos] != '@'
        && (is_word(text[pos]) || text[pos] == '.')
        && let Some(at_rel) = text[pos..].iter().position(|&c| {
            if c == '@' {
                return true;
            }
            !(is_word(c) || matches!(c, '.' | '-' | '+' | '%'))
        })
    {
        let at = pos + at_rel;
        if text.get(at) == Some(&'@') && at > pos && is_clear_before(text, pos, &['@', '.']) {
            let mut end = at + 1;
            let mut labels: Vec<&[char]> = Vec::new();
            while end < text.len() {
                let ls = end;
                while end < text.len() && is_label_char(text[end]) {
                    end += 1;
                }
                if end == ls {
                    break;
                }
                labels.push(&text[ls..end]);
                if text.get(end) == Some(&'.')
                    && text.get(end + 1).is_some_and(|&c| is_label_char(c))
                {
                    end += 1;
                } else {
                    break;
                }
            }
            if is_domain_es(&labels) {
                let user = dotted_es(&text[pos..at]);
                let dom = dotted_es(&text[at + 1..end]);
                return Some((end, format!("{user} arroba {dom}")));
            }
        }
    }

    // URL: http://, https://, www.
    let mut end = pos;
    let mut scheme = false;
    if starts_with_str(text, pos, "https://") {
        end = pos + 8;
        scheme = true;
    } else if starts_with_str(text, pos, "http://") {
        end = pos + 7;
        scheme = true;
    } else if starts_with_str(text, pos, "www.") {
        end = pos + 4;
    }
    if scheme || end > pos {
        if !is_clear_before(text, pos, &['/', ':']) {
            return None;
        }
        let host_start = if starts_with_str(text, end, "www.") {
            end + 4
        } else {
            end
        };
        let mut cursor = host_start;
        while cursor < text.len() && !is_space(text[cursor]) {
            cursor += 1;
        }
        while cursor > host_start
            && matches!(text[cursor - 1], '.' | ',' | ';' | ':' | '!' | '?' | ')')
        {
            cursor -= 1;
        }
        if cursor > host_start {
            let mut out = String::new();
            let host_and_path = &text[host_start..cursor];
            for (i, &c) in host_and_path.iter().enumerate() {
                match c {
                    '.' => out.push_str(" punto "),
                    '/' => out.push_str(" barra "),
                    '-' => out.push_str(" guion "),
                    '_' => out.push_str(" guion bajo "),
                    '@' => out.push_str(" arroba "),
                    _ if is_digit(c) => {
                        if i > 0 && is_digit(host_and_path[i - 1]) {
                            out.push(' ');
                        }
                        out.push_str(ONES[(c as u8 - b'0') as usize]);
                    }
                    _ => out.push(c),
                }
            }
            return Some((cursor, out.trim().to_string()));
        }
    }

    None
}

fn after_year(ctx: &Context<'_>) -> bool {
    let word = ctx.before(1);
    if word.is_empty() {
        return false;
    }
    word.chars().all(|c| is_digit(c) || c == '.')
        || word
            .chars()
            .all(|c| matches!(c, 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm'))
}

fn after_time(ctx: &Context<'_>) -> bool {
    let word = ctx.before(1);
    if word.is_empty() {
        return false;
    }
    if word.chars().all(|c| is_digit(c) || c == '.' || c == ':') {
        return true;
    }
    matches!(
        word.as_str(),
        "am" | "pm" | "a.m" | "p.m" | "a.m." | "p.m." | "h" | "hrs" | "horas"
    )
}

fn sentence_start(ctx: &Context<'_>) -> bool {
    let head = ctx.head();
    let mut i = head.len();
    while i > 0 && is_space(head[i - 1]) {
        i -= 1;
    }
    if i == 0 {
        return true;
    }
    matches!(head[i - 1], '.' | '!' | '?' | ':' | ';' | '¿' | '¡')
}

fn before_title(ctx: &Context<'_>) -> bool {
    before_name(ctx) || sentence_start(ctx)
}

fn lookup_spanish_abbrev(key: &str, ctx: &Context<'_>) -> Option<String> {
    let res: &str = match key {
        "Nº" | "nº" | "N°" | "n°" | "n.°" | "N.°" | "n.º" | "N.º" | "núm." | "Núm." | "No."
            if before_number(ctx) =>
        {
            "número"
        }
        "ext." | "Ext." if before_number(ctx) => "extensión",
        "pág." | "Pág." | "p." if before_number(ctx) => "página",
        "art." if before_number(ctx) => "artículo",
        "pp" if before_number(ctx) => "páginas",
        "Km." if before_number(ctx) => "kilómetro",
        "Tel." if before_number(ctx) => "teléfono",
        "Av." if before_name(ctx) || before_number(ctx) => "avenida",
        "Col." if before_name(ctx) => "colonia",
        "lun." if before_number(ctx) => "lunes",
        "mié." | "miér." if before_number(ctx) => "miércoles",
        "jue." if before_number(ctx) => "jueves",
        "vie." | "vier." if before_number(ctx) => "viernes",
        "sáb." if before_number(ctx) => "sábado",
        "dom." if before_number(ctx) => "domingo",
        "a. C." | "a.C." | "a. c." | "a.c." if after_year(ctx) => "antes de Cristo",
        "d. C." | "d.C." | "d. c." if after_year(ctx) => "después de Cristo",
        "a. e. c." if after_year(ctx) => "antes de la era común",
        "e. c." | "ec" if after_year(ctx) => "era común",
        "Da." if before_title(ctx) => "doña",
        "da." if sentence_start(ctx) => "doña",
        "Sr." | "sr." => "señor",
        "Sra." | "sra." => "señora",
        "Srta." => "señorita",
        "Dr." | "dr." => "doctor",
        "Dra." | "dra." => "doctora",
        "Ud." => "usted",
        "Uds." => "ustedes",
        "Ing." => "ingeniero",
        "Prof." => "profesor",
        "Avda." => "avenida",
        "calz." => "calzada",
        "pp." => "páginas",
        "esq." => "esquina",
        "pza." | "Pza." => "plaza",
        "c.º b." => "camino bajo",
        "EE. UU." | "EE.UU." | "ee. uu." => "Estados Unidos",
        "etc." => "etcétera",
        "aprox." => "aproximadamente",
        _ => {
            // Check time zone abbreviations (with optional + / - suffix) after a time.
            let lower = key.to_lowercase();
            let (base, sign) = if let Some(b) = lower.strip_suffix('-') {
                (b, " menos")
            } else if let Some(b) = lower.strip_suffix('+') {
                (b, " más")
            } else {
                (lower.as_str(), "")
            };
            if TIME_ZONES.contains(&base) && after_time(ctx) {
                return Some(format!("{}{sign}", base.to_ascii_uppercase()));
            }
            return None;
        }
    };
    Some(res.to_string())
}

const ABBREV_KEYS: &[&str] = &[
    "a. e. c.", "EE. UU.", "ee. uu.", "EE.UU.", "c.º b.", "aprox.", "Srta.", "Avda.", "calz.",
    "a. C.", "d. C.", "a. c.", "d. c.", "e. c.", "miér.", "vier.", "Prof.", "a.C.", "d.C.", "a.c.",
    "núm.", "Núm.", "pág.", "Pág.", "ext.", "Ext.", "art.", "Tel.", "Sra.", "sra.", "Dra.", "dra.",
    "Uds.", "Ing.", "esq.", "pza.", "Pza.", "etc.", "n.°", "N.°", "n.º", "N.º", "Km.", "No.",
    "Col.", "lun.", "mié.", "jue.", "vie.", "sáb.", "dom.", "Sr.", "sr.", "Dr.", "dr.", "Ud.",
    "Av.", "Da.", "da.", "pp.", "CEST-", "CEST+", "CEST", "cest-", "cest+", "cest", "GMT-", "GMT+",
    "UTC-", "UTC+", "EST-", "EST+", "PST-", "PST+", "CST-", "CST+", "MST-", "MST+", "EDT-", "EDT+",
    "PDT-", "PDT+", "CET-", "CET+", "gmt-", "gmt+", "utc-", "utc+", "est-", "est+", "pst-", "pst+",
    "cst-", "cst+", "mst-", "mst+", "edt-", "edt+", "pdt-", "pdt+", "cet-", "cet+", "GMT", "UTC",
    "EST", "PST", "CST", "MST", "EDT", "PDT", "CET", "gmt", "utc", "est", "pst", "cst", "mst",
    "edt", "pdt", "cet", "Nº", "nº", "N°", "n°", "pp", "p.", "ec",
];

fn apply_spanish_terms(doc: &mut Doc, expand_web: bool, expand_terms: bool) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i < text.len() {
        if expand_web && let Some((end, rep)) = read_web_es(&text, i) {
            doc.replace(i, end, &rep);
            i = end;
            continue;
        }
        if expand_terms && is_clear_before(&text, i, &[]) {
            let mut matched = None;
            for &(key, klen) in &keys_at(&text, i, ABBREV_KEYS) {
                let end = i + klen;
                let after_ok = is_clear_after(&text, end, &[])
                    || key.ends_with('º')
                    || key.ends_with('°')
                    || key.ends_with('-')
                    || key.ends_with('+');
                if !after_ok {
                    continue;
                }
                let ctx = Context::new(&text, i, end);
                if let Some(mut rep) = lookup_spanish_abbrev(key, &ctx) {
                    // Keep sentence-ending dot for closing abbreviations like "etc." / "EE. UU."
                    if (key == "etc." || key == "EE. UU." || key == "EE.UU." || key == "ee. uu.")
                        && is_sentence_end(&text, end, true)
                    {
                        rep.push('.');
                    }
                    matched = Some((end, rep));
                    break;
                }
            }
            if let Some((end, rep)) = matched {
                doc.replace(i, end, &rep);
                i = end;
                continue;
            }
        }
        i += 1;
    }
    doc.commit();
}

// =========================================================================
// Symbols (including Greek math symbols)
// =========================================================================

const SYMBOL_KEYS: &[&str] = &[
    "+/-", "&", "+", "=", "@", "%", "°", "#", "²", "³", "×", "€", "$", "£", "⅓", "⅔", "¼", "¾",
    "⅕", "⅖", "⅗", "⅘", "⅙", "⅚", "⅛", "⅜", "⅝", "⅞", "±", "‰", "<", ">", "≤", "≥", "~", "≈", "α",
    "β", "γ", "δ", "ε", "θ", "λ", "μ", "π", "σ", "φ", "ω",
];

fn read_spanish_symbol(key: &str, ctx: &Context<'_>, conditional: bool) -> Option<&'static str> {
    match key {
        "<" => (conditional && before_value(ctx)).then_some("menor que"),
        ">" => (conditional && before_value(ctx)).then_some("mayor que"),
        "≤" => (conditional && before_value(ctx)).then_some("menor o igual que"),
        "≥" => (conditional && before_value(ctx)).then_some("mayor o igual que"),
        "~" | "≈" => (conditional && before_value(ctx)).then_some("aproximadamente"),
        "&" if !conditional => Some("y"),
        "=" if !conditional => Some("igual a"),
        "@" if !conditional => Some("arroba"),
        "%" if !conditional => Some("por ciento"),
        "°" if !conditional => Some("grados"),
        "#" if !conditional => Some("numeral"),
        "²" if !conditional => Some("al cuadrado"),
        "³" if !conditional => Some("al cubo"),
        "×" if !conditional => Some("por"),
        "€" if !conditional => Some("euros"),
        "$" if !conditional => Some("dólares"),
        "£" if !conditional => Some("libras"),
        "+" if !conditional => {
            if is_name_before_plus(ctx) {
                Some("plus")
            } else {
                Some("más")
            }
        }
        "⅓" if !conditional => Some("un tercio"),
        "⅔" if !conditional => Some("dos tercios"),
        "¼" if !conditional => Some("un cuarto"),
        "¾" if !conditional => Some("tres cuartos"),
        "⅕" if !conditional => Some("un quinto"),
        "⅖" if !conditional => Some("dos quintos"),
        "⅗" if !conditional => Some("tres quintos"),
        "⅘" if !conditional => Some("cuatro quintos"),
        "⅙" if !conditional => Some("un sexto"),
        "⅚" if !conditional => Some("cinco sextos"),
        "⅛" if !conditional => Some("un octavo"),
        "⅜" if !conditional => Some("tres octavos"),
        "⅝" if !conditional => Some("cinco octavos"),
        "⅞" if !conditional => Some("siete octavos"),
        "±" | "+/-" if !conditional => Some("más menos"),
        "‰" if !conditional => Some("por mil"),
        "α" if !conditional => Some("alfa"),
        "β" if !conditional => Some("beta"),
        "γ" if !conditional => Some("gamma"),
        "δ" if !conditional => Some("delta"),
        "ε" if !conditional => Some("épsilon"),
        "θ" if !conditional => Some("theta"),
        "λ" if !conditional => Some("lambda"),
        "μ" if !conditional => Some("mu"),
        "π" if !conditional => Some("pi"),
        "σ" if !conditional => Some("sigma"),
        "φ" if !conditional => Some("fi"),
        "ω" if !conditional => Some("omega"),
        _ => None,
    }
}

fn is_name_before_plus(ctx: &Context<'_>) -> bool {
    let head = ctx.head();
    let mut end = head.len();
    while end > 0 && is_space(head[end - 1]) {
        end -= 1;
    }
    if end == 0 {
        return false;
    }
    let mut start = end;
    while start > 0 && is_alpha(head[start - 1]) {
        start -= 1;
    }
    end - start >= 2 && is_upper(head[start]) && is_lower(head[start + 1])
}

fn apply_spanish_symbols(doc: &mut Doc, conditional: bool) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i < text.len() {
        let found = keys_at(&text, i, SYMBOL_KEYS);
        let Some(&(key, klen)) = found.first() else {
            i += 1;
            continue;
        };
        // Leave `°` untouched in `18°52'` (degrees-minutes prime notation).
        if !conditional
            && key == "°"
            && i > 0
            && is_alpha(text[i - 1])
            && text.get(i + 1).is_some_and(|&c| is_digit(c))
        {
            i += klen;
            continue;
        }
        // Leave Greek letters untouched when embedded inside another Greek word (don't add random spaces),
        // though standalone/math usage gets spaces.
        let ctx = Context::new(&text, i, i + klen);
        let Some(reading) = read_spanish_symbol(key, &ctx, conditional) else {
            i += klen;
            continue;
        };
        let left_space = i > 0 && !is_space(text[i - 1]);
        let right_space = text
            .get(i + klen)
            .is_some_and(|&c| !is_space(c) && !contains_char(PUNCTUATION, c));
        let mut rep = String::new();
        if left_space {
            rep.push(' ');
        }
        rep.push_str(reading);
        if right_space {
            rep.push(' ');
        }
        doc.replace(i, i + klen, &rep);
        i += klen;
    }
    doc.commit();
}

// =========================================================================
// Acronyms
// =========================================================================

fn apply_spanish_acronyms(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i < text.len() {
        if !text[i].is_ascii_uppercase() {
            i += 1;
            continue;
        }
        let start = i;
        while i < text.len() && text[i].is_ascii_alphabetic() {
            i += 1;
        }
        let end = i;
        let len = end - start;
        if !(2..=6).contains(&len) {
            continue;
        }
        if !text[start..end].iter().all(|c| c.is_ascii_uppercase()) {
            continue;
        }
        if !is_clear_before(&text, start, &[]) || !is_clear_after(&text, end, &[]) {
            continue;
        }
        let tok: String = text[start..end].iter().collect();
        if ACRONYM_EXCLUSIONS.contains(&tok.as_str()) {
            continue;
        }
        if roman_value(&tok).is_some() {
            continue;
        }
        let is_curated = SPELLED_ACRONYMS.contains(&tok.as_str());
        let no_vowels = tok
            .bytes()
            .all(|b| !matches!(b, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y'));
        if is_curated || no_vowels {
            let mut spelled = Vec::with_capacity(len);
            for ch in tok.chars() {
                if let Some(name) = spanish_letter_name(ch) {
                    spelled.push(name);
                }
            }
            if spelled.len() == len {
                doc.replace(start, end, &spelled.join(" "));
            }
        }
    }
    doc.commit();
}

// =========================================================================
// Spanish numbers pass
// =========================================================================

fn apply_spanish_numbers(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    let has_prime_cue = has_any_cue(&text, PRIME_CUES);
    let mut i = 0usize;
    while i < text.len() {
        if let Some((end, rep)) = match_spanish_at(&text, i, has_prime_cue) {
            doc.replace(i, end, &rep);
            i = end;
            continue;
        }
        i += 1;
    }
    doc.commit();
}

fn match_spanish_at(text: &[char], pos: usize, has_prime_cue: bool) -> Option<(usize, String)> {
    let ch = *text.get(pos)?;

    // 1. Law pattern: Ley 2/2018
    if is_digit(ch)
        && let Some(res) = try_law(text, pos)
    {
        return Some(res);
    }

    // 2. ISO date: 2025-10-14
    if is_digit(ch)
        && let Some(res) = try_iso_date(text, pos)
    {
        return Some(res);
    }

    // 3. Date with numeric separators: 14/07/2023, 15/06, 3/5
    if is_digit(ch)
        && let Some(res) = try_numeric_date(text, pos)
    {
        return Some(res);
    }

    // 4. Date with month name: 5 febrero, 10 mayo 1990, abril 30, abr. 22
    if (is_digit(ch) || is_alpha(ch))
        && let Some(res) = try_month_date(text, pos)
    {
        return Some(res);
    }

    // 5. Phone numbers: 600-123-456, 600 123 456 (with phone cue), 123-123-5678, 1234-5678
    if is_digit(ch)
        && let Some(res) = try_phone(text, pos)
    {
        return Some(res);
    }

    // 6. Prefixed money: $5,50, US$3 billones, $5.000, $0,55, USD 2, Q50, 12 €/kg
    if let Some(res) = try_prefixed_money(text, pos) {
        return Some(res);
    }

    // 7. Compact time: 12h02m00s, 12h02m
    if is_digit(ch)
        && let Some(res) = try_compact_time(text, pos)
    {
        return Some(res);
    }

    // 8. Primes: 5'1", 10', 36' PT, 1'34"704, 18°52' (skip degrees-minutes!)
    if is_digit(ch)
        && let Some(res) = try_prime(text, pos, has_prime_cue)
    {
        return Some(res);
    }

    // 9. Time with colon or dot (including h/hrs/a.m./p.m. suffixes): 18:30, 9.15, 5:02 p. m., 19 h, 9 a. m., 3:02:32
    if is_digit(ch)
        && let Some(res) = try_time(text, pos)
    {
        return Some(res);
    }

    // 10. Mixed fraction / signed fraction / fraction with unit or inch mark: 1 1/2 m, -2 1/3, 3/8", 1/2 km, 1/1.000.000, 24/7
    if (is_digit(ch) || ch == '-')
        && let Some(res) = try_fraction(text, pos)
    {
        return Some(res);
    }

    // 11. Grouped ordinal / ordinal sign / ordinal suffix: 4.º, 1.ª, 1.er, 1º, 2ª, 2° lugar, 33°Campeonato, 3er, 5ta
    if is_digit(ch)
        && let Some(res) = try_ordinal(text, pos)
    {
        return Some(res);
    }

    // 12. Decades: 80s, 90's
    if is_digit(ch)
        && let Some(res) = try_decade(text, pos)
    {
        return Some(res);
    }

    // 13. Roman numerals (uppercase and lowercase)
    if is_alpha(ch)
        && let Some(res) = try_roman(text, pos)
    {
        return Some(res);
    }

    // 14. Postfixed money: 3,99 €, 1 £, 1.234,56 €, 21 NIO, 12 €/kg
    if is_digit(ch)
        && let Some(res) = try_postfixed_money(text, pos)
    {
        return Some(res);
    }

    // 15. Version numbers: 3.8.10, 10.0.0.51
    if is_digit(ch)
        && let Some(res) = try_version(text, pos)
    {
        return Some(res);
    }

    // 16. Score/range with hyphen: 2-1, 2-0, 1-1, 10-17
    if is_digit(ch)
        && let Some(res) = try_range_or_score(text, pos)
    {
        return Some(res);
    }

    // 17. Percent / permille: 50%, 5‰
    if is_digit(ch)
        && let Some(res) = try_percent(text, pos)
    {
        return Some(res);
    }

    // 18. Degrees + minutes preserved raw: 18°52' -> dieciocho°cincuenta y dos'
    // (Handled naturally when 18 is emitted as number, ° is skipped by symbol pass, 52 as number.)

    // 19. Units: 1 km, 1,5 kg, 1 ha, 9,5 s, 120 kph, 30°
    if is_digit(ch)
        && let Some(res) = try_unit(text, pos)
    {
        return Some(res);
    }

    // 20. Scales: 3 millones, 2.500 millones, 10k seguidores, 1.980,6 millones
    if is_digit(ch)
        && let Some(res) = try_scale(text, pos)
    {
        return Some(res);
    }

    // 21. Minus sign before a number: -8° c, GMT -4, -5
    if ch == '-'
        && let Some(res) = try_signed_minus(text, pos)
    {
        return Some(res);
    }

    // 22. Plus in injury time or math: 90+6
    if is_digit(ch)
        && let Some(res) = try_plus_pair(text, pos)
    {
        return Some(res);
    }

    // 23. Generic number (cardinal, decimal, grouped)
    if is_digit(ch)
        && let Some(res) = try_generic_number(text, pos)
    {
        return Some(res);
    }

    None
}

fn try_law(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', '/', '-']) {
        return None;
    }
    let ctx = Context::new(text, pos, pos);
    let prev = ctx.before(1);
    if !LAWS.contains(&prev.as_str()) {
        return None;
    }
    let num = digits_at(text, pos);
    if num.integer.len() > 3 {
        return None;
    }
    let sep_pos = num.end;
    let sep = *text.get(sep_pos)?;
    if !matches!(sep, '.' | '/' | '-') {
        return None;
    }
    let year = digits_at(text, sep_pos + 1);
    if year.integer.len() != 4
        || !(year.integer.starts_with("19") || year.integer.starts_with("20"))
    {
        return None;
    }
    if !is_clear_after(text, year.end, &[]) || is_digit_after(text, year.end, &['.', ',', '/']) {
        return None;
    }
    Some((
        year.end,
        format!(
            "{} de {}",
            cardinal(num.value(), One::Uno),
            cardinal(year.value(), One::Uno)
        ),
    ))
}

fn try_iso_date(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', '/', '-']) {
        return None;
    }
    let y = digits_at(text, pos);
    if y.integer.len() != 4 || text.get(y.end) != Some(&'-') {
        return None;
    }
    let m = digits_at(text, y.end + 1);
    if m.integer.len() != 2 || text.get(m.end) != Some(&'-') {
        return None;
    }
    let d = digits_at(text, m.end + 1);
    if d.integer.len() != 2 || !is_clear_after(text, d.end, &['-']) {
        return None;
    }
    let month = m.value();
    let day = d.value();
    let year = y.value();
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) || !(1000..=2999).contains(&year) {
        return None;
    }
    let day_word = if day == 1 {
        "primero".to_string()
    } else {
        cardinal(day, One::Uno)
    };
    Some((
        d.end,
        format!(
            "{day_word} de {} de {}",
            MONTHS[(month - 1) as usize],
            cardinal(year, One::Uno)
        ),
    ))
}

fn try_numeric_date(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', '/', '-', ',']) {
        return None;
    }
    let n1 = digits_at(text, pos);
    if n1.integer.is_empty() || n1.integer.len() > 2 {
        return None;
    }
    let sep = *text.get(n1.end)?;
    if !matches!(sep, '/' | '-' | '.') {
        return None;
    }
    let n2 = digits_at(text, n1.end + 1);
    if n2.integer.is_empty() || n2.integer.len() > 2 {
        return None;
    }
    let mut end = n2.end;
    let mut year: Option<u64> = None;
    let mut has_4digit_year = false;
    if text.get(end) == Some(&sep) {
        let n3 = digits_at(text, end + 1);
        if n3.integer.len() == 4 {
            year = Some(n3.value());
            has_4digit_year = true;
            end = n3.end;
        } else if n3.integer.len() == 2 && sep == '/' {
            let yv = n3.value();
            year = Some(if yv >= 50 { 1900 + yv } else { 2000 + yv });
            end = n3.end;
        } else {
            return None;
        }
    }
    if !is_clear_after(text, end, &['/', '-']) || is_digit_after(text, end, &['.', ',', '/']) {
        return None;
    }
    let day = n1.value();
    let month = n2.value();
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) {
        return None;
    }

    let ctx = Context::new(text, pos, end);
    let slash = sep == '/';
    if slash && year.is_none() {
        if is_head_empty(ctx.head()) && is_tail_empty(ctx.tail()) {
            return None;
        }
        if words_before_is_digits(ctx.head()) {
            return None;
        }
        let prev = ctx.before(1);
        let next = ctx.after(1).to_lowercase();
        let padded = n1.integer.starts_with('0') || n2.integer.starts_with('0');
        let cue = DATE_WORDS.contains(&prev.as_str()) && !FRACTION_WORDS.contains(&next.as_str());
        let inch = keys_at(ctx.tail(), 0, INCH_MARKS);
        if (day < month && !padded && !cue)
            || (day == 24 && month == 7)
            || !inch.is_empty()
            || is_number_word(&prev)
        {
            return None;
        }
    }
    if !slash && !has_4digit_year {
        return None;
    }

    let day_word = if day == 1 {
        "primero".to_string()
    } else {
        cardinal(day, One::Uno)
    };
    let mut out = format!("{day_word} de {}", MONTHS[(month - 1) as usize]);
    if let Some(yv) = year {
        out.push_str(" de ");
        out.push_str(&cardinal(yv, One::Uno));
    }
    Some((end, out))
}

fn month_word_at(text: &[char], pos: usize) -> Option<(u64, usize)> {
    if !is_clear_before(text, pos, &[]) {
        return None;
    }
    let mut end = pos;
    while end < text.len() && is_alpha(text[end]) {
        end += 1;
    }
    if end == pos {
        return None;
    }
    let word = to_lower_string(&text[pos..end]);
    if let Some(m) = lookup_month(&word)
        && is_clear_after(text, end, &[])
    {
        return Some((m, end));
    }
    if text.get(end) == Some(&'.')
        && let Some(m) = lookup_month(&format!("{word}."))
    {
        return Some((m, end + 1));
    }
    None
}

fn year_after_month(text: &[char], pos: usize) -> Option<(u64, usize)> {
    let comma = text.get(pos) == Some(&',');
    let start = skip_space(text, if comma { pos + 1 } else { pos });
    if start == pos {
        return None;
    }
    let y = digits_at(text, start);
    if y.integer.len() != 4
        || !is_clear_after(text, y.end, &[])
        || is_digit_after(text, y.end, &['.', ','])
    {
        return None;
    }
    Some((y.value(), y.end))
}

fn try_month_date(text: &[char], pos: usize) -> Option<(usize, String)> {
    if is_digit(text[pos]) {
        if !is_clear_before(text, pos, &['.', ',', '/', '-']) {
            return None;
        }
        let d = digits_at(text, pos);
        let dv = d.value();
        if d.integer.len() > 2 || !(1..=31).contains(&dv) {
            return None;
        }
        let m_start = skip_space(text, d.end);
        if m_start == d.end {
            return None;
        }
        let (m, mut end) = month_word_at(text, m_start)?;
        let mut year = None;
        if let Some((yv, ye)) = year_after_month(text, end) {
            year = Some(yv);
            end = ye;
        }
        let day_word = if dv == 1 {
            "primero".to_string()
        } else {
            cardinal(dv, One::Uno)
        };
        let mut out = format!("{day_word} de {}", MONTHS[(m - 1) as usize]);
        if let Some(yv) = year {
            out.push_str(" de ");
            out.push_str(&cardinal(yv, One::Uno));
        }
        return Some((end, out));
    }

    let ctx = Context::new(text, pos, pos);
    if ctx.before(1) == "de" {
        return None;
    }
    let (m, m_end) = month_word_at(text, pos)?;
    let d_start = skip_space(text, m_end);
    if d_start == m_end || !text.get(d_start).is_some_and(|&c| is_digit(c)) {
        return None;
    }
    let d = digits_at(text, d_start);
    let dv = d.value();
    if d.integer.len() > 2 || !(1..=31).contains(&dv) || !is_clear_after(text, d.end, &[]) {
        return None;
    }
    let closed = is_sentence_end(text, d.end, false)
        || matches!(text.get(d.end), Some(',' | '.' | ';' | ')'));
    let maybe_year = year_after_month(text, d.end);
    if !closed && maybe_year.is_none() {
        return None;
    }
    let mut end = d.end;
    let day_word = if dv == 1 {
        "primero".to_string()
    } else {
        cardinal(dv, One::Uno)
    };
    let mut out = format!("{day_word} de {}", MONTHS[(m - 1) as usize]);
    if let Some((yv, ye)) = maybe_year {
        out.push_str(" de ");
        out.push_str(&cardinal(yv, One::Uno));
        end = ye;
    }
    Some((end, out))
}

fn try_phone(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', '-']) {
        return None;
    }
    let ctx = Context::new(text, pos, pos);
    let formats: &[(&[usize], char)] = &[
        (&[3, 3, 3], '-'),
        (&[3, 3, 3], ' '),
        (&[3, 3, 4], '-'),
        (&[4, 4], '-'),
    ];
    for &(groups, sep) in formats {
        if sep == ' ' && !PHONE_WORDS.contains(&ctx.before(1).as_str()) {
            continue;
        }
        let mut cur = pos;
        let mut ok = true;
        for (gi, &glen) in groups.iter().enumerate() {
            let end = digits_end(text, cur);
            if end - cur != glen {
                ok = false;
                break;
            }
            cur = end;
            if gi + 1 < groups.len() {
                if text.get(cur) != Some(&sep) {
                    ok = false;
                    break;
                }
                cur += 1;
            }
        }
        if !ok {
            continue;
        }
        if !is_clear_after(text, cur, &['-']) {
            continue;
        }
        // Reject year ranges like 1990-2000 for 4-4 format.
        if groups == [4, 4] {
            let y1 = parse_u64_digits(&text[pos..pos + 4].iter().collect::<String>()).unwrap_or(0);
            let y2 =
                parse_u64_digits(&text[pos + 5..pos + 9].iter().collect::<String>()).unwrap_or(0);
            if is_year_value(y1, 1800, 2100) && is_year_value(y2, 1800, 2100) {
                continue;
            }
        }
        let slice: String = text[pos..cur].iter().collect();
        return Some((cur, digits_words(&slice)));
    }
    None
}

fn try_prefixed_money(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let found = keys_at(text, pos, CURRENCY_KEYS);
    let mut matched_key = None;
    let mut num_start = 0usize;
    for (key, klen) in found {
        let is_word_code = key.chars().all(is_alpha);
        if is_word_code && !PREFIXED_CURRENCY_WORDS.contains(&key) {
            continue;
        }
        let after_key = pos + klen;
        let ns = if is_word_code {
            skip_space(text, after_key)
        } else {
            after_key
        };
        // Word codes like "Q" can be glued ("Q50") or spaced ("USD 2").
        if is_word_code
            && ns == after_key
            && !matches!(key, "Q" | "q")
            && text.get(ns).is_some_and(|&c| is_digit(c))
        {
            continue;
        }
        if text.get(ns).is_some_and(|&c| is_digit(c)) {
            matched_key = Some(key);
            num_start = ns;
            break;
        }
    }
    let key = matched_key?;
    let num = parse_number_at(text, num_start)?;

    // Q1 to Q9 are quarters.
    if (key == "Q" || key == "q") && num.integer.len() == 1 && num.fraction.is_empty() {
        return Some((
            num.end,
            format!("{key} {}", cardinal(num.value(), One::Uno)),
        ));
    }

    let mut end = num.end;
    let mut scale_word = None;
    let sc_start = skip_space(text, end);
    if sc_start > end {
        for (skey, sklen) in keys_at(text, sc_start, SCALE_KEYS) {
            if is_clear_after(text, sc_start + sklen, &[])
                && let Some(canon) = lookup_scale(skey)
                && canon != "k"
            {
                scale_word = Some(canon);
                end = sc_start + sklen;
                break;
            }
        }
    }
    let ctx = Context::new(text, pos, end);
    let rep = format_money(&num, key, scale_word, &ctx);
    Some((end, rep))
}

fn try_postfixed_money(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = parse_number_at(text, pos)?;
    let mut end = num.end;
    let mut scale_word = None;
    let sc_start = skip_space(text, end);
    if sc_start > end {
        for (skey, sklen) in keys_at(text, sc_start, SCALE_KEYS) {
            if is_clear_after(text, sc_start + sklen, &[])
                && let Some(canon) = lookup_scale(skey)
                && !matches!(skey, "k" | "K")
            {
                scale_word = Some(canon);
                end = sc_start + sklen;
                break;
            }
        }
    }

    let cur_start = skip_space(text, end);
    let mut cur_key = None;
    let mut cur_end = cur_start;
    for (key, klen) in keys_at(text, cur_start, CURRENCY_KEYS) {
        let is_word_code = key.chars().all(is_alpha);
        if is_word_code && cur_start == end {
            continue;
        }
        let ce = cur_start + klen;
        if is_clear_after(text, ce, &[]) {
            cur_key = Some(key);
            cur_end = ce;
            break;
        }
    }
    let key = cur_key?;
    let ctx = Context::new(text, pos, cur_end);
    let mut rep = format_money(&num, key, scale_word, &ctx);

    // Optional `/kg`, `/h`, etc.
    let mut final_end = cur_end;
    if text.get(cur_end) == Some(&'/') {
        let mut p_end = cur_end + 1;
        while p_end < text.len() && (is_alpha(text[p_end]) || matches!(text[p_end], '²' | '³')) {
            p_end += 1;
        }
        let p_key: String = text[cur_end + 1..p_end].iter().collect();
        if let Some(per) = lookup_per(&p_key)
            && is_clear_after(text, p_end, &[])
        {
            rep.push(' ');
            rep.push_str(per);
            final_end = p_end;
        }
    }
    Some((final_end, rep))
}

fn format_money(
    num: &Num,
    key: &str,
    scale_word: Option<&'static str>,
    ctx: &Context<'_>,
) -> String {
    let currency = lookup_currency(key).unwrap_or(Forms {
        one: "dólar",
        many: "dólares",
    });
    let one = if is_feminine_noun(first_word_str(currency.one)) {
        One::Una
    } else {
        One::Un
    };

    let after1 = ctx.after(1).to_lowercase();
    let after2 = ctx.after(2).to_lowercase();
    let next = if scale_word.is_some() && after1 == "de" {
        after2
    } else {
        after1
    };
    let named = next == first_word_str(currency.one)
        || next == first_word_str(currency.many)
        || next == "pesos";

    let places = num.fraction.len();
    if scale_word.is_none()
        && (places == 1 || places == 2)
        && let Some(cents) = lookup_cents(key)
    {
        let mult = if places == 1 { 10 } else { 1 };
        let n = parse_u64_digits(&num.fraction).unwrap_or(0) * mult;
        let cent_words = format!(
            "{} {}",
            cardinal(n, One::Un),
            if n == 1 { cents.one } else { cents.many }
        );
        if num.value() == 0 && n > 0 {
            return cent_words;
        }
        let whole = Num {
            integer: num.integer.clone(),
            grouped: num.grouped,
            ..Default::default()
        };
        let mut words = number_with(&whole, one);
        if !named {
            words.push(' ');
            words.push_str(if whole.is_one() {
                currency.one
            } else {
                currency.many
            });
        }
        if n == 0 {
            return words;
        }
        words.push_str(" con ");
        if n < 10 && !named {
            words.push_str(&cent_words);
        } else {
            words.push_str(&cardinal(n, One::Uno));
        }
        return words;
    }

    let words = if let Some(scale) = scale_word {
        let word = if scale == "mil" || num.is_one() {
            scale.to_string()
        } else {
            format!("{}ones", &scale[..scale.len() - "ón".len()])
        };
        format!("{} {word}", number_with(num, One::Un))
    } else {
        number_with(num, one)
    };

    if named {
        let needs_de = (words.ends_with("llón") || words.ends_with("llones"))
            && ctx.after(1).to_lowercase() != "de";
        if needs_de {
            format!("{words} de")
        } else {
            words
        }
    } else {
        let needs_de = scale_word.is_some_and(|s| s != "mil");
        let cur_form = if num.is_one() && scale_word.is_none() {
            currency.one
        } else {
            currency.many
        };
        if needs_de {
            format!("{words} de {cur_form}")
        } else {
            format!("{words} {cur_form}")
        }
    }
}

fn try_compact_time(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', ':']) {
        return None;
    }
    let mut end = pos;
    let mut nums = Vec::new();
    for letter in ['h', 'm', 's'] {
        let d_end = digits_end(text, end);
        let len = d_end - end;
        if len == 0 || len > 2 || (letter != 'h' && len != 2) || text.get(d_end) != Some(&letter) {
            if letter == 's' && nums.len() == 2 {
                break;
            }
            return None;
        }
        nums.push(parse_u64_digits(&text[end..d_end].iter().collect::<String>()).unwrap_or(0));
        end = d_end + 1;
    }
    if !is_clear_after(text, end, &[]) {
        return None;
    }
    if nums.len() == 3 && nums[2] == 0 {
        nums.pop();
    }
    let h = nums[0];
    let m = nums[1];
    let mut out = format!(
        "{} {} {} {}",
        cardinal(h, One::Una),
        if h == 1 { "hora" } else { "horas" },
        cardinal(m, One::Un),
        if m == 1 { "minuto" } else { "minutos" }
    );
    if nums.len() == 3 {
        let s = nums[2];
        out.push_str(&format!(
            " y {} {}",
            cardinal(s, One::Un),
            if s == 1 { "segundo" } else { "segundos" }
        ));
    }
    Some((end, out))
}

fn is_prime_char(c: char) -> bool {
    matches!(c, '\'' | '\u{2032}' | '\u{2019}' | '\u{00B4}')
}

fn is_double_prime_char(c: char) -> bool {
    matches!(c, '"' | '\u{2033}' | '\u{201D}')
}

fn try_prime(text: &[char], pos: usize, has_prime_cue: bool) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', ':', '°']) {
        return None;
    }
    // Skip `18°52'` (degrees-minutes).
    if pos > 0 && text[pos - 1] == '°' {
        return None;
    }
    let n1 = digits_at(text, pos);
    let mark1 = *text.get(n1.end)?;
    if !is_prime_char(mark1) {
        return None;
    }
    let mut end = n1.end + 1;
    let ctx = Context::new(text, pos, end);

    // Case 1: height `5'1"` or time `7'11"`
    if let Some(&c2) = text.get(end)
        && is_digit(c2)
    {
        let n2 = digits_at(text, end);
        let has_dp = text.get(n2.end).is_some_and(|&c| is_double_prime_char(c));
        let has_double_sq = text.get(n2.end) == Some(&'\'') && text.get(n2.end + 1) == Some(&'\'');
        if has_dp || has_double_sq {
            let dp_end = n2.end + if has_dp { 1 } else { 2 };
            if has_nearby_cue(&ctx, HEIGHT_CUES) {
                let feet = n1.value();
                let inches = n2.value();
                let out = format!(
                    "{} {} y {} {}",
                    cardinal(feet, One::Un),
                    if feet == 1 { "pie" } else { "pies" },
                    cardinal(inches, One::Una),
                    if inches == 1 { "pulgada" } else { "pulgadas" }
                );
                return Some((dp_end, out));
            }
            if has_prime_cue {
                let mins = n1.value();
                let secs = n2.value();
                let mut out = format!(
                    "{} {} {} {}",
                    cardinal(mins, One::Un),
                    if mins == 1 { "minuto" } else { "minutos" },
                    cardinal(secs, One::Un),
                    if secs == 1 { "segundo" } else { "segundos" }
                );
                let mut final_end = dp_end;
                if text.get(dp_end).is_some_and(|&c| is_digit(c)) {
                    let frac = digits_at(text, dp_end);
                    if frac.integer.len() == 3 {
                        out.push_str(&format!(
                            " y {} milésimas",
                            cardinal(frac.value(), One::Una)
                        ));
                        final_end = frac.end;
                    }
                }
                return Some((final_end, out));
            }
        }
    }

    // Case 2: lone `10'`, `(36' PT)` with minute cue
    if is_clear_after(text, end, &[]) && has_nearby_cue(&ctx, MINUTE_CUES) {
        let mins = n1.value();
        // Don't mistake `90's` for minutes!
        if text.get(end) == Some(&'s') {
            return None;
        }
        return Some((
            end,
            format!(
                "{} {}",
                cardinal(mins, One::Un),
                if mins == 1 { "minuto" } else { "minutos" }
            ),
        ));
    }

    // Also allow `(36' PT)` where `end` is followed by space then `PT`
    end = n1.end + 1;
    let _ = end;
    None
}

fn match_time_suffix(text: &[char], pos: usize) -> Option<(&'static str, usize)> {
    let sp = skip_space(text, pos);
    for &(key, klen) in &keys_at(text, sp, MORNING_SUFFIXES) {
        if is_clear_after(text, sp + klen, &[]) {
            return Some((key, sp + klen));
        }
    }
    for &(key, klen) in &keys_at(text, sp, EVENING_SUFFIXES) {
        if is_clear_after(text, sp + klen, &[]) {
            return Some((key, sp + klen));
        }
    }
    for &(key, klen) in &keys_at(text, sp, HOUR_SUFFIXES) {
        if is_clear_after(text, sp + klen, &[]) {
            return Some((key, sp + klen));
        }
    }
    None
}

fn try_time(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', ':']) {
        return None;
    }
    let h_num = digits_at(text, pos);
    if h_num.integer.is_empty() || h_num.integer.len() > 2 {
        return None;
    }
    let hours = h_num.value();
    let sep = text.get(h_num.end).copied();

    // Case A: bare hour + suffix (e.g. `19 h`, `9 a. m.`, `12 p. m.`)
    if !matches!(sep, Some(':' | '.'))
        || (sep == Some('.') && !text.get(h_num.end + 1).is_some_and(|&c| is_digit(c)))
    {
        let (suffix, end) = match_time_suffix(text, h_num.end)?;
        let is_hour = HOUR_SUFFIXES.contains(&suffix);
        let is_morning = MORNING_SUFFIXES.contains(&suffix);
        let is_evening = EVENING_SUFFIXES.contains(&suffix);
        if (is_morning || is_evening) && (hours == 0 || hours > 12) {
            return None;
        }
        let mut words = cardinal(hours, One::Una);
        if is_hour {
            words.push_str(if hours == 1 { " hora" } else { " horas" });
        } else if is_morning {
            words.push_str(if hours == 12 {
                " de la noche"
            } else {
                " de la mañana"
            });
        } else if is_evening {
            words.push_str(if hours == 12 {
                " del mediodía"
            } else if hours < 8 {
                " de la tarde"
            } else {
                " de la noche"
            });
        }
        if suffix.ends_with('.') && is_sentence_end(text, end, true) {
            words.push('.');
        }
        return Some((end, words));
    }

    let sep = sep?;
    let m_num = digits_at(text, h_num.end + 1);
    if m_num.integer.len() != 2 {
        return None;
    }
    let minutes = m_num.value();

    // Check HH:MM:SS
    if sep == ':' && text.get(m_num.end) == Some(&':') {
        let s_num = digits_at(text, m_num.end + 1);
        if s_num.integer.len() == 2 && is_clear_after(text, s_num.end, &[]) {
            let seconds = s_num.value();
            if hours > 23 || minutes > 59 || seconds > 59 {
                return None;
            }
            if minutes == 0 && seconds == 0 {
                return Some((s_num.end, cardinal(hours, One::Una)));
            }
            let unit = |n: u64, one: &str, many: &str| -> String {
                let g = if one == "hora" { One::Una } else { One::Un };
                format!("{} {}", cardinal(n, g), if n == 1 { one } else { many })
            };
            let mut out = format!(
                "{} {}",
                unit(hours, "hora", "horas"),
                unit(minutes, "minuto", "minutos")
            );
            if seconds != 0 {
                out.push_str(&format!(" y {}", unit(seconds, "segundo", "segundos")));
            }
            return Some((s_num.end, out));
        }
    }

    // Score like `marcador 3:2` already excluded by m_num.integer.len() == 2;
    // handle `3:2` single-digit scores in try_range_or_score.
    if hours > 23 || minutes > 59 {
        return None;
    }
    let mut end = m_num.end;
    let suffix_opt = match_time_suffix(text, end);
    let suffix = if let Some((s, se)) = suffix_opt {
        end = se;
        Some(s)
    } else {
        None
    };

    if !is_clear_after(text, end, &[':']) {
        return None;
    }
    // Reject version numbers like `3.15.2`
    if sep == '.'
        && text.get(m_num.end) == Some(&'.')
        && text.get(m_num.end + 1).is_some_and(|&c| is_digit(c))
    {
        return None;
    }

    let ctx = Context::new(text, pos, end);
    let prev = ctx.before(1);
    let next = ctx.after(1).to_lowercase();
    let is_zone = TIME_ZONES.contains(&next.as_str());
    let alone = is_head_empty(ctx.head()) && is_tail_empty(ctx.tail());
    let cue = TIME_WORDS.contains(&prev.as_str())
        || (prev == "a" && minutes.is_multiple_of(15))
        || is_zone
        || alone;
    if sep == '.' && suffix.is_none() && !cue {
        return None;
    }

    let is_hour = suffix.is_some_and(|s| HOUR_SUFFIXES.contains(&s));
    let is_morning = suffix.is_some_and(|s| MORNING_SUFFIXES.contains(&s));
    let is_evening = suffix.is_some_and(|s| EVENING_SUFFIXES.contains(&s));
    if (is_morning || is_evening) && (hours == 0 || hours > 12) {
        return None;
    }

    let mut words = cardinal(hours, One::Una);
    if minutes == 0 && is_hour {
        words.push_str(if hours == 1 { " hora" } else { " horas" });
    } else if minutes != 0 {
        words.push_str(" y ");
        if minutes == 15 {
            words.push_str("cuarto");
        } else if minutes == 30 {
            words.push_str("media");
        } else {
            words.push_str(&cardinal(minutes, One::Uno));
        }
    }
    if is_morning {
        words.push_str(if hours == 12 {
            " de la noche"
        } else {
            " de la mañana"
        });
    } else if is_evening {
        words.push_str(if hours == 12 {
            " del mediodía"
        } else if hours < 8 {
            " de la tarde"
        } else {
            " de la noche"
        });
    }
    if suffix.is_some_and(|s| s.ends_with('.')) && is_sentence_end(text, end, true) {
        words.push('.');
    }
    Some((end, words))
}

fn try_fraction(text: &[char], pos: usize) -> Option<(usize, String)> {
    let minus = text[pos] == '-'
        && is_clear_before(text, pos, &['.', ','])
        && text.get(pos + 1).is_some_and(|&c| is_digit(c));
    let start = if minus { pos + 1 } else { pos };
    if !minus && !is_clear_before(text, pos, &['.', ',', '/']) {
        return None;
    }

    // Try mixed number: `1 1/2` or `-2 1/3`
    let first = digits_at(text, start);
    if first.integer.is_empty() {
        return None;
    }

    let (whole_opt, num_num, den_num, mut end) = if text.get(first.end) == Some(&' ') {
        let f_start = first.end + 1;
        let num = digits_at(text, f_start);
        if !num.integer.is_empty() && text.get(num.end) == Some(&'/') {
            let den = parse_grouped_or_plain_digits(text, num.end + 1)?;
            (Some(first), num, den.0, den.1)
        } else {
            return None;
        }
    } else if text.get(first.end) == Some(&'/') {
        let (den, d_end) = parse_grouped_or_plain_digits(text, first.end + 1)?;
        (None, first, den, d_end)
    } else {
        return None;
    };

    if !is_clear_after(text, end, &['/']) || is_digit_after(text, end, &['.', ',']) {
        return None;
    }

    // Optional inch mark or unit right after fraction
    let mut unit_key: Option<&str> = None;
    let mut is_inch = false;
    let inch_hits = keys_at(text, end, INCH_MARKS);
    if let Some(&(mk, mklen)) = inch_hits.first() {
        unit_key = Some(mk);
        is_inch = true;
        end += mklen;
    } else {
        let u_start = skip_space(text, end);
        for (uk, uklen) in keys_at(text, u_start, UNIT_KEYS) {
            if uk == "°" || uk == "s" {
                continue;
            }
            if is_clear_after(text, u_start + uklen, &[]) {
                unit_key = Some(uk);
                end = u_start + uklen;
                break;
            }
        }
    }

    let a = num_num.value();
    let b = den_num.value();
    if b < 2 {
        return None;
    }

    let ctx = Context::new(text, pos, end);
    let prev = ctx.before(1);
    let mixed = whole_opt.is_some();

    if !mixed && unit_key.is_none() {
        if a == 24 && b == 7 {
            return Some((end, "veinticuatro siete".to_string()));
        }
        let year = a > 1 && is_year_value(b, 1900, 2099);
        let code = num_num.integer.starts_with('0')
            || ctx.tail().first() == Some(&'-')
            || ctx.head().last() == Some(&'-');
        let alone = is_head_empty(ctx.head()) && is_tail_empty(ctx.tail());
        if (a >= b && !alone) || year || code || is_number_word(&prev) {
            return None;
        }
        let one = one_of_context(&ctx);
        let mut words = if a == 1 && b == 2 && one != One::Uno {
            if one == One::Una {
                "media".to_string()
            } else {
                "medio".to_string()
            }
        } else {
            let next = ctx.after(1).to_lowercase();
            let parts = next == "parte" || next == "partes";
            let w = fraction_words(a, b, parts);
            let article = matches!(prev.as_str(), "el" | "del" | "al" | "un");
            if a == 1 && article && w.starts_with("un ") {
                w[3..].to_string()
            } else {
                w
            }
        };
        if minus {
            words = format!("menos {words}");
        }
        return Some((end, words));
    }

    if a >= b && !(mixed && unit_key.is_none()) {
        return None;
    }

    let unit_forms = unit_key.map(|uk| {
        if is_inch {
            INCH_FORMS
        } else {
            lookup_unit(uk).unwrap_or(INCH_FORMS)
        }
    });
    let one = match unit_forms {
        Some(uf) => {
            if is_feminine_noun(first_word_str(uf.one)) {
                One::Una
            } else {
                One::Un
            }
        }
        None => one_of_context(&ctx),
    };
    let half = a == 1 && b == 2;
    let frac = if half {
        if one == One::Una {
            "media".to_string()
        } else {
            "medio".to_string()
        }
    } else {
        fraction_words(a, b, false)
    };

    let mut out = if let Some(whole) = whole_opt {
        let w_str = number_with(&whole, one);
        if half && let Some(uf) = unit_forms {
            let mut u_word = if whole.is_one() {
                uf.one.to_string()
            } else {
                uf.many.to_string()
            };
            if let Some(p) = u_word.find(" por ") {
                u_word.insert_str(p, &format!(" y {frac}"));
            } else {
                u_word.push_str(&format!(" y {frac}"));
            }
            format!("{w_str} {u_word}")
        } else if let Some(uf) = unit_forms {
            format!("{w_str} y {frac} de {}", uf.one)
        } else {
            format!("{w_str} y {frac}")
        }
    } else {
        let uf = unit_forms?;
        let glued = is_inch && text.get(end).is_some_and(|&c| is_alpha(c));
        let mut s = if half {
            format!("{frac} {}", uf.one)
        } else {
            format!("{frac} de {}", uf.one)
        };
        if glued {
            s.push(' ');
        }
        s
    };

    if minus {
        out = format!("menos {out}");
    }
    Some((end, out))
}

fn parse_grouped_or_plain_digits(text: &[char], pos: usize) -> Option<(Num, usize)> {
    let d1_end = digits_end(text, pos);
    if d1_end == pos {
        return None;
    }
    let mut integer: String = text[pos..d1_end].iter().collect();
    let mut end = d1_end;
    let mut grouped = false;
    if text.get(end) == Some(&'.') && !integer.starts_with('0') && integer.len() <= 3 {
        let mut cursor = end;
        let mut groups = Vec::new();
        while text.get(cursor) == Some(&'.') {
            let gs = cursor + 1;
            let ge = digits_end(text, gs);
            if ge - gs != 3 {
                break;
            }
            groups.push(&text[gs..ge]);
            cursor = ge;
        }
        if !groups.is_empty() {
            for g in groups {
                for &c in g {
                    integer.push(c);
                }
            }
            end = cursor;
            grouped = true;
        }
    }
    Some((
        Num {
            integer,
            grouped,
            end,
            ..Default::default()
        },
        end,
    ))
}

fn try_ordinal(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = digits_at(text, pos);
    let n = num.value();
    if n == 0 || n >= 1_000_000 {
        return None;
    }

    // Try ordinal signs (may have optional space before º/ª).
    let after_num = num.end;
    let mut found_sign: Option<(&str, usize)> = None;
    if let Some(&(s, slen)) = keys_at(text, after_num, ORDINAL_SIGNS).first() {
        found_sign = Some((s, after_num + slen));
    }
    if found_sign.is_none()
        && text.get(after_num).is_some_and(|&c| is_space(c))
        && let Some(&(s, slen)) = keys_at(text, after_num + 1, ORDINAL_SIGNS).first()
        && (s == "º" || s == "ª")
    {
        found_sign = Some((s, after_num + 1 + slen));
    }

    if let Some((suffix, end)) = found_sign {
        if suffix == "°" && !is_ordinal_degree(text, pos, end) {
            return None;
        }
        if suffix != "°" && text.get(end).is_some_and(|&c| is_alnum(c)) {
            return None;
        }
        let ctx = Context::new(text, pos, end);
        let after = ctx.after(1).to_lowercase();
        let prev = ctx.before(1);
        let is_deg = suffix.ends_with('°');
        let has_article = ORDINAL_ARTICLES.contains(&prev.as_str());
        let fem_noun = if has_article {
            FEMININE_ORDINAL_ARTICLES.contains(&prev.as_str())
        } else {
            is_feminine_noun(&after)
        };
        let fem = suffix.ends_with('a') || suffix.ends_with('ª') || (is_deg && fem_noun);
        let mut words = ordinal(n, fem);
        let before_noun = is_deg && !fem_noun && ORDINAL_NOUNS.contains(&after.as_str());
        if suffix.ends_with("er") || suffix.ends_with("ᵉʳ") || before_noun {
            if words.ends_with("undécimo") {
                let len = words.len() - "undécimo".len();
                words.truncate(len);
                words.push_str("decimoprimero");
            }
            if words.ends_with("primero") || words.ends_with("tercero") {
                words.pop();
            }
        }
        if is_deg && text.get(end).is_some_and(|&c| is_alpha(c)) {
            words.push(' ');
        }
        return Some((end, words));
    }

    // Try ordinal letter suffixes (`1er`, `1.er`, `3ero`, `2da`, `5ta`).
    for &(suffix, slen) in &keys_at(text, after_num, ORDINAL_SUFFIXES) {
        let end = after_num + slen;
        if !is_clear_after(text, end, &[]) {
            continue;
        }
        let fem = suffix.ends_with('a');
        let mut words = ordinal(n, fem);
        if suffix.ends_with("er") {
            if words.ends_with("undécimo") {
                let len = words.len() - "undécimo".len();
                words.truncate(len);
                words.push_str("decimoprimero");
            }
            if words.ends_with("primero") || words.ends_with("tercero") {
                words.pop();
            }
        }
        return Some((end, words));
    }

    None
}

fn try_decade(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', '-']) {
        return None;
    }
    let num = digits_at(text, pos);
    if num.integer.is_empty() || num.integer.len() > 4 {
        return None;
    }
    let v = num.value();
    if !v.is_multiple_of(10) {
        return None;
    }
    let mut end = num.end;
    if text.get(end) == Some(&'\'') {
        end += 1;
    }
    if text.get(end) != Some(&'s') || !is_clear_after(text, end + 1, &[]) {
        return None;
    }
    Some((end + 1, format!("{}s", cardinal(v, One::Uno))))
}

fn try_roman(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['\'', '.', '-', '/']) {
        return None;
    }
    let mut end = pos;
    let is_lower_r = matches!(text[pos], 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm');
    if is_lower_r {
        while end < text.len() && matches!(text[end], 'i' | 'v' | 'x' | 'l' | 'c' | 'd' | 'm') {
            end += 1;
        }
        if end == pos || !is_clear_after(text, end, &['\'']) {
            return None;
        }
        let upper: String = text[pos..end]
            .iter()
            .map(|c| c.to_ascii_uppercase())
            .collect();
        let n = roman_value(&upper)?;
        let ctx = Context::new(text, pos, end);
        let prev = ctx.before(1);
        let year = prev.starts_with("siglo") || prev == "año";
        let name = ROMAN_NAMES.contains(&prev.as_str()) && upper.len() >= 3;
        let alone = is_head_empty(ctx.head()) && is_tail_empty(ctx.tail()) && upper.len() >= 3;
        if (upper.len() == 1 && !matches!(upper.as_str(), "I" | "V" | "X"))
            || !(year || name || alone)
        {
            return None;
        }
        let out = if alone {
            ordinal(n, false)
        } else if name {
            if n <= 10 {
                ordinal(n, FEMININE_ROMAN_NAMES.contains(&prev.as_str()))
            } else {
                cardinal(n, One::Uno)
            }
        } else if prev.starts_with("siglo") && n <= 10 {
            ordinal(n, false)
        } else {
            cardinal(n, One::Uno)
        };
        return Some((end, out));
    }

    while end < text.len() && matches!(text[end], 'I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M') {
        end += 1;
    }
    if end == pos || !is_clear_after(text, end, &['\'', '-', '/']) {
        return None;
    }
    let slice: String = text[pos..end].iter().collect();
    let n = roman_value(&slice)?;
    let ctx = Context::new(text, pos, end);
    if is_head_empty(ctx.head()) && is_tail_empty(ctx.tail()) {
        return Some((end, ordinal(n, false)));
    }
    let prev = ctx.before(1);
    let next = ctx.after(1).to_lowercase();

    if ROMAN_NAMES.contains(&prev.as_str()) {
        if n >= 1000 {
            return None;
        }
        let out = if n <= 10 {
            ordinal(n, FEMININE_ROMAN_NAMES.contains(&prev.as_str()))
        } else {
            cardinal(n, One::Uno)
        };
        return Some((end, out));
    }
    if ROMAN_AFTER.contains(&next.as_str()) {
        if n >= 1000 {
            return None;
        }
        let fem = FEMININE_ROMAN_NOUNS.contains(&next.as_str());
        let mut out = ordinal(n, fem);
        if !fem && (out.ends_with("primero") || out.ends_with("tercero")) {
            out.pop();
        }
        return Some((end, out));
    }
    if ROMAN_BEFORE.contains(&prev.as_str()) {
        let out = if (prev.starts_with("siglo") || prev == "vaticano") && n <= 10 {
            ordinal(n, false)
        } else {
            cardinal(n, One::Uno)
        };
        return Some((end, out));
    }

    // `el XI apóstol`: after article and before lowercase noun, only I/V/X
    let article = matches!(prev.as_str(), "el" | "la" | "los" | "las");
    let noun_raw = ctx.after(1);
    let noun =
        noun_raw.chars().next().is_some_and(is_lower) && !STOP_WORDS.contains(&next.as_str());
    if article && noun && slice.bytes().all(|b| matches!(b, b'I' | b'V' | b'X')) {
        let mut out = ordinal(n, prev == "la" || prev == "las");
        if out.ends_with("primero") || out.ends_with("tercero") {
            out.pop();
        }
        return Some((end, out));
    }

    None
}

fn try_version(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let mut cur = pos;
    let mut parts = Vec::new();
    loop {
        let n = digits_at(text, cur);
        if n.integer.is_empty() {
            return None;
        }
        parts.push(cardinal(n.value(), One::Uno));
        cur = n.end;
        if text.get(cur) == Some(&'.') && text.get(cur + 1).is_some_and(|&c| is_digit(c)) {
            cur += 1;
        } else {
            break;
        }
    }
    if parts.len() < 3 || !is_clear_after(text, cur, &[]) {
        return None;
    }
    Some((cur, parts.join(" punto ")))
}

fn try_range_or_score(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',', '-', ':']) {
        return None;
    }
    let n1 = digits_at(text, pos);
    if n1.integer.is_empty() {
        return None;
    }
    let sep = *text.get(n1.end)?;
    if sep != '-' && sep != ':' {
        return None;
    }
    let n2 = digits_at(text, n1.end + 1);
    if n2.integer.is_empty() || !is_clear_after(text, n2.end, &['-', ':']) {
        return None;
    }
    if sep == ':' {
        // Single-digit score like `marcador 3:2`
        if n2.integer.len() == 2 {
            return None; // Clock time handled in try_time
        }
        let ctx = Context::new(text, pos, n2.end);
        if is_sport_context(&ctx) {
            return Some((
                n2.end,
                format!(
                    "{} a {}",
                    cardinal(n1.value(), One::Uno),
                    cardinal(n2.value(), One::Uno)
                ),
            ));
        }
        return None;
    }

    // Hyphenated pair: `2-1`, `2-0`, `1-1`, `10-17`
    let v1 = n1.value();
    let v2 = n2.value();
    let ctx = Context::new(text, pos, n2.end);
    let score =
        (v1 >= v2 && is_sport_context(&ctx)) || (v1 <= 9 && v2 <= 9 && is_sport_context(&ctx));
    let joiner = if score { " a " } else { "-" };
    Some((
        n2.end,
        format!(
            "{}{joiner}{}",
            cardinal(v1, One::Uno),
            cardinal(v2, One::Uno)
        ),
    ))
}

fn try_percent(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = parse_number_at(text, pos)?;
    let sp = skip_space(text, num.end);
    let sym = *text.get(sp)?;
    let word = match sym {
        '%' => "por ciento",
        '‰' => "por mil",
        _ => return None,
    };
    Some((sp + 1, format!("{} {word}", number_with(&num, One::Uno))))
}

fn try_unit(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = parse_number_at(text, pos)?;
    let u_start = skip_space(text, num.end);
    for (uk, uklen) in keys_at(text, u_start, UNIT_KEYS) {
        let u_end = u_start + uklen;
        if uk == "°" && is_ordinal_degree(text, pos, u_end) {
            return None;
        }
        // Leave `18°52'` for raw degrees-minutes output.
        if uk == "°" && text.get(u_end).is_some_and(|&c| is_digit(c)) {
            return None;
        }
        // `4 s` and `300 K` need space; `6s`, `60s`, `4K` do not match seconds/kelvin.
        if (uk == "s" || uk == "K") && u_start == num.end {
            continue;
        }
        if !is_clear_after(text, u_end, &[]) {
            continue;
        }
        let forms = lookup_unit(uk)?;
        let one = if forms.one.starts_with("por ") {
            One::Uno
        } else if is_feminine_noun(first_word_str(forms.one)) {
            One::Una
        } else {
            One::Un
        };
        let u_word = if num.is_one() { forms.one } else { forms.many };
        return Some((u_end, format!("{} {u_word}", number_with(&num, one))));
    }
    None
}

fn try_scale(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = parse_number_at(text, pos)?;
    let s_start = skip_space(text, num.end);
    for (sk, sklen) in keys_at(text, s_start, SCALE_KEYS) {
        let s_end = s_start + sklen;
        if !is_clear_after(text, s_end, &[]) {
            continue;
        }
        let ctx = Context::new(text, pos, s_end);
        if (sk == "k" || sk == "K") && !is_counted_noun(&ctx) {
            return None;
        }
        let canon = lookup_scale(sk)?;
        let word = if canon == "mil" || num.is_one() {
            canon.to_string()
        } else {
            format!("{}ones", &canon[..canon.len() - "ón".len()])
        };
        return Some((s_end, format!("{} {word}", number_with(&num, One::Un))));
    }
    None
}

fn try_signed_minus(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !text.get(pos + 1).is_some_and(|&c| is_digit(c)) {
        return None;
    }
    let ctx = Context::new(text, pos, pos + 1);
    let prev = ctx.before(1);
    let before_char = pos.checked_sub(1).and_then(|i| text.get(i).copied());

    // Keep hyphen as pause/connector after a capitalized word/acronym like `Portugal -2015`, `COVID -19`,
    // except after a timezone like `GMT -4`.
    let is_tz = TIME_ZONES.contains(&prev.as_str());
    let glued_to_word = before_char.is_some_and(is_alnum);
    if glued_to_word {
        return None;
    }
    let prev_is_content_word = if let Some(b) = before_char
        && is_space(b)
    {
        !prev.is_empty() && !STOP_WORDS.contains(&prev.as_str()) && !is_tz
    } else {
        false
    };
    if prev_is_content_word {
        return None;
    }

    // If it precedes a unit (`-8° c`) or generic number (`-5`, `GMT -4`), say `menos `.
    if let Some((end, rest)) = try_unit(text, pos + 1) {
        return Some((end, format!("menos {rest}")));
    }
    if let Some((end, rest)) = try_generic_number(text, pos + 1) {
        return Some((end, format!("menos {rest}")));
    }
    None
}

fn try_plus_pair(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let n1 = digits_at(text, pos);
    if n1.integer.is_empty() {
        return None;
    }
    let sp1 = skip_space(text, n1.end);
    if text.get(sp1) != Some(&'+') {
        return None;
    }
    let sp2 = skip_space(text, sp1 + 1);
    let n2 = digits_at(text, sp2);
    if n2.integer.is_empty() || !is_clear_after(text, n2.end, &[]) {
        return None;
    }
    Some((
        n2.end,
        format!(
            "{} más {}",
            cardinal(n1.value(), One::Uno),
            cardinal(n2.value(), One::Uno)
        ),
    ))
}

fn try_generic_number(text: &[char], pos: usize) -> Option<(usize, String)> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let num = parse_number_at(text, pos)?;
    let ctx = Context::new(text, pos, num.end);
    let prev = ctx.before(1);

    // `05 de mayo`: leading-zero day
    if num.fraction.is_empty()
        && num.integer.len() == 2
        && num.integer.starts_with('0')
        && ctx.after(1).to_lowercase() == "de"
        && lookup_month(&ctx.after(2).to_lowercase()).is_some()
    {
        let day = num.value();
        if (1..=31).contains(&day) {
            return Some((num.end, cardinal(day, One::Uno)));
        }
    }

    // `extensión 12`: digit by digit
    if prev == "extensión" && num.fraction.is_empty() && num.integer.len() > 1 {
        return Some((num.end, digits_words(&num.integer)));
    }

    let is_year = YEAR_WORDS.contains(&prev.as_str())
        && num.integer.len() == 4
        && num.fraction.is_empty()
        && !num.grouped
        && is_year_value(num.value(), 1000, 2099);
    let one = if is_year || is_number_word(&prev) {
        One::Uno
    } else {
        one_of_context(&ctx)
    };
    let mut out = number_with(&num, one);
    // Keep a space before a standalone unit-like uppercase suffix such as `4K` -> `cuatro K`.
    if matches!(text.get(num.end), Some('K' | 'k')) && is_clear_after(text, num.end + 1, &[]) {
        out.push(' ');
    }
    Some((num.end, out))
}
