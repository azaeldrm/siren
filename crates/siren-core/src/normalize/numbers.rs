//! Number scanning, pattern matching, and English spoken-word rendering.

use super::spans::Doc;
use super::tables::{
    ALL_UNIT_KEYS, CURRENCY_ISO_CODES, CURRENCY_KEYS, CURRENCY_SIGNS, DECADE_SUFFIXES, Forms,
    GROUP_SCALES, MONTHS, MULTI_CHAR_UNIT_KEYS, NON_SINGLE_UPPER_UNIT_KEYS, ONES, ORDINAL_SUFFIXES,
    PER_KEYS, PREFIX_CURRENCY_KEYS, SCALE_KEYS, SCALE_WORDS, SINGLE_UPPER_UNIT_KEYS, TENS,
    TIME_SUFFIXES, TIME_ZONES, irregular_ordinal, is_amount_word, is_era, is_irregular_plural,
    is_month_word, is_range_word, is_roman_after, is_roman_before, is_roman_name, is_spelling_word,
    is_stop_word, is_time_word, is_year_cue, lookup_cents, lookup_currency, lookup_per,
    lookup_scale, lookup_unit, named_fraction,
};
use super::text_util::{
    CLOSING_QUOTES, Context, DOUBLE_PRIMES, PRIMES, PUNCTUATION, contains_char, digits_end,
    first_word, is_alpha, is_clear_after, is_clear_before, is_digit, is_digit_after, is_latin,
    is_lower, is_sentence_end, is_space, is_upper, is_word, join_non_empty, keys_at, last_word,
    skip_space, starts_with_str, strip_punct, to_lower_char, to_lower_string,
};

#[derive(Clone, Debug, Default)]
struct Number {
    span_begin: usize,
    span_end: usize,
    integer: String,
    fraction: String,
    decimal_mark: Option<char>,
    grouped: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    Date,
    InternationalPhone,
    Phone,
    Version,
    Difference,
    Sum,
    Range,
    Dimension,
    Sign,
    Rating,
    Fraction,
    Time,
    Score,
    Money,
    Scale,
    Percent,
    Unit,
    Ordinal,
    Decade,
    Roman,
    Compound,
    Code,
    Number,
}

#[derive(Clone, Debug)]
struct Match {
    kind: Kind,
    begin: usize,
    end: usize,
    numbers: Vec<Number>,
    unit: String,
    scale: String,
    suffix: String,
    separator: Option<char>,
    text: String,
}

// --- Number word synthesis ---

fn cardinal(n: u64) -> String {
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let rem = n % 10;
        let tens = TENS[(n / 10) as usize];
        if rem == 0 {
            tens.to_string()
        } else {
            format!("{tens}-{}", ONES[rem as usize])
        }
    } else if n < 1000 {
        let rem = n % 100;
        let h = ONES[(n / 100) as usize];
        if rem == 0 {
            format!("{h} hundred")
        } else {
            format!("{h} hundred {}", cardinal(rem))
        }
    } else {
        for &(val, word) in SCALE_WORDS {
            if n >= val {
                let rem = n % val;
                if rem == 0 {
                    return format!("{} {word}", cardinal(n / val));
                } else {
                    return format!("{} {word} {}", cardinal(n / val), cardinal(rem));
                }
            }
        }
        String::new()
    }
}

fn ordinal(n: u64) -> String {
    let mut words = cardinal(n);
    let start = words.rfind([' ', '-']).map_or(0, |idx| idx + 1);
    let last = words[start..].to_string();
    words.truncate(start);
    if let Some(irr) = irregular_ordinal(&last) {
        words.push_str(irr);
    } else if let Some(stem) = last.strip_suffix('y') {
        words.push_str(stem);
        words.push_str("ieth");
    } else {
        words.push_str(&last);
        words.push_str("th");
    }
    words
}

fn day_of(day: u64, after_the: bool) -> String {
    if after_the {
        format!("{} of", ordinal(day))
    } else {
        format!("the {} of", ordinal(day))
    }
}

fn pairs(n: u64) -> String {
    let high = n / 100;
    let low = n % 100;
    if n >= 1000 && n % 1000 < 10 {
        return cardinal(n);
    }
    if low == 0 {
        return format!("{} hundred", cardinal(high));
    }
    if low < 10 {
        format!("{} oh {}", cardinal(high), ONES[low as usize])
    } else {
        format!("{} {}", cardinal(high), cardinal(low))
    }
}

fn digits_words(s: &str) -> String {
    let mut words = Vec::with_capacity(s.len());
    for c in s.chars() {
        if is_digit(c) {
            words.push(ONES[(c as usize) - ('0' as usize)].to_string());
        }
    }
    join_non_empty(&words, " ")
}

fn parse_value(s: &str) -> Option<u64> {
    if s.is_empty() || s.len() > 18 {
        return None;
    }
    let mut val = 0u64;
    for b in s.bytes() {
        if !b.is_ascii_digit() {
            return None;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u64)?;
    }
    Some(val)
}

fn num_value(n: &Number) -> u64 {
    parse_value(&n.integer).unwrap_or(0)
}

fn amount_words(n: &Number) -> String {
    let leading_zero = n.integer.len() > 1 && n.integer.starts_with('0');
    match (parse_value(&n.integer), leading_zero) {
        (Some(v), false) => cardinal(v),
        _ => {
            if n.grouped
                && !n.integer.starts_with('0')
                && n.integer.len() <= 3 * (GROUP_SCALES.len() + 1)
            {
                groups_words(&n.integer)
            } else {
                digits_words(&n.integer)
            }
        }
    }
}

fn groups_words(digits: &str) -> String {
    let mut words = Vec::new();
    let rem = digits.len() % 3;
    let first = if rem == 0 { 3 } else { rem };
    let count = (digits.len() - first) / 3;
    let mut start = 0usize;
    let mut index = count;
    while start < digits.len() {
        let len = if start == 0 { first } else { 3 };
        let Some(slice) = digits.get(start..start + len) else {
            break;
        };
        let group = parse_value(slice).unwrap_or(0);
        if group != 0 {
            if index > 0
                && let Some(&scale) = GROUP_SCALES.get(index - 1)
            {
                words.push(format!("{} {scale}", cardinal(group)));
            } else {
                words.push(cardinal(group));
            }
        }
        start += len;
        if index == 0 {
            break;
        }
        index -= 1;
    }
    join_non_empty(&words, " ")
}

fn plural_word(word: &str) -> String {
    if let Some(stem) = word.strip_suffix('y') {
        format!("{stem}ies")
    } else if word.ends_with('x') {
        format!("{word}es")
    } else {
        format!("{word}s")
    }
}

fn ampm(suffix: &str) -> String {
    let trimmed = suffix.trim_end_matches('.');
    let base = trimmed.to_ascii_lowercase();
    let lowercase = !suffix.chars().any(is_upper);
    if lowercase && (base == "am" || base == "pm") {
        if base == "am" {
            "a.m.".to_string()
        } else {
            "p.m.".to_string()
        }
    } else {
        suffix.to_string()
    }
}

// --- Scanning helpers ---

fn digits_at(text: &[char], pos: usize) -> Number {
    let end = digits_end(text, pos);
    let integer: String = text.get(pos..end).unwrap_or(&[]).iter().collect();
    Number {
        span_begin: pos,
        span_end: end,
        integer,
        fraction: String::new(),
        decimal_mark: None,
        grouped: false,
    }
}

fn numbers_at(text: &[char], pos: usize, group: &[char], decimal: &[char]) -> Vec<Number> {
    let run = digits_end(text, pos).saturating_sub(pos);
    if run == 0 {
        return Vec::new();
    }

    let mut integers = Vec::new();
    if run <= 3 {
        let mut end = pos + run;
        let sep = text.get(end).copied().unwrap_or('\0');
        while end + 3 < text.len()
            && text.get(end) == Some(&sep)
            && contains_char(group, sep)
            && digits_end(text, end + 1) >= end + 4
        {
            end += 4;
        }
        // Indian grouping: 12,34,56,789
        if end == pos + run && run <= 2 {
            let mut pairs_end = end;
            while pairs_end + 3 < text.len()
                && text.get(pairs_end) == Some(&',')
                && digits_end(text, pairs_end + 1) == pairs_end + 3
            {
                pairs_end += 3;
            }
            if pairs_end > end
                && pairs_end + 3 < text.len()
                && text.get(pairs_end) == Some(&',')
                && digits_end(text, pairs_end + 1) == pairs_end + 4
            {
                end = pairs_end + 4;
            }
        }
        let complete = end > pos + run
            && !is_digit_after(text, end, &[])
            && !(text.get(end) == Some(&sep) && is_digit_after(text, end + 1, &[]));
        if complete {
            let digits: String = text
                .get(pos..end)
                .unwrap_or(&[])
                .iter()
                .copied()
                .filter(|&c| is_digit(c))
                .collect();
            integers.push(Number {
                span_begin: pos,
                span_end: end,
                integer: digits,
                fraction: String::new(),
                decimal_mark: None,
                grouped: true,
            });
        }
    }
    integers.push(digits_at(text, pos));

    let mut numbers = Vec::new();
    for int in integers {
        let end = int.span_end;
        if let Some(&mark) = text.get(end)
            && contains_char(decimal, mark)
            && is_digit_after(text, end + 1, &[])
        {
            let frac_end = digits_end(text, end + 1);
            let frac: String = text.get(end + 1..frac_end).unwrap_or(&[]).iter().collect();
            let num = if !int.grouped
                && int.integer.len() <= 3
                && frac.len() == 3
                && contains_char(group, mark)
            {
                Number {
                    span_begin: int.span_begin,
                    span_end: frac_end,
                    integer: format!("{}{frac}", int.integer),
                    fraction: String::new(),
                    decimal_mark: None,
                    grouped: true,
                }
            } else {
                Number {
                    span_begin: int.span_begin,
                    span_end: frac_end,
                    integer: int.integer.clone(),
                    fraction: frac,
                    decimal_mark: Some(mark),
                    grouped: int.grouped,
                }
            };
            numbers.push(num);
        }
        numbers.push(int);
    }
    numbers
}

fn amounts_at(text: &[char], pos: usize) -> Vec<Vec<Number>> {
    let mut amounts = Vec::new();
    if !is_clear_before(text, pos, &['.', ',', '-']) {
        return amounts;
    }
    let firsts = numbers_at(text, pos, &[','], &['.']);
    for first in &firsts {
        let hyphen = first.span_end;
        if text.get(hyphen) == Some(&'-') {
            for last in numbers_at(text, hyphen + 1, &[','], &['.']) {
                amounts.push(vec![first.clone(), last]);
            }
        }
    }
    for first in firsts {
        amounts.push(vec![first]);
    }
    let apart = pos == 0 || matches!(text.get(pos - 1), Some(&c) if is_space(c));
    if amounts.is_empty()
        && apart
        && text.get(pos) == Some(&'.')
        && is_digit_after(text, pos + 1, &[])
    {
        let end = digits_end(text, pos + 1);
        let frac: String = text.get(pos + 1..end).unwrap_or(&[]).iter().collect();
        amounts.push(vec![Number {
            span_begin: pos,
            span_end: end,
            integer: String::new(),
            fraction: frac,
            decimal_mark: Some('.'),
            grouped: false,
        }]);
    }
    amounts
}

fn after_currency(text: &[char], start: usize) -> bool {
    let sign = if start > 0 && text.get(start - 1) == Some(&' ') {
        start - 1
    } else {
        start
    };
    if sign > 0
        && let Some(&c) = text.get(sign - 1)
        && contains_char(CURRENCY_SIGNS, c)
    {
        return true;
    }
    if sign < start
        && sign >= 3
        && (sign == 3 || !matches!(text.get(sign - 4), Some(&c) if is_word(c)))
    {
        let code: String = text.get(sign - 3..sign).unwrap_or(&[]).iter().collect();
        if CURRENCY_ISO_CODES.contains(&code.as_str()) {
            return true;
        }
    }
    false
}

fn digits_start(text: &[char], mut end: usize) -> usize {
    while end > 0 && matches!(text.get(end - 1), Some(&c) if is_digit(c)) {
        end -= 1;
    }
    end
}

fn small_value(s: &str) -> u32 {
    let mut v = 0u32;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            v = v.saturating_mul(10).saturating_add((b - b'0') as u32);
        }
    }
    v
}

fn is_spoken_digits(n: &Number, longest: usize) -> bool {
    (n.integer.len() > 1 && n.integer.starts_with('0'))
        || (n.integer.len() >= longest && !n.grouped && !n.integer.ends_with("000"))
}

fn fraction_of(m: &Match) -> (u64, u64) {
    let len = m.numbers.len();
    if len < 2 {
        return (0, 0);
    }
    (
        num_value(&m.numbers[len - 2]),
        num_value(&m.numbers[len - 1]),
    )
}

fn double_prime_at(text: &[char], pos: usize) -> usize {
    if matches!(text.get(pos), Some(&c) if contains_char(DOUBLE_PRIMES, c)) {
        return 1;
    }
    if matches!(text.get(pos), Some(&c) if contains_char(PRIMES, c))
        && matches!(text.get(pos + 1), Some(&c) if contains_char(PRIMES, c))
    {
        return 2;
    }
    0
}

fn prime_at(text: &[char], pos: usize) -> bool {
    matches!(text.get(pos), Some(&c) if contains_char(PRIMES, c)) && double_prime_at(text, pos) == 0
}

#[derive(Default)]
struct Quotes {
    curly: i32,
    straight: bool,
}

fn inch_mark_in(text: &[char], pos: usize, quotes: &Quotes) -> bool {
    let next = pos + double_prime_at(text, pos);
    if matches!(text.get(next), Some(&c) if contains_char(CLOSING_QUOTES, c)) {
        return true;
    }
    let mut start = pos;
    while start > 0 {
        let prev = text[start - 1];
        let is_sep = (prev == '.' || prev == ',')
            && start > 1
            && matches!(text.get(start - 2), Some(&c) if is_digit(c))
            && matches!(text.get(start), Some(&c) if is_digit(c));
        if is_digit(prev) || is_sep {
            start -= 1;
        } else {
            break;
        }
    }
    let feet = if start > 0 && matches!(text.get(start - 1), Some(&c) if is_space(c)) {
        start - 1
    } else {
        start
    };
    if feet > 1
        && matches!(text.get(feet - 1), Some(&c) if contains_char(PRIMES, c))
        && matches!(text.get(feet - 2), Some(&c) if is_digit(c))
    {
        return true;
    }
    if quotes.curly > 0 || quotes.straight {
        return false;
    }
    if text.get(pos) == Some(&'\u{2033}') {
        return true;
    }
    let digits_slice = text.get(start..pos).unwrap_or(&[]);
    let mut word_end = start;
    while word_end > 0 && matches!(text.get(word_end - 1), Some(&c) if is_space(c)) {
        word_end -= 1;
    }
    let mut word_start = word_end;
    while word_start > 0 && matches!(text.get(word_start - 1), Some(&c) if is_alpha(c)) {
        word_start -= 1;
    }
    let name = text.get(word_start..word_end).unwrap_or(&[]);
    let named = word_end < start
        && name.first().is_some_and(|&c| is_upper(c))
        && name.iter().any(|&c| is_lower(c));
    let small = !digits_slice.is_empty()
        && digits_slice.len() <= 2
        && digits_slice.iter().all(|&c| is_digit(c))
        && (digits_slice.len() == 1 || matches!(digits_slice.first(), Some('0' | '1')));
    !(named && small)
}

const QUOTE_LOOKBACK: usize = 512;
const SIGN_JOIN_LOOKAHEAD: usize = 128;

fn quote_window_start(text: &[char], pos: usize) -> usize {
    let floor = pos.saturating_sub(QUOTE_LOOKBACK);
    let mut start = pos;
    while start > floor && text[start - 1] != '\n' {
        start -= 1;
    }
    start
}

fn scan_quotes(text: &[char], pos: usize) -> (Quotes, bool) {
    let mut quotes = Quotes::default();
    let mut i = quote_window_start(text, pos);
    while i < pos {
        let c = text[i];
        let len = double_prime_at(text, i);
        let digit = i > 0 && matches!(text.get(i - 1), Some(&p) if is_digit(p));
        if len > 0 && digit {
            if !inch_mark_in(text, i, &quotes) {
                if quotes.curly > 0 {
                    quotes.curly -= 1;
                } else {
                    quotes.straight = false;
                }
            }
            i += len;
            continue;
        }
        if matches!(c, '\u{201E}' | '\u{00AB}') || (c == '\u{201C}' && quotes.curly == 0) {
            quotes.curly += 1;
        } else if matches!(c, '\u{201C}' | '\u{201D}' | '\u{00BB}' | '\u{2033}') && quotes.curly > 0
        {
            quotes.curly -= 1;
        } else if (c == '"' || len == 2) && (!digit || quotes.straight) {
            quotes.straight = !quotes.straight;
        }
        i += if len == 2 { 2 } else { 1 };
    }
    let inch = pos > 0
        && pos < text.len()
        && double_prime_at(text, pos) > 0
        && matches!(text.get(pos - 1), Some(&c) if is_digit(c))
        && inch_mark_in(text, pos, &quotes);
    (quotes, inch)
}

fn is_inch_mark(text: &[char], pos: usize) -> bool {
    double_prime_at(text, pos) > 0 && scan_quotes(text, pos).1
}

fn in_double_quotation(text: &[char], pos: usize) -> bool {
    let q = scan_quotes(text, pos).0;
    q.curly > 0 || q.straight
}

fn in_single_quotation(text: &[char], pos: usize) -> bool {
    let mut open = 0i32;
    let start = quote_window_start(text, pos);
    for i in start..pos {
        let Some(&c) = text.get(i) else {
            break;
        };
        let spaced = i == 0 || matches!(text.get(i - 1), Some(&p) if is_space(p) || p == '(');
        let word = matches!(text.get(i + 1), Some(&n) if is_word(n));
        if c == '\u{2018}' || (matches!(c, '\'' | '\u{2019}' | '\u{00B4}') && spaced && word) {
            open += 1;
        } else if matches!(c, '\'' | '\u{2019}' | '\u{2032}' | '\u{00B4}')
            && !spaced
            && !word
            && open > 0
        {
            open -= 1;
        }
    }
    open > 0
}

fn roman_value(numeral: &str) -> Option<u64> {
    if numeral.is_empty() || numeral.len() > 15 {
        return None;
    }
    let digit = |c: char| -> Option<i64> {
        match c {
            'I' => Some(1),
            'V' => Some(5),
            'X' => Some(10),
            'L' => Some(50),
            'C' => Some(100),
            'D' => Some(500),
            'M' => Some(1000),
            _ => None,
        }
    };
    let chars: Vec<char> = numeral.chars().collect();
    let mut val = 0i64;
    for i in 0..chars.len() {
        let d = digit(chars[i])?;
        let next = chars.get(i + 1).and_then(|&c| digit(c)).unwrap_or(0);
        if next > d {
            val -= d;
        } else {
            val += d;
        }
    }
    if val <= 0 || val >= 4000 {
        return None;
    }
    const ROMAN_PAIRS: &[(u64, &str)] = &[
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
    let mut rest = val as u64;
    let mut canonical = String::new();
    for &(rv, sym) in ROMAN_PAIRS {
        while rest >= rv {
            canonical.push_str(sym);
            rest -= rv;
        }
    }
    (canonical == numeral).then_some(val as u64)
}

#[derive(Clone, Copy)]
enum RomanRole {
    Name,
    Before,
    After,
}

fn roman_role(m: &Match, ctx: &Context<'_>) -> Option<RomanRole> {
    let head = ctx.head();
    let mut start = head.len();
    while start > 0 && is_space(head[start - 1]) {
        start -= 1;
    }
    let last_non_ws = start;
    while start > 0 && !is_space(head[start - 1]) {
        start -= 1;
    }
    let capitalized = matches!(head.get(start), Some(&c) if is_upper(c));
    let adjacent = last_non_ws > 0 && is_alpha(head[last_non_ws - 1]);

    let tail = ctx.tail();
    let mut next = usize::from(tail.first() == Some(&'.'));
    while matches!(tail.get(next), Some(&c) if is_space(c)) {
        next += 1;
    }
    let dotted = m.suffix == "." || tail.first() == Some(&'.');
    let numeral_len = m
        .numbers
        .first()
        .map_or(0, |n| n.span_end.saturating_sub(n.span_begin));
    let initial = numeral_len == 1 && dotted && matches!(tail.get(next), Some(&c) if is_upper(c));

    let prev = ctx.before(1);
    if adjacent && capitalized && !initial && is_roman_name(&prev) {
        return Some(RomanRole::Name);
    }
    if adjacent && is_roman_before(&prev) {
        return Some(RomanRole::Before);
    }
    if is_roman_after(&ctx.after(1).to_ascii_lowercase()) {
        return Some(RomanRole::After);
    }
    None
}

fn code_parts(code: &str) -> Vec<&str> {
    let bytes = code.as_bytes();
    let mut parts = Vec::new();
    let is_mark = |c: char| matches!(c, '\'' | '.' | '-');
    let chars: Vec<(usize, char)> = code.char_indices().collect();
    let mut idx = 0usize;
    while idx < chars.len() {
        let (start_b, c) = chars[idx];
        let mut end_idx = idx + 1;
        if is_digit(c) {
            while end_idx < chars.len() && is_digit(chars[end_idx].1) {
                end_idx += 1;
            }
            if end_idx + 1 < chars.len()
                && chars[end_idx].1 == '.'
                && is_digit(chars[end_idx + 1].1)
            {
                end_idx += 1;
                while end_idx < chars.len() && is_digit(chars[end_idx].1) {
                    end_idx += 1;
                }
            }
        } else if c == '.' && idx + 1 < chars.len() && is_digit(chars[idx + 1].1) {
            while end_idx < chars.len() && is_digit(chars[end_idx].1) {
                end_idx += 1;
            }
        } else if !is_mark(c) {
            while end_idx < chars.len() && !is_digit(chars[end_idx].1) && !is_mark(chars[end_idx].1)
            {
                end_idx += 1;
            }
        }
        let end_b = if end_idx < chars.len() {
            chars[end_idx].0
        } else {
            bytes.len()
        };
        if let Some(part) = code.get(start_b..end_b) {
            parts.push(part);
        }
        idx = end_idx;
    }
    parts
}

// --- Cues ---

struct Cues {
    after_month: bool,
    counted: bool,
    attributive: bool,
    before_month: bool,
    after_the: bool,
    era: bool,
    amount: bool,
    spelled: bool,
    alone: bool,
}

fn is_adverb(word: &str) -> bool {
    word.len() > 6
        && (word.ends_with("ally")
            || word.ends_with("ively")
            || word.ends_with("fully")
            || word.ends_with("ously")
            || word.ends_with("ately"))
}

fn is_plural_noun(word: &str) -> bool {
    is_irregular_plural(word)
        || (word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") && !is_stop_word(word))
}

fn cues_of(m: &Match, ctx: &Context<'_>) -> Cues {
    let previous = ctx.before(1);
    let next = ctx.after(1);
    let next_lower = to_lower_string(&next.chars().collect::<Vec<_>>());
    let plural_noun = is_plural_noun(&next_lower);

    let written = last_word(ctx.head());
    let no_trailing_punct = written
        .last()
        .is_some_and(|&c| !contains_char(PUNCTUATION, c));
    let name = strip_punct(written);
    let common = matches!(previous.as_str(), "may" | "march" | "mar");
    let day = ctx.before(2);
    let range_end = previous == "to"
        && day.len() == 1
        && day.chars().next().is_some_and(is_digit)
        && is_month_word(&ctx.before(3));
    let after_month = range_end
        || (is_month_word(&previous)
            && no_trailing_punct
            && (!common || name.first().is_some_and(|&c| is_upper(c))));
    let year_cue = is_year_cue(&previous) || after_month;

    let tail = ctx.tail();
    let first_after = first_word(tail);
    let closed = !first_after.is_empty() && strip_punct(first_after).len() != first_after.len();
    let following = ctx.after(2);
    let common_month = matches!(next_lower.as_str(), "may" | "march" | "mar");
    let lowercase_month = !common_month || following.chars().next().is_some_and(is_digit);
    let month = tail.len() > 1
        && tail[0] == ' '
        && is_alpha(tail[1])
        && (is_upper(tail[1]) || lowercase_month)
        && is_month_word(&next_lower)
        && (closed || !following.chars().next().is_some_and(is_upper));

    let head = ctx.head();
    let in_range = matches!(head.last(), Some('/' | '-'));

    let prev2 = ctx.before(2);
    Cues {
        after_month,
        counted: plural_noun && !year_cue,
        attributive: next.chars().next().is_some_and(is_alpha)
            && !is_stop_word(&next_lower)
            && !starts_with_str(tail, 0, " (")
            && !next_lower.ends_with("ed")
            && !next_lower.ends_with("ing")
            && !is_adverb(&next_lower),
        before_month: month,
        after_the: previous == "the" || in_range,
        era: is_era(&next_lower),
        amount: matches!(
            m.kind,
            Kind::Money | Kind::Scale | Kind::Percent | Kind::Unit
        ),
        spelled: is_spelling_word(&previous)
            || (matches!(previous.as_str(), "is" | "was") && is_spelling_word(&prev2))
            || (previous == "in" && prev2 == "ending"),
        alone: head.is_empty() && tail.is_empty(),
    }
}

// --- Pattern matchers ---

fn match_slash_date(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', '/', '-']) {
        return None;
    }
    let mut parts: Vec<Number> = Vec::with_capacity(3);
    let mut end = pos;
    for i in 0..3 {
        if i > 0 {
            if text.get(end) != Some(&'/') {
                return None;
            }
            end += 1;
        }
        let start = end;
        end = digits_end(text, start);
        let len = end - start;
        if len == 0 || if i < 2 { len > 2 } else { len != 2 && len != 4 } {
            return None;
        }
        parts.push(digits_at(text, start));
    }
    if !is_clear_after(text, end, &['/']) || is_digit_after(text, end, &['.', ',', '/']) {
        return None;
    }
    let a = num_value(&parts[0]);
    let b = num_value(&parts[1]);
    let (month, day) = if a <= 12 { (a, b) } else { (b, a) };
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end,
        numbers: parts,
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('/'),
        text: String::new(),
    })
}

fn match_year_first_date(text: &[char], pos: usize) -> Option<Match> {
    let year_end = digits_end(text, pos);
    if !is_clear_before(text, pos, &['.', ',', '/', '-']) || year_end != pos + 4 {
        return None;
    }
    let &sep = text.get(year_end)?;
    if sep != '/' && sep != '.' {
        return None;
    }
    let month = year_end + 1;
    let month_end = digits_end(text, month);
    if month_end == month || month_end > month + 2 || text.get(month_end) != Some(&sep) {
        return None;
    }
    let day = month_end + 1;
    let day_end = digits_end(text, day);
    let shortest = if sep == '.' { 2 } else { 1 };
    if day_end < day + shortest
        || day_end > day + 2
        || month_end < month + shortest
        || !is_clear_after(text, day_end, &['/'])
        || is_digit_after(text, day_end, &['.', ',', '/'])
    {
        return None;
    }
    let y = digits_at(text, pos);
    let m = digits_at(text, month);
    let d = digits_at(text, day);
    if !(1..=12).contains(&num_value(&m)) || !(1..=31).contains(&num_value(&d)) {
        return None;
    }
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end: day_end,
        numbers: vec![d, m, y],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_named_month_date(text: &[char], pos: usize) -> Option<Match> {
    let day_end = digits_end(text, pos);
    if !is_clear_before(text, pos, &['.', ',', '/', '-'])
        || day_end == pos
        || day_end > pos + 2
        || text.get(day_end) != Some(&'-')
    {
        return None;
    }
    let mut name_end = day_end + 1;
    while matches!(text.get(name_end), Some(&c) if is_alpha(c)) {
        name_end += 1;
    }
    let name = to_lower_string(text.get(day_end + 1..name_end).unwrap_or(&[]));
    if name.len() < 3 || !is_month_word(&name) {
        return None;
    }
    let month_idx = MONTHS
        .iter()
        .position(|m| m.to_ascii_lowercase().starts_with(&name))?;
    let &sep = text.get(name_end)?;
    if sep != '-' && sep != ' ' {
        return None;
    }
    let end = digits_end(text, name_end + 1);
    let year_len = end.saturating_sub(name_end + 1);
    if (year_len != 2 && year_len != 4)
        || (sep == ' ' && year_len != 4)
        || !is_clear_after(text, end, &[])
        || is_digit_after(text, end, &['.', ',', '-', '/'])
    {
        return None;
    }
    let day = digits_at(text, pos);
    if !(1..=31).contains(&num_value(&day)) {
        return None;
    }
    let month_num = Number {
        span_begin: day_end + 1,
        span_end: name_end,
        integer: (month_idx + 1).to_string(),
        ..Default::default()
    };
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end,
        numbers: vec![day, month_num, digits_at(text, name_end + 1)],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_quarter(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &[]) || pos + 3 >= text.len() {
        return None;
    }
    let part = text[pos];
    let letter = text[pos + 1];
    let quarter = letter == 'Q' && ('1'..='4').contains(&part);
    let half = letter == 'H' && (part == '1' || part == '2');
    let end = digits_end(text, pos + 2);
    if !(quarter || half) || (end != pos + 4 && end != pos + 6) || !is_clear_after(text, end, &[]) {
        return None;
    }
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end,
        numbers: vec![digits_at(text, pos), digits_at(text, pos + 2)],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some(letter),
        text: String::new(),
    })
}

fn match_date(text: &[char], pos: usize) -> Option<Match> {
    let glued = pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_alpha(c));
    let day_end = digits_end(text, pos);
    if (!glued && !is_clear_before(text, pos, &['.', ',', '/', '-']))
        || day_end == pos
        || day_end > pos + 2
    {
        return None;
    }
    let &sep = text.get(day_end)?;
    if sep != '.' && sep != '-' {
        return None;
    }
    let month = day_end + 1;
    let month_end = digits_end(text, month);
    if month_end == month || month_end > month + 2 {
        return None;
    }
    let day_num = digits_at(text, pos);
    let month_num = digits_at(text, month);
    let d = small_value(&day_num.integer);
    let m = small_value(&month_num.integer);
    if !(1..=31).contains(&d) || !(1..=12).contains(&m) {
        return None;
    }
    if text.get(month_end) != Some(&sep) {
        return None;
    }
    let year = month_end + 1;
    let year_len = digits_end(text, year).saturating_sub(year);
    if year_len != 4 && year_len != 2 {
        return None;
    }
    let mut year_num = digits_at(text, year);
    if year_len == 2 {
        let y = small_value(&year_num.integer);
        if y < 30 {
            year_num.integer = format!("20{}", year_num.integer);
        }
    }
    let full_year = year_len == 4;
    if !full_year && glued {
        return None;
    }
    let end = year + year_len;
    let letter_after = full_year && matches!(text.get(end), Some(&c) if is_alpha(c));
    if (!is_clear_after(text, end, &[]) && !letter_after)
        || is_digit_after(text, end, &['.', ',', '/', '-'])
    {
        return None;
    }
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end,
        numbers: vec![day_num, month_num, year_num],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some(sep),
        text: String::new(),
    })
}

fn match_iso_date(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', '/', '-']) || digits_end(text, pos) != pos + 4 {
        return None;
    }
    let mut parts = vec![digits_at(text, pos)];
    let mut p = pos + 4;
    while parts.len() < 3 {
        if text.get(p) != Some(&'-') {
            return None;
        }
        let end = digits_end(text, p + 1);
        if end == p + 1 || end > p + 3 {
            return None;
        }
        parts.push(digits_at(text, p + 1));
        p = end;
    }
    let end = parts[2].span_end;
    let month = small_value(&parts[1].integer);
    let day = small_value(&parts[2].integer);
    if !is_clear_after(text, end, &[])
        || is_digit_after(text, end, &['.', ',', '/', '-'])
        || !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
    {
        return None;
    }
    Some(Match {
        kind: Kind::Date,
        begin: pos,
        end,
        numbers: vec![parts[2].clone(), parts[1].clone(), parts[0].clone()],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_intl_phone(text: &[char], pos: usize) -> Option<Match> {
    if text.get(pos) != Some(&'+') || !is_clear_before(text, pos, &[]) {
        return None;
    }
    let country = digits_at(text, pos + 1);
    if country.integer.is_empty() || country.integer.len() > 3 {
        return None;
    }
    let mut end = country.span_end;
    let mut total = country.integer.len();
    let mut numbers = vec![country];
    let mut closed = false;
    while end < text.len() {
        let next = if matches!(text.get(end), Some(' ' | '-' | '.')) {
            end + 1
        } else {
            end
        };
        let paren = text.get(next) == Some(&'(');
        let group = digits_at(text, next + usize::from(paren));
        let group_end = group.span_end;
        if group.integer.is_empty()
            || (next == end && !paren && !closed)
            || (paren && text.get(group_end) != Some(&')'))
        {
            break;
        }
        total += group.integer.len();
        numbers.push(group);
        end = group_end + usize::from(paren);
        closed = paren;
    }
    if numbers.len() < 2
        || !(8..=15).contains(&total)
        || !is_clear_after(text, end, &[])
        || is_digit_after(text, end, &['.', ','])
    {
        return None;
    }
    Some(Match {
        kind: Kind::InternationalPhone,
        begin: pos,
        end,
        numbers,
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: None,
        text: String::new(),
    })
}

struct PhoneFmt {
    groups: &'static [(usize, usize)],
    separators: &'static [char],
    prefix: &'static str,
    parenthesized: bool,
}

const PHONE_FORMATS: &[PhoneFmt] = &[
    PhoneFmt {
        groups: &[(3, 3), (3, 3), (4, 4), (1, 4)],
        separators: &['-'],
        prefix: "",
        parenthesized: false,
    },
    PhoneFmt {
        groups: &[(3, 3), (3, 3), (4, 4)],
        separators: &['-'],
        prefix: "1-",
        parenthesized: false,
    },
    PhoneFmt {
        groups: &[(3, 3), (3, 3), (4, 4)],
        separators: &['-'],
        prefix: "",
        parenthesized: true,
    },
    PhoneFmt {
        groups: &[(3, 3), (3, 3), (4, 4)],
        separators: &['.'],
        prefix: "",
        parenthesized: false,
    },
    PhoneFmt {
        groups: &[(3, 3), (3, 3), (4, 4)],
        separators: &[' '],
        prefix: "",
        parenthesized: false,
    },
    PhoneFmt {
        groups: &[(3, 3), (4, 4)],
        separators: &['-'],
        prefix: "",
        parenthesized: false,
    },
    PhoneFmt {
        groups: &[(3, 3), (2, 2), (4, 4)],
        separators: &['-'],
        prefix: "",
        parenthesized: false,
    },
];

fn match_phone_groups(
    text: &[char],
    start: usize,
    mut pos: usize,
    fmt: &PhoneFmt,
) -> Option<Match> {
    if fmt.parenthesized {
        if text.get(pos) != Some(&'(') {
            return None;
        }
        pos += 1;
    }
    let mut numbers = Vec::with_capacity(fmt.groups.len());
    let mut sep = None;
    for (i, &(min_len, max_len)) in fmt.groups.iter().enumerate() {
        let after_paren = i == 1 && fmt.parenthesized;
        if i > 0 && !after_paren {
            if let Some(&c) = text.get(pos)
                && contains_char(fmt.separators, c)
            {
                if sep.is_none() {
                    sep = Some(c);
                }
                pos += 1;
            } else {
                return None;
            }
        }
        let len = digits_end(text, pos).saturating_sub(pos);
        if len < min_len || len > max_len {
            return None;
        }
        let int: String = text.get(pos..pos + len).unwrap_or(&[]).iter().collect();
        numbers.push(Number {
            span_begin: pos,
            span_end: pos + len,
            integer: int,
            ..Default::default()
        });
        pos += len;
        if i == 0 && fmt.parenthesized {
            if text.get(pos) != Some(&')') {
                return None;
            }
            pos = skip_space(text, pos + 1);
            if text.get(pos) == Some(&'-') {
                pos += 1;
            }
        }
    }
    if !is_clear_after(text, pos, &['-']) || is_digit_after(text, pos, &['.', ',']) {
        return None;
    }
    Some(Match {
        kind: Kind::Phone,
        begin: start,
        end: pos,
        numbers,
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: sep,
        text: String::new(),
    })
}

fn match_phone(text: &[char], pos: usize, fmt: &PhoneFmt) -> Option<Match> {
    if !is_clear_before(text, pos, &['-']) {
        return None;
    }
    if !fmt.prefix.is_empty()
        && starts_with_str(text, pos, fmt.prefix)
        && let Some(m) = match_phone_groups(text, pos, pos + fmt.prefix.len(), fmt)
    {
        return Some(m);
    }
    match_phone_groups(text, pos, pos, fmt)
}

fn match_version(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',']) || !matches!(text.get(pos), Some(&c) if is_digit(c))
    {
        return None;
    }
    let mut parts = vec![digits_at(text, pos)];
    while let Some(last) = parts.last() {
        let e = last.span_end;
        if text.get(e) == Some(&'.') && matches!(text.get(e + 1), Some(&c) if is_digit(c)) {
            parts.push(digits_at(text, e + 1));
        } else {
            break;
        }
    }
    let end = parts.last()?.span_end;
    if parts.len() < 3 || !is_clear_after(text, end, &[]) {
        return None;
    }
    Some(Match {
        kind: Kind::Version,
        begin: pos,
        end,
        numbers: parts,
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('.'),
        text: String::new(),
    })
}

fn match_equation_minus(text: &[char], pos: usize) -> Option<Match> {
    if pos == 0
        || text.get(pos) != Some(&'-')
        || !matches!(text.get(pos - 1), Some(&c) if is_digit(c))
    {
        return None;
    }
    let num = skip_space(text, pos + 1);
    let end = digits_end(text, num);
    if end == num || text.get(skip_space(text, end)) != Some(&'=') {
        return None;
    }
    Some(Match {
        kind: Kind::Difference,
        begin: pos,
        end: num,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_difference(text: &[char], pos: usize) -> Option<Match> {
    if pos == 0
        || pos + 3 >= text.len()
        || !starts_with_str(text, pos, " - ")
        || !matches!(text.get(pos - 1), Some(&c) if is_digit(c))
        || !matches!(text.get(pos + 3), Some(&c) if is_digit(c))
        || after_currency(text, digits_start(text, pos))
    {
        return None;
    }
    Some(Match {
        kind: Kind::Difference,
        begin: pos,
        end: pos + 3,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_sum(text: &[char], pos: usize) -> Option<Match> {
    if pos == 0 || !matches!(text.get(pos - 1), Some(&c) if is_digit(c)) {
        return None;
    }
    let mut plus = pos;
    while matches!(text.get(plus), Some(&c) if is_space(c)) {
        plus += 1;
    }
    if text.get(plus) != Some(&'+') {
        return None;
    }
    let mut end = plus + 1;
    while matches!(text.get(end), Some(&c) if is_space(c)) {
        end += 1;
    }
    if !matches!(text.get(end), Some(&c) if is_digit(c)) {
        return None;
    }
    Some(Match {
        kind: Kind::Sum,
        begin: pos,
        end,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('+'),
        text: String::new(),
    })
}

fn match_marked_range(text: &[char], pos: usize) -> Option<Match> {
    let end = if starts_with_str(text, pos, " - ") {
        pos + 3
    } else if text.get(pos) == Some(&'-') {
        pos + 1
    } else {
        return None;
    };
    let head = text.get(..pos).unwrap_or(&[]);
    let tail = text.get(end..).unwrap_or(&[]);

    // Only inspect up to 5 trailing chars for "am"/"pm"/"a.m."/"p.m." without allocating.
    let mut mark_end = head.len();
    let mut rev_suffix = ['\0'; 4];
    let mut suffix_len = 0usize;
    let mut suffix_overflow = false;
    while mark_end > 0 && (head[mark_end - 1] == '.' || is_alpha(head[mark_end - 1])) {
        if suffix_len >= rev_suffix.len() {
            suffix_overflow = true;
            break;
        }
        rev_suffix[suffix_len] = to_lower_char(head[mark_end - 1]);
        suffix_len += 1;
        mark_end -= 1;
    }
    let is_meridiem = !suffix_overflow
        && matches!(
            &rev_suffix[..suffix_len],
            ['m', 'a'] | ['m', 'p'] | ['.', 'm', '.', 'a'] | ['.', 'm', '.', 'p']
        );
    let time = if is_meridiem {
        while mark_end > 0 && head[mark_end - 1] == ' ' {
            mark_end -= 1;
        }
        mark_end > 0 && is_digit(head[mark_end - 1])
    } else {
        false
    };
    let percent = head.len() > 1 && head[head.len() - 1] == '%' && is_digit(head[head.len() - 2]);
    let amount = head.last().is_some_and(|&c| is_digit(c));

    let currency = keys_at(tail, 0, CURRENCY_KEYS)
        .into_iter()
        .any(|(_, klen)| {
            is_digit_after(tail, klen, &[]) || is_digit_after(tail, skip_space(tail, klen), &[])
        });
    let number = tail.first().is_some_and(|&c| is_digit(c));
    if ((time || percent) && (number || currency)) || (amount && currency) {
        Some(Match {
            kind: Kind::Range,
            begin: pos,
            end,
            numbers: Vec::new(),
            unit: String::new(),
            scale: String::new(),
            suffix: String::new(),
            separator: Some('-'),
            text: String::new(),
        })
    } else {
        None
    }
}

fn match_range(text: &[char], pos: usize) -> Option<Match> {
    if pos == 0 || !matches!(text.get(pos - 1), Some(&c) if is_digit(c)) {
        return None;
    }
    let end = pos + 1;
    if text.get(pos) != Some(&'-') || !is_digit_after(text, end, &[]) {
        return None;
    }
    let start = digits_start(text, pos);
    let after = digits_end(text, end);
    if after_currency(text, start) {
        return None;
    }
    let is_link = |letter_idx: usize, outer_idx: Option<usize>| -> bool {
        let Some(&ch) = text.get(letter_idx) else {
            return false;
        };
        if is_digit(ch) {
            return true;
        }
        is_alpha(ch)
            && outer_idx
                .and_then(|o| text.get(o))
                .is_none_or(|&c| !is_word(c))
    };
    let prev_link = start > 1
        && text.get(start - 1) == Some(&'-')
        && is_link(
            start - 2,
            if start - 2 > 0 { Some(start - 3) } else { None },
        );
    let next_link = after + 1 < text.len()
        && text.get(after) == Some(&'-')
        && is_link(after + 1, Some(after + 2));
    if prev_link || next_link {
        return None;
    }
    Some(Match {
        kind: Kind::Range,
        begin: pos,
        end,
        numbers: vec![digits_at(text, start), digits_at(text, end)],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('-'),
        text: String::new(),
    })
}

fn match_product(text: &[char], pos: usize) -> Option<Match> {
    let star = skip_space(text, pos);
    if pos == 0
        || !matches!(text.get(pos - 1), Some(&c) if is_digit(c))
        || text.get(star) != Some(&'*')
    {
        return None;
    }
    let end = skip_space(text, star + 1);
    if !matches!(text.get(end), Some(&c) if is_digit(c)) {
        return None;
    }
    Some(Match {
        kind: Kind::Dimension,
        begin: pos,
        end,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('*'),
        text: String::new(),
    })
}

fn match_dimension(text: &[char], pos: usize) -> Option<Match> {
    let mut number_end = 0usize;
    let prev_digit = pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_digit(c));
    let prev_inch = pos > 1
        && matches!(text.get(pos - 1), Some(&c) if contains_char(DOUBLE_PRIMES, c))
        && matches!(text.get(pos - 2), Some(&c) if is_digit(c));
    if prev_digit || prev_inch {
        number_end = pos;
    } else {
        for &unit in NON_SINGLE_UPPER_UNIT_KEYS {
            let ulen = unit.chars().count();
            if pos < ulen || !starts_with_str(text, pos - ulen, unit) {
                continue;
            }
            let mut start = pos - ulen;
            if start > 0 && matches!(text.get(start - 1), Some(&c) if is_space(c)) {
                start -= 1;
            }
            if start > 0 && matches!(text.get(start - 1), Some(&c) if is_digit(c)) {
                number_end = start;
                break;
            }
        }
    }
    if number_end == 0
        || (text.get(number_end - 1) == Some(&'0') && is_clear_before(text, number_end - 1, &[]))
    {
        return None;
    }
    let x = skip_space(text, pos);
    if !matches!(text.get(x), Some('x' | '\u{00D7}')) {
        return None;
    }
    let end = skip_space(text, x + 1);
    if !is_digit_after(text, end, &[]) {
        return None;
    }
    Some(Match {
        kind: Kind::Dimension,
        begin: pos,
        end,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('x'),
        text: String::new(),
    })
}

fn match_sign(text: &[char], pos: usize) -> Option<Match> {
    if !matches!(text.get(pos), Some('-' | '\u{2212}'))
        || !is_clear_before(text, pos, &['.', ','])
        || !is_digit_after(text, pos + 1, &[])
        || sign_joins(text, pos)
    {
        return None;
    }
    Some(Match {
        kind: Kind::Sign,
        begin: pos,
        end: pos + 1,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: None,
        text: String::new(),
    })
}

fn sign_joins(text: &[char], pos: usize) -> bool {
    if pos < 2 || text.get(pos - 1) != Some(&' ') {
        return false;
    }
    let end = pos - 1;
    if !matches!(text.get(end - 1), Some(&c) if is_alpha(c)) {
        return false;
    }
    let mut start = end;
    while start > 0 && matches!(text.get(start - 1), Some(&c) if is_alpha(c)) {
        start -= 1;
    }
    let word_slice = text.get(start..end).unwrap_or(&[]);
    let word_str: String = word_slice.iter().collect();
    let acronym = word_slice.len() >= 2
        && word_slice.iter().all(|&c| is_upper(c))
        && !TIME_ZONES.contains(&word_str.as_str());

    let digits = digits_end(text, pos + 1);
    let n_str: String = text.get(pos + 1..digits).unwrap_or(&[]).iter().collect();
    let n = parse_value(&n_str).unwrap_or(0);
    let year = digits == pos + 5
        && (1900..=2099).contains(&n)
        && !is_digit_after(text, digits, &['.', ',']);

    let mut pair = false;
    let mut spaced = false;
    let mut i = digits;
    let limit = text.len().min(digits.saturating_add(SIGN_JOIN_LOOKAHEAD));
    while i < limit && !pair {
        let c = text[i];
        if c == '\n' || (matches!(c, '.' | '!' | '?') && !is_digit_after(text, i + 1, &[])) {
            break;
        }
        spaced |= c == ' ';
        pair =
            spaced && c == '-' && i > 0 && is_word(text[i - 1]) && is_clear_after(text, i + 1, &[]);
        i += 1;
    }
    acronym || year || pair
}

fn match_rating(text: &[char], pos: usize) -> Option<Match> {
    if text.get(pos) != Some(&'/')
        || pos < 3
        || !matches!(text.get(pos - 1), Some(&c) if is_digit(c))
    {
        return None;
    }
    let frac = digits_start(text, pos);
    if frac < 2 || text.get(frac - 1) != Some(&'.') {
        return None;
    }
    let whole_end = frac - 1;
    if !matches!(text.get(whole_end - 1), Some(&c) if is_digit(c)) {
        return None;
    }
    let whole_start = digits_start(text, whole_end);
    if !is_clear_before(text, whole_start, &['.', ',', '/']) {
        return None;
    }
    let end = digits_end(text, pos + 1);
    let denom: String = text.get(pos + 1..end).unwrap_or(&[]).iter().collect();
    if !matches!(denom.as_str(), "5" | "10" | "20" | "100")
        || !is_clear_after(text, end, &['/'])
        || is_digit_after(text, end, &['.', ','])
    {
        return None;
    }
    Some(Match {
        kind: Kind::Rating,
        begin: pos,
        end: pos + 1,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('/'),
        text: String::new(),
    })
}

fn match_simple_fraction(text: &[char], pos: usize) -> Option<Match> {
    let slash = digits_end(text, pos);
    if slash == pos || text.get(slash) != Some(&'/') {
        return None;
    }
    let end = digits_end(text, slash + 1);
    if end == slash + 1
        || !is_clear_after(text, end, &['/'])
        || is_digit_after(text, end, &['.', ','])
    {
        return None;
    }
    Some(Match {
        kind: Kind::Fraction,
        begin: pos,
        end,
        numbers: vec![digits_at(text, pos), digits_at(text, slash + 1)],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some('/'),
        text: String::new(),
    })
}

fn match_fraction(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', '/']) {
        return None;
    }
    let whole = pos + usize::from(text.get(pos) == Some(&'-'));
    let whole_end = digits_end(text, whole);
    if whole_end > whole
        && whole_end <= whole + 3
        && text.get(whole) != Some(&'0')
        && is_clear_before(text, pos, &['.', '/', '-', ':', ','])
        && text.get(whole_end) == Some(&' ')
        && let Some(mut frac) = match_simple_fraction(text, whole_end + 1)
        && !frac.numbers[0].integer.starts_with('0')
        && num_value(&frac.numbers[1]) > 1
    {
        frac.begin = pos;
        frac.numbers.insert(0, digits_at(text, whole));
        return Some(frac);
    }
    match_simple_fraction(text, pos)
}

fn match_suffixed_fraction(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', '/']) {
        return None;
    }
    let mut numbers = Vec::new();
    let mut start = pos;
    let whole_end = digits_end(text, pos);
    if whole_end > pos && text.get(whole_end) == Some(&' ') {
        numbers.push(digits_at(text, pos));
        start = whole_end + 1;
    }
    let slash = digits_end(text, start);
    if slash == start || text.get(slash) != Some(&'/') {
        return None;
    }
    let end = digits_end(text, slash + 1);
    let suffix_slice = text.get(end..end + 2).unwrap_or(&[]);
    let suffix_lower = to_lower_string(suffix_slice);
    if end == slash + 1
        || !matches!(suffix_lower.as_str(), "st" | "nd" | "rd" | "th")
        || !is_clear_after(text, end + 2, &[])
    {
        return None;
    }
    numbers.push(digits_at(text, start));
    numbers.push(digits_at(text, slash + 1));
    let suffix: String = suffix_slice.iter().collect();
    Some(Match {
        kind: Kind::Fraction,
        begin: pos,
        end: end + 2,
        numbers,
        unit: String::new(),
        scale: String::new(),
        suffix,
        separator: Some('/'),
        text: String::new(),
    })
}

fn with_unit(text: &[char], mut m: Match) -> Option<Match> {
    let start = m.end;
    if text.get(start) == Some(&'"') && is_inch_mark(text, start) {
        m.end = start + 1;
        m.unit = "\"".to_string();
        return Some(m);
    }
    if text.get(start) != Some(&' ') {
        return None;
    }
    for (unit, ulen) in keys_at(text, start + 1, MULTI_CHAR_UNIT_KEYS) {
        if is_clear_after(text, start + 1 + ulen, &[]) {
            m.end = start + 1 + ulen;
            m.unit = unit.to_string();
            return Some(m);
        }
    }
    None
}

fn match_fraction_unit(text: &[char], pos: usize) -> Option<Match> {
    match_fraction(text, pos).and_then(|m| with_unit(text, m))
}

fn match_seconds(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', ':']) {
        return None;
    }
    let mut parts: Vec<Number> = Vec::with_capacity(3);
    let mut end = pos;
    for i in 0..3 {
        if i == 2
            && text.get(end) == Some(&'.')
            && matches!(text.get(end + 1), Some(&c) if is_digit(c))
        {
            let frac_end = digits_end(text, end + 1);
            let frac: String = text.get(end + 1..frac_end).unwrap_or(&[]).iter().collect();
            parts[1].fraction = frac;
            parts[1].decimal_mark = Some('.');
            parts[1].span_end = frac_end;
            end = frac_end;
            break;
        }
        if i > 0 {
            if text.get(end) != Some(&':') {
                return None;
            }
            end += 1;
        }
        let start = end;
        end = digits_end(text, start);
        let len = end - start;
        if len == 0
            || len > 2
            || (i > 0 && (len != 2 || matches!(text.get(start), Some(&c) if c > '5')))
        {
            return None;
        }
        parts.push(digits_at(text, start));
    }
    if !is_clear_after(text, end, &[]) || is_digit_after(text, end, &['.', ',', ':']) {
        return None;
    }
    Some(Match {
        kind: Kind::Time,
        begin: pos,
        end,
        numbers: parts,
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some(':'),
        text: String::new(),
    })
}

fn match_prime(text: &[char], pos: usize) -> Option<Match> {
    let prev = if pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_space(c)) {
        pos - 1
    } else {
        pos
    };
    let follows = prev > 0
        && matches!(
            text.get(prev - 1),
            Some(&c) if is_digit(c) || contains_char(PRIMES, c)
        );
    if !is_clear_before(
        text,
        pos,
        &[
            '.', ',', ':', '-', '\'', '\u{2019}', '\u{2032}', '\u{00B4}', '\u{00B0}', '$',
            '\u{20AC}', '\u{00A3}',
        ],
    ) || follows
    {
        return None;
    }
    let mut end = digits_end(text, pos);
    if end == pos || end - pos > 3 {
        return None;
    }
    let first_num = digits_at(text, pos);
    let make_ending = |kind: Kind, numbers: Vec<Number>, at: usize, unit: &str| -> Option<Match> {
        let marked = matches!(
            text.get(at),
            Some(&c) if contains_char(PRIMES, c) || contains_char(DOUBLE_PRIMES, c) || c == '-'
        );
        let closes = (numbers.len() > 1 || unit == "ft")
            && matches!(text.get(at), Some(&c) if contains_char(CLOSING_QUOTES, c))
            && is_clear_after(text, at + 1, &[])
            && in_double_quotation(text, pos);
        if !closes
            && (!is_clear_after(text, at, &[]) || is_digit_after(text, at, &['.', ',']) || marked)
        {
            return None;
        }
        Some(Match {
            kind,
            begin: pos,
            end: at,
            numbers,
            unit: unit.to_string(),
            scale: String::new(),
            suffix: String::new(),
            separator: Some('\u{2032}'),
            text: String::new(),
        })
    };

    // 2h11'13" - skipped without time cues (same as English PrimeFormat{.feet = true})
    if prime_at(text, end) {
        let second = skip_space(text, end + 1);
        for mut num in numbers_at(text, second, &[], &['.']) {
            let mark = double_prime_at(text, num.span_end);
            let after = num.span_end + mark;
            let frac_end = digits_end(text, after);
            let timed =
                mark > 0 && num.fraction.is_empty() && frac_end > after && frac_end - after <= 3;
            let marked =
                mark > 0 && num.integer.len() <= 2 && num_value(&num) < if timed { 60 } else { 12 };
            let bare = mark == 0
                && second == end + 1
                && num.fraction.is_empty()
                && num.integer.len() <= 2
                && num_value(&num) < 12
                && !prime_at(text, num.span_end);
            if !marked && !bare {
                continue;
            }
            if timed {
                let frac: String = text.get(after..frac_end).unwrap_or(&[]).iter().collect();
                num.fraction = frac;
                num.span_end = frac_end;
                return make_ending(Kind::Time, vec![first_num, num], frac_end, "min");
            }
            return make_ending(Kind::Time, vec![first_num, num], after, "ft");
        }
        if in_single_quotation(text, end) {
            return None;
        }
        end += 1;
        return make_ending(Kind::Unit, vec![first_num], end, "ft");
    }

    for num in numbers_at(text, pos, &[], &['.']) {
        let mark = double_prime_at(text, num.span_end);
        if mark == 0 || num.fraction.len() > 2 || num.fraction.ends_with('0') {
            continue;
        }
        let after = num.span_end + mark;
        if digits_end(text, after) > after {
            return None;
        }
        if matches!(text.get(after), Some(&c) if contains_char(CLOSING_QUOTES, c))
            && is_clear_after(text, after + 1, &[])
        {
            return Some(Match {
                kind: Kind::Unit,
                begin: pos,
                end: after,
                numbers: vec![num],
                unit: "\u{2033}".to_string(),
                scale: String::new(),
                suffix: String::new(),
                separator: Some('\u{2032}'),
                text: String::new(),
            });
        }
        if !is_inch_mark(text, num.span_end) {
            return None;
        }
        return make_ending(Kind::Unit, vec![num], after, "\u{2033}");
    }
    None
}

fn time_ends_at(text: &[char], pos: usize, suffixed: bool) -> bool {
    if !is_clear_after(text, pos, &[]) || (!suffixed && is_digit_after(text, pos, &['.', ',', ':']))
    {
        return false;
    }
    for start in [pos, skip_space(text, pos)] {
        for (_, ulen) in keys_at(text, start, NON_SINGLE_UPPER_UNIT_KEYS) {
            if is_clear_after(text, start + ulen, &[]) {
                return false;
            }
        }
        if starts_with_str(text, start, "min") && is_clear_after(text, start + 3, &[]) {
            return false;
        }
    }
    true
}

fn match_time(text: &[char], pos: usize) -> Option<Match> {
    let after_suffix = if pos > 0 && text.get(pos - 1) == Some(&',') {
        TIME_SUFFIXES.iter().any(|&s| {
            let slen = s.chars().count();
            slen < pos && starts_with_str(text, pos - 1 - slen, s)
        })
    } else {
        false
    };
    let hours_end = digits_end(text, pos);
    if (!is_clear_before(text, pos, &['.', ',']) && !after_suffix)
        || hours_end == pos
        || hours_end > pos + 2
    {
        return None;
    }
    let &sep = text.get(hours_end)?;
    if sep != ':' && sep != '.' {
        return None;
    }
    let minutes = hours_end + 1;
    if digits_end(text, minutes) < minutes + 2 {
        return None;
    }
    let min_str: String = text
        .get(minutes..minutes + 2)
        .unwrap_or(&[])
        .iter()
        .collect();
    let numbers = vec![
        digits_at(text, pos),
        Number {
            span_begin: minutes,
            span_end: minutes + 2,
            integer: min_str,
            ..Default::default()
        },
    ];
    let suffix_pos = skip_space(text, minutes + 2);
    for (key, klen) in keys_at(text, suffix_pos, TIME_SUFFIXES) {
        if time_ends_at(text, suffix_pos + klen, true) {
            return Some(Match {
                kind: Kind::Time,
                begin: pos,
                end: suffix_pos + klen,
                numbers,
                unit: String::new(),
                scale: String::new(),
                suffix: key.to_string(),
                separator: Some(sep),
                text: String::new(),
            });
        }
    }
    if time_ends_at(text, minutes + 2, false) {
        return Some(Match {
            kind: Kind::Time,
            begin: pos,
            end: minutes + 2,
            numbers,
            unit: String::new(),
            scale: String::new(),
            suffix: String::new(),
            separator: Some(sep),
            text: String::new(),
        });
    }
    None
}

fn match_hour(text: &[char], pos: usize) -> Option<Match> {
    let hours_end = digits_end(text, pos);
    if !is_clear_before(text, pos, &['.', ',']) || hours_end == pos || hours_end > pos + 2 {
        return None;
    }
    let suffix_pos = skip_space(text, hours_end);
    for (key, klen) in keys_at(text, suffix_pos, TIME_SUFFIXES) {
        if is_clear_after(text, suffix_pos + klen, &[]) {
            return Some(Match {
                kind: Kind::Time,
                begin: pos,
                end: suffix_pos + klen,
                numbers: vec![digits_at(text, pos)],
                unit: String::new(),
                scale: String::new(),
                suffix: key.to_string(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

fn match_score(text: &[char], pos: usize) -> Option<Match> {
    if pos == 0
        || text.get(pos) != Some(&':')
        || !matches!(text.get(pos - 1), Some(&c) if is_digit(c))
        || !is_digit_after(text, pos + 1, &[])
    {
        return None;
    }
    Some(Match {
        kind: Kind::Score,
        begin: pos,
        end: pos + 1,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: Some(':'),
        text: String::new(),
    })
}

fn match_price(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &[]) {
        return None;
    }
    for (currency, clen) in keys_at(text, pos, CURRENCY_KEYS) {
        let start = skip_space(text, pos + clen);
        let amount = if text.get(start) == Some(&'.') && is_digit_after(text, start + 1, &[]) {
            let end = digits_end(text, start + 1);
            let frac: String = text.get(start + 1..end).unwrap_or(&[]).iter().collect();
            Number {
                span_begin: start,
                span_end: end,
                integer: String::new(),
                fraction: frac,
                decimal_mark: Some('.'),
                grouped: false,
            }
        } else if let Some(first) = numbers_at(text, start, &[','], &['.']).into_iter().next() {
            first
        } else {
            continue;
        };
        let slash = amount.span_end;
        if text.get(slash) == Some(&'/') {
            for (per_key, plen) in keys_at(text, slash + 1, PER_KEYS) {
                if is_clear_after(text, slash + 1 + plen, &[]) {
                    return Some(Match {
                        kind: Kind::Money,
                        begin: pos,
                        end: slash + 1 + plen,
                        numbers: vec![amount],
                        unit: currency.to_string(),
                        scale: String::new(),
                        suffix: per_key.to_string(),
                        separator: None,
                        text: String::new(),
                    });
                }
            }
        }
        if amount.integer.is_empty()
            && is_clear_after(text, amount.span_end, &[])
            && !is_digit_after(text, amount.span_end, &[])
        {
            let end = amount.span_end;
            return Some(Match {
                kind: Kind::Money,
                begin: pos,
                end,
                numbers: vec![amount],
                unit: currency.to_string(),
                scale: String::new(),
                suffix: String::new(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

fn match_prefixed_money(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &[]) {
        return None;
    }
    for (currency, clen) in keys_at(text, pos, PREFIX_CURRENCY_KEYS) {
        let start = skip_space(text, pos + clen);
        let Some(first) = numbers_at(text, start, &[','], &['.']).into_iter().next() else {
            continue;
        };
        if pos > 0 && text.get(pos - 1) == Some(&'/') && currency.chars().all(is_alpha) {
            continue;
        }
        let mut numbers = vec![first.clone()];
        let mut end = first.span_end;
        let hyphen = first.span_end;
        let spaced = starts_with_str(text, hyphen, " - ");
        let next_start = if spaced {
            Some(hyphen + 3)
        } else if text.get(hyphen) == Some(&'-') {
            Some(hyphen + 1)
        } else {
            None
        };
        if let Some(ns) = next_start
            && is_digit_after(text, ns, &[])
            && let Some(last) = numbers_at(text, ns, &[','], &['.']).into_iter().next()
        {
            end = last.span_end;
            numbers.push(last);
        }
        let mut scale = String::new();
        let scale_pos = skip_space(text, end);
        for (sk, slen) in keys_at(text, scale_pos, SCALE_KEYS) {
            if is_clear_after(text, scale_pos + slen, &[]) {
                scale = sk.to_string();
                end = scale_pos + slen;
                break;
            }
        }
        return Some(Match {
            kind: Kind::Money,
            begin: pos,
            end,
            numbers,
            unit: currency.to_string(),
            scale,
            suffix: String::new(),
            separator: None,
            text: String::new(),
        });
    }
    None
}

fn match_money(text: &[char], pos: usize) -> Option<Match> {
    for numbers in amounts_at(text, pos) {
        let end = numbers.last()?.span_end;
        let try_currency = |start: usize, scale: &str| -> Option<Match> {
            for (currency, clen) in keys_at(text, start, CURRENCY_KEYS) {
                if is_clear_after(text, start + clen, &[]) {
                    return Some(Match {
                        kind: Kind::Money,
                        begin: pos,
                        end: start + clen,
                        numbers: numbers.clone(),
                        unit: currency.to_string(),
                        scale: scale.to_string(),
                        suffix: String::new(),
                        separator: None,
                        text: String::new(),
                    });
                }
            }
            None
        };
        let scale_pos = skip_space(text, end);
        for (sk, slen) in keys_at(text, scale_pos, SCALE_KEYS) {
            if let Some(m) = try_currency(skip_space(text, scale_pos + slen), sk) {
                return Some(m);
            }
        }
        if let Some(m) = try_currency(skip_space(text, end), "") {
            return Some(m);
        }
    }
    None
}

fn match_scale_unit(text: &[char], pos: usize) -> Option<Match> {
    let m = match_scale(text, pos)?;
    if m.scale.len() < 4 || lookup_scale(&m.scale).is_none() {
        return None;
    }
    with_unit(text, m)
}

fn match_scale(text: &[char], pos: usize) -> Option<Match> {
    for numbers in amounts_at(text, pos) {
        let scale_pos = skip_space(text, numbers.last()?.span_end);
        for (sk, slen) in keys_at(text, scale_pos, SCALE_KEYS) {
            if is_clear_after(text, scale_pos + slen, &[]) {
                return Some(Match {
                    kind: Kind::Scale,
                    begin: pos,
                    end: scale_pos + slen,
                    numbers,
                    unit: String::new(),
                    scale: sk.to_string(),
                    suffix: String::new(),
                    separator: None,
                    text: String::new(),
                });
            }
        }
    }
    None
}

fn match_percent(text: &[char], pos: usize) -> Option<Match> {
    for numbers in amounts_at(text, pos) {
        let percent = skip_space(text, numbers.last()?.span_end);
        if text.get(percent) != Some(&'%') {
            continue;
        }
        let mut end = percent + 1;
        while matches!(text.get(end), Some(&c) if is_word(c)) {
            end += 1;
        }
        let suffix: String = text.get(percent + 1..end).unwrap_or(&[]).iter().collect();
        return Some(Match {
            kind: Kind::Percent,
            begin: pos,
            end,
            numbers,
            unit: String::new(),
            scale: String::new(),
            suffix,
            separator: None,
            text: String::new(),
        });
    }
    None
}

fn match_per_unit(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', '/']) {
        return None;
    }
    for num in numbers_at(text, pos, &[','], &['.']) {
        let mut slash = num.span_end;
        let mut unit = String::new();
        let after_num = skip_space(text, slash);
        for (key, klen) in keys_at(text, after_num, ALL_UNIT_KEYS) {
            let end = after_num + klen;
            if text.get(end) == Some(&'/') {
                unit = key.to_string();
                slash = end;
                break;
            }
        }
        if text.get(slash) != Some(&'/') {
            continue;
        }
        for table in [PER_KEYS, ALL_UNIT_KEYS] {
            for (per, plen) in keys_at(text, slash + 1, table) {
                if is_clear_after(text, slash + 1 + plen, &[]) {
                    return Some(Match {
                        kind: Kind::Unit,
                        begin: pos,
                        end: slash + 1 + plen,
                        numbers: vec![num],
                        unit,
                        scale: String::new(),
                        suffix: per.to_string(),
                        separator: None,
                        text: String::new(),
                    });
                }
            }
        }
    }
    None
}

fn match_inch(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', '\'', '\u{2019}', '\u{2032}']) {
        return None;
    }
    for num in numbers_at(text, pos, &[','], &['.']) {
        if num.integer.len() <= 3
            && text.get(num.span_end) == Some(&'"')
            && is_inch_mark(text, num.span_end)
        {
            let end = num.span_end + 1;
            return Some(Match {
                kind: Kind::Unit,
                begin: pos,
                end,
                numbers: vec![num],
                unit: "\"".to_string(),
                scale: String::new(),
                suffix: String::new(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

fn is_inches_u2033(text: &[char], pos: usize, num: &Number) -> bool {
    let prev = if pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_space(c)) {
        pos - 1
    } else {
        pos
    };
    let coordinate = prev > 0
        && matches!(
            text.get(prev - 1),
            Some(&c) if is_digit(c) || c == '\u{00B0}' || contains_char(PRIMES, c)
        );
    !coordinate
        && num.integer.len() <= 3
        && num.fraction.len() <= 2
        && !num.fraction.ends_with('0')
        && scan_quotes(text, num.span_end).1
}

fn match_unit(text: &[char], pos: usize) -> Option<Match> {
    for numbers in amounts_at(text, pos) {
        let last = numbers.last()?;
        let end = last.span_end;
        let try_unit = |start: usize, keys: &[&str]| -> Option<Match> {
            for (unit, ulen) in keys_at(text, start, keys) {
                let mut unit_end = start + ulen;
                if !is_clear_after(text, unit_end, &['\''])
                    || (unit == "\u{2033}" && !is_inches_u2033(text, pos, last))
                {
                    continue;
                }
                if unit.ends_with('.') && is_sentence_end(text, unit_end, false) {
                    unit_end -= 1;
                }
                return Some(Match {
                    kind: Kind::Unit,
                    begin: pos,
                    end: unit_end,
                    numbers: numbers.clone(),
                    unit: unit.to_string(),
                    scale: String::new(),
                    suffix: String::new(),
                    separator: None,
                    text: String::new(),
                });
            }
            None
        };
        for start in [skip_space(text, end), end] {
            if let Some(m) = try_unit(start, NON_SINGLE_UPPER_UNIT_KEYS) {
                return Some(m);
            }
        }
        if matches!(text.get(end), Some(&c) if is_space(c))
            && let Some(m) = try_unit(end + 1, SINGLE_UPPER_UNIT_KEYS)
        {
            return Some(m);
        }
    }
    None
}

fn match_grouped_ordinal(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    for num in numbers_at(text, pos, &[','], &[]) {
        if !num.grouped {
            continue;
        }
        for (key, klen) in keys_at(text, num.span_end, ORDINAL_SUFFIXES) {
            if is_clear_after(text, num.span_end + klen, &[]) {
                return Some(Match {
                    kind: Kind::Ordinal,
                    begin: pos,
                    end: num.span_end + klen,
                    numbers: vec![num],
                    unit: String::new(),
                    scale: String::new(),
                    suffix: key.to_string(),
                    separator: None,
                    text: String::new(),
                });
            }
        }
    }
    None
}

fn match_ordinal(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    let end = digits_end(text, pos);
    if end == pos {
        return None;
    }
    for (key, klen) in keys_at(text, end, ORDINAL_SUFFIXES) {
        if is_clear_after(text, end + klen, &[]) {
            return Some(Match {
                kind: Kind::Ordinal,
                begin: pos,
                end: end + klen,
                numbers: vec![digits_at(text, pos)],
                unit: String::new(),
                scale: String::new(),
                suffix: key.to_string(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

fn match_decade_range(text: &[char], pos: usize) -> Option<Match> {
    let first = digits_end(text, pos);
    if !is_clear_before(text, pos, &['.', ',', '-'])
        || first != pos + 4
        || !starts_with_str(text, first, "s-")
    {
        return None;
    }
    let last = first + 2;
    let last_end = digits_end(text, last);
    if (last_end != last + 2 && last_end != last + 4)
        || text.get(last_end) != Some(&'s')
        || !is_clear_after(text, last_end + 1, &[])
    {
        return None;
    }
    Some(Match {
        kind: Kind::Decade,
        begin: pos,
        end: last_end + 1,
        numbers: vec![digits_at(text, pos), digits_at(text, last)],
        unit: String::new(),
        scale: String::new(),
        suffix: "s".to_string(),
        separator: None,
        text: String::new(),
    })
}

fn match_decade(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', '-']) {
        return None;
    }
    let digits_start = pos + usize::from(text.get(pos) == Some(&'\''));
    let end = digits_end(text, digits_start);
    if end == digits_start {
        return None;
    }
    let suffix_pos = end + usize::from(text.get(end) == Some(&'\''));
    for (key, klen) in keys_at(text, suffix_pos, DECADE_SUFFIXES) {
        if is_clear_after(text, suffix_pos + klen, &[]) {
            return Some(Match {
                kind: Kind::Decade,
                begin: pos,
                end: suffix_pos + klen,
                numbers: vec![digits_at(text, digits_start)],
                unit: String::new(),
                scale: String::new(),
                suffix: key.to_string(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

fn match_roman(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['\'', '.', '-', '/']) {
        return None;
    }
    let mut end = pos;
    while matches!(text.get(end), Some('I' | 'V' | 'X' | 'L' | 'C' | 'D' | 'M')) {
        end += 1;
    }
    if end == pos || !is_clear_after(text, end, &['\'', '-', '/']) {
        return None;
    }
    let numeral: String = text.get(pos..end).unwrap_or(&[]).iter().collect();
    let val = roman_value(&numeral)?;
    if numeral.len() == 1 && !matches!(numeral.as_str(), "I" | "V" | "X") {
        return None;
    }
    Some(Match {
        kind: Kind::Roman,
        begin: pos,
        end,
        numbers: vec![Number {
            span_begin: pos,
            span_end: end,
            integer: val.to_string(),
            ..Default::default()
        }],
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: None,
        text: String::new(),
    })
}

fn match_compound(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',', '-']) {
        return None;
    }
    for num in numbers_at(text, pos, &[','], &['.']) {
        let hyphen = num.span_end;
        if text.get(hyphen) != Some(&'-')
            || !matches!(text.get(hyphen + 1), Some(&c) if is_latin(c))
        {
            continue;
        }
        let mut end = hyphen + 1;
        while matches!(text.get(end), Some(&c) if is_latin(c)) {
            end += 1;
        }
        let suffix: String = text.get(hyphen + 1..end).unwrap_or(&[]).iter().collect();
        return Some(Match {
            kind: Kind::Compound,
            begin: pos,
            end,
            numbers: vec![num],
            unit: String::new(),
            scale: String::new(),
            suffix,
            separator: None,
            text: String::new(),
        });
    }
    None
}

fn match_code(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['\'', '.', '-']) {
        return None;
    }
    let start = pos + usize::from(text.get(pos) == Some(&'.'));
    let mut digit = false;
    let mut letter = false;
    let mut i = start;
    while let Some(&c) = text.get(i) {
        if !(is_word(c) || c == '\'' || c == '.' || c == '-') {
            break;
        }
        digit |= is_digit(c);
        letter |= is_latin(c);
        i += 1;
    }
    if !digit || !letter || !matches!(text.get(start), Some(&c) if is_word(c)) {
        return None;
    }
    let mut end = start + 1;
    while let Some(&c) = text.get(end) {
        if is_word(c) || c == '\'' || c == '-' || (c == '.' && is_digit_after(text, end + 1, &[])) {
            end += 1;
        } else {
            break;
        }
    }
    Some(Match {
        kind: Kind::Code,
        begin: pos,
        end,
        numbers: Vec::new(),
        unit: String::new(),
        scale: String::new(),
        suffix: String::new(),
        separator: None,
        text: String::new(),
    })
}

fn match_number(text: &[char], pos: usize) -> Option<Match> {
    if !is_clear_before(text, pos, &['.', ',']) {
        return None;
    }
    for num in numbers_at(text, pos, &[','], &['.']) {
        if is_clear_after(text, num.span_end, &[]) {
            return Some(Match {
                kind: Kind::Number,
                begin: num.span_begin,
                end: num.span_end,
                numbers: vec![num],
                unit: String::new(),
                scale: String::new(),
                suffix: String::new(),
                separator: None,
                text: String::new(),
            });
        }
    }
    if text.get(pos) == Some(&'.') && is_digit_after(text, pos + 1, &[]) {
        let end = digits_end(text, pos + 1);
        if is_clear_after(text, end, &[]) {
            let frac: String = text.get(pos + 1..end).unwrap_or(&[]).iter().collect();
            return Some(Match {
                kind: Kind::Number,
                begin: pos,
                end,
                numbers: vec![Number {
                    span_begin: pos,
                    span_end: end,
                    integer: String::new(),
                    fraction: frac,
                    decimal_mark: Some('.'),
                    grouped: false,
                }],
                unit: String::new(),
                scale: String::new(),
                suffix: String::new(),
                separator: None,
                text: String::new(),
            });
        }
    }
    None
}

// --- Readers ---

fn read_integer(num: &Number, cues: &Cues) -> String {
    let n_opt = parse_value(&num.integer);
    if n_opt.is_none()
        && num.grouped
        && !num.integer.starts_with('0')
        && num.integer.len() <= 3 * (GROUP_SCALES.len() + 1)
    {
        return groups_words(&num.integer);
    }
    let spoken = is_spoken_digits(num, 5)
        && !(!num.integer.starts_with('0') && (cues.counted || cues.amount))
        && !(cues.alone && !num.integer.starts_with('0') && num.integer.len() <= 9);
    let Some(n) = n_opt else {
        return digits_words(&num.integer);
    };
    if spoken || (cues.spelled && num.integer.len() > 2 && !num.grouped) {
        return digits_words(&num.integer);
    }
    if cues.after_month && (1..=31).contains(&n) {
        return ordinal(n);
    }
    if cues.before_month && (1..=31).contains(&n) && !num.grouped {
        return day_of(n, cues.after_the);
    }
    if cues.era && num.integer.len() == 3 && !num.grouped && !cues.amount {
        return pairs(n);
    }
    if num.integer.len() == 4 && !num.grouped && !cues.amount {
        return if cues.counted { cardinal(n) } else { pairs(n) };
    }
    cardinal(n)
}

fn read_number(num: &Number, m: &Match, ctx: &Context<'_>) -> String {
    let cues = cues_of(m, ctx);
    if num.fraction.is_empty() {
        return read_integer(num, &cues);
    }
    let next_lower = to_lower_string(&ctx.after(1).chars().collect::<Vec<_>>());
    if num.integer.is_empty() && matches!(next_lower.as_str(), "caliber" | "calibre" | "cal") {
        return match parse_value(&num.fraction) {
            Some(v) => cardinal(v),
            None => digits_words(&num.fraction),
        };
    }
    let head = if num.integer.is_empty() {
        String::new()
    } else if let Some(v) = parse_value(&num.integer) {
        format!("{} ", cardinal(v))
    } else if num.grouped
        && !num.integer.starts_with('0')
        && num.integer.len() <= 3 * (GROUP_SCALES.len() + 1)
    {
        format!("{} ", groups_words(&num.integer))
    } else {
        format!("{} ", digits_words(&num.integer))
    };
    if num.fraction == "0" {
        format!("{head}point oh")
    } else {
        format!("{head}point {}", digits_words(&num.fraction))
    }
}

fn read_code_digits(s: &str) -> String {
    if s.len() > 1 && s.starts_with('0') {
        let words: Vec<String> = s
            .chars()
            .filter_map(|c| {
                if !is_digit(c) {
                    return None;
                }
                if c == '0' {
                    Some("oh".to_string())
                } else {
                    Some(ONES[(c as usize) - ('0' as usize)].to_string())
                }
            })
            .collect();
        return join_non_empty(&words, " ");
    }
    let Some(n) = parse_value(s) else {
        return digits_words(s);
    };
    if s.len() > 4 {
        digits_words(s)
    } else if s.len() <= 2 {
        cardinal(n)
    } else {
        pairs(n)
    }
}

fn read_code(m: &Match, ctx: &Context<'_>) -> String {
    let cues = cues_of(m, ctx);
    if cues.spelled {
        let mut words = Vec::new();
        for part in code_parts(&m.text) {
            if part.chars().all(is_digit) {
                words.push(digits_words(part));
            } else if part != "-" && part != "." {
                words.push(part.to_string());
            }
        }
        return join_non_empty(&words, " ");
    }
    let mut out: Vec<String> = Vec::new();
    let mut glue = false;
    let mut prev = "";
    for part in code_parts(&m.text) {
        if part == "'" && !out.is_empty() {
            if let Some(last) = out.last_mut() {
                last.push('\'');
            }
            glue = true;
            continue;
        }
        let first_ch = part.chars().next().unwrap_or('\0');
        let last_ch = part.chars().last().unwrap_or('\0');
        let word: Option<String> = if part == "-" || part == "." {
            None
        } else if is_digit(first_ch) && !part.contains('.') {
            Some(read_code_digits(part))
        } else if first_ch == '.' && !out.is_empty() {
            Some(read_code_digits(&part[1..]))
        } else if is_digit(last_ch) {
            if let Some(dot) = part.find('.') {
                let num = Number {
                    integer: part[..dot].to_string(),
                    fraction: part[dot + 1..].to_string(),
                    decimal_mark: Some('.'),
                    ..Default::default()
                };
                Some(read_number(&num, m, ctx))
            } else {
                Some(read_code_digits(part))
            }
        } else if part == "s" && prev.chars().last().is_some_and(is_digit) {
            if let Some(last) = out.last_mut() {
                *last = plural_word(last);
            }
            None
        } else {
            Some(part.to_string())
        };
        if let Some(w) = word {
            if glue && let Some(last) = out.last_mut() {
                last.push_str(&w);
            } else {
                out.push(w);
            }
        }
        glue = false;
        prev = part;
    }
    join_non_empty(&out, " ")
}

fn read_date(m: &Match, ctx: &Context<'_>) -> Option<String> {
    if matches!(m.separator, Some('Q' | 'H')) {
        let year = m.numbers.get(1)?;
        let y_val = num_value(year);
        let y_words = if year.integer.len() == 4 {
            if y_val < 1000 {
                cardinal(y_val)
            } else {
                pairs(y_val)
            }
        } else {
            cardinal(y_val)
        };
        let label = if m.separator == Some('Q') {
            "quarter"
        } else {
            "half"
        };
        return Some(format!(
            "the {} {label} of {y_words}",
            ordinal(num_value(m.numbers.first()?))
        ));
    }
    if m.separator == Some('.')
        && m.numbers.len() == 3
        && m.numbers[2]
            .span_end
            .saturating_sub(m.numbers[2].span_begin)
            == 2
        && (m.numbers[0].integer.len() == 1 || m.numbers[1].integer.len() == 1)
    {
        return None;
    }
    let mut day = num_value(m.numbers.first()?);
    let mut month = num_value(m.numbers.get(1)?);
    let month_first = m.separator == Some('/') && day <= 12;
    if month_first {
        std::mem::swap(&mut day, &mut month);
    }
    let name = MONTHS.get(month.checked_sub(1)? as usize)?;
    let words = if month_first {
        format!("{name} {}", ordinal(day))
    } else {
        format!("{} {name}", day_of(day, ctx.before(1) == "the"))
    };
    if m.numbers.len() < 3 {
        return Some(words);
    }
    let year = &m.numbers[2];
    let y = num_value(year);
    let short_year = year.integer.len() == 2 && y < 30;
    let year_words = if year.integer.len() == 4 {
        if y < 1000 { cardinal(y) } else { pairs(y) }
    } else if short_year {
        pairs(2000 + y)
    } else {
        cardinal(y)
    };
    Some(format!("{words} {year_words}"))
}

fn read_phone(m: &Match) -> Option<String> {
    let mut groups: Vec<String> = m.numbers.iter().map(|n| n.integer.clone()).collect();
    if m.text.starts_with("1-") && !groups.is_empty() {
        groups[0] = format!("1{}", groups[0]);
    }
    let words: Vec<String> = groups.iter().map(|g| digits_words(g)).collect();
    Some(join_non_empty(&words, ", "))
}

fn read_intl_phone(m: &Match) -> Option<String> {
    let country = m.numbers.first()?;
    let mut rest = m.clone();
    rest.numbers.remove(0);
    let words = read_phone(&rest)?;
    let cc = parse_value(&country.integer).map_or_else(|| digits_words(&country.integer), cardinal);
    Some(format!("plus {cc} {words}"))
}

fn read_version(m: &Match, ctx: &Context<'_>) -> String {
    let sep = if m.numbers.len() == 4 {
        " dot "
    } else {
        " point "
    };
    let words: Vec<String> = m.numbers.iter().map(|n| read_number(n, m, ctx)).collect();
    join_non_empty(&words, sep)
}

fn read_range(from: &Number, to: &Number, m: &Match, ctx: &Context<'_>) -> &'static str {
    if !from.fraction.is_empty() || !to.fraction.is_empty() {
        return " to ";
    }
    if matches!(m.kind, Kind::Money | Kind::Percent | Kind::Unit) {
        return " to ";
    }
    let a = num_value(from);
    let b = num_value(to);
    let season = from.integer.len() == 2 && b == a + 1;
    let decades = from.integer.len() == 4 && to.integer.len() == 2 && b > a % 100;
    let tail = ctx.tail();
    let word = to_lower_string(&ctx.after(2).chars().collect::<Vec<_>>());
    let glued = matches!(
        tail.get(to.integer.len()),
        Some(&c) if is_alpha(c) || c == '-'
    );
    let longer = from.integer.len() < to.integer.len()
        && b > a
        && !glued
        && (is_plural_noun(&word)
            || is_amount_word(&word)
            || is_range_word(&ctx.before(2))
            || (is_month_word(&ctx.before(2)) && b <= 31));
    if ((from.integer.len() == to.integer.len() && b > a) || decades || longer) && !season {
        " to "
    } else {
        "-"
    }
}

fn read_joiner(m: &Match, ctx: &Context<'_>) -> Option<String> {
    if m.kind == Kind::Range && m.numbers.is_empty() {
        return Some(" to ".to_string());
    }
    if m.kind == Kind::Dimension && m.separator == Some('*') {
        return Some(" times ".to_string());
    }
    if m.kind == Kind::Difference && m.text == " - " {
        let tail = ctx.tail();
        let num_end = digits_end(tail, 0);
        let end = skip_space(tail, num_end);
        if tail.get(num_end) == Some(&':') {
            return Some(" - ".to_string());
        }
        let equation = starts_with_str(tail, end, "=") || starts_with_str(tail, end, "equals");
        return Some(if equation {
            " minus ".to_string()
        } else {
            " to ".to_string()
        });
    }
    match m.kind {
        Kind::Difference => {
            let tail = ctx.tail();
            let end = skip_space(tail, digits_end(tail, 0));
            let equation = tail.get(end) == Some(&'=');
            Some(if m.text == " - " && !equation {
                "-".to_string()
            } else {
                " minus ".to_string()
            })
        }
        Kind::Sum => Some(" plus ".to_string()),
        Kind::Range => {
            if m.numbers.len() >= 2 {
                Some(read_range(&m.numbers[0], &m.numbers[1], m, ctx).to_string())
            } else {
                Some(" to ".to_string())
            }
        }
        Kind::Dimension => Some(" by ".to_string()),
        Kind::Sign => Some("minus ".to_string()),
        Kind::Score => Some(" to ".to_string()),
        Kind::Rating => Some(" out of ".to_string()),
        _ => None,
    }
}

fn is_marked_fraction(m: &Match, ctx: &Context<'_>) -> bool {
    if m.numbers.len() == 3 {
        return true;
    }
    let (_, b) = fraction_of(m);
    let tail = ctx.tail();
    let inch = tail.first() == Some(&'"')
        || starts_with_str(tail, 0, "''")
        || tail.first() == Some(&'\u{2033}');
    if inch && b <= 64 && b.is_power_of_two() {
        return true;
    }
    let mut word = to_lower_string(&ctx.after(1).chars().collect::<Vec<_>>());
    if let Some(ap) = word.find('\'') {
        word.truncate(ap + 1);
    }
    let common = b <= 10 || b == 12 || b == 16 || b == 100 || b == 1000;
    common && word == "of"
}

fn read_fraction(m: &Match, ctx: &Context<'_>) -> Option<String> {
    let (a, b) = fraction_of(m);
    if let Some(named) = named_fraction(a, b) {
        return Some(named.to_string());
    }
    let cues = cues_of(m, ctx);
    let suffixed = !m.suffix.is_empty();
    let alone = cues.alone;
    if b < 1
        || (a >= b && !alone)
        || !(suffixed || alone || !m.unit.is_empty() || is_marked_fraction(m, ctx))
    {
        return None;
    }
    if b == 1 {
        return Some(format!("{} over one", cardinal(a)));
    }
    let mut denom = if b == 2 {
        "half".to_string()
    } else if b == 4 {
        "quarter".to_string()
    } else {
        ordinal(b)
    };
    if a != 1 {
        if b == 2 {
            denom = "halves".to_string();
        } else {
            denom.push('s');
        }
    }
    Some(format!("{} {denom}", cardinal(a)))
}

fn read_mixed_fraction(m: &Match, ctx: &Context<'_>) -> Option<String> {
    let words = if m.numbers.len() == 2 {
        read_fraction(m, ctx)?
    } else {
        let mut whole = read_number(m.numbers.first()?, m, ctx);
        if m.text.starts_with('-') {
            whole = format!("minus {whole}");
        }
        if fraction_of(m) == (1, 2) {
            format!("{whole} and a half")
        } else {
            let mut sub = m.clone();
            sub.numbers.remove(0);
            let frac = read_fraction(&sub, ctx)?;
            format!("{whole} and {frac}")
        }
    };
    if m.unit.is_empty() {
        return Some(words);
    }
    let unit = lookup_unit(&m.unit)?;
    if cues_of(m, ctx).attributive {
        return Some(format!("{words} {}", unit.one));
    }
    if m.numbers.len() == 3 {
        return Some(format!("{words} {}", unit.many));
    }
    let first = unit.one.chars().next().unwrap_or('b');
    let article = if matches!(first, 'a' | 'e' | 'i' | 'o' | 'u') {
        "an"
    } else {
        "a"
    };
    if words == "one half" {
        Some(format!("half {article} {}", unit.one))
    } else {
        Some(format!("{words} of {article} {}", unit.one))
    }
}

fn read_primes(m: &Match, ctx: &Context<'_>) -> Option<String> {
    let mut words = Vec::new();
    for (i, num) in m.numbers.iter().enumerate() {
        let forms = if m.unit == "ft" {
            if i == 0 {
                Forms {
                    one: "foot",
                    many: "feet",
                }
            } else {
                Forms {
                    one: "inch",
                    many: "inches",
                }
            }
        } else {
            Forms {
                one: "second",
                many: "seconds",
            }
        };
        let one = num.fraction.is_empty() && num_value(num) == 1;
        let count = if num.fraction.is_empty() {
            cardinal(num_value(num))
        } else {
            read_number(num, m, ctx)
        };
        words.push(format!(
            "{count} {}",
            if one { forms.one } else { forms.many }
        ));
    }
    Some(join_non_empty(&words, " "))
}

fn read_time(m: &Match, ctx: &Context<'_>) -> Option<String> {
    let hours = num_value(m.numbers.first()?);
    let suffix = ampm(&m.suffix);
    if m.numbers.len() == 2 && !m.numbers[1].fraction.is_empty() {
        let minutes = if hours == 0 {
            String::new()
        } else if hours == 1 {
            format!("{} minute ", cardinal(hours))
        } else {
            format!("{} minutes ", cardinal(hours))
        };
        return Some(format!(
            "{minutes}{} seconds",
            read_number(&m.numbers[1], m, ctx)
        ));
    }
    let next_lower = to_lower_string(&ctx.after(1).chars().collect::<Vec<_>>());
    let clock = matches!(
        next_lower.as_str(),
        "a.m." | "p.m." | "am" | "pm" | "a.m" | "p.m"
    );
    if m.numbers.len() == 3
        && clock
        && num_value(&m.numbers[1]) == 0
        && num_value(&m.numbers[2]) == 0
        && (1..=12).contains(&hours)
    {
        return Some(cardinal(hours));
    }
    let stamp = ctx.before(1) == "at" && m.numbers[0].integer.len() == 2;
    if m.numbers.len() == 3 && (clock || stamp) && num_value(&m.numbers[1]) != 0 {
        let mut sub = m.clone();
        sub.numbers.pop();
        let mut words = read_time(&sub, ctx)?;
        let secs = num_value(&m.numbers[2]);
        if secs != 0 {
            if secs < 10 {
                words.push_str(&format!(" oh {}", cardinal(secs)));
            } else {
                words.push_str(&format!(" {}", cardinal(secs)));
            }
        }
        return Some(words);
    }
    if m.numbers.len() == 3 {
        let mut parts = Vec::new();
        for (val, one, many) in [
            (hours, "hour", "hours"),
            (num_value(&m.numbers[1]), "minute", "minutes"),
            (num_value(&m.numbers[2]), "second", "seconds"),
        ] {
            if val != 0 {
                parts.push(format!(
                    "{} {}",
                    cardinal(val),
                    if val == 1 { one } else { many }
                ));
            }
        }
        if parts.len() > 1
            && let Some(last) = parts.last_mut()
        {
            *last = format!("and {last}");
        }
        return Some(if parts.is_empty() {
            "zero seconds".to_string()
        } else {
            join_non_empty(&parts, " ")
        });
    }
    if m.numbers.len() == 1 {
        let first = m.suffix.chars().next().unwrap_or('\0');
        if hours > 12 || !matches!(first, 'a' | 'p' | 'A' | 'P') {
            return None;
        }
        return Some(format!("{} {suffix}", cardinal(hours)));
    }
    let tail = ctx.tail();
    let word = ctx.after(1);
    let is_amt = tail.first() == Some(&'%')
        || starts_with_str(tail, 0, " %")
        || is_amount_word(&word)
        || lookup_unit(&word).is_some()
        || lookup_currency(&word).is_some();
    let decimal = m.separator == Some('.')
        && m.suffix.is_empty()
        && (is_amt || !is_time_word(&ctx.before(1)));
    let fits_clock = hours <= 24 && num_value(&m.numbers[1]) <= 59;
    if !fits_clock || decimal {
        return None;
    }
    let min_str = &m.numbers[1].integer;
    let mut words = cardinal(hours);
    if min_str != "00" {
        let mv = num_value(&m.numbers[1]);
        if min_str.starts_with('0') {
            words.push_str(&format!(" oh {}", ONES[mv as usize]));
        } else {
            words.push_str(&format!(" {}", cardinal(mv)));
        }
    }
    if !suffix.is_empty() {
        Some(format!("{words} {suffix}"))
    } else if min_str == "00" {
        Some(format!("{words} o'clock"))
    } else {
        Some(words)
    }
}

fn read_money_single(num: &Number, m: &Match, ctx: &Context<'_>) -> Option<String> {
    let currency = lookup_currency(&m.unit)?;
    let cues = cues_of(m, ctx);
    let per = if m.suffix.is_empty() {
        String::new()
    } else {
        format!(" per {}", lookup_per(&m.suffix)?)
    };
    let after = ctx.tail();
    let range = after.first() == Some(&'-')
        || starts_with_str(after, 0, " -")
        || starts_with_str(after, 0, " to ")
        || after.first().is_some_and(|&c| is_alpha(c));
    let places = num.fraction.len();
    if (places == 2 || (places == 1 && !range))
        && m.scale.is_empty()
        && let Some(cents) = lookup_cents(&m.unit)
    {
        let whole = num_value(num);
        let frac_val = parse_value(&num.fraction).unwrap_or(0) * if places == 1 { 10 } else { 1 };
        let cent_words = format!(
            "{} {}",
            cardinal(frac_val),
            if frac_val == 1 { cents.one } else { cents.many }
        );
        let is_zero = num.integer.is_empty() || num.integer.bytes().all(|b| b == b'0');
        if is_zero && frac_val != 0 {
            return Some(format!("{cent_words}{per}"));
        }
        let one = whole == 1 || (frac_val == 0 && cues.attributive && per.is_empty());
        let words = format!(
            "{} {}",
            amount_words(num),
            if one { currency.one } else { currency.many }
        );
        return Some(if frac_val != 0 {
            format!("{words} and {cent_words}{per}")
        } else {
            format!("{words}{per}")
        });
    }
    let mut words = if num.fraction.is_empty() {
        amount_words(num)
    } else {
        read_number(num, m, ctx)
    };
    if !m.scale.is_empty()
        && let Some(sw) = lookup_scale(&m.scale)
    {
        words.push(' ');
        words.push_str(sw);
    }
    let one = num.integer == "1" && num.fraction.is_empty() && m.scale.is_empty();
    let unit_word = if one || (cues.attributive && per.is_empty()) {
        currency.one
    } else {
        currency.many
    };
    Some(format!("{words} {unit_word}{per}"))
}

fn read_scale_single(num: &Number, m: &Match, ctx: &Context<'_>) -> Option<String> {
    if matches!(m.scale.as_str(), "K" | "b" | "B" | "m") {
        return None;
    }
    let sw = lookup_scale(&m.scale)?;
    let words = format!("{} {sw}", read_number(num, m, ctx));
    if m.unit.is_empty() {
        Some(words)
    } else {
        Some(format!("{words} {}", lookup_unit(&m.unit)?.many))
    }
}

fn read_percent_single(num: &Number, m: &Match, ctx: &Context<'_>) -> Option<String> {
    let suffix = if m.suffix.is_empty() {
        String::new()
    } else {
        format!(" {}", m.suffix)
    };
    Some(format!("{} percent{suffix}", read_number(num, m, ctx)))
}

fn read_unit_single(num: &Number, m: &Match, ctx: &Context<'_>) -> Option<String> {
    let mut words = read_number(num, m, ctx);
    if !m.unit.is_empty() {
        let unit = lookup_unit(&m.unit)?;
        let one = num.fraction.is_empty() && num_value(num) == 1;
        words.push(' ');
        words.push_str(if one || cues_of(m, ctx).attributive {
            unit.one
        } else {
            unit.many
        });
    }
    if !m.suffix.is_empty() {
        let per = lookup_per(&m.suffix).or_else(|| lookup_unit(&m.suffix).map(|u| u.one))?;
        words.push_str(&format!(" per {per}"));
    }
    Some(words)
}

fn read_amount(
    m: &Match,
    ctx: &Context<'_>,
    f: fn(&Number, &Match, &Context<'_>) -> Option<String>,
) -> Option<String> {
    let mut last = m.numbers.last()?.clone();
    if m.kind == Kind::Unit {
        let trimmed = last.integer.trim_start_matches('0');
        let keep = if trimmed.is_empty() { "0" } else { trimmed };
        if keep.len() < last.integer.len() {
            last.integer = keep.to_owned();
        }
    }
    let words = f(&last, m, ctx)?;
    if m.numbers.len() == 1 {
        return Some(words);
    }
    let first = m.numbers.first()?;
    Some(format!(
        "{}{}{words}",
        read_number(first, m, ctx),
        read_range(first, &last, m, ctx)
    ))
}

fn read_match(m: &Match, ctx: &Context<'_>) -> Option<String> {
    match m.kind {
        Kind::Date => {
            let mut words = read_date(m, ctx)?;
            if ctx.head().last().is_some_and(|&c| is_alpha(c)) {
                words.insert(0, ' ');
            }
            if ctx.tail().first().is_some_and(|&c| is_alpha(c)) {
                words.push(' ');
            }
            Some(words)
        }
        Kind::InternationalPhone => read_intl_phone(m),
        Kind::Phone => read_phone(m),
        Kind::Version => Some(read_version(m, ctx)),
        Kind::Difference
        | Kind::Sum
        | Kind::Range
        | Kind::Dimension
        | Kind::Sign
        | Kind::Rating
        | Kind::Score => read_joiner(m, ctx),
        Kind::Fraction => read_mixed_fraction(m, ctx),
        Kind::Time => {
            if m.separator == Some('\u{2032}') {
                read_primes(m, ctx)
            } else {
                read_time(m, ctx)
            }
        }
        Kind::Money => read_amount(m, ctx, read_money_single),
        Kind::Scale => read_amount(m, ctx, read_scale_single),
        Kind::Percent => read_amount(m, ctx, read_percent_single),
        Kind::Unit => read_amount(m, ctx, read_unit_single),
        Kind::Ordinal => {
            let num = m.numbers.first()?;
            let n = parse_value(&num.integer)?;
            let cues = cues_of(m, ctx);
            if cues.before_month && (1..=31).contains(&n) {
                Some(day_of(n, cues.after_the))
            } else {
                Some(ordinal(n))
            }
        }
        Kind::Decade => {
            let first = m.numbers.first()?;
            let mut words = plural_word(&read_number(first, m, ctx));
            if let Some(to) = m.numbers.get(1) {
                let to_val = num_value(to);
                let to_word = if to.integer.len() == 4 {
                    pairs(to_val)
                } else {
                    cardinal(to_val)
                };
                words.push_str(&format!(" to {}", plural_word(&to_word)));
            }
            Some(words)
        }
        Kind::Roman => {
            let n = num_value(m.numbers.first()?);
            if ctx.head().is_empty() && ctx.tail().is_empty() && m.text.len() > 1 {
                return Some(cardinal(n));
            }
            match roman_role(m, ctx)? {
                RomanRole::Name => Some(format!("the {}", ordinal(n))),
                RomanRole::After => Some(ordinal(n)),
                RomanRole::Before => Some(cardinal(n)),
            }
        }
        Kind::Compound => Some(format!(
            "{}-{}",
            read_number(m.numbers.first()?, m, ctx),
            m.suffix
        )),
        Kind::Code => Some(read_code(m, ctx)),
        Kind::Number => Some(read_number(m.numbers.first()?, m, ctx)),
    }
}

fn run_pass<F>(doc: &mut Doc, matcher: F)
where
    F: Fn(&[char], usize) -> Option<Match>,
{
    let text = doc.chars().to_vec();
    let mut pos = 0usize;
    while pos < text.len() {
        let Some(mut m) = matcher(&text, pos) else {
            pos += 1;
            continue;
        };
        m.text = text.get(m.begin..m.end).unwrap_or(&[]).iter().collect();
        let ctx = Context::new(&text, m.begin, m.end);
        if let Some(words) = read_match(&m, &ctx)
            && words != m.text
        {
            doc.replace(m.begin, m.end, &words);
        }
        pos = m.end.max(pos + 1);
    }
    doc.commit();
}

/// Runs all English number-reading pattern passes in Verbalis precedence order.
pub(crate) fn apply_numbers(doc: &mut Doc) {
    // 1. Dates
    run_pass(doc, match_slash_date);
    run_pass(doc, match_year_first_date);
    run_pass(doc, match_named_month_date);
    run_pass(doc, match_quarter);
    run_pass(doc, match_date);
    run_pass(doc, match_iso_date);

    // 2. Phones
    run_pass(doc, match_intl_phone);
    for fmt in PHONE_FORMATS {
        run_pass(doc, |t, p| match_phone(t, p, fmt));
    }

    // 3. Versions
    run_pass(doc, match_version);

    // 4. Operators, ranges, dimensions, signs, ratings
    run_pass(doc, match_equation_minus);
    run_pass(doc, match_difference);
    run_pass(doc, match_sum);
    run_pass(doc, match_marked_range);
    run_pass(doc, match_range);
    run_pass(doc, match_product);
    run_pass(doc, match_dimension);
    run_pass(doc, match_sign);
    run_pass(doc, match_rating);

    // 5. Fractions
    run_pass(doc, match_suffixed_fraction);
    run_pass(doc, match_fraction_unit);
    run_pass(doc, match_fraction);

    // 6. Times, primes, scores
    run_pass(doc, match_seconds);
    run_pass(doc, match_prime);
    run_pass(doc, match_time);
    run_pass(doc, match_hour);
    run_pass(doc, match_score);

    // 7. Money
    run_pass(doc, match_price);
    run_pass(doc, match_prefixed_money);
    run_pass(doc, match_money);

    // 8. Scales, percents, units
    run_pass(doc, match_scale_unit);
    run_pass(doc, match_scale);
    run_pass(doc, match_percent);
    run_pass(doc, match_per_unit);
    run_pass(doc, match_inch);
    run_pass(doc, match_unit);

    // 9. Ordinals, decades, Roman numerals, compounds, codes, plain numbers
    run_pass(doc, match_grouped_ordinal);
    run_pass(doc, match_ordinal);
    run_pass(doc, match_decade_range);
    run_pass(doc, match_decade);
    run_pass(doc, match_roman);
    run_pass(doc, match_compound);
    run_pass(doc, match_code);
    run_pass(doc, match_number);
}
