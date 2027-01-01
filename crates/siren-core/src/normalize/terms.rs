//! Web addresses, emails, file paths, UUIDs, handles, and English abbreviations/titles/addresses.

use super::spans::Doc;
use super::tables::{DIRECTIONS, MONTH_ABBREVIATIONS, STREET_TYPES, US_STATES};
use super::text_util::{
    Context, PUNCTUATION, before_name, before_number, before_value, contains_char, is_alnum,
    is_alpha, is_clear_after, is_clear_before, is_digit, is_latin, is_sentence_end, is_space,
    is_upper, is_word, join_non_empty, last_two_words, starts_with_str, to_lower_char,
    to_lower_string,
};

const DIGIT_WORDS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];

fn is_domain(labels: &[&[char]]) -> bool {
    let n = labels.len();
    if n < 2 {
        return false;
    }
    let last = to_lower_string(labels[n - 1]);
    if matches!(
        last.as_str(),
        "com"
            | "org"
            | "net"
            | "edu"
            | "gov"
            | "io"
            | "pl"
            | "de"
            | "fr"
            | "es"
            | "it"
            | "pt"
            | "uk"
            | "eu"
            | "at"
            | "ch"
            | "info"
            | "tv"
            | "co"
            | "br"
            | "me"
            | "mx"
            | "us"
            | "ru"
            | "nl"
    ) {
        return true;
    }
    n >= 3
        && last == "in"
        && matches!(
            to_lower_string(labels[n - 2]).as_str(),
            "gov" | "nic" | "org" | "co" | "ac" | "edu" | "net"
        )
}

fn is_file(part: &[char]) -> bool {
    let Some(dot) = part.iter().rposition(|&c| c == '.') else {
        return false;
    };
    if dot == 0 {
        return false;
    }
    let ext = to_lower_string(part.get(dot + 1..).unwrap_or(&[]));
    matches!(
        ext.as_str(),
        "pdf"
            | "jpg"
            | "jpeg"
            | "png"
            | "gif"
            | "csv"
            | "txt"
            | "doc"
            | "docx"
            | "xls"
            | "xlsx"
            | "ppt"
            | "pptx"
            | "zip"
            | "mp3"
            | "mp4"
            | "html"
            | "htm"
            | "php"
            | "js"
            | "py"
            | "exe"
            | "json"
            | "xml"
    )
}

fn is_path_char(c: char) -> bool {
    is_latin(c) || is_digit(c) || matches!(c, '.' | '-' | '_')
}

fn is_user_char(c: char) -> bool {
    is_word(c) || matches!(c, '.' | '-' | '+' | '%')
}

fn is_label_char(c: char) -> bool {
    is_word(c) || c == '-'
}

fn dotted(part: &[char]) -> String {
    let mut words = String::new();
    for (i, &c) in part.iter().enumerate() {
        let word = match c {
            '.' => "dot",
            '-' => "dash",
            '_' => "underscore",
            _ => "",
        };
        if !word.is_empty() {
            words.push(' ');
            words.push_str(word);
            words.push(' ');
        } else if is_digit(c) {
            let apart = !words.is_empty() && !words.ends_with(' ');
            let next = matches!(part.get(i + 1), Some(&n) if !matches!(n, '.' | '-' | '_'));
            if apart {
                words.push(' ');
            }
            if let Some(&dw) = DIGIT_WORDS.get((c as usize).wrapping_sub('0' as usize)) {
                words.push_str(dw);
            }
            if next {
                words.push(' ');
            }
        } else {
            words.push(c);
        }
    }
    words
}

fn read_uuid(text: &[char], pos: usize) -> Option<(usize, String)> {
    let is_hex = |c: char| is_digit(c) || ('a'..='f').contains(&c) || ('A'..='F').contains(&c);
    let mut end = pos;
    for len in [8usize, 4, 4, 4, 12] {
        if end > pos {
            if text.get(end) != Some(&'-') {
                return None;
            }
            end += 1;
        }
        for _ in 0..len {
            if !matches!(text.get(end), Some(&c) if is_hex(c)) {
                return None;
            }
            end += 1;
        }
    }
    if matches!(text.get(end), Some(&c) if is_word(c)) {
        return None;
    }
    let mut words = Vec::new();
    for &c in text.get(pos..end)? {
        if c == '-' {
            continue;
        }
        if is_digit(c) {
            if let Some(&dw) = DIGIT_WORDS.get((c as usize).wrapping_sub('0' as usize)) {
                words.push(dw.to_string());
            }
        } else {
            words.push(to_lower_char(c).to_string());
        }
    }
    Some((end, join_non_empty(&words, " ")))
}

fn read_address(text: &[char], pos: usize) -> Option<(usize, String)> {
    let mut host = pos;
    while matches!(text.get(host), Some(&c) if is_latin(c)) {
        host += 1;
    }
    let scheme_name = to_lower_string(text.get(pos..host).unwrap_or(&[]));
    let has_scheme = starts_with_str(text, host, "://")
        && matches!(
            scheme_name.as_str(),
            "http" | "https" | "ftp" | "sftp" | "file" | "ws" | "wss"
        );
    host = if has_scheme { host + 3 } else { pos };

    let mut user: &[char] = &[];
    if !has_scheme {
        let mut at = host;
        while matches!(text.get(at), Some(&c) if is_user_char(c)) {
            at += 1;
        }
        if at > host && text.get(at) == Some(&'@') {
            user = text.get(host..at).unwrap_or(&[]);
            host = at + 1;
        }
    }

    let mut labels: Vec<&[char]> = Vec::new();
    let mut end = host;
    loop {
        let mut label_end = end;
        while matches!(text.get(label_end), Some(&c) if is_label_char(c)) {
            label_end += 1;
        }
        if label_end == end {
            break;
        }
        if let Some(lbl) = text.get(end..label_end) {
            labels.push(lbl);
        }
        end = label_end;
        if text.get(end) != Some(&'.') || !matches!(text.get(end + 1), Some(&c) if is_label_char(c))
        {
            break;
        }
        end += 1;
    }

    let is_www = labels.first().is_some_and(|l| to_lower_string(l) == "www");
    let domain = is_domain(&labels);
    if labels.len() < 2 || !(has_scheme || is_www || domain || !user.is_empty()) {
        return None;
    }

    let mut path_end = end;
    if text.get(end) == Some(&'/') {
        while matches!(text.get(path_end), Some(&c) if !is_space(c)) {
            path_end += 1;
        }
        while path_end > end + 1
            && matches!(text.get(path_end - 1), Some(&c) if contains_char(PUNCTUATION, c))
        {
            path_end -= 1;
        }
    }

    let mut words = String::new();
    if !user.is_empty() {
        words.push_str(&dotted(user));
        words.push_str(" at ");
    }
    for (i, label) in labels.iter().enumerate() {
        if i > 0 {
            words.push_str(" dot ");
        }
        if i == 0 && is_www {
            words.push_str("w w w");
        } else {
            words.push_str(&dotted(label));
        }
    }
    let mut path = text.get(end..path_end).unwrap_or(&[]);
    while !path.is_empty() {
        let next = path.iter().skip(1).position(|&c| c == '/').map(|p| p + 1);
        let segment = match next {
            Some(n) => path.get(1..n).unwrap_or(&[]),
            None => path.get(1..).unwrap_or(&[]),
        };
        words.push_str(" slash");
        if !segment.is_empty() {
            words.push(' ');
            words.push_str(&dotted(segment));
        }
        path = match next {
            Some(n) => path.get(n..).unwrap_or(&[]),
            None => &[],
        };
    }
    Some((path_end, words))
}

fn read_handle(text: &[char], pos: usize) -> Option<(usize, String)> {
    if text.get(pos) != Some(&'@') {
        return None;
    }
    if pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_word(c)) {
        return None;
    }
    let mut end = pos + 1;
    while matches!(text.get(end), Some(&c) if is_word(c)) {
        end += 1;
    }
    let handle = text.get(pos + 1..end)?;
    if !handle.iter().any(|&c| is_alpha(c)) || !handle.iter().any(|&c| is_digit(c)) {
        return None;
    }
    if matches!(text.get(end), Some('@' | '.'))
        && matches!(text.get(end + 1), Some(&c) if is_word(c))
    {
        return None;
    }
    Some((end, format!("at {}", dotted(handle))))
}

fn read_path(text: &[char], pos: usize) -> Option<(usize, String)> {
    // upgrade / update
    let lower_word_end = |mut i: usize| {
        while matches!(text.get(i), Some('a'..='z')) {
            i += 1;
        }
        i
    };
    let first = lower_word_end(pos);
    if first - pos >= 3
        && starts_with_str(text, first, " / ")
        && (pos == 0 || matches!(text.get(pos - 1), Some(&c) if is_space(c)))
    {
        let second = lower_word_end(first + 3);
        if second - first - 3 >= 3 && is_clear_after(text, second, &[]) {
            let a: String = text.get(pos..first)?.iter().collect();
            let b: String = text.get(first + 3..second)?.iter().collect();
            return Some((second, format!("{a} slash {b}")));
        }
    }

    if pos > 0
        && let Some(&prev) = text.get(pos - 1)
        && !is_space(prev)
        && !matches!(
            prev,
            '(' | '"' | '\'' | '\u{201C}' | '\u{2018}' | '[' | '\u{00AB}' | '\u{00BB}'
        )
    {
        return None;
    }

    let mut end = pos;
    while matches!(text.get(end), Some(&c) if !is_space(c)) {
        end += 1;
    }
    while end > pos
        && matches!(
            text.get(end - 1),
            Some(&c) if contains_char(PUNCTUATION, c) || c == '\u{0964}'
        )
    {
        end -= 1;
    }
    let mut token = text.get(pos..end)?;
    if token.is_empty() {
        return None;
    }

    let mut words: Vec<String> = Vec::new();
    let mut sep = '/';
    if starts_with_str(text, pos, "file://") && token.len() >= 7 {
        words.push("file".to_string());
        words.push("colon".to_string());
        words.push("slash".to_string());
        words.push("slash".to_string());
        token = token.get(7..).unwrap_or(&[]);
    } else if token.len() > 3 && is_latin(token[0]) && token[1] == ':' && token[2] == '\\' {
        words.push(token[0].to_string());
        words.push("colon".to_string());
        token = token.get(2..).unwrap_or(&[]);
        sep = '\\';
    }

    let mut parts: Vec<&[char]> = Vec::new();
    let mut start = 0usize;
    loop {
        match token
            .get(start..)
            .and_then(|s| s.iter().position(|&c| c == sep))
        {
            Some(rel) => {
                parts.push(token.get(start..start + rel).unwrap_or(&[]));
                start += rel + 1;
            }
            None => {
                parts.push(token.get(start..).unwrap_or(&[]));
                break;
            }
        }
    }

    let rooted = parts.first().is_some_and(|p| p.is_empty()) || !words.is_empty();
    let valid = parts.iter().all(|p| p.iter().all(|&c| is_path_char(c)));
    let named = |p: &&[char]| p.len() >= 3 && p.iter().all(|c| c.is_ascii_lowercase());
    let named_parts = parts.iter().filter(|p| !p.is_empty()).count();
    let is_path = if rooted {
        named_parts >= 2
    } else {
        parts.len() >= 2 && parts.iter().all(named)
    };
    let single_file = parts.len() == 1
        && parts
            .first()
            .is_some_and(|p| is_file(p) && p.first().is_some_and(|&c| is_latin(c)));
    if !valid || !(is_path || single_file) {
        return None;
    }

    let slash_word = if sep == '/' { "slash" } else { "backslash" };
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            words.push(slash_word.to_string());
        }
        words.push(dotted(part));
    }
    Some((end, join_non_empty(&words, " ")))
}

// --- Abbreviation conditions ---

fn before_approximately(ctx: &Context<'_>) -> bool {
    let tail = ctx.tail();
    starts_with_str(tail, 0, " approx.")
        || ((starts_with_str(tail, 0, " ~") || starts_with_str(tail, 0, " \u{2248}"))
            && before_value(&Context::new(tail, 1, 2)))
}

fn after_street(ctx: &Context<'_>) -> bool {
    let Some((before, name)) = last_two_words(ctx.head()) else {
        return false;
    };
    let ordinal = name.len() > 2
        && is_digit(name[0])
        && (name.ends_with(&['s', 't'])
            || name.ends_with(&['n', 'd'])
            || name.ends_with(&['r', 'd'])
            || name.ends_with(&['t', 'h']));
    let numbered =
        before.last().is_some_and(|&c| is_digit(c)) && name.first().is_some_and(|&c| is_upper(c));
    let named = name.first().is_some_and(|&c| is_upper(c))
        && before
            .last()
            .is_some_and(|&c| !matches!(c, '.' | '!' | '?'))
        && !before_name(ctx);
    ordinal || numbered || named
}

fn after_number(ctx: &Context<'_>) -> bool {
    let mut head = ctx.head();
    if head.last() == Some(&' ') {
        head = &head[..head.len() - 1];
    }
    head.last().is_some_and(|&c| is_digit(c))
}

fn before_year(ctx: &Context<'_>) -> bool {
    let head = ctx.head();
    let dated = head.len() > 1
        && head.last() == Some(&'-')
        && matches!(head.get(head.len() - 2), Some(&c) if is_digit(c));
    !dated && before_number(ctx)
}

fn between_number_and_street(ctx: &Context<'_>) -> bool {
    let tail = ctx.tail();
    let Some(next) = tail.iter().position(|&c| c != ' ') else {
        return false;
    };
    let street = next > 0 && (is_upper(tail[next]) || is_digit(tail[next]));
    after_number(ctx) && street
}

fn before_zip(ctx: &Context<'_>) -> bool {
    let tail = ctx.tail();
    let start = usize::from(tail.first() == Some(&','));
    if tail.get(start) != Some(&' ') {
        return false;
    }
    let digits_start = start + 1;
    let mut end = digits_start;
    while matches!(text_get_char(tail, end), Some(c) if is_digit(c)) {
        end += 1;
    }
    end - digits_start == 5 && !matches!(tail.get(end), Some(&c) if is_word(c))
}

#[inline]
fn text_get_char(s: &[char], i: usize) -> Option<char> {
    s.get(i).copied()
}

fn after_town(ctx: &Context<'_>) -> bool {
    let head = ctx.head();
    let tail = ctx.tail();
    if !head.ends_with(&[',', ' ']) {
        return false;
    }
    if let Some(&first) = tail.first()
        && !matches!(first, '.' | ',' | ';' | ')' | '!' | '?')
    {
        return false;
    }
    let head = &head[..head.len() - 2];
    let mut comma = None;
    if head.len() >= 2 {
        for i in (0..head.len() - 1).rev() {
            if head[i] == ',' && head[i + 1] == ' ' {
                comma = Some(i);
                break;
            }
        }
    }
    let Some(comma_idx) = comma else {
        return false;
    };
    if !matches!(head.get(comma_idx + 2), Some(&c) if is_upper(c)) {
        return false;
    }
    head.get(..comma_idx)
        .is_some_and(|s| s.iter().any(|&c| is_digit(c)))
}

struct AbbrevEntry {
    key: String,
    readings: Vec<AbbrevReading>,
    closing: bool,
}

#[derive(Clone, Copy)]
enum AbbrevCond {
    Always,
    BeforeNumber,
    BeforeName,
    AfterStreet,
    AfterNumber,
    BeforeYear,
    BetweenNumberAndStreet,
    BeforeZip,
    AfterTown,
    BeforeApproximately,
}

struct AbbrevReading {
    words: &'static str,
    cond: AbbrevCond,
}

impl AbbrevReading {
    fn matches(&self, ctx: &Context<'_>) -> bool {
        match self.cond {
            AbbrevCond::Always => true,
            AbbrevCond::BeforeNumber => before_number(ctx),
            AbbrevCond::BeforeName => before_name(ctx),
            AbbrevCond::AfterStreet => after_street(ctx),
            AbbrevCond::AfterNumber => after_number(ctx),
            AbbrevCond::BeforeYear => before_year(ctx),
            AbbrevCond::BetweenNumberAndStreet => between_number_and_street(ctx),
            AbbrevCond::BeforeZip => before_zip(ctx),
            AbbrevCond::AfterTown => after_town(ctx),
            AbbrevCond::BeforeApproximately => before_approximately(ctx),
        }
    }
}

fn build_abbreviations() -> Vec<AbbrevEntry> {
    let mut map: std::collections::BTreeMap<String, (Vec<AbbrevReading>, bool)> =
        std::collections::BTreeMap::new();

    let mut set = |key: &str, readings: Vec<AbbrevReading>, closing: bool| {
        map.insert(key.to_string(), (readings, closing));
    };

    // Base abbreviations
    set(
        "#",
        vec![AbbrevReading {
            words: "number",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "No.",
        vec![AbbrevReading {
            words: "number",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "no.",
        vec![AbbrevReading {
            words: "number",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "Nos.",
        vec![AbbrevReading {
            words: "numbers",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "vol.",
        vec![AbbrevReading {
            words: "volume",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "Tel.",
        vec![AbbrevReading {
            words: "telephone",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "Vol.",
        vec![AbbrevReading {
            words: "volume",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "p.",
        vec![AbbrevReading {
            words: "page",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "pp.",
        vec![AbbrevReading {
            words: "pages",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "ch.",
        vec![AbbrevReading {
            words: "chapter",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "Ch.",
        vec![AbbrevReading {
            words: "chapter",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "fig.",
        vec![AbbrevReading {
            words: "figure",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "Fig.",
        vec![AbbrevReading {
            words: "figure",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "401(k)",
        vec![AbbrevReading {
            words: "four oh one k",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "e.g.",
        vec![AbbrevReading {
            words: "for example",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "i.e.",
        vec![AbbrevReading {
            words: "that is",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "etc.",
        vec![AbbrevReading {
            words: "et cetera",
            cond: AbbrevCond::Always,
        }],
        true,
    );
    set(
        "vs.",
        vec![AbbrevReading {
            words: "versus",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "Mr.",
        vec![AbbrevReading {
            words: "Mister",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "Mrs.",
        vec![AbbrevReading {
            words: "Missus",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "Dr.",
        vec![AbbrevReading {
            words: "Doctor",
            cond: AbbrevCond::BeforeName,
        }],
        false,
    );
    set(
        "St.",
        vec![
            AbbrevReading {
                words: "Street",
                cond: AbbrevCond::AfterStreet,
            },
            AbbrevReading {
                words: "Saint",
                cond: AbbrevCond::BeforeName,
            },
            AbbrevReading {
                words: "Street",
                cond: AbbrevCond::Always,
            },
        ],
        true,
    );
    set(
        "&c.",
        vec![AbbrevReading {
            words: "et cetera",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "&c",
        vec![AbbrevReading {
            words: "et cetera",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "No",
        vec![AbbrevReading {
            words: "number",
            cond: AbbrevCond::BeforeNumber,
        }],
        false,
    );
    set(
        "approx.",
        vec![AbbrevReading {
            words: "approximately",
            cond: AbbrevCond::Always,
        }],
        false,
    );
    set(
        "a",
        vec![AbbrevReading {
            words: "an",
            cond: AbbrevCond::BeforeApproximately,
        }],
        false,
    );
    set(
        "A",
        vec![AbbrevReading {
            words: "An",
            cond: AbbrevCond::BeforeApproximately,
        }],
        false,
    );

    // Months
    for &(abbr, name) in MONTH_ABBREVIATIONS {
        let lower = abbr.to_ascii_lowercase();
        let upper = abbr.to_ascii_uppercase();
        for form in [abbr, lower.as_str(), upper.as_str()] {
            if form == "mar" {
                continue;
            }
            for key in [form.to_string(), format!("{form}.")] {
                map.insert(
                    key,
                    (
                        vec![
                            AbbrevReading {
                                words: name,
                                cond: AbbrevCond::BeforeNumber,
                            },
                            AbbrevReading {
                                words: name,
                                cond: AbbrevCond::AfterNumber,
                            },
                        ],
                        false,
                    ),
                );
            }
            map.insert(
                format!("{form}-"),
                (
                    vec![AbbrevReading {
                        words: name,
                        cond: AbbrevCond::BeforeYear,
                    }],
                    false,
                ),
            );
        }
    }

    // US States
    for &(code, state) in US_STATES {
        map.insert(
            code.to_string(),
            (
                vec![
                    AbbrevReading {
                        words: state,
                        cond: AbbrevCond::BeforeZip,
                    },
                    AbbrevReading {
                        words: state,
                        cond: AbbrevCond::AfterTown,
                    },
                ],
                false,
            ),
        );
    }

    // Street types (inserted at front so St. keeps Street after_street first, Saint before_name second)
    for &(abbr, name) in STREET_TYPES {
        for key in [abbr.to_string(), format!("{abbr}.")] {
            let entry = map
                .entry(key.clone())
                .or_insert_with(|| (Vec::new(), false));
            entry.0.insert(
                0,
                AbbrevReading {
                    words: name,
                    cond: AbbrevCond::AfterStreet,
                },
            );
            if key.ends_with('.') {
                entry.1 = true;
            }
        }
    }

    // Directions
    for &(abbr, name) in DIRECTIONS {
        for key in [abbr.to_string(), format!("{abbr}.")] {
            map.insert(
                key,
                (
                    vec![AbbrevReading {
                        words: name,
                        cond: AbbrevCond::BetweenNumberAndStreet,
                    }],
                    false,
                ),
            );
        }
    }

    let mut entries: Vec<AbbrevEntry> = map
        .into_iter()
        .map(|(key, (readings, closing))| AbbrevEntry {
            key,
            readings,
            closing,
        })
        .collect();
    entries.sort_by_key(|a| std::cmp::Reverse(a.key.chars().count()));
    entries
}

fn read_abbreviation(
    text: &[char],
    pos: usize,
    entries: &[AbbrevEntry],
) -> Option<(usize, String)> {
    for entry in entries {
        if !starts_with_str(text, pos, &entry.key) {
            continue;
        }
        let key_len = entry.key.chars().count();
        let end = pos + key_len;
        if let Some(last) = entry.key.chars().last()
            && is_word(last)
            && !is_clear_after(text, end, &[])
            && !matches!(text.get(end), Some(&c) if is_digit(c))
        {
            continue;
        }
        let ctx = Context::new(text, pos, end);
        let Some(chosen) = entry.readings.iter().find(|r| r.matches(&ctx)) else {
            continue;
        };
        let mut words = chosen.words.to_string();
        let is_title = matches!(chosen.cond, AbbrevCond::BeforeName);
        let closing = entry.closing && !is_title;
        if entry.key.ends_with('.')
            && (is_sentence_end(text, end, false) || (closing && is_sentence_end(text, end, true)))
        {
            words.push('.');
        }
        if matches!(text.get(end), Some(&c) if is_word(c)) {
            words.push(' ');
        }
        return Some((end, words));
    }
    None
}

/// Applies web/address/path/UUID/handle expansion and/or abbreviation expansion.
pub(crate) fn apply_terms(doc: &mut Doc, expand_web: bool, expand_terms: bool) {
    if !expand_web && !expand_terms {
        return;
    }
    let text = doc.chars().to_vec();
    let entries = if expand_terms {
        build_abbreviations()
    } else {
        Vec::new()
    };

    let mut pos = 0usize;
    while pos < text.len() {
        let mut found: Option<(usize, String)> = None;
        let scheme = expand_web
            && (starts_with_str(&text, pos, "http://") || starts_with_str(&text, pos, "https://"));
        if scheme && pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_alnum(c)) {
            let (end, mut words) = match read_address(&text, pos) {
                Some(res) => res,
                None => {
                    let mut end = pos;
                    while matches!(text.get(end), Some(&c) if !is_space(c)) {
                        end += 1;
                    }
                    let raw: String = text.get(pos..end).unwrap_or(&[]).iter().collect();
                    (end, raw)
                }
            };
            words.insert(0, ' ');
            found = Some((end, words));
        } else if is_clear_before(&text, pos, &['.']) {
            if expand_web {
                found = read_uuid(&text, pos)
                    .or_else(|| read_address(&text, pos))
                    .or_else(|| read_path(&text, pos))
                    .or_else(|| read_handle(&text, pos));
            }
            if found.is_none() && expand_terms {
                found = read_abbreviation(&text, pos, &entries);
            }
        }

        if let Some((end, words)) = found {
            doc.replace(pos, end, &words);
            pos = end;
        } else {
            pos += 1;
        }
    }
    doc.commit();
}
