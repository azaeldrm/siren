//! Unicode, mojibake, HTML entity, dash, fraction, power, and whitespace normalization steps.

use super::spans::Doc;
use super::tables::lookup_html_entity;
use super::text_util::{
    DASHES, contains_char, is_alnum, is_alpha, is_digit, is_space, is_word, starts_with_str,
};

const WINDOWS_1252: [char; 32] = [
    '\u{20AC}', '\u{0081}', '\u{201A}', '\u{0192}', '\u{201E}', '\u{2026}', '\u{2020}', '\u{2021}',
    '\u{02C6}', '\u{2030}', '\u{0160}', '\u{2039}', '\u{0152}', '\u{008D}', '\u{017D}', '\u{008F}',
    '\u{0090}', '\u{2018}', '\u{2019}', '\u{201C}', '\u{201D}', '\u{2022}', '\u{2013}', '\u{2014}',
    '\u{02DC}', '\u{2122}', '\u{0161}', '\u{203A}', '\u{0153}', '\u{009D}', '\u{017E}', '\u{0178}',
];

fn win1252_byte(c: char) -> Option<u8> {
    let code = c as u32;
    if (0x80..=0xFF).contains(&code) {
        return Some(code as u8);
    }
    WINDOWS_1252
        .iter()
        .position(|&w| w == c)
        .map(|idx| (0x80 + idx) as u8)
}

fn read_mojibake_utf8(text: &[char], pos: usize) -> Option<(usize, String)> {
    let lead = win1252_byte(*text.get(pos)?)?;
    let len = match lead {
        0xC2..=0xDF => 2usize,
        0xE0..=0xEF => 3usize,
        0xF0..=0xF4 => 4usize,
        _ => return None,
    };
    if pos + len > text.len() {
        return None;
    }
    let mask = 0x7Fu32 >> len;
    let mut code = (lead as u32) & mask;
    for k in 1..len {
        let b = win1252_byte(*text.get(pos + k)?)?;
        if !(0x80..=0xBF).contains(&b) {
            return None;
        }
        code = (code << 6) | ((b & 0x3F) as u32);
    }
    if (len == 3 && code < 0x800) || (len == 4 && !(0x10000..=0x10FFFF).contains(&code)) {
        return None;
    }
    let ch = char::from_u32(code)?;
    let latin = (0xA0..=0x24F).contains(&code);
    let devanagari = (0x900..=0x97F).contains(&code);
    let punctuation = (0x2010..=0x206F).contains(&code) || code == 0x20AC || code == 0x2122;
    if !latin && !devanagari && !punctuation && len < 4 {
        return None;
    }
    Some((pos + len, ch.to_string()))
}

fn canonical_char(c: char) -> Option<&'static str> {
    match c {
        '\u{2026}' => Some("..."),
        '\u{00AB}' | '\u{00BB}' | '\u{201E}' | '\u{201C}' | '\u{201D}' | '\u{201F}'
        | '\u{02DD}' => Some("\""),
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' | '\u{00B4}' | '`' | '\u{02BC}' => {
            Some("'")
        }
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' => Some(""),
        _ => None,
    }
}

fn is_guillemet_quote(c: char) -> bool {
    matches!(c, '\u{00AB}' | '\u{00BB}')
}

fn read_entity(text: &[char], pos: usize) -> Option<(usize, String)> {
    if text.get(pos) != Some(&'&') || pos + 2 >= text.len() {
        return None;
    }
    let mut end = pos + 1;
    let mut decoded = String::new();
    if text.get(end) == Some(&'#') {
        let hex = matches!(text.get(end + 1), Some('x' | 'X'));
        let digits_start = end + 1 + usize::from(hex);
        end = digits_start;
        let mut code = 0u32;
        while end < text.len() && end - digits_start < 7 {
            let c = text[end];
            if !c.is_ascii() {
                break;
            }
            let val = if is_digit(c) {
                (c as u32) - ('0' as u32)
            } else if hex && c.is_ascii_hexdigit() {
                ((c.to_ascii_lowercase() as u32) - ('a' as u32)) + 10
            } else {
                break;
            };
            code = code
                .saturating_mul(if hex { 16 } else { 10 })
                .saturating_add(val);
            end += 1;
        }
        if end == digits_start || text.get(end) != Some(&';') || code == 0 {
            return None;
        }
        let ch = char::from_u32(code)?;
        end += 1;
        if let Some(canon) = canonical_char(ch) {
            decoded.push_str(canon);
        } else if contains_char(DASHES, ch) {
            decoded.push('-');
        } else if ch == '\u{00A0}' {
            decoded.push(' ');
        } else {
            decoded.push(ch);
        }
    } else {
        let mut name_end = end;
        while name_end < text.len() && name_end - end < 8 {
            let c = text[name_end];
            if !c.is_ascii() || !is_alnum(c) {
                break;
            }
            name_end += 1;
        }
        let mut matched = None;
        while name_end > end + 1 {
            let name: String = text.get(end..name_end)?.iter().collect();
            let has_semi = text.get(name_end) == Some(&';');
            if let Some(val) = lookup_html_entity(&name)
                && (has_semi || name_end - end >= 4)
            {
                matched = Some((name_end + usize::from(has_semi), val));
                break;
            }
            name_end -= 1;
        }
        let (new_end, val) = matched?;
        end = new_end;
        decoded.push_str(val);
    }
    Some((end, decoded))
}

fn read_lost(text: &[char], pos: usize) -> Option<(usize, &'static str)> {
    if starts_with_str(text, pos, "\u{00EF}\u{00BF}\u{00BD}") {
        return Some((pos + 3, ""));
    }
    if text.get(pos) == Some(&'\u{FFFD}') {
        return Some((pos + 1, ""));
    }
    None
}

fn read_ellipsis(text: &[char], pos: usize) -> Option<(usize, &'static str)> {
    let end = if starts_with_str(text, pos, "...") {
        pos + 3
    } else if text.get(pos) == Some(&'\u{2026}') {
        pos + 1
    } else {
        return None;
    };
    if matches!(text.get(end), Some(&c) if is_digit(c)) {
        Some((end, "... "))
    } else {
        None
    }
}

fn is_dash(c: char) -> bool {
    c == '-' || contains_char(DASHES, c)
}

fn dash_end(text: &[char], pos: usize) -> usize {
    if matches!(text.get(pos), Some(&c) if contains_char(DASHES, c)) {
        return pos + 1;
    }
    let mut end = pos;
    while matches!(text.get(end), Some('-')) {
        end += 1;
    }
    if end - pos >= 2 { end } else { pos }
}

fn read_dash(text: &[char], pos: usize) -> Option<(usize, usize, &'static str)> {
    let mut end = dash_end(text, pos);
    if end == pos {
        return None;
    }

    let mut word_end = end;
    while matches!(text.get(word_end), Some(&c) if is_alpha(c)) {
        word_end += 1;
    }
    let number_after = matches!(text.get(end), Some(&c) if is_digit(c));
    let pause = if text.get(pos) == Some(&'\u{2014}') {
        number_after || word_end - end >= 3
    } else {
        end - pos >= 2 && word_end - end >= 4
    };
    let digits_both =
        pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_digit(c)) && number_after;
    let word_both = pos > 0
        && matches!(text.get(pos - 1), Some(&c) if is_word(c))
        && matches!(text.get(end), Some(&c) if is_word(c));
    if word_both && (!pause || digits_both) {
        return Some((pos, end, "-"));
    }

    let mut begin = pos;
    while begin > 0 && matches!(text.get(begin - 1), Some(&c) if is_space(c)) {
        begin -= 1;
    }
    let mut next = end;
    while next < text.len() {
        while matches!(text.get(next), Some(&c) if is_space(c)) {
            next += 1;
        }
        if !matches!(text.get(next), Some(&c) if is_dash(c)) {
            break;
        }
        while matches!(text.get(next), Some(&c) if is_dash(c)) {
            next += 1;
        }
        end = next;
    }
    while matches!(text.get(end), Some(&c) if is_space(c)) {
        end += 1;
    }
    let range = begin > 0
        && matches!(text.get(begin - 1), Some(&c) if is_digit(c))
        && matches!(text.get(end), Some(&c) if is_digit(c));
    Some((begin, end, if range { "-" } else { " - " }))
}

fn read_spaced_range(text: &[char], pos: usize) -> Option<(usize, &'static str)> {
    if pos > 0
        && text.get(pos) == Some(&' ')
        && text.get(pos + 1) == Some(&'-')
        && matches!(text.get(pos - 1), Some(&c) if is_digit(c))
        && matches!(text.get(pos + 2), Some(&c) if is_digit(c))
    {
        Some((pos + 2, "-"))
    } else {
        None
    }
}

fn read_power(text: &[char], pos: usize) -> Option<(usize, &'static str)> {
    let ch = *text.get(pos)?;
    if ch != '2' && ch != '3' {
        return None;
    }
    if matches!(text.get(pos + 1), Some(&c) if is_alnum(c)) {
        return None;
    }
    for unit in ["km", "cm", "mm", "dm", "ft", "m"] {
        let ulen = unit.len();
        if pos < ulen {
            continue;
        }
        let start = pos - ulen;
        if !starts_with_str(text, start, unit) {
            continue;
        }
        let before = if start > 0 && text.get(start - 1) == Some(&' ') {
            start - 1
        } else {
            start
        };
        if before > 0 && matches!(text.get(before - 1), Some(&c) if is_digit(c)) {
            return Some((pos + 1, if ch == '2' { "\u{00B2}" } else { "\u{00B3}" }));
        }
        return None;
    }
    None
}

fn is_degree(text: &[char], pos: usize) -> bool {
    let ch = match text.get(pos) {
        Some(&c) => c,
        None => return false,
    };
    if ch != '\u{02DA}' && ch != '\u{00BA}' {
        return false;
    }
    let mut before = pos;
    while before > 0 && matches!(text.get(before - 1), Some(&c) if is_space(c)) {
        before -= 1;
    }
    if before == 0 || !matches!(text.get(before - 1), Some(&c) if is_digit(c)) {
        return false;
    }
    if ch == '\u{02DA}' {
        return true;
    }
    matches!(text.get(pos + 1), Some('C' | 'F'))
        && !matches!(text.get(pos + 2), Some(&c) if is_word(c))
}

fn vulgar_fraction(text: &[char], pos: usize) -> Option<String> {
    let frac = match *text.get(pos)? {
        '\u{00BD}' => "1/2",
        '\u{00BC}' => "1/4",
        '\u{00BE}' => "3/4",
        '\u{2153}' => "1/3",
        '\u{2154}' => "2/3",
        _ => return None,
    };
    let letter_before = pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_alpha(c));
    let letter_after = matches!(text.get(pos + 1), Some(&c) if is_alpha(c));
    if letter_before || letter_after {
        return None;
    }
    let digit_before = pos > 0 && matches!(text.get(pos - 1), Some(&c) if is_digit(c));
    if digit_before {
        Some(format!(" {frac}"))
    } else {
        Some(frac.to_string())
    }
}

/// Applies the main Unicode normalization step (deferring guillemets until after numbers).
pub(crate) fn apply_normalize(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i < text.len() {
        if let Some((end, rep)) = read_mojibake_utf8(&text, i) {
            doc.replace(i, end, &rep);
            i = end;
            continue;
        }
        if let Some((end, rep)) = read_entity(&text, i) {
            doc.replace(i, end, &rep);
            i = end;
            continue;
        }
        if let Some((end, rep)) = read_lost(&text, i) {
            doc.replace(i, end, rep);
            i = end;
            continue;
        }
        if let Some((end, rep)) = read_ellipsis(&text, i) {
            doc.replace(i, end, rep);
            i = end;
            continue;
        }
        if let Some((begin, end, rep)) = read_dash(&text, i) {
            doc.replace(begin, end, rep);
            i = end;
            continue;
        }
        if let Some((end, rep)) = read_spaced_range(&text, i) {
            doc.replace(i, end, rep);
            i = end;
            continue;
        }
        if let Some((end, rep)) = read_power(&text, i) {
            doc.replace(i, end, rep);
            i = end;
            continue;
        }

        let ch = text[i];
        if is_degree(&text, i) {
            doc.replace(i, i + 1, "\u{00B0}");
        } else if let Some(frac) = vulgar_fraction(&text, i) {
            doc.replace(i, i + 1, &frac);
        } else if let Some(canon) = canonical_char(ch)
            && !is_guillemet_quote(ch)
        {
            doc.replace(i, i + 1, canon);
        }
        i += 1;
    }
    doc.commit();
}

/// Converts guillemets (`«`, `»`) to straight double quotes after number scanning.
pub(crate) fn apply_guillemets(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    for (i, &ch) in text.iter().enumerate() {
        if is_guillemet_quote(ch) {
            doc.replace(i, i + 1, "\"");
        }
    }
    doc.commit();
}

fn is_closing_punctuation(text: &[char], pos: usize) -> bool {
    let Some(&ch) = text.get(pos) else {
        return false;
    };
    let ellipsis = starts_with_str(text, pos, "...");
    let decimal = matches!(text.get(pos + 1), Some(&c) if is_digit(c));
    matches!(ch, ',' | '!' | '?' | ';' | ':') || (ch == '.' && !ellipsis && !decimal)
}

/// Composes common Latin NFD `(base, combining mark)` sequences directly in the `Doc`
/// so spans remain exact.
pub(crate) fn apply_common_latin_nfc(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i + 1 < text.len() {
        let base = text[i];
        let mark = text[i + 1];
        if ('\u{0300}'..='\u{036F}').contains(&mark) {
            let mut tmp = String::with_capacity(8);
            tmp.push(base);
            tmp.push(mark);
            let composed = crate::phonemes::compose_common_latin_nfc_str(&tmp);
            if composed.chars().count() == 1 {
                doc.replace(i, i + 2, &composed);
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    doc.commit();
}

/// Trims edge whitespace, collapses internal runs, and drops spaces before closing punctuation.
pub(crate) fn apply_trim(doc: &mut Doc) {
    let text = doc.chars().to_vec();
    let mut i = 0usize;
    while i < text.len() {
        if !is_space(text[i]) {
            i += 1;
            continue;
        }
        let mut end = i;
        let mut newline = false;
        while let Some(&c) = text.get(end) {
            if !is_space(c) {
                break;
            }
            newline |= c == '\n';
            end += 1;
        }
        let closing = !newline && is_closing_punctuation(&text, end);
        let rep = if i == 0 || end == text.len() || closing {
            ""
        } else if newline {
            "\n"
        } else {
            " "
        };
        let needs_edit = match rep {
            "" => end > i,
            "\n" => !(end == i + 1 && text[i] == '\n'),
            " " => !(end == i + 1 && text[i] == ' '),
            _ => true,
        };
        if needs_edit {
            doc.replace(i, end, rep);
        }
        i = end;
    }
    doc.commit();
}

/// Strips common Latin diacritics (including multi-letter ligatures) to ASCII
/// base letters for deterministic fallback. Returns `None` for unmapped
/// Latin-Extended characters and non-Latin characters.
pub fn fold_latin_to_ascii(c: char) -> Option<&'static str> {
    let lower = c.to_lowercase().next()?;
    let mapped = match lower {
        'a' => "a",
        'b' => "b",
        'c' => "c",
        'd' => "d",
        'e' => "e",
        'f' => "f",
        'g' => "g",
        'h' => "h",
        'i' => "i",
        'j' => "j",
        'k' => "k",
        'l' => "l",
        'm' => "m",
        'n' => "n",
        'o' => "o",
        'p' => "p",
        'q' => "q",
        'r' => "r",
        's' => "s",
        't' => "t",
        'u' => "u",
        'v' => "v",
        'w' => "w",
        'x' => "x",
        'y' => "y",
        'z' => "z",
        'æ' | 'ǽ' | 'ǣ' => "ae",
        'œ' => "oe",
        'ß' | 'ẞ' => "ss",
        'ĳ' => "ij",
        'ǆ' | 'ǅ' | 'Ǆ' => "dz",
        'ǉ' | 'ǈ' | 'Ǉ' => "lj",
        'ǌ' | 'ǋ' | 'Ǌ' => "nj",
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' | 'ǎ' | 'ǟ' | 'ǡ' | 'ǻ' | 'ȁ' | 'ȃ'
        | 'ȧ' | 'ạ' | 'ả' | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ' | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ' => {
            "a"
        }
        'ƀ' | 'ɓ' | 'ƃ' | 'ḅ' | 'ḇ' => "b",
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' | 'ƈ' | 'ȼ' | 'ḉ' => "c",
        'ď' | 'đ' | 'ḍ' | 'ḏ' | 'ð' | 'ɗ' | 'ƌ' | 'ḑ' | 'ḓ' => "d",
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' | 'ǝ' | 'ȅ' | 'ȇ' | 'ȩ' | 'ɇ' | 'ẹ'
        | 'ẻ' | 'ẽ' | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ' | 'ḕ' | 'ḗ' | 'ḙ' | 'ḛ' | 'ḝ' => {
            "e"
        }
        'ƒ' | 'ḟ' => "f",
        'ĝ' | 'ğ' | 'ġ' | 'ģ' | 'ǧ' | 'ǵ' | 'ɠ' | 'ǥ' | 'ḡ' => "g",
        'ħ' | 'ȟ' | 'ḣ' | 'ḥ' | 'ḧ' | 'ḩ' | 'ḫ' | 'ẖ' => "h",
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ı' | 'ǐ' | 'ȉ' | 'ȋ' | 'ɨ' | 'ỉ' | 'ị'
        | 'ḭ' | 'ḯ' => "i",
        'ĵ' | 'ǰ' | 'ɉ' => "j",
        'ķ' | 'ƙ' | 'ǩ' | 'ḱ' | 'ḳ' | 'ḵ' => "k",
        'ĺ' | 'ļ' | 'ľ' | 'ł' | 'ƚ' | 'ȴ' | 'ḷ' | 'ḹ' | 'ḻ' | 'ḽ' => "l",
        'ḿ' | 'ṁ' | 'ṃ' => "m",
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ŋ' | 'ǹ' | 'ṅ' | 'ṇ' | 'ṉ' | 'ṋ' => "n",
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ŏ' | 'ő' | 'ơ' | 'ǒ' | 'ǫ' | 'ǭ' | 'ȯ' | 'ȍ'
        | 'ȏ' | 'ȫ' | 'ȭ' | 'ȱ' | 'ǿ' | 'ọ' | 'ỏ' | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ' | 'ớ' | 'ờ'
        | 'ở' | 'ỡ' | 'ợ' | 'ṍ' | 'ṏ' | 'ṑ' | 'ṓ' => "o",
        'ƥ' | 'ṕ' | 'ṗ' => "p",
        'ŕ' | 'ŗ' | 'ř' | 'ȑ' | 'ȓ' | 'ɍ' | 'ṙ' | 'ṛ' | 'ṝ' | 'ṟ' => "r",
        'ś' | 'ş' | 'š' | 'ș' | 'ṡ' | 'ṣ' | 'ṥ' | 'ṧ' | 'ṩ' => "s",
        'ţ' | 'ť' | 'ț' | 'ƭ' | 'þ' | 'ṫ' | 'ṭ' | 'ṯ' | 'ṱ' | 'ẗ' => "t",
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' | 'ư' | 'ǔ' | 'ǖ' | 'ǘ' | 'ǚ'
        | 'ǜ' | 'ȕ' | 'ȗ' | 'ʉ' | 'ụ' | 'ủ' | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự' | 'ṳ' | 'ṵ' | 'ṷ'
        | 'ṹ' | 'ṻ' => "u",
        'ṽ' | 'ṿ' => "v",
        'ŵ' | 'ƿ' | 'ẁ' | 'ẃ' | 'ẅ' | 'ẇ' | 'ẉ' | 'ẘ' => "w",
        'ẋ' | 'ẍ' => "x",
        'ý' | 'ÿ' | 'ŷ' | 'ȳ' | 'ɏ' | 'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' | 'ẙ' => "y",
        'ź' | 'ż' | 'ž' | 'ƶ' | 'ẑ' | 'ẓ' | 'ẕ' => "z",
        _ => return None,
    };
    Some(mapped)
}
