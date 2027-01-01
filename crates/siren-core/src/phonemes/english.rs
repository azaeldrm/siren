//! English lexicon + morphological rules + neural G2P fallback pipeline.

use crate::normalize::fold_latin_to_ascii;
use crate::phonemes::context_rules;
use crate::phonemes::lexicon::Lexicon;
use crate::phonemes::protophone::ProtophoneModel;
use crate::phonemes::stress::{
    self, PRIMARY_STRESS, SECONDARY_STRESS, StressLevel, is_ipa_consonant, is_ipa_vowel, is_us_tau,
};
use crate::phonemes::tokenizer::{
    self, Token, is_all_lower, is_all_upper, is_alpha, is_latin_letter, to_lower_cow,
};
use crate::phonemes::{EnglishAccent, PhonemeWord, PhonemizedText};

#[derive(Default, Clone, Copy)]
struct Context {
    vowel_next: Option<bool>,
}

#[inline]
fn is_alphabet_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
}

#[inline]
fn is_alphabet_consonant(c: char) -> bool {
    matches!(
        c,
        'b' | 'c'
            | 'd'
            | 'f'
            | 'g'
            | 'h'
            | 'j'
            | 'k'
            | 'l'
            | 'm'
            | 'n'
            | 'p'
            | 'q'
            | 'r'
            | 's'
            | 't'
            | 'v'
            | 'w'
            | 'x'
            | 'z'
    )
}

#[inline]
fn is_symbol_word(c: char) -> Option<&'static str> {
    match c {
        '%' => Some("percent"),
        '&' => Some("and"),
        '+' => Some("plus"),
        '@' => Some("at"),
        '=' => Some("equals"),
        _ => None,
    }
}

#[inline]
pub(crate) fn is_punctuation(c: char) -> bool {
    matches!(
        c,
        ';' | ':'
            | ','
            | '.'
            | '!'
            | '?'
            | '-'
            | '\''
            | '…'
            | '|'
            | '।'
            | '॥'
            | '¿'
            | '¡'
            | '—'
            | '«'
            | '»'
            | '"'
    )
}

#[inline]
pub(crate) fn is_silent_punctuation(c: char) -> bool {
    matches!(c, '(' | ')' | '[' | ']' | '{' | '}')
}

#[inline]
fn is_soft_punct(c: char) -> bool {
    matches!(c, '.' | '-')
}

/// Built-in fallback IPA pronunciation for ASCII letters `a..z` when a lexicon lacks them.
#[inline]
fn builtin_letter_ipa(c: char, accent: EnglishAccent) -> Option<&'static str> {
    let ipa = match c.to_ascii_lowercase() {
        'a' => "ˈA",
        'b' => "bˈi",
        'c' => "sˈi",
        'd' => "dˈi",
        'e' => "ˈi",
        'f' => "ˈɛf",
        'g' => "ʤˈi",
        'h' => "ˈAʧ",
        'i' => "ˈI",
        'j' => "ʤˈA",
        'k' => "kˈA",
        'l' => "ˈɛl",
        'm' => "ˈɛm",
        'n' => "ˈɛn",
        'o' => {
            return Some(match accent {
                EnglishAccent::Us => "ˈO",
                EnglishAccent::Gb => "ˈQ",
            });
        }
        'p' => "pˈi",
        'q' => "kjˈu",
        'r' => {
            return Some(match accent {
                EnglishAccent::Us => "ˈɑɹ",
                EnglishAccent::Gb => "ˈɑː",
            });
        }
        's' => "ˈɛs",
        't' => "tˈi",
        'u' => "jˈu",
        'v' => "vˈi",
        'w' => "dˈʌbᵊljˌu",
        'x' => "ˈɛks",
        'y' => "wˈI",
        'z' => {
            return Some(match accent {
                EnglishAccent::Us => "zˈi",
                EnglishAccent::Gb => "zˈɛd",
            });
        }
        _ => return None,
    };
    Some(ipa)
}

pub(crate) fn phonemize_text(
    accent: EnglishAccent,
    lexicon: &Lexicon,
    g2p: Option<&ProtophoneModel>,
    text: &str,
    context_rules_enabled: bool,
) -> PhonemizedText {
    if text.is_empty() {
        return PhonemizedText {
            phonemes: String::new(),
            words: Vec::new(),
            unknown_symbols: 0,
        };
    }

    let tokens = tokenizer::tokenize(text);
    let mut result = String::with_capacity(text.len() * 2);
    let mut words = Vec::with_capacity(tokens.len());
    let mut unknown_symbols = 0usize;
    let british = accent == EnglishAccent::Gb;

    for (i, token) in tokens.iter().enumerate() {
        let ctx = compute_context(i, &tokens, lexicon, british);
        let mut emitted = false;

        let mut ph = if context_rules_enabled {
            context_rules::apply_rule(&tokens, i, lexicon, g2p, british).map(str::to_owned)
        } else {
            None
        };
        if ph.is_none() {
            ph = lookup_lexicon_and_rules(lexicon, british, token.text, ctx);
        }
        if ph.is_none()
            && let Some(model) = g2p
        {
            ph = model.phonemize_word(token.text);
        }

        // Count any non-Latin, non-punct, non-digit characters inside a mixed word token
        // that the grapheme model cannot encode.
        if let Some(ref p) = ph
            && !p.is_empty()
        {
            result.push_str(p);
            words.push(PhonemeWord {
                phonemes: p.clone(),
                span: token.span,
            });
            emitted = true;
        }

        if !emitted {
            let mut chars = token.text.chars();
            let first = chars.next();
            let is_single = first.is_some() && chars.next().is_none();

            if let Some(ch) = first
                && is_single
                && is_punctuation(ch)
            {
                let is_last = i + 1 == tokens.len();
                if !is_soft_punct(ch) || token.whitespace || is_last {
                    result.push(ch);
                }
            } else if let Some(ch) = first
                && is_single
                && is_silent_punctuation(ch)
            {
                // Silent punctuation (parentheses and brackets): omitted from phonemes
                // and not counted in `unknown_symbols`.
            } else {
                // Unknown-word fallback guarantee: any word containing Latin letters
                // MUST produce a deterministic letter-by-letter pronunciation, never silence.
                // Non-Latin scripts (CJK, Arabic, Cyrillic, etc.) and unhandled symbols
                // are skipped and counted in `unknown_symbols`.
                let has_latin = token.text.chars().any(is_latin_letter);
                if has_latin {
                    let spelled = spell_out_latin(lexicon, accent, token.text);
                    if !spelled.is_empty() {
                        result.push_str(&spelled);
                        words.push(PhonemeWord {
                            phonemes: spelled,
                            span: token.span,
                        });
                    }
                    for c in token.text.chars() {
                        if !is_latin_letter(c)
                            && !is_punctuation(c)
                            && !is_silent_punctuation(c)
                            && !c.is_ascii_digit()
                        {
                            unknown_symbols += 1;
                        }
                    }
                } else {
                    for c in token.text.chars() {
                        if !is_punctuation(c) && !is_silent_punctuation(c) && !c.is_ascii_digit() {
                            unknown_symbols += 1;
                        }
                    }
                }
            }
        }

        if token.whitespace {
            result.push(' ');
        }
    }

    PhonemizedText {
        phonemes: result,
        words,
        unknown_symbols,
    }
}

fn spell_out_latin(lexicon: &Lexicon, accent: EnglishAccent, word: &str) -> String {
    let mut out = String::new();
    for ch in word.chars() {
        if !is_latin_letter(ch) {
            continue;
        }
        let Some(folded) = fold_latin_to_ascii(ch) else {
            out.push('ə');
            continue;
        };
        for base in folded.chars() {
            let upper = base.to_ascii_uppercase();
            let mut upper_buf = [0u8; 4];
            let upper_s = upper.encode_utf8(&mut upper_buf);
            let mut lower_buf = [0u8; 4];
            let lower_s = base.encode_utf8(&mut lower_buf);

            if let Some(p) = lexicon.get(upper_s).or_else(|| lexicon.get(lower_s)) {
                out.push_str(p);
            } else if let Some(p) = builtin_letter_ipa(base, accent) {
                out.push_str(p);
            }
        }
    }

    if !out.is_empty() {
        stress::apply(&mut out, StressLevel::Normal);
        promote_last_secondary(&mut out);
    }
    out
}

fn compute_context(idx: usize, tokens: &[Token<'_>], lexicon: &Lexicon, british: bool) -> Context {
    let mut ctx = Context::default();

    if let Some(next_tok) = tokens.get(idx + 1)
        && !next_tok.text.is_empty()
    {
        ctx.vowel_next = is_vowel_next(lexicon, british, tokens[idx].text, next_tok.text);
    }

    ctx
}

/// Checks whether `next_word` starts with a vowel phoneme using the lexicon,
/// optional G2P model, and first-letter fallback.
pub(crate) fn next_word_starts_with_vowel(
    lexicon: &Lexicon,
    g2p: Option<&ProtophoneModel>,
    british: bool,
    next_word: &str,
) -> Option<bool> {
    let mut ph = lookup_lexicon_and_rules(lexicon, british, next_word, Context::default());
    if ph.is_none()
        && let Some(model) = g2p
    {
        ph = model.phonemize_word(next_word);
    }
    if let Some(p) = ph {
        for c in p.chars() {
            if is_ipa_vowel(c) || c == 'ɐ' {
                return Some(true);
            }
            if is_ipa_consonant(c) {
                return Some(false);
            }
        }
    }

    let first_ch = next_word.chars().next()?;
    let lc = first_ch.to_lowercase().next()?;
    if is_alphabet_vowel(lc) {
        return Some(true);
    }
    if is_alphabet_consonant(lc) {
        return Some(false);
    }
    None
}

fn is_vowel_next(lexicon: &Lexicon, british: bool, word: &str, next_word: &str) -> Option<bool> {
    let lower = to_lower_cow(word);
    if lower.as_ref() == "am"
        && let Some(ph) = lookup_lexicon_and_rules(lexicon, british, next_word, Context::default())
    {
        for c in ph.chars() {
            if is_ipa_vowel(c) {
                return Some(true);
            }
            if is_ipa_consonant(c) {
                return Some(false);
            }
        }
    }

    let first_ch = next_word.chars().next()?;
    let lc = first_ch.to_lowercase().next()?;
    if is_alphabet_vowel(lc) {
        return Some(true);
    }
    if is_alphabet_consonant(lc) {
        return Some(false);
    }
    None
}

fn lookup_lexicon_and_rules(
    lexicon: &Lexicon,
    british: bool,
    word: &str,
    ctx: Context,
) -> Option<String> {
    let stress = if is_all_lower(word) {
        None
    } else {
        Some(StressLevel::Emphasized)
    };

    if let Some(ph) = lookup_special(lexicon, word, stress, ctx) {
        return Some(ph);
    }

    if is_all_upper(word) {
        return lookup_nnp(lexicon, word);
    }

    if is_known(lexicon, word) {
        return lookup_and_restress(lexicon, word, stress);
    }

    if let Some(stem) = word.strip_suffix("s'") {
        let mut alt = String::with_capacity(stem.len() + 2);
        alt.push_str(stem);
        alt.push_str("'s");
        if is_known(lexicon, &alt) {
            return lookup_and_restress(lexicon, &alt, stress);
        }
    }

    if let Some(stem) = word.strip_suffix('\'')
        && is_known(lexicon, stem)
    {
        return lookup_and_restress(lexicon, stem, stress);
    }

    if let Some(ph) = lookup_stem_s(lexicon, british, word, stress) {
        return Some(ph);
    }
    if let Some(ph) = lookup_stem_ed(lexicon, british, word, stress) {
        return Some(ph);
    }
    if let Some(ph) = lookup_stem_ing(lexicon, british, word, Some(StressLevel::Emphasized)) {
        return Some(ph);
    }

    None
}

#[inline]
fn is_known(lexicon: &Lexicon, word: &str) -> bool {
    if lexicon.contains_key(word) {
        return true;
    }
    let lower = to_lower_cow(word);
    if lower.as_ref() == word {
        false
    } else {
        lexicon.contains_key(lower.as_ref())
    }
}

#[inline]
fn lookup_raw<'a>(lexicon: &'a Lexicon, word: &str) -> Option<&'a str> {
    if let Some(v) = lexicon.get(word) {
        return Some(v);
    }
    let lower = to_lower_cow(word);
    if lower.as_ref() == word {
        None
    } else {
        lexicon.get(lower.as_ref())
    }
}

fn lookup_and_restress(
    lexicon: &Lexicon,
    word: &str,
    stress_level: Option<StressLevel>,
) -> Option<String> {
    let raw = lookup_raw(lexicon, word)?;
    if raw.is_empty() {
        return None;
    }
    let mut out = raw.to_owned();
    if let Some(level) = stress_level {
        stress::apply(&mut out, level);
    }
    Some(out)
}

fn lookup_special(
    lexicon: &Lexicon,
    word: &str,
    stress_level: Option<StressLevel>,
    ctx: Context,
) -> Option<String> {
    let mut chars = word.chars();
    let first = chars.next()?;
    let is_single = chars.next().is_none();

    if is_single && let Some(sym_word) = is_symbol_word(first) {
        return lookup_and_restress(lexicon, sym_word, stress_level);
    }

    let stripped = word.trim_matches('.');
    if stripped.contains('.') {
        let mut all_alpha = true;
        let mut max_part_chars = 0usize;
        let mut cur_part_chars = 0usize;
        let mut has_any_char = false;

        for c in word.chars() {
            if c == '.' {
                continue;
            }
            has_any_char = true;
            if !is_alpha(c) {
                all_alpha = false;
                break;
            }
        }

        if all_alpha && has_any_char {
            for c in stripped.chars() {
                if c == '.' {
                    if cur_part_chars > max_part_chars {
                        max_part_chars = cur_part_chars;
                    }
                    cur_part_chars = 0;
                } else {
                    cur_part_chars += 1;
                }
            }
            if cur_part_chars > max_part_chars {
                max_part_chars = cur_part_chars;
            }
            if max_part_chars < 3 {
                return lookup_nnp(lexicon, word);
            }
        }
    }

    if is_single && (first == 'a' || first == 'A') {
        return Some("ˈA".to_owned());
    }

    let lower = to_lower_cow(word);
    match lower.as_ref() {
        "am" => {
            if ctx.vowel_next.is_none()
                || word != "am"
                || stress_level.is_some_and(|s| s >= StressLevel::Normal)
            {
                lookup_and_restress(lexicon, "am", stress_level)
            } else {
                Some("ɐm".to_owned())
            }
        }
        "an" => Some("ɐn".to_owned()),
        "in" => Some("ˈɪn".to_owned()),
        "vs" | "vs." => lookup_and_restress(lexicon, "versus", stress_level),
        "used" => lookup_and_restress(lexicon, "used", stress_level),
        "supposed" => lookup_and_restress(lexicon, "supposed", stress_level),
        "src" => lexicon.get("source").map(str::to_owned),
        _ => None,
    }
}

fn lookup_nnp(lexicon: &Lexicon, word: &str) -> Option<String> {
    let mut phonemes = String::new();
    for c in word.chars() {
        if !is_alpha(c) {
            continue;
        }
        let mut buf = [0u8; 4];
        let s = c.encode_utf8(&mut buf);
        let p = lookup_raw(lexicon, s)?;
        if p.is_empty() {
            return None;
        }
        phonemes.push_str(p);
    }

    if phonemes.is_empty() {
        return None;
    }

    stress::apply(&mut phonemes, StressLevel::Normal);
    promote_last_secondary(&mut phonemes);
    Some(phonemes)
}

fn promote_last_secondary(phonemes: &mut String) {
    if let Some(pos) = phonemes.rfind(SECONDARY_STRESS) {
        let end = pos + SECONDARY_STRESS.len_utf8();
        let mut buf = [0u8; 4];
        let repl = PRIMARY_STRESS.encode_utf8(&mut buf);
        phonemes.replace_range(pos..end, repl);
    }
}

fn strip_last_n_chars(s: &str, n: usize) -> Option<&str> {
    let mut idx = s.len();
    for _ in 0..n {
        let ch = s[..idx].chars().next_back()?;
        idx -= ch.len_utf8();
    }
    Some(&s[..idx])
}

fn lookup_stem_s(
    lexicon: &Lexicon,
    british: bool,
    word: &str,
    stress_level: Option<StressLevel>,
) -> Option<String> {
    let char_count = word.chars().count();
    if char_count < 3 || !word.ends_with('s') {
        return None;
    }

    let mut owned_stem = String::new();
    let stem: &str = if !word.ends_with("ss")
        && let Some(s) = word.strip_suffix('s')
        && is_known(lexicon, s)
    {
        s
    } else if let Some(s) = word.strip_suffix("'s")
        && is_known(lexicon, s)
    {
        s
    } else if char_count > 4
        && word.ends_with("es")
        && !word.ends_with("ies")
        && let Some(s) = word.strip_suffix("es")
        && is_known(lexicon, s)
    {
        s
    } else if char_count > 4 && word.ends_with("ies") {
        let base = word.strip_suffix("ies")?;
        owned_stem.push_str(base);
        owned_stem.push('y');
        if is_known(lexicon, &owned_stem) {
            &owned_stem
        } else {
            return None;
        }
    } else {
        return None;
    };

    let mut phonemes = lookup_and_restress(lexicon, stem, stress_level)?;
    let last = phonemes.chars().next_back()?;
    if matches!(last, 'p' | 't' | 'k' | 'f' | 'θ') {
        phonemes.push('s');
    } else if matches!(last, 's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') {
        phonemes.push(if british { 'ɪ' } else { 'ᵻ' });
        phonemes.push('z');
    } else {
        phonemes.push('z');
    }
    Some(phonemes)
}

fn lookup_stem_ed(
    lexicon: &Lexicon,
    british: bool,
    word: &str,
    stress_level: Option<StressLevel>,
) -> Option<String> {
    if word.chars().count() < 4 || !word.ends_with('d') {
        return None;
    }

    let stem = if !word.ends_with("dd")
        && let Some(s) = word.strip_suffix('d')
        && is_known(lexicon, s)
    {
        s
    } else if word.ends_with("ed")
        && !word.ends_with("eed")
        && let Some(s) = word.strip_suffix("ed")
        && is_known(lexicon, s)
    {
        s
    } else {
        return None;
    };

    let mut phonemes = lookup_and_restress(lexicon, stem, stress_level)?;
    let last = phonemes.chars().next_back()?;
    if matches!(last, 'p' | 'k' | 'f' | 'θ' | 'ʃ' | 's' | 'ʧ') {
        phonemes.push('t');
        return Some(phonemes);
    }
    if last == 'd' {
        phonemes.push(if british { 'ɪ' } else { 'ᵻ' });
        phonemes.push('d');
        return Some(phonemes);
    }
    if last != 't' {
        phonemes.push('d');
        return Some(phonemes);
    }
    if british || phonemes.chars().count() < 2 {
        phonemes.push_str("ɪd");
        return Some(phonemes);
    }
    let mut rev = phonemes.chars().rev();
    let _ = rev.next();
    if let Some(prev) = rev.next()
        && is_us_tau(prev)
        && let Some(prefix) = strip_last_n_chars(&phonemes, 1)
    {
        let mut out = String::with_capacity(prefix.len() + 6);
        out.push_str(prefix);
        out.push_str("ɾᵻd");
        return Some(out);
    }
    phonemes.push_str("ᵻd");
    Some(phonemes)
}

fn lookup_stem_ing(
    lexicon: &Lexicon,
    british: bool,
    word: &str,
    stress_level: Option<StressLevel>,
) -> Option<String> {
    let char_count = word.chars().count();
    if char_count < 5 || !word.ends_with("ing") {
        return None;
    }

    let base3 = word.strip_suffix("ing")?;
    let mut owned_stem = String::new();
    let stem: &str = if is_known(lexicon, base3) {
        base3
    } else {
        owned_stem.push_str(base3);
        owned_stem.push('e');
        if is_known(lexicon, &owned_stem) {
            &owned_stem
        } else {
            let mut rev = word.chars().rev();
            let _ = rev.next(); // g
            let _ = rev.next(); // n
            let _ = rev.next(); // i
            let c1 = rev.next()?;
            let c2 = rev.next()?;
            let is_double = c1 == c2
                && matches!(
                    c1,
                    'b' | 'c'
                        | 'd'
                        | 'g'
                        | 'k'
                        | 'l'
                        | 'm'
                        | 'n'
                        | 'p'
                        | 'r'
                        | 's'
                        | 't'
                        | 'v'
                        | 'x'
                        | 'z'
                );
            let is_cking = char_count >= 7 && word.ends_with("cking");
            if (is_cking || is_double)
                && let Some(s) = strip_last_n_chars(word, 4)
                && is_known(lexicon, s)
            {
                s
            } else {
                return None;
            }
        }
    };

    let mut phonemes = lookup_and_restress(lexicon, stem, stress_level)?;
    let last = phonemes.chars().next_back()?;
    if british && last == 'ə' {
        phonemes.push_str("ɹɪŋ");
        return Some(phonemes);
    }
    if british && last == 'ː' {
        let mut rev = phonemes.chars().rev();
        let _ = rev.next();
        if let Some(vowel) = rev.next()
            && matches!(vowel, 'ɔ' | 'ɑ' | 'ɜ')
        {
            phonemes.push_str("ɹɪŋ");
            return Some(phonemes);
        }
        phonemes.push_str("ɪŋ");
        return Some(phonemes);
    }
    // Intentionally omits `!british` to match Phonemis v0.4.0 reference parity.
    if last == 't' {
        let mut rev = phonemes.chars().rev();
        let _ = rev.next();
        if let Some(prev) = rev.next()
            && is_us_tau(prev)
            && let Some(prefix) = strip_last_n_chars(&phonemes, 1)
        {
            let mut out = String::with_capacity(prefix.len() + 6);
            out.push_str(prefix);
            out.push_str("ɾɪŋ");
            return Some(out);
        }
    }
    phonemes.push_str("ɪŋ");
    Some(phonemes)
}
