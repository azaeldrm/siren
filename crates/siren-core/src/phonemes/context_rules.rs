// SPDX-License-Identifier: MIT

//! Context-sensitive US and UK English pronunciation rules (function words and heteronyms).
//!
//! All rules and word lists are original clean-room Rust derived from standard English
//! grammar and verified against the Apache-2.0 US/UK `lexicon_full.json` entries (zero
//! external corpora or data files). Rules are gated by `context_rules: bool` so
//! disabling them preserves exact Phonemis v0.4.0 parity. When context is ambiguous, rules
//! return `None` to fall back to the lexicon default.

use std::cmp::Ordering;

use crate::phonemes::english::{
    is_punctuation, is_silent_punctuation, next_word_starts_with_vowel,
};
use crate::phonemes::lexicon::Lexicon;
use crate::phonemes::protophone::ProtophoneModel;
use crate::phonemes::tokenizer::{Token, is_all_upper, is_eos_char, to_lower_cow};

/// Applies a context-sensitive pronunciation override for `tokens[idx]`, if one matches.
///
/// Returns `None` when the token should use the standard lexicon/G2P path.
pub(crate) fn apply_rule(
    tokens: &[Token<'_>],
    idx: usize,
    lexicon: &Lexicon,
    g2p: Option<&ProtophoneModel>,
    british: bool,
) -> Option<&'static str> {
    let text = tokens[idx].text;
    if text.is_empty() || (text.len() > 1 && is_all_upper(text)) {
        return None;
    }
    if text == "a" || text == "A" {
        return rule_article_a(tokens, idx);
    }
    if !text.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }

    let lower = to_lower_cow(text);
    let w = lower.as_ref();
    match w {
        "the" => rule_the(tokens, idx, lexicon, g2p, british),
        "to" => rule_to(tokens, idx, lexicon, g2p, british),
        "in" => rule_in(tokens, idx),
        "used" => rule_used(tokens, idx, british),
        "supposed" => rule_supposed(tokens, idx, british),
        "read" => rule_read(tokens, idx),
        "lead" => rule_lead(tokens, idx),
        "live" => rule_live(tokens, idx),
        "use" => rule_use(tokens, idx, british),
        "close" => rule_close(tokens, idx, british),
        "wind" => rule_wind(tokens, idx),
        "tear" => rule_tear(tokens, idx, british),
        "bow" => rule_bow(tokens, idx),
        "wound" => rule_wound(tokens, idx),
        "minute" => rule_minute(tokens, idx, british),
        "separate" => rule_separate(tokens, idx, british),
        _ => rule_table_heteronym(w, tokens, idx, british),
    }
}

// ---------------------------------------------------------------------------
// Token navigation & compact sorted-list binary search
// ---------------------------------------------------------------------------

#[inline]
fn is_single_char(s: &str) -> Option<char> {
    let mut chars = s.chars();
    let ch = chars.next()?;
    chars.next().is_none().then_some(ch)
}

#[inline]
fn is_clause_punct_token(s: &str) -> bool {
    is_single_char(s).is_some_and(|ch| is_punctuation(ch) && ch != '\'')
}

#[inline]
fn is_silent_punct_token(s: &str) -> bool {
    is_single_char(s).is_some_and(is_silent_punctuation)
}

#[inline]
fn is_word_token(s: &str) -> bool {
    s.chars().any(char::is_alphabetic)
}

#[inline]
fn is_clause_break_for_function_word(s: &str) -> bool {
    is_single_char(s).is_some_and(|ch| {
        is_eos_char(ch) || matches!(ch, ',' | ':' | '—' | '-' | ')' | ']' | '}' | '»')
    })
}

fn prev_word<'a>(tokens: &'a [Token<'a>], idx: usize) -> Option<(usize, &'a Token<'a>)> {
    let mut i = idx;
    while i > 0 {
        i -= 1;
        let t = &tokens[i];
        if is_silent_punct_token(t.text) {
            continue;
        }
        return (!is_clause_punct_token(t.text) && is_word_token(t.text)).then_some((i, t));
    }
    None
}

fn next_word<'a>(tokens: &'a [Token<'a>], idx: usize) -> Option<(usize, &'a Token<'a>)> {
    let mut i = idx + 1;
    while i < tokens.len() {
        let t = &tokens[i];
        if is_silent_punct_token(t.text) {
            i += 1;
            continue;
        }
        return (!is_clause_punct_token(t.text) && is_word_token(t.text)).then_some((i, t));
    }
    None
}

fn next_spoken_word<'a>(tokens: &'a [Token<'a>], idx: usize) -> Option<&'a Token<'a>> {
    let mut i = idx + 1;
    while i < tokens.len() {
        let t = &tokens[i];
        if is_silent_punct_token(t.text) || matches!(t.text, "\"" | "“" | "”" | "'") {
            i += 1;
            continue;
        }
        if is_clause_break_for_function_word(t.text) {
            return None;
        }
        return is_word_token(t.text).then_some(t);
    }
    None
}

fn next_non_silent_with_idx<'a>(
    tokens: &'a [Token<'a>],
    idx: usize,
) -> Option<(usize, &'a Token<'a>)> {
    let mut i = idx + 1;
    while i < tokens.len() {
        if !is_silent_punct_token(tokens[i].text) {
            return Some((i, &tokens[i]));
        }
        i += 1;
    }
    None
}

fn is_sentence_initial(tokens: &[Token<'_>], idx: usize) -> bool {
    if tokens[idx].first {
        return true;
    }
    let mut i = idx;
    while i > 0 {
        i -= 1;
        let t = &tokens[i];
        if matches!(t.text, "(" | "[" | "{" | "\"" | "“" | "'" | "«" | "¿" | "¡") {
            if t.first {
                return true;
            }
            continue;
        }
        return false;
    }
    true
}

#[inline]
fn lower_is(tok: &Token<'_>, target: &str) -> bool {
    tok.text.eq_ignore_ascii_case(target)
}

#[inline]
fn is_title_case_ascii(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 2 && b[0].is_ascii_uppercase() && b[1..].iter().all(u8::is_ascii_lowercase)
}

/// Binary-searches a strictly ascending, single-space-delimited ASCII word list without allocation.
fn in_word_list(table: &str, word: &str) -> bool {
    let w = word.as_bytes();
    if w.is_empty() || w.contains(&b' ') {
        return false;
    }
    let b = table.as_bytes();
    let (mut lo, mut hi) = (0usize, b.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut start = mid;
        while start > 0 && b[start - 1] != b' ' {
            start -= 1;
        }
        let mut end = mid;
        while end < b.len() && b[end] != b' ' {
            end += 1;
        }
        match w.cmp(&b[start..end]) {
            Ordering::Equal => return true,
            Ordering::Less => {
                if start == 0 {
                    return false;
                }
                hi = start - 1;
            }
            Ordering::Greater => {
                if end >= b.len() {
                    return false;
                }
                lo = end + 1;
            }
        }
    }
    false
}

#[inline]
fn tok_in(tok: &Token<'_>, table: &str) -> bool {
    in_word_list(table, to_lower_cow(tok.text).as_ref())
}

fn has_prep_object_within(
    tokens: &[Token<'_>],
    idx: usize,
    prep: &str,
    table: &str,
    max_hops: usize,
) -> bool {
    let Some((mut cur, next)) = next_word(tokens, idx) else {
        return false;
    };
    if !lower_is(next, prep) {
        return false;
    }
    for _ in 0..max_hops {
        let Some((ai, at)) = next_word(tokens, cur) else {
            break;
        };
        if tok_in(at, table) {
            return true;
        }
        cur = ai;
    }
    false
}

// ---------------------------------------------------------------------------
// Section A: Function words (`a`, `the`, `to`, `in`, `used to`, `supposed to`)
// ---------------------------------------------------------------------------

const LETTER_LABEL_CUES: &str = concat!(
    "annex appendix block blood class column exhibit figure flat form gate grade group",
    " key letter level major minor model note option part plan rated room route schedule",
    " section series sharp table terminal tier type version vitamin",
);
const UPPER_A_KEEP_NEXT: &str = "and equals is means or stands through to was";
const ACCUSTOMED_VERBS: &str =
    "became become becomes becoming get gets getting got gotten grew grow grown grows";
const BE_VERBS: &str = concat!(
    "'m 're 's am are aren't be been being he's i'm is isn't it's she's that's there's",
    " they're was wasn't we're were weren't who's you're",
);
const USED_ADVERBS: &str = concat!(
    "almost already also always barely even getting hardly just nearly never not now",
    " often pretty quite really so still too very",
);
const USED_HABITUAL_SUBJECTS: &str = concat!(
    "also always anybody anyone children even everybody everyone folks friends he i it",
    " just kids neighbors neighbours never no nobody often once parents people really she",
    " somebody someone students that there they we who you",
);
const USED_CAPITALIZED_NON_NAMES: &str = concat!(
    "a all although an and any are as at be because been before being both but by data",
    " each either every few for from hardware here if in is many most neither now of on",
    " only or since so software some steel the then these this those though tools until",
    " was water were what when where which while with wood",
);
const USED_NON_VERB_AFTER_TO: &str = concat!(
    "a all an any anyone anything both each either every everyone everything few her him",
    " his it its less many me more most much my neither no nothing one our several some",
    " someone something such that the their them these this those three two us you your",
);
const USED_UNCOUNTABLE_NOUN_ADJS: &str = concat!(
    "cold crowds dark heat hours noise pace pain pressure rain silence snow speed stress",
    " traffic weather work",
);

fn rule_article_a(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    let (raw_next_idx, raw_next) = next_non_silent_with_idx(tokens, idx)?;
    if !is_word_token(raw_next.text) {
        return None;
    }
    if prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, LETTER_LABEL_CUES)) {
        return None;
    }
    if tokens[idx].text == "a" {
        let nl = to_lower_cow(raw_next.text);
        if matches!(nl.as_ref(), "to" | "through" | "and" | "or")
            && next_word(tokens, raw_next_idx).is_some_and(|(_, a)| {
                a.text.len() == 1 && a.text.as_bytes()[0].is_ascii_alphabetic()
            })
        {
            return None;
        }
        return Some("ɐ");
    }
    if is_sentence_initial(tokens, idx)
        && !(raw_next.text.len() == 1 && raw_next.text.as_bytes()[0].is_ascii_alphabetic())
        && !tok_in(raw_next, UPPER_A_KEEP_NEXT)
    {
        return Some("ɐ");
    }
    None
}

fn rule_the(
    tokens: &[Token<'_>],
    idx: usize,
    lexicon: &Lexicon,
    g2p: Option<&ProtophoneModel>,
    british: bool,
) -> Option<&'static str> {
    if !matches!(tokens[idx].text, "the" | "The") {
        return None;
    }
    let next = next_spoken_word(tokens, idx)?;
    match next_word_starts_with_vowel(lexicon, g2p, british, next.text) {
        Some(true) => Some("ði"),
        Some(false) => Some("ðə"),
        None => None,
    }
}

fn rule_to(
    tokens: &[Token<'_>],
    idx: usize,
    lexicon: &Lexicon,
    g2p: Option<&ProtophoneModel>,
    british: bool,
) -> Option<&'static str> {
    if !matches!(tokens[idx].text, "to" | "To") {
        return None;
    }
    let (_, raw_next) = next_non_silent_with_idx(tokens, idx)?;
    if is_clause_break_for_function_word(raw_next.text) {
        return None;
    }
    let next = next_spoken_word(tokens, idx)?;
    match next_word_starts_with_vowel(lexicon, g2p, british, next.text) {
        Some(true) => Some("tʊ"),
        Some(false) => Some("tə"),
        None => None,
    }
}

fn rule_in(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    if !matches!(tokens[idx].text, "in" | "In") {
        return None;
    }
    let Some((_, raw_next)) = next_non_silent_with_idx(tokens, idx) else {
        return Some("ˈɪn");
    };
    if is_clause_break_for_function_word(raw_next.text) || next_spoken_word(tokens, idx).is_none() {
        return Some("ˈɪn");
    }
    Some("ɪn")
}

fn is_capitalized_name(tok: &Token<'_>) -> bool {
    is_title_case_ascii(tok.text) && !tok_in(tok, USED_CAPITALIZED_NON_NAMES)
}

fn rule_used(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    if !matches!(tokens[idx].text, "used" | "Used") {
        return None;
    }
    let (to_idx, to_tok) = next_word(tokens, idx)?;
    if !lower_is(to_tok, "to") {
        return None;
    }
    let ust = if british { "jˈuːst" } else { "jˈust" };

    // Walk back past up to 2 intervening adverbs (e.g. "is not still used to").
    let mut back = prev_word(tokens, idx);
    let mut steps = 0;
    while let Some((pi, pt)) = back {
        if steps < 2 && tok_in(pt, USED_ADVERBS) {
            steps += 1;
            back = prev_word(tokens, pi);
            continue;
        }
        break;
    }

    if let Some((_, pt)) = back {
        if tok_in(pt, ACCUSTOMED_VERBS) {
            return Some(ust);
        }
        if tok_in(pt, BE_VERBS) {
            return match next_word(tokens, to_idx) {
                Some((_, after)) => {
                    let al = to_lower_cow(after.text);
                    let a = al.as_ref();
                    (in_word_list(USED_NON_VERB_AFTER_TO, a)
                        || in_word_list(USED_UNCOUNTABLE_NOUN_ADJS, a)
                        || (a.len() >= 5 && a.ends_with("ing")))
                    .then_some(ust)
                }
                None => Some(ust),
            };
        }
    }

    // Habitual subject pronoun, intervening "still", or capitalized personal name.
    if let Some((pi, pt)) = prev_word(tokens, idx) {
        if tok_in(pt, USED_HABITUAL_SUBJECTS) || is_capitalized_name(pt) {
            return Some(ust);
        }
        if lower_is(pt, "still")
            && let Some((_, pp)) = prev_word(tokens, pi)
            && !tok_in(pp, BE_VERBS)
            && (tok_in(pp, USED_HABITUAL_SUBJECTS) || is_capitalized_name(pp))
        {
            return Some(ust);
        }
    }
    None
}

fn rule_supposed(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    if !matches!(tokens[idx].text, "supposed" | "Supposed") {
        return None;
    }
    let (_, next) = next_word(tokens, idx)?;
    lower_is(next, "to").then_some(if british { "səpˈQst" } else { "səpˈOst" })
}

// ---------------------------------------------------------------------------
// Section B: Shared syntactic cue classifiers
// ---------------------------------------------------------------------------

const PREPOSITIONAL_TO_CUES: &str = concat!(
    "access according accustomed allergic answer attached belong close committed compared",
    " connected contrary damage dedicated devoted due equal exposed guide immune key",
    " linked listen married near next object opposite prior prone react refer related",
    " reply respond sensitive similar subject thank thanks threat welcome",
);
const STRONG_VERB_PREV: &str = concat!(
    "can can't cannot could couldn't did didn't do does doesn't don't he'd he'll help",
    " helped helping helps i'd i'll it'll let let's may might must mustn't please shall",
    " shan't she'd she'll should shouldn't that'll there'll they'd they'll we'd we'll",
    " who'll will won't would wouldn't you'd you'll",
);
const VERB_MANNER_ADVERBS: &str = concat!(
    "briefly carefully directly easily firmly formally frequently gently loudly",
    " officially publicly quickly quietly regularly slowly strongly tightly",
);
const VERB_MID_ADVERBS: &str = concat!(
    "actually already also always barely eventually finally hardly immediately just never",
    " not now often rarely really seldom soon still then usually",
);
const SUBJECT_PRONOUNS_PLURAL: &str = "i they we who you";
const DETERMINERS_AND_QUANTIFIERS: &str = concat!(
    "a all an another any both each either every few five four her his its least less",
    " little many more most much my neither nine no one our seven several six some such",
    " ten that the their these this those three two various what which whose your",
);
const COMMON_NOUN_ADJECTIVES: &str = concat!(
    "additional ancient annual bad big brief broken clear closed cold common complete",
    " complex conservative cool current daily dark deep direct double dramatic dry early",
    " empty entire exact extra false final first formal free fresh full general good",
    " gradual great gross heavy high hot huge indirect informal initial large last late",
    " latest light local long loud low main major massive mild minor modern modest",
    " monthly net new next notable official old open overall personal poor positive",
    " private proper public quick quiet rapid rare real recent rough safe same second",
    " severe sharp short signed simple single slight slow small spare special steady",
    " steep strong substantial sudden third tiny total true updated valid warm weak",
    " weekly wet whole written yearly",
);
const NOUN_PREPOSITIONS: &str = concat!(
    "about against among at between by during for from in into of on over through under",
    " upon with within without",
);
const ADJ_INTENSIFIERS: &str = concat!(
    "extremely fairly highly incredibly less more most pretty quite rather remarkably so",
    " too very",
);

fn is_infinitive_to(tokens: &[Token<'_>], idx: usize) -> bool {
    let Some((to_idx, prev)) = prev_word(tokens, idx) else {
        return false;
    };
    lower_is(prev, "to")
        && !prev_word(tokens, to_idx).is_some_and(|(_, b)| tok_in(b, PREPOSITIONAL_TO_CUES))
}

fn is_strong_verb_cue(tokens: &[Token<'_>], idx: usize, allow_subject_pronoun: bool) -> bool {
    if is_infinitive_to(tokens, idx) {
        return true;
    }
    let Some((pi, prev)) = prev_word(tokens, idx) else {
        return false;
    };
    if tok_in(prev, STRONG_VERB_PREV)
        || tok_in(prev, VERB_MANNER_ADVERBS)
        || (allow_subject_pronoun && tok_in(prev, SUBJECT_PRONOUNS_PLURAL))
    {
        return true;
    }
    tok_in(prev, VERB_MID_ADVERBS)
        && prev_word(tokens, pi).is_some_and(|(_, pp)| {
            tok_in(pp, STRONG_VERB_PREV)
                || (allow_subject_pronoun && tok_in(pp, SUBJECT_PRONOUNS_PLURAL))
        })
}

fn is_strong_noun_cue(tokens: &[Token<'_>], idx: usize) -> bool {
    let Some((pi, prev)) = prev_word(tokens, idx) else {
        return false;
    };
    if tok_in(prev, DETERMINERS_AND_QUANTIFIERS) {
        return true;
    }
    tok_in(prev, COMMON_NOUN_ADJECTIVES)
        && !prev_word(tokens, pi).is_some_and(|(_, pp)| tok_in(pp, STRONG_VERB_PREV))
}

fn is_strong_adj_cue(tokens: &[Token<'_>], idx: usize) -> bool {
    let Some((pi, prev)) = prev_word(tokens, idx) else {
        return false;
    };
    tok_in(prev, DETERMINERS_AND_QUANTIFIERS)
        || tok_in(prev, ADJ_INTENSIFIERS)
        || tok_in(prev, BE_VERBS)
        || (tok_in(prev, VERB_MID_ADVERBS)
            && prev_word(tokens, pi).is_some_and(|(_, pp)| tok_in(pp, BE_VERBS)))
}

// ---------------------------------------------------------------------------
// Section C: Core heteronyms (bespoke disambiguation)
// ---------------------------------------------------------------------------

const READ_AUX_PAST: &str = concat!(
    "'ve are be been being get gets getting got gotten had has have having he's i've is",
    " it's she's they've was we've were you've",
);
const READ_PAST_ADVERBS: &str = "already just previously recently";
const READ_CAPITALIZED_NON_PAST: &str = concat!(
    "all also always and barely both but can children data did do does each even every",
    " few first folk folks good great had hardly has have help here if just last let make",
    " many media men most must never new next no now often old only or people please",
    " police rarely read really seldom so some staff still that then there they to too",
    " usually very was we well were what when which while who will women you",
);
const SINGULAR_S_NAMES: &str = concat!(
    "agnes alexis carlos charles chris curtis dennis doris douglas elias frances francis",
    " giles gladys iris james jess jonas lewis lois louis lucas marcus matthias mavis",
    " miles nicholas phyllis ross silas tess thomas tobias travis",
);
const READ_LAST_UNITS: &str = concat!(
    "autumn fall friday monday month night saturday spring summer sunday thursday tuesday",
    " wednesday week weekend winter year",
);

fn is_read_past_proper_name(tok: &Token<'_>) -> bool {
    if !is_title_case_ascii(tok.text) {
        return false;
    }
    let lower = to_lower_cow(tok.text);
    let w = lower.as_ref();
    !in_word_list(READ_CAPITALIZED_NON_PAST, w)
        && (!w.ends_with('s') || in_word_list(SINGULAR_S_NAMES, w))
}

fn rule_read(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    if is_infinitive_to(tokens, idx) {
        return None;
    }
    if let Some((pi, prev)) = prev_word(tokens, idx) {
        let pl = to_lower_cow(prev.text);
        let p = pl.as_ref();
        if in_word_list(STRONG_VERB_PREV, p) {
            return None;
        }
        if in_word_list(READ_AUX_PAST, p) {
            return Some("ɹˈɛd");
        }
        if in_word_list(READ_PAST_ADVERBS, p) || matches!(p, "he" | "she" | "it") {
            return (!prev_word(tokens, pi).is_some_and(|(_, pp)| tok_in(pp, STRONG_VERB_PREV)))
                .then_some("ɹˈɛd");
        }
        if in_word_list(VERB_MID_ADVERBS, p)
            && prev_word(tokens, pi).is_some_and(|(_, pp)| {
                tok_in(pp, READ_AUX_PAST)
                    || matches!(to_lower_cow(pp.text).as_ref(), "he" | "she" | "it")
            })
        {
            return Some("ɹˈɛd");
        }
        if is_read_past_proper_name(prev) {
            return (!prev_word(tokens, pi).is_some_and(|(_, pp)| {
                tok_in(pp, STRONG_VERB_PREV) || tok_in(pp, DETERMINERS_AND_QUANTIFIERS)
            }))
            .then_some("ɹˈɛd");
        }
    }

    let mut cur = idx;
    for _ in 0..4 {
        let Some((ni, nt)) = next_word(tokens, cur) else {
            break;
        };
        let nl = to_lower_cow(nt.text);
        let n = nl.as_ref();
        if matches!(n, "yesterday" | "ago")
            || (n == "last"
                && next_word(tokens, ni).is_some_and(|(_, a)| tok_in(a, READ_LAST_UNITS)))
        {
            return Some("ɹˈɛd");
        }
        cur = ni;
    }
    None
}

const LEAD_METAL_NEXT: &str = concat!(
    "acetate acid alloy alloys apron aprons ball balls bar bars based batteries battery",
    " block blocks box brick bricks bullet bullets casing chloride contamination content",
    " crystal door doors dust exposure foil free fumes glass glaze glazes ingot ingots",
    " jacket level levels lined lining mine mines mining nitrate ore oxide paint paints",
    " pellet pellets pencil pencils pipe pipes plate plates plumbing poisoning roof",
    " roofing seal seals sheath sheet sheets shielding shot sinker sinkers slug slugs",
    " smelter smelting solder soldered sulfate sulphate type wall walls water weight",
    " weights wire",
);
const LEAD_METAL_PREV: &str = concat!(
    "as black cast contained containing contains dense elemental gray grey heavy like",
    " liquid metallic molten of pencil pure raw red refined scrap solid toxic white",
);
const LEAD_HYPHEN_COMPOUNDS: &str = concat!(
    "acid based coated contaminated covered filled free lined paint pipe pipes poisoning",
    " weighted",
);

fn rule_lead(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    let is_metal = next_non_silent_with_idx(tokens, idx).is_some_and(|(ri, rt)| {
        rt.text == "-"
            && next_word(tokens, ri).is_some_and(|(_, a)| tok_in(a, LEAD_HYPHEN_COMPOUNDS))
    }) || next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, LEAD_METAL_NEXT))
        || prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, LEAD_METAL_PREV));
    is_metal.then_some("lˈɛd")
}

const LIVE_ADJ_NOUNS: &str = concat!(
    "act action acts agent agents album albums ammo ammunition animal animals app auction",
    " audience audio bait band bidding bird birds birth births blog blogging bomb",
    " broadcast broadcasting broadcasts bug bugs cable call calls cam camera cell cells",
    " chat circuit class classes coal coals coding comedy concert concerts course courses",
    " coverage crab crabs crowd current data debate debates demo demos drama ember embers",
    " entertainment environment event events experience feed feeds fish form forms game",
    " games gig gigs grenade help human insect insects interview interviews issue issues",
    " link links load loads lobster lobsters map market match matches mic microphone mode",
    " music news oak odds operator page pages panel performance performances plant plants",
    " pricing production radio rates recording recordings report reports results round",
    " rounds sale sales score scores server service session sessions set sets shell",
    " shells show shows singing site sound specimen specimens sports stage stock stream",
    " streaming streams support system telecast television test tests theater theatre",
    " tour tracking trading traffic training tree trees tv update updates url vaccine",
    " version video view virus voltage weather webinar webinars weight wire wires",
    " workshop workshops",
);
const LIVE_ADJ_PREV: &str = concat!(
    "a air aired airing almost an any are be been being broadcast broadcasting completely",
    " entirely filmed first free full global go goes going gone great hear heard her his",
    " is its last local my national nearly new next only our perform performed performing",
    " play played playing rare real record recorded recording saw see seen shot so some",
    " special stream streamed streaming that the their these this those too totally",
    " turned very was watch watched watching went were your",
);
const LIVE_VERB_PREV: &str = concat!(
    "abroad alone animals birds children comfortably creatures families fish folks",
    " happily here humans i kids locally nearby neighbors neighbours now organisms",
    " parents people plants residents she species still there they together we who you",
);
const LIVE_VERB_NEXT: &str = concat!(
    "above abroad across alone along among around away behind below beside between beyond",
    " by close comfortably down downtown far for freely fully happily here in",
    " independently indoors inside locally longer near nearby next off offshore on out",
    " outdoors outside over overseas past peacefully quietly safely simply there through",
    " together under underground underwater up well with within without",
);
const LIVE_ON_MEDIA: &str = "air radio screen stage tape television tv twitch video youtube zoom";

fn rule_live(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    if is_infinitive_to(tokens, idx) {
        return Some("lˈɪv");
    }
    if let Some((ni, next)) = next_word(tokens, idx) {
        let nl = to_lower_cow(next.text);
        let n = nl.as_ref();
        if in_word_list(LIVE_ADJ_NOUNS, n)
            || n == "from"
            || (matches!(n, "on" | "at")
                && prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, LIVE_ADJ_PREV)))
            || (n == "on" && next_word(tokens, ni).is_some_and(|(_, a)| tok_in(a, LIVE_ON_MEDIA)))
        {
            return None;
        }
    }
    if is_strong_verb_cue(tokens, idx, true) {
        return Some("lˈɪv");
    }
    if let Some((_, prev)) = prev_word(tokens, idx) {
        if tok_in(prev, LIVE_ADJ_PREV) {
            return None;
        }
        if tok_in(prev, LIVE_VERB_PREV) {
            return Some("lˈɪv");
        }
    }
    next_word(tokens, idx)
        .is_some_and(|(_, n)| tok_in(n, LIVE_VERB_NEXT))
        .then_some("lˈɪv")
}

const USE_NOUN_PREV: &str = concat!(
    "a an another any best better broad commercial common continued daily direct domestic",
    " effective efficient excessive exclusive extended for full general good heavy her",
    " his in indirect industrial intended its light little local made main make makes",
    " making medical military much my no of only our personal poor practical primary",
    " private proper public put puts putting regular repeated safe single sole some that",
    " the their this wide your",
);
const USE_DIRECT_OBJECT_NEXT: &str = concat!(
    "a an any her him his it its less me more my our some that the their them these this",
    " those us your",
);
const USE_ADJ_PREFIX: &str = "a an for in made make makes making of put puts putting the";

fn rule_use(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    let noun = if british { "jˈuːs" } else { "jˈus" };
    if let Some((pi, prev)) = prev_word(tokens, idx)
        && lower_is(prev, "to")
        && prev_word(tokens, pi).is_some_and(|(_, pp)| {
            matches!(to_lower_cow(pp.text).as_ref(), "put" | "puts" | "putting")
        })
    {
        return Some(noun);
    }
    if is_strong_verb_cue(tokens, idx, true) {
        return None;
    }
    if let Some((pi, prev)) = prev_word(tokens, idx) {
        let pl = to_lower_cow(prev.text);
        let p = pl.as_ref();
        if in_word_list(USE_NOUN_PREV, p) {
            if matches!(
                p,
                "only" | "just" | "still" | "also" | "always" | "often" | "never"
            ) && prev_word(tokens, pi).is_some_and(|(_, pp)| tok_in(pp, SUBJECT_PRONOUNS_PLURAL))
            {
                return None;
            }
            if !matches!(p, "a" | "an" | "the" | "no" | "in" | "of" | "for")
                && next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, USE_DIRECT_OBJECT_NEXT))
            {
                return None;
            }
            return Some(noun);
        }
        if in_word_list(COMMON_NOUN_ADJECTIVES, p)
            && prev_word(tokens, pi).is_some_and(|(_, pp)| tok_in(pp, USE_ADJ_PREFIX))
        {
            return Some(noun);
        }
    }
    None
}

const CLOSE_ADJ_NEXT: &str = concat!(
    "alignment allies ally analysis approximation associate associates association",
    " attention behind bond bonds by call calls check collaboration colleague colleagues",
    " combat companion companions connection connections contact contest cooperation",
    " coordination copy correlation correspondence cousin crop cut distance election",
    " encounter encounters enough equivalent examination eye eyes family finish fit",
    " fourth friend friends game inspection knit link links look margin match matches",
    " monitoring neighbor neighbour observation one ones parallel partnership proximity",
    " quarter quarters race races range reading relationship relationships relative",
    " relatives resemblance review score scrutiny second shave similarity study",
    " substitute supervision support tab tabs thing third tie ties to together",
    " translation vote watch",
);
const CLOSE_ADJ_PREV: &str = concat!(
    "a almost am any are as awfully be been being came come coming dangerously drew",
    " extremely fairly feel felt get getting got grew grow grown held her his hold",
    " holding how is its keep keeping kept least less live lived living look looked",
    " mighty more most move moved my nearly no our painfully pretty pull pulled quite",
    " rather real really reasonably relatively remain remained remarkably sat seem seemed",
    " sit sitting so stand standing stay stayed staying stood such super surprisingly",
    " that the their this too uncomfortably very was way were your",
);
const CLOSE_OBJECT_NEXT: &str = concat!(
    "a all an both down each every her him his in it its my off our out that the their",
    " them these this those up your",
);

fn rule_close(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    let verb = if british { "klˈQz" } else { "klˈOz" };
    if next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, CLOSE_ADJ_NEXT)) {
        return None;
    }
    if is_strong_verb_cue(tokens, idx, false)
        || (is_sentence_initial(tokens, idx)
            && next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, CLOSE_OBJECT_NEXT)))
    {
        return Some(verb);
    }
    if let Some((_, prev)) = prev_word(tokens, idx) {
        if tok_in(prev, CLOSE_ADJ_PREV) {
            return None;
        }
        if tok_in(prev, SUBJECT_PRONOUNS_PLURAL)
            && next_word(tokens, idx)
                .is_some_and(|(_, n)| tok_in(n, CLOSE_OBJECT_NEXT) || lower_is(n, "at"))
        {
            return Some(verb);
        }
    }
    None
}

const WIND_AIR_PREV: &str = concat!(
    "a an any autumn biting bitter blowing blustery bracing brisk by changing chill",
    " chilly cold cool cross damp dead desert dry east evening fair falling favorable",
    " favourable fierce fresh from gentle gusty harsh head heavy high hot howling icy in",
    " its light little low mild morning much my night no noisy north ocean of our",
    " prevailing raw rising roaring rushing sea sharp shifting soft solar some south",
    " spring steady stiff strong sudden summer tail the their trade warm west wet",
    " whistling winter with your",
);
const WIND_PARTICLE_NEXT: &str =
    "along around back down her him it round that them this through tight tightly up";
const WINDABLE_NOUNS: &str = concat!(
    "band bandage bobbin box cable chain clock cloth cord crank film handle hose key line",
    " music reel ribbon rope scarf spool spring string tape thread towel toy watch wire",
    " yarn",
);

fn rule_wind(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    if is_strong_verb_cue(tokens, idx, false) {
        return Some("wˈInd");
    }
    if prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, WIND_AIR_PREV)) {
        return None;
    }
    let (ni, next) = next_word(tokens, idx)?;
    (tok_in(next, WIND_PARTICLE_NEXT)
        || (tok_in(next, DETERMINERS_AND_QUANTIFIERS)
            && next_word(tokens, ni).is_some_and(|(_, a)| tok_in(a, WINDABLE_NOUNS))))
    .then_some("wˈInd")
}

const TEAR_CRY_PREV: &str = concat!(
    "a another big bitter cold drop drops dry each every first for from happy her his hot",
    " its large last lone lonely my no of one our sad salt salty shed shedding sheds",
    " silent single small stray the their tiny warm wet wipe wiped wipes wiping with",
    " without your",
);
const TEAR_VERB_NEXT: &str = concat!(
    "a an apart away down free her him his into it its loose my off open our out that the",
    " their them this through up your",
);
const TEAR_RIP_IN_NOUNS: &str = concat!(
    "bag banner blanket boot box canvas carpet cloth coat cover curtain dress envelope",
    " fabric fence film flag foil glove jacket jean jeans leather ligament lining map mat",
    " material meniscus muscle net page pages pants paper plastic pocket poster roof rug",
    " sail screen seam seat sheet sheets shirt shoe skin sleeve sock tendon tent tissue",
    " towel trousers wall wire wrapper",
);

fn rule_tear(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    let rip = if british { "tˈɛə" } else { "tˈɛɹ" };
    if has_prep_object_within(tokens, idx, "in", TEAR_RIP_IN_NOUNS, 3)
        || is_strong_verb_cue(tokens, idx, true)
    {
        return Some(rip);
    }
    if prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, TEAR_CRY_PREV)) {
        return None;
    }
    next_word(tokens, idx)
        .is_some_and(|(_, n)| tok_in(n, TEAR_VERB_NEXT))
        .then_some(rip)
}

const BOW_RIBBON_PREV: &str = concat!(
    "a big black blue compound gold hair her his hunting its little long my our pink",
    " pretty recurve red ribbon satin short silk silver small the their tiny violin white",
    " wood wooden your",
);
const BOW_VERB_NEXT: &str = concat!(
    "back before deep deeply down forward gracefully humbly in low off out politely",
    " respectfully to toward towards",
);
const BOW_NOUN_ADJS: &str = concat!(
    "brief ceremonial courtly curtain deep final formal graceful humble low polite quick",
    " respectful slight solemn theatrical",
);
const BOW_SHIP_NOUNS: &str = concat!(
    "ark barge boat boats canoe carrier catamaran craft cruiser destroyer dinghy ferry",
    " freighter frigate galley hull kayak liner prow raft rowboat sailboat schooner ship",
    " ships skiff steamer steamship submarine tanker trawler tug tugboat vessel vessels",
    " warship yacht",
);

fn rule_bow(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    if is_strong_verb_cue(tokens, idx, true)
        || has_prep_object_within(tokens, idx, "of", BOW_SHIP_NOUNS, 3)
    {
        return Some("bˈW");
    }
    if let Some((pi, prev)) = prev_word(tokens, idx) {
        if tok_in(prev, BOW_NOUN_ADJS) {
            return Some("bˈW");
        }
        let mut back = Some((pi, prev));
        for _ in 0..2 {
            let Some((bi, bt)) = back else { break };
            if matches!(
                to_lower_cow(bt.text).as_ref(),
                "take" | "takes" | "taking" | "took" | "taken"
            ) {
                return Some("bˈW");
            }
            back = prev_word(tokens, bi);
        }
        if tok_in(prev, BOW_RIBBON_PREV) {
            return None;
        }
    }
    next_word(tokens, idx)
        .is_some_and(|(_, n)| tok_in(n, BOW_VERB_NEXT))
        .then_some("bˈW")
}

const WOUND_PAST_PREV: &str = concat!(
    "actually already also be been being carefully eventually finally firmly gently get",
    " gets got gotten gradually had has have he i it just loosely neatly never often",
    " quickly she slowly snugly still then they tightly was we were who you",
);
const WOUND_PARTICLE_NEXT: &str = concat!(
    "across along among around back between down into it loosely off onto out over past",
    " round them through tight tightly together under up",
);
const WOUND_PATH_AND_OBJECT_NOUNS: &str = concat!(
    "alley arm arms bandage bobbin body brook cable chain channel clock cloth coast coil",
    " coils cord corridor course crank creek film finger fingers hair hall hallway handle",
    " head highway hills hose ivy key lane leg legs line mechanism mountains music neck",
    " path reel ribbon river road root roots rope route scarf shaft shore snake spool",
    " spring staircase stairs stream street string tape thread towel toy trail tunnel",
    " valley vine vines waist watch way wheel wire wrist yarn",
);

fn rule_wound(tokens: &[Token<'_>], idx: usize) -> Option<&'static str> {
    let (_, prev) = prev_word(tokens, idx)?;
    let (ni, next) = next_word(tokens, idx)?;
    let is_past = (tok_in(prev, WOUND_PAST_PREV)
        && (tok_in(next, WOUND_PARTICLE_NEXT)
            || (tok_in(next, DETERMINERS_AND_QUANTIFIERS)
                && next_word(tokens, ni)
                    .is_some_and(|(_, a)| tok_in(a, WOUND_PATH_AND_OBJECT_NOUNS)))))
        || (tok_in(prev, WOUND_PATH_AND_OBJECT_NOUNS)
            && (tok_in(next, WOUND_PARTICLE_NEXT) || lower_is(next, "its")));
    is_past.then_some("wˈWnd")
}

const MINUTE_ADJ_PREV: &str = concat!(
    "almost extremely fairly in incredibly infinitesimally microscopically most nearly",
    " quite rather remarkably so too vanishingly very with",
);
const MINUTE_ADJ_NEXT: &str = concat!(
    "accuracy adjustment adjustments amount amounts analysis attention bit bits bubble",
    " bubbles care cell cells chance change changes concentration concentrations control",
    " controls cost costs crack cracks creature creatures crystal crystals decrease",
    " decreases degree degrees delay delays detail details difference differences dose",
    " doses dot dots drop drops dust effect effects error errors examination feature",
    " features fiber fibers fibre fibres flaw flaws fraction fractions fragment fragments",
    " gain gains gap gaps grain grains hair hairs hole holes impact impacts imperfection",
    " imperfections increase increases increment increments insect insects inspection",
    " letter letters level levels loss losses margin margins measurement measurements",
    " observation organism organisms particle particles percentage percentages plant",
    " plants pore pores portion portions precision print probability proportion",
    " proportions quantities quantity rise risk saving savings scale scales scratch",
    " scratches scrutiny seed seeds shift shifts speck specks spot spots strand strands",
    " structure structures study trace traces type variation variations writing",
);
const MINUTE_TIME_PREV: &str = concat!(
    "another each eight every final first five four half last next nine one per quarter",
    " second seven six ten that third this three two",
);

fn rule_minute(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    let tiny = if british { "mInjˈuːt" } else { "mInˈut" };
    if idx > 0 && tokens[idx - 1].text == "-" {
        return None;
    }
    if let Some((_, prev)) = prev_word(tokens, idx) {
        let pl = to_lower_cow(prev.text);
        let p = pl.as_ref();
        if in_word_list(MINUTE_TIME_PREV, p) {
            return None;
        }
        if in_word_list(MINUTE_ADJ_PREV, p)
            && (next_word(tokens, idx).is_some() || !matches!(p, "in" | "with"))
        {
            return Some(tiny);
        }
    }
    next_word(tokens, idx)
        .is_some_and(|(_, n)| tok_in(n, MINUTE_ADJ_NEXT))
        .then_some(tiny)
}

const SEPARATE_ADJ_PREV: &str = concat!(
    "a an are as be been being by completely different distinct each eight entirely",
    " fairly five for four from her his in into is its keep keeps kept largely many",
    " mostly multiple my nine of on our quite rather remain remained remains seven",
    " several six so stay stayed stays ten the their three too totally two under very was",
    " were wholly with within your",
);
const SEPARATE_VERB_NEXT: &str = concat!(
    "all both church clauses clothes code colors colours columns data each egg eggs",
    " entries fact facts fiction fields files from glass groups her him his into it items",
    " its kids laundry layers lines me metal my noise oil opinion our out paper parts",
    " people plastic records rooms rows sections sentences signal teams that the their",
    " them these this those trash truth twins us waste water wheat whites words yolks",
    " your",
);

fn rule_separate(tokens: &[Token<'_>], idx: usize, british: bool) -> Option<&'static str> {
    let verb = if british {
        "sˈɛpəɹAt"
    } else {
        "sˈɛpəɹˌAt"
    };
    if is_strong_verb_cue(tokens, idx, true) {
        return Some(verb);
    }
    if let Some((_, prev)) = prev_word(tokens, idx) {
        if tok_in(prev, SEPARATE_ADJ_PREV) {
            return None;
        }
        if matches!(to_lower_cow(prev.text).as_ref(), "that" | "which") {
            return Some(verb);
        }
    }
    next_word(tokens, idx)
        .is_some_and(|(_, n)| tok_in(n, SEPARATE_VERB_NEXT))
        .then_some(verb)
}

// ---------------------------------------------------------------------------
// Section D: Table-driven stress-shift and `-ate` heteronyms
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum HeteronymKind {
    NounToVerb,
    VerbToNoun,
    VerbToAdj,
    AdjToVerb,
    ContentNoun,
    InvalidNoun,
    RefuseNoun,
    UpsetNoun,
    CombineNoun,
    CompressNoun,
}

struct HeteronymEntry {
    word: &'static str,
    kind: HeteronymKind,
    us: &'static str,
    gb: &'static str,
}

const fn het(
    word: &'static str,
    kind: HeteronymKind,
    us: &'static str,
    gb: &'static str,
) -> HeteronymEntry {
    HeteronymEntry { word, kind, us, gb }
}

// Strictly sorted by `word`. Every default reading was verified against `lexicon_full.json`.
const HETERONYM_TABLE: &[HeteronymEntry] = {
    use HeteronymKind::*;
    &[
        het("abuse", VerbToNoun, "əbjˈus", "əbjˈuːs"),
        het("advocate", NounToVerb, "ˈædvəkˌAt", "ˈadvəkAt"),
        het("alternate", AdjToVerb, "ˈɔltəɹnˌAt", "ˈɔːltənAt"),
        het("appropriate", AdjToVerb, "əpɹˈOpɹiˌAt", "əpɹˈQpɹɪAt"),
        het("approximate", AdjToVerb, "əpɹˈɑksəmˌAt", "əpɹˈɒksɪmAt"),
        het("articulate", AdjToVerb, "ɑɹtˈɪkjəlˌAt", "ɑːtˈɪkjʊlAt"),
        het("attribute", NounToVerb, "ətɹˈɪbjut", "ətɹˈɪbjuːt"),
        het("combine", CombineNoun, "kˈɑmbˌIn", "kˈɒmbIn"),
        het("compound", NounToVerb, "kəmpˈWnd", "kəmpˈWnd"),
        het("compress", CompressNoun, "kˈɑmpɹˌɛs", "kˈɒmpɹɛs"),
        het("conduct", NounToVerb, "kəndˈʌkt", "kəndˈʌkt"),
        het("conflict", NounToVerb, "kənflˈɪkt", "kənflˈɪkt"),
        het("console", NounToVerb, "kənsˈOl", "kənsˈQl"),
        het("content", ContentNoun, "kˈɑntˌɛnt", "kˈɒntɛnt"),
        het("contest", NounToVerb, "kəntˈɛst", "kəntˈɛst"),
        het("contract", NounToVerb, "kəntɹˈækt", "kəntɹˈakt"),
        het("convert", VerbToNoun, "kˈɑnvˌɜɹt", "kˈɒnvɜːt"),
        het("decrease", NounToVerb, "dɪkɹˈis", "dɪkɹˈiːs"),
        het("delegate", NounToVerb, "dˈɛləɡˌAt", "dˈɛlɪɡAt"),
        het("deliberate", VerbToAdj, "dəlˈɪbəɹət", "dɪlˈɪbəɹət"),
        het("desert", NounToVerb, "dɪzˈɜɹt", "dɪzˈɜːt"),
        het("diffuse", VerbToAdj, "dəfjˈus", "dɪfjˈuːs"),
        het("digest", VerbToNoun, "dˈIʤˌɛst", "dˈIʤɛst"),
        het("discount", NounToVerb, "dɪskˈWnt", "dɪskˈWnt"),
        het("duplicate", NounToVerb, "dˈupləkˌAt", "djˈuːplɪkAt"),
        het("elaborate", VerbToAdj, "əlˈæbəɹət", "ɪlˈabəɹət"),
        het("escort", NounToVerb, "ɪskˈɔɹt", "ɪskˈɔːt"),
        het("estimate", VerbToNoun, "ˈɛstəmət", "ˈɛstɪmət"),
        het("excuse", VerbToNoun, "ɪkskjˈus", "ɪkskjˈuːs"),
        het("exploit", VerbToNoun, "ˈɛksplˌYt", "ˈɛksplYt"),
        het("export", NounToVerb, "ɛkspˈɔɹt", "ɛkspˈɔːt"),
        het("extract", VerbToNoun, "ˈɛkstɹˌækt", "ˈɛkstɹakt"),
        het("graduate", NounToVerb, "ɡɹˈæʤuˌAt", "ɡɹˈaʤʊAt"),
        het("house", NounToVerb, "hˈWz", "hˈWz"),
        het("impact", NounToVerb, "ɪmpˈækt", "ɪmpˈakt"),
        het("import", VerbToNoun, "ˈɪmpˌɔɹt", "ˈɪmpɔːt"),
        het("increase", VerbToNoun, "ˈɪnkɹˌis", "ˈɪnkɹiːs"),
        het("insert", VerbToNoun, "ˈɪnsˌɜɹt", "ˈɪnsɜːt"),
        het("insult", NounToVerb, "ɪnsˈʌlt", "ɪnsˈʌlt"),
        het("intimate", AdjToVerb, "ˈɪntəmˌAt", "ˈɪntɪmAt"),
        het("invalid", InvalidNoun, "ˈɪnvəlɪd", "ˈɪnvəlɪd"),
        het("invite", VerbToNoun, "ˈɪnvˌIt", "ˈɪnvIt"),
        het("moderate", AdjToVerb, "mˈɑdəɹˌAt", "mˈɒdəɹAt"),
        het("object", NounToVerb, "əbʤˈɛkt", "əbʤˈɛkt"),
        het("perfect", AdjToVerb, "pəɹfˈɛkt", "pəfˈɛkt"),
        het("permit", NounToVerb, "pəɹmˈɪt", "pəmˈɪt"),
        het("present", NounToVerb, "pɹɪzˈɛnt", "pɹɪzˈɛnt"),
        het("produce", VerbToNoun, "pɹˈɑdus", "pɹˈɒdjuːs"),
        het("progress", NounToVerb, "pɹəɡɹˈɛs", "pɹQɡɹˈɛs"),
        het("project", NounToVerb, "pɹəʤˈɛkt", "pɹəʤˈɛkt"),
        het("protest", NounToVerb, "pɹətˈɛst", "pɹətˈɛst"),
        het("rebel", NounToVerb, "ɹəbˈɛl", "ɹɪbˈɛl"),
        het("recall", VerbToNoun, "ɹˈikˌɔl", "ɹˈiːkɔːl"),
        het("record", NounToVerb, "ɹəkˈɔɹd", "ɹɪkˈɔːd"),
        het("refund", VerbToNoun, "ɹˈifˌʌnd", "ɹˈiːfʌnd"),
        het("refuse", RefuseNoun, "ɹˈɛfjus", "ɹˈɛfjuːs"),
        het("reject", VerbToNoun, "ɹˈiʤˌɛkt", "ɹˈiːʤɛkt"),
        het("resume", VerbToNoun, "ɹˈɛzəmˌA", "ɹˈɛzjʊmA"),
        het("subject", NounToVerb, "səbʤˈɛkt", "səbʤˈɛkt"),
        het("survey", NounToVerb, "səɹvˈA", "səvˈA"),
        het("suspect", NounToVerb, "səspˈɛkt", "səspˈɛkt"),
        het("transfer", NounToVerb, "tɹænsfˈɜɹ", "tɹɑːnsfˈɜː"),
        het("transport", NounToVerb, "tɹænspˈɔɹt", "tɹɑːnspˈɔːt"),
        het("upset", UpsetNoun, "ˈʌpsˌɛt", "ˈʌpsɛt"),
    ]
};

const CONTENT_NOUN_PREV: &str = concat!(
    "a an audio brand carbon core digital educational energy explicit fat free fresh",
    " harmful her high his information its lead low main media mineral moisture more most",
    " my net new no nutritional of offensive online original our oxygen protein salt some",
    " sugar text that the their this total user video water web your",
);
const CONTENT_ADJ_PREV: &str = concat!(
    "am appear appeared are be been being completely deeply easily entirely fairly feel",
    " feels felt fully is look looked looks not perfectly pretty quite rather really",
    " remain remained remains seem seemed seems simply so sound sounded sounds stay",
    " stayed stays too totally truly very was were",
);
const REFUSE_NOUN_PREV: &str = concat!(
    "building chemical collected construction domestic food garden hazardous household",
    " industrial kitchen medical municipal nuclear organic solid toxic urban yard",
);
const REFUSE_NOUN_NEXT: &str = concat!(
    "bag bags bin bins chute collection collector collectors disposal dump dumps heap",
    " heaps incinerator lorries lorry management pile piles pit pits removal site sites",
    " station truck trucks worker workers",
);
const UPSET_NOUN_PREV: &str = concat!(
    "avoid big caused causes causing classic digestive dramatic famous historic huge",
    " major massive mild minor prevent pull pulled pulling pulls shock slight stomach",
    " stunning surprise tummy unlikely",
);
const COMBINE_NOUN_PREV: &str = concat!(
    "big corn farm farming giant grain green harvest harvester huge modern red vintage",
    " wheat yellow",
);
const COMBINE_NOUN_NEXT: &str = concat!(
    "blade blades dealer driver drivers harvester harvesters head header headers heads",
    " operator operators owner reel reels",
);
const COMPRESS_NOUN_PREV: &str = concat!(
    "applied apply applying clean cloth cold cool cotton damp dry flannel gauze gentle",
    " herbal hot ice moist soothing sterile towel warm wet",
);
const INVALID_PERSON_PREV: &str =
    "aging bedridden chronic crippled elderly fragile frail helpless old poor sick";
const DIFFUSE_NEXT: &str = concat!(
    "background cloud daylight fog gas glow haze illumination light lighting mist nebula",
    " pain pattern radiation reflection scattering smoke source sunlight",
);
const INVALID_STOP_NEXT: &str = "and but for from had has have in is of on or to was were who with";
const V2N_ABUSE_PREV: &str = concat!(
    "alcohol animal child drug elder emotional mental physical racial sexual substance",
    " verbal",
);
const V2N_PRODUCE_PREV: &str = "dairy farm garden grown imported organic seasonal";
const V2N_RESUME_PREV: &str = concat!(
    "attached format formatting polish polishing review reviewing revised send sending",
    " sent submitted tailor update updating upload uploaded write writing",
);
const V2N_ESTIMATE_PREV: &str = concat!(
    "accurate ballpark best budget cost damage earnings growth loss population price",
    " repair revenue tax time",
);
const V2N_REFUND_PREV: &str = concat!(
    "automatic cash claim claimed demand demanded fast get getting give got immediate",
    " issue issued offer offered partial prompt receive received request requested seek",
    " tax",
);
const V2N_INVITE_PREV: &str = concat!(
    "accept accepted beta calendar decline declined dinner email exclusive get got",
    " meeting miss missed party receive received send sending sent vip wedding",
);
const V2N_REJECT_PREV: &str =
    "army damaged defective discarded factory medical quality shop social store";
const V2N_INCREASE_PREV: &str = concat!(
    "budget cost demand enrollment fee income pay percent population price profit rate",
    " rent revenue risk salary sales spending supply tax temperature volume wage",
);
const V2N_SHARED_PREV: &str = concat!(
    "almond auto battery botanical browser car cheap coffee coupon dairy daring drug",
    " evening expensive famous foam food foreign garlic ginger glossy herbal heroic",
    " instant kernel lemon liquid luxury malt mandatory memory mint morning national",
    " nationwide natural news newspaper oil orange organic paper peppermint plant plastic",
    " printed product pure remote removable root rubber safety security software steel",
    " tea textile thin vanilla vehicle voluntary wine worldwide yeast",
);

// Strictly sorted by word: (word, prev-word list, also accept NOUN_PREPOSITIONS).
const VERB_TO_NOUN_PREV: &[(&str, &str, bool)] = &[
    ("abuse", V2N_ABUSE_PREV, true),
    ("digest", V2N_SHARED_PREV, false),
    ("estimate", V2N_ESTIMATE_PREV, false),
    ("excuse", "", true),
    ("exploit", V2N_SHARED_PREV, false),
    ("extract", V2N_SHARED_PREV, false),
    ("import", V2N_SHARED_PREV, false),
    ("increase", V2N_INCREASE_PREV, false),
    ("insert", V2N_SHARED_PREV, false),
    ("invite", V2N_INVITE_PREV, true),
    ("produce", V2N_PRODUCE_PREV, true),
    ("recall", V2N_SHARED_PREV, false),
    ("refund", V2N_REFUND_PREV, true),
    ("reject", V2N_REJECT_PREV, false),
    ("resume", V2N_RESUME_PREV, false),
];

fn rule_table_heteronym(
    word: &str,
    tokens: &[Token<'_>],
    idx: usize,
    british: bool,
) -> Option<&'static str> {
    let entry = &HETERONYM_TABLE[HETERONYM_TABLE
        .binary_search_by_key(&word, |e| e.word)
        .ok()?];

    let matched = match entry.kind {
        HeteronymKind::NounToVerb => {
            !is_strong_noun_cue(tokens, idx) && is_strong_verb_cue(tokens, idx, true)
        }
        HeteronymKind::AdjToVerb => {
            !is_strong_adj_cue(tokens, idx) && is_strong_verb_cue(tokens, idx, word != "perfect")
        }
        HeteronymKind::VerbToNoun => {
            if is_strong_verb_cue(tokens, idx, true)
                || (word == "excuse"
                    && next_word(tokens, idx).is_some_and(|(_, n)| lower_is(n, "me")))
            {
                false
            } else if is_strong_noun_cue(tokens, idx) {
                true
            } else if let Some((_, p)) = prev_word(tokens, idx)
                && let Ok(i) = VERB_TO_NOUN_PREV.binary_search_by_key(&word, |e| e.0)
            {
                let (_, cues, allow_prep) = VERB_TO_NOUN_PREV[i];
                let pl = to_lower_cow(p.text);
                let pw = pl.as_ref();
                in_word_list(cues, pw) || (allow_prep && in_word_list(NOUN_PREPOSITIONS, pw))
            } else {
                false
            }
        }
        HeteronymKind::VerbToAdj => {
            if is_strong_verb_cue(tokens, idx, true)
                || (word == "elaborate"
                    && next_word(tokens, idx).is_some_and(|(_, n)| {
                        matches!(to_lower_cow(n.text).as_ref(), "on" | "upon")
                    }))
            {
                false
            } else if is_strong_adj_cue(tokens, idx) {
                true
            } else {
                word == "diffuse"
                    && next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, DIFFUSE_NEXT))
            }
        }
        HeteronymKind::ContentNoun => prev_word(tokens, idx).is_some_and(|(_, p)| {
            !tok_in(p, CONTENT_ADJ_PREV)
                && (tok_in(p, CONTENT_NOUN_PREV) || is_strong_noun_cue(tokens, idx))
        }),
        HeteronymKind::InvalidNoun => {
            !next_word(tokens, idx).is_some_and(|(_, n)| !tok_in(n, INVALID_STOP_NEXT))
                && prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, INVALID_PERSON_PREV))
        }
        HeteronymKind::RefuseNoun => {
            prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, REFUSE_NOUN_PREV))
                || next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, REFUSE_NOUN_NEXT))
        }
        HeteronymKind::UpsetNoun => prev_word(tokens, idx)
            .is_some_and(|(_, p)| !tok_in(p, CONTENT_ADJ_PREV) && tok_in(p, UPSET_NOUN_PREV)),
        HeteronymKind::CombineNoun => {
            prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, COMBINE_NOUN_PREV))
                || next_word(tokens, idx).is_some_and(|(_, n)| tok_in(n, COMBINE_NOUN_NEXT))
        }
        HeteronymKind::CompressNoun => {
            prev_word(tokens, idx).is_some_and(|(_, p)| tok_in(p, COMPRESS_NOUN_PREV))
        }
    };

    matched.then_some(if british { entry.gb } else { entry.us })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_packed_sorted_unique(name: &str, table: &str) {
        assert!(!table.is_empty(), "table {name} must not be empty");
        assert!(
            !table.starts_with(' ') && !table.ends_with(' ') && !table.contains("  "),
            "table {name} has stray whitespace"
        );
        let items: Vec<&str> = table.split(' ').collect();
        for w in &items {
            assert!(
                w.is_ascii() && *w == w.to_ascii_lowercase(),
                "table {name} entry {w:?} must be lowercase ASCII"
            );
            assert!(
                in_word_list(table, w),
                "in_word_list missed {w:?} in {name}"
            );
        }
        for pair in items.windows(2) {
            assert!(
                pair[0] < pair[1],
                "table {name} not strictly sorted/unique: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
        assert!(!in_word_list(table, ""));
        assert!(!in_word_list(table, " "));
        assert!(!in_word_list(table, "000"));
        assert!(!in_word_list(table, "zzzzzz"));
        assert!(!in_word_list(table, &format!("{}z", items[0])));
    }

    #[test]
    fn all_lookup_tables_are_sorted_unique_and_searchable() {
        let tables: &[(&str, &str)] = &[
            ("LETTER_LABEL_CUES", LETTER_LABEL_CUES),
            ("UPPER_A_KEEP_NEXT", UPPER_A_KEEP_NEXT),
            ("ACCUSTOMED_VERBS", ACCUSTOMED_VERBS),
            ("BE_VERBS", BE_VERBS),
            ("USED_ADVERBS", USED_ADVERBS),
            ("USED_HABITUAL_SUBJECTS", USED_HABITUAL_SUBJECTS),
            ("USED_CAPITALIZED_NON_NAMES", USED_CAPITALIZED_NON_NAMES),
            ("USED_NON_VERB_AFTER_TO", USED_NON_VERB_AFTER_TO),
            ("USED_UNCOUNTABLE_NOUN_ADJS", USED_UNCOUNTABLE_NOUN_ADJS),
            ("PREPOSITIONAL_TO_CUES", PREPOSITIONAL_TO_CUES),
            ("STRONG_VERB_PREV", STRONG_VERB_PREV),
            ("VERB_MANNER_ADVERBS", VERB_MANNER_ADVERBS),
            ("VERB_MID_ADVERBS", VERB_MID_ADVERBS),
            ("SUBJECT_PRONOUNS_PLURAL", SUBJECT_PRONOUNS_PLURAL),
            ("DETERMINERS_AND_QUANTIFIERS", DETERMINERS_AND_QUANTIFIERS),
            ("COMMON_NOUN_ADJECTIVES", COMMON_NOUN_ADJECTIVES),
            ("NOUN_PREPOSITIONS", NOUN_PREPOSITIONS),
            ("READ_AUX_PAST", READ_AUX_PAST),
            ("READ_PAST_ADVERBS", READ_PAST_ADVERBS),
            ("READ_CAPITALIZED_NON_PAST", READ_CAPITALIZED_NON_PAST),
            ("SINGULAR_S_NAMES", SINGULAR_S_NAMES),
            ("LEAD_METAL_NEXT", LEAD_METAL_NEXT),
            ("LEAD_METAL_PREV", LEAD_METAL_PREV),
            ("LEAD_HYPHEN_COMPOUNDS", LEAD_HYPHEN_COMPOUNDS),
            ("LIVE_ADJ_NOUNS", LIVE_ADJ_NOUNS),
            ("LIVE_ADJ_PREV", LIVE_ADJ_PREV),
            ("LIVE_VERB_PREV", LIVE_VERB_PREV),
            ("LIVE_VERB_NEXT", LIVE_VERB_NEXT),
            ("USE_NOUN_PREV", USE_NOUN_PREV),
            ("USE_DIRECT_OBJECT_NEXT", USE_DIRECT_OBJECT_NEXT),
            ("CLOSE_ADJ_NEXT", CLOSE_ADJ_NEXT),
            ("CLOSE_ADJ_PREV", CLOSE_ADJ_PREV),
            ("CLOSE_OBJECT_NEXT", CLOSE_OBJECT_NEXT),
            ("WIND_AIR_PREV", WIND_AIR_PREV),
            ("WIND_PARTICLE_NEXT", WIND_PARTICLE_NEXT),
            ("WINDABLE_NOUNS", WINDABLE_NOUNS),
            ("TEAR_CRY_PREV", TEAR_CRY_PREV),
            ("TEAR_VERB_NEXT", TEAR_VERB_NEXT),
            ("TEAR_RIP_IN_NOUNS", TEAR_RIP_IN_NOUNS),
            ("BOW_RIBBON_PREV", BOW_RIBBON_PREV),
            ("BOW_VERB_NEXT", BOW_VERB_NEXT),
            ("BOW_NOUN_ADJS", BOW_NOUN_ADJS),
            ("BOW_SHIP_NOUNS", BOW_SHIP_NOUNS),
            ("WOUND_PAST_PREV", WOUND_PAST_PREV),
            ("WOUND_PARTICLE_NEXT", WOUND_PARTICLE_NEXT),
            ("WOUND_PATH_AND_OBJECT_NOUNS", WOUND_PATH_AND_OBJECT_NOUNS),
            ("MINUTE_ADJ_PREV", MINUTE_ADJ_PREV),
            ("MINUTE_ADJ_NEXT", MINUTE_ADJ_NEXT),
            ("SEPARATE_ADJ_PREV", SEPARATE_ADJ_PREV),
            ("SEPARATE_VERB_NEXT", SEPARATE_VERB_NEXT),
            ("CONTENT_NOUN_PREV", CONTENT_NOUN_PREV),
            ("CONTENT_ADJ_PREV", CONTENT_ADJ_PREV),
            ("REFUSE_NOUN_PREV", REFUSE_NOUN_PREV),
            ("REFUSE_NOUN_NEXT", REFUSE_NOUN_NEXT),
            ("UPSET_NOUN_PREV", UPSET_NOUN_PREV),
            ("COMBINE_NOUN_PREV", COMBINE_NOUN_PREV),
            ("COMBINE_NOUN_NEXT", COMBINE_NOUN_NEXT),
            ("COMPRESS_NOUN_PREV", COMPRESS_NOUN_PREV),
            ("INVALID_PERSON_PREV", INVALID_PERSON_PREV),
            ("ADJ_INTENSIFIERS", ADJ_INTENSIFIERS),
            ("READ_LAST_UNITS", READ_LAST_UNITS),
            ("LIVE_ON_MEDIA", LIVE_ON_MEDIA),
            ("USE_ADJ_PREFIX", USE_ADJ_PREFIX),
            ("MINUTE_TIME_PREV", MINUTE_TIME_PREV),
            ("DIFFUSE_NEXT", DIFFUSE_NEXT),
            ("INVALID_STOP_NEXT", INVALID_STOP_NEXT),
            ("V2N_ABUSE_PREV", V2N_ABUSE_PREV),
            ("V2N_PRODUCE_PREV", V2N_PRODUCE_PREV),
            ("V2N_RESUME_PREV", V2N_RESUME_PREV),
            ("V2N_ESTIMATE_PREV", V2N_ESTIMATE_PREV),
            ("V2N_REFUND_PREV", V2N_REFUND_PREV),
            ("V2N_INVITE_PREV", V2N_INVITE_PREV),
            ("V2N_REJECT_PREV", V2N_REJECT_PREV),
            ("V2N_INCREASE_PREV", V2N_INCREASE_PREV),
            ("V2N_SHARED_PREV", V2N_SHARED_PREV),
        ];
        for &(name, table) in tables {
            assert_packed_sorted_unique(name, table);
        }
        assert!(!in_word_list("", "a"));

        for pair in HETERONYM_TABLE.windows(2) {
            assert!(
                pair[0].word < pair[1].word,
                "HETERONYM_TABLE not strictly sorted/unique: {:?} >= {:?}",
                pair[0].word,
                pair[1].word
            );
        }
        for pair in VERB_TO_NOUN_PREV.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "VERB_TO_NOUN_PREV not strictly sorted/unique: {:?} >= {:?}",
                pair[0].0,
                pair[1].0
            );
        }
    }
}
