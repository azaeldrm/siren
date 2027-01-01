//! English IPA stress marker adjustment and repositioning.

pub(crate) const PRIMARY_STRESS: char = 'ˈ';
pub(crate) const SECONDARY_STRESS: char = 'ˌ';

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum StressLevel {
    Unstressed = -3,
    Reduced = -2,
    Normal = 0,
    Emphasized = 1,
    Forced = 3,
}

#[inline]
pub(crate) fn is_ipa_vowel(c: char) -> bool {
    matches!(
        c,
        'A' | 'I'
            | 'O'
            | 'Q'
            | 'W'
            | 'Y'
            | 'a'
            | 'i'
            | 'u'
            | 'æ'
            | 'ɑ'
            | 'ɒ'
            | 'ɔ'
            | 'ə'
            | 'ɛ'
            | 'ɜ'
            | 'ɪ'
            | 'ʊ'
            | 'ʌ'
            | 'ᵻ'
    )
}

#[inline]
pub(crate) fn is_ipa_consonant(c: char) -> bool {
    matches!(
        c,
        'b' | 'd'
            | 'f'
            | 'h'
            | 'j'
            | 'k'
            | 'l'
            | 'm'
            | 'n'
            | 'p'
            | 's'
            | 't'
            | 'v'
            | 'w'
            | 'z'
            | 'ð'
            | 'ŋ'
            | 'ɡ'
            | 'ɹ'
            | 'ɾ'
            | 'ʃ'
            | 'ʒ'
            | 'ʤ'
            | 'ʧ'
            | 'θ'
    )
}

#[inline]
pub(crate) fn is_us_tau(c: char) -> bool {
    is_ipa_vowel(c)
}

/// Adjusts stress markers (`ˈ`, `ˌ`) in `phonemes` according to `level`.
pub(crate) fn apply(phonemes: &mut String, level: StressLevel) {
    let has_primary = phonemes.contains(PRIMARY_STRESS);
    let has_secondary = phonemes.contains(SECONDARY_STRESS);
    let has_vowel = phonemes.chars().any(is_ipa_vowel);

    match level {
        StressLevel::Unstressed => {
            phonemes.retain(|c| c != PRIMARY_STRESS && c != SECONDARY_STRESS);
        }
        StressLevel::Reduced => {
            replace_reduced(phonemes);
        }
        StressLevel::Normal if has_primary => {
            replace_reduced(phonemes);
        }
        StressLevel::Normal | StressLevel::Emphasized
            if !has_primary && !has_secondary && has_vowel =>
        {
            phonemes.insert(0, SECONDARY_STRESS);
            restress(phonemes);
        }
        StressLevel::Emphasized if !has_primary && has_secondary => {
            let mut out = String::with_capacity(phonemes.len());
            for c in phonemes.chars() {
                out.push(if c == SECONDARY_STRESS {
                    PRIMARY_STRESS
                } else {
                    c
                });
            }
            *phonemes = out;
        }
        StressLevel::Forced if !has_primary && !has_secondary && has_vowel => {
            phonemes.insert(0, PRIMARY_STRESS);
            restress(phonemes);
        }
        _ => {}
    }
}

fn replace_reduced(phonemes: &mut String) {
    let mut out = String::with_capacity(phonemes.len());
    for c in phonemes.chars() {
        if c == SECONDARY_STRESS {
            continue;
        }
        out.push(if c == PRIMARY_STRESS {
            SECONDARY_STRESS
        } else {
            c
        });
    }
    *phonemes = out;
}

/// Moves stress markers immediately before the next vowel (unless another stress marker intervenes).
pub(crate) fn restress(phonemes: &mut String) {
    if !phonemes.contains(PRIMARY_STRESS) && !phonemes.contains(SECONDARY_STRESS) {
        return;
    }
    let mut chars: Vec<char> = phonemes.chars().collect();
    let len = chars.len();
    let mut i = 0;
    while i < len {
        let c = chars[i];
        if c == PRIMARY_STRESS || c == SECONDARY_STRESS {
            let mut j = i + 1;
            while j < len && !is_ipa_vowel(chars[j]) {
                if chars[j] == PRIMARY_STRESS || chars[j] == SECONDARY_STRESS {
                    break;
                }
                j += 1;
            }
            if j < len && is_ipa_vowel(chars[j]) {
                let marker = c;
                for k in i..j - 1 {
                    chars[k] = chars[k + 1];
                }
                chars[j - 1] = marker;
            }
        }
        i += 1;
    }
    phonemes.clear();
    phonemes.extend(chars);
}
