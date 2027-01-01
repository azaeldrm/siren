use std::collections::BTreeMap;
use std::path::PathBuf;

use siren_core::normalize::{NormalizeOptions, fold_latin_to_ascii, normalize_english};
use siren_core::sentences::TextSpan;

fn norm(input: &str) -> String {
    normalize_english(input, &NormalizeOptions::english_default()).text
}

fn assert_provenance_invariants(input: &str) {
    let res = normalize_english(input, &NormalizeOptions::english_default());
    let mut prev_start = 0usize;
    for word in &res.words {
        assert!(!word.text.is_empty(), "empty word emitted");
        assert!(
            word.span.start <= word.span.end && word.span.end <= input.len(),
            "span out of bounds: {:?} for input len {}",
            word.span,
            input.len()
        );
        assert!(
            input.is_char_boundary(word.span.start),
            "span start not char boundary: {:?} in {:?}",
            word.span,
            input
        );
        assert!(
            input.is_char_boundary(word.span.end),
            "span end not char boundary: {:?} in {:?}",
            word.span,
            input
        );
        assert!(
            word.span.start >= prev_start,
            "word spans moved backwards: {} < {}",
            word.span.start,
            prev_start
        );
        prev_start = word.span.start;
    }

    // Verify source_span_for returns valid UTF-8 boundaries for every word span in res.text
    let mut search_from = 0usize;
    for word in &res.words {
        let rel = res.text[search_from..].find(&word.text).unwrap();
        let norm_start = search_from + rel;
        let norm_end = norm_start + word.text.len();
        let mapped = res.source_span_for(norm_start, norm_end);
        assert_eq!(mapped, word.span);
        assert!(input.is_char_boundary(mapped.start));
        assert!(input.is_char_boundary(mapped.end));
        search_from = norm_end;
    }

    // Edge lookups must never panic.
    let _ = res.source_span_for(0, 0);
    let _ = res.source_span_for(res.text.len(), res.text.len());
    let _ = res.source_span_for(res.text.len() + 100, res.text.len() + 200);
}

#[test]
fn money_cases() {
    assert_eq!(norm("$5"), "five dollars");
    assert_eq!(norm("$4.99"), "four dollars and ninety-nine cents");
    assert_eq!(norm("$0.50"), "fifty cents");
    assert_eq!(norm("$.01"), "one cent");
    assert_eq!(norm("£12.50"), "twelve pounds and fifty pence");
    assert_eq!(norm("€100"), "one hundred euros");
    assert_eq!(norm("$2.5 million"), "two point five million dollars");
    assert_eq!(norm("$20/mo"), "twenty dollars per month");
    assert_eq!(norm("a $5 bill"), "a five dollar bill");
    assert_eq!(norm("USD 50"), "fifty US dollars");
}

#[test]
fn date_cases() {
    assert_eq!(norm("3 May"), "the third of May");
    assert_eq!(norm("May 3"), "May third");
    assert_eq!(norm("$5 on 3 May"), "five dollars on the third of May");
    assert_eq!(norm("10/06/2005"), "October sixth two thousand five");
    assert_eq!(
        norm("25/12/2020"),
        "the twenty-fifth of December twenty twenty"
    );
    assert_eq!(
        norm("2026-03-27"),
        "the twenty-seventh of March twenty twenty-six"
    );
    assert_eq!(norm("15.01.2020"), "the fifteenth of January twenty twenty");
    assert_eq!(norm("30-May-2018"), "the thirtieth of May twenty eighteen");
    assert_eq!(norm("Jan 15"), "January fifteenth");
    assert_eq!(norm("2Q22"), "the second quarter of twenty-two");
    assert_eq!(norm("1H23"), "the first half of twenty-three");
    assert_eq!(norm("1999"), "nineteen ninety-nine");
    assert_eq!(norm("2005"), "two thousand five");
    assert_eq!(norm("2026"), "twenty twenty-six");
    assert_eq!(norm("340 AD"), "three forty AD");
}

#[test]
fn time_cases() {
    assert_eq!(norm("3:00"), "three o'clock");
    assert_eq!(norm("10:30"), "ten thirty");
    assert_eq!(norm("10:05"), "ten oh five");
    assert_eq!(norm("7pm"), "seven p.m.");
    assert_eq!(norm("4:30 p.m."), "four thirty p.m.");
    assert_eq!(
        norm("2:08:29"),
        "two hours eight minutes and twenty-nine seconds"
    );
    assert_eq!(norm("1:03.91"), "one minute three point nine one seconds");
    assert_eq!(norm("at 10.30"), "at ten thirty");
}

#[test]
fn unit_cases() {
    assert_eq!(norm("5 km"), "five kilometers");
    assert_eq!(norm("100 m"), "one hundred meters");
    assert_eq!(norm("20°C"), "twenty degrees Celsius");
    assert_eq!(norm("98.6°F"), "ninety-eight point six degrees Fahrenheit");
    assert_eq!(norm("5'9\""), "five feet nine inches");
    assert_eq!(norm("27\" monitor"), "twenty-seven inch monitor");
    assert_eq!(norm("12 kg/m²"), "twelve kilograms per square meter");
    assert_eq!(norm("100 million kg"), "one hundred million kilograms");
    assert_eq!(norm("4 1/2 lbs"), "four and a half pounds");
    assert_eq!(norm("50%"), "fifty percent");
    assert_eq!(norm("1920x1080"), "nineteen twenty by ten eighty");
}

#[test]
fn web_email_path_handle_uuid_cases() {
    assert_eq!(
        norm("https://example.com/news"),
        "example dot com slash news"
    );
    assert_eq!(norm("www.example.com"), "w w w dot example dot com");
    assert_eq!(norm("alice@example.com"), "alice at example dot com");
    assert_eq!(
        norm(r"C:\Users\demo"),
        "C colon backslash Users backslash demo"
    );
    assert_eq!(norm("/etc/hosts"), "slash etc slash hosts");
    assert_eq!(norm("@user123"), "at user one two three");
    assert_eq!(
        norm("550e8400-e29b-41d4-a716-446655440000"),
        "five five zero e eight four zero zero e two nine b four one d four a seven one six four four six six five five four four zero zero zero zero"
    );
}

#[test]
fn abbreviations_titles_addresses_cases() {
    assert_eq!(norm("Mr. Smith"), "Mister Smith");
    assert_eq!(norm("Dr. Lee"), "Doctor Lee");
    assert_eq!(norm("1428 Elm St."), "fourteen twenty-eight Elm Street.");
    assert_eq!(norm("St. Louis"), "Saint Louis");
    assert_eq!(
        norm("Santa Clara, CA 95051"),
        "Santa Clara, California nine five zero five one"
    );
    assert_eq!(norm("No. 5"), "number five");
    assert_eq!(norm("e.g."), "for example.");
    assert_eq!(norm("e.g. cats"), "for example cats");
    assert_eq!(norm("i.e."), "that is.");
    assert_eq!(norm("i.e. dogs"), "that is dogs");
    assert_eq!(norm("etc."), "et cetera.");
    assert_eq!(norm("vs."), "versus.");
    assert_eq!(norm("a vs. b"), "a versus b");
}

#[test]
fn ordinals_decades_roman_phone_code_cases() {
    assert_eq!(norm("PIN 1234"), "PIN one two three four");
    assert_eq!(norm("COVID-19"), "COVID nineteen");
    assert_eq!(norm("Henry VIII"), "Henry the eighth");
    assert_eq!(norm("1990s"), "nineteen nineties");
    assert_eq!(
        norm("(555) 123-4567"),
        "five five five, one two three, four five six seven"
    );
    assert_eq!(norm("21st"), "twenty-first");
    assert_eq!(norm("1/3 of"), "one third of");
}

#[test]
fn byte_range_provenance_multibyte_and_multipass() {
    let input = "Café 😀 résumé naïve e\u{0301} €5.99 vs. $4.99 on 3 May 2026 at 10:30 p.m. — https://example.com/a 👨‍👩‍👧‍👦";
    assert_provenance_invariants(input);

    let res = normalize_english(input, &NormalizeOptions::english_default());
    // "four" from "$4.99" must map to the exact "$4.99" byte range in input.
    let dollar_start = input.find("$4.99").unwrap();
    let dollar_span = TextSpan::new(dollar_start, dollar_start + "$4.99".len());
    let four_word = res.words.iter().find(|w| w.text == "four").unwrap();
    assert_eq!(four_word.span, dollar_span);
    assert_eq!(four_word.span.slice(input), "$4.99");

    // "five" from "€5.99" maps to exact multi-byte €5.99 range.
    let euro_start = input.find("€5.99").unwrap();
    let euro_span = TextSpan::new(euro_start, euro_start + "€5.99".len());
    let five_word = res.words.iter().find(|w| w.text == "five").unwrap();
    assert_eq!(five_word.span, euro_span);
    assert_eq!(five_word.span.slice(input), "€5.99");

    // "May" stays anchored to "May".
    let may_start = input.find("May").unwrap();
    let may_word = res.words.iter().find(|w| w.text == "May").unwrap();
    assert_eq!(may_word.span, TextSpan::new(may_start, may_start + 3));

    // "example" from URL maps back into the URL.
    let url_start = input.find("https://example.com/a").unwrap();
    let url_end = url_start + "https://example.com/a".len();
    let ex_word = res.words.iter().find(|w| w.text == "example").unwrap();
    assert!(ex_word.span.start >= url_start && ex_word.span.end <= url_end);

    // Privacy check: Debug output must not contain spoken text.
    let dbg = format!("{res:?}");
    assert!(!dbg.contains("Café"));
    assert!(!dbg.contains("four"));
    let wdbg = format!("{four_word:?}");
    assert!(!wdbg.contains("four"));

    // Additional mixed inputs.
    for sample in [
        "Price: £12.50, ¥500, ₹100.",
        "😀 $5.99 🎉 3 May 2026 中文 10:30 p.m. العربية https://example.com/a",
        "e\u{0301}clair costs $1.23 & €4.56",
    ] {
        assert_provenance_invariants(sample);
    }
}

#[test]
fn stress_and_fuzz_zero_panics() {
    let empty = normalize_english("", &NormalizeOptions::english_default());
    assert!(empty.text.is_empty());
    assert!(empty.words.is_empty());

    let ws = normalize_english("   \t\r\n  ", &NormalizeOptions::english_default());
    assert!(ws.text.is_empty());

    // 100-digit integer and decimal
    let huge_int = "9".repeat(100);
    assert_provenance_invariants(&huge_int);
    let huge_dec = format!("{}.{}", "1".repeat(60), "2".repeat(60));
    assert_provenance_invariants(&huge_dec);

    // 50,000+ char string
    let big = "Dr. Smith paid $12.34 at 10:30 p.m. on 2026-03-27! ".repeat(1100);
    assert!(big.len() > 50_000);
    assert_provenance_invariants(&big);

    // Only symbols, CJK, Arabic, Cyrillic, combining marks, ZWJ
    for sample in [
        "!@#$%^&*()_+-=[]{}|;':\",./<>?~`≤≥≈±×°²³π½¼¾⅓⅔§",
        "你好世界 123 مرحبا بالعالم 456 Привет мир 789",
        "\u{0301}\u{0302}\u{200B}\u{200C}\u{200D}\u{FEFF}\u{FFFD}",
        "👨‍👩‍👧‍👦👨‍👩‍👧‍👦",
    ] {
        assert_provenance_invariants(sample);
    }

    // Deterministic pseudo-random ASCII/UTF-8 fuzzing
    let alphabet: Vec<char> = "abcXYZ0123456789.,:/-+'\"$£€¥°%&#@<>=~!?()[] \t\n😀é\u{0301}’—«»½²"
        .chars()
        .collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300 {
        let len = (next_u64() % 80) as usize;
        let mut s = String::with_capacity(len * 2);
        for _ in 0..len {
            let idx = (next_u64() as usize) % alphabet.len();
            s.push(alphabet[idx]);
        }
        assert_provenance_invariants(&s);
    }
}

fn unescape_json_str(s: &str) -> Option<String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next()? {
            '"' => out.push('"'),
            '\\' => out.push('\\'),
            '/' => out.push('/'),
            'b' => out.push('\u{0008}'),
            'f' => out.push('\u{000C}'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                let mut hex = String::with_capacity(4);
                for _ in 0..4 {
                    hex.push(chars.next()?);
                }
                let code = u32::from_str_radix(&hex, 16).ok()?;
                if (0xD800..=0xDBFF).contains(&code) {
                    if chars.next()? != '\\' || chars.next()? != 'u' {
                        return None;
                    }
                    let mut hex2 = String::with_capacity(4);
                    for _ in 0..4 {
                        hex2.push(chars.next()?);
                    }
                    let low = u32::from_str_radix(&hex2, 16).ok()?;
                    let full = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                    out.push(char::from_u32(full)?);
                } else {
                    out.push(char::from_u32(code)?);
                }
            }
            _ => return None,
        }
    }
    Some(out)
}

fn extract_json_field(line: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\": \"");
    let start = line.find(&needle)? + needle.len();
    let rest = &line[start..];
    let mut end = 0usize;
    let mut escaped = false;
    for (idx, ch) in rest.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == '\\' {
            escaped = true;
            continue;
        }
        if ch == '"' {
            end = idx;
            break;
        }
    }
    unescape_json_str(&rest[..end])
}

#[test]
fn review_regression_fixes() {
    use std::time::Instant;

    // H3: 19+ digit money amounts with non-zero cents must keep the whole amount.
    for money in ["$10000000000000000000.50", "$1,000,000,000,000,000,000.50"] {
        let out = norm(money);
        assert_ne!(out, "fifty cents", "whole amount dropped for {money}");
        assert!(
            out.ends_with("dollars and fifty cents"),
            "unexpected money output for {money}: {out:?}"
        );
    }

    // L4: 4-digit years < 1000 must not be read as "zero oh five".
    let date_low = norm("01/01/0005");
    assert!(
        !date_low.contains("zero oh"),
        "low 4-digit year read with zero oh: {date_low:?}"
    );
    assert_eq!(date_low, "January first five");

    // N1: long leading-zero run before a unit must finish quickly and normalize cleanly.
    let leading_zeros = format!("{}5 km", "0".repeat(5_000));
    let t_n1 = Instant::now();
    let out_n1 = norm(&leading_zeros);
    assert_eq!(out_n1, "five kilometers");
    assert!(
        t_n1.elapsed().as_secs() < 5,
        "N1 leading zeros took too long: {:?}",
        t_n1.elapsed()
    );

    // H1, H4, M2: previously O(N^2) inputs must finish quickly.
    let cases = [
        ("H1 dashes", "-".repeat(20_000)),
        ("H4 ones", "1 ".repeat(20_000)),
        ("M2 dquotes", "1\" ".repeat(10_000)),
        ("M2 squotes", "1' ".repeat(10_000)),
        ("M2 signs", "-1 ".repeat(10_000)),
        ("M2 streets", "St. ".repeat(10_000)),
    ];
    for (label, input) in cases {
        let t = Instant::now();
        let res = normalize_english(&input, &NormalizeOptions::english_default());
        let elapsed = t.elapsed();
        assert!(!res.text.is_empty(), "{label} produced empty output");
        assert!(elapsed.as_secs() < 15, "{label} took too long: {elapsed:?}");
    }
}

#[test]
fn verbalis_parity_comparison() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dataset = manifest_dir.join(
        "../../../../scratch/text-ref/Verbalis-b14f1b3f96e759326935de12f81b35b87ec57f6a/tests/parity/outputs/en-us.jsonl",
    );
    if !dataset.exists() {
        eprintln!("Skipping verbalis parity test (dataset not present)");
        return;
    }

    let content = std::fs::read_to_string(&dataset).expect("read parity dataset");
    let mut total = 0usize;
    let mut matched = 0usize;
    let mut diffs: Vec<(String, String, String, String)> = Vec::new();
    let mut by_cat: BTreeMap<String, (usize, usize)> = BTreeMap::new();

    for line in content.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let cat = extract_json_field(line, "category").unwrap_or_default();
        let input = extract_json_field(line, "input").expect("input field");
        let expected = extract_json_field(line, "output").expect("output field");
        let got = normalize_english(&input, &NormalizeOptions::english_default()).text;
        assert_provenance_invariants(&input);

        total += 1;
        let entry = by_cat.entry(cat.clone()).or_insert((0, 0));
        entry.0 += 1;
        if got == expected {
            matched += 1;
            entry.1 += 1;
        } else {
            diffs.push((cat, input, expected, got));
        }
    }

    eprintln!(
        "Verbalis en-us parity: {matched}/{total} ({:.2}%)",
        (matched as f64 / total.max(1) as f64) * 100.0
    );
    for (cat, (t, m)) in &by_cat {
        eprintln!("  category {cat}: {m}/{t}");
    }
    eprintln!("Total diffs: {}", diffs.len());
    for (i, (cat, input, expected, got)) in diffs.iter().take(60).enumerate() {
        eprintln!("DIFF #{i} [{cat}]:\n  IN : {input:?}\n  EXP: {expected:?}\n  GOT: {got:?}");
    }
    assert!(
        matched * 100 >= total * 95,
        "parity below 95%: {matched}/{total}"
    );
}

#[test]
fn fold_latin_to_ascii_covers_diacritics_ligatures_and_non_latin() {
    assert_eq!(fold_latin_to_ascii('é'), Some("e"));
    assert_eq!(fold_latin_to_ascii('É'), Some("e"));
    assert_eq!(fold_latin_to_ascii('ï'), Some("i"));
    assert_eq!(fold_latin_to_ascii('ñ'), Some("n"));
    assert_eq!(fold_latin_to_ascii('ü'), Some("u"));
    assert_eq!(fold_latin_to_ascii('ç'), Some("c"));
    assert_eq!(fold_latin_to_ascii('ø'), Some("o"));
    assert_eq!(fold_latin_to_ascii('ł'), Some("l"));
    assert_eq!(fold_latin_to_ascii('ß'), Some("ss"));
    assert_eq!(fold_latin_to_ascii('ẞ'), Some("ss"));
    assert_eq!(fold_latin_to_ascii('æ'), Some("ae"));
    assert_eq!(fold_latin_to_ascii('œ'), Some("oe"));
    assert_eq!(fold_latin_to_ascii('a'), Some("a"));
    assert_eq!(fold_latin_to_ascii('Z'), Some("z"));
    assert_eq!(fold_latin_to_ascii('中'), None);
    assert_eq!(fold_latin_to_ascii('😀'), None);
    assert_eq!(fold_latin_to_ascii('1'), None);
}

#[test]
fn rough_text_provenance_invariants() {
    let mega_word = "a".repeat(10_000);
    let samples = [
        "Visit https://example.com/search?q=rust&page=2#top for $5.99!",
        "if (x != 0) { println!(\"hi\"); } or vec![1, 2] && opt?.unwrap()",
        "**Bold** and *italic* with `code` and [link](https://example.com).",
        "\u{00AB}Hello.\u{00BB} \u{00AB}Wait!\u{00BB} she said. 'Test's' \u{201C}end.\u{201D}",
        "Hello\x00\x01\x07\x08\x1B\x7Fworld. Next\u{2028}line\u{2029}end.",
        "Hello 你好世界 مرحبا Привет Γειά नमस्ते world.",
        "Hello 😀🎉🚀👨\u{200d}👩\u{200d}👧\u{200d}👦 world!",
        "\u{00A0}\u{2003}\u{3000}",
        mega_word.as_str(),
    ];
    for sample in samples {
        assert_provenance_invariants(sample);
    }
}
