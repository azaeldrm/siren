use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use siren_core::SirenStatus;
use siren_core::normalize::{NormalizeOptions, normalize_english};
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon, ProtophoneModel};

fn assert_send_sync<T: Send + Sync>() {}

fn local_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("..")
}

fn data_dir(accent: &str) -> PathBuf {
    local_root()
        .join("cache")
        .join("phonemis-data")
        .join(accent)
}

fn dataset_path(name: &str) -> PathBuf {
    local_root()
        .join("scratch")
        .join("text-ref")
        .join("datasets")
        .join(name)
}

fn temp_file_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "siren_phonemes_test_{label}_{}_{nanos}",
        std::process::id()
    ))
}

fn read_proc_status_kb(field: &str) -> Option<u64> {
    let content = fs::read_to_string("/proc/self/status").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn build_synthetic_lexicon() -> Lexicon {
    let json = br#"{
        "A": "\u02c8A",
        "B": "b\u02c8i",
        "C": "s\u02c8i",
        "I'd": "\u02ccId",
        "I'll": "\u02ccIl",
        "I'm": "\u02ccIm",
        "I've": "\u02ccIv",
        "am": "\u00e6m",
        "and": "\u00e6nd",
        "apple": "\u02c8\u00e6p\u1d4al",
        "ban": "b\u02c8\u00e6n",
        "bat": "b\u02c8\u00e6t",
        "cat": "k\u02c8\u00e6t",
        "cat's": "k\u02c8\u00e6ts",
        "enter": "\u02c8\u025bnt\u0259",
        "equals": "\u02c8ikw\u1d4alz",
        "hello": "h\u0259l\u02c8O",
        "lock": "l\u02c8\u0251k",
        "make": "m\u02c8Ak",
        "orange": "\u02c8\u0254\u0279\u1d4an\u02a4",
        "percent": "p\u0259\u0279s\u02c8\u025bnt",
        "plus": "pl\u02c8\u028cs",
        "see": "s\u02c8i\u02d0",
        "source": "s\u02c8\u0254\u0279s",
        "store": "st\u02c8\u0254\u02d0",
        "try": "t\u0279\u02c8I",
        "versus": "v\u02c8\u025c\u0279s\u1d4as",
        "wait": "w\u02c8At",
        "walk": "w\u02c8\u0254k",
        "word": "w\u02c8\u025c\u0279d"
    }"#;
    Lexicon::from_json_bytes(json).expect("valid synthetic lexicon")
}

#[test]
fn types_are_send_and_sync() {
    assert_send_sync::<Lexicon>();
    assert_send_sync::<ProtophoneModel>();
    assert_send_sync::<EnglishPhonemizer>();
}

#[test]
fn accent_tag_parsing() {
    assert_eq!(
        EnglishAccent::from_language_tag("en"),
        Some(EnglishAccent::Us)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en-US"),
        Some(EnglishAccent::Us)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en-us"),
        Some(EnglishAccent::Us)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en_US"),
        Some(EnglishAccent::Us)
    );
    assert_eq!(
        EnglishAccent::from_language_tag(" en-US "),
        Some(EnglishAccent::Us)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en-GB"),
        Some(EnglishAccent::Gb)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en-gb"),
        Some(EnglishAccent::Gb)
    );
    assert_eq!(
        EnglishAccent::from_language_tag("en_GB"),
        Some(EnglishAccent::Gb)
    );
    assert_eq!(EnglishAccent::from_language_tag("fr-FR"), None);
    assert_eq!(EnglishAccent::from_language_tag(""), None);
    assert_eq!(EnglishAccent::from_language_tag("en-AU"), None);
}

#[test]
fn lexicon_json_parsing_and_escapes() {
    // Unsorted, duplicate key (last wins), all escapes + UTF-16 surrogate pair.
    let raw = r#"{
        "zebra": "z\u02c8i",
        "alpha": "old",
        "esc": "\"\\\/\b\f\n\r\t",
        "alpha": "\u02c8\u00e6lf\u0259",
        "surrogate": "\uD83D\uDE00"
    }"#;
    let lex = Lexicon::from_json_bytes(raw.as_bytes()).expect("valid lexicon");
    assert_eq!(lex.len(), 4);
    assert!(!lex.is_empty());
    assert_eq!(lex.get("alpha"), Some("ˈælfə"));
    assert_eq!(lex.get("zebra"), Some("zˈi"));
    assert_eq!(lex.get("esc"), Some("\"\\/\x08\x0c\n\r\t"));
    assert_eq!(lex.get("surrogate"), Some("😀"));
    assert_eq!(lex.get("missing"), None);
    assert!(lex.contains_key("alpha"));
    assert!(!lex.contains_key("missing"));
    assert!(lex.memory_bytes() > 0);

    // Empty object is valid.
    let empty = Lexicon::from_json_bytes(b" { } ").expect("empty object");
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
}

#[test]
fn lexicon_rejects_corrupt_and_invalid_json() {
    let bad_cases: &[&[u8]] = &[
        b"",
        b"   ",
        b"[]",
        b"\"hello\"",
        b"123",
        b"{\"a\": 1}",
        b"{\"a\": true}",
        b"{\"a\": null}",
        b"{\"a\": [\"x\"]}",
        b"{\"a\": {\"b\": \"c\"}}",
        b"{\"a\": \"b\",}",
        b"{\"a\": \"b\"",
        b"{\"a\": \"b\"} trailing",
        b"{\"a\" \"b\"}",
        b"{a: \"b\"}",
        b"{\"a\": \"unterminated",
        b"{\"a\": \"bad\nescape\"}",
        b"{\"a\": \"\\x\"}",
        b"{\"a\": \"\\u12\"}",
        b"{\"a\": \"\\uZZZZ\"}",
        b"{\"a\": \"\\uD800\"}",
        b"{\"a\": \"\\uD800\\u0041\"}",
        b"{\"a\": \"\\uDC00\"}",
        b"{\"\xff\": \"b\"}",
    ];

    for (i, case) in bad_cases.iter().enumerate() {
        let err = Lexicon::from_json_bytes(case).expect_err(&format!("case {i} should fail"));
        assert_eq!(
            err.status,
            SirenStatus::ModelInvalid,
            "case {i} wrong status"
        );
    }

    // Also test validate_file on a corrupt temp file and a valid temp file.
    let path = temp_file_path("lex_bad");
    fs::write(&path, b"{\"a\": 42}").expect("write temp");
    let err = Lexicon::validate_file(&path).expect_err("bad file should fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    let _ = fs::remove_file(&path);

    let ok_path = temp_file_path("lex_ok");
    fs::write(&ok_path, br#"{"hello": "h\u0259l\u02c8O"}"#).expect("write ok temp");
    Lexicon::validate_file(&ok_path).expect("valid file should pass");
    let loaded = Lexicon::load(&ok_path).expect("load valid file");
    assert_eq!(loaded.get("hello"), Some("həlˈO"));
    let _ = fs::remove_file(&ok_path);
}

#[test]
fn protophone_rejects_corrupt_truncated_and_wrong_shape() {
    let mut bad_rank = Vec::new();
    bad_rank.extend_from_slice(&3i64.to_le_bytes()); // embedding must be rank 2
    bad_rank.extend_from_slice(&144i64.to_le_bytes());
    bad_rank.extend_from_slice(&16i64.to_le_bytes());
    bad_rank.extend_from_slice(&1i64.to_le_bytes());

    let mut huge_vocab = Vec::new();
    huge_vocab.extend_from_slice(&2i64.to_le_bytes());
    huge_vocab.extend_from_slice(&1_000_000i64.to_le_bytes());
    huge_vocab.extend_from_slice(&16i64.to_le_bytes());

    let mut neg_dim = Vec::new();
    neg_dim.extend_from_slice(&2i64.to_le_bytes());
    neg_dim.extend_from_slice(&(-5i64).to_le_bytes());
    neg_dim.extend_from_slice(&16i64.to_le_bytes());

    let mut trunc_emb = Vec::new();
    trunc_emb.extend_from_slice(&2i64.to_le_bytes());
    trunc_emb.extend_from_slice(&4i64.to_le_bytes());
    trunc_emb.extend_from_slice(&4i64.to_le_bytes());
    trunc_emb.extend_from_slice(&[0u8; 8]); // too short

    let mut wrong_conv = Vec::new();
    wrong_conv.extend_from_slice(&2i64.to_le_bytes());
    wrong_conv.extend_from_slice(&2i64.to_le_bytes());
    wrong_conv.extend_from_slice(&4i64.to_le_bytes());
    wrong_conv.extend_from_slice(&[0u8; 2 * 4 * 4]);
    wrong_conv.extend_from_slice(&3i64.to_le_bytes());
    wrong_conv.extend_from_slice(&10i64.to_le_bytes()); // wrong conv3 out_ch
    wrong_conv.extend_from_slice(&4i64.to_le_bytes());
    wrong_conv.extend_from_slice(&3i64.to_le_bytes());

    let cases: &[&[u8]] = &[
        b"",
        b"\x01\x02\x03",
        &bad_rank,
        &huge_vocab,
        &neg_dim,
        &trunc_emb,
        &wrong_conv,
    ];

    for (i, case) in cases.iter().enumerate() {
        let err =
            ProtophoneModel::from_bytes(case).expect_err(&format!("g2p case {i} should fail"));
        assert_eq!(
            err.status,
            SirenStatus::ModelInvalid,
            "g2p case {i} wrong status"
        );

        let p = temp_file_path(&format!("g2p_bad_{i}"));
        fs::write(&p, case).expect("write temp");
        let verr = ProtophoneModel::validate_file(&p)
            .expect_err(&format!("g2p validate case {i} should fail"));
        assert_eq!(verr.status, SirenStatus::ModelInvalid);
        let lerr = ProtophoneModel::load(&p).expect_err(&format!("g2p load case {i} should fail"));
        assert_eq!(lerr.status, SirenStatus::ModelInvalid);
        let _ = fs::remove_file(&p);
    }
}

#[test]
fn english_rules_stress_suffixes_specials_and_acronyms() {
    let lex_us = build_synthetic_lexicon();
    let lex_gb = build_synthetic_lexicon();
    let us = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex_us, None);
    let gb = EnglishPhonemizer::from_parts(EnglishAccent::Gb, lex_gb, None);

    // Special words and symbols.
    assert_eq!(us.phonemize_str("am apple").phonemes, "ɐm ˈæpᵊl");
    assert_eq!(us.phonemize_str("an apple").phonemes, "ɐn ˈæpᵊl");
    assert_eq!(us.phonemize_str("vs").phonemes, "vˈɜɹsᵊs");
    assert_eq!(us.phonemize_str("vs.").phonemes, "vˈɜɹsᵊs.");
    assert_eq!(us.phonemize_str("src").phonemes, "sˈɔɹs");
    assert_eq!(us.phonemize_str("+").phonemes, "plˈʌs");
    assert_eq!(us.phonemize_str("%").phonemes, "pəɹsˈɛnt");
    assert_eq!(us.phonemize_str("&").phonemes, "ˌænd");
    assert_eq!(us.phonemize_str("=").phonemes, "ˈikwᵊlz");

    // Contractions with uppercase I (kept intact, never split into I + 've/'m/'ll/'d).
    assert_eq!(us.phonemize_str("I'm").phonemes, "ˈIm");
    assert_eq!(us.phonemize_str("I've").phonemes, "ˈIv");
    assert_eq!(us.phonemize_str("I'll").phonemes, "ˈIl");
    assert_eq!(us.phonemize_str("I'd").phonemes, "ˈId");

    // Acronyms (NNP). Dots split as soft punct, so only trailing dot is preserved.
    assert_eq!(us.phonemize_str("ABC").phonemes, "ˌAbˌisˈi");
    assert_eq!(us.phonemize_str("A.B.C.").phonemes, "ˈAbˈisˈi.");

    // Possessives: tokenizer splits trailing apostrophe as its own punctuation token.
    assert_eq!(us.phonemize_str("cats'").phonemes, "kˈæts'");
    assert_eq!(us.phonemize_str("cat'").phonemes, "kˈæt'");

    // -s suffix rules.
    assert_eq!(us.phonemize_str("cats").phonemes, "kˈæts");
    assert_eq!(us.phonemize_str("apples").phonemes, "ˈæpᵊlz");
    assert_eq!(us.phonemize_str("oranges").phonemes, "ˈɔɹᵊnʤᵻz");
    assert_eq!(gb.phonemize_str("oranges").phonemes, "ˈɔɹᵊnʤɪz");
    assert_eq!(us.phonemize_str("tries").phonemes, "tɹˈIz");

    // -ed suffix rules (US flapping vs GB ɪd).
    assert_eq!(us.phonemize_str("walked").phonemes, "wˈɔkt");
    assert_eq!(us.phonemize_str("waited").phonemes, "wˈAɾᵻd");
    assert_eq!(gb.phonemize_str("waited").phonemes, "wˈAtɪd");
    assert_eq!(us.phonemize_str("worded").phonemes, "wˈɜɹdᵻd");
    assert_eq!(gb.phonemize_str("worded").phonemes, "wˈɜɹdɪd");

    // -ing suffix rules (US flapping, GB linking-r on schwa and rhotic long vowels).
    assert_eq!(us.phonemize_str("waiting").phonemes, "wˈAɾɪŋ");
    assert_eq!(gb.phonemize_str("waiting").phonemes, "wˈAɾɪŋ");
    assert_eq!(gb.phonemize_str("entering").phonemes, "ˈɛntəɹɪŋ");
    assert_eq!(gb.phonemize_str("storing").phonemes, "stˈɔːɹɪŋ");
    assert_eq!(gb.phonemize_str("seeing").phonemes, "sˈiːɪŋ");
    assert_eq!(us.phonemize_str("making").phonemes, "mˈAkɪŋ");
    assert_eq!(us.phonemize_str("locking").phonemes, "lˈɑkɪŋ");
    assert_eq!(us.phonemize_str("banning").phonemes, "bˈænɪŋ");

    // Case emphasis: capitalized word promotes/adds secondary stress; punctuation preserved.
    assert_eq!(us.phonemize_str("Hello").phonemes, "həlˈO");
    assert_eq!(us.phonemize_str("hello, apple!").phonemes, "həlˈO, ˈæpᵊl!");
}

#[test]
fn unknown_word_fallback_and_unknown_symbol_counting() {
    let lex = Lexicon::from_json_bytes(b"{}").expect("empty lex");
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);

    // Even with an empty lexicon and no G2P model, alphabetic Latin words MUST never produce silence.
    for word in ["bcdfg", "xkqz", "café", "naïve", "über"] {
        let out = ph.phonemize_str(word);
        assert!(
            !out.phonemes.trim().is_empty(),
            "expected non-empty fallback for {word:?}"
        );
        assert_eq!(out.words.len(), 1);
        assert_eq!(out.unknown_symbols, 0);
    }

    // Non-Latin scripts and emoji are skipped and counted in `unknown_symbols`.
    let sym = ph.phonemize_str("😀 你好 مرحبا Привет");
    assert_eq!(sym.words.len(), 0);
    assert!(sym.unknown_symbols > 0);
    assert_eq!(sym.unknown_symbols, 1 + 2 + 5 + 6);

    // Mixed sentence: English words speak, emoji counted.
    let mixed = ph.phonemize_str("hello 😀 world");
    assert_eq!(mixed.words.len(), 2);
    assert_eq!(mixed.unknown_symbols, 1);
}

#[test]
fn debug_impls_redact_text_and_phonemes() {
    let lex = build_synthetic_lexicon();
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);
    let out = ph.phonemize_str("hello secretphrase");
    let dbg = format!("{out:?}");
    assert!(!dbg.contains("həlˈO"));
    assert!(!dbg.contains(&out.phonemes));
    assert!(dbg.contains("word_count"));
    assert!(dbg.contains("phonemes_len"));

    let word_dbg = format!("{:?}", out.words[0]);
    assert!(!word_dbg.contains("həlˈO"));
    assert!(word_dbg.contains("phonemes_len"));

    let eng_dbg = format!("{ph:?}");
    assert!(eng_dbg.contains("lexicon_entries"));
}

#[test]
fn normalized_byte_span_provenance_with_emoji_and_accents() {
    let lex = build_synthetic_lexicon();
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);

    let raw = "😀 Café hello, 2 + 2 = 4! apple";
    let norm = normalize_english(raw, &NormalizeOptions::english_default());
    let out = ph.phonemize_normalized(&norm);

    assert!(!out.words.is_empty());
    for w in &out.words {
        assert!(w.span.start <= w.span.end);
        assert!(w.span.end <= raw.len());
        assert!(raw.is_char_boundary(w.span.start));
        assert!(raw.is_char_boundary(w.span.end));
    }

    let apple_span = out
        .words
        .iter()
        .find(|w| w.phonemes.contains("æpᵊl"))
        .expect("apple phonemes present")
        .span;
    assert_eq!(apple_span.slice(raw), "apple");

    let hello_span = out
        .words
        .iter()
        .find(|w| w.phonemes == "həlˈO")
        .expect("hello phonemes present")
        .span;
    assert_eq!(hello_span.slice(raw), "hello");
}

#[test]
fn panic_freedom_on_random_and_long_inputs() {
    let lex = build_synthetic_lexicon();
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);

    let long_ascii = "a".repeat(2000);
    let long_punct = ".,!?;:-'\"".repeat(500);
    let long_mixed = "hello's-world. 😀 café 你好 ".repeat(200);
    let edge_cases = [
        "",
        " ",
        "'''",
        "...",
        "---",
        ":::",
        "'.'",
        "a'b'c'd",
        "U.S.A.",
        "x.y.z",
        "...",
        long_ascii.as_str(),
        long_punct.as_str(),
        long_mixed.as_str(),
    ];
    for input in edge_cases {
        let _ = ph.phonemize_str(input);
    }

    // Deterministic pseudo-random strings over ASCII + Latin + IPA + emoji + CJK.
    let palette: &[char] = &[
        'a', 'b', 'Z', 'E', 'e', 'i', 'o', 'u', 'y', '\'', '-', '.', ':', ',', '!', '?', ' ', '\n',
        'é', 'ñ', 'ß', '😀', '你', 'д', 'م', '0', '9', '+', '&', '%', '@', '=', '"',
    ];
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut buf = String::new();
    for _ in 0..500 {
        buf.clear();
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let len = (seed >> 48) as usize % 64;
        for _ in 0..len {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = (seed >> 32) as usize % palette.len();
            buf.push(palette[idx]);
        }
        let res = ph.phonemize_str(&buf);
        for w in &res.words {
            assert!(w.span.start <= w.span.end && w.span.end <= buf.len());
            assert!(buf.is_char_boundary(w.span.start));
            assert!(buf.is_char_boundary(w.span.end));
        }
    }
}

fn is_upstream_contraction_bug(src: &str, exp: &str, got: &str) -> bool {
    let lower = src.to_ascii_lowercase();
    let has_i_contraction =
        lower.contains("i'm") || lower.contains("i'll") || lower.contains("i've");
    if !has_i_contraction {
        return false;
    }
    // Upstream Phonemis v0.4.0 bug: kExceptions stores uppercase "I'm"/"I'll"/"I've"/"I'd",
    // then queries is_exception(to_lower(chunk)), splitting them and emitting garbage phones.
    let norm_exp = exp
        .replace("ˈI“vi", "ˈIv")
        .replace("ˈI“ˈiː", "ˈIv")
        .replace("ˈIˌəl", "ˈIl")
        .replace("ˈIˈɛlˈɛl", "ˈIl")
        .replace("ˈIˈɛm", "ˈIm");
    norm_exp == got
}

fn run_scale_dataset(
    ph: &EnglishPhonemizer,
    label: &str,
    tsv_path: &Path,
) -> (usize, usize, Vec<(String, String, String)>) {
    // Under debug (opt-level=0), stride by 20 so `scripts/check.sh` stays fast
    // (~610 words + ~63 sentences per accent); release checks every single item.
    #[cfg(debug_assertions)]
    const STRIDE: usize = 20;
    #[cfg(not(debug_assertions))]
    const STRIDE: usize = 1;

    let content = fs::read_to_string(tsv_path).expect("read dataset tsv");
    let t0 = Instant::now();
    let mut total = 0usize;
    let mut matched = 0usize;
    let mut upstream_bugs = 0usize;
    let mut unexpected_diffs = Vec::new();
    let mut diffs = Vec::new();

    for (line_idx, line) in content.lines().enumerate() {
        if line.is_empty() || !line_idx.is_multiple_of(STRIDE) {
            continue;
        }
        let Some((src, expected)) = line.split_once('\t') else {
            continue;
        };
        total += 1;
        let got = ph.phonemize_str(src).phonemes;
        if got == expected {
            matched += 1;
        } else if is_upstream_contraction_bug(src, expected, &got) {
            upstream_bugs += 1;
            diffs.push((src.to_owned(), expected.to_owned(), got));
        } else {
            unexpected_diffs.push((src.to_owned(), expected.to_owned(), got.clone()));
            diffs.push((src.to_owned(), expected.to_owned(), got));
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let pct = if total == 0 {
        100.0
    } else {
        (matched as f64) * 100.0 / (total as f64)
    };
    let eff_pct = if total == 0 {
        100.0
    } else {
        ((matched + upstream_bugs) as f64) * 100.0 / (total as f64)
    };
    println!(
        "[{label}] (stride={STRIDE}) raw={matched}/{total} ({pct:.3}%), excluding upstream I'm/I'll/I've bug={}/{total} ({eff_pct:.3}%), upstream_bugs={upstream_bugs}, unexpected={}, time={elapsed_ms:.1} ms",
        matched + upstream_bugs,
        unexpected_diffs.len()
    );

    let mut cats: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (src, exp, got) in &diffs {
        let cat = if is_upstream_contraction_bug(src, exp, got) {
            "upstream Phonemis I'm/I'll/I've kExceptions casing bug"
        } else if !src.is_ascii() {
            "non-ascii input"
        } else if got.trim() == exp.trim() {
            "trailing/leading whitespace"
        } else if got.replace(['ˈ', 'ˌ'], "") == exp.replace(['ˈ', 'ˌ'], "") {
            "stress-only diff"
        } else if exp.is_empty() && !got.is_empty() {
            "fallback non-empty vs ref empty"
        } else if got.chars().count() == exp.chars().count() {
            "same-len phone diff"
        } else {
            "other diff"
        };
        *cats.entry(cat).or_insert(0) += 1;
    }
    for (k, v) in &cats {
        println!("  diff category '{k}': {v}");
    }
    for (src, exp, got) in diffs.iter().take(15) {
        println!("  SAMPLE DIFF: src={src:?}\n    exp={exp:?}\n    got={got:?}");
    }

    assert!(
        unexpected_diffs.is_empty(),
        "[{label}] had {} unexpected diffs beyond upstream Phonemis I'm/I'll/I've bug",
        unexpected_diffs.len()
    );
    (matched, total, diffs)
}

#[test]
fn scale_parity_and_load_benchmarks() {
    let us_dir = data_dir("en-us");
    let gb_dir = data_dir("en-gb");
    let us_lex = us_dir.join("lexicon_full.json");
    let us_g2p = us_dir.join("phonemizer_en_us.bin");
    let gb_lex = gb_dir.join("lexicon_full.json");
    let gb_g2p = gb_dir.join("phonemizer_en_gb.bin");

    let us_words = dataset_path("en_us_words_12k.tsv");
    let gb_words = dataset_path("en_gb_words_12k.tsv");
    let us_sents = dataset_path("en_us_sentences_1200.tsv");
    let gb_sents = dataset_path("en_gb_sentences_1200.tsv");

    if !us_lex.exists()
        || !us_g2p.exists()
        || !gb_lex.exists()
        || !gb_g2p.exists()
        || !us_words.exists()
        || !gb_words.exists()
        || !us_sents.exists()
        || !gb_sents.exists()
    {
        eprintln!("skipping scale_parity_and_load_benchmarks: .local data not present");
        return;
    }

    // Validate files without loading weights.
    let tv0 = Instant::now();
    EnglishPhonemizer::validate_files(&us_lex, &us_g2p).expect("validate us files");
    let tv_us = tv0.elapsed().as_secs_f64() * 1000.0;
    let tv1 = Instant::now();
    EnglishPhonemizer::validate_files(&gb_lex, &gb_g2p).expect("validate gb files");
    let tv_gb = tv1.elapsed().as_secs_f64() * 1000.0;
    println!("validate_files: us={tv_us:.2} ms, gb={tv_gb:.2} ms");

    // Load US and measure timing + memory delta.
    let rss_before_us = read_proc_status_kb("VmRSS:");
    let hwm_before_us = read_proc_status_kb("VmHWM:");
    let t0 = Instant::now();
    let lex_us = Lexicon::load(&us_lex).expect("load us lexicon");
    let t_lex_us = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let g2p_us = ProtophoneModel::load(&us_g2p).expect("load us g2p");
    let t_g2p_us = t1.elapsed().as_secs_f64() * 1000.0;
    let ph_us = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex_us, Some(g2p_us));
    let rss_after_us = read_proc_status_kb("VmRSS:");
    let hwm_after_us = read_proc_status_kb("VmHWM:");
    println!(
        "US load: total={:.2} ms (lex={t_lex_us:.2} ms, g2p={t_g2p_us:.2} ms), memory_bytes={:.2} MiB, VmRSS_delta={:?} KiB, VmHWM_delta={:?} KiB",
        t_lex_us + t_g2p_us,
        ph_us.memory_bytes() as f64 / (1024.0 * 1024.0),
        rss_before_us
            .zip(rss_after_us)
            .map(|(a, b)| b.saturating_sub(a)),
        hwm_before_us
            .zip(hwm_after_us)
            .map(|(a, b)| b.saturating_sub(a)),
    );

    // Load GB and measure timing + memory delta.
    let rss_before_gb = read_proc_status_kb("VmRSS:");
    let hwm_before_gb = read_proc_status_kb("VmHWM:");
    let t2 = Instant::now();
    let lex_gb = Lexicon::load(&gb_lex).expect("load gb lexicon");
    let t_lex_gb = t2.elapsed().as_secs_f64() * 1000.0;
    let t3 = Instant::now();
    let g2p_gb = ProtophoneModel::load(&gb_g2p).expect("load gb g2p");
    let t_g2p_gb = t3.elapsed().as_secs_f64() * 1000.0;
    let ph_gb = EnglishPhonemizer::from_parts(EnglishAccent::Gb, lex_gb, Some(g2p_gb));
    let rss_after_gb = read_proc_status_kb("VmRSS:");
    let hwm_after_gb = read_proc_status_kb("VmHWM:");
    println!(
        "GB load: total={:.2} ms (lex={t_lex_gb:.2} ms, g2p={t_g2p_gb:.2} ms), memory_bytes={:.2} MiB, VmRSS_delta={:?} KiB, VmHWM_delta={:?} KiB",
        t_lex_gb + t_g2p_gb,
        ph_gb.memory_bytes() as f64 / (1024.0 * 1024.0),
        rss_before_gb
            .zip(rss_after_gb)
            .map(|(a, b)| b.saturating_sub(a)),
        hwm_before_gb
            .zip(hwm_after_gb)
            .map(|(a, b)| b.saturating_sub(a)),
    );

    // Sanity check long word (> 20 chars) split through real model.
    let long = ph_us.phonemize_str("supercalifragilisticexpialidocious");
    assert!(!long.phonemes.is_empty());

    // Parity across all 4 datasets with context_rules = false (exact Phonemis v0.4.0 parity).
    assert!(!ph_us.context_rules());
    assert!(!ph_gb.context_rules());
    let _ = run_scale_dataset(&ph_us, "en_us_words_12k", &us_words);
    let _ = run_scale_dataset(&ph_gb, "en_gb_words_12k", &gb_words);
    let _ = run_scale_dataset(&ph_us, "en_us_sentences_1200", &us_sents);
    let _ = run_scale_dataset(&ph_gb, "en_gb_sentences_1200", &gb_sents);

    // Categorized diff report between context_rules = false and context_rules = true.
    report_context_rules_diffs(&ph_us, "en_us_sentences_1200", &us_sents);
    report_context_rules_diffs(&ph_gb, "en_gb_sentences_1200", &gb_sents);
}

fn report_context_rules_diffs(ph: &EnglishPhonemizer, label: &str, tsv_path: &Path) {
    let content = fs::read_to_string(tsv_path).expect("read dataset tsv");
    let mut total = 0usize;
    let mut changed = 0usize;
    let mut word_cats: BTreeMap<String, usize> = BTreeMap::new();
    let mut samples: Vec<(String, String, String)> = Vec::new();

    for line in content.lines() {
        if line.is_empty() {
            continue;
        }
        let Some((src, _)) = line.split_once('\t') else {
            continue;
        };
        total += 1;
        let base = ph.phonemize_str_with_rules(src, false);
        let ruled = ph.phonemize_str_with_rules(src, true);
        if base.phonemes != ruled.phonemes {
            changed += 1;
            if samples.len() < 12 {
                samples.push((
                    src.to_owned(),
                    base.phonemes.clone(),
                    ruled.phonemes.clone(),
                ));
            }
            for (bw, rw) in base.words.iter().zip(ruled.words.iter()) {
                if bw.phonemes != rw.phonemes {
                    let key = bw.span.slice(src).to_ascii_lowercase();
                    *word_cats.entry(key).or_insert(0) += 1;
                }
            }
        }
    }

    let total_word_changes: usize = word_cats.values().sum();
    println!(
        "[{label}] context_rules diff summary: {changed}/{total} sentences changed ({total_word_changes} word tokens changed)"
    );
    for (word, count) in &word_cats {
        println!("  rule word '{word}': {count}");
    }
    for (src, base, ruled) in samples.iter().take(6) {
        println!("  RULE SAMPLE: src={src:?}\n    off={base:?}\n    on ={ruled:?}");
    }
}

#[test]
fn context_rules_toggle_preserves_default_and_spans() {
    let lex = Lexicon::from_json_bytes(
        br#"{
            "A": "\u02c8A",
            "a": "A",
            "the": "\u00f0i",
            "to": "tu",
            "in": "\u026an",
            "hour": "\u02c8W\u0259\u0279",
            "cat": "k\u02c8\u00e6t",
            "used": "j\u02c8uzd",
            "supposed": "s\u0259p\u02c8Ozd",
            "I": "\u02c8I",
            "be": "b\u02c8i",
            "live": "l\u02c8Iv",
            "read": "\u0279\u02c8id",
            "he": "h\u02c8i",
            "record": "\u0279\u02c8\u025bk\u0259\u0279d"
        }"#,
    )
    .expect("valid lex");
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);
    assert!(!ph.context_rules());
    assert_eq!(ph.phonemize_str("a cat").phonemes, "ˈA kˈæt");
    assert_eq!(ph.phonemize_str("in the hour").phonemes, "ˈɪn ði ˈWəɹ");
    assert_eq!(
        ph.phonemize_str_with_rules("a cat", true).phonemes,
        "ɐ kˈæt"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("in the cat", true).phonemes,
        "ɪn ðə kˈæt"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("in the hour", true).phonemes,
        "ɪn ði ˈWəɹ"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("to the cat", true).phonemes,
        "tə ðə kˈæt"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("to hour", true).phonemes,
        "tʊ ˈWəɹ"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("I used to live", true).phonemes,
        "ˈI jˈust tə lˈɪv"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("supposed to be", true).phonemes,
        "səpˈOst tə bˈi"
    );
    assert_eq!(
        ph.phonemize_str_with_rules("he read to record", true)
            .phonemes,
        "hˈi ɹˈɛd tə ɹəkˈɔɹd"
    );

    let ph_on = ph.with_context_rules(true);
    assert!(ph_on.context_rules());
    assert_eq!(ph_on.phonemize_str("a cat").phonemes, "ɐ kˈæt");
    assert_eq!(
        ph_on.phonemize_str_with_rules("a cat", false).phonemes,
        "ˈA kˈæt"
    );
    let dbg = format!("{ph_on:?}");
    assert!(dbg.contains("context_rules: true"));

    let raw = "He read a cat, in the hour!";
    let norm = normalize_english(raw, &NormalizeOptions::english_default());
    let out = ph_on.phonemize_normalized(&norm);
    assert_eq!(out.words[0].span.slice(raw), "He");
    assert_eq!(out.words[1].span.slice(raw), "read");
    assert_eq!(out.words[1].phonemes, "ɹˈɛd");
    assert_eq!(out.words[2].span.slice(raw), "a");
    assert_eq!(out.words[2].phonemes, "ɐ");
    assert_eq!(out.words[3].span.slice(raw), "cat");
    assert_eq!(out.words[5].span.slice(raw), "the");
    assert_eq!(out.words[6].span.slice(raw), "hour");
}

#[test]
fn review_regression_fixes_tokenizer_fallback_lexicon_and_g2p() {
    // H2: deeply chained soft separators must not overflow the stack (even on a 2 MiB stack).
    let handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let lex = Lexicon::from_json_bytes(b"{}").expect("empty lex");
            let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);
            for sep in ["a-", "a.", "a'"] {
                let s = sep.repeat(50_000);
                let out = ph.phonemize_str(&s);
                assert!(!out.phonemes.is_empty(), "empty output for {sep:?}");
            }
        })
        .expect("spawn stack test thread");
    handle.join().expect("H2 thread panicked or overflowed");

    // M3: ligatures, extended Latin, unmapped Latin-Extended, and mixed Latin+non-Latin tokens.
    let lex = Lexicon::from_json_bytes(b"{}").expect("empty lex");
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None);
    for word in ["œ", "æ", "ṃ", "æther", "ß", "\u{024B}"] {
        let out = ph.phonemize_str(word);
        assert!(
            !out.phonemes.trim().is_empty(),
            "expected non-empty fallback for {word:?}"
        );
        assert_eq!(out.words.len(), 1, "expected 1 word for {word:?}");
        assert_eq!(
            out.unknown_symbols, 0,
            "expected 0 unknown symbols for {word:?}"
        );
    }
    let mixed_script = ph.phonemize_str("hello你好");
    assert!(
        !mixed_script.phonemes.trim().is_empty(),
        "Latin prefix must not be dropped for mixed token"
    );
    assert_eq!(mixed_script.words.len(), 1);
    assert_eq!(mixed_script.unknown_symbols, 2);

    // L1: keys and values exceeding u16::MAX bytes must be rejected immediately.
    let too_long = "a".repeat(u16::MAX as usize + 1);
    let bad_key_json = format!("{{\"{too_long}\": \"x\"}}");
    let err_key = Lexicon::from_json_bytes(bad_key_json.as_bytes()).expect_err("oversized key");
    assert_eq!(err_key.status, SirenStatus::ModelInvalid);
    let bad_val_json = format!("{{\"x\": \"{too_long}\"}}");
    let err_val = Lexicon::from_json_bytes(bad_val_json.as_bytes()).expect_err("oversized val");
    assert_eq!(err_val.status, SirenStatus::ModelInvalid);

    let bad_key_path = temp_file_path("lex_oversized_key");
    fs::write(&bad_key_path, bad_key_json.as_bytes()).expect("write bad key");
    let verr = Lexicon::validate_file(&bad_key_path).expect_err("validate oversized key");
    assert_eq!(verr.status, SirenStatus::ModelInvalid);
    let _ = fs::remove_file(&bad_key_path);

    // M4: reject NaN, +Inf, and -Inf weights in Protophone .bin (from_bytes and load).
    fn push_tensor_zeros(buf: &mut Vec<u8>, dims: &[i64]) -> usize {
        buf.extend_from_slice(&(dims.len() as i64).to_le_bytes());
        let mut elems = 1usize;
        for &d in dims {
            buf.extend_from_slice(&d.to_le_bytes());
            elems *= d as usize;
        }
        let payload_off = buf.len();
        buf.resize(payload_off + elems * 4, 0u8);
        payload_off
    }
    let mut base_model = Vec::new();
    let emb_off = push_tensor_zeros(&mut base_model, &[1, 1]);
    let conv3_off = push_tensor_zeros(&mut base_model, &[3584, 1, 3]);
    push_tensor_zeros(&mut base_model, &[3584]);
    push_tensor_zeros(&mut base_model, &[2560, 1, 5]);
    push_tensor_zeros(&mut base_model, &[2560]);
    push_tensor_zeros(&mut base_model, &[1280, 1, 7]);
    push_tensor_zeros(&mut base_model, &[1280]);
    push_tensor_zeros(&mut base_model, &[256, 3712]);
    push_tensor_zeros(&mut base_model, &[256]);
    for _ in 0..4 {
        push_tensor_zeros(&mut base_model, &[256, 256]);
        push_tensor_zeros(&mut base_model, &[256]);
    }
    push_tensor_zeros(&mut base_model, &[116, 256]);
    let ctc_bias_off = push_tensor_zeros(&mut base_model, &[116]);

    // Sanity: finite zero model loads cleanly.
    let zero_model = ProtophoneModel::from_bytes(&base_model).expect("finite zero model loads");

    // M1: iterative 20-char chunking keeps valid prefix when trailing chunk has no graphemes,
    // and handles very long words (50,000 chars) without overflowing the stack.
    let prefix_only = zero_model.phonemize_word(&"a".repeat(20));
    let with_digits = zero_model.phonemize_word(&format!("{}12345", "a".repeat(20)));
    assert_eq!(with_digits, prefix_only);
    assert!(zero_model.phonemize_word("12345").is_none());
    #[cfg(debug_assertions)]
    const M1_LONG_LEN: usize = 200;
    #[cfg(not(debug_assertions))]
    const M1_LONG_LEN: usize = 50_000;
    let long_handle = std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            let _ = zero_model.phonemize_word(&"a".repeat(M1_LONG_LEN));
        })
        .expect("spawn M1 thread");
    long_handle
        .join()
        .expect("M1 thread panicked or overflowed");

    for (label, off, bad_bits) in [
        ("emb NaN", emb_off, f32::NAN.to_bits()),
        ("conv3 +Inf", conv3_off, f32::INFINITY.to_bits()),
        ("ctc_bias -Inf", ctc_bias_off, f32::NEG_INFINITY.to_bits()),
    ] {
        let mut corrupt = base_model.clone();
        corrupt[off..off + 4].copy_from_slice(&bad_bits.to_le_bytes());
        let err = ProtophoneModel::from_bytes(&corrupt)
            .expect_err(&format!("{label} should fail from_bytes"));
        assert_eq!(
            err.status,
            SirenStatus::ModelInvalid,
            "{label} wrong status"
        );

        let p = temp_file_path(&format!("g2p_nonfinite_{off}"));
        fs::write(&p, &corrupt).expect("write corrupt g2p");
        let lerr = ProtophoneModel::load(&p).expect_err(&format!("{label} should fail load"));
        assert_eq!(
            lerr.status,
            SirenStatus::ModelInvalid,
            "{label} load wrong status"
        );
        let _ = fs::remove_file(&p);
    }
}

#[test]
fn parentheses_and_brackets_are_silent_punctuation() {
    let ph = EnglishPhonemizer::from_parts(EnglishAccent::Us, build_synthetic_lexicon(), None);

    let out = ph.phonemize_str("hello (world) [cat] {apple}");
    assert_eq!(out.unknown_symbols, 0);
    for ch in ['(', ')', '[', ']', '{', '}'] {
        assert!(
            !out.phonemes.contains(ch),
            "expected silent bracket '{ch}' omitted from phonemes"
        );
    }
    assert_eq!(out.words.len(), 4);

    let only_brackets = ph.phonemize_str("()[]{}");
    assert_eq!(only_brackets.unknown_symbols, 0);
    assert!(only_brackets.phonemes.trim().is_empty());
    assert!(only_brackets.words.is_empty());
}
