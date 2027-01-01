// SPDX-License-Identifier: MIT

use std::fs;
use std::path::PathBuf;

use siren_core::error::SirenStatus;
use siren_core::json::{self, JsonValue};
use siren_core::tokenizer_unigram::{UnigramOptions, UnigramTokenKind, UnigramTokenizer};

#[test]
fn roundtrip_synthetic_vocab_parts_with_byte_fallback_and_odd_spaces() {
    let mut tokens: Vec<String> = vec![
        "<unk>".to_owned(),
        "<s>".to_owned(),
        "▁".to_owned(),
        "▁hello".to_owned(),
        "▁world".to_owned(),
        "!".to_owned(),
    ];
    let mut scores: Vec<f32> = vec![0.0, 0.0, -5.0, -1.0, -1.2, -0.5];
    let mut kinds: Vec<UnigramTokenKind> = vec![
        UnigramTokenKind::Unknown,
        UnigramTokenKind::Control,
        UnigramTokenKind::Normal,
        UnigramTokenKind::Normal,
        UnigramTokenKind::Normal,
        UnigramTokenKind::Normal,
    ];
    for b in 0u8..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(0.0);
        kinds.push(UnigramTokenKind::Byte);
    }

    let opts = UnigramOptions {
        add_space_prefix: true,
        remove_extra_whitespaces: false,
        ..UnigramOptions::default()
    };
    let tok = UnigramTokenizer::from_vocab_parts(tokens, scores, Some(kinds), None, opts).unwrap();

    assert_eq!(tok.encode(""), Vec::<i32>::new());
    assert_eq!(tok.encode("   "), vec![2, 2, 2]);
    assert_eq!(tok.encode("hello world!"), vec![3, 4, 5]);
    assert_eq!(tok.encode(" hello  world "), vec![2, 3, 2, 4, 2]);
    assert_eq!(tok.token_to_piece(3), Some(" hello".to_owned()));
    assert_eq!(tok.decode_piece(3), Some("▁hello"));
    assert_eq!(tok.token_to_id("▁world"), Some(4));

    // Unknown Unicode falls back to UTF-8 byte tokens.
    let (ids, unk) = tok.encode_with_unknowns("hello 😀");
    assert_eq!(ids, vec![3, 2, 6 + 0xF0, 6 + 0x9F, 6 + 0x98, 6 + 0x80]);
    assert_eq!(unk, 0);
}

#[test]
fn unknown_collapsing_and_xcda_via_vocab_parts() {
    // Minimal XCDA trie mapping 'A' (0x41) -> "a\0".
    let mut xcda = vec![0u32; 0x42];
    xcda[0] = 0;
    xcda[0x41] = (1u32 << 10) | (1u32 << 8) | 0x41;
    xcda[0x40] = 1u32 << 31;

    let mut blob = Vec::new();
    blob.extend_from_slice(&((xcda.len() * 4) as u32).to_le_bytes());
    for entry in xcda {
        blob.extend_from_slice(&entry.to_le_bytes());
    }
    blob.extend_from_slice(b"a\0");

    let opts = UnigramOptions {
        precompiled_charsmap: Some(&blob),
        ..UnigramOptions::default()
    };
    let tok = UnigramTokenizer::from_vocab_parts(
        vec!["<unk>".to_owned(), "a".to_owned()],
        vec![0.0, -1.0],
        Some(vec![UnigramTokenKind::Unknown, UnigramTokenKind::Normal]),
        None,
        opts,
    )
    .unwrap();

    // 'A' normalizes to 'a' (id 1); consecutive unknowns collapse to one unk_id (0).
    let (ids, unk) = tok.encode_with_unknowns("Axyz");
    assert_eq!(ids, vec![1, 0]);
    assert_eq!(unk, 3);
}

#[test]
fn rejects_malformed_hf_json_and_vocab_parts() {
    for bad in [
        br#"{"model":{"type":"Unigram","vocab":[]}}"#.as_slice(),
        br#"{"model":{"type":"BPE","vocab":[]}}"#.as_slice(),
        br#"{"model":{"type":"Unigram","vocab":[["a",0.0]],"unk_id":2}}"#.as_slice(),
        b"{invalid".as_slice(),
    ] {
        let err = UnigramTokenizer::from_hf_json(bad).err().unwrap();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
    }

    let err = UnigramTokenizer::from_vocab_parts(
        vec!["<unk>".to_owned()],
        vec![f32::INFINITY],
        None,
        None,
        UnigramOptions::default(),
    )
    .err()
    .unwrap();
    assert_eq!(err.status, SirenStatus::ModelInvalid);
}

fn find_hf_tokenizer_json(manifest_dir: &std::path::Path) -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("SIREN_TEST_PHONON_TOKENIZER_JSON") {
        let path = PathBuf::from(p);
        assert!(
            path.is_file(),
            "SIREN_TEST_PHONON_TOKENIZER_JSON not found: {}",
            path.display()
        );
        return Some(path);
    }

    let local_fixture = manifest_dir
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("phonon")
        .join("tokenizer.json");
    if local_fixture.is_file() {
        return Some(local_fixture);
    }

    if let Some(home) = std::env::var_os("HOME") {
        let hub_dir = PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub")
            .join("models--gradium--phonon-31m-en")
            .join("snapshots");
        if let Ok(entries) = fs::read_dir(&hub_dir) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("tokenizer.json");
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

#[test]
fn matches_fixture_cases_if_present() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir
        .join("..")
        .join("..")
        .join("tests")
        .join("fixtures")
        .join("phonon")
        .join("tokenizer_cases.json");
    if !fixture_path.is_file() {
        eprintln!(
            "skipping fixture parity check: {} not present",
            fixture_path.display()
        );
        return;
    }

    let Some(tok_path) = find_hf_tokenizer_json(&manifest_dir) else {
        eprintln!(
            "skipping fixture parity check: tokenizer.json not found (set SIREN_TEST_PHONON_TOKENIZER_JSON)"
        );
        return;
    };

    let raw = fs::read(&fixture_path).expect("read tokenizer_cases.json");
    let doc = json::parse_json_bytes(&raw).expect("parse tokenizer_cases.json");
    let cases = doc
        .as_array()
        .expect("top-level cases array in tokenizer_cases.json");

    let tok_bytes = fs::read(&tok_path).expect("read HF tokenizer.json");
    let tok = UnigramTokenizer::from_hf_json(&tok_bytes).expect("load HF tokenizer.json");

    for (idx, case) in cases.iter().enumerate() {
        let text = case
            .get("text")
            .and_then(JsonValue::as_str)
            .expect("case text");
        let expected: Vec<i32> = case
            .get("tokens")
            .and_then(JsonValue::as_array)
            .expect("case tokens")
            .iter()
            .map(|v| v.as_i64().expect("token id int") as i32)
            .collect();
        let got = tok.encode(text);
        assert_eq!(
            got,
            expected,
            "mismatch for case {idx} (len={})",
            text.len()
        );
    }
    eprintln!(
        "hf_json: matched all {} fixture cases 100% ({})",
        cases.len(),
        tok_path.display()
    );
}
