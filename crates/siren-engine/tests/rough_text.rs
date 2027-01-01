// SPDX-License-Identifier: MIT

#[cfg(any(feature = "kokoro", feature = "phonon", feature = "soprano"))]
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use siren_core::SirenStatus;
use siren_core::family::Route;
use siren_core::sentences::split_sentences;
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
use siren_engine::fake_family::{FakeModelConfig, FakeModelDir, make_unique_model_id};

fn make_5000_word_text() -> String {
    let base = "The quick brown fox jumps over the lazy dog near the quiet river bank. ";
    // 13 words per repeat -> 385 repeats = 5,005 words.
    base.repeat(385)
}

fn make_unpunctuated_long_text() -> String {
    let base = "alpha beta gamma delta epsilon zeta eta theta iota kappa ";
    // 10 words per repeat -> 22 repeats = 220 words, zero punctuation.
    base.repeat(22).trim_end().to_string()
}

fn assert_valid_utf8_range(text: &str, start: usize, end: usize) {
    assert!(start <= end, "range start {start} > end {end}");
    assert!(
        end <= text.len(),
        "range end {end} > text len {}",
        text.len()
    );
    assert!(
        text.is_char_boundary(start),
        "start {start} not char boundary"
    );
    assert!(text.is_char_boundary(end), "end {end} not char boundary");
}

#[test]
fn fake_engine_rough_text_edge_cases() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("rough-fake"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "rough_fake");
    let loaded = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Cpu,
        threads: 1,
        ..Default::default()
    })
    .expect("load fake engine");

    // 1. 5,000-word text.
    let big = make_5000_word_text();
    assert!(big.split_whitespace().count() >= 5000);
    let mut samples = 0usize;
    let (st, res) = loaded.engine.speak(&SpeakRequest::new(&big, 1), |chunk| {
        assert_valid_utf8_range(&big, chunk.text_start, chunk.text_end);
        samples += chunk.samples.len();
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert!(samples > 0);
    assert_eq!(res.samples as usize, samples);

    // 2. Long unpunctuated text (> 200 words).
    let unpunct = make_unpunctuated_long_text();
    assert!(unpunct.split_whitespace().count() > 200);
    let mut segs = 0usize;
    let (st, _) = loaded
        .engine
        .speak(&SpeakRequest::new(&unpunct, 2), |chunk| {
            assert_valid_utf8_range(&unpunct, chunk.text_start, chunk.text_end);
            segs += 1;
            1
        });
    assert_eq!(st, SirenStatus::Ok);
    assert!(segs >= 1);

    // 3. Single 10,000-letter word.
    let mega = "a".repeat(10_000);
    let (st, res) = loaded.engine.speak(&SpeakRequest::new(&mega, 3), |chunk| {
        assert_valid_utf8_range(&mega, chunk.text_start, chunk.text_end);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert!(res.samples > 0);

    // 4. Empty, ASCII whitespace, and Unicode whitespace -> NoSpeech, 0 callbacks.
    for (idx, empty_in) in [
        "",
        "   \t\r\n\x0B\x0C  ",
        "\u{00A0}\u{2003}\u{3000}\u{2028}\u{2029}",
    ]
    .into_iter()
    .enumerate()
    {
        let cbs = AtomicUsize::new(0);
        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new(empty_in, 10 + idx as i64), |_| {
                cbs.fetch_add(1, Ordering::Relaxed);
                1
            });
        assert_eq!(st, SirenStatus::Input, "input={empty_in:?}");
        assert_eq!(cbs.load(Ordering::Relaxed), 0);
        assert_eq!(res.samples, 0);
    }

    // 5. All remaining rough-text categories verify exact sentence ranges & monotonic segments.
    let rough_cases = [
        "Hello 😀🎉🚀👨\u{200d}👩\u{200d}👧\u{200d}👦 world. Next!",
        "Visit https://example.com/search?q=rust&page=2#top today. Next.",
        "if (x != 0) { println!(\"hi\"); } or vec![1, 2] and opt?.unwrap(). Done.",
        "**Bold** and *italic* with `code` and [link](https://example.com). Next.",
        "Hello 你好世界 مرحبا Привет Γειά नमस्ते world. End.",
        "\u{00AB}Hello.\u{00BB} \u{00AB}Wait!\u{00BB} she said. \u{201C}World.\u{201D} 'Test's' end.",
        "Hello\x00\x01\x07\x08\x1B\x7Fworld. Next\u{2028}line\u{2029}end.",
        &format!("Prefix {} suffix.", "x".repeat(500)),
    ];
    for (idx, text) in rough_cases.into_iter().enumerate() {
        let expected_spans = split_sentences(text);
        let mut ranges: Vec<(i32, usize, usize)> = Vec::new();
        let mut prev_seg = -1i32;
        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new(text, 20 + idx as i64), |chunk| {
                assert_valid_utf8_range(text, chunk.text_start, chunk.text_end);
                assert!(chunk.segment >= prev_seg, "segment went backwards");
                prev_seg = chunk.segment;
                if chunk.segment_end {
                    ranges.push((chunk.segment, chunk.text_start, chunk.text_end));
                }
                1
            });
        assert_eq!(st, SirenStatus::Ok, "case {idx} failed");
        assert!(res.samples > 0);
        assert_eq!(res.text_done, expected_spans.last().unwrap().end);
        assert_eq!(
            ranges.len(),
            expected_spans.len(),
            "case {idx} segment count"
        );
        for (i, (&(seg, start, end), &sp)) in ranges.iter().zip(expected_spans.iter()).enumerate() {
            assert_eq!(seg, i as i32, "case {idx} segment id");
            assert_eq!((start, end), (sp.start, sp.end), "case {idx} span mismatch");
        }
    }

    loaded.engine.shutdown();
}

#[cfg(any(feature = "kokoro", feature = "phonon", feature = "soprano"))]
#[test]
fn deterministic_family_frontends_handle_all_rough_categories() {
    let unpunct = make_unpunctuated_long_text();
    let mega = "a".repeat(10_000);
    let categories = [
        ("empty_ascii", ""),
        ("ws_ascii", "   \t\r\n\x0B\x0C  "),
        ("ws_unicode", "\u{00A0}\u{2003}\u{3000}\u{2028}\u{2029}"),
        (
            "emoji",
            "Hello 😀🎉🚀👨\u{200d}👩\u{200d}👧\u{200d}👦 world.",
        ),
        ("emoji_only", "😀😀😀"),
        (
            "url",
            "Visit https://example.com/search?q=rust&page=2#top today.",
        ),
        (
            "code",
            "if (x != 0) { println!(\"hi\"); } or vec![1, 2] && opt?.unwrap().",
        ),
        (
            "markdown",
            "**Bold** and *italic* with `code` and [link](https://example.com).",
        ),
        ("long_word", mega.as_str()),
        ("unpunct_200w", unpunct.as_str()),
        (
            "mixed_scripts",
            "Hello 你好世界 مرحبا Привет Γειά नमस्ते world.",
        ),
        ("non_latin_only", "你好世界 مرحبا"),
        (
            "odd_quotes",
            "\u{00AB}Hello.\u{00BB} \u{00AB}Wait!\u{00BB} she said. \u{201C}World.\u{201D} 'Test's'",
        ),
        (
            "control_chars",
            "Hello\x00\x01\x07\x08\x1B\x7Fworld. Next\u{2028}line.",
        ),
    ];

    #[cfg(feature = "kokoro")]
    {
        use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
        use siren_families::kokoro::family::{KokoroTextFrontend, has_spoken_phoneme};
        use std::sync::Arc;

        let us_lex = Lexicon::from_json_bytes(br#"{"hello":"h\u0259l\u02c8O","world":"w\u02c8\u025c\u02d0ld","visit":"v\u02c8\u026az\u026at","bold":"b\u02c8Old","italic":"\u026at\u02c8\u00e6l\u026ak","next":"n\u02c8\u025bkst"}"#).unwrap();
        let fe = KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                us_lex,
                None,
            ))),
            None,
        );
        for (name, input) in categories {
            let (ph, _) = fe
                .phonemize_for_language(input, "en-US")
                .expect("kokoro frontend must not error");
            if matches!(
                name,
                "empty_ascii" | "ws_ascii" | "ws_unicode" | "emoji_only" | "non_latin_only"
            ) {
                assert!(
                    !has_spoken_phoneme(&ph),
                    "kokoro {name}: expected no speech, got {ph:?}"
                );
            } else {
                assert!(has_spoken_phoneme(&ph), "kokoro {name}: expected speech");
            }
        }
    }

    #[cfg(feature = "phonon")]
    {
        use siren_families::phonon::model::normalize_for_phonon;

        for (name, input) in categories {
            let (prep, _) = normalize_for_phonon(input);
            if matches!(
                name,
                "empty_ascii" | "ws_ascii" | "ws_unicode" | "emoji_only" | "non_latin_only"
            ) {
                assert!(
                    prep.is_empty(),
                    "phonon {name}: expected empty, got {prep:?}"
                );
            } else {
                assert!(!prep.is_empty(), "phonon {name}: expected non-empty");
                assert!(
                    !prep.contains("  "),
                    "phonon {name}: double space in {prep:?}"
                );
            }
        }
    }

    #[cfg(feature = "soprano")]
    {
        use siren_core::tokenizer_bpe::{BpeOptions, BpePreTokenizer, BpeTokenizer};
        use siren_families::soprano::{
            SOPRANO_MAX_CHUNK_CHARS, SOPRANO_MAX_PROMPT_TEXT_TOKENS, normalize_for_soprano,
            split_soprano_chunks,
        };

        let mut vocab = vec![
            "[UNK]".into(),
            "[TEXT]".into(),
            "[START]".into(),
            "[STOP]".into(),
        ];
        for ch in [' ', '.', ',', ';', '!', '?'].into_iter().chain('a'..='z') {
            vocab.push(ch.to_string());
        }
        let tok = BpeTokenizer::from_parts(
            vocab,
            &[],
            BpePreTokenizer::LowercaseDigitWordPunct,
            BpeOptions {
                pre_tokenizer_name: Some("soprano".into()),
                unk_id: Some(0),
                ..BpeOptions::default()
            },
        )
        .expect("tiny soprano tokenizer");

        for (name, input) in categories {
            let (clean, _) = normalize_for_soprano(input);
            if matches!(
                name,
                "empty_ascii" | "ws_ascii" | "ws_unicode" | "emoji_only" | "non_latin_only"
            ) {
                assert!(
                    clean.is_empty(),
                    "soprano {name}: expected empty, got {clean:?}"
                );
                assert!(
                    split_soprano_chunks(
                        &clean,
                        &tok,
                        SOPRANO_MAX_CHUNK_CHARS,
                        SOPRANO_MAX_PROMPT_TEXT_TOKENS
                    )
                    .is_empty()
                );
            } else {
                assert!(!clean.is_empty(), "soprano {name}: expected non-empty");
                assert!(
                    !clean.contains("  "),
                    "soprano {name}: double space in {clean:?}"
                );
                let chunks = split_soprano_chunks(
                    &clean,
                    &tok,
                    SOPRANO_MAX_CHUNK_CHARS,
                    SOPRANO_MAX_PROMPT_TEXT_TOKENS,
                );
                assert!(!chunks.is_empty(), "soprano {name}: expected chunks");
            }
        }
    }
}

#[cfg(feature = "kokoro")]
mod kokoro_rough {
    use super::*;
    use siren_families::kokoro::family::{
        KOKORO_PIECE_MAX_PHONEMES, KokoroTextFrontend, has_spoken_phoneme,
    };

    fn kokoro_model_dir() -> Option<PathBuf> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        [
            manifest.join("../../.local/scratch/kokoro-model"),
            manifest.join("../../../../scratch/kokoro-model"),
        ]
        .into_iter()
        .find(|dir| {
            dir.join("siren.json").is_file()
                && dir.join("siren-kokoro-82m-f16.gguf").is_file()
                && dir.join("en-us/lexicon_full.json").is_file()
                && dir.join("en-gb/lexicon_full.json").is_file()
        })
    }

    #[test]
    fn rough_text_kokoro_us_and_uk() {
        let Some(model_dir) = kokoro_model_dir() else {
            eprintln!("SKIP: rough_text_kokoro_us_and_uk (model dir not found)");
            return;
        };

        let pkg = siren_core::package::load_package(&model_dir).expect("load kokoro package");
        let frontend = KokoroTextFrontend::load_package(&pkg).expect("load kokoro frontend");

        let loaded = Engine::load(EngineConfig {
            model_dir,
            route: Route::Cpu,
            threads: 4,
            ..Default::default()
        })
        .expect("load kokoro engine");

        let big = make_5000_word_text();
        let unpunct = make_unpunctuated_long_text();
        let mega_word = "a".repeat(10_000);
        let mixed_emoji = "Hello 😀🎉🚀👨\u{200d}👩\u{200d}👧\u{200d}👦 world.";
        let mixed_scripts = "Hello 你好世界 مرحبا Привет Γειά नमस्ते world.";

        for (voice, lang) in [("af_heart", "en-US"), ("bf_emma", "en-GB")] {
            // 1. 5,000-word text through full frontend + sentence splitting (all 5,000 words).
            let spans = split_sentences(&big);
            assert!(spans.len() >= 300);
            let mut spoken_sents = 0usize;
            for sp in &spans {
                assert_valid_utf8_range(&big, sp.start, sp.end);
                let (ph, unk) = frontend
                    .phonemize_for_language(sp.slice(&big), lang)
                    .expect("phonemize 5000w sentence");
                assert_eq!(unk, 0);
                if has_spoken_phoneme(&ph) {
                    spoken_sents += 1;
                }
            }
            assert_eq!(spoken_sents, spans.len());

            // Also synthesize a short multi-sentence slice through real Engine::speak.
            let sample_slice = spans
                .iter()
                .take(2)
                .map(|sp| sp.slice(&big))
                .collect::<Vec<_>>()
                .join(" ");
            let mut sample_pcm = 0usize;
            let (st, res) = loaded.engine.speak(
                &SpeakRequest {
                    text: &sample_slice,
                    voice: Some(voice),
                    speed: 1.0,
                    job: 1,
                    route: Route::Auto,
                    pronunciation_rules: true,
                },
                |chunk| {
                    assert_valid_utf8_range(&sample_slice, chunk.text_start, chunk.text_end);
                    sample_pcm += chunk.samples.len();
                    1
                },
            );
            assert_eq!(st, SirenStatus::Ok);
            assert!(sample_pcm > 0 && res.samples as usize == sample_pcm);

            // 2. Long unpunctuated text (> 200 words) through frontend + piece splitter.
            let (unpunct_ph, unpunct_unk) = frontend
                .phonemize_for_language(&unpunct, lang)
                .expect("phonemize unpunct");
            assert_eq!(unpunct_unk, 0);
            let pieces = siren_core::split::split_text_by(&unpunct_ph, |p| {
                p.chars().count() <= KOKORO_PIECE_MAX_PHONEMES
            });
            assert!(
                pieces.len() >= 2,
                "expected >200 unpunctuated words to split into >= 2 pieces for {lang}"
            );
            for p in &pieces {
                assert_valid_utf8_range(&unpunct_ph, p.start, p.end);
                assert!(p.slice(&unpunct_ph).chars().count() <= KOKORO_PIECE_MAX_PHONEMES);
            }

            // 3. Text with emoji mixed with English.
            let (st, res) = loaded.engine.speak(
                &SpeakRequest {
                    text: mixed_emoji,
                    voice: Some(voice),
                    speed: 1.0,
                    job: 2,
                    route: Route::Auto,
                    pronunciation_rules: true,
                },
                |chunk| {
                    assert_valid_utf8_range(mixed_emoji, chunk.text_start, chunk.text_end);
                    1
                },
            );
            assert_eq!(st, SirenStatus::Ok, "emoji mixed failed for {voice}");
            assert!(res.samples > 0);
            assert!(
                res.unknown_symbols > 0,
                "expected unknown_symbols > 0 for emoji in {voice}"
            );

            // 4. Other scripts mixed with English.
            let (st, res) = loaded.engine.speak(
                &SpeakRequest {
                    text: mixed_scripts,
                    voice: Some(voice),
                    speed: 1.0,
                    job: 3,
                    route: Route::Auto,
                    pronunciation_rules: true,
                },
                |chunk| {
                    assert_valid_utf8_range(mixed_scripts, chunk.text_start, chunk.text_end);
                    1
                },
            );
            assert_eq!(st, SirenStatus::Ok, "scripts mixed failed for {voice}");
            assert!(res.samples > 0);
            assert!(
                res.unknown_symbols > 0,
                "expected unknown_symbols > 0 for non-Latin scripts in {voice}"
            );

            // 4b & 5. Only other scripts / symbols / punctuation / emoji -> NoSpeech, 0 callbacks.
            for (job, no_speech_input) in ["你好世界", "مرحبا", "...", "!?!?", "()[]{}", "😀😀😀"]
                .into_iter()
                .enumerate()
            {
                let callbacks = AtomicUsize::new(0);
                let (st, res) = loaded.engine.speak(
                    &SpeakRequest {
                        text: no_speech_input,
                        voice: Some(voice),
                        speed: 1.0,
                        job: 10 + job as i64,
                        route: Route::Auto,
                        pronunciation_rules: true,
                    },
                    |_| {
                        callbacks.fetch_add(1, Ordering::Relaxed);
                        1
                    },
                );
                assert_eq!(
                    st,
                    SirenStatus::Input,
                    "expected NoSpeech for '{no_speech_input}' on {voice}, got {st:?}"
                );
                assert_eq!(callbacks.load(Ordering::Relaxed), 0);
                assert_eq!(res.samples, 0);
            }

            // 6. Single 10,000-letter word through frontend + piece splitter terminates cleanly.
            let (mega_ph, _) = frontend
                .phonemize_for_language(&mega_word, lang)
                .expect("phonemize 10k word");
            assert!(!mega_ph.is_empty());
            let mega_pieces = siren_core::split::split_text_by(&mega_ph, |p| {
                p.chars().count() <= KOKORO_PIECE_MAX_PHONEMES
            });
            assert!(!mega_pieces.is_empty());
            for p in &mega_pieces {
                assert_valid_utf8_range(&mega_ph, p.start, p.end);
            }
        }

        loaded.engine.shutdown();
    }
}

#[cfg(feature = "phonon")]
mod phonon_rough {
    use super::*;
    use siren_families::phonon::model::normalize_for_phonon;
    use std::fs;

    fn build_temp_phonon_pkg() -> Option<PathBuf> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let src_dir = [
            manifest.join("../../.local/scratch/phonon-model"),
            manifest.join("../../../../scratch/phonon-model"),
        ]
        .into_iter()
        .find(|p| p.join("model.q8.gguf").is_file())?;
        let dir = std::env::temp_dir().join(format!("siren-rough-phonon-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zeros = "0".repeat(64);
        let mut entries = Vec::new();
        for (role, rel) in [
            ("model", "model.q8.gguf"),
            ("config", "config.json"),
            ("tokenizer", "tokenizer.json"),
            ("voice.default", "default-voice.safetensors"),
        ] {
            let src = src_dir.join(rel);
            let dst = dir.join(rel);
            if fs::hard_link(&src, &dst).is_err() {
                fs::copy(&src, &dst).unwrap();
            }
            let size = fs::metadata(&src).unwrap().len();
            entries.push(format!(
                r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros}"}}"#
            ));
        }
        let manifest = format!(
            r#"{{
                "format": 1,
                "id": "phonon-31m-en",
                "family": "phonon",
                "name": "Phonon 31M EN",
                "license": "Apache-2.0",
                "languages": ["en"],
                "default_voice": "default",
                "files": {{{}}},
                "voices": [
                    {{"id": "default", "name": "Default", "language": "en", "file": "voice.default"}}
                ]
            }}"#,
            entries.join(",")
        );
        fs::write(dir.join("siren.json"), manifest).unwrap();
        Some(dir)
    }

    #[test]
    fn rough_text_phonon() {
        let Some(model_dir) = build_temp_phonon_pkg() else {
            eprintln!("SKIP: rough_text_phonon (model dir not found)");
            return;
        };

        let loaded = Engine::load(EngineConfig {
            model_dir: model_dir.clone(),
            route: Route::Cpu,
            threads: 4,
            ..Default::default()
        })
        .expect("load phonon engine");

        // 1. 5,000-word text normalized & split cleanly.
        let big = make_5000_word_text();
        let spans = split_sentences(&big);
        assert!(spans.len() >= 300);
        for sp in &spans {
            assert_valid_utf8_range(&big, sp.start, sp.end);
            let (prep, unk) = normalize_for_phonon(sp.slice(&big));
            assert!(!prep.is_empty());
            assert_eq!(unk, 0);
        }

        // 2. Long unpunctuated text (> 200 words).
        let unpunct = make_unpunctuated_long_text();
        let (unpunct_prep, unpunct_unk) = normalize_for_phonon(&unpunct);
        assert!(!unpunct_prep.is_empty());
        assert_eq!(unpunct_unk, 0);

        // 3. Text with emoji mixed with English.
        let mixed_emoji = "Hello 😀🎉🚀👨\u{200d}👩\u{200d}👧\u{200d}👦 world.";
        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new(mixed_emoji, 1), |chunk| {
                assert_valid_utf8_range(mixed_emoji, chunk.text_start, chunk.text_end);
                1
            });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        assert!(res.unknown_symbols > 0);

        // 4. Other scripts mixed with English.
        let mixed_scripts = "Hello 你好世界 مرحبا Привет Γειά नमस्ते world.";
        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new(mixed_scripts, 2), |chunk| {
                assert_valid_utf8_range(mixed_scripts, chunk.text_start, chunk.text_end);
                1
            });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        assert!(res.unknown_symbols > 0);

        // 4b & 5. Only other scripts / symbols / punctuation / emoji -> NoSpeech, 0 callbacks.
        for (job, no_speech_input) in ["你好世界", "مرحبا", "...", "!?!?", "()[]{}", "😀😀😀"]
            .into_iter()
            .enumerate()
        {
            let callbacks = AtomicUsize::new(0);
            let (st, res) =
                loaded
                    .engine
                    .speak(&SpeakRequest::new(no_speech_input, 10 + job as i64), |_| {
                        callbacks.fetch_add(1, Ordering::Relaxed);
                        1
                    });
            assert_eq!(
                st,
                SirenStatus::Input,
                "expected NoSpeech for '{no_speech_input}', got {st:?}"
            );
            assert_eq!(callbacks.load(Ordering::Relaxed), 0);
            assert_eq!(res.samples, 0);
        }

        // 6. Single 10,000-letter word normalizes without crash.
        let mega_word = "a".repeat(10_000);
        let (mega_prep, mega_unk) = normalize_for_phonon(&mega_word);
        assert_eq!(mega_prep.len(), 10_001); // capitalized + trailing '.'
        assert_eq!(mega_unk, 0);

        loaded.engine.shutdown();
        let _ = fs::remove_dir_all(&model_dir);
    }
}

#[cfg(feature = "soprano")]
mod soprano_rough {
    use super::*;
    use siren_families::soprano::normalize_for_soprano;
    use std::fs;

    fn build_temp_soprano_pkg() -> Option<PathBuf> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let direct = [
            manifest.join("../../.local/scratch/soprano-model"),
            manifest.join("../../../../scratch/soprano-model"),
        ]
        .into_iter()
        .find(|p| p.join("siren.json").is_file());
        if direct.is_some() {
            return direct;
        }
        let src_dir = [
            manifest.join("../../.local/scratch/soprano"),
            manifest.join("../../../../scratch/soprano"),
        ]
        .into_iter()
        .find(|p| {
            p.join("Soprano-1.1-80M-Q8_0.gguf").is_file()
                && p.join("mmproj-Soprano-1.1-80M-F16.gguf").is_file()
        })?;
        let dir = std::env::temp_dir().join(format!("siren-rough-soprano-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let zeros = "0".repeat(64);
        let mut entries = Vec::new();
        for (role, rel) in [
            ("backbone", "Soprano-1.1-80M-Q8_0.gguf"),
            ("decoder", "mmproj-Soprano-1.1-80M-F16.gguf"),
        ] {
            let src = src_dir.join(rel);
            let dst = dir.join(rel);
            if fs::hard_link(&src, &dst).is_err() {
                fs::copy(&src, &dst).unwrap();
            }
            let size = fs::metadata(&src).unwrap().len();
            entries.push(format!(
                r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros}"}}"#
            ));
        }
        let manifest = format!(
            r#"{{
                "format": 1,
                "id": "soprano-1.1-80m",
                "family": "soprano",
                "name": "Soprano 1.1 80M",
                "license": "Apache-2.0",
                "languages": ["en"],
                "default_voice": "default",
                "files": {{{}}},
                "voices": [
                    {{"id": "default", "name": "Default", "language": "en"}}
                ]
            }}"#,
            entries.join(",")
        );
        fs::write(dir.join("siren.json"), manifest).unwrap();
        Some(dir)
    }

    #[test]
    fn rough_text_soprano() {
        let Some(model_dir) = build_temp_soprano_pkg() else {
            eprintln!("SKIP: rough_text_soprano (model dir not found)");
            return;
        };
        let is_temp = model_dir.starts_with(std::env::temp_dir());

        let loaded = Engine::load(EngineConfig {
            model_dir: model_dir.clone(),
            route: Route::Cpu,
            threads: 4,
            ..Default::default()
        })
        .expect("load soprano engine");

        // 1. Real-engine rough text cases.
        for (job, text) in [
            "Hello 😀🎉 world.",
            "Hello 你好世界 مرحبا world.",
            "Prof. Lee met at 3:05 PM in the U.S. with café notes.",
            "**Bold** and *italic* text.",
        ]
        .into_iter()
        .enumerate()
        {
            let (st, res) =
                loaded
                    .engine
                    .speak(&SpeakRequest::new(text, 1 + job as i64), |chunk| {
                        assert_valid_utf8_range(text, chunk.text_start, chunk.text_end);
                        1
                    });
            assert_eq!(st, SirenStatus::Ok, "soprano failed on {text:?}");
            assert!(res.samples > 0);
        }

        // 2. Unpronounceable inputs -> NoSpeech, 0 callbacks.
        for (job, no_speech_input) in [
            "",
            "\u{00A0}\u{2003}",
            "你好世界",
            "مرحبا",
            "...",
            "!?!?",
            "()[]{}",
            "😀😀😀",
        ]
        .into_iter()
        .enumerate()
        {
            let cbs = AtomicUsize::new(0);
            let (st, res) =
                loaded
                    .engine
                    .speak(&SpeakRequest::new(no_speech_input, 20 + job as i64), |_| {
                        cbs.fetch_add(1, Ordering::Relaxed);
                        1
                    });
            assert_eq!(
                st,
                SirenStatus::Input,
                "expected NoSpeech for {no_speech_input:?}, got {st:?}"
            );
            assert_eq!(cbs.load(Ordering::Relaxed), 0);
            assert_eq!(res.samples, 0);
        }

        // 3. Very long word normalizes cleanly.
        let mega = "a".repeat(10_000);
        let (clean, unk) = normalize_for_soprano(&mega);
        assert!(!clean.is_empty());
        assert_eq!(unk, 0);

        loaded.engine.shutdown();
        if is_temp {
            let _ = fs::remove_dir_all(&model_dir);
        }
    }
}
