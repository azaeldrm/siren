// SPDX-License-Identifier: MIT

#![cfg(any(feature = "kokoro", feature = "phonon"))]

#[cfg(feature = "kokoro")]
mod kokoro_text_tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use siren_core::SirenStatus;
    use siren_core::normalize::{NormalizeOptions, normalize_english};
    use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
    use siren_families::kokoro::family::{
        KOKORO_DEFAULT_CONTEXT_RULES, KokoroTextFrontend, fix_kokoro_phonemes, has_spoken_phoneme,
    };

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn find_accent_files(accent_dir: &str, g2p_name: &str) -> Option<(PathBuf, PathBuf)> {
        let root = repo_root();
        let candidates = [
            root.join(".local/scratch/kokoro-model").join(accent_dir),
            root.join(".local/cache/phonemis-data").join(accent_dir),
            root.join("../../scratch/kokoro-model").join(accent_dir),
            root.join("../../cache/phonemis-data").join(accent_dir),
        ];
        for dir in candidates {
            let lex = dir.join("lexicon_full.json");
            let g2p = dir.join(g2p_name);
            if lex.is_file() && g2p.is_file() {
                return Some((lex, g2p));
            }
        }
        None
    }

    #[test]
    fn fix_kokoro_phonemes_replaces_flap_and_glottal_for_both_accents() {
        let us_lex = Lexicon::from_json_bytes(
            br#"{"water":"w\u02c8\u0254\u027e\u025a","button":"b\u02c8\u028c\u0294\u0259n"}"#,
        )
        .unwrap();
        let gb_lex = Lexicon::from_json_bytes(
            br#"{"water":"w\u02c8\u0254\u02d0\u027e\u0259","butter":"b\u02c8\u028c\u0294\u0259"}"#,
        )
        .unwrap();
        let frontend = KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                us_lex,
                None,
            ))),
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Gb,
                gb_lex,
                None,
            ))),
        );

        let (us_w, _) = frontend.phonemize_for_language("water", "en-US").unwrap();
        assert!(!us_w.contains('ɾ') && !us_w.contains('ʔ'));
        assert!(us_w.contains('T'), "expected flap mapped to T, got {us_w}");

        let (us_b, _) = frontend.phonemize_for_language("button", "en-US").unwrap();
        assert!(!us_b.contains('ʔ'));
        assert!(
            us_b.contains('t'),
            "expected glottal stop mapped to t, got {us_b}"
        );

        let (gb_w, _) = frontend.phonemize_for_language("water", "en-GB").unwrap();
        assert!(!gb_w.contains('ɾ') && !gb_w.contains('ʔ'));
        assert!(gb_w.contains('T'));

        let (gb_b, _) = frontend.phonemize_for_language("butter", "en-GB").unwrap();
        assert!(!gb_b.contains('ʔ'));
        assert!(gb_b.contains('t'));

        assert_eq!(fix_kokoro_phonemes("aɾbʔc"), "aTbtc");
    }

    #[test]
    fn voice_language_selects_matching_accent_and_never_passes_plain_text() {
        let us_lex = Lexicon::from_json_bytes(
            br#"{"hello":"h\u0259l\u02c8O","water":"w\u02c8\u0254T\u025a"}"#,
        )
        .unwrap();
        let gb_lex = Lexicon::from_json_bytes(
            br#"{"hello":"h\u0259l\u02c8Q","water":"w\u02c8\u0254\u02d0t\u0259"}"#,
        )
        .unwrap();
        let frontend = KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                us_lex,
                None,
            ))),
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Gb,
                gb_lex,
                None,
            ))),
        );

        let (us_hello, _) = frontend.phonemize_for_language("hello", "en-US").unwrap();
        let (gb_hello, _) = frontend.phonemize_for_language("hello", "en-GB").unwrap();
        assert_ne!(us_hello, "hello");
        assert_ne!(gb_hello, "hello");
        assert_ne!(us_hello, gb_hello);

        let (us_water, _) = frontend.phonemize_for_language("water", "en-US").unwrap();
        let (gb_water, _) = frontend.phonemize_for_language("water", "en-GB").unwrap();
        assert_ne!(us_water, gb_water);
    }

    #[test]
    fn missing_uk_files_returns_voice_error_while_us_succeeds() {
        let us_lex = Lexicon::from_json_bytes(br#"{"hello":"h\u0259l\u02c8O"}"#).unwrap();
        let frontend = KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                us_lex,
                None,
            ))),
            None,
        );

        assert!(frontend.supports_language("en-US"));
        assert!(!frontend.supports_language("en-GB"));
        assert!(frontend.phonemize_for_language("hello", "en-US").is_ok());

        let err = frontend
            .phonemize_for_language("hello", "en-GB")
            .expect_err("expected missing UK phoneme files error");
        assert_eq!(err.status, SirenStatus::InvalidUse);
    }

    #[test]
    fn unknown_symbols_are_counted_and_omitted_from_debug_output() {
        let us_lex = Lexicon::from_json_bytes(br#"{"hello":"h\u0259l\u02c8O"}"#).unwrap();
        let ph_engine = Arc::new(EnglishPhonemizer::from_parts(
            EnglishAccent::Us,
            us_lex,
            None,
        ));
        let frontend = KokoroTextFrontend::new(Some(Arc::clone(&ph_engine)), None);

        let secret = "hello 😀 你好 مرحبا";
        let (ph, unk) = frontend.phonemize_for_language(secret, "en-US").unwrap();
        assert!(unk >= 3, "expected emoji + CJK + Arabic counted, got {unk}");
        assert!(has_spoken_phoneme(&ph));

        // Parentheses and brackets are silent punctuation for Kokoro, never unknown symbols.
        let (br_ph, br_unk) = frontend
            .phonemize_for_language("hello (hello) [hello] {hello}", "en-US")
            .unwrap();
        assert_eq!(
            br_unk, 0,
            "expected zero unknown symbols for brackets/parens"
        );
        assert!(has_spoken_phoneme(&br_ph));
        for ch in ['(', ')', '[', ']', '{', '}'] {
            assert!(!br_ph.contains(ch), "expected '{ch}' omitted from phonemes");
        }
        let (only_br, only_br_unk) = frontend.phonemize_for_language("()[]{}", "en-US").unwrap();
        assert_eq!(only_br_unk, 0);
        assert!(!has_spoken_phoneme(&only_br));

        let fe_dbg = format!("{frontend:?}");
        let ph_dbg = format!("{ph_engine:?}");
        assert!(!fe_dbg.contains("hello") && !fe_dbg.contains("😀") && !fe_dbg.contains("你好"));
        assert!(!ph_dbg.contains("hello") && !ph_dbg.contains("😀") && !ph_dbg.contains("مرحبا"));

        let norm = normalize_english(secret, &NormalizeOptions::english_default());
        let ph_out = ph_engine.phonemize_normalized(&norm);
        let norm_dbg = format!("{norm:?}");
        let out_dbg = format!("{ph_out:?}");
        assert!(
            !norm_dbg.contains("hello") && !norm_dbg.contains("😀") && !norm_dbg.contains("你好")
        );
        assert!(!out_dbg.contains("hello") && !out_dbg.contains("həl"));
    }

    #[test]
    fn real_us_and_uk_frontends_produce_distinct_phonemes_and_expand_numbers() {
        let Some((us_lex, us_g2p)) = find_accent_files("en-us", "phonemizer_en_us.bin") else {
            eprintln!("SKIP: real_us_and_uk_frontends (en-us files not found)");
            return;
        };
        let Some((gb_lex, gb_g2p)) = find_accent_files("en-gb", "phonemizer_en_gb.bin") else {
            eprintln!("SKIP: real_us_and_uk_frontends (en-gb files not found)");
            return;
        };

        let us = Arc::new(EnglishPhonemizer::load(EnglishAccent::Us, &us_lex, &us_g2p).unwrap());
        let gb = Arc::new(EnglishPhonemizer::load(EnglishAccent::Gb, &gb_lex, &gb_g2p).unwrap());
        let frontend = KokoroTextFrontend::new(Some(us), Some(gb));

        // Plain text never bypasses phonemizer.
        let (us_hello, unk) = frontend.phonemize_for_language("hello", "en-US").unwrap();
        assert_eq!(unk, 0);
        assert_ne!(us_hello, "hello");
        assert!(has_spoken_phoneme(&us_hello));

        // Known US vs UK distinctions.
        for word in ["water", "schedule", "bath", "car"] {
            let (us_ph, us_unk) = frontend.phonemize_for_language(word, "en-US").unwrap();
            let (gb_ph, gb_unk) = frontend.phonemize_for_language(word, "en-GB").unwrap();
            assert_eq!(us_unk, 0, "unexpected unknown in US '{word}'");
            assert_eq!(gb_unk, 0, "unexpected unknown in UK '{word}'");
            assert!(!us_ph.contains('ɾ') && !us_ph.contains('ʔ'));
            assert!(!gb_ph.contains('ɾ') && !gb_ph.contains('ʔ'));
            assert_ne!(
                us_ph, gb_ph,
                "expected US and UK phonemes to differ for '{word}'"
            );
        }

        // Currency and date spoken as words in both accents.
        for lang in ["en-US", "en-GB"] {
            let (ph, unk) = frontend
                .phonemize_for_language("$5 on 3 May", lang)
                .unwrap();
            assert_eq!(unk, 0, "unexpected unknown for '$5 on 3 May' in {lang}");
            assert!(!ph.contains('$') && !ph.contains('5') && !ph.contains('3'));
            assert!(has_spoken_phoneme(&ph));
            let (ph_words, _) = frontend
                .phonemize_for_language("five dollars on the third of May", lang)
                .unwrap();
            assert_eq!(ph, ph_words, "expected expanded words match in {lang}");
        }

        // Punctuation/symbol-only yields no spoken phonemes.
        for input in ["...", "!!!", "()[]{}", "😀😀", "你好"] {
            let (ph, _) = frontend.phonemize_for_language(input, "en-US").unwrap();
            assert!(
                !has_spoken_phoneme(&ph),
                "expected no spoken phonemes for {input}"
            );
        }
    }

    #[test]
    fn context_rules_default_toggle_and_vocab_validity() {
        const { assert!(KOKORO_DEFAULT_CONTEXT_RULES) };

        let Some((us_lex, us_g2p)) = find_accent_files("en-us", "phonemizer_en_us.bin") else {
            eprintln!("SKIP: context_rules_default_toggle_and_vocab_validity (en-us missing)");
            return;
        };
        let Some((gb_lex, gb_g2p)) = find_accent_files("en-gb", "phonemizer_en_gb.bin") else {
            eprintln!("SKIP: context_rules_default_toggle_and_vocab_validity (en-gb missing)");
            return;
        };

        let us = Arc::new(EnglishPhonemizer::load(EnglishAccent::Us, &us_lex, &us_g2p).unwrap());
        let gb = Arc::new(EnglishPhonemizer::load(EnglishAccent::Gb, &gb_lex, &gb_g2p).unwrap());
        assert!(!us.context_rules());
        assert!(!gb.context_rules());

        let fe_on = KokoroTextFrontend::new(Some(Arc::clone(&us)), Some(Arc::clone(&gb)));
        assert!(fe_on.context_rules());
        assert!(format!("{fe_on:?}").contains("context_rules: true"));

        let fe_off = fe_on.clone().with_context_rules(false);
        assert!(!fe_off.context_rules());
        assert!(format!("{fe_off:?}").contains("context_rules: false"));

        // Function words (US & UK).
        let (us_a, _) = fe_on.phonemize_for_language("a cat", "en-US").unwrap();
        let (us_a_off, _) = fe_off.phonemize_for_language("a cat", "en-US").unwrap();
        assert!(us_a.starts_with("ɐ "), "expected ɐ in '{us_a}'");
        assert!(
            us_a_off.starts_with("ˈA "),
            "expected ˈA when off in '{us_a_off}'"
        );

        let (us_plan_a, _) = fe_on.phonemize_for_language("Plan A", "en-US").unwrap();
        assert!(
            us_plan_a.ends_with("ˈA"),
            "Plan A must keep letter name: {us_plan_a}"
        );
        let (us_a_to_z, _) = fe_on.phonemize_for_language("a to z", "en-US").unwrap();
        assert!(
            us_a_to_z.starts_with("ˈA "),
            "a to z must keep letter name: {us_a_to_z}"
        );
        let (us_upper_a, _) = fe_on
            .phonemize_for_language("A dog barked.", "en-US")
            .unwrap();
        assert!(
            us_upper_a.starts_with("ɐ "),
            "sentence-initial A dog: {us_upper_a}"
        );

        for lang in ["en-US", "en-GB"] {
            let (the_hour, _) = fe_on.phonemize_for_language("the hour", lang).unwrap();
            let (the_uni, _) = fe_on
                .phonemize_for_language("the university", lang)
                .unwrap();
            let (the_fbi, _) = fe_on.phonemize_for_language("the FBI", lang).unwrap();
            let (the_one, _) = fe_on.phonemize_for_language("the one", lang).unwrap();
            assert!(the_hour.starts_with("ði "), "{lang} the hour: {the_hour}");
            assert!(
                the_uni.starts_with("ðə "),
                "{lang} the university: {the_uni}"
            );
            assert!(the_fbi.starts_with("ði "), "{lang} the FBI: {the_fbi}");
            assert!(the_one.starts_with("ðə "), "{lang} the one: {the_one}");

            let (to_park, _) = fe_on.phonemize_for_language("to park", lang).unwrap();
            let (to_ask, _) = fe_on.phonemize_for_language("to ask", lang).unwrap();
            let (to_end, _) = fe_on
                .phonemize_for_language("where we went to.", lang)
                .unwrap();
            assert!(to_park.starts_with("tə "), "{lang} to park: {to_park}");
            assert!(to_ask.starts_with("tʊ "), "{lang} to ask: {to_ask}");
            let expected_to = if lang == "en-GB" { "tuː." } else { "tu." };
            assert!(
                to_end.ends_with(expected_to),
                "{lang} clause-final to: {to_end}"
            );

            let (in_mid, _) = fe_on.phonemize_for_language("in the room", lang).unwrap();
            let (in_end, _) = fe_on.phonemize_for_language("come on in.", lang).unwrap();
            assert!(in_mid.starts_with("ɪn "), "{lang} mid in: {in_mid}");
            assert!(in_end.ends_with("ˈɪn."), "{lang} clause-final in: {in_end}");

            let expected_ust = if lang == "en-GB" {
                "jˈuːst"
            } else {
                "jˈust"
            };
            let expected_uzd = if lang == "en-GB" {
                "jˈuːzd"
            } else {
                "jˈuzd"
            };
            let expected_sup = if lang == "en-GB" {
                "səpˈQst"
            } else {
                "səpˈOst"
            };

            let (hab, _) = fe_on
                .phonemize_for_language("We used to jog.", lang)
                .unwrap();
            let (acc, _) = fe_on
                .phonemize_for_language("I am used to the cold.", lang)
                .unwrap();
            let (ger, _) = fe_on
                .phonemize_for_language("She is used to working late.", lang)
                .unwrap();
            let (pass, _) = fe_on
                .phonemize_for_language("A tool used to cut wood.", lang)
                .unwrap();
            let (sup, _) = fe_on
                .phonemize_for_language("They are supposed to arrive.", lang)
                .unwrap();
            assert!(hab.contains(expected_ust), "{lang} habitual used to: {hab}");
            assert!(
                acc.contains(expected_ust),
                "{lang} accustomed used to: {acc}"
            );
            assert!(ger.contains(expected_ust), "{lang} gerund used to: {ger}");
            assert!(
                pass.contains(expected_uzd),
                "{lang} passive used to: {pass}"
            );
            assert!(sup.contains(expected_sup), "{lang} supposed to: {sup}");
        }

        // Core and table-driven heteronyms (original grammar-based phrases).
        let vocab: std::collections::HashSet<char> =
            " !\"$(),.:;?AIOQSTWYabcdefhijklmnopqrstuvwxyzæçðøŋœɐɑɒɔɕɖəɚɛɜɟɡɣɤɥɨɪɯɰɲɳɴɸɹɻɽɾʁʂʃʈʊʋʌʎʒʔʝʣʤʥʦʧʨʰʲˈˌː̃βθχᵊᵝᵻ—“”…→↓↗↘ꭧ"
                .chars()
                .collect();

        let checks: &[(&str, &str, &str)] = &[
            ("He read the letter.", "ɹˈɛd", "ɹˈɛd"),
            ("Please read the letter.", "ɹˈid", "ɹˈiːd"),
            ("Claire read the report.", "ɹˈɛd", "ɹˈɛd"),
            ("A heavy lead pipe.", "lˈɛd", "lˈɛd"),
            ("She bought lead-free solder.", "lˈɛd", "lˈɛd"),
            ("They live nearby.", "lˈɪv", "lˈɪv"),
            ("A live concert.", "lˈIv", "lˈIv"),
            ("For daily use.", "jˈus", "jˈuːs"),
            ("Close the gate.", "klˈOz", "klˈQz"),
            ("Very close to home.", "klˈOs", "klˈQs"),
            ("Please wind the clock.", "wˈInd", "wˈInd"),
            ("A cold wind blew.", "wˈɪnd", "wˈɪnd"),
            ("Do not tear the map.", "tˈɛɹ", "tˈɛə"),
            ("A single tear fell.", "tˈɪɹ", "tˈɪə"),
            ("Take a deep bow.", "bˈW", "bˈW"),
            ("He tied a silk bow.", "bˈO", "bˈQ"),
            ("The river wound through the hills.", "wˈWnd", "wˈWnd"),
            ("She dressed the wound.", "wˈund", "wˈuːnd"),
            ("In minute detail.", "mInˈut", "mInjˈuːt"),
            ("Wait one minute.", "mˈɪnət", "mˈɪnɪt"),
            ("Please separate the cards.", "sˈɛpəɹˌAt", "sˈɛpəɹAt"),
            ("Two separate rooms.", "sˈɛpəɹət", "sˈɛpəɹət"),
            ("We need to record it.", "ɹəkˈɔɹd", "ɹɪkˈɔːd"),
            ("Set a new record.", "ɹˈɛkəɹd", "ɹˈɛkɔːd"),
            ("Fresh organic produce.", "pɹˈɑdus", "pɹˈɒdjuːs"),
            ("They produce widgets.", "pɹədˈus", "pɹədjˈuːs"),
            ("We will present the award.", "pɹɪzˈɛnt", "pɹɪzˈɛnt"),
            ("A nice present.", "pɹˈɛzᵊnt", "pɹˈɛzᵊnt"),
            ("They will refuse.", "ɹəfjˈuz", "ɹɪfjˈuːz"),
            ("Household refuse collection.", "ɹˈɛfjus", "ɹˈɛfjuːs"),
            ("Update my resume.", "ɹˈɛzəmˌA", "ɹˈɛzjʊmA"),
            ("Will resume tomorrow.", "ɹəzˈum", "ɹɪzjˈuːm"),
            ("A rough estimate.", "ˈɛstəmət", "ˈɛstɪmət"),
            ("Digital content matters.", "kˈɑntˌɛnt", "kˈɒntɛnt"),
            ("She feels content.", "kəntˈɛnt", "kəntˈɛnt"),
            ("A deliberate choice.", "dəlˈɪbəɹət", "dɪlˈɪbəɹət"),
            ("An elaborate plan.", "əlˈæbəɹət", "ɪlˈabəɹət"),
            ("They will elaborate on it.", "əlˈæbəɹˌAt", "ɪlˈabəɹAt"),
            ("Request a full refund.", "ɹˈifˌʌnd", "ɹˈiːfʌnd"),
            ("We will transfer funds.", "tɹænsfˈɜɹ", "tɹɑːnsfˈɜː"),
            ("Apply a cold compress.", "kˈɑmpɹˌɛs", "kˈɒmpɹɛs"),
            ("Drive a farm combine.", "kˈɑmbˌIn", "kˈɒmbIn"),
            ("A classic upset.", "ˈʌpsˌɛt", "ˈʌpsɛt"),
            ("She was very upset.", "ˌʌpsˈɛt", "ˌʌpsˈɛt"),
            ("Caring for an elderly invalid.", "ˈɪnvəlɪd", "ˈɪnvəlɪd"),
            ("An invalid token.", "ɪnvˈælɪd", "ɪnvˈalɪd"),
            ("Please house the guests.", "hˈWz", "hˈWz"),
            ("To perfect the recipe.", "pəɹfˈɛkt", "pəfˈɛkt"),
            ("A valid excuse.", "ɪkskjˈus", "ɪkskjˈuːs"),
            ("Drug abuse prevention.", "əbjˈus", "əbjˈuːs"),
            ("Diffuse light filled the hall.", "dəfjˈus", "dɪfjˈuːs"),
            ("A sharp increase.", "ˈɪnkɹˌis", "ˈɪnkɹiːs"),
            ("To decrease spending.", "dɪkɹˈis", "dɪkɹˈiːs"),
            ("A daily digest.", "dˈIʤˌɛst", "dˈIʤɛst"),
            ("Vanilla extract.", "ˈɛkstɹˌækt", "ˈɛkstɹakt"),
            ("A safety recall.", "ɹˈikˌɔl", "ɹˈiːkɔːl"),
            ("A party invite.", "ˈɪnvˌIt", "ˈɪnvIt"),
            ("A security exploit.", "ˈɛksplˌYt", "ˈɛksplYt"),
            ("A factory reject.", "ɹˈiʤˌɛkt", "ɹˈiːʤɛkt"),
            ("A recent convert.", "kˈɑnvˌɜɹt", "kˈɒnvɜːt"),
            ("A cheap import.", "ˈɪmpˌɔɹt", "ˈɪmpɔːt"),
            ("A glossy insert.", "ˈɪnsˌɜɹt", "ˈɪnsɜːt"),
            ("To export grain.", "ɛkspˈɔɹt", "ɛkspˈɔːt"),
            ("To conduct a study.", "kəndˈʌkt", "kəndˈʌkt"),
            ("To contract a virus.", "kəntɹˈækt", "kəntɹˈakt"),
            ("To object to the fee.", "əbʤˈɛkt", "əbʤˈɛkt"),
            ("To project the image.", "pɹəʤˈɛkt", "pɹəʤˈɛkt"),
            ("To desert the post.", "dɪzˈɜɹt", "dɪzˈɜːt"),
            ("To permit entry.", "pəɹmˈɪt", "pəmˈɪt"),
            ("To console a friend.", "kənsˈOl", "kənsˈQl"),
            ("To contest the ruling.", "kəntˈɛst", "kəntˈɛst"),
            ("To discount the rumor.", "dɪskˈWnt", "dɪskˈWnt"),
            ("To escort the visitor.", "ɪskˈɔɹt", "ɪskˈɔːt"),
            ("To graduate in June.", "ɡɹˈæʤuˌAt", "ɡɹˈaʤʊAt"),
            ("To advocate reform.", "ˈædvəkˌAt", "ˈadvəkAt"),
            ("To delegate tasks.", "dˈɛləɡˌAt", "dˈɛlɪɡAt"),
            ("To moderate the panel.", "mˈɑdəɹˌAt", "mˈɒdəɹAt"),
            ("To duplicate the key.", "dˈupləkˌAt", "djˈuːplɪkAt"),
            ("To intimate a doubt.", "ˈɪntəmˌAt", "ˈɪntɪmAt"),
            ("To appropriate funds.", "əpɹˈOpɹiˌAt", "əpɹˈQpɹɪAt"),
            ("To approximate the cost.", "əpɹˈɑksəmˌAt", "əpɹˈɒksɪmAt"),
            ("To alternate turns.", "ˈɔltəɹnˌAt", "ˈɔːltənAt"),
            ("To articulate clearly.", "ɑɹtˈɪkjəlˌAt", "ɑːtˈɪkjʊlAt"),
            ("To insult the host.", "ɪnsˈʌlt", "ɪnsˈʌlt"),
            ("To conflict with policy.", "kənflˈɪkt", "kənflˈɪkt"),
            ("To progress steadily.", "pɹəɡɹˈɛs", "pɹQɡɹˈɛs"),
            ("To protest the cut.", "pɹətˈɛst", "pɹətˈɛst"),
            ("To rebel against fate.", "ɹəbˈɛl", "ɹɪbˈɛl"),
            ("To subject them to risk.", "səbʤˈɛkt", "səbʤˈɛkt"),
            ("To survey the land.", "səɹvˈA", "səvˈA"),
            ("To suspect foul play.", "səspˈɛkt", "səspˈɛkt"),
            ("To transport cargo.", "tɹænspˈɔɹt", "tɹɑːnspˈɔːt"),
            ("To attribute the quote.", "ətɹˈɪbjut", "ətɹˈɪbjuːt"),
            ("To compound the issue.", "kəmpˈWnd", "kəmpˈWnd"),
            ("To impact the budget.", "ɪmpˈækt", "ɪmpˈakt"),
        ];

        for &(sentence, exp_us, exp_gb) in checks {
            let (us_ph, us_unk) = fe_on.phonemize_for_language(sentence, "en-US").unwrap();
            let (gb_ph, gb_unk) = fe_on.phonemize_for_language(sentence, "en-GB").unwrap();
            assert_eq!(us_unk, 0, "US unk for {sentence:?}");
            assert_eq!(gb_unk, 0, "GB unk for {sentence:?}");
            assert!(
                us_ph.contains(exp_us),
                "US {sentence:?}: expected {exp_us:?} in {us_ph:?}"
            );
            assert!(
                gb_ph.contains(exp_gb),
                "GB {sentence:?}: expected {exp_gb:?} in {gb_ph:?}"
            );
            for (lang, ph) in [("en-US", &us_ph), ("en-GB", &gb_ph)] {
                for ch in ph.chars() {
                    assert!(
                        vocab.contains(&ch),
                        "{lang} {sentence:?}: char {ch:?} (U+{:04X}) not in Kokoro vocab",
                        ch as u32
                    );
                }
            }
        }
    }
}

#[cfg(feature = "phonon")]
mod phonon_text_tests {
    use siren_families::phonon::model::normalize_for_phonon;

    #[test]
    fn phonon_normalizes_currency_and_date_and_filters_unpronounceable() {
        let (norm, unk) = normalize_for_phonon("$5 on 3 May");
        assert_eq!(unk, 0);
        assert_eq!(norm, "Five dollars on the third of May.");

        // Unpronounceable-only strings return empty text so engine emits NO_SPEECH.
        for empty in ["", "   ", "...", "!?"] {
            let (out, dropped) = normalize_for_phonon(empty);
            assert!(out.is_empty(), "expected empty output for {empty:?}");
            assert_eq!(dropped, 0);
        }

        let (emoji_out, emoji_unk) = normalize_for_phonon("😀🎉");
        assert!(emoji_out.is_empty());
        assert_eq!(emoji_unk, 2);

        let (cjk_out, cjk_unk) = normalize_for_phonon("你好世界");
        assert!(cjk_out.is_empty());
        assert_eq!(cjk_unk, 4);

        let (mixed_out, mixed_unk) = normalize_for_phonon("Hello 😀 你好 world!");
        assert!(mixed_out.contains("Hello") && mixed_out.contains("world"));
        assert!(!mixed_out.contains('😀') && !mixed_out.contains('你'));
        assert_eq!(mixed_unk, 3);
    }
}
