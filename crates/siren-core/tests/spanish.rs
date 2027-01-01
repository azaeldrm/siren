// SPDX-License-Identifier: MIT

use std::path::{Path, PathBuf};

use siren_core::normalize::{NormalizeOptions, normalize_for_language, normalize_spanish};
use siren_core::phonemes::{Language, NeuralPhonemizer};
use siren_core::sentences::{split_sentences, split_sentences_for_language};
use siren_core::split::split_text_once;

/// Finds an optional developer-only file under the checkout's gitignored `.local/`, or under the
/// main checkout's when this is a worktree in `.local/worktrees/<name>`.
fn local_file(rel: &str) -> Option<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let found = [".local", "../../../.local"]
        .iter()
        .map(|base| root.join(base).join(rel))
        .find(|p| p.is_file());
    if found.is_none() {
        eprintln!("skipped: optional local file {rel} is not present");
    }
    found
}

fn numbers_only_opts() -> NormalizeOptions {
    NormalizeOptions {
        normalize_unicode: false,
        expand_terms: false,
        expand_web: false,
        expand_numbers: true,
        expand_symbols: false,
        trim_whitespace: false,
    }
}

fn norm_num(input: &str) -> String {
    normalize_spanish(input, &numbers_only_opts()).text
}

#[test]
fn language_enum_bcp47_and_codes() {
    assert_eq!(Language::from_bcp47("en"), Some(Language::EnUs));
    assert_eq!(Language::from_bcp47("en-US"), Some(Language::EnUs));
    assert_eq!(Language::from_bcp47(" EN_us "), Some(Language::EnUs));
    assert_eq!(Language::from_bcp47("en-gb"), Some(Language::EnGb));
    assert_eq!(Language::from_bcp47("en_GB"), Some(Language::EnGb));
    assert_eq!(Language::from_bcp47("es"), Some(Language::Es));
    assert_eq!(Language::from_bcp47("es-MX"), Some(Language::Es));
    assert_eq!(Language::from_bcp47("es_ES"), Some(Language::Es));
    assert_eq!(Language::from_bcp47("fr"), None);
    assert_eq!(Language::from_bcp47("fr-FR"), None);
    assert_eq!(Language::from_bcp47("it"), None);
    assert_eq!(Language::from_bcp47("it-IT"), None);
    assert_eq!(Language::from_bcp47("pt"), None);
    assert_eq!(Language::from_bcp47("pt-BR"), None);
    assert_eq!(Language::from_bcp47("zh"), None);
    assert_eq!(Language::from_bcp47("zh-CN"), None);
    assert_eq!(Language::from_bcp47("hi"), None);
    assert_eq!(Language::from_bcp47("hi-IN"), None);
    assert_eq!(Language::from_bcp47("ja-JP"), None);
    assert_eq!(Language::from_bcp47("de"), None);
    assert_eq!(Language::from_bcp47(""), None);

    assert!(Language::EnUs.is_english());
    assert!(Language::EnGb.is_english());
    assert!(!Language::Es.is_english());
    assert_eq!(Language::Es.code(), "es");
    assert_eq!(Language::Es.bcp47(), "es");
    assert_eq!(Language::EnUs.code(), "en-us");
    assert_eq!(Language::EnUs.bcp47(), "en-US");
}

#[test]
fn spanish_numbers_match_verbalis_suite() {
    let cases = [
        (
            "La Ley 2/2018 entró en vigor el 14/07/2023.",
            "La Ley dos de dos mil dieciocho entró en vigor el catorce de julio de dos mil veintitrés.",
        ),
        (
            "Llame al 600-123-456 o al 912-345-678.",
            "Llame al seis cero cero uno dos tres cuatro cinco seis o al nueve uno dos tres cuatro cinco seis siete ocho.",
        ),
        (
            "Tiene 21 años y 31 personas, 1 casa y 21 mesas.",
            "Tiene veintiún años y treinta y una personas, una casa y veintiuna mesas.",
        ),
        (
            "A las 18:30 o a las 9.15, pero 1.13 metros.",
            "A las dieciocho y media o a las nueve y cuarto, pero uno punto trece metros.",
        ),
        (
            "Cuesta $5,50 o 3,99 € y 1 £, son $5.000 dólares.",
            "Cuesta cinco dólares con cincuenta o tres euros con noventa y nueve y una libra, son cinco mil dólares.",
        ),
        (
            "Ganó 3 millones de euros y 2.500 millones.",
            "Ganó tres millones de euros y dos mil quinientos millones.",
        ),
        (
            "Tiene 10k seguidores y una tarjeta 4K.",
            "Tiene diez mil seguidores y una tarjeta cuatro K.",
        ),
        (
            "Mide 1 km y 21 km, 1,5 kg de harina, 1 ha.",
            "Mide un kilómetro y veintiún kilómetros, uno coma cinco kilogramos de harina, una hectárea.",
        ),
        (
            "Llegó 1º y 2ª, el 3er puesto y el 1er día, la 5ta.",
            "Llegó primero y segunda, el tercer puesto y el primer día, la quinta.",
        ),
        (
            "Quedó 4.º en la 1.ª ronda, el 1.er día, y 21.º en la 13.ª.",
            "Quedó cuarto en la primera ronda, el primer día, y vigesimoprimero en la decimotercera.",
        ),
        (
            "El 2° lugar, la 6° fecha, 1° piso, el 33°Campeonato, a 30° y 18°52'.",
            "El segundo lugar, la sexta fecha, primer piso, el trigésimo tercer Campeonato, a treinta grados y dieciocho°cincuenta y dos'.",
        ),
        (
            "Abre de 9 a. m. a 19 h y cierra a las 5:02 p. m.",
            "Abre de nueve de la mañana a diecinueve horas y cierra a las cinco y dos de la tarde.",
        ),
        (
            "Costó $0,55 y US$3 billones.",
            "Costó cincuenta y cinco centavos y tres billones de dólares.",
        ),
        (
            "En los 80s y los 90's hubo cambios.",
            "En los ochentas y los noventas hubo cambios.",
        ),
        (
            "La versión 3.8.10 y el resultado 2-1, el marcador 3:2.",
            "La versión tres punto ocho punto diez y el resultado dos a uno, el marcador tres a dos.",
        ),
        (
            "En el minuto 90+6 y 2 + 2.",
            "En el minuto noventa más seis y dos más dos.",
        ),
        (
            "Alcanzó 1.980,6 millones de dólares.",
            "Alcanzó mil novecientos ochenta coma seis millones de dólares.",
        ),
        ("Son las 1:05 y la 1.", "Son las una y cinco y la una."),
        (
            "Pagó 1.234,56 € por 2 libros.",
            "Pagó mil doscientos treinta y cuatro euros con cincuenta y seis por dos libros.",
        ),
        (
            "Son 860 000 personas y 5.002,132.",
            "Son ochocientas sesenta mil personas y cinco mil dos coma uno tres dos.",
        ),
        (
            "Cuesta $10,00, $0,1, 1,05 € y $1.000.000 pesos.",
            "Cuesta diez dólares, diez centavos, un euro con cinco céntimos y un millón de pesos.",
        ),
        (
            "Pagó 21 NIO, USD 2 y Q50, en el Q3.",
            "Pagó veintiún córdobas, dos dólares estadounidenses y cincuenta quetzales, en el Q tres.",
        ),
        (
            "Añade 1/2 taza, 2/3 de la harina, 1/16 y 5/6 partes.",
            "Añade media taza, dos tercios de la harina, un dieciseisavo y cinco sextas partes.",
        ),
        (
            "Recorrió 1/2 km, 1 1/2 m, -2 1/3 y 3/8\".",
            "Recorrió medio kilómetro, un metro y medio, menos dos y un tercio y tres octavos de pulgada.",
        ),
        (
            "Juegan el 15/06 y del 3/5 al 7/5, abierto 24/7.",
            "Juegan el quince de junio y del tres de mayo al siete de mayo, abierto veinticuatro siete.",
        ),
        (
            "1/1.000.000, 1/2000, 1/101 y la tesis 117/2004.",
            "un millonésimo, un dosmilésimo, uno sobre ciento uno y la tesis ciento diecisiete/dos mil cuatro.",
        ),
        (
            "Hizo 9,5 s a 120 kph y -8° c.",
            "Hizo nueve coma cinco segundos a ciento veinte kilómetros por hora y menos ocho grados centígrados.",
        ),
        (
            "Argentina ganó 2-0 y empató 1-1; vivió 10-17 años.",
            "Argentina ganó dos a cero y empató uno a uno; vivió diez-diecisiete años.",
        ),
        (
            "Viajó por Portugal -2015 a 2017-, con COVID -19 y GMT -4.",
            "Viajó por Portugal -dos mil quince a dos mil diecisiete-, con COVID -diecinueve y GMT menos cuatro.",
        ),
        (
            "Fue el 05 de mayo, detenido durante más de 10', gol (36' PT).",
            "Fue el cinco de mayo, detenido durante más de diez minutos, gol (treinta y seis minutos PT).",
        ),
        (
            "Para 400 y 500 entrevistas, 200 dias; en 1971 publicó, Arte número 1 (ESEA).",
            "Para cuatrocientas y quinientas entrevistas, doscientos dias; en mil novecientos setenta y uno publicó, Arte número uno (ESEA).",
        ),
        ("Mide 5'1\".", "Mide cinco pies y una pulgada."),
    ];

    let mut failures = Vec::new();
    for (input, expected) in cases {
        let got = norm_num(input);
        if got != expected {
            failures.push(format!(
                "input={input:?}\n  got:  {got:?}\n  want: {expected:?}"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} Spanish cases failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn spanish_full_normalization_extras() {
    let opts = NormalizeOptions::default();

    // ISO date, abbreviations, symbols, acronyms, Greek, web, Roman numerals
    let n1 = normalize_for_language(
        "El Sr. Gómez vive en la Av. 5 el 2025-10-14.",
        Language::Es,
        &opts,
    );
    assert_eq!(
        n1.text,
        "El señor Gómez vive en la avenida cinco el catorce de octubre de dos mil veinticinco."
    );
    // Verify provenance spans are valid UTF-8 boundaries in order.
    let mut prev_start = 0usize;
    for w in &n1.words {
        assert!(w.span.start >= prev_start);
        assert!(w.span.end <= "El Sr. Gómez vive en la Av. 5 el 2025-10-14.".len());
        prev_start = w.span.start;
    }

    assert_eq!(
        normalize_spanish("Usa PDF, GPS, HTML y USB.", &opts).text,
        "Usa pe de efe, ge pe ese, hache te eme ele y u ese be."
    );
    assert_eq!(
        normalize_spanish("α + β = γ", &opts).text,
        "alfa más beta igual a gamma"
    );
    assert_eq!(normalize_spanish("α+β", &opts).text, "alfa más beta");
    assert_eq!(
        normalize_spanish("Felipe VI, Isabel II y el siglo XXI.", &opts).text,
        "Felipe sexto, Isabel segunda y el siglo veintiuno."
    );
    assert_eq!(
        normalize_spanish("Escribe a ana@example.com ahora.", &opts).text,
        "Escribe a ana arroba example punto com ahora."
    );
    assert_eq!(
        normalize_spanish("Paga $19.50 hoy.", &opts).text,
        "Paga diecinueve dólares con cincuenta hoy."
    );
    assert_eq!(
        normalize_spanish("El 12 p. m. y las 12 a. m.", &opts).text,
        "El doce del mediodía y las doce de la noche."
    );
    assert_eq!(
        normalize_spanish("El pág. 10, núm. 3, EE. UU.", &opts).text,
        "El página diez, número tres, Estados Unidos."
    );
    assert_eq!(
        normalize_spanish("En el siglo xix.", &opts).text,
        "En el siglo diecinueve."
    );
    assert_eq!(
        normalize_spanish("10 mayo 1990 y 5 febrero.", &opts).text,
        "diez de mayo de mil novecientos noventa y cinco de febrero."
    );
    assert_eq!(
        normalize_spanish("12h02m y 3:02:32.", &opts).text,
        "doce horas dos minutos y tres horas dos minutos y treinta y dos segundos."
    );
    assert_eq!(
        normalize_spanish("Cuesta 12 €/kg.", &opts).text,
        "Cuesta doce euros por kilogramo."
    );
    assert_eq!(
        normalize_spanish("El 25% y 5‰.", &opts).text,
        "El veinticinco por ciento y cinco por mil."
    );
}

#[test]
fn spanish_and_script_sentence_splitting() {
    let es1 = "¿Cómo estás? ¡Muy bien!";
    let sp1 = split_sentences_for_language(es1, "es");
    let got1: Vec<&str> = sp1.iter().map(|s| s.slice(es1)).collect();
    assert_eq!(got1, vec!["¿Cómo estás?", "¡Muy bien!"]);
    assert_eq!(sp1[0].start, 0);
    assert_eq!(sp1[0].end, "¿Cómo estás?".len());

    let es2 = "Hola. ¿Qué tal?";
    let got2: Vec<&str> = split_sentences_for_language(es2, "es-MX")
        .iter()
        .map(|s| s.slice(es2))
        .collect();
    assert_eq!(got2, vec!["Hola.", "¿Qué tal?"]);

    let es3 =
        "El Sr. Pérez y la Dra. Ruiz viven en Av. Central, pág. 5, núm. 12. Siguiente oración.";
    let got3: Vec<&str> = split_sentences_for_language(es3, "es")
        .iter()
        .map(|s| s.slice(es3))
        .collect();
    assert_eq!(
        got3,
        vec![
            "El Sr. Pérez y la Dra. Ruiz viven en Av. Central, pág. 5, núm. 12.",
            "Siguiente oración."
        ]
    );

    let cases: &[(&str, &[&str])] = &[
        (
            "La cita con la Dra. Carmen Morales está confirmada para el 14 de octubre de 2026 a las 10:30 a. m. en la Av. Central, y la consulta cuesta 45,00 €.",
            &[
                "La cita con la Dra. Carmen Morales está confirmada para el 14 de octubre de 2026 a las 10:30 a. m. en la Av. Central, y la consulta cuesta 45,00 €.",
            ],
        ),
        (
            "Una fina capa de escarcha cubrió el jardín botánico poco después de las 5:15 a. m.",
            &["Una fina capa de escarcha cubrió el jardín botánico poco después de las 5:15 a. m."],
        ),
        (
            "Abre a las 5:15 a. m. La mayoría llega tarde.",
            &["Abre a las 5:15 a. m.", "La mayoría llega tarde."],
        ),
        (
            "Vivió en EE. UU. durante años.",
            &["Vivió en EE. UU. durante años."],
        ),
        (
            "Viajó a EE. UU. Allí trabajó.",
            &["Viajó a EE. UU.", "Allí trabajó."],
        ),
        (
            "En el 500 a. C. se fundó la ciudad.",
            &["En el 500 a. C. se fundó la ciudad."],
        ),
        (
            "En el 500 a. C. La ciudad nació.",
            &["En el 500 a. C.", "La ciudad nació."],
        ),
        (
            "Me gusta el mar. Es bonito.",
            &["Me gusta el mar.", "Es bonito."],
        ),
        ("No. Quiero ir.", &["No.", "Quiero ir."]),
        ("No. 5 es el elegido.", &["No. 5 es el elegido."]),
        (
            "Recorrimos 5 km. Luego descansamos.",
            &["Recorrimos 5 km.", "Luego descansamos."],
        ),
        ("Km. 12 de la carretera.", &["Km. 12 de la carretera."]),
        ("Se lo da. Luego se va.", &["Se lo da.", "Luego se va."]),
        ("Da. Ana llegó pronto.", &["Da. Ana llegó pronto."]),
        (
            "Cierra a las 16:00 hrs. en punto.",
            &["Cierra a las 16:00 hrs. en punto."],
        ),
        (
            "Cierra a las 16:00 hrs. Luego abre.",
            &["Cierra a las 16:00 hrs.", "Luego abre."],
        ),
    ];
    for &(input, expected) in cases {
        let got: Vec<&str> = split_sentences_for_language(input, "es")
            .iter()
            .map(|s| s.slice(input))
            .collect();
        assert_eq!(got.as_slice(), expected, "input={input:?}");
    }

    if let Some(corpus_path) = local_file("missions/languages/es_gate/corpus_clean.txt") {
        let corpus = std::fs::read_to_string(corpus_path).expect("read corpus_clean.txt");
        let lines: Vec<&str> = corpus.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 105);
        for (idx, line) in lines.iter().enumerate() {
            let sents = split_sentences_for_language(line, "es");
            assert_eq!(sents.len(), 1, "corpus line {} split unexpectedly", idx + 1);
        }
        let all = split_sentences_for_language(&corpus, "es");
        assert_eq!(all.len(), 105);
    }

    if let Some(samples_path) = local_file("missions/languages/es_gate/samples_clean.txt") {
        let samples = std::fs::read_to_string(samples_path).expect("read samples_clean.txt");
        let lines: Vec<&str> = samples.lines().filter(|l| !l.trim().is_empty()).collect();
        assert_eq!(lines.len(), 6);
        for (idx, line) in lines.iter().enumerate() {
            let expected = if idx == 1 { 2 } else { 1 };
            let sents = split_sentences_for_language(line, "es");
            assert_eq!(
                sents.len(),
                expected,
                "samples line {} split unexpectedly",
                idx + 1
            );
        }
        let all = split_sentences_for_language(&samples, "es");
        assert_eq!(all.len(), 7);
    }

    let zh = "你好。欢迎！再见？";
    let got_zh: Vec<&str> = split_sentences(zh).iter().map(|s| s.slice(zh)).collect();
    assert_eq!(got_zh, vec!["你好。", "欢迎！", "再见？"]);

    // CJK clause split in split.rs
    let clause = "第一部分内容，第二部分内容";
    let pair = split_text_once(clause).expect("expected CJK clause split");
    assert_eq!(pair.first.slice(clause), "第一部分内容，");
    assert_eq!(pair.second.slice(clause), "第二部分内容");
}

#[test]
fn neural_phonemizer_real_spanish_model() {
    let Some(model_path) = local_file("cache/phonemis-data/es/phonemizer_es.bin") else {
        return;
    };

    let ph = NeuralPhonemizer::load(Language::Es, &model_path).expect("load es g2p");
    assert_eq!(ph.language(), Language::Es);
    assert!(ph.memory_bytes() > 0);

    let opts = NormalizeOptions::default();
    let sample = "¿Cómo estás? Tengo 21 años y vivo en España.";
    let norm = normalize_spanish(sample, &opts);
    let out = ph.phonemize_normalized(&norm);
    assert!(!out.phonemes.is_empty());
    assert_eq!(out.unknown_symbols, 0, "unexpected unknown symbols");
    assert!(out.phonemes.starts_with('¿'));
    assert!(out.phonemes.contains('?'));
    assert!(out.phonemes.ends_with('.'));

    // Mixed English names/words use Spanish's own model without switching to English G2P.
    let mixed = ph.phonemize_str("Hola John Smith, buenos días.");
    assert!(!mixed.phonemes.is_empty());
    assert_eq!(mixed.unknown_symbols, 0);
    for w in &mixed.words {
        assert!(w.span.start <= w.span.end);
        assert!(w.span.end <= "Hola John Smith, buenos días.".len());
        assert!("Hola John Smith, buenos días.".is_char_boundary(w.span.start));
        assert!("Hola John Smith, buenos días.".is_char_boundary(w.span.end));
    }

    // Unknown non-Latin scripts must be counted rather than silently swallowed.
    let unk = ph.phonemize_str("Hola Привет.");
    assert!(unk.unknown_symbols > 0);

    // NFD decomposed Latin input must stay a single token and match NFC output.
    for (nfd, nfc) in [("cafe\u{0301}", "café"), ("man\u{0303}ana", "mañana")] {
        let got_nfd = ph.phonemize_str(nfd);
        let got_nfc = ph.phonemize_str(nfc);
        assert_eq!(got_nfd.unknown_symbols, 0);
        assert_eq!(got_nfc.unknown_symbols, 0);
        assert_eq!(got_nfd.phonemes, got_nfc.phonemes);
        assert_eq!(got_nfd.words.len(), 1);
        assert_eq!(got_nfd.words[0].span.start, 0);
        assert_eq!(got_nfd.words[0].span.end, nfd.len());
    }
    // normalize_for_language also composes common Latin NFD sequences for Spanish.
    let es_norm = normalize_for_language("cafe\u{0301}", Language::Es, &opts);
    assert_eq!(es_norm.text, "café");
}

#[test]
fn spanish_standalone_y_and_common_short_words() {
    for tag in [
        "fr", "fr-FR", "it", "it-IT", "pt", "pt-BR", "zh", "zh-CN", "hi", "hi-IN",
    ] {
        assert_eq!(
            Language::from_bcp47(tag),
            None,
            "unsupported language tag {tag:?} must return None"
        );
    }

    let Some(model_path) = local_file("cache/phonemis-data/es/phonemizer_es.bin") else {
        return;
    };

    let ph = NeuralPhonemizer::load(Language::Es, &model_path).expect("load es g2p");
    let opts = NormalizeOptions::default();

    // Standalone "y" (and uppercase / punctuated forms) must emit "ˈi", never "ɟ".
    for input in ["y", "Y", "(y)", "¿Y qué?"] {
        let out = ph.phonemize_str(input);
        assert_eq!(out.unknown_symbols, 0, "input={input:?}");
        let y_start = input.find(['y', 'Y']).expect("contains y");
        let y_word = out
            .words
            .iter()
            .find(|w| w.span.slice(input).eq_ignore_ascii_case("y"))
            .unwrap_or_else(|| panic!("missing 'y' word span for {input:?}"));
        assert_eq!(y_word.span.start, y_start, "input={input:?}");
        assert_eq!(y_word.span.end, y_start + 1, "input={input:?}");
        assert_eq!(y_word.phonemes, "ˈi", "input={input:?}");
        assert_ne!(y_word.phonemes, "ɟ", "input={input:?}");
    }

    // All 5 required contexts with exact source TextSpans.
    let contexts = [
        ("café y bollos", "y"),
        ("agua y aire", "y"),
        ("Y entonces llovió.", "Y"),
        ("32", "32"),
        ("la letra y", "y"),
    ];
    for (input, expected_source_slice) in contexts {
        let norm = normalize_spanish(input, &opts);
        let out = ph.phonemize_normalized(&norm);
        assert_eq!(out.unknown_symbols, 0, "input={input:?}");

        let y_norm_word = ph
            .phonemize_str(&norm.text)
            .words
            .into_iter()
            .find(|w| w.span.slice(&norm.text).eq_ignore_ascii_case("y"))
            .unwrap_or_else(|| panic!("missing normalized 'y' token for {input:?}"));
        assert_eq!(y_norm_word.phonemes, "ˈi", "input={input:?}");
        assert_ne!(y_norm_word.phonemes, "ɟ", "input={input:?}");

        let mapped_span = norm.source_span_for(y_norm_word.span.start, y_norm_word.span.end);
        let matched = out
            .words
            .iter()
            .find(|w| w.phonemes == "ˈi" && w.span == mapped_span)
            .unwrap_or_else(|| {
                panic!(
                    "missing 'ˈi' word matching mapped span {mapped_span:?} for {input:?}: {:?}",
                    out.words
                )
            });
        assert_eq!(
            matched.span.slice(input),
            expected_source_slice,
            "unexpected source span for {input:?}"
        );
    }

    // Words containing 'y' must keep their neural pronunciations (not "ˈi").
    for word in ["ya", "yo", "hay", "muy", "soy", "voy", "hoy", "rey", "ley"] {
        let out = ph.phonemize_str(word);
        assert_eq!(out.unknown_symbols, 0, "word={word:?}");
        assert_eq!(out.words.len(), 1, "word={word:?}");
        assert_ne!(
            out.words[0].phonemes, "ˈi",
            "override must not affect {word:?}"
        );
    }

    // Common short Spanish words must all produce vowel-bearing phonemes with 0 unknowns.
    // Includes Kokoro/Phonemis diphthong vowel symbols ('A', 'I', 'O', 'W', 'Y', e.g. 'ˈI' for "hay").
    let is_vowel = |c: char| {
        matches!(
            c,
            'a' | 'e'
                | 'i'
                | 'o'
                | 'u'
                | 'A'
                | 'I'
                | 'O'
                | 'W'
                | 'Y'
                | 'ɐ'
                | 'ə'
                | 'ɛ'
                | 'ɔ'
                | 'ɪ'
                | 'ʊ'
                | 'ɑ'
                | 'æ'
                | 'œ'
                | 'ø'
                | 'ɨ'
                | 'ɯ'
                | 'ɤ'
                | 'ʌ'
        )
    };
    for word in [
        "e", "o", "u", "a", "al", "el", "lo", "se", "si", "sí", "mi", "tu", "tú", "su", "ya",
        "hay", "muy", "soy", "voy",
    ] {
        let out = ph.phonemize_str(word);
        assert_eq!(out.unknown_symbols, 0, "word={word:?}");
        assert!(
            out.phonemes.chars().any(is_vowel),
            "expected vowel-bearing phoneme for {word:?}, got {:?}",
            out.phonemes
        );
    }
}

#[test]
fn spanish_pero_vs_perro_stay_distinct_tap_vs_trill() {
    let Some(model_path) = local_file("cache/phonemis-data/es/phonemizer_es.bin") else {
        return;
    };

    let ph = NeuralPhonemizer::load(Language::Es, &model_path).expect("load es g2p");
    let pero = ph.phonemize_str("pero");
    let perro = ph.phonemize_str("perro");
    assert_eq!(pero.unknown_symbols, 0);
    assert_eq!(perro.unknown_symbols, 0);
    assert!(
        pero.phonemes.contains('ɾ'),
        "expected tap 'ɾ' in 'pero', got {:?}",
        pero.phonemes
    );
    assert!(
        perro.phonemes.contains('r'),
        "expected trill 'r' in 'perro', got {:?}",
        perro.phonemes
    );
    assert_ne!(
        pero.phonemes, perro.phonemes,
        "pero and perro must not collapse to identical phonemes"
    );
}
