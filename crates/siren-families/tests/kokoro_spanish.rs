// SPDX-License-Identifier: MIT

#![cfg(feature = "kokoro")]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use siren_core::SirenStatus;
use siren_core::family::{
    AudioSink, Model, Route, RouteAbortSignal, RouteContext, Sentence, StepKind, Voice,
};
use siren_core::package::load_package;
use siren_core::phonemes::Language;
use siren_core::sentences::split_sentences_for_language;
use siren_core::sha256::sha256_hex;
use siren_core::wav::write_pcm16_wav;
use siren_families::kokoro::family::{KokoroTextFrontend, adapt_kokoro_phonemes, family};
use siren_families::kokoro::weights::{
    KOKORO_SAMPLE_RATE, KOKORO_STYLE_FULL_DIM, KOKORO_STYLE_ROWS, KOKORO_VOICE_BIN_BYTES,
    KokoroAssets, load_external_voice_bin, validate_external_voice_bin,
};

struct VecSink {
    pcm: Vec<i16>,
}

impl VecSink {
    fn new() -> Self {
        Self { pcm: Vec::new() }
    }
}

impl AudioSink for VecSink {
    fn emit(&mut self, samples: &[i16]) {
        self.pcm.extend_from_slice(samples);
    }
}

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "siren-kokoro-es-{}-{}-{nanos}",
            std::process::id(),
            tag
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_local_path(subpath: &str) -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for anc in manifest.ancestors() {
        let cand = anc.join(subpath);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn route_ctx(route: Route) -> RouteContext {
    RouteContext {
        route,
        threads: 4,
        call_timeout: Duration::from_secs(30),
        npu_wait_limit: Duration::ZERO,
        low_priority: false,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        abort_signal: Arc::new(RouteAbortSignal::default()),
        on_npu_waiting: None,
    }
}

fn synth_text(model: &mut dyn Model, text: &str, voice: &Voice) -> Result<Vec<i16>, SirenStatus> {
    let spans = split_sentences_for_language(text, &voice.language);
    let mut pcm = Vec::new();
    for (idx, span) in spans.iter().enumerate() {
        let sentence = Sentence {
            text: span.slice(text).to_string(),
            text_start: span.start,
            text_end: span.end,
            segment: idx as i32,
        };
        let mut speech = match model.start(&sentence, voice, 1.0) {
            Ok(s) => s,
            Err(e) => return Err(e.status),
        };
        let mut sink = VecSink::new();
        loop {
            match speech.next(&mut sink) {
                Ok(step) => {
                    if step.kind == StepKind::Done {
                        break;
                    }
                }
                Err(e) => return Err(e.status),
            }
        }
        pcm.extend_from_slice(&sink.pcm);
    }
    Ok(pcm)
}

#[test]
fn adapt_kokoro_phonemes_preserves_es_tap_and_normalizes_punct() {
    let input = "¿«peɾo» ¡peɾo! ʔ ʑ";
    assert_eq!(
        adapt_kokoro_phonemes(input, Language::Es),
        "“peɾo” peɾo! ʔ ʒ"
    );

    // English continues delegating to fix_kokoro_phonemes ('ɾ' -> 'T', 'ʔ' -> 't').
    assert_eq!(adapt_kokoro_phonemes("ˈbʌɾɚ ʔ", Language::EnUs), "ˈbʌTɚ t");
    assert_eq!(adapt_kokoro_phonemes("ˈbʌɾɚ ʔ", Language::EnGb), "ˈbʌTɚ t");
    assert_eq!(adapt_kokoro_phonemes("¿«peɾo»", Language::EnUs), "¿«peTo»");
}

#[test]
fn external_voice_bin_validation_and_loading() {
    let tmp = TempDirGuard::new("voice-bin");
    let count = KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM;
    assert_eq!(KOKORO_VOICE_BIN_BYTES, 522_240);
    assert_eq!(count, 130_560);

    // Valid voice file.
    let valid_path = tmp.path().join("valid.bin");
    let mut bytes = Vec::with_capacity(KOKORO_VOICE_BIN_BYTES);
    for i in 0..count {
        let val = (i as f32) * 0.0001 - 1.0;
        bytes.extend_from_slice(&val.to_le_bytes());
    }
    fs::write(&valid_path, &bytes).expect("write valid voice");
    validate_external_voice_bin(&valid_path).expect("valid voice validates");
    let loaded = load_external_voice_bin(&valid_path).expect("valid voice loads");
    assert_eq!(loaded.len(), count);
    assert_eq!(loaded[0], -1.0);
    assert!((loaded[1] - (-0.9999)).abs() < 1e-6);

    // insert_voice inserts and updates without duplicating voice_names.
    let mut assets = KokoroAssets {
        sample_rate: KOKORO_SAMPLE_RATE,
        default_voice: "ef_dora".to_string(),
        voice_names: Vec::new(),
        voices: HashMap::new(),
        vocab_map: HashMap::new(),
    };
    assets
        .insert_voice("ef_dora".to_string(), loaded.clone())
        .expect("insert");
    assets
        .insert_voice("ef_dora".to_string(), loaded)
        .expect("replace");
    assert_eq!(assets.voice_names, vec!["ef_dora".to_string()]);
    assert_eq!(assets.voices.len(), 1);
    assert_eq!(
        assets
            .insert_voice("bad".to_string(), vec![0.0; 10])
            .unwrap_err()
            .status,
        SirenStatus::ModelInvalid
    );

    // Wrong size (too short and too long).
    let short_path = tmp.path().join("short.bin");
    fs::write(&short_path, &bytes[..bytes.len() - 4]).expect("write short");
    assert_eq!(
        validate_external_voice_bin(&short_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );
    assert_eq!(
        load_external_voice_bin(&short_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );

    let long_path = tmp.path().join("long.bin");
    let mut long_bytes = bytes.clone();
    long_bytes.extend_from_slice(&0.0f32.to_le_bytes());
    fs::write(&long_path, &long_bytes).expect("write long");
    assert_eq!(
        validate_external_voice_bin(&long_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );

    // Non-finite floats at start and near end.
    let nan_path = tmp.path().join("nan.bin");
    let mut nan_bytes = bytes.clone();
    nan_bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&nan_path, &nan_bytes).expect("write nan");
    assert_eq!(
        validate_external_voice_bin(&nan_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );
    assert_eq!(
        load_external_voice_bin(&nan_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );

    let inf_path = tmp.path().join("inf.bin");
    let mut inf_bytes = bytes;
    let tail = inf_bytes.len() - 4;
    inf_bytes[tail..].copy_from_slice(&f32::INFINITY.to_le_bytes());
    fs::write(&inf_path, &inf_bytes).expect("write inf");
    assert_eq!(
        validate_external_voice_bin(&inf_path).unwrap_err().status,
        SirenStatus::ModelInvalid
    );

    // Directory path rejected as non-regular file.
    assert_eq!(
        validate_external_voice_bin(tmp.path()).unwrap_err().status,
        SirenStatus::ModelInvalid
    );
}

#[test]
fn spanish_only_package_loads_cpu_and_gpu_and_rejects_english() {
    let Some(dir) = find_local_path(".local/scratch/kokoro-es-only") else {
        eprintln!("skipping: .local/scratch/kokoro-es-only not found");
        return;
    };
    let pkg = load_package(&dir).expect("load kokoro-es-only package");
    let fam = family();
    fam.check(&pkg).expect("kokoro-es-only check passes");

    // Verify Spanish phonemizer preserves flap 'ɾ' in 'pero' and yields 0 unknown symbols.
    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load frontend");
    let (pero_ph, pero_unk) = frontend.phonemize_for_language("pero", "es").expect("pero");
    let (perro_ph, perro_unk) = frontend
        .phonemize_for_language("perro", "es")
        .expect("perro");
    assert_eq!(pero_unk, 0);
    assert_eq!(perro_unk, 0);
    assert!(
        pero_ph.contains('\u{027E}'),
        "expected tap 'ɾ' in Spanish 'pero', got {pero_ph:?}"
    );
    assert_ne!(pero_ph, perro_ph, "pero and perro must differ");

    let text = "¿Cómo estás? ¡Muy bien! El perro corre rápido pero el gato duerme.";
    let (_, text_unk) = frontend
        .phonemize_for_language(text, "es")
        .expect("es text");
    assert_eq!(text_unk, 0);

    // Unsupported languages must fail with INVALID_USE.
    for tag in [
        "fr", "fr-FR", "it", "it-IT", "pt", "pt-BR", "zh", "zh-CN", "hi", "hi-IN",
    ] {
        assert_eq!(
            frontend
                .phonemize_for_language("hola", tag)
                .unwrap_err()
                .status,
            SirenStatus::InvalidUse,
            "expected INVALID_USE for unsupported language {tag:?}"
        );
    }

    let en_voice = Voice {
        id: "af_heart".to_string(),
        name: "Heart".to_string(),
        language: "en-US".to_string(),
    };
    let fr_voice = Voice {
        id: "ff_siwis".to_string(),
        name: "Siwis".to_string(),
        language: "fr".to_string(),
    };

    for route in [Route::Cpu, Route::Gpu] {
        let mut model = match fam.open(&pkg, &route_ctx(route)) {
            Ok(m) => m,
            Err(e) if route == Route::Gpu => {
                eprintln!("skipping GPU in spanish-only test: {e}");
                continue;
            }
            Err(e) => panic!("open {route} failed: {e}"),
        };
        let info = model.info().clone();
        let voice_ids: Vec<&str> = info.voices.iter().map(|v| v.id.as_str()).collect();
        assert_eq!(voice_ids, vec!["ef_dora", "em_alex", "em_santa"]);
        assert_eq!(info.default_voice, "ef_dora");
        assert_eq!(model.speed_test_text(), "El zorro marrón salta rápido.");

        for id in ["ef_dora", "em_alex", "em_santa"] {
            let voice = info
                .find_voice(id)
                .unwrap_or_else(|| panic!("missing {id}"));
            let pcm = synth_text(model.as_mut(), text, voice)
                .unwrap_or_else(|s| panic!("{id} synth on {route} failed: {s:?}"));
            assert!(pcm.len() > 24_000, "{id} on {route} too short");
            assert!(pcm.iter().any(|&s| s != 0), "{id} on {route} silent");
        }

        assert_eq!(
            synth_text(model.as_mut(), "Hello world.", &en_voice).unwrap_err(),
            SirenStatus::InvalidUse
        );
        assert_eq!(
            synth_text(model.as_mut(), "Bonjour.", &fr_voice).unwrap_err(),
            SirenStatus::InvalidUse
        );
    }
}

#[test]
fn multilang_package_cpu_and_gpu_and_english_invariance() {
    let Some(dir) = find_local_path(".local/scratch/kokoro-multilang") else {
        eprintln!("skipping: .local/scratch/kokoro-multilang not found");
        return;
    };
    let pkg = load_package(&dir).expect("load kokoro-multilang package");
    let fam = family();
    fam.check(&pkg).expect("kokoro-multilang check passes");

    let frontend = KokoroTextFrontend::load_package(&pkg).expect("load multilang frontend");
    let mut cpu_model = fam
        .open(&pkg, &route_ctx(Route::Cpu))
        .expect("open kokoro-multilang CPU");
    let info = cpu_model.info().clone();
    for id in ["af_heart", "bf_emma", "ef_dora", "em_alex", "em_santa"] {
        assert!(info.find_voice(id).is_some(), "missing voice {id}");
    }
    assert_eq!(info.default_voice, "af_heart");
    assert_eq!(cpu_model.speed_test_text(), "The quick brown fox jumps.");

    // Spanish voices smoke on CPU with 0 unknown symbols.
    let es_text = "¿Cómo estás? Café y bollos. ¡Hola!";
    let (_, es_unk) = frontend
        .phonemize_for_language(es_text, "es")
        .expect("es phonemize");
    assert_eq!(es_unk, 0);
    for id in ["ef_dora", "em_alex", "em_santa"] {
        let voice = info.find_voice(id).unwrap().clone();
        let pcm = synth_text(cpu_model.as_mut(), es_text, &voice).expect("es synth");
        assert!(pcm.len() > 12_000 && pcm.iter().any(|&s| s != 0));
    }

    // English invariance proof against d6dcaed CPU baseline hashes.
    if let Some(sent_path) = find_local_path(".local/missions/languages/en_baseline/sentences.txt")
    {
        let sentences = fs::read_to_string(sent_path).expect("read sentences.txt");
        let expected = [
            (
                "af_heart",
                "624336491bc071031c28ca4edeb0881707a58ef9874197427e160b10414c1dd1",
            ),
            (
                "bf_emma",
                "1abb5d98e7c5e768a77952c9ac8f79bec087c9266c10708a7e116102b3ba769c",
            ),
        ];
        for (voice_id, want_sha) in expected {
            let voice = info.find_voice(voice_id).unwrap().clone();
            let pcm = synth_text(cpu_model.as_mut(), &sentences, &voice).expect("en synth");
            let wav = write_pcm16_wav(&pcm, info.sample_rate).expect("wav encode");
            let got_sha = sha256_hex(&wav);
            assert_eq!(got_sha, want_sha, "English CPU WAV mismatch for {voice_id}");
        }
    }

    // GPU smoke if Vulkan is available (all 3 Spanish voices + English voices).
    match fam.open(&pkg, &route_ctx(Route::Gpu)) {
        Ok(mut gpu_model) => {
            for (voice_id, text) in [
                ("af_heart", "Hello world."),
                ("bf_emma", "Good morning."),
                ("ef_dora", "¿Cómo estás?"),
                ("em_alex", "¡Muy bien!"),
                ("em_santa", "Café y bollos."),
            ] {
                let voice = info.find_voice(voice_id).unwrap().clone();
                let pcm = synth_text(gpu_model.as_mut(), text, &voice).expect("gpu synth");
                assert!(pcm.len() > 12_000 && pcm.iter().any(|&s| s != 0));
            }
        }
        Err(e) => {
            eprintln!("skipping GPU in multilang test: {e}");
        }
    }
}

#[test]
fn unsupported_language_voices_in_manifest_are_rejected() {
    let Some(dir) = find_local_path(".local/scratch/kokoro-es-only") else {
        eprintln!("skipping: .local/scratch/kokoro-es-only not found");
        return;
    };
    let fam = family();
    let gguf = dir.join("siren-kokoro-82m-f16.gguf");
    let es_g2p = dir.join("es/phonemizer_es.bin");
    let dora_bin = dir.join("voices/ef_dora.bin");
    let gguf_size = fs::metadata(&gguf).expect("stat gguf").len();
    let es_size = fs::metadata(&es_g2p).expect("stat es g2p").len();
    let dora_size = fs::metadata(&dora_bin).expect("stat dora").len();
    let gguf_sha = "e480ff35e94270b9abe215f6033724cb2b6636a4ddcb2071f56ea8e7dec3de52";
    let es_sha = "8dc68946e12c1a233ac9153fd369f6418b930a3d731587ff64dc789f44d75a52";
    let dora_sha = "f66ec66bd295acb18372e37008533a9a3228483ccd294e7538d5d9294ac9a532";

    let tmp = TempDirGuard::new("reject-unsupported-lang");
    let dst_gguf = tmp.path().join("siren-kokoro-82m-f16.gguf");
    let dst_es = tmp.path().join("es/phonemizer_es.bin");
    let dst_dora = tmp.path().join("voices/ef_dora.bin");
    fs::create_dir_all(dst_es.parent().expect("es parent")).expect("mkdir es");
    fs::create_dir_all(dst_dora.parent().expect("voices parent")).expect("mkdir voices");
    let stage_file = |src: &Path, dst: &Path| {
        if fs::hard_link(src, dst).is_err() {
            fs::copy(src, dst).expect("copy fixture");
        }
    };
    stage_file(&gguf, &dst_gguf);
    stage_file(&es_g2p, &dst_es);
    stage_file(&dora_bin, &dst_dora);

    for (lang, voice_id) in [
        ("fr", "ff_siwis"),
        ("it", "if_sara"),
        ("pt", "pf_dora"),
        ("zh", "zf_xiaobei"),
    ] {
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": "kokoro-82m-bad-{lang}",
  "family": "kokoro",
  "name": "Bad {lang}",
  "languages": ["{lang}"],
  "license": "Apache-2.0",
  "default_voice": "{voice_id}",
  "published": false,
  "files": {{
    "model": {{ "path": "siren-kokoro-82m-f16.gguf", "size": {gguf_size}, "sha256": "{gguf_sha}" }},
    "g2p.es": {{ "path": "es/phonemizer_es.bin", "size": {es_size}, "sha256": "{es_sha}" }},
    "voice.{voice_id}": {{ "path": "voices/ef_dora.bin", "size": {dora_size}, "sha256": "{dora_sha}" }}
  }},
  "voices": [
    {{ "id": "{voice_id}", "name": "Bad", "language": "{lang}", "file": "voice.{voice_id}" }}
  ]
}}"#
        );
        fs::write(tmp.path().join("siren.json"), manifest).expect("write manifest");
        let pkg = load_package(tmp.path()).expect("load bad pkg");
        assert_eq!(
            fam.check(&pkg).unwrap_err().status,
            SirenStatus::ModelInvalid,
            "expected ModelInvalid for package with only '{lang}' voice"
        );
        assert_eq!(
            fam.open(&pkg, &route_ctx(Route::Cpu))
                .err()
                .expect("open must fail")
                .status,
            SirenStatus::ModelInvalid,
            "expected ModelInvalid on open for package with only '{lang}' voice"
        );
    }
}
