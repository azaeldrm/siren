// SPDX-License-Identifier: MIT

#![cfg(any(feature = "kokoro", feature = "phonon", feature = "soprano"))]

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use siren_core::json::{JsonValue, parse_json_bytes};
#[cfg(any(feature = "phonon", feature = "kokoro"))]
use siren_core::package::load_package;
#[cfg(feature = "phonon")]
use siren_core::sha256::sha256_file_hex;

const EXPECTED_KOKORO_EMBEDDED_VOICES: &[&str] = &[
    "af_alloy",
    "af_aoede",
    "af_bella",
    "af_heart",
    "af_jessica",
    "af_kore",
    "af_nicole",
    "af_nova",
    "af_river",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_echo",
    "am_eric",
    "am_fenrir",
    "am_liam",
    "am_michael",
    "am_onyx",
    "am_puck",
    "am_santa",
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_fable",
    "bm_george",
    "bm_lewis",
];

const EXPECTED_KOKORO_EXTERNAL_VOICES: &[&str] = &["ef_dora", "em_alex", "em_santa"];

const EXPECTED_PHONON_VOICES: &[&str] = &[
    "default",
    "easton",
    "zoey",
    "maeve",
    "freya",
    "brooklyn",
    "delia",
    "everly",
    "hadley",
    "harper",
    "juniper",
    "marlowe",
    "micah",
    "miles",
    "preston",
    "russell",
    "sterling",
    "trevor",
    "alfie",
    "bryony",
    "edwin",
    "elodie_rose",
    "hugh",
    "imogen",
    "lottie",
    "pippa",
    "reuben",
    "spencer",
    "teddy",
    "tilly",
    "toby",
    "azgorath",
    "captain_silas_blackwater",
    "fairy_godmother",
    "fennick_the_young_elf",
    "grub_the_ogre",
    "master_aldric",
    "morwenna_of_the_deep",
    "old_mortlake",
    "sir_bramwell",
    "the_snow_queen",
    "the_thing_under_the_stairs",
    "vyrmathrax_the_ancient",
];

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("resolve repo root")
}

fn read_json(path: &Path) -> JsonValue {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    parse_json_bytes(&bytes).unwrap_or_else(|e| panic!("parse {}: {}", path.display(), e.message))
}

fn is_ascii_slug(id: &str) -> bool {
    !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn is_sha256_lower_hex(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_pinned_hf_resolve_url(url: &str) -> bool {
    if !url.starts_with("https://huggingface.co/") {
        return false;
    }
    let Some((_, rest)) = url.split_once("/resolve/") else {
        return false;
    };
    let Some((rev, file)) = rest.split_once('/') else {
        return false;
    };
    rev.len() == 40
        && rev
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && !file.is_empty()
}

#[cfg(any(feature = "kokoro", feature = "phonon"))]
fn find_local_model_dir(name: &str) -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let worktree_rel = format!("../../../../scratch/{name}");
    let main_rel = format!("../../.local/scratch/{name}");
    [manifest.join(worktree_rel), manifest.join(main_rel)]
        .into_iter()
        .find(|p| p.join("siren.json").is_file())
}

#[test]
fn voices_manifests_and_catalog_are_consistent() {
    let root = repo_root();
    let kokoro_doc = read_json(&root.join("models/kokoro/siren.json"));
    let phonon_doc = read_json(&root.join("models/phonon/siren.json"));
    let catalog_doc = read_json(&root.join("models/catalog.json"));

    let catalog_models = catalog_doc
        .as_object()
        .and_then(|o| o.get("models"))
        .and_then(JsonValue::as_array)
        .expect("catalog models array");

    // --- Kokoro manifest + catalog checks (single multi-language `kokoro-82m` entry) ---
    let kokoro_obj = kokoro_doc.as_object().expect("kokoro manifest object");
    assert_eq!(
        kokoro_obj.get("id").and_then(JsonValue::as_str),
        Some("kokoro-82m"),
        "expected unified kokoro-82m manifest id"
    );
    let kokoro_languages: BTreeSet<&str> = kokoro_obj
        .get("languages")
        .and_then(JsonValue::as_array)
        .expect("kokoro languages array")
        .iter()
        .map(|v| v.as_str().expect("kokoro language string"))
        .collect();
    assert!(
        !kokoro_languages.is_empty(),
        "kokoro manifest languages must not be empty"
    );
    let kokoro_files = kokoro_obj
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("kokoro files object");
    let kokoro_voices = kokoro_obj
        .get("voices")
        .and_then(JsonValue::as_array)
        .expect("kokoro voices array");

    let catalog_kokoro = catalog_models
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|m| m.get("id").and_then(JsonValue::as_str) == Some("kokoro-82m"))
        .expect("kokoro-82m entry in catalog.json");
    assert_eq!(
        catalog_kokoro.get("published").and_then(JsonValue::as_bool),
        Some(true),
        "kokoro-82m must be published"
    );
    let catalog_kokoro_files = catalog_kokoro
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("catalog kokoro files object");

    let mut kokoro_embedded_ids = Vec::new();
    let mut kokoro_external_ids = Vec::new();
    let mut kokoro_seen = BTreeSet::new();
    for entry in kokoro_voices {
        let obj = entry.as_object().expect("kokoro voice object");
        let id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .expect("kokoro voice id");
        let name = obj
            .get("name")
            .and_then(JsonValue::as_str)
            .expect("kokoro voice name");
        let lang = obj
            .get("language")
            .and_then(JsonValue::as_str)
            .expect("kokoro voice language");
        assert!(!name.is_empty(), "empty name for Kokoro voice {id}");
        assert!(is_ascii_slug(id), "invalid Kokoro voice slug: {id}");
        assert!(kokoro_seen.insert(id), "duplicate Kokoro voice id: {id}");
        assert!(
            kokoro_languages.contains(lang),
            "Kokoro voice {id} language '{lang}' is not declared in manifest languages"
        );

        if let Some(role) = obj.get("file").and_then(JsonValue::as_str) {
            let m_file = kokoro_files
                .get(role)
                .and_then(JsonValue::as_object)
                .unwrap_or_else(|| panic!("missing role '{role}' in models/kokoro/siren.json"));
            let c_file = catalog_kokoro_files
                .get(role)
                .and_then(JsonValue::as_object)
                .unwrap_or_else(|| panic!("missing role '{role}' in models/catalog.json"));
            let m_path = m_file.get("path").and_then(JsonValue::as_str).unwrap();
            let c_path = c_file.get("path").and_then(JsonValue::as_str).unwrap();
            let m_size = m_file.get("size").and_then(JsonValue::as_u64).unwrap();
            let c_size = c_file.get("size").and_then(JsonValue::as_u64).unwrap();
            let m_sha = m_file.get("sha256").and_then(JsonValue::as_str).unwrap();
            let c_sha = c_file.get("sha256").and_then(JsonValue::as_str).unwrap();
            let c_url = c_file
                .get("url")
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| panic!("missing URL for '{role}' in catalog.json"));

            assert_eq!(m_path, c_path, "path mismatch for kokoro {role}");
            assert_eq!(m_size, c_size, "size mismatch for kokoro {role}");
            assert_eq!(
                m_size, 522_240,
                "expected 510x256 f32 voice table size for kokoro {role}"
            );
            assert_eq!(m_sha, c_sha, "sha256 mismatch for kokoro {role}");
            assert!(
                is_sha256_lower_hex(m_sha),
                "invalid sha256 for kokoro {role}"
            );
            assert!(
                is_pinned_hf_resolve_url(c_url),
                "unpinned or invalid URL for kokoro {role}: {c_url}"
            );
            kokoro_external_ids.push(id);
        } else {
            kokoro_embedded_ids.push(id);
        }
    }
    assert_eq!(
        kokoro_embedded_ids.as_slice(),
        EXPECTED_KOKORO_EMBEDDED_VOICES,
        "Kokoro embedded GGUF voice ID list changed"
    );
    for &expected_ext in EXPECTED_KOKORO_EXTERNAL_VOICES {
        assert!(
            kokoro_external_ids.contains(&expected_ext),
            "missing expected external Kokoro voice '{expected_ext}'"
        );
    }

    // --- Phonon manifest + catalog checks ---
    let phonon_obj = phonon_doc.as_object().expect("phonon manifest object");
    let phonon_files = phonon_obj
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("phonon files object");
    let phonon_voices = phonon_obj
        .get("voices")
        .and_then(JsonValue::as_array)
        .expect("phonon voices array");
    assert_eq!(
        phonon_voices.len(),
        43,
        "expected 43 Phonon voices (default + 42 English)"
    );

    let catalog_phonon = catalog_models
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|m| m.get("id").and_then(JsonValue::as_str) == Some("phonon-31m-en"))
        .expect("phonon-31m-en entry in catalog.json");
    let catalog_phonon_files = catalog_phonon
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("catalog phonon files object");

    let mut phonon_ids = Vec::with_capacity(phonon_voices.len());
    let mut phonon_seen = BTreeSet::new();
    let mut phonon_us = 0usize;
    let mut phonon_gb = 0usize;
    let mut phonon_chars = 0usize;
    for entry in phonon_voices {
        let obj = entry.as_object().expect("phonon voice object");
        let id = obj
            .get("id")
            .and_then(JsonValue::as_str)
            .expect("phonon voice id");
        let name = obj
            .get("name")
            .and_then(JsonValue::as_str)
            .expect("phonon voice name");
        let lang = obj
            .get("language")
            .and_then(JsonValue::as_str)
            .expect("phonon voice language");
        let role = obj
            .get("file")
            .and_then(JsonValue::as_str)
            .expect("phonon voice file role");
        assert!(!name.is_empty(), "empty name for Phonon voice {id}");
        assert!(is_ascii_slug(id), "invalid Phonon voice slug: {id}");
        assert!(phonon_seen.insert(id), "duplicate Phonon voice id: {id}");
        match lang {
            "en-US" => phonon_us += 1,
            "en-GB" => phonon_gb += 1,
            "en" => phonon_chars += 1,
            other => panic!("unexpected Phonon voice language for {id}: {other}"),
        }

        let m_file = phonon_files
            .get(role)
            .and_then(JsonValue::as_object)
            .unwrap_or_else(|| panic!("missing role '{role}' in models/phonon/siren.json"));
        let c_file = catalog_phonon_files
            .get(role)
            .and_then(JsonValue::as_object)
            .unwrap_or_else(|| panic!("missing role '{role}' in models/catalog.json"));

        let m_path = m_file.get("path").and_then(JsonValue::as_str).unwrap();
        let c_path = c_file.get("path").and_then(JsonValue::as_str).unwrap();
        let m_size = m_file.get("size").and_then(JsonValue::as_u64).unwrap();
        let c_size = c_file.get("size").and_then(JsonValue::as_u64).unwrap();
        let m_sha = m_file.get("sha256").and_then(JsonValue::as_str).unwrap();
        let c_sha = c_file.get("sha256").and_then(JsonValue::as_str).unwrap();
        let c_url = c_file
            .get("url")
            .and_then(JsonValue::as_str)
            .unwrap_or_else(|| panic!("missing URL for '{role}' in catalog.json"));

        assert_eq!(m_path, c_path, "path mismatch for {role}");
        assert_eq!(m_size, c_size, "size mismatch for {role}");
        assert!(m_size > 0, "zero size for {role}");
        assert_eq!(m_sha, c_sha, "sha256 mismatch for {role}");
        assert!(is_sha256_lower_hex(m_sha), "invalid sha256 for {role}");
        assert!(
            is_pinned_hf_resolve_url(c_url),
            "unpinned or invalid URL for {role}: {c_url}"
        );

        phonon_ids.push(id);
    }
    assert_eq!(phonon_us, 16, "expected default + 15 US Phonon voices");
    assert_eq!(phonon_gb, 15, "expected 15 UK Phonon voices");
    assert_eq!(phonon_chars, 12, "expected 12 character Phonon voices");
    assert_eq!(
        phonon_ids.as_slice(),
        EXPECTED_PHONON_VOICES,
        "Phonon voice ID list changed"
    );

    // --- Soprano manifest + catalog checks ---
    let soprano_doc = read_json(&root.join("models/soprano/siren.json"));
    let soprano_obj = soprano_doc.as_object().expect("soprano manifest object");
    let soprano_files = soprano_obj
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("soprano files object");
    let soprano_voices = soprano_obj
        .get("voices")
        .and_then(JsonValue::as_array)
        .expect("soprano voices array");
    assert_eq!(soprano_voices.len(), 1, "expected 1 Soprano voice");
    let soprano_voice = soprano_voices[0].as_object().expect("soprano voice object");
    assert_eq!(
        soprano_voice.get("id").and_then(JsonValue::as_str),
        Some("default")
    );
    assert_eq!(
        soprano_voice.get("language").and_then(JsonValue::as_str),
        Some("en-US")
    );

    let catalog_soprano = catalog_models
        .iter()
        .filter_map(JsonValue::as_object)
        .find(|m| m.get("id").and_then(JsonValue::as_str) == Some("soprano-1.1-80m"))
        .expect("soprano-1.1-80m entry in catalog.json");
    assert_eq!(
        catalog_soprano.get("family").and_then(JsonValue::as_str),
        Some("soprano")
    );
    assert_eq!(
        catalog_soprano
            .get("published")
            .and_then(JsonValue::as_bool),
        Some(true)
    );
    assert_eq!(
        catalog_soprano
            .get("default_voice")
            .and_then(JsonValue::as_str),
        Some("default")
    );
    let catalog_soprano_files = catalog_soprano
        .get("files")
        .and_then(JsonValue::as_object)
        .expect("catalog soprano files object");
    for role in ["backbone", "decoder"] {
        let m_file = soprano_files
            .get(role)
            .and_then(JsonValue::as_object)
            .unwrap_or_else(|| panic!("missing role '{role}' in models/soprano/siren.json"));
        let c_file = catalog_soprano_files
            .get(role)
            .and_then(JsonValue::as_object)
            .unwrap_or_else(|| panic!("missing role '{role}' in models/catalog.json"));
        let m_path = m_file.get("path").and_then(JsonValue::as_str).unwrap();
        let c_path = c_file.get("path").and_then(JsonValue::as_str).unwrap();
        let m_size = m_file.get("size").and_then(JsonValue::as_u64).unwrap();
        let c_size = c_file.get("size").and_then(JsonValue::as_u64).unwrap();
        let m_sha = m_file.get("sha256").and_then(JsonValue::as_str).unwrap();
        let c_sha = c_file.get("sha256").and_then(JsonValue::as_str).unwrap();
        let c_url = c_file
            .get("url")
            .and_then(JsonValue::as_str)
            .unwrap_or_else(|| panic!("missing URL for '{role}' in catalog.json"));

        assert_eq!(m_path, c_path, "path mismatch for soprano {role}");
        assert_eq!(m_size, c_size, "size mismatch for soprano {role}");
        assert!(m_size > 0, "zero size for soprano {role}");
        assert_eq!(m_sha, c_sha, "sha256 mismatch for soprano {role}");
        assert!(
            is_sha256_lower_hex(m_sha),
            "invalid sha256 for soprano {role}"
        );
        assert!(
            is_pinned_hf_resolve_url(c_url),
            "unpinned or invalid URL for soprano {role}: {c_url}"
        );
    }
}

#[cfg(feature = "phonon")]
#[test]
fn phonon_local_all_43_voices_verify_and_load() {
    use siren_families::phonon::PhononAssets;

    let Some(dir) = find_local_model_dir("phonon-model") else {
        eprintln!("skipping phonon_local_all_43_voices_verify_and_load: phonon-model not present");
        return;
    };
    if !dir.join("model.q8.gguf").is_file() {
        eprintln!("skipping phonon_local_all_43_voices_verify_and_load: model.q8.gguf not present");
        return;
    }
    let has_all_voices = dir.join("default-voice.safetensors").is_file()
        && EXPECTED_PHONON_VOICES
            .iter()
            .filter(|&&id| id != "default")
            .all(|id| dir.join(format!("voices/{id}.safetensors")).is_file());
    if !has_all_voices {
        eprintln!(
            "skipping phonon_local_all_43_voices_verify_and_load: not all 43 voice files present"
        );
        return;
    }

    let pkg = load_package(&dir).expect("load phonon package");
    assert_eq!(pkg.voices.len(), 43, "expected 43 voices in package");

    for voice in &pkg.voices {
        let role = voice.file_role.as_deref().expect("voice file role");
        let file = pkg.find_file(role).expect("voice file entry");
        let actual = sha256_file_hex(&file.resolved_path).expect("hash voice file");
        assert_eq!(
            actual, file.sha256,
            "sha256 mismatch for Phonon voice '{}'",
            voice.id
        );
    }

    let assets = PhononAssets::load_package(&pkg).expect("load PhononAssets");
    assert_eq!(assets.voices.len(), 43, "expected 43 loaded Phonon voices");
    for &id in EXPECTED_PHONON_VOICES {
        let emb = assets
            .voices
            .get(id)
            .unwrap_or_else(|| panic!("missing loaded Phonon voice '{id}'"));
        assert_eq!(emb.n_frames, 125, "unexpected n_frames for '{id}'");
        assert_eq!(emb.d_model, 512, "unexpected d_model for '{id}'");
        assert_eq!(
            emb.data.len(),
            125 * 512,
            "unexpected embedding length for '{id}'"
        );
        assert!(
            emb.data.iter().all(|v| v.is_finite()),
            "non-finite value in Phonon voice '{id}'"
        );
    }
    eprintln!("verified and loaded all 43 Phonon voices (125 x 512, finite)");
}

#[cfg(feature = "kokoro")]
#[test]
fn kokoro_local_all_28_voices_load() {
    use siren_families::kokoro::weights::{
        KOKORO_STYLE_FULL_DIM, KOKORO_STYLE_ROWS, KokoroWeights,
    };

    let Some(dir) = find_local_model_dir("kokoro-model") else {
        eprintln!("skipping kokoro_local_all_28_voices_load: kokoro-model not present");
        return;
    };
    let pkg = load_package(&dir).expect("load kokoro package");
    assert!(
        pkg.voices.len() >= EXPECTED_KOKORO_EMBEDDED_VOICES.len(),
        "expected at least {} voices in kokoro package, got {}",
        EXPECTED_KOKORO_EMBEDDED_VOICES.len(),
        pkg.voices.len()
    );

    let model_file = pkg.find_file("model").expect("kokoro model file entry");
    if !model_file.resolved_path.is_file() {
        eprintln!("skipping kokoro_local_all_28_voices_load: model gguf not present");
        return;
    }

    let weights = KokoroWeights::load(&model_file.resolved_path).expect("load KokoroWeights");
    assert_eq!(
        weights.assets.voices.len(),
        EXPECTED_KOKORO_EMBEDDED_VOICES.len(),
        "expected 28 embedded Kokoro GGUF voices"
    );
    let expected_len = KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM;
    for &id in EXPECTED_KOKORO_EMBEDDED_VOICES {
        let table = weights
            .assets
            .voices
            .get(id)
            .unwrap_or_else(|| panic!("missing loaded Kokoro voice '{id}'"));
        assert_eq!(
            table.len(),
            expected_len,
            "unexpected style table length for Kokoro voice '{id}'"
        );
        assert!(
            table.iter().all(|v| v.is_finite()),
            "non-finite value in Kokoro voice '{id}'"
        );
    }
    eprintln!(
        "loaded all 28 Kokoro voices ({KOKORO_STYLE_ROWS} x {KOKORO_STYLE_FULL_DIM}, finite)"
    );
}
