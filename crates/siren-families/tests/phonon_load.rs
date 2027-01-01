#![cfg(feature = "phonon")]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use siren_core::error::SirenStatus;
use siren_core::gguf::GgufFile;
use siren_core::package::{Package, load_package};
use siren_families::phonon::PhononAssets;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "siren-phonon-load-{}-{}-{tag}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn find_publisher_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/phonon-model"),
        manifest.join("../../.local/scratch/phonon-model"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("model.q8.gguf").is_file())
}

fn find_mmproj() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
        manifest.join("../../.local/scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn link_or_copy(src: &Path, dst: &Path) {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    if fs::hard_link(src, dst).is_err() {
        fs::copy(src, dst).unwrap();
    }
}

fn write_file(path: &Path, data: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut f = File::create(path).unwrap();
    f.write_all(data).unwrap();
}

fn make_phonon_package_dir(src_dir: &Path, dst_dir: &Path) -> Package {
    let zeros_sha = "0".repeat(64);
    let files = [
        ("model", "model.q8.gguf"),
        ("config", "config.json"),
        ("tokenizer", "tokenizer.json"),
        ("voice.default", "default-voice.safetensors"),
        ("voice.easton", "voices/easton.safetensors"),
        ("voice.zoey", "voices/zoey.safetensors"),
        ("voice.maeve", "voices/maeve.safetensors"),
        ("voice.freya", "voices/freya.safetensors"),
    ];

    let mut file_entries = Vec::new();
    for (role, rel) in files {
        let src = src_dir.join(rel);
        let dst = dst_dir.join(rel);
        link_or_copy(&src, &dst);
        let size = fs::metadata(&src).unwrap().len();
        file_entries.push(format!(
            r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros_sha}"}}"#
        ));
    }

    let voices_json = r#"[
        {"id": "default", "name": "Default", "language": "en", "file": "voice.default"},
        {"id": "easton", "name": "Easton", "language": "en", "file": "voice.easton"},
        {"id": "zoey", "name": "Zoey", "language": "en", "file": "voice.zoey"},
        {"id": "maeve", "name": "Maeve", "language": "en", "file": "voice.maeve"},
        {"id": "freya", "name": "Freya", "language": "en", "file": "voice.freya"}
    ]"#;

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
            "voices": {voices_json}
        }}"#,
        file_entries.join(",")
    );
    write_file(&dst_dir.join("siren.json"), manifest.as_bytes());
    load_package(dst_dir).unwrap()
}

#[test]
fn load_publisher_model_and_verify_voices() {
    let Some(src_dir) = find_publisher_dir() else {
        eprintln!("[phonon_load] skipping real model test: publisher dir not found");
        return;
    };
    let tmp = TempDir::new("valid");
    let pkg = make_phonon_package_dir(&src_dir, &tmp.0);

    PhononAssets::check_package(&pkg).expect("check_package should succeed");
    let assets = PhononAssets::load_package(&pkg).expect("load_package should succeed");

    assert_eq!(assets.config.sample_rate, 24_000);
    assert_eq!(assets.config.d_model, 512);
    assert_eq!(assets.config.latent_dim, 32);
    assert_eq!(assets.backbone.n_layers(), 6);
    assert_eq!(assets.flow.n_blocks(), 6);
    assert_eq!(assets.mimi.transformer().n_layers(), 2);

    for vid in ["default", "easton", "zoey", "maeve", "freya"] {
        let v = assets
            .voices
            .get(vid)
            .unwrap_or_else(|| panic!("missing voice '{vid}'"));
        assert_eq!(v.n_frames, 125, "voice '{vid}' n_frames");
        assert_eq!(v.d_model, 512, "voice '{vid}' d_model");
        assert_eq!(v.data.len(), 125 * 512, "voice '{vid}' data len");
    }

    if let Some(mmproj_path) = find_mmproj() {
        let mm = GgufFile::open(&mmproj_path).unwrap();
        let ref_voice = mm.tensor_f32("voice.default").unwrap();
        let got_voice = &assets.voices["default"].data;
        assert_eq!(got_voice.len(), ref_voice.len());
        let max_err = got_voice
            .iter()
            .zip(ref_voice.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("[phonon_load] default voice projection vs split ref max_err={max_err:.3e}");
        assert!(
            max_err < 1e-5,
            "voice.default projection max_err {max_err} >= 1e-5"
        );
    }
}

fn build_safetensors_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + data.len());
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn rejects_damaged_config_tokenizer_model_and_voices() {
    let Some(src_dir) = find_publisher_dir() else {
        eprintln!("[phonon_load] skipping error tests: publisher dir not found");
        return;
    };

    // Helper that clones symlinked package then replaces one file with bad bytes.
    let replace_and_check = |tag: &str, role: &str, _rel: &str, bad_bytes: &[u8]| {
        let tmp = TempDir::new(tag);
        let zeros_sha = "0".repeat(64);
        let files = [
            ("model", "model.q8.gguf"),
            ("config", "config.json"),
            ("tokenizer", "tokenizer.json"),
            ("voice.default", "default-voice.safetensors"),
        ];
        let mut entries = Vec::new();
        for (r, p) in files {
            let dst = tmp.0.join(p);
            let size = if r == role {
                write_file(&dst, bad_bytes);
                bad_bytes.len() as u64
            } else {
                let src = src_dir.join(p);
                link_or_copy(&src, &dst);
                fs::metadata(&src).unwrap().len()
            };
            entries.push(format!(
                r#""{r}": {{"path": "{p}", "size": {size}, "sha256": "{zeros_sha}"}}"#
            ));
        }
        let manifest = format!(
            r#"{{
                "format": 1,
                "id": "phonon-bad",
                "family": "phonon",
                "name": "Phonon Bad",
                "license": "Apache-2.0",
                "languages": ["en"],
                "default_voice": "default",
                "files": {{{}}},
                "voices": [{{"id": "default", "name": "Default", "language": "en", "file": "voice.default"}}]
            }}"#,
            entries.join(",")
        );
        write_file(&tmp.0.join("siren.json"), manifest.as_bytes());
        let pkg = load_package(&tmp.0).unwrap();
        let err = PhononAssets::check_package(&pkg)
            .expect_err(&format!("{tag}: check_package must reject damaged file"));
        assert_eq!(err.status, SirenStatus::ModelInvalid, "{tag}: got {err}");
    };

    // Damaged config.json
    replace_and_check("bad_cfg_json", "config", "config.json", b"{not json");
    replace_and_check(
        "bad_cfg_arch",
        "config",
        "config.json",
        br#"{"architectures":["Wrong"],"model_type":"wrong"}"#,
    );
    let mut cfg_bad_ratios: String = fs::read_to_string(src_dir.join("config.json")).unwrap();
    cfg_bad_ratios = cfg_bad_ratios.replace("\"ratios\": [\n      6,", "\"ratios\": [\n      8,");
    replace_and_check(
        "bad_cfg_ratios",
        "config",
        "config.json",
        cfg_bad_ratios.as_bytes(),
    );
    let cfg_raw = fs::read_to_string(src_dir.join("config.json")).unwrap();
    let cfg_bad_ldim = cfg_raw.replace("\"ldim\": 32", "\"ldim\": 16");
    assert_ne!(cfg_bad_ldim, cfg_raw, "config.json must contain ldim: 32");
    replace_and_check(
        "bad_cfg_ldim",
        "config",
        "config.json",
        cfg_bad_ldim.as_bytes(),
    );
    let cfg_inf_eos = cfg_raw.replace("\"eos_threshold\": 4.0", "\"eos_threshold\": 1e100");
    assert_ne!(
        cfg_inf_eos, cfg_raw,
        "config.json must contain eos_threshold: 4.0"
    );
    replace_and_check(
        "bad_cfg_f32_overflow",
        "config",
        "config.json",
        cfg_inf_eos.as_bytes(),
    );

    // Wrong family must be rejected by both check_package and load_package.
    {
        let tmp = TempDir::new("wrong_family");
        let mut pkg = make_phonon_package_dir(&src_dir, &tmp.0);
        pkg.family = "other".to_owned();
        assert_eq!(
            PhononAssets::check_package(&pkg).err().unwrap().status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            PhononAssets::load_package(&pkg).err().unwrap().status,
            SirenStatus::ModelInvalid
        );
    }

    // Damaged tokenizer.json
    replace_and_check("bad_tok_json", "tokenizer", "tokenizer.json", b"{broken");

    // Truncated / corrupt model GGUF
    replace_and_check("bad_gguf_magic", "model", "model.q8.gguf", b"NOPE1234");
    let raw_model_head = fs::read(src_dir.join("model.q8.gguf")).unwrap();
    replace_and_check(
        "trunc_gguf",
        "model",
        "model.q8.gguf",
        &raw_model_head[..1024],
    );

    // Damaged / truncated / wrong-dtype / wrong-shape .safetensors voice
    replace_and_check(
        "bad_voice_short",
        "voice.default",
        "default-voice.safetensors",
        b"123",
    );
    let wrong_dtype = build_safetensors_bytes(
        r#"{"speaker_wavs":{"dtype":"F16","shape":[1,512,1],"data_offsets":[0,1024]}}"#,
        &vec![0u8; 1024],
    );
    replace_and_check(
        "bad_voice_dtype",
        "voice.default",
        "default-voice.safetensors",
        &wrong_dtype,
    );
    let wrong_shape = build_safetensors_bytes(
        r#"{"speaker_wavs":{"dtype":"F32","shape":[1,256,1],"data_offsets":[0,1024]}}"#,
        &vec![0u8; 1024],
    );
    replace_and_check(
        "bad_voice_shape",
        "voice.default",
        "default-voice.safetensors",
        &wrong_shape,
    );
    let missing_tensor = build_safetensors_bytes(
        r#"{"other":{"dtype":"F32","shape":[1,512,1],"data_offsets":[0,2048]}}"#,
        &vec![0u8; 2048],
    );
    replace_and_check(
        "bad_voice_missing_key",
        "voice.default",
        "default-voice.safetensors",
        &missing_tensor,
    );
    let trunc_voice = build_safetensors_bytes(
        r#"{"speaker_wavs":{"dtype":"F32","shape":[1,512,1],"data_offsets":[0,2048]}}"#,
        &[0u8; 100],
    );
    replace_and_check(
        "bad_voice_trunc",
        "voice.default",
        "default-voice.safetensors",
        &trunc_voice,
    );
}

#[test]
fn phonon_chunk_debug_omits_spoken_text() {
    use siren_families::phonon::{PhononChunk, PhononProgressState};

    let chunk = PhononChunk {
        text: "secret spoken phrase".to_owned(),
        tokens: vec![1234, 5678],
        retried_split: false,
    };
    let state = PhononProgressState {
        chunks: vec![chunk.clone()],
        chunk_idx: 0,
        generated_latents: Vec::new(),
        step_idx: 0,
        eos_step: None,
        frames_delivered_in_chunk: 0,
        emitted_first_group: false,
        unknown_pending: 0,
        samples_delivered: 0,
    };
    let chunk_dbg = format!("{chunk:?}");
    let state_dbg = format!("{state:?}");
    for dbg in [&chunk_dbg, &state_dbg] {
        assert!(!dbg.contains("secret"), "Debug leaked text: {dbg}");
        assert!(!dbg.contains("1234"), "Debug leaked token id: {dbg}");
        assert!(dbg.contains("text_len: 20"), "expected text_len in {dbg}");
        assert!(
            dbg.contains("tokens_len: 2"),
            "expected tokens_len in {dbg}"
        );
    }
}
