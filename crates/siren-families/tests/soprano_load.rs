//! Soprano package validation, tokenizer parity (403 cases), and damaged-file tests.

#![cfg(feature = "soprano")]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use siren_core::gguf::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC};
use siren_core::json::{JsonValue, parse_json_bytes};
use siren_core::package::load_package;
use siren_core::tokenizer_bpe::{BpeOptions, BpePreTokenizer, BpeTokenizer};
use siren_families::soprano::{
    SOPRANO_FIXED_SPEED, SOPRANO_SAMPLE_RATE, SOPRANO_SAMPLES_PER_STEP, SopranoAssets,
    VocosWeightMode, resolve_special_tokens,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "siren-soprano-load-{}-{}-{tag}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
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

fn find_scratch_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../.local/scratch/soprano",
        "../../../../../.local/scratch/soprano",
    ] {
        let candidate = manifest.join(rel);
        if candidate.join("Soprano-1.1-80M-Q8_0.gguf").is_file()
            && candidate.join("mmproj-Soprano-1.1-80M-F16.gguf").is_file()
        {
            return Some(candidate);
        }
    }
    None
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/soprano")
        .join(name)
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, val);
}

fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
    push_str(buf, key);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
    push_str(buf, key);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&val.to_le_bytes());
}

fn push_tensor_info(buf: &mut Vec<u8>, name: &str, dims: &[u64], dtype: u32, offset: u64) {
    push_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&dtype.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
}

fn pad_to_alignment(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn write_bytes(path: &Path, bytes: &[u8]) {
    let mut f = File::create(path).expect("create file");
    f.write_all(bytes).expect("write bytes");
}

fn build_minimal_backbone_bytes(
    arch: &str,
    embd_dims: &[u64],
    include_output_norm: bool,
    context_length: u32,
) -> Vec<u8> {
    let n_tensors: u64 = if include_output_norm { 2 } else { 1 };
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&n_tensors.to_le_bytes());
    buf.extend_from_slice(&10u64.to_le_bytes());

    push_kv_str(&mut buf, "general.architecture", arch);
    push_kv_u32(&mut buf, "qwen3.block_count", 1);
    push_kv_u32(&mut buf, "qwen3.context_length", context_length);
    push_kv_u32(&mut buf, "qwen3.embedding_length", 32);
    push_kv_u32(&mut buf, "qwen3.feed_forward_length", 64);
    push_kv_u32(&mut buf, "qwen3.attention.head_count", 2);
    push_kv_u32(&mut buf, "qwen3.attention.head_count_kv", 1);
    push_kv_u32(&mut buf, "qwen3.attention.key_length", 16);
    push_kv_u32(&mut buf, "qwen3.attention.value_length", 16);
    push_kv_f32(&mut buf, "qwen3.rope.freq_base", 10000.0);
    // Replace one kv slot count? No, add rms eps by updating header count below.
    let mut header = buf;
    // Patch n_kv from 10 to 11.
    header[16..24].copy_from_slice(&11u64.to_le_bytes());
    push_kv_f32(&mut header, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);

    let embd_elems = embd_dims.iter().product::<u64>();
    let embd_bytes = embd_elems * 4;
    push_tensor_info(&mut header, "token_embd.weight", embd_dims, 0, 0);
    let mut data_len = embd_bytes as usize;
    if include_output_norm {
        push_tensor_info(&mut header, "output_norm.weight", &[32], 0, embd_bytes);
        data_len += 32 * 4;
    }
    pad_to_alignment(&mut header, GGUF_DEFAULT_ALIGNMENT);
    header.resize(header.len() + data_len, 0);
    header
}

fn build_minimal_decoder_bytes(projector_type: &str) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    buf.extend_from_slice(&6u64.to_le_bytes());

    push_kv_str(&mut buf, "clip.gen.audio.projector_type", projector_type);
    push_kv_u32(&mut buf, "clip.gen.audio.projection_dim", 32);
    push_kv_u32(&mut buf, "clip.gen.audio.embedding_length", 32);
    push_kv_u32(&mut buf, "clip.gen.audio.feed_forward_length", 64);
    push_kv_u32(&mut buf, "clip.gen.audio.block_count", 1);
    push_kv_f32(
        &mut buf,
        "clip.gen.audio.attention.layer_norm_epsilon",
        1e-6,
    );

    let in_bytes = 32u64 * 32u64 * 4u64;
    let out_bytes = 32u64 * 18u64 * 4u64; // n_fft = 16
    push_tensor_info(&mut buf, "a.gen.wav.input.weight", &[32, 32], 0, 0);
    push_tensor_info(&mut buf, "a.gen.wav.output.weight", &[32, 18], 0, in_bytes);
    pad_to_alignment(&mut buf, GGUF_DEFAULT_ALIGNMENT);
    buf.resize(buf.len() + (in_bytes + out_bytes) as usize, 0);
    buf
}

#[test]
fn constants_match_soprano_spec() {
    assert_eq!(SOPRANO_SAMPLE_RATE, 32_000);
    assert_eq!(SOPRANO_SAMPLES_PER_STEP, 2_048);
    assert_eq!(SOPRANO_FIXED_SPEED, 1.0);
}

#[test]
fn damaged_files_and_metadata_return_errors() {
    let tmp = TempDirGuard::new("damaged");
    let valid_dec = tmp.path().join("valid_dec.gguf");
    write_bytes(&valid_dec, &build_minimal_decoder_bytes("soprano"));

    // 1. Truncated file
    let truncated = tmp.path().join("truncated.gguf");
    write_bytes(&truncated, b"GGUF\x03\x00");
    assert!(SopranoAssets::check_files(&truncated, &valid_dec).is_err());

    // 2. Bad magic
    let bad_magic = tmp.path().join("bad_magic.gguf");
    write_bytes(&bad_magic, b"NOPE1234567890123456789012345678");
    assert!(SopranoAssets::check_files(&bad_magic, &valid_dec).is_err());

    // 3. Wrong backbone architecture
    let wrong_arch = tmp.path().join("wrong_arch.gguf");
    write_bytes(
        &wrong_arch,
        &build_minimal_backbone_bytes("llama", &[32, 16], true, 32),
    );
    let err = SopranoAssets::check_files(&wrong_arch, &valid_dec).unwrap_err();
    assert!(err.message.contains("architecture"), "{}", err.message);

    // 4. Wrong tensor shape on token_embd.weight
    let bad_shape = tmp.path().join("bad_shape.gguf");
    write_bytes(
        &bad_shape,
        &build_minimal_backbone_bytes("qwen3", &[16, 16], true, 32),
    );
    let err = SopranoAssets::check_files(&bad_shape, &valid_dec).unwrap_err();
    assert!(err.message.contains("token_embd.weight"), "{}", err.message);

    // 5. Missing required tensor (output_norm.weight / tokenizer)
    let missing_tensor = tmp.path().join("missing_tensor.gguf");
    write_bytes(
        &missing_tensor,
        &build_minimal_backbone_bytes("qwen3", &[32, 16], false, 32),
    );
    assert!(SopranoAssets::check_files(&missing_tensor, &valid_dec).is_err());

    // 5b. Unbounded context_length rejected (OOM DoS guard)
    let huge_ctx = tmp.path().join("huge_ctx.gguf");
    write_bytes(
        &huge_ctx,
        &build_minimal_backbone_bytes("qwen3", &[32, 16], true, u32::MAX),
    );
    let err = SopranoAssets::check_files(&huge_ctx, &valid_dec).unwrap_err();
    assert!(err.message.contains("context_length"), "{}", err.message);

    // 6. Wrong decoder projector type
    let bad_dec = tmp.path().join("bad_dec.gguf");
    write_bytes(&bad_dec, &build_minimal_decoder_bytes("other_projector"));
    assert!(
        siren_families::soprano::SopranoDecoderConfig::from_gguf(
            &siren_core::gguf::GgufFile::open(&bad_dec).expect("open bad dec"),
            32
        )
        .is_err()
    );

    // 7. Missing [STOP] token rejected by resolve_special_tokens
    let tok_missing_stop = BpeTokenizer::from_parts(
        vec![
            "[UNK]".into(),
            "[TEXT]".into(),
            "[START]".into(),
            "a".into(),
        ],
        &[],
        BpePreTokenizer::LowercaseDigitWordPunct,
        BpeOptions {
            pre_tokenizer_name: Some("soprano".into()),
            ..BpeOptions::default()
        },
    )
    .expect("build tokenizer");
    let err = resolve_special_tokens(&tok_missing_stop).unwrap_err();
    assert!(err.message.contains("[STOP]"), "{}", err.message);

    // 8. Wrong pre-tokenizer name rejected
    let tok_wrong_pre = BpeTokenizer::from_parts(
        vec![
            "[UNK]".into(),
            "[TEXT]".into(),
            "[START]".into(),
            "[STOP]".into(),
        ],
        &[],
        BpePreTokenizer::LowercaseDigitWordPunct,
        BpeOptions {
            pre_tokenizer_name: Some("other".into()),
            ..BpeOptions::default()
        },
    )
    .expect("build tokenizer");
    let err = resolve_special_tokens(&tok_wrong_pre).unwrap_err();
    assert!(err.message.contains("pre-tokenizer"), "{}", err.message);
}

#[test]
fn real_model_package_and_403_tokenizer_cases() {
    let Some(scratch) = find_scratch_dir() else {
        eprintln!("skipping real_model_package_and_403_tokenizer_cases: scratch models missing");
        return;
    };
    let backbone_path = scratch.join("Soprano-1.1-80M-Q8_0.gguf");
    let decoder_path = scratch.join("mmproj-Soprano-1.1-80M-F16.gguf");

    // Verify models/soprano/siren.json + full SHA-256 package load + check_package + load_package.
    let tmp = TempDirGuard::new("pkg");
    let manifest_src = repo_root().join("models/soprano/siren.json");
    fs::copy(&manifest_src, tmp.path().join("siren.json")).expect("copy siren.json");
    let link_or_copy = |src: &Path, dst: &Path| {
        if fs::hard_link(src, dst).is_err() {
            fs::copy(src, dst).expect("copy model file");
        }
    };
    link_or_copy(
        &backbone_path,
        &tmp.path().join("Soprano-1.1-80M-Q8_0.gguf"),
    );
    link_or_copy(
        &decoder_path,
        &tmp.path().join("mmproj-Soprano-1.1-80M-F16.gguf"),
    );

    let pkg = load_package(tmp.path()).expect("load_package models/soprano/siren.json");
    assert_eq!(pkg.family, "soprano");
    assert_eq!(pkg.voices.len(), 1);
    assert_eq!(pkg.default_voice, "default");

    SopranoAssets::check_package(&pkg).expect("check_package");
    let assets = SopranoAssets::load_package(&pkg).expect("load_package assets");
    assert_eq!(assets.backbone_config.n_layers, 17);
    assert_eq!(assets.backbone_config.context_length, 1024);
    assert_eq!(assets.backbone_config.d_model, 512);
    assert_eq!(assets.backbone_config.n_ff, 2304);
    assert_eq!(assets.backbone_config.n_heads, 4);
    assert_eq!(assets.backbone_config.n_kv_heads, 1);
    assert_eq!(assets.backbone_config.head_dim, 128);
    assert_eq!(assets.backbone_config.vocab_size, 8192);
    assert_eq!(assets.decoder_config.dim, 768);
    assert_eq!(assets.decoder_config.ffn_dim, 2304);
    assert_eq!(assets.decoder_config.n_blocks, 8);
    assert_eq!(assets.decoder_config.n_fft, 2048);
    assert_eq!(assets.decoder_config.n_bins, 1025);
    assert_eq!(assets.special_tokens.unk_id, 0);
    assert_eq!(assets.special_tokens.text_id, 1);
    assert_eq!(assets.special_tokens.start_id, 2);
    assert_eq!(assets.special_tokens.stop_id, 3);
    assert_eq!(assets.vocos.blocks.len(), 8);
    assert_eq!(assets.vocos.weight_mode, VocosWeightMode::F16);
    // Soprano 1.1 80M GGUF stores untied token_embd.weight and output.weight.
    assert!(!assets.has_tied_output_proj());
    assert!(!std::ptr::eq(
        assets.output_proj(),
        assets.token_embd.as_weight_matrix()
    ));

    // Confirm F32 mode also loads cleanly.
    let assets_f32 =
        SopranoAssets::load_files_with_mode(&backbone_path, &decoder_path, VocosWeightMode::F32)
            .expect("load F32 mode");
    assert_eq!(assets_f32.vocos.weight_mode, VocosWeightMode::F32);

    // Verify 403 / 403 tokenizer cases match exactly.
    let cases_bytes = fs::read(fixture_path("tokenizer_cases.json")).expect("read tokenizer_cases");
    let root = parse_json_bytes(&cases_bytes).expect("parse tokenizer_cases");
    let cases = root
        .get("cases")
        .and_then(JsonValue::as_array)
        .expect("cases array");
    assert_eq!(cases.len(), 403);

    let mut matched = 0usize;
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
            .map(|v| v.as_i64().expect("tok int") as i32)
            .collect();
        let actual = assets.tokenizer.encode(text);
        assert_eq!(
            actual,
            expected,
            "tokenizer mismatch at case index {idx} (len {} vs {})",
            actual.len(),
            expected.len()
        );
        matched += 1;
    }
    println!("tokenizer parity: {matched}/{} exact matches", cases.len());
}
