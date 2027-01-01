#![cfg(feature = "kokoro")]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use siren_core::SirenStatus;
use siren_core::gguf::{GGUF_MAGIC, GgufFile};
use siren_families::kokoro::KokoroModel;
use siren_families::kokoro::weights::{
    KOKORO_CONTEXT_LEN, KOKORO_EMBD_DIM, KOKORO_FFN_DIM, KOKORO_N_HEADS, KOKORO_N_LAYERS,
    KOKORO_SAMPLE_RATE, KOKORO_VOCAB_SIZE, KokoroWeights, WeightBuf,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempGuard(PathBuf);

impl TempGuard {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "siren-kokoro-load-{}-{}-{tag}.gguf",
            std::process::id(),
            id
        ));
        let mut f = File::create(&path).expect("create temp gguf");
        f.write_all(bytes).expect("write temp gguf");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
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

fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
    push_str(buf, key);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, val);
}

fn push_kv_str_array(buf: &mut Vec<u8>, key: &str, items: &[&str]) {
    push_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for &item in items {
        push_str(buf, item);
    }
}

fn push_kv_i32_array(buf: &mut Vec<u8>, key: &str, items: &[i32]) {
    push_str(buf, key);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for &item in items {
        buf.extend_from_slice(&item.to_le_bytes());
    }
}

fn push_tensor_desc(buf: &mut Vec<u8>, name: &str, dims: &[u64], dtype: u32, offset: u64) {
    push_str(buf, name);
    buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        buf.extend_from_slice(&d.to_le_bytes());
    }
    buf.extend_from_slice(&dtype.to_le_bytes());
    buf.extend_from_slice(&offset.to_le_bytes());
}

fn build_minimal_kokoro_gguf(version: u32, tensors: &[(&str, &[u64])]) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&14u64.to_le_bytes());

    let tok_strings: Vec<String> = (0..KOKORO_VOCAB_SIZE)
        .map(|i| {
            if i == 0 {
                "<pad>".to_string()
            } else {
                "a".to_string()
            }
        })
        .collect();
    let tok_refs: Vec<&str> = tok_strings.iter().map(String::as_str).collect();
    let mut tok_types = vec![1i32; KOKORO_VOCAB_SIZE];
    tok_types[0] = 3;

    push_kv_u32(&mut buf, "siren.format_version", version);
    push_kv_str(&mut buf, "siren.family", "kokoro");
    push_kv_str(&mut buf, "general.architecture", "kokoro");
    push_kv_u32(&mut buf, "kokoro.block_count", KOKORO_N_LAYERS as u32);
    push_kv_u32(&mut buf, "kokoro.context_length", KOKORO_CONTEXT_LEN as u32);
    push_kv_u32(&mut buf, "kokoro.embedding_length", KOKORO_EMBD_DIM as u32);
    push_kv_u32(
        &mut buf,
        "kokoro.feed_forward_length",
        KOKORO_FFN_DIM as u32,
    );
    push_kv_u32(
        &mut buf,
        "kokoro.attention.head_count",
        KOKORO_N_HEADS as u32,
    );
    push_kv_f32(&mut buf, "kokoro.attention.layer_norm_epsilon", 1e-12);
    push_kv_u32(&mut buf, "kokoro.sample_rate", KOKORO_SAMPLE_RATE);
    push_kv_str(&mut buf, "kokoro.default_voice", "af_heart");
    push_kv_str_array(&mut buf, "kokoro.voices", &["af_heart"]);
    push_kv_str_array(&mut buf, "tokenizer.tokens", &tok_refs);
    push_kv_i32_array(&mut buf, "tokenizer.token_type", &tok_types);

    let mut offset = 0u64;
    let mut data_bytes = 0usize;
    for &(name, dims) in tensors {
        push_tensor_desc(&mut buf, name, dims, 0, offset);
        let elems: u64 = dims.iter().product();
        let nbytes = elems * 4;
        offset += nbytes;
        data_bytes += nbytes as usize;
    }

    let aligned = (buf.len() + 31) & !31;
    buf.resize(aligned + data_bytes, 0);
    buf
}

fn real_model_path() -> PathBuf {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
        "../../../../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf",
    ] {
        let p = manifest_dir.join(rel);
        if p.exists() {
            return p;
        }
    }
    manifest_dir.join("../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf")
}

#[test]
fn kokoro_load_rejects_cut_short() {
    let valid_header = build_minimal_kokoro_gguf(1, &[]);
    let cut = &valid_header[..valid_header.len() / 2];
    let guard = TempGuard::new("cut-short", cut);
    let err = KokoroModel::load(guard.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
}

#[test]
fn kokoro_load_rejects_wrong_version() {
    let mut bytes = build_minimal_kokoro_gguf(1, &[]);
    // Patch version field in KV payload: easiest to rebuild with GGUF v3 header + kv version 99.
    bytes.clear();
    bytes.extend_from_slice(&GGUF_MAGIC);
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    push_kv_u32(&mut bytes, "siren.format_version", 99);
    let guard = TempGuard::new("wrong-version", &bytes);
    let err = KokoroModel::load(guard.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    assert!(
        err.message.contains("format_version"),
        "unexpected error: {}",
        err.message
    );
}

#[test]
fn kokoro_load_rejects_missing_tensor() {
    let bytes = build_minimal_kokoro_gguf(1, &[]);
    let guard = TempGuard::new("missing-tensor", &bytes);
    let err = KokoroModel::load(guard.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    assert!(
        err.message.contains("missing tensor"),
        "unexpected error: {}",
        err.message
    );
}

#[test]
fn kokoro_load_rejects_wrong_shape() {
    let bytes = build_minimal_kokoro_gguf(1, &[("token_embd.weight", &[64, 178])]);
    let guard = TempGuard::new("wrong-shape", &bytes);
    let err = KokoroModel::load(guard.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    assert!(
        err.message.contains("shape"),
        "unexpected error: {}",
        err.message
    );
}

#[test]
fn kokoro_load_real_model() {
    let path = real_model_path();
    if !path.exists() {
        eprintln!(
            "skipping kokoro_load_real_model: {} not present",
            path.display()
        );
        return;
    }
    let model = KokoroModel::load(&path).expect("load real kokoro gguf");
    assert_eq!(model.sample_rate(), 24_000);
    assert_eq!(model.default_voice(), "af_heart");
    assert_eq!(model.voices().len(), 28);
    assert!(model.voices().iter().any(|v| v == "af_heart"));
    let (toks, unk) = model
        .tokenize_phonemes("həlˈO wˈɜɹld.")
        .expect("tokenize tiny");
    assert_eq!(unk, 0);
    assert_eq!(toks.len(), 15);
    assert_eq!(toks[0], 0);
    assert_eq!(*toks.last().unwrap(), 0);
}

#[test]
fn kokoro_load_rejects_bad_magic_and_truncated_real_header() {
    let bad_magic = TempGuard::new(
        "bad-magic",
        b"BADM\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    );
    let err = KokoroWeights::load(bad_magic.path())
        .err()
        .expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    let empty = TempGuard::new("empty", &[]);
    let err = KokoroWeights::load(empty.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    let path = real_model_path();
    if !path.exists() {
        return;
    }
    let mut f = File::open(&path).expect("open real model");
    let mut prefix = vec![0u8; 512 * 1024];
    use std::io::Read;
    f.read_exact(&mut prefix).expect("read prefix");
    let trunc = TempGuard::new("real-trunc-512k", &prefix);
    let err = KokoroWeights::load(trunc.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
}

#[test]
fn kokoro_load_rejects_truncated_tensor_payload() {
    // Declare a valid tensor whose payload is cut short by 1 byte.
    let mut bytes = build_minimal_kokoro_gguf(1, &[("token_embd.weight", &[768, 178])]);
    bytes.pop();
    let guard = TempGuard::new("trunc-payload", &bytes);
    let err = KokoroWeights::load(guard.path()).err().expect("must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
}

fn assert_weight_buf_bits_eq(a: &WeightBuf, b: &WeightBuf, label: &str) {
    match (a, b) {
        (WeightBuf::F16(va), WeightBuf::F16(vb)) => {
            assert_eq!(va, vb, "{label}: F16 payload mismatch");
        }
        (WeightBuf::F32(va), WeightBuf::F32(vb)) => {
            assert_eq!(va.len(), vb.len(), "{label}: F32 len mismatch");
            for (i, (x, y)) in va.iter().zip(vb.iter()).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: F32 bits mismatch");
            }
        }
        _ => panic!("{label}: WeightBuf variant mismatch"),
    }
}

fn assert_f32_bits_eq(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: len mismatch");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{label}[{i}]: bits mismatch");
    }
}

#[test]
fn kokoro_streaming_load_matches_mmap_bit_identically() {
    let path = real_model_path();
    if !path.exists() {
        eprintln!(
            "skipping kokoro_streaming_load_matches_mmap_bit_identically: {} not present",
            path.display()
        );
        return;
    }

    let streamed = KokoroWeights::load(&path).expect("stream load");
    let gguf = GgufFile::open(&path).expect("mmap open");
    let mapped = KokoroWeights::load_from_gguf(&gguf).expect("mmap load");
    drop(gguf);

    // Verify F16 GGUF tensors stay packed in WeightBuf::F16 (115.86 MiB saved),
    // while F32 GGUF tensors stay in WeightBuf::F32, and as_f32 matches to_f32_vec.
    assert!(matches!(
        streamed.text.cnn[0].conv.weight,
        WeightBuf::F16(_)
    ));
    assert!(matches!(
        streamed.decoder.decode[0].conv1.weight,
        WeightBuf::F16(_)
    ));
    assert!(matches!(
        streamed.decoder.generator.resblocks[2].convs1[2].weight,
        WeightBuf::F16(_)
    ));
    assert!(matches!(
        streamed.decoder.generator.conv_post.weight,
        WeightBuf::F16(_)
    ));
    assert!(matches!(streamed.bert.attn_q.weight, WeightBuf::F32(_)));
    assert!(matches!(
        streamed.decoder.generator.ups[0].weight,
        WeightBuf::F32(_)
    ));

    let mut scratch = Vec::new();
    let expanded = streamed.decoder.decode[0].conv1.weight.as_f32(&mut scratch);
    assert_f32_bits_eq(
        expanded,
        &streamed.decoder.decode[0].conv1.weight.to_f32_vec(),
        "decode.0.conv1.as_f32",
    );

    assert_eq!(streamed.assets.sample_rate, mapped.assets.sample_rate);
    assert_eq!(streamed.assets.default_voice, mapped.assets.default_voice);
    assert_eq!(streamed.assets.voice_names, mapped.assets.voice_names);
    assert_eq!(streamed.assets.vocab_map, mapped.assets.vocab_map);
    for name in &streamed.assets.voice_names {
        assert_f32_bits_eq(
            &streamed.assets.voices[name],
            &mapped.assets.voices[name],
            &format!("voice.{name}"),
        );
    }

    assert_f32_bits_eq(
        &streamed.bert.token_embd,
        &mapped.bert.token_embd,
        "bert.token_embd",
    );
    assert_f32_bits_eq(
        &streamed.bert.position_embd,
        &mapped.bert.position_embd,
        "bert.position_embd",
    );
    assert_weight_buf_bits_eq(
        &streamed.bert.attn_q.weight,
        &mapped.bert.attn_q.weight,
        "bert.attn_q",
    );
    assert_weight_buf_bits_eq(
        &streamed.bert.ffn_down.weight,
        &mapped.bert.ffn_down.weight,
        "bert.ffn_down",
    );
    assert_weight_buf_bits_eq(
        &streamed.text.cnn[0].conv.weight,
        &mapped.text.cnn[0].conv.weight,
        "text.cnn.0",
    );
    assert_weight_buf_bits_eq(
        &streamed.text.lstm.fwd.w_ih,
        &mapped.text.lstm.fwd.w_ih,
        "text.lstm.fwd.w_ih",
    );
    assert_weight_buf_bits_eq(
        &streamed.prosody.shared_lstm.bwd.w_hh,
        &mapped.prosody.shared_lstm.bwd.w_hh,
        "prosody.shared_lstm.bwd.w_hh",
    );
    assert_weight_buf_bits_eq(
        &streamed.f0n.f0_blocks[1].conv1.weight,
        &mapped.f0n.f0_blocks[1].conv1.weight,
        "f0n.f0_blocks.1.conv1",
    );
    assert_weight_buf_bits_eq(
        &streamed.f0n.f0_blocks[1].pool.as_ref().unwrap().weight,
        &mapped.f0n.f0_blocks[1].pool.as_ref().unwrap().weight,
        "f0n.f0_blocks.1.pool",
    );
    assert_weight_buf_bits_eq(
        &streamed.decoder.decode[0].conv1.weight,
        &mapped.decoder.decode[0].conv1.weight,
        "decoder.decode.0.conv1",
    );
    assert_weight_buf_bits_eq(
        &streamed.decoder.generator.ups[0].weight,
        &mapped.decoder.generator.ups[0].weight,
        "decoder.gen.ups.0",
    );
    assert_weight_buf_bits_eq(
        &streamed.decoder.generator.resblocks[2].convs1[2].weight,
        &mapped.decoder.generator.resblocks[2].convs1[2].weight,
        "decoder.gen.resblocks.2.convs1.2",
    );
    assert_weight_buf_bits_eq(
        &streamed.decoder.generator.conv_post.weight,
        &mapped.decoder.generator.conv_post.weight,
        "decoder.gen.conv_post",
    );
}
