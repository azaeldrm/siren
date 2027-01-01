use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use siren_core::gguf::quant::f16_to_f32;
use siren_core::gguf::{GgufFile, GgufMeta, GgufStream, GgufType, TensorInfo};
use siren_core::{SirenError, SirenResult};

pub const KOKORO_FORMAT_VERSION: u32 = 1;
pub const KOKORO_VOCAB_SIZE: usize = 178;
pub const KOKORO_TOKEN_TYPE_NORMAL: i32 = 1;
pub const KOKORO_CONTEXT_LEN: usize = 512;
pub const KOKORO_MAX_PHONEMES: usize = 510;
pub const KOKORO_STYLE_ROWS: usize = 510;
pub const KOKORO_STYLE_FULL_DIM: usize = 256;
pub const KOKORO_STYLE_DIM: usize = 128;
pub const KOKORO_VOICE_BIN_BYTES: usize = KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM * 4;
pub const KOKORO_TOK_EMBD_DIM: usize = 128;
pub const KOKORO_EMBD_DIM: usize = 768;
pub const KOKORO_FFN_DIM: usize = 2048;
pub const KOKORO_N_LAYERS: usize = 12;
pub const KOKORO_N_HEADS: usize = 12;
pub const KOKORO_HEAD_DIM: usize = 64;
pub const KOKORO_HIDDEN_DIM: usize = 512;
pub const KOKORO_DURATION_BINS: usize = 50;
pub const KOKORO_N_HARM: usize = 9;
pub const KOKORO_N_FFT: usize = 20;
pub const KOKORO_STFT_CHANNELS: usize = KOKORO_N_FFT + 2;
pub const KOKORO_HOP: usize = 5;
pub const KOKORO_UPS_TOTAL: usize = 300;
pub const KOKORO_SAMPLE_RATE: u32 = 24_000;
pub const KOKORO_MAX_FRAMES: usize = 1200;

pub const GEN_RESBLOCK_KERNELS: [usize; 3] = [3, 7, 11];
pub const GEN_RESBLOCK_DILATIONS: [usize; 3] = [1, 3, 5];

/// Compact weight storage keeping F16 GGUF weights packed until needed on CPU.
#[derive(Debug, Clone)]
pub enum WeightBuf {
    F32(Vec<f32>),
    F16(Vec<u16>),
}

impl Default for WeightBuf {
    fn default() -> Self {
        Self::F32(Vec::new())
    }
}

impl WeightBuf {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F16(v) => v.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns an `f32` view without copying for `F32` weights, or expands `F16`
    /// into `scratch` using bit-exact hardware `f16_slice_to_f32` (or scalar fallback).
    #[inline]
    pub fn as_f32<'a>(&'a self, scratch: &'a mut Vec<f32>) -> &'a [f32] {
        match self {
            Self::F32(v) => v.as_slice(),
            Self::F16(v) => {
                if super::family::cpu_fused_ops_enabled() {
                    siren_cpu::ops::f16_slice_to_f32(v, scratch);
                } else {
                    scratch.clear();
                    scratch.reserve(v.len());
                    scratch.extend(v.iter().map(|&h| f16_to_f32(h)));
                }
                scratch.as_slice()
            }
        }
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        match self {
            Self::F32(v) => v.clone(),
            Self::F16(v) => v.iter().map(|&h| f16_to_f32(h)).collect(),
        }
    }
}

pub struct LinearWeights {
    pub weight: WeightBuf,
    pub bias: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
}

pub struct LayerNormWeights {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

pub struct Conv1dWeights {
    pub weight: WeightBuf,
    pub bias: Option<Vec<f32>>,
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
}

pub struct ConvTranspose1dWeights {
    pub weight: WeightBuf,
    pub bias: Vec<f32>,
    pub c_in: usize,
    pub c_out: usize,
    pub kernel: usize,
}

pub struct LstmDirWeights {
    pub w_ih: WeightBuf,
    pub w_hh: WeightBuf,
    pub bias: Vec<f32>,
    pub input_size: usize,
    pub hidden_size: usize,
}

pub struct BiLstmWeights {
    pub fwd: LstmDirWeights,
    pub bwd: LstmDirWeights,
}

pub struct BertWeights {
    pub token_embd: Vec<f32>,
    pub position_embd: Vec<f32>,
    pub token_embd_norm: LayerNormWeights,
    pub token_embd_proj: LinearWeights,
    pub attn_q: LinearWeights,
    pub attn_k: LinearWeights,
    pub attn_v: LinearWeights,
    pub attn_output: LinearWeights,
    pub attn_output_norm: LayerNormWeights,
    pub ffn_up: LinearWeights,
    pub ffn_down: LinearWeights,
    pub layer_output_norm: LayerNormWeights,
    pub layer_norm_eps: f32,
}

pub struct TextCnnLayerWeights {
    pub conv: Conv1dWeights,
    pub norm: LayerNormWeights,
}

pub struct TextEncoderWeights {
    pub embedding: Vec<f32>,
    pub cnn: [TextCnnLayerWeights; 3],
    pub lstm: BiLstmWeights,
}

pub struct AdaLayerNormWeights {
    pub fc: LinearWeights,
}

pub struct AdaInWeights {
    pub fc: LinearWeights,
}

pub struct AdaInResBlkWeights {
    pub norm1: AdaInWeights,
    pub norm2: AdaInWeights,
    pub conv1: Conv1dWeights,
    pub conv2: Conv1dWeights,
    pub conv1x1: Option<Conv1dWeights>,
    pub pool: Option<ConvTranspose1dWeights>,
}

pub struct GenResBlockWeights {
    pub c: usize,
    pub kernel: usize,
    pub adain1: [AdaInWeights; 3],
    pub adain2: [AdaInWeights; 3],
    pub alpha1: [Vec<f32>; 3],
    pub alpha2: [Vec<f32>; 3],
    pub convs1: [Conv1dWeights; 3],
    pub convs2: [Conv1dWeights; 3],
}

pub struct ProsodyWeights {
    pub bert_enc: LinearWeights,
    pub dur_lstms: [BiLstmWeights; 3],
    pub dur_norms: [AdaLayerNormWeights; 3],
    pub pred_lstm: BiLstmWeights,
    pub duration_proj: LinearWeights,
    pub shared_lstm: BiLstmWeights,
}

pub struct F0NWeights {
    pub f0_blocks: [AdaInResBlkWeights; 3],
    pub f0_proj: Conv1dWeights,
    pub n_blocks: [AdaInResBlkWeights; 3],
    pub n_proj: Conv1dWeights,
}

pub struct GeneratorWeights {
    pub m_source_weight: Vec<f32>,
    pub m_source_bias: f32,
    pub ups: [ConvTranspose1dWeights; 2],
    pub noise_convs: [Conv1dWeights; 2],
    pub noise_res: [GenResBlockWeights; 2],
    pub resblocks: [GenResBlockWeights; 6],
    pub conv_post: Conv1dWeights,
}

pub struct DecoderWeights {
    pub f0_conv: Conv1dWeights,
    pub n_conv: Conv1dWeights,
    pub encode: AdaInResBlkWeights,
    pub asr_res: Conv1dWeights,
    pub decode: [AdaInResBlkWeights; 4],
    pub generator: GeneratorWeights,
}

pub struct KokoroAssets {
    pub sample_rate: u32,
    pub default_voice: String,
    pub voice_names: Vec<String>,
    pub voices: HashMap<String, Vec<f32>>,
    pub vocab_map: HashMap<char, i32>,
}

impl KokoroAssets {
    fn wrap_tokens(ids: &[i32], unknown: usize) -> SirenResult<(Vec<i32>, usize)> {
        if ids.is_empty() {
            return Err(SirenError::input("kokoro: no recognized phoneme tokens"));
        }
        if ids.len() > KOKORO_MAX_PHONEMES {
            return Err(SirenError::invalid_use(format!(
                "kokoro: {} phoneme tokens exceed limit {KOKORO_MAX_PHONEMES}",
                ids.len()
            )));
        }
        let mut tokens = Vec::with_capacity(ids.len() + 2);
        tokens.push(0);
        tokens.extend_from_slice(ids);
        tokens.push(0);
        Ok((tokens, unknown))
    }

    /// Tokenize raw phonemes into recognized token IDs (without `[0, ..., 0]` pads)
    /// plus the count of unrecognized symbols.
    pub fn tokenize_phonemes(&self, phonemes: &str) -> (Vec<i32>, usize) {
        let mut ids = Vec::new();
        let mut unknown = 0usize;
        for ch in phonemes.chars() {
            if let Some(&id) = self.vocab_map.get(&ch) {
                ids.push(id);
            } else {
                unknown += 1;
            }
        }
        (ids, unknown)
    }

    /// Tokenize raw phonemes and wrap them with `[0, ..., 0]` padding tokens.
    pub fn tokenize_with_pads(&self, phonemes: &str) -> SirenResult<(Vec<i32>, usize)> {
        let (ids, unknown) = self.tokenize_phonemes(phonemes);
        Self::wrap_tokens(&ids, unknown)
    }

    /// Counts recognized phoneme tokens without allocating a token buffer.
    pub fn recognized_count(&self, phonemes: &str) -> usize {
        phonemes
            .chars()
            .filter(|ch| self.vocab_map.contains_key(ch))
            .count()
    }

    /// Counts unrecognized phoneme symbols without allocating a token buffer.
    pub fn unknown_count(&self, phonemes: &str) -> usize {
        phonemes
            .chars()
            .filter(|ch| !self.vocab_map.contains_key(ch))
            .count()
    }

    /// Selects the 256-dim style vector row for `voice` and `phoneme_len`.
    pub fn select_style(&self, voice: &str, phoneme_len: usize) -> SirenResult<&[f32]> {
        if phoneme_len == 0 {
            return Err(SirenError::input("kokoro: empty phoneme length"));
        }
        let table = self
            .voices
            .get(voice)
            .ok_or_else(|| SirenError::invalid_use(format!("kokoro: unknown voice '{voice}'")))?;
        let row = (phoneme_len - 1).min(KOKORO_STYLE_ROWS - 1);
        let start = row * KOKORO_STYLE_FULL_DIM;
        Ok(&table[start..start + KOKORO_STYLE_FULL_DIM])
    }

    /// Inserts or replaces a full `[KOKORO_STYLE_ROWS, KOKORO_STYLE_FULL_DIM]` voice table.
    pub fn insert_voice(&mut self, id: String, table: Vec<f32>) -> SirenResult<()> {
        let expected = KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM;
        if table.len() != expected {
            return Err(SirenError::model_invalid(format!(
                "kokoro: voice '{id}' table has {} floats, expected {expected}",
                table.len()
            )));
        }
        if !self.voice_names.iter().any(|name| name == &id) {
            self.voice_names.push(id.clone());
        }
        self.voices.insert(id, table);
        Ok(())
    }
}

/// Validates an external Kokoro voice `.bin` file with bounded memory:
/// must be a regular file of exactly [`KOKORO_VOICE_BIN_BYTES`] bytes containing
/// only finite little-endian `f32` values.
pub fn validate_external_voice_bin(path: &Path) -> SirenResult<()> {
    let file = File::open(path).map_err(|e| {
        SirenError::model_invalid(format!(
            "kokoro: failed to open external voice '{}': {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        SirenError::model_invalid(format!(
            "kokoro: failed to stat external voice '{}': {e}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() != KOKORO_VOICE_BIN_BYTES as u64 {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' has {} bytes, expected {KOKORO_VOICE_BIN_BYTES}",
            path.display(),
            meta.len()
        )));
    }
    let mut reader = file.take(KOKORO_VOICE_BIN_BYTES as u64 + 1);
    let mut buf = [0u8; 16 * 1024];
    let mut rem = [0u8; 4];
    let mut rem_len = 0usize;
    let mut total = 0usize;
    loop {
        let n = reader.read(&mut buf).map_err(|e| {
            SirenError::model_invalid(format!(
                "kokoro: failed to read external voice '{}': {e}",
                path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n);
        if total > KOKORO_VOICE_BIN_BYTES {
            return Err(SirenError::model_invalid(format!(
                "kokoro: external voice '{}' exceeds {KOKORO_VOICE_BIN_BYTES} bytes",
                path.display()
            )));
        }
        let mut slice = &buf[..n];
        if rem_len > 0 {
            let need = (4 - rem_len).min(slice.len());
            rem[rem_len..rem_len + need].copy_from_slice(&slice[..need]);
            rem_len += need;
            slice = &slice[need..];
            if rem_len == 4 {
                let v = f32::from_le_bytes(rem);
                if !v.is_finite() {
                    return Err(SirenError::model_invalid(format!(
                        "kokoro: external voice '{}' contains non-finite float",
                        path.display()
                    )));
                }
                rem_len = 0;
            }
        }
        let (chunks, tail) = slice.as_chunks::<4>();
        for &c in chunks {
            let v = f32::from_le_bytes(c);
            if !v.is_finite() {
                return Err(SirenError::model_invalid(format!(
                    "kokoro: external voice '{}' contains non-finite float",
                    path.display()
                )));
            }
        }
        if !tail.is_empty() {
            rem[..tail.len()].copy_from_slice(tail);
            rem_len = tail.len();
        }
    }
    if total != KOKORO_VOICE_BIN_BYTES || rem_len != 0 {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' has {total} bytes, expected {KOKORO_VOICE_BIN_BYTES}",
            path.display()
        )));
    }
    Ok(())
}

/// Loads an external Kokoro voice `.bin` file containing
/// `KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM` little-endian finite `f32` values.
pub fn load_external_voice_bin(path: &Path) -> SirenResult<Vec<f32>> {
    let file = File::open(path).map_err(|e| {
        SirenError::model_invalid(format!(
            "kokoro: failed to open external voice '{}': {e}",
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|e| {
        SirenError::model_invalid(format!(
            "kokoro: failed to stat external voice '{}': {e}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() != KOKORO_VOICE_BIN_BYTES as u64 {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' has {} bytes, expected {KOKORO_VOICE_BIN_BYTES}",
            path.display(),
            meta.len()
        )));
    }
    let mut raw = Vec::with_capacity(KOKORO_VOICE_BIN_BYTES);
    file.take(KOKORO_VOICE_BIN_BYTES as u64 + 1)
        .read_to_end(&mut raw)
        .map_err(|e| {
            SirenError::model_invalid(format!(
                "kokoro: failed to read external voice '{}': {e}",
                path.display()
            ))
        })?;
    if raw.len() != KOKORO_VOICE_BIN_BYTES {
        return Err(SirenError::model_invalid(format!(
            "kokoro: external voice '{}' has {} bytes, expected {KOKORO_VOICE_BIN_BYTES}",
            path.display(),
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM);
    for &c in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(c);
        if !v.is_finite() {
            return Err(SirenError::model_invalid(format!(
                "kokoro: external voice '{}' contains non-finite float",
                path.display()
            )));
        }
        out.push(v);
    }
    Ok(out)
}

pub struct KokoroWeights {
    pub assets: KokoroAssets,
    pub bert: BertWeights,
    pub text: TextEncoderWeights,
    pub prosody: ProsodyWeights,
    pub f0n: F0NWeights,
    pub decoder: DecoderWeights,
}

impl KokoroWeights {
    pub fn load(path: &Path) -> SirenResult<Self> {
        let mut gguf = GgufStream::open(path)?;
        let weights = Self::load_from_stream(&mut gguf)?;
        gguf.shrink_scratch();
        Ok(weights)
    }

    pub fn load_from_stream(gguf: &mut GgufStream) -> SirenResult<Self> {
        let (layer_norm_eps, sample_rate, default_voice, voice_names, vocab_map) =
            validate_metadata(gguf)?;
        load_from_source(
            gguf,
            layer_norm_eps,
            sample_rate,
            default_voice,
            voice_names,
            vocab_map,
        )
    }

    /// Validates all Kokoro GGUF metadata and required tensor headers/shapes/dtypes
    /// without reading or unpacking weight data into memory.
    pub fn check_gguf(gguf: &GgufFile, required_voices: &[&str]) -> SirenResult<()> {
        let mut src = GgufFileSource(gguf);
        check_meta_and_headers(gguf, &mut src, required_voices)
    }

    /// Validates all Kokoro GGUF metadata and required tensor headers/shapes/dtypes
    /// from a streaming reader without reading or unpacking weight data into memory.
    pub fn check_stream(gguf: &GgufStream, required_voices: &[&str]) -> SirenResult<()> {
        let mut src = GgufStreamMeta(gguf);
        check_meta_and_headers(gguf, &mut src, required_voices)
    }

    pub fn load_from_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        let (layer_norm_eps, sample_rate, default_voice, voice_names, vocab_map) =
            validate_metadata(gguf)?;
        let mut src = GgufFileSource(gguf);
        load_from_source(
            &mut src,
            layer_norm_eps,
            sample_rate,
            default_voice,
            voice_names,
            vocab_map,
        )
    }
}

trait GgufTensorSource {
    fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo>;
    fn read_tensor_f32(&mut self, name: &str) -> SirenResult<Vec<f32>>;
    fn read_tensor_f16(&mut self, name: &str) -> SirenResult<Vec<u16>>;
}

struct GgufFileSource<'a>(&'a GgufFile);

impl GgufTensorSource for GgufFileSource<'_> {
    #[inline]
    fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo> {
        self.0
            .check_tensor_shape(name, expected_dims, expected_dtype)
    }

    fn read_tensor_f32(&mut self, name: &str) -> SirenResult<Vec<f32>> {
        self.0.tensor_f32(name)
    }

    fn read_tensor_f16(&mut self, name: &str) -> SirenResult<Vec<u16>> {
        self.0.tensor_f16(name)
    }
}

struct GgufStreamMeta<'a>(&'a GgufStream);

impl GgufTensorSource for GgufStreamMeta<'_> {
    #[inline]
    fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo> {
        self.0
            .check_tensor_shape(name, expected_dims, expected_dtype)
    }

    fn read_tensor_f32(&mut self, _name: &str) -> SirenResult<Vec<f32>> {
        Err(load_err(
            "internal: attempted to read tensor data during header check",
        ))
    }

    fn read_tensor_f16(&mut self, _name: &str) -> SirenResult<Vec<u16>> {
        Err(load_err(
            "internal: attempted to read tensor data during header check",
        ))
    }
}

fn check_meta_and_headers<S: GgufTensorSource>(
    gguf: &impl GgufMeta,
    src: &mut S,
    required_voices: &[&str],
) -> SirenResult<()> {
    let (layer_norm_eps, _sample_rate, default_voice, voice_names, _vocab_map) =
        validate_metadata(gguf)?;

    for &voice in required_voices {
        if !voice_names.iter().any(|v| v == voice) {
            return Err(load_err(format!(
                "required voice '{voice}' is missing from kokoro.voices metadata"
            )));
        }
    }
    if !voice_names.iter().any(|v| v == &default_voice) {
        return Err(load_err(format!(
            "default voice '{default_voice}' is missing from kokoro.voices metadata"
        )));
    }

    let _ = load_bert(src, layer_norm_eps, false)?;
    let _ = load_text(src, false)?;
    let _ = load_prosody(src, false)?;
    let _ = load_f0n(src, false)?;
    let _ = load_decoder(src, false)?;

    let mut voice_refs: Vec<&str> = Vec::with_capacity(required_voices.len() + 1);
    voice_refs.push(default_voice.as_str());
    for &v in required_voices {
        if v != default_voice.as_str() {
            voice_refs.push(v);
        }
    }
    let _ = load_voices(src, &voice_refs, &default_voice, false)?;
    Ok(())
}

impl GgufTensorSource for GgufStream {
    #[inline]
    fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo> {
        GgufStream::check_tensor_shape(self, name, expected_dims, expected_dtype)
    }

    fn read_tensor_f32(&mut self, name: &str) -> SirenResult<Vec<f32>> {
        GgufStream::read_tensor_f32(self, name)
    }

    fn read_tensor_f16(&mut self, name: &str) -> SirenResult<Vec<u16>> {
        GgufStream::read_tensor_f16(self, name)
    }
}

fn load_from_source<S: GgufTensorSource>(
    gguf: &mut S,
    layer_norm_eps: f32,
    sample_rate: u32,
    default_voice: String,
    voice_names: Vec<String>,
    vocab_map: HashMap<char, i32>,
) -> SirenResult<KokoroWeights> {
    let bert = load_bert(gguf, layer_norm_eps, true)?;
    let text = load_text(gguf, true)?;
    let prosody = load_prosody(gguf, true)?;
    let f0n = load_f0n(gguf, true)?;
    let decoder = load_decoder(gguf, true)?;
    let voice_refs: Vec<&str> = voice_names.iter().map(String::as_str).collect();
    let voices = load_voices(gguf, &voice_refs, &default_voice, true)?;

    Ok(KokoroWeights {
        assets: KokoroAssets {
            sample_rate,
            default_voice,
            voice_names,
            voices,
            vocab_map,
        },
        bert,
        text,
        prosody,
        f0n,
        decoder,
    })
}

fn load_err(msg: impl Into<String>) -> SirenError {
    SirenError::model_invalid(format!("kokoro: {}", msg.into()))
}

pub(crate) fn validate_metadata(
    gguf: &impl GgufMeta,
) -> SirenResult<(f32, u32, String, Vec<String>, HashMap<char, i32>)> {
    let format_version = gguf
        .kv_u32("siren.format_version")
        .map_err(|e| load_err(e.message))?;
    if format_version != KOKORO_FORMAT_VERSION {
        return Err(load_err(format!(
            "unsupported siren.format_version {format_version} (expected {KOKORO_FORMAT_VERSION})"
        )));
    }

    let family = gguf
        .kv_str("siren.family")
        .map_err(|e| load_err(e.message))?;
    if family != "kokoro" {
        return Err(load_err(format!(
            "unexpected siren.family '{family}' (expected 'kokoro')"
        )));
    }

    let arch = gguf
        .kv_str("general.architecture")
        .map_err(|e| load_err(e.message))?;
    if arch != "kokoro" {
        return Err(load_err(format!(
            "unexpected general.architecture '{arch}' (expected 'kokoro')"
        )));
    }

    check_u32_kv(gguf, "kokoro.block_count", KOKORO_N_LAYERS as u32)?;
    check_u32_kv(gguf, "kokoro.context_length", KOKORO_CONTEXT_LEN as u32)?;
    check_u32_kv(gguf, "kokoro.embedding_length", KOKORO_EMBD_DIM as u32)?;
    check_u32_kv(gguf, "kokoro.feed_forward_length", KOKORO_FFN_DIM as u32)?;
    check_u32_kv(gguf, "kokoro.attention.head_count", KOKORO_N_HEADS as u32)?;
    let sample_rate = check_u32_kv(gguf, "kokoro.sample_rate", KOKORO_SAMPLE_RATE)?;

    let eps = gguf
        .kv_f32("kokoro.attention.layer_norm_epsilon")
        .map_err(|e| load_err(e.message))?;
    if !eps.is_finite() || eps <= 0.0 {
        return Err(load_err(format!(
            "invalid kokoro.attention.layer_norm_epsilon: {eps}"
        )));
    }

    let tokens = gguf
        .kv_str_array("tokenizer.tokens")
        .map_err(|e| load_err(e.message))?;
    if tokens.len() != KOKORO_VOCAB_SIZE {
        return Err(load_err(format!(
            "tokenizer.tokens length {} != expected {KOKORO_VOCAB_SIZE}",
            tokens.len()
        )));
    }

    let token_types = gguf
        .kv_i32_array("tokenizer.token_type")
        .map_err(|e| load_err(e.message))?;
    if token_types.len() != KOKORO_VOCAB_SIZE {
        return Err(load_err(format!(
            "tokenizer.token_type length {} != expected {KOKORO_VOCAB_SIZE}",
            token_types.len()
        )));
    }

    let mut vocab_map = HashMap::new();
    for (id, (tok, &ty)) in tokens.iter().zip(token_types.iter()).enumerate() {
        if ty == KOKORO_TOKEN_TYPE_NORMAL {
            let mut chars = tok.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                vocab_map.insert(ch, id as i32);
            }
        }
    }

    let default_voice = gguf
        .kv_str("kokoro.default_voice")
        .map_err(|e| load_err(e.message))?
        .to_string();

    let voice_slice = gguf
        .kv_str_array("kokoro.voices")
        .map_err(|e| load_err(e.message))?;
    if voice_slice.is_empty() {
        return Err(load_err("kokoro.voices is empty"));
    }
    let voice_names: Vec<String> = voice_slice.to_vec();

    Ok((eps, sample_rate, default_voice, voice_names, vocab_map))
}

fn check_u32_kv(gguf: &impl GgufMeta, key: &str, expected: u32) -> SirenResult<u32> {
    let val = gguf.kv_u32(key).map_err(|e| load_err(e.message))?;
    if val != expected {
        return Err(load_err(format!(
            "kv '{key}' is {val}, expected {expected}"
        )));
    }
    Ok(val)
}

fn check_tensor_header<S: GgufTensorSource>(
    gguf: &S,
    name: &str,
    expected_dims: &[u64],
    f32_only: bool,
) -> SirenResult<GgufType> {
    let info = gguf
        .check_tensor_shape(name, expected_dims, f32_only.then_some(GgufType::F32))
        .map_err(|e| load_err(e.message))?;

    if !f32_only && info.dtype != GgufType::F32 && info.dtype != GgufType::F16 {
        return Err(load_err(format!(
            "tensor '{name}' has unsupported dtype {:?}",
            info.dtype
        )));
    }
    Ok(info.dtype)
}

fn read_tensor<S: GgufTensorSource>(
    gguf: &mut S,
    name: &str,
    expected_dims: &[u64],
    f32_only: bool,
    load_data: bool,
) -> SirenResult<Vec<f32>> {
    let _dtype = check_tensor_header(gguf, name, expected_dims, f32_only)?;
    if !load_data {
        return Ok(Vec::new());
    }

    let data = gguf
        .read_tensor_f32(name)
        .map_err(|e| load_err(e.message))?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err(load_err(format!(
            "tensor '{name}' contains non-finite values"
        )));
    }
    Ok(data)
}

fn read_tensor_buf<S: GgufTensorSource>(
    gguf: &mut S,
    name: &str,
    expected_dims: &[u64],
    f32_only: bool,
    load_data: bool,
) -> SirenResult<WeightBuf> {
    let dtype = check_tensor_header(gguf, name, expected_dims, f32_only)?;
    if !load_data {
        return Ok(WeightBuf::F32(Vec::new()));
    }

    if dtype == GgufType::F16 {
        let data = gguf
            .read_tensor_f16(name)
            .map_err(|e| load_err(e.message))?;
        // IEEE-754 binary16 values are Inf/NaN iff all 5 exponent bits (0x7C00) are set.
        if data.iter().any(|&h| (h & 0x7C00) == 0x7C00) {
            return Err(load_err(format!(
                "tensor '{name}' contains non-finite values"
            )));
        }
        return Ok(WeightBuf::F16(data));
    }

    let data = gguf
        .read_tensor_f32(name)
        .map_err(|e| load_err(e.message))?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err(load_err(format!(
            "tensor '{name}' contains non-finite values"
        )));
    }
    Ok(WeightBuf::F32(data))
}

fn read_linear<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    load_data: bool,
) -> SirenResult<LinearWeights> {
    let weight = read_tensor_buf(
        gguf,
        &format!("{prefix}.weight"),
        &[in_dim as u64, out_dim as u64],
        false,
        load_data,
    )?;
    let bias = read_tensor(
        gguf,
        &format!("{prefix}.bias"),
        &[out_dim as u64],
        false,
        load_data,
    )?;
    Ok(LinearWeights {
        weight,
        bias,
        in_dim,
        out_dim,
    })
}

fn read_layer_norm<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    dim: usize,
    load_data: bool,
) -> SirenResult<LayerNormWeights> {
    let weight = read_tensor(
        gguf,
        &format!("{prefix}.weight"),
        &[dim as u64],
        false,
        load_data,
    )?;
    let bias = read_tensor(
        gguf,
        &format!("{prefix}.bias"),
        &[dim as u64],
        false,
        load_data,
    )?;
    Ok(LayerNormWeights { weight, bias })
}

fn read_conv1d<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    has_bias: bool,
    load_data: bool,
) -> SirenResult<Conv1dWeights> {
    let weight = read_tensor_buf(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_in as u64, c_out as u64],
        false,
        load_data,
    )?;
    let bias = if has_bias {
        Some(read_tensor(
            gguf,
            &format!("{prefix}.bias"),
            &[c_out as u64],
            false,
            load_data,
        )?)
    } else {
        None
    };
    Ok(Conv1dWeights {
        weight,
        bias,
        c_in,
        c_out,
        kernel,
    })
}

fn read_conv_transpose1d<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    load_data: bool,
) -> SirenResult<ConvTranspose1dWeights> {
    let weight = read_tensor_buf(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_out as u64, c_in as u64],
        false,
        load_data,
    )?;
    let bias = read_tensor(
        gguf,
        &format!("{prefix}.bias"),
        &[c_out as u64],
        false,
        load_data,
    )?;
    Ok(ConvTranspose1dWeights {
        weight,
        bias,
        c_in,
        c_out,
        kernel,
    })
}

pub(crate) fn read_tensor_f32_checked_into(
    gguf: &mut GgufStream,
    name: &str,
    expected_dims: &[u64],
    f32_only: bool,
    out: &mut Vec<f32>,
) -> SirenResult<()> {
    let _dtype = check_tensor_header(gguf, name, expected_dims, f32_only)?;
    gguf.read_tensor_f32_into(name, out)
        .map_err(|e| load_err(e.message))?;
    if out.iter().any(|v| !v.is_finite()) {
        return Err(load_err(format!(
            "tensor '{name}' contains non-finite values"
        )));
    }
    Ok(())
}

pub(crate) fn read_tensor_f32_checked(
    gguf: &mut GgufStream,
    name: &str,
    expected_dims: &[u64],
    f32_only: bool,
) -> SirenResult<Vec<f32>> {
    let mut out = Vec::new();
    read_tensor_f32_checked_into(gguf, name, expected_dims, f32_only, &mut out)?;
    Ok(out)
}

pub(crate) fn read_linear_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
) -> SirenResult<LinearWeights> {
    read_linear(gguf, prefix, in_dim, out_dim, true)
}

pub(crate) fn read_layer_norm_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    dim: usize,
) -> SirenResult<LayerNormWeights> {
    read_layer_norm(gguf, prefix, dim, true)
}

pub(crate) fn read_conv1d_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    has_bias: bool,
) -> SirenResult<Conv1dWeights> {
    read_conv1d(gguf, prefix, c_in, c_out, kernel, has_bias, true)
}

pub(crate) fn read_depthwise_pool_into(
    gguf: &mut GgufStream,
    prefix: &str,
    channels: usize,
    raw_scratch: &mut Vec<f32>,
    w_out: &mut Vec<f32>,
    bias_out: &mut Vec<f32>,
) -> SirenResult<()> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[channels as u64, 3],
        false,
        raw_scratch,
    )?;
    transpose_depthwise_pool(raw_scratch, channels, w_out);
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.bias"),
        &[channels as u64],
        false,
        bias_out,
    )
}

pub(crate) fn read_m_source_stream(
    gguf: &mut GgufStream,
    prefix: &str,
) -> SirenResult<(Vec<f32>, f32)> {
    let weight = read_tensor_f32_checked(
        gguf,
        &format!("{prefix}.m_source.l_linear.weight"),
        &[KOKORO_N_HARM as u64, 1],
        false,
    )?;
    let bias = read_tensor_f32_checked(
        gguf,
        &format!("{prefix}.m_source.l_linear.bias"),
        &[1],
        false,
    )?;
    Ok((weight, bias[0]))
}

pub(crate) fn load_voices_stream(
    gguf: &mut GgufStream,
    voice_names: &[&str],
    default_voice: &str,
) -> SirenResult<HashMap<String, Vec<f32>>> {
    load_voices(gguf, voice_names, default_voice, true)
}

fn transpose_depthwise_pool(raw: &[f32], channels: usize, out: &mut Vec<f32>) {
    out.clear();
    out.resize(channels * 3, 0.0f32);
    for c in 0..channels {
        out[c * 3] = raw[c];
        out[c * 3 + 1] = raw[channels + c];
        out[c * 3 + 2] = raw[2 * channels + c];
    }
}

fn read_depthwise_pool<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    channels: usize,
    load_data: bool,
) -> SirenResult<ConvTranspose1dWeights> {
    // GGUF dims `[C, 3]` store `[3, C]` row-major where tap k occupies `[k*C..(k+1)*C]`.
    // Transpose to `[C, 3]` so `conv_transpose1d_f32` can use its depthwise k3_s2_p1_d1 kernel.
    let raw = read_tensor(
        gguf,
        &format!("{prefix}.weight"),
        &[channels as u64, 3],
        false,
        load_data,
    )?;
    let weight = if load_data {
        let mut w = Vec::new();
        transpose_depthwise_pool(&raw, channels, &mut w);
        WeightBuf::F32(w)
    } else {
        WeightBuf::F32(Vec::new())
    };
    let bias = read_tensor(
        gguf,
        &format!("{prefix}.bias"),
        &[channels as u64],
        false,
        load_data,
    )?;
    Ok(ConvTranspose1dWeights {
        weight,
        bias,
        c_in: channels,
        c_out: channels,
        kernel: 3,
    })
}

fn read_bilstm<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
    load_data: bool,
) -> SirenResult<BiLstmWeights> {
    let gate_dim = 4 * hidden_size;
    let fwd = LstmDirWeights {
        w_ih: read_tensor_buf(
            gguf,
            &format!("{prefix}.weight_ih_l0"),
            &[input_size as u64, gate_dim as u64],
            false,
            load_data,
        )?,
        w_hh: read_tensor_buf(
            gguf,
            &format!("{prefix}.weight_hh_l0"),
            &[hidden_size as u64, gate_dim as u64],
            false,
            load_data,
        )?,
        bias: read_tensor(
            gguf,
            &format!("{prefix}.bias_l0"),
            &[gate_dim as u64],
            false,
            load_data,
        )?,
        input_size,
        hidden_size,
    };
    let bwd = LstmDirWeights {
        w_ih: read_tensor_buf(
            gguf,
            &format!("{prefix}.weight_ih_l0_reverse"),
            &[input_size as u64, gate_dim as u64],
            false,
            load_data,
        )?,
        w_hh: read_tensor_buf(
            gguf,
            &format!("{prefix}.weight_hh_l0_reverse"),
            &[hidden_size as u64, gate_dim as u64],
            false,
            load_data,
        )?,
        bias: read_tensor(
            gguf,
            &format!("{prefix}.bias_l0_reverse"),
            &[gate_dim as u64],
            false,
            load_data,
        )?,
        input_size,
        hidden_size,
    };
    Ok(BiLstmWeights { fwd, bwd })
}

fn read_adain<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    channels: usize,
    load_data: bool,
) -> SirenResult<AdaInWeights> {
    Ok(AdaInWeights {
        fc: read_linear(
            gguf,
            &format!("{prefix}.fc"),
            KOKORO_STYLE_DIM,
            channels * 2,
            load_data,
        )?,
    })
}

fn read_adain_resblk<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    has_conv1x1: bool,
    upsample: bool,
    load_data: bool,
) -> SirenResult<AdaInResBlkWeights> {
    let norm1 = read_adain(gguf, &format!("{prefix}.norm1"), c_in, load_data)?;
    let norm2 = read_adain(gguf, &format!("{prefix}.norm2"), c_out, load_data)?;
    let conv1 = read_conv1d(
        gguf,
        &format!("{prefix}.conv1"),
        c_in,
        c_out,
        3,
        true,
        load_data,
    )?;
    let conv2 = read_conv1d(
        gguf,
        &format!("{prefix}.conv2"),
        c_out,
        c_out,
        3,
        true,
        load_data,
    )?;
    let conv1x1 = if has_conv1x1 {
        Some(read_conv1d(
            gguf,
            &format!("{prefix}.conv1x1"),
            c_in,
            c_out,
            1,
            false,
            load_data,
        )?)
    } else {
        None
    };
    let pool = if upsample {
        Some(read_depthwise_pool(
            gguf,
            &format!("{prefix}.pool"),
            c_in,
            load_data,
        )?)
    } else {
        None
    };
    Ok(AdaInResBlkWeights {
        norm1,
        norm2,
        conv1,
        conv2,
        conv1x1,
        pool,
    })
}

fn read_gen_resblock<S: GgufTensorSource>(
    gguf: &mut S,
    prefix: &str,
    c: usize,
    kernel: usize,
    load_data: bool,
) -> SirenResult<GenResBlockWeights> {
    let adain1 = [
        read_adain(gguf, &format!("{prefix}.adain1.0"), c, load_data)?,
        read_adain(gguf, &format!("{prefix}.adain1.1"), c, load_data)?,
        read_adain(gguf, &format!("{prefix}.adain1.2"), c, load_data)?,
    ];
    let adain2 = [
        read_adain(gguf, &format!("{prefix}.adain2.0"), c, load_data)?,
        read_adain(gguf, &format!("{prefix}.adain2.1"), c, load_data)?,
        read_adain(gguf, &format!("{prefix}.adain2.2"), c, load_data)?,
    ];
    let alpha1 = [
        read_tensor(
            gguf,
            &format!("{prefix}.alpha1.0"),
            &[c as u64],
            false,
            load_data,
        )?,
        read_tensor(
            gguf,
            &format!("{prefix}.alpha1.1"),
            &[c as u64],
            false,
            load_data,
        )?,
        read_tensor(
            gguf,
            &format!("{prefix}.alpha1.2"),
            &[c as u64],
            false,
            load_data,
        )?,
    ];
    let alpha2 = [
        read_tensor(
            gguf,
            &format!("{prefix}.alpha2.0"),
            &[c as u64],
            false,
            load_data,
        )?,
        read_tensor(
            gguf,
            &format!("{prefix}.alpha2.1"),
            &[c as u64],
            false,
            load_data,
        )?,
        read_tensor(
            gguf,
            &format!("{prefix}.alpha2.2"),
            &[c as u64],
            false,
            load_data,
        )?,
    ];
    let convs1 = [
        read_conv1d(
            gguf,
            &format!("{prefix}.convs1.0"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
        read_conv1d(
            gguf,
            &format!("{prefix}.convs1.1"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
        read_conv1d(
            gguf,
            &format!("{prefix}.convs1.2"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
    ];
    let convs2 = [
        read_conv1d(
            gguf,
            &format!("{prefix}.convs2.0"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
        read_conv1d(
            gguf,
            &format!("{prefix}.convs2.1"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
        read_conv1d(
            gguf,
            &format!("{prefix}.convs2.2"),
            c,
            c,
            kernel,
            true,
            load_data,
        )?,
    ];
    Ok(GenResBlockWeights {
        c,
        kernel,
        adain1,
        adain2,
        alpha1,
        alpha2,
        convs1,
        convs2,
    })
}

fn load_bert<S: GgufTensorSource>(
    gguf: &mut S,
    layer_norm_eps: f32,
    load_data: bool,
) -> SirenResult<BertWeights> {
    let token_embd = read_tensor(
        gguf,
        "token_embd.weight",
        &[KOKORO_EMBD_DIM as u64, KOKORO_VOCAB_SIZE as u64],
        false,
        load_data,
    )?;
    let position_embd = read_tensor(
        gguf,
        "position_embd.weight",
        &[KOKORO_TOK_EMBD_DIM as u64, KOKORO_CONTEXT_LEN as u64],
        false,
        load_data,
    )?;
    let token_embd_norm = read_layer_norm(gguf, "token_embd_norm", KOKORO_TOK_EMBD_DIM, load_data)?;
    let token_embd_proj = read_linear(
        gguf,
        "token_embd_proj",
        KOKORO_TOK_EMBD_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let attn_q = read_linear(
        gguf,
        "blk.0.attn_q",
        KOKORO_EMBD_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let attn_k = read_linear(
        gguf,
        "blk.0.attn_k",
        KOKORO_EMBD_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let attn_v = read_linear(
        gguf,
        "blk.0.attn_v",
        KOKORO_EMBD_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let attn_output = read_linear(
        gguf,
        "blk.0.attn_output",
        KOKORO_EMBD_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let attn_output_norm =
        read_layer_norm(gguf, "blk.0.attn_output_norm", KOKORO_EMBD_DIM, load_data)?;
    let ffn_up = read_linear(
        gguf,
        "blk.0.ffn_up",
        KOKORO_EMBD_DIM,
        KOKORO_FFN_DIM,
        load_data,
    )?;
    let ffn_down = read_linear(
        gguf,
        "blk.0.ffn_down",
        KOKORO_FFN_DIM,
        KOKORO_EMBD_DIM,
        load_data,
    )?;
    let layer_output_norm =
        read_layer_norm(gguf, "blk.0.layer_output_norm", KOKORO_EMBD_DIM, load_data)?;

    Ok(BertWeights {
        token_embd,
        position_embd,
        token_embd_norm,
        token_embd_proj,
        attn_q,
        attn_k,
        attn_v,
        attn_output,
        attn_output_norm,
        ffn_up,
        ffn_down,
        layer_output_norm,
        layer_norm_eps,
    })
}

fn load_text<S: GgufTensorSource>(
    gguf: &mut S,
    load_data: bool,
) -> SirenResult<TextEncoderWeights> {
    let embedding = read_tensor(
        gguf,
        "a.gen.text.embedding.weight",
        &[KOKORO_HIDDEN_DIM as u64, KOKORO_VOCAB_SIZE as u64],
        false,
        load_data,
    )?;
    let mut read_cnn = |i: usize| -> SirenResult<TextCnnLayerWeights> {
        let p = format!("a.gen.text.cnn.{i}");
        let conv = read_conv1d(gguf, &format!("{p}.0"), 512, 512, 5, true, load_data)?;
        let gamma = read_tensor(gguf, &format!("{p}.1.gamma"), &[512], false, load_data)?;
        let beta = read_tensor(gguf, &format!("{p}.1.beta"), &[512], false, load_data)?;
        Ok(TextCnnLayerWeights {
            conv,
            norm: LayerNormWeights {
                weight: gamma,
                bias: beta,
            },
        })
    };
    let cnn = [read_cnn(0)?, read_cnn(1)?, read_cnn(2)?];
    let lstm = read_bilstm(gguf, "a.gen.text.lstm", 512, 256, load_data)?;
    Ok(TextEncoderWeights {
        embedding,
        cnn,
        lstm,
    })
}

fn load_prosody<S: GgufTensorSource>(gguf: &mut S, load_data: bool) -> SirenResult<ProsodyWeights> {
    let bert_enc = read_linear(
        gguf,
        "a.gen.bert_enc",
        KOKORO_EMBD_DIM,
        KOKORO_HIDDEN_DIM,
        load_data,
    )?;
    let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
    let dur_lstms = [
        read_bilstm(
            gguf,
            "a.gen.pred.text_encoder.lstms.0",
            n_cat,
            256,
            load_data,
        )?,
        read_bilstm(
            gguf,
            "a.gen.pred.text_encoder.lstms.2",
            n_cat,
            256,
            load_data,
        )?,
        read_bilstm(
            gguf,
            "a.gen.pred.text_encoder.lstms.4",
            n_cat,
            256,
            load_data,
        )?,
    ];
    let dur_norms = [
        AdaLayerNormWeights {
            fc: read_linear(
                gguf,
                "a.gen.pred.text_encoder.lstms.1.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
                load_data,
            )?,
        },
        AdaLayerNormWeights {
            fc: read_linear(
                gguf,
                "a.gen.pred.text_encoder.lstms.3.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
                load_data,
            )?,
        },
        AdaLayerNormWeights {
            fc: read_linear(
                gguf,
                "a.gen.pred.text_encoder.lstms.5.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
                load_data,
            )?,
        },
    ];
    let pred_lstm = read_bilstm(gguf, "a.gen.pred.lstm", n_cat, 256, load_data)?;
    let duration_proj = read_linear(
        gguf,
        "a.gen.pred.duration_proj.linear_layer",
        KOKORO_HIDDEN_DIM,
        KOKORO_DURATION_BINS,
        load_data,
    )?;
    let shared_lstm = read_bilstm(gguf, "a.gen.pred.shared", n_cat, 256, load_data)?;
    Ok(ProsodyWeights {
        bert_enc,
        dur_lstms,
        dur_norms,
        pred_lstm,
        duration_proj,
        shared_lstm,
    })
}

fn load_f0n<S: GgufTensorSource>(gguf: &mut S, load_data: bool) -> SirenResult<F0NWeights> {
    let f0_blocks = [
        read_adain_resblk(gguf, "a.gen.pred.F0.0", 512, 512, false, false, load_data)?,
        read_adain_resblk(gguf, "a.gen.pred.F0.1", 512, 256, true, true, load_data)?,
        read_adain_resblk(gguf, "a.gen.pred.F0.2", 256, 256, false, false, load_data)?,
    ];
    let f0_proj = read_conv1d(gguf, "a.gen.pred.F0_proj", 256, 1, 1, true, load_data)?;
    let n_blocks = [
        read_adain_resblk(gguf, "a.gen.pred.N.0", 512, 512, false, false, load_data)?,
        read_adain_resblk(gguf, "a.gen.pred.N.1", 512, 256, true, true, load_data)?,
        read_adain_resblk(gguf, "a.gen.pred.N.2", 256, 256, false, false, load_data)?,
    ];
    let n_proj = read_conv1d(gguf, "a.gen.pred.N_proj", 256, 1, 1, true, load_data)?;
    Ok(F0NWeights {
        f0_blocks,
        f0_proj,
        n_blocks,
        n_proj,
    })
}

fn load_decoder<S: GgufTensorSource>(gguf: &mut S, load_data: bool) -> SirenResult<DecoderWeights> {
    let f0_conv = read_conv1d(gguf, "a.gen.dec.F0_conv", 1, 1, 3, true, load_data)?;
    let n_conv = read_conv1d(gguf, "a.gen.dec.N_conv", 1, 1, 3, true, load_data)?;
    let encode = read_adain_resblk(gguf, "a.gen.dec.encode", 514, 1024, true, false, load_data)?;
    let asr_res = read_conv1d(gguf, "a.gen.dec.asr_res.0", 512, 64, 1, true, load_data)?;
    let decode = [
        read_adain_resblk(
            gguf,
            "a.gen.dec.decode.0",
            1090,
            1024,
            true,
            false,
            load_data,
        )?,
        read_adain_resblk(
            gguf,
            "a.gen.dec.decode.1",
            1090,
            1024,
            true,
            false,
            load_data,
        )?,
        read_adain_resblk(
            gguf,
            "a.gen.dec.decode.2",
            1090,
            1024,
            true,
            false,
            load_data,
        )?,
        read_adain_resblk(gguf, "a.gen.dec.decode.3", 1090, 512, true, true, load_data)?,
    ];

    let g = "a.gen.dec.generator";
    let m_source_weight = read_tensor(
        gguf,
        &format!("{g}.m_source.l_linear.weight"),
        &[KOKORO_N_HARM as u64, 1],
        false,
        load_data,
    )?;
    let m_source_bias_vec = read_tensor(
        gguf,
        &format!("{g}.m_source.l_linear.bias"),
        &[1],
        false,
        load_data,
    )?;
    let m_source_bias = if load_data { m_source_bias_vec[0] } else { 0.0 };
    let ups = [
        read_conv_transpose1d(gguf, &format!("{g}.ups.0"), 512, 256, 20, load_data)?,
        read_conv_transpose1d(gguf, &format!("{g}.ups.1"), 256, 128, 12, load_data)?,
    ];
    let noise_convs = [
        read_conv1d(
            gguf,
            &format!("{g}.noise_convs.0"),
            KOKORO_STFT_CHANNELS,
            256,
            12,
            true,
            load_data,
        )?,
        read_conv1d(
            gguf,
            &format!("{g}.noise_convs.1"),
            KOKORO_STFT_CHANNELS,
            128,
            1,
            true,
            load_data,
        )?,
    ];
    let noise_res = [
        read_gen_resblock(gguf, &format!("{g}.noise_res.0"), 256, 7, load_data)?,
        read_gen_resblock(gguf, &format!("{g}.noise_res.1"), 128, 11, load_data)?,
    ];
    let resblocks = [
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.0"),
            256,
            GEN_RESBLOCK_KERNELS[0],
            load_data,
        )?,
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.1"),
            256,
            GEN_RESBLOCK_KERNELS[1],
            load_data,
        )?,
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.2"),
            256,
            GEN_RESBLOCK_KERNELS[2],
            load_data,
        )?,
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.3"),
            128,
            GEN_RESBLOCK_KERNELS[0],
            load_data,
        )?,
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.4"),
            128,
            GEN_RESBLOCK_KERNELS[1],
            load_data,
        )?,
        read_gen_resblock(
            gguf,
            &format!("{g}.resblocks.5"),
            128,
            GEN_RESBLOCK_KERNELS[2],
            load_data,
        )?,
    ];
    let conv_post = read_conv1d(
        gguf,
        &format!("{g}.conv_post"),
        128,
        KOKORO_STFT_CHANNELS,
        7,
        true,
        load_data,
    )?;

    Ok(DecoderWeights {
        f0_conv,
        n_conv,
        encode,
        asr_res,
        decode,
        generator: GeneratorWeights {
            m_source_weight,
            m_source_bias,
            ups,
            noise_convs,
            noise_res,
            resblocks,
            conv_post,
        },
    })
}

fn load_voices<S: GgufTensorSource>(
    gguf: &mut S,
    voice_names: &[&str],
    default_voice: &str,
    load_data: bool,
) -> SirenResult<HashMap<String, Vec<f32>>> {
    let mut voices = HashMap::with_capacity(if load_data { voice_names.len() } else { 0 });
    for &name in voice_names {
        let tensor_name = format!("voice.{name}");
        let table = read_tensor(
            gguf,
            &tensor_name,
            &[KOKORO_STYLE_FULL_DIM as u64, KOKORO_STYLE_ROWS as u64],
            true,
            load_data,
        )?;
        if load_data {
            voices.insert(name.to_string(), table);
        }
    }
    if load_data && !voices.contains_key(default_voice) {
        return Err(load_err(format!(
            "default voice '{default_voice}' is missing from voice table"
        )));
    }
    Ok(voices)
}
