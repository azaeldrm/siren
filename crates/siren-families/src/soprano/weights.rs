//! GGUF metadata validation, tokenizer loading, backbone weights, and decoder weights
//! for the Soprano family.

use std::fmt;
use std::path::Path;

use siren_core::gguf::quant::{
    Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, bf16_to_f32, dequantize_q8_0, f16_to_f32, f32_to_f16,
};
use siren_core::gguf::{GgufFile, GgufMeta, GgufStream, GgufType, TensorInfo};
use siren_core::package::Package;
use siren_core::tokenizer_bpe::{BpePreTokenizer, BpeTokenizer};
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::dwconv_tm::DwConv1dK3TmWeights;
use siren_cpu::kernels::linear_f32;
use siren_cpu::linear_f16_fast::linear_f16_fast;
use siren_cpu::transformer::{
    FfnWeights, NormWeights, RopeStyle, Transformer, TransformerConfig, TransformerLayer,
    WeightMatrix,
};

/// Native Soprano output sample rate in Hz.
pub const SOPRANO_SAMPLE_RATE: i32 = 32_000;
/// Audio samples emitted per acoustic frame step (`4 * 512 = 2048`, 64 ms at 32 kHz).
pub const SOPRANO_SAMPLES_PER_STEP: usize = 2_048;
/// Fixed speaking speed supported by Soprano.
pub const SOPRANO_FIXED_SPEED: f32 = 1.0;
/// Frame upscaling factor before the ConvNeXt decoder stack.
pub const SOPRANO_UPSCALING_FACTOR: usize = 4;
/// STFT/ISTFT hop length in samples.
pub const SOPRANO_HOP_LENGTH: usize = 512;

/// Maximum supported context length for the Soprano backbone.
pub const SOPRANO_MAX_CONTEXT_LENGTH: usize = 65_536;

/// Package role name for the backbone GGUF file.
pub const SOPRANO_BACKBONE_ROLE: &str = "backbone";
/// Package role name for the decoder GGUF file.
pub const SOPRANO_DECODER_ROLE: &str = "decoder";

const EXPECTED_FAMILY: &str = "soprano";
const EXPECTED_ARCH: &str = "qwen3";
const EXPECTED_PROJECTOR: &str = "soprano";
const EXPECTED_PRE_TOKENIZER: &str = "soprano";

const TOKEN_UNK: &str = "[UNK]";
const TOKEN_TEXT: &str = "[TEXT]";
const TOKEN_START: &str = "[START]";
const TOKEN_STOP: &str = "[STOP]";

/// Validated hyperparameters for the Soprano Qwen3 backbone.
#[derive(Debug, Clone, PartialEq)]
pub struct SopranoBackboneConfig {
    pub n_layers: usize,
    pub context_length: usize,
    pub d_model: usize,
    pub n_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub vocab_size: usize,
}

impl SopranoBackboneConfig {
    /// Parses and strictly validates backbone configuration from an opened [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        Self::from_meta_and_tensors(gguf, |name| gguf.tensor_info(name))
    }

    /// Parses and strictly validates backbone configuration from a streaming [`GgufStream`].
    pub fn from_stream(stream: &GgufStream) -> SirenResult<Self> {
        Self::from_meta_and_tensors(stream, |name| stream.tensor_info(name))
    }

    fn from_meta_and_tensors<'a, M: GgufMeta>(
        meta: &M,
        tensor_info: impl Fn(&str) -> Option<&'a TensorInfo>,
    ) -> SirenResult<Self> {
        let arch = meta.kv_str("general.architecture")?;
        if arch != EXPECTED_ARCH {
            return Err(SirenError::bad_file(format!(
                "soprano: unsupported backbone architecture '{arch}' (expected '{EXPECTED_ARCH}')"
            )));
        }

        let n_layers = meta.kv_u32("qwen3.block_count")? as usize;
        if n_layers == 0 {
            return Err(SirenError::bad_file(
                "soprano: qwen3.block_count must be > 0",
            ));
        }

        let context_length = meta.kv_u32("qwen3.context_length")? as usize;
        if !(16..=SOPRANO_MAX_CONTEXT_LENGTH).contains(&context_length) {
            return Err(SirenError::bad_file(format!(
                "soprano: qwen3.context_length ({context_length}) must be in 16..={SOPRANO_MAX_CONTEXT_LENGTH}"
            )));
        }

        let d_model = meta.kv_u32("qwen3.embedding_length")? as usize;
        if d_model == 0 {
            return Err(SirenError::bad_file(
                "soprano: qwen3.embedding_length must be > 0",
            ));
        }

        let n_ff = meta.kv_u32("qwen3.feed_forward_length")? as usize;
        if n_ff == 0 {
            return Err(SirenError::bad_file(
                "soprano: qwen3.feed_forward_length must be > 0",
            ));
        }

        let n_heads = meta.kv_u32("qwen3.attention.head_count")? as usize;
        if n_heads == 0 {
            return Err(SirenError::bad_file(
                "soprano: qwen3.attention.head_count must be > 0",
            ));
        }

        let n_kv_heads = meta.kv_u32("qwen3.attention.head_count_kv")? as usize;
        if n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(SirenError::bad_file(format!(
                "soprano: head_count_kv ({n_kv_heads}) must be > 0 and divide head_count ({n_heads})"
            )));
        }

        if !d_model.is_multiple_of(n_heads) {
            return Err(SirenError::bad_file(format!(
                "soprano: embedding_length ({d_model}) must be divisible by head_count ({n_heads})"
            )));
        }
        let head_dim = d_model / n_heads;
        if head_dim < 2 || !head_dim.is_multiple_of(2) {
            return Err(SirenError::bad_file(format!(
                "soprano: head_dim ({head_dim}) must be even and >= 2"
            )));
        }

        let key_length = meta.kv_u32("qwen3.attention.key_length")? as usize;
        let value_length = meta.kv_u32("qwen3.attention.value_length")? as usize;
        if key_length != head_dim || value_length != head_dim {
            return Err(SirenError::bad_file(format!(
                "soprano: key_length ({key_length}) and value_length ({value_length}) must equal head_dim ({head_dim})"
            )));
        }

        let rope_theta = meta.kv_f32("qwen3.rope.freq_base")?;
        if !rope_theta.is_finite() || rope_theta <= 0.0 {
            return Err(SirenError::bad_file(format!(
                "soprano: invalid qwen3.rope.freq_base ({rope_theta})"
            )));
        }

        let rms_eps = meta.kv_f32("qwen3.attention.layer_norm_rms_epsilon")?;
        if !rms_eps.is_finite() || rms_eps < 0.0 {
            return Err(SirenError::bad_file(format!(
                "soprano: invalid qwen3.attention.layer_norm_rms_epsilon ({rms_eps})"
            )));
        }

        let embd_info = tensor_info("token_embd.weight")
            .ok_or_else(|| SirenError::bad_file("soprano: missing tensor 'token_embd.weight'"))?;
        if embd_info.dims.len() != 2 {
            return Err(SirenError::bad_file(format!(
                "soprano: token_embd.weight must be 2D, got {:?}",
                embd_info.dims
            )));
        }
        if embd_info.dims[0] != d_model as u64 {
            return Err(SirenError::bad_file(format!(
                "soprano: token_embd.weight dims {:?} do not match d_model {d_model}",
                embd_info.dims
            )));
        }
        let vocab_size = usize::try_from(embd_info.dims[1])
            .map_err(|_| SirenError::bad_file("soprano: vocab_size overflow"))?;
        if vocab_size == 0 {
            return Err(SirenError::bad_file("soprano: vocab_size must be > 0"));
        }
        if context_length.checked_mul(d_model).is_none()
            || vocab_size.checked_mul(d_model).is_none()
        {
            return Err(SirenError::bad_file(
                "soprano: backbone dimensions overflow usize",
            ));
        }

        Ok(Self {
            n_layers,
            context_length,
            d_model,
            n_ff,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta,
            rms_eps,
            vocab_size,
        })
    }
}

/// Validated hyperparameters for the Soprano ConvNeXt/Vocos decoder.
#[derive(Debug, Clone, PartialEq)]
pub struct SopranoDecoderConfig {
    pub projection_dim: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub n_blocks: usize,
    pub norm_eps: f32,
    pub n_fft: usize,
    pub n_bins: usize,
    pub hop_length: usize,
    pub upscale: usize,
    pub input_kernel_size: usize,
}

impl SopranoDecoderConfig {
    /// Parses and strictly validates decoder configuration from an opened [`GgufFile`].
    pub fn from_gguf(gguf: &GgufFile, backbone_d_model: usize) -> SirenResult<Self> {
        Self::from_meta_and_tensors(gguf, |name| gguf.tensor_info(name), backbone_d_model)
    }

    /// Parses and strictly validates decoder configuration from a streaming [`GgufStream`].
    pub fn from_stream(stream: &GgufStream, backbone_d_model: usize) -> SirenResult<Self> {
        Self::from_meta_and_tensors(stream, |name| stream.tensor_info(name), backbone_d_model)
    }

    fn from_meta_and_tensors<'a, M: GgufMeta>(
        meta: &M,
        tensor_info: impl Fn(&str) -> Option<&'a TensorInfo>,
        backbone_d_model: usize,
    ) -> SirenResult<Self> {
        let projector_type = meta.kv_str("clip.gen.audio.projector_type")?;
        if projector_type != EXPECTED_PROJECTOR {
            return Err(SirenError::bad_file(format!(
                "soprano: unsupported projector_type '{projector_type}' (expected '{EXPECTED_PROJECTOR}')"
            )));
        }

        let projection_dim = meta.kv_u32("clip.gen.audio.projection_dim")? as usize;
        if projection_dim != backbone_d_model {
            return Err(SirenError::bad_file(format!(
                "soprano: decoder projection_dim ({projection_dim}) != backbone embedding_length ({backbone_d_model})"
            )));
        }

        let dim = meta.kv_u32("clip.gen.audio.embedding_length")? as usize;
        if dim == 0 {
            return Err(SirenError::bad_file(
                "soprano: clip.gen.audio.embedding_length must be > 0",
            ));
        }

        let ffn_dim = meta.kv_u32("clip.gen.audio.feed_forward_length")? as usize;
        if ffn_dim == 0 {
            return Err(SirenError::bad_file(
                "soprano: clip.gen.audio.feed_forward_length must be > 0",
            ));
        }

        let n_blocks = meta.kv_u32("clip.gen.audio.block_count")? as usize;
        if n_blocks == 0 {
            return Err(SirenError::bad_file(
                "soprano: clip.gen.audio.block_count must be > 0",
            ));
        }

        let norm_eps = meta.kv_f32("clip.gen.audio.attention.layer_norm_epsilon")?;
        if !norm_eps.is_finite() || norm_eps < 0.0 {
            return Err(SirenError::bad_file(format!(
                "soprano: invalid decoder layer_norm_epsilon ({norm_eps})"
            )));
        }

        let input_info = tensor_info("a.gen.wav.input.weight")
            .ok_or_else(|| SirenError::bad_file("soprano: missing 'a.gen.wav.input.weight'"))?;
        let input_kernel_size = match input_info.dims.as_slice() {
            [in_c, out_c] if *in_c == projection_dim as u64 && *out_c == dim as u64 => 1usize,
            [k, in_c, out_c]
                if *in_c == projection_dim as u64
                    && *out_c == dim as u64
                    && *k >= 3
                    && *k % 2 == 1 =>
            {
                usize::try_from(*k)
                    .map_err(|_| SirenError::bad_file("soprano: input kernel size overflow"))?
            }
            other => {
                return Err(SirenError::bad_file(format!(
                    "soprano: invalid 'a.gen.wav.input.weight' shape {other:?}"
                )));
            }
        };

        let out_info = tensor_info("a.gen.wav.output.weight")
            .ok_or_else(|| SirenError::bad_file("soprano: missing 'a.gen.wav.output.weight'"))?;
        if out_info.dims.len() != 2 || out_info.dims[0] != dim as u64 {
            return Err(SirenError::bad_file(format!(
                "soprano: invalid 'a.gen.wav.output.weight' shape {:?} (expected [{dim}, n_fft + 2])",
                out_info.dims
            )));
        }
        let out_rows = usize::try_from(out_info.dims[1])
            .map_err(|_| SirenError::bad_file("soprano: output rows overflow"))?;
        if out_rows <= 2 {
            return Err(SirenError::bad_file(format!(
                "soprano: decoder output rows ({out_rows}) must be > 2"
            )));
        }
        let n_fft = out_rows - 2;
        if n_fft < 2 || !n_fft.is_power_of_two() {
            return Err(SirenError::bad_file(format!(
                "soprano: derived n_fft ({n_fft}) must be a power of two >= 2"
            )));
        }
        let n_bins = n_fft / 2 + 1;

        Ok(Self {
            projection_dim,
            dim,
            ffn_dim,
            n_blocks,
            norm_eps,
            n_fft,
            n_bins,
            hop_length: SOPRANO_HOP_LENGTH,
            upscale: SOPRANO_UPSCALING_FACTOR,
            input_kernel_size,
        })
    }
}

/// Required control token IDs resolved from the Soprano tokenizer vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SopranoSpecialTokens {
    pub unk_id: i32,
    pub text_id: i32,
    pub start_id: i32,
    pub stop_id: i32,
}

/// Validates tokenizer pre-tokenizer identity and resolves `[UNK]`, `[TEXT]`, `[START]`, `[STOP]`.
pub fn resolve_special_tokens(tokenizer: &BpeTokenizer) -> SirenResult<SopranoSpecialTokens> {
    if tokenizer.pre_tokenizer_name() != Some(EXPECTED_PRE_TOKENIZER) {
        return Err(SirenError::bad_file(format!(
            "soprano: unexpected tokenizer pre-tokenizer {:?} (expected '{EXPECTED_PRE_TOKENIZER}')",
            tokenizer.pre_tokenizer_name()
        )));
    }
    let resolve = |piece: &str| -> SirenResult<i32> {
        let id = tokenizer
            .token_id(piece)
            .ok_or_else(|| SirenError::bad_file(format!("soprano: missing token '{piece}'")))?;
        if id < 0 || (id as usize) >= tokenizer.vocab_size() {
            return Err(SirenError::bad_file(format!(
                "soprano: token '{piece}' id {id} out of vocab range {}",
                tokenizer.vocab_size()
            )));
        }
        Ok(id)
    };
    Ok(SopranoSpecialTokens {
        unk_id: resolve(TOKEN_UNK)?,
        text_id: resolve(TOKEN_TEXT)?,
        start_id: resolve(TOKEN_START)?,
        stop_id: resolve(TOKEN_STOP)?,
    })
}

/// Token embedding table backed directly by a [`WeightMatrix`] so tied output
/// projections reuse the same allocation with zero duplication.
#[derive(Clone)]
pub struct TokenEmbedding(WeightMatrix);

impl TokenEmbedding {
    /// Wraps a validated `[vocab_size, d_model]` [`WeightMatrix`].
    #[inline]
    pub fn from_weight_matrix(matrix: WeightMatrix) -> Self {
        Self(matrix)
    }

    /// Borrows the underlying [`WeightMatrix`] directly without copying.
    #[inline]
    pub fn as_weight_matrix(&self) -> &WeightMatrix {
        &self.0
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.0.rows()
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.0.cols()
    }

    /// Dequantizes a single token embedding row into `dst[..d_model]`.
    pub fn lookup_row(&self, token_id: usize, dst: &mut [f32]) -> SirenResult<()> {
        let d = self.d_model();
        let vocab = self.vocab_size();
        if token_id >= vocab {
            return Err(SirenError::invalid_use(format!(
                "soprano: token_id {token_id} out of range (vocab {vocab})"
            )));
        }
        if dst.len() < d {
            return Err(SirenError::invalid_use(format!(
                "soprano: embedding destination too short ({} < {d})",
                dst.len()
            )));
        }
        let out = &mut dst[..d];
        match &self.0 {
            WeightMatrix::Q8_0 { data, .. } => {
                let row_bytes = (d / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES;
                let start = token_id * row_bytes;
                dequantize_q8_0(&data[start..start + row_bytes], out)
            }
            WeightMatrix::F32 { data, .. } => {
                let start = token_id * d;
                out.copy_from_slice(&data[start..start + d]);
                Ok(())
            }
            WeightMatrix::F16 { data, .. } => {
                let start = token_id * d;
                for (dst_v, &src_v) in out.iter_mut().zip(&data[start..start + d]) {
                    *dst_v = f16_to_f32(src_v);
                }
                Ok(())
            }
            WeightMatrix::Bf16 { data, .. } => {
                let start = token_id * d;
                for (dst_v, &src_v) in out.iter_mut().zip(&data[start..start + d]) {
                    *dst_v = bf16_to_f32(src_v);
                }
                Ok(())
            }
        }
    }
}

/// Storage precision mode for Vocos decoder linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VocosWeightMode {
    /// Keep weights in IEEE-754 binary16 and execute with the tiled F16 kernel.
    #[default]
    F16,
    /// Expand weights to IEEE-754 binary32 at load time.
    F32,
}

/// Backing storage for a Vocos linear or Conv1d projection matrix.
#[derive(Clone)]
pub enum VocosLinearStorage {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

/// Linear projection weights and bias for a Vocos decoder stage.
#[derive(Clone)]
pub struct VocosLinear {
    pub rows: usize,
    pub cols: usize,
    pub weight: VocosLinearStorage,
    pub bias: Vec<f32>,
}

impl VocosLinear {
    /// Computes `out[m, rows] = x[m, cols] @ W^T + bias[rows]`.
    pub fn linear(&self, pool: &CpuPool, x: &[f32], m: usize, out: &mut [f32]) {
        match &self.weight {
            VocosLinearStorage::F16(w) => {
                linear_f16_fast(pool, x, w, Some(&self.bias), m, self.cols, self.rows, out);
            }
            VocosLinearStorage::F32(w) => {
                linear_f32(pool, x, w, Some(&self.bias), m, self.cols, self.rows, out);
            }
        }
    }
}

/// Input projection layer of the Vocos decoder (linear 2D or odd-kernel Conv1d 3D).
#[derive(Clone)]
pub enum VocosInputWeight {
    Linear(VocosLinear),
    Conv1d {
        kernel_size: usize,
        in_channels: usize,
        out_channels: usize,
        weight: VocosLinearStorage,
        bias: Vec<f32>,
    },
}

/// Weights for one ConvNeXt block in the Vocos decoder.
pub struct VocosBlockWeights {
    pub dwconv: DwConv1dK3TmWeights,
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,
    pub pw1: VocosLinear,
    pub pw2: VocosLinear,
    pub gamma: Vec<f32>,
}

/// Complete validated weights for the Soprano Vocos decoder.
pub struct VocosWeights {
    pub config: SopranoDecoderConfig,
    pub weight_mode: VocosWeightMode,
    pub input: VocosInputWeight,
    pub norm_weight: Vec<f32>,
    pub norm_bias: Vec<f32>,
    pub blocks: Vec<VocosBlockWeights>,
    pub output_norm_weight: Vec<f32>,
    pub output_norm_bias: Vec<f32>,
    pub output: VocosLinear,
}

impl fmt::Debug for VocosWeights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VocosWeights")
            .field("config", &self.config)
            .field("weight_mode", &self.weight_mode)
            .field("n_blocks", &self.blocks.len())
            .finish()
    }
}

/// Complete loaded Soprano backbone, tokenizer, and Vocos decoder assets.
pub struct SopranoAssets {
    pub backbone_config: SopranoBackboneConfig,
    pub decoder_config: SopranoDecoderConfig,
    pub special_tokens: SopranoSpecialTokens,
    pub tokenizer: BpeTokenizer,
    pub token_embd: TokenEmbedding,
    pub backbone: Transformer,
    output_proj: Option<WeightMatrix>,
    pub vocos: VocosWeights,
}

impl fmt::Debug for SopranoAssets {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SopranoAssets")
            .field("backbone_config", &self.backbone_config)
            .field("decoder_config", &self.decoder_config)
            .field("special_tokens", &self.special_tokens)
            .field("vocab_size", &self.tokenizer.vocab_size())
            .field("n_layers", &self.backbone.n_layers())
            .field("tied_output_proj", &self.has_tied_output_proj())
            .field("vocos_blocks", &self.vocos.blocks.len())
            .field("vocos_weight_mode", &self.vocos.weight_mode)
            .finish()
    }
}

fn is_supported_dtype(dtype: GgufType) -> bool {
    matches!(
        dtype,
        GgufType::F32 | GgufType::F16 | GgufType::BF16 | GgufType::Q8_0
    )
}

fn check_tensor(stream: &GgufStream, name: &str, expected_dims: &[u64]) -> SirenResult<GgufType> {
    let info = stream.check_tensor_shape(name, expected_dims, None)?;
    if !is_supported_dtype(info.dtype) {
        return Err(SirenError::bad_file(format!(
            "soprano: tensor '{name}' unsupported dtype {:?}",
            info.dtype
        )));
    }
    Ok(info.dtype)
}

fn load_tensor_f32_checked(
    stream: &mut GgufStream,
    name: &str,
    expected_dims: &[u64],
) -> SirenResult<Vec<f32>> {
    check_tensor(stream, name, expected_dims)?;
    stream.read_tensor_f32(name).map_err(|e| {
        SirenError::bad_file(format!(
            "soprano: failed reading tensor '{name}': {}",
            e.message
        ))
    })
}

fn load_weight_matrix(
    stream: &mut GgufStream,
    name: &str,
    cols: usize,
    rows: usize,
) -> SirenResult<WeightMatrix> {
    let dtype = check_tensor(stream, name, &[cols as u64, rows as u64])?;
    match dtype {
        GgufType::F32 => WeightMatrix::f32(stream.read_tensor_f32(name)?, rows, cols),
        GgufType::F16 => WeightMatrix::f16(stream.read_tensor_f16(name)?, rows, cols),
        GgufType::BF16 => {
            let mut raw = Vec::new();
            stream.read_tensor_bytes_into(name, &mut raw)?;
            let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
                SirenError::bad_file(format!("soprano: tensor '{name}' shape overflow"))
            })?;
            let expected_bytes = expected_elems.checked_mul(2).ok_or_else(|| {
                SirenError::bad_file(format!("soprano: tensor '{name}' byte overflow"))
            })?;
            if raw.len() != expected_bytes {
                return Err(SirenError::bad_file(format!(
                    "soprano: tensor '{name}' byte length {} != expected {expected_bytes}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(expected_elems);
            for &b in raw.as_chunks::<2>().0 {
                out.push(u16::from_le_bytes(b));
            }
            WeightMatrix::bf16(out, rows, cols)
        }
        GgufType::Q8_0 => {
            let mut raw = Vec::new();
            stream.read_tensor_bytes_into(name, &mut raw)?;
            WeightMatrix::q8_0(raw, rows, cols)
        }
        other => Err(SirenError::bad_file(format!(
            "soprano: tensor '{name}' unsupported dtype {other:?}"
        ))),
    }
}

fn load_vocos_storage(
    stream: &mut GgufStream,
    name: &str,
    expected_dims: &[u64],
    mode: VocosWeightMode,
) -> SirenResult<VocosLinearStorage> {
    let dtype = check_tensor(stream, name, expected_dims)?;
    match mode {
        VocosWeightMode::F16 => match dtype {
            GgufType::F16 => Ok(VocosLinearStorage::F16(stream.read_tensor_f16(name)?)),
            _ => {
                let vals = stream.read_tensor_f32(name)?;
                let mut h = Vec::with_capacity(vals.len());
                for v in vals {
                    h.push(f32_to_f16(v));
                }
                Ok(VocosLinearStorage::F16(h))
            }
        },
        VocosWeightMode::F32 => Ok(VocosLinearStorage::F32(stream.read_tensor_f32(name)?)),
    }
}

fn check_backbone_tensors(stream: &GgufStream, cfg: &SopranoBackboneConfig) -> SirenResult<()> {
    let d = cfg.d_model as u64;
    let kv = (cfg.n_kv_heads * cfg.head_dim) as u64;
    let hd = cfg.head_dim as u64;
    let ff = cfg.n_ff as u64;
    let vocab = cfg.vocab_size as u64;

    check_tensor(stream, "token_embd.weight", &[d, vocab])?;
    check_tensor(stream, "output_norm.weight", &[d])?;
    if stream.tensor_info("output.weight").is_some() {
        check_tensor(stream, "output.weight", &[d, vocab])?;
    }

    for i in 0..cfg.n_layers {
        let p = format!("blk.{i}");
        check_tensor(stream, &format!("{p}.attn_norm.weight"), &[d])?;
        check_tensor(stream, &format!("{p}.attn_q.weight"), &[d, d])?;
        check_tensor(stream, &format!("{p}.attn_k.weight"), &[d, kv])?;
        check_tensor(stream, &format!("{p}.attn_v.weight"), &[d, kv])?;
        check_tensor(stream, &format!("{p}.attn_output.weight"), &[d, d])?;
        check_tensor(stream, &format!("{p}.attn_q_norm.weight"), &[hd])?;
        check_tensor(stream, &format!("{p}.attn_k_norm.weight"), &[hd])?;
        check_tensor(stream, &format!("{p}.ffn_norm.weight"), &[d])?;
        check_tensor(stream, &format!("{p}.ffn_gate.weight"), &[d, ff])?;
        check_tensor(stream, &format!("{p}.ffn_up.weight"), &[d, ff])?;
        check_tensor(stream, &format!("{p}.ffn_down.weight"), &[ff, d])?;
    }
    Ok(())
}

fn check_decoder_tensors(stream: &GgufStream, cfg: &SopranoDecoderConfig) -> SirenResult<()> {
    let p_dim = cfg.projection_dim as u64;
    let d = cfg.dim as u64;
    let ff = cfg.ffn_dim as u64;
    let out_rows = (cfg.n_fft + 2) as u64;

    if cfg.input_kernel_size == 1 {
        check_tensor(stream, "a.gen.wav.input.weight", &[p_dim, d])?;
    } else {
        check_tensor(
            stream,
            "a.gen.wav.input.weight",
            &[cfg.input_kernel_size as u64, p_dim, d],
        )?;
    }
    check_tensor(stream, "a.gen.wav.input.bias", &[d])?;
    check_tensor(stream, "a.gen.wav.norm.weight", &[d])?;
    check_tensor(stream, "a.gen.wav.norm.bias", &[d])?;

    for il in 0..cfg.n_blocks {
        let p = format!("a.gen.wav.up.blk.{il}");
        check_tensor(stream, &format!("{p}.dwconv.weight"), &[3, 1, d])?;
        check_tensor(stream, &format!("{p}.dwconv.bias"), &[d])?;
        check_tensor(stream, &format!("{p}.norm.weight"), &[d])?;
        check_tensor(stream, &format!("{p}.norm.bias"), &[d])?;
        check_tensor(stream, &format!("{p}.pw1.weight"), &[d, ff])?;
        check_tensor(stream, &format!("{p}.pw1.bias"), &[ff])?;
        check_tensor(stream, &format!("{p}.pw2.weight"), &[ff, d])?;
        check_tensor(stream, &format!("{p}.pw2.bias"), &[d])?;
        check_tensor(stream, &format!("{p}.gamma"), &[d])?;
    }

    check_tensor(stream, "a.gen.wav.output_norm.weight", &[d])?;
    check_tensor(stream, "a.gen.wav.output_norm.bias", &[d])?;
    check_tensor(stream, "a.gen.wav.output.weight", &[d, out_rows])?;
    check_tensor(stream, "a.gen.wav.output.bias", &[out_rows])?;
    Ok(())
}

fn load_backbone(stream: &mut GgufStream, cfg: &SopranoBackboneConfig) -> SirenResult<Transformer> {
    let d = cfg.d_model;
    let kv = cfg.n_kv_heads * cfg.head_dim;
    let ff = cfg.n_ff;
    let hd = cfg.head_dim;
    let eps = cfg.rms_eps;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for i in 0..cfg.n_layers {
        let p = format!("blk.{i}");
        let attn_norm_w =
            load_tensor_f32_checked(stream, &format!("{p}.attn_norm.weight"), &[d as u64])?;
        let wq = load_weight_matrix(stream, &format!("{p}.attn_q.weight"), d, d)?;
        let wk = load_weight_matrix(stream, &format!("{p}.attn_k.weight"), d, kv)?;
        let wv = load_weight_matrix(stream, &format!("{p}.attn_v.weight"), d, kv)?;
        let wo = load_weight_matrix(stream, &format!("{p}.attn_output.weight"), d, d)?;
        let q_norm_w =
            load_tensor_f32_checked(stream, &format!("{p}.attn_q_norm.weight"), &[hd as u64])?;
        let k_norm_w =
            load_tensor_f32_checked(stream, &format!("{p}.attn_k_norm.weight"), &[hd as u64])?;
        let ffn_norm_w =
            load_tensor_f32_checked(stream, &format!("{p}.ffn_norm.weight"), &[d as u64])?;
        let gate = load_weight_matrix(stream, &format!("{p}.ffn_gate.weight"), d, ff)?;
        let up = load_weight_matrix(stream, &format!("{p}.ffn_up.weight"), d, ff)?;
        let down = load_weight_matrix(stream, &format!("{p}.ffn_down.weight"), ff, d)?;

        layers.push(TransformerLayer {
            attn_norm: NormWeights::RmsNorm {
                weight: attn_norm_w,
                eps,
            },
            wq,
            wk,
            wv,
            wo,
            bq: None,
            bk: None,
            bv: None,
            bo: None,
            q_norm: Some((q_norm_w, eps)),
            k_norm: Some((k_norm_w, eps)),
            attn_scale: None,
            ffn_norm: NormWeights::RmsNorm {
                weight: ffn_norm_w,
                eps,
            },
            ffn: FfnWeights::SwiGlu { gate, up, down },
            ffn_scale: None,
        });
    }

    let output_norm_w = load_tensor_f32_checked(stream, "output_norm.weight", &[d as u64])?;
    let tcfg = TransformerConfig {
        d_model: d,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_kv_heads,
        head_dim: hd,
        n_ff: ff,
        max_seq_len: cfg.context_length,
        rope_theta: cfg.rope_theta,
        rope_style: RopeStyle::Neox,
        sliding_window: None,
    };
    Transformer::new(
        tcfg,
        layers,
        Some(NormWeights::RmsNorm {
            weight: output_norm_w,
            eps,
        }),
    )
}

fn load_vocos(
    stream: &mut GgufStream,
    cfg: &SopranoDecoderConfig,
    mode: VocosWeightMode,
) -> SirenResult<VocosWeights> {
    let p_dim = cfg.projection_dim;
    let d = cfg.dim;
    let ff = cfg.ffn_dim;
    let out_rows = cfg.n_fft + 2;

    let input_bias = load_tensor_f32_checked(stream, "a.gen.wav.input.bias", &[d as u64])?;
    let input = if cfg.input_kernel_size == 1 {
        let weight = load_vocos_storage(
            stream,
            "a.gen.wav.input.weight",
            &[p_dim as u64, d as u64],
            mode,
        )?;
        VocosInputWeight::Linear(VocosLinear {
            rows: d,
            cols: p_dim,
            weight,
            bias: input_bias,
        })
    } else {
        let k = cfg.input_kernel_size;
        let weight = load_vocos_storage(
            stream,
            "a.gen.wav.input.weight",
            &[k as u64, p_dim as u64, d as u64],
            mode,
        )?;
        VocosInputWeight::Conv1d {
            kernel_size: k,
            in_channels: p_dim,
            out_channels: d,
            weight,
            bias: input_bias,
        }
    };

    let norm_weight = load_tensor_f32_checked(stream, "a.gen.wav.norm.weight", &[d as u64])?;
    let norm_bias = load_tensor_f32_checked(stream, "a.gen.wav.norm.bias", &[d as u64])?;

    let mut blocks = Vec::with_capacity(cfg.n_blocks);
    for il in 0..cfg.n_blocks {
        let p = format!("a.gen.wav.up.blk.{il}");
        let dw_w =
            load_tensor_f32_checked(stream, &format!("{p}.dwconv.weight"), &[3, 1, d as u64])?;
        let dw_b = load_tensor_f32_checked(stream, &format!("{p}.dwconv.bias"), &[d as u64])?;
        let dwconv = DwConv1dK3TmWeights::from_c_major(&dw_w, Some(&dw_b), d)?;

        let b_norm_w = load_tensor_f32_checked(stream, &format!("{p}.norm.weight"), &[d as u64])?;
        let b_norm_b = load_tensor_f32_checked(stream, &format!("{p}.norm.bias"), &[d as u64])?;
        let pw1_w = load_vocos_storage(
            stream,
            &format!("{p}.pw1.weight"),
            &[d as u64, ff as u64],
            mode,
        )?;
        let pw1_b = load_tensor_f32_checked(stream, &format!("{p}.pw1.bias"), &[ff as u64])?;
        let pw2_w = load_vocos_storage(
            stream,
            &format!("{p}.pw2.weight"),
            &[ff as u64, d as u64],
            mode,
        )?;
        let pw2_b = load_tensor_f32_checked(stream, &format!("{p}.pw2.bias"), &[d as u64])?;
        let gamma = load_tensor_f32_checked(stream, &format!("{p}.gamma"), &[d as u64])?;

        blocks.push(VocosBlockWeights {
            dwconv,
            norm_weight: b_norm_w,
            norm_bias: b_norm_b,
            pw1: VocosLinear {
                rows: ff,
                cols: d,
                weight: pw1_w,
                bias: pw1_b,
            },
            pw2: VocosLinear {
                rows: d,
                cols: ff,
                weight: pw2_w,
                bias: pw2_b,
            },
            gamma,
        });
    }

    let output_norm_weight =
        load_tensor_f32_checked(stream, "a.gen.wav.output_norm.weight", &[d as u64])?;
    let output_norm_bias =
        load_tensor_f32_checked(stream, "a.gen.wav.output_norm.bias", &[d as u64])?;
    let output_w = load_vocos_storage(
        stream,
        "a.gen.wav.output.weight",
        &[d as u64, out_rows as u64],
        mode,
    )?;
    let output_b = load_tensor_f32_checked(stream, "a.gen.wav.output.bias", &[out_rows as u64])?;

    Ok(VocosWeights {
        config: cfg.clone(),
        weight_mode: mode,
        input,
        norm_weight,
        norm_bias,
        blocks,
        output_norm_weight,
        output_norm_bias,
        output: VocosLinear {
            rows: out_rows,
            cols: d,
            weight: output_w,
            bias: output_b,
        },
    })
}

fn package_paths(package: &Package) -> SirenResult<(&Path, &Path)> {
    if package.family != EXPECTED_FAMILY {
        return Err(SirenError::model_invalid(format!(
            "soprano: package family '{}' != expected '{EXPECTED_FAMILY}'",
            package.family
        )));
    }
    let backbone = package.find_file(SOPRANO_BACKBONE_ROLE).ok_or_else(|| {
        SirenError::model_invalid(format!(
            "soprano: package is missing required file '{SOPRANO_BACKBONE_ROLE}'"
        ))
    })?;
    let decoder = package.find_file(SOPRANO_DECODER_ROLE).ok_or_else(|| {
        SirenError::model_invalid(format!(
            "soprano: package is missing required file '{SOPRANO_DECODER_ROLE}'"
        ))
    })?;
    Ok((
        backbone.resolved_path.as_path(),
        decoder.resolved_path.as_path(),
    ))
}

impl SopranoAssets {
    /// Returns the output projection matrix, reusing `token_embd` without copying when tied.
    #[inline]
    pub fn output_proj(&self) -> &WeightMatrix {
        self.output_proj
            .as_ref()
            .unwrap_or_else(|| self.token_embd.as_weight_matrix())
    }

    /// Returns `true` when `output.weight` was absent or aliased `token_embd.weight` so the output head shares `token_embd`.
    #[inline]
    pub fn has_tied_output_proj(&self) -> bool {
        self.output_proj.is_none()
    }

    /// Validates a Soprano package's metadata, tokenizer, and tensor layout without loading weights into RAM.
    pub fn check_package(package: &Package) -> SirenResult<()> {
        let (backbone_path, decoder_path) = package_paths(package)?;
        Self::check_files(backbone_path, decoder_path)
    }

    /// Validates backbone and decoder GGUF metadata, tokenizer, and tensor layout without loading weights into RAM.
    pub fn check_files(backbone_path: &Path, decoder_path: &Path) -> SirenResult<()> {
        let backbone_d_model = {
            let backbone_stream = GgufStream::open(backbone_path)?;
            let backbone_cfg = SopranoBackboneConfig::from_stream(&backbone_stream)?;
            let tokenizer = BpeTokenizer::from_meta(
                &backbone_stream,
                BpePreTokenizer::LowercaseDigitWordPunct,
            )?;
            if tokenizer.vocab_size() > backbone_cfg.vocab_size {
                return Err(SirenError::bad_file(format!(
                    "soprano: tokenizer vocab_size ({}) exceeds backbone vocab_size ({})",
                    tokenizer.vocab_size(),
                    backbone_cfg.vocab_size
                )));
            }
            let _special = resolve_special_tokens(&tokenizer)?;
            check_backbone_tensors(&backbone_stream, &backbone_cfg)?;
            backbone_cfg.d_model
        };

        let decoder_stream = GgufStream::open(decoder_path)?;
        let decoder_cfg = SopranoDecoderConfig::from_stream(&decoder_stream, backbone_d_model)?;
        check_decoder_tensors(&decoder_stream, &decoder_cfg)?;
        Ok(())
    }

    /// Loads a Soprano package using the default F16 Vocos weight mode.
    pub fn load_package(package: &Package) -> SirenResult<Self> {
        Self::load_package_with_mode(package, VocosWeightMode::default())
    }

    /// Loads a Soprano package with an explicit Vocos weight precision mode.
    pub fn load_package_with_mode(
        package: &Package,
        vocos_mode: VocosWeightMode,
    ) -> SirenResult<Self> {
        let (backbone_path, decoder_path) = package_paths(package)?;
        Self::load_files_with_mode(backbone_path, decoder_path, vocos_mode)
    }

    /// Loads Soprano assets directly from backbone and decoder GGUF paths (F16 Vocos weights).
    pub fn load_files(backbone_path: &Path, decoder_path: &Path) -> SirenResult<Self> {
        Self::load_files_with_mode(backbone_path, decoder_path, VocosWeightMode::default())
    }

    /// Loads Soprano assets directly from GGUF paths one tensor at a time with an explicit Vocos weight precision mode.
    pub fn load_files_with_mode(
        backbone_path: &Path,
        decoder_path: &Path,
        vocos_mode: VocosWeightMode,
    ) -> SirenResult<Self> {
        let mut backbone_stream = GgufStream::open(backbone_path)?;
        let backbone_config = SopranoBackboneConfig::from_stream(&backbone_stream)?;
        let tokenizer =
            BpeTokenizer::from_meta(&backbone_stream, BpePreTokenizer::LowercaseDigitWordPunct)?;
        if tokenizer.vocab_size() > backbone_config.vocab_size {
            return Err(SirenError::bad_file(format!(
                "soprano: tokenizer vocab_size ({}) exceeds backbone vocab_size ({})",
                tokenizer.vocab_size(),
                backbone_config.vocab_size
            )));
        }
        let special_tokens = resolve_special_tokens(&tokenizer)?;
        check_backbone_tensors(&backbone_stream, &backbone_config)?;

        // Validate decoder header & tensor table before allocating backbone weights,
        // then close it immediately so only one file is open during streaming weight loads.
        let decoder_config = {
            let decoder_stream = GgufStream::open(decoder_path)?;
            let cfg = SopranoDecoderConfig::from_stream(&decoder_stream, backbone_config.d_model)?;
            check_decoder_tensors(&decoder_stream, &cfg)?;
            cfg
        };

        let token_embd = TokenEmbedding::from_weight_matrix(load_weight_matrix(
            &mut backbone_stream,
            "token_embd.weight",
            backbone_config.d_model,
            backbone_config.vocab_size,
        )?);
        let tied_output = match (
            backbone_stream.tensor_info("output.weight"),
            backbone_stream.tensor_info("token_embd.weight"),
        ) {
            (None, _) => true,
            (Some(out_info), Some(embd_info)) => {
                out_info.offset == embd_info.offset
                    && out_info.dtype == embd_info.dtype
                    && out_info.dims == embd_info.dims
            }
            (Some(_), None) => false,
        };
        let output_proj = if tied_output {
            None
        } else {
            Some(load_weight_matrix(
                &mut backbone_stream,
                "output.weight",
                backbone_config.d_model,
                backbone_config.vocab_size,
            )?)
        };
        let backbone = load_backbone(&mut backbone_stream, &backbone_config)?;
        drop(backbone_stream);

        let mut decoder_stream = GgufStream::open(decoder_path)?;
        let vocos = load_vocos(&mut decoder_stream, &decoder_config, vocos_mode)?;
        drop(decoder_stream);

        Ok(Self {
            backbone_config,
            decoder_config,
            special_tokens,
            tokenizer,
            token_embd,
            backbone,
            output_proj,
            vocos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_embedding_wraps_weight_matrix_and_supports_lookup() {
        let rows = 3usize;
        let cols = 32usize;
        let data: Vec<f32> = (0..rows * cols).map(|i| (i as f32) * 0.25).collect();
        let wm = WeightMatrix::f32(data.clone(), rows, cols).unwrap();
        let emb = TokenEmbedding::from_weight_matrix(wm);
        assert_eq!(emb.vocab_size(), rows);
        assert_eq!(emb.d_model(), cols);
        assert_eq!(emb.as_weight_matrix().rows(), rows);
        assert_eq!(emb.as_weight_matrix().cols(), cols);

        let mut row = vec![0.0f32; cols];
        emb.lookup_row(1, &mut row).unwrap();
        assert_eq!(row, data[cols..2 * cols]);
        assert!(emb.lookup_row(rows, &mut row).is_err());
        assert!(emb.lookup_row(0, &mut row[..cols - 1]).is_err());
    }
}
