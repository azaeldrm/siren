//! Publisher model package loader: `config.json`, `tokenizer.json`,
//! BF16/Q8_0 GGUF weights, and `.safetensors` voice embeddings.

use std::collections::HashMap;
use std::path::Path;

use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};
use siren_core::gguf::{GgufFile, GgufType};
use siren_core::json::{JsonValue, parse_json_bytes};
use siren_core::package::{Package, PackageFile, PackageVoice, read_file_bounded};
use siren_core::safetensors::{SafeDtype, SafetensorsFile};
use siren_core::tokenizer_unigram::UnigramTokenizer;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::kernels::linear_f32;
use siren_cpu::transformer::{
    FfnWeights, NormWeights, RopeStyle, Transformer, TransformerConfig, TransformerLayer,
    WeightMatrix,
};

use super::flow::FlowHead;
use super::mimi::{MimiDecoder, MimiTransformerConfig};
use super::model::PHONON_LATENT_DIM;

const SUPPORTED_ARCH: &str = "GradiumPhononTTSForConditionalGeneration";
const SUPPORTED_MODEL_TYPE: &str = "gradium_phonon_tts";
const SUPPORTED_RATIOS: [usize; 3] = [6, 5, 4];
const SUPPORTED_FRAME_RATE: f64 = 12.5;
const MAX_CONFIG_BYTES: usize = 1024 * 1024;
const MAX_TOKENIZER_BYTES: usize = 16 * 1024 * 1024;

/// Parsed hyperparameters from publisher `config.json`.
#[derive(Debug, Clone, PartialEq)]
pub struct PhononConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub dim_feedforward: usize,
    pub max_period: f32,
    pub flow_dim: usize,
    pub flow_depth: usize,
    pub latent_dim: usize,
    pub flow_time_rms_norm: bool,
    pub backbone_exact_erf: bool,
    pub sample_rate: usize,
    pub frame_rate: f64,
    pub mimi_d_model: usize,
    pub mimi_quantizer_dim: usize,
    pub mimi_ratios: [usize; 3],
    pub mimi_tfm_d_model: usize,
    pub mimi_tfm_num_heads: usize,
    pub mimi_tfm_num_layers: usize,
    pub mimi_tfm_context: usize,
    pub mimi_tfm_max_period: f32,
    pub mimi_tfm_dim_feedforward: usize,
    pub mimi_exact_erf: bool,
    pub eos_threshold: f32,
    pub lsd_decode_steps: usize,
    pub layer_norm_eps: f32,
    pub num_speakers: usize,
    pub num_speakers_vocab_size: usize,
    pub num_speakers_emb_dim: usize,
    pub duration_delta: f32,
    pub duration_delta_emb_dim: usize,
    pub duration_delta_scale: f32,
    pub duration_delta_max_period: f32,
    pub vocab_size: usize,
}

impl PhononConfig {
    /// Returns the matching [`MimiTransformerConfig`].
    pub fn mimi_tfm_config(&self) -> MimiTransformerConfig {
        MimiTransformerConfig {
            d_model: self.mimi_tfm_d_model,
            n_heads: self.mimi_tfm_num_heads,
            n_layers: self.mimi_tfm_num_layers,
            n_ff: self.mimi_tfm_dim_feedforward,
            context: self.mimi_tfm_context,
            rope_theta: self.mimi_tfm_max_period,
            layer_norm_eps: self.layer_norm_eps,
            exact_erf: self.mimi_exact_erf,
        }
    }
}

/// Projected speaker conditioning sequence `[n_frames, d_model]`.
#[derive(Debug, Clone)]
pub struct VoiceEmbedding {
    pub data: Vec<f32>,
    pub n_frames: usize,
    pub d_model: usize,
}

/// Complete loaded publisher model assets shared across sessions.
pub struct PhononAssets {
    pub config: PhononConfig,
    pub tokenizer: UnigramTokenizer,
    /// Row-major `[vocab_size, d_model]`.
    pub token_embd: Vec<f32>,
    pub vocab_size: usize,
    /// Constant conditioning vector `[d_model]`.
    pub cond: Vec<f32>,
    /// Precomputed audio BOS embedding `input_linear(bos_emb) + cond` (`[d_model]`).
    pub audio_bos: Vec<f32>,
    pub voices: HashMap<String, VoiceEmbedding>,
    pub backbone: Transformer,
    pub flow: FlowHead,
    pub mimi: MimiDecoder,
}

fn read_nonempty_bounded(path: &Path, max_bytes: usize, label: &str) -> SirenResult<Vec<u8>> {
    let bytes = read_file_bounded(path, max_bytes, label)?;
    if bytes.is_empty() {
        return Err(SirenError::model_invalid(format!(
            "phonon: {label} is empty"
        )));
    }
    Ok(bytes)
}

fn resolve_voice_file<'a>(
    package: &'a Package,
    voice: &PackageVoice,
) -> SirenResult<&'a PackageFile> {
    if let Some(vf) = package.voice_file(&voice.id)? {
        return Ok(vf);
    }
    let fallback_role = voice_file_role(voice);
    package.find_file(&fallback_role).ok_or_else(|| {
        SirenError::model_invalid(format!(
            "phonon: voice '{}' missing file role '{fallback_role}'",
            voice.id
        ))
    })
}

fn req_obj<'a>(parent: &'a JsonValue, key: &str) -> SirenResult<&'a JsonValue> {
    parent
        .get(key)
        .filter(|v| v.as_object().is_some())
        .ok_or_else(|| SirenError::model_invalid(format!("phonon config: missing object '{key}'")))
}

fn req_usize(parent: &JsonValue, key: &str) -> SirenResult<usize> {
    let v = parent.get(key).and_then(JsonValue::as_u64).ok_or_else(|| {
        SirenError::model_invalid(format!("phonon config: missing integer '{key}'"))
    })?;
    let out = usize::try_from(v)
        .map_err(|_| SirenError::model_invalid(format!("phonon config: '{key}' overflow")))?;
    if out == 0 {
        return Err(SirenError::model_invalid(format!(
            "phonon config: '{key}' must be > 0"
        )));
    }
    Ok(out)
}

fn req_f64(parent: &JsonValue, key: &str) -> SirenResult<f64> {
    let v = parent.get(key).and_then(JsonValue::as_f64).ok_or_else(|| {
        SirenError::model_invalid(format!("phonon config: missing number '{key}'"))
    })?;
    if !v.is_finite() {
        return Err(SirenError::model_invalid(format!(
            "phonon config: '{key}' must be finite"
        )));
    }
    Ok(v)
}

fn req_f32(parent: &JsonValue, key: &str) -> SirenResult<f32> {
    let out = req_f64(parent, key)? as f32;
    if !out.is_finite() {
        return Err(SirenError::model_invalid(format!(
            "phonon config: '{key}' overflows f32"
        )));
    }
    Ok(out)
}

fn req_str<'a>(parent: &'a JsonValue, key: &str) -> SirenResult<&'a str> {
    parent
        .get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| SirenError::model_invalid(format!("phonon config: missing string '{key}'")))
}

fn parse_gelu_exact_erf(parent: &JsonValue, key: &str) -> SirenResult<bool> {
    match parent.get(key).and_then(JsonValue::as_str) {
        Some("erf") => Ok(true),
        Some("tanh") => Ok(false),
        Some(other) => Err(SirenError::model_invalid(format!(
            "phonon config: unsupported '{key}' value '{other}'"
        ))),
        None => Ok(true),
    }
}

/// Parses and validates publisher `config.json`.
pub fn parse_config_json(bytes: &[u8]) -> SirenResult<PhononConfig> {
    let root = parse_json_bytes(bytes).map_err(|e| {
        SirenError::model_invalid(format!("phonon config: invalid JSON: {}", e.message))
    })?;
    if root.as_object().is_none() {
        return Err(SirenError::model_invalid(
            "phonon config: root must be an object",
        ));
    }

    let arch_ok = root
        .get("architectures")
        .and_then(JsonValue::as_array)
        .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some(SUPPORTED_ARCH)));
    let model_type_ok =
        root.get("model_type").and_then(JsonValue::as_str) == Some(SUPPORTED_MODEL_TYPE);
    if !arch_ok && !model_type_ok {
        return Err(SirenError::model_invalid(
            "phonon config: unsupported architecture/model_type",
        ));
    }

    if let Some(fh) = root.get("flow_head_config")
        && let Some(ft) = fh.get("flow_type").and_then(JsonValue::as_str)
        && ft != "lsd"
    {
        return Err(SirenError::model_invalid(format!(
            "phonon config: unsupported flow_type '{ft}' (expected 'lsd')"
        )));
    }

    let flow_lm = req_obj(&root, "flow_lm")?;
    let d_model = req_usize(flow_lm, "d_model")?;
    let num_heads = req_usize(flow_lm, "num_heads")?;
    let num_layers = req_usize(flow_lm, "num_layers")?;
    let dim_feedforward = req_usize(flow_lm, "dim_feedforward")?;
    let max_period = req_f32(flow_lm, "max_period")?;
    let flow_dim = req_usize(flow_lm, "flow_dim")?;
    let flow_depth = req_usize(flow_lm, "flow_depth")?;
    let latent_dim = req_usize(flow_lm, "ldim")?;
    if latent_dim != PHONON_LATENT_DIM {
        return Err(SirenError::model_invalid(format!(
            "phonon config: unsupported flow_lm.ldim {latent_dim} (expected {PHONON_LATENT_DIM})"
        )));
    }
    let flow_time_rms_norm = match req_str(flow_lm, "time_rms_norm")? {
        "rms" => true,
        "std" | "var" => false,
        other => {
            return Err(SirenError::model_invalid(format!(
                "phonon config: unsupported flow_lm.time_rms_norm '{other}'"
            )));
        }
    };
    let backbone_exact_erf = parse_gelu_exact_erf(flow_lm, "gelu")?;
    if !d_model.is_multiple_of(num_heads) || !d_model.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(SirenError::model_invalid(
            "phonon config: d_model must divide by num_heads and Q8_0 block size",
        ));
    }
    if !dim_feedforward.is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(SirenError::model_invalid(
            "phonon config: dim_feedforward must divide by Q8_0 block size",
        ));
    }
    if max_period <= 0.0 {
        return Err(SirenError::model_invalid(
            "phonon config: flow_lm.max_period must be > 0",
        ));
    }

    let mimi = req_obj(&root, "mimi")?;
    let sample_rate = req_usize(mimi, "sample_rate")?;
    let frame_rate = req_f64(mimi, "frame_rate")?;
    if (frame_rate - SUPPORTED_FRAME_RATE).abs() > 1e-6 {
        return Err(SirenError::model_invalid(format!(
            "phonon config: unsupported frame_rate {frame_rate} (expected {SUPPORTED_FRAME_RATE})"
        )));
    }
    let ratios_arr = mimi
        .get("ratios")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SirenError::model_invalid("phonon config: missing mimi.ratios"))?;
    if ratios_arr.len() != SUPPORTED_RATIOS.len() {
        return Err(SirenError::model_invalid(format!(
            "phonon config: unsupported mimi.ratios length {}",
            ratios_arr.len()
        )));
    }
    let mut mimi_ratios = [0usize; 3];
    for (i, slot) in mimi_ratios.iter_mut().enumerate() {
        let r = ratios_arr[i]
            .as_u64()
            .ok_or_else(|| SirenError::model_invalid("phonon config: invalid mimi.ratios entry"))?;
        let r = usize::try_from(r)
            .map_err(|_| SirenError::model_invalid("phonon config: mimi.ratios overflow"))?;
        if r != SUPPORTED_RATIOS[i] {
            return Err(SirenError::model_invalid(format!(
                "phonon config: unsupported mimi.ratios[{i}]={r} (expected {})",
                SUPPORTED_RATIOS[i]
            )));
        }
        *slot = r;
    }
    let mimi_d_model = req_usize(mimi, "dimension")?;
    let mimi_quantizer_dim = req_usize(mimi, "quantizer_dimension")?;
    let mimi_tfm_d_model = req_usize(mimi, "transformer_d_model")?;
    let mimi_tfm_num_heads = req_usize(mimi, "transformer_num_heads")?;
    let mimi_tfm_num_layers = req_usize(mimi, "transformer_num_layers")?;
    let mimi_tfm_context = req_usize(mimi, "transformer_context")?;
    let mimi_tfm_max_period = req_f32(mimi, "transformer_max_period")?;
    let mimi_tfm_dim_feedforward = req_usize(mimi, "transformer_dim_feedforward")?;
    let mimi_exact_erf = parse_gelu_exact_erf(mimi, "gelu")?;

    let eos_threshold = req_f32(&root, "eos_threshold")?;
    let lsd_decode_steps = req_usize(&root, "lsd_decode_steps")?;
    let layer_norm_eps = req_f32(&root, "layer_norm_eps")?;
    if layer_norm_eps <= 0.0 {
        return Err(SirenError::model_invalid(
            "phonon config: layer_norm_eps must be > 0",
        ));
    }

    let num_speakers = usize::try_from(
        root.get("num_speakers")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| SirenError::model_invalid("phonon config: missing num_speakers"))?,
    )
    .map_err(|_| SirenError::model_invalid("phonon config: num_speakers overflow"))?;
    let num_speakers_vocab_size = usize::try_from(
        root.get("num_speakers_vocab_size")
            .and_then(JsonValue::as_u64)
            .unwrap_or(32),
    )
    .map_err(|_| SirenError::model_invalid("phonon config: num_speakers_vocab_size overflow"))?;
    let num_speakers_emb_dim = usize::try_from(
        root.get("num_speakers_embedding_dim")
            .and_then(JsonValue::as_u64)
            .unwrap_or(16),
    )
    .map_err(|_| SirenError::model_invalid("phonon config: num_speakers_embedding_dim overflow"))?;
    if num_speakers >= num_speakers_vocab_size || num_speakers_emb_dim == 0 {
        return Err(SirenError::model_invalid(
            "phonon config: invalid num_speakers configuration",
        ));
    }

    let duration_delta = root
        .get("duration_delta")
        .and_then(JsonValue::as_f64)
        .unwrap_or(0.0) as f32;
    if !duration_delta.is_finite() {
        return Err(SirenError::model_invalid(
            "phonon config: 'duration_delta' must be finite",
        ));
    }
    let duration_delta_emb_dim = req_usize(&root, "duration_delta_embedding_dim")?;
    if duration_delta_emb_dim < 2 || !duration_delta_emb_dim.is_multiple_of(2) {
        return Err(SirenError::model_invalid(
            "phonon config: duration_delta_embedding_dim must be even and >= 2",
        ));
    }
    let duration_delta_scale = req_f32(&root, "duration_delta_scale")?;
    let duration_delta_max_period = req_f32(&root, "duration_delta_max_period")?;
    if duration_delta_max_period <= 0.0 {
        return Err(SirenError::model_invalid(
            "phonon config: duration_delta_max_period must be > 0",
        ));
    }

    let vocab_size = req_usize(&root, "vocab_size")?;

    Ok(PhononConfig {
        d_model,
        num_heads,
        num_layers,
        dim_feedforward,
        max_period,
        flow_dim,
        flow_depth,
        latent_dim,
        flow_time_rms_norm,
        backbone_exact_erf,
        sample_rate,
        frame_rate,
        mimi_d_model,
        mimi_quantizer_dim,
        mimi_ratios,
        mimi_tfm_d_model,
        mimi_tfm_num_heads,
        mimi_tfm_num_layers,
        mimi_tfm_context,
        mimi_tfm_max_period,
        mimi_tfm_dim_feedforward,
        mimi_exact_erf,
        eos_threshold,
        lsd_decode_steps,
        layer_norm_eps,
        num_speakers,
        num_speakers_vocab_size,
        num_speakers_emb_dim,
        duration_delta,
        duration_delta_emb_dim,
        duration_delta_scale,
        duration_delta_max_period,
        vocab_size,
    })
}

/// Resolves the package file role for a voice entry.
pub fn voice_file_role(voice: &PackageVoice) -> String {
    match &voice.file_role {
        Some(role) => role.clone(),
        None => format!("voice.{}", voice.id),
    }
}

fn load_tensor_f32_load_err(gguf: &GgufFile, name: &str) -> SirenResult<Vec<f32>> {
    gguf.tensor_f32(name).map_err(|e| {
        SirenError::model_invalid(format!(
            "phonon: failed reading tensor '{name}': {}",
            e.message
        ))
    })
}

fn check_tensor_dims(
    gguf: &GgufFile,
    name: &str,
    expected_dims: &[u64],
    expected_dtype: Option<GgufType>,
) -> SirenResult<()> {
    gguf.check_tensor_shape(name, expected_dims, expected_dtype)?;
    Ok(())
}

/// Computes the constant conditioning vector `cond` (`[d_model]`).
pub fn compute_condition(gguf: &GgufFile, cfg: &PhononConfig) -> SirenResult<Vec<f32>> {
    let d = cfg.d_model;
    let ns_dim = cfg.num_speakers_emb_dim;
    let ns_vocab = cfg.num_speakers_vocab_size;
    let dur_dim = cfg.duration_delta_emb_dim;

    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.embed.weight",
        &[ns_dim as u64, ns_vocab as u64],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.output_proj.weight",
        &[ns_dim as u64, d as u64],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.duration_delta.output_proj.weight",
        &[dur_dim as u64, d as u64],
        None,
    )?;

    let ns_emb_all = load_tensor_f32_load_err(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.embed.weight",
    )?;
    let ns_row = &ns_emb_all[cfg.num_speakers * ns_dim..(cfg.num_speakers + 1) * ns_dim];
    let ns_proj = load_tensor_f32_load_err(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.output_proj.weight",
    )?;

    let half = dur_dim / 2;
    let denom = (half - 1) as f32;
    let mut dur_vec = vec![0.0f32; dur_dim];
    for i in 0..half {
        let exponent = if denom > 0.0 { i as f32 / denom } else { 0.0 };
        let phase = cfg.duration_delta_scale * cfg.duration_delta
            / cfg.duration_delta_max_period.powf(exponent);
        dur_vec[i] = phase.cos();
        dur_vec[half + i] = phase.sin();
    }
    let dur_proj = load_tensor_f32_load_err(
        gguf,
        "flow_lm.condition_provider.conditioners.duration_delta.output_proj.weight",
    )?;

    let pool = CpuPool::new(1);
    let mut cond_ns = vec![0.0f32; d];
    let mut cond_dur = vec![0.0f32; d];
    linear_f32(&pool, ns_row, &ns_proj, None, 1, ns_dim, d, &mut cond_ns);
    linear_f32(
        &pool,
        &dur_vec,
        &dur_proj,
        None,
        1,
        dur_dim,
        d,
        &mut cond_dur,
    );

    for i in 0..d {
        cond_ns[i] += cond_dur[i];
    }
    Ok(cond_ns)
}

/// Computes `audio_bos = input_linear(bos_emb) + cond` (`[d_model]`).
pub fn compute_audio_bos(
    gguf: &GgufFile,
    cfg: &PhononConfig,
    cond: &[f32],
) -> SirenResult<Vec<f32>> {
    let d = cfg.d_model;
    let ldim = cfg.latent_dim;
    if cond.len() != d {
        return Err(SirenError::model_invalid("phonon: cond length mismatch"));
    }
    check_tensor_dims(gguf, "flow_lm.bos_emb", &[ldim as u64], None)?;
    check_tensor_dims(
        gguf,
        "flow_lm.input_linear.weight",
        &[ldim as u64, d as u64],
        None,
    )?;

    let bos_emb = load_tensor_f32_load_err(gguf, "flow_lm.bos_emb")?;
    let input_lin_w = load_tensor_f32_load_err(gguf, "flow_lm.input_linear.weight")?;
    let pool = CpuPool::new(1);
    let mut out = vec![0.0f32; d];
    linear_f32(
        &pool,
        &bos_emb,
        &input_lin_w,
        Some(cond),
        1,
        ldim,
        d,
        &mut out,
    );
    Ok(out)
}

/// Validates a voice `.safetensors` file without projecting its rows.
pub fn check_voice_safetensors(path: &Path, d_model: usize) -> SirenResult<usize> {
    let st = SafetensorsFile::open(path)?;
    let info = st
        .tensor_info("speaker_wavs")
        .ok_or_else(|| SirenError::model_invalid("phonon voice: missing tensor 'speaker_wavs'"))?;
    if info.dtype != SafeDtype::F32 {
        return Err(SirenError::model_invalid(format!(
            "phonon voice: expected dtype F32, got {}",
            info.dtype.as_str()
        )));
    }
    if info.shape.len() != 3 || info.shape[0] != 1 || info.shape[1] != d_model || info.shape[2] == 0
    {
        return Err(SirenError::model_invalid(format!(
            "phonon voice: expected shape [1, {d_model}, n_frames>=1], got {:?}",
            info.shape
        )));
    }
    Ok(info.shape[2])
}

/// Loads and projects a `.safetensors` voice embedding into `[n_frames, d_model]`.
pub fn load_voice_safetensors(
    path: &Path,
    speaker_proj: &[f32],
    d_model: usize,
) -> SirenResult<VoiceEmbedding> {
    let expected_proj = d_model
        .checked_mul(d_model)
        .ok_or_else(|| SirenError::model_invalid("phonon voice: projection dimension overflow"))?;
    if speaker_proj.len() != expected_proj {
        return Err(SirenError::model_invalid(
            "phonon voice: speaker_proj dimension mismatch",
        ));
    }

    let st = SafetensorsFile::open(path)?;
    let info = st
        .tensor_info("speaker_wavs")
        .ok_or_else(|| SirenError::model_invalid("phonon voice: missing tensor 'speaker_wavs'"))?;
    if info.dtype != SafeDtype::F32 {
        return Err(SirenError::model_invalid(format!(
            "phonon voice: expected dtype F32, got {}",
            info.dtype.as_str()
        )));
    }
    if info.shape.len() != 3 || info.shape[0] != 1 || info.shape[1] != d_model || info.shape[2] == 0
    {
        return Err(SirenError::model_invalid(format!(
            "phonon voice: expected shape [1, {d_model}, n_frames>=1], got {:?}",
            info.shape
        )));
    }
    let n_frames = info.shape[2];
    let raw = st.tensor_f32("speaker_wavs")?;
    let expected_elems = n_frames
        .checked_mul(d_model)
        .ok_or_else(|| SirenError::model_invalid("phonon voice: tensor size overflow"))?;
    if raw.len() != expected_elems {
        return Err(SirenError::model_invalid(format!(
            "phonon voice: tensor element count {} != expected {expected_elems}",
            raw.len()
        )));
    }

    // Transpose [1, d_model, n_frames] -> [n_frames, d_model].
    let mut transposed = vec![0.0f32; expected_elems];
    for c in 0..d_model {
        let src_row = &raw[c * n_frames..(c + 1) * n_frames];
        for t in 0..n_frames {
            transposed[t * d_model + c] = src_row[t];
        }
    }

    let pool = CpuPool::new(1);
    let mut projected = vec![0.0f32; expected_elems];
    linear_f32(
        &pool,
        &transposed,
        speaker_proj,
        None,
        n_frames,
        d_model,
        d_model,
        &mut projected,
    );

    Ok(VoiceEmbedding {
        data: projected,
        n_frames,
        d_model,
    })
}

fn load_q8_0_weight(
    gguf: &GgufFile,
    name: &str,
    cols: usize,
    rows: usize,
) -> SirenResult<WeightMatrix> {
    check_tensor_dims(
        gguf,
        name,
        &[cols as u64, rows as u64],
        Some(GgufType::Q8_0),
    )?;
    let bytes = gguf.tensor_bytes(name).map_err(|e| {
        SirenError::model_invalid(format!("phonon: failed reading '{name}': {}", e.message))
    })?;
    WeightMatrix::q8_0(bytes.to_vec(), rows, cols).map_err(|e| SirenError::model_invalid(e.message))
}

fn load_backbone(gguf: &GgufFile, cfg: &PhononConfig) -> SirenResult<Transformer> {
    let d = cfg.d_model;
    let ff = cfg.dim_feedforward;
    let q8_chunk_bytes = d
        .checked_mul(d / Q8_0_BLOCK_ELEMS)
        .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
        .ok_or_else(|| SirenError::model_invalid("phonon: Q8_0 slice overflow"))?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for il in 0..cfg.num_layers {
        let p = format!("flow_lm.transformer.layers.{il}");
        check_tensor_dims(gguf, &format!("{p}.norm1.weight"), &[d as u64], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm1.bias"), &[d as u64], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.weight"), &[d as u64], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.bias"), &[d as u64], None)?;

        let ln1_w = load_tensor_f32_load_err(gguf, &format!("{p}.norm1.weight"))?;
        let ln1_b = load_tensor_f32_load_err(gguf, &format!("{p}.norm1.bias"))?;
        let ln2_w = load_tensor_f32_load_err(gguf, &format!("{p}.norm2.weight"))?;
        let ln2_b = load_tensor_f32_load_err(gguf, &format!("{p}.norm2.bias"))?;

        let qkv_name = format!("{p}.self_attn.in_proj.weight");
        check_tensor_dims(
            gguf,
            &qkv_name,
            &[d as u64, (d * 3) as u64],
            Some(GgufType::Q8_0),
        )?;
        let qkv_bytes = gguf
            .tensor_bytes(&qkv_name)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        if qkv_bytes.len() != q8_chunk_bytes * 3 {
            return Err(SirenError::model_invalid(format!(
                "phonon: tensor '{qkv_name}' byte len {} != expected {}",
                qkv_bytes.len(),
                q8_chunk_bytes * 3
            )));
        }

        let wq = WeightMatrix::q8_0(qkv_bytes[..q8_chunk_bytes].to_vec(), d, d)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        let wk = WeightMatrix::q8_0(qkv_bytes[q8_chunk_bytes..q8_chunk_bytes * 2].to_vec(), d, d)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        let wv = WeightMatrix::q8_0(qkv_bytes[q8_chunk_bytes * 2..].to_vec(), d, d)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        let wo = load_q8_0_weight(gguf, &format!("{p}.self_attn.out_proj.weight"), d, d)?;
        let ffn_up = load_q8_0_weight(gguf, &format!("{p}.linear1.weight"), d, ff)?;
        let ffn_down = load_q8_0_weight(gguf, &format!("{p}.linear2.weight"), ff, d)?;

        layers.push(TransformerLayer {
            attn_norm: NormWeights::LayerNorm {
                weight: ln1_w,
                bias: ln1_b,
                eps: cfg.layer_norm_eps,
            },
            wq,
            wk,
            wv,
            wo,
            bq: None,
            bk: None,
            bv: None,
            bo: None,
            q_norm: None,
            k_norm: None,
            attn_scale: None,
            ffn_norm: NormWeights::LayerNorm {
                weight: ln2_w,
                bias: ln2_b,
                eps: cfg.layer_norm_eps,
            },
            ffn: FfnWeights::Gelu {
                up: ffn_up,
                down: ffn_down,
                exact_erf: cfg.backbone_exact_erf,
            },
            ffn_scale: None,
        });
    }

    check_tensor_dims(gguf, "flow_lm.out_norm.weight", &[d as u64], None)?;
    check_tensor_dims(gguf, "flow_lm.out_norm.bias", &[d as u64], None)?;
    let final_norm = NormWeights::LayerNorm {
        weight: load_tensor_f32_load_err(gguf, "flow_lm.out_norm.weight")?,
        bias: load_tensor_f32_load_err(gguf, "flow_lm.out_norm.bias")?,
        eps: cfg.layer_norm_eps,
    };

    let tcfg = TransformerConfig {
        d_model: d,
        n_heads: cfg.num_heads,
        n_kv_heads: cfg.num_heads,
        head_dim: d / cfg.num_heads,
        n_ff: ff,
        max_seq_len: 512,
        rope_theta: cfg.max_period,
        rope_style: RopeStyle::Normal,
        sliding_window: None,
    };
    Transformer::new(tcfg, layers, Some(final_norm))
        .map_err(|e| SirenError::model_invalid(e.message))
}

fn check_gguf_layout(gguf: &GgufFile, cfg: &PhononConfig) -> SirenResult<()> {
    let d = cfg.d_model as u64;
    let ff = cfg.dim_feedforward as u64;
    let ldim = cfg.latent_dim as u64;
    let vocab = cfg.vocab_size as u64;

    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight",
        &[d, vocab],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight",
        &[d, d],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.embed.weight",
        &[
            cfg.num_speakers_emb_dim as u64,
            cfg.num_speakers_vocab_size as u64,
        ],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.num_speakers.output_proj.weight",
        &[cfg.num_speakers_emb_dim as u64, d],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.condition_provider.conditioners.duration_delta.output_proj.weight",
        &[cfg.duration_delta_emb_dim as u64, d],
        None,
    )?;
    check_tensor_dims(gguf, "flow_lm.bos_emb", &[ldim], None)?;
    check_tensor_dims(gguf, "flow_lm.input_linear.weight", &[ldim, d], None)?;
    check_tensor_dims(gguf, "flow_lm.out_norm.weight", &[d], None)?;
    check_tensor_dims(gguf, "flow_lm.out_norm.bias", &[d], None)?;
    check_tensor_dims(gguf, "flow_lm.out_eos.weight", &[d, 1], None)?;
    check_tensor_dims(gguf, "flow_lm.out_eos.bias", &[1], None)?;
    check_tensor_dims(gguf, "flow_lm.emb_mean", &[ldim], None)?;
    check_tensor_dims(gguf, "flow_lm.emb_std", &[ldim], None)?;

    for il in 0..cfg.num_layers {
        let p = format!("flow_lm.transformer.layers.{il}");
        check_tensor_dims(gguf, &format!("{p}.norm1.weight"), &[d], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm1.bias"), &[d], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.weight"), &[d], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.bias"), &[d], None)?;
        check_tensor_dims(
            gguf,
            &format!("{p}.self_attn.in_proj.weight"),
            &[d, d * 3],
            Some(GgufType::Q8_0),
        )?;
        check_tensor_dims(
            gguf,
            &format!("{p}.self_attn.out_proj.weight"),
            &[d, d],
            Some(GgufType::Q8_0),
        )?;
        check_tensor_dims(
            gguf,
            &format!("{p}.linear1.weight"),
            &[d, ff],
            Some(GgufType::Q8_0),
        )?;
        check_tensor_dims(
            gguf,
            &format!("{p}.linear2.weight"),
            &[ff, d],
            Some(GgufType::Q8_0),
        )?;
    }

    let fdim = cfg.flow_dim as u64;
    let fdim_2 = fdim
        .checked_mul(2)
        .ok_or_else(|| SirenError::model_invalid("phonon: flow_dim * 2 overflow"))?;
    let fdim_3 = fdim
        .checked_mul(3)
        .ok_or_else(|| SirenError::model_invalid("phonon: flow_dim * 3 overflow"))?;
    check_tensor_dims(
        gguf,
        "flow_lm.flow_net.input_proj.weight",
        &[ldim, fdim],
        None,
    )?;
    check_tensor_dims(gguf, "flow_lm.flow_net.input_proj.bias", &[fdim], None)?;
    check_tensor_dims(gguf, "flow_lm.flow_net.cond_embed.weight", &[d, fdim], None)?;
    check_tensor_dims(gguf, "flow_lm.flow_net.cond_embed.bias", &[fdim], None)?;
    for i in 0..2 {
        let freq_name = format!("flow_lm.flow_net.time_embed.{i}.freqs");
        let freq_info = gguf.tensor_info(&freq_name).ok_or_else(|| {
            SirenError::model_invalid(format!("phonon: missing tensor '{freq_name}'"))
        })?;
        if freq_info.dims.len() != 1 || freq_info.dims[0] == 0 {
            return Err(SirenError::model_invalid(format!(
                "phonon: tensor '{freq_name}' invalid shape {:?}",
                freq_info.dims
            )));
        }
        let n_emb = freq_info.dims[0]
            .checked_mul(2)
            .ok_or_else(|| SirenError::model_invalid("phonon: time_embed freqs overflow"))?;
        check_tensor_dims(
            gguf,
            &format!("flow_lm.flow_net.time_embed.{i}.mlp.0.weight"),
            &[n_emb, fdim],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("flow_lm.flow_net.time_embed.{i}.mlp.0.bias"),
            &[fdim],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("flow_lm.flow_net.time_embed.{i}.mlp.2.weight"),
            &[fdim, fdim],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("flow_lm.flow_net.time_embed.{i}.mlp.2.bias"),
            &[fdim],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("flow_lm.flow_net.time_embed.{i}.mlp.3.alpha"),
            &[fdim],
            None,
        )?;
    }
    for il in 0..cfg.flow_depth {
        let p = format!("flow_lm.flow_net.res_blocks.{il}");
        check_tensor_dims(gguf, &format!("{p}.in_ln.weight"), &[fdim], None)?;
        check_tensor_dims(gguf, &format!("{p}.in_ln.bias"), &[fdim], None)?;
        check_tensor_dims(
            gguf,
            &format!("{p}.adaLN_modulation.1.weight"),
            &[fdim, fdim_3],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("{p}.adaLN_modulation.1.bias"),
            &[fdim_3],
            None,
        )?;
        check_tensor_dims(gguf, &format!("{p}.mlp.0.weight"), &[fdim, fdim], None)?;
        check_tensor_dims(gguf, &format!("{p}.mlp.0.bias"), &[fdim], None)?;
        check_tensor_dims(gguf, &format!("{p}.mlp.2.weight"), &[fdim, fdim], None)?;
        check_tensor_dims(gguf, &format!("{p}.mlp.2.bias"), &[fdim], None)?;
    }
    check_tensor_dims(
        gguf,
        "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
        &[fdim, fdim_2],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias",
        &[fdim_2],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.flow_net.final_layer.linear.weight",
        &[fdim, ldim],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "flow_lm.flow_net.final_layer.linear.bias",
        &[ldim],
        None,
    )?;

    let md = cfg.mimi_tfm_d_model as u64;
    let mff = cfg.mimi_tfm_dim_feedforward as u64;
    check_tensor_dims(
        gguf,
        "mimi.quantizer.output_proj.weight",
        &[1, ldim, md],
        None,
    )?;
    check_tensor_dims(
        gguf,
        "mimi.upsample.convtr.convtr.weight",
        &[32, 1, md],
        None,
    )?;
    for il in 0..cfg.mimi_tfm_num_layers {
        let p = format!("mimi.decoder_transformer.transformer.layers.{il}");
        check_tensor_dims(gguf, &format!("{p}.norm1.weight"), &[md], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm1.bias"), &[md], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.weight"), &[md], None)?;
        check_tensor_dims(gguf, &format!("{p}.norm2.bias"), &[md], None)?;
        check_tensor_dims(gguf, &format!("{p}.layer_scale_1.scale"), &[md], None)?;
        check_tensor_dims(gguf, &format!("{p}.layer_scale_2.scale"), &[md], None)?;
        check_tensor_dims(
            gguf,
            &format!("{p}.self_attn.in_proj.weight"),
            &[md, md * 3],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("{p}.self_attn.out_proj.weight"),
            &[md, md],
            None,
        )?;
        check_tensor_dims(gguf, &format!("{p}.linear1.weight"), &[md, mff], None)?;
        check_tensor_dims(gguf, &format!("{p}.linear2.weight"), &[mff, md], None)?;
    }

    let conv_in_info = gguf
        .tensor_info("mimi.decoder.model.0.conv.weight")
        .ok_or_else(|| {
            SirenError::model_invalid("phonon: missing tensor 'mimi.decoder.model.0.conv.weight'")
        })?;
    if conv_in_info.dims.len() != 3
        || conv_in_info.dims[0] == 0
        || conv_in_info.dims[1] != md
        || conv_in_info.dims[2] == 0
    {
        return Err(SirenError::model_invalid(format!(
            "phonon: tensor 'mimi.decoder.model.0.conv.weight' invalid shape {:?}",
            conv_in_info.dims
        )));
    }
    let mut c_cur = conv_in_info.dims[2];
    check_tensor_dims(gguf, "mimi.decoder.model.0.conv.bias", &[c_cur], None)?;

    for (i, &ratio) in cfg.mimi_ratios.iter().enumerate() {
        let scale_idx = 2 + 3 * i;
        let res_idx = 3 + 3 * i;
        let scale_w = format!("mimi.decoder.model.{scale_idx}.convtr.weight");
        let info = gguf.tensor_info(&scale_w).ok_or_else(|| {
            SirenError::model_invalid(format!("phonon: missing tensor '{scale_w}'"))
        })?;
        if info.dims.len() != 3
            || info.dims[0] != (ratio as u64) * 2
            || info.dims[1] == 0
            || info.dims[2] != c_cur
        {
            return Err(SirenError::model_invalid(format!(
                "phonon: tensor '{scale_w}' invalid shape {:?} (expected [{}, >0, {c_cur}])",
                info.dims,
                (ratio as u64) * 2
            )));
        }
        let c_out = info.dims[1];
        check_tensor_dims(
            gguf,
            &format!("mimi.decoder.model.{scale_idx}.convtr.bias"),
            &[c_out],
            None,
        )?;

        let res1_w = format!("mimi.decoder.model.{res_idx}.block.1.conv.weight");
        let res1_info = gguf.tensor_info(&res1_w).ok_or_else(|| {
            SirenError::model_invalid(format!("phonon: missing tensor '{res1_w}'"))
        })?;
        if res1_info.dims.len() != 3
            || res1_info.dims[0] == 0
            || res1_info.dims[1] != c_out
            || res1_info.dims[2] == 0
        {
            return Err(SirenError::model_invalid(format!(
                "phonon: tensor '{res1_w}' invalid shape {:?}",
                res1_info.dims
            )));
        }
        let c_res = res1_info.dims[2];
        check_tensor_dims(
            gguf,
            &format!("mimi.decoder.model.{res_idx}.block.1.conv.bias"),
            &[c_res],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("mimi.decoder.model.{res_idx}.block.3.conv.weight"),
            &[1, c_res, c_out],
            None,
        )?;
        check_tensor_dims(
            gguf,
            &format!("mimi.decoder.model.{res_idx}.block.3.conv.bias"),
            &[c_out],
            None,
        )?;
        c_cur = c_out;
    }

    let conv_out_info = gguf
        .tensor_info("mimi.decoder.model.11.conv.weight")
        .ok_or_else(|| {
            SirenError::model_invalid("phonon: missing tensor 'mimi.decoder.model.11.conv.weight'")
        })?;
    if conv_out_info.dims.len() != 3
        || conv_out_info.dims[0] == 0
        || conv_out_info.dims[1] != c_cur
        || conv_out_info.dims[2] != 1
    {
        return Err(SirenError::model_invalid(format!(
            "phonon: tensor 'mimi.decoder.model.11.conv.weight' invalid shape {:?}",
            conv_out_info.dims
        )));
    }
    check_tensor_dims(gguf, "mimi.decoder.model.11.conv.bias", &[1], None)?;
    Ok(())
}

impl PhononAssets {
    /// Validates package manifest roles, config, tokenizer, GGUF headers, and voice headers
    /// without dequantizing weights or allocating runtime scratch buffers.
    pub fn check_package(package: &Package) -> SirenResult<()> {
        if package.family != "phonon" {
            return Err(SirenError::model_invalid(format!(
                "phonon: package family '{}' does not match 'phonon'",
                package.family
            )));
        }
        let model_file = package.find_file("model").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'model'")
        })?;
        let config_file = package.find_file("config").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'config'")
        })?;
        let tok_file = package.find_file("tokenizer").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'tokenizer'")
        })?;

        let cfg_bytes =
            read_nonempty_bounded(&config_file.resolved_path, MAX_CONFIG_BYTES, "config")?;
        let cfg = parse_config_json(&cfg_bytes)?;

        let tok_bytes =
            read_nonempty_bounded(&tok_file.resolved_path, MAX_TOKENIZER_BYTES, "tokenizer")?;
        let _tok = UnigramTokenizer::from_hf_json(&tok_bytes)
            .map_err(|e| SirenError::model_invalid(format!("phonon tokenizer: {}", e.message)))?;

        let gguf = GgufFile::open(&model_file.resolved_path)
            .map_err(|e| SirenError::model_invalid(format!("phonon model: {}", e.message)))?;
        check_gguf_layout(&gguf, &cfg)?;

        for voice in &package.voices {
            let vf = resolve_voice_file(package, voice)?;
            check_voice_safetensors(&vf.resolved_path, cfg.d_model)?;
        }
        Ok(())
    }

    /// Loads the complete publisher model package into memory.
    pub fn load_package(package: &Package) -> SirenResult<Self> {
        if package.family != "phonon" {
            return Err(SirenError::model_invalid(format!(
                "phonon: package family '{}' does not match 'phonon'",
                package.family
            )));
        }
        let model_file = package.find_file("model").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'model'")
        })?;
        let config_file = package.find_file("config").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'config'")
        })?;
        let tok_file = package.find_file("tokenizer").ok_or_else(|| {
            SirenError::model_invalid("phonon: missing required file role 'tokenizer'")
        })?;

        let cfg_bytes =
            read_nonempty_bounded(&config_file.resolved_path, MAX_CONFIG_BYTES, "config")?;
        let config = parse_config_json(&cfg_bytes)?;

        let tok_bytes =
            read_nonempty_bounded(&tok_file.resolved_path, MAX_TOKENIZER_BYTES, "tokenizer")?;
        let tokenizer = UnigramTokenizer::from_hf_json(&tok_bytes)
            .map_err(|e| SirenError::model_invalid(format!("phonon tokenizer: {}", e.message)))?;

        let gguf = GgufFile::open(&model_file.resolved_path)
            .map_err(|e| SirenError::model_invalid(format!("phonon model: {}", e.message)))?;
        check_gguf_layout(&gguf, &config)?;

        let cond = compute_condition(&gguf, &config)?;
        let audio_bos = compute_audio_bos(&gguf, &config, &cond)?;
        let token_embd = load_tensor_f32_load_err(
            &gguf,
            "flow_lm.condition_provider.conditioners.transcript_in_segment.embed.weight",
        )?;
        let speaker_proj = load_tensor_f32_load_err(
            &gguf,
            "flow_lm.condition_provider.conditioners.speaker_wavs.output_proj.weight",
        )?;

        let mut voices = HashMap::with_capacity(package.voices.len());
        for voice in &package.voices {
            let vf = resolve_voice_file(package, voice)?;
            let emb = load_voice_safetensors(&vf.resolved_path, &speaker_proj, config.d_model)?;
            voices.insert(voice.id.clone(), emb);
        }

        let backbone = load_backbone(&gguf, &config)?;
        let flow = FlowHead::from_publisher_gguf(
            &gguf,
            cond.clone(),
            config.eos_threshold,
            config.lsd_decode_steps,
            config.flow_time_rms_norm,
        )
        .map_err(|e| SirenError::model_invalid(e.message))?;
        let mimi = MimiDecoder::from_publisher_gguf(&gguf, config.mimi_tfm_config())
            .map_err(|e| SirenError::model_invalid(e.message))?;

        Ok(Self {
            vocab_size: config.vocab_size,
            config,
            tokenizer,
            token_embd,
            cond,
            audio_bos,
            voices,
            backbone,
            flow,
            mimi,
        })
    }
}
