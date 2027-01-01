//! Full streaming Mimi decoder: latent denorm/projection, depthwise upsample,
//! 2-layer sliding-window causal transformer, and causal SEANet stack.

use std::time::Instant;

use siren_core::gguf::GgufFile;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::transformer::{
    FfnWeights, KvCache, NormWeights, RopeStyle, Transformer, TransformerConfig, TransformerLayer,
    TransformerScratch, WeightMatrix,
};

use super::seanet::{
    SeanetDecoder, SeanetState, UpsampleState, transpose_ct_to_tc, transpose_tc_to_ct,
};

/// Default Mimi decoder transformer hyperparameters.
pub const DEFAULT_MIMI_D_MODEL: usize = 512;
pub const DEFAULT_MIMI_N_HEADS: usize = 8;
pub const DEFAULT_MIMI_N_LAYERS: usize = 2;
pub const DEFAULT_MIMI_N_FF: usize = 2048;
pub const DEFAULT_MIMI_CONTEXT: usize = 250;
pub const DEFAULT_MIMI_ROPE_THETA: f32 = 10_000.0;
pub const DEFAULT_MIMI_LN_EPS: f32 = 1e-5;

/// Configuration for the streaming Mimi decoder transformer stack.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MimiTransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub n_ff: usize,
    pub context: usize,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
    pub exact_erf: bool,
}

impl Default for MimiTransformerConfig {
    fn default() -> Self {
        Self {
            d_model: DEFAULT_MIMI_D_MODEL,
            n_heads: DEFAULT_MIMI_N_HEADS,
            n_layers: DEFAULT_MIMI_N_LAYERS,
            n_ff: DEFAULT_MIMI_N_FF,
            context: DEFAULT_MIMI_CONTEXT,
            rope_theta: DEFAULT_MIMI_ROPE_THETA,
            layer_norm_eps: DEFAULT_MIMI_LN_EPS,
            exact_erf: true,
        }
    }
}

/// Optional per-stage elapsed durations from [`MimiDecoder::decode_frames_timed`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MimiTimings {
    pub quant_up_ms: f64,
    pub tfm_ms: f64,
    pub seanet_ms: f64,
}

/// Reusable streaming state for [`MimiDecoder`].
pub struct MimiState {
    pub upsample: UpsampleState,
    pub tfm_kv: KvCache,
    pub tfm_scratch: TransformerScratch,
    pub seanet: SeanetState,
    q_ct: Vec<f32>,
    up_ct: Vec<f32>,
    up_tc: Vec<f32>,
    tfm_out_tc: Vec<f32>,
    tfm_out_ct: Vec<f32>,
}

impl MimiState {
    /// Creates zero-initialized streaming state sized for `decoder`.
    pub fn new(decoder: &MimiDecoder) -> Self {
        let max_up_tokens = decoder.seanet.upsample_stride().saturating_mul(8);
        Self {
            upsample: decoder.seanet.new_upsample_state(),
            tfm_kv: decoder.tfm.new_kv_cache_with_capacity(max_up_tokens),
            tfm_scratch: decoder.tfm.new_scratch(max_up_tokens),
            seanet: decoder.seanet.new_seanet_state(),
            q_ct: Vec::new(),
            up_ct: Vec::new(),
            up_tc: Vec::new(),
            tfm_out_tc: Vec::new(),
            tfm_out_ct: Vec::new(),
        }
    }

    /// Resets all streaming caches and convolution tails without freeing buffers.
    pub fn reset(&mut self) {
        self.upsample.reset();
        self.tfm_kv.reset();
        self.seanet.reset();
    }
}

/// Full streaming Mimi waveform decoder.
pub struct MimiDecoder {
    seanet: SeanetDecoder,
    tfm: Transformer,
}

fn load_1d(gguf: &GgufFile, name: &str, expected: usize) -> SirenResult<Vec<f32>> {
    gguf.read_tensor_1d(name, Some(expected))
}

fn load_2d(
    gguf: &GgufFile,
    name: &str,
    expected_in: usize,
    expected_out: usize,
) -> SirenResult<Vec<f32>> {
    let (data, _, _) = gguf.read_tensor_2d(name, Some(expected_in), Some(expected_out))?;
    Ok(data)
}

fn build_tfm_config(cfg: MimiTransformerConfig) -> SirenResult<TransformerConfig> {
    if cfg.d_model == 0 || cfg.n_heads == 0 || cfg.n_layers == 0 || cfg.n_ff == 0 {
        return Err(SirenError::model_invalid(
            "mimi: transformer dimensions must be non-zero",
        ));
    }
    if !cfg.d_model.is_multiple_of(cfg.n_heads) {
        return Err(SirenError::model_invalid(format!(
            "mimi: d_model {} not divisible by n_heads {}",
            cfg.d_model, cfg.n_heads
        )));
    }
    if cfg.context == 0 {
        return Err(SirenError::model_invalid(
            "mimi: transformer context window must be > 0",
        ));
    }
    Ok(TransformerConfig {
        d_model: cfg.d_model,
        n_heads: cfg.n_heads,
        n_kv_heads: cfg.n_heads,
        head_dim: cfg.d_model / cfg.n_heads,
        n_ff: cfg.n_ff,
        max_seq_len: cfg.context.max(256),
        rope_theta: cfg.rope_theta,
        rope_style: RopeStyle::Normal,
        sliding_window: Some(cfg.context),
    })
}

fn ensure_len(buf: &mut Vec<f32>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
}

impl MimiDecoder {
    /// Constructs a [`MimiDecoder`] from validated subcomponents.
    pub fn new(seanet: SeanetDecoder, tfm: Transformer) -> SirenResult<Self> {
        if seanet.d_model() != tfm.config().d_model {
            return Err(SirenError::invalid_use(format!(
                "mimi: seanet d_model {} != transformer d_model {}",
                seanet.d_model(),
                tfm.config().d_model
            )));
        }
        Ok(Self { seanet, tfm })
    }

    /// Loads [`MimiDecoder`] from a publisher GGUF archive (`mimi.*` BF16 tensors).
    pub fn from_publisher_gguf(gguf: &GgufFile, cfg: MimiTransformerConfig) -> SirenResult<Self> {
        let seanet = SeanetDecoder::from_publisher_gguf(gguf)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        let tcfg = build_tfm_config(cfg)?;
        let d = cfg.d_model;
        let ff = cfg.n_ff;
        let d_sq = d
            .checked_mul(d)
            .ok_or_else(|| SirenError::model_invalid("mimi: dimension overflow"))?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let p = format!("mimi.decoder_transformer.transformer.layers.{il}");
            let ln1_w = load_1d(gguf, &format!("{p}.norm1.weight"), d)?;
            let ln1_b = load_1d(gguf, &format!("{p}.norm1.bias"), d)?;
            let ln2_w = load_1d(gguf, &format!("{p}.norm2.weight"), d)?;
            let ln2_b = load_1d(gguf, &format!("{p}.norm2.bias"), d)?;
            let ls1 = load_1d(gguf, &format!("{p}.layer_scale_1.scale"), d)?;
            let ls2 = load_1d(gguf, &format!("{p}.layer_scale_2.scale"), d)?;

            let qkv = load_2d(gguf, &format!("{p}.self_attn.in_proj.weight"), d, d * 3)?;
            let wq = WeightMatrix::f32(qkv[..d_sq].to_vec(), d, d)?;
            let wk = WeightMatrix::f32(qkv[d_sq..2 * d_sq].to_vec(), d, d)?;
            let wv = WeightMatrix::f32(qkv[2 * d_sq..3 * d_sq].to_vec(), d, d)?;
            let wo = WeightMatrix::f32(
                load_2d(gguf, &format!("{p}.self_attn.out_proj.weight"), d, d)?,
                d,
                d,
            )?;
            let ffn_up =
                WeightMatrix::f32(load_2d(gguf, &format!("{p}.linear1.weight"), d, ff)?, ff, d)?;
            let ffn_down =
                WeightMatrix::f32(load_2d(gguf, &format!("{p}.linear2.weight"), ff, d)?, d, ff)?;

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
                attn_scale: Some(ls1),
                ffn_norm: NormWeights::LayerNorm {
                    weight: ln2_w,
                    bias: ln2_b,
                    eps: cfg.layer_norm_eps,
                },
                ffn: FfnWeights::Gelu {
                    up: ffn_up,
                    down: ffn_down,
                    exact_erf: cfg.exact_erf,
                },
                ffn_scale: Some(ls2),
            });
        }

        let tfm = Transformer::new(tcfg, layers, None)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        Self::new(seanet, tfm)
    }

    /// Loads [`MimiDecoder`] from a split F32 reference archive (`a.gen.wav.*` tensors).
    pub fn from_split_gguf(gguf: &GgufFile, cfg: MimiTransformerConfig) -> SirenResult<Self> {
        let seanet =
            SeanetDecoder::from_gguf(gguf).map_err(|e| SirenError::model_invalid(e.message))?;
        let tcfg = build_tfm_config(cfg)?;
        let d = cfg.d_model;
        let ff = cfg.n_ff;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for il in 0..cfg.n_layers {
            let p = format!("a.gen.wav.tfm.blk.{il}");
            let ln1_w = load_1d(gguf, &format!("{p}.ln1.weight"), d)?;
            let ln1_b = load_1d(gguf, &format!("{p}.ln1.bias"), d)?;
            let ln2_w = load_1d(gguf, &format!("{p}.ln2.weight"), d)?;
            let ln2_b = load_1d(gguf, &format!("{p}.ln2.bias"), d)?;
            let ls1 = load_1d(gguf, &format!("{p}.ls1.weight"), d)?;
            let ls2 = load_1d(gguf, &format!("{p}.ls2.weight"), d)?;
            let wq = WeightMatrix::f32(load_2d(gguf, &format!("{p}.attn_q.weight"), d, d)?, d, d)?;
            let wk = WeightMatrix::f32(load_2d(gguf, &format!("{p}.attn_k.weight"), d, d)?, d, d)?;
            let wv = WeightMatrix::f32(load_2d(gguf, &format!("{p}.attn_v.weight"), d, d)?, d, d)?;
            let wo =
                WeightMatrix::f32(load_2d(gguf, &format!("{p}.attn_out.weight"), d, d)?, d, d)?;
            let ffn_up =
                WeightMatrix::f32(load_2d(gguf, &format!("{p}.ffn_up.weight"), d, ff)?, ff, d)?;
            let ffn_down = WeightMatrix::f32(
                load_2d(gguf, &format!("{p}.ffn_down.weight"), ff, d)?,
                d,
                ff,
            )?;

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
                attn_scale: Some(ls1),
                ffn_norm: NormWeights::LayerNorm {
                    weight: ln2_w,
                    bias: ln2_b,
                    eps: cfg.layer_norm_eps,
                },
                ffn: FfnWeights::Gelu {
                    up: ffn_up,
                    down: ffn_down,
                    exact_erf: cfg.exact_erf,
                },
                ffn_scale: Some(ls2),
            });
        }

        let tfm = Transformer::new(tcfg, layers, None)
            .map_err(|e| SirenError::model_invalid(e.message))?;
        Self::new(seanet, tfm)
    }

    #[inline]
    pub fn seanet(&self) -> &SeanetDecoder {
        &self.seanet
    }

    #[inline]
    pub fn transformer(&self) -> &Transformer {
        &self.tfm
    }

    #[inline]
    pub fn d_latent(&self) -> usize {
        self.seanet.d_latent()
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.seanet.d_model()
    }

    #[inline]
    pub fn samples_per_frame(&self) -> usize {
        self.seanet.samples_per_frame()
    }

    /// Allocates zero-initialized streaming state for this decoder.
    pub fn new_state(&self) -> MimiState {
        MimiState::new(self)
    }

    /// Decodes `n_frames` latent frames (`[n_frames, d_latent]`) into clamped PCM samples.
    pub fn decode_frames(
        &self,
        pool: &CpuPool,
        feats: &[f32],
        n_frames: usize,
        state: &mut MimiState,
    ) -> SirenResult<Vec<f32>> {
        let (audio, _) = self.decode_frames_timed(pool, feats, n_frames, state)?;
        Ok(audio)
    }

    /// Decodes `n_frames` latent frames and records per-stage wall timings.
    pub fn decode_frames_timed(
        &self,
        pool: &CpuPool,
        feats: &[f32],
        n_frames: usize,
        state: &mut MimiState,
    ) -> SirenResult<(Vec<f32>, MimiTimings)> {
        let d_latent = self.seanet.d_latent();
        let d_model = self.seanet.d_model();
        let expected_in = n_frames
            .checked_mul(d_latent)
            .ok_or_else(|| SirenError::invalid_use("mimi: input size overflow"))?;
        if feats.len() != expected_in {
            return Err(SirenError::invalid_use(format!(
                "mimi: feats length {} != expected {expected_in}",
                feats.len()
            )));
        }
        if n_frames == 0 {
            return Ok((Vec::new(), MimiTimings::default()));
        }

        let t0 = Instant::now();
        let q_tc = self.seanet.denorm_and_quant_out(pool, feats, n_frames)?;
        let q_elems = n_frames
            .checked_mul(d_model)
            .ok_or_else(|| SirenError::invalid_use("mimi: quant buffer overflow"))?;
        ensure_len(&mut state.q_ct, q_elems);
        transpose_tc_to_ct(&q_tc, n_frames, d_model, &mut state.q_ct[..q_elems]);

        let t_up = n_frames
            .checked_mul(self.seanet.upsample_stride())
            .ok_or_else(|| SirenError::invalid_use("mimi: upsample length overflow"))?;
        let up_elems = t_up
            .checked_mul(d_model)
            .ok_or_else(|| SirenError::invalid_use("mimi: upsample buffer overflow"))?;
        ensure_len(&mut state.up_ct, up_elems);
        self.seanet.upsample_step_into(
            pool,
            &state.q_ct[..q_elems],
            n_frames,
            &mut state.upsample,
            &mut state.up_ct[..up_elems],
        )?;
        ensure_len(&mut state.up_tc, up_elems);
        transpose_ct_to_tc(
            &state.up_ct[..up_elems],
            d_model,
            t_up,
            &mut state.up_tc[..up_elems],
        );
        let quant_up_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        ensure_len(&mut state.tfm_out_tc, up_elems);
        self.tfm.forward(
            pool,
            &state.up_tc[..up_elems],
            t_up,
            &mut state.tfm_kv,
            &mut state.tfm_scratch,
            &mut state.tfm_out_tc[..up_elems],
        )?;
        ensure_len(&mut state.tfm_out_ct, up_elems);
        transpose_tc_to_ct(
            &state.tfm_out_tc[..up_elems],
            t_up,
            d_model,
            &mut state.tfm_out_ct[..up_elems],
        );
        let tfm_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let audio = self.seanet.seanet_decode(
            pool,
            &state.tfm_out_ct[..up_elems],
            t_up,
            &mut state.seanet,
        )?;
        let seanet_ms = t2.elapsed().as_secs_f64() * 1000.0;

        Ok((
            audio,
            MimiTimings {
                quant_up_ms,
                tfm_ms,
                seanet_ms,
            },
        ))
    }
}
