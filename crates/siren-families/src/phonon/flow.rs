//! Flow-matching latent head, end-of-speech probe, and latent-to-backbone projection.
//!
//! All shapes are validated on load and construction so untrusted GGUF files or
//! weight buffers return `SirenError` rather than panicking.

use siren_core::gguf::{GgufFile, GgufMeta};
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::kernels::{linear_f32, rms_norm_rows, silu_inplace};
use siren_cpu::ops::layer_norm_f32;

const DEFAULT_EOS_THRESHOLD: f32 = -4.0;
const TIME_NORM_EPS: f32 = 1e-5;
const FLOW_LAYER_NORM_EPS: f32 = 1e-6;
const KV_EOS_THRESHOLD: &str = "clip.gen.audio.eos_threshold";
const KV_FLOW_TIME_RMS_NORM: &str = "clip.gen.audio.flow.time_rms_norm";

/// Sinusoidal timestep embedder MLP with trailing normalization.
#[derive(Debug, Clone)]
pub struct TimeEmbedder {
    pub freqs: Vec<f32>,
    /// Row-major `[d_flow, 2 * n_freq]`.
    pub up_w: Vec<f32>,
    /// `[d_flow]`.
    pub up_b: Vec<f32>,
    /// Row-major `[d_flow, d_flow]`.
    pub down_w: Vec<f32>,
    /// `[d_flow]`.
    pub down_b: Vec<f32>,
    /// `[d_flow]`.
    pub norm: Vec<f32>,
}

/// One AdaLN-modulated residual MLP block in the flow head.
#[derive(Debug, Clone)]
pub struct FlowBlock {
    /// `[d_flow]`.
    pub norm_w: Vec<f32>,
    /// `[d_flow]`.
    pub norm_b: Vec<f32>,
    /// Row-major `[3 * d_flow, d_flow]` (shift, scale, gate).
    pub ada_w: Vec<f32>,
    /// `[3 * d_flow]`.
    pub ada_b: Vec<f32>,
    /// Row-major `[d_flow, d_flow]`.
    pub up_w: Vec<f32>,
    /// `[d_flow]`.
    pub up_b: Vec<f32>,
    /// Row-major `[d_flow, d_flow]`.
    pub down_w: Vec<f32>,
    /// `[d_flow]`.
    pub down_b: Vec<f32>,
}

/// Raw weights and configuration for [`FlowHead`].
#[derive(Debug, Clone)]
pub struct FlowWeights {
    pub d_cond: usize,
    pub d_latent: usize,
    pub d_flow: usize,
    /// If `true`, time embedder uses standard RMSNorm (`mean(x^2)`).
    /// If `false`, uses unbiased variance normalization on the uncentered value.
    pub flow_time_rms_norm: bool,
    /// Number of LSD integration steps (Phonon uses `1`).
    pub n_step: usize,
    /// Host-side end-of-speech threshold.
    pub eos_threshold: f32,
    /// Row-major `[d_flow, d_latent]`.
    pub input_proj_w: Vec<f32>,
    /// `[d_flow]`.
    pub input_proj_b: Vec<f32>,
    /// Row-major `[d_flow, d_cond]`.
    pub cond_embd_w: Vec<f32>,
    /// `[d_flow]`.
    pub cond_embd_b: Vec<f32>,
    /// Two timestep embedders: `[s, t]`.
    pub time: Vec<TimeEmbedder>,
    /// AdaLN residual blocks.
    pub blocks: Vec<FlowBlock>,
    /// Row-major `[2 * d_flow, d_flow]` (shift, scale).
    pub final_ada_w: Vec<f32>,
    /// `[2 * d_flow]`.
    pub final_ada_b: Vec<f32>,
    /// Row-major `[d_latent, d_flow]`.
    pub final_proj_w: Vec<f32>,
    /// `[d_latent]`.
    pub final_proj_b: Vec<f32>,
    /// `[d_cond]`.
    pub out_eos_w: Vec<f32>,
    pub out_eos_b: f32,
    /// Row-major `[d_cond, d_latent]`.
    pub input_lin_w: Vec<f32>,
    /// Optional `[d_cond]`.
    pub input_lin_b: Option<Vec<f32>>,
}

/// Reusable scratch buffers so per-frame flow steps avoid heap allocations.
#[derive(Debug, Clone)]
pub struct FlowScratch {
    cur: Vec<f32>,
    cond_proj: Vec<f32>,
    y_silu: Vec<f32>,
    mod_buf: Vec<f32>,
    h: Vec<f32>,
    mlp_mid: Vec<f32>,
    mlp_out: Vec<f32>,
    vel: Vec<f32>,
}

impl FlowScratch {
    /// Allocates scratch buffers sized for `flow`.
    pub fn new(flow: &FlowHead) -> Self {
        let d_flow = flow.d_flow();
        let d_latent = flow.d_latent();
        Self {
            cur: vec![0.0; d_flow],
            cond_proj: vec![0.0; d_flow],
            y_silu: vec![0.0; d_flow],
            mod_buf: vec![0.0; d_flow.saturating_mul(3)],
            h: vec![0.0; d_flow],
            mlp_mid: vec![0.0; d_flow],
            mlp_out: vec![0.0; d_flow],
            vel: vec![0.0; d_latent],
        }
    }

    fn ensure_dims(&mut self, d_flow: usize, d_latent: usize) {
        let mod_len = d_flow.saturating_mul(3);
        if self.cur.len() != d_flow {
            self.cur.resize(d_flow, 0.0);
        }
        if self.cond_proj.len() != d_flow {
            self.cond_proj.resize(d_flow, 0.0);
        }
        if self.y_silu.len() != d_flow {
            self.y_silu.resize(d_flow, 0.0);
        }
        if self.mod_buf.len() != mod_len {
            self.mod_buf.resize(mod_len, 0.0);
        }
        if self.h.len() != d_flow {
            self.h.resize(d_flow, 0.0);
        }
        if self.mlp_mid.len() != d_flow {
            self.mlp_mid.resize(d_flow, 0.0);
        }
        if self.mlp_out.len() != d_flow {
            self.mlp_out.resize(d_flow, 0.0);
        }
        if self.vel.len() != d_latent {
            self.vel.resize(d_latent, 0.0);
        }
    }
}

/// Compiled flow head with precomputed averaged timestep embeddings.
#[derive(Debug, Clone)]
pub struct FlowHead {
    d_cond: usize,
    d_latent: usize,
    d_flow: usize,
    flow_time_rms_norm: bool,
    n_step: usize,
    eos_threshold: f32,
    input_proj_w: Vec<f32>,
    input_proj_b: Vec<f32>,
    cond_embd_w: Vec<f32>,
    cond_embd_b: Vec<f32>,
    /// Precomputed `0.5 * (time_embed(time[0], s_i) + time_embed(time[1], t_i))` per step.
    ts_table: Vec<Vec<f32>>,
    blocks: Vec<FlowBlock>,
    final_ada_w: Vec<f32>,
    final_ada_b: Vec<f32>,
    final_proj_w: Vec<f32>,
    final_proj_b: Vec<f32>,
    out_eos_w: Vec<f32>,
    out_eos_b: f32,
    input_lin_w: Vec<f32>,
    input_lin_b: Option<Vec<f32>>,
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn check_len(name: &str, got: usize, expected: usize) -> SirenResult<()> {
    if got != expected {
        return Err(SirenError::invalid_use(format!(
            "flow: {name} length {got} != expected {expected}"
        )));
    }
    Ok(())
}

fn checked_mul(name: &str, a: usize, b: usize) -> SirenResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| SirenError::invalid_use(format!("flow: {name} dimension overflow")))
}

fn validate_weights(w: &FlowWeights) -> SirenResult<()> {
    if w.d_cond == 0 || w.d_latent == 0 || w.d_flow == 0 {
        return Err(SirenError::invalid_use(
            "flow: d_cond, d_latent, and d_flow must be > 0",
        ));
    }
    if !w.flow_time_rms_norm && w.d_flow < 2 {
        return Err(SirenError::invalid_use(
            "flow: d_flow must be >= 2 when flow_time_rms_norm is false",
        ));
    }
    if w.n_step == 0 {
        return Err(SirenError::invalid_use("flow: n_step must be >= 1"));
    }
    if w.time.len() != 2 {
        return Err(SirenError::invalid_use(format!(
            "flow: expected 2 time embedders, got {}",
            w.time.len()
        )));
    }
    if w.blocks.is_empty() {
        return Err(SirenError::invalid_use(
            "flow: expected at least 1 flow block",
        ));
    }

    let d_cond = w.d_cond;
    let d_latent = w.d_latent;
    let d_flow = w.d_flow;
    let d_flow_sq = checked_mul("d_flow * d_flow", d_flow, d_flow)?;
    let d_flow_2 = checked_mul("2 * d_flow", 2, d_flow)?;
    let d_flow_3 = checked_mul("3 * d_flow", 3, d_flow)?;

    check_len(
        "input_proj_w",
        w.input_proj_w.len(),
        checked_mul("input_proj_w", d_flow, d_latent)?,
    )?;
    check_len("input_proj_b", w.input_proj_b.len(), d_flow)?;
    check_len(
        "cond_embd_w",
        w.cond_embd_w.len(),
        checked_mul("cond_embd_w", d_flow, d_cond)?,
    )?;
    check_len("cond_embd_b", w.cond_embd_b.len(), d_flow)?;

    for (i, te) in w.time.iter().enumerate() {
        if te.freqs.is_empty() {
            return Err(SirenError::invalid_use(format!(
                "flow: time[{i}].freqs must not be empty"
            )));
        }
        let n_emb = checked_mul("time.freqs * 2", te.freqs.len(), 2)?;
        let up_len = checked_mul("time.up_w", d_flow, n_emb)?;
        check_len(&format!("time[{i}].up_w"), te.up_w.len(), up_len)?;
        check_len(&format!("time[{i}].up_b"), te.up_b.len(), d_flow)?;
        check_len(&format!("time[{i}].down_w"), te.down_w.len(), d_flow_sq)?;
        check_len(&format!("time[{i}].down_b"), te.down_b.len(), d_flow)?;
        check_len(&format!("time[{i}].norm"), te.norm.len(), d_flow)?;
    }

    let ada_w_len = checked_mul("blk.ada_w", d_flow_3, d_flow)?;
    for (i, blk) in w.blocks.iter().enumerate() {
        check_len(&format!("blk[{i}].norm_w"), blk.norm_w.len(), d_flow)?;
        check_len(&format!("blk[{i}].norm_b"), blk.norm_b.len(), d_flow)?;
        check_len(&format!("blk[{i}].ada_w"), blk.ada_w.len(), ada_w_len)?;
        check_len(&format!("blk[{i}].ada_b"), blk.ada_b.len(), d_flow_3)?;
        check_len(&format!("blk[{i}].up_w"), blk.up_w.len(), d_flow_sq)?;
        check_len(&format!("blk[{i}].up_b"), blk.up_b.len(), d_flow)?;
        check_len(&format!("blk[{i}].down_w"), blk.down_w.len(), d_flow_sq)?;
        check_len(&format!("blk[{i}].down_b"), blk.down_b.len(), d_flow)?;
    }

    check_len(
        "final_ada_w",
        w.final_ada_w.len(),
        checked_mul("final_ada_w", d_flow_2, d_flow)?,
    )?;
    check_len("final_ada_b", w.final_ada_b.len(), d_flow_2)?;
    check_len(
        "final_proj_w",
        w.final_proj_w.len(),
        checked_mul("final_proj_w", d_latent, d_flow)?,
    )?;
    check_len("final_proj_b", w.final_proj_b.len(), d_latent)?;
    check_len("out_eos_w", w.out_eos_w.len(), d_cond)?;
    check_len(
        "input_lin_w",
        w.input_lin_w.len(),
        checked_mul("input_lin_w", d_cond, d_latent)?,
    )?;
    if let Some(ref b) = w.input_lin_b {
        check_len("input_lin_b", b.len(), d_cond)?;
    }
    Ok(())
}

fn eval_time_embed(
    pool: &CpuPool,
    te: &TimeEmbedder,
    t: f32,
    d_flow: usize,
    use_rms_norm: bool,
) -> Vec<f32> {
    let n_freq = te.freqs.len();
    let mut emb = vec![0.0f32; n_freq * 2];
    for i in 0..n_freq {
        let arg = te.freqs[i] * t;
        emb[i] = arg.cos();
        emb[n_freq + i] = arg.sin();
    }

    let mut h = vec![0.0f32; d_flow];
    linear_f32(
        pool,
        &emb,
        &te.up_w,
        Some(&te.up_b),
        1,
        n_freq * 2,
        d_flow,
        &mut h,
    );
    silu_inplace(&mut h);

    let mut cur = vec![0.0f32; d_flow];
    linear_f32(
        pool,
        &h,
        &te.down_w,
        Some(&te.down_b),
        1,
        d_flow,
        d_flow,
        &mut cur,
    );

    let mut out = vec![0.0f32; d_flow];
    if use_rms_norm {
        rms_norm_rows(&cur, &te.norm, TIME_NORM_EPS, 1, d_flow, &mut out);
    } else {
        // Matches reference unbiased-variance normalization on uncentered `cur`.
        let n = d_flow as f64;
        let mean = cur.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var_biased = cur
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let denom = (var_biased * (n / (n - 1.0)) + f64::from(TIME_NORM_EPS)).sqrt() as f32;
        let inv = 1.0 / denom;
        for i in 0..d_flow {
            out[i] = cur[i] * inv * te.norm[i];
        }
    }
    out
}

fn load_tensor_1d(gguf: &GgufFile, name: &str, expected: Option<usize>) -> SirenResult<Vec<f32>> {
    gguf.read_tensor_1d(name, expected)
}

fn load_tensor_2d(
    gguf: &GgufFile,
    name: &str,
    expected_in: Option<usize>,
    expected_out: Option<usize>,
) -> SirenResult<(Vec<f32>, usize, usize)> {
    gguf.read_tensor_2d(name, expected_in, expected_out)
}

impl FlowHead {
    /// Validates weights and precomputes the averaged timestep embeddings for `0..n_step`.
    pub fn new(weights: FlowWeights) -> SirenResult<Self> {
        validate_weights(&weights)?;

        let pool = CpuPool::new(1);
        let inv_n_time = 1.0f32 / (weights.time.len() as f32);
        let mut ts_table = Vec::with_capacity(weights.n_step);
        for step in 0..weights.n_step {
            let s = (step as f32) / (weights.n_step as f32);
            let t = ((step + 1) as f32) / (weights.n_step as f32);
            let es = eval_time_embed(
                &pool,
                &weights.time[0],
                s,
                weights.d_flow,
                weights.flow_time_rms_norm,
            );
            let et = eval_time_embed(
                &pool,
                &weights.time[1],
                t,
                weights.d_flow,
                weights.flow_time_rms_norm,
            );
            let avg: Vec<f32> = es
                .iter()
                .zip(et.iter())
                .map(|(&a, &b)| (a + b) * inv_n_time)
                .collect();
            ts_table.push(avg);
        }

        Ok(Self {
            d_cond: weights.d_cond,
            d_latent: weights.d_latent,
            d_flow: weights.d_flow,
            flow_time_rms_norm: weights.flow_time_rms_norm,
            n_step: weights.n_step,
            eos_threshold: weights.eos_threshold,
            input_proj_w: weights.input_proj_w,
            input_proj_b: weights.input_proj_b,
            cond_embd_w: weights.cond_embd_w,
            cond_embd_b: weights.cond_embd_b,
            ts_table,
            blocks: weights.blocks,
            final_ada_w: weights.final_ada_w,
            final_ada_b: weights.final_ada_b,
            final_proj_w: weights.final_proj_w,
            final_proj_b: weights.final_proj_b,
            out_eos_w: weights.out_eos_w,
            out_eos_b: weights.out_eos_b,
            input_lin_w: weights.input_lin_w,
            input_lin_b: weights.input_lin_b,
        })
    }

    /// Loads [`FlowHead`] from a GGUF file with `n_step = 1`.
    pub fn from_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        Self::from_gguf_with_steps(gguf, 1)
    }

    /// Loads [`FlowHead`] from a GGUF file with an explicit LSD step count.
    pub fn from_gguf_with_steps(gguf: &GgufFile, n_step: usize) -> SirenResult<Self> {
        let eos_threshold = if gguf.has_kv(KV_EOS_THRESHOLD) {
            gguf.kv_f32(KV_EOS_THRESHOLD)?
        } else {
            DEFAULT_EOS_THRESHOLD
        };
        let flow_time_rms_norm = if gguf.has_kv(KV_FLOW_TIME_RMS_NORM) {
            gguf.kv_bool(KV_FLOW_TIME_RMS_NORM)?
        } else {
            false
        };

        let (input_proj_w, d_latent, d_flow) =
            load_tensor_2d(gguf, "a.gen.flow.input_proj.weight", None, None)?;
        let input_proj_b = load_tensor_1d(gguf, "a.gen.flow.input_proj.bias", Some(d_flow))?;

        let (cond_embd_w, d_cond, _) =
            load_tensor_2d(gguf, "a.gen.flow.cond_embd.weight", None, Some(d_flow))?;
        let cond_embd_b = load_tensor_1d(gguf, "a.gen.flow.cond_embd.bias", Some(d_flow))?;

        let mut time = Vec::with_capacity(2);
        for i in 0..2 {
            let freqs = load_tensor_1d(gguf, &format!("a.gen.flow.time.{i}.freqs"), None)?;
            let n_emb = checked_mul("time.freqs * 2", freqs.len(), 2)?;
            let (up_w, _, _) = load_tensor_2d(
                gguf,
                &format!("a.gen.flow.time.{i}.up.weight"),
                Some(n_emb),
                Some(d_flow),
            )?;
            let up_b = load_tensor_1d(gguf, &format!("a.gen.flow.time.{i}.up.bias"), Some(d_flow))?;
            let (down_w, _, _) = load_tensor_2d(
                gguf,
                &format!("a.gen.flow.time.{i}.down.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let down_b = load_tensor_1d(
                gguf,
                &format!("a.gen.flow.time.{i}.down.bias"),
                Some(d_flow),
            )?;
            let norm = load_tensor_1d(gguf, &format!("a.gen.flow.time.{i}.norm"), Some(d_flow))?;
            time.push(TimeEmbedder {
                freqs,
                up_w,
                up_b,
                down_w,
                down_b,
                norm,
            });
        }

        let d_flow_2 = checked_mul("2 * d_flow", 2, d_flow)?;
        let d_flow_3 = checked_mul("3 * d_flow", 3, d_flow)?;
        let mut blocks = Vec::new();
        for il in 0usize.. {
            let norm_w_name = format!("a.gen.flow.blk.{il}.norm.weight");
            if gguf.tensor_info(&norm_w_name).is_none() {
                break;
            }
            let norm_w = load_tensor_1d(gguf, &norm_w_name, Some(d_flow))?;
            let norm_b = load_tensor_1d(
                gguf,
                &format!("a.gen.flow.blk.{il}.norm.bias"),
                Some(d_flow),
            )?;
            let (ada_w, _, _) = load_tensor_2d(
                gguf,
                &format!("a.gen.flow.blk.{il}.ada.weight"),
                Some(d_flow),
                Some(d_flow_3),
            )?;
            let ada_b = load_tensor_1d(
                gguf,
                &format!("a.gen.flow.blk.{il}.ada.bias"),
                Some(d_flow_3),
            )?;
            let (up_w, _, _) = load_tensor_2d(
                gguf,
                &format!("a.gen.flow.blk.{il}.up.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let up_b = load_tensor_1d(gguf, &format!("a.gen.flow.blk.{il}.up.bias"), Some(d_flow))?;
            let (down_w, _, _) = load_tensor_2d(
                gguf,
                &format!("a.gen.flow.blk.{il}.down.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let down_b = load_tensor_1d(
                gguf,
                &format!("a.gen.flow.blk.{il}.down.bias"),
                Some(d_flow),
            )?;
            blocks.push(FlowBlock {
                norm_w,
                norm_b,
                ada_w,
                ada_b,
                up_w,
                up_b,
                down_w,
                down_b,
            });
        }

        let (final_ada_w, _, _) = load_tensor_2d(
            gguf,
            "a.gen.flow.final.ada.weight",
            Some(d_flow),
            Some(d_flow_2),
        )?;
        let final_ada_b = load_tensor_1d(gguf, "a.gen.flow.final.ada.bias", Some(d_flow_2))?;

        let (final_proj_w, _, _) = load_tensor_2d(
            gguf,
            "a.gen.flow.final.proj.weight",
            Some(d_flow),
            Some(d_latent),
        )?;
        let final_proj_b = load_tensor_1d(gguf, "a.gen.flow.final.proj.bias", Some(d_latent))?;

        let (out_eos_w, _, _) =
            load_tensor_2d(gguf, "a.gen.out_eos.weight", Some(d_cond), Some(1))?;
        let eos_b_vec = load_tensor_1d(gguf, "a.gen.out_eos.bias", Some(1))?;
        let out_eos_b = eos_b_vec[0];

        let (input_lin_w, _, _) = load_tensor_2d(
            gguf,
            "a.gen.input_linear.weight",
            Some(d_latent),
            Some(d_cond),
        )?;
        let input_lin_b = if gguf.tensor_info("a.gen.input_linear.bias").is_some() {
            Some(load_tensor_1d(
                gguf,
                "a.gen.input_linear.bias",
                Some(d_cond),
            )?)
        } else {
            None
        };

        Self::new(FlowWeights {
            d_cond,
            d_latent,
            d_flow,
            flow_time_rms_norm,
            n_step,
            eos_threshold,
            input_proj_w,
            input_proj_b,
            cond_embd_w,
            cond_embd_b,
            time,
            blocks,
            final_ada_w,
            final_ada_b,
            final_proj_w,
            final_proj_b,
            out_eos_w,
            out_eos_b,
            input_lin_w,
            input_lin_b,
        })
    }

    /// Loads [`FlowHead`] from a publisher GGUF archive using `flow_lm.*` tensor names.
    ///
    /// Dequantizes BF16 weights once to F32 for fast CPU execution.
    pub fn from_publisher_gguf(
        gguf: &GgufFile,
        cond: Vec<f32>,
        eos_threshold: f32,
        n_step: usize,
        flow_time_rms_norm: bool,
    ) -> SirenResult<Self> {
        let (input_proj_w, d_latent, d_flow) =
            load_tensor_2d(gguf, "flow_lm.flow_net.input_proj.weight", None, None)?;
        let input_proj_b = load_tensor_1d(gguf, "flow_lm.flow_net.input_proj.bias", Some(d_flow))?;

        let (cond_embd_w, d_cond, _) = load_tensor_2d(
            gguf,
            "flow_lm.flow_net.cond_embed.weight",
            None,
            Some(d_flow),
        )?;
        let cond_embd_b = load_tensor_1d(gguf, "flow_lm.flow_net.cond_embed.bias", Some(d_flow))?;
        check_len("cond", cond.len(), d_cond).map_err(|e| SirenError::model_invalid(e.message))?;

        let mut time = Vec::with_capacity(2);
        for i in 0..2 {
            let freqs = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.freqs"),
                None,
            )?;
            let n_emb = checked_mul("time.freqs * 2", freqs.len(), 2)?;
            let (up_w, _, _) = load_tensor_2d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.mlp.0.weight"),
                Some(n_emb),
                Some(d_flow),
            )?;
            let up_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.mlp.0.bias"),
                Some(d_flow),
            )?;
            let (down_w, _, _) = load_tensor_2d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.mlp.2.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let down_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.mlp.2.bias"),
                Some(d_flow),
            )?;
            let norm = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.time_embed.{i}.mlp.3.alpha"),
                Some(d_flow),
            )?;
            time.push(TimeEmbedder {
                freqs,
                up_w,
                up_b,
                down_w,
                down_b,
                norm,
            });
        }

        let d_flow_2 = checked_mul("2 * d_flow", 2, d_flow)?;
        let d_flow_3 = checked_mul("3 * d_flow", 3, d_flow)?;
        let mut blocks = Vec::new();
        for il in 0usize.. {
            let norm_w_name = format!("flow_lm.flow_net.res_blocks.{il}.in_ln.weight");
            if gguf.tensor_info(&norm_w_name).is_none() {
                break;
            }
            let norm_w = load_tensor_1d(gguf, &norm_w_name, Some(d_flow))?;
            let norm_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.in_ln.bias"),
                Some(d_flow),
            )?;
            let (ada_w, _, _) = load_tensor_2d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.adaLN_modulation.1.weight"),
                Some(d_flow),
                Some(d_flow_3),
            )?;
            let ada_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.adaLN_modulation.1.bias"),
                Some(d_flow_3),
            )?;
            let (up_w, _, _) = load_tensor_2d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.mlp.0.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let up_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.mlp.0.bias"),
                Some(d_flow),
            )?;
            let (down_w, _, _) = load_tensor_2d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.mlp.2.weight"),
                Some(d_flow),
                Some(d_flow),
            )?;
            let down_b = load_tensor_1d(
                gguf,
                &format!("flow_lm.flow_net.res_blocks.{il}.mlp.2.bias"),
                Some(d_flow),
            )?;
            blocks.push(FlowBlock {
                norm_w,
                norm_b,
                ada_w,
                ada_b,
                up_w,
                up_b,
                down_w,
                down_b,
            });
        }

        let (final_ada_w, _, _) = load_tensor_2d(
            gguf,
            "flow_lm.flow_net.final_layer.adaLN_modulation.1.weight",
            Some(d_flow),
            Some(d_flow_2),
        )?;
        let final_ada_b = load_tensor_1d(
            gguf,
            "flow_lm.flow_net.final_layer.adaLN_modulation.1.bias",
            Some(d_flow_2),
        )?;

        let (final_proj_w, _, _) = load_tensor_2d(
            gguf,
            "flow_lm.flow_net.final_layer.linear.weight",
            Some(d_flow),
            Some(d_latent),
        )?;
        let final_proj_b = load_tensor_1d(
            gguf,
            "flow_lm.flow_net.final_layer.linear.bias",
            Some(d_latent),
        )?;

        let (out_eos_w, _, _) =
            load_tensor_2d(gguf, "flow_lm.out_eos.weight", Some(d_cond), Some(1))?;
        let eos_b_vec = load_tensor_1d(gguf, "flow_lm.out_eos.bias", Some(1))?;
        let out_eos_b = eos_b_vec[0];

        let (input_lin_w, _, _) = load_tensor_2d(
            gguf,
            "flow_lm.input_linear.weight",
            Some(d_latent),
            Some(d_cond),
        )?;

        Self::new(FlowWeights {
            d_cond,
            d_latent,
            d_flow,
            flow_time_rms_norm,
            n_step,
            eos_threshold,
            input_proj_w,
            input_proj_b,
            cond_embd_w,
            cond_embd_b,
            time,
            blocks,
            final_ada_w,
            final_ada_b,
            final_proj_w,
            final_proj_b,
            out_eos_w,
            out_eos_b,
            input_lin_w,
            input_lin_b: Some(cond),
        })
    }

    #[inline]
    pub fn d_cond(&self) -> usize {
        self.d_cond
    }

    #[inline]
    pub fn d_latent(&self) -> usize {
        self.d_latent
    }

    #[inline]
    pub fn d_flow(&self) -> usize {
        self.d_flow
    }

    #[inline]
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn n_step(&self) -> usize {
        self.n_step
    }

    #[inline]
    pub fn eos_threshold(&self) -> f32 {
        self.eos_threshold
    }

    #[inline]
    pub fn flow_time_rms_norm(&self) -> bool {
        self.flow_time_rms_norm
    }

    /// Returns the precomputed averaged time embedding for `step`, if in range.
    #[inline]
    pub fn time_table_entry(&self, step: usize) -> Option<&[f32]> {
        self.ts_table.get(step).map(Vec::as_slice)
    }

    /// Allocates reusable scratch buffers for this head.
    pub fn new_scratch(&self) -> FlowScratch {
        FlowScratch::new(self)
    }

    /// Evaluates one velocity vector `v(cond, s_step, t_step, x)` reusing `scratch.cond_proj`.
    fn flow_forward_preproj(
        &self,
        pool: &CpuPool,
        x: &[f32],
        step: usize,
        scratch: &mut FlowScratch,
        out_vel: &mut [f32],
    ) {
        let d_flow = self.d_flow;
        let d_latent = self.d_latent;

        linear_f32(
            pool,
            x,
            &self.input_proj_w,
            Some(&self.input_proj_b),
            1,
            d_latent,
            d_flow,
            &mut scratch.cur,
        );

        let ts = &self.ts_table[step];
        for i in 0..d_flow {
            scratch.y_silu[i] = silu_scalar(scratch.cond_proj[i] + ts[i]);
        }

        for blk in &self.blocks {
            linear_f32(
                pool,
                &scratch.y_silu,
                &blk.ada_w,
                Some(&blk.ada_b),
                1,
                d_flow,
                d_flow * 3,
                &mut scratch.mod_buf,
            );
            layer_norm_f32(
                &scratch.cur,
                Some(&blk.norm_w),
                Some(&blk.norm_b),
                1,
                d_flow,
                FLOW_LAYER_NORM_EPS,
                &mut scratch.h,
            );
            let shift = &scratch.mod_buf[..d_flow];
            let scale = &scratch.mod_buf[d_flow..d_flow * 2];
            let gate = &scratch.mod_buf[d_flow * 2..d_flow * 3];
            for i in 0..d_flow {
                scratch.h[i] = scratch.h[i] * (1.0 + scale[i]) + shift[i];
            }

            linear_f32(
                pool,
                &scratch.h,
                &blk.up_w,
                Some(&blk.up_b),
                1,
                d_flow,
                d_flow,
                &mut scratch.mlp_mid,
            );
            silu_inplace(&mut scratch.mlp_mid);
            linear_f32(
                pool,
                &scratch.mlp_mid,
                &blk.down_w,
                Some(&blk.down_b),
                1,
                d_flow,
                d_flow,
                &mut scratch.mlp_out,
            );
            for i in 0..d_flow {
                scratch.cur[i] += gate[i] * scratch.mlp_out[i];
            }
        }

        // Final layer uses layer normalization with no affine weights.
        let mod_final = &mut scratch.mod_buf[..d_flow * 2];
        linear_f32(
            pool,
            &scratch.y_silu,
            &self.final_ada_w,
            Some(&self.final_ada_b),
            1,
            d_flow,
            d_flow * 2,
            mod_final,
        );
        layer_norm_f32(
            &scratch.cur,
            None,
            None,
            1,
            d_flow,
            FLOW_LAYER_NORM_EPS,
            &mut scratch.h,
        );
        let shift = &mod_final[..d_flow];
        let scale = &mod_final[d_flow..d_flow * 2];
        for i in 0..d_flow {
            scratch.h[i] = scratch.h[i] * (1.0 + scale[i]) + shift[i];
        }
        linear_f32(
            pool,
            &scratch.h,
            &self.final_proj_w,
            Some(&self.final_proj_b),
            1,
            d_flow,
            d_latent,
            out_vel,
        );
    }

    /// Evaluates one velocity vector `v(cond, s_step, t_step, x)` into `out_vel`.
    pub fn flow_forward(
        &self,
        pool: &CpuPool,
        cond: &[f32],
        x: &[f32],
        step: usize,
        scratch: &mut FlowScratch,
        out_vel: &mut [f32],
    ) -> SirenResult<()> {
        check_len("cond", cond.len(), self.d_cond)?;
        check_len("x", x.len(), self.d_latent)?;
        check_len("out_vel", out_vel.len(), self.d_latent)?;
        if step >= self.n_step {
            return Err(SirenError::invalid_use(format!(
                "flow: step {step} >= n_step {}",
                self.n_step
            )));
        }
        scratch.ensure_dims(self.d_flow, self.d_latent);
        linear_f32(
            pool,
            cond,
            &self.cond_embd_w,
            Some(&self.cond_embd_b),
            1,
            self.d_cond,
            self.d_flow,
            &mut scratch.cond_proj,
        );
        self.flow_forward_preproj(pool, x, step, scratch, out_vel);
        Ok(())
    }

    /// Computes the scalar end-of-speech probe score for backbone hidden state `h_state`.
    pub fn eos_score(&self, h_state: &[f32]) -> SirenResult<f32> {
        check_len("h_state", h_state.len(), self.d_cond)?;
        let mut acc = self.out_eos_b;
        for (&w, &x) in self.out_eos_w.iter().zip(h_state.iter()) {
            acc += w * x;
        }
        Ok(acc)
    }

    /// Projects a continuous latent vector `[d_latent]` back into backbone input space `[d_cond]`.
    pub fn project_latent(
        &self,
        pool: &CpuPool,
        latent: &[f32],
        out_embd: &mut [f32],
    ) -> SirenResult<()> {
        check_len("latent", latent.len(), self.d_latent)?;
        check_len("out_embd", out_embd.len(), self.d_cond)?;
        linear_f32(
            pool,
            latent,
            &self.input_lin_w,
            self.input_lin_b.as_deref(),
            1,
            self.d_latent,
            self.d_cond,
            out_embd,
        );
        Ok(())
    }

    /// Runs the `n_step` LSD integration loop starting from `noise` into `out_latent`.
    pub fn decode_latent(
        &self,
        pool: &CpuPool,
        h_state: &[f32],
        noise: &[f32],
        scratch: &mut FlowScratch,
        out_latent: &mut [f32],
    ) -> SirenResult<()> {
        check_len("h_state", h_state.len(), self.d_cond)?;
        check_len("noise", noise.len(), self.d_latent)?;
        check_len("out_latent", out_latent.len(), self.d_latent)?;
        scratch.ensure_dims(self.d_flow, self.d_latent);

        out_latent.copy_from_slice(noise);
        linear_f32(
            pool,
            h_state,
            &self.cond_embd_w,
            Some(&self.cond_embd_b),
            1,
            self.d_cond,
            self.d_flow,
            &mut scratch.cond_proj,
        );
        let dt = 1.0f32 / (self.n_step as f32);
        for step in 0..self.n_step {
            let mut vel = std::mem::take(&mut scratch.vel);
            self.flow_forward_preproj(pool, out_latent, step, scratch, &mut vel);
            for i in 0..self.d_latent {
                out_latent[i] += vel[i] * dt;
            }
            scratch.vel = vel;
        }
        Ok(())
    }

    /// Runs EOS probe, flow decode, and latent-to-backbone projection for one frame.
    ///
    /// Performs zero heap allocations when `scratch` was created via [`Self::new_scratch`].
    pub fn step(
        &self,
        pool: &CpuPool,
        h_state: &[f32],
        noise: &[f32],
        scratch: &mut FlowScratch,
        out_latent: &mut [f32],
        out_embd: &mut [f32],
    ) -> SirenResult<f32> {
        let eos = self.eos_score(h_state)?;
        self.decode_latent(pool, h_state, noise, scratch, out_latent)?;
        self.project_latent(pool, out_latent, out_embd)?;
        Ok(eos)
    }
}
