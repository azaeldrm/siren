//! Streaming causal SEANet decoder and depthwise latent upsampler.
//!
//! Activation layout for streaming conv calls is channel-major `[C, T]`
//! (`x[c * t_len + t]`, time contiguous), matching `siren_cpu::conv` and the
//! memory layout of GGUF `[T, C]` tensors.

use siren_core::gguf::GgufFile;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::activations::elu_inplace;
use siren_cpu::conv::{Conv1dParams, ConvTranspose1dParams, conv_transpose1d_f32, conv1d_f32};
use siren_cpu::kernels::linear_f32;

const DEFAULT_UPSAMPLE_STRIDE: usize = 16;
const DEFAULT_DECODER_RATIOS: [usize; 3] = [6, 5, 4];

/// Weights for one SEANet decoder upsampling stage and its residual unit.
#[derive(Debug, Clone)]
pub struct SeanetStageWeights {
    pub stride: usize,
    pub c_in: usize,
    pub c_out: usize,
    pub c_res: usize,
    pub scale_kernel: usize,
    pub res_kernel1: usize,
    pub res_kernel2: usize,
    /// `[c_in, c_out, scale_kernel]` transposed-conv weight.
    pub scale_conv_w: Vec<f32>,
    /// `[c_out]`.
    pub scale_conv_b: Vec<f32>,
    /// `[c_res, c_out, res_kernel1]` conv1d weight.
    pub res_conv1_w: Vec<f32>,
    /// `[c_res]`.
    pub res_conv1_b: Vec<f32>,
    /// `[c_out, c_res, res_kernel2]` pointwise conv1d weight (`res_kernel2 == 1`).
    pub res_conv2_w: Vec<f32>,
    /// `[c_out]`.
    pub res_conv2_b: Vec<f32>,
}

/// Raw weights for [`SeanetDecoder`].
#[derive(Debug, Clone)]
pub struct SeanetWeights {
    pub d_latent: usize,
    pub d_model: usize,
    /// `[d_latent]`.
    pub emb_mean: Vec<f32>,
    /// `[d_latent]`.
    pub emb_std: Vec<f32>,
    /// Row-major `[d_model, d_latent]`.
    pub quant_out_w: Vec<f32>,
    pub upsample_stride: usize,
    pub upsample_kernel: usize,
    /// Depthwise transposed-conv weight `[d_model, 1, upsample_kernel]` (`groups = d_model`).
    pub upsample_w: Vec<f32>,
    pub conv_in_c_in: usize,
    pub conv_in_c_out: usize,
    pub conv_in_kernel: usize,
    /// `[conv_in_c_out, conv_in_c_in, conv_in_kernel]`.
    pub conv_in_w: Vec<f32>,
    /// `[conv_in_c_out]`.
    pub conv_in_b: Vec<f32>,
    pub stages: Vec<SeanetStageWeights>,
    pub conv_out_c_in: usize,
    pub conv_out_c_out: usize,
    pub conv_out_kernel: usize,
    /// `[conv_out_c_out, conv_out_c_in, conv_out_kernel]`.
    pub conv_out_w: Vec<f32>,
    /// `[conv_out_c_out]`.
    pub conv_out_b: Vec<f32>,
}

/// Streaming overlap-add state for the depthwise latent upsampler.
#[derive(Debug, Clone)]
pub struct UpsampleState {
    channels: usize,
    tail_len: usize,
    tail: Vec<f32>,
    full_buf: Vec<f32>,
}

impl UpsampleState {
    /// Creates zero-initialized streaming state for `decoder`'s upsampler.
    pub fn new(decoder: &SeanetDecoder) -> Self {
        let channels = decoder.d_model;
        let tail_len = decoder.upsample_kernel - decoder.upsample_stride;
        Self {
            channels,
            tail_len,
            tail: vec![0.0; channels.saturating_mul(tail_len)],
            full_buf: Vec::new(),
        }
    }

    /// Resets the overlap tail to zeros without freeing scratch capacity.
    pub fn reset(&mut self) {
        self.tail.fill(0.0);
    }
}

/// Streaming causal left-context and overlap-add state for [`SeanetDecoder`].
#[derive(Debug, Clone)]
pub struct SeanetState {
    dec_in: Vec<f32>,
    dec_up: Vec<Vec<f32>>,
    dec_res: Vec<Vec<f32>>,
    dec_out: Vec<f32>,
    pad_buf: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    res_buf: Vec<f32>,
    full_buf: Vec<f32>,
}

impl SeanetState {
    /// Creates zero-initialized streaming state for `decoder`.
    pub fn new(decoder: &SeanetDecoder) -> Self {
        let dec_in = vec![0.0; decoder.conv_in_c_in * (decoder.conv_in_kernel - 1)];
        let mut dec_up = Vec::with_capacity(decoder.stages.len());
        let mut dec_res = Vec::with_capacity(decoder.stages.len());
        for st in &decoder.stages {
            dec_up.push(vec![0.0; st.c_out * (st.scale_kernel - st.stride)]);
            dec_res.push(vec![0.0; st.c_out * (st.res_kernel1 - 1)]);
        }
        let dec_out = vec![0.0; decoder.conv_out_c_in * (decoder.conv_out_kernel - 1)];
        Self {
            dec_in,
            dec_up,
            dec_res,
            dec_out,
            pad_buf: Vec::new(),
            buf_a: Vec::new(),
            buf_b: Vec::new(),
            res_buf: Vec::new(),
            full_buf: Vec::new(),
        }
    }

    /// Resets all convolution state buffers to zeros without freeing scratch capacity.
    pub fn reset(&mut self) {
        self.dec_in.fill(0.0);
        for s in &mut self.dec_up {
            s.fill(0.0);
        }
        for s in &mut self.dec_res {
            s.fill(0.0);
        }
        self.dec_out.fill(0.0);
    }
}

/// Validated streaming causal SEANet decoder and latent upsampler.
#[derive(Debug, Clone)]
pub struct SeanetDecoder {
    d_latent: usize,
    d_model: usize,
    emb_mean: Vec<f32>,
    emb_std: Vec<f32>,
    quant_out_w: Vec<f32>,
    upsample_stride: usize,
    upsample_kernel: usize,
    upsample_w: Vec<f32>,
    conv_in_c_in: usize,
    conv_in_c_out: usize,
    conv_in_kernel: usize,
    conv_in_w: Vec<f32>,
    conv_in_b: Vec<f32>,
    stages: Vec<SeanetStageWeights>,
    conv_out_c_in: usize,
    conv_out_c_out: usize,
    conv_out_kernel: usize,
    conv_out_w: Vec<f32>,
    conv_out_b: Vec<f32>,
    seanet_factor: usize,
}

fn check_len(name: &str, got: usize, expected: usize) -> SirenResult<()> {
    if got != expected {
        return Err(SirenError::invalid_use(format!(
            "seanet: {name} length {got} != expected {expected}"
        )));
    }
    Ok(())
}

fn checked_mul(name: &str, a: usize, b: usize) -> SirenResult<usize> {
    a.checked_mul(b)
        .ok_or_else(|| SirenError::invalid_use(format!("seanet: {name} overflow")))
}

fn checked_mul3(name: &str, a: usize, b: usize, c: usize) -> SirenResult<usize> {
    checked_mul(name, checked_mul(name, a, b)?, c)
}

fn ensure_zeroed_buf(buf: &mut Vec<f32>, needed: usize) {
    if buf.len() < needed {
        buf.resize(needed, 0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_conv1d(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: &[f32],
    c_out: usize,
    kernel: usize,
    state: &mut [f32],
    pad_buf: &mut Vec<f32>,
    out: &mut [f32],
) -> SirenResult<()> {
    let left_len = kernel - 1;
    let out_len = checked_mul("seanet causal_conv1d out", c_out, t_in)?;
    let params = Conv1dParams {
        stride: 1,
        padding: 0,
        dilation: 1,
        groups: 1,
    };
    if left_len == 0 {
        conv1d_f32(
            pool,
            x,
            c_in,
            t_in,
            weight,
            Some(bias),
            c_out,
            kernel,
            params,
            &mut out[..out_len],
        );
        return Ok(());
    }

    let padded_t = left_len
        .checked_add(t_in)
        .ok_or_else(|| SirenError::invalid_use("seanet causal_conv1d padded_t overflow"))?;
    let pad_total = checked_mul("seanet causal_conv1d pad", c_in, padded_t)?;
    ensure_zeroed_buf(pad_buf, pad_total);
    let pad = &mut pad_buf[..pad_total];

    for c in 0..c_in {
        let p_row = &mut pad[c * padded_t..(c + 1) * padded_t];
        let s_row = &mut state[c * left_len..(c + 1) * left_len];
        let x_row = &x[c * t_in..(c + 1) * t_in];
        p_row[..left_len].copy_from_slice(s_row);
        p_row[left_len..].copy_from_slice(x_row);
        s_row.copy_from_slice(&p_row[padded_t - left_len..]);
    }

    conv1d_f32(
        pool,
        pad,
        c_in,
        padded_t,
        weight,
        Some(bias),
        c_out,
        kernel,
        params,
        &mut out[..out_len],
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn causal_conv_transpose1d(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    stride: usize,
    groups: usize,
    state: &mut [f32],
    full_buf: &mut Vec<f32>,
    out: &mut [f32],
) -> SirenResult<()> {
    let p_total = kernel - stride;
    let emit_len = checked_mul("seanet convtr emit_len", t_in, stride)?;
    let full_len = emit_len
        .checked_add(p_total)
        .ok_or_else(|| SirenError::invalid_use("seanet convtr full_len overflow"))?;
    let full_total = checked_mul("seanet convtr full_total", c_out, full_len)?;
    ensure_zeroed_buf(full_buf, full_total);
    let full = &mut full_buf[..full_total];

    // Overlap-add must happen before bias so tail values are never biased twice.
    conv_transpose1d_f32(
        pool,
        x,
        c_in,
        t_in,
        weight,
        None,
        c_out,
        kernel,
        ConvTranspose1dParams {
            stride,
            padding: 0,
            output_padding: 0,
            dilation: 1,
            groups,
        },
        full,
    );

    if p_total == 0 {
        for c in 0..c_out {
            let b = bias.map_or(0.0, |bs| bs[c]);
            let f = &full[c * full_len..(c + 1) * full_len];
            let dst = &mut out[c * emit_len..(c + 1) * emit_len];
            if b == 0.0 {
                dst.copy_from_slice(&f[..emit_len]);
            } else {
                for t in 0..emit_len {
                    dst[t] = f[t] + b;
                }
            }
        }
        return Ok(());
    }

    for c in 0..c_out {
        let b = bias.map_or(0.0, |bs| bs[c]);
        let f = &full[c * full_len..(c + 1) * full_len];
        let prev = &mut state[c * p_total..(c + 1) * p_total];
        let dst = &mut out[c * emit_len..(c + 1) * emit_len];

        if emit_len >= p_total {
            for t in 0..p_total {
                dst[t] = f[t] + prev[t] + b;
            }
            if b == 0.0 {
                dst[p_total..emit_len].copy_from_slice(&f[p_total..emit_len]);
            } else {
                for t in p_total..emit_len {
                    dst[t] = f[t] + b;
                }
            }
            prev.copy_from_slice(&f[emit_len..emit_len + p_total]);
        } else {
            for t in 0..emit_len {
                dst[t] = f[t] + prev[t] + b;
            }
            let keep = p_total - emit_len;
            for t in 0..keep {
                prev[t] = f[emit_len + t] + prev[emit_len + t];
            }
            prev[keep..p_total].copy_from_slice(&f[p_total..emit_len + p_total]);
        }
    }
    Ok(())
}

fn validate_weights(w: &SeanetWeights) -> SirenResult<usize> {
    if w.d_latent == 0 || w.d_model == 0 {
        return Err(SirenError::invalid_use(
            "seanet: d_latent and d_model must be > 0",
        ));
    }
    check_len("emb_mean", w.emb_mean.len(), w.d_latent)?;
    check_len("emb_std", w.emb_std.len(), w.d_latent)?;
    check_len(
        "quant_out_w",
        w.quant_out_w.len(),
        checked_mul("quant_out_w", w.d_model, w.d_latent)?,
    )?;

    if w.upsample_stride == 0 || w.upsample_kernel < w.upsample_stride {
        return Err(SirenError::invalid_use(
            "seanet: upsample_stride must be > 0 and upsample_kernel >= upsample_stride",
        ));
    }
    check_len(
        "upsample_w",
        w.upsample_w.len(),
        checked_mul("upsample_w", w.d_model, w.upsample_kernel)?,
    )?;

    if w.conv_in_c_in != w.d_model || w.conv_in_c_out == 0 || w.conv_in_kernel == 0 {
        return Err(SirenError::invalid_use(
            "seanet: invalid conv_in dimensions",
        ));
    }
    check_len(
        "conv_in_w",
        w.conv_in_w.len(),
        checked_mul3(
            "conv_in_w",
            w.conv_in_c_out,
            w.conv_in_c_in,
            w.conv_in_kernel,
        )?,
    )?;
    check_len("conv_in_b", w.conv_in_b.len(), w.conv_in_c_out)?;

    if w.stages.is_empty() {
        return Err(SirenError::invalid_use(
            "seanet: expected at least 1 decoder stage",
        ));
    }

    let mut cur_ch = w.conv_in_c_out;
    let mut factor = 1usize;
    for (i, st) in w.stages.iter().enumerate() {
        if st.c_in != cur_ch {
            return Err(SirenError::invalid_use(format!(
                "seanet: stage[{i}].c_in={} != previous channels {cur_ch}",
                st.c_in
            )));
        }
        if st.c_out == 0 || st.c_res == 0 {
            return Err(SirenError::invalid_use(format!(
                "seanet: stage[{i}] channels must be > 0"
            )));
        }
        if st.stride == 0 || st.scale_kernel < st.stride {
            return Err(SirenError::invalid_use(format!(
                "seanet: stage[{i}] invalid stride/kernel ({}/{})",
                st.stride, st.scale_kernel
            )));
        }
        if st.res_kernel1 == 0 {
            return Err(SirenError::invalid_use(format!(
                "seanet: stage[{i}].res_kernel1 must be > 0"
            )));
        }
        if st.res_kernel2 != 1 {
            return Err(SirenError::invalid_use(format!(
                "seanet: stage[{i}].res_kernel2 must be 1 (got {})",
                st.res_kernel2
            )));
        }
        check_len(
            &format!("stage[{i}].scale_conv_w"),
            st.scale_conv_w.len(),
            checked_mul3("scale_conv_w", st.c_in, st.c_out, st.scale_kernel)?,
        )?;
        check_len(
            &format!("stage[{i}].scale_conv_b"),
            st.scale_conv_b.len(),
            st.c_out,
        )?;
        check_len(
            &format!("stage[{i}].res_conv1_w"),
            st.res_conv1_w.len(),
            checked_mul3("res_conv1_w", st.c_res, st.c_out, st.res_kernel1)?,
        )?;
        check_len(
            &format!("stage[{i}].res_conv1_b"),
            st.res_conv1_b.len(),
            st.c_res,
        )?;
        check_len(
            &format!("stage[{i}].res_conv2_w"),
            st.res_conv2_w.len(),
            checked_mul3("res_conv2_w", st.c_out, st.c_res, st.res_kernel2)?,
        )?;
        check_len(
            &format!("stage[{i}].res_conv2_b"),
            st.res_conv2_b.len(),
            st.c_out,
        )?;
        cur_ch = st.c_out;
        factor = checked_mul("seanet_factor", factor, st.stride)?;
    }

    if w.conv_out_c_in != cur_ch || w.conv_out_c_out == 0 || w.conv_out_kernel == 0 {
        return Err(SirenError::invalid_use(
            "seanet: invalid conv_out dimensions",
        ));
    }
    check_len(
        "conv_out_w",
        w.conv_out_w.len(),
        checked_mul3(
            "conv_out_w",
            w.conv_out_c_out,
            w.conv_out_c_in,
            w.conv_out_kernel,
        )?,
    )?;
    check_len("conv_out_b", w.conv_out_b.len(), w.conv_out_c_out)?;

    Ok(factor)
}

fn load_tensor_1d(gguf: &GgufFile, name: &str, expected: Option<usize>) -> SirenResult<Vec<f32>> {
    gguf.read_tensor_1d(name, expected)
}

fn load_tensor_2d(
    gguf: &GgufFile,
    name: &str,
    expected_ne0: Option<usize>,
    expected_ne1: Option<usize>,
) -> SirenResult<(Vec<f32>, usize, usize)> {
    gguf.read_tensor_2d(name, expected_ne0, expected_ne1)
}

fn load_tensor_3d(gguf: &GgufFile, name: &str) -> SirenResult<(Vec<f32>, usize, usize, usize)> {
    gguf.read_tensor_3d(name)
}

impl SeanetDecoder {
    /// Validates weights and constructs a [`SeanetDecoder`].
    pub fn new(weights: SeanetWeights) -> SirenResult<Self> {
        let seanet_factor = validate_weights(&weights)?;
        Ok(Self {
            d_latent: weights.d_latent,
            d_model: weights.d_model,
            emb_mean: weights.emb_mean,
            emb_std: weights.emb_std,
            quant_out_w: weights.quant_out_w,
            upsample_stride: weights.upsample_stride,
            upsample_kernel: weights.upsample_kernel,
            upsample_w: weights.upsample_w,
            conv_in_c_in: weights.conv_in_c_in,
            conv_in_c_out: weights.conv_in_c_out,
            conv_in_kernel: weights.conv_in_kernel,
            conv_in_w: weights.conv_in_w,
            conv_in_b: weights.conv_in_b,
            stages: weights.stages,
            conv_out_c_in: weights.conv_out_c_in,
            conv_out_c_out: weights.conv_out_c_out,
            conv_out_kernel: weights.conv_out_kernel,
            conv_out_w: weights.conv_out_w,
            conv_out_b: weights.conv_out_b,
            seanet_factor,
        })
    }

    /// Loads [`SeanetDecoder`] from a GGUF file, dequantizing F16 conv weights once to F32.
    pub fn from_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        let emb_mean = load_tensor_1d(gguf, "a.gen.emb_mean", None)?;
        let d_latent = emb_mean.len();
        let emb_std = load_tensor_1d(gguf, "a.gen.emb_std", Some(d_latent))?;

        let (quant_out_w, _, d_model) =
            load_tensor_2d(gguf, "a.gen.wav.quant_out.weight", Some(d_latent), None)?;

        let (upsample_w, upsample_kernel, up_oc_per_g, up_c) =
            load_tensor_3d(gguf, "a.gen.wav.upsample.weight")?;
        if up_oc_per_g != 1 || up_c != d_model {
            return Err(SirenError::model_invalid(format!(
                "seanet: invalid upsample shape ({upsample_kernel}, {up_oc_per_g}, {up_c}) for d_model={d_model}"
            )));
        }
        let upsample_stride = DEFAULT_UPSAMPLE_STRIDE;
        if upsample_kernel < upsample_stride {
            return Err(SirenError::model_invalid(format!(
                "seanet: upsample kernel {upsample_kernel} < stride {upsample_stride}"
            )));
        }

        // GGUF conv1d weight dims are (K, C_in, C_out) -> row-major [C_out, C_in, K].
        let (conv_in_w, conv_in_kernel, conv_in_c_in, conv_in_c_out) =
            load_tensor_3d(gguf, "a.gen.wav.seanet.conv_in.weight")?;
        let conv_in_b = load_tensor_1d(gguf, "a.gen.wav.seanet.conv_in.bias", Some(conv_in_c_out))?;

        let mut stages = Vec::new();
        for i in 0usize.. {
            let scale_w_name = format!("a.gen.wav.seanet.blk.{i}.scale_conv.weight");
            if gguf.tensor_info(&scale_w_name).is_none() {
                break;
            }
            // GGUF conv_transpose1d weight dims are (K, C_out, C_in) -> row-major [C_in, C_out, K].
            let (scale_conv_w, scale_kernel, c_out, c_in) = load_tensor_3d(gguf, &scale_w_name)?;
            let scale_conv_b = load_tensor_1d(
                gguf,
                &format!("a.gen.wav.seanet.blk.{i}.scale_conv.bias"),
                Some(c_out),
            )?;
            let (res_conv1_w, res_kernel1, res1_ic, c_res) =
                load_tensor_3d(gguf, &format!("a.gen.wav.seanet.blk.{i}.res_conv1.weight"))?;
            if res1_ic != c_out {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] res_conv1 c_in {res1_ic} != stage c_out {c_out}"
                )));
            }
            let res_conv1_b = load_tensor_1d(
                gguf,
                &format!("a.gen.wav.seanet.blk.{i}.res_conv1.bias"),
                Some(c_res),
            )?;
            let (res_conv2_w, res_kernel2, res2_ic, res2_oc) =
                load_tensor_3d(gguf, &format!("a.gen.wav.seanet.blk.{i}.res_conv2.weight"))?;
            if res2_ic != c_res || res2_oc != c_out {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] res_conv2 shape ({res_kernel2}, {res2_ic}, {res2_oc}) mismatch"
                )));
            }
            let res_conv2_b = load_tensor_1d(
                gguf,
                &format!("a.gen.wav.seanet.blk.{i}.res_conv2.bias"),
                Some(c_out),
            )?;
            let stride = if i < DEFAULT_DECODER_RATIOS.len()
                && scale_kernel == DEFAULT_DECODER_RATIOS[i] * 2
            {
                DEFAULT_DECODER_RATIOS[i]
            } else if scale_kernel >= 2 && scale_kernel % 2 == 0 {
                scale_kernel / 2
            } else {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] cannot infer stride from scale_kernel={scale_kernel}"
                )));
            };
            stages.push(SeanetStageWeights {
                stride,
                c_in,
                c_out,
                c_res,
                scale_kernel,
                res_kernel1,
                res_kernel2,
                scale_conv_w,
                scale_conv_b,
                res_conv1_w,
                res_conv1_b,
                res_conv2_w,
                res_conv2_b,
            });
        }

        let (conv_out_w, conv_out_kernel, conv_out_c_in, conv_out_c_out) =
            load_tensor_3d(gguf, "a.gen.wav.seanet.conv_out.weight")?;
        let conv_out_b =
            load_tensor_1d(gguf, "a.gen.wav.seanet.conv_out.bias", Some(conv_out_c_out))?;

        Self::new(SeanetWeights {
            d_latent,
            d_model,
            emb_mean,
            emb_std,
            quant_out_w,
            upsample_stride,
            upsample_kernel,
            upsample_w,
            conv_in_c_in,
            conv_in_c_out,
            conv_in_kernel,
            conv_in_w,
            conv_in_b,
            stages,
            conv_out_c_in,
            conv_out_c_out,
            conv_out_kernel,
            conv_out_w,
            conv_out_b,
        })
    }

    /// Loads [`SeanetDecoder`] from a publisher GGUF archive using `flow_lm.*` and `mimi.*` names.
    ///
    /// Dequantizes BF16 conv weights once to F32 for fast CPU execution.
    pub fn from_publisher_gguf(gguf: &GgufFile) -> SirenResult<Self> {
        let emb_mean = load_tensor_1d(gguf, "flow_lm.emb_mean", None)?;
        let d_latent = emb_mean.len();
        let emb_std = load_tensor_1d(gguf, "flow_lm.emb_std", Some(d_latent))?;

        let (quant_out_w, qk, q_in, d_model) =
            load_tensor_3d(gguf, "mimi.quantizer.output_proj.weight")?;
        if qk != 1 || q_in != d_latent || d_model == 0 {
            return Err(SirenError::model_invalid(format!(
                "seanet: invalid quantizer.output_proj shape ({qk}, {q_in}, {d_model}) for d_latent={d_latent}"
            )));
        }

        let (upsample_w, upsample_kernel, up_oc_per_g, up_c) =
            load_tensor_3d(gguf, "mimi.upsample.convtr.convtr.weight")?;
        if up_oc_per_g != 1 || up_c != d_model {
            return Err(SirenError::model_invalid(format!(
                "seanet: invalid upsample shape ({upsample_kernel}, {up_oc_per_g}, {up_c}) for d_model={d_model}"
            )));
        }
        let upsample_stride = DEFAULT_UPSAMPLE_STRIDE;
        if upsample_kernel < upsample_stride {
            return Err(SirenError::model_invalid(format!(
                "seanet: upsample kernel {upsample_kernel} < stride {upsample_stride}"
            )));
        }

        let (conv_in_w, conv_in_kernel, conv_in_c_in, conv_in_c_out) =
            load_tensor_3d(gguf, "mimi.decoder.model.0.conv.weight")?;
        let conv_in_b =
            load_tensor_1d(gguf, "mimi.decoder.model.0.conv.bias", Some(conv_in_c_out))?;

        let mut stages = Vec::with_capacity(DEFAULT_DECODER_RATIOS.len());
        for (i, &ratio) in DEFAULT_DECODER_RATIOS.iter().enumerate() {
            let scale_idx = 2 + 3 * i;
            let res_idx = 3 + 3 * i;
            let (scale_conv_w, scale_kernel, c_out, c_in) = load_tensor_3d(
                gguf,
                &format!("mimi.decoder.model.{scale_idx}.convtr.weight"),
            )?;
            if scale_kernel != ratio * 2 {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] scale_kernel {scale_kernel} != expected {}",
                    ratio * 2
                )));
            }
            let scale_conv_b = load_tensor_1d(
                gguf,
                &format!("mimi.decoder.model.{scale_idx}.convtr.bias"),
                Some(c_out),
            )?;
            let (res_conv1_w, res_kernel1, res1_ic, c_res) = load_tensor_3d(
                gguf,
                &format!("mimi.decoder.model.{res_idx}.block.1.conv.weight"),
            )?;
            if res1_ic != c_out {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] res_conv1 c_in {res1_ic} != stage c_out {c_out}"
                )));
            }
            let res_conv1_b = load_tensor_1d(
                gguf,
                &format!("mimi.decoder.model.{res_idx}.block.1.conv.bias"),
                Some(c_res),
            )?;
            let (res_conv2_w, res_kernel2, res2_ic, res2_oc) = load_tensor_3d(
                gguf,
                &format!("mimi.decoder.model.{res_idx}.block.3.conv.weight"),
            )?;
            if res2_ic != c_res || res2_oc != c_out {
                return Err(SirenError::model_invalid(format!(
                    "seanet: stage[{i}] res_conv2 shape ({res_kernel2}, {res2_ic}, {res2_oc}) mismatch"
                )));
            }
            let res_conv2_b = load_tensor_1d(
                gguf,
                &format!("mimi.decoder.model.{res_idx}.block.3.conv.bias"),
                Some(c_out),
            )?;
            stages.push(SeanetStageWeights {
                stride: ratio,
                c_in,
                c_out,
                c_res,
                scale_kernel,
                res_kernel1,
                res_kernel2,
                scale_conv_w,
                scale_conv_b,
                res_conv1_w,
                res_conv1_b,
                res_conv2_w,
                res_conv2_b,
            });
        }

        let (conv_out_w, conv_out_kernel, conv_out_c_in, conv_out_c_out) =
            load_tensor_3d(gguf, "mimi.decoder.model.11.conv.weight")?;
        let conv_out_b = load_tensor_1d(
            gguf,
            "mimi.decoder.model.11.conv.bias",
            Some(conv_out_c_out),
        )?;

        Self::new(SeanetWeights {
            d_latent,
            d_model,
            emb_mean,
            emb_std,
            quant_out_w,
            upsample_stride,
            upsample_kernel,
            upsample_w,
            conv_in_c_in,
            conv_in_c_out,
            conv_in_kernel,
            conv_in_w,
            conv_in_b,
            stages,
            conv_out_c_in,
            conv_out_c_out,
            conv_out_kernel,
            conv_out_w,
            conv_out_b,
        })
    }

    #[inline]
    pub fn d_latent(&self) -> usize {
        self.d_latent
    }

    #[inline]
    pub fn d_model(&self) -> usize {
        self.d_model
    }

    #[inline]
    pub fn upsample_stride(&self) -> usize {
        self.upsample_stride
    }

    #[inline]
    pub fn seanet_factor(&self) -> usize {
        self.seanet_factor
    }

    #[inline]
    pub fn samples_per_frame(&self) -> usize {
        self.upsample_stride.saturating_mul(self.seanet_factor)
    }

    #[inline]
    pub fn out_channels(&self) -> usize {
        self.conv_out_c_out
    }

    #[inline]
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }

    /// Allocates zero-initialized streaming state for the upsampler.
    pub fn new_upsample_state(&self) -> UpsampleState {
        UpsampleState::new(self)
    }

    /// Allocates zero-initialized streaming state for the SEANet stack.
    pub fn new_seanet_state(&self) -> SeanetState {
        SeanetState::new(self)
    }

    /// Denormalizes `[n_frames, d_latent]` latents and projects to `[n_frames, d_model]`.
    pub fn denorm_and_quant_out(
        &self,
        pool: &CpuPool,
        feats: &[f32],
        n_frames: usize,
    ) -> SirenResult<Vec<f32>> {
        let in_len = checked_mul("feats", n_frames, self.d_latent)?;
        check_len("feats", feats.len(), in_len)?;
        let out_len = checked_mul("quant_out", n_frames, self.d_model)?;
        let mut out = vec![0.0f32; out_len];
        if n_frames == 0 {
            return Ok(out);
        }
        let mut norm = vec![0.0f32; in_len];
        for f in 0..n_frames {
            let src = &feats[f * self.d_latent..(f + 1) * self.d_latent];
            let dst = &mut norm[f * self.d_latent..(f + 1) * self.d_latent];
            for d in 0..self.d_latent {
                dst[d] = src[d] * self.emb_std[d] + self.emb_mean[d];
            }
        }
        linear_f32(
            pool,
            &norm,
            &self.quant_out_w,
            None,
            n_frames,
            self.d_latent,
            self.d_model,
            &mut out,
        );
        Ok(out)
    }

    /// Streaming depthwise transposed-conv upsampling from `[d_model, n_frames]`
    /// to `[d_model, n_frames * upsample_stride]`.
    pub fn upsample_step_into(
        &self,
        pool: &CpuPool,
        x_ct: &[f32],
        n_frames: usize,
        state: &mut UpsampleState,
        out_ct: &mut [f32],
    ) -> SirenResult<usize> {
        let expected_in = checked_mul("upsample input", self.d_model, n_frames)?;
        check_len("upsample x_ct", x_ct.len(), expected_in)?;
        if state.channels != self.d_model
            || state.tail_len != self.upsample_kernel - self.upsample_stride
            || state.tail.len() != state.channels * state.tail_len
        {
            return Err(SirenError::invalid_use(
                "seanet: upsample state dimensions mismatch decoder",
            ));
        }
        let t_out = checked_mul("upsample t_out", n_frames, self.upsample_stride)?;
        let expected_out = checked_mul("upsample out", self.d_model, t_out)?;
        check_len("upsample out_ct", out_ct.len(), expected_out)?;
        if n_frames == 0 {
            return Ok(0);
        }
        causal_conv_transpose1d(
            pool,
            x_ct,
            self.d_model,
            n_frames,
            &self.upsample_w,
            None,
            self.d_model,
            self.upsample_kernel,
            self.upsample_stride,
            self.d_model,
            &mut state.tail,
            &mut state.full_buf,
            out_ct,
        )?;
        Ok(t_out)
    }

    /// Streaming depthwise transposed-conv upsampling allocating and returning `[d_model, n_frames * upsample_stride]`.
    pub fn upsample_step(
        &self,
        pool: &CpuPool,
        x_ct: &[f32],
        n_frames: usize,
        state: &mut UpsampleState,
    ) -> SirenResult<Vec<f32>> {
        let t_out = checked_mul("upsample t_out", n_frames, self.upsample_stride)?;
        let out_len = checked_mul("upsample out", self.d_model, t_out)?;
        let mut out = vec![0.0f32; out_len];
        self.upsample_step_into(pool, x_ct, n_frames, state, &mut out)?;
        Ok(out)
    }

    fn validate_seanet_state(&self, state: &SeanetState) -> SirenResult<()> {
        if state.dec_in.len() != self.conv_in_c_in * (self.conv_in_kernel - 1) {
            return Err(SirenError::invalid_use(
                "seanet: dec_in state dimension mismatch",
            ));
        }
        if state.dec_up.len() != self.stages.len() || state.dec_res.len() != self.stages.len() {
            return Err(SirenError::invalid_use(
                "seanet: stage state count mismatch",
            ));
        }
        for (i, st) in self.stages.iter().enumerate() {
            if state.dec_up[i].len() != st.c_out * (st.scale_kernel - st.stride) {
                return Err(SirenError::invalid_use(format!(
                    "seanet: dec_up[{i}] state dimension mismatch"
                )));
            }
            if state.dec_res[i].len() != st.c_out * (st.res_kernel1 - 1) {
                return Err(SirenError::invalid_use(format!(
                    "seanet: dec_res[{i}] state dimension mismatch"
                )));
            }
        }
        if state.dec_out.len() != self.conv_out_c_in * (self.conv_out_kernel - 1) {
            return Err(SirenError::invalid_use(
                "seanet: dec_out state dimension mismatch",
            ));
        }
        Ok(())
    }

    /// Runs the causal streaming SEANet decoder stack on `[conv_in_c_in, t_in]`
    /// and writes clamped PCM samples `[out_channels, t_in * seanet_factor]` into `out`.
    ///
    /// Returns the number of time samples per channel written (`t_in * seanet_factor`).
    pub fn seanet_decode_into(
        &self,
        pool: &CpuPool,
        x_ct: &[f32],
        t_in: usize,
        state: &mut SeanetState,
        out: &mut [f32],
    ) -> SirenResult<usize> {
        let in_len = checked_mul("seanet x_ct", self.conv_in_c_in, t_in)?;
        check_len("seanet x_ct", x_ct.len(), in_len)?;
        self.validate_seanet_state(state)?;

        let t_out = checked_mul("seanet t_out", t_in, self.seanet_factor)?;
        let out_len = checked_mul("seanet out", self.conv_out_c_out, t_out)?;
        check_len("seanet out", out.len(), out_len)?;
        if t_in == 0 {
            return Ok(0);
        }

        // conv_in: [conv_in_c_in, t_in] -> buf_a [conv_in_c_out, t_in]
        let mut cur_t = t_in;
        let mut cur_len = checked_mul("seanet conv_in out", self.conv_in_c_out, cur_t)?;
        ensure_zeroed_buf(&mut state.buf_a, cur_len);
        causal_conv1d(
            pool,
            x_ct,
            self.conv_in_c_in,
            cur_t,
            &self.conv_in_w,
            &self.conv_in_b,
            self.conv_in_c_out,
            self.conv_in_kernel,
            &mut state.dec_in,
            &mut state.pad_buf,
            &mut state.buf_a[..cur_len],
        )?;

        // Alternate cur in buf_a / buf_b across stages to avoid per-stage allocations.
        let mut cur_in_a = true;
        for (i, st) in self.stages.iter().enumerate() {
            let next_t = checked_mul("seanet stage next_t", cur_t, st.stride)?;
            let next_len = checked_mul("seanet stage next_len", st.c_out, next_t)?;
            let res_len = checked_mul("seanet stage res_len", st.c_res, next_t)?;

            let (src_buf, dst_buf) = if cur_in_a {
                (&mut state.buf_a, &mut state.buf_b)
            } else {
                (&mut state.buf_b, &mut state.buf_a)
            };
            ensure_zeroed_buf(dst_buf, next_len);
            {
                let src = &mut src_buf[..cur_len];
                let dst = &mut dst_buf[..next_len];
                elu_inplace(src);
                causal_conv_transpose1d(
                    pool,
                    src,
                    st.c_in,
                    cur_t,
                    &st.scale_conv_w,
                    Some(&st.scale_conv_b),
                    st.c_out,
                    st.scale_kernel,
                    st.stride,
                    1,
                    &mut state.dec_up[i],
                    &mut state.full_buf,
                    dst,
                )?;
            }

            // Residual unit: x + conv2(elu(conv1(elu(x))))
            ensure_zeroed_buf(src_buf, next_len);
            let elu_x = &mut src_buf[..next_len];
            let dst = &mut dst_buf[..next_len];
            elu_x.copy_from_slice(dst);
            elu_inplace(elu_x);

            ensure_zeroed_buf(&mut state.res_buf, res_len);
            let res_h = &mut state.res_buf[..res_len];
            causal_conv1d(
                pool,
                elu_x,
                st.c_out,
                next_t,
                &st.res_conv1_w,
                &st.res_conv1_b,
                st.c_res,
                st.res_kernel1,
                &mut state.dec_res[i],
                &mut state.pad_buf,
                res_h,
            )?;
            elu_inplace(res_h);
            conv1d_f32(
                pool,
                res_h,
                st.c_res,
                next_t,
                &st.res_conv2_w,
                Some(&st.res_conv2_b),
                st.c_out,
                st.res_kernel2,
                Conv1dParams {
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: 1,
                },
                elu_x,
            );
            for j in 0..next_len {
                dst[j] += elu_x[j];
            }

            cur_in_a = !cur_in_a;
            cur_t = next_t;
            cur_len = next_len;
        }

        let final_in = if cur_in_a {
            &mut state.buf_a[..cur_len]
        } else {
            &mut state.buf_b[..cur_len]
        };
        elu_inplace(final_in);
        causal_conv1d(
            pool,
            final_in,
            self.conv_out_c_in,
            cur_t,
            &self.conv_out_w,
            &self.conv_out_b,
            self.conv_out_c_out,
            self.conv_out_kernel,
            &mut state.dec_out,
            &mut state.pad_buf,
            out,
        )?;
        for v in out[..out_len].iter_mut() {
            *v = v.clamp(-1.0, 1.0);
        }
        Ok(t_out)
    }

    /// Runs the causal streaming SEANet decoder stack and returns clamped PCM samples.
    pub fn seanet_decode(
        &self,
        pool: &CpuPool,
        x_ct: &[f32],
        t_in: usize,
        state: &mut SeanetState,
    ) -> SirenResult<Vec<f32>> {
        let t_out = checked_mul("seanet t_out", t_in, self.seanet_factor)?;
        let out_len = checked_mul("seanet out", self.conv_out_c_out, t_out)?;
        let mut out = vec![0.0f32; out_len];
        self.seanet_decode_into(pool, x_ct, t_in, state, &mut out)?;
        Ok(out)
    }
}

/// Transposes row-major `[t_len, channels]` into channel-major `[channels, t_len]`.
pub fn transpose_tc_to_ct(src: &[f32], t_len: usize, channels: usize, dst: &mut [f32]) {
    assert_eq!(src.len(), t_len * channels);
    assert_eq!(dst.len(), t_len * channels);
    for t in 0..t_len {
        let row = &src[t * channels..(t + 1) * channels];
        for c in 0..channels {
            dst[c * t_len + t] = row[c];
        }
    }
}

/// Transposes channel-major `[channels, t_len]` into row-major `[t_len, channels]`.
pub fn transpose_ct_to_tc(src: &[f32], channels: usize, t_len: usize, dst: &mut [f32]) {
    assert_eq!(src.len(), t_len * channels);
    assert_eq!(dst.len(), t_len * channels);
    for c in 0..channels {
        let row = &src[c * t_len..(c + 1) * t_len];
        for t in 0..t_len {
            dst[t * channels + c] = row[t];
        }
    }
}
