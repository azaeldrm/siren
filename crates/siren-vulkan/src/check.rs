// SPDX-License-Identifier: MIT

//! Compact, self-contained Vulkan device limit and 9-kernel accuracy self-check.

use std::path::PathBuf;
use std::time::Instant;

use siren_core::SirenResult;

use crate::buffer::MAX_GPU_BUFFER_BYTES;
use crate::context::{VkConfig, VkContext, VkDeviceInfo, VkQueuePriorityMode};
use crate::ops::{
    Adain1dArgs, AdainMode, Conv1dGemmArgs, ConvT1dGemmArgs, Elem1dArgs, GEMM_FLAG_BIAS,
    GEMM_FLAG_GELU_TANH, GemmArgs, LN_FLAG_ADD_RES, LN_FLAG_BIAS, LN_FLAG_LEAKY_RELU,
    LN_FLAG_WEIGHT, LayerNormArgs, VkComputePipelines, WeightSlabBuilder,
};
use crate::shaders::ElemOp;

const F32_MAX_ABS_TOL: f64 = 5e-3;
const F16_MAX_ABS_TOL: f64 = 2e-2;
const MIN_PEARSON_R: f64 = 0.999;

/// Configuration for [`run_gpu_check`] and [`run_gpu_check_with_observer`].
#[derive(Clone, Debug)]
pub struct GpuCheckConfig {
    pub pipeline_cache_dir: Option<PathBuf>,
    pub prefer_fp16: bool,
    pub low_priority: bool,
    pub priority_mode: Option<VkQueuePriorityMode>,
}

impl Default for GpuCheckConfig {
    fn default() -> Self {
        Self {
            pipeline_cache_dir: None,
            prefer_fp16: true,
            low_priority: true,
            priority_mode: None,
        }
    }
}

/// Result of a single Vulkan compute kernel self-check.
#[derive(Clone, Debug)]
pub struct GpuKernelCheckResult {
    pub kernel: &'static str,
    pub pass: bool,
    pub max_abs_err: f64,
    pub pearson_r: f64,
    pub elapsed_ms: f64,
    pub detail: String,
}

/// Summary report returned by [`run_gpu_check`] and [`run_gpu_check_with_observer`].
#[derive(Clone, Debug)]
pub struct GpuCheckReport {
    pub info: VkDeviceInfo,
    pub kernels: Vec<GpuKernelCheckResult>,
    pub peak_buffer_bytes: usize,
    pub live_buffer_bytes: usize,
    pub all_passed: bool,
}

/// Runs the Vulkan device limit query and 9-kernel accuracy self-check.
pub fn run_gpu_check(cfg: &GpuCheckConfig) -> SirenResult<GpuCheckReport> {
    run_gpu_check_with_observer(cfg, |_| {}, |_| {})
}

/// Runs the Vulkan device limit query and 9-kernel accuracy self-check, invoking
/// `on_info` once after device initialization and `on_kernel` after each kernel check.
///
/// Stops immediately on the first kernel failure, device loss, or Vulkan error.
pub fn run_gpu_check_with_observer<FI, FK>(
    cfg: &GpuCheckConfig,
    on_info: FI,
    mut on_kernel: FK,
) -> SirenResult<GpuCheckReport>
where
    FI: FnOnce(&VkDeviceInfo),
    FK: FnMut(&GpuKernelCheckResult),
{
    let vk_cfg = VkConfig {
        pipeline_cache_dir: cfg.pipeline_cache_dir.clone(),
        prefer_fp16: cfg.prefer_fp16,
        low_priority: cfg.low_priority,
        priority_mode: cfg.priority_mode,
        max_buffer_bytes: MAX_GPU_BUFFER_BYTES,
        ..VkConfig::default()
    };
    let ctx = VkContext::new(vk_cfg)?;
    let info = ctx.info.clone();
    on_info(&info);

    let pipes = VkComputePipelines::new(&ctx)?;
    if cfg.pipeline_cache_dir.is_some() && !ctx.is_device_lost() {
        let save_res = ctx.save_pipeline_cache();
        if let Err(err) = save_res {
            pipes.destroy(&ctx);
            return Err(err);
        }
    }

    let mut kernels = Vec::with_capacity(9);
    let mut all_kernels_ok = true;
    let mut rng = SplitMix64::new(0x51a7_c0de_f00d_babe);

    let mut record = |res: GpuKernelCheckResult| -> bool {
        let ok = res.pass && !ctx.is_device_lost();
        on_kernel(&res);
        kernels.push(res);
        if !ok {
            all_kernels_ok = false;
        }
        ok
    };

    let run_res: SirenResult<()> = (|| {
        let r = check_elem_1d(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_gemm(&ctx, &pipes, &mut rng, false)?;
        if !record(r) {
            return Ok(());
        }
        if ctx.info.has_fp16_compute {
            let r = check_gemm(&ctx, &pipes, &mut rng, true)?;
            if !record(r) {
                return Ok(());
            }
        }
        let r = check_conv1d_im2col(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_convt1d_ola(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_dw_convt1d_k3_s2(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_bidir_attn(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_layernorm(&ctx, &pipes, &mut rng)?;
        if !record(r) {
            return Ok(());
        }
        let r = check_adain_1d(&ctx, &pipes, &mut rng)?;
        let _ = record(r);
        Ok(())
    })();

    pipes.destroy(&ctx);
    run_res?;

    let peak_buffer_bytes = ctx.max_buffer_allocated_bytes();
    let live_buffer_bytes = ctx.live_buffer_allocated_bytes();
    let all_passed = all_kernels_ok
        && !ctx.is_device_lost()
        && peak_buffer_bytes <= MAX_GPU_BUFFER_BYTES
        && live_buffer_bytes == 0;

    Ok(GpuCheckReport {
        info,
        kernels,
        peak_buffer_bytes,
        live_buffer_bytes,
        all_passed,
    })
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

#[derive(Clone, Copy)]
struct Metrics {
    finite: bool,
    max_abs_err: f64,
    pearson_r: f64,
}

fn compare_vectors(got: &[f32], expected: &[f32]) -> Metrics {
    if got.len() != expected.len() || got.is_empty() {
        return Metrics {
            finite: false,
            max_abs_err: f64::INFINITY,
            pearson_r: 0.0,
        };
    }

    let mut max_abs = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    for (&x, &y) in got.iter().zip(expected.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Metrics {
                finite: false,
                max_abs_err: f64::INFINITY,
                pearson_r: 0.0,
            };
        }
        let xf = x as f64;
        let yf = y as f64;
        let d = (xf - yf).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_a += xf;
        sum_b += yf;
    }

    let n = got.len() as f64;
    let mean_a = sum_a / n;
    let mean_b = sum_b / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&x, &y) in got.iter().zip(expected.iter()) {
        let da = x as f64 - mean_a;
        let db = y as f64 - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    let r = if denom == 0.0 {
        if max_abs <= 1e-6 { 1.0 } else { 0.0 }
    } else {
        (num / denom).clamp(-1.0, 1.0)
    };

    Metrics {
        finite: true,
        max_abs_err: max_abs,
        pearson_r: r,
    }
}

fn metrics_pass(m: Metrics, tol: f64) -> bool {
    m.finite && m.pearson_r >= MIN_PEARSON_R && m.max_abs_err <= tol
}

fn make_result(
    kernel: &'static str,
    m: Metrics,
    tol: f64,
    elapsed_ms: f64,
    detail: String,
) -> GpuKernelCheckResult {
    let pass = metrics_pass(m, tol);
    let detail = if m.finite {
        detail
    } else {
        format!("{detail}: non-finite output")
    };
    GpuKernelCheckResult {
        kernel,
        pass,
        max_abs_err: if m.max_abs_err.is_finite() {
            m.max_abs_err
        } else {
            f64::MAX
        },
        pearson_r: m.pearson_r,
        elapsed_ms,
        detail,
    }
}

fn gelu_tanh(x: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (x + 0.044_715f32 * x * x * x);
    let t = inner.clamp(-15.0, 15.0).tanh();
    0.5 * x * (1.0 + t)
}

fn ref_gemm(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    gelu: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        let xr = &x[row * k..(row + 1) * k];
        for col in 0..n {
            let wr = &w[col * k..(col + 1) * k];
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += xr[j] * wr[j];
            }
            if let Some(b) = bias {
                acc += b[col];
            }
            if gelu {
                acc = gelu_tanh(acc);
            }
            out[row * n + col] = acc;
        }
    }
    out
}

fn ref_conv1d(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: &[f32],
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dil: usize,
) -> (usize, Vec<f32>) {
    let eff_k = (k - 1) * dil + 1;
    let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
    let mut out = vec![0.0f32; c_out * t_out];
    for co in 0..c_out {
        for to in 0..t_out {
            let mut acc = bias[co];
            for ci in 0..c_in {
                for ki in 0..k {
                    let ti = (to * stride + ki * dil) as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_in {
                        acc += x[ci * t_in + ti as usize] * w[(co * c_in + ci) * k + ki];
                    }
                }
            }
            out[co * t_out + to] = acc;
        }
    }
    (t_out, out)
}

fn ref_convt1d(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: &[f32],
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> (usize, Vec<f32>) {
    let t_out = (t_in - 1) * stride + k - 2 * pad;
    let mut out = vec![0.0f32; c_out * t_out];
    for co in 0..c_out {
        let b = bias[co];
        for slot in &mut out[co * t_out..(co + 1) * t_out] {
            *slot = b;
        }
    }
    for ci in 0..c_in {
        for ti in 0..t_in {
            let xv = x[ci * t_in + ti];
            for co in 0..c_out {
                for ki in 0..k {
                    let to = (ti * stride + ki) as isize - pad as isize;
                    if to >= 0 && (to as usize) < t_out {
                        out[co * t_out + to as usize] += xv * w[(ci * c_out + co) * k + ki];
                    }
                }
            }
        }
    }
    (t_out, out)
}

fn ref_dw_convt1d_k3_s2(x: &[f32], w: &[f32], bias: &[f32], c: usize, t_in: usize) -> Vec<f32> {
    let t_out = 2 * t_in;
    let mut out = vec![0.0f32; c * t_out];
    for ch in 0..c {
        for to in 0..t_out {
            let s = to + 1;
            let mut acc = bias[ch];
            for k in 0..3 {
                if s >= k && ((s - k) & 1) == 0 {
                    let ti = (s - k) >> 1;
                    if ti < t_in {
                        acc += x[ch * t_in + ti] * w[ch * 3 + k];
                    }
                }
            }
            out[ch * t_out + to] = acc;
        }
    }
    out
}

fn ref_bidir_attn(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let stride = num_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; seq_len * stride];
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..num_heads {
        for qi in 0..seq_len {
            let q_base = qi * stride + h * head_dim;
            let mut max_s = f32::NEG_INFINITY;
            for (ki, score) in scores.iter_mut().enumerate() {
                let k_base = ki * stride + h * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[k_base + d];
                }
                let s = dot * scale;
                *score = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                let e = (*s - max_s).exp();
                *s = e;
                denom += e;
            }
            let inv_denom = 1.0f32 / denom;
            let o_base = qi * stride + h * head_dim;
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (ki, &w) in scores.iter().enumerate() {
                    acc += w * v[ki * stride + h * head_dim + d];
                }
                out[o_base + d] = acc * inv_denom;
            }
        }
    }
    out
}

fn ref_layernorm(
    x: &[f32],
    res: &[f32],
    gamma: &[f32],
    beta: &[f32],
    rows: usize,
    cols: usize,
    eps: f32,
    alpha: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let base = r * cols;
        let mut sum = 0.0f32;
        for c in 0..cols {
            sum += x[base + c] + res[base + c];
        }
        let mean = sum / cols as f32;
        let mut vsum = 0.0f32;
        for c in 0..cols {
            let d = x[base + c] + res[base + c] - mean;
            vsum += d * d;
        }
        let inv_std = 1.0f32 / (vsum / cols as f32 + eps).sqrt();
        for c in 0..cols {
            let v = x[base + c] + res[base + c];
            let mut y = (v - mean) * inv_std * gamma[c] + beta[c];
            if y <= 0.0 {
                y *= alpha;
            }
            out[base + c] = y;
        }
    }
    out
}

fn ref_adain_1d(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    alpha: Option<&[f32]>,
    channels: usize,
    t_len: usize,
    eps: f32,
    leaky_alpha: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; channels * t_len];
    for c in 0..channels {
        let base = c * t_len;
        let mut sum = 0.0f32;
        for t in 0..t_len {
            sum += x[base + t];
        }
        let mu = sum / t_len as f32;
        let mut vsum = 0.0f32;
        for t in 0..t_len {
            let d = x[base + t] - mu;
            vsum += d * d;
        }
        let scale = (1.0 + gamma[c]) / (vsum / t_len as f32 + eps).sqrt();
        let bias = beta[c];
        for t in 0..t_len {
            let mut y = (x[base + t] - mu) * scale + bias;
            if let Some(a_slice) = alpha {
                let sa = a_slice[c];
                if sa.abs() >= 1e-12 {
                    let s = (sa * y).sin();
                    y += (s * s) / sa;
                }
            } else if y <= 0.0 {
                y *= leaky_alpha;
            }
            out[base + t] = y;
        }
    }
    out
}

fn run_elem_case(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    a: &[f32],
    b: &[f32],
    init_out: Option<&[f32]>,
    out_len: usize,
    args: Elem1dArgs,
) -> SirenResult<Vec<f32>> {
    let buf_a = ctx.upload_f32(a)?;
    let buf_b = match ctx.upload_f32(b) {
        Ok(buf) => buf,
        Err(err) => {
            ctx.free_buffer(buf_a);
            return Err(err);
        }
    };
    let buf_out = match init_out {
        Some(data) => ctx.upload_f32(data),
        None => ctx.alloc_device_buffer(out_len * 4),
    };
    let buf_out = match buf_out {
        Ok(buf) => buf,
        Err(err) => {
            ctx.free_buffer(buf_b);
            ctx.free_buffer(buf_a);
            return Err(err);
        }
    };

    let run_res = (|| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_elem_1d(&mut batch, &buf_a, &buf_b, &buf_out, args)?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&buf_out, out_len)
    })();

    ctx.free_buffer(buf_out);
    ctx.free_buffer(buf_b);
    ctx.free_buffer(buf_a);
    run_res
}

fn check_elem_1d(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let mut worst = Metrics {
        finite: true,
        max_abs_err: 0.0,
        pearson_r: 1.0,
    };

    let merge = |worst: &mut Metrics, m: Metrics| {
        if !m.finite {
            worst.finite = false;
            worst.max_abs_err = f64::INFINITY;
            worst.pearson_r = 0.0;
            return;
        }
        if m.max_abs_err > worst.max_abs_err {
            worst.max_abs_err = m.max_abs_err;
        }
        if m.pearson_r < worst.pearson_r {
            worst.pearson_r = m.pearson_r;
        }
    };

    let n = 256usize;
    let a = rng.vec(n, 2.0);
    let b = rng.vec(n, 2.0);

    // 1. ADD_SCALE
    let expected: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| (x + y) * 0.75).collect();
    let got = run_elem_case(
        ctx,
        pipes,
        &a,
        &b,
        None,
        n,
        Elem1dArgs {
            op: ElemOp::AddScale,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 0.75,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "ADD_SCALE".to_string(),
        ));
    }

    // 2. LEAKY_RELU
    let expected: Vec<f32> = a
        .iter()
        .map(|&x| if x > 0.0 { x } else { x * 0.2 })
        .collect();
    let got = run_elem_case(
        ctx,
        pipes,
        &a,
        &[0.0],
        None,
        n,
        Elem1dArgs {
            op: ElemOp::LeakyRelu,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 0.2,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "LEAKY_RELU".to_string(),
        ));
    }

    // 3. TRANSPOSE_2D
    let (rows, cols) = (16usize, 16usize);
    let mut expected = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            expected[c * rows + r] = a[r * cols + c];
        }
    }
    let got = run_elem_case(
        ctx,
        pipes,
        &a,
        &[0.0],
        None,
        rows * cols,
        Elem1dArgs {
            op: ElemOp::Transpose2d,
            n: (rows * cols) as u32,
            d0: rows as u32,
            d1: cols as u32,
            d2: 0,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "TRANSPOSE_2D".to_string(),
        ));
    }

    // 4. INTERLEAVE_2X
    let (ch, tl) = (8usize, 32usize);
    let mut expected = vec![0.0f32; ch * 2 * tl];
    for c in 0..ch {
        for t in 0..tl {
            let v = a[c * tl + t];
            expected[c * 2 * tl + 2 * t] = v;
            expected[c * 2 * tl + 2 * t + 1] = v;
        }
    }
    let got = run_elem_case(
        ctx,
        pipes,
        &a,
        &[0.0],
        None,
        ch * 2 * tl,
        Elem1dArgs {
            op: ElemOp::Interleave2x,
            n: (ch * 2 * tl) as u32,
            d0: ch as u32,
            d1: tl as u32,
            d2: 0,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "INTERLEAVE_2X".to_string(),
        ));
    }

    // 5. REFLECT_PAD_1D
    let (c_rp, t_in, left, right) = (4usize, 7usize, 3usize, 4usize);
    let t_out = t_in + left + right;
    let rp_in = rng.vec(c_rp * t_in, 1.0);
    let mut expected = vec![0.0f32; c_rp * t_out];
    let period = 2 * (t_in as i32 - 1);
    for c in 0..c_rp {
        for o in 0..t_out {
            let mut m_idx = (o as i32 - left as i32) % period;
            if m_idx < 0 {
                m_idx += period;
            }
            if m_idx >= t_in as i32 {
                m_idx = period - m_idx;
            }
            expected[c * t_out + o] = rp_in[c * t_in + m_idx as usize];
        }
    }
    let got = run_elem_case(
        ctx,
        pipes,
        &rp_in,
        &[0.0],
        None,
        c_rp * t_out,
        Elem1dArgs {
            op: ElemOp::ReflectPad1d,
            n: (c_rp * t_out) as u32,
            d0: t_in as u32,
            d1: left as u32,
            d2: t_out as u32,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "REFLECT_PAD_1D".to_string(),
        ));
    }

    // 6. CONCAT_CH
    let (c_src, c_dst, t_cat, off_ch) = (3usize, 7usize, 11usize, 2usize);
    let cat_in = rng.vec(c_src * t_cat, 1.0);
    let init = vec![-1.0f32; c_dst * t_cat];
    let mut expected = init.clone();
    for c in 0..c_src {
        for t in 0..t_cat {
            expected[(off_ch + c) * t_cat + t] = cat_in[c * t_cat + t];
        }
    }
    let got = run_elem_case(
        ctx,
        pipes,
        &cat_in,
        &[0.0],
        Some(&init),
        c_dst * t_cat,
        Elem1dArgs {
            op: ElemOp::ConcatCh,
            n: (c_src * t_cat) as u32,
            d0: t_cat as u32,
            d1: c_src as u32,
            d2: off_ch as u32,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);
    if !metrics_pass(m, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "elem_1d",
            m,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "CONCAT_CH".to_string(),
        ));
    }

    // 7. AXPY
    let expected: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| x * 1.25 + y * -0.5)
        .collect();
    let got = run_elem_case(
        ctx,
        pipes,
        &a,
        &b,
        None,
        n,
        Elem1dArgs {
            op: ElemOp::Axpy,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 1.25,
            param1: -0.5,
        },
    )?;
    let m = compare_vectors(&got, &expected);
    merge(&mut worst, m);

    Ok(make_result(
        "elem_1d",
        worst,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        if metrics_pass(worst, F32_MAX_ABS_TOL) {
            "7 ops".to_string()
        } else {
            "AXPY".to_string()
        },
    ))
}

fn check_gemm(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
    use_fp16: bool,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (m, k, n) = (32usize, 64usize, 64usize);
    let gelu = !use_fp16;
    let kernel_name = if use_fp16 { "gemm_f16" } else { "gemm_f32" };
    let tol = if use_fp16 {
        F16_MAX_ABS_TOL
    } else {
        F32_MAX_ABS_TOL
    };

    let x = rng.vec(m * k, 1.0);
    let w_scale = 1.0 / (k as f32).sqrt();
    let w = rng.vec(n * k, w_scale);
    let bias = rng.vec(n, 0.25);
    let expected = ref_gemm(&x, &w, Some(&bias), m, k, n, gelu);

    let mut builder = WeightSlabBuilder::new();
    let w_ref = builder.push_linear_f16(&w, n, k)?;
    let b_ref = builder.push_f32(&bias)?;
    let slab = builder.upload(ctx)?;

    let x_buf = match ctx.upload_f32(&x) {
        Ok(b) => b,
        Err(err) => {
            slab.free(ctx);
            return Err(err);
        }
    };
    let y_buf = match ctx.alloc_device_buffer(m * n * 4) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(x_buf);
            slab.free(ctx);
            return Err(err);
        }
    };

    let mut flags = GEMM_FLAG_BIAS;
    if gelu {
        flags |= GEMM_FLAG_GELU_TANH;
    }

    let run_res = (|| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_gemm(
            &mut batch,
            &slab.w_buf,
            &x_buf,
            &slab.p_buf,
            &y_buf,
            GemmArgs {
                m: m as u32,
                n: n as u32,
                k_pad: w_ref.k_pad,
                w_row_u4: w_ref.w_row_u4,
                w_u4_off: w_ref.w_u4_off,
                x_v4_off: 0,
                y_f32_off: 0,
                b_f32_off: b_ref.f32_off,
                flags,
                use_fp16,
            },
        )?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&y_buf, m * n)
    })();

    ctx.free_buffer(y_buf);
    ctx.free_buffer(x_buf);
    slab.free(ctx);

    let got = run_res?;
    let metrics = compare_vectors(&got, &expected);
    let detail = if gelu {
        "32x64x64 bias+gelu".to_string()
    } else {
        "32x64x64 bias".to_string()
    };
    Ok(make_result(
        kernel_name,
        metrics,
        tol,
        t0.elapsed().as_secs_f64() * 1000.0,
        detail,
    ))
}

fn check_conv1d_im2col(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let cases: &[(usize, usize, usize, usize, usize, usize, usize, &str)] = &[
        (32, 48, 32, 5, 1, 2, 1, "k5_s1_p2_d1"),
        (32, 48, 32, 3, 1, 3, 3, "k3_s1_p3_d3"),
    ];

    let mut worst = Metrics {
        finite: true,
        max_abs_err: 0.0,
        pearson_r: 1.0,
    };

    for &(c_in, t_in, c_out, k, stride, pad, dil, label) in cases {
        let x = rng.vec(c_in * t_in, 1.0);
        let w_scale = 1.0 / ((c_in * k) as f32).sqrt();
        let w = rng.vec(c_out * c_in * k, w_scale);
        let bias = rng.vec(c_out, 0.2);
        let (t_out, expected) = ref_conv1d(&x, c_in, t_in, &w, &bias, c_out, k, stride, pad, dil);

        let mut builder = WeightSlabBuilder::new();
        let w_ref = builder.push_conv1d_f16(&w, c_out, c_in, k)?;
        let b_ref = builder.push_f32(&bias)?;
        let slab = builder.upload(ctx)?;

        let run_res = (|| -> SirenResult<Vec<f32>> {
            let x_buf = ctx.upload_f32(&x)?;
            let y_buf = match ctx.alloc_device_buffer(c_out * t_out * 4) {
                Ok(b) => b,
                Err(err) => {
                    ctx.free_buffer(x_buf);
                    return Err(err);
                }
            };
            let im2col_buf = match ctx.alloc_device_buffer(t_out * w_ref.k_pad as usize * 4) {
                Ok(b) => b,
                Err(err) => {
                    ctx.free_buffer(y_buf);
                    ctx.free_buffer(x_buf);
                    return Err(err);
                }
            };
            let y_chunk_buf = match ctx.alloc_device_buffer(t_out * c_out * 4) {
                Ok(b) => b,
                Err(err) => {
                    ctx.free_buffer(im2col_buf);
                    ctx.free_buffer(y_buf);
                    ctx.free_buffer(x_buf);
                    return Err(err);
                }
            };

            let inner = (|| -> SirenResult<Vec<f32>> {
                let mut batch = ctx.begin_batch()?;
                batch.barrier_transfer_to_compute();
                pipes.record_conv1d_via_gemm(
                    &mut batch,
                    &slab.w_buf,
                    &x_buf,
                    &im2col_buf,
                    &y_chunk_buf,
                    &slab.p_buf,
                    &y_buf,
                    Conv1dGemmArgs {
                        c_in: c_in as u32,
                        t_in: t_in as u32,
                        c_out: c_out as u32,
                        t_out: t_out as u32,
                        kernel: k as u32,
                        stride: stride as u32,
                        padding: pad as u32,
                        dilation: dil as u32,
                        w_ref,
                        b_f32_off: Some(b_ref.f32_off),
                        use_fp16: false,
                    },
                )?;
                batch.barrier_compute_to_transfer();
                batch.submit_and_wait()?;
                ctx.download_f32(&y_buf, c_out * t_out)
            })();

            ctx.free_buffer(y_chunk_buf);
            ctx.free_buffer(im2col_buf);
            ctx.free_buffer(y_buf);
            ctx.free_buffer(x_buf);
            inner
        })();

        slab.free(ctx);
        let got = run_res?;
        let m = compare_vectors(&got, &expected);
        if !m.finite {
            return Ok(make_result(
                "conv1d_im2col",
                m,
                F32_MAX_ABS_TOL,
                t0.elapsed().as_secs_f64() * 1000.0,
                label.to_string(),
            ));
        }
        if m.max_abs_err > worst.max_abs_err {
            worst.max_abs_err = m.max_abs_err;
        }
        if m.pearson_r < worst.pearson_r {
            worst.pearson_r = m.pearson_r;
        }
        if !metrics_pass(m, F32_MAX_ABS_TOL) {
            return Ok(make_result(
                "conv1d_im2col",
                m,
                F32_MAX_ABS_TOL,
                t0.elapsed().as_secs_f64() * 1000.0,
                label.to_string(),
            ));
        }
    }

    Ok(make_result(
        "conv1d_im2col",
        worst,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "2 cases".to_string(),
    ))
}

fn check_convt1d_ola(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (c_in, t_in, c_out, k, stride, pad) = (32usize, 24usize, 16usize, 12usize, 6usize, 3usize);
    let x = rng.vec(c_in * t_in, 1.0);
    let w_scale = 1.0 / (c_in as f32).sqrt();
    let w = rng.vec(c_in * c_out * k, w_scale);
    let bias = rng.vec(c_out, 0.2);
    let (t_out, expected) = ref_convt1d(&x, c_in, t_in, &w, &bias, c_out, k, stride, pad);

    let mut builder = WeightSlabBuilder::new();
    let w_ref = builder.push_conv_transpose1d_f16(&w, c_in, c_out, k)?;
    let b_ref = builder.push_f32(&bias)?;
    let slab = builder.upload(ctx)?;

    let run_res = (|| -> SirenResult<Vec<f32>> {
        let x_buf = ctx.upload_f32(&x)?;
        let y_buf = match ctx.alloc_device_buffer(c_out * t_out * 4) {
            Ok(b) => b,
            Err(err) => {
                ctx.free_buffer(x_buf);
                return Err(err);
            }
        };
        let x_pad_buf = match ctx.alloc_device_buffer(t_in * w_ref.k_pad as usize * 4) {
            Ok(b) => b,
            Err(err) => {
                ctx.free_buffer(y_buf);
                ctx.free_buffer(x_buf);
                return Err(err);
            }
        };
        let col_buf = match ctx.alloc_device_buffer(t_in * c_out * k * 4) {
            Ok(b) => b,
            Err(err) => {
                ctx.free_buffer(x_pad_buf);
                ctx.free_buffer(y_buf);
                ctx.free_buffer(x_buf);
                return Err(err);
            }
        };

        let inner = (|| -> SirenResult<Vec<f32>> {
            let mut batch = ctx.begin_batch()?;
            batch.barrier_transfer_to_compute();
            pipes.record_conv_transpose1d_via_gemm(
                &mut batch,
                &slab.w_buf,
                &x_buf,
                &x_pad_buf,
                &col_buf,
                &slab.p_buf,
                &y_buf,
                ConvT1dGemmArgs {
                    c_in: c_in as u32,
                    t_in: t_in as u32,
                    c_out: c_out as u32,
                    t_out: t_out as u32,
                    kernel: k as u32,
                    stride: stride as u32,
                    padding: pad as u32,
                    w_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    use_fp16: false,
                },
            )?;
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait()?;
            ctx.download_f32(&y_buf, c_out * t_out)
        })();

        ctx.free_buffer(col_buf);
        ctx.free_buffer(x_pad_buf);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(x_buf);
        inner
    })();

    slab.free(ctx);
    let got = run_res?;
    let m = compare_vectors(&got, &expected);
    Ok(make_result(
        "convt1d_ola",
        m,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "32->16 k12 s6 p3 t24".to_string(),
    ))
}

fn check_dw_convt1d_k3_s2(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (c, t_in) = (32usize, 24usize);
    let t_out = 2 * t_in;
    let x = rng.vec(c * t_in, 1.0);
    let w = rng.vec(c * 3, 0.5);
    let bias = rng.vec(c, 0.25);
    let expected = ref_dw_convt1d_k3_s2(&x, &w, &bias, c, t_in);

    let x_buf = ctx.upload_f32(&x)?;
    let w_buf = match ctx.upload_f32(&w) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let b_buf = match ctx.upload_f32(&bias) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(w_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let y_buf = match ctx.alloc_device_buffer(c * t_out * 4) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(b_buf);
            ctx.free_buffer(w_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };

    let run_res = (|| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_dw_convt1d_k3_s2(
            &mut batch,
            &x_buf,
            &w_buf,
            &b_buf,
            &y_buf,
            c as u32,
            t_in as u32,
            0,
            Some(0),
        )?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&y_buf, c * t_out)
    })();

    ctx.free_buffer(y_buf);
    ctx.free_buffer(b_buf);
    ctx.free_buffer(w_buf);
    ctx.free_buffer(x_buf);

    let got = run_res?;
    let m = compare_vectors(&got, &expected);
    Ok(make_result(
        "dw_convt1d_k3_s2",
        m,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "c32 t24".to_string(),
    ))
}

fn check_bidir_attn(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (seq_len, num_heads, head_dim) = (24usize, 4usize, 64usize);
    let total = seq_len * num_heads * head_dim;
    let q = rng.vec(total, 0.5);
    let k = rng.vec(total, 0.5);
    let v = rng.vec(total, 0.5);
    let expected = ref_bidir_attn(&q, &k, &v, seq_len, num_heads, head_dim);

    let q_buf = ctx.upload_f32(&q)?;
    let k_buf = match ctx.upload_f32(&k) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(q_buf);
            return Err(err);
        }
    };
    let v_buf = match ctx.upload_f32(&v) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(k_buf);
            ctx.free_buffer(q_buf);
            return Err(err);
        }
    };
    let o_buf = match ctx.alloc_device_buffer(total * 4) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(v_buf);
            ctx.free_buffer(k_buf);
            ctx.free_buffer(q_buf);
            return Err(err);
        }
    };

    let run_res = (|| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_bidir_attn(
            &mut batch,
            &q_buf,
            &k_buf,
            &v_buf,
            &o_buf,
            seq_len as u32,
            num_heads as u32,
            head_dim as u32,
        )?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&o_buf, total)
    })();

    ctx.free_buffer(o_buf);
    ctx.free_buffer(v_buf);
    ctx.free_buffer(k_buf);
    ctx.free_buffer(q_buf);

    let got = run_res?;
    let m = compare_vectors(&got, &expected);
    Ok(make_result(
        "bidir_attn",
        m,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "s24 h4 d64".to_string(),
    ))
}

fn check_layernorm(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (rows, cols) = (24usize, 128usize);
    let total = rows * cols;
    let eps = 1e-5f32;
    let alpha = 0.2f32;

    let x = rng.vec(total, 1.5);
    let res = rng.vec(total, 1.0);
    let gamma = rng.vec(cols, 1.0);
    let beta = rng.vec(cols, 0.5);
    let expected = ref_layernorm(&x, &res, &gamma, &beta, rows, cols, eps, alpha);

    let mut wb = Vec::with_capacity(cols * 2);
    wb.extend_from_slice(&gamma);
    wb.extend_from_slice(&beta);

    let x_buf = ctx.upload_f32(&x)?;
    let res_buf = match ctx.upload_f32(&res) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let wb_buf = match ctx.upload_f32(&wb) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(res_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let y_buf = match ctx.alloc_device_buffer(total * 4) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(wb_buf);
            ctx.free_buffer(res_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };

    let flags = LN_FLAG_ADD_RES | LN_FLAG_WEIGHT | LN_FLAG_BIAS | LN_FLAG_LEAKY_RELU;
    let run_res = (|| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_layernorm(
            &mut batch,
            &x_buf,
            &res_buf,
            &wb_buf,
            &y_buf,
            LayerNormArgs {
                rows: rows as u32,
                cols: cols as u32,
                w_f32_off: 0,
                b_f32_off: cols as u32,
                flags,
                eps,
                alpha,
            },
        )?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&y_buf, total)
    })();

    ctx.free_buffer(y_buf);
    ctx.free_buffer(wb_buf);
    ctx.free_buffer(res_buf);
    ctx.free_buffer(x_buf);

    let got = run_res?;
    let m = compare_vectors(&got, &expected);
    Ok(make_result(
        "layernorm",
        m,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "24x128 res+w+b+leaky".to_string(),
    ))
}

fn check_adain_1d(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    rng: &mut SplitMix64,
) -> SirenResult<GpuKernelCheckResult> {
    let t0 = Instant::now();
    let (channels, t_len) = (32usize, 64usize);
    let total = channels * t_len;
    let eps = 1e-5f32;
    let leaky_alpha = 0.2f32;

    let x = rng.vec(total, 1.5);
    let gamma = rng.vec(channels, 0.5);
    let beta = rng.vec(channels, 0.5);
    let snake_alpha: Vec<f32> = (0..channels)
        .map(|c| 0.5 + (c as f32 % 17.0) * 0.1)
        .collect();

    let expected_leaky = ref_adain_1d(&x, &gamma, &beta, None, channels, t_len, eps, leaky_alpha);
    let expected_snake = ref_adain_1d(
        &x,
        &gamma,
        &beta,
        Some(&snake_alpha),
        channels,
        t_len,
        eps,
        0.0,
    );

    let mut gb = Vec::with_capacity(channels * 2);
    gb.extend_from_slice(&gamma);
    gb.extend_from_slice(&beta);

    let x_buf = ctx.upload_f32(&x)?;
    let gb_buf = match ctx.upload_f32(&gb) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let a_buf = match ctx.upload_f32(&snake_alpha) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(gb_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };
    let y_buf = match ctx.alloc_device_buffer(total * 4) {
        Ok(b) => b,
        Err(err) => {
            ctx.free_buffer(a_buf);
            ctx.free_buffer(gb_buf);
            ctx.free_buffer(x_buf);
            return Err(err);
        }
    };

    let run_mode = |mode: AdainMode| -> SirenResult<Vec<f32>> {
        let mut batch = ctx.begin_batch()?;
        batch.barrier_transfer_to_compute();
        pipes.record_adain_1d(
            &mut batch,
            &x_buf,
            &gb_buf,
            &a_buf,
            &y_buf,
            Adain1dArgs {
                channels: channels as u32,
                t_len: t_len as u32,
                g_f32_off: 0,
                b_f32_off: channels as u32,
                a_f32_off: 0,
                mode,
                eps,
                leaky_alpha: if mode == AdainMode::LeakyRelu {
                    leaky_alpha
                } else {
                    0.0
                },
            },
        )?;
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        ctx.download_f32(&y_buf, total)
    };

    let got_leaky = run_mode(AdainMode::LeakyRelu);
    let got_snake = match &got_leaky {
        Ok(_) => run_mode(AdainMode::Snake),
        Err(_) => Ok(Vec::new()),
    };

    ctx.free_buffer(y_buf);
    ctx.free_buffer(a_buf);
    ctx.free_buffer(gb_buf);
    ctx.free_buffer(x_buf);

    let got_leaky = got_leaky?;
    let m_leaky = compare_vectors(&got_leaky, &expected_leaky);
    if !metrics_pass(m_leaky, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "adain_1d",
            m_leaky,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "leaky".to_string(),
        ));
    }

    let got_snake = got_snake?;
    let m_snake = compare_vectors(&got_snake, &expected_snake);
    if !metrics_pass(m_snake, F32_MAX_ABS_TOL) {
        return Ok(make_result(
            "adain_1d",
            m_snake,
            F32_MAX_ABS_TOL,
            t0.elapsed().as_secs_f64() * 1000.0,
            "snake".to_string(),
        ));
    }

    let worst = Metrics {
        finite: true,
        max_abs_err: m_leaky.max_abs_err.max(m_snake.max_abs_err),
        pearson_r: m_leaky.pearson_r.min(m_snake.pearson_r),
    };
    Ok(make_result(
        "adain_1d",
        worst,
        F32_MAX_ABS_TOL,
        t0.elapsed().as_secs_f64() * 1000.0,
        "leaky+snake".to_string(),
    ))
}
