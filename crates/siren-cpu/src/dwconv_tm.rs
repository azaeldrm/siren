//! Time-major `[T, C]` 1D signal primitives with scalar references and SIMD paths.
//!
//! Provides linear 1D interpolation (`align_corners = true`), depthwise 1D
//! convolutions with symmetric zero padding, and channel-wise residual
//! scale-add operations.

use siren_core::{SirenError, SirenResult};

use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint row ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint row ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

// ============================================================================
// Linear 1D interpolation (time-major `[T, C]`, align_corners = true)
// ============================================================================

#[inline]
fn lerp_row_plain(x0: &[f32], x1: &[f32], w0: f32, w1: f32, dst: &mut [f32]) {
    for ((d, &a), &b) in dst.iter_mut().zip(x0.iter()).zip(x1.iter()) {
        *d = w0 * a + w1 * b;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees slices have length `c`.
unsafe fn lerp_row_avx2(x0: &[f32], x1: &[f32], w0: f32, w1: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let vw0 = _mm256_set1_ps(w0);
    let vw1 = _mm256_set1_ps(w1);
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for `x0`, `x1`, and `dst`.
        unsafe {
            let v0 = _mm256_loadu_ps(x0.as_ptr().add(i));
            let v1 = _mm256_loadu_ps(x1.as_ptr().add(i));
            let out = _mm256_fmadd_ps(vw1, v1, _mm256_mul_ps(vw0, v0));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        }
        i += 8;
    }
    while i < len {
        dst[i] = w0 * x0[i] + w1 * x1[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees slices have length `c`.
unsafe fn lerp_row_neon(x0: &[f32], x1: &[f32], w0: f32, w1: f32, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = dst.len();
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let vw0 = unsafe { vdupq_n_f32(w0) };
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let vw1 = unsafe { vdupq_n_f32(w1) };
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` for `x0`, `x1`, and `dst`.
        unsafe {
            let v0 = vld1q_f32(x0.as_ptr().add(i));
            let v1 = vld1q_f32(x1.as_ptr().add(i));
            let out = vfmaq_f32(vmulq_f32(vw0, v0), vw1, v1);
            vst1q_f32(dst.as_mut_ptr().add(i), out);
        }
        i += 4;
    }
    while i < len {
        dst[i] = w0 * x0[i] + w1 * x1[i];
        i += 1;
    }
}

fn validate_interp_args(
    x: &[f32],
    t_in: usize,
    c: usize,
    t_out: usize,
    out: &[f32],
) -> SirenResult<()> {
    if t_in == 0 {
        return Err(SirenError::invalid_use(
            "interpolate_linear_1d_tm_f32: t_in must be > 0",
        ));
    }
    let in_len = t_in
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use("interpolate_linear_1d_tm_f32: input overflow"))?;
    let out_len = t_out
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use("interpolate_linear_1d_tm_f32: output overflow"))?;
    if x.len() < in_len {
        return Err(SirenError::invalid_use(
            "interpolate_linear_1d_tm_f32: input buffer too short",
        ));
    }
    if out.len() < out_len {
        return Err(SirenError::invalid_use(
            "interpolate_linear_1d_tm_f32: output buffer too short",
        ));
    }
    Ok(())
}

/// Plain scalar reference for time-major `[T, C]` linear interpolation with
/// `align_corners = true`.
pub fn interpolate_linear_1d_tm_f32_plain(
    x: &[f32],
    t_in: usize,
    c: usize,
    t_out: usize,
    out: &mut [f32],
) -> SirenResult<()> {
    if t_out == 0 || c == 0 {
        return Ok(());
    }
    validate_interp_args(x, t_in, c, t_out, out)?;

    if t_in == 1 || t_out == 1 {
        let src = &x[..c];
        for to in 0..t_out {
            out[to * c..(to + 1) * c].copy_from_slice(src);
        }
        return Ok(());
    }

    let scale = (t_in - 1) as f64 / (t_out - 1) as f64;
    for to in 0..t_out {
        let pos = (to as f64) * scale;
        let i0 = (pos.floor() as usize).min(t_in - 1);
        let i1 = (i0 + 1).min(t_in - 1);
        let frac = (pos - i0 as f64) as f32;
        let dst = &mut out[to * c..(to + 1) * c];
        if frac == 0.0 || i0 == i1 {
            dst.copy_from_slice(&x[i0 * c..(i0 + 1) * c]);
        } else {
            let x0 = &x[i0 * c..(i0 + 1) * c];
            let x1 = &x[i1 * c..(i1 + 1) * c];
            lerp_row_plain(x0, x1, 1.0 - frac, frac, dst);
        }
    }
    Ok(())
}

/// SIMD time-major `[T, C]` linear interpolation with `align_corners = true`.
pub fn interpolate_linear_1d_tm_f32(
    x: &[f32],
    t_in: usize,
    c: usize,
    t_out: usize,
    out: &mut [f32],
) -> SirenResult<()> {
    if t_out == 0 || c == 0 {
        return Ok(());
    }
    validate_interp_args(x, t_in, c, t_out, out)?;

    if t_in == 1 || t_out == 1 {
        let src = &x[..c];
        for to in 0..t_out {
            out[to * c..(to + 1) * c].copy_from_slice(src);
        }
        return Ok(());
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let scale = (t_in - 1) as f64 / (t_out - 1) as f64;
    for to in 0..t_out {
        let pos = (to as f64) * scale;
        let i0 = (pos.floor() as usize).min(t_in - 1);
        let i1 = (i0 + 1).min(t_in - 1);
        let frac = (pos - i0 as f64) as f32;
        let dst = &mut out[to * c..(to + 1) * c];
        if frac == 0.0 || i0 == i1 {
            dst.copy_from_slice(&x[i0 * c..(i0 + 1) * c]);
        } else {
            let w0 = 1.0 - frac;
            let w1 = frac;
            let x0 = &x[i0 * c..(i0 + 1) * c];
            let x1 = &x[i1 * c..(i1 + 1) * c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Feature check passed and all slices have length `c`.
                unsafe { lerp_row_avx2(x0, x1, w0, w1, dst) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64 and all slices have length `c`.
                unsafe { lerp_row_neon(x0, x1, w0, w1, dst) };
                continue;
            }
            #[allow(unreachable_code)]
            lerp_row_plain(x0, x1, w0, w1, dst);
        }
    }
    Ok(())
}

// ============================================================================
// Depthwise 1D convolution (kernel = 3, stride = 1, padding = 1, time-major)
// ============================================================================

/// Pre-transposed weights `[3, C]` and bias `[C]` for time-major depthwise
/// 1D convolution with `kernel = 3, stride = 1, padding = 1`.
pub struct DwConv1dK3TmWeights {
    w0: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    bias: Vec<f32>,
    channels: usize,
}

impl DwConv1dK3TmWeights {
    /// Construct from `[C, 3]` channel-major weights where channel `ch` stores
    /// `[w0, w1, w2]` contiguously.
    pub fn from_c_major(
        weight_c3: &[f32],
        bias: Option<&[f32]>,
        channels: usize,
    ) -> SirenResult<Self> {
        let min_w = channels
            .checked_mul(3)
            .ok_or_else(|| SirenError::invalid_use("DwConv1dK3TmWeights: size overflow"))?;
        if weight_c3.len() < min_w {
            return Err(SirenError::invalid_use(
                "DwConv1dK3TmWeights: weight buffer too short",
            ));
        }
        let bias_vec = if let Some(b) = bias {
            if b.len() < channels {
                return Err(SirenError::invalid_use(
                    "DwConv1dK3TmWeights: bias buffer too short",
                ));
            }
            b[..channels].to_vec()
        } else {
            vec![0.0f32; channels]
        };

        let mut w0 = Vec::with_capacity(channels);
        let mut w1 = Vec::with_capacity(channels);
        let mut w2 = Vec::with_capacity(channels);
        for ch in 0..channels {
            let base = ch * 3;
            w0.push(weight_c3[base]);
            w1.push(weight_c3[base + 1]);
            w2.push(weight_c3[base + 2]);
        }

        Ok(Self {
            w0,
            w1,
            w2,
            bias: bias_vec,
            channels,
        })
    }

    /// Construct from `[3, C]` kernel-major weights.
    pub fn from_k_major(
        weight_kc: &[f32],
        bias: Option<&[f32]>,
        channels: usize,
    ) -> SirenResult<Self> {
        let min_w = channels
            .checked_mul(3)
            .ok_or_else(|| SirenError::invalid_use("DwConv1dK3TmWeights: size overflow"))?;
        if weight_kc.len() < min_w {
            return Err(SirenError::invalid_use(
                "DwConv1dK3TmWeights: weight buffer too short",
            ));
        }
        let bias_vec = if let Some(b) = bias {
            if b.len() < channels {
                return Err(SirenError::invalid_use(
                    "DwConv1dK3TmWeights: bias buffer too short",
                ));
            }
            b[..channels].to_vec()
        } else {
            vec![0.0f32; channels]
        };

        Ok(Self {
            w0: weight_kc[..channels].to_vec(),
            w1: weight_kc[channels..2 * channels].to_vec(),
            w2: weight_kc[2 * channels..3 * channels].to_vec(),
            bias: bias_vec,
            channels,
        })
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn w0(&self) -> &[f32] {
        &self.w0
    }

    #[inline]
    pub fn w1(&self) -> &[f32] {
        &self.w1
    }

    #[inline]
    pub fn w2(&self) -> &[f32] {
        &self.w2
    }

    #[inline]
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }
}

#[inline]
fn dwconv_k3_row_plain(
    x_prev: Option<&[f32]>,
    x_cur: &[f32],
    x_next: Option<&[f32]>,
    w: &DwConv1dK3TmWeights,
    dst: &mut [f32],
) {
    let c = w.channels;
    for ch in 0..c {
        let mut acc = w.bias[ch] + w.w1[ch] * x_cur[ch];
        if let Some(xp) = x_prev {
            acc += w.w0[ch] * xp[ch];
        }
        if let Some(xn) = x_next {
            acc += w.w2[ch] * xn[ch];
        }
        dst[ch] = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all present slices have length `w.channels`.
unsafe fn dwconv_k3_row_interior_avx2(
    x_prev: &[f32],
    x_cur: &[f32],
    x_next: &[f32],
    w: &DwConv1dK3TmWeights,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let c = w.channels;
    let mut i = 0usize;
    while i + 8 <= c {
        // SAFETY: `i + 8 <= c` for all input, weight, bias, and output slices.
        unsafe {
            let mut acc = _mm256_loadu_ps(w.bias.as_ptr().add(i));
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(w.w0.as_ptr().add(i)),
                _mm256_loadu_ps(x_prev.as_ptr().add(i)),
                acc,
            );
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(w.w1.as_ptr().add(i)),
                _mm256_loadu_ps(x_cur.as_ptr().add(i)),
                acc,
            );
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(w.w2.as_ptr().add(i)),
                _mm256_loadu_ps(x_next.as_ptr().add(i)),
                acc,
            );
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), acc);
        }
        i += 8;
    }
    while i < c {
        dst[i] = w.bias[i] + w.w0[i] * x_prev[i] + w.w1[i] * x_cur[i] + w.w2[i] * x_next[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all present slices have length `w.channels`.
unsafe fn dwconv_k3_row_edge_avx2(
    x_prev: Option<&[f32]>,
    x_cur: &[f32],
    x_next: Option<&[f32]>,
    w: &DwConv1dK3TmWeights,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let c = w.channels;
    let mut i = 0usize;
    while i + 8 <= c {
        // SAFETY: `i + 8 <= c` for all input, weight, bias, and output slices.
        unsafe {
            let mut acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(w.w1.as_ptr().add(i)),
                _mm256_loadu_ps(x_cur.as_ptr().add(i)),
                _mm256_loadu_ps(w.bias.as_ptr().add(i)),
            );
            if let Some(xp) = x_prev {
                acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w.w0.as_ptr().add(i)),
                    _mm256_loadu_ps(xp.as_ptr().add(i)),
                    acc,
                );
            }
            if let Some(xn) = x_next {
                acc = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w.w2.as_ptr().add(i)),
                    _mm256_loadu_ps(xn.as_ptr().add(i)),
                    acc,
                );
            }
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), acc);
        }
        i += 8;
    }
    while i < c {
        let mut acc = w.bias[i] + w.w1[i] * x_cur[i];
        if let Some(xp) = x_prev {
            acc += w.w0[i] * xp[i];
        }
        if let Some(xn) = x_next {
            acc += w.w2[i] * xn[i];
        }
        dst[i] = acc;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slices have length `w.channels`.
unsafe fn dwconv_k3_row_interior_neon(
    x_prev: &[f32],
    x_cur: &[f32],
    x_next: &[f32],
    w: &DwConv1dK3TmWeights,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let c = w.channels;
    let mut i = 0usize;
    while i + 4 <= c {
        // SAFETY: `i + 4 <= c` for all input, weight, bias, and output slices.
        unsafe {
            let mut acc = vld1q_f32(w.bias.as_ptr().add(i));
            acc = vfmaq_f32(
                acc,
                vld1q_f32(w.w0.as_ptr().add(i)),
                vld1q_f32(x_prev.as_ptr().add(i)),
            );
            acc = vfmaq_f32(
                acc,
                vld1q_f32(w.w1.as_ptr().add(i)),
                vld1q_f32(x_cur.as_ptr().add(i)),
            );
            acc = vfmaq_f32(
                acc,
                vld1q_f32(w.w2.as_ptr().add(i)),
                vld1q_f32(x_next.as_ptr().add(i)),
            );
            vst1q_f32(dst.as_mut_ptr().add(i), acc);
        }
        i += 4;
    }
    while i < c {
        dst[i] = w.bias[i] + w.w0[i] * x_prev[i] + w.w1[i] * x_cur[i] + w.w2[i] * x_next[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all present slices have length `w.channels`.
unsafe fn dwconv_k3_row_edge_neon(
    x_prev: Option<&[f32]>,
    x_cur: &[f32],
    x_next: Option<&[f32]>,
    w: &DwConv1dK3TmWeights,
    dst: &mut [f32],
) {
    use std::arch::aarch64::*;
    let c = w.channels;
    let mut i = 0usize;
    while i + 4 <= c {
        // SAFETY: `i + 4 <= c` for all input, weight, bias, and output slices.
        unsafe {
            let mut acc = vfmaq_f32(
                vld1q_f32(w.bias.as_ptr().add(i)),
                vld1q_f32(w.w1.as_ptr().add(i)),
                vld1q_f32(x_cur.as_ptr().add(i)),
            );
            if let Some(xp) = x_prev {
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(w.w0.as_ptr().add(i)),
                    vld1q_f32(xp.as_ptr().add(i)),
                );
            }
            if let Some(xn) = x_next {
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(w.w2.as_ptr().add(i)),
                    vld1q_f32(xn.as_ptr().add(i)),
                );
            }
            vst1q_f32(dst.as_mut_ptr().add(i), acc);
        }
        i += 4;
    }
    while i < c {
        let mut acc = w.bias[i] + w.w1[i] * x_cur[i];
        if let Some(xp) = x_prev {
            acc += w.w0[i] * xp[i];
        }
        if let Some(xn) = x_next {
            acc += w.w2[i] * xn[i];
        }
        dst[i] = acc;
        i += 1;
    }
}

fn validate_tm_io(x: &[f32], t_len: usize, c: usize, out: &[f32], label: &str) -> SirenResult<()> {
    let total = t_len
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use(format!("{label}: size overflow")))?;
    if x.len() < total {
        return Err(SirenError::invalid_use(format!(
            "{label}: input buffer too short"
        )));
    }
    if out.len() < total {
        return Err(SirenError::invalid_use(format!(
            "{label}: output buffer too short"
        )));
    }
    Ok(())
}

#[inline]
fn dwconv_k3_rows_fast(
    x: &[f32],
    t_len: usize,
    t0: usize,
    t1: usize,
    w: &DwConv1dK3TmWeights,
    out_range: &mut [f32],
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) {
    let c = w.channels;
    for t in t0..t1 {
        let dst = &mut out_range[(t - t0) * c..(t - t0 + 1) * c];
        let x_cur = &x[t * c..(t + 1) * c];
        if t > 0 && t + 1 < t_len {
            let x_prev = &x[(t - 1) * c..t * c];
            let x_next = &x[(t + 1) * c..(t + 2) * c];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Feature check passed and all slices have length `c`.
                unsafe { dwconv_k3_row_interior_avx2(x_prev, x_cur, x_next, w, dst) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64 and all slices have length `c`.
                unsafe { dwconv_k3_row_interior_neon(x_prev, x_cur, x_next, w, dst) };
                continue;
            }
            #[allow(unreachable_code)]
            dwconv_k3_row_plain(Some(x_prev), x_cur, Some(x_next), w, dst);
        } else {
            let x_prev = (t > 0).then(|| &x[(t - 1) * c..t * c]);
            let x_next = (t + 1 < t_len).then(|| &x[(t + 1) * c..(t + 2) * c]);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: Feature check passed and all present slices have length `c`.
                unsafe { dwconv_k3_row_edge_avx2(x_prev, x_cur, x_next, w, dst) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64 and all present slices have length `c`.
                unsafe { dwconv_k3_row_edge_neon(x_prev, x_cur, x_next, w, dst) };
                continue;
            }
            #[allow(unreachable_code)]
            dwconv_k3_row_plain(x_prev, x_cur, x_next, w, dst);
        }
    }
}

/// Plain scalar reference for time-major depthwise 1D convolution with
/// `kernel = 3, stride = 1, padding = 1` (zero padding).
pub fn dwconv1d_k3_tm_f32_plain(
    x: &[f32],
    t_len: usize,
    w: &DwConv1dK3TmWeights,
    out: &mut [f32],
) -> SirenResult<()> {
    validate_tm_io(x, t_len, w.channels, out, "dwconv1d_k3_tm_f32_plain")?;
    let c = w.channels;
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    for t in 0..t_len {
        let x_prev = (t > 0).then(|| &x[(t - 1) * c..t * c]);
        let x_cur = &x[t * c..(t + 1) * c];
        let x_next = (t + 1 < t_len).then(|| &x[(t + 1) * c..(t + 2) * c]);
        let dst = &mut out[t * c..(t + 1) * c];
        dwconv_k3_row_plain(x_prev, x_cur, x_next, w, dst);
    }
    Ok(())
}

/// SIMD time-major depthwise 1D convolution with
/// `kernel = 3, stride = 1, padding = 1` (zero padding).
pub fn dwconv1d_k3_tm_f32(
    x: &[f32],
    t_len: usize,
    w: &DwConv1dK3TmWeights,
    out: &mut [f32],
) -> SirenResult<()> {
    validate_tm_io(x, t_len, w.channels, out, "dwconv1d_k3_tm_f32")?;
    if t_len == 0 || w.channels == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    dwconv_k3_rows_fast(
        x,
        t_len,
        0,
        t_len,
        w,
        &mut out[..t_len * w.channels],
        #[cfg(target_arch = "x86_64")]
        use_avx2,
    );
    Ok(())
}

/// Multithreaded SIMD time-major depthwise 1D convolution with
/// `kernel = 3, stride = 1, padding = 1` (zero padding).
pub fn dwconv1d_k3_tm_f32_par(
    pool: &CpuPool,
    x: &[f32],
    t_len: usize,
    w: &DwConv1dK3TmWeights,
    out: &mut [f32],
) -> SirenResult<()> {
    validate_tm_io(x, t_len, w.channels, out, "dwconv1d_k3_tm_f32_par")?;
    let c = w.channels;
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    let _op = crate::op_profile::scope_conv("dwconv_k3_tm", c, c, t_len, 3, 1, 1);
    if t_len < 16 || pool.num_threads() <= 1 {
        return dwconv1d_k3_tm_f32(x, t_len, w, out);
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let x_ptr = SendConstPtr(x.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    let total = t_len * c;

    pool.parallel_for(t_len, 4, |t0, t1| {
        // SAFETY: Caller-validated bounds; each worker reads shared `x` and writes disjoint rows `t0..t1`.
        let x_slice = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr(), total) };
        // SAFETY: Disjoint row range `[t0 * c .. t1 * c]` within `out`.
        let out_slice =
            unsafe { std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(t0 * c), (t1 - t0) * c) };
        dwconv_k3_rows_fast(
            x_slice,
            t_len,
            t0,
            t1,
            w,
            out_slice,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    });
    Ok(())
}

// ============================================================================
// General odd-kernel depthwise 1D convolution (`[K, C]` weights, time-major)
// ============================================================================

#[inline]
fn fmadd_row_plain(dst: &mut [f32], w_row: &[f32], x_row: &[f32]) {
    for ((d, &wv), &xv) in dst.iter_mut().zip(w_row.iter()).zip(x_row.iter()) {
        *d += wv * xv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all slices have length `c`.
unsafe fn fmadd_row_avx2(dst: &mut [f32], w_row: &[f32], x_row: &[f32]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for `dst`, `w_row`, and `x_row`.
        unsafe {
            let acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(w_row.as_ptr().add(i)),
                _mm256_loadu_ps(x_row.as_ptr().add(i)),
                _mm256_loadu_ps(dst.as_ptr().add(i)),
            );
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), acc);
        }
        i += 8;
    }
    while i < len {
        dst[i] += w_row[i] * x_row[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slices have length `c`.
unsafe fn fmadd_row_neon(dst: &mut [f32], w_row: &[f32], x_row: &[f32]) {
    use std::arch::aarch64::*;
    let len = dst.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` for `dst`, `w_row`, and `x_row`.
        unsafe {
            let acc = vfmaq_f32(
                vld1q_f32(dst.as_ptr().add(i)),
                vld1q_f32(w_row.as_ptr().add(i)),
                vld1q_f32(x_row.as_ptr().add(i)),
            );
            vst1q_f32(dst.as_mut_ptr().add(i), acc);
        }
        i += 4;
    }
    while i < len {
        dst[i] += w_row[i] * x_row[i];
        i += 1;
    }
}

fn validate_dwconv_general_args(
    x: &[f32],
    t_len: usize,
    c: usize,
    weight_kc: &[f32],
    kernel: usize,
    bias: Option<&[f32]>,
    out: &[f32],
    label: &str,
) -> SirenResult<()> {
    if kernel == 0 || kernel.is_multiple_of(2) {
        return Err(SirenError::invalid_use(format!(
            "{label}: kernel must be odd and >= 1"
        )));
    }
    validate_tm_io(x, t_len, c, out, label)?;
    let w_len = kernel
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use(format!("{label}: weight overflow")))?;
    if weight_kc.len() < w_len {
        return Err(SirenError::invalid_use(format!(
            "{label}: weight buffer too short"
        )));
    }
    if let Some(b) = bias
        && b.len() < c
    {
        return Err(SirenError::invalid_use(format!(
            "{label}: bias buffer too short"
        )));
    }
    Ok(())
}

/// Plain scalar reference for general odd-kernel time-major depthwise 1D
/// convolution using `[K, C]` weights and symmetric zero padding.
pub fn dwconv1d_tm_f32_plain(
    x: &[f32],
    t_len: usize,
    c: usize,
    weight_kc: &[f32],
    kernel: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> SirenResult<()> {
    validate_dwconv_general_args(
        x,
        t_len,
        c,
        weight_kc,
        kernel,
        bias,
        out,
        "dwconv1d_tm_f32_plain",
    )?;
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    let pad = (kernel / 2) as isize;
    for t in 0..t_len {
        let dst = &mut out[t * c..(t + 1) * c];
        if let Some(b) = bias {
            dst.copy_from_slice(&b[..c]);
        } else {
            dst.fill(0.0);
        }
        for ki in 0..kernel {
            let ti = t as isize + ki as isize - pad;
            if ti >= 0 && (ti as usize) < t_len {
                let tu = ti as usize;
                fmadd_row_plain(
                    dst,
                    &weight_kc[ki * c..(ki + 1) * c],
                    &x[tu * c..(tu + 1) * c],
                );
            }
        }
    }
    Ok(())
}

/// SIMD general odd-kernel time-major depthwise 1D convolution using `[K, C]`
/// weights and symmetric zero padding.
pub fn dwconv1d_tm_f32(
    x: &[f32],
    t_len: usize,
    c: usize,
    weight_kc: &[f32],
    kernel: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> SirenResult<()> {
    validate_dwconv_general_args(x, t_len, c, weight_kc, kernel, bias, out, "dwconv1d_tm_f32")?;
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let pad = (kernel / 2) as isize;
    for t in 0..t_len {
        let dst = &mut out[t * c..(t + 1) * c];
        if let Some(b) = bias {
            dst.copy_from_slice(&b[..c]);
        } else {
            dst.fill(0.0);
        }
        for ki in 0..kernel {
            let ti = t as isize + ki as isize - pad;
            if ti >= 0 && (ti as usize) < t_len {
                let tu = ti as usize;
                let w_row = &weight_kc[ki * c..(ki + 1) * c];
                let x_row = &x[tu * c..(tu + 1) * c];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    // SAFETY: Feature check passed and all slices have length `c`.
                    unsafe { fmadd_row_avx2(dst, w_row, x_row) };
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: NEON is baseline on aarch64 and all slices have length `c`.
                    unsafe { fmadd_row_neon(dst, w_row, x_row) };
                    continue;
                }
                #[allow(unreachable_code)]
                fmadd_row_plain(dst, w_row, x_row);
            }
        }
    }
    Ok(())
}

// ============================================================================
// Channel-wise residual scale-add: dst[t, c] = residual[t, c] + x[t, c] * gamma[c]
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all slices have length `c`.
unsafe fn residual_scale_add_row_avx2(residual: &[f32], x: &[f32], gamma: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for `residual`, `x`, `gamma`, and `dst`.
        unsafe {
            let out = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(i)),
                _mm256_loadu_ps(gamma.as_ptr().add(i)),
                _mm256_loadu_ps(residual.as_ptr().add(i)),
            );
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        }
        i += 8;
    }
    while i < len {
        dst[i] = residual[i] + x[i] * gamma[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all slices have length `c`.
unsafe fn residual_scale_add_inplace_row_avx2(residual: &mut [f32], x: &[f32], gamma: &[f32]) {
    use std::arch::x86_64::*;
    let len = residual.len();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for `residual`, `x`, and `gamma`.
        unsafe {
            let out = _mm256_fmadd_ps(
                _mm256_loadu_ps(x.as_ptr().add(i)),
                _mm256_loadu_ps(gamma.as_ptr().add(i)),
                _mm256_loadu_ps(residual.as_ptr().add(i)),
            );
            _mm256_storeu_ps(residual.as_mut_ptr().add(i), out);
        }
        i += 8;
    }
    while i < len {
        residual[i] += x[i] * gamma[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slices have length `c`.
unsafe fn residual_scale_add_row_neon(residual: &[f32], x: &[f32], gamma: &[f32], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = dst.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` for `residual`, `x`, `gamma`, and `dst`.
        unsafe {
            let out = vfmaq_f32(
                vld1q_f32(residual.as_ptr().add(i)),
                vld1q_f32(x.as_ptr().add(i)),
                vld1q_f32(gamma.as_ptr().add(i)),
            );
            vst1q_f32(dst.as_mut_ptr().add(i), out);
        }
        i += 4;
    }
    while i < len {
        dst[i] = residual[i] + x[i] * gamma[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slices have length `c`.
unsafe fn residual_scale_add_inplace_row_neon(residual: &mut [f32], x: &[f32], gamma: &[f32]) {
    use std::arch::aarch64::*;
    let len = residual.len();
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` for `residual`, `x`, and `gamma`.
        unsafe {
            let out = vfmaq_f32(
                vld1q_f32(residual.as_ptr().add(i)),
                vld1q_f32(x.as_ptr().add(i)),
                vld1q_f32(gamma.as_ptr().add(i)),
            );
            vst1q_f32(residual.as_mut_ptr().add(i), out);
        }
        i += 4;
    }
    while i < len {
        residual[i] += x[i] * gamma[i];
        i += 1;
    }
}

/// Plain scalar reference for `dst[t, c] = residual[t, c] + x[t, c] * gamma[c]`.
pub fn residual_scale_add_f32_plain(
    residual: &[f32],
    x: &[f32],
    gamma: &[f32],
    t_len: usize,
    c: usize,
    dst: &mut [f32],
) -> SirenResult<()> {
    let total = t_len
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use("residual_scale_add_f32_plain: size overflow"))?;
    if residual.len() < total || x.len() < total || dst.len() < total || gamma.len() < c {
        return Err(SirenError::invalid_use(
            "residual_scale_add_f32_plain: buffer too short",
        ));
    }
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    let g = &gamma[..c];
    for t in 0..t_len {
        let off = t * c;
        for ch in 0..c {
            dst[off + ch] = residual[off + ch] + x[off + ch] * g[ch];
        }
    }
    Ok(())
}

/// SIMD `dst[t, c] = residual[t, c] + x[t, c] * gamma[c]`.
pub fn residual_scale_add_f32(
    residual: &[f32],
    x: &[f32],
    gamma: &[f32],
    t_len: usize,
    c: usize,
    dst: &mut [f32],
) -> SirenResult<()> {
    let total = t_len
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use("residual_scale_add_f32: size overflow"))?;
    if residual.len() < total || x.len() < total || dst.len() < total || gamma.len() < c {
        return Err(SirenError::invalid_use(
            "residual_scale_add_f32: buffer too short",
        ));
    }
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let g = &gamma[..c];
    for t in 0..t_len {
        let off = t * c;
        let r_row = &residual[off..off + c];
        let x_row = &x[off..off + c];
        let d_row = &mut dst[off..off + c];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: Feature check passed and all slices have length `c`.
            unsafe { residual_scale_add_row_avx2(r_row, x_row, g, d_row) };
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and all slices have length `c`.
            unsafe { residual_scale_add_row_neon(r_row, x_row, g, d_row) };
            continue;
        }
        #[allow(unreachable_code)]
        for ch in 0..c {
            d_row[ch] = r_row[ch] + x_row[ch] * g[ch];
        }
    }
    Ok(())
}

/// Plain scalar reference for in-place `residual[t, c] += x[t, c] * gamma[c]`.
pub fn residual_scale_add_inplace_f32_plain(
    residual: &mut [f32],
    x: &[f32],
    gamma: &[f32],
    t_len: usize,
    c: usize,
) -> SirenResult<()> {
    let total = t_len.checked_mul(c).ok_or_else(|| {
        SirenError::invalid_use("residual_scale_add_inplace_f32_plain: size overflow")
    })?;
    if residual.len() < total || x.len() < total || gamma.len() < c {
        return Err(SirenError::invalid_use(
            "residual_scale_add_inplace_f32_plain: buffer too short",
        ));
    }
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    let g = &gamma[..c];
    for t in 0..t_len {
        let off = t * c;
        for ch in 0..c {
            residual[off + ch] += x[off + ch] * g[ch];
        }
    }
    Ok(())
}

/// SIMD in-place `residual[t, c] += x[t, c] * gamma[c]`.
pub fn residual_scale_add_inplace_f32(
    residual: &mut [f32],
    x: &[f32],
    gamma: &[f32],
    t_len: usize,
    c: usize,
) -> SirenResult<()> {
    let total = t_len
        .checked_mul(c)
        .ok_or_else(|| SirenError::invalid_use("residual_scale_add_inplace_f32: size overflow"))?;
    if residual.len() < total || x.len() < total || gamma.len() < c {
        return Err(SirenError::invalid_use(
            "residual_scale_add_inplace_f32: buffer too short",
        ));
    }
    if t_len == 0 || c == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let g = &gamma[..c];
    for t in 0..t_len {
        let off = t * c;
        let r_row = &mut residual[off..off + c];
        let x_row = &x[off..off + c];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: Feature check passed and all slices have length `c`.
            unsafe { residual_scale_add_inplace_row_avx2(r_row, x_row, g) };
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and all slices have length `c`.
            unsafe { residual_scale_add_inplace_row_neon(r_row, x_row, g) };
            continue;
        }
        #[allow(unreachable_code)]
        for ch in 0..c {
            r_row[ch] += x_row[ch] * g[ch];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*seed >> 33) as u32) & 0x00FF_FFFF;
        (bits as f32 / 8_388_608.0) - 1.0
    }

    fn fill_rand(seed: &mut u64, len: usize) -> Vec<f32> {
        (0..len).map(|_| pseudo_rand(seed)).collect()
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn interpolate_linear_matches_plain() {
        let mut seed = 0x1234_5678u64;
        for &t_in in &[1usize, 2, 3, 5, 17] {
            for &t_out in &[0usize, 1, 2, 4, 17, 65] {
                for &c in &[1usize, 7, 16, 512, 768] {
                    let x = fill_rand(&mut seed, t_in * c);
                    let mut out_plain = vec![-1.0f32; t_out * c];
                    let mut out_fast = vec![-2.0f32; t_out * c];
                    interpolate_linear_1d_tm_f32_plain(&x, t_in, c, t_out, &mut out_plain).unwrap();
                    interpolate_linear_1d_tm_f32(&x, t_in, c, t_out, &mut out_fast).unwrap();
                    let err = max_abs_diff(&out_plain, &out_fast);
                    assert!(
                        err <= 1e-5,
                        "interp t_in={t_in} t_out={t_out} c={c}: err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn interpolate_linear_align_corners_exact_values() {
        let x = vec![0.0f32, 10.0, 4.0, 20.0];
        let mut out = vec![0.0f32; 3 * 2];
        interpolate_linear_1d_tm_f32(&x, 2, 2, 3, &mut out).unwrap();
        let expected = [0.0f32, 10.0, 2.0, 15.0, 4.0, 20.0];
        assert!(max_abs_diff(&out, &expected) <= 1e-6);

        assert!(interpolate_linear_1d_tm_f32(&[], 0, 4, 4, &mut [0.0; 16]).is_err());
    }

    #[test]
    fn dwconv_k3_matches_plain_and_par() {
        let mut seed = 0xCAFE_BABEu64;
        let pool = CpuPool::new(4);
        for &t_len in &[1usize, 2, 3, 5, 17, 65] {
            for &c in &[1usize, 7, 16, 512, 768] {
                let x = fill_rand(&mut seed, t_len * c);
                let w_c3 = fill_rand(&mut seed, c * 3);
                let bias = fill_rand(&mut seed, c);
                let weights = DwConv1dK3TmWeights::from_c_major(&w_c3, Some(&bias), c).unwrap();

                let mut out_plain = vec![0.0f32; t_len * c];
                let mut out_fast = vec![0.0f32; t_len * c];
                let mut out_par = vec![0.0f32; t_len * c];
                dwconv1d_k3_tm_f32_plain(&x, t_len, &weights, &mut out_plain).unwrap();
                dwconv1d_k3_tm_f32(&x, t_len, &weights, &mut out_fast).unwrap();
                dwconv1d_k3_tm_f32_par(&pool, &x, t_len, &weights, &mut out_par).unwrap();

                let err_fast = max_abs_diff(&out_plain, &out_fast);
                let err_par = max_abs_diff(&out_plain, &out_par);
                assert!(
                    err_fast <= 1e-5,
                    "dwconv k3 t={t_len} c={c}: fast err={err_fast}"
                );
                assert!(
                    err_par <= 1e-5,
                    "dwconv k3 t={t_len} c={c}: par err={err_par}"
                );
            }
        }
    }

    #[test]
    fn dwconv_k3_from_k_major_matches_c_major() {
        let mut seed = 0xABCD_1234u64;
        let c = 13;
        let w_c3 = fill_rand(&mut seed, c * 3);
        let mut w_kc = vec![0.0f32; c * 3];
        for ch in 0..c {
            w_kc[ch] = w_c3[ch * 3];
            w_kc[c + ch] = w_c3[ch * 3 + 1];
            w_kc[2 * c + ch] = w_c3[ch * 3 + 2];
        }
        let a = DwConv1dK3TmWeights::from_c_major(&w_c3, None, c).unwrap();
        let b = DwConv1dK3TmWeights::from_k_major(&w_kc, None, c).unwrap();
        assert_eq!(a.w0(), b.w0());
        assert_eq!(a.w1(), b.w1());
        assert_eq!(a.w2(), b.w2());
        assert_eq!(a.bias(), b.bias());
    }

    #[test]
    fn dwconv_general_matches_plain_and_k3() {
        let mut seed = 0x7777_8888u64;
        for &kernel in &[3usize, 5, 7] {
            for &t_len in &[1usize, 5, 17] {
                for &c in &[1usize, 7, 16, 65] {
                    let x = fill_rand(&mut seed, t_len * c);
                    let w_kc = fill_rand(&mut seed, kernel * c);
                    let bias = fill_rand(&mut seed, c);
                    let mut out_plain = vec![0.0f32; t_len * c];
                    let mut out_fast = vec![0.0f32; t_len * c];
                    dwconv1d_tm_f32_plain(&x, t_len, c, &w_kc, kernel, Some(&bias), &mut out_plain)
                        .unwrap();
                    dwconv1d_tm_f32(&x, t_len, c, &w_kc, kernel, Some(&bias), &mut out_fast)
                        .unwrap();
                    assert!(
                        max_abs_diff(&out_plain, &out_fast) <= 1e-5,
                        "dwconv k={kernel} t={t_len} c={c}"
                    );
                    if kernel == 3 {
                        let wk3 = DwConv1dK3TmWeights::from_k_major(&w_kc, Some(&bias), c).unwrap();
                        let mut out_k3 = vec![0.0f32; t_len * c];
                        dwconv1d_k3_tm_f32(&x, t_len, &wk3, &mut out_k3).unwrap();
                        assert!(max_abs_diff(&out_plain, &out_k3) <= 1e-5);
                    }
                }
            }
        }
        assert!(dwconv1d_tm_f32(&[0.0; 4], 2, 2, &[0.0; 8], 4, None, &mut [0.0; 4]).is_err());
    }

    #[test]
    fn residual_scale_add_matches_plain() {
        let mut seed = 0xDEAD_BEEFu64;
        for &t_len in &[1usize, 2, 3, 5, 17, 65] {
            for &c in &[1usize, 7, 16, 512, 768] {
                let res = fill_rand(&mut seed, t_len * c);
                let x = fill_rand(&mut seed, t_len * c);
                let gamma = fill_rand(&mut seed, c);

                let mut dst_plain = vec![0.0f32; t_len * c];
                let mut dst_fast = vec![0.0f32; t_len * c];
                residual_scale_add_f32_plain(&res, &x, &gamma, t_len, c, &mut dst_plain).unwrap();
                residual_scale_add_f32(&res, &x, &gamma, t_len, c, &mut dst_fast).unwrap();
                assert!(
                    max_abs_diff(&dst_plain, &dst_fast) <= 1e-5,
                    "res_add t={t_len} c={c}"
                );

                let mut r_plain = res.clone();
                let mut r_fast = res.clone();
                residual_scale_add_inplace_f32_plain(&mut r_plain, &x, &gamma, t_len, c).unwrap();
                residual_scale_add_inplace_f32(&mut r_fast, &x, &gamma, t_len, c).unwrap();
                assert!(max_abs_diff(&dst_plain, &r_plain) <= 1e-6);
                assert!(
                    max_abs_diff(&r_plain, &r_fast) <= 1e-5,
                    "res_add_inplace t={t_len} c={c}"
                );
            }
        }
    }
}
