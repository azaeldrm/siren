//! 1D convolution and transposed 1D convolution kernels (scalar, AVX2+FMA, NEON).
//!
//! Tensor layouts:
//! - Activations: channel-major `[C, T]` (`x[c * t_len + t]`, time contiguous).
//! - `conv1d` weights: `[C_out, C_in / groups, K]`.
//! - `conv_transpose1d` weights: `[C_in, C_out / groups, K]`.

#[derive(Clone, Copy)]
pub(super) struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    pub(super) fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    pub(super) fn as_ptr(&self) -> *const T {
        self.0
    }
}

/// Parameters for 1D convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Conv1dParams {
    pub stride: usize,
    pub padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

/// Parameters for 1D transposed convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConvTranspose1dParams {
    pub stride: usize,
    pub padding: usize,
    pub output_padding: usize,
    pub dilation: usize,
    pub groups: usize,
}

/// Computes the output time length of a 1D convolution using checked arithmetic.
#[inline]
pub fn conv1d_out_len(
    t_in: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
) -> Option<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return None;
    }
    let eff_k = kernel
        .checked_sub(1)?
        .checked_mul(dilation)?
        .checked_add(1)?;
    let num = t_in.checked_add(padding.checked_mul(2)?)?;
    if num < eff_k {
        return None;
    }
    Some((num - eff_k) / stride + 1)
}

/// Computes the output time length of a 1D transposed convolution using checked arithmetic.
#[inline]
pub fn conv_transpose1d_out_len(
    t_in: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
) -> Option<usize> {
    if t_in == 0 || kernel == 0 || stride == 0 || dilation == 0 {
        return None;
    }
    let term1 = t_in.checked_sub(1)?.checked_mul(stride)?;
    let term2 = dilation.checked_mul(kernel.checked_sub(1)?)?;
    let total = term1
        .checked_add(term2)?
        .checked_add(output_padding)?
        .checked_add(1)?;
    total.checked_sub(padding.checked_mul(2)?)
}

pub(super) fn validate_conv1d(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &[f32],
) -> (usize, usize, usize) {
    assert!(params.groups >= 1, "conv1d groups must be >= 1");
    assert_eq!(c_in % params.groups, 0, "c_in must be divisible by groups");
    assert_eq!(
        c_out % params.groups,
        0,
        "c_out must be divisible by groups"
    );
    let t_out = conv1d_out_len(t_in, kernel, params.stride, params.padding, params.dilation)
        .expect("invalid conv1d output length");
    let ic_per_g = c_in / params.groups;
    let oc_per_g = c_out / params.groups;
    let in_len = c_in.checked_mul(t_in).expect("conv1d input size overflow");
    let w_len = c_out
        .checked_mul(ic_per_g)
        .and_then(|v| v.checked_mul(kernel))
        .expect("conv1d weight size overflow");
    let out_len = c_out
        .checked_mul(t_out)
        .expect("conv1d output size overflow");
    assert!(x.len() >= in_len, "conv1d input buffer too short");
    assert!(weight.len() >= w_len, "conv1d weight buffer too short");
    assert!(out.len() >= out_len, "conv1d output buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= c_out, "conv1d bias buffer too short");
    }
    (t_out, ic_per_g, oc_per_g)
}

pub(super) fn validate_conv_transpose1d(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &[f32],
) -> (usize, usize, usize) {
    assert!(params.groups >= 1, "conv_transpose1d groups must be >= 1");
    assert_eq!(
        c_in % params.groups,
        0,
        "conv_transpose1d c_in must be divisible by groups"
    );
    assert_eq!(
        c_out % params.groups,
        0,
        "conv_transpose1d c_out must be divisible by groups"
    );
    let t_out = conv_transpose1d_out_len(
        t_in,
        kernel,
        params.stride,
        params.padding,
        params.output_padding,
        params.dilation,
    )
    .expect("invalid conv_transpose1d output length");
    let ic_per_g = c_in / params.groups;
    let oc_per_g = c_out / params.groups;
    let in_len = c_in
        .checked_mul(t_in)
        .expect("conv_transpose1d input size overflow");
    let w_len = c_in
        .checked_mul(oc_per_g)
        .and_then(|v| v.checked_mul(kernel))
        .expect("conv_transpose1d weight size overflow");
    let out_len = c_out
        .checked_mul(t_out)
        .expect("conv_transpose1d output size overflow");
    assert!(x.len() >= in_len, "conv_transpose1d input buffer too short");
    assert!(
        weight.len() >= w_len,
        "conv_transpose1d weight buffer too short"
    );
    assert!(
        out.len() >= out_len,
        "conv_transpose1d output buffer too short"
    );
    if let Some(b) = bias {
        assert!(b.len() >= c_out, "conv_transpose1d bias buffer too short");
    }
    (t_out, ic_per_g, oc_per_g)
}

// ============================================================================
// Plain scalar reference implementations
// ============================================================================

/// Scalar reference implementation of 1D convolution.
pub fn conv1d_f32_plain(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &mut [f32],
) {
    let (t_out, ic_per_g, oc_per_g) =
        validate_conv1d(x, c_in, t_in, weight, bias, c_out, kernel, params, out);
    if c_out == 0 || t_out == 0 {
        return;
    }

    for oc in 0..c_out {
        let g = oc / oc_per_g;
        let ic_base = g * ic_per_g;
        let b = bias.map_or(0.0f32, |bs| bs[oc]);
        let w_oc = &weight[oc * ic_per_g * kernel..(oc + 1) * ic_per_g * kernel];
        let o_oc = &mut out[oc * t_out..(oc + 1) * t_out];

        for to in 0..t_out {
            let mut acc = b;
            let base_t = to * params.stride;
            for ic in 0..ic_per_g {
                let x_ic = &x[(ic_base + ic) * t_in..(ic_base + ic + 1) * t_in];
                let w_ic = &w_oc[ic * kernel..(ic + 1) * kernel];
                for ki in 0..kernel {
                    let pos = base_t + ki * params.dilation;
                    if pos >= params.padding {
                        let ti = pos - params.padding;
                        if ti < t_in {
                            acc += x_ic[ti] * w_ic[ki];
                        }
                    }
                }
            }
            o_oc[to] = acc;
        }
    }
}

/// Scalar reference implementation of 1D transposed convolution.
pub fn conv_transpose1d_f32_plain(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &mut [f32],
) {
    let (t_out, ic_per_g, oc_per_g) =
        validate_conv_transpose1d(x, c_in, t_in, weight, bias, c_out, kernel, params, out);
    if c_out == 0 || t_out == 0 {
        return;
    }

    for oc in 0..c_out {
        let b = bias.map_or(0.0f32, |bs| bs[oc]);
        out[oc * t_out..(oc + 1) * t_out].fill(b);
    }

    for ic in 0..c_in {
        let g = ic / ic_per_g;
        let oc_base = g * oc_per_g;
        let x_ic = &x[ic * t_in..(ic + 1) * t_in];
        let w_ic = &weight[ic * oc_per_g * kernel..(ic + 1) * oc_per_g * kernel];

        for oc_local in 0..oc_per_g {
            let oc = oc_base + oc_local;
            let o_oc = &mut out[oc * t_out..(oc + 1) * t_out];
            let w_oc = &w_ic[oc_local * kernel..(oc_local + 1) * kernel];

            for ti in 0..t_in {
                let xv = x_ic[ti];
                let base_pos = ti * params.stride;
                for ki in 0..kernel {
                    let pos = base_pos + ki * params.dilation;
                    if pos >= params.padding {
                        let to = pos - params.padding;
                        if to < t_out {
                            o_oc[to] += xv * w_oc[ki];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Interior range helpers
// ============================================================================

/// Returns `[int_lo, int_hi)` of output indices `to` in `0..t_out` for which
/// every `ki in 0..kernel` maps to an in-bounds input index `ti = to + ki * dilation - padding`.
#[inline]
pub(super) fn conv1d_s1_interior(
    t_in: usize,
    t_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
) -> (usize, usize) {
    let eff_k_m1 = (kernel - 1) * dilation;
    let lo = padding.min(t_out);
    let hi_bound = (t_in + padding).saturating_sub(eff_k_m1);
    let hi = t_out.min(hi_bound).max(lo);
    (lo, hi)
}

/// Computes a single output element `(oc, to)` for `conv1d` with bounds checking.
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller ensures `x_ptr` covers `[c_in, t_in]` and `w_ptr` covers `[c_out, ic_per_g, kernel]`.
pub(super) unsafe fn conv1d_elem_checked(
    x_ptr: *const f32,
    w_ptr: *const f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    oc: usize,
    kernel: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    b: f32,
    to: usize,
) -> f32 {
    let mut acc = b;
    let base_t = to * stride;
    let w_oc_base = oc * ic_per_g * kernel;
    for ic in 0..ic_per_g {
        let x_ic_base = (ic_base + ic) * t_in;
        let w_ic_base = w_oc_base + ic * kernel;
        for ki in 0..kernel {
            let pos = base_t + ki * dilation;
            if pos >= padding {
                let ti = pos - padding;
                if ti < t_in {
                    // SAFETY: `ti < t_in`, `ic_base + ic < c_in`, `oc < c_out`, and `ki < kernel`.
                    unsafe {
                        acc += *x_ptr.add(x_ic_base + ti) * *w_ptr.add(w_ic_base + ki);
                    }
                }
            }
        }
    }
    acc
}

// Scalar interior fallback for non-SIMD targets
// ============================================================================

#[allow(dead_code)]
// SAFETY: Caller guarantees valid pointers and `t_start..t_end` inside `conv1d_s1_interior`.
pub(super) unsafe fn conv1d_s1_scalar_block(
    x_ptr: *const f32,
    w_ptr: *const f32,
    bias_ptr: Option<*const f32>,
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
    oc_start: usize,
    oc_end: usize,
    t_start: usize,
    t_end: usize,
) {
    let w_oc_stride = ic_per_g * kernel;
    let x_base_g = ic_base * t_in;
    for oc in oc_start..oc_end {
        // SAFETY: `oc < oc_end <= c_out`.
        let b0 = bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        // SAFETY: `oc < oc_end <= c_out`.
        let w0_base = unsafe { w_ptr.add(oc * w_oc_stride) };
        for to in t_start..t_end {
            let ti0 = to - padding;
            let mut acc = b0;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee valid tap reads.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        acc += *x_row.add(ki * dilation) * *w0_base.add(w_off + ki);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                *out_ptr.add(oc * t_out + to) = acc;
            }
        }
    }
}

#[allow(dead_code)]
// SAFETY: Caller guarantees valid pointers and `m_start..m_end` in interior range.
pub(super) unsafe fn conv_t1d_phase_scalar_oc4(
    x_ptr: *const f32,
    w_packed: *const f32,
    bias: [f32; 4],
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    stride: usize,
    padding: usize,
    r: usize,
    n_taps: usize,
    oc_start: usize,
    m_start: usize,
    m_end: usize,
) {
    let x_base_g = ic_base * t_in;
    for m in m_start..m_end {
        let mut a0 = bias[0];
        let mut a1 = bias[1];
        let mut a2 = bias[2];
        let mut a3 = bias[3];
        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range and packed weight bounds.
                unsafe {
                    let xv = *x_row.sub(q);
                    a0 += *wp * xv;
                    a1 += *wp.add(1) * xv;
                    a2 += *wp.add(2) * xv;
                    a3 += *wp.add(3) * xv;
                    wp = wp.add(4);
                }
            }
        }
        let to = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and `to < t_out`.
        unsafe {
            *out_ptr.add(oc_start * t_out + to) = a0;
            *out_ptr.add((oc_start + 1) * t_out + to) = a1;
            *out_ptr.add((oc_start + 2) * t_out + to) = a2;
            *out_ptr.add((oc_start + 3) * t_out + to) = a3;
        }
    }
}

/// Scalar fallback dot product helper for `conv1d` stride > 1.
#[allow(dead_code)]
// SAFETY: Caller validates `x_patch` has `k_len` elements and `w_ptr` covers `c_out * k_len`.
pub(super) unsafe fn conv1d_stride_dot_oc4_scalar(
    x_patch: *const f32,
    w_ptr: *const f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    oc: usize,
    k_len: usize,
) -> [f32; 4] {
    // SAFETY: Caller ensures `oc + 3 < c_out` and `w_ptr` covers `c_out * k_len`.
    let (w0, w1, w2, w3) = unsafe {
        let p = w_ptr.add(oc * k_len);
        (p, p.add(k_len), p.add(2 * k_len), p.add(3 * k_len))
    };
    let mut r0 = b0;
    let mut r1 = b1;
    let mut r2 = b2;
    let mut r3 = b3;
    for k in 0..k_len {
        // SAFETY: `k < k_len`.
        unsafe {
            let xv = *x_patch.add(k);
            r0 += xv * *w0.add(k);
            r1 += xv * *w1.add(k);
            r2 += xv * *w2.add(k);
            r3 += xv * *w3.add(k);
        }
    }
    [r0, r1, r2, r3]
}

#[cfg(target_arch = "x86_64")]
mod avx2;
mod conv1d;
mod conv_transpose1d;
pub mod fast_1d;
#[cfg(target_arch = "aarch64")]
mod neon;

pub use conv_transpose1d::{conv_transpose1d_f32, conv_transpose1d_f32_opt_fp16};
#[cfg(target_arch = "aarch64")]
pub use conv1d::self_check_conv_arm;
pub use conv1d::{conv1d_f32, conv1d_f32_opt_fp16};
pub use fast_1d::{
    FastConvAutoConfig, FastConvMode, FastConvScratch, FastConvTimings, conv1d_fast_1d_streaming,
    conv1d_fast_1d_streaming_with_scratch, fast_conv1d_gemm_macs, select_fast_conv1d_mode,
};

#[cfg(test)]
mod tests;
