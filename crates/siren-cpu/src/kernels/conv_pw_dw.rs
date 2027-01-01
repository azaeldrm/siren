use crate::pool::CpuPool;

use super::{SendConstPtr, SendMutPtr, silu};
#[cfg(target_arch = "x86_64")]
use super::{axpy_f32_avx2, silu_ps_avx2};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and bounds-checks input, weight, bias, and disjoint output channel buffers.
unsafe fn conv2d_pw1x1_avx2_tile(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c_in: usize,
    hw: usize,
    oc0: usize,
    oc1: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    const HW_TILE: usize = 256;

    let mut oc = oc0;
    while oc + 4 <= oc1 {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let bv0 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let bv1 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) });
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let bv2 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) });
        let bv3 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) });
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let w0 = unsafe { w_ptr.add(oc * c_in) };
        let w1 = unsafe { w0.add(c_in) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let w2 = unsafe { w1.add(c_in) };
        let w3 = unsafe { w2.add(c_in) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let o0 = unsafe { out_ptr.add(oc * hw) };
        let o1 = unsafe { o0.add(hw) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let o2 = unsafe { o1.add(hw) };
        let o3 = unsafe { o2.add(hw) };

        let mut p0 = 0usize;
        while p0 < hw {
            let p1 = (p0 + HW_TILE).min(hw);
            let mut p = p0;
            while p + 16 <= p1 {
                let mut a00 = _mm256_set1_ps(bv0);
                let mut a01 = _mm256_set1_ps(bv0);
                let mut a10 = _mm256_set1_ps(bv1);
                let mut a11 = _mm256_set1_ps(bv1);
                let mut a20 = _mm256_set1_ps(bv2);
                let mut a21 = _mm256_set1_ps(bv2);
                let mut a30 = _mm256_set1_ps(bv3);
                let mut a31 = _mm256_set1_ps(bv3);
                for ic in 0..c_in {
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                    let ip = unsafe { in_ptr.add(ic * hw + p) };
                    let x0 = unsafe { _mm256_loadu_ps(ip) };
                    // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_pw1x1_avx2_tile` preconditions.
                    let x1 = unsafe { _mm256_loadu_ps(ip.add(8)) };
                    let v0 = _mm256_set1_ps(unsafe { *w0.add(ic) });
                    // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_pw1x1_avx2_tile` preconditions.
                    let v1 = _mm256_set1_ps(unsafe { *w1.add(ic) });
                    let v2 = _mm256_set1_ps(unsafe { *w2.add(ic) });
                    // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_pw1x1_avx2_tile` preconditions.
                    let v3 = _mm256_set1_ps(unsafe { *w3.add(ic) });
                    a00 = _mm256_fmadd_ps(x0, v0, a00);
                    a01 = _mm256_fmadd_ps(x1, v0, a01);
                    a10 = _mm256_fmadd_ps(x0, v1, a10);
                    a11 = _mm256_fmadd_ps(x1, v1, a11);
                    a20 = _mm256_fmadd_ps(x0, v2, a20);
                    a21 = _mm256_fmadd_ps(x1, v2, a21);
                    a30 = _mm256_fmadd_ps(x0, v3, a30);
                    a31 = _mm256_fmadd_ps(x1, v3, a31);
                }
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                unsafe {
                    _mm256_storeu_ps(o0.add(p), a00);
                    _mm256_storeu_ps(o0.add(p + 8), a01);
                    _mm256_storeu_ps(o1.add(p), a10);
                    _mm256_storeu_ps(o1.add(p + 8), a11);
                    _mm256_storeu_ps(o2.add(p), a20);
                    _mm256_storeu_ps(o2.add(p + 8), a21);
                    _mm256_storeu_ps(o3.add(p), a30);
                    _mm256_storeu_ps(o3.add(p + 8), a31);
                }
                p += 16;
            }
            while p < p1 {
                let mut a0 = bv0;
                let mut a1 = bv1;
                let mut a2 = bv2;
                let mut a3 = bv3;
                for ic in 0..c_in {
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                    let x = unsafe { *in_ptr.add(ic * hw + p) };
                    a0 += x * unsafe { *w0.add(ic) };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                    a1 += x * unsafe { *w1.add(ic) };
                    a2 += x * unsafe { *w2.add(ic) };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                    a3 += x * unsafe { *w3.add(ic) };
                }
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
                unsafe {
                    *o0.add(p) = a0;
                    *o1.add(p) = a1;
                    *o2.add(p) = a2;
                    *o3.add(p) = a3;
                }
                p += 1;
            }
            p0 = p1;
        }
        oc += 4;
    }

    while oc < oc1 {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let o_row = unsafe { std::slice::from_raw_parts_mut(out_ptr.add(oc * hw), hw) };
        o_row.fill(bv);
        let w_oc = oc * c_in;
        for ic in 0..c_in {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
            let wt = unsafe { *w_ptr.add(w_oc + ic) };
            if wt == 0.0 {
                continue;
            }
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_pw1x1_avx2_tile`.
            let src = unsafe { in_ptr.add(ic * hw) };
            unsafe { axpy_f32_avx2(o_row.as_mut_ptr(), src, wt, hw) };
        }
        oc += 1;
    }
}

/// Pointwise 1x1 NCHW 2D convolution.
/// `input`: `[c_in, h, w]`, `weight`: `[c_out, c_in]`, `out`: `[c_out, h, w]`.
pub fn conv2d_pw1x1_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    out: &mut [f32],
) {
    let hw = h.checked_mul(w).expect("conv2d_pw1x1 hw overflow");
    let in_len = c_in
        .checked_mul(hw)
        .expect("conv2d_pw1x1 input size overflow");
    let w_len = c_out
        .checked_mul(c_in)
        .expect("conv2d_pw1x1 weight size overflow");
    let out_len = c_out
        .checked_mul(hw)
        .expect("conv2d_pw1x1 output size overflow");
    assert!(input.len() >= in_len, "conv2d_pw1x1 input buffer too short");
    assert!(
        weight.len() >= w_len,
        "conv2d_pw1x1 weight buffer too short"
    );
    assert!(out.len() >= out_len, "conv2d_pw1x1 output buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= c_out);
    }
    if c_out == 0 || hw == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let oc_groups = c_out.div_ceil(4);
    let min_groups = if c_out.saturating_mul(c_in).saturating_mul(hw) < 64 * 1024 {
        oc_groups
    } else {
        2
    };

    pool.parallel_for(oc_groups, min_groups, |g0, g1| {
        let oc0 = g0 * 4;
        let oc1 = (g1 * 4).min(c_out);
        if oc0 >= oc1 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            unsafe {
                conv2d_pw1x1_avx2_tile(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    hw,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for oc in oc0..oc1 {
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(oc) });
            // SAFETY: `oc * hw .. (oc + 1) * hw` is within `out` and disjoint across workers.
            let o_row =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * hw), hw) };
            o_row.fill(bv);
            let w_oc = oc * c_in;
            for ic in 0..c_in {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let wt = unsafe { *w_ptr.as_ptr().add(w_oc + ic) };
                if wt == 0.0 {
                    continue;
                }
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let src = unsafe { in_ptr.as_ptr().add(ic * hw) };
                for p in 0..hw {
                    // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                    o_row[p] += unsafe { *src.add(p) } * wt;
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and bounds-checks input, weight, bias, scale, shift, and disjoint output channel buffers.
unsafe fn dw_conv1d_bn_silu_avx2_channels(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: *const f32,
    a_ptr: *const f32,
    beta_ptr: *const f32,
    tv: usize,
    channels: usize,
    kernel_size: usize,
    pad: usize,
    c0: usize,
    c1: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut c = c0;
    while c + 8 <= c1 {
        // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
        let vb = unsafe { _mm256_loadu_ps(b_ptr.add(c)) };
        let va = unsafe { _mm256_loadu_ps(a_ptr.add(c)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
        let vbeta = unsafe { _mm256_loadu_ps(beta_ptr.add(c)) };

        // Fast path for kernel_size <= 16 (e.g. kernel_size = 9).
        if kernel_size <= 16 {
            let mut w_regs = [_mm256_setzero_ps(); 16];
            for kk in 0..kernel_size {
                let mut tmp = [0.0f32; 8];
                for lane in 0..8 {
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
                    tmp[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                }
                // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                w_regs[kk] = unsafe { _mm256_loadu_ps(tmp.as_ptr()) };
            }

            for t in 0..tv {
                let mut acc = vb;
                if t >= pad && t + (kernel_size - pad) <= tv {
                    let base_t = t - pad;
                    for kk in 0..kernel_size {
                        // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                        let iv =
                            unsafe { _mm256_loadu_ps(in_ptr.add((base_t + kk) * channels + c)) };
                        acc = _mm256_fmadd_ps(w_regs[kk], iv, acc);
                    }
                } else {
                    let k_start = pad.saturating_sub(t);
                    let k_end = kernel_size.min(tv + pad - t);
                    for kk in k_start..k_end {
                        let ti = t + kk - pad;
                        // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                        let iv = unsafe { _mm256_loadu_ps(in_ptr.add(ti * channels + c)) };
                        acc = _mm256_fmadd_ps(w_regs[kk], iv, acc);
                    }
                }
                let y = _mm256_fmadd_ps(acc, va, vbeta);
                // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                let out_v = unsafe { silu_ps_avx2(y) };
                unsafe { _mm256_storeu_ps(out_ptr.add(t * channels + c), out_v) };
            }
        } else {
            for t in 0..tv {
                let k_start = pad.saturating_sub(t);
                let k_end = kernel_size.min(tv + pad - t);
                let mut acc = vb;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    let mut tmp = [0.0f32; 8];
                    for lane in 0..8 {
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
                        tmp[lane] = unsafe { *w_ptr.add((c + lane) * kernel_size + kk) };
                    }
                    // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                    let wv = unsafe { _mm256_loadu_ps(tmp.as_ptr()) };
                    let iv = unsafe { _mm256_loadu_ps(in_ptr.add(ti * channels + c)) };
                    acc = _mm256_fmadd_ps(wv, iv, acc);
                }
                let y = _mm256_fmadd_ps(acc, va, vbeta);
                // SAFETY: Target feature and buffer bounds are guaranteed by `dw_conv1d_bn_silu_avx2_channels` preconditions.
                let out_v = unsafe { silu_ps_avx2(y) };
                unsafe { _mm256_storeu_ps(out_ptr.add(t * channels + c), out_v) };
            }
        }
        c += 8;
    }

    while c < c1 {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
        let bv = unsafe { *b_ptr.add(c) };
        let av = unsafe { *a_ptr.add(c) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
        let betav = unsafe { *beta_ptr.add(c) };
        let w_base = c * kernel_size;
        for t in 0..tv {
            let k_start = pad.saturating_sub(t);
            let k_end = kernel_size.min(tv + pad - t);
            let mut acc = bv;
            for kk in k_start..k_end {
                let ti = t + kk - pad;
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
                unsafe {
                    acc += *w_ptr.add(w_base + kk) * *in_ptr.add(ti * channels + c);
                }
            }
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dw_conv1d_bn_silu_avx2_channels`.
            unsafe { *out_ptr.add(t * channels + c) = silu(acc * av + betav) };
        }
        c += 1;
    }
}

/// Time-major Conformer depthwise 1D convolution with folded BatchNorm and SiLU.
/// `input`, `out`: `[t_len, channels]`, `weight`: `[channels, kernel_size]`.
/// Padding outside `0..t_valid` is zero; output rows `t >= t_valid` are zeroed.
pub fn depthwise_conv1d_bn_silu(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    bn_alpha: &[f32],
    bn_beta: &[f32],
    t_len: usize,
    t_valid: usize,
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    assert!(kernel_size >= 1, "kernel_size must be >= 1");
    let io_len = t_len
        .checked_mul(channels)
        .expect("depthwise_conv1d_bn_silu io size overflow");
    let w_len = channels
        .checked_mul(kernel_size)
        .expect("depthwise_conv1d_bn_silu weight size overflow");
    assert!(input.len() >= io_len);
    assert!(weight.len() >= w_len);
    assert!(bias.len() >= channels);
    assert!(bn_alpha.len() >= channels);
    assert!(bn_beta.len() >= channels);
    assert!(out.len() >= io_len);

    let tv = t_valid.min(t_len);
    if tv < t_len {
        out[tv * channels..io_len].fill(0.0);
    }
    if tv == 0 || channels == 0 {
        return;
    }

    let pad = (kernel_size - 1) / 2;
    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = SendConstPtr(bias.as_ptr());
    let a_ptr = SendConstPtr(bn_alpha.as_ptr());
    let beta_ptr = SendConstPtr(bn_beta.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let c_groups = channels.div_ceil(8);
        let min_groups = if tv.saturating_mul(channels).saturating_mul(kernel_size) < 64 * 1024 {
            c_groups
        } else {
            2
        };
        pool.parallel_for(c_groups, min_groups, |g0, g1| {
            let c0 = g0 * 8;
            let c1 = (g1 * 8).min(channels);
            if c0 >= c1 {
                return;
            }
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            unsafe {
                dw_conv1d_bn_silu_avx2_channels(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.as_ptr(),
                    a_ptr.as_ptr(),
                    beta_ptr.as_ptr(),
                    tv,
                    channels,
                    kernel_size,
                    pad,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
        });
        return;
    }

    let min_t = if tv.saturating_mul(channels).saturating_mul(kernel_size) < 64 * 1024 {
        tv
    } else {
        4
    };

    pool.parallel_for(tv, min_t, |t0, t1| {
        for t in t0..t1 {
            let k_start = pad.saturating_sub(t);
            let k_end = kernel_size.min(tv + pad - t);
            let o_base = t * channels;
            for c in 0..channels {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let mut acc = unsafe { *b_ptr.as_ptr().add(c) };
                let w_base = c * kernel_size;
                for kk in k_start..k_end {
                    let ti = t + kk - pad;
                    // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                    unsafe {
                        acc += *w_ptr.as_ptr().add(w_base + kk)
                            * *in_ptr.as_ptr().add(ti * channels + c);
                    }
                }
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let y = unsafe { acc * *a_ptr.as_ptr().add(c) + *beta_ptr.as_ptr().add(c) };
                unsafe { *out_ptr.as_ptr().add(o_base + c) = silu(y) };
            }
        }
    });
}
