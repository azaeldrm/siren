use crate::pool::CpuPool;

use super::{SendConstPtr, SendMutPtr};

#[inline]
fn mean_var_f64_plain(row: &[f32]) -> (f64, f64) {
    let n = row.len();
    let inv_n = 1.0 / n as f64;
    let mut sum = 0.0f64;
    for &v in row {
        sum += v as f64;
    }
    let mean = sum * inv_n;
    let mut var_sum = 0.0f64;
    for &v in row {
        let d = v as f64 - mean;
        var_sum += d * d;
    }
    (mean, var_sum * inv_n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees `ptr` is valid for reading `n` elements.
unsafe fn mean_var_f64_avx2(ptr: *const f32, n: usize) -> (f64, f64) {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_pd();
    let mut sum1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let lo = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(ptr.add(i)) });
        // SAFETY: `i + 8 <= n`.
        let hi = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(ptr.add(i + 4)) });
        sum0 = _mm256_add_pd(sum0, lo);
        sum1 = _mm256_add_pd(sum1, hi);
        i += 8;
    }
    let sum_v = _mm256_add_pd(sum0, sum1);
    let hi128 = _mm256_extractf128_pd(sum_v, 1);
    let lo128 = _mm256_castpd256_pd128(sum_v);
    let s2 = _mm_add_pd(lo128, hi128);
    let mut sum = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
    while i < n {
        // SAFETY: `i < n`.
        sum += unsafe { *ptr.add(i) } as f64;
        i += 1;
    }

    let inv_n = 1.0 / n as f64;
    let mean = sum * inv_n;
    let vmean = _mm256_set1_pd(mean);

    let mut v0 = _mm256_setzero_pd();
    let mut v1 = _mm256_setzero_pd();
    i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let d0 = _mm256_sub_pd(_mm256_cvtps_pd(unsafe { _mm_loadu_ps(ptr.add(i)) }), vmean);
        // SAFETY: `i + 8 <= n`.
        let d1 = _mm256_sub_pd(
            _mm256_cvtps_pd(unsafe { _mm_loadu_ps(ptr.add(i + 4)) }),
            vmean,
        );
        v0 = _mm256_fmadd_pd(d0, d0, v0);
        v1 = _mm256_fmadd_pd(d1, d1, v1);
        i += 8;
    }
    let vv = _mm256_add_pd(v0, v1);
    let vhi = _mm256_extractf128_pd(vv, 1);
    let vlo = _mm256_castpd256_pd128(vv);
    let vs2 = _mm_add_pd(vlo, vhi);
    let mut var_sum = _mm_cvtsd_f64(_mm_add_sd(vs2, _mm_unpackhi_pd(vs2, vs2)));
    while i < n {
        // SAFETY: `i < n`.
        let d = unsafe { *ptr.add(i) } as f64 - mean;
        var_sum += d * d;
        i += 1;
    }
    (mean, var_sum * inv_n)
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `ptr` is valid for reading `n` elements.
unsafe fn mean_var_f64_neon(ptr: *const f32, n: usize) -> (f64, f64) {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics operate on in-bounds pointers and baseline aarch64 NEON registers.
    unsafe {
        let mut sum0 = vdupq_n_f64(0.0);
        let mut sum1 = vdupq_n_f64(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let v = vld1q_f32(ptr.add(i));
            sum0 = vaddq_f64(sum0, vcvt_f64_f32(vget_low_f32(v)));
            sum1 = vaddq_f64(sum1, vcvt_f64_f32(vget_high_f32(v)));
            i += 4;
        }
        let mut sum = vaddvq_f64(vaddq_f64(sum0, sum1));
        while i < n {
            sum += *ptr.add(i) as f64;
            i += 1;
        }

        let inv_n = 1.0 / n as f64;
        let mean = sum * inv_n;
        let vmean = vdupq_n_f64(mean);

        let mut v0 = vdupq_n_f64(0.0);
        let mut v1 = vdupq_n_f64(0.0);
        i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(ptr.add(i));
            let d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(v)), vmean);
            let d1 = vsubq_f64(vcvt_f64_f32(vget_high_f32(v)), vmean);
            v0 = vfmaq_f64(v0, d0, d0);
            v1 = vfmaq_f64(v1, d1, d1);
            i += 4;
        }
        let mut var_sum = vaddvq_f64(vaddq_f64(v0, v1));
        while i < n {
            let d = *ptr.add(i) as f64 - mean;
            var_sum += d * d;
            i += 1;
        }
        (mean, var_sum * inv_n)
    }
}

#[inline]
fn inv_std_from_var(var: f64, eps: f32) -> f64 {
    let denom = (var + eps.max(0.0) as f64).sqrt();
    if denom > 0.0 { 1.0 / denom } else { 0.0 }
}

// ============================================================================
// LayerNorm / InstanceNorm1d / AdaIN1d / AdaLayerNorm
// ============================================================================

#[inline]
fn apply_norm_row_plain(
    src: &[f32],
    dst: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    ada_scale: f64,
    ada_bias: f64,
    add_one_to_gamma: bool,
    eps: f32,
) {
    let dim = src.len();
    let (mean, var) = mean_var_f64_plain(src);
    let inv_std = inv_std_from_var(var, eps) * ada_scale;
    for d in 0..dim {
        let mut val = (src[d] as f64 - mean) * inv_std;
        if let Some(g) = gamma {
            let gf = g[d] as f64;
            val *= if add_one_to_gamma { 1.0 + gf } else { gf };
        }
        if let Some(b) = beta {
            val += b[d] as f64;
        }
        dst[d] = (val + ada_bias) as f32;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA, guarantees `src` is valid for reading `dim` elements,
// `dst` is valid for writing `dim` elements, any `gamma`/`beta` has length >= `dim`, and
// either `src` and `dst` are non-overlapping or `src == dst` with mutable provenance.
unsafe fn apply_norm_row_avx2(
    src: *const f32,
    dst: *mut f32,
    dim: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    ada_scale: f64,
    ada_bias: f64,
    add_one_to_gamma: bool,
    eps: f32,
) {
    use std::arch::x86_64::*;
    // SAFETY: Caller enabled AVX2+FMA and guaranteed `src` is valid for `dim` elements.
    let (mean, var) = unsafe { mean_var_f64_avx2(src, dim) };
    let inv_std = inv_std_from_var(var, eps) * ada_scale;
    let vmean = _mm256_set1_pd(mean);
    let vinv = _mm256_set1_pd(inv_std);
    let vbias = _mm256_set1_pd(ada_bias);
    let vone = _mm256_set1_pd(1.0);

    let mut d = 0usize;
    while d + 4 <= dim {
        // SAFETY: `d + 4 <= dim` for `src` and `dst` (and optional `gamma`/`beta`).
        let x = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(src.add(d)) });
        let mut y = _mm256_mul_pd(_mm256_sub_pd(x, vmean), vinv);
        if let Some(g) = gamma {
            // SAFETY: `d + 4 <= dim`.
            let mut gv = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(g.as_ptr().add(d)) });
            if add_one_to_gamma {
                gv = _mm256_add_pd(vone, gv);
            }
            y = _mm256_mul_pd(y, gv);
        }
        if let Some(b) = beta {
            // SAFETY: `d + 4 <= dim`.
            let bv = _mm256_cvtps_pd(unsafe { _mm_loadu_ps(b.as_ptr().add(d)) });
            y = _mm256_add_pd(y, bv);
        }
        y = _mm256_add_pd(y, vbias);
        // SAFETY: `d + 4 <= dim`.
        unsafe { _mm_storeu_ps(dst.add(d), _mm256_cvtpd_ps(y)) };
        d += 4;
    }
    while d < dim {
        // SAFETY: `d < dim`.
        let mut val = (unsafe { *src.add(d) } as f64 - mean) * inv_std;
        if let Some(g) = gamma {
            let gf = g[d] as f64;
            val *= if add_one_to_gamma { 1.0 + gf } else { gf };
        }
        if let Some(b) = beta {
            val += b[d] as f64;
        }
        // SAFETY: `d < dim`.
        unsafe { *dst.add(d) = (val + ada_bias) as f32 };
        d += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64; caller guarantees `src` is valid for reading `dim`
// elements, `dst` is valid for writing `dim` elements, any `gamma`/`beta` has length >= `dim`,
// and either `src` and `dst` are non-overlapping or `src == dst` with mutable provenance.
unsafe fn apply_norm_row_neon(
    src: *const f32,
    dst: *mut f32,
    dim: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    ada_scale: f64,
    ada_bias: f64,
    add_one_to_gamma: bool,
    eps: f32,
) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with verified pointer bounds.
    unsafe {
        let (mean, var) = mean_var_f64_neon(src, dim);
        let inv_std = inv_std_from_var(var, eps) * ada_scale;
        let vmean = vdupq_n_f64(mean);
        let vinv = vdupq_n_f64(inv_std);
        let vbias = vdupq_n_f64(ada_bias);
        let vone = vdupq_n_f64(1.0);

        let mut d = 0usize;
        while d + 4 <= dim {
            let xv = vld1q_f32(src.add(d));
            let mut y0 = vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_low_f32(xv)), vmean), vinv);
            let mut y1 = vmulq_f64(vsubq_f64(vcvt_f64_f32(vget_high_f32(xv)), vmean), vinv);
            if let Some(g) = gamma {
                let gv = vld1q_f32(g.as_ptr().add(d));
                let mut g0 = vcvt_f64_f32(vget_low_f32(gv));
                let mut g1 = vcvt_f64_f32(vget_high_f32(gv));
                if add_one_to_gamma {
                    g0 = vaddq_f64(vone, g0);
                    g1 = vaddq_f64(vone, g1);
                }
                y0 = vmulq_f64(y0, g0);
                y1 = vmulq_f64(y1, g1);
            }
            if let Some(b) = beta {
                let bv = vld1q_f32(b.as_ptr().add(d));
                y0 = vaddq_f64(y0, vcvt_f64_f32(vget_low_f32(bv)));
                y1 = vaddq_f64(y1, vcvt_f64_f32(vget_high_f32(bv)));
            }
            y0 = vaddq_f64(y0, vbias);
            y1 = vaddq_f64(y1, vbias);
            let packed = vcombine_f32(vcvt_f32_f64(y0), vcvt_f32_f64(y1));
            vst1q_f32(dst.add(d), packed);
            d += 4;
        }
        while d < dim {
            let mut val = (*src.add(d) as f64 - mean) * inv_std;
            if let Some(g) = gamma {
                let gf = g[d] as f64;
                val *= if add_one_to_gamma { 1.0 + gf } else { gf };
            }
            if let Some(b) = beta {
                val += b[d] as f64;
            }
            *dst.add(d) = (val + ada_bias) as f32;
            d += 1;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees `src` is valid for reading `dim` elements, `dst` is valid for
// writing `dim` elements, any `gamma`/`beta` has length >= `dim`, and either `src` and `dst`
// are non-overlapping or `src == dst` with mutable provenance.
unsafe fn apply_norm_row_fast_ptrs(
    src: *const f32,
    dst: *mut f32,
    dim: usize,
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    ada_scale: f64,
    ada_bias: f64,
    add_one_to_gamma: bool,
    eps: f32,
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Feature check passed and caller upheld pointer preconditions.
        unsafe {
            apply_norm_row_avx2(
                src,
                dst,
                dim,
                gamma,
                beta,
                ada_scale,
                ada_bias,
                add_one_to_gamma,
                eps,
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and caller upheld pointer preconditions.
        unsafe {
            apply_norm_row_neon(
                src,
                dst,
                dim,
                gamma,
                beta,
                ada_scale,
                ada_bias,
                add_one_to_gamma,
                eps,
            );
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        let inv_n = 1.0 / dim as f64;
        let mut sum = 0.0f64;
        for d in 0..dim {
            // SAFETY: `d < dim`.
            sum += unsafe { *src.add(d) } as f64;
        }
        let mean = sum * inv_n;
        let mut var_sum = 0.0f64;
        for d in 0..dim {
            // SAFETY: `d < dim`.
            let diff = unsafe { *src.add(d) } as f64 - mean;
            var_sum += diff * diff;
        }
        let inv_std = inv_std_from_var(var_sum * inv_n, eps) * ada_scale;
        for d in 0..dim {
            // SAFETY: `d < dim`.
            let mut val = (unsafe { *src.add(d) } as f64 - mean) * inv_std;
            if let Some(g) = gamma {
                let gf = g[d] as f64;
                val *= if add_one_to_gamma { 1.0 + gf } else { gf };
            }
            if let Some(b) = beta {
                val += b[d] as f64;
            }
            // SAFETY: `d < dim`.
            unsafe { *dst.add(d) = (val + ada_bias) as f32 };
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn apply_norm_row_fast(
    src: &[f32],
    dst: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    ada_scale: f64,
    ada_bias: f64,
    add_one_to_gamma: bool,
    eps: f32,
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
) {
    assert_eq!(src.len(), dst.len(), "src/dst length mismatch");
    let dim = src.len();
    // SAFETY: `src` and `dst` are non-overlapping slices of length `dim`.
    unsafe {
        apply_norm_row_fast_ptrs(
            src.as_ptr(),
            dst.as_mut_ptr(),
            dim,
            gamma,
            beta,
            ada_scale,
            ada_bias,
            add_one_to_gamma,
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

/// Plain scalar LayerNorm over `[rows, dim]` with `f64` mean/variance accumulation.
pub fn layer_norm_f32_plain(
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    if rows == 0 || dim == 0 {
        return;
    }
    let total = rows.checked_mul(dim).expect("rows * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    if let Some(g) = gamma {
        assert!(g.len() >= dim, "gamma buffer too short");
    }
    if let Some(b) = beta {
        assert!(b.len() >= dim, "beta buffer too short");
    }
    let g_slice = gamma.map(|g| &g[..dim]);
    let b_slice = beta.map(|b| &b[..dim]);
    for r in 0..rows {
        let off = r * dim;
        apply_norm_row_plain(
            &x[off..off + dim],
            &mut out[off..off + dim],
            g_slice,
            b_slice,
            1.0,
            0.0,
            false,
            eps,
        );
    }
}

/// Fast SIMD LayerNorm over `[rows, dim]` with `f64` mean/variance accumulation.
pub fn layer_norm_f32(
    x: &[f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    if rows == 0 || dim == 0 {
        return;
    }
    let total = rows.checked_mul(dim).expect("rows * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    if let Some(g) = gamma {
        assert!(g.len() >= dim, "gamma buffer too short");
    }
    if let Some(b) = beta {
        assert!(b.len() >= dim, "beta buffer too short");
    }
    let g_slice = gamma.map(|g| &g[..dim]);
    let b_slice = beta.map(|b| &b[..dim]);
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for r in 0..rows {
        let off = r * dim;
        apply_norm_row_fast(
            &x[off..off + dim],
            &mut out[off..off + dim],
            g_slice,
            b_slice,
            1.0,
            0.0,
            false,
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

/// Plain scalar in-place LayerNorm over `[rows, dim]`.
pub fn layer_norm_inplace_plain(
    x: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    if rows == 0 || dim == 0 {
        return;
    }
    let total = rows.checked_mul(dim).expect("rows * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    if let Some(g) = gamma {
        assert!(g.len() >= dim, "gamma buffer too short");
    }
    if let Some(b) = beta {
        assert!(b.len() >= dim, "beta buffer too short");
    }
    let g_slice = gamma.map(|g| &g[..dim]);
    let b_slice = beta.map(|b| &b[..dim]);
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let (mean, var) = mean_var_f64_plain(row);
        let inv_std = inv_std_from_var(var, eps);
        for d in 0..dim {
            let mut val = (row[d] as f64 - mean) * inv_std;
            if let Some(g) = g_slice {
                val *= g[d] as f64;
            }
            if let Some(b) = b_slice {
                val += b[d] as f64;
            }
            row[d] = val as f32;
        }
    }
}

/// Fast SIMD in-place LayerNorm over `[rows, dim]`.
pub fn layer_norm_inplace(
    x: &mut [f32],
    gamma: Option<&[f32]>,
    beta: Option<&[f32]>,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    if rows == 0 || dim == 0 {
        return;
    }
    let _op = crate::op_profile::scope("layer_norm", rows, dim, 0);
    let total = rows.checked_mul(dim).expect("rows * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    if let Some(g) = gamma {
        assert!(g.len() >= dim, "gamma buffer too short");
    }
    if let Some(b) = beta {
        assert!(b.len() >= dim, "beta buffer too short");
    }
    let g_slice = gamma.map(|g| &g[..dim]);
    let b_slice = beta.map(|b| &b[..dim]);
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for r in 0..rows {
        let ptr = x[r * dim..(r + 1) * dim].as_mut_ptr();
        // SAFETY: `src` and `dst` are the same raw pointer derived from `as_mut_ptr()`
        // (mutable provenance, no aliasing slice references), and `apply_norm_row_*`
        // finishes reducing before writing any element.
        unsafe {
            apply_norm_row_fast_ptrs(
                ptr as *const f32,
                ptr,
                dim,
                g_slice,
                b_slice,
                1.0,
                0.0,
                false,
                eps,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
        }
    }
}

/// Plain scalar InstanceNorm1d over channel-major `[channels, t_len]`.
pub fn instance_norm_1d_f32_plain(
    x: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    layer_norm_f32_plain(x, None, None, channels, t_len, eps, out);
}

/// Fast SIMD InstanceNorm1d over channel-major `[channels, t_len]`.
pub fn instance_norm_1d_f32(x: &[f32], channels: usize, t_len: usize, eps: f32, out: &mut [f32]) {
    layer_norm_f32(x, None, None, channels, t_len, eps, out);
}

/// Plain scalar Adaptive Instance Norm 1D over channel-major `[channels, t_len]`:
/// `out[c, t] = (1.0 + gamma[c]) * norm_t(x[c, t]) + beta[c]`.
pub fn adain_1d_f32_plain(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= channels, "gamma buffer too short");
    assert!(beta.len() >= channels, "beta buffer too short");
    for c in 0..channels {
        let off = c * t_len;
        apply_norm_row_plain(
            &x[off..off + t_len],
            &mut out[off..off + t_len],
            None,
            None,
            1.0 + gamma[c] as f64,
            beta[c] as f64,
            false,
            eps,
        );
    }
}

/// Fast SIMD Adaptive Instance Norm 1D over channel-major `[channels, t_len]`:
/// `out[c, t] = (1.0 + gamma[c]) * norm_t(x[c, t]) + beta[c]`.
pub fn adain_1d_f32(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= channels, "gamma buffer too short");
    assert!(beta.len() >= channels, "beta buffer too short");
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for c in 0..channels {
        let off = c * t_len;
        apply_norm_row_fast(
            &x[off..off + t_len],
            &mut out[off..off + t_len],
            None,
            None,
            1.0 + gamma[c] as f64,
            beta[c] as f64,
            false,
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

/// Multi-threaded fast SIMD Adaptive Instance Norm 1D over channel-major `[channels, t_len]`.
pub fn adain_1d_f32_par(
    pool: &CpuPool,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let _op = crate::op_profile::scope("adain_1d_par", channels, t_len, 0);
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= channels, "gamma buffer too short");
    assert!(beta.len() >= channels, "beta buffer too short");
    #[cfg(target_arch = "aarch64")]
    let par_min_total = 16 * 1024;
    #[cfg(not(target_arch = "aarch64"))]
    let par_min_total = 64 * 1024;
    if pool.num_threads() <= 1 || total < par_min_total || channels < 2 {
        adain_1d_f32(x, gamma, beta, channels, t_len, eps, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let x_ptr = SendConstPtr(x.as_ptr());
    let g_ptr = SendConstPtr(gamma.as_ptr());
    let b_ptr = SendConstPtr(beta.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    pool.parallel_for(channels, 1, |c0, c1| {
        for c in c0..c1 {
            let off = c * t_len;
            // SAFETY: Disjoint channel range `c0..c1` within validated `[channels, t_len]`.
            let (src, dst, gc, bc) = unsafe {
                (
                    std::slice::from_raw_parts(x_ptr.as_ptr().add(off), t_len),
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(off), t_len),
                    *g_ptr.as_ptr().add(c),
                    *b_ptr.as_ptr().add(c),
                )
            };
            apply_norm_row_fast(
                src,
                dst,
                None,
                None,
                1.0 + gc as f64,
                bc as f64,
                false,
                eps,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
        }
    });
}

#[inline]
// SAFETY: Caller guarantees `ptr` is valid for reading `n` elements.
unsafe fn mean_var_f64_fast_ptr(
    ptr: *const f32,
    n: usize,
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
) -> (f64, f64) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Feature check passed and caller upheld pointer preconditions.
        return unsafe { mean_var_f64_avx2(ptr, n) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and caller upheld pointer preconditions.
        return unsafe { mean_var_f64_neon(ptr, n) };
    }
    #[allow(unreachable_code)]
    // SAFETY: Caller guarantees `ptr` is valid for reading `n` elements.
    mean_var_f64_plain(unsafe { std::slice::from_raw_parts(ptr, n) })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn adain_snake_row_fast(
    src: &[f32],
    dst: &mut [f32],
    gamma_c: f32,
    beta_c: f32,
    alpha_c: f32,
    eps: f32,
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
) {
    let t_len = src.len();
    debug_assert_eq!(t_len, dst.len());
    // SAFETY: `src` is valid for reading `t_len` elements.
    let (mean, var) = unsafe {
        mean_var_f64_fast_ptr(
            src.as_ptr(),
            t_len,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        )
    };
    let scale_f64 = inv_std_from_var(var, eps) * (1.0 + f64::from(gamma_c));
    let shift_f64 = f64::from(beta_c) - mean * scale_f64;
    let scale = scale_f64 as f32;
    let shift = shift_f64 as f32;
    if !scale.is_finite()
        || !shift.is_finite()
        || (mean * scale_f64).abs() > 16.0 * (1.0 + f64::from(beta_c).abs())
    {
        apply_norm_row_fast(
            src,
            dst,
            None,
            None,
            1.0 + f64::from(gamma_c),
            f64::from(beta_c),
            false,
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
        super::activations::snake_row_fast(dst, alpha_c);
        return;
    }
    // SAFETY: `src` and `dst` are non-overlapping slices of length `t_len`.
    unsafe {
        super::activations::adain_snake_apply_row_fast(
            src.as_ptr(),
            dst.as_mut_ptr(),
            t_len,
            scale,
            shift,
            alpha_c,
        );
    }
}

/// Fast SIMD fused Adaptive Instance Norm 1D + Snake 1D over channel-major
/// `[channels, t_len]`. Pass 1 computes exact `f64` mean/variance; Pass 2 fuses
/// the affine normalization and Snake activation in a single `f32` read/write pass.
#[allow(clippy::too_many_arguments)]
pub fn adain_snake_1d_f32(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    alpha: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= channels, "gamma buffer too short");
    assert!(beta.len() >= channels, "beta buffer too short");
    assert!(alpha.len() >= channels, "alpha buffer too short");
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for c in 0..channels {
        let off = c * t_len;
        adain_snake_row_fast(
            &x[off..off + t_len],
            &mut out[off..off + t_len],
            gamma[c],
            beta[c],
            alpha[c],
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

/// Multi-threaded fast SIMD fused Adaptive Instance Norm 1D + Snake 1D over
/// channel-major `[channels, t_len]`.
#[allow(clippy::too_many_arguments)]
pub fn adain_snake_1d_f32_par(
    pool: &CpuPool,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    alpha: &[f32],
    channels: usize,
    t_len: usize,
    eps: f32,
    out: &mut [f32],
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let _op = crate::op_profile::scope("adain_snake_1d_par", channels, t_len, 0);
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= channels, "gamma buffer too short");
    assert!(beta.len() >= channels, "beta buffer too short");
    assert!(alpha.len() >= channels, "alpha buffer too short");
    #[cfg(target_arch = "aarch64")]
    let par_min_total = 16 * 1024;
    #[cfg(not(target_arch = "aarch64"))]
    let par_min_total = 64 * 1024;
    if pool.num_threads() <= 1 || total < par_min_total || channels < 2 {
        adain_snake_1d_f32(x, gamma, beta, alpha, channels, t_len, eps, out);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let x_ptr = SendConstPtr(x.as_ptr());
    let g_ptr = SendConstPtr(gamma.as_ptr());
    let b_ptr = SendConstPtr(beta.as_ptr());
    let a_ptr = SendConstPtr(alpha.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    pool.parallel_for(channels, 1, |c0, c1| {
        for c in c0..c1 {
            let off = c * t_len;
            // SAFETY: Disjoint channel range `c0..c1` within validated `[channels, t_len]`.
            let (src, dst, gc, bc, ac) = unsafe {
                (
                    std::slice::from_raw_parts(x_ptr.as_ptr().add(off), t_len),
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(off), t_len),
                    *g_ptr.as_ptr().add(c),
                    *b_ptr.as_ptr().add(c),
                    *a_ptr.as_ptr().add(c),
                )
            };
            adain_snake_row_fast(
                src,
                dst,
                gc,
                bc,
                ac,
                eps,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
        }
    });
}

/// Plain scalar Adaptive Layer Norm over `[t_len, dim]`:
/// `out[t, d] = (1.0 + gamma[d]) * norm_d(x[t, d]) + beta[d]`.
pub fn ada_layer_norm_f32_plain(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    t_len: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    if t_len == 0 || dim == 0 {
        return;
    }
    let total = t_len.checked_mul(dim).expect("t_len * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= dim, "gamma buffer too short");
    assert!(beta.len() >= dim, "beta buffer too short");
    let g = &gamma[..dim];
    let b = &beta[..dim];
    for t in 0..t_len {
        let off = t * dim;
        apply_norm_row_plain(
            &x[off..off + dim],
            &mut out[off..off + dim],
            Some(g),
            Some(b),
            1.0,
            0.0,
            true,
            eps,
        );
    }
}

/// Fast SIMD Adaptive Layer Norm over `[t_len, dim]`:
/// `out[t, d] = (1.0 + gamma[d]) * norm_d(x[t, d]) + beta[d]`.
pub fn ada_layer_norm_f32(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    t_len: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    if t_len == 0 || dim == 0 {
        return;
    }
    let total = t_len.checked_mul(dim).expect("t_len * dim overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(out.len() >= total, "out buffer too short");
    assert!(gamma.len() >= dim, "gamma buffer too short");
    assert!(beta.len() >= dim, "beta buffer too short");
    let g = &gamma[..dim];
    let b = &beta[..dim];
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    for t in 0..t_len {
        let off = t * dim;
        apply_norm_row_fast(
            &x[off..off + dim],
            &mut out[off..off + dim],
            Some(g),
            Some(b),
            1.0,
            0.0,
            true,
            eps,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

#[cfg(test)]
mod norm_fused_tests {
    use super::*;

    fn make_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn adain_snake_1d_f32_par_matches_fp64_reference() {
        let eps = 1e-5f32;
        for &(c, t) in &[(1usize, 1usize), (4, 31), (16, 1025), (32, 4096)] {
            let x = make_vec(c * t, 0x101 + c as u64 + t as u64, 8.0);
            let gamma = make_vec(c, 0x202, 2.0);
            let beta = make_vec(c, 0x303, 1.0);
            let mut alpha = make_vec(c, 0x404, 3.0);
            alpha[0] = 0.0;
            if c > 5 {
                alpha[5] = 1e-13;
            }

            let mut ref_f64 = vec![0.0f64; c * t];
            for ch in 0..c {
                let row = &x[ch * t..(ch + 1) * t];
                let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (t as f64);
                let var = row
                    .iter()
                    .map(|&v| {
                        let d = f64::from(v) - mean;
                        d * d
                    })
                    .sum::<f64>()
                    / (t as f64);
                let inv = 1.0 / (var + f64::from(eps)).sqrt();
                let g = 1.0 + f64::from(gamma[ch]);
                let b = f64::from(beta[ch]);
                let a = f64::from(alpha[ch]);
                for ti in 0..t {
                    let v = g * ((f64::from(row[ti]) - mean) * inv) + b;
                    ref_f64[ch * t + ti] = if a.abs() < 1e-12 {
                        v
                    } else {
                        let s = (a * v).sin();
                        v + s * s / a
                    };
                }
            }

            for &threads in &[1usize, 2] {
                let pool = CpuPool::new(threads);
                let mut fused = vec![0.0f32; c * t];
                adain_snake_1d_f32_par(&pool, &x, &gamma, &beta, &alpha, c, t, eps, &mut fused);

                let mut max_abs = 0.0f64;
                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                for i in 0..c * t {
                    assert!(
                        fused[i].is_finite(),
                        "non-finite fused c={c} t={t} threads={threads} i={i}: {}",
                        fused[i]
                    );
                    let d = f64::from(fused[i]) - ref_f64[i];
                    if d.abs() > max_abs {
                        max_abs = d.abs();
                    }
                    err_sq += d * d;
                    ref_sq += ref_f64[i] * ref_f64[i];
                }
                let rel_l2 = if ref_sq > 0.0 {
                    (err_sq / ref_sq).sqrt()
                } else {
                    err_sq.sqrt()
                };
                assert!(
                    max_abs < 2e-5 && rel_l2 < 2e-6,
                    "fused mismatch c={c} t={t} threads={threads}: max_abs={max_abs:.3e} rel_l2={rel_l2:.3e}"
                );
            }
        }
    }
}
