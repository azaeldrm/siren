#[cfg(target_arch = "x86_64")]
use super::{axpy_f32_avx2, exp_ps_avx2, hsum256_ps, sigmoid_ps_avx2, silu_ps_avx2};
use super::{sigmoid, silu};

/// Fast degree-5 minimax approximation of `exp(x)` on `[-87.5, 88.0]` for NEON.
/// Returns `0.0` for inputs below `-87.5`.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64.
pub(super) unsafe fn exp_ps_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics below are baseline aarch64 NEON register operations.
    unsafe {
        let lo = vdupq_n_f32(-87.5);
        let hi = vdupq_n_f32(88.0);
        let xc = vminq_f32(vmaxq_f32(x, lo), hi);
        let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
        let ln2_hi = vdupq_n_f32(0.693_145_75);
        let ln2_lo = vdupq_n_f32(1.428_606_8e-6);

        let n = vrndnq_f32(vmulq_f32(xc, log2e));
        let r = vfmsq_f32(vfmsq_f32(xc, n, ln2_hi), n, ln2_lo);

        let mut p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), r, vdupq_n_f32(1.0 / 120.0));
        p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0), p, r);

        let ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ni));
        let res = vmulq_f32(p, pow2n);
        vbslq_f32(vcltq_f32(x, lo), vdupq_n_f32(0.0), res)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64.
unsafe fn silu_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics below are baseline aarch64 NEON register operations.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let e = exp_ps_neon(vnegq_f32(x));
        vdivq_f32(x, vaddq_f32(one, e))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `dst` is writable and `src` is readable for `len` f32 elements without aliasing.
pub(super) unsafe fn axpy_f32_neon(dst: *mut f32, src: *const f32, scale: f32, len: usize) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed disjoint bounds of `len` elements.
    unsafe {
        let vs = vdupq_n_f32(scale);
        let mut i = 0usize;
        while i + 8 <= len {
            let d0 = vld1q_f32(dst.add(i));
            let s0 = vld1q_f32(src.add(i));
            let d1 = vld1q_f32(dst.add(i + 4));
            let s1 = vld1q_f32(src.add(i + 4));
            vst1q_f32(dst.add(i), vfmaq_f32(d0, s0, vs));
            vst1q_f32(dst.add(i + 4), vfmaq_f32(d1, s1, vs));
            i += 8;
        }
        if i + 4 <= len {
            let d0 = vld1q_f32(dst.add(i));
            let s0 = vld1q_f32(src.add(i));
            vst1q_f32(dst.add(i), vfmaq_f32(d0, s0, vs));
            i += 4;
        }
        while i < len {
            *dst.add(i) += *src.add(i) * scale;
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `src`, `weight`, and `dst` cover `dim` f32
// elements. `src == dst` is permitted when `src` carries mutable provenance, because the entire
// reduction loop completes before any element is written to `dst`.
unsafe fn rms_norm_row_neon(
    src: *const f32,
    weight: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-validated bounds of `dim` elements.
    unsafe {
        let mut sum0 = vdupq_n_f64(0.0);
        let mut sum1 = vdupq_n_f64(0.0);
        let mut i = 0usize;
        while i + 8 <= dim {
            let vx0 = vld1q_f32(src.add(i));
            let vx1 = vld1q_f32(src.add(i + 4));
            let d0 = vcvt_f64_f32(vget_low_f32(vx0));
            let d1 = vcvt_high_f64_f32(vx0);
            let d2 = vcvt_f64_f32(vget_low_f32(vx1));
            let d3 = vcvt_high_f64_f32(vx1);
            sum0 = vfmaq_f64(sum0, d0, d0);
            sum1 = vfmaq_f64(sum1, d1, d1);
            sum0 = vfmaq_f64(sum0, d2, d2);
            sum1 = vfmaq_f64(sum1, d3, d3);
            i += 8;
        }
        if i + 4 <= dim {
            let vx0 = vld1q_f32(src.add(i));
            let d0 = vcvt_f64_f32(vget_low_f32(vx0));
            let d1 = vcvt_high_f64_f32(vx0);
            sum0 = vfmaq_f64(sum0, d0, d0);
            sum1 = vfmaq_f64(sum1, d1, d1);
            i += 4;
        }
        let mut sum_sq = vaddvq_f64(vaddq_f64(sum0, sum1));
        while i < dim {
            let vf = f64::from(*src.add(i));
            sum_sq += vf * vf;
            i += 1;
        }
        let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
        let v_inv = vdupq_n_f32(inv_rms);
        let mut j = 0usize;
        while j + 4 <= dim {
            let vx = vld1q_f32(src.add(j));
            let vw = vld1q_f32(weight.add(j));
            let vo = vmulq_f32(vmulq_f32(vx, v_inv), vw);
            vst1q_f32(dst.add(j), vo);
            j += 4;
        }
        while j < dim {
            *dst.add(j) = *src.add(j) * inv_rms * *weight.add(j);
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `src`, `weight`, and `dst` cover `dim` f32
// elements. `src == dst` is permitted when `src` is derived from a mutable pointer with mutable
// provenance, because the entire reduction loop completes before any element is written to `dst`.
unsafe fn rms_norm_row_avx2(
    src: *const f32,
    weight: *const f32,
    dst: *mut f32,
    inv_dim: f64,
    eps64: f64,
    dim: usize,
) {
    use std::arch::x86_64::*;
    let mut sum0 = _mm256_setzero_pd();
    let mut sum1 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= dim {
        // SAFETY: Target feature and buffer bounds are guaranteed by `rms_norm_row_avx2` preconditions.
        let lo = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) };
        let hi = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i + 4))) };
        sum0 = _mm256_fmadd_pd(lo, lo, sum0);
        sum1 = _mm256_fmadd_pd(hi, hi, sum1);
        i += 8;
    }
    if i + 4 <= dim {
        // SAFETY: Target feature and buffer bounds are guaranteed by `rms_norm_row_avx2` preconditions.
        let lo = unsafe { _mm256_cvtps_pd(_mm_loadu_ps(src.add(i))) };
        sum0 = _mm256_fmadd_pd(lo, lo, sum0);
        i += 4;
    }
    let s = _mm256_add_pd(sum0, sum1);
    let hi128 = _mm256_extractf128_pd(s, 1);
    let lo128 = _mm256_castpd256_pd128(s);
    let s2 = _mm_add_pd(lo128, hi128);
    let s1 = _mm_add_sd(s2, _mm_unpackhi_pd(s2, s2));
    let mut sum_sq = _mm_cvtsd_f64(s1);
    while i < dim {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `rms_norm_row_avx2`.
        let vf = f64::from(unsafe { *src.add(i) });
        sum_sq += vf * vf;
        i += 1;
    }
    let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
    let v_inv = _mm256_set1_ps(inv_rms);
    let mut j = 0usize;
    while j + 8 <= dim {
        // SAFETY: Target feature and buffer bounds are guaranteed by `rms_norm_row_avx2` preconditions.
        let vx = unsafe { _mm256_loadu_ps(src.add(j)) };
        let vw = unsafe { _mm256_loadu_ps(weight.add(j)) };
        let vo = _mm256_mul_ps(_mm256_mul_ps(vx, v_inv), vw);
        // SAFETY: Target feature and buffer bounds are guaranteed by `rms_norm_row_avx2` preconditions.
        unsafe { _mm256_storeu_ps(dst.add(j), vo) };
        j += 8;
    }
    while j < dim {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `rms_norm_row_avx2`.
        unsafe { *dst.add(j) = *src.add(j) * inv_rms * *weight.add(j) };
        j += 1;
    }
}

/// RMSNorm over `rows` rows of length `dim`, using `f64` sum-of-squares for
/// precision with tiny `eps` values such as `2.44140625e-10`.
pub fn rms_norm_rows(
    x: &[f32],
    weight: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    let total = rows.checked_mul(dim).expect("rms_norm_rows size overflow");
    assert!(x.len() >= total);
    assert!(weight.len() >= dim);
    assert!(out.len() >= total);
    if rows == 0 || dim == 0 {
        return;
    }
    let _op = crate::op_profile::scope("rms_norm_rows", rows, dim, 0);
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..rows {
            // SAFETY: Single-threaded row pointers are in bounds and non-overlapping.
            unsafe {
                rms_norm_row_avx2(xp.add(r * dim), wp, op.add(r * dim), inv_dim, eps64, dim);
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..rows {
            // SAFETY: NEON is baseline on aarch64; row pointers are in bounds and non-overlapping.
            unsafe {
                rms_norm_row_neon(xp.add(r * dim), wp, op.add(r * dim), inv_dim, eps64, dim);
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for r in 0..rows {
        let xr = &x[r * dim..(r + 1) * dim];
        let or = &mut out[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in xr {
            let vf = f64::from(v);
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
        for i in 0..dim {
            or[i] = xr[i] * inv_rms * weight[i];
        }
    }
}

/// In-place RMSNorm over `rows` rows of length `dim`.
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32, rows: usize, dim: usize) {
    let total = rows
        .checked_mul(dim)
        .expect("rms_norm_inplace size overflow");
    assert!(x.len() >= total);
    assert!(weight.len() >= dim);
    if rows == 0 || dim == 0 {
        return;
    }
    let _op = crate::op_profile::scope("rms_norm_rows", rows, dim, 0);
    let inv_dim = 1.0f64 / (dim as f64);
    let eps64 = f64::from(eps);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        for r in 0..rows {
            // SAFETY: `rp` stays within validated `[rows, dim]` and carries mutable provenance
            // (no aliasing slice references); `rms_norm_row_avx2` permits `src == dst`.
            let rp = unsafe { xp.add(r * dim) };
            // SAFETY: Feature check passed and `rp`/`wp` cover `dim` elements with `src == dst` allowed.
            unsafe { rms_norm_row_avx2(rp, wp, rp, inv_dim, eps64, dim) };
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        for r in 0..rows {
            // SAFETY: `rp` stays within validated `[rows, dim]` with mutable provenance;
            // `rms_norm_row_neon` permits `src == dst`.
            let rp = unsafe { xp.add(r * dim) };
            // SAFETY: NEON is baseline on aarch64 and `rp`/`wp` cover `dim` elements.
            unsafe { rms_norm_row_neon(rp, wp, rp, inv_dim, eps64, dim) };
        }
        return;
    }
    #[allow(unreachable_code)]
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sum_sq = 0.0f64;
        for &v in row.iter() {
            let vf = f64::from(v);
            sum_sq += vf * vf;
        }
        let inv_rms = (1.0f64 / (sum_sq * inv_dim + eps64).sqrt()) as f32;
        for i in 0..dim {
            row[i] *= inv_rms * weight[i];
        }
    }
}

/// In-place RMSNorm across `[n_tokens, n_heads, head_dim]` with shared `weight[head_dim]`.
pub fn rms_norm_heads_inplace(
    x: &mut [f32],
    weight: &[f32],
    eps: f32,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let rows = n_tokens
        .checked_mul(n_heads)
        .expect("rms_norm_heads_inplace rows overflow");
    rms_norm_inplace(x, weight, eps, rows, head_dim);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `ptr` is uniquely writable for `n` f32 elements.
unsafe fn silu_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: Target feature and buffer bounds are guaranteed by `silu_inplace_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        let r = unsafe { silu_ps_avx2(v) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `silu_inplace_avx2` preconditions.
        unsafe { _mm256_storeu_ps(ptr.add(i), r) };
        i += 8;
    }
    while i < n {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `silu_inplace_avx2`.
        unsafe { *ptr.add(i) = silu(*ptr.add(i)) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `ptr` is uniquely writable for `n` f32 elements.
unsafe fn silu_inplace_neon(ptr: *mut f32, n: usize) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed bounds of `n` elements.
    unsafe {
        let mut i = 0usize;
        while i + 4 <= n {
            let v = vld1q_f32(ptr.add(i));
            vst1q_f32(ptr.add(i), silu_ps_neon(v));
            i += 4;
        }
        while i < n {
            *ptr.add(i) = silu(*ptr.add(i));
            i += 1;
        }
    }
}

pub fn silu_inplace(x: &mut [f32]) {
    let _op = crate::op_profile::scope("silu_inplace", x.len(), 0, 0);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: CPU feature was checked at runtime and all buffer lengths were validated above.
        unsafe { silu_inplace_avx2(x.as_mut_ptr(), x.len()) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and `x` is uniquely writable for `x.len()` elements.
        unsafe { silu_inplace_neon(x.as_mut_ptr(), x.len()) };
        return;
    }
    #[allow(unreachable_code)]
    for v in x.iter_mut() {
        *v = silu(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `gate`, `up` are readable and `out` is writable for `n` f32 elements.
unsafe fn swiglu_split_avx2(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: Target feature and buffer bounds are guaranteed by `swiglu_split_avx2` preconditions.
        let g = unsafe { _mm256_loadu_ps(gate.add(i)) };
        let u = unsafe { _mm256_loadu_ps(up.add(i)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `swiglu_split_avx2` preconditions.
        let r = _mm256_mul_ps(unsafe { silu_ps_avx2(g) }, u);
        unsafe { _mm256_storeu_ps(out.add(i), r) };
        i += 8;
    }
    while i < n {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `swiglu_split_avx2`.
        unsafe { *out.add(i) = silu(*gate.add(i)) * *up.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `gate`, `up` are readable and `out` is writable for `n` f32 elements.
unsafe fn swiglu_split_neon(gate: *const f32, up: *const f32, out: *mut f32, n: usize) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed bounds of `n` elements.
    unsafe {
        let mut i = 0usize;
        while i + 4 <= n {
            let g = vld1q_f32(gate.add(i));
            let u = vld1q_f32(up.add(i));
            vst1q_f32(out.add(i), vmulq_f32(silu_ps_neon(g), u));
            i += 4;
        }
        while i < n {
            *out.add(i) = silu(*gate.add(i)) * *up.add(i);
            i += 1;
        }
    }
}

pub fn swiglu_split_into(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert!(gate.len() >= n && up.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA; `gate`, `up`, and `out` all have length >= `n`.
        unsafe { swiglu_split_avx2(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; `gate`, `up`, and `out` all have length >= `n`.
        unsafe { swiglu_split_neon(gate.as_ptr(), up.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = silu(gate[i]) * up[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `x` covers `rows * 2 * dim` and `out` covers `rows * dim` f32 elements.
unsafe fn glu_rows_avx2(x: *const f32, out: *mut f32, rows: usize, dim: usize) {
    use std::arch::x86_64::*;
    for r in 0..rows {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `glu_rows_avx2`.
        let a = unsafe { x.add(r * 2 * dim) };
        let b = unsafe { a.add(dim) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `glu_rows_avx2`.
        let o = unsafe { out.add(r * dim) };
        let mut i = 0usize;
        while i + 8 <= dim {
            // SAFETY: Target feature and buffer bounds are guaranteed by `glu_rows_avx2` preconditions.
            let va = unsafe { _mm256_loadu_ps(a.add(i)) };
            let vb = unsafe { _mm256_loadu_ps(b.add(i)) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `glu_rows_avx2` preconditions.
            let vo = _mm256_mul_ps(va, unsafe { sigmoid_ps_avx2(vb) });
            unsafe { _mm256_storeu_ps(o.add(i), vo) };
            i += 8;
        }
        while i < dim {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `glu_rows_avx2`.
            unsafe { *o.add(i) = *a.add(i) * sigmoid(*b.add(i)) };
            i += 1;
        }
    }
}

/// GLU over `[rows, 2 * dim]`: `out[r, i] = x[r, i] * sigmoid(x[r, dim + i])`.
pub fn glu_rows(x: &[f32], rows: usize, dim: usize, out: &mut [f32]) {
    let out_len = rows.checked_mul(dim).expect("glu_rows out size overflow");
    let x_len = out_len.checked_mul(2).expect("glu_rows x size overflow");
    assert!(x.len() >= x_len);
    assert!(out.len() >= out_len);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA; `x` covers `rows * 2 * dim` and `out` covers `rows * dim`.
        unsafe { glu_rows_avx2(x.as_ptr(), out.as_mut_ptr(), rows, dim) };
        return;
    }
    for r in 0..rows {
        let row = &x[r * 2 * dim..(r + 1) * 2 * dim];
        let a = &row[..dim];
        let b = &row[dim..];
        let o = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            o[i] = a[i] * sigmoid(b[i]);
        }
    }
}

pub fn add_scaled_inplace(dst: &mut [f32], src: &[f32], scale: f32) {
    let n = dst.len();
    assert!(src.len() >= n);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA; `dst` and `src` both have length >= `n`.
        unsafe { axpy_f32_avx2(dst.as_mut_ptr(), src.as_ptr(), scale, n) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; `dst` and `src` are disjoint slices with length >= `n`.
        unsafe { axpy_f32_neon(dst.as_mut_ptr(), src.as_ptr(), scale, n) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += src[i] * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `ptr` is uniquely writable for `n` f32 elements.
unsafe fn softmax_inplace_avx2(ptr: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let mut vmax = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: Target feature and buffer bounds are guaranteed by `softmax_inplace_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(ptr.add(i)) };
        vmax = _mm256_max_ps(vmax, v);
        i += 8;
    }
    let hi128 = _mm256_extractf128_ps(vmax, 1);
    let mut m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi128);
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    let mut max_v = _mm_cvtss_f32(m128);
    while i < n {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `softmax_inplace_avx2`.
        let v = unsafe { *ptr.add(i) };
        if v > max_v {
            max_v = v;
        }
        i += 1;
    }

    let vm = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= n {
        // SAFETY: Target feature and buffer bounds are guaranteed by `softmax_inplace_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(ptr.add(j)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vm)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `softmax_inplace_avx2` preconditions.
        unsafe { _mm256_storeu_ps(ptr.add(j), e) };
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    // SAFETY: Target feature and buffer bounds are guaranteed by `softmax_inplace_avx2` preconditions.
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < n {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `softmax_inplace_avx2`.
        let e = (unsafe { *ptr.add(j) } - max_v).exp();
        unsafe { *ptr.add(j) = e };
        sum += e;
        j += 1;
    }

    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    let mut k = 0usize;
    while k + 8 <= n {
        // SAFETY: Target feature and buffer bounds are guaranteed by `softmax_inplace_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(ptr.add(k)) };
        unsafe { _mm256_storeu_ps(ptr.add(k), _mm256_mul_ps(v, vinv)) };
        k += 8;
    }
    while k < n {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `softmax_inplace_avx2`.
        unsafe { *ptr.add(k) *= inv };
        k += 1;
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: CPU feature was checked at runtime and all buffer lengths were validated above.
        unsafe { softmax_inplace_avx2(x.as_mut_ptr(), x.len()) };
        return;
    }
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Fill NEOX RoPE cosine and sine tables matching `encoder.cpp`:
/// `inv_freq[i] = 1.0 / (theta as f64).powf(2*i / head_dim) as f32`,
/// `c[i] = c[i + half] = cos(pos * inv_freq[i])`, `s[i] = s[i + half] = sin(pos * inv_freq[i])`.
pub fn fill_rope_tables(
    theta: f32,
    head_dim: usize,
    pos0: usize,
    n_pos: usize,
    cos_out: &mut Vec<f32>,
    sin_out: &mut Vec<f32>,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    for i in 0..half {
        let e = (2 * i) as f32 / (head_dim as f32);
        let p = f64::from(theta).powf(f64::from(e)) as f32;
        inv_freq[i] = 1.0 / p;
    }
    cos_out.resize(n_pos * head_dim, 0.0);
    sin_out.resize(n_pos * head_dim, 0.0);
    for t in 0..n_pos {
        let pos = (pos0 + t) as f32;
        let c = &mut cos_out[t * head_dim..(t + 1) * head_dim];
        let s = &mut sin_out[t * head_dim..(t + 1) * head_dim];
        for i in 0..half {
            let f = f64::from(pos * inv_freq[i]);
            let cv = f.cos() as f32;
            let sv = f.sin() as f32;
            c[i] = cv;
            c[i + half] = cv;
            s[i] = sv;
            s[i + half] = sv;
        }
    }
}

/// Apply NEOX rotate-half RoPE in place to `x[n_tokens, n_heads, head_dim]`
/// using `cos`/`sin` tables of shape `[n_tokens, head_dim]`.
pub fn apply_rope_neox_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    assert!(x.len() >= n_tokens * n_heads * head_dim);
    assert!(cos.len() >= n_tokens * head_dim);
    assert!(sin.len() >= n_tokens * head_dim);
    let half = head_dim / 2;
    for t in 0..n_tokens {
        let ct = &cos[t * head_dim..(t + 1) * head_dim];
        let st = &sin[t * head_dim..(t + 1) * head_dim];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            let row = &mut x[base..base + head_dim];
            for i in 0..half {
                let x1 = row[i];
                let x2 = row[i + half];
                let c = ct[i];
                let s = st[i];
                row[i] = x1 * c - x2 * s;
                row[i + half] = x2 * c + x1 * s;
            }
        }
    }
}
