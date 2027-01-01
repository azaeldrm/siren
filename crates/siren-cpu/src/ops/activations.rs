use crate::pool::CpuPool;

#[cfg(target_arch = "x86_64")]
use super::math_simd::{exp_ps_avx2, sin_ps_avx2};
#[cfg(target_arch = "aarch64")]
use super::math_simd::{exp_ps_neon, sin_ps_neon};
use super::{SendConstPtr, SendMutPtr};

const GELU_SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEFF: f32 = 0.044_715;

#[inline]
fn gelu_tanh_scalar(x: f32) -> f32 {
    if x > 10.0 {
        x
    } else if x < -10.0 {
        0.0
    } else {
        let z = GELU_SQRT_2_OVER_PI * x * (1.0 + GELU_COEFF * x * x);
        0.5 * x * (1.0 + z.tanh())
    }
}

/// Plain scalar in-place tanh-approximated GELU with overflow guards for `|x| > 10`.
pub fn gelu_tanh_inplace_plain(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_tanh_scalar(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn gelu_tanh_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let v_k = _mm256_set1_ps(2.0 * GELU_SQRT_2_OVER_PI);
    let v_c = _mm256_set1_ps(GELU_COEFF);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();
    let v_hi = _mm256_set1_ps(10.0);
    let v_lo = _mm256_set1_ps(-10.0);
    let v_sign_mask = _mm256_set1_ps(-0.0);

    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let vc = _mm256_min_ps(_mm256_max_ps(v, v_lo), v_hi);
        let two_z = _mm256_mul_ps(
            _mm256_mul_ps(v_k, vc),
            _mm256_fmadd_ps(v_c, _mm256_mul_ps(vc, vc), v_one),
        );
        // `0.5 * (1 + tanh(z)) == 1 / (1 + exp(-2*z))`.
        // SAFETY: Caller enables AVX2+FMA.
        let e = unsafe { exp_ps_avx2(_mm256_xor_ps(two_z, v_sign_mask)) };
        let mut res = _mm256_div_ps(v, _mm256_add_ps(v_one, e));
        res = _mm256_blendv_ps(res, v, _mm256_cmp_ps(v, v_hi, _CMP_GT_OQ));
        res = _mm256_blendv_ps(res, v_zero, _mm256_cmp_ps(v, v_lo, _CMP_LT_OQ));
        // SAFETY: `i + 8 <= len`.
        unsafe { _mm256_storeu_ps(x.as_mut_ptr().add(i), res) };
        i += 8;
    }
    while i < len {
        x[i] = gelu_tanh_scalar(x[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn gelu_tanh_inplace_neon(x: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = x.len();
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let v_k = vdupq_n_f32(2.0 * GELU_SQRT_2_OVER_PI);
        let v_c = vdupq_n_f32(GELU_COEFF);
        let v_one = vdupq_n_f32(1.0);
        let v_zero = vdupq_n_f32(0.0);
        let v_hi = vdupq_n_f32(10.0);
        let v_lo = vdupq_n_f32(-10.0);

        let mut i = 0usize;
        while i + 4 <= len {
            let v = vld1q_f32(x.as_ptr().add(i));
            let vc = vminq_f32(vmaxq_f32(v, v_lo), v_hi);
            let two_z = vmulq_f32(vmulq_f32(v_k, vc), vfmaq_f32(v_one, v_c, vmulq_f32(vc, vc)));
            let e = exp_ps_neon(vnegq_f32(two_z));
            let mut res = vdivq_f32(v, vaddq_f32(v_one, e));
            res = vbslq_f32(vcgtq_f32(v, v_hi), v, res);
            res = vbslq_f32(vcltq_f32(v, v_lo), v_zero, res);
            vst1q_f32(x.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < len {
            x[i] = gelu_tanh_scalar(x[i]);
            i += 1;
        }
    }
}

/// Fast SIMD in-place tanh-approximated GELU with overflow guards for `|x| > 10`.
pub fn gelu_tanh_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2 and FMA support.
        unsafe { gelu_tanh_inplace_avx2(x) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { gelu_tanh_inplace_neon(x) };
        return;
    }

    #[allow(unreachable_code)]
    gelu_tanh_inplace_plain(x);
}

// ============================================================================
// LeakyReLU
// ============================================================================

/// Plain scalar in-place LeakyReLU: `if x >= 0 { x } else { alpha * x }`.
pub fn leaky_relu_inplace_plain(x: &mut [f32], alpha: f32) {
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v *= alpha;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
unsafe fn leaky_relu_inplace_avx2(x: &mut [f32], alpha: f32) {
    use std::arch::x86_64::*;
    let len = x.len();
    let xp = x.as_mut_ptr();
    let v_zero = _mm256_setzero_ps();
    let v_alpha = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: `i + 16 <= len`.
        unsafe {
            let v0 = _mm256_loadu_ps(xp.add(i));
            let v1 = _mm256_loadu_ps(xp.add(i + 8));
            let m0 = _mm256_cmp_ps(v0, v_zero, _CMP_LT_OQ);
            let m1 = _mm256_cmp_ps(v1, v_zero, _CMP_LT_OQ);
            let r0 = _mm256_blendv_ps(v0, _mm256_mul_ps(v0, v_alpha), m0);
            let r1 = _mm256_blendv_ps(v1, _mm256_mul_ps(v1, v_alpha), m1);
            _mm256_storeu_ps(xp.add(i), r0);
            _mm256_storeu_ps(xp.add(i + 8), r1);
        }
        i += 16;
    }
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        unsafe {
            let v = _mm256_loadu_ps(xp.add(i));
            let mask = _mm256_cmp_ps(v, v_zero, _CMP_LT_OQ);
            let res = _mm256_blendv_ps(v, _mm256_mul_ps(v, v_alpha), mask);
            _mm256_storeu_ps(xp.add(i), res);
        }
        i += 8;
    }
    while i < len {
        if x[i] < 0.0 {
            x[i] *= alpha;
        }
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn leaky_relu_inplace_neon(x: &mut [f32], alpha: f32) {
    use std::arch::aarch64::*;
    let len = x.len();
    let xp = x.as_mut_ptr();
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let v_zero = vdupq_n_f32(0.0);
        let v_alpha = vdupq_n_f32(alpha);
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            let v2 = vld1q_f32(xp.add(i + 8));
            let v3 = vld1q_f32(xp.add(i + 12));
            let m0 = vcltq_f32(v0, v_zero);
            let m1 = vcltq_f32(v1, v_zero);
            let m2 = vcltq_f32(v2, v_zero);
            let m3 = vcltq_f32(v3, v_zero);
            let r0 = vbslq_f32(m0, vmulq_f32(v0, v_alpha), v0);
            let r1 = vbslq_f32(m1, vmulq_f32(v1, v_alpha), v1);
            let r2 = vbslq_f32(m2, vmulq_f32(v2, v_alpha), v2);
            let r3 = vbslq_f32(m3, vmulq_f32(v3, v_alpha), v3);
            vst1q_f32(xp.add(i), r0);
            vst1q_f32(xp.add(i + 4), r1);
            vst1q_f32(xp.add(i + 8), r2);
            vst1q_f32(xp.add(i + 12), r3);
            i += 16;
        }
        while i + 4 <= len {
            let v = vld1q_f32(xp.add(i));
            let mask = vcltq_f32(v, v_zero);
            let res = vbslq_f32(mask, vmulq_f32(v, v_alpha), v);
            vst1q_f32(xp.add(i), res);
            i += 4;
        }
        while i < len {
            if x[i] < 0.0 {
                x[i] *= alpha;
            }
            i += 1;
        }
    }
}

#[inline]
fn leaky_relu_inplace_fast(
    x: &mut [f32],
    alpha: f32,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller verified AVX2 support.
        unsafe { leaky_relu_inplace_avx2(x, alpha) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { leaky_relu_inplace_neon(x, alpha) };
        return;
    }

    #[allow(unreachable_code)]
    leaky_relu_inplace_plain(x, alpha);
}

/// Fast SIMD in-place LeakyReLU: `if x >= 0 { x } else { alpha * x }`.
pub fn leaky_relu_inplace(x: &mut [f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    leaky_relu_inplace_fast(
        x,
        alpha,
        #[cfg(target_arch = "x86_64")]
        use_avx2,
    );
}

/// Multi-threaded SIMD in-place LeakyReLU: `if x >= 0 { x } else { alpha * x }`.
pub fn leaky_relu_inplace_par(pool: &CpuPool, x: &mut [f32], alpha: f32) {
    if x.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    let len = x.len();
    if pool.num_threads() <= 1 || len < ELEMWISE_PAR_MIN {
        leaky_relu_inplace_fast(
            x,
            alpha,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
        return;
    }
    let x_ptr = SendMutPtr(x.as_mut_ptr());
    pool.parallel_for(len, ELEMWISE_PAR_GRAIN, |s, e| {
        // SAFETY: Workers receive disjoint `s..e` ranges within the validated slice.
        let chunk = unsafe { std::slice::from_raw_parts_mut(x_ptr.as_ptr().add(s), e - s) };
        leaky_relu_inplace_fast(
            chunk,
            alpha,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    });
}

// ============================================================================
// Snake 1D
// ============================================================================

/// Plain scalar in-place Snake 1D on channel-major `[channels, t_len]`:
/// `x[c, t] = x[c, t] + sin(alpha[c] * x[c, t])^2 / alpha[c]`.
/// Leaves channel unchanged when `|alpha[c]| < 1e-12`.
pub fn snake_1d_inplace_plain(x: &mut [f32], alpha: &[f32], channels: usize, t_len: usize) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(alpha.len() >= channels, "alpha buffer too short");
    for c in 0..channels {
        let a = alpha[c];
        if a.abs() < 1e-12 {
            continue;
        }
        let inv_a = 1.0 / a;
        let row = &mut x[c * t_len..(c + 1) * t_len];
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += s * s * inv_a;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn snake_row_avx2(row: &mut [f32], a: f32) {
    use std::arch::x86_64::*;
    let len = row.len();
    let inv_a = 1.0 / a;
    let va = _mm256_set1_ps(a);
    let vinva = _mm256_set1_ps(inv_a);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let limit = _mm256_set1_ps(1024.0);

    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let v = unsafe { _mm256_loadu_ps(row.as_ptr().add(i)) };
        let y = _mm256_mul_ps(va, v);
        let too_large = _mm256_cmp_ps(_mm256_and_ps(y, abs_mask), limit, _CMP_GE_OQ);
        let nan_mask = _mm256_cmp_ps(y, y, _CMP_UNORD_Q);
        if _mm256_movemask_ps(_mm256_or_ps(too_large, nan_mask)) == 0 {
            // SAFETY: Caller enables AVX2+FMA.
            let s = unsafe { sin_ps_avx2(y) };
            let res = _mm256_fmadd_ps(_mm256_mul_ps(s, s), vinva, v);
            // SAFETY: `i + 8 <= len`.
            unsafe { _mm256_storeu_ps(row.as_mut_ptr().add(i), res) };
        } else {
            for j in i..i + 8 {
                let s = (a * row[j]).sin();
                row[j] += s * s * inv_a;
            }
        }
        i += 8;
    }
    while i < len {
        let s = (a * row[i]).sin();
        row[i] += s * s * inv_a;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn snake_row_neon(row: &mut [f32], a: f32) {
    use std::arch::aarch64::*;
    let len = row.len();
    let inv_a = 1.0 / a;
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let va = vdupq_n_f32(a);
        let vinva = vdupq_n_f32(inv_a);
        let limit = vdupq_n_f32(1024.0);

        let mut i = 0usize;
        while i + 8 <= len {
            let v0 = vld1q_f32(row.as_ptr().add(i));
            let v1 = vld1q_f32(row.as_ptr().add(i + 4));
            let y0 = vmulq_f32(va, v0);
            let y1 = vmulq_f32(va, v1);
            let in_range0 = vcltq_f32(vabsq_f32(y0), limit);
            let in_range1 = vcltq_f32(vabsq_f32(y1), limit);
            if vminvq_u32(vandq_u32(in_range0, in_range1)) != 0 {
                let s0 = sin_ps_neon(y0);
                let s1 = sin_ps_neon(y1);
                let res0 = vfmaq_f32(v0, vmulq_f32(s0, s0), vinva);
                let res1 = vfmaq_f32(v1, vmulq_f32(s1, s1), vinva);
                vst1q_f32(row.as_mut_ptr().add(i), res0);
                vst1q_f32(row.as_mut_ptr().add(i + 4), res1);
            } else {
                for j in i..i + 8 {
                    let s = (a * row[j]).sin();
                    row[j] += s * s * inv_a;
                }
            }
            i += 8;
        }
        while i + 4 <= len {
            let v = vld1q_f32(row.as_ptr().add(i));
            let y = vmulq_f32(va, v);
            let in_range = vcltq_f32(vabsq_f32(y), limit);
            if vminvq_u32(in_range) != 0 {
                let s = sin_ps_neon(y);
                let res = vfmaq_f32(v, vmulq_f32(s, s), vinva);
                vst1q_f32(row.as_mut_ptr().add(i), res);
            } else {
                for j in i..i + 4 {
                    let s = (a * row[j]).sin();
                    row[j] += s * s * inv_a;
                }
            }
            i += 4;
        }
        while i < len {
            let s = (a * row[i]).sin();
            row[i] += s * s * inv_a;
            i += 1;
        }
    }
}

#[inline]
fn snake_row_dispatch(row: &mut [f32], a: f32, #[cfg(target_arch = "x86_64")] use_avx2_fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Caller verified AVX2 and FMA support.
        unsafe { snake_row_avx2(row, a) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { snake_row_neon(row, a) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let inv_a = 1.0 / a;
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += s * s * inv_a;
        }
    }
}

/// Apply Snake 1D in-place to a single channel row, skipping near-zero `alpha`.
#[inline]
pub(super) fn snake_row_fast(row: &mut [f32], alpha: f32) {
    if row.is_empty() || alpha.abs() < 1e-12 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    snake_row_dispatch(
        row,
        alpha,
        #[cfg(target_arch = "x86_64")]
        use_avx2_fma,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA, guarantees `src` is valid for reading `len` elements,
// `dst` is valid for writing `len` elements, and `src`/`dst` do not overlap (or `src == dst`).
unsafe fn adain_snake_apply_row_avx2(
    src: *const f32,
    dst: *mut f32,
    len: usize,
    scale: f32,
    shift: f32,
    alpha: f32,
) {
    use std::arch::x86_64::*;
    let vscale = _mm256_set1_ps(scale);
    let vshift = _mm256_set1_ps(shift);
    let mut i = 0usize;

    if alpha.abs() < 1e-12 {
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len` for both `src` and `dst`.
            let x = unsafe { _mm256_loadu_ps(src.add(i)) };
            let v = _mm256_fmadd_ps(x, vscale, vshift);
            // SAFETY: `i + 8 <= len` for `dst`.
            unsafe { _mm256_storeu_ps(dst.add(i), v) };
            i += 8;
        }
        while i < len {
            // SAFETY: `i < len` for both `src` and `dst`.
            unsafe { *dst.add(i) = (*src.add(i)).mul_add(scale, shift) };
            i += 1;
        }
        return;
    }

    let inv_a = 1.0 / alpha;
    let va = _mm256_set1_ps(alpha);
    let vinva = _mm256_set1_ps(inv_a);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let limit = _mm256_set1_ps(1024.0);

    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for `src`.
        let x = unsafe { _mm256_loadu_ps(src.add(i)) };
        let v = _mm256_fmadd_ps(x, vscale, vshift);
        let y = _mm256_mul_ps(va, v);
        let too_large = _mm256_cmp_ps(_mm256_and_ps(y, abs_mask), limit, _CMP_GE_OQ);
        let nan_mask = _mm256_cmp_ps(y, y, _CMP_UNORD_Q);
        if _mm256_movemask_ps(_mm256_or_ps(too_large, nan_mask)) == 0 {
            // SAFETY: Caller enables AVX2+FMA.
            let s = unsafe { sin_ps_avx2(y) };
            let res = _mm256_fmadd_ps(_mm256_mul_ps(s, s), vinva, v);
            // SAFETY: `i + 8 <= len` for `dst`.
            unsafe { _mm256_storeu_ps(dst.add(i), res) };
        } else {
            for j in i..i + 8 {
                // SAFETY: `j < i + 8 <= len` for both `src` and `dst`.
                let vj = unsafe { *src.add(j) }.mul_add(scale, shift);
                let sj = (alpha * vj).sin();
                // SAFETY: `j < i + 8 <= len` for `dst`.
                unsafe { *dst.add(j) = vj + sj * sj * inv_a };
            }
        }
        i += 8;
    }
    while i < len {
        // SAFETY: `i < len` for both `src` and `dst`.
        let vj = unsafe { *src.add(i) }.mul_add(scale, shift);
        let sj = (alpha * vj).sin();
        // SAFETY: `i < len` for `dst`.
        unsafe { *dst.add(i) = vj + sj * sj * inv_a };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64; caller guarantees `src` is valid for reading `len`
// elements, `dst` is valid for writing `len` elements, and `src`/`dst` do not overlap (or `src == dst`).
unsafe fn adain_snake_apply_row_neon(
    src: *const f32,
    dst: *mut f32,
    len: usize,
    scale: f32,
    shift: f32,
    alpha: f32,
) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with verified pointer bounds from caller.
    unsafe {
        let vscale = vdupq_n_f32(scale);
        let vshift = vdupq_n_f32(shift);
        let mut i = 0usize;

        if alpha.abs() < 1e-12 {
            while i + 8 <= len {
                let x0 = vld1q_f32(src.add(i));
                let x1 = vld1q_f32(src.add(i + 4));
                vst1q_f32(dst.add(i), vfmaq_f32(vshift, x0, vscale));
                vst1q_f32(dst.add(i + 4), vfmaq_f32(vshift, x1, vscale));
                i += 8;
            }
            while i + 4 <= len {
                let x = vld1q_f32(src.add(i));
                vst1q_f32(dst.add(i), vfmaq_f32(vshift, x, vscale));
                i += 4;
            }
            while i < len {
                *dst.add(i) = (*src.add(i)).mul_add(scale, shift);
                i += 1;
            }
            return;
        }

        let inv_a = 1.0 / alpha;
        let va = vdupq_n_f32(alpha);
        let vinva = vdupq_n_f32(inv_a);
        let limit = vdupq_n_f32(1024.0);

        while i + 8 <= len {
            let x0 = vld1q_f32(src.add(i));
            let x1 = vld1q_f32(src.add(i + 4));
            let v0 = vfmaq_f32(vshift, x0, vscale);
            let v1 = vfmaq_f32(vshift, x1, vscale);
            let y0 = vmulq_f32(va, v0);
            let y1 = vmulq_f32(va, v1);
            let in_range0 = vcltq_f32(vabsq_f32(y0), limit);
            let in_range1 = vcltq_f32(vabsq_f32(y1), limit);
            if vminvq_u32(vandq_u32(in_range0, in_range1)) != 0 {
                let s0 = sin_ps_neon(y0);
                let s1 = sin_ps_neon(y1);
                let res0 = vfmaq_f32(v0, vmulq_f32(s0, s0), vinva);
                let res1 = vfmaq_f32(v1, vmulq_f32(s1, s1), vinva);
                vst1q_f32(dst.add(i), res0);
                vst1q_f32(dst.add(i + 4), res1);
            } else {
                for j in i..i + 8 {
                    let vj = (*src.add(j)).mul_add(scale, shift);
                    let sj = (alpha * vj).sin();
                    *dst.add(j) = vj + sj * sj * inv_a;
                }
            }
            i += 8;
        }
        while i + 4 <= len {
            let x = vld1q_f32(src.add(i));
            let v = vfmaq_f32(vshift, x, vscale);
            let y = vmulq_f32(va, v);
            let in_range = vcltq_f32(vabsq_f32(y), limit);
            if vminvq_u32(in_range) != 0 {
                let s = sin_ps_neon(y);
                let res = vfmaq_f32(v, vmulq_f32(s, s), vinva);
                vst1q_f32(dst.add(i), res);
            } else {
                for j in i..i + 4 {
                    let vj = (*src.add(j)).mul_add(scale, shift);
                    let sj = (alpha * vj).sin();
                    *dst.add(j) = vj + sj * sj * inv_a;
                }
            }
            i += 4;
        }
        while i < len {
            let vj = (*src.add(i)).mul_add(scale, shift);
            let sj = (alpha * vj).sin();
            *dst.add(i) = vj + sj * sj * inv_a;
            i += 1;
        }
    }
}

/// Apply affine-fused AdaIN + Snake 1D in a single `f32` pass over a channel row.
///
/// Computes `v = src[i] * scale + shift`, then writes
/// `v + sin(alpha * v)^2 / alpha` (or `v` directly when `|alpha| < 1e-12`).
///
/// # Safety
/// Caller guarantees `src` is valid for reading `len` elements, `dst` is valid
/// for writing `len` elements, and `src`/`dst` do not overlap (or `src == dst`
/// with mutable provenance).
#[inline]
// SAFETY: Caller guarantees `src` is valid for reading `len` elements, `dst` is valid
// for writing `len` elements, and `src`/`dst` do not overlap (or `src == dst` with
// mutable provenance).
pub(super) unsafe fn adain_snake_apply_row_fast(
    src: *const f32,
    dst: *mut f32,
    len: usize,
    scale: f32,
    shift: f32,
    alpha: f32,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA; caller upheld pointer preconditions.
        unsafe { adain_snake_apply_row_avx2(src, dst, len, scale, shift, alpha) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; caller upheld pointer preconditions.
        unsafe { adain_snake_apply_row_neon(src, dst, len, scale, shift, alpha) };
        return;
    }
    #[allow(unreachable_code)]
    if alpha.abs() < 1e-12 {
        for i in 0..len {
            // SAFETY: `i < len` for both `src` and `dst`.
            unsafe { *dst.add(i) = (*src.add(i)).mul_add(scale, shift) };
        }
    } else {
        let inv_a = 1.0 / alpha;
        for i in 0..len {
            // SAFETY: `i < len` for both `src` and `dst`.
            let vj = unsafe { *src.add(i) }.mul_add(scale, shift);
            let sj = (alpha * vj).sin();
            // SAFETY: `i < len` for `dst`.
            unsafe { *dst.add(i) = vj + sj * sj * inv_a };
        }
    }
}

/// Fast SIMD in-place Snake 1D on channel-major `[channels, t_len]`:
/// `x[c, t] = x[c, t] + sin(alpha[c] * x[c, t])^2 / alpha[c]`.
/// Leaves channel unchanged when `|alpha[c]| < 1e-12`.
pub fn snake_1d_inplace(x: &mut [f32], alpha: &[f32], channels: usize, t_len: usize) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(alpha.len() >= channels, "alpha buffer too short");

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    for c in 0..channels {
        let a = alpha[c];
        if a.abs() < 1e-12 {
            continue;
        }
        let row = &mut x[c * t_len..(c + 1) * t_len];
        snake_row_dispatch(
            row,
            a,
            #[cfg(target_arch = "x86_64")]
            use_avx2_fma,
        );
    }
}

/// Multi-threaded fast SIMD in-place Snake 1D on channel-major `[channels, t_len]`.
pub fn snake_1d_inplace_par(
    pool: &CpuPool,
    x: &mut [f32],
    alpha: &[f32],
    channels: usize,
    t_len: usize,
) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let _op = crate::op_profile::scope("snake_1d_par", channels, t_len, 0);
    let total = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    assert!(x.len() >= total, "x buffer too short");
    assert!(alpha.len() >= channels, "alpha buffer too short");
    #[cfg(target_arch = "aarch64")]
    let par_min_total = 16 * 1024;
    #[cfg(not(target_arch = "aarch64"))]
    let par_min_total = 64 * 1024;
    if pool.num_threads() <= 1 || total < par_min_total || channels < 2 {
        snake_1d_inplace(x, alpha, channels, t_len);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let x_ptr = SendMutPtr(x.as_mut_ptr());
    let a_ptr = SendConstPtr(alpha.as_ptr());
    pool.parallel_for(channels, 1, |c0, c1| {
        for c in c0..c1 {
            // SAFETY: `c < channels` and workers own disjoint channel slices.
            let a = unsafe { *a_ptr.as_ptr().add(c) };
            if a.abs() < 1e-12 {
                continue;
            }
            // SAFETY: Disjoint channel slice `c * t_len..(c + 1) * t_len` within validated buffer.
            let row =
                unsafe { std::slice::from_raw_parts_mut(x_ptr.as_ptr().add(c * t_len), t_len) };
            snake_row_dispatch(
                row,
                a,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
        }
    });
}

// ============================================================================
// Elementwise add / scale (parallel SIMD)
// ============================================================================

const ELEMWISE_PAR_MIN: usize = 16_384;
const ELEMWISE_PAR_GRAIN: usize = 4096;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2 and guarantees `dst.len() == src.len()`.
unsafe fn add_inplace_avx2(dst: &mut [f32], src: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` for both `dp` and `sp`.
        unsafe {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            let s0 = _mm256_loadu_ps(sp.add(i));
            let s1 = _mm256_loadu_ps(sp.add(i + 8));
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d0, s0));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_add_ps(d1, s1));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for both `dp` and `sp`.
        unsafe {
            let d = _mm256_loadu_ps(dp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(d, s));
        }
        i += 8;
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `dst.len() == src.len()`.
unsafe fn add_inplace_neon(dst: &mut [f32], src: &[f32]) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        while i + 16 <= n {
            let d0 = vld1q_f32(dp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            let d2 = vld1q_f32(dp.add(i + 8));
            let d3 = vld1q_f32(dp.add(i + 12));
            let s0 = vld1q_f32(sp.add(i));
            let s1 = vld1q_f32(sp.add(i + 4));
            let s2 = vld1q_f32(sp.add(i + 8));
            let s3 = vld1q_f32(sp.add(i + 12));
            vst1q_f32(dp.add(i), vaddq_f32(d0, s0));
            vst1q_f32(dp.add(i + 4), vaddq_f32(d1, s1));
            vst1q_f32(dp.add(i + 8), vaddq_f32(d2, s2));
            vst1q_f32(dp.add(i + 12), vaddq_f32(d3, s3));
            i += 16;
        }
        while i + 4 <= n {
            let d = vld1q_f32(dp.add(i));
            let s = vld1q_f32(sp.add(i));
            vst1q_f32(dp.add(i), vaddq_f32(d, s));
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[inline]
fn add_inplace_fast(dst: &mut [f32], src: &[f32], #[cfg(target_arch = "x86_64")] use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller verified AVX2 support and equal slice lengths.
        unsafe { add_inplace_avx2(dst, src) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and caller verified equal slice lengths.
        unsafe { add_inplace_neon(dst, src) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Multi-threaded SIMD elementwise residual add: `dst[i] += src[i]`.
pub fn add_inplace_par(pool: &CpuPool, dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len(), "dst/src length mismatch");
    if dst.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    let len = dst.len();
    if pool.num_threads() <= 1 || len < ELEMWISE_PAR_MIN {
        add_inplace_fast(
            dst,
            src,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
        return;
    }
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    let src_ptr = SendConstPtr(src.as_ptr());
    pool.parallel_for(len, ELEMWISE_PAR_GRAIN, |s, e| {
        let count = e - s;
        // SAFETY: Workers receive disjoint `s..e` ranges within validated equal-length slices.
        let (d_chunk, s_chunk) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst_ptr.as_ptr().add(s), count),
                std::slice::from_raw_parts(src_ptr.as_ptr().add(s), count),
            )
        };
        add_inplace_fast(
            d_chunk,
            s_chunk,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
unsafe fn scale_inplace_avx2(dst: &mut [f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` for `dp`.
        unsafe {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d0, vs));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(d1, vs));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for `dp`.
        unsafe {
            let d = _mm256_loadu_ps(dp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(d, vs));
        }
        i += 8;
    }
    while i < n {
        dst[i] *= scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn scale_inplace_neon(dst: &mut [f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let vs = vdupq_n_f32(scale);
        while i + 16 <= n {
            let d0 = vld1q_f32(dp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            let d2 = vld1q_f32(dp.add(i + 8));
            let d3 = vld1q_f32(dp.add(i + 12));
            vst1q_f32(dp.add(i), vmulq_f32(d0, vs));
            vst1q_f32(dp.add(i + 4), vmulq_f32(d1, vs));
            vst1q_f32(dp.add(i + 8), vmulq_f32(d2, vs));
            vst1q_f32(dp.add(i + 12), vmulq_f32(d3, vs));
            i += 16;
        }
        while i + 4 <= n {
            let d = vld1q_f32(dp.add(i));
            vst1q_f32(dp.add(i), vmulq_f32(d, vs));
            i += 4;
        }
    }
    while i < n {
        dst[i] *= scale;
        i += 1;
    }
}

#[inline]
fn scale_inplace_fast(dst: &mut [f32], scale: f32, #[cfg(target_arch = "x86_64")] use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller verified AVX2 support.
        unsafe { scale_inplace_avx2(dst, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { scale_inplace_neon(dst, scale) };
        return;
    }
    #[allow(unreachable_code)]
    for d in dst.iter_mut() {
        *d *= scale;
    }
}

/// Multi-threaded SIMD elementwise in-place scaling: `dst[i] *= scale`.
pub fn scale_inplace_par(pool: &CpuPool, dst: &mut [f32], scale: f32) {
    if dst.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    let len = dst.len();
    if pool.num_threads() <= 1 || len < ELEMWISE_PAR_MIN {
        scale_inplace_fast(
            dst,
            scale,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
        return;
    }
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    pool.parallel_for(len, ELEMWISE_PAR_GRAIN, |s, e| {
        // SAFETY: Workers receive disjoint `s..e` ranges within the validated slice.
        let d_chunk = unsafe { std::slice::from_raw_parts_mut(dst_ptr.as_ptr().add(s), e - s) };
        scale_inplace_fast(
            d_chunk,
            scale,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2 and guarantees `dst.len() == src.len()`.
unsafe fn add_scale_inplace_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` for both `dp` and `sp`.
        unsafe {
            let d0 = _mm256_loadu_ps(dp.add(i));
            let d1 = _mm256_loadu_ps(dp.add(i + 8));
            let s0 = _mm256_loadu_ps(sp.add(i));
            let s1 = _mm256_loadu_ps(sp.add(i + 8));
            // Explicit add then mul (no FMA contraction) for bit-exact parity.
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_add_ps(d0, s0), vs));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(_mm256_add_ps(d1, s1), vs));
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for both `dp` and `sp`.
        unsafe {
            let d = _mm256_loadu_ps(dp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_add_ps(d, s), vs));
        }
        i += 8;
    }
    while i < n {
        dst[i] = (dst[i] + src[i]) * scale;
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `dst.len() == src.len()`.
unsafe fn add_scale_inplace_neon(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::aarch64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let vs = vdupq_n_f32(scale);
        while i + 16 <= n {
            let d0 = vld1q_f32(dp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            let d2 = vld1q_f32(dp.add(i + 8));
            let d3 = vld1q_f32(dp.add(i + 12));
            let s0 = vld1q_f32(sp.add(i));
            let s1 = vld1q_f32(sp.add(i + 4));
            let s2 = vld1q_f32(sp.add(i + 8));
            let s3 = vld1q_f32(sp.add(i + 12));
            // Explicit vaddq_f32 then vmulq_f32 (no FMA contraction) for bit-exact parity.
            vst1q_f32(dp.add(i), vmulq_f32(vaddq_f32(d0, s0), vs));
            vst1q_f32(dp.add(i + 4), vmulq_f32(vaddq_f32(d1, s1), vs));
            vst1q_f32(dp.add(i + 8), vmulq_f32(vaddq_f32(d2, s2), vs));
            vst1q_f32(dp.add(i + 12), vmulq_f32(vaddq_f32(d3, s3), vs));
            i += 16;
        }
        while i + 4 <= n {
            let d = vld1q_f32(dp.add(i));
            let s = vld1q_f32(sp.add(i));
            vst1q_f32(dp.add(i), vmulq_f32(vaddq_f32(d, s), vs));
            i += 4;
        }
    }
    while i < n {
        dst[i] = (dst[i] + src[i]) * scale;
        i += 1;
    }
}

#[inline]
fn add_scale_inplace_fast(
    dst: &mut [f32],
    src: &[f32],
    scale: f32,
    #[cfg(target_arch = "x86_64")] use_avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        // SAFETY: Caller verified AVX2 support and equal slice lengths.
        unsafe { add_scale_inplace_avx2(dst, src, scale) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and caller verified equal slice lengths.
        unsafe { add_scale_inplace_neon(dst, src, scale) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = (*d + s) * scale;
    }
}

/// Multi-threaded SIMD elementwise fused add + scale: `dst[i] = (dst[i] + src[i]) * scale`.
///
/// Bit-exact to calling [`add_inplace_par`] followed by [`scale_inplace_par`] (no FMA contraction).
pub fn add_scale_inplace_par(pool: &CpuPool, dst: &mut [f32], src: &[f32], scale: f32) {
    assert_eq!(dst.len(), src.len(), "dst/src length mismatch");
    if dst.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    let len = dst.len();
    if pool.num_threads() <= 1 || len < ELEMWISE_PAR_MIN {
        add_scale_inplace_fast(
            dst,
            src,
            scale,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
        return;
    }
    let dst_ptr = SendMutPtr(dst.as_mut_ptr());
    let src_ptr = SendConstPtr(src.as_ptr());
    pool.parallel_for(len, ELEMWISE_PAR_GRAIN, |s, e| {
        let count = e - s;
        // SAFETY: Workers receive disjoint `s..e` ranges within validated equal-length slices.
        let (d_chunk, s_chunk) = unsafe {
            (
                std::slice::from_raw_parts_mut(dst_ptr.as_ptr().add(s), count),
                std::slice::from_raw_parts(src_ptr.as_ptr().add(s), count),
            )
        };
        add_scale_inplace_fast(
            d_chunk,
            s_chunk,
            scale,
            #[cfg(target_arch = "x86_64")]
            use_avx2,
        );
    });
}

#[cfg(test)]
mod elemwise_tests {
    use super::*;

    fn make_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn add_and_scale_inplace_par_match_scalar_bit_exact() {
        let special = [
            0.0f32,
            -0.0,
            1e-20,
            -1e-20,
            1e20,
            -1e20,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for &n in &[0usize, 1, 7, 15, 16, 17, 1025, 16_384, 65_536, 65_537] {
            let mut a0 = make_vec(n, 0xA1 + n as u64);
            let mut b0 = make_vec(n, 0xB2 + n as u64);
            for (i, &v) in special.iter().enumerate() {
                if i < n {
                    a0[i] = v;
                    b0[i] = -v * 0.5;
                }
            }

            let mut add_ref = a0.clone();
            for (d, &s) in add_ref.iter_mut().zip(b0.iter()) {
                *d += s;
            }
            let scale = 1.0f32 / 3.0f32;
            let mut scale_ref = a0.clone();
            for d in &mut scale_ref {
                *d *= scale;
            }

            for &threads in &[1usize, 2] {
                let pool = CpuPool::new(threads);

                let mut add_got = a0.clone();
                add_inplace_par(&pool, &mut add_got, &b0);
                for i in 0..n {
                    assert_eq!(
                        add_got[i].to_bits(),
                        add_ref[i].to_bits(),
                        "add mismatch n={n} threads={threads} i={i}: got={} ref={}",
                        add_got[i],
                        add_ref[i]
                    );
                }

                let mut scale_got = a0.clone();
                scale_inplace_par(&pool, &mut scale_got, scale);
                for i in 0..n {
                    assert_eq!(
                        scale_got[i].to_bits(),
                        scale_ref[i].to_bits(),
                        "scale mismatch n={n} threads={threads} i={i}: got={} ref={}",
                        scale_got[i],
                        scale_ref[i]
                    );
                }
            }
        }
    }

    #[test]
    fn add_scale_inplace_par_matches_scalar_and_unfused_bit_exact() {
        let special = [
            0.0f32,
            -0.0,
            1e-20,
            -1e-20,
            1e20,
            -1e20,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
        ];
        for &n in &[0usize, 1, 7, 15, 16, 17, 1025, 16_384, 65_536, 65_537] {
            let mut a0 = make_vec(n, 0xC3 + n as u64);
            let mut b0 = make_vec(n, 0xD4 + n as u64);
            for (i, &v) in special.iter().enumerate() {
                if i < n {
                    a0[i] = v;
                    b0[i] = -v * 0.5;
                }
            }

            for &scale in &[1.0f32 / 3.0f32, std::f32::consts::FRAC_1_SQRT_2] {
                let mut ref_scalar = a0.clone();
                for (d, &s) in ref_scalar.iter_mut().zip(b0.iter()) {
                    *d = (*d + s) * scale;
                }

                for &threads in &[1usize, 2] {
                    let pool = CpuPool::new(threads);

                    let mut unfused = a0.clone();
                    add_inplace_par(&pool, &mut unfused, &b0);
                    scale_inplace_par(&pool, &mut unfused, scale);

                    let mut got = a0.clone();
                    add_scale_inplace_par(&pool, &mut got, &b0, scale);

                    for i in 0..n {
                        assert_eq!(
                            got[i].to_bits(),
                            ref_scalar[i].to_bits(),
                            "add_scale vs scalar mismatch n={n} threads={threads} scale={scale} i={i}: got={} ref={}",
                            got[i],
                            ref_scalar[i]
                        );
                        assert_eq!(
                            got[i].to_bits(),
                            unfused[i].to_bits(),
                            "add_scale vs unfused mismatch n={n} threads={threads} scale={scale} i={i}: got={} unfused={}",
                            got[i],
                            unfused[i]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn leaky_relu_inplace_par_matches_plain_bit_exact() {
        let special = [
            0.0f32,
            -0.0,
            1e-20,
            -1e-20,
            1e20,
            -1e20,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &n in &[0usize, 1, 7, 15, 16, 17, 1025, 16_384, 65_536, 65_537] {
            let mut x0 = make_vec(n, 0xE5 + n as u64);
            for (i, &v) in special.iter().enumerate() {
                if i < n {
                    x0[i] = v;
                }
            }
            for &alpha in &[0.1f32, 0.01f32, 0.2f32] {
                let mut ref_plain = x0.clone();
                leaky_relu_inplace_plain(&mut ref_plain, alpha);

                for &threads in &[1usize, 2] {
                    let pool = CpuPool::new(threads);
                    let mut got = x0.clone();
                    leaky_relu_inplace_par(&pool, &mut got, alpha);
                    for i in 0..n {
                        assert_eq!(
                            got[i].to_bits(),
                            ref_plain[i].to_bits(),
                            "leaky_relu mismatch n={n} threads={threads} alpha={alpha} i={i}: got={} (0x{:08x}) ref={} (0x{:08x})",
                            got[i],
                            got[i].to_bits(),
                            ref_plain[i],
                            ref_plain[i].to_bits()
                        );
                    }
                }
            }
        }
    }
}
