//! Activation functions and interleaved-pair RoPE kernels.
//!
//! Each kernel provides a plain scalar reference (`*_plain`) alongside
//! runtime-dispatched `x86_64` AVX2+FMA and `aarch64` NEON implementations.

// ============================================================================
// Shared SIMD exp approximations
// ============================================================================

/// Fast degree-5 minimax approximation of `exp(x)` on `[-87.5, 88.0]` for AVX2+FMA.
/// Returns `0.0` for inputs below `-87.5`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-87.5);
    let hi = _mm256_set1_ps(88.0);
    // Keep `x` as the second operand so NaN propagates on x86 min/max.
    let xc = _mm256_max_ps(lo, _mm256_min_ps(hi, x));
    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let t = _mm256_mul_ps(xc, log2e);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 120.0), r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));

    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ni));
    let res = _mm256_mul_ps(p, pow2n);
    _mm256_blendv_ps(res, _mm256_setzero_ps(), _mm256_cmp_ps(x, lo, _CMP_LT_OQ))
}

/// Fast degree-5 minimax approximation of `exp(x)` on `[-87.5, 88.0]` for NEON.
/// Returns `0.0` for inputs below `-87.5`.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64.
unsafe fn exp_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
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

// ============================================================================
// ELU
// ============================================================================

#[inline]
fn elu_scalar(x: f32) -> f32 {
    if x >= 0.0 { x } else { x.exp() - 1.0 }
}

/// Plain scalar in-place ELU: `x >= 0 ? x : exp(x) - 1.0`.
pub fn elu_inplace_plain(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = elu_scalar(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn elu_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_neg_one = _mm256_set1_ps(-1.0);
    let v_lo = _mm256_set1_ps(-87.5);

    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let vc = _mm256_min_ps(v_zero, v);
        // SAFETY: Caller enables AVX2 and FMA.
        let mut neg = _mm256_sub_ps(unsafe { exp_ps_avx2(vc) }, v_one);
        neg = _mm256_blendv_ps(neg, v_neg_one, _mm256_cmp_ps(v, v_lo, _CMP_LT_OQ));
        let res = _mm256_blendv_ps(neg, v, _mm256_cmp_ps(v, v_zero, _CMP_GE_OQ));
        // SAFETY: `i + 8 <= len`.
        unsafe { _mm256_storeu_ps(x.as_mut_ptr().add(i), res) };
        i += 8;
    }
    while i < len {
        x[i] = elu_scalar(x[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn elu_inplace_neon(x: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = x.len();
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let v_zero = vdupq_n_f32(0.0);
        let v_one = vdupq_n_f32(1.0);
        let v_neg_one = vdupq_n_f32(-1.0);
        let v_lo = vdupq_n_f32(-87.5);

        let mut i = 0usize;
        while i + 4 <= len {
            let v = vld1q_f32(x.as_ptr().add(i));
            let vc = vminq_f32(v, v_zero);
            let mut neg = vsubq_f32(exp_ps_neon(vc), v_one);
            neg = vbslq_f32(vcltq_f32(v, v_lo), v_neg_one, neg);
            let res = vbslq_f32(vcgeq_f32(v, v_zero), v, neg);
            vst1q_f32(x.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < len {
            x[i] = elu_scalar(x[i]);
            i += 1;
        }
    }
}

/// Fast SIMD in-place ELU: `x >= 0 ? x : exp(x) - 1.0`.
pub fn elu_inplace(x: &mut [f32]) {
    let _op = crate::op_profile::scope("elu_inplace", x.len(), 0, 0);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2 and FMA support.
        unsafe { elu_inplace_avx2(x) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { elu_inplace_neon(x) };
        return;
    }

    #[allow(unreachable_code)]
    elu_inplace_plain(x);
}

// ============================================================================
// Exact GELU (Abramowitz & Stegun 7.1.26 erf approximation, |err| < 1.5e-7)
// ============================================================================

const ERF_P: f32 = 0.327_591_1;
const ERF_A1: f32 = 0.254_829_6;
const ERF_A2: f32 = -0.284_496_72;
const ERF_A3: f32 = 1.421_413_8;
const ERF_A4: f32 = -1.453_152_1;
const ERF_A5: f32 = 1.061_405_4;

#[inline]
fn erfc_abs_poly(ax: f32) -> f32 {
    let t = 1.0 / (1.0 + ERF_P * ax);
    let poly = ((((ERF_A5 * t + ERF_A4) * t + ERF_A3) * t + ERF_A2) * t + ERF_A1) * t;
    let e = (-ax * ax).exp();
    poly * e
}

#[inline]
fn gelu_erf_scalar(x: f32) -> f32 {
    if x == f32::NEG_INFINITY {
        return 0.0;
    }
    let u = x * std::f32::consts::FRAC_1_SQRT_2;
    let half_tail = 0.5 * erfc_abs_poly(u.abs());
    // Compute `0.5 * (1 + erf(u))` without cancellation for negative `x`.
    if x >= 0.0 {
        x * (1.0 - half_tail)
    } else {
        x * half_tail
    }
}

/// Plain scalar in-place exact GELU: `0.5 * x * (1.0 + erf(x / sqrt(2)))`.
///
/// Uses the Abramowitz & Stegun 7.1.26 rational approximation for `erf`
/// (maximum error `< 1.5e-7`).
pub fn gelu_erf_inplace_plain(x: &mut [f32]) {
    for v in x.iter_mut() {
        *v = gelu_erf_scalar(*v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn gelu_erf_inplace_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = x.len();
    let v_inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let v_half = _mm256_set1_ps(0.5);
    let v_one = _mm256_set1_ps(1.0);
    let v_zero = _mm256_setzero_ps();
    let v_neg_inf = _mm256_set1_ps(f32::NEG_INFINITY);
    let v_p = _mm256_set1_ps(ERF_P);
    let v_a1 = _mm256_set1_ps(ERF_A1);
    let v_a2 = _mm256_set1_ps(ERF_A2);
    let v_a3 = _mm256_set1_ps(ERF_A3);
    let v_a4 = _mm256_set1_ps(ERF_A4);
    let v_a5 = _mm256_set1_ps(ERF_A5);

    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len`.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        let u = _mm256_mul_ps(v, v_inv_sqrt2);
        let au = _mm256_and_ps(u, v_abs_mask);
        let t = _mm256_div_ps(v_one, _mm256_fmadd_ps(v_p, au, v_one));

        let mut poly = _mm256_fmadd_ps(v_a5, t, v_a4);
        poly = _mm256_fmadd_ps(poly, t, v_a3);
        poly = _mm256_fmadd_ps(poly, t, v_a2);
        poly = _mm256_fmadd_ps(poly, t, v_a1);
        poly = _mm256_mul_ps(poly, t);

        let neg_u2 = _mm256_sub_ps(v_zero, _mm256_mul_ps(u, u));
        // SAFETY: Caller enables AVX2 and FMA.
        let e = unsafe { exp_ps_avx2(neg_u2) };
        let half_tail = _mm256_mul_ps(v_half, _mm256_mul_ps(poly, e));
        let pos_factor = _mm256_sub_ps(v_one, half_tail);
        let factor = _mm256_blendv_ps(pos_factor, half_tail, v);
        let is_neg_inf = _mm256_cmp_ps(v, v_neg_inf, _CMP_EQ_OQ);
        let res = _mm256_blendv_ps(_mm256_mul_ps(v, factor), v_zero, is_neg_inf);
        // SAFETY: `i + 8 <= len`.
        unsafe { _mm256_storeu_ps(x.as_mut_ptr().add(i), res) };
        i += 8;
    }
    while i < len {
        x[i] = gelu_erf_scalar(x[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64.
unsafe fn gelu_erf_inplace_neon(x: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = x.len();
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let v_inv_sqrt2 = vdupq_n_f32(std::f32::consts::FRAC_1_SQRT_2);
        let v_half = vdupq_n_f32(0.5);
        let v_one = vdupq_n_f32(1.0);
        let v_zero = vdupq_n_f32(0.0);
        let v_neg_inf = vdupq_n_f32(f32::NEG_INFINITY);
        let v_p = vdupq_n_f32(ERF_P);
        let v_a1 = vdupq_n_f32(ERF_A1);
        let v_a2 = vdupq_n_f32(ERF_A2);
        let v_a3 = vdupq_n_f32(ERF_A3);
        let v_a4 = vdupq_n_f32(ERF_A4);
        let v_a5 = vdupq_n_f32(ERF_A5);

        let mut i = 0usize;
        while i + 4 <= len {
            let v = vld1q_f32(x.as_ptr().add(i));
            let u = vmulq_f32(v, v_inv_sqrt2);
            let au = vabsq_f32(u);
            let t = vdivq_f32(v_one, vfmaq_f32(v_one, v_p, au));

            let mut poly = vfmaq_f32(v_a4, v_a5, t);
            poly = vfmaq_f32(v_a3, poly, t);
            poly = vfmaq_f32(v_a2, poly, t);
            poly = vfmaq_f32(v_a1, poly, t);
            poly = vmulq_f32(poly, t);

            let neg_u2 = vnegq_f32(vmulq_f32(u, u));
            let e = exp_ps_neon(neg_u2);
            let half_tail = vmulq_f32(v_half, vmulq_f32(poly, e));
            let pos_factor = vsubq_f32(v_one, half_tail);
            let factor = vbslq_f32(vcltq_f32(v, v_zero), half_tail, pos_factor);
            let res = vbslq_f32(vceqq_f32(v, v_neg_inf), v_zero, vmulq_f32(v, factor));
            vst1q_f32(x.as_mut_ptr().add(i), res);
            i += 4;
        }
        while i < len {
            x[i] = gelu_erf_scalar(x[i]);
            i += 1;
        }
    }
}

/// Fast SIMD in-place exact GELU: `0.5 * x * (1.0 + erf(x / sqrt(2)))`.
pub fn gelu_erf_inplace(x: &mut [f32]) {
    let _op = crate::op_profile::scope("gelu_erf_inplace", x.len(), 0, 0);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2 and FMA support.
        unsafe { gelu_erf_inplace_avx2(x) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { gelu_erf_inplace_neon(x) };
        return;
    }

    #[allow(unreachable_code)]
    gelu_erf_inplace_plain(x);
}

// ============================================================================
// RoPE table fill (range append) and Normal (interleaved-pair) RoPE
// ============================================================================

/// Fill RoPE cosine and sine tables for positions `pos0..pos0 + n_pos` into
/// preallocated slices of length at least `n_pos * head_dim`.
///
/// The first `head_dim / 2` entries of each row hold `cos(pos * inv_freq[p])`
/// and `sin(pos * inv_freq[p])`, mirrored into the second half so the same
/// tables work for both interleaved-pair (`Normal`) and split-half (`Neox`)
/// RoPE.
pub fn fill_rope_tables_range(
    theta: f32,
    head_dim: usize,
    pos0: usize,
    n_pos: usize,
    cos_out: &mut [f32],
    sin_out: &mut [f32],
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    let total = n_pos
        .checked_mul(head_dim)
        .expect("fill_rope_tables_range size overflow");
    assert!(cos_out.len() >= total, "cos_out buffer too short");
    assert!(sin_out.len() >= total, "sin_out buffer too short");
    if n_pos == 0 || head_dim == 0 {
        return;
    }
    let half = head_dim / 2;
    let mut inv_freq = vec![0.0f32; half];
    for p in 0..half {
        let e = (2 * p) as f32 / (head_dim as f32);
        let denom = f64::from(theta).powf(f64::from(e)) as f32;
        inv_freq[p] = 1.0 / denom;
    }
    for t in 0..n_pos {
        let pos = (pos0 + t) as f32;
        let c = &mut cos_out[t * head_dim..(t + 1) * head_dim];
        let s = &mut sin_out[t * head_dim..(t + 1) * head_dim];
        for p in 0..half {
            let angle = f64::from(pos * inv_freq[p]);
            let cv = angle.cos() as f32;
            let sv = angle.sin() as f32;
            c[p] = cv;
            c[p + half] = cv;
            s[p] = sv;
            s[p + half] = sv;
        }
    }
}

/// Plain scalar interleaved-pair RoPE (`ROPE_TYPE_NORMAL`) applied in place to
/// `x[n_tokens, n_heads, head_dim]` using `cos`/`sin` tables of shape
/// `[n_tokens, head_dim]` (offset by the caller for `pos_offset`).
pub fn apply_rope_normal_inplace_plain(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    let x_needed = n_tokens
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .expect("apply_rope_normal_inplace_plain x overflow");
    let t_needed = n_tokens
        .checked_mul(head_dim)
        .expect("apply_rope_normal_inplace_plain table overflow");
    assert!(x.len() >= x_needed, "x buffer too short");
    assert!(cos.len() >= t_needed, "cos buffer too short");
    assert!(sin.len() >= t_needed, "sin buffer too short");

    let half = head_dim / 2;
    for t in 0..n_tokens {
        let ct = &cos[t * head_dim..(t + 1) * head_dim];
        let st = &sin[t * head_dim..(t + 1) * head_dim];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            let row = &mut x[base..base + head_dim];
            for p in 0..half {
                let x0 = row[2 * p];
                let x1 = row[2 * p + 1];
                let c = ct[p];
                let s = st[p];
                row[2 * p] = x0 * c - x1 * s;
                row[2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and validates slice bounds for `[n_tokens, n_heads, head_dim]`
// and `[n_tokens, head_dim]`, with even `head_dim`.
unsafe fn apply_rope_normal_inplace_avx2(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    use std::arch::x86_64::*;
    let half = head_dim / 2;
    for t in 0..n_tokens {
        // SAFETY: Caller validated `cos` and `sin` cover `n_tokens * head_dim`.
        let ct = unsafe { cos.as_ptr().add(t * head_dim) };
        // SAFETY: Caller validated `cos` and `sin` cover `n_tokens * head_dim`.
        let st = unsafe { sin.as_ptr().add(t * head_dim) };
        for h in 0..n_heads {
            // SAFETY: Caller validated `x` covers `n_tokens * n_heads * head_dim`.
            let row = unsafe { x.as_mut_ptr().add((t * n_heads + h) * head_dim) };
            let mut p = 0usize;
            while p + 4 <= half {
                // SAFETY: `p + 4 <= half` implies `2 * p + 8 <= head_dim` and `p + 4 <= half`.
                let c4 = unsafe { _mm_loadu_ps(ct.add(p)) };
                // SAFETY: `p + 4 <= half`.
                let s4 = unsafe { _mm_loadu_ps(st.add(p)) };
                let c_lo = _mm_unpacklo_ps(c4, c4);
                let c_hi = _mm_unpackhi_ps(c4, c4);
                let s_lo = _mm_unpacklo_ps(s4, s4);
                let s_hi = _mm_unpackhi_ps(s4, s4);
                let cv = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(c_lo), c_hi);
                let sv = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(s_lo), s_hi);

                // SAFETY: `2 * p + 8 <= head_dim`.
                let v = unsafe { _mm256_loadu_ps(row.add(2 * p)) };
                let v_swap = _mm256_permute_ps::<0b10_11_00_01>(v);
                // Even lanes: x0*c - x1*s; odd lanes: x1*c + x0*s.
                let out = _mm256_fmaddsub_ps(v, cv, _mm256_mul_ps(v_swap, sv));
                // SAFETY: `2 * p + 8 <= head_dim`.
                unsafe { _mm256_storeu_ps(row.add(2 * p), out) };
                p += 4;
            }
            while p < half {
                // SAFETY: `p < half` implies `2 * p + 1 < head_dim`.
                let x0 = unsafe { *row.add(2 * p) };
                // SAFETY: `2 * p + 1 < head_dim`.
                let x1 = unsafe { *row.add(2 * p + 1) };
                // SAFETY: `p < half`.
                let c = unsafe { *ct.add(p) };
                // SAFETY: `p < half`.
                let s = unsafe { *st.add(p) };
                // SAFETY: `2 * p + 1 < head_dim`.
                unsafe {
                    *row.add(2 * p) = x0 * c - x1 * s;
                    *row.add(2 * p + 1) = x0 * s + x1 * c;
                }
                p += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64; caller validates slice bounds and even `head_dim`.
unsafe fn apply_rope_normal_inplace_neon(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    use std::arch::aarch64::*;
    let half = head_dim / 2;
    // SAFETY: Baseline aarch64 NEON with caller-validated slice bounds.
    unsafe {
        for t in 0..n_tokens {
            let ct = cos.as_ptr().add(t * head_dim);
            let st = sin.as_ptr().add(t * head_dim);
            for h in 0..n_heads {
                let row = x.as_mut_ptr().add((t * n_heads + h) * head_dim);
                let mut p = 0usize;
                while p + 4 <= half {
                    let c = vld1q_f32(ct.add(p));
                    let s = vld1q_f32(st.add(p));
                    let pair = vld2q_f32(row.add(2 * p));
                    let y0 = vfmsq_f32(vmulq_f32(pair.0, c), pair.1, s);
                    let y1 = vfmaq_f32(vmulq_f32(pair.1, c), pair.0, s);
                    vst2q_f32(row.add(2 * p), float32x4x2_t(y0, y1));
                    p += 4;
                }
                while p < half {
                    let x0 = *row.add(2 * p);
                    let x1 = *row.add(2 * p + 1);
                    let c = *ct.add(p);
                    let s = *st.add(p);
                    *row.add(2 * p) = x0 * c - x1 * s;
                    *row.add(2 * p + 1) = x0 * s + x1 * c;
                    p += 1;
                }
            }
        }
    }
}

/// Fast SIMD interleaved-pair RoPE (`ROPE_TYPE_NORMAL`) applied in place to
/// `x[n_tokens, n_heads, head_dim]` using `cos`/`sin` tables of shape
/// `[n_tokens, head_dim]` (offset by the caller for `pos_offset`).
pub fn apply_rope_normal_inplace(
    x: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
) {
    assert_eq!(head_dim % 2, 0, "head_dim must be even");
    let x_needed = n_tokens
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .expect("apply_rope_normal_inplace x overflow");
    let t_needed = n_tokens
        .checked_mul(head_dim)
        .expect("apply_rope_normal_inplace table overflow");
    assert!(x.len() >= x_needed, "x buffer too short");
    assert!(cos.len() >= t_needed, "cos buffer too short");
    assert!(sin.len() >= t_needed, "sin buffer too short");

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: Runtime check verified AVX2+FMA and slice bounds were validated above.
        unsafe { apply_rope_normal_inplace_avx2(x, cos, sin, n_tokens, n_heads, head_dim) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and slice bounds were validated above.
        unsafe { apply_rope_normal_inplace_neon(x, cos, sin, n_tokens, n_heads, head_dim) };
        return;
    }

    #[allow(unreachable_code)]
    apply_rope_normal_inplace_plain(x, cos, sin, n_tokens, n_heads, head_dim);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_inputs() -> Vec<f32> {
        let mut v = vec![
            -100.0, -88.0, -87.5, -50.0, -10.0, -5.0, -2.5, -1.0, -0.5, -1e-4, -0.0, 0.0, 1e-4,
            0.5, 1.0, 2.5, 5.0, 10.0, 50.0, 100.0,
        ];
        for i in 0..237 {
            let t = (i as f32 - 118.0) * 0.13;
            v.push(t);
        }
        v
    }

    #[test]
    fn elu_fast_matches_plain() {
        for len in [0, 1, 3, 4, 7, 8, 9, 15, 16, 33, 257] {
            let src = test_inputs();
            let input: Vec<f32> = src.into_iter().take(len).collect();
            let mut a = input.clone();
            let mut b = input;
            elu_inplace_plain(&mut a);
            elu_inplace(&mut b);
            for (i, (&p, &f)) in a.iter().zip(b.iter()).enumerate() {
                let diff = (p - f).abs();
                let tol = 1e-5 * p.abs().max(1.0);
                assert!(diff <= tol, "elu len={len} i={i}: plain={p} fast={f}");
            }
        }
    }

    #[test]
    fn gelu_erf_fast_matches_plain() {
        for len in [0, 1, 3, 4, 7, 8, 9, 15, 16, 33, 257] {
            let src = test_inputs();
            let input: Vec<f32> = src.into_iter().take(len).collect();
            let mut a = input.clone();
            let mut b = input;
            gelu_erf_inplace_plain(&mut a);
            gelu_erf_inplace(&mut b);
            for (i, (&p, &f)) in a.iter().zip(b.iter()).enumerate() {
                let diff = (p - f).abs();
                let tol = 1e-5 * p.abs().max(1.0);
                assert!(diff <= tol, "gelu_erf len={len} i={i}: plain={p} fast={f}");
            }
        }
    }

    #[test]
    fn gelu_erf_handles_neg_infinity_and_specials() {
        let input = vec![
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
            -0.0,
            0.0,
            -100.0,
            1.0,
            -1.0,
            f32::NEG_INFINITY,
            f32::NAN,
            2.5,
        ];
        let mut plain = input.clone();
        let mut fast = input;
        gelu_erf_inplace_plain(&mut plain);
        gelu_erf_inplace(&mut fast);

        for (i, (&p, &f)) in plain.iter().zip(fast.iter()).enumerate() {
            if p.is_nan() {
                assert!(f.is_nan(), "i={i}: expected NaN, got {f}");
            } else if p.is_infinite() {
                assert_eq!(p, f, "i={i}: inf mismatch");
            } else {
                assert!((p - f).abs() <= 1e-5, "i={i}: plain={p} fast={f}");
            }
        }
        assert_eq!(plain[0], 0.0);
        assert_eq!(fast[0], 0.0);
        assert_eq!(plain[8], 0.0);
        assert_eq!(fast[8], 0.0);
        assert_eq!(fast[1], f32::INFINITY);
        assert!(fast[2].is_nan());
    }

    #[test]
    fn rope_normal_fast_matches_plain() {
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        for head_dim in [2, 4, 6, 8, 10, 16, 22, 64] {
            let n_tokens = 7;
            let n_heads = 3;
            cos.resize(n_tokens * head_dim, 0.0);
            sin.resize(n_tokens * head_dim, 0.0);
            fill_rope_tables_range(10_000.0, head_dim, 13, n_tokens, &mut cos, &mut sin);
            let data: Vec<f32> = (0..n_tokens * n_heads * head_dim)
                .map(|i| ((i * 37 + 11) as f32).sin() * 2.0)
                .collect();
            let mut a = data.clone();
            let mut b = data;
            apply_rope_normal_inplace_plain(&mut a, &cos, &sin, n_tokens, n_heads, head_dim);
            apply_rope_normal_inplace(&mut b, &cos, &sin, n_tokens, n_heads, head_dim);
            for (i, (&p, &f)) in a.iter().zip(b.iter()).enumerate() {
                assert!(
                    (p - f).abs() <= 1e-5,
                    "rope_normal dim={head_dim} i={i}: plain={p} fast={f}"
                );
            }
        }
    }
}
