/// Fast degree-5 minimax approximation of `exp(x)` on `[-88.0, 88.0]` for AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
pub(super) unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let xc = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
        _mm256_set1_ps(88.0),
    );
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
    _mm256_mul_ps(p, pow2n)
}

/// Fast degree-5 minimax approximation of `exp(x)` on `[-88.0, 88.0]` for NEON.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64.
pub(super) unsafe fn exp_ps_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics below are baseline aarch64 NEON register operations.
    unsafe {
        let xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0)), vdupq_n_f32(88.0));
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
        vmulq_f32(p, pow2n)
    }
}

/// Fast `sin(x)` for AVX2+FMA using Cephes-style `pi/2` Cody-Waite reduction.
/// Accurate to `< 1e-6` for `|x| <= 1024.0`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
pub(super) unsafe fn sin_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let inv_pi2 = _mm256_set1_ps(std::f32::consts::FRAC_2_PI);
    let dp1 = _mm256_set1_ps(1.570_312_5);
    let dp2 = _mm256_set1_ps(4.837_513e-4);
    let dp3 = _mm256_set1_ps(7.549_789_4e-8);

    let y = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        x, inv_pi2,
    ));
    let mut r = _mm256_fnmadd_ps(y, dp1, x);
    r = _mm256_fnmadd_ps(y, dp2, r);
    r = _mm256_fnmadd_ps(y, dp3, r);
    let r2 = _mm256_mul_ps(r, r);

    // sin(r) ≈ r * (1 - r^2/6 + r^4/120 - r^6/5040)
    let mut s = _mm256_fmadd_ps(
        _mm256_set1_ps(-1.951_529_6e-4),
        r2,
        _mm256_set1_ps(8.332_161e-3),
    );
    s = _mm256_fmadd_ps(s, r2, _mm256_set1_ps(-0.166_666_55));
    s = _mm256_fmadd_ps(_mm256_mul_ps(s, r2), r, r);

    // cos(r) ≈ 1 - r^2/2 + r^4/24 - r^6/720
    let mut c = _mm256_fmadd_ps(
        _mm256_set1_ps(2.443_315_7e-5),
        r2,
        _mm256_set1_ps(-1.388_731_6e-3),
    );
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(4.166_664_6e-2));
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(-0.5));
    c = _mm256_fmadd_ps(c, r2, _mm256_set1_ps(1.0));

    let j = _mm256_cvtps_epi32(y);
    let use_cos = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_and_si256(j, _mm256_set1_epi32(1)),
        _mm256_set1_epi32(1),
    ));
    let val = _mm256_blendv_ps(s, c, use_cos);
    let sign_bit = _mm256_castsi256_ps(_mm256_slli_epi32::<30>(_mm256_and_si256(
        j,
        _mm256_set1_epi32(2),
    )));
    _mm256_xor_ps(val, sign_bit)
}

/// Fast `sin(x)` for NEON using Cephes-style `pi/2` Cody-Waite reduction.
/// Accurate to `< 1e-6` for `|x| <= 1024.0`.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64.
pub(super) unsafe fn sin_ps_neon(
    x: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics below are baseline aarch64 NEON register operations.
    unsafe {
        let inv_pi2 = vdupq_n_f32(std::f32::consts::FRAC_2_PI);
        let dp1 = vdupq_n_f32(1.570_312_5);
        let dp2 = vdupq_n_f32(4.837_513e-4);
        let dp3 = vdupq_n_f32(7.549_789_4e-8);

        let y = vrndnq_f32(vmulq_f32(x, inv_pi2));
        let mut r = vfmsq_f32(x, y, dp1);
        r = vfmsq_f32(r, y, dp2);
        r = vfmsq_f32(r, y, dp3);
        let r2 = vmulq_f32(r, r);

        let mut s = vfmaq_f32(vdupq_n_f32(8.332_161e-3), r2, vdupq_n_f32(-1.951_529_6e-4));
        s = vfmaq_f32(vdupq_n_f32(-0.166_666_55), s, r2);
        s = vfmaq_f32(r, vmulq_f32(s, r2), r);

        let mut c = vfmaq_f32(
            vdupq_n_f32(-1.388_731_6e-3),
            r2,
            vdupq_n_f32(2.443_315_7e-5),
        );
        c = vfmaq_f32(vdupq_n_f32(4.166_664_6e-2), c, r2);
        c = vfmaq_f32(vdupq_n_f32(-0.5), c, r2);
        c = vfmaq_f32(vdupq_n_f32(1.0), c, r2);

        let j = vcvtq_s32_f32(y);
        let use_cos = vtstq_s32(j, vdupq_n_s32(1));
        let val = vbslq_f32(use_cos, c, s);
        let sign_bit = vreinterpretq_u32_s32(vshlq_n_s32::<30>(vandq_s32(j, vdupq_n_s32(2))));
        vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(val), sign_bit))
    }
}
