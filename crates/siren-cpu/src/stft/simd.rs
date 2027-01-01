#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(super) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees `a.len() == b.len()`.
pub(super) unsafe fn dot2_f32_avx2(frame: &[f32], cos_row: &[f32], sin_row: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;
    let len = frame.len();
    let mut acc_re = _mm256_setzero_ps();
    let mut acc_im = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= len {
        // SAFETY: `i + 8 <= len` for all three slices.
        let v = unsafe { _mm256_loadu_ps(frame.as_ptr().add(i)) };
        // SAFETY: `i + 8 <= len`.
        let c = unsafe { _mm256_loadu_ps(cos_row.as_ptr().add(i)) };
        // SAFETY: `i + 8 <= len`.
        let s = unsafe { _mm256_loadu_ps(sin_row.as_ptr().add(i)) };
        acc_re = _mm256_fmadd_ps(v, c, acc_re);
        acc_im = _mm256_fmadd_ps(v, s, acc_im);
        i += 8;
    }
    let hi_re = _mm256_extractf128_ps(acc_re, 1);
    let lo_re = _mm256_castps256_ps128(acc_re);
    let sum_re = _mm_add_ps(lo_re, hi_re);
    let shuf_re = _mm_movehdup_ps(sum_re);
    let sums_re = _mm_add_ps(sum_re, shuf_re);
    let mut re = _mm_cvtss_f32(_mm_add_ss(sums_re, _mm_movehl_ps(sums_re, sums_re)));

    let hi_im = _mm256_extractf128_ps(acc_im, 1);
    let lo_im = _mm256_castps256_ps128(acc_im);
    let sum_im = _mm_add_ps(lo_im, hi_im);
    let shuf_im = _mm_movehdup_ps(sum_im);
    let sums_im = _mm_add_ps(sum_im, shuf_im);
    let mut im = _mm_cvtss_f32(_mm_add_ss(sums_im, _mm_movehl_ps(sums_im, sums_im)));

    while i < len {
        let v = frame[i];
        re += v * cos_row[i];
        im += v * sin_row[i];
        i += 1;
    }
    (re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all slice lengths match.
pub(super) unsafe fn idft_row_avx2(
    re: &[f32],
    im: &[f32],
    cos_row: &[f32],
    sin_row: &[f32],
) -> f32 {
    use std::arch::x86_64::*;
    let len = re.len();
    let mut acc = _mm256_setzero_ps();
    let mut k = 0usize;
    while k + 8 <= len {
        // SAFETY: `k + 8 <= len` for all four slices.
        let r = unsafe { _mm256_loadu_ps(re.as_ptr().add(k)) };
        // SAFETY: `k + 8 <= len`.
        let m = unsafe { _mm256_loadu_ps(im.as_ptr().add(k)) };
        // SAFETY: `k + 8 <= len`.
        let c = unsafe { _mm256_loadu_ps(cos_row.as_ptr().add(k)) };
        // SAFETY: `k + 8 <= len`.
        let s = unsafe { _mm256_loadu_ps(sin_row.as_ptr().add(k)) };
        acc = _mm256_fmadd_ps(r, c, acc);
        acc = _mm256_fnmadd_ps(m, s, acc);
        k += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let mut out = _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(sums, sums)));
    while k < len {
        out += re[k] * cos_row[k] - im[k] * sin_row[k];
        k += 1;
    }
    out
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slice lengths match.
pub(super) unsafe fn dot2_f32_neon(frame: &[f32], cos_row: &[f32], sin_row: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    let len = frame.len();
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let mut acc_re = unsafe { vdupq_n_f32(0.0) };
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let mut acc_im = unsafe { vdupq_n_f32(0.0) };
    let mut i = 0usize;
    while i + 4 <= len {
        // SAFETY: `i + 4 <= len` for all three slices.
        unsafe {
            let v = vld1q_f32(frame.as_ptr().add(i));
            let c = vld1q_f32(cos_row.as_ptr().add(i));
            let s = vld1q_f32(sin_row.as_ptr().add(i));
            acc_re = vfmaq_f32(acc_re, v, c);
            acc_im = vfmaq_f32(acc_im, v, s);
        }
        i += 4;
    }
    // SAFETY: Horizontal sum on baseline aarch64 NEON.
    let mut re = unsafe { vaddvq_f32(acc_re) };
    // SAFETY: Horizontal sum on baseline aarch64 NEON.
    let mut im = unsafe { vaddvq_f32(acc_im) };
    while i < len {
        let v = frame[i];
        re += v * cos_row[i];
        im += v * sin_row[i];
        i += 1;
    }
    (re, im)
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees all slice lengths match.
pub(super) unsafe fn idft_row_neon(
    re: &[f32],
    im: &[f32],
    cos_row: &[f32],
    sin_row: &[f32],
) -> f32 {
    use std::arch::aarch64::*;
    let len = re.len();
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let mut acc = unsafe { vdupq_n_f32(0.0) };
    let mut k = 0usize;
    while k + 4 <= len {
        // SAFETY: `k + 4 <= len` for all four slices.
        unsafe {
            let r = vld1q_f32(re.as_ptr().add(k));
            let m = vld1q_f32(im.as_ptr().add(k));
            let c = vld1q_f32(cos_row.as_ptr().add(k));
            let s = vld1q_f32(sin_row.as_ptr().add(k));
            acc = vfmaq_f32(acc, r, c);
            acc = vfmsq_f32(acc, m, s);
        }
        k += 4;
    }
    // SAFETY: Horizontal sum on baseline aarch64 NEON.
    let mut out = unsafe { vaddvq_f32(acc) };
    while k < len {
        out += re[k] * cos_row[k] - im[k] * sin_row[k];
        k += 1;
    }
    out
}
