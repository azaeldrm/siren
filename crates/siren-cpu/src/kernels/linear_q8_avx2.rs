use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

use super::hsum256_ps;
use super::linear_q8::{q8_dot_block_cvtepi8, read_q8_scale_lut};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and bounds-checks `x_scales`, `x_qs`, `w_ptr`, `bias`, and `out_ptr` for `[n_start..n_end, k]`.
pub(super) unsafe fn linear_q8_0_avx2_gemv_4rows(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    lut: *const f32,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;

    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
        let w2 = unsafe { w1.add(row_bytes) };
        let w3 = unsafe { w2.add(row_bytes) };

        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();

        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            let p0 = unsafe { w0.add(boff) };
            let p1 = unsafe { w1.add(boff) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            let p2 = unsafe { w2.add(boff) };
            let p3 = unsafe { w3.add(boff) };

            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            let xp = unsafe { x_qs.add(xoff) };
            let x_lo = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
            let x_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
            let dx = unsafe { *x_scales.add(b) };

            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let d0 = unsafe { read_q8_scale_lut(p0, lut) } * dx;
            let d1 = unsafe { read_q8_scale_lut(p1, lut) } * dx;
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let d2 = unsafe { read_q8_scale_lut(p2, lut) } * dx;
            let d3 = unsafe { read_q8_scale_lut(p3, lut) } * dx;

            let w0_lo =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
            let w0_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
            let w1_lo =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
            let w1_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };
            let w2_lo =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(2).cast::<__m128i>())) };
            let w2_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p2.add(18).cast::<__m128i>())) };
            let w3_lo =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(2).cast::<__m128i>())) };
            let w3_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p3.add(18).cast::<__m128i>())) };

            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, x_lo, x_hi) };
            let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, x_lo, x_hi) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let s2 = unsafe { q8_dot_block_cvtepi8(w2_lo, w2_hi, x_lo, x_hi) };
            let s3 = unsafe { q8_dot_block_cvtepi8(w3_lo, w3_hi, x_lo, x_hi) };

            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(d0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1), _mm256_set1_ps(d1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s2), _mm256_set1_ps(d2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s3), _mm256_set1_ps(d3), acc3);

            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }

        // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
        let mut y0 = unsafe { hsum256_ps(acc0) };
        let mut y1 = unsafe { hsum256_ps(acc1) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
        let mut y2 = unsafe { hsum256_ps(acc2) };
        let mut y3 = unsafe { hsum256_ps(acc3) };
        if let Some(bp) = bias {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            y0 += unsafe { *bp.add(ni) };
            y1 += unsafe { *bp.add(ni + 1) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            y2 += unsafe { *bp.add(ni + 2) };
            y3 += unsafe { *bp.add(ni + 3) };
        }
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
        unsafe {
            *out_ptr.add(ni) = y0;
            *out_ptr.add(ni + 1) = y1;
            *out_ptr.add(ni + 2) = y2;
            *out_ptr.add(ni + 3) = y3;
        }
        ni += 4;
    }

    while ni < n_end {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let mut acc0 = _mm256_setzero_ps();
        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            let p0 = unsafe { w0.add(boff) };
            let xp = unsafe { x_qs.add(xoff) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let x_lo = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
            let x_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
            let dx = unsafe { *x_scales.add(b) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
            let d0 = unsafe { read_q8_scale_lut(p0, lut) } * dx;
            let w0_lo =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
            let w0_hi =
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
                unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
            let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, x_lo, x_hi) };
            acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0), _mm256_set1_ps(d0), acc0);
            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }
        // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemv_4rows` preconditions.
        let mut y0 = unsafe { hsum256_ps(acc0) };
        if let Some(bp) = bias {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
            y0 += unsafe { *bp.add(ni) };
        }
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemv_4rows`.
        unsafe { *out_ptr.add(ni) = y0 };
        ni += 1;
    }
}

/// 4 activation rows x 2 output rows tiled AVX2+FMA Q8_0 GEMM kernel with
/// L1/L2 `f16` LUT scale decoding. Keeps 8 YMM accumulators for low register
/// pressure and minimal spills on Zen 3; exact for all `i8` values including `-128`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and bounds-checks activation, weight, bias, and output buffers for `[m, k]` and `[n_start..n_end, k]`.
pub(super) unsafe fn linear_q8_0_avx2_gemm_tile(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    lut: *const f32,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;

    let mut ni = n0;
    while ni + 2 <= n_end {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let w1 = unsafe { w0.add(row_bytes) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let x0_base = unsafe { x_qs.add(mi * k) };
            let x1_base = unsafe { x0_base.add(k) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let x2_base = unsafe { x1_base.add(k) };
            let x3_base = unsafe { x2_base.add(k) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let s0_base = unsafe { x_scales.add(mi * nb) };
            let s1_base = unsafe { s0_base.add(nb) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let s2_base = unsafe { s1_base.add(nb) };
            let s3_base = unsafe { s2_base.add(nb) };

            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                let p0 = unsafe { w0.add(boff) };
                let p1 = unsafe { w1.add(boff) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let dw1 = unsafe { read_q8_scale_lut(p1, lut) };
                let w0_lo =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let w1_lo =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
                let w1_hi =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };

                macro_rules! step_row {
                    ($xb:ident, $sb:ident, $acc0:ident, $acc1:ident) => {{
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                        let xp = unsafe { $xb.add(xoff) };
                        let xl =
                            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                            unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                        let xh = unsafe {
                            _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>()))
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                        let dx = unsafe { *$sb.add(b) };
                        let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                        // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                        let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, xl, xh) };
                        $acc0 = _mm256_fmadd_ps(
                            _mm256_set1_ps(dw0 * dx),
                            _mm256_cvtepi32_ps(s0),
                            $acc0,
                        );
                        $acc1 = _mm256_fmadd_ps(
                            _mm256_set1_ps(dw1 * dx),
                            _mm256_cvtepi32_ps(s1),
                            $acc1,
                        );
                    }};
                }
                step_row!(x0_base, s0_base, a00, a01);
                step_row!(x1_base, s1_base, a10, a11);
                step_row!(x2_base, s2_base, a20, a21);
                step_row!(x3_base, s3_base, a30, a31);

                if boff + 256 < row_bytes {
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                    unsafe {
                        _mm_prefetch::<_MM_HINT_T0>(p0.add(256).cast::<i8>());
                        _mm_prefetch::<_MM_HINT_T0>(p1.add(256).cast::<i8>());
                    }
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            unsafe {
                let o0 = out_ptr.add(mi * n + ni);
                *o0 = hsum256_ps(a00) + b0;
                *o0.add(1) = hsum256_ps(a01) + b1;
                let o1 = o0.add(n);
                *o1 = hsum256_ps(a10) + b0;
                *o1.add(1) = hsum256_ps(a11) + b1;
                let o2 = o1.add(n);
                *o2 = hsum256_ps(a20) + b0;
                *o2.add(1) = hsum256_ps(a21) + b1;
                let o3 = o2.add(n);
                *o3 = hsum256_ps(a30) + b0;
                *o3.add(1) = hsum256_ps(a31) + b1;
            }
            mi += 4;
        }

        while mi < m {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut boff = 0usize;
            let mut xoff = 0usize;
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let xb = unsafe { x_qs.add(mi * k) };
            let sb = unsafe { x_scales.add(mi * nb) };
            for b in 0..nb {
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                let p0 = unsafe { w0.add(boff) };
                let p1 = unsafe { w1.add(boff) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let dw1 = unsafe { read_q8_scale_lut(p1, lut) };
                let w0_lo =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let w1_lo =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(2).cast::<__m128i>())) };
                let w1_hi =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p1.add(18).cast::<__m128i>())) };
                let xp = unsafe { xb.add(xoff) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let xl = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                let xh =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
                let dx0 = unsafe { *sb.add(b) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                let s1 = unsafe { q8_dot_block_cvtepi8(w1_lo, w1_hi, xl, xh) };
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx0), _mm256_cvtepi32_ps(s0), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(dw1 * dx0), _mm256_cvtepi32_ps(s1), a1);
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            unsafe {
                *out_ptr.add(mi * n + ni) = hsum256_ps(a0) + b0;
                *out_ptr.add(mi * n + ni + 1) = hsum256_ps(a1) + b1;
            }
            mi += 1;
        }

        ni += 2;
    }

    if ni < n_end {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let mut mi = 0usize;
        while mi < m {
            let mut a0 = _mm256_setzero_ps();
            let mut boff = 0usize;
            let mut xoff = 0usize;
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
            let xb = unsafe { x_qs.add(mi * k) };
            let sb = unsafe { x_scales.add(mi * nb) };
            for b in 0..nb {
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_q8_0_avx2_gemm_tile`.
                let p0 = unsafe { w0.add(boff) };
                let dw0 = unsafe { read_q8_scale_lut(p0, lut) };
                let w0_lo =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(2).cast::<__m128i>())) };
                let w0_hi =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(p0.add(18).cast::<__m128i>())) };
                let xp = unsafe { xb.add(xoff) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let xl = unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.cast::<__m128i>())) };
                let xh =
                    // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                    unsafe { _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16).cast::<__m128i>())) };
                let dx0 = unsafe { *sb.add(b) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
                let s0 = unsafe { q8_dot_block_cvtepi8(w0_lo, w0_hi, xl, xh) };
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(dw0 * dx0), _mm256_cvtepi32_ps(s0), a0);
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_q8_0_avx2_gemm_tile` preconditions.
            unsafe { *out_ptr.add(mi * n + ni) = hsum256_ps(a0) + b0 };
            mi += 1;
        }
    }
}
