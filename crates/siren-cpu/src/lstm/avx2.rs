// x86_64 AVX2 + FMA helpers
// ============================================================================

use super::sigmoid_f32;

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let t = _mm256_mul_ps(xc, log2e);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);

    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ni));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn sigmoid_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    // SAFETY: Caller enables AVX2+FMA.
    let e = unsafe { exp_ps_avx2(neg_x) };
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
unsafe fn tanh_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let sign = _mm256_and_ps(x, sign_mask);
    let ax = _mm256_and_ps(x, abs_mask);
    let neg_2a = _mm256_mul_ps(ax, _mm256_set1_ps(-2.0));
    // SAFETY: Caller enables AVX2+FMA.
    let e = unsafe { exp_ps_avx2(neg_2a) };
    let one = _mm256_set1_ps(1.0);
    let mag = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    _mm256_or_ps(mag, sign)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and sizes `h_state`, `c_state`, `out_row` to `[h]` and `gates` to `[4*h]`.
unsafe fn lstm_gates_update_avx2(
    h_state: *mut f32,
    c_state: *mut f32,
    gates: *const f32,
    out_row: *mut f32,
    h: usize,
) {
    use std::arch::x86_64::*;

    let mut j = 0usize;
    while j + 8 <= h {
        // SAFETY: `j + 8 <= h`, so all 4 gate slices and state/out buffers are in bounds.
        unsafe {
            let gi = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(j)));
            let gf = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(h + j)));
            let gg = tanh_ps_avx2(_mm256_loadu_ps(gates.add(2 * h + j)));
            let go = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(3 * h + j)));
            let c_prev = _mm256_loadu_ps(c_state.add(j));
            let c_new = _mm256_fmadd_ps(gi, gg, _mm256_mul_ps(gf, c_prev));
            let h_new = _mm256_mul_ps(go, tanh_ps_avx2(c_new));
            _mm256_storeu_ps(c_state.add(j), c_new);
            _mm256_storeu_ps(h_state.add(j), h_new);
            _mm256_storeu_ps(out_row.add(j), h_new);
        }
        j += 8;
    }

    while j < h {
        // SAFETY: `j < h`.
        unsafe {
            let gi = sigmoid_f32(*gates.add(j));
            let gf = sigmoid_f32(*gates.add(h + j));
            let gg = (*gates.add(2 * h + j)).tanh();
            let go = sigmoid_f32(*gates.add(3 * h + j));
            let c_new = gf * *c_state.add(j) + gi * gg;
            let h_new = go * c_new.tanh();
            *c_state.add(j) = c_new;
            *h_state.add(j) = h_new;
            *out_row.add(j) = h_new;
        }
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller enables AVX2+FMA+F16C and sizes `w_hh` to `[4*h, h]`, `h_state` to `[h]`, `x_proj_t` and `gates` to `[4*h]`.
pub(super) unsafe fn lstm_step_avx2_f16(
    w_hh: *const u16,
    h_state: *mut f32,
    c_state: *mut f32,
    x_proj_t: *const f32,
    gates: *mut f32,
    out_row: *mut f32,
    h: usize,
) {
    use siren_core::gguf::quant::f16_to_f32;
    use std::arch::x86_64::*;

    let gates_len = 4 * h;
    let mut g = 0usize;
    while g + 4 <= gates_len {
        // SAFETY: `g + 3 < 4 * h`.
        let w0 = unsafe { w_hh.add(g * h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w1 = unsafe { w0.add(h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w2 = unsafe { w1.add(h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w3 = unsafe { w2.add(h) };

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h` for `h_state` and all four F16 weight rows.
            unsafe {
                let vh = _mm256_loadu_ps(h_state.add(k));
                let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(k).cast::<__m128i>()));
                let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(k).cast::<__m128i>()));
                let vw2 = _mm256_cvtph_ps(_mm_loadu_si128(w2.add(k).cast::<__m128i>()));
                let vw3 = _mm256_cvtph_ps(_mm_loadu_si128(w3.add(k).cast::<__m128i>()));
                a0 = _mm256_fmadd_ps(vw0, vh, a0);
                a1 = _mm256_fmadd_ps(vw1, vh, a1);
                a2 = _mm256_fmadd_ps(vw2, vh, a2);
                a3 = _mm256_fmadd_ps(vw3, vh, a3);
            }
            k += 8;
        }

        // SAFETY: Caller enables AVX2.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(a0),
                hsum256_ps(a1),
                hsum256_ps(a2),
                hsum256_ps(a3),
            )
        };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                let hv = *h_state.add(k);
                s0 += f16_to_f32(*w0.add(k)) * hv;
                s1 += f16_to_f32(*w1.add(k)) * hv;
                s2 += f16_to_f32(*w2.add(k)) * hv;
                s3 += f16_to_f32(*w3.add(k)) * hv;
            }
            k += 1;
        }

        // SAFETY: `g + 3 < 4 * h`.
        unsafe {
            *gates.add(g) = *x_proj_t.add(g) + s0;
            *gates.add(g + 1) = *x_proj_t.add(g + 1) + s1;
            *gates.add(g + 2) = *x_proj_t.add(g + 2) + s2;
            *gates.add(g + 3) = *x_proj_t.add(g + 3) + s3;
        }
        g += 4;
    }

    while g < gates_len {
        // SAFETY: `g < 4 * h`.
        let w0 = unsafe { w_hh.add(g * h) };
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h`.
            unsafe {
                let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(k).cast::<__m128i>()));
                a0 = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(h_state.add(k)), a0);
            }
            k += 8;
        }
        // SAFETY: Caller enables AVX2.
        let mut s0 = unsafe { hsum256_ps(a0) };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                s0 += f16_to_f32(*w0.add(k)) * *h_state.add(k);
            }
            k += 1;
        }
        // SAFETY: `g < 4 * h`.
        unsafe {
            *gates.add(g) = *x_proj_t.add(g) + s0;
        }
        g += 1;
    }

    // SAFETY: Caller enables AVX2+FMA and sizes buffers to `[h]` and `[4*h]`.
    unsafe { lstm_gates_update_avx2(h_state, c_state, gates, out_row, h) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and sizes `w_hh` to `[4*h, h]`, `h_state` to `[h]`, `x_proj_t` and `gates` to `[4*h]`.
pub(super) unsafe fn lstm_step_avx2(
    w_hh: *const f32,
    h_state: *mut f32,
    c_state: *mut f32,
    x_proj_t: *const f32,
    gates: *mut f32,
    out_row: *mut f32,
    h: usize,
) {
    use std::arch::x86_64::*;

    let gates_len = 4 * h;
    let mut g = 0usize;
    while g + 4 <= gates_len {
        // SAFETY: `g + 3 < 4 * h`.
        let w0 = unsafe { w_hh.add(g * h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w1 = unsafe { w0.add(h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w2 = unsafe { w1.add(h) };
        // SAFETY: `g + 3 < 4 * h`.
        let w3 = unsafe { w2.add(h) };

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h`.
            unsafe {
                let vh = _mm256_loadu_ps(h_state.add(k));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0.add(k)), vh, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1.add(k)), vh, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2.add(k)), vh, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3.add(k)), vh, a3);
            }
            k += 8;
        }

        // SAFETY: Caller enables AVX2.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                hsum256_ps(a0),
                hsum256_ps(a1),
                hsum256_ps(a2),
                hsum256_ps(a3),
            )
        };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                let hv = *h_state.add(k);
                s0 += *w0.add(k) * hv;
                s1 += *w1.add(k) * hv;
                s2 += *w2.add(k) * hv;
                s3 += *w3.add(k) * hv;
            }
            k += 1;
        }

        // SAFETY: `g + 3 < 4 * h`.
        unsafe {
            *gates.add(g) = *x_proj_t.add(g) + s0;
            *gates.add(g + 1) = *x_proj_t.add(g + 1) + s1;
            *gates.add(g + 2) = *x_proj_t.add(g + 2) + s2;
            *gates.add(g + 3) = *x_proj_t.add(g + 3) + s3;
        }
        g += 4;
    }

    while g < gates_len {
        // SAFETY: `g < 4 * h`.
        let w0 = unsafe { w_hh.add(g * h) };
        let mut a0 = _mm256_setzero_ps();
        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h`.
            unsafe {
                a0 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(w0.add(k)),
                    _mm256_loadu_ps(h_state.add(k)),
                    a0,
                );
            }
            k += 8;
        }
        // SAFETY: Caller enables AVX2.
        let mut s0 = unsafe { hsum256_ps(a0) };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                s0 += *w0.add(k) * *h_state.add(k);
            }
            k += 1;
        }
        // SAFETY: `g < 4 * h`.
        unsafe {
            *gates.add(g) = *x_proj_t.add(g) + s0;
        }
        g += 1;
    }

    let mut j = 0usize;
    while j + 8 <= h {
        // SAFETY: `j + 8 <= h`, so all 4 gate slices and state/out buffers are in bounds.
        unsafe {
            let gi = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(j)));
            let gf = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(h + j)));
            let gg = tanh_ps_avx2(_mm256_loadu_ps(gates.add(2 * h + j)));
            let go = sigmoid_ps_avx2(_mm256_loadu_ps(gates.add(3 * h + j)));
            let c_prev = _mm256_loadu_ps(c_state.add(j));
            let c_new = _mm256_fmadd_ps(gi, gg, _mm256_mul_ps(gf, c_prev));
            let h_new = _mm256_mul_ps(go, tanh_ps_avx2(c_new));
            _mm256_storeu_ps(c_state.add(j), c_new);
            _mm256_storeu_ps(h_state.add(j), h_new);
            _mm256_storeu_ps(out_row.add(j), h_new);
        }
        j += 8;
    }

    while j < h {
        // SAFETY: `j < h`.
        unsafe {
            let gi = sigmoid_f32(*gates.add(j));
            let gf = sigmoid_f32(*gates.add(h + j));
            let gg = (*gates.add(2 * h + j)).tanh();
            let go = sigmoid_f32(*gates.add(3 * h + j));
            let c_new = gf * *c_state.add(j) + gi * gg;
            let h_new = go * c_new.tanh();
            *c_state.add(j) = c_new;
            *h_state.add(j) = h_new;
            *out_row.add(j) = h_new;
        }
        j += 1;
    }
}
