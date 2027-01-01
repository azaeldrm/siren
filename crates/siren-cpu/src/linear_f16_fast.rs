//! Fast tiled F16 linear projection (`out[m, n] = x[m, k] @ f16(w_f16[n, k])^T + bias[n]`).
//!
//! Uses a 4x2 register-blocked micro-kernel with runtime-dispatched
//! `x86_64` AVX2+FMA+F16C hardware conversion and baseline `aarch64` NEON.

use siren_core::gguf::quant::f16_to_f32;

use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint column ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint column ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

#[inline]
fn validate_linear_f16_args(
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &[f32],
    label: &str,
) {
    let min_x = m
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{label} x size overflow"));
    let min_w = n
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{label} w size overflow"));
    let min_out = m
        .checked_mul(n)
        .unwrap_or_else(|| panic!("{label} out size overflow"));
    assert!(x.len() >= min_x, "{label}: x buffer too short");
    assert!(w_f16.len() >= min_w, "{label}: w_f16 buffer too short");
    assert!(out.len() >= min_out, "{label}: out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n, "{label}: bias buffer too short");
    }
}

#[inline]
fn dot_f16_scalar(x_row: &[f32], w_row: &[u16]) -> f32 {
    let mut acc = 0.0f32;
    for (&xv, &wv) in x_row.iter().zip(w_row.iter()) {
        acc += xv * f16_to_f32(wv);
    }
    acc
}

/// Plain scalar reference computing `out[m, n] = x[m, k] @ f16(w_f16[n, k])^T + bias[n]`.
pub fn linear_f16_fast_plain(
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    validate_linear_f16_args(x, w_f16, bias, m, k, n, out, "linear_f16_fast_plain");
    if m == 0 || n == 0 {
        return;
    }
    for mi in 0..m {
        let x_row = &x[mi * k..(mi + 1) * k];
        for ni in 0..n {
            let w_row = &w_f16[ni * k..(ni + 1) * k];
            let bv = bias.map_or(0.0, |b| b[ni]);
            out[mi * n + ni] = dot_f16_scalar(x_row, w_row) + bv;
        }
    }
}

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
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller enables AVX2+FMA+F16C and guarantees `x_ptr` and `w_ptr` hold `k` elements.
unsafe fn dot_f16_avx2_f16c(x_ptr: *const f32, w_ptr: *const u16, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut kk = 0usize;
    while kk + 8 <= k {
        // SAFETY: `kk + 8 <= k` for both `x_ptr` and `w_ptr`.
        unsafe {
            let vw = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(kk).cast::<__m128i>()));
            let vx = _mm256_loadu_ps(x_ptr.add(kk));
            acc = _mm256_fmadd_ps(vx, vw, acc);
        }
        kk += 8;
    }
    // SAFETY: Caller enables AVX2.
    let mut sum = unsafe { hsum256_ps(acc) };
    while kk < k {
        // SAFETY: `kk < k` for both `x_ptr` and `w_ptr`.
        unsafe {
            sum += *x_ptr.add(kk) * f16_to_f32(*w_ptr.add(kk));
        }
        kk += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller enables AVX2+FMA+F16C and bounds-checks `x_ptr`, `w_ptr`, `bias`, and `out_ptr` for `[m, k]` and `[n0..n_end, k]`.
unsafe fn linear_f16_avx2_f16c_tile(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut ni = n0;
    while ni + 2 <= n_end {
        // SAFETY: `ni + 1 < n_end <= n` within caller-validated buffers.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni + 1 < n_end <= n` within caller-validated buffers.
        let w1 = unsafe { w0.add(k) };
        // SAFETY: `ni < n` when `bias` is `Some`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        // SAFETY: `ni + 1 < n` when `bias` is `Some`.
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            // SAFETY: `mi + 3 < m` within caller-validated `x_ptr`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            // SAFETY: `mi + 3 < m` within caller-validated `x_ptr`.
            let x1 = unsafe { x0.add(k) };
            // SAFETY: `mi + 3 < m` within caller-validated `x_ptr`.
            let x2 = unsafe { x1.add(k) };
            // SAFETY: `mi + 3 < m` within caller-validated `x_ptr`.
            let x3 = unsafe { x2.add(k) };

            let mut a00 = _mm256_setzero_ps();
            let mut a01 = _mm256_setzero_ps();
            let mut a10 = _mm256_setzero_ps();
            let mut a11 = _mm256_setzero_ps();
            let mut a20 = _mm256_setzero_ps();
            let mut a21 = _mm256_setzero_ps();
            let mut a30 = _mm256_setzero_ps();
            let mut a31 = _mm256_setzero_ps();

            let mut kk = 0usize;
            while kk + 8 <= k {
                // SAFETY: `kk + 8 <= k` for all row pointers.
                unsafe {
                    let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(kk).cast::<__m128i>()));
                    let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(kk).cast::<__m128i>()));
                    let vx0 = _mm256_loadu_ps(x0.add(kk));
                    a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                    a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                    let vx1 = _mm256_loadu_ps(x1.add(kk));
                    a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                    a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                    let vx2 = _mm256_loadu_ps(x2.add(kk));
                    a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                    a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                    let vx3 = _mm256_loadu_ps(x3.add(kk));
                    a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                    a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                }
                kk += 8;
            }

            // SAFETY: Caller enables AVX2.
            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            // SAFETY: Caller enables AVX2.
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            // SAFETY: Caller enables AVX2.
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            // SAFETY: Caller enables AVX2.
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            // SAFETY: Caller enables AVX2.
            let mut y20 = unsafe { hsum256_ps(a20) } + b0;
            // SAFETY: Caller enables AVX2.
            let mut y21 = unsafe { hsum256_ps(a21) } + b1;
            // SAFETY: Caller enables AVX2.
            let mut y30 = unsafe { hsum256_ps(a30) } + b0;
            // SAFETY: Caller enables AVX2.
            let mut y31 = unsafe { hsum256_ps(a31) } + b1;

            while kk < k {
                // SAFETY: `kk < k` for all row pointers.
                unsafe {
                    let sw0 = f16_to_f32(*w0.add(kk));
                    let sw1 = f16_to_f32(*w1.add(kk));
                    let sx0 = *x0.add(kk);
                    let sx1 = *x1.add(kk);
                    let sx2 = *x2.add(kk);
                    let sx3 = *x3.add(kk);
                    y00 += sx0 * sw0;
                    y01 += sx0 * sw1;
                    y10 += sx1 * sw0;
                    y11 += sx1 * sw1;
                    y20 += sx2 * sw0;
                    y21 += sx2 * sw1;
                    y30 += sx3 * sw0;
                    y31 += sx3 * sw1;
                }
                kk += 1;
            }

            // SAFETY: Output coordinates are within `[m, n]` and disjoint across workers.
            unsafe {
                *out_ptr.add(mi * n + ni) = y00;
                *out_ptr.add(mi * n + ni + 1) = y01;
                *out_ptr.add((mi + 1) * n + ni) = y10;
                *out_ptr.add((mi + 1) * n + ni + 1) = y11;
                *out_ptr.add((mi + 2) * n + ni) = y20;
                *out_ptr.add((mi + 2) * n + ni + 1) = y21;
                *out_ptr.add((mi + 3) * n + ni) = y30;
                *out_ptr.add((mi + 3) * n + ni + 1) = y31;
            }
            mi += 4;
        }

        while mi < m {
            // SAFETY: `mi < m` within caller-validated `x_ptr`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut kk = 0usize;
            while kk + 8 <= k {
                // SAFETY: `kk + 8 <= k` for `x0`, `w0`, and `w1`.
                unsafe {
                    let vx = _mm256_loadu_ps(x0.add(kk));
                    let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(kk).cast::<__m128i>()));
                    let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(kk).cast::<__m128i>()));
                    a0 = _mm256_fmadd_ps(vx, vw0, a0);
                    a1 = _mm256_fmadd_ps(vx, vw1, a1);
                }
                kk += 8;
            }
            // SAFETY: Caller enables AVX2.
            let mut y0 = unsafe { hsum256_ps(a0) } + b0;
            // SAFETY: Caller enables AVX2.
            let mut y1 = unsafe { hsum256_ps(a1) } + b1;
            while kk < k {
                // SAFETY: `kk < k` for `x0`, `w0`, and `w1`.
                unsafe {
                    let sx = *x0.add(kk);
                    y0 += sx * f16_to_f32(*w0.add(kk));
                    y1 += sx * f16_to_f32(*w1.add(kk));
                }
                kk += 1;
            }
            // SAFETY: Output coordinates are within `[m, n]` and disjoint across workers.
            unsafe {
                *out_ptr.add(mi * n + ni) = y0;
                *out_ptr.add(mi * n + ni + 1) = y1;
            }
            mi += 1;
        }
        ni += 2;
    }

    if ni < n_end {
        // SAFETY: `ni < n_end <= n` within caller-validated buffers.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni < n` when `bias` is `Some`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            // SAFETY: `mi < m` within caller-validated `x_ptr`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            // SAFETY: Caller enables AVX2+FMA+F16C and guarantees row lengths `k`.
            let y0 = unsafe { dot_f16_avx2_f16c(x0, w0, k) } + b0;
            // SAFETY: Output coordinate is within `[m, n]` and disjoint across workers.
            unsafe { *out_ptr.add(mi * n + ni) = y0 };
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// SAFETY: `vdup_n_u16`, `fcvtl`, and `vgetq_lane_f32` are mandatory ARMv8.0 AdvSIMD instructions.
fn f16_to_f32_neon_scalar(bits: u16) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: Mandatory ARMv8.0 AdvSIMD register operations with no memory side effects.
    unsafe {
        let v = vdup_n_u16(bits);
        let f: float32x4_t;
        core::arch::asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) v,
            out = out(vreg) f,
            options(pure, nomem, nostack),
        );
        vgetq_lane_f32::<0>(f)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// SAFETY: `fcvtn` and `fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory side effects.
unsafe fn cvt_f32x4x2_to_f16x8_neon(
    lo: std::arch::aarch64::float32x4_t,
    hi: std::arch::aarch64::float32x4_t,
) -> std::arch::aarch64::uint16x8_t {
    let dst: std::arch::aarch64::uint16x8_t;
    // SAFETY: `fcvtn` writes the lower 64 bits and `fcvtn2` writes the upper 64 bits of `dst`.
    unsafe {
        core::arch::asm!(
            "fcvtn  {dst:v}.4h, {lo:v}.4s",
            "fcvtn2 {dst:v}.8h, {hi:v}.4s",
            lo = in(vreg) lo,
            hi = in(vreg) hi,
            dst = out(vreg) dst,
            options(pure, nomem, nostack),
        );
    }
    dst
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON (`fcvtl`/`fcvtl2` + `vfmaq_f32`) is baseline on aarch64 and caller bounds-checks
// `x_ptr`, `w_ptr`, `bias`, and `out_ptr`.
unsafe fn linear_f16_neon_tile(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees buffer bounds for `[m, k]`, `[n0..n_end, k]`, and `[m, n]`.
    unsafe {
        let mut ni = n0;
        while ni + 4 <= n_end {
            let w0 = w_ptr.add(ni * k);
            let w1 = w0.add(k);
            let w2 = w1.add(k);
            let w3 = w2.add(k);
            let b0 = bias.map_or(0.0, |bp| *bp.add(ni));
            let b1 = bias.map_or(0.0, |bp| *bp.add(ni + 1));
            let b2 = bias.map_or(0.0, |bp| *bp.add(ni + 2));
            let b3 = bias.map_or(0.0, |bp| *bp.add(ni + 3));

            let mut mi = 0usize;
            while mi + 4 <= m {
                let x0 = x_ptr.add(mi * k);
                let x1 = x0.add(k);
                let x2 = x1.add(k);
                let x3 = x2.add(k);

                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a02 = vdupq_n_f32(0.0);
                let mut a03 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a12 = vdupq_n_f32(0.0);
                let mut a13 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a22 = vdupq_n_f32(0.0);
                let mut a23 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                let mut a32 = vdupq_n_f32(0.0);
                let mut a33 = vdupq_n_f32(0.0);

                let mut kk = 0usize;
                while kk + 8 <= k {
                    let (w0l, w0h) = load_f16x8_to_f32x4x2_neon(w0.add(kk));
                    let (w1l, w1h) = load_f16x8_to_f32x4x2_neon(w1.add(kk));
                    let (w2l, w2h) = load_f16x8_to_f32x4x2_neon(w2.add(kk));
                    let (w3l, w3h) = load_f16x8_to_f32x4x2_neon(w3.add(kk));

                    let x0l = vld1q_f32(x0.add(kk));
                    let x0h = vld1q_f32(x0.add(kk + 4));
                    a00 = vfmaq_f32(vfmaq_f32(a00, x0l, w0l), x0h, w0h);
                    a01 = vfmaq_f32(vfmaq_f32(a01, x0l, w1l), x0h, w1h);
                    a02 = vfmaq_f32(vfmaq_f32(a02, x0l, w2l), x0h, w2h);
                    a03 = vfmaq_f32(vfmaq_f32(a03, x0l, w3l), x0h, w3h);

                    let x1l = vld1q_f32(x1.add(kk));
                    let x1h = vld1q_f32(x1.add(kk + 4));
                    a10 = vfmaq_f32(vfmaq_f32(a10, x1l, w0l), x1h, w0h);
                    a11 = vfmaq_f32(vfmaq_f32(a11, x1l, w1l), x1h, w1h);
                    a12 = vfmaq_f32(vfmaq_f32(a12, x1l, w2l), x1h, w2h);
                    a13 = vfmaq_f32(vfmaq_f32(a13, x1l, w3l), x1h, w3h);

                    let x2l = vld1q_f32(x2.add(kk));
                    let x2h = vld1q_f32(x2.add(kk + 4));
                    a20 = vfmaq_f32(vfmaq_f32(a20, x2l, w0l), x2h, w0h);
                    a21 = vfmaq_f32(vfmaq_f32(a21, x2l, w1l), x2h, w1h);
                    a22 = vfmaq_f32(vfmaq_f32(a22, x2l, w2l), x2h, w2h);
                    a23 = vfmaq_f32(vfmaq_f32(a23, x2l, w3l), x2h, w3h);

                    let x3l = vld1q_f32(x3.add(kk));
                    let x3h = vld1q_f32(x3.add(kk + 4));
                    a30 = vfmaq_f32(vfmaq_f32(a30, x3l, w0l), x3h, w0h);
                    a31 = vfmaq_f32(vfmaq_f32(a31, x3l, w1l), x3h, w1h);
                    a32 = vfmaq_f32(vfmaq_f32(a32, x3l, w2l), x3h, w2h);
                    a33 = vfmaq_f32(vfmaq_f32(a33, x3l, w3l), x3h, w3h);

                    kk += 8;
                }

                let mut y00 = vaddvq_f32(a00) + b0;
                let mut y01 = vaddvq_f32(a01) + b1;
                let mut y02 = vaddvq_f32(a02) + b2;
                let mut y03 = vaddvq_f32(a03) + b3;
                let mut y10 = vaddvq_f32(a10) + b0;
                let mut y11 = vaddvq_f32(a11) + b1;
                let mut y12 = vaddvq_f32(a12) + b2;
                let mut y13 = vaddvq_f32(a13) + b3;
                let mut y20 = vaddvq_f32(a20) + b0;
                let mut y21 = vaddvq_f32(a21) + b1;
                let mut y22 = vaddvq_f32(a22) + b2;
                let mut y23 = vaddvq_f32(a23) + b3;
                let mut y30 = vaddvq_f32(a30) + b0;
                let mut y31 = vaddvq_f32(a31) + b1;
                let mut y32 = vaddvq_f32(a32) + b2;
                let mut y33 = vaddvq_f32(a33) + b3;

                while kk < k {
                    let sw0 = f16_to_f32_neon_scalar(*w0.add(kk));
                    let sw1 = f16_to_f32_neon_scalar(*w1.add(kk));
                    let sw2 = f16_to_f32_neon_scalar(*w2.add(kk));
                    let sw3 = f16_to_f32_neon_scalar(*w3.add(kk));
                    let sx0 = *x0.add(kk);
                    let sx1 = *x1.add(kk);
                    let sx2 = *x2.add(kk);
                    let sx3 = *x3.add(kk);
                    y00 += sx0 * sw0;
                    y01 += sx0 * sw1;
                    y02 += sx0 * sw2;
                    y03 += sx0 * sw3;
                    y10 += sx1 * sw0;
                    y11 += sx1 * sw1;
                    y12 += sx1 * sw2;
                    y13 += sx1 * sw3;
                    y20 += sx2 * sw0;
                    y21 += sx2 * sw1;
                    y22 += sx2 * sw2;
                    y23 += sx2 * sw3;
                    y30 += sx3 * sw0;
                    y31 += sx3 * sw1;
                    y32 += sx3 * sw2;
                    y33 += sx3 * sw3;
                    kk += 1;
                }

                let o0 = out_ptr.add(mi * n + ni);
                *o0 = y00;
                *o0.add(1) = y01;
                *o0.add(2) = y02;
                *o0.add(3) = y03;
                let o1 = o0.add(n);
                *o1 = y10;
                *o1.add(1) = y11;
                *o1.add(2) = y12;
                *o1.add(3) = y13;
                let o2 = o1.add(n);
                *o2 = y20;
                *o2.add(1) = y21;
                *o2.add(2) = y22;
                *o2.add(3) = y23;
                let o3 = o2.add(n);
                *o3 = y30;
                *o3.add(1) = y31;
                *o3.add(2) = y32;
                *o3.add(3) = y33;

                mi += 4;
            }

            while mi < m {
                let x_row = x_ptr.add(mi * k);
                let op = out_ptr.add(mi * n + ni);
                *op = dot_f16_neon(x_row, w0, k) + b0;
                *op.add(1) = dot_f16_neon(x_row, w1, k) + b1;
                *op.add(2) = dot_f16_neon(x_row, w2, k) + b2;
                *op.add(3) = dot_f16_neon(x_row, w3, k) + b3;
                mi += 1;
            }
            ni += 4;
        }

        while ni < n_end {
            let w0 = w_ptr.add(ni * k);
            let b0 = bias.map_or(0.0, |bp| *bp.add(ni));
            for mi in 0..m {
                let x_row = x_ptr.add(mi * k);
                *out_ptr.add(mi * n + ni) = dot_f16_neon(x_row, w0, k) + b0;
            }
            ni += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
const FP16_K_CHUNK: usize = 64;
#[cfg(target_arch = "aarch64")]
const FP16_X_MAX_ABS: f32 = 128.0;

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON and `fcvtn`/`fcvtn2` are baseline on aarch64; caller guarantees `x_row` holds `k`
// `f32` elements and `dst` holds `k` `u16` elements.
unsafe fn convert_row_f32_to_f16_checked(x_row: *const f32, k: usize, dst: *mut u16) -> bool {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees row bounds of `k` elements for `x_row` and `dst`.
    unsafe {
        let v_limit = vdupq_n_f32(FP16_X_MAX_ABS);
        let mut ok_mask = vdupq_n_u32(u32::MAX);
        let mut kk = 0usize;
        while kk + 8 <= k {
            let lo = vld1q_f32(x_row.add(kk));
            let hi = vld1q_f32(x_row.add(kk + 4));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(lo, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(hi, v_limit));
            vst1q_u16(dst.add(kk), cvt_f32x4x2_to_f16x8_neon(lo, hi));
            kk += 8;
        }
        if kk < k {
            let mut tail = [0.0f32; 8];
            for i in 0..(k - kk) {
                let v = *x_row.add(kk + i);
                if !(v.is_finite() && v.abs() <= FP16_X_MAX_ABS) {
                    return false;
                }
                tail[i] = v;
            }
            let lo = vld1q_f32(tail.as_ptr());
            let hi = vld1q_f32(tail.as_ptr().add(4));
            let h = cvt_f32x4x2_to_f16x8_neon(lo, hi);
            let mut h_arr = [0u16; 8];
            vst1q_u16(h_arr.as_mut_ptr(), h);
            for (i, &val) in h_arr.iter().enumerate().take(k - kk) {
                *dst.add(kk + i) = val;
            }
        }
        vminvq_u32(ok_mask) != 0
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// SAFETY: Mandatory ARMv8.0 AdvSIMD (`fcvtl`/`fcvtl2` + `vaddq_f32` + `vaddvq_f32`).
unsafe fn widen_hsum_f16x8_checked(v: std::arch::aarch64::uint16x8_t) -> (bool, f32) {
    use std::arch::aarch64::*;
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: `fcvtl` and `fcvtl2` are mandatory ARMv8.0 AdvSIMD instructions.
    unsafe {
        core::arch::asm!(
            "fcvtl  {lo:v}.4s, {src:v}.4h",
            "fcvtl2 {hi:v}.4s, {src:v}.8h",
            src = in(vreg) v,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack),
        );
        let sum = vaddvq_f32(vaddq_f32(lo, hi));
        (sum.is_finite(), sum)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
// SAFETY: Caller verified `is_aarch64_feature_detected!("fp16")` and bounds-checks `x_ptr`,
// `w_ptr`, `bias`, and `out_ptr` for `[m, k]` and `[n0..n_end, k]`.
unsafe fn linear_f16_fp16_tile(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let k8 = k & !7;
    let mut x_f16 = vec![0u16; 4 * k];

    // SAFETY: Feature check and buffer bounds guaranteed by caller preconditions.
    unsafe {
        let mut mi = 0usize;
        while mi + 4 <= m {
            let x0_f32 = x_ptr.add(mi * k);
            let x1_f32 = x0_f32.add(k);
            let x2_f32 = x1_f32.add(k);
            let x3_f32 = x2_f32.add(k);
            let ok0 = convert_row_f32_to_f16_checked(x0_f32, k, x_f16.as_mut_ptr());
            let ok1 = convert_row_f32_to_f16_checked(x1_f32, k, x_f16.as_mut_ptr().add(k));
            let ok2 = convert_row_f32_to_f16_checked(x2_f32, k, x_f16.as_mut_ptr().add(2 * k));
            let ok3 = convert_row_f32_to_f16_checked(x3_f32, k, x_f16.as_mut_ptr().add(3 * k));
            if !(ok0 && ok1 && ok2 && ok3) {
                linear_f16_neon_tile(x0_f32, w_ptr, bias, 4, k, n, n0, n_end, out_ptr.add(mi * n));
                mi += 4;
                continue;
            }

            let xf0 = x_f16.as_ptr();
            let xf1 = xf0.add(k);
            let xf2 = xf1.add(k);
            let xf3 = xf2.add(k);

            let mut ni = n0;
            while ni + 4 <= n_end {
                let w0 = w_ptr.add(ni * k);
                let w1 = w0.add(k);
                let w2 = w1.add(k);
                let w3 = w2.add(k);

                let mut f = [[0.0f32; 4]; 4];
                let mut overflowed = false;
                let mut kk = 0usize;

                while kk < k8 {
                    let chunk_end = (kk + FP16_K_CHUNK).min(k8);
                    let mut a00 = vdupq_n_u16(0);
                    let mut a01 = vdupq_n_u16(0);
                    let mut a02 = vdupq_n_u16(0);
                    let mut a03 = vdupq_n_u16(0);
                    let mut a10 = vdupq_n_u16(0);
                    let mut a11 = vdupq_n_u16(0);
                    let mut a12 = vdupq_n_u16(0);
                    let mut a13 = vdupq_n_u16(0);
                    let mut a20 = vdupq_n_u16(0);
                    let mut a21 = vdupq_n_u16(0);
                    let mut a22 = vdupq_n_u16(0);
                    let mut a23 = vdupq_n_u16(0);
                    let mut a30 = vdupq_n_u16(0);
                    let mut a31 = vdupq_n_u16(0);
                    let mut a32 = vdupq_n_u16(0);
                    let mut a33 = vdupq_n_u16(0);

                    let mut j = kk;
                    while j + 8 <= chunk_end {
                        let vw0 = vld1q_u16(w0.add(j));
                        let vw1 = vld1q_u16(w1.add(j));
                        let vw2 = vld1q_u16(w2.add(j));
                        let vw3 = vld1q_u16(w3.add(j));

                        let vx0 = vld1q_u16(xf0.add(j));
                        let vx1 = vld1q_u16(xf1.add(j));
                        let vx2 = vld1q_u16(xf2.add(j));
                        let vx3 = vld1q_u16(xf3.add(j));

                        // SAFETY: `FEAT_FP16` is enabled on this function.
                        core::arch::asm!(
                            "fmla {a00:v}.8h, {x0:v}.8h, {w0:v}.8h",
                            "fmla {a01:v}.8h, {x0:v}.8h, {w1:v}.8h",
                            "fmla {a02:v}.8h, {x0:v}.8h, {w2:v}.8h",
                            "fmla {a03:v}.8h, {x0:v}.8h, {w3:v}.8h",
                            "fmla {a10:v}.8h, {x1:v}.8h, {w0:v}.8h",
                            "fmla {a11:v}.8h, {x1:v}.8h, {w1:v}.8h",
                            "fmla {a12:v}.8h, {x1:v}.8h, {w2:v}.8h",
                            "fmla {a13:v}.8h, {x1:v}.8h, {w3:v}.8h",
                            "fmla {a20:v}.8h, {x2:v}.8h, {w0:v}.8h",
                            "fmla {a21:v}.8h, {x2:v}.8h, {w1:v}.8h",
                            "fmla {a22:v}.8h, {x2:v}.8h, {w2:v}.8h",
                            "fmla {a23:v}.8h, {x2:v}.8h, {w3:v}.8h",
                            "fmla {a30:v}.8h, {x3:v}.8h, {w0:v}.8h",
                            "fmla {a31:v}.8h, {x3:v}.8h, {w1:v}.8h",
                            "fmla {a32:v}.8h, {x3:v}.8h, {w2:v}.8h",
                            "fmla {a33:v}.8h, {x3:v}.8h, {w3:v}.8h",
                            a00 = inout(vreg) a00,
                            a01 = inout(vreg) a01,
                            a02 = inout(vreg) a02,
                            a03 = inout(vreg) a03,
                            a10 = inout(vreg) a10,
                            a11 = inout(vreg) a11,
                            a12 = inout(vreg) a12,
                            a13 = inout(vreg) a13,
                            a20 = inout(vreg) a20,
                            a21 = inout(vreg) a21,
                            a22 = inout(vreg) a22,
                            a23 = inout(vreg) a23,
                            a30 = inout(vreg) a30,
                            a31 = inout(vreg) a31,
                            a32 = inout(vreg) a32,
                            a33 = inout(vreg) a33,
                            x0 = in(vreg) vx0,
                            x1 = in(vreg) vx1,
                            x2 = in(vreg) vx2,
                            x3 = in(vreg) vx3,
                            w0 = in(vreg) vw0,
                            w1 = in(vreg) vw1,
                            w2 = in(vreg) vw2,
                            w3 = in(vreg) vw3,
                            options(pure, nomem, nostack),
                        );
                        j += 8;
                    }

                    let accs = [
                        [a00, a01, a02, a03],
                        [a10, a11, a12, a13],
                        [a20, a21, a22, a23],
                        [a30, a31, a32, a33],
                    ];
                    for (r, row) in accs.iter().enumerate() {
                        for (c, &v) in row.iter().enumerate() {
                            let (ok, s) = widen_hsum_f16x8_checked(v);
                            if !ok {
                                overflowed = true;
                                break;
                            }
                            f[r][c] += s;
                        }
                        if overflowed {
                            break;
                        }
                    }
                    if overflowed {
                        break;
                    }
                    kk = chunk_end;
                }

                if overflowed {
                    linear_f16_neon_tile(
                        x0_f32,
                        w_ptr,
                        bias,
                        4,
                        k,
                        n,
                        ni,
                        ni + 4,
                        out_ptr.add(mi * n),
                    );
                    ni += 4;
                    continue;
                }

                let mut j = k8;
                while j < k {
                    let sw0 = f16_to_f32_neon_scalar(*w0.add(j));
                    let sw1 = f16_to_f32_neon_scalar(*w1.add(j));
                    let sw2 = f16_to_f32_neon_scalar(*w2.add(j));
                    let sw3 = f16_to_f32_neon_scalar(*w3.add(j));
                    let sx0 = *x0_f32.add(j);
                    let sx1 = *x1_f32.add(j);
                    let sx2 = *x2_f32.add(j);
                    let sx3 = *x3_f32.add(j);
                    f[0][0] += sx0 * sw0;
                    f[0][1] += sx0 * sw1;
                    f[0][2] += sx0 * sw2;
                    f[0][3] += sx0 * sw3;
                    f[1][0] += sx1 * sw0;
                    f[1][1] += sx1 * sw1;
                    f[1][2] += sx1 * sw2;
                    f[1][3] += sx1 * sw3;
                    f[2][0] += sx2 * sw0;
                    f[2][1] += sx2 * sw1;
                    f[2][2] += sx2 * sw2;
                    f[2][3] += sx2 * sw3;
                    f[3][0] += sx3 * sw0;
                    f[3][1] += sx3 * sw1;
                    f[3][2] += sx3 * sw2;
                    f[3][3] += sx3 * sw3;
                    j += 1;
                }

                let bs = [
                    bias.map_or(0.0, |bp| *bp.add(ni)),
                    bias.map_or(0.0, |bp| *bp.add(ni + 1)),
                    bias.map_or(0.0, |bp| *bp.add(ni + 2)),
                    bias.map_or(0.0, |bp| *bp.add(ni + 3)),
                ];
                for (r, row) in f.iter().enumerate() {
                    let op = out_ptr.add((mi + r) * n + ni);
                    *op = row[0] + bs[0];
                    *op.add(1) = row[1] + bs[1];
                    *op.add(2) = row[2] + bs[2];
                    *op.add(3) = row[3] + bs[3];
                }
                ni += 4;
            }

            if ni < n_end {
                linear_f16_neon_tile(x0_f32, w_ptr, bias, 4, k, n, ni, n_end, out_ptr.add(mi * n));
            }
            mi += 4;
        }

        if mi < m {
            linear_f16_neon_tile(
                x_ptr.add(mi * k),
                w_ptr,
                bias,
                m - mi,
                k,
                n,
                n0,
                n_end,
                out_ptr.add(mi * n),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
// SAFETY: Caller enables AVX2+FMA+F16C and bounds-checks `x_ptr`, `w_ptr`, `bias`, and `out_ptr` for `k` and `n`.
unsafe fn matvec_f16_avx2_f16c(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    k: usize,
    n: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let mut ni = 0usize;
    while ni + 4 <= n {
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w1 = unsafe { w0.add(k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w2 = unsafe { w1.add(k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w3 = unsafe { w2.add(k) };

        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();

        let mut kk = 0usize;
        while kk + 8 <= k {
            // SAFETY: `kk + 8 <= k` for `x_ptr` and all four weight row pointers.
            unsafe {
                let vx = _mm256_loadu_ps(x_ptr.add(kk));
                let vw0 = _mm256_cvtph_ps(_mm_loadu_si128(w0.add(kk).cast::<__m128i>()));
                a0 = _mm256_fmadd_ps(vx, vw0, a0);
                let vw1 = _mm256_cvtph_ps(_mm_loadu_si128(w1.add(kk).cast::<__m128i>()));
                a1 = _mm256_fmadd_ps(vx, vw1, a1);
                let vw2 = _mm256_cvtph_ps(_mm_loadu_si128(w2.add(kk).cast::<__m128i>()));
                a2 = _mm256_fmadd_ps(vx, vw2, a2);
                let vw3 = _mm256_cvtph_ps(_mm_loadu_si128(w3.add(kk).cast::<__m128i>()));
                a3 = _mm256_fmadd_ps(vx, vw3, a3);
            }
            kk += 8;
        }

        // SAFETY: Caller enables AVX2.
        let mut y0 = unsafe { hsum256_ps(a0) };
        // SAFETY: Caller enables AVX2.
        let mut y1 = unsafe { hsum256_ps(a1) };
        // SAFETY: Caller enables AVX2.
        let mut y2 = unsafe { hsum256_ps(a2) };
        // SAFETY: Caller enables AVX2.
        let mut y3 = unsafe { hsum256_ps(a3) };

        while kk < k {
            // SAFETY: `kk < k` for `x_ptr` and all four weight row pointers.
            unsafe {
                let sx = *x_ptr.add(kk);
                y0 += sx * f16_to_f32(*w0.add(kk));
                y1 += sx * f16_to_f32(*w1.add(kk));
                y2 += sx * f16_to_f32(*w2.add(kk));
                y3 += sx * f16_to_f32(*w3.add(kk));
            }
            kk += 1;
        }

        if let Some(bp) = bias {
            // SAFETY: `ni + 3 < n` within caller-validated `bias`.
            unsafe {
                y0 += *bp.add(ni);
                y1 += *bp.add(ni + 1);
                y2 += *bp.add(ni + 2);
                y3 += *bp.add(ni + 3);
            }
        }

        // SAFETY: `ni + 3 < n` within caller-validated `out_ptr`.
        unsafe {
            *out_ptr.add(ni) = y0;
            *out_ptr.add(ni + 1) = y1;
            *out_ptr.add(ni + 2) = y2;
            *out_ptr.add(ni + 3) = y3;
        }
        ni += 4;
    }

    while ni < n {
        // SAFETY: `ni < n` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni < n` when `bias` is `Some`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        // SAFETY: Caller enables AVX2+FMA+F16C and guarantees row length `k`.
        let y0 = unsafe { dot_f16_avx2_f16c(x_ptr, w0, k) } + b0;
        // SAFETY: `ni < n` within caller-validated `out_ptr`.
        unsafe { *out_ptr.add(ni) = y0 };
        ni += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// SAFETY: Caller guarantees `ptr` is readable for 8 `u16` elements; `fcvtl`/`fcvtl2` are baseline ARMv8.0 NEON.
unsafe fn load_f16x8_to_f32x4x2_neon(
    ptr: *const u16,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `ptr` is readable for 8 `u16` elements.
    let raw = unsafe { vld1q_u16(ptr) };
    let lo: float32x4_t;
    let hi: float32x4_t;
    // SAFETY: `fcvtl` and `fcvtl2` are mandatory ARMv8.0 AdvSIMD instructions with no memory side effects.
    unsafe {
        core::arch::asm!(
            "fcvtl {lo:v}.4s, {src:v}.4h",
            "fcvtl2 {hi:v}.4s, {src:v}.8h",
            src = in(vreg) raw,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Caller guarantees `x_ptr` and `w_ptr` hold `k` elements; NEON is baseline on aarch64.
unsafe fn dot_f16_neon(x_ptr: *const f32, w_ptr: *const u16, k: usize) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let mut acc_lo = unsafe { vdupq_n_f32(0.0) };
    // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
    let mut acc_hi = unsafe { vdupq_n_f32(0.0) };
    let mut kk = 0usize;
    while kk + 8 <= k {
        // SAFETY: `kk + 8 <= k` for both `x_ptr` and `w_ptr`.
        unsafe {
            let (w_lo, w_hi) = load_f16x8_to_f32x4x2_neon(w_ptr.add(kk));
            let x_lo = vld1q_f32(x_ptr.add(kk));
            let x_hi = vld1q_f32(x_ptr.add(kk + 4));
            acc_lo = vfmaq_f32(acc_lo, x_lo, w_lo);
            acc_hi = vfmaq_f32(acc_hi, x_hi, w_hi);
        }
        kk += 8;
    }
    // SAFETY: `vaddvq_f32` and `vaddq_f32` are safe on baseline aarch64 NEON.
    let mut sum = unsafe { vaddvq_f32(vaddq_f32(acc_lo, acc_hi)) };
    while kk < k {
        // SAFETY: `kk < k` for both `x_ptr` and `w_ptr`.
        unsafe {
            sum += *x_ptr.add(kk) * f16_to_f32_neon_scalar(*w_ptr.add(kk));
        }
        kk += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller bounds-checks `x_ptr`, `w_ptr`, `bias`, and `out_ptr` for `k` and `n`.
unsafe fn matvec_f16_neon(
    x_ptr: *const f32,
    w_ptr: *const u16,
    bias: Option<*const f32>,
    k: usize,
    n: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;
    let mut ni = 0usize;
    while ni + 4 <= n {
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w1 = unsafe { w0.add(k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w2 = unsafe { w1.add(k) };
        // SAFETY: `ni + 3 < n` within caller-validated `w_ptr`.
        let w3 = unsafe { w2.add(k) };

        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a0_lo = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a0_hi = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a1_lo = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a1_hi = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a2_lo = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a2_hi = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a3_lo = unsafe { vdupq_n_f32(0.0) };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let mut a3_hi = unsafe { vdupq_n_f32(0.0) };

        let mut kk = 0usize;
        while kk + 8 <= k {
            // SAFETY: `kk + 8 <= k` for `x_ptr` and all four weight row pointers.
            unsafe {
                let vx_lo = vld1q_f32(x_ptr.add(kk));
                let vx_hi = vld1q_f32(x_ptr.add(kk + 4));
                let (w0_lo, w0_hi) = load_f16x8_to_f32x4x2_neon(w0.add(kk));
                a0_lo = vfmaq_f32(a0_lo, vx_lo, w0_lo);
                a0_hi = vfmaq_f32(a0_hi, vx_hi, w0_hi);
                let (w1_lo, w1_hi) = load_f16x8_to_f32x4x2_neon(w1.add(kk));
                a1_lo = vfmaq_f32(a1_lo, vx_lo, w1_lo);
                a1_hi = vfmaq_f32(a1_hi, vx_hi, w1_hi);
                let (w2_lo, w2_hi) = load_f16x8_to_f32x4x2_neon(w2.add(kk));
                a2_lo = vfmaq_f32(a2_lo, vx_lo, w2_lo);
                a2_hi = vfmaq_f32(a2_hi, vx_hi, w2_hi);
                let (w3_lo, w3_hi) = load_f16x8_to_f32x4x2_neon(w3.add(kk));
                a3_lo = vfmaq_f32(a3_lo, vx_lo, w3_lo);
                a3_hi = vfmaq_f32(a3_hi, vx_hi, w3_hi);
            }
            kk += 8;
        }

        // SAFETY: `vaddvq_f32` and `vaddq_f32` are safe on baseline aarch64 NEON.
        let mut y0 = unsafe { vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) };
        // SAFETY: `vaddvq_f32` and `vaddq_f32` are safe on baseline aarch64 NEON.
        let mut y1 = unsafe { vaddvq_f32(vaddq_f32(a1_lo, a1_hi)) };
        // SAFETY: `vaddvq_f32` and `vaddq_f32` are safe on baseline aarch64 NEON.
        let mut y2 = unsafe { vaddvq_f32(vaddq_f32(a2_lo, a2_hi)) };
        // SAFETY: `vaddvq_f32` and `vaddq_f32` are safe on baseline aarch64 NEON.
        let mut y3 = unsafe { vaddvq_f32(vaddq_f32(a3_lo, a3_hi)) };

        while kk < k {
            // SAFETY: `kk < k` for `x_ptr` and all four weight row pointers.
            unsafe {
                let sx = *x_ptr.add(kk);
                y0 += sx * f16_to_f32_neon_scalar(*w0.add(kk));
                y1 += sx * f16_to_f32_neon_scalar(*w1.add(kk));
                y2 += sx * f16_to_f32_neon_scalar(*w2.add(kk));
                y3 += sx * f16_to_f32_neon_scalar(*w3.add(kk));
            }
            kk += 1;
        }

        if let Some(bp) = bias {
            // SAFETY: `ni + 3 < n` within caller-validated `bias`.
            unsafe {
                y0 += *bp.add(ni);
                y1 += *bp.add(ni + 1);
                y2 += *bp.add(ni + 2);
                y3 += *bp.add(ni + 3);
            }
        }

        // SAFETY: `ni + 3 < n` within caller-validated `out_ptr`.
        unsafe {
            *out_ptr.add(ni) = y0;
            *out_ptr.add(ni + 1) = y1;
            *out_ptr.add(ni + 2) = y2;
            *out_ptr.add(ni + 3) = y3;
        }
        ni += 4;
    }

    while ni < n {
        // SAFETY: `ni < n` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni < n` when `bias` is `Some`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        // SAFETY: Caller guarantees row length `k` and baseline NEON on aarch64.
        let y0 = unsafe { dot_f16_neon(x_ptr, w0, k) } + b0;
        // SAFETY: `ni < n` within caller-validated `out_ptr`.
        unsafe { *out_ptr.add(ni) = y0 };
        ni += 1;
    }
}

/// Single-threaded, allocation-free F16 matrix-vector projection computing
/// `out[ni] = sum_{kk=0..k} x[kk] * f16_to_f32(w_f16[ni * k + kk]) + bias[ni]`.
///
/// Uses runtime-dispatched `x86_64` AVX2+FMA+F16C, baseline ARMv8.0 `aarch64`
/// NEON (`fcvtl`/`fcvtl2` + `vfmaq_f32`), or a scalar fallback.
pub fn matvec_f16_fast(
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    validate_linear_f16_args(x, w_f16, bias, 1, k, n, out, "matvec_f16_fast");
    if n == 0 {
        return;
    }
    if k == 0 {
        match bias {
            Some(b) => out[..n].copy_from_slice(&b[..n]),
            None => out[..n].fill(0.0),
        }
        return;
    }
    let _op = crate::op_profile::scope("matvec_f16_fast", 1, n, k);

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        // SAFETY: Runtime feature check verified AVX2+FMA+F16C and buffer bounds are validated above.
        unsafe {
            matvec_f16_avx2_f16c(
                x.as_ptr(),
                w_f16.as_ptr(),
                bias.map(<[f32]>::as_ptr),
                k,
                n,
                out.as_mut_ptr(),
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON (`fcvtl`/`fcvtl2` + `vfmaq_f32`) is baseline on aarch64 and buffer bounds are validated above.
        unsafe {
            matvec_f16_neon(
                x.as_ptr(),
                w_f16.as_ptr(),
                bias.map(<[f32]>::as_ptr),
                k,
                n,
                out.as_mut_ptr(),
            );
        }
        return;
    }

    #[allow(unreachable_code)]
    for ni in 0..n {
        let w_row = &w_f16[ni * k..(ni + 1) * k];
        let bv = bias.map_or(0.0, |b| b[ni]);
        out[ni] = dot_f16_scalar(x, w_row) + bv;
    }
}

/// Fast tiled F16 linear projection computing
/// `out[m, n] = x[m, k] @ f16(w_f16[n, k])^T + bias[n]`.
pub fn linear_f16_fast(
    pool: &CpuPool,
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    validate_linear_f16_args(x, w_f16, bias, m, k, n, out, "linear_f16_fast");
    if m == 0 || n == 0 {
        return;
    }
    let _op = crate::op_profile::scope("linear_f16_fast", m, n, k);

    #[cfg(target_arch = "x86_64")]
    let use_avx2_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");
    #[cfg(target_arch = "aarch64")]
    // Keep FP32 accumulation precision in the default public `linear_f16_fast` path.
    // `linear_f16_fp16_tile` stays compiled for diagnostic inspection / explicit opt-in.
    let use_fp16 = false;

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w_f16.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let n_groups = n.div_ceil(4);
    let min_groups = if m.saturating_mul(n).saturating_mul(k) < 64 * 1024 {
        n_groups
    } else {
        2
    };

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * 4;
        let n_end = (g1 * 4).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());
        #[cfg(target_arch = "x86_64")]
        if use_avx2_f16c {
            // SAFETY: Runtime feature check verified AVX2+FMA+F16C; bounds validated and worker range is disjoint.
            unsafe {
                linear_f16_avx2_f16c_tile(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    bp,
                    m,
                    k,
                    n,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            if use_fp16 {
                // SAFETY: Runtime check verified `fp16`; bounds validated and worker range is disjoint.
                unsafe {
                    linear_f16_fp16_tile(
                        x_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else {
                // SAFETY: NEON (`fcvtl`/`fcvtl2` + `vfmaq_f32`) is baseline on aarch64; bounds validated and worker range is disjoint.
                unsafe {
                    linear_f16_neon_tile(
                        x_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        for ni in n0..n_end {
            // SAFETY: Caller-validated bounds; each worker writes a disjoint column range.
            let wr = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
            // SAFETY: `ni < n` when `bp` is `Some`.
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            for mi in 0..m {
                // SAFETY: Caller-validated bounds; each worker writes a disjoint column range.
                let xr = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                // SAFETY: Output index is within `[m, n]` and disjoint across workers.
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = dot_f16_scalar(xr, wr) + bv };
            }
        }
    });
}

/// Diagnostic helper invoking the disabled `FEAT_FP16` `linear_f16_fast` microkernel.
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
pub(crate) fn diag_linear_f16_fp16(
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    validate_linear_f16_args(x, w_f16, bias, m, k, n, out, "diag_linear_f16_fp16");
    if m == 0 || n == 0 || !std::arch::is_aarch64_feature_detected!("fp16") {
        return;
    }
    // SAFETY: `fp16` verified above and buffer bounds validated by `validate_linear_f16_args`.
    unsafe {
        linear_f16_fp16_tile(
            x.as_ptr(),
            w_f16.as_ptr(),
            bias.map(<[f32]>::as_ptr),
            m,
            k,
            n,
            0,
            n,
            out.as_mut_ptr(),
        );
    }
}

#[cfg(target_arch = "aarch64")]
/// On-device self-check verifying ARMv8.0 NEON (`linear_f16_neon_tile`, `matvec_f16_neon`)
/// and (when detected) `FEAT_FP16` (`linear_f16_fp16_tile`) against `linear_f16_fast_plain`.
pub fn self_check_linear_f16_arm() -> Result<Vec<(&'static str, f32)>, String> {
    use siren_core::gguf::quant::f32_to_f16;

    fn pseudo_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*seed >> 33) as u32) & 0x00FF_FFFF;
        (bits as f32 / 8_388_608.0) - 1.0
    }

    fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    let mut seed = 0xF16A_2026u64;
    let mut results = Vec::new();
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");

    let shapes: &[(&'static str, usize, usize, usize, f32)] = &[
        ("f16_neon_m1_k13_n7", 1, 13, 7, 1e-4),
        ("f16_neon_odd_m3_k17_n5", 3, 17, 5, 1e-4),
        ("f16_neon_m9_k131_n13", 9, 131, 13, 1e-3),
        ("f16_neon_m32_k512_n64", 32, 512, 64, 5e-3),
    ];

    for &(label, m, k, n, tol) in shapes {
        let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
        let w: Vec<u16> = (0..n * k)
            .map(|i| match i % 97 {
                0 => 0x0001, // min positive subnormal
                1 => 0x8001, // min negative subnormal
                _ => f32_to_f16(pseudo_rand(&mut seed)),
            })
            .collect();
        let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
        let mut ref_out = vec![0.0f32; m * n];
        linear_f16_fast_plain(&x, &w, Some(&b), m, k, n, &mut ref_out);

        let mut got = vec![0.0f32; m * n];
        if m == 1 {
            // SAFETY: NEON is baseline on aarch64 and buffers are sized above.
            unsafe {
                matvec_f16_neon(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    k,
                    n,
                    got.as_mut_ptr(),
                );
            }
        } else {
            // SAFETY: NEON is baseline on aarch64 and buffers are sized above.
            unsafe {
                linear_f16_neon_tile(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    m,
                    k,
                    n,
                    0,
                    n,
                    got.as_mut_ptr(),
                );
            }
        }
        let err = max_abs_err(&ref_out, &got);
        if err > tol || !err.is_finite() {
            return Err(format!("{label}: max_abs_err={err} > tol={tol}"));
        }
        results.push((label, err));
    }

    if has_fp16 {
        let fp16_shapes: &[(&'static str, usize, usize, usize, f32)] = &[
            ("f16_fp16_m4_k32_n4", 4, 32, 4, 2e-2),
            ("f16_fp16_m11_k133_n15", 11, 133, 15, 0.1),
            ("f16_fp16_m32_k512_n64", 32, 512, 64, 0.2),
        ];
        for &(label, m, k, n, tol) in fp16_shapes {
            let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
            let w: Vec<u16> = (0..n * k)
                .map(|_| f32_to_f16(pseudo_rand(&mut seed)))
                .collect();
            let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
            let mut ref_out = vec![0.0f32; m * n];
            linear_f16_fast_plain(&x, &w, Some(&b), m, k, n, &mut ref_out);

            let mut got = vec![0.0f32; m * n];
            // SAFETY: `has_fp16` verified above and buffers are sized for `[m, k]`, `[n, k]`, `[m, n]`.
            unsafe {
                linear_f16_fp16_tile(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    m,
                    k,
                    n,
                    0,
                    n,
                    got.as_mut_ptr(),
                );
            }
            let err = max_abs_err(&ref_out, &got);
            if err > tol || !err.is_finite() {
                return Err(format!("{label}: max_abs_err={err} > tol={tol}"));
            }
            results.push((label, err));
        }

        // Guard test 1: x > 128.0 triggers transparent F32 NEON fallback.
        let (m, k, n) = (8, 64, 8);
        let mut x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
        let w: Vec<u16> = (0..n * k)
            .map(|_| f32_to_f16(pseudo_rand(&mut seed)))
            .collect();
        let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
        x[2 * k + 7] = 250.0;
        let mut ref_out = vec![0.0f32; m * n];
        linear_f16_fast_plain(&x, &w, Some(&b), m, k, n, &mut ref_out);
        let mut got = vec![0.0f32; m * n];
        // SAFETY: `has_fp16` verified above and buffers are sized above.
        unsafe {
            linear_f16_fp16_tile(
                x.as_ptr(),
                w.as_ptr(),
                Some(b.as_ptr()),
                m,
                k,
                n,
                0,
                n,
                got.as_mut_ptr(),
            );
        }
        let err = max_abs_err(&ref_out, &got);
        if err > 0.05 || !err.is_finite() {
            return Err(format!("f16_fp16_x_guard: max_abs_err={err} > tol=0.05"));
        }
        results.push(("f16_fp16_x_guard", err));

        // Guard test 2: huge w_f16 causing f16 accumulator overflow triggers F32 NEON fallback.
        let x2 = vec![100.0f32; m * k];
        let w2 = vec![f32_to_f16(1000.0); n * k];
        let mut ref_out2 = vec![0.0f32; m * n];
        linear_f16_fast_plain(&x2, &w2, Some(&b), m, k, n, &mut ref_out2);
        let mut got2 = vec![0.0f32; m * n];
        // SAFETY: `has_fp16` verified above and buffers are sized above.
        unsafe {
            linear_f16_fp16_tile(
                x2.as_ptr(),
                w2.as_ptr(),
                Some(b.as_ptr()),
                m,
                k,
                n,
                0,
                n,
                got2.as_mut_ptr(),
            );
        }
        let err2 = max_abs_err(&ref_out2, &got2);
        if err2 > 1e-1 || !err2.is_finite() {
            return Err(format!(
                "f16_fp16_acc_overflow_guard: max_abs_err={err2} > tol=0.1"
            ));
        }
        results.push(("f16_fp16_acc_overflow_guard", err2));
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use siren_core::gguf::quant::f32_to_f16;

    fn pseudo_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*seed >> 33) as u32) & 0x00FF_FFFF;
        (bits as f32 / 8_388_608.0) - 1.0
    }

    fn max_err(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let diff = (x - y).abs();
            max_abs = max_abs.max(diff);
            let denom = x.abs().max(y.abs()).max(1e-6);
            max_rel = max_rel.max(diff / denom);
        }
        (max_abs, max_rel)
    }

    #[test]
    fn linear_f16_fast_matches_plain_edge_shapes() {
        let mut seed = 0xF160_1234u64;
        let pool = CpuPool::new(4);

        let ms = [0usize, 1, 2, 3, 4, 7, 17, 33];
        let ks = [1usize, 7, 8, 15, 512, 768];
        let ns = [1usize, 2, 3, 4, 7, 64];

        for &m in &ms {
            for &k in &ks {
                for &n in &ns {
                    // Keep total test time brisk on the largest combinations while covering every edge.
                    if k >= 512 && m >= 17 && n >= 64 {
                        continue;
                    }
                    let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
                    let w_f16: Vec<u16> = (0..n * k)
                        .map(|i| {
                            if i % 97 == 0 {
                                0x0001 // smallest positive subnormal
                            } else if i % 97 == 1 {
                                0x8001 // smallest negative subnormal
                            } else if i % 97 == 2 {
                                0x0000 // +0.0
                            } else if i % 97 == 3 {
                                0x8000 // -0.0
                            } else {
                                f32_to_f16(pseudo_rand(&mut seed) * 2.0)
                            }
                        })
                        .collect();
                    let bias: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();

                    for use_bias in [false, true] {
                        let b = use_bias.then_some(bias.as_slice());
                        let mut out_plain = vec![0.0f32; m * n];
                        let mut out_fast = vec![0.0f32; m * n];
                        linear_f16_fast_plain(&x, &w_f16, b, m, k, n, &mut out_plain);
                        linear_f16_fast(&pool, &x, &w_f16, b, m, k, n, &mut out_fast);

                        let (abs_err, rel_err) = max_err(&out_plain, &out_fast);
                        assert!(
                            abs_err <= 1e-4 || rel_err <= 1e-5,
                            "m={m} k={k} n={n} bias={use_bias}: abs={abs_err} rel={rel_err}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn linear_f16_fast_subnormals_and_k_zero() {
        let pool = CpuPool::new(2);
        let specials: [u16; 8] = [
            0x0000, // +0
            0x8000, // -0
            0x0001, // min positive subnormal
            0x8001, // min negative subnormal
            0x03FF, // max positive subnormal
            0x83FF, // max negative subnormal
            0x3C00, // 1.0
            0xBC00, // -1.0
        ];
        let x = vec![1.0f32; 4 * 8];
        let mut w_f16 = Vec::with_capacity(2 * 8);
        w_f16.extend_from_slice(&specials);
        w_f16.extend(specials.iter().rev().copied());
        let bias = vec![0.25f32, -0.5];
        let mut out_plain = vec![0.0f32; 4 * 2];
        let mut out_fast = vec![0.0f32; 4 * 2];
        linear_f16_fast_plain(&x, &w_f16, Some(&bias), 4, 8, 2, &mut out_plain);
        linear_f16_fast(&pool, &x, &w_f16, Some(&bias), 4, 8, 2, &mut out_fast);
        let (abs_err, _) = max_err(&out_plain, &out_fast);
        assert!(abs_err <= 1e-6, "subnormal abs_err={abs_err}");

        // k == 0 outputs bias directly.
        let mut out_k0 = vec![0.0f32; 3 * 2];
        linear_f16_fast(&pool, &[], &[], Some(&bias), 3, 0, 2, &mut out_k0);
        assert_eq!(out_k0, vec![0.25, -0.5, 0.25, -0.5, 0.25, -0.5]);
    }

    #[test]
    fn matvec_f16_fast_matches_plain_kokoro_and_edge_shapes() {
        let mut seed = 0x5EED_F161u64;

        let kokoro_shapes: &[(usize, usize)] = &[
            (128, 256),
            (128, 512),
            (128, 1024),
            (128, 1028),
            (128, 2180),
        ];
        let edge_ks = [0usize, 1, 3, 7, 8, 9, 15, 16, 17, 128];
        let edge_ns = [0usize, 1, 2, 3, 4, 5, 7];

        let mut check_case = |k: usize, n: usize| {
            let x: Vec<f32> = (0..k).map(|_| pseudo_rand(&mut seed)).collect();
            let w_f16: Vec<u16> = (0..n * k)
                .map(|i| match i % 97 {
                    0 => 0x0001, // smallest positive subnormal
                    1 => 0x8001, // smallest negative subnormal
                    2 => 0x0000, // +0.0
                    3 => 0x8000, // -0.0
                    4 => 0x03FF, // max positive subnormal
                    5 => 0x83FF, // max negative subnormal
                    _ => f32_to_f16(pseudo_rand(&mut seed) * 2.0),
                })
                .collect();
            let bias: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();

            for use_bias in [false, true] {
                let b = use_bias.then_some(bias.as_slice());
                let mut out_plain = vec![0.0f32; n];
                let mut out_fast = vec![-123.0f32; n];
                linear_f16_fast_plain(&x, &w_f16, b, 1, k, n, &mut out_plain);
                matvec_f16_fast(&x, &w_f16, b, k, n, &mut out_fast);

                let (abs_err, rel_err) = max_err(&out_plain, &out_fast);
                assert!(
                    abs_err <= 1e-4 || rel_err <= 1e-5,
                    "k={k} n={n} bias={use_bias}: abs={abs_err} rel={rel_err}"
                );
                if k == 128 {
                    assert!(
                        abs_err <= 1e-5,
                        "k=128 n={n} bias={use_bias}: abs={abs_err} rel={rel_err}"
                    );
                }
            }
        };

        for &(k, n) in kokoro_shapes {
            check_case(k, n);
        }
        for &k in &edge_ks {
            for &n in &edge_ns {
                check_case(k, n);
            }
        }
    }

    #[test]
    fn matvec_f16_fast_bench_kokoro_adain_73() {
        // 73 AdaIN-shaped FCs (k=128) totaling ~6.54M F16 weights (exact sum: 6,541,312).
        let mut dims = Vec::with_capacity(73);
        dims.extend(std::iter::repeat_n(1024usize, 30)); // 30 * 1024 * 128 = 3,932,160
        dims.extend(std::iter::repeat_n(512usize, 33)); // 33 * 512 * 128 = 2,162,688
        dims.extend(std::iter::repeat_n(256usize, 8)); // 8 * 256 * 128 = 262,144
        dims.extend([1028usize, 2180usize]); // 3,208 * 128 = 410,624 -> total 6,767,616
        assert_eq!(dims.len(), 73);
        let k = 128usize;

        let mut seed = 0xB34C_0073u64;
        let x: Vec<f32> = (0..k).map(|_| pseudo_rand(&mut seed)).collect();
        let layers: Vec<(usize, Vec<u16>, Vec<f32>)> = dims
            .iter()
            .map(|&n| {
                let w: Vec<u16> = (0..n * k)
                    .map(|_| f32_to_f16(pseudo_rand(&mut seed)))
                    .collect();
                let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
                (n, w, b)
            })
            .collect();
        let total_weights: usize = layers.iter().map(|(_, w, _)| w.len()).sum();
        let max_n = *dims.iter().max().unwrap();
        let mut out_scalar = vec![0.0f32; max_n];
        let mut out_fast = vec![0.0f32; max_n];

        // Warmup
        for (n, w, b) in &layers {
            matvec_f16_fast(&x, w, Some(b), k, *n, &mut out_fast[..*n]);
        }

        let iters = 20usize;
        let t_scalar = std::time::Instant::now();
        for _ in 0..iters {
            for (n, w, b) in &layers {
                for (o, (row, &bias)) in out_scalar[..*n]
                    .iter_mut()
                    .zip(w.chunks_exact(k).zip(b.iter()))
                {
                    let mut acc = bias;
                    for (&wh, &sv) in row.iter().zip(x.iter()) {
                        acc += f16_to_f32(wh) * sv;
                    }
                    *o = acc;
                }
            }
        }
        let scalar_ms = t_scalar.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t_fast = std::time::Instant::now();
        for _ in 0..iters {
            for (n, w, b) in &layers {
                matvec_f16_fast(&x, w, Some(b), k, *n, &mut out_fast[..*n]);
            }
        }
        let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        std::hint::black_box((&out_scalar, &out_fast));

        let speedup = if fast_ms > 0.0 {
            scalar_ms / fast_ms
        } else {
            f64::INFINITY
        };
        println!(
            "matvec_f16_fast bench: 73 FCs, {} F16 weights, scalar={scalar_ms:.3} ms, fast={fast_ms:.3} ms, speedup={speedup:.2}x",
            total_weights
        );
    }
}
