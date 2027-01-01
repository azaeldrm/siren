#[cfg(target_arch = "aarch64")]
use super::sigmoid_f32;

// aarch64 NEON helpers
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Pure NEON register arithmetic.
unsafe fn exp_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Pure NEON register intrinsics with no memory access.
    unsafe {
        let lo = vdupq_n_f32(-87.0);
        let hi = vdupq_n_f32(87.0);
        let xc = vminq_f32(vmaxq_f32(x, lo), hi);

        let log2e = vdupq_n_f32(std::f32::consts::LOG2_E);
        let ln2_hi = vdupq_n_f32(0.693_145_75);
        let ln2_lo = vdupq_n_f32(1.428_606_8e-6);

        let t = vmulq_f32(xc, log2e);
        let n = vrndnq_f32(t);
        let r = vfmsq_f32(vfmsq_f32(xc, n, ln2_hi), n, ln2_lo);

        let c5 = vdupq_n_f32(1.0 / 120.0);
        let c4 = vdupq_n_f32(1.0 / 24.0);
        let c3 = vdupq_n_f32(1.0 / 6.0);
        let c2 = vdupq_n_f32(0.5);
        let c1 = vdupq_n_f32(1.0);
        let mut p = vfmaq_f32(c4, c5, r);
        p = vfmaq_f32(c3, p, r);
        p = vfmaq_f32(c2, p, r);
        p = vfmaq_f32(c1, p, r);
        p = vfmaq_f32(c1, p, r);

        let ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(ni));
        vmulq_f32(p, pow2n)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Pure NEON register arithmetic.
unsafe fn sigmoid_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Pure NEON register intrinsics with no memory access.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let e = exp_ps_neon(vnegq_f32(x));
        vdivq_f32(one, vaddq_f32(one, e))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Pure NEON register arithmetic.
unsafe fn tanh_ps_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Pure NEON register intrinsics with no memory access.
    unsafe {
        let sign_mask = vdupq_n_u32(0x8000_0000);
        let sign = vandq_u32(vreinterpretq_u32_f32(x), sign_mask);
        let ax = vabsq_f32(x);
        let neg_2a = vmulq_f32(ax, vdupq_n_f32(-2.0));
        let e = exp_ps_neon(neg_2a);
        let one = vdupq_n_f32(1.0);
        let mag = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
        vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sign))
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: Caller sizes `x` to `[m, k]`, `w` to `[n, k]`, `bias` to `[n]`, `out` to `[m, n]`.
pub(super) unsafe fn gemm_ih_neon_tile(
    x_ptr: *const f32,
    w_ptr: *const f32,
    bias_ptr: *const f32,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    use std::arch::aarch64::*;

    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: `ni + 3 < n_end <= n`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni + 3 < n_end <= n`.
        let w1 = unsafe { w0.add(k) };
        // SAFETY: `ni + 3 < n_end <= n`.
        let w2 = unsafe { w1.add(k) };
        // SAFETY: `ni + 3 < n_end <= n`.
        let w3 = unsafe { w2.add(k) };
        // SAFETY: `ni + 3 < n_end <= n`.
        let (b0, b1, b2, b3) = unsafe {
            (
                *bias_ptr.add(ni),
                *bias_ptr.add(ni + 1),
                *bias_ptr.add(ni + 2),
                *bias_ptr.add(ni + 3),
            )
        };

        for mi in 0..m {
            // SAFETY: `mi < m`.
            let xr = unsafe { x_ptr.add(mi * k) };
            // SAFETY: Pure NEON register intrinsics.
            let (mut a0, mut a1, mut a2, mut a3) = unsafe {
                let z = vdupq_n_f32(0.0);
                (z, z, z, z)
            };
            let mut kk = 0usize;
            while kk + 4 <= k {
                // SAFETY: `kk + 4 <= k`.
                unsafe {
                    let vx = vld1q_f32(xr.add(kk));
                    a0 = vfmaq_f32(a0, vld1q_f32(w0.add(kk)), vx);
                    a1 = vfmaq_f32(a1, vld1q_f32(w1.add(kk)), vx);
                    a2 = vfmaq_f32(a2, vld1q_f32(w2.add(kk)), vx);
                    a3 = vfmaq_f32(a3, vld1q_f32(w3.add(kk)), vx);
                }
                kk += 4;
            }
            // SAFETY: Pure NEON register reductions.
            let (mut s0, mut s1, mut s2, mut s3) = unsafe {
                (
                    vaddvq_f32(a0) + b0,
                    vaddvq_f32(a1) + b1,
                    vaddvq_f32(a2) + b2,
                    vaddvq_f32(a3) + b3,
                )
            };
            while kk < k {
                // SAFETY: `kk < k`.
                unsafe {
                    let xv = *xr.add(kk);
                    s0 += *w0.add(kk) * xv;
                    s1 += *w1.add(kk) * xv;
                    s2 += *w2.add(kk) * xv;
                    s3 += *w3.add(kk) * xv;
                }
                kk += 1;
            }
            // SAFETY: Disjoint worker range `n0..n_end` inside `[m, n]`.
            unsafe {
                let op = out_ptr.add(mi * n + ni);
                *op = s0;
                *op.add(1) = s1;
                *op.add(2) = s2;
                *op.add(3) = s3;
            }
        }
        ni += 4;
    }

    while ni < n_end {
        // SAFETY: `ni < n_end <= n`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        // SAFETY: `ni < n_end <= n`.
        let b0 = unsafe { *bias_ptr.add(ni) };
        for mi in 0..m {
            // SAFETY: `mi < m`.
            let xr = unsafe { x_ptr.add(mi * k) };
            // SAFETY: Pure NEON register splat.
            let mut a0 = unsafe { vdupq_n_f32(0.0) };
            let mut kk = 0usize;
            while kk + 4 <= k {
                // SAFETY: `kk + 4 <= k`.
                unsafe {
                    a0 = vfmaq_f32(a0, vld1q_f32(w0.add(kk)), vld1q_f32(xr.add(kk)));
                }
                kk += 4;
            }
            // SAFETY: Pure NEON register reduction.
            let mut s0 = unsafe { vaddvq_f32(a0) } + b0;
            while kk < k {
                // SAFETY: `kk < k`.
                unsafe {
                    s0 += *w0.add(kk) * *xr.add(kk);
                }
                kk += 1;
            }
            // SAFETY: Disjoint worker range `n0..n_end` inside `[m, n]`.
            unsafe {
                *out_ptr.add(mi * n + ni) = s0;
            }
        }
        ni += 1;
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
// SAFETY: Caller guarantees `ptr` is readable for 4 `u16` elements; `fcvtl` is baseline ARMv8.0 AdvSIMD.
unsafe fn load_f16x4_to_f32x4_neon(ptr: *const u16) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: Caller guarantees `ptr` is readable for 4 `u16` elements.
    let raw = unsafe { vld1_u16(ptr) };
    let out: float32x4_t;
    // SAFETY: `fcvtl` is a mandatory ARMv8.0 AdvSIMD instruction with no memory side effects.
    unsafe {
        core::arch::asm!(
            "fcvtl {out:v}.4s, {src:v}.4h",
            src = in(vreg) raw,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
// SAFETY: Caller guarantees `ptr` is readable for 8 `u16` elements; `fcvtl`/`fcvtl2` are baseline ARMv8.0 AdvSIMD.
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
            "fcvtl  {lo:v}.4s, {src:v}.4h",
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
#[inline(always)]
// SAFETY: Caller sizes `h_state`, `c_state`, `out_row` to `[h]` and `gates` to `[4*h]`.
unsafe fn lstm_gates_update_neon(
    h_state: *mut f32,
    c_state: *mut f32,
    gates: *const f32,
    out_row: *mut f32,
    h: usize,
) {
    use std::arch::aarch64::*;

    let mut j = 0usize;
    while j + 4 <= h {
        // SAFETY: `j + 4 <= h`.
        unsafe {
            let gi = sigmoid_ps_neon(vld1q_f32(gates.add(j)));
            let gf = sigmoid_ps_neon(vld1q_f32(gates.add(h + j)));
            let gg = tanh_ps_neon(vld1q_f32(gates.add(2 * h + j)));
            let go = sigmoid_ps_neon(vld1q_f32(gates.add(3 * h + j)));
            let c_prev = vld1q_f32(c_state.add(j));
            let c_new = vfmaq_f32(vmulq_f32(gf, c_prev), gi, gg);
            let h_new = vmulq_f32(go, tanh_ps_neon(c_new));
            vst1q_f32(c_state.add(j), c_new);
            vst1q_f32(h_state.add(j), h_new);
            vst1q_f32(out_row.add(j), h_new);
        }
        j += 4;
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

#[cfg(target_arch = "aarch64")]
// SAFETY: Caller sizes `w_hh` to `[4*h, h]`, `h_state` to `[h]`, `x_proj_t` and `gates` to `[4*h]`.
// Uses only mandatory ARMv8.0 AdvSIMD (`fcvtl`/`fcvtl2` + `vfmaq_f32`) with pure FP32 math.
pub(super) unsafe fn lstm_step_neon_f16(
    w_hh: *const u16,
    h_state: *mut f32,
    c_state: *mut f32,
    x_proj_t: *const f32,
    gates: *mut f32,
    out_row: *mut f32,
    h: usize,
) {
    use std::arch::aarch64::*;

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

        // SAFETY: Pure NEON register splats.
        let (mut a0_lo, mut a0_hi, mut a1_lo, mut a1_hi) = unsafe {
            let z = vdupq_n_f32(0.0);
            (z, z, z, z)
        };
        // SAFETY: Pure NEON register splats.
        let (mut a2_lo, mut a2_hi, mut a3_lo, mut a3_hi) = unsafe {
            let z = vdupq_n_f32(0.0);
            (z, z, z, z)
        };

        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h` for `h_state` and all four F16 weight rows.
            unsafe {
                let vh0 = vld1q_f32(h_state.add(k));
                let vh1 = vld1q_f32(h_state.add(k + 4));
                let (w0l, w0h) = load_f16x8_to_f32x4x2_neon(w0.add(k));
                a0_lo = vfmaq_f32(a0_lo, w0l, vh0);
                a0_hi = vfmaq_f32(a0_hi, w0h, vh1);
                let (w1l, w1h) = load_f16x8_to_f32x4x2_neon(w1.add(k));
                a1_lo = vfmaq_f32(a1_lo, w1l, vh0);
                a1_hi = vfmaq_f32(a1_hi, w1h, vh1);
                let (w2l, w2h) = load_f16x8_to_f32x4x2_neon(w2.add(k));
                a2_lo = vfmaq_f32(a2_lo, w2l, vh0);
                a2_hi = vfmaq_f32(a2_hi, w2h, vh1);
                let (w3l, w3h) = load_f16x8_to_f32x4x2_neon(w3.add(k));
                a3_lo = vfmaq_f32(a3_lo, w3l, vh0);
                a3_hi = vfmaq_f32(a3_hi, w3h, vh1);
            }
            k += 8;
        }
        if k + 4 <= h {
            // SAFETY: `k + 4 <= h` for `h_state` and all four F16 weight rows.
            unsafe {
                let vh = vld1q_f32(h_state.add(k));
                a0_lo = vfmaq_f32(a0_lo, load_f16x4_to_f32x4_neon(w0.add(k)), vh);
                a1_lo = vfmaq_f32(a1_lo, load_f16x4_to_f32x4_neon(w1.add(k)), vh);
                a2_lo = vfmaq_f32(a2_lo, load_f16x4_to_f32x4_neon(w2.add(k)), vh);
                a3_lo = vfmaq_f32(a3_lo, load_f16x4_to_f32x4_neon(w3.add(k)), vh);
            }
            k += 4;
        }

        // SAFETY: Pure NEON register reductions.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                vaddvq_f32(vaddq_f32(a0_lo, a0_hi)),
                vaddvq_f32(vaddq_f32(a1_lo, a1_hi)),
                vaddvq_f32(vaddq_f32(a2_lo, a2_hi)),
                vaddvq_f32(vaddq_f32(a3_lo, a3_hi)),
            )
        };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                let hv = *h_state.add(k);
                s0 += f16_to_f32_neon_scalar(*w0.add(k)) * hv;
                s1 += f16_to_f32_neon_scalar(*w1.add(k)) * hv;
                s2 += f16_to_f32_neon_scalar(*w2.add(k)) * hv;
                s3 += f16_to_f32_neon_scalar(*w3.add(k)) * hv;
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
        // SAFETY: Pure NEON register splats.
        let (mut a0_lo, mut a0_hi) = unsafe {
            let z = vdupq_n_f32(0.0);
            (z, z)
        };
        let mut k = 0usize;
        while k + 8 <= h {
            // SAFETY: `k + 8 <= h`.
            unsafe {
                let vh0 = vld1q_f32(h_state.add(k));
                let vh1 = vld1q_f32(h_state.add(k + 4));
                let (w0l, w0h) = load_f16x8_to_f32x4x2_neon(w0.add(k));
                a0_lo = vfmaq_f32(a0_lo, w0l, vh0);
                a0_hi = vfmaq_f32(a0_hi, w0h, vh1);
            }
            k += 8;
        }
        if k + 4 <= h {
            // SAFETY: `k + 4 <= h`.
            unsafe {
                let vh = vld1q_f32(h_state.add(k));
                a0_lo = vfmaq_f32(a0_lo, load_f16x4_to_f32x4_neon(w0.add(k)), vh);
            }
            k += 4;
        }
        // SAFETY: Pure NEON register reduction.
        let mut s0 = unsafe { vaddvq_f32(vaddq_f32(a0_lo, a0_hi)) };
        while k < h {
            // SAFETY: `k < h`.
            unsafe {
                s0 += f16_to_f32_neon_scalar(*w0.add(k)) * *h_state.add(k);
            }
            k += 1;
        }
        // SAFETY: `g < 4 * h`.
        unsafe {
            *gates.add(g) = *x_proj_t.add(g) + s0;
        }
        g += 1;
    }

    // SAFETY: Caller guarantees buffer bounds of `[h]` and `[4*h]`.
    unsafe { lstm_gates_update_neon(h_state, c_state, gates, out_row, h) };
}

#[cfg(target_arch = "aarch64")]
// SAFETY: Caller sizes `w_hh` to `[4*h, h]`, `h_state` to `[h]`, `x_proj_t` and `gates` to `[4*h]`.
pub(super) unsafe fn lstm_step_neon(
    w_hh: *const f32,
    h_state: *mut f32,
    c_state: *mut f32,
    x_proj_t: *const f32,
    gates: *mut f32,
    out_row: *mut f32,
    h: usize,
) {
    use std::arch::aarch64::*;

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

        // SAFETY: Pure NEON register splats.
        let (mut a0, mut a1, mut a2, mut a3) = unsafe {
            let z = vdupq_n_f32(0.0);
            (z, z, z, z)
        };
        let mut k = 0usize;
        while k + 4 <= h {
            // SAFETY: `k + 4 <= h`.
            unsafe {
                let vh = vld1q_f32(h_state.add(k));
                a0 = vfmaq_f32(a0, vld1q_f32(w0.add(k)), vh);
                a1 = vfmaq_f32(a1, vld1q_f32(w1.add(k)), vh);
                a2 = vfmaq_f32(a2, vld1q_f32(w2.add(k)), vh);
                a3 = vfmaq_f32(a3, vld1q_f32(w3.add(k)), vh);
            }
            k += 4;
        }
        // SAFETY: Pure NEON register reductions.
        let (mut s0, mut s1, mut s2, mut s3) = unsafe {
            (
                vaddvq_f32(a0),
                vaddvq_f32(a1),
                vaddvq_f32(a2),
                vaddvq_f32(a3),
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
        // SAFETY: Pure NEON register splat.
        let mut a0 = unsafe { vdupq_n_f32(0.0) };
        let mut k = 0usize;
        while k + 4 <= h {
            // SAFETY: `k + 4 <= h`.
            unsafe {
                a0 = vfmaq_f32(a0, vld1q_f32(w0.add(k)), vld1q_f32(h_state.add(k)));
            }
            k += 4;
        }
        // SAFETY: Pure NEON register reduction.
        let mut s0 = unsafe { vaddvq_f32(a0) };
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
    while j + 4 <= h {
        // SAFETY: `j + 4 <= h`.
        unsafe {
            let gi = sigmoid_ps_neon(vld1q_f32(gates.add(j)));
            let gf = sigmoid_ps_neon(vld1q_f32(gates.add(h + j)));
            let gg = tanh_ps_neon(vld1q_f32(gates.add(2 * h + j)));
            let go = sigmoid_ps_neon(vld1q_f32(gates.add(3 * h + j)));
            let c_prev = vld1q_f32(c_state.add(j));
            let c_new = vfmaq_f32(vmulq_f32(gf, c_prev), gi, gg);
            let h_new = vmulq_f32(go, tanh_ps_neon(c_new));
            vst1q_f32(c_state.add(j), c_new);
            vst1q_f32(h_state.add(j), h_new);
            vst1q_f32(out_row.add(j), h_new);
        }
        j += 4;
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
