use std::arch::aarch64::*;

use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, f16_to_f32};

use super::{dot_q8_0_q8_0_scalar, quantize_row_q8_0_scalar};

// ============================================================================
// Hardware F16 scale decode (baseline ARMv8.0)
// ============================================================================

#[inline(always)]
// SAFETY: Caller guarantees `blk` points to at least 2 readable bytes; `ldr h` + `fcvt s, h` are baseline ARMv8.0.
pub(super) unsafe fn read_q8_scale_f16_hw(blk: *const u8) -> f32 {
    let out: f32;
    // SAFETY: Caller guarantees `blk` points to at least 2 readable bytes; `ldr h` and `fcvt s, h` are baseline ARMv8.0.
    unsafe {
        core::arch::asm!(
            "ldr {out:h}, [{p}]",
            "fcvt {out:s}, {out:h}",
            p = in(reg) blk,
            out = out(vreg) out,
            options(pure, readonly, nostack),
        );
    }
    out
}

#[inline(always)]
// SAFETY: Caller guarantees `p0..p1` each point to at least 2 readable bytes; `ldr`/`ld1`/`fcvtl` are baseline ARMv8.0.
unsafe fn read_q8_scales_2_f16_hw(p0: *const u8, p1: *const u8) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: Caller guarantees `p0` and `p1` each point to at least 2 readable bytes; `ldr` zero-extends lanes 1..7.
    unsafe {
        core::arch::asm!(
            "ldr {out:h}, [{p0}]",
            "ld1 {{{out:v}.h}}[1], [{p1}]",
            "fcvtl {out:v}.4s, {out:v}.4h",
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            out = out(vreg) out,
            options(pure, readonly, nostack),
        );
    }
    out
}

#[inline(always)]
// SAFETY: Caller guarantees `p0..p3` each point to at least 2 readable bytes; `ldr`/`ld1`/`fcvtl` are baseline ARMv8.0.
unsafe fn read_q8_scales_4_f16_hw(
    p0: *const u8,
    p1: *const u8,
    p2: *const u8,
    p3: *const u8,
) -> float32x4_t {
    let out: float32x4_t;
    // SAFETY: Caller guarantees `p0..p3` each point to at least 2 readable bytes; `ldr` breaks false register deps.
    unsafe {
        core::arch::asm!(
            "ldr {out:h}, [{p0}]",
            "ld1 {{{out:v}.h}}[1], [{p1}]",
            "ld1 {{{out:v}.h}}[2], [{p2}]",
            "ld1 {{{out:v}.h}}[3], [{p3}]",
            "fcvtl {out:v}.4s, {out:v}.4h",
            p0 = in(reg) p0,
            p1 = in(reg) p1,
            p2 = in(reg) p2,
            p3 = in(reg) p3,
            out = out(vreg) out,
            options(pure, readonly, nostack),
        );
    }
    out
}

// ============================================================================
// NEON Q8_0 row quantization (baseline ARMv8.0, round-to-nearest-even)
// ============================================================================

/// Quantize `src` into split `scales` and `qs` buffers using baseline ARMv8.0 NEON.
/// Uses `vcvtnq_s32_f32` (round-to-nearest-even, matching x86_64 AVX2).
// SAFETY: Baseline ARMv8.0 NEON; caller sizes `scales` and `qs` for `src.len() / Q8_0_BLOCK_ELEMS` blocks.
pub(super) unsafe fn quantize_row_q8_0_neon(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    // SAFETY: Baseline ARMv8.0 NEON `vdupq_n_f32`.
    let neg127 = unsafe { vdupq_n_f32(-127.0) };
    // SAFETY: Baseline ARMv8.0 NEON `vdupq_n_f32`.
    let pos127 = unsafe { vdupq_n_f32(127.0) };

    for b in 0..nb {
        // SAFETY: Caller guarantees `src` holds at least `nb * 32` floats.
        let s_ptr = unsafe { src.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        // SAFETY: Loads stay within `[b * 32, (b + 1) * 32)`.
        let (v0, v1, v2, v3, v4, v5, v6, v7) = unsafe {
            (
                vld1q_f32(s_ptr),
                vld1q_f32(s_ptr.add(4)),
                vld1q_f32(s_ptr.add(8)),
                vld1q_f32(s_ptr.add(12)),
                vld1q_f32(s_ptr.add(16)),
                vld1q_f32(s_ptr.add(20)),
                vld1q_f32(s_ptr.add(24)),
                vld1q_f32(s_ptr.add(28)),
            )
        };

        // SAFETY: Baseline ARMv8.0 NEON vector abs/max/maxv.
        let amax = unsafe {
            let m0 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m1 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m2 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m3 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let mx = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
            vmaxvq_f32(mx)
        };

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        // SAFETY: Caller guarantees `scales.len() >= nb`.
        unsafe { *scales.get_unchecked_mut(b) = d };

        // SAFETY: Baseline ARMv8.0 NEON quantize, clamp, round-to-nearest-even (`fcvtns`), and narrow.
        let (q0, q1) = unsafe {
            let inv = vdupq_n_f32(id);
            let r0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v0, inv), neg127), pos127));
            let r1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v1, inv), neg127), pos127));
            let r2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v2, inv), neg127), pos127));
            let r3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v3, inv), neg127), pos127));
            let r4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v4, inv), neg127), pos127));
            let r5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v5, inv), neg127), pos127));
            let r6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v6, inv), neg127), pos127));
            let r7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(v7, inv), neg127), pos127));

            let s01 = vcombine_s16(vqmovn_s32(r0), vqmovn_s32(r1));
            let s23 = vcombine_s16(vqmovn_s32(r2), vqmovn_s32(r3));
            let s45 = vcombine_s16(vqmovn_s32(r4), vqmovn_s32(r5));
            let s67 = vcombine_s16(vqmovn_s32(r6), vqmovn_s32(r7));
            (
                vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)),
                vcombine_s8(vqmovn_s16(s45), vqmovn_s16(s67)),
            )
        };

        // SAFETY: Caller guarantees `qs` holds at least `nb * 32` `i8` values.
        let q_ptr = unsafe { qs.as_mut_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        // SAFETY: Stores write 32 bytes within `[b * 32, (b + 1) * 32)`.
        unsafe {
            vst1q_s8(q_ptr, q0);
            vst1q_s8(q_ptr.add(16), q1);
        }
    }
}

// ============================================================================
// Shared vector reduction helpers
// ============================================================================

#[inline(always)]
// SAFETY: Baseline ARMv8.0 NEON.
unsafe fn reduce_4_s32x4(s0: int32x4_t, s1: int32x4_t, s2: int32x4_t, s3: int32x4_t) -> int32x4_t {
    // SAFETY: Baseline ARMv8.0 NEON pairwise adds keep all work in vector registers.
    unsafe {
        let p01 = vpaddq_s32(s0, s1);
        let p23 = vpaddq_s32(s2, s3);
        vpaddq_s32(p01, p23)
    }
}

// ============================================================================
// Tier 1 (baseline ARMv8.0 NEON): 4-row GEMV & 4x2 GEMM
// ============================================================================

#[inline(always)]
// SAFETY: Baseline ARMv8.0 NEON; caller guarantees `w0..w3` and `x0..x3` are valid 8-byte vectors.
unsafe fn neon_dot_block_32(
    w0: int8x8_t,
    w1: int8x8_t,
    w2: int8x8_t,
    w3: int8x8_t,
    x0: int8x8_t,
    x1: int8x8_t,
    x2: int8x8_t,
    x3: int8x8_t,
) -> int32x4_t {
    // SAFETY: `vmull_s8` yields exact i16 products (max 16384); `vpadalq_s16` widens directly to i32.
    unsafe {
        let mut s = vpaddlq_s16(vmull_s8(w0, x0));
        s = vpadalq_s16(s, vmull_s8(w1, x1));
        s = vpadalq_s16(s, vmull_s8(w2, x2));
        vpadalq_s16(s, vmull_s8(w3, x3))
    }
}

#[inline]
// SAFETY: Baseline ARMv8.0 NEON; caller guarantees `x_scales`, `x_qs`, and `w_row` cover `nb` Q8_0 blocks.
unsafe fn dot_q8_0_q8_0_neon_hw(
    x_scales: *const f32,
    x_qs: *const i8,
    w_row: *const u8,
    nb: usize,
) -> f32 {
    let mut acc = 0.0f32;
    let mut boff = 0usize;
    let mut xoff = 0usize;
    for b in 0..nb {
        // SAFETY: Pointer offsets stay within the caller-guaranteed `nb` blocks.
        let p = unsafe { w_row.add(boff) };
        // SAFETY: `p` has at least 2 readable bytes for the Q8_0 f16 scale.
        let dw = unsafe { read_q8_scale_f16_hw(p) };
        // SAFETY: `b < nb` within `x_scales`.
        let dx = unsafe { *x_scales.add(b) };
        // SAFETY: Block payloads hold 32 readable `i8` bytes starting at `p + 2` and `x_qs + xoff`.
        let isum = unsafe {
            let qp = p.add(2).cast::<i8>();
            let xp = x_qs.add(xoff);
            let s = neon_dot_block_32(
                vld1_s8(qp),
                vld1_s8(qp.add(8)),
                vld1_s8(qp.add(16)),
                vld1_s8(qp.add(24)),
                vld1_s8(xp),
                vld1_s8(xp.add(8)),
                vld1_s8(xp.add(16)),
                vld1_s8(xp.add(24)),
            );
            vaddvq_s32(s)
        };
        acc += (isum as f32) * (dw * dx);
        boff += Q8_0_BLOCK_BYTES;
        xoff += Q8_0_BLOCK_ELEMS;
    }
    acc
}

/// 4-row ARMv8.0 NEON Q8_0 GEMV (`m == 1`) with hardware `fcvtl` scale decode.
// SAFETY: Baseline ARMv8.0 NEON; caller bounds-checks buffers for `k = nb * 32` and `[n0..n_end]`.
pub(super) unsafe fn linear_q8_0_neon_gemv_4rows(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: `ni + 4 <= n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `w0..w3` lie within caller-validated `w_ptr`.
        let (w1, w2, w3) = unsafe {
            (
                w0.add(row_bytes),
                w0.add(row_bytes * 2),
                w0.add(row_bytes * 3),
            )
        };
        // SAFETY: Baseline ARMv8.0 NEON.
        let mut acc = unsafe { vdupq_n_f32(0.0) };

        let mut boff = 0usize;
        let mut xoff = 0usize;
        for b in 0..nb {
            // SAFETY: Block pointers stay within caller-validated `nb` blocks.
            let (p0, p1, p2, p3) =
                unsafe { (w0.add(boff), w1.add(boff), w2.add(boff), w3.add(boff)) };
            // SAFETY: `x_qs` and `x_scales` cover `nb` blocks.
            let (x0, x1, x2, x3, dx) = unsafe {
                let xp = x_qs.add(xoff);
                (
                    vld1_s8(xp),
                    vld1_s8(xp.add(8)),
                    vld1_s8(xp.add(16)),
                    vld1_s8(xp.add(24)),
                    *x_scales.add(b),
                )
            };
            // SAFETY: Each `pN + 2` holds 32 readable weight bytes; `pN` holds a 2-byte f16 scale.
            let sums = unsafe {
                let q0 = p0.add(2).cast::<i8>();
                let q1 = p1.add(2).cast::<i8>();
                let q2 = p2.add(2).cast::<i8>();
                let q3 = p3.add(2).cast::<i8>();
                let s0 = neon_dot_block_32(
                    vld1_s8(q0),
                    vld1_s8(q0.add(8)),
                    vld1_s8(q0.add(16)),
                    vld1_s8(q0.add(24)),
                    x0,
                    x1,
                    x2,
                    x3,
                );
                let s1 = neon_dot_block_32(
                    vld1_s8(q1),
                    vld1_s8(q1.add(8)),
                    vld1_s8(q1.add(16)),
                    vld1_s8(q1.add(24)),
                    x0,
                    x1,
                    x2,
                    x3,
                );
                let s2 = neon_dot_block_32(
                    vld1_s8(q2),
                    vld1_s8(q2.add(8)),
                    vld1_s8(q2.add(16)),
                    vld1_s8(q2.add(24)),
                    x0,
                    x1,
                    x2,
                    x3,
                );
                let s3 = neon_dot_block_32(
                    vld1_s8(q3),
                    vld1_s8(q3.add(8)),
                    vld1_s8(q3.add(16)),
                    vld1_s8(q3.add(24)),
                    x0,
                    x1,
                    x2,
                    x3,
                );
                reduce_4_s32x4(s0, s1, s2, s3)
            };
            // SAFETY: `p0..p3` each hold a 2-byte f16 scale; baseline ARMv8.0 `fcvtl` + `vfmaq_f32`.
            unsafe {
                let dw = read_q8_scales_4_f16_hw(p0, p1, p2, p3);
                let sc = vmulq_f32(dw, vdupq_n_f32(dx));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), sc);
            }
            boff += Q8_0_BLOCK_BYTES;
            xoff += Q8_0_BLOCK_ELEMS;
        }

        if let Some(bp) = bias {
            // SAFETY: `ni + 4 <= n_end` within caller-validated `bias`.
            acc = unsafe { vaddq_f32(acc, vld1q_f32(bp.add(ni))) };
        }
        // SAFETY: `ni + 4 <= n_end` within disjoint worker range of `out_ptr`.
        unsafe { vst1q_f32(out_ptr.add(ni), acc) };
        ni += 4;
    }

    while ni < n_end {
        // SAFETY: `ni < n_end` within caller-validated buffers.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni < n_end` when `bias` is `Some`.
        let bv = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        // SAFETY: `w0`, `x_scales`, `x_qs` cover `nb` blocks.
        let val = unsafe { dot_q8_0_q8_0_neon_hw(x_scales, x_qs, w0, nb) } + bv;
        // SAFETY: `ni < n_end` within disjoint worker range of `out_ptr`.
        unsafe { *out_ptr.add(ni) = val };
        ni += 1;
    }
}

/// 4x2 tiled ARMv8.0 NEON Q8_0 GEMM kernel with hardware `fcvtl` scale decode.
#[allow(clippy::too_many_arguments)]
// SAFETY: Baseline ARMv8.0 NEON; caller bounds-checks activation, weight, bias, and output buffers.
pub(super) unsafe fn linear_q8_0_neon_gemm_tile(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ni = n0;
    while ni + 2 <= n_end {
        // SAFETY: `ni + 2 <= n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni + 2 <= n_end` within caller-validated `w_ptr`.
        let w1 = unsafe { w0.add(row_bytes) };
        // SAFETY: `ni + 2 <= n_end` when `bias` is `Some`.
        let bvec = unsafe {
            match bias {
                Some(bp) => vld1_f32(bp.add(ni)),
                None => vdup_n_f32(0.0),
            }
        };

        let mut mi = 0usize;
        while mi + 4 <= m {
            // SAFETY: Baseline ARMv8.0 NEON.
            let (mut acc0, mut acc1, mut acc2, mut acc3) = unsafe {
                (
                    vdup_n_f32(0.0),
                    vdup_n_f32(0.0),
                    vdup_n_f32(0.0),
                    vdup_n_f32(0.0),
                )
            };
            // SAFETY: `mi + 4 <= m` within caller-validated `x_qs` and `x_scales`.
            let (x0b, x1b, x2b, x3b, s0b, s1b, s2b, s3b) = unsafe {
                let x0b = x_qs.add(mi * k);
                let s0b = x_scales.add(mi * nb);
                (
                    x0b,
                    x0b.add(k),
                    x0b.add(k * 2),
                    x0b.add(k * 3),
                    s0b,
                    s0b.add(nb),
                    s0b.add(nb * 2),
                    s0b.add(nb * 3),
                )
            };

            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Block pointers stay within caller-validated `nb` blocks.
                let (p0, p1) = unsafe { (w0.add(boff), w1.add(boff)) };
                // SAFETY: Weight payloads hold 32 readable bytes; `p0, p1` hold 2-byte f16 scales.
                let (w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3, dw) = unsafe {
                    let q0 = p0.add(2).cast::<i8>();
                    let q1 = p1.add(2).cast::<i8>();
                    (
                        vld1_s8(q0),
                        vld1_s8(q0.add(8)),
                        vld1_s8(q0.add(16)),
                        vld1_s8(q0.add(24)),
                        vld1_s8(q1),
                        vld1_s8(q1.add(8)),
                        vld1_s8(q1.add(16)),
                        vld1_s8(q1.add(24)),
                        vget_low_f32(read_q8_scales_2_f16_hw(p0, p1)),
                    )
                };

                macro_rules! step_row {
                    ($xb:ident, $sb:ident, $acc:ident) => {{
                        // SAFETY: Activation pointers stay within caller-validated `[m, k]` and `[m, nb]`.
                        unsafe {
                            let xp = $xb.add(xoff);
                            let xa = vld1_s8(xp);
                            let xb = vld1_s8(xp.add(8));
                            let xc = vld1_s8(xp.add(16));
                            let xd = vld1_s8(xp.add(24));
                            let dx = *$sb.add(b);
                            let s0 = neon_dot_block_32(w0_0, w0_1, w0_2, w0_3, xa, xb, xc, xd);
                            let s1 = neon_dot_block_32(w1_0, w1_1, w1_2, w1_3, xa, xb, xc, xd);
                            let pair = vpadd_s32(
                                vpadd_s32(vget_low_s32(s0), vget_high_s32(s0)),
                                vpadd_s32(vget_low_s32(s1), vget_high_s32(s1)),
                            );
                            let sc = vmul_f32(dw, vdup_n_f32(dx));
                            $acc = vfma_f32($acc, vcvt_f32_s32(pair), sc);
                        }
                    }};
                }
                step_row!(x0b, s0b, acc0);
                step_row!(x1b, s1b, acc1);
                step_row!(x2b, s2b, acc2);
                step_row!(x3b, s3b, acc3);

                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            // SAFETY: Disjoint worker output slice `[mi..mi+4, ni..ni+2]`.
            unsafe {
                let o0 = out_ptr.add(mi * n + ni);
                vst1_f32(o0, vadd_f32(acc0, bvec));
                vst1_f32(o0.add(n), vadd_f32(acc1, bvec));
                vst1_f32(o0.add(n * 2), vadd_f32(acc2, bvec));
                vst1_f32(o0.add(n * 3), vadd_f32(acc3, bvec));
            }
            mi += 4;
        }

        while mi < m {
            // SAFETY: Baseline ARMv8.0 NEON.
            let mut acc = unsafe { vdup_n_f32(0.0) };
            // SAFETY: `mi < m` within caller-validated `x_qs` and `x_scales`.
            let xb = unsafe { x_qs.add(mi * k) };
            // SAFETY: `mi < m` within caller-validated `x_scales`.
            let sb = unsafe { x_scales.add(mi * nb) };
            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Block pointers stay within caller-validated `nb` blocks.
                unsafe {
                    let p0 = w0.add(boff);
                    let p1 = w1.add(boff);
                    let q0 = p0.add(2).cast::<i8>();
                    let q1 = p1.add(2).cast::<i8>();
                    let xp = xb.add(xoff);
                    let xa = vld1_s8(xp);
                    let x1 = vld1_s8(xp.add(8));
                    let x2 = vld1_s8(xp.add(16));
                    let x3 = vld1_s8(xp.add(24));
                    let s0 = neon_dot_block_32(
                        vld1_s8(q0),
                        vld1_s8(q0.add(8)),
                        vld1_s8(q0.add(16)),
                        vld1_s8(q0.add(24)),
                        xa,
                        x1,
                        x2,
                        x3,
                    );
                    let s1 = neon_dot_block_32(
                        vld1_s8(q1),
                        vld1_s8(q1.add(8)),
                        vld1_s8(q1.add(16)),
                        vld1_s8(q1.add(24)),
                        xa,
                        x1,
                        x2,
                        x3,
                    );
                    let dw = vget_low_f32(read_q8_scales_2_f16_hw(p0, p1));
                    let pair = vset_lane_s32::<1>(vaddvq_s32(s1), vdup_n_s32(vaddvq_s32(s0)));
                    let sc = vmul_f32(dw, vdup_n_f32(*sb.add(b)));
                    acc = vfma_f32(acc, vcvt_f32_s32(pair), sc);
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            // SAFETY: Disjoint worker output slice `[mi, ni..ni+2]`.
            unsafe { vst1_f32(out_ptr.add(mi * n + ni), vadd_f32(acc, bvec)) };
            mi += 1;
        }

        ni += 2;
    }

    while ni < n_end {
        // SAFETY: `ni < n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni < n_end` when `bias` is `Some`.
        let bv = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            // SAFETY: `mi < m`, `ni < n_end` within caller-validated buffers.
            let val =
                unsafe { dot_q8_0_q8_0_neon_hw(x_scales.add(mi * nb), x_qs.add(mi * k), w0, nb) }
                    + bv;
            // SAFETY: Disjoint worker output element `[mi, ni]`.
            unsafe { *out_ptr.add(mi * n + ni) = val };
        }
        ni += 1;
    }
}

// ============================================================================
// Tier 2 (ARMv8.2-A DotProd): 4-row GEMV & 4x4 GEMM
// ============================================================================

#[target_feature(enable = "dotprod")]
#[inline]
// SAFETY: Caller enables ARM dotprod and guarantees all vector operands are valid.
unsafe fn dotprod_block_x4(
    x0: int8x16_t,
    x1: int8x16_t,
    w0_0: int8x16_t,
    w0_1: int8x16_t,
    w1_0: int8x16_t,
    w1_1: int8x16_t,
    w2_0: int8x16_t,
    w2_1: int8x16_t,
    w3_0: int8x16_t,
    w3_1: int8x16_t,
) -> int32x4_t {
    // SAFETY: Caller guarantees ARM dotprod is enabled at runtime.
    unsafe {
        let z = vdupq_n_s32(0);
        let s0 = vdotq_s32(vdotq_s32(z, w0_0, x0), w0_1, x1);
        let s1 = vdotq_s32(vdotq_s32(z, w1_0, x0), w1_1, x1);
        let s2 = vdotq_s32(vdotq_s32(z, w2_0, x0), w2_1, x1);
        let s3 = vdotq_s32(vdotq_s32(z, w3_0, x0), w3_1, x1);
        reduce_4_s32x4(s0, s1, s2, s3)
    }
}

#[target_feature(enable = "dotprod")]
#[inline]
// SAFETY: Caller enables ARM dotprod and guarantees `x_scales`, `x_qs`, and `w_row` cover `nb` Q8_0 blocks.
unsafe fn dot_q8_0_q8_0_dotprod_hw(
    x_scales: *const f32,
    x_qs: *const i8,
    w_row: *const u8,
    nb: usize,
) -> f32 {
    let mut acc = 0.0f32;
    let mut boff = 0usize;
    let mut xoff = 0usize;
    for b in 0..nb {
        // SAFETY: Pointer offsets stay within the caller-guaranteed `nb` blocks.
        let p = unsafe { w_row.add(boff) };
        // SAFETY: `p` has at least 2 readable bytes for the Q8_0 f16 scale.
        let dw = unsafe { read_q8_scale_f16_hw(p) };
        // SAFETY: `b < nb` within `x_scales`.
        let dx = unsafe { *x_scales.add(b) };
        // SAFETY: Block payloads hold 32 readable `i8` bytes starting at `p + 2` and `x_qs + xoff`.
        let isum = unsafe {
            let qp = p.add(2).cast::<i8>();
            let xp = x_qs.add(xoff);
            let mut s = vdupq_n_s32(0);
            s = vdotq_s32(s, vld1q_s8(qp), vld1q_s8(xp));
            s = vdotq_s32(s, vld1q_s8(qp.add(16)), vld1q_s8(xp.add(16)));
            vaddvq_s32(s)
        };
        acc += (isum as f32) * (dw * dx);
        boff += Q8_0_BLOCK_BYTES;
        xoff += Q8_0_BLOCK_ELEMS;
    }
    acc
}

/// 1x4 DotProd GEMV helper for 4 weight rows and 1 activation row.
#[target_feature(enable = "dotprod")]
#[inline]
// SAFETY: Caller enables ARM dotprod and guarantees all row pointers cover `nb` Q8_0 blocks.
unsafe fn dotprod_gemv_1x4(
    x_scales: *const f32,
    x_qs: *const i8,
    w0: *const u8,
    w1: *const u8,
    w2: *const u8,
    w3: *const u8,
    nb: usize,
) -> float32x4_t {
    let mut acc = vdupq_n_f32(0.0);
    let mut boff = 0usize;
    let mut xoff = 0usize;
    for b in 0..nb {
        // SAFETY: Block pointers stay within caller-validated `nb` blocks.
        let (p0, p1, p2, p3) = unsafe { (w0.add(boff), w1.add(boff), w2.add(boff), w3.add(boff)) };
        // SAFETY: `x_qs` and `x_scales` cover `nb` blocks; `p0..p3` each cover 34 bytes.
        unsafe {
            let xp = x_qs.add(xoff);
            let x0 = vld1q_s8(xp);
            let x1 = vld1q_s8(xp.add(16));
            let dx = *x_scales.add(b);
            let q0 = p0.add(2).cast::<i8>();
            let q1 = p1.add(2).cast::<i8>();
            let q2 = p2.add(2).cast::<i8>();
            let q3 = p3.add(2).cast::<i8>();
            let sums = dotprod_block_x4(
                x0,
                x1,
                vld1q_s8(q0),
                vld1q_s8(q0.add(16)),
                vld1q_s8(q1),
                vld1q_s8(q1.add(16)),
                vld1q_s8(q2),
                vld1q_s8(q2.add(16)),
                vld1q_s8(q3),
                vld1q_s8(q3.add(16)),
            );
            let dw = read_q8_scales_4_f16_hw(p0, p1, p2, p3);
            let sc = vmulq_f32(dw, vdupq_n_f32(dx));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), sc);
        }
        boff += Q8_0_BLOCK_BYTES;
        xoff += Q8_0_BLOCK_ELEMS;
    }
    acc
}

/// 4-row DotProd Q8_0 GEMV (`m == 1`) with hardware `fcvtl` scale decode.
#[target_feature(enable = "dotprod")]
// SAFETY: Caller enables ARM dotprod and bounds-checks buffers for `k = nb * 32` and `[n0..n_end]`.
pub(super) unsafe fn linear_q8_0_dotprod_gemv_4rows(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: `ni + 4 <= n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `w0..w3` lie within caller-validated `w_ptr`.
        let (w1, w2, w3) = unsafe {
            (
                w0.add(row_bytes),
                w0.add(row_bytes * 2),
                w0.add(row_bytes * 3),
            )
        };
        // SAFETY: Caller enables dotprod and row pointers cover `nb` blocks.
        let mut acc = unsafe { dotprod_gemv_1x4(x_scales, x_qs, w0, w1, w2, w3, nb) };
        if let Some(bp) = bias {
            // SAFETY: `ni + 4 <= n_end` within caller-validated `bias`.
            acc = unsafe { vaddq_f32(acc, vld1q_f32(bp.add(ni))) };
        }
        // SAFETY: `ni + 4 <= n_end` within disjoint worker range of `out_ptr`.
        unsafe { vst1q_f32(out_ptr.add(ni), acc) };
        ni += 4;
    }

    while ni < n_end {
        // SAFETY: `ni < n_end` within caller-validated buffers.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni < n_end` when `bias` is `Some`.
        let bv = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        // SAFETY: Caller enables dotprod and row pointers cover `nb` blocks.
        let val = unsafe { dot_q8_0_q8_0_dotprod_hw(x_scales, x_qs, w0, nb) } + bv;
        // SAFETY: `ni < n_end` within disjoint worker range of `out_ptr`.
        unsafe { *out_ptr.add(ni) = val };
        ni += 1;
    }
}

/// 4x4 tiled DotProd Q8_0 GEMM kernel with hardware `fcvtl` scale decode.
/// Loads 4 weight rows once per block and reuses them across 4 activation rows;
/// holds only 4 `float32x4_t` output accumulators.
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller enables ARM dotprod and bounds-checks activation, weight, bias, and output buffers.
pub(super) unsafe fn linear_q8_0_dotprod_gemm_tile(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: `ni + 4 <= n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `w0..w3` lie within caller-validated `w_ptr`.
        let (w1, w2, w3) = unsafe {
            (
                w0.add(row_bytes),
                w0.add(row_bytes * 2),
                w0.add(row_bytes * 3),
            )
        };
        // SAFETY: `ni + 4 <= n_end` when `bias` is `Some`.
        let bvec = unsafe {
            match bias {
                Some(bp) => vld1q_f32(bp.add(ni)),
                None => vdupq_n_f32(0.0),
            }
        };

        let mut mi = 0usize;
        while mi + 4 <= m {
            let (mut acc0, mut acc1, mut acc2, mut acc3) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            // SAFETY: `mi + 4 <= m` within caller-validated `x_qs` and `x_scales`.
            let (x0b, x1b, x2b, x3b, s0b, s1b, s2b, s3b) = unsafe {
                let x0b = x_qs.add(mi * k);
                let s0b = x_scales.add(mi * nb);
                (
                    x0b,
                    x0b.add(k),
                    x0b.add(k * 2),
                    x0b.add(k * 3),
                    s0b,
                    s0b.add(nb),
                    s0b.add(nb * 2),
                    s0b.add(nb * 3),
                )
            };

            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Block pointers stay within caller-validated `nb` blocks.
                unsafe {
                    let p0 = w0.add(boff);
                    let p1 = w1.add(boff);
                    let p2 = w2.add(boff);
                    let p3 = w3.add(boff);
                    let q0 = p0.add(2).cast::<i8>();
                    let q1 = p1.add(2).cast::<i8>();
                    let q2 = p2.add(2).cast::<i8>();
                    let q3 = p3.add(2).cast::<i8>();
                    let w0_0 = vld1q_s8(q0);
                    let w0_1 = vld1q_s8(q0.add(16));
                    let w1_0 = vld1q_s8(q1);
                    let w1_1 = vld1q_s8(q1.add(16));
                    let w2_0 = vld1q_s8(q2);
                    let w2_1 = vld1q_s8(q2.add(16));
                    let w3_0 = vld1q_s8(q3);
                    let w3_1 = vld1q_s8(q3.add(16));
                    let dw = read_q8_scales_4_f16_hw(p0, p1, p2, p3);

                    let xp0 = x0b.add(xoff);
                    let sums0 = dotprod_block_x4(
                        vld1q_s8(xp0),
                        vld1q_s8(xp0.add(16)),
                        w0_0,
                        w0_1,
                        w1_0,
                        w1_1,
                        w2_0,
                        w2_1,
                        w3_0,
                        w3_1,
                    );
                    acc0 = vfmaq_f32(
                        acc0,
                        vcvtq_f32_s32(sums0),
                        vmulq_f32(dw, vdupq_n_f32(*s0b.add(b))),
                    );

                    let xp1 = x1b.add(xoff);
                    let sums1 = dotprod_block_x4(
                        vld1q_s8(xp1),
                        vld1q_s8(xp1.add(16)),
                        w0_0,
                        w0_1,
                        w1_0,
                        w1_1,
                        w2_0,
                        w2_1,
                        w3_0,
                        w3_1,
                    );
                    acc1 = vfmaq_f32(
                        acc1,
                        vcvtq_f32_s32(sums1),
                        vmulq_f32(dw, vdupq_n_f32(*s1b.add(b))),
                    );

                    let xp2 = x2b.add(xoff);
                    let sums2 = dotprod_block_x4(
                        vld1q_s8(xp2),
                        vld1q_s8(xp2.add(16)),
                        w0_0,
                        w0_1,
                        w1_0,
                        w1_1,
                        w2_0,
                        w2_1,
                        w3_0,
                        w3_1,
                    );
                    acc2 = vfmaq_f32(
                        acc2,
                        vcvtq_f32_s32(sums2),
                        vmulq_f32(dw, vdupq_n_f32(*s2b.add(b))),
                    );

                    let xp3 = x3b.add(xoff);
                    let sums3 = dotprod_block_x4(
                        vld1q_s8(xp3),
                        vld1q_s8(xp3.add(16)),
                        w0_0,
                        w0_1,
                        w1_0,
                        w1_1,
                        w2_0,
                        w2_1,
                        w3_0,
                        w3_1,
                    );
                    acc3 = vfmaq_f32(
                        acc3,
                        vcvtq_f32_s32(sums3),
                        vmulq_f32(dw, vdupq_n_f32(*s3b.add(b))),
                    );
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            // SAFETY: Disjoint worker output tile `[mi..mi+4, ni..ni+4]`.
            unsafe {
                let o0 = out_ptr.add(mi * n + ni);
                vst1q_f32(o0, vaddq_f32(acc0, bvec));
                vst1q_f32(o0.add(n), vaddq_f32(acc1, bvec));
                vst1q_f32(o0.add(n * 2), vaddq_f32(acc2, bvec));
                vst1q_f32(o0.add(n * 3), vaddq_f32(acc3, bvec));
            }
            mi += 4;
        }

        while mi < m {
            // SAFETY: Caller enables dotprod; `mi < m` and `ni + 4 <= n_end`.
            let acc = unsafe {
                dotprod_gemv_1x4(x_scales.add(mi * nb), x_qs.add(mi * k), w0, w1, w2, w3, nb)
            };
            // SAFETY: Disjoint worker output slice `[mi, ni..ni+4]`.
            unsafe { vst1q_f32(out_ptr.add(mi * n + ni), vaddq_f32(acc, bvec)) };
            mi += 1;
        }

        ni += 4;
    }

    while ni < n_end {
        // SAFETY: `ni < n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni < n_end` when `bias` is `Some`.
        let bv = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            // SAFETY: Caller enables dotprod; `mi < m`, `ni < n_end`.
            let val = unsafe {
                dot_q8_0_q8_0_dotprod_hw(x_scales.add(mi * nb), x_qs.add(mi * k), w0, nb)
            } + bv;
            // SAFETY: Disjoint worker output element `[mi, ni]`.
            unsafe { *out_ptr.add(mi * n + ni) = val };
        }
        ni += 1;
    }
}

// ============================================================================
// Tier 3 (ARMv8.2-A I8MM + DotProd): 4x4 SMMLA GEMM with 2x4 & 1x4 tails
// ============================================================================

#[inline(always)]
// SAFETY: Baseline ARMv8.0 NEON.
unsafe fn trn_pair_s64(r0: int8x16_t, r1: int8x16_t) -> (int8x16_t, int8x16_t) {
    // SAFETY: `vtrn1q_s64` / `vtrn2q_s64` form `[r0[0..8], r1[0..8]]` and `[r0[8..16], r1[8..16]]`.
    unsafe {
        let a = vreinterpretq_s64_s8(r0);
        let b = vreinterpretq_s64_s8(r1);
        (
            vreinterpretq_s8_s64(vtrn1q_s64(a, b)),
            vreinterpretq_s8_s64(vtrn2q_s64(a, b)),
        )
    }
}

#[target_feature(enable = "i8mm,dotprod")]
#[inline]
// SAFETY: Caller enables ARM i8mm and dotprod.
unsafe fn smmla_s8(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Caller guarantees i8mm is enabled at runtime; `smmla` has no memory side effects.
    unsafe {
        core::arch::asm!(
            "smmla {d:v}.4s, {a:v}.16b, {b:v}.16b",
            d = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// 4x4 tiled I8MM `smmla` Q8_0 GEMM kernel with 2x4 `smmla` and 1x4 `dotprod` tails.
///
/// Armv8.2-A `SMMLA` computes `D[2x2] += A[2x8] * B[8x2]` where `A` is row-major
/// (`[x0[0..8], x1[0..8]]`) and `B` is column-major (`[w0[0..8], w1[0..8]]`).
/// `vtrn1q_s64` / `vtrn2q_s64` form those pairs directly from 16-byte loads with
/// zero repacking memory.
#[target_feature(enable = "i8mm,dotprod")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller enables ARM i8mm and dotprod and bounds-checks activation, weight, bias, and output buffers.
pub(super) unsafe fn linear_q8_0_i8mm_gemm_tile(
    x_scales: *const f32,
    x_qs: *const i8,
    w_ptr: *const u8,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    nb: usize,
    n0: usize,
    n_end: usize,
    out_ptr: *mut f32,
) {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ni = n0;
    while ni + 4 <= n_end {
        // SAFETY: `ni + 4 <= n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `w0..w3` lie within caller-validated `w_ptr`.
        let (w1, w2, w3) = unsafe {
            (
                w0.add(row_bytes),
                w0.add(row_bytes * 2),
                w0.add(row_bytes * 3),
            )
        };
        // SAFETY: `ni + 4 <= n_end` when `bias` is `Some`.
        let (b01, b23) = unsafe {
            match bias {
                Some(bp) => {
                    let bv = vld1q_f32(bp.add(ni));
                    (
                        vcombine_f32(vget_low_f32(bv), vget_low_f32(bv)),
                        vcombine_f32(vget_high_f32(bv), vget_high_f32(bv)),
                    )
                }
                None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
            }
        };

        let mut mi = 0usize;
        while mi + 4 <= m {
            let (mut acc00, mut acc01, mut acc10, mut acc11) = (
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            );
            // SAFETY: `mi + 4 <= m` within caller-validated `x_qs` and `x_scales`.
            let (x0b, x1b, x2b, x3b, s0b, s1b, s2b, s3b) = unsafe {
                let x0b = x_qs.add(mi * k);
                let s0b = x_scales.add(mi * nb);
                (
                    x0b,
                    x0b.add(k),
                    x0b.add(k * 2),
                    x0b.add(k * 3),
                    s0b,
                    s0b.add(nb),
                    s0b.add(nb * 2),
                    s0b.add(nb * 3),
                )
            };

            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Caller enables i8mm and all pointers stay within validated `nb` blocks.
                unsafe {
                    let p0 = w0.add(boff);
                    let p1 = w1.add(boff);
                    let p2 = w2.add(boff);
                    let p3 = w3.add(boff);
                    let q0 = p0.add(2).cast::<i8>();
                    let q1 = p1.add(2).cast::<i8>();
                    let q2 = p2.add(2).cast::<i8>();
                    let q3 = p3.add(2).cast::<i8>();

                    let z = vdupq_n_s32(0);
                    let mut s00 = z;
                    let mut s01 = z;
                    let mut s10 = z;
                    let mut s11 = z;

                    // Process block elements 0..16, then 16..32 to keep peak register pressure low.
                    let (x01_0, x01_1) =
                        trn_pair_s64(vld1q_s8(x0b.add(xoff)), vld1q_s8(x1b.add(xoff)));
                    let (x23_0, x23_1) =
                        trn_pair_s64(vld1q_s8(x2b.add(xoff)), vld1q_s8(x3b.add(xoff)));
                    let (w01_0, w01_1) = trn_pair_s64(vld1q_s8(q0), vld1q_s8(q1));
                    s00 = smmla_s8(smmla_s8(s00, x01_0, w01_0), x01_1, w01_1);
                    s10 = smmla_s8(smmla_s8(s10, x23_0, w01_0), x23_1, w01_1);
                    let (w23_0, w23_1) = trn_pair_s64(vld1q_s8(q2), vld1q_s8(q3));
                    s01 = smmla_s8(smmla_s8(s01, x01_0, w23_0), x01_1, w23_1);
                    s11 = smmla_s8(smmla_s8(s11, x23_0, w23_0), x23_1, w23_1);

                    let xoff_hi = xoff + 16;
                    let (x01_2, x01_3) =
                        trn_pair_s64(vld1q_s8(x0b.add(xoff_hi)), vld1q_s8(x1b.add(xoff_hi)));
                    let (x23_2, x23_3) =
                        trn_pair_s64(vld1q_s8(x2b.add(xoff_hi)), vld1q_s8(x3b.add(xoff_hi)));
                    let (w01_2, w01_3) = trn_pair_s64(vld1q_s8(q0.add(16)), vld1q_s8(q1.add(16)));
                    s00 = smmla_s8(smmla_s8(s00, x01_2, w01_2), x01_3, w01_3);
                    s10 = smmla_s8(smmla_s8(s10, x23_2, w01_2), x23_3, w01_3);
                    let (w23_2, w23_3) = trn_pair_s64(vld1q_s8(q2.add(16)), vld1q_s8(q3.add(16)));
                    s01 = smmla_s8(smmla_s8(s01, x01_2, w23_2), x01_3, w23_3);
                    s11 = smmla_s8(smmla_s8(s11, x23_2, w23_2), x23_3, w23_3);

                    let dw = read_q8_scales_4_f16_hw(p0, p1, p2, p3);
                    let dw01 = vcombine_f32(vget_low_f32(dw), vget_low_f32(dw));
                    let dw23 = vcombine_f32(vget_high_f32(dw), vget_high_f32(dw));
                    let dx01 = vcombine_f32(vdup_n_f32(*s0b.add(b)), vdup_n_f32(*s1b.add(b)));
                    let dx23 = vcombine_f32(vdup_n_f32(*s2b.add(b)), vdup_n_f32(*s3b.add(b)));

                    acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(s00), vmulq_f32(dw01, dx01));
                    acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(s01), vmulq_f32(dw23, dx01));
                    acc10 = vfmaq_f32(acc10, vcvtq_f32_s32(s10), vmulq_f32(dw01, dx23));
                    acc11 = vfmaq_f32(acc11, vcvtq_f32_s32(s11), vmulq_f32(dw23, dx23));
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }

            // SAFETY: Disjoint worker output tile `[mi..mi+4, ni..ni+4]`.
            unsafe {
                acc00 = vaddq_f32(acc00, b01);
                acc01 = vaddq_f32(acc01, b23);
                acc10 = vaddq_f32(acc10, b01);
                acc11 = vaddq_f32(acc11, b23);
                let o0 = out_ptr.add(mi * n + ni);
                vst1_f32(o0, vget_low_f32(acc00));
                vst1_f32(o0.add(2), vget_low_f32(acc01));
                let o1 = o0.add(n);
                vst1_f32(o1, vget_high_f32(acc00));
                vst1_f32(o1.add(2), vget_high_f32(acc01));
                let o2 = o1.add(n);
                vst1_f32(o2, vget_low_f32(acc10));
                vst1_f32(o2.add(2), vget_low_f32(acc11));
                let o3 = o2.add(n);
                vst1_f32(o3, vget_high_f32(acc10));
                vst1_f32(o3.add(2), vget_high_f32(acc11));
            }
            mi += 4;
        }

        // 2x4 `smmla` tail for `m % 4 >= 2`.
        if mi + 2 <= m {
            let (mut acc00, mut acc01) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            // SAFETY: `mi + 2 <= m` within caller-validated `x_qs` and `x_scales`.
            let (x0b, x1b, s0b, s1b) = unsafe {
                let x0b = x_qs.add(mi * k);
                let s0b = x_scales.add(mi * nb);
                (x0b, x0b.add(k), s0b, s0b.add(nb))
            };
            let mut boff = 0usize;
            let mut xoff = 0usize;
            for b in 0..nb {
                // SAFETY: Caller enables i8mm and all pointers stay within validated `nb` blocks.
                unsafe {
                    let p0 = w0.add(boff);
                    let p1 = w1.add(boff);
                    let p2 = w2.add(boff);
                    let p3 = w3.add(boff);
                    let q0 = p0.add(2).cast::<i8>();
                    let q1 = p1.add(2).cast::<i8>();
                    let q2 = p2.add(2).cast::<i8>();
                    let q3 = p3.add(2).cast::<i8>();

                    let z = vdupq_n_s32(0);
                    let (x01_0, x01_1) =
                        trn_pair_s64(vld1q_s8(x0b.add(xoff)), vld1q_s8(x1b.add(xoff)));
                    let (w01_0, w01_1) = trn_pair_s64(vld1q_s8(q0), vld1q_s8(q1));
                    let mut s00 = smmla_s8(smmla_s8(z, x01_0, w01_0), x01_1, w01_1);
                    let (w23_0, w23_1) = trn_pair_s64(vld1q_s8(q2), vld1q_s8(q3));
                    let mut s01 = smmla_s8(smmla_s8(z, x01_0, w23_0), x01_1, w23_1);

                    let xoff_hi = xoff + 16;
                    let (x01_2, x01_3) =
                        trn_pair_s64(vld1q_s8(x0b.add(xoff_hi)), vld1q_s8(x1b.add(xoff_hi)));
                    let (w01_2, w01_3) = trn_pair_s64(vld1q_s8(q0.add(16)), vld1q_s8(q1.add(16)));
                    s00 = smmla_s8(smmla_s8(s00, x01_2, w01_2), x01_3, w01_3);
                    let (w23_2, w23_3) = trn_pair_s64(vld1q_s8(q2.add(16)), vld1q_s8(q3.add(16)));
                    s01 = smmla_s8(smmla_s8(s01, x01_2, w23_2), x01_3, w23_3);

                    let dw = read_q8_scales_4_f16_hw(p0, p1, p2, p3);
                    let dw01 = vcombine_f32(vget_low_f32(dw), vget_low_f32(dw));
                    let dw23 = vcombine_f32(vget_high_f32(dw), vget_high_f32(dw));
                    let dx01 = vcombine_f32(vdup_n_f32(*s0b.add(b)), vdup_n_f32(*s1b.add(b)));
                    acc00 = vfmaq_f32(acc00, vcvtq_f32_s32(s00), vmulq_f32(dw01, dx01));
                    acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(s01), vmulq_f32(dw23, dx01));
                }
                boff += Q8_0_BLOCK_BYTES;
                xoff += Q8_0_BLOCK_ELEMS;
            }
            // SAFETY: Disjoint worker output tile `[mi..mi+2, ni..ni+4]`.
            unsafe {
                acc00 = vaddq_f32(acc00, b01);
                acc01 = vaddq_f32(acc01, b23);
                let o0 = out_ptr.add(mi * n + ni);
                vst1_f32(o0, vget_low_f32(acc00));
                vst1_f32(o0.add(2), vget_low_f32(acc01));
                let o1 = o0.add(n);
                vst1_f32(o1, vget_high_f32(acc00));
                vst1_f32(o1.add(2), vget_high_f32(acc01));
            }
            mi += 2;
        }

        // 1x4 `dotprod` GEMV tail for odd `m`.
        if mi < m {
            // SAFETY: Caller enables dotprod; `mi < m` and `ni + 4 <= n_end`.
            let mut acc = unsafe {
                dotprod_gemv_1x4(x_scales.add(mi * nb), x_qs.add(mi * k), w0, w1, w2, w3, nb)
            };
            if let Some(bp) = bias {
                // SAFETY: `ni + 4 <= n_end` within caller-validated `bias`.
                acc = unsafe { vaddq_f32(acc, vld1q_f32(bp.add(ni))) };
            }
            // SAFETY: Disjoint worker output slice `[mi, ni..ni+4]`.
            unsafe { vst1q_f32(out_ptr.add(mi * n + ni), acc) };
        }

        ni += 4;
    }

    // `n % 4` tail using hardware-scale `dotprod`.
    while ni < n_end {
        // SAFETY: `ni < n_end` within caller-validated `w_ptr`.
        let w0 = unsafe { w_ptr.add(ni * row_bytes) };
        // SAFETY: `ni < n_end` when `bias` is `Some`.
        let bv = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            // SAFETY: Caller enables dotprod; `mi < m`, `ni < n_end`.
            let val = unsafe {
                dot_q8_0_q8_0_dotprod_hw(x_scales.add(mi * nb), x_qs.add(mi * k), w0, nb)
            } + bv;
            // SAFETY: Disjoint worker output element `[mi, ni]`.
            unsafe { *out_ptr.add(mi * n + ni) = val };
        }
        ni += 1;
    }
}

// ============================================================================
// On-device self-check helper
// ============================================================================

/// Verify hardware f16 decode, `quantize_row_q8_0_neon`, and every available
/// AArch64 Q8_0 kernel path (`neon`, `dotprod` if present, `i8mm` if present)
/// directly against `dot_q8_0_q8_0_scalar` / `f16_to_f32`.
#[allow(dead_code)] // Re-export from kernels/mod.rs when wiring phone self-tests.
pub fn self_check_linear_q8_arm() -> Result<Vec<(&'static str, f32)>, String> {
    let mut results = Vec::new();

    // Deterministic xorshift64 PRNG.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn f32(&mut self, lo: f32, hi: f32) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            lo + (hi - lo) * u
        }
    }
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);

    // 1. Hardware f16 decode (single & 4-lane batch).
    let mut f16_cases: Vec<u16> = vec![
        0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF,
    ];
    while f16_cases.len() < 64 {
        let bits = (rng.next_u64() & 0xFFFF) as u16;
        // Skip Inf/NaN encodings.
        if (bits & 0x7C00) != 0x7C00 {
            f16_cases.push(bits);
        }
    }
    let mut f16_max_err = 0.0f32;
    let mut blk_bufs = [[0u8; 2]; 4];
    for chunk in f16_cases.chunks(4) {
        for (i, &bits) in chunk.iter().enumerate() {
            blk_bufs[i] = bits.to_le_bytes();
            // SAFETY: `blk_bufs[i]` has 2 readable bytes.
            let got = unsafe { read_q8_scale_f16_hw(blk_bufs[i].as_ptr()) };
            let want = f16_to_f32(bits);
            let err = (got - want).abs();
            f16_max_err = f16_max_err.max(err);
            if got.to_bits() != want.to_bits() {
                return Err(format!(
                    "f16_hw_decode single mismatch for 0x{bits:04x}: got {got} ({:#x}) vs {want} ({:#x})",
                    got.to_bits(),
                    want.to_bits()
                ));
            }
        }
        if chunk.len() == 4 {
            // SAFETY: Each `blk_bufs[i]` has 2 readable bytes; lane extraction is baseline NEON.
            let v = unsafe {
                read_q8_scales_4_f16_hw(
                    blk_bufs[0].as_ptr(),
                    blk_bufs[1].as_ptr(),
                    blk_bufs[2].as_ptr(),
                    blk_bufs[3].as_ptr(),
                )
            };
            let mut got4 = [0.0f32; 4];
            // SAFETY: `got4` holds 4 writable floats.
            unsafe { vst1q_f32(got4.as_mut_ptr(), v) };
            for i in 0..4 {
                let want = f16_to_f32(chunk[i]);
                let err = (got4[i] - want).abs();
                f16_max_err = f16_max_err.max(err);
                if got4[i].to_bits() != want.to_bits() {
                    return Err(format!(
                        "f16_hw_decode batch[{i}] mismatch for 0x{:04x}: got {} vs {want}",
                        chunk[i], got4[i]
                    ));
                }
            }
        }
    }
    results.push(("f16_hw_decode", f16_max_err));

    // 2. `quantize_row_q8_0_neon` vs `quantize_row_q8_0_scalar` (including all-zero block).
    let q_k = 128usize;
    let q_nb = q_k / Q8_0_BLOCK_ELEMS;
    let mut q_src: Vec<f32> = (0..q_k).map(|_| rng.f32(-4.0, 4.0)).collect();
    q_src[32..64].fill(0.0);
    let mut sc_neon = vec![0.0f32; q_nb];
    let mut qs_neon = vec![0i8; q_k];
    let mut sc_ref = vec![0.0f32; q_nb];
    let mut qs_ref = vec![0i8; q_k];
    // SAFETY: Buffers are sized for `q_nb` blocks of 32 elements.
    unsafe { quantize_row_q8_0_neon(&q_src, &mut sc_neon, &mut qs_neon) };
    quantize_row_q8_0_scalar(&q_src, &mut sc_ref, &mut qs_ref);
    let mut q_scale_err = 0.0f32;
    for b in 0..q_nb {
        let err = (sc_neon[b] - sc_ref[b]).abs();
        q_scale_err = q_scale_err.max(err);
        if err > 1e-6 {
            return Err(format!(
                "quantize_row_q8_0_neon scale mismatch at block {b}: {} vs {}",
                sc_neon[b], sc_ref[b]
            ));
        }
    }
    for i in 0..q_k {
        let diff = (i32::from(qs_neon[i]) - i32::from(qs_ref[i])).abs();
        if diff > 1 {
            return Err(format!(
                "quantize_row_q8_0_neon q mismatch at {i}: {} vs {}",
                qs_neon[i], qs_ref[i]
            ));
        }
    }
    results.push(("quantize_row_q8_0_neon", q_scale_err));

    // Helper to compare any kernel closure against exact scalar Q8_0 x Q8_0 reference.
    let shapes: &[(usize, usize, usize, bool)] = &[
        (1, 96, 13, false),
        (1, 64, 8, true),
        (2, 64, 9, false),
        (4, 64, 8, false),
        (5, 96, 13, false),
        (5, 96, 13, true), // dedicated -128 / +127 edge weights & activations
        (7, 128, 17, false),
    ];

    let mut check_kernel = |label: &'static str,
                            only_m1: Option<bool>,
                            f: &dyn Fn(
        *const f32,
        *const i8,
        *const u8,
        Option<*const f32>,
        usize,
        usize,
        usize,
        usize,
        *mut f32,
    )|
     -> Result<f32, String> {
        let mut max_err = 0.0f32;
        for &(m, k, n, edge) in shapes {
            if let Some(want_m1) = only_m1
                && (m == 1) != want_m1
            {
                continue;
            }
            let nb = k / Q8_0_BLOCK_ELEMS;
            let row_bytes = nb * Q8_0_BLOCK_BYTES;
            let mut x_scales = vec![0.0f32; m * nb];
            let mut x_qs = vec![0i8; m * k];
            let mut w_q8 = vec![0u8; n * row_bytes];
            let bias: Vec<f32> = (0..n).map(|_| rng.f32(-0.5, 0.5)).collect();

            for mi in 0..m {
                for b in 0..nb {
                    x_scales[mi * nb + b] = if edge { 0.125 } else { rng.f32(0.01, 0.25) };
                    for i in 0..Q8_0_BLOCK_ELEMS {
                        x_qs[mi * k + b * Q8_0_BLOCK_ELEMS + i] = if edge {
                            match (mi + b + i) % 4 {
                                0 => -128,
                                1 => 127,
                                2 => -127,
                                _ => 0,
                            }
                        } else {
                            ((rng.next_u64() % 256) as i32 - 128) as i8
                        };
                    }
                }
            }
            for ni in 0..n {
                for b in 0..nb {
                    let off = ni * row_bytes + b * Q8_0_BLOCK_BYTES;
                    let d_bits = if edge {
                        0x3000u16 // 0.125f16
                    } else {
                        siren_core::gguf::quant::f32_to_f16(rng.f32(0.01, 0.25))
                    };
                    let d_bytes = d_bits.to_le_bytes();
                    w_q8[off] = d_bytes[0];
                    w_q8[off + 1] = d_bytes[1];
                    for i in 0..Q8_0_BLOCK_ELEMS {
                        let q = if edge {
                            match (ni + b + i) % 3 {
                                0 => -128i8,
                                1 => 127i8,
                                _ => -1i8,
                            }
                        } else {
                            ((rng.next_u64() % 256) as i32 - 128) as i8
                        };
                        w_q8[off + 2 + i] = q as u8;
                    }
                }
            }

            let mut out = vec![f32::NAN; m * n];
            f(
                x_scales.as_ptr(),
                x_qs.as_ptr(),
                w_q8.as_ptr(),
                Some(bias.as_ptr()),
                m,
                k,
                n,
                nb,
                out.as_mut_ptr(),
            );

            for mi in 0..m {
                for ni in 0..n {
                    let ref_v = dot_q8_0_q8_0_scalar(
                        &x_scales[mi * nb..(mi + 1) * nb],
                        &x_qs[mi * k..(mi + 1) * k],
                        &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                        nb,
                    ) + bias[ni];
                    let got = out[mi * n + ni];
                    let err = (got - ref_v).abs();
                    let tol = 1e-4 * ref_v.abs().max(1.0);
                    if !got.is_finite() || err > tol {
                        return Err(format!(
                            "{label} mismatch (m={m},k={k},n={n},edge={edge}) at ({mi},{ni}): got {got} vs ref {ref_v} (err={err})"
                        ));
                    }
                    max_err = max_err.max(err);
                }
            }
        }
        Ok(max_err)
    };

    // 3. Baseline ARMv8.0 NEON GEMV & GEMM.
    results.push((
        "neon_gemv",
        check_kernel(
            "neon_gemv",
            Some(true),
            &|xs, xq, w, b, _m, _k, n, nb, o| {
                // SAFETY: Buffers allocated and sized in `check_kernel`; NEON is baseline on aarch64.
                unsafe { linear_q8_0_neon_gemv_4rows(xs, xq, w, b, nb, 0, n, o) };
            },
        )?,
    ));
    results.push((
        "neon_gemm",
        check_kernel("neon_gemm", Some(false), &|xs, xq, w, b, m, k, n, nb, o| {
            // SAFETY: Buffers allocated and sized in `check_kernel`; NEON is baseline on aarch64.
            unsafe { linear_q8_0_neon_gemm_tile(xs, xq, w, b, m, k, n, nb, 0, n, o) };
        })?,
    ));

    // 4. DotProd GEMV & GEMM (when supported).
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        results.push((
            "dotprod_gemv",
            check_kernel(
                "dotprod_gemv",
                Some(true),
                &|xs, xq, w, b, _m, _k, n, nb, o| {
                    // SAFETY: `dotprod` detected above; buffers allocated and sized in `check_kernel`.
                    unsafe { linear_q8_0_dotprod_gemv_4rows(xs, xq, w, b, nb, 0, n, o) };
                },
            )?,
        ));
        results.push((
            "dotprod_gemm",
            check_kernel(
                "dotprod_gemm",
                Some(false),
                &|xs, xq, w, b, m, k, n, nb, o| {
                    // SAFETY: `dotprod` detected above; buffers allocated and sized in `check_kernel`.
                    unsafe { linear_q8_0_dotprod_gemm_tile(xs, xq, w, b, m, k, n, nb, 0, n, o) };
                },
            )?,
        ));
    }

    // 5. I8MM GEMM (when supported).
    if std::arch::is_aarch64_feature_detected!("i8mm")
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        results.push((
            "i8mm_gemm",
            check_kernel("i8mm_gemm", Some(false), &|xs, xq, w, b, m, k, n, nb, o| {
                // SAFETY: `i8mm` and `dotprod` detected above; buffers allocated and sized in `check_kernel`.
                unsafe { linear_q8_0_i8mm_gemm_tile(xs, xq, w, b, m, k, n, nb, 0, n, o) };
            })?,
        ));
    }

    Ok(results)
}
