//! Baseline ARMv8.0 NEON and runtime-detected `FEAT_FP16` GEMM/GEMV kernels for `linear_f32`.

use std::arch::aarch64::*;

use crate::pool::CpuPool;

use super::{SendConstPtr, SendMutPtr};

const MR: usize = 4;
const NR: usize = 8;
const MC: usize = 64;
const NC: usize = 64;
const KC: usize = 256;
const FP16_K_CHUNK: usize = 32;
const FP16_MAX_ABS: f32 = 128.0;
const FP16_PROD_BUDGET: f32 = 32_768.0;

#[inline(always)]
// SAFETY: `fcvtn` and `fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory side effects.
unsafe fn cvt_f32x4x2_to_f16x8(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
    let dst: uint16x8_t;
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

#[inline(always)]
// SAFETY: `fcvtn` is a mandatory ARMv8.0 AdvSIMD instruction with no memory side effects.
unsafe fn cvt_f32x4_to_f16x4(v: float32x4_t) -> uint16x4_t {
    let dst: uint16x8_t;
    // SAFETY: `fcvtn` writes the lower 64 bits of `dst`.
    unsafe {
        core::arch::asm!(
            "fcvtn {dst:v}.4h, {v:v}.4s",
            v = in(vreg) v,
            dst = out(vreg) dst,
            options(pure, nomem, nostack),
        );
    }
    // SAFETY: `vget_low_u16` is baseline aarch64 NEON.
    unsafe { vget_low_u16(dst) }
}

/// Pack a `[mb, kc]` slice of `x[m, k]` starting at `(row0, pc)` into `MR * kc`
/// panel layout `[k_off][4]`, zero-padding rows `mb..MR`.
// SAFETY: NEON is baseline on aarch64; caller guarantees `x` covers `(row0 + mb) * k` and `dst` covers `MR * kc`.
unsafe fn pack_a_panel_f32(
    x: *const f32,
    k: usize,
    row0: usize,
    mb: usize,
    pc: usize,
    kc: usize,
    dst: *mut f32,
) {
    // SAFETY: Caller guarantees buffer bounds for `x` and `dst`.
    unsafe {
        let mut r_ptrs = [std::ptr::null::<f32>(); MR];
        for (i, rp) in r_ptrs.iter_mut().enumerate().take(mb) {
            *rp = x.add((row0 + i) * k + pc);
        }
        let zero = vdupq_n_f32(0.0);
        let mut kk = 0usize;
        while kk + 4 <= kc {
            let r0 = if mb > 0 {
                vld1q_f32(r_ptrs[0].add(kk))
            } else {
                zero
            };
            let r1 = if mb > 1 {
                vld1q_f32(r_ptrs[1].add(kk))
            } else {
                zero
            };
            let r2 = if mb > 2 {
                vld1q_f32(r_ptrs[2].add(kk))
            } else {
                zero
            };
            let r3 = if mb > 3 {
                vld1q_f32(r_ptrs[3].add(kk))
            } else {
                zero
            };
            let t0 = vtrnq_f32(r0, r1);
            let t1 = vtrnq_f32(r2, r3);
            let c0 = vcombine_f32(vget_low_f32(t0.0), vget_low_f32(t1.0));
            let c1 = vcombine_f32(vget_low_f32(t0.1), vget_low_f32(t1.1));
            let c2 = vcombine_f32(vget_high_f32(t0.0), vget_high_f32(t1.0));
            let c3 = vcombine_f32(vget_high_f32(t0.1), vget_high_f32(t1.1));
            vst1q_f32(dst.add(kk * MR), c0);
            vst1q_f32(dst.add((kk + 1) * MR), c1);
            vst1q_f32(dst.add((kk + 2) * MR), c2);
            vst1q_f32(dst.add((kk + 3) * MR), c3);
            kk += 4;
        }
        while kk < kc {
            let dp = dst.add(kk * MR);
            for i in 0..MR {
                *dp.add(i) = if i < mb { *r_ptrs[i].add(kk) } else { 0.0 };
            }
            kk += 1;
        }
    }
}

/// Pack an `[nb, kc]` slice of `w[n, k]` starting at `(col0, pc)` into `NR * kc`
/// panel layout `[k_off][8]`, zero-padding rows `nb..NR`.
// SAFETY: NEON is baseline on aarch64; caller guarantees `w` covers `(col0 + nb) * k` and `dst` covers `NR * kc`.
unsafe fn pack_b_panel_f32(
    w: *const f32,
    k: usize,
    col0: usize,
    nb: usize,
    pc: usize,
    kc: usize,
    dst: *mut f32,
) {
    // SAFETY: Caller guarantees buffer bounds for `w` and `dst`.
    unsafe {
        let mut r_ptrs = [std::ptr::null::<f32>(); NR];
        for (i, rp) in r_ptrs.iter_mut().enumerate().take(nb) {
            *rp = w.add((col0 + i) * k + pc);
        }
        let zero = vdupq_n_f32(0.0);
        let mut kk = 0usize;
        while kk + 4 <= kc {
            let r0 = if nb > 0 {
                vld1q_f32(r_ptrs[0].add(kk))
            } else {
                zero
            };
            let r1 = if nb > 1 {
                vld1q_f32(r_ptrs[1].add(kk))
            } else {
                zero
            };
            let r2 = if nb > 2 {
                vld1q_f32(r_ptrs[2].add(kk))
            } else {
                zero
            };
            let r3 = if nb > 3 {
                vld1q_f32(r_ptrs[3].add(kk))
            } else {
                zero
            };
            let r4 = if nb > 4 {
                vld1q_f32(r_ptrs[4].add(kk))
            } else {
                zero
            };
            let r5 = if nb > 5 {
                vld1q_f32(r_ptrs[5].add(kk))
            } else {
                zero
            };
            let r6 = if nb > 6 {
                vld1q_f32(r_ptrs[6].add(kk))
            } else {
                zero
            };
            let r7 = if nb > 7 {
                vld1q_f32(r_ptrs[7].add(kk))
            } else {
                zero
            };

            let t0 = vtrnq_f32(r0, r1);
            let t1 = vtrnq_f32(r2, r3);
            let t2 = vtrnq_f32(r4, r5);
            let t3 = vtrnq_f32(r6, r7);

            vst1q_f32(
                dst.add(kk * NR),
                vcombine_f32(vget_low_f32(t0.0), vget_low_f32(t1.0)),
            );
            vst1q_f32(
                dst.add(kk * NR + 4),
                vcombine_f32(vget_low_f32(t2.0), vget_low_f32(t3.0)),
            );
            vst1q_f32(
                dst.add((kk + 1) * NR),
                vcombine_f32(vget_low_f32(t0.1), vget_low_f32(t1.1)),
            );
            vst1q_f32(
                dst.add((kk + 1) * NR + 4),
                vcombine_f32(vget_low_f32(t2.1), vget_low_f32(t3.1)),
            );
            vst1q_f32(
                dst.add((kk + 2) * NR),
                vcombine_f32(vget_high_f32(t0.0), vget_high_f32(t1.0)),
            );
            vst1q_f32(
                dst.add((kk + 2) * NR + 4),
                vcombine_f32(vget_high_f32(t2.0), vget_high_f32(t3.0)),
            );
            vst1q_f32(
                dst.add((kk + 3) * NR),
                vcombine_f32(vget_high_f32(t0.1), vget_high_f32(t1.1)),
            );
            vst1q_f32(
                dst.add((kk + 3) * NR + 4),
                vcombine_f32(vget_high_f32(t2.1), vget_high_f32(t3.1)),
            );
            kk += 4;
        }
        while kk < kc {
            let dp = dst.add(kk * NR);
            for i in 0..NR {
                *dp.add(i) = if i < nb { *r_ptrs[i].add(kk) } else { 0.0 };
            }
            kk += 1;
        }
    }
}

/// Pack a `[mb, kc]` slice of `x[m, k]` to FP16 panel `[k_off][4]`, returning
/// `(all_ok, max_abs)`. `all_ok` is false if any value is non-finite or `|v| > 128.0`.
// SAFETY: NEON and `fcvtn`/`fcvtn2` are baseline on aarch64; caller guarantees buffer bounds.
unsafe fn pack_a_panel_f16_checked(
    x: *const f32,
    k: usize,
    row0: usize,
    mb: usize,
    pc: usize,
    kc: usize,
    dst: *mut u16,
) -> (bool, f32) {
    // SAFETY: Caller guarantees buffer bounds for `x` and `dst`.
    unsafe {
        let mut r_ptrs = [std::ptr::null::<f32>(); MR];
        for (i, rp) in r_ptrs.iter_mut().enumerate().take(mb) {
            *rp = x.add((row0 + i) * k + pc);
        }
        let zero = vdupq_n_f32(0.0);
        let v_limit = vdupq_n_f32(FP16_MAX_ABS);
        let mut ok_mask = vdupq_n_u32(u32::MAX);
        let mut max_v = vdupq_n_f32(0.0);
        let mut all_ok_scalar = true;
        let mut max_scalar = 0.0f32;

        let mut kk = 0usize;
        while kk + 4 <= kc {
            let r0 = if mb > 0 {
                vld1q_f32(r_ptrs[0].add(kk))
            } else {
                zero
            };
            let r1 = if mb > 1 {
                vld1q_f32(r_ptrs[1].add(kk))
            } else {
                zero
            };
            let r2 = if mb > 2 {
                vld1q_f32(r_ptrs[2].add(kk))
            } else {
                zero
            };
            let r3 = if mb > 3 {
                vld1q_f32(r_ptrs[3].add(kk))
            } else {
                zero
            };

            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r0, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r1, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r2, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r3, v_limit));
            max_v = vmaxq_f32(max_v, vabsq_f32(r0));
            max_v = vmaxq_f32(max_v, vabsq_f32(r1));
            max_v = vmaxq_f32(max_v, vabsq_f32(r2));
            max_v = vmaxq_f32(max_v, vabsq_f32(r3));

            let t0 = vtrnq_f32(r0, r1);
            let t1 = vtrnq_f32(r2, r3);
            let c0 = vcombine_f32(vget_low_f32(t0.0), vget_low_f32(t1.0));
            let c1 = vcombine_f32(vget_low_f32(t0.1), vget_low_f32(t1.1));
            let c2 = vcombine_f32(vget_high_f32(t0.0), vget_high_f32(t1.0));
            let c3 = vcombine_f32(vget_high_f32(t0.1), vget_high_f32(t1.1));
            vst1q_u16(dst.add(kk * MR), cvt_f32x4x2_to_f16x8(c0, c1));
            vst1q_u16(dst.add((kk + 2) * MR), cvt_f32x4x2_to_f16x8(c2, c3));
            kk += 4;
        }
        while kk < kc {
            let mut vals = [0.0f32; MR];
            for i in 0..mb {
                let v = *r_ptrs[i].add(kk);
                if !(v.is_finite() && v.abs() <= FP16_MAX_ABS) {
                    all_ok_scalar = false;
                } else if v.abs() > max_scalar {
                    max_scalar = v.abs();
                }
                vals[i] = v;
            }
            let h = cvt_f32x4_to_f16x4(vld1q_f32(vals.as_ptr()));
            vst1_u16(dst.add(kk * MR), h);
            kk += 1;
        }

        let ok = all_ok_scalar && vminvq_u32(ok_mask) != 0;
        let max_abs = vmaxvq_f32(max_v).max(max_scalar);
        (ok && max_abs <= FP16_MAX_ABS, max_abs)
    }
}

/// Pack an `[nb, kc]` slice of `w[n, k]` to FP16 panel `[k_off][8]`, returning
/// `(all_ok, max_abs)`. `all_ok` is false if any value is non-finite or `|v| > 128.0`.
// SAFETY: NEON and `fcvtn`/`fcvtn2` are baseline on aarch64; caller guarantees buffer bounds.
unsafe fn pack_b_panel_f16_checked(
    w: *const f32,
    k: usize,
    col0: usize,
    nb: usize,
    pc: usize,
    kc: usize,
    dst: *mut u16,
) -> (bool, f32) {
    // SAFETY: Caller guarantees buffer bounds for `w` and `dst`.
    unsafe {
        let mut r_ptrs = [std::ptr::null::<f32>(); NR];
        for (i, rp) in r_ptrs.iter_mut().enumerate().take(nb) {
            *rp = w.add((col0 + i) * k + pc);
        }
        let zero = vdupq_n_f32(0.0);
        let v_limit = vdupq_n_f32(FP16_MAX_ABS);
        let mut ok_mask = vdupq_n_u32(u32::MAX);
        let mut max_v = vdupq_n_f32(0.0);
        let mut all_ok_scalar = true;
        let mut max_scalar = 0.0f32;

        let mut kk = 0usize;
        while kk + 4 <= kc {
            let r0 = if nb > 0 {
                vld1q_f32(r_ptrs[0].add(kk))
            } else {
                zero
            };
            let r1 = if nb > 1 {
                vld1q_f32(r_ptrs[1].add(kk))
            } else {
                zero
            };
            let r2 = if nb > 2 {
                vld1q_f32(r_ptrs[2].add(kk))
            } else {
                zero
            };
            let r3 = if nb > 3 {
                vld1q_f32(r_ptrs[3].add(kk))
            } else {
                zero
            };
            let r4 = if nb > 4 {
                vld1q_f32(r_ptrs[4].add(kk))
            } else {
                zero
            };
            let r5 = if nb > 5 {
                vld1q_f32(r_ptrs[5].add(kk))
            } else {
                zero
            };
            let r6 = if nb > 6 {
                vld1q_f32(r_ptrs[6].add(kk))
            } else {
                zero
            };
            let r7 = if nb > 7 {
                vld1q_f32(r_ptrs[7].add(kk))
            } else {
                zero
            };

            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r0, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r1, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r2, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r3, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r4, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r5, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r6, v_limit));
            ok_mask = vandq_u32(ok_mask, vcaleq_f32(r7, v_limit));

            max_v = vmaxq_f32(max_v, vabsq_f32(r0));
            max_v = vmaxq_f32(max_v, vabsq_f32(r1));
            max_v = vmaxq_f32(max_v, vabsq_f32(r2));
            max_v = vmaxq_f32(max_v, vabsq_f32(r3));
            max_v = vmaxq_f32(max_v, vabsq_f32(r4));
            max_v = vmaxq_f32(max_v, vabsq_f32(r5));
            max_v = vmaxq_f32(max_v, vabsq_f32(r6));
            max_v = vmaxq_f32(max_v, vabsq_f32(r7));

            let t0 = vtrnq_f32(r0, r1);
            let t1 = vtrnq_f32(r2, r3);
            let t2 = vtrnq_f32(r4, r5);
            let t3 = vtrnq_f32(r6, r7);

            let c0l = vcombine_f32(vget_low_f32(t0.0), vget_low_f32(t1.0));
            let c0h = vcombine_f32(vget_low_f32(t2.0), vget_low_f32(t3.0));
            let c1l = vcombine_f32(vget_low_f32(t0.1), vget_low_f32(t1.1));
            let c1h = vcombine_f32(vget_low_f32(t2.1), vget_low_f32(t3.1));
            let c2l = vcombine_f32(vget_high_f32(t0.0), vget_high_f32(t1.0));
            let c2h = vcombine_f32(vget_high_f32(t2.0), vget_high_f32(t3.0));
            let c3l = vcombine_f32(vget_high_f32(t0.1), vget_high_f32(t1.1));
            let c3h = vcombine_f32(vget_high_f32(t2.1), vget_high_f32(t3.1));

            vst1q_u16(dst.add(kk * NR), cvt_f32x4x2_to_f16x8(c0l, c0h));
            vst1q_u16(dst.add((kk + 1) * NR), cvt_f32x4x2_to_f16x8(c1l, c1h));
            vst1q_u16(dst.add((kk + 2) * NR), cvt_f32x4x2_to_f16x8(c2l, c2h));
            vst1q_u16(dst.add((kk + 3) * NR), cvt_f32x4x2_to_f16x8(c3l, c3h));
            kk += 4;
        }
        while kk < kc {
            let mut vals = [0.0f32; NR];
            for i in 0..nb {
                let v = *r_ptrs[i].add(kk);
                if !(v.is_finite() && v.abs() <= FP16_MAX_ABS) {
                    all_ok_scalar = false;
                } else if v.abs() > max_scalar {
                    max_scalar = v.abs();
                }
                vals[i] = v;
            }
            let lo = vld1q_f32(vals.as_ptr());
            let hi = vld1q_f32(vals.as_ptr().add(4));
            vst1q_u16(dst.add(kk * NR), cvt_f32x4x2_to_f16x8(lo, hi));
            kk += 1;
        }

        let ok = all_ok_scalar && vminvq_u32(ok_mask) != 0;
        let max_abs = vmaxvq_f32(max_v).max(max_scalar);
        (ok && max_abs <= FP16_MAX_ABS, max_abs)
    }
}

/// Write or accumulate a `4x8` tile of `float32x4_t` accumulators into `out`.
#[inline(always)]
// SAFETY: NEON is baseline on aarch64; caller guarantees `out_ptr` covers `[mb, nb]` at stride `ldc`.
unsafe fn store_4x8_tile(
    acc: [[float32x4_t; 2]; MR],
    out_ptr: *mut f32,
    ldc: usize,
    mb: usize,
    nb: usize,
    bias_ptr: Option<*const f32>,
    first_k: bool,
) {
    // SAFETY: Caller guarantees output and optional bias bounds.
    unsafe {
        if mb == MR && nb == NR {
            if first_k {
                let (b0, b1) = match bias_ptr {
                    Some(bp) => (vld1q_f32(bp), vld1q_f32(bp.add(4))),
                    None => (vdupq_n_f32(0.0), vdupq_n_f32(0.0)),
                };
                for r in 0..MR {
                    let op = out_ptr.add(r * ldc);
                    vst1q_f32(op, vaddq_f32(acc[r][0], b0));
                    vst1q_f32(op.add(4), vaddq_f32(acc[r][1], b1));
                }
            } else {
                for r in 0..MR {
                    let op = out_ptr.add(r * ldc);
                    vst1q_f32(op, vaddq_f32(vld1q_f32(op), acc[r][0]));
                    vst1q_f32(op.add(4), vaddq_f32(vld1q_f32(op.add(4)), acc[r][1]));
                }
            }
            return;
        }
        let mut tmp = [[0.0f32; NR]; MR];
        for r in 0..mb {
            vst1q_f32(tmp[r].as_mut_ptr(), acc[r][0]);
            vst1q_f32(tmp[r].as_mut_ptr().add(4), acc[r][1]);
            let op = out_ptr.add(r * ldc);
            if first_k {
                match bias_ptr {
                    Some(bp) => {
                        for c in 0..nb {
                            *op.add(c) = tmp[r][c] + *bp.add(c);
                        }
                    }
                    None => {
                        for c in 0..nb {
                            *op.add(c) = tmp[r][c];
                        }
                    }
                }
            } else {
                for c in 0..nb {
                    *op.add(c) += tmp[r][c];
                }
            }
        }
    }
}

/// ARMv8.0 baseline NEON `4x8` (4 `m` rows x 8 `n` cols) micro-kernel using indexed lane FMAs.
// SAFETY: NEON is baseline on aarch64; caller guarantees `ap` covers `MR * kc`, `bp` covers `NR * kc`, and `out_ptr` covers `[mb, nb]` at stride `ldc`.
unsafe fn ukernel_4x8_f32(
    ap: *const f32,
    bp: *const f32,
    kc: usize,
    out_ptr: *mut f32,
    ldc: usize,
    mb: usize,
    nb: usize,
    bias_ptr: Option<*const f32>,
    first_k: bool,
) {
    // SAFETY: Caller guarantees bounds for `ap`, `bp`, `out_ptr`, and optional `bias_ptr`.
    unsafe {
        let mut c00 = vdupq_n_f32(0.0);
        let mut c01 = vdupq_n_f32(0.0);
        let mut c10 = vdupq_n_f32(0.0);
        let mut c11 = vdupq_n_f32(0.0);
        let mut c20 = vdupq_n_f32(0.0);
        let mut c21 = vdupq_n_f32(0.0);
        let mut c30 = vdupq_n_f32(0.0);
        let mut c31 = vdupq_n_f32(0.0);

        let mut p_a = ap;
        let mut p_b = bp;
        let mut kk = 0usize;
        while kk + 2 <= kc {
            let va0 = vld1q_f32(p_a);
            let vb00 = vld1q_f32(p_b);
            let vb01 = vld1q_f32(p_b.add(4));
            c00 = vfmaq_laneq_f32::<0>(c00, vb00, va0);
            c01 = vfmaq_laneq_f32::<0>(c01, vb01, va0);
            c10 = vfmaq_laneq_f32::<1>(c10, vb00, va0);
            c11 = vfmaq_laneq_f32::<1>(c11, vb01, va0);
            c20 = vfmaq_laneq_f32::<2>(c20, vb00, va0);
            c21 = vfmaq_laneq_f32::<2>(c21, vb01, va0);
            c30 = vfmaq_laneq_f32::<3>(c30, vb00, va0);
            c31 = vfmaq_laneq_f32::<3>(c31, vb01, va0);

            let va1 = vld1q_f32(p_a.add(MR));
            let vb10 = vld1q_f32(p_b.add(NR));
            let vb11 = vld1q_f32(p_b.add(NR + 4));
            c00 = vfmaq_laneq_f32::<0>(c00, vb10, va1);
            c01 = vfmaq_laneq_f32::<0>(c01, vb11, va1);
            c10 = vfmaq_laneq_f32::<1>(c10, vb10, va1);
            c11 = vfmaq_laneq_f32::<1>(c11, vb11, va1);
            c20 = vfmaq_laneq_f32::<2>(c20, vb10, va1);
            c21 = vfmaq_laneq_f32::<2>(c21, vb11, va1);
            c30 = vfmaq_laneq_f32::<3>(c30, vb10, va1);
            c31 = vfmaq_laneq_f32::<3>(c31, vb11, va1);

            p_a = p_a.add(MR * 2);
            p_b = p_b.add(NR * 2);
            kk += 2;
        }
        if kk < kc {
            let va0 = vld1q_f32(p_a);
            let vb00 = vld1q_f32(p_b);
            let vb01 = vld1q_f32(p_b.add(4));
            c00 = vfmaq_laneq_f32::<0>(c00, vb00, va0);
            c01 = vfmaq_laneq_f32::<0>(c01, vb01, va0);
            c10 = vfmaq_laneq_f32::<1>(c10, vb00, va0);
            c11 = vfmaq_laneq_f32::<1>(c11, vb01, va0);
            c20 = vfmaq_laneq_f32::<2>(c20, vb00, va0);
            c21 = vfmaq_laneq_f32::<2>(c21, vb01, va0);
            c30 = vfmaq_laneq_f32::<3>(c30, vb00, va0);
            c31 = vfmaq_laneq_f32::<3>(c31, vb01, va0);
        }

        store_4x8_tile(
            [[c00, c01], [c10, c11], [c20, c21], [c30, c31]],
            out_ptr,
            ldc,
            mb,
            nb,
            bias_ptr,
            first_k,
        );
    }
}

/// Runtime-detected `FEAT_FP16` `4x8` micro-kernel widening FP16 accumulators
/// into FP32 every `FP16_K_CHUNK` steps via `fcvtl`/`fcvtl2` + `fadd .4s`.
#[target_feature(enable = "fp16")]
// SAFETY: Caller verified `is_aarch64_feature_detected!("fp16")`, bounded panel values to avoid
// FP16 accumulator overflow, and guaranteed buffer bounds for `ap`, `bp`, `out_ptr`, and `bias_ptr`.
unsafe fn ukernel_4x8_fp16(
    ap: *const u16,
    bp: *const u16,
    kc: usize,
    out_ptr: *mut f32,
    ldc: usize,
    mb: usize,
    nb: usize,
    bias_ptr: Option<*const f32>,
    first_k: bool,
) {
    // SAFETY: Feature check and buffer bounds are guaranteed by caller preconditions.
    unsafe {
        let mut f0l = vdupq_n_f32(0.0);
        let mut f0h = vdupq_n_f32(0.0);
        let mut f1l = vdupq_n_f32(0.0);
        let mut f1h = vdupq_n_f32(0.0);
        let mut f2l = vdupq_n_f32(0.0);
        let mut f2h = vdupq_n_f32(0.0);
        let mut f3l = vdupq_n_f32(0.0);
        let mut f3h = vdupq_n_f32(0.0);

        let mut p_a = ap;
        let mut p_b = bp;
        let mut k_rem = kc;

        while k_rem > 0 {
            let chunk = k_rem.min(FP16_K_CHUNK);
            let mut acc0 = vdupq_n_u16(0);
            let mut acc1 = vdupq_n_u16(0);
            let mut acc2 = vdupq_n_u16(0);
            let mut acc3 = vdupq_n_u16(0);

            let mut pairs = chunk / 2;
            while pairs > 0 {
                let va = vld1q_u16(p_a);
                let vb0 = vld1q_u16(p_b);
                let vb1 = vld1q_u16(p_b.add(NR));
                // SAFETY: `FEAT_FP16` is enabled on this function and `va` is pinned to `vreg_low16` (v0..v15).
                core::arch::asm!(
                    "fmla {acc0:v}.8h, {b0:v}.8h, {a:v}.h[0]",
                    "fmla {acc1:v}.8h, {b0:v}.8h, {a:v}.h[1]",
                    "fmla {acc2:v}.8h, {b0:v}.8h, {a:v}.h[2]",
                    "fmla {acc3:v}.8h, {b0:v}.8h, {a:v}.h[3]",
                    "fmla {acc0:v}.8h, {b1:v}.8h, {a:v}.h[4]",
                    "fmla {acc1:v}.8h, {b1:v}.8h, {a:v}.h[5]",
                    "fmla {acc2:v}.8h, {b1:v}.8h, {a:v}.h[6]",
                    "fmla {acc3:v}.8h, {b1:v}.8h, {a:v}.h[7]",
                    acc0 = inout(vreg) acc0,
                    acc1 = inout(vreg) acc1,
                    acc2 = inout(vreg) acc2,
                    acc3 = inout(vreg) acc3,
                    b0 = in(vreg) vb0,
                    b1 = in(vreg) vb1,
                    a = in(vreg_low16) va,
                    options(pure, nomem, nostack),
                );
                p_a = p_a.add(MR * 2);
                p_b = p_b.add(NR * 2);
                pairs -= 1;
            }
            if (chunk & 1) != 0 {
                let va = vcombine_u16(vld1_u16(p_a), vdup_n_u16(0));
                let vb0 = vld1q_u16(p_b);
                // SAFETY: `FEAT_FP16` is enabled on this function and `va` is pinned to `vreg_low16` (v0..v15).
                core::arch::asm!(
                    "fmla {acc0:v}.8h, {b0:v}.8h, {a:v}.h[0]",
                    "fmla {acc1:v}.8h, {b0:v}.8h, {a:v}.h[1]",
                    "fmla {acc2:v}.8h, {b0:v}.8h, {a:v}.h[2]",
                    "fmla {acc3:v}.8h, {b0:v}.8h, {a:v}.h[3]",
                    acc0 = inout(vreg) acc0,
                    acc1 = inout(vreg) acc1,
                    acc2 = inout(vreg) acc2,
                    acc3 = inout(vreg) acc3,
                    b0 = in(vreg) vb0,
                    a = in(vreg_low16) va,
                    options(pure, nomem, nostack),
                );
                p_a = p_a.add(MR);
                p_b = p_b.add(NR);
            }

            // Widen FP16 chunk accumulators to FP32 via `fcvtl`/`fcvtl2` + `fadd .4s`.
            // SAFETY: `fcvtl`, `fcvtl2`, and `fadd` are mandatory ARMv8.0 AdvSIMD instructions.
            core::arch::asm!(
                "fcvtl  {tlo:v}.4s, {acc:v}.4h",
                "fcvtl2 {thi:v}.4s, {acc:v}.8h",
                "fadd   {fl:v}.4s, {fl:v}.4s, {tlo:v}.4s",
                "fadd   {fh:v}.4s, {fh:v}.4s, {thi:v}.4s",
                acc = in(vreg) acc0,
                fl = inout(vreg) f0l,
                fh = inout(vreg) f0h,
                tlo = out(vreg) _,
                thi = out(vreg) _,
                options(pure, nomem, nostack),
            );
            // SAFETY: `fcvtl`, `fcvtl2`, and `fadd` are mandatory ARMv8.0 AdvSIMD instructions.
            core::arch::asm!(
                "fcvtl  {tlo:v}.4s, {acc:v}.4h",
                "fcvtl2 {thi:v}.4s, {acc:v}.8h",
                "fadd   {fl:v}.4s, {fl:v}.4s, {tlo:v}.4s",
                "fadd   {fh:v}.4s, {fh:v}.4s, {thi:v}.4s",
                acc = in(vreg) acc1,
                fl = inout(vreg) f1l,
                fh = inout(vreg) f1h,
                tlo = out(vreg) _,
                thi = out(vreg) _,
                options(pure, nomem, nostack),
            );
            // SAFETY: `fcvtl`, `fcvtl2`, and `fadd` are mandatory ARMv8.0 AdvSIMD instructions.
            core::arch::asm!(
                "fcvtl  {tlo:v}.4s, {acc:v}.4h",
                "fcvtl2 {thi:v}.4s, {acc:v}.8h",
                "fadd   {fl:v}.4s, {fl:v}.4s, {tlo:v}.4s",
                "fadd   {fh:v}.4s, {fh:v}.4s, {thi:v}.4s",
                acc = in(vreg) acc2,
                fl = inout(vreg) f2l,
                fh = inout(vreg) f2h,
                tlo = out(vreg) _,
                thi = out(vreg) _,
                options(pure, nomem, nostack),
            );
            // SAFETY: `fcvtl`, `fcvtl2`, and `fadd` are mandatory ARMv8.0 AdvSIMD instructions.
            core::arch::asm!(
                "fcvtl  {tlo:v}.4s, {acc:v}.4h",
                "fcvtl2 {thi:v}.4s, {acc:v}.8h",
                "fadd   {fl:v}.4s, {fl:v}.4s, {tlo:v}.4s",
                "fadd   {fh:v}.4s, {fh:v}.4s, {thi:v}.4s",
                acc = in(vreg) acc3,
                fl = inout(vreg) f3l,
                fh = inout(vreg) f3h,
                tlo = out(vreg) _,
                thi = out(vreg) _,
                options(pure, nomem, nostack),
            );

            k_rem -= chunk;
        }

        store_4x8_tile(
            [[f0l, f0h], [f1l, f1h], [f2l, f2h], [f3l, f3h]],
            out_ptr,
            ldc,
            mb,
            nb,
            bias_ptr,
            first_k,
        );
    }
}

/// Efficient `m == 1` GEMV processing 4 weight rows at a time reusing `x`.
// SAFETY: NEON is baseline on aarch64; caller guarantees buffer bounds for `x`, `w`, `bias`, and `out`.
unsafe fn matvec_f32_neon_range(
    x: *const f32,
    w: *const f32,
    bias: Option<*const f32>,
    k: usize,
    n0: usize,
    n_end: usize,
    out: *mut f32,
) {
    // SAFETY: Caller guarantees bounds for all pointers across `0..k` and `n0..n_end`.
    unsafe {
        let mut ni = n0;
        while ni + 4 <= n_end {
            let w0 = w.add(ni * k);
            let w1 = w0.add(k);
            let w2 = w1.add(k);
            let w3 = w2.add(k);
            let mut a0_0 = vdupq_n_f32(0.0);
            let mut a0_1 = vdupq_n_f32(0.0);
            let mut a1_0 = vdupq_n_f32(0.0);
            let mut a1_1 = vdupq_n_f32(0.0);
            let mut a2_0 = vdupq_n_f32(0.0);
            let mut a2_1 = vdupq_n_f32(0.0);
            let mut a3_0 = vdupq_n_f32(0.0);
            let mut a3_1 = vdupq_n_f32(0.0);

            let mut kk = 0usize;
            while kk + 8 <= k {
                let vx0 = vld1q_f32(x.add(kk));
                let vx1 = vld1q_f32(x.add(kk + 4));
                a0_0 = vfmaq_f32(a0_0, vx0, vld1q_f32(w0.add(kk)));
                a0_1 = vfmaq_f32(a0_1, vx1, vld1q_f32(w0.add(kk + 4)));
                a1_0 = vfmaq_f32(a1_0, vx0, vld1q_f32(w1.add(kk)));
                a1_1 = vfmaq_f32(a1_1, vx1, vld1q_f32(w1.add(kk + 4)));
                a2_0 = vfmaq_f32(a2_0, vx0, vld1q_f32(w2.add(kk)));
                a2_1 = vfmaq_f32(a2_1, vx1, vld1q_f32(w2.add(kk + 4)));
                a3_0 = vfmaq_f32(a3_0, vx0, vld1q_f32(w3.add(kk)));
                a3_1 = vfmaq_f32(a3_1, vx1, vld1q_f32(w3.add(kk + 4)));
                kk += 8;
            }
            if kk + 4 <= k {
                let vx0 = vld1q_f32(x.add(kk));
                a0_0 = vfmaq_f32(a0_0, vx0, vld1q_f32(w0.add(kk)));
                a1_0 = vfmaq_f32(a1_0, vx0, vld1q_f32(w1.add(kk)));
                a2_0 = vfmaq_f32(a2_0, vx0, vld1q_f32(w2.add(kk)));
                a3_0 = vfmaq_f32(a3_0, vx0, vld1q_f32(w3.add(kk)));
                kk += 4;
            }

            let mut y0 = vaddvq_f32(vaddq_f32(a0_0, a0_1));
            let mut y1 = vaddvq_f32(vaddq_f32(a1_0, a1_1));
            let mut y2 = vaddvq_f32(vaddq_f32(a2_0, a2_1));
            let mut y3 = vaddvq_f32(vaddq_f32(a3_0, a3_1));

            while kk < k {
                let sx = *x.add(kk);
                y0 += sx * *w0.add(kk);
                y1 += sx * *w1.add(kk);
                y2 += sx * *w2.add(kk);
                y3 += sx * *w3.add(kk);
                kk += 1;
            }
            if let Some(bp) = bias {
                y0 += *bp.add(ni);
                y1 += *bp.add(ni + 1);
                y2 += *bp.add(ni + 2);
                y3 += *bp.add(ni + 3);
            }
            *out.add(ni) = y0;
            *out.add(ni + 1) = y1;
            *out.add(ni + 2) = y2;
            *out.add(ni + 3) = y3;
            ni += 4;
        }
        while ni < n_end {
            let w0 = w.add(ni * k);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut kk = 0usize;
            while kk + 8 <= k {
                a0 = vfmaq_f32(a0, vld1q_f32(x.add(kk)), vld1q_f32(w0.add(kk)));
                a1 = vfmaq_f32(a1, vld1q_f32(x.add(kk + 4)), vld1q_f32(w0.add(kk + 4)));
                kk += 8;
            }
            if kk + 4 <= k {
                a0 = vfmaq_f32(a0, vld1q_f32(x.add(kk)), vld1q_f32(w0.add(kk)));
                kk += 4;
            }
            let mut y0 = vaddvq_f32(vaddq_f32(a0, a1));
            while kk < k {
                y0 += *x.add(kk) * *w0.add(kk);
                kk += 1;
            }
            if let Some(bp) = bias {
                y0 += *bp.add(ni);
            }
            *out.add(ni) = y0;
            ni += 1;
        }
    }
}

/// Blocked ARMv8.0 NEON GEMM over column range `n0..n_end`.
// SAFETY: NEON is baseline on aarch64; caller guarantees valid buffer bounds and disjoint `n0..n_end`.
unsafe fn linear_f32_neon_range(
    x: *const f32,
    w: *const f32,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out: *mut f32,
) {
    let mut a_pack = vec![0.0f32; MC.min(m).div_ceil(MR) * MR * KC.min(k.max(1))];
    let mut b_pack = vec![0.0f32; NC.min(n_end - n0).div_ceil(NR) * NR * KC.min(k.max(1))];

    let mut jc = n0;
    while jc < n_end {
        let nc = (n_end - jc).min(NC);
        let n_panels = nc.div_ceil(NR);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC);
            let first_k = pc == 0;
            let b_panel_stride = NR * kc;
            for jp in 0..n_panels {
                let col_off = jp * NR;
                let nb = (nc - col_off).min(NR);
                // SAFETY: `b_pack` holds `n_panels * NR * kc` elements; `w` covers `[n, k]`.
                unsafe {
                    pack_b_panel_f32(
                        w,
                        k,
                        jc + col_off,
                        nb,
                        pc,
                        kc,
                        b_pack.as_mut_ptr().add(jp * b_panel_stride),
                    );
                }
            }

            let mut ic = 0usize;
            while ic < m {
                let mc = (m - ic).min(MC);
                let m_panels = mc.div_ceil(MR);
                let a_panel_stride = MR * kc;
                for ip in 0..m_panels {
                    let row_off = ip * MR;
                    let mb = (mc - row_off).min(MR);
                    // SAFETY: `a_pack` holds `m_panels * MR * kc` elements; `x` covers `[m, k]`.
                    unsafe {
                        pack_a_panel_f32(
                            x,
                            k,
                            ic + row_off,
                            mb,
                            pc,
                            kc,
                            a_pack.as_mut_ptr().add(ip * a_panel_stride),
                        );
                    }
                }

                for jp in 0..n_panels {
                    let col_off = jp * NR;
                    let nb = (nc - col_off).min(NR);
                    // SAFETY: `jp < n_panels` within `b_pack`.
                    let bp = unsafe { b_pack.as_ptr().add(jp * b_panel_stride) };
                    // SAFETY: `jc + col_off < n` when `bias` is `Some`.
                    let bias_p = bias.map(|p| unsafe { p.add(jc + col_off) });
                    for ip in 0..m_panels {
                        let row_off = ip * MR;
                        let mb = (mc - row_off).min(MR);
                        // SAFETY: `ip < m_panels` within `a_pack`, and output coords are disjoint across workers.
                        unsafe {
                            let ap = a_pack.as_ptr().add(ip * a_panel_stride);
                            let op = out.add((ic + row_off) * n + jc + col_off);
                            ukernel_4x8_f32(ap, bp, kc, op, n, mb, nb, bias_p, first_k);
                        }
                    }
                }
                ic += mc;
            }
            pc += kc;
        }
        jc += nc;
    }
}

/// Blocked runtime-detected `FEAT_FP16` GEMM over column range `n0..n_end`,
/// transparently falling back to ARMv8.0 F32 NEON for any tile with non-finite
/// values, `|v| > 128.0`, or `a_max * b_max * FP16_K_CHUNK > FP16_PROD_BUDGET`.
// SAFETY: Caller verified `is_aarch64_feature_detected!("fp16")`, buffer bounds, and disjoint `n0..n_end`.
unsafe fn linear_f32_fp16_range(
    x: *const f32,
    w: *const f32,
    bias: Option<*const f32>,
    m: usize,
    k: usize,
    n: usize,
    n0: usize,
    n_end: usize,
    out: *mut f32,
) {
    let max_m_panels = MC.min(m).div_ceil(MR);
    let max_n_panels = NC.min(n_end - n0).div_ceil(NR);
    let max_kc = KC.min(k.max(1));

    let mut a_pack = vec![0u16; max_m_panels * MR * max_kc];
    let mut b_pack = vec![0u16; max_n_panels * NR * max_kc];
    let mut a_meta = vec![(false, 0.0f32); max_m_panels];
    let mut b_meta = vec![(false, 0.0f32); max_n_panels];
    let mut a_fallback = Vec::<f32>::new();
    let mut b_fallback = Vec::<f32>::new();

    let mut jc = n0;
    while jc < n_end {
        let nc = (n_end - jc).min(NC);
        let n_panels = nc.div_ceil(NR);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC);
            let first_k = pc == 0;
            let b_panel_stride = NR * kc;
            for jp in 0..n_panels {
                let col_off = jp * NR;
                let nb = (nc - col_off).min(NR);
                // SAFETY: `b_pack` holds `n_panels * NR * kc` elements; `w` covers `[n, k]`.
                b_meta[jp] = unsafe {
                    pack_b_panel_f16_checked(
                        w,
                        k,
                        jc + col_off,
                        nb,
                        pc,
                        kc,
                        b_pack.as_mut_ptr().add(jp * b_panel_stride),
                    )
                };
            }

            let mut ic = 0usize;
            while ic < m {
                let mc = (m - ic).min(MC);
                let m_panels = mc.div_ceil(MR);
                let a_panel_stride = MR * kc;
                for ip in 0..m_panels {
                    let row_off = ip * MR;
                    let mb = (mc - row_off).min(MR);
                    // SAFETY: `a_pack` holds `m_panels * MR * kc` elements; `x` covers `[m, k]`.
                    a_meta[ip] = unsafe {
                        pack_a_panel_f16_checked(
                            x,
                            k,
                            ic + row_off,
                            mb,
                            pc,
                            kc,
                            a_pack.as_mut_ptr().add(ip * a_panel_stride),
                        )
                    };
                }

                for jp in 0..n_panels {
                    let col_off = jp * NR;
                    let nb = (nc - col_off).min(NR);
                    let (b_ok, b_max) = b_meta[jp];
                    // SAFETY: `jc + col_off < n` when `bias` is `Some`.
                    let bias_p = bias.map(|p| unsafe { p.add(jc + col_off) });
                    let mut b_f32_ready = false;

                    for ip in 0..m_panels {
                        let row_off = ip * MR;
                        let mb = (mc - row_off).min(MR);
                        let (a_ok, a_max) = a_meta[ip];
                        let use_fp16 = a_ok
                            && b_ok
                            && (a_max * b_max * (FP16_K_CHUNK as f32) <= FP16_PROD_BUDGET);
                        // SAFETY: Output coordinates are within `[m, n]` and disjoint across workers.
                        let op = unsafe { out.add((ic + row_off) * n + jc + col_off) };
                        if use_fp16 {
                            // SAFETY: `FEAT_FP16` verified by caller; overflow guard passed above.
                            unsafe {
                                let ap = a_pack.as_ptr().add(ip * a_panel_stride);
                                let bp = b_pack.as_ptr().add(jp * b_panel_stride);
                                ukernel_4x8_fp16(ap, bp, kc, op, n, mb, nb, bias_p, first_k);
                            }
                        } else {
                            if !b_f32_ready {
                                b_fallback.resize(NR * kc, 0.0);
                                // SAFETY: `b_fallback` covers `NR * kc`; `w` covers `[n, k]`.
                                unsafe {
                                    pack_b_panel_f32(
                                        w,
                                        k,
                                        jc + col_off,
                                        nb,
                                        pc,
                                        kc,
                                        b_fallback.as_mut_ptr(),
                                    );
                                }
                                b_f32_ready = true;
                            }
                            a_fallback.resize(MR * kc, 0.0);
                            // SAFETY: `a_fallback` covers `MR * kc`; `x` covers `[m, k]`.
                            unsafe {
                                pack_a_panel_f32(
                                    x,
                                    k,
                                    ic + row_off,
                                    mb,
                                    pc,
                                    kc,
                                    a_fallback.as_mut_ptr(),
                                );
                                ukernel_4x8_f32(
                                    a_fallback.as_ptr(),
                                    b_fallback.as_ptr(),
                                    kc,
                                    op,
                                    n,
                                    mb,
                                    nb,
                                    bias_p,
                                    first_k,
                                );
                            }
                        }
                    }
                }
                ic += mc;
            }
            pc += kc;
        }
        jc += nc;
    }
}

/// Dispatch `linear_f32` to `FEAT_FP16` GEMM when detected and shape warrants it,
/// or baseline ARMv8.0 NEON GEMM/GEMV otherwise.
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_f32_neon_dispatch(
    pool: &CpuPool,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    if k == 0 {
        for mi in 0..m {
            let dst = &mut out[mi * n..(mi + 1) * n];
            match bias {
                Some(b) => dst.copy_from_slice(&b[..n]),
                None => dst.fill(0.0),
            }
        }
        return;
    }

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    if m == 1 {
        let n_groups = n.div_ceil(4);
        let min_groups = if n.saturating_mul(k) < 64 * 1024 {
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
            // SAFETY: Caller-validated bounds and disjoint `n0..n_end` range.
            unsafe {
                matvec_f32_neon_range(
                    x_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    k,
                    n0,
                    n_end,
                    out_ptr.as_ptr(),
                );
            }
        });
        return;
    }

    // Keep FP32 precision in the default public `linear_f32` path.
    // `linear_f32_fp16_range` stays compiled for diagnostic inspection / explicit opt-in.
    let use_fp16 = false;

    let n_groups = n.div_ceil(NR);
    let min_groups = if m.saturating_mul(n).saturating_mul(k) < 64 * 1024 {
        n_groups
    } else {
        2
    };

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * NR;
        let n_end = (g1 * NR).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());
        if use_fp16 {
            // SAFETY: Runtime check verified `fp16`; bounds validated and worker range is disjoint.
            unsafe {
                linear_f32_fp16_range(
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
            // SAFETY: NEON is baseline on aarch64; bounds validated and worker range is disjoint.
            unsafe {
                linear_f32_neon_range(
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
    });
}

fn scalar_ref(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0, |b| b[ni]);
            for kk in 0..k {
                acc += x[mi * k + kk] * w[ni * k + kk];
            }
            out[mi * n + ni] = acc;
        }
    }
    out
}

fn max_abs_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn pseudo_rand(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*seed >> 33) as u32) & 0x00FF_FFFF;
    (bits as f32 / 8_388_608.0) - 1.0
}

/// On-device self-check verifying ARMv8.0 NEON and (when detected) `FEAT_FP16`
/// `linear_f32` kernels against the scalar reference across edge, large, and overflow-guard shapes.
pub fn self_check_linear_float_arm() -> Result<Vec<(&'static str, f32)>, String> {
    let mut seed = 0xA432_F320u64;
    let mut results = Vec::new();
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");

    let shapes: &[(&'static str, usize, usize, usize, f32)] = &[
        ("neon_m1_k13_n7", 1, 13, 7, 1e-4),
        ("neon_m1_k257_n19", 1, 257, 19, 1e-3),
        ("neon_odd_m3_k5_n7", 3, 5, 7, 1e-4),
        ("neon_odd_m7_k53_n11", 7, 53, 11, 1e-3),
        ("neon_m11_k260_n19", 11, 260, 19, 5e-3),
        ("neon_m69_k768_n256", 69, 768, 256, 2e-2),
    ];

    for &(label, m, k, n, tol) in shapes {
        let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| pseudo_rand(&mut seed)).collect();
        let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
        let ref_out = scalar_ref(&x, &w, Some(&b), m, k, n);

        let mut neon_out = vec![0.0f32; m * n];
        if m == 1 {
            // SAFETY: NEON is baseline on aarch64 and buffers are sized above.
            unsafe {
                matvec_f32_neon_range(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    k,
                    0,
                    n,
                    neon_out.as_mut_ptr(),
                );
            }
        } else {
            // SAFETY: NEON is baseline on aarch64 and buffers are sized above.
            unsafe {
                linear_f32_neon_range(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    m,
                    k,
                    n,
                    0,
                    n,
                    neon_out.as_mut_ptr(),
                );
            }
        }
        let err = max_abs_err(&ref_out, &neon_out);
        if err > tol || !err.is_finite() {
            return Err(format!("{label}: max_abs_err={err} > tol={tol}"));
        }
        results.push((label, err));
    }

    if has_fp16 {
        let fp16_shapes: &[(&'static str, usize, usize, usize, f32)] = &[
            ("fp16_m8_k64_n16", 8, 64, 16, 5e-2),
            ("fp16_m11_k259_n25", 11, 259, 25, 0.15),
            ("fp16_m69_k768_n256", 69, 768, 256, 0.25),
        ];
        for &(label, m, k, n, tol) in fp16_shapes {
            let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
            let w: Vec<f32> = (0..n * k).map(|_| pseudo_rand(&mut seed)).collect();
            let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
            let ref_out = scalar_ref(&x, &w, Some(&b), m, k, n);

            let mut out = vec![0.0f32; m * n];
            // SAFETY: `has_fp16` verified above and buffers are sized for `[m, k]`, `[n, k]`, `[m, n]`.
            unsafe {
                linear_f32_fp16_range(
                    x.as_ptr(),
                    w.as_ptr(),
                    Some(b.as_ptr()),
                    m,
                    k,
                    n,
                    0,
                    n,
                    out.as_mut_ptr(),
                );
            }
            let err = max_abs_err(&ref_out, &out);
            if err > tol || !err.is_finite() {
                return Err(format!("{label}: max_abs_err={err} > tol={tol}"));
            }
            results.push((label, err));
        }

        // Overflow guard: values > 200.0 must fall back to F32 NEON and match scalar tightly.
        let (m, k, n) = (9, 68, 17);
        let mut x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
        let mut w: Vec<f32> = (0..n * k).map(|_| pseudo_rand(&mut seed)).collect();
        let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
        x[2 * k + 10] = 250.0;
        w[9 * k + 10] = -240.0;
        let ref_out = scalar_ref(&x, &w, Some(&b), m, k, n);
        let mut out = vec![0.0f32; m * n];
        // SAFETY: `has_fp16` verified above and buffers are sized for `[m, k]`, `[n, k]`, `[m, n]`.
        unsafe {
            linear_f32_fp16_range(
                x.as_ptr(),
                w.as_ptr(),
                Some(b.as_ptr()),
                m,
                k,
                n,
                0,
                n,
                out.as_mut_ptr(),
            );
        }
        let err = max_abs_err(&ref_out, &out);
        if err > 0.05 || !err.is_finite() {
            return Err(format!("fp16_overflow_guard: max_abs_err={err} > tol=0.05"));
        }
        results.push(("fp16_overflow_guard", err));

        // Diagnostic comparison of disabled FEAT_FP16 kernel vs exact f64 reference.
        let (m, k, n) = (16, 512, 64);
        let x: Vec<f32> = (0..m * k).map(|_| pseudo_rand(&mut seed)).collect();
        let w: Vec<f32> = (0..n * k).map(|_| pseudo_rand(&mut seed)).collect();
        let b: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
        let mut out = vec![0.0f32; m * n];
        // SAFETY: `has_fp16` verified above and buffers are sized for `[m, k]`, `[n, k]`, `[m, n]`.
        unsafe {
            linear_f32_fp16_range(
                x.as_ptr(),
                w.as_ptr(),
                Some(b.as_ptr()),
                m,
                k,
                n,
                0,
                n,
                out.as_mut_ptr(),
            );
        }
        let mut max_fp64 = 0.0f64;
        let mut max_old_fp64 = 0.0f64;
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = f64::from(b[ni]);
                let mut old_acc = b[ni];
                for kk in 0..k {
                    let xv = x[mi * k + kk];
                    let wv = w[ni * k + kk];
                    acc += f64::from(xv) * f64::from(wv);
                    old_acc += xv * wv;
                }
                let d = (f64::from(out[mi * n + ni]) - acc).abs();
                if d > max_fp64 {
                    max_fp64 = d;
                }
                let d_old = (f64::from(old_acc) - acc).abs();
                if d_old > max_old_fp64 {
                    max_old_fp64 = d_old;
                }
            }
        }
        results.push(("fp16_diag_m16_k512_n64_old", max_old_fp64 as f32));
        results.push(("fp16_diag_m16_k512_n64", max_fp64 as f32));
    }

    Ok(results)
}
