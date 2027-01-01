//! Per-bin FP32 GEMM helpers, dynamically scaled FP16 packing (including fused 2-pass
//! 3-mul NEON packing with explicit `0x7f80_0000` NaN/Inf mask), zero-spill whole-loop
//! inline-asm `4×32` `FEAT_FP16` `fmla .8h` microkernel, and exact IEEE-754 binary16
//! host simulation for non-`aarch64` targets.

use siren_core::gguf::quant::{f16_to_f32, f32_to_f16};

#[cfg(target_arch = "aarch64")]
use super::FastConvMode;
#[cfg(not(target_arch = "aarch64"))]
use crate::pool::CpuPool;

/// Dynamic FP16 scaling target: every scaled element satisfies `|v| <= 4.0`.
/// Even in 3-mul Gauss where `|Wr_h + Wi_h| <= 8.0` and `|Xr_h + Xi_h| <= 8.0`,
/// max product is `64.0`, so `FP16_K_CHUNK_RFFT = 128` has worst-case sum
/// `8,192 << 65,504` (and `FP16_K_CHUNK_WINO = 32` has `2,048 << 65,504`).
const FP16_SCALE_TARGET: f32 = 4.0;
const FP16_SCALE_INV_TARGET: f32 = 1.0 / FP16_SCALE_TARGET;
const FP16_MIN_MAX_ABS: f32 = 1e-30;
/// Winograd `F(6,3)` is ill-conditioned; flush the FP16 accumulator every 32 steps
/// so relative L2 stays strictly below `5e-3` even on white-noise `c=256`.
pub(super) const FP16_K_CHUNK_WINO: usize = 32;
/// Orthogonal `RFFT-64` (condition number 1.0) stays at `~1.6e-3..2.3e-3`
/// with `K=128`, flushing once for `c=128` and twice for `c=256`.
pub(super) const FP16_K_CHUNK_RFFT: usize = 128;

#[inline]
fn max_abs_slice(src: &[f32]) -> f32 {
    let mut m = 0.0f32;
    for &v in src {
        if !v.is_finite() {
            return f32::NAN;
        }
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Computes `scale = max_abs / 4.0` and `inv_scale = 4.0 / max_abs`.
/// Returns `(NaN, NaN)` if `max_abs` is non-finite so NaN/Inf propagates loudly
/// instead of silently zeroing outputs, and `(0.0, 0.0)` for exact/underflow zeros.
#[inline]
fn compute_fp16_scale(max_abs: f32) -> (f32, f32) {
    if !max_abs.is_finite() {
        (f32::NAN, f32::NAN)
    } else if max_abs < FP16_MIN_MAX_ABS {
        (0.0, 0.0)
    } else {
        let inv = FP16_SCALE_TARGET / max_abs;
        let unscale = max_abs * FP16_SCALE_INV_TARGET;
        if inv.is_finite() && unscale.is_finite() {
            (unscale, inv)
        } else {
            (0.0, 0.0)
        }
    }
}

/// Packs `X[c_in, b_cur]` into `[b_cur.div_ceil(32), c_in, 32]` scaled FP16 bits
/// using hardware ARMv8.0 AdvSIMD `fcvtn`/`fcvtn2`.
#[cfg(target_arch = "aarch64")]
pub(super) fn pack_x_f16_scaled_aarch64(
    x: &[f32],
    c_in: usize,
    b_cur: usize,
    dst: &mut [u16],
) -> f32 {
    use std::arch::aarch64::*;
    let max_abs = max_abs_slice(x);
    let (unscale, inv) = compute_fp16_scale(max_abs);
    let b_tiles = b_cur.div_ceil(32);
    let needed = b_tiles * c_in * 32;
    assert!(x.len() >= c_in * b_cur && dst.len() >= needed);
    if !unscale.is_finite() {
        dst[..needed].fill(0);
        return f32::NAN;
    }
    if unscale == 0.0 {
        dst[..needed].fill(0);
        return 0.0;
    }
    // SAFETY: Baseline ARMv8.0 AdvSIMD `vmulq_f32` and `fcvtn`/`fcvtn2` with slice-checked bounds.
    unsafe {
        let vinv = vdupq_n_f32(inv);
        for bt in 0..b_tiles {
            let b0 = bt * 32;
            let b_take = (b_cur - b0).min(32);
            let tile_dst = &mut dst[bt * c_in * 32..(bt + 1) * c_in * 32];
            for k in 0..c_in {
                let src_row = &x[k * b_cur + b0..k * b_cur + b0 + b_take];
                let dst_row = &mut tile_dst[k * 32..(k + 1) * 32];
                let mut i = 0usize;
                while i + 8 <= b_take {
                    let s0 = vmulq_f32(vld1q_f32(src_row.as_ptr().add(i)), vinv);
                    let s1 = vmulq_f32(vld1q_f32(src_row.as_ptr().add(i + 4)), vinv);
                    let h: uint16x8_t;
                    // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory effects.
                    core::arch::asm!(
                        "fcvtn {out:v}.4h, {lo:v}.4s",
                        "fcvtn2 {out:v}.8h, {hi:v}.4s",
                        lo = in(vreg) s0,
                        hi = in(vreg) s1,
                        out = out(vreg) h,
                        options(nomem, nostack),
                    );
                    vst1q_u16(dst_row.as_mut_ptr().add(i), h);
                    i += 8;
                }
                while i < b_take {
                    dst_row[i] = f32_to_f16(src_row[i] * inv);
                    i += 1;
                }
                if b_take < 32 {
                    dst_row[b_take..32].fill(0);
                }
            }
        }
    }
    unscale
}

/// Fused 2-pass NEON packer for 3-mul Gauss FP16 `RFFT`:
/// computes `(max_r, max_i, max_s)` in one read of `(xr, xi)`, then scales and packs
/// `dst_xr_h`, `dst_xi_h`, `dst_xs_h` in `[b_cur.div_ceil(32), c_in, 32]` layout with zero `x_sum` buffer.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn pack_x_f16_3mul_aarch64(
    xr: &[f32],
    xi: &[f32],
    c_in: usize,
    b_cur: usize,
    dst_xr_h: &mut [u16],
    dst_xi_h: &mut [u16],
    dst_xs_h: &mut [u16],
) -> (f32, f32, f32) {
    use std::arch::aarch64::*;
    let n = c_in * b_cur;
    let b_tiles = b_cur.div_ceil(32);
    let needed = b_tiles * c_in * 32;
    assert!(xr.len() >= n && xi.len() >= n);
    assert!(dst_xr_h.len() >= needed && dst_xi_h.len() >= needed && dst_xs_h.len() >= needed);

    // Pass 1: single read of (xr, xi) computing (max_r, max_i, max_s) and explicit non-finite masks
    // (exponent-all-ones >= 0x7f80_0000 catches both Inf and NaN regardless of FMAX/FMAXNM).
    // SAFETY: Baseline ARMv8.0 AdvSIMD with bounds-checked slices.
    let (max_r, max_i, max_s) = unsafe {
        let exp_mask = vdupq_n_u32(0x7f80_0000);
        let mut vr_max = vdupq_n_f32(0.0);
        let mut vi_max = vdupq_n_f32(0.0);
        let mut vs_max = vdupq_n_f32(0.0);
        let mut bad_r = vdupq_n_u32(0);
        let mut bad_i = vdupq_n_u32(0);
        let mut bad_s = vdupq_n_u32(0);
        let mut i = 0usize;
        while i + 4 <= n {
            let vr = vld1q_f32(xr.as_ptr().add(i));
            let vi = vld1q_f32(xi.as_ptr().add(i));
            let vs = vaddq_f32(vr, vi);
            let ar = vabsq_f32(vr);
            let ai = vabsq_f32(vi);
            let as_ = vabsq_f32(vs);
            bad_r = vorrq_u32(bad_r, vcgeq_u32(vreinterpretq_u32_f32(ar), exp_mask));
            bad_i = vorrq_u32(bad_i, vcgeq_u32(vreinterpretq_u32_f32(ai), exp_mask));
            bad_s = vorrq_u32(bad_s, vcgeq_u32(vreinterpretq_u32_f32(as_), exp_mask));
            vr_max = vmaxq_f32(vr_max, ar);
            vi_max = vmaxq_f32(vi_max, ai);
            vs_max = vmaxq_f32(vs_max, as_);
            i += 4;
        }
        let mut mr = if vmaxvq_u32(bad_r) != 0 {
            f32::NAN
        } else {
            vmaxvq_f32(vr_max)
        };
        let mut mi = if vmaxvq_u32(bad_i) != 0 {
            f32::NAN
        } else {
            vmaxvq_f32(vi_max)
        };
        let mut ms = if vmaxvq_u32(bad_s) != 0 {
            f32::NAN
        } else {
            vmaxvq_f32(vs_max)
        };
        while i < n {
            let r = xr[i];
            let im = xi[i];
            let s = r + im;
            if !r.is_finite() {
                mr = f32::NAN;
            } else if mr.is_finite() {
                mr = mr.max(r.abs());
            }
            if !im.is_finite() {
                mi = f32::NAN;
            } else if mi.is_finite() {
                mi = mi.max(im.abs());
            }
            if !s.is_finite() {
                ms = f32::NAN;
            } else if ms.is_finite() {
                ms = ms.max(s.abs());
            }
            i += 1;
        }
        (mr, mi, ms)
    };

    let (ur, inv_r) = compute_fp16_scale(max_r);
    let (ui, inv_i) = compute_fp16_scale(max_i);
    let (us, inv_s) = compute_fp16_scale(max_s);
    if !ur.is_finite() || !ui.is_finite() || !us.is_finite() {
        dst_xr_h[..needed].fill(0);
        dst_xi_h[..needed].fill(0);
        dst_xs_h[..needed].fill(0);
        return (
            if ur.is_finite() { ur } else { f32::NAN },
            if ui.is_finite() { ui } else { f32::NAN },
            if us.is_finite() { us } else { f32::NAN },
        );
    }
    if ur == 0.0 && ui == 0.0 && us == 0.0 {
        dst_xr_h[..needed].fill(0);
        dst_xi_h[..needed].fill(0);
        dst_xs_h[..needed].fill(0);
        return (0.0, 0.0, 0.0);
    }

    // Pass 2: single tiled read of (xr, xi) packing xr_h, xi_h, xs_h simultaneously.
    // SAFETY: Baseline ARMv8.0 AdvSIMD `vmulq_f32` and `fcvtn`/`fcvtn2` with slice-checked bounds.
    unsafe {
        let vinv_r = vdupq_n_f32(inv_r);
        let vinv_i = vdupq_n_f32(inv_i);
        let vinv_s = vdupq_n_f32(inv_s);
        for bt in 0..b_tiles {
            let b0 = bt * 32;
            let b_take = (b_cur - b0).min(32);
            let tile_xr = &mut dst_xr_h[bt * c_in * 32..(bt + 1) * c_in * 32];
            let tile_xi = &mut dst_xi_h[bt * c_in * 32..(bt + 1) * c_in * 32];
            let tile_xs = &mut dst_xs_h[bt * c_in * 32..(bt + 1) * c_in * 32];
            for k in 0..c_in {
                let off = k * b_cur + b0;
                let sr = &xr[off..off + b_take];
                let si = &xi[off..off + b_take];
                let dr = &mut tile_xr[k * 32..(k + 1) * 32];
                let di = &mut tile_xi[k * 32..(k + 1) * 32];
                let ds = &mut tile_xs[k * 32..(k + 1) * 32];
                let mut i = 0usize;
                while i + 8 <= b_take {
                    let r0 = vld1q_f32(sr.as_ptr().add(i));
                    let r1 = vld1q_f32(sr.as_ptr().add(i + 4));
                    let i0 = vld1q_f32(si.as_ptr().add(i));
                    let i1 = vld1q_f32(si.as_ptr().add(i + 4));
                    let s0 = vmulq_f32(vaddq_f32(r0, i0), vinv_s);
                    let s1 = vmulq_f32(vaddq_f32(r1, i1), vinv_s);
                    let sr0 = vmulq_f32(r0, vinv_r);
                    let sr1 = vmulq_f32(r1, vinv_r);
                    let si0 = vmulq_f32(i0, vinv_i);
                    let si1 = vmulq_f32(i1, vinv_i);
                    let hr: uint16x8_t;
                    let hi: uint16x8_t;
                    let hs: uint16x8_t;
                    // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory effects.
                    core::arch::asm!(
                        "fcvtn {hr:v}.4h, {sr0:v}.4s",
                        "fcvtn2 {hr:v}.8h, {sr1:v}.4s",
                        "fcvtn {hi:v}.4h, {si0:v}.4s",
                        "fcvtn2 {hi:v}.8h, {si1:v}.4s",
                        "fcvtn {hs:v}.4h, {s0:v}.4s",
                        "fcvtn2 {hs:v}.8h, {s1:v}.4s",
                        sr0 = in(vreg) sr0,
                        sr1 = in(vreg) sr1,
                        si0 = in(vreg) si0,
                        si1 = in(vreg) si1,
                        s0 = in(vreg) s0,
                        s1 = in(vreg) s1,
                        hr = out(vreg) hr,
                        hi = out(vreg) hi,
                        hs = out(vreg) hs,
                        options(nomem, nostack),
                    );
                    vst1q_u16(dr.as_mut_ptr().add(i), hr);
                    vst1q_u16(di.as_mut_ptr().add(i), hi);
                    vst1q_u16(ds.as_mut_ptr().add(i), hs);
                    i += 8;
                }
                while i < b_take {
                    let rv = sr[i];
                    let iv = si[i];
                    dr[i] = f32_to_f16(rv * inv_r);
                    di[i] = f32_to_f16(iv * inv_i);
                    ds[i] = f32_to_f16((rv + iv) * inv_s);
                    i += 1;
                }
                if b_take < 32 {
                    dr[b_take..32].fill(0);
                    di[b_take..32].fill(0);
                    ds[b_take..32].fill(0);
                }
            }
        }
    }
    (ur, ui, us)
}

/// Packs `X[c_in, b_cur]` into `[b_cur.div_ceil(16), c_in, 16]` FP32 for aarch64 FP32 GEMM.
#[cfg(target_arch = "aarch64")]
pub(super) fn pack_x_f32_aarch64(x: &[f32], c_in: usize, b_cur: usize, dst: &mut [f32]) {
    let b_tiles = b_cur.div_ceil(16);
    for bt in 0..b_tiles {
        let b0 = bt * 16;
        let b_take = (b_cur - b0).min(16);
        let tile_dst = &mut dst[bt * c_in * 16..(bt + 1) * c_in * 16];
        for k in 0..c_in {
            let src_row = &x[k * b_cur + b0..k * b_cur + b0 + b_take];
            let dst_row = &mut tile_dst[k * 16..(k + 1) * 16];
            dst_row[..b_take].copy_from_slice(src_row);
            if b_take < 16 {
                dst_row[b_take..16].fill(0.0);
            }
        }
    }
}

/// Quantizes a contiguous FP32 buffer (length multiple of 4) into dynamically
/// scaled FP16 bits using baseline ARMv8.0 AdvSIMD `vmaxq_f32` and `fcvtn`/`fcvtn2`.
#[cfg(target_arch = "aarch64")]
pub(super) fn quantize_packed_f32_to_f16_aarch64(src: &[f32], dst: &mut [u16]) -> f32 {
    use std::arch::aarch64::*;
    let n = src.len();
    assert_eq!(dst.len(), n);
    assert_eq!(n % 4, 0);

    // SAFETY: Baseline ARMv8.0 AdvSIMD; `n` is a multiple of 4 and matches both slices.
    let max_abs = unsafe {
        let mut vmax = vdupq_n_f32(0.0);
        let ptr = src.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let a = vabsq_f32(vld1q_f32(ptr.add(i)));
            let b = vabsq_f32(vld1q_f32(ptr.add(i + 4)));
            vmax = vmaxq_f32(vmax, vmaxq_f32(a, b));
            i += 8;
        }
        if i + 4 <= n {
            vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(ptr.add(i))));
        }
        // `vmaxq_f32` / `vmaxvq_f32` map to ARMv8 `fmax` / `fmaxv`, which propagate NaN.
        vmaxvq_f32(vmax)
    };

    let (unscale, inv) = compute_fp16_scale(max_abs);
    if !unscale.is_finite() {
        dst[..n].fill(0);
        return f32::NAN;
    }
    if unscale == 0.0 {
        dst[..n].fill(0);
        return 0.0;
    }

    // SAFETY: Baseline ARMv8.0 AdvSIMD `vmulq_f32` and `fcvtn`/`fcvtn2` with slice-checked bounds.
    unsafe {
        let vinv = vdupq_n_f32(inv);
        let sptr = src.as_ptr();
        let dptr = dst.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let s0 = vmulq_f32(vld1q_f32(sptr.add(i)), vinv);
            let s1 = vmulq_f32(vld1q_f32(sptr.add(i + 4)), vinv);
            let h: uint16x8_t;
            // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory effects.
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) s0,
                hi = in(vreg) s1,
                out = out(vreg) h,
                options(nomem, nostack),
            );
            vst1q_u16(dptr.add(i), h);
            i += 8;
        }
        if i + 4 <= n {
            let s0 = vmulq_f32(vld1q_f32(sptr.add(i)), vinv);
            let h: uint16x4_t;
            // SAFETY: `fcvtn` is a mandatory ARMv8.0 AdvSIMD instruction with no memory effects.
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                lo = in(vreg) s0,
                out = out(vreg) h,
                options(nomem, nostack),
            );
            vst1_u16(dptr.add(i), h);
        }
    }
    unscale
}

/// Whole-loop zero-spill inline-asm `4×32` `FEAT_FP16` `fmla .8h` microkernel chunk.
///
/// Uses ONLY caller-saved `v0..v7` and `v16..v31` (zero callee-saved `d8..d15`, zero
/// stack spills inside the K loop). `v3` holds `vdupq_n_f32(alpha)` untouched across
/// the entire K loop and is consumed directly by the vectorized `fcvtl`/`fcvtl2` epilogue.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[inline]
// SAFETY: Caller verified runtime `FEAT_FP16`, `k_len >= 1`, `wp`/`xp` spans for `k_len`
// steps (`k_len * 4` and `k_len * 32` `u16`), and `op` covers 4 rows × 32 `f32` spaced by
// `out_row_stride_bytes`.
unsafe fn gemm_f16_4x32_chunk_full_asm(
    wp: *const u16,
    xp: *const u16,
    op: *mut f32,
    k_len: usize,
    out_row_stride_bytes: usize,
    alpha: f32,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let k_pairs = k_len >> 1;
    let k_rem = k_len & 1;
    let acc_flag = usize::from(accumulate);
    // SAFETY: Caller verified `FEAT_FP16` and all pointer bounds; asm uses only caller-saved
    // `v0..v7` and `v16..v31` with `options(nostack)` and no stack accesses.
    unsafe {
        let v_alpha = vdupq_n_f32(alpha);
        core::arch::asm!(
            "movi v16.8h, #0",
            "movi v17.8h, #0",
            "movi v18.8h, #0",
            "movi v19.8h, #0",
            "movi v20.8h, #0",
            "movi v21.8h, #0",
            "movi v22.8h, #0",
            "movi v23.8h, #0",
            "movi v24.8h, #0",
            "movi v25.8h, #0",
            "movi v26.8h, #0",
            "movi v27.8h, #0",
            "movi v28.8h, #0",
            "movi v29.8h, #0",
            "movi v30.8h, #0",
            "movi v31.8h, #0",
            "cbz {kp}, 2f",
            "1:",
            "ldr q0, [{wp}], #16",
            "ldp q4, q5, [{xp}]",
            "ldp q6, q7, [{xp}, #32]",
            "fmla v16.8h, v4.8h, v0.h[0]",
            "fmla v17.8h, v5.8h, v0.h[0]",
            "fmla v18.8h, v6.8h, v0.h[0]",
            "fmla v19.8h, v7.8h, v0.h[0]",
            "fmla v20.8h, v4.8h, v0.h[1]",
            "fmla v21.8h, v5.8h, v0.h[1]",
            "fmla v22.8h, v6.8h, v0.h[1]",
            "fmla v23.8h, v7.8h, v0.h[1]",
            "fmla v24.8h, v4.8h, v0.h[2]",
            "fmla v25.8h, v5.8h, v0.h[2]",
            "fmla v26.8h, v6.8h, v0.h[2]",
            "fmla v27.8h, v7.8h, v0.h[2]",
            "fmla v28.8h, v4.8h, v0.h[3]",
            "fmla v29.8h, v5.8h, v0.h[3]",
            "fmla v30.8h, v6.8h, v0.h[3]",
            "fmla v31.8h, v7.8h, v0.h[3]",
            "ldp q4, q5, [{xp}, #64]",
            "ldp q6, q7, [{xp}, #96]",
            "add {xp}, {xp}, #128",
            "fmla v16.8h, v4.8h, v0.h[4]",
            "fmla v17.8h, v5.8h, v0.h[4]",
            "fmla v18.8h, v6.8h, v0.h[4]",
            "fmla v19.8h, v7.8h, v0.h[4]",
            "fmla v20.8h, v4.8h, v0.h[5]",
            "fmla v21.8h, v5.8h, v0.h[5]",
            "fmla v22.8h, v6.8h, v0.h[5]",
            "fmla v23.8h, v7.8h, v0.h[5]",
            "fmla v24.8h, v4.8h, v0.h[6]",
            "fmla v25.8h, v5.8h, v0.h[6]",
            "fmla v26.8h, v6.8h, v0.h[6]",
            "fmla v27.8h, v7.8h, v0.h[6]",
            "fmla v28.8h, v4.8h, v0.h[7]",
            "fmla v29.8h, v5.8h, v0.h[7]",
            "fmla v30.8h, v6.8h, v0.h[7]",
            "fmla v31.8h, v7.8h, v0.h[7]",
            "subs {kp}, {kp}, #1",
            "b.ne 1b",
            "2:",
            "cbz {krem}, 3f",
            "ldr d0, [{wp}], #8",
            "ldp q4, q5, [{xp}]",
            "ldp q6, q7, [{xp}, #32]",
            "fmla v16.8h, v4.8h, v0.h[0]",
            "fmla v17.8h, v5.8h, v0.h[0]",
            "fmla v18.8h, v6.8h, v0.h[0]",
            "fmla v19.8h, v7.8h, v0.h[0]",
            "fmla v20.8h, v4.8h, v0.h[1]",
            "fmla v21.8h, v5.8h, v0.h[1]",
            "fmla v22.8h, v6.8h, v0.h[1]",
            "fmla v23.8h, v7.8h, v0.h[1]",
            "fmla v24.8h, v4.8h, v0.h[2]",
            "fmla v25.8h, v5.8h, v0.h[2]",
            "fmla v26.8h, v6.8h, v0.h[2]",
            "fmla v27.8h, v7.8h, v0.h[2]",
            "fmla v28.8h, v4.8h, v0.h[3]",
            "fmla v29.8h, v5.8h, v0.h[3]",
            "fmla v30.8h, v6.8h, v0.h[3]",
            "fmla v31.8h, v7.8h, v0.h[3]",
            "3:",
            // Direct vectorized FP16->FP32 epilogue scaled by `v3` (`alpha`).
            "cbnz {acc}, 4f",
            // Store path: out = alpha * acc
            "fcvtl v1.4s, v16.4h", "fcvtl2 v2.4s, v16.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v17.4h", "fcvtl2 v2.4s, v17.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v18.4h", "fcvtl2 v2.4s, v18.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v19.4h", "fcvtl2 v2.4s, v19.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "fcvtl v1.4s, v20.4h", "fcvtl2 v2.4s, v20.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v21.4h", "fcvtl2 v2.4s, v21.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v22.4h", "fcvtl2 v2.4s, v22.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v23.4h", "fcvtl2 v2.4s, v23.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "fcvtl v1.4s, v24.4h", "fcvtl2 v2.4s, v24.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v25.4h", "fcvtl2 v2.4s, v25.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v26.4h", "fcvtl2 v2.4s, v26.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v27.4h", "fcvtl2 v2.4s, v27.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "fcvtl v1.4s, v28.4h", "fcvtl2 v2.4s, v28.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v29.4h", "fcvtl2 v2.4s, v29.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v30.4h", "fcvtl2 v2.4s, v30.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v31.4h", "fcvtl2 v2.4s, v31.8h",
            "fmul v1.4s, v1.4s, v3.4s", "fmul v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "b 5f",
            // Accumulate path: out += alpha * acc
            "4:",
            "ldp q4, q5, [{op}]", "fcvtl v1.4s, v16.4h", "fcvtl2 v2.4s, v16.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}]",
            "ldp q4, q5, [{op}, #32]", "fcvtl v1.4s, v17.4h", "fcvtl2 v2.4s, v17.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #32]",
            "ldp q4, q5, [{op}, #64]", "fcvtl v1.4s, v18.4h", "fcvtl2 v2.4s, v18.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #64]",
            "ldp q4, q5, [{op}, #96]", "fcvtl v1.4s, v19.4h", "fcvtl2 v2.4s, v19.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "ldp q4, q5, [{op}]", "fcvtl v1.4s, v20.4h", "fcvtl2 v2.4s, v20.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}]",
            "ldp q4, q5, [{op}, #32]", "fcvtl v1.4s, v21.4h", "fcvtl2 v2.4s, v21.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #32]",
            "ldp q4, q5, [{op}, #64]", "fcvtl v1.4s, v22.4h", "fcvtl2 v2.4s, v22.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #64]",
            "ldp q4, q5, [{op}, #96]", "fcvtl v1.4s, v23.4h", "fcvtl2 v2.4s, v23.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "ldp q4, q5, [{op}]", "fcvtl v1.4s, v24.4h", "fcvtl2 v2.4s, v24.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}]",
            "ldp q4, q5, [{op}, #32]", "fcvtl v1.4s, v25.4h", "fcvtl2 v2.4s, v25.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #32]",
            "ldp q4, q5, [{op}, #64]", "fcvtl v1.4s, v26.4h", "fcvtl2 v2.4s, v26.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #64]",
            "ldp q4, q5, [{op}, #96]", "fcvtl v1.4s, v27.4h", "fcvtl2 v2.4s, v27.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            "ldp q4, q5, [{op}]", "fcvtl v1.4s, v28.4h", "fcvtl2 v2.4s, v28.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}]",
            "ldp q4, q5, [{op}, #32]", "fcvtl v1.4s, v29.4h", "fcvtl2 v2.4s, v29.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #32]",
            "ldp q4, q5, [{op}, #64]", "fcvtl v1.4s, v30.4h", "fcvtl2 v2.4s, v30.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #64]",
            "ldp q4, q5, [{op}, #96]", "fcvtl v1.4s, v31.4h", "fcvtl2 v2.4s, v31.8h",
            "fmla v4.4s, v1.4s, v3.4s", "fmla v5.4s, v2.4s, v3.4s", "stp q4, q5, [{op}, #96]",
            "5:",
            wp = inout(reg) wp => _,
            xp = inout(reg) xp => _,
            op = inout(reg) op => _,
            kp = inout(reg) k_pairs => _,
            krem = in(reg) k_rem,
            ostride = in(reg) out_row_stride_bytes,
            acc = in(reg) acc_flag,
            in("v3") v_alpha,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
    }
}

/// Cold tail helper for partial `oc_take < 4 || b_take < 32` FP16 `4×32` tiles.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[cold]
#[inline(never)]
// SAFETY: Caller verified runtime `FEAT_FP16`, `k_len >= 1`, `oc_take <= 4`, `b_take <= 32`,
// and valid `wp`/`xp`/`out_ptr` bounds.
unsafe fn gemm_f16_4x32_chunk_tail_asm(
    wp: *const u16,
    xp: *const u16,
    out_ptr: *mut f32,
    k_len: usize,
    b_cur: usize,
    oc_take: usize,
    b_take: usize,
    alpha: f32,
    accumulate: bool,
) {
    let mut tmp_h = [0u16; 4 * 32];
    let tmp_p = tmp_h.as_mut_ptr();
    let k_pairs = k_len >> 1;
    let k_rem = k_len & 1;
    // SAFETY: `tmp_h` holds 128 `u16` (256 bytes); asm uses only caller-saved `v0`, `v4..v7`, `v16..v31`.
    unsafe {
        core::arch::asm!(
            "movi v16.8h, #0",
            "movi v17.8h, #0",
            "movi v18.8h, #0",
            "movi v19.8h, #0",
            "movi v20.8h, #0",
            "movi v21.8h, #0",
            "movi v22.8h, #0",
            "movi v23.8h, #0",
            "movi v24.8h, #0",
            "movi v25.8h, #0",
            "movi v26.8h, #0",
            "movi v27.8h, #0",
            "movi v28.8h, #0",
            "movi v29.8h, #0",
            "movi v30.8h, #0",
            "movi v31.8h, #0",
            "cbz {kp}, 2f",
            "1:",
            "ldr q0, [{wp}], #16",
            "ldp q4, q5, [{xp}]",
            "ldp q6, q7, [{xp}, #32]",
            "fmla v16.8h, v4.8h, v0.h[0]",
            "fmla v17.8h, v5.8h, v0.h[0]",
            "fmla v18.8h, v6.8h, v0.h[0]",
            "fmla v19.8h, v7.8h, v0.h[0]",
            "fmla v20.8h, v4.8h, v0.h[1]",
            "fmla v21.8h, v5.8h, v0.h[1]",
            "fmla v22.8h, v6.8h, v0.h[1]",
            "fmla v23.8h, v7.8h, v0.h[1]",
            "fmla v24.8h, v4.8h, v0.h[2]",
            "fmla v25.8h, v5.8h, v0.h[2]",
            "fmla v26.8h, v6.8h, v0.h[2]",
            "fmla v27.8h, v7.8h, v0.h[2]",
            "fmla v28.8h, v4.8h, v0.h[3]",
            "fmla v29.8h, v5.8h, v0.h[3]",
            "fmla v30.8h, v6.8h, v0.h[3]",
            "fmla v31.8h, v7.8h, v0.h[3]",
            "ldp q4, q5, [{xp}, #64]",
            "ldp q6, q7, [{xp}, #96]",
            "add {xp}, {xp}, #128",
            "fmla v16.8h, v4.8h, v0.h[4]",
            "fmla v17.8h, v5.8h, v0.h[4]",
            "fmla v18.8h, v6.8h, v0.h[4]",
            "fmla v19.8h, v7.8h, v0.h[4]",
            "fmla v20.8h, v4.8h, v0.h[5]",
            "fmla v21.8h, v5.8h, v0.h[5]",
            "fmla v22.8h, v6.8h, v0.h[5]",
            "fmla v23.8h, v7.8h, v0.h[5]",
            "fmla v24.8h, v4.8h, v0.h[6]",
            "fmla v25.8h, v5.8h, v0.h[6]",
            "fmla v26.8h, v6.8h, v0.h[6]",
            "fmla v27.8h, v7.8h, v0.h[6]",
            "fmla v28.8h, v4.8h, v0.h[7]",
            "fmla v29.8h, v5.8h, v0.h[7]",
            "fmla v30.8h, v6.8h, v0.h[7]",
            "fmla v31.8h, v7.8h, v0.h[7]",
            "subs {kp}, {kp}, #1",
            "b.ne 1b",
            "2:",
            "cbz {krem}, 3f",
            "ldr d0, [{wp}], #8",
            "ldp q4, q5, [{xp}]",
            "ldp q6, q7, [{xp}, #32]",
            "fmla v16.8h, v4.8h, v0.h[0]",
            "fmla v17.8h, v5.8h, v0.h[0]",
            "fmla v18.8h, v6.8h, v0.h[0]",
            "fmla v19.8h, v7.8h, v0.h[0]",
            "fmla v20.8h, v4.8h, v0.h[1]",
            "fmla v21.8h, v5.8h, v0.h[1]",
            "fmla v22.8h, v6.8h, v0.h[1]",
            "fmla v23.8h, v7.8h, v0.h[1]",
            "fmla v24.8h, v4.8h, v0.h[2]",
            "fmla v25.8h, v5.8h, v0.h[2]",
            "fmla v26.8h, v6.8h, v0.h[2]",
            "fmla v27.8h, v7.8h, v0.h[2]",
            "fmla v28.8h, v4.8h, v0.h[3]",
            "fmla v29.8h, v5.8h, v0.h[3]",
            "fmla v30.8h, v6.8h, v0.h[3]",
            "fmla v31.8h, v7.8h, v0.h[3]",
            "3:",
            "stp q16, q17, [{tp}]",
            "stp q18, q19, [{tp}, #32]",
            "stp q20, q21, [{tp}, #64]",
            "stp q22, q23, [{tp}, #96]",
            "stp q24, q25, [{tp}, #128]",
            "stp q26, q27, [{tp}, #160]",
            "stp q28, q29, [{tp}, #192]",
            "stp q30, q31, [{tp}, #224]",
            wp = inout(reg) wp => _,
            xp = inout(reg) xp => _,
            tp = inout(reg) tmp_p => _,
            kp = inout(reg) k_pairs => _,
            krem = in(reg) k_rem,
            out("v0") _,
            out("v4") _,
            out("v5") _,
            out("v6") _,
            out("v7") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            out("v24") _,
            out("v25") _,
            out("v26") _,
            out("v27") _,
            out("v28") _,
            out("v29") _,
            out("v30") _,
            out("v31") _,
            options(nostack),
        );
        for r in 0..oc_take {
            let dst_row = out_ptr.add(r * b_cur);
            for i in 0..b_take {
                let v = f16_to_f32(tmp_h[r * 32 + i]) * alpha;
                if accumulate {
                    *dst_row.add(i) += v;
                } else {
                    *dst_row.add(i) = v;
                }
            }
        }
    }
}

/// Computes `C[c_out, b_cur] += alpha * W_packed @ X_packed` (or overwrites when `accumulate == false`)
/// using the whole-loop zero-spill inline-asm `FEAT_FP16` `fmla .8h` 4×32 microkernel
/// flushing FP16 accumulators into `out` every `k_chunk` steps (zero `f_acc` stack buffer).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified `is_aarch64_feature_detected!("fp16")` and validated slice dimensions.
unsafe fn gemm_f16_scaled_4x32_fp16(
    w_packed: &[u16],
    x_packed: &[u16],
    c_out: usize,
    c_in: usize,
    b_cur: usize,
    alpha: f32,
    k_chunk: usize,
    accumulate: bool,
    out: &mut [f32],
) {
    let k_step = k_chunk.max(1);
    let oc_tiles = c_out.div_ceil(4);
    let b_tiles = b_cur.div_ceil(32);
    assert!(w_packed.len() >= oc_tiles * c_in * 4);
    assert!(x_packed.len() >= b_tiles * c_in * 32);
    assert!(out.len() >= c_out * b_cur);

    if !alpha.is_finite() {
        out[..c_out * b_cur].fill(f32::NAN);
        return;
    }
    if alpha == 0.0 {
        if !accumulate {
            out[..c_out * b_cur].fill(0.0);
        }
        return;
    }

    let out_row_stride_bytes = b_cur * std::mem::size_of::<f32>();

    // SAFETY: Loop bounds ensure all packed reads and output writes stay within slices.
    unsafe {
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            let wp_base = w_packed.as_ptr().add(ot * c_in * 4);

            for bt in 0..b_tiles {
                let b0 = bt * 32;
                let b_take = (b_cur - b0).min(32);
                let xp_base = x_packed.as_ptr().add(bt * c_in * 32);
                let out_ptr = out.as_mut_ptr().add(oc0 * b_cur + b0);

                if oc_take == 4 && b_take == 32 {
                    let mut kk = 0usize;
                    while kk < c_in {
                        let k_len = (c_in - kk).min(k_step);
                        gemm_f16_4x32_chunk_full_asm(
                            wp_base.add(kk * 4),
                            xp_base.add(kk * 32),
                            out_ptr,
                            k_len,
                            out_row_stride_bytes,
                            alpha,
                            accumulate || kk > 0,
                        );
                        kk += k_len;
                    }
                } else {
                    let mut kk = 0usize;
                    while kk < c_in {
                        let k_len = (c_in - kk).min(k_step);
                        gemm_f16_4x32_chunk_tail_asm(
                            wp_base.add(kk * 4),
                            xp_base.add(kk * 32),
                            out_ptr,
                            k_len,
                            b_cur,
                            oc_take,
                            b_take,
                            alpha,
                            accumulate || kk > 0,
                        );
                        kk += k_len;
                    }
                }
            }
        }
    }
}

/// Computes `C[c_out, b_cur] (+)= alpha * W_packed @ X_packed` using baseline NEON `4x16` FP32.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn gemm_f32_4x16_neon(
    w_packed: &[f32],
    x_packed: &[f32],
    c_out: usize,
    c_in: usize,
    b_cur: usize,
    alpha: f32,
    accumulate: bool,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let oc_tiles = c_out.div_ceil(4);
    let b_tiles = b_cur.div_ceil(16);
    assert!(w_packed.len() >= oc_tiles * c_in * 4);
    assert!(x_packed.len() >= b_tiles * c_in * 16);
    assert!(out.len() >= c_out * b_cur);

    // SAFETY: NEON is mandatory on aarch64; slice lengths match packed dimensions.
    unsafe {
        let mut buf = [0.0f32; 4 * 16];
        let v_alpha = vdupq_n_f32(alpha);
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            let wp_base = w_packed.as_ptr().add(ot * c_in * 4);
            for bt in 0..b_tiles {
                let b0 = bt * 16;
                let b_take = (b_cur - b0).min(16);
                let xp_base = x_packed.as_ptr().add(bt * c_in * 16);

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

                for k in 0..c_in {
                    let wv = vld1q_f32(wp_base.add(k * 4));
                    let xp = xp_base.add(k * 16);
                    let x0 = vld1q_f32(xp);
                    let x1 = vld1q_f32(xp.add(4));
                    let x2 = vld1q_f32(xp.add(8));
                    let x3 = vld1q_f32(xp.add(12));

                    a00 = vfmaq_laneq_f32::<0>(a00, x0, wv);
                    a01 = vfmaq_laneq_f32::<0>(a01, x1, wv);
                    a02 = vfmaq_laneq_f32::<0>(a02, x2, wv);
                    a03 = vfmaq_laneq_f32::<0>(a03, x3, wv);

                    a10 = vfmaq_laneq_f32::<1>(a10, x0, wv);
                    a11 = vfmaq_laneq_f32::<1>(a11, x1, wv);
                    a12 = vfmaq_laneq_f32::<1>(a12, x2, wv);
                    a13 = vfmaq_laneq_f32::<1>(a13, x3, wv);

                    a20 = vfmaq_laneq_f32::<2>(a20, x0, wv);
                    a21 = vfmaq_laneq_f32::<2>(a21, x1, wv);
                    a22 = vfmaq_laneq_f32::<2>(a22, x2, wv);
                    a23 = vfmaq_laneq_f32::<2>(a23, x3, wv);

                    a30 = vfmaq_laneq_f32::<3>(a30, x0, wv);
                    a31 = vfmaq_laneq_f32::<3>(a31, x1, wv);
                    a32 = vfmaq_laneq_f32::<3>(a32, x2, wv);
                    a33 = vfmaq_laneq_f32::<3>(a33, x3, wv);
                }

                let rows = [
                    [a00, a01, a02, a03],
                    [a10, a11, a12, a13],
                    [a20, a21, a22, a23],
                    [a30, a31, a32, a33],
                ];
                if oc_take == 4 && b_take == 16 {
                    let mut op = out.as_mut_ptr().add(oc0 * b_cur + b0);
                    if accumulate {
                        for row in &rows {
                            vst1q_f32(op, vfmaq_f32(vld1q_f32(op), row[0], v_alpha));
                            vst1q_f32(op.add(4), vfmaq_f32(vld1q_f32(op.add(4)), row[1], v_alpha));
                            vst1q_f32(op.add(8), vfmaq_f32(vld1q_f32(op.add(8)), row[2], v_alpha));
                            vst1q_f32(
                                op.add(12),
                                vfmaq_f32(vld1q_f32(op.add(12)), row[3], v_alpha),
                            );
                            op = op.add(b_cur);
                        }
                    } else if alpha == 1.0 {
                        for row in &rows {
                            vst1q_f32(op, row[0]);
                            vst1q_f32(op.add(4), row[1]);
                            vst1q_f32(op.add(8), row[2]);
                            vst1q_f32(op.add(12), row[3]);
                            op = op.add(b_cur);
                        }
                    } else {
                        for row in &rows {
                            vst1q_f32(op, vmulq_f32(row[0], v_alpha));
                            vst1q_f32(op.add(4), vmulq_f32(row[1], v_alpha));
                            vst1q_f32(op.add(8), vmulq_f32(row[2], v_alpha));
                            vst1q_f32(op.add(12), vmulq_f32(row[3], v_alpha));
                            op = op.add(b_cur);
                        }
                    }
                } else {
                    for (r, row) in rows.iter().enumerate() {
                        let p = buf.as_mut_ptr().add(r * 16);
                        vst1q_f32(p, row[0]);
                        vst1q_f32(p.add(4), row[1]);
                        vst1q_f32(p.add(8), row[2]);
                        vst1q_f32(p.add(12), row[3]);
                    }
                    for r in 0..oc_take {
                        let src_row = &buf[r * 16..r * 16 + b_take];
                        let dst_row =
                            &mut out[(oc0 + r) * b_cur + b0..(oc0 + r) * b_cur + b0 + b_take];
                        if accumulate {
                            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                                *d += alpha * s;
                            }
                        } else {
                            for (d, &s) in dst_row.iter_mut().zip(src_row.iter()) {
                                *d = alpha * s;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Dispatches one pre-packed `X` tile against one weight panel on `aarch64`.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_aarch64_real_prepacked(
    mode: FastConvMode,
    use_hw_fp16: bool,
    w_f16: &[u16],
    w_f32: &[f32],
    w_unscale: f32,
    x_f16_packed: &[u16],
    x_f32_packed: &[f32],
    x_unscale: f32,
    c_out: usize,
    c_in: usize,
    b_cur: usize,
    sign: f32,
    k_chunk: usize,
    accumulate: bool,
    out: &mut [f32],
) {
    if mode.is_fp16() {
        let alpha = sign * w_unscale * x_unscale;
        if use_hw_fp16 {
            // SAFETY: `use_hw_fp16` is set from `is_aarch64_feature_detected!("fp16")`.
            unsafe {
                gemm_f16_scaled_4x32_fp16(
                    w_f16,
                    x_f16_packed,
                    c_out,
                    c_in,
                    b_cur,
                    alpha,
                    k_chunk,
                    accumulate,
                    out,
                );
            }
        } else {
            let mut wf = vec![0.0f32; w_f16.len()];
            for (d, &h) in wf.iter_mut().zip(w_f16.iter()) {
                *d = f16_to_f32(h);
            }
            let bt_tiles = b_cur.div_ceil(32);
            let mut xf = vec![0.0f32; c_in * b_cur];
            for bt in 0..bt_tiles {
                let b0 = bt * 32;
                let b_take = (b_cur - b0).min(32);
                for k in 0..c_in {
                    for i in 0..b_take {
                        xf[k * b_cur + b0 + i] =
                            f16_to_f32(x_f16_packed[bt * c_in * 32 + k * 32 + i]);
                    }
                }
            }
            let mut x_f32_tmp = vec![0.0f32; b_cur.div_ceil(16) * c_in * 16];
            pack_x_f32_aarch64(&xf, c_in, b_cur, &mut x_f32_tmp);
            gemm_f32_4x16_neon(&wf, &x_f32_tmp, c_out, c_in, b_cur, alpha, accumulate, out);
        }
    } else {
        gemm_f32_4x16_neon(
            w_f32,
            x_f32_packed,
            c_out,
            c_in,
            b_cur,
            sign,
            accumulate,
            out,
        );
    }
}

/// Exact IEEE-754 binary16 round-to-nearest-even conversion from `f64`.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
pub(super) fn f64_to_f16_exact(v: f64) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 63) as u16) << 15;
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    if exp == 0x7ff {
        return if mant != 0 { 0x7e00 } else { sign | 0x7c00 };
    }
    if exp == 0 {
        return sign;
    }
    let e = exp - 1023;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let he = (e + 15) as u16;
        let hmant = (mant >> 42) as u16;
        let rem = mant & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        let round_up = rem > half || (rem == half && (hmant & 1) == 1);
        let res = (he << 10) | hmant;
        return sign | if round_up { res + 1 } else { res };
    }
    if e >= -25 {
        let sig = (1u64 << 52) | mant;
        let shift = (28 - e) as u32;
        let hmant = (sig >> shift) as u16;
        let rem = sig & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        let round_up = rem > half || (rem == half && (hmant & 1) == 1);
        return sign | if round_up { hmant + 1 } else { hmant };
    }
    sign
}

/// Exact IEEE-754 binary16 fused multiply-add matching ARM `fmla .8h` bit-for-bit.
///
/// The product `a * b` of two binary16 inputs (each 11 bits) fits exactly in `f64` (22 bits).
/// A Knuth TwoSum residual detects any exact binary16 midpoint tie break before rounding once RNE.
#[cfg(all(test, not(target_arch = "aarch64")))]
#[inline]
pub(super) fn f16_fma(acc: u16, a: u16, b: u16) -> u16 {
    let af = f64::from(f16_to_f32(a));
    let bf = f64::from(f16_to_f32(b));
    let cf = f64::from(f16_to_f32(acc));
    let p = af * bf;
    let mut s = cf + p;
    if s.is_finite() {
        let v = s - cf;
        let e = (cf - (s - v)) + (p - v);
        if e != 0.0 && s != 0.0 {
            let sb = s.to_bits();
            let inc = (s > 0.0) == (e > 0.0);
            s = f64::from_bits(if inc { sb + 1 } else { sb - 1 });
        }
    }
    f64_to_f16_exact(s)
}

/// Exact IEEE-754 binary16 addition matching ARM `fadd .8h` bit-for-bit.
#[cfg(all(test, not(target_arch = "aarch64")))]
#[inline]
pub(super) fn f16_add(a: u16, b: u16) -> u16 {
    f64_to_f16_exact(f64::from(f16_to_f32(a)) + f64::from(f16_to_f32(b)))
}

/// Rounds an `f64` directly to an exact IEEE-754 binary16 value represented as `f64`.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn round_f64_to_f16_f64_exact(s: f64) -> f64 {
    let bits = s.to_bits();
    let exp = (bits >> 52) & 0x7ff;
    if (1009..=1038).contains(&exp) {
        const RNE_HALF_M1: u64 = (1u64 << 41) - 1;
        const MANT_MASK: u64 = !((1u64 << 42) - 1);
        let rounded = bits.wrapping_add(RNE_HALF_M1 + ((bits >> 42) & 1)) & MANT_MASK;
        let r_exp = (rounded >> 52) & 0x7ff;
        if r_exp <= 1038 {
            return f64::from_bits(rounded);
        }
        return f64::from_bits((bits & (1u64 << 63)) | f64::INFINITY.to_bits());
    }
    f64::from(f16_to_f32(f64_to_f16_exact(s)))
}

/// Exact IEEE-754 binary16 FMA operating on exact binary16 values kept in `f64` registers.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(super) fn f16_fma_f64_exact(acc: f64, a: f64, b: f64) -> f64 {
    let p = a * b;
    let mut s = acc + p;
    if s.is_finite() {
        let v = s - acc;
        let e = (acc - (s - v)) + (p - v);
        if e != 0.0 && s != 0.0 {
            let sb = s.to_bits();
            let inc = (s > 0.0) == (e > 0.0);
            s = f64::from_bits(if inc { sb + 1 } else { sb - 1 });
        }
    }
    round_f64_to_f16_f64_exact(s)
}

/// Scalar/non-aarch64 dynamic scaling into packed IEEE binary16 `u16` values.
#[cfg(not(target_arch = "aarch64"))]
pub(super) fn simulate_f16_scaled_panel_u16(src: &[f32], dst: &mut [u16]) -> f32 {
    let max_abs = max_abs_slice(src);
    let (unscale, inv) = compute_fp16_scale(max_abs);
    if !unscale.is_finite() {
        dst[..src.len()].fill(0x7e00);
        return f32::NAN;
    }
    if unscale == 0.0 {
        dst[..src.len()].fill(0);
        return 0.0;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(s * inv);
    }
    unscale
}

/// Exact non-`aarch64` simulation of `gemm_f16_scaled_4x32_fp16` matching ARM `fmla .8h`
/// bit-for-bit on `u16` inputs and FP16 accumulators, flushing to FP32 every `k_chunk` steps.
#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_host_f16_acc_exact(
    w_f16: &[u16],   // [c_out, c_in]
    x_t_f16: &[u16], // [b_cur, c_in]
    c_out: usize,
    c_in: usize,
    b_cur: usize,
    alpha: f32,
    k_chunk: usize,
    accumulate: bool,
    out: &mut [f32], // [c_out, b_cur]
) {
    if !alpha.is_finite() {
        out[..c_out * b_cur].fill(f32::NAN);
        return;
    }
    if alpha == 0.0 {
        if !accumulate {
            out[..c_out * b_cur].fill(0.0);
        }
        return;
    }
    let k_step = k_chunk.max(1);
    let mut w_f64 = vec![0.0f64; c_out * c_in];
    for (d, &h) in w_f64.iter_mut().zip(w_f16.iter()) {
        *d = f64::from(f16_to_f32(h));
    }
    let mut x_f64 = vec![0.0f64; c_in * b_cur];
    for bi in 0..b_cur {
        let src = &x_t_f16[bi * c_in..(bi + 1) * c_in];
        for (k, &h) in src.iter().enumerate() {
            x_f64[k * b_cur + bi] = f64::from(f16_to_f32(h));
        }
    }

    for oc in 0..c_out {
        let w_row = &w_f64[oc * c_in..(oc + 1) * c_in];
        let out_row = &mut out[oc * b_cur..(oc + 1) * b_cur];
        let mut bi = 0usize;
        while bi + 8 <= b_cur {
            let mut kk = 0usize;
            while kk < c_in {
                let k_end = (kk + k_step).min(c_in);
                let mut acc = [0.0f64; 8];
                for (k, &wv) in w_row.iter().enumerate().take(k_end).skip(kk) {
                    let xr = &x_f64[k * b_cur + bi..k * b_cur + bi + 8];
                    for j in 0..8 {
                        acc[j] = f16_fma_f64_exact(acc[j], wv, xr[j]);
                    }
                }
                if accumulate || kk > 0 {
                    for j in 0..8 {
                        out_row[bi + j] += (acc[j] as f32) * alpha;
                    }
                } else {
                    for j in 0..8 {
                        out_row[bi + j] = (acc[j] as f32) * alpha;
                    }
                }
                kk = k_end;
            }
            bi += 8;
        }
        while bi < b_cur {
            let mut kk = 0usize;
            while kk < c_in {
                let k_end = (kk + k_step).min(c_in);
                let mut acc = 0.0f64;
                for (k, &wv) in w_row.iter().enumerate().take(k_end).skip(kk) {
                    acc = f16_fma_f64_exact(acc, wv, x_f64[k * b_cur + bi]);
                }
                if accumulate || kk > 0 {
                    out_row[bi] += (acc as f32) * alpha;
                } else {
                    out_row[bi] = (acc as f32) * alpha;
                }
                kk = k_end;
            }
            bi += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn gemm_host_acc(
    w: &[f32],   // [c_out, c_in]
    x_t: &[f32], // [b_cur, c_in]
    c_out: usize,
    c_in: usize,
    b_cur: usize,
    alpha: f32,
    accumulate: bool,
    out: &mut [f32], // [c_out, b_cur]
) {
    if !alpha.is_finite() {
        out[..c_out * b_cur].fill(f32::NAN);
        return;
    }
    if alpha == 0.0 {
        if !accumulate {
            out[..c_out * b_cur].fill(0.0);
        }
        return;
    }
    let pool_1 = CpuPool::new(1);
    if alpha == 1.0 && !accumulate {
        crate::kernels::linear_f32(&pool_1, w, x_t, None, c_out, c_in, b_cur, out);
        return;
    }
    let mut tmp = vec![0.0f32; c_out * b_cur];
    crate::kernels::linear_f32(&pool_1, w, x_t, None, c_out, c_in, b_cur, &mut tmp);
    if accumulate {
        for (d, &s) in out.iter_mut().zip(tmp.iter()) {
            *d += alpha * s;
        }
    } else {
        for (d, &s) in out.iter_mut().zip(tmp.iter()) {
            *d = alpha * s;
        }
    }
}
