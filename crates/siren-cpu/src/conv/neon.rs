// ============================================================================
// aarch64 NEON & FEAT_FP16 kernels
// ============================================================================

#[cfg(target_arch = "aarch64")]
pub(super) const FP16_MAX_ABS: f32 = 128.0;
#[cfg(target_arch = "aarch64")]
pub(super) const FP16_MAX_SUM_BOUND: f32 = 32_768.0;

/// Converts `len` `f32` values at `src` into IEEE 754 `f16` bits at `dst` using
/// ARMv8.0 AdvSIMD `fcvtn`/`fcvtn2`.
///
/// Returns `Some(max_abs)` if every element is finite, or `None` if any element
/// is `NaN` or `±Inf`.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Caller guarantees `src` is readable for `len` `f32` values and `dst` is
// writable for `len` `u16` values (non-overlapping).
pub(super) unsafe fn pack_f32_to_f16_neon(
    src: *const f32,
    dst: *mut u16,
    len: usize,
) -> Option<f32> {
    use std::arch::aarch64::*;
    // SAFETY: All intrinsics are baseline ARMv8.0 NEON; pointer offsets are `< len`.
    unsafe {
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let v0 = vld1q_f32(src.add(i));
            let v1 = vld1q_f32(src.add(i + 4));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
            let h: uint16x8_t;
            // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions with no memory effects.
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) v0,
                hi = in(vreg) v1,
                out = out(vreg) h,
                options(pure, nomem, nostack),
            );
            vst1q_u16(dst.add(i), h);
            i += 8;
        }
        // `vmaxq_f32` / `vmaxvq_f32` map to FMAX / FMAXV, which propagate NaN and Inf.
        let mut max_abs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if !max_abs.is_finite() {
            return None;
        }
        while i < len {
            let v = *src.add(i);
            let av = v.abs();
            if !av.is_finite() {
                return None;
            }
            if av > max_abs {
                max_abs = av;
            }
            let h_bits: u32;
            // SAFETY: `fcvt` (single-to-half) is mandatory ARMv8.0 FP with no memory effects.
            core::arch::asm!(
                "fcvt {h:h}, {s:s}",
                "fmov {bits:w}, {h:s}",
                s = in(vreg) v,
                h = out(vreg) _,
                bits = out(reg) h_bits,
                options(pure, nomem, nostack),
            );
            *dst.add(i) = h_bits as u16;
            i += 1;
        }
        Some(max_abs)
    }
}

/// Packs 4 output channels of `conv1d` weights `[oc..oc+4, ic_start..ic_end, 0..kernel]`
/// into contiguous `[ic_len * kernel, 4]` `f32` layout.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Caller guarantees `oc + 3 < c_out`, `ic_start + ic_len <= ic_per_g`,
// and `dst` holds at least `ic_len * kernel * 4` floats.
pub(super) unsafe fn pack_w_f32_oc4(
    w_ptr: *const f32,
    oc: usize,
    ic_start: usize,
    ic_len: usize,
    ic_per_g: usize,
    kernel: usize,
    dst: *mut f32,
) {
    let w_oc_stride = ic_per_g * kernel;
    let base_off = oc * w_oc_stride + ic_start * kernel;
    // SAFETY: Caller validated bounds for all 4 output channels across `ic_len * kernel`.
    unsafe {
        let w0 = w_ptr.add(base_off);
        let w1 = w0.add(w_oc_stride);
        let w2 = w1.add(w_oc_stride);
        let w3 = w2.add(w_oc_stride);
        let n = ic_len * kernel;
        let mut dp = dst;
        for idx in 0..n {
            *dp = *w0.add(idx);
            *dp.add(1) = *w1.add(idx);
            *dp.add(2) = *w2.add(idx);
            *dp.add(3) = *w3.add(idx);
            dp = dp.add(4);
        }
    }
}

/// Packs 4 output channels of `conv1d` weights `[oc..oc+4, ic_start..ic_end, 0..kernel]`
/// into contiguous `[ic_len * kernel, 4]` `f16` layout using `fcvtn`/`fcvtn2`.
///
/// Returns `Some(max_abs)` if every element is finite, or `None` otherwise.
#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: Caller guarantees `oc + 3 < c_out`, `ic_start + ic_len <= ic_per_g`,
// and `dst` holds at least `ic_len * kernel * 4` `u16` values.
pub(super) unsafe fn pack_w_f16_oc4(
    w_ptr: *const f32,
    oc: usize,
    ic_start: usize,
    ic_len: usize,
    ic_per_g: usize,
    kernel: usize,
    dst: *mut u16,
) -> Option<f32> {
    use std::arch::aarch64::*;
    let w_oc_stride = ic_per_g * kernel;
    let base_off = oc * w_oc_stride + ic_start * kernel;
    let n = ic_len * kernel;
    // SAFETY: Caller validated bounds for all 4 output channels across `n` taps.
    unsafe {
        let w0 = w_ptr.add(base_off);
        let w1 = w0.add(w_oc_stride);
        let w2 = w1.add(w_oc_stride);
        let w3 = w2.add(w_oc_stride);

        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut idx = 0usize;
        let mut dp = dst;

        while idx + 2 <= n {
            let a = [*w0.add(idx), *w1.add(idx), *w2.add(idx), *w3.add(idx)];
            let b = [
                *w0.add(idx + 1),
                *w1.add(idx + 1),
                *w2.add(idx + 1),
                *w3.add(idx + 1),
            ];
            let v0 = vld1q_f32(a.as_ptr());
            let v1 = vld1q_f32(b.as_ptr());
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(v1));
            let h: uint16x8_t;
            // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0 AdvSIMD instructions.
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                lo = in(vreg) v0,
                hi = in(vreg) v1,
                out = out(vreg) h,
                options(pure, nomem, nostack),
            );
            vst1q_u16(dp, h);
            dp = dp.add(8);
            idx += 2;
        }
        if idx < n {
            let a = [*w0.add(idx), *w1.add(idx), *w2.add(idx), *w3.add(idx)];
            let v0 = vld1q_f32(a.as_ptr());
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(v0));
            let h: uint16x4_t;
            // SAFETY: `fcvtn` is a mandatory ARMv8.0 AdvSIMD instruction.
            core::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                lo = in(vreg) v0,
                out = out(vreg) h,
                options(pure, nomem, nostack),
            );
            vst1_u16(dp, h);
        }
        let max_abs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if max_abs.is_finite() {
            Some(max_abs)
        } else {
            None
        }
    }
}

/// Computes a 4 output channel × 32 time step FP16 chunk using `FEAT_FP16`
/// (`fmla .8h` indexed by lane), widens the 16 `f16` accumulators via
/// `fcvtl`/`fcvtl2`, and writes/accumulates into FP32 output rows.
///
/// Uses `v0` (weight), `v4..v7` (input), `v16..v31` (accumulators); zero
/// callee-saved `d8..d15` registers touched and zero stack spills.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified runtime `FEAT_FP16` support, `ic_len >= 1`, `kernel >= 1`,
// valid `x_row`/`w_ptr` spans for `ic_len` rows and `kernel` taps stepping by
// `x_step_bytes`, valid `bias4`, and disjoint `out_ptr` for 4 rows × 32 `f32` elements.
pub(super) unsafe fn conv1d_fp16_4x32_chunk(
    x_row: *const u16,
    w_ptr: *const u16,
    out_ptr: *mut f32,
    bias4: *const f32,
    ic_len: usize,
    kernel: usize,
    x_row_stride_bytes: usize,
    x_step_bytes: isize,
    out_row_stride_bytes: usize,
    first_write: bool,
) {
    if ic_len == 0 || kernel == 0 {
        return;
    }
    let first_flag = usize::from(first_write);
    // SAFETY: Caller verified `FEAT_FP16` and all pointer/stride bounds; the asm block
    // uses only caller-saved `v0..v7` and `v16..v31` with no stack accesses.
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
            "1:",
            "mov {xp}, {xr}",
            "mov {ki}, {klen}",
            "2:",
            "ldp q4, q5, [{xp}]",
            "ldp q6, q7, [{xp}, #32]",
            "ldr d0, [{wp}], #8",
            "add {xp}, {xp}, {xstep}",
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
            "subs {ki}, {ki}, #1",
            "b.ne 2b",
            "add {xr}, {xr}, {xstride}",
            "subs {ic}, {ic}, #1",
            "b.ne 1b",
            // Flush 4 rows x 32 f16 accumulators -> f32 output.
            "cbz {first}, 3f",
            "ldr q0, [{bp}]",
            // Row 0
            "dup v3.4s, v0.s[0]",
            "fcvtl v1.4s, v16.4h",
            "fcvtl2 v2.4s, v16.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v17.4h",
            "fcvtl2 v2.4s, v17.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v18.4h",
            "fcvtl2 v2.4s, v18.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v19.4h",
            "fcvtl2 v2.4s, v19.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 1
            "dup v3.4s, v0.s[1]",
            "fcvtl v1.4s, v20.4h",
            "fcvtl2 v2.4s, v20.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v21.4h",
            "fcvtl2 v2.4s, v21.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v22.4h",
            "fcvtl2 v2.4s, v22.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v23.4h",
            "fcvtl2 v2.4s, v23.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 2
            "dup v3.4s, v0.s[2]",
            "fcvtl v1.4s, v24.4h",
            "fcvtl2 v2.4s, v24.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v25.4h",
            "fcvtl2 v2.4s, v25.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v26.4h",
            "fcvtl2 v2.4s, v26.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v27.4h",
            "fcvtl2 v2.4s, v27.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 3
            "dup v3.4s, v0.s[3]",
            "fcvtl v1.4s, v28.4h",
            "fcvtl2 v2.4s, v28.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v29.4h",
            "fcvtl2 v2.4s, v29.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v30.4h",
            "fcvtl2 v2.4s, v30.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v31.4h",
            "fcvtl2 v2.4s, v31.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #96]",
            "b 4f",
            "3:",
            // Accumulate onto existing f32 output rows.
            // Row 0
            "fcvtl v1.4s, v16.4h",
            "fcvtl2 v2.4s, v16.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v17.4h",
            "fcvtl2 v2.4s, v17.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v18.4h",
            "fcvtl2 v2.4s, v18.8h",
            "ldp q3, q4, [{op}, #64]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v19.4h",
            "fcvtl2 v2.4s, v19.8h",
            "ldp q3, q4, [{op}, #96]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 1
            "fcvtl v1.4s, v20.4h",
            "fcvtl2 v2.4s, v20.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v21.4h",
            "fcvtl2 v2.4s, v21.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v22.4h",
            "fcvtl2 v2.4s, v22.8h",
            "ldp q3, q4, [{op}, #64]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v23.4h",
            "fcvtl2 v2.4s, v23.8h",
            "ldp q3, q4, [{op}, #96]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 2
            "fcvtl v1.4s, v24.4h",
            "fcvtl2 v2.4s, v24.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v25.4h",
            "fcvtl2 v2.4s, v25.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v26.4h",
            "fcvtl2 v2.4s, v26.8h",
            "ldp q3, q4, [{op}, #64]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v27.4h",
            "fcvtl2 v2.4s, v27.8h",
            "ldp q3, q4, [{op}, #96]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #96]",
            "add {op}, {op}, {ostride}",
            // Row 3
            "fcvtl v1.4s, v28.4h",
            "fcvtl2 v2.4s, v28.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v29.4h",
            "fcvtl2 v2.4s, v29.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "fcvtl v1.4s, v30.4h",
            "fcvtl2 v2.4s, v30.8h",
            "ldp q3, q4, [{op}, #64]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #64]",
            "fcvtl v1.4s, v31.4h",
            "fcvtl2 v2.4s, v31.8h",
            "ldp q3, q4, [{op}, #96]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #96]",
            "4:",
            xr = inout(reg) x_row => _,
            wp = inout(reg) w_ptr => _,
            op = inout(reg) out_ptr => _,
            ic = inout(reg) ic_len => _,
            xp = out(reg) _,
            ki = out(reg) _,
            klen = in(reg) kernel,
            xstride = in(reg) x_row_stride_bytes,
            xstep = in(reg) x_step_bytes,
            ostride = in(reg) out_row_stride_bytes,
            bp = in(reg) bias4,
            first = in(reg) first_flag,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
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

/// Computes a 4 output channel × 16 time step FP16 chunk using `FEAT_FP16`
/// (`fmla .8h` indexed by lane), widens the 8 `f16` accumulators via
/// `fcvtl`/`fcvtl2`, and writes/accumulates into FP32 output rows.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "fp16")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller verified runtime `FEAT_FP16` support, `ic_len >= 1`, `kernel >= 1`,
// valid `x_row`/`w_ptr` spans for `ic_len` rows and `kernel` taps stepping by
// `x_step_bytes`, valid `bias4`, and disjoint `out_ptr` for 4 rows × 16 `f32` elements.
pub(super) unsafe fn conv1d_fp16_4x16_chunk(
    x_row: *const u16,
    w_ptr: *const u16,
    out_ptr: *mut f32,
    bias4: *const f32,
    ic_len: usize,
    kernel: usize,
    x_row_stride_bytes: usize,
    x_step_bytes: isize,
    out_row_stride_bytes: usize,
    first_write: bool,
) {
    if ic_len == 0 || kernel == 0 {
        return;
    }
    let first_flag = usize::from(first_write);
    // SAFETY: Caller verified `FEAT_FP16` and all pointer/stride bounds; the asm block
    // uses only caller-saved `v0..v5` and `v16..v23` with no stack accesses.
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
            "1:",
            "mov {xp}, {xr}",
            "mov {ki}, {klen}",
            "2:",
            "ldp q4, q5, [{xp}]",
            "ldr d0, [{wp}], #8",
            "add {xp}, {xp}, {xstep}",
            "fmla v16.8h, v4.8h, v0.h[0]",
            "fmla v17.8h, v5.8h, v0.h[0]",
            "fmla v18.8h, v4.8h, v0.h[1]",
            "fmla v19.8h, v5.8h, v0.h[1]",
            "fmla v20.8h, v4.8h, v0.h[2]",
            "fmla v21.8h, v5.8h, v0.h[2]",
            "fmla v22.8h, v4.8h, v0.h[3]",
            "fmla v23.8h, v5.8h, v0.h[3]",
            "subs {ki}, {ki}, #1",
            "b.ne 2b",
            "add {xr}, {xr}, {xstride}",
            "subs {ic}, {ic}, #1",
            "b.ne 1b",
            // Flush 4 rows x 16 f16 accumulators -> f32 output.
            "cbz {first}, 3f",
            "ldr q0, [{bp}]",
            // Row 0
            "dup v3.4s, v0.s[0]",
            "fcvtl v1.4s, v16.4h",
            "fcvtl2 v2.4s, v16.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v17.4h",
            "fcvtl2 v2.4s, v17.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 1
            "dup v3.4s, v0.s[1]",
            "fcvtl v1.4s, v18.4h",
            "fcvtl2 v2.4s, v18.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v19.4h",
            "fcvtl2 v2.4s, v19.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 2
            "dup v3.4s, v0.s[2]",
            "fcvtl v1.4s, v20.4h",
            "fcvtl2 v2.4s, v20.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v21.4h",
            "fcvtl2 v2.4s, v21.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 3
            "dup v3.4s, v0.s[3]",
            "fcvtl v1.4s, v22.4h",
            "fcvtl2 v2.4s, v22.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v23.4h",
            "fcvtl2 v2.4s, v23.8h",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v3.4s",
            "stp q1, q2, [{op}, #32]",
            "b 4f",
            "3:",
            // Row 0
            "fcvtl v1.4s, v16.4h",
            "fcvtl2 v2.4s, v16.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v17.4h",
            "fcvtl2 v2.4s, v17.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 1
            "fcvtl v1.4s, v18.4h",
            "fcvtl2 v2.4s, v18.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v19.4h",
            "fcvtl2 v2.4s, v19.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 2
            "fcvtl v1.4s, v20.4h",
            "fcvtl2 v2.4s, v20.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v21.4h",
            "fcvtl2 v2.4s, v21.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "add {op}, {op}, {ostride}",
            // Row 3
            "fcvtl v1.4s, v22.4h",
            "fcvtl2 v2.4s, v22.8h",
            "ldp q3, q4, [{op}]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}]",
            "fcvtl v1.4s, v23.4h",
            "fcvtl2 v2.4s, v23.8h",
            "ldp q3, q4, [{op}, #32]",
            "fadd v1.4s, v1.4s, v3.4s",
            "fadd v2.4s, v2.4s, v4.4s",
            "stp q1, q2, [{op}, #32]",
            "4:",
            xr = inout(reg) x_row => _,
            wp = inout(reg) w_ptr => _,
            op = inout(reg) out_ptr => _,
            ic = inout(reg) ic_len => _,
            xp = out(reg) _,
            ki = out(reg) _,
            klen = in(reg) kernel,
            xstride = in(reg) x_row_stride_bytes,
            xstep = in(reg) x_step_bytes,
            ostride = in(reg) out_row_stride_bytes,
            bp = in(reg) bias4,
            first = in(reg) first_flag,
            out("v0") _,
            out("v1") _,
            out("v2") _,
            out("v3") _,
            out("v4") _,
            out("v5") _,
            out("v16") _,
            out("v17") _,
            out("v18") _,
            out("v19") _,
            out("v20") _,
            out("v21") _,
            out("v22") _,
            out("v23") _,
            options(nostack),
        );
    }
}

/// ARMv8.0 NEON FP32 packed 4-output-channel kernel using single `ldr q` weight
/// loads + indexed `vfmaq_laneq_f32` (`fmla .4s, vX.4s, vW.s[lane]`).
///
/// Works for both `conv1d` (`x_step = dilation as isize`) and `conv_transpose1d`
/// (`x_step = -1`), and writes either fresh values (`bias` init when
/// `!add_to_out`) or accumulates onto existing output rows (`add_to_out`).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees `x_base` covers `ic_len` rows with valid tap reads at
// `x_base + ic * x_row_stride + d + ki * x_step` for `d in 0..len`, `w_packed` holds
// `ic_len * kernel * 4` floats, and `out_base` is disjoint for 4 rows × `len` floats.
pub(super) unsafe fn conv1d_s1_neon_packed_f32_oc4(
    x_base: *const f32,
    w_packed: *const f32,
    bias4: [f32; 4],
    out_base: *mut f32,
    ic_len: usize,
    kernel: usize,
    x_row_stride: usize,
    x_step: isize,
    out_row_stride: usize,
    len: usize,
    add_to_out: bool,
) {
    use std::arch::aarch64::*;

    let mut d = 0usize;
    // 4 output channels × 16 time steps (16 acc + 4 x + 1 w = 21 / 32 NEON regs).
    while d + 16 <= len {
        // SAFETY: Disjoint output slice for `d..d+16` or pure register splat.
        let (
            mut a00,
            mut a01,
            mut a02,
            mut a03,
            mut a10,
            mut a11,
            mut a12,
            mut a13,
            mut a20,
            mut a21,
            mut a22,
            mut a23,
            mut a30,
            mut a31,
            mut a32,
            mut a33,
            // SAFETY: Disjoint output slice for `d..d+16` or pure register splat.
        ) = unsafe {
            if add_to_out {
                let o0 = out_base.add(d);
                let o1 = o0.add(out_row_stride);
                let o2 = o1.add(out_row_stride);
                let o3 = o2.add(out_row_stride);
                (
                    vld1q_f32(o0),
                    vld1q_f32(o0.add(4)),
                    vld1q_f32(o0.add(8)),
                    vld1q_f32(o0.add(12)),
                    vld1q_f32(o1),
                    vld1q_f32(o1.add(4)),
                    vld1q_f32(o1.add(8)),
                    vld1q_f32(o1.add(12)),
                    vld1q_f32(o2),
                    vld1q_f32(o2.add(4)),
                    vld1q_f32(o2.add(8)),
                    vld1q_f32(o2.add(12)),
                    vld1q_f32(o3),
                    vld1q_f32(o3.add(4)),
                    vld1q_f32(o3.add(8)),
                    vld1q_f32(o3.add(12)),
                )
            } else {
                let b0 = vdupq_n_f32(bias4[0]);
                let b1 = vdupq_n_f32(bias4[1]);
                let b2 = vdupq_n_f32(bias4[2]);
                let b3 = vdupq_n_f32(bias4[3]);
                (
                    b0, b0, b0, b0, b1, b1, b1, b1, b2, b2, b2, b2, b3, b3, b3, b3,
                )
            }
        };

        let mut wp = w_packed;
        for ic in 0..ic_len {
            // SAFETY: Caller guarantees valid input rows for `ic < ic_len`.
            let mut xp = unsafe { x_base.add(ic * x_row_stride + d) };
            for _ki in 0..kernel {
                // SAFETY: Caller guarantees 16 readable floats per tap and `ic_len * kernel * 4` weights.
                unsafe {
                    let vx0 = vld1q_f32(xp);
                    let vx1 = vld1q_f32(xp.add(4));
                    let vx2 = vld1q_f32(xp.add(8));
                    let vx3 = vld1q_f32(xp.add(12));
                    let vw = vld1q_f32(wp);
                    wp = wp.add(4);
                    xp = xp.wrapping_offset(x_step);

                    a00 = vfmaq_laneq_f32::<0>(a00, vx0, vw);
                    a01 = vfmaq_laneq_f32::<0>(a01, vx1, vw);
                    a02 = vfmaq_laneq_f32::<0>(a02, vx2, vw);
                    a03 = vfmaq_laneq_f32::<0>(a03, vx3, vw);

                    a10 = vfmaq_laneq_f32::<1>(a10, vx0, vw);
                    a11 = vfmaq_laneq_f32::<1>(a11, vx1, vw);
                    a12 = vfmaq_laneq_f32::<1>(a12, vx2, vw);
                    a13 = vfmaq_laneq_f32::<1>(a13, vx3, vw);

                    a20 = vfmaq_laneq_f32::<2>(a20, vx0, vw);
                    a21 = vfmaq_laneq_f32::<2>(a21, vx1, vw);
                    a22 = vfmaq_laneq_f32::<2>(a22, vx2, vw);
                    a23 = vfmaq_laneq_f32::<2>(a23, vx3, vw);

                    a30 = vfmaq_laneq_f32::<3>(a30, vx0, vw);
                    a31 = vfmaq_laneq_f32::<3>(a31, vx1, vw);
                    a32 = vfmaq_laneq_f32::<3>(a32, vx2, vw);
                    a33 = vfmaq_laneq_f32::<3>(a33, vx3, vw);
                }
            }
        }

        // SAFETY: Disjoint worker output tile for 4 rows × `d..d+16`.
        unsafe {
            let o0 = out_base.add(d);
            vst1q_f32(o0, a00);
            vst1q_f32(o0.add(4), a01);
            vst1q_f32(o0.add(8), a02);
            vst1q_f32(o0.add(12), a03);
            let o1 = o0.add(out_row_stride);
            vst1q_f32(o1, a10);
            vst1q_f32(o1.add(4), a11);
            vst1q_f32(o1.add(8), a12);
            vst1q_f32(o1.add(12), a13);
            let o2 = o1.add(out_row_stride);
            vst1q_f32(o2, a20);
            vst1q_f32(o2.add(4), a21);
            vst1q_f32(o2.add(8), a22);
            vst1q_f32(o2.add(12), a23);
            let o3 = o2.add(out_row_stride);
            vst1q_f32(o3, a30);
            vst1q_f32(o3.add(4), a31);
            vst1q_f32(o3.add(8), a32);
            vst1q_f32(o3.add(12), a33);
        }
        d += 16;
    }

    while d + 4 <= len {
        // SAFETY: Disjoint output slice for `d..d+4` or pure register splat.
        let (mut a0, mut a1, mut a2, mut a3) = unsafe {
            if add_to_out {
                let o0 = out_base.add(d);
                (
                    vld1q_f32(o0),
                    vld1q_f32(o0.add(out_row_stride)),
                    vld1q_f32(o0.add(2 * out_row_stride)),
                    vld1q_f32(o0.add(3 * out_row_stride)),
                )
            } else {
                (
                    vdupq_n_f32(bias4[0]),
                    vdupq_n_f32(bias4[1]),
                    vdupq_n_f32(bias4[2]),
                    vdupq_n_f32(bias4[3]),
                )
            }
        };

        let mut wp = w_packed;
        for ic in 0..ic_len {
            // SAFETY: Caller guarantees valid input rows for `ic < ic_len`.
            let mut xp = unsafe { x_base.add(ic * x_row_stride + d) };
            for _ki in 0..kernel {
                // SAFETY: Caller guarantees 4 readable floats per tap and packed weight bounds.
                unsafe {
                    let vx = vld1q_f32(xp);
                    let vw = vld1q_f32(wp);
                    wp = wp.add(4);
                    xp = xp.wrapping_offset(x_step);
                    a0 = vfmaq_laneq_f32::<0>(a0, vx, vw);
                    a1 = vfmaq_laneq_f32::<1>(a1, vx, vw);
                    a2 = vfmaq_laneq_f32::<2>(a2, vx, vw);
                    a3 = vfmaq_laneq_f32::<3>(a3, vx, vw);
                }
            }
        }

        // SAFETY: Disjoint worker output tile for 4 rows × `d..d+4`.
        unsafe {
            let o0 = out_base.add(d);
            vst1q_f32(o0, a0);
            vst1q_f32(o0.add(out_row_stride), a1);
            vst1q_f32(o0.add(2 * out_row_stride), a2);
            vst1q_f32(o0.add(3 * out_row_stride), a3);
        }
        d += 4;
    }

    while d < len {
        // SAFETY: Disjoint output scalar elements at column `d`.
        let (mut a0, mut a1, mut a2, mut a3) = unsafe {
            if add_to_out {
                let o0 = out_base.add(d);
                (
                    *o0,
                    *o0.add(out_row_stride),
                    *o0.add(2 * out_row_stride),
                    *o0.add(3 * out_row_stride),
                )
            } else {
                (bias4[0], bias4[1], bias4[2], bias4[3])
            }
        };

        let mut wp = w_packed;
        for ic in 0..ic_len {
            // SAFETY: Caller guarantees valid input rows for `ic < ic_len`.
            let mut xp = unsafe { x_base.add(ic * x_row_stride + d) };
            for _ki in 0..kernel {
                // SAFETY: Caller guarantees valid tap reads and packed weight bounds.
                unsafe {
                    let xv = *xp;
                    xp = xp.wrapping_offset(x_step);
                    a0 += xv * *wp;
                    a1 += xv * *wp.add(1);
                    a2 += xv * *wp.add(2);
                    a3 += xv * *wp.add(3);
                    wp = wp.add(4);
                }
            }
        }

        // SAFETY: Disjoint worker output tile for 4 rows × column `d`.
        unsafe {
            let o0 = out_base.add(d);
            *o0 = a0;
            *o0.add(out_row_stride) = a1;
            *o0.add(2 * out_row_stride) = a2;
            *o0.add(3 * out_row_stride) = a3;
        }
        d += 1;
    }
}

/// Remainder `conv1d` stride=1 NEON FP32 helper for `< 4` output channels (also
/// supports `add_to_out` for `ic`-tiled accumulation).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid pointers and `t_start..t_end` inside `conv1d_s1_interior`.
pub(super) unsafe fn conv1d_s1_neon_oc_rem(
    x_ptr: *const f32,
    w_ptr: *const f32,
    bias_ptr: Option<*const f32>,
    out_ptr: *mut f32,
    ic_base: usize,
    ic_start: usize,
    ic_len: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
    oc_start: usize,
    oc_end: usize,
    t_start: usize,
    t_end: usize,
    add_to_out: bool,
) {
    use std::arch::aarch64::*;

    let w_oc_stride = ic_per_g * kernel;
    let x_base_g = (ic_base + ic_start) * t_in;
    for oc in oc_start..oc_end {
        let b0 = if add_to_out {
            0.0
        } else {
            bias_ptr.map_or(0.0, |p| {
                // SAFETY: `oc < oc_end <= c_out`.
                unsafe { *p.add(oc) }
            })
        };
        // SAFETY: `oc < oc_end <= c_out` and `ic_start < ic_per_g`.
        let w0_base = unsafe { w_ptr.add(oc * w_oc_stride + ic_start * kernel) };
        let mut to = t_start;
        while to + 8 <= t_end {
            // SAFETY: Disjoint output slice for `to..to+8` or pure register splat.
            let (mut a0, mut a1) = unsafe {
                if add_to_out {
                    let o0 = out_ptr.add(oc * t_out + to);
                    (vld1q_f32(o0), vld1q_f32(o0.add(4)))
                } else {
                    let v = vdupq_n_f32(b0);
                    (v, v)
                }
            };
            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_len {
                // SAFETY: Interior bounds guarantee 8 readable floats per tap.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_len * kernel`.
                    unsafe {
                        let xp = x_row.add(ki * dilation);
                        let vw = vdupq_n_f32(*w0_base.add(w_off + ki));
                        a0 = vfmaq_f32(a0, vw, vld1q_f32(xp));
                        a1 = vfmaq_f32(a1, vw, vld1q_f32(xp.add(4)));
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                let o0 = out_ptr.add(oc * t_out + to);
                vst1q_f32(o0, a0);
                vst1q_f32(o0.add(4), a1);
            }
            to += 8;
        }
        while to + 4 <= t_end {
            // SAFETY: Disjoint output slice for `to..to+4` or pure register splat.
            let mut a0 = unsafe {
                if add_to_out {
                    vld1q_f32(out_ptr.add(oc * t_out + to))
                } else {
                    vdupq_n_f32(b0)
                }
            };
            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_len {
                // SAFETY: Interior bounds guarantee 4 readable floats per tap.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_len * kernel`.
                    unsafe {
                        let vw = vdupq_n_f32(*w0_base.add(w_off + ki));
                        a0 = vfmaq_f32(a0, vw, vld1q_f32(x_row.add(ki * dilation)));
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                vst1q_f32(out_ptr.add(oc * t_out + to), a0);
            }
            to += 4;
        }
        while to < t_end {
            let ti0 = to - padding;
            // SAFETY: Disjoint worker output element within `[c_out, t_out]`.
            let mut a0 = if add_to_out {
                unsafe { *out_ptr.add(oc * t_out + to) }
            } else {
                b0
            };
            let mut w_off = 0usize;
            for ic in 0..ic_len {
                // SAFETY: Interior bounds guarantee valid tap reads.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_len * kernel`.
                    unsafe {
                        a0 += *x_row.add(ki * dilation) * *w0_base.add(w_off + ki);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                *out_ptr.add(oc * t_out + to) = a0;
            }
            to += 1;
        }
    }
}

/// General ARMv8.0 NEON `conv1d` stride=1 interior block using per-`oc4` weight
/// packing and indexed `vfmaq_laneq_f32`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid pointers and `t_start..t_end` inside `conv1d_s1_interior`.
pub(super) unsafe fn conv1d_s1_neon_block(
    x_ptr: *const f32,
    w_ptr: *const f32,
    bias_ptr: Option<*const f32>,
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
    oc_start: usize,
    oc_end: usize,
    t_start: usize,
    t_end: usize,
) {
    let x_base = (ic_base * t_in) + (t_start - padding);
    let len = t_end - t_start;
    if ic_per_g == 0 {
        for oc in oc_start..oc_end {
            // SAFETY: `oc < oc_end <= c_out`.
            let b = bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
            // SAFETY: Disjoint worker output slice `[oc, t_start..t_end]`.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.add(oc * t_out + t_start), len) };
            dst.fill(b);
        }
        return;
    }
    let eff_dilation = if kernel > 1 { dilation } else { 1 };
    let mut oc = oc_start;
    let mut w_packed = Vec::new();
    let ic_tile = 32usize;

    while oc + 4 <= oc_end {
        if w_packed.is_empty() {
            w_packed.resize(ic_tile.min(ic_per_g) * kernel * 4, 0.0f32);
        }
        let bias4 = [
            // SAFETY: `oc + 3 < oc_end <= c_out`.
            bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc) }),
            // SAFETY: `oc + 3 < oc_end <= c_out`.
            bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) }),
            // SAFETY: `oc + 3 < oc_end <= c_out`.
            bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) }),
            // SAFETY: `oc + 3 < oc_end <= c_out`.
            bias_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) }),
        ];

        let mut ic0 = 0usize;
        while ic0 < ic_per_g {
            let ic_len = (ic_per_g - ic0).min(ic_tile);
            // SAFETY: `oc + 3 < c_out`, `ic0 + ic_len <= ic_per_g`, and `w_packed` is sized for `ic_tile`.
            unsafe {
                pack_w_f32_oc4(
                    w_ptr,
                    oc,
                    ic0,
                    ic_len,
                    ic_per_g,
                    kernel,
                    w_packed.as_mut_ptr(),
                );
                conv1d_s1_neon_packed_f32_oc4(
                    x_ptr.add(x_base + ic0 * t_in),
                    w_packed.as_ptr(),
                    bias4,
                    out_ptr.add(oc * t_out + t_start),
                    ic_len,
                    kernel,
                    t_in,
                    eff_dilation as isize,
                    t_out,
                    len,
                    ic0 > 0,
                );
            }
            ic0 += ic_len;
        }
        oc += 4;
    }

    if oc < oc_end {
        // SAFETY: Validated interior bounds and `< 4` remainder channels.
        unsafe {
            conv1d_s1_neon_oc_rem(
                x_ptr, w_ptr, bias_ptr, out_ptr, ic_base, 0, ic_per_g, ic_per_g, t_in, t_out,
                kernel, padding, dilation, oc, oc_end, t_start, t_end, false,
            );
        }
    }
}

/// Upgraded ARMv8.0 NEON `conv_transpose1d` phase kernel: `4×16` blocking with
/// single `ldr q` packed weight loads, indexed `vfmaq_laneq_f32`, and direct
/// `vst1q_lane_f32` stores (zero stack bounce).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees valid pointers and `m_start..m_end` in interior range.
pub(super) unsafe fn conv_t1d_phase_neon_oc4(
    x_ptr: *const f32,
    w_packed: *const f32,
    bias: [f32; 4],
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    stride: usize,
    padding: usize,
    r: usize,
    n_taps: usize,
    oc_start: usize,
    m_start: usize,
    m_end: usize,
) {
    use std::arch::aarch64::*;

    let x_base_g = ic_base * t_in;
    let mut m = m_start;

    macro_rules! store_lane4 {
        ($o:expr, $v:expr, $base:expr, $stride:expr) => {
            vst1q_lane_f32::<0>($o.add($base), $v);
            vst1q_lane_f32::<1>($o.add($base + $stride), $v);
            vst1q_lane_f32::<2>($o.add($base + 2 * $stride), $v);
            vst1q_lane_f32::<3>($o.add($base + 3 * $stride), $v);
        };
    }

    // 4 output channels × 16 time steps (16 acc + 4 x + 1 w = 21 / 32 NEON regs).
    while m + 16 <= m_end {
        // SAFETY: Pure NEON register splats.
        let (
            mut a00,
            mut a01,
            mut a02,
            mut a03,
            mut a10,
            mut a11,
            mut a12,
            mut a13,
            mut a20,
            mut a21,
            mut a22,
            mut a23,
            mut a30,
            mut a31,
            mut a32,
            mut a33,
            // SAFETY: Pure NEON register splats.
        ) = unsafe {
            let b0 = vdupq_n_f32(bias[0]);
            let b1 = vdupq_n_f32(bias[1]);
            let b2 = vdupq_n_f32(bias[2]);
            let b3 = vdupq_n_f32(bias[3]);
            (
                b0, b0, b0, b0, b1, b1, b1, b1, b2, b2, b2, b2, b3, b3, b3, b3,
            )
        };

        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range and packed weight bounds.
                unsafe {
                    let xp = x_row.sub(q);
                    let vx0 = vld1q_f32(xp);
                    let vx1 = vld1q_f32(xp.add(4));
                    let vx2 = vld1q_f32(xp.add(8));
                    let vx3 = vld1q_f32(xp.add(12));
                    let vw = vld1q_f32(wp);
                    wp = wp.add(4);

                    a00 = vfmaq_laneq_f32::<0>(a00, vx0, vw);
                    a01 = vfmaq_laneq_f32::<0>(a01, vx1, vw);
                    a02 = vfmaq_laneq_f32::<0>(a02, vx2, vw);
                    a03 = vfmaq_laneq_f32::<0>(a03, vx3, vw);

                    a10 = vfmaq_laneq_f32::<1>(a10, vx0, vw);
                    a11 = vfmaq_laneq_f32::<1>(a11, vx1, vw);
                    a12 = vfmaq_laneq_f32::<1>(a12, vx2, vw);
                    a13 = vfmaq_laneq_f32::<1>(a13, vx3, vw);

                    a20 = vfmaq_laneq_f32::<2>(a20, vx0, vw);
                    a21 = vfmaq_laneq_f32::<2>(a21, vx1, vw);
                    a22 = vfmaq_laneq_f32::<2>(a22, vx2, vw);
                    a23 = vfmaq_laneq_f32::<2>(a23, vx3, vw);

                    a30 = vfmaq_laneq_f32::<3>(a30, vx0, vw);
                    a31 = vfmaq_laneq_f32::<3>(a31, vx1, vw);
                    a32 = vfmaq_laneq_f32::<3>(a32, vx2, vw);
                    a33 = vfmaq_laneq_f32::<3>(a33, vx3, vw);
                }
            }
        }

        let to_base = m * stride + r - padding;
        let s4 = 4 * stride;
        let s8 = 8 * stride;
        let s12 = 12 * stride;
        // SAFETY: Worker owns `oc_start..oc_start+4` and interior bounds ensure `to < t_out`.
        unsafe {
            let o0 = out_ptr.add(oc_start * t_out + to_base);
            let o1 = o0.add(t_out);
            let o2 = o1.add(t_out);
            let o3 = o2.add(t_out);

            store_lane4!(o0, a00, 0, stride);
            store_lane4!(o0, a01, s4, stride);
            store_lane4!(o0, a02, s8, stride);
            store_lane4!(o0, a03, s12, stride);

            store_lane4!(o1, a10, 0, stride);
            store_lane4!(o1, a11, s4, stride);
            store_lane4!(o1, a12, s8, stride);
            store_lane4!(o1, a13, s12, stride);

            store_lane4!(o2, a20, 0, stride);
            store_lane4!(o2, a21, s4, stride);
            store_lane4!(o2, a22, s8, stride);
            store_lane4!(o2, a23, s12, stride);

            store_lane4!(o3, a30, 0, stride);
            store_lane4!(o3, a31, s4, stride);
            store_lane4!(o3, a32, s8, stride);
            store_lane4!(o3, a33, s12, stride);
        }
        m += 16;
    }

    while m + 4 <= m_end {
        // SAFETY: Pure NEON register splats.
        let (mut a0, mut a1, mut a2, mut a3) = unsafe {
            (
                vdupq_n_f32(bias[0]),
                vdupq_n_f32(bias[1]),
                vdupq_n_f32(bias[2]),
                vdupq_n_f32(bias[3]),
            )
        };
        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range and packed weight bounds.
                unsafe {
                    let vx = vld1q_f32(x_row.sub(q));
                    let vw = vld1q_f32(wp);
                    wp = wp.add(4);
                    a0 = vfmaq_laneq_f32::<0>(a0, vx, vw);
                    a1 = vfmaq_laneq_f32::<1>(a1, vx, vw);
                    a2 = vfmaq_laneq_f32::<2>(a2, vx, vw);
                    a3 = vfmaq_laneq_f32::<3>(a3, vx, vw);
                }
            }
        }
        let to_base = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and interior bounds ensure `to < t_out`.
        unsafe {
            let o0 = out_ptr.add(oc_start * t_out + to_base);
            let o1 = o0.add(t_out);
            let o2 = o1.add(t_out);
            let o3 = o2.add(t_out);
            store_lane4!(o0, a0, 0, stride);
            store_lane4!(o1, a1, 0, stride);
            store_lane4!(o2, a2, 0, stride);
            store_lane4!(o3, a3, 0, stride);
        }
        m += 4;
    }

    while m < m_end {
        let mut a0 = bias[0];
        let mut a1 = bias[1];
        let mut a2 = bias[2];
        let mut a3 = bias[3];
        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range and packed weight bounds.
                unsafe {
                    let xv = *x_row.sub(q);
                    a0 += *wp * xv;
                    a1 += *wp.add(1) * xv;
                    a2 += *wp.add(2) * xv;
                    a3 += *wp.add(3) * xv;
                    wp = wp.add(4);
                }
            }
        }
        let to = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and `to < t_out`.
        unsafe {
            *out_ptr.add(oc_start * t_out + to) = a0;
            *out_ptr.add((oc_start + 1) * t_out + to) = a1;
            *out_ptr.add((oc_start + 2) * t_out + to) = a2;
            *out_ptr.add((oc_start + 3) * t_out + to) = a3;
        }
        m += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller validates slice lengths.
pub(super) unsafe fn conv1d_stride_dot_oc4_neon(
    x_patch: *const f32,
    w_ptr: *const f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    oc: usize,
    k_len: usize,
) -> [f32; 4] {
    use std::arch::aarch64::*;

    // SAFETY: Caller ensures `oc + 3 < c_out` and `w_ptr` covers `c_out * k_len`.
    unsafe {
        let w0 = w_ptr.add(oc * k_len);
        let w1 = w0.add(k_len);
        let w2 = w1.add(k_len);
        let w3 = w2.add(k_len);

        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);

        let mut k = 0usize;
        while k + 4 <= k_len {
            let vx = vld1q_f32(x_patch.add(k));
            a0 = vfmaq_f32(a0, vx, vld1q_f32(w0.add(k)));
            a1 = vfmaq_f32(a1, vx, vld1q_f32(w1.add(k)));
            a2 = vfmaq_f32(a2, vx, vld1q_f32(w2.add(k)));
            a3 = vfmaq_f32(a3, vx, vld1q_f32(w3.add(k)));
            k += 4;
        }

        let mut r0 = b0 + vaddvq_f32(a0);
        let mut r1 = b1 + vaddvq_f32(a1);
        let mut r2 = b2 + vaddvq_f32(a2);
        let mut r3 = b3 + vaddvq_f32(a3);
        while k < k_len {
            let xv = *x_patch.add(k);
            r0 += xv * *w0.add(k);
            r1 += xv * *w1.add(k);
            r2 += xv * *w2.add(k);
            r3 += xv * *w3.add(k);
            k += 1;
        }
        [r0, r1, r2, r3]
    }
}
