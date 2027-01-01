//! Streaming fast 1D convolution primitives: Winograd `F(6,3)` (`k=3`),
//! Overlap-Save `RFFT-64` 3-mul Gauss (`k=7,11`), dilation-by-interleaving,
//! and per-bin dynamically scaled FP16/FP32 GEMM.
//!
//! Uses zero persistent model RAM with a caller-owned reusable [`FastConvScratch`]
//! buffer ([`conv1d_fast_1d_streaming_with_scratch`]).

use super::{Conv1dParams, validate_conv1d};
use crate::pool::CpuPool;

mod gemm;
mod rfft64;
mod winograd;

#[cfg(test)]
mod tests;

/// Execution mode for [`conv1d_fast_1d_streaming`] and [`conv1d_fast_1d_streaming_with_scratch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastConvMode {
    /// FP32 transforms + FP32 GEMM (`F(6,3)` for `k=3`; `RFFT-64` 3-mul Gauss for `k=7,11`).
    Fp32,
    /// FP32 transforms + per-bin dynamically scaled FP16 GEMM (`F(6,3)` for `k=3`;
    /// `RFFT-64` 3-mul Gauss for `k=7,11`).
    Fp16,
}

impl FastConvMode {
    #[inline]
    pub const fn is_fp16(self) -> bool {
        matches!(self, Self::Fp16)
    }
}

/// Policy configuration for [`select_fast_conv1d_mode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FastConvAutoConfig {
    /// Allow per-bin dynamically scaled FP16 fast conv (`F(6,3)` for `k=3` with `c_in, c_out <= 256`,
    /// and `RFFT-64` 3-mul for `k=7,11`, when runtime `FEAT_FP16` is present on `aarch64`).
    pub allow_fp16: bool,
}

#[inline]
pub(super) fn fp16_hw_or_sim_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("fp16")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        true
    }
}

/// Selects the best fast 1D conv mode for a `stride=1, groups=1, padding==(k-1)*d/2`
/// convolution, or `None` if direct `conv1d_f32` should be used.
pub fn select_fast_conv1d_mode(
    c_in: usize,
    c_out: usize,
    t_in: usize,
    kernel: usize,
    params: Conv1dParams,
    cfg: FastConvAutoConfig,
) -> Option<FastConvMode> {
    if params.stride != 1
        || params.groups != 1
        || params.dilation == 0
        || c_in < 64
        || c_out < 64
        || t_in < 64
    {
        return None;
    }
    let same_pad = kernel
        .checked_sub(1)
        .and_then(|km1| km1.checked_mul(params.dilation))
        .map(|v| v / 2);
    if same_pad != Some(params.padding) {
        return None;
    }
    match kernel {
        3 => {
            if cfg.allow_fp16 && c_in <= 256 && c_out <= 256 && fp16_hw_or_sim_available() {
                Some(FastConvMode::Fp16)
            } else {
                Some(FastConvMode::Fp32)
            }
        }
        7 | 11 => {
            if cfg.allow_fp16 && fp16_hw_or_sim_available() {
                Some(FastConvMode::Fp16)
            } else {
                Some(FastConvMode::Fp32)
            }
        }
        _ => None,
    }
}

/// Measured wall-clock breakdown returned by [`conv1d_fast_1d_streaming`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FastConvTimings {
    pub total_ms: f64,
    pub xform_ms: f64,
    pub w_prep_ms: f64,
    pub gemm_ms: f64,
}

/// Reusable transient frequency/Winograd buffers for [`conv1d_fast_1d_streaming_with_scratch`].
///
/// Grows lazily up to the active super-block budget and is reused across calls to eliminate
/// per-call `mmap`/page-fault overhead.
#[derive(Default)]
pub struct FastConvScratch {
    pub(super) x_re: Vec<f32>,
    pub(super) x_im: Vec<f32>,
    pub(super) y_re: Vec<f32>,
    pub(super) y_im: Vec<f32>,
}

impl FastConvScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases all transient buffer allocations (e.g., on model unload or memory pressure).
    pub fn clear(&mut self) {
        self.x_re = Vec::new();
        self.x_im = Vec::new();
        self.y_re = Vec::new();
        self.y_im = Vec::new();
    }

    /// Returns total heap capacity in bytes currently held by this scratch buffer.
    pub fn memory_bytes(&self) -> usize {
        (self.x_re.capacity() + self.x_im.capacity() + self.y_re.capacity() + self.y_im.capacity())
            * std::mem::size_of::<f32>()
    }

    #[inline]
    pub(super) fn ensure(&mut self, x_len: usize, y_len: usize, need_im: bool) {
        if self.x_re.len() < x_len {
            self.x_re.resize(x_len, 0.0);
        }
        if self.y_re.len() < y_len {
            self.y_re.resize(y_len, 0.0);
        }
        if need_im {
            if self.x_im.len() < x_len {
                self.x_im.resize(x_len, 0.0);
            }
            if self.y_im.len() < y_len {
                self.y_im.resize(y_len, 0.0);
            }
        }
    }
}

/// Streaming super-block caps keeping reused [`FastConvScratch`] compact and L2/L3-friendly.
const STREAM_MAX_BLOCKS_WINO: usize = 512;
const STREAM_MAX_BLOCKS_RFFT: usize = 128;

/// Byte budget for frequency-domain streaming scratch (`x_re/y_re`, plus `x_im/y_im` for RFFT).
/// Preserves full `sb_len = 128` for `c = 256` RFFT-64 (~17.3 MiB) and `sb_len = 512` for
/// `c = 256` WinoF63 (~8.6 MiB) while capping large-channel calls (e.g., `c = 1024`) to ~24 MiB.
const STREAM_FREQ_BUDGET_BYTES: usize = 24 * 1024 * 1024;

#[inline]
pub(super) fn capped_stream_sb(
    total_blocks: usize,
    max_sb: usize,
    n_bins: usize,
    c_in: usize,
    c_out: usize,
    complex: bool,
) -> usize {
    let planes_per_bin = if complex { 2usize } else { 1usize };
    let bytes_per_block = n_bins
        .saturating_mul(planes_per_bin)
        .saturating_mul(c_in.saturating_add(c_out))
        .saturating_mul(std::mem::size_of::<f32>())
        .max(1);
    let budget_blocks = (STREAM_FREQ_BUDGET_BYTES / bytes_per_block).max(16);
    total_blocks.min(max_sb).min(budget_blocks)
}

/// Returns a 64-byte-aligned plane stride (in `f32` elements) that avoids
/// power-of-2 page/cache-way aliasing (e.g., 64 KiB = Cortex-A720 4-way L1D size).
#[inline]
pub(super) fn padded_plane_stride(ch: usize, b_cur: usize) -> usize {
    let raw = ch * b_cur;
    let s = raw.next_multiple_of(16);
    let bytes = s * std::mem::size_of::<f32>();
    if bytes.is_multiple_of(4096) {
        s + 64
    } else if bytes.is_multiple_of(1024) {
        s + 16
    } else {
        s
    }
}

/// Upper bound on `padded_plane_stride(ch, b_cur)` for any `b_cur <= sb_len`.
#[inline]
pub(super) fn max_padded_plane_stride(ch: usize, sb_len: usize) -> usize {
    (ch * sb_len).next_multiple_of(16) + 64
}

// ============================================================================
// Lane geometry helper for dilation-by-interleaving
// ============================================================================

#[inline]
fn lane_count(total_len: usize, residue: usize, dilation: usize) -> usize {
    if residue < total_len {
        (total_len - 1 - residue) / dilation + 1
    } else {
        0
    }
}

#[derive(Clone, Copy)]
pub(super) struct LaneSpec {
    pub(super) out_residue: usize,
    pub(super) out_len: usize,
    pub(super) in_residue: usize,
    pub(super) in_len: usize,
    pub(super) in_offset: isize,
    block_start: usize,
    n_blocks: usize,
}

pub(super) fn build_lane_specs(
    t_in: usize,
    t_out: usize,
    padding: usize,
    dilation: usize,
    tile_out: usize,
) -> (Vec<LaneSpec>, usize) {
    let mut specs = Vec::with_capacity(dilation);
    let mut total_blocks = 0usize;
    for r in 0..dilation {
        let out_len = lane_count(t_out, r, dilation);
        let diff = r as isize - padding as isize;
        let in_offset = diff.div_euclid(dilation as isize);
        let in_residue = diff.rem_euclid(dilation as isize) as usize;
        let in_len = lane_count(t_in, in_residue, dilation);
        let n_blocks = out_len.div_ceil(tile_out);
        specs.push(LaneSpec {
            out_residue: r,
            out_len,
            in_residue,
            in_len,
            in_offset,
            block_start: total_blocks,
            n_blocks,
        });
        total_blocks += n_blocks;
    }
    (specs, total_blocks)
}

/// Maps a global block index `g_blk` in `0..total_blocks` to `(lane_spec, local_blk)`.
#[inline]
pub(super) fn locate_block(specs: &[LaneSpec], g_blk: usize) -> (&LaneSpec, usize) {
    for s in specs {
        if g_blk >= s.block_start && g_blk < s.block_start + s.n_blocks {
            return (s, g_blk - s.block_start);
        }
    }
    unreachable!("block index out of range")
}

/// Returns the exact number of real GEMM MACs executed by [`conv1d_fast_1d_streaming`].
pub fn fast_conv1d_gemm_macs(
    c_in: usize,
    c_out: usize,
    t_out: usize,
    kernel: usize,
    dilation: usize,
    _mode: FastConvMode,
) -> u64 {
    let (tile_out, real_macs_per_pt) = match kernel {
        3 => (winograd::WINO_M, winograd::WINO_N as u64),
        7 | 11 => {
            let m = rfft64::FFT_N - kernel + 1;
            let per_block = 2 + (rfft64::FFT_HALF as u64 - 1) * 3; // 95 (3-mul Gauss)
            (m, per_block)
        }
        _ => return 0,
    };
    let mut total_blocks = 0u64;
    for r in 0..dilation {
        let out_len = lane_count(t_out, r, dilation);
        total_blocks += out_len.div_ceil(tile_out) as u64;
    }
    real_macs_per_pt
        .saturating_mul(c_out as u64)
        .saturating_mul(c_in as u64)
        .saturating_mul(total_blocks)
}

// ============================================================================
// Shared aarch64 NEON 4x4 transpose and window gather/scatter helpers
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_transpose_4x4(
    r0: std::arch::aarch64::float32x4_t,
    r1: std::arch::aarch64::float32x4_t,
    r2: std::arch::aarch64::float32x4_t,
    r3: std::arch::aarch64::float32x4_t,
) -> (
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
    std::arch::aarch64::float32x4_t,
) {
    use std::arch::aarch64::*;
    // SAFETY: AdvSIMD (NEON) is mandatory on all aarch64 targets.
    unsafe {
        let t0 = vtrn1q_f32(r0, r1);
        let t1 = vtrn2q_f32(r0, r1);
        let t2 = vtrn1q_f32(r2, r3);
        let t3 = vtrn2q_f32(r2, r3);
        let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t0),
            vreinterpretq_f64_f32(t2),
        ));
        let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
            vreinterpretq_f64_f32(t1),
            vreinterpretq_f64_f32(t3),
        ));
        (c0, c1, c2, c3)
    }
}

/// Gathers 4 blocks of length `n_win` into SoA `[float32x4_t; N_MAX]` on `aarch64`.
///
/// Uses contiguous NEON 4x4 transpose for `dilation == 1` interior blocks and a
/// hoisted unchecked gather for `dilation > 1` interior blocks.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees `x_row` covers `t_in` floats and `g_blk + 3 < total_blocks`.
pub(super) unsafe fn gather_window_4_aarch64<const N_MAX: usize>(
    x_row: *const f32,
    t_in: usize,
    lanes: &[LaneSpec],
    g_blk: usize,
    n_win: usize,
    m_out: usize,
    dilation: usize,
    win4: &mut [std::arch::aarch64::float32x4_t; N_MAX],
) {
    use std::arch::aarch64::*;
    if dilation == 1 {
        let lane = &lanes[0];
        let idx0 = (g_blk * m_out) as isize + lane.in_offset;
        if idx0 >= 0 && (idx0 as usize) + 3 * m_out + n_win <= t_in {
            // SAFETY: Bounds check guarantees all 4 windows fit inside `x_row[..t_in]`.
            unsafe {
                let p0 = x_row.add(idx0 as usize);
                let p1 = p0.add(m_out);
                let p2 = p1.add(m_out);
                let p3 = p2.add(m_out);
                let mut i = 0usize;
                while i + 4 <= n_win {
                    let r0 = vld1q_f32(p0.add(i));
                    let r1 = vld1q_f32(p1.add(i));
                    let r2 = vld1q_f32(p2.add(i));
                    let r3 = vld1q_f32(p3.add(i));
                    let (c0, c1, c2, c3) = neon_transpose_4x4(r0, r1, r2, r3);
                    win4[i] = c0;
                    win4[i + 1] = c1;
                    win4[i + 2] = c2;
                    win4[i + 3] = c3;
                    i += 4;
                }
                while i < n_win {
                    let col = [*p0.add(i), *p1.add(i), *p2.add(i), *p3.add(i)];
                    win4[i] = vld1q_f32(col.as_ptr());
                    i += 1;
                }
            }
            return;
        }
    }
    let l0 = locate_block(lanes, g_blk);
    let l1 = locate_block(lanes, g_blk + 1);
    let l2 = locate_block(lanes, g_blk + 2);
    let l3 = locate_block(lanes, g_blk + 3);
    let ls = [l0, l1, l2, l3];
    let idx0s = [
        (l0.1 * m_out) as isize + l0.0.in_offset,
        (l1.1 * m_out) as isize + l1.0.in_offset,
        (l2.1 * m_out) as isize + l2.0.in_offset,
        (l3.1 * m_out) as isize + l3.0.in_offset,
    ];
    let all_interior = idx0s[0] >= 0
        && idx0s[1] >= 0
        && idx0s[2] >= 0
        && idx0s[3] >= 0
        && (idx0s[0] as usize) + n_win <= l0.0.in_len
        && (idx0s[1] as usize) + n_win <= l1.0.in_len
        && (idx0s[2] as usize) + n_win <= l2.0.in_len
        && (idx0s[3] as usize) + n_win <= l3.0.in_len;
    if all_interior {
        // SAFETY: All 4 lanes verified in-bounds for every tap `0..n_win`.
        unsafe {
            let p0 = x_row.add((idx0s[0] as usize) * dilation + l0.0.in_residue);
            let p1 = x_row.add((idx0s[1] as usize) * dilation + l1.0.in_residue);
            let p2 = x_row.add((idx0s[2] as usize) * dilation + l2.0.in_residue);
            let p3 = x_row.add((idx0s[3] as usize) * dilation + l3.0.in_residue);
            for (i, wv) in win4.iter_mut().enumerate().take(n_win) {
                let off = i * dilation;
                let col = [*p0.add(off), *p1.add(off), *p2.add(off), *p3.add(off)];
                *wv = vld1q_f32(col.as_ptr());
            }
        }
        return;
    }
    for (i, wv) in win4.iter_mut().enumerate().take(n_win) {
        let mut col = [0.0f32; 4];
        for lane_i in 0..4 {
            let (lane, _) = ls[lane_i];
            let idx = idx0s[lane_i] + i as isize;
            if idx >= 0 && (idx as usize) < lane.in_len {
                let ti = (idx as usize) * dilation + lane.in_residue;
                // SAFETY: `ti < t_in` by `lane.in_len`.
                col[lane_i] = unsafe { *x_row.add(ti) };
            }
        }
        // SAFETY: AdvSIMD (NEON) is mandatory on all aarch64 targets.
        *wv = unsafe { vld1q_f32(col.as_ptr()) };
    }
}

/// Scatters 4 output blocks of length `m_out` from SoA `[float32x4_t; N_MAX]` on `aarch64`.
///
/// Uses contiguous NEON 4x4 transpose for `dilation == 1` interior blocks and a
/// hoisted unchecked scatter for `dilation > 1` interior blocks.
#[cfg(target_arch = "aarch64")]
#[inline]
#[allow(clippy::too_many_arguments)]
// SAFETY: Caller guarantees `o_row` covers `t_out` floats and `g_blk + 3 < total_blocks`.
pub(super) unsafe fn scatter_window_4_aarch64<const N_MAX: usize>(
    o_row: *mut f32,
    t_out: usize,
    lanes: &[LaneSpec],
    g_blk: usize,
    m_out: usize,
    dilation: usize,
    vbias: std::arch::aarch64::float32x4_t,
    out4: &[std::arch::aarch64::float32x4_t; N_MAX],
) {
    use std::arch::aarch64::*;
    if dilation == 1 {
        let q0 = g_blk * m_out;
        if q0 + 4 * m_out <= t_out {
            // SAFETY: Bounds check guarantees all 4 blocks fit inside `o_row[..t_out]`.
            unsafe {
                let p0 = o_row.add(q0);
                let p1 = p0.add(m_out);
                let p2 = p1.add(m_out);
                let p3 = p2.add(m_out);
                let mut i = 0usize;
                while i + 4 <= m_out {
                    let (r0, r1, r2, r3) = neon_transpose_4x4(
                        vaddq_f32(out4[i], vbias),
                        vaddq_f32(out4[i + 1], vbias),
                        vaddq_f32(out4[i + 2], vbias),
                        vaddq_f32(out4[i + 3], vbias),
                    );
                    vst1q_f32(p0.add(i), r0);
                    vst1q_f32(p1.add(i), r1);
                    vst1q_f32(p2.add(i), r2);
                    vst1q_f32(p3.add(i), r3);
                    i += 4;
                }
                while i < m_out {
                    let v = vaddq_f32(out4[i], vbias);
                    *p0.add(i) = vgetq_lane_f32(v, 0);
                    *p1.add(i) = vgetq_lane_f32(v, 1);
                    *p2.add(i) = vgetq_lane_f32(v, 2);
                    *p3.add(i) = vgetq_lane_f32(v, 3);
                    i += 1;
                }
            }
            return;
        }
    }
    let l0 = locate_block(lanes, g_blk);
    let l1 = locate_block(lanes, g_blk + 1);
    let l2 = locate_block(lanes, g_blk + 2);
    let l3 = locate_block(lanes, g_blk + 3);
    let ls = [l0, l1, l2, l3];
    let q0s = [l0.1 * m_out, l1.1 * m_out, l2.1 * m_out, l3.1 * m_out];
    let all_interior = q0s[0] + m_out <= l0.0.out_len
        && q0s[1] + m_out <= l1.0.out_len
        && q0s[2] + m_out <= l2.0.out_len
        && q0s[3] + m_out <= l3.0.out_len;
    if all_interior {
        // SAFETY: All 4 lanes verified in-bounds for every sample `0..m_out`.
        unsafe {
            let p0 = o_row.add(q0s[0] * dilation + l0.0.out_residue);
            let p1 = o_row.add(q0s[1] * dilation + l1.0.out_residue);
            let p2 = o_row.add(q0s[2] * dilation + l2.0.out_residue);
            let p3 = o_row.add(q0s[3] * dilation + l3.0.out_residue);
            for (oi, &ov) in out4.iter().enumerate().take(m_out) {
                let off = oi * dilation;
                let v = vaddq_f32(ov, vbias);
                *p0.add(off) = vgetq_lane_f32(v, 0);
                *p1.add(off) = vgetq_lane_f32(v, 1);
                *p2.add(off) = vgetq_lane_f32(v, 2);
                *p3.add(off) = vgetq_lane_f32(v, 3);
            }
        }
        return;
    }
    let takes = [
        (l0.0.out_len - q0s[0]).min(m_out),
        (l1.0.out_len - q0s[1]).min(m_out),
        (l2.0.out_len - q0s[2]).min(m_out),
        (l3.0.out_len - q0s[3]).min(m_out),
    ];
    let max_take = takes[0].max(takes[1]).max(takes[2]).max(takes[3]);
    let mut tmp = [0.0f32; 4];
    for (oi, &ov) in out4.iter().enumerate().take(max_take) {
        // SAFETY: AdvSIMD (NEON) is mandatory on all aarch64 targets.
        unsafe {
            vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(ov, vbias));
        }
        for lane_i in 0..4 {
            if oi < takes[lane_i] {
                let to = (q0s[lane_i] + oi) * dilation + ls[lane_i].0.out_residue;
                // SAFETY: `to < t_out` and worker owns row `oc`.
                unsafe {
                    *o_row.add(to) = tmp[lane_i];
                }
            }
        }
    }
}

// ============================================================================
// Public streaming entry points
// ============================================================================

/// Runs fast 1D convolution (`stride == 1, groups == 1, kernel in {3, 7, 11}`) using
/// streaming per-bin L2-hot vectorized weight transforms and a caller-owned reusable
/// [`FastConvScratch`] buffer (zero persistent model RAM).
#[allow(clippy::too_many_arguments)]
pub fn conv1d_fast_1d_streaming_with_scratch(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    mode: FastConvMode,
    scratch: &mut FastConvScratch,
    out: &mut [f32],
) -> FastConvTimings {
    let (t_out, _ic_per_g, _oc_per_g) =
        validate_conv1d(x, c_in, t_in, weight, bias, c_out, kernel, params, out);
    assert_eq!(params.stride, 1, "conv1d_fast_1d requires stride == 1");
    assert_eq!(params.groups, 1, "conv1d_fast_1d requires groups == 1");
    if c_out == 0 || t_out == 0 {
        return FastConvTimings::default();
    }
    let op_name = match kernel {
        3 => "conv1d_fast_f63",
        7 | 11 => "conv1d_fast_rfft64",
        _ => panic!("conv1d_fast_1d supports kernel in {{3, 7, 11}}, got {kernel}"),
    };
    let _scope = crate::op_profile::scope_conv(
        op_name,
        c_out,
        c_in,
        t_out,
        kernel,
        params.stride,
        params.dilation,
    );
    match kernel {
        3 => winograd::conv1d_winograd_f63_streaming_with_sb(
            pool,
            x,
            c_in,
            t_in,
            weight,
            bias,
            c_out,
            t_out,
            params,
            mode,
            STREAM_MAX_BLOCKS_WINO,
            scratch,
            out,
        ),
        7 | 11 => rfft64::conv1d_rfft64_streaming_with_sb(
            pool,
            x,
            c_in,
            t_in,
            weight,
            bias,
            c_out,
            t_out,
            kernel,
            params,
            mode,
            STREAM_MAX_BLOCKS_RFFT,
            scratch,
            out,
        ),
        _ => unreachable!(),
    }
}

/// Runs fast 1D convolution (`stride == 1, groups == 1, kernel in {3, 7, 11}`) using
/// streaming per-bin L2-hot vectorized weight transforms with ZERO persistent model RAM.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_fast_1d_streaming(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    mode: FastConvMode,
    out: &mut [f32],
) -> FastConvTimings {
    let mut scratch = FastConvScratch::new();
    conv1d_fast_1d_streaming_with_scratch(
        pool,
        x,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel,
        params,
        mode,
        &mut scratch,
        out,
    )
}
