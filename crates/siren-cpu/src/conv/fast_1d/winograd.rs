//! Streaming per-bin L2-hot Winograd `F(6, 3)` 1D convolution (`k = 3`) with
//! L1-tiled 16-block (`4×4`) NEON transforms and vectorized weight panel packing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::gemm::FP16_K_CHUNK_WINO;
#[cfg(target_arch = "aarch64")]
use super::gemm::{
    gemm_aarch64_real_prepacked, pack_x_f16_scaled_aarch64, pack_x_f32_aarch64,
    quantize_packed_f32_to_f16_aarch64,
};
#[cfg(not(target_arch = "aarch64"))]
use super::gemm::{gemm_host_acc, gemm_host_f16_acc_exact, simulate_f16_scaled_panel_u16};
use super::{
    FastConvMode, FastConvScratch, FastConvTimings, build_lane_specs, capped_stream_sb,
    locate_block, max_padded_plane_stride, padded_plane_stride,
};
#[cfg(target_arch = "aarch64")]
use super::{gather_window_4_aarch64, scatter_window_4_aarch64};
use crate::conv::{Conv1dParams, SendConstPtr, SendMutPtr};
use crate::pool::CpuPool;

pub(super) const WINO_M: usize = 6;
pub(super) const WINO_N: usize = 8;

// Exact rational Winograd F(6, 3) constants (points: 0, 1, -1, 2, -2, 1/2, -1/2, inf)
const WINO_G: [[f32; 3]; WINO_N] = [
    [1.0, 0.0, 0.0],
    [-2.0 / 9.0, -2.0 / 9.0, -2.0 / 9.0],
    [-2.0 / 9.0, 2.0 / 9.0, -2.0 / 9.0],
    [4.0 / 45.0, 8.0 / 45.0, 16.0 / 45.0],
    [4.0 / 45.0, -8.0 / 45.0, 16.0 / 45.0],
    [8.0 / 45.0, 4.0 / 45.0, 2.0 / 45.0],
    [8.0 / 45.0, -4.0 / 45.0, 2.0 / 45.0],
    [0.0, 0.0, 1.0],
];

#[inline]
pub(super) fn wino_transform_input_1d(d: &[f32; WINO_N], v: &mut [f32; WINO_N]) {
    let d0 = d[0];
    let d1 = d[1];
    let d2 = d[2];
    let d3 = d[3];
    let d4 = d[4];
    let d5 = d[5];
    let d6 = d[6];
    let d7 = d[7];

    v[0] = (d0 - d6) + 5.25 * (d4 - d2);
    v[7] = (d7 - d1) + 5.25 * (d3 - d5);

    let s1 = (d2 + d6) - 4.25 * d4;
    let s2 = (d1 + d5) - 4.25 * d3;
    v[1] = s1 + s2;
    v[2] = s1 - s2;

    let s3 = (0.25 * d2 + d6) - 1.25 * d4;
    let s4 = (0.5 * d1 + 2.0 * d5) - 2.5 * d3;
    v[3] = s3 + s4;
    v[4] = s3 - s4;

    let s5 = (4.0 * d2 + d6) - 5.0 * d4;
    let s6 = (2.0 * d1 + 0.5 * d5) - 2.5 * d3;
    v[5] = s5 + s6;
    v[6] = s5 - s6;
}

#[inline]
pub(super) fn wino_transform_output_1d(m: &[f32; WINO_N], y: &mut [f32; WINO_M]) {
    let p1 = m[1] + m[2];
    let q1 = m[1] - m[2];
    let p2 = m[3] + m[4];
    let q2 = m[3] - m[4];
    let p3 = m[5] + m[6];
    let q3 = m[5] - m[6];

    y[0] = m[0] + p1 + 0.125 * p2 + 4.0 * p3;
    y[1] = q1 + 0.25 * q2 + 2.0 * q3;
    y[2] = p1 + 0.5 * p2 + p3;
    y[3] = q1 + q2 + 0.5 * q3;
    y[4] = p1 + 2.0 * p2 + 0.25 * p3;
    y[5] = m[7] + q1 + 4.0 * q2 + 0.125 * q3;
}

#[cfg(test)]
#[inline]
pub(super) fn wino_transform_filter_1d(g: &[f32; 3], u: &mut [f32; WINO_N]) {
    let g0 = g[0];
    let g1 = g[1];
    let g2 = g[2];
    for p in 0..WINO_N {
        u[p] = WINO_G[p][0] * g0 + WINO_G[p][1] * g1 + WINO_G[p][2] * g2;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn wino_transform_input_4(
    d: &[std::arch::aarch64::float32x4_t; WINO_N],
    v: &mut [std::arch::aarch64::float32x4_t; WINO_N],
) {
    use std::arch::aarch64::*;
    // SAFETY: AdvSIMD (NEON) is mandatory on all aarch64 targets.
    unsafe {
        let d0 = d[0];
        let d1 = d[1];
        let d2 = d[2];
        let d3 = d[3];
        let d4 = d[4];
        let d5 = d[5];
        let d6 = d[6];
        let d7 = d[7];

        v[0] = vfmaq_n_f32(vsubq_f32(d0, d6), vsubq_f32(d4, d2), 5.25);
        v[7] = vfmaq_n_f32(vsubq_f32(d7, d1), vsubq_f32(d3, d5), 5.25);

        let s1 = vfmsq_n_f32(vaddq_f32(d2, d6), d4, 4.25);
        let s2 = vfmsq_n_f32(vaddq_f32(d1, d5), d3, 4.25);
        v[1] = vaddq_f32(s1, s2);
        v[2] = vsubq_f32(s1, s2);

        let s3 = vfmsq_n_f32(vfmaq_n_f32(d6, d2, 0.25), d4, 1.25);
        let s4 = vfmsq_n_f32(vfmaq_n_f32(vmulq_n_f32(d1, 0.5), d5, 2.0), d3, 2.5);
        v[3] = vaddq_f32(s3, s4);
        v[4] = vsubq_f32(s3, s4);

        let s5 = vfmsq_n_f32(vfmaq_n_f32(d6, d2, 4.0), d4, 5.0);
        let s6 = vfmsq_n_f32(vfmaq_n_f32(vmulq_n_f32(d1, 2.0), d5, 0.5), d3, 2.5);
        v[5] = vaddq_f32(s5, s6);
        v[6] = vsubq_f32(s5, s6);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn wino_transform_output_4_soa(
    m: &[std::arch::aarch64::float32x4_t; WINO_N],
    y: &mut [std::arch::aarch64::float32x4_t; WINO_M],
) {
    use std::arch::aarch64::*;
    // SAFETY: AdvSIMD (NEON) is mandatory on all aarch64 targets.
    unsafe {
        let m0 = m[0];
        let m1 = m[1];
        let m2 = m[2];
        let m3 = m[3];
        let m4 = m[4];
        let m5 = m[5];
        let m6 = m[6];
        let m7 = m[7];

        let p1 = vaddq_f32(m1, m2);
        let q1 = vsubq_f32(m1, m2);
        let p2 = vaddq_f32(m3, m4);
        let q2 = vsubq_f32(m3, m4);
        let p3 = vaddq_f32(m5, m6);
        let q3 = vsubq_f32(m5, m6);

        y[0] = vfmaq_n_f32(vfmaq_n_f32(vaddq_f32(m0, p1), p2, 0.125), p3, 4.0);
        y[1] = vfmaq_n_f32(vfmaq_n_f32(q1, q2, 0.25), q3, 2.0);
        y[2] = vaddq_f32(vfmaq_n_f32(p1, p2, 0.5), p3);
        y[3] = vfmaq_n_f32(vaddq_f32(q1, q2), q3, 0.5);
        y[4] = vfmaq_n_f32(vfmaq_n_f32(p1, p2, 2.0), p3, 0.25);
        y[5] = vfmaq_n_f32(vfmaq_n_f32(vaddq_f32(m7, q1), q2, 4.0), q3, 0.125);
    }
}

/// Transforms one Winograd `F(6,3)` point `pt` directly from `weight[c_out, c_in, 3]`
/// into packed GEMM layout `[c_out.div_ceil(4), c_in, 4]` using NEON `vld3q_f32`.
#[cfg(target_arch = "aarch64")]
fn pack_w_f63_bin_neon(weight: &[f32], c_out: usize, c_in: usize, pt: usize, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let [g0, g1, g2] = WINO_G[pt];
    let oc_tiles = c_out.div_ceil(4);
    let row_stride = c_in * 3;
    assert!(dst.len() >= oc_tiles * c_in * 4);
    assert!(weight.len() >= c_out * row_stride);

    let w_base = weight.as_ptr();
    let d_base = dst.as_mut_ptr();

    for ot in 0..oc_tiles {
        let oc0 = ot * 4;
        let oc_take = (c_out - oc0).min(4);
        // SAFETY: `ot * c_in * 4 < oc_tiles * c_in * 4 <= dst.len()`.
        let d_tile = unsafe { d_base.add(ot * c_in * 4) };
        let mut ic = 0usize;

        if oc_take == 4 {
            // SAFETY: `oc0 + 3 < c_out` and `ic + 4 <= c_in`, so all `vld3q_f32` loads stay in bounds.
            unsafe {
                let mut w0 = w_base.add(oc0 * row_stride);
                let mut w1 = w0.add(row_stride);
                let mut w2 = w1.add(row_stride);
                let mut w3 = w2.add(row_stride);
                while ic + 4 <= c_in {
                    let a0 = vld3q_f32(w0);
                    let a1 = vld3q_f32(w1);
                    let a2 = vld3q_f32(w2);
                    let a3 = vld3q_f32(w3);

                    let u0 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a0.0, g0), a0.1, g1), a0.2, g2);
                    let u1 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a1.0, g0), a1.1, g1), a1.2, g2);
                    let u2 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a2.0, g0), a2.1, g1), a2.2, g2);
                    let u3 = vfmaq_n_f32(vfmaq_n_f32(vmulq_n_f32(a3.0, g0), a3.1, g1), a3.2, g2);

                    let t0 = vtrn1q_f32(u0, u1);
                    let t1 = vtrn2q_f32(u0, u1);
                    let t2 = vtrn1q_f32(u2, u3);
                    let t3 = vtrn2q_f32(u2, u3);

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

                    let dp = d_tile.add(ic * 4);
                    vst1q_f32(dp, c0);
                    vst1q_f32(dp.add(4), c1);
                    vst1q_f32(dp.add(8), c2);
                    vst1q_f32(dp.add(12), c3);

                    w0 = w0.add(12);
                    w1 = w1.add(12);
                    w2 = w2.add(12);
                    w3 = w3.add(12);
                    ic += 4;
                }
            }
        }

        while ic < c_in {
            // SAFETY: Loop guards `r < oc_take` (`oc0 + r < c_out`) and `ic < c_in`.
            unsafe {
                let dp = d_tile.add(ic * 4);
                for r in 0..4 {
                    if r < oc_take {
                        let wp = w_base.add((oc0 + r) * row_stride + ic * 3);
                        *dp.add(r) = g0 * *wp + g1 * *wp.add(1) + g2 * *wp.add(2);
                    } else {
                        *dp.add(r) = 0.0;
                    }
                }
            }
            ic += 1;
        }
    }
}

/// Scalar/non-aarch64 per-bin Winograd `F(6,3)` weight transform into `[c_out, c_in]`.
#[cfg(not(target_arch = "aarch64"))]
fn transform_w_f63_bin_scalar(
    weight: &[f32],
    c_out: usize,
    c_in: usize,
    pt: usize,
    dst: &mut [f32],
) {
    let [g0, g1, g2] = WINO_G[pt];
    for oc in 0..c_out {
        let w_oc = &weight[oc * c_in * 3..(oc + 1) * c_in * 3];
        let d_oc = &mut dst[oc * c_in..(oc + 1) * c_in];
        for ic in 0..c_in {
            let off = ic * 3;
            d_oc[ic] = g0 * w_oc[off] + g1 * w_oc[off + 1] + g2 * w_oc[off + 2];
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conv1d_winograd_f63_streaming_with_sb(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    t_out: usize,
    params: Conv1dParams,
    mode: FastConvMode,
    max_sb: usize,
    scratch: &mut FastConvScratch,
    out: &mut [f32],
) -> FastConvTimings {
    let t_total = Instant::now();
    let (lanes, total_blocks) =
        build_lane_specs(t_in, t_out, params.padding, params.dilation, WINO_M);
    if total_blocks == 0 {
        return FastConvTimings::default();
    }

    let sb_len = capped_stream_sb(total_blocks, max_sb, WINO_N, c_in, c_out, false);
    let max_stride_x = max_padded_plane_stride(c_in, sb_len);
    let max_stride_y = max_padded_plane_stride(c_out, sb_len);
    scratch.ensure(WINO_N * max_stride_x, WINO_N * max_stride_y, false);

    let mut xform_ms = 0.0f64;
    let mut w_prep_ms = 0.0f64;
    let mut gemm_ms = 0.0f64;
    let is_fp16 = mode.is_fp16();
    #[cfg(target_arch = "aarch64")]
    let use_hw_fp16 = is_fp16 && std::arch::is_aarch64_feature_detected!("fp16");

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ro = SendConstPtr(weight.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let dilation = params.dilation;
    let w_len = c_out * c_in * 3;

    let mut blk0 = 0usize;
    while blk0 < total_blocks {
        let b_cur = (total_blocks - blk0).min(sb_len);
        let active_x = c_in * b_cur;
        let active_y = c_out * b_cur;
        let pt_stride_x = padded_plane_stride(c_in, b_cur);
        let pt_stride_y = padded_plane_stride(c_out, b_cur);

        // Phase 1: Input deinterleave + F(6,3) forward transform.
        let tx = Instant::now();
        let xp_mut = SendMutPtr(scratch.x_re.as_mut_ptr());
        pool.parallel_for(c_in, 1, |ic_s, ic_e| {
            let xp_base = x_ptr.as_ptr();
            let dst_base = xp_mut.as_ptr();
            let mut d = [0.0f32; WINO_N];
            let mut v = [0.0f32; WINO_N];
            for ic in ic_s..ic_e {
                // SAFETY: `ic < c_in`.
                let x_row = unsafe { xp_base.add(ic * t_in) };
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    // SAFETY: AdvSIMD (NEON) is baseline on aarch64.
                    let zero = unsafe { vdupq_n_f32(0.0) };
                    let mut d4 = [zero; WINO_N];
                    let mut v4 = [zero; WINO_N];
                    let mut tile_v = [[zero; 4]; WINO_N];
                    let mut bi = 0usize;
                    while bi + 16 <= b_cur {
                        for g in 0..4 {
                            // SAFETY: `g * 4 + 3 < 16 <= b_cur - bi`.
                            unsafe {
                                gather_window_4_aarch64(
                                    x_row,
                                    t_in,
                                    &lanes,
                                    blk0 + bi + g * 4,
                                    WINO_N,
                                    WINO_M,
                                    dilation,
                                    &mut d4,
                                );
                            }
                            wino_transform_input_4(&d4, &mut v4);
                            for p in 0..WINO_N {
                                tile_v[p][g] = v4[p];
                            }
                        }
                        for (p, tp) in tile_v.iter().enumerate() {
                            let off = p * pt_stride_x + ic * b_cur + bi;
                            // SAFETY: Disjoint worker channel `ic` and `bi + 16 <= b_cur` (full 64 B line).
                            unsafe {
                                let ptr = dst_base.add(off);
                                vst1q_f32(ptr, tp[0]);
                                vst1q_f32(ptr.add(4), tp[1]);
                                vst1q_f32(ptr.add(8), tp[2]);
                                vst1q_f32(ptr.add(12), tp[3]);
                            }
                        }
                        bi += 16;
                    }
                    while bi + 4 <= b_cur {
                        // SAFETY: `bi + 4 <= b_cur`.
                        unsafe {
                            gather_window_4_aarch64(
                                x_row,
                                t_in,
                                &lanes,
                                blk0 + bi,
                                WINO_N,
                                WINO_M,
                                dilation,
                                &mut d4,
                            );
                        }
                        wino_transform_input_4(&d4, &mut v4);
                        for (p, &vp) in v4.iter().enumerate() {
                            let off = p * pt_stride_x + ic * b_cur + bi;
                            // SAFETY: Disjoint worker channel `ic` and `bi + 4 <= b_cur`.
                            unsafe {
                                vst1q_f32(dst_base.add(off), vp);
                            }
                        }
                        bi += 4;
                    }
                    while bi < b_cur {
                        let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                        let q0 = l_blk * WINO_M;
                        let idx0 = q0 as isize + lane.in_offset;
                        for (i, dv) in d.iter_mut().enumerate() {
                            let idx = idx0 + i as isize;
                            *dv = if idx >= 0 && (idx as usize) < lane.in_len {
                                let ti = (idx as usize) * dilation + lane.in_residue;
                                // SAFETY: `ti < t_in` by `lane.in_len`.
                                unsafe { *x_row.add(ti) }
                            } else {
                                0.0
                            };
                        }
                        wino_transform_input_1d(&d, &mut v);
                        for (p, &vp) in v.iter().enumerate() {
                            let off = p * pt_stride_x + ic * b_cur + bi;
                            // SAFETY: `(p, ic, bi)` is disjoint per worker `ic`.
                            unsafe {
                                *dst_base.add(off) = vp;
                            }
                        }
                        bi += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for bi in 0..b_cur {
                    let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                    let q0 = l_blk * WINO_M;
                    let idx0 = q0 as isize + lane.in_offset;
                    for (i, dv) in d.iter_mut().enumerate() {
                        let idx = idx0 + i as isize;
                        *dv = if idx >= 0 && (idx as usize) < lane.in_len {
                            let ti = (idx as usize) * dilation + lane.in_residue;
                            // SAFETY: `ti < t_in` by `lane.in_len`.
                            unsafe { *x_row.add(ti) }
                        } else {
                            0.0
                        };
                    }
                    wino_transform_input_1d(&d, &mut v);
                    for (p, &vp) in v.iter().enumerate() {
                        let off = p * pt_stride_x + bi * c_in + ic;
                        // SAFETY: `(p, ic, bi)` is disjoint per worker `ic`.
                        unsafe {
                            *dst_base.add(off) = vp;
                        }
                    }
                }
            }
        });
        xform_ms += tx.elapsed().as_secs_f64() * 1000.0;

        // Phase 2: Streaming per-bin L2-hot weight transform + GEMM across the 8 points.
        let tg = Instant::now();
        let w_prep_ns = AtomicU64::new(0);
        let gemm_ns = AtomicU64::new(0);
        let xp_ro = SendConstPtr(scratch.x_re.as_ptr());
        let yp_mut = SendMutPtr(scratch.y_re.as_mut_ptr());
        #[cfg(target_arch = "aarch64")]
        {
            let w_tile_len = c_out.div_ceil(4) * c_in * 4;
            let b_tiles_f16 = b_cur.div_ceil(32);
            let b_tiles_f32 = b_cur.div_ceil(16);
            let wino_chunk = WINO_N.div_ceil(pool.num_threads().max(1));
            pool.parallel_for(WINO_N, wino_chunk, |p_s, p_e| {
                let mut w_f32_buf = vec![0.0f32; w_tile_len];
                let mut w_f16_buf = if is_fp16 {
                    vec![0u16; w_tile_len]
                } else {
                    Vec::new()
                };
                let mut x_f16_s = if is_fp16 {
                    vec![0u16; b_tiles_f16 * c_in * 32]
                } else {
                    Vec::new()
                };
                let mut x_f32_s = if !is_fp16 {
                    vec![0.0f32; b_tiles_f32 * c_in * 16]
                } else {
                    Vec::new()
                };
                // SAFETY: Read-only weight buffer stays alive for the enclosing `parallel_for`.
                let w_slice = unsafe { std::slice::from_raw_parts(w_ro.as_ptr(), w_len) };
                let mut wp_local = 0u64;
                let mut gm_local = 0u64;

                for p in p_s..p_e {
                    let tw = Instant::now();
                    pack_w_f63_bin_neon(w_slice, c_out, c_in, p, &mut w_f32_buf);
                    let w_unscale = if is_fp16 {
                        quantize_packed_f32_to_f16_aarch64(&w_f32_buf, &mut w_f16_buf)
                    } else {
                        1.0
                    };
                    wp_local += tw.elapsed().as_nanos() as u64;
                    let tgm = Instant::now();
                    // SAFETY: Workers own disjoint points `p`; slices stay within allocated buffers.
                    unsafe {
                        let x_slice = std::slice::from_raw_parts(
                            xp_ro.as_ptr().add(p * pt_stride_x),
                            active_x,
                        );
                        let y_slice = std::slice::from_raw_parts_mut(
                            yp_mut.as_ptr().add(p * pt_stride_y),
                            active_y,
                        );
                        if is_fp16 {
                            let x_unscale =
                                pack_x_f16_scaled_aarch64(x_slice, c_in, b_cur, &mut x_f16_s);
                            gemm_aarch64_real_prepacked(
                                mode,
                                use_hw_fp16,
                                &w_f16_buf,
                                &[],
                                w_unscale,
                                &x_f16_s,
                                &[],
                                x_unscale,
                                c_out,
                                c_in,
                                b_cur,
                                1.0,
                                FP16_K_CHUNK_WINO,
                                false,
                                y_slice,
                            );
                        } else {
                            pack_x_f32_aarch64(x_slice, c_in, b_cur, &mut x_f32_s);
                            gemm_aarch64_real_prepacked(
                                mode,
                                false,
                                &[],
                                &w_f32_buf,
                                1.0,
                                &[],
                                &x_f32_s,
                                1.0,
                                c_out,
                                c_in,
                                b_cur,
                                1.0,
                                FP16_K_CHUNK_WINO,
                                false,
                                y_slice,
                            );
                        }
                    }
                    gm_local += tgm.elapsed().as_nanos() as u64;
                }
                w_prep_ns.fetch_add(wp_local, Ordering::Relaxed);
                gemm_ns.fetch_add(gm_local, Ordering::Relaxed);
            });
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mat_sz = c_out * c_in;
            let wino_chunk = WINO_N.div_ceil(pool.num_threads().max(1));
            pool.parallel_for(WINO_N, wino_chunk, |p_s, p_e| {
                let mut w_bin = vec![0.0f32; mat_sz];
                let mut w_sim_h = if is_fp16 {
                    vec![0u16; mat_sz]
                } else {
                    Vec::new()
                };
                let mut x_sim_h = if is_fp16 {
                    vec![0u16; active_x]
                } else {
                    Vec::new()
                };
                // SAFETY: Read-only weight buffer stays alive for the enclosing `parallel_for`.
                let w_slice = unsafe { std::slice::from_raw_parts(w_ro.as_ptr(), w_len) };
                let mut wp_local = 0u64;
                let mut gm_local = 0u64;

                for p in p_s..p_e {
                    let tw = Instant::now();
                    transform_w_f63_bin_scalar(w_slice, c_out, c_in, p, &mut w_bin);
                    let w_unscale = if is_fp16 {
                        simulate_f16_scaled_panel_u16(&w_bin, &mut w_sim_h)
                    } else {
                        1.0
                    };
                    wp_local += tw.elapsed().as_nanos() as u64;
                    let tgm = Instant::now();
                    // SAFETY: Workers own disjoint points `p`.
                    unsafe {
                        let x_slice = std::slice::from_raw_parts(
                            xp_ro.as_ptr().add(p * pt_stride_x),
                            active_x,
                        );
                        let y_slice = std::slice::from_raw_parts_mut(
                            yp_mut.as_ptr().add(p * pt_stride_y),
                            active_y,
                        );
                        if is_fp16 {
                            let x_unscale = simulate_f16_scaled_panel_u16(x_slice, &mut x_sim_h);
                            gemm_host_f16_acc_exact(
                                &w_sim_h,
                                &x_sim_h,
                                c_out,
                                c_in,
                                b_cur,
                                w_unscale * x_unscale,
                                FP16_K_CHUNK_WINO,
                                false,
                                y_slice,
                            );
                        } else {
                            gemm_host_acc(&w_bin, x_slice, c_out, c_in, b_cur, 1.0, false, y_slice);
                        }
                    }
                    gm_local += tgm.elapsed().as_nanos() as u64;
                }
                w_prep_ns.fetch_add(wp_local, Ordering::Relaxed);
                gemm_ns.fetch_add(gm_local, Ordering::Relaxed);
            });
        }
        let phase2_ms = tg.elapsed().as_secs_f64() * 1000.0;
        let wp_ns = w_prep_ns.load(Ordering::Relaxed);
        let gm_ns = gemm_ns.load(Ordering::Relaxed);
        let tot_ns = wp_ns.saturating_add(gm_ns);
        let frac = if tot_ns > 0 {
            wp_ns as f64 / tot_ns as f64
        } else {
            0.0
        };
        w_prep_ms += phase2_ms * frac;
        gemm_ms += phase2_ms * (1.0 - frac);

        // Phase 3: Inverse F(6,3) transform + bias + interleave into output `[c_out, t_out]`.
        let to_t = Instant::now();
        let yp_ro = SendConstPtr(scratch.y_re.as_ptr());
        pool.parallel_for(c_out, 1, |oc_s, oc_e| {
            let y_in_base = yp_ro.as_ptr();
            let o_base = out_ptr.as_ptr();
            let bp = b_ptr.map(|p| p.as_ptr());
            for oc in oc_s..oc_e {
                // SAFETY: `oc < c_out`.
                let bv = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                // SAFETY: Disjoint worker output row `oc`.
                let o_row = unsafe { o_base.add(oc * t_out) };

                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    // SAFETY: AdvSIMD (NEON) is baseline on aarch64.
                    let zero = unsafe { vdupq_n_f32(0.0) };
                    // SAFETY: AdvSIMD (NEON) is baseline on aarch64.
                    let vbias = unsafe { vdupq_n_f32(bv) };
                    let mut tile_m = [[zero; 4]; WINO_N];
                    let mut m4 = [zero; WINO_N];
                    let mut y4 = [zero; WINO_M];
                    let mut bi = 0usize;
                    while bi + 16 <= b_cur {
                        for (p, tp) in tile_m.iter_mut().enumerate() {
                            let off = p * pt_stride_y + oc * b_cur + bi;
                            // SAFETY: `bi + 16 <= b_cur` (full 64 B cache line load).
                            unsafe {
                                let ptr = y_in_base.add(off);
                                tp[0] = vld1q_f32(ptr);
                                tp[1] = vld1q_f32(ptr.add(4));
                                tp[2] = vld1q_f32(ptr.add(8));
                                tp[3] = vld1q_f32(ptr.add(12));
                            }
                        }
                        for g in 0..4 {
                            for p in 0..WINO_N {
                                m4[p] = tile_m[p][g];
                            }
                            wino_transform_output_4_soa(&m4, &mut y4);
                            // SAFETY: `g * 4 + 3 < 16 <= b_cur - bi`.
                            unsafe {
                                scatter_window_4_aarch64(
                                    o_row,
                                    t_out,
                                    &lanes,
                                    blk0 + bi + g * 4,
                                    WINO_M,
                                    dilation,
                                    vbias,
                                    &y4,
                                );
                            }
                        }
                        bi += 16;
                    }
                    while bi + 4 <= b_cur {
                        for (p, m4p) in m4.iter_mut().enumerate() {
                            let off = p * pt_stride_y + oc * b_cur + bi;
                            // SAFETY: `bi + 4 <= b_cur`.
                            *m4p = unsafe { vld1q_f32(y_in_base.add(off)) };
                        }
                        wino_transform_output_4_soa(&m4, &mut y4);
                        // SAFETY: `bi + 4 <= b_cur`.
                        unsafe {
                            scatter_window_4_aarch64(
                                o_row,
                                t_out,
                                &lanes,
                                blk0 + bi,
                                WINO_M,
                                dilation,
                                vbias,
                                &y4,
                            );
                        }
                        bi += 4;
                    }
                    let mut m = [0.0f32; WINO_N];
                    let mut y = [0.0f32; WINO_M];
                    while bi < b_cur {
                        for (p, mp) in m.iter_mut().enumerate() {
                            // SAFETY: Valid index within `y_re`.
                            *mp = unsafe { *y_in_base.add(p * pt_stride_y + oc * b_cur + bi) };
                        }
                        wino_transform_output_1d(&m, &mut y);
                        let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                        let q0 = l_blk * WINO_M;
                        let o_take = (lane.out_len - q0).min(WINO_M);
                        for (oi, &yv) in y.iter().enumerate().take(o_take) {
                            let to = (q0 + oi) * dilation + lane.out_residue;
                            // SAFETY: `to < t_out` and worker owns row `oc`.
                            unsafe {
                                *o_row.add(to) = yv + bv;
                            }
                        }
                        bi += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let mut m = [0.0f32; WINO_N];
                    let mut y = [0.0f32; WINO_M];
                    for bi in 0..b_cur {
                        for (p, mp) in m.iter_mut().enumerate() {
                            // SAFETY: Valid index within `y_re`.
                            *mp = unsafe { *y_in_base.add(p * pt_stride_y + oc * b_cur + bi) };
                        }
                        wino_transform_output_1d(&m, &mut y);
                        let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                        let q0 = l_blk * WINO_M;
                        let o_take = (lane.out_len - q0).min(WINO_M);
                        for (oi, &yv) in y.iter().enumerate().take(o_take) {
                            let to = (q0 + oi) * dilation + lane.out_residue;
                            // SAFETY: `to < t_out` and worker owns row `oc`.
                            unsafe {
                                *o_row.add(to) = yv + bv;
                            }
                        }
                    }
                }
            }
        });
        xform_ms += to_t.elapsed().as_secs_f64() * 1000.0;

        blk0 += b_cur;
    }

    FastConvTimings {
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        xform_ms,
        w_prep_ms,
        gemm_ms,
    }
}
