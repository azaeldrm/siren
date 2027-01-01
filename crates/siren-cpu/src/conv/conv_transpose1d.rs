use crate::pool::CpuPool;

#[cfg(target_arch = "x86_64")]
use super::avx2::conv_t1d_phase_avx2_oc4;
#[cfg(not(target_arch = "aarch64"))]
use super::conv_t1d_phase_scalar_oc4;
#[cfg(target_arch = "aarch64")]
use super::neon::{
    FP16_MAX_ABS, FP16_MAX_SUM_BOUND, conv_t1d_phase_neon_oc4, conv1d_fp16_4x16_chunk,
    conv1d_fp16_4x32_chunk, conv1d_s1_neon_packed_f32_oc4, pack_f32_to_f16_neon,
};
use super::{ConvTranspose1dParams, SendConstPtr, SendMutPtr, validate_conv_transpose1d};

// Public fast multi-threaded 1D transposed convolution
// ============================================================================

/// Fast multi-threaded 1D transposed convolution using AVX2+FMA on `x86_64` and NEON on `aarch64`.
///
/// Always keeps FP32 precision on all targets.
pub fn conv_transpose1d_f32(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &mut [f32],
) {
    conv_transpose1d_f32_inner(
        pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out, false,
    );
}

/// Explicit opt-in FP16 fast path for multi-threaded 1D transposed convolution.
///
/// On `aarch64` with `FEAT_FP16`, dispatches eligible dense `dilation == 1` shapes to
/// `conv_t1d_aarch64_fp16` with overflow guards and FP32 accumulation.
/// On all other targets (including `x86_64`), behaves identically to [`conv_transpose1d_f32`].
pub fn conv_transpose1d_f32_opt_fp16(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &mut [f32],
) {
    conv_transpose1d_f32_inner(
        pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out, true,
    );
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose1d_f32_inner(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &mut [f32],
    allow_fp16: bool,
) {
    let (t_out, ic_per_g, oc_per_g) =
        validate_conv_transpose1d(x, c_in, t_in, weight, bias, c_out, kernel, params, out);
    if c_out == 0 || t_out == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    let fp16_tile = if allow_fp16
        && params.dilation == 1
        && params.stride >= 1
        && params.groups == 1
        && ic_per_g >= 64
        && oc_per_g >= 4
        && std::arch::is_aarch64_feature_detected!("fp16")
    {
        let max_r = params.stride.min(kernel);
        let max_taps = kernel.div_ceil(params.stride);
        let common_int_lo = params
            .padding
            .div_ceil(params.stride)
            .max(max_taps.saturating_sub(1));
        let hi_from_out = if t_out + params.padding > max_r - 1 {
            (t_out + params.padding - (max_r - 1) - 1) / params.stride + 1
        } else {
            0
        };
        let common_int_hi = t_in.min(hi_from_out).max(common_int_lo);
        if common_int_hi - common_int_lo >= 16 && max_taps <= 64 {
            Some((max_r, max_taps, common_int_lo, common_int_hi))
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(not(target_arch = "aarch64"))]
    let _ = allow_fp16;

    #[cfg(target_arch = "aarch64")]
    let op_name = if fp16_tile.is_some() {
        "conv_t1d_fp16"
    } else {
        "conv_t1d_f32"
    };
    #[cfg(not(target_arch = "aarch64"))]
    let op_name = "conv_t1d_f32";
    let _op = crate::op_profile::scope_conv(
        op_name,
        c_out,
        c_in,
        t_out,
        kernel,
        params.stride,
        params.dilation,
    );

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Depthwise fast path (`groups == c_in == c_out`).
    if params.groups == c_in && c_in == c_out {
        let min_chunk = if c_out * t_in * kernel < 32 * 1024 {
            c_out
        } else {
            1
        };
        let is_k3_s2_p1_d1 =
            kernel == 3 && params.stride == 2 && params.padding == 1 && params.dilation == 1;
        pool.parallel_for(c_out, min_chunk, |c0, c1| {
            let bp = b_ptr.map(|p| p.as_ptr());
            for c in c0..c1 {
                // SAFETY: `c < c_out`; each worker writes a disjoint output channel slice.
                let o_row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(c * t_out), t_out)
                };
                // SAFETY: `c < c_in`.
                let x_row =
                    unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(c * t_in), t_in) };
                // SAFETY: `c < c_in` and weight has `c_in * 1 * kernel` elements.
                let w_row =
                    unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(c * kernel), kernel) };
                // SAFETY: `c < c_out`.
                let b = bp.map_or(0.0, |p| unsafe { *p.add(c) });

                if is_k3_s2_p1_d1 {
                    let (w0, w1, w2) = (w_row[0], w_row[1], w_row[2]);
                    for ti in 0..t_in {
                        let xv = x_row[ti];
                        let even = 2 * ti;
                        if even < t_out {
                            o_row[even] = b + w1 * xv;
                        }
                        let odd = even + 1;
                        if odd < t_out {
                            let next = if ti + 1 < t_in { x_row[ti + 1] } else { 0.0 };
                            o_row[odd] = b + w2 * xv + w0 * next;
                        }
                    }
                    // Handle any trailing output element beyond `2 * t_in` (e.g., larger output_padding).
                    if t_out > 2 * t_in {
                        o_row[2 * t_in..t_out].fill(b);
                    }
                } else {
                    o_row.fill(b);
                    for ti in 0..t_in {
                        let xv = x_row[ti];
                        let base_pos = ti * params.stride;
                        for ki in 0..kernel {
                            let pos = base_pos + ki * params.dilation;
                            if pos >= params.padding {
                                let to = pos - params.padding;
                                if to < t_out {
                                    o_row[to] += xv * w_row[ki];
                                }
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    // Dense / grouped phase-decomposed path for `dilation == 1`.
    if params.dilation == 1 && params.stride >= 1 {
        #[cfg(target_arch = "aarch64")]
        if let Some((max_r, max_taps, common_int_lo, common_int_hi)) = fp16_tile {
            conv_t1d_aarch64_fp16(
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
                max_r,
                max_taps,
                common_int_lo,
                common_int_hi,
                out,
            );
            return;
        }

        #[cfg(target_arch = "x86_64")]
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        let blocks_per_g = oc_per_g.div_ceil(4);
        let total_blocks = params.groups * blocks_per_g;
        let total_macs = c_out
            .saturating_mul(ic_per_g)
            .saturating_mul(kernel)
            .saturating_mul(t_in);
        let min_chunk = if total_macs < 64 * 1024 {
            total_blocks
        } else {
            1
        };

        pool.parallel_for(total_blocks, min_chunk, |s, e| {
            let bp = b_ptr.map(|p| p.as_ptr());
            let max_taps = kernel.div_ceil(params.stride);
            let mut w_packed = vec![0.0f32; ic_per_g * max_taps * 4];
            let w_ic_stride = oc_per_g * kernel;

            for blk in s..e {
                let g = blk / blocks_per_g;
                let oc_blk_local = blk % blocks_per_g;
                let ic_base = g * ic_per_g;
                let oc_local_start = oc_blk_local * 4;
                let oc_local_end = (oc_local_start + 4).min(oc_per_g);
                let oc_count = oc_local_end - oc_local_start;
                let oc_start = g * oc_per_g + oc_local_start;

                if oc_count == 4 {
                    let bias4 = [
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 1) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 2) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 3) }),
                    ];

                    // Pre-fill outputs belonging to this block (covers any output_padding tail).
                    for j in 0..4 {
                        // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                        let o_row = unsafe {
                            std::slice::from_raw_parts_mut(
                                out_ptr.as_ptr().add((oc_start + j) * t_out),
                                t_out,
                            )
                        };
                        o_row.fill(bias4[j]);
                    }

                    for r in 0..params.stride {
                        if r >= kernel {
                            break;
                        }
                        let n_taps = (kernel - 1 - r) / params.stride + 1;
                        // Pack weights for this (oc4, r) phase: [ic_per_g, n_taps, 4].
                        let mut wp_idx = 0usize;
                        for ic in 0..ic_per_g {
                            let w_base = (ic_base + ic) * w_ic_stride + oc_local_start * kernel;
                            for q in 0..n_taps {
                                let ki = r + q * params.stride;
                                // SAFETY: `ic_base + ic < c_in`, `oc_local_start + 3 < oc_per_g`, `ki < kernel`.
                                unsafe {
                                    w_packed[wp_idx] = *w_ptr.as_ptr().add(w_base + ki);
                                    w_packed[wp_idx + 1] =
                                        *w_ptr.as_ptr().add(w_base + kernel + ki);
                                    w_packed[wp_idx + 2] =
                                        *w_ptr.as_ptr().add(w_base + 2 * kernel + ki);
                                    w_packed[wp_idx + 3] =
                                        *w_ptr.as_ptr().add(w_base + 3 * kernel + ki);
                                }
                                wp_idx += 4;
                            }
                        }

                        // Valid output `m` range for `to = m * stride + r - padding`.
                        let m_valid_lo = if params.padding > r {
                            (params.padding - r).div_ceil(params.stride)
                        } else {
                            0
                        };
                        let m_valid_hi = (t_out + params.padding).saturating_sub(r) / params.stride
                            + usize::from(
                                (t_out + params.padding).saturating_sub(r) % params.stride != 0,
                            );
                        let m_max = (t_in + n_taps - 1).min(m_valid_hi);

                        // Interior `m` range where all `q in 0..n_taps` satisfy `0 <= m - q < t_in`.
                        let int_lo = m_valid_lo.max(n_taps - 1);
                        let int_hi = m_valid_hi.min(t_in).max(int_lo);

                        // Left boundary (checked).
                        for m in m_valid_lo..int_lo.min(m_max) {
                            let to = m * params.stride + r - params.padding;
                            let mut a0 = bias4[0];
                            let mut a1 = bias4[1];
                            let mut a2 = bias4[2];
                            let mut a3 = bias4[3];
                            let q_lo = (m + 1).saturating_sub(t_in);
                            let q_hi = n_taps.min(m + 1);
                            for ic in 0..ic_per_g {
                                let x_base = (ic_base + ic) * t_in;
                                let wp_base = ic * n_taps * 4;
                                for q in q_lo..q_hi {
                                    // SAFETY: `q_lo <= q < q_hi` guarantees `0 <= m - q < t_in`.
                                    let xv = unsafe { *x_ptr.as_ptr().add(x_base + (m - q)) };
                                    let o = wp_base + q * 4;
                                    a0 += w_packed[o] * xv;
                                    a1 += w_packed[o + 1] * xv;
                                    a2 += w_packed[o + 2] * xv;
                                    a3 += w_packed[o + 3] * xv;
                                }
                            }
                            // SAFETY: Disjoint worker output slice and `to < t_out`.
                            unsafe {
                                *out_ptr.as_ptr().add(oc_start * t_out + to) = a0;
                                *out_ptr.as_ptr().add((oc_start + 1) * t_out + to) = a1;
                                *out_ptr.as_ptr().add((oc_start + 2) * t_out + to) = a2;
                                *out_ptr.as_ptr().add((oc_start + 3) * t_out + to) = a3;
                            }
                        }

                        // Interior (branchless SIMD).
                        if int_lo < int_hi {
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2_fma {
                                // SAFETY: Runtime check confirmed AVX2+FMA; pointers and interior range validated.
                                unsafe {
                                    conv_t1d_phase_avx2_oc4(
                                        x_ptr.as_ptr(),
                                        w_packed.as_ptr(),
                                        bias4,
                                        out_ptr.as_ptr(),
                                        ic_base,
                                        ic_per_g,
                                        t_in,
                                        t_out,
                                        params.stride,
                                        params.padding,
                                        r,
                                        n_taps,
                                        oc_start,
                                        int_lo,
                                        int_hi,
                                    );
                                }
                            } else {
                                // SAFETY: Pointers and interior range validated.
                                unsafe {
                                    conv_t1d_phase_scalar_oc4(
                                        x_ptr.as_ptr(),
                                        w_packed.as_ptr(),
                                        bias4,
                                        out_ptr.as_ptr(),
                                        ic_base,
                                        ic_per_g,
                                        t_in,
                                        t_out,
                                        params.stride,
                                        params.padding,
                                        r,
                                        n_taps,
                                        oc_start,
                                        int_lo,
                                        int_hi,
                                    );
                                }
                            }

                            #[cfg(target_arch = "aarch64")]
                            // SAFETY: NEON is mandatory on aarch64; pointers and interior range validated.
                            unsafe {
                                conv_t1d_phase_neon_oc4(
                                    x_ptr.as_ptr(),
                                    w_packed.as_ptr(),
                                    bias4,
                                    out_ptr.as_ptr(),
                                    ic_base,
                                    ic_per_g,
                                    t_in,
                                    t_out,
                                    params.stride,
                                    params.padding,
                                    r,
                                    n_taps,
                                    oc_start,
                                    int_lo,
                                    int_hi,
                                );
                            }

                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            // SAFETY: Pointers and interior range validated.
                            unsafe {
                                conv_t1d_phase_scalar_oc4(
                                    x_ptr.as_ptr(),
                                    w_packed.as_ptr(),
                                    bias4,
                                    out_ptr.as_ptr(),
                                    ic_base,
                                    ic_per_g,
                                    t_in,
                                    t_out,
                                    params.stride,
                                    params.padding,
                                    r,
                                    n_taps,
                                    oc_start,
                                    int_lo,
                                    int_hi,
                                );
                            }
                        }

                        // Right boundary (checked).
                        for m in int_hi..m_max {
                            let to = m * params.stride + r - params.padding;
                            let mut a0 = bias4[0];
                            let mut a1 = bias4[1];
                            let mut a2 = bias4[2];
                            let mut a3 = bias4[3];
                            let q_lo = (m + 1).saturating_sub(t_in);
                            let q_hi = n_taps.min(m + 1);
                            for ic in 0..ic_per_g {
                                let x_base = (ic_base + ic) * t_in;
                                let wp_base = ic * n_taps * 4;
                                for q in q_lo..q_hi {
                                    // SAFETY: `q_lo <= q < q_hi` guarantees `0 <= m - q < t_in`.
                                    let xv = unsafe { *x_ptr.as_ptr().add(x_base + (m - q)) };
                                    let o = wp_base + q * 4;
                                    a0 += w_packed[o] * xv;
                                    a1 += w_packed[o + 1] * xv;
                                    a2 += w_packed[o + 2] * xv;
                                    a3 += w_packed[o + 3] * xv;
                                }
                            }
                            // SAFETY: Disjoint worker output slice and `to < t_out`.
                            unsafe {
                                *out_ptr.as_ptr().add(oc_start * t_out + to) = a0;
                                *out_ptr.as_ptr().add((oc_start + 1) * t_out + to) = a1;
                                *out_ptr.as_ptr().add((oc_start + 2) * t_out + to) = a2;
                                *out_ptr.as_ptr().add((oc_start + 3) * t_out + to) = a3;
                            }
                        }
                    }
                } else {
                    // Remainder channels (`1..=3`).
                    for j in 0..oc_count {
                        let oc = oc_start + j;
                        let oc_local = oc_local_start + j;
                        // SAFETY: `oc < c_out`.
                        let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                        // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                        let o_row = unsafe {
                            std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * t_out), t_out)
                        };
                        o_row.fill(b);
                        for ic in 0..ic_per_g {
                            // SAFETY: `ic_base + ic < c_in`.
                            let x_row = unsafe {
                                std::slice::from_raw_parts(
                                    x_ptr.as_ptr().add((ic_base + ic) * t_in),
                                    t_in,
                                )
                            };
                            let w_base = (ic_base + ic) * w_ic_stride + oc_local * kernel;
                            for ti in 0..t_in {
                                let xv = x_row[ti];
                                let base_pos = ti * params.stride;
                                for ki in 0..kernel {
                                    let pos = base_pos + ki;
                                    if pos >= params.padding {
                                        let to = pos - params.padding;
                                        if to < t_out {
                                            // SAFETY: Validated weight bounds.
                                            o_row[to] +=
                                                xv * unsafe { *w_ptr.as_ptr().add(w_base + ki) };
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
        return;
    }

    // General dilation > 1 fallback, parallelized per output channel.
    pool.parallel_for(c_out, 1, |oc0, oc1| {
        let bp = b_ptr.map(|p| p.as_ptr());
        for oc in oc0..oc1 {
            let g = oc / oc_per_g;
            let oc_local = oc % oc_per_g;
            let ic_base = g * ic_per_g;
            // SAFETY: `oc < c_out`.
            let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
            // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
            let o_row =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * t_out), t_out) };
            o_row.fill(b);
            for ic in 0..ic_per_g {
                // SAFETY: `ic_base + ic < c_in`.
                let x_row = unsafe {
                    std::slice::from_raw_parts(x_ptr.as_ptr().add((ic_base + ic) * t_in), t_in)
                };
                let w_base = (ic_base + ic) * oc_per_g * kernel + oc_local * kernel;
                for ti in 0..t_in {
                    let xv = x_row[ti];
                    let base_pos = ti * params.stride;
                    for ki in 0..kernel {
                        let pos = base_pos + ki * params.dilation;
                        if pos >= params.padding {
                            let to = pos - params.padding;
                            if to < t_out {
                                // SAFETY: Validated weight bounds.
                                o_row[to] += xv * unsafe { *w_ptr.as_ptr().add(w_base + ki) };
                            }
                        }
                    }
                }
            }
        }
    });
}

/// Chunked `FEAT_FP16` `conv_transpose1d` path (`groups == 1, dilation == 1`) that
/// packs `x_f16` once per `(m_tile, ic_tile)` and reuses it across all `r` phases
/// and all `oc4` blocks inside each `oc_band`, accumulating in contiguous FP32
/// `acc_f32` scratch before scattering once to `out`.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn conv_t1d_aarch64_fp16(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    t_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    n_r: usize,
    max_taps: usize,
    common_int_lo: usize,
    common_int_hi: usize,
    out: &mut [f32],
) {
    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let ic_per_g = c_in;
    let oc_per_g = c_out;
    let w_ic_stride = oc_per_g * kernel;
    let ic_tile = 32usize;
    let m_tile = 128usize;

    let target_tasks = pool.num_threads().max(1) * 4;
    let mut oc_band = 16usize;
    for &cand in &[16usize, 8, 4] {
        oc_band = cand;
        if oc_per_g.div_ceil(cand) >= target_tasks {
            break;
        }
    }
    let n_oc_bands = oc_per_g.div_ceil(oc_band);
    let max_n_oc4 = oc_band / 4;
    let stride = params.stride;
    let padding = params.padding;

    pool.parallel_for(n_oc_bands, 1, |sb, eb| {
        let bp = b_ptr.map(|p| p.as_ptr());
        let mut x_f16 = vec![0u16; ic_tile * (m_tile + max_taps - 1)];
        let mut w_f32 = vec![0.0f32; max_n_oc4 * n_r * ic_tile * max_taps * 4];
        let mut w_f16 = vec![0u16; max_n_oc4 * n_r * ic_tile * max_taps * 4];
        let mut acc_f32 = vec![0.0f32; max_n_oc4 * n_r * 4 * m_tile];
        let mut w_ok = vec![false; max_n_oc4 * n_r];
        let mut w_max = vec![0.0f32; max_n_oc4 * n_r];

        let mut n_taps_arr = vec![0usize; n_r];
        for (r, nt) in n_taps_arr.iter_mut().enumerate() {
            *nt = (kernel - 1 - r) / stride + 1;
        }

        for band in sb..eb {
            let oc_start_band = band * oc_band;
            let oc_end_band = (oc_start_band + oc_band).min(oc_per_g);
            let n_oc4 = (oc_end_band - oc_start_band) / 4;
            let oc4_end = oc_start_band + n_oc4 * 4;

            // Pre-fill all output channels owned by this worker (covers output_padding tail).
            for oc in oc_start_band..oc_end_band {
                // SAFETY: `oc < c_out` and worker owns disjoint output rows.
                let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                let o_row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * t_out), t_out)
                };
                o_row.fill(b);
            }

            if n_oc4 > 0 {
                let w_slot_stride = ic_tile * max_taps * 4;
                // Left/right boundaries per `(oc4, r)`.
                for j in 0..n_oc4 {
                    let oc_start = oc_start_band + j * 4;
                    let bias4 = [
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 1) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 2) }),
                        // SAFETY: `oc_start + 3 < c_out`.
                        bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 3) }),
                    ];
                    for (r, &n_taps) in n_taps_arr.iter().enumerate() {
                        let m_valid_lo = if padding > r {
                            (padding - r).div_ceil(stride)
                        } else {
                            0
                        };
                        let m_valid_hi = (t_out + padding).saturating_sub(r) / stride
                            + usize::from((t_out + padding).saturating_sub(r) % stride != 0);
                        let m_max = (t_in + n_taps - 1).min(m_valid_hi);

                        let ranges = [
                            (m_valid_lo, common_int_lo.min(m_max)),
                            (common_int_hi.max(m_valid_lo), m_max),
                        ];
                        for &(r_lo, r_hi) in &ranges {
                            for m in r_lo..r_hi {
                                let to = m * stride + r - padding;
                                let mut a0 = bias4[0];
                                let mut a1 = bias4[1];
                                let mut a2 = bias4[2];
                                let mut a3 = bias4[3];
                                let q_lo = (m + 1).saturating_sub(t_in);
                                let q_hi = n_taps.min(m + 1);
                                for ic in 0..ic_per_g {
                                    let x_base = ic * t_in;
                                    let w_base = ic * w_ic_stride + oc_start * kernel;
                                    for q in q_lo..q_hi {
                                        let ki = r + q * stride;
                                        // SAFETY: Bounds validated by `q_lo..q_hi` and `n_taps`.
                                        unsafe {
                                            let xv = *x_ptr.as_ptr().add(x_base + (m - q));
                                            a0 += xv * *w_ptr.as_ptr().add(w_base + ki);
                                            a1 += xv * *w_ptr.as_ptr().add(w_base + kernel + ki);
                                            a2 +=
                                                xv * *w_ptr.as_ptr().add(w_base + 2 * kernel + ki);
                                            a3 +=
                                                xv * *w_ptr.as_ptr().add(w_base + 3 * kernel + ki);
                                        }
                                    }
                                }
                                // SAFETY: Disjoint worker output slice and `to < t_out`.
                                unsafe {
                                    *out_ptr.as_ptr().add(oc_start * t_out + to) = a0;
                                    *out_ptr.as_ptr().add((oc_start + 1) * t_out + to) = a1;
                                    *out_ptr.as_ptr().add((oc_start + 2) * t_out + to) = a2;
                                    *out_ptr.as_ptr().add((oc_start + 3) * t_out + to) = a3;
                                }
                            }
                        }
                    }
                }

                // Shared interior `[common_int_lo, common_int_hi)` tiled by `m_tile` then `ic_tile`.
                let mut m_blk = common_int_lo;
                while m_blk < common_int_hi {
                    let m_end = (m_blk + m_tile).min(common_int_hi);
                    let m_len = m_end - m_blk;
                    let m_span = m_len + max_taps - 1;
                    let acc_slot_stride = 4 * m_len;

                    let mut ic0 = 0usize;
                    while ic0 < ic_per_g {
                        let ic_len = (ic_per_g - ic0).min(ic_tile);

                        // Pack `x_f16` once for this `(m_blk, ic_tile)` and reuse across all `r` and `oc4`!
                        let x_start_col = m_blk - (max_taps - 1);
                        let mut x_ok = m_len >= 16;
                        let mut x_max = 0.0f32;
                        if x_ok {
                            for ic in 0..ic_len {
                                // SAFETY: `common_int_lo >= max_taps - 1` and `m_end <= t_in`.
                                let res = unsafe {
                                    pack_f32_to_f16_neon(
                                        x_ptr.as_ptr().add((ic0 + ic) * t_in + x_start_col),
                                        x_f16.as_mut_ptr().add(ic * m_span),
                                        m_span,
                                    )
                                };
                                match res {
                                    Some(m) if m <= FP16_MAX_ABS => {
                                        if m > x_max {
                                            x_max = m;
                                        }
                                    }
                                    _ => {
                                        x_ok = false;
                                        x_max = f32::INFINITY;
                                        break;
                                    }
                                }
                            }
                        }

                        // Pack weights for this `ic_tile` across `(oc4, r)`.
                        for j in 0..n_oc4 {
                            let oc_start = oc_start_band + j * 4;
                            for (r, &n_taps) in n_taps_arr.iter().enumerate() {
                                let slot = j * n_r + r;
                                let wf_off = slot * w_slot_stride;
                                let mut wp_idx = 0usize;
                                for ic in 0..ic_len {
                                    let w_base = (ic0 + ic) * w_ic_stride + oc_start * kernel;
                                    for q in 0..n_taps {
                                        let ki = r + q * stride;
                                        // SAFETY: `ic0 + ic < c_in`, `oc_start + 3 < c_out`, `ki < kernel`.
                                        unsafe {
                                            w_f32[wf_off + wp_idx] =
                                                *w_ptr.as_ptr().add(w_base + ki);
                                            w_f32[wf_off + wp_idx + 1] =
                                                *w_ptr.as_ptr().add(w_base + kernel + ki);
                                            w_f32[wf_off + wp_idx + 2] =
                                                *w_ptr.as_ptr().add(w_base + 2 * kernel + ki);
                                            w_f32[wf_off + wp_idx + 3] =
                                                *w_ptr.as_ptr().add(w_base + 3 * kernel + ki);
                                        }
                                        wp_idx += 4;
                                    }
                                }
                                if x_ok {
                                    // SAFETY: `wp_idx <= w_slot_stride`.
                                    let res = unsafe {
                                        pack_f32_to_f16_neon(
                                            w_f32.as_ptr().add(wf_off),
                                            w_f16.as_mut_ptr().add(wf_off),
                                            wp_idx,
                                        )
                                    };
                                    match res {
                                        Some(m) if m <= FP16_MAX_ABS => {
                                            w_ok[slot] = true;
                                            w_max[slot] = m;
                                        }
                                        _ => {
                                            w_ok[slot] = false;
                                            w_max[slot] = f32::INFINITY;
                                        }
                                    }
                                } else {
                                    w_ok[slot] = false;
                                    w_max[slot] = f32::INFINITY;
                                }
                            }
                        }

                        // Compute all `(oc4, r)` into contiguous `acc_f32`.
                        for j in 0..n_oc4 {
                            let oc_start = oc_start_band + j * 4;
                            let bias4 = [
                                // SAFETY: `oc_start + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc_start) }),
                                // SAFETY: `oc_start + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 1) }),
                                // SAFETY: `oc_start + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 2) }),
                                // SAFETY: `oc_start + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc_start + 3) }),
                            ];
                            for (r, &n_taps) in n_taps_arr.iter().enumerate() {
                                let slot = j * n_r + r;
                                let wf_off = slot * w_slot_stride;
                                let acc_off = slot * acc_slot_stride;
                                let chunk_ic = (128 / n_taps).clamp(1, ic_tile);
                                let chunk_taps_f32 = (chunk_ic * n_taps) as f32;
                                let use_tile_fp16 = m_len >= 16
                                    && x_ok
                                    && w_ok[slot]
                                    && (x_max * w_max[slot] * chunk_taps_f32 <= FP16_MAX_SUM_BOUND);
                                let rem_d = (m_len / 16) * 16;

                                if use_tile_fp16 {
                                    let mut c = 0usize;
                                    while c < ic_len {
                                        let c_len = (ic_len - c).min(chunk_ic);
                                        let first_write = ic0 == 0 && c == 0;
                                        // SAFETY: `c * n_taps * 4` in bounds of `w_f16` slot.
                                        let w_chunk =
                                            unsafe { w_f16.as_ptr().add(wf_off + c * n_taps * 4) };
                                        let mut d = 0usize;
                                        while d + 32 <= m_len {
                                            // SAFETY: `FEAT_FP16` verified; `x_step_bytes = -2` steps `q=0..n_taps`.
                                            unsafe {
                                                conv1d_fp16_4x32_chunk(
                                                    x_f16
                                                        .as_ptr()
                                                        .add(c * m_span + (max_taps - 1) + d),
                                                    w_chunk,
                                                    acc_f32.as_mut_ptr().add(acc_off + d),
                                                    bias4.as_ptr(),
                                                    c_len,
                                                    n_taps,
                                                    m_span * 2,
                                                    -2isize,
                                                    m_len * 4,
                                                    first_write,
                                                );
                                            }
                                            d += 32;
                                        }
                                        if d + 16 <= m_len {
                                            // SAFETY: `FEAT_FP16` verified; `x_step_bytes = -2`.
                                            unsafe {
                                                conv1d_fp16_4x16_chunk(
                                                    x_f16
                                                        .as_ptr()
                                                        .add(c * m_span + (max_taps - 1) + d),
                                                    w_chunk,
                                                    acc_f32.as_mut_ptr().add(acc_off + d),
                                                    bias4.as_ptr(),
                                                    c_len,
                                                    n_taps,
                                                    m_span * 2,
                                                    -2isize,
                                                    m_len * 4,
                                                    first_write,
                                                );
                                            }
                                        }
                                        c += c_len;
                                    }

                                    if rem_d < m_len {
                                        // SAFETY: FP32 tail for `rem_d..m_len` (`<= 15` elements).
                                        unsafe {
                                            conv1d_s1_neon_packed_f32_oc4(
                                                x_ptr.as_ptr().add(ic0 * t_in + m_blk + rem_d),
                                                w_f32.as_ptr().add(wf_off),
                                                bias4,
                                                acc_f32.as_mut_ptr().add(acc_off + rem_d),
                                                ic_len,
                                                n_taps,
                                                t_in,
                                                -1isize,
                                                m_len,
                                                m_len - rem_d,
                                                ic0 > 0,
                                            );
                                        }
                                    }
                                } else {
                                    // SAFETY: Overflow/small-tile fallback to ARMv8.0 FP32 packed NEON.
                                    unsafe {
                                        conv1d_s1_neon_packed_f32_oc4(
                                            x_ptr.as_ptr().add(ic0 * t_in + m_blk),
                                            w_f32.as_ptr().add(wf_off),
                                            bias4,
                                            acc_f32.as_mut_ptr().add(acc_off),
                                            ic_len,
                                            n_taps,
                                            t_in,
                                            -1isize,
                                            m_len,
                                            m_len,
                                            ic0 > 0,
                                        );
                                    }
                                }
                            }
                        }

                        ic0 += ic_len;
                    }

                    // Scatter `acc_f32` once to strided `out`.
                    for j in 0..n_oc4 {
                        let oc_start = oc_start_band + j * 4;
                        for r in 0..n_r {
                            let acc_off = (j * n_r + r) * acc_slot_stride;
                            let to_base = m_blk * stride + r - padding;
                            // SAFETY: Disjoint worker output slice and interior bounds ensure `to < t_out`.
                            unsafe {
                                let o0 = out_ptr.as_ptr().add(oc_start * t_out + to_base);
                                let o1 = o0.add(t_out);
                                let o2 = o1.add(t_out);
                                let o3 = o2.add(t_out);
                                for d in 0..m_len {
                                    let off = d * stride;
                                    *o0.add(off) = acc_f32[acc_off + d];
                                    *o1.add(off) = acc_f32[acc_off + m_len + d];
                                    *o2.add(off) = acc_f32[acc_off + 2 * m_len + d];
                                    *o3.add(off) = acc_f32[acc_off + 3 * m_len + d];
                                }
                            }
                        }
                    }

                    m_blk = m_end;
                }
            }

            // Remainder channels (`1..=3`).
            for oc in oc4_end..oc_end_band {
                // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                let o_row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(oc * t_out), t_out)
                };
                for ic in 0..ic_per_g {
                    // SAFETY: `ic < c_in`.
                    let x_row =
                        unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(ic * t_in), t_in) };
                    let w_base = ic * w_ic_stride + oc * kernel;
                    for ti in 0..t_in {
                        let xv = x_row[ti];
                        let base_pos = ti * stride;
                        for ki in 0..kernel {
                            let pos = base_pos + ki;
                            if pos >= padding {
                                let to = pos - padding;
                                if to < t_out {
                                    // SAFETY: Validated weight bounds.
                                    o_row[to] += xv * unsafe { *w_ptr.as_ptr().add(w_base + ki) };
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}
