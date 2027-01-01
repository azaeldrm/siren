use crate::pool::CpuPool;

#[cfg(target_arch = "x86_64")]
use super::avx2::{conv1d_s1_avx2_block, conv1d_stride_dot_oc4_avx2};
#[cfg(target_arch = "aarch64")]
use super::neon::{
    FP16_MAX_ABS, FP16_MAX_SUM_BOUND, conv1d_fp16_4x16_chunk, conv1d_fp16_4x32_chunk,
    conv1d_s1_neon_block, conv1d_s1_neon_oc_rem, conv1d_s1_neon_packed_f32_oc4,
    conv1d_stride_dot_oc4_neon, pack_f32_to_f16_neon, pack_w_f16_oc4, pack_w_f32_oc4,
};
use super::{
    Conv1dParams, SendConstPtr, SendMutPtr, conv1d_elem_checked, conv1d_s1_interior,
    validate_conv1d,
};
#[cfg(not(target_arch = "aarch64"))]
use super::{conv1d_s1_scalar_block, conv1d_stride_dot_oc4_scalar};

// Public fast multi-threaded 1D convolution
// ============================================================================

/// Fast multi-threaded 1D convolution using AVX2+FMA on `x86_64` and NEON on `aarch64`.
///
/// Always keeps FP32 precision on all targets.
pub fn conv1d_f32(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &mut [f32],
) {
    conv1d_f32_inner(
        pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out, false,
    );
}

/// Explicit opt-in FP16 fast path for multi-threaded 1D convolution.
///
/// On `aarch64` with `FEAT_FP16`, dispatches `stride == 1 && groups == 1 && c_out >= 4`
/// to the overflow-guarded FP16 blocked kernel with chunked FP32 accumulation.
/// On all other targets (including `x86_64`), behaves identically to [`conv1d_f32`].
pub fn conv1d_f32_opt_fp16(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &mut [f32],
) {
    conv1d_f32_inner(
        pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out, true,
    );
}

#[allow(clippy::too_many_arguments)]
fn conv1d_f32_inner(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &mut [f32],
    allow_fp16: bool,
) {
    let (t_out, ic_per_g, oc_per_g) =
        validate_conv1d(x, c_in, t_in, weight, bias, c_out, kernel, params, out);
    if c_out == 0 || t_out == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    let use_fp16 = allow_fp16
        && params.stride == 1
        && params.groups == 1
        && c_out >= 4
        && std::arch::is_aarch64_feature_detected!("fp16");
    #[cfg(not(target_arch = "aarch64"))]
    let use_fp16 = {
        let _ = allow_fp16;
        false
    };
    let _op = crate::op_profile::scope_conv(
        if use_fp16 {
            "conv1d_fp16"
        } else {
            "conv1d_f32"
        },
        c_out,
        c_in,
        t_out,
        kernel,
        params.stride,
        params.dilation,
    );

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let total_macs = c_out
        .saturating_mul(ic_per_g)
        .saturating_mul(kernel)
        .saturating_mul(t_out);
    if params.stride == 1 {
        let (int_lo, int_hi) =
            conv1d_s1_interior(t_in, t_out, kernel, params.padding, params.dilation);

        #[cfg(target_arch = "aarch64")]
        if params.groups == 1 && c_out >= 4 {
            conv1d_s1_aarch64_blocked(
                pool, x, c_in, t_in, weight, bias, c_out, t_out, kernel, params, int_lo, int_hi,
                out, use_fp16,
            );
            return;
        }

        #[cfg(target_arch = "x86_64")]
        let oc_tile = 6usize;
        #[cfg(not(target_arch = "x86_64"))]
        let oc_tile = 4usize;

        // Partition over `(oc_block, t_block)` when `c_out` is small so all threads stay busy.
        let n_groups = params.groups;
        let blocks_per_g = oc_per_g.div_ceil(oc_tile);
        let total_oc_blocks = n_groups * blocks_per_g;

        // L2-cache-friendly t-outer partitioning when long activation rows exceed L2.
        let use_t_outer = n_groups == 1 && ic_per_g <= 128 && t_out >= 16_384;
        if use_t_outer {
            // Target ~256 KiB of input activations per tile across `ic_per_g` channels.
            let raw_tile = (64 * 1024 / ic_per_g.max(1)).clamp(128, 1024);
            let t_tile = raw_tile.div_ceil(16) * 16;
            let n_t_blocks = t_out.div_ceil(t_tile);
            let min_chunk = if n_t_blocks < pool.num_threads() {
                n_t_blocks
            } else {
                1
            };

            pool.parallel_for(n_t_blocks, min_chunk, |tb_s, tb_e| {
                let bp = b_ptr.map(|p| p.as_ptr());
                for t_blk in tb_s..tb_e {
                    let ts = t_blk * t_tile;
                    let te = (ts + t_tile).min(t_out);
                    let left_end = te.min(int_lo);
                    let mid_lo = ts.max(int_lo);
                    let mid_hi = te.min(int_hi);
                    let right_start = ts.max(int_hi);

                    for oc_blk_local in 0..blocks_per_g {
                        let oc_start = oc_blk_local * oc_tile;
                        let oc_end = (oc_start + oc_tile).min(oc_per_g);

                        if ts < left_end {
                            for oc in oc_start..oc_end {
                                // SAFETY: `oc < c_out`.
                                let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                                for to in ts..left_end {
                                    // SAFETY: Disjoint worker output slice and validated bounds.
                                    let val = unsafe {
                                        conv1d_elem_checked(
                                            x_ptr.as_ptr(),
                                            w_ptr.as_ptr(),
                                            0,
                                            ic_per_g,
                                            t_in,
                                            oc,
                                            kernel,
                                            1,
                                            params.padding,
                                            params.dilation,
                                            b,
                                            to,
                                        )
                                    };
                                    // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                                    unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                                }
                            }
                        }

                        if mid_lo < mid_hi {
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2_fma {
                                // SAFETY: Runtime check confirmed AVX2+FMA; disjoint range validated.
                                unsafe {
                                    conv1d_s1_avx2_block(
                                        x_ptr.as_ptr(),
                                        w_ptr.as_ptr(),
                                        bp,
                                        out_ptr.as_ptr(),
                                        0,
                                        ic_per_g,
                                        t_in,
                                        t_out,
                                        kernel,
                                        params.padding,
                                        params.dilation,
                                        oc_start,
                                        oc_end,
                                        mid_lo,
                                        mid_hi,
                                    );
                                }
                            } else {
                                // SAFETY: Pointers and disjoint interior range are validated.
                                unsafe {
                                    conv1d_s1_scalar_block(
                                        x_ptr.as_ptr(),
                                        w_ptr.as_ptr(),
                                        bp,
                                        out_ptr.as_ptr(),
                                        0,
                                        ic_per_g,
                                        t_in,
                                        t_out,
                                        kernel,
                                        params.padding,
                                        params.dilation,
                                        oc_start,
                                        oc_end,
                                        mid_lo,
                                        mid_hi,
                                    );
                                }
                            }

                            #[cfg(target_arch = "aarch64")]
                            // SAFETY: NEON is mandatory on aarch64; disjoint range validated.
                            unsafe {
                                conv1d_s1_neon_block(
                                    x_ptr.as_ptr(),
                                    w_ptr.as_ptr(),
                                    bp,
                                    out_ptr.as_ptr(),
                                    0,
                                    ic_per_g,
                                    t_in,
                                    t_out,
                                    kernel,
                                    params.padding,
                                    params.dilation,
                                    oc_start,
                                    oc_end,
                                    mid_lo,
                                    mid_hi,
                                );
                            }

                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            // SAFETY: Pointers and disjoint interior range are validated.
                            unsafe {
                                conv1d_s1_scalar_block(
                                    x_ptr.as_ptr(),
                                    w_ptr.as_ptr(),
                                    bp,
                                    out_ptr.as_ptr(),
                                    0,
                                    ic_per_g,
                                    t_in,
                                    t_out,
                                    kernel,
                                    params.padding,
                                    params.dilation,
                                    oc_start,
                                    oc_end,
                                    mid_lo,
                                    mid_hi,
                                );
                            }
                        }

                        if right_start < te {
                            for oc in oc_start..oc_end {
                                // SAFETY: `oc < c_out`.
                                let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                                for to in right_start..te {
                                    // SAFETY: Disjoint worker output slice and validated bounds.
                                    let val = unsafe {
                                        conv1d_elem_checked(
                                            x_ptr.as_ptr(),
                                            w_ptr.as_ptr(),
                                            0,
                                            ic_per_g,
                                            t_in,
                                            oc,
                                            kernel,
                                            1,
                                            params.padding,
                                            params.dilation,
                                            b,
                                            to,
                                        )
                                    };
                                    // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                                    unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                                }
                            }
                        }
                    }
                }
            });
            return;
        }

        let t_tile = if total_oc_blocks >= pool.num_threads() * 2 {
            t_out
        } else {
            let target_t_tiles = (pool.num_threads() * 2).div_ceil(total_oc_blocks.max(1));
            t_out.div_ceil(target_t_tiles).max(64).div_ceil(16) * 16
        };
        let n_t_blocks = t_out.div_ceil(t_tile);
        let total_tasks = total_oc_blocks * n_t_blocks;
        let min_chunk = if total_macs < 32 * 1024 {
            total_tasks
        } else {
            1
        };

        pool.parallel_for(total_tasks, min_chunk, |s, e| {
            let bp = b_ptr.map(|p| p.as_ptr());
            for task in s..e {
                let t_blk = task % n_t_blocks;
                let oc_blk_global = task / n_t_blocks;
                let g = oc_blk_global / blocks_per_g;
                let oc_blk_local = oc_blk_global % blocks_per_g;
                let ic_base = g * ic_per_g;
                let oc_start = g * oc_per_g + oc_blk_local * oc_tile;
                let oc_end = (oc_start + oc_tile).min((g + 1) * oc_per_g);

                let ts = t_blk * t_tile;
                let te = (ts + t_tile).min(t_out);

                // Left boundary (checked).
                let left_end = te.min(int_lo);
                if ts < left_end {
                    for oc in oc_start..oc_end {
                        // SAFETY: `oc < c_out`.
                        let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                        for to in ts..left_end {
                            // SAFETY: Disjoint worker output tile and validated input/weight bounds.
                            let val = unsafe {
                                conv1d_elem_checked(
                                    x_ptr.as_ptr(),
                                    w_ptr.as_ptr(),
                                    ic_base,
                                    ic_per_g,
                                    t_in,
                                    oc,
                                    kernel,
                                    1,
                                    params.padding,
                                    params.dilation,
                                    b,
                                    to,
                                )
                            };
                            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
                            unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                        }
                    }
                }

                // Interior (branchless SIMD).
                let mid_lo = ts.max(int_lo);
                let mid_hi = te.min(int_hi);
                if mid_lo < mid_hi {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2_fma {
                        // SAFETY: Runtime check confirmed AVX2+FMA; pointers and disjoint range are validated.
                        unsafe {
                            conv1d_s1_avx2_block(
                                x_ptr.as_ptr(),
                                w_ptr.as_ptr(),
                                bp,
                                out_ptr.as_ptr(),
                                ic_base,
                                ic_per_g,
                                t_in,
                                t_out,
                                kernel,
                                params.padding,
                                params.dilation,
                                oc_start,
                                oc_end,
                                mid_lo,
                                mid_hi,
                            );
                        }
                    } else {
                        // SAFETY: Pointers and disjoint interior range are validated.
                        unsafe {
                            conv1d_s1_scalar_block(
                                x_ptr.as_ptr(),
                                w_ptr.as_ptr(),
                                bp,
                                out_ptr.as_ptr(),
                                ic_base,
                                ic_per_g,
                                t_in,
                                t_out,
                                kernel,
                                params.padding,
                                params.dilation,
                                oc_start,
                                oc_end,
                                mid_lo,
                                mid_hi,
                            );
                        }
                    }

                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: NEON is mandatory on aarch64; pointers and disjoint range are validated.
                    unsafe {
                        conv1d_s1_neon_block(
                            x_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            out_ptr.as_ptr(),
                            ic_base,
                            ic_per_g,
                            t_in,
                            t_out,
                            kernel,
                            params.padding,
                            params.dilation,
                            oc_start,
                            oc_end,
                            mid_lo,
                            mid_hi,
                        );
                    }

                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    // SAFETY: Pointers and disjoint interior range are validated.
                    unsafe {
                        conv1d_s1_scalar_block(
                            x_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            out_ptr.as_ptr(),
                            ic_base,
                            ic_per_g,
                            t_in,
                            t_out,
                            kernel,
                            params.padding,
                            params.dilation,
                            oc_start,
                            oc_end,
                            mid_lo,
                            mid_hi,
                        );
                    }
                }

                // Right boundary (checked).
                let right_start = ts.max(int_hi);
                if right_start < te {
                    for oc in oc_start..oc_end {
                        // SAFETY: `oc < c_out`.
                        let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                        for to in right_start..te {
                            // SAFETY: Disjoint worker output tile and validated input/weight bounds.
                            let val = unsafe {
                                conv1d_elem_checked(
                                    x_ptr.as_ptr(),
                                    w_ptr.as_ptr(),
                                    ic_base,
                                    ic_per_g,
                                    t_in,
                                    oc,
                                    kernel,
                                    1,
                                    params.padding,
                                    params.dilation,
                                    b,
                                    to,
                                )
                            };
                            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
                            unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                        }
                    }
                }
            }
        });
        return;
    }

    // Stride > 1 fast SIMD patch-dot path when output channels benefit from reuse.
    let k_len = ic_per_g * kernel;
    if oc_per_g >= 4 && (8..=16_384).contains(&k_len) {
        let min_chunk = if total_macs < 64 * 1024 { t_out } else { 1 };
        let eff_k_m1 = (kernel - 1) * params.dilation;
        pool.parallel_for(t_out, min_chunk, |ts, te| {
            let bp = b_ptr.map(|p| p.as_ptr());
            let mut x_patch = vec![0.0f32; k_len];
            for g in 0..params.groups {
                let ic_base = g * ic_per_g;
                let oc_base = g * oc_per_g;
                let oc_end = oc_base + oc_per_g;
                for to in ts..te {
                    let base_t = to * params.stride;
                    let fast =
                        base_t >= params.padding && (base_t - params.padding + eff_k_m1) < t_in;
                    if fast {
                        let ti0 = base_t - params.padding;
                        if params.dilation == 1 {
                            for ic in 0..ic_per_g {
                                let src_off = (ic_base + ic) * t_in + ti0;
                                // SAFETY: `fast` guarantees `ti0 + kernel <= t_in`.
                                let src = unsafe {
                                    std::slice::from_raw_parts(x_ptr.as_ptr().add(src_off), kernel)
                                };
                                x_patch[ic * kernel..(ic + 1) * kernel].copy_from_slice(src);
                            }
                        } else {
                            for ic in 0..ic_per_g {
                                let src_base = (ic_base + ic) * t_in + ti0;
                                let dst_base = ic * kernel;
                                for ki in 0..kernel {
                                    // SAFETY: `fast` guarantees `ti0 + ki * dilation < t_in`.
                                    x_patch[dst_base + ki] = unsafe {
                                        *x_ptr.as_ptr().add(src_base + ki * params.dilation)
                                    };
                                }
                            }
                        }
                    } else {
                        for ic in 0..ic_per_g {
                            let src_base = (ic_base + ic) * t_in;
                            let dst_base = ic * kernel;
                            for ki in 0..kernel {
                                let pos = base_t + ki * params.dilation;
                                let v = if pos >= params.padding {
                                    let ti = pos - params.padding;
                                    if ti < t_in {
                                        // SAFETY: `ti < t_in` and `ic_base + ic < c_in`.
                                        unsafe { *x_ptr.as_ptr().add(src_base + ti) }
                                    } else {
                                        0.0
                                    }
                                } else {
                                    0.0
                                };
                                x_patch[dst_base + ki] = v;
                            }
                        }
                    }

                    let mut oc = oc_base;
                    while oc + 4 <= oc_end {
                        // SAFETY: `oc + 3 < oc_end <= c_out`.
                        let (b0, b1, b2, b3) = unsafe {
                            (
                                bp.map_or(0.0, |p| *p.add(oc)),
                                bp.map_or(0.0, |p| *p.add(oc + 1)),
                                bp.map_or(0.0, |p| *p.add(oc + 2)),
                                bp.map_or(0.0, |p| *p.add(oc + 3)),
                            )
                        };
                        let res = {
                            #[cfg(target_arch = "x86_64")]
                            {
                                if use_avx2_fma {
                                    // SAFETY: Runtime check verified AVX2+FMA and valid lengths.
                                    unsafe {
                                        conv1d_stride_dot_oc4_avx2(
                                            x_patch.as_ptr(),
                                            w_ptr.as_ptr(),
                                            b0,
                                            b1,
                                            b2,
                                            b3,
                                            oc,
                                            k_len,
                                        )
                                    }
                                } else {
                                    // SAFETY: Validated buffer lengths and `oc + 3 < c_out`.
                                    unsafe {
                                        conv1d_stride_dot_oc4_scalar(
                                            x_patch.as_ptr(),
                                            w_ptr.as_ptr(),
                                            b0,
                                            b1,
                                            b2,
                                            b3,
                                            oc,
                                            k_len,
                                        )
                                    }
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                // SAFETY: NEON is baseline on aarch64 and lengths are validated.
                                unsafe {
                                    conv1d_stride_dot_oc4_neon(
                                        x_patch.as_ptr(),
                                        w_ptr.as_ptr(),
                                        b0,
                                        b1,
                                        b2,
                                        b3,
                                        oc,
                                        k_len,
                                    )
                                }
                            }
                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            {
                                // SAFETY: Validated buffer lengths and `oc + 3 < c_out`.
                                unsafe {
                                    conv1d_stride_dot_oc4_scalar(
                                        x_patch.as_ptr(),
                                        w_ptr.as_ptr(),
                                        b0,
                                        b1,
                                        b2,
                                        b3,
                                        oc,
                                        k_len,
                                    )
                                }
                            }
                        };
                        // SAFETY: Disjoint worker output column `to` within `[c_out, t_out]`.
                        unsafe {
                            *out_ptr.as_ptr().add(oc * t_out + to) = res[0];
                            *out_ptr.as_ptr().add((oc + 1) * t_out + to) = res[1];
                            *out_ptr.as_ptr().add((oc + 2) * t_out + to) = res[2];
                            *out_ptr.as_ptr().add((oc + 3) * t_out + to) = res[3];
                        }
                        oc += 4;
                    }
                    while oc < oc_end {
                        // SAFETY: `oc < c_out`.
                        let mut acc = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                        let w_off = oc * k_len;
                        for (k, &xv) in x_patch.iter().enumerate() {
                            // SAFETY: `w_off + k < c_out * k_len`.
                            acc += xv * unsafe { *w_ptr.as_ptr().add(w_off + k) };
                        }
                        // SAFETY: Disjoint worker output column `to` within `[c_out, t_out]`.
                        unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = acc };
                        oc += 1;
                    }
                }
            }
        });
        return;
    }

    // Stride > 1 fallback: parallelize over `(oc, t_chunk)`.
    let t_tile = if c_out >= pool.num_threads() * 2 {
        t_out
    } else {
        t_out.div_ceil(pool.num_threads().max(1)).max(16)
    };
    let n_t_blocks = t_out.div_ceil(t_tile);
    let total_tasks = c_out * n_t_blocks;
    let min_chunk = if total_macs < 32 * 1024 {
        total_tasks
    } else {
        1
    };

    pool.parallel_for(total_tasks, min_chunk, |s, e| {
        let bp = b_ptr.map(|p| p.as_ptr());
        for task in s..e {
            let oc = task / n_t_blocks;
            let t_blk = task % n_t_blocks;
            let ts = t_blk * t_tile;
            let te = (ts + t_tile).min(t_out);
            let g = oc / oc_per_g;
            let ic_base = g * ic_per_g;
            // SAFETY: `oc < c_out`.
            let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });

            let eff_k_m1 = (kernel - 1) * params.dilation;
            for to in ts..te {
                let base_t = to * params.stride;
                let fast = base_t >= params.padding && (base_t - params.padding + eff_k_m1) < t_in;
                let val = if fast {
                    let ti0 = base_t - params.padding;
                    let mut acc = b;
                    let w_oc_base = oc * ic_per_g * kernel;
                    for ic in 0..ic_per_g {
                        let x_ic_base = (ic_base + ic) * t_in + ti0;
                        let w_ic_base = w_oc_base + ic * kernel;
                        for ki in 0..kernel {
                            // SAFETY: `fast` guarantees `ti0 + ki * dilation < t_in`.
                            unsafe {
                                acc += *x_ptr.as_ptr().add(x_ic_base + ki * params.dilation)
                                    * *w_ptr.as_ptr().add(w_ic_base + ki);
                            }
                        }
                    }
                    acc
                } else {
                    // SAFETY: Pointers validated before `parallel_for`.
                    unsafe {
                        conv1d_elem_checked(
                            x_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            ic_base,
                            ic_per_g,
                            t_in,
                            oc,
                            kernel,
                            params.stride,
                            params.padding,
                            params.dilation,
                            b,
                            to,
                        )
                    }
                };
                // SAFETY: Disjoint worker output slice within `[c_out, t_out]`.
                unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
            }
        }
    });
}

/// L1/L2 cache-blocked, weight-packed `aarch64` `conv1d` (`stride == 1, groups == 1`).
/// Uses runtime-dispatched `FEAT_FP16` (`fmla .8h`) with chunked FP32 accumulation
/// and overflow guards when `use_fp16` is true, falling back transparently to the
/// ARMv8.0 NEON FP32 packed `4×16` kernel otherwise.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn conv1d_s1_aarch64_blocked(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    t_out: usize,
    kernel: usize,
    params: Conv1dParams,
    int_lo: usize,
    int_hi: usize,
    out: &mut [f32],
    use_fp16: bool,
) {
    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let ic_per_g = c_in;
    let span_pad = (kernel - 1) * params.dilation;
    let ic_tile = 32usize;
    let can_fp16 = use_fp16 && ic_per_g >= 16 && int_hi - int_lo >= 16 && span_pad <= 448;

    // Keep `x_f16` (`ic_tile * (t_tile + span_pad) * 2`) <= 32 KiB in L1D.
    let t_tile = if can_fp16 {
        let max_t_for_l1 = (16 * 1024 / ic_tile).saturating_sub(span_pad);
        ((max_t_for_l1 / 32) * 32).clamp(64, 256)
    } else if span_pad <= 64 {
        256usize
    } else {
        128usize
    };

    let t_group = if t_out >= 4096 {
        1024usize
    } else if t_out >= 1024 {
        512usize
    } else if t_out >= t_tile {
        t_tile
    } else {
        t_out
    };
    let n_t_groups = t_out.div_ceil(t_group.max(1));

    let target_tasks = pool.num_threads().max(1) * 4;
    let mut oc_band = 64usize;
    for &cand in &[64usize, 32, 16, 8, 4] {
        oc_band = cand;
        if c_out.div_ceil(cand) * n_t_groups >= target_tasks {
            break;
        }
    }
    let n_oc_bands = c_out.div_ceil(oc_band);
    let total_tasks = n_oc_bands * n_t_groups;
    let total_macs = c_out
        .saturating_mul(ic_per_g)
        .saturating_mul(kernel)
        .saturating_mul(t_out);
    let min_chunk = if total_macs < 32 * 1024 {
        total_tasks
    } else {
        1
    };

    let max_n_oc4 = oc_band / 4;
    let chunk_ic = (128 / kernel).clamp(1, ic_tile);
    let chunk_taps_f32 = (chunk_ic * kernel) as f32;

    pool.parallel_for(total_tasks, min_chunk, |s, e| {
        let bp = b_ptr.map(|p| p.as_ptr());
        let mut x_f16: Vec<u16> = Vec::new();
        let mut w_f16_band: Vec<u16> = Vec::new();
        let mut w_f32_tmp: Vec<f32> = Vec::new();
        let mut w_ok = [false; 16];
        let mut w_max = [0.0f32; 16];

        if can_fp16 {
            x_f16.resize(ic_tile * (t_tile + span_pad), 0u16);
            w_f16_band.resize(max_n_oc4 * ic_tile * kernel * 4, 0u16);
        }

        for task in s..e {
            let tg_idx = task % n_t_groups;
            let oc_band_idx = task / n_t_groups;
            let oc_start = oc_band_idx * oc_band;
            let oc_end = (oc_start + oc_band).min(c_out);
            let tg_start = tg_idx * t_group;
            let tg_end = (tg_start + t_group).min(t_out);

            // Left boundary (checked).
            let left_end = tg_end.min(int_lo);
            if tg_start < left_end {
                for oc in oc_start..oc_end {
                    // SAFETY: `oc < c_out`.
                    let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                    for to in tg_start..left_end {
                        // SAFETY: Disjoint worker output tile and validated input/weight bounds.
                        let val = unsafe {
                            conv1d_elem_checked(
                                x_ptr.as_ptr(),
                                w_ptr.as_ptr(),
                                0,
                                ic_per_g,
                                t_in,
                                oc,
                                kernel,
                                1,
                                params.padding,
                                params.dilation,
                                b,
                                to,
                            )
                        };
                        // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
                        unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                    }
                }
            }

            // Right boundary (checked).
            let right_start = tg_start.max(int_hi);
            if right_start < tg_end {
                for oc in oc_start..oc_end {
                    // SAFETY: `oc < c_out`.
                    let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                    for to in right_start..tg_end {
                        // SAFETY: Disjoint worker output tile and validated input/weight bounds.
                        let val = unsafe {
                            conv1d_elem_checked(
                                x_ptr.as_ptr(),
                                w_ptr.as_ptr(),
                                0,
                                ic_per_g,
                                t_in,
                                oc,
                                kernel,
                                1,
                                params.padding,
                                params.dilation,
                                b,
                                to,
                            )
                        };
                        // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
                        unsafe { *out_ptr.as_ptr().add(oc * t_out + to) = val };
                    }
                }
            }

            // Interior (cache-blocked + weight-packed).
            let mid_lo = tg_start.max(int_lo);
            let mid_hi = tg_end.min(int_hi);
            if mid_lo >= mid_hi {
                continue;
            }

            let n_oc4 = (oc_end - oc_start) / 4;
            let oc4_end = oc_start + n_oc4 * 4;

            if n_oc4 > 0 {
                if can_fp16 && mid_hi - mid_lo >= 16 {
                    let mut ic0 = 0usize;
                    while ic0 < ic_per_g {
                        let ic_len = (ic_per_g - ic0).min(ic_tile);
                        let w_oc4_stride = ic_len * kernel * 4;

                        // Pack weights for all oc4 blocks in this band once per (t_group, ic_tile).
                        for j in 0..n_oc4 {
                            let oc = oc_start + j * 4;
                            // SAFETY: `oc + 3 < c_out`, `ic0 + ic_len <= ic_per_g`, buffer sized.
                            let max_w = unsafe {
                                pack_w_f16_oc4(
                                    w_ptr.as_ptr(),
                                    oc,
                                    ic0,
                                    ic_len,
                                    ic_per_g,
                                    kernel,
                                    w_f16_band.as_mut_ptr().add(j * w_oc4_stride),
                                )
                            };
                            match max_w {
                                Some(m) if m <= FP16_MAX_ABS => {
                                    w_ok[j] = true;
                                    w_max[j] = m;
                                }
                                _ => {
                                    w_ok[j] = false;
                                    w_max[j] = f32::INFINITY;
                                }
                            }
                        }

                        let mut ts = mid_lo;
                        while ts < mid_hi {
                            let te = (ts + t_tile).min(mid_hi);
                            let t_len = te - ts;
                            let t_span = t_len + span_pad;
                            let ti0 = ts - params.padding;

                            let (x_ok, x_max) = if t_len >= 16 {
                                let mut ok = true;
                                let mut xm = 0.0f32;
                                for ic in 0..ic_len {
                                    // SAFETY: Interior bounds guarantee `ti0 + t_span <= t_in`.
                                    let res = unsafe {
                                        pack_f32_to_f16_neon(
                                            x_ptr.as_ptr().add((ic0 + ic) * t_in + ti0),
                                            x_f16.as_mut_ptr().add(ic * t_span),
                                            t_span,
                                        )
                                    };
                                    match res {
                                        Some(m) if m <= FP16_MAX_ABS => {
                                            if m > xm {
                                                xm = m;
                                            }
                                        }
                                        _ => {
                                            ok = false;
                                            xm = f32::INFINITY;
                                            break;
                                        }
                                    }
                                }
                                (ok, xm)
                            } else {
                                (false, f32::INFINITY)
                            };

                            let rem_d = (t_len / 16) * 16;
                            for j in 0..n_oc4 {
                                let oc = oc_start + j * 4;
                                let bias4 = [
                                    // SAFETY: `oc + 3 < c_out`.
                                    bp.map_or(0.0, |p| unsafe { *p.add(oc) }),
                                    // SAFETY: `oc + 3 < c_out`.
                                    bp.map_or(0.0, |p| unsafe { *p.add(oc + 1) }),
                                    // SAFETY: `oc + 3 < c_out`.
                                    bp.map_or(0.0, |p| unsafe { *p.add(oc + 2) }),
                                    // SAFETY: `oc + 3 < c_out`.
                                    bp.map_or(0.0, |p| unsafe { *p.add(oc + 3) }),
                                ];
                                let use_tile_fp16 = t_len >= 16
                                    && x_ok
                                    && w_ok[j]
                                    && (x_max * w_max[j] * chunk_taps_f32 <= FP16_MAX_SUM_BOUND);

                                if use_tile_fp16 {
                                    // SAFETY: `oc + 3 < c_out`, `j * w_oc4_stride` in bounds.
                                    let w_oc4_ptr =
                                        unsafe { w_f16_band.as_ptr().add(j * w_oc4_stride) };
                                    let mut c = 0usize;
                                    while c < ic_len {
                                        let c_len = (ic_len - c).min(chunk_ic);
                                        let first_write = ic0 == 0 && c == 0;
                                        // SAFETY: `c + c_len <= ic_len`.
                                        let w_chunk = unsafe { w_oc4_ptr.add(c * kernel * 4) };
                                        let eff_dilation =
                                            if kernel > 1 { params.dilation } else { 1 };
                                        let mut d = 0usize;
                                        while d + 32 <= t_len {
                                            // SAFETY: Runtime check verified `FEAT_FP16`, `c_len >= 1`,
                                            // `kernel >= 1`, and disjoint `out` tile.
                                            unsafe {
                                                conv1d_fp16_4x32_chunk(
                                                    x_f16.as_ptr().add(c * t_span + d),
                                                    w_chunk,
                                                    out_ptr.as_ptr().add(oc * t_out + ts + d),
                                                    bias4.as_ptr(),
                                                    c_len,
                                                    kernel,
                                                    t_span * 2,
                                                    (eff_dilation * 2) as isize,
                                                    t_out * 4,
                                                    first_write,
                                                );
                                            }
                                            d += 32;
                                        }
                                        if d + 16 <= t_len {
                                            // SAFETY: Runtime check verified `FEAT_FP16` and disjoint `out` tile.
                                            unsafe {
                                                conv1d_fp16_4x16_chunk(
                                                    x_f16.as_ptr().add(c * t_span + d),
                                                    w_chunk,
                                                    out_ptr.as_ptr().add(oc * t_out + ts + d),
                                                    bias4.as_ptr(),
                                                    c_len,
                                                    kernel,
                                                    t_span * 2,
                                                    (eff_dilation * 2) as isize,
                                                    t_out * 4,
                                                    first_write,
                                                );
                                            }
                                        }
                                        c += c_len;
                                    }

                                    if rem_d < t_len {
                                        if w_f32_tmp.len() < w_oc4_stride {
                                            w_f32_tmp.resize(w_oc4_stride, 0.0f32);
                                        }
                                        // SAFETY: Validated bounds for FP32 tail fallback.
                                        unsafe {
                                            pack_w_f32_oc4(
                                                w_ptr.as_ptr(),
                                                oc,
                                                ic0,
                                                ic_len,
                                                ic_per_g,
                                                kernel,
                                                w_f32_tmp.as_mut_ptr(),
                                            );
                                            conv1d_s1_neon_packed_f32_oc4(
                                                x_ptr.as_ptr().add(ic0 * t_in + ti0 + rem_d),
                                                w_f32_tmp.as_ptr(),
                                                bias4,
                                                out_ptr.as_ptr().add(oc * t_out + ts + rem_d),
                                                ic_len,
                                                kernel,
                                                t_in,
                                                (if kernel > 1 { params.dilation } else { 1 })
                                                    as isize,
                                                t_out,
                                                t_len - rem_d,
                                                ic0 > 0,
                                            );
                                        }
                                    }
                                } else {
                                    if w_f32_tmp.len() < w_oc4_stride {
                                        w_f32_tmp.resize(w_oc4_stride, 0.0f32);
                                    }
                                    // SAFETY: Overflow/small-tile fallback to ARMv8.0 FP32 packed NEON.
                                    unsafe {
                                        pack_w_f32_oc4(
                                            w_ptr.as_ptr(),
                                            oc,
                                            ic0,
                                            ic_len,
                                            ic_per_g,
                                            kernel,
                                            w_f32_tmp.as_mut_ptr(),
                                        );
                                        conv1d_s1_neon_packed_f32_oc4(
                                            x_ptr.as_ptr().add(ic0 * t_in + ti0),
                                            w_f32_tmp.as_ptr(),
                                            bias4,
                                            out_ptr.as_ptr().add(oc * t_out + ts),
                                            ic_len,
                                            kernel,
                                            t_in,
                                            (if kernel > 1 { params.dilation } else { 1 }) as isize,
                                            t_out,
                                            t_len,
                                            ic0 > 0,
                                        );
                                    }
                                }
                            }
                            ts = te;
                        }
                        ic0 += ic_len;
                    }
                } else if ic_per_g == 0 {
                    for j in 0..n_oc4 {
                        for k in 0..4 {
                            let oc = oc_start + j * 4 + k;
                            // SAFETY: `oc < c_out`.
                            let b = bp.map_or(0.0, |p| unsafe { *p.add(oc) });
                            // SAFETY: Disjoint worker output slice `[oc, mid_lo..mid_hi]`.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out_ptr.as_ptr().add(oc * t_out + mid_lo),
                                    mid_hi - mid_lo,
                                )
                            };
                            dst.fill(b);
                        }
                    }
                } else {
                    // ARMv8.0 FP32 cache-blocked, weight-packed path.
                    let eff_dilation = if kernel > 1 { params.dilation } else { 1 };
                    if w_f32_tmp.len() < ic_tile.min(ic_per_g) * kernel * 4 {
                        w_f32_tmp.resize(ic_tile.min(ic_per_g) * kernel * 4, 0.0f32);
                    }
                    let mut ic0 = 0usize;
                    while ic0 < ic_per_g {
                        let ic_len = (ic_per_g - ic0).min(ic_tile);
                        for j in 0..n_oc4 {
                            let oc = oc_start + j * 4;
                            let bias4 = [
                                // SAFETY: `oc + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc) }),
                                // SAFETY: `oc + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc + 1) }),
                                // SAFETY: `oc + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc + 2) }),
                                // SAFETY: `oc + 3 < c_out`.
                                bp.map_or(0.0, |p| unsafe { *p.add(oc + 3) }),
                            ];
                            // SAFETY: `oc + 3 < c_out`, `ic0 + ic_len <= ic_per_g`, buffer sized.
                            unsafe {
                                pack_w_f32_oc4(
                                    w_ptr.as_ptr(),
                                    oc,
                                    ic0,
                                    ic_len,
                                    ic_per_g,
                                    kernel,
                                    w_f32_tmp.as_mut_ptr(),
                                );
                            }
                            let mut ts = mid_lo;
                            while ts < mid_hi {
                                let te = (ts + t_tile).min(mid_hi);
                                let t_len = te - ts;
                                let ti0 = ts - params.padding;
                                // SAFETY: Disjoint output slice and validated interior range.
                                unsafe {
                                    conv1d_s1_neon_packed_f32_oc4(
                                        x_ptr.as_ptr().add(ic0 * t_in + ti0),
                                        w_f32_tmp.as_ptr(),
                                        bias4,
                                        out_ptr.as_ptr().add(oc * t_out + ts),
                                        ic_len,
                                        kernel,
                                        t_in,
                                        eff_dilation as isize,
                                        t_out,
                                        t_len,
                                        ic0 > 0,
                                    );
                                }
                                ts = te;
                            }
                        }
                        ic0 += ic_len;
                    }
                }
            }

            // Remainder channels (`1..=3`).
            if oc4_end < oc_end {
                // SAFETY: Validated interior bounds and `< 4` remainder channels.
                unsafe {
                    conv1d_s1_neon_oc_rem(
                        x_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        out_ptr.as_ptr(),
                        0,
                        0,
                        ic_per_g,
                        ic_per_g,
                        t_in,
                        t_out,
                        kernel,
                        params.padding,
                        params.dilation,
                        oc4_end,
                        oc_end,
                        mid_lo,
                        mid_hi,
                        false,
                    );
                }
            }
        }
    });
}

/// On-device `aarch64` self-check validating both ARMv8.0 NEON FP32 and runtime
/// `FEAT_FP16` paths for `conv1d_f32` and `conv_transpose1d_f32` against the
/// plain scalar references.
#[cfg(target_arch = "aarch64")]
#[allow(dead_code)]
pub fn self_check_conv_arm() -> Result<Vec<(&'static str, f32)>, String> {
    use super::{
        ConvTranspose1dParams, conv_transpose1d_f32, conv_transpose1d_f32_plain,
        conv_transpose1d_out_len, conv1d_f32_plain, conv1d_out_len,
    };

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((self.0 >> 32) as u32) & 0x00ff_ffff;
            (bits as f32 / (0x00ff_ffff as f32)) * 2.0 - 1.0
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32() * scale).collect()
        }
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, String> {
        if a.len() != b.len() {
            return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
        }
        let mut mx = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("non-finite at idx {i}: got {x}, want {y}"));
            }
            let d = (x - y).abs();
            if d > mx {
                mx = d;
            }
        }
        Ok(mx)
    }

    fn max_rel_diff(a: &[f32], b: &[f32]) -> Result<f32, String> {
        let mut mx = 0.0f32;
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(format!("non-finite at idx {i}: got {x}, want {y}"));
            }
            let d = (x - y).abs() / y.abs().max(1.0);
            if d > mx {
                mx = d;
            }
        }
        Ok(mx)
    }

    let mut rng = Lcg(0xA44C_0001);
    let pool1 = CpuPool::new(1);
    let pool2 = CpuPool::new(2);
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    let mut results = Vec::new();

    // 1. Explicit ARMv8.0 FP32 packed path check.
    for &(label, c, t_in, k, d) in &[
        ("c1d_fp32_c64_k3_d1", 64usize, 65usize, 3usize, 1usize),
        ("c1d_fp32_c256_k7_d3", 256, 129, 7, 3),
        ("c1d_fp32_c32_k1_d1", 32, 73, 1, 1),
    ] {
        let p = ((k - 1) * d) / 2;
        let params = Conv1dParams {
            stride: 1,
            padding: p,
            dilation: d,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, 1, p, d).ok_or("bad t_out")?;
        let x = rng.vec(c * t_in, 1.0);
        let w = rng.vec(c * c * k, 0.5);
        let b = rng.vec(c, 0.5);
        let mut want = vec![0.0f32; c * t_out];
        conv1d_f32_plain(&x, c, t_in, &w, Some(&b), c, k, params, &mut want);
        let (int_lo, int_hi) = conv1d_s1_interior(t_in, t_out, k, p, d);
        let mut got = vec![f32::NAN; c * t_out];
        conv1d_s1_aarch64_blocked(
            &pool2,
            &x,
            c,
            t_in,
            &w,
            Some(&b),
            c,
            t_out,
            k,
            params,
            int_lo,
            int_hi,
            &mut got,
            false,
        );
        let diff = max_abs_diff(&got, &want)?;
        if diff > 1e-3 {
            return Err(format!("{label}: max_diff={diff} > 1e-3"));
        }
        results.push((label, diff));
    }

    // 2. Live dispatch (FP32 NEON blocked path) on target shapes.
    let live_tol = 1e-3;
    for &(label, c, t_in, k, d) in &[
        ("c1d_live_c256_k3_d1", 256usize, 129usize, 3usize, 1usize),
        ("c1d_live_c256_k7_d3", 256, 129, 7, 3),
        ("c1d_live_c256_k11_d5", 256, 129, 11, 5),
        ("c1d_live_c128_k7_odd_t", 128, 257, 7, 1),
        ("c1d_live_c64_k1_odd_t", 64, 97, 1, 1),
        ("c1d_live_c32_k3_small_t", 32, 13, 3, 1),
    ] {
        let p = ((k - 1) * d) / 2;
        let params = Conv1dParams {
            stride: 1,
            padding: p,
            dilation: d,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, 1, p, d).ok_or("bad t_out")?;
        let x = rng.vec(c * t_in, 1.0);
        let w = rng.vec(c * c * k, 0.5);
        let b = rng.vec(c, 0.5);
        let mut want = vec![0.0f32; c * t_out];
        conv1d_f32_plain(&x, c, t_in, &w, Some(&b), c, k, params, &mut want);
        let mut got1 = vec![f32::NAN; c * t_out];
        let mut got2 = vec![f32::NAN; c * t_out];
        conv1d_f32(&pool1, &x, c, t_in, &w, Some(&b), c, k, params, &mut got1);
        conv1d_f32(&pool2, &x, c, t_in, &w, Some(&b), c, k, params, &mut got2);
        let diff1 = max_abs_diff(&got1, &want)?;
        let diff2 = max_abs_diff(&got2, &want)?;
        let diff = diff1.max(diff2);
        if diff > live_tol {
            return Err(format!("{label}: max_diff={diff} > {live_tol}"));
        }
        results.push((label, diff));
    }

    // 3. Overflow-guard check (> 200.0 must fall back cleanly to FP32).
    {
        let (c, t_in, k, p, d) = (32usize, 65usize, 7usize, 3usize, 1usize);
        let params = Conv1dParams {
            stride: 1,
            padding: p,
            dilation: d,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, 1, p, d).ok_or("bad t_out")?;
        let x = rng.vec(c * t_in, 250.0);
        let w = rng.vec(c * c * k, 1.0);
        let b = rng.vec(c, 1.0);
        let mut want = vec![0.0f32; c * t_out];
        conv1d_f32_plain(&x, c, t_in, &w, Some(&b), c, k, params, &mut want);
        let mut got = vec![f32::NAN; c * t_out];
        conv1d_f32(&pool2, &x, c, t_in, &w, Some(&b), c, k, params, &mut got);
        let rel = max_rel_diff(&got, &want)?;
        if rel > 1e-4 {
            return Err(format!("c1d_overflow_guard: max_rel_diff={rel} > 1e-4"));
        }
        results.push(("c1d_overflow_guard", rel));
    }

    // 4. Transposed 1D convolutions (k=20, s=10 and k=12, s=6 + overflow guard).
    for &(label, c_in, c_out, t_in, k, s, p, scale) in &[
        (
            "ct1d_k20_s10",
            128usize,
            64usize,
            41usize,
            20usize,
            10usize,
            5usize,
            0.5f32,
        ),
        ("ct1d_k12_s6", 128, 64, 43, 12, 6, 3, 0.5),
        ("ct1d_overflow_guard", 64, 16, 33, 12, 6, 3, 250.0),
    ] {
        let params = ConvTranspose1dParams {
            stride: s,
            padding: p,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let t_out = conv_transpose1d_out_len(t_in, k, s, p, 0, 1).ok_or("bad t_out")?;
        let x = rng.vec(c_in * t_in, scale);
        let w = rng.vec(c_in * c_out * k, 0.5);
        let b = rng.vec(c_out, 0.5);
        let mut want = vec![0.0f32; c_out * t_out];
        conv_transpose1d_f32_plain(&x, c_in, t_in, &w, Some(&b), c_out, k, params, &mut want);
        let mut got = vec![f32::NAN; c_out * t_out];
        conv_transpose1d_f32(
            &pool2,
            &x,
            c_in,
            t_in,
            &w,
            Some(&b),
            c_out,
            k,
            params,
            &mut got,
        );
        if scale > 128.0 {
            let rel = max_rel_diff(&got, &want)?;
            if rel > 1e-4 {
                return Err(format!("{label}: max_rel_diff={rel} > 1e-4"));
            }
            results.push((label, rel));
        } else {
            let diff = max_abs_diff(&got, &want)?;
            let tol = 1e-3;
            if diff > tol {
                return Err(format!("{label}: max_diff={diff} > {tol}"));
            }
            results.push((label, diff));
        }
    }

    // 5. Diagnostic-only FEAT_FP16 error measurements vs exact f64 reference.
    if has_fp16 {
        let (c, t_in, k, d) = (64usize, 64usize, 7usize, 1usize);
        let p = ((k - 1) * d) / 2;
        let params = Conv1dParams {
            stride: 1,
            padding: p,
            dilation: d,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, 1, p, d).ok_or("bad t_out")?;
        let x = rng.vec(c * t_in, 1.0);
        let w = rng.vec(c * c * k, 0.5);
        let b = rng.vec(c, 0.5);
        let (int_lo, int_hi) = conv1d_s1_interior(t_in, t_out, k, p, d);
        let mut got = vec![0.0f32; c * t_out];
        conv1d_s1_aarch64_blocked(
            &pool2,
            &x,
            c,
            t_in,
            &w,
            Some(&b),
            c,
            t_out,
            k,
            params,
            int_lo,
            int_hi,
            &mut got,
            true,
        );
        let mut max_fp64 = 0.0f64;
        let mut max_old_fp64 = 0.0f64;
        for oc in 0..c {
            for to in 0..t_out {
                let mut acc = f64::from(b[oc]);
                let mut old_acc = b[oc];
                for ic in 0..c {
                    for ki in 0..k {
                        let pos = to + ki * d;
                        if pos >= p {
                            let ti = pos - p;
                            if ti < t_in {
                                let xv = x[ic * t_in + ti];
                                let wv = w[(oc * c + ic) * k + ki];
                                acc += f64::from(xv) * f64::from(wv);
                                old_acc += xv * wv;
                            }
                        }
                    }
                }
                let diff = (f64::from(got[oc * t_out + to]) - acc).abs();
                if diff > max_fp64 {
                    max_fp64 = diff;
                }
                let d_old = (f64::from(old_acc) - acc).abs();
                if d_old > max_old_fp64 {
                    max_old_fp64 = d_old;
                }
            }
        }
        results.push(("c1d_fp16_diag_old", max_old_fp64 as f32));
        results.push(("c1d_fp16_diag", max_fp64 as f32));

        let (c_in, c_out, t_in, k, s, p) = (64usize, 32usize, 32usize, 12usize, 6usize, 3usize);
        let params = ConvTranspose1dParams {
            stride: s,
            padding: p,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let t_out = conv_transpose1d_out_len(t_in, k, s, p, 0, 1).ok_or("bad t_out")?;
        let x = rng.vec(c_in * t_in, 0.5);
        let w = rng.vec(c_in * c_out * k, 0.5);
        let b = rng.vec(c_out, 0.5);
        let max_r = s.min(k);
        let max_taps = k.div_ceil(s);
        let common_int_lo = p.div_ceil(s).max(max_taps.saturating_sub(1));
        let hi_from_out = if t_out + p > max_r - 1 {
            (t_out + p - (max_r - 1) - 1) / s + 1
        } else {
            0
        };
        let common_int_hi = t_in.min(hi_from_out).max(common_int_lo);
        let mut got_t = vec![0.0f32; c_out * t_out];
        super::conv_transpose1d::conv_t1d_aarch64_fp16(
            &pool2,
            &x,
            c_in,
            t_in,
            &w,
            Some(&b),
            c_out,
            t_out,
            k,
            params,
            max_r,
            max_taps,
            common_int_lo,
            common_int_hi,
            &mut got_t,
        );
        let mut want_t = vec![0.0f64; c_out * t_out];
        for oc in 0..c_out {
            want_t[oc * t_out..(oc + 1) * t_out].fill(f64::from(b[oc]));
        }
        for ic in 0..c_in {
            for oc in 0..c_out {
                for ti in 0..t_in {
                    let xv = f64::from(x[ic * t_in + ti]);
                    let base_pos = ti * s;
                    for ki in 0..k {
                        let pos = base_pos + ki;
                        if pos >= p {
                            let to = pos - p;
                            if to < t_out {
                                want_t[oc * t_out + to] +=
                                    xv * f64::from(w[(ic * c_out + oc) * k + ki]);
                            }
                        }
                    }
                }
            }
        }
        let mut old_t = vec![0.0f32; c_out * t_out];
        conv_transpose1d_f32_plain(&x, c_in, t_in, &w, Some(&b), c_out, k, params, &mut old_t);
        let mut max_t_fp64 = 0.0f64;
        let mut max_t_old_fp64 = 0.0f64;
        for (i, &v) in got_t.iter().enumerate() {
            let diff = (f64::from(v) - want_t[i]).abs();
            if diff > max_t_fp64 {
                max_t_fp64 = diff;
            }
            let d_old = (f64::from(old_t[i]) - want_t[i]).abs();
            if d_old > max_t_old_fp64 {
                max_t_old_fp64 = d_old;
            }
        }
        results.push(("ct1d_fp16_diag_old", max_t_old_fp64 as f32));
        results.push(("ct1d_fp16_diag", max_t_fp64 as f32));
    }

    Ok(results)
}
