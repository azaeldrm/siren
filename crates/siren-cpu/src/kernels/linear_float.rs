use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, bf16_to_f32, f16_to_f32};

use crate::pool::CpuPool;

#[cfg(not(target_arch = "aarch64"))]
use super::dot_f32_scalar;
use super::{SendConstPtr, SendMutPtr};
#[cfg(target_arch = "x86_64")]
use super::{dot_f32_avx2, hsum256_ps};

#[cfg(target_arch = "aarch64")]
#[path = "linear_float_neon.rs"]
mod neon;

#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)] // Re-exported from `kernels/mod.rs` by orchestrator once integrated.
pub use neon::self_check_linear_float_arm;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and bounds-checks `x_ptr`, `w_ptr`, `bias`, and `out_ptr` for `[m, k]` and `[n_start..n_end, k]`.
unsafe fn linear_f32_avx2_tile(
    x_ptr: *const f32,
    w_ptr: *const f32,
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
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        let w1 = unsafe { w0.add(k) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        let b1 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni + 1) });

        let mut mi = 0usize;
        while mi + 4 <= m {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            let x1 = unsafe { x0.add(k) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            let x2 = unsafe { x1.add(k) };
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
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
                let vw0 = unsafe { _mm256_loadu_ps(w0.add(kk)) };
                let vw1 = unsafe { _mm256_loadu_ps(w1.add(kk)) };
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
                let vx0 = unsafe { _mm256_loadu_ps(x0.add(kk)) };
                a00 = _mm256_fmadd_ps(vx0, vw0, a00);
                a01 = _mm256_fmadd_ps(vx0, vw1, a01);
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
                let vx1 = unsafe { _mm256_loadu_ps(x1.add(kk)) };
                a10 = _mm256_fmadd_ps(vx1, vw0, a10);
                a11 = _mm256_fmadd_ps(vx1, vw1, a11);
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
                let vx2 = unsafe { _mm256_loadu_ps(x2.add(kk)) };
                a20 = _mm256_fmadd_ps(vx2, vw0, a20);
                a21 = _mm256_fmadd_ps(vx2, vw1, a21);
                // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
                let vx3 = unsafe { _mm256_loadu_ps(x3.add(kk)) };
                a30 = _mm256_fmadd_ps(vx3, vw0, a30);
                a31 = _mm256_fmadd_ps(vx3, vw1, a31);
                kk += 8;
            }

            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
            let mut y00 = unsafe { hsum256_ps(a00) } + b0;
            let mut y01 = unsafe { hsum256_ps(a01) } + b1;
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
            let mut y10 = unsafe { hsum256_ps(a10) } + b0;
            let mut y11 = unsafe { hsum256_ps(a11) } + b1;
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
            let mut y20 = unsafe { hsum256_ps(a20) } + b0;
            let mut y21 = unsafe { hsum256_ps(a21) } + b1;
            // SAFETY: Target feature and buffer bounds are guaranteed by `linear_f32_avx2_tile` preconditions.
            let mut y30 = unsafe { hsum256_ps(a30) } + b0;
            let mut y31 = unsafe { hsum256_ps(a31) } + b1;

            while kk < k {
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
                let sw0 = unsafe { *w0.add(kk) };
                let sw1 = unsafe { *w1.add(kk) };
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
                let sx0 = unsafe { *x0.add(kk) };
                let sx1 = unsafe { *x1.add(kk) };
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
                let sx2 = unsafe { *x2.add(kk) };
                let sx3 = unsafe { *x3.add(kk) };
                y00 += sx0 * sw0;
                y01 += sx0 * sw1;
                y10 += sx1 * sw0;
                y11 += sx1 * sw1;
                y20 += sx2 * sw0;
                y21 += sx2 * sw1;
                y30 += sx3 * sw0;
                y31 += sx3 * sw1;
                kk += 1;
            }

            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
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
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            let y0 = unsafe { dot_f32_avx2(x0, w0, k) } + b0;
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            let y1 = unsafe { dot_f32_avx2(x0, w1, k) } + b1;
            unsafe {
                *out_ptr.add(mi * n + ni) = y0;
                *out_ptr.add(mi * n + ni + 1) = y1;
            }
            mi += 1;
        }
        ni += 2;
    }

    if ni < n_end {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
        let w0 = unsafe { w_ptr.add(ni * k) };
        let b0 = bias.map_or(0.0, |bp| unsafe { *bp.add(ni) });
        for mi in 0..m {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            let x0 = unsafe { x_ptr.add(mi * k) };
            let y0 = unsafe { dot_f32_avx2(x0, w0, k) } + b0;
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `linear_f32_avx2_tile`.
            unsafe { *out_ptr.add(mi * n + ni) = y0 };
        }
    }
}

/// Computes `out[m, n] = x[m, k] @ w[n, k]^T + bias[n]` for `f32` weights.
pub fn linear_f32(
    pool: &CpuPool,
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let min_x = m.checked_mul(k).expect("linear_f32 x size overflow");
    let min_w = n.checked_mul(k).expect("linear_f32 w size overflow");
    let min_out = m.checked_mul(n).expect("linear_f32 out size overflow");
    assert!(x.len() >= min_x, "x buffer too short");
    assert!(w.len() >= min_w, "w buffer too short");
    assert!(out.len() >= min_out, "out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }
    let _op = crate::op_profile::scope("linear_f32", m, n, k);

    #[cfg(target_arch = "aarch64")]
    {
        neon::linear_f32_neon_dispatch(pool, x, w, bias, m, k, n, out);
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        let x_ptr = SendConstPtr(x.as_ptr());
        let w_ptr = SendConstPtr(w.as_ptr());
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
            if use_avx2_fma {
                // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                unsafe {
                    linear_f32_avx2_tile(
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
            for ni in n0..n_end {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let wr = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
                let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
                for mi in 0..m {
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let xr = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                    unsafe { *out_ptr.as_ptr().add(mi * n + ni) = dot_f32_scalar(xr, wr) + bv };
                }
            }
        });
    }
}

/// Computes `out[m, n] = x[m, k] @ f16(w_f16[n, k])^T + bias[n]`.
pub fn linear_f16(
    pool: &CpuPool,
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let min_x = m.checked_mul(k).expect("linear_f16 x size overflow");
    let min_w = n.checked_mul(k).expect("linear_f16 w size overflow");
    let min_out = m.checked_mul(n).expect("linear_f16 out size overflow");
    assert!(x.len() >= min_x, "x buffer too short");
    assert!(w_f16.len() >= min_w, "w_f16 buffer too short");
    assert!(out.len() >= min_out, "out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::linear_f16_fast::linear_f16_fast(pool, x, w_f16, bias, m, k, n, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _op = crate::op_profile::scope("linear_f16", m, n, k);

        let x_ptr = SendConstPtr(x.as_ptr());
        let w_ptr = SendConstPtr(w_f16.as_ptr());
        let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
        let out_ptr = SendMutPtr(out.as_mut_ptr());

        let min_n = if m.saturating_mul(n).saturating_mul(k) < 64 * 1024 {
            n
        } else {
            4
        };
        pool.parallel_for(n, min_n, |n0, n1| {
            for ni in n0..n1 {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(ni) });
                let w_row = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
                for mi in 0..m {
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let x_row =
                        unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                    let mut acc = 0.0f32;
                    for i in 0..k {
                        acc += x_row[i] * f16_to_f32(w_row[i]);
                    }
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
                }
            }
        });
    }
}

/// Computes `out[m, n] = x[m, k] @ bf16(w_bf16[n, k])^T + bias[n]`.
pub fn linear_bf16(
    pool: &CpuPool,
    x: &[f32],
    w_bf16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let min_x = m.checked_mul(k).expect("linear_bf16 x size overflow");
    let min_w = n.checked_mul(k).expect("linear_bf16 w size overflow");
    let min_out = m.checked_mul(n).expect("linear_bf16 out size overflow");
    assert!(x.len() >= min_x, "x buffer too short");
    assert!(w_bf16.len() >= min_w, "w_bf16 buffer too short");
    assert!(out.len() >= min_out, "out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n);
    }
    if m == 0 || n == 0 {
        return;
    }

    let x_ptr = SendConstPtr(x.as_ptr());
    let w_ptr = SendConstPtr(w_bf16.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    let min_n = if m.saturating_mul(n).saturating_mul(k) < 64 * 1024 {
        n
    } else {
        4
    };
    pool.parallel_for(n, min_n, |n0, n1| {
        for ni in n0..n1 {
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(ni) });
            let w_row = unsafe { std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * k), k) };
            for mi in 0..m {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let x_row = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(mi * k), k) };
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x_row[i] * bf16_to_f32(w_row[i]);
                }
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = acc + bv };
            }
        }
    });
}

// ============================================================================
// Embeddings
// ============================================================================

/// Dequantize one row of a `Q8_0` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_q8_0(w_q8: &[u8], token_id: usize, dim: usize, out: &mut [f32]) {
    assert_eq!(dim % Q8_0_BLOCK_ELEMS, 0, "dim must be a multiple of 32");
    assert!(out.len() >= dim);
    let nb = dim / Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let start = token_id * row_bytes;
    let row = &w_q8[start..start + row_bytes];
    for b in 0..nb {
        let blk = &row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            dst[i] = f32::from(blk[2 + i] as i8) * d;
        }
    }
}

/// Copy one row of an `f32` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_f32(w: &[f32], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let start = token_id * dim;
    out[..dim].copy_from_slice(&w[start..start + dim]);
}

/// Dequantize one row of an `f16` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_f16(w_f16: &[u16], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let row = &w_f16[token_id * dim..(token_id + 1) * dim];
    for (dst, &bits) in out[..dim].iter_mut().zip(row.iter()) {
        *dst = f16_to_f32(bits);
    }
}

/// Dequantize one row of a `bf16` embedding table `[vocab, dim]` into `out`.
pub fn embed_lookup_bf16(w_bf16: &[u16], token_id: usize, dim: usize, out: &mut [f32]) {
    assert!(out.len() >= dim);
    let row = &w_bf16[token_id * dim..(token_id + 1) * dim];
    for (dst, &bits) in out[..dim].iter_mut().zip(row.iter()) {
        *dst = bf16_to_f32(bits);
    }
}
