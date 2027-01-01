use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, f16_to_f32};

use crate::pool::CpuPool;

#[cfg(target_arch = "aarch64")]
#[path = "linear_q8_neon.rs"]
mod neon;
#[cfg(target_arch = "aarch64")]
#[allow(unused_imports)] // Re-export via kernels/mod.rs for phone self-test.
pub use neon::self_check_linear_q8_arm;

#[cfg(target_arch = "x86_64")]
use super::linear_q8_avx2::{linear_q8_0_avx2_gemm_tile, linear_q8_0_avx2_gemv_4rows};
use super::{SendConstPtr, SendMutPtr};

/// Pre-quantized `[m, k]` activation matrix (`k % 32 == 0`) with split
/// `scales` (`[m * (k / 32)]`) and `qs` (`[m * k]`) so each 32-element block
/// can be loaded directly with AVX2/NEON without decoding `f16` scales.
#[derive(Debug, Clone, Default)]
pub struct QuantizedMatrix {
    pub m: usize,
    pub k: usize,
    pub scales: Vec<f32>,
    pub qs: Vec<i8>,
}

impl QuantizedMatrix {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(m: usize, k: usize) -> Self {
        let nb = k / Q8_0_BLOCK_ELEMS;
        let scales_cap = m.checked_mul(nb).expect("scales capacity overflow");
        let qs_cap = m.checked_mul(k).expect("qs capacity overflow");
        Self {
            m: 0,
            k: 0,
            scales: Vec::with_capacity(scales_cap),
            qs: Vec::with_capacity(qs_cap),
        }
    }

    pub fn resize_for(&mut self, m: usize, k: usize) {
        assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
        let nb = k / Q8_0_BLOCK_ELEMS;
        let scales_len = m.checked_mul(nb).expect("scales size overflow");
        let qs_len = m.checked_mul(k).expect("qs size overflow");
        self.m = m;
        self.k = k;
        self.scales.resize(scales_len, 0.0);
        self.qs.resize(qs_len, 0);
    }
}

/// Scalar Q8_0 row quantization matching AVX2 and NEON round-half-to-even semantics.
/// Caller guarantees finite inputs (`src` has no NaN/Inf) and `src.len() % 32 == 0`.
#[inline]
pub(super) fn quantize_row_q8_0_scalar(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    for b in 0..nb {
        let s = &src[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        scales[b] = d;
        let q = &mut qs[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            q[i] = (s[i] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2 and sizes `scales`/`qs` for `src.len() / Q8_0_BLOCK_ELEMS` blocks.
unsafe fn quantize_row_q8_0_avx2(src: &[f32], scales: &mut [f32], qs: &mut [i8]) {
    use std::arch::x86_64::*;

    let nb = src.len() / Q8_0_BLOCK_ELEMS;
    let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
    let neg127 = _mm256_set1_ps(-127.0);
    let pos127 = _mm256_set1_ps(127.0);

    for b in 0..nb {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `quantize_row_q8_0_avx2`.
        let s_ptr = unsafe { src.as_ptr().add(b * Q8_0_BLOCK_ELEMS) };
        let v0 = unsafe { _mm256_loadu_ps(s_ptr) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `quantize_row_q8_0_avx2` preconditions.
        let v1 = unsafe { _mm256_loadu_ps(s_ptr.add(8)) };
        let v2 = unsafe { _mm256_loadu_ps(s_ptr.add(16)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `quantize_row_q8_0_avx2` preconditions.
        let v3 = unsafe { _mm256_loadu_ps(s_ptr.add(24)) };

        let m0 = _mm256_max_ps(_mm256_and_ps(v0, abs_mask), _mm256_and_ps(v1, abs_mask));
        let m1 = _mm256_max_ps(_mm256_and_ps(v2, abs_mask), _mm256_and_ps(v3, abs_mask));
        let mx = _mm256_max_ps(m0, m1);
        let hi128 = _mm256_extractf128_ps(mx, 1);
        let mut m128 = _mm_max_ps(_mm256_castps256_ps128(mx), hi128);
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        let amax = _mm_cvtss_f32(m128);

        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `quantize_row_q8_0_avx2`.
        unsafe { *scales.get_unchecked_mut(b) = d };

        let inv = _mm256_set1_ps(id);
        let r0 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(v0, inv),
                ),
                neg127,
            ),
            pos127,
        ));
        let r1 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(v1, inv),
                ),
                neg127,
            ),
            pos127,
        ));
        let r2 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(v2, inv),
                ),
                neg127,
            ),
            pos127,
        ));
        let r3 = _mm256_cvtps_epi32(_mm256_min_ps(
            _mm256_max_ps(
                _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm256_mul_ps(v3, inv),
                ),
                neg127,
            ),
            pos127,
        ));

        // Note: `_mm256_packs_epi32` packs within 128-bit lanes, so fix order
        // with permutevar8x32 / permute4x64 to stay contiguous 0..31.
        let p01 = _mm256_packs_epi32(r0, r1);
        let p23 = _mm256_packs_epi32(r2, r3);
        let p0123 = _mm256_packs_epi16(p01, p23);
        // Lane order after two in-lane packs is:
        // [0..4, 8..12, 16..20, 24..28 | 4..8, 12..16, 20..24, 28..32] (32-bit words).
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let ordered = _mm256_permutevar8x32_epi32(p0123, perm);

        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `quantize_row_q8_0_avx2`.
        let q_ptr = unsafe { qs.as_mut_ptr().add(b * Q8_0_BLOCK_ELEMS).cast::<__m256i>() };
        unsafe { _mm256_storeu_si256(q_ptr, ordered) };
    }
}

/// Quantize `[m, k]` f32 activation matrix into split Q8_0 buffers inside `dst`.
pub fn quantize_matrix_q8_0(
    pool: &CpuPool,
    x: &[f32],
    m: usize,
    k: usize,
    dst: &mut QuantizedMatrix,
) {
    assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
    let x_len = m.checked_mul(k).expect("x size overflow");
    assert!(x.len() >= x_len, "x buffer too short");
    dst.resize_for(m, k);
    let _op = crate::op_profile::scope("quantize_q8_0", m, 0, k);
    let nb = k / Q8_0_BLOCK_ELEMS;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");

    let x_ptr = SendConstPtr(x.as_ptr());
    let s_ptr = SendMutPtr(dst.scales.as_mut_ptr());
    let q_ptr = SendMutPtr(dst.qs.as_mut_ptr());

    let min_chunk = if m >= 16 { 4 } else { m.max(1) };
    pool.parallel_for(m, min_chunk, |r0, r1| {
        for r in r0..r1 {
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let src = unsafe { std::slice::from_raw_parts(x_ptr.as_ptr().add(r * k), k) };
            let sc = unsafe { std::slice::from_raw_parts_mut(s_ptr.as_ptr().add(r * nb), nb) };
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let qs = unsafe { std::slice::from_raw_parts_mut(q_ptr.as_ptr().add(r * k), k) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                // SAFETY: CPU feature was checked at runtime and all buffer lengths were validated above.
                unsafe { quantize_row_q8_0_avx2(src, sc, qs) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64 and all buffer lengths were validated above.
                unsafe { neon::quantize_row_q8_0_neon(src, sc, qs) };
                continue;
            }
            #[allow(unreachable_code)]
            quantize_row_q8_0_scalar(src, sc, qs);
        }
    });
}

// ============================================================================
// Linear / MatMul: Q8_0
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
fn f16_lut() -> &'static [f32] {
    use std::sync::OnceLock;
    static LUT: OnceLock<&'static [f32]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = vec![0.0f32; 65536];
        for (i, slot) in table.iter_mut().enumerate() {
            *slot = f16_to_f32(i as u16);
        }
        Box::leak(table.into_boxed_slice())
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
// SAFETY: Caller guarantees `blk` has 2 readable bytes and `lut` holds 65536 f32 entries.
pub(super) unsafe fn read_q8_scale_lut(blk: *const u8, lut: *const f32) -> f32 {
    let bits = unsafe { (blk as *const u16).read_unaligned() };
    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `read_q8_scale_lut`.
    unsafe { *lut.add(usize::from(bits)) }
}

/// Scalar Q8_0 x Q8_0 row dot product (exact reference for SIMD tests).
#[inline]
pub(super) fn dot_q8_0_q8_0_scalar(x_scales: &[f32], x_qs: &[i8], w_row: &[u8], nb: usize) -> f32 {
    let mut acc = 0.0f32;
    for b in 0..nb {
        let blk = &w_row[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dx = x_scales[b];
        let xq = &x_qs[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut isum = 0i32;
        for i in 0..Q8_0_BLOCK_ELEMS {
            isum += i32::from(blk[2 + i] as i8) * i32::from(xq[i]);
        }
        acc += (isum as f32) * (dw * dx);
    }
    acc
}

/// Exact Q8_0 block dot product using `cvtepi8_epi16` + `_mm256_madd_epi16`.
/// Branchless, 100% exact for all `i8` values including `-128`, and faster
/// than `maddubs` + `sign` on Zen 3 (avoids `vpsignb` ALU contention and
/// `-128` fixup branching).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
pub(super) unsafe fn q8_dot_block_cvtepi8(
    w_lo: std::arch::x86_64::__m256i,
    w_hi: std::arch::x86_64::__m256i,
    x_lo: std::arch::x86_64::__m256i,
    x_hi: std::arch::x86_64::__m256i,
) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    _mm256_add_epi32(_mm256_madd_epi16(w_lo, x_lo), _mm256_madd_epi16(w_hi, x_hi))
}

/// Matrix multiply using a pre-quantized `QuantizedMatrix` activation buffer
/// and GGUF `Q8_0` row-major weights `[n, k]`.
pub fn linear_q8_0_prequant(
    pool: &CpuPool,
    xq: &QuantizedMatrix,
    w_q8: &[u8],
    bias: Option<&[f32]>,
    n: usize,
    out: &mut [f32],
) {
    let m = xq.m;
    let k = xq.k;
    assert_eq!(k % Q8_0_BLOCK_ELEMS, 0, "k must be a multiple of 32");
    let nb = k / Q8_0_BLOCK_ELEMS;
    let min_scales = m.checked_mul(nb).expect("scales size overflow");
    let min_qs = m.checked_mul(k).expect("qs size overflow");
    let row_bytes = nb
        .checked_mul(Q8_0_BLOCK_BYTES)
        .expect("w_q8 row_bytes overflow");
    let min_w = n.checked_mul(row_bytes).expect("w_q8 size overflow");
    let min_out = m.checked_mul(n).expect("out size overflow");
    assert!(xq.scales.len() >= min_scales, "xq.scales buffer too short");
    assert!(xq.qs.len() >= min_qs, "xq.qs buffer too short");
    assert!(w_q8.len() >= min_w, "w_q8 buffer too short");
    assert!(out.len() >= min_out, "out buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= n, "bias buffer too short");
    }
    if m == 0 || n == 0 {
        return;
    }
    let _op = crate::op_profile::scope("linear_q8_0", m, n, k);

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(target_arch = "x86_64")]
    let lut_ptr = SendConstPtr(if use_avx2_fma {
        f16_lut().as_ptr()
    } else {
        std::ptr::null()
    });
    #[cfg(target_arch = "aarch64")]
    let use_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(target_arch = "aarch64")]
    let use_i8mm = use_dotprod && std::arch::is_aarch64_feature_detected!("i8mm");

    let xs_ptr = SendConstPtr(xq.scales.as_ptr());
    let xq_ptr = SendConstPtr(xq.qs.as_ptr());
    let w_ptr = SendConstPtr(w_q8.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Parallelize across output rows `n` in chunks of 4 (for GEMV) or 2 (for GEMM).
    let work_bytes = m.saturating_mul(n).saturating_mul(k);
    let min_n = if work_bytes < 64 * 1024 {
        n
    } else if m == 1 {
        16
    } else {
        4
    };

    let n_groups = n.div_ceil(4);
    let min_groups = min_n.div_ceil(4).max(1);

    pool.parallel_for(n_groups, min_groups, |g0, g1| {
        let n0 = g0 * 4;
        let n_end = (g1 * 4).min(n);
        if n0 >= n_end {
            return;
        }
        let bp = b_ptr.map(|p| p.as_ptr());

        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            if m == 1 {
                // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                unsafe {
                    linear_q8_0_avx2_gemv_4rows(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        lut_ptr.as_ptr(),
                        bp,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else {
                // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                unsafe {
                    linear_q8_0_avx2_gemm_tile(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        lut_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            }
            return;
        }

        #[cfg(target_arch = "aarch64")]
        {
            if m == 1 {
                if use_dotprod {
                    // SAFETY: `dotprod` detected above; buffer bounds validated and worker range is disjoint.
                    unsafe {
                        neon::linear_q8_0_dotprod_gemv_4rows(
                            xs_ptr.as_ptr(),
                            xq_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            nb,
                            n0,
                            n_end,
                            out_ptr.as_ptr(),
                        );
                    }
                } else {
                    // SAFETY: NEON is baseline on aarch64; buffer bounds validated and worker range is disjoint.
                    unsafe {
                        neon::linear_q8_0_neon_gemv_4rows(
                            xs_ptr.as_ptr(),
                            xq_ptr.as_ptr(),
                            w_ptr.as_ptr(),
                            bp,
                            nb,
                            n0,
                            n_end,
                            out_ptr.as_ptr(),
                        );
                    }
                }
            } else if use_i8mm {
                // SAFETY: `i8mm` and `dotprod` detected above; buffer bounds validated and worker range is disjoint.
                unsafe {
                    neon::linear_q8_0_i8mm_gemm_tile(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else if use_dotprod {
                // SAFETY: `dotprod` detected above; buffer bounds validated and worker range is disjoint.
                unsafe {
                    neon::linear_q8_0_dotprod_gemm_tile(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            } else {
                // SAFETY: NEON is baseline on aarch64; buffer bounds validated and worker range is disjoint.
                unsafe {
                    neon::linear_q8_0_neon_gemm_tile(
                        xs_ptr.as_ptr(),
                        xq_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        bp,
                        m,
                        k,
                        n,
                        nb,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            }
            return;
        }

        #[allow(unreachable_code)]
        for ni in n0..n_end {
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            let w_row = unsafe {
                std::slice::from_raw_parts(w_ptr.as_ptr().add(ni * row_bytes), row_bytes)
            };
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            let bv = bp.map_or(0.0, |p| unsafe { *p.add(ni) });
            for mi in 0..m {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let xs = unsafe { std::slice::from_raw_parts(xs_ptr.as_ptr().add(mi * nb), nb) };
                let xqs = unsafe { std::slice::from_raw_parts(xq_ptr.as_ptr().add(mi * k), k) };
                let val = dot_q8_0_q8_0_scalar(xs, xqs, w_row, nb) + bv;
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                unsafe { *out_ptr.as_ptr().add(mi * n + ni) = val };
            }
        }
    });
}

/// Computes `out[m, n] = x[m, k] @ dequant(w_q8[n, k])^T + bias[n]`.
pub fn linear_q8_0(
    pool: &CpuPool,
    x: &[f32],
    w_q8: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    let mut xq = QuantizedMatrix::new();
    quantize_matrix_q8_0(pool, x, m, k, &mut xq);
    linear_q8_0_prequant(pool, &xq, w_q8, bias, n, out);
}
