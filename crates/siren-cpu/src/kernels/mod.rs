// Adapted from Roar (MIT)

#[derive(Clone, Copy)]
pub(super) struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    pub(super) fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(super) struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    pub(super) fn as_ptr(&self) -> *const T {
        self.0
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
pub(super) unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum);
    let sums = _mm_add_ps(sum, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Fast degree-5 minimax approximation of `exp(x)` for AVX2+FMA.
/// Clamps input to `[-88.0, 88.0]`; max relative error vs `f32::exp` is `< 1e-6`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
pub(super) unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let lo = _mm256_set1_ps(-88.0);
    let hi = _mm256_set1_ps(88.0);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);

    let log2e = _mm256_set1_ps(std::f32::consts::LOG2_E);
    let ln2_hi = _mm256_set1_ps(0.693_145_75);
    let ln2_lo = _mm256_set1_ps(1.428_606_8e-6);

    let t = _mm256_mul_ps(xc, log2e);
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(t);
    // Cody-Waite range reduction: r = x - n * ln(2), |r| <= ln(2)/2
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    // Degree-5 Taylor/minimax polynomial for exp(r) on [-ln(2)/2, ln(2)/2]
    let c5 = _mm256_set1_ps(1.0 / 120.0);
    let c4 = _mm256_set1_ps(1.0 / 24.0);
    let c3 = _mm256_set1_ps(1.0 / 6.0);
    let c2 = _mm256_set1_ps(0.5);
    let c1 = _mm256_set1_ps(1.0);
    let mut p = _mm256_fmadd_ps(c5, r, c4);
    p = _mm256_fmadd_ps(p, r, c3);
    p = _mm256_fmadd_ps(p, r, c2);
    p = _mm256_fmadd_ps(p, r, c1);
    p = _mm256_fmadd_ps(p, r, c1);

    // Reconstruct 2^n via IEEE-754 exponent bits.
    let ni = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(ni));
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
pub(super) unsafe fn sigmoid_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    // SAFETY: Target feature and buffer bounds are guaranteed by `sigmoid_ps_avx2` preconditions.
    let e = unsafe { exp_ps_avx2(neg_x) };
    _mm256_div_ps(one, _mm256_add_ps(one, e))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2 and FMA.
pub(super) unsafe fn silu_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
    // SAFETY: Target feature and buffer bounds are guaranteed by `silu_ps_avx2` preconditions.
    let e = unsafe { exp_ps_avx2(neg_x) };
    _mm256_div_ps(x, _mm256_add_ps(one, e))
}

/// Deinterleave 16 contiguous floats `[v0, v1]` into `(evens, odds)`.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2.
pub(super) unsafe fn deinterleave_8x2_ps(
    v0: std::arch::x86_64::__m256,
    v1: std::arch::x86_64::__m256,
) -> (std::arch::x86_64::__m256, std::arch::x86_64::__m256) {
    use std::arch::x86_64::*;
    let ev_mix = _mm256_shuffle_ps::<0x88>(v0, v1);
    let od_mix = _mm256_shuffle_ps::<0xDD>(v0, v1);
    let ev = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(ev_mix)));
    let od = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(od_mix)));
    (ev, od)
}

#[inline]
pub(super) fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `a` and `b` are readable for `len` f32 elements.
pub(super) unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `dot_f32_avx2` preconditions.
        let va0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `dot_f32_avx2` preconditions.
        let va1 = unsafe { _mm256_loadu_ps(a.add(i + 8)) };
        let vb1 = unsafe { _mm256_loadu_ps(b.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        i += 16;
    }
    if i + 8 <= len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `dot_f32_avx2` preconditions.
        let va0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        let vb0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        i += 8;
    }
    // SAFETY: Target feature and buffer bounds are guaranteed by `dot_f32_avx2` preconditions.
    let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
    while i < len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `dot_f32_avx2`.
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and guarantees `dst` is writable and `src` is readable for `len` f32 elements without aliasing.
pub(super) unsafe fn axpy_f32_avx2(dst: *mut f32, src: *const f32, scale: f32, len: usize) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `axpy_f32_avx2` preconditions.
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `axpy_f32_avx2` preconditions.
        let d1 = unsafe { _mm256_loadu_ps(dst.add(i + 8)) };
        let s1 = unsafe { _mm256_loadu_ps(src.add(i + 8)) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `axpy_f32_avx2`.
        unsafe {
            _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(s0, vs, d0));
            _mm256_storeu_ps(dst.add(i + 8), _mm256_fmadd_ps(s1, vs, d1));
        }
        i += 16;
    }
    while i + 8 <= len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `axpy_f32_avx2` preconditions.
        let d0 = unsafe { _mm256_loadu_ps(dst.add(i)) };
        let s0 = unsafe { _mm256_loadu_ps(src.add(i)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `axpy_f32_avx2` preconditions.
        unsafe { _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(s0, vs, d0)) };
        i += 8;
    }
    while i < len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `axpy_f32_avx2`.
        unsafe { *dst.add(i) += *src.add(i) * scale };
        i += 1;
    }
}

#[inline]
pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

mod activations;
mod attention;
mod conv2d;
mod conv_pw_dw;
mod linear_float;
mod linear_q8;
#[cfg(target_arch = "x86_64")]
mod linear_q8_avx2;

pub use activations::{
    add_scaled_inplace, apply_rope_neox_inplace, fill_rope_tables, glu_rows,
    rms_norm_heads_inplace, rms_norm_inplace, rms_norm_rows, silu_inplace, softmax_inplace,
    swiglu_split_into,
};
pub use attention::{decoder_cross_attn, decoder_self_attn_gqa, encoder_mha};
pub use conv_pw_dw::{conv2d_pw1x1_f32_nchw, depthwise_conv1d_bn_silu};
pub use conv2d::{conv2d_dw_f32_nchw, conv2d_f32_nchw};
#[cfg(target_arch = "aarch64")]
pub use linear_float::self_check_linear_float_arm;
pub use linear_float::{
    embed_lookup_bf16, embed_lookup_f16, embed_lookup_f32, embed_lookup_q8_0, linear_bf16,
    linear_f16, linear_f32,
};
#[cfg(target_arch = "aarch64")]
pub use linear_q8::self_check_linear_q8_arm;
pub use linear_q8::{QuantizedMatrix, linear_q8_0, linear_q8_0_prequant, quantize_matrix_q8_0};

#[cfg(test)]
mod tests;
