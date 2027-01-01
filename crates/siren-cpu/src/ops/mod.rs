//! Normalization, activation, resize, interleave, and reflect-padding kernels.
//!
//! Every operation provides a plain scalar reference (`*_plain`) alongside
//! runtime-dispatched `x86_64` AVX2+FMA and `aarch64` NEON implementations.

#[derive(Clone, Copy)]
pub(super) struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint channel ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint channel ranges guarded by the enclosing `parallel_for`.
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

// ============================================================================
// Shared helpers
// ============================================================================

/// Reflect an arbitrary signed index into `0..len` without panicking even
/// when `len == 1` or padding exceeds `len`.
#[inline]
pub(super) fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

mod activations;
mod math_simd;
mod norm;
mod shape;

pub use activations::{
    add_inplace_par, add_scale_inplace_par, gelu_tanh_inplace, gelu_tanh_inplace_plain,
    leaky_relu_inplace, leaky_relu_inplace_par, leaky_relu_inplace_plain, scale_inplace_par,
    snake_1d_inplace, snake_1d_inplace_par, snake_1d_inplace_plain,
};
pub use norm::{
    ada_layer_norm_f32, ada_layer_norm_f32_plain, adain_1d_f32, adain_1d_f32_par,
    adain_1d_f32_plain, adain_snake_1d_f32, adain_snake_1d_f32_par, instance_norm_1d_f32,
    instance_norm_1d_f32_plain, layer_norm_f32, layer_norm_f32_plain, layer_norm_inplace,
    layer_norm_inplace_plain,
};
pub use shape::{
    interleave_1d, interleave_1d_plain, reflect_pad_1d, reflect_pad_1d_plain, resize_linear_1d,
    resize_linear_1d_plain, resize_nearest_1d, resize_nearest_1d_plain,
};

#[cfg(target_arch = "aarch64")]
// SAFETY: `fcvtl`/`fcvtl2` are mandatory ARMv8.0 AdvSIMD instructions; caller guarantees
// `src.len() == dst.len()`.
unsafe fn f16_slice_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n` for both `sp` and `dp`.
        unsafe {
            let r0 = vld1q_u16(sp.add(i));
            let r1 = vld1q_u16(sp.add(i + 8));
            let lo0: float32x4_t;
            let hi0: float32x4_t;
            let lo1: float32x4_t;
            let hi1: float32x4_t;
            core::arch::asm!(
                "fcvtl  {lo0:v}.4s, {r0:v}.4h",
                "fcvtl2 {hi0:v}.4s, {r0:v}.8h",
                "fcvtl  {lo1:v}.4s, {r1:v}.4h",
                "fcvtl2 {hi1:v}.4s, {r1:v}.8h",
                r0 = in(vreg) r0,
                r1 = in(vreg) r1,
                lo0 = out(vreg) lo0,
                hi0 = out(vreg) hi0,
                lo1 = out(vreg) lo1,
                hi1 = out(vreg) hi1,
                options(pure, nomem, nostack),
            );
            vst1q_f32(dp.add(i), lo0);
            vst1q_f32(dp.add(i + 4), hi0);
            vst1q_f32(dp.add(i + 8), lo1);
            vst1q_f32(dp.add(i + 12), hi1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for both `sp` and `dp`.
        unsafe {
            let r = vld1q_u16(sp.add(i));
            let lo: float32x4_t;
            let hi: float32x4_t;
            core::arch::asm!(
                "fcvtl  {lo:v}.4s, {r:v}.4h",
                "fcvtl2 {hi:v}.4s, {r:v}.8h",
                r = in(vreg) r,
                lo = out(vreg) lo,
                hi = out(vreg) hi,
                options(pure, nomem, nostack),
            );
            vst1q_f32(dp.add(i), lo);
            vst1q_f32(dp.add(i + 4), hi);
        }
        i += 8;
    }
    while i < n {
        dst[i] = siren_core::gguf::quant::f16_to_f32(src[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
// SAFETY: Caller enables AVX+F16C and guarantees `src.len() == dst.len()`.
unsafe fn f16_slice_to_f32_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` for both `sp` and `dp`.
        unsafe {
            let h = _mm_loadu_si128(sp.add(i).cast::<__m128i>());
            let f = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dp.add(i), f);
        }
        i += 8;
    }
    while i < n {
        dst[i] = siren_core::gguf::quant::f16_to_f32(src[i]);
        i += 1;
    }
}

/// Convert an IEEE 754 binary16 slice (`u16` bit patterns) into `f32`, reusing `dst` capacity.
///
/// Uses ARMv8.0 NEON `fcvtl`/`fcvtl2` on `aarch64` and `AVX`+`F16C` (`_mm256_cvtph_ps`) on
/// `x86_64`, matching `siren_core::gguf::quant::f16_to_f32` bit-for-bit on all non-NaN values
/// and preserving NaN classification.
pub fn f16_slice_to_f32(src: &[u16], dst: &mut Vec<f32>) {
    if dst.len() != src.len() {
        dst.resize(src.len(), 0.0);
    }
    if src.is_empty() {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON `fcvtl`/`fcvtl2` is baseline on aarch64 and `dst.len() == src.len()`.
        unsafe { f16_slice_to_f32_neon(src, dst) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        // SAFETY: Runtime check verified F16C+AVX support and `dst.len() == src.len()`.
        unsafe { f16_slice_to_f32_f16c(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = siren_core::gguf::quant::f16_to_f32(s);
    }
}

#[cfg(test)]
mod f16_unpack_tests {
    use super::f16_slice_to_f32;
    use siren_core::gguf::quant::f16_to_f32;

    #[test]
    fn f16_slice_to_f32_matches_scalar_all_65536() {
        let all: Vec<u16> = (0u32..=65535).map(|x| x as u16).collect();
        let mut dst = Vec::new();
        for &len in &[0usize, 1, 7, 9, 17, 65536] {
            f16_slice_to_f32(&all[..len], &mut dst);
            assert_eq!(dst.len(), len);
            for (i, (&bits, &got)) in all[..len].iter().zip(dst.iter()).enumerate() {
                let want = f16_to_f32(bits);
                if want.is_nan() {
                    assert!(
                        got.is_nan(),
                        "expected NaN for bits=0x{bits:04x} (len={len}, i={i}), got={got}"
                    );
                } else {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "mismatch for bits=0x{bits:04x} (len={len}, i={i}): got={got} (0x{:08x}) want={want} (0x{:08x})",
                        got.to_bits(),
                        want.to_bits()
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
