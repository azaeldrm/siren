//! Unitary Overlap-Save `RFFT-64` / `IRFFT-64` (`k = 7, 11`), L1-tiled 16-block
//! (`4×4`) NEON transforms, vectorized `k`-tap direct DFT for 3-mul Gauss complex
//! multiplication, and streaming per-bin L2-hot driver.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::gemm::FP16_K_CHUNK_RFFT;
#[cfg(target_arch = "aarch64")]
use super::gemm::{
    gemm_aarch64_real_prepacked, pack_x_f16_3mul_aarch64, pack_x_f16_scaled_aarch64,
    pack_x_f32_aarch64, quantize_packed_f32_to_f16_aarch64,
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

pub(super) const FFT_N: usize = 64;
pub(super) const FFT_HALF: usize = FFT_N / 2;
pub(super) const FFT_BINS: usize = FFT_HALF + 1; // 33 bins: 0..=32 (0 and 32 are real)

// ============================================================================
// Pure-Rust 1D RFFT-64 plan (radix-2/4 DIT 32-pt complex FFT + real unpack/pack)
// ============================================================================

#[derive(Clone)]
pub(super) struct Rfft64Plan {
    /// Twiddles for 32-point complex FFT stages: `W_32^k = exp(-2*pi*i*k/32)`.
    w32_re: [f32; 16],
    w32_im: [f32; 16],
    /// Twiddles for 64-point real-to-complex unpack: `W_64^k = exp(-2*pi*i*k/64)`.
    w64_re: [f32; 16],
    w64_im: [f32; 16],
    /// Bit-reversal permutation for N = 32.
    bitrev32: [u8; 32],
}

impl Rfft64Plan {
    pub(super) fn new() -> Self {
        let mut w32_re = [0.0f32; 16];
        let mut w32_im = [0.0f32; 16];
        for k in 0..16 {
            let ang = -2.0 * PI * (k as f64) / 32.0;
            w32_re[k] = ang.cos() as f32;
            w32_im[k] = ang.sin() as f32;
        }
        let mut w64_re = [0.0f32; 16];
        let mut w64_im = [0.0f32; 16];
        for k in 0..16 {
            let ang = -2.0 * PI * (k as f64) / 64.0;
            w64_re[k] = ang.cos() as f32;
            w64_im[k] = ang.sin() as f32;
        }
        let mut bitrev32 = [0u8; 32];
        for (i, slot) in bitrev32.iter_mut().enumerate() {
            *slot = ((i as u8).reverse_bits() >> 3) & 31;
        }
        Self {
            w32_re,
            w32_im,
            w64_re,
            w64_im,
            bitrev32,
        }
    }

    /// Unitary `1/sqrt(64) = 1/8` forward 64-point real FFT (`x[0..64] -> re[0..33], im[0..33]`).
    #[inline]
    pub(super) fn forward_unitary(
        &self,
        x: &[f32; FFT_N],
        re: &mut [f32; FFT_BINS],
        im: &mut [f32; FFT_BINS],
    ) {
        const SCALE: f32 = 0.125; // 1/sqrt(64)
        let mut ar = [0.0f32; FFT_HALF];
        let mut ai = [0.0f32; FFT_HALF];

        // Pack even/odd samples into 32-point complex array with bit-reversal.
        for i in 0..FFT_HALF {
            let j = self.bitrev32[i] as usize;
            ar[i] = x[2 * j];
            ai[i] = x[2 * j + 1];
        }

        // 32-point complex forward FFT.
        self.cfft32_inplace(&mut ar, &mut ai, false);

        // Unpack 64-point real FFT bins 0..=32.
        let z0r = ar[0];
        let z0i = ai[0];
        re[0] = (z0r + z0i) * SCALE;
        im[0] = 0.0;
        re[FFT_HALF] = (z0r - z0i) * SCALE;
        im[FFT_HALF] = 0.0;

        // Bin 16 (half of 32): Z[16] = ar[16] + i*ai[16], W_64^16 = -i
        // E = Z[16] + conj(Z[16]) = 2*ar[16] -> /2 = ar[16]
        // O = (Z[16] - conj(Z[16])) / (2i) = ai[16]
        // X[16] = E + (-i)*O = ar[16] - i*ai[16]
        re[16] = ar[16] * SCALE;
        im[16] = -ai[16] * SCALE;

        for k in 1..16 {
            let km = FFT_HALF - k;
            let er = 0.5 * (ar[k] + ar[km]);
            let ei = 0.5 * (ai[k] - ai[km]);
            let or_ = 0.5 * (ai[k] + ai[km]);
            let oi = 0.5 * (ar[km] - ar[k]);

            let wr = self.w64_re[k];
            let wi = self.w64_im[k];
            let tr = wr * or_ - wi * oi;
            let ti = wr * oi + wi * or_;

            re[k] = (er + tr) * SCALE;
            im[k] = (ei + ti) * SCALE;
            re[km] = (er - tr) * SCALE;
            im[km] = (ti - ei) * SCALE;
        }
    }

    /// Unitary `1/sqrt(64) = 1/8` inverse 64-point real FFT (`re[0..33], im[0..33] -> out[0..64]`).
    #[inline]
    pub(super) fn inverse_unitary(
        &self,
        re: &[f32; FFT_BINS],
        im: &[f32; FFT_BINS],
        out: &mut [f32; FFT_N],
    ) {
        const SCALE: f32 = 0.125; // 1/sqrt(64); forward (1/8) * inverse (1/8) = 1/64
        let mut ar = [0.0f32; FFT_HALF];
        let mut ai = [0.0f32; FFT_HALF];

        // Pack conjugate-symmetric bins into 32-point complex inverse input.
        //   Z[0] = (X[0] + X[32]) + i*(X[0] - X[32])
        let zr0 = re[0] + re[FFT_HALF];
        let zi0 = re[0] - re[FFT_HALF];

        let mut ur = [0.0f32; FFT_HALF];
        let mut ui = [0.0f32; FFT_HALF];
        ur[0] = zr0;
        ui[0] = zi0;
        // k = 16: X[16] = er - i*oi => Z[16] = 2*(er - i*oi)
        ur[16] = 2.0 * re[16];
        ui[16] = -2.0 * im[16];

        for k in 1..16 {
            let km = FFT_HALF - k;
            let xr = re[k];
            let xi = im[k];
            let xmr = re[km];
            let xmi = im[km];

            // E = (X[k] + conj(X[32-k])) / 2
            let er = 0.5 * (xr + xmr);
            let ei = 0.5 * (xi - xmi);
            // T = (X[k] - conj(X[32-k])) / 2
            let tr = 0.5 * (xr - xmr);
            let ti = 0.5 * (xi + xmi);
            // O = T * conj(W_64^k)
            let wr = self.w64_re[k];
            let wi = -self.w64_im[k];
            let or_ = wr * tr - wi * ti;
            let oi = wr * ti + wi * tr;
            // Z[k] = 2 * (E + i*O), Z[32-k] = 2 * (conj(E) + i*conj(O))
            ur[k] = 2.0 * (er - oi);
            ui[k] = 2.0 * (ei + or_);
            ur[km] = 2.0 * (er + oi);
            ui[km] = 2.0 * (or_ - ei);
        }

        for i in 0..FFT_HALF {
            let j = self.bitrev32[i] as usize;
            ar[i] = ur[j];
            ai[i] = ui[j];
        }

        self.cfft32_inplace(&mut ar, &mut ai, true);

        for n in 0..FFT_HALF {
            out[2 * n] = ar[n] * SCALE;
            out[2 * n + 1] = ai[n] * SCALE;
        }
    }

    #[inline]
    fn cfft32_inplace(&self, ar: &mut [f32; FFT_HALF], ai: &mut [f32; FFT_HALF], inverse: bool) {
        // Stage 1: length 2 butterflies (twiddle = 1).
        let mut i = 0;
        while i < FFT_HALF {
            let (xr, xi) = (ar[i], ai[i]);
            let (yr, yi) = (ar[i + 1], ai[i + 1]);
            ar[i] = xr + yr;
            ai[i] = xi + yi;
            ar[i + 1] = xr - yr;
            ai[i + 1] = xi - yi;
            i += 2;
        }

        // Stage 2: length 4 butterflies (twiddles: 1, +-i).
        let sign = if inverse { 1.0f32 } else { -1.0f32 };
        let mut i = 0;
        while i < FFT_HALF {
            // j = 0: twiddle = 1
            let (xr, xi) = (ar[i], ai[i]);
            let (yr, yi) = (ar[i + 2], ai[i + 2]);
            ar[i] = xr + yr;
            ai[i] = xi + yi;
            ar[i + 2] = xr - yr;
            ai[i + 2] = xi - yi;
            // j = 1: twiddle = sign * i -> (yr + i*yi)*(sign*i) = -sign*yi + i*sign*yr
            let (xr, xi) = (ar[i + 1], ai[i + 1]);
            let (yr, yi) = (ar[i + 3], ai[i + 3]);
            let tr = -sign * yi;
            let ti = sign * yr;
            ar[i + 1] = xr + tr;
            ai[i + 1] = xi + ti;
            ar[i + 3] = xr - tr;
            ai[i + 3] = xi - ti;
            i += 4;
        }

        // Stages 3, 4, 5: len = 8, 16, 32.
        let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
        let mut half = 4usize;
        let mut step = 4usize; // 32 / (2 * half)
        while half < FFT_HALF {
            let len = half * 2;
            let mut base = 0usize;
            while base < FFT_HALF {
                for j in 0..half {
                    let wr = self.w32_re[j * step];
                    let wi = self.w32_im[j * step] * im_sign;
                    let a = base + j;
                    let b = a + half;
                    let xr = ar[a];
                    let xi = ai[a];
                    let yr = ar[b];
                    let yi = ai[b];
                    let tr = wr * yr - wi * yi;
                    let ti = wr * yi + wi * yr;
                    ar[a] = xr + tr;
                    ai[a] = xi + ti;
                    ar[b] = xr - tr;
                    ai[b] = xi - ti;
                }
                base += len;
            }
            half = len;
            step >>= 1;
        }
    }

    /// 4-block parallel unitary `1/8` forward 64-point real FFT on `aarch64` NEON.
    ///
    /// Operates on SoA `[float32x4_t; FFT_N]` with zero lane shuffles.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(super) fn forward_unitary_4(
        &self,
        x: &[std::arch::aarch64::float32x4_t; FFT_N],
        re: &mut [std::arch::aarch64::float32x4_t; FFT_BINS],
        im: &mut [std::arch::aarch64::float32x4_t; FFT_BINS],
    ) {
        use std::arch::aarch64::*;
        const SCALE: f32 = 0.125;
        // SAFETY: AdvSIMD (NEON) is baseline on all aarch64 targets.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut ar = [zero; FFT_HALF];
            let mut ai = [zero; FFT_HALF];

            for i in 0..FFT_HALF {
                let j = self.bitrev32[i] as usize;
                ar[i] = x[2 * j];
                ai[i] = x[2 * j + 1];
            }

            self.cfft32_inplace_4(&mut ar, &mut ai, false);

            let z0r = ar[0];
            let z0i = ai[0];
            re[0] = vmulq_n_f32(vaddq_f32(z0r, z0i), SCALE);
            im[0] = zero;
            re[FFT_HALF] = vmulq_n_f32(vsubq_f32(z0r, z0i), SCALE);
            im[FFT_HALF] = zero;

            re[16] = vmulq_n_f32(ar[16], SCALE);
            im[16] = vmulq_n_f32(vnegq_f32(ai[16]), SCALE);

            for k in 1..16 {
                let km = FFT_HALF - k;
                let er = vmulq_n_f32(vaddq_f32(ar[k], ar[km]), 0.5);
                let ei = vmulq_n_f32(vsubq_f32(ai[k], ai[km]), 0.5);
                let or_ = vmulq_n_f32(vaddq_f32(ai[k], ai[km]), 0.5);
                let oi = vmulq_n_f32(vsubq_f32(ar[km], ar[k]), 0.5);

                let wr = self.w64_re[k];
                let wi = self.w64_im[k];
                let tr = vfmsq_n_f32(vmulq_n_f32(or_, wr), oi, wi);
                let ti = vfmaq_n_f32(vmulq_n_f32(oi, wr), or_, wi);

                re[k] = vmulq_n_f32(vaddq_f32(er, tr), SCALE);
                im[k] = vmulq_n_f32(vaddq_f32(ei, ti), SCALE);
                re[km] = vmulq_n_f32(vsubq_f32(er, tr), SCALE);
                im[km] = vmulq_n_f32(vsubq_f32(ti, ei), SCALE);
            }
        }
    }

    /// 4-block parallel unitary `1/8` inverse 64-point real FFT on `aarch64` NEON.
    ///
    /// Operates on SoA `[float32x4_t; FFT_BINS]` with zero lane shuffles.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(super) fn inverse_unitary_4(
        &self,
        re: &[std::arch::aarch64::float32x4_t; FFT_BINS],
        im: &[std::arch::aarch64::float32x4_t; FFT_BINS],
        out: &mut [std::arch::aarch64::float32x4_t; FFT_N],
    ) {
        use std::arch::aarch64::*;
        const SCALE: f32 = 0.125;
        // SAFETY: AdvSIMD (NEON) is baseline on all aarch64 targets.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut ur = [zero; FFT_HALF];
            let mut ui = [zero; FFT_HALF];

            ur[0] = vaddq_f32(re[0], re[FFT_HALF]);
            ui[0] = vsubq_f32(re[0], re[FFT_HALF]);
            ur[16] = vmulq_n_f32(re[16], 2.0);
            ui[16] = vmulq_n_f32(im[16], -2.0);

            for k in 1..16 {
                let km = FFT_HALF - k;
                let xr = re[k];
                let xi = im[k];
                let xmr = re[km];
                let xmi = im[km];

                let er = vaddq_f32(xr, xmr);
                let ei = vsubq_f32(xi, xmi);
                let tr = vsubq_f32(xr, xmr);
                let ti = vaddq_f32(xi, xmi);

                let wr = self.w64_re[k];
                let wi = -self.w64_im[k];
                let or_ = vfmsq_n_f32(vmulq_n_f32(tr, wr), ti, wi);
                let oi = vfmaq_n_f32(vmulq_n_f32(ti, wr), tr, wi);

                // Factor of 2 from `2*(E + i*O)` cancels the `0.5` in `E` and `T`.
                ur[k] = vsubq_f32(er, oi);
                ui[k] = vaddq_f32(ei, or_);
                ur[km] = vaddq_f32(er, oi);
                ui[km] = vsubq_f32(or_, ei);
            }

            let mut ar = [zero; FFT_HALF];
            let mut ai = [zero; FFT_HALF];
            for i in 0..FFT_HALF {
                let j = self.bitrev32[i] as usize;
                ar[i] = ur[j];
                ai[i] = ui[j];
            }

            self.cfft32_inplace_4(&mut ar, &mut ai, true);

            for n in 0..FFT_HALF {
                out[2 * n] = vmulq_n_f32(ar[n], SCALE);
                out[2 * n + 1] = vmulq_n_f32(ai[n], SCALE);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn cfft32_inplace_4(
        &self,
        ar: &mut [std::arch::aarch64::float32x4_t; FFT_HALF],
        ai: &mut [std::arch::aarch64::float32x4_t; FFT_HALF],
        inverse: bool,
    ) {
        use std::arch::aarch64::*;
        // SAFETY: AdvSIMD (NEON) is baseline on all aarch64 targets.
        unsafe {
            // Stage 1: length 2 butterflies (twiddle = 1).
            let mut i = 0;
            while i < FFT_HALF {
                let (xr, xi) = (ar[i], ai[i]);
                let (yr, yi) = (ar[i + 1], ai[i + 1]);
                ar[i] = vaddq_f32(xr, yr);
                ai[i] = vaddq_f32(xi, yi);
                ar[i + 1] = vsubq_f32(xr, yr);
                ai[i + 1] = vsubq_f32(xi, yi);
                i += 2;
            }

            // Stage 2: length 4 butterflies (twiddles: 1, +-i).
            let mut i = 0;
            while i < FFT_HALF {
                let (xr, xi) = (ar[i], ai[i]);
                let (yr, yi) = (ar[i + 2], ai[i + 2]);
                ar[i] = vaddq_f32(xr, yr);
                ai[i] = vaddq_f32(xi, yi);
                ar[i + 2] = vsubq_f32(xr, yr);
                ai[i + 2] = vsubq_f32(xi, yi);

                let (xr, xi) = (ar[i + 1], ai[i + 1]);
                let (yr, yi) = (ar[i + 3], ai[i + 3]);
                if inverse {
                    // twiddle = +i: (yr + i*yi)*i = -yi + i*yr
                    let tr = vnegq_f32(yi);
                    let ti = yr;
                    ar[i + 1] = vaddq_f32(xr, tr);
                    ai[i + 1] = vaddq_f32(xi, ti);
                    ar[i + 3] = vsubq_f32(xr, tr);
                    ai[i + 3] = vsubq_f32(xi, ti);
                } else {
                    // twiddle = -i: (yr + i*yi)*(-i) = yi - i*yr
                    let tr = yi;
                    let ti = vnegq_f32(yr);
                    ar[i + 1] = vaddq_f32(xr, tr);
                    ai[i + 1] = vaddq_f32(xi, ti);
                    ar[i + 3] = vsubq_f32(xr, tr);
                    ai[i + 3] = vsubq_f32(xi, ti);
                }
                i += 4;
            }

            // Stages 3, 4, 5: len = 8, 16, 32.
            let im_sign = if inverse { -1.0f32 } else { 1.0f32 };
            let mut half = 4usize;
            let mut step = 4usize;
            while half < FFT_HALF {
                let len = half * 2;
                let mut base = 0usize;
                while base < FFT_HALF {
                    for j in 0..half {
                        let wr = self.w32_re[j * step];
                        let wi = self.w32_im[j * step] * im_sign;
                        let a = base + j;
                        let b = a + half;
                        let xr = ar[a];
                        let xi = ai[a];
                        let yr = ar[b];
                        let yi = ai[b];
                        let tr = vfmsq_n_f32(vmulq_n_f32(yr, wr), yi, wi);
                        let ti = vfmaq_n_f32(vmulq_n_f32(yi, wr), yr, wi);
                        ar[a] = vaddq_f32(xr, tr);
                        ai[a] = vaddq_f32(xi, ti);
                        ar[b] = vsubq_f32(xr, tr);
                        ai[b] = vsubq_f32(xi, ti);
                    }
                    base += len;
                }
                half = len;
                step >>= 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn add_slice_f32_inplace_aarch64(dst: &mut [f32], src: &[f32]) {
    use std::arch::aarch64::*;
    let n = dst.len().min(src.len());
    let mut i = 0usize;
    // SAFETY: AdvSIMD (NEON) is baseline on aarch64; `i + 4 <= n` stays in bounds.
    unsafe {
        while i + 4 <= n {
            let a = vld1q_f32(dst.as_ptr().add(i));
            let b = vld1q_f32(src.as_ptr().add(i));
            vst1q_f32(dst.as_mut_ptr().add(i), vaddq_f32(a, b));
            i += 4;
        }
    }
    while i < n {
        dst[i] += src[i];
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn combine_3mul_f32_aarch64(t1: &[f32], t2: &[f32], yr: &mut [f32], yi: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = t1.len().min(t2.len()).min(yr.len()).min(yi.len());
    let mut i = 0usize;
    // SAFETY: AdvSIMD (NEON) is baseline on aarch64; `i + 4 <= n` stays in bounds.
    unsafe {
        while i + 4 <= n {
            let a = vld1q_f32(t1.as_ptr().add(i));
            let c = vld1q_f32(t2.as_ptr().add(i));
            let s = vld1q_f32(yi.as_ptr().add(i));
            vst1q_f32(yr.as_mut_ptr().add(i), vsubq_f32(a, c));
            vst1q_f32(yi.as_mut_ptr().add(i), vsubq_f32(vsubq_f32(s, a), c));
            i += 4;
        }
    }
    while i < n {
        let a = t1[i];
        let c = t2[i];
        yr[i] = a - c;
        yi[i] = yi[i] - a - c;
        i += 1;
    }
}

/// Computes the exact conjugate `k`-tap DFT (`k = 7` or `11`) for one RFFT-64 bin
/// directly from `weight[c_out, c_in, kernel]` into packed GEMM layout
/// `[c_out.div_ceil(4), c_in, 4]` using NEON `vfmaq_f32` + pairwise `vpaddq_f32`.
///
/// For `bin == 0` (DC) and `bin == FFT_HALF` (Nyquist), only `dst_re` is written.
/// For `1 <= bin < FFT_HALF`, both `dst_re` and `dst_im` are written.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn pack_w_rfft64_bin_neon(
    weight: &[f32],
    c_out: usize,
    c_in: usize,
    kernel: usize,
    bin: usize,
    cos_tap: &[f32; 11],
    sin_tap: &[f32; 11],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
) {
    use std::arch::aarch64::*;
    assert!(kernel == 7 || kernel == 11);
    let oc_tiles = c_out.div_ceil(4);
    let tile_len = oc_tiles * c_in * 4;
    let row_stride = c_in * kernel;
    assert!(weight.len() >= c_out * row_stride);
    assert!(dst_re.len() >= tile_len);
    assert!(bin == 0 || bin == FFT_HALF || dst_im.len() >= tile_len);

    let w_base = weight.as_ptr();
    let dr_base = dst_re.as_mut_ptr();
    let di_base = dst_im.as_mut_ptr();

    if bin == 0 {
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            // SAFETY: Disjoint tile within `dst_re`.
            let dr_tile = unsafe { dr_base.add(ot * c_in * 4) };
            if oc_take == 4 {
                // SAFETY: `oc0 + 3 < c_out`, `ic < c_in`, and `kernel >= 4` keep overlapping loads in bounds.
                unsafe {
                    let mut w0 = w_base.add(oc0 * row_stride);
                    let mut w1 = w0.add(row_stride);
                    let mut w2 = w1.add(row_stride);
                    let mut w3 = w2.add(row_stride);
                    if kernel == 7 {
                        for ic in 0..c_in {
                            let r0 = vaddq_f32(
                                vld1q_f32(w0),
                                vsetq_lane_f32(0.0, vld1q_f32(w0.add(3)), 0),
                            );
                            let r1 = vaddq_f32(
                                vld1q_f32(w1),
                                vsetq_lane_f32(0.0, vld1q_f32(w1.add(3)), 0),
                            );
                            let r2 = vaddq_f32(
                                vld1q_f32(w2),
                                vsetq_lane_f32(0.0, vld1q_f32(w2.add(3)), 0),
                            );
                            let r3 = vaddq_f32(
                                vld1q_f32(w3),
                                vsetq_lane_f32(0.0, vld1q_f32(w3.add(3)), 0),
                            );
                            let p01 = vpaddq_f32(r0, r1);
                            let p23 = vpaddq_f32(r2, r3);
                            vst1q_f32(dr_tile.add(ic * 4), vpaddq_f32(p01, p23));
                            w0 = w0.add(7);
                            w1 = w1.add(7);
                            w2 = w2.add(7);
                            w3 = w3.add(7);
                        }
                    } else {
                        for ic in 0..c_in {
                            let r0 = vaddq_f32(
                                vaddq_f32(vld1q_f32(w0), vld1q_f32(w0.add(4))),
                                vsetq_lane_f32(0.0, vld1q_f32(w0.add(7)), 0),
                            );
                            let r1 = vaddq_f32(
                                vaddq_f32(vld1q_f32(w1), vld1q_f32(w1.add(4))),
                                vsetq_lane_f32(0.0, vld1q_f32(w1.add(7)), 0),
                            );
                            let r2 = vaddq_f32(
                                vaddq_f32(vld1q_f32(w2), vld1q_f32(w2.add(4))),
                                vsetq_lane_f32(0.0, vld1q_f32(w2.add(7)), 0),
                            );
                            let r3 = vaddq_f32(
                                vaddq_f32(vld1q_f32(w3), vld1q_f32(w3.add(4))),
                                vsetq_lane_f32(0.0, vld1q_f32(w3.add(7)), 0),
                            );
                            let p01 = vpaddq_f32(r0, r1);
                            let p23 = vpaddq_f32(r2, r3);
                            vst1q_f32(dr_tile.add(ic * 4), vpaddq_f32(p01, p23));
                            w0 = w0.add(11);
                            w1 = w1.add(11);
                            w2 = w2.add(11);
                            w3 = w3.add(11);
                        }
                    }
                }
            } else {
                for ic in 0..c_in {
                    // SAFETY: Guards `r < oc_take` (`oc0 + r < c_out`), `ic < c_in`, `n < kernel`.
                    unsafe {
                        let dp = dr_tile.add(ic * 4);
                        for r in 0..4 {
                            if r < oc_take {
                                let wp = w_base.add((oc0 + r) * row_stride + ic * kernel);
                                let mut s = 0.0f32;
                                for n in 0..kernel {
                                    s += *wp.add(n);
                                }
                                *dp.add(r) = s;
                            } else {
                                *dp.add(r) = 0.0;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    if bin == FFT_HALF {
        // SAFETY: Baseline ARMv8.0 AdvSIMD constant loads.
        let (sgn0, sgn_tail) = unsafe {
            let s0 = [1.0f32, -1.0, 1.0, -1.0];
            let st = [0.0f32, 1.0, -1.0, 1.0];
            (vld1q_f32(s0.as_ptr()), vld1q_f32(st.as_ptr()))
        };
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            // SAFETY: Disjoint tile within `dst_re`.
            let dr_tile = unsafe { dr_base.add(ot * c_in * 4) };
            if oc_take == 4 {
                // SAFETY: `oc0 + 3 < c_out`, `ic < c_in`, and `kernel >= 4` keep overlapping loads in bounds.
                unsafe {
                    let mut w0 = w_base.add(oc0 * row_stride);
                    let mut w1 = w0.add(row_stride);
                    let mut w2 = w1.add(row_stride);
                    let mut w3 = w2.add(row_stride);
                    if kernel == 7 {
                        for ic in 0..c_in {
                            let r0 = vfmaq_f32(
                                vmulq_f32(vld1q_f32(w0), sgn0),
                                vsetq_lane_f32(0.0, vld1q_f32(w0.add(3)), 0),
                                sgn_tail,
                            );
                            let r1 = vfmaq_f32(
                                vmulq_f32(vld1q_f32(w1), sgn0),
                                vsetq_lane_f32(0.0, vld1q_f32(w1.add(3)), 0),
                                sgn_tail,
                            );
                            let r2 = vfmaq_f32(
                                vmulq_f32(vld1q_f32(w2), sgn0),
                                vsetq_lane_f32(0.0, vld1q_f32(w2.add(3)), 0),
                                sgn_tail,
                            );
                            let r3 = vfmaq_f32(
                                vmulq_f32(vld1q_f32(w3), sgn0),
                                vsetq_lane_f32(0.0, vld1q_f32(w3.add(3)), 0),
                                sgn_tail,
                            );
                            let p01 = vpaddq_f32(r0, r1);
                            let p23 = vpaddq_f32(r2, r3);
                            vst1q_f32(dr_tile.add(ic * 4), vpaddq_f32(p01, p23));
                            w0 = w0.add(7);
                            w1 = w1.add(7);
                            w2 = w2.add(7);
                            w3 = w3.add(7);
                        }
                    } else {
                        for ic in 0..c_in {
                            let r0 = vfmaq_f32(
                                vfmaq_f32(
                                    vmulq_f32(vld1q_f32(w0), sgn0),
                                    vld1q_f32(w0.add(4)),
                                    sgn0,
                                ),
                                vsetq_lane_f32(0.0, vld1q_f32(w0.add(7)), 0),
                                sgn_tail,
                            );
                            let r1 = vfmaq_f32(
                                vfmaq_f32(
                                    vmulq_f32(vld1q_f32(w1), sgn0),
                                    vld1q_f32(w1.add(4)),
                                    sgn0,
                                ),
                                vsetq_lane_f32(0.0, vld1q_f32(w1.add(7)), 0),
                                sgn_tail,
                            );
                            let r2 = vfmaq_f32(
                                vfmaq_f32(
                                    vmulq_f32(vld1q_f32(w2), sgn0),
                                    vld1q_f32(w2.add(4)),
                                    sgn0,
                                ),
                                vsetq_lane_f32(0.0, vld1q_f32(w2.add(7)), 0),
                                sgn_tail,
                            );
                            let r3 = vfmaq_f32(
                                vfmaq_f32(
                                    vmulq_f32(vld1q_f32(w3), sgn0),
                                    vld1q_f32(w3.add(4)),
                                    sgn0,
                                ),
                                vsetq_lane_f32(0.0, vld1q_f32(w3.add(7)), 0),
                                sgn_tail,
                            );
                            let p01 = vpaddq_f32(r0, r1);
                            let p23 = vpaddq_f32(r2, r3);
                            vst1q_f32(dr_tile.add(ic * 4), vpaddq_f32(p01, p23));
                            w0 = w0.add(11);
                            w1 = w1.add(11);
                            w2 = w2.add(11);
                            w3 = w3.add(11);
                        }
                    }
                }
            } else {
                for ic in 0..c_in {
                    // SAFETY: Guards `r < oc_take` (`oc0 + r < c_out`), `ic < c_in`, `n < kernel`.
                    unsafe {
                        let dp = dr_tile.add(ic * 4);
                        for r in 0..4 {
                            if r < oc_take {
                                let wp = w_base.add((oc0 + r) * row_stride + ic * kernel);
                                let mut s = 0.0f32;
                                for n in 0..kernel {
                                    let v = *wp.add(n);
                                    s += if n & 1 == 0 { v } else { -v };
                                }
                                *dp.add(r) = s;
                            } else {
                                *dp.add(r) = 0.0;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // Complex bins 1..FFT_HALF: hoisted cos/sin basis in NEON registers.
    if kernel == 7 {
        // SAFETY: Baseline ARMv8.0 AdvSIMD register loads from fixed stack arrays.
        let (c0, c1, s0, s1) = unsafe {
            let ca0 = [cos_tap[0], cos_tap[1], cos_tap[2], cos_tap[3]];
            let ca1 = [0.0f32, cos_tap[4], cos_tap[5], cos_tap[6]];
            let sa0 = [sin_tap[0], sin_tap[1], sin_tap[2], sin_tap[3]];
            let sa1 = [0.0f32, sin_tap[4], sin_tap[5], sin_tap[6]];
            (
                vld1q_f32(ca0.as_ptr()),
                vld1q_f32(ca1.as_ptr()),
                vld1q_f32(sa0.as_ptr()),
                vld1q_f32(sa1.as_ptr()),
            )
        };
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            // SAFETY: Disjoint tile within `dst_re` and `dst_im`.
            let (dr_tile, di_tile) =
                unsafe { (dr_base.add(ot * c_in * 4), di_base.add(ot * c_in * 4)) };
            if oc_take == 4 {
                // SAFETY: `oc0 + 3 < c_out`, `ic < c_in`, and `kernel == 7 >= 4` keep overlapping loads in bounds.
                unsafe {
                    let mut w0 = w_base.add(oc0 * row_stride);
                    let mut w1 = w0.add(row_stride);
                    let mut w2 = w1.add(row_stride);
                    let mut w3 = w2.add(row_stride);
                    for ic in 0..c_in {
                        let v0a = vld1q_f32(w0);
                        let v0b = vsetq_lane_f32(0.0, vld1q_f32(w0.add(3)), 0);
                        let v1a = vld1q_f32(w1);
                        let v1b = vsetq_lane_f32(0.0, vld1q_f32(w1.add(3)), 0);
                        let v2a = vld1q_f32(w2);
                        let v2b = vsetq_lane_f32(0.0, vld1q_f32(w2.add(3)), 0);
                        let v3a = vld1q_f32(w3);
                        let v3b = vsetq_lane_f32(0.0, vld1q_f32(w3.add(3)), 0);

                        let r0 = vfmaq_f32(vmulq_f32(v0a, c0), v0b, c1);
                        let r1 = vfmaq_f32(vmulq_f32(v1a, c0), v1b, c1);
                        let r2 = vfmaq_f32(vmulq_f32(v2a, c0), v2b, c1);
                        let r3 = vfmaq_f32(vmulq_f32(v3a, c0), v3b, c1);

                        let i0 = vfmaq_f32(vmulq_f32(v0a, s0), v0b, s1);
                        let i1 = vfmaq_f32(vmulq_f32(v1a, s0), v1b, s1);
                        let i2 = vfmaq_f32(vmulq_f32(v2a, s0), v2b, s1);
                        let i3 = vfmaq_f32(vmulq_f32(v3a, s0), v3b, s1);

                        let rp = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
                        let ip = vpaddq_f32(vpaddq_f32(i0, i1), vpaddq_f32(i2, i3));
                        vst1q_f32(dr_tile.add(ic * 4), rp);
                        vst1q_f32(di_tile.add(ic * 4), ip);

                        w0 = w0.add(7);
                        w1 = w1.add(7);
                        w2 = w2.add(7);
                        w3 = w3.add(7);
                    }
                }
            } else {
                for ic in 0..c_in {
                    // SAFETY: Guards `r < oc_take` (`oc0 + r < c_out`), `ic < c_in`, `n < 7`.
                    unsafe {
                        let dpr = dr_tile.add(ic * 4);
                        let dpi = di_tile.add(ic * 4);
                        for r in 0..4 {
                            if r < oc_take {
                                let wp = w_base.add((oc0 + r) * row_stride + ic * 7);
                                let mut sr = 0.0f32;
                                let mut si = 0.0f32;
                                for n in 0..7 {
                                    let v = *wp.add(n);
                                    sr += v * cos_tap[n];
                                    si += v * sin_tap[n];
                                }
                                *dpr.add(r) = sr;
                                *dpi.add(r) = si;
                            } else {
                                *dpr.add(r) = 0.0;
                                *dpi.add(r) = 0.0;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // kernel == 11
        // SAFETY: Baseline ARMv8.0 AdvSIMD register loads from fixed stack arrays.
        let (c0, c1, c2, s0, s1, s2) = unsafe {
            let ca0 = [cos_tap[0], cos_tap[1], cos_tap[2], cos_tap[3]];
            let ca1 = [cos_tap[4], cos_tap[5], cos_tap[6], cos_tap[7]];
            let ca2 = [0.0f32, cos_tap[8], cos_tap[9], cos_tap[10]];
            let sa0 = [sin_tap[0], sin_tap[1], sin_tap[2], sin_tap[3]];
            let sa1 = [sin_tap[4], sin_tap[5], sin_tap[6], sin_tap[7]];
            let sa2 = [0.0f32, sin_tap[8], sin_tap[9], sin_tap[10]];
            (
                vld1q_f32(ca0.as_ptr()),
                vld1q_f32(ca1.as_ptr()),
                vld1q_f32(ca2.as_ptr()),
                vld1q_f32(sa0.as_ptr()),
                vld1q_f32(sa1.as_ptr()),
                vld1q_f32(sa2.as_ptr()),
            )
        };
        for ot in 0..oc_tiles {
            let oc0 = ot * 4;
            let oc_take = (c_out - oc0).min(4);
            // SAFETY: Disjoint tile within `dst_re` and `dst_im`.
            let (dr_tile, di_tile) =
                unsafe { (dr_base.add(ot * c_in * 4), di_base.add(ot * c_in * 4)) };
            if oc_take == 4 {
                // SAFETY: `oc0 + 3 < c_out`, `ic < c_in`, and `kernel == 11 >= 4` keep overlapping loads in bounds.
                unsafe {
                    let mut w0 = w_base.add(oc0 * row_stride);
                    let mut w1 = w0.add(row_stride);
                    let mut w2 = w1.add(row_stride);
                    let mut w3 = w2.add(row_stride);
                    for ic in 0..c_in {
                        let v0a = vld1q_f32(w0);
                        let v0b = vld1q_f32(w0.add(4));
                        let v0c = vsetq_lane_f32(0.0, vld1q_f32(w0.add(7)), 0);

                        let v1a = vld1q_f32(w1);
                        let v1b = vld1q_f32(w1.add(4));
                        let v1c = vsetq_lane_f32(0.0, vld1q_f32(w1.add(7)), 0);

                        let v2a = vld1q_f32(w2);
                        let v2b = vld1q_f32(w2.add(4));
                        let v2c = vsetq_lane_f32(0.0, vld1q_f32(w2.add(7)), 0);

                        let v3a = vld1q_f32(w3);
                        let v3b = vld1q_f32(w3.add(4));
                        let v3c = vsetq_lane_f32(0.0, vld1q_f32(w3.add(7)), 0);

                        let r0 = vfmaq_f32(vfmaq_f32(vmulq_f32(v0a, c0), v0b, c1), v0c, c2);
                        let r1 = vfmaq_f32(vfmaq_f32(vmulq_f32(v1a, c0), v1b, c1), v1c, c2);
                        let r2 = vfmaq_f32(vfmaq_f32(vmulq_f32(v2a, c0), v2b, c1), v2c, c2);
                        let r3 = vfmaq_f32(vfmaq_f32(vmulq_f32(v3a, c0), v3b, c1), v3c, c2);

                        let i0 = vfmaq_f32(vfmaq_f32(vmulq_f32(v0a, s0), v0b, s1), v0c, s2);
                        let i1 = vfmaq_f32(vfmaq_f32(vmulq_f32(v1a, s0), v1b, s1), v1c, s2);
                        let i2 = vfmaq_f32(vfmaq_f32(vmulq_f32(v2a, s0), v2b, s1), v2c, s2);
                        let i3 = vfmaq_f32(vfmaq_f32(vmulq_f32(v3a, s0), v3b, s1), v3c, s2);

                        let rp = vpaddq_f32(vpaddq_f32(r0, r1), vpaddq_f32(r2, r3));
                        let ip = vpaddq_f32(vpaddq_f32(i0, i1), vpaddq_f32(i2, i3));
                        vst1q_f32(dr_tile.add(ic * 4), rp);
                        vst1q_f32(di_tile.add(ic * 4), ip);

                        w0 = w0.add(11);
                        w1 = w1.add(11);
                        w2 = w2.add(11);
                        w3 = w3.add(11);
                    }
                }
            } else {
                for ic in 0..c_in {
                    // SAFETY: Guards `r < oc_take` (`oc0 + r < c_out`), `ic < c_in`, `n < 11`.
                    unsafe {
                        let dpr = dr_tile.add(ic * 4);
                        let dpi = di_tile.add(ic * 4);
                        for r in 0..4 {
                            if r < oc_take {
                                let wp = w_base.add((oc0 + r) * row_stride + ic * 11);
                                let mut sr = 0.0f32;
                                let mut si = 0.0f32;
                                for n in 0..11 {
                                    let v = *wp.add(n);
                                    sr += v * cos_tap[n];
                                    si += v * sin_tap[n];
                                }
                                *dpr.add(r) = sr;
                                *dpi.add(r) = si;
                            } else {
                                *dpr.add(r) = 0.0;
                                *dpi.add(r) = 0.0;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Scalar/non-aarch64 per-bin exact `k`-tap DFT weight transform into `[c_out, c_in]`.
#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn transform_w_rfft64_bin_scalar(
    weight: &[f32],
    c_out: usize,
    c_in: usize,
    kernel: usize,
    bin: usize,
    cos_tap: &[f32; 11],
    sin_tap: &[f32; 11],
    dst_re: &mut [f32],
    dst_im: &mut [f32],
) {
    if bin == 0 {
        for oc in 0..c_out {
            let w_oc = &weight[oc * c_in * kernel..(oc + 1) * c_in * kernel];
            let d_oc = &mut dst_re[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                let wt = &w_oc[ic * kernel..(ic + 1) * kernel];
                let mut dc = 0.0f32;
                for &v in wt {
                    dc += v;
                }
                d_oc[ic] = dc;
            }
        }
    } else if bin == FFT_HALF {
        for oc in 0..c_out {
            let w_oc = &weight[oc * c_in * kernel..(oc + 1) * c_in * kernel];
            let d_oc = &mut dst_re[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                let wt = &w_oc[ic * kernel..(ic + 1) * kernel];
                let mut nyq = 0.0f32;
                for (n, &v) in wt.iter().enumerate() {
                    nyq += if n & 1 == 0 { v } else { -v };
                }
                d_oc[ic] = nyq;
            }
        }
    } else {
        for oc in 0..c_out {
            let w_oc = &weight[oc * c_in * kernel..(oc + 1) * c_in * kernel];
            let dr_oc = &mut dst_re[oc * c_in..(oc + 1) * c_in];
            let di_oc = &mut dst_im[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                let wt = &w_oc[ic * kernel..(ic + 1) * kernel];
                let mut sr = 0.0f32;
                let mut si = 0.0f32;
                for (n, &v) in wt.iter().enumerate() {
                    sr += v * cos_tap[n];
                    si += v * sin_tap[n];
                }
                dr_oc[ic] = sr;
                di_oc[ic] = si;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conv1d_rfft64_streaming_with_sb(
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
    mode: FastConvMode,
    max_sb: usize,
    scratch: &mut FastConvScratch,
    out: &mut [f32],
) -> FastConvTimings {
    let t_total = Instant::now();
    let m_out = FFT_N - kernel + 1;
    let (lanes, total_blocks) =
        build_lane_specs(t_in, t_out, params.padding, params.dilation, m_out);
    if total_blocks == 0 {
        return FastConvTimings::default();
    }

    let plan = Rfft64Plan::new();
    let mut cos_tbl = [[0.0f32; 11]; FFT_BINS];
    let mut sin_tbl = [[0.0f32; 11]; FFT_BINS];
    for b in 1..FFT_HALF {
        for n in 0..kernel {
            let ang = 2.0 * PI * (b as f64) * (n as f64) / (FFT_N as f64);
            cos_tbl[b][n] = ang.cos() as f32;
            sin_tbl[b][n] = ang.sin() as f32;
        }
    }

    let sb_len = capped_stream_sb(total_blocks, max_sb, FFT_BINS, c_in, c_out, true);
    let max_stride_x = max_padded_plane_stride(c_in, sb_len);
    let max_stride_y = max_padded_plane_stride(c_out, sb_len);
    scratch.ensure(FFT_BINS * max_stride_x, FFT_BINS * max_stride_y, true);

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
    let w_len = c_out * c_in * kernel;

    let mut blk0 = 0usize;
    while blk0 < total_blocks {
        let b_cur = (total_blocks - blk0).min(sb_len);
        let active_x = c_in * b_cur;
        let active_y = c_out * b_cur;
        let bin_stride_x = padded_plane_stride(c_in, b_cur);
        let bin_stride_y = padded_plane_stride(c_out, b_cur);

        // Phase 1: Input deinterleave + forward RFFT-64.
        let tx = Instant::now();
        let xr_mut = SendMutPtr(scratch.x_re.as_mut_ptr());
        let xi_mut = SendMutPtr(scratch.x_im.as_mut_ptr());
        pool.parallel_for(c_in, 1, |ic_s, ic_e| {
            let xp_base = x_ptr.as_ptr();
            let dr_base = xr_mut.as_ptr();
            let di_base = xi_mut.as_ptr();
            let mut win = [0.0f32; FFT_N];
            let mut re = [0.0f32; FFT_BINS];
            let mut im = [0.0f32; FFT_BINS];

            for ic in ic_s..ic_e {
                // SAFETY: `ic < c_in`.
                let x_row = unsafe { xp_base.add(ic * t_in) };
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    // SAFETY: AdvSIMD (NEON) is baseline on aarch64.
                    let zero = unsafe { vdupq_n_f32(0.0) };
                    let mut win4 = [zero; FFT_N];
                    let mut re4 = [zero; FFT_BINS];
                    let mut im4 = [zero; FFT_BINS];
                    let mut tile_re = [[zero; 4]; FFT_BINS];
                    let mut tile_im = [[zero; 4]; FFT_BINS];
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
                                    FFT_N,
                                    m_out,
                                    dilation,
                                    &mut win4,
                                );
                            }
                            plan.forward_unitary_4(&win4, &mut re4, &mut im4);
                            for b in 0..FFT_BINS {
                                tile_re[b][g] = re4[b];
                                tile_im[b][g] = im4[b];
                            }
                        }
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_x + ic * b_cur + bi;
                            // SAFETY: Disjoint worker channel `ic` and `bi + 16 <= b_cur` (full 64 B line).
                            unsafe {
                                let pr = dr_base.add(off);
                                let pi = di_base.add(off);
                                vst1q_f32(pr, tile_re[b][0]);
                                vst1q_f32(pr.add(4), tile_re[b][1]);
                                vst1q_f32(pr.add(8), tile_re[b][2]);
                                vst1q_f32(pr.add(12), tile_re[b][3]);
                                vst1q_f32(pi, tile_im[b][0]);
                                vst1q_f32(pi.add(4), tile_im[b][1]);
                                vst1q_f32(pi.add(8), tile_im[b][2]);
                                vst1q_f32(pi.add(12), tile_im[b][3]);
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
                                FFT_N,
                                m_out,
                                dilation,
                                &mut win4,
                            );
                        }
                        plan.forward_unitary_4(&win4, &mut re4, &mut im4);
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_x + ic * b_cur + bi;
                            // SAFETY: Disjoint worker channel `ic` and `bi + 4 <= b_cur`.
                            unsafe {
                                vst1q_f32(dr_base.add(off), re4[b]);
                                vst1q_f32(di_base.add(off), im4[b]);
                            }
                        }
                        bi += 4;
                    }
                    while bi < b_cur {
                        let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                        let q0 = l_blk * m_out;
                        let idx0 = q0 as isize + lane.in_offset;
                        for (i, wv) in win.iter_mut().enumerate() {
                            let idx = idx0 + i as isize;
                            *wv = if idx >= 0 && (idx as usize) < lane.in_len {
                                let ti = (idx as usize) * dilation + lane.in_residue;
                                // SAFETY: `ti < t_in`.
                                unsafe { *x_row.add(ti) }
                            } else {
                                0.0
                            };
                        }
                        plan.forward_unitary(&win, &mut re, &mut im);
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_x + ic * b_cur + bi;
                            // SAFETY: Disjoint worker channel `ic`.
                            unsafe {
                                *dr_base.add(off) = re[b];
                                *di_base.add(off) = im[b];
                            }
                        }
                        bi += 1;
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for bi in 0..b_cur {
                    let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                    let q0 = l_blk * m_out;
                    let idx0 = q0 as isize + lane.in_offset;
                    for (i, wv) in win.iter_mut().enumerate() {
                        let idx = idx0 + i as isize;
                        *wv = if idx >= 0 && (idx as usize) < lane.in_len {
                            let ti = (idx as usize) * dilation + lane.in_residue;
                            // SAFETY: `ti < t_in`.
                            unsafe { *x_row.add(ti) }
                        } else {
                            0.0
                        };
                    }
                    plan.forward_unitary(&win, &mut re, &mut im);
                    for b in 0..FFT_BINS {
                        let off = b * bin_stride_x + bi * c_in + ic;
                        // SAFETY: Disjoint worker channel `ic`.
                        unsafe {
                            *dr_base.add(off) = re[b];
                            *di_base.add(off) = im[b];
                        }
                    }
                }
            }
        });
        xform_ms += tx.elapsed().as_secs_f64() * 1000.0;

        // Phase 2: Streaming per-bin L2-hot weight DFT + 3-mul Gauss GEMM across all 33 bins.
        let tg = Instant::now();
        let w_prep_ns = AtomicU64::new(0);
        let gemm_ns = AtomicU64::new(0);
        let xr_ro = SendConstPtr(scratch.x_re.as_ptr());
        let xi_ro = SendConstPtr(scratch.x_im.as_ptr());
        let yr_mut = SendMutPtr(scratch.y_re.as_mut_ptr());
        let yi_mut = SendMutPtr(scratch.y_im.as_mut_ptr());

        #[cfg(target_arch = "aarch64")]
        {
            let w_tile_len = c_out.div_ceil(4) * c_in * 4;
            let b_tiles_f16 = b_cur.div_ceil(32);
            let b_tiles_f32 = b_cur.div_ceil(16);
            let fft_chunk = FFT_BINS.div_ceil(pool.num_threads().max(1));

            pool.parallel_for(FFT_BINS, fft_chunk, |b_s, b_e| {
                // Only 2 thread-local FP32 panels (512 KiB total for c=256, 128 KiB for c=128!).
                // `wr_f` is overwritten in-place with `wr_f + wi_f` after `t1 = Wr @ Xr`.
                let mut wr_f = vec![0.0f32; w_tile_len];
                let mut wi_f = vec![0.0f32; w_tile_len];
                let mut wr_h = if is_fp16 {
                    vec![0u16; w_tile_len]
                } else {
                    Vec::new()
                };
                let mut xr_h = if is_fp16 {
                    vec![0u16; b_tiles_f16 * c_in * 32]
                } else {
                    Vec::new()
                };
                let mut xi_h = if is_fp16 {
                    vec![0u16; b_tiles_f16 * c_in * 32]
                } else {
                    Vec::new()
                };
                let mut xs_h = if is_fp16 {
                    vec![0u16; b_tiles_f16 * c_in * 32]
                } else {
                    Vec::new()
                };
                let mut xr_p = if !is_fp16 {
                    vec![0.0f32; b_tiles_f32 * c_in * 16]
                } else {
                    Vec::new()
                };
                let mut x_sum = if !is_fp16 {
                    vec![0.0f32; active_x]
                } else {
                    Vec::new()
                };
                let mut t1 = vec![0.0f32; active_y];
                let mut t2 = vec![0.0f32; active_y];
                // SAFETY: Read-only weight buffer stays alive for the enclosing `parallel_for`.
                let w_slice = unsafe { std::slice::from_raw_parts(w_ro.as_ptr(), w_len) };
                let mut wp_local = 0u64;
                let mut gm_local = 0u64;

                for b in b_s..b_e {
                    let tw = Instant::now();
                    pack_w_rfft64_bin_neon(
                        w_slice,
                        c_out,
                        c_in,
                        kernel,
                        b,
                        &cos_tbl[b],
                        &sin_tbl[b],
                        &mut wr_f,
                        &mut wi_f,
                    );
                    wp_local += tw.elapsed().as_nanos() as u64;

                    // SAFETY: Workers own disjoint bins `b`.
                    unsafe {
                        let xr = std::slice::from_raw_parts(
                            xr_ro.as_ptr().add(b * bin_stride_x),
                            active_x,
                        );
                        let xi = std::slice::from_raw_parts(
                            xi_ro.as_ptr().add(b * bin_stride_x),
                            active_x,
                        );
                        let yr = std::slice::from_raw_parts_mut(
                            yr_mut.as_ptr().add(b * bin_stride_y),
                            active_y,
                        );
                        let yi = std::slice::from_raw_parts_mut(
                            yi_mut.as_ptr().add(b * bin_stride_y),
                            active_y,
                        );

                        if b == 0 || b == FFT_HALF {
                            if is_fp16 {
                                let tw = Instant::now();
                                let wr_sc = quantize_packed_f32_to_f16_aarch64(&wr_f, &mut wr_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                let xr_sc = pack_x_f16_scaled_aarch64(xr, c_in, b_cur, &mut xr_h);
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    use_hw_fp16,
                                    &wr_h,
                                    &[],
                                    wr_sc,
                                    &xr_h,
                                    &[],
                                    xr_sc,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yr,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            } else {
                                let tgm = Instant::now();
                                pack_x_f32_aarch64(xr, c_in, b_cur, &mut xr_p);
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    false,
                                    &[],
                                    &wr_f,
                                    1.0,
                                    &[],
                                    &xr_p,
                                    1.0,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yr,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            }
                            // `inverse_unitary` / `inverse_unitary_4` ignore `yi` for bins 0 and 32.
                        } else {
                            if is_fp16 {
                                let tgm_p = Instant::now();
                                let (xr_sc, xi_sc, xs_sc) = pack_x_f16_3mul_aarch64(
                                    xr, xi, c_in, b_cur, &mut xr_h, &mut xi_h, &mut xs_h,
                                );
                                gm_local += tgm_p.elapsed().as_nanos() as u64;
                                // t1 = Wr @ Xr
                                let tw = Instant::now();
                                let wr_sc = quantize_packed_f32_to_f16_aarch64(&wr_f, &mut wr_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    use_hw_fp16,
                                    &wr_h,
                                    &[],
                                    wr_sc,
                                    &xr_h,
                                    &[],
                                    xr_sc,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t1,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                // t2 = Wi @ Xi
                                let tw = Instant::now();
                                let wi_sc = quantize_packed_f32_to_f16_aarch64(&wi_f, &mut wr_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    use_hw_fp16,
                                    &wr_h,
                                    &[],
                                    wi_sc,
                                    &xi_h,
                                    &[],
                                    xi_sc,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t2,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                // yi = (Wr + Wi) @ (Xr + Xi), overwriting `wr_f` in-place.
                                let tw = Instant::now();
                                add_slice_f32_inplace_aarch64(&mut wr_f, &wi_f);
                                let ws_sc = quantize_packed_f32_to_f16_aarch64(&wr_f, &mut wr_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    use_hw_fp16,
                                    &wr_h,
                                    &[],
                                    ws_sc,
                                    &xs_h,
                                    &[],
                                    xs_sc,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yi,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            } else {
                                let tgm0 = Instant::now();
                                for ((s, &r), &i) in x_sum.iter_mut().zip(xr.iter()).zip(xi.iter())
                                {
                                    *s = r + i;
                                }
                                gm_local += tgm0.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                // t1 = Wr @ Xr
                                pack_x_f32_aarch64(xr, c_in, b_cur, &mut xr_p);
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    false,
                                    &[],
                                    &wr_f,
                                    1.0,
                                    &[],
                                    &xr_p,
                                    1.0,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t1,
                                );
                                // t2 = Wi @ Xi
                                pack_x_f32_aarch64(xi, c_in, b_cur, &mut xr_p);
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    false,
                                    &[],
                                    &wi_f,
                                    1.0,
                                    &[],
                                    &xr_p,
                                    1.0,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t2,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                // yi = (Wr + Wi) @ (Xr + Xi), overwriting `wr_f` in-place.
                                let tw = Instant::now();
                                add_slice_f32_inplace_aarch64(&mut wr_f, &wi_f);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                pack_x_f32_aarch64(&x_sum, c_in, b_cur, &mut xr_p);
                                gemm_aarch64_real_prepacked(
                                    mode,
                                    false,
                                    &[],
                                    &wr_f,
                                    1.0,
                                    &[],
                                    &xr_p,
                                    1.0,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    1.0,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yi,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            }
                            let tgm_c = Instant::now();
                            combine_3mul_f32_aarch64(&t1, &t2, yr, yi);
                            gm_local += tgm_c.elapsed().as_nanos() as u64;
                        }
                    }
                }
                w_prep_ns.fetch_add(wp_local, Ordering::Relaxed);
                gemm_ns.fetch_add(gm_local, Ordering::Relaxed);
            });
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mat_sz = c_out * c_in;
            let fft_chunk = FFT_BINS.div_ceil(pool.num_threads().max(1));
            pool.parallel_for(FFT_BINS, fft_chunk, |b_s, b_e| {
                let mut wr_bin = vec![0.0f32; mat_sz];
                let mut wi_bin = vec![0.0f32; mat_sz];
                let mut w_sim_h = if is_fp16 {
                    vec![0u16; mat_sz]
                } else {
                    Vec::new()
                };
                let mut xr_sim_h = if is_fp16 {
                    vec![0u16; active_x]
                } else {
                    Vec::new()
                };
                let mut xi_sim_h = if is_fp16 {
                    vec![0u16; active_x]
                } else {
                    Vec::new()
                };
                let mut x_sum = vec![0.0f32; active_x];
                let mut xs_sim_h = if is_fp16 {
                    vec![0u16; active_x]
                } else {
                    Vec::new()
                };
                let mut t1 = vec![0.0f32; active_y];
                let mut t2 = vec![0.0f32; active_y];
                // SAFETY: Read-only weight buffer stays alive for the enclosing `parallel_for`.
                let w_slice = unsafe { std::slice::from_raw_parts(w_ro.as_ptr(), w_len) };
                let mut wp_local = 0u64;
                let mut gm_local = 0u64;

                for b in b_s..b_e {
                    let tw = Instant::now();
                    transform_w_rfft64_bin_scalar(
                        w_slice,
                        c_out,
                        c_in,
                        kernel,
                        b,
                        &cos_tbl[b],
                        &sin_tbl[b],
                        &mut wr_bin,
                        &mut wi_bin,
                    );
                    wp_local += tw.elapsed().as_nanos() as u64;
                    // SAFETY: Workers own disjoint bins `b`.
                    unsafe {
                        let xr = std::slice::from_raw_parts(
                            xr_ro.as_ptr().add(b * bin_stride_x),
                            active_x,
                        );
                        let xi = std::slice::from_raw_parts(
                            xi_ro.as_ptr().add(b * bin_stride_x),
                            active_x,
                        );
                        let yr = std::slice::from_raw_parts_mut(
                            yr_mut.as_ptr().add(b * bin_stride_y),
                            active_y,
                        );
                        let yi = std::slice::from_raw_parts_mut(
                            yi_mut.as_ptr().add(b * bin_stride_y),
                            active_y,
                        );

                        if b == 0 || b == FFT_HALF {
                            if is_fp16 {
                                let tw = Instant::now();
                                let wrs = simulate_f16_scaled_panel_u16(&wr_bin, &mut w_sim_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                let xrs = simulate_f16_scaled_panel_u16(xr, &mut xr_sim_h);
                                gemm_host_f16_acc_exact(
                                    &w_sim_h,
                                    &xr_sim_h,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    wrs * xrs,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yr,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            } else {
                                let tgm = Instant::now();
                                gemm_host_acc(&wr_bin, xr, c_out, c_in, b_cur, 1.0, false, yr);
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            }
                        } else {
                            let tgm0 = Instant::now();
                            for ((s, &r), &i) in x_sum.iter_mut().zip(xr.iter()).zip(xi.iter()) {
                                *s = r + i;
                            }
                            gm_local += tgm0.elapsed().as_nanos() as u64;
                            if is_fp16 {
                                let tw = Instant::now();
                                let wrs = simulate_f16_scaled_panel_u16(&wr_bin, &mut w_sim_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                let xrs = simulate_f16_scaled_panel_u16(xr, &mut xr_sim_h);
                                gemm_host_f16_acc_exact(
                                    &w_sim_h,
                                    &xr_sim_h,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    wrs * xrs,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t1,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                let tw = Instant::now();
                                let wis = simulate_f16_scaled_panel_u16(&wi_bin, &mut w_sim_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                let xis = simulate_f16_scaled_panel_u16(xi, &mut xi_sim_h);
                                gemm_host_f16_acc_exact(
                                    &w_sim_h,
                                    &xi_sim_h,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    wis * xis,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    &mut t2,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                let tw = Instant::now();
                                for (r, &i) in wr_bin.iter_mut().zip(wi_bin.iter()) {
                                    *r += i;
                                }
                                let wss = simulate_f16_scaled_panel_u16(&wr_bin, &mut w_sim_h);
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                let xss = simulate_f16_scaled_panel_u16(&x_sum, &mut xs_sim_h);
                                gemm_host_f16_acc_exact(
                                    &w_sim_h,
                                    &xs_sim_h,
                                    c_out,
                                    c_in,
                                    b_cur,
                                    wss * xss,
                                    FP16_K_CHUNK_RFFT,
                                    false,
                                    yi,
                                );
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            } else {
                                let tgm = Instant::now();
                                gemm_host_acc(&wr_bin, xr, c_out, c_in, b_cur, 1.0, false, &mut t1);
                                gemm_host_acc(&wi_bin, xi, c_out, c_in, b_cur, 1.0, false, &mut t2);
                                gm_local += tgm.elapsed().as_nanos() as u64;
                                let tw = Instant::now();
                                for (r, &i) in wr_bin.iter_mut().zip(wi_bin.iter()) {
                                    *r += i;
                                }
                                wp_local += tw.elapsed().as_nanos() as u64;
                                let tgm = Instant::now();
                                gemm_host_acc(&wr_bin, &x_sum, c_out, c_in, b_cur, 1.0, false, yi);
                                gm_local += tgm.elapsed().as_nanos() as u64;
                            }
                            let tgm_c = Instant::now();
                            for idx in 0..active_y {
                                let a = t1[idx];
                                let c = t2[idx];
                                yr[idx] = a - c;
                                yi[idx] = yi[idx] - a - c;
                            }
                            gm_local += tgm_c.elapsed().as_nanos() as u64;
                        }
                    }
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

        // Phase 3: Inverse RFFT-64 + bias + interleave into output `[c_out, t_out]`.
        let to_t = Instant::now();
        let yr_ro = SendConstPtr(scratch.y_re.as_ptr());
        let yi_ro = SendConstPtr(scratch.y_im.as_ptr());
        pool.parallel_for(c_out, 1, |oc_s, oc_e| {
            let yr_base = yr_ro.as_ptr();
            let yi_base = yi_ro.as_ptr();
            let o_base = out_ptr.as_ptr();
            let bp = b_ptr.map(|p| p.as_ptr());
            let mut re = [0.0f32; FFT_BINS];
            let mut im = [0.0f32; FFT_BINS];
            let mut time_out = [0.0f32; FFT_N];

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
                    let mut tile_re = [[zero; 4]; FFT_BINS];
                    let mut tile_im = [[zero; 4]; FFT_BINS];
                    let mut re4 = [zero; FFT_BINS];
                    let mut im4 = [zero; FFT_BINS];
                    let mut out4 = [zero; FFT_N];
                    let mut bi = 0usize;
                    while bi + 16 <= b_cur {
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_y + oc * b_cur + bi;
                            // SAFETY: `bi + 16 <= b_cur` (full 64 B cache line load).
                            unsafe {
                                let pr = yr_base.add(off);
                                let pi = yi_base.add(off);
                                tile_re[b][0] = vld1q_f32(pr);
                                tile_re[b][1] = vld1q_f32(pr.add(4));
                                tile_re[b][2] = vld1q_f32(pr.add(8));
                                tile_re[b][3] = vld1q_f32(pr.add(12));
                                tile_im[b][0] = vld1q_f32(pi);
                                tile_im[b][1] = vld1q_f32(pi.add(4));
                                tile_im[b][2] = vld1q_f32(pi.add(8));
                                tile_im[b][3] = vld1q_f32(pi.add(12));
                            }
                        }
                        for g in 0..4 {
                            for b in 0..FFT_BINS {
                                re4[b] = tile_re[b][g];
                                im4[b] = tile_im[b][g];
                            }
                            plan.inverse_unitary_4(&re4, &im4, &mut out4);
                            // SAFETY: `g * 4 + 3 < 16 <= b_cur - bi`.
                            unsafe {
                                scatter_window_4_aarch64(
                                    o_row,
                                    t_out,
                                    &lanes,
                                    blk0 + bi + g * 4,
                                    m_out,
                                    dilation,
                                    vbias,
                                    &out4,
                                );
                            }
                        }
                        bi += 16;
                    }
                    while bi + 4 <= b_cur {
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_y + oc * b_cur + bi;
                            // SAFETY: Valid index within `y_re`/`y_im` and `bi + 4 <= b_cur`.
                            unsafe {
                                re4[b] = vld1q_f32(yr_base.add(off));
                                im4[b] = vld1q_f32(yi_base.add(off));
                            }
                        }
                        plan.inverse_unitary_4(&re4, &im4, &mut out4);
                        // SAFETY: `bi + 4 <= b_cur`.
                        unsafe {
                            scatter_window_4_aarch64(
                                o_row,
                                t_out,
                                &lanes,
                                blk0 + bi,
                                m_out,
                                dilation,
                                vbias,
                                &out4,
                            );
                        }
                        bi += 4;
                    }
                    while bi < b_cur {
                        for b in 0..FFT_BINS {
                            let off = b * bin_stride_y + oc * b_cur + bi;
                            // SAFETY: Valid index within `y_re` / `y_im`.
                            unsafe {
                                re[b] = *yr_base.add(off);
                                im[b] = *yi_base.add(off);
                            }
                        }
                        plan.inverse_unitary(&re, &im, &mut time_out);
                        let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                        let q0 = l_blk * m_out;
                        let o_take = (lane.out_len - q0).min(m_out);
                        for (oi, &yv) in time_out.iter().enumerate().take(o_take) {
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
                for bi in 0..b_cur {
                    for b in 0..FFT_BINS {
                        let off = b * bin_stride_y + oc * b_cur + bi;
                        // SAFETY: Valid index within `y_re` / `y_im`.
                        unsafe {
                            re[b] = *yr_base.add(off);
                            im[b] = *yi_base.add(off);
                        }
                    }
                    plan.inverse_unitary(&re, &im, &mut time_out);
                    let (lane, l_blk) = locate_block(&lanes, blk0 + bi);
                    let q0 = l_blk * m_out;
                    let o_take = (lane.out_len - q0).min(m_out);
                    for (oi, &yv) in time_out.iter().enumerate().take(o_take) {
                        let to = (q0 + oi) * dilation + lane.out_residue;
                        // SAFETY: `to < t_out` and worker owns row `oc`.
                        unsafe {
                            *o_row.add(to) = yv + bv;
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
