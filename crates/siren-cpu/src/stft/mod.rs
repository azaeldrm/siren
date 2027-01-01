//! General-length FFT/IFFT, STFT, and inverse STFT kernels.
//!
//! Provides plain scalar references (`*_plain`) alongside runtime-dispatched
//! `x86_64` AVX2+FMA and `aarch64` NEON implementations. Supports arbitrary
//! `n_fft` (including non-power-of-two sizes like 20) as well as powers of two.

use std::f64::consts::PI;

use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint frame/row ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint frame/row ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Dense table cutoff for small `n_fft` STFT/iSTFT. Below or at this size,
/// precomputed window-folded cosine/sine matrices outperform general FFT.
const DENSE_DFT_MAX_N: usize = 128;

// ============================================================================
// Reflection helper
// ============================================================================

/// Reflect an arbitrary signed index into `0..len` without panicking even
/// when `len == 1` or padding exceeds `len`.
#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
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

// ============================================================================
// Direct real DFT / IDFT (plain scalar references)
// ============================================================================

/// Direct real DFT of `frame` (length `n_fft`), writing `n_fft / 2 + 1` bins
/// into `out_re` and `out_im`.
pub fn dft_real_plain(frame: &[f32], out_re: &mut [f32], out_im: &mut [f32]) {
    let n_fft = frame.len();
    if n_fft == 0 {
        return;
    }
    let n_bins = n_fft / 2 + 1;
    assert!(out_re.len() >= n_bins, "out_re buffer too short");
    assert!(out_im.len() >= n_bins, "out_im buffer too short");

    let two_pi_over_n = 2.0 * PI / n_fft as f64;
    for k in 0..n_bins {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let step = two_pi_over_n * k as f64;
        for (n, &sample) in frame.iter().enumerate() {
            let angle = step * n as f64;
            let (s, c) = angle.sin_cos();
            let v = sample as f64;
            re += v * c;
            im -= v * s;
        }
        out_re[k] = re as f32;
        out_im[k] = im as f32;
    }
}

/// Direct inverse real DFT from `n_fft / 2 + 1` bins into `out` (length
/// `n_fft`), scaling by `1 / n_fft`.
///
/// Weights DC (and Nyquist for even `n_fft`) by `1.0`, and interior bins by
/// `2.0`.
pub fn idft_real_plain(re: &[f32], im: &[f32], n_fft: usize, out: &mut [f32]) {
    if n_fft == 0 {
        return;
    }
    let n_bins = n_fft / 2 + 1;
    assert!(re.len() >= n_bins, "re buffer too short");
    assert!(im.len() >= n_bins, "im buffer too short");
    assert!(out.len() >= n_fft, "out buffer too short");

    let even = n_fft.is_multiple_of(2);
    let inv_n = 1.0 / n_fft as f64;
    let two_pi_over_n = 2.0 * PI * inv_n;

    for (n, dst) in out.iter_mut().take(n_fft).enumerate() {
        let mut acc = re[0] as f64;
        let step = two_pi_over_n * n as f64;
        let last_interior = if even { n_bins - 1 } else { n_bins };
        for k in 1..last_interior {
            let angle = step * k as f64;
            let (s, c) = angle.sin_cos();
            acc += 2.0 * (re[k] as f64 * c - im[k] as f64 * s);
        }
        if even && n_bins > 1 {
            let k = n_bins - 1;
            let sign = if n.is_multiple_of(2) { 1.0 } else { -1.0 };
            acc += re[k] as f64 * sign;
        }
        *dst = (acc * inv_n) as f32;
    }
}

// ============================================================================

mod fft;
mod simd;
use fft::FftPlan;
pub use fft::{fft_complex, fft_complex_plain};
#[cfg(not(target_arch = "aarch64"))]
use simd::dot_f32_scalar;
#[cfg(target_arch = "x86_64")]
use simd::{dot2_f32_avx2, idft_row_avx2};
#[cfg(target_arch = "aarch64")]
use simd::{dot2_f32_neon, idft_row_neon};

struct DenseDftTables {
    /// Padded row width (multiple of 8) for forward tables.
    fwd_stride: usize,
    /// `[n_bins, fwd_stride]`: `window[n] * cos(2*pi*k*n/n_fft)`.
    fwd_cos: Vec<f32>,
    /// `[n_bins, fwd_stride]`: `-window[n] * sin(2*pi*k*n/n_fft)`.
    fwd_sin: Vec<f32>,
    /// Padded row width (multiple of 8) for inverse tables.
    inv_stride: usize,
    /// `[n_fft, inv_stride]`: `window[n] * (w_k / n_fft) * cos(2*pi*k*n/n_fft)`.
    inv_cos: Vec<f32>,
    /// `[n_fft, inv_stride]`: `window[n] * (w_k / n_fft) * sin(2*pi*k*n/n_fft)`.
    inv_sin: Vec<f32>,
}

impl DenseDftTables {
    fn new(n_fft: usize, window: &[f32]) -> Self {
        let n_bins = n_fft / 2 + 1;
        let fwd_stride = n_fft.next_multiple_of(8);
        let inv_stride = n_bins.next_multiple_of(8);
        let mut fwd_cos = vec![0.0f32; n_bins * fwd_stride];
        let mut fwd_sin = vec![0.0f32; n_bins * fwd_stride];
        let mut inv_cos = vec![0.0f32; n_fft * inv_stride];
        let mut inv_sin = vec![0.0f32; n_fft * inv_stride];

        let two_pi_over_n = 2.0 * PI / n_fft as f64;
        let inv_n = 1.0 / n_fft as f64;
        let even = n_fft.is_multiple_of(2);

        for k in 0..n_bins {
            let row = k * fwd_stride;
            let step = two_pi_over_n * k as f64;
            for n in 0..n_fft {
                let (s, c) = (step * n as f64).sin_cos();
                let w = window[n] as f64;
                fwd_cos[row + n] = (w * c) as f32;
                fwd_sin[row + n] = (-w * s) as f32;
            }
        }

        for n in 0..n_fft {
            let row = n * inv_stride;
            let step = two_pi_over_n * n as f64;
            let w_win = window[n] as f64 * inv_n;
            for k in 0..n_bins {
                let wk = if k == 0 || (even && k == n_bins - 1) {
                    1.0
                } else {
                    2.0
                };
                let (s, c) = (step * k as f64).sin_cos();
                inv_cos[row + k] = (w_win * wk * c) as f32;
                inv_sin[row + k] = (w_win * wk * s) as f32;
            }
        }

        Self {
            fwd_stride,
            fwd_cos,
            fwd_sin,
            inv_stride,
            inv_cos,
            inv_sin,
        }
    }
}

/// Precomputed STFT / inverse STFT plan with periodic Hann windowing.
pub struct StftPlan {
    n_fft: usize,
    hop_length: usize,
    n_bins: usize,
    window: Vec<f32>,
    dense: Option<DenseDftTables>,
    fft: Option<FftPlan>,
}

impl StftPlan {
    /// Build a plan for `n_fft` samples and `hop_length` stride using a
    /// periodic Hann window `0.5 - 0.5 * cos(2 * pi * i / n_fft)`.
    pub fn new(n_fft: usize, hop_length: usize) -> Self {
        assert!(n_fft >= 1, "n_fft must be >= 1");
        assert!(hop_length >= 1, "hop_length must be >= 1");
        let n_bins = n_fft / 2 + 1;
        let window: Vec<f32> = (0..n_fft)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n_fft as f64).cos()) as f32)
            .collect();

        let (dense, fft) = if n_fft <= DENSE_DFT_MAX_N {
            (Some(DenseDftTables::new(n_fft, &window)), None)
        } else {
            (None, Some(FftPlan::new(n_fft)))
        };

        Self {
            n_fft,
            hop_length,
            n_bins,
            window,
            dense,
            fft,
        }
    }

    #[inline]
    pub fn n_fft(&self) -> usize {
        self.n_fft
    }

    #[inline]
    pub fn hop_length(&self) -> usize {
        self.hop_length
    }

    #[inline]
    pub fn n_bins(&self) -> usize {
        self.n_bins
    }

    #[inline]
    pub fn window(&self) -> &[f32] {
        &self.window
    }

    /// Fill one centered reflect-padded frame starting at `fr * hop_length - n_fft / 2`.
    #[inline]
    fn fill_frame(&self, signal: &[f32], fr: usize, dst: &mut [f32]) {
        let len = signal.len();
        let pad = (self.n_fft / 2) as isize;
        let start = (fr * self.hop_length) as isize - pad;
        if start >= 0 && (start as usize) + self.n_fft <= len {
            let s = start as usize;
            dst[..self.n_fft].copy_from_slice(&signal[s..s + self.n_fft]);
        } else {
            for (i, d) in dst.iter_mut().take(self.n_fft).enumerate() {
                *d = signal[reflect_index(start + i as isize, len)];
            }
        }
    }

    /// Compute one STFT frame (`mag` in `row[0..n_bins]`, `phase` in `row[n_bins..2*n_bins]`).
    fn compute_stft_frame_fast(
        &self,
        frame_padded: &[f32],
        fft_re: &mut [f32],
        fft_im: &mut [f32],
        row: &mut [f32],
        #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
    ) {
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;

        if let Some(ref d) = self.dense {
            let stride = d.fwd_stride;
            let f_slice = &frame_padded[..stride];
            for k in 0..n_bins {
                let off = k * stride;
                let cos_row = &d.fwd_cos[off..off + stride];
                let sin_row = &d.fwd_sin[off..off + stride];
                let (re, im) = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2_fma {
                            // SAFETY: Feature check passed and slices all have length `stride`.
                            unsafe { dot2_f32_avx2(f_slice, cos_row, sin_row) }
                        } else {
                            (
                                dot_f32_scalar(f_slice, cos_row),
                                dot_f32_scalar(f_slice, sin_row),
                            )
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON is baseline on aarch64 and slices all have length `stride`.
                        unsafe { dot2_f32_neon(f_slice, cos_row, sin_row) }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    {
                        (
                            dot_f32_scalar(f_slice, cos_row),
                            dot_f32_scalar(f_slice, sin_row),
                        )
                    }
                };
                row[k] = (re * re + im * im).sqrt();
                row[n_bins + k] = im.atan2(re);
            }
        } else if let Some(ref plan) = self.fft {
            for i in 0..n_fft {
                fft_re[i] = frame_padded[i] * self.window[i];
                fft_im[i] = 0.0;
            }
            plan.execute_fast(fft_re, fft_im, false);
            for k in 0..n_bins {
                let re = fft_re[k];
                let im = fft_im[k];
                row[k] = (re * re + im * im).sqrt();
                row[n_bins + k] = im.atan2(re);
            }
        }
    }

    /// Compute one windowed inverse frame from `re_padded`/`im_padded` into `out_frame[..n_fft]`.
    fn compute_istft_frame_fast(
        &self,
        re_buf: &mut [f32],
        im_buf: &mut [f32],
        out_frame: &mut [f32],
        #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
    ) {
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;

        if let Some(ref d) = self.dense {
            let stride = d.inv_stride;
            let r_slice = &re_buf[..stride];
            let i_slice = &im_buf[..stride];
            for n in 0..n_fft {
                let off = n * stride;
                let cos_row = &d.inv_cos[off..off + stride];
                let sin_row = &d.inv_sin[off..off + stride];
                out_frame[n] = {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx2_fma {
                            // SAFETY: Feature check passed and slices all have length `stride`.
                            unsafe { idft_row_avx2(r_slice, i_slice, cos_row, sin_row) }
                        } else {
                            let mut acc = 0.0f32;
                            for k in 0..n_bins {
                                acc += r_slice[k] * cos_row[k] - i_slice[k] * sin_row[k];
                            }
                            acc
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        // SAFETY: NEON is baseline on aarch64 and slices all have length `stride`.
                        unsafe { idft_row_neon(r_slice, i_slice, cos_row, sin_row) }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    {
                        let mut acc = 0.0f32;
                        for k in 0..n_bins {
                            acc += r_slice[k] * cos_row[k] - i_slice[k] * sin_row[k];
                        }
                        acc
                    }
                };
            }
        } else if let Some(ref plan) = self.fft {
            // Fill Hermitian-symmetric upper bins for inverse complex FFT.
            let last = if n_fft.is_multiple_of(2) {
                n_bins - 1
            } else {
                n_bins
            };
            for k in 1..last {
                re_buf[n_fft - k] = re_buf[k];
                im_buf[n_fft - k] = -im_buf[k];
            }
            plan.execute_fast(re_buf, im_buf, true);
            for n in 0..n_fft {
                out_frame[n] = re_buf[n] * self.window[n];
            }
        }
    }

    /// Plain scalar reference STFT producing `[n_frames, 2 * n_bins]` with
    /// `(magnitude, phase)` layout and centered reflect padding.
    pub fn stft_mag_phase_plain(&self, signal: &[f32]) -> Vec<f32> {
        if signal.is_empty() {
            return Vec::new();
        }
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let n_frames = signal.len() / self.hop_length + 1;
        let mut out = vec![0.0f32; n_frames * 2 * n_bins];
        let mut frame = vec![0.0f32; n_fft];
        let mut re = vec![0.0f32; n_bins];
        let mut im = vec![0.0f32; n_bins];

        for fr in 0..n_frames {
            self.fill_frame(signal, fr, &mut frame);
            for (s, &w) in frame.iter_mut().zip(self.window.iter()) {
                *s *= w;
            }
            dft_real_plain(&frame, &mut re, &mut im);
            let row = &mut out[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
            for k in 0..n_bins {
                row[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
                row[n_bins + k] = im[k].atan2(re[k]);
            }
        }
        out
    }

    /// Fast SIMD STFT producing `[n_frames, 2 * n_bins]` with `(magnitude,
    /// phase)` layout and centered reflect padding.
    pub fn stft_mag_phase(&self, signal: &[f32]) -> Vec<f32> {
        if signal.is_empty() {
            return Vec::new();
        }
        let n_bins = self.n_bins;
        let n_frames = signal.len() / self.hop_length + 1;
        let mut out = vec![0.0f32; n_frames * 2 * n_bins];

        let frame_len = self.dense.as_ref().map_or(self.n_fft, |d| d.fwd_stride);
        let mut frame_padded = vec![0.0f32; frame_len];
        let mut fft_re = if self.fft.is_some() {
            vec![0.0f32; self.n_fft]
        } else {
            Vec::new()
        };
        let mut fft_im = if self.fft.is_some() {
            vec![0.0f32; self.n_fft]
        } else {
            Vec::new()
        };

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        for fr in 0..n_frames {
            self.fill_frame(signal, fr, &mut frame_padded);
            let row = &mut out[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
            self.compute_stft_frame_fast(
                &frame_padded,
                &mut fft_re,
                &mut fft_im,
                row,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
        }
        out
    }

    /// Multithreaded STFT using `pool`.
    pub fn stft_mag_phase_par(&self, pool: &CpuPool, signal: &[f32]) -> Vec<f32> {
        if signal.is_empty() {
            return Vec::new();
        }
        let n_frames = signal.len() / self.hop_length + 1;
        if pool.num_threads() == 1 || n_frames < 16 {
            return self.stft_mag_phase(signal);
        }
        let n_bins = self.n_bins;
        let row_len = 2usize.checked_mul(n_bins).expect("stft row_len overflow");
        let total = n_frames
            .checked_mul(row_len)
            .expect("stft output size overflow");
        let mut out = vec![0.0f32; total];
        let frame_len = self.dense.as_ref().map_or(self.n_fft, |d| d.fwd_stride);
        let out_ptr = SendMutPtr(out.as_mut_ptr());

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        pool.parallel_for(n_frames, 8, |start, end| {
            let mut frame_padded = vec![0.0f32; frame_len];
            let mut fft_re = if self.fft.is_some() {
                vec![0.0f32; self.n_fft]
            } else {
                Vec::new()
            };
            let mut fft_im = if self.fft.is_some() {
                vec![0.0f32; self.n_fft]
            } else {
                Vec::new()
            };
            for fr in start..end {
                self.fill_frame(signal, fr, &mut frame_padded);
                // SAFETY: Each worker receives a disjoint `start..end` range of rows within `out`.
                let row = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(fr * row_len), row_len)
                };
                self.compute_stft_frame_fast(
                    &frame_padded,
                    &mut fft_re,
                    &mut fft_im,
                    row,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2_fma,
                );
            }
        });
        out
    }

    /// Plain scalar reference inverse STFT from `[n_frames, 2 * n_bins]`
    /// `(mag, phase)` spectrogram. Returns `(n_frames - 1) * hop_length` samples.
    pub fn istft_mag_phase_plain(&self, spec: &[f32], n_frames: usize) -> Vec<f32> {
        self.istft_plain_inner(spec, n_frames, false)
    }

    /// Fast SIMD inverse STFT from `[n_frames, 2 * n_bins]` `(mag, phase)`.
    pub fn istft_mag_phase(&self, spec: &[f32], n_frames: usize) -> Vec<f32> {
        self.istft_fast_inner(spec, n_frames, false)
    }

    /// Multithreaded inverse STFT from `[n_frames, 2 * n_bins]` `(mag, phase)`.
    pub fn istft_mag_phase_par(&self, pool: &CpuPool, spec: &[f32], n_frames: usize) -> Vec<f32> {
        self.istft_par_inner(pool, spec, n_frames, false)
    }

    /// Plain scalar reference inverse STFT from `[n_frames, 2 * n_bins]`
    /// `(log_mag, sin_phase_arg)` where `mag = exp(row[k])` and
    /// `ph = sin(row[n_bins + k])`.
    pub fn istft_logmag_sinphase_plain(&self, spec: &[f32], n_frames: usize) -> Vec<f32> {
        self.istft_plain_inner(spec, n_frames, true)
    }

    /// Fast SIMD inverse STFT from `[n_frames, 2 * n_bins]`
    /// `(log_mag, sin_phase_arg)` where `mag = exp(row[k])` and
    /// `ph = sin(row[n_bins + k])`.
    pub fn istft_logmag_sinphase(&self, spec: &[f32], n_frames: usize) -> Vec<f32> {
        self.istft_fast_inner(spec, n_frames, true)
    }

    /// Multithreaded inverse STFT from `(log_mag, sin_phase_arg)`.
    pub fn istft_logmag_sinphase_par(
        &self,
        pool: &CpuPool,
        spec: &[f32],
        n_frames: usize,
    ) -> Vec<f32> {
        self.istft_par_inner(pool, spec, n_frames, true)
    }

    #[inline]
    fn decode_spec_row(&self, row: &[f32], logmag_sinphase: bool, re: &mut [f32], im: &mut [f32]) {
        let n_bins = self.n_bins;
        if logmag_sinphase {
            for k in 0..n_bins {
                let mag = row[k].exp();
                let ph = row[n_bins + k].sin();
                let (s, c) = ph.sin_cos();
                re[k] = mag * c;
                im[k] = mag * s;
            }
        } else {
            for k in 0..n_bins {
                let mag = row[k];
                let ph = row[n_bins + k];
                let (s, c) = ph.sin_cos();
                re[k] = mag * c;
                im[k] = mag * s;
            }
        }
    }

    fn istft_plain_inner(&self, spec: &[f32], n_frames: usize, logmag_sinphase: bool) -> Vec<f32> {
        if n_frames <= 1 {
            return Vec::new();
        }
        let n_fft = self.n_fft;
        let hop = self.hop_length;
        let n_bins = self.n_bins;
        let spec_len = n_frames
            .checked_mul(2)
            .and_then(|v| v.checked_mul(n_bins))
            .expect("istft spec size overflow");
        assert!(spec.len() >= spec_len, "spec buffer too short");

        let out_len = (n_frames - 1) * hop;
        let total_len = out_len + n_fft;
        let pad = n_fft / 2;
        let mut audio = vec![0.0f32; total_len];
        let mut wsum = vec![0.0f32; total_len];
        let mut re = vec![0.0f32; n_bins];
        let mut im = vec![0.0f32; n_bins];
        let mut frame = vec![0.0f32; n_fft];

        for fr in 0..n_frames {
            let row = &spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
            self.decode_spec_row(row, logmag_sinphase, &mut re, &mut im);
            idft_real_plain(&re, &im, n_fft, &mut frame);
            let pos = fr * hop;
            for i in 0..n_fft {
                let w = self.window[i];
                audio[pos + i] += frame[i] * w;
                wsum[pos + i] += w * w;
            }
        }

        let mut out = Vec::with_capacity(out_len);
        for i in pad..pad + out_len {
            let w = wsum[i];
            out.push(if w > 1e-11 { audio[i] / w } else { audio[i] });
        }
        out
    }

    fn istft_fast_inner(&self, spec: &[f32], n_frames: usize, logmag_sinphase: bool) -> Vec<f32> {
        if n_frames <= 1 {
            return Vec::new();
        }
        let n_fft = self.n_fft;
        let hop = self.hop_length;
        let n_bins = self.n_bins;
        let spec_len = n_frames
            .checked_mul(2)
            .and_then(|v| v.checked_mul(n_bins))
            .expect("istft spec size overflow");
        assert!(spec.len() >= spec_len, "spec buffer too short");

        let out_len = (n_frames - 1) * hop;
        let total_len = out_len + n_fft;
        let pad = n_fft / 2;
        let mut audio = vec![0.0f32; total_len];
        let mut wsum = vec![0.0f32; total_len];
        let buf_len = self.dense.as_ref().map_or(n_fft, |d| d.inv_stride);
        let mut re_buf = vec![0.0f32; buf_len];
        let mut im_buf = vec![0.0f32; buf_len];
        let mut frame = vec![0.0f32; n_fft];
        let win_sq: Vec<f32> = self.window.iter().map(|&w| w * w).collect();

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        for fr in 0..n_frames {
            let row = &spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
            self.decode_spec_row(row, logmag_sinphase, &mut re_buf, &mut im_buf);
            self.compute_istft_frame_fast(
                &mut re_buf,
                &mut im_buf,
                &mut frame,
                #[cfg(target_arch = "x86_64")]
                use_avx2_fma,
            );
            let pos = fr * hop;
            for i in 0..n_fft {
                audio[pos + i] += frame[i];
                wsum[pos + i] += win_sq[i];
            }
        }

        let mut out = Vec::with_capacity(out_len);
        for i in pad..pad + out_len {
            let w = wsum[i];
            out.push(if w > 1e-11 { audio[i] / w } else { audio[i] });
        }
        out
    }

    fn istft_par_inner(
        &self,
        pool: &CpuPool,
        spec: &[f32],
        n_frames: usize,
        logmag_sinphase: bool,
    ) -> Vec<f32> {
        if n_frames <= 1 {
            return Vec::new();
        }
        if pool.num_threads() == 1 || n_frames < 16 {
            return self.istft_fast_inner(spec, n_frames, logmag_sinphase);
        }
        let n_fft = self.n_fft;
        let hop = self.hop_length;
        let n_bins = self.n_bins;
        let spec_len = n_frames
            .checked_mul(2)
            .and_then(|v| v.checked_mul(n_bins))
            .expect("istft spec size overflow");
        assert!(spec.len() >= spec_len, "spec buffer too short");

        let mut frames = vec![0.0f32; n_frames * n_fft];
        let buf_len = self.dense.as_ref().map_or(n_fft, |d| d.inv_stride);
        let frames_ptr = SendMutPtr(frames.as_mut_ptr());

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        pool.parallel_for(n_frames, 8, |start, end| {
            let mut re_buf = vec![0.0f32; buf_len];
            let mut im_buf = vec![0.0f32; buf_len];
            for fr in start..end {
                let row = &spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
                self.decode_spec_row(row, logmag_sinphase, &mut re_buf, &mut im_buf);
                // SAFETY: Each worker receives a disjoint `start..end` range of frames.
                let out_frame = unsafe {
                    std::slice::from_raw_parts_mut(frames_ptr.as_ptr().add(fr * n_fft), n_fft)
                };
                self.compute_istft_frame_fast(
                    &mut re_buf,
                    &mut im_buf,
                    out_frame,
                    #[cfg(target_arch = "x86_64")]
                    use_avx2_fma,
                );
            }
        });

        let out_len = (n_frames - 1) * hop;
        let total_len = out_len + n_fft;
        let pad = n_fft / 2;
        let mut audio = vec![0.0f32; total_len];
        let mut wsum = vec![0.0f32; total_len];
        let win_sq: Vec<f32> = self.window.iter().map(|&w| w * w).collect();

        for fr in 0..n_frames {
            let pos = fr * hop;
            let frame = &frames[fr * n_fft..(fr + 1) * n_fft];
            for i in 0..n_fft {
                audio[pos + i] += frame[i];
                wsum[pos + i] += win_sq[i];
            }
        }

        let mut out = Vec::with_capacity(out_len);
        for i in pad..pad + out_len {
            let w = wsum[i];
            out.push(if w > 1e-11 { audio[i] / w } else { audio[i] });
        }
        out
    }
}

#[cfg(test)]
mod tests;
