//! Streaming overlap-add inverse STFT with periodic Hann windowing and
//! centered padding removal (`pad = n_fft / 2`).

use std::f64::consts::PI;

use siren_core::{SirenError, SirenResult};

use crate::pool::CpuPool;

// ============================================================================
// Precomputed power-of-two radix-2 inverse FFT plan (zero per-frame recompute)
// ============================================================================

struct Radix2IfftPlan {
    n: usize,
    inv_n: f32,
    bitrev: Vec<usize>,
    /// Packed `(tw_re, tw_im)` per butterfly stage with inverse sign (`+2*pi*j/len`).
    /// Stage with `half = 1 << s` starts at offset `half - 1` and has `half` entries.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Radix2IfftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n >= 2 && n.is_power_of_two());
        let log2_n = n.trailing_zeros();
        let mut bitrev = vec![0usize; n];
        for (i, dst) in bitrev.iter_mut().enumerate() {
            *dst = i.reverse_bits() >> (usize::BITS - log2_n);
        }
        let mut tw_re = Vec::with_capacity(n - 1);
        let mut tw_im = Vec::with_capacity(n - 1);
        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let step = 2.0 * PI / len as f64;
            for j in 0..half {
                let (s, c) = (step * j as f64).sin_cos();
                tw_re.push(c as f32);
                tw_im.push(s as f32);
            }
            half = len;
        }
        Self {
            n,
            inv_n: 1.0 / n as f32,
            bitrev,
            tw_re,
            tw_im,
        }
    }

    fn ifft_plain(&self, re: &mut [f32], im: &mut [f32]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let tw_off = half - 1;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];
            let mut base = 0usize;
            while base < n {
                for j in 0..half {
                    let wr = tw_r[j];
                    let wi = tw_i[j];
                    let i0 = base + j;
                    let i1 = i0 + half;
                    let vr = re[i1];
                    let vi = im[i1];
                    let tr = vr * wr - vi * wi;
                    let ti = vr * wi + vi * wr;
                    let ur = re[i0];
                    let ui = im[i0];
                    re[i0] = ur + tr;
                    im[i0] = ui + ti;
                    re[i1] = ur - tr;
                    im[i1] = ui - ti;
                }
                base += len;
            }
            half = len;
        }

        let inv_n = self.inv_n;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }

    fn ifft_fast(&self, re: &mut [f32], im: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: Runtime feature check verified AVX2+FMA; caller guarantees `re.len() == im.len() == self.n`.
            unsafe { self.ifft_avx2(re, im) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64; caller guarantees `re.len() == im.len() == self.n`.
            unsafe { self.ifft_neon(re, im) };
            return;
        }
        #[allow(unreachable_code)]
        self.ifft_plain(re, im);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: Caller enables AVX2+FMA and guarantees `re.len() == self.n && im.len() == self.n`.
    unsafe fn ifft_avx2(&self, re: &mut [f32], im: &mut [f32]) {
        use std::arch::x86_64::*;

        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let tw_off = half - 1;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];
            if half >= 8 {
                let mut base = 0usize;
                while base < n {
                    let mut j = 0usize;
                    while j + 8 <= half {
                        let i0 = base + j;
                        let i1 = i0 + half;
                        // SAFETY: `j + 8 <= half`, `i0 + 8 <= n`, and `i1 + 8 <= n` are in bounds and disjoint.
                        unsafe {
                            let wr = _mm256_loadu_ps(tw_r.as_ptr().add(j));
                            let wi = _mm256_loadu_ps(tw_i.as_ptr().add(j));
                            let ur = _mm256_loadu_ps(re.as_ptr().add(i0));
                            let ui = _mm256_loadu_ps(im.as_ptr().add(i0));
                            let vr = _mm256_loadu_ps(re.as_ptr().add(i1));
                            let vi = _mm256_loadu_ps(im.as_ptr().add(i1));
                            let tr = _mm256_fnmadd_ps(vi, wi, _mm256_mul_ps(vr, wr));
                            let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));
                            _mm256_storeu_ps(re.as_mut_ptr().add(i0), _mm256_add_ps(ur, tr));
                            _mm256_storeu_ps(im.as_mut_ptr().add(i0), _mm256_add_ps(ui, ti));
                            _mm256_storeu_ps(re.as_mut_ptr().add(i1), _mm256_sub_ps(ur, tr));
                            _mm256_storeu_ps(im.as_mut_ptr().add(i1), _mm256_sub_ps(ui, ti));
                        }
                        j += 8;
                    }
                    base += len;
                }
            } else {
                let mut base = 0usize;
                while base < n {
                    for j in 0..half {
                        let wr = tw_r[j];
                        let wi = tw_i[j];
                        let i0 = base + j;
                        let i1 = i0 + half;
                        let vr = re[i1];
                        let vi = im[i1];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[i0];
                        let ui = im[i0];
                        re[i0] = ur + tr;
                        im[i0] = ui + ti;
                        re[i1] = ur - tr;
                        im[i1] = ui - ti;
                    }
                    base += len;
                }
            }
            half = len;
        }

        let inv_n = self.inv_n;
        let vinv = _mm256_set1_ps(inv_n);
        let mut i = 0usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n` for `re` and `im`.
            unsafe {
                let r = _mm256_mul_ps(_mm256_loadu_ps(re.as_ptr().add(i)), vinv);
                let m = _mm256_mul_ps(_mm256_loadu_ps(im.as_ptr().add(i)), vinv);
                _mm256_storeu_ps(re.as_mut_ptr().add(i), r);
                _mm256_storeu_ps(im.as_mut_ptr().add(i), m);
            }
            i += 8;
        }
        while i < n {
            re[i] *= inv_n;
            im[i] *= inv_n;
            i += 1;
        }
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64 and caller guarantees `re.len() == self.n && im.len() == self.n`.
    unsafe fn ifft_neon(&self, re: &mut [f32], im: &mut [f32]) {
        use std::arch::aarch64::*;

        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let tw_off = half - 1;
            let tw_r = &self.tw_re[tw_off..tw_off + half];
            let tw_i = &self.tw_im[tw_off..tw_off + half];
            if half >= 4 {
                let mut base = 0usize;
                while base < n {
                    let mut j = 0usize;
                    while j + 4 <= half {
                        let i0 = base + j;
                        let i1 = i0 + half;
                        // SAFETY: `j + 4 <= half`, `i0 + 4 <= n`, and `i1 + 4 <= n` are in bounds and disjoint.
                        unsafe {
                            let wr = vld1q_f32(tw_r.as_ptr().add(j));
                            let wi = vld1q_f32(tw_i.as_ptr().add(j));
                            let ur = vld1q_f32(re.as_ptr().add(i0));
                            let ui = vld1q_f32(im.as_ptr().add(i0));
                            let vr = vld1q_f32(re.as_ptr().add(i1));
                            let vi = vld1q_f32(im.as_ptr().add(i1));
                            let tr = vfmsq_f32(vmulq_f32(vr, wr), vi, wi);
                            let ti = vfmaq_f32(vmulq_f32(vi, wr), vr, wi);
                            vst1q_f32(re.as_mut_ptr().add(i0), vaddq_f32(ur, tr));
                            vst1q_f32(im.as_mut_ptr().add(i0), vaddq_f32(ui, ti));
                            vst1q_f32(re.as_mut_ptr().add(i1), vsubq_f32(ur, tr));
                            vst1q_f32(im.as_mut_ptr().add(i1), vsubq_f32(ui, ti));
                        }
                        j += 4;
                    }
                    base += len;
                }
            } else {
                let mut base = 0usize;
                while base < n {
                    for j in 0..half {
                        let wr = tw_r[j];
                        let wi = tw_i[j];
                        let i0 = base + j;
                        let i1 = i0 + half;
                        let vr = re[i1];
                        let vi = im[i1];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[i0];
                        let ui = im[i0];
                        re[i0] = ur + tr;
                        im[i0] = ui + ti;
                        re[i1] = ur - tr;
                        im[i1] = ui - ti;
                    }
                    base += len;
                }
            }
            half = len;
        }

        let inv_n = self.inv_n;
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let vinv = unsafe { vdupq_n_f32(inv_n) };
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n` for `re` and `im`.
            unsafe {
                let r = vmulq_f32(vld1q_f32(re.as_ptr().add(i)), vinv);
                let m = vmulq_f32(vld1q_f32(im.as_ptr().add(i)), vinv);
                vst1q_f32(re.as_mut_ptr().add(i), r);
                vst1q_f32(im.as_mut_ptr().add(i), m);
            }
            i += 4;
        }
        while i < n {
            re[i] *= inv_n;
            im[i] *= inv_n;
            i += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint frame ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint frame ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

/// Stateful streaming overlap-add inverse STFT using a periodic Hann window
/// matching `crate::stft::StftPlan`.
///
/// Exact centered output length `(n_frames - 1) * hop_length` is produced once
/// [`StreamingIstft::flush`] is called for standard overlap configurations
/// (`hop_length <= n_fft / 2`).
pub struct StreamingIstft {
    n_fft: usize,
    hop_length: usize,
    n_bins: usize,
    ifft: Radix2IfftPlan,
    window: Vec<f32>,
    win_sq: Vec<f32>,
    overlap: Vec<f32>,
    wsum: Vec<f32>,
    pad_remaining: usize,
    frames_pushed: usize,
    total_emitted: usize,
    re_buf: Vec<f32>,
    im_buf: Vec<f32>,
}

impl StreamingIstft {
    /// Construct a new streaming inverse STFT state for power-of-two `n_fft >= 2`
    /// and `1 <= hop_length <= n_fft`.
    pub fn new(n_fft: usize, hop_length: usize) -> SirenResult<Self> {
        if n_fft < 2 || !n_fft.is_power_of_two() {
            return Err(SirenError::invalid_use(
                "StreamingIstft: n_fft must be a power of two >= 2",
            ));
        }
        if hop_length == 0 || hop_length > n_fft {
            return Err(SirenError::invalid_use(
                "StreamingIstft: hop_length must be in 1..=n_fft",
            ));
        }
        let n_bins = n_fft / 2 + 1;
        let ifft = Radix2IfftPlan::new(n_fft);
        let window: Vec<f32> = (0..n_fft)
            .map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / n_fft as f64).cos()) as f32)
            .collect();
        let win_sq: Vec<f32> = window.iter().map(|&w| w * w).collect();

        Ok(Self {
            n_fft,
            hop_length,
            n_bins,
            ifft,
            window,
            win_sq,
            overlap: vec![0.0f32; n_fft],
            wsum: vec![0.0f32; n_fft],
            pad_remaining: n_fft / 2,
            frames_pushed: 0,
            total_emitted: 0,
            re_buf: vec![0.0f32; n_fft],
            im_buf: vec![0.0f32; n_fft],
        })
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
    pub fn frames_pushed(&self) -> usize {
        self.frames_pushed
    }

    #[inline]
    pub fn total_emitted(&self) -> usize {
        self.total_emitted
    }

    /// Clear overlap-add buffers and counters to start a new stream.
    pub fn reset(&mut self) {
        self.overlap.fill(0.0);
        self.wsum.fill(0.0);
        self.pad_remaining = self.n_fft / 2;
        self.frames_pushed = 0;
        self.total_emitted = 0;
    }

    fn overlap_add_from_re_buf(&mut self, out: &mut Vec<f32>) -> usize {
        let n_fft = self.n_fft;
        let hop = self.hop_length;
        for i in 0..n_fft {
            self.overlap[i] += self.re_buf[i] * self.window[i];
            self.wsum[i] += self.win_sq[i];
        }
        self.emit_and_shift(out, hop)
    }

    fn overlap_add_windowed(&mut self, frame: &[f32], out: &mut Vec<f32>) -> usize {
        let n_fft = self.n_fft;
        let hop = self.hop_length;
        for i in 0..n_fft {
            self.overlap[i] += frame[i];
            self.wsum[i] += self.win_sq[i];
        }
        self.emit_and_shift(out, hop)
    }

    fn emit_and_shift(&mut self, out: &mut Vec<f32>, hop: usize) -> usize {
        let n_fft = self.n_fft;
        let skip = self.pad_remaining.min(hop);
        self.pad_remaining -= skip;
        let emitted = hop - skip;
        out.reserve(emitted);
        for i in skip..hop {
            let w = self.wsum[i];
            out.push(if w > 1e-11 {
                self.overlap[i] / w
            } else {
                self.overlap[i]
            });
        }
        self.overlap.copy_within(hop..n_fft, 0);
        self.overlap[n_fft - hop..n_fft].fill(0.0);
        self.wsum.copy_within(hop..n_fft, 0);
        self.wsum[n_fft - hop..n_fft].fill(0.0);
        self.frames_pushed += 1;
        self.total_emitted += emitted;
        emitted
    }

    fn fill_hermitian_from_complex(&mut self, re: &[f32], im: &[f32]) {
        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        self.re_buf[..n_bins].copy_from_slice(&re[..n_bins]);
        self.im_buf[..n_bins].copy_from_slice(&im[..n_bins]);
        for k in 1..n_bins - 1 {
            self.re_buf[n_fft - k] = self.re_buf[k];
            self.im_buf[n_fft - k] = -self.im_buf[k];
        }
    }

    /// Push one complex frequency frame (`n_bins` values in `re` and `im`)
    /// using the plain scalar inverse FFT.
    pub fn push_frame_complex_plain(
        &mut self,
        re: &[f32],
        im: &[f32],
        out: &mut Vec<f32>,
    ) -> SirenResult<usize> {
        if re.len() < self.n_bins || im.len() < self.n_bins {
            return Err(SirenError::invalid_use(
                "StreamingIstft::push_frame_complex_plain: frame buffer too short",
            ));
        }
        self.fill_hermitian_from_complex(re, im);
        self.ifft.ifft_plain(&mut self.re_buf, &mut self.im_buf);
        Ok(self.overlap_add_from_re_buf(out))
    }

    /// Push one complex frequency frame (`n_bins` values in `re` and `im`)
    /// using the SIMD inverse FFT.
    pub fn push_frame_complex(
        &mut self,
        re: &[f32],
        im: &[f32],
        out: &mut Vec<f32>,
    ) -> SirenResult<usize> {
        if re.len() < self.n_bins || im.len() < self.n_bins {
            return Err(SirenError::invalid_use(
                "StreamingIstft::push_frame_complex: frame buffer too short",
            ));
        }
        self.fill_hermitian_from_complex(re, im);
        self.ifft.ifft_fast(&mut self.re_buf, &mut self.im_buf);
        Ok(self.overlap_add_from_re_buf(out))
    }

    /// Push `n_frames` packed `[n_frames, 2 * n_bins]` rows containing
    /// `[log_mag[0..n_bins], phase[0..n_bins]]`. Runs per-frame IFFTs in
    /// parallel via `pool`, then applies sequential overlap-add to preserve
    /// exact streaming state.
    pub fn push_frames_logmag_phase_par(
        &mut self,
        pool: &CpuPool,
        raw_spec: &[f32],
        n_frames: usize,
        max_mag: f32,
        zero_dc_nyquist: bool,
        out: &mut Vec<f32>,
    ) -> SirenResult<usize> {
        if n_frames == 0 {
            return Ok(0);
        }
        if !max_mag.is_finite() || max_mag < 0.0 {
            return Err(SirenError::invalid_use(
                "StreamingIstft::push_frames_logmag_phase_par: max_mag must be finite and non-negative",
            ));
        }
        let row_len = self.n_bins.checked_mul(2).ok_or_else(|| {
            SirenError::invalid_use("StreamingIstft::push_frames_logmag_phase_par: row overflow")
        })?;
        let spec_len = n_frames.checked_mul(row_len).ok_or_else(|| {
            SirenError::invalid_use("StreamingIstft::push_frames_logmag_phase_par: spec overflow")
        })?;
        if raw_spec.len() < spec_len {
            return Err(SirenError::invalid_use(
                "StreamingIstft::push_frames_logmag_phase_par: spec buffer too short",
            ));
        }

        let n_fft = self.n_fft;
        let n_bins = self.n_bins;
        let frames_len = n_frames.checked_mul(n_fft).ok_or_else(|| {
            SirenError::invalid_use("StreamingIstft::push_frames_logmag_phase_par: frame overflow")
        })?;
        let mut frames = vec![0.0f32; frames_len];

        let ifft = &self.ifft;
        let decode_and_ifft = |row: &[f32],
                               re_buf: &mut [f32],
                               im_buf: &mut [f32],
                               window: &[f32],
                               dst: &mut [f32]| {
            for k in 0..n_bins {
                let mag = row[k].exp().clamp(0.0, max_mag);
                let (s, c) = row[n_bins + k].sin_cos();
                re_buf[k] = mag * c;
                im_buf[k] = mag * s;
            }
            if zero_dc_nyquist {
                re_buf[0] = 0.0;
                im_buf[0] = 0.0;
                re_buf[n_bins - 1] = 0.0;
                im_buf[n_bins - 1] = 0.0;
            }
            for k in 1..n_bins - 1 {
                re_buf[n_fft - k] = re_buf[k];
                im_buf[n_fft - k] = -im_buf[k];
            }
            ifft.ifft_fast(re_buf, im_buf);
            for i in 0..n_fft {
                dst[i] = re_buf[i] * window[i];
            }
        };

        if pool.num_threads() > 1 && n_frames >= 4 {
            let spec_ptr = SendConstPtr(raw_spec.as_ptr());
            let win_ptr = SendConstPtr(self.window.as_ptr());
            let frames_ptr = SendMutPtr(frames.as_mut_ptr());
            pool.parallel_for(n_frames, 1, |f0, f1| {
                let mut re_buf = vec![0.0f32; n_fft];
                let mut im_buf = vec![0.0f32; n_fft];
                // SAFETY: `window` has length `n_fft` and is read-only for the epoch.
                let window = unsafe { std::slice::from_raw_parts(win_ptr.as_ptr(), n_fft) };
                for fr in f0..f1 {
                    // SAFETY: `raw_spec` is validated to hold at least `n_frames * row_len` elements.
                    let row = unsafe {
                        std::slice::from_raw_parts(spec_ptr.as_ptr().add(fr * row_len), row_len)
                    };
                    // SAFETY: Each worker owns disjoint frame slices `f0..f1` within `frames`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(frames_ptr.as_ptr().add(fr * n_fft), n_fft)
                    };
                    decode_and_ifft(row, &mut re_buf, &mut im_buf, window, dst);
                }
            });
        } else {
            let mut re_buf = vec![0.0f32; n_fft];
            let mut im_buf = vec![0.0f32; n_fft];
            for fr in 0..n_frames {
                let row = &raw_spec[fr * row_len..(fr + 1) * row_len];
                let dst = &mut frames[fr * n_fft..(fr + 1) * n_fft];
                decode_and_ifft(row, &mut re_buf, &mut im_buf, &self.window, dst);
            }
        }

        let mut total = 0usize;
        for fr in 0..n_frames {
            total += self.overlap_add_windowed(&frames[fr * n_fft..(fr + 1) * n_fft], out);
        }
        Ok(total)
    }

    /// Flush remaining buffered samples up to total `(frames_pushed - 1) * hop_length`
    /// and reset internal streaming state. Returns the number of samples appended.
    pub fn flush(&mut self, out: &mut Vec<f32>) -> usize {
        if self.frames_pushed <= 1 {
            self.reset();
            return 0;
        }
        let target = (self.frames_pushed - 1) * self.hop_length;
        let remaining = target.saturating_sub(self.total_emitted);
        let skip = self.pad_remaining;
        let end = skip.saturating_add(remaining).min(self.n_fft);
        let mut emitted = 0usize;
        if skip < end {
            out.reserve(end - skip);
            for i in skip..end {
                let w = self.wsum[i];
                out.push(if w > 1e-11 {
                    self.overlap[i] / w
                } else {
                    self.overlap[i]
                });
                emitted += 1;
            }
        }
        self.reset();
        emitted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stft::StftPlan;

    fn pseudo_rand(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = ((*seed >> 33) as u32) & 0x00FF_FFFF;
        (bits as f32 / 8_388_608.0) - 1.0
    }

    fn make_mag_phase_spec(seed: &mut u64, n_frames: usize, n_bins: usize) -> Vec<f32> {
        let mut spec = Vec::with_capacity(n_frames * 2 * n_bins);
        for _ in 0..n_frames {
            for _ in 0..n_bins {
                spec.push(pseudo_rand(seed).abs() * 2.0 + 0.05);
            }
            for _ in 0..n_bins {
                spec.push(pseudo_rand(seed) * std::f32::consts::PI);
            }
        }
        spec
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn run_chunked_complex(
        n_fft: usize,
        hop: usize,
        spec: &[f32],
        n_frames: usize,
        plain: bool,
    ) -> Vec<f32> {
        let n_bins = n_fft / 2 + 1;
        let mut st = StreamingIstft::new(n_fft, hop).unwrap();
        let mut re = vec![0.0f32; n_bins];
        let mut im = vec![0.0f32; n_bins];
        let mut out = Vec::new();
        for fr in 0..n_frames {
            let row = &spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
            for k in 0..n_bins {
                let mag = row[k];
                let (s, c) = row[n_bins + k].sin_cos();
                re[k] = mag * c;
                im[k] = mag * s;
            }
            if plain {
                st.push_frame_complex_plain(&re, &im, &mut out).unwrap();
            } else {
                st.push_frame_complex(&re, &im, &mut out).unwrap();
            }
        }
        st.flush(&mut out);
        out
    }

    #[test]
    fn streaming_istft_matches_reference_all_configs() {
        let mut seed = 0x517E_0001u64;
        let pool = CpuPool::new(4);
        let configs = [(2048usize, 512usize), (512usize, 128usize)];

        for &(n_fft, hop) in &configs {
            let n_bins = n_fft / 2 + 1;
            let plan = StftPlan::new(n_fft, hop);
            for &n_frames in &[2usize, 5, 17, 33, 65] {
                let spec = make_mag_phase_spec(&mut seed, n_frames, n_bins);
                // Use O(N^2) direct IDFT reference on small frame counts (fast in debug too)
                // and StftPlan's FFT reference on larger frame counts.
                let expected = if n_frames <= 5 {
                    plan.istft_mag_phase_plain(&spec, n_frames)
                } else {
                    plan.istft_mag_phase(&spec, n_frames)
                };
                assert_eq!(expected.len(), (n_frames - 1) * hop);

                let out_plain = run_chunked_complex(n_fft, hop, &spec, n_frames, true);
                let out_fast = run_chunked_complex(n_fft, hop, &spec, n_frames, false);
                assert_eq!(out_plain.len(), expected.len());
                assert_eq!(out_fast.len(), expected.len());
                assert!(
                    max_abs_diff(&expected, &out_plain) < 1e-5,
                    "plain n_fft={n_fft} hop={hop} n_frames={n_frames}"
                );
                assert!(
                    max_abs_diff(&expected, &out_fast) < 1e-5,
                    "fast n_fft={n_fft} hop={hop} n_frames={n_frames}"
                );

                // Convert mag -> log_mag for push_frames_logmag_phase_par with chunks 4 and 16.
                let mut log_spec = spec.clone();
                let mut ref_spec = spec.clone();
                for fr in 0..n_frames {
                    let row_l = &mut log_spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
                    let row_r = &mut ref_spec[fr * 2 * n_bins..(fr + 1) * 2 * n_bins];
                    for k in 0..n_bins {
                        row_l[k] = row_l[k].ln();
                    }
                    // Test zero_dc_nyquist = true against reference with DC/Nyquist zeroed.
                    row_r[0] = 0.0;
                    row_r[n_bins - 1] = 0.0;
                }
                let expected_zero = if n_frames <= 5 {
                    plan.istft_mag_phase_plain(&ref_spec, n_frames)
                } else {
                    plan.istft_mag_phase(&ref_spec, n_frames)
                };

                for &chunk in &[4usize, 16] {
                    let mut st = StreamingIstft::new(n_fft, hop).unwrap();
                    let mut out = Vec::new();
                    let mut f0 = 0usize;
                    while f0 < n_frames {
                        let cnt = (n_frames - f0).min(chunk);
                        let slice = &log_spec[f0 * 2 * n_bins..(f0 + cnt) * 2 * n_bins];
                        st.push_frames_logmag_phase_par(&pool, slice, cnt, 100.0, true, &mut out)
                            .unwrap();
                        f0 += cnt;
                    }
                    st.flush(&mut out);
                    assert_eq!(out.len(), expected_zero.len());
                    let err = max_abs_diff(&expected_zero, &out);
                    assert!(
                        err < 1e-5,
                        "par chunk={chunk} n_fft={n_fft} hop={hop} n_frames={n_frames}: err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn radix2_ifft_plan_matches_reference() {
        use crate::stft::fft_complex_plain;
        let mut seed = 0x1FF7_0042u64;
        for &n in &[2usize, 4, 8, 16, 64, 512, 2048] {
            let plan = Radix2IfftPlan::new(n);
            let re0: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();
            let im0: Vec<f32> = (0..n).map(|_| pseudo_rand(&mut seed)).collect();

            let mut re_ref = re0.clone();
            let mut im_ref = im0.clone();
            fft_complex_plain(&mut re_ref, &mut im_ref, true);

            let mut re_plain = re0.clone();
            let mut im_plain = im0.clone();
            plan.ifft_plain(&mut re_plain, &mut im_plain);

            let mut re_fast = re0.clone();
            let mut im_fast = im0.clone();
            plan.ifft_fast(&mut re_fast, &mut im_fast);

            assert!(
                max_abs_diff(&re_ref, &re_plain) < 1e-6 && max_abs_diff(&im_ref, &im_plain) < 1e-6,
                "plain mismatch for n={n}"
            );
            assert!(
                max_abs_diff(&re_plain, &re_fast) < 1e-5
                    && max_abs_diff(&im_plain, &im_fast) < 1e-5,
                "fast mismatch for n={n}"
            );
        }
    }

    #[test]
    fn streaming_istft_edge_cases() {
        // Single frame flushes to 0 samples.
        let mut st = StreamingIstft::new(2048, 512).unwrap();
        let mut out = Vec::new();
        let re = vec![1.0f32; st.n_bins()];
        let im = vec![0.0f32; st.n_bins()];
        st.push_frame_complex(&re, &im, &mut out).unwrap();
        assert_eq!(st.flush(&mut out), 0);
        assert!(out.is_empty());

        // Short stream where n_frames * hop < pad (2 * 256 = 512 < 1024).
        let n_fft = 2048;
        let hop = 256;
        let n_bins = n_fft / 2 + 1;
        let mut seed = 0x9999_1111u64;
        let spec = make_mag_phase_spec(&mut seed, 2, n_bins);
        let expected = StftPlan::new(n_fft, hop).istft_mag_phase_plain(&spec, 2);
        let got = run_chunked_complex(n_fft, hop, &spec, 2, false);
        assert_eq!(got.len(), hop);
        assert!(max_abs_diff(&expected, &got) < 1e-5);

        // Invalid constructor params.
        assert!(StreamingIstft::new(0, 1).is_err());
        assert!(StreamingIstft::new(100, 10).is_err());
        assert!(StreamingIstft::new(512, 0).is_err());
        assert!(StreamingIstft::new(512, 1024).is_err());

        // Non-finite or negative max_mag must be rejected.
        let pool = CpuPool::new(1);
        let mut st2 = StreamingIstft::new(512, 128).unwrap();
        let raw = vec![0.0f32; 2 * st2.n_bins()];
        let mut pcm = Vec::new();
        for bad_mag in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0] {
            assert!(
                st2.push_frames_logmag_phase_par(&pool, &raw, 1, bad_mag, false, &mut pcm)
                    .is_err(),
                "expected error for max_mag={bad_mag}"
            );
        }
    }
}
