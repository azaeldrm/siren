use std::f64::consts::PI;

pub(super) struct Radix2Tables {
    n: usize,
    bitrev: Vec<usize>,
    /// Packed `(tw_re, tw_im)` per butterfly stage, forward sign (`-2*pi*j/len`).
    /// Stage `s` with `half = 1 << s` starts at offset `half - 1` and has `half` entries.
    tw_re: Vec<f32>,
    tw_im: Vec<f32>,
}

impl Radix2Tables {
    pub(super) fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "Radix2Tables requires power-of-two n");
        let log2_n = n.trailing_zeros();
        let mut bitrev = vec![0usize; n];
        for (i, dst) in bitrev.iter_mut().enumerate() {
            if log2_n > 0 {
                *dst = i.reverse_bits() >> (usize::BITS - log2_n);
            }
        }
        let mut tw_re = Vec::with_capacity(n.saturating_sub(1));
        let mut tw_im = Vec::with_capacity(n.saturating_sub(1));
        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let step = -2.0 * PI / len as f64;
            for j in 0..half {
                let (s, c) = (step * j as f64).sin_cos();
                tw_re.push(c as f32);
                tw_im.push(s as f32);
            }
            half = len;
        }
        Self {
            n,
            bitrev,
            tw_re,
            tw_im,
        }
    }

    pub(super) fn execute_plain(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign = if inverse { -1.0f32 } else { 1.0f32 };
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
                    let wi = tw_i[j] * sign;
                    let idx0 = base + j;
                    let idx1 = idx0 + half;
                    let vr = re[idx1];
                    let vi = im[idx1];
                    let tr = vr * wr - vi * wi;
                    let ti = vr * wi + vi * wr;
                    let ur = re[idx0];
                    let ui = im[idx0];
                    re[idx0] = ur + tr;
                    im[idx0] = ui + ti;
                    re[idx1] = ur - tr;
                    im[idx1] = ui - ti;
                }
                base += len;
            }
            half = len;
        }

        if inverse {
            let inv_n = 1.0 / n as f32;
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    pub(super) fn execute_fast(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: Runtime feature detection verified AVX2 and FMA; buffer lengths equal `self.n`.
            unsafe { self.execute_avx2(re, im, inverse) };
            return;
        }

        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64; buffer lengths equal `self.n`.
            unsafe { self.execute_neon(re, im, inverse) };
            return;
        }

        #[allow(unreachable_code)]
        self.execute_plain(re, im, inverse);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    // SAFETY: Caller enables AVX2+FMA and guarantees `re.len() == self.n && im.len() == self.n`.
    unsafe fn execute_avx2(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        use std::arch::x86_64::*;

        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        let vsign = _mm256_set1_ps(sign);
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
                        // SAFETY: `j + 8 <= half` and `base + half + j + 8 <= n`.
                        let wr = unsafe { _mm256_loadu_ps(tw_r.as_ptr().add(j)) };
                        // SAFETY: `j + 8 <= half` within `tw_i`.
                        let wi =
                            _mm256_mul_ps(unsafe { _mm256_loadu_ps(tw_i.as_ptr().add(j)) }, vsign);
                        let i0 = base + j;
                        let i1 = i0 + half;
                        // SAFETY: `i0 + 8 <= n` and `i1 + 8 <= n`.
                        let ur = unsafe { _mm256_loadu_ps(re.as_ptr().add(i0)) };
                        // SAFETY: `i0 + 8 <= n`.
                        let ui = unsafe { _mm256_loadu_ps(im.as_ptr().add(i0)) };
                        // SAFETY: `i1 + 8 <= n`.
                        let vr = unsafe { _mm256_loadu_ps(re.as_ptr().add(i1)) };
                        // SAFETY: `i1 + 8 <= n`.
                        let vi = unsafe { _mm256_loadu_ps(im.as_ptr().add(i1)) };

                        let tr = _mm256_fnmadd_ps(vi, wi, _mm256_mul_ps(vr, wr));
                        let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));

                        // SAFETY: `i0 + 8 <= n` and `i1 + 8 <= n` are disjoint slices.
                        unsafe {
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
                        let wi = tw_i[j] * sign;
                        let idx0 = base + j;
                        let idx1 = idx0 + half;
                        let vr = re[idx1];
                        let vi = im[idx1];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[idx0];
                        let ui = im[idx0];
                        re[idx0] = ur + tr;
                        im[idx0] = ui + ti;
                        re[idx1] = ur - tr;
                        im[idx1] = ui - ti;
                    }
                    base += len;
                }
            }
            half = len;
        }

        if inverse {
            let inv_n = 1.0 / n as f32;
            let vinv = _mm256_set1_ps(inv_n);
            let mut i = 0usize;
            while i + 8 <= n {
                // SAFETY: `i + 8 <= n`.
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
    }

    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64 and caller guarantees `re.len() == self.n && im.len() == self.n`.
    unsafe fn execute_neon(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        use std::arch::aarch64::*;

        let n = self.n;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let sign = if inverse { -1.0f32 } else { 1.0f32 };
        // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
        let vsign = unsafe { vdupq_n_f32(sign) };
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
                            let wi = vmulq_f32(vld1q_f32(tw_i.as_ptr().add(j)), vsign);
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
                        let wi = tw_i[j] * sign;
                        let idx0 = base + j;
                        let idx1 = idx0 + half;
                        let vr = re[idx1];
                        let vi = im[idx1];
                        let tr = vr * wr - vi * wi;
                        let ti = vr * wi + vi * wr;
                        let ur = re[idx0];
                        let ui = im[idx0];
                        re[idx0] = ur + tr;
                        im[idx0] = ui + ti;
                        re[idx1] = ur - tr;
                        im[idx1] = ui - ti;
                    }
                    base += len;
                }
            }
            half = len;
        }

        if inverse {
            let inv_n = 1.0 / n as f32;
            // SAFETY: `vdupq_n_f32` is safe on baseline aarch64 NEON.
            let vinv = unsafe { vdupq_n_f32(inv_n) };
            let mut i = 0usize;
            while i + 4 <= n {
                // SAFETY: `i + 4 <= n`.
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
}

pub(super) struct BluesteinTables {
    n: usize,
    m: usize,
    /// `chirp[k] = exp(-i * pi * k^2 / n)`.
    chirp_re: Vec<f32>,
    chirp_im: Vec<f32>,
    /// Pre-transformed forward kernel `FFT(conj(chirp_padded))`.
    fwd_kern_re: Vec<f32>,
    fwd_kern_im: Vec<f32>,
    /// Pre-transformed inverse kernel `FFT(chirp_padded)`.
    inv_kern_re: Vec<f32>,
    inv_kern_im: Vec<f32>,
    radix2: Radix2Tables,
}

impl BluesteinTables {
    pub(super) fn new(n: usize) -> Self {
        let m = (2 * n - 1).next_power_of_two();
        let radix2 = Radix2Tables::new(m);
        let mut chirp_re = Vec::with_capacity(n);
        let mut chirp_im = Vec::with_capacity(n);
        let two_n = (2 * n) as u128;
        for k in 0..n {
            let rem = ((k as u128 * k as u128) % two_n) as f64;
            let angle = -PI * rem / n as f64;
            let (s, c) = angle.sin_cos();
            chirp_re.push(c as f32);
            chirp_im.push(s as f32);
        }

        let mut fwd_kern_re = vec![0.0f32; m];
        let mut fwd_kern_im = vec![0.0f32; m];
        fwd_kern_re[0] = chirp_re[0];
        fwd_kern_im[0] = -chirp_im[0];
        for j in 1..n {
            let cr = chirp_re[j];
            let ci = -chirp_im[j];
            fwd_kern_re[j] = cr;
            fwd_kern_im[j] = ci;
            fwd_kern_re[m - j] = cr;
            fwd_kern_im[m - j] = ci;
        }
        radix2.execute_plain(&mut fwd_kern_re, &mut fwd_kern_im, false);

        let mut inv_kern_re = vec![0.0f32; m];
        let mut inv_kern_im = vec![0.0f32; m];
        inv_kern_re[0] = chirp_re[0];
        inv_kern_im[0] = chirp_im[0];
        for j in 1..n {
            let cr = chirp_re[j];
            let ci = chirp_im[j];
            inv_kern_re[j] = cr;
            inv_kern_im[j] = ci;
            inv_kern_re[m - j] = cr;
            inv_kern_im[m - j] = ci;
        }
        radix2.execute_plain(&mut inv_kern_re, &mut inv_kern_im, false);

        Self {
            n,
            m,
            chirp_re,
            chirp_im,
            fwd_kern_re,
            fwd_kern_im,
            inv_kern_re,
            inv_kern_im,
            radix2,
        }
    }

    fn execute(&self, re: &mut [f32], im: &mut [f32], inverse: bool, fast: bool) {
        let n = self.n;
        let m = self.m;
        let mut a_re = vec![0.0f32; m];
        let mut a_im = vec![0.0f32; m];
        let sign = if inverse { -1.0f32 } else { 1.0f32 };

        for k in 0..n {
            let cr = self.chirp_re[k];
            let ci = self.chirp_im[k] * sign;
            let xr = re[k];
            let xi = im[k];
            a_re[k] = xr * cr - xi * ci;
            a_im[k] = xr * ci + xi * cr;
        }

        if fast {
            self.radix2.execute_fast(&mut a_re, &mut a_im, false);
        } else {
            self.radix2.execute_plain(&mut a_re, &mut a_im, false);
        }

        let (kr, ki) = if inverse {
            (&self.inv_kern_re, &self.inv_kern_im)
        } else {
            (&self.fwd_kern_re, &self.fwd_kern_im)
        };
        for i in 0..m {
            let ar = a_re[i];
            let ai = a_im[i];
            let br = kr[i];
            let bi = ki[i];
            a_re[i] = ar * br - ai * bi;
            a_im[i] = ar * bi + ai * br;
        }

        if fast {
            self.radix2.execute_fast(&mut a_re, &mut a_im, true);
        } else {
            self.radix2.execute_plain(&mut a_re, &mut a_im, true);
        }

        let scale = if inverse { 1.0 / n as f32 } else { 1.0 };
        for k in 0..n {
            let cr = self.chirp_re[k];
            let ci = self.chirp_im[k] * sign;
            let ar = a_re[k];
            let ai = a_im[k];
            re[k] = (ar * cr - ai * ci) * scale;
            im[k] = (ar * ci + ai * cr) * scale;
        }
    }
}

pub(super) enum FftPlan {
    Trivial,
    Radix2(Radix2Tables),
    Bluestein(BluesteinTables),
}

impl FftPlan {
    pub(super) fn new(n: usize) -> Self {
        if n <= 1 {
            Self::Trivial
        } else if n.is_power_of_two() {
            Self::Radix2(Radix2Tables::new(n))
        } else {
            Self::Bluestein(BluesteinTables::new(n))
        }
    }

    pub(super) fn execute_plain(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        match self {
            Self::Trivial => {}
            Self::Radix2(t) => t.execute_plain(re, im, inverse),
            Self::Bluestein(t) => t.execute(re, im, inverse, false),
        }
    }

    pub(super) fn execute_fast(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        match self {
            Self::Trivial => {}
            Self::Radix2(t) => t.execute_fast(re, im, inverse),
            Self::Bluestein(t) => t.execute(re, im, inverse, true),
        }
    }
}

// ============================================================================
// Public standalone FFT functions
// ============================================================================

/// In-place complex FFT (forward or inverse) using plain scalar arithmetic.
/// Supports arbitrary lengths via radix-2 Cooley-Tukey and Bluestein's algorithm.
pub fn fft_complex_plain(re: &mut [f32], im: &mut [f32], inverse: bool) {
    assert_eq!(re.len(), im.len(), "re and im lengths must match");
    let n = re.len();
    if n <= 1 {
        return;
    }
    let plan = FftPlan::new(n);
    plan.execute_plain(re, im, inverse);
}

/// In-place complex FFT (forward or inverse) using AVX2+FMA / NEON when available.
/// Supports arbitrary lengths via radix-2 Cooley-Tukey and Bluestein's algorithm.
pub fn fft_complex(re: &mut [f32], im: &mut [f32], inverse: bool) {
    assert_eq!(re.len(), im.len(), "re and im lengths must match");
    let n = re.len();
    if n <= 1 {
        return;
    }
    let plan = FftPlan::new(n);
    plan.execute_fast(re, im, inverse);
}
