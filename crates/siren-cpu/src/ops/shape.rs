use super::reflect_index;

/// Plain scalar interleave of `[channels, t_len]` tensors `a` (even) and `b`
/// (odd) into `[channels, 2 * t_len]`.
pub fn interleave_1d_plain(a: &[f32], b: &[f32], channels: usize, t_len: usize, out: &mut [f32]) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let in_len = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    let out_len = in_len.checked_mul(2).expect("interleave out overflow");
    assert!(a.len() >= in_len, "a buffer too short");
    assert!(b.len() >= in_len, "b buffer too short");
    assert!(out.len() >= out_len, "out buffer too short");
    for c in 0..channels {
        let ar = &a[c * t_len..(c + 1) * t_len];
        let br = &b[c * t_len..(c + 1) * t_len];
        let dst = &mut out[c * 2 * t_len..(c + 1) * 2 * t_len];
        for t in 0..t_len {
            dst[2 * t] = ar[t];
            dst[2 * t + 1] = br[t];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
// SAFETY: Caller enables AVX2 and guarantees `a.len() == b.len() && out.len() == 2 * a.len()`.
unsafe fn interleave_row_avx2(a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let len = a.len();
    let mut t = 0usize;
    while t + 8 <= len {
        // SAFETY: `t + 8 <= len` and `2 * t + 16 <= out.len()`.
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(t)) };
        // SAFETY: `t + 8 <= len`.
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(t)) };
        let lo = _mm256_unpacklo_ps(va, vb);
        let hi = _mm256_unpackhi_ps(va, vb);
        let r0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
        let r1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
        // SAFETY: `2 * t + 16 <= out.len()`.
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr().add(2 * t), r0);
            _mm256_storeu_ps(out.as_mut_ptr().add(2 * t + 8), r1);
        }
        t += 8;
    }
    while t < len {
        out[2 * t] = a[t];
        out[2 * t + 1] = b[t];
        t += 1;
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `a.len() == b.len() && out.len() == 2 * a.len()`.
unsafe fn interleave_row_neon(a: &[f32], b: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let len = a.len();
    let mut t = 0usize;
    while t + 4 <= len {
        // SAFETY: `t + 4 <= len` and `2 * t + 8 <= out.len()`.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(t));
            let vb = vld1q_f32(b.as_ptr().add(t));
            vst2q_f32(out.as_mut_ptr().add(2 * t), float32x4x2_t(va, vb));
        }
        t += 4;
    }
    while t < len {
        out[2 * t] = a[t];
        out[2 * t + 1] = b[t];
        t += 1;
    }
}

/// Fast SIMD interleave of `[channels, t_len]` tensors `a` (even) and `b`
/// (odd) into `[channels, 2 * t_len]`.
pub fn interleave_1d(a: &[f32], b: &[f32], channels: usize, t_len: usize, out: &mut [f32]) {
    if channels == 0 || t_len == 0 {
        return;
    }
    let in_len = channels
        .checked_mul(t_len)
        .expect("channels * t_len overflow");
    let out_len = in_len.checked_mul(2).expect("interleave out overflow");
    assert!(a.len() >= in_len, "a buffer too short");
    assert!(b.len() >= in_len, "b buffer too short");
    assert!(out.len() >= out_len, "out buffer too short");

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");

    for c in 0..channels {
        let ar = &a[c * t_len..(c + 1) * t_len];
        let br = &b[c * t_len..(c + 1) * t_len];
        let dst = &mut out[c * 2 * t_len..(c + 1) * 2 * t_len];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: Runtime check verified AVX2 support.
            unsafe { interleave_row_avx2(ar, br, dst) };
            continue;
        }
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64.
            unsafe { interleave_row_neon(ar, br, dst) };
            continue;
        }
        #[allow(unreachable_code)]
        for t in 0..t_len {
            dst[2 * t] = ar[t];
            dst[2 * t + 1] = br[t];
        }
    }
}

/// Plain scalar nearest-neighbor 1D upsampling on `[channels, t_in]` by integer `scale`.
pub fn resize_nearest_1d_plain(
    x: &[f32],
    channels: usize,
    t_in: usize,
    scale: usize,
    out: &mut [f32],
) {
    if channels == 0 || t_in == 0 || scale == 0 {
        return;
    }
    let t_out = t_in.checked_mul(scale).expect("t_in * scale overflow");
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");
    for c in 0..channels {
        let src = &x[c * t_in..(c + 1) * t_in];
        let dst = &mut out[c * t_out..(c + 1) * t_out];
        for t in 0..t_in {
            let v = src[t];
            dst[t * scale..(t + 1) * scale].fill(v);
        }
    }
}

/// Fast SIMD nearest-neighbor 1D upsampling on `[channels, t_in]` by integer `scale`.
pub fn resize_nearest_1d(x: &[f32], channels: usize, t_in: usize, scale: usize, out: &mut [f32]) {
    if channels == 0 || t_in == 0 || scale == 0 {
        return;
    }
    let t_out = t_in.checked_mul(scale).expect("t_in * scale overflow");
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");
    if scale == 1 {
        let total = channels * t_in;
        out[..total].copy_from_slice(&x[..total]);
        return;
    }
    if scale == 2 {
        interleave_1d(x, x, channels, t_in, out);
        return;
    }
    resize_nearest_1d_plain(x, channels, t_in, scale, out);
}

/// Plain scalar linear 1D resize on `[channels, t_in]` -> `[channels, t_out]`.
pub fn resize_linear_1d_plain(
    x: &[f32],
    channels: usize,
    t_in: usize,
    t_out: usize,
    align_corners: bool,
    out: &mut [f32],
) {
    if channels == 0 || t_in == 0 || t_out == 0 {
        return;
    }
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");
    if t_in == 1 {
        for c in 0..channels {
            let v = x[c];
            out[c * t_out..(c + 1) * t_out].fill(v);
        }
        return;
    }
    let max_idx = (t_in - 1) as f64;
    let mut idx0s = Vec::with_capacity(t_out);
    let mut weights = Vec::with_capacity(t_out);
    for t in 0..t_out {
        let pos = if align_corners {
            if t_out == 1 {
                0.0
            } else {
                t as f64 * (t_in - 1) as f64 / (t_out - 1) as f64
            }
        } else {
            (t as f64 + 0.5) * (t_in as f64 / t_out as f64) - 0.5
        }
        .clamp(0.0, max_idx);
        let i0 = pos.floor() as usize;
        idx0s.push(i0);
        weights.push((pos - i0 as f64) as f32);
    }

    for c in 0..channels {
        let src = &x[c * t_in..(c + 1) * t_in];
        let dst = &mut out[c * t_out..(c + 1) * t_out];
        for t in 0..t_out {
            let i0 = idx0s[t];
            let i1 = (i0 + 1).min(t_in - 1);
            let w = weights[t];
            let x0 = src[i0];
            let x1 = src[i1];
            dst[t] = x0 + w * (x1 - x0);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees `out.len() == 2 * src.len()` and `src.len() >= 2`.
unsafe fn resize_linear_2x_avx2(src: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let t_in = src.len();
    out[0] = src[0];
    let w25 = _mm256_set1_ps(0.25);
    let w75 = _mm256_set1_ps(0.75);
    let mut t = 0usize;
    while t + 9 <= t_in {
        // SAFETY: `t + 9 <= t_in` and `2 * t + 17 <= out.len()`.
        let x0 = unsafe { _mm256_loadu_ps(src.as_ptr().add(t)) };
        // SAFETY: `t + 9 <= t_in`.
        let x1 = unsafe { _mm256_loadu_ps(src.as_ptr().add(t + 1)) };
        let d = _mm256_sub_ps(x1, x0);
        let e = _mm256_fmadd_ps(w25, d, x0);
        let o = _mm256_fmadd_ps(w75, d, x0);
        let lo = _mm256_unpacklo_ps(e, o);
        let hi = _mm256_unpackhi_ps(e, o);
        let r0 = _mm256_permute2f128_ps::<0x20>(lo, hi);
        let r1 = _mm256_permute2f128_ps::<0x31>(lo, hi);
        // SAFETY: `2 * t + 1 + 16 <= 2 * t_in`.
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr().add(2 * t + 1), r0);
            _mm256_storeu_ps(out.as_mut_ptr().add(2 * t + 9), r1);
        }
        t += 8;
    }
    while t + 1 < t_in {
        let x0 = src[t];
        let d = src[t + 1] - x0;
        out[2 * t + 1] = x0 + 0.25 * d;
        out[2 * t + 2] = x0 + 0.75 * d;
        t += 1;
    }
    out[2 * t_in - 1] = src[t_in - 1];
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `out.len() == 2 * src.len()` and `src.len() >= 2`.
unsafe fn resize_linear_2x_neon(src: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let t_in = src.len();
    out[0] = src[0];
    // SAFETY: Baseline aarch64 NEON with verified slice bounds.
    unsafe {
        let w25 = vdupq_n_f32(0.25);
        let w75 = vdupq_n_f32(0.75);
        let mut t = 0usize;
        while t + 5 <= t_in {
            let x0 = vld1q_f32(src.as_ptr().add(t));
            let x1 = vld1q_f32(src.as_ptr().add(t + 1));
            let d = vsubq_f32(x1, x0);
            let e = vfmaq_f32(x0, w25, d);
            let o = vfmaq_f32(x0, w75, d);
            vst2q_f32(out.as_mut_ptr().add(2 * t + 1), float32x4x2_t(e, o));
            t += 4;
        }
        while t + 1 < t_in {
            let x0 = src[t];
            let d = src[t + 1] - x0;
            out[2 * t + 1] = x0 + 0.25 * d;
            out[2 * t + 2] = x0 + 0.75 * d;
            t += 1;
        }
    }
    out[2 * t_in - 1] = src[t_in - 1];
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees all indices in `idx0s` and `idx1s` are `< src.len()`.
unsafe fn resize_linear_row_avx2(
    src: &[f32],
    idx0s: &[i32],
    idx1s: &[i32],
    weights: &[f32],
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let t_out = dst.len();
    let base = src.as_ptr();
    let mut t = 0usize;
    while t + 8 <= t_out {
        // SAFETY: `t + 8 <= t_out` and indices are validated `< src.len()`.
        let i0 = unsafe { _mm256_loadu_si256(idx0s.as_ptr().add(t).cast::<__m256i>()) };
        // SAFETY: `t + 8 <= t_out` and indices are validated `< src.len()`.
        let i1 = unsafe { _mm256_loadu_si256(idx1s.as_ptr().add(t).cast::<__m256i>()) };
        // SAFETY: `t + 8 <= t_out`.
        let w = unsafe { _mm256_loadu_ps(weights.as_ptr().add(t)) };
        // SAFETY: Every element of `i0`/`i1` is in `0..src.len()`.
        let x0 = unsafe { _mm256_i32gather_ps::<4>(base, i0) };
        // SAFETY: Every element of `i0`/`i1` is in `0..src.len()`.
        let x1 = unsafe { _mm256_i32gather_ps::<4>(base, i1) };
        let y = _mm256_fmadd_ps(w, _mm256_sub_ps(x1, x0), x0);
        // SAFETY: `t + 8 <= t_out`.
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(t), y) };
        t += 8;
    }
    while t < t_out {
        let x0 = src[idx0s[t] as usize];
        let x1 = src[idx1s[t] as usize];
        dst[t] = x0 + weights[t] * (x1 - x0);
        t += 1;
    }
}

/// Fast SIMD linear 1D resize on `[channels, t_in]` -> `[channels, t_out]`.
pub fn resize_linear_1d(
    x: &[f32],
    channels: usize,
    t_in: usize,
    t_out: usize,
    align_corners: bool,
    out: &mut [f32],
) {
    if channels == 0 || t_in == 0 || t_out == 0 {
        return;
    }
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");
    if t_in == 1 {
        for c in 0..channels {
            out[c * t_out..(c + 1) * t_out].fill(x[c]);
        }
        return;
    }
    if t_out == t_in {
        let total = channels * t_in;
        out[..total].copy_from_slice(&x[..total]);
        return;
    }

    // Fast path for exact 2x `align_corners = false` linear upsampling.
    if !align_corners && t_out == 2 * t_in {
        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        for c in 0..channels {
            let src = &x[c * t_in..(c + 1) * t_in];
            let dst = &mut out[c * t_out..(c + 1) * t_out];
            #[cfg(target_arch = "x86_64")]
            if use_avx2_fma {
                // SAFETY: Runtime check verified AVX2+FMA and `t_in >= 2`.
                unsafe { resize_linear_2x_avx2(src, dst) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64 and `t_in >= 2`.
                unsafe { resize_linear_2x_neon(src, dst) };
                continue;
            }
            #[allow(unreachable_code)]
            {
                dst[0] = src[0];
                for t in 0..t_in - 1 {
                    let x0 = src[t];
                    let d = src[t + 1] - x0;
                    dst[2 * t + 1] = x0 + 0.25 * d;
                    dst[2 * t + 2] = x0 + 0.75 * d;
                }
                dst[2 * t_in - 1] = src[t_in - 1];
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && t_in <= i32::MAX as usize
    {
        let max_idx = (t_in - 1) as f64;
        let mut idx0s = Vec::with_capacity(t_out);
        let mut idx1s = Vec::with_capacity(t_out);
        let mut weights = Vec::with_capacity(t_out);
        for t in 0..t_out {
            let pos = if align_corners {
                if t_out == 1 {
                    0.0
                } else {
                    t as f64 * (t_in - 1) as f64 / (t_out - 1) as f64
                }
            } else {
                (t as f64 + 0.5) * (t_in as f64 / t_out as f64) - 0.5
            }
            .clamp(0.0, max_idx);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(t_in - 1);
            idx0s.push(i0 as i32);
            idx1s.push(i1 as i32);
            weights.push((pos - i0 as f64) as f32);
        }
        for c in 0..channels {
            let src = &x[c * t_in..(c + 1) * t_in];
            let dst = &mut out[c * t_out..(c + 1) * t_out];
            // SAFETY: Runtime check verified AVX2+FMA and all indices are clamped within `0..t_in`.
            unsafe { resize_linear_row_avx2(src, &idx0s, &idx1s, &weights, dst) };
        }
        return;
    }

    resize_linear_1d_plain(x, channels, t_in, t_out, align_corners, out);
}

// ============================================================================
// Reflect Padding 1D
// ============================================================================

/// Plain scalar reflect padding on channel-major `[channels, t_in]` ->
/// `[channels, pad_left + t_in + pad_right]`.
pub fn reflect_pad_1d_plain(
    x: &[f32],
    channels: usize,
    t_in: usize,
    pad_left: usize,
    pad_right: usize,
    out: &mut [f32],
) {
    if channels == 0 || t_in == 0 {
        return;
    }
    let t_out = pad_left
        .checked_add(t_in)
        .and_then(|v| v.checked_add(pad_right))
        .expect("reflect_pad t_out overflow");
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");
    let pl = pad_left as isize;
    for c in 0..channels {
        let src = &x[c * t_in..(c + 1) * t_in];
        let dst = &mut out[c * t_out..(c + 1) * t_out];
        for (i, d) in dst.iter_mut().enumerate() {
            *d = src[reflect_index(i as isize - pl, t_in)];
        }
    }
}

/// Fast reflect padding on channel-major `[channels, t_in]` ->
/// `[channels, pad_left + t_in + pad_right]`.
pub fn reflect_pad_1d(
    x: &[f32],
    channels: usize,
    t_in: usize,
    pad_left: usize,
    pad_right: usize,
    out: &mut [f32],
) {
    if channels == 0 || t_in == 0 {
        return;
    }
    let t_out = pad_left
        .checked_add(t_in)
        .and_then(|v| v.checked_add(pad_right))
        .expect("reflect_pad t_out overflow");
    let in_total = channels
        .checked_mul(t_in)
        .expect("channels * t_in overflow");
    let out_total = channels
        .checked_mul(t_out)
        .expect("channels * t_out overflow");
    assert!(x.len() >= in_total, "x buffer too short");
    assert!(out.len() >= out_total, "out buffer too short");

    if t_in == 1 {
        for c in 0..channels {
            out[c * t_out..(c + 1) * t_out].fill(x[c]);
        }
        return;
    }

    let simple_left = pad_left < t_in;
    let simple_right = pad_right < t_in;
    let pl = pad_left as isize;
    for c in 0..channels {
        let src = &x[c * t_in..(c + 1) * t_in];
        let dst = &mut out[c * t_out..(c + 1) * t_out];

        if simple_left {
            for i in 0..pad_left {
                dst[i] = src[pad_left - i];
            }
        } else {
            for (i, d) in dst[..pad_left].iter_mut().enumerate() {
                *d = src[reflect_index(i as isize - pl, t_in)];
            }
        }

        dst[pad_left..pad_left + t_in].copy_from_slice(src);

        let r_off = pad_left + t_in;
        if simple_right {
            for i in 0..pad_right {
                dst[r_off + i] = src[t_in - 2 - i];
            }
        } else {
            for (i, d) in dst[r_off..t_out].iter_mut().enumerate() {
                *d = src[reflect_index((t_in + i) as isize, t_in)];
            }
        }
    }
}
