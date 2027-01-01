// x86_64 AVX2 + FMA kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees valid pointers and `t_start..t_end` inside `conv1d_s1_interior`.
pub(super) unsafe fn conv1d_s1_avx2_block(
    x_ptr: *const f32,
    w_ptr: *const f32,
    bias_ptr: Option<*const f32>,
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    kernel: usize,
    padding: usize,
    dilation: usize,
    oc_start: usize,
    oc_end: usize,
    t_start: usize,
    t_end: usize,
) {
    use std::arch::x86_64::*;

    let w_oc_stride = ic_per_g * kernel;
    let x_base_g = ic_base * t_in;
    let mut oc = oc_start;

    // 6 output channels x 16 time steps (12 acc YMM + 2 x YMM + 1 w YMM = 15 YMM regs).
    while oc + 6 <= oc_end {
        let b0 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc) }
        });
        let b1 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc + 1) }
        });
        let b2 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc + 2) }
        });
        let b3 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc + 3) }
        });
        let b4 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc + 4) }
        });
        let b5 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc + 5 < oc_end <= c_out`.
            unsafe { *p.add(oc + 5) }
        });

        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w0_base = unsafe { w_ptr.add(oc * w_oc_stride) };
        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w1_base = unsafe { w0_base.add(w_oc_stride) };
        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w2_base = unsafe { w1_base.add(w_oc_stride) };
        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w3_base = unsafe { w2_base.add(w_oc_stride) };
        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w4_base = unsafe { w3_base.add(w_oc_stride) };
        // SAFETY: `oc + 5 < oc_end <= c_out`.
        let w5_base = unsafe { w4_base.add(w_oc_stride) };

        let mut to = t_start;
        while to + 16 <= t_end {
            let mut a00 = _mm256_set1_ps(b0);
            let mut a01 = a00;
            let mut a10 = _mm256_set1_ps(b1);
            let mut a11 = a10;
            let mut a20 = _mm256_set1_ps(b2);
            let mut a21 = a20;
            let mut a30 = _mm256_set1_ps(b3);
            let mut a31 = a30;
            let mut a40 = _mm256_set1_ps(b4);
            let mut a41 = a40;
            let mut a50 = _mm256_set1_ps(b5);
            let mut a51 = a50;

            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: `ic_base + ic < c_in` and `ti0 + (kernel - 1) * dilation + 15 < t_in`.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                if kernel == 1 {
                    // SAFETY: Interior bounds guarantee 16 readable floats from `x_row`.
                    let vx0 = unsafe { _mm256_loadu_ps(x_row) };
                    // SAFETY: Interior bounds guarantee 16 readable floats from `x_row`.
                    let vx1 = unsafe { _mm256_loadu_ps(x_row.add(8)) };
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw0 = unsafe { _mm256_set1_ps(*w0_base.add(w_off)) };
                    a00 = _mm256_fmadd_ps(vw0, vx0, a00);
                    a01 = _mm256_fmadd_ps(vw0, vx1, a01);
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw1 = unsafe { _mm256_set1_ps(*w1_base.add(w_off)) };
                    a10 = _mm256_fmadd_ps(vw1, vx0, a10);
                    a11 = _mm256_fmadd_ps(vw1, vx1, a11);
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw2 = unsafe { _mm256_set1_ps(*w2_base.add(w_off)) };
                    a20 = _mm256_fmadd_ps(vw2, vx0, a20);
                    a21 = _mm256_fmadd_ps(vw2, vx1, a21);
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw3 = unsafe { _mm256_set1_ps(*w3_base.add(w_off)) };
                    a30 = _mm256_fmadd_ps(vw3, vx0, a30);
                    a31 = _mm256_fmadd_ps(vw3, vx1, a31);
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw4 = unsafe { _mm256_set1_ps(*w4_base.add(w_off)) };
                    a40 = _mm256_fmadd_ps(vw4, vx0, a40);
                    a41 = _mm256_fmadd_ps(vw4, vx1, a41);
                    // SAFETY: `w_off < ic_per_g * kernel`.
                    let vw5 = unsafe { _mm256_set1_ps(*w5_base.add(w_off)) };
                    a50 = _mm256_fmadd_ps(vw5, vx0, a50);
                    a51 = _mm256_fmadd_ps(vw5, vx1, a51);
                    w_off += 1;
                } else {
                    for ki in 0..kernel {
                        // SAFETY: Interior bounds guarantee 16 readable floats at `ki * dilation`.
                        let xp = unsafe { x_row.add(ki * dilation) };
                        // SAFETY: Interior bounds guarantee 16 readable floats from `xp`.
                        let vx0 = unsafe { _mm256_loadu_ps(xp) };
                        // SAFETY: Interior bounds guarantee 16 readable floats from `xp`.
                        let vx1 = unsafe { _mm256_loadu_ps(xp.add(8)) };

                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw0 = unsafe { _mm256_set1_ps(*w0_base.add(w_off + ki)) };
                        a00 = _mm256_fmadd_ps(vw0, vx0, a00);
                        a01 = _mm256_fmadd_ps(vw0, vx1, a01);
                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw1 = unsafe { _mm256_set1_ps(*w1_base.add(w_off + ki)) };
                        a10 = _mm256_fmadd_ps(vw1, vx0, a10);
                        a11 = _mm256_fmadd_ps(vw1, vx1, a11);
                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw2 = unsafe { _mm256_set1_ps(*w2_base.add(w_off + ki)) };
                        a20 = _mm256_fmadd_ps(vw2, vx0, a20);
                        a21 = _mm256_fmadd_ps(vw2, vx1, a21);
                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw3 = unsafe { _mm256_set1_ps(*w3_base.add(w_off + ki)) };
                        a30 = _mm256_fmadd_ps(vw3, vx0, a30);
                        a31 = _mm256_fmadd_ps(vw3, vx1, a31);
                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw4 = unsafe { _mm256_set1_ps(*w4_base.add(w_off + ki)) };
                        a40 = _mm256_fmadd_ps(vw4, vx0, a40);
                        a41 = _mm256_fmadd_ps(vw4, vx1, a41);
                        // SAFETY: `w_off + ki < ic_per_g * kernel`.
                        let vw5 = unsafe { _mm256_set1_ps(*w5_base.add(w_off + ki)) };
                        a50 = _mm256_fmadd_ps(vw5, vx0, a50);
                        a51 = _mm256_fmadd_ps(vw5, vx1, a51);
                    }
                    w_off += kernel;
                }
            }

            // SAFETY: Disjoint worker output tile `[oc..oc+6, to..to+16]` within `[c_out, t_out]`.
            unsafe {
                let o0 = out_ptr.add(oc * t_out + to);
                _mm256_storeu_ps(o0, a00);
                _mm256_storeu_ps(o0.add(8), a01);
                let o1 = o0.add(t_out);
                _mm256_storeu_ps(o1, a10);
                _mm256_storeu_ps(o1.add(8), a11);
                let o2 = o1.add(t_out);
                _mm256_storeu_ps(o2, a20);
                _mm256_storeu_ps(o2.add(8), a21);
                let o3 = o2.add(t_out);
                _mm256_storeu_ps(o3, a30);
                _mm256_storeu_ps(o3.add(8), a31);
                let o4 = o3.add(t_out);
                _mm256_storeu_ps(o4, a40);
                _mm256_storeu_ps(o4.add(8), a41);
                let o5 = o4.add(t_out);
                _mm256_storeu_ps(o5, a50);
                _mm256_storeu_ps(o5.add(8), a51);
            }
            to += 16;
        }

        while to + 8 <= t_end {
            let mut a0 = _mm256_set1_ps(b0);
            let mut a1 = _mm256_set1_ps(b1);
            let mut a2 = _mm256_set1_ps(b2);
            let mut a3 = _mm256_set1_ps(b3);
            let mut a4 = _mm256_set1_ps(b4);
            let mut a5 = _mm256_set1_ps(b5);

            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee 8 readable floats for every `ki`.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds guarantee 8 readable floats at `ki * dilation`.
                    let vx = unsafe { _mm256_loadu_ps(x_row.add(ki * dilation)) };
                    // SAFETY: `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        a0 = _mm256_fmadd_ps(_mm256_set1_ps(*w0_base.add(w_off + ki)), vx, a0);
                        a1 = _mm256_fmadd_ps(_mm256_set1_ps(*w1_base.add(w_off + ki)), vx, a1);
                        a2 = _mm256_fmadd_ps(_mm256_set1_ps(*w2_base.add(w_off + ki)), vx, a2);
                        a3 = _mm256_fmadd_ps(_mm256_set1_ps(*w3_base.add(w_off + ki)), vx, a3);
                        a4 = _mm256_fmadd_ps(_mm256_set1_ps(*w4_base.add(w_off + ki)), vx, a4);
                        a5 = _mm256_fmadd_ps(_mm256_set1_ps(*w5_base.add(w_off + ki)), vx, a5);
                    }
                }
                w_off += kernel;
            }

            // SAFETY: Disjoint worker output tile `[oc..oc+6, to..to+8]` within `[c_out, t_out]`.
            unsafe {
                let o0 = out_ptr.add(oc * t_out + to);
                _mm256_storeu_ps(o0, a0);
                _mm256_storeu_ps(o0.add(t_out), a1);
                _mm256_storeu_ps(o0.add(2 * t_out), a2);
                _mm256_storeu_ps(o0.add(3 * t_out), a3);
                _mm256_storeu_ps(o0.add(4 * t_out), a4);
                _mm256_storeu_ps(o0.add(5 * t_out), a5);
            }
            to += 8;
        }

        while to < t_end {
            let ti0 = to - padding;
            let mut a0 = b0;
            let mut a1 = b1;
            let mut a2 = b2;
            let mut a3 = b3;
            let mut a4 = b4;
            let mut a5 = b5;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee all taps are valid.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        let xv = *x_row.add(ki * dilation);
                        a0 += xv * *w0_base.add(w_off + ki);
                        a1 += xv * *w1_base.add(w_off + ki);
                        a2 += xv * *w2_base.add(w_off + ki);
                        a3 += xv * *w3_base.add(w_off + ki);
                        a4 += xv * *w4_base.add(w_off + ki);
                        a5 += xv * *w5_base.add(w_off + ki);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                *out_ptr.add(oc * t_out + to) = a0;
                *out_ptr.add((oc + 1) * t_out + to) = a1;
                *out_ptr.add((oc + 2) * t_out + to) = a2;
                *out_ptr.add((oc + 3) * t_out + to) = a3;
                *out_ptr.add((oc + 4) * t_out + to) = a4;
                *out_ptr.add((oc + 5) * t_out + to) = a5;
            }
            to += 1;
        }
        oc += 6;
    }

    // Remainder: 1 output channel at a time, 16-wide AVX2.
    while oc < oc_end {
        let b0 = bias_ptr.map_or(0.0, |p| {
            // SAFETY: `oc < oc_end <= c_out`.
            unsafe { *p.add(oc) }
        });
        // SAFETY: `oc < oc_end <= c_out`.
        let w0_base = unsafe { w_ptr.add(oc * w_oc_stride) };
        let mut to = t_start;
        while to + 16 <= t_end {
            let mut a0 = _mm256_set1_ps(b0);
            let mut a1 = a0;
            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee 16 readable floats per tap.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        let xp = x_row.add(ki * dilation);
                        let vw = _mm256_set1_ps(*w0_base.add(w_off + ki));
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(xp), a0);
                        a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(xp.add(8)), a1);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                let o0 = out_ptr.add(oc * t_out + to);
                _mm256_storeu_ps(o0, a0);
                _mm256_storeu_ps(o0.add(8), a1);
            }
            to += 16;
        }
        while to + 8 <= t_end {
            let mut a0 = _mm256_set1_ps(b0);
            let ti0 = to - padding;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee 8 readable floats per tap.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        let vw = _mm256_set1_ps(*w0_base.add(w_off + ki));
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x_row.add(ki * dilation)), a0);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                _mm256_storeu_ps(out_ptr.add(oc * t_out + to), a0);
            }
            to += 8;
        }
        while to < t_end {
            let ti0 = to - padding;
            let mut a0 = b0;
            let mut w_off = 0usize;
            for ic in 0..ic_per_g {
                // SAFETY: Interior bounds guarantee valid tap reads.
                let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + ti0) };
                for ki in 0..kernel {
                    // SAFETY: Interior bounds and `w_off + ki < ic_per_g * kernel`.
                    unsafe {
                        a0 += *x_row.add(ki * dilation) * *w0_base.add(w_off + ki);
                    }
                }
                w_off += kernel;
            }
            // SAFETY: Disjoint worker output tile within `[c_out, t_out]`.
            unsafe {
                *out_ptr.add(oc * t_out + to) = a0;
            }
            to += 1;
        }
        oc += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees valid pointers and `m_start..m_end` in interior range.
pub(super) unsafe fn conv_t1d_phase_avx2_oc4(
    x_ptr: *const f32,
    w_packed: *const f32,
    bias: [f32; 4],
    out_ptr: *mut f32,
    ic_base: usize,
    ic_per_g: usize,
    t_in: usize,
    t_out: usize,
    stride: usize,
    padding: usize,
    r: usize,
    n_taps: usize,
    oc_start: usize,
    m_start: usize,
    m_end: usize,
) {
    use std::arch::x86_64::*;

    let x_base_g = ic_base * t_in;
    let mut m = m_start;
    let mut buf0 = [0.0f32; 8];
    let mut buf1 = [0.0f32; 8];
    let mut buf2 = [0.0f32; 8];
    let mut buf3 = [0.0f32; 8];
    let mut buf4 = [0.0f32; 8];
    let mut buf5 = [0.0f32; 8];
    let mut buf6 = [0.0f32; 8];
    let mut buf7 = [0.0f32; 8];

    while m + 16 <= m_end {
        let mut a00 = _mm256_set1_ps(bias[0]);
        let mut a01 = a00;
        let mut a10 = _mm256_set1_ps(bias[1]);
        let mut a11 = a10;
        let mut a20 = _mm256_set1_ps(bias[2]);
        let mut a21 = a20;
        let mut a30 = _mm256_set1_ps(bias[3]);
        let mut a31 = a30;

        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range ensures `m >= n_taps - 1` and `m + 15 < t_in`.
                let xp = unsafe { x_row.sub(q) };
                // SAFETY: Interior range guarantees 16 readable floats from `xp`.
                let vx0 = unsafe { _mm256_loadu_ps(xp) };
                // SAFETY: Interior range guarantees 16 readable floats from `xp`.
                let vx1 = unsafe { _mm256_loadu_ps(xp.add(8)) };

                // SAFETY: `w_packed` holds `ic_per_g * n_taps * 4` floats.
                unsafe {
                    let vw0 = _mm256_set1_ps(*wp);
                    let vw1 = _mm256_set1_ps(*wp.add(1));
                    let vw2 = _mm256_set1_ps(*wp.add(2));
                    let vw3 = _mm256_set1_ps(*wp.add(3));
                    wp = wp.add(4);
                    a00 = _mm256_fmadd_ps(vw0, vx0, a00);
                    a01 = _mm256_fmadd_ps(vw0, vx1, a01);
                    a10 = _mm256_fmadd_ps(vw1, vx0, a10);
                    a11 = _mm256_fmadd_ps(vw1, vx1, a11);
                    a20 = _mm256_fmadd_ps(vw2, vx0, a20);
                    a21 = _mm256_fmadd_ps(vw2, vx1, a21);
                    a30 = _mm256_fmadd_ps(vw3, vx0, a30);
                    a31 = _mm256_fmadd_ps(vw3, vx1, a31);
                }
            }
        }

        // SAFETY: Stack buffers have length 8.
        unsafe {
            _mm256_storeu_ps(buf0.as_mut_ptr(), a00);
            _mm256_storeu_ps(buf1.as_mut_ptr(), a01);
            _mm256_storeu_ps(buf2.as_mut_ptr(), a10);
            _mm256_storeu_ps(buf3.as_mut_ptr(), a11);
            _mm256_storeu_ps(buf4.as_mut_ptr(), a20);
            _mm256_storeu_ps(buf5.as_mut_ptr(), a21);
            _mm256_storeu_ps(buf6.as_mut_ptr(), a30);
            _mm256_storeu_ps(buf7.as_mut_ptr(), a31);
        }

        let to_base = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and interior bounds ensure `to < t_out`.
        unsafe {
            let o0 = out_ptr.add(oc_start * t_out + to_base);
            let o1 = o0.add(t_out);
            let o2 = o1.add(t_out);
            let o3 = o2.add(t_out);
            for i in 0..8 {
                let off = i * stride;
                *o0.add(off) = buf0[i];
                *o0.add(off + 8 * stride) = buf1[i];
                *o1.add(off) = buf2[i];
                *o1.add(off + 8 * stride) = buf3[i];
                *o2.add(off) = buf4[i];
                *o2.add(off + 8 * stride) = buf5[i];
                *o3.add(off) = buf6[i];
                *o3.add(off + 8 * stride) = buf7[i];
            }
        }
        m += 16;
    }

    while m + 8 <= m_end {
        let mut a0 = _mm256_set1_ps(bias[0]);
        let mut a1 = _mm256_set1_ps(bias[1]);
        let mut a2 = _mm256_set1_ps(bias[2]);
        let mut a3 = _mm256_set1_ps(bias[3]);

        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range guarantees 8 readable floats from `x_row - q`.
                unsafe {
                    let vx = _mm256_loadu_ps(x_row.sub(q));
                    let vw0 = _mm256_set1_ps(*wp);
                    let vw1 = _mm256_set1_ps(*wp.add(1));
                    let vw2 = _mm256_set1_ps(*wp.add(2));
                    let vw3 = _mm256_set1_ps(*wp.add(3));
                    wp = wp.add(4);
                    a0 = _mm256_fmadd_ps(vw0, vx, a0);
                    a1 = _mm256_fmadd_ps(vw1, vx, a1);
                    a2 = _mm256_fmadd_ps(vw2, vx, a2);
                    a3 = _mm256_fmadd_ps(vw3, vx, a3);
                }
            }
        }

        // SAFETY: Stack buffers have length 8.
        unsafe {
            _mm256_storeu_ps(buf0.as_mut_ptr(), a0);
            _mm256_storeu_ps(buf1.as_mut_ptr(), a1);
            _mm256_storeu_ps(buf2.as_mut_ptr(), a2);
            _mm256_storeu_ps(buf3.as_mut_ptr(), a3);
        }

        let to_base = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and interior bounds ensure `to < t_out`.
        unsafe {
            let o0 = out_ptr.add(oc_start * t_out + to_base);
            let o1 = o0.add(t_out);
            let o2 = o1.add(t_out);
            let o3 = o2.add(t_out);
            for i in 0..8 {
                let off = i * stride;
                *o0.add(off) = buf0[i];
                *o1.add(off) = buf1[i];
                *o2.add(off) = buf2[i];
                *o3.add(off) = buf3[i];
            }
        }
        m += 8;
    }

    while m < m_end {
        let mut a0 = bias[0];
        let mut a1 = bias[1];
        let mut a2 = bias[2];
        let mut a3 = bias[3];
        let mut wp = w_packed;
        for ic in 0..ic_per_g {
            // SAFETY: `ic_base + ic < c_in`.
            let x_row = unsafe { x_ptr.add(x_base_g + ic * t_in + m) };
            for q in 0..n_taps {
                // SAFETY: Interior range and packed weight bounds.
                unsafe {
                    let xv = *x_row.sub(q);
                    a0 += *wp * xv;
                    a1 += *wp.add(1) * xv;
                    a2 += *wp.add(2) * xv;
                    a3 += *wp.add(3) * xv;
                    wp = wp.add(4);
                }
            }
        }
        let to = m * stride + r - padding;
        // SAFETY: Worker owns `oc_start..oc_start+4` and `to < t_out`.
        unsafe {
            *out_ptr.add(oc_start * t_out + to) = a0;
            *out_ptr.add((oc_start + 1) * t_out + to) = a1;
            *out_ptr.add((oc_start + 2) * t_out + to) = a2;
            *out_ptr.add((oc_start + 3) * t_out + to) = a3;
        }
        m += 1;
    }
}

/// Fast multi-threaded SIMD dot product helper for `conv1d` stride > 1.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and validates slice lengths (`k_len == ic_per_g * kernel`).
pub(super) unsafe fn conv1d_stride_dot_oc4_avx2(
    x_patch: *const f32,
    w_ptr: *const f32,
    b0: f32,
    b1: f32,
    b2: f32,
    b3: f32,
    oc: usize,
    k_len: usize,
) -> [f32; 4] {
    use std::arch::x86_64::*;

    // SAFETY: Caller ensures `oc + 3 < c_out` and `w_ptr` covers `c_out * k_len`.
    let w0 = unsafe { w_ptr.add(oc * k_len) };
    // SAFETY: Caller ensures `oc + 3 < c_out`.
    let w1 = unsafe { w0.add(k_len) };
    // SAFETY: Caller ensures `oc + 3 < c_out`.
    let w2 = unsafe { w1.add(k_len) };
    // SAFETY: Caller ensures `oc + 3 < c_out`.
    let w3 = unsafe { w2.add(k_len) };

    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();

    let mut k = 0usize;
    while k + 8 <= k_len {
        // SAFETY: `k + 8 <= k_len` for `x_patch` and all four weight rows.
        unsafe {
            let vx = _mm256_loadu_ps(x_patch.add(k));
            a0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0.add(k)), a0);
            a1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1.add(k)), a1);
            a2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2.add(k)), a2);
            a3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3.add(k)), a3);
        }
        k += 8;
    }

    let hsum = |v: __m256| -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s2 = _mm_add_ps(s, sh);
        let s3 = _mm_movehl_ps(s2, s2);
        _mm_cvtss_f32(_mm_add_ss(s2, s3))
    };

    let mut r0 = b0 + hsum(a0);
    let mut r1 = b1 + hsum(a1);
    let mut r2 = b2 + hsum(a2);
    let mut r3 = b3 + hsum(a3);
    while k < k_len {
        // SAFETY: `k < k_len`.
        unsafe {
            let xv = *x_patch.add(k);
            r0 += xv * *w0.add(k);
            r1 += xv * *w1.add(k);
            r2 += xv * *w2.add(k);
            r3 += xv * *w3.add(k);
        }
        k += 1;
    }
    [r0, r1, r2, r3]
}
