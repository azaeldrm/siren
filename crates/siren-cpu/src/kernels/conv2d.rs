use crate::pool::CpuPool;

#[cfg(target_arch = "x86_64")]
use super::deinterleave_8x2_ps;
use super::{SendConstPtr, SendMutPtr};

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA, guarantees `w_in >= 2` (for the `ow == 0` boundary reads at
// `+0`/`+1`), and bounds-checks input, weight, bias, and disjoint output channel buffers.
unsafe fn conv2d_3x3s2p1_avx2(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    oc0: usize,
    oc1: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    // Fast 4-output-channel path for c_in == 1 (first stem conv layer).
    let mut oc = oc0;
    if c_in == 1 {
        while oc + 4 <= oc1 {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
            let bv0 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
            let bv1 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 1) });
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
            let bv2 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 2) });
            let bv3 = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + 3) });
            let vb0 = _mm256_set1_ps(bv0);
            let vb1 = _mm256_set1_ps(bv1);
            let vb2 = _mm256_set1_ps(bv2);
            let vb3 = _mm256_set1_ps(bv3);

            let wp = [
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                unsafe { w_ptr.add(oc * 9) },
                unsafe { w_ptr.add((oc + 1) * 9) },
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                unsafe { w_ptr.add((oc + 2) * 9) },
                unsafe { w_ptr.add((oc + 3) * 9) },
            ];
            let mut vw = [[_mm256_setzero_ps(); 9]; 4];
            for c in 0..4 {
                for t in 0..9 {
                    // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_3x3s2p1_avx2` preconditions.
                    vw[c][t] = _mm256_set1_ps(unsafe { *wp[c].add(t) });
                }
            }

            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
            let op0 = unsafe { out_ptr.add(oc * hw_out) };
            let op1 = unsafe { out_ptr.add((oc + 1) * hw_out) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
            let op2 = unsafe { out_ptr.add((oc + 2) * hw_out) };
            let op3 = unsafe { out_ptr.add((oc + 3) * hw_out) };

            for oh in 0..h_out {
                let ih0 = (oh * 2) as isize - 1;
                let interior_h = ih0 >= 0 && ih0 + 2 < h_in as isize;
                if interior_h {
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                    let r0 = unsafe { in_ptr.add((ih0 as usize) * w_in) };
                    let r1 = unsafe { r0.add(w_in) };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                    let r2 = unsafe { r1.add(w_in) };
                    let row_off = oh * w_out;

                    // ow == 0 boundary
                    for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
                        let wc = wp[c];
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        unsafe {
                            acc += *r0 * *wc.add(1) + *r0.add(1) * *wc.add(2);
                            acc += *r1 * *wc.add(4) + *r1.add(1) * *wc.add(5);
                            acc += *r2 * *wc.add(7) + *r2.add(1) * *wc.add(8);
                            *op.add(row_off) = acc;
                        }
                    }

                    // Interior ow in 8-wide chunks
                    let mut ow = 1usize;
                    while ow + 8 < w_out && (ow * 2 - 1) + 18 <= w_in {
                        let iw0 = ow * 2 - 1;
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x00, x01) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r0.add(iw0)),
                                _mm256_loadu_ps(r0.add(iw0 + 8)),
                            )
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x02, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r0.add(iw0 + 2)),
                                _mm256_loadu_ps(r0.add(iw0 + 10)),
                            )
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x10, x11) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r1.add(iw0)),
                                _mm256_loadu_ps(r1.add(iw0 + 8)),
                            )
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x12, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r1.add(iw0 + 2)),
                                _mm256_loadu_ps(r1.add(iw0 + 10)),
                            )
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x20, x21) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r2.add(iw0)),
                                _mm256_loadu_ps(r2.add(iw0 + 8)),
                            )
                        };
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                        let (x22, _) = unsafe {
                            deinterleave_8x2_ps(
                                _mm256_loadu_ps(r2.add(iw0 + 2)),
                                _mm256_loadu_ps(r2.add(iw0 + 10)),
                            )
                        };

                        macro_rules! eval_ch {
                            ($c:expr, $vb:ident, $op:ident) => {{
                                let mut a = $vb;
                                a = _mm256_fmadd_ps(x00, vw[$c][0], a);
                                a = _mm256_fmadd_ps(x01, vw[$c][1], a);
                                a = _mm256_fmadd_ps(x02, vw[$c][2], a);
                                a = _mm256_fmadd_ps(x10, vw[$c][3], a);
                                a = _mm256_fmadd_ps(x11, vw[$c][4], a);
                                a = _mm256_fmadd_ps(x12, vw[$c][5], a);
                                a = _mm256_fmadd_ps(x20, vw[$c][6], a);
                                a = _mm256_fmadd_ps(x21, vw[$c][7], a);
                                a = _mm256_fmadd_ps(x22, vw[$c][8], a);
                                // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_3x3s2p1_avx2` preconditions.
                                unsafe { _mm256_storeu_ps($op.add(row_off + ow), a) };
                            }};
                        }
                        eval_ch!(0, vb0, op0);
                        eval_ch!(1, vb1, op1);
                        eval_ch!(2, vb2, op2);
                        eval_ch!(3, vb3, op3);
                        ow += 8;
                    }

                    // Tail ow
                    while ow < w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                            let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
                            let wc = wp[c];
                            for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                                for kx in 0..3 {
                                    let iw = iw0 + kx as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                                        unsafe {
                                            acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                        }
                                    }
                                }
                            }
                            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                            unsafe { *op.add(row_off + ow) = acc };
                        }
                        ow += 1;
                    }
                } else {
                    let row_off = oh * w_out;
                    for ow in 0..w_out {
                        let iw0 = (ow * 2) as isize - 1;
                        for (c, op) in [op0, op1, op2, op3].iter().enumerate() {
                            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                            let mut acc = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc + c) });
                            let wc = wp[c];
                            for ky in 0..3 {
                                let ih = ih0 + ky as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                                let rp = unsafe { in_ptr.add((ih as usize) * w_in) };
                                for kx in 0..3 {
                                    let iw = iw0 + kx as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                                        unsafe {
                                            acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                        }
                                    }
                                }
                            }
                            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                            unsafe { *op.add(row_off + ow) = acc };
                        }
                    }
                }
            }
            oc += 4;
        }
    }

    // Remainder channels or c_in > 1
    while oc < oc1 {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(oc) });
        let o_base = oc * hw_out;
        let w_oc = oc * c_in * 9;
        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
            for ow in 0..w_out {
                let iw0 = (ow * 2) as isize - 1;
                let mut acc = bv;
                for ic in 0..c_in {
                    let i_ic = ic * hw_in;
                    let w_ic = w_oc + ic * 9;
                    for ky in 0..3 {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let i_row = i_ic + (ih as usize) * w_in;
                        let w_row = w_ic + ky * 3;
                        for kx in 0..3 {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                                unsafe {
                                    acc +=
                                        *in_ptr.add(i_row + iw as usize) * *w_ptr.add(w_row + kx);
                                }
                            }
                        }
                    }
                }
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_3x3s2p1_avx2`.
                unsafe { *out_ptr.add(o_base + oh * w_out + ow) = acc };
            }
        }
        oc += 1;
    }
}

/// Standard NCHW 2D convolution.
/// `input`: `[c_in, h_in, w_in]`, `weight`: `[c_out, c_in, kh, kw]`,
/// `out`: `[c_out, h_out, w_out]`.
pub fn conv2d_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    c_in: usize,
    h_in: usize,
    w_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    out: &mut [f32],
) {
    assert!(stride > 0);
    let pad2 = pad.checked_mul(2).expect("conv2d pad overflow");
    let h_out = h_in
        .checked_add(pad2)
        .and_then(|v| v.checked_sub(kh))
        .expect("conv2d h_in + 2*pad < kh")
        / stride
        + 1;
    let w_out = w_in
        .checked_add(pad2)
        .and_then(|v| v.checked_sub(kw))
        .expect("conv2d w_in + 2*pad < kw")
        / stride
        + 1;
    let hw_in = h_in.checked_mul(w_in).expect("conv2d hw_in overflow");
    let hw_out = h_out.checked_mul(w_out).expect("conv2d hw_out overflow");
    let k_hw = kh.checked_mul(kw).expect("conv2d k_hw overflow");
    let in_len = c_in.checked_mul(hw_in).expect("conv2d input size overflow");
    let w_len = c_out
        .checked_mul(c_in)
        .and_then(|v| v.checked_mul(k_hw))
        .expect("conv2d weight size overflow");
    let out_len = c_out
        .checked_mul(hw_out)
        .expect("conv2d output size overflow");
    assert!(input.len() >= in_len, "conv2d input buffer too short");
    assert!(weight.len() >= w_len, "conv2d weight buffer too short");
    assert!(out.len() >= out_len, "conv2d output buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= c_out);
    }

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    let use_fast_3x3s2p1 = kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && c_in == 1
        && w_in >= 20
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");

    let min_oc = if c_out
        .saturating_mul(hw_out)
        .saturating_mul(c_in)
        .saturating_mul(k_hw)
        < 64 * 1024
    {
        c_out
    } else {
        4
    };

    pool.parallel_for(c_out, min_oc, |oc0, oc1| {
        #[cfg(target_arch = "x86_64")]
        if use_fast_3x3s2p1 {
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            unsafe {
                conv2d_3x3s2p1_avx2(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    c_in,
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    oc0,
                    oc1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for oc in oc0..oc1 {
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(oc) });
            let o_base = oc * hw_out;
            let w_oc = oc * c_in * k_hw;
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - pad as isize;
                    let mut acc = bv;
                    for ic in 0..c_in {
                        let i_ic = ic * hw_in;
                        let w_ic = w_oc + ic * k_hw;
                        for ky in 0..kh {
                            let ih = ih0 + ky as isize;
                            if ih < 0 || ih >= h_in as isize {
                                continue;
                            }
                            let i_row = i_ic + (ih as usize) * w_in;
                            let w_row = w_ic + ky * kw;
                            for kx in 0..kw {
                                let iw = iw0 + kx as isize;
                                if iw < 0 || iw >= w_in as isize {
                                    continue;
                                }
                                // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                                unsafe {
                                    acc += *in_ptr.as_ptr().add(i_row + iw as usize)
                                        * *w_ptr.as_ptr().add(w_row + kx);
                                }
                            }
                        }
                    }
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    unsafe { *out_ptr.as_ptr().add(o_base + oh * w_out + ow) = acc };
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA, guarantees `w_in >= 2` (for the `ow == 0` boundary reads at
// `+0`/`+1`), and bounds-checks input, weight, bias, and disjoint output channel buffers.
unsafe fn conv2d_dw_3x3s2p1_avx2(
    in_ptr: *const f32,
    w_ptr: *const f32,
    b_ptr: Option<*const f32>,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    c0: usize,
    c1: usize,
    out_ptr: *mut f32,
) {
    use std::arch::x86_64::*;
    let hw_in = h_in * w_in;
    let hw_out = h_out * w_out;

    for c in c0..c1 {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
        let bv = b_ptr.map_or(0.0, |p| unsafe { *p.add(c) });
        let vb = _mm256_set1_ps(bv);
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
        let i_base = unsafe { in_ptr.add(c * hw_in) };
        let o_base = unsafe { out_ptr.add(c * hw_out) };
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
        let wc = unsafe { w_ptr.add(c * 9) };
        let wv = [
            // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
            _mm256_set1_ps(unsafe { *wc }),
            _mm256_set1_ps(unsafe { *wc.add(1) }),
            // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
            _mm256_set1_ps(unsafe { *wc.add(2) }),
            _mm256_set1_ps(unsafe { *wc.add(3) }),
            // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
            _mm256_set1_ps(unsafe { *wc.add(4) }),
            _mm256_set1_ps(unsafe { *wc.add(5) }),
            // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
            _mm256_set1_ps(unsafe { *wc.add(6) }),
            _mm256_set1_ps(unsafe { *wc.add(7) }),
            // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
            _mm256_set1_ps(unsafe { *wc.add(8) }),
        ];

        for oh in 0..h_out {
            let ih0 = (oh * 2) as isize - 1;
            let row_off = oh * w_out;
            if ih0 >= 0 && ih0 + 2 < h_in as isize {
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                let r0 = unsafe { i_base.add((ih0 as usize) * w_in) };
                let r1 = unsafe { r0.add(w_in) };
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                let r2 = unsafe { r1.add(w_in) };

                // ow == 0
                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                unsafe {
                    *o_base.add(row_off) = bv
                        + *r0 * *wc.add(1)
                        + *r0.add(1) * *wc.add(2)
                        + *r1 * *wc.add(4)
                        + *r1.add(1) * *wc.add(5)
                        + *r2 * *wc.add(7)
                        + *r2.add(1) * *wc.add(8);
                }

                let mut ow = 1usize;
                while ow + 8 < w_out && (ow * 2 - 1) + 18 <= w_in {
                    let iw0 = ow * 2 - 1;
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x00, x01) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r0.add(iw0)),
                            _mm256_loadu_ps(r0.add(iw0 + 8)),
                        )
                    };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x02, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r0.add(iw0 + 2)),
                            _mm256_loadu_ps(r0.add(iw0 + 10)),
                        )
                    };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x10, x11) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r1.add(iw0)),
                            _mm256_loadu_ps(r1.add(iw0 + 8)),
                        )
                    };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x12, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r1.add(iw0 + 2)),
                            _mm256_loadu_ps(r1.add(iw0 + 10)),
                        )
                    };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x20, x21) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r2.add(iw0)),
                            _mm256_loadu_ps(r2.add(iw0 + 8)),
                        )
                    };
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    let (x22, _) = unsafe {
                        deinterleave_8x2_ps(
                            _mm256_loadu_ps(r2.add(iw0 + 2)),
                            _mm256_loadu_ps(r2.add(iw0 + 10)),
                        )
                    };

                    let mut a = vb;
                    a = _mm256_fmadd_ps(x00, wv[0], a);
                    a = _mm256_fmadd_ps(x01, wv[1], a);
                    a = _mm256_fmadd_ps(x02, wv[2], a);
                    a = _mm256_fmadd_ps(x10, wv[3], a);
                    a = _mm256_fmadd_ps(x11, wv[4], a);
                    a = _mm256_fmadd_ps(x12, wv[5], a);
                    a = _mm256_fmadd_ps(x20, wv[6], a);
                    a = _mm256_fmadd_ps(x21, wv[7], a);
                    a = _mm256_fmadd_ps(x22, wv[8], a);
                    // SAFETY: Target feature and buffer bounds are guaranteed by `conv2d_dw_3x3s2p1_avx2` preconditions.
                    unsafe { _mm256_storeu_ps(o_base.add(row_off + ow), a) };
                    ow += 8;
                }

                while ow < w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for (ky, rp) in [r0, r1, r2].iter().enumerate() {
                        for kx in 0..3 {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                                unsafe {
                                    acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                }
                            }
                        }
                    }
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    unsafe { *o_base.add(row_off + ow) = acc };
                    ow += 1;
                }
            } else {
                for ow in 0..w_out {
                    let iw0 = (ow * 2) as isize - 1;
                    let mut acc = bv;
                    for ky in 0..3 {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                        let rp = unsafe { i_base.add((ih as usize) * w_in) };
                        for kx in 0..3 {
                            let iw = iw0 + kx as isize;
                            if iw >= 0 && iw < w_in as isize {
                                // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                                unsafe {
                                    acc += *rp.add(iw as usize) * *wc.add(ky * 3 + kx);
                                }
                            }
                        }
                    }
                    // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `conv2d_dw_3x3s2p1_avx2`.
                    unsafe { *o_base.add(row_off + ow) = acc };
                }
            }
        }
    }
}

/// Depthwise NCHW 2D convolution.
/// `input`: `[channels, h_in, w_in]`, `weight`: `[channels, kh, kw]`,
/// `out`: `[channels, h_out, w_out]`.
pub fn conv2d_dw_f32_nchw(
    pool: &CpuPool,
    input: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    channels: usize,
    h_in: usize,
    w_in: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
    out: &mut [f32],
) {
    assert!(stride > 0);
    let pad2 = pad.checked_mul(2).expect("conv2d_dw pad overflow");
    let h_out = h_in
        .checked_add(pad2)
        .and_then(|v| v.checked_sub(kh))
        .expect("conv2d_dw h_in + 2*pad < kh")
        / stride
        + 1;
    let w_out = w_in
        .checked_add(pad2)
        .and_then(|v| v.checked_sub(kw))
        .expect("conv2d_dw w_in + 2*pad < kw")
        / stride
        + 1;
    let hw_in = h_in.checked_mul(w_in).expect("conv2d_dw hw_in overflow");
    let hw_out = h_out.checked_mul(w_out).expect("conv2d_dw hw_out overflow");
    let k_hw = kh.checked_mul(kw).expect("conv2d_dw k_hw overflow");
    let in_len = channels
        .checked_mul(hw_in)
        .expect("conv2d_dw input size overflow");
    let w_len = channels
        .checked_mul(k_hw)
        .expect("conv2d_dw weight size overflow");
    let out_len = channels
        .checked_mul(hw_out)
        .expect("conv2d_dw output size overflow");
    assert!(input.len() >= in_len, "conv2d_dw input buffer too short");
    assert!(weight.len() >= w_len, "conv2d_dw weight buffer too short");
    assert!(out.len() >= out_len, "conv2d_dw output buffer too short");
    if let Some(b) = bias {
        assert!(b.len() >= channels);
    }

    let in_ptr = SendConstPtr(input.as_ptr());
    let w_ptr = SendConstPtr(weight.as_ptr());
    let b_ptr = bias.map(|b| SendConstPtr(b.as_ptr()));
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    #[cfg(target_arch = "x86_64")]
    let use_fast_3x3s2p1 = kh == 3
        && kw == 3
        && stride == 2
        && pad == 1
        && w_in >= 20
        && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma");

    let min_c = if channels.saturating_mul(hw_out).saturating_mul(k_hw) < 64 * 1024 {
        channels
    } else {
        4
    };

    pool.parallel_for(channels, min_c, |c0, c1| {
        #[cfg(target_arch = "x86_64")]
        if use_fast_3x3s2p1 {
            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
            unsafe {
                conv2d_dw_3x3s2p1_avx2(
                    in_ptr.as_ptr(),
                    w_ptr.as_ptr(),
                    b_ptr.map(|p| p.as_ptr()),
                    h_in,
                    w_in,
                    h_out,
                    w_out,
                    c0,
                    c1,
                    out_ptr.as_ptr(),
                );
            }
            return;
        }
        for c in c0..c1 {
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let bv = b_ptr.map_or(0.0, |p| unsafe { *p.as_ptr().add(c) });
            let i_base = c * hw_in;
            let o_base = c * hw_out;
            let w_base = c * k_hw;
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - pad as isize;
                    let mut acc = bv;
                    for ky in 0..kh {
                        let ih = ih0 + ky as isize;
                        if ih < 0 || ih >= h_in as isize {
                            continue;
                        }
                        let i_row = i_base + (ih as usize) * w_in;
                        let w_row = w_base + ky * kw;
                        for kx in 0..kw {
                            let iw = iw0 + kx as isize;
                            if iw < 0 || iw >= w_in as isize {
                                continue;
                            }
                            // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                            unsafe {
                                acc += *in_ptr.as_ptr().add(i_row + iw as usize)
                                    * *w_ptr.as_ptr().add(w_row + kx);
                            }
                        }
                    }
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    unsafe { *out_ptr.as_ptr().add(o_base + oh * w_out + ow) = acc };
                }
            }
        }
    });
}
