//! Unit tests for streaming fast 1D convolutions (`F(6,3)` and `RFFT-64` 3-mul).

use super::rfft64::conv1d_rfft64_streaming_with_sb;
use super::rfft64::{FFT_BINS, FFT_N, Rfft64Plan};
use super::winograd::{
    conv1d_winograd_f63_streaming_with_sb, wino_transform_filter_1d, wino_transform_input_1d,
    wino_transform_output_1d,
};
use super::{
    FastConvAutoConfig, FastConvMode, FastConvScratch, conv1d_fast_1d_streaming,
    conv1d_fast_1d_streaming_with_scratch, fp16_hw_or_sim_available, select_fast_conv1d_mode,
};
use crate::conv::{Conv1dParams, conv1d_out_len};
use crate::pool::CpuPool;

#[cfg(not(target_arch = "aarch64"))]
use super::gemm::{f16_add, f16_fma, f16_fma_f64_exact, f64_to_f16_exact};
#[cfg(not(target_arch = "aarch64"))]
use siren_core::gguf::quant::f16_to_f32;

fn conv1d_f64_ref(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    b: Option<&[f32]>,
    c_out: usize,
    k: usize,
    params: Conv1dParams,
) -> Vec<f64> {
    let t_out = conv1d_out_len(t_in, k, params.stride, params.padding, params.dilation).unwrap();
    let mut out = vec![0.0f64; c_out * t_out];
    for oc in 0..c_out {
        let bv = b.map_or(0.0f64, |bs| bs[oc] as f64);
        for to in 0..t_out {
            let mut acc = bv;
            for ic in 0..c_in {
                for ki in 0..k {
                    let pos = to * params.stride + ki * params.dilation;
                    if pos >= params.padding {
                        let ti = pos - params.padding;
                        if ti < t_in {
                            acc +=
                                (x[ic * t_in + ti] as f64) * (w[(oc * c_in + ic) * k + ki] as f64);
                        }
                    }
                }
            }
            out[oc * t_out + to] = acc;
        }
    }
    out
}

fn rel_l2(got: &[f32], ref_f64: &[f64]) -> (f64, f64) {
    let mut max_abs = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&g, &r) in got.iter().zip(ref_f64.iter()) {
        let d = g as f64 - r;
        max_abs = max_abs.max(d.abs());
        err_sq += d * d;
        ref_sq += r * r;
    }
    let rel = if ref_sq > 0.0 {
        (err_sq / ref_sq).sqrt()
    } else {
        err_sq.sqrt()
    };
    (max_abs, rel)
}

fn lcg_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
        out.push(u * scale);
    }
    out
}

#[test]
fn rfft64_roundtrip_unitary() {
    let plan = Rfft64Plan::new();
    let x_v = lcg_vec(FFT_N, 12345, 2.0);
    let mut x = [0.0f32; FFT_N];
    x.copy_from_slice(&x_v);
    let mut re = [0.0f32; FFT_BINS];
    let mut im = [0.0f32; FFT_BINS];
    let mut y = [0.0f32; FFT_N];
    plan.forward_unitary(&x, &mut re, &mut im);
    plan.inverse_unitary(&re, &im, &mut y);
    let mut max_err = 0.0f32;
    for i in 0..FFT_N {
        max_err = max_err.max((x[i] - y[i]).abs());
    }
    assert!(max_err < 1e-5, "rfft64 roundtrip max_err={max_err}");
}

#[cfg(target_arch = "aarch64")]
#[test]
fn rfft64_neon4_matches_scalar() {
    use std::arch::aarch64::*;
    let plan = Rfft64Plan::new();
    let mut xs = [[0.0f32; FFT_N]; 4];
    for lane in 0..4 {
        let v = lcg_vec(FFT_N, 1000 + lane as u64, 2.0);
        xs[lane].copy_from_slice(&v);
    }
    // SAFETY: AdvSIMD (NEON) is mandatory on aarch64.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let mut x4 = [zero; FFT_N];
        for n in 0..FFT_N {
            let col = [xs[0][n], xs[1][n], xs[2][n], xs[3][n]];
            x4[n] = vld1q_f32(col.as_ptr());
        }
        let mut re4 = [zero; FFT_BINS];
        let mut im4 = [zero; FFT_BINS];
        let mut out4 = [zero; FFT_N];
        plan.forward_unitary_4(&x4, &mut re4, &mut im4);
        plan.inverse_unitary_4(&re4, &im4, &mut out4);

        for lane in 0..4 {
            let mut re = [0.0f32; FFT_BINS];
            let mut im = [0.0f32; FFT_BINS];
            let mut out = [0.0f32; FFT_N];
            plan.forward_unitary(&xs[lane], &mut re, &mut im);
            plan.inverse_unitary(&re, &im, &mut out);
            let mut rtmp = [0.0f32; 4];
            let mut itmp = [0.0f32; 4];
            for b in 0..FFT_BINS {
                vst1q_f32(rtmp.as_mut_ptr(), re4[b]);
                vst1q_f32(itmp.as_mut_ptr(), im4[b]);
                assert!((rtmp[lane] - re[b]).abs() < 1e-5);
                assert!((itmp[lane] - im[b]).abs() < 1e-5);
            }
            for n in 0..FFT_N {
                vst1q_f32(rtmp.as_mut_ptr(), out4[n]);
                assert!((rtmp[lane] - out[n]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn winograd_f63_algebraic_exactness() {
    let dv = lcg_vec(8, 7, 1.5);
    let gv = lcg_vec(3, 9, 1.5);
    let mut d = [0.0f32; 8];
    let mut g = [0.0f32; 3];
    d.copy_from_slice(&dv);
    g.copy_from_slice(&gv);
    let mut u = [0.0f32; 8];
    let mut v = [0.0f32; 8];
    let mut m = [0.0f32; 8];
    let mut y = [0.0f32; 6];
    wino_transform_filter_1d(&g, &mut u);
    wino_transform_input_1d(&d, &mut v);
    for i in 0..8 {
        m[i] = u[i] * v[i];
    }
    wino_transform_output_1d(&m, &mut y);
    for (i, &yi) in y.iter().enumerate() {
        let ref_i = d[i] * g[0] + d[i + 1] * g[1] + d[i + 2] * g[2];
        assert!(
            (yi - ref_i).abs() < 1e-5,
            "F(6,3) mismatch at {i}: got={yi} ref={ref_i}"
        );
    }
}

#[test]
fn streaming_matches_f64_all_modes_kernels_dilations_odd_t() {
    let pool = CpuPool::new(2);
    let modes = [FastConvMode::Fp32, FastConvMode::Fp16];
    let configs = [
        (16, 12, 137, 3, 1),
        (16, 12, 137, 3, 3),
        (16, 12, 137, 3, 5),
        (16, 12, 203, 7, 1),
        (16, 12, 203, 7, 3),
        (16, 12, 203, 7, 5),
        (16, 12, 259, 11, 1),
        (16, 12, 259, 11, 3),
        (16, 12, 259, 11, 5),
    ];

    for &(c_in, c_out, t_in, k, d) in &configs {
        let padding = (k - 1) * d / 2;
        let params = Conv1dParams {
            stride: 1,
            padding,
            dilation: d,
            groups: 1,
        };
        let x = lcg_vec(c_in * t_in, 100 + k as u64 * 17 + d as u64, 1.5);
        let w = lcg_vec(c_out * c_in * k, 200 + t_in as u64, 0.5);
        let b = lcg_vec(c_out, 300 + k as u64, 0.25);
        let ref_out = conv1d_f64_ref(&x, c_in, t_in, &w, Some(&b), c_out, k, params);
        let mut got = vec![0.0f32; c_out * t_in];

        for &mode in &modes {
            got.fill(0.0);
            conv1d_fast_1d_streaming(
                &pool,
                &x,
                c_in,
                t_in,
                &w,
                Some(&b),
                c_out,
                k,
                params,
                mode,
                &mut got,
            );
            let (max_abs, rel) = rel_l2(&got, &ref_out);
            let limit = if mode.is_fp16() { 5e-3 } else { 1e-4 };
            assert!(
                rel < limit,
                "c_in={c_in} c_out={c_out} t={t_in} k={k} d={d} mode={mode:?}: max_abs={max_abs:.3e} rel_l2={rel:.3e} >= {limit:.3e}"
            );
        }
    }
}

#[test]
fn streaming_matches_f64_large_odd_t_and_zero_tensor() {
    let pool = CpuPool::new(2);
    let c_in = 8;
    let c_out = 8;
    let t_in = 15601;
    let k = 11;
    let d = 5;
    let params = Conv1dParams {
        stride: 1,
        padding: (k - 1) * d / 2,
        dilation: d,
        groups: 1,
    };
    let x = lcg_vec(c_in * t_in, 777, 1.0);
    let w = lcg_vec(c_out * c_in * k, 888, 0.2);
    let mut got = vec![0.0f32; c_out * t_in];
    conv1d_fast_1d_streaming(
        &pool,
        &x,
        c_in,
        t_in,
        &w,
        None,
        c_out,
        k,
        params,
        FastConvMode::Fp32,
        &mut got,
    );
    for &to in &[0usize, 1, 4, 5, 53, 54, 7800, 15595, 15599, 15600] {
        for oc in 0..c_out {
            let mut acc = 0.0f64;
            for ic in 0..c_in {
                for ki in 0..k {
                    let pos = to + ki * d;
                    if pos >= params.padding {
                        let ti = pos - params.padding;
                        if ti < t_in {
                            acc +=
                                (x[ic * t_in + ti] as f64) * (w[(oc * c_in + ic) * k + ki] as f64);
                        }
                    }
                }
            }
            let diff = (got[oc * t_in + to] as f64 - acc).abs();
            assert!(diff < 1e-4, "oc={oc} to={to}: diff={diff:.3e}");
        }
    }

    // Zero-tensor check for FP16 dynamic scaling (must produce exact zeros, no NaN/Inf).
    let xz = vec![0.0f32; c_in * 64];
    let wz = vec![0.0f32; c_out * c_in * k];
    let mut gz = vec![1.0f32; c_out * 64];
    conv1d_fast_1d_streaming(
        &pool,
        &xz,
        c_in,
        64,
        &wz,
        None,
        c_out,
        k,
        params,
        FastConvMode::Fp16,
        &mut gz,
    );
    assert!(gz.iter().all(|&v| v == 0.0 && v.is_finite()));
}

#[test]
fn streaming_matches_f64_general_padding() {
    let pool = CpuPool::new(2);
    let c_in = 4;
    let c_out = 4;
    let t_in = 73;
    for &(k, d, padding) in &[(3usize, 3usize, 1usize), (7, 3, 5), (11, 5, 13)] {
        let params = Conv1dParams {
            stride: 1,
            padding,
            dilation: d,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, 1, padding, d).unwrap();
        let x = lcg_vec(c_in * t_in, 42 + padding as u64, 1.0);
        let w = lcg_vec(c_out * c_in * k, 99 + k as u64, 0.5);
        let ref_out = conv1d_f64_ref(&x, c_in, t_in, &w, None, c_out, k, params);
        let mut got = vec![0.0f32; c_out * t_out];
        conv1d_fast_1d_streaming(
            &pool,
            &x,
            c_in,
            t_in,
            &w,
            None,
            c_out,
            k,
            params,
            FastConvMode::Fp32,
            &mut got,
        );
        let (max_abs, rel) = rel_l2(&got, &ref_out);
        assert!(
            rel < 1e-4,
            "general pad k={k} d={d} pad={padding}: max_abs={max_abs:.3e} rel_l2={rel:.3e}"
        );
    }
}

#[test]
fn streaming_nan_and_inf_propagation_fp16() {
    let pool = CpuPool::new(2);
    let c_in = 8;
    let c_out = 8;
    let t_in = 64;
    for &k in &[3usize, 7usize, 11usize] {
        let params = Conv1dParams {
            stride: 1,
            padding: (k - 1) / 2,
            dilation: 1,
            groups: 1,
        };
        let base_x = lcg_vec(c_in * t_in, 314 + k as u64, 0.5);
        let base_w = lcg_vec(c_out * c_in * k, 271 + k as u64, 0.25);
        let mut out = vec![0.0f32; c_out * t_in];

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut x = base_x.clone();
            x[17] = bad;
            out.fill(0.0);
            conv1d_fast_1d_streaming(
                &pool,
                &x,
                c_in,
                t_in,
                &base_w,
                None,
                c_out,
                k,
                params,
                FastConvMode::Fp16,
                &mut out,
            );
            assert!(
                out.iter().any(|v| v.is_nan()),
                "k={k} input {bad} must propagate NaN in FP16 streaming"
            );

            let mut w = base_w.clone();
            w[5] = bad;
            out.fill(0.0);
            conv1d_fast_1d_streaming(
                &pool,
                &base_x,
                c_in,
                t_in,
                &w,
                None,
                c_out,
                k,
                params,
                FastConvMode::Fp16,
                &mut out,
            );
            assert!(
                out.iter().any(|v| v.is_nan()),
                "k={k} weight {bad} must propagate NaN in FP16 streaming"
            );
        }
    }
}

#[test]
fn select_fast_conv1d_mode_rules() {
    let same = |k: usize, d: usize| Conv1dParams {
        stride: 1,
        padding: (k - 1) * d / 2,
        dilation: d,
        groups: 1,
    };
    let cfg_fp16 = FastConvAutoConfig { allow_fp16: true };
    let cfg_fp32 = FastConvAutoConfig { allow_fp16: false };

    // Gating rejections.
    assert_eq!(
        select_fast_conv1d_mode(
            256,
            256,
            256,
            3,
            Conv1dParams {
                stride: 2,
                ..same(3, 1)
            },
            cfg_fp16
        ),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(
            256,
            256,
            256,
            3,
            Conv1dParams {
                groups: 2,
                ..same(3, 1)
            },
            cfg_fp16
        ),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(
            256,
            256,
            256,
            3,
            Conv1dParams {
                padding: 0,
                ..same(3, 1)
            },
            cfg_fp16
        ),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(
            256,
            256,
            256,
            3,
            Conv1dParams {
                dilation: 0,
                padding: 0,
                stride: 1,
                groups: 1
            },
            cfg_fp16
        ),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(63, 256, 256, 3, same(3, 1), cfg_fp16),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 63, 256, 7, same(7, 1), cfg_fp16),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 256, 63, 11, same(11, 1), cfg_fp16),
        None
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 256, 256, 5, same(5, 1), cfg_fp16),
        None
    );

    let expected_f16 = if fp16_hw_or_sim_available() {
        FastConvMode::Fp16
    } else {
        FastConvMode::Fp32
    };
    assert_eq!(
        select_fast_conv1d_mode(128, 128, 256, 3, same(3, 1), cfg_fp16),
        Some(expected_f16)
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 128, 256, 3, same(3, 1), cfg_fp16),
        Some(expected_f16)
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 256, 256, 3, same(3, 3), cfg_fp16),
        Some(expected_f16)
    );
    assert_eq!(
        select_fast_conv1d_mode(512, 256, 256, 3, same(3, 1), cfg_fp16),
        Some(FastConvMode::Fp32)
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 512, 256, 3, same(3, 1), cfg_fp16),
        Some(FastConvMode::Fp32)
    );
    assert_eq!(
        select_fast_conv1d_mode(256, 256, 256, 3, same(3, 1), cfg_fp32),
        Some(FastConvMode::Fp32)
    );

    for &k in &[7usize, 11usize] {
        for &d in &[1usize, 3usize, 5usize] {
            assert_eq!(
                select_fast_conv1d_mode(128, 128, 256, k, same(k, d), cfg_fp16),
                Some(expected_f16)
            );
            assert_eq!(
                select_fast_conv1d_mode(256, 256, 256, k, same(k, d), cfg_fp32),
                Some(FastConvMode::Fp32)
            );
        }
    }
}

#[test]
fn streaming_shapes_modes_and_scratch_reuse() {
    let pool = CpuPool::new(2);
    let mut scratch = FastConvScratch::new();
    assert_eq!(scratch.memory_bytes(), 0);

    let shapes = [
        // k = 3: c=128, c=256, asymmetric, and odd non-multiple-of-4
        (128usize, 128usize, 97usize, 3usize, 1usize),
        (128, 64, 97, 3, 3),
        (256, 256, 73, 3, 5),
        (17, 13, 83, 3, 3),
        // k = 7: c=128, asymmetric, and odd
        (128, 128, 131, 7, 1),
        (128, 64, 131, 7, 3),
        (17, 13, 149, 7, 5),
        // k = 11: c=128, asymmetric, and odd
        (128, 128, 179, 11, 1),
        (128, 64, 179, 11, 3),
        (17, 13, 193, 11, 5),
    ];

    for &(c_in, c_out, t_in, k, d) in &shapes {
        let params = Conv1dParams {
            stride: 1,
            padding: (k - 1) * d / 2,
            dilation: d,
            groups: 1,
        };
        let x = lcg_vec(c_in * t_in, 1000 + c_in as u64 + k as u64, 1.0);
        let w = lcg_vec(c_out * c_in * k, 2000 + c_out as u64 + d as u64, 0.25);
        let b = lcg_vec(c_out, 3000 + k as u64 + d as u64, 0.2);
        let ref_out = conv1d_f64_ref(&x, c_in, t_in, &w, Some(&b), c_out, k, params);

        let mut got = vec![0.0f32; c_out * t_in];
        for &mode in &[FastConvMode::Fp32, FastConvMode::Fp16] {
            got.fill(0.0);
            let _ = conv1d_fast_1d_streaming_with_scratch(
                &pool,
                &x,
                c_in,
                t_in,
                &w,
                Some(&b),
                c_out,
                k,
                params,
                mode,
                &mut scratch,
                &mut got,
            );
            let (max_abs, rel) = rel_l2(&got, &ref_out);
            let limit = if mode.is_fp16() { 5e-3 } else { 1e-4 };
            assert!(
                rel < limit,
                "stream vs f64 c_in={c_in} c_out={c_out} t={t_in} k={k} d={d} mode={mode:?}: max={max_abs:.3e} rel={rel:.3e}"
            );
        }
    }
    assert!(scratch.memory_bytes() > 0);
    scratch.clear();
    assert_eq!(scratch.memory_bytes(), 0);
}

#[test]
fn streaming_multi_superblock_matches_f64() {
    let pool = CpuPool::new(2);
    let c_in = 8;
    let c_out = 8;
    let t_in = 4097;
    let mut scratch = FastConvScratch::new();
    for &(k, d, mode) in &[
        (3usize, 3usize, FastConvMode::Fp32),
        (3, 5, FastConvMode::Fp16),
        (7, 3, FastConvMode::Fp32),
        (7, 5, FastConvMode::Fp16),
        (11, 5, FastConvMode::Fp32),
        (11, 3, FastConvMode::Fp16),
    ] {
        let params = Conv1dParams {
            stride: 1,
            padding: (k - 1) * d / 2,
            dilation: d,
            groups: 1,
        };
        let x = lcg_vec(c_in * t_in, 500 + k as u64 * 11 + d as u64, 0.8);
        let w = lcg_vec(c_out * c_in * k, 600 + k as u64 * 13 + d as u64, 0.2);
        let b = lcg_vec(c_out, 700 + k as u64, 0.1);
        let mut got = vec![0.0f32; c_out * t_in];
        // Force multiple superblocks with max_sb = 64.
        match k {
            3 => conv1d_winograd_f63_streaming_with_sb(
                &pool,
                &x,
                c_in,
                t_in,
                &w,
                Some(&b),
                c_out,
                t_in,
                params,
                mode,
                64,
                &mut scratch,
                &mut got,
            ),
            _ => conv1d_rfft64_streaming_with_sb(
                &pool,
                &x,
                c_in,
                t_in,
                &w,
                Some(&b),
                c_out,
                t_in,
                k,
                params,
                mode,
                64,
                &mut scratch,
                &mut got,
            ),
        };
        let ref_out = conv1d_f64_ref(&x, c_in, t_in, &w, Some(&b), c_out, k, params);
        let (max_abs, rel) = rel_l2(&got, &ref_out);
        let limit = if mode.is_fp16() { 5e-3 } else { 1e-4 };
        assert!(
            rel < limit,
            "multi-sb k={k} d={d} mode={mode:?}: max={max_abs:.3e} rel={rel:.3e} >= {limit:.3e}"
        );
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[test]
fn f16_fma_fast_matches_reference_bit_for_bit() {
    let vals: &[u16] = &[
        0x0000, // +0
        0x8000, // -0
        0x0001, // min subnormal
        0x03ff, // max subnormal
        0x0400, // min normal
        0x3555, // ~1/3
        0x3c00, // 1.0
        0xbc00, // -1.0
        0x3c01, // 1.0 + eps
        0x4000, // 2.0
        0x4800, // 8.0
        0x7bff, // max normal 65504
        0xfbff, // -65504
        0x7c00, // +inf
        0xfc00, // -inf
        0x7e00, // qNaN
    ];
    for &acc in vals {
        let acc_f = f64::from(f16_to_f32(acc));
        for &a in vals {
            let a_f = f64::from(f16_to_f32(a));
            for &b in vals {
                let b_f = f64::from(f16_to_f32(b));
                let ref_h = f16_fma(acc, a, b);
                let ref_f = f64::from(f16_to_f32(ref_h));
                let got_f = f16_fma_f64_exact(acc_f, a_f, b_f);
                if ref_f.is_nan() {
                    assert!(got_f.is_nan(), "NaN mismatch for ({acc:#x},{a:#x},{b:#x})");
                } else {
                    assert_eq!(
                        got_f.to_bits(),
                        ref_f.to_bits(),
                        "bit mismatch for ({acc:#x},{a:#x},{b:#x}): got={got_f} ref={ref_f}"
                    );
                }
                let ma_h = f64_to_f16_exact(a_f.mul_add(b_f, acc_f));
                if f16_to_f32(ma_h).is_nan() {
                    assert!(f16_to_f32(ref_h).is_nan());
                } else {
                    assert_eq!(
                        ref_h, ma_h,
                        "f16_fma vs mul_add for ({acc:#x},{a:#x},{b:#x}): ref={ref_h:#x} ma={ma_h:#x}"
                    );
                }
            }
        }
    }
    // Check exact overflow tie at 65504 + 16 = 65520 -> +inf (RNE tie to even).
    assert_eq!(f16_fma(0x7bff, 0x4c00, 0x3c00), 0x7c00);
    // Check exact add rounding helper.
    assert_eq!(f16_add(0x3c00, 0x0001), 0x3c00);
    assert_eq!(f16_add(0x7bff, 0x4c00), 0x7c00);
    // Check 1.0 + 2^-11 (exact midpoint) -> ties to even 1.0 (lsb 0).
    assert_eq!(f64_to_f16_exact(1.0 + 1.0 / 2048.0), 0x3c00);
    // Check (1.0 + 2^-10) + 2^-11 (exact midpoint) -> ties to even 1.0 + 2^-9 (lsb 0).
    assert_eq!(f64_to_f16_exact(1.0 + 3.0 / 2048.0), 0x3c02);
}
