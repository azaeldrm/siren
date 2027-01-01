// SPDX-License-Identifier: MIT

//! On-device CPU kernel self-check comparing runtime-dispatched SIMD paths
//! (ARMv8.0 NEON, `FEAT_FP16`, `FEAT_DotProd`, `FEAT_I8MM`, or x86_64 AVX2)
//! against plain scalar references.

use crate::conv::{
    Conv1dParams, ConvTranspose1dParams, conv_transpose1d_f32, conv_transpose1d_f32_opt_fp16,
    conv_transpose1d_f32_plain, conv_transpose1d_out_len, conv1d_f32, conv1d_f32_opt_fp16,
    conv1d_f32_plain, conv1d_out_len,
};
use crate::kernels::{
    QuantizedMatrix, add_scaled_inplace, encoder_mha, linear_f32, linear_q8_0,
    linear_q8_0_prequant, quantize_matrix_q8_0, rms_norm_rows, silu_inplace, swiglu_split_into,
};
use crate::linear_f16_fast::{linear_f16_fast, linear_f16_fast_plain};
use crate::ops::{
    adain_1d_f32_par, adain_1d_f32_plain, snake_1d_inplace_par, snake_1d_inplace_plain,
};
use crate::pool::CpuPool;
use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS, f16_to_f32, f32_to_f16};

/// Result for a single CPU kernel self-check.
#[derive(Debug, Clone)]
pub struct CpuKernelCheck {
    pub name: &'static str,
    pub passed: bool,
    pub has_non_finite: bool,
    pub max_abs_err: f32,
    pub error: Option<String>,
}

/// Summary returned by [`run_cpu_self_check`].
#[derive(Debug, Clone)]
pub struct CpuSelfCheckReport {
    pub arch: &'static str,
    pub features: Vec<&'static str>,
    pub checks: Vec<CpuKernelCheck>,
    pub all_passed: bool,
    pub has_non_finite: bool,
}

fn msg_has_non_finite(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("non-finite") || lower.contains("nan") || lower.contains("inf")
}

fn push_kernel_pass(out: &mut Vec<CpuKernelCheck>, name: &'static str, max_abs_err: f32) {
    let nf = !max_abs_err.is_finite();
    out.push(CpuKernelCheck {
        name,
        passed: !nf,
        has_non_finite: nf,
        max_abs_err,
        error: if nf {
            Some(format!("{name} produced non-finite error {max_abs_err}"))
        } else {
            None
        },
    });
}

fn push_kernel_fail(
    out: &mut Vec<CpuKernelCheck>,
    name: &'static str,
    max_abs_err: f32,
    error: String,
) {
    let nf = !max_abs_err.is_finite() || msg_has_non_finite(&error);
    out.push(CpuKernelCheck {
        name,
        passed: false,
        has_non_finite: nf,
        max_abs_err,
        error: Some(error),
    });
}

#[cfg(target_arch = "aarch64")]
fn push_arm_group(
    out: &mut Vec<CpuKernelCheck>,
    group_name: &'static str,
    res: Result<Vec<(&'static str, f32)>, String>,
) {
    match res {
        Ok(items) => {
            for (name, err) in items {
                push_kernel_pass(out, name, err);
            }
        }
        Err(msg) => push_kernel_fail(out, group_name, f32::NAN, msg),
    }
}

fn detected_features() -> Vec<&'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        let mut feats = vec!["neon"];
        if std::arch::is_aarch64_feature_detected!("fp16") {
            feats.push("fp16");
        }
        if std::arch::is_aarch64_feature_detected!("fhm") {
            feats.push("fhm");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            feats.push("dotprod");
        }
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            feats.push("i8mm");
        }
        feats
    }
    #[cfg(target_arch = "x86_64")]
    {
        let mut feats = Vec::new();
        if is_x86_feature_detected!("avx2") {
            feats.push("avx2");
        }
        if is_x86_feature_detected!("fma") {
            feats.push("fma");
        }
        if is_x86_feature_detected!("f16c") {
            feats.push("f16c");
        }
        feats
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        Vec::new()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> Result<f32, String> {
    if a.len() != b.len() {
        return Err(format!("length mismatch: {} vs {}", a.len(), b.len()));
    }
    let mut best = 0.0f32;
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if !x.is_finite() || !y.is_finite() {
            return Err(format!("non-finite at index {i}: {x} vs {y}"));
        }
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    Ok(best)
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn check_cross_arch_ops() -> Vec<CpuKernelCheck> {
    let pool = CpuPool::new(2);
    let mut out = Vec::new();

    // 1. rms_norm_rows vs scalar f64 reference
    {
        let (rows, dim) = (17, 131);
        let x = det_vec(rows * dim, 101, 2.0);
        let w = det_vec(dim, 102, 1.5);
        let eps = 1e-6f32;
        let mut got = vec![0.0f32; rows * dim];
        rms_norm_rows(&x, &w, eps, rows, dim, &mut got);
        let mut expected = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0 / (ss / (dim as f64) + f64::from(eps)).sqrt();
            for d in 0..dim {
                expected[r * dim + d] = (f64::from(row[d]) * inv) as f32 * w[d];
            }
        }
        match max_abs_diff(&got, &expected) {
            Ok(err) if err <= 1e-5 => push_kernel_pass(&mut out, "rms_norm_rows", err),
            Ok(err) => push_kernel_fail(
                &mut out,
                "rms_norm_rows",
                err,
                format!("rms_norm_rows err={err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "rms_norm_rows", f32::NAN, msg),
        }
    }

    // 2. silu_inplace + swiglu_split_into + add_scaled_inplace
    {
        let n = 519;
        let orig = det_vec(n, 201, 6.0);
        let mut got = orig.clone();
        silu_inplace(&mut got);
        let expected: Vec<f32> = orig.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        match max_abs_diff(&got, &expected) {
            Ok(err) if err <= 1e-5 => push_kernel_pass(&mut out, "silu_inplace", err),
            Ok(err) => push_kernel_fail(
                &mut out,
                "silu_inplace",
                err,
                format!("silu_inplace err={err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "silu_inplace", f32::NAN, msg),
        }

        let up = det_vec(n, 202, 2.0);
        let mut sg = vec![0.0f32; n];
        swiglu_split_into(&orig, &up, &mut sg);
        let sg_exp: Vec<f32> = orig
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        match max_abs_diff(&sg, &sg_exp) {
            Ok(sg_err) if sg_err <= 1e-5 => push_kernel_pass(&mut out, "swiglu_split_into", sg_err),
            Ok(sg_err) => push_kernel_fail(
                &mut out,
                "swiglu_split_into",
                sg_err,
                format!("swiglu_split_into err={sg_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "swiglu_split_into", f32::NAN, msg),
        }

        let mut dst = det_vec(n, 203, 1.0);
        let mut dst_ref = dst.clone();
        let src = det_vec(n, 204, 1.0);
        add_scaled_inplace(&mut dst, &src, 0.37);
        for (d, &s) in dst_ref.iter_mut().zip(src.iter()) {
            *d += s * 0.37;
        }
        match max_abs_diff(&dst, &dst_ref) {
            Ok(ax_err) if ax_err <= 1e-5 => {
                push_kernel_pass(&mut out, "add_scaled_inplace", ax_err)
            }
            Ok(ax_err) => push_kernel_fail(
                &mut out,
                "add_scaled_inplace",
                ax_err,
                format!("add_scaled_inplace err={ax_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "add_scaled_inplace", f32::NAN, msg),
        }
    }

    // 3. encoder_mha vs plain reference
    {
        let (t_full, t_valid, n_heads, head_dim) = (25, 21, 4, 32);
        let stride = n_heads * head_dim;
        let q = det_vec(t_full * stride, 301, 0.5);
        let k = det_vec(t_full * stride, 302, 0.5);
        let v = det_vec(t_full * stride, 303, 0.5);
        let mut got = vec![99.0f32; t_full * stride];
        encoder_mha(
            &pool, &q, &k, &v, t_full, t_valid, n_heads, head_dim, &mut got,
        );
        let mut expected = vec![0.0f32; t_full * stride];
        let scale = 1.0 / (head_dim as f32).sqrt();
        for h in 0..n_heads {
            let h_off = h * head_dim;
            for qi in 0..t_valid {
                let mut scores = vec![0.0f32; t_valid];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..t_valid {
                    let mut s = 0.0f32;
                    for d in 0..head_dim {
                        s += q[qi * stride + h_off + d] * k[ki * stride + h_off + d];
                    }
                    s *= scale;
                    scores[ki] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                for s in &mut scores {
                    *s /= sum;
                }
                for ki in 0..t_valid {
                    for d in 0..head_dim {
                        expected[qi * stride + h_off + d] +=
                            scores[ki] * v[ki * stride + h_off + d];
                    }
                }
            }
        }
        match max_abs_diff(&got, &expected) {
            Ok(err) if err <= 1e-4 => push_kernel_pass(&mut out, "encoder_mha", err),
            Ok(err) => push_kernel_fail(
                &mut out,
                "encoder_mha",
                err,
                format!("encoder_mha err={err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "encoder_mha", f32::NAN, msg),
        }
    }

    // 4. snake_1d_inplace_par & adain_1d_f32_par vs plain
    {
        let (c, t) = (32, 600);
        let x0 = det_vec(c * t, 401, 2.0);
        let alpha = det_vec(c, 402, 1.5);
        let mut got = x0.clone();
        let mut exp = x0.clone();
        snake_1d_inplace_par(&pool, &mut got, &alpha, c, t);
        snake_1d_inplace_plain(&mut exp, &alpha, c, t);
        match max_abs_diff(&got, &exp) {
            Ok(s_err) if s_err <= 1e-4 => push_kernel_pass(&mut out, "snake_1d_inplace_par", s_err),
            Ok(s_err) => push_kernel_fail(
                &mut out,
                "snake_1d_inplace_par",
                s_err,
                format!("snake_1d_inplace_par err={s_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "snake_1d_inplace_par", f32::NAN, msg),
        }

        let gamma = det_vec(c, 403, 0.5);
        let beta = det_vec(c, 404, 0.5);
        let mut a_got = vec![0.0f32; c * t];
        let mut a_exp = vec![0.0f32; c * t];
        adain_1d_f32_par(&pool, &x0, &gamma, &beta, c, t, 1e-5, &mut a_got);
        adain_1d_f32_plain(&x0, &gamma, &beta, c, t, 1e-5, &mut a_exp);
        match max_abs_diff(&a_got, &a_exp) {
            Ok(a_err) if a_err <= 1e-5 => push_kernel_pass(&mut out, "adain_1d_f32_par", a_err),
            Ok(a_err) => push_kernel_fail(
                &mut out,
                "adain_1d_f32_par",
                a_err,
                format!("adain_1d_f32_par err={a_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "adain_1d_f32_par", f32::NAN, msg),
        }

        // 4b. Single-pass f32 adain_snake_1d_f32_par vs independent f64 reference,
        // parallel add/scale, and hardware f16 unpack.
        let mut fused_got = vec![0.0f32; c * t];
        crate::ops::adain_snake_1d_f32_par(
            &pool,
            &x0,
            &gamma,
            &beta,
            &alpha,
            c,
            t,
            1e-5,
            &mut fused_got,
        );
        let mut fused_ref_f64 = vec![0.0f64; c * t];
        for ch in 0..c {
            let row = &x0[ch * t..(ch + 1) * t];
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (t as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (t as f64);
            let inv = 1.0 / (var + f64::from(1e-5f32)).sqrt();
            let g = 1.0 + f64::from(gamma[ch]);
            let b = f64::from(beta[ch]);
            let a = f64::from(alpha[ch]);
            for ti in 0..t {
                let v = g * ((f64::from(row[ti]) - mean) * inv) + b;
                fused_ref_f64[ch * t + ti] = if a.abs() < 1e-12 {
                    v
                } else {
                    let s = (a * v).sin();
                    v + s * s / a
                };
            }
        }
        let mut fused_err_sq = 0.0f64;
        let mut fused_ref_sq = 0.0f64;
        let mut fused_max_abs = 0.0f64;
        let mut fused_nf = false;
        for (&gv, &rv) in fused_got.iter().zip(fused_ref_f64.iter()) {
            if !gv.is_finite() || !rv.is_finite() {
                fused_nf = true;
                break;
            }
            let d = f64::from(gv) - rv;
            if d.abs() > fused_max_abs {
                fused_max_abs = d.abs();
            }
            fused_err_sq += d * d;
            fused_ref_sq += rv * rv;
        }
        let fused_rel_l2 = if fused_ref_sq > 0.0 {
            (fused_err_sq / fused_ref_sq).sqrt()
        } else {
            fused_err_sq.sqrt()
        };
        if fused_nf {
            push_kernel_fail(
                &mut out,
                "adain_snake_1d_f32_par",
                f32::NAN,
                "adain_snake_1d_f32_par produced non-finite value".to_string(),
            );
        } else if fused_max_abs <= 1e-5 && fused_rel_l2 <= 2e-6 {
            push_kernel_pass(&mut out, "adain_snake_1d_f32_par", fused_max_abs as f32);
        } else {
            push_kernel_fail(
                &mut out,
                "adain_snake_1d_f32_par",
                fused_max_abs as f32,
                format!(
                    "adain_snake_1d_f32_par max_abs={fused_max_abs:.3e} rel_l2={fused_rel_l2:.3e}"
                ),
            );
        }

        let mut add_got = det_vec(20_003, 405, 1.0);
        let add_src = det_vec(20_003, 406, 1.0);
        let mut add_exp = add_got.clone();
        crate::ops::add_inplace_par(&pool, &mut add_got, &add_src);
        for (d, &s) in add_exp.iter_mut().zip(add_src.iter()) {
            *d += s;
        }
        match max_abs_diff(&add_got, &add_exp) {
            Ok(add_err) if add_err <= 0.0 => push_kernel_pass(&mut out, "add_inplace_par", add_err),
            Ok(add_err) => push_kernel_fail(
                &mut out,
                "add_inplace_par",
                add_err,
                format!("add_inplace_par non-bit-exact err={add_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "add_inplace_par", f32::NAN, msg),
        }

        crate::ops::scale_inplace_par(&pool, &mut add_got, 1.0f32 / 3.0);
        for d in &mut add_exp {
            *d *= 1.0f32 / 3.0;
        }
        match max_abs_diff(&add_got, &add_exp) {
            Ok(sc_err) if sc_err <= 0.0 => push_kernel_pass(&mut out, "scale_inplace_par", sc_err),
            Ok(sc_err) => push_kernel_fail(
                &mut out,
                "scale_inplace_par",
                sc_err,
                format!("scale_inplace_par non-bit-exact err={sc_err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "scale_inplace_par", f32::NAN, msg),
        }

        // 4c. bilstm_f16_weights vs bilstm_f32_plain on F16-expanded weights.
        {
            let (t_steps, d, h) = (16usize, 64usize, 32usize);
            let bx = det_vec(t_steps * d, 411, 0.5);
            let f_ih16: Vec<u16> = det_vec(4 * h * d, 412, 0.15)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let f_hh16: Vec<u16> = det_vec(4 * h * h, 413, 0.15)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let f_b = det_vec(4 * h, 414, 0.25);
            let b_ih16: Vec<u16> = det_vec(4 * h * d, 415, 0.15)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let b_hh16: Vec<u16> = det_vec(4 * h * h, 416, 0.15)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let b_b = det_vec(4 * h, 417, 0.25);

            let fwd16 = crate::lstm::LstmWeightsF16 {
                w_ih: &f_ih16,
                w_hh: &f_hh16,
                bias: &f_b,
                hidden_size: h,
                input_size: d,
            };
            let bwd16 = crate::lstm::LstmWeightsF16 {
                w_ih: &b_ih16,
                w_hh: &b_hh16,
                bias: &b_b,
                hidden_size: h,
                input_size: d,
            };
            let f_ih32: Vec<f32> = f_ih16.iter().map(|&v| f16_to_f32(v)).collect();
            let f_hh32: Vec<f32> = f_hh16.iter().map(|&v| f16_to_f32(v)).collect();
            let b_ih32: Vec<f32> = b_ih16.iter().map(|&v| f16_to_f32(v)).collect();
            let b_hh32: Vec<f32> = b_hh16.iter().map(|&v| f16_to_f32(v)).collect();
            let fwd32 = crate::lstm::LstmWeights {
                w_ih: &f_ih32,
                w_hh: &f_hh32,
                bias: &f_b,
                hidden_size: h,
                input_size: d,
            };
            let bwd32 = crate::lstm::LstmWeights {
                w_ih: &b_ih32,
                w_hh: &b_hh32,
                bias: &b_b,
                hidden_size: h,
                input_size: d,
            };

            let mut bi_got = vec![0.0f32; t_steps * 2 * h];
            let mut bi_exp = vec![0.0f32; t_steps * 2 * h];
            crate::lstm::bilstm_f16_weights(&pool, &bx, t_steps, &fwd16, &bwd16, &mut bi_got);
            crate::lstm::bilstm_f32_plain(&bx, t_steps, &fwd32, &bwd32, &mut bi_exp);
            let mut bi_max_abs = 0.0f64;
            let mut bi_err_sq = 0.0f64;
            let mut bi_ref_sq = 0.0f64;
            let mut bi_nf = false;
            for (&g, &e) in bi_got.iter().zip(bi_exp.iter()) {
                if !g.is_finite() || !e.is_finite() {
                    bi_nf = true;
                    break;
                }
                let diff = f64::from(g) - f64::from(e);
                bi_max_abs = bi_max_abs.max(diff.abs());
                bi_err_sq += diff * diff;
                bi_ref_sq += f64::from(e) * f64::from(e);
            }
            let bi_rel_l2 = if bi_ref_sq > 0.0 {
                (bi_err_sq / bi_ref_sq).sqrt()
            } else {
                bi_err_sq.sqrt()
            };
            if bi_nf {
                push_kernel_fail(
                    &mut out,
                    "bilstm_f16_weights",
                    f32::NAN,
                    "bilstm_f16_weights produced non-finite value".to_string(),
                );
            } else if bi_max_abs < 5e-5 && bi_rel_l2 < 1e-5 {
                push_kernel_pass(&mut out, "bilstm_f16_weights", bi_max_abs as f32);
            } else {
                push_kernel_fail(
                    &mut out,
                    "bilstm_f16_weights",
                    bi_max_abs as f32,
                    format!("bilstm_f16_weights max_abs={bi_max_abs:.3e} rel_l2={bi_rel_l2:.3e}"),
                );
            }
        }

        let all_h: Vec<u16> = (0u32..=65535).map(|v| v as u16).collect();
        let mut h_got = Vec::new();
        crate::ops::f16_slice_to_f32(&all_h, &mut h_got);
        let mut h_err: Option<String> = None;
        for (idx, (&bits, &got_v)) in all_h.iter().zip(h_got.iter()).enumerate() {
            let want_v = f16_to_f32(bits);
            if want_v.is_nan() {
                if !got_v.is_nan() {
                    h_err = Some(format!("f16_slice_to_f32 NaN mismatch at {idx}"));
                    break;
                }
            } else if got_v.to_bits() != want_v.to_bits() {
                h_err = Some(format!("f16_slice_to_f32 bit mismatch at 0x{bits:04x}"));
                break;
            }
        }
        match h_err {
            None => push_kernel_pass(&mut out, "f16_slice_to_f32", 0.0),
            Some(msg) => push_kernel_fail(&mut out, "f16_slice_to_f32", f32::NAN, msg),
        }
    }

    // 5. Cross-arch sanity on linear_f32, linear_f16_fast, linear_q8_0, conv1d_f32
    {
        let (m, k, n) = (9, 64, 13);
        let x = det_vec(m * k, 501, 0.5);
        let w = det_vec(n * k, 502, 0.5);
        let b = det_vec(n, 503, 0.2);
        let mut got = vec![0.0f32; m * n];
        linear_f32(&pool, &x, &w, Some(&b), m, k, n, &mut got);
        let mut exp = vec![0.0f32; m * n];
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = b[ni];
                for ki in 0..k {
                    acc += x[mi * k + ki] * w[ni * k + ki];
                }
                exp[mi * n + ni] = acc;
            }
        }
        match max_abs_diff(&got, &exp) {
            Ok(err) if err <= 2e-2 => push_kernel_pass(&mut out, "linear_f32_sanity", err),
            Ok(err) => push_kernel_fail(
                &mut out,
                "linear_f32_sanity",
                err,
                format!("linear_f32 sanity err={err}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "linear_f32_sanity", f32::NAN, msg),
        }

        let w_f16: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
        let mut got16 = vec![0.0f32; m * n];
        let mut exp16 = vec![0.0f32; m * n];
        linear_f16_fast(&pool, &x, &w_f16, Some(&b), m, k, n, &mut got16);
        linear_f16_fast_plain(&x, &w_f16, Some(&b), m, k, n, &mut exp16);
        match max_abs_diff(&got16, &exp16) {
            Ok(err16) if err16 <= 2e-2 => {
                push_kernel_pass(&mut out, "linear_f16_fast_sanity", err16)
            }
            Ok(err16) => push_kernel_fail(
                &mut out,
                "linear_f16_fast_sanity",
                err16,
                format!("linear_f16_fast sanity err={err16}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "linear_f16_fast_sanity", f32::NAN, msg),
        }

        let nb = k / Q8_0_BLOCK_ELEMS;
        let mut w_q8 = vec![0u8; n * nb * Q8_0_BLOCK_BYTES];
        for ni in 0..n {
            for blk in 0..nb {
                let base = (ni * nb + blk) * Q8_0_BLOCK_BYTES;
                let d_bits = f32_to_f16(0.02);
                w_q8[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
                for j in 0..Q8_0_BLOCK_ELEMS {
                    let qv = (((ni * 7 + blk * 13 + j * 3) % 255) as i32 - 128) as i8;
                    w_q8[base + 2 + j] = qv as u8;
                }
            }
        }
        let mut gotq = vec![0.0f32; m * n];
        linear_q8_0(&pool, &x, &w_q8, Some(&b), m, k, n, &mut gotq);
        // Scalar reference using exact dequantized Q8_0 weights vs f32 `x`
        let mut expq = vec![0.0f32; m * n];
        let row_bytes = nb * Q8_0_BLOCK_BYTES;
        for mi in 0..m {
            for ni in 0..n {
                let mut acc = b[ni];
                for blk in 0..nb {
                    let base = ni * row_bytes + blk * Q8_0_BLOCK_BYTES;
                    let dw = f16_to_f32(u16::from_le_bytes([w_q8[base], w_q8[base + 1]]));
                    let x_blk =
                        &x[mi * k + blk * Q8_0_BLOCK_ELEMS..mi * k + (blk + 1) * Q8_0_BLOCK_ELEMS];
                    let amax = x_blk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                    let dx = amax / 127.0;
                    let id = if dx != 0.0 { 1.0 / dx } else { 0.0 };
                    let mut isum = 0i32;
                    for j in 0..Q8_0_BLOCK_ELEMS {
                        let xq = (x_blk[j] * id).round_ties_even().clamp(-127.0, 127.0) as i8;
                        let wq = w_q8[base + 2 + j] as i8;
                        isum += i32::from(wq) * i32::from(xq);
                    }
                    acc += (isum as f32) * (dw * dx);
                }
                expq[mi * n + ni] = acc;
            }
        }
        match max_abs_diff(&gotq, &expq) {
            Ok(qerr) if qerr <= 1e-2 => push_kernel_pass(&mut out, "linear_q8_0_sanity", qerr),
            Ok(qerr) => push_kernel_fail(
                &mut out,
                "linear_q8_0_sanity",
                qerr,
                format!("linear_q8_0 sanity err={qerr}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "linear_q8_0_sanity", f32::NAN, msg),
        }

        let (ci, co, t_in, kw) = (16, 12, 48, 3);
        let cx = det_vec(ci * t_in, 504, 0.5);
        let cw = det_vec(co * ci * kw, 505, 0.3);
        let cb = det_vec(co, 506, 0.1);
        let params = Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let mut cgot = vec![0.0f32; co * t_in];
        let mut cexp = vec![0.0f32; co * t_in];
        conv1d_f32(
            &pool,
            &cx,
            ci,
            t_in,
            &cw,
            Some(&cb),
            co,
            kw,
            params,
            &mut cgot,
        );
        conv1d_f32_plain(&cx, ci, t_in, &cw, Some(&cb), co, kw, params, &mut cexp);
        match max_abs_diff(&cgot, &cexp) {
            Ok(cerr) if cerr <= 2e-2 => push_kernel_pass(&mut out, "conv1d_f32_sanity", cerr),
            Ok(cerr) => push_kernel_fail(
                &mut out,
                "conv1d_f32_sanity",
                cerr,
                format!("conv1d_f32 sanity err={cerr}"),
            ),
            Err(msg) => push_kernel_fail(&mut out, "conv1d_f32_sanity", f32::NAN, msg),
        }

        // 6. Streaming fast 1D convs (F(6,3) FP32/FP16, RFFT-64 k=7/11 FP32 3-mul) vs plain.
        for &(name, ci_f, co_f, t_f, k_f, dil_f, mode, tol) in &[
            (
                "fast1d_f63_fp32",
                64usize,
                64usize,
                160usize,
                3usize,
                3usize,
                crate::conv::FastConvMode::Fp32,
                1e-4f32,
            ),
            (
                "fast1d_f63_fp16",
                64,
                64,
                160,
                3,
                1,
                crate::conv::FastConvMode::Fp16,
                5e-2,
            ),
            (
                "fast1d_rfft64_k7_fp32_3mul",
                64,
                64,
                192,
                7,
                5,
                crate::conv::FastConvMode::Fp32,
                1e-4,
            ),
            (
                "fast1d_rfft64_k11_fp32_3mul",
                64,
                64,
                192,
                11,
                3,
                crate::conv::FastConvMode::Fp32,
                1e-4,
            ),
        ] {
            let fx = det_vec(ci_f * t_f, 601 + k_f as u64, 0.5);
            let fw = det_vec(co_f * ci_f * k_f, 611 + dil_f as u64, 0.25);
            let fb = det_vec(co_f, 621, 0.1);
            let fparams = Conv1dParams {
                stride: 1,
                padding: (k_f - 1) * dil_f / 2,
                dilation: dil_f,
                groups: 1,
            };
            let mut fgot = vec![0.0f32; co_f * t_f];
            let mut fexp = vec![0.0f32; co_f * t_f];
            crate::conv::conv1d_fast_1d_streaming(
                &pool,
                &fx,
                ci_f,
                t_f,
                &fw,
                Some(&fb),
                co_f,
                k_f,
                fparams,
                mode,
                &mut fgot,
            );
            conv1d_f32_plain(
                &fx,
                ci_f,
                t_f,
                &fw,
                Some(&fb),
                co_f,
                k_f,
                fparams,
                &mut fexp,
            );
            match max_abs_diff(&fgot, &fexp) {
                Ok(ferr) if ferr <= tol => push_kernel_pass(&mut out, name, ferr),
                Ok(ferr) => {
                    push_kernel_fail(&mut out, name, ferr, format!("{name} err={ferr} > {tol}"))
                }
                Err(msg) => push_kernel_fail(&mut out, name, f32::NAN, msg),
            }
        }

        // 7. Streaming FP16 fast conv checks with reused FastConvScratch.
        let mut fast_scratch = crate::conv::FastConvScratch::new();
        for &(name, ci_s, co_s, t_s, k_s, dil_s, mode_s, rel_tol) in &[
            (
                "fast1d_stream_rfft64_fp16_3m",
                64usize,
                64usize,
                192usize,
                11usize,
                5usize,
                crate::conv::FastConvMode::Fp16,
                5e-3f64,
            ),
            (
                "fast1d_stream_f63_fp16_scratch",
                64,
                64,
                160,
                3,
                1,
                crate::conv::FastConvMode::Fp16,
                5e-3,
            ),
        ] {
            let fx = det_vec(ci_s * t_s, 651 + k_s as u64, 0.5);
            let fw = det_vec(co_s * ci_s * k_s, 661 + dil_s as u64, 0.25);
            let fb = det_vec(co_s, 671, 0.1);
            let fparams = Conv1dParams {
                stride: 1,
                padding: (k_s - 1) * dil_s / 2,
                dilation: dil_s,
                groups: 1,
            };
            let mut fgot = vec![0.0f32; co_s * t_s];
            let mut fexp = vec![0.0f32; co_s * t_s];
            crate::conv::conv1d_fast_1d_streaming_with_scratch(
                &pool,
                &fx,
                ci_s,
                t_s,
                &fw,
                Some(&fb),
                co_s,
                k_s,
                fparams,
                mode_s,
                &mut fast_scratch,
                &mut fgot,
            );
            conv1d_f32_plain(
                &fx,
                ci_s,
                t_s,
                &fw,
                Some(&fb),
                co_s,
                k_s,
                fparams,
                &mut fexp,
            );
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            let mut non_finite_msg: Option<String> = None;
            for (i, (&g, &r)) in fgot.iter().zip(fexp.iter()).enumerate() {
                if !g.is_finite() || !r.is_finite() {
                    non_finite_msg = Some(format!("{name} non-finite at index {i}: {g} vs {r}"));
                    break;
                }
                let d = f64::from(g) - f64::from(r);
                err_sq += d * d;
                ref_sq += f64::from(r) * f64::from(r);
            }
            if let Some(msg) = non_finite_msg {
                push_kernel_fail(&mut out, name, f32::NAN, msg);
                continue;
            }
            let rel = if ref_sq > 0.0 {
                (err_sq / ref_sq).sqrt()
            } else {
                err_sq.sqrt()
            };
            if rel >= rel_tol {
                push_kernel_fail(
                    &mut out,
                    name,
                    rel as f32,
                    format!("{name} rel_l2={rel:.3e} >= {rel_tol:.3e}"),
                );
            } else {
                push_kernel_pass(&mut out, name, rel as f32);
            }
        }
        if fast_scratch.memory_bytes() == 0 {
            push_kernel_fail(
                &mut out,
                "fast_conv_scratch_reuse",
                0.0,
                "FastConvScratch memory_bytes was 0 after streaming runs".to_string(),
            );
        } else {
            fast_scratch.clear();
            if fast_scratch.memory_bytes() != 0 {
                push_kernel_fail(
                    &mut out,
                    "fast_conv_scratch_reuse",
                    0.0,
                    "FastConvScratch memory_bytes was non-zero after clear()".to_string(),
                );
            }
        }

        // 8. Opt-in FP16 decoder conv1d / conv_transpose1d checks vs independent f64 reference.
        for &(name, ci_d, co_d, t_d, k_d, pad_d) in &[
            (
                "conv1d_opt_fp16_post",
                128usize,
                22usize,
                96usize,
                7usize,
                3usize,
            ),
            ("conv1d_opt_fp16_asr_res", 512, 64, 48, 1, 0),
        ] {
            let dp = Conv1dParams {
                stride: 1,
                padding: pad_d,
                dilation: 1,
                groups: 1,
            };
            let t_out = conv1d_out_len(t_d, k_d, 1, pad_d, 1).expect("valid conv1d shape");
            let dx = det_vec(ci_d * t_d, 801 + k_d as u64, 0.5);
            let dw = det_vec(co_d * ci_d * k_d, 811 + ci_d as u64, 0.25);
            let db = det_vec(co_d, 821, 0.1);
            let ref_f64 = conv1d_ref_f64(&dx, ci_d, t_d, &dw, Some(&db), co_d, k_d, dp);
            let mut got = vec![0.0f32; co_d * t_out];
            conv1d_f32_opt_fp16(
                &pool,
                &dx,
                ci_d,
                t_d,
                &dw,
                Some(&db),
                co_d,
                k_d,
                dp,
                &mut got,
            );
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            let mut non_finite_msg: Option<String> = None;
            for (i, (&g, &r)) in got.iter().zip(ref_f64.iter()).enumerate() {
                if !g.is_finite() || !r.is_finite() {
                    non_finite_msg = Some(format!("{name} non-finite at index {i}: {g} vs {r}"));
                    break;
                }
                let d = f64::from(g) - r;
                err_sq += d * d;
                ref_sq += r * r;
            }
            if let Some(msg) = non_finite_msg {
                push_kernel_fail(&mut out, name, f32::NAN, msg);
                continue;
            }
            let rel = if ref_sq > 0.0 {
                (err_sq / ref_sq).sqrt()
            } else {
                err_sq.sqrt()
            };
            if rel >= 5e-3 {
                push_kernel_fail(
                    &mut out,
                    name,
                    rel as f32,
                    format!("{name} rel_l2={rel:.3e} >= 5.000e-3"),
                );
            } else {
                push_kernel_pass(&mut out, name, rel as f32);
            }
        }

        {
            let name = "conv_t1d_opt_fp16_ups1";
            let (ci_d, co_d, t_d, k_d, s_d, pad_d) =
                (256usize, 128usize, 24usize, 12usize, 6usize, 3usize);
            let dp = ConvTranspose1dParams {
                stride: s_d,
                padding: pad_d,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            };
            let t_out = conv_transpose1d_out_len(t_d, k_d, s_d, pad_d, 0, 1)
                .expect("valid conv_transpose1d shape");
            let dx = det_vec(ci_d * t_d, 851, 0.5);
            let dw = det_vec(ci_d * co_d * k_d, 861, 0.25);
            let db = det_vec(co_d, 871, 0.1);
            let ref_f64 = conv_transpose1d_ref_f64(&dx, ci_d, t_d, &dw, Some(&db), co_d, k_d, dp);
            let mut got = vec![0.0f32; co_d * t_out];
            conv_transpose1d_f32_opt_fp16(
                &pool,
                &dx,
                ci_d,
                t_d,
                &dw,
                Some(&db),
                co_d,
                k_d,
                dp,
                &mut got,
            );
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            let mut non_finite_msg: Option<String> = None;
            for (i, (&g, &r)) in got.iter().zip(ref_f64.iter()).enumerate() {
                if !g.is_finite() || !r.is_finite() {
                    non_finite_msg = Some(format!("{name} non-finite at index {i}: {g} vs {r}"));
                    break;
                }
                let d = f64::from(g) - r;
                err_sq += d * d;
                ref_sq += r * r;
            }
            if let Some(msg) = non_finite_msg {
                push_kernel_fail(&mut out, name, f32::NAN, msg);
            } else {
                let rel = if ref_sq > 0.0 {
                    (err_sq / ref_sq).sqrt()
                } else {
                    err_sq.sqrt()
                };
                if rel >= 5e-3 {
                    push_kernel_fail(
                        &mut out,
                        name,
                        rel as f32,
                        format!("{name} rel_l2={rel:.3e} >= 5.000e-3"),
                    );
                } else {
                    push_kernel_pass(&mut out, name, rel as f32);
                }
            }
        }
    }

    out
}

/// Runs all architecture-specific and cross-arch CPU kernel self-checks without aborting
/// on the first failure so callers receive every kernel result in one run.
pub fn run_cpu_self_check() -> CpuSelfCheckReport {
    let features = detected_features();
    let mut checks = Vec::new();

    #[cfg(target_arch = "aarch64")]
    {
        push_arm_group(
            &mut checks,
            "linear_float_arm",
            crate::kernels::self_check_linear_float_arm(),
        );
        push_arm_group(
            &mut checks,
            "linear_f16_arm",
            crate::linear_f16_fast::self_check_linear_f16_arm(),
        );
        push_arm_group(
            &mut checks,
            "linear_q8_arm",
            crate::kernels::self_check_linear_q8_arm(),
        );
        push_arm_group(&mut checks, "conv_arm", crate::conv::self_check_conv_arm());
    }

    checks.extend(check_cross_arch_ops());

    let all_passed = checks.iter().all(|c| c.passed);
    let has_non_finite = checks.iter().any(|c| c.has_non_finite);

    CpuSelfCheckReport {
        arch: std::env::consts::ARCH,
        features,
        checks,
        all_passed,
        has_non_finite,
    }
}

/// Per-kernel comparison against an independent FP64 reference implementation.
#[derive(Debug, Clone)]
pub struct Fp64KernelAudit {
    pub name: &'static str,
    pub old_err_fp64: f64,
    pub new_err_fp64: f64,
    pub diagnostic_only: bool,
    pub passed: bool,
}

/// Summary returned by [`run_cpu_fp64_audit`].
#[derive(Debug, Clone)]
pub struct Fp64AuditReport {
    pub arch: &'static str,
    pub features: Vec<&'static str>,
    pub checks: Vec<Fp64KernelAudit>,
    pub all_passed: bool,
}

fn max_abs_err_vs_f64(got: &[f32], want_f64: &[f64]) -> f64 {
    assert_eq!(got.len(), want_f64.len());
    let mut best = 0.0f64;
    for (&g, &w) in got.iter().zip(want_f64.iter()) {
        if !g.is_finite() || !w.is_finite() {
            return f64::INFINITY;
        }
        let d = (f64::from(g) - w).abs();
        if d > best {
            best = d;
        }
    }
    best
}

fn rmse_vs_f64(got: &[f64], want_f64: &[f64]) -> f64 {
    assert_eq!(got.len(), want_f64.len());
    if got.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for (&g, &w) in got.iter().zip(want_f64.iter()) {
        if !g.is_finite() || !w.is_finite() {
            return f64::INFINITY;
        }
        let d = g - w;
        sum_sq += d * d;
    }
    (sum_sq / got.len() as f64).sqrt()
}

fn det_gauss_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut s = 0.0f32;
        for _ in 0..4 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            s += u * 2.0 - 1.0;
        }
        out.push(s * 0.5 * scale);
    }
    out
}

fn make_q8_0_weights(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let nb = k / Q8_0_BLOCK_ELEMS;
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut w = vec![0u8; n * nb * Q8_0_BLOCK_BYTES];
    for ni in 0..n {
        for blk in 0..nb {
            let base = (ni * nb + blk) * Q8_0_BLOCK_BYTES;
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            let d_bits = f32_to_f16(0.01 + u * 0.03);
            w[base..base + 2].copy_from_slice(&d_bits.to_le_bytes());
            for j in 0..Q8_0_BLOCK_ELEMS {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let qv = (((state >> 40) % 256) as i32 - 128) as i8;
                w[base + 2 + j] = qv as u8;
            }
        }
    }
    w
}

/// Exact old-behavior scalar Q8_0 quantization (f32::round half-away-from-zero).
fn quantize_q8_0_old_round(x: &[f32], m: usize, k: usize) -> QuantizedMatrix {
    let nb = k / Q8_0_BLOCK_ELEMS;
    let mut out = QuantizedMatrix::with_capacity(m, k);
    out.resize_for(m, k);
    for r in 0..m {
        let src = &x[r * k..(r + 1) * k];
        let scales = &mut out.scales[r * nb..(r + 1) * nb];
        let qs = &mut out.qs[r * k..(r + 1) * k];
        for b in 0..nb {
            let s = &src[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
            let amax = s.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            scales[b] = d;
            for i in 0..Q8_0_BLOCK_ELEMS {
                qs[b * Q8_0_BLOCK_ELEMS + i] = (s[i] * id).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    out
}

/// Exact old-behavior scalar Q8_0 x Q8_0 matmul (f32 accumulation).
fn linear_q8_0_old_scalar(
    xq: &QuantizedMatrix,
    w_q8: &[u8],
    bias: Option<&[f32]>,
    n: usize,
    out: &mut [f32],
) {
    let m = xq.m;
    let k = xq.k;
    let nb = k / Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f32, |b| b[ni]);
            for b in 0..nb {
                let blk = &w_q8[ni * row_bytes + b * Q8_0_BLOCK_BYTES..];
                let dw = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dx = xq.scales[mi * nb + b];
                let x_qs = &xq.qs[mi * k + b * Q8_0_BLOCK_ELEMS..];
                let mut isum = 0i32;
                for i in 0..Q8_0_BLOCK_ELEMS {
                    isum += i32::from(blk[2 + i] as i8) * i32::from(x_qs[i]);
                }
                acc += (isum as f32) * (dw * dx);
            }
            out[mi * n + ni] = acc;
        }
    }
}

fn linear_q8_0_dot_ref_f64(
    xq: &QuantizedMatrix,
    w_q8: &[u8],
    bias: Option<&[f32]>,
    n: usize,
) -> Vec<f64> {
    let m = xq.m;
    let k = xq.k;
    let nb = k / Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ref_out = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f64, |b| f64::from(b[ni]));
            for b in 0..nb {
                let blk = &w_q8[ni * row_bytes + b * Q8_0_BLOCK_BYTES..];
                let dw = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let dx = f64::from(xq.scales[mi * nb + b]);
                let x_qs = &xq.qs[mi * k + b * Q8_0_BLOCK_ELEMS..];
                let mut isum = 0i32;
                for i in 0..Q8_0_BLOCK_ELEMS {
                    isum += i32::from(blk[2 + i] as i8) * i32::from(x_qs[i]);
                }
                acc += f64::from(isum) * (dw * dx);
            }
            ref_out[mi * n + ni] = acc;
        }
    }
    ref_out
}

fn linear_q8_0_dequant_ref_f64(
    x: &[f32],
    w_q8: &[u8],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let nb = k / Q8_0_BLOCK_ELEMS;
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let mut ref_out = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f64, |b| f64::from(b[ni]));
            for b in 0..nb {
                let blk = &w_q8[ni * row_bytes + b * Q8_0_BLOCK_BYTES..];
                let dw = f64::from(f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])));
                let x_base = mi * k + b * Q8_0_BLOCK_ELEMS;
                for i in 0..Q8_0_BLOCK_ELEMS {
                    let w_val = f64::from(blk[2 + i] as i8) * dw;
                    acc += f64::from(x[x_base + i]) * w_val;
                }
            }
            ref_out[mi * n + ni] = acc;
        }
    }
    ref_out
}

fn linear_f32_old_scalar(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) {
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f32, |b| b[ni]);
            for kk in 0..k {
                acc += x[mi * k + kk] * w[ni * k + kk];
            }
            out[mi * n + ni] = acc;
        }
    }
}

fn linear_f32_ref_f64(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut ref_out = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f64, |b| f64::from(b[ni]));
            for kk in 0..k {
                acc += f64::from(x[mi * k + kk]) * f64::from(w[ni * k + kk]);
            }
            ref_out[mi * n + ni] = acc;
        }
    }
    ref_out
}

fn linear_f16_ref_f64(
    x: &[f32],
    w_f16: &[u16],
    bias: Option<&[f32]>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f64> {
    let mut ref_out = vec![0.0f64; m * n];
    for mi in 0..m {
        for ni in 0..n {
            let mut acc = bias.map_or(0.0f64, |b| f64::from(b[ni]));
            for kk in 0..k {
                acc += f64::from(x[mi * k + kk]) * f64::from(f16_to_f32(w_f16[ni * k + kk]));
            }
            ref_out[mi * n + ni] = acc;
        }
    }
    ref_out
}

fn conv1d_ref_f64(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
) -> Vec<f64> {
    let t_out = conv1d_out_len(t_in, kernel, params.stride, params.padding, params.dilation)
        .expect("valid conv1d shape");
    let ic_per_g = c_in / params.groups;
    let oc_per_g = c_out / params.groups;
    let mut out = vec![0.0f64; c_out * t_out];
    for oc in 0..c_out {
        let g = oc / oc_per_g;
        let ic_base = g * ic_per_g;
        let b = bias.map_or(0.0f64, |bs| f64::from(bs[oc]));
        for to in 0..t_out {
            let mut acc = b;
            let base_t = to * params.stride;
            for ic in 0..ic_per_g {
                for ki in 0..kernel {
                    let pos = base_t + ki * params.dilation;
                    if pos >= params.padding {
                        let ti = pos - params.padding;
                        if ti < t_in {
                            let xv = f64::from(x[(ic_base + ic) * t_in + ti]);
                            let wv = f64::from(w[(oc * ic_per_g + ic) * kernel + ki]);
                            acc += xv * wv;
                        }
                    }
                }
            }
            out[oc * t_out + to] = acc;
        }
    }
    out
}

fn conv_transpose1d_ref_f64(
    x: &[f32],
    c_in: usize,
    t_in: usize,
    w: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
) -> Vec<f64> {
    let t_out = conv_transpose1d_out_len(
        t_in,
        kernel,
        params.stride,
        params.padding,
        params.output_padding,
        params.dilation,
    )
    .expect("valid conv_transpose1d shape");
    let ic_per_g = c_in / params.groups;
    let oc_per_g = c_out / params.groups;
    let mut out = vec![0.0f64; c_out * t_out];
    for oc in 0..c_out {
        let b = bias.map_or(0.0f64, |bs| f64::from(bs[oc]));
        out[oc * t_out..(oc + 1) * t_out].fill(b);
    }
    for ic in 0..c_in {
        let g = ic / ic_per_g;
        let oc_base = g * oc_per_g;
        for oc_local in 0..oc_per_g {
            let oc = oc_base + oc_local;
            for ti in 0..t_in {
                let xv = f64::from(x[ic * t_in + ti]);
                let base_pos = ti * params.stride;
                for ki in 0..kernel {
                    let pos = base_pos + ki * params.dilation;
                    if pos >= params.padding {
                        let to = pos - params.padding;
                        if to < t_out {
                            let wv = f64::from(w[(ic * oc_per_g + oc_local) * kernel + ki]);
                            out[oc * t_out + to] += xv * wv;
                        }
                    }
                }
            }
        }
    }
    out
}

fn push_audit(
    checks: &mut Vec<Fp64KernelAudit>,
    name: &'static str,
    old_err_fp64: f64,
    new_err_fp64: f64,
    extra_tol: f64,
) {
    let passed = old_err_fp64.is_finite()
        && new_err_fp64.is_finite()
        && new_err_fp64 <= old_err_fp64 * 2.0 + extra_tol;
    checks.push(Fp64KernelAudit {
        name,
        old_err_fp64,
        new_err_fp64,
        diagnostic_only: false,
        passed,
    });
}

/// Runs a comprehensive FP64 reference audit comparing every touched `siren-cpu`
/// kernel against its exact `c8da8a6` (OLD) behavior and independent FP64 ground truth.
pub fn run_cpu_fp64_audit() -> Fp64AuditReport {
    let features = detected_features();
    let pool = CpuPool::new(2);
    let mut checks = Vec::new();

    // 1. quantize_row_q8_0_ties + dequant RMSE
    {
        let nb_total = 16usize;
        let k = nb_total * Q8_0_BLOCK_ELEMS;
        let mut x = det_gauss_vec(k, 1001, 2.0);
        // Block 0: d = 1.0 (exact powers/halves, no division rounding).
        let ties_b0: &[f32] = &[
            127.0, -127.0, 0.5, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5, -2.5, -3.5, -4.5, 126.5, -126.5,
            10.5, -10.5,
        ];
        x[..ties_b0.len()].copy_from_slice(ties_b0);
        // Block 1: d = 0.5 (exact scaled ties).
        let ties_b1: &[f32] = &[
            63.5, -63.5, 0.25, 0.75, 1.25, -0.25, -0.75, -1.25, 2.25, -2.25, 3.25, -3.25,
        ];
        x[Q8_0_BLOCK_ELEMS..Q8_0_BLOCK_ELEMS + ties_b1.len()].copy_from_slice(ties_b1);

        let old_q = quantize_q8_0_old_round(&x, 1, k);
        let mut new_q = QuantizedMatrix::new();
        quantize_matrix_q8_0(&pool, &x, 1, k, &mut new_q);

        let mut old_tie_err = 0.0f64;
        let mut new_tie_err = 0.0f64;
        let mut old_deq = Vec::with_capacity(k);
        let mut new_deq = Vec::with_capacity(k);
        let x_f64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();

        for b in 0..nb_total {
            let amax = x[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            for i in 0..Q8_0_BLOCK_ELEMS {
                let idx = b * Q8_0_BLOCK_ELEMS + i;
                let ref_q = f64::from(x[idx] * id)
                    .round_ties_even()
                    .clamp(-127.0, 127.0);
                let oe = (f64::from(old_q.qs[idx]) - ref_q).abs();
                let ne = (f64::from(new_q.qs[idx]) - ref_q).abs();
                if oe > old_tie_err {
                    old_tie_err = oe;
                }
                if ne > new_tie_err {
                    new_tie_err = ne;
                }
                old_deq.push(f64::from(old_q.qs[idx]) * f64::from(old_q.scales[b]));
                new_deq.push(f64::from(new_q.qs[idx]) * f64::from(new_q.scales[b]));
            }
        }
        #[cfg(target_arch = "x86_64")]
        let has_simd_quant = is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "aarch64")]
        let has_simd_quant = true;
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let has_simd_quant = false;
        checks.push(Fp64KernelAudit {
            name: "quantize_row_q8_0_ties",
            old_err_fp64: old_tie_err,
            new_err_fp64: new_tie_err,
            diagnostic_only: false,
            passed: if has_simd_quant {
                new_tie_err == 0.0 && new_tie_err <= old_tie_err
            } else {
                new_tie_err <= old_tie_err
            },
        });
        push_audit(
            &mut checks,
            "quantize_row_q8_0_dequant_rmse",
            rmse_vs_f64(&old_deq, &x_f64),
            rmse_vs_f64(&new_deq, &x_f64),
            1e-6,
        );
    }

    // 2. linear_q8_0 (both end-to-end vs f64 dequant and exact dot vs f64 i32*dw*dx)
    let q8_shapes: &[(&'static str, &'static str, usize, usize, usize)] = &[
        (
            "linear_q8_0_vs_fp64_dequant_m1_k512_n64",
            "linear_q8_0_dot_exact_m1_k512_n64",
            1,
            512,
            64,
        ),
        (
            "linear_q8_0_vs_fp64_dequant_m15_k512_n64",
            "linear_q8_0_dot_exact_m15_k512_n64",
            15,
            512,
            64,
        ),
        (
            "linear_q8_0_vs_fp64_dequant_m125_k512_n64",
            "linear_q8_0_dot_exact_m125_k512_n64",
            125,
            512,
            64,
        ),
        (
            "linear_q8_0_vs_fp64_dequant_m64_k2048_n32",
            "linear_q8_0_dot_exact_m64_k2048_n32",
            64,
            2048,
            32,
        ),
    ];
    for (idx, &(deq_name, dot_name, m, k, n)) in q8_shapes.iter().enumerate() {
        let seed = 2000 + idx as u64 * 17;
        let x = det_vec(m * k, seed, 1.0);
        let w_q8 = make_q8_0_weights(n, k, seed + 1);
        let b = det_vec(n, seed + 2, 0.25);

        // (a) end-to-end vs exact f64 dequantized matmul
        let deq_ref = linear_q8_0_dequant_ref_f64(&x, &w_q8, Some(&b), m, k, n);
        let old_xq = quantize_q8_0_old_round(&x, m, k);
        let mut old_out = vec![0.0f32; m * n];
        linear_q8_0_old_scalar(&old_xq, &w_q8, Some(&b), n, &mut old_out);
        let mut new_out = vec![0.0f32; m * n];
        linear_q8_0(&pool, &x, &w_q8, Some(&b), m, k, n, &mut new_out);
        push_audit(
            &mut checks,
            deq_name,
            max_abs_err_vs_f64(&old_out, &deq_ref),
            max_abs_err_vs_f64(&new_out, &deq_ref),
            1e-6,
        );

        // (b) exact dot given the SAME live quantized xq
        let mut xq = QuantizedMatrix::new();
        quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
        let dot_ref = linear_q8_0_dot_ref_f64(&xq, &w_q8, Some(&b), n);
        let mut old_dot = vec![0.0f32; m * n];
        linear_q8_0_old_scalar(&xq, &w_q8, Some(&b), n, &mut old_dot);
        let mut new_dot = vec![0.0f32; m * n];
        linear_q8_0_prequant(&pool, &xq, &w_q8, Some(&b), n, &mut new_dot);
        push_audit(
            &mut checks,
            dot_name,
            max_abs_err_vs_f64(&old_dot, &dot_ref),
            max_abs_err_vs_f64(&new_dot, &dot_ref),
            1e-6,
        );
    }

    // 3. linear_f32
    let f32_shapes: &[(&'static str, usize, usize, usize)] = &[
        ("linear_f32_m1_k512_n64", 1, 512, 64),
        ("linear_f32_m16_k512_n64", 16, 512, 64),
        ("linear_f32_m64_k512_n64", 64, 512, 64),
        ("linear_f32_m125_k512_n64", 125, 512, 64),
        ("linear_f32_m69_k768_n64", 69, 768, 64),
    ];
    for (idx, &(name, m, k, n)) in f32_shapes.iter().enumerate() {
        let seed = 3000 + idx as u64 * 17;
        let x = det_vec(m * k, seed, 1.0);
        let w = det_vec(n * k, seed + 1, 1.0);
        let b = det_vec(n, seed + 2, 0.5);
        let ref_f64 = linear_f32_ref_f64(&x, &w, Some(&b), m, k, n);
        let mut old_out = vec![0.0f32; m * n];
        linear_f32_old_scalar(&x, &w, Some(&b), m, k, n, &mut old_out);
        let mut new_out = vec![0.0f32; m * n];
        linear_f32(&pool, &x, &w, Some(&b), m, k, n, &mut new_out);
        push_audit(
            &mut checks,
            name,
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );
    }

    // 4. linear_f16_fast
    let f16_shapes: &[(&'static str, usize, usize, usize)] = &[
        ("linear_f16_fast_m1_k512_n64", 1, 512, 64),
        ("linear_f16_fast_m16_k512_n64", 16, 512, 64),
        ("linear_f16_fast_m20_k512_n64", 20, 512, 64),
    ];
    for (idx, &(name, m, k, n)) in f16_shapes.iter().enumerate() {
        let seed = 4000 + idx as u64 * 17;
        let x = det_vec(m * k, seed, 1.0);
        let w_f32 = det_vec(n * k, seed + 1, 1.0);
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| f32_to_f16(v)).collect();
        let b = det_vec(n, seed + 2, 0.5);
        let ref_f64 = linear_f16_ref_f64(&x, &w_f16, Some(&b), m, k, n);
        let mut old_out = vec![0.0f32; m * n];
        linear_f16_fast_plain(&x, &w_f16, Some(&b), m, k, n, &mut old_out);
        let mut new_out = vec![0.0f32; m * n];
        linear_f16_fast(&pool, &x, &w_f16, Some(&b), m, k, n, &mut new_out);
        push_audit(
            &mut checks,
            name,
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );
    }

    // 5. conv1d_f32
    let c1d_shapes: &[(&'static str, usize, usize, usize, usize)] = &[
        ("conv1d_f32_c64_k7_d1_t64", 64, 7, 1, 64),
        ("conv1d_f32_c64_k3_d1_t96", 64, 3, 1, 96),
        ("conv1d_f32_c64_k7_d3_t96", 64, 7, 3, 96),
        ("conv1d_f32_c64_k11_d5_t128", 64, 11, 5, 128),
    ];
    for (idx, &(name, c, kw, dil, t_in)) in c1d_shapes.iter().enumerate() {
        let seed = 5000 + idx as u64 * 17;
        let pad = ((kw - 1) * dil) / 2;
        let params = Conv1dParams {
            stride: 1,
            padding: pad,
            dilation: dil,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, kw, 1, pad, dil).expect("valid t_out");
        let x = det_vec(c * t_in, seed, 1.0);
        let w = det_vec(c * c * kw, seed + 1, 0.5);
        let b = det_vec(c, seed + 2, 0.5);
        let ref_f64 = conv1d_ref_f64(&x, c, t_in, &w, Some(&b), c, kw, params);
        let mut old_out = vec![0.0f32; c * t_out];
        conv1d_f32_plain(&x, c, t_in, &w, Some(&b), c, kw, params, &mut old_out);
        let mut new_out = vec![0.0f32; c * t_out];
        conv1d_f32(
            &pool,
            &x,
            c,
            t_in,
            &w,
            Some(&b),
            c,
            kw,
            params,
            &mut new_out,
        );
        push_audit(
            &mut checks,
            name,
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );
    }

    // 6. conv_transpose1d_f32
    let ct1d_shapes: &[(&'static str, usize, usize, usize, usize, usize, usize)] = &[
        ("conv_t1d_f32_c32_k32_s16_t8", 32, 32, 32, 16, 8, 8),
        ("conv_t1d_f32_c32_k12_s6_t16", 32, 32, 12, 6, 3, 16),
        ("conv_t1d_f32_c32_k20_s10_t16", 32, 32, 20, 10, 5, 16),
    ];
    for (idx, &(name, c_in, c_out, kw, stride, pad, t_in)) in ct1d_shapes.iter().enumerate() {
        let seed = 6000 + idx as u64 * 17;
        let params = ConvTranspose1dParams {
            stride,
            padding: pad,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let t_out =
            conv_transpose1d_out_len(t_in, kw, stride, pad, 0, 1).expect("valid ct1d t_out");
        let x = det_vec(c_in * t_in, seed, 0.5);
        let w = det_vec(c_in * c_out * kw, seed + 1, 0.5);
        let b = det_vec(c_out, seed + 2, 0.5);
        let ref_f64 = conv_transpose1d_ref_f64(&x, c_in, t_in, &w, Some(&b), c_out, kw, params);
        let mut old_out = vec![0.0f32; c_out * t_out];
        conv_transpose1d_f32_plain(
            &x,
            c_in,
            t_in,
            &w,
            Some(&b),
            c_out,
            kw,
            params,
            &mut old_out,
        );
        let mut new_out = vec![0.0f32; c_out * t_out];
        conv_transpose1d_f32(
            &pool,
            &x,
            c_in,
            t_in,
            &w,
            Some(&b),
            c_out,
            kw,
            params,
            &mut new_out,
        );
        push_audit(
            &mut checks,
            name,
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );
    }

    // 7. Activations, norms, MHA, snake, adain
    {
        // rms_norm_rows
        let (rows, dim) = (17, 131);
        let x = det_vec(rows * dim, 7001, 2.0);
        let w = det_vec(dim, 7002, 1.5);
        let eps = 1e-6f32;
        let mut ref_f64 = vec![0.0f64; rows * dim];
        let mut old_out = vec![0.0f32; rows * dim];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ss64: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv64 = 1.0 / (ss64 / (dim as f64) + f64::from(eps)).sqrt();
            let mut ss32 = 0.0f32;
            for &v in row {
                ss32 += v * v;
            }
            let inv32 = 1.0f32 / (ss32 / (dim as f32) + eps).sqrt();
            for d in 0..dim {
                ref_f64[r * dim + d] = f64::from(row[d]) * inv64 * f64::from(w[d]);
                old_out[r * dim + d] = (row[d] * inv32) * w[d];
            }
        }
        let mut new_out = vec![0.0f32; rows * dim];
        rms_norm_rows(&x, &w, eps, rows, dim, &mut new_out);
        push_audit(
            &mut checks,
            "rms_norm_rows",
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );
    }
    {
        // silu_inplace, swiglu_split_into, add_scaled_inplace
        let n = 519;
        let orig = det_vec(n, 7101, 6.0);
        let ref_silu: Vec<f64> = orig
            .iter()
            .map(|&v| {
                let d = f64::from(v);
                d / (1.0 + (-d).exp())
            })
            .collect();
        let old_silu: Vec<f32> = orig.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        let mut new_silu = orig.clone();
        silu_inplace(&mut new_silu);
        push_audit(
            &mut checks,
            "silu_inplace",
            max_abs_err_vs_f64(&old_silu, &ref_silu),
            max_abs_err_vs_f64(&new_silu, &ref_silu),
            1e-5,
        );

        let up = det_vec(n, 7102, 2.0);
        let ref_sg: Vec<f64> = orig
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let gd = f64::from(g);
                (gd / (1.0 + (-gd).exp())) * f64::from(u)
            })
            .collect();
        let old_sg: Vec<f32> = orig
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let mut new_sg = vec![0.0f32; n];
        swiglu_split_into(&orig, &up, &mut new_sg);
        push_audit(
            &mut checks,
            "swiglu_split_into",
            max_abs_err_vs_f64(&old_sg, &ref_sg),
            max_abs_err_vs_f64(&new_sg, &ref_sg),
            1e-5,
        );

        let dst0 = det_vec(n, 7103, 1.0);
        let src = det_vec(n, 7104, 1.0);
        let scale = 0.37f32;
        let ref_ax: Vec<f64> = dst0
            .iter()
            .zip(src.iter())
            .map(|(&d, &s)| f64::from(d) + f64::from(s) * f64::from(scale))
            .collect();
        let old_ax: Vec<f32> = dst0
            .iter()
            .zip(src.iter())
            .map(|(&d, &s)| d + s * scale)
            .collect();
        let mut new_ax = dst0;
        add_scaled_inplace(&mut new_ax, &src, scale);
        push_audit(
            &mut checks,
            "add_scaled_inplace",
            max_abs_err_vs_f64(&old_ax, &ref_ax),
            max_abs_err_vs_f64(&new_ax, &ref_ax),
            1e-6,
        );
    }
    {
        // encoder_mha
        let (t_full, t_valid, n_heads, head_dim) = (25, 21, 4, 32);
        let stride = n_heads * head_dim;
        let q = det_vec(t_full * stride, 7201, 0.5);
        let k = det_vec(t_full * stride, 7202, 0.5);
        let v = det_vec(t_full * stride, 7203, 0.5);
        let mut new_out = vec![99.0f32; t_full * stride];
        encoder_mha(
            &pool,
            &q,
            &k,
            &v,
            t_full,
            t_valid,
            n_heads,
            head_dim,
            &mut new_out,
        );
        let mut old_out = vec![0.0f32; t_full * stride];
        let mut ref_f64 = vec![0.0f64; t_full * stride];
        let scale32 = 1.0f32 / (head_dim as f32).sqrt();
        let scale64 = 1.0f64 / (head_dim as f64).sqrt();
        for h in 0..n_heads {
            let h_off = h * head_dim;
            for qi in 0..t_valid {
                let mut scores32 = vec![0.0f32; t_valid];
                let mut scores64 = vec![0.0f64; t_valid];
                let mut mx32 = f32::NEG_INFINITY;
                let mut mx64 = f64::NEG_INFINITY;
                for ki in 0..t_valid {
                    let mut s32 = 0.0f32;
                    let mut s64 = 0.0f64;
                    for d in 0..head_dim {
                        let qv = q[qi * stride + h_off + d];
                        let kv = k[ki * stride + h_off + d];
                        s32 += qv * kv;
                        s64 += f64::from(qv) * f64::from(kv);
                    }
                    s32 *= scale32;
                    s64 *= scale64;
                    scores32[ki] = s32;
                    scores64[ki] = s64;
                    if s32 > mx32 {
                        mx32 = s32;
                    }
                    if s64 > mx64 {
                        mx64 = s64;
                    }
                }
                let mut sum32 = 0.0f32;
                let mut sum64 = 0.0f64;
                for s in &mut scores32 {
                    *s = (*s - mx32).exp();
                    sum32 += *s;
                }
                for s in &mut scores64 {
                    *s = (*s - mx64).exp();
                    sum64 += *s;
                }
                for ki in 0..t_valid {
                    let w32 = scores32[ki] / sum32;
                    let w64 = scores64[ki] / sum64;
                    for d in 0..head_dim {
                        let vv = v[ki * stride + h_off + d];
                        old_out[qi * stride + h_off + d] += w32 * vv;
                        ref_f64[qi * stride + h_off + d] += w64 * f64::from(vv);
                    }
                }
            }
        }
        push_audit(
            &mut checks,
            "encoder_mha",
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-5,
        );
    }
    {
        // snake_1d_inplace_par
        let (c, t) = (32, 600);
        let x0 = det_vec(c * t, 7301, 2.0);
        let alpha = det_vec(c, 7302, 1.5);
        let mut ref_f64 = vec![0.0f64; c * t];
        for ch in 0..c {
            let a = f64::from(alpha[ch]);
            for ti in 0..t {
                let xv = f64::from(x0[ch * t + ti]);
                ref_f64[ch * t + ti] = if a.abs() < 1e-12 {
                    xv
                } else {
                    let s = (a * xv).sin();
                    xv + s * s / a
                };
            }
        }
        let mut old_out = x0.clone();
        snake_1d_inplace_plain(&mut old_out, &alpha, c, t);
        let mut new_out = x0.clone();
        snake_1d_inplace_par(&pool, &mut new_out, &alpha, c, t);
        push_audit(
            &mut checks,
            "snake_1d_inplace_par",
            max_abs_err_vs_f64(&old_out, &ref_f64),
            max_abs_err_vs_f64(&new_out, &ref_f64),
            1e-6,
        );

        // adain_1d_f32_par
        let gamma = det_vec(c, 7303, 0.5);
        let beta = det_vec(c, 7304, 0.5);
        let eps = 1e-5f32;
        let mut ref_adain = vec![0.0f64; c * t];
        for ch in 0..c {
            let row = &x0[ch * t..(ch + 1) * t];
            let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / (t as f64);
            let var = row
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / (t as f64);
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            let g = 1.0 + f64::from(gamma[ch]);
            let b = f64::from(beta[ch]);
            for ti in 0..t {
                ref_adain[ch * t + ti] = g * ((f64::from(row[ti]) - mean) * inv) + b;
            }
        }
        let mut old_adain = vec![0.0f32; c * t];
        adain_1d_f32_plain(&x0, &gamma, &beta, c, t, eps, &mut old_adain);
        let mut new_adain = vec![0.0f32; c * t];
        adain_1d_f32_par(&pool, &x0, &gamma, &beta, c, t, eps, &mut new_adain);
        push_audit(
            &mut checks,
            "adain_1d_f32_par",
            max_abs_err_vs_f64(&old_adain, &ref_adain),
            max_abs_err_vs_f64(&new_adain, &ref_adain),
            1e-6,
        );

        // adain_snake_1d_f32_par (OLD: separate f64 adain + snake; NEW: 1-pass f32 fused)
        let mut ref_adain_snake = vec![0.0f64; c * t];
        for ch in 0..c {
            let a = f64::from(alpha[ch]);
            for ti in 0..t {
                let v = ref_adain[ch * t + ti];
                ref_adain_snake[ch * t + ti] = if a.abs() < 1e-12 {
                    v
                } else {
                    let s = (a * v).sin();
                    v + s * s / a
                };
            }
        }
        let mut old_adain_snake = old_adain.clone();
        snake_1d_inplace_plain(&mut old_adain_snake, &alpha, c, t);
        let mut new_adain_snake = vec![0.0f32; c * t];
        crate::ops::adain_snake_1d_f32_par(
            &pool,
            &x0,
            &gamma,
            &beta,
            &alpha,
            c,
            t,
            eps,
            &mut new_adain_snake,
        );
        push_audit(
            &mut checks,
            "adain_snake_1d_f32_par",
            max_abs_err_vs_f64(&old_adain_snake, &ref_adain_snake),
            max_abs_err_vs_f64(&new_adain_snake, &ref_adain_snake),
            1e-5,
        );
    }
    {
        // bilstm_f16_weights (OLD: bilstm_f32_plain on F16-expanded weights; NEW: bilstm_f16_weights)
        let (t_steps, d, h) = (16usize, 64usize, 32usize);
        let x = det_vec(t_steps * d, 7401, 0.5);
        let f_ih16: Vec<u16> = det_vec(4 * h * d, 7402, 0.15)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let f_hh16: Vec<u16> = det_vec(4 * h * h, 7403, 0.15)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let f_b = det_vec(4 * h, 7404, 0.25);
        let b_ih16: Vec<u16> = det_vec(4 * h * d, 7405, 0.15)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let b_hh16: Vec<u16> = det_vec(4 * h * h, 7406, 0.15)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let b_b = det_vec(4 * h, 7407, 0.25);

        let f_ih32: Vec<f32> = f_ih16.iter().map(|&v| f16_to_f32(v)).collect();
        let f_hh32: Vec<f32> = f_hh16.iter().map(|&v| f16_to_f32(v)).collect();
        let b_ih32: Vec<f32> = b_ih16.iter().map(|&v| f16_to_f32(v)).collect();
        let b_hh32: Vec<f32> = b_hh16.iter().map(|&v| f16_to_f32(v)).collect();

        let ref_dir = |w_ih: &[f32], w_hh: &[f32], bias: &[f32], reverse: bool, out: &mut [f64]| {
            let gates_len = 4 * h;
            let mut h_state = vec![0.0f64; h];
            let mut c_state = vec![0.0f64; h];
            let mut gates = vec![0.0f64; gates_len];
            let off = if reverse { h } else { 0 };
            for step in 0..t_steps {
                let t = if reverse { t_steps - 1 - step } else { step };
                for g in 0..gates_len {
                    let mut acc = f64::from(bias[g]);
                    for k in 0..d {
                        acc += f64::from(w_ih[g * d + k]) * f64::from(x[t * d + k]);
                    }
                    for k in 0..h {
                        acc += f64::from(w_hh[g * h + k]) * h_state[k];
                    }
                    gates[g] = acc;
                }
                for j in 0..h {
                    let gi = 1.0 / (1.0 + (-gates[j]).exp());
                    let gf = 1.0 / (1.0 + (-gates[h + j]).exp());
                    let gg = gates[2 * h + j].tanh();
                    let go = 1.0 / (1.0 + (-gates[3 * h + j]).exp());
                    let c_new = gf * c_state[j] + gi * gg;
                    let h_new = go * c_new.tanh();
                    c_state[j] = c_new;
                    h_state[j] = h_new;
                    out[t * 2 * h + off + j] = h_new;
                }
            }
        };
        let mut ref_bi = vec![0.0f64; t_steps * 2 * h];
        ref_dir(&f_ih32, &f_hh32, &f_b, false, &mut ref_bi);
        ref_dir(&b_ih32, &b_hh32, &b_b, true, &mut ref_bi);

        let fwd32 = crate::lstm::LstmWeights {
            w_ih: &f_ih32,
            w_hh: &f_hh32,
            bias: &f_b,
            hidden_size: h,
            input_size: d,
        };
        let bwd32 = crate::lstm::LstmWeights {
            w_ih: &b_ih32,
            w_hh: &b_hh32,
            bias: &b_b,
            hidden_size: h,
            input_size: d,
        };
        let fwd16 = crate::lstm::LstmWeightsF16 {
            w_ih: &f_ih16,
            w_hh: &f_hh16,
            bias: &f_b,
            hidden_size: h,
            input_size: d,
        };
        let bwd16 = crate::lstm::LstmWeightsF16 {
            w_ih: &b_ih16,
            w_hh: &b_hh16,
            bias: &b_b,
            hidden_size: h,
            input_size: d,
        };
        let mut old_bi = vec![0.0f32; t_steps * 2 * h];
        let mut new_bi = vec![0.0f32; t_steps * 2 * h];
        crate::lstm::bilstm_f32_plain(&x, t_steps, &fwd32, &bwd32, &mut old_bi);
        crate::lstm::bilstm_f16_weights(&pool, &x, t_steps, &fwd16, &bwd16, &mut new_bi);
        push_audit(
            &mut checks,
            "bilstm_f16_weights",
            max_abs_err_vs_f64(&old_bi, &ref_bi),
            max_abs_err_vs_f64(&new_bi, &ref_bi),
            1e-5,
        );
    }

    // 8. Diagnostic-only rows documenting disabled FEAT_FP16 paths vs FP64 on aarch64
    //    (old scalar and FP16 errors measured on the exact same inputs).
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("fp16") {
        // linear_f32_fp16_diag (same input inside self_check_linear_float_arm)
        if let Ok(float_res) = crate::kernels::self_check_linear_float_arm() {
            let old_e = float_res
                .iter()
                .find(|&&(n, _)| n == "fp16_diag_m16_k512_n64_old")
                .map(|&(_, e)| f64::from(e));
            let new_e = float_res
                .iter()
                .find(|&&(n, _)| n == "fp16_diag_m16_k512_n64")
                .map(|&(_, e)| f64::from(e));
            if let (Some(old_err), Some(new_err)) = (old_e, new_e) {
                checks.push(Fp64KernelAudit {
                    name: "linear_f32_fp16_diag",
                    old_err_fp64: old_err,
                    new_err_fp64: new_err,
                    diagnostic_only: true,
                    passed: true,
                });
            }
        }

        // linear_f16_fp16_diag
        {
            let (m, k, n) = (16, 512, 64);
            let x = det_vec(m * k, 8101, 1.0);
            let w_f32 = det_vec(n * k, 8102, 1.0);
            let w_f16: Vec<u16> = w_f32.iter().map(|&v| f32_to_f16(v)).collect();
            let b = det_vec(n, 8103, 0.5);
            let ref_f64 = linear_f16_ref_f64(&x, &w_f16, Some(&b), m, k, n);
            let mut old_out = vec![0.0f32; m * n];
            linear_f16_fast_plain(&x, &w_f16, Some(&b), m, k, n, &mut old_out);
            let mut diag_out = vec![0.0f32; m * n];
            crate::linear_f16_fast::diag_linear_f16_fp16(
                &x,
                &w_f16,
                Some(&b),
                m,
                k,
                n,
                &mut diag_out,
            );
            checks.push(Fp64KernelAudit {
                name: "linear_f16_fp16_diag",
                old_err_fp64: max_abs_err_vs_f64(&old_out, &ref_f64),
                new_err_fp64: max_abs_err_vs_f64(&diag_out, &ref_f64),
                diagnostic_only: true,
                passed: true,
            });
        }

        // conv1d_fp16_diag & conv_t1d_fp16_diag (same inputs inside self_check_conv_arm)
        if let Ok(conv_res) = crate::conv::self_check_conv_arm() {
            let c1d_old = conv_res
                .iter()
                .find(|&&(n, _)| n == "c1d_fp16_diag_old")
                .map(|&(_, e)| f64::from(e));
            let c1d_new = conv_res
                .iter()
                .find(|&&(n, _)| n == "c1d_fp16_diag")
                .map(|&(_, e)| f64::from(e));
            if let (Some(old_err), Some(new_err)) = (c1d_old, c1d_new) {
                checks.push(Fp64KernelAudit {
                    name: "conv1d_fp16_diag",
                    old_err_fp64: old_err,
                    new_err_fp64: new_err,
                    diagnostic_only: true,
                    passed: true,
                });
            }
            let ct1d_old = conv_res
                .iter()
                .find(|&&(n, _)| n == "ct1d_fp16_diag_old")
                .map(|&(_, e)| f64::from(e));
            let ct1d_new = conv_res
                .iter()
                .find(|&&(n, _)| n == "ct1d_fp16_diag")
                .map(|&(_, e)| f64::from(e));
            if let (Some(old_err), Some(new_err)) = (ct1d_old, ct1d_new) {
                checks.push(Fp64KernelAudit {
                    name: "conv_t1d_fp16_diag",
                    old_err_fp64: old_err,
                    new_err_fp64: new_err,
                    diagnostic_only: true,
                    passed: true,
                });
            }
        }
    }

    let all_passed = checks
        .iter()
        .filter(|c| !c.diagnostic_only)
        .all(|c| c.passed);

    Fp64AuditReport {
        arch: std::env::consts::ARCH,
        features,
        checks,
        all_passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp64_audit_passes_on_host() {
        let report = run_cpu_fp64_audit();
        for c in &report.checks {
            if !c.passed {
                eprintln!(
                    "FAIL {}: old={:.3e} new={:.3e} diag={}",
                    c.name, c.old_err_fp64, c.new_err_fp64, c.diagnostic_only
                );
            }
        }
        assert!(
            report.all_passed,
            "run_cpu_fp64_audit failed on {}",
            report.arch
        );
    }
}
