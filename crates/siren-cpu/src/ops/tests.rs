use super::*;
use crate::pool::CpuPool;

fn make_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn assert_all_finite(v: &[f32], ctx: &str) {
    for (i, &x) in v.iter().enumerate() {
        assert!(x.is_finite(), "{ctx}: non-finite value {x} at {i}");
    }
}

fn assert_close(a: &[f32], b: &[f32], atol: f32, rtol: f32, ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: length mismatch");
    for i in 0..a.len() {
        let diff = (a[i] - b[i]).abs();
        let tol = atol + rtol * b[i].abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: fast={} plain={} diff={diff} tol={tol}",
            a[i],
            b[i]
        );
    }
}

#[test]
fn ops_layer_norm_and_instance_norm_fast_vs_plain() {
    let extremes = [1e6f32, -1e6, 1e-6, -1e-6, 0.0, 1e6 + 0.25, 1e6 - 0.25];
    for &dim in &[1usize, 2, 3, 7, 13, 31, 127, 4096] {
        let rows = if dim == 4096 { 2 } else { 5 };
        let mut x = make_vec(rows * dim, 0x11 + dim as u64, 3.0);
        let gamma = make_vec(dim, 0x22 + dim as u64, 1.5);
        let beta = make_vec(dim, 0x33 + dim as u64, 0.5);
        // Constant row to test zero variance.
        for d in 0..dim {
            x[d] = 42.0;
        }
        if rows >= 3 && dim >= extremes.len() {
            // Huge row with tiny variation.
            for d in 0..dim {
                x[dim + d] = 1e6 + extremes[d % extremes.len()] * 1e-6;
            }
            // Tiny row.
            for d in 0..dim {
                x[2 * dim + d] = extremes[d % extremes.len()] * 1e-6;
            }
        }

        for &eps in &[1e-5f32, 1e-12] {
            let mut out_p = vec![0.0f32; rows * dim];
            let mut out_f = vec![0.0f32; rows * dim];
            layer_norm_f32_plain(&x, Some(&gamma), Some(&beta), rows, dim, eps, &mut out_p);
            layer_norm_f32(&x, Some(&gamma), Some(&beta), rows, dim, eps, &mut out_f);
            assert_all_finite(&out_f, "layer_norm");
            assert_close(&out_f, &out_p, 1e-5, 1e-5, "layer_norm");

            let mut inp_p = x.clone();
            let mut inp_f = x.clone();
            layer_norm_inplace_plain(&mut inp_p, Some(&gamma), Some(&beta), rows, dim, eps);
            layer_norm_inplace(&mut inp_f, Some(&gamma), Some(&beta), rows, dim, eps);
            assert_all_finite(&inp_f, "layer_norm_inplace");
            assert_close(&inp_f, &inp_p, 1e-5, 1e-5, "layer_norm_inplace");

            instance_norm_1d_f32_plain(&x, rows, dim, eps, &mut out_p);
            instance_norm_1d_f32(&x, rows, dim, eps, &mut out_f);
            assert_all_finite(&out_f, "instance_norm");
            assert_close(&out_f, &out_p, 1e-5, 1e-5, "instance_norm");
        }
    }
}

#[test]
fn ops_adain_and_ada_layer_norm_fast_vs_plain() {
    for &(c, t) in &[
        (1usize, 1usize),
        (2, 3),
        (7, 13),
        (13, 31),
        (31, 127),
        (4, 4096),
    ] {
        let mut x = make_vec(c * t, 0x44 + c as u64 + t as u64, 5.0);
        if c >= 2 {
            for i in 0..t {
                x[t + i] = 1e6;
            }
        }
        let gamma_c = make_vec(c, 0x55, 2.0);
        let beta_c = make_vec(c, 0x66, 1.0);
        let mut out_p = vec![0.0f32; c * t];
        let mut out_f = vec![0.0f32; c * t];

        adain_1d_f32_plain(&x, &gamma_c, &beta_c, c, t, 1e-5, &mut out_p);
        adain_1d_f32(&x, &gamma_c, &beta_c, c, t, 1e-5, &mut out_f);
        assert_all_finite(&out_f, "adain_1d");
        assert_close(&out_f, &out_p, 1e-5, 1e-5, "adain_1d");

        let gamma_t = make_vec(t, 0x77, 2.0);
        let beta_t = make_vec(t, 0x88, 1.0);
        ada_layer_norm_f32_plain(&x, &gamma_t, &beta_t, c, t, 1e-12, &mut out_p);
        ada_layer_norm_f32(&x, &gamma_t, &beta_t, c, t, 1e-12, &mut out_f);
        assert_all_finite(&out_f, "ada_layer_norm");
        assert_close(&out_f, &out_p, 1e-5, 1e-5, "ada_layer_norm");
    }
}

#[test]
fn ops_gelu_and_leaky_relu_fast_vs_plain_and_extremes() {
    let special = [
        0.0f32, -0.0, 1e-6, -1e-6, 1e6, -1e6, 10.0, -10.0, 10.1, -10.1, 3.5, -3.5, 0.5, -0.5,
    ];
    for &n in &[1usize, 2, 3, 7, 13, 31, 127, 4096] {
        let mut x = make_vec(n, 0x99 + n as u64, 12.0);
        for (i, &v) in special.iter().enumerate() {
            if i < n {
                x[i] = v;
            }
        }

        let mut gp = x.clone();
        let mut gf = x.clone();
        gelu_tanh_inplace_plain(&mut gp);
        gelu_tanh_inplace(&mut gf);
        assert_all_finite(&gp, "gelu_plain");
        assert_all_finite(&gf, "gelu_fast");
        assert_close(&gf, &gp, 2e-5, 1e-5, "gelu");

        for &alpha in &[0.01f32, 0.1, 0.2] {
            let mut lp = x.clone();
            let mut lf = x.clone();
            leaky_relu_inplace_plain(&mut lp, alpha);
            leaky_relu_inplace(&mut lf, alpha);
            assert_all_finite(&lf, "leaky_relu");
            assert_close(&lf, &lp, 0.0, 0.0, "leaky_relu");
        }
    }
}

#[test]
fn ops_snake_1d_fast_vs_plain_and_extremes() {
    let extremes = [0.0f32, 1e-6, -1e-6, 1e6, -1e6, 1500.0, -1500.0, 2.5, -2.5];
    for &(c, t) in &[
        (1usize, 1usize),
        (2, 3),
        (7, 13),
        (13, 31),
        (31, 127),
        (4, 4096),
    ] {
        let mut x = make_vec(c * t, 0xAA + c as u64 + t as u64, 10.0);
        let copy_len = extremes.len().min(t);
        x[..copy_len].copy_from_slice(&extremes[..copy_len]);
        let mut alpha = make_vec(c, 0xBB, 3.0);
        if c >= 2 {
            alpha[0] = 0.0; // guard zero alpha
            alpha[1] = 1e-13; // guard tiny alpha
        } else {
            alpha[0] = 0.5;
        }
        let mut sp = x.clone();
        let mut sf = x.clone();
        snake_1d_inplace_plain(&mut sp, &alpha, c, t);
        snake_1d_inplace(&mut sf, &alpha, c, t);
        assert_all_finite(&sp, "snake_plain");
        assert_all_finite(&sf, "snake_fast");
        assert_close(&sf, &sp, 1e-5, 1e-5, "snake");
    }
}

#[test]
fn ops_interleave_and_resize_fast_vs_plain() {
    for &(c, t_in) in &[(1usize, 1usize), (2, 3), (7, 13), (13, 31), (4, 4096)] {
        let a = make_vec(c * t_in, 0xCC + t_in as u64, 100.0);
        let b = make_vec(c * t_in, 0xDD + t_in as u64, 100.0);

        let mut ip = vec![0.0f32; c * 2 * t_in];
        let mut if_ = vec![0.0f32; c * 2 * t_in];
        interleave_1d_plain(&a, &b, c, t_in, &mut ip);
        interleave_1d(&a, &b, c, t_in, &mut if_);
        assert_close(&if_, &ip, 0.0, 0.0, "interleave_1d");

        for &scale in &[1usize, 2, 3, 5] {
            let mut np = vec![0.0f32; c * t_in * scale];
            let mut nf = vec![0.0f32; c * t_in * scale];
            resize_nearest_1d_plain(&a, c, t_in, scale, &mut np);
            resize_nearest_1d(&a, c, t_in, scale, &mut nf);
            assert_close(&nf, &np, 0.0, 0.0, "resize_nearest_1d");
        }

        for &t_out in &[1usize, t_in, 2 * t_in, t_in + 7, (t_in * 3).max(1)] {
            for &align in &[false, true] {
                let mut lp = vec![0.0f32; c * t_out];
                let mut lf = vec![0.0f32; c * t_out];
                resize_linear_1d_plain(&a, c, t_in, t_out, align, &mut lp);
                resize_linear_1d(&a, c, t_in, t_out, align, &mut lf);
                assert_all_finite(&lf, "resize_linear_1d");
                assert_close(&lf, &lp, 1e-5, 1e-5, "resize_linear_1d");
            }
        }
    }
}

#[test]
fn ops_reflect_pad_1d_fast_vs_plain_including_tiny_and_large_pad() {
    for &(c, t_in, pl, pr) in &[
        (1usize, 1usize, 0usize, 0usize),
        (2, 1, 5, 7),
        (3, 2, 5, 9),
        (5, 7, 3, 3),
        (7, 13, 13, 20),
        (13, 31, 10, 15),
        (4, 4096, 10, 10),
    ] {
        let x = make_vec(c * t_in, 0xEE + t_in as u64 + pl as u64, 1e6);
        let t_out = pl + t_in + pr;
        let mut rp = vec![0.0f32; c * t_out];
        let mut rf = vec![0.0f32; c * t_out];
        reflect_pad_1d_plain(&x, c, t_in, pl, pr, &mut rp);
        reflect_pad_1d(&x, c, t_in, pl, pr, &mut rf);
        assert_all_finite(&rf, "reflect_pad_1d");
        assert_close(&rf, &rp, 0.0, 0.0, "reflect_pad_1d");
    }
}

#[test]
fn ops_extreme_values_no_nan_or_inf() {
    let mut v = vec![1e6f32, -1e6, 1e-6, -1e-6, 0.0, -0.0, 1e6, -1e6];
    let mut out = vec![0.0f32; v.len()];
    let g = vec![1.0f32; v.len()];
    let b = vec![0.0f32; v.len()];
    layer_norm_f32(&v, Some(&g), Some(&b), 1, v.len(), 1e-12, &mut out);
    assert_all_finite(&out, "ln_extreme");
    gelu_tanh_inplace(&mut v);
    assert_all_finite(&v, "gelu_extreme");
    let mut s = vec![1e6f32, -1e6, 1e-6, -1e-6, 0.0];
    let s_len = s.len();
    snake_1d_inplace(&mut s, &[1.0], 1, s_len);
    assert_all_finite(&s, "snake_extreme");
}

#[test]
fn ops_par_adain_and_snake_match_plain() {
    let (c, t) = (32usize, 4096usize);
    let x = make_vec(c * t, 0x1234, 8.0);
    let gamma = make_vec(c, 0x5678, 2.0);
    let beta = make_vec(c, 0x9ABC, 1.0);
    let mut alpha = make_vec(c, 0xDEF0, 3.0);
    alpha[0] = 0.0;
    alpha[5] = 1e-13;

    let mut adain_p = vec![0.0f32; c * t];
    adain_1d_f32_plain(&x, &gamma, &beta, c, t, 1e-5, &mut adain_p);
    let mut snake_p = x.clone();
    snake_1d_inplace_plain(&mut snake_p, &alpha, c, t);

    for &threads in &[1usize, 2, 4] {
        let pool = CpuPool::new(threads);
        let mut adain_f = vec![0.0f32; c * t];
        adain_1d_f32_par(&pool, &x, &gamma, &beta, c, t, 1e-5, &mut adain_f);
        assert_close(&adain_f, &adain_p, 1e-5, 1e-5, "adain_1d_par");

        let mut snake_f = x.clone();
        snake_1d_inplace_par(&pool, &mut snake_f, &alpha, c, t);
        assert_close(&snake_f, &snake_p, 1e-5, 1e-5, "snake_1d_par");
    }
}
