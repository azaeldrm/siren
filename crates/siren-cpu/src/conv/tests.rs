use super::*;
use crate::pool::CpuPool;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((self.0 >> 32) as u32) & 0x00ff_ffff;
        (bits as f32 / (0x00ff_ffff as f32)) * 2.0 - 1.0
    }

    fn vec(&mut self, len: usize) -> Vec<f32> {
        (0..len).map(|_| self.next_f32()).collect()
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut worst = 0usize;
    for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
            worst = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{ctx}: max_diff={max_diff} > tol={tol} at idx={worst} (got {}, want {})",
        actual[worst],
        expected[worst]
    );
}

fn check_conv1d(
    rng: &mut Lcg,
    c_in: usize,
    c_out: usize,
    t_in: usize,
    kernel: usize,
    params: Conv1dParams,
    with_bias: bool,
    tol: f32,
    tag: &str,
) {
    let t_out = conv1d_out_len(t_in, kernel, params.stride, params.padding, params.dilation)
        .expect("valid out len");
    let ic_per_g = c_in / params.groups;
    let x = rng.vec(c_in * t_in);
    let w = rng.vec(c_out * ic_per_g * kernel);
    let b = with_bias.then(|| rng.vec(c_out));

    let mut want = vec![0.0f32; c_out * t_out];
    conv1d_f32_plain(
        &x,
        c_in,
        t_in,
        &w,
        b.as_deref(),
        c_out,
        kernel,
        params,
        &mut want,
    );

    for &threads in &[1usize, 4usize] {
        let pool = CpuPool::new(threads);
        let mut got = vec![f32::NAN; c_out * t_out];
        conv1d_f32(
            &pool,
            &x,
            c_in,
            t_in,
            &w,
            b.as_deref(),
            c_out,
            kernel,
            params,
            &mut got,
        );
        assert_close(&got, &want, tol, &format!("{tag} threads={threads}"));
    }
}

fn check_conv_t1d(
    rng: &mut Lcg,
    c_in: usize,
    c_out: usize,
    t_in: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    with_bias: bool,
    tol: f32,
    tag: &str,
) {
    let t_out = conv_transpose1d_out_len(
        t_in,
        kernel,
        params.stride,
        params.padding,
        params.output_padding,
        params.dilation,
    )
    .expect("valid out len");
    let oc_per_g = c_out / params.groups;
    let x = rng.vec(c_in * t_in);
    let w = rng.vec(c_in * oc_per_g * kernel);
    let b = with_bias.then(|| rng.vec(c_out));

    let mut want = vec![0.0f32; c_out * t_out];
    conv_transpose1d_f32_plain(
        &x,
        c_in,
        t_in,
        &w,
        b.as_deref(),
        c_out,
        kernel,
        params,
        &mut want,
    );

    for &threads in &[1usize, 4usize] {
        let pool = CpuPool::new(threads);
        let mut got = vec![f32::NAN; c_out * t_out];
        conv_transpose1d_f32(
            &pool,
            &x,
            c_in,
            t_in,
            &w,
            b.as_deref(),
            c_out,
            kernel,
            params,
            &mut got,
        );
        assert_close(&got, &want, tol, &format!("{tag} threads={threads}"));
    }
}

#[test]
fn conv_out_len_formulas() {
    assert_eq!(conv1d_out_len(10, 3, 1, 1, 1), Some(10));
    assert_eq!(conv1d_out_len(10, 3, 2, 1, 1), Some(5));
    assert_eq!(conv1d_out_len(10, 3, 1, 2, 2), Some(10));
    assert_eq!(conv1d_out_len(2, 5, 1, 0, 1), None);
    assert_eq!(conv1d_out_len(10, 0, 1, 0, 1), None);
    assert_eq!(conv1d_out_len(10, 3, 0, 0, 1), None);
    assert_eq!(conv1d_out_len(10, 3, 1, 0, 0), None);

    assert_eq!(conv_transpose1d_out_len(10, 3, 2, 1, 1, 1), Some(20));
    assert_eq!(conv_transpose1d_out_len(10, 20, 10, 5, 0, 1), Some(100));
    assert_eq!(conv_transpose1d_out_len(10, 12, 6, 3, 0, 1), Some(60));
    assert_eq!(conv_transpose1d_out_len(0, 3, 1, 0, 0, 1), None);
    assert_eq!(conv_transpose1d_out_len(1, 3, 1, 10, 0, 1), None);
}

#[test]
fn conv_1d_tiny_odd_and_random_shapes() {
    let mut rng = Lcg::new(0xC047_1D01);
    for &t_in in &[1usize, 2, 3, 5, 7, 13, 31, 127] {
        for &with_bias in &[false, true] {
            check_conv1d(
                &mut rng,
                3,
                7,
                t_in,
                1,
                Conv1dParams {
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                    groups: 1,
                },
                with_bias,
                1e-4,
                &format!("k1_t{t_in}_b{with_bias}"),
            );
            check_conv1d(
                &mut rng,
                5,
                13,
                t_in,
                3,
                Conv1dParams {
                    stride: 1,
                    padding: 1,
                    dilation: 1,
                    groups: 1,
                },
                with_bias,
                1e-4,
                &format!("k3_t{t_in}_b{with_bias}"),
            );
            check_conv1d(
                &mut rng,
                4,
                8,
                t_in,
                3,
                Conv1dParams {
                    stride: 2,
                    padding: 1,
                    dilation: 1,
                    groups: 2,
                },
                with_bias,
                1e-4,
                &format!("s2_g2_t{t_in}_b{with_bias}"),
            );
        }
    }

    // Stride 3, dilations 2/3/5, padding 0/2/10, groups 1/4/depthwise.
    check_conv1d(
        &mut rng,
        12,
        18,
        65,
        5,
        Conv1dParams {
            stride: 1,
            padding: 10,
            dilation: 5,
            groups: 1,
        },
        true,
        1e-4,
        "dil5_pad10",
    );
    check_conv1d(
        &mut rng,
        9,
        15,
        40,
        4,
        Conv1dParams {
            stride: 3,
            padding: 2,
            dilation: 2,
            groups: 3,
        },
        false,
        1e-4,
        "s3_d2_g3",
    );
    check_conv1d(
        &mut rng,
        16,
        16,
        37,
        7,
        Conv1dParams {
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: 16,
        },
        true,
        1e-4,
        "depthwise_k7",
    );
    check_conv1d(
        &mut rng,
        12,
        24,
        53,
        3,
        Conv1dParams {
            stride: 1,
            padding: 3,
            dilation: 3,
            groups: 4,
        },
        true,
        1e-4,
        "d3_g4",
    );
}

#[test]
fn conv_1d_large_t() {
    let mut rng = Lcg::new(0xC047_1D02);
    check_conv1d(
        &mut rng,
        16,
        19,
        4096,
        7,
        Conv1dParams {
            stride: 1,
            padding: 9,
            dilation: 3,
            groups: 1,
        },
        true,
        1e-4,
        "large_t4096_d3",
    );
}

#[test]
fn conv_t1d_tiny_odd_and_random_shapes() {
    let mut rng = Lcg::new(0xC047_7101);
    for &t_in in &[1usize, 2, 3, 5, 7, 13, 31, 127] {
        for &with_bias in &[false, true] {
            check_conv_t1d(
                &mut rng,
                6,
                11,
                t_in,
                5,
                ConvTranspose1dParams {
                    stride: 2,
                    padding: 2,
                    output_padding: 1,
                    dilation: 1,
                    groups: 1,
                },
                with_bias,
                1e-4,
                &format!("ct_s2_t{t_in}_b{with_bias}"),
            );
            check_conv_t1d(
                &mut rng,
                8,
                8,
                t_in,
                3,
                ConvTranspose1dParams {
                    stride: 2,
                    padding: 1,
                    output_padding: 1,
                    dilation: 1,
                    groups: 8,
                },
                with_bias,
                1e-4,
                &format!("ct_dw_t{t_in}_b{with_bias}"),
            );
        }
    }

    // Groups = 2, stride = 3, dilation = 2, non-zero output_padding.
    check_conv_t1d(
        &mut rng,
        8,
        12,
        23,
        4,
        ConvTranspose1dParams {
            stride: 3,
            padding: 1,
            output_padding: 2,
            dilation: 1,
            groups: 2,
        },
        true,
        1e-4,
        "ct_g2_s3_op2",
    );
    check_conv_t1d(
        &mut rng,
        6,
        9,
        19,
        3,
        ConvTranspose1dParams {
            stride: 2,
            padding: 2,
            output_padding: 0,
            dilation: 2,
            groups: 1,
        },
        true,
        1e-4,
        "ct_d2",
    );
    // Depthwise with general params.
    check_conv_t1d(
        &mut rng,
        7,
        7,
        17,
        5,
        ConvTranspose1dParams {
            stride: 3,
            padding: 1,
            output_padding: 1,
            dilation: 2,
            groups: 7,
        },
        true,
        1e-4,
        "ct_dw_d2",
    );
}

#[test]
fn conv_tts_shapes() {
    let mut rng = Lcg::new(0xC047_7751);

    // Text encoder conv: (512->512, K=5, S=1, P=2, D=1)
    check_conv1d(
        &mut rng,
        512,
        512,
        19,
        5,
        Conv1dParams {
            stride: 1,
            padding: 2,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_512_512_k5_s1",
    );

    // Pitch/energy conv: (1->1, K=3, S=2, P=1, D=1)
    check_conv1d(
        &mut rng,
        1,
        1,
        63,
        3,
        Conv1dParams {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        true,
        1e-4,
        "shape_1_1_k3_s2",
    );

    // Encode block: (514->512, K=3, S=1, P=1, D=1)
    check_conv1d(
        &mut rng,
        514,
        512,
        17,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_514_512_k3_s1",
    );

    // Residual projection: (512->64, K=1, S=1, P=0, D=1)
    check_conv1d(
        &mut rng,
        512,
        64,
        33,
        1,
        Conv1dParams {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_512_64_k1_s1",
    );

    // Decode blocks: (1090->1024, K=3, S=1, P=1) and (1024->512, K=3, S=1, P=1)
    check_conv1d(
        &mut rng,
        1090,
        1024,
        9,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_1090_1024_k3_s1",
    );
    check_conv1d(
        &mut rng,
        1024,
        512,
        9,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_1024_512_k3_s1",
    );

    // Depthwise upsampling pool: (512->512, K=3, S=2, P=1, OP=1, groups=512)
    check_conv_t1d(
        &mut rng,
        512,
        512,
        21,
        3,
        ConvTranspose1dParams {
            stride: 2,
            padding: 1,
            output_padding: 1,
            dilation: 1,
            groups: 512,
        },
        true,
        1e-4,
        "shape_pool_512_dw",
    );

    // Noise convs: (22->256, K=12, S=6, P=3) and (22->128, K=1, S=1, P=0)
    check_conv1d(
        &mut rng,
        22,
        256,
        64,
        12,
        Conv1dParams {
            stride: 6,
            padding: 3,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_22_256_k12_s6",
    );
    check_conv1d(
        &mut rng,
        22,
        128,
        37,
        1,
        Conv1dParams {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        },
        true,
        1e-4,
        "shape_22_128_k1_s1",
    );

    // Upsampling transpose convs: (512->256, K=20, S=10, P=5) and (256->128, K=12, S=6, P=3)
    check_conv_t1d(
        &mut rng,
        512,
        256,
        21,
        20,
        ConvTranspose1dParams {
            stride: 10,
            padding: 5,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_up_512_256_k20_s10",
    );
    check_conv_t1d(
        &mut rng,
        256,
        128,
        25,
        12,
        ConvTranspose1dParams {
            stride: 6,
            padding: 3,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_up_256_128_k12_s6",
    );

    // Residual blocks: (256->256, K=3/7/11, D=1/3/5) and (128->128, K=3/7/11, D=1/3/5)
    for &c in &[256usize, 128usize] {
        for &k in &[3usize, 7, 11] {
            for &d in &[1usize, 3, 5] {
                let p = ((k - 1) * d) / 2;
                check_conv1d(
                    &mut rng,
                    c,
                    c,
                    35,
                    k,
                    Conv1dParams {
                        stride: 1,
                        padding: p,
                        dilation: d,
                        groups: 1,
                    },
                    true,
                    5e-4,
                    &format!("shape_res_c{c}_k{k}_d{d}"),
                );
            }
        }
    }

    // Output projection conv: (128->22, K=7, S=1, P=3, D=1)
    check_conv1d(
        &mut rng,
        128,
        22,
        65,
        7,
        Conv1dParams {
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: 1,
        },
        true,
        5e-4,
        "shape_128_22_k7_s1",
    );
}

#[test]
fn conv_depthwise_pool_exact_formula() {
    // Verify y[2i] = w1*x[i], y[2i+1] = w2*x[i] + w0*x[i+1] (no bias).
    let x = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let w = vec![0.25f32, 0.5, 0.75];
    let params = ConvTranspose1dParams {
        stride: 2,
        padding: 1,
        output_padding: 1,
        dilation: 1,
        groups: 1,
    };
    let t_out = conv_transpose1d_out_len(5, 3, 2, 1, 1, 1).unwrap();
    assert_eq!(t_out, 10);
    let mut want = vec![0.0f32; t_out];
    for i in 0..5 {
        want[2 * i] = w[1] * x[i];
        let next = if i + 1 < 5 { x[i + 1] } else { 0.0 };
        want[2 * i + 1] = w[2] * x[i] + w[0] * next;
    }
    let mut plain = vec![0.0f32; t_out];
    conv_transpose1d_f32_plain(&x, 1, 5, &w, None, 1, 3, params, &mut plain);
    assert_close(&plain, &want, 1e-6, "pool_plain_formula");

    let pool = CpuPool::new(2);
    let mut fast = vec![0.0f32; t_out];
    conv_transpose1d_f32(&pool, &x, 1, 5, &w, None, 1, 3, params, &mut fast);
    assert_close(&fast, &want, 1e-6, "pool_fast_formula");
}

#[test]
fn conv1d_stride_simd_and_t_outer_match_plain() {
    let mut rng = Lcg::new(0x51A7_E001);
    // Stride > 1 patch-dot path: c_out % 4 != 0, dilation == 1 and > 1, groups == 1 and > 1.
    for &(c_in, c_out, t_in, k, s, p, d, g) in &[
        (
            22usize, 11usize, 137usize, 12usize, 6usize, 3usize, 1usize, 1usize,
        ),
        (6, 9, 89, 5, 3, 2, 2, 1),
        (8, 10, 77, 7, 2, 3, 1, 2),
    ] {
        check_conv1d(
            &mut rng,
            c_in,
            c_out,
            t_in,
            k,
            Conv1dParams {
                stride: s,
                padding: p,
                dilation: d,
                groups: g,
            },
            true,
            5e-4,
            &format!("stride_simd_c{c_in}_{c_out}_k{k}_s{s}_d{d}_g{g}"),
        );
    }

    // Long-sequence t-outer path (`ic_per_g <= 128 && t_out >= 16_384`).
    let (c, t_in, k, d) = (10usize, 16_410usize, 7usize, 3usize);
    let p = (k * d - d) / 2;
    check_conv1d(
        &mut rng,
        c,
        c,
        t_in,
        k,
        Conv1dParams {
            stride: 1,
            padding: p,
            dilation: d,
            groups: 1,
        },
        true,
        5e-4,
        "t_outer_long_k7_d3",
    );
}
