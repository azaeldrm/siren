// SPDX-License-Identifier: MIT

//! GPU compute kernel accuracy and allocation-cap tests against `siren-cpu` references.

use siren_cpu::conv::{
    Conv1dParams, ConvTranspose1dParams, conv_transpose1d_f32, conv_transpose1d_out_len,
    conv1d_f32, conv1d_out_len,
};
use siren_cpu::kernels::{encoder_mha, linear_f32};
use siren_cpu::ops::{
    adain_1d_f32_par, gelu_tanh_inplace, layer_norm_f32, leaky_relu_inplace, snake_1d_inplace_par,
};
use siren_cpu::pool::CpuPool;
use siren_vulkan::bench::{pack_conv1d_direct_f16, pack_convt1d_direct_f16, pack_gemm_v2_f16};
use siren_vulkan::{
    Adain1dArgs, AdainMode, Conv1dGemmArgs, ConvT1dGemmArgs, Elem1dArgs, ElemOp, GEMM_FLAG_ADD_Y,
    GEMM_FLAG_BIAS, GEMM_FLAG_GELU_TANH, GemmArgs, LN_FLAG_ADD_RES, LN_FLAG_BIAS,
    LN_FLAG_LEAKY_RELU, LN_FLAG_WEIGHT, LayerNormArgs, MAX_GPU_BUFFER_BYTES,
    SPV_CONV1D_DIRECT_SSBO, SPV_CONV1D_DIRECT_TEXEL, SPV_CONVT1D_DIRECT_SSBO, SPV_GEMM_F16_V2_SSBO,
    SPV_GEMM_F16_V2_TEXEL, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VkBindingKind, VkComputePipelines, VkConfig, VkContext, VkDescriptorBinding, VkOpMeta,
    VkPipelineSpec, WeightSlabBuilder, pack_f16_pair, probe_gpu,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        let u = (bits as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let mut best = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        assert!(x.is_finite(), "non-finite GPU value: {x}");
        assert!(y.is_finite(), "non-finite CPU value: {y}");
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}

fn pearson_r(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let n = a.len() as f64;
    let mean_a = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mean_b = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let da = x as f64 - mean_a;
        let db = y as f64 - mean_b;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    let denom = (da2 * db2).sqrt();
    if denom == 0.0 { 1.0 } else { num / denom }
}

use std::sync::{Mutex, MutexGuard, OnceLock};

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Keeps one idle `VkContext` alive for the lifetime of the test binary so the desktop
/// NVIDIA Vulkan ICD (`libGLX_nvidia.so.0`) is not repeatedly loaded/unloaded across
/// tests (which exhausts glibc static TLS slots after ~9 `VkInstance` lifecycles).
fn gpu_available() -> bool {
    static ICD_PIN: OnceLock<Option<VkContext>> = OnceLock::new();
    if cfg!(all(not(target_os = "android"), target_os = "linux")) {
        return ICD_PIN
            .get_or_init(|| {
                if !probe_gpu() {
                    return None;
                }
                VkContext::new(VkConfig::default()).ok()
            })
            .is_some();
    }
    probe_gpu()
}

fn open_test_ctx() -> Option<(MutexGuard<'static, ()>, VkContext, VkComputePipelines)> {
    let guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !gpu_available() {
        return None;
    }
    let ctx = VkContext::new(VkConfig::default()).expect("VkContext::new");
    let pipes = VkComputePipelines::new(&ctx).expect("VkComputePipelines::new");
    Some((guard, ctx, pipes))
}

#[test]
fn gpu_kernels_gemm_f32_and_f16_shapes() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (gemm)");
        return;
    };
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(1);

    let cases: &[(usize, usize, usize, bool, bool, &str)] = &[
        (64, 128, 768, false, false, "64x128x768"),
        (64, 768, 768, false, false, "64x768x768"),
        (64, 768, 2048, true, false, "64x768x2048_gelu"),
        (64, 2048, 768, false, true, "64x2048x768_add_y"),
        (32, 514, 128, false, false, "32x514x128_pad"),
    ];

    for &(m, k, n, gelu, add_y, label) in cases {
        let x = rng.vec(m * k, 1.0);
        let w_scale = 1.0 / (k as f32).sqrt();
        let w = rng.vec(n * k, w_scale);
        let bias = rng.vec(n, 0.25);
        let y_init = if add_y {
            rng.vec(m * n, 0.5)
        } else {
            vec![0.0; m * n]
        };

        let mut cpu_out = vec![0.0f32; m * n];
        linear_f32(&pool, &x, &w, Some(&bias), m, k, n, &mut cpu_out);
        if gelu {
            gelu_tanh_inplace(&mut cpu_out);
        }
        if add_y {
            for (o, &yi) in cpu_out.iter_mut().zip(y_init.iter()) {
                *o += yi;
            }
        }

        let mut builder = WeightSlabBuilder::new();
        let w_ref = builder.push_linear_f16(&w, n, k).expect("push_linear_f16");
        let b_ref = builder.push_f32(&bias).expect("push_f32");
        let slab = builder.upload(&ctx).expect("slab upload");

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let tmp_ct = ctx
            .alloc_device_buffer((m * k * 4).max(16))
            .expect("alloc tmp_ct");
        let x_pad = ctx
            .alloc_device_buffer((m * w_ref.k_pad as usize * 4).max(16))
            .expect("alloc x_pad");

        let mut flags = GEMM_FLAG_BIAS;
        if gelu {
            flags |= GEMM_FLAG_GELU_TANH;
        }
        if add_y {
            flags |= GEMM_FLAG_ADD_Y;
        }

        let modes: Vec<bool> = if ctx.info.has_fp16_compute {
            vec![false, true]
        } else {
            vec![false]
        };

        for use_fp16 in modes {
            let y_buf = ctx.upload_f32(&y_init).expect("upload y_init");
            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            if w_ref.k_orig == w_ref.k_pad {
                pipes
                    .record_gemm(
                        &mut batch,
                        &slab.w_buf,
                        &x_buf,
                        &slab.p_buf,
                        &y_buf,
                        GemmArgs {
                            m: m as u32,
                            n: n as u32,
                            k_pad: w_ref.k_pad,
                            w_row_u4: w_ref.w_row_u4,
                            w_u4_off: w_ref.w_u4_off,
                            x_v4_off: 0,
                            y_f32_off: 0,
                            b_f32_off: b_ref.f32_off,
                            flags,
                            use_fp16,
                        },
                    )
                    .expect("record_gemm");
            } else {
                pipes
                    .record_linear_padded(
                        &mut batch,
                        &slab.w_buf,
                        &x_buf,
                        &tmp_ct,
                        &x_pad,
                        &slab.p_buf,
                        &y_buf,
                        m as u32,
                        w_ref,
                        b_ref.f32_off,
                        flags,
                        use_fp16,
                    )
                    .expect("record_linear_padded");
            }
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");

            let gpu_out = ctx.download_f32(&y_buf, m * n).expect("download y");
            ctx.free_buffer(y_buf);

            let diff = max_abs_diff(&gpu_out, &cpu_out);
            let r = pearson_r(&gpu_out, &cpu_out);
            if use_fp16 {
                assert!(
                    diff < 5e-2 && r > 0.9999,
                    "GEMM F16 {label}: max_abs={diff} r={r}"
                );
            } else {
                assert!(diff < 1e-3, "GEMM F32 {label}: max_abs={diff} r={r}");
            }
        }

        ctx.free_buffer(x_pad);
        ctx.free_buffer(tmp_ct);
        ctx.free_buffer(x_buf);
        slab.free(&ctx);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_conv1d_all_shapes_and_chunked_large_t() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (conv1d)");
        return;
    };
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(2);

    struct Case {
        c_in: usize,
        c_out: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dil: usize,
        t_in: usize,
        col_cap_bytes: usize,
        label: &'static str,
    }

    let cases = [
        Case {
            c_in: 512,
            c_out: 512,
            k: 5,
            stride: 1,
            pad: 2,
            dil: 1,
            t_in: 48,
            col_cap_bytes: 28 * 1024 * 1024,
            label: "512->512 k5 p2 t48",
        },
        Case {
            c_in: 514,
            c_out: 1024,
            k: 3,
            stride: 1,
            pad: 1,
            dil: 1,
            t_in: 32,
            col_cap_bytes: 28 * 1024 * 1024,
            label: "514->1024 k3 p1 t32",
        },
        Case {
            c_in: 1090,
            c_out: 512,
            k: 3,
            stride: 1,
            pad: 1,
            dil: 1,
            t_in: 32,
            col_cap_bytes: 28 * 1024 * 1024,
            label: "1090->512 k3 p1 t32",
        },
        Case {
            c_in: 1,
            c_out: 1,
            k: 3,
            stride: 2,
            pad: 1,
            dil: 1,
            t_in: 64,
            col_cap_bytes: 1024 * 1024,
            label: "1->1 k3 s2 p1 t64",
        },
        Case {
            c_in: 22,
            c_out: 256,
            k: 12,
            stride: 6,
            pad: 3,
            dil: 1,
            t_in: 601,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "22->256 k12 s6 p3 t601",
        },
        Case {
            c_in: 22,
            c_out: 128,
            k: 1,
            stride: 1,
            pad: 0,
            dil: 1,
            t_in: 601,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "22->128 k1 s1 p0 t601",
        },
        Case {
            c_in: 256,
            c_out: 256,
            k: 3,
            stride: 1,
            pad: 1,
            dil: 1,
            t_in: 128,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "256->256 k3 dil1 t128",
        },
        Case {
            c_in: 256,
            c_out: 256,
            k: 7,
            stride: 1,
            pad: 9,
            dil: 3,
            t_in: 128,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "256->256 k7 dil3 t128",
        },
        Case {
            c_in: 256,
            c_out: 256,
            k: 11,
            stride: 1,
            pad: 25,
            dil: 5,
            t_in: 128,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "256->256 k11 dil5 t128",
        },
        Case {
            c_in: 128,
            c_out: 128,
            k: 11,
            stride: 1,
            pad: 25,
            dil: 5,
            t_in: 6001,
            col_cap_bytes: 8 * 1024 * 1024,
            label: "128->128 k11 dil5 t6001 chunked",
        },
        Case {
            c_in: 128,
            c_out: 22,
            k: 7,
            stride: 1,
            pad: 3,
            dil: 1,
            t_in: 256,
            col_cap_bytes: 4 * 1024 * 1024,
            label: "128->22 k7 p3 t256",
        },
    ];

    for c in &cases {
        let t_out = conv1d_out_len(c.t_in, c.k, c.stride, c.pad, c.dil).expect("t_out");
        let x = rng.vec(c.c_in * c.t_in, 1.0);
        let w_scale = 1.0 / ((c.c_in * c.k) as f32).sqrt();
        let w = rng.vec(c.c_out * c.c_in * c.k, w_scale);
        let bias = rng.vec(c.c_out, 0.2);

        let mut cpu_out = vec![0.0f32; c.c_out * t_out];
        conv1d_f32(
            &pool,
            &x,
            c.c_in,
            c.t_in,
            &w,
            Some(&bias),
            c.c_out,
            c.k,
            Conv1dParams {
                stride: c.stride,
                padding: c.pad,
                dilation: c.dil,
                groups: 1,
            },
            &mut cpu_out,
        );

        let mut builder = WeightSlabBuilder::new();
        let w_ref = builder
            .push_conv1d_f16(&w, c.c_out, c.c_in, c.k)
            .expect("push_conv1d_f16");
        let b_ref = builder.push_f32(&bias).expect("push_f32");
        let slab = builder.upload(&ctx).expect("slab upload");

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let y_buf = ctx
            .alloc_device_buffer(c.c_out * t_out * 4)
            .expect("alloc y_ct");

        let k_pad_bytes = (w_ref.k_pad as usize) * 4;
        let max_rows = (c.col_cap_bytes / k_pad_bytes).max(1).min(t_out);
        let im2col_buf = ctx
            .alloc_device_buffer(max_rows * k_pad_bytes)
            .expect("alloc im2col_buf");
        let y_chunk_bytes = (max_rows * c.c_out * 4).min(28 * 1024 * 1024);
        let y_chunk_buf = ctx
            .alloc_device_buffer(y_chunk_bytes.max(c.c_out * 4))
            .expect("alloc y_chunk_buf");

        let modes: Vec<bool> = if ctx.info.has_fp16_compute {
            vec![false, true]
        } else {
            vec![false]
        };

        for use_fp16 in modes {
            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            pipes
                .record_conv1d_via_gemm(
                    &mut batch,
                    &slab.w_buf,
                    &x_buf,
                    &im2col_buf,
                    &y_chunk_buf,
                    &slab.p_buf,
                    &y_buf,
                    Conv1dGemmArgs {
                        c_in: c.c_in as u32,
                        t_in: c.t_in as u32,
                        c_out: c.c_out as u32,
                        t_out: t_out as u32,
                        kernel: c.k as u32,
                        stride: c.stride as u32,
                        padding: c.pad as u32,
                        dilation: c.dil as u32,
                        w_ref,
                        b_f32_off: Some(b_ref.f32_off),
                        use_fp16,
                    },
                )
                .expect("record_conv1d_via_gemm");
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");

            let gpu_out = ctx.download_f32(&y_buf, c.c_out * t_out).expect("download");
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            let r = pearson_r(&gpu_out, &cpu_out);
            if use_fp16 {
                assert!(r > 0.9995, "Conv1d F16 {}: max_abs={diff} r={r}", c.label);
            } else {
                assert!(diff < 2e-3, "Conv1d F32 {}: max_abs={diff} r={r}", c.label);
            }
        }

        ctx.free_buffer(y_chunk_buf);
        ctx.free_buffer(im2col_buf);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(x_buf);
        slab.free(&ctx);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_conv_transpose1d_upsample_and_depthwise() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (conv_transpose1d)");
        return;
    };
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(3);

    // Upsampling ConvTranspose1d via chunked GEMM + OLA.
    let ups_cases: &[(usize, usize, usize, usize, usize, usize, usize, &str)] = &[
        (
            512,
            256,
            20,
            10,
            5,
            32,
            2 * 1024 * 1024,
            "512->256 k20 s10 p5 t32",
        ),
        (
            256,
            128,
            12,
            6,
            3,
            320,
            512 * 1024,
            "256->128 k12 s6 p3 t320 chunked",
        ),
    ];

    for &(c_in, c_out, k, stride, pad, t_in, col_cap_bytes, label) in ups_cases {
        let t_out = conv_transpose1d_out_len(t_in, k, stride, pad, 0, 1).expect("t_out");
        let x = rng.vec(c_in * t_in, 1.0);
        let w_scale = 1.0 / (c_in as f32).sqrt();
        let w = rng.vec(c_in * c_out * k, w_scale);
        let bias = rng.vec(c_out, 0.2);

        let mut cpu_out = vec![0.0f32; c_out * t_out];
        conv_transpose1d_f32(
            &pool,
            &x,
            c_in,
            t_in,
            &w,
            Some(&bias),
            c_out,
            k,
            ConvTranspose1dParams {
                stride,
                padding: pad,
                output_padding: 0,
                dilation: 1,
                groups: 1,
            },
            &mut cpu_out,
        );

        let mut builder = WeightSlabBuilder::new();
        let w_ref = builder
            .push_conv_transpose1d_f16(&w, c_in, c_out, k)
            .expect("push_conv_transpose1d_f16");
        let b_ref = builder.push_f32(&bias).expect("push_f32");
        let slab = builder.upload(&ctx).expect("slab upload");

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let y_buf = ctx.alloc_device_buffer(c_out * t_out * 4).expect("alloc y");
        let col_row_bytes = c_out * k * 4;
        let max_rows = (col_cap_bytes / col_row_bytes).max(1).min(t_in);
        let x_pad_buf = ctx
            .alloc_device_buffer(max_rows * w_ref.k_pad as usize * 4)
            .expect("alloc x_pad_buf");
        let col_buf = ctx
            .alloc_device_buffer(max_rows * col_row_bytes)
            .expect("alloc col_buf");

        let modes: Vec<bool> = if ctx.info.has_fp16_compute {
            vec![false, true]
        } else {
            vec![false]
        };

        for use_fp16 in modes {
            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            pipes
                .record_conv_transpose1d_via_gemm(
                    &mut batch,
                    &slab.w_buf,
                    &x_buf,
                    &x_pad_buf,
                    &col_buf,
                    &slab.p_buf,
                    &y_buf,
                    ConvT1dGemmArgs {
                        c_in: c_in as u32,
                        t_in: t_in as u32,
                        c_out: c_out as u32,
                        t_out: t_out as u32,
                        kernel: k as u32,
                        stride: stride as u32,
                        padding: pad as u32,
                        w_ref,
                        b_f32_off: Some(b_ref.f32_off),
                        use_fp16,
                    },
                )
                .expect("record_conv_transpose1d_via_gemm");
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");

            let gpu_out = ctx.download_f32(&y_buf, c_out * t_out).expect("download");
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            let r = pearson_r(&gpu_out, &cpu_out);
            if use_fp16 {
                assert!(r > 0.9998, "ConvT1d F16 {label}: max_abs={diff} r={r}");
            } else {
                assert!(diff < 2e-3, "ConvT1d F32 {label}: max_abs={diff} r={r}");
            }
        }

        ctx.free_buffer(col_buf);
        ctx.free_buffer(x_pad_buf);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(x_buf);
        slab.free(&ctx);
    }

    // Depthwise ConvTranspose1d k=3, stride=2, padding=1, output_padding=1.
    for &(c, t_in) in &[(512usize, 32usize), (1024usize, 16usize)] {
        let t_out = conv_transpose1d_out_len(t_in, 3, 2, 1, 1, 1).expect("dw t_out");
        assert_eq!(t_out, 2 * t_in);
        let x = rng.vec(c * t_in, 1.0);
        let w = rng.vec(c * 3, 0.5);
        let bias = rng.vec(c, 0.25);

        let mut cpu_out = vec![0.0f32; c * t_out];
        conv_transpose1d_f32(
            &pool,
            &x,
            c,
            t_in,
            &w,
            Some(&bias),
            c,
            3,
            ConvTranspose1dParams {
                stride: 2,
                padding: 1,
                output_padding: 1,
                dilation: 1,
                groups: c,
            },
            &mut cpu_out,
        );

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let w_buf = ctx.upload_f32(&w).expect("upload w");
        let b_buf = ctx.upload_f32(&bias).expect("upload b");
        let y_buf = ctx.alloc_device_buffer(c * t_out * 4).expect("alloc y");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_dw_convt1d_k3_s2(
                &mut batch,
                &x_buf,
                &w_buf,
                &b_buf,
                &y_buf,
                c as u32,
                t_in as u32,
                0,
                Some(0),
            )
            .expect("record_dw_convt1d_k3_s2");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");

        let gpu_out = ctx.download_f32(&y_buf, c * t_out).expect("download");
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(diff < 1e-5, "DW ConvT1d c={c} t={t_in}: max_abs={diff}");

        ctx.free_buffer(y_buf);
        ctx.free_buffer(b_buf);
        ctx.free_buffer(w_buf);
        ctx.free_buffer(x_buf);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_bidir_mha_layernorm_adain_and_elem() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (misc kernels)");
        return;
    };
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(4);

    // 1. Bidirectional MHA.
    for &t_len in &[17usize, 96usize] {
        let n_heads = 12usize;
        let head_dim = 64usize;
        let total = t_len * n_heads * head_dim;
        let q = rng.vec(total, 0.5);
        let k = rng.vec(total, 0.5);
        let v = rng.vec(total, 0.5);
        let mut cpu_out = vec![0.0f32; total];
        encoder_mha(
            &pool,
            &q,
            &k,
            &v,
            t_len,
            t_len,
            n_heads,
            head_dim,
            &mut cpu_out,
        );

        let q_buf = ctx.upload_f32(&q).expect("upload q");
        let k_buf = ctx.upload_f32(&k).expect("upload k");
        let v_buf = ctx.upload_f32(&v).expect("upload v");
        let o_buf = ctx.alloc_device_buffer(total * 4).expect("alloc o");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_bidir_attn(
                &mut batch,
                &q_buf,
                &k_buf,
                &v_buf,
                &o_buf,
                t_len as u32,
                n_heads as u32,
                head_dim as u32,
            )
            .expect("record_bidir_attn");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");

        let gpu_out = ctx.download_f32(&o_buf, total).expect("download o");
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(diff < 1e-4, "bidir_attn T={t_len}: max_abs={diff}");

        ctx.free_buffer(o_buf);
        ctx.free_buffer(v_buf);
        ctx.free_buffer(k_buf);
        ctx.free_buffer(q_buf);
    }

    // 2. LayerNorm (plain, +residual, +LeakyReLU(0.2)).
    for &(rows, cols) in &[(48usize, 768usize), (48usize, 512usize)] {
        let total = rows * cols;
        let x = rng.vec(total, 1.5);
        let res = rng.vec(total, 1.0);
        let gamma = rng.vec(cols, 1.0);
        let beta = rng.vec(cols, 0.5);
        let eps = 1e-5f32;
        let alpha = 0.2f32;

        let mut wb = Vec::with_capacity(cols * 2);
        wb.extend_from_slice(&gamma);
        wb.extend_from_slice(&beta);

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let res_buf = ctx.upload_f32(&res).expect("upload res");
        let wb_buf = ctx.upload_f32(&wb).expect("upload wb");
        let y_buf = ctx.alloc_device_buffer(total * 4).expect("alloc y");

        for &(add_res, leaky, tag) in &[
            (false, false, "plain"),
            (true, false, "add_res"),
            (true, true, "add_res_leaky"),
        ] {
            let mut x_eff = x.clone();
            if add_res {
                for (xv, &rv) in x_eff.iter_mut().zip(res.iter()) {
                    *xv += rv;
                }
            }
            let mut cpu_out = vec![0.0f32; total];
            layer_norm_f32(
                &x_eff,
                Some(&gamma),
                Some(&beta),
                rows,
                cols,
                eps,
                &mut cpu_out,
            );
            if leaky {
                leaky_relu_inplace(&mut cpu_out, alpha);
            }

            let mut flags = LN_FLAG_WEIGHT | LN_FLAG_BIAS;
            if add_res {
                flags |= LN_FLAG_ADD_RES;
            }
            if leaky {
                flags |= LN_FLAG_LEAKY_RELU;
            }

            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            pipes
                .record_layernorm(
                    &mut batch,
                    &x_buf,
                    &res_buf,
                    &wb_buf,
                    &y_buf,
                    LayerNormArgs {
                        rows: rows as u32,
                        cols: cols as u32,
                        w_f32_off: 0,
                        b_f32_off: cols as u32,
                        flags,
                        eps,
                        alpha,
                    },
                )
                .expect("record_layernorm");
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");

            let gpu_out = ctx.download_f32(&y_buf, total).expect("download y");
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            assert!(
                diff < 1e-4,
                "layernorm ({rows},{cols}) {tag}: max_abs={diff}"
            );
        }

        ctx.free_buffer(y_buf);
        ctx.free_buffer(wb_buf);
        ctx.free_buffer(res_buf);
        ctx.free_buffer(x_buf);
    }

    // 3. AdaIN1D + LeakyReLU(0.2) and AdaIN1D + Snake.
    for &(channels, t_len) in &[(512usize, 64usize), (1024usize, 64usize)] {
        let total = channels * t_len;
        let x = rng.vec(total, 1.5);
        let gamma = rng.vec(channels, 0.5);
        let beta = rng.vec(channels, 0.5);
        let eps = 1e-5f32;
        let leaky_alpha = 0.2f32;

        let mut cpu_out = vec![0.0f32; total];
        adain_1d_f32_par(&pool, &x, &gamma, &beta, channels, t_len, eps, &mut cpu_out);
        leaky_relu_inplace(&mut cpu_out, leaky_alpha);

        let mut gb = Vec::with_capacity(channels * 2);
        gb.extend_from_slice(&gamma);
        gb.extend_from_slice(&beta);

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let gb_buf = ctx.upload_f32(&gb).expect("upload gb");
        let a_buf = ctx.upload_f32(&[0.0]).expect("upload dummy alpha");
        let y_buf = ctx.alloc_device_buffer(total * 4).expect("alloc y");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_adain_1d(
                &mut batch,
                &x_buf,
                &gb_buf,
                &a_buf,
                &y_buf,
                Adain1dArgs {
                    channels: channels as u32,
                    t_len: t_len as u32,
                    g_f32_off: 0,
                    b_f32_off: channels as u32,
                    a_f32_off: 0,
                    mode: AdainMode::LeakyRelu,
                    eps,
                    leaky_alpha,
                },
            )
            .expect("record_adain_1d leaky");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");

        let gpu_out = ctx.download_f32(&y_buf, total).expect("download y");
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(
            diff < 5e-4,
            "adain_1d leaky ({channels},{t_len}): max_abs={diff}"
        );

        ctx.free_buffer(y_buf);
        ctx.free_buffer(a_buf);
        ctx.free_buffer(gb_buf);
        ctx.free_buffer(x_buf);
    }

    for &(channels, t_len) in &[(256usize, 400usize), (128usize, 4801usize)] {
        let total = channels * t_len;
        let x = rng.vec(total, 1.5);
        let gamma = rng.vec(channels, 0.5);
        let beta = rng.vec(channels, 0.5);
        let alpha: Vec<f32> = (0..channels)
            .map(|c| 0.5 + (c as f32 % 17.0) * 0.1)
            .collect();
        let eps = 1e-5f32;

        let mut cpu_out = vec![0.0f32; total];
        adain_1d_f32_par(&pool, &x, &gamma, &beta, channels, t_len, eps, &mut cpu_out);
        snake_1d_inplace_par(&pool, &mut cpu_out, &alpha, channels, t_len);

        let mut gb = Vec::with_capacity(channels * 2);
        gb.extend_from_slice(&gamma);
        gb.extend_from_slice(&beta);

        let x_buf = ctx.upload_f32(&x).expect("upload x");
        let gb_buf = ctx.upload_f32(&gb).expect("upload gb");
        let a_buf = ctx.upload_f32(&alpha).expect("upload alpha");
        let y_buf = ctx.alloc_device_buffer(total * 4).expect("alloc y");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_adain_1d(
                &mut batch,
                &x_buf,
                &gb_buf,
                &a_buf,
                &y_buf,
                Adain1dArgs {
                    channels: channels as u32,
                    t_len: t_len as u32,
                    g_f32_off: 0,
                    b_f32_off: channels as u32,
                    a_f32_off: 0,
                    mode: AdainMode::Snake,
                    eps,
                    leaky_alpha: 0.0,
                },
            )
            .expect("record_adain_1d snake");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");

        let gpu_out = ctx.download_f32(&y_buf, total).expect("download y");
        let diff = max_abs_diff(&gpu_out, &cpu_out);
        assert!(
            diff < 5e-4,
            "adain_1d snake ({channels},{t_len}): max_abs={diff}"
        );

        ctx.free_buffer(y_buf);
        ctx.free_buffer(a_buf);
        ctx.free_buffer(gb_buf);
        ctx.free_buffer(x_buf);
    }

    // 4. All 9 elem_1d ops.
    let run_elem = |a: &[f32], b: &[f32], out_len: usize, args: Elem1dArgs| -> Vec<f32> {
        let buf_a = ctx.upload_f32(a).expect("upload a");
        let buf_b = ctx.upload_f32(b).expect("upload b");
        let buf_out = ctx.alloc_device_buffer(out_len * 4).expect("alloc out");
        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_elem_1d(&mut batch, &buf_a, &buf_b, &buf_out, args)
            .expect("record_elem_1d");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");
        let res = ctx.download_f32(&buf_out, out_len).expect("download out");
        ctx.free_buffer(buf_out);
        ctx.free_buffer(buf_b);
        ctx.free_buffer(buf_a);
        res
    };

    let n = 300usize;
    let a = rng.vec(n, 2.0);
    let b = rng.vec(n, 2.0);

    // op 0: ADD_SCALE
    let expected: Vec<f32> = a.iter().zip(&b).map(|(&x, &y)| (x + y) * 0.75).collect();
    let got = run_elem(
        &a,
        &b,
        n,
        Elem1dArgs {
            op: ElemOp::AddScale,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 0.75,
            param1: 0.0,
        },
    );
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem ADD_SCALE");

    // op 1: LEAKY_RELU
    let expected: Vec<f32> = a
        .iter()
        .map(|&x| if x > 0.0 { x } else { x * 0.2 })
        .collect();
    let got = run_elem(
        &a,
        &[0.0],
        n,
        Elem1dArgs {
            op: ElemOp::LeakyRelu,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 0.2,
            param1: 0.0,
        },
    );
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem LEAKY_RELU");

    // op 2: TRANSPOSE_2D
    let (rows, cols) = (15usize, 20usize);
    let mut expected = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            expected[c * rows + r] = a[r * cols + c];
        }
    }
    let got = run_elem(
        &a,
        &[0.0],
        rows * cols,
        Elem1dArgs {
            op: ElemOp::Transpose2d,
            n: (rows * cols) as u32,
            d0: rows as u32,
            d1: cols as u32,
            d2: 0,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    );
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem TRANSPOSE_2D");

    // op 3: INTERLEAVE_2X
    let (ch, tl) = (10usize, 30usize);
    let mut expected = vec![0.0f32; ch * 2 * tl];
    for c in 0..ch {
        for t in 0..tl {
            let v = a[c * tl + t];
            expected[c * 2 * tl + 2 * t] = v;
            expected[c * 2 * tl + 2 * t + 1] = v;
        }
    }
    let got = run_elem(
        &a,
        &[0.0],
        ch * 2 * tl,
        Elem1dArgs {
            op: ElemOp::Interleave2x,
            n: (ch * 2 * tl) as u32,
            d0: ch as u32,
            d1: tl as u32,
            d2: 0,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    );
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem INTERLEAVE_2X");

    // op 4: REFLECT_PAD_1D
    let (c_rp, t_in, left, right) = (4usize, 7usize, 3usize, 4usize);
    let t_out = t_in + left + right;
    let rp_in = rng.vec(c_rp * t_in, 1.0);
    let mut expected = vec![0.0f32; c_rp * t_out];
    let period = 2 * (t_in as i32 - 1);
    for c in 0..c_rp {
        for o in 0..t_out {
            let mut m = (o as i32 - left as i32) % period;
            if m < 0 {
                m += period;
            }
            if m >= t_in as i32 {
                m = period - m;
            }
            expected[c * t_out + o] = rp_in[c * t_in + m as usize];
        }
    }
    let got = run_elem(
        &rp_in,
        &[0.0],
        c_rp * t_out,
        Elem1dArgs {
            op: ElemOp::ReflectPad1d,
            n: (c_rp * t_out) as u32,
            d0: t_in as u32,
            d1: left as u32,
            d2: t_out as u32,
            d3: 0,
            param0: 0.0,
            param1: 0.0,
        },
    );
    let diff = max_abs_diff(&got, &expected);
    assert!(
        diff < 1e-5,
        "elem REFLECT_PAD_1D: max_abs={diff} got={got:?} expected={expected:?}"
    );

    // op 5: CONCAT_CH
    let (c_src, c_dst, t_cat, off_ch) = (3usize, 7usize, 11usize, 2usize);
    let cat_in = rng.vec(c_src * t_cat, 1.0);
    let buf_a = ctx.upload_f32(&cat_in).expect("upload cat_in");
    let buf_b = ctx.upload_f32(&[0.0]).expect("upload dummy");
    let buf_out = ctx
        .upload_f32(&vec![-1.0f32; c_dst * t_cat])
        .expect("upload cat_out");
    let mut batch = ctx.begin_batch().expect("begin_batch");
    batch.barrier_transfer_to_compute();
    pipes
        .record_elem_1d(
            &mut batch,
            &buf_a,
            &buf_b,
            &buf_out,
            Elem1dArgs {
                op: ElemOp::ConcatCh,
                n: (c_src * t_cat) as u32,
                d0: t_cat as u32,
                d1: c_src as u32,
                d2: off_ch as u32,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
            },
        )
        .expect("record CONCAT_CH");
    batch.barrier_compute_to_transfer();
    batch.submit_and_wait().expect("submit");
    let got = ctx.download_f32(&buf_out, c_dst * t_cat).expect("download");
    ctx.free_buffer(buf_out);
    ctx.free_buffer(buf_b);
    ctx.free_buffer(buf_a);
    let mut expected = vec![-1.0f32; c_dst * t_cat];
    for c in 0..c_src {
        for t in 0..t_cat {
            expected[(off_ch + c) * t_cat + t] = cat_in[c * t_cat + t];
        }
    }
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem CONCAT_CH");

    // op 6: AXPY
    let expected: Vec<f32> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| x * 1.25 + y * -0.5)
        .collect();
    let got = run_elem(
        &a,
        &b,
        n,
        Elem1dArgs {
            op: ElemOp::Axpy,
            n: n as u32,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: 1.25,
            param1: -0.5,
        },
    );
    assert!(max_abs_diff(&got, &expected) < 1e-5, "elem AXPY");

    // op 7: COPY_TC_TO_CT_SLICE
    let (c_s, t_tot, t_start, t_tile) = (5usize, 13usize, 4usize, 6usize);
    let tc_in = rng.vec(t_tile * c_s, 1.0);
    let buf_a = ctx.upload_f32(&tc_in).expect("upload tc_in");
    let buf_b = ctx.upload_f32(&[0.0]).expect("upload dummy");
    let buf_out = ctx
        .upload_f32(&vec![-2.0f32; c_s * t_tot])
        .expect("upload ct_out");
    let mut batch = ctx.begin_batch().expect("begin_batch");
    batch.barrier_transfer_to_compute();
    pipes
        .record_elem_1d(
            &mut batch,
            &buf_a,
            &buf_b,
            &buf_out,
            Elem1dArgs {
                op: ElemOp::CopyTcToCtSlice,
                n: (t_tile * c_s) as u32,
                d0: c_s as u32,
                d1: t_tot as u32,
                d2: t_start as u32,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
            },
        )
        .expect("record COPY_TC_TO_CT_SLICE");
    batch.barrier_compute_to_transfer();
    batch.submit_and_wait().expect("submit");
    let got = ctx.download_f32(&buf_out, c_s * t_tot).expect("download");
    ctx.free_buffer(buf_out);
    ctx.free_buffer(buf_b);
    ctx.free_buffer(buf_a);
    let mut expected = vec![-2.0f32; c_s * t_tot];
    for t in 0..t_tile {
        for c in 0..c_s {
            expected[c * t_tot + t_start + t] = tc_in[t * c_s + c];
        }
    }
    assert!(
        max_abs_diff(&got, &expected) < 1e-5,
        "elem COPY_TC_TO_CT_SLICE"
    );

    // op 8: COPY_CT_SLICE_TO_TC (with zero padding c >= C)
    let (c_s, c_pad, t_tot, t_start, t_tile) = (5usize, 8usize, 13usize, 9usize, 6usize);
    let ct_in = rng.vec(c_s * t_tot, 1.0);
    let mut expected = vec![0.0f32; t_tile * c_pad];
    for t in 0..t_tile {
        for c in 0..c_pad {
            if c < c_s && t_start + t < t_tot {
                expected[t * c_pad + c] = ct_in[c * t_tot + t_start + t];
            }
        }
    }
    let got = run_elem(
        &ct_in,
        &[0.0],
        t_tile * c_pad,
        Elem1dArgs {
            op: ElemOp::CopyCtSliceToTc,
            n: (t_tile * c_pad) as u32,
            d0: c_s as u32,
            d1: c_pad as u32,
            d2: t_tot as u32,
            d3: t_start as u32,
            param0: 0.0,
            param1: 0.0,
        },
    );
    assert!(
        max_abs_diff(&got, &expected) < 1e-5,
        "elem COPY_CT_SLICE_TO_TC"
    );

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

fn ct_to_tc_test(src: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; t * c];
    for ch in 0..c {
        for pos in 0..t {
            dst[pos * c + ch] = src[ch * t + pos];
        }
    }
    dst
}

fn tc_to_ct_test(src: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; c * t];
    for pos in 0..t {
        for ch in 0..c {
            dst[ch * t + pos] = src[pos * c + ch];
        }
    }
    dst
}

fn f32_to_f16_bytes_test(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    let mut i = 0;
    while i < src.len() {
        let lo = src[i];
        let hi = if i + 1 < src.len() { src[i + 1] } else { 0.0 };
        let pair = pack_f16_pair(lo, hi);
        out.extend_from_slice(&(pair as u16).to_le_bytes());
        if i + 1 < src.len() {
            out.extend_from_slice(&((pair >> 16) as u16).to_le_bytes());
        }
        i += 2;
    }
    out
}

fn f16_bits_to_f32_test(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = -14i32;
        let mut m = mant;
        while (m & 0x400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x3ff;
        let f_exp = (e + 127) as u32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (m << 13))
    } else if exp == 31 {
        let f_exp = 0xffu32;
        f32::from_bits((sign << 31) | (f_exp << 23) | (mant << 13))
    } else {
        let f_exp = exp + (127 - 15);
        f32::from_bits((sign << 31) | (f_exp << 23) | (mant << 13))
    }
}

fn download_act_tc(
    ctx: &VkContext,
    buf: &siren_vulkan::VkBufferAlloc,
    elems: usize,
    act_fp16: bool,
) -> Vec<f32> {
    if act_fp16 {
        let bytes = ctx.download_bytes(buf, elems * 2).expect("download f16");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32_test(u16::from_le_bytes(*c)))
            .collect()
    } else {
        ctx.download_f32(buf, elems).expect("download f32")
    }
}

const DIRECT_SSBO_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const DIRECT_TEXEL_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

#[test]
fn gpu_kernels_conv1d_direct_ssbo_and_texel_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (conv1d_direct)");
        return;
    };
    if !ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage {
        eprintln!("[gpu_kernels] SKIP: fp16/16bit_storage unavailable (conv1d_direct)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(101);

    // Covers dilation 1/3/5, boundary padding, non-multiple-of-64 T_out, bias, and residual add.
    let shapes: &[(usize, usize, usize, usize, usize, usize, usize, u32, &str)] = &[
        (32, 36, 7, 1, 3, 1, 79, 1, "c32_36_k7_d1_bias"),
        (28, 32, 11, 1, 15, 3, 73, 3, "c28_32_k11_d3_bias_res"),
        (24, 28, 11, 1, 25, 5, 97, 3, "c24_28_k11_d5_bias_res"),
        (16, 20, 3, 2, 1, 1, 65, 1, "c16_20_k3_s2_d1_bias"),
    ];

    let specs: &[(&'static [(u32, u32)], bool, bool, u32, &str)] = &[
        (
            &[(0, 1), (1, 0), (2, 0), (3, 16), (4, 4)],
            false,
            false,
            1,
            "t4x4_f32act_f32acc",
        ),
        (
            &[(0, 2), (1, 0), (2, 0), (3, 16), (4, 4)],
            false,
            false,
            2,
            "t4x8_f32act_f32acc",
        ),
        (
            &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 4)],
            true,
            false,
            2,
            "t4x8_f16act_f32acc",
        ),
        (
            &[(0, 2), (1, 1), (2, 1), (3, 16), (4, 4)],
            true,
            true,
            2,
            "t4x8_f16act_f16acc",
        ),
    ];

    for &(c_in, c_out, k, stride, pad, dil, t_in, flags, shape_name) in shapes {
        let params = Conv1dParams {
            stride,
            padding: pad,
            dilation: dil,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, k, stride, pad, dil).expect("conv1d_out_len");
        let x_ct = rng.vec(c_in * t_in, 1.0);
        let w = rng.vec(c_out * c_in * k, 1.0 / ((c_in * k) as f32).sqrt());
        let bias = rng.vec(c_out, 0.25);
        let y_init_ct = rng.vec(c_out * t_out, 0.3);

        let mut cpu_ct = vec![0.0f32; c_out * t_out];
        let b_opt = if (flags & 1) != 0 {
            Some(bias.as_slice())
        } else {
            None
        };
        conv1d_f32(
            &pool,
            &x_ct,
            c_in,
            t_in,
            &w,
            b_opt,
            c_out,
            k,
            params,
            &mut cpu_ct,
        );
        if (flags & 2) != 0 {
            for (o, &yi) in cpu_ct.iter_mut().zip(y_init_ct.iter()) {
                *o += yi;
            }
        }

        let x_tc = ct_to_tc_test(&x_ct, c_in, t_in);
        let y_init_tc = ct_to_tc_test(&y_init_ct, c_out, t_out);
        let w_packed = pack_conv1d_direct_f16(&w, c_out, c_in, k);

        let w_buf = ctx.upload_bytes(&w_packed).expect("upload w");
        let x16_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&x_tc))
            .expect("upload x16");
        let x32_buf = ctx.upload_f32(&x_tc).expect("upload x32");
        let b_buf = ctx.upload_f32(&bias).expect("upload b");
        let dummy_buf = ctx.alloc_device_buffer(16).expect("dummy");

        let w_view = ctx
            .create_buffer_view(&w_buf, VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("w_view");
        let x16_view = ctx
            .create_buffer_view(&x16_buf, VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("x16_view");
        let x32_view = ctx
            .create_buffer_view(&x32_buf, VK_FORMAT_R32G32B32A32_SFLOAT)
            .expect("x32_view");

        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(t_in as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(t_out as u32).to_le_bytes());
        push[8..12].copy_from_slice(&((c_in / 4) as u32).to_le_bytes());
        push[12..16].copy_from_slice(&((c_out / 4) as u32).to_le_bytes());
        push[16..20].copy_from_slice(&(k as u32).to_le_bytes());
        push[20..24].copy_from_slice(&(stride as u32).to_le_bytes());
        push[24..28].copy_from_slice(&(pad as u32).to_le_bytes());
        push[28..32].copy_from_slice(&(dil as u32).to_le_bytes());
        push[32..36].copy_from_slice(&flags.to_le_bytes());

        for &texel in &[false, true] {
            for &(spec_u32, act_fp16, acc_fp16, tile_co, spec_name) in specs {
                let y_buf = if act_fp16 {
                    ctx.upload_bytes(&f32_to_f16_bytes_test(&y_init_tc))
                        .expect("upload y16")
                } else {
                    ctx.upload_f32(&y_init_tc).expect("upload y32")
                };
                let (spv, bindings) = if texel {
                    (SPV_CONV1D_DIRECT_TEXEL, DIRECT_TEXEL_BINDINGS)
                } else {
                    (SPV_CONV1D_DIRECT_SSBO, DIRECT_SSBO_BINDINGS)
                };
                let pipe = ctx
                    .create_compute_pipeline_ex(&VkPipelineSpec {
                        spv,
                        bindings,
                        push_bytes: 36,
                        required_subgroup_size: None,
                        spec_u32,
                    })
                    .expect("create_compute_pipeline_ex");
                let gx = (t_out as u32).div_ceil(16 * 4);
                let gy = ((c_out / 4) as u32).div_ceil(4 * tile_co);

                let mut batch = ctx.begin_batch().expect("begin_batch");
                batch.barrier_transfer_to_compute();
                if texel {
                    let xv = if act_fp16 { &x16_view } else { &x32_view };
                    let y16 = if act_fp16 { &y_buf } else { &dummy_buf };
                    let y32 = if act_fp16 { &dummy_buf } else { &y_buf };
                    batch
                        .dispatch_ex(
                            VkOpMeta::default(),
                            &pipe,
                            &[
                                VkDescriptorBinding::UniformTexelBuffer(&w_view),
                                VkDescriptorBinding::UniformTexelBuffer(xv),
                                VkDescriptorBinding::StorageBuffer(&b_buf),
                                VkDescriptorBinding::StorageBuffer(y16),
                                VkDescriptorBinding::StorageBuffer(y32),
                            ],
                            &push,
                            gx,
                            gy,
                            1,
                        )
                        .expect("dispatch_ex texel");
                } else {
                    let x16 = if act_fp16 { &x16_buf } else { &dummy_buf };
                    let x32 = if act_fp16 { &dummy_buf } else { &x32_buf };
                    let y16 = if act_fp16 { &y_buf } else { &dummy_buf };
                    let y32 = if act_fp16 { &dummy_buf } else { &y_buf };
                    batch
                        .dispatch_ex(
                            VkOpMeta::default(),
                            &pipe,
                            &[
                                VkDescriptorBinding::StorageBuffer(&w_buf),
                                VkDescriptorBinding::StorageBuffer(x16),
                                VkDescriptorBinding::StorageBuffer(x32),
                                VkDescriptorBinding::StorageBuffer(&b_buf),
                                VkDescriptorBinding::StorageBuffer(y16),
                                VkDescriptorBinding::StorageBuffer(y32),
                            ],
                            &push,
                            gx,
                            gy,
                            1,
                        )
                        .expect("dispatch_ex ssbo");
                }
                batch.barrier_compute_to_transfer();
                batch.submit_and_wait().expect("submit");

                let got_tc = download_act_tc(&ctx, &y_buf, t_out * c_out, act_fp16);
                let got_ct = tc_to_ct_test(&got_tc, t_out, c_out);
                ctx.destroy_compute_pipeline(pipe);
                ctx.free_buffer(y_buf);

                let diff = max_abs_diff(&got_ct, &cpu_ct);
                let r = pearson_r(&got_ct, &cpu_ct);
                let tol = if acc_fp16 { 5e-2 } else { 2e-2 };
                assert!(
                    diff < tol && r > 0.9999,
                    "conv1d_direct texel={texel} {shape_name} {spec_name}: max_abs={diff} r={r}"
                );
            }
        }

        ctx.destroy_buffer_view(x32_view);
        ctx.destroy_buffer_view(x16_view);
        ctx.destroy_buffer_view(w_view);
        ctx.free_buffer(dummy_buf);
        ctx.free_buffer(b_buf);
        ctx.free_buffer(x32_buf);
        ctx.free_buffer(x16_buf);
        ctx.free_buffer(w_buf);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_gemm_v2_ssbo_and_texel_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (gemm_v2)");
        return;
    };
    if !ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage {
        eprintln!("[gpu_kernels] SKIP: fp16/16bit_storage unavailable (gemm_v2)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(102);

    let shapes: &[(usize, usize, usize, u32, &str)] = &[
        (73, 128, 196, 1, "m73_k128_n196_bias"),
        (144, 256, 260, 3, "m144_k256_n260_bias_res"),
    ];
    let specs: &[(&'static [(u32, u32)], bool, bool, u32, &str)] = &[
        (
            &[(0, 1), (1, 0), (2, 0), (3, 16), (4, 4)],
            false,
            false,
            1,
            "t4x4_f32act_f32acc",
        ),
        (
            &[(0, 2), (1, 0), (2, 0), (3, 16), (4, 4)],
            false,
            false,
            2,
            "t4x8_f32act_f32acc",
        ),
        (
            &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 4)],
            true,
            false,
            2,
            "t4x8_f16act_f32acc",
        ),
        (
            &[(0, 2), (1, 1), (2, 1), (3, 16), (4, 4)],
            true,
            true,
            2,
            "t4x8_f16act_f16acc",
        ),
    ];

    for &(m, k, n, flags, shape_name) in shapes {
        let x = rng.vec(m * k, 1.0);
        let w = rng.vec(n * k, 1.0 / (k as f32).sqrt());
        let bias = rng.vec(n, 0.25);
        let y_init = rng.vec(m * n, 0.3);

        let mut cpu_out = vec![0.0f32; m * n];
        let b_opt = if (flags & 1) != 0 {
            Some(bias.as_slice())
        } else {
            None
        };
        linear_f32(&pool, &x, &w, b_opt, m, k, n, &mut cpu_out);
        if (flags & 2) != 0 {
            for (o, &yi) in cpu_out.iter_mut().zip(y_init.iter()) {
                *o += yi;
            }
        }

        let w_packed = pack_gemm_v2_f16(&w, n, k);
        let w_buf = ctx.upload_bytes(&w_packed).expect("upload w");
        let x16_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&x))
            .expect("upload x16");
        let x32_buf = ctx.upload_f32(&x).expect("upload x32");
        let b_buf = ctx.upload_f32(&bias).expect("upload b");
        let dummy_buf = ctx.alloc_device_buffer(16).expect("dummy");

        let w_view = ctx
            .create_buffer_view(&w_buf, VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("w_view");
        let x16_view = ctx
            .create_buffer_view(&x16_buf, VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("x16_view");
        let x32_view = ctx
            .create_buffer_view(&x32_buf, VK_FORMAT_R32G32B32A32_SFLOAT)
            .expect("x32_view");

        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&((n / 4) as u32).to_le_bytes());
        push[8..12].copy_from_slice(&((k / 4) as u32).to_le_bytes());
        push[12..16].copy_from_slice(&flags.to_le_bytes());

        for &texel in &[false, true] {
            for &(spec_u32, act_fp16, acc_fp16, tile_co, spec_name) in specs {
                let y_buf = if act_fp16 {
                    ctx.upload_bytes(&f32_to_f16_bytes_test(&y_init))
                        .expect("upload y16")
                } else {
                    ctx.upload_f32(&y_init).expect("upload y32")
                };
                let (spv, bindings) = if texel {
                    (SPV_GEMM_F16_V2_TEXEL, DIRECT_TEXEL_BINDINGS)
                } else {
                    (SPV_GEMM_F16_V2_SSBO, DIRECT_SSBO_BINDINGS)
                };
                let pipe = ctx
                    .create_compute_pipeline_ex(&VkPipelineSpec {
                        spv,
                        bindings,
                        push_bytes: 16,
                        required_subgroup_size: None,
                        spec_u32,
                    })
                    .expect("create_compute_pipeline_ex");
                let gx = (m as u32).div_ceil(16 * 4);
                let gy = ((n / 4) as u32).div_ceil(4 * tile_co);

                let mut batch = ctx.begin_batch().expect("begin_batch");
                batch.barrier_transfer_to_compute();
                if texel {
                    let xv = if act_fp16 { &x16_view } else { &x32_view };
                    let y16 = if act_fp16 { &y_buf } else { &dummy_buf };
                    let y32 = if act_fp16 { &dummy_buf } else { &y_buf };
                    batch
                        .dispatch_ex(
                            VkOpMeta::default(),
                            &pipe,
                            &[
                                VkDescriptorBinding::UniformTexelBuffer(&w_view),
                                VkDescriptorBinding::UniformTexelBuffer(xv),
                                VkDescriptorBinding::StorageBuffer(&b_buf),
                                VkDescriptorBinding::StorageBuffer(y16),
                                VkDescriptorBinding::StorageBuffer(y32),
                            ],
                            &push,
                            gx,
                            gy,
                            1,
                        )
                        .expect("dispatch_ex texel");
                } else {
                    let x16 = if act_fp16 { &x16_buf } else { &dummy_buf };
                    let x32 = if act_fp16 { &dummy_buf } else { &x32_buf };
                    let y16 = if act_fp16 { &y_buf } else { &dummy_buf };
                    let y32 = if act_fp16 { &dummy_buf } else { &y_buf };
                    batch
                        .dispatch_ex(
                            VkOpMeta::default(),
                            &pipe,
                            &[
                                VkDescriptorBinding::StorageBuffer(&w_buf),
                                VkDescriptorBinding::StorageBuffer(x16),
                                VkDescriptorBinding::StorageBuffer(x32),
                                VkDescriptorBinding::StorageBuffer(&b_buf),
                                VkDescriptorBinding::StorageBuffer(y16),
                                VkDescriptorBinding::StorageBuffer(y32),
                            ],
                            &push,
                            gx,
                            gy,
                            1,
                        )
                        .expect("dispatch_ex ssbo");
                }
                batch.barrier_compute_to_transfer();
                batch.submit_and_wait().expect("submit");

                let got = download_act_tc(&ctx, &y_buf, m * n, act_fp16);
                ctx.destroy_compute_pipeline(pipe);
                ctx.free_buffer(y_buf);

                let diff = max_abs_diff(&got, &cpu_out);
                let r = pearson_r(&got, &cpu_out);
                let tol = if acc_fp16 { 5e-2 } else { 2e-2 };
                assert!(
                    diff < tol && r > 0.9999,
                    "gemm_v2 texel={texel} {shape_name} {spec_name}: max_abs={diff} r={r}"
                );
            }
        }

        ctx.destroy_buffer_view(x32_view);
        ctx.destroy_buffer_view(x16_view);
        ctx.destroy_buffer_view(w_view);
        ctx.free_buffer(dummy_buf);
        ctx.free_buffer(b_buf);
        ctx.free_buffer(x32_buf);
        ctx.free_buffer(x16_buf);
        ctx.free_buffer(w_buf);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_convt1d_direct_ssbo_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (convt1d_direct)");
        return;
    };
    if !ctx.info.has_fp16_compute || !ctx.info.has_16bit_storage {
        eprintln!("[gpu_kernels] SKIP: fp16/16bit_storage unavailable (convt1d_direct)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(103);

    let shapes: &[(usize, usize, usize, usize, usize, usize, u32, &str)] = &[
        (32, 20, 12, 6, 3, 29, 1, "c32_20_k12_s6_p3_bias"),
        (24, 16, 20, 10, 5, 19, 3, "c24_16_k20_s10_p5_bias_res"),
    ];
    let specs: &[(&'static [(u32, u32)], bool, bool, u32, &str)] = &[
        (
            &[(0, 2), (1, 0), (2, 0), (3, 16), (4, 4)],
            false,
            false,
            2,
            "t4x8_f32act_f32acc",
        ),
        (
            &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 4)],
            true,
            false,
            2,
            "t4x8_f16act_f32acc",
        ),
        (
            &[(0, 2), (1, 1), (2, 1), (3, 16), (4, 4)],
            true,
            true,
            2,
            "t4x8_f16act_f16acc",
        ),
    ];

    for &(c_in, c_out, k, stride, pad, t_in, flags, shape_name) in shapes {
        let params = ConvTranspose1dParams {
            stride,
            padding: pad,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        };
        let t_out =
            conv_transpose1d_out_len(t_in, k, stride, pad, 0, 1).expect("conv_transpose1d_out_len");
        let x_ct = rng.vec(c_in * t_in, 1.0);
        let w = rng.vec(
            c_in * c_out * k,
            1.0 / (((c_in * k) as f32) / (stride as f32)).sqrt(),
        );
        let bias = rng.vec(c_out, 0.25);
        let y_init_ct = rng.vec(c_out * t_out, 0.3);

        let mut cpu_ct = vec![0.0f32; c_out * t_out];
        let b_opt = if (flags & 1) != 0 {
            Some(bias.as_slice())
        } else {
            None
        };
        conv_transpose1d_f32(
            &pool,
            &x_ct,
            c_in,
            t_in,
            &w,
            b_opt,
            c_out,
            k,
            params,
            &mut cpu_ct,
        );
        if (flags & 2) != 0 {
            for (o, &yi) in cpu_ct.iter_mut().zip(y_init_ct.iter()) {
                *o += yi;
            }
        }

        let x_tc = ct_to_tc_test(&x_ct, c_in, t_in);
        let y_init_tc = ct_to_tc_test(&y_init_ct, c_out, t_out);
        let w_packed = pack_convt1d_direct_f16(&w, c_in, c_out, k);

        let w_buf = ctx.upload_bytes(&w_packed).expect("upload w");
        let x16_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&x_tc))
            .expect("upload x16");
        let x32_buf = ctx.upload_f32(&x_tc).expect("upload x32");
        let b_buf = ctx.upload_f32(&bias).expect("upload b");
        let dummy_buf = ctx.alloc_device_buffer(16).expect("dummy");

        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(t_in as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(t_out as u32).to_le_bytes());
        push[8..12].copy_from_slice(&((c_in / 4) as u32).to_le_bytes());
        push[12..16].copy_from_slice(&((c_out / 4) as u32).to_le_bytes());
        push[16..20].copy_from_slice(&(k as u32).to_le_bytes());
        push[20..24].copy_from_slice(&(stride as u32).to_le_bytes());
        push[24..28].copy_from_slice(&(pad as u32).to_le_bytes());
        push[28..32].copy_from_slice(&flags.to_le_bytes());

        let q_count = (t_out + pad).div_ceil(stride) as u32;
        for &(spec_u32, act_fp16, acc_fp16, tile_co, spec_name) in specs {
            let y_buf = if act_fp16 {
                ctx.upload_bytes(&f32_to_f16_bytes_test(&y_init_tc))
                    .expect("upload y16")
            } else {
                ctx.upload_f32(&y_init_tc).expect("upload y32")
            };
            let pipe = ctx
                .create_compute_pipeline_ex(&VkPipelineSpec {
                    spv: SPV_CONVT1D_DIRECT_SSBO,
                    bindings: DIRECT_SSBO_BINDINGS,
                    push_bytes: 32,
                    required_subgroup_size: None,
                    spec_u32,
                })
                .expect("create_compute_pipeline_ex");
            let gx = q_count.div_ceil(16 * 4);
            let gy = ((c_out / 4) as u32).div_ceil(4 * tile_co);
            let gz = stride as u32;

            let x16 = if act_fp16 { &x16_buf } else { &dummy_buf };
            let x32 = if act_fp16 { &dummy_buf } else { &x32_buf };
            let y16 = if act_fp16 { &y_buf } else { &dummy_buf };
            let y32 = if act_fp16 { &dummy_buf } else { &y_buf };

            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            batch
                .dispatch_ex(
                    VkOpMeta::default(),
                    &pipe,
                    &[
                        VkDescriptorBinding::StorageBuffer(&w_buf),
                        VkDescriptorBinding::StorageBuffer(x16),
                        VkDescriptorBinding::StorageBuffer(x32),
                        VkDescriptorBinding::StorageBuffer(&b_buf),
                        VkDescriptorBinding::StorageBuffer(y16),
                        VkDescriptorBinding::StorageBuffer(y32),
                    ],
                    &push,
                    gx,
                    gy,
                    gz,
                )
                .expect("dispatch_ex convt1d");
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");

            let got_tc = download_act_tc(&ctx, &y_buf, t_out * c_out, act_fp16);
            let got_ct = tc_to_ct_test(&got_tc, t_out, c_out);
            ctx.destroy_compute_pipeline(pipe);
            ctx.free_buffer(y_buf);

            let diff = max_abs_diff(&got_ct, &cpu_ct);
            let r = pearson_r(&got_ct, &cpu_ct);
            let tol = if acc_fp16 { 5e-2 } else { 2e-2 };
            assert!(
                diff < tol && r > 0.9999,
                "convt1d_direct {shape_name} {spec_name}: max_abs={diff} r={r}"
            );
        }

        ctx.free_buffer(dummy_buf);
        ctx.free_buffer(b_buf);
        ctx.free_buffer(x32_buf);
        ctx.free_buffer(x16_buf);
        ctx.free_buffer(w_buf);
    }

    assert!(ctx.max_buffer_allocated_bytes() <= MAX_GPU_BUFFER_BYTES);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_winograd_f44_f63_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (winograd)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!("[gpu_kernels] SKIP: direct TC4 pipelines unavailable (winograd)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(201);

    let f44 = siren_vulkan::winograd_f44_mats();
    let f63 = siren_vulkan::winograd_f63_mats();
    let mat_f44_buf = ctx.upload_f32(&f44.shader_buf).expect("upload f44 mats");
    let mat_f63_buf = ctx.upload_f32(&f63.shader_buf).expect("upload f63 mats");
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");

    // Pack multiple shapes into one shared slab so u_off and b_off are nonzero.
    let cases: &[(usize, usize, usize, usize, usize, &str)] = &[
        (16, 16, 3, 1, 67, "f63_k3_d1_t67"),
        (16, 16, 3, 3, 67, "f63_k3_d3_t67"),
        (16, 16, 3, 5, 1, "f63_k3_d5_t1"),
        (16, 16, 7, 1, 67, "f44_k7_d1_t67"),
        (16, 16, 7, 3, 67, "f44_k7_d3_t67"),
        (16, 16, 11, 5, 67, "f44_k11_d5_t67"),
        (16, 16, 11, 5, 1, "f44_k11_d5_t1"),
    ];
    let mut sb = WeightSlabBuilder::new();
    let _pad_b = sb.push_f32_padded4(&[0.0; 7]).expect("pad b");
    let mut packed = Vec::new();
    for &(c_in, c_out, k, dil, t_len, _name) in cases {
        let scale = 1.0 / ((c_in * k) as f32).sqrt();
        let w = rng.vec(c_out * c_in * k, scale);
        let bias = rng.vec(c_out, 0.25);
        let w_ref = if k == 3 {
            sb.push_wino_f63_u_f16(&w, c_out, c_in, k)
                .expect("wino f63")
        } else {
            sb.push_wino_f44_u_f16(&w, c_out, c_in, k)
                .expect("wino f44")
        };
        let b_ref = sb.push_f32_padded4(&bias).expect("push bias");
        packed.push((w, bias, w_ref, b_ref, c_in, c_out, k, dil, t_len));
    }
    let slab = sb.upload(&ctx).expect("upload wino slab");
    let u_view = slab.w_view.as_ref().expect("w_view");

    for (idx, (w, bias, w_ref, b_ref, c_in, c_out, k, dil, t_len)) in packed.into_iter().enumerate()
    {
        let pad = (k * dil - dil) / 2;
        let x_ct = rng.vec(c_in * t_len, 1.0);
        let mut cpu_ct = vec![0.0f32; c_out * t_len];
        conv1d_f32(
            &pool,
            &x_ct,
            c_in,
            t_len,
            &w,
            Some(&bias),
            c_out,
            k,
            Conv1dParams {
                stride: 1,
                padding: pad,
                dilation: dil,
                groups: 1,
            },
            &mut cpu_ct,
        );
        let x_tc = ct_to_tc_test(&x_ct, c_in, t_len);
        let x_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&x_tc))
            .expect("upload x16");
        let y_buf = ctx
            .alloc_device_buffer(t_len * c_out * 2)
            .expect("alloc y16");
        let ws_c4 = VkComputePipelines::wino_scratch_c4_elems(t_len as u32, dil as u32, w_ref);
        let v_buf = ctx
            .alloc_device_buffer((ws_c4 * 8).max(64))
            .expect("alloc v");
        let v_view = ctx
            .create_buffer_view(&v_buf, siren_vulkan::VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("v view");
        let m_buf = ctx
            .alloc_device_buffer((ws_c4 * 8).max(64))
            .expect("alloc m");
        let mat_buf = if k == 3 { &mat_f63_buf } else { &mat_f44_buf };

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_conv1d_winograd_f16(
                &mut batch,
                u_view,
                mat_buf,
                &x_buf,
                &v_buf,
                &v_view,
                &m_buf,
                &slab.p_buf,
                &y_buf,
                &dummy_buf,
                siren_vulkan::WinoConv1dArgs {
                    t_len: t_len as u32,
                    dilation: dil as u32,
                    w_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    add_y: false,
                },
            )
            .expect("record wino");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");

        let got_tc = download_act_tc(&ctx, &y_buf, t_len * c_out, true);
        let got_ct = tc_to_ct_test(&got_tc, t_len, c_out);
        ctx.destroy_buffer_view(v_view);
        ctx.free_buffer(m_buf);
        ctx.free_buffer(v_buf);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(x_buf);

        let diff = max_abs_diff(&got_ct, &cpu_ct);
        let r = pearson_r(&got_ct, &cpu_ct);
        let tol = 3e-2;
        assert!(
            diff < tol && (t_len == 1 || r > 0.999),
            "winograd {}: max_abs={diff} r={r}",
            cases[idx].5
        );
    }

    slab.free(&ctx);
    ctx.free_buffer(dummy_buf);
    ctx.free_buffer(mat_f63_buf);
    ctx.free_buffer(mat_f44_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_convt1d_texel_and_utexel_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (convt1d_texel/utexel)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!("[gpu_kernels] SKIP: direct TC4 pipelines unavailable (convt1d_texel/utexel)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(202);
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");
    let dummy_u32_view = ctx
        .create_buffer_view(&dummy_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_UINT)
        .expect("dummy u32 view");

    let mut sb = WeightSlabBuilder::new();
    let _pad_b = sb.push_f32_padded4(&[0.0; 11]).expect("pad b");
    let _pad_w = sb.push_f32_padded4(&[0.0; 4]);
    let c_in = 32usize;
    let c_out = 16usize;
    let k = 20usize;
    let stride = 10usize;
    let pad = 5usize;
    let t_in = 17usize;
    let t_out = conv_transpose1d_out_len(t_in, k, stride, pad, 0, 1).expect("t_out");
    let w = rng.vec(c_in * c_out * k, 1.0 / ((c_in * k / stride) as f32).sqrt());
    let bias = rng.vec(c_out, 0.25);
    let w_tex = sb
        .push_convt1d_direct_f16(&w, c_in, c_out, k)
        .expect("w_tex");
    let w_u128 = sb.push_convt1d_u128(&w, c_in, c_out, k).expect("w_u128");
    let b_ref = sb.push_f32_padded4(&bias).expect("b_ref");
    let slab = sb.upload(&ctx).expect("upload slab");

    let x_ct = rng.vec(c_in * t_in, 1.0);
    let mut cpu_ct = vec![0.0f32; c_out * t_out];
    conv_transpose1d_f32(
        &pool,
        &x_ct,
        c_in,
        t_in,
        &w,
        Some(&bias),
        c_out,
        k,
        ConvTranspose1dParams {
            stride,
            padding: pad,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        },
        &mut cpu_ct,
    );
    let x_tc = ct_to_tc_test(&x_ct, c_in, t_in);
    let x16_buf = ctx
        .upload_bytes(&f32_to_f16_bytes_test(&x_tc))
        .expect("upload x16");
    let x32_buf = ctx.upload_f32(&x_tc).expect("upload x32");
    let x16_view = ctx
        .create_buffer_view(&x16_buf, siren_vulkan::VK_FORMAT_R16G16B16A16_SFLOAT)
        .expect("x16 view");
    let x16_u32_view = ctx
        .create_buffer_view(&x16_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_UINT)
        .expect("x16 u32 view");
    let x32_view = ctx
        .create_buffer_view(&x32_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_SFLOAT)
        .expect("x32 view");

    for use_utexel in [false, true] {
        for act_fp16 in [false, true] {
            let y_bytes = t_out * c_out * if act_fp16 { 2 } else { 4 };
            let y_buf = ctx.alloc_device_buffer(y_bytes).expect("y_buf");
            let mut batch = ctx.begin_batch().expect("begin_batch");
            batch.barrier_transfer_to_compute();
            if use_utexel {
                pipes
                    .record_convt1d_utexel(
                        &mut batch,
                        slab.w_view_u32.as_ref().expect("w_view_u32"),
                        if act_fp16 {
                            &x16_u32_view
                        } else {
                            &dummy_u32_view
                        },
                        &x32_view,
                        &slab.p_buf,
                        &y_buf,
                        &dummy_buf,
                        siren_vulkan::TexelConvT1dArgs {
                            t_in: t_in as u32,
                            t_out: t_out as u32,
                            stride: stride as u32,
                            padding: pad as u32,
                            w_off: w_u128.w_off_u128,
                            c_out: w_u128.c_out,
                            c_in: w_u128.c_in,
                            co4_cnt: w_u128.co4_cnt,
                            ci4_cnt: w_u128.ci4_cnt,
                            kernel: w_u128.kernel,
                            b_f32_off: Some(b_ref.f32_off),
                            add_y: false,
                            act_fp16,
                        },
                    )
                    .expect("record utexel");
            } else {
                pipes
                    .record_convt1d_direct_texel(
                        &mut batch,
                        slab.w_view.as_ref().expect("w_view"),
                        if act_fp16 { &x16_view } else { &x32_view },
                        &slab.p_buf,
                        &y_buf,
                        &dummy_buf,
                        siren_vulkan::TexelConvT1dArgs {
                            t_in: t_in as u32,
                            t_out: t_out as u32,
                            stride: stride as u32,
                            padding: pad as u32,
                            w_off: w_tex.w_off,
                            c_out: w_tex.c_out,
                            c_in: w_tex.c_in,
                            co4_cnt: w_tex.co4_cnt,
                            ci4_cnt: w_tex.ci4_cnt,
                            kernel: w_tex.kernel,
                            b_f32_off: Some(b_ref.f32_off),
                            add_y: false,
                            act_fp16,
                        },
                    )
                    .expect("record texel");
            }
            batch.barrier_compute_to_transfer();
            batch.submit_and_wait().expect("submit");
            let got_tc = download_act_tc(&ctx, &y_buf, t_out * c_out, act_fp16);
            let got_ct = tc_to_ct_test(&got_tc, t_out, c_out);
            ctx.free_buffer(y_buf);
            let diff = max_abs_diff(&got_ct, &cpu_ct);
            let r = pearson_r(&got_ct, &cpu_ct);
            assert!(
                diff < 2e-2 && r > 0.9999,
                "convt1d utexel={use_utexel} act_fp16={act_fp16}: max_abs={diff} r={r}"
            );
        }
    }

    ctx.destroy_buffer_view(x32_view);
    ctx.destroy_buffer_view(x16_u32_view);
    ctx.destroy_buffer_view(x16_view);
    ctx.destroy_buffer_view(dummy_u32_view);
    ctx.free_buffer(x32_buf);
    ctx.free_buffer(x16_buf);
    slab.free(&ctx);
    ctx.free_buffer(dummy_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_gemm_v3_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (gemm_v3)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!("[gpu_kernels] SKIP: direct TC4 pipelines unavailable (gemm_v3)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(203);
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");
    let dummy_u32_view = ctx
        .create_buffer_view(&dummy_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_UINT)
        .expect("dummy u32 view");

    let shapes: &[(usize, usize, usize, u32, &str)] = &[
        (37, 128, 96, 0, "t4x4_bias"),
        (
            37,
            1088,
            96,
            siren_vulkan::DIRECT_FLAG_GELU_TANH,
            "t2x8_gelu",
        ),
    ];
    let mut sb = WeightSlabBuilder::new();
    let _pad = sb.push_f32_padded4(&[0.0; 13]).expect("pad");
    let mut items = Vec::new();
    for &(m, n, k, flags, name) in shapes {
        let w = rng.vec(n * k, 1.0 / (k as f32).sqrt());
        let b = rng.vec(n, 0.25);
        let w_ref = sb.push_gemm_v3_u128(&w, n, k).expect("push v3");
        let b_ref = sb.push_f32_padded4(&b).expect("push b");
        items.push((m, n, k, flags, name, w, b, w_ref, b_ref));
    }
    let slab = sb.upload(&ctx).expect("upload slab");
    let w_view_u32 = slab.w_view_u32.as_ref().expect("w_view_u32");

    for (m, n, k, flags, name, w, b, w_ref, b_ref) in items {
        let x = rng.vec(m * k, 1.0);
        let mut cpu_out = vec![0.0f32; m * n];
        linear_f32(&pool, &x, &w, Some(&b), m, k, n, &mut cpu_out);
        if (flags & siren_vulkan::DIRECT_FLAG_GELU_TANH) != 0 {
            for v in &mut cpu_out {
                let k0 = 0.797_884_6_f32;
                let k1 = 0.044715f32;
                let inner = (k0 * (*v + k1 * *v * *v * *v)).clamp(-15.0, 15.0);
                *v = 0.5 * *v * (1.0 + inner.tanh());
            }
        }
        let x_buf = ctx.upload_f32(&x).expect("x_buf");
        let x_view_f32 = ctx
            .create_buffer_view(&x_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_SFLOAT)
            .expect("x_view_f32");
        let y_buf = ctx.alloc_device_buffer(m * n * 4).expect("y_buf");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_gemm_v3(
                &mut batch,
                w_view_u32,
                &x_view_f32,
                &dummy_u32_view,
                &slab.p_buf,
                &y_buf,
                &dummy_buf,
                siren_vulkan::GemmV3Args {
                    m: m as u32,
                    w_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    flags,
                },
            )
            .expect("record gemm_v3");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");
        let got = ctx.download_f32(&y_buf, m * n).expect("download");
        ctx.destroy_buffer_view(x_view_f32);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(x_buf);

        let diff = max_abs_diff(&got, &cpu_out);
        let r = pearson_r(&got, &cpu_out);
        assert!(
            diff < 1e-2 && r > 0.99999,
            "gemm_v3 {name}: max_abs={diff} r={r}"
        );
    }

    ctx.destroy_buffer_view(dummy_u32_view);
    slab.free(&ctx);
    ctx.free_buffer(dummy_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_bilstm_gpu_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (bilstm_gpu)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!("[gpu_kernels] SKIP: direct TC4 pipelines unavailable (bilstm_gpu)");
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(204);
    let h = 256usize;
    let t_len = 23usize;
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");
    let dummy_u32_view = ctx
        .create_buffer_view(&dummy_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_UINT)
        .expect("dummy u32 view");

    // Put a dummy bias and dummy w_hh prefix so w_off_u128 > 0.
    let mut sb = WeightSlabBuilder::new();
    let _pad_b = sb.push_f32_padded4(&[0.0; 17]).expect("pad b");
    let _pad_whh = sb
        .push_bilstm_whh_u128(&vec![0.0; 4 * h * h], &vec![0.0; 4 * h * h], h)
        .expect("pad whh");

    let mut cases = Vec::new();
    for d_in in [512usize, 640usize] {
        let w_ih_f = rng.vec(4 * h * d_in, 1.0 / (d_in as f32).sqrt());
        let w_ih_b = rng.vec(4 * h * d_in, 1.0 / (d_in as f32).sqrt());
        let w_hh_f = rng.vec(4 * h * h, 1.0 / (h as f32).sqrt());
        let w_hh_b = rng.vec(4 * h * h, 1.0 / (h as f32).sqrt());
        let b_f = rng.vec(4 * h, 0.1);
        let b_b = rng.vec(4 * h, 0.1);
        let (w_re, b_re) =
            siren_vulkan::pack_bilstm_wih_rows(&w_ih_f, &w_ih_b, &b_f, &b_b, d_in, h);
        let w_ih_ref = sb.push_gemm_v3_u128(&w_re, 2 * 4 * h, d_in).expect("w_ih");
        let b_ref = sb.push_f32_padded4(&b_re).expect("b");
        let w_hh_ref = sb.push_bilstm_whh_u128(&w_hh_f, &w_hh_b, h).expect("w_hh");
        assert!(w_hh_ref.w_off_u128 > 0);
        cases.push((
            d_in, w_ih_f, w_ih_b, w_hh_f, w_hh_b, b_f, b_b, w_ih_ref, b_ref, w_hh_ref,
        ));
    }
    let slab = sb.upload(&ctx).expect("upload slab");
    let w_view_u32 = slab.w_view_u32.as_ref().expect("w_view_u32");

    for (d_in, w_ih_f, w_ih_b, w_hh_f, w_hh_b, b_f, b_b, w_ih_ref, b_ref, w_hh_ref) in cases {
        let x = rng.vec(t_len * d_in, 0.5);
        let mut cpu_out = vec![0.0f32; t_len * 2 * h];
        siren_cpu::lstm::bilstm_f32(
            &pool,
            &x,
            t_len,
            &siren_cpu::lstm::LstmWeights {
                w_ih: &w_ih_f,
                w_hh: &w_hh_f,
                bias: &b_f,
                hidden_size: h,
                input_size: d_in,
            },
            &siren_cpu::lstm::LstmWeights {
                w_ih: &w_ih_b,
                w_hh: &w_hh_b,
                bias: &b_b,
                hidden_size: h,
                input_size: d_in,
            },
            &mut cpu_out,
        );

        let x_buf = ctx.upload_f32(&x).expect("x_buf");
        let x_view_f32 = ctx
            .create_buffer_view(&x_buf, siren_vulkan::VK_FORMAT_R32G32B32A32_SFLOAT)
            .expect("x_view_f32");
        let gates_buf = ctx
            .alloc_device_buffer(t_len * 2 * 4 * h * 4)
            .expect("gates");
        let y_buf = ctx.alloc_device_buffer(t_len * 2 * h * 4).expect("y_buf");

        let mut batch = ctx.begin_batch().expect("begin_batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_gemm_v3(
                &mut batch,
                w_view_u32,
                &x_view_f32,
                &dummy_u32_view,
                &slab.p_buf,
                &gates_buf,
                &dummy_buf,
                siren_vulkan::GemmV3Args {
                    m: t_len as u32,
                    w_ref: w_ih_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    flags: 0,
                },
            )
            .expect("record gemm_v3 ih");
        batch.barrier_compute();
        pipes
            .record_bilstm_gpu(
                &mut batch,
                w_view_u32,
                &gates_buf,
                &y_buf,
                t_len as u32,
                w_hh_ref,
            )
            .expect("record bilstm_gpu");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit");
        let got = ctx.download_f32(&y_buf, t_len * 2 * h).expect("download");

        ctx.destroy_buffer_view(x_view_f32);
        ctx.free_buffer(y_buf);
        ctx.free_buffer(gates_buf);
        ctx.free_buffer(x_buf);

        let diff = max_abs_diff(&got, &cpu_out);
        let r = pearson_r(&got, &cpu_out);
        assert!(
            diff < 2e-3 && r > 0.99999,
            "bilstm_gpu d_in={d_in}: max_abs={diff} r={r}"
        );
    }

    ctx.destroy_buffer_view(dummy_u32_view);
    slab.free(&ctx);
    ctx.free_buffer(dummy_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_adain_stats_and_wino_fused_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (adain_stats + wino fused)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!(
            "[gpu_kernels] SKIP: direct TC4 pipelines unavailable (adain_stats + wino fused)"
        );
        pipes.destroy(&ctx);
        return;
    }
    let pool = CpuPool::new(4);
    let mut rng = Rng::new(307);

    let f44 = siren_vulkan::winograd_f44_mats();
    let f63 = siren_vulkan::winograd_f63_mats();
    let mat_f44_buf = ctx.upload_f32(&f44.shader_buf).expect("upload f44 mats");
    let mat_f63_buf = ctx.upload_f32(&f63.shader_buf).expect("upload f63 mats");
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");

    let cases: &[(usize, usize, usize, usize, usize, f32, &str)] = &[
        (16, 16, 3, 3, 67, 1.0, "f63_k3_d3_t67"),
        (16, 16, 7, 3, 71, 0.5, "f44_k7_d3_t71"),
        (32, 32, 11, 5, 83, 1.0, "f44_k11_d5_t83"),
    ];
    let mut sb = WeightSlabBuilder::new();
    let mut packed = Vec::new();
    for &(c_in, c_out, k, dil, t_len, out_scale, name) in cases {
        let scale = 1.0 / ((c_in * k) as f32).sqrt();
        let w = rng.vec(c_out * c_in * k, scale);
        let bias = rng.vec(c_out, 0.25);
        let alpha: Vec<f32> = (0..c_in)
            .map(|c| {
                if c == 3 {
                    0.0
                } else {
                    0.5 + 0.1 * ((c % 7) as f32)
                }
            })
            .collect();
        let w_ref = if k == 3 {
            sb.push_wino_f63_u_f16(&w, c_out, c_in, k)
                .expect("wino f63")
        } else {
            sb.push_wino_f44_u_f16(&w, c_out, c_in, k)
                .expect("wino f44")
        };
        let b_ref = sb.push_f32_padded4(&bias).expect("push bias");
        let a_ref = sb.push_f32_padded4(&alpha).expect("push alpha");
        packed.push((
            w, bias, alpha, w_ref, b_ref, a_ref, c_in, c_out, k, dil, t_len, out_scale, name,
        ));
    }
    let slab = sb.upload(&ctx).expect("upload fused wino slab");
    let u_view = slab.w_view.as_ref().expect("w_view");

    for (w, bias, alpha, w_ref, b_ref, a_ref, c_in, c_out, k, dil, t_len, out_scale, name) in packed
    {
        use siren_core::gguf::quant::f32_to_f16;
        let c4 = (c_in / 4) as u32;
        let eps = 1e-5f32;
        let gamma = rng.vec(c_in, 0.3);
        let beta = rng.vec(c_in, 0.2);
        let mut gb = Vec::with_capacity(c_in * 2);
        gb.extend_from_slice(&gamma);
        gb.extend_from_slice(&beta);
        let gb_buf = ctx.upload_f32(&gb).expect("gb_buf");
        let stats_buf = ctx.alloc_device_buffer(c_in * 3 * 4).expect("stats_buf");

        let x_ct = rng.vec(c_in * t_len, 1.0);
        let x_tc = ct_to_tc_test(&x_ct, c_in, t_len);
        let x_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&x_tc))
            .expect("upload x16");
        let res_ct = rng.vec(c_out * t_len, 0.7);
        let res_tc = ct_to_tc_test(&res_ct, c_out, t_len);
        let res_buf = ctx
            .upload_bytes(&f32_to_f16_bytes_test(&res_tc))
            .expect("upload res16");
        let xt_buf = ctx.alloc_device_buffer(t_len * c_in * 2).expect("xt");
        let y_sep_buf = ctx.alloc_device_buffer(t_len * c_out * 2).expect("y_sep");
        let y_fused_buf = ctx.alloc_device_buffer(t_len * c_out * 2).expect("y_fused");

        let ws_c4 = VkComputePipelines::wino_scratch_c4_elems(t_len as u32, dil as u32, w_ref);
        let v_buf = ctx.alloc_device_buffer((ws_c4 * 8).max(64)).expect("v");
        let v_view = ctx
            .create_buffer_view(&v_buf, siren_vulkan::VK_FORMAT_R16G16B16A16_SFLOAT)
            .expect("v view");
        let m_buf = ctx.alloc_device_buffer((ws_c4 * 8).max(64)).expect("m");
        let mat_buf = if k == 3 { &mat_f63_buf } else { &mat_f44_buf };

        // Path 1: separate adain_tc4 -> unfused wino.
        let mut batch = ctx.begin_batch().expect("begin_batch sep");
        batch.barrier_transfer_to_compute();
        pipes
            .record_adain_tc4(
                &mut batch,
                &x_buf,
                &gb_buf,
                &slab.p_buf,
                &xt_buf,
                &dummy_buf,
                siren_vulkan::AdainTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: 0,
                    b_f32_off: c_in as u32,
                    a_f32_off: a_ref.f32_off,
                    mode: siren_vulkan::AdainMode::Snake,
                    eps,
                    leaky_alpha: 0.0,
                    act_fp16: true,
                },
            )
            .expect("record adain_tc4");
        batch.barrier_compute();
        pipes
            .record_conv1d_winograd_f16(
                &mut batch,
                u_view,
                mat_buf,
                &xt_buf,
                &v_buf,
                &v_view,
                &m_buf,
                &slab.p_buf,
                &y_sep_buf,
                &dummy_buf,
                siren_vulkan::WinoConv1dArgs {
                    t_len: t_len as u32,
                    dilation: dil as u32,
                    w_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    add_y: false,
                },
            )
            .expect("record wino sep");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit sep");

        // Path 2: 1-pass adain_stats -> fused wino (AdaIN + Snake + add_res * out_scale).
        let mut batch = ctx.begin_batch().expect("begin_batch fused");
        pipes
            .record_adain_stats_tc4(
                &mut batch,
                &x_buf,
                &gb_buf,
                &stats_buf,
                &dummy_buf,
                siren_vulkan::AdainStatsTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: 0,
                    b_f32_off: c_in as u32,
                    eps,
                    act_fp16: true,
                },
            )
            .expect("record adain_stats");
        batch.barrier_compute();
        pipes
            .record_conv1d_winograd_f16_fused(
                &mut batch,
                u_view,
                mat_buf,
                &x_buf,
                &v_buf,
                &v_view,
                &m_buf,
                &slab.p_buf,
                &y_fused_buf,
                &stats_buf,
                &slab.p_buf,
                &res_buf,
                &dummy_buf,
                siren_vulkan::WinoConv1dFusedArgs {
                    t_len: t_len as u32,
                    dilation: dil as u32,
                    w_ref,
                    b_f32_off: Some(b_ref.f32_off),
                    add_y: false,
                    fused_adain_alpha_off: Some(a_ref.f32_off),
                    add_res_scale: Some(out_scale),
                },
            )
            .expect("record wino fused");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit fused");

        let stats_got = ctx.download_f32(&stats_buf, c_in * 3).expect("stats dl");
        let y_sep_tc = download_act_tc(&ctx, &y_sep_buf, t_len * c_out, true);
        let y_fused_tc = download_act_tc(&ctx, &y_fused_buf, t_len * c_out, true);

        // Verify adain_stats exact values against CPU FP32 reference.
        let mut x_norm_ct = vec![0.0f32; c_in * t_len];
        for c in 0..c_in {
            let row = &x_ct[c * t_len..(c + 1) * t_len];
            let mu: f32 = row
                .iter()
                .map(|&v| f16_bits_to_f32_test(f32_to_f16(v)))
                .sum::<f32>()
                / (t_len as f32);
            let var: f32 = row
                .iter()
                .map(|&v| {
                    let d = f16_bits_to_f32_test(f32_to_f16(v)) - mu;
                    d * d
                })
                .sum::<f32>()
                / (t_len as f32);
            let scale = (1.0 + gamma[c]) / (var + eps).sqrt();
            let c4_i = c / 4;
            let lane = c % 4;
            let g_mu = stats_got[c4_i * 12 + lane];
            let g_sc = stats_got[c4_i * 12 + 4 + lane];
            let g_bi = stats_got[c4_i * 12 + 8 + lane];
            assert!((g_mu - mu).abs() < 1e-4, "{name} c={c} mu: {g_mu} vs {mu}");
            assert!(
                (g_sc - scale).abs() < 1e-4,
                "{name} c={c} scale: {g_sc} vs {scale}"
            );
            assert!(
                (g_bi - beta[c]).abs() < 1e-5,
                "{name} c={c} bias: {g_bi} vs {}",
                beta[c]
            );
            let a = alpha[c];
            let inv_a = if a.abs() >= 1e-12 { 1.0 / a } else { 0.0 };
            for t in 0..t_len {
                let xv = f16_bits_to_f32_test(f32_to_f16(row[t]));
                let y = (xv - mu) * scale + beta[c];
                let s = (a * y).sin();
                x_norm_ct[c * t_len + t] = y + s * s * inv_a;
            }
        }
        let pad = (k * dil - dil) / 2;
        let mut cpu_ct = vec![0.0f32; c_out * t_len];
        conv1d_f32(
            &pool,
            &x_norm_ct,
            c_in,
            t_len,
            &w,
            Some(&bias),
            c_out,
            k,
            Conv1dParams {
                stride: 1,
                padding: pad,
                dilation: dil,
                groups: 1,
            },
            &mut cpu_ct,
        );
        let cpu_add_ct: Vec<f32> = cpu_ct
            .iter()
            .zip(res_ct.iter())
            .map(|(&yv, &rv)| (yv + f16_bits_to_f32_test(f32_to_f16(rv))) * out_scale)
            .collect();

        // Compare fused against separate (+ residual add) and against CPU FP32 reference.
        let y_sep_add_tc: Vec<f32> = y_sep_tc
            .iter()
            .zip(res_tc.iter())
            .map(|(&yv, &rv)| (yv + f16_bits_to_f32_test(f32_to_f16(rv))) * out_scale)
            .collect();
        let diff_sep = max_abs_diff(&y_fused_tc, &y_sep_add_tc);
        let got_ct = tc_to_ct_test(&y_fused_tc, t_len, c_out);
        let diff_cpu = max_abs_diff(&got_ct, &cpu_add_ct);
        let r_cpu = pearson_r(&got_ct, &cpu_add_ct);

        ctx.destroy_buffer_view(v_view);
        ctx.free_buffer(m_buf);
        ctx.free_buffer(v_buf);
        ctx.free_buffer(y_fused_buf);
        ctx.free_buffer(y_sep_buf);
        ctx.free_buffer(xt_buf);
        ctx.free_buffer(res_buf);
        ctx.free_buffer(x_buf);
        ctx.free_buffer(stats_buf);
        ctx.free_buffer(gb_buf);

        assert!(
            diff_sep < 3e-2 && diff_cpu < 3e-2 && r_cpu > 0.999,
            "fused wino {name}: diff_sep={diff_sep} diff_cpu={diff_cpu} r_cpu={r_cpu}"
        );
    }

    slab.free(&ctx);
    ctx.free_buffer(dummy_buf);
    ctx.free_buffer(mat_f63_buf);
    ctx.free_buffer(mat_f44_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_adain_stats_rejects_undersized_stats_buf() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (adain_stats bounds)");
        return;
    };
    if !pipes.has_direct_tc4() {
        eprintln!("[gpu_kernels] SKIP: direct TC4 pipelines unavailable (adain_stats bounds)");
        pipes.destroy(&ctx);
        return;
    }
    let dummy_buf = ctx.alloc_device_buffer(64).expect("dummy");
    // Needs c4_cnt * 3 * 16 = 4 * 48 = 192 bytes; allocate only 160 bytes.
    let small_stats = ctx.alloc_device_buffer(160).expect("small_stats");
    let mut batch = ctx.begin_batch().expect("begin_batch");
    let err = pipes
        .record_adain_stats_tc4(
            &mut batch,
            &dummy_buf,
            &dummy_buf,
            &small_stats,
            &dummy_buf,
            siren_vulkan::AdainStatsTc4Args {
                c4_cnt: 4,
                t_len: 8,
                g_f32_off: 0,
                b_f32_off: 0,
                eps: 1e-5,
                act_fp16: false,
            },
        )
        .unwrap_err();
    assert_eq!(err.status, siren_core::SirenStatus::HardwareFailed);
    drop(batch);
    ctx.free_buffer(small_stats);
    ctx.free_buffer(dummy_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_ada_ln_concat_parity() {
    let Some((_gpu_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available (ada_ln_concat)");
        return;
    };
    let n_tok = 97usize;
    let dim = 512usize;
    let style_dim = 128usize;
    let n_cat = dim + style_dim;
    let eps = 1e-5f32;

    let mut rng = 0xA1B2_C3D4_E5F6_0718u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    let y: Vec<f32> = (0..n_tok * dim).map(|_| next_f32(2.5)).collect();
    let gb_off = 1024usize;
    let style_off = 3072usize;
    let mut gb_style = vec![0.0f32; style_off + style_dim];
    for i in 0..dim {
        gb_style[gb_off + i] = next_f32(0.5); // gamma
        gb_style[gb_off + dim + i] = next_f32(0.5); // beta
    }
    for s in 0..style_dim {
        gb_style[style_off + s] = next_f32(1.0);
    }

    let y_buf = ctx.upload_f32(&y).expect("upload y");
    let gb_buf = ctx.upload_f32(&gb_style).expect("upload gb_style");
    let out_buf = ctx
        .alloc_device_buffer(n_tok * n_cat * 4)
        .expect("alloc out");

    // flags == 0: pure concat
    {
        let mut batch = ctx.begin_batch().expect("begin_batch flags=0");
        batch.barrier_transfer_to_compute();
        pipes
            .record_ada_ln_concat(
                &mut batch,
                &y_buf,
                &gb_buf,
                &gb_buf,
                &out_buf,
                siren_vulkan::AdaLnConcatArgs {
                    n_tok: n_tok as u32,
                    dim: dim as u32,
                    style_dim: style_dim as u32,
                    gb_f32_off: 0,
                    style_f32_off: style_off as u32,
                    eps,
                    flags: 0,
                },
            )
            .expect("record_ada_ln_concat flags=0");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit flags=0");
        let got = ctx
            .download_f32(&out_buf, n_tok * n_cat)
            .expect("dl flags=0");
        let mut cpu = vec![0.0f32; n_tok * n_cat];
        for t in 0..n_tok {
            cpu[t * n_cat..t * n_cat + dim].copy_from_slice(&y[t * dim..(t + 1) * dim]);
            cpu[t * n_cat + dim..(t + 1) * n_cat]
                .copy_from_slice(&gb_style[style_off..style_off + style_dim]);
        }
        let max_abs = max_abs_diff(&got, &cpu);
        eprintln!("[gpu_kernels] ada_ln_concat flags=0 max_abs={max_abs:.3e}");
        assert!(max_abs == 0.0, "flags=0 expected exact copy, got {max_abs}");
    }

    // flags == 1: AdaLayerNorm + style concat
    {
        let mut batch = ctx.begin_batch().expect("begin_batch flags=1");
        batch.barrier_transfer_to_compute();
        pipes
            .record_ada_ln_concat(
                &mut batch,
                &y_buf,
                &gb_buf,
                &gb_buf,
                &out_buf,
                siren_vulkan::AdaLnConcatArgs {
                    n_tok: n_tok as u32,
                    dim: dim as u32,
                    style_dim: style_dim as u32,
                    gb_f32_off: gb_off as u32,
                    style_f32_off: style_off as u32,
                    eps,
                    flags: 1,
                },
            )
            .expect("record_ada_ln_concat flags=1");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit flags=1");
        let got = ctx
            .download_f32(&out_buf, n_tok * n_cat)
            .expect("dl flags=1");

        let mut normed = vec![0.0f32; n_tok * dim];
        siren_cpu::ops::ada_layer_norm_f32(
            &y,
            &gb_style[gb_off..gb_off + dim],
            &gb_style[gb_off + dim..gb_off + 2 * dim],
            n_tok,
            dim,
            eps,
            &mut normed,
        );
        let mut cpu = vec![0.0f32; n_tok * n_cat];
        for t in 0..n_tok {
            cpu[t * n_cat..t * n_cat + dim].copy_from_slice(&normed[t * dim..(t + 1) * dim]);
            cpu[t * n_cat + dim..(t + 1) * n_cat]
                .copy_from_slice(&gb_style[style_off..style_off + style_dim]);
        }
        let max_abs = max_abs_diff(&got, &cpu);
        eprintln!("[gpu_kernels] ada_ln_concat flags=1 max_abs={max_abs:.3e}");
        assert!(
            max_abs <= 1e-6,
            "flags=1 max_abs={max_abs:.3e} exceeds 1e-6"
        );
    }

    ctx.free_buffer(out_buf);
    ctx.free_buffer(gb_buf);
    ctx.free_buffer(y_buf);
    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_har_sinegen_and_stft_parity() {
    let Some((_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available");
        return;
    };

    const UPS: usize = 300;
    const HOP: usize = 5;
    const N_HARM: usize = 9;
    const N_FFT: usize = 20;
    const N_BINS: usize = 11;
    const SR: f32 = 24_000.0;

    let stft = siren_cpu::stft::StftPlan::new(N_FFT, HOP);

    let f16_to_f32 = |bits: u16| -> f32 {
        let sign = ((bits >> 15) & 1) as u32;
        let exp = ((bits >> 10) & 0x1F) as i32;
        let mant = (bits & 0x3FF) as u32;
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign << 31);
            }
            let val = (mant as f32) * 2.0f32.powi(-24);
            return if sign != 0 { -val } else { val };
        }
        if exp == 31 {
            return f32::NAN;
        }
        let f_exp = ((exp - 15 + 127) as u32) << 23;
        f32::from_bits((sign << 31) | f_exp | (mant << 13))
    };

    for n_f0 in [1usize, 736usize] {
        let n_wav = n_f0 * UPS;
        let n_har = n_wav / HOP + 1;
        let mut rng = Rng::new(0xC0C0_0000 ^ n_f0 as u64);

        // Mix voiced (>10 Hz, including high F0 so phase reaches > 100k rad at n_f0=736) and unvoiced frames.
        let f0: Vec<f32> = (0..n_f0)
            .map(|i| {
                if n_f0 == 1 || i % 7 != 0 {
                    180.0 + (i as f32 * 0.13).sin() * 90.0
                } else {
                    0.0
                }
            })
            .collect();
        let lin_w = rng.vec(N_HARM, 0.8);
        let lin_b = rng.next_f32(0.2);
        let mut lin_wb = [0.0f32; 16];
        lin_wb[..N_HARM].copy_from_slice(&lin_w);
        lin_wb[N_HARM] = lin_b;
        let ext_noise = rng.vec(n_wav * N_HARM, 1.0);

        let mut phase = vec![0.0f32; n_f0 * N_HARM];
        for h in 0..N_HARM {
            let mut cum = 0.0f32;
            let harm = (h + 1) as f32;
            for (i, &f) in f0.iter().enumerate() {
                let mut rad = f * harm / SR;
                rad -= rad.floor();
                cum += rad;
                phase[i * N_HARM + h] = cum * 2.0 * std::f32::consts::PI * UPS as f32;
            }
        }
        let max_phase = phase.iter().copied().fold(0.0f32, f32::max);

        // CPU reference.
        let mut cpu_src = vec![0.0f32; n_wav];
        let ups_f = UPS as f32;
        for t in 0..n_wav {
            let pos = ((t as f32 + 0.5) / ups_f - 0.5).max(0.0);
            let i0 = (pos as usize).min(n_f0 - 1);
            let i1 = (i0 + 1).min(n_f0 - 1);
            let frac = pos - i0 as f32;
            let uv = if f0[t / UPS] > 10.0 { 1.0f32 } else { 0.0f32 };
            let namp = uv * 0.003 + (1.0 - uv) * 0.1 / 3.0;
            let mut merged = lin_b;
            for h in 0..N_HARM {
                let ph = (1.0 - frac) * phase[i0 * N_HARM + h] + frac * phase[i1 * N_HARM + h];
                let nv = ext_noise[t * N_HARM + h];
                merged += lin_w[h] * (0.1 * ph.sin() * uv + namp * nv);
            }
            cpu_src[t] = merged.tanh();
        }
        let _ = stft.stft_mag_phase(&cpu_src);

        let f0_buf = ctx.upload_f32(&f0).expect("f0_buf");
        let phase_buf = ctx.upload_f32(&phase).expect("phase_buf");
        let lin_buf = ctx.upload_f32(&lin_wb).expect("lin_buf");
        let noise_buf = ctx.upload_f32(&ext_noise).expect("noise_buf");
        let dummy = ctx.alloc_device_only_buffer(64).expect("dummy");
        let src_buf = ctx.alloc_transfer_buffer(n_wav * 4).expect("src_buf");
        let row_buf = ctx.alloc_transfer_buffer(n_har * 22 * 4).expect("row_buf");
        let tc4_f32_buf = ctx
            .alloc_transfer_buffer(n_har * 6 * 16)
            .expect("tc4_f32_buf");
        let tc4_f16_buf = ctx
            .alloc_transfer_buffer(n_har * 6 * 8)
            .expect("tc4_f16_buf");

        let mut batch = ctx.begin_batch().expect("batch");
        batch.barrier_transfer_to_compute();
        pipes
            .record_har_sinegen(
                &mut batch,
                &f0_buf,
                &phase_buf,
                &lin_buf,
                &noise_buf,
                &src_buf,
                siren_vulkan::HarSineGenArgs {
                    n_f0: n_f0 as u32,
                    n_wav: n_wav as u32,
                    ups: UPS as u32,
                    seed: 42,
                    use_ext_noise: true,
                },
            )
            .expect("record_har_sinegen");
        batch.barrier_compute();
        pipes
            .record_har_stft(
                &mut batch,
                &src_buf,
                &row_buf,
                &dummy,
                &dummy,
                siren_vulkan::HarStftArgs {
                    n_wav: n_wav as u32,
                    n_har: n_har as u32,
                    to_tc4: false,
                    out_fp16: false,
                },
            )
            .expect("record_har_stft row");
        pipes
            .record_har_stft(
                &mut batch,
                &src_buf,
                &dummy,
                &tc4_f32_buf,
                &dummy,
                siren_vulkan::HarStftArgs {
                    n_wav: n_wav as u32,
                    n_har: n_har as u32,
                    to_tc4: true,
                    out_fp16: false,
                },
            )
            .expect("record_har_stft tc4 f32");
        pipes
            .record_har_stft(
                &mut batch,
                &src_buf,
                &dummy,
                &dummy,
                &tc4_f16_buf,
                siren_vulkan::HarStftArgs {
                    n_wav: n_wav as u32,
                    n_har: n_har as u32,
                    to_tc4: true,
                    out_fp16: true,
                },
            )
            .expect("record_har_stft tc4 f16");
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait().expect("submit har");

        let gpu_src = ctx.download_f32(&src_buf, n_wav).expect("dl src");
        let gpu_row = ctx.download_f32(&row_buf, n_har * 22).expect("dl row");
        let gpu_tc4_f32 = ctx
            .download_f32(&tc4_f32_buf, n_har * 24)
            .expect("dl tc4 f32");
        let gpu_tc4_f16_u32 = ctx
            .download_bytes(&tc4_f16_buf, n_har * 6 * 8)
            .expect("dl tc4 f16");

        let mut src_err = 0.0f32;
        let mut src_err_f64 = 0.0f32;
        let mut cpu_err_f64 = 0.0f32;
        let mut worst_src = (0usize, 0.0f32, 0.0f32, 0.0f32);
        let mut f64_src = vec![0.0f32; n_wav];
        for (idx, ((&g, &c), dst)) in gpu_src
            .iter()
            .zip(cpu_src.iter())
            .zip(f64_src.iter_mut())
            .enumerate()
        {
            let d = (g - c).abs();
            if d > src_err {
                src_err = d;
            }
            let pos_d = ((idx as f64 + 0.5) / UPS as f64 - 0.5).max(0.0);
            let i0_d = (pos_d as usize).min(n_f0 - 1);
            let i1_d = (i0_d + 1).min(n_f0 - 1);
            let frac_d = pos_d - i0_d as f64;
            let uv_d = if f0[idx / UPS] > 10.0 { 1.0f64 } else { 0.0f64 };
            let namp_d = uv_d * 0.003 + (1.0 - uv_d) * 0.1 / 3.0;
            let mut merged_d = lin_b as f64;
            for h in 0..N_HARM {
                let ph_d = phase[i0_d * N_HARM + h] as f64
                    + frac_d * (phase[i1_d * N_HARM + h] as f64 - phase[i0_d * N_HARM + h] as f64);
                merged_d += lin_w[h] as f64
                    * (0.1 * ph_d.sin() * uv_d + namp_d * ext_noise[idx * N_HARM + h] as f64);
            }
            let sd = merged_d.tanh() as f32;
            *dst = sd;
            let gd = (g - sd).abs();
            let cd = (c - sd).abs();
            if gd > src_err_f64 {
                src_err_f64 = gd;
                worst_src = (idx, c, g, sd);
            }
            if cd > cpu_err_f64 {
                cpu_err_f64 = cd;
            }
        }
        eprintln!(
            "[gpu_kernels] n_f0={n_f0} |gpu-f64|={src_err_f64:.3e} |cpu_f32-f64|={cpu_err_f64:.3e} |gpu-cpu_f32|={src_err:.3e} (worst gpu-f64 at t={}, cpu={}, gpu={}, f64={})",
            worst_src.0, worst_src.1, worst_src.2, worst_src.3,
        );
        let cpu_har = stft.stft_mag_phase(&f64_src);
        let mut mag_err = 0.0f32;
        let mut worst_mag = (0usize, 0usize, 0.0f32, 0.0f32);
        let mut ph_err = 0.0f32;
        let mut worst_ph = (0usize, 0usize, 0.0f32, 0.0f32);
        let mut tc4_f32_err = 0.0f32;
        let mut tc4_f16_err = 0.0f32;
        for fr in 0..n_har {
            let rb = fr * 22;
            let tb = fr * 24;
            for k in 0..N_BINS {
                let cm = cpu_har[rb + k];
                let gm = gpu_row[rb + k];
                let d = (cm - gm).abs();
                if d > mag_err {
                    mag_err = d;
                    worst_mag = (fr, k, cm, gm);
                }
                if cm > 1e-2 {
                    let mut dp = (gpu_row[rb + N_BINS + k] - cpu_har[rb + N_BINS + k]).abs();
                    if dp > std::f32::consts::PI {
                        dp = 2.0 * std::f32::consts::PI - dp;
                    }
                    if dp > ph_err {
                        ph_err = dp;
                        worst_ph = (fr, k, cpu_har[rb + N_BINS + k], gpu_row[rb + N_BINS + k]);
                    }
                }
            }
            for c in 0..22 {
                tc4_f32_err = tc4_f32_err.max((gpu_tc4_f32[tb + c] - gpu_row[rb + c]).abs());
                let byte_off = (fr * 24 + c) * 2;
                let hbits =
                    u16::from_le_bytes([gpu_tc4_f16_u32[byte_off], gpu_tc4_f16_u32[byte_off + 1]]);
                tc4_f16_err = tc4_f16_err.max((f16_to_f32(hbits) - gpu_row[rb + c]).abs());
            }
            assert_eq!(gpu_tc4_f32[tb + 22], 0.0);
            assert_eq!(gpu_tc4_f32[tb + 23], 0.0);
            for c in 22..24 {
                let byte_off = (fr * 24 + c) * 2;
                let hbits =
                    u16::from_le_bytes([gpu_tc4_f16_u32[byte_off], gpu_tc4_f16_u32[byte_off + 1]]);
                assert_eq!(hbits, 0);
            }
        }
        eprintln!(
            "[gpu_kernels] har n_f0={n_f0} max_phase={max_phase:.1} src_max={src_err:.3e} mag_max={mag_err:.3e} (fr={},k={},cpu={},gpu={}) ph_max={ph_err:.3e} (fr={},k={},cpu={},gpu={}) tc4_f32={tc4_f32_err:.3e} tc4_f16={tc4_f16_err:.3e}",
            worst_mag.0,
            worst_mag.1,
            worst_mag.2,
            worst_mag.3,
            worst_ph.0,
            worst_ph.1,
            worst_ph.2,
            worst_ph.3,
        );
        assert!(src_err_f64 <= 1e-4, "src_err_f64={src_err_f64:.3e}");
        assert!(mag_err <= 1e-4, "mag_err={mag_err:.3e}");
        assert!(ph_err <= 1e-3, "ph_err={ph_err:.3e}");
        assert_eq!(tc4_f32_err, 0.0, "tc4_f32 mismatch={tc4_f32_err:.3e}");
        assert!(tc4_f16_err <= 5e-3, "tc4_f16_err={tc4_f16_err:.3e}");

        // Also smoke-test built-in stateless PRNG (use_ext_noise = false) determinism + stats.
        let run_prng = |seed: u64| -> Vec<f32> {
            let mut b = ctx.begin_batch().expect("prng batch");
            b.barrier_transfer_to_compute();
            pipes
                .record_har_sinegen(
                    &mut b,
                    &f0_buf,
                    &phase_buf,
                    &lin_buf,
                    &dummy,
                    &src_buf,
                    siren_vulkan::HarSineGenArgs {
                        n_f0: n_f0 as u32,
                        n_wav: n_wav as u32,
                        ups: UPS as u32,
                        seed,
                        use_ext_noise: false,
                    },
                )
                .expect("record_har_sinegen prng");
            b.barrier_compute_to_transfer();
            b.submit_and_wait().expect("submit prng");
            ctx.download_f32(&src_buf, n_wav).expect("dl prng")
        };
        let p1 = run_prng(42);
        let p2 = run_prng(42);
        let p3 = run_prng(43);
        assert_eq!(p1, p2, "stateless PRNG must be deterministic for same seed");
        assert!(p1.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        if n_f0 == 736 {
            let diff_seeds = max_abs_diff(&p1, &p3);
            assert!(
                diff_seeds > 1e-3,
                "different seeds must produce different noise"
            );
        }

        ctx.free_buffer(tc4_f16_buf);
        ctx.free_buffer(tc4_f32_buf);
        ctx.free_buffer(row_buf);
        ctx.free_buffer(src_buf);
        ctx.free_buffer(dummy);
        ctx.free_buffer(noise_buf);
        ctx.free_buffer(lin_buf);
        ctx.free_buffer(phase_buf);
        ctx.free_buffer(f0_buf);
    }

    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}

#[test]
fn gpu_kernels_istft_idft_and_ola_parity() {
    let Some((_guard, ctx, pipes)) = open_test_ctx() else {
        eprintln!("[gpu_kernels] SKIP: no Vulkan GPU available");
        return;
    };

    let pool = siren_cpu::CpuPool::new(4);
    let plan = siren_cpu::stft::StftPlan::new(20, 5);
    let mut rng = Rng::new(0x157F_7A40_2026);

    for &n_frames in &[2usize, 37usize, 44_161usize] {
        let out_len = (n_frames - 1) * 5;
        let row_len = n_frames * 22;
        let tc4_len = n_frames * 24;
        let mut spec_row = vec![0.0f32; row_len];
        let mut spec_tc4 = vec![0.0f32; tc4_len];
        for fr in 0..n_frames {
            for k in 0..11 {
                // Keep log_mag realistic for both FP32 and FP16 tests (exp(-6..1)).
                let log_mag = rng.next_f32(3.5) - 2.5;
                let ph = rng.next_f32(std::f32::consts::PI);
                spec_row[fr * 22 + k] = log_mag;
                spec_row[fr * 22 + 11 + k] = ph;
                spec_tc4[fr * 24 + k] = log_mag;
                spec_tc4[fr * 24 + 11 + k] = ph;
            }
        }
        let spec_tc4_f16 = f32_to_f16_bytes_test(&spec_tc4);
        let spec_tc4_f16_dec: Vec<f32> = spec_tc4_f16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32_test(u16::from_le_bytes(*c)))
            .collect();
        let mut spec_row_f16_ref = vec![0.0f32; row_len];
        for fr in 0..n_frames {
            spec_row_f16_ref[fr * 22..(fr + 1) * 22]
                .copy_from_slice(&spec_tc4_f16_dec[fr * 24..fr * 24 + 22]);
        }

        let dummy = ctx.alloc_device_only_buffer(64).expect("dummy");
        let row_buf = ctx.alloc_transfer_buffer(row_len * 4).expect("row_buf");
        let tc4_f32_buf = ctx.alloc_transfer_buffer(tc4_len * 4).expect("tc4_f32_buf");
        let mut tc4_f16_buf = ctx.upload_bytes(&spec_tc4_f16).expect("up tc4 f16");
        let frames_buf = ctx
            .alloc_device_only_buffer(n_frames * 20 * 4)
            .expect("frames_buf");
        let pcm_buf = ctx.alloc_transfer_buffer(out_len * 4).expect("pcm_buf");

        for &logmag_sinphase in &[true, false] {
            let mut spec_lin_row = spec_row.clone();
            let mut spec_lin_tc4 = spec_tc4.clone();
            let mut spec_lin_row_f16 = spec_row_f16_ref.clone();
            if !logmag_sinphase {
                for fr in 0..n_frames {
                    for k in 0..11 {
                        let m = spec_row[fr * 22 + k].exp();
                        spec_lin_row[fr * 22 + k] = m;
                        spec_lin_tc4[fr * 24 + k] = m;
                        let m16 = spec_row_f16_ref[fr * 22 + k].exp();
                        spec_lin_row_f16[fr * 22 + k] = m16;
                    }
                }
                let lin_tc4_f16 = f32_to_f16_bytes_test(&spec_lin_tc4);
                let lin_tc4_f16_dec: Vec<f32> = lin_tc4_f16
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f16_bits_to_f32_test(u16::from_le_bytes(*c)))
                    .collect();
                for fr in 0..n_frames {
                    spec_lin_row_f16[fr * 22..(fr + 1) * 22]
                        .copy_from_slice(&lin_tc4_f16_dec[fr * 24..fr * 24 + 22]);
                }
                ctx.upload_f32_into(&row_buf, &spec_lin_row)
                    .expect("up lin row");
                ctx.upload_f32_into(&tc4_f32_buf, &spec_lin_tc4)
                    .expect("up lin tc4 f32");
                ctx.free_buffer(tc4_f16_buf);
                tc4_f16_buf = ctx.upload_bytes(&lin_tc4_f16).expect("up lin tc4 f16");
            } else {
                ctx.upload_f32_into(&row_buf, &spec_row).expect("up row");
                ctx.upload_f32_into(&tc4_f32_buf, &spec_tc4)
                    .expect("up tc4 f32");
                ctx.free_buffer(tc4_f16_buf);
                tc4_f16_buf = ctx.upload_bytes(&spec_tc4_f16).expect("up tc4 f16");
            }

            let cpu_ref = if logmag_sinphase {
                plan.istft_logmag_sinphase_par(&pool, &spec_row, n_frames)
            } else {
                plan.istft_mag_phase_par(&pool, &spec_lin_row, n_frames)
            };
            let cpu_ref_f16 = if logmag_sinphase {
                plan.istft_logmag_sinphase_par(&pool, &spec_row_f16_ref, n_frames)
            } else {
                plan.istft_mag_phase_par(&pool, &spec_lin_row_f16, n_frames)
            };

            let run_case = |from_tc4: bool, in_fp16: bool| -> Vec<f32> {
                let mut b = ctx.begin_batch().expect("istft batch");
                b.barrier_transfer_to_compute();
                pipes
                    .record_istft_idft(
                        &mut b,
                        if from_tc4 { &dummy } else { &row_buf },
                        if from_tc4 && !in_fp16 {
                            &tc4_f32_buf
                        } else {
                            &dummy
                        },
                        if from_tc4 && in_fp16 {
                            &tc4_f16_buf
                        } else {
                            &dummy
                        },
                        &frames_buf,
                        siren_vulkan::IstftIdftArgs {
                            n_frames: n_frames as u32,
                            from_tc4,
                            in_fp16,
                            logmag_sinphase,
                        },
                    )
                    .expect("record_istft_idft");
                b.barrier_compute();
                pipes
                    .record_istft_ola(
                        &mut b,
                        &frames_buf,
                        &pcm_buf,
                        siren_vulkan::IstftOlaArgs {
                            n_frames: n_frames as u32,
                            out_len: out_len as u32,
                        },
                    )
                    .expect("record_istft_ola");
                b.barrier_compute_to_transfer();
                b.submit_and_wait().expect("submit istft");
                ctx.download_f32(&pcm_buf, out_len).expect("dl pcm")
            };

            let gpu_row = run_case(false, false);
            let gpu_tc4_f32 = run_case(true, false);
            let gpu_tc4_f16 = run_case(true, true);

            let ma_row = max_abs_diff(&cpu_ref, &gpu_row);
            let ma_tc4_f32 = max_abs_diff(&cpu_ref, &gpu_tc4_f32);
            let ma_tc4_f16 = max_abs_diff(&cpu_ref_f16, &gpu_tc4_f16);
            let r_row = pearson_r(&cpu_ref, &gpu_row);
            eprintln!(
                "[gpu_kernels] istft n={n_frames} logmag={logmag_sinphase}: row_max={ma_row:.3e} r={r_row:.9} tc4_f32_max={ma_tc4_f32:.3e} tc4_f16_max={ma_tc4_f16:.3e}"
            );
            assert!(
                ma_row <= 1e-5,
                "row max_abs={ma_row} > 1e-5 (n={n_frames}, logmag={logmag_sinphase})"
            );
            assert!(
                ma_tc4_f32 <= 1e-5,
                "tc4 f32 max_abs={ma_tc4_f32} > 1e-5 (n={n_frames}, logmag={logmag_sinphase})"
            );
            assert!(
                ma_tc4_f16 <= 1e-5,
                "tc4 f16 max_abs={ma_tc4_f16} > 1e-5 (n={n_frames}, logmag={logmag_sinphase})"
            );
            assert!(
                (ma_row - ma_tc4_f32).abs() <= 1e-7,
                "row vs tc4 f32 should be bit-identical"
            );
        }

        ctx.free_buffer(pcm_buf);
        ctx.free_buffer(frames_buf);
        ctx.free_buffer(tc4_f16_buf);
        ctx.free_buffer(tc4_f32_buf);
        ctx.free_buffer(row_buf);
        ctx.free_buffer(dummy);
    }

    assert_eq!(ctx.live_buffer_allocated_bytes(), 0);
    pipes.destroy(&ctx);
}
