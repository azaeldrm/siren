// SPDX-License-Identifier: MIT

#![cfg(all(unix, not(target_os = "android")))]

use siren_cpu::conv::{
    Conv1dParams, ConvTranspose1dParams, conv_transpose1d_f32_plain, conv_transpose1d_out_len,
    conv1d_f32_plain, conv1d_out_len,
};
use siren_cpu::lstm::{LstmWeights, bilstm_f32_plain};
use siren_cpu::ops::{
    ada_layer_norm_f32_plain, adain_1d_f32_plain, gelu_tanh_inplace_plain, interleave_1d_plain,
    layer_norm_f32_plain, leaky_relu_inplace_plain, reflect_pad_1d_plain, snake_1d_inplace_plain,
};
use siren_hexagon::pack::{
    f16_to_f32, f32_to_f16_clamped, pack_hmx_bilstm_whh_f32, pack_hmx_conv1d_weights_f32,
    pack_hmx_convt1d_upsample_weights_f32, pack_hmx_gemm_weights_f32,
};
use siren_hexagon::wire::{
    SIREN_ERR_NONFINITE, SIREN_INIT_HMX_ENABLE, SIREN_KFLAG_ACT_F16, SIREN_KFLAG_ADD_RESIDUAL,
    SIREN_KFLAG_BROADCAST_B, SIREN_KFLAG_COMPUTE_STATS, SIREN_KFLAG_DCACHE_CLEAN,
    SIREN_KFLAG_FORCE_HVX, SIREN_KFLAG_FORCE_NO_UDMA, SIREN_KFLAG_LEAKY_RELU,
    SIREN_KFLAG_NO_B2_CONV, SIREN_KFLAG_NO_C3, SIREN_KFLAG_NO_FAST_KERNELS,
    SIREN_KFLAG_USE_PRECOMP_STATS, SIREN_OP_HMX_BIDIR_ATTN, SIREN_OP_HMX_CONV1D_F16,
    SIREN_OP_HMX_CONVT1D_UPS, SIREN_OP_HMX_GEMM_F16, SIREN_OP_HVX_ADA_LAYERNORM,
    SIREN_OP_HVX_ADAIN_1D, SIREN_OP_HVX_ADAIN_LEAKY_1D, SIREN_OP_HVX_ADAIN_SNAKE_1D,
    SIREN_OP_HVX_ADD_SCALE, SIREN_OP_HVX_BILSTM, SIREN_OP_HVX_CONCAT_CH,
    SIREN_OP_HVX_DW_CONVT1D_K3, SIREN_OP_HVX_GELU_TANH, SIREN_OP_HVX_INTERLEAVE_2X,
    SIREN_OP_HVX_LAYERNORM, SIREN_OP_HVX_LEAKY_RELU, SIREN_OP_HVX_REFLECT_PAD_1D, SIREN_OP_HVX_SIN,
    SIREN_OP_HVX_SNAKE_1D, SirenBiLstmDesc, SirenDspInitIn, SirenKernelIn, as_bytes,
    copy_bytes_to_f16, copy_bytes_to_f32, f16_slice_as_bytes, f32_slice_as_bytes,
};
use siren_hexagon::{
    BenchConfig, BenchSuite, HostSimTransport, fastrpc::DspTransport, run_npu_bench,
};

fn fill_det(seed: u32, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let u = ((s >> 8) as f32) * (1.0 / 8_388_608.0) - 1.0;
        out.push(u * scale);
    }
    out
}

fn ct_to_tc(x_ct: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t];
    for ch in 0..c {
        for ti in 0..t {
            out[ti * c + ch] = x_ct[ch * t + ti];
        }
    }
    out
}

fn tc_to_ct(x_tc: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t];
    for ti in 0..t {
        for ch in 0..c {
            out[ch * t + ti] = x_tc[ti * c + ch];
        }
    }
    out
}

fn upload_f32(t: &dyn DspTransport, data: &[f32]) -> Box<dyn siren_hexagon::DspSlab> {
    let mut slab = t.alloc_slab(data.len() * 4).unwrap();
    slab.as_mut_slice()[..data.len() * 4].copy_from_slice(f32_slice_as_bytes(data));
    slab.sync_for_device();
    slab
}

fn upload_f16(t: &dyn DspTransport, data: &[u16]) -> Box<dyn siren_hexagon::DspSlab> {
    let mut slab = t.alloc_slab(data.len() * 2).unwrap();
    slab.as_mut_slice()[..data.len() * 2].copy_from_slice(f16_slice_as_bytes(data));
    slab.sync_for_device();
    slab
}

fn read_f32(slab: &dyn siren_hexagon::DspSlab, len: usize) -> Vec<f32> {
    slab.sync_for_host();
    let mut out = vec![0.0f32; len];
    copy_bytes_to_f32(&slab.as_slice()[..len * 4], &mut out);
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn init_sim() -> HostSimTransport {
    let t = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: 8 * 1024 * 1024,
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };
    let out = t.init_dsp(&req).expect("init_dsp");
    assert_eq!(out.status, 0);
    t
}

#[test]
fn hmx_gemm_f16_matches_cpu_including_outliers_and_tiny_values() {
    let t = init_sim();
    let (m, k, n) = (37, 65, 67);
    let mut x = fill_det(11, m * k, 1.0);
    let mut w = fill_det(22, n * k, 0.25);
    let bias = fill_det(33, n, 0.5);

    // Inject large outliers (> 5000.0) and small values (1e-4).
    x[0] = 5500.0;
    x[k + 5] = -6000.0;
    x[2 * k + 1] = 1e-4;
    w[0] = 0.0001;
    w[3 * k + 7] = 5200.0;
    w[34 * k + 64] = -5100.0;

    let mut ref_y = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = bias[c] as f64;
            for j in 0..k {
                acc += (x[r * k + j] as f64) * (w[c * k + j] as f64);
            }
            ref_y[r * n + c] = acc as f32;
        }
    }

    let (w_tiles, sw) = pack_hmx_gemm_weights_f32(&w, n, k);
    let a_slab = upload_f32(&t, &x);
    let x_h: Vec<u16> = x.iter().map(|&v| f32_to_f16_clamped(v)).collect();
    let a16_slab = upload_f16(&t, &x_h);
    let w_slab = upload_f16(&t, &w_tiles);
    let sw_slab = upload_f32(&t, &sw);
    let b_slab = upload_f32(&t, &bias);
    let out_slab = t.alloc_slab(m * n * 4).unwrap();
    out_slab.sync_for_device();

    for flags in [0u32, SIREN_KFLAG_FORCE_NO_UDMA, SIREN_KFLAG_FORCE_HVX] {
        let req = SirenKernelIn {
            op: SIREN_OP_HMX_GEMM_F16,
            flags,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            a_va: a_slab.dsp_va(),
            b_va: w_slab.dsp_va(),
            c_va: sw_slab.dsp_va(),
            d_va: b_slab.dsp_va(),
            out_va: out_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        let out = t.run_kernel(&req).unwrap();
        assert_eq!(out.status, 0, "gemm flags={flags}");
        let got = read_f32(out_slab.as_ref(), m * n);
        let max_rel = ref_y
            .iter()
            .zip(got.iter())
            .map(|(&r, &g)| (r - g).abs() / (r.abs().max(1.0)))
            .fold(0.0f32, f32::max);
        assert!(max_rel < 2e-2, "gemm flags={flags} max_rel={max_rel}");
    }

    // FP16 activations path
    let out16_slab = t.alloc_slab(m * n * 2).unwrap();
    out16_slab.sync_for_device();
    let req16 = SirenKernelIn {
        op: SIREN_OP_HMX_GEMM_F16,
        flags: SIREN_KFLAG_ACT_F16,
        m: m as u32,
        n: n as u32,
        k: k as u32,
        a_va: a16_slab.dsp_va(),
        b_va: w_slab.dsp_va(),
        c_va: sw_slab.dsp_va(),
        d_va: b_slab.dsp_va(),
        out_va: out16_slab.dsp_va(),
        ..SirenKernelIn::default()
    };
    let out16 = t.run_kernel(&req16).unwrap();
    assert_eq!(out16.status, 0);
    out16_slab.sync_for_host();
    let mut got_h = vec![0u16; m * n];
    copy_bytes_to_f16(&out16_slab.as_slice()[..m * n * 2], &mut got_h);
    let got16: Vec<f32> = got_h.into_iter().map(f16_to_f32).collect();
    let max_rel16 = ref_y
        .iter()
        .zip(got16.iter())
        .map(|(&r, &g)| (r - g).abs() / (r.abs().max(1.0)))
        .fold(0.0f32, f32::max);
    assert!(max_rel16 < 2e-2, "gemm f16 max_rel={max_rel16}");
    t.shutdown_dsp();
}

#[test]
fn hmx_conv1d_and_convt1d_upsample_match_cpu() {
    let t = init_sim();

    // Direct Conv1d
    let (t_in, c_in, c_out, kernel, stride, pad, dilation) = (35, 36, 34, 5, 1, 4, 2);
    let params = Conv1dParams {
        stride,
        padding: pad,
        dilation,
        groups: 1,
    };
    let t_out = conv1d_out_len(t_in, kernel, stride, pad, dilation).unwrap();
    let x_ct = fill_det(101, c_in * t_in, 0.5);
    let w_oik = fill_det(102, c_out * c_in * kernel, 0.15);
    let bias = fill_det(103, c_out, 0.2);
    let mut ref_ct = vec![0.0f32; c_out * t_out];
    conv1d_f32_plain(
        &x_ct,
        c_in,
        t_in,
        &w_oik,
        Some(&bias),
        c_out,
        kernel,
        params,
        &mut ref_ct,
    );
    let x_tc = ct_to_tc(&x_ct, c_in, t_in);
    let ref_tc = ct_to_tc(&ref_ct, c_out, t_out);
    let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w_oik, c_out, c_in, kernel);

    let x_slab = upload_f32(&t, &x_tc);
    let w_slab = upload_f16(&t, &w_tiles);
    let sw_slab = upload_f32(&t, &sw);
    let b_slab = upload_f32(&t, &bias);
    let out_slab = t.alloc_slab(t_out * c_out * 4).unwrap();
    out_slab.sync_for_device();
    let conv_req = SirenKernelIn {
        op: SIREN_OP_HMX_CONV1D_F16,
        m: t_in as u32,
        n: c_out as u32,
        k: c_in as u32,
        kernel: kernel as u32,
        stride: stride as u32,
        pad: pad as u32,
        dilation: dilation as u32,
        groups: 1,
        a_va: x_slab.dsp_va(),
        b_va: w_slab.dsp_va(),
        c_va: sw_slab.dsp_va(),
        d_va: b_slab.dsp_va(),
        out_va: out_slab.dsp_va(),
        ..SirenKernelIn::default()
    };
    let conv_out = t.run_kernel(&conv_req).unwrap();
    assert_eq!(conv_out.status, 0);
    let got_tc = read_f32(out_slab.as_ref(), t_out * c_out);
    let err = max_abs_diff(&ref_tc, &got_tc);
    assert!(err < 5e-2, "conv1d max_abs_err={err}");

    // Fused Upsampling ConvTranspose1d (K = 2 * stride, pad = stride / 2)
    let (u_t_in, u_c_in, u_c_out, u_stride) = (17, 34, 32, 2);
    let u_kernel = 2 * u_stride;
    let u_pad = u_stride / 2;
    let u_params = ConvTranspose1dParams {
        stride: u_stride,
        padding: u_pad,
        output_padding: 0,
        dilation: 1,
        groups: 1,
    };
    let u_t_out = conv_transpose1d_out_len(u_t_in, u_kernel, u_stride, u_pad, 0, 1).unwrap();
    let ux_ct = fill_det(201, u_c_in * u_t_in, 0.5);
    let uw_iok = fill_det(202, u_c_in * u_c_out * u_kernel, 0.15);
    let ubias = fill_det(203, u_c_out, 0.1);
    let mut uref_ct = vec![0.0f32; u_c_out * u_t_out];
    conv_transpose1d_f32_plain(
        &ux_ct,
        u_c_in,
        u_t_in,
        &uw_iok,
        Some(&ubias),
        u_c_out,
        u_kernel,
        u_params,
        &mut uref_ct,
    );
    let ux_tc = ct_to_tc(&ux_ct, u_c_in, u_t_in);
    let uref_tc = ct_to_tc(&uref_ct, u_c_out, u_t_out);
    let (uw_tiles, usw) = pack_hmx_convt1d_upsample_weights_f32(&uw_iok, u_c_in, u_c_out, u_kernel);

    let ux_slab = upload_f32(&t, &ux_tc);
    let uw_slab = upload_f16(&t, &uw_tiles);
    let usw_slab = upload_f32(&t, &usw);
    let ub_slab = upload_f32(&t, &ubias);
    let uout_slab = t.alloc_slab(u_t_out * u_c_out * 4).unwrap();
    uout_slab.sync_for_device();
    let up_req = SirenKernelIn {
        op: SIREN_OP_HMX_CONVT1D_UPS,
        m: u_t_in as u32,
        n: u_c_out as u32,
        k: u_c_in as u32,
        kernel: u_kernel as u32,
        stride: u_stride as u32,
        pad: u_pad as u32,
        dilation: 1,
        groups: 1,
        a_va: ux_slab.dsp_va(),
        b_va: uw_slab.dsp_va(),
        c_va: usw_slab.dsp_va(),
        d_va: ub_slab.dsp_va(),
        out_va: uout_slab.dsp_va(),
        ..SirenKernelIn::default()
    };
    let up_out = t.run_kernel(&up_req).unwrap();
    assert_eq!(up_out.status, 0);
    let ugot_tc = read_f32(uout_slab.as_ref(), u_t_out * u_c_out);
    let uerr = max_abs_diff(&uref_tc, &ugot_tc);
    assert!(uerr < 5e-2, "convt1d_ups max_abs_err={uerr}");
    t.shutdown_dsp();
}

#[test]
fn hmx_bidir_attn_matches_reference() {
    let t = init_sim();
    let (seq, n_heads, hd) = (19, 2, 16);
    let d = n_heads * hd;
    let q = fill_det(301, seq * d, 0.5);
    let k = fill_det(302, seq * d, 0.5);
    let v = fill_det(303, seq * d, 0.5);

    let scale = 1.0 / (hd as f64).sqrt();
    let mut ref_out = vec![0.0f32; seq * d];
    for h in 0..n_heads {
        for qi in 0..seq {
            let mut scores = vec![0.0f64; seq];
            let mut mx = f64::NEG_INFINITY;
            for ki in 0..seq {
                let mut dot = 0.0f64;
                for j in 0..hd {
                    dot += (q[qi * d + h * hd + j] as f64) * (k[ki * d + h * hd + j] as f64);
                }
                scores[ki] = dot * scale;
                if scores[ki] > mx {
                    mx = scores[ki];
                }
            }
            let mut sum = 0.0f64;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            for j in 0..hd {
                let mut acc = 0.0f64;
                for ki in 0..seq {
                    acc += (scores[ki] / sum) * (v[ki * d + h * hd + j] as f64);
                }
                ref_out[qi * d + h * hd + j] = acc as f32;
            }
        }
    }

    let q_slab = upload_f32(&t, &q);
    let k_slab = upload_f32(&t, &k);
    let v_slab = upload_f32(&t, &v);
    let o_slab = t.alloc_slab(seq * d * 4).unwrap();
    o_slab.sync_for_device();
    let req = SirenKernelIn {
        op: SIREN_OP_HMX_BIDIR_ATTN,
        m: seq as u32,
        groups: n_heads as u32,
        head_dim: hd as u32,
        a_va: q_slab.dsp_va(),
        b_va: k_slab.dsp_va(),
        c_va: v_slab.dsp_va(),
        out_va: o_slab.dsp_va(),
        ..SirenKernelIn::default()
    };
    let out = t.run_kernel(&req).unwrap();
    assert_eq!(out.status, 0);
    let got = read_f32(o_slab.as_ref(), seq * d);
    let err = max_abs_diff(&ref_out, &got);
    assert!(err < 1e-2, "bidir_attn max_abs_err={err}");
    t.shutdown_dsp();
}

#[test]
fn hvx_vector_ops_match_cpu_reference() {
    let t = init_sim();

    // LayerNorm (opcode 6)
    let (rows, dim, eps) = (17, 64, 1e-5f32);
    let mut x = fill_det(401, rows * dim, 2.0);
    x[0] = 5200.0;
    x[dim + 3] = 1e-4;
    let gamma = fill_det(402, dim, 1.0);
    let beta = fill_det(403, dim, 0.5);
    let mut ref_ln = vec![0.0f32; rows * dim];
    layer_norm_f32_plain(&x, Some(&gamma), Some(&beta), rows, dim, eps, &mut ref_ln);
    let xs = upload_f32(&t, &x);
    let gs = upload_f32(&t, &gamma);
    let bs = upload_f32(&t, &beta);
    let os = t.alloc_slab(rows * dim * 4).unwrap();
    os.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_LAYERNORM,
            m: rows as u32,
            n: dim as u32,
            fparam0: eps,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let err = max_abs_diff(&ref_ln, &read_f32(os.as_ref(), rows * dim));
    assert!(err < 1e-3, "layernorm max_abs_err={err}");

    // AdaLayerNorm (opcode 7)
    let mut ref_adaln = vec![0.0f32; rows * dim];
    ada_layer_norm_f32_plain(&x, &gamma, &beta, rows, dim, eps, &mut ref_adaln);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADA_LAYERNORM,
            m: rows as u32,
            n: dim as u32,
            fparam0: eps,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let err = max_abs_diff(&ref_adaln, &read_f32(os.as_ref(), rows * dim));
    assert!(err < 1e-3, "ada_layernorm max_abs_err={err}");

    // AdaIN 1D (opcode 8): [T, C] on DSP, [C, T] in siren-cpu
    let (seq, ch) = (35, 32);
    let x_ct = fill_det(501, ch * seq, 2.0);
    let g_c = fill_det(502, ch, 1.0);
    let b_c = fill_det(503, ch, 0.5);
    let mut ref_adain_ct = vec![0.0f32; ch * seq];
    adain_1d_f32_plain(&x_ct, &g_c, &b_c, ch, seq, eps, &mut ref_adain_ct);
    let xs = upload_f32(&t, &ct_to_tc(&x_ct, ch, seq));
    let gs = upload_f32(&t, &g_c);
    let bs = upload_f32(&t, &b_c);
    let os = t.alloc_slab(seq * ch * 4).unwrap();
    os.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_1D,
            m: seq as u32,
            n: ch as u32,
            fparam0: eps,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_ct = tc_to_ct(&read_f32(os.as_ref(), seq * ch), seq, ch);
    let err = max_abs_diff(&ref_adain_ct, &got_ct);
    assert!(err < 1e-3, "adain_1d max_abs_err={err}");

    // Snake 1D (opcode 9)
    let alpha_c: Vec<f32> = fill_det(601, ch, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    let mut ref_snake_ct = x_ct.clone();
    snake_1d_inplace_plain(&mut ref_snake_ct, &alpha_c, ch, seq);
    let as_ = upload_f32(&t, &alpha_c);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_SNAKE_1D,
            m: seq as u32,
            n: ch as u32,
            a_va: xs.dsp_va(),
            b_va: as_.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_ct = tc_to_ct(&read_f32(os.as_ref(), seq * ch), seq, ch);
    let err = max_abs_diff(&ref_snake_ct, &got_ct);
    assert!(err < 5e-3, "snake_1d max_abs_err={err}");

    // LeakyReLU (opcode 10)
    let n_elem = 257usize;
    let vx = fill_det(701, n_elem, 4.0);
    let mut ref_lr = vx.clone();
    leaky_relu_inplace_plain(&mut ref_lr, 0.2);
    let vxs = upload_f32(&t, &vx);
    let vos = t.alloc_slab(n_elem * 4).unwrap();
    vos.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_LEAKY_RELU,
            m: n_elem as u32,
            fparam0: 0.2,
            a_va: vxs.dsp_va(),
            out_va: vos.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    assert!(max_abs_diff(&ref_lr, &read_f32(vos.as_ref(), n_elem)) < 1e-6);

    // GELU tanh (opcode 11)
    let mut ref_gelu = vx.clone();
    gelu_tanh_inplace_plain(&mut ref_gelu);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_GELU_TANH,
            m: n_elem as u32,
            a_va: vxs.dsp_va(),
            out_va: vos.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let err = max_abs_diff(&ref_gelu, &read_f32(vos.as_ref(), n_elem));
    assert!(err < 1e-3, "gelu_tanh max_abs_err={err}");

    // ReflectPad 1D (opcode 12)
    let (pl, pr) = (3, 4);
    let mut ref_rp_ct = vec![0.0f32; ch * (seq + pl + pr)];
    reflect_pad_1d_plain(&x_ct, ch, seq, pl, pr, &mut ref_rp_ct);
    let rpos = t.alloc_slab((seq + pl + pr) * ch * 4).unwrap();
    rpos.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_REFLECT_PAD_1D,
            m: seq as u32,
            n: ch as u32,
            pad: pl as u32,
            dilation: pr as u32,
            a_va: xs.dsp_va(),
            out_va: rpos.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_rp_ct = tc_to_ct(
        &read_f32(rpos.as_ref(), (seq + pl + pr) * ch),
        seq + pl + pr,
        ch,
    );
    assert!(max_abs_diff(&ref_rp_ct, &got_rp_ct) < 1e-6);

    // Interleave 2x (opcode 13): DSP computes out[2*t] = out[2*t+1] = x[t] (nearest 2x repeat).
    let a_ct = fill_det(801, ch * seq, 1.0);
    let mut ref_il_ct = vec![0.0f32; ch * seq * 2];
    interleave_1d_plain(&a_ct, &a_ct, ch, seq, &mut ref_il_ct);
    let as_il = upload_f32(&t, &ct_to_tc(&a_ct, ch, seq));
    let ilos = t.alloc_slab(2 * seq * ch * 4).unwrap();
    ilos.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_INTERLEAVE_2X,
            m: seq as u32,
            n: ch as u32,
            a_va: as_il.dsp_va(),
            out_va: ilos.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_il_ct = tc_to_ct(&read_f32(ilos.as_ref(), 2 * seq * ch), 2 * seq, ch);
    assert!(max_abs_diff(&ref_il_ct, &got_il_ct) < 1e-6);

    // Depthwise ConvTranspose1d k=3, stride=2, pad=1, output_padding=1 (opcode 14)
    let dw_params = ConvTranspose1dParams {
        stride: 2,
        padding: 1,
        output_padding: 1,
        dilation: 1,
        groups: ch,
    };
    let dw_t_out = conv_transpose1d_out_len(seq, 3, 2, 1, 1, 1).unwrap();
    let dw_w = fill_det(901, ch * 3, 0.5);
    let dw_b = fill_det(902, ch, 0.25);
    let mut ref_dw_ct = vec![0.0f32; ch * dw_t_out];
    conv_transpose1d_f32_plain(
        &x_ct,
        ch,
        seq,
        &dw_w,
        Some(&dw_b),
        ch,
        3,
        dw_params,
        &mut ref_dw_ct,
    );
    let dw_ws = upload_f32(&t, &dw_w);
    let dw_bs = upload_f32(&t, &dw_b);
    let dw_os = t.alloc_slab(dw_t_out * ch * 4).unwrap();
    dw_os.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_DW_CONVT1D_K3,
            m: seq as u32,
            n: ch as u32,
            kernel: 3,
            stride: 2,
            pad: 1,
            groups: ch as u32,
            a_va: xs.dsp_va(),
            b_va: dw_ws.dsp_va(),
            d_va: dw_bs.dsp_va(),
            out_va: dw_os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_dw_ct = tc_to_ct(&read_f32(dw_os.as_ref(), dw_t_out * ch), dw_t_out, ch);
    let err = max_abs_diff(&ref_dw_ct, &got_dw_ct);
    assert!(err < 1e-4, "dw_convt1d_k3 max_abs_err={err}");

    // Sin (opcode 15)
    let sx = fill_det(1001, n_elem, 20.0);
    let ref_sin: Vec<f32> = sx.iter().map(|&v| v.sin()).collect();
    let sxs = upload_f32(&t, &sx);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_SIN,
            m: n_elem as u32,
            a_va: sxs.dsp_va(),
            out_va: vos.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let err = max_abs_diff(&ref_sin, &read_f32(vos.as_ref(), n_elem));
    assert!(err < 1e-3, "sin max_abs_err={err}");

    t.shutdown_dsp();
}

#[test]
fn vtcm_staged_conv1d_dilations_epilogue_and_stats() {
    let t = init_sim();
    let slope = 0.1f32;
    let configs: &[(usize, usize, usize, usize, usize, usize, usize)] = &[
        (40, 32, 32, 3, 1, 1, 1),
        (48, 32, 64, 5, 1, 6, 3),
        (60, 32, 32, 7, 1, 15, 5),
        (44, 34, 34, 5, 2, 4, 2),
    ];

    for (idx, &(t_in, c_in, c_out, kernel, stride, pad, dilation)) in configs.iter().enumerate() {
        let params = Conv1dParams {
            stride,
            padding: pad,
            dilation,
            groups: 1,
        };
        let t_out = conv1d_out_len(t_in, kernel, stride, pad, dilation).unwrap();
        let x_ct = fill_det(1200 + idx as u32 * 10, c_in * t_in, 0.5);
        let w_oik = fill_det(1201 + idx as u32 * 10, c_out * c_in * kernel, 0.12);
        let bias = fill_det(1202 + idx as u32 * 10, c_out, 0.1);
        let res_ct = fill_det(1203 + idx as u32 * 10, c_out * t_out, 0.25);

        let mut ref_ct = vec![0.0f32; c_out * t_out];
        conv1d_f32_plain(
            &x_ct,
            c_in,
            t_in,
            &w_oik,
            Some(&bias),
            c_out,
            kernel,
            params,
            &mut ref_ct,
        );
        let mut ref_tc = ct_to_tc(&ref_ct, c_out, t_out);
        let res_tc = ct_to_tc(&res_ct, c_out, t_out);
        for (y, r) in ref_tc.iter_mut().zip(res_tc.iter()) {
            let v = *y + *r;
            *y = if v > 0.0 { v } else { v * slope };
        }
        let mut ref_sum = vec![0.0f32; c_out];
        let mut ref_sq = vec![0.0f32; c_out];
        for ti in 0..t_out {
            for oc in 0..c_out {
                let v = ref_tc[ti * c_out + oc];
                ref_sum[oc] += v;
                ref_sq[oc] += v * v;
            }
        }

        let x_tc = ct_to_tc(&x_ct, c_in, t_in);
        let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w_oik, c_out, c_in, kernel);
        let xs = upload_f32(&t, &x_tc);
        let ws = upload_f16(&t, &w_tiles);
        let sws = upload_f32(&t, &sw);
        let bs = upload_f32(&t, &bias);
        let rs = upload_f32(&t, &res_tc);
        let ss = t.alloc_slab(2 * c_out * 4).unwrap();
        let os = t.alloc_slab(t_out * c_out * 4).unwrap();
        ss.sync_for_device();
        os.sync_for_device();

        let req = SirenKernelIn {
            op: SIREN_OP_HMX_CONV1D_F16,
            flags: SIREN_KFLAG_ADD_RESIDUAL | SIREN_KFLAG_LEAKY_RELU | SIREN_KFLAG_COMPUTE_STATS,
            m: t_in as u32,
            n: c_out as u32,
            k: c_in as u32,
            kernel: kernel as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: dilation as u32,
            groups: 1,
            fparam1: slope,
            a_va: xs.dsp_va(),
            b_va: ws.dsp_va(),
            c_va: sws.dsp_va(),
            d_va: bs.dsp_va(),
            e_va: rs.dsp_va(),
            f_va: ss.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        };
        let out = t.run_kernel(&req).unwrap();
        assert_eq!(out.status, 0, "conv1d cfg {idx}");
        assert_eq!(out.out_t, t_out as u32);
        let got_tc = read_f32(os.as_ref(), t_out * c_out);
        let err = max_abs_diff(&ref_tc, &got_tc);
        assert!(err < 5e-2, "conv1d cfg {idx} max_abs_err={err}");

        let got_stats = read_f32(ss.as_ref(), 2 * c_out);
        let err_s = max_abs_diff(&ref_sum, &got_stats[..c_out]);
        let err_q = max_abs_diff(&ref_sq, &got_stats[c_out..]);
        assert!(
            err_s < 5e-2 * (t_out as f32).sqrt() && err_q < 2e-1 * (t_out as f32).sqrt(),
            "conv1d stats cfg {idx} err_s={err_s} err_q={err_q}"
        );
    }

    t.shutdown_dsp();
}

#[test]
fn parallel_ola_convt1d_multi_batch_matches_cpu() {
    let t = init_sim();
    let (t_in, c_in, c_out, stride) = (70, 32, 32, 4);
    let kernel = 2 * stride;
    let pad = stride / 2;
    let params = ConvTranspose1dParams {
        stride,
        padding: pad,
        output_padding: 0,
        dilation: 1,
        groups: 1,
    };
    let t_out = conv_transpose1d_out_len(t_in, kernel, stride, pad, 0, 1).unwrap();
    let x_ct = fill_det(1401, c_in * t_in, 0.5);
    let w_iok = fill_det(1402, c_in * c_out * kernel, 0.12);
    let bias = fill_det(1403, c_out, 0.1);
    let mut ref_ct = vec![0.0f32; c_out * t_out];
    conv_transpose1d_f32_plain(
        &x_ct,
        c_in,
        t_in,
        &w_iok,
        Some(&bias),
        c_out,
        kernel,
        params,
        &mut ref_ct,
    );
    let ref_tc = ct_to_tc(&ref_ct, c_out, t_out);
    let x_tc = ct_to_tc(&x_ct, c_in, t_in);
    let (w_tiles, sw) = pack_hmx_convt1d_upsample_weights_f32(&w_iok, c_in, c_out, kernel);

    let xs = upload_f32(&t, &x_tc);
    let ws = upload_f16(&t, &w_tiles);
    let sws = upload_f32(&t, &sw);
    let bs = upload_f32(&t, &bias);
    let os = t.alloc_slab(t_out * c_out * 4).unwrap();
    os.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HMX_CONVT1D_UPS,
            m: t_in as u32,
            n: c_out as u32,
            k: c_in as u32,
            kernel: kernel as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            groups: 1,
            a_va: xs.dsp_va(),
            b_va: ws.dsp_va(),
            c_va: sws.dsp_va(),
            d_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_tc = read_f32(os.as_ref(), t_out * c_out);
    let err = max_abs_diff(&ref_tc, &got_tc);
    assert!(err < 5e-2, "convt1d_ups 70-frame max_abs_err={err}");
    t.shutdown_dsp();
}

#[test]
fn fused_adain_snake_leaky_precomp_stats_add_scale_and_concat_match_cpu() {
    let t = init_sim();
    let eps = 1e-5f32;
    let slope = 0.2f32;
    let (seq, ch) = (48, 37);

    // High-mean cancellation edge case: mean = 1000.0, std ~ 1.0
    let mut x_ct = fill_det(1501, ch * seq, 1.5);
    for v in &mut x_ct {
        *v += 1000.0;
    }
    let g_c = fill_det(1502, ch, 0.5);
    let b_c = fill_det(1503, ch, 0.25);
    let mut alpha_c: Vec<f32> = fill_det(1504, ch, 1.0)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    alpha_c[3] = 1e-15; // tiny |alpha| < 1e-12 guard

    let mut stats = vec![0.0f32; 2 * ch];
    for c in 0..ch {
        let mut s = 0.0f64;
        let mut q = 0.0f64;
        for ti in 0..seq {
            let v = x_ct[c * seq + ti] as f64;
            s += v;
            q += v * v;
        }
        stats[c] = s as f32;
        stats[ch + c] = q as f32;
    }

    let mut ref_adain_ct = vec![0.0f32; ch * seq];
    adain_1d_f32_plain(&x_ct, &g_c, &b_c, ch, seq, eps, &mut ref_adain_ct);
    let mut ref_adain_snake_ct = ref_adain_ct.clone();
    snake_1d_inplace_plain(&mut ref_adain_snake_ct, &alpha_c, ch, seq);
    let mut ref_adain_leaky_ct = ref_adain_ct.clone();
    leaky_relu_inplace_plain(&mut ref_adain_leaky_ct, slope);

    let x_tc = ct_to_tc(&x_ct, ch, seq);
    let mut ref_snake_tc = x_tc.clone();
    let mut ref_snake_ct = x_ct.clone();
    snake_1d_inplace_plain(&mut ref_snake_ct, &alpha_c, ch, seq);
    ref_snake_tc.copy_from_slice(&ct_to_tc(&ref_snake_ct, ch, seq));

    let xs = upload_f32(&t, &x_tc);
    let gs = upload_f32(&t, &g_c);
    let bs = upload_f32(&t, &b_c);
    let as_ = upload_f32(&t, &alpha_c);
    let st_s = upload_f32(&t, &stats);
    let os = t.alloc_slab(seq * ch * 4).unwrap();
    os.sync_for_device();

    // AdaIN1d 2-pass & precomp stats (cancellation edge case)
    for flags in [0u32, SIREN_KFLAG_USE_PRECOMP_STATS] {
        let out = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HVX_ADAIN_1D,
                flags,
                m: seq as u32,
                n: ch as u32,
                fparam0: eps,
                a_va: xs.dsp_va(),
                b_va: gs.dsp_va(),
                c_va: bs.dsp_va(),
                f_va: if flags != 0 { st_s.dsp_va() } else { 0 },
                out_va: os.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(out.status, 0);
        let got_ct = tc_to_ct(&read_f32(os.as_ref(), seq * ch), seq, ch);
        let err = max_abs_diff(&ref_adain_ct, &got_ct);
        assert!(err < 5e-3, "adain cancel flags={flags} max_abs_err={err}");
    }

    // Snake1d with tiny alpha
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_SNAKE_1D,
            m: seq as u32,
            n: ch as u32,
            a_va: xs.dsp_va(),
            b_va: as_.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got_tc = read_f32(os.as_ref(), seq * ch);
    assert!(max_abs_diff(&ref_snake_tc, &got_tc) < 5e-3);

    // Fused AdaIN + Snake1d with & without precomp stats
    for flags in [0u32, SIREN_KFLAG_USE_PRECOMP_STATS] {
        let out = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HVX_ADAIN_SNAKE_1D,
                flags,
                m: seq as u32,
                n: ch as u32,
                fparam0: eps,
                a_va: xs.dsp_va(),
                b_va: gs.dsp_va(),
                c_va: bs.dsp_va(),
                d_va: as_.dsp_va(),
                f_va: if flags != 0 { st_s.dsp_va() } else { 0 },
                out_va: os.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(out.status, 0);
        let got_ct = tc_to_ct(&read_f32(os.as_ref(), seq * ch), seq, ch);
        let err = max_abs_diff(&ref_adain_snake_ct, &got_ct);
        assert!(err < 1e-2, "adain_snake flags={flags} max_abs_err={err}");
    }

    // Fused AdaIN + LeakyReLU with & without precomp stats
    for flags in [0u32, SIREN_KFLAG_USE_PRECOMP_STATS] {
        let out = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HVX_ADAIN_LEAKY_1D,
                flags,
                m: seq as u32,
                n: ch as u32,
                fparam0: eps,
                fparam1: slope,
                a_va: xs.dsp_va(),
                b_va: gs.dsp_va(),
                c_va: bs.dsp_va(),
                f_va: if flags != 0 { st_s.dsp_va() } else { 0 },
                out_va: os.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(out.status, 0);
        let got_ct = tc_to_ct(&read_f32(os.as_ref(), seq * ch), seq, ch);
        let err = max_abs_diff(&ref_adain_leaky_ct, &got_ct);
        assert!(err < 5e-3, "adain_leaky flags={flags} max_abs_err={err}");
    }

    // ADD_SCALE: out-of-place, unary, in-place a, in-place b
    let n_elem = 137usize;
    let va = fill_det(1601, n_elem, 2.0);
    let vb = fill_det(1602, n_elem, 3.0);
    let ref_ab: Vec<f32> = va
        .iter()
        .zip(vb.iter())
        .map(|(&a, &b)| a * 0.75 + b * (-1.25))
        .collect();
    let ref_a_only: Vec<f32> = va.iter().map(|&a| a * 2.5).collect();
    let sa = upload_f32(&t, &va);
    let sb = upload_f32(&t, &vb);
    let so = t.alloc_slab(n_elem * 4).unwrap();
    so.sync_for_device();
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: n_elem as u32,
            fparam0: 0.75,
            fparam1: -1.25,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            out_va: so.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    assert!(max_abs_diff(&ref_ab, &read_f32(so.as_ref(), n_elem)) < 1e-5);

    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: n_elem as u32,
            fparam0: 2.5,
            a_va: sa.dsp_va(),
            out_va: so.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    assert!(max_abs_diff(&ref_a_only, &read_f32(so.as_ref(), n_elem)) < 1e-5);

    // In-place out == a
    let sa_ip = upload_f32(&t, &va);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: n_elem as u32,
            fparam0: 0.75,
            fparam1: -1.25,
            a_va: sa_ip.dsp_va(),
            b_va: sb.dsp_va(),
            out_va: sa_ip.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    assert!(max_abs_diff(&ref_ab, &read_f32(sa_ip.as_ref(), n_elem)) < 1e-5);

    // In-place out == b
    let sb_ip = upload_f32(&t, &vb);
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: n_elem as u32,
            fparam0: 0.75,
            fparam1: -1.25,
            a_va: sa.dsp_va(),
            b_va: sb_ip.dsp_va(),
            out_va: sb_ip.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    assert!(max_abs_diff(&ref_ab, &read_f32(sb_ip.as_ref(), n_elem)) < 1e-5);

    // CONCAT_CH: 2, 3, 4 inputs + BROADCAST_B
    let ct = 9usize;
    let (c0, c1, c2, c3) = (35usize, 13usize, 32usize, 7usize);
    let s0 = fill_det(1701, ct * c0, 1.0);
    let s1 = fill_det(1702, ct * c1, 1.0);
    let s1_bc = fill_det(1703, c1, 1.0);
    let s2 = fill_det(1704, ct * c2, 1.0);
    let s3 = fill_det(1705, ct * c3, 1.0);
    let sl0 = upload_f32(&t, &s0);
    let sl1 = upload_f32(&t, &s1);
    let sl1_bc = upload_f32(&t, &s1_bc);
    let sl2 = upload_f32(&t, &s2);
    let sl3 = upload_f32(&t, &s3);
    let c_tot = c0 + c1 + c2 + c3;
    let co = t.alloc_slab(ct * c_tot * 4).unwrap();
    co.sync_for_device();

    // 2 inputs
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            m: ct as u32,
            n: c0 as u32,
            k: c1 as u32,
            a_va: sl0.dsp_va(),
            b_va: sl1.dsp_va(),
            out_va: co.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got2 = read_f32(co.as_ref(), ct * (c0 + c1));
    let mut ref2 = Vec::with_capacity(ct * (c0 + c1));
    for ti in 0..ct {
        ref2.extend_from_slice(&s0[ti * c0..(ti + 1) * c0]);
        ref2.extend_from_slice(&s1[ti * c1..(ti + 1) * c1]);
    }
    assert!(max_abs_diff(&ref2, &got2) < 1e-6);

    // 4 inputs
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            m: ct as u32,
            n: c0 as u32,
            k: c1 as u32,
            kernel: c2 as u32,
            stride: c3 as u32,
            a_va: sl0.dsp_va(),
            b_va: sl1.dsp_va(),
            c_va: sl2.dsp_va(),
            d_va: sl3.dsp_va(),
            out_va: co.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got4 = read_f32(co.as_ref(), ct * c_tot);
    let mut ref4 = Vec::with_capacity(ct * c_tot);
    for ti in 0..ct {
        ref4.extend_from_slice(&s0[ti * c0..(ti + 1) * c0]);
        ref4.extend_from_slice(&s1[ti * c1..(ti + 1) * c1]);
        ref4.extend_from_slice(&s2[ti * c2..(ti + 1) * c2]);
        ref4.extend_from_slice(&s3[ti * c3..(ti + 1) * c3]);
    }
    assert!(max_abs_diff(&ref4, &got4) < 1e-6);

    // 3 inputs + BROADCAST_B
    let out = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            flags: SIREN_KFLAG_BROADCAST_B,
            m: ct as u32,
            n: c0 as u32,
            k: c1 as u32,
            kernel: c2 as u32,
            a_va: sl0.dsp_va(),
            b_va: sl1_bc.dsp_va(),
            c_va: sl2.dsp_va(),
            out_va: co.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(out.status, 0);
    let got3 = read_f32(co.as_ref(), ct * (c0 + c1 + c2));
    let mut ref3 = Vec::with_capacity(ct * (c0 + c1 + c2));
    for ti in 0..ct {
        ref3.extend_from_slice(&s0[ti * c0..(ti + 1) * c0]);
        ref3.extend_from_slice(&s1_bc);
        ref3.extend_from_slice(&s2[ti * c2..(ti + 1) * c2]);
    }
    assert!(max_abs_diff(&ref3, &got3) < 1e-6);

    t.shutdown_dsp();
}

#[test]
fn bilstm_matches_cpu_across_shapes_and_tails() {
    let t = init_sim();
    let shapes: &[(usize, usize, usize)] = &[(12, 64, 32), (7, 48, 20), (4, 640, 256)];

    for (idx, &(t_len, d, h)) in shapes.iter().enumerate() {
        let h4 = 4 * h;
        let x = fill_det(1800 + idx as u32 * 20, t_len * d, 0.25);
        let w_ih_f = fill_det(1801 + idx as u32 * 20, h4 * d, 0.05);
        let w_hh_f = fill_det(1802 + idx as u32 * 20, h4 * h, 0.05);
        let b_f = fill_det(1803 + idx as u32 * 20, h4, 0.05);
        let w_ih_b = fill_det(1804 + idx as u32 * 20, h4 * d, 0.05);
        let w_hh_b = fill_det(1805 + idx as u32 * 20, h4 * h, 0.05);
        let b_b = fill_det(1806 + idx as u32 * 20, h4, 0.05);

        let fwd = LstmWeights {
            w_ih: &w_ih_f,
            w_hh: &w_hh_f,
            bias: &b_f,
            hidden_size: h,
            input_size: d,
        };
        let bwd = LstmWeights {
            w_ih: &w_ih_b,
            w_hh: &w_hh_b,
            bias: &b_b,
            hidden_size: h,
            input_size: d,
        };
        let mut ref_out = vec![0.0f32; t_len * 2 * h];
        bilstm_f32_plain(&x, t_len, &fwd, &bwd, &mut ref_out);

        let (wif_t, swif) = pack_hmx_gemm_weights_f32(&w_ih_f, h4, d);
        let (wib_t, swib) = pack_hmx_gemm_weights_f32(&w_ih_b, h4, d);
        let (whf_h, swhf) = pack_hmx_bilstm_whh_f32(&w_hh_f, h);
        let (whb_h, swhb) = pack_hmx_bilstm_whh_f32(&w_hh_b, h);

        let xs = upload_f32(&t, &x);
        let wif_s = upload_f16(&t, &wif_t);
        let swif_s = upload_f32(&t, &swif);
        let bf_s = upload_f32(&t, &b_f);
        let wib_s = upload_f16(&t, &wib_t);
        let swib_s = upload_f32(&t, &swib);
        let bb_s = upload_f32(&t, &b_b);
        let whf_s = upload_f16(&t, &whf_h);
        let swhf_s = upload_f32(&t, &swhf);
        let whb_s = upload_f16(&t, &whb_h);
        let swhb_s = upload_f32(&t, &swhb);
        let scratch_s = t.alloc_slab(2 * t_len * h4 * 4).unwrap();
        let out_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
        scratch_s.sync_for_device();
        out_s.sync_for_device();

        let desc = SirenBiLstmDesc {
            w_ih_fwd_tiles_va: wif_s.dsp_va(),
            sw_ih_fwd_va: swif_s.dsp_va(),
            bias_fwd_va: bf_s.dsp_va(),
            w_ih_bwd_tiles_va: wib_s.dsp_va(),
            sw_ih_bwd_va: swib_s.dsp_va(),
            bias_bwd_va: bb_s.dsp_va(),
            w_hh_fwd_f16_va: whf_s.dsp_va(),
            sw_hh_fwd_va: swhf_s.dsp_va(),
            w_hh_bwd_f16_va: whb_s.dsp_va(),
            sw_hh_bwd_va: swhb_s.dsp_va(),
            gates_scratch_va: scratch_s.dsp_va(),
            reserved: [0; 5],
        };
        let mut desc_s = t
            .alloc_slab(std::mem::size_of::<SirenBiLstmDesc>())
            .unwrap();
        desc_s.as_mut_slice()[..std::mem::size_of::<SirenBiLstmDesc>()]
            .copy_from_slice(as_bytes(&desc));
        desc_s.sync_for_device();

        let out = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HVX_BILSTM,
                m: t_len as u32,
                n: h as u32,
                k: d as u32,
                a_va: xs.dsp_va(),
                b_va: desc_s.dsp_va(),
                out_va: out_s.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(out.status, 0, "bilstm shape {idx}");
        assert_eq!(out.out_t, t_len as u32);
        let got = read_f32(out_s.as_ref(), t_len * 2 * h);
        let err = max_abs_diff(&ref_out, &got);
        assert!(err < 1e-2, "bilstm T={t_len} D={d} H={h} max_abs_err={err}");
    }

    t.shutdown_dsp();
}

#[test]
fn exec_batch_chains_ops_and_reports_mid_batch_failure() {
    let t = init_sim();
    let n = 64usize;
    let x = fill_det(1901, n, 2.0);
    let y = fill_det(1902, n, 1.5);
    let sa = upload_f32(&t, &x);
    let sb = upload_f32(&t, &y);
    let smid = t.alloc_slab(n * 4).unwrap();
    let sout = t.alloc_slab(n * 4).unwrap();
    smid.sync_for_device();
    sout.sync_for_device();

    // Op 0: mid = x * 1.5 + y * (-0.5)
    // Op 1: out = leaky_relu(mid, 0.2)
    let ops = [
        SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: n as u32,
            fparam0: 1.5,
            fparam1: -0.5,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            out_va: smid.dsp_va(),
            ..SirenKernelIn::default()
        },
        SirenKernelIn {
            op: SIREN_OP_HVX_LEAKY_RELU,
            flags: SIREN_KFLAG_DCACHE_CLEAN,
            m: n as u32,
            fparam0: 0.2,
            a_va: smid.dsp_va(),
            out_va: sout.dsp_va(),
            ..SirenKernelIn::default()
        },
    ];
    let bout = t.run_batch(&ops).unwrap();
    assert_eq!(bout.status, 0);
    assert_eq!(bout.ops_run, 2);
    assert_eq!(bout.failed_op, 0);

    // Timed batch execution: per-op microsecond output matches op count and succeeds.
    let mut op_us = vec![u32::MAX; ops.len()];
    let bout_timed = t.run_batch_timed(&ops, Some(&mut op_us)).unwrap();
    assert_eq!(bout_timed.status, 0);
    assert_eq!(bout_timed.ops_run, 2);
    assert_eq!(bout_timed.failed_op, 0);
    assert!(
        op_us.iter().all(|&u| u <= bout_timed.elapsed_us + 50),
        "per-op timings {op_us:?} should not exceed batch elapsed_us {}",
        bout_timed.elapsed_us
    );

    // Mismatched op_us slice length must be rejected before RPC.
    let mut wrong_len = vec![0u32; ops.len() - 1];
    assert!(t.run_batch_timed(&ops, Some(&mut wrong_len)).is_err());

    let mut expected: Vec<f32> = x
        .iter()
        .zip(y.iter())
        .map(|(&a, &b)| a * 1.5 + b * (-0.5))
        .collect();
    leaky_relu_inplace_plain(&mut expected, 0.2);
    let got = read_f32(sout.as_ref(), n);
    assert!(max_abs_diff(&expected, &got) < 1e-5);

    // Mid-batch failure: op 0 succeeds, op 1 has invalid opcode, op 2 never runs
    let bad_ops = [
        ops[0],
        SirenKernelIn {
            op: 999,
            ..SirenKernelIn::default()
        },
        ops[1],
    ];
    let mut bad_us = vec![u32::MAX; bad_ops.len()];
    let bout_err = t.run_batch_timed(&bad_ops, Some(&mut bad_us)).unwrap();
    assert_ne!(bout_err.status, 0);
    assert_eq!(bout_err.ops_run, 1);
    assert_eq!(bout_err.failed_op, 1);
    assert_eq!(bad_us[2], 0, "unexecuted trailing op must stay zeroed");

    t.shutdown_dsp();
}

#[test]
fn npu_bench_sim_quick_succeeds_with_zero_errors() {
    let t = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let cfg = BenchConfig {
        quick: true,
        suite: BenchSuite::All,
        map_mode: None,
    };
    run_npu_bench(&t, &cfg).expect("npu-bench --sim --quick must succeed");
}

#[test]
fn npu_bench_sim_ops_quick_succeeds_with_zero_errors() {
    let t = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let cfg = BenchConfig {
        quick: true,
        suite: BenchSuite::Ops,
        map_mode: None,
    };
    run_npu_bench(&t, &cfg).expect("npu-bench --sim --suite ops --quick must succeed");
}

#[test]
fn bad_cin_dcache_respects_slab_bounds() {
    use siren_hexagon::wire::{SIREN_KFLAG_FUSE_ADAIN_SNAKE, SirenAdainSnakeDesc};

    let t = init_sim();
    let xs = t.alloc_slab(512 * 128 * 4).unwrap(); // 256 KiB (full) — bad_cin a_va is 16*2112*4 = 135,168 B
    let ws = t.alloc_slab(4 * 3 * 4 * 2048).unwrap(); // 96 KiB — bad_cin b_va is 1*1*66*2048 = 135,168 B
    let sws = t.alloc_slab(128 * 4).unwrap();
    let out_s = t.alloc_slab(512 * 128 * 4).unwrap();
    let mut desc_s = t.alloc_slab(64).unwrap();
    let desc = SirenAdainSnakeDesc {
        gamma_va: sws.dsp_va(),
        beta_va: sws.dsp_va(),
        alpha_va: sws.dsp_va(),
        in_stats_va: 0,
        eps: 1e-5,
        reserved: [0; 7],
    };
    desc_s.as_mut_slice()[..64].copy_from_slice(as_bytes(&desc));
    xs.sync_for_device();
    ws.sync_for_device();
    sws.sync_for_device();
    out_s.sync_for_device();
    desc_s.sync_for_device();
    t.clear_coherency_violations();

    let bad_f16 = SirenKernelIn {
        op: SIREN_OP_HMX_CONV1D_F16,
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE | siren_hexagon::wire::SIREN_KFLAG_ACT_F16,
        m: 16,
        n: 32,
        k: 32,
        kernel: 1,
        stride: 1,
        dilation: 1,
        groups: 1,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        out_va: out_s.dsp_va(),
        aux_va: desc_s.dsp_va(),
        ..SirenKernelIn::default()
    };
    let bad_aux = SirenKernelIn {
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE,
        aux_va: 0,
        ..bad_f16
    };
    let bad_cin = SirenKernelIn {
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE,
        k: 2112,
        ..bad_f16
    };
    for (label, bad) in [
        ("bad_f16", &bad_f16),
        ("bad_aux", &bad_aux),
        ("bad_cin", &bad_cin),
    ] {
        let out = t
            .run_kernel(bad)
            .unwrap_or_else(|e| panic!("{label}: expected Ok(status=-2), got transport Err: {e}"));
        assert_eq!(
            out.status, -2,
            "{label}: expected status -2 in SirenKernelOut, got {}",
            out.status
        );
    }
    let zero_alpha = SirenAdainSnakeDesc {
        alpha_va: 0,
        ..desc
    };
    desc_s.as_mut_slice()[..64].copy_from_slice(as_bytes(&zero_alpha));
    desc_s.sync_for_device();
    let bad_alpha = SirenKernelIn {
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE,
        ..bad_f16
    };
    let out_alpha = t
        .run_kernel(&bad_alpha)
        .expect("bad_alpha: expected Ok(status=-2)");
    assert_eq!(out_alpha.status, -2);
    let viols = t.coherency_violations();
    assert!(
        viols.is_empty(),
        "expected 0 slab-bounds/coherency violations for rejected bad_cin, got {}: {viols:#?}",
        viols.len()
    );
    drop((xs, ws, sws, out_s, desc_s));
    assert_eq!(t.live_slab_stats(), (0, 0));
    t.shutdown_dsp();
}

#[test]
fn ops_suite_host_sim_zero_bounds_violations_and_zero_slab_leak() {
    let t = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let cfg = BenchConfig {
        quick: true,
        suite: BenchSuite::Ops,
        map_mode: None,
    };
    run_npu_bench(&t, &cfg).expect("ops suite (quick) must succeed");
    let viols = t.coherency_violations();
    assert!(
        viols.is_empty(),
        "expected 0 coherency/slab-bounds violations after ops suite, got {}: {viols:#?}",
        viols.len()
    );
    assert_eq!(
        t.live_slab_stats(),
        (0, 0),
        "expected zero live slabs after ops suite"
    );
}

fn rel_l2_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    if den == 0.0 {
        num.sqrt() as f32
    } else {
        (num / den).sqrt() as f32
    }
}

#[test]
fn bilstm_c3_parity_and_nonfinite() {
    let t = init_sim();
    let d = 64usize;

    for &h in &[64usize, 256usize] {
        let h4 = 4 * h;
        let w_ih_f = fill_det(2101 + h as u32, h4 * d, 0.05);
        let w_hh_f = fill_det(2102 + h as u32, h4 * h, 0.05);
        let b_f = fill_det(2103 + h as u32, h4, 0.05);
        let w_ih_b = fill_det(2104 + h as u32, h4 * d, 0.05);
        let w_hh_b = fill_det(2105 + h as u32, h4 * h, 0.05);
        let b_b = fill_det(2106 + h as u32, h4, 0.05);

        let (wif_t, swif) = pack_hmx_gemm_weights_f32(&w_ih_f, h4, d);
        let (wib_t, swib) = pack_hmx_gemm_weights_f32(&w_ih_b, h4, d);
        let (whf_h, swhf) = pack_hmx_bilstm_whh_f32(&w_hh_f, h);
        let (whb_h, swhb) = pack_hmx_bilstm_whh_f32(&w_hh_b, h);

        let wif_s = upload_f16(&t, &wif_t);
        let swif_s = upload_f32(&t, &swif);
        let bf_s = upload_f32(&t, &b_f);
        let wib_s = upload_f16(&t, &wib_t);
        let swib_s = upload_f32(&t, &swib);
        let bb_s = upload_f32(&t, &b_b);
        let whf_s = upload_f16(&t, &whf_h);
        let swhf_s = upload_f32(&t, &swhf);
        let whb_s = upload_f16(&t, &whb_h);
        let swhb_s = upload_f32(&t, &swhb);

        for &t_len in &[1usize, 7usize, 37usize, 128usize] {
            let x = fill_det(2200 + (h as u32) * 10 + t_len as u32, t_len * d, 0.25);
            let xs = upload_f32(&t, &x);
            let scratch_s = t.alloc_slab(2 * t_len * h4 * 4).unwrap();
            let out_c3_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
            let out_ref_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
            scratch_s.sync_for_device();
            out_c3_s.sync_for_device();
            out_ref_s.sync_for_device();

            let desc = SirenBiLstmDesc {
                w_ih_fwd_tiles_va: wif_s.dsp_va(),
                sw_ih_fwd_va: swif_s.dsp_va(),
                bias_fwd_va: bf_s.dsp_va(),
                w_ih_bwd_tiles_va: wib_s.dsp_va(),
                sw_ih_bwd_va: swib_s.dsp_va(),
                bias_bwd_va: bb_s.dsp_va(),
                w_hh_fwd_f16_va: whf_s.dsp_va(),
                sw_hh_fwd_va: swhf_s.dsp_va(),
                w_hh_bwd_f16_va: whb_s.dsp_va(),
                sw_hh_bwd_va: swhb_s.dsp_va(),
                gates_scratch_va: scratch_s.dsp_va(),
                reserved: [0; 5],
            };
            let mut desc_s = t
                .alloc_slab(std::mem::size_of::<SirenBiLstmDesc>())
                .unwrap();
            desc_s.as_mut_slice()[..std::mem::size_of::<SirenBiLstmDesc>()]
                .copy_from_slice(as_bytes(&desc));
            desc_s.sync_for_device();

            let out_c3 = t
                .run_kernel(&SirenKernelIn {
                    op: SIREN_OP_HVX_BILSTM,
                    flags: 0,
                    m: t_len as u32,
                    n: h as u32,
                    k: d as u32,
                    a_va: xs.dsp_va(),
                    b_va: desc_s.dsp_va(),
                    out_va: out_c3_s.dsp_va(),
                    ..SirenKernelIn::default()
                })
                .unwrap();
            assert_eq!(out_c3.status, 0, "bilstm C3 ON H={h} T={t_len}");

            let out_ref = t
                .run_kernel(&SirenKernelIn {
                    op: SIREN_OP_HVX_BILSTM,
                    flags: SIREN_KFLAG_NO_C3,
                    m: t_len as u32,
                    n: h as u32,
                    k: d as u32,
                    a_va: xs.dsp_va(),
                    b_va: desc_s.dsp_va(),
                    out_va: out_ref_s.dsp_va(),
                    ..SirenKernelIn::default()
                })
                .unwrap();
            assert_eq!(out_ref.status, 0, "bilstm NO_C3 H={h} T={t_len}");

            let got_c3 = read_f32(out_c3_s.as_ref(), t_len * 2 * h);
            let got_ref = read_f32(out_ref_s.as_ref(), t_len * 2 * h);
            let max_abs = max_abs_diff(&got_c3, &got_ref);
            let rl2 = rel_l2_diff(&got_c3, &got_ref);
            assert!(
                max_abs < 2e-4 && rl2 < 1e-4,
                "bilstm C3 parity H={h} T={t_len} max_abs={max_abs} rel_l2={rl2}"
            );
        }

        // Non-finite weight checks: +Inf (0x7c00) and NaN (0x7e00) in fwd and bwd.
        let t_len = 4usize;
        let x = fill_det(2300 + h as u32, t_len * d, 0.25);
        let xs = upload_f32(&t, &x);
        let scratch_s = t.alloc_slab(2 * t_len * h4 * 4).unwrap();
        let out_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
        scratch_s.sync_for_device();
        out_s.sync_for_device();

        for (dir_name, is_bwd) in [("fwd", false), ("bwd", true)] {
            for (val_name, bits, pos) in [
                ("+Inf", 0x7c00u16, 0usize),
                ("qNaN", 0x7e00u16, h * h4 - 1),
                ("-Inf", 0xfc00u16, (h * h4) / 2 + 37),
            ] {
                let mut whf_bad = whf_h.clone();
                let mut whb_bad = whb_h.clone();
                if is_bwd {
                    whb_bad[pos] = bits;
                } else {
                    whf_bad[pos] = bits;
                }
                let whf_bad_s = upload_f16(&t, &whf_bad);
                let whb_bad_s = upload_f16(&t, &whb_bad);
                let desc = SirenBiLstmDesc {
                    w_ih_fwd_tiles_va: wif_s.dsp_va(),
                    sw_ih_fwd_va: swif_s.dsp_va(),
                    bias_fwd_va: bf_s.dsp_va(),
                    w_ih_bwd_tiles_va: wib_s.dsp_va(),
                    sw_ih_bwd_va: swib_s.dsp_va(),
                    bias_bwd_va: bb_s.dsp_va(),
                    w_hh_fwd_f16_va: whf_bad_s.dsp_va(),
                    sw_hh_fwd_va: swhf_s.dsp_va(),
                    w_hh_bwd_f16_va: whb_bad_s.dsp_va(),
                    sw_hh_bwd_va: swhb_s.dsp_va(),
                    gates_scratch_va: scratch_s.dsp_va(),
                    reserved: [0; 5],
                };
                let mut desc_s = t
                    .alloc_slab(std::mem::size_of::<SirenBiLstmDesc>())
                    .unwrap();
                desc_s.as_mut_slice()[..std::mem::size_of::<SirenBiLstmDesc>()]
                    .copy_from_slice(as_bytes(&desc));
                desc_s.sync_for_device();

                for (flag_name, fl) in [
                    ("default", 0u32),
                    ("NO_C3", SIREN_KFLAG_NO_C3),
                    ("NO_FAST_KERNELS", SIREN_KFLAG_NO_FAST_KERNELS),
                ] {
                    let out = t
                        .run_kernel(&SirenKernelIn {
                            op: SIREN_OP_HVX_BILSTM,
                            flags: fl,
                            m: t_len as u32,
                            n: h as u32,
                            k: d as u32,
                            a_va: xs.dsp_va(),
                            b_va: desc_s.dsp_va(),
                            out_va: out_s.dsp_va(),
                            ..SirenKernelIn::default()
                        })
                        .unwrap();
                    assert_eq!(
                        out.status, SIREN_ERR_NONFINITE,
                        "bilstm H={h} {flag_name} {dir_name} {val_name}@{pos} expected SIREN_ERR_NONFINITE, got {}",
                        out.status
                    );
                }
            }
        }
    }

    t.shutdown_dsp();
}

#[test]
fn bilstm_small_h64_d32_t64_no_vtcm_clobber() {
    let t = init_sim();
    let t_len = 64usize;
    let h = 64usize;
    let d = 32usize;
    let h4 = 4 * h;

    let x = fill_det(4100, t_len * d, 0.25);
    let w_ih_f = fill_det(4101, h4 * d, 0.08);
    let w_hh_f = fill_det(4102, h4 * h, 0.08);
    let b_f = fill_det(4103, h4, 0.05);
    let w_ih_b = fill_det(4104, h4 * d, 0.08);
    let w_hh_b = fill_det(4105, h4 * h, 0.08);
    let b_b = fill_det(4106, h4, 0.05);

    let fwd = LstmWeights {
        w_ih: &w_ih_f,
        w_hh: &w_hh_f,
        bias: &b_f,
        hidden_size: h,
        input_size: d,
    };
    let bwd = LstmWeights {
        w_ih: &w_ih_b,
        w_hh: &w_hh_b,
        bias: &b_b,
        hidden_size: h,
        input_size: d,
    };
    let mut ref_out = vec![0.0f32; t_len * 2 * h];
    bilstm_f32_plain(&x, t_len, &fwd, &bwd, &mut ref_out);

    let (wif_t, swif) = pack_hmx_gemm_weights_f32(&w_ih_f, h4, d);
    let (wib_t, swib) = pack_hmx_gemm_weights_f32(&w_ih_b, h4, d);
    let (whf_h, swhf) = pack_hmx_bilstm_whh_f32(&w_hh_f, h);
    let (whb_h, swhb) = pack_hmx_bilstm_whh_f32(&w_hh_b, h);

    let xs = upload_f32(&t, &x);
    let wif_s = upload_f16(&t, &wif_t);
    let swif_s = upload_f32(&t, &swif);
    let bf_s = upload_f32(&t, &b_f);
    let wib_s = upload_f16(&t, &wib_t);
    let swib_s = upload_f32(&t, &swib);
    let bb_s = upload_f32(&t, &b_b);
    let whf_s = upload_f16(&t, &whf_h);
    let swhf_s = upload_f32(&t, &swhf);
    let whb_s = upload_f16(&t, &whb_h);
    let swhb_s = upload_f32(&t, &swhb);
    let scratch_s = t.alloc_slab(2 * t_len * h4 * 4).unwrap();
    let out_def_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
    let out_nob2_s = t.alloc_slab(t_len * 2 * h * 4).unwrap();
    scratch_s.sync_for_device();
    out_def_s.sync_for_device();
    out_nob2_s.sync_for_device();

    let desc = SirenBiLstmDesc {
        w_ih_fwd_tiles_va: wif_s.dsp_va(),
        sw_ih_fwd_va: swif_s.dsp_va(),
        bias_fwd_va: bf_s.dsp_va(),
        w_ih_bwd_tiles_va: wib_s.dsp_va(),
        sw_ih_bwd_va: swib_s.dsp_va(),
        bias_bwd_va: bb_s.dsp_va(),
        w_hh_fwd_f16_va: whf_s.dsp_va(),
        sw_hh_fwd_va: swhf_s.dsp_va(),
        w_hh_bwd_f16_va: whb_s.dsp_va(),
        sw_hh_bwd_va: swhb_s.dsp_va(),
        gates_scratch_va: scratch_s.dsp_va(),
        reserved: [0; 5],
    };
    let mut desc_s = t
        .alloc_slab(std::mem::size_of::<SirenBiLstmDesc>())
        .unwrap();
    desc_s.as_mut_slice()[..std::mem::size_of::<SirenBiLstmDesc>()]
        .copy_from_slice(as_bytes(&desc));
    desc_s.sync_for_device();

    let r_def = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_BILSTM,
            flags: 0,
            m: t_len as u32,
            n: h as u32,
            k: d as u32,
            a_va: xs.dsp_va(),
            b_va: desc_s.dsp_va(),
            out_va: out_def_s.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(r_def.status, 0, "bilstm small flags=0");

    let r_nob2 = t
        .run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_BILSTM,
            flags: SIREN_KFLAG_NO_B2_CONV,
            m: t_len as u32,
            n: h as u32,
            k: d as u32,
            a_va: xs.dsp_va(),
            b_va: desc_s.dsp_va(),
            out_va: out_nob2_s.dsp_va(),
            ..SirenKernelIn::default()
        })
        .unwrap();
    assert_eq!(r_nob2.status, 0, "bilstm small NO_B2_CONV");

    let got_def = read_f32(out_def_s.as_ref(), t_len * 2 * h);
    let got_nob2 = read_f32(out_nob2_s.as_ref(), t_len * 2 * h);
    let err_flag = max_abs_diff(&got_def, &got_nob2);
    let err_ref = max_abs_diff(&got_def, &ref_out);
    assert!(
        err_flag < 1e-6,
        "bilstm small flags=0 vs NO_B2_CONV max_abs={err_flag}"
    );
    assert!(err_ref < 1e-3, "bilstm small vs CPU ref max_abs={err_ref}");

    t.shutdown_dsp();
}

#[test]
fn hmx_ref_force_hvx_detects_nonfinite_weights() {
    let t = init_sim();

    let m = 8usize;
    let n = 32usize;
    let k = 32usize;
    let x = fill_det(5100, m * k, 0.25);
    let w_gemm = fill_det(5101, n * k, 0.1);
    let w_conv = fill_det(5102, n * k * 3, 0.1);
    let stride = 2usize;
    let t_in = 8usize;
    let t_out = conv_transpose1d_out_len(t_in, 2 * stride, stride, stride / 2, 0, 1).unwrap();
    let w_ups = fill_det(5103, k * n * (2 * stride), 0.1);
    let bias = fill_det(5104, n, 0.05);

    let (wg_base, swg) = pack_hmx_gemm_weights_f32(&w_gemm, n, k);
    let (wc_base, swc) = pack_hmx_conv1d_weights_f32(&w_conv, n, k, 3);
    let (wu_base, swu) = pack_hmx_convt1d_upsample_weights_f32(&w_ups, k, n, 2 * stride);

    let xs = upload_f32(&t, &x);
    let swg_s = upload_f32(&t, &swg);
    let swc_s = upload_f32(&t, &swc);
    let swu_s = upload_f32(&t, &swu);
    let bs = upload_f32(&t, &bias);
    let y_s = t.alloc_slab(t_out.max(m) * n * 4).unwrap();
    y_s.sync_for_device();

    for (val_name, bits) in [("+Inf", 0x7c00u16), ("qNaN", 0x7e00u16)] {
        let mut wg_bad = wg_base.clone();
        wg_bad[5] = bits;
        let wg_s = upload_f16(&t, &wg_bad);
        let r_g = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HMX_GEMM_F16,
                flags: SIREN_KFLAG_FORCE_HVX,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                a_va: xs.dsp_va(),
                b_va: wg_s.dsp_va(),
                c_va: swg_s.dsp_va(),
                d_va: bs.dsp_va(),
                out_va: y_s.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(
            r_g.status, SIREN_ERR_NONFINITE,
            "GEMM FORCE_HVX {val_name} expected SIREN_ERR_NONFINITE, got {}",
            r_g.status
        );

        let mut wc_bad = wc_base.clone();
        wc_bad[11] = bits;
        let wc_s = upload_f16(&t, &wc_bad);
        let r_c = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HMX_CONV1D_F16,
                flags: SIREN_KFLAG_FORCE_HVX,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                kernel: 3,
                stride: 1,
                pad: 1,
                dilation: 1,
                groups: 1,
                a_va: xs.dsp_va(),
                b_va: wc_s.dsp_va(),
                c_va: swc_s.dsp_va(),
                d_va: bs.dsp_va(),
                out_va: y_s.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(
            r_c.status, SIREN_ERR_NONFINITE,
            "Conv1d FORCE_HVX {val_name} expected SIREN_ERR_NONFINITE, got {}",
            r_c.status
        );

        let mut wu_bad = wu_base.clone();
        wu_bad[7] = bits;
        let wu_s = upload_f16(&t, &wu_bad);
        let r_u = t
            .run_kernel(&SirenKernelIn {
                op: SIREN_OP_HMX_CONVT1D_UPS,
                flags: SIREN_KFLAG_FORCE_HVX,
                m: t_in as u32,
                n: n as u32,
                k: k as u32,
                kernel: (2 * stride) as u32,
                stride: stride as u32,
                pad: (stride / 2) as u32,
                groups: 1,
                a_va: xs.dsp_va(),
                b_va: wu_s.dsp_va(),
                c_va: swu_s.dsp_va(),
                d_va: bs.dsp_va(),
                out_va: y_s.dsp_va(),
                ..SirenKernelIn::default()
            })
            .unwrap();
        assert_eq!(
            r_u.status, SIREN_ERR_NONFINITE,
            "ConvT1d FORCE_HVX {val_name} expected SIREN_ERR_NONFINITE, got {}",
            r_u.status
        );
    }

    t.shutdown_dsp();
}
