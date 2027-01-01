// SPDX-License-Identifier: MIT

//! Generic Hexagon NPU micro-benchmark suite emitting JSONL lines.

use std::io::{self, Write};
use std::time::Instant;

use siren_core::{SirenError, SirenResult};

use crate::fastrpc::{DspTransport, SlabMapMode};
use crate::pack::{
    f16_to_f32, f32_to_f16_clamped, pack_hmx_bilstm_whh_f32, pack_hmx_conv1d_weights_f32,
    pack_hmx_convt1d_upsample_weights_f32, pack_hmx_gemm_weights_f32,
};
use crate::wire::{
    SIREN_BENCH_ACCESS_HVX_READ, SIREN_BENCH_ACCESS_HVX_READ_L2F, SIREN_BENCH_ACCESS_HVX_WRITE,
    SIREN_BENCH_ACCESS_SCALAR_READ, SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS,
    SIREN_BENCH_ACCESS_UDMA_D2V_CACHE, SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS,
    SIREN_BENCH_ACCESS_UDMA_V2D_CACHE, SIREN_BENCH_SRC_DSP_HEAP, SIREN_BENCH_SRC_INLINE_BUF,
    SIREN_BENCH_SRC_VA, SIREN_BENCH_SRC_VTCM, SIREN_ERR_NONFINITE, SIREN_INIT_HMX_ENABLE,
    SIREN_KFLAG_ACT_F16, SIREN_KFLAG_ADD_RESIDUAL, SIREN_KFLAG_BROADCAST_B,
    SIREN_KFLAG_COMPUTE_STATS, SIREN_KFLAG_DCACHE_CLEAN, SIREN_KFLAG_FORCE_NO_UDMA,
    SIREN_KFLAG_FUSE_ADAIN_SNAKE, SIREN_KFLAG_NO_B2_CONV, SIREN_KFLAG_NO_FAST_KERNELS,
    SIREN_KFLAG_TEST_HF_UNPACK, SIREN_KFLAG_TEST_INJECT_INF, SIREN_KFLAG_TEST_INJECT_NAN,
    SIREN_KFLAG_USE_PRECOMP_STATS, SIREN_OP_HMX_BIDIR_ATTN, SIREN_OP_HMX_CONV1D_F16,
    SIREN_OP_HMX_CONVT1D_UPS, SIREN_OP_HMX_GEMM_F16, SIREN_OP_HVX_ADA_LAYERNORM,
    SIREN_OP_HVX_ADAIN_1D, SIREN_OP_HVX_ADAIN_LEAKY_1D, SIREN_OP_HVX_ADAIN_SNAKE_1D,
    SIREN_OP_HVX_ADD_SCALE, SIREN_OP_HVX_BILSTM, SIREN_OP_HVX_CONCAT_CH,
    SIREN_OP_HVX_DW_CONVT1D_K3, SIREN_OP_HVX_GELU_TANH, SIREN_OP_HVX_INTERLEAVE_2X,
    SIREN_OP_HVX_LAYERNORM, SIREN_OP_HVX_LEAKY_RELU, SIREN_OP_HVX_REFLECT_PAD_1D, SIREN_OP_HVX_SIN,
    SIREN_OP_HVX_SNAKE_1D, SirenAdainSnakeDesc, SirenBenchMemIn, SirenBiLstmDesc, SirenDspInitIn,
    SirenKernelIn, SirenKernelOut, as_bytes, copy_bytes_to_f16, copy_bytes_to_f32,
    f16_slice_as_bytes, f32_slice_as_bytes,
};

const HMX_ERR_TOL: f64 = 0.05;
const HVX_ERR_TOL: f64 = 1e-3;

/// Which benchmark suite(s) to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BenchSuite {
    #[default]
    All,
    Mem,
    Nop,
    Gemm,
    Conv1d,
    ConvT1d,
    Vec,
    BiLstm,
    Ops,
}

impl BenchSuite {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "all" => Ok(Self::All),
            "mem" => Ok(Self::Mem),
            "nop" => Ok(Self::Nop),
            "gemm" => Ok(Self::Gemm),
            "conv1d" => Ok(Self::Conv1d),
            "convt1d" => Ok(Self::ConvT1d),
            "vec" => Ok(Self::Vec),
            "bilstm" => Ok(Self::BiLstm),
            "ops" => Ok(Self::Ops),
            other => Err(format!(
                "unknown --suite '{other}' (expected all, mem, nop, gemm, conv1d, convt1d, vec, bilstm, ops)"
            )),
        }
    }
}

/// Runtime configuration for [`run_npu_bench`].
#[derive(Debug, Clone, Default)]
pub struct BenchConfig {
    pub quick: bool,
    pub suite: BenchSuite,
    pub map_mode: Option<SlabMapMode>,
}

fn emit_line(line: &str) {
    println!("{line}");
    let _ = io::stdout().flush();
}

const ACCESS_MODES: &[(u32, &str)] = &[
    (SIREN_BENCH_ACCESS_HVX_READ, "hvx_read"),
    (SIREN_BENCH_ACCESS_HVX_WRITE, "hvx_write"),
    (SIREN_BENCH_ACCESS_HVX_READ_L2F, "hvx_read_l2f"),
    (SIREN_BENCH_ACCESS_SCALAR_READ, "scalar_read"),
    (SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS, "udma_d2v_bypass"),
    (SIREN_BENCH_ACCESS_UDMA_D2V_CACHE, "udma_d2v_cache"),
    (SIREN_BENCH_ACCESS_UDMA_V2D_CACHE, "udma_v2d_cache"),
    (SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS, "udma_v2d_bypass"),
];

const VTCM_ACCESS_MODES: &[(u32, &str)] = &[
    (SIREN_BENCH_ACCESS_HVX_READ, "hvx_read"),
    (SIREN_BENCH_ACCESS_HVX_WRITE, "hvx_write"),
    (SIREN_BENCH_ACCESS_HVX_READ_L2F, "hvx_read_l2f"),
    (SIREN_BENCH_ACCESS_SCALAR_READ, "scalar_read"),
];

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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn sample_rows(len: usize) -> Vec<usize> {
    let mut rows = Vec::with_capacity(3);
    if len == 0 {
        return rows;
    }
    rows.push(0);
    let mid = len / 2;
    if mid != 0 {
        rows.push(mid);
    }
    let last = len - 1;
    if last != 0 && last != mid {
        rows.push(last);
    }
    rows
}

fn read_row_as_f32(raw: &[u8], row: usize, cols: usize, act_f16: bool, dst: &mut [f32]) {
    if act_f16 {
        let start = row * cols * 2;
        let mut tmp = vec![0u16; cols];
        copy_bytes_to_f16(&raw[start..start + cols * 2], &mut tmp);
        for (d, &h) in dst.iter_mut().zip(tmp.iter()) {
            *d = f16_to_f32(h);
        }
    } else {
        let start = row * cols * 4;
        copy_bytes_to_f32(&raw[start..start + cols * 4], dst);
    }
}

fn update_err(max_err: &mut f64, non_finite: &mut bool, got: f32, expected: f32) {
    if !got.is_finite() || !expected.is_finite() {
        *non_finite = true;
        return;
    }
    let err = ((got as f64) - (expected as f64)).abs();
    if err > *max_err {
        *max_err = err;
    }
}

fn emit_probe_and_init(transport: &dyn DspTransport) -> SirenResult<()> {
    let probe = transport.probe()?;
    emit_line(&format!(
        "{{\"suite\":\"probe\",\"host_sim\":{},\"arch\":{},\"vtcm_total\":{},\"vtcm_avail\":{},\"hvx_units\":{},\"max_hthreads\":{},\"hmx_compiled\":{}}}",
        transport.is_host_sim(),
        probe.dsp_arch,
        probe.vtcm_total_bytes,
        probe.vtcm_avail_bytes,
        probe.hvx_units,
        probe.max_hthreads,
        probe.hmx_compiled,
    ));

    let init_req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: probe.vtcm_avail_bytes.min(8 * 1024 * 1024),
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };
    let init = transport.init_dsp(&init_req)?;
    emit_line(&format!(
        "{{\"suite\":\"init\",\"status\":{},\"vtcm_bytes\":{},\"n_threads\":{},\"pwr_mask\":{},\"udma_ok\":{},\"udma_rc\":{},\"hmx_ok\":{},\"hmx_step\":{},\"hmx_rc\":{}}}",
        init.status,
        init.vtcm_bytes,
        init.n_threads,
        init.pwr_mask,
        init.udma_ok,
        init.udma_rc,
        init.hmx_ok,
        init.hmx_step,
        init.hmx_rc,
    ));
    Ok(())
}

fn run_mem_suite(transport: &dyn DspTransport, quick: bool) -> (SlabMapMode, usize) {
    let is_sim = transport.is_host_sim();
    let ddr_bytes = if quick { 128 * 1024 } else { 4 * 1024 * 1024 };
    let vtcm_bytes = if quick { 64 * 1024 } else { 2 * 1024 * 1024 };
    let warmup = if quick { 0 } else { 2 };
    let iters = if quick { 1 } else { 8 };

    let modes: &[SlabMapMode] = if is_sim {
        &[SlabMapMode::RemoteMemMapCached4096]
    } else {
        &SlabMapMode::ALL
    };

    let mut best_mode = SlabMapMode::RemoteMemMapCached4096;
    let mut best_gb_s = -1.0f64;
    let mut errors = 0usize;

    for &mode in modes {
        let mut slab = match transport.alloc_slab_with_mode(ddr_bytes, mode) {
            Ok(s) => s,
            Err(e) => {
                emit_line(&format!(
                    "{{\"suite\":\"mem\",\"src\":\"va\",\"map_mode\":\"{}\",\"status\":-1,\"error\":\"{}\"}}",
                    mode.as_str(),
                    json_escape(&e.message),
                ));
                errors += 1;
                continue;
            }
        };
        let buf = slab.as_mut_slice();
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(31) & 0xFF) as u8;
        }
        slab.sync_for_device();
        let va = slab.dsp_va();
        for &(access_id, access_name) in ACCESS_MODES {
            let req = SirenBenchMemIn {
                buf_source: SIREN_BENCH_SRC_VA,
                access_mode: access_id,
                n_bytes: ddr_bytes as u32,
                iters,
                buf_va: va,
                warmup_iters: warmup,
                reserved: 0,
            };
            let (gb, ok) = emit_mem_result(transport, "va", mode.as_str(), access_name, &req, None);
            if !ok {
                errors += 1;
            }
            if ok && access_id == SIREN_BENCH_ACCESS_HVX_READ && gb > best_gb_s {
                best_gb_s = gb;
                best_mode = mode;
            }
        }
    }

    // Inline buffer source
    let inline_bytes = if quick { 64 * 1024 } else { 4 * 1024 * 1024 };
    let mut inline_buf = vec![0u8; inline_bytes];
    for (i, b) in inline_buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(17) & 0xFF) as u8;
    }
    for &(access_id, access_name) in ACCESS_MODES {
        let req = SirenBenchMemIn {
            buf_source: SIREN_BENCH_SRC_INLINE_BUF,
            access_mode: access_id,
            n_bytes: inline_bytes as u32,
            iters,
            buf_va: 0,
            warmup_iters: warmup,
            reserved: 0,
        };
        let (_, ok) = emit_mem_result(
            transport,
            "inline_buf",
            "none",
            access_name,
            &req,
            Some(&mut inline_buf),
        );
        if !ok {
            errors += 1;
        }
    }

    // DSP heap source
    for &(access_id, access_name) in ACCESS_MODES {
        let req = SirenBenchMemIn {
            buf_source: SIREN_BENCH_SRC_DSP_HEAP,
            access_mode: access_id,
            n_bytes: ddr_bytes as u32,
            iters,
            buf_va: 0,
            warmup_iters: warmup,
            reserved: 0,
        };
        let (_, ok) = emit_mem_result(transport, "dsp_heap", "none", access_name, &req, None);
        if !ok {
            errors += 1;
        }
    }

    // VTCM reference source (non-UDMA modes only; UDMA transfers DDR <-> VTCM)
    for &(access_id, access_name) in VTCM_ACCESS_MODES {
        let req = SirenBenchMemIn {
            buf_source: SIREN_BENCH_SRC_VTCM,
            access_mode: access_id,
            n_bytes: vtcm_bytes as u32,
            iters,
            buf_va: 0,
            warmup_iters: warmup,
            reserved: 0,
        };
        let (_, ok) = emit_mem_result(transport, "vtcm", "none", access_name, &req, None);
        if !ok {
            errors += 1;
        }
    }
    (best_mode, errors)
}

fn emit_mem_result(
    transport: &dyn DspTransport,
    src_name: &str,
    map_mode: &str,
    access_name: &str,
    req: &SirenBenchMemIn,
    inline_buf: Option<&mut [u8]>,
) -> (f64, bool) {
    match transport.bench_mem(req, inline_buf) {
        Ok(out) => {
            let gb_per_s = if out.elapsed_us > 0 {
                (out.total_bytes as f64) / (out.elapsed_us as f64 * 1e3)
            } else {
                0.0
            };
            emit_line(&format!(
                "{{\"suite\":\"mem\",\"src\":\"{src_name}\",\"map_mode\":\"{map_mode}\",\"access\":\"{access_name}\",\"n_bytes\":{},\"iters\":{},\"status\":{},\"elapsed_us\":{},\"gb_per_s\":{gb_per_s:.4},\"checksum\":{}}}",
                req.n_bytes, req.iters, out.status, out.elapsed_us, out.checksum,
            ));
            if out.status == 0 {
                (gb_per_s, true)
            } else {
                (-1.0, false)
            }
        }
        Err(e) => {
            emit_line(&format!(
                "{{\"suite\":\"mem\",\"src\":\"{src_name}\",\"map_mode\":\"{map_mode}\",\"access\":\"{access_name}\",\"status\":-1,\"error\":\"{}\"}}",
                json_escape(&e.message),
            ));
            (-1.0, false)
        }
    }
}

fn run_nop_suite(transport: &dyn DspTransport, quick: bool) -> usize {
    let count = if quick { 20 } else { 200 };
    let mut times_us = Vec::with_capacity(count);
    let mut errors = 0usize;

    // 2 untimed warmup calls
    let _ = transport.nop();
    let _ = transport.nop();

    for _ in 0..count {
        let t0 = Instant::now();
        match transport.nop() {
            Ok(out) if out.status == 0 => {
                times_us.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            _ => errors += 1,
        }
    }

    if times_us.is_empty() {
        emit_line(&format!(
            "{{\"suite\":\"nop\",\"calls\":{count},\"errors\":{errors},\"status\":-1}}"
        ));
        return errors.max(1);
    }
    times_us.sort_by(|a, b| a.total_cmp(b));
    let n = times_us.len();
    let min_us = times_us[0];
    let med_us = times_us[n / 2];
    let p95_idx = ((n * 95) / 100).min(n - 1);
    let p95_us = times_us[p95_idx];
    let max_us = times_us[n - 1];
    emit_line(&format!(
        "{{\"suite\":\"nop\",\"calls\":{count},\"errors\":{errors},\"status\":0,\"min_us\":{min_us:.2},\"median_us\":{med_us:.2},\"p95_us\":{p95_us:.2},\"max_us\":{max_us:.2}}}"
    ));
    errors
}

fn run_gemm_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let shapes: &[(usize, usize, usize, &str)] = if quick {
        &[(32, 64, 64, "quick_a"), (32, 64, 32, "quick_b")]
    } else {
        &[
            (128, 768, 2048, "ffn_up"),
            (128, 2048, 768, "ffn_down"),
            (736, 512, 5120, "upsample0_gemm"),
            (7360, 256, 1536, "upsample1_gemm"),
        ]
    };
    let variants: &[(u32, &str)] = &[
        (0, "udma1_f32"),
        (SIREN_KFLAG_FORCE_NO_UDMA, "udma0_f32"),
        (SIREN_KFLAG_ACT_F16, "udma1_f16"),
        (SIREN_KFLAG_FORCE_NO_UDMA | SIREN_KFLAG_ACT_F16, "udma0_f16"),
    ];
    let iters = if quick { 1 } else { 4 };
    let mut errors = 0usize;

    for &(m, k, n, label) in shapes {
        let x_f32 = fill_det(101, m * k, 0.5);
        let x_f16: Vec<u16> = x_f32.iter().map(|&v| f32_to_f16_clamped(v)).collect();
        let w_nk = fill_det(202, n * k, 0.25);
        let (w_tiles, sw) = pack_hmx_gemm_weights_f32(&w_nk, n, k);
        let bias = fill_det(303, n, 0.1);

        let a_f32_slab = transport.alloc_slab_with_mode(x_f32.len() * 4, map_mode);
        let a_f16_slab = transport.alloc_slab_with_mode(x_f16.len() * 2, map_mode);
        let w_slab = transport.alloc_slab_with_mode(w_tiles.len() * 2, map_mode);
        let sw_slab = transport.alloc_slab_with_mode(sw.len() * 4, map_mode);
        let b_slab = transport.alloc_slab_with_mode(bias.len() * 4, map_mode);
        let out_slab = transport.alloc_slab_with_mode(m * n * 4, map_mode);

        let (mut a_f32_slab, mut a_f16_slab, mut w_slab, mut sw_slab, mut b_slab, out_slab) =
            match (|| -> SirenResult<_> {
                Ok((
                    a_f32_slab?,
                    a_f16_slab?,
                    w_slab?,
                    sw_slab?,
                    b_slab?,
                    out_slab?,
                ))
            })() {
                Ok(slabs) => slabs,
                Err(e) => {
                    emit_line(&format!(
                        "{{\"suite\":\"gemm\",\"shape\":\"{label}\",\"m\":{m},\"k\":{k},\"n\":{n},\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                        json_escape(&e.message)
                    ));
                    errors += 1;
                    continue;
                }
            };

        a_f32_slab.as_mut_slice()[..x_f32.len() * 4].copy_from_slice(f32_slice_as_bytes(&x_f32));
        a_f16_slab.as_mut_slice()[..x_f16.len() * 2].copy_from_slice(f16_slice_as_bytes(&x_f16));
        w_slab.as_mut_slice()[..w_tiles.len() * 2].copy_from_slice(f16_slice_as_bytes(&w_tiles));
        sw_slab.as_mut_slice()[..sw.len() * 4].copy_from_slice(f32_slice_as_bytes(&sw));
        b_slab.as_mut_slice()[..bias.len() * 4].copy_from_slice(f32_slice_as_bytes(&bias));
        a_f32_slab.sync_for_device();
        a_f16_slab.sync_for_device();
        w_slab.sync_for_device();
        sw_slab.sync_for_device();
        b_slab.sync_for_device();
        out_slab.sync_for_device();

        let check_rows = sample_rows(m);
        let sample_n = n.min(64);
        let mut row_got = vec![0.0f32; n];

        for &(flags, variant) in variants {
            let act_f16 = (flags & SIREN_KFLAG_ACT_F16) != 0;
            let a_va = if act_f16 {
                a_f16_slab.dsp_va()
            } else {
                a_f32_slab.dsp_va()
            };
            let req = SirenKernelIn {
                op: SIREN_OP_HMX_GEMM_F16,
                flags,
                m: m as u32,
                n: n as u32,
                k: k as u32,
                iters,
                a_va,
                b_va: w_slab.dsp_va(),
                c_va: sw_slab.dsp_va(),
                d_va: b_slab.dsp_va(),
                out_va: out_slab.dsp_va(),
                ..SirenKernelIn::default()
            };
            match transport.run_kernel(&req) {
                Ok(out) => {
                    let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                    let macs = (m as f64) * (k as f64) * (n as f64) * (iters as f64);
                    let gmac_per_s = if out.elapsed_us > 0 {
                        macs / (out.elapsed_us as f64 * 1e3)
                    } else {
                        0.0
                    };
                    let mut max_abs_err = 0.0f64;
                    let mut non_finite = false;
                    if out.status == 0 {
                        out_slab.sync_for_host();
                        let raw = out_slab.as_slice();
                        for &r in &check_rows {
                            read_row_as_f32(raw, r, n, act_f16, &mut row_got);
                            for c in 0..sample_n {
                                let mut acc = bias[c] as f64;
                                for j in 0..k {
                                    acc += (x_f32[r * k + j] as f64) * (w_nk[c * k + j] as f64);
                                }
                                update_err(
                                    &mut max_abs_err,
                                    &mut non_finite,
                                    row_got[c],
                                    acc as f32,
                                );
                            }
                        }
                        if non_finite || max_abs_err > HMX_ERR_TOL {
                            errors += 1;
                        }
                    } else {
                        errors += 1;
                    }
                    emit_line(&format!(
                        "{{\"suite\":\"gemm\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"m\":{m},\"k\":{k},\"n\":{n},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"gmac_per_s\":{gmac_per_s:.2},\"used_hmx\":{},\"used_udma\":{},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                        out.status,
                        out.used_hmx,
                        out.used_udma,
                        out.status == 0 && !non_finite && max_abs_err <= HMX_ERR_TOL,
                    ));
                }
                Err(e) => {
                    errors += 1;
                    emit_line(&format!(
                        "{{\"suite\":\"gemm\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"status\":-1,\"error\":\"{}\"}}",
                        json_escape(&e.message),
                    ));
                }
            }
        }
    }
    errors
}

fn run_conv1d_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let shapes: &[(usize, usize, usize, usize, usize, usize, usize, &str)] = if quick {
        &[(32, 32, 32, 3, 1, 1, 1, "quick_conv")]
    } else {
        &[
            (368, 1024, 1024, 3, 1, 1, 1, "c1024_k3_d1"),
            (7360, 256, 256, 7, 1, 9, 3, "c256_k7_d3"),
            (44161, 128, 128, 11, 1, 25, 5, "c128_k11_d5"),
        ]
    };
    let variants: &[(u32, &str)] = &[(0, "udma1_f32"), (SIREN_KFLAG_ACT_F16, "udma1_f16")];
    let iters = if quick { 1 } else { 2 };
    let mut errors = 0usize;

    for &(t_in, c_in, c_out, kernel, stride, pad, dilation, label) in shapes {
        let eff_k = (kernel - 1) * dilation + 1;
        let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
        let x = fill_det(404, t_in * c_in, 0.5);
        let x_f16: Vec<u16> = x.iter().map(|&v| f32_to_f16_clamped(v)).collect();
        let w = fill_det(505, c_out * c_in * kernel, 0.1);
        let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);
        let bias = fill_det(606, c_out, 0.05);

        let (mut x_slab, mut x16_slab, mut w_slab, mut sw_slab, mut b_slab, out_slab) =
            match (|| -> SirenResult<_> {
                Ok((
                    transport.alloc_slab_with_mode(x.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(x_f16.len() * 2, map_mode)?,
                    transport.alloc_slab_with_mode(w_tiles.len() * 2, map_mode)?,
                    transport.alloc_slab_with_mode(sw.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(bias.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(t_out * c_out * 4, map_mode)?,
                ))
            })() {
                Ok(slabs) => slabs,
                Err(e) => {
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                        json_escape(&e.message)
                    ));
                    errors += 1;
                    continue;
                }
            };

        x_slab.as_mut_slice()[..x.len() * 4].copy_from_slice(f32_slice_as_bytes(&x));
        x16_slab.as_mut_slice()[..x_f16.len() * 2].copy_from_slice(f16_slice_as_bytes(&x_f16));
        w_slab.as_mut_slice()[..w_tiles.len() * 2].copy_from_slice(f16_slice_as_bytes(&w_tiles));
        sw_slab.as_mut_slice()[..sw.len() * 4].copy_from_slice(f32_slice_as_bytes(&sw));
        b_slab.as_mut_slice()[..bias.len() * 4].copy_from_slice(f32_slice_as_bytes(&bias));
        x_slab.sync_for_device();
        x16_slab.sync_for_device();
        w_slab.sync_for_device();
        sw_slab.sync_for_device();
        b_slab.sync_for_device();
        out_slab.sync_for_device();

        let check_rows = sample_rows(t_out);
        let sample_c = c_out.min(32);
        let mut row_got = vec![0.0f32; c_out];

        for &(flags, variant) in variants {
            let act_f16 = (flags & SIREN_KFLAG_ACT_F16) != 0;
            let a_va = if act_f16 {
                x16_slab.dsp_va()
            } else {
                x_slab.dsp_va()
            };
            let req = SirenKernelIn {
                op: SIREN_OP_HMX_CONV1D_F16,
                flags,
                m: t_in as u32,
                n: c_out as u32,
                k: c_in as u32,
                kernel: kernel as u32,
                stride: stride as u32,
                pad: pad as u32,
                dilation: dilation as u32,
                groups: 1,
                iters,
                a_va,
                b_va: w_slab.dsp_va(),
                c_va: sw_slab.dsp_va(),
                d_va: b_slab.dsp_va(),
                out_va: out_slab.dsp_va(),
                ..SirenKernelIn::default()
            };
            match transport.run_kernel(&req) {
                Ok(out) => {
                    let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                    let macs = (t_out as f64)
                        * (c_out as f64)
                        * (c_in as f64)
                        * (kernel as f64)
                        * (iters as f64);
                    let gmac_per_s = if out.elapsed_us > 0 {
                        macs / (out.elapsed_us as f64 * 1e3)
                    } else {
                        0.0
                    };
                    let mut max_abs_err = 0.0f64;
                    let mut non_finite = false;
                    if out.status == 0 {
                        out_slab.sync_for_host();
                        let raw = out_slab.as_slice();
                        for &to in &check_rows {
                            read_row_as_f32(raw, to, c_out, act_f16, &mut row_got);
                            for oc in 0..sample_c {
                                let mut acc = bias[oc] as f64;
                                let w_oc_base = oc * c_in * kernel;
                                for tap in 0..kernel {
                                    let s = (to * stride + tap * dilation) as isize - pad as isize;
                                    if s < 0 || s >= t_in as isize {
                                        continue;
                                    }
                                    let x_row = &x[(s as usize) * c_in..((s as usize) + 1) * c_in];
                                    for (ic, &xv) in x_row.iter().enumerate() {
                                        acc +=
                                            (xv as f64) * (w[w_oc_base + ic * kernel + tap] as f64);
                                    }
                                }
                                update_err(
                                    &mut max_abs_err,
                                    &mut non_finite,
                                    row_got[oc],
                                    acc as f32,
                                );
                            }
                        }
                        if non_finite || max_abs_err > HMX_ERR_TOL {
                            errors += 1;
                        }
                    } else {
                        errors += 1;
                    }
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"t_in\":{t_in},\"c_in\":{c_in},\"c_out\":{c_out},\"k\":{kernel},\"d\":{dilation},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"gmac_per_s\":{gmac_per_s:.2},\"used_hmx\":{},\"used_udma\":{},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                        map_mode.as_str(),
                        out.status,
                        out.used_hmx,
                        out.used_udma,
                        out.status == 0 && !non_finite && max_abs_err <= HMX_ERR_TOL,
                    ));
                }
                Err(e) => {
                    errors += 1;
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"status\":-1,\"error\":\"{}\"}}",
                        json_escape(&e.message),
                    ));
                }
            }
        }
    }

    // Additional Step 2 shapes (keep the 3 original shapes above untouched for apples-to-apples).
    if !quick {
        let extra_cases: &[(usize, usize, usize, usize, usize, usize, usize, u32, &str)] = &[
            (
                44161,
                128,
                128,
                11,
                1,
                5,
                1,
                SIREN_KFLAG_ADD_RESIDUAL | SIREN_KFLAG_COMPUTE_STATS,
                "c128_k11_d1_res",
            ),
            (
                44161,
                128,
                128,
                11,
                1,
                25,
                5,
                SIREN_KFLAG_FUSE_ADAIN_SNAKE
                    | SIREN_KFLAG_USE_PRECOMP_STATS
                    | SIREN_KFLAG_COMPUTE_STATS,
                "c128_k11_d5_fused_adain_snake",
            ),
            (736, 1090, 512, 3, 1, 1, 1, 0, "c1090_c512_k3"),
            (44161, 22, 256, 12, 6, 3, 1, 0, "noise_c22_c256_k12_s6"),
        ];
        for &(t_in, c_in, c_out, kernel, stride, pad, dilation, flags, label) in extra_cases {
            let eff_k = (kernel - 1) * dilation + 1;
            let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
            let x = fill_det(1404, t_in * c_in, 0.5);
            let w = fill_det(1505, c_out * c_in * kernel, 0.1);
            let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);
            let bias = fill_det(1606, c_out, 0.05);
            let want_res = (flags & SIREN_KFLAG_ADD_RESIDUAL) != 0;
            let want_stats = (flags & SIREN_KFLAG_COMPUTE_STATS) != 0;
            let want_fuse = (flags & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0;

            let res_vec = if want_res {
                fill_det(1707, t_out * c_out, 0.25)
            } else {
                Vec::new()
            };
            let gamma = if want_fuse {
                fill_det(1801, c_in, 0.3)
            } else {
                Vec::new()
            };
            let beta = if want_fuse {
                fill_det(1802, c_in, 0.2)
            } else {
                Vec::new()
            };
            let alpha: Vec<f32> = if want_fuse {
                fill_det(1803, c_in, 0.8)
                    .into_iter()
                    .map(|v| v.abs() + 0.25)
                    .collect()
            } else {
                Vec::new()
            };
            let in_stats: Vec<f32> = if want_fuse {
                let mut st = vec![0.0f32; 2 * c_in];
                for t in 0..t_in {
                    for c in 0..c_in {
                        let v = x[t * c_in + c];
                        st[c] += v;
                        st[c_in + c] += v * v;
                    }
                }
                st
            } else {
                Vec::new()
            };

            let (x_slab, w_slab, sw_slab, b_slab, out_slab) = match (|| -> SirenResult<_> {
                Ok((
                    alloc_f32_slab(transport, map_mode, &x)?,
                    alloc_f16_slab(transport, map_mode, &w_tiles)?,
                    alloc_f32_slab(transport, map_mode, &sw)?,
                    alloc_f32_slab(transport, map_mode, &bias)?,
                    transport.alloc_slab_with_mode(t_out * c_out * 4, map_mode)?,
                ))
            })() {
                Ok(slabs) => slabs,
                Err(e) => {
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                        json_escape(&e.message)
                    ));
                    errors += 1;
                    continue;
                }
            };
            out_slab.sync_for_device();
            let res_slab = if want_res {
                alloc_f32_slab(transport, map_mode, &res_vec).ok()
            } else {
                None
            };
            let stats_slab = if want_stats {
                transport
                    .alloc_slab_with_mode(2 * c_out * 4, map_mode)
                    .ok()
                    .inspect(|s| s.sync_for_device())
            } else {
                None
            };
            let g_slab = if want_fuse {
                alloc_f32_slab(transport, map_mode, &gamma).ok()
            } else {
                None
            };
            let be_slab = if want_fuse {
                alloc_f32_slab(transport, map_mode, &beta).ok()
            } else {
                None
            };
            let a_slab = if want_fuse {
                alloc_f32_slab(transport, map_mode, &alpha).ok()
            } else {
                None
            };
            let ist_slab = if want_fuse {
                alloc_f32_slab(transport, map_mode, &in_stats).ok()
            } else {
                None
            };
            let desc_slab = if want_fuse {
                let (Some(gs), Some(bs), Some(as_), Some(ists)) =
                    (&g_slab, &be_slab, &a_slab, &ist_slab)
                else {
                    errors += 1;
                    continue;
                };
                let desc = SirenAdainSnakeDesc {
                    gamma_va: gs.dsp_va(),
                    beta_va: bs.dsp_va(),
                    alpha_va: as_.dsp_va(),
                    in_stats_va: ists.dsp_va(),
                    eps: 1e-5,
                    reserved: [0; 7],
                };
                let mut ds = match transport.alloc_slab_with_mode(64, map_mode) {
                    Ok(s) => s,
                    Err(_) => {
                        errors += 1;
                        continue;
                    }
                };
                ds.as_mut_slice()[..64].copy_from_slice(as_bytes(&desc));
                ds.sync_for_device();
                Some(ds)
            } else {
                None
            };

            let req = SirenKernelIn {
                op: SIREN_OP_HMX_CONV1D_F16,
                flags,
                m: t_in as u32,
                n: c_out as u32,
                k: c_in as u32,
                kernel: kernel as u32,
                stride: stride as u32,
                pad: pad as u32,
                dilation: dilation as u32,
                groups: 1,
                iters,
                a_va: x_slab.dsp_va(),
                b_va: w_slab.dsp_va(),
                c_va: sw_slab.dsp_va(),
                d_va: b_slab.dsp_va(),
                e_va: res_slab.as_ref().map_or(0, |s| s.dsp_va()),
                f_va: stats_slab.as_ref().map_or(0, |s| s.dsp_va()),
                out_va: out_slab.dsp_va(),
                aux_va: desc_slab.as_ref().map_or(0, |s| s.dsp_va()),
                ..SirenKernelIn::default()
            };
            match transport.run_kernel(&req) {
                Ok(out) => {
                    let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                    let macs = (t_out as f64)
                        * (c_out as f64)
                        * (c_in as f64)
                        * (kernel as f64)
                        * (iters as f64);
                    let gmac_per_s = if out.elapsed_us > 0 {
                        macs / (out.elapsed_us as f64 * 1e3)
                    } else {
                        0.0
                    };
                    let mut max_abs_err = 0.0f64;
                    let mut non_finite = false;
                    if out.status == 0 {
                        let x_eff = if want_fuse {
                            let normed = cpu_adain_1d(&x, &gamma, &beta, t_in, c_in, 1e-5);
                            let mut s = vec![0.0f32; normed.len()];
                            for t in 0..t_in {
                                for c in 0..c_in {
                                    let y = normed[t * c_in + c] as f64;
                                    let a = alpha[c] as f64;
                                    let sv = (a * y).sin();
                                    s[t * c_in + c] = (y + (sv * sv) / a) as f32;
                                }
                            }
                            s
                        } else {
                            x.clone()
                        };
                        out_slab.sync_for_host();
                        let raw = out_slab.as_slice();
                        let check_rows = sample_rows(t_out);
                        let sample_c = c_out.min(32);
                        let mut row_got = vec![0.0f32; c_out];
                        let mut ref_row = vec![0.0f32; c_out];
                        for &to in &check_rows {
                            read_row_as_f32(raw, to, c_out, false, &mut row_got);
                            cpu_conv1d_row(
                                &x_eff,
                                &w,
                                &bias,
                                t_in,
                                c_in,
                                c_out,
                                kernel,
                                stride,
                                pad,
                                dilation,
                                to,
                                &mut ref_row,
                            );
                            for oc in 0..sample_c {
                                let mut exp = ref_row[oc];
                                if want_res {
                                    exp += res_vec[to * c_out + oc];
                                }
                                update_err(&mut max_abs_err, &mut non_finite, row_got[oc], exp);
                            }
                        }
                        if non_finite || max_abs_err > HMX_ERR_TOL {
                            errors += 1;
                        }
                    } else {
                        errors += 1;
                    }
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"variant\":\"udma1_f32\",\"t_in\":{t_in},\"c_in\":{c_in},\"c_out\":{c_out},\"k\":{kernel},\"d\":{dilation},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"gmac_per_s\":{gmac_per_s:.2},\"used_hmx\":{},\"used_udma\":{},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                        map_mode.as_str(),
                        out.status,
                        out.used_hmx,
                        out.used_udma,
                        out.status == 0 && !non_finite && max_abs_err <= HMX_ERR_TOL,
                    ));
                }
                Err(e) => {
                    errors += 1;
                    emit_line(&format!(
                        "{{\"suite\":\"conv1d\",\"shape\":\"{label}\",\"variant\":\"udma1_f32\",\"status\":-1,\"error\":\"{}\"}}",
                        json_escape(&e.message),
                    ));
                }
            }
        }
    }
    errors
}

fn run_convt1d_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let shapes: &[(usize, usize, usize, usize, usize, usize, &str)] = if quick {
        &[(16, 32, 32, 4, 2, 1, "quick_ups")]
    } else {
        &[
            (736, 512, 256, 20, 10, 5, "ups_512_256_s10"),
            (7360, 256, 128, 12, 6, 3, "ups_256_128_s6"),
        ]
    };
    let variants: &[(u32, &str)] = &[(0, "udma1_f32"), (SIREN_KFLAG_ACT_F16, "udma1_f16")];
    let iters = if quick { 1 } else { 2 };
    let mut errors = 0usize;

    for &(t_in, c_in, c_out, kernel, stride, pad, label) in shapes {
        let t_out = (t_in - 1) * stride + kernel - 2 * pad;
        let x = fill_det(707, t_in * c_in, 0.5);
        let x_f16: Vec<u16> = x.iter().map(|&v| f32_to_f16_clamped(v)).collect();
        let w = fill_det(808, c_in * c_out * kernel, 0.1);
        let (w_tiles, sw) = pack_hmx_convt1d_upsample_weights_f32(&w, c_in, c_out, kernel);
        let bias = fill_det(909, c_out, 0.05);

        let (mut x_slab, mut x16_slab, mut w_slab, mut sw_slab, mut b_slab, out_slab) =
            match (|| -> SirenResult<_> {
                Ok((
                    transport.alloc_slab_with_mode(x.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(x_f16.len() * 2, map_mode)?,
                    transport.alloc_slab_with_mode(w_tiles.len() * 2, map_mode)?,
                    transport.alloc_slab_with_mode(sw.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(bias.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(t_out * c_out * 4, map_mode)?,
                ))
            })() {
                Ok(slabs) => slabs,
                Err(e) => {
                    emit_line(&format!(
                        "{{\"suite\":\"convt1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                        json_escape(&e.message)
                    ));
                    errors += 1;
                    continue;
                }
            };

        x_slab.as_mut_slice()[..x.len() * 4].copy_from_slice(f32_slice_as_bytes(&x));
        x16_slab.as_mut_slice()[..x_f16.len() * 2].copy_from_slice(f16_slice_as_bytes(&x_f16));
        w_slab.as_mut_slice()[..w_tiles.len() * 2].copy_from_slice(f16_slice_as_bytes(&w_tiles));
        sw_slab.as_mut_slice()[..sw.len() * 4].copy_from_slice(f32_slice_as_bytes(&sw));
        b_slab.as_mut_slice()[..bias.len() * 4].copy_from_slice(f32_slice_as_bytes(&bias));
        x_slab.sync_for_device();
        x16_slab.sync_for_device();
        w_slab.sync_for_device();
        sw_slab.sync_for_device();
        b_slab.sync_for_device();
        out_slab.sync_for_device();

        let check_rows = sample_rows(t_out);
        let sample_c = c_out.min(32);
        let mut row_got = vec![0.0f32; c_out];

        for &(flags, variant) in variants {
            let act_f16 = (flags & SIREN_KFLAG_ACT_F16) != 0;
            let a_va = if act_f16 {
                x16_slab.dsp_va()
            } else {
                x_slab.dsp_va()
            };
            let req = SirenKernelIn {
                op: SIREN_OP_HMX_CONVT1D_UPS,
                flags,
                m: t_in as u32,
                n: c_out as u32,
                k: c_in as u32,
                kernel: kernel as u32,
                stride: stride as u32,
                pad: pad as u32,
                dilation: 1,
                groups: 1,
                iters,
                a_va,
                b_va: w_slab.dsp_va(),
                c_va: sw_slab.dsp_va(),
                d_va: b_slab.dsp_va(),
                out_va: out_slab.dsp_va(),
                ..SirenKernelIn::default()
            };
            match transport.run_kernel(&req) {
                Ok(out) => {
                    let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                    let macs = (t_in as f64)
                        * (c_in as f64)
                        * (c_out as f64)
                        * (kernel as f64)
                        * (iters as f64);
                    let gmac_per_s = if out.elapsed_us > 0 {
                        macs / (out.elapsed_us as f64 * 1e3)
                    } else {
                        0.0
                    };
                    let mut max_abs_err = 0.0f64;
                    let mut non_finite = false;
                    if out.status == 0 {
                        out_slab.sync_for_host();
                        let raw = out_slab.as_slice();
                        for &p in &check_rows {
                            read_row_as_f32(raw, p, c_out, act_f16, &mut row_got);
                            let p_pad = p + pad;
                            for oc in 0..sample_c {
                                let mut acc = bias[oc] as f64;
                                for k_tap in 0..kernel {
                                    if p_pad < k_tap {
                                        continue;
                                    }
                                    let num = p_pad - k_tap;
                                    if num % stride != 0 {
                                        continue;
                                    }
                                    let ti = num / stride;
                                    if ti >= t_in {
                                        continue;
                                    }
                                    let x_row = &x[ti * c_in..(ti + 1) * c_in];
                                    for (ic, &xv) in x_row.iter().enumerate() {
                                        acc += (xv as f64)
                                            * (w[(ic * c_out + oc) * kernel + k_tap] as f64);
                                    }
                                }
                                update_err(
                                    &mut max_abs_err,
                                    &mut non_finite,
                                    row_got[oc],
                                    acc as f32,
                                );
                            }
                        }
                        if non_finite || max_abs_err > HMX_ERR_TOL {
                            errors += 1;
                        }
                    } else {
                        errors += 1;
                    }
                    emit_line(&format!(
                        "{{\"suite\":\"convt1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"t_in\":{t_in},\"t_out\":{t_out},\"c_in\":{c_in},\"c_out\":{c_out},\"k\":{kernel},\"s\":{stride},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"gmac_per_s\":{gmac_per_s:.2},\"used_hmx\":{},\"used_udma\":{},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                        map_mode.as_str(),
                        out.status,
                        out.used_hmx,
                        out.used_udma,
                        out.status == 0 && !non_finite && max_abs_err <= HMX_ERR_TOL,
                    ));
                }
                Err(e) => {
                    errors += 1;
                    emit_line(&format!(
                        "{{\"suite\":\"convt1d\",\"shape\":\"{label}\",\"variant\":\"{variant}\",\"status\":-1,\"error\":\"{}\"}}",
                        json_escape(&e.message),
                    ));
                }
            }
        }
    }
    errors
}

fn run_vec_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let shapes: &[(usize, usize, &str)] = if quick {
        &[(64, 32, "quick_vec")]
    } else {
        &[(7360, 256, "t7360_c256"), (44161, 128, "t44161_c128")]
    };
    let iters = if quick { 1 } else { 4 };
    let eps = 1e-5f32;
    let mut errors = 0usize;

    for &(t, c, label) in shapes {
        let x = fill_det(1001, t * c, 2.0);
        let gamma = fill_det(1002, c, 0.5);
        let beta = fill_det(1003, c, 0.25);
        let alpha: Vec<f32> = fill_det(1004, c, 1.0)
            .into_iter()
            .map(|v| v.abs() + 0.25)
            .collect();
        let (mut x_slab, mut g_slab, mut b_slab, mut a_slab, out_slab) =
            match (|| -> SirenResult<_> {
                Ok((
                    transport.alloc_slab_with_mode(x.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(gamma.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(beta.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(alpha.len() * 4, map_mode)?,
                    transport.alloc_slab_with_mode(x.len() * 4, map_mode)?,
                ))
            })() {
                Ok(slabs) => slabs,
                Err(e) => {
                    emit_line(&format!(
                        "{{\"suite\":\"vec\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                        json_escape(&e.message)
                    ));
                    errors += 1;
                    continue;
                }
            };
        x_slab.as_mut_slice()[..x.len() * 4].copy_from_slice(f32_slice_as_bytes(&x));
        g_slab.as_mut_slice()[..gamma.len() * 4].copy_from_slice(f32_slice_as_bytes(&gamma));
        b_slab.as_mut_slice()[..beta.len() * 4].copy_from_slice(f32_slice_as_bytes(&beta));
        a_slab.as_mut_slice()[..alpha.len() * 4].copy_from_slice(f32_slice_as_bytes(&alpha));
        x_slab.sync_for_device();
        g_slab.sync_for_device();
        b_slab.sync_for_device();
        a_slab.sync_for_device();
        out_slab.sync_for_device();

        let check_rows = sample_rows(t);
        let sample_c = c.min(64);
        let mut mean = vec![0.0f64; sample_c];
        let mut inv_std = vec![0.0f64; sample_c];
        for ch in 0..sample_c {
            let mut sum = 0.0f64;
            for ti in 0..t {
                sum += x[ti * c + ch] as f64;
            }
            let m = sum / t as f64;
            let mut var = 0.0f64;
            for ti in 0..t {
                let d = x[ti * c + ch] as f64 - m;
                var += d * d;
            }
            mean[ch] = m;
            inv_std[ch] = 1.0f64 / (var / t as f64 + eps as f64).sqrt();
        }
        let mut row_got = vec![0.0f32; c];

        // adain_1d
        let adain_req = SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_1D,
            m: t as u32,
            n: c as u32,
            iters,
            fparam0: eps,
            a_va: x_slab.dsp_va(),
            b_va: g_slab.dsp_va(),
            c_va: b_slab.dsp_va(),
            out_va: out_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        match transport.run_kernel(&adain_req) {
            Ok(out) => {
                let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                let mut max_abs_err = 0.0f64;
                let mut non_finite = false;
                if out.status == 0 {
                    out_slab.sync_for_host();
                    let raw = out_slab.as_slice();
                    for &ti in &check_rows {
                        read_row_as_f32(raw, ti, c, false, &mut row_got);
                        for ch in 0..sample_c {
                            let exp = (1.0 + gamma[ch] as f64)
                                * (x[ti * c + ch] as f64 - mean[ch])
                                * inv_std[ch]
                                + beta[ch] as f64;
                            update_err(&mut max_abs_err, &mut non_finite, row_got[ch], exp as f32);
                        }
                    }
                    if non_finite || max_abs_err > HVX_ERR_TOL {
                        errors += 1;
                    }
                } else {
                    errors += 1;
                }
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"adain_1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"t\":{t},\"c\":{c},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                    map_mode.as_str(),
                    out.status,
                    out.status == 0 && !non_finite && max_abs_err <= HVX_ERR_TOL,
                ));
            }
            Err(e) => {
                errors += 1;
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"adain_1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"{}\"}}",
                    json_escape(&e.message),
                ));
            }
        }

        // snake_1d
        let snake_req = SirenKernelIn {
            op: SIREN_OP_HVX_SNAKE_1D,
            m: t as u32,
            n: c as u32,
            iters,
            a_va: x_slab.dsp_va(),
            b_va: a_slab.dsp_va(),
            out_va: out_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        match transport.run_kernel(&snake_req) {
            Ok(out) => {
                let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                let mut max_abs_err = 0.0f64;
                let mut non_finite = false;
                if out.status == 0 {
                    out_slab.sync_for_host();
                    let raw = out_slab.as_slice();
                    for &ti in &check_rows {
                        read_row_as_f32(raw, ti, c, false, &mut row_got);
                        for ch in 0..sample_c {
                            let xv = x[ti * c + ch] as f64;
                            let av = alpha[ch] as f64;
                            let s = (av * xv).sin();
                            let exp = xv + (s * s) / av;
                            update_err(&mut max_abs_err, &mut non_finite, row_got[ch], exp as f32);
                        }
                    }
                    if non_finite || max_abs_err > HVX_ERR_TOL {
                        errors += 1;
                    }
                } else {
                    errors += 1;
                }
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"snake_1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"t\":{t},\"c\":{c},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                    map_mode.as_str(),
                    out.status,
                    out.status == 0 && !non_finite && max_abs_err <= HVX_ERR_TOL,
                ));
            }
            Err(e) => {
                errors += 1;
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"snake_1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"{}\"}}",
                    json_escape(&e.message),
                ));
            }
        }

        // adain_snake_1d (fused)
        let fused_req = SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_SNAKE_1D,
            m: t as u32,
            n: c as u32,
            iters,
            fparam0: eps,
            a_va: x_slab.dsp_va(),
            b_va: g_slab.dsp_va(),
            c_va: b_slab.dsp_va(),
            d_va: a_slab.dsp_va(),
            out_va: out_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        match transport.run_kernel(&fused_req) {
            Ok(out) => {
                let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                let mut max_abs_err = 0.0f64;
                let mut non_finite = false;
                if out.status == 0 {
                    out_slab.sync_for_host();
                    let raw = out_slab.as_slice();
                    for &ti in &check_rows {
                        read_row_as_f32(raw, ti, c, false, &mut row_got);
                        for ch in 0..sample_c {
                            let y = (1.0 + gamma[ch] as f64)
                                * (x[ti * c + ch] as f64 - mean[ch])
                                * inv_std[ch]
                                + beta[ch] as f64;
                            let av = alpha[ch] as f64;
                            let s = (av * y).sin();
                            let exp = y + (s * s) / av;
                            update_err(&mut max_abs_err, &mut non_finite, row_got[ch], exp as f32);
                        }
                    }
                    if non_finite || max_abs_err > HVX_ERR_TOL {
                        errors += 1;
                    }
                } else {
                    errors += 1;
                }
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"adain_snake_1d\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"t\":{t},\"c\":{c},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                    map_mode.as_str(),
                    out.status,
                    out.status == 0 && !non_finite && max_abs_err <= HVX_ERR_TOL,
                ));
            }
            Err(e) => {
                errors += 1;
                emit_line(&format!(
                    "{{\"suite\":\"vec\",\"op\":\"adain_snake_1d\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"{}\"}}",
                    json_escape(&e.message),
                ));
            }
        }
    }
    errors
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn bilstm_ref_dir(
    x: &[f32],
    t_len: usize,
    d: usize,
    h: usize,
    w_ih: &[f32],
    w_hh: &[f32],
    bias: &[f32],
    reverse: bool,
    out: &mut [f32],
    out_off: usize,
) {
    let h4 = 4 * h;
    let out_stride = 2 * h;
    let mut h_state = vec![0.0f32; h];
    let mut c_state = vec![0.0f32; h];
    let mut gates = vec![0.0f32; h4];
    for step in 0..t_len {
        let t = if reverse { t_len - 1 - step } else { step };
        let x_t = &x[t * d..(t + 1) * d];
        for g in 0..h4 {
            let mut acc = bias[g];
            let w_ih_row = &w_ih[g * d..(g + 1) * d];
            for (&xv, &wv) in x_t.iter().zip(w_ih_row.iter()) {
                acc += xv * wv;
            }
            let w_hh_row = &w_hh[g * h..(g + 1) * h];
            for (&hv, &wv) in h_state.iter().zip(w_hh_row.iter()) {
                acc += hv * wv;
            }
            gates[g] = acc;
        }
        let o_row = &mut out[t * out_stride + out_off..t * out_stride + out_off + h];
        for j in 0..h {
            let gi = sigmoid_f32(gates[j]);
            let gf = sigmoid_f32(gates[h + j]);
            let gg = gates[2 * h + j].tanh();
            let go = sigmoid_f32(gates[3 * h + j]);
            let c_new = gf * c_state[j] + gi * gg;
            let h_new = go * c_new.tanh();
            c_state[j] = c_new;
            h_state[j] = h_new;
            o_row[j] = h_new;
        }
    }
}

fn run_bilstm_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let shapes: &[(usize, usize, usize, &str)] = if quick {
        &[(16, 64, 32, "quick_bilstm")]
    } else {
        &[
            (150, 640, 256, "t150_d640_h256"),
            (368, 640, 256, "t368_d640_h256"),
        ]
    };
    let iters = if quick { 1 } else { 2 };
    let mut errors = 0usize;

    for &(t, d, h, label) in shapes {
        let h4 = 4 * h;
        let x = fill_det(1101, t * d, 0.25);
        let w_ih_fwd = fill_det(1102, h4 * d, 0.05);
        let w_hh_fwd = fill_det(1103, h4 * h, 0.05);
        let b_fwd = fill_det(1104, h4, 0.05);
        let w_ih_bwd = fill_det(1105, h4 * d, 0.05);
        let w_hh_bwd = fill_det(1106, h4 * h, 0.05);
        let b_bwd = fill_det(1107, h4, 0.05);

        let (w_ih_fwd_t, sw_ih_fwd) = pack_hmx_gemm_weights_f32(&w_ih_fwd, h4, d);
        let (w_ih_bwd_t, sw_ih_bwd) = pack_hmx_gemm_weights_f32(&w_ih_bwd, h4, d);
        let (w_hh_fwd_h, sw_hh_fwd) = pack_hmx_bilstm_whh_f32(&w_hh_fwd, h);
        let (w_hh_bwd_h, sw_hh_bwd) = pack_hmx_bilstm_whh_f32(&w_hh_bwd, h);

        let alloc_f32 = |data: &[f32]| -> SirenResult<Box<dyn crate::fastrpc::DspSlab>> {
            let mut s = transport.alloc_slab_with_mode(data.len() * 4, map_mode)?;
            s.as_mut_slice()[..data.len() * 4].copy_from_slice(f32_slice_as_bytes(data));
            s.sync_for_device();
            Ok(s)
        };
        let alloc_f16 = |data: &[u16]| -> SirenResult<Box<dyn crate::fastrpc::DspSlab>> {
            let mut s = transport.alloc_slab_with_mode(data.len() * 2, map_mode)?;
            s.as_mut_slice()[..data.len() * 2].copy_from_slice(f16_slice_as_bytes(data));
            s.sync_for_device();
            Ok(s)
        };

        let (
            x_s,
            wif_s,
            swif_s,
            bf_s,
            wib_s,
            swib_s,
            bb_s,
            whf_s,
            swhf_s,
            whb_s,
            swhb_s,
            scratch_s,
            out_s,
            mut desc_s,
        ) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32(&x)?,
                alloc_f16(&w_ih_fwd_t)?,
                alloc_f32(&sw_ih_fwd)?,
                alloc_f32(&b_fwd)?,
                alloc_f16(&w_ih_bwd_t)?,
                alloc_f32(&sw_ih_bwd)?,
                alloc_f32(&b_bwd)?,
                alloc_f16(&w_hh_fwd_h)?,
                alloc_f32(&sw_hh_fwd)?,
                alloc_f16(&w_hh_bwd_h)?,
                alloc_f32(&sw_hh_bwd)?,
                transport.alloc_slab_with_mode(2 * t * h4 * 4, map_mode)?,
                transport.alloc_slab_with_mode(t * 2 * h * 4, map_mode)?,
                transport.alloc_slab_with_mode(std::mem::size_of::<SirenBiLstmDesc>(), map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_line(&format!(
                    "{{\"suite\":\"bilstm\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"slab_alloc_failed: {}\"}}",
                    json_escape(&e.message)
                ));
                errors += 1;
                continue;
            }
        };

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
        let desc_bytes = as_bytes(&desc);
        desc_s.as_mut_slice()[..desc_bytes.len()].copy_from_slice(desc_bytes);
        desc_s.sync_for_device();
        scratch_s.sync_for_device();
        out_s.sync_for_device();

        let req = SirenKernelIn {
            op: SIREN_OP_HVX_BILSTM,
            m: t as u32,
            n: h as u32,
            k: d as u32,
            iters,
            a_va: x_s.dsp_va(),
            b_va: desc_s.dsp_va(),
            out_va: out_s.dsp_va(),
            ..SirenKernelIn::default()
        };

        match transport.run_kernel(&req) {
            Ok(out) => {
                let elapsed_ms = out.elapsed_us as f64 / 1000.0;
                let us_per_step = if t > 0 && iters > 0 {
                    out.elapsed_us as f64 / (t as f64 * iters as f64)
                } else {
                    0.0
                };
                let mut max_abs_err = 0.0f64;
                let mut non_finite = false;
                if out.status == 0 {
                    out_s.sync_for_host();
                    let mut ref_out = vec![0.0f32; t * 2 * h];
                    bilstm_ref_dir(
                        &x,
                        t,
                        d,
                        h,
                        &w_ih_fwd,
                        &w_hh_fwd,
                        &b_fwd,
                        false,
                        &mut ref_out,
                        0,
                    );
                    bilstm_ref_dir(
                        &x,
                        t,
                        d,
                        h,
                        &w_ih_bwd,
                        &w_hh_bwd,
                        &b_bwd,
                        true,
                        &mut ref_out,
                        h,
                    );
                    let raw = out_s.as_slice();
                    let mut row_got = vec![0.0f32; 2 * h];
                    for &ti in &sample_rows(t) {
                        read_row_as_f32(raw, ti, 2 * h, false, &mut row_got);
                        for j in 0..(2 * h) {
                            update_err(
                                &mut max_abs_err,
                                &mut non_finite,
                                row_got[j],
                                ref_out[ti * 2 * h + j],
                            );
                        }
                    }
                    if non_finite || max_abs_err > HMX_ERR_TOL {
                        errors += 1;
                    }
                } else {
                    errors += 1;
                }
                emit_line(&format!(
                    "{{\"suite\":\"bilstm\",\"map_mode\":\"{}\",\"shape\":\"{label}\",\"t\":{t},\"d\":{d},\"h\":{h},\"iters\":{iters},\"status\":{},\"elapsed_ms\":{elapsed_ms:.4},\"us_per_step\":{us_per_step:.2},\"used_hmx\":{},\"used_udma\":{},\"max_abs_err\":{max_abs_err:.6},\"err_ok\":{}}}",
                    map_mode.as_str(),
                    out.status,
                    out.used_hmx,
                    out.used_udma,
                    out.status == 0 && !non_finite && max_abs_err <= HMX_ERR_TOL,
                ));
            }
            Err(e) => {
                errors += 1;
                emit_line(&format!(
                    "{{\"suite\":\"bilstm\",\"shape\":\"{label}\",\"status\":-1,\"error\":\"{}\"}}",
                    json_escape(&e.message),
                ));
            }
        }
    }
    errors
}

fn emit_ops_case(
    case: &str,
    max_abs_err: f64,
    tol: f64,
    elapsed_ms: f64,
    non_finite: bool,
    status: i32,
    errors: &mut usize,
) {
    let ok = status == 0 && !non_finite && max_abs_err.is_finite() && max_abs_err <= tol;
    if !ok {
        *errors += 1;
    }
    emit_line(&format!(
        "{{\"suite\":\"ops\",\"case\":\"{}\",\"max_abs_err\":{max_abs_err:.6},\"tol\":{tol:.6},\"elapsed_ms\":{elapsed_ms:.4},\"non_finite\":{non_finite},\"status\":{status},\"ok\":{ok}}}",
        json_escape(case),
    ));
}

fn emit_ops_err(case: &str, tol: f64, msg: &str, errors: &mut usize) {
    *errors += 1;
    emit_line(&format!(
        "{{\"suite\":\"ops\",\"case\":\"{}\",\"max_abs_err\":0.0,\"tol\":{tol:.6},\"elapsed_ms\":0.0,\"non_finite\":false,\"status\":-1,\"ok\":false,\"error\":\"{}\"}}",
        json_escape(case),
        json_escape(msg),
    ));
}

fn is_invalid_arg_rejection(res: &SirenResult<SirenKernelOut>) -> bool {
    matches!(res, Ok(o) if o.status == -2)
}

fn alloc_f32_slab(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    data: &[f32],
) -> SirenResult<Box<dyn crate::fastrpc::DspSlab>> {
    let mut s = transport.alloc_slab_with_mode((data.len() * 4).max(64), map_mode)?;
    s.as_mut_slice()[..data.len() * 4].copy_from_slice(f32_slice_as_bytes(data));
    s.sync_for_device();
    Ok(s)
}

fn alloc_f16_slab(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    data: &[u16],
) -> SirenResult<Box<dyn crate::fastrpc::DspSlab>> {
    let mut s = transport.alloc_slab_with_mode((data.len() * 2).max(64), map_mode)?;
    s.as_mut_slice()[..data.len() * 2].copy_from_slice(f16_slice_as_bytes(data));
    s.sync_for_device();
    Ok(s)
}

fn read_slab_f32(slab: &dyn crate::fastrpc::DspSlab, len: usize) -> Vec<f32> {
    slab.sync_for_host();
    let mut out = vec![0.0f32; len];
    copy_bytes_to_f32(&slab.as_slice()[..len * 4], &mut out);
    out
}

fn check_all_f32(got: &[f32], expected: &[f32]) -> (f64, bool) {
    let mut max_err = 0.0f64;
    let mut non_finite = false;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        update_err(&mut max_err, &mut non_finite, g, e);
    }
    (max_err, non_finite)
}

fn cpu_adain_1d(x: &[f32], gamma: &[f32], beta: &[f32], t: usize, c: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ch in 0..c {
        let mut sum = 0.0f64;
        for ti in 0..t {
            sum += x[ti * c + ch] as f64;
        }
        let mean = sum / t as f64;
        let mut var = 0.0f64;
        for ti in 0..t {
            let d = x[ti * c + ch] as f64 - mean;
            var += d * d;
        }
        let inv_std = 1.0f64 / (var / t as f64 + eps as f64).sqrt();
        let g = 1.0f64 + gamma[ch] as f64;
        let b = beta[ch] as f64;
        for ti in 0..t {
            out[ti * c + ch] = (g * (x[ti * c + ch] as f64 - mean) * inv_std + b) as f32;
        }
    }
    out
}

fn cpu_layernorm(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    t: usize,
    c: usize,
    eps: f32,
    adaptive: bool,
) -> Vec<f32> {
    let mut out = vec![0.0f32; t * c];
    for ti in 0..t {
        let row = &x[ti * c..(ti + 1) * c];
        let mut sum = 0.0f64;
        for &v in row {
            sum += v as f64;
        }
        let mean = sum / c as f64;
        let mut var = 0.0f64;
        for &v in row {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = 1.0f64 / (var / c as f64 + eps as f64).sqrt();
        for ch in 0..c {
            let g = if adaptive {
                1.0f64 + gamma[ch] as f64
            } else {
                gamma[ch] as f64
            };
            out[ti * c + ch] = (g * (row[ch] as f64 - mean) * inv_std + beta[ch] as f64) as f32;
        }
    }
    out
}

fn cpu_conv1d_row(
    x: &[f32],
    w_oik: &[f32],
    bias: &[f32],
    t_in: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    to: usize,
    out_row: &mut [f32],
) {
    for (oc, slot) in out_row.iter_mut().enumerate().take(c_out) {
        let mut acc = bias[oc] as f64;
        let w_oc = oc * c_in * kernel;
        for tap in 0..kernel {
            let s = (to * stride + tap * dilation) as isize - pad as isize;
            if s < 0 || s >= t_in as isize {
                continue;
            }
            let x_row = &x[(s as usize) * c_in..((s as usize) + 1) * c_in];
            for (ic, &xv) in x_row.iter().enumerate() {
                acc += (xv as f64) * (w_oik[w_oc + ic * kernel + tap] as f64);
            }
        }
        *slot = acc as f32;
    }
}

fn ops_bidir_attn(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    t_len: usize,
    errors: &mut usize,
) {
    let n_heads = 12usize;
    let hd = 64usize;
    let d = n_heads * hd;
    let case = format!("hmx_bidir_attn_t{t_len}_h{n_heads}_d{hd}");
    let tol = 1e-2f64;

    let q = fill_det(2101 + t_len as u32, t_len * d, 3.0);
    let k = fill_det(2102 + t_len as u32, t_len * d, 3.0);
    let v = fill_det(2103 + t_len as u32, t_len * d, 3.0);
    let (qs, ks, vs, os) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &q)?,
            alloc_f32_slab(transport, map_mode, &k)?,
            alloc_f32_slab(transport, map_mode, &v)?,
            transport.alloc_slab_with_mode(t_len * d * 4, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                &case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    os.sync_for_device();
    let req = SirenKernelIn {
        op: SIREN_OP_HMX_BIDIR_ATTN,
        m: t_len as u32,
        groups: n_heads as u32,
        head_dim: hd as u32,
        a_va: qs.dsp_va(),
        b_va: ks.dsp_va(),
        c_va: vs.dsp_va(),
        out_va: os.dsp_va(),
        ..SirenKernelIn::default()
    };
    match transport.run_kernel(&req) {
        Ok(out) => {
            let elapsed_ms = out.elapsed_us as f64 / 1000.0;
            if out.status != 0 {
                emit_ops_case(&case, 0.0, tol, elapsed_ms, false, out.status, errors);
                return;
            }
            let got = read_slab_f32(os.as_ref(), t_len * d);
            let scale = 1.0f64 / (hd as f64).sqrt();
            let mut max_err = 0.0f64;
            let mut non_finite = false;
            let mut scores = vec![0.0f64; t_len];
            for h in 0..n_heads {
                for qi in 0..t_len {
                    let mut mx = f64::NEG_INFINITY;
                    for (ki, sc) in scores.iter_mut().enumerate().take(t_len) {
                        let mut dot = 0.0f64;
                        for j in 0..hd {
                            dot +=
                                (q[qi * d + h * hd + j] as f64) * (k[ki * d + h * hd + j] as f64);
                        }
                        *sc = dot * scale;
                        if *sc > mx {
                            mx = *sc;
                        }
                    }
                    let mut sum = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - mx).exp();
                        sum += *sc;
                    }
                    let inv_sum = 1.0 / sum;
                    for j in 0..hd {
                        let mut acc = 0.0f64;
                        for (ki, &sc) in scores.iter().enumerate() {
                            acc += (sc * inv_sum) * (v[ki * d + h * hd + j] as f64);
                        }
                        update_err(
                            &mut max_err,
                            &mut non_finite,
                            got[qi * d + h * hd + j],
                            acc as f32,
                        );
                    }
                }
            }
            emit_ops_case(&case, max_err, tol, elapsed_ms, non_finite, 0, errors);
        }
        Err(e) => emit_ops_err(&case, tol, &e.message, errors),
    }
}

fn ops_gemm_case(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    case: &str,
    m: usize,
    k: usize,
    n: usize,
    add_residual: bool,
    seed: u32,
    errors: &mut usize,
) {
    let tol = 0.05f64;
    let x = fill_det(seed, m * k, 5.0);
    let w_scale = (1.5 / (k as f32).sqrt()).min(0.2);
    let w_nk = fill_det(seed + 1, n * k, w_scale);
    let bias = fill_det(seed + 2, n, 0.5);
    let residual = if add_residual {
        fill_det(seed + 3, m * n, 3.0)
    } else {
        Vec::new()
    };
    let (w_tiles, sw) = pack_hmx_gemm_weights_f32(&w_nk, n, k);

    let (xs, ws, sws, bs, os) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            transport.alloc_slab_with_mode(m * n * 4, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    let res_slab = if add_residual {
        match alloc_f32_slab(transport, map_mode, &residual) {
            Ok(s) => Some(s),
            Err(e) => {
                emit_ops_err(
                    case,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        }
    } else {
        None
    };
    os.sync_for_device();
    let req = SirenKernelIn {
        op: SIREN_OP_HMX_GEMM_F16,
        flags: if add_residual {
            SIREN_KFLAG_ADD_RESIDUAL
        } else {
            0
        },
        m: m as u32,
        n: n as u32,
        k: k as u32,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        d_va: bs.dsp_va(),
        e_va: res_slab.as_ref().map_or(0, |s| s.dsp_va()),
        out_va: os.dsp_va(),
        ..SirenKernelIn::default()
    };
    match transport.run_kernel(&req) {
        Ok(out) => {
            let elapsed_ms = out.elapsed_us as f64 / 1000.0;
            if out.status != 0 {
                emit_ops_case(case, 0.0, tol, elapsed_ms, false, out.status, errors);
                return;
            }
            let got = read_slab_f32(os.as_ref(), m * n);
            let mut max_err = 0.0f64;
            let mut non_finite = false;
            let check_rows = sample_rows(m);
            let check_n = n.min(64);
            // Always check last columns too when n > 64 to catch tail bugs.
            let mut cols: Vec<usize> = (0..check_n).collect();
            if n > 64 {
                for c in (n - 8)..n {
                    if !cols.contains(&c) {
                        cols.push(c);
                    }
                }
            }
            for &r in &check_rows {
                for &c in &cols {
                    let mut acc = bias[c] as f64;
                    for j in 0..k {
                        acc += (x[r * k + j] as f64) * (w_nk[c * k + j] as f64);
                    }
                    if add_residual {
                        acc += residual[r * n + c] as f64;
                    }
                    update_err(&mut max_err, &mut non_finite, got[r * n + c], acc as f32);
                }
            }
            emit_ops_case(case, max_err, tol, elapsed_ms, non_finite, 0, errors);
        }
        Err(e) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn ulp_diff_f32(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a.is_nan() || b.is_nan() {
        return u32::MAX;
    }
    let ua = a.to_bits();
    let ub = b.to_bits();
    if ua == ub || ((ua | ub) & 0x7fff_ffff) == 0 {
        return 0;
    }
    let ia = if (ua >> 31) != 0 {
        -((ua & 0x7fff_ffff) as i32)
    } else {
        ua as i32
    };
    let ib = if (ub >> 31) != 0 {
        -((ub & 0x7fff_ffff) as i32)
    } else {
        ub as i32
    };
    (ia as i64 - ib as i64).unsigned_abs() as u32
}

fn ops_wqf32_hf_unpack_full_range(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    errors: &mut usize,
) {
    let case = "wqf32_hf_unpack_all_65536";
    // Phase 1: ALL 63,488 finite IEEE binary16 values (0x0000..=0x7bff, 0x8000..=0xfbff),
    // exact 992 vectors of 64 halfwords.
    // Hexagon v75 qf32 Von Neumann rounding adds an implied trailing 1 bit below the 24-bit
    // signed fraction: tiny subnormals see max abs diff ~7.28e-12 (-223 dB), 0 flushed to zero.
    let mut finite_inputs: Vec<u16> = Vec::with_capacity(63_488);
    finite_inputs.extend(0x0000u16..=0x7bffu16);
    finite_inputs.extend(0x8000u16..=0xfbffu16);
    let n_vecs: usize = finite_inputs.len() / 64;
    let total: usize = n_vecs * 64;

    let (in_slab, out_slab) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f16_slab(transport, map_mode, &finite_inputs)?,
            transport.alloc_slab_with_mode(total * 4, map_mode)?,
        ))
    })() {
        Ok(s) => s,
        Err(e) => {
            emit_ops_err(
                case,
                1.0,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    out_slab.sync_for_device();
    let req = SirenKernelIn {
        op: SIREN_OP_HMX_GEMM_F16,
        flags: SIREN_KFLAG_TEST_HF_UNPACK,
        m: n_vecs as u32,
        a_va: in_slab.dsp_va(),
        out_va: out_slab.dsp_va(),
        ..SirenKernelIn::default()
    };

    let (phase1_ok, elapsed_ms) = match transport.run_kernel(&req) {
        Ok(out) => {
            let elapsed_ms = out.elapsed_us as f64 / 1000.0;
            if out.status != 0 {
                emit_ops_case(case, 0.0, 1.0, elapsed_ms, false, out.status, errors);
                return;
            }
            let got = read_slab_f32(out_slab.as_ref(), total);
            let mut zeros_bad = 0usize;
            let mut normals_bad = 0usize;
            let mut normals_max_ulp = 0u32;
            let mut ties_bad = 0usize;
            let mut subnormals_bad = 0usize;
            let mut subnormals_flushed = 0usize;
            let mut subnormals_exact_or_1ulp = 0usize;
            let mut subnormals_max_abs = 0.0f64;

            for v in 0..n_vecs {
                let base = v * 64;
                // Q6_Wqf32_vmpy_VhfVhf splits even halfwords into lo[0..32] and odd into hi[32..64].
                for lane in 0..64 {
                    let h = if lane < 32 {
                        finite_inputs[base + lane * 2]
                    } else {
                        finite_inputs[base + (lane - 32) * 2 + 1]
                    };
                    let val = got[base + lane];
                    let exp = (h >> 10) & 0x1f;
                    let frac = h & 0x3ff;
                    if exp == 0 && frac == 0 {
                        if !val.is_finite() || val != 0.0 {
                            zeros_bad += 1;
                        }
                    } else if exp == 0 {
                        // Subnormal (2,046 total): require finite and abs diff <= 1e-9
                        // (v75 qf32 Von Neumann rounding gives 7.28e-12 abs = -223 dB, 0 flushed).
                        let expected = f16_to_f32(h);
                        if !val.is_finite() {
                            subnormals_bad += 1;
                        } else {
                            let diff = (val as f64 - expected as f64).abs();
                            if diff > subnormals_max_abs {
                                subnormals_max_abs = diff;
                            }
                            if val == 0.0 {
                                subnormals_flushed += 1;
                            }
                            if diff > 1e-9 {
                                subnormals_bad += 1;
                            } else if ulp_diff_f32(val, expected) <= 1 {
                                subnormals_exact_or_1ulp += 1;
                            }
                        }
                    } else {
                        // Normal (61,440 total) — require finite and <= 1 ULP (qf32 Von Neumann rounding).
                        let expected = f16_to_f32(h);
                        let ulp = ulp_diff_f32(val, expected);
                        if ulp > normals_max_ulp {
                            normals_max_ulp = ulp;
                        }
                        if !val.is_finite() || ulp > 1 {
                            normals_bad += 1;
                            if matches!(
                                h,
                                0x3800 | 0x3c01 | 0x3e00 | 0x4100 | 0x4300 | 0xb800 | 0xbe00
                            ) {
                                ties_bad += 1;
                            }
                        }
                    }
                }
            }
            let p1_ok = zeros_bad == 0
                && normals_bad == 0
                && normals_max_ulp <= 1
                && ties_bad == 0
                && subnormals_bad == 0
                && subnormals_max_abs <= 1e-9;
            if !p1_ok {
                *errors += 1;
            }
            emit_line(&format!(
                "{{\"suite\":\"ops\",\"case\":\"{case}_finite\",\"elapsed_ms\":{elapsed_ms:.4},\"count\":{total},\"zeros_bad\":{zeros_bad},\"normals_max_ulp\":{normals_max_ulp},\"normals_bad\":{normals_bad},\"ties_bad\":{ties_bad},\"subnormals_max_abs\":{subnormals_max_abs:.8e},\"subnormals_flushed\":{subnormals_flushed},\"subnormals_exact_or_1ulp\":{subnormals_exact_or_1ulp},\"subnormals_bad\":{subnormals_bad},\"ok\":{p1_ok}}}"
            ));
            (p1_ok, elapsed_ms)
        }
        Err(e) => {
            emit_ops_err(case, 1.0, &e.message, errors);
            return;
        }
    };

    // Phase 2: strict non-finite detection — EVERY Inf/NaN test MUST return SIREN_ERR_NONFINITE (-7).
    let mut nf_checks = 0usize;
    let mut nf_bad = 0usize;
    let mut run_nf_probe = |vals: &[u16], tag: &str| {
        nf_checks += 1;
        let vecs = vals.len() / 64;
        let (s_in, s_out) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f16_slab(transport, map_mode, vals)?,
                transport.alloc_slab_with_mode(vals.len() * 4, map_mode)?,
            ))
        })() {
            Ok(s) => s,
            Err(e) => {
                nf_bad += 1;
                emit_ops_err(
                    &format!("{case}_{tag}"),
                    0.0,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        s_out.sync_for_device();
        let res = transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HMX_GEMM_F16,
            flags: SIREN_KFLAG_TEST_HF_UNPACK,
            m: vecs as u32,
            a_va: s_in.dsp_va(),
            out_va: s_out.dsp_va(),
            ..SirenKernelIn::default()
        });
        let got_status = res.as_ref().map(|o| o.status).unwrap_or(-1);
        if got_status != SIREN_ERR_NONFINITE {
            nf_bad += 1;
            emit_line(&format!(
                "{{\"suite\":\"ops\",\"case\":\"{case}_nonfinite_fail\",\"tag\":\"{tag}\",\"status\":{got_status},\"expected\":{SIREN_ERR_NONFINITE},\"ok\":false}}"
            ));
        }
    };

    // (a) +Inf alone, (b) -Inf alone
    let mut buf64 = vec![0u16; 64];
    buf64[0] = 0x7c00;
    run_nf_probe(&buf64, "pos_inf");
    buf64[0] = 0xfc00;
    run_nf_probe(&buf64, "neg_inf");

    // (c) All 2,046 NaNs across 32 vectors (padded with 0x0000 to 2,048)
    let mut all_nans: Vec<u16> = Vec::with_capacity(2048);
    all_nans.extend(0x7c01u16..=0x7fffu16);
    all_nans.extend(0xfc01u16..=0xffffu16);
    all_nans.resize(2048, 0u16);
    run_nf_probe(&all_nans, "all_2046_nans");

    // (d) Representative NaNs individually
    for h in [
        0x7c01u16, 0x7dffu16, 0x7e00u16, 0x7fffu16, 0xfc01u16, 0xffffu16,
    ] {
        buf64.fill(0u16);
        buf64[0] = h;
        run_nf_probe(&buf64, &format!("nan_0x{h:04x}"));
    }

    // (e) Lane-coverage sweep: place +Inf (even) or qNaN (odd) in every single lane 0..64
    for lane in 0..64usize {
        buf64.fill(0u16);
        buf64[lane] = if lane % 2 == 0 { 0x7c00 } else { 0x7e00 };
        run_nf_probe(&buf64, &format!("lane_{lane}"));
    }

    let ok = phase1_ok && nf_bad == 0;
    if nf_bad != 0 {
        *errors += 1;
    }
    emit_line(&format!(
        "{{\"suite\":\"ops\",\"case\":\"{case}\",\"elapsed_ms\":{elapsed_ms:.4},\"phase1_ok\":{phase1_ok},\"nf_checks\":{nf_checks},\"nf_bad\":{nf_bad},\"ok\":{ok}}}"
    ));
}

fn ops_hmx_nonfinite_injection(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    errors: &mut usize,
) {
    let case = "ops_hmx_nonfinite_injection";
    let (m, n, k) = (64usize, 64usize, 64usize);
    let x = fill_det(8801, m * k, 0.5);
    let w_gemm = fill_det(8802, n * k, 0.1);
    let (wg_tiles, sw_g) = pack_hmx_gemm_weights_f32(&w_gemm, n, k);
    let w_conv = fill_det(8803, n * k * 3, 0.1);
    let (wc_tiles, sw_c) = pack_hmx_conv1d_weights_f32(&w_conv, n, k, 3);
    let (t_ups, s_ups, c_ups) = (32usize, 2usize, 32usize);
    let x_ups = fill_det(8804, t_ups * k, 0.5);
    let w_ups = fill_det(8805, 2 * s_ups * c_ups * k, 0.1);
    let (wu_tiles, sw_u) = pack_hmx_convt1d_upsample_weights_f32(&w_ups, k, c_ups, 2 * s_ups);
    let bias = fill_det(8806, n, 0.05);

    let (xs, wgs, swgs, wcs, swcs, xus, wus, swus, bs, out_s) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &wg_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw_g)?,
            alloc_f16_slab(transport, map_mode, &wc_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw_c)?,
            alloc_f32_slab(transport, map_mode, &x_ups)?,
            alloc_f16_slab(transport, map_mode, &wu_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw_u)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            transport.alloc_slab_with_mode((m * n).max(t_ups * s_ups * c_ups) * 4, map_mode)?,
        ))
    })() {
        Ok(s) => s,
        Err(e) => {
            emit_ops_err(
                case,
                0.0,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    out_s.sync_for_device();

    let mut checks = 0usize;
    let mut bad = 0usize;
    for &(inj_flag, inj_name) in &[
        (SIREN_KFLAG_TEST_INJECT_INF, "inf"),
        (SIREN_KFLAG_TEST_INJECT_NAN, "nan"),
    ] {
        for &(fast_flag, mode_name) in &[(0u32, "fast"), (SIREN_KFLAG_NO_FAST_KERNELS, "no_fast")] {
            let flags = inj_flag | fast_flag;
            let specs = [
                (
                    "gemm",
                    SirenKernelIn {
                        op: SIREN_OP_HMX_GEMM_F16,
                        flags,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        a_va: xs.dsp_va(),
                        b_va: wgs.dsp_va(),
                        c_va: swgs.dsp_va(),
                        d_va: bs.dsp_va(),
                        out_va: out_s.dsp_va(),
                        ..SirenKernelIn::default()
                    },
                ),
                (
                    "conv1d",
                    SirenKernelIn {
                        op: SIREN_OP_HMX_CONV1D_F16,
                        flags,
                        m: m as u32,
                        n: n as u32,
                        k: k as u32,
                        kernel: 3,
                        stride: 1,
                        pad: 1,
                        dilation: 1,
                        groups: 1,
                        a_va: xs.dsp_va(),
                        b_va: wcs.dsp_va(),
                        c_va: swcs.dsp_va(),
                        d_va: bs.dsp_va(),
                        out_va: out_s.dsp_va(),
                        ..SirenKernelIn::default()
                    },
                ),
                (
                    "convt1d_ups",
                    SirenKernelIn {
                        op: SIREN_OP_HMX_CONVT1D_UPS,
                        flags,
                        m: t_ups as u32,
                        n: c_ups as u32,
                        k: k as u32,
                        kernel: (2 * s_ups) as u32,
                        stride: s_ups as u32,
                        pad: (s_ups / 2) as u32,
                        groups: 1,
                        a_va: xus.dsp_va(),
                        b_va: wus.dsp_va(),
                        c_va: swus.dsp_va(),
                        d_va: bs.dsp_va(),
                        out_va: out_s.dsp_va(),
                        ..SirenKernelIn::default()
                    },
                ),
            ];
            for (op_name, req) in specs {
                checks += 1;
                let res = transport.run_kernel(&req);
                let got_status = res.as_ref().map(|o| o.status).unwrap_or(-1);
                if got_status != SIREN_ERR_NONFINITE {
                    bad += 1;
                    emit_line(&format!(
                        "{{\"suite\":\"ops\",\"case\":\"{case}_fail\",\"op\":\"{op_name}\",\"inj\":\"{inj_name}\",\"mode\":\"{mode_name}\",\"status\":{got_status},\"expected\":{SIREN_ERR_NONFINITE},\"ok\":false}}"
                    ));
                }
            }
        }
    }
    let ok = bad == 0;
    if !ok {
        *errors += 1;
    }
    emit_line(&format!(
        "{{\"suite\":\"ops\",\"case\":\"{case}\",\"checks\":{checks},\"bad\":{bad},\"ok\":{ok}}}"
    ));
}

fn ops_gemm_ab_b2_case(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    m: usize,
    k: usize,
    n: usize,
    seed: u32,
    errors: &mut usize,
) {
    let case = "gemm_noise_convs_1_ab_b2";
    let tol = 1e-2f64;
    let x = fill_det(seed, m * k, 3.0);
    let w_nk = fill_det(seed + 1, n * k, 0.2);
    let bias = fill_det(seed + 2, n, 0.25);
    let (w_tiles, sw) = pack_hmx_gemm_weights_f32(&w_nk, n, k);
    let (xs, ws, sws, bs, of, os) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            transport.alloc_slab_with_mode(m * n * 4, map_mode)?,
            transport.alloc_slab_with_mode(m * n * 4, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    of.sync_for_device();
    os.sync_for_device();
    let req_b2 = SirenKernelIn {
        op: SIREN_OP_HMX_GEMM_F16,
        flags: 0,
        m: m as u32,
        n: n as u32,
        k: k as u32,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        d_va: bs.dsp_va(),
        out_va: of.dsp_va(),
        ..SirenKernelIn::default()
    };
    let req_hmx = SirenKernelIn {
        flags: SIREN_KFLAG_NO_B2_CONV,
        out_va: os.dsp_va(),
        ..req_b2
    };
    match (
        transport.run_kernel(&req_b2),
        transport.run_kernel(&req_hmx),
    ) {
        (Ok(of_out), Ok(os_out)) => {
            let elapsed_ms = of_out.elapsed_us as f64 / 1000.0;
            if of_out.status != 0 || os_out.status != 0 {
                let st = if of_out.status != 0 {
                    of_out.status
                } else {
                    os_out.status
                };
                emit_ops_case(case, 0.0, tol, elapsed_ms, false, st, errors);
                return;
            }
            let gf = read_slab_f32(of.as_ref(), m * n);
            let gs = read_slab_f32(os.as_ref(), m * n);
            let mut max_err_b2_ref = 0.0f64;
            let mut max_err_hmx_ref = 0.0f64;
            let mut non_finite = false;
            for r in 0..m {
                for c in 0..n {
                    let mut acc = bias[c] as f64;
                    for j in 0..k {
                        acc += (x[r * k + j] as f64) * (w_nk[c * k + j] as f64);
                    }
                    let exp = acc as f32;
                    update_err(&mut max_err_b2_ref, &mut non_finite, gf[r * n + c], exp);
                    update_err(&mut max_err_hmx_ref, &mut non_finite, gs[r * n + c], exp);
                }
            }
            let ok = !non_finite && max_err_b2_ref < tol;
            if !ok {
                *errors += 1;
            }
            emit_line(&format!(
                "{{\"suite\":\"ops\",\"case\":\"{case}\",\"elapsed_ms\":{elapsed_ms:.4},\"max_err_b2_ref\":{max_err_b2_ref:.6},\"max_err_hmx_ref\":{max_err_hmx_ref:.6},\"tol\":{tol:.6},\"used_hmx_b2\":{},\"used_hmx_old\":{},\"ok\":{ok}}}",
                of_out.used_hmx, os_out.used_hmx
            ));
        }
        (Err(e), _) | (_, Err(e)) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn ops_gemm_ab_no_fast_case(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    m: usize,
    k: usize,
    n: usize,
    seed: u32,
    errors: &mut usize,
) {
    let case = "gemm_noise_convs_1_ab_no_fast";
    let tol = 1e-4f64;
    let x = fill_det(seed, m * k, 3.0);
    let w_nk = fill_det(seed + 1, n * k, 0.2);
    let bias = fill_det(seed + 2, n, 0.25);
    let (w_tiles, sw) = pack_hmx_gemm_weights_f32(&w_nk, n, k);
    let (xs, ws, sws, bs, of, os) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            transport.alloc_slab_with_mode(m * n * 4, map_mode)?,
            transport.alloc_slab_with_mode(m * n * 4, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    of.sync_for_device();
    os.sync_for_device();
    let req_fast = SirenKernelIn {
        op: SIREN_OP_HMX_GEMM_F16,
        flags: SIREN_KFLAG_NO_B2_CONV,
        m: m as u32,
        n: n as u32,
        k: k as u32,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        d_va: bs.dsp_va(),
        out_va: of.dsp_va(),
        ..SirenKernelIn::default()
    };
    let req_slow = SirenKernelIn {
        flags: SIREN_KFLAG_NO_FAST_KERNELS,
        out_va: os.dsp_va(),
        ..req_fast
    };
    match (
        transport.run_kernel(&req_fast),
        transport.run_kernel(&req_slow),
    ) {
        (Ok(of_out), Ok(os_out)) => {
            let elapsed_ms = of_out.elapsed_us as f64 / 1000.0;
            if of_out.status != 0 || os_out.status != 0 {
                let st = if of_out.status != 0 {
                    of_out.status
                } else {
                    os_out.status
                };
                emit_ops_case(case, 0.0, tol, elapsed_ms, false, st, errors);
                return;
            }
            let gf = read_slab_f32(of.as_ref(), m * n);
            let gs = read_slab_f32(os.as_ref(), m * n);
            let mut max_err = 0.0f64;
            let mut non_finite = false;
            for (&a, &b) in gf.iter().zip(gs.iter()) {
                update_err(&mut max_err, &mut non_finite, a, b);
            }
            emit_ops_case(case, max_err, tol, elapsed_ms, non_finite, 0, errors);
        }
        (Err(e), _) | (_, Err(e)) => emit_ops_err(case, tol, &e.message, errors),
    }
}

#[allow(clippy::too_many_arguments)]
fn ops_conv1d_case(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    case: &str,
    t_in: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    add_residual: bool,
    seed: u32,
    errors: &mut usize,
) {
    let tol = 0.05f64;
    let eff_k = (kernel - 1) * dilation + 1;
    let t_out = (t_in + 2 * pad - eff_k) / stride + 1;
    let x = fill_det(seed, t_in * c_in, 5.0);
    let w_scale = (1.5 / ((c_in * kernel) as f32).sqrt()).min(0.15);
    let w = fill_det(seed + 1, c_out * c_in * kernel, w_scale);
    let bias = fill_det(seed + 2, c_out, 0.5);
    let residual = if add_residual {
        fill_det(seed + 3, t_out * c_out, 3.0)
    } else {
        Vec::new()
    };
    let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);

    let (xs, ws, sws, bs, os) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            transport.alloc_slab_with_mode(t_out * c_out * 4, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    let res_slab = if add_residual {
        match alloc_f32_slab(transport, map_mode, &residual) {
            Ok(s) => Some(s),
            Err(e) => {
                emit_ops_err(
                    case,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        }
    } else {
        None
    };
    os.sync_for_device();
    let req = SirenKernelIn {
        op: SIREN_OP_HMX_CONV1D_F16,
        flags: if add_residual {
            SIREN_KFLAG_ADD_RESIDUAL
        } else {
            0
        },
        m: t_in as u32,
        n: c_out as u32,
        k: c_in as u32,
        kernel: kernel as u32,
        stride: stride as u32,
        pad: pad as u32,
        dilation: dilation as u32,
        groups: 1,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        d_va: bs.dsp_va(),
        e_va: res_slab.as_ref().map_or(0, |s| s.dsp_va()),
        out_va: os.dsp_va(),
        ..SirenKernelIn::default()
    };
    match transport.run_kernel(&req) {
        Ok(out) => {
            let elapsed_ms = out.elapsed_us as f64 / 1000.0;
            if out.status != 0 {
                emit_ops_case(case, 0.0, tol, elapsed_ms, false, out.status, errors);
                return;
            }
            let got = read_slab_f32(os.as_ref(), t_out * c_out);
            let mut max_err = 0.0f64;
            let mut non_finite = false;
            let mut ref_row = vec![0.0f32; c_out];
            for &to in &sample_rows(t_out) {
                cpu_conv1d_row(
                    &x,
                    &w,
                    &bias,
                    t_in,
                    c_in,
                    c_out,
                    kernel,
                    stride,
                    pad,
                    dilation,
                    to,
                    &mut ref_row,
                );
                for (oc, &exp_base) in ref_row.iter().enumerate() {
                    let exp = if add_residual {
                        exp_base + residual[to * c_out + oc]
                    } else {
                        exp_base
                    };
                    update_err(&mut max_err, &mut non_finite, got[to * c_out + oc], exp);
                }
            }
            emit_ops_case(case, max_err, tol, elapsed_ms, non_finite, 0, errors);
        }
        Err(e) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn ops_conv1d_fused_adain_snake(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    t_len: usize,
    errors: &mut usize,
) {
    let case = "conv1d_adain_snake";
    let tol = 1e-4f64;
    let c_in = 128usize;
    let c_out = 128usize;
    let kernel = 3usize;
    let pad = 1usize;
    let eps = 1e-5f32;

    let x = fill_det(4101, t_len * c_in, 1.5);
    let w = fill_det(4102, c_out * c_in * kernel, 0.05);
    let bias = fill_det(4103, c_out, 0.2);
    let res = fill_det(4104, t_len * c_out, 0.25);
    let gamma = fill_det(4105, c_in, 0.4);
    let beta = fill_det(4106, c_in, 0.3);
    let alpha: Vec<f32> = fill_det(4107, c_in, 0.8)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    let mut in_stats = vec![0.0f32; 2 * c_in];
    for t in 0..t_len {
        for c in 0..c_in {
            let v = x[t * c_in + c];
            in_stats[c] += v;
            in_stats[c_in + c] += v * v;
        }
    }
    let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);

    let (
        xs,
        ws,
        sws,
        bs,
        rs,
        gs,
        betas,
        alphas,
        ists,
        mid_s,
        ref_out_s,
        ref_st_s,
        fus_out_s,
        mut fus_st_s,
        mut desc_s,
    ) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_tiles)?,
            alloc_f32_slab(transport, map_mode, &sw)?,
            alloc_f32_slab(transport, map_mode, &bias)?,
            alloc_f32_slab(transport, map_mode, &res)?,
            alloc_f32_slab(transport, map_mode, &gamma)?,
            alloc_f32_slab(transport, map_mode, &beta)?,
            alloc_f32_slab(transport, map_mode, &alpha)?,
            alloc_f32_slab(transport, map_mode, &in_stats)?,
            transport.alloc_slab_with_mode(t_len * c_in * 4, map_mode)?,
            transport.alloc_slab_with_mode(t_len * c_out * 4, map_mode)?,
            transport.alloc_slab_with_mode(2 * c_out * 4, map_mode)?,
            transport.alloc_slab_with_mode(t_len * c_out * 4, map_mode)?,
            transport.alloc_slab_with_mode(2 * c_out * 4, map_mode)?,
            transport.alloc_slab_with_mode(64, map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    mid_s.sync_for_device();
    ref_out_s.sync_for_device();
    ref_st_s.sync_for_device();
    fus_out_s.sync_for_device();
    fus_st_s.sync_for_device();

    let mut max_err = 0.0f64;
    let mut non_finite = false;
    let mut last_ms = 0.0f64;

    // Matrix: (use_precomp, add_res, compute_stats, alias_stats_with_f_va)
    let configs = [
        (false, false, false, false),
        (true, false, true, false),
        (false, true, true, false),
        (true, true, true, true),
    ];
    for &(use_pre, use_res, use_st, alias_st) in &configs {
        // Unfused reference: adain_snake -> mid_s, then conv1d(mid_s) -> ref_out_s
        let snake_ref = SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_SNAKE_1D,
            flags: if use_pre {
                SIREN_KFLAG_USE_PRECOMP_STATS
            } else {
                0
            },
            m: t_len as u32,
            n: c_in as u32,
            fparam0: eps,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: betas.dsp_va(),
            d_va: alphas.dsp_va(),
            f_va: if use_pre { ists.dsp_va() } else { 0 },
            out_va: mid_s.dsp_va(),
            ..SirenKernelIn::default()
        };
        let conv_ref = SirenKernelIn {
            op: SIREN_OP_HMX_CONV1D_F16,
            flags: (if use_res { SIREN_KFLAG_ADD_RESIDUAL } else { 0 })
                | (if use_st { SIREN_KFLAG_COMPUTE_STATS } else { 0 }),
            m: t_len as u32,
            n: c_out as u32,
            k: c_in as u32,
            kernel: kernel as u32,
            stride: 1,
            pad: pad as u32,
            dilation: 1,
            groups: 1,
            a_va: mid_s.dsp_va(),
            b_va: ws.dsp_va(),
            c_va: sws.dsp_va(),
            d_va: bs.dsp_va(),
            e_va: if use_res { rs.dsp_va() } else { 0 },
            f_va: if use_st { ref_st_s.dsp_va() } else { 0 },
            out_va: ref_out_s.dsp_va(),
            ..SirenKernelIn::default()
        };
        if let Err(e) = transport.run_batch(&[snake_ref, conv_ref]) {
            emit_ops_err(case, tol, &e.message, errors);
            return;
        }

        if alias_st {
            fus_st_s.as_mut_slice()[..2 * c_in * 4].copy_from_slice(f32_slice_as_bytes(&in_stats));
            fus_st_s.sync_for_device();
        }
        let desc = SirenAdainSnakeDesc {
            gamma_va: gs.dsp_va(),
            beta_va: betas.dsp_va(),
            alpha_va: alphas.dsp_va(),
            in_stats_va: if !use_pre {
                0
            } else if alias_st {
                fus_st_s.dsp_va()
            } else {
                ists.dsp_va()
            },
            eps,
            reserved: [0; 7],
        };
        desc_s.as_mut_slice()[..64].copy_from_slice(as_bytes(&desc));
        desc_s.sync_for_device();

        let fused = SirenKernelIn {
            op: SIREN_OP_HMX_CONV1D_F16,
            flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE
                | if use_pre {
                    SIREN_KFLAG_USE_PRECOMP_STATS
                } else {
                    0
                }
                | if use_res { SIREN_KFLAG_ADD_RESIDUAL } else { 0 }
                | if use_st { SIREN_KFLAG_COMPUTE_STATS } else { 0 },
            m: t_len as u32,
            n: c_out as u32,
            k: c_in as u32,
            kernel: kernel as u32,
            stride: 1,
            pad: pad as u32,
            dilation: 1,
            groups: 1,
            a_va: xs.dsp_va(),
            b_va: ws.dsp_va(),
            c_va: sws.dsp_va(),
            d_va: bs.dsp_va(),
            e_va: if use_res { rs.dsp_va() } else { 0 },
            f_va: if use_st { fus_st_s.dsp_va() } else { 0 },
            out_va: fus_out_s.dsp_va(),
            aux_va: desc_s.dsp_va(),
            ..SirenKernelIn::default()
        };
        match transport.run_batch(&[fused]) {
            Ok(bout) => {
                last_ms = bout.elapsed_us as f64 / 1000.0;
                if bout.status != 0 {
                    emit_ops_case(case, 0.0, tol, last_ms, false, bout.status, errors);
                    return;
                }
                let r = read_slab_f32(ref_out_s.as_ref(), t_len * c_out);
                let g = read_slab_f32(fus_out_s.as_ref(), t_len * c_out);
                for (&gv, &rv) in g.iter().zip(r.iter()) {
                    update_err(&mut max_err, &mut non_finite, gv, rv);
                }
                if use_st {
                    let rs_v = read_slab_f32(ref_st_s.as_ref(), 2 * c_out);
                    let fs_v = read_slab_f32(fus_st_s.as_ref(), 2 * c_out);
                    for (&gv, &rv) in fs_v.iter().zip(rs_v.iter()) {
                        update_err(&mut max_err, &mut non_finite, gv, rv);
                    }
                }
            }
            Err(e) => {
                emit_ops_err(case, tol, &e.message, errors);
                return;
            }
        }
    }

    // Invalid-arg checks: act_f16 set, aux_va == 0, alpha_va == 0, c_in > 2048 must all fail (-2).
    let bad_f16 = SirenKernelIn {
        op: SIREN_OP_HMX_CONV1D_F16,
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE | SIREN_KFLAG_ACT_F16,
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
        out_va: fus_out_s.dsp_va(),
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
    let zero_alpha_desc = SirenAdainSnakeDesc {
        gamma_va: gs.dsp_va(),
        beta_va: betas.dsp_va(),
        alpha_va: 0,
        in_stats_va: 0,
        eps,
        reserved: [0; 7],
    };
    desc_s.as_mut_slice()[..64].copy_from_slice(as_bytes(&zero_alpha_desc));
    desc_s.sync_for_device();
    let bad_alpha = SirenKernelIn {
        flags: SIREN_KFLAG_FUSE_ADAIN_SNAKE,
        ..bad_f16
    };
    for (label, bad) in [
        ("bad_f16", &bad_f16),
        ("bad_aux", &bad_aux),
        ("bad_cin", &bad_cin),
        ("bad_alpha", &bad_alpha),
    ] {
        let res = transport.run_kernel(bad);
        if !is_invalid_arg_rejection(&res) {
            emit_ops_err(
                case,
                tol,
                &format!("invalid_arg_check_failed({label}): {res:?}"),
                errors,
            );
            return;
        }
    }
    if let Err(e) = transport.nop() {
        emit_ops_err(
            case,
            tol,
            &format!("dsp_session_unhealthy_after_invalid_args: {}", e.message),
            errors,
        );
        return;
    }
    if transport.is_host_sim() {
        let viols = transport.coherency_violations();
        if !viols.is_empty() {
            emit_ops_err(
                case,
                tol,
                &format!("coherency_violations: {}", viols[0]),
                errors,
            );
            return;
        }
    }

    emit_ops_case(case, max_err, tol, last_ms, non_finite, 0, errors);
}

fn ops_conv1d_stats_to_adain_snake(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    t_len: usize,
    errors: &mut usize,
) {
    let case = "conv1d_stats_to_adain_snake";
    let tol = 0.05f64;
    let c_in = 128usize;
    let c_out = 128usize;
    let kernel = 3usize;
    let pad = 1usize;
    let eps = 1e-5f32;

    let x = fill_det(3101, t_len * c_in, 3.0);
    let mut w = fill_det(3102, c_out * c_in * kernel, 0.02);
    let mut bias = fill_det(3103, c_out, 2.5);
    // First 32 channels: high mean (~20.0), low variance (std ~0.15) to exercise M1 cancellation fallback.
    for oc in 0..32 {
        bias[oc] = 20.0 + (oc as f32) * 0.1;
        for j in 0..(c_in * kernel) {
            w[oc * c_in * kernel + j] *= 0.25;
        }
    }
    let gamma = fill_det(3104, c_out, 0.5);
    let beta = fill_det(3105, c_out, 0.3);
    let alpha: Vec<f32> = fill_det(3106, c_out, 0.8)
        .into_iter()
        .map(|v| v.abs() + 0.25)
        .collect();
    let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);

    let (xs, ws, sws, bs, gs, betas, alphas, mid_s, stats_s, out_s) =
        match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                alloc_f16_slab(transport, map_mode, &w_tiles)?,
                alloc_f32_slab(transport, map_mode, &sw)?,
                alloc_f32_slab(transport, map_mode, &bias)?,
                alloc_f32_slab(transport, map_mode, &gamma)?,
                alloc_f32_slab(transport, map_mode, &beta)?,
                alloc_f32_slab(transport, map_mode, &alpha)?,
                transport.alloc_slab_with_mode(t_len * c_out * 4, map_mode)?,
                transport.alloc_slab_with_mode(2 * c_out * 4, map_mode)?,
                transport.alloc_slab_with_mode(t_len * c_out * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    case,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
    mid_s.sync_for_device();
    stats_s.sync_for_device();
    out_s.sync_for_device();

    let conv_op = SirenKernelIn {
        op: SIREN_OP_HMX_CONV1D_F16,
        flags: SIREN_KFLAG_COMPUTE_STATS,
        m: t_len as u32,
        n: c_out as u32,
        k: c_in as u32,
        kernel: kernel as u32,
        stride: 1,
        pad: pad as u32,
        dilation: 1,
        groups: 1,
        a_va: xs.dsp_va(),
        b_va: ws.dsp_va(),
        c_va: sws.dsp_va(),
        d_va: bs.dsp_va(),
        f_va: stats_s.dsp_va(),
        out_va: mid_s.dsp_va(),
        ..SirenKernelIn::default()
    };
    let snake_op = SirenKernelIn {
        op: SIREN_OP_HVX_ADAIN_SNAKE_1D,
        flags: SIREN_KFLAG_USE_PRECOMP_STATS | SIREN_KFLAG_DCACHE_CLEAN,
        m: t_len as u32,
        n: c_out as u32,
        fparam0: eps,
        a_va: mid_s.dsp_va(),
        b_va: gs.dsp_va(),
        c_va: betas.dsp_va(),
        d_va: alphas.dsp_va(),
        f_va: stats_s.dsp_va(),
        out_va: out_s.dsp_va(),
        ..SirenKernelIn::default()
    };
    match transport.run_batch(&[conv_op, snake_op]) {
        Ok(bout) => {
            let elapsed_ms = bout.elapsed_us as f64 / 1000.0;
            if bout.status != 0 {
                emit_ops_case(case, 0.0, tol, elapsed_ms, false, bout.status, errors);
                return;
            }
            let mid = read_slab_f32(mid_s.as_ref(), t_len * c_out);
            let got = read_slab_f32(out_s.as_ref(), t_len * c_out);
            let mut max_err = 0.0f64;
            let mut non_finite = false;

            // Check conv1d output on sample rows against exact CPU reference.
            let mut ref_row = vec![0.0f32; c_out];
            for &to in &sample_rows(t_len) {
                cpu_conv1d_row(
                    &x,
                    &w,
                    &bias,
                    t_len,
                    c_in,
                    c_out,
                    kernel,
                    1,
                    pad,
                    1,
                    to,
                    &mut ref_row,
                );
                for (oc, &exp) in ref_row.iter().enumerate() {
                    update_err(&mut max_err, &mut non_finite, mid[to * c_out + oc], exp);
                }
            }

            // Check adain_snake(USE_PRECOMP_STATS) on ALL rows against CPU adain_snake of mid.
            let normed = cpu_adain_1d(&mid, &gamma, &beta, t_len, c_out, eps);
            let mut snake_err = 0.0f64;
            for ti in 0..t_len {
                for ch in 0..c_out {
                    let y = normed[ti * c_out + ch] as f64;
                    let a = alpha[ch] as f64;
                    let s = (a * y).sin();
                    let exp = (y + (s * s) / a) as f32;
                    update_err(&mut snake_err, &mut non_finite, got[ti * c_out + ch], exp);
                }
            }
            let combined = max_err.max(snake_err);
            emit_ops_case(case, combined, tol, elapsed_ms, non_finite, 0, errors);
        }
        Err(e) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn ops_hvx_suite(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    quick: bool,
    errors: &mut usize,
) {
    let scale_t = |full: usize, q: usize| if quick { q } else { full };

    // hvx_layernorm (T=128, C=768, eps=1e-12 & 1e-5)
    for (eps_val, label) in [
        (1e-12f32, "hvx_layernorm_eps1e12"),
        (1e-5f32, "hvx_layernorm_eps1e5"),
    ] {
        let (t, c) = (scale_t(128, 32), 768);
        let tol = 1e-3f64;
        let x = fill_det(4001, t * c, 5.0);
        let g = fill_det(4002, c, 1.0);
        let b = fill_det(4003, c, 0.5);
        let (xs, gs, bs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                alloc_f32_slab(transport, map_mode, &g)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                continue;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_LAYERNORM,
            m: t as u32,
            n: c as u32,
            fparam0: eps_val,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let ref_y = cpu_layernorm(&x, &g, &b, t, c, eps_val, false);
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_ada_layernorm (T=128, C=512, eps=1e-5)
    {
        let label = "hvx_ada_layernorm";
        let (t, c, eps) = (scale_t(128, 32), 512, 1e-5f32);
        let tol = 1e-3f64;
        let x = fill_det(4011, t * c, 5.0);
        let g = fill_det(4012, c, 1.0);
        let b = fill_det(4013, c, 0.5);
        let (xs, gs, bs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                alloc_f32_slab(transport, map_mode, &g)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADA_LAYERNORM,
            m: t as u32,
            n: c as u32,
            fparam0: eps,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let ref_y = cpu_layernorm(&x, &g, &b, t, c, eps, true);
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_gelu_tanh (T=128, C=2048, wide [-10, 10])
    {
        let label = "hvx_gelu_tanh";
        let (t, c) = (scale_t(128, 32), 2048);
        let tol = 2e-3f64;
        let x = fill_det(4021, t * c, 10.0);
        let (xs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_GELU_TANH,
            m: (t * c) as u32,
            a_va: xs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let k = (2.0f64 / std::f64::consts::PI).sqrt();
                    let ref_y: Vec<f32> = x
                        .iter()
                        .map(|&v| {
                            let xd = v as f64;
                            (0.5 * xd * (1.0 + (k * (xd + 0.044715 * xd * xd * xd)).tanh())) as f32
                        })
                        .collect();
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_leaky_relu (slope 0.2 and 0.01)
    for (slope, label) in [
        (0.2f32, "hvx_leaky_relu_0p2"),
        (0.01f32, "hvx_leaky_relu_0p01"),
    ] {
        let (t, c) = (scale_t(256, 32), 512);
        let tol = 1e-5f64;
        let x = fill_det(4031, t * c, 12.0);
        let (xs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                continue;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_LEAKY_RELU,
            m: (t * c) as u32,
            fparam0: slope,
            a_va: xs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let ref_y: Vec<f32> = x
                        .iter()
                        .map(|&v| if v > 0.0 { v } else { v * slope })
                        .collect();
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_sin (T=512, C=128, wide [-50, 50])
    {
        let label = "hvx_sin_wide50";
        let (t, c) = (scale_t(512, 64), 128);
        let tol = 2e-3f64;
        let x = fill_det(4041, t * c, 50.0);
        let (xs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_SIN,
            m: (t * c) as u32,
            a_va: xs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let ref_y: Vec<f32> = x.iter().map(|&v| v.sin()).collect();
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_adain_leaky_1d (C=514 and C=1090 — scalar tails!)
    for (full_t, q_t, c, label) in [
        (256usize, 32usize, 514usize, "hvx_adain_leaky_1d_c514"),
        (128usize, 32usize, 1090usize, "hvx_adain_leaky_1d_c1090"),
    ] {
        let t = scale_t(full_t, q_t);
        let eps = 1e-5f32;
        let slope = 0.2f32;
        let tol = 1e-3f64;
        let x = fill_det(4051 + c as u32, t * c, 5.0);
        let g = fill_det(4052 + c as u32, c, 1.0);
        let b = fill_det(4053 + c as u32, c, 0.5);
        let (xs, gs, bs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                alloc_f32_slab(transport, map_mode, &g)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                continue;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_LEAKY_1D,
            m: t as u32,
            n: c as u32,
            fparam0: eps,
            fparam1: slope,
            a_va: xs.dsp_va(),
            b_va: gs.dsp_va(),
            c_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = cpu_adain_1d(&x, &g, &b, t, c, eps);
                    for v in &mut ref_y {
                        if *v <= 0.0 {
                            *v *= slope;
                        }
                    }
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_reflect_pad_1d (T=512, C=256, pad_left=1, pad_right=0)
    {
        let label = "hvx_reflect_pad_1d";
        let (t, c, pl, pr) = (scale_t(512, 64), 256, 1usize, 0usize);
        let t_out = t + pl + pr;
        let tol = 1e-6f64;
        let x = fill_det(4061, t * c, 5.0);
        let (xs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                transport.alloc_slab_with_mode(t_out * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_REFLECT_PAD_1D,
            m: t as u32,
            n: c as u32,
            pad: pl as u32,
            dilation: pr as u32,
            a_va: xs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = vec![0.0f32; t_out * c];
                    for to in 0..t_out {
                        let mut st = to as isize - pl as isize;
                        while st < 0 || st >= t as isize {
                            if st < 0 {
                                st = -st;
                            } else {
                                st = 2 * (t as isize - 1) - st;
                            }
                        }
                        let su = st as usize;
                        ref_y[to * c..(to + 1) * c].copy_from_slice(&x[su * c..(su + 1) * c]);
                    }
                    let got = read_slab_f32(os.as_ref(), t_out * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_interleave_2x (T=128, C=512)
    {
        let label = "hvx_interleave_2x";
        let (t, c) = (scale_t(128, 32), 512);
        let tol = 1e-6f64;
        let x = fill_det(4071, t * c, 5.0);
        let (xs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                transport.alloc_slab_with_mode(2 * t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_INTERLEAVE_2X,
            m: t as u32,
            n: c as u32,
            a_va: xs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = vec![0.0f32; 2 * t * c];
                    for ti in 0..t {
                        let src = &x[ti * c..(ti + 1) * c];
                        ref_y[(2 * ti) * c..(2 * ti + 1) * c].copy_from_slice(src);
                        ref_y[(2 * ti + 1) * c..(2 * ti + 2) * c].copy_from_slice(src);
                    }
                    let got = read_slab_f32(os.as_ref(), 2 * t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_dw_convt1d_k3 (T=128, C=1090 — scalar tail!)
    {
        let label = "hvx_dw_convt1d_k3_c1090";
        let (t, c) = (scale_t(128, 32), 1090usize);
        let t_out = 2 * t;
        let tol = 1e-4f64;
        let x = fill_det(4081, t * c, 5.0);
        let w = fill_det(4082, c * 3, 0.5);
        let b = fill_det(4083, c, 0.25);
        let (xs, ws, bs, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &x)?,
                alloc_f32_slab(transport, map_mode, &w)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t_out * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_DW_CONVT1D_K3,
            m: t as u32,
            n: c as u32,
            kernel: 3,
            stride: 2,
            pad: 1,
            groups: c as u32,
            a_va: xs.dsp_va(),
            b_va: ws.dsp_va(),
            d_va: bs.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = vec![0.0f32; t_out * c];
                    for p in 0..t_out {
                        let p_pad = p + 1;
                        for ch in 0..c {
                            let mut acc = b[ch] as f64;
                            for kt in 0..3 {
                                if p_pad >= kt && (p_pad - kt) % 2 == 0 {
                                    let ti = (p_pad - kt) / 2;
                                    if ti < t {
                                        acc += (x[ti * c + ch] as f64) * (w[ch * 3 + kt] as f64);
                                    }
                                }
                            }
                            ref_y[p * c + ch] = acc as f32;
                        }
                    }
                    let got = read_slab_f32(os.as_ref(), t_out * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_concat_ch (c0=512, c1=1, c2=1)
    {
        let label = "hvx_concat_ch_512_1_1";
        let (t, c0, c1, c2) = (scale_t(128, 32), 512usize, 1usize, 1usize);
        let c_out = c0 + c1 + c2;
        let tol = 1e-6f64;
        let a = fill_det(4091, t * c0, 5.0);
        let b = fill_det(4092, t * c1, 5.0);
        let c = fill_det(4093, t * c2, 5.0);
        let (sa, sb, sc, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &a)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                alloc_f32_slab(transport, map_mode, &c)?,
                transport.alloc_slab_with_mode(t * c_out * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            m: t as u32,
            n: c0 as u32,
            k: c1 as u32,
            kernel: c2 as u32,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            c_va: sc.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = vec![0.0f32; t * c_out];
                    for ti in 0..t {
                        let dst = &mut ref_y[ti * c_out..(ti + 1) * c_out];
                        dst[..c0].copy_from_slice(&a[ti * c0..(ti + 1) * c0]);
                        dst[c0] = b[ti];
                        dst[c0 + 1] = c[ti];
                    }
                    let got = read_slab_f32(os.as_ref(), t * c_out);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_concat_ch (c0=512, c1=128, BROADCAST_B)
    {
        let label = "hvx_concat_ch_512_128_bcast";
        let (t, c0, c1) = (scale_t(128, 32), 512usize, 128usize);
        let c_out = c0 + c1;
        let tol = 1e-6f64;
        let a = fill_det(4101, t * c0, 5.0);
        let b = fill_det(4102, c1, 5.0);
        let (sa, sb, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &a)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t * c_out * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            flags: SIREN_KFLAG_BROADCAST_B,
            m: t as u32,
            n: c0 as u32,
            k: c1 as u32,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let mut ref_y = vec![0.0f32; t * c_out];
                    for ti in 0..t {
                        let dst = &mut ref_y[ti * c_out..(ti + 1) * c_out];
                        dst[..c0].copy_from_slice(&a[ti * c0..(ti + 1) * c0]);
                        dst[c0..].copy_from_slice(&b);
                    }
                    let got = read_slab_f32(os.as_ref(), t * c_out);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }

    // hvx_add_scale (T=512, C=256, scale=SQRT1_2)
    {
        let label = "hvx_add_scale_sqrt1_2";
        let (t, c) = (scale_t(512, 64), 256usize);
        let sc = std::f32::consts::FRAC_1_SQRT_2;
        let tol = 1e-5f64;
        let a = fill_det(4111, t * c, 10.0);
        let b = fill_det(4112, t * c, 10.0);
        let (sa, sb, os) = match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &a)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                transport.alloc_slab_with_mode(t * c * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    label,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
        os.sync_for_device();
        match transport.run_kernel(&SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: (t * c) as u32,
            fparam0: sc,
            fparam1: sc,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            out_va: os.dsp_va(),
            ..SirenKernelIn::default()
        }) {
            Ok(out) => {
                let ms = out.elapsed_us as f64 / 1000.0;
                if out.status != 0 {
                    emit_ops_case(label, 0.0, tol, ms, false, out.status, errors);
                } else {
                    let ref_y: Vec<f32> = a
                        .iter()
                        .zip(b.iter())
                        .map(|(&x, &y)| x * sc + y * sc)
                        .collect();
                    let got = read_slab_f32(os.as_ref(), t * c);
                    let (e, nf) = check_all_f32(&got, &ref_y);
                    emit_ops_case(label, e, tol, ms, nf, 0, errors);
                }
            }
            Err(e) => emit_ops_err(label, tol, &e.message, errors),
        }
    }
}

fn ops_scalar_tail_to_conv1d_batch(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    t_len: usize,
    errors: &mut usize,
) {
    let case = "scalar_tail_to_conv1d_batch";
    let tol = 0.05f64;
    let (c0, c1, c2, c_out, kernel, pad) = (512usize, 1usize, 1usize, 128usize, 3usize, 1usize);
    let c_mid = c0 + c1 + c2; // 514
    let eps = 1e-5f32;
    let slope = 0.2f32;

    let a = fill_det(5001, t_len * c0, 4.0);
    let b = fill_det(5002, t_len * c1, 4.0);
    let c = fill_det(5003, t_len * c2, 4.0);
    let g = fill_det(5004, c_mid, 1.0);
    let beta = fill_det(5005, c_mid, 0.5);
    let w = fill_det(5006, c_out * c_mid * kernel, 0.04);
    let bias = fill_det(5007, c_out, 0.3);
    let (w_tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_mid, kernel);

    let (sa, sb, sc, sg, sbeta, sw_s, ssw, sbias, cat_s, al_s, out_s) =
        match (|| -> SirenResult<_> {
            Ok((
                alloc_f32_slab(transport, map_mode, &a)?,
                alloc_f32_slab(transport, map_mode, &b)?,
                alloc_f32_slab(transport, map_mode, &c)?,
                alloc_f32_slab(transport, map_mode, &g)?,
                alloc_f32_slab(transport, map_mode, &beta)?,
                alloc_f16_slab(transport, map_mode, &w_tiles)?,
                alloc_f32_slab(transport, map_mode, &sw)?,
                alloc_f32_slab(transport, map_mode, &bias)?,
                transport.alloc_slab_with_mode(t_len * c_mid * 4, map_mode)?,
                transport.alloc_slab_with_mode(t_len * c_mid * 4, map_mode)?,
                transport.alloc_slab_with_mode(t_len * c_out * 4, map_mode)?,
            ))
        })() {
            Ok(slabs) => slabs,
            Err(e) => {
                emit_ops_err(
                    case,
                    tol,
                    &format!("slab_alloc_failed: {}", e.message),
                    errors,
                );
                return;
            }
        };
    cat_s.sync_for_device();
    al_s.sync_for_device();
    out_s.sync_for_device();

    let ops = [
        SirenKernelIn {
            op: SIREN_OP_HVX_CONCAT_CH,
            m: t_len as u32,
            n: c0 as u32,
            k: c1 as u32,
            kernel: c2 as u32,
            a_va: sa.dsp_va(),
            b_va: sb.dsp_va(),
            c_va: sc.dsp_va(),
            out_va: cat_s.dsp_va(),
            ..SirenKernelIn::default()
        },
        SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_LEAKY_1D,
            m: t_len as u32,
            n: c_mid as u32,
            fparam0: eps,
            fparam1: slope,
            a_va: cat_s.dsp_va(),
            b_va: sg.dsp_va(),
            c_va: sbeta.dsp_va(),
            out_va: al_s.dsp_va(),
            ..SirenKernelIn::default()
        },
        SirenKernelIn {
            op: SIREN_OP_HMX_CONV1D_F16,
            flags: SIREN_KFLAG_DCACHE_CLEAN,
            m: t_len as u32,
            n: c_out as u32,
            k: c_mid as u32,
            kernel: kernel as u32,
            stride: 1,
            pad: pad as u32,
            dilation: 1,
            groups: 1,
            a_va: al_s.dsp_va(),
            b_va: sw_s.dsp_va(),
            c_va: ssw.dsp_va(),
            d_va: sbias.dsp_va(),
            out_va: out_s.dsp_va(),
            ..SirenKernelIn::default()
        },
    ];
    match transport.run_batch(&ops) {
        Ok(bout) => {
            let ms = bout.elapsed_us as f64 / 1000.0;
            if bout.status != 0 {
                emit_ops_case(case, 0.0, tol, ms, false, bout.status, errors);
                return;
            }
            let mut cat_ref = vec![0.0f32; t_len * c_mid];
            for ti in 0..t_len {
                let dst = &mut cat_ref[ti * c_mid..(ti + 1) * c_mid];
                dst[..c0].copy_from_slice(&a[ti * c0..(ti + 1) * c0]);
                dst[c0] = b[ti];
                dst[c0 + 1] = c[ti];
            }
            let mut al_ref = cpu_adain_1d(&cat_ref, &g, &beta, t_len, c_mid, eps);
            for v in &mut al_ref {
                if *v <= 0.0 {
                    *v *= slope;
                }
            }
            let got = read_slab_f32(out_s.as_ref(), t_len * c_out);
            let mut max_err = 0.0f64;
            let mut non_finite = false;
            let mut ref_row = vec![0.0f32; c_out];
            for &to in &sample_rows(t_len) {
                cpu_conv1d_row(
                    &al_ref,
                    &w,
                    &bias,
                    t_len,
                    c_mid,
                    c_out,
                    kernel,
                    1,
                    pad,
                    1,
                    to,
                    &mut ref_row,
                );
                for (oc, &exp) in ref_row.iter().enumerate() {
                    update_err(&mut max_err, &mut non_finite, got[to * c_out + oc], exp);
                }
            }
            emit_ops_case(case, max_err, tol, ms, non_finite, 0, errors);
        }
        Err(e) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn ops_bilstm_text_shape(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    t: usize,
    errors: &mut usize,
) {
    let case = format!("hvx_bilstm_t{t}_d512_h256");
    let (d, h) = (512usize, 256usize);
    let h4 = 4 * h;
    let tol = 0.02f64;

    let x = fill_det(6001, t * d, 4.0);
    let w_ih_fwd = fill_det(6002, h4 * d, 0.02);
    let w_hh_fwd = fill_det(6003, h4 * h, 0.03);
    let b_fwd = fill_det(6004, h4, 0.2);
    let w_ih_bwd = fill_det(6005, h4 * d, 0.02);
    let w_hh_bwd = fill_det(6006, h4 * h, 0.03);
    let b_bwd = fill_det(6007, h4, 0.2);

    let (w_ih_fwd_t, sw_ih_fwd) = pack_hmx_gemm_weights_f32(&w_ih_fwd, h4, d);
    let (w_ih_bwd_t, sw_ih_bwd) = pack_hmx_gemm_weights_f32(&w_ih_bwd, h4, d);
    let (w_hh_fwd_h, sw_hh_fwd) = pack_hmx_bilstm_whh_f32(&w_hh_fwd, h);
    let (w_hh_bwd_h, sw_hh_bwd) = pack_hmx_bilstm_whh_f32(&w_hh_bwd, h);

    let (
        x_s,
        wif_s,
        swif_s,
        bf_s,
        wib_s,
        swib_s,
        bb_s,
        whf_s,
        swhf_s,
        whb_s,
        swhb_s,
        scratch_s,
        out_s,
        mut desc_s,
    ) = match (|| -> SirenResult<_> {
        Ok((
            alloc_f32_slab(transport, map_mode, &x)?,
            alloc_f16_slab(transport, map_mode, &w_ih_fwd_t)?,
            alloc_f32_slab(transport, map_mode, &sw_ih_fwd)?,
            alloc_f32_slab(transport, map_mode, &b_fwd)?,
            alloc_f16_slab(transport, map_mode, &w_ih_bwd_t)?,
            alloc_f32_slab(transport, map_mode, &sw_ih_bwd)?,
            alloc_f32_slab(transport, map_mode, &b_bwd)?,
            alloc_f16_slab(transport, map_mode, &w_hh_fwd_h)?,
            alloc_f32_slab(transport, map_mode, &sw_hh_fwd)?,
            alloc_f16_slab(transport, map_mode, &w_hh_bwd_h)?,
            alloc_f32_slab(transport, map_mode, &sw_hh_bwd)?,
            transport.alloc_slab_with_mode(2 * t * h4 * 4, map_mode)?,
            transport.alloc_slab_with_mode(t * 2 * h * 4, map_mode)?,
            transport.alloc_slab_with_mode(std::mem::size_of::<SirenBiLstmDesc>(), map_mode)?,
        ))
    })() {
        Ok(slabs) => slabs,
        Err(e) => {
            emit_ops_err(
                &case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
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
    let desc_bytes = as_bytes(&desc);
    desc_s.as_mut_slice()[..desc_bytes.len()].copy_from_slice(desc_bytes);
    desc_s.sync_for_device();
    scratch_s.sync_for_device();
    out_s.sync_for_device();

    match transport.run_kernel(&SirenKernelIn {
        op: SIREN_OP_HVX_BILSTM,
        m: t as u32,
        n: h as u32,
        k: d as u32,
        a_va: x_s.dsp_va(),
        b_va: desc_s.dsp_va(),
        out_va: out_s.dsp_va(),
        ..SirenKernelIn::default()
    }) {
        Ok(out) => {
            let ms = out.elapsed_us as f64 / 1000.0;
            if out.status != 0 {
                emit_ops_case(&case, 0.0, tol, ms, false, out.status, errors);
                return;
            }
            let mut ref_out = vec![0.0f32; t * 2 * h];
            bilstm_ref_dir(
                &x,
                t,
                d,
                h,
                &w_ih_fwd,
                &w_hh_fwd,
                &b_fwd,
                false,
                &mut ref_out,
                0,
            );
            bilstm_ref_dir(
                &x,
                t,
                d,
                h,
                &w_ih_bwd,
                &w_hh_bwd,
                &b_bwd,
                true,
                &mut ref_out,
                h,
            );
            let got = read_slab_f32(out_s.as_ref(), t * 2 * h);
            let (e, nf) = check_all_f32(&got, &ref_out);
            emit_ops_case(&case, e, tol, ms, nf, 0, errors);
        }
        Err(e) => emit_ops_err(&case, tol, &e.message, errors),
    }
}

fn ops_cache_reuse_same_slab(
    transport: &dyn DspTransport,
    map_mode: SlabMapMode,
    errors: &mut usize,
) {
    let case = "cache_reuse_same_slab";
    let (t, c, eps) = (128usize, 512usize, 1e-5f32);
    let tol = 1e-3f64;
    let tc_bytes = t * c * 4;
    let c_bytes = c * 4;
    let off_a = 0usize;
    let off_b = tc_bytes;
    let off_out = off_b + tc_bytes;
    let off_g = off_out + tc_bytes;
    let off_beta = off_g + c_bytes;
    let total_bytes = (off_beta + c_bytes + 4095) & !4095;

    let mut slab = match transport.alloc_slab_with_mode(total_bytes, map_mode) {
        Ok(s) => s,
        Err(e) => {
            emit_ops_err(
                case,
                tol,
                &format!("slab_alloc_failed: {}", e.message),
                errors,
            );
            return;
        }
    };
    let va = slab.dsp_va();

    let a_vals = fill_det(7001, t * c, 3.0);
    let g_old = fill_det(7002, c, 0.5);
    let beta_vals = fill_det(7003, c, 0.25);
    {
        let dst = slab.as_mut_slice();
        dst[off_a..off_a + tc_bytes].copy_from_slice(f32_slice_as_bytes(&a_vals));
        dst[off_b..off_b + tc_bytes].copy_from_slice(f32_slice_as_bytes(&a_vals));
        dst[off_g..off_g + c_bytes].copy_from_slice(f32_slice_as_bytes(&g_old));
        dst[off_beta..off_beta + c_bytes].copy_from_slice(f32_slice_as_bytes(&beta_vals));
    }
    slab.sync_range_for_device(0, total_bytes);

    // Batch 1: DSP writes buf_B via add_scale and reads buf_G via adain_1d.
    let batch1 = [
        SirenKernelIn {
            op: SIREN_OP_HVX_ADD_SCALE,
            m: (t * c) as u32,
            fparam0: 1.5,
            fparam1: -0.5,
            a_va: va + off_a as u64,
            b_va: va + off_a as u64,
            out_va: va + off_b as u64,
            ..SirenKernelIn::default()
        },
        SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_1D,
            m: t as u32,
            n: c as u32,
            fparam0: eps,
            a_va: va + off_b as u64,
            b_va: va + off_g as u64,
            c_va: va + off_beta as u64,
            out_va: va + off_out as u64,
            ..SirenKernelIn::default()
        },
    ];
    let b1 = match transport.run_batch(&batch1) {
        Ok(o) if o.status == 0 => o,
        Ok(o) => {
            emit_ops_case(
                case,
                0.0,
                tol,
                o.elapsed_us as f64 / 1000.0,
                false,
                o.status,
                errors,
            );
            return;
        }
        Err(e) => {
            emit_ops_err(case, tol, &e.message, errors);
            return;
        }
    };

    // Host CPU overwrites BOTH buf_B AND buf_G with completely different values.
    let b_new = fill_det(7101, t * c, 4.0);
    let g_new = fill_det(7102, c, 1.5);
    {
        let dst = slab.as_mut_slice();
        dst[off_b..off_b + tc_bytes].copy_from_slice(f32_slice_as_bytes(&b_new));
        dst[off_g..off_g + c_bytes].copy_from_slice(f32_slice_as_bytes(&g_new));
    }
    slab.sync_range_for_device(off_b, tc_bytes);
    slab.sync_range_for_device(off_g, c_bytes);

    // Batch 2: DSP reads NEW buf_B and NEW buf_G -> buf_out.
    let batch2 = [SirenKernelIn {
        op: SIREN_OP_HVX_ADAIN_1D,
        flags: SIREN_KFLAG_DCACHE_CLEAN,
        m: t as u32,
        n: c as u32,
        fparam0: eps,
        a_va: va + off_b as u64,
        b_va: va + off_g as u64,
        c_va: va + off_beta as u64,
        out_va: va + off_out as u64,
        ..SirenKernelIn::default()
    }];
    match transport.run_batch(&batch2) {
        Ok(b2) => {
            let ms = (b1.elapsed_us + b2.elapsed_us) as f64 / 1000.0;
            if b2.status != 0 {
                emit_ops_case(case, 0.0, tol, ms, false, b2.status, errors);
                return;
            }
            slab.sync_range_for_host(off_out, tc_bytes);
            let mut got = vec![0.0f32; t * c];
            copy_bytes_to_f32(&slab.as_slice()[off_out..off_out + tc_bytes], &mut got);
            let ref_y = cpu_adain_1d(&b_new, &g_new, &beta_vals, t, c, eps);
            let (e, nf) = check_all_f32(&got, &ref_y);
            emit_ops_case(case, e, tol, ms, nf, 0, errors);
        }
        Err(e) => emit_ops_err(case, tol, &e.message, errors),
    }
}

fn run_ops_suite(transport: &dyn DspTransport, map_mode: SlabMapMode, quick: bool) -> usize {
    let mut errors = 0usize;
    let qt = |full: usize, q: usize| if quick { q } else { full };

    // 0. Full-range binary16 Q6_Wqf32_vmpy_VhfVhf unpack check (finite + strict Inf/NaN)
    ops_wqf32_hf_unpack_full_range(transport, map_mode, &mut errors);
    ops_hmx_nonfinite_injection(transport, map_mode, &mut errors);

    // 1. hmx_bidir_attn
    ops_bidir_attn(transport, map_mode, 40, &mut errors);
    if !quick {
        ops_bidir_attn(transport, map_mode, 128, &mut errors);
    }

    // 2. hmx_gemm_f16 TTS shapes + flags
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_f0_proj",
        qt(128, 32),
        512,
        1,
        false,
        2201,
        &mut errors,
    );
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_dur_proj",
        qt(50, 32),
        512,
        50,
        false,
        2211,
        &mut errors,
    );
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_asr_res",
        qt(128, 32),
        512,
        64,
        false,
        2221,
        &mut errors,
    );
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_noise_convs_1",
        qt(256, 32),
        22,
        128,
        false,
        2231,
        &mut errors,
    );
    ops_gemm_ab_no_fast_case(transport, map_mode, qt(527, 64), 22, 128, 2235, &mut errors);
    ops_gemm_ab_b2_case(transport, map_mode, qt(527, 64), 22, 128, 2236, &mut errors);
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_encode_1x1_res",
        qt(128, 32),
        514,
        1024,
        true,
        2241,
        &mut errors,
    );
    ops_gemm_case(
        transport,
        map_mode,
        "gemm_decode_1x1_res",
        qt(128, 32),
        1090,
        512,
        true,
        2251,
        &mut errors,
    );

    // 3. hmx_conv1d_f16 uncovered TTS shapes + COMPUTE_STATS
    ops_conv1d_case(
        transport,
        map_mode,
        "conv1d_noise_convs_0",
        qt(1200, 120),
        22,
        256,
        12,
        6,
        3,
        1,
        false,
        2301,
        &mut errors,
    );
    ops_conv1d_case(
        transport,
        map_mode,
        "conv1d_encode_c514",
        qt(128, 32),
        514,
        1024,
        3,
        1,
        1,
        1,
        false,
        2311,
        &mut errors,
    );
    ops_conv1d_case(
        transport,
        map_mode,
        "conv1d_decode_c1090",
        qt(128, 32),
        1090,
        512,
        3,
        1,
        1,
        1,
        false,
        2321,
        &mut errors,
    );
    ops_conv1d_case(
        transport,
        map_mode,
        "conv1d_conv_post_c22",
        qt(512, 64),
        128,
        22,
        7,
        1,
        3,
        1,
        false,
        2331,
        &mut errors,
    );
    ops_conv1d_case(
        transport,
        map_mode,
        "conv1d_residual_d3",
        qt(256, 64),
        128,
        128,
        7,
        1,
        9,
        3,
        true,
        2341,
        &mut errors,
    );
    ops_conv1d_stats_to_adain_snake(transport, map_mode, qt(1024, 128), &mut errors);
    ops_conv1d_fused_adain_snake(transport, map_mode, qt(512, 128), &mut errors);

    // 4. Uncovered HVX ops
    ops_hvx_suite(transport, map_mode, quick, &mut errors);

    // 5. Scalar-tail -> conv1d chained EXEC_BATCH
    ops_scalar_tail_to_conv1d_batch(transport, map_mode, qt(128, 32), &mut errors);

    // 6. hvx_bilstm D=512, H=256 (text.lstm shape)
    ops_bilstm_text_shape(transport, map_mode, qt(50, 16), &mut errors);

    // 7. Multi-batch same-slab cache-reuse check
    ops_cache_reuse_same_slab(transport, map_mode, &mut errors);

    if transport.is_host_sim() {
        let viols = transport.coherency_violations();
        if !viols.is_empty() {
            emit_ops_err(
                "ops_host_sim_coherency",
                0.0,
                &format!("{} violation(s): {}", viols.len(), viols[0]),
                &mut errors,
            );
        }
    }
    let (live_count, live_bytes) = transport.live_slab_stats();
    if live_count != 0 || live_bytes != 0 {
        emit_ops_err(
            "ops_live_slab_leak",
            0.0,
            &format!(
                "expected (0, 0) live slabs at end of ops suite, got ({live_count}, {live_bytes})"
            ),
            &mut errors,
        );
    }

    errors
}

/// Run the Hexagon NPU micro-benchmark suite and emit JSONL results to stdout.
pub fn run_npu_bench(transport: &dyn DspTransport, cfg: &BenchConfig) -> SirenResult<()> {
    emit_probe_and_init(transport)?;
    let _ = io::stdout().flush();
    let default_mode = cfg.map_mode.unwrap_or(SlabMapMode::RemoteMemMapCached4096);
    let mut errors = 0usize;
    match cfg.suite {
        BenchSuite::All => {
            let (best_mode, mem_err) = run_mem_suite(transport, cfg.quick);
            errors += mem_err;
            let active_mode = cfg.map_mode.unwrap_or(best_mode);
            emit_line(&format!(
                "{{\"suite\":\"mem_winner\",\"map_mode\":\"{}\"}}",
                active_mode.as_str()
            ));
            errors += run_nop_suite(transport, cfg.quick);
            errors += run_gemm_suite(transport, active_mode, cfg.quick);
            errors += run_conv1d_suite(transport, active_mode, cfg.quick);
            errors += run_convt1d_suite(transport, active_mode, cfg.quick);
            errors += run_vec_suite(transport, active_mode, cfg.quick);
            errors += run_bilstm_suite(transport, active_mode, cfg.quick);
            errors += run_ops_suite(transport, active_mode, cfg.quick);
        }
        BenchSuite::Mem => {
            let (best_mode, mem_err) = run_mem_suite(transport, cfg.quick);
            errors += mem_err;
            emit_line(&format!(
                "{{\"suite\":\"mem_winner\",\"map_mode\":\"{}\"}}",
                best_mode.as_str()
            ));
        }
        BenchSuite::Nop => {
            errors += run_nop_suite(transport, cfg.quick);
        }
        BenchSuite::Gemm => {
            errors += run_gemm_suite(transport, default_mode, cfg.quick);
        }
        BenchSuite::Conv1d => {
            errors += run_conv1d_suite(transport, default_mode, cfg.quick);
        }
        BenchSuite::ConvT1d => {
            errors += run_convt1d_suite(transport, default_mode, cfg.quick);
        }
        BenchSuite::Vec => {
            errors += run_vec_suite(transport, default_mode, cfg.quick);
        }
        BenchSuite::BiLstm => {
            errors += run_bilstm_suite(transport, default_mode, cfg.quick);
        }
        BenchSuite::Ops => {
            errors += run_ops_suite(transport, default_mode, cfg.quick);
        }
    }
    let _ = io::stdout().flush();
    transport.shutdown_dsp();
    if errors > 0 {
        return Err(SirenError::hardware_failed(format!(
            "npu-bench: {errors} unexpected failure(s)"
        )));
    }
    Ok(())
}
