// SPDX-License-Identifier: MIT

#![cfg(all(unix, not(target_os = "android")))]

use siren_hexagon::HostSimTransport;
use siren_hexagon::fastrpc::DspTransport;
use siren_hexagon::pack::{pack_hmx_conv1d_weights_f32, pack_hmx_gemm_weights_f32};
use siren_hexagon::wire::{
    SIREN_BENCH_ACCESS_HVX_READ, SIREN_BENCH_ACCESS_HVX_WRITE, SIREN_BENCH_ACCESS_SCALAR_READ,
    SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS, SIREN_BENCH_ACCESS_UDMA_V2D_CACHE,
    SIREN_BENCH_SRC_DSP_HEAP, SIREN_BENCH_SRC_INLINE_BUF, SIREN_BENCH_SRC_VA, SIREN_BENCH_SRC_VTCM,
    SIREN_INIT_HMX_ENABLE, SIREN_KFLAG_COMPUTE_STATS, SIREN_KFLAG_TEST_NO_AUTO_DCACHE,
    SIREN_KFLAG_USE_PRECOMP_STATS, SIREN_OP_HMX_CONV1D_F16, SIREN_OP_HMX_GEMM_F16,
    SIREN_OP_HVX_ADAIN_SNAKE_1D, SIREN_OP_UDMA_COPY, SirenBenchMemIn, SirenDspInitIn,
    SirenKernelIn, copy_bytes_to_f32, f16_slice_as_bytes, f32_slice_as_bytes,
};

#[test]
fn host_sim_probe_init_nop_udma_mem_bench_and_reinit() {
    let transport = HostSimTransport::open_default().expect("HostSimTransport should compile");

    let probe = transport.probe().expect("probe should succeed");
    assert_eq!(probe.dsp_arch, 75);
    assert!(probe.vtcm_total_bytes >= 8 * 1024 * 1024);

    let init_req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: 8 * 1024 * 1024,
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };
    let init = transport.init_dsp(&init_req).expect("init should succeed");
    assert_eq!(init.status, 0);
    assert!(init.vtcm_bytes >= 8 * 1024 * 1024);

    let nop = transport.nop().expect("nop should succeed");
    assert_eq!(nop.status, 0);

    // UDMA copy round-trip
    let n_bytes = 64 * 1024usize;
    let mut src = transport.alloc_slab(n_bytes).unwrap();
    let dst = transport.alloc_slab(n_bytes).unwrap();
    for (i, b) in src.as_mut_slice().iter_mut().enumerate() {
        *b = (i.wrapping_mul(73).wrapping_add(19) & 0xFF) as u8;
    }
    src.sync_for_device();
    dst.sync_for_device();
    let copy_req = SirenKernelIn {
        op: SIREN_OP_UDMA_COPY,
        m: n_bytes as u32,
        a_va: src.dsp_va(),
        out_va: dst.dsp_va(),
        ..SirenKernelIn::default()
    };
    let copy_out = transport.run_kernel(&copy_req).expect("udma copy rpc");
    assert_eq!(copy_out.status, 0);
    dst.sync_for_host();
    assert_eq!(src.as_slice(), dst.as_slice());

    // Memory bench across VA, INLINE_BUF, DSP_HEAP, VTCM
    let bench_bytes = 128 * 1024usize;
    let mut va_slab = transport.alloc_slab(bench_bytes).unwrap();
    for (i, b) in va_slab.as_mut_slice().iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }
    va_slab.sync_for_device();
    let mut inline_buf = vec![0x5Au8; 64 * 1024];

    for (src_id, va, n, inline, access) in [
        (
            SIREN_BENCH_SRC_VA,
            va_slab.dsp_va(),
            bench_bytes as u32,
            None,
            SIREN_BENCH_ACCESS_HVX_READ,
        ),
        (
            SIREN_BENCH_SRC_VA,
            va_slab.dsp_va(),
            bench_bytes as u32,
            None,
            SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS,
        ),
        (
            SIREN_BENCH_SRC_VA,
            va_slab.dsp_va(),
            bench_bytes as u32,
            None,
            SIREN_BENCH_ACCESS_UDMA_V2D_CACHE,
        ),
        (
            SIREN_BENCH_SRC_INLINE_BUF,
            0,
            inline_buf.len() as u32,
            Some(inline_buf.as_mut_slice()),
            SIREN_BENCH_ACCESS_HVX_READ,
        ),
        (
            SIREN_BENCH_SRC_DSP_HEAP,
            0,
            bench_bytes as u32,
            None,
            SIREN_BENCH_ACCESS_SCALAR_READ,
        ),
        (
            SIREN_BENCH_SRC_VTCM,
            0,
            64 * 1024,
            None,
            SIREN_BENCH_ACCESS_HVX_WRITE,
        ),
    ] {
        let req = SirenBenchMemIn {
            buf_source: src_id,
            access_mode: access,
            n_bytes: n,
            iters: 1,
            buf_va: va,
            warmup_iters: 0,
            reserved: 0,
        };
        let out = transport
            .bench_mem(&req, inline)
            .expect("bench_mem rpc should succeed");
        assert_eq!(out.status, 0, "src={src_id} access={access}");
        assert!(out.total_bytes >= n as u64);
    }

    // Shutdown + re-init
    transport.shutdown_dsp();
    let init2 = transport
        .init_dsp(&init_req)
        .expect("re-init should succeed");
    assert_eq!(init2.status, 0);
    transport.shutdown_dsp();
}

#[test]
fn host_sim_ro_slab_coherency_and_audit_fixes() {
    let transport = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let init_req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: 8 * 1024 * 1024,
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };
    let init = transport.init_dsp(&init_req).expect("init should succeed");
    assert_eq!(init.status, 0);

    // 1. RO slab reload / same-VA overwrite test:
    //    - Register slab as RO and run a GEMM op -> 0 violations.
    //    - Overwrite RO slab WITHOUT unregister -> HostSim tracker catches StaleInDsp!
    //    - Unregister RO + overwrite + re-register RO -> 0 violations AND output matches new weights!
    {
        let (m, n, k) = (4usize, 32usize, 32usize);
        let w1 = vec![1.0f32; n * k];
        let w2 = vec![-2.0f32; n * k];
        let (tiles1, sw1) = pack_hmx_gemm_weights_f32(&w1, n, k);
        let (tiles2, sw2) = pack_hmx_gemm_weights_f32(&w2, n, k);
        let t_bytes = tiles1.len() * 2;
        let sw_bytes = sw1.len() * 4;
        let w_slab_len = (t_bytes + sw_bytes).next_multiple_of(4096);

        let mut w_slab = transport.alloc_slab(w_slab_len).unwrap();
        w_slab.as_mut_slice()[..t_bytes].copy_from_slice(f16_slice_as_bytes(&tiles1));
        w_slab.as_mut_slice()[t_bytes..t_bytes + sw_bytes]
            .copy_from_slice(f32_slice_as_bytes(&sw1));
        w_slab.sync_for_device();
        transport
            .dcache_register_ro_slab(w_slab.dsp_va(), w_slab.len())
            .expect("register RO slab");

        let mut x_slab = transport.alloc_slab(4096).unwrap();
        let x_data = vec![0.5f32; m * k];
        x_slab.as_mut_slice()[..x_data.len() * 4].copy_from_slice(f32_slice_as_bytes(&x_data));
        x_slab.sync_for_device();
        let y_slab = transport.alloc_slab(4096).unwrap();

        let gemm = SirenKernelIn {
            op: SIREN_OP_HMX_GEMM_F16,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            a_va: x_slab.dsp_va(),
            b_va: w_slab.dsp_va(),
            c_va: w_slab.dsp_va() + t_bytes as u64,
            out_va: y_slab.dsp_va(),
            ..SirenKernelIn::default()
        };

        let out1 = transport.run_kernel(&gemm).expect("gemm1");
        assert_eq!(out1.status, 0);
        y_slab.sync_for_host();
        let mut y1 = vec![0.0f32; m * n];
        copy_bytes_to_f32(&y_slab.as_slice()[..y1.len() * 4], &mut y1);
        assert!(
            transport.coherency_violations().is_empty(),
            "unexpected violations after RO gemm1: {:?}",
            transport.coherency_violations()
        );
        assert!((y1[0] - 16.0).abs() < 1e-2, "y1[0]={}", y1[0]);

        // Overwrite RO slab WITHOUT unregister -> must trigger StaleInDsp!
        w_slab.as_mut_slice()[..t_bytes].copy_from_slice(f16_slice_as_bytes(&tiles2));
        w_slab.as_mut_slice()[t_bytes..t_bytes + sw_bytes]
            .copy_from_slice(f32_slice_as_bytes(&sw2));
        w_slab.sync_for_device();
        let _ = transport.run_kernel(&gemm).expect("gemm stale");
        let stale_viols = transport.coherency_violations();
        assert!(
            !stale_viols.is_empty(),
            "expected StaleInDsp when overwriting registered RO slab without unregister!"
        );
        assert!(
            stale_viols
                .iter()
                .any(|v| v.contains("DspReadStaleFromHost")),
            "expected DspReadStaleFromHost, got: {stale_viols:?}"
        );

        // Now properly unregister + flush + re-register -> 0 violations and exact new output.
        transport.clear_coherency_violations();
        transport
            .dcache_unregister_ro_slab(w_slab.dsp_va(), w_slab.len())
            .expect("unregister RO slab");
        transport
            .dcache_register_ro_slab(w_slab.dsp_va(), w_slab.len())
            .expect("re-register RO slab");
        let out2 = transport.run_kernel(&gemm).expect("gemm2");
        assert_eq!(out2.status, 0);
        y_slab.sync_for_host();
        let mut y2 = vec![0.0f32; m * n];
        copy_bytes_to_f32(&y_slab.as_slice()[..y2.len() * 4], &mut y2);
        assert!(
            transport.coherency_violations().is_empty(),
            "unexpected violations after re-register: {:?}",
            transport.coherency_violations()
        );
        assert!((y2[0] - (-32.0)).abs() < 1e-2, "y2[0]={}", y2[0]);

        // M2: HMX_GEMM_F16 must reject SIREN_KFLAG_COMPUTE_STATS with -2.
        let mut bad_gemm = gemm;
        bad_gemm.flags |= SIREN_KFLAG_COMPUTE_STATS | SIREN_KFLAG_TEST_NO_AUTO_DCACHE;
        let out = transport.run_kernel(&bad_gemm).expect(
            "HMX_GEMM_F16 with COMPUTE_STATS must return Ok(SirenKernelOut { status: -2 })",
        );
        assert_eq!(
            out.status, -2,
            "expected status -2 for HMX_GEMM_F16 with COMPUTE_STATS"
        );
    }

    // 2. H1/H3: Conv1d with non-32 c_in = 22, 514, 1090 matches CPU ref with 0 violations.
    transport.reset_sim_cache();
    for (t_in, c_in, c_out, kernel, stride, pad) in [
        (16usize, 22usize, 32usize, 3usize, 1usize, 1usize),
        (8usize, 514usize, 32usize, 3usize, 1usize, 1usize),
        (8usize, 1090usize, 32usize, 3usize, 1usize, 1usize),
    ] {
        let mut x = vec![0.0f32; t_in * c_in];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 37 + 11) % 29) as f32 * 0.05 - 0.7;
        }
        let mut w = vec![0.0f32; c_out * c_in * kernel];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i * 19 + 7) % 23) as f32 * 0.03 - 0.3;
        }
        let t_out = (t_in + 2 * pad - kernel) / stride + 1;
        let mut ref_y = vec![0.0f32; t_out * c_out];
        for to in 0..t_out {
            for oc in 0..c_out {
                let mut acc = 0.0f32;
                for ic in 0..c_in {
                    for tap in 0..kernel {
                        let ti = (to * stride + tap) as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < t_in {
                            acc += x[ti as usize * c_in + ic] * w[(oc * c_in + ic) * kernel + tap];
                        }
                    }
                }
                ref_y[to * c_out + oc] = acc;
            }
        }

        let (tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);
        let t_bytes = tiles.len() * 2;
        let sw_bytes = sw.len() * 4;
        let mut x_slab = transport.alloc_slab(x.len() * 4).unwrap();
        let mut w_slab = transport.alloc_slab(t_bytes + sw_bytes).unwrap();
        let y_slab = transport.alloc_slab(ref_y.len() * 4).unwrap();
        x_slab.as_mut_slice()[..x.len() * 4].copy_from_slice(f32_slice_as_bytes(&x));
        w_slab.as_mut_slice()[..t_bytes].copy_from_slice(f16_slice_as_bytes(&tiles));
        w_slab.as_mut_slice()[t_bytes..t_bytes + sw_bytes].copy_from_slice(f32_slice_as_bytes(&sw));
        x_slab.sync_for_device();
        w_slab.sync_for_device();

        let conv = SirenKernelIn {
            op: SIREN_OP_HMX_CONV1D_F16,
            m: t_in as u32,
            n: c_out as u32,
            k: c_in as u32,
            kernel: kernel as u32,
            stride: stride as u32,
            pad: pad as u32,
            dilation: 1,
            groups: 1,
            a_va: x_slab.dsp_va(),
            b_va: w_slab.dsp_va(),
            c_va: w_slab.dsp_va() + t_bytes as u64,
            out_va: y_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        let out = transport.run_kernel(&conv).expect("conv1d");
        assert_eq!(out.status, 0);
        assert_eq!(out.out_t as usize, t_out);
        y_slab.sync_for_host();
        let mut got_y = vec![0.0f32; ref_y.len()];
        copy_bytes_to_f32(&y_slab.as_slice()[..got_y.len() * 4], &mut got_y);
        let max_err = got_y
            .iter()
            .zip(ref_y.iter())
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            max_err < 0.15,
            "conv1d c_in={c_in} max_err={max_err} too large"
        );
        assert!(
            transport.coherency_violations().is_empty(),
            "conv1d c_in={c_in} violations: {:?}",
            transport.coherency_violations()
        );
    }

    // 3. M1: ADAIN_SNAKE_1D with USE_PRECOMP_STATS moderate cancellation fallback (m=5.0, std=0.02).
    //    Deliberately supply slightly perturbed stats[c] so v ~ 4e-4 < 1e-3 * m^2 triggers pass1+pass2!
    transport.reset_sim_cache();
    {
        let (t_len, ch) = (128usize, 32usize);
        let eps = 1e-5f32;
        let mut x = vec![0.0f32; t_len * ch];
        for t in 0..t_len {
            let delta = if (t & 1) == 0 { 0.02f32 } else { -0.02f32 };
            for c in 0..ch {
                x[t * ch + c] = 5.0 + delta * (1.0 + (c as f32) * 0.01);
            }
        }
        let gamma = vec![0.1f32; ch];
        let beta = vec![-0.2f32; ch];
        let alpha = vec![1.5f32; ch];
        // Intentionally inaccurate precomputed mean (5.001) + matching sum_sq so naive v = 4e-4
        // falls in the moderate-cancellation band (1e-5*m^2 < v < 1e-3*m^2).
        let mut stats = vec![0.0f32; 2 * ch];
        for c in 0..ch {
            let fake_m = 5.001f32;
            let fake_v = 4e-4f32;
            stats[c] = fake_m * t_len as f32;
            stats[ch + c] = (fake_v + fake_m * fake_m) * t_len as f32;
        }

        let mut x_slab = transport.alloc_slab(x.len() * 4).unwrap();
        let mut p_slab = transport.alloc_slab(4096).unwrap();
        let y_slab = transport.alloc_slab(x.len() * 4).unwrap();
        x_slab.as_mut_slice()[..x.len() * 4].copy_from_slice(f32_slice_as_bytes(&x));
        let off_b = 0usize;
        let off_c = 128usize;
        let off_d = 256usize;
        let off_f = 384usize;
        p_slab.as_mut_slice()[off_b..off_b + ch * 4].copy_from_slice(f32_slice_as_bytes(&gamma));
        p_slab.as_mut_slice()[off_c..off_c + ch * 4].copy_from_slice(f32_slice_as_bytes(&beta));
        p_slab.as_mut_slice()[off_d..off_d + ch * 4].copy_from_slice(f32_slice_as_bytes(&alpha));
        p_slab.as_mut_slice()[off_f..off_f + 2 * ch * 4]
            .copy_from_slice(f32_slice_as_bytes(&stats));
        x_slab.sync_for_device();
        p_slab.sync_for_device();

        let op = SirenKernelIn {
            op: SIREN_OP_HVX_ADAIN_SNAKE_1D,
            flags: SIREN_KFLAG_USE_PRECOMP_STATS,
            m: t_len as u32,
            n: ch as u32,
            fparam0: eps,
            a_va: x_slab.dsp_va(),
            b_va: p_slab.dsp_va() + off_b as u64,
            c_va: p_slab.dsp_va() + off_c as u64,
            d_va: p_slab.dsp_va() + off_d as u64,
            f_va: p_slab.dsp_va() + off_f as u64,
            out_va: y_slab.dsp_va(),
            ..SirenKernelIn::default()
        };
        let out = transport.run_kernel(&op).expect("adain_snake_1d");
        assert_eq!(out.status, 0);
        y_slab.sync_for_host();
        let mut got = vec![0.0f32; x.len()];
        copy_bytes_to_f32(&y_slab.as_slice()[..got.len() * 4], &mut got);

        let mut max_err = 0.0f32;
        for c in 0..ch {
            let mean: f32 = (0..t_len).map(|t| x[t * ch + c]).sum::<f32>() / t_len as f32;
            let var: f32 = (0..t_len)
                .map(|t| {
                    let d = x[t * ch + c] - mean;
                    d * d
                })
                .sum::<f32>()
                / t_len as f32;
            let sc = (1.0 + gamma[c]) / (var + eps).sqrt();
            let a = alpha[c];
            for t in 0..t_len {
                let y = (x[t * ch + c] - mean) * sc + beta[c];
                let ref_v = y + (a * y).sin().powi(2) / a;
                let e = (got[t * ch + c] - ref_v).abs();
                if e > max_err {
                    max_err = e;
                }
            }
        }
        assert!(
            max_err < 1e-2,
            "ADAIN_SNAKE_1D moderate-cancellation fallback failed: max_err={max_err}"
        );
        assert!(
            transport.coherency_violations().is_empty(),
            "ADAIN_SNAKE_1D violations: {:?}",
            transport.coherency_violations()
        );
    }

    transport.shutdown_dsp();
}

#[test]
fn host_sim_exclusive_vtcm_blocks_and_releases_cleanly() {
    use siren_hexagon::{SimExternalVtcmLease, is_sim_vtcm_held};

    let transport = HostSimTransport::open_default().expect("HostSimTransport should compile");
    let init_req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: 8 * 1024 * 1024,
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };

    assert!(!is_sim_vtcm_held());
    let init = transport
        .init_dsp_once_raw(&init_req)
        .expect("init should succeed");
    assert_eq!(init.status, 0);
    assert!(is_sim_vtcm_held());
    assert!(
        SimExternalVtcmLease::try_acquire().is_none(),
        "external client must not acquire VTCM while Siren holds it"
    );

    transport.shutdown_dsp();
    assert!(!is_sim_vtcm_held());

    // External client acquires VTCM -> Siren's init_dsp_once_raw returns status=1 (busy).
    let ext = SimExternalVtcmLease::try_acquire().expect("VTCM should be free after shutdown");
    assert!(is_sim_vtcm_held());
    let busy = transport
        .init_dsp_once_raw(&init_req)
        .expect("busy init should return Ok(status=1)");
    assert_eq!(busy.status, 1);

    // Dropping external lease frees VTCM -> Siren re-acquires cleanly.
    drop(ext);
    assert!(!is_sim_vtcm_held());
    let reinit = transport
        .init_dsp_once_raw(&init_req)
        .expect("reinit should succeed after external lease drops");
    assert_eq!(reinit.status, 0);
    assert!(is_sim_vtcm_held());

    // Dropping transport without explicit shutdown still releases VTCM.
    drop(transport);
    assert!(!is_sim_vtcm_held());
    assert!(SimExternalVtcmLease::try_acquire().is_some());
}
