// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use siren_core::{SirenError, SirenResult, SirenStatus};
use siren_hexagon::wire::{
    SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE, SIREN_DSP_METHOD_SHUTDOWN,
    SIREN_DSP_WIRE_VER, SIREN_INIT_HMX_ENABLE, SirenDspInitIn, SirenDspInitOut, SirenDspProbeOut,
    as_bytes,
};
use siren_hexagon::{
    DspSlab, DspTransport, FastRpcTransport, SlabMapMode, decode_arch_ver_bcd, validate_dsp_arch,
};

struct MockSlab {
    data: Vec<u8>,
    va: u64,
    mode: SlabMapMode,
    drops: Arc<AtomicU32>,
}

impl DspSlab for MockSlab {
    fn as_slice(&self) -> &[u8] {
        &self.data
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }

    fn dsp_va(&self) -> u64 {
        self.va
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn map_mode(&self) -> SlabMapMode {
        self.mode
    }
}

impl Drop for MockSlab {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
    }
}

struct MockTransport {
    arch: u32,
    probe_magic: u32,
    probe_wire_ver: u32,
    init_statuses: Vec<i32>,
    init_calls: Arc<AtomicU32>,
    shutdown_calls: Arc<AtomicU32>,
    slab_drops: Arc<AtomicU32>,
    fail_invoke: bool,
}

impl MockTransport {
    fn ok_v75() -> Self {
        Self {
            arch: 75,
            probe_magic: SIREN_DSP_MAGIC,
            probe_wire_ver: SIREN_DSP_WIRE_VER,
            init_statuses: vec![0],
            init_calls: Arc::new(AtomicU32::new(0)),
            shutdown_calls: Arc::new(AtomicU32::new(0)),
            slab_drops: Arc::new(AtomicU32::new(0)),
            fail_invoke: false,
        }
    }
}

impl DspTransport for MockTransport {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        let len = bytes.max(128).next_multiple_of(128);
        Ok(Box::new(MockSlab {
            data: vec![0u8; len],
            va: 0xDEAD_0000,
            mode,
            drops: Arc::clone(&self.slab_drops),
        }))
    }

    fn invoke(&self, method: u32, _ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        if self.fail_invoke {
            return Err(SirenError::hardware_failed("mock invoke failure"));
        }
        match method {
            SIREN_DSP_METHOD_PROBE => {
                let p = SirenDspProbeOut {
                    magic: self.probe_magic,
                    wire_ver: self.probe_wire_ver,
                    dsp_arch: self.arch,
                    vtcm_total_bytes: 8 * 1024 * 1024,
                    vtcm_avail_bytes: 8 * 1024 * 1024,
                    hvx_units: 6,
                    max_hthreads: 4,
                    hmx_compiled: 1,
                };
                outs[0].copy_from_slice(as_bytes(&p));
                Ok(())
            }
            SIREN_DSP_METHOD_INIT => {
                let idx = self.init_calls.fetch_add(1, Ordering::AcqRel) as usize;
                let st = *self
                    .init_statuses
                    .get(idx)
                    .unwrap_or_else(|| self.init_statuses.last().unwrap_or(&-1));
                let out = SirenDspInitOut {
                    status: st,
                    vtcm_bytes: 8 * 1024 * 1024,
                    n_threads: 4,
                    hmx_ok: u32::from(st == 0),
                    udma_ok: u32::from(st == 0),
                    ..SirenDspInitOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
                Ok(())
            }
            SIREN_DSP_METHOD_SHUTDOWN => {
                self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            _ => Err(SirenError::hardware_failed("mock unsupported method")),
        }
    }

    fn is_host_sim(&self) -> bool {
        false
    }

    fn dsp_arch(&self) -> u32 {
        self.arch
    }
}

#[test]
fn rejects_non_v75_arches_and_accepts_v75() {
    assert_eq!(decode_arch_ver_bcd(0x8c75), 75);
    assert_eq!(validate_dsp_arch(75).unwrap(), 75);

    for bad in [68u32, 69, 72, 73, 79, 81] {
        let err = validate_dsp_arch(bad).unwrap_err();
        assert_eq!(err.status, SirenStatus::HardwareFailed);

        let mut mock = MockTransport::ok_v75();
        mock.arch = bad;
        assert_eq!(
            mock.probe().unwrap_err().status,
            SirenStatus::HardwareFailed
        );
    }

    let ok = MockTransport::ok_v75();
    let probe = ok.probe().unwrap();
    assert_eq!(probe.dsp_arch, 75);
}

#[test]
fn rejects_bad_magic_and_wire_version() {
    let mut bad_magic = MockTransport::ok_v75();
    bad_magic.probe_magic = 0x1234_5678;
    assert_eq!(
        bad_magic.probe().unwrap_err().status,
        SirenStatus::HardwareFailed
    );

    let mut bad_ver = MockTransport::ok_v75();
    bad_ver.probe_wire_ver = SIREN_DSP_WIRE_VER + 1;
    assert_eq!(
        bad_ver.probe().unwrap_err().status,
        SirenStatus::HardwareFailed
    );
}

#[test]
fn init_retries_on_vtcm_busy_and_fails_on_fatal() {
    let mut retry_mock = MockTransport::ok_v75();
    retry_mock.init_statuses = vec![1, 1, 0];
    let calls = Arc::clone(&retry_mock.init_calls);
    let req = SirenDspInitIn {
        req_threads: 4,
        req_vtcm_bytes: 8 * 1024 * 1024,
        udma_mode: 1,
        hmx_flags: SIREN_INIT_HMX_ENABLE,
        reserved: [0; 4],
    };
    let out = retry_mock.init_dsp(&req).unwrap();
    assert_eq!(out.status, 0);
    assert_eq!(calls.load(Ordering::Acquire), 3);

    let mut fatal_mock = MockTransport::ok_v75();
    fatal_mock.init_statuses = vec![-5];
    let err = fatal_mock.init_dsp(&req).unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);
}

#[test]
fn invoke_failure_and_slab_lifecycle() {
    let mut mock = MockTransport::ok_v75();
    mock.fail_invoke = true;
    assert_eq!(
        mock.probe().unwrap_err().status,
        SirenStatus::HardwareFailed
    );

    let ok = MockTransport::ok_v75();
    let drops = Arc::clone(&ok.slab_drops);
    {
        let mut slab = ok
            .alloc_slab_with_mode(200, SlabMapMode::RemoteMemMapCached4096)
            .unwrap();
        assert_eq!(slab.len(), 256);
        assert_eq!(slab.map_mode(), SlabMapMode::RemoteMemMapCached4096);
        slab.as_mut_slice()[0] = 0xAB;
        assert_eq!(slab.as_slice()[0], 0xAB);
    }
    assert_eq!(drops.load(Ordering::Acquire), 1);

    let sd = Arc::clone(&ok.shutdown_calls);
    ok.shutdown_dsp();
    assert_eq!(sd.load(Ordering::Acquire), 1);
}

#[test]
fn missing_libcdsprpc_returns_backend_error() {
    // On a standard Linux host without libcdsprpc.so, FastRpcTransport::open fails cleanly.
    let res = FastRpcTransport::open(None);
    if let Err(err) = res {
        assert_eq!(err.status, SirenStatus::HardwareFailed);
    }
}
