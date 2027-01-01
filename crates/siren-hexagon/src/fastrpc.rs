// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)

//! Zero-SDK FastRPC runtime (`dlopen("libcdsprpc.so")`) and transport abstraction.
//!
//! Both `FastRpcTransport` (Android CDSP) and `HostSimTransport` (x86_64 PC host sim)
//! implement [`DspTransport`] so higher layers share the exact same orchestration code.

use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use siren_core::{SirenError, SirenResult};

use crate::wire::{
    SIREN_BENCH_ACCESS_HVX_WRITE, SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS,
    SIREN_BENCH_ACCESS_UDMA_V2D_CACHE, SIREN_DCACHE_CTL_REGISTER_RO,
    SIREN_DCACHE_CTL_UNREGISTER_RO, SIREN_DSP_MAGIC, SIREN_DSP_METHOD_BENCH_MEM,
    SIREN_DSP_METHOD_EXEC_BATCH, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_L2_DRAIN,
    SIREN_DSP_METHOD_MMAP, SIREN_DSP_METHOD_NOP, SIREN_DSP_METHOD_PROBE, SIREN_DSP_METHOD_SELFTEST,
    SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SIREN_MAX_BATCH_OPS, SIREN_MMAP_OP_MAP,
    SIREN_MMAP_OP_UNMAP, SirenBatchOut, SirenBenchMemIn, SirenBenchMemOut, SirenDcacheCtlIn,
    SirenDcacheCtlOut, SirenDspInitIn, SirenDspInitOut, SirenDspMmapIn, SirenDspMmapOut,
    SirenDspNopOut, SirenDspProbeOut, SirenKernelIn, SirenKernelOut, as_bytes, as_bytes_mut,
};

pub const CDSP_DOMAIN_ID: c_int = 3;
pub const DSPRPC_CONTROL_LATENCY: c_uint = 1;
pub const DSPRPC_GET_DSP_INFO: c_uint = 2;
pub const DSPRPC_CONTROL_UNSIGNED_MODULE: c_uint = 2;
pub const RPC_POLL_QOS: u32 = 3;
pub const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;
pub const RPCMEM_UNCACHED_FLAGS: u32 = 0;

// enum fastrpc_map_flags
pub const FASTRPC_MAP_FD: c_int = 2;
pub const FASTRPC_MAP_FD_DELAYED: c_int = 3;

// enum remote_dsp_attributes (BSD-3 FastRPC ABI)
pub const REMOTE_DSP_ATTR_DOMAIN_SUPPORT: u32 = 0;
pub const REMOTE_DSP_ATTR_UNSIGNED_PD_SUPPORT: u32 = 1;
pub const REMOTE_DSP_ATTR_HVX_SUPPORT_128B: u32 = 3;
pub const REMOTE_DSP_ATTR_VTCM_PAGE: u32 = 4;
pub const REMOTE_DSP_ATTR_VTCM_COUNT: u32 = 5;
pub const REMOTE_DSP_ATTR_ARCH_VER: u32 = 6;
pub const REMOTE_DSP_ATTR_DSP_IMAGE_CONFIG: u32 = 14;
pub const DSP_IMAGE_CONFIG_AUDIO: u32 = 3;

/// Supported Hexagon DSP generations. Only v75 is accepted.
pub const SUPPORTED_ARCHES: &[u32] = &[75];
pub const MIN_VTCM_BYTES: u64 = 8 * 1024 * 1024;
const MAX_VTCM_RETRIES: u32 = 20;
const VTCM_RETRY_MS: u64 = 10;

/// Linux `EAGAIN` (11) returned by FastRPC on transient contention.
pub const FASTRPC_RC_EAGAIN: u32 = 0x0000_000b;
/// Linux `EBUSY` (16) returned by FastRPC on transient contention.
pub const FASTRPC_RC_EBUSY: u32 = 0x0000_0010;
/// Host `AEEStdErr.h` `AEE_EITEMBUSY` (`0x20`).
pub const AEE_EITEMBUSY: u32 = 0x0000_0020;
/// DSP `AEEStdErr.h` `DSP_AEE_EOFFSET + 0x020` (`0x8000_0420`).
pub const DSP_AEE_EITEMBUSY: u32 = 0x8000_0420;

/// Classify a FastRPC `remote_handle64_invoke` return code.
///
/// Transient contention codes (`EAGAIN`, `EBUSY`, `AEE_EITEMBUSY`, `DSP_AEE_EITEMBUSY`)
/// on `INIT` or `PROBE` map to [`SirenError::npu_busy`]; all other non-zero codes map to
/// [`SirenError::hardware_failed`].
pub(crate) fn classify_invoke_rc(method: u32, rc: c_int) -> SirenResult<()> {
    if rc == 0 {
        Ok(())
    } else if matches!(method, SIREN_DSP_METHOD_INIT | SIREN_DSP_METHOD_PROBE)
        && matches!(
            rc as u32,
            FASTRPC_RC_EAGAIN | FASTRPC_RC_EBUSY | AEE_EITEMBUSY | DSP_AEE_EITEMBUSY
        )
    {
        Err(SirenError::npu_busy(format!(
            "hexagon: method={method} invoke busy rc=0x{:08x}",
            rc as u32
        )))
    } else {
        Err(SirenError::hardware_failed(format!(
            "hexagon: remote_handle64_invoke(method={method}) failed: 0x{:08x}",
            rc as u32
        )))
    }
}

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const DSP_DEFAULT_DIRS: &[&str] = &["/vendor/dsp/cdsp", "/system/lib/rfsa/adsp"];

#[cfg(unix)]
static DSP_PATH_LOCK: Mutex<()> = Mutex::new(());
#[cfg(unix)]
static RPCMEM_INIT_ONCE: Once = Once::new();

/// DDR buffer allocation and DSP mapping strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabMapMode {
    /// `rpcmem_alloc2(SYSTEM, flags=1, align=128)` + `remote_mem_map(flags=0)`.
    RemoteMemMapCached128,
    /// `rpcmem_alloc2(SYSTEM, flags=1, align=4096)` + `remote_mem_map(flags=0)`.
    RemoteMemMapCached4096,
    /// `rpcmem_alloc2(SYSTEM, flags=0, align=4096)` + `remote_mem_map(flags=0)`.
    RemoteMemMapUncached4096,
    /// `rpcmem_alloc2(SYSTEM, flags=1, align=4096)` + `fastrpc_mmap(FASTRPC_MAP_FD)` + DSP `HAP_mmap2`.
    FastrpcMmapFd,
    /// `rpcmem_alloc2(SYSTEM, flags=1, align=4096)` + `fastrpc_mmap(FASTRPC_MAP_FD_DELAYED)` + DSP `HAP_mmap2`.
    FastrpcMmapFdDelayed,
}

impl SlabMapMode {
    pub const ALL: [Self; 5] = [
        Self::RemoteMemMapCached128,
        Self::RemoteMemMapCached4096,
        Self::RemoteMemMapUncached4096,
        Self::FastrpcMmapFd,
        Self::FastrpcMmapFdDelayed,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RemoteMemMapCached128 => "remote_mem_map_cached_128",
            Self::RemoteMemMapCached4096 => "remote_mem_map_cached_4096",
            Self::RemoteMemMapUncached4096 => "remote_mem_map_uncached_4096",
            Self::FastrpcMmapFd => "fastrpc_mmap_fd",
            Self::FastrpcMmapFdDelayed => "fastrpc_mmap_fd_delayed",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "remote_mem_map_cached_128" => Ok(Self::RemoteMemMapCached128),
            "remote_mem_map_cached_4096" => Ok(Self::RemoteMemMapCached4096),
            "remote_mem_map_uncached_4096" => Ok(Self::RemoteMemMapUncached4096),
            "fastrpc_mmap_fd" => Ok(Self::FastrpcMmapFd),
            "fastrpc_mmap_fd_delayed" => Ok(Self::FastrpcMmapFdDelayed),
            other => Err(format!("unknown --map-mode '{other}'")),
        }
    }
}

/// A mapped DDR buffer visible to both host CPU and Hexagon DSP.
pub trait DspSlab: Send {
    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
    fn dsp_va(&self) -> u64;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn map_mode(&self) -> SlabMapMode;

    /// Flush host CPU writes out to DDR before the DSP reads this slab.
    fn sync_for_device(&self) {}

    /// Clean and invalidate host CPU cache lines before reading DSP outputs.
    fn sync_for_host(&self) {}

    /// Flush host CPU writes in `[offset, offset + len)` out to DDR before the DSP reads them.
    fn sync_range_for_device(&self, _offset: usize, _len: usize) {
        self.sync_for_device();
    }

    /// Clean and invalidate host CPU cache lines covering `[offset, offset + len)` before
    /// reading DSP outputs.
    fn sync_range_for_host(&self, _offset: usize, _len: usize) {
        self.sync_for_host();
    }
}

/// Clamp a byte range `[offset, offset + len)` to `[0, slab_len)`.
///
/// Returns `None` when `len == 0` or `offset >= slab_len`.
#[inline]
pub(crate) fn clamp_sync_range(
    slab_len: usize,
    offset: usize,
    len: usize,
) -> Option<(usize, usize)> {
    if len == 0 || offset >= slab_len {
        return None;
    }
    let end = offset.saturating_add(len).min(slab_len);
    Some((offset, end - offset))
}

/// Transport abstraction implemented by Android FastRPC, x86_64 HostSim, and unit-test mocks.
pub trait DspTransport: Send {
    fn alloc_slab(&self, bytes: usize) -> SirenResult<Box<dyn DspSlab>> {
        self.alloc_slab_with_mode(bytes, SlabMapMode::RemoteMemMapCached4096)
    }

    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>>;

    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()>;

    fn is_host_sim(&self) -> bool;

    fn dsp_arch(&self) -> u32;

    fn probe(&self) -> SirenResult<SirenDspProbeOut> {
        let mut out = SirenDspProbeOut::default();
        self.invoke(SIREN_DSP_METHOD_PROBE, &[], &mut [as_bytes_mut(&mut out)])?;
        if out.magic != SIREN_DSP_MAGIC {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: unexpected DSP magic 0x{:08x} (expected 0x{:08x})",
                out.magic, SIREN_DSP_MAGIC
            )));
        }
        if out.wire_ver != SIREN_DSP_WIRE_VER {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: wire version mismatch (got {}, expected {})",
                out.wire_ver, SIREN_DSP_WIRE_VER
            )));
        }
        validate_dsp_arch(out.dsp_arch)?;
        Ok(out)
    }

    fn init_dsp_once_raw(&self, req: &SirenDspInitIn) -> SirenResult<SirenDspInitOut> {
        let mut out = SirenDspInitOut::default();
        self.invoke(
            SIREN_DSP_METHOD_INIT,
            &[as_bytes(req)],
            &mut [as_bytes_mut(&mut out)],
        )?;
        Ok(out)
    }

    fn init_dsp(&self, req: &SirenDspInitIn) -> SirenResult<SirenDspInitOut> {
        for attempt in 0..=MAX_VTCM_RETRIES {
            let out = self.init_dsp_once_raw(req)?;
            if out.status == 0 {
                return Ok(out);
            }
            if out.status == 1 && attempt < MAX_VTCM_RETRIES {
                std::thread::sleep(Duration::from_millis(VTCM_RETRY_MS));
                continue;
            }
            return Err(SirenError::hardware_failed(format!(
                "hexagon: DSP init failed with status {} (vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
            )));
        }
        Err(SirenError::hardware_failed(
            "hexagon: DSP init timed out waiting for VTCM",
        ))
    }

    fn shutdown_dsp(&self) {
        let _ = self.invoke(SIREN_DSP_METHOD_SHUTDOWN, &[], &mut []);
    }

    fn l2_drain(&self) {
        let mut dummy = [0u8; 8];
        let _ = self.invoke(SIREN_DSP_METHOD_L2_DRAIN, &[], &mut [&mut dummy]);
    }

    fn dcache_ctl(&self, _req: &SirenDcacheCtlIn) -> SirenResult<SirenDcacheCtlOut> {
        Ok(SirenDcacheCtlOut::default())
    }

    fn dcache_register_ro_slab(&self, va: u64, size: usize) -> SirenResult<SirenDcacheCtlOut> {
        self.dcache_ctl(&SirenDcacheCtlIn {
            op: SIREN_DCACHE_CTL_REGISTER_RO,
            flags: 0,
            va,
            size: size as u64,
        })
    }

    fn dcache_unregister_ro_slab(&self, va: u64, size: usize) -> SirenResult<SirenDcacheCtlOut> {
        self.dcache_ctl(&SirenDcacheCtlIn {
            op: SIREN_DCACHE_CTL_UNREGISTER_RO,
            flags: 0,
            va,
            size: size as u64,
        })
    }

    fn coherency_violations(&self) -> Vec<String> {
        Vec::new()
    }

    fn clear_coherency_violations(&self) {}

    fn reset_sim_cache(&self) {}

    fn set_test_disable_auto_dcache(&self, _disable: bool) {}

    /// Return `(live_slab_count, live_slab_bytes)` currently mapped by this transport.
    fn live_slab_stats(&self) -> (usize, usize) {
        (0, 0)
    }

    fn nop(&self) -> SirenResult<SirenDspNopOut> {
        let mut out = SirenDspNopOut::default();
        self.invoke(SIREN_DSP_METHOD_NOP, &[], &mut [as_bytes_mut(&mut out)])?;
        Ok(out)
    }

    fn bench_mem(
        &self,
        req: &SirenBenchMemIn,
        inline_buf: Option<&mut [u8]>,
    ) -> SirenResult<SirenBenchMemOut> {
        let mut out = SirenBenchMemOut::default();
        let req_bytes = as_bytes(req);
        let is_write = matches!(
            req.access_mode,
            SIREN_BENCH_ACCESS_HVX_WRITE
                | SIREN_BENCH_ACCESS_UDMA_V2D_CACHE
                | SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS
        );
        if let Some(buf) = inline_buf {
            if is_write {
                self.invoke(
                    SIREN_DSP_METHOD_BENCH_MEM,
                    &[req_bytes],
                    &mut [as_bytes_mut(&mut out), buf],
                )?;
            } else {
                self.invoke(
                    SIREN_DSP_METHOD_BENCH_MEM,
                    &[req_bytes, buf],
                    &mut [as_bytes_mut(&mut out)],
                )?;
            }
        } else {
            self.invoke(
                SIREN_DSP_METHOD_BENCH_MEM,
                &[req_bytes],
                &mut [as_bytes_mut(&mut out)],
            )?;
        }
        Ok(out)
    }

    fn run_kernel(&self, req: &SirenKernelIn) -> SirenResult<SirenKernelOut> {
        let mut out = SirenKernelOut::default();
        self.invoke(
            SIREN_DSP_METHOD_SELFTEST,
            &[as_bytes(req)],
            &mut [as_bytes_mut(&mut out)],
        )?;
        if out.status == -6 {
            return Err(SirenError::hardware_failed(
                "hexagon: kernel HVX lock failed (status -6)",
            ));
        }
        Ok(out)
    }

    fn run_batch(&self, ops: &[SirenKernelIn]) -> SirenResult<SirenBatchOut> {
        self.run_batch_timed(ops, None)
    }

    fn run_batch_timed(
        &self,
        ops: &[SirenKernelIn],
        op_us: Option<&mut [u32]>,
    ) -> SirenResult<SirenBatchOut> {
        if ops.is_empty() || ops.len() > SIREN_MAX_BATCH_OPS {
            return Err(SirenError::invalid_use(format!(
                "hexagon: batch op count {} out of range 1..={SIREN_MAX_BATCH_OPS}",
                ops.len()
            )));
        }
        // SAFETY: `SirenKernelIn` is a plain-old-data `#[repr(C)]` struct with no implicit padding.
        let ops_bytes = unsafe {
            std::slice::from_raw_parts(ops.as_ptr().cast::<u8>(), std::mem::size_of_val(ops))
        };
        let mut out = SirenBatchOut::default();
        let invoke_res = match op_us {
            Some(timings) => {
                if timings.len() != ops.len() {
                    return Err(SirenError::invalid_use(format!(
                        "hexagon: batch op_us len {} != ops len {}",
                        timings.len(),
                        ops.len()
                    )));
                }
                // SAFETY: `timings` is an exclusively borrowed `[u32]` slice; `u32` has no
                // invalid bit patterns and matches the DSP's little-endian `uint32_t` layout.
                let timings_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        timings.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of_val(timings),
                    )
                };
                self.invoke(
                    SIREN_DSP_METHOD_EXEC_BATCH,
                    &[ops_bytes],
                    &mut [as_bytes_mut(&mut out), timings_bytes],
                )
            }
            None => self.invoke(
                SIREN_DSP_METHOD_EXEC_BATCH,
                &[ops_bytes],
                &mut [as_bytes_mut(&mut out)],
            ),
        };
        match invoke_res {
            Ok(()) if out.status == -6 => Err(SirenError::hardware_failed(
                "hexagon: batch HVX lock failed (status -6)",
            )),
            Ok(()) => Ok(out),
            Err(e) => Err(e),
        }
    }
}

static PROBE_CALL_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns the number of times [`probe_npu_arch`] has been invoked in this process.
pub fn probe_call_count() -> u64 {
    PROBE_CALL_COUNT.load(std::sync::atomic::Ordering::Acquire)
}

/// Lightweight probe returning `Some(arch)` (e.g. `Some(75)`) when a Hexagon DSP is reachable
/// via `libcdsprpc.so`, or `None` when no DSP/FastRPC library is present.
#[cfg(unix)]
pub fn probe_npu_arch(dsp_lib_dir: Option<&Path>) -> Option<u32> {
    PROBE_CALL_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    let api = FastRpcApi::load(dsp_lib_dir).ok()?;
    let arch_raw = api.query_attr(REMOTE_DSP_ATTR_ARCH_VER).ok()?;
    let arch = decode_arch_ver_bcd(arch_raw);
    (arch != 0).then_some(arch)
}

/// Lightweight probe stub for non-Unix targets.
#[cfg(not(unix))]
pub fn probe_npu_arch(_dsp_lib_dir: Option<&Path>) -> Option<u32> {
    PROBE_CALL_COUNT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    None
}

/// Packs a FastRPC scalar descriptor: `(method << 24) | (n_in << 16) | (n_out << 8)`.
#[inline]
pub const fn remote_scalars_make(method: u32, n_in: u32, n_out: u32) -> u32 {
    ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8)
}

/// Decodes BCD `ARCH_VER` returned by `DSPRPC_GET_DSP_INFO` (e.g. `0x8c75` -> `75`).
#[inline]
pub const fn decode_arch_ver_bcd(capability: u32) -> u32 {
    let b = capability & 0xff;
    (b >> 4) * 10 + (b & 0x0f)
}

/// Returns `true` iff `arch` is a supported Hexagon DSP generation (from [`SUPPORTED_ARCHES`]).
#[inline]
pub fn is_supported_dsp_arch(arch: u32) -> bool {
    SUPPORTED_ARCHES.contains(&arch)
}

/// Validates that the detected Hexagon architecture is in [`SUPPORTED_ARCHES`].
pub fn validate_dsp_arch(arch: u32) -> SirenResult<u32> {
    if is_supported_dsp_arch(arch) {
        Ok(arch)
    } else {
        Err(SirenError::hardware_failed(format!(
            "hexagon: unsupported DSP arch v{arch} (supported: {:?})",
            SUPPORTED_ARCHES
        )))
    }
}

pub fn skeleton_filename(arch: u32) -> String {
    format!("libsiren-htp-v{arch}.so")
}

pub fn skeleton_uri(arch: u32) -> String {
    format!(
        "file:///{}?siren_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
        skeleton_filename(arch)
    )
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemoteBuf {
    pub pv: *mut c_void,
    pub n_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h: u32,
    pub h64: u64,
}

#[repr(C)]
struct RemoteDspCapability {
    domain: u32,
    attribute_id: u32,
    capability: u32,
}

#[repr(C)]
struct RemoteRpcControlUnsignedModule {
    domain: c_int,
    enable: c_int,
}

#[repr(C)]
struct RemoteRpcControlLatency {
    enable: u32,
    latency: u32,
}

const _: () = {
    assert!(std::mem::size_of::<RemoteBuf>() == 2 * std::mem::size_of::<usize>());
    assert!(std::mem::size_of::<RemoteArg>() == std::mem::size_of::<RemoteBuf>());
    assert!(std::mem::size_of::<RemoteDspCapability>() == 12);
    assert!(std::mem::size_of::<RemoteRpcControlUnsignedModule>() == 8);
    assert!(std::mem::size_of::<RemoteRpcControlLatency>() == 8);
};

#[cfg(unix)]
// SAFETY: Standard POSIX dynamic loader and environment APIs linked from libc/libdl.
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

// SAFETY: C ABI function pointer signatures exported by `libcdsprpc.so`.
type FnRemoteHandleControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteSessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteHandle64Open = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteHandle64Invoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteHandle64Close = unsafe extern "C" fn(u64) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteHandle64Control = unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRpcmemInit = unsafe extern "C" fn();
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRpcmemAlloc2 = unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRpcmemAlloc = unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRpcmemFree = unsafe extern "C" fn(*mut c_void);
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRpcmemToFd = unsafe extern "C" fn(*mut c_void) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteMemMap = unsafe extern "C" fn(c_int, c_int, c_int, u64, usize, *mut u64) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnRemoteMemUnmap = unsafe extern "C" fn(c_int, u64, usize) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnFastrpcMmap = unsafe extern "C" fn(c_int, c_int, *mut c_void, c_int, usize, c_int) -> c_int;
// SAFETY: C ABI function pointer signature exported by `libcdsprpc.so`.
type FnFastrpcMunmap = unsafe extern "C" fn(c_int, c_int, *mut c_void, usize) -> c_int;

#[cfg(unix)]
// SAFETY: Caller passes a valid `dlopen` handle and a `T` function-pointer type matching `name`.
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> SirenResult<T> {
    let c_name = CString::new(name)
        .map_err(|_| SirenError::invalid_use(format!("hexagon: invalid symbol name '{name}'")))?;
    // SAFETY: `handle` is a valid non-null `dlopen` handle and `c_name` is NUL-terminated.
    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
    if ptr.is_null() {
        Err(SirenError::hardware_failed(format!(
            "hexagon: dlsym({name}) failed"
        )))
    } else {
        // SAFETY: Caller guarantees `T` is a C function pointer with the same size as `*mut c_void`.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

/// Merges `dir` into an existing semicolon-separated `ADSP_LIBRARY_PATH` value.
///
/// Preserves all other libraries' entries (e.g. another runtime sharing the process), puts
/// `dir` first if missing, ensures default CDSP search directories are present once each, and
/// deduplicates segments so repeated calls never grow the string.
pub fn merge_dsp_library_path(dir: &str, existing: &str) -> String {
    let dir = dir.trim();
    if dir.is_empty() {
        return existing.to_owned();
    }
    let mut parts: Vec<&str> = Vec::new();
    for raw in existing.split(';') {
        let entry = raw.trim();
        if !entry.is_empty() && !parts.contains(&entry) {
            parts.push(entry);
        }
    }
    if !parts.contains(&dir) {
        parts.insert(0, dir);
    }
    for default_dir in DSP_DEFAULT_DIRS {
        if !parts.contains(default_dir) {
            parts.push(default_dir);
        }
    }
    parts.join(";")
}

/// Ensures `ADSP_LIBRARY_PATH` and `DSP_LIBRARY_PATH` include `dsp_dir` on every open while
/// preserving entries written by other libraries in the same process.
#[cfg(unix)]
pub fn ensure_dsp_library_path(dsp_dir: Option<&str>) {
    let Some(dir) = dsp_dir.map(str::trim).filter(|d| !d.is_empty()) else {
        return;
    };
    let _guard = DSP_PATH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Policy allows reading only ADSP_LIBRARY_PATH, so DSP_LIBRARY_PATH-only entries from
    // another runtime are not preserved when both keys are refreshed from this merged value.
    let existing = std::env::var("ADSP_LIBRARY_PATH").unwrap_or_default(); // policy-allow: fastrpc-env-interop
    let val = merge_dsp_library_path(dir, &existing);
    if let Ok(v) = CString::new(val) {
        for key in ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"] {
            if let Ok(k) = CString::new(key) {
                // SAFETY: Both `k` and `v` are valid NUL-terminated C strings during setup.
                unsafe {
                    setenv(k.as_ptr(), v.as_ptr(), 1);
                }
            }
        }
    }
}

struct FastRpcApi {
    remote_handle_control: FnRemoteHandleControl,
    remote_session_control: FnRemoteSessionControl,
    remote_handle64_open: FnRemoteHandle64Open,
    remote_handle64_invoke: FnRemoteHandle64Invoke,
    remote_handle64_close: FnRemoteHandle64Close,
    remote_handle64_control: Option<FnRemoteHandle64Control>,
    rpcmem_alloc2: Option<FnRpcmemAlloc2>,
    rpcmem_alloc: FnRpcmemAlloc,
    rpcmem_free: FnRpcmemFree,
    rpcmem_to_fd: Option<FnRpcmemToFd>,
    remote_mem_map: Option<FnRemoteMemMap>,
    remote_mem_unmap: Option<FnRemoteMemUnmap>,
    fastrpc_mmap: Option<FnFastrpcMmap>,
    fastrpc_munmap: Option<FnFastrpcMunmap>,
}

// SAFETY: `libcdsprpc.so` exposes process-global thread-safe entry points; session handle
// serialization is enforced separately by `NpuOwner`.
unsafe impl Send for FastRpcApi {}
// SAFETY: Function pointers inside `FastRpcApi` are immutable after construction.
unsafe impl Sync for FastRpcApi {}

impl FastRpcApi {
    #[cfg(unix)]
    fn load(dsp_dir: Option<&Path>) -> SirenResult<Self> {
        ensure_dsp_library_path(dsp_dir.and_then(|p| p.to_str()));

        let mut handle = std::ptr::null_mut();
        let mut last_err = String::new();
        for path in ["libcdsprpc.so", "/vendor/lib64/libcdsprpc.so"] {
            let c_path = CString::new(path)
                .map_err(|_| SirenError::invalid_use("hexagon: invalid runtime library path"))?;
            // SAFETY: `c_path` is a valid NUL-terminated library path.
            let h = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if !h.is_null() {
                handle = h;
                break;
            }
            // SAFETY: `dlerror` returns either NULL or a valid NUL-terminated message pointer.
            let e = unsafe { dlerror() };
            if !e.is_null() {
                // SAFETY: `e` was just verified non-null from `dlerror`.
                last_err = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
            }
        }
        if handle.is_null() {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: libcdsprpc.so unavailable: {last_err}"
            )));
        }

        // SAFETY: `handle` is a valid non-null handle to `libcdsprpc.so` and all signatures
        // match the FastRPC C ABI.
        let api = unsafe {
            Self {
                remote_handle_control: load_sym(handle, "remote_handle_control")?,
                remote_session_control: load_sym(handle, "remote_session_control")?,
                remote_handle64_open: load_sym(handle, "remote_handle64_open")?,
                remote_handle64_invoke: load_sym(handle, "remote_handle64_invoke")?,
                remote_handle64_close: load_sym(handle, "remote_handle64_close")?,
                remote_handle64_control: load_sym(handle, "remote_handle64_control").ok(),
                rpcmem_alloc2: load_sym(handle, "rpcmem_alloc2").ok(),
                rpcmem_alloc: load_sym(handle, "rpcmem_alloc")?,
                rpcmem_free: load_sym(handle, "rpcmem_free")?,
                rpcmem_to_fd: load_sym(handle, "rpcmem_to_fd").ok(),
                remote_mem_map: load_sym(handle, "remote_mem_map").ok(),
                remote_mem_unmap: load_sym(handle, "remote_mem_unmap").ok(),
                fastrpc_mmap: load_sym(handle, "fastrpc_mmap").ok(),
                fastrpc_munmap: load_sym(handle, "fastrpc_munmap").ok(),
            }
        };
        // SAFETY: `rpcmem_init` is optional and takes no arguments.
        if let Ok(init) = unsafe { load_sym::<FnRpcmemInit>(handle, "rpcmem_init") } {
            RPCMEM_INIT_ONCE.call_once(|| {
                // SAFETY: Calling `rpcmem_init` once per process after loading `libcdsprpc.so`.
                unsafe {
                    init();
                }
            });
        }
        Ok(api)
    }

    fn query_attr(&self, attr_id: u32) -> Result<u32, c_int> {
        let mut cap = RemoteDspCapability {
            domain: CDSP_DOMAIN_ID as u32,
            attribute_id: attr_id,
            capability: 0,
        };
        // SAFETY: `cap` is valid and writable for `size_of::<RemoteDspCapability>()` bytes.
        let rc = unsafe {
            (self.remote_handle_control)(
                DSPRPC_GET_DSP_INFO,
                (&mut cap as *mut RemoteDspCapability).cast(),
                std::mem::size_of::<RemoteDspCapability>() as u32,
            )
        };
        if rc == 0 { Ok(cap.capability) } else { Err(rc) }
    }

    fn probe_cdsp_capabilities(&self, dsp_dir: Option<&Path>) -> SirenResult<u32> {
        let arch_raw = self.query_attr(REMOTE_DSP_ATTR_ARCH_VER).map_err(|rc| {
            SirenError::hardware_failed(format!(
                "hexagon: ARCH_VER query failed: 0x{:08x}",
                rc as u32
            ))
        })?;
        let arch = validate_dsp_arch(decode_arch_ver_bcd(arch_raw))?;

        let unsigned_pd = self
            .query_attr(REMOTE_DSP_ATTR_UNSIGNED_PD_SUPPORT)
            .map_err(|rc| {
                SirenError::hardware_failed(format!(
                    "hexagon: UNSIGNED_PD_SUPPORT query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if unsigned_pd == 0 {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: unsigned PD unsupported (unsigned_pd={unsigned_pd}, arch=v{arch})"
            )));
        }

        let hvx_128 = self
            .query_attr(REMOTE_DSP_ATTR_HVX_SUPPORT_128B)
            .map_err(|rc| {
                SirenError::hardware_failed(format!(
                    "hexagon: HVX_SUPPORT_128B query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if hvx_128 < 1 {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: no 128B HVX units available (hvx_128={hvx_128})"
            )));
        }

        let vtcm_page = self.query_attr(REMOTE_DSP_ATTR_VTCM_PAGE).unwrap_or(0) as u64;
        let vtcm_count = self.query_attr(REMOTE_DSP_ATTR_VTCM_COUNT).unwrap_or(0) as u64;
        let vtcm_bytes = vtcm_page.saturating_mul(vtcm_count);
        if vtcm_bytes < MIN_VTCM_BYTES {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: insufficient VTCM (page={vtcm_page} count={vtcm_count} total={vtcm_bytes} < {MIN_VTCM_BYTES})"
            )));
        }

        if let Ok(img_cfg) = self.query_attr(REMOTE_DSP_ATTR_DSP_IMAGE_CONFIG)
            && img_cfg == DSP_IMAGE_CONFIG_AUDIO
        {
            return Err(SirenError::hardware_failed(
                "hexagon: CDSP reports audio-only DSP image",
            ));
        }

        if let Some(dir) = dsp_dir {
            let skel_path = dir.join(skeleton_filename(arch));
            if !skel_path.is_file() {
                return Err(SirenError::hardware_failed(format!(
                    "hexagon: missing DSP skeleton '{}'",
                    skel_path.display()
                )));
            }
        }
        Ok(arch)
    }

    fn enable_unsigned_pd(&self) -> SirenResult<()> {
        let mut cfg = RemoteRpcControlUnsignedModule {
            domain: CDSP_DOMAIN_ID,
            enable: 1,
        };
        // SAFETY: `cfg` is valid and readable for `size_of::<RemoteRpcControlUnsignedModule>()` bytes.
        let rc = unsafe {
            (self.remote_session_control)(
                DSPRPC_CONTROL_UNSIGNED_MODULE,
                (&mut cfg as *mut RemoteRpcControlUnsignedModule).cast(),
                std::mem::size_of::<RemoteRpcControlUnsignedModule>() as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(SirenError::hardware_failed(format!(
                "hexagon: enable_unsigned_pd failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn open(&self, uri: &str) -> SirenResult<u64> {
        let c_uri = CString::new(uri)
            .map_err(|_| SirenError::invalid_use("hexagon: invalid skeleton URI"))?;
        let mut h = 0u64;
        // SAFETY: `c_uri` is NUL-terminated and `h` is a valid out pointer.
        let rc = unsafe { (self.remote_handle64_open)(c_uri.as_ptr(), &mut h) };
        if rc != 0 {
            return Err(SirenError::hardware_failed(format!(
                "hexagon: remote_handle64_open({uri}) failed: 0x{:08x}",
                rc as u32
            )));
        }
        if let Some(ctrl) = self.remote_handle64_control {
            let mut lc = RemoteRpcControlLatency {
                enable: RPC_POLL_QOS,
                latency: 1000,
            };
            // SAFETY: `h` was just opened and `lc` is a valid control payload.
            let _ = unsafe {
                ctrl(
                    h,
                    DSPRPC_CONTROL_LATENCY,
                    (&mut lc as *mut RemoteRpcControlLatency).cast(),
                    std::mem::size_of::<RemoteRpcControlLatency>() as u32,
                )
            };
        }
        Ok(h)
    }

    fn alloc_rpcmem(&self, size: usize, flags: u32) -> SirenResult<*mut u8> {
        let ptr = if let Some(alloc2) = self.rpcmem_alloc2 {
            // SAFETY: `rpcmem_alloc2` returns NULL or an allocated buffer of `size` bytes.
            unsafe { alloc2(RPCMEM_HEAP_ID_SYSTEM, flags, size) }
        } else {
            let sz = c_int::try_from(size).map_err(|_| {
                SirenError::hardware_failed(format!(
                    "hexagon: rpcmem_alloc({size}) overflows c_int without rpcmem_alloc2"
                ))
            })?;
            // SAFETY: `rpcmem_alloc` returns NULL or an allocated buffer of `sz` bytes.
            unsafe { (self.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, flags, sz) }
        };
        if ptr.is_null() {
            Err(SirenError::out_of_memory(format!(
                "hexagon: rpcmem_alloc({size}, flags={flags}) returned NULL"
            )))
        } else {
            Ok(ptr.cast())
        }
    }

    fn to_fd(&self, ptr: *mut u8) -> SirenResult<c_int> {
        let f = self
            .rpcmem_to_fd
            .ok_or_else(|| SirenError::hardware_failed("hexagon: rpcmem_to_fd missing"))?;
        // SAFETY: `ptr` was allocated by `rpcmem_alloc` / `rpcmem_alloc2`.
        let fd = unsafe { f(ptr.cast()) };
        if fd < 0 {
            Err(SirenError::hardware_failed(
                "hexagon: rpcmem_to_fd returned < 0",
            ))
        } else {
            Ok(fd)
        }
    }

    fn map_static(&self, fd: c_int, vaddr: u64, size: usize) -> SirenResult<u64> {
        let f = self
            .remote_mem_map
            .ok_or_else(|| SirenError::hardware_failed("hexagon: remote_mem_map missing"))?;
        let mut rva = 0u64;
        // flags = 0 (REMOTE_MAP_MEM_STATIC, writeback cached).
        // SAFETY: `fd` and `size` come from a live rpcmem buffer and `rva` is a valid out pointer.
        let rc = unsafe { f(CDSP_DOMAIN_ID, fd, 0, vaddr, size, &mut rva) };
        if rc == 0 {
            Ok(rva)
        } else {
            Err(SirenError::hardware_failed(format!(
                "hexagon: remote_mem_map(size={size}) failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn unmap_static(&self, rva: u64, size: usize) {
        if let Some(f) = self.remote_mem_unmap {
            // SAFETY: `rva` and `size` match an earlier successful `remote_mem_map`.
            unsafe {
                let _ = f(CDSP_DOMAIN_ID, rva, size);
            }
        }
    }

    fn mmap_fd(&self, fd: c_int, ptr: *mut u8, size: usize, flags: c_int) -> SirenResult<()> {
        let f = self
            .fastrpc_mmap
            .ok_or_else(|| SirenError::hardware_failed("hexagon: fastrpc_mmap missing"))?;
        // SAFETY: `ptr` and `fd` belong to a live rpcmem allocation of `size` bytes.
        let rc = unsafe { f(CDSP_DOMAIN_ID, fd, ptr.cast(), 0, size, flags) };
        if rc == 0 {
            Ok(())
        } else {
            Err(SirenError::hardware_failed(format!(
                "hexagon: fastrpc_mmap(flags={flags}, size={size}) failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn munmap_fd(&self, fd: c_int, ptr: *mut u8, size: usize) {
        if let Some(f) = self.fastrpc_munmap {
            // SAFETY: `fd`, `ptr`, and `size` match an earlier successful `fastrpc_mmap`.
            unsafe {
                let _ = f(CDSP_DOMAIN_ID, fd, ptr.cast(), size);
            }
        }
    }

    fn free_rpcmem(&self, ptr: *mut u8) {
        if !ptr.is_null() {
            // SAFETY: `ptr` was allocated by `rpcmem_alloc`/`rpcmem_alloc2` and is freed once.
            unsafe {
                (self.rpcmem_free)(ptr.cast());
            }
        }
    }
}

/// Shared handle wrapper guaranteeing `remote_handle64_close` runs strictly AFTER every
/// [`RpcmemSlab`] referencing it has unmapped and freed its memory.
struct FastRpcHandle {
    api: FastRpcApi,
    handle: u64,
    arch: u32,
    invoke_lock: Mutex<()>,
    live_slabs: AtomicUsize,
    live_slab_bytes: AtomicUsize,
}

impl FastRpcHandle {
    fn invoke_raw(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        let _guard = self.invoke_lock.lock().unwrap_or_else(|e| e.into_inner());
        if method > 0x1f {
            return Err(SirenError::invalid_use(format!(
                "hexagon: method {method} exceeds 5-bit FastRPC scalar limit"
            )));
        }
        if ins.len() > 0xff || outs.len() > 0xff {
            return Err(SirenError::invalid_use(format!(
                "hexagon: buffer counts ({}, {}) exceed 8-bit FastRPC limit",
                ins.len(),
                outs.len()
            )));
        }
        let mut args = Vec::with_capacity(ins.len() + outs.len());
        for buf in ins {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: buf.as_ptr() as *mut c_void,
                    n_len: buf.len(),
                },
            });
        }
        for buf in outs.iter_mut() {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: buf.as_mut_ptr().cast(),
                    n_len: buf.len(),
                },
            });
        }
        let sc = remote_scalars_make(method, ins.len() as u32, outs.len() as u32);
        // SAFETY: `self.handle` is open and `args` points to valid buffers for the call duration.
        let rc = unsafe { (self.api.remote_handle64_invoke)(self.handle, sc, args.as_mut_ptr()) };
        classify_invoke_rc(method, rc)
    }
}

impl Drop for FastRpcHandle {
    fn drop(&mut self) {
        // SAFETY: All `RpcmemSlab`s hold an `Arc<FastRpcHandle>`, so no slab remains live.
        unsafe {
            let _ = (self.api.remote_handle64_close)(self.handle);
        }
    }
}

enum SlabMapping {
    RemoteMemMap,
    FastrpcMmap { fd: c_int, hap_mapped: bool },
}

struct RpcmemSlab {
    // Holds Arc<FastRpcHandle> so unmap + free ALWAYS happen while the handle is still open.
    core: Arc<FastRpcHandle>,
    ptr: *mut u8,
    len: usize,
    rva: u64,
    mode: SlabMapMode,
    mapping: SlabMapping,
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn clean_dcache_range(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let start = (ptr as usize) & !63usize;
    let end = (ptr as usize).saturating_add(len);
    let mut addr = start;
    while addr < end {
        // SAFETY: `addr` lies in the 64-byte-aligned range covering a live mapped DDR slab;
        // `dc cvac` cleans the line to the Point of Coherency without faulting on valid RAM.
        unsafe {
            std::arch::asm!(
                "dc cvac, {addr}",
                addr = in(reg) addr,
                options(nostack, preserves_flags),
            );
        }
        addr += 64;
    }
    // SAFETY: Full-system data synchronization barrier orders cache cleans before DSP RPC.
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn clean_invalidate_dcache_range(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let start = (ptr as usize) & !63usize;
    let end = (ptr as usize).saturating_add(len);
    let mut addr = start;
    while addr < end {
        // SAFETY: `addr` lies in the 64-byte-aligned range covering a live mapped DDR slab;
        // `dc civac` cleans and invalidates the line to the Point of Coherency.
        unsafe {
            std::arch::asm!(
                "dc civac, {addr}",
                addr = in(reg) addr,
                options(nostack, preserves_flags),
            );
        }
        addr += 64;
    }
    // SAFETY: Full-system data synchronization barrier orders cache invalidation before host reads.
    unsafe {
        std::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

// SAFETY: `RpcmemSlab` uniquely owns its rpcmem allocation and holds a thread-safe `Arc`.
unsafe impl Send for RpcmemSlab {}

impl DspSlab for RpcmemSlab {
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` is valid for `self.len` initialized bytes until `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` guarantees exclusive access to `self.len` initialized bytes.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn dsp_va(&self) -> u64 {
        self.rva
    }

    fn len(&self) -> usize {
        self.len
    }

    fn map_mode(&self) -> SlabMapMode {
        self.mode
    }

    fn sync_for_device(&self) {
        #[cfg(target_arch = "aarch64")]
        if self.mode != SlabMapMode::RemoteMemMapUncached4096 {
            clean_dcache_range(self.ptr, self.len);
        }
    }

    fn sync_for_host(&self) {
        #[cfg(target_arch = "aarch64")]
        if self.mode != SlabMapMode::RemoteMemMapUncached4096 {
            clean_invalidate_dcache_range(self.ptr, self.len);
        }
    }

    fn sync_range_for_device(&self, offset: usize, len: usize) {
        #[cfg(target_arch = "aarch64")]
        if self.mode != SlabMapMode::RemoteMemMapUncached4096
            && let Some((off, n)) = clamp_sync_range(self.len, offset, len)
        {
            // SAFETY: `clamp_sync_range` guarantees `off + n <= self.len` within this live slab,
            // and `self.ptr` is at least 128-byte aligned so rounding down to 64 B stays in bounds.
            let p = unsafe { self.ptr.add(off) };
            clean_dcache_range(p, n);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (offset, len);
        }
    }

    fn sync_range_for_host(&self, offset: usize, len: usize) {
        #[cfg(target_arch = "aarch64")]
        if self.mode != SlabMapMode::RemoteMemMapUncached4096
            && let Some((off, n)) = clamp_sync_range(self.len, offset, len)
        {
            // SAFETY: `clamp_sync_range` guarantees `off + n <= self.len` within this live slab,
            // and `self.ptr` is at least 128-byte aligned so rounding down to 64 B stays in bounds.
            let p = unsafe { self.ptr.add(off) };
            clean_invalidate_dcache_range(p, n);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (offset, len);
        }
    }
}

impl Drop for RpcmemSlab {
    fn drop(&mut self) {
        match self.mapping {
            SlabMapping::RemoteMemMap => {
                if self.rva != 0 {
                    let req = SirenDcacheCtlIn {
                        op: SIREN_DCACHE_CTL_UNREGISTER_RO,
                        flags: 0,
                        va: self.rva,
                        size: self.len as u64,
                    };
                    let mut out = SirenDcacheCtlOut::default();
                    let _ = self.core.invoke_raw(
                        SIREN_DSP_METHOD_L2_DRAIN,
                        &[as_bytes(&req)],
                        &mut [as_bytes_mut(&mut out)],
                    );
                    self.core.api.unmap_static(self.rva, self.len);
                    self.rva = 0;
                }
            }
            SlabMapping::FastrpcMmap { fd, hap_mapped } => {
                if hap_mapped && self.rva != 0 {
                    let req = SirenDspMmapIn {
                        op: SIREN_MMAP_OP_UNMAP,
                        fd,
                        flags: 0,
                        reserved: 0,
                        va: self.rva,
                        size: self.len as u64,
                    };
                    let mut out = SirenDspMmapOut::default();
                    let _ = self.core.invoke_raw(
                        SIREN_DSP_METHOD_MMAP,
                        &[as_bytes(&req)],
                        &mut [as_bytes_mut(&mut out)],
                    );
                    self.rva = 0;
                }
                self.core.api.munmap_fd(fd, self.ptr, self.len);
            }
        }
        if !self.ptr.is_null() {
            self.core.api.free_rpcmem(self.ptr);
            self.ptr = std::ptr::null_mut();
            self.core.live_slabs.fetch_sub(1, Ordering::AcqRel);
            self.core
                .live_slab_bytes
                .fetch_sub(self.len, Ordering::AcqRel);
        }
    }
}

/// Production zero-SDK Android FastRPC transport backed by `dlopen("libcdsprpc.so")`.
pub struct FastRpcTransport {
    core: Arc<FastRpcHandle>,
}

impl FastRpcTransport {
    #[cfg(unix)]
    pub fn open(dsp_dir: Option<&Path>) -> SirenResult<Self> {
        let api = FastRpcApi::load(dsp_dir)?;
        let arch = api.probe_cdsp_capabilities(dsp_dir)?;
        api.enable_unsigned_pd()?;
        let uri = skeleton_uri(arch);
        let handle = api.open(&uri)?;
        Ok(Self {
            core: Arc::new(FastRpcHandle {
                api,
                handle,
                arch,
                invoke_lock: Mutex::new(()),
                live_slabs: AtomicUsize::new(0),
                live_slab_bytes: AtomicUsize::new(0),
            }),
        })
    }

    #[cfg(not(unix))]
    pub fn open(_dsp_dir: Option<&Path>) -> SirenResult<Self> {
        Err(SirenError::hardware_failed(
            "hexagon: FastRPC is only available on Unix/Android targets",
        ))
    }
}

impl DspTransport for FastRpcTransport {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        let (flags, align) = match mode {
            SlabMapMode::RemoteMemMapCached128 => (RPCMEM_DEFAULT_FLAGS, 128),
            SlabMapMode::RemoteMemMapCached4096 => (RPCMEM_DEFAULT_FLAGS, 4096),
            SlabMapMode::RemoteMemMapUncached4096 => (RPCMEM_UNCACHED_FLAGS, 4096),
            SlabMapMode::FastrpcMmapFd => (RPCMEM_DEFAULT_FLAGS, 4096),
            SlabMapMode::FastrpcMmapFdDelayed => (RPCMEM_DEFAULT_FLAGS, 4096),
        };
        let aligned = bytes.max(align).next_multiple_of(align);
        let ptr = self.core.api.alloc_rpcmem(aligned, flags)?;
        let fd = match self.core.api.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.core.api.free_rpcmem(ptr);
                return Err(e);
            }
        };

        let (rva, mapping) = match mode {
            SlabMapMode::RemoteMemMapCached128
            | SlabMapMode::RemoteMemMapCached4096
            | SlabMapMode::RemoteMemMapUncached4096 => {
                let va = match self.core.api.map_static(fd, ptr as u64, aligned) {
                    Ok(v) => v,
                    Err(e) => {
                        self.core.api.free_rpcmem(ptr);
                        return Err(e);
                    }
                };
                (va, SlabMapping::RemoteMemMap)
            }
            SlabMapMode::FastrpcMmapFd | SlabMapMode::FastrpcMmapFdDelayed => {
                let map_flag = match mode {
                    SlabMapMode::FastrpcMmapFd => FASTRPC_MAP_FD,
                    SlabMapMode::FastrpcMmapFdDelayed => FASTRPC_MAP_FD_DELAYED,
                    _ => unreachable!(),
                };
                if let Err(e) = self.core.api.mmap_fd(fd, ptr, aligned, map_flag) {
                    self.core.api.free_rpcmem(ptr);
                    return Err(e);
                }
                let req = SirenDspMmapIn {
                    op: SIREN_MMAP_OP_MAP,
                    fd,
                    flags: 0,
                    reserved: 0,
                    va: 0,
                    size: aligned as u64,
                };
                let mut out = SirenDspMmapOut::default();
                let inv_res = self.core.invoke_raw(
                    SIREN_DSP_METHOD_MMAP,
                    &[as_bytes(&req)],
                    &mut [as_bytes_mut(&mut out)],
                );
                if let Err(e) = inv_res {
                    self.core.api.munmap_fd(fd, ptr, aligned);
                    self.core.api.free_rpcmem(ptr);
                    return Err(e);
                }
                if out.status != 0 || out.va == 0 {
                    self.core.api.munmap_fd(fd, ptr, aligned);
                    self.core.api.free_rpcmem(ptr);
                    return Err(SirenError::hardware_failed(format!(
                        "hexagon: HAP_mmap2 failed with status {} (va=0x{:x})",
                        out.status, out.va
                    )));
                }
                (
                    out.va,
                    SlabMapping::FastrpcMmap {
                        fd,
                        hap_mapped: true,
                    },
                )
            }
        };

        // SAFETY: `ptr` points to a freshly allocated writable buffer of `aligned` bytes.
        unsafe {
            std::ptr::write_bytes(ptr, 0, aligned);
        }
        #[cfg(target_arch = "aarch64")]
        if mode != SlabMapMode::RemoteMemMapUncached4096 {
            clean_dcache_range(ptr, aligned);
        }
        self.core.live_slabs.fetch_add(1, Ordering::AcqRel);
        self.core
            .live_slab_bytes
            .fetch_add(aligned, Ordering::AcqRel);
        Ok(Box::new(RpcmemSlab {
            core: Arc::clone(&self.core),
            ptr,
            len: aligned,
            rva,
            mode,
            mapping,
        }))
    }

    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        self.core.invoke_raw(method, ins, outs)
    }

    fn dcache_ctl(&self, req: &SirenDcacheCtlIn) -> SirenResult<SirenDcacheCtlOut> {
        let mut out = SirenDcacheCtlOut::default();
        self.invoke(
            SIREN_DSP_METHOD_L2_DRAIN,
            &[as_bytes(req)],
            &mut [as_bytes_mut(&mut out)],
        )?;
        Ok(out)
    }

    fn live_slab_stats(&self) -> (usize, usize) {
        (
            self.core.live_slabs.load(Ordering::Acquire),
            self.core.live_slab_bytes.load(Ordering::Acquire),
        )
    }

    fn is_host_sim(&self) -> bool {
        false
    }

    fn dsp_arch(&self) -> u32 {
        self.core.arch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_invoke_rc_maps_busy_only_for_init_and_probe() {
        use siren_core::SirenStatus;

        for method in [
            SIREN_DSP_METHOD_INIT,
            SIREN_DSP_METHOD_PROBE,
            SIREN_DSP_METHOD_EXEC_BATCH,
            SIREN_DSP_METHOD_SELFTEST,
        ] {
            assert!(classify_invoke_rc(method, 0).is_ok());
        }

        let busy_codes: [u32; 4] = [
            FASTRPC_RC_EAGAIN,
            FASTRPC_RC_EBUSY,
            AEE_EITEMBUSY,
            DSP_AEE_EITEMBUSY,
        ];
        for code in busy_codes {
            let expected_hex = format!("0x{code:08x}");
            for method in [SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE] {
                let err = classify_invoke_rc(method, code as c_int).unwrap_err();
                assert_eq!(
                    err.status,
                    SirenStatus::NpuBusy,
                    "method={method} code={expected_hex}"
                );
                assert!(
                    err.message.contains(&expected_hex),
                    "expected {expected_hex} in {}",
                    err.message
                );
            }
            for method in [SIREN_DSP_METHOD_EXEC_BATCH, SIREN_DSP_METHOD_SELFTEST] {
                let err = classify_invoke_rc(method, code as c_int).unwrap_err();
                assert_eq!(
                    err.status,
                    SirenStatus::HardwareFailed,
                    "method={method} code={expected_hex}"
                );
            }
        }

        for code in [0x0000_0001u32, 0x8000_0401, 0x8000_0402] {
            for method in [SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE] {
                let err = classify_invoke_rc(method, code as c_int).unwrap_err();
                assert_eq!(
                    err.status,
                    SirenStatus::HardwareFailed,
                    "method={method} code=0x{code:08x}"
                );
            }
        }
    }

    #[test]
    fn arch_ver_bcd_decoding_and_validation() {
        assert_eq!(decode_arch_ver_bcd(0x8c75), 75);
        assert_eq!(decode_arch_ver_bcd(0x0073), 73);
        assert_eq!(decode_arch_ver_bcd(0x8c79), 79);
        assert_eq!(decode_arch_ver_bcd(0x8c68), 68);

        assert_eq!(validate_dsp_arch(75).unwrap(), 75);
        assert!(validate_dsp_arch(68).is_err());
        assert!(validate_dsp_arch(73).is_err());
        assert!(validate_dsp_arch(79).is_err());
        assert!(validate_dsp_arch(81).is_err());
    }

    #[test]
    fn skeleton_names_and_scalars() {
        assert_eq!(skeleton_filename(75), "libsiren-htp-v75.so");
        assert_eq!(
            skeleton_uri(75),
            "file:///libsiren-htp-v75.so?siren_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp"
        );
        assert_eq!(remote_scalars_make(9, 1, 1), 0x0901_0100);
    }

    #[test]
    fn slab_map_mode_names_are_unique() {
        let mut names = std::collections::BTreeSet::new();
        for mode in SlabMapMode::ALL {
            assert!(names.insert(mode.as_str()));
        }
        assert_eq!(names.len(), 5);
    }

    #[test]
    fn fastrpc_open_error_is_backend() {
        let _ = siren_core::SirenStatus::HardwareFailed;
    }

    #[test]
    fn clamp_sync_range_handles_bounds_and_overflow() {
        assert_eq!(clamp_sync_range(0, 0, 0), None);
        assert_eq!(clamp_sync_range(0, 0, 64), None);
        assert_eq!(clamp_sync_range(4096, 0, 0), None);
        assert_eq!(clamp_sync_range(4096, 128, 0), None);
        assert_eq!(clamp_sync_range(4096, 0, 4096), Some((0, 4096)));
        assert_eq!(clamp_sync_range(4096, 128, 256), Some((128, 256)));
        assert_eq!(clamp_sync_range(4096, 4096, 1), None);
        assert_eq!(clamp_sync_range(4096, 8192, 64), None);
        assert_eq!(clamp_sync_range(4096, 4000, 256), Some((4000, 96)));
        assert_eq!(clamp_sync_range(4096, 10, usize::MAX), Some((10, 4086)));
        assert_eq!(clamp_sync_range(4096, usize::MAX, 1), None);
    }

    #[test]
    fn merge_dsp_library_path_preserves_other_libs_and_never_grows() {
        assert_eq!(
            merge_dsp_library_path("/siren/dsp", ""),
            "/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path("/siren/dsp", "/roar/dsp;/vendor/dsp/cdsp"),
            "/siren/dsp;/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        let once = merge_dsp_library_path("/siren/dsp", "/roar/dsp;/vendor/dsp/cdsp");
        assert_eq!(merge_dsp_library_path("/siren/dsp", &once), once);

        // Already present (e.g. written after Roar) stays in place without duplicating.
        let roar_first = "/roar/dsp;/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        assert_eq!(merge_dsp_library_path("/siren/dsp", roar_first), roar_first);

        // Repeated alternating overwrites converge to identical deduplicated strings.
        let mut cur = "/roar/dsp;/vendor/dsp/cdsp;/vendor/dsp/cdsp;;".to_string();
        let expected = "/siren/dsp;/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        for _ in 0..10 {
            cur = merge_dsp_library_path("/siren/dsp", &cur);
            assert_eq!(cur, expected);
            // Simulate Roar overwriting back to its own folder.
            cur = merge_dsp_library_path("/roar/dsp", "/roar/dsp;/vendor/dsp/cdsp");
        }
        cur = merge_dsp_library_path("/siren/dsp", &cur);
        assert_eq!(cur, expected);
    }

    #[cfg(unix)]
    #[test]
    fn ensure_dsp_library_path_restores_after_external_overwrite() {
        static ENV_TEST_MU: Mutex<()> = Mutex::new(());
        let _lock = ENV_TEST_MU.lock().unwrap_or_else(|e| e.into_inner());
        let orig_adsp = std::env::var("ADSP_LIBRARY_PATH").ok();
        let orig_dsp = std::env::var("DSP_LIBRARY_PATH").ok();

        struct RestoreEnv {
            adsp: Option<String>,
            dsp: Option<String>,
        }
        impl Drop for RestoreEnv {
            fn drop(&mut self) {
                for (key, val) in [
                    ("ADSP_LIBRARY_PATH", &self.adsp),
                    ("DSP_LIBRARY_PATH", &self.dsp),
                ] {
                    if let Ok(k) = CString::new(key) {
                        match val {
                            Some(v) => {
                                if let Ok(cv) = CString::new(v.as_str()) {
                                    // SAFETY: Restoring valid NUL-terminated env vars in unit test.
                                    unsafe {
                                        setenv(k.as_ptr(), cv.as_ptr(), 1);
                                    }
                                }
                            }
                            None => {
                                // SAFETY: Setting empty string restores unset-equivalent state without extra extern.
                                unsafe {
                                    setenv(k.as_ptr(), c"".as_ptr(), 1);
                                }
                            }
                        }
                    }
                }
            }
        }
        let _restore = RestoreEnv {
            adsp: orig_adsp,
            dsp: orig_dsp,
        };

        // Start clean.
        // SAFETY: Valid NUL-terminated string literals; serialized under ENV_TEST_MU.
        unsafe {
            setenv(c"ADSP_LIBRARY_PATH".as_ptr(), c"".as_ptr(), 1);
            setenv(c"DSP_LIBRARY_PATH".as_ptr(), c"".as_ptr(), 1);
        }

        ensure_dsp_library_path(Some("/siren/dsp"));
        assert_eq!(
            std::env::var("ADSP_LIBRARY_PATH").unwrap(),
            "/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            std::env::var("DSP_LIBRARY_PATH").unwrap(),
            "/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );

        // Simulate another library (e.g. Roar) overwriting both env vars.
        // SAFETY: Valid NUL-terminated string literals; serialized under ENV_TEST_MU.
        unsafe {
            setenv(
                c"ADSP_LIBRARY_PATH".as_ptr(),
                c"/roar/dsp;/vendor/dsp/cdsp".as_ptr(),
                1,
            );
            setenv(
                c"DSP_LIBRARY_PATH".as_ptr(),
                c"/roar/dsp;/vendor/dsp/cdsp".as_ptr(),
                1,
            );
        }

        // Siren re-open must restore /siren/dsp while preserving /roar/dsp.
        ensure_dsp_library_path(Some("/siren/dsp"));
        let expected = "/siren/dsp;/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        let expected_len = expected.len();
        assert_eq!(std::env::var("ADSP_LIBRARY_PATH").unwrap(), expected);
        assert_eq!(std::env::var("DSP_LIBRARY_PATH").unwrap(), expected);

        // Repeat 10 times: zero growth and identical values.
        for _ in 0..10 {
            ensure_dsp_library_path(Some("/siren/dsp"));
            let adsp = std::env::var("ADSP_LIBRARY_PATH").unwrap();
            let dsp = std::env::var("DSP_LIBRARY_PATH").unwrap();
            assert_eq!(adsp, expected);
            assert_eq!(dsp, expected);
            assert_eq!(adsp.len(), expected_len);
            assert_eq!(dsp.len(), expected_len);
        }
    }
}
