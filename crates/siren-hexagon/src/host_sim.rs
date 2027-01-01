// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)

//! x86_64 PC host-simulation transport that compiles and `dlopen`s `dsp/siren_dsp_skel.c`.
//!
//! Includes a non-coherent 64-byte-line DSP L1D/L2 cache tracker that flags stale host writes
//! and unflushed DSP writes across batches, stages, and slab reuse.
//!
//! Strictly excluded from Android builds so release `libsiren.so` never contains `cc` logic.

#[cfg(all(unix, not(target_os = "android")))]
mod imp {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Condvar, Mutex, OnceLock};

    use siren_core::{SirenError, SirenResult};

    use crate::fastrpc::{
        DspSlab, DspTransport, MIN_VTCM_BYTES, RemoteArg, RemoteBuf, SlabMapMode,
        remote_scalars_make,
    };
    use crate::wire::{
        SIREN_BENCH_SRC_DSP_HEAP, SIREN_BENCH_SRC_INLINE_BUF, SIREN_BENCH_SRC_VTCM,
        SIREN_DCACHE_CTL_UNREGISTER_RO, SIREN_DSP_METHOD_BENCH_MEM, SIREN_DSP_METHOD_CLOSE,
        SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_L2_DRAIN, SIREN_DSP_METHOD_PROBE,
        SIREN_DSP_METHOD_SHUTDOWN, SirenDcacheCtlIn, SirenDcacheCtlOut, SirenDspInitOut,
        SirenDspProbeOut, as_bytes, as_bytes_mut, dsp_op_name,
    };

    const RTLD_NOW: c_int = 2;
    const RTLD_LOCAL: c_int = 0;
    const LINE_SIZE: u64 = 64;
    const LINE_MASK: u64 = LINE_SIZE - 1;
    const MAX_RECORDED_VIOLATIONS: usize = 256;

    // SAFETY: Standard POSIX dynamic loader APIs linked from libdl/libc.
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *const c_char;
    }

    // SAFETY: C ABI function pointer signature exported by `siren_dsp_skel.c`.
    type FnSkelInvoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
    type FnSimDcacheCb = extern "C" fn(usize, usize);
    type FnSimAccessCb = extern "C" fn(usize, usize, c_int, u32, u32);
    // SAFETY: C ABI hook registration signature exported under SIREN_HMX_HOST_SIM.
    type FnSetSimHooks = unsafe extern "C" fn(Option<FnSimDcacheCb>, Option<FnSimAccessCb>);

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum LineState {
        DspClean,
        DspDirty,
        StaleInDsp,
    }

    #[derive(Default)]
    struct SimCacheState {
        /// Sorted, disjoint 64B-aligned `[start, end)` intervals.
        intervals: Vec<(u64, u64, LineState)>,
        /// Sorted, disjoint mapped slab `[start, end)` intervals.
        live_slabs: Vec<(u64, u64)>,
        violations: Vec<String>,
        total_violations: usize,
        in_non_slab_bench_mem: bool,
    }

    #[inline]
    fn align_outward_u64(addr: u64, bytes: u64) -> Option<(u64, u64)> {
        if bytes == 0 {
            return None;
        }
        let s = addr & !LINE_MASK;
        let raw_end = addr.saturating_add(bytes);
        let e = raw_end.saturating_add(LINE_MASK) & !LINE_MASK;
        (e > s).then_some((s, e))
    }

    impl SimCacheState {
        fn clear(&mut self) {
            self.intervals.clear();
            self.violations.clear();
            self.total_violations = 0;
        }

        fn register_live_slab(&mut self, start: u64, end: u64) {
            let pos = self.live_slabs.partition_point(|&(ss, _)| ss < start);
            self.live_slabs.insert(pos, (start, end));
        }

        fn unregister_live_slab(&mut self, start: u64, end: u64) {
            if let Ok(idx) = self.live_slabs.binary_search_by_key(&start, |&(ss, _)| ss)
                && self.live_slabs[idx].1 == end
            {
                self.live_slabs.remove(idx);
            }
            self.remove_range(start, end);
        }

        fn is_in_live_slab(&self, s: u64, e: u64) -> bool {
            let mut cur = s;
            let mut pos = self.live_slabs.partition_point(|&(_, se)| se <= s);
            while cur < e {
                let Some(&(ss, se)) = self.live_slabs.get(pos) else {
                    return false;
                };
                if ss > cur {
                    return false;
                }
                cur = se;
                pos += 1;
            }
            true
        }

        fn nearest_slab_desc(&self, s: u64, e: u64) -> String {
            if self.live_slabs.is_empty() {
                return "none".to_string();
            }
            let mut best: Option<(u64, u64, u64)> = None;
            for &(ss, se) in &self.live_slabs {
                let dist = if e <= ss {
                    ss - e
                } else {
                    s.saturating_sub(se)
                };
                if best.is_none_or(|(bd, _, _)| dist < bd) {
                    best = Some((dist, ss, se));
                }
            }
            if let Some((_, ss, se)) = best {
                if s >= ss && s < se && e > se {
                    format!(
                        "[0x{ss:x}, 0x{se:x}) ({} B), exceeds end by {} B",
                        se - ss,
                        e - se
                    )
                } else if e > ss && e <= se && s < ss {
                    format!(
                        "[0x{ss:x}, 0x{se:x}) ({} B), precedes start by {} B",
                        se - ss,
                        ss - s
                    )
                } else if s < ss && e > se {
                    format!(
                        "[0x{ss:x}, 0x{se:x}) ({} B), spans before by {} B and past end by {} B",
                        se - ss,
                        ss - s,
                        e - se
                    )
                } else {
                    format!("[0x{ss:x}, 0x{se:x}) ({} B)", se - ss)
                }
            } else {
                "none".to_string()
            }
        }

        fn record_violation(&mut self, msg: String) {
            self.total_violations += 1;
            if self.violations.len() < MAX_RECORDED_VIOLATIONS {
                self.violations.push(msg);
            }
        }

        fn coalesce_at(&mut self, mut idx: usize) {
            if idx > 0
                && self.intervals[idx - 1].1 == self.intervals[idx].0
                && self.intervals[idx - 1].2 == self.intervals[idx].2
            {
                self.intervals[idx - 1].1 = self.intervals[idx].1;
                self.intervals.remove(idx);
                idx -= 1;
            }
            if idx + 1 < self.intervals.len()
                && self.intervals[idx].1 == self.intervals[idx + 1].0
                && self.intervals[idx].2 == self.intervals[idx + 1].2
            {
                self.intervals[idx].1 = self.intervals[idx + 1].1;
                self.intervals.remove(idx + 1);
            }
        }

        fn remove_range(&mut self, s: u64, e: u64) {
            if e <= s {
                return;
            }
            let mut i = self.intervals.partition_point(|&(_, ie, _)| ie <= s);
            while i < self.intervals.len() {
                let (is, ie, st) = self.intervals[i];
                if is >= e {
                    break;
                }
                if is < s && ie > e {
                    self.intervals[i] = (is, s, st);
                    self.intervals.insert(i + 1, (e, ie, st));
                    break;
                } else if is < s {
                    self.intervals[i].1 = s;
                    i += 1;
                } else if ie > e {
                    self.intervals[i].0 = e;
                    break;
                } else {
                    self.intervals.remove(i);
                }
            }
        }

        fn set_range(&mut self, s: u64, e: u64, state: LineState) {
            if e <= s {
                return;
            }
            self.remove_range(s, e);
            let pos = self.intervals.partition_point(|&(is, _, _)| is < s);
            self.intervals.insert(pos, (s, e, state));
            self.coalesce_at(pos);
        }

        fn on_dcache_clean_inval(&mut self, addr: u64, bytes: u64) {
            if let Some((s, e)) = align_outward_u64(addr, bytes) {
                if !self.in_non_slab_bench_mem && !self.is_in_live_slab(s, e) {
                    let desc = self.nearest_slab_desc(s, e);
                    self.record_violation(format!(
                        "DcacheOutOfSlabBounds: flush [0x{s:x}, 0x{e:x}) ({} B) outside live slabs (nearest slab {desc})",
                        e - s
                    ));
                }
                self.remove_range(s, e);
            }
        }

        fn on_host_sync_for_device(&mut self, addr: u64, bytes: u64) {
            let Some((s, e)) = align_outward_u64(addr, bytes) else {
                return;
            };
            let mut i = self.intervals.partition_point(|&(_, ie, _)| ie <= s);
            let mut to_stale: Vec<(u64, u64)> = Vec::new();
            let mut reported_dirty = false;
            while i < self.intervals.len() {
                let (is, ie, st) = self.intervals[i];
                if is >= e {
                    break;
                }
                if st == LineState::DspDirty {
                    let os = is.max(s);
                    let oe = ie.min(e);
                    if !reported_dirty {
                        self.record_violation(format!(
                            "HostWriteOverDspDirty: host sync_for_device [0x{s:x}, 0x{e:x}) overlaps DspDirty [0x{os:x}, 0x{oe:x}) ({} B)",
                            oe - os
                        ));
                        reported_dirty = true;
                    }
                    to_stale.push((os, oe));
                } else if st == LineState::DspClean {
                    to_stale.push((is.max(s), ie.min(e)));
                }
                i += 1;
            }
            for (os, oe) in to_stale {
                self.set_range(os, oe, LineState::StaleInDsp);
            }
        }

        fn on_host_sync_for_host(&mut self, addr: u64, bytes: u64) {
            let Some((s, e)) = align_outward_u64(addr, bytes) else {
                return;
            };
            let mut i = self.intervals.partition_point(|&(_, ie, _)| ie <= s);
            while i < self.intervals.len() {
                let (is, ie, st) = self.intervals[i];
                if is >= e {
                    break;
                }
                if st == LineState::DspDirty {
                    let os = is.max(s);
                    let oe = ie.min(e);
                    self.record_violation(format!(
                        "HostReadDspDirty: host sync [0x{s:x}, 0x{e:x}) overlaps DspDirty [0x{os:x}, 0x{oe:x}) ({} B)",
                        oe - os
                    ));
                    break;
                }
                i += 1;
            }
        }

        fn on_dsp_access(
            &mut self,
            addr: u64,
            bytes: u64,
            is_write: bool,
            op_idx: u32,
            op_code: u32,
        ) {
            let Some((s, e)) = align_outward_u64(addr, bytes) else {
                return;
            };
            if !self.is_in_live_slab(s, e) {
                let kind = if is_write { "write" } else { "read" };
                let desc = self.nearest_slab_desc(s, e);
                self.record_violation(format!(
                    "DspAccessOutOfSlabBounds: op[{op_idx}] {} {kind} [0x{s:x}, 0x{e:x}) ({} B) outside live slabs (nearest slab {desc})",
                    dsp_op_name(op_code),
                    e - s
                ));
            }
            if !is_write {
                let mut i = self.intervals.partition_point(|&(_, ie, _)| ie <= s);
                let mut fill_clean: Vec<(u64, u64)> = Vec::new();
                let mut cur = s;
                let mut reported_stale = false;
                while i < self.intervals.len() {
                    let (is, ie, _) = self.intervals[i];
                    if is >= e {
                        break;
                    }
                    if is > cur {
                        fill_clean.push((cur, is.min(e)));
                    }
                    if !reported_stale && self.intervals[i].2 == LineState::StaleInDsp {
                        let os = is.max(s);
                        let oe = ie.min(e);
                        self.record_violation(format!(
                            "DspReadStaleFromHost: op[{op_idx}] {} read [0x{s:x}, 0x{e:x}) overlaps StaleInDsp [0x{os:x}, 0x{oe:x}) ({} B)",
                            dsp_op_name(op_code),
                            oe - os
                        ));
                        reported_stale = true;
                    }
                    cur = ie.min(e);
                    i += 1;
                }
                if cur < e {
                    fill_clean.push((cur, e));
                }
                for (fs, fe) in fill_clean {
                    self.set_range(fs, fe, LineState::DspClean);
                }
            } else {
                let raw_end = addr.saturating_add(bytes);
                let partial_head = (addr & LINE_MASK) != 0;
                let partial_tail = (raw_end & LINE_MASK) != 0;
                let mut check = |ls: u64, le: u64, which: &str| {
                    let mut i = self.intervals.partition_point(|&(_, ie, _)| ie <= ls);
                    while i < self.intervals.len() {
                        let (is, ie, st) = self.intervals[i];
                        if is >= le {
                            break;
                        }
                        if st == LineState::StaleInDsp {
                            self.record_violation(format!(
                                "DspPartialWriteStale({which}): op[{op_idx}] {} write [0x{addr:x}, 0x{raw_end:x}) shares line [0x{ls:x}, 0x{le:x}) with StaleInDsp [0x{:x}, 0x{:x})",
                                dsp_op_name(op_code),
                                is.max(ls),
                                ie.min(le)
                            ));
                            break;
                        }
                        i += 1;
                    }
                };
                if partial_head {
                    check(s, s + LINE_SIZE, "head");
                }
                if partial_tail && (!partial_head || e - LINE_SIZE > s) {
                    check(e - LINE_SIZE, e, "tail");
                }
                self.set_range(s, e, LineState::DspDirty);
            }
        }
    }

    static SIM_CACHE: Mutex<SimCacheState> = Mutex::new(SimCacheState {
        intervals: Vec::new(),
        live_slabs: Vec::new(),
        violations: Vec::new(),
        total_violations: 0,
        in_non_slab_bench_mem: false,
    });

    extern "C" fn sim_dcache_cb(start: usize, bytes: usize) {
        let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        st.on_dcache_clean_inval(start as u64, bytes as u64);
    }

    extern "C" fn sim_access_cb(
        addr: usize,
        bytes: usize,
        is_write: c_int,
        op_idx: u32,
        op_code: u32,
    ) {
        let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        st.on_dsp_access(addr as u64, bytes as u64, is_write != 0, op_idx, op_code);
    }

    static COMPILED_SIM_SO: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    // Serializes HostSimTransport sessions across parallel test threads because the
    // dlopen'd DSP skeleton holds process-global g_ctx/g_pool state.
    static HOST_SIM_ACTIVE: Mutex<bool> = Mutex::new(false);
    static HOST_SIM_CV: Condvar = Condvar::new();

    // Models exclusive CDSP VTCM ownership across clients in the same process.
    static SIM_VTCM_HOLDER: Mutex<Option<u64>> = Mutex::new(None);
    static NEXT_SIM_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

    fn next_sim_client_id() -> u64 {
        NEXT_SIM_CLIENT_ID.fetch_add(1, Ordering::Relaxed)
    }

    /// Exclusive simulated VTCM lease representing another CDSP client (e.g. an NPU LLM).
    pub struct SimExternalVtcmLease {
        id: u64,
    }

    impl SimExternalVtcmLease {
        /// Attempts to acquire the simulated exclusive VTCM.
        ///
        /// Returns `None` while Siren or another client currently holds VTCM.
        pub fn try_acquire() -> Option<Self> {
            let mut holder = SIM_VTCM_HOLDER.lock().unwrap_or_else(|e| e.into_inner());
            if holder.is_some() {
                return None;
            }
            let id = next_sim_client_id();
            *holder = Some(id);
            Some(Self { id })
        }
    }

    impl Drop for SimExternalVtcmLease {
        fn drop(&mut self) {
            let mut holder = SIM_VTCM_HOLDER.lock().unwrap_or_else(|e| e.into_inner());
            if *holder == Some(self.id) {
                *holder = None;
            }
        }
    }

    /// Returns `true` if any simulated client currently holds exclusive VTCM.
    pub fn is_sim_vtcm_held() -> bool {
        SIM_VTCM_HOLDER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    struct HostSimGuard;

    impl HostSimGuard {
        fn acquire() -> Self {
            let mut active = HOST_SIM_ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            while *active {
                active = HOST_SIM_CV.wait(active).unwrap_or_else(|e| e.into_inner());
            }
            *active = true;
            Self
        }
    }

    impl Drop for HostSimGuard {
        fn drop(&mut self) {
            let mut active = HOST_SIM_ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
            *active = false;
            HOST_SIM_CV.notify_one();
        }
    }

    struct SimHandle {
        invoke: FnSkelInvoke,
        handle: u64,
        vtcm_client_id: u64,
        invoke_lock: Mutex<()>,
        disable_auto_dcache: AtomicBool,
        live_slab_count: AtomicUsize,
        live_slab_bytes: AtomicUsize,
        _session_guard: HostSimGuard,
    }

    impl Drop for SimHandle {
        fn drop(&mut self) {
            let mut holder = SIM_VTCM_HOLDER.lock().unwrap_or_else(|e| e.into_inner());
            if *holder == Some(self.vtcm_client_id) {
                *holder = None;
            }
        }
    }

    impl SimHandle {
        fn invoke_raw(
            &self,
            method: u32,
            ins: &[&[u8]],
            outs: &mut [&mut [u8]],
        ) -> SirenResult<()> {
            if method > 0x1f {
                return Err(SirenError::invalid_use(format!(
                    "host-sim: method {method} exceeds 5-bit scalar limit"
                )));
            }
            if ins.len() > 0xff || outs.len() > 0xff {
                return Err(SirenError::invalid_use(
                    "host-sim: too many FastRPC buffers",
                ));
            }
            let _guard = self.invoke_lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut vtcm_guard = if method == SIREN_DSP_METHOD_INIT {
                let holder = SIM_VTCM_HOLDER.lock().unwrap_or_else(|e| e.into_inner());
                if holder.is_some_and(|other| other != self.vtcm_client_id) {
                    if let Some(out0) = outs.first_mut() {
                        let busy = SirenDspInitOut {
                            status: 1,
                            ..SirenDspInitOut::default()
                        };
                        let bytes = as_bytes(&busy);
                        if out0.len() >= bytes.len() {
                            out0[..bytes.len()].copy_from_slice(bytes);
                        }
                    }
                    return Ok(());
                }
                Some(holder)
            } else {
                None
            };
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
            struct NonSlabBenchMemGuard(bool);
            impl Drop for NonSlabBenchMemGuard {
                fn drop(&mut self) {
                    if self.0 {
                        let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                        st.in_non_slab_bench_mem = false;
                    }
                }
            }
            let non_slab_bench_mem = method == SIREN_DSP_METHOD_BENCH_MEM
                && ins.first().is_some_and(|b| {
                    if b.len() >= 4 {
                        let src = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        matches!(
                            src,
                            SIREN_BENCH_SRC_INLINE_BUF
                                | SIREN_BENCH_SRC_DSP_HEAP
                                | SIREN_BENCH_SRC_VTCM
                        )
                    } else {
                        false
                    }
                });
            if non_slab_bench_mem {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.in_non_slab_bench_mem = true;
            }
            let _non_slab_guard = NonSlabBenchMemGuard(non_slab_bench_mem);
            let sc = remote_scalars_make(method, ins.len() as u32, outs.len() as u32);
            // SAFETY: `args` points to valid buffers for the duration of the synchronous call.
            let rc = unsafe { (self.invoke)(self.handle, sc, args.as_mut_ptr()) };
            if method == SIREN_DSP_METHOD_PROBE
                && rc == 0
                && let Some(out0) = outs.first_mut()
                && out0.len() >= std::mem::size_of::<SirenDspProbeOut>()
            {
                let held_by_other = SIM_VTCM_HOLDER
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .is_some_and(|other| other != self.vtcm_client_id);
                let total = (MIN_VTCM_BYTES as u32).to_le_bytes();
                let avail = if held_by_other {
                    0u32.to_le_bytes()
                } else {
                    total
                };
                out0[12..16].copy_from_slice(&total);
                out0[16..20].copy_from_slice(&avail);
            }
            if method == SIREN_DSP_METHOD_INIT
                && rc == 0
                && let Some(holder) = vtcm_guard.as_mut()
                && let Some(out0) = outs.first()
                && out0.len() >= 4
                && u32::from_le_bytes([out0[0], out0[1], out0[2], out0[3]]) == 0
            {
                **holder = Some(self.vtcm_client_id);
            }
            drop(vtcm_guard);
            if rc == 0 && (method == SIREN_DSP_METHOD_SHUTDOWN || method == SIREN_DSP_METHOD_CLOSE)
            {
                let mut holder = SIM_VTCM_HOLDER.lock().unwrap_or_else(|e| e.into_inner());
                if *holder == Some(self.vtcm_client_id) {
                    *holder = None;
                }
            }
            if rc == 0 {
                Ok(())
            } else {
                Err(SirenError::hardware_failed(format!(
                    "host-sim: siren_dsp_skel_handle_invoke(method={method}) failed: {rc}"
                )))
            }
        }
    }

    // SAFETY: `SimHandle` stores an immutable function pointer, opaque handle value, and thread-safe lock/atomic.
    unsafe impl Send for SimHandle {}
    // SAFETY: `SimHandle` fields are synchronized or immutable after initialization.
    unsafe impl Sync for SimHandle {}

    struct HostSimSlab {
        keep_alive: Arc<SimHandle>,
        ptr: NonNull<u8>,
        layout: Layout,
        mode: SlabMapMode,
    }

    // SAFETY: `HostSimSlab` uniquely owns its heap allocation.
    unsafe impl Send for HostSimSlab {}

    impl DspSlab for HostSimSlab {
        fn as_slice(&self) -> &[u8] {
            // SAFETY: `self.ptr` points to `self.layout.size()` initialized bytes until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.layout.size()) }
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `&mut self` guarantees exclusive access to `self.layout.size()` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }

        fn dsp_va(&self) -> u64 {
            self.ptr.as_ptr() as u64
        }

        fn len(&self) -> usize {
            self.layout.size()
        }

        fn map_mode(&self) -> SlabMapMode {
            self.mode
        }

        fn sync_for_device(&self) {
            let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.on_host_sync_for_device(self.dsp_va(), self.layout.size() as u64);
        }

        fn sync_for_host(&self) {
            let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.on_host_sync_for_host(self.dsp_va(), self.layout.size() as u64);
        }

        fn sync_range_for_device(&self, offset: usize, len: usize) {
            if let Some((off, n)) =
                crate::fastrpc::clamp_sync_range(self.layout.size(), offset, len)
            {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.on_host_sync_for_device(self.dsp_va().saturating_add(off as u64), n as u64);
            }
        }

        fn sync_range_for_host(&self, offset: usize, len: usize) {
            if let Some((off, n)) =
                crate::fastrpc::clamp_sync_range(self.layout.size(), offset, len)
            {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.on_host_sync_for_host(self.dsp_va().saturating_add(off as u64), n as u64);
            }
        }
    }

    impl Drop for HostSimSlab {
        fn drop(&mut self) {
            let va = self.dsp_va();
            let size = self.layout.size();
            if !self.keep_alive.disable_auto_dcache.load(Ordering::Acquire) {
                let req = SirenDcacheCtlIn {
                    op: SIREN_DCACHE_CTL_UNREGISTER_RO,
                    flags: 0,
                    va,
                    size: size as u64,
                };
                let mut out = SirenDcacheCtlOut::default();
                let _ = self.keep_alive.invoke_raw(
                    SIREN_DSP_METHOD_L2_DRAIN,
                    &[as_bytes(&req)],
                    &mut [as_bytes_mut(&mut out)],
                );
            }
            {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.unregister_live_slab(va, va.saturating_add(size as u64));
            }
            // SAFETY: `self.ptr` and `self.layout` match the `alloc_zeroed` allocation.
            unsafe {
                dealloc(self.ptr.as_ptr(), self.layout);
            }
            self.keep_alive
                .live_slab_count
                .fetch_sub(1, Ordering::AcqRel);
            self.keep_alive
                .live_slab_bytes
                .fetch_sub(size, Ordering::AcqRel);
        }
    }

    /// Compiles `dsp/siren_dsp_skel.c` once per process and drives it via `DspTransport`.
    pub struct HostSimTransport {
        inner: Arc<SimHandle>,
    }

    impl HostSimTransport {
        pub fn default_dsp_dir() -> PathBuf {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("dsp")
        }

        pub fn open_default() -> SirenResult<Self> {
            Self::open(&Self::default_dsp_dir())
        }

        pub fn open(dsp_dir: &Path) -> SirenResult<Self> {
            let session_guard = HostSimGuard::acquire();
            let so_path = COMPILED_SIM_SO
                .get_or_init(|| compile_host_sim_so(dsp_dir))
                .as_ref()
                .map_err(|e| {
                    SirenError::hardware_failed(format!("host-sim compile failed: {e}"))
                })?;

            let c_path = CString::new(so_path.to_string_lossy().as_bytes())
                .map_err(|_| SirenError::invalid_use("host-sim: invalid .so path"))?;
            // SAFETY: `c_path` is a valid NUL-terminated path to the compiled host-sim library.
            let lib = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if lib.is_null() {
                // SAFETY: `dlerror` returns NULL or a valid NUL-terminated C string.
                let err = unsafe { dlerror() };
                let msg = if err.is_null() {
                    "unknown dlopen error".to_string()
                } else {
                    // SAFETY: `err` was just checked non-null.
                    unsafe { CStr::from_ptr(err) }
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(SirenError::hardware_failed(format!(
                    "host-sim: dlopen({}) failed: {msg}",
                    so_path.display()
                )));
            }

            let sym = CString::new("siren_dsp_skel_handle_invoke")
                .map_err(|_| SirenError::invalid_use("host-sim: invalid symbol name"))?;
            // SAFETY: `lib` is a valid non-null handle returned by `dlopen`.
            let raw = unsafe { dlsym(lib, sym.as_ptr()) };
            if raw.is_null() {
                return Err(SirenError::hardware_failed(
                    "host-sim: missing symbol siren_dsp_skel_handle_invoke",
                ));
            }
            // SAFETY: `siren_dsp_skel_handle_invoke` matches `FnSkelInvoke`.
            let invoke: FnSkelInvoke =
                unsafe { std::mem::transmute_copy::<*mut c_void, FnSkelInvoke>(&raw) };

            let hook_sym = CString::new("siren_dsp_skel_set_sim_hooks")
                .map_err(|_| SirenError::invalid_use("host-sim: invalid hook symbol name"))?;
            // SAFETY: `lib` is a valid non-null handle returned by `dlopen`.
            let raw_hook = unsafe { dlsym(lib, hook_sym.as_ptr()) };
            if raw_hook.is_null() {
                return Err(SirenError::hardware_failed(
                    "host-sim: missing symbol siren_dsp_skel_set_sim_hooks",
                ));
            }
            // SAFETY: `siren_dsp_skel_set_sim_hooks` matches `FnSetSimHooks`.
            let set_hooks: FnSetSimHooks =
                unsafe { std::mem::transmute_copy::<*mut c_void, FnSetSimHooks>(&raw_hook) };
            {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.clear();
            }
            // SAFETY: `sim_dcache_cb` and `sim_access_cb` are static `extern "C"` functions.
            unsafe {
                set_hooks(Some(sim_dcache_cb), Some(sim_access_cb));
            }

            Ok(Self {
                inner: Arc::new(SimHandle {
                    invoke,
                    handle: 1,
                    vtcm_client_id: next_sim_client_id(),
                    invoke_lock: Mutex::new(()),
                    disable_auto_dcache: AtomicBool::new(false),
                    live_slab_count: AtomicUsize::new(0),
                    live_slab_bytes: AtomicUsize::new(0),
                    _session_guard: session_guard,
                }),
            })
        }

        pub fn coherency_violations(&self) -> Vec<String> {
            let st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.violations.clone()
        }

        pub fn total_coherency_violations(&self) -> usize {
            let st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.total_violations
        }

        pub fn clear_coherency_violations(&self) {
            let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.violations.clear();
            st.total_violations = 0;
        }

        pub fn reset_sim_cache(&self) {
            let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            st.clear();
        }

        pub fn set_test_disable_auto_dcache(&self, disable: bool) {
            self.inner
                .disable_auto_dcache
                .store(disable, Ordering::Release);
        }
    }

    fn compile_host_sim_so(dsp_dir: &Path) -> Result<PathBuf, String> {
        let src = dsp_dir.join("siren_dsp_skel.c");
        if !src.is_file() {
            return Err(format!("missing {}", src.display()));
        }
        let out_dir = std::env::temp_dir().join(format!("siren-sim-{}", std::process::id()));
        fs::create_dir_all(&out_dir)
            .map_err(|e| format!("failed to create {}: {e}", out_dir.display()))?;
        let so_path = out_dir.join("libsiren-htp-v75.so");
        let output = Command::new("cc")
            .args([
                "-O2",
                "-shared",
                "-fPIC",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Wno-unused-function",
                "-Wno-psabi",
                "-Werror",
                "-DSIREN_HMX_HOST_SIM=1",
                "-DSIREN_HOST_UDMA_EMU=1",
                "-I",
            ])
            .arg(dsp_dir)
            .arg(&src)
            .arg("-o")
            .arg(&so_path)
            .arg("-lm")
            .output()
            .map_err(|e| format!("failed to spawn cc: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("cc exited with {}:\n{stderr}", output.status));
        }
        Ok(so_path)
    }

    impl DspTransport for HostSimTransport {
        fn alloc_slab_with_mode(
            &self,
            bytes: usize,
            mode: SlabMapMode,
        ) -> SirenResult<Box<dyn DspSlab>> {
            let aligned = bytes.max(4096).next_multiple_of(4096);
            let layout = Layout::from_size_align(aligned, 4096)
                .map_err(|_| SirenError::invalid_use("host-sim: invalid slab layout"))?;
            // SAFETY: `layout` has non-zero size and power-of-two alignment 4096.
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or_else(|| {
                SirenError::out_of_memory(format!("host-sim: slab alloc({aligned}) failed"))
            })?;
            let start = ptr.as_ptr() as u64;
            {
                let mut st = SIM_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                st.register_live_slab(start, start.saturating_add(aligned as u64));
            }
            self.inner.live_slab_count.fetch_add(1, Ordering::AcqRel);
            self.inner
                .live_slab_bytes
                .fetch_add(aligned, Ordering::AcqRel);
            Ok(Box::new(HostSimSlab {
                keep_alive: Arc::clone(&self.inner),
                ptr,
                layout,
                mode,
            }))
        }

        fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
            self.inner.invoke_raw(method, ins, outs)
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

        fn coherency_violations(&self) -> Vec<String> {
            HostSimTransport::coherency_violations(self)
        }

        fn clear_coherency_violations(&self) {
            HostSimTransport::clear_coherency_violations(self);
        }

        fn reset_sim_cache(&self) {
            HostSimTransport::reset_sim_cache(self);
        }

        fn set_test_disable_auto_dcache(&self, disable: bool) {
            HostSimTransport::set_test_disable_auto_dcache(self, disable);
        }

        fn live_slab_stats(&self) -> (usize, usize) {
            (
                self.inner.live_slab_count.load(Ordering::Acquire),
                self.inner.live_slab_bytes.load(Ordering::Acquire),
            )
        }

        fn is_host_sim(&self) -> bool {
            true
        }

        fn dsp_arch(&self) -> u32 {
            75
        }
    }
}

#[cfg(all(unix, not(target_os = "android")))]
pub use imp::{HostSimTransport, SimExternalVtcmLease, is_sim_vtcm_held};
