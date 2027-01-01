// SPDX-License-Identifier: MIT

//! Dedicated single-thread NPU session owner with strict call timeout and poisoning.
//!
//! Because a Hexagon FastRPC handle has no internal mutex, one thread per process owns
//! the `DspTransport` session and serializes every call submitted by callers.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use siren_core::family::{HardwareWaitHook, RouteAbortSignal};
use siren_core::{SirenError, SirenResult, SirenStatus};

use crate::fastrpc::{DspSlab, DspTransport, FastRpcTransport, MIN_VTCM_BYTES, SlabMapMode};
use crate::wire::{SIREN_INIT_HMX_ENABLE, SirenDspInitIn, SirenDspInitOut};

/// Default time limit for a single NPU call before marking the route as failed.
pub const DEFAULT_NPU_CALL_TIMEOUT: Duration = Duration::from_secs(3);

/// Number of separate full-wait jobs where all VTCM is reported free on every try
/// before the NPU is marked BROKEN (Draft 6 Section 6 Rule 8).
pub const ALL_FREE_BUSY_BROKEN_JOBS: u32 = 3;

/// Bounded wait when acquiring/resuming VTCM held by another CDSP client.
/// Matches the agreed 1.0 s wait budget; `submit_with_deadline` and
/// `ensure_dsp_initialized_locked` cap the caller's wait to `max_wait` while
/// `InitAttemptState::Abandoned` cleans up any trailing in-flight RPC on the
/// owner thread without blocking the caller.
pub const RESUME_VTCM_WAIT_LIMIT: Duration = Duration::from_millis(1_000);

/// Single-attempt probe wait cap used when a warm fallback route is already loaded.
/// Always performs exactly one `init_dsp_once_raw` try (no retry loop), returning
/// `SirenStatus::NpuBusy` immediately if the DSP reports VTCM contention.
pub const QUICK_NPU_PROBE_WAIT: Duration = Duration::from_millis(1);

/// Hard wall-clock deadline for a single quick probe (`probe()` + 1
/// `init_dsp_once_raw` RPC), distinct from `call_timeout` (3 s). Exceeding this
/// returns `SirenStatus::NpuBusy` without poisoning the shared owner.
pub const QUICK_NPU_PROBE_DEADLINE: Duration = Duration::from_millis(400);
const RESUME_RETRY_SLEEP: Duration = Duration::from_millis(10);
const BEST_EFFORT_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(200);

const ABORT_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Optional cooperative per-job cancel predicate checked during bounded waits.
pub type CancelCheck = Arc<dyn Fn() -> bool + Send + Sync>;

/// Identifier for a logical client sharing an [`NpuOwner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NpuClientId(pub u64);

struct LeaseState {
    next_client_id: u64,
    /// Maps client ID -> active (`true` = un-yielded, `false` = yielded).
    clients: BTreeMap<u64, bool>,
    /// Number of callers currently acquiring a lease (between checking DSP state
    /// and marking themselves active in `clients`). Prevents `ShutdownIfIdle`
    /// from tearing down a session that a caller is about to adopt.
    acquiring_count: usize,
    /// `true` while the owner thread is executing `transport.shutdown_dsp()`.
    /// Ensures acquiring callers do not reuse a DSP session being torn down.
    dsp_shutting_down: bool,
    /// Live registered RO weight slabs across all engines sharing this owner.
    ro_slabs: Vec<(u64, usize)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InitAttemptState {
    /// Queued or `init_dsp_once_raw` currently running on the owner thread.
    Pending,
    /// Owner thread finished `init_dsp_once_raw` (`status == 0`), registered RO
    /// slabs, and published `dsp_initialized = true`. Waiting for caller decision.
    SucceededWaitingCaller,
    /// Caller timed out or cancelled. Owner thread must shut down immediately if
    /// it has not published `dsp_initialized = true`; otherwise the caller sends
    /// non-blocking `OwnerMsg::ShutdownIfIdle` after dropping its `AcquiringGuard`.
    Abandoned,
    /// Caller received `Ok(true)` without being cancelled and will mark itself
    /// active before dropping its `AcquiringGuard`.
    Adopted,
}

struct AcquiringGuard<'a> {
    lease_state: &'a Arc<Mutex<LeaseState>>,
    released: Arc<AtomicBool>,
}

impl<'a> AcquiringGuard<'a> {
    fn enter(lease_state: &'a Arc<Mutex<LeaseState>>) -> Self {
        let mut lease = lease_state.lock().unwrap_or_else(|e| e.into_inner());
        lease.acquiring_count = lease.acquiring_count.saturating_add(1);
        Self {
            lease_state,
            released: Arc::new(AtomicBool::new(false)),
        }
    }

    fn released_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.released)
    }

    fn release(self) {
        let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.released.swap(true, Ordering::AcqRel) {
            lease.acquiring_count = lease.acquiring_count.saturating_sub(1);
        }
    }
}

impl Drop for AcquiringGuard<'_> {
    fn drop(&mut self) {
        let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.released.swap(true, Ordering::AcqRel) {
            lease.acquiring_count = lease.acquiring_count.saturating_sub(1);
        }
    }
}

/// Returns `true` if another caller (excluding the owner of `caller_guard_released`)
/// is currently acquiring a lease or already holds an active lease.
fn is_dsp_needed_by_other(
    lease_state: &Arc<Mutex<LeaseState>>,
    caller_guard_released: &Arc<AtomicBool>,
) -> bool {
    let lease = lease_state.lock().unwrap_or_else(|e| e.into_inner());
    let own_guard = usize::from(!caller_guard_released.load(Ordering::Acquire));
    let other_acquirers = lease.acquiring_count.saturating_sub(own_guard);
    other_acquirers > 0 || lease.clients.values().any(|&a| a)
}

struct ShuttingDownGuard<'a> {
    lease_state: &'a Arc<Mutex<LeaseState>>,
    dsp_initialized: &'a Arc<AtomicBool>,
    active: bool,
}

impl Drop for ShuttingDownGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            self.dsp_initialized.store(false, Ordering::Release);
            let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            lease.dsp_shutting_down = false;
        }
    }
}

/// Runs on the owner thread only. Tears down DSP iff there are no active clients,
/// no callers currently acquiring, DSP is initialized, no shutdown is already in
/// flight, and the transport is not hung.
fn shutdown_if_idle_on_owner(
    transport: &dyn DspTransport,
    lease_state: &Arc<Mutex<LeaseState>>,
    dsp_initialized: &Arc<AtomicBool>,
    hung: &Arc<AtomicBool>,
) {
    let should_shutdown = {
        let mut lease = lease_state.lock().unwrap_or_else(|e| e.into_inner());
        let any_active = lease.clients.values().any(|&a| a);
        if !any_active
            && lease.acquiring_count == 0
            && dsp_initialized.load(Ordering::Acquire)
            && !lease.dsp_shutting_down
            && !hung.load(Ordering::Acquire)
        {
            lease.dsp_shutting_down = true;
            true
        } else {
            false
        }
    };
    if should_shutdown {
        let _guard = ShuttingDownGuard {
            lease_state,
            dsp_initialized,
            active: true,
        };
        transport.shutdown_dsp();
    }
}

type OwnerJob = Box<dyn FnOnce(&dyn DspTransport) + Send + 'static>;

enum OwnerMsg {
    Run(OwnerJob),
    ShutdownIfIdle,
    Shutdown,
}

struct GlobalNpuState {
    owner: Option<Weak<NpuOwner>>,
    opening: bool,
}

static GLOBAL_NPU_STATE: Mutex<GlobalNpuState> = Mutex::new(GlobalNpuState {
    owner: None,
    opening: false,
});
static GLOBAL_NPU_CV: Condvar = Condvar::new();
static GLOBAL_TEST_DISABLE_AUTO_DCACHE: AtomicBool = AtomicBool::new(false);

/// Test-only: set whether new and currently live global [`NpuOwner`] sessions disable
/// automatic DSP batch-start/end D-cache maintenance.
pub fn set_global_test_disable_auto_dcache(disable: bool) {
    GLOBAL_TEST_DISABLE_AUTO_DCACHE.store(disable, Ordering::Release);
    let existing = {
        let state = GLOBAL_NPU_STATE.lock().unwrap_or_else(|e| e.into_inner());
        state.owner.as_ref().and_then(Weak::upgrade)
    };
    if let Some(owner) = existing {
        owner.set_test_disable_auto_dcache(disable);
    }
}

struct InflightCallGuard<'a> {
    started: &'a Arc<Mutex<Option<Instant>>>,
}

impl<'a> InflightCallGuard<'a> {
    fn enter(started: &'a Arc<Mutex<Option<Instant>>>) -> Self {
        *started.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        Self { started }
    }
}

impl Drop for InflightCallGuard<'_> {
    fn drop(&mut self) {
        *self.started.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

struct OwnerExitGuard {
    exit: Arc<(Mutex<bool>, Condvar)>,
}

impl Drop for OwnerExitGuard {
    fn drop(&mut self) {
        let (mu, cv) = &*self.exit;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
    }
}

/// Process-local single-thread owner for a [`DspTransport`].
pub struct NpuOwner {
    tx: mpsc::Sender<OwnerMsg>,
    thread: Option<JoinHandle<()>>,
    call_timeout: Duration,
    poisoned: Arc<AtomicBool>,
    transport_hung: Arc<AtomicBool>,
    inflight_call_started: Arc<Mutex<Option<Instant>>>,
    owner_exit: Arc<(Mutex<bool>, Condvar)>,
    dsp_initialized: Arc<AtomicBool>,
    pending_shutdown: Arc<AtomicBool>,
    init_count: Arc<AtomicUsize>,
    consecutive_all_free_busy_jobs: Arc<AtomicU32>,
    test_disable_auto_dcache: Arc<AtomicBool>,
    lease_state: Arc<Mutex<LeaseState>>,
    lifecycle_mu: Mutex<()>,
    is_host_sim: bool,
}

impl NpuOwner {
    /// Spawn a dedicated OS thread that takes exclusive ownership of `transport`.
    pub fn new(transport: Box<dyn DspTransport>, call_timeout: Duration) -> SirenResult<Self> {
        if call_timeout.is_zero() {
            return Err(SirenError::invalid_use(
                "npu: call timeout must be non-zero",
            ));
        }
        let is_host_sim = transport.is_host_sim();
        let (tx, rx) = mpsc::channel::<OwnerMsg>();
        let poisoned = Arc::new(AtomicBool::new(false));
        let transport_hung = Arc::new(AtomicBool::new(false));
        let inflight_call_started = Arc::new(Mutex::new(None));
        let owner_exit = Arc::new((Mutex::new(false), Condvar::new()));
        let dsp_initialized = Arc::new(AtomicBool::new(false));
        let pending_shutdown = Arc::new(AtomicBool::new(false));
        let init_count = Arc::new(AtomicUsize::new(0));
        let consecutive_all_free_busy_jobs = Arc::new(AtomicU32::new(0));
        let lease_state = Arc::new(Mutex::new(LeaseState {
            next_client_id: 1,
            clients: BTreeMap::new(),
            acquiring_count: 0,
            dsp_shutting_down: false,
            ro_slabs: Vec::new(),
        }));
        let thr_hung = Arc::clone(&transport_hung);
        let thr_inflight = Arc::clone(&inflight_call_started);
        let thr_exit = Arc::clone(&owner_exit);
        let thr_init = Arc::clone(&dsp_initialized);
        let thr_lease = Arc::clone(&lease_state);
        let init_disable_dcache = GLOBAL_TEST_DISABLE_AUTO_DCACHE.load(Ordering::Acquire);
        let thr_init_disable_dcache = init_disable_dcache;
        let thread = thread::Builder::new()
            .name("siren-npu-owner".to_string())
            .spawn(move || {
                let _exit_guard = OwnerExitGuard { exit: thr_exit };
                if thr_init_disable_dcache {
                    transport.set_test_disable_auto_dcache(true);
                }
                while let Ok(msg) = rx.recv() {
                    match msg {
                        OwnerMsg::Run(job) => {
                            let _call_guard = InflightCallGuard::enter(&thr_inflight);
                            job(transport.as_ref());
                        }
                        OwnerMsg::ShutdownIfIdle => {
                            let _call_guard = InflightCallGuard::enter(&thr_inflight);
                            shutdown_if_idle_on_owner(
                                transport.as_ref(),
                                &thr_lease,
                                &thr_init,
                                &thr_hung,
                            );
                        }
                        OwnerMsg::Shutdown => {
                            if thr_init.load(Ordering::Acquire) && !thr_hung.load(Ordering::Acquire)
                            {
                                let _call_guard = InflightCallGuard::enter(&thr_inflight);
                                transport.shutdown_dsp();
                                thr_init.store(false, Ordering::Release);
                            }
                            break;
                        }
                    }
                }
            })
            .map_err(|e| {
                SirenError::hardware_failed(format!("npu: failed to spawn owner thread: {e}"))
            })?;

        Ok(Self {
            tx,
            thread: Some(thread),
            call_timeout,
            poisoned,
            transport_hung,
            inflight_call_started,
            owner_exit,
            dsp_initialized,
            pending_shutdown,
            init_count,
            consecutive_all_free_busy_jobs,
            test_disable_auto_dcache: Arc::new(AtomicBool::new(init_disable_dcache)),
            lease_state,
            lifecycle_mu: Mutex::new(()),
            is_host_sim,
        })
    }

    /// Create an owner with [`DEFAULT_NPU_CALL_TIMEOUT`].
    pub fn with_default_timeout(transport: Box<dyn DspTransport>) -> SirenResult<Self> {
        Self::new(transport, DEFAULT_NPU_CALL_TIMEOUT)
    }

    /// Initialize DSP VTCM/HMX/UDMA/workers once for this owner (idempotent).
    pub fn init_dsp_once(&self) -> SirenResult<()> {
        self.init_dsp_once_with_abort(None)
    }

    /// Initialize DSP VTCM/HMX/UDMA/workers once for this owner, honoring an
    /// optional cooperative [`RouteAbortSignal`] while waiting on the owner queue.
    ///
    /// Uses the same per-attempt [`InitAttemptState`] + `OwnerMsg::ShutdownIfIdle`
    /// cleanup protocol as [`ensure_dsp_initialized_locked`](Self::ensure_dsp_initialized_locked)
    /// so an abort firing between the owner-thread check and publishing `dsp_initialized`
    /// cannot leak DSP resources on a retained owner.
    pub fn init_dsp_once_with_abort(
        &self,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
    ) -> SirenResult<()> {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let acq_guard = AcquiringGuard::enter(&self.lease_state);
        let caller_guard_released = acq_guard.released_flag();
        let ro_slabs = {
            let lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            if self.dsp_initialized.load(Ordering::Acquire) && !lease.dsp_shutting_down {
                return Ok(());
            }
            lease.ro_slabs.clone()
        };
        self.check_inflight_hung()?;
        let disable_dcache = self.test_disable_auto_dcache();

        let attempt = Arc::new(Mutex::new(InitAttemptState::Pending));
        let attempt_job = Arc::clone(&attempt);
        let flag = Arc::clone(&self.dsp_initialized);
        let cnt = Arc::clone(&self.init_count);
        let poisoned = Arc::clone(&self.poisoned);
        let hung = Arc::clone(&self.transport_hung);
        let lease_state = Arc::clone(&self.lease_state);
        let job_abort = abort_signal.cloned();
        let (reply_tx, reply_rx) = mpsc::sync_channel::<SirenResult<()>>(1);
        let job: OwnerJob = Box::new(move |t| {
            if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                let _ = reply_tx.send(Err(SirenError::hardware_failed(
                    "npu: route poisoned after timeout/failure",
                )));
                return;
            }
            {
                let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                if *st == InitAttemptState::Abandoned
                    || job_abort.as_ref().is_some_and(|s| s.is_aborted())
                {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    let _ = reply_tx.send(Err(SirenError::cancelled()));
                    return;
                }
            }
            if flag.load(Ordering::Acquire) {
                let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                if *st == InitAttemptState::Abandoned
                    || job_abort.as_ref().is_some_and(|s| s.is_aborted())
                {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    shutdown_if_idle_on_owner(t, &lease_state, &flag, &hung);
                    let _ = reply_tx.send(Err(SirenError::cancelled()));
                    return;
                }
                *st = InitAttemptState::SucceededWaitingCaller;
                drop(st);
                let _ = reply_tx.send(Ok(()));
                return;
            }
            let probe = match t.probe() {
                Ok(p) => p,
                Err(err) => {
                    if matches!(
                        err.status,
                        SirenStatus::HardwareFailed | SirenStatus::Timeout
                    ) {
                        poisoned.store(true, Ordering::Release);
                    }
                    let _ = reply_tx.send(Err(err));
                    return;
                }
            };
            if !t.is_host_sim()
                && probe.vtcm_total_bytes > 0
                && (probe.vtcm_total_bytes as u64) < MIN_VTCM_BYTES
            {
                poisoned.store(true, Ordering::Release);
                let _ = reply_tx.send(Err(SirenError::hardware_failed(format!(
                    "npu: insufficient hardware vtcm_total={} B (< {} B)",
                    probe.vtcm_total_bytes, MIN_VTCM_BYTES
                ))));
                return;
            }
            if !t.is_host_sim() && probe.hmx_compiled == 0 {
                poisoned.store(true, Ordering::Release);
                let _ = reply_tx.send(Err(SirenError::hardware_failed(
                    "npu: DSP skeleton lacks HMX support",
                )));
                return;
            }
            let req = SirenDspInitIn {
                req_threads: 4,
                req_vtcm_bytes: MIN_VTCM_BYTES as u32,
                udma_mode: 1,
                hmx_flags: SIREN_INIT_HMX_ENABLE,
                reserved: [0; 4],
            };
            let check_stop = || -> Option<SirenError> {
                if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                    return Some(SirenError::hardware_failed(
                        "npu: route poisoned after timeout/failure",
                    ));
                }
                let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                if *st == InitAttemptState::Abandoned
                    || job_abort.as_ref().is_some_and(|s| s.is_aborted())
                {
                    *st = InitAttemptState::Abandoned;
                    return Some(SirenError::cancelled());
                }
                None
            };
            let mut out = SirenDspInitOut::default();
            let mut last_busy_err: Option<SirenError> = None;
            for attempt_idx in 0..=20u32 {
                if let Some(err) = check_stop() {
                    let _ = reply_tx.send(Err(err));
                    return;
                }
                match t.init_dsp_once_raw(&req) {
                    Ok(o) => {
                        out = o;
                        last_busy_err = None;
                        if out.status == 1 && attempt_idx < 20 {
                            if let Some(err) = check_stop() {
                                let _ = reply_tx.send(Err(err));
                                return;
                            }
                            thread::sleep(RESUME_RETRY_SLEEP);
                            continue;
                        }
                        break;
                    }
                    Err(err) => {
                        if err.status == SirenStatus::NpuBusy {
                            last_busy_err = Some(err);
                            if attempt_idx < 20 {
                                if let Some(stop_err) = check_stop() {
                                    let _ = reply_tx.send(Err(stop_err));
                                    return;
                                }
                                thread::sleep(RESUME_RETRY_SLEEP);
                                continue;
                            }
                            break;
                        }
                        if matches!(
                            err.status,
                            SirenStatus::HardwareFailed | SirenStatus::Timeout
                        ) {
                            poisoned.store(true, Ordering::Release);
                        }
                        let _ = reply_tx.send(Err(err));
                        return;
                    }
                }
            }
            if let Some(err) = last_busy_err {
                let _ = reply_tx.send(Err(err));
                return;
            }
            if out.status == 1 {
                let _ = reply_tx.send(Err(SirenError::npu_busy(format!(
                    "npu: VTCM/HMX busy status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                    out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                ))));
                return;
            }
            if out.status == -4 && out.hmx_step == 5 && cnt.load(Ordering::Acquire) > 0 {
                let _ = reply_tx.send(Err(SirenError::npu_busy(format!(
                    "npu: HMX power contended status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                    out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                ))));
                return;
            }
            if out.status != 0 {
                poisoned.store(true, Ordering::Release);
                let _ = reply_tx.send(Err(SirenError::hardware_failed(format!(
                    "npu: DSP init failed with status {} (vtcm={} B, hmx_ok={}, hmx_step={}, hmx_rc={})",
                    out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                ))));
                return;
            }
            if !t.is_host_sim() && (out.vtcm_bytes < MIN_VTCM_BYTES as u32 || out.hmx_ok == 0) {
                t.shutdown_dsp();
                if cnt.load(Ordering::Acquire) == 0 && matches!(out.hmx_step, 1 | 5 | 6) {
                    poisoned.store(true, Ordering::Release);
                    let _ = reply_tx.send(Err(SirenError::hardware_failed(format!(
                        "npu: permanent insufficient DSP resources status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                        out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                    ))));
                } else {
                    let _ = reply_tx.send(Err(SirenError::npu_busy(format!(
                        "npu: VTCM/HMX contended status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                        out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                    ))));
                }
                return;
            }
            // Check before registering RO slabs. If another caller is already
            // acquiring, register live RO slabs and publish so it can adopt
            // the live DSP without wasting its wait budget on teardown + re-init.
            {
                let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    t.shutdown_dsp();
                    let _ = reply_tx.send(Err(SirenError::hardware_failed(
                        "npu: route poisoned after timeout/failure",
                    )));
                    return;
                }
                if *st == InitAttemptState::Abandoned
                    || job_abort.as_ref().is_some_and(|s| s.is_aborted())
                {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    let needed = is_dsp_needed_by_other(&lease_state, &caller_guard_released);
                    if !needed {
                        t.shutdown_dsp();
                        let _ = reply_tx.send(Err(SirenError::cancelled()));
                        return;
                    }
                    if !disable_dcache {
                        let live_slabs = lease_state
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .ro_slabs
                            .clone();
                        for (va, size) in live_slabs {
                            if let Err(err) = t.dcache_register_ro_slab(va, size) {
                                t.shutdown_dsp();
                                if matches!(
                                    err.status,
                                    SirenStatus::HardwareFailed | SirenStatus::Timeout
                                ) {
                                    poisoned.store(true, Ordering::Release);
                                }
                                let _ = reply_tx.send(Err(err));
                                return;
                            }
                        }
                    }
                    let still_needed = is_dsp_needed_by_other(&lease_state, &caller_guard_released);
                    if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                        t.shutdown_dsp();
                        let _ = reply_tx.send(Err(SirenError::hardware_failed(
                            "npu: route poisoned after timeout/failure",
                        )));
                        return;
                    }
                    if still_needed {
                        cnt.fetch_add(1, Ordering::AcqRel);
                        flag.store(true, Ordering::Release);
                    } else {
                        t.shutdown_dsp();
                    }
                    let _ = reply_tx.send(Err(SirenError::cancelled()));
                    return;
                }
            }
            if !disable_dcache {
                for (va, size) in ro_slabs {
                    if let Err(err) = t.dcache_register_ro_slab(va, size) {
                        t.shutdown_dsp();
                        if matches!(
                            err.status,
                            SirenStatus::HardwareFailed | SirenStatus::Timeout
                        ) {
                            poisoned.store(true, Ordering::Release);
                        }
                        let _ = reply_tx.send(Err(err));
                        return;
                    }
                }
            }
            // Final check before publishing dsp_initialized = true.
            {
                let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    t.shutdown_dsp();
                    let _ = reply_tx.send(Err(SirenError::hardware_failed(
                        "npu: route poisoned after timeout/failure",
                    )));
                    return;
                }
                if *st == InitAttemptState::Abandoned
                    || job_abort.as_ref().is_some_and(|s| s.is_aborted())
                {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    let needed = is_dsp_needed_by_other(&lease_state, &caller_guard_released);
                    if needed {
                        cnt.fetch_add(1, Ordering::AcqRel);
                        flag.store(true, Ordering::Release);
                    } else {
                        t.shutdown_dsp();
                    }
                    let _ = reply_tx.send(Err(SirenError::cancelled()));
                    return;
                }
                cnt.fetch_add(1, Ordering::AcqRel);
                flag.store(true, Ordering::Release);
                *st = InitAttemptState::SucceededWaitingCaller;
            }
            let _ = reply_tx.send(Ok(()));
        });

        if self.tx.send(OwnerMsg::Run(job)).is_err() {
            self.transport_hung.store(true, Ordering::Release);
            self.poisoned.store(true, Ordering::Release);
            return Err(SirenError::hardware_failed("npu: owner thread exited"));
        }

        let deadline = Instant::now() + self.call_timeout;
        let mut need_idle_shutdown = false;
        let res = loop {
            if let Err(err) = self.check_inflight_hung() {
                let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                *st = InitAttemptState::Abandoned;
                drop(st);
                if was_succeeded {
                    need_idle_shutdown = true;
                }
                break Err(err);
            }
            if abort_signal.is_some_and(|s| s.is_aborted()) {
                let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                *st = InitAttemptState::Abandoned;
                drop(st);
                if was_succeeded {
                    need_idle_shutdown = true;
                }
                break Err(SirenError::cancelled());
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                *st = InitAttemptState::Abandoned;
                drop(st);
                if was_succeeded {
                    need_idle_shutdown = true;
                }
                self.transport_hung.store(true, Ordering::Release);
                self.poisoned.store(true, Ordering::Release);
                break Err(SirenError::timeout(format!(
                    "npu: call exceeded timeout of {} ms",
                    self.call_timeout.as_millis()
                )));
            }
            match reply_rx.recv_timeout(rem.min(ABORT_POLL_INTERVAL)) {
                Ok(r) => break r,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    break Err(SirenError::hardware_failed(
                        "npu: owner thread disconnected during call",
                    ));
                }
            }
        };
        match res {
            Ok(()) => {
                let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                if self.is_poisoned() || self.transport_hung.load(Ordering::Acquire) {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    acq_guard.release();
                    if !self.transport_hung.load(Ordering::Acquire) {
                        let _ = self.tx.send(OwnerMsg::ShutdownIfIdle);
                    }
                    return Err(SirenError::hardware_failed(
                        "npu: route poisoned after timeout/failure",
                    ));
                }
                if abort_signal.is_some_and(|s| s.is_aborted()) {
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    acq_guard.release();
                    if !self.transport_hung.load(Ordering::Acquire) {
                        let _ = self.tx.send(OwnerMsg::ShutdownIfIdle);
                    }
                    return Err(SirenError::cancelled());
                }
                *st = InitAttemptState::Adopted;
                Ok(())
            }
            Err(err) => {
                acq_guard.release();
                if (need_idle_shutdown || self.dsp_initialized.load(Ordering::Acquire))
                    && !self.transport_hung.load(Ordering::Acquire)
                {
                    let _ = self.tx.send(OwnerMsg::ShutdownIfIdle);
                }
                Err(err)
            }
        }
    }

    /// Returns `true` while the DSP session holds VTCM/HMX/power votes.
    pub fn is_dsp_initialized(&self) -> bool {
        self.dsp_initialized.load(Ordering::Acquire)
    }

    /// Returns how many times the DSP session has been initialized (including re-acquires).
    pub fn dsp_init_count(&self) -> usize {
        self.init_count.load(Ordering::Acquire)
    }

    /// Returns the count of consecutive full-wait busy jobs where all VTCM was
    /// reported free on every try (Section 6 Rule 8).
    pub fn consecutive_all_free_busy_jobs(&self) -> u32 {
        self.consecutive_all_free_busy_jobs.load(Ordering::Acquire)
    }

    /// Returns `true` if logical client `id` currently holds an active lease.
    pub fn is_client_active(&self, id: NpuClientId) -> bool {
        self.lease_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clients
            .get(&id.0)
            .copied()
            .unwrap_or(false)
    }

    /// Returns the number of currently active (non-yielded) clients sharing this owner.
    pub fn active_client_count(&self) -> usize {
        self.lease_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clients
            .values()
            .filter(|&&active| active)
            .count()
    }

    /// Registers a read-only weight slab with the DSP D-cache tracker and records it so
    /// re-initializing after a yield automatically re-registers all live slabs.
    pub fn register_ro_slab(&self, va: u64, size: usize) -> SirenResult<()> {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        if self.test_disable_auto_dcache() {
            return Ok(());
        }
        self.submit(move |t| t.dcache_register_ro_slab(va, size).map(|_| ()))?;
        let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        if !lease.ro_slabs.contains(&(va, size)) {
            lease.ro_slabs.push((va, size));
        }
        Ok(())
    }

    /// Removes a read-only weight slab from the re-registration list before its memory drops.
    pub fn unregister_ro_slab(&self, va: u64, size: usize) {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        lease.ro_slabs.retain(|&entry| entry != (va, size));
    }

    /// Returns `true` if the owner thread timed out or disconnected (unsafe to join/shutdown).
    pub fn is_transport_hung(&self) -> bool {
        self.transport_hung.load(Ordering::Acquire)
    }

    /// Waits for any shutdown queued by an earlier short-budget yield timeout to
    /// finish on the owner thread so the next acquire gets its full wait budget.
    pub fn wait_pending_shutdown(&self) -> SirenResult<()> {
        if !self.pending_shutdown.load(Ordering::Acquire) {
            return Ok(());
        }
        if self.is_poisoned() || self.transport_hung.load(Ordering::Acquire) {
            self.pending_shutdown.store(false, Ordering::Release);
            return Err(SirenError::hardware_failed("npu: session poisoned"));
        }
        self.submit(|_| Ok(()))?;
        self.pending_shutdown.store(false, Ordering::Release);
        Ok(())
    }

    fn check_inflight_timeout(&self) -> Option<SirenError> {
        let started = *self
            .inflight_call_started
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some(t0) = started
            && Instant::now().saturating_duration_since(t0) >= self.call_timeout
        {
            self.transport_hung.store(true, Ordering::Release);
            self.poisoned.store(true, Ordering::Release);
            return Some(SirenError::timeout(format!(
                "npu: in-flight call exceeded timeout of {} ms",
                self.call_timeout.as_millis()
            )));
        }
        None
    }

    /// Checks whether the owner is already poisoned or whether the currently running
    /// owner-thread call has exceeded `call_timeout` (marking `transport_hung` and
    /// `poisoned` if so).
    fn check_inflight_hung(&self) -> SirenResult<()> {
        if self.is_poisoned() {
            return Err(SirenError::hardware_failed(
                "npu: route poisoned after timeout/failure",
            ));
        }
        if let Some(err) = self.check_inflight_timeout() {
            return Err(err);
        }
        Ok(())
    }

    /// Bounded shutdown executed even after logical `Backend` errors as long as
    /// the transport thread is not hung. Caller must hold `self.lifecycle_mu`.
    ///
    /// Only a wait reaching the full `self.call_timeout` marks `transport_hung`
    /// and `poisoned`. A shorter `wait_budget` returns `Err(Timeout)` early so
    /// the caller knows the release has NOT completed yet, while leaving the
    /// queued shutdown job running to completion on the owner thread.
    fn shutdown_dsp_if_idle_locked(&self, wait_budget: Duration) -> SirenResult<()> {
        let need_shutdown = {
            let lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            let any_active = lease.clients.values().any(|&a| a);
            !any_active
                && lease.acquiring_count == 0
                && (self.dsp_initialized.load(Ordering::Acquire) || lease.dsp_shutting_down)
        };
        if !need_shutdown {
            return Ok(());
        }
        if self.transport_hung.load(Ordering::Acquire) || self.check_inflight_timeout().is_some() {
            self.dsp_initialized.store(false, Ordering::Release);
            return Ok(());
        }
        let flag = Arc::clone(&self.dsp_initialized);
        let hung = Arc::clone(&self.transport_hung);
        let poisoned = Arc::clone(&self.poisoned);
        let lease_state = Arc::clone(&self.lease_state);
        let (reply_tx, reply_rx) = mpsc::sync_channel::<SirenResult<()>>(1);
        let job: OwnerJob = Box::new(move |transport| {
            shutdown_if_idle_on_owner(transport, &lease_state, &flag, &hung);
            let _ = reply_tx.send(Ok(()));
        });
        if self.tx.send(OwnerMsg::Run(job)).is_err() {
            self.transport_hung.store(true, Ordering::Release);
            self.poisoned.store(true, Ordering::Release);
            self.dsp_initialized.store(false, Ordering::Release);
            return Err(SirenError::hardware_failed("npu: owner thread exited"));
        }
        let now_sent = Instant::now();
        let own_hard_deadline = now_sent + self.call_timeout;
        let wait_deadline = now_sent + wait_budget.min(self.call_timeout);
        loop {
            if self.check_inflight_timeout().is_some() {
                self.pending_shutdown.store(false, Ordering::Release);
                self.dsp_initialized.store(false, Ordering::Release);
                return Err(SirenError::timeout("npu: shutdown_dsp timed out"));
            }
            let now = Instant::now();
            if now >= wait_deadline {
                if wait_deadline >= own_hard_deadline {
                    self.pending_shutdown.store(false, Ordering::Release);
                    self.transport_hung.store(true, Ordering::Release);
                    poisoned.store(true, Ordering::Release);
                    self.dsp_initialized.store(false, Ordering::Release);
                    return Err(SirenError::timeout("npu: shutdown_dsp timed out"));
                }
                self.pending_shutdown.store(true, Ordering::Release);
                return Err(SirenError::timeout("npu: shutdown_dsp still in progress"));
            }
            let rem = wait_deadline.saturating_duration_since(now);
            match reply_rx.recv_timeout(rem.min(ABORT_POLL_INTERVAL)) {
                Ok(res) => {
                    self.pending_shutdown.store(false, Ordering::Release);
                    return res;
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.transport_hung.store(true, Ordering::Release);
                    poisoned.store(true, Ordering::Release);
                    self.dsp_initialized.store(false, Ordering::Release);
                    return Err(SirenError::hardware_failed(
                        "npu: owner thread disconnected during shutdown",
                    ));
                }
            }
        }
    }

    #[inline]
    fn is_cancelled(
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        cancel_check: Option<&CancelCheck>,
    ) -> bool {
        abort_signal.is_some_and(|s| s.is_aborted()) || cancel_check.is_some_and(|c| c())
    }

    /// Runs a job bounded by `deadline` (and `self.call_timeout`), checking both `abort_signal`
    /// and `cancel_check` before queuing, on the owner thread, and while polling for the reply.
    /// Does NOT poison the owner on a bounded deadline timeout smaller than `call_timeout`.
    fn submit_with_deadline<F, R>(
        &self,
        deadline: Instant,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        cancel_check: Option<&CancelCheck>,
        f: F,
    ) -> SirenResult<R>
    where
        F: FnOnce(&dyn DspTransport) -> SirenResult<R> + Send + 'static,
        R: Send + 'static,
    {
        self.check_inflight_hung()?;
        if Self::is_cancelled(abort_signal, cancel_check) {
            return Err(SirenError::cancelled());
        }
        if Instant::now() >= deadline {
            return Err(SirenError::npu_busy("npu: VTCM busy (wait limit exceeded)"));
        }

        let (reply_tx, reply_rx) = mpsc::sync_channel::<SirenResult<R>>(1);
        let poisoned = Arc::clone(&self.poisoned);
        let abandoned = Arc::new(AtomicBool::new(false));
        let job_abandoned = Arc::clone(&abandoned);
        let job_abort = abort_signal.cloned();
        let job_cancel = cancel_check.cloned();
        let job: OwnerJob = Box::new(move |transport| {
            if poisoned.load(Ordering::Acquire) {
                let _ = reply_tx.send(Err(SirenError::hardware_failed(
                    "npu: route poisoned after timeout/failure",
                )));
                return;
            }
            if job_abandoned.load(Ordering::Acquire)
                || Self::is_cancelled(job_abort.as_ref(), job_cancel.as_ref())
            {
                job_abandoned.store(true, Ordering::Release);
                let _ = reply_tx.send(Err(SirenError::cancelled()));
                return;
            }
            let res = f(transport);
            if let Err(ref err) = res
                && matches!(
                    err.status,
                    SirenStatus::HardwareFailed | SirenStatus::Timeout
                )
            {
                poisoned.store(true, Ordering::Release);
            }
            let _ = reply_tx.send(res);
        });

        self.tx.send(OwnerMsg::Run(job)).map_err(|_| {
            self.transport_hung.store(true, Ordering::Release);
            self.poisoned.store(true, Ordering::Release);
            SirenError::hardware_failed("npu: owner thread exited")
        })?;

        let own_hard_deadline = Instant::now() + self.call_timeout;
        let wait_deadline = deadline.min(own_hard_deadline);
        loop {
            if let Err(err) = self.check_inflight_hung() {
                abandoned.store(true, Ordering::Release);
                return Err(err);
            }
            if Self::is_cancelled(abort_signal, cancel_check) {
                abandoned.store(true, Ordering::Release);
                return Err(SirenError::cancelled());
            }
            let now = Instant::now();
            if now >= wait_deadline {
                abandoned.store(true, Ordering::Release);
                self.check_inflight_hung()?;
                if wait_deadline >= own_hard_deadline {
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    return Err(SirenError::timeout(format!(
                        "npu: call exceeded timeout of {} ms",
                        self.call_timeout.as_millis()
                    )));
                }
                return Err(SirenError::npu_busy("npu: VTCM busy (wait limit exceeded)"));
            }
            let remaining = wait_deadline.saturating_duration_since(now);
            match reply_rx.recv_timeout(remaining.min(ABORT_POLL_INTERVAL)) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    abandoned.store(true, Ordering::Release);
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    return Err(SirenError::hardware_failed(
                        "npu: owner thread disconnected during call",
                    ));
                }
            }
        }
    }

    /// Must be called with `self.lifecycle_mu` held and an `AcquiringGuard` active.
    #[allow(clippy::too_many_arguments)]
    fn ensure_dsp_initialized_locked(
        &self,
        max_wait: Duration,
        full_wait_limit: Duration,
        allow_rule8_increment: bool,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        cancel_check: Option<&CancelCheck>,
        on_waiting: Option<&HardwareWaitHook>,
        caller_guard_released: &Arc<AtomicBool>,
        need_idle_shutdown: &mut bool,
    ) -> SirenResult<()> {
        {
            let lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            if self.dsp_initialized.load(Ordering::Acquire) && !lease.dsp_shutting_down {
                self.consecutive_all_free_busy_jobs
                    .store(0, Ordering::Release);
                return Ok(());
            }
        }
        self.check_inflight_hung()?;
        // Start wall-clock deadline at function entry, BEFORE probe RPC.
        let mut is_quick_probe = max_wait <= QUICK_NPU_PROBE_WAIT && !max_wait.is_zero();
        let can_promote_quick_probe =
            allow_rule8_increment && full_wait_limit > QUICK_NPU_PROBE_WAIT;
        let now_entry = Instant::now();
        let mut deadline = now_entry + max_wait;
        let quick_deadline = now_entry + QUICK_NPU_PROBE_DEADLINE.min(self.call_timeout);
        let probe_deadline = if is_quick_probe || max_wait.is_zero() {
            quick_deadline
        } else {
            deadline
        };

        let ro_slabs = self
            .lease_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .ro_slabs
            .clone();
        let disable_dcache = self.test_disable_auto_dcache();
        let (req, initial_probe) =
            self.submit_with_deadline(probe_deadline, abort_signal, cancel_check, move |t| {
                let probe = t.probe()?;
                if !t.is_host_sim()
                    && probe.vtcm_total_bytes > 0
                    && (probe.vtcm_total_bytes as u64) < MIN_VTCM_BYTES
                {
                    return Err(SirenError::hardware_failed(format!(
                        "npu: insufficient hardware vtcm_total={} B (< {} B)",
                        probe.vtcm_total_bytes, MIN_VTCM_BYTES
                    )));
                }
                if !t.is_host_sim() && probe.hmx_compiled == 0 {
                    return Err(SirenError::hardware_failed(
                        "npu: DSP skeleton lacks HMX support",
                    ));
                }
                Ok((
                    SirenDspInitIn {
                        req_threads: 4,
                        req_vtcm_bytes: MIN_VTCM_BYTES as u32,
                        udma_mode: 1,
                        hmx_flags: SIREN_INIT_HMX_ENABLE,
                        reserved: [0; 4],
                    },
                    probe,
                ))
            })?;

        let mut any_saw_vtcm_total_gt_zero = initial_probe.vtcm_total_bytes > 0;
        let initial_proven_contention = initial_probe.vtcm_total_bytes > 0
            && initial_probe.vtcm_avail_bytes < initial_probe.vtcm_total_bytes;
        let initial_all_free = initial_probe.vtcm_total_bytes > 0
            && initial_probe.vtcm_avail_bytes >= initial_probe.vtcm_total_bytes;
        let mut any_proven_contention = initial_proven_contention;
        if initial_proven_contention {
            self.consecutive_all_free_busy_jobs
                .store(0, Ordering::Release);
        } else if can_promote_quick_probe
            && is_quick_probe
            && initial_all_free
            && self.consecutive_all_free_busy_jobs.load(Ordering::Acquire) > 0
        {
            // Draft 6 Section 6 Rule 8: after an all-free busy job, promote a quick
            // probe to the full wait limit when memory still looks completely free so
            // a truly broken phone reaches job 3 instead of looping quick probes forever.
            is_quick_probe = false;
            deadline = now_entry + full_wait_limit;
        }

        enum InitRpcOutcome {
            Acquired,
            Busy {
                diag: String,
                saw_total_gt_zero: bool,
                proven_contention: bool,
            },
        }

        let format_busy = |base: &str, diag: Option<&str>| -> SirenError {
            match diag {
                Some(d) if !d.is_empty() => SirenError::npu_busy(format!("{base} ({d})")),
                _ => SirenError::npu_busy(base),
            }
        };

        let finish_full_wait_busy = |saw_total_gt_zero: bool,
                                     proven_contention: bool,
                                     base: &str,
                                     diag: Option<&str>|
         -> SirenResult<()> {
            if proven_contention {
                self.consecutive_all_free_busy_jobs
                    .store(0, Ordering::Release);
            } else if allow_rule8_increment && saw_total_gt_zero {
                let jobs = self
                    .consecutive_all_free_busy_jobs
                    .fetch_add(1, Ordering::AcqRel)
                    .saturating_add(1);
                if jobs >= ALL_FREE_BUSY_BROKEN_JOBS {
                    self.poisoned.store(true, Ordering::Release);
                    let msg = match diag {
                        Some(d) if !d.is_empty() => format!(
                            "npu: all VTCM reported free across {jobs} full-wait jobs without acquiring hardware ({d})"
                        ),
                        _ => format!(
                            "npu: all VTCM reported free across {jobs} full-wait jobs without acquiring hardware"
                        ),
                    };
                    return Err(SirenError::hardware_failed(msg));
                }
            }
            Err(format_busy(base, diag))
        };

        let mut attempts: usize = 0;
        let mut last_busy_diag: Option<String> = None;
        let mut fired_waiting_hook = false;
        loop {
            if Self::is_cancelled(abort_signal, cancel_check) {
                return Err(SirenError::cancelled());
            }
            {
                let lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
                if self.dsp_initialized.load(Ordering::Acquire) && !lease.dsp_shutting_down {
                    self.consecutive_all_free_busy_jobs
                        .store(0, Ordering::Release);
                    return Ok(());
                }
            }
            self.check_inflight_hung()?;
            // Check deadline BEFORE launching each subsequent init_dsp_once_raw attempt.
            // Always allow attempt #1 (unless a quick probe already exhausted its short cap).
            let now = Instant::now();
            if is_quick_probe && now >= quick_deadline {
                return Err(format_busy(
                    "npu: VTCM busy (quick probe timed out)",
                    last_busy_diag.as_deref(),
                ));
            }
            if attempts > 0 && now >= deadline {
                return finish_full_wait_busy(
                    any_saw_vtcm_total_gt_zero,
                    any_proven_contention,
                    "npu: VTCM busy (held by another client)",
                    last_busy_diag.as_deref(),
                );
            }
            attempts = attempts.saturating_add(1);
            let is_retry = attempts > 1;

            let attempt = Arc::new(Mutex::new(InitAttemptState::Pending));
            let attempt_job = Arc::clone(&attempt);
            let flag = Arc::clone(&self.dsp_initialized);
            let cnt = Arc::clone(&self.init_count);
            let poisoned = Arc::clone(&self.poisoned);
            let hung = Arc::clone(&self.transport_hung);
            let lease_state = Arc::clone(&self.lease_state);
            let job_caller_released = Arc::clone(caller_guard_released);
            let slabs_for_job = ro_slabs.clone();
            let job_abort = abort_signal.cloned();
            let job_cancel = cancel_check.cloned();
            let (reply_tx, reply_rx) = mpsc::sync_channel::<SirenResult<InitRpcOutcome>>(1);
            let job: OwnerJob = Box::new(move |t| {
                if poisoned.load(Ordering::Acquire) {
                    let _ = reply_tx.send(Err(SirenError::hardware_failed(
                        "npu: route poisoned after timeout/failure",
                    )));
                    return;
                }
                {
                    let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                    if *st == InitAttemptState::Abandoned
                        || Self::is_cancelled(job_abort.as_ref(), job_cancel.as_ref())
                    {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        let _ = reply_tx.send(Err(SirenError::cancelled()));
                        return;
                    }
                }
                if flag.load(Ordering::Acquire) {
                    let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                    if *st == InitAttemptState::Abandoned
                        || Self::is_cancelled(job_abort.as_ref(), job_cancel.as_ref())
                    {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        shutdown_if_idle_on_owner(t, &lease_state, &flag, &hung);
                        let _ = reply_tx.send(Err(SirenError::cancelled()));
                        return;
                    }
                    *st = InitAttemptState::SucceededWaitingCaller;
                    drop(st);
                    let _ = reply_tx.send(Ok(InitRpcOutcome::Acquired));
                    return;
                }
                let mut pre_saw_total = false;
                let mut pre_contention = false;
                if is_retry && let Ok(p) = t.probe() {
                    pre_saw_total = p.vtcm_total_bytes > 0;
                    pre_contention =
                        p.vtcm_total_bytes > 0 && p.vtcm_avail_bytes < p.vtcm_total_bytes;
                }
                let probe_busy = |t: &dyn DspTransport, diag: String| -> InitRpcOutcome {
                    let mut saw_total_gt_zero = pre_saw_total;
                    let mut proven_contention = pre_contention;
                    if let Ok(p) = t.probe() {
                        if p.vtcm_total_bytes > 0 {
                            saw_total_gt_zero = true;
                        }
                        if p.vtcm_total_bytes > 0 && p.vtcm_avail_bytes < p.vtcm_total_bytes {
                            proven_contention = true;
                        }
                    }
                    InitRpcOutcome::Busy {
                        diag,
                        saw_total_gt_zero,
                        proven_contention,
                    }
                };
                let out = match t.init_dsp_once_raw(&req) {
                    Ok(o) => o,
                    Err(err) => {
                        if err.status == SirenStatus::NpuBusy {
                            let _ = reply_tx.send(Ok(probe_busy(t, err.message)));
                            return;
                        }
                        if matches!(
                            err.status,
                            SirenStatus::HardwareFailed | SirenStatus::Timeout
                        ) {
                            poisoned.store(true, Ordering::Release);
                        }
                        let _ = reply_tx.send(Err(err));
                        return;
                    }
                };
                if out.status == 1 {
                    // VTCM/HMX busy: return NpuBusy without poisoning.
                    let _ = reply_tx.send(Ok(probe_busy(
                        t,
                        format!(
                            "status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                            out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                        ),
                    )));
                    return;
                }
                if out.status == -4 && out.hmx_step == 5 && cnt.load(Ordering::Acquire) > 0 {
                    // Transient HMX power denial after prior healthy init: retry without poisoning.
                    let _ = reply_tx.send(Ok(probe_busy(
                        t,
                        format!(
                            "status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                            out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                        ),
                    )));
                    return;
                }
                if out.status != 0 {
                    poisoned.store(true, Ordering::Release);
                    let _ = reply_tx.send(Err(SirenError::hardware_failed(format!(
                        "npu: DSP init failed with status {} (vtcm={} B, hmx_ok={}, hmx_step={}, hmx_rc={})",
                        out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                    ))));
                    return;
                }
                if !t.is_host_sim() && (out.vtcm_bytes < MIN_VTCM_BYTES as u32 || out.hmx_ok == 0) {
                    t.shutdown_dsp();
                    if cnt.load(Ordering::Acquire) == 0 && matches!(out.hmx_step, 1 | 5 | 6) {
                        poisoned.store(true, Ordering::Release);
                        let _ = reply_tx.send(Err(SirenError::hardware_failed(format!(
                            "npu: permanent insufficient DSP resources status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                            out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                        ))));
                        return;
                    }
                    // Transient partial VTCM or missing HMX during contention: retry without poisoning.
                    let _ = reply_tx.send(Ok(probe_busy(
                        t,
                        format!(
                            "status={} vtcm={} hmx_ok={} hmx_step={} hmx_rc={}",
                            out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                        ),
                    )));
                    return;
                }
                // Check before registering RO slabs. If another caller is already
                // acquiring, register live RO slabs and publish so it can adopt
                // the live DSP without wasting its wait budget on teardown + re-init.
                {
                    let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                    if *st == InitAttemptState::Abandoned
                        || Self::is_cancelled(job_abort.as_ref(), job_cancel.as_ref())
                    {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        let needed = is_dsp_needed_by_other(&lease_state, &job_caller_released);
                        if !needed {
                            t.shutdown_dsp();
                            let _ = reply_tx.send(Err(SirenError::cancelled()));
                            return;
                        }
                        if !disable_dcache {
                            let live_slabs = lease_state
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .ro_slabs
                                .clone();
                            for (va, size) in live_slabs {
                                if let Err(err) = t.dcache_register_ro_slab(va, size) {
                                    t.shutdown_dsp();
                                    if matches!(
                                        err.status,
                                        SirenStatus::HardwareFailed | SirenStatus::Timeout
                                    ) {
                                        poisoned.store(true, Ordering::Release);
                                    }
                                    let _ = reply_tx.send(Err(err));
                                    return;
                                }
                            }
                        }
                        let still_needed =
                            is_dsp_needed_by_other(&lease_state, &job_caller_released);
                        if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                            t.shutdown_dsp();
                            let _ = reply_tx.send(Err(SirenError::hardware_failed(
                                "npu: route poisoned after timeout/failure",
                            )));
                            return;
                        }
                        if still_needed {
                            cnt.fetch_add(1, Ordering::AcqRel);
                            flag.store(true, Ordering::Release);
                        } else {
                            t.shutdown_dsp();
                        }
                        let _ = reply_tx.send(Err(SirenError::cancelled()));
                        return;
                    }
                }
                if !disable_dcache {
                    for (va, size) in slabs_for_job {
                        if let Err(err) = t.dcache_register_ro_slab(va, size) {
                            t.shutdown_dsp();
                            if matches!(
                                err.status,
                                SirenStatus::HardwareFailed | SirenStatus::Timeout
                            ) {
                                poisoned.store(true, Ordering::Release);
                            }
                            let _ = reply_tx.send(Err(err));
                            return;
                        }
                    }
                }
                // Final check before publishing dsp_initialized = true.
                {
                    let mut st = attempt_job.lock().unwrap_or_else(|e| e.into_inner());
                    if poisoned.load(Ordering::Acquire) || hung.load(Ordering::Acquire) {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        t.shutdown_dsp();
                        let _ = reply_tx.send(Err(SirenError::hardware_failed(
                            "npu: route poisoned after timeout/failure",
                        )));
                        return;
                    }
                    if *st == InitAttemptState::Abandoned
                        || Self::is_cancelled(job_abort.as_ref(), job_cancel.as_ref())
                    {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        let needed = is_dsp_needed_by_other(&lease_state, &job_caller_released);
                        if needed {
                            cnt.fetch_add(1, Ordering::AcqRel);
                            flag.store(true, Ordering::Release);
                        } else {
                            t.shutdown_dsp();
                        }
                        let _ = reply_tx.send(Err(SirenError::cancelled()));
                        return;
                    }
                    cnt.fetch_add(1, Ordering::AcqRel);
                    flag.store(true, Ordering::Release);
                    *st = InitAttemptState::SucceededWaitingCaller;
                }
                let _ = reply_tx.send(Ok(InitRpcOutcome::Acquired));
            });

            self.tx.send(OwnerMsg::Run(job)).map_err(|_| {
                self.transport_hung.store(true, Ordering::Release);
                self.poisoned.store(true, Ordering::Release);
                SirenError::hardware_failed("npu: owner thread exited")
            })?;

            let own_hard_deadline = Instant::now() + self.call_timeout;
            let wait_deadline = if attempts == 1 && (is_quick_probe || max_wait.is_zero()) {
                quick_deadline.min(own_hard_deadline)
            } else {
                deadline.min(own_hard_deadline)
            };
            let res = loop {
                if let Err(err) = self.check_inflight_hung() {
                    let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                    let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    if was_succeeded {
                        *need_idle_shutdown = true;
                    }
                    return Err(err);
                }
                if Self::is_cancelled(abort_signal, cancel_check) {
                    let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                    let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    if was_succeeded {
                        *need_idle_shutdown = true;
                    }
                    return Err(SirenError::cancelled());
                }
                let cur = Instant::now();
                if cur >= wait_deadline {
                    let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                    let was_succeeded = *st == InitAttemptState::SucceededWaitingCaller;
                    *st = InitAttemptState::Abandoned;
                    drop(st);
                    if was_succeeded {
                        *need_idle_shutdown = true;
                    }
                    self.check_inflight_hung()?;
                    if wait_deadline >= own_hard_deadline {
                        self.transport_hung.store(true, Ordering::Release);
                        self.poisoned.store(true, Ordering::Release);
                        return Err(SirenError::timeout(format!(
                            "npu: call exceeded timeout of {} ms",
                            self.call_timeout.as_millis()
                        )));
                    }
                    let msg = if is_quick_probe {
                        "npu: VTCM busy (quick probe timed out)"
                    } else {
                        "npu: VTCM busy (held by another client)"
                    };
                    return Err(format_busy(msg, last_busy_diag.as_deref()));
                }
                let remaining = wait_deadline.saturating_duration_since(cur);
                match reply_rx.recv_timeout(remaining.min(ABORT_POLL_INTERVAL)) {
                    Ok(r) => break r,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        self.transport_hung.store(true, Ordering::Release);
                        self.poisoned.store(true, Ordering::Release);
                        return Err(SirenError::hardware_failed(
                            "npu: owner thread disconnected during call",
                        ));
                    }
                }
            };
            let acquired = match res {
                Ok(InitRpcOutcome::Acquired) => {
                    let mut st = attempt.lock().unwrap_or_else(|e| e.into_inner());
                    if Self::is_cancelled(abort_signal, cancel_check) {
                        *st = InitAttemptState::Abandoned;
                        drop(st);
                        *need_idle_shutdown = true;
                        return Err(SirenError::cancelled());
                    }
                    *st = InitAttemptState::Adopted;
                    true
                }
                Ok(InitRpcOutcome::Busy {
                    diag,
                    saw_total_gt_zero,
                    proven_contention,
                }) => {
                    last_busy_diag = Some(diag);
                    if saw_total_gt_zero {
                        any_saw_vtcm_total_gt_zero = true;
                    }
                    if proven_contention {
                        any_proven_contention = true;
                        self.consecutive_all_free_busy_jobs
                            .store(0, Ordering::Release);
                    }
                    false
                }
                Err(err) => return Err(err),
            };
            if acquired {
                self.consecutive_all_free_busy_jobs
                    .store(0, Ordering::Release);
                return Ok(());
            }
            if is_quick_probe {
                return Err(format_busy(
                    "npu: VTCM busy (held by another client)",
                    last_busy_diag.as_deref(),
                ));
            }
            if Instant::now() >= deadline {
                return finish_full_wait_busy(
                    any_saw_vtcm_total_gt_zero,
                    any_proven_contention,
                    "npu: VTCM busy (held by another client)",
                    last_busy_diag.as_deref(),
                );
            }
            if !fired_waiting_hook {
                if let Some(hook) = on_waiting {
                    hook.call();
                }
                fired_waiting_hook = true;
            }
            let sleep_until = (Instant::now() + RESUME_RETRY_SLEEP).min(deadline);
            loop {
                if Self::is_cancelled(abort_signal, cancel_check) {
                    return Err(SirenError::cancelled());
                }
                let cur = Instant::now();
                if cur >= deadline {
                    return finish_full_wait_busy(
                        any_saw_vtcm_total_gt_zero,
                        any_proven_contention,
                        "npu: VTCM busy (held by another client)",
                        last_busy_diag.as_deref(),
                    );
                }
                if cur >= sleep_until {
                    break;
                }
                thread::sleep(
                    sleep_until
                        .saturating_duration_since(cur)
                        .min(ABORT_POLL_INTERVAL),
                );
            }
        }
    }

    /// Acquires a logical active client lease on this owner, initializing the DSP if needed.
    ///
    /// A VTCM-busy timeout returns `Err(SirenStatus::NpuBusy)` without poisoning this owner.
    pub fn acquire_client(
        &self,
        max_wait: Duration,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
    ) -> SirenResult<NpuClientId> {
        self.acquire_client_with_hook(max_wait, max_wait, true, abort_signal, None)
    }

    /// Acquires a logical active client lease on this owner, invoking `on_waiting` once if
    /// contention forces a busy-wait retry loop.
    pub fn acquire_client_with_hook(
        &self,
        max_wait: Duration,
        full_wait_limit: Duration,
        allow_rule8_increment: bool,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        on_waiting: Option<&HardwareWaitHook>,
    ) -> SirenResult<NpuClientId> {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.check_inflight_hung()?;
        let acq_guard = AcquiringGuard::enter(&self.lease_state);
        let caller_guard_released = acq_guard.released_flag();
        let mut need_idle_shutdown = false;
        if let Err(err) = self.ensure_dsp_initialized_locked(
            max_wait,
            full_wait_limit,
            allow_rule8_increment,
            abort_signal,
            None,
            on_waiting,
            &caller_guard_released,
            &mut need_idle_shutdown,
        ) {
            acq_guard.release();
            if (need_idle_shutdown || self.dsp_initialized.load(Ordering::Acquire))
                && !self.transport_hung.load(Ordering::Acquire)
            {
                let _ = self.tx.send(OwnerMsg::ShutdownIfIdle);
            }
            return Err(err);
        }
        let id = {
            let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            let id = lease.next_client_id;
            lease.next_client_id = lease.next_client_id.saturating_add(1);
            lease.clients.insert(id, true);
            id
        };
        Ok(NpuClientId(id))
    }

    /// Releases `id`'s active lease. When no active clients remain, synchronously shuts down
    /// the DSP session on the owner thread to free VTCM/HMX/power votes while keeping DDR
    /// slabs mapped and the FastRPC handle open.
    pub fn release_active_lease(&self, id: NpuClientId) -> SirenResult<()> {
        self.yield_client(id)
    }

    /// Releases `id`'s active lease, waiting at most `max_wait` (capped at `call_timeout`).
    /// If `max_wait < call_timeout` expires before shutdown finishes, returns `Err(Timeout)`
    /// without poisoning while leaving the queued shutdown running on the owner thread.
    pub fn release_active_lease_with_timeout(
        &self,
        id: NpuClientId,
        max_wait: Duration,
    ) -> SirenResult<()> {
        self.yield_client_with_timeout(id, max_wait)
    }

    /// Acquires (or re-acquires) an active lease for `id`, lazily re-initializing the DSP and
    /// re-registering all live RO weight slabs if needed. Bounded by `max_wait`; does not
    /// poison this owner on VTCM busy (`status == 1`).
    pub fn acquire_active_lease(
        &self,
        id: NpuClientId,
        max_wait: Duration,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
    ) -> SirenResult<()> {
        self.acquire_active_lease_with_cancel(id, max_wait, abort_signal, None)
    }

    /// Same as [`acquire_active_lease`](Self::acquire_active_lease), plus an optional per-job
    /// cancellation predicate checked alongside `abort_signal`.
    pub fn acquire_active_lease_with_cancel(
        &self,
        id: NpuClientId,
        max_wait: Duration,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        cancel_check: Option<&CancelCheck>,
    ) -> SirenResult<()> {
        self.acquire_active_lease_with_cancel_and_hook(
            id,
            max_wait,
            max_wait,
            true,
            abort_signal,
            cancel_check,
            None,
        )
    }

    /// Same as [`acquire_active_lease_with_cancel`](Self::acquire_active_lease_with_cancel),
    /// plus an optional callback invoked once when contention forces a busy-wait retry loop.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_active_lease_with_cancel_and_hook(
        &self,
        id: NpuClientId,
        max_wait: Duration,
        full_wait_limit: Duration,
        allow_rule8_increment: bool,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        cancel_check: Option<&CancelCheck>,
        on_waiting: Option<&HardwareWaitHook>,
    ) -> SirenResult<()> {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.check_inflight_hung()?;
        let acq_guard = AcquiringGuard::enter(&self.lease_state);
        let caller_guard_released = acq_guard.released_flag();
        let can_reuse = {
            let lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            let already_active = lease.clients.get(&id.0).copied().unwrap_or(false);
            already_active
                && self.dsp_initialized.load(Ordering::Acquire)
                && !lease.dsp_shutting_down
        };
        if can_reuse {
            return Ok(());
        }
        let mut need_idle_shutdown = false;
        if let Err(err) = self.ensure_dsp_initialized_locked(
            max_wait,
            full_wait_limit,
            allow_rule8_increment,
            abort_signal,
            cancel_check,
            on_waiting,
            &caller_guard_released,
            &mut need_idle_shutdown,
        ) {
            acq_guard.release();
            if (need_idle_shutdown || self.dsp_initialized.load(Ordering::Acquire))
                && !self.transport_hung.load(Ordering::Acquire)
            {
                let _ = self.tx.send(OwnerMsg::ShutdownIfIdle);
            }
            return Err(err);
        }
        let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
        lease.clients.insert(id.0, true);
        Ok(())
    }

    /// Marks `id` yielded/inactive. When no active clients remain (including cleaning up any
    /// orphaned DSP init), synchronously shuts down the DSP session on the owner thread.
    pub fn yield_client(&self, id: NpuClientId) -> SirenResult<()> {
        let wait_budget = if self.is_poisoned() {
            BEST_EFFORT_SHUTDOWN_TIMEOUT
        } else {
            self.call_timeout
        };
        self.yield_client_with_timeout(id, wait_budget)
    }

    /// Marks `id` yielded/inactive, waiting at most `max_wait` (capped at `call_timeout`)
    /// for any triggered DSP shutdown. A wait shorter than `call_timeout` returns
    /// `Err(Timeout)` without poisoning while the queued shutdown still runs to completion.
    pub fn yield_client_with_timeout(
        &self,
        id: NpuClientId,
        max_wait: Duration,
    ) -> SirenResult<()> {
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = lease.clients.get_mut(&id.0) {
                *active = false;
            }
        }
        self.shutdown_dsp_if_idle_locked(max_wait)
    }

    /// Resumes `id`, re-initializing the DSP (and re-registering all live RO weight slabs)
    /// if the DSP was yielded. Bounded by `max_wait`; does not poison on VTCM busy.
    pub fn resume_client(
        &self,
        id: NpuClientId,
        max_wait: Duration,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
    ) -> SirenResult<()> {
        self.acquire_active_lease_with_cancel(id, max_wait, abort_signal, None)
    }

    /// Unregisters `id` on runner drop. If no active clients remain, synchronously shuts down
    /// the DSP session to release VTCM/HMX/power votes immediately (best-effort even after
    /// logical `Backend` errors unless the transport thread is hung).
    pub fn unregister_client(&self, id: NpuClientId) {
        let wait_budget = if self.is_poisoned() {
            BEST_EFFORT_SHUTDOWN_TIMEOUT
        } else {
            self.call_timeout
        };
        let _lifecycle = self.lifecycle_mu.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut lease = self.lease_state.lock().unwrap_or_else(|e| e.into_inner());
            lease.clients.remove(&id.0);
        }
        let _ = self.shutdown_dsp_if_idle_locked(wait_budget);
    }

    /// Allocate a shared DDR slab using the owner's preferred cached mapping mode,
    /// falling back to `RemoteMemMapCached4096` if `FastrpcMmapFdDelayed` is unavailable.
    pub fn alloc_slab(&self, bytes: usize) -> SirenResult<Box<dyn DspSlab>> {
        let preferred = self.default_slab_map_mode();
        self.submit(move |t| match t.alloc_slab_with_mode(bytes, preferred) {
            Ok(slab) => Ok(slab),
            Err(_) if preferred != SlabMapMode::RemoteMemMapCached4096 => {
                t.alloc_slab_with_mode(bytes, SlabMapMode::RemoteMemMapCached4096)
            }
            Err(e) => Err(e),
        })
    }

    /// Returns true if the owned transport is the PC host simulator.
    pub fn is_host_sim(&self) -> bool {
        self.is_host_sim
    }

    /// Test-only: disable automatic batch-start/end D-cache maintenance to emulate pre-fix `31c7c5d`.
    pub fn set_test_disable_auto_dcache(&self, disable: bool) {
        self.test_disable_auto_dcache
            .store(disable, Ordering::Release);
        if !self.is_poisoned() {
            let _ = self.submit(move |t| {
                t.set_test_disable_auto_dcache(disable);
                Ok(())
            });
        }
    }

    /// Returns whether automatic D-cache maintenance is disabled for testing.
    pub fn test_disable_auto_dcache(&self) -> bool {
        self.test_disable_auto_dcache.load(Ordering::Acquire)
    }

    /// Collect recorded HostSim cache coherency violations (empty on FastRPC).
    pub fn coherency_violations(&self) -> SirenResult<Vec<String>> {
        self.submit(|t| Ok(t.coherency_violations()))
    }

    /// Clear recorded HostSim cache coherency violations (no-op on FastRPC).
    pub fn clear_coherency_violations(&self) -> SirenResult<()> {
        self.submit(|t| {
            t.clear_coherency_violations();
            Ok(())
        })
    }

    /// Reset HostSim simulated DSP cache state and violations (no-op on FastRPC).
    pub fn reset_sim_cache(&self) -> SirenResult<()> {
        self.submit(|t| {
            t.reset_sim_cache();
            Ok(())
        })
    }

    /// Return `(live_slab_count, live_slab_bytes)` currently mapped on the owned transport.
    pub fn live_slab_stats(&self) -> SirenResult<(usize, usize)> {
        self.submit(|t| Ok(t.live_slab_stats()))
    }

    /// Preferred slab mapping strategy for the owned transport.
    pub fn default_slab_map_mode(&self) -> SlabMapMode {
        if self.is_host_sim {
            SlabMapMode::RemoteMemMapCached4096
        } else {
            SlabMapMode::FastrpcMmapFdDelayed
        }
    }

    /// Returns true once a call has timed out or encountered a fatal transport failure.
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    /// Explicitly mark the NPU route as poisoned so subsequent calls fail fast.
    pub fn mark_failed(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Execute `f` synchronously on the dedicated NPU owner thread.
    ///
    /// Wait time is bounded by `call_timeout`. If `call_timeout` expires, the owner is
    /// marked poisoned and `Err(SirenError::timeout(..))` is returned immediately; all
    /// subsequent calls fail fast with `SirenStatus::HardwareFailed`.
    ///
    /// If `f` returns `SirenStatus::HardwareFailed` or `SirenStatus::Timeout`, the owner is also
    /// marked poisoned.
    pub fn submit<F, R>(&self, f: F) -> SirenResult<R>
    where
        F: FnOnce(&dyn DspTransport) -> SirenResult<R> + Send + 'static,
        R: Send + 'static,
    {
        self.submit_with_abort(None, f)
    }

    /// Execute `f` synchronously on the dedicated NPU owner thread, returning
    /// `Err(SirenError::cancelled())` promptly without poisoning the shared owner
    /// if `abort_signal` triggers while waiting on the owner queue.
    pub fn submit_with_abort<F, R>(
        &self,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        f: F,
    ) -> SirenResult<R>
    where
        F: FnOnce(&dyn DspTransport) -> SirenResult<R> + Send + 'static,
        R: Send + 'static,
    {
        self.submit_raw_with_abort(abort_signal, false, f)
    }

    /// Execute a DSP compute job on the dedicated NPU owner thread only if the DSP is
    /// currently initialized. If yielded/uninitialized, returns `Err(SirenStatus::HardwareFailed)`
    /// without poisoning this owner so a racing prefetch can never touch null VTCM.
    pub fn submit_dsp_with_abort<F, R>(
        &self,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        f: F,
    ) -> SirenResult<R>
    where
        F: FnOnce(&dyn DspTransport) -> SirenResult<R> + Send + 'static,
        R: Send + 'static,
    {
        self.submit_raw_with_abort(abort_signal, true, f)
    }

    fn submit_raw_with_abort<F, R>(
        &self,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        require_dsp_init: bool,
        f: F,
    ) -> SirenResult<R>
    where
        F: FnOnce(&dyn DspTransport) -> SirenResult<R> + Send + 'static,
        R: Send + 'static,
    {
        self.check_inflight_hung()?;
        if abort_signal.is_some_and(|s| s.is_aborted()) {
            return Err(SirenError::cancelled());
        }

        let (reply_tx, reply_rx) = mpsc::sync_channel::<SirenResult<R>>(1);
        let poisoned = Arc::clone(&self.poisoned);
        let dsp_initialized = Arc::clone(&self.dsp_initialized);
        let job_abort = abort_signal.cloned();
        let job: OwnerJob = Box::new(move |transport| {
            // Skip queued work if a previous call already poisoned this route.
            if poisoned.load(Ordering::Acquire) {
                let _ = reply_tx.send(Err(SirenError::hardware_failed(
                    "npu: route poisoned after timeout/failure",
                )));
                return;
            }
            // Skip queued work if the caller aborted before this job started.
            if job_abort.as_ref().is_some_and(|s| s.is_aborted()) {
                let _ = reply_tx.send(Err(SirenError::cancelled()));
                return;
            }
            // Refuse DSP compute calls when yielded/uninitialized without poisoning.
            if require_dsp_init && !dsp_initialized.load(Ordering::Acquire) {
                let _ = reply_tx.send(Err(SirenError::hardware_failed(
                    "npu: DSP yielded / not initialized",
                )));
                return;
            }
            let res = f(transport);
            if let Err(ref err) = res
                && matches!(
                    err.status,
                    SirenStatus::HardwareFailed | SirenStatus::Timeout
                )
            {
                poisoned.store(true, Ordering::Release);
            }
            let _ = reply_tx.send(res);
        });

        self.tx.send(OwnerMsg::Run(job)).map_err(|_| {
            self.transport_hung.store(true, Ordering::Release);
            self.poisoned.store(true, Ordering::Release);
            SirenError::hardware_failed("npu: owner thread exited")
        })?;

        let deadline = Instant::now() + self.call_timeout;
        loop {
            self.check_inflight_hung()?;
            if abort_signal.is_some_and(|s| s.is_aborted()) {
                return Err(SirenError::cancelled());
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                self.transport_hung.store(true, Ordering::Release);
                self.poisoned.store(true, Ordering::Release);
                return Err(SirenError::timeout(format!(
                    "npu: call exceeded timeout of {} ms",
                    self.call_timeout.as_millis()
                )));
            }
            match reply_rx.recv_timeout(remaining.min(ABORT_POLL_INTERVAL)) {
                Ok(res) => return res,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    return Err(SirenError::hardware_failed(
                        "npu: owner thread disconnected during call",
                    ));
                }
            }
        }
    }
}

impl Drop for NpuOwner {
    fn drop(&mut self) {
        let _ = self.tx.send(OwnerMsg::Shutdown);
        if let Some(handle) = self.thread.take() {
            if self.is_transport_hung() {
                // Transport call already hung past call_timeout; detach immediately.
                return;
            }
            let now = Instant::now();
            let wait_dur = match *self
                .inflight_call_started
                .lock()
                .unwrap_or_else(|e| e.into_inner())
            {
                Some(started) => self
                    .call_timeout
                    .saturating_sub(now.saturating_duration_since(started)),
                None => self.call_timeout,
            };
            let deadline = now + wait_dur;
            let (mu, cv) = &*self.owner_exit;
            let mut exited = mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*exited {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    return;
                }
                let (guard, timeout) = cv
                    .wait_timeout(exited, rem)
                    .unwrap_or_else(|e| e.into_inner());
                exited = guard;
                if timeout.timed_out() && !*exited {
                    self.transport_hung.store(true, Ordering::Release);
                    self.poisoned.store(true, Ordering::Release);
                    return;
                }
            }
            drop(exited);
            let _ = handle.join();
        }
    }
}

struct GlobalOpeningGuard {
    active: bool,
}

impl GlobalOpeningGuard {
    fn new() -> Self {
        Self { active: true }
    }

    fn finish(mut self, owner: &Arc<NpuOwner>) {
        let mut st = GLOBAL_NPU_STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.owner = Some(Arc::downgrade(owner));
        st.opening = false;
        self.active = false;
        GLOBAL_NPU_CV.notify_all();
    }
}

impl Drop for GlobalOpeningGuard {
    fn drop(&mut self) {
        if self.active {
            let mut st = GLOBAL_NPU_STATE.lock().unwrap_or_else(|e| e.into_inner());
            st.opening = false;
            GLOBAL_NPU_CV.notify_all();
        }
    }
}

/// Acquire the process-global shared [`NpuOwner`], opening a fresh FastRPC session if none
/// is live or if the previous owner was poisoned.
pub fn acquire_global_npu_owner(
    dsp_lib_dir: Option<&Path>,
    call_timeout: Duration,
) -> SirenResult<Arc<NpuOwner>> {
    acquire_global_npu_owner_with_abort(dsp_lib_dir, call_timeout, None)
}

/// Acquire the process-global shared [`NpuOwner`], honoring an optional cooperative
/// [`RouteAbortSignal`] while waiting for an in-flight open or DSP initialization.
pub fn acquire_global_npu_owner_with_abort(
    dsp_lib_dir: Option<&Path>,
    call_timeout: Duration,
    abort_signal: Option<&Arc<RouteAbortSignal>>,
) -> SirenResult<Arc<NpuOwner>> {
    let deadline = (!call_timeout.is_zero()).then(|| Instant::now() + call_timeout);
    let mut state = GLOBAL_NPU_STATE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if abort_signal.is_some_and(|s| s.is_aborted()) {
            return Err(SirenError::cancelled());
        }
        if !state.opening {
            if let Some(weak) = state.owner.as_ref()
                && let Some(existing) = weak.upgrade()
                && !existing.is_poisoned()
            {
                return Ok(existing);
            }
            state.opening = true;
            break;
        }
        if let Some(dl) = deadline {
            let remaining = dl.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(SirenError::timeout(
                    "npu: timed out waiting for global NPU session open",
                ));
            }
            let wait = if abort_signal.is_some() {
                remaining.min(ABORT_POLL_INTERVAL)
            } else {
                remaining
            };
            let (guard, _) = GLOBAL_NPU_CV
                .wait_timeout(state, wait)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        } else if abort_signal.is_some() {
            let (guard, _) = GLOBAL_NPU_CV
                .wait_timeout(state, ABORT_POLL_INTERVAL)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        } else {
            state = GLOBAL_NPU_CV.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }
    drop(state);

    let guard = GlobalOpeningGuard::new();
    let transport = FastRpcTransport::open(dsp_lib_dir)?;
    let owner = Arc::new(NpuOwner::new(Box::new(transport), call_timeout)?);
    // Probe only (needs no VTCM) so a busy NPU at load never trips the 3 s init retry
    // timeout or poisons the shared owner; the caller's acquire_client() checks VTCM
    // with the requested busy-wait limit and returns SirenStatus::NpuBusy cleanly.
    owner.submit_with_abort(abort_signal, |t| t.probe().map(|_| ()))?;
    guard.finish(&owner);
    Ok(owner)
}
