// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::family::RouteAbortSignal;
use siren_core::{SirenError, SirenResult, SirenStatus};
use siren_hexagon::{
    DspSlab, DspTransport, NpuOwner, SlabMapMode, acquire_global_npu_owner,
    acquire_global_npu_owner_with_abort, probe_npu_arch,
};

struct DummySlab(Vec<u8>, SlabMapMode);

impl DspSlab for DummySlab {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn dsp_va(&self) -> u64 {
        self.0.as_ptr() as u64
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn map_mode(&self) -> SlabMapMode {
        self.1
    }
}

struct SerialMock {
    in_flight: Arc<AtomicUsize>,
    max_in_flight: Arc<AtomicUsize>,
    total_calls: Arc<AtomicUsize>,
}

impl DspTransport for SerialMock {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        Ok(Box::new(DummySlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(&self, _method: u32, _ins: &[&[u8]], _outs: &mut [&mut [u8]]) -> SirenResult<()> {
        let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
        self.max_in_flight.fetch_max(cur, Ordering::AcqRel);
        thread::sleep(Duration::from_millis(5));
        self.total_calls.fetch_add(1, Ordering::AcqRel);
        self.in_flight.fetch_sub(1, Ordering::AcqRel);
        Ok(())
    }

    fn is_host_sim(&self) -> bool {
        true
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

#[test]
fn concurrent_calls_are_strictly_serialized() {
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let total_calls = Arc::new(AtomicUsize::new(0));

    let owner = Arc::new(
        NpuOwner::new(
            Box::new(SerialMock {
                in_flight: Arc::clone(&in_flight),
                max_in_flight: Arc::clone(&max_in_flight),
                total_calls: Arc::clone(&total_calls),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    let mut handles = Vec::new();
    for _ in 0..4 {
        let o = Arc::clone(&owner);
        handles.push(thread::spawn(move || {
            for _ in 0..5 {
                let res = o.submit(|t| t.invoke(7, &[], &mut []));
                assert!(res.is_ok());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(max_in_flight.load(Ordering::Acquire), 1);
    assert_eq!(total_calls.load(Ordering::Acquire), 20);
    assert!(!owner.is_poisoned());
}

#[test]
fn transport_error_poisons_owner_and_fails_subsequent_calls() {
    let owner = NpuOwner::new(
        Box::new(SerialMock {
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: Arc::new(AtomicUsize::new(0)),
            total_calls: Arc::new(AtomicUsize::new(0)),
        }),
        Duration::from_secs(1),
    )
    .unwrap();

    let err: SirenError = owner
        .submit(|_| Err::<(), _>(SirenError::hardware_failed("injected transport fault")))
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert!(owner.is_poisoned());

    let follow_err = owner.submit(|_| Ok(42)).unwrap_err();
    assert_eq!(follow_err.status, SirenStatus::HardwareFailed);
}

#[test]
fn stuck_call_times_out_and_drop_does_not_hang() {
    let owner = NpuOwner::new(
        Box::new(SerialMock {
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: Arc::new(AtomicUsize::new(0)),
            total_calls: Arc::new(AtomicUsize::new(0)),
        }),
        Duration::from_millis(80),
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .submit(|_| {
            thread::sleep(Duration::from_millis(500));
            Ok(())
        })
        .unwrap_err();
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::Timeout);
    assert!(elapsed < Duration::from_millis(350), "elapsed={elapsed:?}");
    assert!(owner.is_poisoned());

    let fast_fail = owner.submit(|_| Ok(())).unwrap_err();
    assert_eq!(fast_fail.status, SirenStatus::HardwareFailed);

    let t_drop = Instant::now();
    drop(owner);
    assert!(t_drop.elapsed() < Duration::from_millis(100));
}

#[test]
fn owner_metadata_and_shared_handle_serialization() {
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(SerialMock {
                in_flight: Arc::new(AtomicUsize::new(0)),
                max_in_flight: Arc::new(AtomicUsize::new(0)),
                total_calls: Arc::new(AtomicUsize::new(0)),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );
    assert!(owner.is_host_sim());
    assert_eq!(
        owner.default_slab_map_mode(),
        SlabMapMode::RemoteMemMapCached4096
    );

    let h1 = Arc::clone(&owner);
    let h2 = Arc::clone(&owner);
    let tid1 = h1.submit(|_| Ok(thread::current().id())).unwrap();
    let tid2 = h2.submit(|_| Ok(thread::current().id())).unwrap();
    assert_eq!(tid1, tid2, "shared handles must run on one owner thread");

    // On a desktop host without Hexagon v75, lightweight probe and global open fail cleanly.
    if probe_npu_arch(None).is_none() {
        let err = acquire_global_npu_owner(None, Duration::from_secs(1))
            .err()
            .expect("missing libcdsprpc.so must return Err");
        assert_eq!(err.status, SirenStatus::HardwareFailed);
    }
}

#[test]
fn queued_submit_unblocks_promptly_on_abort_without_poisoning() {
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(SerialMock {
                in_flight: Arc::new(AtomicUsize::new(0)),
                max_in_flight: Arc::new(AtomicUsize::new(0)),
                total_calls: Arc::new(AtomicUsize::new(0)),
            }),
            Duration::from_secs(3),
        )
        .unwrap(),
    );

    let started = Arc::new(AtomicBool::new(false));
    let started_bg = Arc::clone(&started);
    let owner_bg = Arc::clone(&owner);
    let holder = thread::spawn(move || {
        owner_bg
            .submit(move |_| {
                started_bg.store(true, Ordering::Release);
                thread::sleep(Duration::from_millis(250));
                Ok(7usize)
            })
            .unwrap()
    });

    while !started.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(2));
    }

    let sig = RouteAbortSignal::new();
    let sig_trigger = Arc::clone(&sig);
    let trigger_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        sig_trigger.trigger();
    });

    let waiter_ran = Arc::new(AtomicBool::new(false));
    let waiter_ran_job = Arc::clone(&waiter_ran);
    let t0 = Instant::now();
    let err = owner
        .submit_with_abort(Some(&sig), move |_| {
            waiter_ran_job.store(true, Ordering::Release);
            Ok(99usize)
        })
        .unwrap_err();
    let elapsed = t0.elapsed();

    assert_eq!(err.status, SirenStatus::Cancelled);
    assert!(
        elapsed < Duration::from_millis(150),
        "aborted queued submit waited too long: {elapsed:?}"
    );
    assert!(
        !owner.is_poisoned(),
        "cooperative caller abort must not poison shared owner"
    );

    trigger_thread.join().unwrap();
    assert_eq!(holder.join().unwrap(), 7);
    // Subsequent call succeeds and confirms the aborted queued job was skipped.
    assert_eq!(owner.submit(|_| Ok(42usize)).unwrap(), 42);
    assert!(
        !waiter_ran.load(Ordering::Acquire),
        "aborted queued job must not execute after caller gave up"
    );
}

#[test]
fn pre_aborted_submit_and_global_acquire_return_cancelled_immediately() {
    let owner = NpuOwner::new(
        Box::new(SerialMock {
            in_flight: Arc::new(AtomicUsize::new(0)),
            max_in_flight: Arc::new(AtomicUsize::new(0)),
            total_calls: Arc::new(AtomicUsize::new(0)),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let sig = RouteAbortSignal::new();
    sig.trigger();

    let ran = Arc::new(AtomicBool::new(false));
    let ran_job = Arc::clone(&ran);
    let err = owner
        .submit_with_abort(Some(&sig), move |_| {
            ran_job.store(true, Ordering::Release);
            Ok(())
        })
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::Cancelled);
    assert!(!ran.load(Ordering::Acquire));
    assert!(!owner.is_poisoned());

    let global_err = acquire_global_npu_owner_with_abort(None, Duration::from_secs(2), Some(&sig))
        .err()
        .expect("pre-aborted global acquire must return Cancelled");
    assert_eq!(global_err.status, SirenStatus::Cancelled);
}

#[derive(Default)]
struct LeaseMockState {
    init_calls: usize,
    shutdown_calls: usize,
    run_batch_calls: usize,
    busy_remaining: usize,
    always_busy: bool,
    busy_sleep: Duration,
    init_sleep: Duration,
    init_sleep_first_only: bool,
    init_sleep_used: bool,
    shutdown_sleep: Duration,
    init_abort_trigger: Option<Arc<RouteAbortSignal>>,
    dcache_entered: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    dcache_release: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    init_entered: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    init_release: Option<Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>>,
    shutdown_notify: Option<Arc<(std::sync::Mutex<usize>, std::sync::Condvar)>>,
    registered_ro: Vec<(u64, usize)>,
}

struct LeaseMock {
    state: Arc<std::sync::Mutex<LeaseMockState>>,
}

impl DspTransport for LeaseMock {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        Ok(Box::new(DummySlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(&self, method: u32, _ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        use siren_hexagon::wire::{
            SIREN_DSP_MAGIC, SIREN_DSP_METHOD_EXEC_BATCH, SIREN_DSP_METHOD_INIT,
            SIREN_DSP_METHOD_PROBE, SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SirenBatchOut,
            SirenDspInitOut, SirenDspProbeOut, as_bytes,
        };
        let mut st = self.state.lock().unwrap();
        match method {
            SIREN_DSP_METHOD_PROBE => {
                let out = SirenDspProbeOut {
                    magic: SIREN_DSP_MAGIC,
                    wire_ver: SIREN_DSP_WIRE_VER,
                    dsp_arch: 75,
                    vtcm_avail_bytes: 8 * 1024 * 1024,
                    ..SirenDspProbeOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_INIT => {
                st.init_calls += 1;
                let busy = if st.always_busy {
                    true
                } else if st.busy_remaining > 0 {
                    st.busy_remaining -= 1;
                    true
                } else {
                    false
                };
                let sleep_dur = if busy {
                    st.busy_sleep
                } else if !st.init_sleep.is_zero()
                    && (!st.init_sleep_first_only || !st.init_sleep_used)
                {
                    st.init_sleep_used = true;
                    st.init_sleep
                } else {
                    Duration::ZERO
                };
                let trigger = if !busy {
                    st.init_abort_trigger.take()
                } else {
                    None
                };
                let (init_entered, init_release) = if !busy {
                    (st.init_entered.take(), st.init_release.take())
                } else {
                    (None, None)
                };
                drop(st);
                if !sleep_dur.is_zero() {
                    thread::sleep(sleep_dur);
                }
                if let Some(pair) = init_entered {
                    let (mu, cv) = &*pair;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                if let Some(pair) = init_release {
                    let (mu, cv) = &*pair;
                    let guard = mu.lock().unwrap();
                    drop(cv.wait_while(guard, |go| !*go).unwrap());
                }
                if let Some(sig) = trigger {
                    sig.trigger();
                }
                let out = if busy {
                    SirenDspInitOut {
                        status: 1,
                        ..SirenDspInitOut::default()
                    }
                } else {
                    SirenDspInitOut {
                        status: 0,
                        vtcm_bytes: 8 * 1024 * 1024,
                        hmx_ok: 1,
                        ..SirenDspInitOut::default()
                    }
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_SHUTDOWN => {
                let sd_sleep = st.shutdown_sleep;
                st.shutdown_calls += 1;
                let count = st.shutdown_calls;
                st.registered_ro.clear();
                let notify = st.shutdown_notify.clone();
                drop(st);
                if !sd_sleep.is_zero() {
                    thread::sleep(sd_sleep);
                }
                if let Some(pair) = notify {
                    let (mu, cv) = &*pair;
                    *mu.lock().unwrap() = count;
                    cv.notify_all();
                }
            }
            SIREN_DSP_METHOD_EXEC_BATCH => {
                st.run_batch_calls += 1;
                let out = SirenBatchOut::default();
                outs[0].copy_from_slice(as_bytes(&out));
            }
            _ => {}
        }
        Ok(())
    }

    fn dcache_ctl(
        &self,
        req: &siren_hexagon::wire::SirenDcacheCtlIn,
    ) -> SirenResult<siren_hexagon::wire::SirenDcacheCtlOut> {
        let (entered, release) = {
            let mut st = self.state.lock().unwrap();
            if req.op == siren_hexagon::wire::SIREN_DCACHE_CTL_REGISTER_RO {
                st.registered_ro.push((req.va, req.size as usize));
            }
            (st.dcache_entered.take(), st.dcache_release.take())
        };
        if let Some(pair) = entered {
            let (mu, cv) = &*pair;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        if let Some(pair) = release {
            let (mu, cv) = &*pair;
            let guard = mu.lock().unwrap();
            drop(cv.wait_while(guard, |go| !*go).unwrap());
        }
        Ok(siren_hexagon::wire::SirenDcacheCtlOut::default())
    }

    fn is_host_sim(&self) -> bool {
        true
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

#[test]
fn shared_owner_lease_refcounts_ro_slab_rereg_and_guards() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    let a = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    owner.register_ro_slab(0x1000, 4096).unwrap();
    let b = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    owner.register_ro_slab(0x2000, 8192).unwrap();
    assert_eq!(owner.active_client_count(), 2);
    assert!(owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().init_calls, 1);

    // Yield A while B is active -> DSP stays initialized.
    owner.yield_client(a).unwrap();
    owner.yield_client(a).unwrap(); // repeated yield is idempotent
    assert_eq!(owner.active_client_count(), 1);
    assert!(owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 0);

    // Yield B -> last active client yielded -> DSP shuts down immediately.
    owner.yield_client(b).unwrap();
    owner.yield_client(b).unwrap();
    assert_eq!(owner.active_client_count(), 0);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 1);

    // DSP compute call while yielded fails cleanly WITHOUT poisoning owner.
    let err = owner
        .submit_dsp_with_abort(None, |t| {
            t.run_batch(&[siren_hexagon::wire::SirenKernelIn::default()])
        })
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert!(!owner.is_poisoned());
    assert_eq!(state.lock().unwrap().run_batch_calls, 0);

    // Unregister B's slab before resume -> only A's slab must be re-registered!
    owner.unregister_ro_slab(0x2000, 8192);
    owner.unregister_client(b);

    // Transient VTCM busy retries cleanly and succeeds without poisoning.
    state.lock().unwrap().busy_remaining = 3;
    owner
        .resume_client(a, Duration::from_millis(300), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 1);
    assert!(!owner.is_poisoned());
    assert_eq!(state.lock().unwrap().registered_ro, vec![(0x1000, 4096)]);

    // Yield A, then hold VTCM busy permanently -> resume times out WITHOUT poisoning.
    owner.yield_client(a).unwrap();
    state.lock().unwrap().always_busy = true;
    let t0 = Instant::now();
    let busy_err = owner
        .resume_client(a, Duration::from_millis(80), None)
        .unwrap_err();
    assert_eq!(busy_err.status, SirenStatus::NpuBusy);
    assert!(t0.elapsed() < Duration::from_millis(300));
    assert!(!owner.is_poisoned());
    assert!(!owner.is_dsp_initialized());

    // Once VTCM frees, resume succeeds cleanly.
    state.lock().unwrap().always_busy = false;
    owner
        .resume_client(a, Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 1);

    // Unregister last active client -> DSP shuts down immediately.
    owner.unregister_ro_slab(0x1000, 4096);
    owner.unregister_client(a);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 0);
    assert_eq!(state.lock().unwrap().shutdown_calls, 3);

    // Poisoned owner: yield does not hang, resume fails fast with Backend.
    owner.mark_failed();
    let t_y = Instant::now();
    owner.yield_client(a).unwrap();
    assert!(t_y.elapsed() < Duration::from_millis(100));
    let r_err = owner
        .resume_client(a, Duration::from_millis(500), None)
        .unwrap_err();
    assert_eq!(r_err.status, SirenStatus::HardwareFailed);
}

#[test]
fn logical_backend_poison_still_shuts_down_dsp_on_yield_and_drop() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    let c = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 0);

    // Logical Backend error poisons owner, but transport is NOT hung.
    let err = owner
        .submit(|_| Err::<(), _>(SirenError::hardware_failed("logical non-finite error")))
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert!(owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // yield_client must STILL execute best-effort shutdown_dsp() to release VTCM.
    owner.yield_client(c).unwrap();
    assert!(!owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 1);

    // Also verify Drop runs shutdown_dsp() even if owner is poisoned with dsp_initialized=true.
    let state2 = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner2 = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state2),
        }),
        Duration::from_secs(2),
    )
    .unwrap();
    owner2.init_dsp_once().unwrap();
    let _ = owner2.submit(|_| Err::<(), _>(SirenError::hardware_failed("logical error")));
    assert!(owner2.is_poisoned());
    assert!(!owner2.is_transport_hung());
    drop(owner2);
    assert_eq!(state2.lock().unwrap().shutdown_calls, 1);
}

#[test]
fn abort_during_final_init_rpc_shuts_down_dsp_and_leaves_zero_active_clients() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let sig = RouteAbortSignal::new();
    state.lock().unwrap().init_abort_trigger = Some(Arc::clone(&sig));
    let err = owner
        .acquire_client(Duration::from_millis(500), Some(&sig))
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::Cancelled);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 0);
    assert!(state.lock().unwrap().shutdown_calls >= 1);
    assert!(!owner.is_poisoned());
}

#[test]
fn slow_busy_init_respects_wall_clock_deadline_without_poisoning() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        always_busy: true,
        busy_sleep: Duration::from_millis(200),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .acquire_client(siren_hexagon::RESUME_VTCM_WAIT_LIMIT, None)
        .unwrap_err();
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(
        elapsed < Duration::from_millis(1_250),
        "slow busy init exceeded ~1.0 s wall-clock bound: {elapsed:?}"
    );
    assert!(
        !owner.is_poisoned(),
        "bounded VTCM busy wait must not poison owner"
    );
    assert!(!owner.is_transport_hung());
}

#[test]
fn slow_release_400ms_does_not_poison_owner_and_next_acquire_succeeds() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        shutdown_sleep: Duration::from_millis(400),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let id = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());

    let t0 = Instant::now();
    owner.release_active_lease(id).unwrap();
    let elapsed = t0.elapsed();
    assert!(
        elapsed >= Duration::from_millis(350),
        "expected release to wait for 400 ms shutdown, got {elapsed:?}"
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert!(!owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 1);

    owner
        .acquire_active_lease(id, Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());
    owner
        .submit_dsp_with_abort(None, |t| {
            t.run_batch(&[siren_hexagon::wire::SirenKernelIn::default()])
        })
        .unwrap();
    owner.release_active_lease(id).unwrap();
    assert!(!owner.is_dsp_initialized());
    assert_eq!(state.lock().unwrap().shutdown_calls, 2);
}

#[test]
fn short_timeout_yield_returns_timeout_without_poisoning_and_queued_release_still_runs() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        shutdown_sleep: Duration::from_millis(400),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let id = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());

    let t0 = Instant::now();
    let err = owner
        .yield_client_with_timeout(id, Duration::from_millis(150))
        .unwrap_err();
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::Timeout);
    assert!(elapsed < Duration::from_millis(350), "elapsed={elapsed:?}");
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Wait for the queued 400 ms shutdown to finish on the owner thread.
    let wait_deadline = Instant::now() + Duration::from_millis(600);
    while owner.is_dsp_initialized() && Instant::now() < wait_deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(!owner.is_dsp_initialized());
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert_eq!(state.lock().unwrap().shutdown_calls, 1);

    owner
        .acquire_active_lease(id, Duration::from_millis(200), None)
        .unwrap();
    assert!(owner.is_dsp_initialized());
    owner.release_active_lease(id).unwrap();
    assert!(!owner.is_dsp_initialized());
}

#[test]
fn late_init_success_after_deadline_releases_dsp_and_leaves_zero_active_clients() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        init_sleep: Duration::from_millis(1_250),
        init_sleep_first_only: true,
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .acquire_active_lease(
            siren_hexagon::NpuClientId(1),
            siren_hexagon::RESUME_VTCM_WAIT_LIMIT,
            None,
        )
        .unwrap_err();
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(
        elapsed < Duration::from_millis(1_150),
        "caller must return at 1000 ms limit without waiting for 1250 ms init: {elapsed:?}"
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Wait for the in-flight 700 ms init and its cleanup shutdown to finish.
    owner.submit(|_| Ok(())).unwrap();
    assert!(state.lock().unwrap().shutdown_calls >= 1);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 0);
    assert!(!owner.is_poisoned());
}

#[test]
fn late_init_success_after_cancel_in_flight_releases_dsp_and_leaves_zero_active_clients() {
    // Deterministically cancel AFTER init_dsp_once_raw has returned status == 0 and
    // entered dcache_register_ro_slab (the exact post-init race window missed on 4aa7441).
    let dcache_entered = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let dcache_release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    // Register one live RO slab first, THEN arm the dcache gate so the gate fires
    // during ensure_dsp_initialized_locked's post-init dcache_register_ro_slab call.
    owner.register_ro_slab(0x4000, 4096).unwrap();
    {
        let mut st = state.lock().unwrap();
        st.dcache_entered = Some(Arc::clone(&dcache_entered));
        st.dcache_release = Some(Arc::clone(&dcache_release));
    }

    let cancelled = Arc::new(AtomicBool::new(false));
    let check_fn: siren_hexagon::owner::CancelCheck = {
        let c = Arc::clone(&cancelled);
        Arc::new(move || c.load(Ordering::Acquire))
    };
    let owner_acq = Arc::clone(&owner);
    let acquirer = thread::spawn(move || {
        owner_acq.acquire_active_lease_with_cancel(
            siren_hexagon::NpuClientId(1),
            siren_hexagon::RESUME_VTCM_WAIT_LIMIT,
            None,
            Some(&check_fn),
        )
    });

    // Wait until init_dsp_once_raw has succeeded and the owner thread is inside dcache_ctl.
    {
        let (mu, cv) = &*dcache_entered;
        let guard = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |e| !*e)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    // Cancel caller while owner thread is past init_dsp_once_raw and blocked in dcache_ctl.
    cancelled.store(true, Ordering::Release);
    let err = acquirer.join().unwrap().unwrap_err();
    assert_eq!(err.status, SirenStatus::Cancelled);

    // Release the owner thread from dcache_ctl; it must see Abandoned and shut down DSP.
    {
        let (mu, cv) = &*dcache_release;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
    owner.submit(|_| Ok(())).unwrap();
    assert!(state.lock().unwrap().shutdown_calls >= 1);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 0);
    assert!(!owner.is_poisoned());
}

#[test]
fn give_up_followed_immediately_by_second_acquire_succeeds() {
    // Part A: deadline give-up during 1250 ms init with 400 ms shutdown, immediately followed
    // by Caller 2 using the production RESUME_VTCM_WAIT_LIMIT (1000 ms) budget.
    // On H2-broken code, Caller 1's abandoned init would call shutdown_dsp() (400 ms) while
    // Caller 2 is waiting, causing Caller 2's 1000 ms budget to expire!
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        init_sleep: Duration::from_millis(1_250),
        init_sleep_first_only: true,
        shutdown_sleep: Duration::from_millis(400),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let err1 = owner
        .acquire_active_lease(
            siren_hexagon::NpuClientId(1),
            siren_hexagon::RESUME_VTCM_WAIT_LIMIT,
            None,
        )
        .unwrap_err();
    assert_eq!(err1.status, SirenStatus::NpuBusy);

    owner
        .acquire_active_lease(
            siren_hexagon::NpuClientId(2),
            siren_hexagon::RESUME_VTCM_WAIT_LIMIT,
            None,
        )
        .expect("Caller 2 must adopt the live DSP within RESUME_VTCM_WAIT_LIMIT (850 ms)");
    assert!(owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 1);
    owner
        .submit_dsp_with_abort(None, |t| {
            t.run_batch(&[siren_hexagon::wire::SirenKernelIn::default()])
        })
        .unwrap();
    owner
        .release_active_lease(siren_hexagon::NpuClientId(2))
        .unwrap();
    let st = state.lock().unwrap();
    assert_eq!(st.shutdown_calls, st.init_calls);
    drop(st);
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.active_client_count(), 0);

    // Part B: 20 rapid iterations cancelling near init completion + immediate Caller 2 acquire.
    for iter in 0..20usize {
        let state_i = Arc::new(std::sync::Mutex::new(LeaseMockState {
            init_sleep: Duration::from_millis(25),
            init_sleep_first_only: true,
            ..LeaseMockState::default()
        }));
        let owner_i = NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state_i),
            }),
            Duration::from_secs(2),
        )
        .unwrap();
        let cancelled = Arc::new(AtomicBool::new(false));
        let c_bg = Arc::clone(&cancelled);
        let delay_ms = 22 + (iter as u64 % 6);
        let trigger = thread::spawn(move || {
            thread::sleep(Duration::from_millis(delay_ms));
            c_bg.store(true, Ordering::Release);
        });
        let check: siren_hexagon::owner::CancelCheck = {
            let c = Arc::clone(&cancelled);
            Arc::new(move || c.load(Ordering::Acquire))
        };
        let _ = owner_i.acquire_active_lease_with_cancel(
            siren_hexagon::NpuClientId(1),
            Duration::from_millis(500),
            None,
            Some(&check),
        );
        trigger.join().unwrap();

        owner_i
            .acquire_active_lease(siren_hexagon::NpuClientId(2), Duration::from_secs(2), None)
            .expect("Caller 2 must always acquire a live DSP immediately after Caller 1 gives up");
        assert!(owner_i.is_dsp_initialized());
        owner_i
            .submit_dsp_with_abort(None, |t| {
                t.run_batch(&[siren_hexagon::wire::SirenKernelIn::default()])
            })
            .expect("Caller 2 batch must run on live DSP");
        owner_i
            .release_active_lease(siren_hexagon::NpuClientId(2))
            .unwrap();
        // If Caller 1 succeeded and was adopted, active_client_count could be 1; yield 1 too.
        owner_i
            .release_active_lease(siren_hexagon::NpuClientId(1))
            .unwrap();
        owner_i.submit(|_| Ok(())).unwrap();
        assert!(!owner_i.is_dsp_initialized(), "iter {iter}: DSP leaked");
        assert_eq!(owner_i.active_client_count(), 0, "iter {iter}: active leak");
        let st_i = state_i.lock().unwrap();
        assert_eq!(
            st_i.shutdown_calls, st_i.init_calls,
            "iter {iter}: init/shutdown mismatch"
        );
    }
}

#[test]
fn short_timeout_yield_then_wait_pending_shutdown_gives_full_acquire_budget() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        shutdown_sleep: Duration::from_millis(400),
        init_sleep: Duration::from_millis(400),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // First acquire with generous budget (init takes 400 ms).
    let id = owner.acquire_client(Duration::from_secs(1), None).unwrap();
    assert!(owner.is_dsp_initialized());

    // Short-budget yield times out at 150 ms while 400 ms shutdown keeps running.
    let err = owner
        .yield_client_with_timeout(id, Duration::from_millis(150))
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::Timeout);
    assert!(!owner.is_poisoned());

    // wait_pending_shutdown() drains the queued shutdown so the next 550 ms acquire
    // gets its FULL 550 ms budget (400 ms init fits easily; ~250 ms leftover shutdown
    // + 400 ms init = 650 ms would exceed 550 ms!).
    owner.wait_pending_shutdown().unwrap();
    assert!(!owner.is_dsp_initialized());

    owner
        .acquire_active_lease(id, siren_hexagon::RESUME_VTCM_WAIT_LIMIT, None)
        .expect("acquire after wait_pending_shutdown must receive full 550 ms budget");
    assert!(owner.is_dsp_initialized());
    owner.release_active_lease(id).unwrap();
    assert!(!owner.is_dsp_initialized());
}

#[test]
fn init_dsp_once_with_abort_post_init_abort_cleans_up_on_retained_owner() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let sig = RouteAbortSignal::new();
    state.lock().unwrap().init_abort_trigger = Some(Arc::clone(&sig));
    let err = owner.init_dsp_once_with_abort(Some(&sig)).unwrap_err();
    assert_eq!(err.status, SirenStatus::Cancelled);
    owner.submit(|_| Ok(())).unwrap();
    assert!(!owner.is_dsp_initialized());
    assert!(state.lock().unwrap().shutdown_calls >= 1);
    assert!(!owner.is_poisoned());
}

#[test]
fn quick_probe_makes_single_attempt_and_returns_busy_without_poisoning() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        always_busy: true,
        busy_sleep: Duration::from_millis(5),
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let err = owner
        .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert_eq!(state.lock().unwrap().init_calls, 1);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_dsp_initialized());

    // When free, the same quick single-attempt wait succeeds in 1 attempt.
    state.lock().unwrap().always_busy = false;
    let id = owner
        .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .expect("quick probe must succeed when NPU is free");
    assert_eq!(state.lock().unwrap().init_calls, 2);
    assert!(owner.is_dsp_initialized());
    owner.unregister_client(id);
}

#[test]
fn acquire_client_busy_wait_cancel_is_prompt_without_poisoning() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        always_busy: true,
        busy_sleep: Duration::from_millis(10),
        ..LeaseMockState::default()
    }));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    let sig = RouteAbortSignal::new();
    let sig_t = Arc::clone(&sig);
    let cancel_thr = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(80));
        sig_t.trigger();
    });

    let t0 = Instant::now();
    let err = owner
        .acquire_client(siren_hexagon::RESUME_VTCM_WAIT_LIMIT, Some(&sig))
        .unwrap_err();
    let elapsed = t0.elapsed();
    cancel_thr.join().unwrap();

    assert_eq!(err.status, SirenStatus::Cancelled);
    assert!(
        elapsed < Duration::from_millis(300),
        "cancel during busy wait was slow: {elapsed:?}"
    );
    assert!(!owner.is_poisoned());
}

#[test]
fn quick_probe_timeout_returns_busy_without_poisoning_and_cleans_up_late_init() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        init_sleep: Duration::from_millis(600),
        init_sleep_first_only: true,
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(3),
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .acquire_active_lease(
            siren_hexagon::NpuClientId(1),
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            None,
        )
        .unwrap_err();
    let elapsed = t0.elapsed();

    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(
        elapsed <= Duration::from_millis(550),
        "quick probe must return well before 1000 ms / 3000 ms: {elapsed:?}"
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Drain the abandoned 600 ms init on the owner thread and verify cleanup.
    owner.submit(|_| Ok(())).unwrap();
    assert_eq!(owner.active_client_count(), 0);
    assert!(!owner.is_dsp_initialized());
    assert!(state.lock().unwrap().shutdown_calls >= 1);
}

struct BarrierGate {
    mu: std::sync::Mutex<bool>,
    cv: std::sync::Condvar,
}

impl BarrierGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            mu: std::sync::Mutex::new(false),
            cv: std::sync::Condvar::new(),
        })
    }

    fn wait(&self) {
        let g = self.mu.lock().unwrap();
        drop(self.cv.wait_while(g, |open| !*open).unwrap());
    }

    fn release(&self) {
        *self.mu.lock().unwrap() = true;
        self.cv.notify_all();
    }
}

struct ReleaseGateOnDrop(Arc<BarrierGate>);

impl Drop for ReleaseGateOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct HungOrSlowMock {
    hang_probe: bool,
    hang_init: bool,
    probe_gate: Arc<BarrierGate>,
    init_gate: Arc<BarrierGate>,
    probe_entered: Arc<BarrierGate>,
    init_entered: Arc<BarrierGate>,
    init_sleep_first: Duration,
    init_calls: AtomicUsize,
    shutdown_calls: AtomicUsize,
}

impl DspTransport for HungOrSlowMock {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        Ok(Box::new(DummySlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(&self, method: u32, _ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        use siren_hexagon::wire::{
            SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE,
            SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SirenDspInitOut, SirenDspProbeOut,
            as_bytes,
        };
        match method {
            SIREN_DSP_METHOD_PROBE => {
                if self.hang_probe {
                    self.probe_entered.release();
                    self.probe_gate.wait();
                }
                let out = SirenDspProbeOut {
                    magic: SIREN_DSP_MAGIC,
                    wire_ver: SIREN_DSP_WIRE_VER,
                    dsp_arch: 75,
                    vtcm_avail_bytes: 8 * 1024 * 1024,
                    ..SirenDspProbeOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_INIT => {
                let n = self.init_calls.fetch_add(1, Ordering::AcqRel);
                if self.hang_init {
                    self.init_entered.release();
                    self.init_gate.wait();
                } else if n == 0 && !self.init_sleep_first.is_zero() {
                    thread::sleep(self.init_sleep_first);
                }
                let out = SirenDspInitOut {
                    status: 0,
                    vtcm_bytes: 8 * 1024 * 1024,
                    hmx_ok: 1,
                    ..SirenDspInitOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_SHUTDOWN => {
                self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
            }
            _ => {}
        }
        Ok(())
    }

    fn is_host_sim(&self) -> bool {
        true
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

#[test]
fn hung_init_call_returns_busy_before_call_timeout_then_poisons_after_call_timeout() {
    let probe_gate = BarrierGate::new();
    let init_gate = BarrierGate::new();
    let _release_init = ReleaseGateOnDrop(Arc::clone(&init_gate));
    let probe_entered = BarrierGate::new();
    let init_entered = BarrierGate::new();

    let call_timeout = Duration::from_millis(450);
    let owner = NpuOwner::new(
        Box::new(HungOrSlowMock {
            hang_probe: false,
            hang_init: true,
            probe_gate,
            init_gate,
            probe_entered,
            init_entered: Arc::clone(&init_entered),
            init_sleep_first: Duration::ZERO,
            init_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        }),
        call_timeout,
    )
    .unwrap();

    // First acquire waits up to 150 ms (< 450 ms call_timeout) -> Busy, not poisoned.
    let t0 = Instant::now();
    let err1 = owner
        .acquire_client(Duration::from_millis(150), None)
        .unwrap_err();
    let e1 = t0.elapsed();
    assert_eq!(err1.status, SirenStatus::NpuBusy);
    assert!(
        e1 >= Duration::from_millis(120) && e1 < Duration::from_millis(600),
        "e1={e1:?}"
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Wait past call_timeout since the hung init started.
    init_entered.wait();
    thread::sleep(Duration::from_millis(400));

    // Next acquire (quick probe) sees in-flight call >= call_timeout -> Timeout promptly.
    let t1 = Instant::now();
    let err2 = owner
        .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .unwrap_err();
    let e2 = t1.elapsed();
    assert_eq!(err2.status, SirenStatus::Timeout);
    assert!(e2 < Duration::from_millis(350), "e2={e2:?}");
    assert!(owner.is_poisoned());
    assert!(owner.is_transport_hung());

    // Subsequent acquire fails fast with Backend.
    let t2 = Instant::now();
    let err3 = owner
        .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .unwrap_err();
    assert_eq!(err3.status, SirenStatus::HardwareFailed);
    assert!(t2.elapsed() < Duration::from_millis(250));

    // Drop detaches immediately without hanging.
    let t_drop = Instant::now();
    drop(owner);
    assert!(t_drop.elapsed() < Duration::from_millis(250));
}

#[test]
fn hung_probe_call_poisons_after_call_timeout_and_unload_is_clean() {
    let call_timeout = Duration::from_millis(450);

    // Part A: hung probe returns Busy before call_timeout, Timeout after, clean drop.
    {
        let probe_gate = BarrierGate::new();
        let _release_probe = ReleaseGateOnDrop(Arc::clone(&probe_gate));
        let probe_entered = BarrierGate::new();
        let owner = NpuOwner::new(
            Box::new(HungOrSlowMock {
                hang_probe: true,
                hang_init: false,
                probe_gate,
                init_gate: BarrierGate::new(),
                probe_entered: Arc::clone(&probe_entered),
                init_entered: BarrierGate::new(),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
            }),
            call_timeout,
        )
        .unwrap();

        let t0 = Instant::now();
        let err1 = owner
            .acquire_client(Duration::from_millis(150), None)
            .unwrap_err();
        assert_eq!(err1.status, SirenStatus::NpuBusy);
        assert!(t0.elapsed() < Duration::from_millis(600));
        assert!(!owner.is_poisoned());
        assert!(!owner.is_transport_hung());

        probe_entered.wait();
        thread::sleep(Duration::from_millis(400));

        let t1 = Instant::now();
        let err2 = owner
            .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
            .unwrap_err();
        assert_eq!(err2.status, SirenStatus::Timeout);
        assert!(t1.elapsed() < Duration::from_millis(350));
        assert!(owner.is_poisoned());
        assert!(owner.is_transport_hung());

        let t_drop = Instant::now();
        drop(owner);
        assert!(t_drop.elapsed() < Duration::from_millis(250));
    }

    // Part B: drop(owner) called BEFORE call_timeout elapses does not deadlock.
    {
        let probe_gate = BarrierGate::new();
        let _release_probe = ReleaseGateOnDrop(Arc::clone(&probe_gate));
        let probe_entered = BarrierGate::new();
        let owner = NpuOwner::new(
            Box::new(HungOrSlowMock {
                hang_probe: true,
                hang_init: false,
                probe_gate,
                init_gate: BarrierGate::new(),
                probe_entered: Arc::clone(&probe_entered),
                init_entered: BarrierGate::new(),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
            }),
            call_timeout,
        )
        .unwrap();

        let err1 = owner
            .acquire_client(Duration::from_millis(100), None)
            .unwrap_err();
        assert_eq!(err1.status, SirenStatus::NpuBusy);
        assert!(!owner.is_transport_hung());

        let t_drop = Instant::now();
        drop(owner);
        let drop_elapsed = t_drop.elapsed();
        assert!(
            drop_elapsed <= call_timeout + Duration::from_millis(400),
            "drop hung past call_timeout: {drop_elapsed:?}"
        );
    }
}

#[test]
fn slow_returning_init_call_1500ms_stays_busy_never_poisons_and_recovers() {
    let owner = NpuOwner::new(
        Box::new(HungOrSlowMock {
            hang_probe: false,
            hang_init: false,
            probe_gate: BarrierGate::new(),
            init_gate: BarrierGate::new(),
            probe_entered: BarrierGate::new(),
            init_entered: BarrierGate::new(),
            init_sleep_first: Duration::from_millis(1_500),
            init_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        }),
        siren_hexagon::DEFAULT_NPU_CALL_TIMEOUT,
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .acquire_client(siren_hexagon::RESUME_VTCM_WAIT_LIMIT, None)
        .unwrap_err();
    let e1 = t0.elapsed();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(
        e1 >= Duration::from_millis(900) && e1 < Duration::from_millis(1_800),
        "expected ~1.0 s busy wait, got {e1:?}"
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Wait for the 1.5 s init call (and its abandoned cleanup shutdown) to finish.
    thread::sleep(Duration::from_millis(750));

    let id = owner
        .acquire_client(siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .expect("NPU must recover after slow-but-returning 1.5 s init");
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert!(owner.is_dsp_initialized());
    owner.unregister_client(id);
}

#[test]
fn previous_slow_job_finishing_before_call_timeout_does_not_truncate_next_caller() {
    // MEDIUM-1: Job A runs 350 ms (< 450 ms call_timeout). Caller B arrives at 280 ms
    // (only 170 ms left on Job A's clock) with a 450 ms acquire budget. Job A finishes
    // normally at 350 ms, then Caller B's init takes 160 ms (finishing at 510 ms > 450 ms
    // since Job A started, but well within Caller B's own 450 ms budget).
    // With stale current_hard_deadline() clamping, Caller B would wrongly return Busy at 450 ms.
    let call_timeout = Duration::from_millis(450);
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(HungOrSlowMock {
                hang_probe: false,
                hang_init: false,
                probe_gate: BarrierGate::new(),
                init_gate: BarrierGate::new(),
                probe_entered: BarrierGate::new(),
                init_entered: BarrierGate::new(),
                init_sleep_first: Duration::from_millis(160),
                init_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
            }),
            call_timeout,
        )
        .unwrap(),
    );

    let job_a_entered = BarrierGate::new();
    let job_a_entered_bg = Arc::clone(&job_a_entered);
    let owner_a = Arc::clone(&owner);
    let handle_a = thread::spawn(move || {
        owner_a
            .submit(move |_| {
                job_a_entered_bg.release();
                thread::sleep(Duration::from_millis(350));
                Ok(())
            })
            .unwrap();
    });

    job_a_entered.wait();
    thread::sleep(Duration::from_millis(280));

    let id = owner
        .acquire_client(Duration::from_millis(450), None)
        .expect("healthy previous job must not prematurely truncate next caller's wait budget");
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert!(owner.is_dsp_initialized());
    handle_a.join().unwrap();
    owner.unregister_client(id);
}

#[test]
fn submit_joining_inflight_hung_call_poisons_at_t0_plus_call_timeout() {
    // MEDIUM-2: When a caller joins an already-running hung call (whose original
    // caller already returned Busy) via submit(), submit_with_abort(), or
    // init_dsp_once_with_abort(), it must poison at t0 + call_timeout, not
    // t0 + 2 * call_timeout.
    let call_timeout = Duration::from_millis(400);

    for case in ["submit", "submit_with_abort", "init_dsp_once_with_abort"] {
        let init_gate = BarrierGate::new();
        let _release = ReleaseGateOnDrop(Arc::clone(&init_gate));
        let init_entered = BarrierGate::new();
        let owner = NpuOwner::new(
            Box::new(HungOrSlowMock {
                hang_probe: false,
                hang_init: true,
                probe_gate: BarrierGate::new(),
                init_gate: Arc::clone(&init_gate),
                probe_entered: BarrierGate::new(),
                init_entered: Arc::clone(&init_entered),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
            }),
            call_timeout,
        )
        .unwrap();

        // First caller times out with Busy at 100 ms, leaving init hung on the owner thread.
        let busy_err = owner
            .acquire_client(Duration::from_millis(100), None)
            .unwrap_err();
        assert_eq!(busy_err.status, SirenStatus::NpuBusy, "case={case}");
        assert!(!owner.is_poisoned(), "case={case}");

        init_entered.wait();
        thread::sleep(Duration::from_millis(150));

        // Only ~150 ms remain until t0 + 400 ms call_timeout.
        let t_join = Instant::now();
        let err = match case {
            "submit" => owner.submit(|_| Ok(())).unwrap_err(),
            "submit_with_abort" => {
                let sig = RouteAbortSignal::new();
                owner.submit_with_abort(Some(&sig), |_| Ok(())).unwrap_err()
            }
            "init_dsp_once_with_abort" => owner.init_dsp_once_with_abort(None).unwrap_err(),
            _ => unreachable!(),
        };
        let elapsed = t_join.elapsed();

        assert_eq!(err.status, SirenStatus::Timeout, "case={case}");
        assert!(
            elapsed < Duration::from_millis(320),
            "case={case}: waited for own full timeout instead of t0+call_timeout: {elapsed:?}"
        );
        assert!(owner.is_poisoned(), "case={case}");
        assert!(owner.is_transport_hung(), "case={case}");
    }
}

#[derive(Default)]
struct ContentionMockState {
    probe_vtcm_total: u32,
    probe_vtcm_avail: u32,
    probe_hmx_compiled: u32,
    init_status: i32,
    init_vtcm_bytes: u32,
    init_hmx_ok: u32,
    init_hmx_step: u32,
    init_hmx_rc: i32,
    init_invoke_err: Option<SirenError>,
    init_calls: usize,
    shutdown_calls: usize,
    last_req_vtcm_bytes: u32,
    req_vtcm_history: Vec<u32>,
}

struct ContentionMock {
    state: Arc<std::sync::Mutex<ContentionMockState>>,
}

impl DspTransport for ContentionMock {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> SirenResult<Box<dyn DspSlab>> {
        Ok(Box::new(DummySlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
        use siren_hexagon::wire::{
            SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE,
            SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SirenDspInitIn, SirenDspInitOut,
            SirenDspProbeOut, as_bytes,
        };
        let mut st = self.state.lock().unwrap();
        match method {
            SIREN_DSP_METHOD_PROBE => {
                let out = SirenDspProbeOut {
                    magic: SIREN_DSP_MAGIC,
                    wire_ver: SIREN_DSP_WIRE_VER,
                    dsp_arch: 75,
                    vtcm_total_bytes: st.probe_vtcm_total,
                    vtcm_avail_bytes: st.probe_vtcm_avail,
                    hmx_compiled: st.probe_hmx_compiled,
                    ..SirenDspProbeOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_INIT => {
                st.init_calls += 1;
                if let Some(in_bytes) = ins.first()
                    && in_bytes.len() == std::mem::size_of::<SirenDspInitIn>()
                {
                    let req_vtcm = u32::from_le_bytes(in_bytes[4..8].try_into().unwrap());
                    st.last_req_vtcm_bytes = req_vtcm;
                    st.req_vtcm_history.push(req_vtcm);
                }
                if let Some(err) = st.init_invoke_err.clone() {
                    return Err(err);
                }
                let out = SirenDspInitOut {
                    status: st.init_status,
                    vtcm_bytes: st.init_vtcm_bytes,
                    hmx_ok: st.init_hmx_ok,
                    hmx_step: st.init_hmx_step,
                    hmx_rc: st.init_hmx_rc,
                    ..SirenDspInitOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
            }
            SIREN_DSP_METHOD_SHUTDOWN => {
                st.shutdown_calls += 1;
            }
            _ => {}
        }
        Ok(())
    }

    fn is_host_sim(&self) -> bool {
        false
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

#[test]
fn case_a_contended_hmx_zero_shuts_down_retries_and_returns_busy_without_poisoning() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 0,
        init_vtcm_bytes: FULL_VTCM,
        init_hmx_ok: 0,
        init_hmx_step: 8,
        init_hmx_rc: -1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // acquire_active_lease with quick probe before any all-free full-wait job
    // returns NpuBusy in 1 attempt without poisoning.
    let quick_err = owner
        .acquire_active_lease(
            siren_hexagon::NpuClientId(1),
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            None,
        )
        .unwrap_err();
    assert_eq!(quick_err.status, SirenStatus::NpuBusy);
    assert!(
        quick_err.message.contains("hmx_ok=0") && quick_err.message.contains("hmx_step=8"),
        "missing Case A diagnostic in quick probe message: {}",
        quick_err.message
    );
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 0);
    {
        let st = state.lock().unwrap();
        assert_eq!(st.init_calls, 1);
        assert_eq!(st.shutdown_calls, 1);
    }

    // acquire_client retries within wait limit and returns NpuBusy with diagnostic, never poisoning.
    let err = owner
        .acquire_client(Duration::from_millis(60), None)
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy, "err={err:?}");
    assert!(
        err.message.contains("hmx_ok=0") && err.message.contains("hmx_step=8"),
        "missing Case A diagnostic in busy message: {}",
        err.message
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_dsp_initialized());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);
    {
        let st = state.lock().unwrap();
        assert!(
            st.init_calls >= 3,
            "expected retry loop during wait limit, got init_calls={}",
            st.init_calls
        );
        assert_eq!(
            st.shutdown_calls, st.init_calls,
            "shutdown_dsp must be called on every contended status=0 hmx_ok=0 attempt"
        );
    }

    // Once contention clears (hmx_ok=1), NPU acquires cleanly and resets counter.
    {
        let mut st = state.lock().unwrap();
        st.init_hmx_ok = 1;
        st.init_hmx_step = 0;
        st.init_hmx_rc = 0;
    }
    let cid = owner
        .acquire_client(Duration::from_millis(200), None)
        .expect("NPU must recover once HMX contention clears");
    assert!(owner.is_dsp_initialized());
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 0);
    owner.unregister_client(cid);
    assert!(!owner.is_dsp_initialized());
}

#[test]
fn case_b_contended_partial_vtcm_always_requests_8mib_retries_and_returns_busy_without_poisoning() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: 2 * 1024 * 1024, // contended probe report!
        probe_hmx_compiled: 1,
        init_status: 0,
        init_vtcm_bytes: 4 * 1024 * 1024, // partial VTCM grant while contended!
        init_hmx_ok: 1,
        init_hmx_step: 0,
        init_hmx_rc: 0,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let err = owner
        .acquire_client(Duration::from_millis(60), None)
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy, "err={err:?}");
    assert!(
        err.message.contains("vtcm=4194304"),
        "missing Case B vtcm diagnostic in busy message: {}",
        err.message
    );
    assert!(!owner.is_poisoned());
    assert!(!owner.is_dsp_initialized());
    {
        let st = state.lock().unwrap();
        assert!(
            st.init_calls >= 2,
            "expected retry loop during Case B contention, got {}",
            st.init_calls
        );
        assert_eq!(
            st.shutdown_calls, st.init_calls,
            "shutdown_dsp must be called on every partial VTCM grant"
        );
        assert!(
            st.req_vtcm_history.iter().all(|&v| v == FULL_VTCM),
            "req_vtcm_bytes must ALWAYS be 8 MiB, never probe.vtcm_avail_bytes: {:?}",
            st.req_vtcm_history
        );
    }

    // Once full 8 MiB is free, acquire succeeds cleanly.
    state.lock().unwrap().init_vtcm_bytes = FULL_VTCM;
    let cid = owner
        .acquire_client(Duration::from_millis(200), None)
        .expect("NPU must recover once full 8 MiB VTCM is free");
    assert!(owner.is_dsp_initialized());
    assert!(!owner.is_poisoned());
    assert_eq!(state.lock().unwrap().last_req_vtcm_bytes, FULL_VTCM);
    owner.unregister_client(cid);
}

#[test]
fn permanent_hardware_incapability_at_load_still_fails_and_poisons() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;

    // (a) probe.vtcm_total_bytes < 8 MiB -> immediate Backend + poisoned.
    {
        let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
            probe_vtcm_total: 4 * 1024 * 1024,
            probe_vtcm_avail: 4 * 1024 * 1024,
            probe_hmx_compiled: 1,
            init_status: 0,
            init_vtcm_bytes: FULL_VTCM,
            init_hmx_ok: 1,
            ..ContentionMockState::default()
        }));
        let owner = NpuOwner::new(
            Box::new(ContentionMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap();
        let err = owner
            .acquire_client(Duration::from_millis(200), None)
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::HardwareFailed, "err={err:?}");
        assert!(owner.is_poisoned());
        assert_eq!(state.lock().unwrap().init_calls, 0);
    }

    // (a2) probe.hmx_compiled == 0 -> immediate Backend + poisoned.
    {
        let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
            probe_vtcm_total: FULL_VTCM,
            probe_vtcm_avail: FULL_VTCM,
            probe_hmx_compiled: 0,
            init_status: 0,
            init_vtcm_bytes: FULL_VTCM,
            init_hmx_ok: 1,
            ..ContentionMockState::default()
        }));
        let owner = NpuOwner::new(
            Box::new(ContentionMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap();
        let err = owner
            .acquire_client(Duration::from_millis(200), None)
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::HardwareFailed, "err={err:?}");
        assert!(owner.is_poisoned());
        assert_eq!(state.lock().unwrap().init_calls, 0);
    }

    // (b) First load (init_count == 0) with status=0, hmx_ok=0, hmx_step=5 -> immediate Backend + poisoned.
    {
        let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
            probe_vtcm_total: FULL_VTCM,
            probe_vtcm_avail: FULL_VTCM,
            probe_hmx_compiled: 1,
            init_status: 0,
            init_vtcm_bytes: FULL_VTCM,
            init_hmx_ok: 0,
            init_hmx_step: 5,
            init_hmx_rc: -1,
            ..ContentionMockState::default()
        }));
        let owner = NpuOwner::new(
            Box::new(ContentionMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap();
        let err = owner
            .acquire_client(Duration::from_millis(200), None)
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::HardwareFailed, "err={err:?}");
        assert!(owner.is_poisoned());
        let st = state.lock().unwrap();
        assert_eq!(st.init_calls, 1);
        assert_eq!(st.shutdown_calls, 1);
    }

    // (b2) status=-4, hmx_step=5/6 -> immediate Backend + poisoned.
    for step in [5u32, 6u32] {
        let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
            probe_vtcm_total: FULL_VTCM,
            probe_vtcm_avail: FULL_VTCM,
            probe_hmx_compiled: 1,
            init_status: -4,
            init_vtcm_bytes: 0,
            init_hmx_ok: 0,
            init_hmx_step: step,
            init_hmx_rc: -1,
            ..ContentionMockState::default()
        }));
        let owner = NpuOwner::new(
            Box::new(ContentionMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap();
        let err = owner
            .acquire_client(Duration::from_millis(200), None)
            .unwrap_err();
        assert_eq!(
            err.status,
            SirenStatus::HardwareFailed,
            "step={step} err={err:?}"
        );
        assert!(owner.is_poisoned(), "step={step}");
        assert_eq!(state.lock().unwrap().init_calls, 1, "step={step}");
    }
}

#[test]
fn contended_fastrpc_ebusy_on_init_retries_as_busy_without_poisoning() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 0,
        init_vtcm_bytes: FULL_VTCM,
        init_hmx_ok: 1,
        init_invoke_err: Some(SirenError::npu_busy(
            "hexagon: init invoke busy rc=0x00000010",
        )),
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let err = owner
        .acquire_client(Duration::from_millis(60), None)
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy, "err={err:?}");
    assert!(
        err.message.contains("0x00000010"),
        "expected FastRPC busy rc in message: {}",
        err.message
    );
    assert!(!owner.is_poisoned());
    assert!(state.lock().unwrap().init_calls >= 2);

    // Clear FastRPC EBUSY -> recovers cleanly.
    state.lock().unwrap().init_invoke_err = None;
    let cid = owner
        .acquire_client(Duration::from_millis(200), None)
        .expect("NPU must recover after FastRPC EBUSY clears");
    assert!(owner.is_dsp_initialized());
    assert!(!owner.is_poisoned());
    owner.unregister_client(cid);
}

#[test]
fn hmx_power_denied_after_prior_init_retries_as_busy_without_poisoning() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 0,
        init_vtcm_bytes: FULL_VTCM,
        init_hmx_ok: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // First init succeeds so init_count > 0.
    let cid = owner
        .acquire_client(Duration::from_millis(200), None)
        .expect("initial acquire must succeed");
    assert!(owner.is_dsp_initialized());
    assert_eq!(owner.dsp_init_count(), 1);
    owner.yield_client(cid).unwrap();
    assert!(!owner.is_dsp_initialized());

    // Subsequent status=-4 hmx_step=5 while contended must be treated as transient Busy.
    {
        let mut st = state.lock().unwrap();
        st.init_status = -4;
        st.init_vtcm_bytes = 0;
        st.init_hmx_ok = 0;
        st.init_hmx_step = 5;
        st.init_hmx_rc = -1;
    }
    let calls_before = state.lock().unwrap().init_calls;
    let busy_err = owner
        .resume_client(cid, Duration::from_millis(60), None)
        .unwrap_err();
    assert_eq!(busy_err.status, SirenStatus::NpuBusy, "err={busy_err:?}");
    assert!(
        busy_err.message.contains("status=-4") && busy_err.message.contains("hmx_step=5"),
        "missing diagnostic in busy message: {}",
        busy_err.message
    );
    assert!(!owner.is_poisoned());
    assert!(state.lock().unwrap().init_calls >= calls_before + 2);

    // Quick probe / init_dsp_once_with_abort also returns Busy without poisoning.
    let q_err = owner
        .acquire_active_lease(cid, siren_hexagon::QUICK_NPU_PROBE_WAIT, None)
        .unwrap_err();
    assert_eq!(q_err.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());
    let once_err = owner.init_dsp_once_with_abort(None).unwrap_err();
    assert_eq!(once_err.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());

    // hmx_step=6 after prior init still poisons permanently as Backend.
    state.lock().unwrap().init_hmx_step = 6;
    let perm_err = owner
        .resume_client(cid, Duration::from_millis(200), None)
        .unwrap_err();
    assert_eq!(
        perm_err.status,
        SirenStatus::HardwareFailed,
        "err={perm_err:?}"
    );
    assert!(owner.is_poisoned());
}

#[test]
fn on_waiting_fires_once_when_busy_less_than_wait_limit_then_succeeds() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        busy_remaining: 3,
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let wait_events = Arc::new(AtomicUsize::new(0));
    let hook = siren_core::family::HardwareWaitHook({
        let c = Arc::clone(&wait_events);
        Arc::new(move || {
            c.fetch_add(1, Ordering::AcqRel);
        })
    });

    let cid = owner
        .acquire_client_with_hook(
            Duration::from_millis(400),
            Duration::from_millis(400),
            true,
            None,
            Some(&hook),
        )
        .expect("must acquire once contention clears inside wait limit");
    assert_eq!(
        wait_events.load(Ordering::Acquire),
        1,
        "on_waiting must fire exactly once at the start of the busy-wait loop"
    );
    assert!(owner.is_dsp_initialized());
    assert!(!owner.is_poisoned());
    owner.unregister_client(cid);

    // Immediate success on attempt #1 must NOT fire on_waiting.
    wait_events.store(0, Ordering::Release);
    let cid2 = owner
        .acquire_client_with_hook(
            Duration::from_millis(400),
            Duration::from_millis(400),
            true,
            None,
            Some(&hook),
        )
        .unwrap();
    assert_eq!(wait_events.load(Ordering::Acquire), 0);
    owner.unregister_client(cid2);
}

#[test]
fn quick_probe_does_not_fire_on_waiting_hook() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        always_busy: true,
        ..LeaseMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let wait_events = Arc::new(AtomicUsize::new(0));
    let hook = siren_core::family::HardwareWaitHook({
        let c = Arc::clone(&wait_events);
        Arc::new(move || {
            c.fetch_add(1, Ordering::AcqRel);
        })
    });

    let err = owner
        .acquire_client_with_hook(
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            Duration::from_millis(400),
            true,
            None,
            Some(&hook),
        )
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert_eq!(wait_events.load(Ordering::Acquire), 0);
    assert!(!owner.is_poisoned());
}

#[test]
fn zero_wait_limit_tries_once_without_waiting_or_firing_hook() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: 0,
        probe_hmx_compiled: 1,
        init_status: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let wait_events = Arc::new(AtomicUsize::new(0));
    let hook = siren_core::family::HardwareWaitHook({
        let c = Arc::clone(&wait_events);
        Arc::new(move || {
            c.fetch_add(1, Ordering::AcqRel);
        })
    });

    let t0 = Instant::now();
    let err = owner
        .acquire_client_with_hook(Duration::ZERO, Duration::ZERO, true, None, Some(&hook))
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert!(t0.elapsed() < Duration::from_millis(100));
    assert_eq!(state.lock().unwrap().init_calls, 1);
    assert_eq!(wait_events.load(Ordering::Acquire), 0);
    assert!(!owner.is_poisoned());
}

#[test]
fn rule8_three_all_free_full_wait_jobs_mark_npu_broken() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // Job 1: NpuBusy, not poisoned
    let err1 = owner
        .acquire_client(Duration::from_millis(40), None)
        .unwrap_err();
    assert_eq!(err1.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);

    // Job 2: NpuBusy, not poisoned
    let err2 = owner
        .acquire_client(Duration::from_millis(40), None)
        .unwrap_err();
    assert_eq!(err2.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 2);

    // Job 3: all memory still reported free -> BROKEN (HardwareFailed + poisoned)
    let err3 = owner
        .acquire_client(Duration::from_millis(40), None)
        .unwrap_err();
    assert_eq!(err3.status, SirenStatus::HardwareFailed);
    assert!(owner.is_poisoned());
    assert_eq!(
        owner.consecutive_all_free_busy_jobs(),
        siren_hexagon::ALL_FREE_BUSY_BROKEN_JOBS
    );
}

#[test]
fn rule8_proven_contention_and_success_reset_all_free_counter() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // Two all-free busy jobs
    for expected in [1u32, 2u32] {
        let err = owner
            .acquire_client(Duration::from_millis(35), None)
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::NpuBusy);
        assert!(!owner.is_poisoned());
        assert_eq!(owner.consecutive_all_free_busy_jobs(), expected);
    }

    // Job 3 observes real VTCM contention (avail < total) -> resets counter, stays NpuBusy!
    state.lock().unwrap().probe_vtcm_avail = FULL_VTCM / 2;
    let err3 = owner
        .acquire_client(Duration::from_millis(35), None)
        .unwrap_err();
    assert_eq!(err3.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 0);

    // One more all-free busy job increments to 1, then success resets to 0.
    state.lock().unwrap().probe_vtcm_avail = FULL_VTCM;
    let err4 = owner
        .acquire_client(Duration::from_millis(35), None)
        .unwrap_err();
    assert_eq!(err4.status, SirenStatus::NpuBusy);
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);

    {
        let mut st = state.lock().unwrap();
        st.init_status = 0;
        st.init_vtcm_bytes = FULL_VTCM;
        st.init_hmx_ok = 1;
    }
    let cid = owner
        .acquire_client(Duration::from_millis(100), None)
        .unwrap();
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 0);
    assert!(!owner.is_poisoned());
    owner.unregister_client(cid);
}

#[test]
fn rule8_quick_probe_promotes_to_full_wait_after_all_free_job() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // Job 1: full-wait all-free -> counter = 1
    assert_eq!(
        owner
            .acquire_client_with_hook(
                Duration::from_millis(50),
                Duration::from_millis(50),
                true,
                None,
                None,
            )
            .unwrap_err()
            .status,
        SirenStatus::NpuBusy
    );
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);

    // Job 2: quick probe while memory still looks free promotes to full wait -> counter = 2
    let err2 = owner
        .acquire_client_with_hook(
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            Duration::from_millis(50),
            true,
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err2.status, SirenStatus::NpuBusy);
    assert!(!owner.is_poisoned());
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 2);

    // Job 3: quick probe again promotes to full wait -> BROKEN
    let err3 = owner
        .acquire_client_with_hook(
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            Duration::from_millis(50),
            true,
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err3.status, SirenStatus::HardwareFailed);
    assert!(owner.is_poisoned());
}

#[test]
fn rule8_disallowed_increment_never_counts_or_promotes_and_wait_limits_are_per_call() {
    const FULL_VTCM: u32 = 8 * 1024 * 1024;
    let state = Arc::new(std::sync::Mutex::new(ContentionMockState {
        probe_vtcm_total: FULL_VTCM,
        probe_vtcm_avail: FULL_VTCM,
        probe_hmx_compiled: 1,
        init_status: 1,
        ..ContentionMockState::default()
    }));
    let owner = NpuOwner::new(
        Box::new(ContentionMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    // Load-time or mid-speak calls (allow_rule8_increment = false) never increment counter.
    for _ in 0..5 {
        let err = owner
            .acquire_client_with_hook(
                Duration::from_millis(30),
                Duration::from_millis(30),
                false,
                None,
                None,
            )
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::NpuBusy);
        assert!(!owner.is_poisoned());
        assert_eq!(owner.consecutive_all_free_busy_jobs(), 0);
    }

    // One real job (allow_rule8_increment = true) bumps counter to 1.
    let err = owner
        .acquire_client_with_hook(
            Duration::from_millis(30),
            Duration::from_millis(30),
            true,
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err.status, SirenStatus::NpuBusy);
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);

    // Mid-speak quick probes (allow_rule8_increment = false) must NOT promote to full wait
    // or increment the counter even when consecutive_all_free_busy_jobs > 0.
    for _ in 0..4 {
        let before_inits = state.lock().unwrap().init_calls;
        let err = owner
            .acquire_client_with_hook(
                siren_hexagon::QUICK_NPU_PROBE_WAIT,
                Duration::from_millis(500),
                false,
                None,
                None,
            )
            .unwrap_err();
        assert_eq!(err.status, SirenStatus::NpuBusy);
        assert_eq!(
            state.lock().unwrap().init_calls - before_inits,
            1,
            "disallowed quick probe must do exactly one try without promoting"
        );
        assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);
        assert!(!owner.is_poisoned());
    }

    // Two logical callers with different per-call full_wait_limit values do not clobber
    // each other: a caller with ZERO full_wait_limit stays single-try even right after a
    // caller with a 500 ms full_wait_limit.
    let before_inits = state.lock().unwrap().init_calls;
    let err_zero = owner
        .acquire_client_with_hook(
            siren_hexagon::QUICK_NPU_PROBE_WAIT,
            Duration::ZERO,
            true,
            None,
            None,
        )
        .unwrap_err();
    assert_eq!(err_zero.status, SirenStatus::NpuBusy);
    assert_eq!(state.lock().unwrap().init_calls - before_inits, 1);
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);
}

#[test]
fn hang_over_3s_returns_timeout_poisons_and_fails_with_hardware_failed() {
    let init_gate = BarrierGate::new();
    let _release = ReleaseGateOnDrop(Arc::clone(&init_gate));
    let owner = NpuOwner::new(
        Box::new(HungOrSlowMock {
            hang_probe: false,
            hang_init: true,
            probe_gate: BarrierGate::new(),
            init_gate,
            probe_entered: BarrierGate::new(),
            init_entered: BarrierGate::new(),
            init_sleep_first: Duration::ZERO,
            init_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
        }),
        siren_hexagon::DEFAULT_NPU_CALL_TIMEOUT,
    )
    .unwrap();

    let t0 = Instant::now();
    let err = owner
        .submit(|t| t.init_dsp_once_raw(&Default::default()))
        .unwrap_err();
    let elapsed = t0.elapsed();
    assert_eq!(err.status, SirenStatus::Timeout);
    assert!(
        elapsed >= Duration::from_secs(3) && elapsed < Duration::from_millis(3_500),
        "elapsed={elapsed:?}"
    );
    assert!(owner.is_poisoned());
    assert!(owner.is_transport_hung());

    let follow = owner.submit(|_| Ok(())).unwrap_err();
    assert_eq!(follow.status, SirenStatus::HardwareFailed);
}

#[test]
fn init_dsp_once_with_abort_does_not_publish_when_poisoned_or_hung_mid_init() {
    // Sub-case 1: another thread calls mark_failed() while init_dsp_once_raw is in flight.
    {
        let init_entered = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let init_release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let shutdown_notify = Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
        let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
            init_entered: Some(Arc::clone(&init_entered)),
            init_release: Some(Arc::clone(&init_release)),
            shutdown_notify: Some(Arc::clone(&shutdown_notify)),
            ..LeaseMockState::default()
        }));
        let owner = Arc::new(
            NpuOwner::new(
                Box::new(LeaseMock {
                    state: Arc::clone(&state),
                }),
                Duration::from_secs(2),
            )
            .unwrap(),
        );
        let owner_t = Arc::clone(&owner);
        let init_handle = thread::spawn(move || owner_t.init_dsp_once_with_abort(None));

        {
            let (mu, cv) = &*init_entered;
            let guard = mu.lock().unwrap();
            let (_g, to) = cv
                .wait_timeout_while(guard, Duration::from_secs(1), |entered| !*entered)
                .unwrap();
            assert!(!to.timed_out(), "timed out waiting for init entry");
        }
        owner.mark_failed();
        {
            let (mu, cv) = &*init_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        let err = init_handle.join().unwrap().unwrap_err();
        assert_eq!(err.status, SirenStatus::HardwareFailed, "err={err:?}");
        assert!(!owner.is_dsp_initialized());
        assert_eq!(owner.dsp_init_count(), 0);
        let (mu, cv) = &*shutdown_notify;
        let guard = mu.lock().unwrap();
        let (g, to) = cv
            .wait_timeout_while(guard, Duration::from_secs(1), |cnt| *cnt == 0)
            .unwrap();
        assert!(
            !to.timed_out() && *g >= 1,
            "shutdown_dsp() was not called after mid-init poison"
        );
    }

    // Sub-case 2: call_timeout expires while init_dsp_once_raw is blocked, then it returns status=0.
    {
        let init_entered = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let init_release = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
        let shutdown_notify = Arc::new((std::sync::Mutex::new(0usize), std::sync::Condvar::new()));
        let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
            init_entered: Some(Arc::clone(&init_entered)),
            init_release: Some(Arc::clone(&init_release)),
            shutdown_notify: Some(Arc::clone(&shutdown_notify)),
            ..LeaseMockState::default()
        }));
        let owner = Arc::new(
            NpuOwner::new(
                Box::new(LeaseMock {
                    state: Arc::clone(&state),
                }),
                Duration::from_millis(80),
            )
            .unwrap(),
        );
        let owner_t = Arc::clone(&owner);
        let init_handle = thread::spawn(move || owner_t.init_dsp_once_with_abort(None));

        {
            let (mu, cv) = &*init_entered;
            let guard = mu.lock().unwrap();
            let (_g, to) = cv
                .wait_timeout_while(guard, Duration::from_secs(1), |entered| !*entered)
                .unwrap();
            assert!(!to.timed_out(), "timed out waiting for init entry");
        }
        let err = init_handle.join().unwrap().unwrap_err();
        assert_eq!(err.status, SirenStatus::Timeout, "err={err:?}");
        {
            let (mu, cv) = &*init_release;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        let (mu, cv) = &*shutdown_notify;
        let guard = mu.lock().unwrap();
        let (g, to) = cv
            .wait_timeout_while(guard, Duration::from_secs(1), |cnt| *cnt == 0)
            .unwrap();
        assert!(
            !to.timed_out() && *g >= 1,
            "shutdown_dsp() was not called after mid-init timeout"
        );
        assert!(!owner.is_dsp_initialized());
        assert_eq!(owner.dsp_init_count(), 0);
    }
}

#[test]
fn init_dsp_once_with_abort_replays_registered_ro_slabs() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState::default()));
    let owner = NpuOwner::new(
        Box::new(LeaseMock {
            state: Arc::clone(&state),
        }),
        Duration::from_secs(2),
    )
    .unwrap();

    let cid = owner
        .acquire_client(Duration::from_millis(200), None)
        .unwrap();
    owner.register_ro_slab(0xDEAD_BEEF_0000, 4096).unwrap();
    assert_eq!(
        state.lock().unwrap().registered_ro,
        vec![(0xDEAD_BEEF_0000, 4096)]
    );

    owner.yield_client(cid).unwrap();
    assert!(!owner.is_dsp_initialized());
    assert!(state.lock().unwrap().registered_ro.is_empty());

    owner.init_dsp_once_with_abort(None).unwrap();
    assert!(owner.is_dsp_initialized());
    assert_eq!(
        state.lock().unwrap().registered_ro,
        vec![(0xDEAD_BEEF_0000, 4096)],
        "init_dsp_once_with_abort must replay registered RO slabs"
    );
}

#[test]
fn init_dsp_once_with_abort_abort_exits_busy_retry_loop_promptly() {
    let state = Arc::new(std::sync::Mutex::new(LeaseMockState {
        always_busy: true,
        busy_sleep: Duration::from_millis(2),
        ..LeaseMockState::default()
    }));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(LeaseMock {
                state: Arc::clone(&state),
            }),
            Duration::from_secs(2),
        )
        .unwrap(),
    );

    let sig = RouteAbortSignal::new();
    let sig_t = Arc::clone(&sig);
    let trigger_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        sig_t.trigger();
    });

    let t0 = Instant::now();
    let err = owner.init_dsp_once_with_abort(Some(&sig)).unwrap_err();
    let call_elapsed = t0.elapsed();
    trigger_thread.join().unwrap();
    assert_eq!(err.status, SirenStatus::Cancelled, "err={err:?}");
    assert!(!owner.is_poisoned());
    assert!(
        call_elapsed < Duration::from_millis(120),
        "expected prompt cancel, got {call_elapsed:?}"
    );

    // Owner thread must also exit the busy retry loop promptly (well before 21 retries).
    let t_submit = Instant::now();
    owner.submit(|_| Ok(())).unwrap();
    let owner_drain_elapsed = t_submit.elapsed();
    let calls = state.lock().unwrap().init_calls;
    assert!(
        owner_drain_elapsed < Duration::from_millis(60),
        "owner thread stayed stuck in busy retry loop for {owner_drain_elapsed:?} (init_calls={calls})"
    );
    assert!(
        calls < 10,
        "expected retry loop to abort well before 21 retries, got init_calls={calls}"
    );
    assert!(!owner.is_poisoned());
}
