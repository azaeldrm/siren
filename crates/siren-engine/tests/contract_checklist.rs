// SPDX-License-Identifier: MIT

//! Draft 6 Section 8 shared engine contract checklist tests.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::error::{SirenError, SirenStatus};
use siren_core::family::{Phone, Route};
use siren_engine::engine::{DEFAULT_NPU_WAIT_MS, Engine, EngineConfig, MAX_JOB_ID, SpeakRequest};
use siren_engine::events::{HardwareEvent, HardwareEventType, HardwareReason};
use siren_engine::fake_family::{
    FakeHooks, FakeModelConfig, FakeModelDir, FakeRouteBehavior, ScopedFakeHooks,
    expected_fake_audio, make_unique_model_id,
};
use siren_hexagon::wire::{
    SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE, SIREN_DSP_METHOD_SHUTDOWN,
    SIREN_DSP_WIRE_VER, SirenDspInitOut, SirenDspProbeOut, as_bytes,
};
use siren_hexagon::{DspSlab, DspTransport, NpuOwner, SlabMapMode};

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

fn auto_config(dir: &FakeModelDir) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        ..Default::default()
    }
}

fn cpu_config(dir: &FakeModelDir) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Cpu,
        phone_override: Some(full_phone()),
        ..Default::default()
    }
}

fn record_events(engine: &Engine) -> Arc<Mutex<Vec<HardwareEvent>>> {
    let events = Arc::new(Mutex::new(Vec::new()));
    let ev_cb = Arc::clone(&events);
    engine.set_hardware_listener(Some(Arc::new(move |ev| {
        ev_cb.lock().unwrap().push(*ev);
    })));
    events
}

fn wait_for_event<F>(events: &Arc<Mutex<Vec<HardwareEvent>>>, predicate: F) -> Vec<HardwareEvent>
where
    F: Fn(&[HardwareEvent]) -> bool,
{
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        {
            let snap = events.lock().unwrap().clone();
            if predicate(&snap) {
                return snap;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for hardware event; got {:?}",
            *events.lock().unwrap()
        );
        thread::sleep(Duration::from_millis(5));
    }
}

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

struct PartialGrantTransport {
    /// 0 = free, 1 = missing HMX (hmx_ok=0), 2 = partial VTCM (4 MiB), 3 = power vote failure.
    mode: Arc<AtomicUsize>,
    init_calls: Arc<AtomicUsize>,
    shutdown_calls: Arc<AtomicUsize>,
}

impl DspTransport for PartialGrantTransport {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: SlabMapMode,
    ) -> siren_core::SirenResult<Box<dyn DspSlab>> {
        Ok(Box::new(DummySlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(
        &self,
        method: u32,
        _ins: &[&[u8]],
        outs: &mut [&mut [u8]],
    ) -> siren_core::SirenResult<()> {
        const FULL_VTCM: u32 = 8 * 1024 * 1024;
        match method {
            SIREN_DSP_METHOD_PROBE => {
                let avail = if self.mode.load(Ordering::Acquire) == 2 {
                    2 * 1024 * 1024
                } else {
                    FULL_VTCM
                };
                let out = SirenDspProbeOut {
                    magic: SIREN_DSP_MAGIC,
                    wire_ver: SIREN_DSP_WIRE_VER,
                    dsp_arch: 75,
                    vtcm_total_bytes: FULL_VTCM,
                    vtcm_avail_bytes: avail,
                    hmx_compiled: 1,
                    ..SirenDspProbeOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
                Ok(())
            }
            SIREN_DSP_METHOD_INIT => {
                self.init_calls.fetch_add(1, Ordering::AcqRel);
                let out = match self.mode.load(Ordering::Acquire) {
                    1 => SirenDspInitOut {
                        status: 0,
                        hmx_ok: 0,
                        vtcm_bytes: FULL_VTCM,
                        hmx_step: 8,
                        hmx_rc: -1,
                        ..SirenDspInitOut::default()
                    },
                    2 => SirenDspInitOut {
                        status: 0,
                        hmx_ok: 1,
                        vtcm_bytes: 4 * 1024 * 1024,
                        hmx_step: 0,
                        hmx_rc: 0,
                        ..SirenDspInitOut::default()
                    },
                    3 => SirenDspInitOut {
                        status: 1, // VTCM/HMX/power vote busy
                        hmx_ok: 0,
                        vtcm_bytes: 0,
                        hmx_step: 5,
                        hmx_rc: -1,
                        ..SirenDspInitOut::default()
                    },
                    _ => SirenDspInitOut {
                        status: 0,
                        hmx_ok: 1,
                        vtcm_bytes: FULL_VTCM,
                        hmx_step: 0,
                        hmx_rc: 0,
                        ..SirenDspInitOut::default()
                    },
                };
                outs[0].copy_from_slice(as_bytes(&out));
                Ok(())
            }
            SIREN_DSP_METHOD_SHUTDOWN => {
                self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn is_host_sim(&self) -> bool {
        false
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

/// Checklist (a) & (b): partial grant without HMX, partial VTCM, and power vote failure
/// are all treated as BUSY (released, never poisoned, fallback to GPU, NPU stays preferred).
#[test]
fn checklist_ab_partial_grants_are_busy_and_release() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId};

    for (label, mode_val) in [
        ("missing_hmx", 1usize),
        ("partial_vtcm", 2usize),
        ("power_vote_fail", 3usize),
    ] {
        let mode = Arc::new(AtomicUsize::new(mode_val));
        let init_calls = Arc::new(AtomicUsize::new(0));
        let shutdown_calls = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(
            NpuOwner::new(
                Box::new(PartialGrantTransport {
                    mode: Arc::clone(&mode),
                    init_calls: Arc::clone(&init_calls),
                    shutdown_calls: Arc::clone(&shutdown_calls),
                }),
                DEFAULT_NPU_CALL_TIMEOUT,
            )
            .expect("create NpuOwner"),
        );
        let client_id = NpuClientId(1);

        let model_id = make_unique_model_id(&format!("chk-ab-{label}"));
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new({
                let o = Arc::clone(&owner);
                move |route, wait| {
                    if route != Route::Npu {
                        return Ok(());
                    }
                    let limit = wait.unwrap_or(Duration::from_millis(80));
                    o.acquire_active_lease_with_cancel(client_id, limit, None, None)
                }
            })),
            on_speak_end_hook: Some(Arc::new({
                let o = Arc::clone(&owner);
                move |route| {
                    if route == Route::Npu {
                        let _ = o.release_active_lease(client_id);
                    }
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "chk_ab");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        let events = record_events(&engine);

        let (st, res) = engine.speak(&SpeakRequest::new("one two.", 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok, "{label}");
        assert_eq!(res.route, Route::Gpu, "{label}");
        assert!(res.fell_back, "{label}");
        assert_eq!(res.fallback_reason, HardwareReason::NpuBusy, "{label}");
        assert_eq!(engine.active_route(), Route::Npu, "{label}");
        assert!(!owner.is_poisoned(), "{label}: BUSY must never poison NPU");
        if mode_val != 3 {
            assert_eq!(
                shutdown_calls.load(Ordering::Acquire),
                init_calls.load(Ordering::Acquire),
                "{label}: partial grant must release immediately"
            );
        }

        let snap = wait_for_event(&events, |evs| {
            evs.iter()
                .any(|e| e.event_type == HardwareEventType::FellBack)
        });
        assert!(
            snap.iter().any(|e| {
                e.event_type == HardwareEventType::FellBack
                    && e.route == Route::Gpu
                    && e.reason == HardwareReason::NpuBusy
            }),
            "{label}: missing FELL_BACK event: {snap:?}"
        );
    }
}

/// Checklist (c): busy for less than `npu_wait_ms` emits WAITING and succeeds on NPU
/// with `hardware_wait_ms > 0` and `fell_back == false`.
#[test]
fn checklist_c_busy_shorter_than_wait_limit_succeeds_on_npu() {
    let model_id = make_unique_model_id("chk-c-short-busy");
    let slot: Arc<Mutex<Option<Arc<FakeHooks>>>> = Arc::new(Mutex::new(None));
    let slot_cb = Arc::clone(&slot);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu {
                if let Some(ref h) = *slot_cb.lock().unwrap() {
                    h.fire_waiting_hook();
                }
                thread::sleep(Duration::from_millis(60));
            }
            Ok(())
        })),
        ..Default::default()
    });
    *slot.lock().unwrap() = Some(Arc::clone(&hooks));
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_c");
    let mut cfg = auto_config(&dir);
    cfg.npu_wait_ms = 500;
    let engine = Engine::load(cfg).expect("load").engine;
    let events = record_events(&engine);

    let (st, res) = engine.speak(&SpeakRequest::new("one two.", 7), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.job, 7);
    assert_eq!(res.route, Route::Npu);
    assert!(!res.fell_back);
    assert_eq!(res.fallback_reason, HardwareReason::None);
    assert!(
        res.hardware_wait_ms >= 50.0,
        "hardware_wait_ms={}",
        res.hardware_wait_ms
    );

    let snap = wait_for_event(&events, |evs| !evs.is_empty());
    assert_eq!(snap[0].event_type, HardwareEventType::Waiting);
    assert_eq!(snap[0].route, Route::Npu);
    assert_eq!(snap[0].reason, HardwareReason::NpuBusy);
    assert_eq!(snap[0].job, 7);
}

/// Checklist (d): busy longer than `npu_wait_ms` -> job 1 emits WAITING + FELL_BACK(NPU_BUSY)
/// on GPU with `active_route() == Npu`; once free, job 2 returns to NPU with RETURNED(NPU).
#[test]
fn checklist_d_busy_then_free_falls_back_and_returns_without_reload() {
    let model_id = make_unique_model_id("chk-d-busy-return");
    let busy = Arc::new(AtomicBool::new(true));
    let slot: Arc<Mutex<Option<Arc<FakeHooks>>>> = Arc::new(Mutex::new(None));
    let busy_cb = Arc::clone(&busy);
    let slot_cb = Arc::clone(&slot);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && busy_cb.load(Ordering::Acquire) {
                if let Some(ref h) = *slot_cb.lock().unwrap() {
                    h.fire_waiting_hook();
                }
                thread::sleep(Duration::from_millis(30));
                return Err(SirenError::npu_busy("npu: still busy"));
            }
            Ok(())
        })),
        ..Default::default()
    });
    *slot.lock().unwrap() = Some(Arc::clone(&hooks));
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_d");
    let mut cfg = auto_config(&dir);
    cfg.npu_wait_ms = 50;
    assert_eq!(EngineConfig::default().npu_wait_ms, DEFAULT_NPU_WAIT_MS);
    assert_eq!(EngineConfig::default().threads, 0);
    let engine = Engine::load(cfg).expect("load").engine;
    let events = record_events(&engine);

    let text = "one two three.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Job 1: busy -> falls back to GPU, active_route() stays Npu.
    let mut pcm1 = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 10), |c| {
        pcm1.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.job, 10);
    assert_eq!(res1.route, Route::Gpu);
    assert!(res1.fell_back);
    assert_eq!(res1.fallback_reason, HardwareReason::NpuBusy);
    assert!(res1.hardware_wait_ms >= 20.0);
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(pcm1, expected);

    // Free NPU -> job 2 returns to NPU with no reload.
    busy.store(false, Ordering::Release);
    let mut pcm2 = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 11), |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.job, 11);
    assert_eq!(res2.route, Route::Npu);
    assert!(!res2.fell_back);
    assert_eq!(res2.fallback_reason, HardwareReason::None);
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(hooks.open_count(Route::Npu), 1);
    assert_eq!(pcm2, expected);

    let snap = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Returned)
    });
    let types: Vec<_> = snap.iter().map(|e| e.event_type).collect();
    assert_eq!(
        types,
        vec![
            HardwareEventType::Waiting,
            HardwareEventType::FellBack,
            HardwareEventType::Returned,
        ],
        "unexpected event order: {snap:?}"
    );
    assert_eq!(snap[1].route, Route::Gpu);
    assert_eq!(snap[1].reason, HardwareReason::NpuBusy);
    assert_eq!(snap[2].route, Route::Npu);
    assert_eq!(snap[2].reason, HardwareReason::None);
}

/// Checklist (e): hang over 3 s emits NPU_DROPPED and updates active_route().
/// Forced NPU reports route=Npu and fails subsequent jobs with HardwareFailed.
#[test]
fn checklist_e_hang_over_3s_emits_npu_dropped() {
    let default_cfg = EngineConfig::default();
    assert_eq!(default_cfg.npu_call_timeout, Duration::from_secs(3));

    // AUTO mode: NPU hangs -> falls back to GPU, emits NPU_DROPPED(route=Gpu).
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("chk-e-hang-auto"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_at_step: 1,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "chk_e_auto");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        let events = record_events(&engine);

        let t0 = Instant::now();
        let (st, res) = engine.speak(&SpeakRequest::new("zero one two.", 20), |_| 1);
        assert!(t0.elapsed() >= Duration::from_secs(3));
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert!(res.fell_back);
        assert_eq!(res.fallback_reason, HardwareReason::NpuFailed);
        assert_eq!(engine.active_route(), Route::Gpu);

        let snap = wait_for_event(&events, |evs| {
            evs.iter()
                .any(|e| e.event_type == HardwareEventType::NpuDropped)
        });
        assert!(snap.iter().any(|e| {
            e.event_type == HardwareEventType::NpuDropped
                && e.route == Route::Gpu
                && e.reason == HardwareReason::NpuFailed
        }));
    }

    // Forced NPU mode: NPU hangs -> emits NPU_DROPPED(route=Npu); next job fails with HardwareFailed.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("chk-e-hang-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_at_step: 1,
                call_timeout_ms: 80,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "chk_e_forced");
        let engine = Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Npu,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(80),
            ..Default::default()
        })
        .expect("load")
        .engine;
        let events = record_events(&engine);

        let (st1, _) = engine.speak(&SpeakRequest::new("zero one two.", 21), |_| 1);
        assert_eq!(st1, SirenStatus::Timeout);
        assert_eq!(engine.active_route(), Route::Npu);

        let snap = wait_for_event(&events, |evs| {
            evs.iter()
                .any(|e| e.event_type == HardwareEventType::NpuDropped)
        });
        assert!(snap.iter().any(|e| {
            e.event_type == HardwareEventType::NpuDropped
                && e.route == Route::Npu
                && e.reason == HardwareReason::NpuFailed
        }));

        let (st2, _) = engine.speak(&SpeakRequest::new("after drop.", 22), |_| 1);
        assert_eq!(st2, SirenStatus::HardwareFailed);
    }
}

/// Checklist (f): busy at load keeps active_route()==Npu in AUTO and promotes on next job
/// with RETURNED; forced NPU fails load with NpuBusy.
#[test]
fn checklist_f_busy_at_load_auto_and_forced() {
    let model_id = make_unique_model_id("chk-f-busy-load");
    let busy = Arc::new(AtomicBool::new(true));
    let b = Arc::clone(&busy);
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && b.load(Ordering::Acquire) {
                Err(SirenError::npu_busy("npu: held at load"))
            } else {
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_f");

    // Forced NPU fails load with NpuBusy.
    let err = match Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(full_phone()),
        ..Default::default()
    }) {
        Ok(_) => panic!("forced NPU must fail with NpuBusy"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::NpuBusy);

    // AUTO loads GPU fallback with NPU untried (active_route() == Npu).
    let engine = Engine::load(auto_config(&dir)).expect("auto load").engine;
    assert_eq!(engine.active_route(), Route::Npu);
    let events = record_events(&engine);

    busy.store(false, Ordering::Release);
    let (st, res) = engine.speak(&SpeakRequest::new("hello.", 1), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Npu);
    assert!(!res.fell_back);
    assert_eq!(engine.active_route(), Route::Npu);

    let snap = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Returned)
    });
    assert!(
        snap.iter()
            .any(|e| { e.event_type == HardwareEventType::Returned && e.route == Route::Npu })
    );
}

/// Checklist (g): yield while idle, mid-job, twice (single YIELDED), timeout_ms=0 from inside
/// on_audio (returns Timeout, pauses at safe point, emits YIELDED), timeout_ms>0 from inside
/// on_audio fails with InvalidUse, and resume_hardware() never blocks.
#[test]
fn checklist_g_yield_variants_and_nonblocking_resume() {
    let model_id = make_unique_model_id("chk-g-yield");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_g");
    let engine = Arc::new(Engine::load(cpu_config(&dir)).expect("load").engine);
    let events = record_events(&engine);

    // Idle yield twice -> single YIELDED event.
    assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
    assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
    assert!(engine.is_hardware_yielded());
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert!(!engine.is_hardware_yielded());

    let snap = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Resumed)
    });
    assert_eq!(
        snap.iter()
            .filter(|e| e.event_type == HardwareEventType::Yielded)
            .count(),
        1
    );
    assert_eq!(
        snap.iter()
            .filter(|e| e.event_type == HardwareEventType::Resumed)
            .count(),
        1
    );

    // From inside on_audio: timeout_ms > 0 -> InvalidUse; timeout_ms == 0 -> Timeout + pauses.
    events.lock().unwrap().clear();
    let cb_yield_gt0 = Arc::new(Mutex::new(None));
    let cb_yield_0 = Arc::new(Mutex::new(None));
    let gt0_slot = Arc::clone(&cb_yield_gt0);
    let z_slot = Arc::clone(&cb_yield_0);
    let eng_cb = Arc::clone(&engine);
    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let mut idx = 0usize;
        eng_spk.speak(&SpeakRequest::new("one two three four", 33), |_| {
            if idx == 0 {
                *gt0_slot.lock().unwrap() = Some(eng_cb.yield_hardware(50));
                *z_slot.lock().unwrap() = Some(eng_cb.yield_hardware(0));
            }
            idx += 1;
            1
        })
    });

    // Wait for YIELDED event from the deferred safe point, then resume without blocking.
    wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Yielded)
    });
    assert_eq!(*cb_yield_gt0.lock().unwrap(), Some(SirenStatus::InvalidUse));
    assert_eq!(*cb_yield_0.lock().unwrap(), Some(SirenStatus::Timeout));
    assert!(engine.is_hardware_yielded());
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert!(!engine.is_hardware_yielded());

    let (st, res) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.job, 33);
}

/// Checklist (h): cancel(0) and cancel(job) while yielded end the job with Cancelled
/// and do NOT clear is_hardware_yielded().
#[test]
fn checklist_h_cancel_while_yielded_preserves_yield() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("chk-h-cancel-yield"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_h");
    let engine = Arc::new(Engine::load(cpu_config(&dir)).expect("load").engine);
    let events = record_events(&engine);

    for cancel_arg in [0i64, 55i64] {
        assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
        assert!(engine.is_hardware_yielded());

        let eng_spk = Arc::clone(&engine);
        let speaker =
            thread::spawn(move || eng_spk.speak(&SpeakRequest::new("hello world", 55), |_| 1));
        let dl = Instant::now() + Duration::from_secs(2);
        while !engine.is_speaking() && Instant::now() < dl {
            thread::yield_now();
        }
        engine.cancel(cancel_arg);
        let (st, _) = speaker.join().unwrap();
        assert_eq!(st, SirenStatus::Cancelled, "cancel_arg={cancel_arg}");
        assert!(
            engine.is_hardware_yielded(),
            "cancel({cancel_arg}) must NOT clear active yield"
        );
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    }
    wait_for_event(&events, |evs| !evs.is_empty());
}

/// Checklist (h2, Draft 7): multi-sentence speak falls back to GPU on sentence 0,
/// then re-promotes back to NPU at a sentence boundary once the interval elapses,
/// emitting FELL_BACK followed by RETURNED with intact audio and text ranges.
#[test]
fn checklist_h2_mid_speak_npu_repromotion_at_sentence_boundary() {
    use siren_core::sentences::split_sentences;
    use siren_engine::engine::DEFAULT_MID_SPEAK_PROMOTE_INTERVAL;

    assert_eq!(DEFAULT_MID_SPEAK_PROMOTE_INTERVAL, Duration::from_secs(5));

    let model_id = make_unique_model_id("chk-h2-mid-promote");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                return Err(SirenError::npu_busy("npu: busy on sentence 0"));
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_h2");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    engine.set_mid_speak_promote_interval(Duration::from_millis(20));
    let events = record_events(&engine);

    let text = "First sentence here. Second sentence follows. Third sentence ends.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let spans = split_sentences(text);

    let mut pcm = Vec::new();
    let mut seg_ranges = Vec::new();
    let (st, res) = engine.speak(&SpeakRequest::new(text, 88), |c| {
        pcm.extend_from_slice(c.samples);
        if c.segment_end {
            seg_ranges.push((c.segment, c.text_start, c.text_end));
            if c.segment == 0 {
                // Free NPU and let the short test interval elapse before sentence 1 starts.
                npu_busy.store(false, Ordering::Release);
                thread::sleep(Duration::from_millis(30));
            }
        }
        1
    });

    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.job, 88);
    assert_eq!(res.route, Route::Npu);
    assert!(res.fell_back);
    assert_eq!(res.fallback_reason, HardwareReason::NpuBusy);
    assert_eq!(res.text_done, text.len());
    assert_eq!(pcm, expected);
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(hooks.open_count(Route::Npu), 1);
    assert_eq!(seg_ranges.len(), spans.len());
    for (i, (&(seg, start, end), &sp)) in seg_ranges.iter().zip(spans.iter()).enumerate() {
        assert_eq!(seg, i as i32);
        assert_eq!((start, end), (sp.start, sp.end));
    }

    let snap = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Returned)
    });
    let fell_idx = snap
        .iter()
        .position(|e| {
            e.event_type == HardwareEventType::FellBack
                && e.route == Route::Gpu
                && e.reason == HardwareReason::NpuBusy
        })
        .expect("missing FELL_BACK");
    let ret_idx = snap
        .iter()
        .position(|e| {
            e.event_type == HardwareEventType::Returned
                && e.route == Route::Npu
                && e.reason == HardwareReason::None
        })
        .expect("missing RETURNED");
    assert!(
        fell_idx < ret_idx,
        "FELL_BACK must precede RETURNED: {snap:?}"
    );
}

/// Checklist (i): shutdown() while yielded completes cleanly and delivers ZERO events afterwards.
#[test]
fn checklist_i_shutdown_delivers_no_events_after_return() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("chk-i-shutdown"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_i");
    let engine = Arc::new(Engine::load(cpu_config(&dir)).expect("load").engine);
    let delivered = Arc::new(AtomicUsize::new(0));
    let shut_done = Arc::new(AtomicBool::new(false));
    let after_count = Arc::new(AtomicUsize::new(0));
    let d = Arc::clone(&delivered);
    let sd = Arc::clone(&shut_done);
    let ac = Arc::clone(&after_count);
    engine.set_hardware_listener(Some(Arc::new(move |_| {
        d.fetch_add(1, Ordering::AcqRel);
        if sd.load(Ordering::Acquire) {
            ac.fetch_add(1, Ordering::AcqRel);
        }
        thread::sleep(Duration::from_millis(40));
    })));

    assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
    let eng_spk = Arc::clone(&engine);
    let speaker =
        thread::spawn(move || eng_spk.speak(&SpeakRequest::new("one two three", 77), |_| 1));
    let dl = Instant::now() + Duration::from_secs(2);
    while !engine.is_speaking() && Instant::now() < dl {
        thread::yield_now();
    }

    engine.shutdown();
    shut_done.store(true, Ordering::Release);
    let _ = speaker.join().unwrap();
    // Attempts after shutdown must never deliver.
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    thread::sleep(Duration::from_millis(60));
    assert_eq!(after_count.load(Ordering::Acquire), 0);
}

/// Checklist (j): slow listener does NOT delay speak(); panicking listener does NOT break speak()
/// or stop subsequent events.
#[test]
fn checklist_j_slow_and_panicking_listener_isolated() {
    // Slow listener (150 ms sleep per event) must not delay speak().
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("chk-j-slow"),
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "chk_j_slow");
        let engine = Engine::load(cpu_config(&dir)).expect("load").engine;
        let seen = Arc::new(AtomicUsize::new(0));
        let s = Arc::clone(&seen);
        engine.set_hardware_listener(Some(Arc::new(move |_| {
            s.fetch_add(1, Ordering::AcqRel);
            thread::sleep(Duration::from_millis(150));
        })));

        assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);

        let t0 = Instant::now();
        let (st, _) = engine.speak(&SpeakRequest::new("fast audio.", 1), |_| 1);
        let elapsed = t0.elapsed();
        assert_eq!(st, SirenStatus::Ok);
        assert!(
            elapsed < Duration::from_millis(120),
            "slow listener delayed speak(): {elapsed:?}"
        );
        let dl = Instant::now() + Duration::from_secs(2);
        while seen.load(Ordering::Acquire) < 2 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(seen.load(Ordering::Acquire), 2);
    }

    // Panicking listener must not crash speak() or stop subsequent events.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("chk-j-panic"),
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "chk_j_panic");
        let engine = Engine::load(cpu_config(&dir)).expect("load").engine;
        let calls = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        engine.set_hardware_listener(Some(Arc::new(move |_| {
            if c.fetch_add(1, Ordering::AcqRel) == 0 {
                panic!("boom inside hardware listener");
            }
        })));

        assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        let (st, _) = engine.speak(&SpeakRequest::new("still works.", 2), |_| 1);
        assert_eq!(st, SirenStatus::Ok);

        let dl = Instant::now() + Duration::from_secs(2);
        while calls.load(Ordering::Acquire) < 2 && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(calls.load(Ordering::Acquire), 2);
    }
}

/// Checklist (k): stop=0 returns Ok+stopped, cancel(0) returns Cancelled, concurrent speak
/// returns EngineBusy, invalid job IDs return InvalidUse, and all status codes 1..=12 roundtrip.
#[test]
fn checklist_k_errors_stop_cancel_and_status_numbers() {
    for code in 0..=12 {
        let st = SirenStatus::from_i32(code).expect("status code must exist");
        assert_eq!(st as i32, code);
        assert!(!st.as_str().is_empty());
    }
    assert_eq!(SirenStatus::InvalidUse as i32, 1);
    assert_eq!(SirenStatus::OutOfMemory as i32, 2);
    assert_eq!(SirenStatus::ModelInvalid as i32, 3);
    assert_eq!(SirenStatus::HardwareFailed as i32, 4);
    assert_eq!(SirenStatus::NpuBusy as i32, 5);
    assert_eq!(SirenStatus::EngineBusy as i32, 6);
    assert_eq!(SirenStatus::Cancelled as i32, 7);
    assert_eq!(SirenStatus::Timeout as i32, 8);
    assert_eq!(SirenStatus::Input as i32, 9);
    assert_eq!(SirenStatus::InputTooLong as i32, 10);
    assert_eq!(SirenStatus::Permission as i32, 11);
    assert_eq!(SirenStatus::Internal as i32, 12);

    let model_id = make_unique_model_id("chk-k-misc");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_cb = Arc::clone(&gate);
    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_r, step| {
            if step == 1 {
                let (mu, cv) = &*gate_cb;
                let mut s = mu.lock().unwrap();
                s.0 = true;
                cv.notify_all();
                while !s.1 {
                    s = cv.wait(s).unwrap();
                }
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);
    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "chk_k");
    let engine = Arc::new(Engine::load(cpu_config(&dir)).expect("load").engine);

    // Invalid job IDs.
    for bad_job in [-5i64, 0, MAX_JOB_ID + 1, i64::MAX] {
        let mut detail = String::new();
        let res = engine.speak_into_detailed(&SpeakRequest::new("hi.", bad_job), |_| 1, |_| {});
        let err = res.expect_err("bad job id must fail");
        detail.push_str(&err.message);
        assert_eq!(err.status, SirenStatus::InvalidUse, "job={bad_job}");
        assert!(!detail.is_empty());
    }

    // threads=0 resolves internally; threads>8 or <0 fails with InvalidUse.
    for bad_threads in [-1, 9] {
        let mut cfg = cpu_config(&dir);
        cfg.threads = bad_threads;
        match Engine::load(cfg) {
            Ok(_) => panic!("threads={bad_threads} must fail"),
            Err(err) => assert_eq!(err.status, SirenStatus::InvalidUse),
        }
    }
    // npu_wait_ms < 0 fails with InvalidUse.
    {
        let mut cfg = cpu_config(&dir);
        cfg.npu_wait_ms = -1;
        match Engine::load(cfg) {
            Ok(_) => panic!("npu_wait_ms=-1 must fail"),
            Err(err) => assert_eq!(err.status, SirenStatus::InvalidUse),
        }
    }

    // Listener returning 0 stops normally with Ok + stopped=true.
    let (st, res) = engine.speak(&SpeakRequest::new("one two three.", 100), |_| 0);
    assert_eq!(st, SirenStatus::Ok);
    assert!(res.stopped);
    assert_eq!(res.job, 100);

    // Concurrent speak returns EngineBusy; cancel(0) cancels active job with Cancelled.
    let eng_spk = Arc::clone(&engine);
    let speaker =
        thread::spawn(move || eng_spk.speak(&SpeakRequest::new("one two three.", 101), |_| 1));
    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, to) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!to.timed_out() && after.0);
    }
    let (st_busy, _) = engine.speak(&SpeakRequest::new("blocked.", 102), |_| 1);
    assert_eq!(st_busy, SirenStatus::EngineBusy);
    engine.cancel(0);
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    let (st_cancel, _) = speaker.join().unwrap();
    assert_eq!(st_cancel, SirenStatus::Cancelled);
}

/// Draft 9: per-job route (`GPU`/`CPU`) never probes/waits for NPU, reports `fell_back=false`,
/// emits no `FELL_BACK`/`RETURNED`/`WAITING`, keeps `active_route()==Npu`, skips 5 s retry,
/// returns to NPU on the next `AUTO` job without reload (no spurious `RETURNED`), and honors
/// `prepare(GPU)`, `prepare(AUTO)`, and the 60 s explicit idle timeout.
#[test]
fn draft9_per_job_route_and_prepare_lifecycle() {
    use siren_engine::engine::DEFAULT_EXPLICIT_ROUTE_IDLE_TIMEOUT;

    assert_eq!(DEFAULT_EXPLICIT_ROUTE_IDLE_TIMEOUT, Duration::from_secs(60));

    let model_id = make_unique_model_id("draft9-route-per-job");
    let npu_starts = Arc::new(AtomicUsize::new(0));
    let ns = Arc::clone(&npu_starts);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu {
                ns.fetch_add(1, Ordering::AcqRel);
                return Err(SirenError::npu_busy(
                    "npu: should never be probed on explicit GPU/CPU",
                ));
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft9_gpu");
    let engine = Engine::load(auto_config(&dir)).expect("load auto").engine;
    engine.set_mid_speak_promote_interval(Duration::from_millis(1));
    let events = record_events(&engine);

    let text = "First sentence here. Second sentence follows. Third sentence ends.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Explicit GPU job never probes/waits for NPU, sets fell_back=false, active_route()==Npu.
    let mut gpu_req = SpeakRequest::new(text, 1);
    gpu_req.route = Route::Gpu;
    let mut pcm = Vec::new();
    let (st, res) = engine.speak(&gpu_req, |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert!(!res.fell_back);
    assert_eq!(res.fallback_reason, HardwareReason::None);
    assert_eq!(res.hardware_wait_ms, 0.0);
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(npu_starts.load(Ordering::Acquire), 0);
    assert_eq!(pcm, expected);
    assert_eq!(hooks.open_count(Route::Gpu), 1);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);

    // prepare(AUTO) drops the extra GPU copy immediately.
    engine.prepare(Route::Auto).expect("prepare AUTO");
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
    assert_eq!(hooks.live_workers(Route::Npu), 1);
    assert_eq!(engine.active_route(), Route::Npu);

    // prepare(GPU) preloads GPU so the first GPU job loads nothing.
    engine.prepare(Route::Gpu).expect("prepare GPU");
    assert_eq!(hooks.open_count(Route::Gpu), 2);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);
    assert_eq!(engine.active_route(), Route::Npu);

    let mut gpu_req2 = SpeakRequest::new("quick check.", 2);
    gpu_req2.route = Route::Gpu;
    let (st2, res2) = engine.speak(&gpu_req2, |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Gpu);
    assert!(!res2.fell_back);
    assert_eq!(
        hooks.open_count(Route::Gpu),
        2,
        "prepare(GPU) must avoid load on first job"
    );
    assert_eq!(npu_starts.load(Ordering::Acquire), 0);

    // Explicit 60 s idle timeout (shortened via test setter) drops the extra copy.
    engine.set_explicit_route_idle_timeout(Duration::from_millis(80));
    let mut gpu_req3 = SpeakRequest::new("arm short timer.", 3);
    gpu_req3.route = Route::Gpu;
    let (st3, _) = engine.speak(&gpu_req3, |_| 1);
    assert_eq!(st3, SirenStatus::Ok);
    let drop_dl = Instant::now() + Duration::from_secs(2);
    while hooks.live_workers(Route::Gpu) > 0 && Instant::now() < drop_dl {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
    assert_eq!(hooks.live_workers(Route::Npu), 1);

    // Next AUTO job gets NPU without reload and emits NO spurious RETURNED/FELL_BACK/WAITING.
    let mut auto_hooks_model = FakeModelConfig {
        model_id: make_unique_model_id("draft9-auto-return"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    auto_hooks_model.route_behaviors.clear();
    let hooks2 = Arc::new(FakeHooks::default());
    let _scoped2 = ScopedFakeHooks::new(auto_hooks_model.model_id.clone(), Arc::clone(&hooks2));
    let dir2 = FakeModelDir::new(&auto_hooks_model, "draft9_return");
    let engine2 = Engine::load(auto_config(&dir2)).expect("load auto2").engine;
    let events2 = record_events(&engine2);
    let mut gr = SpeakRequest::new("explicit gpu.", 10);
    gr.route = Route::Gpu;
    assert_eq!(engine2.speak(&gr, |_| 1).0, SirenStatus::Ok);
    assert_eq!(hooks2.live_workers(Route::Gpu), 1);
    let (sta, resa) = engine2.speak(&SpeakRequest::new("back to auto.", 11), |_| 1);
    assert_eq!(sta, SirenStatus::Ok);
    assert_eq!(resa.route, Route::Npu);
    assert!(!resa.fell_back);
    assert_eq!(hooks2.open_count(Route::Npu), 1);
    assert_eq!(hooks2.live_workers(Route::Gpu), 0);
    thread::sleep(Duration::from_millis(30));
    assert!(
        events.lock().unwrap().is_empty(),
        "explicit GPU/prepare must emit no hardware events: {:?}",
        *events.lock().unwrap()
    );
    assert!(
        events2.lock().unwrap().is_empty(),
        "AUTO return from explicit GPU must emit no spurious RETURNED: {:?}",
        *events2.lock().unwrap()
    );
}

/// Draft 9: explicit GPU failing over to CPU never touches NPU, plus INVALID_USE & ENGINE_BUSY.
#[test]
fn draft9_gpu_to_cpu_failover_and_validation() {
    // 1. GPU fails at step 1 on explicit GPU job -> CPU finishes, NPU never touched.
    {
        let model_id = make_unique_model_id("draft9-gpu-cpu-failover");
        let hooks = Arc::new(FakeHooks::default());
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                fail_at_step: 1,
                step_error: SirenStatus::HardwareFailed,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "draft9_g2c");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        let events = record_events(&engine);

        let text = "one two three four.";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let mut req = SpeakRequest::new(text, 1);
        req.route = Route::Gpu;
        let mut pcm = Vec::new();
        let (st, res) = engine.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert!(res.fell_back);
        assert_eq!(pcm, expected);
        assert_eq!(engine.active_route(), Route::Npu);
        assert_eq!(hooks.npu_speak_start_count(), 0);
        thread::sleep(Duration::from_millis(30));
        assert!(events.lock().unwrap().is_empty());
    }

    // 2. INVALID_USE: Route::Npu always rejected; mismatched fixed route rejected.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("draft9-invalid"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "draft9_inv");
        let auto_eng = Engine::load(auto_config(&dir)).expect("load auto").engine;
        let mut npu_req = SpeakRequest::new("bad.", 1);
        npu_req.route = Route::Npu;
        assert_eq!(auto_eng.speak(&npu_req, |_| 1).0, SirenStatus::InvalidUse);
        assert_eq!(
            auto_eng.prepare(Route::Npu).unwrap_err().status,
            SirenStatus::InvalidUse
        );

        let cpu_eng = Engine::load(cpu_config(&dir)).expect("load cpu").engine;
        let mut gpu_req = SpeakRequest::new("bad.", 2);
        gpu_req.route = Route::Gpu;
        assert_eq!(cpu_eng.speak(&gpu_req, |_| 1).0, SirenStatus::InvalidUse);
        assert_eq!(
            cpu_eng.prepare(Route::Gpu).unwrap_err().status,
            SirenStatus::InvalidUse
        );
        assert_eq!(
            cpu_eng.prepare(Route::Npu).unwrap_err().status,
            SirenStatus::InvalidUse
        );
        assert!(cpu_eng.prepare(Route::Cpu).is_ok());
        assert!(cpu_eng.prepare(Route::Auto).is_ok());
    }

    // 3. ENGINE_BUSY: prepare() during active speak() returns EngineBusy.
    {
        let model_id = make_unique_model_id("draft9-eng-busy");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let g_cb = Arc::clone(&gate);
        let hooks = Arc::new(FakeHooks {
            on_step_enter: Some(Arc::new(move |_r, step| {
                if step == 1 {
                    let (mu, cv) = &*g_cb;
                    let mut s = mu.lock().unwrap();
                    s.0 = true;
                    cv.notify_all();
                    while !s.1 {
                        s = cv.wait(s).unwrap();
                    }
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "draft9_busy");
        let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);
        let eng_spk = Arc::clone(&engine);
        let spk =
            thread::spawn(move || eng_spk.speak(&SpeakRequest::new("one two three.", 1), |_| 1));
        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, to) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!to.timed_out() && after.0);
        }
        assert_eq!(
            engine.prepare(Route::Gpu).unwrap_err().status,
            SirenStatus::EngineBusy
        );
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        assert_eq!(spk.join().unwrap().0, SirenStatus::Ok);
    }
}

/// Draft 10 (1): speak() and second prepare() arriving while prepare() is running wait for
/// prepare() instead of returning EngineBusy; cancel() ends a waiting speak() with Cancelled;
/// and if prepare(GPU) fails, a waiting speak(route=GPU) falls over to CPU under AUTO.
#[test]
fn draft10_prepare_wait_cancel_and_failed_prepare_fallback() {
    // Subcase A: speak + second prepare wait while prepare(GPU) is in flight; cancel wakes waiting speak.
    {
        let model_id = make_unique_model_id("draft10-prep-wait");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let g_cb = Arc::clone(&gate);
        let hooks = Arc::new(FakeHooks {
            on_open_enter: Some(Arc::new(move |route| {
                if route == Route::Gpu {
                    let (mu, cv) = &*g_cb;
                    let mut s = mu.lock().unwrap();
                    s.0 = true;
                    cv.notify_all();
                    while !s.1 {
                        s = cv.wait(s).unwrap();
                    }
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "draft10_wait");
        let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);

        let eng_p1 = Arc::clone(&engine);
        let p1 = thread::spawn(move || eng_p1.prepare(Route::Gpu));

        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, to) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!to.timed_out() && after.0);
        }

        let eng_p2 = Arc::clone(&engine);
        let p2 = thread::spawn(move || eng_p2.prepare(Route::Gpu));

        let eng_s1 = Arc::clone(&engine);
        let s1 = thread::spawn(move || {
            let mut req = SpeakRequest::new("waiting cancel.", 501);
            req.route = Route::Gpu;
            eng_s1.speak(&req, |_| 1)
        });

        thread::sleep(Duration::from_millis(30));
        assert!(!p2.is_finished(), "second prepare must wait for first");
        assert!(!s1.is_finished(), "speak 501 must wait for prepare");

        engine.cancel(501);
        let (st1, _) = s1.join().unwrap();
        assert_eq!(st1, SirenStatus::Cancelled);

        // Release first prepare; second prepare reuses the loaded GPU copy deterministically.
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        assert!(p1.join().unwrap().is_ok());
        assert!(p2.join().unwrap().is_ok());
        assert_eq!(hooks.open_count(Route::Gpu), 1);

        // Also verify a waiting speak(route=GPU) runs on the prepared GPU copy with no reload.
        engine.prepare(Route::Auto).expect("reset to AUTO");
        {
            let (mu, _) = &*gate;
            *mu.lock().unwrap() = (false, false);
        }
        let eng_p3 = Arc::clone(&engine);
        let p3 = thread::spawn(move || eng_p3.prepare(Route::Gpu));
        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, to) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!to.timed_out() && after.0);
        }
        let eng_s2 = Arc::clone(&engine);
        let s2 = thread::spawn(move || {
            let mut req = SpeakRequest::new("waiting ok.", 502);
            req.route = Route::Gpu;
            eng_s2.speak(&req, |_| 1)
        });
        thread::sleep(Duration::from_millis(25));
        assert!(!s2.is_finished(), "speak 502 must wait for prepare");
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        assert!(p3.join().unwrap().is_ok());
        let (st2, res2) = s2.join().unwrap();
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Gpu);
        assert_eq!(hooks.open_count(Route::Gpu), 2);
    }

    // Subcase B: prepare(GPU) fails -> waiting speak(route=GPU) proceeds and falls over to CPU.
    {
        let model_id = make_unique_model_id("draft10-prep-fail");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let g_cb = Arc::clone(&gate);
        let hooks = Arc::new(FakeHooks {
            on_open_enter: Some(Arc::new(move |route| {
                if route == Route::Gpu {
                    let (mu, cv) = &*g_cb;
                    let mut s = mu.lock().unwrap();
                    s.0 = true;
                    cv.notify_all();
                    while !s.1 {
                        s = cv.wait(s).unwrap();
                    }
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                fail_open: true,
                open_error: SirenStatus::HardwareFailed,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "draft10_fail");
        let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);

        let eng_p = Arc::clone(&engine);
        let prep = thread::spawn(move || eng_p.prepare(Route::Gpu));
        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, to) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!to.timed_out() && after.0);
        }

        let eng_s = Arc::clone(&engine);
        let spk = thread::spawn(move || {
            let mut req = SpeakRequest::new("fallback cpu.", 601);
            req.route = Route::Gpu;
            eng_s.speak(&req, |_| 1)
        });
        thread::sleep(Duration::from_millis(25));
        assert!(!spk.is_finished());

        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        assert_eq!(
            prep.join().unwrap().unwrap_err().status,
            SirenStatus::HardwareFailed
        );
        let (st, res) = spk.join().unwrap();
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert!(res.fell_back);
        assert_eq!(engine.active_route(), Route::Npu);
    }
}

/// Draft 10 (2): while hardware is yielded, prepare(GPU) waits for resume_hardware(),
/// while prepare(AUTO) and prepare(CPU) return immediately.
#[test]
fn draft10_prepare_gpu_waits_while_yielded_auto_cpu_do_not() {
    let model_id = make_unique_model_id("draft10-yield-prep");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft10_yield_prep");
    let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);

    assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
    assert!(engine.is_hardware_yielded());

    // prepare(AUTO) and prepare(CPU) must NOT wait while yielded.
    assert!(engine.prepare(Route::Auto).is_ok());
    assert!(engine.prepare(Route::Cpu).is_ok());
    assert_eq!(hooks.live_workers(Route::Cpu), 1);

    // prepare(GPU) must wait until resume_hardware().
    let eng_p = Arc::clone(&engine);
    let prep_done = Arc::new(AtomicBool::new(false));
    let pd = Arc::clone(&prep_done);
    let prep = thread::spawn(move || {
        let res = eng_p.prepare(Route::Gpu);
        pd.store(true, Ordering::Release);
        res
    });

    thread::sleep(Duration::from_millis(40));
    assert!(
        !prep_done.load(Ordering::Acquire),
        "prepare(GPU) must wait for resume_hardware() while yielded"
    );

    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert!(prep.join().unwrap().is_ok());
    assert_eq!(hooks.live_workers(Route::Gpu), 1);
}

/// Draft 10 (3): memory_bytes(route) returns per-route estimates and Auto matches model_info.
#[test]
fn draft10_memory_bytes_matches_load_route_and_per_route() {
    let mut route_memory_bytes = std::collections::BTreeMap::new();
    route_memory_bytes.insert(Route::Npu, 120 * 1024 * 1024);
    route_memory_bytes.insert(Route::Gpu, 240 * 1024 * 1024);
    route_memory_bytes.insert(Route::Cpu, 180 * 1024 * 1024);

    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("draft10-mem"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        route_memory_bytes,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft10_mem");

    // AUTO loaded on NPU.
    let auto_eng = Engine::load(auto_config(&dir)).expect("load auto").engine;
    assert_eq!(auto_eng.memory_bytes(Route::Npu), 120 * 1024 * 1024);
    assert_eq!(auto_eng.memory_bytes(Route::Gpu), 240 * 1024 * 1024);
    assert_eq!(auto_eng.memory_bytes(Route::Cpu), 180 * 1024 * 1024);
    assert_eq!(auto_eng.memory_bytes(Route::Auto), 120 * 1024 * 1024);
    assert_eq!(
        auto_eng.model_info().memory_bytes,
        auto_eng.memory_bytes(Route::Auto)
    );

    // Forced CPU load.
    let cpu_eng = Engine::load(cpu_config(&dir)).expect("load cpu").engine;
    assert_eq!(cpu_eng.memory_bytes(Route::Auto), 180 * 1024 * 1024);
    assert_eq!(
        cpu_eng.model_info().memory_bytes,
        cpu_eng.memory_bytes(Route::Auto)
    );
}

/// Draft 11 (a): loading with Route::Gpu (phone_override=None, gpu_probe=true), speaking,
/// shutting down, and reloading on Route::Gpu never probes or opens the NPU.
#[test]
fn draft11_gpu_only_load_speak_close_reload_never_touches_npu() {
    use siren_engine::engine::{GpuProbe, route_skip_bit};

    let model_id = make_unique_model_id("draft11-gpu-only");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft11_gpu_only");

    let probes_before = siren_hexagon::probe_call_count();
    for cycle in 0..2 {
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Gpu,
            phone_override: None,
            gpu_probe: Some(GpuProbe::new(|| true)),
            ..Default::default()
        };
        let engine = Engine::load(cfg).expect("load GPU").engine;
        assert_eq!(engine.active_route(), Route::Gpu);
        let (st, res) = engine.speak(&SpeakRequest::new("gpu only.", cycle + 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        engine.shutdown();
    }
    // Also verify Route::Auto with SIREN_SKIP_NPU bit never probes NPU.
    {
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            skip_routes: route_skip_bit(Route::Npu),
            phone_override: None,
            gpu_probe: Some(GpuProbe::new(|| true)),
            ..Default::default()
        };
        let engine = Engine::load(cfg).expect("load AUTO skip NPU").engine;
        assert_eq!(engine.active_route(), Route::Gpu);
        engine.shutdown();
    }
    assert_eq!(siren_hexagon::probe_call_count(), probes_before);
    assert_eq!(hooks.open_count(Route::Npu), 0);
    assert_eq!(hooks.npu_speak_start_count(), 0);
}

/// Draft 11 (b): Route::Gpu forwards `EngineConfig::low_priority` faithfully to `RouteContext`.
#[test]
fn draft11_gpu_only_forwards_low_priority_flag() {
    use siren_engine::engine::GpuProbe;

    let model_id = make_unique_model_id("draft11-gpu-low-prio");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft11_low_prio");

    for flag in [true, false] {
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Gpu,
            low_priority: flag,
            phone_override: None,
            gpu_probe: Some(GpuProbe::new(|| true)),
            ..Default::default()
        };
        let engine = Engine::load(cfg).expect("load GPU").engine;
        assert_eq!(hooks.last_low_priority(), Some(flag));
        engine.shutdown();
    }
}

/// Regression H3: a single multi-sentence job triggering >1 mid-speak NPU probe
/// on an all-free busy NPU must never increment Rule 8's job counter or poison NPU.
#[test]
fn regression_h3_single_job_mid_speak_probes_do_not_poison_npu() {
    let model_id = make_unique_model_id("reg-h3-mid-speak");
    let npu_owner_holder: Arc<Mutex<Option<Arc<NpuOwner>>>> = Arc::new(Mutex::new(None));
    let vtcm_mode = Arc::new(AtomicUsize::new(3)); // status = 1 (busy) while probe reports all-free
    let init_calls = Arc::new(AtomicUsize::new(0));
    let shutdown_calls = Arc::new(AtomicUsize::new(0));
    let full_wait_seen = Arc::new(AtomicUsize::new(0));
    let quick_probe_seen = Arc::new(AtomicUsize::new(0));

    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let owner_slot = Arc::clone(&npu_owner_holder);
            let mode = Arc::clone(&vtcm_mode);
            let inits = Arc::clone(&init_calls);
            let shuts = Arc::clone(&shutdown_calls);
            let full_seen = Arc::clone(&full_wait_seen);
            let quick_seen = Arc::clone(&quick_probe_seen);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                let is_mid_speak = max_wait.is_some();
                if is_mid_speak {
                    quick_seen.fetch_add(1, Ordering::AcqRel);
                } else {
                    full_seen.fetch_add(1, Ordering::AcqRel);
                }
                let owner = {
                    let mut guard = owner_slot.lock().unwrap();
                    guard
                        .get_or_insert_with(|| {
                            Arc::new(
                                NpuOwner::new(
                                    Box::new(PartialGrantTransport {
                                        mode: Arc::clone(&mode),
                                        init_calls: Arc::clone(&inits),
                                        shutdown_calls: Arc::clone(&shuts),
                                    }),
                                    Duration::from_secs(2),
                                )
                                .unwrap(),
                            )
                        })
                        .clone()
                };
                let wait = max_wait.unwrap_or(Duration::from_millis(30));
                let _ = owner.acquire_client_with_hook(
                    wait,
                    Duration::from_millis(30),
                    !is_mid_speak,
                    None,
                    None,
                )?;
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let mut fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Gpu,
        FakeRouteBehavior {
            step_delay_ms: 15,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "reg_h3_mid_speak");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    engine.set_mid_speak_promote_interval(Duration::from_millis(1));
    let events = record_events(&engine);

    let (st, res) = engine.speak(
        &SpeakRequest::new(
            "One sentence. Two sentence. Three sentence. Four sentence. Five sentence.",
            701,
        ),
        |_| 1,
    );
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(full_wait_seen.load(Ordering::Acquire), 1);
    assert!(
        quick_probe_seen.load(Ordering::Acquire) >= 2,
        "expected >= 2 mid-speak quick probes in one multi-sentence job, got {}",
        quick_probe_seen.load(Ordering::Acquire)
    );
    let owner = npu_owner_holder.lock().unwrap().clone().unwrap();
    assert!(
        !owner.is_poisoned(),
        "mid-speak probes in a single job must never poison NPU"
    );
    assert_eq!(owner.consecutive_all_free_busy_jobs(), 1);
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.event_type == HardwareEventType::NpuDropped),
        "NPU must not be dropped during a single job"
    );
}

/// Regression H1: explicit `speak(route = Cpu)` failing on an AUTO(NPU) engine
/// returns the real error (not `NpuBusy`), keeps `res.route == Route::Cpu`,
/// does not poison the engine, and subsequent `speak(AUTO)` still succeeds on NPU.
#[test]
fn regression_h1_explicit_cpu_failure_returns_real_error_and_preserves_npu() {
    let model_id = make_unique_model_id("reg-h1-explicit-cpu");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(|route, _wait| {
            if route == Route::Cpu {
                return Err(SirenError::hardware_failed("cpu failed mid-job"));
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_h1_explicit_cpu");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;

    let mut req = SpeakRequest::new("cpu fails here.", 711);
    req.route = Route::Cpu;
    let (st, res) = engine.speak(&req, |_| 1);
    assert_eq!(st, SirenStatus::HardwareFailed);
    assert_eq!(res.route, Route::Cpu);
    assert_eq!(engine.active_route(), Route::Npu);

    // Primary NPU must remain intact and unpoisoned.
    let (st2, res2) = engine.speak(&SpeakRequest::new("npu still works.", 712), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
}

/// Regression H2: `load(AUTO)` -> `yield_hardware` -> `prepare(Cpu)` ->
/// `resume_hardware()` -> `speak(AUTO)` clears the parked NPU's yielded latch
/// cleanly and succeeds on NPU with no `NPU_DROPPED`.
#[test]
fn regression_h2_prepare_cpu_while_yielded_preserves_and_clears_parked_npu_latch() {
    let model_id = make_unique_model_id("reg-h2-yield-latch");
    let clear_idle_npu = Arc::new(AtomicUsize::new(0));
    let npu_latched = Arc::new(AtomicBool::new(false));
    let hooks = Arc::new(FakeHooks {
        on_yield_hook: Some(Arc::new({
            let latched = Arc::clone(&npu_latched);
            move |route| {
                if route == Route::Npu {
                    latched.store(true, Ordering::Release);
                }
            }
        })),
        on_clear_yield_idle_hook: Some(Arc::new({
            let c = Arc::clone(&clear_idle_npu);
            let latched = Arc::clone(&npu_latched);
            move |route| {
                if route == Route::Npu {
                    c.fetch_add(1, Ordering::AcqRel);
                    latched.store(false, Ordering::Release);
                }
            }
        })),
        on_speak_start_with_wait_fn: Some(Arc::new({
            let latched = Arc::clone(&npu_latched);
            move |route, _wait| {
                if route == Route::Npu && latched.load(Ordering::Acquire) {
                    return Err(SirenError::hardware_failed(
                        "cannot acquire lease while hardware is yielded",
                    ));
                }
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_h2_yield_latch");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    let events = record_events(&engine);

    assert_eq!(engine.yield_hardware(200), SirenStatus::Ok);
    assert!(npu_latched.load(Ordering::Acquire));

    assert!(engine.prepare(Route::Cpu).is_ok());
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);

    let (st, res) = engine.speak(&SpeakRequest::new("back to npu.", 721), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Npu);
    assert_eq!(clear_idle_npu.load(Ordering::Acquire), 1);
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.event_type == HardwareEventType::NpuDropped),
        "NPU must not be dropped when resuming after prepare(Cpu)"
    );
}

/// Regression M1: AUTO (NPU busy at load -> GPU) -> `speak(Cpu)` -> `speak(AUTO)`
/// keeps `on_fallback` true after restoring GPU and still probes & promotes to NPU.
#[test]
fn regression_m1_busy_at_load_then_explicit_cpu_still_promotes_to_npu() {
    let model_id = make_unique_model_id("reg-m1-on-fallback");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new({
            let busy = Arc::clone(&npu_busy);
            move |route, _wait| {
                if route == Route::Npu && busy.load(Ordering::Acquire) {
                    return Err(SirenError::npu_busy("busy at load"));
                }
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_m1_on_fallback");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    assert_eq!(engine.active_route(), Route::Npu);
    let events = record_events(&engine);

    // Explicit CPU parks GPU (which was below preferred NPU).
    let mut cpu_req = SpeakRequest::new("cpu job.", 731);
    cpu_req.route = Route::Cpu;
    let (st1, res1) = engine.speak(&cpu_req, |_| 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Cpu);

    // Now NPU becomes free; next AUTO job must restore GPU AND continue probing to NPU.
    npu_busy.store(false, Ordering::Release);
    let (st2, res2) = engine.speak(&SpeakRequest::new("promote to npu.", 732), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert!(!res2.fell_back);
    let _ = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Returned && e.route == Route::Npu)
    });
}

/// Regression M2: explicit `GPU -> CPU` failover reuses an already-parked CPU
/// primary worker instead of opening a duplicate CPU copy (both on open failure
/// in `load_secondary_route` and mid-job failure in `handle_route_failure`).
#[test]
fn regression_m2_explicit_gpu_failover_reuses_parked_cpu_worker() {
    // Part 1: GPU open fails during explicit speak(Gpu) when CPU is parked primary.
    {
        let model_id = make_unique_model_id("reg-m2-open-fail");
        let hooks = Arc::new(FakeHooks {
            on_open_with_wait_fn: Some(Arc::new(|route, _wait| {
                if route == Route::Npu {
                    return Err(SirenError::npu_busy("busy"));
                }
                if route == Route::Gpu {
                    return Err(SirenError::hardware_failed("gpu unavailable"));
                }
                Ok(())
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "reg_m2_open_fail");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        assert_eq!(hooks.open_count(Route::Cpu), 1);

        let mut req = SpeakRequest::new("gpu open fails.", 741);
        req.route = Route::Gpu;
        let (st, res) = engine.speak(&req, |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert!(res.fell_back);
        assert_eq!(
            hooks.open_count(Route::Cpu),
            1,
            "load_secondary_route must reuse parked CPU instead of opening a duplicate"
        );
    }

    // Part 2: GPU fails mid-job during explicit speak(Gpu) when CPU is parked primary.
    {
        let model_id = make_unique_model_id("reg-m2-mid-fail");
        let gpu_open_busy = Arc::new(AtomicBool::new(true));
        let hooks = Arc::new(FakeHooks {
            on_open_with_wait_fn: Some(Arc::new({
                let gpu_busy = Arc::clone(&gpu_open_busy);
                move |route, _wait| {
                    if route == Route::Npu {
                        return Err(SirenError::npu_busy("busy"));
                    }
                    if route == Route::Gpu && gpu_busy.load(Ordering::Acquire) {
                        return Err(SirenError::npu_busy("gpu temporarily busy at load"));
                    }
                    Ok(())
                }
            })),
            on_speak_start_with_wait_fn: Some(Arc::new(|route, _wait| {
                if route == Route::Gpu {
                    return Err(SirenError::hardware_failed("gpu failed mid-job"));
                }
                Ok(())
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "reg_m2_mid_fail");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        assert_eq!(hooks.open_count(Route::Cpu), 1);

        // Now allow GPU to open so load_secondary_route parks CPU and switches to GPU,
        // then GPU fails in on_speak_start and handle_route_failure must reuse parked CPU.
        gpu_open_busy.store(false, Ordering::Release);
        let mut req = SpeakRequest::new("gpu fails mid job.", 742);
        req.route = Route::Gpu;
        let (st, res) = engine.speak(&req, |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert!(res.fell_back);
        assert_eq!(
            hooks.open_count(Route::Cpu),
            1,
            "handle_route_failure must reuse parked CPU instead of opening a duplicate"
        );
    }
}

/// Regression L3: forced NPU mode emits NPU_DROPPED(Npu, NpuFailed) once on HardwareFailed.
#[test]
fn regression_l3_forced_npu_hardware_failed_emits_npu_dropped_once() {
    let model_id = make_unique_model_id("reg-l3-forced-npu");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(|route, _wait| {
            if route == Route::Npu {
                return Err(SirenError::hardware_failed("dsp died"));
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_l3_forced_npu");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(full_phone()),
        ..Default::default()
    };
    let engine = Engine::load(cfg).expect("load forced NPU").engine;
    let events = record_events(&engine);

    let (st1, _) = engine.speak(&SpeakRequest::new("first.", 751), |_| 1);
    assert_eq!(st1, SirenStatus::HardwareFailed);
    let (st2, _) = engine.speak(&SpeakRequest::new("second.", 752), |_| 1);
    assert_eq!(st2, SirenStatus::HardwareFailed);

    let evs = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::NpuDropped)
    });
    let dropped: Vec<_> = evs
        .iter()
        .filter(|e| e.event_type == HardwareEventType::NpuDropped)
        .collect();
    assert_eq!(dropped.len(), 1);
    assert_eq!(dropped[0].route, Route::Npu);
    assert_eq!(dropped[0].reason, HardwareReason::NpuFailed);
}

/// Regression L4: falling back GPU -> CPU during an active job after an earlier
/// NPU -> GPU busy fallback emits FELL_BACK(Cpu).
#[test]
fn regression_l4_gpu_to_cpu_after_npu_busy_emits_fell_back_cpu() {
    let model_id = make_unique_model_id("reg-l4-gpu-to-cpu");
    let gpu_fail = Arc::new(AtomicBool::new(false));
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(|route, _wait| {
            if route == Route::Npu {
                return Err(SirenError::npu_busy("busy"));
            }
            Ok(())
        })),
        on_speak_start_with_wait_fn: Some(Arc::new({
            let gf = Arc::clone(&gpu_fail);
            move |route, _wait| {
                if route == Route::Gpu && gf.load(Ordering::Acquire) {
                    return Err(SirenError::hardware_failed("gpu failed"));
                }
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_l4_gpu_to_cpu");
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    let events = record_events(&engine);

    gpu_fail.store(true, Ordering::Release);
    let (st, res) = engine.speak(&SpeakRequest::new("fall back to cpu.", 761), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Cpu);
    let _ = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::FellBack && e.route == Route::Cpu)
    });
}

/// Regression L5: AUTO load returns OutOfMemory when every candidate fails with OutOfMemory.
#[test]
fn regression_l5_auto_load_all_oom_returns_out_of_memory() {
    let model_id = make_unique_model_id("reg-l5-oom");
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(|_route, _wait| {
            Err(SirenError::new(SirenStatus::OutOfMemory, "out of memory"))
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "reg_l5_oom");
    let err = match Engine::load(auto_config(&dir)) {
        Ok(_) => panic!("expected OutOfMemory"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::OutOfMemory);
}

/// Draft 9/10 + F-01: explicit 60 s copy created by `prepare(Gpu)` triggers `abort_signal`
/// on idle drop, bounds reap, and respects `yield_hardware(timeout_ms)` deadlines.
#[test]
fn draft9_prepare_60s_copy_f01_idle_drop_abort_and_yield_deadline() {
    use std::sync::mpsc;

    // Part 1: yield_hardware(0) and yield_hardware(50) bound slow teardown of prepared GPU copy.
    for (timeout_ms, max_elapsed_ms) in [(0i32, 200u64), (50i32, 250u64)] {
        let model_id = make_unique_model_id(&format!("d9-f01-yield-{timeout_ms}"));
        let hooks = Arc::new(FakeHooks {
            on_drop_model: Some(Arc::new(|route| {
                if route == Route::Gpu {
                    thread::sleep(Duration::from_millis(600));
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "d9_f01_yield");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        engine.set_explicit_route_idle_timeout(Duration::from_secs(60));
        engine.prepare(Route::Gpu).expect("prepare gpu");
        assert!(engine.is_fallback_worker_live());

        let t0 = Instant::now();
        let yst = engine.yield_hardware(timeout_ms);
        let elapsed = t0.elapsed();
        assert_eq!(yst, SirenStatus::Ok, "timeout_ms={timeout_ms}");
        assert!(
            elapsed < Duration::from_millis(max_elapsed_ms),
            "yield_hardware({timeout_ms}) blocked for {elapsed:?} (limit {max_elapsed_ms}ms)"
        );
    }

    // Part 2: 60 s copy stalling on drop triggers abort_signal and bounds reap.
    {
        let model_id = make_unique_model_id("d9-f01-stall-abort");
        let drop_entered = Arc::new(AtomicBool::new(false));
        let de = Arc::clone(&drop_entered);
        let hooks = Arc::new(FakeHooks {
            on_drop_model: Some(Arc::new(move |route| {
                if route == Route::Gpu {
                    de.store(true, Ordering::Release);
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut behaviors = std::collections::BTreeMap::new();
        behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                stall_on_drop_model: true,
                uncooperative_stall_ms: 0,
                ..Default::default()
            },
        );
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "d9_f01_stall");
        let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);
        engine.set_explicit_route_idle_timeout(Duration::from_millis(80));
        engine.prepare(Route::Gpu).expect("prepare gpu");

        let dl = Instant::now() + Duration::from_millis(1_000);
        while !drop_entered.load(Ordering::Acquire) && Instant::now() < dl {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            drop_entered.load(Ordering::Acquire),
            "GPU 60 s copy idle drop did not fire"
        );
        thread::sleep(Duration::from_millis(30));

        let eng = Arc::clone(&engine);
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let t0 = Instant::now();
            let (st, res) = eng.speak(&SpeakRequest::new("after 60s drop.", 801), |_| 1);
            eng.shutdown();
            let _ = tx.send((st, res.route, t0.elapsed()));
        });
        let (st, route, elapsed) = rx
            .recv_timeout(Duration::from_millis(2_000))
            .expect("speak/shutdown deadlocked on stalled 60 s extra copy");
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(route, Route::Npu);
        assert!(
            elapsed < Duration::from_millis(400),
            "expected prompt abort-triggered exit, got {elapsed:?}"
        );
    }
}

/// Draft 9/10 + F-02: cancelling an explicit-route failover (`GPU -> CPU`) after
/// `prepare(Gpu)` restores the parked `Npu` primary without poisoning the engine.
#[test]
fn draft9_prepare_and_explicit_gpu_f02_cancel_restores_parked_npu() {
    let model_id = make_unique_model_id("d9-f02-cancel-restore");
    let cancel_target: Arc<Mutex<Option<Arc<Engine>>>> = Arc::new(Mutex::new(None));
    let ct = Arc::clone(&cancel_target);
    let hooks = Arc::new(FakeHooks {
        on_open_enter: Some(Arc::new(move |route| {
            if route == Route::Cpu
                && let Some(eng) = ct.lock().unwrap().as_ref()
            {
                eng.cancel(802);
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let mut behaviors = std::collections::BTreeMap::new();
    behaviors.insert(
        Route::Gpu,
        FakeRouteBehavior {
            fail_at_step: 1,
            step_error: SirenStatus::HardwareFailed,
            ..Default::default()
        },
    );
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        route_behaviors: behaviors,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "d9_f02_cancel");
    let engine = Arc::new(Engine::load(auto_config(&dir)).expect("load").engine);
    engine.set_explicit_route_idle_timeout(Duration::from_secs(60));
    *cancel_target.lock().unwrap() = Some(Arc::clone(&engine));

    engine.prepare(Route::Gpu).expect("prepare gpu");
    assert!(engine.is_fallback_worker_live());

    let mut req = SpeakRequest::new("one two three.", 802);
    req.route = Route::Gpu;
    let (st1, _) = engine.speak(&req, |_| 1);
    assert_eq!(st1, SirenStatus::Cancelled);
    assert_eq!(engine.active_route(), Route::Npu);

    let (st2, res2) = engine.speak(&SpeakRequest::new("one two three.", 803), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert!(!res2.fell_back);
}

/// Draft 9/10 + F-05/F-07: an AUTO job arriving after `prepare(Gpu)` keeps the warm GPU
/// copy if NPU is busy (drops it only once NPU acquires), and transient `NpuBusy` in
/// `prepare()` speed test does not permanently fail the GPU candidate.
#[test]
fn draft9_prepare_60s_copy_f05_auto_npu_busy_keeps_warm_gpu_and_speed_test_busy_not_failed() {
    // Part 1 (F-05): AUTO hitting NpuBusy keeps the prepared warm GPU copy; once NPU is free,
    // AUTO acquires NPU and drops the extra GPU copy.
    {
        let model_id = make_unique_model_id("d9-f05-keep-warm-gpu");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "d9_f05_keep_warm");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;
        engine.set_explicit_route_idle_timeout(Duration::from_secs(60));

        engine.prepare(Route::Gpu).expect("prepare gpu");
        assert_eq!(hooks.open_count(Route::Gpu), 1);

        let (st1, res1) = engine.speak(&SpeakRequest::new("busy auto.", 811), |_| 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Gpu);
        assert_eq!(
            hooks.open_count(Route::Gpu),
            1,
            "warm prepared GPU copy must not be destroyed and cold-reloaded on NPU busy"
        );
        assert!(engine.is_fallback_worker_live());

        npu_busy.store(false, Ordering::Release);
        let (st2, res2) = engine.speak(&SpeakRequest::new("free auto.", 812), |_| 1);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert!(!engine.is_fallback_worker_live());
        assert_eq!(hooks.live_workers(Route::Gpu), 0);
    }

    // Part 2 (F-07): transient NpuBusy during prepare(Gpu) speed test must not fail GPU permanently.
    {
        let model_id = make_unique_model_id("d9-f07-prep-st-busy");
        let hooks = Arc::new(FakeHooks::default());
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut behaviors = std::collections::BTreeMap::new();
        behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                apply_faults_in_speed_test: true,
                fail_at_step: 0,
                fail_once: true,
                step_error: SirenStatus::NpuBusy,
                ..Default::default()
            },
        );
        let fcfg = FakeModelConfig {
            model_id: model_id.clone(),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "d9_f07_prep_st_busy");
        let engine = Engine::load(auto_config(&dir)).expect("load").engine;

        let err = engine
            .prepare(Route::Gpu)
            .expect_err("first prepare hits transient NpuBusy in speed test");
        assert_eq!(err.status, SirenStatus::NpuBusy);

        let cleared_cfg = format!(
            r#"{{
  "model_id": "{model_id}",
  "family": "fake",
  "name": "Fake Tone Model",
  "sample_rate": 16000,
  "min_speed": 0.5,
  "max_speed": 2.0,
  "samples_per_word": 800,
  "route_order": ["npu", "gpu", "cpu"],
  "route_behaviors": {{}},
  "drop_word_index": -1,
  "speed_test_text": "alpha beta",
  "default_voice": "v1",
  "voices": [
    {{"id": "v1", "name": "Voice One", "language": "en-US"}},
    {{"id": "v2", "name": "Voice Two", "language": "en-US"}}
  ],
  "languages": ["en-US"]
}}"#
        );
        std::fs::write(dir.path.join("config.json"), cleared_cfg).expect("rewrite config.json");

        engine
            .prepare(Route::Gpu)
            .expect("second prepare must succeed once transient NpuBusy clears");
        assert!(engine.is_fallback_worker_live());
    }
}

/// Draft 13 Section 6 Rule 7 (Case B): when NPU was busy at `load()` and never loaded yet,
/// a multi-sentence `speak()` must NOT cold-load NPU mid-speech even if NPU becomes free and
/// the mid-speak promote interval elapses; the next `speak()` promotes cleanly instead.
#[test]
fn draft13_case_b_skips_mid_speak_cold_load_and_promotes_on_next_speak() {
    let model_id = make_unique_model_id("draft13-case-b-no-mid-load");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                return Err(SirenError::npu_busy("npu: busy during load"));
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft13_case_b");

    // Load while NPU is busy -> Case B (loaded on GPU, no parked NPU copy).
    let engine = Engine::load(auto_config(&dir)).expect("load").engine;
    engine.set_mid_speak_promote_interval(Duration::from_millis(15));
    let events = record_events(&engine);
    assert_eq!(hooks.open_count(Route::Npu), 1);
    assert_eq!(hooks.open_count(Route::Gpu), 1);
    assert_eq!(engine.active_route(), Route::Npu);

    // Speech 1: multi-sentence; NPU frees after sentence 0 and interval elapses,
    // but Case B must NOT cold-load NPU mid-speech.
    let text = "First sentence here. Second sentence follows. Third sentence ends.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 901), |c| {
        pcm.extend_from_slice(c.samples);
        if c.segment_end && c.segment == 0 {
            npu_busy.store(false, Ordering::Release);
            thread::sleep(Duration::from_millis(30));
        }
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert!(res1.fell_back);
    assert_eq!(res1.fallback_reason, HardwareReason::NpuBusy);
    assert_eq!(pcm, expected);
    // Still only 1 NPU open attempt (the initial failed load) — zero cold load mid-speech!
    assert_eq!(
        hooks.open_count(Route::Npu),
        2,
        "only initial load + seg0 start-of-speak probe should occur; no mid-speak cold load"
    );
    assert!(
        !events
            .lock()
            .unwrap()
            .iter()
            .any(|e| e.event_type == HardwareEventType::Returned),
        "must not emit RETURNED during Case B speech 1"
    );

    // Speech 2: next speak() promotes cleanly to NPU.
    let (st2, res2) = engine.speak(&SpeakRequest::new("Next speech promotes.", 902), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert!(!res2.fell_back);
    assert_eq!(hooks.open_count(Route::Npu), 3);
    let snap = wait_for_event(&events, |evs| {
        evs.iter()
            .any(|e| e.event_type == HardwareEventType::Returned && e.route == Route::Npu)
    });
    assert!(
        snap.iter().any(|e| {
            e.event_type == HardwareEventType::Returned && e.route == Route::Npu && e.job == 902
        }),
        "expected RETURNED(NPU, job=902), got {snap:?}"
    );
}

/// Draft 14 Section 1: `skip_routes` contract checklist on `Engine::load` and runtime paths.
#[test]
fn draft14_skip_routes_contract() {
    use siren_engine::engine::{GpuProbe, route_skip_bit};

    let model_id = make_unique_model_id("draft14-skip-routes");
    let npu_busy = Arc::new(AtomicBool::new(false));
    let npu_fail = Arc::new(AtomicBool::new(false));
    let gpu_probes = Arc::new(AtomicUsize::new(0));
    let nb = Arc::clone(&npu_busy);
    let nf = Arc::clone(&npu_fail);
    let gp = Arc::clone(&gpu_probes);

    let hooks = Arc::new(FakeHooks {
        on_speak_start_fn: Some(Arc::new(move |route| {
            if route == Route::Npu {
                if nf.load(Ordering::Acquire) {
                    return Err(SirenError::hardware_failed("npu: dropped"));
                }
                if nb.load(Ordering::Acquire) {
                    return Err(SirenError::npu_busy("npu: busy"));
                }
            }
            Ok(())
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "draft14_skip_routes");

    // 1. AUTO bit or all three routes under AUTO -> InvalidUse with 0 NPU/GPU probes.
    let npu_before = siren_hexagon::probe_call_count();
    let all_skip =
        route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
    for bad in [1 << (Route::Auto as i32), all_skip] {
        let gp_c = Arc::clone(&gp);
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            skip_routes: bad,
            phone_override: None,
            gpu_probe: Some(GpuProbe::new(move || {
                gp_c.fetch_add(1, Ordering::SeqCst);
                true
            })),
            ..Default::default()
        };
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected InvalidUse for bad mask {bad:#x}"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::InvalidUse);
    }
    assert_eq!(siren_hexagon::probe_call_count(), npu_before);
    assert_eq!(gpu_probes.load(Ordering::SeqCst), 0);

    // 2. AUTO + SKIP_GPU: busy NPU -> CPU, return -> NPU, NPU_DROPPED -> CPU; GPU never opened.
    let mut cfg = auto_config(&dir);
    cfg.skip_routes = route_skip_bit(Route::Gpu);
    cfg.npu_wait_ms = 0;
    let engine = Engine::load(cfg).expect("load AUTO skip GPU").engine;
    npu_busy.store(true, Ordering::Release);
    let (st1, res1) = engine.speak(&SpeakRequest::new("busy.", 1401), |_| 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Cpu);
    assert_eq!(engine.active_route(), Route::Npu);

    npu_busy.store(false, Ordering::Release);
    let (st2, res2) = engine.speak(&SpeakRequest::new("free.", 1402), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);

    npu_fail.store(true, Ordering::Release);
    let (st3, res3) = engine.speak(&SpeakRequest::new("drop.", 1403), |_| 1);
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Cpu);
    assert_eq!(engine.active_route(), Route::Cpu);
    assert_eq!(hooks.open_count(Route::Gpu), 0);

    // 3. AUTO + SKIP_NPU never probes or opens NPU.
    {
        let npu_skip_before = siren_hexagon::probe_call_count();
        let npu_opens_before = hooks.open_count(Route::Npu);
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            skip_routes: route_skip_bit(Route::Npu),
            phone_override: None,
            gpu_probe: Some(GpuProbe::new(|| true)),
            ..Default::default()
        };
        let engine = Engine::load(cfg).expect("load AUTO skip NPU").engine;
        assert_eq!(engine.active_route(), Route::Gpu);
        assert_eq!(siren_hexagon::probe_call_count(), npu_skip_before);
        assert_eq!(hooks.open_count(Route::Npu), npu_opens_before);
        engine.shutdown();
    }
}
