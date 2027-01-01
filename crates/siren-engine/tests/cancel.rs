// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::error::SirenStatus;
use siren_core::family::{Phone, Route};
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
use siren_engine::fake_family::{
    FakeHooks, FakeModelConfig, FakeModelDir, FakeRouteBehavior, ScopedFakeHooks,
    expected_fake_audio, make_unique_model_id,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn range(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

fn make_cpu_config(dir: &FakeModelDir) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Cpu,
        phone_override: Some(Phone {
            has_cpu: true,
            has_gpu: true,
            has_npu: true,
            npu_arch: 75,
        }),
        ..Default::default()
    }
}

#[test]
fn cancel_at_every_step_from_hook() {
    let text = "zero one two three four";
    for target_step in 0..5usize {
        let model_id = make_unique_model_id("cancel-step");
        let engine_slot: Arc<Mutex<Option<Arc<Engine>>>> = Arc::new(Mutex::new(None));
        let engine_hook = Arc::clone(&engine_slot);
        let active_job = 100 + target_step as i64;

        let hooks = Arc::new(FakeHooks {
            on_step_enter: Some(Arc::new(move |_route, step_index| {
                if step_index == target_step
                    && let Some(ref eng) = *engine_hook.lock().unwrap()
                {
                    eng.cancel(active_job);
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

        let fcfg = FakeModelConfig {
            model_id,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "cancel_step");
        let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
        let engine = Arc::new(loaded.engine);
        *engine_slot.lock().unwrap() = Some(Arc::clone(&engine));

        let mut chunks = 0usize;
        let req = SpeakRequest::new(text, active_job);
        let (st, _) = engine.speak(&req, |_| {
            chunks += 1;
            1
        });
        assert_eq!(st, SirenStatus::Cancelled, "target_step={target_step}");
        assert!(
            chunks <= target_step,
            "target_step={target_step} chunks={chunks}"
        );
    }
}

#[test]
fn cancel_from_on_audio_return_and_method() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("cancel-cb"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "cancel_cb");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let text = "zero one two three four";

    // Case A: return 0 from on_audio on chunk 2 (normal stop with stopped = true).
    {
        let mut chunks = 0usize;
        let req = SpeakRequest::new(text, 1);
        let (st, res) = loaded.engine.speak(&req, |_| {
            chunks += 1;
            if chunks == 2 { 0 } else { 1 }
        });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.stopped);
        assert_eq!(chunks, 2);
    }

    // Case B: call engine.cancel(job) inside on_audio and return 0.
    {
        let mut chunks = 0usize;
        let req = SpeakRequest::new(text, 2);
        let (st, _) = loaded.engine.speak(&req, |_| {
            chunks += 1;
            if chunks == 2 {
                loaded.engine.cancel(2);
            }
            1
        });
        assert_eq!(st, SirenStatus::Cancelled);
        assert_eq!(chunks, 2);
    }
}

#[test]
fn cancel_barrier_cross_thread_blocks_new_callbacks() {
    let model_id = make_unique_model_id("cancel-barrier");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_hook = Arc::clone(&gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            if step_index == 2 {
                let (mu, cv) = &*gate_hook;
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
    let dir = FakeModelDir::new(&fcfg, "cancel_barrier");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let cancel_returned = Arc::new(AtomicBool::new(false));
    let callbacks_after_cancel = Arc::new(AtomicUsize::new(0));
    let total_callbacks = Arc::new(AtomicUsize::new(0));

    let eng_spk = Arc::clone(&engine);
    let cr_spk = Arc::clone(&cancel_returned);
    let cac_spk = Arc::clone(&callbacks_after_cancel);
    let tc_spk = Arc::clone(&total_callbacks);

    let speaker = thread::spawn(move || {
        let req = SpeakRequest::new("zero one two three four five", 99);
        eng_spk.speak(&req, |_| {
            tc_spk.fetch_add(1, Ordering::Relaxed);
            if cr_spk.load(Ordering::Acquire) {
                cac_spk.fetch_add(1, Ordering::Relaxed);
            }
            1
        })
    });

    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    engine.cancel(99);
    cancel_returned.store(true, Ordering::Release);

    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(callbacks_after_cancel.load(Ordering::Acquire), 0);
    assert!(total_callbacks.load(Ordering::Relaxed) <= 2);
}

#[test]
fn cancel_wrong_or_old_job_does_nothing() {
    let model_id = make_unique_model_id("cancel-wrong-job");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_hook = Arc::clone(&gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            if step_index == 1 {
                let (mu, cv) = &*gate_hook;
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
    let dir = FakeModelDir::new(&fcfg, "cancel_wrong");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let text = "one two three";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let mut pcm = Vec::new();
        let req = SpeakRequest::new(text, 50);
        let (st, _) = eng_spk.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, pcm)
    });

    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    // Wrong job numbers must not cancel job 50 (note: job 0 is CURRENT_JOB and cancels).
    engine.cancel(49);
    engine.cancel(51);
    engine.cancel(-1);

    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    let (st1, pcm1) = speaker.join().unwrap();
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(pcm1, expected);

    // Late cancel for finished job 50 must not affect job 51.
    engine.cancel(50);
    let mut pcm2 = Vec::new();
    let req2 = SpeakRequest::new(text, 51);
    let (st2, _) = engine.speak(&req2, |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(pcm2, expected);
}

#[test]
fn cancel_during_timeout_guarded_route() {
    let model_id = make_unique_model_id("cancel-timeout-route");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_hook = Arc::clone(&gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            if step_index == 1 {
                let (mu, cv) = &*gate_hook;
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

    let mut fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            call_timeout_ms: 2_000,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "cancel_timeout_route");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let cancel_returned = Arc::new(AtomicBool::new(false));
    let cb_after = Arc::new(AtomicUsize::new(0));
    let eng_spk = Arc::clone(&engine);
    let cr_spk = Arc::clone(&cancel_returned);
    let cba_spk = Arc::clone(&cb_after);

    let speaker = thread::spawn(move || {
        let req = SpeakRequest::new("zero one two three four", 70);
        eng_spk.speak(&req, |_| {
            if cr_spk.load(Ordering::Acquire) {
                cba_spk.fetch_add(1, Ordering::Relaxed);
            }
            1
        })
    });

    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    engine.cancel(70);
    cancel_returned.store(true, Ordering::Release);

    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(cb_after.load(Ordering::Acquire), 0);
}

#[test]
fn cancel_waits_past_old_grace_keeps_healthy_route_alive() {
    for mode in [Route::Auto, Route::Npu] {
        let model_id = make_unique_model_id("cancel-keep-route");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let gate_hook = Arc::clone(&gate);

        let hooks = Arc::new(FakeHooks {
            on_step_enter: Some(Arc::new(move |route, step_index| {
                if route == Route::Npu && step_index == 1 {
                    let (mu, cv) = &*gate_hook;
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

        let mut fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                call_timeout_ms: 3_000,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "cancel_keep_route");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: mode,
            phone_override: Some(Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            }),
            npu_call_timeout: Duration::from_secs(3),
            max_realtime_factor: 0.8,
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load engine");
        let engine = Arc::new(loaded.engine);
        assert_eq!(engine.active_route(), Route::Npu);

        let chunks_emitted = Arc::new(AtomicUsize::new(0));
        let ce_spk = Arc::clone(&chunks_emitted);
        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            let req = SpeakRequest::new("zero one two three four", 1);
            eng_spk.speak(&req, |_| {
                ce_spk.fetch_add(1, Ordering::Relaxed);
                1
            })
        });

        {
            let (mu, cv) = &*gate;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0, "mode={mode}");
        }

        // Cancel and hold the step 500 ms (well past the old 200 ms grace,
        // well inside the 3 s NPU deadline).
        engine.cancel(1);
        let chunks_at_cancel = chunks_emitted.load(Ordering::Acquire);
        thread::sleep(Duration::from_millis(500));
        assert!(
            !speaker.is_finished(),
            "mode={mode}: cancel must wait for the running step rather than aborting it past the old grace window"
        );

        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }

        let (st1, _) = speaker.join().unwrap();
        assert_eq!(st1, SirenStatus::Cancelled, "mode={mode}");
        assert_eq!(
            chunks_emitted.load(Ordering::Acquire),
            chunks_at_cancel,
            "mode={mode}: zero chunks must be emitted after cancel"
        );
        assert_eq!(engine.active_route(), Route::Npu, "mode={mode}");

        // Next speak() must reuse the exact same healthy NPU route with zero fallbacks.
        let text = "alpha beta gamma delta";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let mut pcm = Vec::new();
        let req2 = SpeakRequest::new(text, 2);
        let (st2, res2) = engine.speak(&req2, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st2, SirenStatus::Ok, "mode={mode}");
        assert_eq!(res2.route, Route::Npu, "mode={mode}");
        assert_eq!(res2.fallbacks, 0, "mode={mode}");
        assert_eq!(engine.active_route(), Route::Npu, "mode={mode}");
        assert_eq!(pcm, expected, "mode={mode}");
    }
}

#[test]
fn cancel_genuinely_stuck_step_retires_route_and_recovers() {
    for mode in [Route::Auto, Route::Npu] {
        let model_id = make_unique_model_id("cancel-stuck-step");
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let entered_hook = Arc::clone(&entered);

        let hooks = Arc::new(FakeHooks {
            on_step_enter: Some(Arc::new(move |route, step_index| {
                if route == Route::Npu && step_index == 1 {
                    let (mu, cv) = &*entered_hook;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

        let mut fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Cpu],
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
        let dir = FakeModelDir::new(&fcfg, "cancel_stuck_step");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: mode,
            phone_override: Some(Phone {
                has_cpu: true,
                has_gpu: true,
                has_npu: true,
                npu_arch: 75,
            }),
            npu_call_timeout: Duration::from_millis(80),
            max_realtime_factor: 0.8,
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load engine");
        let engine = Arc::new(loaded.engine);

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            let req = SpeakRequest::new("zero one two three", 1);
            eng_spk.speak(&req, |_| 1)
        });

        {
            let (mu, cv) = &*entered;
            let st = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |e| !*e)
                .unwrap();
            assert!(!timeout.timed_out() && *after, "mode={mode}");
        }

        let t_cancel = Instant::now();
        engine.cancel(1);
        let (st1, _) = speaker.join().unwrap();
        assert_eq!(st1, SirenStatus::Cancelled, "mode={mode}");
        assert!(
            t_cancel.elapsed() < Duration::from_millis(500),
            "mode={mode}"
        );

        if mode == Route::Auto {
            let text = "alpha beta gamma";
            let expected =
                expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
            let mut pcm = Vec::new();
            let (st2, res2) = engine.speak(&SpeakRequest::new(text, 2), |c| {
                pcm.extend_from_slice(c.samples);
                1
            });
            assert_eq!(st2, SirenStatus::Ok);
            assert_eq!(res2.route, Route::Cpu);
            assert_eq!(res2.fallbacks, 1);
            assert_eq!(pcm, expected);
        } else {
            let (st2, _) = engine.speak(&SpeakRequest::new("alpha beta", 2), |_| 1);
            assert_eq!(st2, SirenStatus::HardwareFailed);
        }

        let t_ops = Instant::now();
        engine.cancel(99);
        let _ = engine.yield_hardware(100);
        let _ = engine.resume_hardware();
        engine.shutdown();
        assert!(t_ops.elapsed() < Duration::from_millis(500), "mode={mode}");
    }
}

#[test]
fn shutdown_waits_for_healthy_slow_step_without_dropping_model_early() {
    let model_id = make_unique_model_id("shutdown-healthy-step");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_hook = Arc::clone(&gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |route, step_index| {
            if route == Route::Npu && step_index == 1 {
                let (mu, cv) = &*gate_hook;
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
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            call_timeout_ms: 3_000,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "shutdown_healthy_step");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(Phone {
            has_cpu: true,
            has_gpu: true,
            has_npu: true,
            npu_arch: 75,
        }),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    };
    let loaded = Engine::load(cfg).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let eng_spk = Arc::clone(&engine);
    let speaker =
        thread::spawn(move || eng_spk.speak(&SpeakRequest::new("zero one two three", 1), |_| 1));

    {
        let (mu, cv) = &*gate;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    let shutdown_done = Arc::new(AtomicBool::new(false));
    let eng_sd = Arc::clone(&engine);
    let sd_flag = Arc::clone(&shutdown_done);
    let sd_thread = thread::spawn(move || {
        eng_sd.shutdown();
        sd_flag.store(true, Ordering::Release);
    });

    thread::sleep(Duration::from_millis(150));
    assert!(
        !shutdown_done.load(Ordering::Acquire),
        "shutdown must wait for healthy running step"
    );
    assert_eq!(hooks.drop_model_count.load(Ordering::Acquire), 0);
    assert!(!hooks.model_dropped_during_step.load(Ordering::Acquire));

    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    sd_thread.join().unwrap();
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(hooks.drop_model_count.load(Ordering::Acquire), 1);
    assert!(!hooks.model_dropped_during_step.load(Ordering::Acquire));
}

#[test]
fn shutdown_during_stuck_step_returns_bounded_without_dropping_model_early() {
    let model_id = make_unique_model_id("shutdown-stuck-step");
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let entered_hook = Arc::clone(&entered);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |route, step_index| {
            if route == Route::Npu && step_index == 1 {
                let (mu, cv) = &*entered_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let mut fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            stall_at_step: 1,
            call_timeout_ms: 80,
            uncooperative_stall_ms: 1_500,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "shutdown_stuck_step");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(Phone {
            has_cpu: true,
            has_gpu: true,
            has_npu: true,
            npu_arch: 75,
        }),
        npu_call_timeout: Duration::from_millis(80),
        ..Default::default()
    };
    let loaded = Engine::load(cfg).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let eng_spk = Arc::clone(&engine);
    let speaker =
        thread::spawn(move || eng_spk.speak(&SpeakRequest::new("zero one two three", 1), |_| 1));

    {
        let (mu, cv) = &*entered;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |e| !*e)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    let t_sd = Instant::now();
    engine.shutdown();
    let elapsed = t_sd.elapsed();
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert!(
        elapsed < Duration::from_millis(950),
        "shutdown took too long: {elapsed:?}"
    );
    assert!(
        !hooks.model_dropped_during_step.load(Ordering::Acquire),
        "model must never be dropped underneath a running step"
    );
}

#[derive(Default)]
struct CancelScenario {
    mode: usize, // 0=hook, 1=cb_ret, 2=cb_method, 3=barrier_xthread, 4=wrong_job, 5=late_job
    target_step: usize,
    steps_seen: usize,
    job: i64,
    entered: bool,
    released: bool,
}

#[test]
fn cancel_1000_random_runs() {
    let model_id = make_unique_model_id("cancel-1000");
    let scenario = Arc::new((Mutex::new(CancelScenario::default()), Condvar::new()));
    let cancel_returned = Arc::new(AtomicBool::new(false));
    let active_job = Arc::new(AtomicI64::new(0));
    let engine_slot: Arc<Mutex<Option<Arc<Engine>>>> = Arc::new(Mutex::new(None));

    let scen_hook = Arc::clone(&scenario);
    let cr_hook = Arc::clone(&cancel_returned);
    let eng_hook = Arc::clone(&engine_slot);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, _step_index| {
            let (mu, cv) = &*scen_hook;
            let mut s = mu.lock().unwrap();
            let current_step = s.steps_seen;
            s.steps_seen += 1;
            if current_step != s.target_step {
                return;
            }
            match s.mode {
                0 => {
                    let job = s.job;
                    drop(s);
                    if let Some(ref eng) = *eng_hook.lock().unwrap() {
                        eng.cancel(job);
                        cr_hook.store(true, Ordering::Release);
                    }
                }
                3 => {
                    s.entered = true;
                    cv.notify_all();
                    while !s.released {
                        s = cv.wait(s).unwrap();
                    }
                }
                4 => {
                    let wrong = s.job + 17;
                    drop(s);
                    if let Some(ref eng) = *eng_hook.lock().unwrap() {
                        eng.cancel(wrong);
                    }
                }
                _ => {}
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

    let fcfg = FakeModelConfig {
        model_id,
        samples_per_word: 64,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "cancel_1000");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);
    *engine_slot.lock().unwrap() = Some(Arc::clone(&engine));

    let words = ["alpha", "beta", "gamma", "delta", "echo", "foxtrot"];
    let speeds = [0.8f32, 1.0f32, 1.25f32];
    let mut rng = XorShift64(0xCAFE_BABE_1234_5678);

    for iter in 0..1_000usize {
        let n_sentences = 1 + rng.range(3);
        let mut text = String::new();
        let mut total_words = 0usize;
        for si in 0..n_sentences {
            if si > 0 {
                text.push(' ');
            }
            let nw = 1 + rng.range(3);
            for wi in 0..nw {
                if wi > 0 {
                    text.push(' ');
                }
                text.push_str(words[rng.range(words.len())]);
                total_words += 1;
            }
            text.push('.');
        }

        let speed = speeds[rng.range(speeds.len())];
        let mode = rng.range(6);
        let target_step = rng.range(total_words);
        let job = 10_000 + iter as i64;
        let expected =
            expected_fake_audio(&text, "v1", speed, fcfg.sample_rate, fcfg.samples_per_word);

        cancel_returned.store(false, Ordering::Release);
        active_job.store(job, Ordering::Release);
        {
            let (mu, _) = &*scenario;
            let mut s = mu.lock().unwrap();
            *s = CancelScenario {
                mode,
                target_step,
                steps_seen: 0,
                job,
                entered: false,
                released: false,
            };
        }

        if mode == 5 && iter > 0 {
            engine.cancel(job - 1);
        }

        let cb_after = AtomicUsize::new(0);
        let (st, res, pcm) = if mode == 3 {
            let eng_spk = Arc::clone(&engine);
            let cr_spk = Arc::clone(&cancel_returned);
            let text_spk = text.clone();
            let speaker = thread::spawn(move || {
                let mut pcm = Vec::new();
                let mut after = 0usize;
                let req = SpeakRequest {
                    text: &text_spk,
                    voice: None,
                    speed,
                    job,
                    route: Route::Auto,
                    pronunciation_rules: true,
                };
                let (st, res) = eng_spk.speak(&req, |c| {
                    if cr_spk.load(Ordering::Acquire) {
                        after += 1;
                    }
                    pcm.extend_from_slice(c.samples);
                    1
                });
                (st, res, pcm, after)
            });

            {
                let (mu, cv) = &*scenario;
                let state = mu.lock().unwrap();
                let (after, timeout) = cv
                    .wait_timeout_while(state, Duration::from_secs(5), |s| !s.entered)
                    .unwrap();
                assert!(!timeout.timed_out() && after.entered, "iter={iter}");
            }
            engine.cancel(job);
            cancel_returned.store(true, Ordering::Release);
            {
                let (mu, cv) = &*scenario;
                let mut s = mu.lock().unwrap();
                s.released = true;
                cv.notify_all();
            }
            let (st, res, pcm, after) = speaker.join().unwrap();
            cb_after.store(after, Ordering::Relaxed);
            (st, res, pcm)
        } else {
            let mut pcm = Vec::new();
            let mut chunk_idx = 0usize;
            let req = SpeakRequest {
                text: &text,
                voice: None,
                speed,
                job,
                route: Route::Auto,
                pronunciation_rules: true,
            };
            let (st, res) = engine.speak(&req, |c| {
                if cancel_returned.load(Ordering::Acquire) {
                    cb_after.fetch_add(1, Ordering::Relaxed);
                }
                pcm.extend_from_slice(c.samples);
                let idx = chunk_idx;
                chunk_idx += 1;
                if mode == 1 && idx == target_step {
                    cancel_returned.store(true, Ordering::Release);
                    return 0;
                }
                if mode == 2 && idx == target_step {
                    engine.cancel(job);
                    cancel_returned.store(true, Ordering::Release);
                    return 1;
                }
                1
            });
            (st, res, pcm)
        };

        assert_eq!(
            cb_after.load(Ordering::Relaxed),
            0,
            "iter={iter} mode={mode}"
        );
        assert_eq!(res.samples, pcm.len() as i64, "iter={iter} mode={mode}");
        assert!(res.text_done <= text.len(), "iter={iter} mode={mode}");

        match mode {
            1 => {
                assert_eq!(st, SirenStatus::Ok, "iter={iter} mode={mode}");
                assert!(res.stopped, "iter={iter} mode={mode}");
                assert!(pcm.len() <= expected.len(), "iter={iter} mode={mode}");
                assert_eq!(
                    pcm.as_slice(),
                    &expected[..pcm.len()],
                    "iter={iter} mode={mode}"
                );
            }
            0 | 2 | 3 => {
                assert_eq!(st, SirenStatus::Cancelled, "iter={iter} mode={mode}");
                assert!(pcm.len() <= expected.len(), "iter={iter} mode={mode}");
                assert_eq!(
                    pcm.as_slice(),
                    &expected[..pcm.len()],
                    "iter={iter} mode={mode}"
                );
            }
            4 | 5 => {
                assert_eq!(st, SirenStatus::Ok, "iter={iter} mode={mode}");
                assert_eq!(pcm, expected, "iter={iter} mode={mode}");
                assert_eq!(res.text_done, text.len(), "iter={iter} mode={mode}");
            }
            _ => unreachable!(),
        }
    }

    // Engine must still be usable after all 1,000 runs.
    let final_text = "still alive after stress";
    let expected = expected_fake_audio(
        final_text,
        "v1",
        1.0,
        fcfg.sample_rate,
        fcfg.samples_per_word,
    );
    let mut pcm = Vec::new();
    let req = SpeakRequest::new(final_text, 999_999);
    let (st, res) = engine.speak(&req, |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected);
    assert_eq!(res.text_done, final_text.len());
}
