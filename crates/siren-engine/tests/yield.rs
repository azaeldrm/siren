// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
fn yield_mid_speech_and_resume_exact_audio() {
    let model_id = make_unique_model_id("yield-mid");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let step3_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_hook = Arc::clone(&gate);
    let step3_hook = Arc::clone(&step3_entered);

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
            } else if step_index == 3 {
                let (mu, cv) = &*step3_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_mid");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let text = "zero one two three four five";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let mut pcm = Vec::new();
        let req = SpeakRequest::new(text, 1);
        let (st, res) = eng_spk.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });

    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    let eng_y = Arc::clone(&engine);
    let yielder = thread::spawn(move || eng_y.yield_hardware(2_000));

    // Wait deterministically until yield_hardware has recorded its request before releasing step 2.
    let wait_start = Instant::now();
    while !engine.is_yield_requested() {
        assert!(
            wait_start.elapsed() < Duration::from_secs(5),
            "timed out waiting for yield_hardware to register"
        );
        thread::yield_now();
    }
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    assert_eq!(yielder.join().unwrap(), SirenStatus::Ok);
    assert_eq!(hooks.yield_count.load(Ordering::Acquire), 1);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    // Step 3 must NOT run while yielded.
    {
        let (mu, cv) = &*step3_entered;
        let state = mu.lock().unwrap();
        let (after, _) = cv
            .wait_timeout_while(state, Duration::from_millis(25), |entered| !*entered)
            .unwrap();
        assert!(!*after, "step 3 must wait until resume()");
    }

    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let (st, _res, pcm) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 1);
    assert!(!hooks.hardware_yielded.load(Ordering::Acquire));
    assert_eq!(pcm, expected);
}

#[test]
fn yield_timeout_still_takes_effect() {
    let model_id = make_unique_model_id("yield-timeout");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yielded = Arc::new((Mutex::new(false), Condvar::new()));
    let step2_entered = Arc::new((Mutex::new(false), Condvar::new()));

    let gate_hook = Arc::clone(&gate);
    let yielded_hook = Arc::clone(&yielded);
    let step2_hook = Arc::clone(&step2_entered);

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
            } else if step_index == 2 {
                let (mu, cv) = &*step2_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
        })),
        on_yield_hook: Some(Arc::new(move |_route| {
            let (mu, cv) = &*yielded_hook;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_timeout");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let text = "zero one two three four";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let mut pcm = Vec::new();
        let req = SpeakRequest::new(text, 2);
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

    assert_eq!(engine.yield_hardware(15), SirenStatus::Timeout);

    // Release step 1; yield must STILL take effect before step 2 starts.
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    {
        let (mu, cv) = &*yielded;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |y| !*y)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    {
        let (mu, cv) = &*step2_entered;
        let state = mu.lock().unwrap();
        let (after, _) = cv
            .wait_timeout_while(state, Duration::from_millis(25), |e| !*e)
            .unwrap();
        assert!(!*after, "step 2 must stay paused until resume()");
    }

    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let (st, pcm) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected);
}

#[test]
fn yield_repeated_yield_and_resume_harmless() {
    let model_id = make_unique_model_id("yield-repeat");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_repeat");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

    assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
    assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
    assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
    assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
    assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
    assert!(!loaded.engine.is_hardware_yielded());

    let text = "one two three";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let req = SpeakRequest::new(text, 7);
    let (st, _) = loaded.engine.speak(&req, |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert!(!hooks.hardware_yielded.load(Ordering::Acquire));
    assert_eq!(pcm, expected);
}

#[test]
fn yield_and_resume_while_idle() {
    let model_id = make_unique_model_id("yield-idle");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_idle");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

    assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
    assert_eq!(hooks.yield_count.load(Ordering::Acquire), 1);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));
    assert!(loaded.engine.is_hardware_yielded());

    // Draft 6: resume_hardware() never blocks; deferred idle clear runs on next speak().
    assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
    assert!(!loaded.engine.is_hardware_yielded());
    let (st, _) = loaded
        .engine
        .speak(&SpeakRequest::new("after idle resume", 1), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(hooks.clear_yield_idle_count.load(Ordering::Acquire), 1);
    assert!(!hooks.hardware_yielded.load(Ordering::Acquire));
}

#[test]
fn yield_cancel_while_yielded_wakes_immediately() {
    let model_id = make_unique_model_id("yield-cancel");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yielded = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_hook = Arc::clone(&gate);
    let yielded_hook = Arc::clone(&yielded);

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
        on_yield_hook: Some(Arc::new(move |_route| {
            let (mu, cv) = &*yielded_hook;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_cancel");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let callbacks = Arc::new(AtomicUsize::new(0));
    let eng_spk = Arc::clone(&engine);
    let cb_spk = Arc::clone(&callbacks);
    let speaker = thread::spawn(move || {
        let req = SpeakRequest::new("zero one two three four", 55);
        eng_spk.speak(&req, |_| {
            cb_spk.fetch_add(1, Ordering::Relaxed);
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

    assert_eq!(engine.yield_hardware(10), SirenStatus::Timeout);
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    {
        let (mu, cv) = &*yielded;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |y| !*y)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    let cb_before = callbacks.load(Ordering::Relaxed);
    let t0 = Instant::now();
    engine.cancel(55);
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert!(t0.elapsed() < Duration::from_millis(500));
    assert_eq!(callbacks.load(Ordering::Relaxed), cb_before);
}

#[test]
fn yield_shutdown_while_yielded_wakes_cleanly() {
    let model_id = make_unique_model_id("yield-shutdown");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yielded = Arc::new((Mutex::new(false), Condvar::new()));
    let gate_hook = Arc::clone(&gate);
    let yielded_hook = Arc::clone(&yielded);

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
        on_yield_hook: Some(Arc::new(move |_route| {
            let (mu, cv) = &*yielded_hook;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_shutdown");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let req = SpeakRequest::new("zero one two three four", 66);
        eng_spk.speak(&req, |_| 1)
    });

    {
        let (mu, cv) = &*gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    assert_eq!(engine.yield_hardware(10), SirenStatus::Timeout);
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    {
        let (mu, cv) = &*yielded;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |y| !*y)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    let t0 = Instant::now();
    engine.shutdown();
    let (st, _) = speaker.join().unwrap();
    assert_ne!(st, SirenStatus::Ok);
    assert!(t0.elapsed() < Duration::from_millis(500));
}

#[derive(Default)]
struct YieldScenario {
    target_step: usize,
    use_barrier: bool,
    entered: bool,
    released: bool,
    yielded: bool,
}

#[test]
fn yield_1000_random_runs() {
    let model_id = make_unique_model_id("yield-1000");
    let scenario = Arc::new((Mutex::new(YieldScenario::default()), Condvar::new()));
    let scen_hook = Arc::clone(&scenario);
    let scen_yield = Arc::clone(&scenario);
    let saw_yield_flag = Arc::new(AtomicBool::new(false));
    let saw_yield_hook = Arc::clone(&saw_yield_flag);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            let (mu, cv) = &*scen_hook;
            let mut s = mu.lock().unwrap();
            if s.use_barrier && step_index == s.target_step {
                s.entered = true;
                cv.notify_all();
                while !s.released {
                    s = cv.wait(s).unwrap();
                }
            }
        })),
        on_yield_hook: Some(Arc::new(move |_route| {
            saw_yield_hook.store(true, Ordering::Release);
            let (mu, cv) = &*scen_yield;
            let mut s = mu.lock().unwrap();
            s.yielded = true;
            cv.notify_all();
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

    let fcfg = FakeModelConfig {
        model_id,
        samples_per_word: 64,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_1000");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let words = ["one", "two", "three", "four", "five", "six"];
    let mut rng = XorShift64(0xDEAD_BEEF_9876_5432);

    for iter in 0..1_000usize {
        let nw = 2 + rng.range(4);
        let mut text = String::new();
        for wi in 0..nw {
            if wi > 0 {
                text.push(' ');
            }
            text.push_str(words[rng.range(words.len())]);
        }
        text.push('.');
        let expected =
            expected_fake_audio(&text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

        let mode = rng.range(5); // 0=yield+resume, 1=repeat yield/resume, 2=idle yield/resume, 3=cancel while yielded, 4=plain
        let target_step = rng.range(nw);
        let job = 20_000 + iter as i64;
        saw_yield_flag.store(false, Ordering::Release);

        {
            let (mu, _) = &*scenario;
            *mu.lock().unwrap() = YieldScenario {
                target_step,
                use_barrier: matches!(mode, 0 | 1 | 3),
                entered: false,
                released: false,
                yielded: false,
            };
        }

        if mode == 2 {
            assert_eq!(engine.yield_hardware(100), SirenStatus::Ok);
            assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        }

        let eng_spk = Arc::clone(&engine);
        let text_spk = text.clone();
        let speaker = thread::spawn(move || {
            let mut pcm = Vec::new();
            let req = SpeakRequest::new(&text_spk, job);
            let (st, res) = eng_spk.speak(&req, |c| {
                pcm.extend_from_slice(c.samples);
                1
            });
            (st, res, pcm)
        });

        if matches!(mode, 0 | 1 | 3) {
            {
                let (mu, cv) = &*scenario;
                let state = mu.lock().unwrap();
                let (after, timeout) = cv
                    .wait_timeout_while(state, Duration::from_secs(5), |s| !s.entered)
                    .unwrap();
                assert!(!timeout.timed_out() && after.entered, "iter={iter}");
            }

            // Trigger yield with a short timeout so we never rely on sleeping, then release the barrier.
            let _ = engine.yield_hardware(1);
            if mode == 1 {
                let _ = engine.yield_hardware(1);
            }
            {
                let (mu, cv) = &*scenario;
                let mut s = mu.lock().unwrap();
                s.released = true;
                cv.notify_all();
            }

            if mode == 3 {
                // Wait until yield actually fired before cancelling, then resume to keep state clean.
                {
                    let (mu, cv) = &*scenario;
                    let state = mu.lock().unwrap();
                    let (after, timeout) = cv
                        .wait_timeout_while(state, Duration::from_secs(5), |s| !s.yielded)
                        .unwrap();
                    assert!(!timeout.timed_out() && after.yielded, "iter={iter}");
                }
                engine.cancel(job);
                let _ = engine.resume_hardware();
            } else {
                // Ensure engine is resumed even if yield fired after the last step.
                {
                    let (mu, cv) = &*scenario;
                    let state = mu.lock().unwrap();
                    let (after, timeout) = cv
                        .wait_timeout_while(state, Duration::from_secs(5), |s| !s.yielded)
                        .unwrap();
                    assert!(!timeout.timed_out() && after.yielded, "iter={iter}");
                }
                assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
                if mode == 1 {
                    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
                }
            }
        }

        let (st, res, pcm) = speaker.join().unwrap();
        assert_eq!(res.samples, pcm.len() as i64, "iter={iter} mode={mode}");

        if mode == 3 {
            // If yield happened after the last step finished, Ok is also valid; otherwise Cancelled.
            if st == SirenStatus::Cancelled {
                assert!(pcm.len() <= expected.len(), "iter={iter}");
                assert_eq!(pcm.as_slice(), &expected[..pcm.len()], "iter={iter}");
            } else {
                assert_eq!(st, SirenStatus::Ok, "iter={iter}");
                assert_eq!(pcm, expected, "iter={iter}");
            }
        } else {
            assert_eq!(st, SirenStatus::Ok, "iter={iter} mode={mode}");
            assert_eq!(pcm, expected, "iter={iter} mode={mode}");
        }
    }
}

#[test]
fn yield_concurrent_idle_yield_and_resume_ordered() {
    let model_id = make_unique_model_id("yield-idle-order");
    let yield_gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yield_gate_hook = Arc::clone(&yield_gate);

    let hooks = Arc::new(FakeHooks {
        on_yield_hook: Some(Arc::new(move |_route| {
            let (mu, cv) = &*yield_gate_hook;
            let mut s = mu.lock().unwrap();
            s.0 = true;
            cv.notify_all();
            while !s.1 {
                s = cv.wait(s).unwrap();
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_idle_order");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let eng_y = Arc::clone(&engine);
    let yielder = thread::spawn(move || eng_y.yield_hardware(2_000));

    // Wait until on_yield_hook is blocked inside the yield transition.
    {
        let (mu, cv) = &*yield_gate;
        let state = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    let resume_done = Arc::new(AtomicBool::new(false));
    let eng_r = Arc::clone(&engine);
    let rd_r = Arc::clone(&resume_done);
    let resumer = thread::spawn(move || {
        let st = eng_r.resume_hardware();
        rd_r.store(true, Ordering::Release);
        st
    });

    // Draft 6: resume_hardware() never blocks even while an idle yield is in flight.
    let wait_start = Instant::now();
    while engine.is_yield_requested() {
        assert!(
            wait_start.elapsed() < Duration::from_secs(5),
            "timed out waiting for resume_hardware() to clear yield_requested"
        );
        thread::yield_now();
    }
    let resume_wait = Instant::now() + Duration::from_secs(2);
    while !resume_done.load(Ordering::Acquire) {
        assert!(
            Instant::now() < resume_wait,
            "resume_hardware() must not block on in-flight idle yield"
        );
        thread::yield_now();
    }
    assert_eq!(resumer.join().unwrap(), SirenStatus::Ok);
    assert!(!engine.is_hardware_yielded());

    // Release on_yield_hook; idle yield finishes seeing yield_requested == false,
    // so it does NOT stay yielded and defers clearing the model flag to the next speak().
    {
        let (mu, cv) = &*yield_gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }

    assert_eq!(yielder.join().unwrap(), SirenStatus::Ok);
    assert_eq!(hooks.yield_count.load(Ordering::Acquire), 1);
    assert!(!engine.is_hardware_yielded());
    let (st, _) = engine.speak(&SpeakRequest::new("after", 1), |_| 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(hooks.clear_yield_idle_count.load(Ordering::Acquire), 1);
    assert!(!hooks.hardware_yielded.load(Ordering::Acquire));
}

#[test]
fn yield_panic_and_resume_error_handling() {
    // 1. panic_on_yield mid-speech must return Failed to yield_hardware() and poison the engine.
    {
        let model_id = make_unique_model_id("yield-panic");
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
                panic_on_yield: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "yield_panic");
        let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
        let engine = Arc::new(loaded.engine);

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            let req = SpeakRequest::new("zero one two three", 1);
            eng_spk.speak(&req, |_| 1)
        });

        {
            let (mu, cv) = &*gate;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0);
        }

        let eng_y = Arc::clone(&engine);
        let yielder = thread::spawn(move || eng_y.yield_hardware(2_000));

        let wait_start = Instant::now();
        while !engine.is_yield_requested() {
            assert!(wait_start.elapsed() < Duration::from_secs(5));
            thread::yield_now();
        }
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }

        let (spk_st, _) = speaker.join().unwrap();
        let y_st = yielder.join().unwrap();
        assert_eq!(spk_st, SirenStatus::Internal);
        assert_eq!(spk_st, SirenStatus::Internal);
        assert_eq!(y_st, SirenStatus::HardwareFailed);

        let (after_st, _) = engine.speak(&SpeakRequest::new("after", 2), |_| 1);
        assert_eq!(after_st, SirenStatus::HardwareFailed);
    }

    // 2. panic_on_resume_hw mid-speech (inside yield_and_cancel_gate) must poison the engine.
    {
        let model_id = make_unique_model_id("resume-panic");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let yielded = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_hook = Arc::clone(&gate);
        let yielded_hook = Arc::clone(&yielded);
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
            on_yield_hook: Some(Arc::new(move |_route| {
                let (mu, cv) = &*yielded_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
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
                panic_on_resume_hw: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "resume_panic");
        let engine = Arc::new(
            Engine::load(make_cpu_config(&dir))
                .expect("load engine")
                .engine,
        );

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            eng_spk.speak(&SpeakRequest::new("zero one two three", 1), |_| 1)
        });
        {
            let (mu, cv) = &*gate;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0);
        }
        assert_eq!(engine.yield_hardware(0), SirenStatus::Timeout);
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &*yielded;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |y| !*y)
                .unwrap();
            assert!(!timeout.timed_out() && *after);
        }
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        let (spk_st, _) = speaker.join().unwrap();
        assert_eq!(spk_st, SirenStatus::Internal);

        let (after_st, _) = engine.speak(&SpeakRequest::new("after", 2), |_| 1);
        assert_eq!(after_st, SirenStatus::HardwareFailed);
    }

    // 3. fail_on_resume_hw mid-speech returns HardwareFailed and leaves engine usable.
    {
        let model_id = make_unique_model_id("resume-fail");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let yielded = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_hook = Arc::clone(&gate);
        let yielded_hook = Arc::clone(&yielded);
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
            on_yield_hook: Some(Arc::new(move |_route| {
                let (mu, cv) = &*yielded_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            })),
            ..Default::default()
        });
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

        let mut fcfg = FakeModelConfig {
            model_id,
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                fail_on_resume_hw: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "resume_fail");
        let engine = Arc::new(
            Engine::load(make_cpu_config(&dir))
                .expect("load engine")
                .engine,
        );

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            eng_spk.speak(&SpeakRequest::new("zero one two three", 1), |_| 1)
        });
        {
            let (mu, cv) = &*gate;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0);
        }
        assert_eq!(engine.yield_hardware(0), SirenStatus::Timeout);
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &*yielded;
            let state = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(state, Duration::from_secs(5), |y| !*y)
                .unwrap();
            assert!(!timeout.timed_out() && *after);
        }
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        let (spk_st, _) = speaker.join().unwrap();
        assert_eq!(spk_st, SirenStatus::HardwareFailed);
        assert!(engine.is_hardware_yielded());
    }
}

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

fn assert_bounded_ops(engine: &Engine, label: &str) {
    let t0 = Instant::now();
    engine.cancel(12345);
    let _ = engine.yield_hardware(100);
    let _ = engine.resume_hardware();
    engine.shutdown();
    assert!(
        t0.elapsed() < Duration::from_millis(750),
        "{label}: bounded ops took {:?}",
        t0.elapsed()
    );
}

#[test]
fn yield_hang_on_yield_mid_speech_auto_and_forced() {
    for mode in [Route::Auto, Route::Npu] {
        let model_id = make_unique_model_id("yield-hang-mid");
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
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_yield: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "yield_hang_mid");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: mode,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        let engine = Arc::new(loaded.engine);

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            let mut pcm = Vec::new();
            let (st, res) = eng_spk.speak(&SpeakRequest::new(text, 1), |c| {
                pcm.extend_from_slice(c.samples);
                1
            });
            (st, res, pcm)
        });

        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0);
        }

        let eng_y = Arc::clone(&engine);
        let yielder = thread::spawn(move || eng_y.yield_hardware(2_000));

        let wait_start = Instant::now();
        while !engine.is_yield_requested() {
            assert!(wait_start.elapsed() < Duration::from_secs(5));
            thread::yield_now();
        }
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }

        let y_st = yielder.join().unwrap();
        if mode == Route::Auto {
            // AUTO falls back to CPU and honors pending yield_requested on CPU.
            assert_eq!(y_st, SirenStatus::Ok);
            assert_eq!(engine.active_route(), Route::Cpu);
            assert!(hooks.hardware_yielded.load(Ordering::Acquire));
            assert_eq!(engine.resume_hardware(), SirenStatus::Ok);

            let (st, res, pcm) = speaker.join().unwrap();
            assert_eq!(st, SirenStatus::Ok);
            assert_eq!(res.route, Route::Cpu);
            assert_eq!(res.fallbacks, 1);
            assert_eq!(pcm, expected);
        } else {
            // Forced poisons and returns Timeout.
            let (st, _, _) = speaker.join().unwrap();
            assert_eq!(st, SirenStatus::Timeout);
            assert_eq!(y_st, SirenStatus::HardwareFailed);
            let (after_st, _) = engine.speak(&SpeakRequest::new("after", 2), |_| 1);
            assert_eq!(after_st, SirenStatus::HardwareFailed);
        }
        assert_bounded_ops(&engine, "yield_hang_mid");
    }
}

#[test]
fn yield_hang_on_yield_idle_auto_and_forced() {
    // AUTO with untried CPU: Timeout, NOT poisoned, resume()+speak() opens CPU.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("yield-hang-idle-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_yield: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "yield_hang_idle_auto");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        assert_eq!(loaded.engine.yield_hardware(2_000), SirenStatus::Timeout);
        assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);

        let text = "alpha beta";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let mut pcm = Vec::new();
        let (st, res) = loaded.engine.speak(&SpeakRequest::new(text, 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert_bounded_ops(&loaded.engine, "yield_hang_idle_auto");
    }

    // Forced: Timeout + poisoned.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("yield-hang-idle-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_yield: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "yield_hang_idle_forced");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Npu,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        assert_eq!(loaded.engine.yield_hardware(2_000), SirenStatus::Timeout);
        let (st, _) = loaded.engine.speak(&SpeakRequest::new("alpha", 1), |_| 1);
        assert_eq!(st, SirenStatus::HardwareFailed);
        assert_bounded_ops(&loaded.engine, "yield_hang_idle_forced");
    }
}

#[test]
fn yield_hang_on_resume_mid_speech_auto_and_forced() {
    for mode in [Route::Auto, Route::Npu] {
        let model_id = make_unique_model_id("resume-hang-mid");
        let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
        let yielded = Arc::new((Mutex::new(false), Condvar::new()));
        let gate_hook = Arc::clone(&gate);
        let yielded_hook = Arc::clone(&yielded);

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
            on_yield_hook: Some(Arc::new(move |_route| {
                let (mu, cv) = &*yielded_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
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
                stall_on_resume_hw: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "resume_hang_mid");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: mode,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        let engine = Arc::new(loaded.engine);

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

        let eng_spk = Arc::clone(&engine);
        let speaker = thread::spawn(move || {
            let mut pcm = Vec::new();
            let (st, res) = eng_spk.speak(&SpeakRequest::new(text, 1), |c| {
                pcm.extend_from_slice(c.samples);
                1
            });
            (st, res, pcm)
        });

        {
            let (mu, cv) = &*gate;
            let st = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
                .unwrap();
            assert!(!timeout.timed_out() && after.0);
        }

        let _ = engine.yield_hardware(10);
        {
            let (mu, cv) = &*gate;
            let mut s = mu.lock().unwrap();
            s.1 = true;
            cv.notify_all();
        }
        {
            let (mu, cv) = &*yielded;
            let st = mu.lock().unwrap();
            let (after, timeout) = cv
                .wait_timeout_while(st, Duration::from_secs(5), |y| !*y)
                .unwrap();
            assert!(!timeout.timed_out() && *after);
        }

        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        let (st, res, pcm) = speaker.join().unwrap();
        if mode == Route::Auto {
            assert_eq!(st, SirenStatus::Ok);
            assert_eq!(res.route, Route::Cpu);
            assert_eq!(res.fallbacks, 1);
            assert_eq!(pcm, expected);
        } else {
            assert_eq!(st, SirenStatus::Timeout);
            let (after_st, _) = engine.speak(&SpeakRequest::new("after", 2), |_| 1);
            assert_eq!(after_st, SirenStatus::HardwareFailed);
        }
        assert_bounded_ops(&engine, "resume_hang_mid");
    }
}

#[test]
fn yield_hang_on_resume_idle_auto_and_forced() {
    // AUTO with untried CPU: Timeout, NOT poisoned, next speak opens CPU.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("resume-hang-idle-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_resume_hw: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "resume_hang_idle_auto");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
        // Draft 6: resume_hardware() never blocks; returns Ok immediately.
        assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
        assert!(!loaded.engine.is_hardware_yielded());

        let text = "alpha beta";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let mut pcm = Vec::new();
        let (st, res) = loaded.engine.speak(&SpeakRequest::new(text, 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Npu);
        assert_eq!(res.fallbacks, 0);
        assert_eq!(pcm, expected);
        assert_bounded_ops(&loaded.engine, "resume_hang_idle_auto");
    }

    // Forced: resume_hardware() never blocks and returns Ok immediately.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("resume-hang-idle-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_resume_hw: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "resume_hang_idle_forced");
        let cfg = EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Npu,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        };
        let loaded = Engine::load(cfg).expect("load");
        assert_eq!(loaded.engine.yield_hardware(100), SirenStatus::Ok);
        assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);
        let (st, _) = loaded.engine.speak(&SpeakRequest::new("alpha", 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_bounded_ops(&loaded.engine, "resume_hang_idle_forced");
    }
}

fn wait_until_speaking(engine: &Engine) {
    let deadline = Instant::now() + Duration::from_secs(2);
    while !engine.is_speaking() {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for speak() thread to enter speaking state"
        );
        thread::sleep(Duration::from_millis(1));
    }
    // Let the speaking thread settle into WaitForResume after acquiring the slot.
    thread::sleep(Duration::from_millis(20));
}

#[test]
fn idle_yield_holds_subsequent_speak_until_resume() {
    let model_id = make_unique_model_id("yield-idle-holds-resume");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_idle_holds_resume");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    assert_eq!(engine.yield_hardware(100), SirenStatus::Ok);
    assert_eq!(hooks.yield_count.load(Ordering::Acquire), 1);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    let text = "one two three";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let audio_chunks = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let chunks_spk = Arc::clone(&audio_chunks);
    let done_spk = Arc::clone(&done);
    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = eng_spk.speak(&SpeakRequest::new(text, 1), |c| {
            chunks_spk.fetch_add(1, Ordering::AcqRel);
            pcm.extend_from_slice(c.samples);
            1
        });
        done_spk.store(true, Ordering::Release);
        (st, res, pcm)
    });

    wait_until_speaking(&engine);
    assert!(
        !done.load(Ordering::Acquire),
        "speak() after idle yield must block until resume()"
    );
    assert_eq!(
        audio_chunks.load(Ordering::Acquire),
        0,
        "must emit zero audio while yielded"
    );
    assert_eq!(
        hooks.speak_start_count.load(Ordering::Acquire),
        0,
        "must not call on_speak_start() while yielded"
    );
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let (st, res, pcm) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.samples, expected.len() as i64);
    assert_eq!(pcm, expected);
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 1);
    assert_eq!(hooks.speak_start_count.load(Ordering::Acquire), 1);
    assert!(!hooks.hardware_yielded.load(Ordering::Acquire));

    // Forced-route fail_on_resume_hw after explicit resume() while speak() waits:
    // must not double-retry or poison the engine.
    let model_id2 = make_unique_model_id("yield-idle-holds-resume-err");
    let resume_attempts = Arc::new(AtomicUsize::new(0));
    let attempts_hook = Arc::clone(&resume_attempts);
    let hooks2 = Arc::new(FakeHooks {
        on_resume_hw_enter: Some(Arc::new(move |_route| {
            attempts_hook.fetch_add(1, Ordering::AcqRel);
        })),
        ..Default::default()
    });
    let _scoped2 = ScopedFakeHooks::new(model_id2.clone(), Arc::clone(&hooks2));

    let mut fcfg2 = FakeModelConfig {
        model_id: model_id2,
        ..Default::default()
    };
    fcfg2.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            fail_on_resume_hw: true,
            ..Default::default()
        },
    );
    let dir2 = FakeModelDir::new(&fcfg2, "yield_idle_holds_resume_err");
    let engine2 = Arc::new(
        Engine::load(make_cpu_config(&dir2))
            .expect("load engine2")
            .engine,
    );

    assert_eq!(engine2.yield_hardware(100), SirenStatus::Ok);
    let done2 = Arc::new(AtomicBool::new(false));
    let done2_spk = Arc::clone(&done2);
    let eng2_spk = Arc::clone(&engine2);
    let speaker2 = thread::spawn(move || {
        let (st, _) = eng2_spk.speak(&SpeakRequest::new("hello", 1), |_| 1);
        done2_spk.store(true, Ordering::Release);
        st
    });

    wait_until_speaking(&engine2);
    assert!(!done2.load(Ordering::Acquire));
    assert_eq!(hooks2.speak_start_count.load(Ordering::Acquire), 0);
    assert_eq!(resume_attempts.load(Ordering::Acquire), 0);

    assert_eq!(engine2.resume_hardware(), SirenStatus::Ok);
    assert_eq!(speaker2.join().unwrap(), SirenStatus::HardwareFailed);
    assert_eq!(
        resume_attempts.load(Ordering::Acquire),
        1,
        "SpeakExitGuard must not retry resume() a second time on forced-route error"
    );
    assert!(hooks2.hardware_yielded.load(Ordering::Acquire));

    // Engine is not poisoned: resume_hardware() never blocks and returns Ok immediately.
    assert_eq!(engine2.resume_hardware(), SirenStatus::Ok);
    assert!(!engine2.is_hardware_yielded());
}

#[test]
fn idle_yield_holds_subsequent_speak_until_cancel() {
    let model_id = make_unique_model_id("yield-idle-holds-cancel");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_idle_holds_cancel");
    let engine = Arc::new(
        Engine::load(make_cpu_config(&dir))
            .expect("load engine")
            .engine,
    );

    assert_eq!(engine.yield_hardware(100), SirenStatus::Ok);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));

    let audio_chunks = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let chunks_spk = Arc::clone(&audio_chunks);
    let done_spk = Arc::clone(&done);
    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let (st, res) = eng_spk.speak(&SpeakRequest::new("one two three", 99), |_| {
            chunks_spk.fetch_add(1, Ordering::AcqRel);
            1
        });
        done_spk.store(true, Ordering::Release);
        (st, res)
    });

    wait_until_speaking(&engine);
    assert!(!done.load(Ordering::Acquire));
    assert_eq!(audio_chunks.load(Ordering::Acquire), 0);
    assert_eq!(hooks.speak_start_count.load(Ordering::Acquire), 0);

    engine.cancel(99);
    let (st, res) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(res.samples, 0);
    assert_eq!(audio_chunks.load(Ordering::Acquire), 0);
    assert_eq!(hooks.speak_start_count.load(Ordering::Acquire), 0);
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 0);
    assert!(
        hooks.hardware_yielded.load(Ordering::Acquire),
        "cancelling a speak waiting on idle yield must keep hardware yielded until resume()"
    );
    assert!(engine.is_yield_requested());

    // After explicit resume(), a new speak succeeds with exact expected PCM.
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let text = "four five";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 100), |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.samples, expected.len() as i64);
    assert_eq!(pcm, expected);
}

#[test]
fn slow_release_400ms_on_npu_does_not_poison_or_fallback() {
    let model_id = make_unique_model_id("slow-release-400ms-npu");
    let hooks = Arc::new(FakeHooks {
        on_yield_hook: Some(Arc::new(|_route| {
            thread::sleep(Duration::from_millis(400));
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "slow_release_400ms_npu");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    };
    let loaded = Engine::load(cfg).expect("load auto engine");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    assert_eq!(loaded.engine.yield_hardware(1_500), SirenStatus::Ok);
    assert_eq!(loaded.engine.resume_hardware(), SirenStatus::Ok);

    let text = "alpha beta gamma";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let (st, res) = loaded.engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Npu);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(pcm, expected);
}

#[test]
fn mid_speech_yield_resume_cancel_clears_model_yield_flag() {
    let model_id = make_unique_model_id("mid-speech-yield-resume-cancel-h1");
    let step_gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yielded_cv = Arc::new((Mutex::new(false), Condvar::new()));
    let model_yielded = Arc::new(AtomicBool::new(false));

    let gate_hook = Arc::clone(&step_gate);
    let yielded_hook = Arc::clone(&yielded_cv);
    let my_yield = Arc::clone(&model_yielded);
    let my_clear = Arc::clone(&model_yielded);
    let my_start = Arc::clone(&model_yielded);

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
        on_yield_hook: Some(Arc::new(move |_route| {
            my_yield.store(true, Ordering::Release);
            let (mu, cv) = &*yielded_hook;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        })),
        on_clear_yield_idle_hook: Some(Arc::new(move |_route| {
            my_clear.store(false, Ordering::Release);
        })),
        on_speak_start_fn: Some(Arc::new(move |_route| {
            if my_start.load(Ordering::Acquire) {
                Err(siren_core::SirenError::hardware_failed(
                    "npu: cannot acquire lease while hardware is yielded",
                ))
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
    let dir = FakeModelDir::new(&fcfg, "mid_speech_yield_resume_cancel_h1");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        ..Default::default()
    };
    let engine = Arc::new(Engine::load(cfg).expect("load auto engine").engine);
    assert_eq!(engine.active_route(), Route::Npu);

    let eng_spk = Arc::clone(&engine);
    let speaker =
        thread::spawn(move || eng_spk.speak(&SpeakRequest::new("zero one two three", 55), |_| 1));

    {
        let (mu, cv) = &*step_gate;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    let _ = engine.yield_hardware(10);
    {
        let (mu, cv) = &*step_gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    {
        let (mu, cv) = &*yielded_cv;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |y| !*y)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    // Cancel and resume while parked in WaitForResume.
    engine.cancel(55);
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(
        hooks.clear_yield_idle_count.load(Ordering::Acquire),
        1,
        "SpeakExitGuard must invoke on_clear_yield_idle() when resume cleared yield without on_resume()"
    );
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 0);
    assert!(
        !model_yielded.load(Ordering::Acquire),
        "model yielded flag must be cleared before next speak()"
    );

    let text = "after clear";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 56), |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm, expected);
}

#[test]
fn short_timeout_yield_pending_release_waits_then_resumes_with_zero_fallbacks() {
    let model_id = make_unique_model_id("short-timeout-pending-release");
    let model_yielded = Arc::new(AtomicBool::new(false));
    let pending_seen = Arc::new(AtomicBool::new(false));
    let my_y = Arc::clone(&model_yielded);
    let my_s = Arc::clone(&model_yielded);
    let ps = Arc::clone(&pending_seen);

    let hooks = Arc::new(FakeHooks {
        on_yield_with_timeout_fn: Some(Arc::new(move |_route, max_wait| {
            my_y.store(true, Ordering::Release);
            if max_wait < Duration::from_secs(3) {
                ps.store(true, Ordering::Release);
                Err(siren_core::SirenError::timeout(
                    "npu: shutdown_dsp still in progress",
                ))
            } else {
                Ok(())
            }
        })),
        on_speak_start_fn: Some(Arc::new(move |route| {
            if route == Route::Npu && my_s.load(Ordering::Acquire) {
                Err(siren_core::SirenError::hardware_failed(
                    "npu: cannot acquire lease while hardware is yielded",
                ))
            } else {
                Ok(())
            }
        })),
        on_clear_yield_idle_hook: Some(Arc::new({
            let my_c = Arc::clone(&model_yielded);
            move |_route| {
                my_c.store(false, Ordering::Release);
            }
        })),
        on_resume_hook: Some(Arc::new({
            let my_r = Arc::clone(&model_yielded);
            move |_route| {
                my_r.store(false, Ordering::Release);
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
    let dir = FakeModelDir::new(&fcfg, "short_timeout_pending_release");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    };
    let engine = Arc::new(Engine::load(cfg).expect("load auto engine").engine);
    assert_eq!(engine.active_route(), Route::Npu);

    assert_eq!(engine.yield_hardware(150), SirenStatus::Timeout);
    assert!(pending_seen.load(Ordering::Acquire));
    assert!(engine.is_yield_requested());

    // Draft 6: resume_hardware() never blocks; deferred clear runs before the next speak().
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert!(!engine.is_hardware_yielded());

    let text = "hello npu";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let (st, res) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert!(!model_yielded.load(Ordering::Acquire));
    assert_eq!(hooks.clear_yield_idle_count.load(Ordering::Acquire), 1);
    assert_eq!(res.route, Route::Npu);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(pcm, expected);

    // Also verify a speak() issued while yield_release_pending is still active completes
    // the full yield and waits until explicit resume().
    assert_eq!(engine.yield_hardware(150), SirenStatus::Timeout);
    let done = Arc::new(AtomicBool::new(false));
    let done_spk = Arc::clone(&done);
    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let (st2, res2) = eng_spk.speak(&SpeakRequest::new("waits cleanly", 2), |_| 1);
        done_spk.store(true, Ordering::Release);
        (st2, res2)
    });
    wait_until_speaking(&engine);
    assert!(!done.load(Ordering::Acquire));
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    let (st2, res2) = speaker.join().unwrap();
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
}

#[test]
fn h1_yield_resume_cancel_race_does_not_call_on_resume_or_poison() {
    let model_id = make_unique_model_id("h1-yield-resume-cancel");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let yielded = Arc::new((Mutex::new(false), Condvar::new()));
    let resume_attempts = Arc::new(AtomicUsize::new(0));
    let speak_end_count = Arc::new(AtomicUsize::new(0));

    let gate_hook = Arc::clone(&gate);
    let yielded_hook = Arc::clone(&yielded);
    let resume_hook = Arc::clone(&resume_attempts);
    let end_hook = Arc::clone(&speak_end_count);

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
        on_yield_hook: Some(Arc::new(move |_route| {
            let (mu, cv) = &*yielded_hook;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        })),
        on_resume_hw_enter: Some(Arc::new(move |_route| {
            resume_hook.fetch_add(1, Ordering::AcqRel);
        })),
        on_speak_end_hook: Some(Arc::new(move |_route| {
            end_hook.fetch_add(1, Ordering::AcqRel);
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

    let mut fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_on_resume_hw: true,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "h1_yield_resume_cancel");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(full_phone()),
        ..Default::default()
    };
    let loaded = Engine::load(cfg).expect("load forced NPU");
    let engine = Arc::new(loaded.engine);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || {
        let req = SpeakRequest::new("zero one two three", 42);
        let eng_cb = Arc::clone(&eng_spk);
        let st = eng_spk.speak_into(
            &req,
            |_| 1,
            |_res| {
                // Deterministically reproduce the yield -> cancel -> resume race right
                // before SpeakExitGuard reconciles !yield_requested && hardware_yielded.
                let _ = eng_cb.resume_hardware();
            },
        );
        (st, ())
    });

    {
        let (mu, cv) = &*gate;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    let _ = engine.yield_hardware(10);
    {
        let (mu, cv) = &*gate;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    {
        let (mu, cv) = &*yielded;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |y| !*y)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    engine.cancel(42);
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(
        resume_attempts.load(Ordering::Acquire),
        0,
        "SpeakExitGuard must not invoke on_resume on exiting speak"
    );
    assert_eq!(speak_end_count.load(Ordering::Acquire), 1);

    // Engine must NOT be poisoned: a subsequent speak (where on_resume isn't needed) succeeds!
    let (st2, _) = engine.speak(&SpeakRequest::new("ok", 43), |_| 1);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(speak_end_count.load(Ordering::Acquire), 2);
}

#[test]
fn m5_cancel_during_on_speak_start_returns_cancelled_promptly() {
    let model_id = make_unique_model_id("m5-cancel-speak-start");
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let entered_hook = Arc::clone(&entered);

    let hooks = Arc::new(FakeHooks {
        on_speak_start_fn: Some(Arc::new(move |_route| {
            {
                let (mu, cv) = &*entered_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
            thread::sleep(Duration::from_millis(200));
            Err(siren_core::SirenError::hardware_failed("npu: VTCM busy"))
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "m5_cancel_speak_start");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(full_phone()),
        ..Default::default()
    };
    let loaded = Engine::load(cfg).expect("load forced NPU");
    let engine = Arc::new(loaded.engine);

    let eng_spk = Arc::clone(&engine);
    let speaker = thread::spawn(move || eng_spk.speak(&SpeakRequest::new("hello", 77), |_| 1));

    {
        let (mu, cv) = &*entered;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |e| !*e)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }

    engine.cancel(77);
    let (st, _) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Cancelled);
    assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 1);
}

#[test]
fn f4_pending_release_resume_before_gate_fake_family() {
    let model_id = make_unique_model_id("f4-pending-release-fake");
    let model_yielded = Arc::new(AtomicBool::new(false));
    let my_y = Arc::clone(&model_yielded);
    let my_r = Arc::clone(&model_yielded);
    let my_s = Arc::clone(&model_yielded);

    let hooks = Arc::new(FakeHooks {
        on_yield_with_timeout_fn: Some(Arc::new(move |_route, max_wait| {
            my_y.store(true, Ordering::Release);
            if max_wait < Duration::from_secs(3) {
                Err(siren_core::SirenError::timeout(
                    "npu: shutdown_dsp still in progress",
                ))
            } else {
                Ok(())
            }
        })),
        on_resume_hook: Some(Arc::new(move |_route| {
            my_r.store(false, Ordering::Release);
        })),
        on_speak_start_fn: Some(Arc::new(move |route| {
            if route == Route::Npu && my_s.load(Ordering::Acquire) {
                Err(siren_core::SirenError::hardware_failed(
                    "npu: cannot acquire lease while hardware is yielded",
                ))
            } else {
                Ok(())
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "f4_pending_release_fake");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    };
    let engine = Arc::new(Engine::load(cfg).expect("load auto engine").engine);
    assert_eq!(engine.active_route(), Route::Npu);

    // 1. Idle yield_hardware(0) returns Timeout with release pending:
    //    yield_requested=true, hardware_yielded=false, yield_release_pending=true, model_yielded=true.
    assert_eq!(engine.yield_hardware(0), SirenStatus::Timeout);
    assert!(model_yielded.load(Ordering::Acquire));

    // 2. Thread A calls speak(), sets speaking=true, and pauses strictly BEFORE yield_and_cancel_gate.
    let gate_sync = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gs_hook = Arc::clone(&gate_sync);
    engine.set_before_speak_gate_hook(Some(Arc::new(move || {
        let (mu, cv) = &*gs_hook;
        let mut s = mu.lock().unwrap();
        s.0 = true;
        cv.notify_all();
        let _g = cv.wait_while(s, |st| !st.1).unwrap();
    })));

    let text = "hello world";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let eng_a = Arc::clone(&engine);
    let thread_a = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = eng_a.speak(&SpeakRequest::new(text, 404), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });

    {
        let (mu, cv) = &*gate_sync;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    // 3. Thread B calls resume() while speaking=true: clears yield_requested and returns Ok
    //    without running DoIdleResume.
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 0);

    // 4. Release Thread A into yield_and_cancel_gate. It MUST see yield_release_pending -> NeedResume,
    //    invoke on_resume once, and finish on NPU with 0 fallbacks.
    {
        let (mu, cv) = &*gate_sync;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    let (st, res, pcm) = thread_a.join().unwrap();
    engine.set_before_speak_gate_hook(None);

    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Npu);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(hooks.resume_count.load(Ordering::Acquire), 1);
    assert!(!model_yielded.load(Ordering::Acquire));
    assert_eq!(pcm, expected);
}

#[test]
fn f4_pending_release_resume_before_gate_npu_owner_hostsim() {
    use siren_hexagon::fastrpc::{DspSlab, DspTransport, SlabMapMode};
    use siren_hexagon::{HostSimTransport, NpuOwner, RESUME_VTCM_WAIT_LIMIT, is_sim_vtcm_held};

    struct SlowShutdownHostSim {
        inner: HostSimTransport,
        shutdown_delay: Duration,
    }

    impl DspTransport for SlowShutdownHostSim {
        fn alloc_slab_with_mode(
            &self,
            bytes: usize,
            mode: SlabMapMode,
        ) -> siren_core::SirenResult<Box<dyn DspSlab>> {
            self.inner.alloc_slab_with_mode(bytes, mode)
        }
        fn invoke(
            &self,
            method: u32,
            ins: &[&[u8]],
            outs: &mut [&mut [u8]],
        ) -> siren_core::SirenResult<()> {
            self.inner.invoke(method, ins, outs)
        }
        fn is_host_sim(&self) -> bool {
            self.inner.is_host_sim()
        }
        fn dsp_arch(&self) -> u32 {
            self.inner.dsp_arch()
        }
        fn shutdown_dsp(&self) {
            thread::sleep(self.shutdown_delay);
            self.inner.shutdown_dsp();
        }
        fn coherency_violations(&self) -> Vec<String> {
            self.inner.coherency_violations()
        }
        fn clear_coherency_violations(&self) {
            self.inner.clear_coherency_violations();
        }
        fn reset_sim_cache(&self) {
            self.inner.reset_sim_cache();
        }
    }

    let sim = HostSimTransport::open_default().expect("open HostSimTransport");
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(SlowShutdownHostSim {
                inner: sim,
                shutdown_delay: Duration::from_millis(60),
            }),
            Duration::from_secs(3),
        )
        .expect("spawn NpuOwner"),
    );
    let client_id = owner
        .acquire_client(RESUME_VTCM_WAIT_LIMIT, None)
        .expect("acquire HostSim NPU client");
    owner
        .release_active_lease(client_id)
        .expect("release initial lease after load");
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());

    let yielded = Arc::new(AtomicBool::new(false));
    let model_id = make_unique_model_id("f4-pending-release-hostsim");

    let hooks = Arc::new(FakeHooks {
        on_yield_with_timeout_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let y = Arc::clone(&yielded);
            move |_route, max_wait| {
                y.store(true, Ordering::Release);
                o.release_active_lease_with_timeout(client_id, max_wait)
            }
        })),
        on_resume_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            let y = Arc::clone(&yielded);
            move |_route| {
                // Mirror NpuStageRunner::on_idle_resume(): drain queued shutdown, then clear yielded.
                o.wait_pending_shutdown().expect("wait_pending_shutdown");
                y.store(false, Ordering::Release);
            }
        })),
        on_speak_start_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let y = Arc::clone(&yielded);
            move |route| {
                if route != Route::Npu {
                    return Ok(());
                }
                // Mirror NpuStageRunner::on_speak_start() guard + real HostSim VTCM lease acquire.
                if y.load(Ordering::Acquire) {
                    return Err(siren_core::SirenError::hardware_failed(
                        "npu: cannot acquire lease while hardware is yielded",
                    ));
                }
                o.acquire_active_lease(client_id, RESUME_VTCM_WAIT_LIMIT, None)?;
                // Prove DSP is live on the real HostSim transport.
                o.submit_dsp_with_abort(None, |t| t.probe().map(|_| ()))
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
        on_clear_yield_idle_hook: Some(Arc::new({
            let y = Arc::clone(&yielded);
            move |_route| {
                y.store(false, Ordering::Release);
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "f4_pending_release_hostsim");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    };
    let engine = Arc::new(Engine::load(cfg).expect("load auto engine").engine);
    assert_eq!(engine.active_route(), Route::Npu);

    // Baseline uninterrupted speak on NPU.
    let text = "steady clear speech";
    let mut baseline_pcm = Vec::new();
    let (st_base, res_base) = engine.speak(&SpeakRequest::new(text, 501), |c| {
        baseline_pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st_base, SirenStatus::Ok);
    assert_eq!(res_base.route, Route::Npu);
    assert_eq!(res_base.fallbacks, 0);
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());

    // Arm an active HostSim lease so idle yield_hardware(0) genuinely queues a real 60 ms
    // HostSim shutdown_dsp() and returns Timeout with yield_release_pending=true.
    owner
        .acquire_active_lease(client_id, RESUME_VTCM_WAIT_LIMIT, None)
        .expect("re-arm lease before yield(0)");
    assert!(owner.is_dsp_initialized());
    assert!(is_sim_vtcm_held());

    // 1. Idle yield_hardware(0) returns Timeout with release still running on owner thread.
    assert_eq!(engine.yield_hardware(0), SirenStatus::Timeout);
    assert!(yielded.load(Ordering::Acquire));
    assert!(!owner.is_poisoned());

    // 2. Thread A calls speak(), sets speaking=true, pauses strictly before yield_and_cancel_gate.
    let gate_sync = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gs_hook = Arc::clone(&gate_sync);
    engine.set_before_speak_gate_hook(Some(Arc::new(move || {
        let (mu, cv) = &*gs_hook;
        let mut s = mu.lock().unwrap();
        s.0 = true;
        cv.notify_all();
        let _g = cv.wait_while(s, |st| !st.1).unwrap();
    })));

    let eng_a = Arc::clone(&engine);
    let thread_a = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = eng_a.speak(&SpeakRequest::new(text, 502), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });

    {
        let (mu, cv) = &*gate_sync;
        let st = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(st, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        assert!(!timeout.timed_out() && after.0);
    }

    // 3. Thread B calls resume() while speaking=true: clears yield_requested, returns Ok.
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);

    // 4. Release Thread A into yield_and_cancel_gate: must invoke NeedResume -> wait_pending_shutdown
    //    -> clear yielded -> acquire real HostSim VTCM -> speak on NPU with 0 fallbacks & bit-identical PCM.
    {
        let (mu, cv) = &*gate_sync;
        let mut s = mu.lock().unwrap();
        s.1 = true;
        cv.notify_all();
    }
    let (st, res, pcm) = thread_a.join().unwrap();
    engine.set_before_speak_gate_hook(None);

    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Npu);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(pcm, baseline_pcm);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());
    assert!(owner.coherency_violations().unwrap().is_empty());

    owner.unregister_client(client_id);
}

#[test]
fn npu_busy_on_mid_speech_resume_switches_cleanly_and_recovers() {
    let model_id = make_unique_model_id("busy-mid-speech-resume");
    let busy_resume = Arc::new(AtomicBool::new(true));
    let br = Arc::clone(&busy_resume);
    let hooks = Arc::new(FakeHooks {
        on_resume_hw_fn: Some(Arc::new(move |route| {
            if route == Route::Npu && br.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy on resume"))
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
    let dir = FakeModelDir::new(&fcfg, "busy_mid_speech_resume");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            ..Default::default()
        })
        .expect("load auto")
        .engine,
    );

    let text = "First sentence here. Second sentence follows.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let eng_y = Arc::clone(&engine);
    let yield_done = Arc::new(AtomicBool::new(false));
    let yd = Arc::clone(&yield_done);
    let mut pcm = Vec::new();
    let mut segs = Vec::new();
    let (st, res) = engine.speak(&SpeakRequest::new(text, 10), |c| {
        pcm.extend_from_slice(c.samples);
        if c.segment_end {
            segs.push((c.segment, c.text_start, c.text_end));
            if c.segment == 0 && !yd.swap(true, Ordering::AcqRel) {
                // Set yield_requested=true without blocking inside the audio callback.
                let _ = eng_y.yield_hardware(0);
                // Once speak() parks in yield_and_cancel_gate, resume so on_resume() hits Busy.
                let eng_r = Arc::clone(&eng_y);
                thread::spawn(move || {
                    assert_eq!(eng_r.yield_hardware(500), SirenStatus::Ok);
                    thread::sleep(Duration::from_millis(20));
                    let _ = eng_r.resume_hardware();
                });
            }
        }
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(res.fallbacks, 1);
    assert_eq!(pcm, expected);
    assert_eq!(segs.len(), 2);

    // Free NPU -> next speak returns to NPU and drops GPU worker.
    busy_resume.store(false, Ordering::Release);
    let (st2, res2, pcm2) = {
        let mut p = Vec::new();
        let (s, r) = engine.speak(&SpeakRequest::new(text, 11), |c| {
            p.extend_from_slice(c.samples);
            1
        });
        (s, r, p)
    };
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
}

fn hostsim_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn npu_busy_hostsim_before_and_after_wait_limit() {
    let _hostsim_guard = hostsim_test_guard();
    use siren_hexagon::{HostSimTransport, NpuOwner, RESUME_VTCM_WAIT_LIMIT, SimExternalVtcmLease};

    let sim = HostSimTransport::open_default().expect("open HostSimTransport");
    let owner = Arc::new(NpuOwner::new(Box::new(sim), Duration::from_secs(3)).unwrap());
    let client_id = owner
        .acquire_client(RESUME_VTCM_WAIT_LIMIT, None)
        .expect("acquire");
    owner.release_active_lease(client_id).unwrap();

    let model_id = make_unique_model_id("hostsim-wait-limit");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                o.acquire_active_lease(client_id, max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT), None)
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
    let dir = FakeModelDir::new(&fcfg, "hostsim_wait_limit");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(3),
        ..Default::default()
    })
    .expect("load auto")
    .engine;

    let text = "wait limit check.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // 1. Busy ending BEFORE wait limit (W - 200 ms = 800 ms): stays on NPU, 0 fallbacks.
    {
        let ext = SimExternalVtcmLease::try_acquire().expect("ext hold before limit");
        let releaser = thread::spawn(move || {
            thread::sleep(RESUME_VTCM_WAIT_LIMIT.saturating_sub(Duration::from_millis(200)));
            drop(ext);
        });
        let mut pcm = Vec::new();
        let (st, res) = engine.speak(&SpeakRequest::new(text, 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        releaser.join().unwrap();
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Npu);
        assert_eq!(res.fallbacks, 0);
        assert_eq!(pcm, expected);
        assert_eq!(hooks.open_count(Route::Gpu), 0);
    }

    // 2. Busy ending AFTER wait limit (W + 250 ms = 1250 ms): temporary fallback to GPU.
    {
        let ext = SimExternalVtcmLease::try_acquire().expect("ext hold after limit");
        let releaser = thread::spawn(move || {
            thread::sleep(RESUME_VTCM_WAIT_LIMIT + Duration::from_millis(250));
            drop(ext);
        });
        let mut pcm = Vec::new();
        let (st, res) = engine.speak(&SpeakRequest::new(text, 2), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        releaser.join().unwrap();
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert!(!owner.is_poisoned());
    }

    // 3. Next speak after release: back on NPU, 0 fallbacks, GPU dropped.
    let mut pcm3 = Vec::new();
    let (st3, res3) = engine.speak(&SpeakRequest::new(text, 3), |c| {
        pcm3.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Npu);
    assert_eq!(res3.fallbacks, 0);
    assert_eq!(pcm3, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
}

#[test]
fn npu_busy_two_engines_sharing_npu_owner_hostsim() {
    let _hostsim_guard = hostsim_test_guard();
    use siren_hexagon::{HostSimTransport, NpuOwner, RESUME_VTCM_WAIT_LIMIT, SimExternalVtcmLease};

    let sim = HostSimTransport::open_default().expect("open HostSimTransport");
    let owner = Arc::new(NpuOwner::new(Box::new(sim), Duration::from_secs(3)).unwrap());
    let cid_a = owner.acquire_client(RESUME_VTCM_WAIT_LIMIT, None).unwrap();
    let cid_b = owner.acquire_client(RESUME_VTCM_WAIT_LIMIT, None).unwrap();
    owner.release_active_lease(cid_a).unwrap();
    owner.release_active_lease(cid_b).unwrap();

    let make_eng = |tag: &str, cid| {
        let model_id = make_unique_model_id(tag);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new({
                let o = Arc::clone(&owner);
                move |route, max_wait| {
                    if route != Route::Npu {
                        return Ok(());
                    }
                    o.acquire_active_lease(cid, max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT), None)
                }
            })),
            on_speak_end_hook: Some(Arc::new({
                let o = Arc::clone(&owner);
                move |route| {
                    if route == Route::Npu {
                        let _ = o.release_active_lease(cid);
                    }
                }
            })),
            ..Default::default()
        });
        let scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, tag);
        let engine = Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_secs(3),
            ..Default::default()
        })
        .expect("load auto")
        .engine;
        (engine, fcfg, hooks, scoped, dir)
    };

    let (eng_a, fcfg_a, hooks_a, _sa, _da) = make_eng("shared-a", cid_a);
    let (eng_b, fcfg_b, _hooks_b, _sb, _db) = make_eng("shared-b", cid_b);

    let text = "shared npu check.";
    let exp_a = expected_fake_audio(text, "v1", 1.0, fcfg_a.sample_rate, fcfg_a.samples_per_word);
    let exp_b = expected_fake_audio(text, "v1", 1.0, fcfg_b.sample_rate, fcfg_b.samples_per_word);

    // 1. Genuine concurrent overlap: Engine A and Engine B speak on NPU at the same time.
    let (eng_a_arc, eng_b_arc) = (Arc::new(eng_a), Arc::new(eng_b));
    let both_entered = Arc::new((Mutex::new(0usize), Condvar::new()));
    let be_a = Arc::clone(&both_entered);
    let be_b = Arc::clone(&both_entered);
    let ea_t = Arc::clone(&eng_a_arc);
    let eb_t = Arc::clone(&eng_b_arc);
    let ta = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = ea_t.speak(&SpeakRequest::new(text, 10), |c| {
            if pcm.is_empty() {
                let (mu, cv) = &*be_a;
                let mut g = mu.lock().unwrap();
                *g += 1;
                cv.notify_all();
                let _ = cv.wait_timeout_while(g, Duration::from_secs(2), |n| *n < 2);
            }
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });
    let tb = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = eb_t.speak(&SpeakRequest::new(text, 11), |c| {
            if pcm.is_empty() {
                let (mu, cv) = &*be_b;
                let mut g = mu.lock().unwrap();
                *g += 1;
                cv.notify_all();
                let _ = cv.wait_timeout_while(g, Duration::from_secs(2), |n| *n < 2);
            }
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });
    let (sa, ra, pa) = ta.join().unwrap();
    let (sb, rb, pb) = tb.join().unwrap();
    assert_eq!(sa, SirenStatus::Ok);
    assert_eq!(sb, SirenStatus::Ok);
    assert_eq!(ra.route, Route::Npu);
    assert_eq!(rb.route, Route::Npu);
    assert_eq!(ra.fallbacks, 0);
    assert_eq!(rb.fallbacks, 0);
    assert_eq!(pa, exp_a);
    assert_eq!(pb, exp_b);

    // 2. Hold VTCM externally while both engines attempt to speak concurrently.
    let ext = SimExternalVtcmLease::try_acquire().expect("external hold");
    let ea_t2 = Arc::clone(&eng_a_arc);
    let eb_t2 = Arc::clone(&eng_b_arc);
    let ta2 = thread::spawn(move || ea_t2.speak(&SpeakRequest::new(text, 12), |_| 1));
    let tb2 = thread::spawn(move || eb_t2.speak(&SpeakRequest::new(text, 13), |_| 1));
    let (st_a1, res_a1) = ta2.join().unwrap();
    let (st_b1, res_b1) = tb2.join().unwrap();
    assert_eq!(st_a1, SirenStatus::Ok);
    assert_eq!(st_b1, SirenStatus::Ok);
    assert_eq!(res_a1.route, Route::Gpu);
    assert_eq!(res_b1.route, Route::Gpu);
    assert_eq!(res_a1.fallbacks, 1);
    assert_eq!(res_b1.fallbacks, 1);
    drop(ext);

    // 3. Both engines recover cleanly to NPU after release and drop their GPU fallbacks.
    let mut pcm_a = Vec::new();
    let (st_a2, res_a2) = eng_a_arc.speak(&SpeakRequest::new(text, 2), |c| {
        pcm_a.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st_a2, SirenStatus::Ok);
    assert_eq!(res_a2.route, Route::Npu);
    assert_eq!(res_a2.fallbacks, 0);
    assert_eq!(pcm_a, exp_a);
    assert_eq!(hooks_a.live_workers(Route::Gpu), 0);

    let mut pcm_b = Vec::new();
    let (st_b, res_b) = eng_b_arc.speak(&SpeakRequest::new(text, 3), |c| {
        pcm_b.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st_b, SirenStatus::Ok);
    assert_eq!(res_b.route, Route::Npu);
    assert_eq!(res_b.fallbacks, 0);
    assert_eq!(pcm_b, exp_b);
    assert!(!owner.is_poisoned());
}

#[test]
fn npu_busy_cancel_while_waiting_hostsim_is_prompt() {
    let _hostsim_guard = hostsim_test_guard();
    use siren_hexagon::{HostSimTransport, NpuOwner, RESUME_VTCM_WAIT_LIMIT, SimExternalVtcmLease};

    let sim = HostSimTransport::open_default().expect("open HostSimTransport");
    let owner = Arc::new(NpuOwner::new(Box::new(sim), Duration::from_secs(3)).unwrap());
    let cid = owner.acquire_client(RESUME_VTCM_WAIT_LIMIT, None).unwrap();
    owner.release_active_lease(cid).unwrap();

    let model_id = make_unique_model_id("hostsim-cancel-wait");
    let hooks_cell: Arc<Mutex<Option<std::sync::Weak<FakeHooks>>>> = Arc::new(Mutex::new(None));
    let hc_start = Arc::clone(&hooks_cell);
    let hc_resume = Arc::clone(&hooks_cell);
    let entered_wait = Arc::new((Mutex::new(false), Condvar::new()));
    let ew_start = Arc::clone(&entered_wait);
    let ew_resume = Arc::clone(&entered_wait);

    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                let check = hc_start
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade)
                    .and_then(|h| h.cancel_check());
                {
                    let (mu, cv) = &*ew_start;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    check.as_ref(),
                )
            }
        })),
        on_resume_hw_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route != Route::Npu {
                    return Ok(());
                }
                let check = hc_resume
                    .lock()
                    .unwrap()
                    .as_ref()
                    .and_then(std::sync::Weak::upgrade)
                    .and_then(|h| h.cancel_check());
                {
                    let (mu, cv) = &*ew_resume;
                    *mu.lock().unwrap() = true;
                    cv.notify_all();
                }
                o.acquire_active_lease_with_cancel(
                    cid,
                    RESUME_VTCM_WAIT_LIMIT,
                    None,
                    check.as_ref(),
                )
            }
        })),
        on_yield_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
                }
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
                }
            }
        })),
        ..Default::default()
    });
    *hooks_cell.lock().unwrap() = Some(Arc::downgrade(&hooks));
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "hostsim_cancel_wait");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_secs(3),
            ..Default::default()
        })
        .expect("load auto")
        .engine,
    );

    // 1. Engine-level cancel(job) during speak-start busy wait.
    let ext1 = SimExternalVtcmLease::try_acquire().expect("external hold 1");
    let eng1 = Arc::clone(&engine);
    let spk1 = thread::spawn(move || eng1.speak(&SpeakRequest::new("hello.", 1), |_| 1));
    {
        let (mu, cv) = &*entered_wait;
        let g = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(g, Duration::from_secs(2), |e| !*e)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }
    thread::sleep(Duration::from_millis(80));
    let t0 = Instant::now();
    engine.cancel(1);
    let (st1, _) = spk1.join().unwrap();
    let elapsed1 = t0.elapsed();
    assert_eq!(st1, SirenStatus::Cancelled);
    assert!(
        elapsed1 < Duration::from_millis(350),
        "speak-start cancel during busy wait took too long: {elapsed1:?}"
    );
    drop(ext1);

    // 2. Engine-level cancel(job) during mid-speech resume busy wait (MEDIUM-2).
    *entered_wait.0.lock().unwrap() = false;
    let eng2 = Arc::clone(&engine);
    let yd = Arc::new(AtomicBool::new(false));
    let yd_cb = Arc::clone(&yd);
    let ext_holder: Arc<Mutex<Option<SimExternalVtcmLease>>> = Arc::new(Mutex::new(None));
    let eh_cb = Arc::clone(&ext_holder);
    let spk2 = thread::spawn(move || {
        eng2.speak(
            &SpeakRequest::new("First sentence. Second sentence.", 2),
            |c| {
                if c.segment == 0 && c.segment_end && !yd_cb.swap(true, Ordering::AcqRel) {
                    let _ = eng2.yield_hardware(0);
                    let eng_r = Arc::clone(&eng2);
                    let eh = Arc::clone(&eh_cb);
                    thread::spawn(move || {
                        assert_eq!(eng_r.yield_hardware(500), SirenStatus::Ok);
                        *eh.lock().unwrap() =
                            Some(SimExternalVtcmLease::try_acquire().expect("external hold 2"));
                        assert_eq!(eng_r.resume_hardware(), SirenStatus::Ok);
                    });
                }
                1
            },
        )
    });
    {
        let (mu, cv) = &*entered_wait;
        let g = mu.lock().unwrap();
        let (after, timeout) = cv
            .wait_timeout_while(g, Duration::from_secs(2), |e| !*e)
            .unwrap();
        assert!(!timeout.timed_out() && *after);
    }
    thread::sleep(Duration::from_millis(80));
    let t1 = Instant::now();
    engine.cancel(2);
    let (st2, _) = spk2.join().unwrap();
    let elapsed2 = t1.elapsed();
    assert_eq!(st2, SirenStatus::Cancelled);
    assert!(
        elapsed2 < Duration::from_millis(350),
        "mid-speech resume cancel during busy wait took too long: {elapsed2:?}"
    );
    drop(ext_holder.lock().unwrap().take());
    assert!(!owner.is_poisoned());

    // 3. Recovery: next speak succeeds cleanly on NPU with 0 fallbacks.
    let (st_ok, res_ok) = engine.speak(&SpeakRequest::new("after cancel.", 3), |_| 1);
    assert_eq!(st_ok, SirenStatus::Ok);
    assert_eq!(res_ok.route, Route::Npu);
    assert_eq!(res_ok.fallbacks, 0);
}

#[test]
fn high3_mid_speech_busy_parked_primary_clears_speech_before_idle_pause_resume() {
    let _hostsim_guard = hostsim_test_guard();
    use siren_hexagon::{HostSimTransport, NpuOwner, RESUME_VTCM_WAIT_LIMIT, is_sim_vtcm_held};

    let sim = HostSimTransport::open_default().expect("open HostSimTransport");
    let owner = Arc::new(NpuOwner::new(Box::new(sim), Duration::from_secs(3)).unwrap());
    let cid = owner.acquire_client(RESUME_VTCM_WAIT_LIMIT, None).unwrap();
    owner.release_active_lease(cid).unwrap();

    let in_speak = Arc::new(AtomicBool::new(false));
    let busy_resume = Arc::new(AtomicBool::new(true));
    let model_id = make_unique_model_id("high3-mid-speech-idle-resume");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let ins = Arc::clone(&in_speak);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                ins.store(true, Ordering::Release);
                match o.acquire_active_lease(cid, max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT), None)
                {
                    Ok(()) => Ok(()),
                    Err(e) => {
                        ins.store(false, Ordering::Release);
                        Err(e)
                    }
                }
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            let ins = Arc::clone(&in_speak);
            move |route| {
                if route == Route::Npu {
                    ins.store(false, Ordering::Release);
                    let _ = o.release_active_lease(cid);
                }
            }
        })),
        on_resume_hw_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let ins = Arc::clone(&in_speak);
            let br = Arc::clone(&busy_resume);
            move |route| {
                if route != Route::Npu {
                    return Ok(());
                }
                // Mirror KokoroEngineModel::on_resume(): branch on in_speak!
                if ins.load(Ordering::Acquire) {
                    if br.load(Ordering::Acquire) {
                        return Err(siren_core::SirenError::npu_busy("npu: VTCM busy on resume"));
                    }
                    o.acquire_active_lease(cid, RESUME_VTCM_WAIT_LIMIT, None)
                } else {
                    Ok(())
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
    let dir = FakeModelDir::new(&fcfg, "high3_mid_speech_idle_resume");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Auto,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_secs(3),
            ..Default::default()
        })
        .expect("load auto")
        .engine,
    );
    engine.set_fallback_idle_timeout(Duration::from_millis(120));

    let text = "First sentence here. Second sentence follows.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let eng_y = Arc::clone(&engine);
    let yd = Arc::new(AtomicBool::new(false));
    let yd_cb = Arc::clone(&yd);
    let mut pcm = Vec::new();
    let (st, res) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm.extend_from_slice(c.samples);
        if c.segment == 0 && c.segment_end && !yd_cb.swap(true, Ordering::AcqRel) {
            let _ = eng_y.yield_hardware(0);
            let eng_r = Arc::clone(&eng_y);
            thread::spawn(move || {
                assert_eq!(eng_r.yield_hardware(500), SirenStatus::Ok);
                thread::sleep(Duration::from_millis(20));
                let _ = eng_r.resume_hardware();
            });
        }
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(pcm, expected);
    assert!(
        !in_speak.load(Ordering::Acquire),
        "HIGH-3: parked primary must clear stale in_speak/Speech state"
    );

    // Wait for GPU idle drop.
    let deadline = Instant::now() + Duration::from_millis(500);
    while hooks.live_workers(Route::Gpu) > 0 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(hooks.live_workers(Route::Gpu), 0);

    // Pause + resume while idle (even with busy_resume still true!): must take idle
    // resume path, return Ok (not Busy), and hold ZERO VTCM while idle.
    assert_eq!(engine.yield_hardware(500), SirenStatus::Ok);
    assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
    assert!(!owner.is_dsp_initialized());
    assert!(!is_sim_vtcm_held());
}

struct TestBarrierGate {
    mu: Mutex<bool>,
    cv: Condvar,
}

impl TestBarrierGate {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            mu: Mutex::new(false),
            cv: Condvar::new(),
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

struct ReleaseBarrierOnDrop(Arc<TestBarrierGate>);

impl Drop for ReleaseBarrierOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct DummyEngineSlab(Vec<u8>, siren_hexagon::SlabMapMode);

impl siren_hexagon::DspSlab for DummyEngineSlab {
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
    fn map_mode(&self) -> siren_hexagon::SlabMapMode {
        self.1
    }
}

struct HungOrSlowNpuTransport {
    hang_init: bool,
    init_gate: Arc<TestBarrierGate>,
    init_entered: Arc<TestBarrierGate>,
    init_entered_at: Arc<Mutex<Option<Instant>>>,
    init_sleep_first: Duration,
    init_calls: AtomicUsize,
    first_init_done: Arc<AtomicBool>,
}

impl siren_hexagon::DspTransport for HungOrSlowNpuTransport {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: siren_hexagon::SlabMapMode,
    ) -> siren_core::SirenResult<Box<dyn siren_hexagon::DspSlab>> {
        Ok(Box::new(DummyEngineSlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(
        &self,
        method: u32,
        _ins: &[&[u8]],
        outs: &mut [&mut [u8]],
    ) -> siren_core::SirenResult<()> {
        use siren_hexagon::wire::{
            SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE, SIREN_DSP_WIRE_VER,
            SirenDspInitOut, SirenDspProbeOut, as_bytes,
        };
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
                let n = self.init_calls.fetch_add(1, Ordering::AcqRel);
                if self.hang_init {
                    *self.init_entered_at.lock().unwrap() = Some(Instant::now());
                    self.init_entered.release();
                    self.init_gate.wait();
                } else if n == 0 && !self.init_sleep_first.is_zero() {
                    thread::sleep(self.init_sleep_first);
                    self.first_init_done.store(true, Ordering::Release);
                }
                let out = SirenDspInitOut {
                    status: 0,
                    vtcm_bytes: 8 * 1024 * 1024,
                    hmx_ok: 1,
                    ..SirenDspInitOut::default()
                };
                outs[0].copy_from_slice(as_bytes(&out));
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
fn hung_npu_start_busy_first_then_poisons_after_3s_no_more_probes_and_clean_unload() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};

    let init_gate = TestBarrierGate::new();
    let _release_init = ReleaseBarrierOnDrop(Arc::clone(&init_gate));
    let init_entered = TestBarrierGate::new();
    let init_entered_at = Arc::new(Mutex::new(None));

    let owner = Arc::new(
        NpuOwner::new(
            Box::new(HungOrSlowNpuTransport {
                hang_init: true,
                init_gate,
                init_entered: Arc::clone(&init_entered),
                init_entered_at: Arc::clone(&init_entered_at),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                first_init_done: Arc::new(AtomicBool::new(false)),
            }),
            DEFAULT_NPU_CALL_TIMEOUT,
        )
        .unwrap(),
    );
    let cid = NpuClientId(1);
    let npu_probe_calls = Arc::new(AtomicUsize::new(0));

    let model_id = make_unique_model_id("f1-hung-npu-start");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let calls = Arc::clone(&npu_probe_calls);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                calls.fetch_add(1, Ordering::AcqRel);
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    None,
                )
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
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
    let dir = FakeModelDir::new(&fcfg, "f1_hung_npu_start");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: DEFAULT_NPU_CALL_TIMEOUT,
        ..Default::default()
    })
    .expect("load auto")
    .engine;

    let text = "hung npu start check.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speech 1: hits 1.0 s busy cap -> falls back to GPU, NPU parked, NOT poisoned.
    let mut pcm1 = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm1.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);
    assert_eq!(pcm1, expected);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert_eq!(npu_probe_calls.load(Ordering::Acquire), 1);

    // Wait until > 3.0 s since the hung init actually entered the transport.
    init_entered.wait();
    let entered_at = init_entered_at
        .lock()
        .unwrap()
        .expect("init_entered_at must be set before init_entered releases");
    let target = entered_at + DEFAULT_NPU_CALL_TIMEOUT + Duration::from_millis(200);
    if let Some(rem) = target.checked_duration_since(Instant::now()) {
        thread::sleep(rem);
    }

    // Speech 2: quick probe observes in-flight call >= 3.0 s -> poisons owner, drops NPU.
    let mut pcm2 = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 2), |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Gpu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert!(owner.is_poisoned());
    assert!(owner.is_transport_hung());
    let probes_after_s2 = npu_probe_calls.load(Ordering::Acquire);
    assert_eq!(probes_after_s2, 2);

    // Speech 3 & 4: stay on GPU with ZERO additional NPU probes.
    for job in [3, 4] {
        let mut pcm = Vec::new();
        let (st, res) = engine.speak(&SpeakRequest::new(text, job), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert_eq!(res.fallbacks, 0);
        assert_eq!(pcm, expected);
    }
    assert_eq!(npu_probe_calls.load(Ordering::Acquire), probes_after_s2);

    // Unload completes cleanly and promptly.
    let t_drop = Instant::now();
    drop(engine);
    drop(owner);
    assert!(
        t_drop.elapsed() < Duration::from_millis(500),
        "unload hung: {:?}",
        t_drop.elapsed()
    );
}

#[test]
fn slow_npu_start_1500ms_busy_never_poisons_and_returns_to_npu() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};

    let first_init_done = Arc::new(AtomicBool::new(false));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(HungOrSlowNpuTransport {
                hang_init: false,
                init_gate: TestBarrierGate::new(),
                init_entered: TestBarrierGate::new(),
                init_entered_at: Arc::new(Mutex::new(None)),
                init_sleep_first: Duration::from_millis(1_500),
                init_calls: AtomicUsize::new(0),
                first_init_done: Arc::clone(&first_init_done),
            }),
            DEFAULT_NPU_CALL_TIMEOUT,
        )
        .unwrap(),
    );
    let cid = NpuClientId(1);

    let model_id = make_unique_model_id("f1-slow-npu-start");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    None,
                )
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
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
    let dir = FakeModelDir::new(&fcfg, "f1_slow_npu_start");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: DEFAULT_NPU_CALL_TIMEOUT,
        ..Default::default()
    })
    .expect("load auto")
    .engine;

    let text = "slow npu start check.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speech 1: hits 1.0 s busy cap -> falls back to GPU, NOT poisoned.
    let mut pcm1 = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm1.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);
    assert_eq!(pcm1, expected);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());

    // Wait for the 1.5 s init call (and its abandoned shutdown) to complete.
    let wait_deadline = Instant::now() + Duration::from_millis(2_500);
    while !first_init_done.load(Ordering::Acquire) && Instant::now() < wait_deadline {
        thread::sleep(Duration::from_millis(10));
    }
    assert!(first_init_done.load(Ordering::Acquire));
    thread::sleep(Duration::from_millis(50));

    // Speech 2: quick probe succeeds -> back on NPU, GPU worker dropped.
    let mut pcm2 = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 2), |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
}

struct CaseABContentionTransport {
    mode: Arc<AtomicUsize>, // 0 = free, 1 = Case A (hmx_ok=0, step=8), 2 = Case B (vtcm=4MiB)
    init_calls: Arc<AtomicUsize>,
    shutdown_calls: Arc<AtomicUsize>,
}

impl siren_hexagon::DspTransport for CaseABContentionTransport {
    fn alloc_slab_with_mode(
        &self,
        bytes: usize,
        mode: siren_hexagon::SlabMapMode,
    ) -> siren_core::SirenResult<Box<dyn siren_hexagon::DspSlab>> {
        Ok(Box::new(DummyEngineSlab(vec![0u8; bytes.max(128)], mode)))
    }

    fn invoke(
        &self,
        method: u32,
        _ins: &[&[u8]],
        outs: &mut [&mut [u8]],
    ) -> siren_core::SirenResult<()> {
        use siren_hexagon::wire::{
            SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT, SIREN_DSP_METHOD_PROBE,
            SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SirenDspInitOut, SirenDspProbeOut,
            as_bytes,
        };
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
            }
            SIREN_DSP_METHOD_INIT => {
                self.init_calls.fetch_add(1, Ordering::AcqRel);
                let out = match self.mode.load(Ordering::Acquire) {
                    1 => SirenDspInitOut {
                        status: 0,
                        vtcm_bytes: FULL_VTCM,
                        hmx_ok: 0,
                        hmx_step: 8,
                        hmx_rc: -1,
                        ..SirenDspInitOut::default()
                    },
                    2 => SirenDspInitOut {
                        status: 0,
                        vtcm_bytes: 4 * 1024 * 1024,
                        hmx_ok: 1,
                        hmx_step: 0,
                        hmx_rc: 0,
                        ..SirenDspInitOut::default()
                    },
                    _ => SirenDspInitOut {
                        status: 0,
                        vtcm_bytes: FULL_VTCM,
                        hmx_ok: 1,
                        hmx_step: 0,
                        hmx_rc: 0,
                        ..SirenDspInitOut::default()
                    },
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
        false
    }

    fn dsp_arch(&self) -> u32 {
        75
    }
}

#[test]
fn engine_auto_case_a_and_case_b_contention_parks_npu_speaks_gpu_and_recovers_after_idle() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};

    let mode = Arc::new(AtomicUsize::new(0)); // free at load
    let init_calls = Arc::new(AtomicUsize::new(0));
    let shutdown_calls = Arc::new(AtomicUsize::new(0));
    let owner = Arc::new(
        NpuOwner::new(
            Box::new(CaseABContentionTransport {
                mode: Arc::clone(&mode),
                init_calls: Arc::clone(&init_calls),
                shutdown_calls: Arc::clone(&shutdown_calls),
            }),
            DEFAULT_NPU_CALL_TIMEOUT,
        )
        .unwrap(),
    );
    let cid = NpuClientId(1);

    let model_id = make_unique_model_id("case-ab-contention");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    None,
                )
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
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
    let dir = FakeModelDir::new(&fcfg, "case_ab_contention");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: DEFAULT_NPU_CALL_TIMEOUT,
        ..Default::default()
    })
    .expect("load auto")
    .engine;
    // Keep a generous idle timeout across speeches 1..=4 so CI scheduler jitter
    // cannot expire the warm fallback between short loop iterations.
    engine.set_fallback_idle_timeout(Duration::from_secs(5));

    let text = "case a and b contention.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Baseline warm speech on NPU so init_count > 0.
    let mut base_pcm = Vec::new();
    let (st0, res0) = engine.speak(&SpeakRequest::new(text, 100), |c| {
        base_pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st0, SirenStatus::Ok);
    assert_eq!(res0.route, Route::Npu);
    assert_eq!(res0.fallbacks, 0);
    assert_eq!(base_pcm, expected);

    // Alternate Case A (hmx_ok=0, step=8) and Case B (vtcm=4MiB) across 5 short speeches.
    for (idx, contention_mode) in [1usize, 2, 1, 2, 1].into_iter().enumerate() {
        if idx == 4 {
            engine.set_fallback_idle_timeout(Duration::from_millis(120));
        }
        mode.store(contention_mode, Ordering::Release);
        let mut pcm = Vec::new();
        let (st, res) = engine.speak(&SpeakRequest::new(text, idx as i64 + 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok, "speech {}", idx + 1);
        assert_eq!(res.route, Route::Gpu, "speech {}", idx + 1);
        assert_eq!(
            res.fallbacks,
            if idx == 0 { 1 } else { 0 },
            "speech {} must load GPU once and stay warm",
            idx + 1
        );
        assert_eq!(pcm, expected);
        assert!(!owner.is_poisoned(), "speech {} poisoned NPU!", idx + 1);
        assert_eq!(hooks.open_count(Route::Gpu), 1);
        assert_eq!(hooks.live_workers(Route::Npu), 1);
    }
    assert_eq!(
        shutdown_calls.load(Ordering::Acquire),
        init_calls.load(Ordering::Acquire),
        "every contended status=0 init must shut down DSP"
    );

    // Wait for idle drop of the warm GPU fallback worker.
    let drop_dl = Instant::now() + Duration::from_millis(1_000);
    while hooks.live_workers(Route::Gpu) > 0 && Instant::now() < drop_dl {
        thread::sleep(Duration::from_millis(15));
    }
    assert_eq!(hooks.live_workers(Route::Gpu), 0);

    // Contention clears -> Speech 6 runs on NPU with 0 fallbacks.
    mode.store(0, Ordering::Release);
    let mut pcm6 = Vec::new();
    let (st6, res6) = engine.speak(&SpeakRequest::new(text, 6), |c| {
        pcm6.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st6, SirenStatus::Ok);
    assert_eq!(res6.route, Route::Npu);
    assert_eq!(res6.fallbacks, 0);
    assert_eq!(pcm6, expected);
    assert!(!owner.is_poisoned());
    assert_eq!(hooks.open_count(Route::Gpu), 1);
}

#[test]
fn hung_npu_start_after_fallback_idle_drop_poisons_and_falls_back_to_gpu() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};

    let init_gate = TestBarrierGate::new();
    let _release_init = ReleaseBarrierOnDrop(Arc::clone(&init_gate));
    let init_entered = TestBarrierGate::new();
    let init_entered_at = Arc::new(Mutex::new(None));

    let owner = Arc::new(
        NpuOwner::new(
            Box::new(HungOrSlowNpuTransport {
                hang_init: true,
                init_gate,
                init_entered: Arc::clone(&init_entered),
                init_entered_at: Arc::clone(&init_entered_at),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                first_init_done: Arc::new(AtomicBool::new(false)),
            }),
            DEFAULT_NPU_CALL_TIMEOUT,
        )
        .unwrap(),
    );
    let cid = NpuClientId(1);
    let npu_probe_calls = Arc::new(AtomicUsize::new(0));

    let model_id = make_unique_model_id("f1-hung-npu-after-idle-drop");
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let calls = Arc::clone(&npu_probe_calls);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                calls.fetch_add(1, Ordering::AcqRel);
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    None,
                )
            }
        })),
        on_speak_end_hook: Some(Arc::new({
            let o = Arc::clone(&owner);
            move |route| {
                if route == Route::Npu {
                    let _ = o.release_active_lease(cid);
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
    let dir = FakeModelDir::new(&fcfg, "f1_hung_after_idle_drop");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: DEFAULT_NPU_CALL_TIMEOUT,
        ..Default::default()
    })
    .expect("load auto")
    .engine;
    engine.set_fallback_idle_timeout(Duration::from_millis(120));

    let text = "hung npu after idle drop.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speech 1: hits 1.0 s busy cap -> falls back to GPU, parks NPU, NOT poisoned yet.
    let mut pcm1 = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm1.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);
    assert_eq!(pcm1, expected);
    assert!(!owner.is_poisoned());

    // Wait for the warm GPU fallback worker to idle-drop.
    let drop_dl = Instant::now() + Duration::from_millis(1_000);
    while hooks.live_workers(Route::Gpu) > 0 && Instant::now() < drop_dl {
        thread::sleep(Duration::from_millis(15));
    }
    assert_eq!(hooks.live_workers(Route::Gpu), 0);

    // Wait past call_timeout since the hung init entered the transport.
    init_entered.wait();
    let entered_at = init_entered_at
        .lock()
        .unwrap()
        .expect("init_entered_at must be set");
    let target = entered_at + DEFAULT_NPU_CALL_TIMEOUT + Duration::from_millis(200);
    if let Some(rem) = target.checked_duration_since(Instant::now()) {
        thread::sleep(rem);
    }

    // Speech 2 (after idle drop): hits hung NPU start past call_timeout -> poisons owner,
    // permanently retires NPU, falls back cleanly to GPU.
    let mut pcm2 = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 2), |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Gpu);
    assert_eq!(res2.fallbacks, 1);
    assert_eq!(pcm2, expected);
    assert!(owner.is_poisoned());
    assert!(owner.is_transport_hung());
    assert_eq!(hooks.live_workers(Route::Npu), 0);
    let probes_after_s2 = npu_probe_calls.load(Ordering::Acquire);

    // Speech 3: stays on GPU with zero further NPU probes.
    let mut pcm3 = Vec::new();
    let (st3, res3) = engine.speak(&SpeakRequest::new(text, 3), |c| {
        pcm3.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Gpu);
    assert_eq!(res3.fallbacks, 0);
    assert_eq!(pcm3, expected);
    assert_eq!(npu_probe_calls.load(Ordering::Acquire), probes_after_s2);
}

#[test]
fn hung_npu_init_during_load_returns_gpu_then_poisons_on_later_promotion_probe() {
    use siren_hexagon::{DEFAULT_NPU_CALL_TIMEOUT, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};

    let init_gate = TestBarrierGate::new();
    let _release_init = ReleaseBarrierOnDrop(Arc::clone(&init_gate));
    let init_entered = TestBarrierGate::new();
    let init_entered_at = Arc::new(Mutex::new(None));

    let owner = Arc::new(
        NpuOwner::new(
            Box::new(HungOrSlowNpuTransport {
                hang_init: true,
                init_gate,
                init_entered: Arc::clone(&init_entered),
                init_entered_at: Arc::clone(&init_entered_at),
                init_sleep_first: Duration::ZERO,
                init_calls: AtomicUsize::new(0),
                first_init_done: Arc::new(AtomicBool::new(false)),
            }),
            DEFAULT_NPU_CALL_TIMEOUT,
        )
        .unwrap(),
    );
    let cid = NpuClientId(1);
    let npu_open_calls = Arc::new(AtomicUsize::new(0));

    let model_id = make_unique_model_id("f1-hung-npu-load");
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new({
            let o = Arc::clone(&owner);
            let calls = Arc::clone(&npu_open_calls);
            move |route, max_wait| {
                if route != Route::Npu {
                    return Ok(());
                }
                calls.fetch_add(1, Ordering::AcqRel);
                o.acquire_active_lease_with_cancel(
                    cid,
                    max_wait.unwrap_or(RESUME_VTCM_WAIT_LIMIT),
                    None,
                    None,
                )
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
    let dir = FakeModelDir::new(&fcfg, "f1_hung_npu_load");
    let engine = Engine::load(EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        npu_call_timeout: DEFAULT_NPU_CALL_TIMEOUT,
        ..Default::default()
    })
    .expect("load auto falls back to GPU after 1 s Busy cap")
    .engine;
    // Draft 11: preferred next-job route stays NPU while temporarily busy at load.
    assert_eq!(engine.active_route(), Route::Npu);
    assert!(!owner.is_poisoned());
    assert!(!owner.is_transport_hung());
    assert_eq!(npu_open_calls.load(Ordering::Acquire), 1);

    let text = "hung npu load check.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Wait past call_timeout since hung init entered the transport.
    init_entered.wait();
    let entered_at = init_entered_at
        .lock()
        .unwrap()
        .expect("init_entered_at must be set");
    let target = entered_at + DEFAULT_NPU_CALL_TIMEOUT + Duration::from_millis(200);
    if let Some(rem) = target.checked_duration_since(Instant::now()) {
        thread::sleep(rem);
    }

    // Promotion probe observes hung transport -> poisons owner, permanently retires NPU,
    // speaks on warm GPU.
    let mut pcm1 = Vec::new();
    let (st1, res1) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm1.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 0);
    assert_eq!(pcm1, expected);
    assert!(owner.is_poisoned());
    assert!(owner.is_transport_hung());
    assert_eq!(hooks.live_workers(Route::Npu), 0);
    let probes_after_s1 = npu_open_calls.load(Ordering::Acquire);
    assert_eq!(probes_after_s1, 2);

    // Subsequent speech stays on warm GPU with zero additional NPU probes.
    let mut pcm2 = Vec::new();
    let (st2, res2) = engine.speak(&SpeakRequest::new(text, 2), |c| {
        pcm2.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Gpu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(npu_open_calls.load(Ordering::Acquire), probes_after_s1);
    assert_eq!(hooks.open_count(Route::Gpu), 1);
}
