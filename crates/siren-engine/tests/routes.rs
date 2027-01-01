// SPDX-License-Identifier: MIT

use std::sync::Arc;
use std::time::{Duration, Instant};

use siren_core::error::SirenStatus;
use siren_core::family::{Phone, Route};
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest, SpeakResult};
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

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

fn make_auto_config(dir: &FakeModelDir, phone: Phone) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(phone),
        npu_call_timeout: Duration::from_secs(2),
        max_realtime_factor: 0.8,
        ..Default::default()
    }
}

fn run_speak(engine: &Engine, text: &str, job: i64) -> (SirenStatus, SpeakResult, Vec<i16>) {
    let mut pcm = Vec::new();
    let req = SpeakRequest::new(text, job);
    let (st, res) = engine.speak(&req, |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    (st, res, pcm)
}

#[test]
fn routes_load_fallback_order_and_all_fail_detail() {
    // NPU fails open -> GPU active.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-load-gpu"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "npu boom".to_string(),
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_load_gpu");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Gpu);
    }

    // NPU + GPU fail open -> CPU active.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-load-cpu"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "npu down".to_string(),
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "gpu down".to_string(),
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_load_cpu");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
    }

    // All routes fail open -> Backend with detail naming each route and reason.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-load-allfail"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "npu reason".to_string(),
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "gpu reason".to_string(),
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                fail_open: true,
                open_error_detail: "cpu reason".to_string(),
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_load_allfail");
        let err = match Engine::load(make_auto_config(&dir, full_phone())) {
            Ok(_) => panic!("expected load failure"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
        let msg = err.message.to_ascii_lowercase();
        assert!(
            msg.contains("npu") && msg.contains("npu reason"),
            "msg={msg}"
        );
        assert!(
            msg.contains("gpu") && msg.contains("gpu reason"),
            "msg={msg}"
        );
        assert!(
            msg.contains("cpu") && msg.contains("cpu reason"),
            "msg={msg}"
        );
    }
}

#[test]
fn routes_speed_check_too_slow_skip_and_all_too_slow() {
    // Slow GPU skipped in AUTO, falls back to fast CPU.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-slow-gpu"),
            route_order: vec![Route::Gpu, Route::Cpu],
            samples_per_word: 800, // 50 ms at 16 kHz -> 60 ms delay gives RTF 1.2 > 0.8
            speed_test_text: "alpha beta".to_string(),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                step_delay_ms: 60,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_slow_gpu");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        let detail = loaded.detail.to_ascii_lowercase();
        assert!(
            detail.contains("too_slow") || detail.contains("too slow"),
            "detail={}",
            loaded.detail
        );
    }

    // All routes too slow -> TooSlow.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-all-slow"),
            route_order: vec![Route::Cpu],
            samples_per_word: 800,
            speed_test_text: "alpha beta".to_string(),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                step_delay_ms: 60,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_all_slow");
        let err = match Engine::load(make_auto_config(&dir, full_phone())) {
            Ok(_) => panic!("expected too slow failure"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
    }

    // NPU skips speed check and loads despite slow step_delay_ms.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-npu-nospeed"),
            route_order: vec![Route::Npu, Route::Cpu],
            samples_per_word: 800,
            speed_test_text: "alpha beta".to_string(),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                step_delay_ms: 60,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_npu_nospeed");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Npu);
    }
}

#[test]
fn routes_step_zero_and_mid_sentence_fallback() {
    for fail_step in [0i32, 2i32] {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-step-fb"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: fail_step,
                step_error: SirenStatus::Internal,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_step_fb");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Npu);

        let text = "zero one two three four";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok, "fail_step={fail_step}");
        assert_eq!(res.route, Route::Cpu, "fail_step={fail_step}");
        assert_eq!(res.fallbacks, 1, "fail_step={fail_step}");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(pcm, expected, "fail_step={fail_step}");
    }
}

#[test]
fn routes_multi_hop_fallback() {
    let mut fcfg = FakeModelConfig {
        model_id: make_unique_model_id("rt-multihop"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_at_step: 1,
            ..Default::default()
        },
    );
    fcfg.route_behaviors.insert(
        Route::Gpu,
        FakeRouteBehavior {
            fail_at_step: 3,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "rt_multihop");
    let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    let text = "zero one two three four five";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Cpu);
    assert_eq!(res.fallbacks, 2);
    assert_eq!(loaded.engine.active_route(), Route::Cpu);
    assert_eq!(pcm, expected);
}

#[test]
fn routes_stuck_route_timeout_fallback_and_forced() {
    // AUTO: stuck NPU times out and falls back to CPU cleanly.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-stuck-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_at_step: 1,
                call_timeout_ms: 25,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_stuck_auto");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        loaded.engine.shutdown();
    }

    // Forced NPU: stuck route returns Timeout and shuts down cleanly.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-stuck-forced"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_at_step: 1,
                call_timeout_ms: 25,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_stuck_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");

        let (st, res, _pcm) = run_speak(&loaded.engine, "zero one two three", 2);
        assert_eq!(st, SirenStatus::Timeout);
        assert_eq!(res.fallbacks, 0);
        loaded.engine.shutdown();
    }
}

#[test]
fn routes_uncooperative_stuck_thread_detaches_on_shutdown() {
    let mut fcfg = FakeModelConfig {
        model_id: make_unique_model_id("rt-stuck-detach"),
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            stall_at_step: 1,
            uncooperative_stall_ms: 800,
            call_timeout_ms: 25,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "rt_stuck_detach");
    let mut cfg = make_auto_config(&dir, full_phone());
    cfg.route = Route::Npu;
    let loaded = Engine::load(cfg).expect("load");

    let t_speak = Instant::now();
    let (st, res, _pcm) = run_speak(&loaded.engine, "zero one two three", 1);
    assert_eq!(st, SirenStatus::Timeout);
    assert_eq!(res.fallbacks, 0);
    assert!(
        t_speak.elapsed() < Duration::from_millis(350),
        "speak waited too long: {:?}",
        t_speak.elapsed()
    );

    let t_shutdown = Instant::now();
    loaded.engine.shutdown();
    assert!(
        t_shutdown.elapsed() < Duration::from_millis(750),
        "shutdown should detach past 500ms limit, took {:?}",
        t_shutdown.elapsed()
    );
}

#[test]
fn routes_forced_route_never_falls_back_and_skips_speed_check() {
    // Forced failing open NPU -> Backend.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-force-open"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_open: true,
                open_error: SirenStatus::HardwareFailed,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_force_open");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected load failure"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
    }

    // Forced failing step NPU -> Failed, no fallback.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-force-step"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                step_error: SirenStatus::Internal,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_force_step");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");
        let (st, res, _pcm) = run_speak(&loaded.engine, "zero one two", 1);
        assert_eq!(st, SirenStatus::Internal);
        assert_eq!(res.fallbacks, 0);
    }

    // Forced slow CPU skips speed check and succeeds.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-force-slow"),
            samples_per_word: 800,
            speed_test_text: "alpha beta".to_string(),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                step_delay_ms: 60,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_force_slow");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Cpu;
        let loaded = Engine::load(cfg).expect("load");

        let text = "one two";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 0);
        assert_eq!(pcm, expected);
    }
}

#[test]
fn routes_failed_route_not_retried_until_reload() {
    let model_id = make_unique_model_id("rt-noretry");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let mut fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_at_step: 1,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "rt_noretry");
    let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");
    assert_eq!(hooks.open_count(Route::Npu), 1);

    let text = "zero one two three";
    let (st1, res1, _) = run_speak(&loaded.engine, text, 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Cpu);
    assert_eq!(res1.fallbacks, 1);
    assert_eq!(hooks.open_count(Route::Npu), 1);

    // Second speak() must go straight to CPU without retrying NPU.
    let (st2, res2, _) = run_speak(&loaded.engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Cpu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(hooks.open_count(Route::Npu), 1);

    // Reloading tries NPU again.
    let _reloaded = Engine::load(make_auto_config(&dir, full_phone())).expect("reload");
    assert_eq!(hooks.open_count(Route::Npu), 2);
}

#[test]
fn routes_unsupported_npu_generation_and_missing_npu() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("rt-phone"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "rt_phone");

    // Unsupported NPU generation (v73).
    {
        let v73 = Phone {
            has_cpu: true,
            has_gpu: false,
            has_npu: true,
            npu_arch: 73,
        };
        let loaded = Engine::load(make_auto_config(&dir, v73)).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert!(
            loaded.detail.contains("unsupported generation"),
            "detail={}",
            loaded.detail
        );

        let mut forced = make_auto_config(&dir, v73);
        forced.route = Route::Npu;
        let err = match Engine::load(forced) {
            Ok(_) => panic!("expected forced npu error"),
            Err(e) => e,
        };
        assert!(
            err.message.contains("unsupported generation"),
            "msg={}",
            err.message
        );
    }

    // Missing NPU.
    {
        let no_npu = Phone {
            has_cpu: true,
            has_gpu: false,
            has_npu: false,
            npu_arch: 0,
        };
        let loaded = Engine::load(make_auto_config(&dir, no_npu)).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert!(
            loaded.detail.contains("unavailable"),
            "detail={}",
            loaded.detail
        );

        let mut forced = make_auto_config(&dir, no_npu);
        forced.route = Route::Npu;
        let err = match Engine::load(forced) {
            Ok(_) => panic!("expected forced npu error"),
            Err(e) => e,
        };
        assert!(err.message.contains("unavailable"), "msg={}", err.message);
    }
}

#[test]
fn routes_1000_random_runs() {
    let words = ["alpha", "beta", "gamma", "delta", "echo", "foxtrot"];
    let orders: [&[Route]; 4] = [
        &[Route::Npu, Route::Gpu, Route::Cpu],
        &[Route::Npu, Route::Cpu],
        &[Route::Gpu, Route::Cpu],
        &[Route::Cpu],
    ];
    let mut rng = XorShift64(0x1357_9BDF_2468_ACE0);

    for iter in 0..1_000usize {
        let route_order = orders[rng.range(orders.len())].to_vec();
        let forced = rng.range(5) == 0;
        let req_route = if forced {
            route_order[rng.range(route_order.len())]
        } else {
            Route::Auto
        };

        let n_sent = 1 + rng.range(2);
        let mut text = String::new();
        let mut sent_word_counts = Vec::with_capacity(n_sent);
        let mut min_words = usize::MAX;
        for si in 0..n_sent {
            if si > 0 {
                text.push(' ');
            }
            let nw = 1 + rng.range(4);
            sent_word_counts.push(nw);
            min_words = min_words.min(nw);
            for wi in 0..nw {
                if wi > 0 {
                    text.push(' ');
                }
                text.push_str(words[rng.range(words.len())]);
            }
            text.push('.');
        }

        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-1000"),
            route_order: route_order.clone(),
            samples_per_word: 32,
            ..Default::default()
        };

        for &r in &route_order {
            if forced && r != req_route {
                continue;
            }
            let fault = rng.range(5); // 0=ok, 1=fail_open, 2=fail_at_step, 3=panic_at_step, 4=ok
            let mut b = FakeRouteBehavior::default();
            match fault {
                1 => {
                    b.fail_open = true;
                    b.open_error = SirenStatus::HardwareFailed;
                }
                2 => {
                    b.fail_at_step = rng.range(min_words) as i32;
                    b.step_error = SirenStatus::Internal;
                }
                3 => {
                    b.panic_at_step = rng.range(min_words) as i32;
                }
                _ => {}
            }
            fcfg.route_behaviors.insert(r, b);
        }

        let dir = FakeModelDir::new(&fcfg, "rt_1000");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = req_route;
        // Not testing speed-check thresholds here; samples_per_word=32 is only
        // 4 ms of audio, so cross-thread scheduling jitter under parallel tests
        // must not trip RTF > 0.8.
        cfg.max_realtime_factor = 100.0;

        // Routes that only fail at step time still succeed at Engine::load.
        let mut loadable = Vec::new();
        for &r in &route_order {
            if forced && r != req_route {
                continue;
            }
            if !fcfg.route_behaviors[&r].fail_open {
                loadable.push(r);
            }
        }

        let loaded = Engine::load(cfg);
        if loadable.is_empty() {
            let err = match loaded {
                Ok(_) => panic!("iter={iter}: expected load error"),
                Err(e) => e,
            };
            assert_eq!(err.status, SirenStatus::HardwareFailed, "iter={iter}");
            continue;
        }
        let loaded = loaded.unwrap_or_else(|e| panic!("iter={iter}: unexpected load err: {e}"));
        assert_eq!(loaded.engine.active_route(), loadable[0], "iter={iter}");

        // Simulate exact route cursor across sentences (a route resumed past its fail_at_step
        // only hits that fault on a subsequent sentence, not the already-passed step).
        let mut route_idx = 0usize;
        let mut sim_ok = true;
        for &nw in &sent_word_counts {
            let mut word_idx = 0usize;
            while word_idx < nw {
                let r = loadable[route_idx];
                let b = &fcfg.route_behaviors[&r];
                let hits_fault = (b.fail_at_step >= 0 && b.fail_at_step as usize == word_idx)
                    || (b.panic_at_step >= 0 && b.panic_at_step as usize == word_idx);
                if hits_fault {
                    if !forced && route_idx + 1 < loadable.len() {
                        route_idx += 1;
                        continue;
                    }
                    sim_ok = false;
                    break;
                }
                word_idx += 1;
            }
            if !sim_ok {
                break;
            }
        }

        let expected_audio =
            expected_fake_audio(&text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

        let (st, res, pcm) = run_speak(&loaded.engine, &text, 1 + iter as i64);
        if sim_ok {
            let winner = loadable[route_idx];
            assert_eq!(st, SirenStatus::Ok, "iter={iter}");
            assert_eq!(res.route, winner, "iter={iter}");
            assert_eq!(res.fallbacks, route_idx as i32, "iter={iter}");
            assert_eq!(pcm, expected_audio, "iter={iter}");
            assert_eq!(loaded.engine.active_route(), winner, "iter={iter}");
        } else {
            assert_ne!(st, SirenStatus::Ok, "iter={iter}");
            assert_eq!(
                res.fallbacks, route_idx as i32,
                "iter={iter} forced={forced}"
            );
        }
    }
}

fn assert_bounded_control_ops(engine: &Engine, label: &str) {
    let t0 = Instant::now();
    engine.cancel(999_999);
    let _ = engine.yield_hardware(100);
    let _ = engine.resume_hardware();
    engine.shutdown();
    assert!(
        t0.elapsed() < Duration::from_millis(750),
        "{label}: control ops took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn routes_hang_on_open_auto_forced_and_fallback() {
    // 1. AUTO load: NPU open hangs -> abandons, marks failed, loads CPU.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-open-hang-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_open: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_open_hang_auto");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.open_timeout = Duration::from_millis(50);

        let t0 = Instant::now();
        let loaded = Engine::load(cfg).expect("load should fall back to cpu");
        assert!(t0.elapsed() < Duration::from_millis(500));
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_bounded_control_ops(&loaded.engine, "open_hang_auto");
    }

    // 2. Forced load: NPU open hangs -> Timeout with bounded drain.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-open-hang-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_open: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_open_hang_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        cfg.open_timeout = Duration::from_millis(50);

        let t0 = Instant::now();
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected open timeout"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::Timeout);
        assert!(t0.elapsed() < Duration::from_millis(500));
    }

    // 3. AUTO fallback: NPU fails mid-sentence -> GPU open hangs -> CPU finishes exact audio.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-open-hang-fb"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                stall_on_open: true,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_open_hang_fb");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.open_timeout = Duration::from_millis(50);
        let loaded = Engine::load(cfg).expect("load");

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "open_hang_fb");
    }
}

#[test]
fn routes_hang_on_start_auto_and_forced() {
    // AUTO: NPU start hangs -> falls back to CPU.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-start-hang-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_start: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_start_hang_auto");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "hello world gamma";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "start_hang_auto");
    }

    // Forced: NPU start hangs -> Timeout + poisoned.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-start-hang-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_start: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_start_hang_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");

        let (st1, res1, _) = run_speak(&loaded.engine, "hello world", 1);
        assert_eq!(st1, SirenStatus::Timeout);
        assert_eq!(res1.fallbacks, 0);
        let (st2, _, _) = run_speak(&loaded.engine, "hello world", 2);
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert_bounded_control_ops(&loaded.engine, "start_hang_forced");
    }
}

#[test]
fn routes_hang_on_resume_auto_three_route_and_exhausted() {
    // 1. NPU fails -> GPU resume hangs -> CPU succeeds with exact audio & fallbacks == 2.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-resume-hang-3"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 2,
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                stall_on_resume: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_resume_hang_3");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "zero one two three four";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 2);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "resume_hang_3");
    }

    // 2. NPU fails -> GPU resume hangs, no CPU -> poisons & returns Timeout.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-resume-hang-exhaust"),
            route_order: vec![Route::Npu, Route::Gpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 2,
                ..Default::default()
            },
        );
        fcfg.route_behaviors.insert(
            Route::Gpu,
            FakeRouteBehavior {
                stall_on_resume: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_resume_hang_exhaust");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let (st1, _, _) = run_speak(&loaded.engine, "zero one two three", 1);
        assert_eq!(st1, SirenStatus::Timeout);
        let (st2, _, _) = run_speak(&loaded.engine, "after", 2);
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert_bounded_control_ops(&loaded.engine, "resume_hang_exhaust");
    }
}

#[test]
fn routes_hang_on_drop_speech_auto_and_forced() {
    // 1. AUTO after sentence completes: abandons NPU, marks failed, next sentence/speak falls back cleanly.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-speech-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_drop_speech: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_speech_auto");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "First sentence. Second sentence.";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "drop_speech_auto");
    }

    // 2. Forced after sentence completes: abandons NPU, poisons, returns Timeout.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-speech-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_drop_speech: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_speech_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");

        let (st1, _, _) = run_speak(&loaded.engine, "First sentence.", 1);
        assert_eq!(st1, SirenStatus::Timeout);
        let (st2, _, _) = run_speak(&loaded.engine, "Second.", 2);
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert_bounded_control_ops(&loaded.engine, "drop_speech_forced");
    }

    // 2b. AUTO exhausted after sentence completes: abandons sole candidate, poisons, returns Timeout.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-speech-auto-exhaust"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_drop_speech: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_speech_auto_exhaust");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let (st1, _, _) = run_speak(&loaded.engine, "First sentence.", 1);
        assert_eq!(st1, SirenStatus::Timeout);
        let (st2, _, _) = run_speak(&loaded.engine, "Second.", 2);
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert_bounded_control_ops(&loaded.engine, "drop_speech_auto_exhaust");
    }

    // 3. After cancel (AUTO and forced): returns Cancelled in bounded time.
    for mode in [Route::Auto, Route::Npu] {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-speech-cancel"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_drop_speech: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_speech_cancel");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = mode;
        let loaded = Engine::load(cfg).expect("load");

        let t0 = Instant::now();
        let req = SpeakRequest::new("zero one two three", 1);
        let (st1, res1) = loaded.engine.speak(&req, |_| 0);
        assert_eq!(st1, SirenStatus::Ok, "mode={mode}");
        assert!(res1.stopped, "mode={mode}");
        assert!(t0.elapsed() < Duration::from_millis(400), "mode={mode}");
        if mode == Route::Auto {
            let (st2, res2, _) = run_speak(&loaded.engine, "after", 2);
            assert_eq!(st2, SirenStatus::Ok);
            assert_eq!(res2.route, Route::Cpu);
            assert_eq!(res2.fallbacks, 1);
        } else {
            let (st2, _, _) = run_speak(&loaded.engine, "after", 2);
            assert_eq!(st2, SirenStatus::HardwareFailed);
        }
        assert_bounded_control_ops(&loaded.engine, "drop_speech_cancel");
    }
}

#[test]
fn routes_hang_on_drop_model_auto_and_forced() {
    // 1. AUTO retire during fallback: drop(NpuModel) hangs -> abandons, CPU finishes cleanly.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-model-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                stall_on_drop_model: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_model_auto");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "drop_model_auto");
    }

    // 2. Forced unload: drop(NpuModel) hangs (uncooperative) -> times out and detaches boundedly.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-drop-model-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_drop_model: true,
                uncooperative_stall_ms: 1_500,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_drop_model_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");

        let t0 = Instant::now();
        loaded.engine.shutdown();
        assert!(
            t0.elapsed() < Duration::from_millis(950),
            "shutdown took too long: {:?}",
            t0.elapsed()
        );
    }
}

#[test]
fn routes_hang_on_progress_auto_and_forced() {
    // AUTO: NPU progress() hangs -> falls back to CPU and completes with exact audio.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-progress-hang-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_progress: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_progress_hang_auto");
        let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load");

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert_bounded_control_ops(&loaded.engine, "progress_hang_auto");
    }

    // Forced: NPU progress() hangs -> Timeout + poisoned.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-progress-hang-forced"),
            route_order: vec![Route::Npu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_on_progress: true,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_progress_hang_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Npu;
        let loaded = Engine::load(cfg).expect("load");

        let (st1, res1, _) = run_speak(&loaded.engine, "zero one two three", 1);
        assert_eq!(st1, SirenStatus::Timeout);
        assert_eq!(res1.fallbacks, 0);
        let (st2, _, _) = run_speak(&loaded.engine, "after", 2);
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert_bounded_control_ops(&loaded.engine, "progress_hang_forced");
    }
}

#[test]
fn routes_skip_routes_preserves_auto_speed_test_and_mid_speech_fallback() {
    use siren_engine::engine::route_skip_bit;
    use std::sync::atomic::{AtomicBool, Ordering};

    // 1. AUTO with GPU skipped: NPU opens, fails mid-speech -> falls back directly to CPU,
    //    never opening GPU even though GPU is available on the phone!
    {
        let model_id = make_unique_model_id("rt-skip-gpu-fb");
        let mut fcfg = FakeModelConfig {
            model_id: model_id.clone(),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                step_error: SirenStatus::Internal,
                ..Default::default()
            },
        );
        let gpu_opened = Arc::new(AtomicBool::new(false));
        let gpu_opened_hook = Arc::clone(&gpu_opened);
        let hooks = Arc::new(FakeHooks {
            on_open_enter: Some(Arc::new(move |r| {
                if r == Route::Gpu {
                    gpu_opened_hook.store(true, Ordering::SeqCst);
                }
            })),
            ..Default::default()
        });
        let _guard = ScopedFakeHooks::new(model_id, hooks);

        let dir = FakeModelDir::new(&fcfg, "rt_skip_gpu_fb");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes = route_skip_bit(Route::Gpu);

        let loaded = Engine::load(cfg).expect("load with GPU skipped");
        assert_eq!(loaded.engine.active_route(), Route::Npu);

        let text = "one two three four";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(pcm, expected);
        assert!(
            !gpu_opened.load(Ordering::SeqCst),
            "GPU must never be opened when skipped by skip_routes"
        );
    }

    // 2. AUTO with GPU skipped still runs speed test on CPU (TooSlow).
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-skip-gpu-slow"),
            route_order: vec![Route::Gpu, Route::Cpu],
            samples_per_word: 800,
            speed_test_text: "alpha beta".to_string(),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                step_delay_ms: 80,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "rt_skip_gpu_slow");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes = route_skip_bit(Route::Gpu);
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected TooSlow"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
    }

    // 3. Skipping every route in AUTO returns InvalidUse with clear message;
    //    skipping the only family-supported route (valid subset) returns HardwareFailed.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-skip-all"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_skip_all");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes =
            route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected InvalidUse when all routes skipped"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::InvalidUse);
        assert!(
            err.message.contains("skip_routes"),
            "unexpected error detail: {}",
            err.message
        );
    }
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-skip-cpu-only"),
            route_order: vec![Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_skip_cpu_only");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes = route_skip_bit(Route::Cpu);
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("expected HardwareFailed when CPU-only family skips CPU"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
        assert!(
            err.message.contains("skip_routes"),
            "unexpected error detail: {}",
            err.message
        );
    }

    // 4. Forced route ignores skip_routes completely.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-skip-forced"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_skip_forced");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.route = Route::Gpu;
        cfg.skip_routes =
            route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
        let loaded = Engine::load(cfg).expect("forced GPU should ignore skip_routes");
        assert_eq!(loaded.engine.active_route(), Route::Gpu);
    }
}

#[test]
fn routes_lazy_gpu_probe_zero_real_driver_opens_when_gpu_unused() {
    // Runs without `phone_override` and without an injected probe so it exercises the real
    // Vulkan loader open counter directly (independent of whether this host has a GPU).
    let fcfg_all = FakeModelConfig {
        model_id: make_unique_model_id("rt-real-zero-all"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir_all = FakeModelDir::new(&fcfg_all, "rt_real_zero_all");

    let fcfg_no_gpu = FakeModelConfig {
        model_id: make_unique_model_id("rt-real-zero-nogpu"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    let dir_no_gpu = FakeModelDir::new(&fcfg_no_gpu, "rt_real_zero_nogpu");

    let before = siren_vulkan::library_open_count();

    // 1. Forced CPU must not open Vulkan.
    {
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("forced CPU load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
    }
    let after_forced_cpu = siren_vulkan::library_open_count();
    assert_eq!(
        after_forced_cpu - before,
        0,
        "forced CPU must open Vulkan 0 times"
    );

    // 2. Forced NPU must not open Vulkan.
    {
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Npu,
            threads: 2,
            ..EngineConfig::default()
        };
        let _ = Engine::load(cfg);
    }
    let after_forced_npu = siren_vulkan::library_open_count();
    assert_eq!(
        after_forced_npu - after_forced_cpu,
        0,
        "forced NPU must open Vulkan 0 times"
    );

    // 3. AUTO with GPU skipped (crash-guard path) must not open Vulkan.
    {
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            skip_routes: siren_engine::engine::route_skip_bit(Route::Gpu),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO skip_gpu load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
    }
    let after_skip_gpu = siren_vulkan::library_open_count();
    assert_eq!(
        after_skip_gpu - after_forced_npu,
        0,
        "AUTO with skip_routes=GPU must open Vulkan 0 times"
    );

    // 4. AUTO with a family that does not list GPU must not open Vulkan.
    {
        let cfg = EngineConfig {
            model_dir: dir_no_gpu.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO no-gpu family load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
    }
    let after_no_gpu_family = siren_vulkan::library_open_count();
    assert_eq!(
        after_no_gpu_family - after_skip_gpu,
        0,
        "AUTO with a family that omits GPU must open Vulkan 0 times"
    );
}

#[test]
fn routes_lazy_gpu_probe_injected_counts_all_modes() {
    use siren_engine::GpuProbe;
    use siren_engine::engine::route_skip_bit;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let make_probe = |result: bool| -> (Arc<AtomicUsize>, GpuProbe) {
        let count = Arc::new(AtomicUsize::new(0));
        let count_c = Arc::clone(&count);
        let probe = GpuProbe::new(move || {
            count_c.fetch_add(1, Ordering::AcqRel);
            result
        });
        (count, probe)
    };

    let fcfg_all = FakeModelConfig {
        model_id: make_unique_model_id("rt-lazy-all"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir_all = FakeModelDir::new(&fcfg_all, "rt_lazy_all");

    let fcfg_no_gpu = FakeModelConfig {
        model_id: make_unique_model_id("rt-lazy-no-gpu"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    let dir_no_gpu = FakeModelDir::new(&fcfg_no_gpu, "rt_lazy_no_gpu");

    // 1. Forced CPU -> 0 probes.
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("forced CPU load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    // 2. Forced NPU -> 0 probes.
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Npu,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let _ = Engine::load(cfg);
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    // 3. AUTO with GPU skipped -> 0 probes (even when family lists GPU).
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            skip_routes: route_skip_bit(Route::Gpu),
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO skip GPU load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    // 4. AUTO with a family that does not list GPU -> 0 probes.
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_no_gpu.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO non-GPU family load");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(count.load(Ordering::Acquire), 0);
    }

    // 5a. Forced GPU when probe succeeds -> 1 probe, loads GPU.
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Gpu,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("forced GPU load when probe=true");
        assert_eq!(loaded.engine.active_route(), Route::Gpu);
        assert_eq!(count.load(Ordering::Acquire), 1);
    }

    // 5b. Forced GPU when probe fails (phone without Vulkan) -> 1 probe, clear Backend error.
    {
        let (count, probe) = make_probe(false);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Gpu,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let err = match Engine::load(cfg) {
            Ok(_) => panic!("forced GPU without Vulkan must fail"),
            Err(e) => e,
        };
        assert_eq!(err.status, SirenStatus::HardwareFailed);
        assert_eq!(err.message, "gpu: unavailable");
        assert_eq!(count.load(Ordering::Acquire), 1);
    }

    // 6a. AUTO with family listing GPU when probe succeeds -> 1 probe, selects GPU.
    {
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO GPU load when probe=true");
        assert_eq!(loaded.engine.active_route(), Route::Gpu);
        assert_eq!(count.load(Ordering::Acquire), 1);
    }

    // 6b. AUTO with family listing GPU when probe fails -> 1 probe, drops GPU cleanly to CPU.
    {
        let (count, probe) = make_probe(false);
        let cfg = EngineConfig {
            model_dir: dir_all.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO fallback to CPU when probe=false");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert!(
            loaded.detail.contains("gpu: unavailable"),
            "expected 'gpu: unavailable' in detail, got '{}'",
            loaded.detail
        );
        assert_eq!(count.load(Ordering::Acquire), 1);
    }

    // 7. AUTO where an earlier route wins at load -> 0 GPU probes at load; mid-speech
    //    fallback to GPU lazily probes exactly once.
    {
        let mut fcfg_fb = FakeModelConfig {
            model_id: make_unique_model_id("rt-lazy-mid-fb"),
            route_order: vec![Route::Cpu, Route::Gpu],
            ..Default::default()
        };
        fcfg_fb.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                fail_at_step: 1,
                ..Default::default()
            },
        );
        let dir_fb = FakeModelDir::new(&fcfg_fb, "rt_lazy_mid_fb");
        let (count, probe) = make_probe(true);
        let cfg = EngineConfig {
            model_dir: dir_fb.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            gpu_probe: Some(probe),
            ..EngineConfig::default()
        };
        let loaded = Engine::load(cfg).expect("AUTO load on CPU before GPU");
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(
            count.load(Ordering::Acquire),
            0,
            "must not probe GPU when earlier route won at load"
        );
        let (st, res, _) = run_speak(&loaded.engine, "one two three", 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(
            count.load(Ordering::Acquire),
            1,
            "mid-speech fallback to GPU must probe exactly once"
        );
    }
}

#[test]
fn routes_load_speed_test_records_wall_ms_and_logs_it() {
    use std::sync::Mutex;

    static LOG_LINES: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("rt-st-ms"),
        route_order: vec![Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "rt_st_ms");

    // Forced route skips load-time speed test -> load_speed_test() is None.
    let forced_cfg = EngineConfig {
        model_dir: dir.path().to_path_buf(),
        route: Route::Gpu,
        threads: 2,
        phone_override: Some(full_phone()),
        ..EngineConfig::default()
    };
    let forced = Engine::load(forced_cfg).expect("forced gpu load");
    assert!(forced.engine.load_speed_test().is_none());

    // AUTO GPU runs load-time speed test -> records (rtf, ms) and logs `speed_test route=gpu rtf=... ms=...`.
    struct LogResetGuard;
    impl Drop for LogResetGuard {
        fn drop(&mut self) {
            siren_engine::set_log_sink(None);
        }
    }
    LOG_LINES.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let _log_guard = LogResetGuard;
    siren_engine::set_log_sink(Some(Arc::new(|_lvl, msg| {
        LOG_LINES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(msg.to_string());
    })));
    let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("auto gpu load");
    drop(_log_guard);

    let (rtf, wall_ms) = loaded
        .engine
        .load_speed_test()
        .expect("AUTO GPU load must populate load_speed_test");
    assert!(rtf >= 0.0 && rtf.is_finite(), "rtf={rtf}");
    assert!(wall_ms >= 0.0 && wall_ms.is_finite(), "wall_ms={wall_ms}");

    let lines = LOG_LINES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let matched = lines
        .iter()
        .any(|l| l.contains("speed_test route=gpu rtf=") && l.contains(" ms="));
    assert!(
        matched,
        "expected 'speed_test route=gpu rtf=... ms=...' in logs, got {lines:?}"
    );
}

#[test]
fn criterion22_auto_load_preserves_load_status_without_fallback() {
    let mut fcfg = FakeModelConfig {
        model_id: make_unique_model_id("rt-auto-load-err"),
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    fcfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_open: true,
            open_error: SirenStatus::ModelInvalid,
            open_error_detail: "corrupt model file".to_string(),
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "rt_auto_load_err");
    let err = match Engine::load(make_auto_config(&dir, full_phone())) {
        Ok(_) => panic!("AUTO load must fail with Load status when model is corrupt"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    assert!(
        err.message.contains("corrupt model file"),
        "unexpected message: {}",
        err.message
    );
}

#[cfg(feature = "kokoro")]
#[test]
fn criterion22_kokoro_damaged_models_return_load_status() {
    use std::fs;
    use std::path::PathBuf;

    struct TempDirGuard(PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        let digest = siren_core::sha256::sha256_bytes(bytes);
        let mut s = String::with_capacity(64);
        for b in digest {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    let make_pkg = |tag: &str, gguf_bytes: &[u8], manifest_model_size: usize| -> TempDirGuard {
        let dir = std::env::temp_dir().join(format!("siren-crit22-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let lex_bytes = br#"{"hello":"h\u0259l\u02c8O"}"#;
        let g2p_bytes = b"FAKE";
        fs::write(dir.join("model.gguf"), gguf_bytes).expect("write model");
        fs::write(dir.join("lex.json"), lex_bytes).expect("write lex");
        fs::write(dir.join("g2p.bin"), g2p_bytes).expect("write g2p");
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": "kokoro-crit22-{tag}",
  "family": "kokoro",
  "name": "Kokoro Crit22",
  "license": "Apache-2.0",
  "languages": ["en-US"],
  "default_voice": "af_heart",
  "files": {{
    "model": {{ "path": "model.gguf", "size": {manifest_model_size}, "sha256": "{}" }},
    "lexicon.en-us": {{ "path": "lex.json", "size": {}, "sha256": "{}" }},
    "g2p.en-us": {{ "path": "g2p.bin", "size": {}, "sha256": "{}" }}
  }},
  "voices": [
    {{ "id": "af_heart", "name": "Heart", "language": "en-US" }}
  ]
}}"#,
            sha256_hex(gguf_bytes),
            lex_bytes.len(),
            sha256_hex(lex_bytes),
            g2p_bytes.len(),
            sha256_hex(g2p_bytes),
        );
        fs::write(dir.join("siren.json"), manifest).expect("write siren.json");
        TempDirGuard(dir)
    };

    // Valid-length minimal GGUF v3 header (64 bytes), then mutate for each case.
    let mut base = vec![0u8; 64];
    base[..4].copy_from_slice(b"GGUF");
    base[4..8].copy_from_slice(&3u32.to_le_bytes());

    // (a1) Mismatched-size truncated GGUF.
    let trunc_mismatch = make_pkg("trunc-mismatch", &base[..12], base.len());
    // (a2) Matching-size truncated GGUF header (24 bytes).
    let trunc_match = make_pkg("trunc-match", &base[..20], 20);
    // (b) Damaged right size (corrupt magic with exact manifest size).
    let mut bad_magic = base.clone();
    bad_magic[..4].copy_from_slice(b"BADM");
    let damaged = make_pkg("bad-magic", &bad_magic, bad_magic.len());
    // (c) Wrong GGUF version with valid magic and exact manifest size.
    let mut bad_ver = base.clone();
    bad_ver[4..8].copy_from_slice(&99u32.to_le_bytes());
    let wrong_ver = make_pkg("wrong-ver", &bad_ver, bad_ver.len());

    let cpu_phone = Phone {
        has_cpu: true,
        has_gpu: false,
        has_npu: false,
        npu_arch: 0,
    };

    for (label, pkg, must_contain, must_not_contain) in [
        (
            "trunc_mismatch",
            &trunc_mismatch,
            "wrong file size",
            "siren.json",
        ),
        ("trunc_match", &trunc_match, "gguf", "sha256"),
        ("bad_magic", &damaged, "bad magic", "siren.json"),
        (
            "wrong_version",
            &wrong_ver,
            "unsupported version",
            "siren.json",
        ),
    ] {
        for route in [Route::Cpu, Route::Auto] {
            let err = match Engine::load(EngineConfig {
                model_dir: pkg.0.clone(),
                route,
                phone_override: Some(cpu_phone),
                ..Default::default()
            }) {
                Ok(_) => panic!("{label} ({route:?}) must fail with SirenStatus::ModelInvalid"),
                Err(e) => e,
            };
            assert_eq!(
                err.status,
                SirenStatus::ModelInvalid,
                "{label} ({route:?}) returned {:?}: {}",
                err.status,
                err.message
            );
            let msg_lc = err.message.to_lowercase();
            assert!(
                msg_lc.contains(must_contain),
                "{label} ({route:?}) expected '{must_contain}' in '{}'",
                err.message
            );
            assert!(
                !msg_lc.contains(must_not_contain),
                "{label} ({route:?}) unexpectedly contained '{must_not_contain}' in '{}'",
                err.message
            );
        }
    }
}

#[test]
fn l5_on_speak_start_fallback_and_on_speak_end_on_all_exits() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let model_id = make_unique_model_id("l5-speak-hooks");
    let npu_attempts = Arc::new(AtomicUsize::new(0));
    let npu_att_cb = Arc::clone(&npu_attempts);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_fn: Some(Arc::new(move |route| {
            if route == Route::Npu {
                npu_att_cb.fetch_add(1, Ordering::AcqRel);
                Err(siren_core::SirenError::hardware_failed("npu: VTCM busy"))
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
    let dir = FakeModelDir::new(&fcfg, "l5_speak_hooks");
    let loaded = Engine::load(make_auto_config(&dir, full_phone())).expect("load auto");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    // 1. AUTO fallback on on_speak_start error: falls back to CPU with zero lost/repeated words
    //    and calls on_speak_end on exit.
    let text = "one two three. four five.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let (st, res, pcm) = run_speak(&loaded.engine, text, 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Cpu);
    assert_eq!(res.fallbacks, 1);
    assert_eq!(pcm, expected);
    assert_eq!(npu_attempts.load(Ordering::Acquire), 1);
    assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 1);

    // 2. Normal Ok speak calls on_speak_start + on_speak_end once each.
    let (st2, _, _) = run_speak(&loaded.engine, "alpha beta.", 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 2);

    // 3. NoSpeech (empty text) still calls on_speak_end via SpeakExitGuard.
    let (st3, _, _) = run_speak(&loaded.engine, "   ", 3);
    assert_eq!(st3, SirenStatus::Input);
    assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 3);
}

#[test]
fn npu_busy_at_load_loads_fallback_and_promotes_once_free() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("busy-at-load");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy at load"))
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
    let dir = FakeModelDir::new(&fcfg, "busy_at_load");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("AUTO load must succeed on GPU when NPU is busy")
        .engine;
    // Draft 6: active_route() stays Npu (what the next job will try first).
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);

    let text = "one two three.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speak 1 while NPU is still busy: runs immediately on warm GPU.
    let (st1, res1, pcm1) = run_speak(&engine, text, 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert!(res1.fell_back);
    assert_eq!(res1.fallback_reason, siren_engine::HardwareReason::NpuBusy);
    assert_eq!(res1.fallbacks, 0);
    assert_eq!(pcm1, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);

    // Free NPU -> Speak 2 promotes to NPU and drops GPU worker immediately.
    npu_busy.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
    assert_eq!(hooks.live_workers(Route::Npu), 1);

    // Speak 3 stays on NPU with 0 fallbacks.
    let (st3, res3, pcm3) = run_speak(&engine, text, 3);
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Npu);
    assert_eq!(res3.fallbacks, 0);
    assert_eq!(pcm3, expected);
}

#[test]
fn npu_busy_at_speak_start_keeps_warm_fallback_then_returns_to_npu() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("busy-speak-start");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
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
    let dir = FakeModelDir::new(&fcfg, "busy_speak_start");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;
    assert_eq!(engine.active_route(), Route::Npu);

    let text = "hello busy world.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speak 1 hits busy NPU -> switches to warm GPU, keeps NPU worker alive.
    let (st1, res1, pcm1) = run_speak(&engine, text, 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);
    assert_eq!(pcm1, expected);
    assert_eq!(hooks.open_count(Route::Npu), 1);
    assert_eq!(hooks.open_count(Route::Gpu), 1);
    assert_eq!(hooks.live_workers(Route::Npu), 1);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);
    assert!(engine.is_fallback_worker_live());

    // NPU becomes free -> Speak 2 immediately returns to NPU and drops GPU worker.
    npu_busy.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(hooks.open_count(Route::Npu), 1);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
    assert!(!engine.is_fallback_worker_live());
}

#[test]
fn npu_busy_six_second_holder_five_short_speeches_one_wait_one_gpu_load() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let model_id = make_unique_model_id("aegon-6s-5-speeches");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let full_waits = Arc::new(AtomicUsize::new(0));
    let quick_waits = Arc::new(AtomicUsize::new(0));
    let nb = Arc::clone(&npu_busy);
    let fw = Arc::clone(&full_waits);
    let qw = Arc::clone(&quick_waits);

    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, max_wait| {
            if route != Route::Npu {
                return Ok(());
            }
            match max_wait {
                None => {
                    fw.fetch_add(1, Ordering::AcqRel);
                    if nb.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(850));
                        return Err(siren_core::SirenError::npu_busy(
                            "npu: VTCM held (6s holder)",
                        ));
                    }
                }
                Some(w) if w <= Duration::from_millis(5) => {
                    qw.fetch_add(1, Ordering::AcqRel);
                    if nb.load(Ordering::Acquire) {
                        return Err(siren_core::SirenError::npu_busy("npu: VTCM still held"));
                    }
                }
                Some(_) => {
                    fw.fetch_add(1, Ordering::AcqRel);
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
    let dir = FakeModelDir::new(&fcfg, "aegon_6s_5_speeches");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;

    let text = "short answer sentence.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let mut first_audio_ms = Vec::new();
    for job in 1..=5 {
        let (st, res, pcm) = run_speak(&engine, text, job);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert_eq!(res.fallbacks, if job == 1 { 1 } else { 0 });
        assert_eq!(pcm, expected);
        first_audio_ms.push(res.first_output_ms);
        eprintln!(
            "speech={job} route={} fallbacks={} first_audio_ms={:.2}",
            res.route, res.fallbacks, res.first_output_ms
        );
    }

    assert_eq!(
        full_waits.load(Ordering::Acquire),
        1,
        "only speech 1 pays full wait"
    );
    assert_eq!(
        quick_waits.load(Ordering::Acquire),
        4,
        "speeches 2..=5 do 1 quick try"
    );
    assert_eq!(hooks.open_count(Route::Gpu), 1, "GPU loaded exactly once");
    assert_eq!(hooks.open_count(Route::Npu), 1, "NPU worker kept alive");
    assert_eq!(hooks.live_workers(Route::Gpu), 1);
    for (idx, &ms) in first_audio_ms.iter().enumerate().skip(1) {
        assert!(
            ms < 250.0,
            "speech {} unexpectedly waited full limit: first_audio_ms={ms:.2}",
            idx + 1
        );
    }

    // Release 6 s holder -> speech 6 returns to NPU immediately and drops GPU.
    npu_busy.store(false, Ordering::Release);
    let (st6, res6, pcm6) = run_speak(&engine, text, 6);
    assert_eq!(st6, SirenStatus::Ok);
    assert_eq!(res6.route, Route::Npu);
    assert_eq!(res6.fallbacks, 0);
    assert_eq!(pcm6, expected);
    eprintln!(
        "speech=6 route={} fallbacks={} first_audio_ms={:.2}",
        res6.route, res6.fallbacks, res6.first_output_ms
    );
    assert_eq!(
        hooks.live_workers(Route::Gpu),
        0,
        "GPU dropped on NPU return"
    );
    assert_eq!(hooks.open_count(Route::Npu), 1);
}

#[test]
fn npu_busy_warm_fallback_idle_timeout_drops_gpu_without_touching_npu() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("fallback-idle-drop");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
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
    let dir = FakeModelDir::new(&fcfg, "fallback_idle_drop");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;
    engine.set_fallback_idle_timeout(Duration::from_millis(150));

    let text = "idle drop check.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let (st1, res1, pcm1) = run_speak(&engine, text, 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(pcm1, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 1);
    let npu_starts_after_speak1 = hooks.npu_speak_start_count();

    // Poll up to 500 ms for the fallback worker thread's own idle drop to free GPU.
    let deadline = Instant::now() + Duration::from_millis(500);
    while hooks.live_workers(Route::Gpu) > 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(
        hooks.live_workers(Route::Gpu),
        0,
        "GPU must drop after idle timeout"
    );
    assert_eq!(
        hooks.npu_speak_start_count(),
        npu_starts_after_speak1,
        "idle drop must never touch NPU"
    );

    // Free NPU -> next speak reaps idle-dropped fallback and speaks on NPU cleanly.
    npu_busy.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
    assert_eq!(hooks.open_count(Route::Npu), 1);
}

#[test]
fn npu_busy_warm_fallback_unload_cancel_yield_during_idle_are_clean() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let setup_busy_fallback = |tag: &str| {
        let model_id = make_unique_model_id(tag);
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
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
        let engine = Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto")
            .engine;
        engine.set_fallback_idle_timeout(Duration::from_secs(10));
        let (st, res, _) = run_speak(&engine, "warm fallback.", 1);
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Gpu);
        assert_eq!(hooks.live_workers(Route::Gpu), 1);
        (engine, hooks, npu_busy, scoped, dir)
    };

    // 1. Unload/shutdown during 10 s idle window finishes promptly and drops both workers.
    {
        let (engine, hooks, _nb, _scoped, _dir) = setup_busy_fallback("idle-unload");
        let t0 = Instant::now();
        engine.shutdown();
        assert!(t0.elapsed() < Duration::from_millis(500));
        assert_eq!(hooks.live_workers(Route::Gpu), 0);
        assert_eq!(hooks.live_workers(Route::Npu), 0);
    }

    // 2. Cancel on idle engine during 10 s idle window is a clean no-op.
    {
        let (engine, hooks, _nb, _scoped, _dir) = setup_busy_fallback("idle-cancel");
        engine.cancel(999);
        assert_eq!(hooks.live_workers(Route::Gpu), 1);
        engine.shutdown();
        assert_eq!(hooks.live_workers(Route::Gpu), 0);
    }

    // 3. Yield + resume during 10 s idle window drops GPU immediately and restores NPU.
    {
        let (engine, hooks, npu_busy, _scoped, _dir) = setup_busy_fallback("idle-yield-resume");
        let t0 = Instant::now();
        assert_eq!(engine.yield_hardware(500), SirenStatus::Ok);
        assert!(t0.elapsed() < Duration::from_millis(500));
        assert_eq!(
            hooks.live_workers(Route::Gpu),
            0,
            "yield drops idle GPU immediately"
        );
        assert_eq!(engine.active_route(), Route::Npu);

        npu_busy.store(false, Ordering::Release);
        assert_eq!(engine.resume_hardware(), SirenStatus::Ok);
        let (st2, res2, _) = run_speak(&engine, "after yield.", 2);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert_eq!(res2.fallbacks, 0);
    }
}

#[test]
fn npu_busy_before_second_sentence_switches_cleanly_and_recovers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("busy-second-sentence");
    let npu_busy_sent1 = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy_sent1);
    let hooks = Arc::new(FakeHooks {
        on_start_sentence_fn: Some(Arc::new(move |route, seg| {
            if route == Route::Npu && seg == 1 && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy(
                    "npu: VTCM busy before sentence 1",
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
    let dir = FakeModelDir::new(&fcfg, "busy_second_sentence");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;

    let text = "First sentence here. Second sentence follows. Third sentence ends.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let mut pcm = Vec::new();
    let mut segs = Vec::new();
    let (st, res) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        pcm.extend_from_slice(c.samples);
        if c.segment_end {
            segs.push((c.segment, c.text_start, c.text_end));
        }
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(res.fallbacks, 1);
    assert_eq!(pcm, expected);
    assert_eq!(segs.len(), 3);
    assert_eq!(segs[0].0, 0);
    assert_eq!(segs[1].0, 1);
    assert_eq!(segs[2].0, 2);

    // Free NPU -> next speak returns to NPU and drops GPU worker.
    npu_busy_sent1.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
    assert_eq!(hooks.live_workers(Route::Gpu), 0);
}

#[test]
fn npu_busy_recovery_then_real_failure_drops_npu_permanently() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let model_id = make_unique_model_id("busy-then-real-fail");
    // 0 = busy, 1 = ok, 2 = real backend failure
    let npu_mode = Arc::new(AtomicU8::new(0));
    let nm = Arc::clone(&npu_mode);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route != Route::Npu {
                return Ok(());
            }
            match nm.load(Ordering::Acquire) {
                0 => Err(siren_core::SirenError::npu_busy("npu: VTCM busy")),
                1 => Ok(()),
                _ => Err(siren_core::SirenError::hardware_failed(
                    "npu: fatal hardware error",
                )),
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
    let dir = FakeModelDir::new(&fcfg, "busy_then_real_fail");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;

    // Speak 1: busy -> temporary GPU fallback.
    let (st1, res1, _) = run_speak(&engine, "one.", 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);

    // Speak 2: free -> back on NPU.
    npu_mode.store(1, Ordering::Release);
    let (st2, res2, _) = run_speak(&engine, "two.", 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);

    // Speak 3: real Backend error -> NPU permanently dropped.
    npu_mode.store(2, Ordering::Release);
    let (st3, res3, _) = run_speak(&engine, "three.", 3);
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Gpu);
    assert_eq!(res3.fallbacks, 1);
    let npu_starts_after_fail = hooks.npu_speak_start_count();

    // Speak 4: even after mode returns to Ok, NPU is permanently failed and never retried.
    npu_mode.store(1, Ordering::Release);
    let (st4, res4, _) = run_speak(&engine, "four.", 4);
    assert_eq!(st4, SirenStatus::Ok);
    assert_eq!(res4.route, Route::Gpu);
    assert_eq!(res4.fallbacks, 0);
    assert_eq!(hooks.npu_speak_start_count(), npu_starts_after_fail);
}

#[test]
fn forced_npu_busy_returns_busy_without_poisoning_or_retiring() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("forced-npu-busy");
    let busy_open = Arc::new(AtomicBool::new(true));
    let busy_start = Arc::new(AtomicBool::new(true));
    let busy_resume = Arc::new(AtomicBool::new(true));
    let bo = Arc::clone(&busy_open);
    let bs = Arc::clone(&busy_start);
    let br = Arc::clone(&busy_resume);

    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && bo.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy at open"))
            } else {
                Ok(())
            }
        })),
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && bs.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy(
                    "npu: VTCM busy at speak start",
                ))
            } else {
                Ok(())
            }
        })),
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
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "forced_npu_busy");
    let cfg = EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Npu,
        phone_override: Some(full_phone()),
        ..Default::default()
    };

    // 1. Forced NPU busy at load -> returns SirenStatus::NpuBusy.
    let err = match Engine::load(cfg.clone()) {
        Ok(_) => panic!("forced NPU load must return Busy"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::NpuBusy);

    // 2. Load succeeds once open is free.
    busy_open.store(false, Ordering::Release);
    let engine = Engine::load(cfg).expect("forced NPU load succeeds").engine;

    let text = "forced busy retry.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // 3. Busy at speak start -> Busy, engine NOT poisoned.
    let (st_busy, _, _) = run_speak(&engine, text, 1);
    assert_eq!(st_busy, SirenStatus::NpuBusy);

    // 4. Retry once free -> Ok with exact audio.
    busy_start.store(false, Ordering::Release);
    let (st_ok, res_ok, pcm_ok) = run_speak(&engine, text, 2);
    assert_eq!(st_ok, SirenStatus::Ok);
    assert_eq!(res_ok.route, Route::Npu);
    assert_eq!(pcm_ok, expected);

    // 5. Mid-speech yield + busy on resume: resume_hardware() never blocks and returns Ok;
    //    the busy error is reported by the paused speak() without poisoning, and retry succeeds.
    let text_multi = "one two three four.";
    let expected_multi = expected_fake_audio(
        text_multi,
        "v1",
        1.0,
        fcfg.sample_rate,
        fcfg.samples_per_word,
    );
    let engine = Arc::new(engine);
    let eng_cb = Arc::clone(&engine);
    let triggered = Arc::new(AtomicBool::new(false));
    let triggered_cb = Arc::clone(&triggered);
    let (st_busy_res, _) = engine.speak(&SpeakRequest::new(text_multi, 3), |c| {
        if !triggered_cb.swap(true, Ordering::AcqRel) {
            assert_eq!(eng_cb.yield_hardware(0), SirenStatus::Timeout);
            let eng_r = Arc::clone(&eng_cb);
            std::thread::spawn(move || {
                while !eng_r.is_hardware_yielded() {
                    std::thread::yield_now();
                }
                assert_eq!(eng_r.resume_hardware(), SirenStatus::Ok);
            });
        }
        let _ = c;
        1
    });
    assert_eq!(st_busy_res, SirenStatus::NpuBusy);
    busy_resume.store(false, Ordering::Release);
    let (st_ok2, _, pcm_ok2) = run_speak(&engine, text_multi, 4);
    assert_eq!(st_ok2, SirenStatus::Ok);
    assert_eq!(pcm_ok2, expected_multi);
}

#[test]
fn fallback_gpu_real_failure_keeps_parked_primary_npu_alive_all_subcases() {
    use std::sync::atomic::{AtomicBool, Ordering};

    // Subcase A: GPU real failure with CPU fallback -> marks ONLY GPU failed, finishes on CPU,
    // next speak returns to NPU cleanly!
    {
        let model_id = make_unique_model_id("fb-gpu-fail-subcase-a");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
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
        let dir = FakeModelDir::new(&fcfg, "fb_gpu_fail_a");
        let engine = Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto")
            .engine;

        let text = "one two three.";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st1, res1, pcm1) = run_speak(&engine, text, 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Cpu);
        assert_eq!(pcm1, expected);

        npu_busy.store(false, Ordering::Release);
        let (st2, res2, pcm2) = run_speak(&engine, text, 2);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert_eq!(res2.fallbacks, 0);
        assert_eq!(pcm2, expected);
    }

    // Subcase B (HIGH-1): no CPU fallback + mid-speech busy resume parks NPU with
    // primary_yielded = true -> GPU fails for real -> restores usable NPU (yield cleared!),
    // returns Busy -> next speak after NPU free runs on NPU with 0 fallbacks!
    {
        let model_id = make_unique_model_id("fb-gpu-fail-subcase-b");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let nb2 = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_resume_hw_fn: Some(Arc::new(move |route| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy on resume"))
                } else {
                    Ok(())
                }
            })),
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb2.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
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
            route_order: vec![Route::Npu, Route::Gpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "fb_gpu_fail_b");
        let engine = Arc::new(
            Engine::load(make_auto_config(&dir, full_phone()))
                .expect("load auto")
                .engine,
        );

        let text = "First sentence here. Second sentence follows.";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let eng_y = Arc::clone(&engine);
        let yd = Arc::new(AtomicBool::new(false));
        let yd_cb = Arc::clone(&yd);
        let (st1, _) = engine.speak(&SpeakRequest::new(text, 1), |c| {
            if c.segment == 0 && c.segment_end && !yd_cb.swap(true, Ordering::AcqRel) {
                let _ = eng_y.yield_hardware(0);
                let eng_r = Arc::clone(&eng_y);
                std::thread::spawn(move || {
                    let _ = eng_r.yield_hardware(500);
                    std::thread::sleep(Duration::from_millis(20));
                    let _ = eng_r.resume_hardware();
                });
            }
            1
        });
        assert_eq!(st1, SirenStatus::NpuBusy);
        assert_eq!(engine.active_route(), Route::Npu);

        npu_busy.store(false, Ordering::Release);
        let (st2, res2, pcm2) = run_speak(&engine, text, 2);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert_eq!(res2.fallbacks, 0);
        assert_eq!(pcm2, expected);
    }

    // Subcase C (HIGH-2): busy at load -> GPU active -> GPU fails for real ->
    // NPU returns Busy during handle_route_failure -> NPU is NOT marked failed ->
    // next speak once NPU free succeeds on NPU!
    {
        let model_id = make_unique_model_id("fb-gpu-fail-subcase-c");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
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
            route_order: vec![Route::Npu, Route::Gpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "fb_gpu_fail_c");
        let engine = Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto on GPU")
            .engine;
        // Draft 6: active_route() stays Npu when NPU was only busy at load.
        assert_eq!(engine.active_route(), Route::Npu);

        let text = "one two three.";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let (st1, _, _) = run_speak(&engine, text, 1);
        assert_eq!(st1, SirenStatus::NpuBusy);

        npu_busy.store(false, Ordering::Release);
        let (st2, res2, pcm2) = run_speak(&engine, text, 2);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert_eq!(res2.fallbacks, 0);
        assert_eq!(pcm2, expected);
    }
}

#[test]
fn parked_primary_real_failure_during_quick_probe_retires_npu_permanently() {
    use std::sync::atomic::{AtomicU8, Ordering};
    let model_id = make_unique_model_id("parked-primary-real-fail");
    // 0 = busy, 1 = real backend failure, 2 = would succeed if retried
    let mode = Arc::new(AtomicU8::new(0));
    let m = Arc::clone(&mode);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route != Route::Npu {
                return Ok(());
            }
            match m.load(Ordering::Acquire) {
                0 => Err(siren_core::SirenError::npu_busy("npu: VTCM busy")),
                1 => Err(siren_core::SirenError::hardware_failed(
                    "npu: fatal error on probe",
                )),
                _ => Ok(()),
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
    let dir = FakeModelDir::new(&fcfg, "parked_primary_real_fail");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;

    let (st1, res1, _) = run_speak(&engine, "one.", 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(res1.fallbacks, 1);

    // Speak 2: quick probe on parked NPU hits real Backend failure -> permanently retired!
    mode.store(1, Ordering::Release);
    let (st2, res2, _) = run_speak(&engine, "two.", 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Gpu);
    assert_eq!(hooks.live_workers(Route::Npu), 0);
    let npu_starts_after_fail = hooks.npu_speak_start_count();

    // Speak 3: even if NPU mode returns to Ok, it must never be retried.
    mode.store(2, Ordering::Release);
    let (st3, res3, _) = run_speak(&engine, "three.", 3);
    assert_eq!(st3, SirenStatus::Ok);
    assert_eq!(res3.route, Route::Gpu);
    assert_eq!(hooks.npu_speak_start_count(), npu_starts_after_fail);
}

#[test]
fn forced_npu_mid_speech_yield_resume_busy_plain_retry_succeeds() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let model_id = make_unique_model_id("forced-mid-speech-resume-busy");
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
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "forced_mid_resume_busy");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Npu,
            phone_override: Some(full_phone()),
            ..Default::default()
        })
        .expect("load forced NPU")
        .engine,
    );

    let text = "First sentence here. Second sentence follows.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
    let eng_y = Arc::clone(&engine);
    let yd = Arc::new(AtomicBool::new(false));
    let yd_cb = Arc::clone(&yd);
    let (st1, _) = engine.speak(&SpeakRequest::new(text, 1), |c| {
        if c.segment == 0 && c.segment_end && !yd_cb.swap(true, Ordering::AcqRel) {
            let _ = eng_y.yield_hardware(0);
            let eng_r = Arc::clone(&eng_y);
            std::thread::spawn(move || {
                assert_eq!(eng_r.yield_hardware(500), SirenStatus::Ok);
                std::thread::sleep(Duration::from_millis(20));
                assert_eq!(eng_r.resume_hardware(), SirenStatus::Ok);
            });
        }
        1
    });
    assert_eq!(st1, SirenStatus::NpuBusy);

    // Free NPU and call plain speak() WITHOUT calling resume() again!
    busy_resume.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(pcm2, expected);
}

#[test]
fn idle_dropped_fallback_stalled_drop_triggers_abort_and_bounds_reap() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    // Sub-case A: uncooperative_stall_ms == 0 -> waits on abort_signal forever unless idle drop triggers it.
    {
        let model_id = make_unique_model_id("idle-drop-stall-abort");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let drop_entered = Arc::new(AtomicBool::new(false));
        let nb = Arc::clone(&npu_busy);
        let de = Arc::clone(&drop_entered);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
                }
            })),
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
        let dir = FakeModelDir::new(&fcfg, "idle_drop_stall_abort");
        let engine = Arc::new(
            Engine::load(make_auto_config(&dir, full_phone()))
                .expect("load auto")
                .engine,
        );
        engine.set_fallback_idle_timeout(Duration::from_millis(80));

        let (st1, res1, _) = run_speak(&engine, "idle stall abort.", 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Gpu);

        let dl = Instant::now() + Duration::from_millis(1_000);
        while !drop_entered.load(Ordering::Acquire) && Instant::now() < dl {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            drop_entered.load(Ordering::Acquire),
            "GPU idle drop did not fire"
        );
        std::thread::sleep(Duration::from_millis(30));

        npu_busy.store(false, Ordering::Release);
        let eng = Arc::clone(&engine);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let (st2, res2, _) = run_speak(&eng, "after idle drop.", 2);
            eng.shutdown();
            let _ = tx.send((st2, res2.route, t0.elapsed()));
        });
        let (st2, route2, elapsed) = rx.recv_timeout(Duration::from_millis(2_000)).expect(
            "speak/shutdown deadlocked waiting on idle-dropped fallback without abort_signal",
        );
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(route2, Route::Npu);
        assert!(
            elapsed < Duration::from_millis(400),
            "expected prompt abort-triggered exit, got {elapsed:?}"
        );
    }

    // Sub-case B: uncooperative_stall_ms == 2_000 -> reap must be bounded to ~SHUTDOWN_ABANDON_TIMEOUT (500 ms).
    {
        let model_id = make_unique_model_id("idle-drop-stall-bounded");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let drop_entered = Arc::new(AtomicBool::new(false));
        let nb = Arc::clone(&npu_busy);
        let de = Arc::clone(&drop_entered);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
                }
            })),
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
                uncooperative_stall_ms: 2_000,
                ..Default::default()
            },
        );
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "idle_drop_stall_bounded");
        let engine = Arc::new(
            Engine::load(make_auto_config(&dir, full_phone()))
                .expect("load auto")
                .engine,
        );
        engine.set_fallback_idle_timeout(Duration::from_millis(80));

        let (st1, res1, _) = run_speak(&engine, "idle stall bounded.", 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Gpu);

        let dl = Instant::now() + Duration::from_millis(1_000);
        while !drop_entered.load(Ordering::Acquire) && Instant::now() < dl {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            drop_entered.load(Ordering::Acquire),
            "GPU idle drop did not fire"
        );
        std::thread::sleep(Duration::from_millis(30));

        npu_busy.store(false, Ordering::Release);
        let eng = Arc::clone(&engine);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let t0 = Instant::now();
            let (st2, res2, _) = run_speak(&eng, "bounded after stall.", 2);
            let speak_elapsed = t0.elapsed();
            eng.shutdown();
            let _ = tx.send((st2, res2.route, speak_elapsed, t0.elapsed()));
        });
        let (st2, route2, speak_elapsed, total_elapsed) = rx
            .recv_timeout(Duration::from_millis(3_000))
            .expect("speak/shutdown exceeded timeout on stalled idle drop");
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(route2, Route::Npu);
        assert!(
            speak_elapsed < Duration::from_millis(1_200),
            "speak blocked too long on stalled idle drop: {speak_elapsed:?}"
        );
        assert!(
            total_elapsed < Duration::from_millis(1_700),
            "shutdown blocked too long on stalled idle drop: {total_elapsed:?}"
        );
    }
}

#[test]
fn yield_hardware_respects_deadline_with_slow_fallback_teardown() {
    use std::sync::atomic::{AtomicBool, Ordering};

    for (timeout_ms, max_elapsed_ms) in [(0i32, 200u64), (50i32, 250u64)] {
        let model_id = make_unique_model_id(&format!("yield-dl-{timeout_ms}"));
        let npu_busy = Arc::new(AtomicBool::new(true));
        let nb = Arc::clone(&npu_busy);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
                if route == Route::Npu && nb.load(Ordering::Acquire) {
                    Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
                } else {
                    Ok(())
                }
            })),
            on_drop_model: Some(Arc::new(move |route| {
                if route == Route::Gpu {
                    std::thread::sleep(Duration::from_millis(600));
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
        let dir = FakeModelDir::new(&fcfg, "yield_dl_fb");
        let engine = Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto")
            .engine;
        engine.set_fallback_idle_timeout(Duration::from_secs(10));

        let (st1, res1, _) = run_speak(&engine, "warm fallback.", 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Gpu);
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
}

#[test]
fn active_route_updates_to_npu_immediately_on_fallback_idle_drop() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let model_id = make_unique_model_id("active-route-idle-drop");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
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
    let dir = FakeModelDir::new(&fcfg, "active_route_idle_drop");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;
    engine.set_fallback_idle_timeout(Duration::from_millis(120));

    let (st1, res1, _) = run_speak(&engine, "idle route check.", 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    // Draft 11: active_route() stays Route::Npu (preferred next-job route) during busy fallback.
    assert_eq!(engine.active_route(), Route::Npu);
    assert!(engine.is_fallback_worker_live());

    let dl = Instant::now() + Duration::from_millis(1_000);
    while engine.is_fallback_worker_live() && Instant::now() < dl {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !engine.is_fallback_worker_live(),
        "fallback worker did not idle-drop"
    );
    // BEFORE calling speak(), active_route() must already report Route::Npu.
    assert_eq!(engine.active_route(), Route::Npu);
}

#[test]
fn handle_route_failure_auto_cancel_restores_parked_primary() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let model_id = make_unique_model_id("fail-cancel-restore-parked");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let cancel_target: Arc<std::sync::Mutex<Option<Arc<Engine>>>> =
        Arc::new(std::sync::Mutex::new(None));
    let ct = Arc::clone(&cancel_target);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
            } else {
                Ok(())
            }
        })),
        on_open_enter: Some(Arc::new(move |route| {
            if route == Route::Cpu
                && let Some(eng) = ct.lock().unwrap().as_ref()
            {
                eng.cancel(2);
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
    let dir = FakeModelDir::new(&fcfg, "fail_cancel_restore");
    let engine = Arc::new(
        Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto")
            .engine,
    );
    engine.set_fallback_idle_timeout(Duration::from_secs(10));
    *cancel_target.lock().unwrap() = Some(Arc::clone(&engine));

    let text = "one two three.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speak 1 (job=2): NPU busy -> parks NPU, falls back to GPU, GPU fails at step 1 ->
    // handle_route_failure opens CPU -> CPU on_open_enter cancels job 2.
    let (st1, _) = engine.speak(&SpeakRequest::new(text, 2), |_| 1);
    assert_eq!(st1, SirenStatus::Cancelled);
    assert_eq!(engine.active_route(), Route::Npu);

    npu_busy.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 3);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(pcm2, expected);
}

#[test]
fn try_promote_or_recheck_primary_restores_parked_npu_when_fallback_worker_gone() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let model_id = make_unique_model_id("restore-parked-gone-fb");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let gpu_stall_end_once = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let gs = Arc::clone(&gpu_stall_end_once);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
            } else {
                Ok(())
            }
        })),
        on_speak_end_hook: Some(Arc::new(move |route| {
            if route == Route::Gpu && gs.swap(false, Ordering::AcqRel) {
                std::thread::sleep(Duration::from_millis(250));
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let mut behaviors = std::collections::BTreeMap::new();
    behaviors.insert(
        Route::Gpu,
        FakeRouteBehavior {
            call_timeout_ms: 80,
            ..Default::default()
        },
    );
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        route_behaviors: behaviors,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "restore_parked_gone_fb");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto")
        .engine;
    engine.set_fallback_idle_timeout(Duration::from_secs(10));

    let text = "one two.";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    // Speak 1: NPU busy -> falls back to GPU; GPU's on_speak_end times out leaving rt.worker == None while parked_primary == Some(Npu).
    let (st1, res1, pcm1) = run_speak(&engine, text, 1);
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(res1.route, Route::Gpu);
    assert_eq!(pcm1, expected);
    assert_eq!(hooks.open_count(Route::Cpu), 0);

    // NPU frees -> Speak 2 restores parked NPU directly without opening CPU!
    npu_busy.store(false, Ordering::Release);
    let (st2, res2, pcm2) = run_speak(&engine, text, 2);
    assert_eq!(st2, SirenStatus::Ok);
    assert_eq!(res2.route, Route::Npu);
    assert_eq!(res2.fallbacks, 0);
    assert_eq!(hooks.open_count(Route::Cpu), 0);
    assert_eq!(pcm2, expected);
}

#[test]
fn try_promote_busy_at_load_continues_past_busy_npu_and_probes_gpu() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let model_id = make_unique_model_id("promote-busy-continue-gpu");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let gpu_busy = Arc::new(AtomicBool::new(true));
    let nb = Arc::clone(&npu_busy);
    let gb = Arc::clone(&gpu_busy);
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| match route {
            Route::Npu if nb.load(Ordering::Acquire) => {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
            }
            Route::Gpu if gb.load(Ordering::Acquire) => {
                Err(siren_core::SirenError::npu_busy("gpu: temporarily busy"))
            }
            _ => Ok(()),
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "promote_busy_continue_gpu");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto on CPU")
        .engine;
    // Draft 11: preferred next-job route stays NPU while temporarily busy at load.
    assert_eq!(engine.active_route(), Route::Npu);

    // GPU clears while NPU stays Busy -> next speak promotes to GPU.
    gpu_busy.store(false, Ordering::Release);
    let (st, res, _) = run_speak(&engine, "promote to gpu.", 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(res.fallbacks, 0);
}

#[test]
fn try_promote_busy_at_load_npu_open_ok_but_speak_start_busy_keeps_warm_gpu() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let model_id = make_unique_model_id("promote-open-ok-start-busy");
    let npu_open_busy = Arc::new(AtomicBool::new(true));
    let nob = Arc::clone(&npu_open_busy);
    let hooks = Arc::new(FakeHooks {
        on_open_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nob.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy at open"))
            } else {
                Ok(())
            }
        })),
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy at start"))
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
    let dir = FakeModelDir::new(&fcfg, "promote_open_ok_start_busy");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto on GPU")
        .engine;
    // Draft 11: preferred next-job route stays NPU while temporarily busy at load.
    assert_eq!(engine.active_route(), Route::Npu);
    assert_eq!(hooks.open_count(Route::Gpu), 1);

    // NPU open now succeeds, but on_speak_start_with_wait returns Busy.
    npu_open_busy.store(false, Ordering::Release);
    let (st, res, _) = run_speak(&engine, "keep warm gpu.", 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(
        hooks.open_count(Route::Gpu),
        1,
        "warm GPU must NOT be retired and reopened"
    );
}

#[test]
fn mid_speech_busy_calls_on_speak_end_exactly_once() {
    use std::sync::atomic::Ordering;

    // Sub-case A: Forced Route::Npu mid-speech Next returns Busy.
    {
        let model_id = make_unique_model_id("double-end-forced-busy");
        let hooks = Arc::new(FakeHooks::default());
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut behaviors = std::collections::BTreeMap::new();
        behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                step_error: SirenStatus::NpuBusy,
                ..Default::default()
            },
        );
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "double_end_forced_busy");
        let engine = Engine::load(EngineConfig {
            model_dir: dir.path.clone(),
            route: Route::Npu,
            phone_override: Some(full_phone()),
            ..Default::default()
        })
        .expect("load forced NPU")
        .engine;

        let (st, _, _) = run_speak(&engine, "one two three.", 1);
        assert_eq!(st, SirenStatus::NpuBusy);
        assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 1);
    }

    // Sub-case B: AUTO [Npu, Gpu] with GPU skipped (no fallback available, primary restored).
    {
        let model_id = make_unique_model_id("double-end-auto-no-fb");
        let hooks = Arc::new(FakeHooks::default());
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let mut behaviors = std::collections::BTreeMap::new();
        behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                fail_at_step: 1,
                step_error: SirenStatus::NpuBusy,
                ..Default::default()
            },
        );
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu],
            route_behaviors: behaviors,
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "double_end_auto_no_fb");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes = siren_engine::engine::route_skip_bit(Route::Gpu);
        let engine = Engine::load(cfg).expect("load auto").engine;

        let (st, _, _) = run_speak(&engine, "one two three.", 1);
        assert_eq!(st, SirenStatus::NpuBusy);
        assert_eq!(hooks.speak_end_count.load(Ordering::Acquire), 1);
    }
}

#[test]
fn speed_test_busy_does_not_permanently_fail_gpu_candidate() {
    let model_id = make_unique_model_id("speed-test-busy-gpu");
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
        route_order: vec![Route::Gpu, Route::Cpu],
        route_behaviors: behaviors,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "speed_test_busy_gpu");
    let engine = Engine::load(make_auto_config(&dir, full_phone()))
        .expect("load auto falls back to CPU")
        .engine;
    // Draft 11: preferred next-job route stays GPU while temporarily busy at load.
    assert_eq!(engine.active_route(), Route::Gpu);

    // Clear GPU speed-test Busy by rewriting config.json without the injected fault.
    let cleared_cfg = format!(
        r#"{{
  "model_id": "{model_id}",
  "family": "fake",
  "name": "Fake Tone Model",
  "sample_rate": 16000,
  "min_speed": 0.5,
  "max_speed": 2.0,
  "samples_per_word": 800,
  "route_order": ["gpu", "cpu"],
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

    let (st, res, _) = run_speak(&engine, "promote gpu after speed test busy.", 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);
    assert_eq!(res.fallbacks, 0);
}

#[test]
fn speak_exit_yield_panic_on_restored_parked_primary_fails_cleanly() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let model_id = make_unique_model_id("yield-panic-restored-parked");
    let npu_busy = Arc::new(AtomicBool::new(true));
    let yield_enter_count = Arc::new(AtomicUsize::new(0));
    let nb = Arc::clone(&npu_busy);
    let yec = Arc::clone(&yield_enter_count);
    let hooks = Arc::new(FakeHooks {
        on_speak_start_with_wait_fn: Some(Arc::new(move |route, _wait| {
            if route == Route::Npu && nb.load(Ordering::Acquire) {
                Err(siren_core::SirenError::npu_busy("npu: VTCM busy"))
            } else {
                Ok(())
            }
        })),
        on_yield_enter: Some(Arc::new(move |route| {
            if route == Route::Npu {
                yec.fetch_add(1, Ordering::AcqRel);
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
    let mut behaviors = std::collections::BTreeMap::new();
    behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            panic_on_yield: true,
            ..Default::default()
        },
    );
    let fcfg = FakeModelConfig {
        model_id,
        route_order: vec![Route::Npu, Route::Gpu],
        route_behaviors: behaviors,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "yield_panic_restored_parked");
    let engine = Arc::new(
        Engine::load(make_auto_config(&dir, full_phone()))
            .expect("load auto")
            .engine,
    );
    engine.set_fallback_idle_timeout(Duration::from_secs(10));

    let yield_handle = Arc::new(std::sync::Mutex::new(None));
    let yh = Arc::clone(&yield_handle);
    let eng_cb = Arc::clone(&engine);
    let spawned = Arc::new(AtomicBool::new(false));
    let sp = Arc::clone(&spawned);

    // Request yield on segment_end so the speak exits straight into SpeakExitGuard::drop
    // (skipping yield_and_cancel_gate), restoring parked NPU and invoking its panicking on_yield.
    let (st, res) = engine.speak(&SpeakRequest::new("one two three.", 1), move |c| {
        if c.segment_end && !sp.swap(true, Ordering::AcqRel) {
            let eng_y = Arc::clone(&eng_cb);
            let h = std::thread::spawn(move || eng_y.yield_hardware(500));
            *yh.lock().unwrap() = Some(h);
            let dl = Instant::now() + Duration::from_millis(200);
            while !eng_cb.is_yield_requested() && Instant::now() < dl {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.route, Route::Gpu);

    let yst = yield_handle
        .lock()
        .unwrap()
        .take()
        .expect("yield thread spawned")
        .join()
        .expect("yield thread join");
    assert_eq!(
        yst,
        SirenStatus::HardwareFailed,
        "panicked on_yield on restored parked primary must fail yield_hardware, not hang/timeout"
    );
    assert_eq!(
        yield_enter_count.load(Ordering::Acquire),
        1,
        "panicked on_yield must be handled once in SpeakExitGuard::drop and not retried"
    );
    assert_eq!(hooks.live_workers(Route::Npu), 0);
}

#[test]
fn routes_draft14_skip_routes_load_busy_drop_return_and_fixed_ignored() {
    use siren_core::error::SirenError;
    use siren_engine::engine::{GpuProbe, route_skip_bit};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // Default skip_routes is 0.
    assert_eq!(EngineConfig::default().skip_routes, 0);

    // 1. AUTO + invalid skip_routes (AUTO bit 0x01 or all three 0x0e): InvalidUse with
    //    0 NPU probes and 0 GPU probes.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-d14-invalid"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_d14_invalid");
        let gpu_probes = Arc::new(AtomicUsize::new(0));
        let all_skip =
            route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
        for bad_mask in [1 << (Route::Auto as i32), all_skip, 0x10, -1] {
            let gp = Arc::clone(&gpu_probes);
            let cfg = EngineConfig {
                model_dir: dir.path.clone(),
                route: Route::Auto,
                skip_routes: bad_mask,
                phone_override: None,
                gpu_probe: Some(GpuProbe::new(move || {
                    gp.fetch_add(1, Ordering::SeqCst);
                    true
                })),
                ..Default::default()
            };
            let err = match Engine::load(cfg) {
                Ok(_) => panic!("expected InvalidUse for bad_mask={bad_mask:#x}"),
                Err(e) => e,
            };
            assert_eq!(
                err.status,
                SirenStatus::InvalidUse,
                "bad_mask={bad_mask:#x}"
            );
        }
        assert_eq!(gpu_probes.load(Ordering::SeqCst), 0);
    }

    // 2. AUTO + skip_routes = SKIP_GPU: GPU never probed, opened, or used across load,
    //    busy NPU fallback (straight to CPU), return to NPU when free, and NPU_DROPPED
    //    (straight to CPU).
    {
        let model_id = make_unique_model_id("rt-d14-skip-gpu");
        let npu_busy = Arc::new(AtomicBool::new(true));
        let npu_fail = Arc::new(AtomicBool::new(false));
        let gpu_probes = Arc::new(AtomicUsize::new(0));
        let nb = Arc::clone(&npu_busy);
        let nf = Arc::clone(&npu_fail);
        let gp = Arc::clone(&gpu_probes);

        let hooks = Arc::new(FakeHooks {
            on_speak_start_fn: Some(Arc::new(move |r| {
                if r == Route::Npu {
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
        let dir = FakeModelDir::new(&fcfg, "rt_d14_skip_gpu");
        // 2a. Without phone_override: GPU probe is never called even when NPU is absent.
        {
            let gp_c = Arc::clone(&gp);
            let cfg = EngineConfig {
                model_dir: dir.path.clone(),
                route: Route::Auto,
                skip_routes: route_skip_bit(Route::Gpu),
                npu_wait_ms: 0,
                phone_override: None,
                gpu_probe: Some(GpuProbe::new(move || {
                    gp_c.fetch_add(1, Ordering::SeqCst);
                    true
                })),
                ..Default::default()
            };
            let engine_real = Engine::load(cfg).expect("load AUTO skip GPU").engine;
            assert_ne!(engine_real.active_route(), Route::Gpu);
            assert_eq!(gpu_probes.load(Ordering::SeqCst), 0);
            assert_eq!(hooks.open_count(Route::Gpu), 0);
        }

        // 2b. With full_phone(): test load -> busy fallback -> return -> NPU_DROPPED.
        let mut cfg_phone = make_auto_config(&dir, full_phone());
        cfg_phone.skip_routes = route_skip_bit(Route::Gpu);
        cfg_phone.npu_wait_ms = 0;
        let engine = Engine::load(cfg_phone)
            .expect("load AUTO skip GPU with full phone")
            .engine;
        assert_eq!(engine.active_route(), Route::Npu);

        // Busy NPU falls back straight to CPU; active_route stays NPU.
        let (st1, res1, _) = run_speak(&engine, "busy fallback.", 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Cpu);
        assert!(res1.fell_back);
        assert_eq!(engine.active_route(), Route::Npu);

        // Once NPU is free, next speak returns to NPU.
        npu_busy.store(false, Ordering::Release);
        let (st2, res2, _) = run_speak(&engine, "return to npu.", 2);
        assert_eq!(st2, SirenStatus::Ok);
        assert_eq!(res2.route, Route::Npu);
        assert!(!res2.fell_back);

        // NPU_DROPPED falls back straight to CPU; GPU still never probed or opened.
        npu_fail.store(true, Ordering::Release);
        let (st3, res3, _) = run_speak(&engine, "npu dropped.", 3);
        assert_eq!(st3, SirenStatus::Ok);
        assert_eq!(res3.route, Route::Cpu);
        assert_eq!(engine.active_route(), Route::Cpu);

        assert_eq!(gpu_probes.load(Ordering::SeqCst), 0);
        assert_eq!(hooks.open_count(Route::Gpu), 0);
    }

    // 3. AUTO + skip_routes = SKIP_NPU: NPU never probed, opened, or used.
    {
        let model_id = make_unique_model_id("rt-d14-skip-npu");
        let hooks = Arc::new(FakeHooks::default());
        let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));
        let fcfg = FakeModelConfig {
            model_id,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_d14_skip_npu");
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
        assert_eq!(hooks.open_count(Route::Npu), 0);
    }

    // 4. AUTO + skip_routes = SKIP_GPU | SKIP_CPU: busy NPU returns NpuBusy;
    //    NPU_DROPPED returns HardwareFailed; neither GPU nor CPU probed or opened.
    {
        let model_id = make_unique_model_id("rt-d14-only-npu");
        let npu_fail = Arc::new(AtomicBool::new(false));
        let nf = Arc::clone(&npu_fail);
        let hooks = Arc::new(FakeHooks {
            on_speak_start_fn: Some(Arc::new(move |r| {
                if r == Route::Npu {
                    if nf.load(Ordering::Acquire) {
                        return Err(SirenError::hardware_failed("npu: dropped"));
                    }
                    return Err(SirenError::npu_busy("npu: busy"));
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
        let dir = FakeModelDir::new(&fcfg, "rt_d14_only_npu");
        let mut cfg = make_auto_config(&dir, full_phone());
        cfg.skip_routes = route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
        cfg.npu_wait_ms = 0;
        let engine = Engine::load(cfg).expect("load AUTO skip GPU+CPU").engine;
        assert_eq!(engine.active_route(), Route::Npu);

        let (st_busy, _, _) = run_speak(&engine, "busy only npu.", 10);
        assert_eq!(st_busy, SirenStatus::NpuBusy);

        npu_fail.store(true, Ordering::Release);
        let (st_drop, _, _) = run_speak(&engine, "dropped only npu.", 11);
        assert_eq!(st_drop, SirenStatus::HardwareFailed);

        assert_eq!(hooks.open_count(Route::Gpu), 0);
        assert_eq!(hooks.open_count(Route::Cpu), 0);
    }

    // 5. Fixed routes (NPU, GPU, CPU) ignore skip_routes completely, including AUTO bit,
    //    all three bits, and own route bit.
    {
        let fcfg = FakeModelConfig {
            model_id: make_unique_model_id("rt-d14-fixed"),
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            ..Default::default()
        };
        let dir = FakeModelDir::new(&fcfg, "rt_d14_fixed");
        let all_skip =
            route_skip_bit(Route::Npu) | route_skip_bit(Route::Gpu) | route_skip_bit(Route::Cpu);
        for route in [Route::Npu, Route::Gpu, Route::Cpu] {
            for mask in [1 << (Route::Auto as i32), all_skip, route_skip_bit(route)] {
                let mut cfg = make_auto_config(&dir, full_phone());
                cfg.route = route;
                cfg.skip_routes = mask;
                let engine = Engine::load(cfg)
                    .unwrap_or_else(|e| panic!("fixed {route} mask={mask:#x} failed: {e:?}"))
                    .engine;
                assert_eq!(engine.active_route(), route);
            }
        }
    }
}
