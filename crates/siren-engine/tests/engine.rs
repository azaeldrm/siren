// SPDX-License-Identifier: MIT

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use siren_core::error::SirenStatus;
use siren_core::family::{Phone, Route};
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
use siren_engine::fake_family::{
    FakeHooks, FakeModelConfig, FakeModelDir, FakeRouteBehavior, ScopedFakeHooks,
    expected_fake_audio, make_unique_model_id,
};

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

fn make_cpu_config(dir: &FakeModelDir) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Cpu,
        phone_override: Some(full_phone()),
        ..Default::default()
    }
}

fn make_auto_config(dir: &FakeModelDir) -> EngineConfig {
    EngineConfig {
        model_dir: dir.path.clone(),
        route: Route::Auto,
        phone_override: Some(full_phone()),
        ..Default::default()
    }
}

#[test]
fn engine_multi_sentence_streaming_and_metadata() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("eng-multi"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "eng_multi");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    assert_eq!(loaded.engine.active_route(), Route::Cpu);

    let text = "Hello world! Second café sentence? Final one.";
    let expected = expected_fake_audio(text, "v1", 1.0, cfg.sample_rate, cfg.samples_per_word);

    let mut pcm = Vec::new();
    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    let mut prev_seg = -1i32;
    let mut saw_segment_end = Vec::new();
    let mut last_seg_end = false;
    let mut chunk_count = 0usize;
    let mut segments_seen = Vec::new();

    let req = SpeakRequest::new(text, 42);
    let (status, res) = loaded.engine.speak(&req, |chunk| {
        assert_eq!(chunk.sample_rate, cfg.sample_rate);
        assert!(chunk.text_start <= chunk.text_end);
        assert!(chunk.text_end <= text.len());
        assert!(text.is_char_boundary(chunk.text_start));
        assert!(text.is_char_boundary(chunk.text_end));
        assert!(chunk.text_start >= prev_start);
        assert!(chunk.text_end >= prev_end);
        assert!(chunk.segment >= prev_seg);

        if chunk.segment != prev_seg {
            if prev_seg >= 0 {
                assert!(
                    last_seg_end,
                    "previous segment {prev_seg} must end with segment_end == true"
                );
            }
            segments_seen.push(chunk.segment);
        } else {
            assert!(
                !last_seg_end,
                "segment_end must only be true on the final chunk of a segment"
            );
        }

        prev_start = chunk.text_start;
        prev_end = chunk.text_end;
        prev_seg = chunk.segment;
        last_seg_end = chunk.segment_end;
        if chunk.segment_end {
            saw_segment_end.push(chunk.segment);
        }
        pcm.extend_from_slice(chunk.samples);
        chunk_count += 1;
        1
    });

    assert_eq!(status, SirenStatus::Ok);
    assert!(last_seg_end);
    assert!(chunk_count >= 3);
    assert_eq!(segments_seen, vec![0, 1, 2]);
    assert_eq!(saw_segment_end, vec![0, 1, 2]);
    assert_eq!(pcm, expected);
    assert_eq!(res.text_done, text.len());
    assert_eq!(res.samples, pcm.len() as i64);
    assert_eq!(res.route, Route::Cpu);
    assert_eq!(res.fallbacks, 0);
    assert!(res.total_ms >= 0.0);
    assert!(res.first_output_ms >= 0.0);
    assert!(res.first_output_ms <= res.total_ms + 5.0);
    assert!(res.cpu_ms >= 0.0 && res.cpu_ms.is_finite());
}

#[test]
fn engine_concurrent_speak_returns_busy() {
    let model_id = make_unique_model_id("eng-busy");
    let gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let gate_hook = Arc::clone(&gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            if step_index == 0 {
                let (mu, cv) = &*gate_hook;
                let mut state = mu.lock().unwrap();
                state.0 = true;
                cv.notify_all();
                while !state.1 {
                    state = cv.wait(state).unwrap();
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
    let dir = FakeModelDir::new(&fcfg, "eng_busy");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let text1 = "alpha one beta two";
    let expected1 = expected_fake_audio(text1, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let eng1 = Arc::clone(&engine);
    let t1 = thread::spawn(move || {
        let mut pcm = Vec::new();
        let req = SpeakRequest::new(text1, 10);
        let (st, res) = eng1.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, res, pcm)
    });

    {
        let (mu, cv) = &*gate;
        let mut state = mu.lock().unwrap();
        while !state.0 {
            let (next, timeout) = cv.wait_timeout(state, Duration::from_secs(5)).unwrap();
            state = next;
            if timeout.timed_out() && !state.0 {
                panic!("timed out waiting for step 0");
            }
        }
    }

    let second_callbacks = AtomicUsize::new(0);
    let req2 = SpeakRequest::new("should not speak", 11);
    let (st2, _res2) = engine.speak(&req2, |_| {
        second_callbacks.fetch_add(1, Ordering::Relaxed);
        1
    });
    assert_eq!(st2, SirenStatus::EngineBusy);
    assert_eq!(second_callbacks.load(Ordering::Relaxed), 0);

    {
        let (mu, cv) = &*gate;
        let mut state = mu.lock().unwrap();
        state.1 = true;
        cv.notify_all();
    }

    let (st1, _res1, pcm1) = t1.join().unwrap();
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(pcm1, expected1);
}

#[test]
fn engine_no_speech_inputs() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("eng-nospeech"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "eng_nospeech");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

    let cases = [
        ("", 0),
        ("   \t\n  ", 0),
        ("... --- !!! ???", 0),
        ("😀 🎉 @#$", 5),
    ];

    for (idx, (text, expected_unknown)) in cases.iter().enumerate() {
        let mut callbacks = 0usize;
        let req = SpeakRequest::new(text, 20 + idx as i64);
        let (st, res) = loaded.engine.speak(&req, |_| {
            callbacks += 1;
            1
        });
        assert_eq!(st, SirenStatus::Input, "text={text:?}");
        assert_eq!(res.unknown_symbols, *expected_unknown, "text={text:?}");
        assert_eq!(res.samples, 0);
        assert_eq!(callbacks, 0);
        assert!(res.cpu_ms >= 0.0 && res.cpu_ms.is_finite());
    }
}

#[test]
fn engine_voice_and_speed_validation_and_job_zero() {
    let fcfg = FakeModelConfig {
        model_id: make_unique_model_id("eng-validate"),
        min_speed: 0.5,
        max_speed: 2.0,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "eng_validate");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

    let run = |voice: Option<&str>, speed: f32, job: i64| -> (SirenStatus, Vec<i16>) {
        let mut pcm = Vec::new();
        let req = SpeakRequest {
            text: "one two three",
            voice,
            speed,
            job,
            route: Route::Auto,
            pronunciation_rules: true,
        };
        let (st, _) = loaded.engine.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, pcm)
    };

    let expected_v1 = expected_fake_audio("one two three", "v1", 1.0, 16_000, 800);
    let expected_v2 = expected_fake_audio("one two three", "v2", 1.0, 16_000, 800);
    let expected_fast = expected_fake_audio("one two three", "v1", 1.5, 16_000, 800);

    let (st, pcm) = run(None, 1.0, 1);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected_v1);

    let (st, pcm) = run(Some(""), 1.0, 2);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected_v1);

    let (st, pcm) = run(Some("v2"), 1.0, 3);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected_v2);
    assert_ne!(expected_v1, expected_v2);

    let (st, pcm) = run(Some("v1"), 1.5, 4);
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected_fast);

    assert_eq!(
        run(Some("no-such-voice"), 1.0, 5).0,
        SirenStatus::InvalidUse
    );
    assert_eq!(run(Some("v1"), 0.4, 6).0, SirenStatus::InvalidUse);
    assert_eq!(run(Some("v1"), 2.1, 7).0, SirenStatus::InvalidUse);
    assert_eq!(run(Some("v1"), 0.0, 8).0, SirenStatus::InvalidUse);
    assert_eq!(run(Some("v1"), -1.0, 9).0, SirenStatus::InvalidUse);
    assert_eq!(run(Some("v1"), f32::NAN, 10).0, SirenStatus::InvalidUse);
    assert_eq!(
        run(Some("v1"), f32::INFINITY, 11).0,
        SirenStatus::InvalidUse
    );
    assert_eq!(run(Some("v1"), 1.0, 0).0, SirenStatus::InvalidUse);
}

#[test]
fn engine_slow_callback_backpressure() {
    let model_id = make_unique_model_id("eng-backpressure");
    let step1_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let step1_entered_hook = Arc::clone(&step1_entered);
    let cb_gate = Arc::new((Mutex::new((false, false)), Condvar::new()));
    let cb_gate_cb = Arc::clone(&cb_gate);

    let hooks = Arc::new(FakeHooks {
        on_step_enter: Some(Arc::new(move |_route, step_index| {
            if step_index == 1 {
                let (mu, cv) = &*step1_entered_hook;
                *mu.lock().unwrap() = true;
                cv.notify_all();
            }
        })),
        ..Default::default()
    });
    let _scoped = ScopedFakeHooks::new(model_id.clone(), hooks);

    let fcfg = FakeModelConfig {
        model_id,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&fcfg, "eng_backpressure");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");
    let engine = Arc::new(loaded.engine);

    let eng_thread = Arc::clone(&engine);
    let text = "zero one two three";
    let expected = expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);

    let speaker = thread::spawn(move || {
        let mut pcm = Vec::new();
        let mut chunk_idx = 0usize;
        let req = SpeakRequest::new(text, 77);
        let (st, _) = eng_thread.speak(&req, |c| {
            if chunk_idx == 0 {
                let (mu, cv) = &*cb_gate_cb;
                let mut state = mu.lock().unwrap();
                state.0 = true;
                cv.notify_all();
                while !state.1 {
                    state = cv.wait(state).unwrap();
                }
            }
            chunk_idx += 1;
            pcm.extend_from_slice(c.samples);
            1
        });
        (st, pcm)
    });

    // Wait until on_audio for chunk 0 is actively blocked inside the callback.
    {
        let (mu, cv) = &*cb_gate;
        let mut state = mu.lock().unwrap();
        let (next, timeout) = cv
            .wait_timeout_while(state, Duration::from_secs(5), |s| !s.0)
            .unwrap();
        state = next;
        assert!(!timeout.timed_out() && state.0);
    }

    // Step 1 must NOT start while on_audio for chunk 0 is still blocked.
    {
        let (mu, cv) = &*step1_entered;
        let state = mu.lock().unwrap();
        let (after, _) = cv
            .wait_timeout_while(state, Duration::from_millis(30), |entered| !*entered)
            .unwrap();
        assert!(
            !*after,
            "step 1 must not start while on_audio for chunk 0 is blocked"
        );
    }

    // Release callback for chunk 0; speaking must complete with exact audio.
    {
        let (mu, cv) = &*cb_gate;
        let mut state = mu.lock().unwrap();
        state.1 = true;
        cv.notify_all();
    }

    let (st, pcm) = speaker.join().unwrap();
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(pcm, expected);
}

#[test]
fn engine_callback_thread_affinity() {
    let mut fcfg = FakeModelConfig {
        model_id: make_unique_model_id("eng-affinity"),
        ..Default::default()
    };
    // Force timeout-guarded execution so next() runs on a helper thread.
    fcfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            call_timeout_ms: 500,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&fcfg, "eng_affinity");
    let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

    let caller_tid = thread::current().id();
    let seen_chunks = AtomicUsize::new(0);
    let req = SpeakRequest::new("one two three four", 88);
    let (st, _) = loaded.engine.speak(&req, |_| {
        assert_eq!(thread::current().id(), caller_tid);
        seen_chunks.fetch_add(1, Ordering::Relaxed);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(seen_chunks.load(Ordering::Relaxed), 4);
}

#[test]
fn engine_panic_isolation_forced_and_auto() {
    // Forced route panic: returns Failed and subsequent speak() also returns Failed.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("eng-panic-forced"),
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                panic_at_step: 1,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "eng_panic_forced");
        let loaded = Engine::load(make_cpu_config(&dir)).expect("load engine");

        let req1 = SpeakRequest::new("zero one two", 1);
        let (st1, _) = loaded.engine.speak(&req1, |_| 1);
        assert_eq!(st1, SirenStatus::Internal);

        let saw_cb = AtomicBool::new(false);
        let req2 = SpeakRequest::new("hello again", 2);
        let (st2, _) = loaded.engine.speak(&req2, |_| {
            saw_cb.store(true, Ordering::Relaxed);
            1
        });
        assert_eq!(st2, SirenStatus::HardwareFailed);
        assert!(!saw_cb.load(Ordering::Relaxed));
    }

    // AUTO mode panic on NPU: falls back cleanly to CPU with no word lost or repeated.
    {
        let mut fcfg = FakeModelConfig {
            model_id: make_unique_model_id("eng-panic-auto"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        fcfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                panic_at_step: 1,
                ..Default::default()
            },
        );
        let dir = FakeModelDir::new(&fcfg, "eng_panic_auto");
        let loaded = Engine::load(make_auto_config(&dir)).expect("load engine");
        assert_eq!(loaded.engine.active_route(), Route::Npu);

        let text = "zero one two three";
        let expected =
            expected_fake_audio(text, "v1", 1.0, fcfg.sample_rate, fcfg.samples_per_word);
        let mut pcm = Vec::new();
        let req = SpeakRequest::new(text, 3);
        let (st, res) = loaded.engine.speak(&req, |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(res.fallbacks, 1);
        assert_eq!(loaded.engine.active_route(), Route::Cpu);
        assert_eq!(pcm, expected);
    }
}
