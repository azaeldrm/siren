// SPDX-License-Identifier: MIT

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

use siren_core::error::SirenStatus;
use siren_core::family::{
    AudioSink, Phone, Route, RouteAbortSignal, RouteContext, Sentence, StepKind, Voice,
};
use siren_core::package::{load_package, verify_package};
use siren_engine::fake_family::{
    FakeHooks, FakeModelConfig, FakeModelDir, FakeRouteBehavior, ScopedFakeHooks,
    expected_fake_audio, fake_family, make_unique_model_id, synthesize_fake_word,
    tokenize_fake_text,
};
use siren_engine::registry::find_family;

struct CollectSink {
    samples: Vec<i16>,
    emit_calls: usize,
}

impl CollectSink {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
            emit_calls: 0,
        }
    }
}

impl AudioSink for CollectSink {
    fn emit(&mut self, samples: &[i16]) {
        self.samples.extend_from_slice(samples);
        self.emit_calls += 1;
    }
}

fn make_sentence(text: &str) -> Sentence {
    Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    }
}

fn make_voice(id: &str) -> Voice {
    Voice {
        id: id.to_string(),
        name: String::new(),
        language: String::new(),
    }
}

fn make_ctx(route: Route) -> RouteContext {
    RouteContext {
        route,
        threads: 1,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: true,
        call_timeout: Duration::from_secs(3),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    }
}

#[test]
fn fake_family_package_verifies_and_checks() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("ff-pkg"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "pkg");

    let verified = verify_package(dir.path()).expect("verify fake package");
    assert_eq!(verified.family, "fake");
    let pkg = load_package(dir.path()).expect("load fake package");

    let registered = find_family("fake").expect("fake family must be registered");
    assert_eq!(registered.id(), "fake");
    fake_family().check(&pkg).expect("check valid package");

    // Missing required config file role must be rejected.
    let mut bad_pkg = pkg.clone();
    bad_pkg.files.remove("config");
    let err = fake_family()
        .check(&bad_pkg)
        .expect_err("missing config must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    // Invalid config JSON must be rejected.
    std::fs::write(dir.path().join("config.json"), b"{not json").unwrap();
    let err = fake_family()
        .check(&pkg)
        .expect_err("invalid config json must fail");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
}

#[test]
fn fake_family_deterministic_audio_exactness() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("ff-wave"),
        sample_rate: 16_000,
        samples_per_word: 800,
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "wave");
    let pkg = load_package(dir.path()).unwrap();

    let mut m_npu = fake_family().open(&pkg, &make_ctx(Route::Npu)).unwrap();
    let mut m_cpu = fake_family().open(&pkg, &make_ctx(Route::Cpu)).unwrap();

    let text = "Hello, world! It's 2026.";
    let tok = tokenize_fake_text(text);
    assert_eq!(tok.words.len(), 4);
    assert_eq!(tok.trailing_unknown, 0);

    let sym_only = tokenize_fake_text("😀 🎉 @#$");
    assert!(sym_only.words.is_empty());
    assert_eq!(sym_only.trailing_unknown, 5);

    let expected = expected_fake_audio(text, "v1", 1.0, cfg.sample_rate, cfg.samples_per_word);
    assert_eq!(expected.len(), 4 * 800);

    // Different words, voices, and speeds produce distinct predictable audio.
    assert_ne!(
        synthesize_fake_word("alpha", "v1", 1.0, 16_000, 800),
        synthesize_fake_word("beta", "v1", 1.0, 16_000, 800)
    );
    assert_ne!(
        synthesize_fake_word("alpha", "v1", 1.0, 16_000, 800),
        synthesize_fake_word("alpha", "v2", 1.0, 16_000, 800)
    );
    assert_eq!(
        synthesize_fake_word("alpha", "v1", 0.5, 16_000, 800).len(),
        1600
    );
    assert_eq!(
        synthesize_fake_word("alpha", "v1", 2.0, 16_000, 800).len(),
        400
    );

    let run_all = |model: &mut dyn siren_core::family::Model| -> Vec<i16> {
        let mut sp = model
            .start(&make_sentence(text), &make_voice("v1"), 1.0)
            .unwrap();
        let mut sink = CollectSink::new();
        let mut steps = 0usize;
        loop {
            let st = sp.next(&mut sink).unwrap();
            steps += 1;
            if st.kind == StepKind::Done {
                break;
            }
            assert_eq!(st.kind, StepKind::More);
        }
        assert_eq!(steps, 4);
        sink.samples
    };

    assert_eq!(run_all(&mut *m_npu), expected);
    assert_eq!(run_all(&mut *m_cpu), expected);
}

#[test]
fn fake_family_routes_respect_configured_order() {
    let phone = Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    };

    let cfg1 = FakeModelConfig {
        model_id: make_unique_model_id("ff-order-1"),
        route_order: vec![Route::Cpu, Route::Gpu, Route::Npu],
        ..Default::default()
    };
    let dir1 = FakeModelDir::new(&cfg1, "order1");
    let pkg1 = load_package(dir1.path()).unwrap();
    assert_eq!(
        fake_family().routes(&pkg1, &phone),
        vec![Route::Cpu, Route::Gpu, Route::Npu]
    );

    let cfg2 = FakeModelConfig {
        model_id: make_unique_model_id("ff-order-2"),
        route_order: vec![Route::Gpu],
        ..Default::default()
    };
    let dir2 = FakeModelDir::new(&cfg2, "order2");
    let pkg2 = load_package(dir2.path()).unwrap();
    assert_eq!(fake_family().routes(&pkg2, &phone), vec![Route::Gpu]);
}

#[test]
fn fake_family_progress_resume_across_routes() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("ff-prog"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "prog");
    let pkg = load_package(dir.path()).unwrap();

    let mut m_npu = fake_family().open(&pkg, &make_ctx(Route::Npu)).unwrap();
    let mut m_cpu = fake_family().open(&pkg, &make_ctx(Route::Cpu)).unwrap();

    let text = "one 😀 two three @ four five 🎉";
    let expected = expected_fake_audio(text, "v2", 1.25, cfg.sample_rate, cfg.samples_per_word);

    let mut sp1 = m_npu
        .start(&make_sentence(text), &make_voice("v2"), 1.25)
        .unwrap();
    let mut sink = CollectSink::new();
    let mut unknown_total = 0i32;

    for _ in 0..2 {
        let st = sp1.next(&mut sink).unwrap();
        assert_eq!(st.kind, StepKind::More);
        unknown_total += st.unknown_symbols;
    }

    let prog = sp1.progress();
    assert_eq!(prog.family_id, "fake");
    assert_eq!(prog.samples_delivered, sink.samples.len() as i64);

    let mut sp2 = m_cpu.resume(&prog).unwrap();
    loop {
        let st = sp2.next(&mut sink).unwrap();
        unknown_total += st.unknown_symbols;
        if st.kind == StepKind::Done {
            break;
        }
        assert_eq!(st.kind, StepKind::More);
    }

    assert_eq!(sink.samples, expected);
    assert_eq!(unknown_total, 3);
}

#[test]
fn fake_family_fault_injection_and_hooks() {
    let model_id = make_unique_model_id("ff-fault");
    let hooks = Arc::new(FakeHooks::default());
    let _scoped = ScopedFakeHooks::new(model_id.clone(), Arc::clone(&hooks));

    let mut cfg = FakeModelConfig {
        model_id,
        drop_word_index: 1,
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_open: true,
            open_error: SirenStatus::HardwareFailed,
            ..Default::default()
        },
    );
    cfg.route_behaviors.insert(
        Route::Gpu,
        FakeRouteBehavior {
            stall_at_step: 0,
            ..Default::default()
        },
    );
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            fail_at_step: 0,
            fail_once: true,
            panic_at_step: 2,
            fail_on_resume_hw: true,
            ..Default::default()
        },
    );

    let dir = FakeModelDir::new(&cfg, "fault");
    let pkg = load_package(dir.path()).unwrap();

    // fail_open on NPU
    let npu_err = fake_family()
        .open(&pkg, &make_ctx(Route::Npu))
        .err()
        .expect("npu open should fail");
    assert_eq!(npu_err.status, SirenStatus::HardwareFailed);
    assert_eq!(hooks.open_count(Route::Npu), 1);

    // stall_at_step on GPU unblocks cleanly when abort_signal is triggered
    let gpu_ctx = make_ctx(Route::Gpu);
    let gpu_sig = Arc::clone(&gpu_ctx.abort_signal);
    let mut m_gpu = fake_family().open(&pkg, &gpu_ctx).unwrap();
    let mut gpu_sp = m_gpu
        .start(&make_sentence("one two"), &make_voice("v1"), 1.0)
        .unwrap();
    let handle = thread::spawn(move || {
        let mut sink = CollectSink::new();
        gpu_sp.next(&mut sink)
    });
    gpu_sig.trigger();
    let gpu_res = handle.join().unwrap();
    assert_eq!(gpu_res.unwrap_err().status, SirenStatus::Timeout);

    // fail_once, drop_word_index, panic_at_step, yield/resume hooks on CPU
    let mut m_cpu = fake_family().open(&pkg, &make_ctx(Route::Cpu)).unwrap();
    m_cpu.on_yield().expect("m_cpu on_yield");
    assert_eq!(hooks.yield_count.load(Ordering::Acquire), 1);
    assert!(hooks.hardware_yielded.load(Ordering::Acquire));
    assert_eq!(
        m_cpu.on_resume().unwrap_err().status,
        SirenStatus::HardwareFailed
    );

    let mut sp = m_cpu
        .start(&make_sentence("one two three"), &make_voice("v1"), 1.0)
        .unwrap();
    let mut sink = CollectSink::new();
    // Step 0 fails once.
    assert_eq!(
        sp.next(&mut sink).unwrap_err().status,
        SirenStatus::Internal
    );
    assert!(sink.samples.is_empty());
    // Step 0 succeeds on retry.
    assert_eq!(sp.next(&mut sink).unwrap().kind, StepKind::More);
    let after_word0 = sink.samples.len();
    // Step 1 is dropped (drop_word_index = 1), emitting no audio.
    assert_eq!(sp.next(&mut sink).unwrap().kind, StepKind::More);
    assert_eq!(sink.samples.len(), after_word0);
    // Step 2 panics.
    let panic_res = catch_unwind(AssertUnwindSafe(|| sp.next(&mut sink)));
    assert!(panic_res.is_err());
}
