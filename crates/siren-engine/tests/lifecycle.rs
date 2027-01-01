// SPDX-License-Identifier: MIT

//! Lifecycle, concurrency, speech-during-unload, and resource-leak tests for `siren-engine`.

use std::fs;
#[cfg(all(feature = "kokoro", feature = "phonon"))]
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::SirenStatus;
use siren_core::error::{SirenError, SirenResult};
use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteContext, Sentence, Speech,
    Step, Voice,
};
use siren_core::package::Package;
use siren_core::sha256::sha256_hex;
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
use siren_engine::fake_family::{
    FakeModelConfig, FakeModelDir, FakeRouteBehavior, expected_fake_audio, make_unique_model_id,
};
use siren_engine::registry::register_test_family;

#[cfg(all(feature = "kokoro", feature = "phonon"))]
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[cfg(all(feature = "kokoro", feature = "phonon"))]
fn find_local_model_dir(subdir: &str) -> Option<PathBuf> {
    let root = repo_root();
    [
        root.join(".local/scratch").join(subdir),
        root.join("../../scratch").join(subdir),
    ]
    .into_iter()
    .find(|p| p.join("siren.json").is_file())
}

fn full_phone() -> Phone {
    Phone {
        has_cpu: true,
        has_gpu: true,
        has_npu: true,
        npu_arch: 75,
    }
}

static ALT_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = ALT_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "siren-lifecycle-{}-{}-{tag}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_alt_model_dir(family_id: &str, model_id: &str, tag: &str) -> TempDir {
    let tmp = TempDir::new(tag);
    let payload = b"alt-family-weights";
    fs::write(tmp.0.join("weights.bin"), payload).expect("write weights.bin");
    let sha = sha256_hex(payload);
    let manifest = format!(
        r#"{{
  "format": 1,
  "id": "{model_id}",
  "family": "{family_id}",
  "name": "Lifecycle Alt Family",
  "license": "MIT",
  "languages": ["en-US"],
  "default_voice": "alt_v1",
  "files": {{
    "weights": {{ "path": "weights.bin", "size": {}, "sha256": "{sha}" }}
  }},
  "voices": [
    {{ "id": "alt_v1", "name": "Alt One", "language": "en-US" }}
  ]
}}"#,
        payload.len()
    );
    fs::write(tmp.0.join("siren.json"), manifest).expect("write siren.json");
    tmp
}

/// Secondary test family owning dedicated background worker threads that must be
/// cleanly joined when `Model` is dropped on `Engine::shutdown()`.
struct AltFamily {
    id: &'static str,
    live_models: Arc<AtomicUsize>,
    live_speeches: Arc<AtomicUsize>,
}

struct AltModel {
    info: ModelInfo,
    stop: Arc<(Mutex<bool>, Condvar)>,
    workers: Vec<thread::JoinHandle<()>>,
    live_models: Arc<AtomicUsize>,
    live_speeches: Arc<AtomicUsize>,
}

impl Drop for AltModel {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.stop;
            let mut stopped = mu.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        self.live_models.fetch_sub(1, Ordering::AcqRel);
    }
}

struct AltSpeech {
    family_id: String,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    step: usize,
    total_steps: usize,
    samples_delivered: i64,
    live_speeches: Arc<AtomicUsize>,
}

impl Drop for AltSpeech {
    fn drop(&mut self) {
        self.live_speeches.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Speech for AltSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        let mut pcm = Vec::with_capacity(640);
        for i in 0..640usize {
            let val = ((self.step * 640 + i) as f32 * 0.05).sin() * 6000.0;
            pcm.push(val as i16);
        }
        sink.emit(&pcm);
        self.samples_delivered += pcm.len() as i64;
        self.step += 1;
        if self.step >= self.total_steps {
            Ok(Step::done(0))
        } else {
            Ok(Step::more(0))
        }
    }

    fn progress(&self) -> Progress {
        Progress {
            family_id: self.family_id.clone(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.samples_delivered,
            state: Some(Arc::new(self.step)),
        }
    }
}

impl Model for AltModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        self.live_speeches.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(AltSpeech {
            family_id: self.info.family.clone(),
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            step: 0,
            total_steps: 3,
            samples_delivered: 0,
            live_speeches: Arc::clone(&self.live_speeches),
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        let step = progress.state_as::<usize>().copied().unwrap_or(0);
        self.live_speeches.fetch_add(1, Ordering::AcqRel);
        Ok(Box::new(AltSpeech {
            family_id: self.info.family.clone(),
            sentence: progress.sentence.clone(),
            voice: progress.voice.clone(),
            speed: progress.speed,
            step,
            total_steps: 3,
            samples_delivered: progress.samples_delivered,
            live_speeches: Arc::clone(&self.live_speeches),
        }))
    }
}

impl Family for AltFamily {
    fn id(&self) -> &'static str {
        self.id
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        if package.find_file("weights").is_none() {
            return Err(SirenError::model_invalid("alt family missing weights"));
        }
        Ok(())
    }

    fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
        if phone.has_cpu {
            vec![Route::Cpu]
        } else {
            Vec::new()
        }
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        if ctx.route != Route::Cpu {
            return Err(SirenError::hardware_failed("alt family supports cpu only"));
        }
        let n_workers = (ctx.threads.clamp(1, 8) as usize).saturating_sub(1);
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let mut workers = Vec::with_capacity(n_workers);
        for i in 0..n_workers {
            let stop_c = Arc::clone(&stop);
            let h = thread::Builder::new()
                .name(format!("alt-pool-{i}"))
                .spawn(move || {
                    let (mu, cv) = &*stop_c;
                    let mut stopped = mu.lock().unwrap_or_else(|e| e.into_inner());
                    while !*stopped {
                        stopped = cv.wait(stopped).unwrap_or_else(|e| e.into_inner());
                    }
                })
                .map_err(|_| SirenError::internal("failed to spawn alt worker"))?;
            workers.push(h);
        }
        self.live_models.fetch_add(1, Ordering::AcqRel);
        let info = ModelInfo {
            id: package.id.clone(),
            name: package.name.clone(),
            family: package.family.clone(),
            license: package.license.clone(),
            sample_rate: 32_000,
            min_speed: 1.0,
            max_speed: 1.0,
            default_voice: package.default_voice.clone(),
            memory_bytes: 0,
            voices: package
                .voices
                .iter()
                .map(|v| Voice {
                    id: v.id.clone(),
                    name: v.name.clone(),
                    language: v.language.clone(),
                })
                .collect(),
        };
        Ok(Box::new(AltModel {
            info,
            stop,
            workers,
            live_models: Arc::clone(&self.live_models),
            live_speeches: Arc::clone(&self.live_speeches),
        }))
    }
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
struct ProcResources {
    threads: usize,
    fds: usize,
    rss_kb: u64,
}

#[cfg(target_os = "linux")]
fn read_proc_resources() -> ProcResources {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let mut threads = 0usize;
    let mut rss_kb = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:")
            && let Some(num) = rest.split_whitespace().next()
        {
            threads = num.parse().expect("parse Threads");
        } else if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(num) = rest.split_whitespace().next()
        {
            rss_kb = num.parse().expect("parse VmRSS");
        }
    }
    let fds = fs::read_dir("/proc/self/fd")
        .expect("read /proc/self/fd")
        .count();
    ProcResources {
        threads,
        fds,
        rss_kb,
    }
}

#[cfg(all(target_os = "linux", feature = "kokoro", feature = "phonon"))]
fn count_mapped_model_files() -> usize {
    let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    maps.lines()
        .filter(|line| line.ends_with(".gguf") || line.ends_with(".safetensors"))
        .count()
}

#[cfg(target_os = "linux")]
fn wait_for_resources_settle(expected_threads: usize, expected_fds: usize) -> ProcResources {
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        let cur = read_proc_resources();
        if cur.threads <= expected_threads && cur.fds <= expected_fds {
            return cur;
        }
        if Instant::now() >= deadline {
            return cur;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn lifecycle_single_unload_and_idempotent_shutdown() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-single"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "lifecycle_single");
    let loaded = Engine::load(EngineConfig {
        model_dir: dir.path().to_path_buf(),
        route: Route::Cpu,
        threads: 2,
        ..Default::default()
    })
    .expect("load fake engine");

    let text = "First sentence. Second sentence.";
    let mut pcm = Vec::new();
    let (st, res) = loaded.engine.speak(&SpeakRequest::new(text, 1), |chunk| {
        pcm.extend_from_slice(chunk.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.text_done, text.len());
    assert_eq!(
        pcm,
        expected_fake_audio(text, "v1", 1.0, cfg.sample_rate, cfg.samples_per_word)
    );

    // Explicit shutdown is idempotent; subsequent speak returns Cancelled.
    loaded.engine.shutdown();
    loaded.engine.shutdown();

    let (st_after, res_after) = loaded.engine.speak(&SpeakRequest::new(text, 2), |_| 1);
    assert_eq!(st_after, SirenStatus::Cancelled);
    assert_eq!(res_after.samples, 0);
    drop(loaded.engine);
}

#[test]
fn lifecycle_two_engines_simultaneously_independent() {
    let mut cfg_a = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-dual-a"),
        sample_rate: 16_000,
        samples_per_word: 600,
        ..Default::default()
    };
    cfg_a.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 20,
            ..Default::default()
        },
    );
    let cfg_b = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-dual-b"),
        sample_rate: 32_000,
        samples_per_word: 800,
        ..Default::default()
    };

    let dir_a = FakeModelDir::new(&cfg_a, "lifecycle_dual_a");
    let dir_b = FakeModelDir::new(&cfg_b, "lifecycle_dual_b");

    let eng_a = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir_a.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load engine A")
        .engine,
    );
    let eng_b = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir_b.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load engine B")
        .engine,
    );

    assert_eq!(eng_a.model_info().sample_rate, 16_000);
    assert_eq!(eng_b.model_info().sample_rate, 32_000);

    // Speak concurrently on both engines; cancel A while B finishes cleanly.
    let a_started = Arc::new(AtomicBool::new(false));
    let a_started_t = Arc::clone(&a_started);
    let eng_a_t = Arc::clone(&eng_a);
    let eng_b_t = Arc::clone(&eng_b);

    let text_a = "one two three four five six seven eight nine ten";
    let text_b = "alpha beta gamma delta. epsilon zeta.";

    let th_a = thread::spawn(move || {
        let mut chunks = 0usize;
        let (st, res) = eng_a_t.speak(&SpeakRequest::new(text_a, 10), |chunk| {
            assert_eq!(chunk.sample_rate, 16_000);
            chunks += 1;
            a_started_t.store(true, Ordering::Release);
            1
        });
        (st, res, chunks)
    });

    let th_b = thread::spawn(move || {
        let mut pcm = Vec::new();
        let (st, res) = eng_b_t.speak(&SpeakRequest::new(text_b, 20), |chunk| {
            assert_eq!(chunk.sample_rate, 32_000);
            pcm.extend_from_slice(chunk.samples);
            1
        });
        (st, res, pcm)
    });

    let deadline = Instant::now() + Duration::from_secs(2);
    while !a_started.load(Ordering::Acquire) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    eng_a.cancel(10);

    let (st_a, _res_a, chunks_a) = th_a.join().expect("join A");
    let (st_b, res_b, pcm_b) = th_b.join().expect("join B");

    assert_eq!(st_a, SirenStatus::Cancelled);
    assert!(chunks_a >= 1);
    assert_eq!(st_b, SirenStatus::Ok);
    assert_eq!(res_b.text_done, text_b.len());
    assert_eq!(
        pcm_b,
        expected_fake_audio(text_b, "v1", 1.0, cfg_b.sample_rate, cfg_b.samples_per_word)
    );

    // Unloading engine A must not affect engine B.
    eng_a.shutdown();
    drop(eng_a);

    let (st_b2, res_b2) = eng_b.speak(&SpeakRequest::new("Still alive.", 21), |_| 1);
    assert_eq!(st_b2, SirenStatus::Ok);
    assert!(res_b2.samples > 0);

    eng_b.shutdown();
}

#[test]
fn lifecycle_two_distinct_families_in_turn_and_concurrent() {
    let live_models = Arc::new(AtomicUsize::new(0));
    let live_speeches = Arc::new(AtomicUsize::new(0));
    let alt_id = "lifecycle-alt-family";
    let _reg = register_test_family(Arc::new(AltFamily {
        id: alt_id,
        live_models: Arc::clone(&live_models),
        live_speeches: Arc::clone(&live_speeches),
    }));

    let fake_cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-turn-fake"),
        ..Default::default()
    };
    let fake_dir = FakeModelDir::new(&fake_cfg, "lifecycle_turn_fake");
    let alt_dir = write_alt_model_dir(alt_id, "lifecycle-turn-alt", "turn_alt");

    // Alternate between the two families across multiple rounds.
    for round in 0..5 {
        let eng_fake = Engine::load(EngineConfig {
            model_dir: fake_dir.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load fake");
        let (st, res) = eng_fake
            .engine
            .speak(&SpeakRequest::new("Fake family round.", round + 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        eng_fake.engine.shutdown();

        let eng_alt = Engine::load(EngineConfig {
            model_dir: alt_dir.0.clone(),
            route: Route::Cpu,
            threads: 3,
            ..Default::default()
        })
        .expect("load alt");
        assert_eq!(live_models.load(Ordering::Acquire), 1);
        let (st, res) =
            eng_alt
                .engine
                .speak(&SpeakRequest::new("Alt family round.", round + 1), |c| {
                    assert_eq!(c.sample_rate, 32_000);
                    1
                });
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        eng_alt.engine.shutdown();
        assert_eq!(live_models.load(Ordering::Acquire), 0);
        assert_eq!(live_speeches.load(Ordering::Acquire), 0);
    }

    // Now hold both families simultaneously and speak concurrently.
    let eng_fake = Arc::new(
        Engine::load(EngineConfig {
            model_dir: fake_dir.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load fake concurrent")
        .engine,
    );
    let eng_alt = Arc::new(
        Engine::load(EngineConfig {
            model_dir: alt_dir.0.clone(),
            route: Route::Cpu,
            threads: 3,
            ..Default::default()
        })
        .expect("load alt concurrent")
        .engine,
    );
    assert_eq!(live_models.load(Ordering::Acquire), 1);

    let f_ref = Arc::clone(&eng_fake);
    let a_ref = Arc::clone(&eng_alt);
    let t1 = thread::spawn(move || {
        f_ref.speak(
            &SpeakRequest::new("Fake concurrent one. Fake two.", 1),
            |_| 1,
        )
    });
    let t2 = thread::spawn(move || {
        a_ref.speak(&SpeakRequest::new("Alt concurrent one. Alt two.", 1), |_| 1)
    });
    let (st1, res1) = t1.join().unwrap();
    let (st2, res2) = t2.join().unwrap();
    assert_eq!(st1, SirenStatus::Ok);
    assert_eq!(st2, SirenStatus::Ok);
    assert!(res1.samples > 0 && res2.samples > 0);

    eng_fake.shutdown();
    eng_alt.shutdown();
    assert_eq!(live_models.load(Ordering::Acquire), 0);
    assert_eq!(live_speeches.load(Ordering::Acquire), 0);
}

#[test]
fn lifecycle_repeated_load_and_unload_cycles() {
    let mut fb_cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-repeat-fb"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    fb_cfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_at_step: 1,
            ..Default::default()
        },
    );
    let fb_dir = FakeModelDir::new(&fb_cfg, "lifecycle_repeat_fb");
    let cpu_cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-repeat-cpu"),
        ..Default::default()
    };
    let cpu_dir = FakeModelDir::new(&cpu_cfg, "lifecycle_repeat_cpu");

    for i in 0..30i64 {
        let use_auto = i % 3 == 0;
        let loaded = Engine::load(EngineConfig {
            model_dir: if use_auto {
                fb_dir.path().to_path_buf()
            } else {
                cpu_dir.path().to_path_buf()
            },
            route: if use_auto { Route::Auto } else { Route::Cpu },
            threads: 2,
            phone_override: Some(full_phone()),
            ..Default::default()
        })
        .expect("repeated load");

        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new("Alpha beta gamma.", i + 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        if use_auto {
            assert_eq!(res.route, Route::Cpu);
            assert_eq!(res.fallbacks, 1);
        }
        // Alternate explicit shutdown vs Drop-driven shutdown.
        if i % 2 == 0 {
            loaded.engine.shutdown();
        }
        drop(loaded.engine);
    }
}

#[test]
fn lifecycle_speech_during_unload_mid_sentence() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-unload-mid"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 25,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&cfg, "lifecycle_unload_mid");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load")
        .engine,
    );

    let first_chunk_seen = Arc::new((Mutex::new(false), Condvar::new()));
    let shutdown_returned = Arc::new(AtomicBool::new(false));
    let on_result_done = Arc::new(AtomicBool::new(false));
    let chunk_after_shutdown = Arc::new(AtomicBool::new(false));

    let eng_speak = Arc::clone(&engine);
    let seen_t = Arc::clone(&first_chunk_seen);
    let shut_ret_t = Arc::clone(&shutdown_returned);
    let res_done_t = Arc::clone(&on_result_done);
    let chunk_after_t = Arc::clone(&chunk_after_shutdown);

    let speak_thread = thread::spawn(move || {
        let text = "one two three four five six seven eight nine ten eleven twelve. another long sentence here.";
        let mut out_samples = 0i64;
        let status = eng_speak.speak_into(
            &SpeakRequest::new(text, 77),
            |_chunk| {
                if shut_ret_t.load(Ordering::Acquire) {
                    chunk_after_t.store(true, Ordering::Release);
                }
                let (mu, cv) = &*seen_t;
                let mut seen = mu.lock().unwrap();
                if !*seen {
                    *seen = true;
                    cv.notify_all();
                }
                1
            },
            |res| {
                out_samples = res.samples;
                res_done_t.store(true, Ordering::Release);
            },
        );
        (status, out_samples)
    });

    {
        let (mu, cv) = &*first_chunk_seen;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard, "expected at least one audio chunk before unload");
    }

    let t0 = Instant::now();
    engine.shutdown();
    let shutdown_elapsed = t0.elapsed();
    // `shutdown()` must not return until `on_result` has completed.
    assert!(
        on_result_done.load(Ordering::Acquire),
        "shutdown returned before speak on_result completed"
    );
    shutdown_returned.store(true, Ordering::Release);

    let (status, samples) = speak_thread.join().expect("join speak");
    assert_eq!(status, SirenStatus::Cancelled);
    assert!(samples > 0);
    assert!(!chunk_after_shutdown.load(Ordering::Acquire));
    assert!(
        shutdown_elapsed < Duration::from_secs(2),
        "shutdown took too long: {shutdown_elapsed:?}"
    );
}

#[test]
fn lifecycle_speech_during_unload_while_yielded() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-unload-yielded"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 20,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&cfg, "lifecycle_unload_yielded");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load")
        .engine,
    );

    let first_chunk = Arc::new((Mutex::new(false), Condvar::new()));
    let fc_t = Arc::clone(&first_chunk);
    let eng_t = Arc::clone(&engine);

    let speak_thread = thread::spawn(move || {
        let text = "one two three four five six seven eight nine ten.";
        eng_t.speak(&SpeakRequest::new(text, 88), |_| {
            let (mu, cv) = &*fc_t;
            let mut g = mu.lock().unwrap();
            if !*g {
                *g = true;
                cv.notify_all();
            }
            1
        })
    });

    {
        let (mu, cv) = &*first_chunk;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard);
    }

    // Yield mid-speech so speak() parks in WaitForResume.
    assert_eq!(engine.yield_hardware(2_000), SirenStatus::Ok);

    // Unload while yielded must unblock speak() promptly and never deadlock.
    let t0 = Instant::now();
    engine.shutdown();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "shutdown while yielded took {:?}",
        t0.elapsed()
    );

    let (st, _res) = speak_thread.join().expect("join speak");
    assert_eq!(st, SirenStatus::Cancelled);
}

#[test]
fn lifecycle_speech_during_unload_inside_audio_callback() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-unload-in-cb"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "lifecycle_unload_in_cb");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path().to_path_buf(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load")
        .engine,
    );

    let in_cb = Arc::new((Mutex::new(false), Condvar::new()));
    let cb_finished = Arc::new(AtomicBool::new(false));
    let on_result_finished = Arc::new(AtomicBool::new(false));

    let in_cb_t = Arc::clone(&in_cb);
    let cb_fin_t = Arc::clone(&cb_finished);
    let res_fin_t = Arc::clone(&on_result_finished);
    let eng_t = Arc::clone(&engine);

    let speak_thread = thread::spawn(move || {
        eng_t.speak_into(
            &SpeakRequest::new("one two three four five six.", 99),
            |_| {
                let (mu, cv) = &*in_cb_t;
                let mut g = mu.lock().unwrap();
                if !*g {
                    *g = true;
                    cv.notify_all();
                    drop(g);
                    // Hold callback open while unload is initiated on another thread.
                    thread::sleep(Duration::from_millis(80));
                    cb_fin_t.store(true, Ordering::Release);
                }
                1
            },
            |_| {
                res_fin_t.store(true, Ordering::Release);
            },
        )
    });

    {
        let (mu, cv) = &*in_cb;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard);
    }

    engine.shutdown();
    assert!(
        cb_finished.load(Ordering::Acquire),
        "shutdown returned while on_audio callback was still executing"
    );
    assert!(
        on_result_finished.load(Ordering::Acquire),
        "shutdown returned before on_result finished"
    );

    let st = speak_thread.join().expect("join speak");
    assert_eq!(st, SirenStatus::Cancelled);
}

#[test]
fn lifecycle_speech_during_unload_with_cooperative_timeout_stall() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-unload-stall"),
        route_order: vec![Route::Npu],
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            stall_at_step: 1,
            call_timeout_ms: 80,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&cfg, "lifecycle_unload_stall");
    let engine = Arc::new(
        Engine::load(EngineConfig {
            model_dir: dir.path().to_path_buf(),
            route: Route::Npu,
            threads: 2,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(80),
            ..Default::default()
        })
        .expect("load stalled NPU fake")
        .engine,
    );

    let first_chunk = Arc::new((Mutex::new(false), Condvar::new()));
    let fc_t = Arc::clone(&first_chunk);
    let eng_t = Arc::clone(&engine);

    let speak_thread = thread::spawn(move || {
        eng_t.speak(&SpeakRequest::new("alpha beta gamma delta", 101), |_| {
            let (mu, cv) = &*fc_t;
            let mut g = mu.lock().unwrap();
            if !*g {
                *g = true;
                cv.notify_all();
            }
            1
        })
    });

    {
        let (mu, cv) = &*first_chunk;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard);
    }

    // Give step 1 a moment to enter the cooperative stall, then unload.
    thread::sleep(Duration::from_millis(15));
    let t0 = Instant::now();
    engine.shutdown();
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "shutdown with stalled timeout worker took {:?}",
        t0.elapsed()
    );

    let (st, _res) = speak_thread.join().expect("join speak");
    assert_eq!(st, SirenStatus::Cancelled);
}

#[cfg(all(feature = "kokoro", feature = "phonon"))]
#[test]
fn lifecycle_real_kokoro_and_phonon_in_turn_and_concurrent() {
    let Some(kokoro_dir) = find_local_model_dir("kokoro-model") else {
        eprintln!("SKIP: lifecycle_real_kokoro_and_phonon (kokoro-model not found)");
        return;
    };
    let Some(phonon_dir) = find_local_model_dir("phonon-model") else {
        eprintln!("SKIP: lifecycle_real_kokoro_and_phonon (phonon-model not found)");
        return;
    };

    // 1. Both families in turn: Kokoro -> Phonon -> Kokoro.
    for (dir, expected_family) in [
        (&kokoro_dir, "kokoro"),
        (&phonon_dir, "phonon"),
        (&kokoro_dir, "kokoro"),
    ] {
        let loaded = Engine::load(EngineConfig {
            model_dir: dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load real family");
        assert_eq!(loaded.engine.model_info().family, expected_family);
        let (st, res) = loaded.engine.speak(&SpeakRequest::new("Hello.", 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        loaded.engine.shutdown();
    }

    // 2. Two real engines (Kokoro + Phonon) open and speaking simultaneously.
    let kokoro = Arc::new(
        Engine::load(EngineConfig {
            model_dir: kokoro_dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load kokoro concurrent")
        .engine,
    );
    let phonon = Arc::new(
        Engine::load(EngineConfig {
            model_dir: phonon_dir.clone(),
            route: Route::Cpu,
            threads: 2,
            ..Default::default()
        })
        .expect("load phonon concurrent")
        .engine,
    );

    let k_ref = Arc::clone(&kokoro);
    let p_ref = Arc::clone(&phonon);
    let tk = thread::spawn(move || k_ref.speak(&SpeakRequest::new("Hello world.", 1), |_| 1));
    let tp = thread::spawn(move || p_ref.speak(&SpeakRequest::new("Hello world.", 1), |_| 1));
    let (stk, resk) = tk.join().expect("join kokoro");
    let (stp, resp) = tp.join().expect("join phonon");
    assert_eq!(stk, SirenStatus::Ok);
    assert_eq!(stp, SirenStatus::Ok);
    assert!(resk.samples > 0 && resp.samples > 0);

    // 3. Speech during unload on real Phonon (streaming multi-step sentence).
    let chunk_seen = Arc::new((Mutex::new(false), Condvar::new()));
    let seen_t = Arc::clone(&chunk_seen);
    let p_unload = Arc::clone(&phonon);
    let tp_unload = thread::spawn(move || {
        p_unload.speak(
            &SpeakRequest::new(
                "This is a longer sentence to ensure multiple streaming steps. And a second sentence follows.",
                2,
            ),
            |_| {
                let (mu, cv) = &*seen_t;
                let mut g = mu.lock().unwrap();
                if !*g {
                    *g = true;
                    cv.notify_all();
                }
                1
            },
        )
    });
    {
        let (mu, cv) = &*chunk_seen;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(15), |s| !*s)
            .unwrap();
        assert!(*guard, "expected first streaming chunk from Phonon");
    }
    phonon.shutdown();
    let (st_cancel, _) = tp_unload.join().expect("join phonon unload");
    assert_eq!(st_cancel, SirenStatus::Cancelled);

    kokoro.shutdown();
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_no_thread_fd_or_memory_leaks() {
    // Run the resource probe in an isolated single-threaded subprocess so
    // parallel cargo test threads never perturb /proc/self/{status,fd}.
    let exe = std::env::current_exe().expect("current_exe");
    // Pin glibc to a single arena and fixed 128 KiB mmap threshold so freed
    // model allocations return to the OS immediately instead of being retained
    // in per-thread arenas or dynamically widened brk heaps.
    let out = Command::new(&exe)
        .env("MALLOC_ARENA_MAX", "1")
        .env("MALLOC_MMAP_THRESHOLD_", "131072")
        .args([
            "--test-threads=1",
            "--exact",
            "lifecycle_leak_probe_subprocess",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .expect("spawn isolated lifecycle leak probe");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "isolated lifecycle leak probe failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn lifecycle_leak_probe_subprocess() {
    let live_models = Arc::new(AtomicUsize::new(0));
    let live_speeches = Arc::new(AtomicUsize::new(0));
    let alt_id = "lifecycle-leak-alt";
    let _reg = register_test_family(Arc::new(AltFamily {
        id: alt_id,
        live_models: Arc::clone(&live_models),
        live_speeches: Arc::clone(&live_speeches),
    }));

    let mut fake_cfg = FakeModelConfig {
        model_id: make_unique_model_id("lifecycle-leak-fake"),
        route_order: vec![Route::Npu, Route::Cpu],
        ..Default::default()
    };
    fake_cfg.route_behaviors.insert(
        Route::Npu,
        FakeRouteBehavior {
            fail_at_step: 1,
            ..Default::default()
        },
    );
    let fake_dir = FakeModelDir::new(&fake_cfg, "lifecycle_leak_fake");
    let alt_dir = write_alt_model_dir(alt_id, "lifecycle-leak-alt-m", "leak_alt");

    let run_synth_cycle = |iter: i64| {
        // Fake family with Auto NPU->CPU fallback.
        let loaded = Engine::load(EngineConfig {
            model_dir: fake_dir.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            phone_override: Some(full_phone()),
            ..Default::default()
        })
        .expect("load fake");
        let (st, res) = loaded
            .engine
            .speak(&SpeakRequest::new("One two three four.", iter + 1), |_| 1);
        assert_eq!(st, SirenStatus::Ok);
        assert!(res.samples > 0);
        loaded.engine.shutdown();

        // Alt family spawning real 4-thread pool inside Model + speech-during-unload.
        let eng_alt = Arc::new(
            Engine::load(EngineConfig {
                model_dir: alt_dir.0.clone(),
                route: Route::Cpu,
                threads: 4,
                ..Default::default()
            })
            .expect("load alt")
            .engine,
        );
        let (st2, res2) = eng_alt.speak(&SpeakRequest::new("Five six seven.", iter + 1), |_| 1);
        assert_eq!(st2, SirenStatus::Ok);
        assert!(res2.samples > 0);
        eng_alt.shutdown();
    };

    // Warm up allocator arenas before recording baseline.
    for i in 0..5 {
        run_synth_cycle(i);
    }
    let baseline = wait_for_resources_settle(1, usize::MAX);

    for i in 5..45 {
        run_synth_cycle(i);
    }
    let after_synth = wait_for_resources_settle(baseline.threads, baseline.fds);

    assert_eq!(
        live_models.load(Ordering::Acquire),
        0,
        "alt models leaked after 40 cycles"
    );
    assert_eq!(
        live_speeches.load(Ordering::Acquire),
        0,
        "alt speeches leaked after 40 cycles"
    );
    assert_eq!(
        after_synth.threads, baseline.threads,
        "thread leak across 40 synthetic load/unload cycles: baseline={baseline:?} after={after_synth:?}"
    );
    assert_eq!(
        after_synth.fds, baseline.fds,
        "fd leak across 40 synthetic load/unload cycles: baseline={baseline:?} after={after_synth:?}"
    );
    assert!(
        after_synth.rss_kb <= baseline.rss_kb + 8_192,
        "RSS grew unexpectedly across 40 synthetic cycles: baseline={baseline:?} after={after_synth:?}"
    );
    eprintln!(
        "[lifecycle] synthetic 40x: threads {}->{}, fds {}->{}, rss_kb {}->{}",
        baseline.threads,
        after_synth.threads,
        baseline.fds,
        after_synth.fds,
        baseline.rss_kb,
        after_synth.rss_kb
    );

    // Phase 1b: Cooperative timeout fallback on a long-lived engine must reap the
    // abandoned route worker once it exits (before shutdown) so thread count returns
    // to baseline + 1 active route worker.
    {
        let mut stall_cfg = FakeModelConfig {
            model_id: make_unique_model_id("lifecycle-reap-abandoned"),
            route_order: vec![Route::Npu, Route::Cpu],
            ..Default::default()
        };
        stall_cfg.route_behaviors.insert(
            Route::Npu,
            FakeRouteBehavior {
                stall_at_step: 1,
                call_timeout_ms: 40,
                ..Default::default()
            },
        );
        let stall_dir = FakeModelDir::new(&stall_cfg, "lifecycle_reap_abandoned");
        let loaded = Engine::load(EngineConfig {
            model_dir: stall_dir.path().to_path_buf(),
            route: Route::Auto,
            threads: 2,
            phone_override: Some(full_phone()),
            npu_call_timeout: Duration::from_millis(40),
            ..Default::default()
        })
        .expect("load stalled fallback engine");

        let (st1, res1) = loaded
            .engine
            .speak(&SpeakRequest::new("one two three four", 1), |_| 1);
        assert_eq!(st1, SirenStatus::Ok);
        assert_eq!(res1.route, Route::Cpu);
        assert_eq!(res1.fallbacks, 1);

        // Give cooperative abandoned thread a brief moment to exit, then run another speak()
        // so SpeakExitGuard reaps it while the engine is still alive.
        thread::sleep(Duration::from_millis(40));
        let (st2, _res2) = loaded
            .engine
            .speak(&SpeakRequest::new("five six", 2), |_| 1);
        assert_eq!(st2, SirenStatus::Ok);

        // Live engine holds 1 active route worker + 1 hardware event dispatcher thread.
        let live = wait_for_resources_settle(baseline.threads + 2, baseline.fds);
        assert_eq!(
            live.threads,
            baseline.threads + 2,
            "abandoned timeout worker was not reaped while engine remained open: base={baseline:?} live={live:?}"
        );

        loaded.engine.shutdown();
        let after_reap = wait_for_resources_settle(baseline.threads, baseline.fds);
        assert_eq!(after_reap.threads, baseline.threads);
        assert_eq!(after_reap.fds, baseline.fds);
    }

    // Phase 2: Real Kokoro & Phonon leak check when local models exist.
    #[cfg(all(feature = "kokoro", feature = "phonon"))]
    if let (Some(kokoro_dir), Some(phonon_dir)) = (
        find_local_model_dir("kokoro-model"),
        find_local_model_dir("phonon-model"),
    ) {
        let run_real_round = |round: i64| {
            for dir in [&kokoro_dir, &phonon_dir] {
                let loaded = Engine::load(EngineConfig {
                    model_dir: dir.clone(),
                    route: Route::Cpu,
                    threads: 2,
                    ..Default::default()
                })
                .expect("load real model");
                let (st, res) = loaded
                    .engine
                    .speak(&SpeakRequest::new("Hello.", round + 1), |_| 1);
                assert_eq!(st, SirenStatus::Ok);
                assert!(res.samples > 0);
                loaded.engine.shutdown();
            }
        };

        // Warm-up round (glibc/allocator peak arena established).
        run_real_round(0);
        let real_base = wait_for_resources_settle(baseline.threads, baseline.fds);

        // Repeat 2 full rounds alternating Kokoro <-> Phonon.
        run_real_round(1);
        run_real_round(2);
        let real_after = wait_for_resources_settle(real_base.threads, real_base.fds);

        assert_eq!(
            real_after.threads, real_base.threads,
            "thread leak across real Kokoro/Phonon cycles: base={real_base:?} after={real_after:?}"
        );
        assert_eq!(
            real_after.fds, real_base.fds,
            "fd leak across real Kokoro/Phonon cycles: base={real_base:?} after={real_after:?}"
        );
        assert_eq!(
            count_mapped_model_files(),
            0,
            "model .gguf/.safetensors mmap remained mapped after unload"
        );
        assert!(
            real_after.rss_kb <= real_base.rss_kb + 8_192,
            "RSS leak across real Kokoro/Phonon cycles: base={real_base:?} after={real_after:?}"
        );
        eprintln!(
            "[lifecycle] real kokoro+phonon 3x: threads {}->{}, fds {}->{}, rss_kb {}->{}",
            real_base.threads,
            real_after.threads,
            real_base.fds,
            real_after.fds,
            real_base.rss_kb,
            real_after.rss_kb
        );
    }
}
