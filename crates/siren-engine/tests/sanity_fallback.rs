// SPDX-License-Identifier: MIT

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use siren_core::error::SirenStatus;
use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteContext, Sentence, Speech,
    Step, Voice,
};
use siren_core::package::Package;
use siren_core::{SirenError, SirenResult};
use siren_engine::engine::{Engine, EngineConfig, SpeakRequest};
use siren_engine::registry::register_test_family;
use siren_engine::sanity::{MIN_SILENCE_SAMPLES, PcmSanityFailure, check_pcm_sanity};

const SAMPLE_RATE: i32 = 24_000;
const CHUNK_LEN: usize = 2_400;
const SPEED_TEST_TEXT: &str = "probe text";

#[derive(Debug, Clone, Copy)]
enum FaultMode {
    None,
    ClippedNoise,
    DeadSilence,
    SilenceSamples(usize),
    RailLock,
    ExplodedRms,
}

#[derive(Debug, Clone)]
struct RoutePlan {
    probe_fault: FaultMode,
    /// Map `(segment_index, step_index)` -> fault injected on that step.
    step_faults: HashMap<(i32, usize), FaultMode>,
    /// Distinguishable amplitude/frequency tag so tests verify which route produced each chunk.
    freq_hz: f64,
    amp: f64,
}

impl Default for RoutePlan {
    fn default() -> Self {
        Self {
            probe_fault: FaultMode::None,
            step_faults: HashMap::new(),
            freq_hz: 220.0,
            amp: 8_000.0,
        }
    }
}

fn clean_tone(freq_hz: f64, amp: f64, step_tag: usize, len: usize) -> Vec<i16> {
    let f = freq_hz + (step_tag as f64) * 35.0;
    (0..len)
        .map(|i| (amp * (TAU * f * (i as f64) / (SAMPLE_RATE as f64)).sin()).round() as i16)
        .collect()
}

fn fault_samples(mode: FaultMode, len: usize) -> Vec<i16> {
    match mode {
        FaultMode::None => unreachable!(),
        FaultMode::ClippedNoise => {
            // Matches Session 2 profile: ~84% clipped, RMS ~0.95.
            let mut x: u64 = 0xDEAD_BEEF_CAFE_BABE;
            (0..len)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    if (i % 25) < 21 {
                        if (x & 1) == 0 { 32_767 } else { i16::MIN }
                    } else {
                        ((x % 40_000) as i32 - 20_000) as i16
                    }
                })
                .collect()
        }
        FaultMode::DeadSilence => vec![0i16; len.max(MIN_SILENCE_SAMPLES)],
        FaultMode::SilenceSamples(n) => vec![0i16; n],
        FaultMode::RailLock => {
            let mut v = vec![1_000i16; len];
            let start = len / 4;
            let end = (start + 64).min(len);
            v[start..end].fill(i16::MIN);
            v
        }
        FaultMode::ExplodedRms => vec![25_000i16; len],
    }
}

struct SanityTestFamily {
    id: &'static str,
    routes: Vec<Route>,
    plans: Mutex<HashMap<Route, RoutePlan>>,
    steps_per_sentence: usize,
    sample_rate: i32,
}

impl SanityTestFamily {
    fn new(id: &'static str, routes: Vec<Route>, steps_per_sentence: usize) -> Arc<Self> {
        Self::with_sample_rate(id, routes, steps_per_sentence, SAMPLE_RATE)
    }

    fn with_sample_rate(
        id: &'static str,
        routes: Vec<Route>,
        steps_per_sentence: usize,
        sample_rate: i32,
    ) -> Arc<Self> {
        Arc::new(Self {
            id,
            routes,
            plans: Mutex::new(HashMap::new()),
            steps_per_sentence,
            sample_rate,
        })
    }

    fn set_plan(&self, route: Route, plan: RoutePlan) {
        self.plans.lock().unwrap().insert(route, plan);
    }
}

impl Family for SanityTestFamily {
    fn id(&self) -> &'static str {
        self.id
    }

    fn check(&self, _package: &Package) -> SirenResult<()> {
        Ok(())
    }

    fn routes(&self, _package: &Package, _phone: &Phone) -> Vec<Route> {
        self.routes.clone()
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        let plan = self
            .plans
            .lock()
            .unwrap()
            .get(&ctx.route)
            .cloned()
            .unwrap_or_default();
        Ok(Box::new(SanityTestModel {
            info: ModelInfo {
                id: package.id.clone(),
                name: package.name.clone(),
                family: package.family.clone(),
                license: package.license.clone(),
                sample_rate: self.sample_rate,
                min_speed: 0.5,
                max_speed: 2.0,
                default_voice: "v1".to_string(),
                memory_bytes: 0,
                voices: vec![Voice {
                    id: "v1".to_string(),
                    name: "Voice 1".to_string(),
                    language: "en".to_string(),
                }],
            },
            plan,
            steps_per_sentence: self.steps_per_sentence,
        }))
    }
}

struct SanityTestModel {
    info: ModelInfo,
    plan: RoutePlan,
    steps_per_sentence: usize,
}

impl Model for SanityTestModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn speed_test_text(&self) -> &str {
        SPEED_TEST_TEXT
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        let is_probe = sentence.text == SPEED_TEST_TEXT;
        let total_steps = if is_probe { 1 } else { self.steps_per_sentence };
        Ok(Box::new(SanityTestSpeech {
            family_id: self.info.family.clone(),
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            is_probe,
            plan: self.plan.clone(),
            next_step: 0,
            total_steps,
            samples_delivered: 0,
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        let next_step = progress
            .state
            .as_ref()
            .and_then(|s| s.downcast_ref::<usize>())
            .copied()
            .ok_or_else(|| SirenError::internal("missing test progress state"))?;
        Ok(Box::new(SanityTestSpeech {
            family_id: self.info.family.clone(),
            sentence: progress.sentence.clone(),
            voice: progress.voice.clone(),
            speed: progress.speed,
            is_probe: false,
            plan: self.plan.clone(),
            next_step,
            total_steps: self.steps_per_sentence,
            samples_delivered: progress.samples_delivered,
        }))
    }
}

struct SanityTestSpeech {
    family_id: String,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    is_probe: bool,
    plan: RoutePlan,
    next_step: usize,
    total_steps: usize,
    samples_delivered: i64,
}

impl Speech for SanityTestSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        let step_idx = self.next_step;
        let fault = if self.is_probe {
            self.plan.probe_fault
        } else {
            self.plan
                .step_faults
                .get(&(self.sentence.segment, step_idx))
                .copied()
                .unwrap_or(FaultMode::None)
        };
        let pcm = match fault {
            FaultMode::None => {
                let len = if self.is_probe {
                    MIN_SILENCE_SAMPLES
                } else {
                    CHUNK_LEN
                };
                clean_tone(
                    self.plan.freq_hz,
                    self.plan.amp,
                    (self.sentence.segment.max(0) as usize) * 10 + step_idx,
                    len,
                )
            }
            other => fault_samples(other, CHUNK_LEN),
        };
        sink.emit(&pcm);
        self.samples_delivered += pcm.len() as i64;
        self.next_step += 1;
        if self.next_step >= self.total_steps {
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
            state: Some(Arc::new(self.next_step)),
        }
    }
}

struct TempPkgDir(PathBuf);

impl TempPkgDir {
    fn new(family_id: &str) -> Self {
        static CTR: AtomicU64 = AtomicU64::new(0);
        let id = CTR.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let path = std::env::temp_dir().join(format!(
            "siren-sanity-{family_id}-{}-{id}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": "{family_id}-model",
  "family": "{family_id}",
  "name": "Sanity Test Model",
  "license": "MIT",
  "languages": ["en"],
  "default_voice": "v1",
  "files": {{}},
  "voices": [{{"id": "v1", "name": "Voice 1", "language": "en"}}]
}}"#
        );
        fs::write(path.join("siren.json"), manifest).unwrap();
        Self(path)
    }
}

impl Drop for TempPkgDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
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

fn make_cfg(dir: &TempPkgDir, route: Route) -> EngineConfig {
    EngineConfig {
        model_dir: dir.0.clone(),
        route,
        phone_override: Some(full_phone()),
        npu_call_timeout: Duration::from_secs(2),
        max_realtime_factor: 10.0,
        ..Default::default()
    }
}

#[test]
fn case_a_load_time_probe_falls_back_to_cpu() {
    for (family_id, probe_fault) in [
        ("san-probe-clip", FaultMode::ClippedNoise),
        ("san-probe-dead", FaultMode::DeadSilence),
    ] {
        let fam = SanityTestFamily::new(family_id, vec![Route::Gpu, Route::Cpu], 1);
        fam.set_plan(
            Route::Gpu,
            RoutePlan {
                probe_fault,
                freq_hz: 330.0,
                amp: 8_000.0,
                ..Default::default()
            },
        );
        fam.set_plan(
            Route::Cpu,
            RoutePlan {
                freq_hz: 440.0,
                amp: 7_000.0,
                ..Default::default()
            },
        );
        let _reg = register_test_family(fam);
        let dir = TempPkgDir::new(family_id);

        let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("load should fall back");
        assert_eq!(loaded.engine.active_route(), Route::Cpu, "{family_id}");
        assert!(
            loaded.detail.contains("sanity check"),
            "{family_id}: detail={}",
            loaded.detail
        );

        let mut pcm = Vec::new();
        let (st, res) = loaded.engine.speak(&SpeakRequest::new("Hello.", 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok);
        assert_eq!(res.route, Route::Cpu);
        assert_eq!(pcm, clean_tone(440.0, 7_000.0, 0, CHUNK_LEN));
    }
}

#[test]
fn case_b_sentence_zero_failure_emits_zero_corrupt_samples() {
    let cases = [
        ("san-b-clip", FaultMode::ClippedNoise),
        ("san-b-dead", FaultMode::DeadSilence),
        ("san-b-lock", FaultMode::RailLock),
        ("san-b-rms", FaultMode::ExplodedRms),
    ];
    for (family_id, fault) in cases {
        let fam = SanityTestFamily::new(family_id, vec![Route::Npu, Route::Cpu], 1);
        let mut npu_plan = RoutePlan {
            freq_hz: 330.0,
            amp: 8_000.0,
            ..Default::default()
        };
        npu_plan.step_faults.insert((0, 0), fault);
        fam.set_plan(Route::Npu, npu_plan);
        fam.set_plan(
            Route::Cpu,
            RoutePlan {
                freq_hz: 440.0,
                amp: 7_000.0,
                ..Default::default()
            },
        );
        let _reg = register_test_family(fam);
        let dir = TempPkgDir::new(family_id);

        let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("load");
        assert_eq!(loaded.engine.active_route(), Route::Npu, "{family_id}");

        let mut pcm = Vec::new();
        let (st, res) = loaded.engine.speak(&SpeakRequest::new("Hello.", 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
        assert_eq!(st, SirenStatus::Ok, "{family_id}");
        assert!(res.fallbacks >= 1, "{family_id}");
        assert_eq!(res.route, Route::Cpu, "{family_id}");
        assert_eq!(loaded.engine.active_route(), Route::Cpu, "{family_id}");
        assert_eq!(pcm, clean_tone(440.0, 7_000.0, 0, CHUNK_LEN), "{family_id}");
    }
}

#[test]
fn case_c1_midway_fallback_on_second_sentence() {
    let family_id = "san-c1-sent1";
    let fam = SanityTestFamily::new(family_id, vec![Route::Npu, Route::Cpu], 1);
    let mut npu_plan = RoutePlan {
        freq_hz: 300.0,
        amp: 8_000.0,
        ..Default::default()
    };
    npu_plan.step_faults.insert((1, 0), FaultMode::ClippedNoise);
    fam.set_plan(Route::Npu, npu_plan);
    fam.set_plan(
        Route::Cpu,
        RoutePlan {
            freq_hz: 500.0,
            amp: 7_000.0,
            ..Default::default()
        },
    );
    let _reg = register_test_family(fam);
    let dir = TempPkgDir::new(family_id);

    let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("load");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    let mut pcm = Vec::new();
    let (st, res) = loaded.engine.speak(
        &SpeakRequest::new("First sentence. Second sentence.", 1),
        |c| {
            pcm.extend_from_slice(c.samples);
            1
        },
    );
    assert_eq!(st, SirenStatus::Ok);
    assert!(res.fallbacks >= 1);
    assert_eq!(res.route, Route::Cpu);

    let mut expected = clean_tone(300.0, 8_000.0, 0, CHUNK_LEN);
    expected.extend(clean_tone(500.0, 7_000.0, 10, CHUNK_LEN));
    assert_eq!(pcm, expected);
}

#[test]
fn case_c2_midway_fallback_on_second_chunk_resumes_from_progress() {
    let family_id = "san-c2-chunk1";
    let fam = SanityTestFamily::new(family_id, vec![Route::Npu, Route::Cpu], 2);
    let mut npu_plan = RoutePlan {
        freq_hz: 300.0,
        amp: 8_000.0,
        ..Default::default()
    };
    npu_plan.step_faults.insert((0, 1), FaultMode::ClippedNoise);
    fam.set_plan(Route::Npu, npu_plan);
    fam.set_plan(
        Route::Cpu,
        RoutePlan {
            freq_hz: 500.0,
            amp: 7_000.0,
            ..Default::default()
        },
    );
    let _reg = register_test_family(fam);
    let dir = TempPkgDir::new(family_id);

    let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("load");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    let mut pcm = Vec::new();
    let (st, res) = loaded
        .engine
        .speak(&SpeakRequest::new("One sentence.", 1), |c| {
            pcm.extend_from_slice(c.samples);
            1
        });
    assert_eq!(st, SirenStatus::Ok);
    assert!(res.fallbacks >= 1);
    assert_eq!(res.route, Route::Cpu);

    let mut expected = clean_tone(300.0, 8_000.0, 0, CHUNK_LEN);
    expected.extend(clean_tone(500.0, 7_000.0, 1, CHUNK_LEN));
    assert_eq!(pcm, expected);
}

#[test]
fn case_d_forced_npu_returns_backend_error_and_emits_zero_corrupt_samples() {
    let family_id = "san-d-forced";
    let fam = SanityTestFamily::new(family_id, vec![Route::Npu, Route::Cpu], 1);
    let mut npu_plan = RoutePlan::default();
    npu_plan.step_faults.insert((0, 0), FaultMode::ClippedNoise);
    fam.set_plan(Route::Npu, npu_plan);
    let _reg = register_test_family(fam);
    let dir = TempPkgDir::new(family_id);

    let loaded = Engine::load(make_cfg(&dir, Route::Npu)).expect("load");
    let mut emitted = 0usize;
    let (st, res) = loaded.engine.speak(&SpeakRequest::new("Hello.", 1), |c| {
        emitted += c.samples.len();
        1
    });
    assert_eq!(st, SirenStatus::HardwareFailed);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(emitted, 0);
}

#[test]
fn case_e_session2_noise_rejected_clean_accepted_and_cpu_passthrough() {
    // Session 2 noise profile (~84% clipped, RMS ~0.95).
    let noise = fault_samples(FaultMode::ClippedNoise, 24_000);
    match check_pcm_sanity(&noise, true) {
        Err(PcmSanityFailure::HeavyClipping { clipped_frac, .. }) => {
            assert!(clipped_frac > 0.80, "clipped_frac={clipped_frac}");
        }
        Err(PcmSanityFailure::SustainedRailLock { .. }) => {}
        other => panic!("expected clipping/rail-lock rejection, got {other:?}"),
    }

    // Clean speech-like signal (peak 0.43, rms ~0.05).
    let mut speech = Vec::with_capacity(24_000);
    for i in 0..24_000usize {
        let t = i as f64 / 24_000.0;
        let pulse = (t * 4.0).fract();
        let env = if pulse < 0.06 {
            pulse / 0.06
        } else if pulse < 0.14 {
            1.0 - (pulse - 0.06) / 0.08
        } else {
            0.05
        };
        let s = (0.43 * env * (TAU * 165.0 * t).sin() * 32_767.0).round() as i16;
        speech.push(s);
    }
    let stats = check_pcm_sanity(&speech, true).expect("clean speech accepted");
    assert_eq!(stats.clipped_count, 0);
    assert!(stats.rms_norm > 0.04 && stats.rms_norm < 0.15);

    // CPU route stays trusted pass-through (even if probe/output is clipped).
    let family_id = "san-e-cpu-pass";
    let fam = SanityTestFamily::new(family_id, vec![Route::Cpu], 1);
    let mut cpu_plan = RoutePlan {
        probe_fault: FaultMode::ClippedNoise,
        ..Default::default()
    };
    cpu_plan.step_faults.insert((0, 0), FaultMode::ClippedNoise);
    fam.set_plan(Route::Cpu, cpu_plan);
    let _reg = register_test_family(fam);
    let dir = TempPkgDir::new(family_id);

    let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("cpu route stays trusted");
    assert_eq!(loaded.engine.active_route(), Route::Cpu);
    let mut pcm = Vec::new();
    let (st, res) = loaded.engine.speak(&SpeakRequest::new("Hello.", 1), |c| {
        pcm.extend_from_slice(c.samples);
        1
    });
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(res.fallbacks, 0);
    assert_eq!(pcm, fault_samples(FaultMode::ClippedNoise, CHUNK_LEN));
}

#[test]
fn case_f_sanity_uses_model_sample_rate_32khz() {
    // At 32 kHz, 4800 silent samples is 150 ms (< 200 ms threshold) so it must not false-alarm,
    // while 6400 silent samples is 200 ms and must trigger DeadOutput fallback to CPU.
    let family_id = "san-f-32khz";
    let fam =
        SanityTestFamily::with_sample_rate(family_id, vec![Route::Npu, Route::Cpu], 1, 32_000);
    let mut npu_plan = RoutePlan::default();
    npu_plan
        .step_faults
        .insert((0, 0), FaultMode::SilenceSamples(4_800));
    npu_plan
        .step_faults
        .insert((1, 0), FaultMode::SilenceSamples(6_400));
    fam.set_plan(Route::Npu, npu_plan);
    let mut cpu_plan = RoutePlan {
        freq_hz: 440.0,
        ..Default::default()
    };
    cpu_plan.step_faults.clear();
    fam.set_plan(Route::Cpu, cpu_plan);
    let _reg = register_test_family(fam);
    let dir = TempPkgDir::new(family_id);

    let loaded = Engine::load(make_cfg(&dir, Route::Auto)).expect("load 32kHz model");
    assert_eq!(loaded.engine.active_route(), Route::Npu);

    let mut seg_routes = Vec::new();
    let (st, res) = loaded.engine.speak(
        &SpeakRequest::new("First sentence. Second sentence.", 1),
        |c| {
            seg_routes.push((c.segment, c.sample_rate, c.samples.len()));
            1
        },
    );
    assert_eq!(st, SirenStatus::Ok);
    assert_eq!(
        res.fallbacks, 1,
        "expected fallback only on 200 ms (6400-sample) dead segment"
    );
    assert_eq!(loaded.engine.active_route(), Route::Cpu);
    assert_eq!(seg_routes.len(), 2);
    assert_eq!(seg_routes[0], (0, 32_000, 4_800));
    assert_eq!(seg_routes[1], (1, 32_000, CHUNK_LEN));
}
