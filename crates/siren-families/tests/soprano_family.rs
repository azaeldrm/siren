#![cfg(feature = "soprano")]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteAbortSignal, RouteContext,
    Sentence, StepKind, Voice,
};
use siren_core::{SirenError, SirenResult, SirenStatus};
use siren_families::soprano::{
    CpuSopranoRunner, SOPRANO_FIXED_SPEED, SOPRANO_SAMPLE_RATE, SopranoAssets, SopranoChunk,
    SopranoChunkSession, SopranoEngineModel, SopranoFamily, SopranoProgressState, SopranoRunner,
};

struct VecSink {
    pcm: Vec<i16>,
    calls: usize,
}

impl VecSink {
    fn new() -> Self {
        Self {
            pcm: Vec::new(),
            calls: 0,
        }
    }
}

impl AudioSink for VecSink {
    fn emit(&mut self, samples: &[i16]) {
        self.calls += 1;
        self.pcm.extend_from_slice(samples);
    }
}

fn mock_info() -> ModelInfo {
    ModelInfo {
        id: "soprano-mock".to_string(),
        name: "Soprano Mock".to_string(),
        family: "soprano".to_string(),
        license: "Apache-2.0".to_string(),
        sample_rate: SOPRANO_SAMPLE_RATE,
        min_speed: SOPRANO_FIXED_SPEED,
        max_speed: SOPRANO_FIXED_SPEED,
        default_voice: "default".to_string(),
        memory_bytes: 0,
        voices: vec![Voice {
            id: "default".to_string(),
            name: "Default".to_string(),
            language: "en".to_string(),
        }],
    }
}

fn default_voice() -> Voice {
    Voice {
        id: "default".to_string(),
        name: "Default".to_string(),
        language: "en".to_string(),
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

/// Deterministic mock runner where every LM step emits a deterministic token + hidden state,
/// and windowed Vocos emits audio after `first_window + 2` frames then every `window` frames.
struct MockSopranoRunner {
    d_model: usize,
    first_window: usize,
    window: usize,
    eos_after: usize,
    max_steps: usize,
    never_emit_before_eos: bool,
    abort: Arc<AtomicBool>,
    splits_built: Arc<AtomicUsize>,
    rebuild_calls: Arc<AtomicUsize>,
}

impl MockSopranoRunner {
    fn new(eos_after: usize, max_steps: usize) -> Self {
        Self {
            d_model: 4,
            first_window: 3,
            window: 4,
            eos_after,
            max_steps,
            never_emit_before_eos: false,
            abort: Arc::new(AtomicBool::new(false)),
            splits_built: Arc::new(AtomicUsize::new(0)),
            rebuild_calls: Arc::new(AtomicUsize::new(0)),
        }
    }
}

struct MockSopranoSession {
    d_model: usize,
    first_window: usize,
    window: usize,
    eos_after: usize,
    never_emit_before_eos: bool,
    seed: u32,
    step: usize,
    frames: Vec<f32>,
    emitted_steps: usize,
    first_done: bool,
}

impl MockSopranoSession {
    fn new(
        d_model: usize,
        first_window: usize,
        window: usize,
        eos_after: usize,
        never_emit_before_eos: bool,
        seed: u32,
    ) -> Self {
        Self {
            d_model,
            first_window,
            window,
            eos_after,
            never_emit_before_eos,
            seed,
            step: 0,
            frames: Vec::new(),
            emitted_steps: 0,
            first_done: false,
        }
    }

    fn emit_step_pcm(&self, step_idx: usize, out_pcm: &mut Vec<f32>) {
        // 8 deterministic samples per input step that depend on the current frame and its neighbor.
        let base = step_idx * self.d_model;
        let next = (step_idx + 1) * self.d_model;
        for k in 0..8 {
            let a = self.frames[base + (k % self.d_model)];
            let b = self.frames[next + (k % self.d_model)];
            out_pcm.push(((a * 0.6 + b * 0.4) * 0.25).clamp(-0.9, 0.9));
        }
    }
}

impl SopranoChunkSession for MockSopranoSession {
    fn step_lm(&mut self, h_out: &mut [f32]) -> SirenResult<Option<i32>> {
        if self.step >= self.eos_after {
            return Ok(None);
        }
        let s = self.step;
        for (i, dst) in h_out[..self.d_model].iter_mut().enumerate() {
            *dst = (((s * 7 + i * 3 + self.seed as usize) % 29) as f32 - 14.0) / 14.0;
        }
        self.step += 1;
        Ok(Some(100 + s as i32))
    }

    fn push_and_decode_ready(&mut self, h: &[f32], out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
        self.frames.extend_from_slice(&h[..self.d_model]);
        if self.never_emit_before_eos {
            return Ok(0);
        }
        let n_frames = self.frames.len() / self.d_model;
        let mut appended = 0usize;
        loop {
            let target = if self.first_done {
                self.window
            } else {
                self.first_window
            };
            let s = self.emitted_steps;
            let e = s + target;
            if n_frames <= e + 1 {
                break;
            }
            for idx in s..e {
                self.emit_step_pcm(idx, out_pcm);
                appended += 8;
            }
            self.emitted_steps = e;
            self.first_done = true;
        }
        Ok(appended)
    }

    fn finish_chunk(&mut self, out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
        let n_frames = self.frames.len() / self.d_model;
        if n_frames < 2 {
            return Ok(0);
        }
        let mut appended = 0usize;
        for idx in self.emitted_steps..(n_frames - 1) {
            self.emit_step_pcm(idx, out_pcm);
            appended += 8;
        }
        self.emitted_steps = n_frames - 1;
        Ok(appended)
    }

    fn emitted_input_steps(&self) -> usize {
        self.emitted_steps
    }
}

impl SopranoRunner for MockSopranoRunner {
    fn hidden_dim(&self) -> usize {
        self.d_model
    }

    fn is_aborted(&self) -> bool {
        self.abort.load(Ordering::Relaxed)
    }

    fn prepare_chunks(&self, sentence_text: &str) -> SirenResult<(Vec<SopranoChunk>, usize)> {
        let trimmed = sentence_text.trim();
        if trimmed.is_empty() || !trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
            let unk = trimmed.chars().filter(|c| !c.is_ascii()).count();
            return Ok((Vec::new(), unk));
        }
        let chunk = self.build_chunk(trimmed, false)?.expect("non-empty chunk");
        let unk = trimmed.chars().filter(|c| !c.is_ascii()).count();
        Ok((vec![chunk], unk))
    }

    fn build_chunk(&self, text: &str, retried_split: bool) -> SirenResult<Option<SopranoChunk>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        if retried_split {
            self.splits_built.fetch_add(1, Ordering::Relaxed);
        }
        let prompt_tokens: Vec<i32> = trimmed.bytes().map(|b| b as i32).collect();
        Ok(Some(SopranoChunk {
            text: trimmed.to_owned(),
            prompt_tokens,
            max_steps: self.max_steps,
            retried_split,
        }))
    }

    fn new_session(&self, chunk: &SopranoChunk) -> SirenResult<Box<dyn SopranoChunkSession>> {
        let eos_after = if chunk.retried_split {
            // Split chunks finish cleanly before max_steps.
            self.max_steps.saturating_sub(2).max(2)
        } else {
            self.eos_after
        };
        let seed = chunk.prompt_tokens.first().copied().unwrap_or(1) as u32;
        Ok(Box::new(MockSopranoSession::new(
            self.d_model,
            self.first_window,
            self.window,
            eos_after,
            self.never_emit_before_eos && !chunk.retried_split,
            seed,
        )))
    }

    fn rebuild_session(
        &self,
        chunk: &SopranoChunk,
        prior_gen_tokens: &[i32],
        prior_hidden_states: &[f32],
        expected_emitted_input_steps: usize,
    ) -> SirenResult<Box<dyn SopranoChunkSession>> {
        self.rebuild_calls.fetch_add(1, Ordering::Relaxed);
        let seed = chunk.prompt_tokens.first().copied().unwrap_or(1) as u32;
        let eos_after = if chunk.retried_split {
            self.max_steps.saturating_sub(2).max(2)
        } else {
            self.eos_after
        };
        let mut sess = MockSopranoSession::new(
            self.d_model,
            self.first_window,
            self.window,
            eos_after,
            self.never_emit_before_eos && !chunk.retried_split,
            seed,
        );
        sess.step = prior_gen_tokens.len();
        let mut discard = Vec::new();
        for frame in prior_hidden_states.chunks_exact(self.d_model) {
            sess.push_and_decode_ready(frame, &mut discard)?;
        }
        if sess.emitted_input_steps() != expected_emitted_input_steps {
            return Err(SirenError::invalid_use(
                "mock: emitted_input_steps mismatch on rebuild",
            ));
        }
        Ok(Box::new(sess))
    }
}

#[test]
fn soprano_family_routes_and_metadata_contracts() {
    let fam = SopranoFamily;
    assert_eq!(fam.id(), "soprano");

    let phone = Phone::default();
    let pkg = siren_core::package::Package {
        dir: PathBuf::new(),
        format: 1,
        id: "soprano-mock".to_string(),
        name: "Soprano Mock".to_string(),
        family: "soprano".to_string(),
        license: "Apache-2.0".to_string(),
        languages: vec!["en".to_string()],
        default_voice: "default".to_string(),
        voices: Vec::new(),
        files: BTreeMap::new(),
        optional_missing_files: Default::default(),
    };
    assert_eq!(fam.routes(&pkg, &phone), vec![Route::Cpu]);

    let no_cpu = Phone {
        has_cpu: false,
        ..Phone::default()
    };
    assert!(fam.routes(&pkg, &no_cpu).is_empty());

    let ctx_npu = RouteContext {
        route: Route::Npu,
        threads: 2,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: false,
        call_timeout: Duration::from_secs(5),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    };
    let err = fam.open(&pkg, &ctx_npu).err().expect("npu rejected");
    assert_eq!(err.status, SirenStatus::HardwareFailed);
}

#[test]
fn soprano_model_validates_fixed_speed_and_voice() {
    let runner = Arc::new(MockSopranoRunner::new(8, 16));
    let mut model = SopranoEngineModel::from_runner(mock_info(), runner);
    assert_eq!(model.info().sample_rate, 32_000);
    assert!(model.info().is_fixed_speed());

    let sent = make_sentence("Hello world.");
    let voice = default_voice();

    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = model.start(&sent, &voice, bad).err().expect("bad speed");
        assert_eq!(err.status, SirenStatus::InvalidUse);
    }
    for unsupported in [0.5f32, 0.99, 1.01, 2.0] {
        let err = model
            .start(&sent, &voice, unsupported)
            .err()
            .expect("unsupported fixed speed");
        assert_eq!(err.status, SirenStatus::InvalidUse);
    }

    let bad_voice = Voice {
        id: "nonexistent".to_string(),
        name: "No".to_string(),
        language: "en".to_string(),
    };
    let err = model
        .start(&sent, &bad_voice, 1.0)
        .err()
        .expect("unknown voice");
    assert_eq!(err.status, SirenStatus::InvalidUse);

    assert!(model.start(&sent, &voice, 1.0).is_ok());
}

#[test]
fn soprano_mock_mid_sentence_resume_is_bit_identical() {
    let runner = Arc::new(MockSopranoRunner::new(14, 32));
    let rebuild_calls = Arc::clone(&runner.rebuild_calls);
    let mut model = SopranoEngineModel::from_runner(mock_info(), runner);
    let sent = make_sentence("Hello from Soprano streaming resume test.");
    let voice = default_voice();

    // Uninterrupted baseline.
    let mut full_sink = VecSink::new();
    let mut speech = model.start(&sent, &voice, 1.0).expect("start");
    let mut total_steps = 0usize;
    loop {
        let step = speech.next(&mut full_sink).expect("next");
        total_steps += 1;
        if step.kind == StepKind::Done {
            break;
        }
    }
    assert!(
        total_steps >= 3,
        "expected multiple bounded steps, got {total_steps}"
    );
    assert!(!full_sink.pcm.is_empty());

    // Split after step 1 and resume on a fresh Speech.
    let mut resumed_sink = VecSink::new();
    let mut first = model.start(&sent, &voice, 1.0).expect("start");
    let st1 = first.next(&mut resumed_sink).expect("step 1");
    assert_eq!(st1.kind, StepKind::More);
    let mid_progress = first.progress();
    assert_eq!(mid_progress.family_id, "soprano");
    assert_eq!(
        mid_progress.samples_delivered as usize,
        resumed_sink.pcm.len()
    );
    assert!(mid_progress.samples_delivered > 0);
    drop(first);

    let mut second = model.resume(&mid_progress).expect("resume");
    assert_eq!(rebuild_calls.load(Ordering::Relaxed), 1);
    loop {
        let step = second.next(&mut resumed_sink).expect("resumed next");
        if step.kind == StepKind::Done {
            break;
        }
    }

    assert_eq!(
        resumed_sink.pcm, full_sink.pcm,
        "mid-sentence resumed PCM must be bit-identical to uninterrupted PCM"
    );
}

#[test]
fn soprano_resume_rejects_wrong_family_and_missing_mid_sentence_payload() {
    let runner = Arc::new(MockSopranoRunner::new(10, 20));
    let mut model = SopranoEngineModel::from_runner(mock_info(), runner);
    let sent = make_sentence("Test sentence.");
    let voice = default_voice();

    let wrong_family = Progress {
        family_id: "phonon".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: 0,
        state: None,
    };
    let err = model.resume(&wrong_family).err().expect("wrong family");
    assert_eq!(err.status, SirenStatus::InvalidUse);

    let missing_mid = Progress {
        family_id: "soprano".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: 2048,
        state: None,
    };
    let err = model
        .resume(&missing_mid)
        .err()
        .expect("missing payload with samples_delivered > 0");
    assert_eq!(err.status, SirenStatus::InvalidUse);

    // Zero delivered samples with state: None cleanly starts from beginning.
    let fresh_start = Progress {
        family_id: "soprano".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: 0,
        state: None,
    };
    let mut speech = model.resume(&fresh_start).expect("fresh resume ok");
    let mut sink = VecSink::new();
    while speech.next(&mut sink).expect("next").kind != StepKind::Done {}
    assert!(!sink.pcm.is_empty());

    // Negative samples_delivered rejected.
    let neg_samples = Progress {
        family_id: "soprano".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: -1,
        state: None,
    };
    assert_eq!(
        model.resume(&neg_samples).err().expect("neg").status,
        SirenStatus::InvalidUse
    );

    // Wrong payload type rejected even at samples_delivered == 0.
    let wrong_payload = Progress {
        family_id: "soprano".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: 0,
        state: Some(Arc::new(42u32)),
    };
    assert_eq!(
        model
            .resume(&wrong_payload)
            .err()
            .expect("wrong type")
            .status,
        SirenStatus::InvalidUse
    );

    // Inconsistent emitted_input_steps > 0 with chunk_emitted_audio == false rejected.
    let bad_emitted = Progress {
        family_id: "soprano".to_string(),
        sentence: sent.clone(),
        voice: voice.clone(),
        speed: 1.0,
        samples_delivered: 24,
        state: Some(Arc::new(SopranoProgressState {
            chunks: vec![SopranoChunk {
                text: "Test sentence.".to_string(),
                prompt_tokens: vec![1, 2, 3],
                max_steps: 20,
                retried_split: false,
            }],
            chunk_idx: 0,
            gen_tokens: vec![100, 101],
            hidden_states: vec![0.0; 8],
            emitted_input_steps: 1,
            chunk_emitted_audio: false,
            unknown_pending: 0,
            samples_delivered: 24,
        })),
    };
    assert_eq!(
        model
            .resume(&bad_emitted)
            .err()
            .expect("bad emitted")
            .status,
        SirenStatus::InvalidUse
    );

    // Mismatched samples_delivered between Progress and payload rejected.
    let mismatch_samples = Progress {
        family_id: "soprano".to_string(),
        sentence: sent,
        voice,
        speed: 1.0,
        samples_delivered: 100,
        state: Some(Arc::new(SopranoProgressState {
            chunks: Vec::new(),
            chunk_idx: 0,
            gen_tokens: Vec::new(),
            hidden_states: Vec::new(),
            emitted_input_steps: 0,
            chunk_emitted_audio: false,
            unknown_pending: 0,
            samples_delivered: 0,
        })),
    };
    assert_eq!(
        model
            .resume(&mismatch_samples)
            .err()
            .expect("mismatch")
            .status,
        SirenStatus::InvalidUse
    );
}

#[test]
fn soprano_runaway_splits_once_before_audio_and_truncates_after_audio() {
    // Case 1: Runaway BEFORE any audio emitted -> splits once and retries both halves.
    let mut runner_pre = MockSopranoRunner::new(100, 6);
    runner_pre.never_emit_before_eos = true;
    let splits_built = Arc::clone(&runner_pre.splits_built);
    let mut model_pre = SopranoEngineModel::from_runner(mock_info(), Arc::new(runner_pre));
    let sent = make_sentence("First clause of the text, second clause of the text.");
    let voice = default_voice();
    let mut speech = model_pre.start(&sent, &voice, 1.0).expect("start");
    let mut sink = VecSink::new();
    let mut steps = 0usize;
    while speech.next(&mut sink).expect("next").kind != StepKind::Done {
        steps += 1;
        assert!(steps < 64, "runaway split-retry did not terminate");
    }
    assert_eq!(
        splits_built.load(Ordering::Relaxed),
        2,
        "expected exactly one split producing 2 halves"
    );
    assert!(!sink.pcm.is_empty());

    // Case 2: Runaway AFTER audio has already been emitted -> truncates cleanly, zero splits.
    let runner_post = MockSopranoRunner::new(100, 10);
    let splits_post = Arc::clone(&runner_post.splits_built);
    let mut model_post = SopranoEngineModel::from_runner(mock_info(), Arc::new(runner_post));
    let mut speech = model_post.start(&sent, &voice, 1.0).expect("start");
    let mut sink = VecSink::new();
    let mut steps = 0usize;
    while speech.next(&mut sink).expect("next").kind != StepKind::Done {
        steps += 1;
        assert!(
            steps < 64,
            "runaway post-emission truncation did not terminate"
        );
    }
    assert_eq!(
        splits_post.load(Ordering::Relaxed),
        0,
        "must not split-retry after audio was already emitted"
    );
    assert!(!sink.pcm.is_empty());
}

#[test]
fn soprano_abort_signal_cancels_next_promptly() {
    let runner = Arc::new(MockSopranoRunner::new(20, 40));
    let abort = Arc::clone(&runner.abort);
    let mut model = SopranoEngineModel::from_runner(mock_info(), runner);
    let sent = make_sentence("Abort test sentence.");
    let voice = default_voice();
    let mut speech = model.start(&sent, &voice, 1.0).expect("start");
    abort.store(true, Ordering::Relaxed);
    let mut sink = VecSink::new();
    let err = speech.next(&mut sink).expect_err("cancelled");
    assert_eq!(err.status, SirenStatus::Cancelled);
}

#[test]
fn soprano_debug_impls_never_leak_spoken_text() {
    let secret = "PRIVATE_MEDICAL_DIAGNOSIS_98765";
    let chunk = SopranoChunk {
        text: secret.to_string(),
        prompt_tokens: vec![42, 99, 1234],
        max_steps: 64,
        retried_split: false,
    };
    let state = SopranoProgressState {
        chunks: vec![chunk.clone()],
        chunk_idx: 0,
        gen_tokens: vec![777, 888],
        hidden_states: vec![0.1, 0.2],
        emitted_input_steps: 0,
        chunk_emitted_audio: false,
        unknown_pending: 0,
        samples_delivered: 0,
    };
    let chunk_dbg = format!("{chunk:?}");
    let state_dbg = format!("{state:?}");
    assert!(
        !chunk_dbg.contains(secret),
        "SopranoChunk Debug leaked text"
    );
    assert!(
        !chunk_dbg.contains("1234"),
        "SopranoChunk Debug leaked token IDs"
    );
    assert!(
        !state_dbg.contains(secret),
        "SopranoProgressState Debug leaked text"
    );
    assert!(
        !state_dbg.contains("777"),
        "SopranoProgressState Debug leaked gen_tokens"
    );
}

#[test]
fn soprano_real_model_mid_sentence_resume_is_bit_identical() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let mut scratch_dir = workspace_root.join(".local/scratch/soprano");
    if !scratch_dir.join("Soprano-1.1-80M-Q8_0.gguf").exists() {
        // Also check main repo root when running inside `.local/worktrees/<name>`.
        if let Some(main_root) = workspace_root
            .parent()
            .and_then(|p| p.parent())
            .and_then(|p| p.parent())
        {
            let alt = main_root.join(".local/scratch/soprano");
            if alt.join("Soprano-1.1-80M-Q8_0.gguf").exists() {
                scratch_dir = alt;
            }
        }
    }
    let backbone = scratch_dir.join("Soprano-1.1-80M-Q8_0.gguf");
    let decoder = scratch_dir.join("mmproj-Soprano-1.1-80M-F16.gguf");
    if !backbone.exists() || !decoder.exists() {
        return;
    }

    let assets = Arc::new(SopranoAssets::load_files(&backbone, &decoder).expect("load assets"));
    let runner = Arc::new(CpuSopranoRunner::new(assets, 2, RouteAbortSignal::new()));
    let mut model = SopranoEngineModel::from_runner(mock_info(), runner);
    let sent = make_sentence("The quick brown fox jumps over the lazy dog.");
    let voice = default_voice();

    let mut full_sink = VecSink::new();
    let mut full_speech = model.start(&sent, &voice, 1.0).expect("start full");
    let mut steps = 0usize;
    while full_speech.next(&mut full_sink).expect("full next").kind != StepKind::Done {
        steps += 1;
    }
    assert!(steps >= 2, "expected multi-step streaming on real model");
    assert!(!full_sink.pcm.is_empty());

    // Interrupt after step 1 (first 4-frame window emitted) and resume.
    let mut resumed_sink = VecSink::new();
    let mut part1 = model.start(&sent, &voice, 1.0).expect("start part1");
    let s1 = part1.next(&mut resumed_sink).expect("part1 step 1");
    assert_eq!(s1.kind, StepKind::More);
    let prog = part1.progress();
    assert!(prog.samples_delivered > 0);
    drop(part1);

    let mut part2 = model.resume(&prog).expect("real resume");
    while part2.next(&mut resumed_sink).expect("part2 next").kind != StepKind::Done {}

    assert_eq!(
        resumed_sink.pcm, full_sink.pcm,
        "real Soprano mid-sentence resume must be bit-identical to uninterrupted synthesis"
    );
}

#[test]
fn soprano_hidden_state_loop_guard_stops_when_d_model_ge_64() {
    struct ConstantHiddenSession {
        d_model: usize,
        step: usize,
        eos_after: usize,
        emit_every: Option<usize>,
        frames: Vec<f32>,
        emitted_steps: usize,
    }

    impl SopranoChunkSession for ConstantHiddenSession {
        fn step_lm(&mut self, h_out: &mut [f32]) -> SirenResult<Option<i32>> {
            if self.step >= self.eos_after {
                return Ok(None);
            }
            // Identical hidden state every step -> L1 diff == 0.0 -> loop after 18 frames.
            h_out[..self.d_model].fill(1.0);
            self.step += 1;
            Ok(Some(500 + self.step as i32))
        }

        fn push_and_decode_ready(
            &mut self,
            h: &[f32],
            out_pcm: &mut Vec<f32>,
        ) -> SirenResult<usize> {
            self.frames.extend_from_slice(&h[..self.d_model]);
            let Some(every) = self.emit_every else {
                return Ok(0);
            };
            let n = self.frames.len() / self.d_model;
            if n >= self.emitted_steps + every {
                self.emitted_steps = n;
                out_pcm.extend(std::iter::repeat_n(0.25f32, 4));
                return Ok(4);
            }
            Ok(0)
        }

        fn finish_chunk(&mut self, out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
            out_pcm.extend(std::iter::repeat_n(0.125f32, 2));
            Ok(2)
        }

        fn emitted_input_steps(&self) -> usize {
            self.emitted_steps
        }
    }

    struct LoopingRunner {
        d_model: usize,
        eos_after: usize,
        max_steps: usize,
        emit_every: Option<usize>,
        steps_run: Arc<AtomicUsize>,
        splits_built: Arc<AtomicUsize>,
    }

    struct CountingSession {
        inner: ConstantHiddenSession,
        steps_run: Arc<AtomicUsize>,
    }

    impl SopranoChunkSession for CountingSession {
        fn step_lm(&mut self, h_out: &mut [f32]) -> SirenResult<Option<i32>> {
            let r = self.inner.step_lm(h_out)?;
            if r.is_some() {
                self.steps_run.fetch_add(1, Ordering::Relaxed);
            }
            Ok(r)
        }
        fn push_and_decode_ready(
            &mut self,
            h: &[f32],
            out_pcm: &mut Vec<f32>,
        ) -> SirenResult<usize> {
            self.inner.push_and_decode_ready(h, out_pcm)
        }
        fn finish_chunk(&mut self, out_pcm: &mut Vec<f32>) -> SirenResult<usize> {
            self.inner.finish_chunk(out_pcm)
        }
        fn emitted_input_steps(&self) -> usize {
            self.inner.emitted_input_steps()
        }
    }

    impl SopranoRunner for LoopingRunner {
        fn hidden_dim(&self) -> usize {
            self.d_model
        }
        fn prepare_chunks(&self, sentence_text: &str) -> SirenResult<(Vec<SopranoChunk>, usize)> {
            Ok((vec![self.build_chunk(sentence_text, false)?.unwrap()], 0))
        }
        fn build_chunk(
            &self,
            text: &str,
            retried_split: bool,
        ) -> SirenResult<Option<SopranoChunk>> {
            if retried_split {
                self.splits_built.fetch_add(1, Ordering::Relaxed);
            }
            Ok(Some(SopranoChunk {
                text: text.to_owned(),
                prompt_tokens: text.bytes().map(|b| b as i32).collect(),
                max_steps: self.max_steps,
                retried_split,
            }))
        }
        fn new_session(&self, chunk: &SopranoChunk) -> SirenResult<Box<dyn SopranoChunkSession>> {
            let eos = if chunk.retried_split {
                4
            } else {
                self.eos_after
            };
            Ok(Box::new(CountingSession {
                inner: ConstantHiddenSession {
                    d_model: self.d_model,
                    step: 0,
                    eos_after: eos,
                    emit_every: self.emit_every,
                    frames: Vec::new(),
                    emitted_steps: 0,
                },
                steps_run: Arc::clone(&self.steps_run),
            }))
        }
        fn rebuild_session(
            &self,
            _chunk: &SopranoChunk,
            _prior_gen_tokens: &[i32],
            _prior_hidden_states: &[f32],
            _expected_emitted_input_steps: usize,
        ) -> SirenResult<Box<dyn SopranoChunkSession>> {
            unreachable!()
        }
    }

    let sent = make_sentence("First looping clause, second looping clause.");
    let voice = default_voice();

    // 1. d_model == 64 with no audio emitted yet -> splits once at frame 18.
    let r_split = Arc::new(LoopingRunner {
        d_model: 64,
        eos_after: 200,
        max_steps: 100,
        emit_every: None,
        steps_run: Arc::new(AtomicUsize::new(0)),
        splits_built: Arc::new(AtomicUsize::new(0)),
    });
    let mut model = SopranoEngineModel::from_runner(mock_info(), Arc::clone(&r_split) as _);
    let mut speech = model.start(&sent, &voice, 1.0).unwrap();
    let mut sink = VecSink::new();
    while speech.next(&mut sink).unwrap().kind != StepKind::Done {}
    assert_eq!(r_split.splits_built.load(Ordering::Relaxed), 2);
    assert_eq!(r_split.steps_run.load(Ordering::Relaxed), 18 + 4 + 4);

    // 2. d_model == 64 with audio already emitted -> finishes cleanly at frame 18 with no split.
    let r_post = Arc::new(LoopingRunner {
        d_model: 64,
        eos_after: 200,
        max_steps: 100,
        emit_every: Some(18),
        steps_run: Arc::new(AtomicUsize::new(0)),
        splits_built: Arc::new(AtomicUsize::new(0)),
    });
    let mut model = SopranoEngineModel::from_runner(mock_info(), Arc::clone(&r_post) as _);
    let mut speech = model.start(&sent, &voice, 1.0).unwrap();
    let mut sink = VecSink::new();
    while speech.next(&mut sink).unwrap().kind != StepKind::Done {}
    assert_eq!(r_post.splits_built.load(Ordering::Relaxed), 0);
    assert_eq!(r_post.steps_run.load(Ordering::Relaxed), 18);
    // 4 samples decoded on frame 18 + 2 tail samples from finish_chunk.
    assert_eq!(sink.pcm.len(), 6);

    // 3. d_model == 4 (tiny mock) -> loop guard does not trigger.
    let r_tiny = Arc::new(LoopingRunner {
        d_model: 4,
        eos_after: 30,
        max_steps: 100,
        emit_every: None,
        steps_run: Arc::new(AtomicUsize::new(0)),
        splits_built: Arc::new(AtomicUsize::new(0)),
    });
    let mut model = SopranoEngineModel::from_runner(mock_info(), Arc::clone(&r_tiny) as _);
    let mut speech = model.start(&sent, &voice, 1.0).unwrap();
    let mut sink = VecSink::new();
    while speech.next(&mut sink).unwrap().kind != StepKind::Done {}
    assert_eq!(r_tiny.splits_built.load(Ordering::Relaxed), 0);
    assert_eq!(r_tiny.steps_run.load(Ordering::Relaxed), 30);
}
