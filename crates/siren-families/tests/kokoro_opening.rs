// SPDX-License-Identifier: MIT

#![cfg(feature = "kokoro")]

use std::collections::HashMap;
use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use siren_core::family::{AudioSink, Model, ModelInfo, Progress, Route, Sentence, StepKind, Voice};
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
use siren_core::wav::float_to_pcm16;
use siren_core::{SirenError, SirenResult};
use siren_families::kokoro::KokoroModel;
use siren_families::kokoro::family::{
    KOKORO_DEFAULT_SEED, KOKORO_HAR_PER_FRAME, KOKORO_MAX_SPEED, KOKORO_MIN_SPEED,
    KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES, KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES,
    KOKORO_OPENING_DEFAULT_FRAMES, KOKORO_SAMPLES_PER_FRAME, KokoroEngineModel,
    KokoroOpeningConfig, KokoroProgressState, KokoroTextFrontend,
};
use siren_families::kokoro::runner::{
    CpuStageRunner, HarSourceOutput, KokoroStageRunner, ProsodyOutput,
};
use siren_families::kokoro::weights::{
    KOKORO_HIDDEN_DIM, KOKORO_SAMPLE_RATE, KOKORO_STFT_CHANNELS, KOKORO_STYLE_FULL_DIM,
    KOKORO_STYLE_ROWS, KokoroAssets, KokoroWeights,
};

struct ChunkSink {
    chunks: Vec<Vec<i16>>,
    pcm: Vec<i16>,
}

impl ChunkSink {
    fn new() -> Self {
        Self {
            chunks: Vec::new(),
            pcm: Vec::new(),
        }
    }
}

impl AudioSink for ChunkSink {
    fn emit(&mut self, samples: &[i16]) {
        self.chunks.push(samples.to_vec());
        self.pcm.extend_from_slice(samples);
    }
}

#[derive(Default)]
struct SynthCallCounts {
    bert: AtomicUsize,
    text_cnn: AtomicUsize,
    prosody: AtomicUsize,
    f0n: AtomicUsize,
    har: AtomicUsize,
    decoder_frames: Mutex<Vec<usize>>,
    istft_har: Mutex<Vec<usize>>,
}

struct SmoothWaveRunner {
    route: Route,
    assets: KokoroAssets,
    counts: Arc<SynthCallCounts>,
    n_frames: usize,
    fail_decoder_on_call: Option<usize>,
    decoder_calls: AtomicUsize,
    fail_armed: AtomicBool,
}

impl SmoothWaveRunner {
    fn new(route: Route, counts: Arc<SynthCallCounts>, n_frames: usize) -> Self {
        Self {
            route,
            assets: mock_assets(),
            counts,
            n_frames,
            fail_decoder_on_call: None,
            decoder_calls: AtomicUsize::new(0),
            fail_armed: AtomicBool::new(false),
        }
    }

    fn with_fail_decoder_on_call(mut self, call_idx_zero_based: usize) -> Self {
        self.fail_decoder_on_call = Some(call_idx_zero_based);
        self.fail_armed.store(true, Ordering::Release);
        self
    }

    fn expected_whole_pcm(n_frames: usize) -> Vec<i16> {
        let total = n_frames * KOKORO_SAMPLES_PER_FRAME;
        (0..total)
            .map(|s| float_to_pcm16(smooth_sample(s)))
            .collect()
    }
}

fn smooth_sample(global_sample: usize) -> f32 {
    let t = global_sample as f32 / KOKORO_SAMPLE_RATE as f32;
    0.45 * (TAU * 220.0 * t).sin() + 0.15 * (TAU * 330.0 * t + 0.3).sin()
}

fn mock_assets() -> KokoroAssets {
    let mut vocab_map = HashMap::new();
    for (id, ch) in (1i32..).zip("abcdefghijklmnopqrstuvwxyz ɡ.,;:!?".chars()) {
        vocab_map.insert(ch, id);
    }
    let mut voices = HashMap::new();
    let mut table = vec![0.0f32; KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM];
    for row in 0..KOKORO_STYLE_ROWS {
        table[row * KOKORO_STYLE_FULL_DIM] = 0.01;
    }
    voices.insert("af_heart".to_string(), table);
    KokoroAssets {
        sample_rate: KOKORO_SAMPLE_RATE,
        default_voice: "af_heart".to_string(),
        voice_names: vec!["af_heart".to_string()],
        voices,
        vocab_map,
    }
}

fn mock_info() -> ModelInfo {
    ModelInfo {
        id: "kokoro-mock".to_string(),
        name: "Kokoro Mock".to_string(),
        family: "kokoro".to_string(),
        license: "Apache-2.0".to_string(),
        sample_rate: KOKORO_SAMPLE_RATE as i32,
        min_speed: KOKORO_MIN_SPEED,
        max_speed: KOKORO_MAX_SPEED,
        default_voice: "af_heart".to_string(),
        memory_bytes: 0,
        voices: vec![Voice {
            id: "af_heart".to_string(),
            name: "Heart".to_string(),
            language: "en-US".to_string(),
        }],
    }
}

fn mock_frontend() -> KokoroTextFrontend {
    let lex = Lexicon::from_json_bytes(br#"{"hello":"hello","world":"world"}"#).expect("lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    KokoroTextFrontend::new(Some(ph), None)
}

fn default_voice() -> Voice {
    Voice {
        id: "af_heart".to_string(),
        name: "Heart".to_string(),
        language: "en-US".to_string(),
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

impl KokoroStageRunner for SmoothWaveRunner {
    fn route(&self) -> Route {
        self.route
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.counts.bert.fetch_add(1, Ordering::Relaxed);
        Ok(vec![0.1; tokens.len()])
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.counts.text_cnn.fetch_add(1, Ordering::Relaxed);
        Ok(vec![0.2; tokens.len()])
    }

    fn run_prosody(
        &self,
        _bert: &[f32],
        _text_cnn: &[f32],
        n_tok: usize,
        _style_pred: &[f32],
        _speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        self.counts.prosody.fetch_add(1, Ordering::Relaxed);
        let n_frames = self.n_frames;
        let mut asr = vec![0.0f32; n_frames * KOKORO_HIDDEN_DIM];
        // Stamp the global frame index into lane 0 so decoder output matches global phase.
        for f in 0..n_frames {
            asr[f * KOKORO_HIDDEN_DIM] = f as f32;
        }
        Ok(ProsodyOutput {
            durations: vec![1; n_tok],
            n_frames,
            shared: vec![0.0f32; n_frames * KOKORO_HIDDEN_DIM],
            asr,
        })
    }

    fn run_f0n(
        &self,
        _shared: &[f32],
        n_frames: usize,
        _style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        self.counts.f0n.fetch_add(1, Ordering::Relaxed);
        Ok((vec![220.0; n_frames * 2], vec![0.0; n_frames * 2]))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        _external_noise: Option<&[f32]>,
        _seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        self.counts.har.fetch_add(1, Ordering::Relaxed);
        let n_frames = f0.len() / 2;
        let n_har = n_frames * KOKORO_HAR_PER_FRAME + 1;
        let mut har = vec![0.0f32; n_har * KOKORO_STFT_CHANNELS];
        for h in 0..n_har {
            har[h * KOKORO_STFT_CHANNELS] = h as f32;
        }
        Ok(HarSourceOutput {
            har_src: Vec::new(),
            har,
            n_har,
        })
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        har: &[f32],
        n_har: usize,
        _style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        let call_idx = self.decoder_calls.fetch_add(1, Ordering::Relaxed);
        if self.fail_decoder_on_call == Some(call_idx)
            && self.fail_armed.swap(false, Ordering::AcqRel)
        {
            return Err(SirenError::hardware_failed("injected decoder failure"));
        }
        assert_eq!(asr.len(), n_frames * KOKORO_HIDDEN_DIM);
        assert_eq!(n_har, n_frames * KOKORO_HAR_PER_FRAME + 1);
        assert_eq!(har.len(), n_har * KOKORO_STFT_CHANNELS);
        // Verify har slice start agrees with asr global frame index!
        let frame_start = asr[0].round() as usize;
        let har_start = har[0].round() as usize;
        assert_eq!(har_start, frame_start * KOKORO_HAR_PER_FRAME);

        self.counts.decoder_frames.lock().unwrap().push(n_frames);
        let sample_start = frame_start * KOKORO_SAMPLES_PER_FRAME;
        let n_samples = n_frames * KOKORO_SAMPLES_PER_FRAME;
        Ok((0..n_samples)
            .map(|i| smooth_sample(sample_start + i))
            .collect())
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        self.counts.istft_har.lock().unwrap().push(n_har);
        Ok(spec.to_vec())
    }
}

fn find_real_kokoro_model_dir() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    [
        manifest_dir.join("../../.local/scratch/kokoro-model"),
        manifest_dir.join("../../../../scratch/kokoro-model"),
    ]
    .into_iter()
    .find(|p| p.join("siren-kokoro-82m-f16.gguf").is_file() && p.join("siren.json").is_file())
}

fn open_real_cpu_model(
    model_dir: &Path,
    threads: usize,
    opening: KokoroOpeningConfig,
) -> (KokoroEngineModel, KokoroTextFrontend) {
    let package = siren_core::package::load_package(model_dir).expect("load kokoro package");
    let gguf_path = model_dir.join("siren-kokoro-82m-f16.gguf");
    let weights = KokoroWeights::load(&gguf_path).expect("load kokoro weights");
    let frontend = KokoroTextFrontend::load_package(&package).expect("load kokoro frontend");
    let info = ModelInfo::from_package(
        &package,
        weights.assets.sample_rate as i32,
        KOKORO_MIN_SPEED,
        KOKORO_MAX_SPEED,
    );
    let runner = Arc::new(CpuStageRunner::new(weights, threads));
    (
        KokoroEngineModel::new(info, runner, frontend.clone()).with_opening(opening),
        frontend,
    )
}

#[test]
fn synthetic_opening_joins_without_jump_and_preserves_length() {
    let n_frames = 100;
    let counts = Arc::new(SynthCallCounts::default());
    let runner = Arc::new(SmoothWaveRunner::new(Route::Cpu, counts.clone(), n_frames));
    let mut model = KokoroEngineModel::new(mock_info(), runner, mock_frontend())
        .with_opening(KokoroOpeningConfig::enabled_default());

    let mut speech = model
        .start(&make_sentence("hello world"), &default_voice(), 1.0)
        .expect("start");
    let mut sink = ChunkSink::new();
    loop {
        let step = speech.next(&mut sink).expect("next");
        if step.kind == StepKind::Done {
            break;
        }
    }

    assert_eq!(counts.bert.load(Ordering::Relaxed), 1);
    assert_eq!(counts.text_cnn.load(Ordering::Relaxed), 1);
    assert_eq!(counts.prosody.load(Ordering::Relaxed), 1);
    assert_eq!(counts.f0n.load(Ordering::Relaxed), 1);
    assert_eq!(counts.har.load(Ordering::Relaxed), 1);
    assert_eq!(
        *counts.decoder_frames.lock().unwrap(),
        vec![
            KOKORO_OPENING_DEFAULT_FRAMES + KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES,
            n_frames - (KOKORO_OPENING_DEFAULT_FRAMES - KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES),
        ]
    );
    assert_eq!(counts.istft_har.lock().unwrap().len(), 2);

    assert_eq!(sink.chunks.len(), 2);
    let expected_first_chunk = KOKORO_OPENING_DEFAULT_FRAMES * KOKORO_SAMPLES_PER_FRAME
        - KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES / 2;
    assert_eq!(sink.chunks[0].len(), expected_first_chunk);
    assert_eq!(sink.pcm.len(), n_frames * KOKORO_SAMPLES_PER_FRAME);

    let expected = SmoothWaveRunner::expected_whole_pcm(n_frames);
    let max_diff = sink
        .pcm
        .iter()
        .zip(expected.iter())
        .map(|(&a, &b)| (a as i32 - b as i32).abs())
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= 1,
        "expected smooth waveform across join (max_diff={max_diff})"
    );
}

#[test]
fn synthetic_short_sentences_stay_whole() {
    for n_frames in [20usize, 40, 56] {
        let counts_on = Arc::new(SynthCallCounts::default());
        let runner_on = Arc::new(SmoothWaveRunner::new(
            Route::Cpu,
            counts_on.clone(),
            n_frames,
        ));
        let mut model_on = KokoroEngineModel::new(mock_info(), runner_on, mock_frontend())
            .with_opening(KokoroOpeningConfig::enabled_default());

        let mut speech_on = model_on
            .start(&make_sentence("hello"), &default_voice(), 1.0)
            .expect("start on");
        let mut sink_on = ChunkSink::new();
        while speech_on.next(&mut sink_on).expect("next on").kind != StepKind::Done {}

        let counts_off = Arc::new(SynthCallCounts::default());
        let runner_off = Arc::new(SmoothWaveRunner::new(
            Route::Cpu,
            counts_off.clone(),
            n_frames,
        ));
        let mut model_off = KokoroEngineModel::new(mock_info(), runner_off, mock_frontend())
            .with_opening(KokoroOpeningConfig::disabled());

        let mut speech_off = model_off
            .start(&make_sentence("hello"), &default_voice(), 1.0)
            .expect("start off");
        let mut sink_off = ChunkSink::new();
        while speech_off.next(&mut sink_off).expect("next off").kind != StepKind::Done {}

        assert_eq!(counts_on.f0n.load(Ordering::Relaxed), 1);
        assert_eq!(counts_on.har.load(Ordering::Relaxed), 1);
        assert_eq!(*counts_on.decoder_frames.lock().unwrap(), vec![n_frames]);
        assert_eq!(counts_on.istft_har.lock().unwrap().len(), 1);
        assert_eq!(sink_on.chunks.len(), 1);
        assert_eq!(sink_on.pcm, sink_off.pcm);
    }
}

#[test]
fn synthetic_opening_off_matches_whole_and_route_change_resumes_from_join() {
    let n_frames = 100;
    // Default config must have opening disabled.
    assert!(!KokoroOpeningConfig::default().enabled);

    let counts_def = Arc::new(SynthCallCounts::default());
    let runner_def = Arc::new(SmoothWaveRunner::new(
        Route::Cpu,
        counts_def.clone(),
        n_frames,
    ));
    let mut model_def = KokoroEngineModel::new(mock_info(), runner_def, mock_frontend());
    let mut speech_def = model_def
        .start(&make_sentence("hello world"), &default_voice(), 1.0)
        .expect("start default");
    let mut sink_def = ChunkSink::new();
    while speech_def.next(&mut sink_def).expect("next def").kind != StepKind::Done {}
    assert_eq!(*counts_def.decoder_frames.lock().unwrap(), vec![n_frames]);
    assert_eq!(sink_def.chunks.len(), 1);

    // Uninterrupted opening-on baseline.
    let counts_base = Arc::new(SynthCallCounts::default());
    let runner_base = Arc::new(SmoothWaveRunner::new(Route::Cpu, counts_base, n_frames));
    let mut model_base = KokoroEngineModel::new(mock_info(), runner_base, mock_frontend())
        .with_opening(KokoroOpeningConfig::enabled_default());
    let mut speech_base = model_base
        .start(&make_sentence("hello world"), &default_voice(), 1.0)
        .expect("start base");
    let mut sink_base = ChunkSink::new();
    while speech_base.next(&mut sink_base).expect("next base").kind != StepKind::Done {}

    // Route 1 (NPU) emits Pass 1 opening and fails on Pass 2.
    let counts_r1 = Arc::new(SynthCallCounts::default());
    let runner_r1 = Arc::new(
        SmoothWaveRunner::new(Route::Npu, counts_r1.clone(), n_frames).with_fail_decoder_on_call(1),
    );
    let mut model_r1 = KokoroEngineModel::new(mock_info(), runner_r1, mock_frontend())
        .with_opening(KokoroOpeningConfig::enabled_default());
    let mut speech_r1 = model_r1
        .start(&make_sentence("hello world"), &default_voice(), 1.0)
        .expect("start r1");
    let mut sink = ChunkSink::new();

    // Prepare step.
    assert_eq!(
        speech_r1.next(&mut sink).expect("prepare").kind,
        StepKind::More
    );
    assert!(sink.pcm.is_empty());
    // Opening pass emits audio before failing on Pass 2.
    assert_eq!(
        speech_r1.next(&mut sink).expect("opening").kind,
        StepKind::More
    );
    assert_eq!(sink.chunks.len(), 1);
    let snap: Progress = speech_r1.progress();
    let saved = snap
        .state_as::<KokoroProgressState>()
        .expect("KokoroProgressState");
    assert!(saved.opening_join.is_some());
    assert_eq!(snap.samples_delivered, sink.pcm.len() as i64);

    // Pass 2 fails on Route 1; snapshot remains valid.
    assert!(speech_r1.next(&mut sink).is_err());
    let snap_after_err = speech_r1.progress();
    let saved_after_err = snap_after_err
        .state_as::<KokoroProgressState>()
        .expect("state after err");
    assert!(saved_after_err.opening_join.is_some());
    drop(speech_r1);

    // Route 2 (CPU) resumes with default (opening OFF) and MUST still finish Pass 2 from the join!
    let counts_r2 = Arc::new(SynthCallCounts::default());
    let runner_r2 = Arc::new(SmoothWaveRunner::new(
        Route::Cpu,
        counts_r2.clone(),
        n_frames,
    ));
    let mut model_r2 = KokoroEngineModel::new(mock_info(), runner_r2, mock_frontend());
    let mut speech_r2 = model_r2.resume(&snap_after_err).expect("resume r2");
    while speech_r2.next(&mut sink).expect("next r2").kind != StepKind::Done {}

    assert_eq!(counts_r2.bert.load(Ordering::Relaxed), 0);
    assert_eq!(counts_r2.text_cnn.load(Ordering::Relaxed), 0);
    assert_eq!(counts_r2.prosody.load(Ordering::Relaxed), 0);
    assert_eq!(counts_r2.f0n.load(Ordering::Relaxed), 0);
    assert_eq!(counts_r2.har.load(Ordering::Relaxed), 0);
    assert_eq!(
        *counts_r2.decoder_frames.lock().unwrap(),
        vec![n_frames - (KOKORO_OPENING_DEFAULT_FRAMES - KOKORO_OPENING_DEFAULT_CONTEXT_FRAMES)]
    );
    assert_eq!(sink.pcm, sink_base.pcm);
}

#[test]
fn real_kokoro_cpu_opening_off_exact_and_opening_on_clean() {
    let Some(model_dir) = find_real_kokoro_model_dir() else {
        eprintln!("skipping real_kokoro_cpu_opening_off_exact_and_opening_on_clean: model missing");
        return;
    };

    let long_text = "I looked through the session readers and found why the offset was reset.";
    let short_text = "Hello.";

    let (mut m_off, frontend) = open_real_cpu_model(&model_dir, 2, KokoroOpeningConfig::disabled());
    let (mut m_on, _) = open_real_cpu_model(&model_dir, 2, KokoroOpeningConfig::enabled_default());

    let oracle =
        KokoroModel::load(&model_dir.join("siren-kokoro-82m-f16.gguf")).expect("load oracle model");
    let pool = siren_cpu::CpuPool::new(2);
    let (ph_long, _) = frontend
        .phonemize_for_language(long_text, "en-US")
        .expect("phonemize long");
    let oracle_long = oracle
        .synthesize_phonemes(&pool, &ph_long, "af_heart", 1.0, KOKORO_DEFAULT_SEED)
        .expect("oracle long");
    let expected_long_pcm: Vec<i16> = oracle_long
        .audio
        .iter()
        .map(|&s| float_to_pcm16(s))
        .collect();
    assert!(oracle_long.n_frames > 56);

    // Long sentence: opening OFF must be bit-identical to whole-sentence oracle.
    let mut s_off = m_off
        .start(&make_sentence(long_text), &default_voice(), 1.0)
        .expect("start off");
    let mut sink_off = ChunkSink::new();
    let t_off = Instant::now();
    let mut first_audio_off_ms = None;
    while s_off.next(&mut sink_off).expect("next off").kind != StepKind::Done {
        if first_audio_off_ms.is_none() && !sink_off.pcm.is_empty() {
            first_audio_off_ms = Some(t_off.elapsed().as_secs_f64() * 1000.0);
        }
    }
    assert_eq!(sink_off.chunks.len(), 1);
    assert_eq!(sink_off.pcm, expected_long_pcm);

    // Long sentence: opening ON must emit opening early, preserve sample count, and join cleanly.
    let mut s_on = m_on
        .start(&make_sentence(long_text), &default_voice(), 1.0)
        .expect("start on");
    let mut sink_on = ChunkSink::new();
    let t_on = Instant::now();
    let mut first_audio_on_ms = None;
    while s_on.next(&mut sink_on).expect("next on").kind != StepKind::Done {
        if first_audio_on_ms.is_none() && !sink_on.pcm.is_empty() {
            first_audio_on_ms = Some(t_on.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let total_on_ms = t_on.elapsed().as_secs_f64() * 1000.0;
    let first_on = first_audio_on_ms.expect("opening emitted");
    let expected_first_chunk = KOKORO_OPENING_DEFAULT_FRAMES * KOKORO_SAMPLES_PER_FRAME
        - KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES / 2;
    assert_eq!(sink_on.chunks.len(), 2);
    assert_eq!(sink_on.chunks[0].len(), expected_first_chunk);
    assert_eq!(sink_on.pcm.len(), sink_off.pcm.len());

    // Measure join continuity around sample 24,000 vs surrounding speech window.
    let join_max_jump = sink_on.pcm[23700..24300]
        .windows(2)
        .map(|w| (w[1] as i32 - w[0] as i32).abs())
        .max()
        .unwrap_or(0);
    let global_max_jump = sink_off
        .pcm
        .windows(2)
        .map(|w| (w[1] as i32 - w[0] as i32).abs())
        .max()
        .unwrap_or(0);
    let clipped = sink_on
        .pcm
        .iter()
        .filter(|&&s| s == i16::MIN || s == i16::MAX)
        .count();
    eprintln!(
        "real_cpu_opening: frames={} first_off={:.1}ms first_on={:.1}ms total_on={:.1}ms join_max_jump={} global_max_jump={} clipped={}",
        oracle_long.n_frames,
        first_audio_off_ms.unwrap_or(total_on_ms),
        first_on,
        total_on_ms,
        join_max_jump,
        global_max_jump,
        clipped
    );
    assert!(
        join_max_jump <= global_max_jump.max(4096),
        "discontinuity at join: join_max_jump={join_max_jump} global_max_jump={global_max_jump}"
    );
    assert_eq!(clipped, 0, "unexpected clipping");

    // Short sentence stays whole and bit-identical between opening ON and OFF.
    let mut ss_off = m_off
        .start(&make_sentence(short_text), &default_voice(), 1.0)
        .expect("start short off");
    let mut sink_s_off = ChunkSink::new();
    while ss_off.next(&mut sink_s_off).expect("next short off").kind != StepKind::Done {}

    let mut ss_on = m_on
        .start(&make_sentence(short_text), &default_voice(), 1.0)
        .expect("start short on");
    let mut sink_s_on = ChunkSink::new();
    while ss_on.next(&mut sink_s_on).expect("next short on").kind != StepKind::Done {}

    assert_eq!(sink_s_on.chunks.len(), 1);
    assert_eq!(sink_s_on.pcm, sink_s_off.pcm);
}

#[cfg(all(unix, not(target_os = "android")))]
#[test]
fn real_kokoro_simulated_npu_opening_runs_cleanly() {
    let Some(model_dir) = find_real_kokoro_model_dir() else {
        eprintln!("skipping real_kokoro_simulated_npu_opening_runs_cleanly: model missing");
        return;
    };

    let package = siren_core::package::load_package(&model_dir).expect("load kokoro package");
    let model_path = model_dir.join("siren-kokoro-82m-f16.gguf");
    let frontend = KokoroTextFrontend::load_package(&package).expect("load kokoro frontend");

    let sim = siren_hexagon::HostSimTransport::open_default().expect("open host-sim");
    let owner = Arc::new(
        siren_hexagon::NpuOwner::new(Box::new(sim), Duration::from_secs(300)).expect("npu owner"),
    );
    owner.init_dsp_once().expect("init dsp");
    let voice_ids: Vec<&str> = package.voices.iter().map(|v| v.id.as_str()).collect();
    let npu_runner = Arc::new(
        siren_families::kokoro::NpuStageRunner::load_from_path(&model_path, &voice_ids, owner, 2)
            .expect("load NpuStageRunner"),
    );
    let info = ModelInfo::from_package(
        &package,
        npu_runner.assets().sample_rate as i32,
        KOKORO_MIN_SPEED,
        KOKORO_MAX_SPEED,
    );

    let text = "The reader compared sizes instead of the first bytes.";
    let sent = make_sentence(text);

    let mut m_off = KokoroEngineModel::new(info.clone(), npu_runner.clone(), frontend.clone())
        .with_opening(KokoroOpeningConfig::disabled());
    let mut s_off = m_off
        .start(&sent, &default_voice(), 1.0)
        .expect("start npu off");
    let mut sink_off = ChunkSink::new();
    while s_off.next(&mut sink_off).expect("next npu off").kind != StepKind::Done {}

    assert!(
        sink_off.pcm.len() > 56 * KOKORO_SAMPLES_PER_FRAME,
        "expected > 56 frames for simulated NPU opening test, got {} samples",
        sink_off.pcm.len()
    );

    let mut m_on = KokoroEngineModel::new(info, npu_runner, frontend)
        .with_opening(KokoroOpeningConfig::enabled_default());
    let mut s_on = m_on
        .start(&sent, &default_voice(), 1.0)
        .expect("start npu on");
    let mut sink_on = ChunkSink::new();
    while s_on.next(&mut sink_on).expect("next npu on").kind != StepKind::Done {}

    let expected_first_chunk = KOKORO_OPENING_DEFAULT_FRAMES * KOKORO_SAMPLES_PER_FRAME
        - KOKORO_OPENING_DEFAULT_CROSSFADE_SAMPLES / 2;
    assert_eq!(sink_on.chunks.len(), 2);
    assert_eq!(sink_on.chunks[0].len(), expected_first_chunk);
    assert_eq!(sink_on.pcm.len(), sink_off.pcm.len());

    let rms_off = (sink_off
        .pcm
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum::<f64>()
        / sink_off.pcm.len() as f64)
        .sqrt();
    let rms_on = (sink_on
        .pcm
        .iter()
        .map(|&s| (s as f64) * (s as f64))
        .sum::<f64>()
        / sink_on.pcm.len() as f64)
        .sqrt();
    let clipped = sink_on
        .pcm
        .iter()
        .filter(|&&s| s == i16::MIN || s == i16::MAX)
        .count();
    let join_max_jump = sink_on.pcm[23700..24300]
        .windows(2)
        .map(|w| (w[1] as i32 - w[0] as i32).abs())
        .max()
        .unwrap_or(0);
    let global_max_jump = sink_off
        .pcm
        .windows(2)
        .map(|w| (w[1] as i32 - w[0] as i32).abs())
        .max()
        .unwrap_or(0);
    eprintln!(
        "real_npu_hostsim_opening: samples={} rms_off={:.1} rms_on={:.1} join_max_jump={} global_max_jump={} clipped={}",
        sink_on.pcm.len(),
        rms_off,
        rms_on,
        join_max_jump,
        global_max_jump,
        clipped
    );
    assert!(
        rms_on > 500.0,
        "opening-on audio unexpectedly quiet: {rms_on}"
    );
    assert!(
        (rms_on / rms_off - 1.0).abs() < 0.15,
        "RMS mismatch: rms_on={rms_on} rms_off={rms_off}"
    );
    assert_eq!(clipped, 0, "unexpected clipping on simulated NPU");
    assert!(
        join_max_jump <= global_max_jump.max(4096),
        "discontinuity at simulated NPU join: join_max_jump={join_max_jump} global_max_jump={global_max_jump}"
    );
}

#[test]
#[ignore = "generates .local/listen/18-kokoro-opening-{off,on}.wav for human comparison"]
fn generate_opening_listen_samples() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let model_dir = find_real_kokoro_model_dir().expect("kokoro model directory missing");
    let para_path = [
        manifest_dir.join("../../.local/scratch/soprano/para.txt"),
        manifest_dir.join("../../../../scratch/soprano/para.txt"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .expect("para.txt missing");
    let listen_dir = [
        manifest_dir.join("../../.local/listen"),
        manifest_dir.join("../../../../listen"),
    ]
    .into_iter()
    .find(|p| p.is_dir())
    .expect(".local/listen directory missing");

    let text = std::fs::read_to_string(&para_path).expect("read para.txt");
    let spans = siren_core::sentences::split_sentences(&text);
    assert!(!spans.is_empty(), "para.txt yielded no sentences");

    let (mut m_off, _) = open_real_cpu_model(&model_dir, 2, KokoroOpeningConfig::disabled());
    let (mut m_on, _) = open_real_cpu_model(&model_dir, 2, KokoroOpeningConfig::enabled_default());
    let sr = m_off.info().sample_rate;
    let voice = default_voice();

    let mut off_all = Vec::new();
    let mut on_all = Vec::new();

    for (idx, span) in spans.iter().enumerate() {
        let sent_text = span.slice(&text);
        let sent = Sentence {
            text: sent_text.to_string(),
            text_start: span.start,
            text_end: span.end,
            segment: idx as i32,
        };

        let mut s_off = m_off.start(&sent, &voice, 1.0).expect("start off");
        let mut sink_off = ChunkSink::new();
        let t_off = Instant::now();
        let mut first_off_ms = None;
        while s_off.next(&mut sink_off).expect("next off").kind != StepKind::Done {
            if first_off_ms.is_none() && !sink_off.pcm.is_empty() {
                first_off_ms = Some(t_off.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let total_off_ms = t_off.elapsed().as_secs_f64() * 1000.0;

        let mut s_on = m_on.start(&sent, &voice, 1.0).expect("start on");
        let mut sink_on = ChunkSink::new();
        let t_on = Instant::now();
        let mut first_on_ms = None;
        while s_on.next(&mut sink_on).expect("next on").kind != StepKind::Done {
            if first_on_ms.is_none() && !sink_on.pcm.is_empty() {
                first_on_ms = Some(t_on.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let total_on_ms = t_on.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(
            sink_on.pcm.len(),
            sink_off.pcm.len(),
            "S{idx} length mismatch"
        );
        let join_jump = if sink_on.pcm.len() > 24300 {
            sink_on.pcm[23700..24300]
                .windows(2)
                .map(|w| (w[1] as i32 - w[0] as i32).abs())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let off_join_jump = if sink_off.pcm.len() > 24300 {
            sink_off.pcm[23700..24300]
                .windows(2)
                .map(|w| (w[1] as i32 - w[0] as i32).abs())
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let n_frames = sink_off.pcm.len() / KOKORO_SAMPLES_PER_FRAME;
        let first_off = first_off_ms.unwrap_or(total_off_ms);
        let first_on = first_on_ms.unwrap_or(total_on_ms);
        eprintln!(
            "S{idx}: frames={n_frames} samples={} chunks_on={} first_off={first_off:.1}ms first_on={first_on:.1}ms ({:.2}x) total_off={total_off_ms:.1}ms total_on={total_on_ms:.1}ms join_jump_on={join_jump} join_jump_off={off_join_jump}",
            sink_off.pcm.len(),
            sink_on.chunks.len(),
            first_off / first_on.max(0.001)
        );

        off_all.extend_from_slice(&sink_off.pcm);
        on_all.extend_from_slice(&sink_on.pcm);
    }

    let off_path = listen_dir.join("18-kokoro-opening-off.wav");
    let on_path = listen_dir.join("19-kokoro-opening-on.wav");
    siren_core::wav::write_pcm16_wav_file(&off_path, &off_all, sr).expect("write off wav");
    siren_core::wav::write_pcm16_wav_file(&on_path, &on_all, sr).expect("write on wav");
    eprintln!(
        "wrote {} ({} samples) and {} ({} samples)",
        off_path.display(),
        off_all.len(),
        on_path.display(),
        on_all.len()
    );
}
