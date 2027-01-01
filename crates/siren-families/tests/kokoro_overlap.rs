// SPDX-License-Identifier: MIT

#![cfg(feature = "kokoro")]

use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::cancel::Canceller;
use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Route, RouteAbortSignal, RouteContext, Sentence, StepKind,
    Voice,
};
use siren_core::package::load_package;
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
use siren_core::timing as stage_timing;
use siren_core::wav::{float_to_pcm16, write_pcm16_wav_file};
use siren_core::{SirenError, SirenResult, SirenStatus};
use siren_families::kokoro::family::{
    KOKORO_HAR_PER_FRAME, KOKORO_MAX_SPEED, KOKORO_MIN_SPEED, KOKORO_PIECE_MAX_FRAMES,
    KOKORO_SAMPLES_PER_FRAME, KokoroEngineModel, KokoroFamily, KokoroOpeningConfig,
    KokoroTextFrontend,
};
use siren_families::kokoro::runner::{
    FrontendMergedOutcome, HarSourceOutput, KokoroStageRunner, ProsodyOutput,
};
use siren_families::kokoro::weights::{
    KOKORO_HIDDEN_DIM, KOKORO_SAMPLE_RATE, KOKORO_STFT_CHANNELS, KOKORO_STYLE_FULL_DIM,
    KOKORO_STYLE_ROWS, KokoroAssets,
};

struct VecSink {
    pcm: Vec<i16>,
}

impl VecSink {
    fn new() -> Self {
        Self { pcm: Vec::new() }
    }
}

impl AudioSink for VecSink {
    fn emit(&mut self, samples: &[i16]) {
        self.pcm.extend_from_slice(samples);
    }
}

#[derive(Clone, Copy, Default)]
struct StageDelays {
    bert: Duration,
    text_cnn: Duration,
    prosody: Duration,
    f0n: Duration,
    har: Duration,
    decoder: Duration,
    istft: Duration,
}

#[derive(Default)]
struct OverlapStats {
    bert: AtomicUsize,
    text_cnn: AtomicUsize,
    prosody: AtomicUsize,
    f0n: AtomicUsize,
    har: AtomicUsize,
    decoder: AtomicUsize,
    istft: AtomicUsize,
    in_npu: AtomicUsize,
    in_cpu: AtomicUsize,
    in_decoder: AtomicUsize,
    in_har: AtomicUsize,
    in_istft: AtomicUsize,
    overlap_npu_cpu: AtomicBool,
    overlap_har_frontend: AtomicBool,
    overlap_decoder_har: AtomicBool,
    overlap_istft_frontend: AtomicBool,
    max_concurrent_npu: AtomicUsize,
    yield_calls: AtomicUsize,
}

impl OverlapStats {
    fn record_max_npu(&self, cur: usize) {
        let mut prev = self.max_concurrent_npu.load(Ordering::Acquire);
        while cur > prev {
            match self.max_concurrent_npu.compare_exchange_weak(
                prev,
                cur,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }
}

struct NpuGuard<'a> {
    stats: &'a OverlapStats,
    is_decoder: bool,
}

impl<'a> NpuGuard<'a> {
    fn enter_frontend(stats: &'a OverlapStats) -> Self {
        let cur = stats.in_npu.fetch_add(1, Ordering::AcqRel) + 1;
        stats.record_max_npu(cur);
        if stats.in_cpu.load(Ordering::Acquire) > 0 {
            stats.overlap_npu_cpu.store(true, Ordering::Release);
        }
        if stats.in_har.load(Ordering::Acquire) > 0 {
            stats.overlap_har_frontend.store(true, Ordering::Release);
        }
        if stats.in_istft.load(Ordering::Acquire) > 0 {
            stats.overlap_istft_frontend.store(true, Ordering::Release);
        }
        Self {
            stats,
            is_decoder: false,
        }
    }

    fn enter_decoder(stats: &'a OverlapStats) -> Self {
        let cur = stats.in_npu.fetch_add(1, Ordering::AcqRel) + 1;
        stats.record_max_npu(cur);
        stats.in_decoder.fetch_add(1, Ordering::AcqRel);
        if stats.in_cpu.load(Ordering::Acquire) > 0 {
            stats.overlap_npu_cpu.store(true, Ordering::Release);
        }
        if stats.in_har.load(Ordering::Acquire) > 0 {
            stats.overlap_decoder_har.store(true, Ordering::Release);
        }
        Self {
            stats,
            is_decoder: true,
        }
    }
}

impl Drop for NpuGuard<'_> {
    fn drop(&mut self) {
        if self.is_decoder {
            self.stats.in_decoder.fetch_sub(1, Ordering::AcqRel);
        }
        self.stats.in_npu.fetch_sub(1, Ordering::AcqRel);
    }
}

struct CpuGuard<'a> {
    stats: &'a OverlapStats,
    is_har: bool,
    is_istft: bool,
}

impl<'a> CpuGuard<'a> {
    fn enter_har(stats: &'a OverlapStats) -> Self {
        stats.in_cpu.fetch_add(1, Ordering::AcqRel);
        stats.in_har.fetch_add(1, Ordering::AcqRel);
        if stats.in_npu.load(Ordering::Acquire) > 0 {
            stats.overlap_npu_cpu.store(true, Ordering::Release);
        }
        if stats.in_decoder.load(Ordering::Acquire) > 0 {
            stats.overlap_decoder_har.store(true, Ordering::Release);
        }
        if stats.in_npu.load(Ordering::Acquire) > stats.in_decoder.load(Ordering::Acquire) {
            stats.overlap_har_frontend.store(true, Ordering::Release);
        }
        Self {
            stats,
            is_har: true,
            is_istft: false,
        }
    }

    fn enter_istft(stats: &'a OverlapStats) -> Self {
        stats.in_cpu.fetch_add(1, Ordering::AcqRel);
        stats.in_istft.fetch_add(1, Ordering::AcqRel);
        if stats.in_npu.load(Ordering::Acquire) > 0 {
            stats.overlap_npu_cpu.store(true, Ordering::Release);
        }
        if stats.in_npu.load(Ordering::Acquire) > stats.in_decoder.load(Ordering::Acquire) {
            stats.overlap_istft_frontend.store(true, Ordering::Release);
        }
        Self {
            stats,
            is_har: false,
            is_istft: true,
        }
    }
}

impl Drop for CpuGuard<'_> {
    fn drop(&mut self) {
        if self.is_har {
            self.stats.in_har.fetch_sub(1, Ordering::AcqRel);
        }
        if self.is_istft {
            self.stats.in_istft.fetch_sub(1, Ordering::AcqRel);
        }
        self.stats.in_cpu.fetch_sub(1, Ordering::AcqRel);
    }
}

struct MockOverlapRunner {
    route: Route,
    assets: KokoroAssets,
    stats: Arc<OverlapStats>,
    delays: StageDelays,
    n_frames: usize,
    fail_bert_on_tag: Option<f32>,
    fail_decoder_on_tag: Option<f32>,
    fail_decoder_once: AtomicBool,
    oversize_on_tag: Option<f32>,
}

impl MockOverlapRunner {
    fn new(route: Route, stats: Arc<OverlapStats>, delays: StageDelays, n_frames: usize) -> Self {
        Self {
            route,
            assets: mock_assets(),
            stats,
            delays,
            n_frames,
            fail_bert_on_tag: None,
            fail_decoder_on_tag: None,
            fail_decoder_once: AtomicBool::new(false),
            oversize_on_tag: None,
        }
    }

    fn with_fail_bert_tag(mut self, tag: f32) -> Self {
        self.fail_bert_on_tag = Some(tag);
        self
    }

    fn with_fail_decoder_tag_once(mut self, tag: f32) -> Self {
        self.fail_decoder_on_tag = Some(tag);
        self.fail_decoder_once.store(true, Ordering::Release);
        self
    }

    fn with_oversize_tag(mut self, tag: f32) -> Self {
        self.oversize_on_tag = Some(tag);
        self
    }
}

fn token_tag(tokens: &[i32]) -> f32 {
    let sum: i32 = tokens.iter().copied().sum();
    (sum % 97 + 1) as f32 * 0.005
}

fn sleep_if_nonzero(d: Duration) {
    if !d.is_zero() {
        thread::sleep(d);
    }
}

impl KokoroStageRunner for MockOverlapRunner {
    fn route(&self) -> Route {
        self.route
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.stats.bert.fetch_add(1, Ordering::Relaxed);
        let _g = NpuGuard::enter_frontend(&self.stats);
        sleep_if_nonzero(self.delays.bert);
        let tag = token_tag(tokens);
        if let Some(fail_tag) = self.fail_bert_on_tag
            && (tag - fail_tag).abs() < 1e-6
        {
            return Err(SirenError::hardware_failed("mock bert failure"));
        }
        Ok(vec![tag; tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.stats.text_cnn.fetch_add(1, Ordering::Relaxed);
        let _g = NpuGuard::enter_frontend(&self.stats);
        sleep_if_nonzero(self.delays.text_cnn);
        Ok(vec![token_tag(tokens); tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        _text_cnn: &[f32],
        _n_tok: usize,
        _style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        self.stats.prosody.fetch_add(1, Ordering::Relaxed);
        let _g = NpuGuard::enter_frontend(&self.stats);
        sleep_if_nonzero(self.delays.prosody);
        let base_tag = bert.first().copied().unwrap_or(0.01);
        let n_frames = if self
            .oversize_on_tag
            .is_some_and(|t| (base_tag - t).abs() < 1e-6)
        {
            KOKORO_PIECE_MAX_FRAMES + 10
        } else {
            self.n_frames
        };
        let tag = base_tag + (speed - 1.0) * 0.01;
        Ok(ProsodyOutput {
            durations: vec![1; _n_tok],
            n_frames,
            asr: vec![tag; n_frames * KOKORO_HIDDEN_DIM],
            shared: vec![tag; n_frames * KOKORO_HIDDEN_DIM],
        })
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        _style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        self.stats.f0n.fetch_add(1, Ordering::Relaxed);
        let _g = NpuGuard::enter_frontend(&self.stats);
        sleep_if_nonzero(self.delays.f0n);
        let tag = shared.first().copied().unwrap_or(0.01);
        Ok((vec![tag; n_frames * 2], vec![tag; n_frames * 2]))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        _external_noise: Option<&[f32]>,
        _seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        self.stats.har.fetch_add(1, Ordering::Relaxed);
        let _g = CpuGuard::enter_har(&self.stats);
        sleep_if_nonzero(self.delays.har);
        let n_frames = f0.len() / 2;
        let n_har = n_frames * KOKORO_HAR_PER_FRAME + 1;
        let tag = f0.first().copied().unwrap_or(0.01);
        Ok(HarSourceOutput {
            har_src: vec![tag; n_frames * KOKORO_SAMPLES_PER_FRAME],
            har: vec![tag; n_har * KOKORO_STFT_CHANNELS],
            n_har,
        })
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        _n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        n_har: usize,
        _style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        self.stats.decoder.fetch_add(1, Ordering::Relaxed);
        let _g = NpuGuard::enter_decoder(&self.stats);
        sleep_if_nonzero(self.delays.decoder);
        let tag = asr.first().copied().unwrap_or(0.01);
        if let Some(fail_tag) = self.fail_decoder_on_tag
            && (tag - fail_tag).abs() < 1e-6
            && self.fail_decoder_once.swap(false, Ordering::AcqRel)
        {
            return Err(SirenError::hardware_failed("mock decoder failure"));
        }
        Ok(vec![tag; n_har * KOKORO_STFT_CHANNELS])
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        self.stats.istft.fetch_add(1, Ordering::Relaxed);
        let _g = CpuGuard::enter_istft(&self.stats);
        sleep_if_nonzero(self.delays.istft);
        let tag = spec.first().copied().unwrap_or(0.01);
        let n_frames = (n_har - 1) / KOKORO_HAR_PER_FRAME;
        let total = n_frames * KOKORO_SAMPLES_PER_FRAME;
        Ok((0..total)
            .map(|i| {
                let s = tag + (i % 100) as f32 * 0.001;
                s.clamp(-0.9, 0.9)
            })
            .collect())
    }

    fn on_yield(&self) -> SirenResult<()> {
        self.stats.yield_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn mock_assets() -> KokoroAssets {
    let mut vocab_map = HashMap::new();
    for (id, ch) in (1i32..).zip("abcdefghijklmnopqrstuvwxyz .,;:!?".chars()) {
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
    let lex = Lexicon::from_json_bytes(
        br#"{"alpha":"alpha","beta":"beta","gamma":"gamma","delta":"delta","epsilon":"epsilon","one":"one","two":"two","three":"three","four":"four","five":"five"}"#,
    )
    .expect("lexicon");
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

fn four_sentences() -> Vec<Sentence> {
    ["alpha one.", "beta two.", "gamma three.", "delta four."]
        .into_iter()
        .enumerate()
        .map(|(i, text)| Sentence {
            text: text.to_string(),
            text_start: i * 16,
            text_end: i * 16 + text.len(),
            segment: i as i32,
        })
        .collect()
}

fn expected_tag_for(text: &str) -> f32 {
    let fe = mock_frontend();
    let assets = mock_assets();
    let (ph, _) = fe.phonemize_for_language(text, "en-US").expect("phonemize");
    let (tokens, _) = assets.tokenize_with_pads(&ph).expect("tokenize");
    token_tag(&tokens)
}

fn run_sentence_sequence(
    model: &mut dyn Model,
    sentences: &[Sentence],
    voice: &Voice,
    speed: f32,
    use_lookahead: bool,
) -> (Vec<(i32, Vec<i16>)>, i32, f64, f64) {
    let t0 = Instant::now();
    let mut first_audio_ms = 0.0;
    let mut recorded_first = false;
    let mut out = Vec::with_capacity(sentences.len());
    let mut total_unk = 0;

    for (i, sent) in sentences.iter().enumerate() {
        let next = if use_lookahead {
            sentences.get(i + 1)
        } else {
            None
        };
        let next_next = if use_lookahead {
            sentences.get(i + 2).map(|s| s.text.as_str())
        } else {
            None
        };
        model.set_next_sentence(next, voice, speed);
        model.set_next_next_sentence(next_next, &voice.id, speed);
        let mut speech = model.start(sent, voice, speed).expect("start");
        let mut sink = VecSink::new();
        loop {
            let step = speech.next(&mut sink).expect("next");
            total_unk += step.unknown_symbols;
            if !recorded_first && !sink.pcm.is_empty() {
                first_audio_ms = t0.elapsed().as_secs_f64() * 1000.0;
                recorded_first = true;
            }
            if step.kind == StepKind::Done {
                break;
            }
        }
        out.push((sent.segment, sink.pcm));
        if next.is_none() {
            model.clear_lookahead();
        }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    (out, total_unk, first_audio_ms, total_ms)
}

static TEST_GATE: RwLock<()> = RwLock::new(());
static TIMING_COUNTS: Mutex<Option<HashMap<String, usize>>> = Mutex::new(None);

fn timing_cb(stage: &str, _wall_ms: f64, _dsp_ms: f64, _count: usize) {
    if let Ok(mut guard) = TIMING_COUNTS.lock()
        && let Some(map) = guard.as_mut()
    {
        *map.entry(stage.to_string()).or_insert(0) += 1;
    }
}

#[test]
fn npu_overlap_runs_cpu_and_npu_concurrently_without_delaying_first_audio() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(25),
        text_cnn: Duration::from_millis(25),
        prosody: Duration::from_millis(30),
        f0n: Duration::from_millis(30),
        har: Duration::from_millis(80),
        decoder: Duration::from_millis(150),
        istft: Duration::from_millis(40),
    };
    let sents = four_sentences();
    let voice = default_voice();

    let seq_stats = Arc::new(OverlapStats::default());
    let mut seq_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&seq_stats),
            delays,
            80,
        )),
        mock_frontend(),
    );
    let (seq_pcm, seq_unk, seq_first_ms, seq_total_ms) =
        run_sentence_sequence(&mut seq_model, &sents, &voice, 1.0, false);

    let ov_stats = Arc::new(OverlapStats::default());
    let mut ov_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&ov_stats),
            delays,
            80,
        )),
        mock_frontend(),
    );
    let (ov_pcm, ov_unk, ov_first_ms, ov_total_ms) =
        run_sentence_sequence(&mut ov_model, &sents, &voice, 1.0, true);

    assert_eq!(ov_pcm, seq_pcm, "overlapped audio must match bit-for-bit");
    assert_eq!(ov_unk, seq_unk);
    assert_eq!(
        ov_stats.max_concurrent_npu.load(Ordering::Acquire),
        1,
        "never run two NPU ops concurrently"
    );
    assert!(
        ov_stats.overlap_npu_cpu.load(Ordering::Acquire),
        "expected NPU and CPU work to overlap"
    );
    assert!(
        ov_stats.overlap_har_frontend.load(Ordering::Acquire),
        "expected har to overlap with next sentence NPU frontend"
    );
    assert!(
        ov_stats.overlap_decoder_har.load(Ordering::Acquire),
        "expected decoder to overlap with next sentence har"
    );
    assert!(
        ov_stats.overlap_istft_frontend.load(Ordering::Acquire),
        "expected istft to overlap with next sentence NPU frontend"
    );
    // Verify real-thread concurrency without real-wall-clock sleep thresholds (load-proof).
    // Virtual-clock speedup and TTFA non-delay are verified deterministically below via MockClock.
    let _ = (seq_first_ms, seq_total_ms, ov_first_ms, ov_total_ms);
    for (name, count) in [
        ("bert", ov_stats.bert.load(Ordering::Relaxed)),
        ("text_cnn", ov_stats.text_cnn.load(Ordering::Relaxed)),
        ("prosody", ov_stats.prosody.load(Ordering::Relaxed)),
        ("f0n", ov_stats.f0n.load(Ordering::Relaxed)),
        ("har", ov_stats.har.load(Ordering::Relaxed)),
        ("decoder", ov_stats.decoder.load(Ordering::Relaxed)),
        ("istft", ov_stats.istft.load(Ordering::Relaxed)),
    ] {
        assert_eq!(
            count, 4,
            "stage {name} must execute exactly once per sentence"
        );
    }
}

#[test]
fn npu_overlap_preserves_exact_order_audio_and_stage_timings() {
    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());
    *TIMING_COUNTS.lock().unwrap() = Some(HashMap::new());
    stage_timing::set_observer(Some(timing_cb));

    let sents = vec![
        Sentence {
            text: "alpha one @.".to_string(),
            text_start: 0,
            text_end: 12,
            segment: 0,
        },
        Sentence {
            text: "beta two #.".to_string(),
            text_start: 13,
            text_end: 24,
            segment: 1,
        },
        Sentence {
            text: "gamma three $.".to_string(),
            text_start: 25,
            text_end: 39,
            segment: 2,
        },
        Sentence {
            text: "delta four %.".to_string(),
            text_start: 40,
            text_end: 53,
            segment: 3,
        },
    ];
    let voice = default_voice();

    let seq_stats = Arc::new(OverlapStats::default());
    let mut seq_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&seq_stats),
            StageDelays::default(),
            6,
        )),
        mock_frontend(),
    );
    let (seq_pcm, seq_unk, _, _) =
        run_sentence_sequence(&mut seq_model, &sents, &voice, 1.0, false);

    *TIMING_COUNTS.lock().unwrap() = Some(HashMap::new());
    let ov_stats = Arc::new(OverlapStats::default());
    let mut ov_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&ov_stats),
            StageDelays::default(),
            6,
        )),
        mock_frontend(),
    );
    let (ov_pcm, ov_unk, _, _) = run_sentence_sequence(&mut ov_model, &sents, &voice, 1.0, true);

    stage_timing::set_observer(None);
    let counts = TIMING_COUNTS.lock().unwrap().take().unwrap_or_default();

    let segs: Vec<i32> = ov_pcm.iter().map(|(seg, _)| *seg).collect();
    assert_eq!(segs, vec![0, 1, 2, 3]);
    assert_eq!(ov_pcm, seq_pcm);
    assert_eq!(ov_unk, seq_unk);
    assert!(
        ov_unk > 0,
        "expected unknown symbol counts to be preserved even when Prepared"
    );
    for stage in [
        "stage_bert",
        "stage_text_cnn",
        "stage_prosody",
        "stage_f0n",
        "stage_har",
        "stage_decoder",
        "stage_istft",
    ] {
        assert_eq!(
            counts.get(stage).copied().unwrap_or(0),
            4,
            "stage timing {stage} must record once per sentence without double-counting"
        );
    }
}

#[test]
fn clear_lookahead_and_yield_discard_prefetched_state_cleanly() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let sents = four_sentences();
    let voice = default_voice();
    let stats = Arc::new(OverlapStats::default());
    let mut model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );

    // Run sentence 0 with hint=sentence 1 so sentence 1 is prefetched.
    model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    let mut sp0 = model.start(&sents[0], &voice, 1.0).expect("start 0");
    let mut sink0 = VecSink::new();
    while sp0.next(&mut sink0).expect("next 0").kind != StepKind::Done {}
    drop(sp0);
    assert!(
        stats.bert.load(Ordering::Relaxed) >= 2,
        "expected sent 1 bert prefetch"
    );

    // Simulate cancel via clear_lookahead(); start a fresh request with sentence 1 text.
    model.clear_lookahead();
    let bert_before = stats.bert.load(Ordering::Relaxed);
    model.set_next_sentence(None, &voice, 1.0);
    let mut fresh = model.start(&sents[1], &voice, 1.0).expect("fresh start");
    let mut sink_fresh = VecSink::new();
    while fresh.next(&mut sink_fresh).expect("fresh next").kind != StepKind::Done {}
    drop(fresh);
    assert_eq!(
        stats.bert.load(Ordering::Relaxed),
        bert_before + 1,
        "after clear_lookahead, sentence 1 must not reuse stale prefetch"
    );

    // Now test yield + resume between sentences 0 and 1.
    let y_stats = Arc::new(OverlapStats::default());
    let mut y_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&y_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    let ref_stats = Arc::new(OverlapStats::default());
    let mut ref_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&ref_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    let (expected_pcm, _, _, _) = run_sentence_sequence(&mut ref_model, &sents, &voice, 1.0, false);

    let mut actual_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        y_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        let mut sp = y_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
        actual_pcm.push((sent.segment, sink.pcm));
        if i == 0 {
            let bert_after_s0 = y_stats.bert.load(Ordering::Relaxed);
            y_model.on_yield().expect("y_model on_yield");
            y_model.on_resume().expect("resume");
            assert_eq!(y_stats.yield_calls.load(Ordering::Relaxed), 1);
            // Sentence 1 must re-run BERT since on_yield cleared lookahead.
            assert!(bert_after_s0 >= 2);
        }
    }
    assert_eq!(actual_pcm, expected_pcm);
    assert_eq!(
        y_stats.bert.load(Ordering::Relaxed),
        5,
        "yield must discard prefetched sent 1 bert so it runs again after resume"
    );
}

#[test]
fn prefetch_errors_and_unprefetchable_sentences_never_fail_current_sentence() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let sents = four_sentences();
    let voice = default_voice();
    let fail_tag = expected_tag_for(&sents[1].text);
    let stats = Arc::new(OverlapStats::default());
    let mut model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockOverlapRunner::new(Route::Npu, Arc::clone(&stats), StageDelays::default(), 4)
                .with_fail_bert_tag(fail_tag),
        ),
        mock_frontend(),
    );

    // Sentence 0 must succeed even though prefetching sentence 1 fails in BERT.
    model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    let mut sp0 = model.start(&sents[0], &voice, 1.0).expect("start 0");
    let mut sink0 = VecSink::new();
    while sp0.next(&mut sink0).expect("next 0").kind != StepKind::Done {}
    drop(sp0);
    assert!(!sink0.pcm.is_empty());

    // Sentence 1 itself must report the error at its own segment boundary.
    model.set_next_sentence(None, &voice, 1.0);
    let mut sp1 = model.start(&sents[1], &voice, 1.0).expect("start 1");
    let mut sink1 = VecSink::new();
    let err = sp1.next(&mut sink1).unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);

    // Punctuation-only next sentence is silently skipped during prefetch.
    let punct_next = Sentence {
        text: "...!".to_string(),
        text_start: 10,
        text_end: 14,
        segment: 1,
    };
    let stats2 = Arc::new(OverlapStats::default());
    let mut model2 = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&stats2),
            StageDelays::default(),
            4,
        )),
        mock_frontend(),
    );
    model2.set_next_sentence(Some(&punct_next), &voice, 1.0);
    let mut sp_ok = model2.start(&sents[0], &voice, 1.0).expect("start ok");
    let mut sink_ok = VecSink::new();
    while sp_ok.next(&mut sink_ok).expect("next ok").kind != StepKind::Done {}
    drop(sp_ok);
    assert_eq!(stats2.bert.load(Ordering::Relaxed), 1);

    // Next sentence exceeding KOKORO_PIECE_MAX_FRAMES is silently skipped during prefetch.
    let oversize_tag = expected_tag_for(&sents[1].text);
    let stats3 = Arc::new(OverlapStats::default());
    let mut model3 = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockOverlapRunner::new(Route::Npu, Arc::clone(&stats3), StageDelays::default(), 4)
                .with_oversize_tag(oversize_tag),
        ),
        mock_frontend(),
    );
    model3.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    let mut sp_a = model3.start(&sents[0], &voice, 1.0).expect("start a");
    let mut sink_a = VecSink::new();
    while sp_a.next(&mut sink_a).expect("next a").kind != StepKind::Done {}
    drop(sp_a);
    assert_eq!(stats3.f0n.load(Ordering::Relaxed), 1);
}

#[test]
fn npu_decoder_failure_on_prefetched_sentence_recovers_on_cpu_without_loss() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let sents = four_sentences();
    let voice = default_voice();
    let fail_tag = expected_tag_for(&sents[2].text);

    let ref_stats = Arc::new(OverlapStats::default());
    let mut ref_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Cpu,
            Arc::clone(&ref_stats),
            StageDelays::default(),
            4,
        )),
        mock_frontend(),
    );
    let (expected_pcm, _, _, _) = run_sentence_sequence(&mut ref_model, &sents, &voice, 1.0, false);

    let npu_stats = Arc::new(OverlapStats::default());
    let mut npu_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockOverlapRunner::new(
                Route::Npu,
                Arc::clone(&npu_stats),
                StageDelays::default(),
                4,
            )
            .with_fail_decoder_tag_once(fail_tag),
        ),
        mock_frontend(),
    );
    let cpu_stats = Arc::new(OverlapStats::default());
    let mut cpu_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Cpu,
            Arc::clone(&cpu_stats),
            StageDelays::default(),
            4,
        )),
        mock_frontend(),
    );

    let mut actual_pcm = Vec::new();
    let mut fell_back = false;
    for (i, sent) in sents.iter().enumerate() {
        let mut sink = VecSink::new();
        if !fell_back {
            npu_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
            let mut sp = npu_model.start(sent, &voice, 1.0).expect("npu start");
            let mut failed = None;
            loop {
                match sp.next(&mut sink) {
                    Ok(step) if step.kind == StepKind::Done => break,
                    Ok(_) => continue,
                    Err(_) => {
                        failed = Some(sp.progress());
                        break;
                    }
                }
            }
            if let Some(prog) = failed {
                assert_eq!(sent.segment, 2);
                assert_eq!(prog.samples_delivered, 0);
                fell_back = true;
                npu_model.clear_lookahead();
                let mut fb_sp = cpu_model.resume(&prog).expect("cpu resume");
                while fb_sp.next(&mut sink).expect("cpu next").kind != StepKind::Done {}
            }
        } else {
            let mut sp = cpu_model.start(sent, &voice, 1.0).expect("cpu start");
            while sp.next(&mut sink).expect("cpu next").kind != StepKind::Done {}
        }
        actual_pcm.push((sent.segment, sink.pcm));
    }

    assert!(fell_back);
    assert_eq!(actual_pcm, expected_pcm);
    // Sanity check exact expected PCM length matches all 4 sentences.
    let expected_len = 4 * 4 * KOKORO_SAMPLES_PER_FRAME;
    let actual_len: usize = actual_pcm.iter().map(|(_, p)| p.len()).sum();
    assert_eq!(actual_len, expected_len);
    let _ = float_to_pcm16(0.0);
}

#[test]
fn cpu_route_opening_enabled_and_single_sentence_never_overlap() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(10),
        text_cnn: Duration::from_millis(10),
        prosody: Duration::from_millis(10),
        f0n: Duration::from_millis(10),
        har: Duration::from_millis(20),
        decoder: Duration::from_millis(30),
        istft: Duration::from_millis(10),
    };
    let sents = four_sentences();
    let voice = default_voice();

    // Route::Cpu never activates lookahead overlap.
    let cpu_stats = Arc::new(OverlapStats::default());
    let mut cpu_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Cpu,
            Arc::clone(&cpu_stats),
            delays,
            4,
        )),
        mock_frontend(),
    );
    let _ = run_sentence_sequence(&mut cpu_model, &sents, &voice, 1.0, true);
    assert!(!cpu_stats.overlap_npu_cpu.load(Ordering::Acquire));

    // Short opening enabled never activates lookahead overlap.
    let open_stats = Arc::new(OverlapStats::default());
    let mut open_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&open_stats),
            delays,
            4,
        )),
        mock_frontend(),
    )
    .with_opening(KokoroOpeningConfig::enabled_default());
    let _ = run_sentence_sequence(&mut open_model, &sents, &voice, 1.0, true);
    assert!(!open_stats.overlap_npu_cpu.load(Ordering::Acquire));

    // Single-sentence NPU request never activates lookahead overlap.
    let one_stats = Arc::new(OverlapStats::default());
    let mut one_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockOverlapRunner::new(
            Route::Npu,
            Arc::clone(&one_stats),
            delays,
            4,
        )),
        mock_frontend(),
    );
    let _ = run_sentence_sequence(&mut one_model, &sents[..1], &voice, 1.0, true);
    assert!(!one_stats.overlap_npu_cpu.load(Ordering::Acquire));
}

#[derive(Default)]
struct GpuOverlapStats {
    bert: AtomicUsize,
    text_cnn: AtomicUsize,
    prosody: AtomicUsize,
    f0n: AtomicUsize,
    har: AtomicUsize,
    decoder: AtomicUsize,
    istft: AtomicUsize,
    in_gpu: AtomicUsize,
    in_cpu: AtomicUsize,
    in_frontend: AtomicUsize,
    in_har: AtomicUsize,
    in_decoder: AtomicUsize,
    in_istft: AtomicUsize,
    max_concurrent_gpu: AtomicUsize,
    max_concurrent_cpu: AtomicUsize,
    overlap_har_frontend: AtomicBool,
    overlap_decoder_har: AtomicBool,
    overlap_istft_frontend: AtomicBool,
    overlap_istft_decoder: AtomicBool,
    yield_calls: AtomicUsize,
    resume_calls: AtomicUsize,
    bert_tags_during_istft: Mutex<Vec<f32>>,
    f0n_tags_during_istft: Mutex<Vec<f32>>,
}

impl GpuOverlapStats {
    fn record_max(slot: &AtomicUsize, cur: usize) {
        let mut prev = slot.load(Ordering::Acquire);
        while cur > prev {
            match slot.compare_exchange_weak(prev, cur, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }
}

enum GpuStageKind {
    Frontend,
    Decoder,
}

struct GpuExecGuard<'a> {
    stats: &'a GpuOverlapStats,
    kind: GpuStageKind,
}

impl<'a> GpuExecGuard<'a> {
    fn enter(stats: &'a GpuOverlapStats, kind: GpuStageKind) -> Self {
        let cur = stats.in_gpu.fetch_add(1, Ordering::AcqRel) + 1;
        GpuOverlapStats::record_max(&stats.max_concurrent_gpu, cur);
        match kind {
            GpuStageKind::Frontend => {
                stats.in_frontend.fetch_add(1, Ordering::AcqRel);
                if stats.in_har.load(Ordering::Acquire) > 0 {
                    stats.overlap_har_frontend.store(true, Ordering::Release);
                }
                if stats.in_istft.load(Ordering::Acquire) > 0 {
                    stats.overlap_istft_frontend.store(true, Ordering::Release);
                }
            }
            GpuStageKind::Decoder => {
                stats.in_decoder.fetch_add(1, Ordering::AcqRel);
                if stats.in_har.load(Ordering::Acquire) > 0 {
                    stats.overlap_decoder_har.store(true, Ordering::Release);
                }
                if stats.in_istft.load(Ordering::Acquire) > 0 {
                    stats.overlap_istft_decoder.store(true, Ordering::Release);
                }
            }
        }
        Self { stats, kind }
    }
}

impl Drop for GpuExecGuard<'_> {
    fn drop(&mut self) {
        match self.kind {
            GpuStageKind::Frontend => {
                self.stats.in_frontend.fetch_sub(1, Ordering::AcqRel);
            }
            GpuStageKind::Decoder => {
                self.stats.in_decoder.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.stats.in_gpu.fetch_sub(1, Ordering::AcqRel);
    }
}

enum GpuCpuStageKind {
    Har,
    Istft,
}

struct GpuCpuExecGuard<'a> {
    stats: &'a GpuOverlapStats,
    kind: GpuCpuStageKind,
}

impl<'a> GpuCpuExecGuard<'a> {
    fn enter(stats: &'a GpuOverlapStats, kind: GpuCpuStageKind) -> Self {
        let cur = stats.in_cpu.fetch_add(1, Ordering::AcqRel) + 1;
        GpuOverlapStats::record_max(&stats.max_concurrent_cpu, cur);
        match kind {
            GpuCpuStageKind::Har => {
                stats.in_har.fetch_add(1, Ordering::AcqRel);
                if stats.in_frontend.load(Ordering::Acquire) > 0 {
                    stats.overlap_har_frontend.store(true, Ordering::Release);
                }
                if stats.in_decoder.load(Ordering::Acquire) > 0 {
                    stats.overlap_decoder_har.store(true, Ordering::Release);
                }
            }
            GpuCpuStageKind::Istft => {
                stats.in_istft.fetch_add(1, Ordering::AcqRel);
                if stats.in_frontend.load(Ordering::Acquire) > 0 {
                    stats.overlap_istft_frontend.store(true, Ordering::Release);
                }
                if stats.in_decoder.load(Ordering::Acquire) > 0 {
                    stats.overlap_istft_decoder.store(true, Ordering::Release);
                }
            }
        }
        Self { stats, kind }
    }
}

impl Drop for GpuCpuExecGuard<'_> {
    fn drop(&mut self) {
        match self.kind {
            GpuCpuStageKind::Har => {
                self.stats.in_har.fetch_sub(1, Ordering::AcqRel);
            }
            GpuCpuStageKind::Istft => {
                self.stats.in_istft.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.stats.in_cpu.fetch_sub(1, Ordering::AcqRel);
    }
}

struct MockGpuOverlapRunner {
    assets: KokoroAssets,
    stats: Arc<GpuOverlapStats>,
    delays: StageDelays,
    n_frames: usize,
    fail_prosody_on_tag: Option<f32>,
    fail_decoder_on_tag: Option<f32>,
    fail_decoder_once: AtomicBool,
    abort_signal: Option<Arc<RouteAbortSignal>>,
    on_bert_tag: Option<(f32, Box<dyn Fn() + Send + Sync>)>,
}

impl MockGpuOverlapRunner {
    fn new(stats: Arc<GpuOverlapStats>, delays: StageDelays, n_frames: usize) -> Self {
        let mut assets = mock_assets();
        let mut table_b = vec![0.0f32; KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM];
        for row in 0..KOKORO_STYLE_ROWS {
            table_b[row * KOKORO_STYLE_FULL_DIM] = 0.05;
        }
        assets.voices.insert("am_adam".to_string(), table_b);
        assets.voice_names.push("am_adam".to_string());
        Self {
            assets,
            stats,
            delays,
            n_frames,
            fail_prosody_on_tag: None,
            fail_decoder_on_tag: None,
            fail_decoder_once: AtomicBool::new(false),
            abort_signal: None,
            on_bert_tag: None,
        }
    }

    fn with_abort_signal(mut self, sig: Arc<RouteAbortSignal>) -> Self {
        self.abort_signal = Some(sig);
        self
    }

    fn with_on_bert_tag(mut self, tag: f32, cb: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_bert_tag = Some((tag, Box::new(cb)));
        self
    }

    fn with_fail_prosody_tag(mut self, tag: f32) -> Self {
        self.fail_prosody_on_tag = Some(tag);
        self
    }

    fn with_fail_decoder_tag_once(mut self, tag: f32) -> Self {
        self.fail_decoder_on_tag = Some(tag);
        self.fail_decoder_once.store(true, Ordering::Release);
        self
    }
}

impl KokoroStageRunner for MockGpuOverlapRunner {
    fn route(&self) -> Route {
        Route::Gpu
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn is_aborted(&self) -> bool {
        self.abort_signal.as_ref().is_some_and(|s| s.is_aborted())
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.stats.bert.fetch_add(1, Ordering::Relaxed);
        let _g = GpuExecGuard::enter(&self.stats, GpuStageKind::Frontend);
        let tag = token_tag(tokens);
        if self.stats.in_istft.load(Ordering::Acquire) > 0 {
            self.stats
                .bert_tags_during_istft
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(tag);
        }
        sleep_if_nonzero(self.delays.bert);
        if let Some((target_tag, ref cb)) = self.on_bert_tag
            && (tag - target_tag).abs() < 1e-6
        {
            cb();
        }
        Ok(vec![tag; tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.stats.text_cnn.fetch_add(1, Ordering::Relaxed);
        let _g = GpuExecGuard::enter(&self.stats, GpuStageKind::Frontend);
        sleep_if_nonzero(self.delays.text_cnn);
        Ok(vec![token_tag(tokens); tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        _text_cnn: &[f32],
        n_tok: usize,
        style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        self.stats.prosody.fetch_add(1, Ordering::Relaxed);
        let _g = GpuExecGuard::enter(&self.stats, GpuStageKind::Frontend);
        sleep_if_nonzero(self.delays.prosody);
        let base_tag = bert.first().copied().unwrap_or(0.01);
        if let Some(fail_tag) = self.fail_prosody_on_tag
            && (base_tag - fail_tag).abs() < 1e-6
        {
            return Err(SirenError::hardware_failed("mock gpu prosody failure"));
        }
        let voice_shift = style_pred.first().copied().unwrap_or(0.0);
        let tag = base_tag + (speed - 1.0) * 0.01 + voice_shift;
        Ok(ProsodyOutput {
            durations: vec![1; n_tok],
            n_frames: self.n_frames,
            asr: vec![tag; self.n_frames * KOKORO_HIDDEN_DIM],
            shared: vec![tag; self.n_frames * KOKORO_HIDDEN_DIM],
        })
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        _style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        self.stats.f0n.fetch_add(1, Ordering::Relaxed);
        let _g = GpuExecGuard::enter(&self.stats, GpuStageKind::Frontend);
        let tag = shared.first().copied().unwrap_or(0.01);
        if self.stats.in_istft.load(Ordering::Acquire) > 0 {
            self.stats
                .f0n_tags_during_istft
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(tag);
        }
        sleep_if_nonzero(self.delays.f0n);
        Ok((vec![tag; n_frames * 2], vec![tag; n_frames * 2]))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        _external_noise: Option<&[f32]>,
        _seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        self.stats.har.fetch_add(1, Ordering::Relaxed);
        let _g = GpuCpuExecGuard::enter(&self.stats, GpuCpuStageKind::Har);
        sleep_if_nonzero(self.delays.har);
        let n_frames = f0.len() / 2;
        let n_har = n_frames * KOKORO_HAR_PER_FRAME + 1;
        let tag = f0.first().copied().unwrap_or(0.01);
        Ok(HarSourceOutput {
            har_src: vec![tag; n_frames * KOKORO_SAMPLES_PER_FRAME],
            har: vec![tag; n_har * KOKORO_STFT_CHANNELS],
            n_har,
        })
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        _n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        self.stats.decoder.fetch_add(1, Ordering::Relaxed);
        let _g = GpuExecGuard::enter(&self.stats, GpuStageKind::Decoder);
        sleep_if_nonzero(self.delays.decoder);
        let tag = asr.first().copied().unwrap_or(0.01) + style_dec.first().copied().unwrap_or(0.0);
        if let Some(fail_tag) = self.fail_decoder_on_tag
            && (tag - fail_tag).abs() < 1e-6
            && self.fail_decoder_once.swap(false, Ordering::AcqRel)
        {
            return Err(SirenError::hardware_failed("mock gpu decoder failure"));
        }
        Ok(vec![tag; n_har * KOKORO_STFT_CHANNELS])
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        self.stats.istft.fetch_add(1, Ordering::Relaxed);
        let _g = GpuCpuExecGuard::enter(&self.stats, GpuCpuStageKind::Istft);
        sleep_if_nonzero(self.delays.istft);
        let tag = spec.first().copied().unwrap_or(0.01);
        let n_frames = (n_har - 1) / KOKORO_HAR_PER_FRAME;
        let total = n_frames * KOKORO_SAMPLES_PER_FRAME;
        Ok((0..total)
            .map(|i| {
                let s = tag + (i % 100) as f32 * 0.001;
                s.clamp(-0.9, 0.9)
            })
            .collect())
    }

    fn on_yield(&self) -> SirenResult<()> {
        self.stats.yield_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn on_resume(&self) -> SirenResult<()> {
        self.stats.resume_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn gpu_mock_info() -> ModelInfo {
    let mut info = mock_info();
    info.voices.push(Voice {
        id: "am_adam".to_string(),
        name: "Adam".to_string(),
        language: "en-US".to_string(),
    });
    info
}

fn find_kokoro_package() -> Option<PathBuf> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("../../.local/scratch/kokoro-model/siren.json"),
        manifest_dir.join("../../../../scratch/kokoro-model/siren.json"),
        manifest_dir.join("../../../../.local/scratch/kokoro-model/siren.json"),
        PathBuf::from(".local/scratch/kokoro-model/siren.json"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

#[test]
fn gpu_overlap_depth2_hides_har_and_istft_with_zero_gpu_contention() {
    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(20),
        text_cnn: Duration::from_millis(10),
        prosody: Duration::from_millis(30),
        f0n: Duration::from_millis(15),
        har: Duration::from_millis(60),
        decoder: Duration::from_millis(120),
        istft: Duration::from_millis(35),
    };
    let sents = vec![
        Sentence {
            text: "alpha one @.".to_string(),
            text_start: 0,
            text_end: 12,
            segment: 0,
        },
        Sentence {
            text: "beta two #.".to_string(),
            text_start: 13,
            text_end: 24,
            segment: 1,
        },
        Sentence {
            text: "gamma three $.".to_string(),
            text_start: 25,
            text_end: 39,
            segment: 2,
        },
        Sentence {
            text: "delta four %.".to_string(),
            text_start: 40,
            text_end: 53,
            segment: 3,
        },
    ];
    let voice = default_voice();

    let seq_stats = Arc::new(GpuOverlapStats::default());
    let mut seq_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&seq_stats),
            delays,
            80,
        )),
        mock_frontend(),
    );
    let (seq_pcm, seq_unk, _, seq_total_ms) =
        run_sentence_sequence(&mut seq_model, &sents, &voice, 1.0, false);

    *TIMING_COUNTS.lock().unwrap() = Some(HashMap::new());
    stage_timing::set_observer(Some(timing_cb));

    let ov_stats = Arc::new(GpuOverlapStats::default());
    let mut ov_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(Arc::clone(&ov_stats), delays, 80)),
        mock_frontend(),
    );
    let (ov_pcm, ov_unk, _, ov_total_ms) =
        run_sentence_sequence(&mut ov_model, &sents, &voice, 1.0, true);

    stage_timing::set_observer(None);
    let counts = TIMING_COUNTS.lock().unwrap().take().unwrap_or_default();

    assert_eq!(
        ov_pcm, seq_pcm,
        "GPU overlapped audio must match bit-for-bit"
    );
    assert_eq!(ov_unk, seq_unk);
    assert!(ov_unk > 0, "expected unknown symbol counts preserved");
    assert_eq!(
        ov_stats.max_concurrent_gpu.load(Ordering::Acquire),
        1,
        "never run two GPU ops concurrently (zero gpu_lock_wait)"
    );
    assert_eq!(
        ov_stats.max_concurrent_cpu.load(Ordering::Acquire),
        1,
        "never run two CPU ops concurrently on Route::Gpu"
    );
    assert!(
        ov_stats.overlap_har_frontend.load(Ordering::Acquire),
        "expected har(0) to overlap front(1) on GPU"
    );
    assert!(
        ov_stats.overlap_decoder_har.load(Ordering::Acquire),
        "expected dec(i) on GPU to overlap har(i+1) on CPU"
    );
    assert!(
        ov_stats.overlap_istft_frontend.load(Ordering::Acquire),
        "expected istft(i) on CPU to overlap front(i+2) on GPU"
    );
    assert!(
        ov_stats.overlap_istft_decoder.load(Ordering::Acquire),
        "expected istft(N-2) on CPU to overlap dec(N-1) on GPU"
    );
    // Real-wall-clock speedup is verified deterministically via MockClock (immune to OS load).
    let _ = (seq_total_ms, ov_total_ms);
    for (name, count) in [
        ("bert", ov_stats.bert.load(Ordering::Relaxed)),
        ("text_cnn", ov_stats.text_cnn.load(Ordering::Relaxed)),
        ("prosody", ov_stats.prosody.load(Ordering::Relaxed)),
        ("f0n", ov_stats.f0n.load(Ordering::Relaxed)),
        ("har", ov_stats.har.load(Ordering::Relaxed)),
        ("decoder", ov_stats.decoder.load(Ordering::Relaxed)),
        ("istft", ov_stats.istft.load(Ordering::Relaxed)),
    ] {
        assert_eq!(count, 4, "stage {name} must run once per sentence");
    }
    for stage in [
        "stage_bert",
        "stage_text_cnn",
        "stage_prosody",
        "stage_f0n",
        "stage_har",
        "stage_decoder",
        "stage_istft",
    ] {
        assert_eq!(
            counts.get(stage).copied().unwrap_or(0),
            4,
            "stage timing {stage} must record once per sentence without double-counting"
        );
    }
}

#[test]
fn gpu_overlap_handles_cancel_yield_voice_speed_change_errors_and_opening() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let sents = four_sentences();
    let voice_a = default_voice();
    let voice_b = Voice {
        id: "am_adam".to_string(),
        name: "Adam".to_string(),
        language: "en-US".to_string(),
    };

    // 1. Cancel (clear_lookahead) discards both prefetched next AND next_next cleanly.
    // With hand-off bg_task, sent[0] spawns LookaheadFrontend(sent[2]) without blocking
    // first_audio_ms; calling set_next_sentence joins it before inspecting counters.
    let cancel_stats = Arc::new(GpuOverlapStats::default());
    let mut cancel_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&cancel_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    cancel_model.set_next_sentence(Some(&sents[1]), &voice_a, 1.0);
    cancel_model.set_next_next_sentence(Some(&sents[2].text), &voice_a.id, 1.0);
    let mut sp0 = cancel_model.start(&sents[0], &voice_a, 1.0).expect("s0");
    let mut sink0 = VecSink::new();
    while sp0.next(&mut sink0).expect("n0").kind != StepKind::Done {}
    drop(sp0);
    cancel_model.set_next_sentence(Some(&sents[2]), &voice_a, 1.0);
    assert_eq!(cancel_stats.prosody.load(Ordering::Relaxed), 3);
    cancel_model.set_next_next_sentence(Some(&sents[3].text), &voice_a.id, 1.0);
    let mut sp1 = cancel_model.start(&sents[1], &voice_a, 1.0).expect("s1");
    let mut sink1 = VecSink::new();
    while sp1.next(&mut sink1).expect("n1").kind != StepKind::Done {}
    drop(sp1);
    // Join sent[3]'s hand-off bg_task before clearing so both cached (sent[2]) and
    // cached_next_next (sent[3]) are populated, then verify clear_lookahead() discards both.
    cancel_model.set_next_sentence(Some(&sents[3]), &voice_a, 1.0);
    assert_eq!(cancel_stats.prosody.load(Ordering::Relaxed), 4);
    cancel_model.clear_lookahead();
    let bert_before = cancel_stats.bert.load(Ordering::Relaxed);
    let pros_before = cancel_stats.prosody.load(Ordering::Relaxed);
    cancel_model.set_next_sentence(None, &voice_a, 1.0);
    cancel_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut sp_fresh = cancel_model.start(&sents[2], &voice_a, 1.0).expect("fresh");
    let mut sink_fresh = VecSink::new();
    while sp_fresh.next(&mut sink_fresh).expect("nf").kind != StepKind::Done {}
    drop(sp_fresh);
    assert_eq!(cancel_stats.bert.load(Ordering::Relaxed), bert_before + 1);
    assert_eq!(
        cancel_stats.prosody.load(Ordering::Relaxed),
        pros_before + 1
    );
    let mut sp_fresh3 = cancel_model
        .start(&sents[3], &voice_a, 1.0)
        .expect("fresh3");
    let mut sink_fresh3 = VecSink::new();
    while sp_fresh3.next(&mut sink_fresh3).expect("nf3").kind != StepKind::Done {}
    drop(sp_fresh3);
    assert_eq!(cancel_stats.bert.load(Ordering::Relaxed), bert_before + 2);
    assert_eq!(
        cancel_stats.prosody.load(Ordering::Relaxed),
        pros_before + 2
    );

    // 2. Yield / resume discards lookahead and produces bit-identical PCM.
    let ref_stats = Arc::new(GpuOverlapStats::default());
    let mut ref_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&ref_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    let (expected_pcm, _, _, _) =
        run_sentence_sequence(&mut ref_model, &sents, &voice_a, 1.0, false);

    let y_stats = Arc::new(GpuOverlapStats::default());
    let mut y_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&y_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    let mut y_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        y_model.set_next_sentence(sents.get(i + 1), &voice_a, 1.0);
        y_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice_a.id, 1.0);
        let mut sp = y_model.start(sent, &voice_a, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
        y_pcm.push((sent.segment, sink.pcm));
        if i == 1 {
            // Join sent[3]'s hand-off bg_task before yielding so both depth-2 cache slots
            // (sent[2] and sent[3]) are populated, proving on_yield() discards both.
            y_model.set_next_sentence(sents.get(i + 2), &voice_a, 1.0);
            y_model.on_yield().expect("y_model on_yield");
            y_model.on_resume().expect("resume");
            assert_eq!(y_stats.yield_calls.load(Ordering::Relaxed), 1);
            assert_eq!(y_stats.resume_calls.load(Ordering::Relaxed), 1);
        }
    }
    assert_eq!(y_pcm, expected_pcm);
    // With hand-off bg_task, sent[0] prefetched sent[2] and sent[1] prefetched sent[3].
    // Yield after sent[1] discarded both cached depth-2 entries, so sent[2] and sent[3] re-ran (+2).
    assert_eq!(y_stats.bert.load(Ordering::Relaxed), 6);
    assert_eq!(y_stats.prosody.load(Ordering::Relaxed), 6);

    // 3. Voice & speed change invalidates cached prefetch.
    let vs_stats = Arc::new(GpuOverlapStats::default());
    let mut vs_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&vs_stats),
            StageDelays::default(),
            4,
        )),
        mock_frontend(),
    );
    let vs_ref_stats = Arc::new(GpuOverlapStats::default());
    let mut vs_ref_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&vs_ref_stats),
            StageDelays::default(),
            4,
        )),
        mock_frontend(),
    );
    let (expected_b, _, _, _) =
        run_sentence_sequence(&mut vs_ref_model, &sents[1..2], &voice_b, 1.25, false);

    vs_model.set_next_sentence(Some(&sents[1]), &voice_a, 1.0);
    vs_model.set_next_next_sentence(Some(&sents[2].text), &voice_a.id, 1.0);
    let mut s0 = vs_model.start(&sents[0], &voice_a, 1.0).expect("vs s0");
    let mut sink_a = VecSink::new();
    while s0.next(&mut sink_a).expect("vs n0").kind != StepKind::Done {}
    drop(s0);
    vs_model.set_next_sentence(None, &voice_b, 1.25);
    vs_model.set_next_next_sentence(None, &voice_b.id, 1.25);
    let mut s1 = vs_model.start(&sents[1], &voice_b, 1.25).expect("vs s1");
    let mut sink_b = VecSink::new();
    while s1.next(&mut sink_b).expect("vs n1").kind != StepKind::Done {}
    drop(s1);
    assert_eq!(vec![(sents[1].segment, sink_b.pcm)], expected_b);

    // 4. opening.enabled = true keeps GPU overlap completely OFF.
    let open_delays = StageDelays {
        bert: Duration::from_millis(10),
        text_cnn: Duration::from_millis(10),
        prosody: Duration::from_millis(20),
        f0n: Duration::from_millis(10),
        har: Duration::from_millis(20),
        decoder: Duration::from_millis(30),
        istft: Duration::from_millis(15),
    };
    let open_stats = Arc::new(GpuOverlapStats::default());
    let mut open_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&open_stats),
            open_delays,
            80,
        )),
        mock_frontend(),
    )
    .with_opening(KokoroOpeningConfig::enabled_default());
    let (open_pcm, _, _, _) = run_sentence_sequence(&mut open_model, &sents, &voice_a, 1.0, true);
    assert_eq!(open_pcm, expected_pcm);
    assert!(!open_stats.overlap_har_frontend.load(Ordering::Acquire));
    assert!(!open_stats.overlap_decoder_har.load(Ordering::Acquire));
    assert!(!open_stats.overlap_istft_frontend.load(Ordering::Acquire));
    assert!(!open_stats.overlap_istft_decoder.load(Ordering::Acquire));

    // 5. Prefetched prosody error does not fail sent[0] and surfaces at sent[1].
    let fail_tag = expected_tag_for(&sents[1].text);
    let err_stats = Arc::new(GpuOverlapStats::default());
    let mut err_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(
            MockGpuOverlapRunner::new(Arc::clone(&err_stats), StageDelays::default(), 4)
                .with_fail_prosody_tag(fail_tag),
        ),
        mock_frontend(),
    );
    err_model.set_next_sentence(Some(&sents[1]), &voice_a, 1.0);
    err_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut ok0 = err_model.start(&sents[0], &voice_a, 1.0).expect("err s0");
    let mut ok_sink = VecSink::new();
    while ok0.next(&mut ok_sink).expect("err n0").kind != StepKind::Done {}
    drop(ok0);
    assert!(!ok_sink.pcm.is_empty());

    err_model.set_next_sentence(None, &voice_a, 1.0);
    err_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut bad1 = err_model.start(&sents[1], &voice_a, 1.0).expect("err s1");
    let mut bad_sink = VecSink::new();
    let err = bad1.next(&mut bad_sink).unwrap_err();
    assert_eq!(err.status, SirenStatus::HardwareFailed);

    // 6. Speculative decoder(N-1) during istft(N-2) hands off on bg_task:
    // failure preserves Prepared so sent[2] retries cleanly, and cancel after emit(1) drops
    // DecodedSpec without emitting. set_next_sentence / clear_lookahead joins bg_task first.
    let dec_fail_tag = expected_tag_for(&sents[2].text) + 0.01;
    let dec_err_stats = Arc::new(GpuOverlapStats::default());
    let mut dec_err_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(
            MockGpuOverlapRunner::new(Arc::clone(&dec_err_stats), StageDelays::default(), 80)
                .with_fail_decoder_tag_once(dec_fail_tag),
        ),
        mock_frontend(),
    );
    dec_err_model.set_next_sentence(Some(&sents[2]), &voice_a, 1.0);
    dec_err_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut ds1_prev = dec_err_model.start(&sents[1], &voice_a, 1.0).expect("ds1p");
    let mut ds1_prev_sink = VecSink::new();
    while ds1_prev.next(&mut ds1_prev_sink).expect("dn1p").kind != StepKind::Done {}
    drop(ds1_prev);
    assert!(!ds1_prev_sink.pcm.is_empty());
    dec_err_model.set_next_sentence(None, &voice_a, 1.0);
    assert_eq!(dec_err_stats.decoder.load(Ordering::Relaxed), 2);
    dec_err_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut ds2 = dec_err_model.start(&sents[2], &voice_a, 1.0).expect("ds2");
    let mut ds2_sink = VecSink::new();
    while ds2.next(&mut ds2_sink).expect("dn2").kind != StepKind::Done {}
    drop(ds2);
    assert_eq!(dec_err_stats.decoder.load(Ordering::Relaxed), 3);
    assert_eq!(ds2_sink.pcm, expected_pcm[2].1);

    let two_cancel_stats = Arc::new(GpuOverlapStats::default());
    let mut two_cancel_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&two_cancel_stats),
            StageDelays::default(),
            80,
        )),
        mock_frontend(),
    );
    two_cancel_model.set_next_sentence(Some(&sents[2]), &voice_a, 1.0);
    two_cancel_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut tc1_prev = two_cancel_model
        .start(&sents[1], &voice_a, 1.0)
        .expect("tc1p");
    let mut tc1_prev_sink = VecSink::new();
    while tc1_prev.next(&mut tc1_prev_sink).expect("tcn1p").kind != StepKind::Done {}
    drop(tc1_prev);
    // Join speculative decoder(sent[2]) so Decoded is populated before clear_lookahead() drops it.
    two_cancel_model.set_next_sentence(None, &voice_a, 1.0);
    assert_eq!(two_cancel_stats.decoder.load(Ordering::Relaxed), 2);
    two_cancel_model.clear_lookahead();
    two_cancel_model.set_next_sentence(None, &voice_a, 1.0);
    two_cancel_model.set_next_next_sentence(None, &voice_a.id, 1.0);
    let mut tc2 = two_cancel_model
        .start(&sents[2], &voice_a, 1.0)
        .expect("tc2");
    let mut tc2_sink = VecSink::new();
    while tc2.next(&mut tc2_sink).expect("tcn2").kind != StepKind::Done {}
    drop(tc2);
    assert_eq!(two_cancel_stats.decoder.load(Ordering::Relaxed), 3);
}

#[test]
fn gpu_overlap_real_model_matches_sequential_and_sound_check() {
    let _gate = TEST_GATE.write().unwrap_or_else(|e| e.into_inner());
    if !siren_vulkan::probe_gpu() {
        eprintln!("[kokoro_overlap] SKIP: no Vulkan GPU available");
        return;
    }
    let Some(manifest_path) = find_kokoro_package() else {
        eprintln!("[kokoro_overlap] SKIP: local kokoro model not found");
        return;
    };

    let pkg = load_package(manifest_path.parent().unwrap()).expect("load kokoro package");
    let fam = KokoroFamily::new();
    let ctx = RouteContext {
        route: Route::Gpu,
        threads: 4,
        dsp_lib_dir: None,
        pipeline_cache_dir: None,
        low_priority: false,
        call_timeout: Duration::from_secs(30),
        npu_wait_limit: Duration::from_millis(1000),
        on_npu_waiting: None,
        abort_signal: RouteAbortSignal::new(),
    };
    let mut model = fam.open(&pkg, &ctx).expect("open kokoro on Route::Gpu");
    let voice = model.info().voices[0].clone();
    let sample_rate = model.info().sample_rate;
    let sents = [
        "Hello world.",
        "The quick brown fox jumps over the lazy dog.",
        "Testing GPU overlap.",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, text)| Sentence {
        text: text.to_string(),
        text_start: i * 64,
        text_end: i * 64 + text.len(),
        segment: i as i32,
    })
    .collect::<Vec<_>>();

    let (seq_pcm, seq_unk, _, seq_ms) =
        run_sentence_sequence(model.as_mut(), &sents, &voice, 1.0, false);
    let (ov_pcm, ov_unk, _, ov_ms) =
        run_sentence_sequence(model.as_mut(), &sents, &voice, 1.0, true);

    assert_eq!(
        ov_pcm, seq_pcm,
        "real GPU overlap PCM must match sequential"
    );
    assert_eq!(ov_unk, seq_unk);

    let flat_seq: Vec<i16> = seq_pcm
        .iter()
        .flat_map(|(_, p)| p.iter().copied())
        .collect();
    let flat_ov: Vec<i16> = ov_pcm.iter().flat_map(|(_, p)| p.iter().copied()).collect();
    let peak = flat_ov.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    assert!(peak > 100, "expected audible PCM output, peak={peak}");

    let sound_check =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/lib/sound_check.py");
    if sound_check.is_file() {
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let seq_wav = tmp_dir.join(format!("siren_gpu_overlap_seq_{pid}.wav"));
        let ov_wav = tmp_dir.join(format!("siren_gpu_overlap_ov_{pid}.wav"));
        write_pcm16_wav_file(&seq_wav, &flat_seq, sample_rate).expect("write seq wav");
        write_pcm16_wav_file(&ov_wav, &flat_ov, sample_rate).expect("write ov wav");
        let output = Command::new("python3")
            .arg(&sound_check)
            .arg(&ov_wav)
            .arg("--ref")
            .arg(&seq_wav)
            .output()
            .expect("run sound_check.py");
        let _ = std::fs::remove_file(&seq_wav);
        let _ = std::fs::remove_file(&ov_wav);
        assert!(
            output.status.success(),
            "sound_check.py failed: stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    eprintln!(
        "[kokoro_overlap] real Route::Gpu OK: samples={} peak={peak} seq={seq_ms:.1}ms ov={ov_ms:.1}ms",
        flat_ov.len()
    );
}

fn five_sentences() -> Vec<Sentence> {
    [
        "alpha one.",
        "beta two.",
        "gamma three.",
        "delta four.",
        "epsilon five.",
    ]
    .into_iter()
    .enumerate()
    .map(|(i, text)| Sentence {
        text: text.to_string(),
        text_start: i * 20,
        text_end: i * 20 + text.len(),
        segment: i as i32,
    })
    .collect()
}

#[test]
fn gpu_overlap_depth2_five_sentences_lookahead_and_promotion() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(15),
        text_cnn: Duration::from_millis(10),
        prosody: Duration::from_millis(20),
        f0n: Duration::from_millis(10),
        har: Duration::from_millis(40),
        decoder: Duration::from_millis(60),
        istft: Duration::from_millis(70),
    };
    let sents = five_sentences();
    let voice = default_voice();

    let seq_stats = Arc::new(GpuOverlapStats::default());
    let mut seq_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&seq_stats),
            delays,
            80,
        )),
        mock_frontend(),
    );
    let (seq_pcm, seq_unk, _, _) =
        run_sentence_sequence(&mut seq_model, &sents, &voice, 1.0, false);

    let ov_stats = Arc::new(GpuOverlapStats::default());
    let mut ov_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(Arc::clone(&ov_stats), delays, 80)),
        mock_frontend(),
    );
    let (ov_pcm, ov_unk, _, _) = run_sentence_sequence(&mut ov_model, &sents, &voice, 1.0, true);

    assert_eq!(ov_pcm, seq_pcm, "5-sentence GPU overlap must match seq PCM");
    assert_eq!(ov_unk, seq_unk);

    // Priority 1 (LookaheadFrontend) must fire during istft(2) to prefetch sent_4 (tag_4).
    let tag4 = expected_tag_for(&sents[4].text);
    let bert_during_istft = ov_stats
        .bert_tags_during_istft
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let f0n_during_istft = ov_stats
        .f0n_tags_during_istft
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    assert!(
        bert_during_istft.iter().any(|t| (t - tag4).abs() < 1e-6),
        "expected Priority 1 LookaheadFrontend to run BERT for sent_4 during istft(2), got {bert_during_istft:?} (tag4={tag4})"
    );
    // In MockGpuOverlapRunner, style_pred[0] is 0.0 for af_heart so shared[0] == base_tag.
    assert!(
        f0n_during_istft.iter().any(|t| (t - tag4).abs() < 1e-6),
        "expected Priority 1 LookaheadFrontend to run F0N for sent_4 during istft(2), got {f0n_during_istft:?} (tag4={tag4})"
    );

    // Promotion of cached_next_next -> cached in start(sent_3) must produce zero duplicate runs.
    for (name, count) in [
        ("bert", ov_stats.bert.load(Ordering::Relaxed)),
        ("text_cnn", ov_stats.text_cnn.load(Ordering::Relaxed)),
        ("prosody", ov_stats.prosody.load(Ordering::Relaxed)),
        ("f0n", ov_stats.f0n.load(Ordering::Relaxed)),
        ("har", ov_stats.har.load(Ordering::Relaxed)),
        ("decoder", ov_stats.decoder.load(Ordering::Relaxed)),
        ("istft", ov_stats.istft.load(Ordering::Relaxed)),
    ] {
        assert_eq!(
            count, 5,
            "stage {name} must run exactly once per sentence across 5 sentences"
        );
    }
}

#[test]
fn gpu_overlap_yield_and_resume_clears_depth2_cache_cleanly() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(5),
        text_cnn: Duration::from_millis(5),
        prosody: Duration::from_millis(10),
        f0n: Duration::from_millis(5),
        har: Duration::from_millis(20),
        decoder: Duration::from_millis(30),
        istft: Duration::from_millis(40),
    };
    let sents = five_sentences();
    let voice = default_voice();

    let ref_stats = Arc::new(GpuOverlapStats::default());
    let mut ref_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(
            Arc::clone(&ref_stats),
            delays,
            80,
        )),
        mock_frontend(),
    );
    let (expected_pcm, _, _, _) = run_sentence_sequence(&mut ref_model, &sents, &voice, 1.0, false);

    let y_stats = Arc::new(GpuOverlapStats::default());
    let mut y_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(Arc::clone(&y_stats), delays, 80)),
        mock_frontend(),
    );

    let mut actual_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        y_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        y_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = y_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
        actual_pcm.push((sent.segment, sink.pcm));

        if i == 2 {
            // Join sent[4]'s hand-off bg_task before yielding so both depth-2 cache slots
            // (sent_3 and sent_4) are populated before on_yield() discards them.
            y_model.set_next_sentence(sents.get(i + 2), &voice, 1.0);
            y_model.on_yield().expect("y_model on_yield");
            assert_eq!(y_stats.bert.load(Ordering::Relaxed), 5);
            assert_eq!(y_stats.prosody.load(Ordering::Relaxed), 5);
            assert_eq!(y_stats.f0n.load(Ordering::Relaxed), 5);
            y_model.on_resume().expect("resume");
            assert_eq!(y_stats.yield_calls.load(Ordering::Relaxed), 1);
            assert_eq!(y_stats.resume_calls.load(Ordering::Relaxed), 1);
        }
    }

    assert_eq!(
        actual_pcm, expected_pcm,
        "yield + resume mid-depth-2 must match sequential PCM bit-for-bit"
    );
    // Both sent_3 (cached) and sent_4 (cached_next_next) must be discarded and recomputed.
    assert_eq!(y_stats.bert.load(Ordering::Relaxed), 7);
    assert_eq!(y_stats.prosody.load(Ordering::Relaxed), 7);
    assert_eq!(y_stats.f0n.load(Ordering::Relaxed), 7);
}

#[test]
fn gpu_overlap_cancel_aborts_speculative_bg_work() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let delays = StageDelays {
        bert: Duration::from_millis(5),
        text_cnn: Duration::from_millis(5),
        prosody: Duration::from_millis(10),
        f0n: Duration::from_millis(5),
        har: Duration::from_millis(15),
        decoder: Duration::from_millis(25),
        istft: Duration::from_millis(45),
    };
    let sents = five_sentences();
    let voice = default_voice();
    let tag4 = expected_tag_for(&sents[4].text);

    // Path 1: per-job Canceller triggered mid-advance_next_next_to_frontend (inside sent_4 BERT).
    let canceller = Arc::new(Canceller::new());
    let canceller_cb = Arc::clone(&canceller);
    let c_stats = Arc::new(GpuOverlapStats::default());
    let mut c_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(
            MockGpuOverlapRunner::new(Arc::clone(&c_stats), delays, 80)
                .with_on_bert_tag(tag4, move || canceller_cb.cancel(77)),
        ),
        mock_frontend(),
    );
    c_model.set_cancel_signal(Some(Arc::clone(&canceller)), 77);
    for (i, sent) in sents[..=2].iter().enumerate() {
        c_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        c_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = c_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
    }
    // Join sent_4's bg_task without setting bg_cancel so only Canceller(77) can abort it.
    c_model.set_next_sentence(None, &voice, 1.0);
    c_model.clear_lookahead();
    assert!(canceller.is_cancelled(77));
    // sent_0..3 ran full frontend (4); sent_4 started BERT (5) and triggered cancel -> subsequent
    // text_cnn/prosody/f0n for sent_4 must NEVER run.
    assert_eq!(c_stats.bert.load(Ordering::Relaxed), 5);
    assert_eq!(c_stats.text_cnn.load(Ordering::Relaxed), 4);
    assert_eq!(c_stats.prosody.load(Ordering::Relaxed), 4);
    assert_eq!(c_stats.f0n.load(Ordering::Relaxed), 4);

    // Path 1b: Canceller already cancelled before sent_1's istft(1) skips SpeculativeDecoder.
    let canceller2 = Arc::new(Canceller::new());
    let sc_stats = Arc::new(GpuOverlapStats::default());
    let mut sc_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockGpuOverlapRunner::new(Arc::clone(&sc_stats), delays, 80)),
        mock_frontend(),
    );
    sc_model.set_cancel_signal(Some(Arc::clone(&canceller2)), 88);
    sc_model.set_next_sentence(Some(&sents[2]), &voice, 1.0);
    sc_model.set_next_next_sentence(None, &voice.id, 1.0);
    let mut sp = sc_model.start(&sents[1], &voice, 1.0).expect("start s1");
    let mut sink = VecSink::new();
    // First step prepares sent_1 (and prefetches sent_2 to Prepared).
    let step = sp.next(&mut sink).expect("prepare s1");
    assert_eq!(step.kind, StepKind::More);
    // Cancel before decode+istft(1): SpeculativeDecoder for sent_2 must be skipped.
    canceller2.cancel(88);
    while sp.next(&mut sink).expect("decode s1").kind != StepKind::Done {}
    drop(sp);
    assert_eq!(
        sc_stats.decoder.load(Ordering::Relaxed),
        1,
        "cancelled job must skip speculative decoder for sent_2"
    );

    // Path 2: RouteAbortSignal triggered mid-advance_next_next_to_frontend (timeout/abandonment).
    let abort_sig = RouteAbortSignal::new();
    let abort_cb = Arc::clone(&abort_sig);
    let a_stats = Arc::new(GpuOverlapStats::default());
    let mut a_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(
            MockGpuOverlapRunner::new(Arc::clone(&a_stats), delays, 80)
                .with_abort_signal(Arc::clone(&abort_sig))
                .with_on_bert_tag(tag4, move || abort_cb.trigger()),
        ),
        mock_frontend(),
    );
    for (i, sent) in sents[..=2].iter().enumerate() {
        a_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        a_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = a_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
    }
    // Join sent_4's bg_task without setting bg_cancel so only RouteAbortSignal can abort it.
    a_model.set_next_sentence(None, &voice, 1.0);
    a_model.clear_lookahead();
    assert!(abort_sig.is_aborted());
    assert_eq!(a_stats.bert.load(Ordering::Relaxed), 5);
    assert_eq!(a_stats.text_cnn.load(Ordering::Relaxed), 4);
    assert_eq!(a_stats.prosody.load(Ordering::Relaxed), 4);
    assert_eq!(a_stats.f0n.load(Ordering::Relaxed), 4);

    // Path 2b: RouteAbortSignal already triggered before istft(1) skips SpeculativeDecoder.
    let abort_sig2 = RouteAbortSignal::new();
    let sa_stats = Arc::new(GpuOverlapStats::default());
    let mut sa_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(
            MockGpuOverlapRunner::new(Arc::clone(&sa_stats), delays, 80)
                .with_abort_signal(Arc::clone(&abort_sig2)),
        ),
        mock_frontend(),
    );
    sa_model.set_next_sentence(Some(&sents[2]), &voice, 1.0);
    sa_model.set_next_next_sentence(None, &voice.id, 1.0);
    let mut sp = sa_model.start(&sents[1], &voice, 1.0).expect("start s1");
    let mut sink = VecSink::new();
    let step = sp.next(&mut sink).expect("prepare s1");
    assert_eq!(step.kind, StepKind::More);
    abort_sig2.trigger();
    while sp.next(&mut sink).expect("decode s1").kind != StepKind::Done {}
    drop(sp);
    assert_eq!(
        sa_stats.decoder.load(Ordering::Relaxed),
        1,
        "aborted route must skip speculative decoder for sent_2"
    );
}

// ============================================================================
// Deterministic MockClock tests (zero wall-clock sleeps)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct MockSentProfile {
    frames: usize,
    front_ms: u64,
    har_ms: u64,
    dec_ms: u64,
    istft_ms: u64,
}

const SHORT_PROFILE: MockSentProfile = MockSentProfile {
    frames: 25,
    front_ms: 25,
    har_ms: 10,
    dec_ms: 40,
    istft_ms: 8,
};

const NORMAL_PROFILE: MockSentProfile = MockSentProfile {
    frames: 180,
    front_ms: 90,
    har_ms: 75,
    dec_ms: 180,
    istft_ms: 22,
};

const LONG_PROFILE: MockSentProfile = MockSentProfile {
    frames: 360,
    front_ms: 180,
    har_ms: 140,
    dec_ms: 350,
    istft_ms: 40,
};

#[derive(Default)]
struct MockClockState {
    main_t: u64,
    gpu_free_at: u64,
    cpu_free_at: u64,
    sent_front_end: HashMap<u32, u64>,
    sent_pros_start: HashMap<u32, u64>,
    sent_har_end: HashMap<u32, u64>,
    sent_dec_start: HashMap<u32, u64>,
    sent_dec_end: HashMap<u32, u64>,
    sent_front_start: HashMap<u32, u64>,
    scoped_har_end: Option<u64>,
    detached_gpu_end: Option<u64>,
    front_calls: usize,
    har_calls: usize,
    dec_calls: usize,
    istft_calls: usize,
    emit_t: Vec<u64>,
}

struct MockClock {
    main_tid: thread::ThreadId,
    state: Mutex<MockClockState>,
    profiles_by_tag: HashMap<u32, MockSentProfile>,
}

impl MockClock {
    fn new(profiles: &[(&str, MockSentProfile)], frontend: &KokoroTextFrontend) -> Arc<Self> {
        let assets = mock_assets();
        let mut profiles_by_tag = HashMap::new();
        for (text, prof) in profiles {
            let (ph, _) = frontend
                .phonemize_for_language(text, "en-US")
                .expect("phonemize mock clock text");
            let (tokens, _) = assets.tokenize_with_pads(&ph).expect("tokenize");
            let key = token_tag(&tokens).to_bits();
            let prev = profiles_by_tag.insert(key, *prof);
            assert!(
                prev.is_none(),
                "mock clock sentences must have unique token_tag values (collision on '{text}')"
            );
        }
        Arc::new(Self {
            main_tid: thread::current().id(),
            state: Mutex::new(MockClockState::default()),
            profiles_by_tag,
        })
    }

    fn is_main(&self) -> bool {
        thread::current().id() == self.main_tid
    }

    fn profile(&self, tag: f32) -> MockSentProfile {
        self.profiles_by_tag
            .get(&tag.to_bits())
            .copied()
            .unwrap_or(NORMAL_PROFILE)
    }

    fn record_frontend_stage(&self, tag: f32, ms: u64, mark_start: bool) -> MockSentProfile {
        let prof = self.profile(tag);
        let key = tag.to_bits();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if mark_start {
            st.front_calls += 1;
        }
        if self.is_main() {
            let start = st.main_t.max(st.gpu_free_at);
            let end = start + ms;
            st.gpu_free_at = end;
            st.main_t = end;
            if mark_start {
                st.sent_front_start.insert(key, start);
            }
            st.sent_front_end.insert(key, end);
        } else {
            // Detached bg_task starts as soon as the shared device is free (after dec(i)),
            // immune to OS thread scheduling relative to CPU istft(i).
            let start = st.gpu_free_at;
            let end = start + ms;
            st.gpu_free_at = end;
            st.detached_gpu_end = Some(end);
            if mark_start {
                st.sent_front_start.insert(key, start);
            }
            st.sent_front_end.insert(key, end);
        }
        prof
    }

    fn record_frontend(&self, tag: f32) -> MockSentProfile {
        let ms = self.profile(tag).front_ms;
        self.record_frontend_stage(tag, ms, true)
    }

    fn record_prosody_start(&self, tag: f32) {
        let key = tag.to_bits();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let start = if self.is_main() {
            st.main_t.max(st.gpu_free_at)
        } else {
            st.gpu_free_at
        };
        st.sent_pros_start.insert(key, start);
    }

    fn record_har(&self, tag: f32) {
        let prof = self.profile(tag);
        let key = tag.to_bits();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.har_calls += 1;
        let front_end = st.sent_front_end.get(&key).copied().unwrap_or(st.main_t);
        let start = front_end.max(st.cpu_free_at);
        let end = start + prof.har_ms;
        st.cpu_free_at = end;
        st.sent_har_end.insert(key, end);
        if self.is_main() {
            st.main_t = end;
        } else {
            st.scoped_har_end = Some(end);
        }
    }

    fn record_decoder(&self, tag: f32, fused: bool) {
        let prof = self.profile(tag);
        let key = tag.to_bits();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.dec_calls += 1;
        let front_end = st.sent_front_end.get(&key).copied().unwrap_or(0);
        let har_end = if fused {
            0
        } else {
            st.sent_har_end.get(&key).copied().unwrap_or(0)
        };
        if self.is_main() {
            // Note: do NOT consume `scoped_har_end` here. Inside `std::thread::scope`,
            // background `har(i+1)` runs concurrently with `dec(i)` and only joins AFTER
            // `dec(i)` finishes (before `istft(i)`). Consuming `scoped_har_end` here would
            // spuriously delay `dec(i)` whenever the OS schedules `bg` `har(i+1)` first.
            let start = st.main_t.max(st.gpu_free_at).max(front_end).max(har_end);
            let end = start + prof.dec_ms;
            st.gpu_free_at = end;
            st.main_t = end;
            st.sent_dec_start.insert(key, start);
            st.sent_dec_end.insert(key, end);
        } else {
            let start = st.gpu_free_at.max(front_end).max(har_end);
            let end = start + prof.dec_ms;
            st.gpu_free_at = end;
            st.detached_gpu_end = Some(end);
            st.sent_dec_start.insert(key, start);
            st.sent_dec_end.insert(key, end);
        }
    }

    fn record_istft(&self, tag: f32) {
        let prof = self.profile(tag);
        let key = tag.to_bits();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.istft_calls += 1;
        let dec_end = st.sent_dec_end.get(&key).copied().unwrap_or(st.main_t);
        let start = dec_end.max(st.cpu_free_at);
        let end = start + prof.istft_ms;
        st.cpu_free_at = end;
        let mut main_end = end;
        if let Some(har_bg_end) = st.scoped_har_end.take() {
            main_end = main_end.max(har_bg_end);
        }
        st.main_t = main_end;
    }

    fn record_emit(&self) -> u64 {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let t = st.main_t;
        st.emit_t.push(t);
        t
    }

    fn sync_joined_bg(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bg_end) = st.detached_gpu_end.take() {
            st.main_t = st.main_t.max(bg_end);
        }
        if let Some(har_bg_end) = st.scoped_har_end.take() {
            st.main_t = st.main_t.max(har_bg_end);
        }
    }

    fn snapshot(&self) -> (Vec<u64>, u64, usize, usize, usize, usize) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (
            st.emit_t.clone(),
            st.main_t,
            st.front_calls,
            st.har_calls,
            st.dec_calls,
            st.istft_calls,
        )
    }
}

type MergedFrontendHook = Box<dyn Fn(&dyn Fn() -> bool) -> FrontendMergedOutcome + Send + Sync>;

struct MockClockRunner {
    route: Route,
    assets: KokoroAssets,
    clock: Arc<MockClock>,
    fused: bool,
    split_frontend: bool,
    abort_signal: Option<Arc<RouteAbortSignal>>,
    on_bert_tag: Option<(f32, Box<dyn Fn() + Send + Sync>)>,
    on_merged_frontend_tag: Option<(f32, MergedFrontendHook)>,
    fail_decoder_once_tag: Option<f32>,
    fail_decoder_armed: AtomicBool,
    yield_calls: AtomicUsize,
    f0n_calls: AtomicUsize,
    prepare_style_calls: AtomicUsize,
}

impl MockClockRunner {
    fn new(clock: Arc<MockClock>, fused: bool) -> Self {
        Self {
            route: Route::Gpu,
            assets: mock_assets(),
            clock,
            fused,
            split_frontend: false,
            abort_signal: None,
            on_bert_tag: None,
            on_merged_frontend_tag: None,
            fail_decoder_once_tag: None,
            fail_decoder_armed: AtomicBool::new(false),
            yield_calls: AtomicUsize::new(0),
            f0n_calls: AtomicUsize::new(0),
            prepare_style_calls: AtomicUsize::new(0),
        }
    }

    fn with_route(mut self, route: Route) -> Self {
        self.route = route;
        self
    }

    fn with_split_frontend(mut self, split: bool) -> Self {
        self.split_frontend = split;
        self
    }

    fn with_fail_decoder_once_tag(mut self, tag: f32) -> Self {
        self.fail_decoder_once_tag = Some(tag);
        self.fail_decoder_armed.store(true, Ordering::Release);
        self
    }

    fn with_abort_signal(mut self, sig: Arc<RouteAbortSignal>) -> Self {
        self.abort_signal = Some(sig);
        self
    }

    fn with_on_bert_tag(mut self, tag: f32, cb: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_bert_tag = Some((tag, Box::new(cb)));
        self
    }

    fn with_on_merged_frontend_tag(
        mut self,
        tag: f32,
        cb: impl Fn(&dyn Fn() -> bool) -> FrontendMergedOutcome + Send + Sync + 'static,
    ) -> Self {
        self.on_merged_frontend_tag = Some((tag, Box::new(cb)));
        self
    }
}

impl KokoroStageRunner for MockClockRunner {
    fn route(&self) -> Route {
        self.route
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn is_aborted(&self) -> bool {
        self.abort_signal.as_ref().is_some_and(|s| s.is_aborted())
    }

    fn fuses_har_in_decoder(&self) -> bool {
        self.fused
    }

    fn run_frontend_merged(
        &self,
        tokens: &[i32],
        _style_pred: &[f32],
        _speed: f32,
        _max_frames: usize,
        should_abort: &dyn Fn() -> bool,
    ) -> Option<SirenResult<FrontendMergedOutcome>> {
        let tag = token_tag(tokens);
        if let Some((target, ref cb)) = self.on_merged_frontend_tag
            && (tag - target).abs() < 1e-6
        {
            return Some(Ok(cb(should_abort)));
        }
        None
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        let tag = token_tag(tokens);
        if self.split_frontend {
            let ms = self.clock.profile(tag).front_ms / 2;
            self.clock.record_frontend_stage(tag, ms, true);
        } else {
            self.clock.record_frontend(tag);
        }
        if let Some((target, ref cb)) = self.on_bert_tag
            && (tag - target).abs() < 1e-6
        {
            cb();
        }
        Ok(vec![tag; tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        Ok(vec![token_tag(tokens); tokens.len() * KOKORO_HIDDEN_DIM])
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        _text_cnn: &[f32],
        n_tok: usize,
        _style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        let base_tag = bert.first().copied().unwrap_or(0.01);
        let n_frames = self.clock.profile(base_tag).frames;
        if self.split_frontend {
            self.clock.record_prosody_start(base_tag);
            let prof = self.clock.profile(base_tag);
            let ms = prof.front_ms - prof.front_ms / 2;
            self.clock.record_frontend_stage(base_tag, ms, false);
        }
        let tag = base_tag + (speed - 1.0) * 0.01;
        Ok(ProsodyOutput {
            durations: vec![1; n_tok],
            n_frames,
            asr: vec![tag; n_frames * KOKORO_HIDDEN_DIM],
            shared: vec![tag; n_frames * KOKORO_HIDDEN_DIM],
        })
    }

    fn prepare_decoder_style(&self, _style_dec: &[f32]) {
        self.prepare_style_calls.fetch_add(1, Ordering::Relaxed);
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        _style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        self.f0n_calls.fetch_add(1, Ordering::Relaxed);
        let tag = shared.first().copied().unwrap_or(0.01);
        Ok((vec![tag; n_frames * 2], vec![tag; n_frames * 2]))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        _external_noise: Option<&[f32]>,
        _seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        let tag = f0.first().copied().unwrap_or(0.01);
        self.clock.record_har(tag);
        let n_frames = f0.len() / 2;
        let n_har = n_frames * KOKORO_HAR_PER_FRAME + 1;
        Ok(HarSourceOutput {
            har_src: Vec::new(),
            har: vec![tag; n_har * KOKORO_STFT_CHANNELS],
            n_har,
        })
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        _n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        n_har: usize,
        _style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        let tag = asr.first().copied().unwrap_or(0.01);
        if let Some(fail_tag) = self.fail_decoder_once_tag
            && (tag - fail_tag).abs() < 1e-6
            && self.fail_decoder_armed.swap(false, Ordering::AcqRel)
        {
            return Err(SirenError::hardware_failed("mock clock decoder failure"));
        }
        self.clock.record_decoder(tag, false);
        Ok(vec![tag; n_har * KOKORO_STFT_CHANNELS])
    }

    fn run_decoder_to_pcm(
        &self,
        asr: &[f32],
        n_frames: usize,
        _f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        _n_har: usize,
        _style_dec: &[f32],
    ) -> Option<SirenResult<Vec<f32>>> {
        if !self.fused {
            return None;
        }
        let tag = asr.first().copied().unwrap_or(0.01);
        self.clock.record_decoder(tag, true);
        let total = n_frames * KOKORO_SAMPLES_PER_FRAME;
        Some(Ok((0..total)
            .map(|i| (tag + (i % 100) as f32 * 0.001).clamp(-0.9, 0.9))
            .collect()))
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        let tag = spec.first().copied().unwrap_or(0.01);
        self.clock.record_istft(tag);
        let n_frames = (n_har - 1) / KOKORO_HAR_PER_FRAME;
        let total = n_frames * KOKORO_SAMPLES_PER_FRAME;
        Ok((0..total)
            .map(|i| (tag + (i % 100) as f32 * 0.001).clamp(-0.9, 0.9))
            .collect())
    }

    fn on_yield(&self) -> SirenResult<()> {
        self.yield_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn mock_clock_frontend() -> KokoroTextFrontend {
    let lex = Lexicon::from_json_bytes(
        br#"{"hi":"hi","no":"no","alpha":"alpha","beta":"beta","gamma":"gamma","delta":"delta","one":"one","two":"two","three":"three","four":"four","five":"five","long":"long","word":"word","story":"story","keeps":"keeps","going":"going","until":"until","the":"the","very":"very","end":"end","of":"of","this":"this","much":"much","longer":"longer","second":"second","line":"line","with":"with","many":"many","more":"more","words":"words","than":"than","before":"before","and":"and","now":"now","here":"here","is":"is","some":"some","extra":"extra","text":"text"}"#,
    )
    .expect("mock clock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    KokoroTextFrontend::new(Some(ph), None)
}

fn make_sentences(texts: &[&str]) -> Vec<Sentence> {
    let mut offset = 0usize;
    texts
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let start = offset;
            let end = start + text.len();
            offset = end + 1;
            Sentence {
                text: (*text).to_string(),
                text_start: start,
                text_end: end,
                segment: i as i32,
            }
        })
        .collect()
}

fn run_mock_clock_sequence(
    model: &mut dyn Model,
    clock: &MockClock,
    sentences: &[Sentence],
    voice: &Voice,
    use_lookahead: bool,
) -> (Vec<(i32, Vec<i16>)>, Vec<u64>, u64) {
    let mut out = Vec::with_capacity(sentences.len());
    for (i, sent) in sentences.iter().enumerate() {
        let next = if use_lookahead {
            sentences.get(i + 1)
        } else {
            None
        };
        let next_next = if use_lookahead {
            sentences.get(i + 2).map(|s| s.text.as_str())
        } else {
            None
        };
        model.set_next_sentence(next, voice, 1.0);
        model.set_next_next_sentence(next_next, &voice.id, 1.0);
        // After set_next_sentence joined any hand-off bg_task, advance main_t to match.
        clock.sync_joined_bg();
        let mut speech = model.start(sent, voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        loop {
            let step = speech.next(&mut sink).expect("next");
            if step.kind == StepKind::Done {
                break;
            }
        }
        clock.record_emit();
        out.push((sent.segment, sink.pcm));
        if next.is_none() {
            model.clear_lookahead();
            clock.sync_joined_bg();
        }
    }
    let (emit_t, total_t, _, _, _, _) = clock.snapshot();
    (out, emit_t, total_t)
}

const LONG_30_WORD_SENT: &str = "alpha long story keeps going until the very end of this much longer second line with many more words than before and now here is some extra text one two three.";
const NORMAL_SENT_A: &str = "alpha one beta two gamma three delta four five.";
const NORMAL_SENT_B: &str = "alpha one beta two gamma three delta four long story.";
const NORMAL_SENT_C: &str = "beta two gamma three delta four here is extra text.";
const NORMAL_SENT_D: &str = "gamma three delta four now this line keeps going.";

#[test]
fn gpu_mock_clock_short_first_long_second_ttfa_unblocked() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [("Hi.", SHORT_PROFILE), (LONG_30_WORD_SENT, LONG_PROFILE)];
    let sents = make_sentences(&["Hi.", LONG_30_WORD_SENT]);

    for fused in [true, false] {
        let clock = MockClock::new(&profiles, &fe);
        let mut model = KokoroEngineModel::new(
            gpu_mock_info(),
            Arc::new(MockClockRunner::new(Arc::clone(&clock), fused)),
            fe.clone(),
        );
        let (_, emit_t, total_t) =
            run_mock_clock_sequence(&mut model, &clock, &sents, &voice, true);
        let first_audio_ms = emit_t[0];
        let (emits, _, front_c, har_c, dec_c, istft_c) = clock.snapshot();
        eprintln!(
            "[mock_clock] short_first_long_second fused={fused}: first_audio_ms={first_audio_ms} emit_t={emits:?} total_ms={total_t} calls=(f={front_c},h={har_c},d={dec_c},i={istft_c})"
        );
        assert!(
            first_audio_ms <= 95,
            "fused={fused}: short first sentence TTFA must stay <= 95 ms, got {first_audio_ms} ms"
        );
        if fused {
            assert_eq!(har_c, 0);
            assert_eq!(istft_c, 0);
            assert_eq!(first_audio_ms, 65);
        } else {
            assert_eq!(first_audio_ms, 83);
        }
    }
}

#[test]
fn gpu_mock_clock_midstream_short_then_long_gap_unblocked() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [
        (NORMAL_SENT_A, NORMAL_PROFILE),
        ("No.", SHORT_PROFILE),
        (LONG_30_WORD_SENT, LONG_PROFILE),
        (NORMAL_SENT_B, NORMAL_PROFILE),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, "No.", LONG_30_WORD_SENT, NORMAL_SENT_B]);

    for fused in [true, false] {
        let clock = MockClock::new(&profiles, &fe);
        let mut model = KokoroEngineModel::new(
            gpu_mock_info(),
            Arc::new(MockClockRunner::new(Arc::clone(&clock), fused)),
            fe.clone(),
        );
        let (_, emit_t, total_t) =
            run_mock_clock_sequence(&mut model, &clock, &sents, &voice, true);
        let short_delta = emit_t[1] - emit_t[0];
        let (_, _, front_c, har_c, dec_c, istft_c) = clock.snapshot();
        eprintln!(
            "[mock_clock] midstream_short_then_long fused={fused}: short_delta_ms={short_delta} emit_t={emit_t:?} total_ms={total_t} calls=(f={front_c},h={har_c},d={dec_c},i={istft_c})"
        );
        assert!(
            short_delta <= 110,
            "fused={fused}: mid-stream 'No.' delivery delta must stay <= 110 ms, got {short_delta} ms (emit_t={emit_t:?})"
        );
        if fused {
            assert_eq!(har_c, 0);
            assert_eq!(istft_c, 0);
            assert_eq!(short_delta, 65);
        } else {
            assert_eq!(short_delta, 48);
        }
    }
}

#[test]
fn gpu_mock_clock_normal_paragraph_preserves_overlap_speedup() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [
        (NORMAL_SENT_A, NORMAL_PROFILE),
        (NORMAL_SENT_B, NORMAL_PROFILE),
        (NORMAL_SENT_C, NORMAL_PROFILE),
        (NORMAL_SENT_D, NORMAL_PROFILE),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, NORMAL_SENT_B, NORMAL_SENT_C, NORMAL_SENT_D]);

    for fused in [true, false] {
        let seq_clock = MockClock::new(&profiles, &fe);
        let mut seq_model = KokoroEngineModel::new(
            gpu_mock_info(),
            Arc::new(MockClockRunner::new(Arc::clone(&seq_clock), fused)),
            fe.clone(),
        );
        let (seq_pcm, seq_emits, seq_total) =
            run_mock_clock_sequence(&mut seq_model, &seq_clock, &sents, &voice, false);

        let ov_clock = MockClock::new(&profiles, &fe);
        let mut ov_model = KokoroEngineModel::new(
            gpu_mock_info(),
            Arc::new(MockClockRunner::new(Arc::clone(&ov_clock), fused)),
            fe.clone(),
        );
        let (ov_pcm, ov_emits, ov_total) =
            run_mock_clock_sequence(&mut ov_model, &ov_clock, &sents, &voice, true);

        assert_eq!(ov_pcm, seq_pcm, "fused={fused}: PCM must match bit-for-bit");
        eprintln!(
            "[mock_clock] normal_para fused={fused}: seq_total={seq_total}ms ov_total={ov_total}ms seq_emits={seq_emits:?} ov_emits={ov_emits:?}"
        );
        if fused {
            // Fused GPU path: zero CPU har/istft to hide, zero idle holes (exact back-to-back GPU).
            assert_eq!(ov_total, 4 * (90 + 180));
            assert_eq!(ov_total, seq_total);
        } else {
            // Non-fused path: seq = 4 * (90 + 75 + 180 + 22) = 1468 ms;
            // overlap hides har(0..3) and istft(0..2) -> deterministic 1102 ms (366 ms saved).
            assert_eq!(seq_total, 4 * (90 + 75 + 180 + 22));
            assert_eq!(
                ov_total, 1102,
                "expected exact deterministic non-fused overlap total=1102 ms (366 ms saved): ov={ov_total} seq={seq_total}"
            );
            assert_eq!(
                ov_emits[0], 382,
                "first sentence emit must stay deterministic without delaying first audio"
            );
            // Also verify event-order overlap directly on the virtual clock so any loss of
            // overlap fails immediately regardless of host CPU load.
            let t0 = tag_for_text(&fe, NORMAL_SENT_A);
            let t1 = tag_for_text(&fe, NORMAL_SENT_B);
            let t2 = tag_for_text(&fe, NORMAL_SENT_C);
            let t3 = tag_for_text(&fe, NORMAL_SENT_D);
            let st = ov_clock.state.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                st.sent_front_start[&t1] < st.sent_har_end[&t0],
                "front(1) must overlap har(0)"
            );
            assert!(
                st.sent_har_end[&t1] <= st.sent_dec_end[&t0],
                "har(1) must finish inside dec(0)"
            );
            assert_eq!(
                st.sent_front_start[&t2], st.sent_dec_end[&t0],
                "front(2) must start immediately after dec(0) while istft(0) runs"
            );
            assert_eq!(
                st.sent_dec_start[&t3], st.sent_dec_end[&t2],
                "dec(3) must start immediately after dec(2) while istft(2) runs"
            );
        }
    }
}

#[test]
fn gpu_overlap_handoff_bg_cancel_yield_drop_clean() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [
        (NORMAL_SENT_A, NORMAL_PROFILE),
        (NORMAL_SENT_B, NORMAL_PROFILE),
        (NORMAL_SENT_C, NORMAL_PROFILE),
        (NORMAL_SENT_D, NORMAL_PROFILE),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, NORMAL_SENT_B, NORMAL_SENT_C, NORMAL_SENT_D]);

    // Sequential reference PCM.
    let ref_clock = MockClock::new(&profiles, &fe);
    let mut ref_model = KokoroEngineModel::new(
        gpu_mock_info(),
        Arc::new(MockClockRunner::new(Arc::clone(&ref_clock), false)),
        fe.clone(),
    );
    let (expected_pcm, _, _) =
        run_mock_clock_sequence(&mut ref_model, &ref_clock, &sents, &voice, false);

    // 1. Cancel mid hand-off bg_task + clear_lookahead joins cleanly without deadlock.
    // Synchronize via Barrier (zero sleeps) so bg_task deterministically enters bert(sent_2)
    // and fires Canceller(99) before clear_lookahead() runs.
    let canceller = Arc::new(Canceller::new());
    let c_cb = Arc::clone(&canceller);
    let bert2_cancelled = Arc::new(std::sync::Barrier::new(2));
    let b_cancelled = Arc::clone(&bert2_cancelled);
    let (ph2, _) = fe
        .phonemize_for_language(&sents[2].text, "en-US")
        .expect("ph2");
    let (tok2, _) = mock_assets().tokenize_with_pads(&ph2).expect("tok2");
    let tag2 = token_tag(&tok2);
    let c_clock = MockClock::new(&profiles, &fe);
    let c_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&c_clock), false).with_on_bert_tag(tag2, move || {
            c_cb.cancel(99);
            b_cancelled.wait();
        }),
    );
    let mut c_model = KokoroEngineModel::new(gpu_mock_info(), c_runner.clone(), fe.clone());
    c_model.set_cancel_signal(Some(Arc::clone(&canceller)), 99);
    c_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    c_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp0 = c_model.start(&sents[0], &voice, 1.0).expect("s0");
    let mut sink0 = VecSink::new();
    while sp0.next(&mut sink0).expect("n0").kind != StepKind::Done {}
    drop(sp0);
    bert2_cancelled.wait();
    c_model.clear_lookahead();
    assert!(canceller.is_cancelled(99));
    assert_eq!(
        c_runner.f0n_calls.load(Ordering::Relaxed),
        2,
        "Canceller(99) triggered in bert(sent_2) must abort bg_task before f0n(sent_2)"
    );

    // 2. Yield mid hand-off bg_task, resume, and verify bit-identical PCM.
    let y_clock = MockClock::new(&profiles, &fe);
    let y_runner = Arc::new(MockClockRunner::new(Arc::clone(&y_clock), false));
    let mut y_model = KokoroEngineModel::new(gpu_mock_info(), y_runner.clone(), fe.clone());
    let mut actual_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        y_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        y_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = y_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
        actual_pcm.push((sent.segment, sink.pcm));
        if i == 0 {
            y_model.on_yield().expect("y_model on_yield");
            y_model.on_resume().expect("resume");
            assert_eq!(y_runner.yield_calls.load(Ordering::Relaxed), 1);
        }
    }
    assert_eq!(actual_pcm, expected_pcm);

    // 3. Drop while hand-off bg_task is in flight cancels & joins cleanly (no leak/panic).
    let d_clock = MockClock::new(&profiles, &fe);
    let d_abort = RouteAbortSignal::new();
    let d_model_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&d_clock), false).with_abort_signal(Arc::clone(&d_abort)),
    );
    let mut d_model = KokoroEngineModel::new(gpu_mock_info(), d_model_runner, fe.clone());
    d_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    d_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp = d_model.start(&sents[0], &voice, 1.0).expect("drop s0");
    let mut sink = VecSink::new();
    while sp.next(&mut sink).expect("drop n0").kind != StepKind::Done {}
    drop(sp);
    drop(d_model);
    // Drop cancels & joins bg_task cleanly; sent[2] either finished before drop or aborted early.
    let (_, _, front_c, _, _, _) = d_clock.snapshot();
    assert!(
        (2..=3).contains(&front_c),
        "Drop must cancel/join in-flight bg_task cleanly (front_c={front_c})"
    );

    // 4. clear_lookahead() aborts an in-flight bg_task via its per-task AtomicBool even
    //    when no job Canceller or RouteAbortSignal was ever triggered (zero sleeps:
    //    run_frontend_merged observes `should_abort()` directly once clear_lookahead() flips it).
    let enter_front2 = Arc::new(std::sync::Barrier::new(2));
    let b_enter = Arc::clone(&enter_front2);
    let observed_bg_abort = Arc::new(AtomicBool::new(false));
    let aborted_flag = Arc::clone(&observed_bg_abort);
    let a_clock = MockClock::new(&profiles, &fe);
    let a_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&a_clock), false).with_on_merged_frontend_tag(
            tag2,
            move |should_abort| {
                b_enter.wait();
                while !should_abort() {
                    thread::yield_now();
                }
                aborted_flag.store(true, Ordering::Release);
                FrontendMergedOutcome::Aborted
            },
        ),
    );
    let mut a_model = KokoroEngineModel::new(gpu_mock_info(), a_runner.clone(), fe);
    a_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    a_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp = a_model.start(&sents[0], &voice, 1.0).expect("abort s0");
    let mut sink = VecSink::new();
    while sp.next(&mut sink).expect("abort n0").kind != StepKind::Done {}
    drop(sp);
    enter_front2.wait();
    a_model.clear_lookahead();
    assert!(
        observed_bg_abort.load(Ordering::Acquire),
        "clear_lookahead() must flip bg_cancel so should_abort() triggers without Canceller"
    );
    assert_eq!(
        a_runner.f0n_calls.load(Ordering::Relaxed),
        2,
        "clear_lookahead() must abort bg_task before f0n(sent_2) even without job Canceller"
    );
}

// ============================================================================
// Route::Npu deterministic MockClock depth-2 overlap tests
// ============================================================================

fn tag_for_text(fe: &KokoroTextFrontend, text: &str) -> u32 {
    let (ph, _) = fe.phonemize_for_language(text, "en-US").expect("ph");
    let (tok, _) = mock_assets().tokenize_with_pads(&ph).expect("tok");
    token_tag(&tok).to_bits()
}

#[test]
fn npu_mock_clock_normal_paragraph_depth2_eliminates_idle_gaps() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    // Measured S24 Ultra para.txt-like profile (05a_npu_timeline):
    // seq = 2068 ms; depth-2 hides bert(1), har(1), har(2), har(3), istft(0..2) -> 1727 ms.
    let profiles = [
        (
            NORMAL_SENT_A,
            MockSentProfile {
                frames: 179,
                front_ms: 57,
                har_ms: 69,
                dec_ms: 210,
                istft_ms: 17,
            },
        ),
        (
            NORMAL_SENT_B,
            MockSentProfile {
                frames: 343,
                front_ms: 137,
                har_ms: 96,
                dec_ms: 425,
                istft_ms: 60,
            },
        ),
        (
            NORMAL_SENT_C,
            MockSentProfile {
                frames: 351,
                front_ms: 134,
                har_ms: 135,
                dec_ms: 413,
                istft_ms: 22,
            },
        ),
        (
            NORMAL_SENT_D,
            MockSentProfile {
                frames: 205,
                front_ms: 78,
                har_ms: 80,
                dec_ms: 240,
                istft_ms: 24,
            },
        ),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, NORMAL_SENT_B, NORMAL_SENT_C, NORMAL_SENT_D]);

    let seq_clock = MockClock::new(&profiles, &fe);
    let mut seq_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockClockRunner::new(Arc::clone(&seq_clock), false)
                .with_route(Route::Npu)
                .with_split_frontend(true),
        ),
        fe.clone(),
    );
    let (seq_pcm, seq_emits, seq_total) =
        run_mock_clock_sequence(&mut seq_model, &seq_clock, &sents, &voice, false);

    let ov_clock = MockClock::new(&profiles, &fe);
    let ov_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&ov_clock), false)
            .with_route(Route::Npu)
            .with_split_frontend(true),
    );
    let mut ov_model = KokoroEngineModel::new(mock_info(), ov_runner.clone(), fe.clone());
    let (ov_pcm, ov_emits, ov_total) =
        run_mock_clock_sequence(&mut ov_model, &ov_clock, &sents, &voice, true);

    assert_eq!(ov_pcm, seq_pcm, "NPU depth-2 PCM must match bit-for-bit");
    assert!(
        ov_total + 140 <= seq_total,
        "expected NPU depth-2 speedup >= 140 ms vs sequential: ov={ov_total}ms seq={seq_total}ms"
    );
    let t0 = tag_for_text(&fe, NORMAL_SENT_A);
    let t1 = tag_for_text(&fe, NORMAL_SENT_B);
    let t2 = tag_for_text(&fe, NORMAL_SENT_C);
    let t3 = tag_for_text(&fe, NORMAL_SENT_D);
    let st = ov_clock.state.lock().unwrap_or_else(|e| e.into_inner());
    let dec0_end = st.sent_dec_end[&t0];
    let pros1_start = st.sent_pros_start[&t1];
    let dec1_end = st.sent_dec_end[&t1];
    let front3_start = st.sent_front_start[&t3];
    let dec2_end = st.sent_dec_end[&t2];
    let dec3_start = st.sent_dec_start[&t3];
    let har3_end = st.sent_har_end[&t3];
    drop(st);
    eprintln!(
        "[mock_clock] npu_para: seq={seq_total}ms ov={ov_total}ms saved={}ms seq_emits={seq_emits:?} ov_emits={ov_emits:?} gaps=(d0->p1={},d1->f3={},d2->d3={})",
        seq_total - ov_total,
        pros1_start.saturating_sub(dec0_end),
        front3_start.saturating_sub(dec1_end),
        dec3_start.saturating_sub(dec2_end),
    );
    assert_eq!(
        pros1_start, dec0_end,
        "dec(0)->pros(1) gap must be eliminated via ImmediateFrontend"
    );
    assert_eq!(
        front3_start, dec1_end,
        "dec(1)->front(3) gap must be eliminated via LookaheadFrontend"
    );
    assert!(
        har3_end <= dec2_end,
        "har(3) must finish inside dec(2): har3_end={har3_end} dec2_end={dec2_end}"
    );
    assert_eq!(
        dec3_start, dec2_end,
        "f0n(3)->dec(3) and dec(2)->dec(3) gaps must be eliminated via SpeculativeDecoder"
    );
    assert!(
        ov_runner.prepare_style_calls.load(Ordering::Relaxed) >= 4,
        "expected prepare_decoder_style called off-path for all 4 sentences"
    );

    // Verify `with_npu_depth2(false)` cleanly reverts to v1 blocking overlap (still bit-identical).
    let v1_clock = MockClock::new(&profiles, &fe);
    let mut v1_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockClockRunner::new(Arc::clone(&v1_clock), false)
                .with_route(Route::Npu)
                .with_split_frontend(true),
        ),
        fe.clone(),
    )
    .with_npu_depth2(false);
    let (v1_pcm, _v1_emits, v1_total) =
        run_mock_clock_sequence(&mut v1_model, &v1_clock, &sents, &voice, true);
    assert_eq!(v1_pcm, seq_pcm, "v1 fallback PCM must match bit-for-bit");
    eprintln!(
        "[mock_clock] npu_para_v1_vs_depth2: v1={v1_total}ms depth2={ov_total}ms saved_vs_v1={}ms",
        v1_total.saturating_sub(ov_total)
    );
    assert!(
        ov_total + 140 <= v1_total,
        "expected NPU depth-2 speedup >= 140 ms vs v1 blocking overlap: depth2={ov_total}ms v1={v1_total}ms"
    );
}

#[test]
fn npu_mock_clock_short_first_long_second_ttfa_unblocked() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [("Hi.", SHORT_PROFILE), (LONG_30_WORD_SENT, LONG_PROFILE)];
    let sents = make_sentences(&["Hi.", LONG_30_WORD_SENT]);

    let clock = MockClock::new(&profiles, &fe);
    let mut model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockClockRunner::new(Arc::clone(&clock), false).with_route(Route::Npu)),
        fe,
    );
    let (_, emit_t, total_t) = run_mock_clock_sequence(&mut model, &clock, &sents, &voice, true);
    let first_audio_ms = emit_t[0];
    eprintln!(
        "[mock_clock] npu_short_first_long_second: first_audio_ms={first_audio_ms} emit_t={emit_t:?} total_ms={total_t}"
    );
    assert_eq!(
        first_audio_ms, 83,
        "NPU short first sentence TTFA must not wait for sent_1 frontend/decoder"
    );
}

#[test]
fn npu_mock_clock_midstream_short_then_long_gap_unblocked() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [
        (NORMAL_SENT_A, NORMAL_PROFILE),
        ("No.", SHORT_PROFILE),
        (LONG_30_WORD_SENT, LONG_PROFILE),
        (NORMAL_SENT_B, NORMAL_PROFILE),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, "No.", LONG_30_WORD_SENT, NORMAL_SENT_B]);

    let clock = MockClock::new(&profiles, &fe);
    let mut model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockClockRunner::new(Arc::clone(&clock), false).with_route(Route::Npu)),
        fe,
    );
    let (_, emit_t, total_t) = run_mock_clock_sequence(&mut model, &clock, &sents, &voice, true);
    let short_delta = emit_t[1] - emit_t[0];
    eprintln!(
        "[mock_clock] npu_midstream_short_then_long: short_delta_ms={short_delta} emit_t={emit_t:?} total_ms={total_t}"
    );
    assert!(
        short_delta <= 110,
        "NPU mid-stream 'No.' delivery delta must stay <= 110 ms, got {short_delta} ms (emit_t={emit_t:?})"
    );
    assert_eq!(short_delta, 58);
}

#[test]
fn npu_overlap_handoff_bg_cancel_yield_voice_speed_error_drop_clean() {
    let _gate = TEST_GATE.read().unwrap_or_else(|e| e.into_inner());
    let fe = mock_clock_frontend();
    let voice = default_voice();
    let profiles = [
        (NORMAL_SENT_A, NORMAL_PROFILE),
        (NORMAL_SENT_B, NORMAL_PROFILE),
        (NORMAL_SENT_C, NORMAL_PROFILE),
        (NORMAL_SENT_D, NORMAL_PROFILE),
    ];
    let sents = make_sentences(&[NORMAL_SENT_A, NORMAL_SENT_B, NORMAL_SENT_C, NORMAL_SENT_D]);
    let tag3 = f32::from_bits(tag_for_text(&fe, NORMAL_SENT_D));

    let ref_clock = MockClock::new(&profiles, &fe);
    let mut ref_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockClockRunner::new(Arc::clone(&ref_clock), false)
                .with_route(Route::Npu)
                .with_split_frontend(true),
        ),
        fe.clone(),
    );
    let (expected_pcm, _, _) =
        run_mock_clock_sequence(&mut ref_model, &ref_clock, &sents, &voice, false);

    // 1. Cancel mid hand-off bg_task via Canceller + Barrier (zero sleeps).
    // On Route::Npu, s1 finishes with s2=Prepared and spawns LookaheadFrontend(s3) on bg_task.
    let canceller = Arc::new(Canceller::new());
    let c_cb = Arc::clone(&canceller);
    let bert3_cancelled = Arc::new(std::sync::Barrier::new(2));
    let b_cancelled = Arc::clone(&bert3_cancelled);
    let c_clock = MockClock::new(&profiles, &fe);
    let c_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&c_clock), false)
            .with_route(Route::Npu)
            .with_split_frontend(true)
            .with_on_bert_tag(tag3, move || {
                c_cb.cancel(77);
                b_cancelled.wait();
            }),
    );
    let mut c_model = KokoroEngineModel::new(mock_info(), c_runner.clone(), fe.clone());
    c_model.set_cancel_signal(Some(Arc::clone(&canceller)), 77);
    c_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    c_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp0 = c_model.start(&sents[0], &voice, 1.0).expect("s0");
    let mut sink0 = VecSink::new();
    while sp0.next(&mut sink0).expect("n0").kind != StepKind::Done {}
    drop(sp0);
    c_model.set_next_sentence(Some(&sents[2]), &voice, 1.0);
    c_model.set_next_next_sentence(Some(&sents[3].text), &voice.id, 1.0);
    let mut sp1 = c_model.start(&sents[1], &voice, 1.0).expect("s1");
    let mut sink1 = VecSink::new();
    while sp1.next(&mut sink1).expect("n1").kind != StepKind::Done {}
    drop(sp1);
    bert3_cancelled.wait();
    c_model.clear_lookahead();
    assert!(canceller.is_cancelled(77));
    assert_eq!(
        c_runner.f0n_calls.load(Ordering::Relaxed),
        3,
        "Canceller(77) triggered in bert(sent_3) must abort NPU bg_task before f0n(sent_3)"
    );

    // 2. Yield + resume mid hand-off bg_task preserves bit-identical PCM.
    let y_clock = MockClock::new(&profiles, &fe);
    let y_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&y_clock), false)
            .with_route(Route::Npu)
            .with_split_frontend(true),
    );
    let mut y_model = KokoroEngineModel::new(mock_info(), y_runner.clone(), fe.clone());
    let mut actual_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        y_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        y_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = y_model.start(sent, &voice, 1.0).expect("start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("next").kind != StepKind::Done {}
        drop(sp);
        actual_pcm.push((sent.segment, sink.pcm));
        if i == 1 {
            y_model.on_yield().expect("y_model on_yield");
            y_model.on_resume().expect("resume");
            assert_eq!(y_runner.yield_calls.load(Ordering::Relaxed), 1);
        }
    }
    assert_eq!(actual_pcm, expected_pcm);

    // 3. Speed change mid-sequence discards stale depth-2 prefetch and matches sequential.
    let s_seq_clock = MockClock::new(&profiles, &fe);
    let mut s_seq_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockClockRunner::new(Arc::clone(&s_seq_clock), false)
                .with_route(Route::Npu)
                .with_split_frontend(true),
        ),
        fe.clone(),
    );
    let mut expected_speed_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        let spd = if i >= 2 { 1.25 } else { 1.0 };
        let mut sp = s_seq_model.start(sent, &voice, spd).expect("seq spd");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("seq spd next").kind != StepKind::Done {}
        expected_speed_pcm.push((sent.segment, sink.pcm));
    }
    let s_ov_clock = MockClock::new(&profiles, &fe);
    let mut s_ov_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockClockRunner::new(Arc::clone(&s_ov_clock), false)
                .with_route(Route::Npu)
                .with_split_frontend(true),
        ),
        fe.clone(),
    );
    let mut actual_speed_pcm = Vec::new();
    for (i, sent) in sents.iter().enumerate() {
        let spd = if i >= 2 { 1.25 } else { 1.0 };
        // Deliberately hint sent_2 at speed 1.0 before starting it at 1.25.
        s_ov_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        s_ov_model.set_next_next_sentence(
            sents.get(i + 2).map(|s| s.text.as_str()),
            &voice.id,
            1.0,
        );
        let mut sp = s_ov_model.start(sent, &voice, spd).expect("ov spd");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("ov spd next").kind != StepKind::Done {}
        actual_speed_pcm.push((sent.segment, sink.pcm));
    }
    assert_eq!(actual_speed_pcm, expected_speed_pcm);

    // 4. Error in speculative NPU decoder (sent_3) preserves Prepared so sent_2 succeeds
    //    and sent_3 retries cleanly (and returns Backend error when decoder keeps failing).
    let e_clock = MockClock::new(&profiles, &fe);
    let e_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&e_clock), false)
            .with_route(Route::Npu)
            .with_split_frontend(true)
            .with_fail_decoder_once_tag(tag3),
    );
    let mut e_model = KokoroEngineModel::new(mock_info(), e_runner, fe.clone());
    for i in 0..3 {
        e_model.set_next_sentence(sents.get(i + 1), &voice, 1.0);
        e_model.set_next_next_sentence(sents.get(i + 2).map(|s| s.text.as_str()), &voice.id, 1.0);
        let mut sp = e_model.start(&sents[i], &voice, 1.0).expect("err start");
        let mut sink = VecSink::new();
        while sp.next(&mut sink).expect("err next").kind != StepKind::Done {}
        assert!(!sink.pcm.is_empty());
    }
    e_model.set_next_sentence(None, &voice, 1.0);
    e_model.set_next_next_sentence(None, &voice.id, 1.0);
    let mut sp3 = e_model.start(&sents[3], &voice, 1.0).expect("s3 start");
    let mut sink3 = VecSink::new();
    while sp3.next(&mut sink3).expect("s3 retry ok").kind != StepKind::Done {}
    assert_eq!(sink3.pcm, expected_pcm[3].1);

    // 5. Drop while hand-off bg_task is in flight cancels & joins cleanly.
    let d_clock = MockClock::new(&profiles, &fe);
    let d_abort = RouteAbortSignal::new();
    let d_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&d_clock), false)
            .with_route(Route::Npu)
            .with_abort_signal(d_abort),
    );
    let mut d_model = KokoroEngineModel::new(mock_info(), d_runner, fe.clone());
    d_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    d_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp = d_model.start(&sents[0], &voice, 1.0).expect("drop s0");
    let mut sink = VecSink::new();
    while sp.next(&mut sink).expect("drop n0").kind != StepKind::Done {}
    drop(sp);
    drop(d_model);
    let (_, _, front_c, _, _, _) = d_clock.snapshot();
    assert!(
        (2..=3).contains(&front_c),
        "NPU Drop must cancel/join in-flight bg_task cleanly (front_c={front_c})"
    );

    // 6. clear_lookahead() flips per-task bg_cancel AtomicBool even without Canceller.
    let enter_front3 = Arc::new(std::sync::Barrier::new(2));
    let b_enter = Arc::clone(&enter_front3);
    let observed_bg_abort = Arc::new(AtomicBool::new(false));
    let aborted_flag = Arc::clone(&observed_bg_abort);
    let a_clock = MockClock::new(&profiles, &fe);
    let a_runner = Arc::new(
        MockClockRunner::new(Arc::clone(&a_clock), false)
            .with_route(Route::Npu)
            .with_split_frontend(true)
            .with_on_merged_frontend_tag(tag3, move |should_abort| {
                b_enter.wait();
                while !should_abort() {
                    thread::yield_now();
                }
                aborted_flag.store(true, Ordering::Release);
                FrontendMergedOutcome::Aborted
            }),
    );
    let mut a_model = KokoroEngineModel::new(mock_info(), a_runner.clone(), fe);
    a_model.set_next_sentence(Some(&sents[1]), &voice, 1.0);
    a_model.set_next_next_sentence(Some(&sents[2].text), &voice.id, 1.0);
    let mut sp = a_model.start(&sents[0], &voice, 1.0).expect("abort s0");
    let mut sink = VecSink::new();
    while sp.next(&mut sink).expect("abort n0").kind != StepKind::Done {}
    drop(sp);
    a_model.set_next_sentence(Some(&sents[2]), &voice, 1.0);
    a_model.set_next_next_sentence(Some(&sents[3].text), &voice.id, 1.0);
    let mut sp1 = a_model.start(&sents[1], &voice, 1.0).expect("abort s1");
    let mut sink1 = VecSink::new();
    while sp1.next(&mut sink1).expect("abort n1").kind != StepKind::Done {}
    drop(sp1);
    enter_front3.wait();
    a_model.clear_lookahead();
    assert!(
        observed_bg_abort.load(Ordering::Acquire),
        "NPU clear_lookahead() must flip bg_cancel so should_abort() triggers without Canceller"
    );
    assert_eq!(
        a_runner.f0n_calls.load(Ordering::Relaxed),
        3,
        "NPU clear_lookahead() must abort bg_task before f0n(sent_3) even without job Canceller"
    );
}
