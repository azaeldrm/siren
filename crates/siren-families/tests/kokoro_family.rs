// SPDX-License-Identifier: MIT

#![cfg(feature = "kokoro")]

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use siren_core::family::{
    AudioSink, Model, ModelInfo, Phone, Progress, Route, Sentence, StepKind, Voice,
};
use siren_core::gguf::GGUF_MAGIC;
use siren_core::package::{Package, PackageFile, PackageVoice};
use siren_core::phonemes::{EnglishAccent, EnglishPhonemizer, Lexicon};
use siren_core::{SirenError, SirenResult, SirenStatus};
use siren_families::kokoro::family::{
    KOKORO_MAX_SPEED, KOKORO_MIN_SPEED, KOKORO_PIECE_MAX_FRAMES, KOKORO_PIECE_MAX_PHONEMES,
    KokoroEngineModel, KokoroTextFrontend, family,
};
use siren_families::kokoro::runner::{HarSourceOutput, KokoroStageRunner, ProsodyOutput};
use siren_families::kokoro::weights::{
    KOKORO_SAMPLE_RATE, KOKORO_STYLE_FULL_DIM, KOKORO_STYLE_ROWS, KokoroAssets,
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

#[derive(Default)]
struct CallCounts {
    bert: AtomicUsize,
    text_cnn: AtomicUsize,
    prosody: AtomicUsize,
    f0n: AtomicUsize,
    har: AtomicUsize,
    decoder: AtomicUsize,
    istft: AtomicUsize,
}

struct MockStageRunner {
    route: Route,
    assets: KokoroAssets,
    counts: Arc<CallCounts>,
    frames_per_token: usize,
    fail_decoder_once: AtomicBool,
}

impl MockStageRunner {
    fn new(route: Route, counts: Arc<CallCounts>, frames_per_token: usize) -> Self {
        Self {
            route,
            assets: mock_assets(),
            counts,
            frames_per_token,
            fail_decoder_once: AtomicBool::new(false),
        }
    }

    fn with_fail_decoder_once(self) -> Self {
        self.fail_decoder_once.store(true, Ordering::Release);
        self
    }
}

fn mock_assets() -> KokoroAssets {
    let mut vocab_map = HashMap::new();
    for (id, ch) in (1i32..).zip("abcdefghijklmnopqrstuvwxyz ɡ.,;:!?".chars()) {
        vocab_map.insert(ch, id);
    }
    let mut voices = HashMap::new();
    for (v_idx, name) in ["af_heart", "am_adam"].into_iter().enumerate() {
        let mut table = vec![0.0f32; KOKORO_STYLE_ROWS * KOKORO_STYLE_FULL_DIM];
        for row in 0..KOKORO_STYLE_ROWS {
            let base = row * KOKORO_STYLE_FULL_DIM;
            table[base] = (v_idx + 1) as f32 * 0.01;
            table[base + 1] = row as f32 * 0.0001;
        }
        voices.insert(name.to_string(), table);
    }
    KokoroAssets {
        sample_rate: KOKORO_SAMPLE_RATE,
        default_voice: "af_heart".to_string(),
        voice_names: vec!["af_heart".to_string(), "am_adam".to_string()],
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
        voices: vec![
            Voice {
                id: "af_heart".to_string(),
                name: "Heart".to_string(),
                language: "en-US".to_string(),
            },
            Voice {
                id: "am_adam".to_string(),
                name: "Adam".to_string(),
                language: "en-US".to_string(),
            },
        ],
    }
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

impl KokoroStageRunner for MockStageRunner {
    fn route(&self) -> Route {
        self.route
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.counts.bert.fetch_add(1, Ordering::Relaxed);
        // Encode the token sequence checksum deterministically.
        Ok(tokens.iter().map(|&t| t as f32).collect())
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        self.counts.text_cnn.fetch_add(1, Ordering::Relaxed);
        Ok(vec![tokens.len() as f32])
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        _text_cnn: &[f32],
        n_tok: usize,
        _style_pred: &[f32],
        _speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        self.counts.prosody.fetch_add(1, Ordering::Relaxed);
        let phoneme_len = n_tok.saturating_sub(2);
        let n_frames = phoneme_len * self.frames_per_token;
        Ok(ProsodyOutput {
            durations: vec![self.frames_per_token as i32; n_tok],
            n_frames,
            shared: bert.to_vec(),
            asr: bert.to_vec(),
        })
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        _style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        self.counts.f0n.fetch_add(1, Ordering::Relaxed);
        let checksum: f32 = shared
            .iter()
            .enumerate()
            .map(|(i, v)| v * (i + 1) as f32)
            .sum();
        Ok((vec![checksum; n_frames.max(1)], vec![1.0; n_frames.max(1)]))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        _external_noise: Option<&[f32]>,
        _seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        self.counts.har.fetch_add(1, Ordering::Relaxed);
        Ok(HarSourceOutput {
            har_src: f0.to_vec(),
            har: vec![f0.first().copied().unwrap_or(0.0)],
            n_har: f0.len(),
        })
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        _n: &[f32],
        _har: &[f32],
        _n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        self.counts.decoder.fetch_add(1, Ordering::Relaxed);
        if self.fail_decoder_once.swap(false, Ordering::AcqRel) {
            return Err(SirenError::hardware_failed("mock decode failure"));
        }
        // Emit deterministic values in [-0.5, 0.5] derived from token sequence + style + frame count.
        let style_tag = style_dec.first().copied().unwrap_or(0.0);
        let f0_tag = f0.first().copied().unwrap_or(0.0);
        let mut spec = Vec::with_capacity(n_frames.max(1) + asr.len());
        for (i, &tok) in asr.iter().enumerate() {
            let v = ((tok * 0.013 + style_tag + f0_tag * 0.0001 + i as f32 * 0.001).sin()) * 0.5;
            spec.push(v);
        }
        spec.push((n_frames as f32 * 0.01).sin() * 0.5);
        Ok(spec)
    }

    fn run_istft(&self, spec: &[f32], _n_har: usize) -> SirenResult<Vec<f32>> {
        self.counts.istft.fetch_add(1, Ordering::Relaxed);
        Ok(spec.to_vec())
    }
}

fn run_to_end(model: &mut dyn Model, sent: &Sentence) -> (Vec<i16>, i32) {
    let mut speech = model
        .start(sent, &default_voice(), 1.0)
        .expect("start failed");
    let mut sink = VecSink::new();
    let mut unk = 0i32;
    loop {
        let step = speech.next(&mut sink).expect("next failed");
        unk += step.unknown_symbols;
        if step.kind == StepKind::Done {
            break;
        }
    }
    (sink.pcm, unk)
}

fn mock_frontend() -> KokoroTextFrontend {
    let lex_json = br#"{
        "a": "a",
        "b": "b",
        "c": "c",
        "d": "d",
        "e": "e",
        "f": "f",
        "g": "g",
        "h": "h",
        "abc": "abc",
        "def": "def",
        "hi": "xy",
        "hello": "hello",
        "world": "world"
    }"#;
    let lex = Lexicon::from_json_bytes(lex_json).expect("mock lexicon");
    let ph = Arc::new(EnglishPhonemizer::from_parts(EnglishAccent::Us, lex, None));
    KokoroTextFrontend::new(Some(ph), None)
}

#[test]
fn splits_over_510_symbols_in_order() {
    let counts = Arc::new(CallCounts::default());
    // Use 1 frame/token so the ~275-token halves stay under the 400-frame limit
    // and this test cleanly isolates the 510-symbol split path.
    let runner = Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&counts), 1));
    let mut model = KokoroEngineModel::new(mock_info(), runner, mock_frontend());

    let long_ph = "b ".repeat(KOKORO_PIECE_MAX_PHONEMES + 40);
    let sent = make_sentence(&long_ph);
    let (pcm, unk) = run_to_end(&mut model, &sent);

    assert_eq!(unk, 0);
    assert!(!pcm.is_empty());
    assert!(
        counts.bert.load(Ordering::Relaxed) >= 2,
        "expected >510 symbols to split into at least 2 pieces"
    );
    assert!(
        counts.bert.load(Ordering::Relaxed) >= counts.decoder.load(Ordering::Relaxed),
        "bert calls must be >= decoder calls"
    );
    assert!(counts.decoder.load(Ordering::Relaxed) >= 2);
}

#[test]
fn splits_and_retries_when_frames_exceed_limit() {
    let counts = Arc::new(CallCounts::default());
    // 100 frames per token: 7 tokens ("abc def") => 700 > 400 -> split into 3 + 3 => 300 each.
    let runner = Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&counts), 100));
    let mut model = KokoroEngineModel::new(mock_info(), runner, mock_frontend());

    let sent = make_sentence("abc def");
    let (pcm, unk) = run_to_end(&mut model, &sent);

    assert_eq!(unk, 0);
    assert!(!pcm.is_empty());
    // 1 rejected prepare attempt (>400 frames) + 2 successful prepares = 3 prosody calls, 2 decodes.
    assert!(counts.prosody.load(Ordering::Relaxed) >= 3);
    assert_eq!(counts.decoder.load(Ordering::Relaxed), 2);
}

#[test]
fn single_unsplittable_symbol_over_frame_limit_terminates() {
    let counts = Arc::new(CallCounts::default());
    let runner = Arc::new(MockStageRunner::new(
        Route::Cpu,
        Arc::clone(&counts),
        KOKORO_PIECE_MAX_FRAMES + 50,
    ));
    let mut model = KokoroEngineModel::new(mock_info(), runner, mock_frontend());

    let sent = make_sentence("b");
    let (pcm, unk) = run_to_end(&mut model, &sent);

    assert_eq!(unk, 0);
    assert!(!pcm.is_empty());
    assert_eq!(counts.prosody.load(Ordering::Relaxed), 1);
    assert_eq!(counts.decoder.load(Ordering::Relaxed), 1);
}

#[test]
fn resume_after_prepare_skips_frontend_and_matches_uninterrupted_pcm() {
    let sent = make_sentence("hello world");

    // Baseline uninterrupted run.
    let base_counts = Arc::new(CallCounts::default());
    let mut base_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, base_counts, 4)),
        mock_frontend(),
    );
    let (expected_pcm, expected_unk) = run_to_end(&mut base_model, &sent);

    // Route 1 prepares Phase A, fails in Phase B decode.
    let r1_counts = Arc::new(CallCounts::default());
    let mut r1_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(
            MockStageRunner::new(Route::Npu, Arc::clone(&r1_counts), 4).with_fail_decoder_once(),
        ),
        mock_frontend(),
    );
    let mut s1 = r1_model
        .start(&sent, &default_voice(), 1.0)
        .expect("start failed");
    let mut sink1 = VecSink::new();
    let prep_step = s1.next(&mut sink1).expect("Phase A prepare failed");
    assert_eq!(prep_step.kind, StepKind::More);
    assert!(sink1.pcm.is_empty());
    let progress: Progress = s1.progress();

    let err = s1.next(&mut sink1).expect_err("expected decode failure");
    assert_eq!(err.status, SirenStatus::HardwareFailed);
    assert_eq!(r1_counts.bert.load(Ordering::Relaxed), 1);
    assert_eq!(r1_counts.prosody.load(Ordering::Relaxed), 1);

    // Route 2 resumes from Progress and decodes straight from PreparedPiece.
    let r2_counts = Arc::new(CallCounts::default());
    let mut r2_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&r2_counts), 4)),
        mock_frontend(),
    );
    let mut s2 = r2_model.resume(&progress).expect("resume failed");
    let mut sink2 = VecSink::new();
    let mut unk = prep_step.unknown_symbols;
    loop {
        let step = s2.next(&mut sink2).expect("resumed next failed");
        unk += step.unknown_symbols;
        if step.kind == StepKind::Done {
            break;
        }
    }

    assert_eq!(r2_counts.bert.load(Ordering::Relaxed), 0);
    assert_eq!(r2_counts.text_cnn.load(Ordering::Relaxed), 0);
    assert_eq!(r2_counts.prosody.load(Ordering::Relaxed), 0);
    assert_eq!(r2_counts.f0n.load(Ordering::Relaxed), 0);
    assert_eq!(r2_counts.har.load(Ordering::Relaxed), 0);
    assert_eq!(r2_counts.decoder.load(Ordering::Relaxed), 1);
    assert_eq!(r2_counts.istft.load(Ordering::Relaxed), 1);
    assert_eq!(sink2.pcm, expected_pcm);
    assert_eq!(unk, expected_unk);
}

#[test]
fn multi_piece_resume_does_not_repeat_or_drop_audio_or_double_count_unknowns() {
    // 100 frames/token with 3 tokens per half => forces split into 2 pieces.
    // Emoji and CJK characters are counted as unknown by the phonemizer.
    let sent = make_sentence("abc 😀 def 你");

    let base_counts = Arc::new(CallCounts::default());
    let mut base_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, base_counts, 100)),
        mock_frontend(),
    );
    let (expected_pcm, expected_unk) = run_to_end(&mut base_model, &sent);
    assert_eq!(expected_unk, 2); // '😀' and '你'

    // Route 1 runs piece 0 through Phase A + Phase B.
    let r1_counts = Arc::new(CallCounts::default());
    let mut r1_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Npu, r1_counts, 100)),
        mock_frontend(),
    );
    let mut s1 = r1_model
        .start(&sent, &default_voice(), 1.0)
        .expect("start failed");
    let mut combined_pcm = Vec::new();
    let mut total_unk = 0i32;

    let mut sink1 = VecSink::new();
    let st_a = s1.next(&mut sink1).expect("piece 0 prepare");
    assert_eq!(st_a.kind, StepKind::More);
    total_unk += st_a.unknown_symbols;

    let st_b = s1.next(&mut sink1).expect("piece 0 decode");
    assert_eq!(st_b.kind, StepKind::More);
    total_unk += st_b.unknown_symbols;
    combined_pcm.extend_from_slice(&sink1.pcm);
    let progress = s1.progress();

    // Route 2 resumes from after piece 0.
    let r2_counts = Arc::new(CallCounts::default());
    let mut r2_model = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, r2_counts, 100)),
        mock_frontend(),
    );
    let mut s2 = r2_model.resume(&progress).expect("resume failed");
    let mut sink2 = VecSink::new();
    loop {
        let step = s2.next(&mut sink2).expect("resumed step");
        total_unk += step.unknown_symbols;
        if step.kind == StepKind::Done {
            break;
        }
    }
    combined_pcm.extend_from_slice(&sink2.pcm);

    assert_eq!(total_unk, expected_unk);
    assert_eq!(combined_pcm, expected_pcm);
}

#[test]
fn plain_text_is_phonemized_and_all_unknown_or_punct_produces_no_audio() {
    // Lexicon maps "hi" -> "xy", proving plain text never bypasses the phonemizer.
    let c_plain = Arc::new(CallCounts::default());
    let mut m_plain = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&c_plain), 2)),
        mock_frontend(),
    );
    let (pcm_hi, unk_hi) = run_to_end(&mut m_plain, &make_sentence("hi"));
    assert_eq!(unk_hi, 0);
    assert!(!pcm_hi.is_empty());

    let c_direct = Arc::new(CallCounts::default());
    let mut m_direct = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&c_direct), 2)),
        KokoroTextFrontend::new(
            Some(Arc::new(EnglishPhonemizer::from_parts(
                EnglishAccent::Us,
                Lexicon::from_json_bytes(br#"{"hi": "xy"}"#).unwrap(),
                None,
            ))),
            None,
        ),
    );
    let (pcm_xy, _) = run_to_end(&mut m_direct, &make_sentence("hi"));
    assert_eq!(pcm_hi, pcm_xy);

    // Emoji-only emits 0 samples and reports unknown count.
    let (pcm_empty, unk_empty) = run_to_end(&mut m_plain, &make_sentence("😀你"));
    assert!(pcm_empty.is_empty());
    assert_eq!(unk_empty, 2);

    // Punctuation-only emits 0 samples and does not call backend.
    let c_punct = Arc::new(CallCounts::default());
    let mut m_punct = KokoroEngineModel::new(
        mock_info(),
        Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&c_punct), 2)),
        mock_frontend(),
    );
    let (pcm_punct, unk_punct) = run_to_end(&mut m_punct, &make_sentence("...!?"));
    assert!(pcm_punct.is_empty());
    assert_eq!(unk_punct, 0);
    assert_eq!(c_punct.bert.load(Ordering::Relaxed), 0);

    // Missing UK files returns SirenStatus::InvalidUse for UK voice while US voice succeeds.
    let uk_voice = Voice {
        id: "af_heart".to_string(),
        name: "UK Test".to_string(),
        language: "en-GB".to_string(),
    };
    let err = m_plain
        .start(&make_sentence("hello"), &uk_voice, 1.0)
        .err()
        .expect("expected missing UK phoneme files error");
    assert_eq!(err.status, SirenStatus::InvalidUse);
}

#[test]
fn family_check_rejects_missing_model_wrong_family_and_corrupt_gguf() {
    let fam = family();
    assert_eq!(fam.id(), "kokoro");
    assert_eq!(
        fam.routes(
            &Package {
                dir: PathBuf::from("."),
                format: 1,
                id: "x".to_string(),
                family: "kokoro".to_string(),
                name: "X".to_string(),
                license: "Apache-2.0".to_string(),
                languages: vec!["en-US".to_string()],
                default_voice: "af_heart".to_string(),
                files: Default::default(),
                optional_missing_files: Default::default(),
                voices: vec![PackageVoice {
                    id: "af_heart".to_string(),
                    name: "Heart".to_string(),
                    language: "en-US".to_string(),
                    file_role: None,
                }],
            },
            &Phone::default()
        ),
        vec![Route::Cpu]
    );

    // Missing model role.
    let missing_pkg = Package {
        dir: PathBuf::from("."),
        format: 1,
        id: "x".to_string(),
        family: "kokoro".to_string(),
        name: "X".to_string(),
        license: "Apache-2.0".to_string(),
        languages: vec!["en-US".to_string()],
        default_voice: "af_heart".to_string(),
        files: Default::default(),
        optional_missing_files: Default::default(),
        voices: vec![PackageVoice {
            id: "af_heart".to_string(),
            name: "Heart".to_string(),
            language: "en-US".to_string(),
            file_role: None,
        }],
    };
    let err = fam.check(&missing_pkg).expect_err("expected missing model");
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    // Wrong family.
    let mut wrong_pkg = missing_pkg.clone();
    wrong_pkg.family = "other".to_string();
    let err = fam.check(&wrong_pkg).expect_err("expected wrong family");
    assert_eq!(err.status, SirenStatus::ModelInvalid);

    // Corrupt/truncated GGUF.
    let tmp = std::env::temp_dir().join(format!(
        "siren-kokoro-check-corrupt-{}.gguf",
        std::process::id()
    ));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&GGUF_MAGIC);
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    fs::write(&tmp, &bytes).expect("write corrupt gguf");

    let mut corrupt_pkg = missing_pkg;
    corrupt_pkg.files.insert(
        "model".to_string(),
        PackageFile {
            path: "corrupt.gguf".to_string(),
            resolved_path: tmp.clone(),
            size: bytes.len() as u64,
            sha256: "0".repeat(64),
        },
    );
    let err = fam
        .check(&corrupt_pkg)
        .expect_err("expected corrupt gguf error");
    assert_eq!(err.status, SirenStatus::ModelInvalid);
    let _ = fs::remove_file(&tmp);

    // Missing/partial/corrupt phoneme files when GGUF is real.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let real_gguf = [
        manifest_dir.join("../../.local/scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
        manifest_dir.join("../../../../scratch/kokoro-model/siren-kokoro-82m-f16.gguf"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    if let Some(real_gguf) = real_gguf {
        let gguf_size = fs::metadata(&real_gguf).unwrap().len();
        let base_pkg = Package {
            dir: PathBuf::from("."),
            format: 1,
            id: "kokoro-check".to_string(),
            family: "kokoro".to_string(),
            name: "Kokoro".to_string(),
            license: "Apache-2.0".to_string(),
            languages: vec!["en-US".to_string()],
            default_voice: "af_heart".to_string(),
            files: [(
                "model".to_string(),
                PackageFile {
                    path: "siren-kokoro-82m-f16.gguf".to_string(),
                    resolved_path: real_gguf,
                    size: gguf_size,
                    sha256: "0".repeat(64),
                },
            )]
            .into_iter()
            .collect(),
            optional_missing_files: Default::default(),
            voices: vec![PackageVoice {
                id: "af_heart".to_string(),
                name: "Heart".to_string(),
                language: "en-US".to_string(),
                file_role: None,
            }],
        };

        // Missing phoneme files.
        let err = fam
            .check(&base_pkg)
            .expect_err("expected missing phoneme files error");
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        // Corrupt lexicon + g2p files.
        let bad_lex =
            std::env::temp_dir().join(format!("siren-kokoro-bad-lex-{}.json", std::process::id()));
        let bad_g2p =
            std::env::temp_dir().join(format!("siren-kokoro-bad-g2p-{}.bin", std::process::id()));
        fs::write(&bad_lex, b"{not valid json").expect("write bad lex");
        fs::write(&bad_g2p, b"not a g2p file").expect("write bad g2p");

        let mut partial_pkg = base_pkg.clone();
        partial_pkg.files.insert(
            "lexicon.en-us".to_string(),
            PackageFile {
                path: "bad_lex.json".to_string(),
                resolved_path: bad_lex.clone(),
                size: 15,
                sha256: "0".repeat(64),
            },
        );
        let err = fam
            .check(&partial_pkg)
            .expect_err("expected partial phoneme pair error");
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        let mut bad_pair_pkg = partial_pkg;
        bad_pair_pkg.files.insert(
            "g2p.en-us".to_string(),
            PackageFile {
                path: "bad_g2p.bin".to_string(),
                resolved_path: bad_g2p.clone(),
                size: 14,
                sha256: "0".repeat(64),
            },
        );
        let err = fam
            .check(&bad_pair_pkg)
            .expect_err("expected corrupt phoneme files error");
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        let _ = fs::remove_file(&bad_lex);
        let _ = fs::remove_file(&bad_g2p);
    }
}

#[test]
fn resume_without_payload_rejects_delivered_samples_and_allows_zero() {
    let counts = Arc::new(CallCounts::default());
    let runner = Arc::new(MockStageRunner::new(Route::Cpu, Arc::clone(&counts), 2));
    let mut model = KokoroEngineModel::new(mock_info(), runner, mock_frontend());

    let sent = make_sentence("hello");
    let mid_progress = Progress {
        family_id: "kokoro".to_string(),
        sentence: sent.clone(),
        voice: default_voice(),
        speed: 1.0,
        samples_delivered: 480,
        state: None,
    };
    let err = match model.resume(&mid_progress) {
        Ok(_) => panic!("mid-sentence resume without state must fail"),
        Err(e) => e,
    };
    assert_eq!(err.status, SirenStatus::InvalidUse);

    let fresh_progress = Progress {
        samples_delivered: 0,
        ..mid_progress
    };
    let mut speech = model
        .resume(&fresh_progress)
        .expect("resume at sample 0 without state starts cleanly");
    let mut sink = VecSink::new();
    loop {
        let step = speech.next(&mut sink).expect("next failed");
        if step.kind == StepKind::Done {
            break;
        }
    }
    assert!(!sink.pcm.is_empty());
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
    model_dir: &std::path::Path,
    threads: usize,
) -> (KokoroEngineModel, KokoroTextFrontend) {
    let package = siren_core::package::load_package(model_dir).expect("load kokoro package");
    let gguf_path = model_dir.join("siren-kokoro-82m-f16.gguf");
    let weights = siren_families::kokoro::weights::KokoroWeights::load(&gguf_path)
        .expect("load kokoro weights");
    let frontend = KokoroTextFrontend::load_package(&package).expect("load kokoro frontend");
    let info = ModelInfo::from_package(
        &package,
        weights.assets.sample_rate as i32,
        KOKORO_MIN_SPEED,
        KOKORO_MAX_SPEED,
    );
    let runner = Arc::new(siren_families::kokoro::runner::CpuStageRunner::new(
        weights, threads,
    ));
    (
        KokoroEngineModel::new(info, runner, frontend.clone()),
        frontend,
    )
}

#[test]
fn cpu_stepped_decode_matches_whole_sentence_bit_identically() {
    let Some(model_dir) = find_real_kokoro_model_dir() else {
        eprintln!(
            "skipping cpu_stepped_decode_matches_whole_sentence_bit_identically: model missing"
        );
        return;
    };
    let text = "When the log file was rotated, the reader compared sizes instead of the first bytes, so it started over and sent the whole history again.";
    let (mut stepped_model, frontend) = open_real_cpu_model(&model_dir, 2);
    let (phonemes, _) = frontend
        .phonemize_for_language(text, "en-US")
        .expect("phonemize");

    let oracle =
        siren_families::kokoro::KokoroModel::load(&model_dir.join("siren-kokoro-82m-f16.gguf"))
            .expect("load oracle model");
    let pool = siren_cpu::CpuPool::new(2);
    let oracle_out = oracle
        .synthesize_phonemes(
            &pool,
            &phonemes,
            "af_heart",
            1.0,
            siren_families::kokoro::family::KOKORO_DEFAULT_SEED,
        )
        .expect("oracle synthesis");
    let expected_pcm: Vec<i16> = oracle_out
        .audio
        .iter()
        .map(|&s| siren_core::wav::float_to_pcm16(s))
        .collect();

    let sent = make_sentence(text);
    let mut speech = stepped_model
        .start(&sent, &default_voice(), 1.0)
        .expect("start stepped");
    let mut sink = VecSink::new();
    let mut step_ms = Vec::new();
    let t_total = std::time::Instant::now();
    loop {
        let t0 = std::time::Instant::now();
        let step = speech.next(&mut sink).expect("stepped next");
        step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        if step.kind == StepKind::Done {
            break;
        }
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(sink.pcm.len(), expected_pcm.len());
    assert_eq!(sink.pcm, expected_pcm);

    let max_ms = step_ms.iter().copied().fold(0.0f64, f64::max);
    eprintln!(
        "stepped single sentence (threads=2, frames={}): steps={}, max_ms={:.2}, total_ms={:.2}",
        oracle_out.n_frames,
        step_ms.len(),
        max_ms,
        total_ms
    );
    assert!(
        step_ms.len() > 10,
        "expected incremental CPU stepping to produce many bounded steps, got {}",
        step_ms.len()
    );
}

#[test]
fn cpu_stepped_cancel_and_yield_respond_promptly() {
    let Some(model_dir) = find_real_kokoro_model_dir() else {
        eprintln!("skipping cpu_stepped_cancel_and_yield_respond_promptly: model missing");
        return;
    };
    let sentences = [
        "I looked through the session readers and found why the offset was reset.",
        "When the log file was rotated, the reader compared sizes instead of the first bytes, so it started over and sent the whole history again.",
        "I changed it to keep a short fingerprint of the beginning, added a test that rotates the file twice, and ran the full check, which passes.",
        "The next step is to watch it on the phone for a day to make sure nothing else resets.",
    ];
    let mut global_max = 0.0f64;
    for threads in [2, 6] {
        let (mut model, _frontend) = open_real_cpu_model(&model_dir, threads);
        for (idx, text) in sentences.iter().enumerate() {
            let sent = make_sentence(text);
            let mut speech = model.start(&sent, &default_voice(), 1.0).expect("start");
            let mut sink = VecSink::new();
            let mut step_ms = Vec::new();
            let t_total = std::time::Instant::now();
            loop {
                let t0 = std::time::Instant::now();
                let step = speech.next(&mut sink).expect("next");
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                step_ms.push((step_ms.len(), dt));
                if step.kind == StepKind::Done {
                    break;
                }
            }
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let mut sorted: Vec<f64> = step_ms.iter().map(|&(_, d)| d).collect();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let max_ms = *sorted.last().unwrap_or(&0.0);
            let med_ms = sorted[sorted.len() / 2];
            let p95_idx = ((sorted.len() - 1) as f64 * 0.95).ceil() as usize;
            let p95_ms = sorted[p95_idx.min(sorted.len() - 1)];
            global_max = global_max.max(max_ms);

            let mut top5 = step_ms.clone();
            top5.sort_by(|a, b| b.1.total_cmp(&a.1));
            top5.truncate(5);
            let top5_str: Vec<String> =
                top5.iter().map(|(i, d)| format!("#{i}:{d:.1}ms")).collect();
            eprintln!(
                "S{idx} (t={threads}): steps={}, max={max_ms:.1}ms, p95={p95_ms:.1}ms, med={med_ms:.1}ms, total={total_ms:.1}ms, top5=[{}]",
                step_ms.len(),
                top5_str.join(", ")
            );
        }
    }

    assert!(
        global_max < 800.0,
        "expected every CPU step < 800ms on PC (threads=2/6), got max {global_max:.1}ms"
    );

    // Simulate cancel flag observed between next() calls on the longest sentence.
    let (mut model, _frontend) = open_real_cpu_model(&model_dir, 2);
    let sent = make_sentence(sentences[2]);
    let mut speech = model.start(&sent, &default_voice(), 1.0).expect("start");
    let mut sink = VecSink::new();
    let cancel_after_step = 10usize;
    let mut cancel_latency_ms = 0.0f64;
    for i in 0..=cancel_after_step {
        let t0 = std::time::Instant::now();
        let step = speech.next(&mut sink).expect("next");
        if i == cancel_after_step {
            cancel_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
            break;
        }
        if step.kind == StepKind::Done {
            break;
        }
    }
    assert!(
        cancel_latency_ms < 800.0,
        "cancel response latency too high: {cancel_latency_ms:.1}ms"
    );
}

#[test]
fn cpu_resume_after_mid_decode_drop_matches_uninterrupted_pcm() {
    let Some(model_dir) = find_real_kokoro_model_dir() else {
        eprintln!(
            "skipping cpu_resume_after_mid_decode_drop_matches_uninterrupted_pcm: model missing"
        );
        return;
    };
    let text = "I looked through the session readers and found why the offset was reset.";
    let sent = make_sentence(text);

    let (mut base_model, _) = open_real_cpu_model(&model_dir, 2);
    let (expected_pcm, expected_unk) = run_to_end(&mut base_model, &sent);

    let (mut r1_model, _) = open_real_cpu_model(&model_dir, 2);
    let mut s1 = r1_model
        .start(&sent, &default_voice(), 1.0)
        .expect("start r1");
    let mut sink1 = VecSink::new();
    let mut unk = 0i32;
    // Advance through Phase A (3 steps) + several Phase B decode steps.
    for _ in 0..12 {
        let step = s1.next(&mut sink1).expect("r1 next");
        unk += step.unknown_symbols;
        assert_eq!(step.kind, StepKind::More);
    }
    assert!(sink1.pcm.is_empty());
    let progress = s1.progress();
    drop(s1);

    let (mut r2_model, _) = open_real_cpu_model(&model_dir, 2);
    let mut s2 = r2_model.resume(&progress).expect("resume r2");
    let mut sink2 = VecSink::new();
    loop {
        let step = s2.next(&mut sink2).expect("r2 next");
        unk += step.unknown_symbols;
        if step.kind == StepKind::Done {
            break;
        }
    }
    assert_eq!(unk, expected_unk);
    assert_eq!(sink2.pcm, expected_pcm);
}
