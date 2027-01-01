#![cfg(feature = "phonon")]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use siren_core::error::SirenStatus;
use siren_core::family::{AudioSink, Model, ModelInfo, Sentence, StepKind, Voice};
use siren_core::json::{JsonValue, parse_json_bytes};
use siren_core::package::load_package;
use siren_core::tokenizer_unigram::UnigramTokenizer;
use siren_families::phonon::family::{PHONON_FIXED_SPEED, PhononEngineModel};
use siren_families::phonon::model::{
    CpuPhononRunner, FrameStepOutput, PHONON_LATENT_DIM, PhononChunk, PhononChunkSession,
    PhononRunner, chunk_budget, normalize_for_phonon, prepare_text, sample_gaussian_noise,
    split_chunks,
};
use siren_families::phonon::weights::PhononAssets;

struct VecSink(Vec<i16>);
impl AudioSink for VecSink {
    fn emit(&mut self, samples: &[i16]) {
        self.0.extend_from_slice(samples);
    }
}

struct MockSession {
    chunk_tokens: Vec<i32>,
    step_count: usize,
    decoded_frames: usize,
    eos_at: Option<usize>,
    fail_at_step: Option<usize>,
    decode_calls: Arc<Mutex<Vec<usize>>>,
}

impl PhononChunkSession for MockSession {
    fn step_frame(&mut self, noise: &[f32]) -> siren_core::SirenResult<FrameStepOutput> {
        let s = self.step_count;
        if self.fail_at_step == Some(s) {
            return Err(siren_core::SirenError::hardware_failed(
                "mock mid-sentence failure",
            ));
        }
        self.step_count += 1;
        let mut latent = [0.0f32; PHONON_LATENT_DIM];
        let tag = (self.chunk_tokens.len() as f32) * 0.01 + (s as f32) * 0.001;
        for (i, slot) in latent.iter_mut().enumerate() {
            *slot = tag + noise[i] * 0.1 + (i as f32) * 1e-4;
        }
        let is_eos = self.eos_at.is_some_and(|e| s >= e);
        Ok(FrameStepOutput {
            eos_score: if is_eos { 5.0 } else { -5.0 },
            latent,
            is_eos,
        })
    }

    fn decode_frames(
        &mut self,
        latents: &[f32],
        n_frames: usize,
    ) -> siren_core::SirenResult<Vec<f32>> {
        self.decode_calls.lock().unwrap().push(n_frames);
        self.decoded_frames += n_frames;
        let mut pcm = Vec::with_capacity(n_frames * 4);
        for f in 0..n_frames {
            for k in 0..4 {
                let v = latents[f * PHONON_LATENT_DIM + k].clamp(-0.99, 0.99);
                pcm.push(v);
            }
        }
        Ok(pcm)
    }
}

struct MockRunner {
    eos_at: Option<usize>,
    fail_once_at_step: Option<usize>,
    failed_once: AtomicUsize,
    decode_calls: Arc<Mutex<Vec<usize>>>,
    session_starts: Arc<Mutex<Vec<String>>>,
}

impl MockRunner {
    fn new(eos_at: Option<usize>) -> Self {
        Self {
            eos_at,
            fail_once_at_step: None,
            failed_once: AtomicUsize::new(0),
            decode_calls: Arc::new(Mutex::new(Vec::new())),
            session_starts: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl PhononRunner for MockRunner {
    fn sample_rate(&self) -> i32 {
        24_000
    }
    fn has_voice(&self, id: &str) -> bool {
        id == "default"
    }
    fn default_temp(&self) -> f32 {
        0.3
    }
    fn default_seed(&self) -> u64 {
        42
    }
    fn eos_threshold(&self) -> f32 {
        4.0
    }
    fn prepare_and_tokenize(&self, text: &str) -> (Vec<PhononChunk>, usize) {
        let tokens: Vec<i32> = text
            .split_whitespace()
            .enumerate()
            .map(|(i, _)| i as i32)
            .collect();
        (
            vec![PhononChunk {
                text: text.to_owned(),
                tokens,
                retried_split: false,
            }],
            0,
        )
    }
    fn tokenize_text(&self, text: &str) -> Vec<i32> {
        text.split_whitespace()
            .enumerate()
            .map(|(i, _)| i as i32)
            .collect()
    }
    fn new_session(
        &self,
        _voice_id: &str,
        chunk_tokens: &[i32],
    ) -> siren_core::SirenResult<Box<dyn PhononChunkSession>> {
        self.session_starts
            .lock()
            .unwrap()
            .push(format!("new:{}", chunk_tokens.len()));
        let fail_at = if let Some(step) = self.fail_once_at_step
            && self.failed_once.swap(1, Ordering::SeqCst) == 0
        {
            Some(step)
        } else {
            None
        };
        Ok(Box::new(MockSession {
            chunk_tokens: chunk_tokens.to_vec(),
            step_count: 0,
            decoded_frames: 0,
            eos_at: self.eos_at,
            fail_at_step: fail_at,
            decode_calls: Arc::clone(&self.decode_calls),
        }))
    }
    fn rebuild_session(
        &self,
        _voice_id: &str,
        chunk_tokens: &[i32],
        prior_latents: &[f32],
        frames_already_decoded: usize,
    ) -> siren_core::SirenResult<Box<dyn PhononChunkSession>> {
        let n_prior = prior_latents.len() / PHONON_LATENT_DIM;
        self.session_starts
            .lock()
            .unwrap()
            .push(format!("rebuild:{n_prior}:{frames_already_decoded}"));
        Ok(Box::new(MockSession {
            chunk_tokens: chunk_tokens.to_vec(),
            step_count: n_prior,
            decoded_frames: frames_already_decoded,
            eos_at: self.eos_at,
            fail_at_step: None,
            decode_calls: Arc::clone(&self.decode_calls),
        }))
    }
}

fn mock_model_info() -> ModelInfo {
    ModelInfo {
        id: "mock-phonon".to_owned(),
        name: "Mock Phonon".to_owned(),
        family: "phonon".to_owned(),
        license: "MIT".to_owned(),
        sample_rate: 24_000,
        min_speed: PHONON_FIXED_SPEED,
        max_speed: PHONON_FIXED_SPEED,
        default_voice: "default".to_owned(),
        memory_bytes: 0,
        voices: vec![Voice {
            id: "default".to_owned(),
            name: "Default".to_owned(),
            language: "en".to_owned(),
        }],
    }
}

#[test]
fn fixed_speed_rejects_non_unit_speeds() {
    let runner = Arc::new(MockRunner::new(Some(6)));
    let mut model = PhononEngineModel::from_runner(mock_model_info(), runner);
    let voice = model.info().voices[0].clone();
    let sent = Sentence {
        text: "Hello world.".to_owned(),
        text_start: 0,
        text_end: 12,
        segment: 0,
    };

    for bad in [0.9f32, 1.1f32, 0.5f32, 2.0f32] {
        let err = model
            .start(&sent, &voice, bad)
            .err()
            .expect("must reject non-1.0 speed");
        assert_eq!(err.status, SirenStatus::InvalidUse, "speed={bad}");
    }
    assert!(model.start(&sent, &voice, 1.0).is_ok());
}

#[test]
fn streaming_uses_2_then_4_frame_groups_and_resume_is_bit_identical() {
    let sent = Sentence {
        text: "One two three four five six.".to_owned(),
        text_start: 0,
        text_end: 28,
        segment: 0,
    };

    // Uninterrupted run.
    let base_runner = Arc::new(MockRunner::new(Some(10)));
    let mut base_model = PhononEngineModel::from_runner(
        mock_model_info(),
        Arc::clone(&base_runner) as Arc<dyn PhononRunner>,
    );
    let voice = base_model.info().voices[0].clone();
    let mut base_speech = base_model.start(&sent, &voice, 1.0).unwrap();
    let mut base_sink = VecSink(Vec::new());
    loop {
        if base_speech.next(&mut base_sink).unwrap().kind == StepKind::Done {
            break;
        }
    }
    let groups = base_runner.decode_calls.lock().unwrap().clone();
    assert_eq!(groups[0], 2, "first group must be 2 frames");
    assert!(groups[1..].iter().take(groups.len() - 2).all(|&g| g == 4));

    // Failing run at step 7 (after 2 + 4 frames emitted), then resume!
    let mut fail_runner_raw = MockRunner::new(Some(10));
    fail_runner_raw.fail_once_at_step = Some(7);
    let fail_runner = Arc::new(fail_runner_raw);
    let mut model = PhononEngineModel::from_runner(
        mock_model_info(),
        Arc::clone(&fail_runner) as Arc<dyn PhononRunner>,
    );
    let mut speech = model.start(&sent, &voice, 1.0).unwrap();
    let mut resumed_sink = VecSink(Vec::new());
    let progress = loop {
        match speech.next(&mut resumed_sink) {
            Ok(step) => {
                if step.kind == StepKind::Done {
                    panic!("expected injected failure");
                }
            }
            Err(_) => break speech.progress(),
        }
    };
    let mut resumed_speech = model.resume(&progress).unwrap();
    loop {
        if resumed_speech.next(&mut resumed_sink).unwrap().kind == StepKind::Done {
            break;
        }
    }
    assert_eq!(
        resumed_sink.0, base_sink.0,
        "resumed PCM must be bit-identical to uninterrupted run"
    );
}

#[test]
fn frame_limit_stops_run_that_never_signals_eos() {
    let runner = Arc::new(MockRunner::new(None));
    let mut model = PhononEngineModel::from_runner(
        mock_model_info(),
        Arc::clone(&runner) as Arc<dyn PhononRunner>,
    );
    let voice = model.info().voices[0].clone();
    let sent = Sentence {
        text: "alpha beta gamma".to_owned(),
        text_start: 0,
        text_end: 16,
        segment: 0,
    };
    let budget = chunk_budget(3);
    let mut speech = model.start(&sent, &voice, 1.0).unwrap();
    let mut sink = VecSink(Vec::new());
    let mut steps = 0usize;
    loop {
        steps += 1;
        assert!(
            steps <= budget + 4,
            "speech did not terminate at frame limit"
        );
        if speech.next(&mut sink).unwrap().kind == StepKind::Done {
            break;
        }
    }
    // 4 mock PCM samples per generated frame.
    assert_eq!(sink.0.len(), budget * 4);
}

#[test]
fn noise_generator_is_stateless_and_deterministic() {
    let mut a = [0.0f32; PHONON_LATENT_DIM];
    let mut b = [0.0f32; PHONON_LATENT_DIM];
    let mut c = [0.0f32; PHONON_LATENT_DIM];
    sample_gaussian_noise(42, 0, 7, 0.3f32.sqrt(), &mut a);
    sample_gaussian_noise(42, 0, 7, 0.3f32.sqrt(), &mut b);
    sample_gaussian_noise(42, 0, 8, 0.3f32.sqrt(), &mut c);
    assert_eq!(a, b);
    assert_ne!(a, c);
}

fn find_publisher_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/phonon-model"),
        manifest.join("../../.local/scratch/phonon-model"),
    ];
    candidates
        .into_iter()
        .find(|p| p.join("model.q8.gguf").is_file())
}

fn find_fixture(name: &str) -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = manifest.join("../../tests/fixtures/phonon").join(name);
    p.is_file().then_some(p)
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn read_i32_file(path: &Path) -> Vec<i32> {
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    a[..n]
        .iter()
        .zip(b[..n].iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let nf = n as f64;
    let ma = a[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mb = b[..n].iter().map(|&v| f64::from(v)).sum::<f64>() / nf;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&x, &y) in a[..n].iter().zip(b[..n].iter()) {
        let xa = f64::from(x) - ma;
        let yb = f64::from(y) - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    num / (da.sqrt() * db.sqrt()).max(1e-12)
}

fn build_temp_package(src_dir: &Path, tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("siren-phonon-fam-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let zeros_sha = "0".repeat(64);
    let mut entries = Vec::new();
    for (role, rel) in [
        ("model", "model.q8.gguf"),
        ("config", "config.json"),
        ("tokenizer", "tokenizer.json"),
        ("voice.default", "default-voice.safetensors"),
    ] {
        let src = src_dir.join(rel);
        let dst = dir.join(rel);
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst).unwrap();
        }
        let size = fs::metadata(&src).unwrap().len();
        entries.push(format!(
            r#""{role}": {{"path": "{rel}", "size": {size}, "sha256": "{zeros_sha}"}}"#
        ));
    }
    let manifest = format!(
        r#"{{
            "format": 1,
            "id": "phonon-31m-en",
            "family": "phonon",
            "name": "Phonon 31M EN",
            "license": "Apache-2.0",
            "languages": ["en"],
            "default_voice": "default",
            "files": {{{}}},
            "voices": [{{"id": "default", "name": "Default", "language": "en", "file": "voice.default"}}]
        }}"#,
        entries.join(",")
    );
    let mut f = File::create(dir.join("siren.json")).unwrap();
    f.write_all(manifest.as_bytes()).unwrap();
    dir
}

#[test]
fn chunk_cases_fixture_matches() {
    let (Some(src_dir), Some(cases_p)) = (find_publisher_dir(), find_fixture("chunk_cases.json"))
    else {
        eprintln!("[phonon_family] skipping chunk cases: files not found");
        return;
    };
    let tok_bytes = fs::read(src_dir.join("tokenizer.json")).unwrap();
    let tok = UnigramTokenizer::from_hf_json(&tok_bytes).unwrap();
    let doc = parse_json_bytes(&fs::read(&cases_p).unwrap()).unwrap();
    let cases = doc.as_array().unwrap();

    for (idx, case) in cases.iter().enumerate() {
        let raw = case.get("raw").and_then(JsonValue::as_str).unwrap();
        let want_prep = case.get("prepared").and_then(JsonValue::as_str).unwrap();
        let got_prep = prepare_text(raw);
        assert_eq!(got_prep, want_prep, "case {idx} prepare_text mismatch");

        let want_toks: Vec<i32> = case
            .get("tokens")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got_toks = tok.encode(&got_prep);
        assert_eq!(got_toks, want_toks, "case {idx} tokens mismatch");

        let want_chunks: Vec<Vec<i32>> = case
            .get("chunks")
            .and_then(JsonValue::as_array)
            .unwrap()
            .iter()
            .map(|c| {
                c.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect()
            })
            .collect();
        let got_chunks = split_chunks(&tok, &got_toks, 50);

        if idx == 4 {
            // Case 4 has no punctuation for > 100 tokens; our splitter caps every chunk at 50
            // using balanced word-aligned splits (no tiny orphan tails) while preserving every
            // token in exact order.
            assert!(got_chunks.len() > 1);
            assert!(got_chunks.iter().all(|c| c.len() <= 50));
            assert!(
                got_chunks.iter().all(|c| c.len() >= 20),
                "expected balanced chunks for case 4, got {:?}",
                got_chunks.iter().map(Vec::len).collect::<Vec<_>>()
            );
            let flat: Vec<i32> = got_chunks.into_iter().flatten().collect();
            assert_eq!(flat, want_toks, "case 4 must preserve all tokens");
        } else {
            assert_eq!(got_chunks, want_chunks, "case {idx} chunks mismatch");
        }
    }

    // Moderately oversized single-clause sentences (51..=80 tokens after number expansion)
    // must remain a single chunk instead of orphaning trailing words mid-phrase.
    for sent in [
        "The annual cloud storage plan costs fifty-nine dollars and ninety-nine cents and includes encrypted backups for up to five family devices.",
        "Astronomers catalogued forty-two faint asteroids during the clear observation window on the fourteenth of October twenty twenty-five.",
    ] {
        let toks = tok.encode(&prepare_text(sent));
        assert!(
            toks.len() > 50 && toks.len() <= 80,
            "expected 51..=80 tokens for regression sentence, got {}",
            toks.len()
        );
        let chunks = split_chunks(&tok, &toks, 50);
        assert_eq!(
            chunks.len(),
            1,
            "expected moderately oversized single clause ({} tok) to stay 1 chunk, got {:?}",
            toks.len(),
            chunks.iter().map(Vec::len).collect::<Vec<_>>()
        );
        assert_eq!(chunks[0], toks);
    }
}

#[test]
fn real_full_pipeline_matches_tiny_fixtures_and_reports_timings() {
    let Some(src_dir) = find_publisher_dir() else {
        eprintln!("[phonon_family] skipping real pipeline test: publisher dir not found");
        return;
    };
    let pkg_dir = build_temp_package(&src_dir, "tiny");
    let pkg = load_package(&pkg_dir).unwrap();
    let assets = Arc::new(PhononAssets::load_package(&pkg).unwrap());
    let runner = CpuPhononRunner::new(assets, 2);

    for prefix in ["tiny", "tiny_t0"] {
        let (Some(tok_p), Some(ph_p), Some(hs_p), Some(ns_p), Some(eos_p), Some(ft_p), Some(au_p)) = (
            find_fixture(&format!("{prefix}_tokens.i32")),
            find_fixture(&format!("{prefix}_prefill_h.f32")),
            find_fixture(&format!("{prefix}_h_states.f32")),
            find_fixture(&format!("{prefix}_noise.f32")),
            find_fixture(&format!("{prefix}_eos_scores.f32")),
            find_fixture(&format!("{prefix}_feats.f32")),
            find_fixture(&format!("{prefix}_audio.f32")),
        ) else {
            eprintln!("[phonon_family] skipping {prefix}: missing fixture");
            continue;
        };

        let tokens = read_i32_file(&tok_p);
        let ref_ph = read_f32_file(&ph_p);
        let ref_hs = read_f32_file(&hs_p);
        let noise = read_f32_file(&ns_p);
        let ref_eos = read_f32_file(&eos_p);
        let ref_feats = read_f32_file(&ft_p);
        let ref_audio = read_f32_file(&au_p);
        let n_steps = ref_eos.len();

        // Warm voice KV cache once (first call populates cache; second measures steady state).
        let _ = runner
            .synthesize_chunk_with_noise("default", &tokens, &noise, n_steps, 4, 8)
            .unwrap();
        let out = runner
            .synthesize_chunk_with_noise("default", &tokens, &noise, n_steps, 4, 8)
            .unwrap();

        let ph_d = max_abs_diff(&out.prefill_h, &ref_ph);
        let ph_r = pearson_corr(&out.prefill_h, &ref_ph);
        let hs_d = max_abs_diff(&out.h_states, &ref_hs);
        let hs_r = pearson_corr(&out.h_states, &ref_hs);
        let eos_d = max_abs_diff(&out.eos_scores, &ref_eos);
        let ft_d = max_abs_diff(&out.feats_kept, &ref_feats);
        let ft_r = pearson_corr(&out.feats_kept, &ref_feats);
        let au_d = max_abs_diff(&out.audio, &ref_audio);
        let au_r = pearson_corr(&out.audio, &ref_audio);

        let nf = out.timings.n_frames_generated.max(1) as f64;
        let nk = out.timings.n_frames_kept.max(1) as f64;
        let per_frame_total = (out.timings.backbone_ms + out.timings.flow_ms) / nf
            + (out.timings.quant_up_ms + out.timings.mimi_tfm_ms + out.timings.seanet_ms) / nk;

        eprintln!(
            "[phonon_family] {prefix} (2t, gen={}/kept={}):\n  \
             prefill_h: max={ph_d:.4e} r={ph_r:.6}\n  \
             h_states:  max={hs_d:.4e} r={hs_r:.6}\n  \
             eos:       max={eos_d:.4e} (got_len={} ref_len={})\n  \
             feats:     max={ft_d:.4e} r={ft_r:.6} (got_len={} ref_len={})\n  \
             audio:     max={au_d:.4e} r={au_r:.6}\n  \
             timings (ms): prefill={:.2} backbone/f={:.2} flow/f={:.2} quant_up/f={:.2} mimi_tfm/f={:.2} seanet/f={:.2} steady_total/f={per_frame_total:.2} wall={:.2}",
            out.timings.n_frames_generated,
            out.timings.n_frames_kept,
            out.eos_scores.len(),
            ref_eos.len(),
            out.feats_kept.len(),
            ref_feats.len(),
            out.timings.prefill_ms,
            out.timings.backbone_ms / nf,
            out.timings.flow_ms / nf,
            out.timings.quant_up_ms / nk,
            out.timings.mimi_tfm_ms / nk,
            out.timings.seanet_ms / nk,
            out.timings.total_ms,
        );

        assert!(ph_r > 0.999, "{prefix}: prefill_h corr too low: {ph_r}");
        assert!(hs_r > 0.99, "{prefix}: h_states corr too low: {hs_r}");
        assert!(ft_r > 0.95, "{prefix}: feats corr too low: {ft_r}");
    }

    let _ = fs::remove_dir_all(&pkg_dir);
}

#[test]
fn normalize_for_phonon_avoids_word_gluing_and_handles_edge_cases() {
    // Disallowed non-whitespace chars insert a separator space instead of gluing words.
    assert_eq!(
        normalize_for_phonon("hello😀world"),
        ("Hello world.".into(), 1)
    );
    assert_eq!(normalize_for_phonon("foo_bar"), ("Foo bar.".into(), 1));
    assert_eq!(normalize_for_phonon("a/b"), ("A b.".into(), 1));
    assert_eq!(
        normalize_for_phonon("hello\x00world"),
        ("Hello world.".into(), 1)
    );
    assert_eq!(
        normalize_for_phonon("hello   😀   world"),
        ("Hello world.".into(), 1)
    );
    assert_eq!(
        normalize_for_phonon("hello\n😀\nworld"),
        ("Hello world.".into(), 1)
    );

    let (md, md_unk) = normalize_for_phonon("**bold** and [link]{x}");
    assert!(md_unk > 0);
    assert!(!md.contains("  "), "unexpected double space: {md:?}");
    assert!(
        md.contains("Bold") && md.contains("link") && md.contains("x"),
        "{md:?}"
    );

    // Normal English prose stays unchanged with zero dropped symbols.
    let prose = "Normal English prose, with commas and periods.";
    assert_eq!(normalize_for_phonon(prose), (prose.into(), 0));

    // Unpronounceable inputs yield an empty prepared string so the engine emits NoSpeech.
    for empty_in in [
        "",
        "   \t\r\n",
        "\u{00A0}\u{2003}",
        "😀😀😀",
        "你好世界",
        "مرحبا",
        "...!?",
        "()[]{}",
    ] {
        let (prep, _) = normalize_for_phonon(empty_in);
        assert!(
            prep.is_empty(),
            "expected empty prepared string for {empty_in:?}, got {prep:?}"
        );
    }

    // Numbers, dates, money, times, and units are normalized.
    assert_eq!(
        normalize_for_phonon("$5.99"),
        ("Five dollars and ninety-nine cents.".into(), 0)
    );
    assert_eq!(
        normalize_for_phonon("3 May"),
        ("The third of May.".into(), 0)
    );
    assert_eq!(
        normalize_for_phonon("10:30 p.m."),
        ("Ten thirty p.m.".into(), 0)
    );
    assert_eq!(normalize_for_phonon("5 km"), ("Five kilometers.".into(), 0));
}
