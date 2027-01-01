// SPDX-License-Identifier: MIT

//! Shared conformance test suite for any registered speech synthesis family.
//!
//! Registering a family in an integration test takes a single line via
//! [`siren_family_suite!`].

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use siren_core::error::SirenStatus;
use siren_core::family::{Phone, Route};
use siren_core::sentences::split_sentences;

use crate::engine::{Engine, EngineConfig, SpeakRequest, SpeakResult};
use crate::registry::supports_family;

const MULTI_SENTENCE_TEXT: &str = "Hello world! Second café sentence? Done.";
const CANCEL_TEXT: &str = "alpha beta gamma delta epsilon";
const YIELD_TEXT: &str = "One two three four. Five six seven eight.";
const FALLBACK_TEXT: &str = "zero one two three four";
const ROUGH_TEXT: &str = "Hello 😀 world @#!";
const DEFAULT_LONG_TEXT: &str = "one two three four five six seven eight nine ten eleven twelve \
thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty-one twenty-two \
twenty-three twenty-four twenty-five twenty-six twenty-seven twenty-eight twenty-nine thirty \
thirty-one thirty-two thirty-three thirty-four thirty-five thirty-six thirty-seven thirty-eight \
thirty-nine forty forty-one forty-two forty-three forty-four forty-five forty-six forty-seven \
forty-eight forty-nine fifty fifty-one fifty-two fifty-three fifty-four fifty-five fifty-six \
fifty-seven fifty-eight fifty-nine sixty sixty-one sixty-two sixty-three sixty-four";

/// Optional reference audio oracle: `(text, voice_id, speed) -> expected PCM samples`.
pub type ReferenceAudioFn = Arc<dyn Fn(&str, Option<&str>, f32) -> Vec<i16> + Send + Sync>;

/// Specification for running the shared conformance suite against one registered family.
#[derive(Clone)]
pub struct FamilySuiteSpec {
    pub family_id: &'static str,
    pub model_dir: PathBuf,
    pub route: Route,
    pub phone: Option<Phone>,
    pub reference_audio: Option<ReferenceAudioFn>,
    pub fallback_model_dir: Option<PathBuf>,
    pub non_default_voice: Option<String>,
    pub long_text: Option<String>,
}

impl fmt::Debug for FamilySuiteSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FamilySuiteSpec")
            .field("family_id", &self.family_id)
            .field("model_dir", &self.model_dir)
            .field("route", &self.route)
            .field("phone", &self.phone)
            .field("reference_audio", &self.reference_audio.is_some())
            .field("fallback_model_dir", &self.fallback_model_dir)
            .field("non_default_voice", &self.non_default_voice)
            .field("long_text", &self.long_text)
            .finish()
    }
}

impl AsRef<FamilySuiteSpec> for FamilySuiteSpec {
    fn as_ref(&self) -> &FamilySuiteSpec {
        self
    }
}

/// Failure produced by a conformance check inside [`check_family_suite`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteFailure {
    pub check: &'static str,
    pub detail: String,
}

impl SuiteFailure {
    fn new(check: &'static str, detail: impl Into<String>) -> Self {
        Self {
            check,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for SuiteFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "conformance check '{}' failed: {}",
            self.check, self.detail
        )
    }
}

impl std::error::Error for SuiteFailure {}

/// Registers a one-line conformance test function for a family spec builder.
///
/// The builder may return [`FamilySuiteSpec`] directly or a fixture type
/// implementing `AsRef<FamilySuiteSpec>` (for example to retain temporary directories).
#[macro_export]
macro_rules! siren_family_suite {
    ($test_name:ident, $spec_fn:path) => {
        #[test]
        fn $test_name() {
            let spec = $spec_fn();
            $crate::suite::run_family_suite(::core::convert::AsRef::as_ref(&spec));
        }
    };
}

/// Runs the shared conformance suite and panics with diagnostics on the first failure.
pub fn run_family_suite(spec: &FamilySuiteSpec) {
    if let Err(failure) = check_family_suite(spec) {
        panic!("{failure}");
    }
}

/// Runs every conformance check against `spec`, returning the first [`SuiteFailure`] if any.
pub fn check_family_suite(spec: &FamilySuiteSpec) -> Result<(), SuiteFailure> {
    let engine = Arc::new(check_registered_and_load(spec)?);
    check_streaming_order_and_text_ranges(&engine, spec)?;
    check_voices_and_errors(&engine, spec)?;
    check_cancel_from_callback_and_wrong_job(&engine)?;
    check_yield_and_resume(&engine)?;
    if let Some(ref fallback_dir) = spec.fallback_model_dir {
        check_route_fallback_continuity(&engine, spec, fallback_dir)?;
    }
    check_long_and_rough_text(&engine, spec)?;
    check_clean_shutdown(&engine);
    Ok(())
}

fn check_registered_and_load(spec: &FamilySuiteSpec) -> Result<Engine, SuiteFailure> {
    const CHECK: &str = "registered_and_load";

    if !supports_family(spec.family_id) {
        return Err(SuiteFailure::new(
            CHECK,
            format!("family '{}' is not registered", spec.family_id),
        ));
    }

    let config = EngineConfig {
        model_dir: spec.model_dir.clone(),
        route: spec.route,
        phone_override: spec.phone,
        ..Default::default()
    };
    let loaded = Engine::load(config).map_err(|e| {
        SuiteFailure::new(
            CHECK,
            format!("Engine::load failed for '{}': {e}", spec.family_id),
        )
    })?;

    let info = loaded.engine.model_info();
    if info.sample_rate <= 0 {
        return Err(SuiteFailure::new(
            CHECK,
            format!("sample_rate must be > 0, got {}", info.sample_rate),
        ));
    }
    if info.voices.is_empty() {
        return Err(SuiteFailure::new(CHECK, "model declares no voices"));
    }
    if !info.min_speed.is_finite() || info.min_speed <= 0.0 {
        return Err(SuiteFailure::new(
            CHECK,
            format!("min_speed must be finite and > 0, got {}", info.min_speed),
        ));
    }
    if !info.max_speed.is_finite() || info.min_speed > info.max_speed {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "invalid speed range [{}, {}]",
                info.min_speed, info.max_speed
            ),
        ));
    }
    if info.find_voice(&info.default_voice).is_none() {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "default_voice '{}' not found in model voices",
                info.default_voice
            ),
        ));
    }

    Ok(loaded.engine)
}

fn speak_collect(engine: &Engine, req: &SpeakRequest<'_>) -> (SirenStatus, SpeakResult, Vec<i16>) {
    let mut pcm = Vec::new();
    let (status, res) = engine.speak(req, |chunk| {
        pcm.extend_from_slice(chunk.samples);
        1
    });
    (status, res, pcm)
}

fn check_streaming_order_and_text_ranges(
    engine: &Engine,
    spec: &FamilySuiteSpec,
) -> Result<(), SuiteFailure> {
    const CHECK: &str = "streaming_order_and_text_ranges";

    let text = MULTI_SENTENCE_TEXT;
    let spans = split_sentences(text);
    let expected_sr = engine.model_info().sample_rate;

    let mut joined_pcm = Vec::new();
    let mut prev_start = 0usize;
    let mut prev_end = 0usize;
    let mut prev_seg = -1i32;
    let mut last_seg_end = false;
    let mut segments_seen: Vec<i32> = Vec::new();
    let mut segments_ended: Vec<i32> = Vec::new();
    let mut seg_samples: Vec<usize> = vec![0; spans.len()];
    let mut chunk_err: Option<String> = None;

    let req = SpeakRequest::new(text, 1);
    let (status, res) = engine.speak(&req, |chunk| {
        if chunk_err.is_some() {
            return 0;
        }
        if chunk.sample_rate != expected_sr {
            chunk_err = Some(format!(
                "chunk sample_rate {} != model sample_rate {}",
                chunk.sample_rate, expected_sr
            ));
            return 0;
        }
        if chunk.text_start >= chunk.text_end || chunk.text_end > text.len() {
            chunk_err = Some(format!(
                "invalid chunk text range [{}, {}) for len {}",
                chunk.text_start,
                chunk.text_end,
                text.len()
            ));
            return 0;
        }
        if !text.is_char_boundary(chunk.text_start) || !text.is_char_boundary(chunk.text_end) {
            chunk_err = Some(format!(
                "chunk text range [{}, {}) not on UTF-8 char boundaries",
                chunk.text_start, chunk.text_end
            ));
            return 0;
        }
        if chunk.text_start < prev_start || chunk.text_end < prev_end {
            chunk_err = Some(format!(
                "non-monotonic text range [{}, {}) after [{}, {})",
                chunk.text_start, chunk.text_end, prev_start, prev_end
            ));
            return 0;
        }
        if chunk.segment < prev_seg {
            chunk_err = Some(format!(
                "non-monotonic segment {} after {}",
                chunk.segment, prev_seg
            ));
            return 0;
        }
        if chunk.segment != prev_seg {
            if prev_seg >= 0 && !last_seg_end {
                chunk_err = Some(format!(
                    "previous segment {prev_seg} did not end with segment_end == true"
                ));
                return 0;
            }
            segments_seen.push(chunk.segment);
        } else if last_seg_end {
            chunk_err = Some(format!(
                "segment_end == true appeared before final chunk of segment {}",
                chunk.segment
            ));
            return 0;
        }

        let seg_idx = chunk.segment as usize;
        if seg_idx >= spans.len() {
            chunk_err = Some(format!(
                "segment index {} out of bounds for {} sentence(s)",
                chunk.segment,
                spans.len()
            ));
            return 0;
        }
        if chunk.text_start != spans[seg_idx].start || chunk.text_end != spans[seg_idx].end {
            chunk_err = Some(format!(
                "segment {} range [{}, {}) != expected [{}, {})",
                chunk.segment,
                chunk.text_start,
                chunk.text_end,
                spans[seg_idx].start,
                spans[seg_idx].end
            ));
            return 0;
        }

        seg_samples[seg_idx] = seg_samples[seg_idx].saturating_add(chunk.samples.len());
        joined_pcm.extend_from_slice(chunk.samples);
        prev_start = chunk.text_start;
        prev_end = chunk.text_end;
        prev_seg = chunk.segment;
        last_seg_end = chunk.segment_end;
        if chunk.segment_end {
            segments_ended.push(chunk.segment);
        }
        1
    });

    if let Some(detail) = chunk_err {
        return Err(SuiteFailure::new(CHECK, detail));
    }
    if status != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("expected Ok status, got {}", status.as_str()),
        ));
    }
    if joined_pcm.is_empty() || res.samples <= 0 {
        return Err(SuiteFailure::new(CHECK, "synthesis produced no audio"));
    }
    if res.samples != joined_pcm.len() as i64 {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "res.samples ({}) != joined PCM len ({})",
                res.samples,
                joined_pcm.len()
            ),
        ));
    }
    if !last_seg_end {
        return Err(SuiteFailure::new(
            CHECK,
            "final chunk did not set segment_end == true",
        ));
    }
    let expected_segments: Vec<i32> = (0..spans.len() as i32).collect();
    if segments_seen != expected_segments {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "segments seen {segments_seen:?} != expected {expected_segments:?} (dropped sentence audio?)"
            ),
        ));
    }
    if segments_ended != expected_segments {
        return Err(SuiteFailure::new(
            CHECK,
            format!("segments ended {segments_ended:?} != expected {expected_segments:?}"),
        ));
    }
    for (idx, &count) in seg_samples.iter().enumerate() {
        if count == 0 {
            return Err(SuiteFailure::new(
                CHECK,
                format!("sentence segment {idx} produced 0 audio samples"),
            ));
        }
    }
    if res.text_done != text.len() {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "res.text_done ({}) != text.len() ({})",
                res.text_done,
                text.len()
            ),
        ));
    }

    if let Some(ref ref_fn) = spec.reference_audio {
        let expected_pcm = ref_fn(text, None, 1.0);
        if joined_pcm != expected_pcm {
            return Err(SuiteFailure::new(
                CHECK,
                format!(
                    "joined PCM ({} samples) does not match reference audio ({} samples)",
                    joined_pcm.len(),
                    expected_pcm.len()
                ),
            ));
        }
    }

    let (status2, res2, pcm2) = speak_collect(engine, &SpeakRequest::new(text, 2));
    if status2 != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("repeat run failed with {}", status2.as_str()),
        ));
    }
    if res2.samples != pcm2.len() as i64 || pcm2 != joined_pcm {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "repeat run audio differed from first run ({} vs {} samples)",
                pcm2.len(),
                joined_pcm.len()
            ),
        ));
    }

    Ok(())
}

fn check_voices_and_errors(engine: &Engine, spec: &FamilySuiteSpec) -> Result<(), SuiteFailure> {
    const CHECK: &str = "voices_and_errors";
    let info = engine.model_info().clone();

    let expect_status = |req: &SpeakRequest<'_>,
                         expected: SirenStatus,
                         label: &str|
     -> Result<usize, SuiteFailure> {
        let mut callbacks = 0usize;
        let (status, _) = engine.speak(req, |_| {
            callbacks += 1;
            1
        });
        if status != expected {
            return Err(SuiteFailure::new(
                CHECK,
                format!(
                    "{label}: expected {}, got {}",
                    expected.as_str(),
                    status.as_str()
                ),
            ));
        }
        Ok(callbacks)
    };

    // Unknown voice.
    let bad_voice_req = SpeakRequest {
        text: "Hello world.",
        voice: Some("__siren_suite_unknown_voice__"),
        speed: 1.0,
        job: 10,
        route: Route::Auto,
        pronunciation_rules: true,
    };
    expect_status(&bad_voice_req, SirenStatus::InvalidUse, "unknown voice")?;

    // Invalid speeds.
    for (idx, speed) in [0.0f32, -1.0, f32::NAN].into_iter().enumerate() {
        let req = SpeakRequest {
            text: "Hello world.",
            voice: None,
            speed,
            job: 11 + idx as i64,
            route: Route::Auto,
            pronunciation_rules: true,
        };
        expect_status(
            &req,
            SirenStatus::InvalidUse,
            &format!("invalid speed {speed}"),
        )?;
    }

    // Out-of-range speeds.
    let below_min = info.min_speed - 0.1;
    if below_min > 0.0 && below_min.is_finite() {
        let req = SpeakRequest {
            text: "Hello world.",
            voice: None,
            speed: below_min,
            job: 15,
            route: Route::Auto,
            pronunciation_rules: true,
        };
        expect_status(
            &req,
            SirenStatus::InvalidUse,
            &format!("speed below min ({below_min})"),
        )?;
    }
    let above_max = info.max_speed + 0.1;
    if above_max.is_finite() {
        let req = SpeakRequest {
            text: "Hello world.",
            voice: None,
            speed: above_max,
            job: 16,
            route: Route::Auto,
            pronunciation_rules: true,
        };
        expect_status(
            &req,
            SirenStatus::InvalidUse,
            &format!("speed above max ({above_max})"),
        )?;
    }

    // Job 0.
    expect_status(
        &SpeakRequest::new("Hello world.", 0),
        SirenStatus::InvalidUse,
        "job 0",
    )?;

    // Empty and whitespace-only text must return Input with zero callbacks.
    for (idx, empty) in ["", "   \n\t "].into_iter().enumerate() {
        let cb_count = expect_status(
            &SpeakRequest::new(empty, 20 + idx as i64),
            SirenStatus::Input,
            &format!("empty text {idx}"),
        )?;
        if cb_count != 0 {
            return Err(SuiteFailure::new(
                CHECK,
                format!("empty text {idx} invoked audio callback {cb_count} time(s)"),
            ));
        }
    }

    // Optional non-default voice switching.
    if let Some(ref voice_id) = spec.non_default_voice {
        let req = SpeakRequest {
            text: MULTI_SENTENCE_TEXT,
            voice: Some(voice_id.as_str()),
            speed: 1.0,
            job: 30,
            route: Route::Auto,
            pronunciation_rules: true,
        };
        let (status, res, pcm) = speak_collect(engine, &req);
        if status != SirenStatus::Ok {
            return Err(SuiteFailure::new(
                CHECK,
                format!(
                    "non-default voice '{voice_id}' failed with {}",
                    status.as_str()
                ),
            ));
        }
        if pcm.is_empty() || res.samples != pcm.len() as i64 {
            return Err(SuiteFailure::new(
                CHECK,
                format!("non-default voice '{voice_id}' produced invalid/empty audio"),
            ));
        }
        if let Some(ref ref_fn) = spec.reference_audio {
            let expected_pcm = ref_fn(MULTI_SENTENCE_TEXT, Some(voice_id.as_str()), 1.0);
            if pcm != expected_pcm {
                return Err(SuiteFailure::new(
                    CHECK,
                    format!(
                        "non-default voice '{voice_id}' PCM ({} samples) != reference ({} samples)",
                        pcm.len(),
                        expected_pcm.len()
                    ),
                ));
            }
        }
    }

    Ok(())
}

fn check_cancel_from_callback_and_wrong_job(engine: &Engine) -> Result<(), SuiteFailure> {
    const CHECK: &str = "cancel_from_callback_and_wrong_job";

    let (full_status, _full_res, full_pcm) =
        speak_collect(engine, &SpeakRequest::new(CANCEL_TEXT, 40));
    if full_status != SirenStatus::Ok || full_pcm.is_empty() {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "baseline speak failed: status={}, samples={}",
                full_status.as_str(),
                full_pcm.len()
            ),
        ));
    }

    // Stop via 0 callback return on chunk 0.
    let mut partial_pcm = Vec::new();
    let mut cb_count = 0usize;
    let (stop_status, stop_res) = engine.speak(&SpeakRequest::new(CANCEL_TEXT, 41), |chunk| {
        partial_pcm.extend_from_slice(chunk.samples);
        cb_count += 1;
        0
    });
    if stop_status != SirenStatus::Ok || !stop_res.stopped {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "callback stop returned status={} stopped={}, expected Ok + stopped=true",
                stop_status.as_str(),
                stop_res.stopped
            ),
        ));
    }
    if cb_count != 1 {
        return Err(SuiteFailure::new(
            CHECK,
            format!("expected exactly 1 callback on chunk-0 stop, got {cb_count}"),
        ));
    }
    if partial_pcm.len() > full_pcm.len() || !full_pcm.starts_with(&partial_pcm) {
        return Err(SuiteFailure::new(
            CHECK,
            "partial audio before stop is not a prefix of full audio",
        ));
    }

    // Cancelling an old/wrong job number during speech must not abort the active job.
    let mut wrong_pcm = Vec::new();
    let mut cancelled_wrong = false;
    let (wrong_status, _) = engine.speak(&SpeakRequest::new(CANCEL_TEXT, 42), |chunk| {
        if !cancelled_wrong {
            engine.cancel(41);
            cancelled_wrong = true;
        }
        wrong_pcm.extend_from_slice(chunk.samples);
        1
    });
    if wrong_status != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "wrong-job cancel affected active job: {}",
                wrong_status.as_str()
            ),
        ));
    }
    if wrong_pcm != full_pcm {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "wrong-job cancel altered audio ({} vs {} samples)",
                wrong_pcm.len(),
                full_pcm.len()
            ),
        ));
    }

    Ok(())
}

fn check_yield_and_resume(engine: &Arc<Engine>) -> Result<(), SuiteFailure> {
    const CHECK: &str = "yield_and_resume_no_word_lost_or_repeated";

    // Idle yield and resume.
    let y_idle = engine.yield_hardware(100);
    if y_idle != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("idle yield_hardware failed: {}", y_idle.as_str()),
        ));
    }
    let r_idle = engine.resume_hardware();
    if r_idle != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("idle resume_hardware failed: {}", r_idle.as_str()),
        ));
    }

    // Uninterrupted baseline.
    let (base_status, _base_res, full_pcm) =
        speak_collect(engine, &SpeakRequest::new(YIELD_TEXT, 50));
    if base_status != SirenStatus::Ok || full_pcm.is_empty() {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "baseline speak failed: status={}, samples={}",
                base_status.as_str(),
                full_pcm.len()
            ),
        ));
    }

    // Mid-speech yield from callback on chunk 0, then resume once yielded.
    let mut yielded_pcm = Vec::new();
    let triggered = AtomicBool::new(false);
    let mut controller: Option<thread::JoinHandle<(SirenStatus, SirenStatus)>> = None;

    let (status, _) = engine.speak(&SpeakRequest::new(YIELD_TEXT, 51), |chunk| {
        yielded_pcm.extend_from_slice(chunk.samples);
        if !triggered.swap(true, Ordering::AcqRel) {
            let eng_ctrl = Arc::clone(engine);
            controller = Some(thread::spawn(move || {
                let eng_y = Arc::clone(&eng_ctrl);
                let yield_handle = thread::spawn(move || eng_y.yield_hardware(2_000));
                let y_st = yield_handle.join().unwrap_or(SirenStatus::Internal);
                let r_st = eng_ctrl.resume_hardware();
                (y_st, r_st)
            }));

            let deadline = Instant::now() + Duration::from_secs(2);
            while !engine.is_yield_requested() && Instant::now() < deadline {
                thread::yield_now();
            }
        }
        1
    });

    let (y_st, r_st) = match controller {
        Some(handle) => handle
            .join()
            .map_err(|_| SuiteFailure::new(CHECK, "yield controller thread panicked"))?,
        None => {
            return Err(SuiteFailure::new(
                CHECK,
                "mid-speech yield was never triggered (no chunks emitted)",
            ));
        }
    };

    if y_st != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("mid-speech yield_hardware failed: {}", y_st.as_str()),
        ));
    }
    if r_st != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("mid-speech resume failed: {}", r_st.as_str()),
        ));
    }
    if status != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("speak after yield/resume returned {}", status.as_str()),
        ));
    }
    if yielded_pcm != full_pcm {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "audio after yield/resume differed from baseline ({} vs {} samples)",
                yielded_pcm.len(),
                full_pcm.len()
            ),
        ));
    }

    Ok(())
}

fn check_route_fallback_continuity(
    healthy_engine: &Engine,
    spec: &FamilySuiteSpec,
    fallback_dir: &Path,
) -> Result<(), SuiteFailure> {
    const CHECK: &str = "route_fallback_continuity";

    let (healthy_status, _healthy_res, healthy_pcm) =
        speak_collect(healthy_engine, &SpeakRequest::new(FALLBACK_TEXT, 60));
    if healthy_status != SirenStatus::Ok || healthy_pcm.is_empty() {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "healthy reference run failed: status={}, samples={}",
                healthy_status.as_str(),
                healthy_pcm.len()
            ),
        ));
    }
    if let Some(ref ref_fn) = spec.reference_audio {
        let ref_pcm = ref_fn(FALLBACK_TEXT, None, 1.0);
        if healthy_pcm != ref_pcm {
            return Err(SuiteFailure::new(
                CHECK,
                format!(
                    "healthy run ({} samples) != reference ({} samples)",
                    healthy_pcm.len(),
                    ref_pcm.len()
                ),
            ));
        }
    }

    let fb_cfg = EngineConfig {
        model_dir: fallback_dir.to_path_buf(),
        route: Route::Auto,
        phone_override: spec.phone,
        ..Default::default()
    };
    let fb_loaded = Engine::load(fb_cfg)
        .map_err(|e| SuiteFailure::new(CHECK, format!("fallback Engine::load failed: {e}")))?;

    let (fb_status, fb_res, fb_pcm) =
        speak_collect(&fb_loaded.engine, &SpeakRequest::new(FALLBACK_TEXT, 61));
    fb_loaded.engine.shutdown();

    if fb_status != SirenStatus::Ok {
        return Err(SuiteFailure::new(
            CHECK,
            format!("fallback speak returned {}", fb_status.as_str()),
        ));
    }
    if fb_res.fallbacks < 1 {
        return Err(SuiteFailure::new(
            CHECK,
            format!("expected fallbacks >= 1, got {}", fb_res.fallbacks),
        ));
    }
    if fb_res.samples != fb_pcm.len() as i64 {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "fallback res.samples ({}) != PCM len ({})",
                fb_res.samples,
                fb_pcm.len()
            ),
        ));
    }
    if fb_pcm != healthy_pcm {
        return Err(SuiteFailure::new(
            CHECK,
            format!(
                "fallback PCM ({} samples) != healthy PCM ({} samples)",
                fb_pcm.len(),
                healthy_pcm.len()
            ),
        ));
    }

    Ok(())
}

fn check_long_and_rough_text(engine: &Engine, spec: &FamilySuiteSpec) -> Result<(), SuiteFailure> {
    const CHECK: &str = "long_and_rough_text";

    let long_text = spec.long_text.as_deref().unwrap_or(DEFAULT_LONG_TEXT);
    for (idx, (label, text)) in [("long text", long_text), ("rough text", ROUGH_TEXT)]
        .into_iter()
        .enumerate()
    {
        let (status, res, pcm) = speak_collect(engine, &SpeakRequest::new(text, 70 + idx as i64));
        if status != SirenStatus::Ok {
            return Err(SuiteFailure::new(
                CHECK,
                format!("{label} returned {}", status.as_str()),
            ));
        }
        if pcm.is_empty() || res.samples != pcm.len() as i64 {
            return Err(SuiteFailure::new(
                CHECK,
                format!("{label} produced invalid or empty audio"),
            ));
        }
        if res.text_done != text.len() {
            return Err(SuiteFailure::new(
                CHECK,
                format!(
                    "{label} res.text_done ({}) != text.len() ({})",
                    res.text_done,
                    text.len()
                ),
            ));
        }
    }

    Ok(())
}

fn check_clean_shutdown(engine: &Engine) {
    engine.shutdown();
}
