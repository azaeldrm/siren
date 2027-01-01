// SPDX-License-Identifier: MIT

//! Made-up test-only model family for deterministic engine, cancel, yield, and route tests.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use siren_core::error::{SirenError, SirenResult, SirenStatus};
use siren_core::family::{
    AudioSink, Family, HardwareWaitHook, Model, ModelInfo, Phone, Progress, Route,
    RouteAbortSignal, RouteContext, Sentence, Speech, Step, Voice,
};
use siren_core::json::{JsonValue, parse_json_file};
use siren_core::package::Package;
use siren_core::sha256::sha256_hex;

/// Fault and timing behavior injected for a single concrete route.
#[derive(Debug, Clone)]
pub struct FakeRouteBehavior {
    pub fail_open: bool,
    pub open_error: SirenStatus,
    pub open_error_detail: String,
    pub panic_on_open: bool,

    pub fail_at_step: i32,
    pub fail_once: bool,
    pub step_error: SirenStatus,
    pub step_error_detail: String,

    pub panic_at_step: i32,

    pub stall_at_step: i32,
    pub stall_on_open: bool,
    pub stall_on_start: bool,
    pub stall_on_resume: bool,
    pub stall_on_yield: bool,
    pub stall_on_resume_hw: bool,
    pub stall_on_drop_speech: bool,
    pub stall_on_drop_model: bool,
    pub stall_on_progress: bool,
    pub uncooperative_stall_ms: u64,

    pub step_delay_ms: u64,
    pub call_timeout_ms: u64,
    pub apply_faults_in_speed_test: bool,

    pub fail_on_resume_hw: bool,
    pub panic_on_yield: bool,
    pub panic_on_resume_hw: bool,
}

impl Default for FakeRouteBehavior {
    fn default() -> Self {
        Self {
            fail_open: false,
            open_error: SirenStatus::HardwareFailed,
            open_error_detail: "injected open failure".to_string(),
            panic_on_open: false,
            fail_at_step: -1,
            fail_once: false,
            step_error: SirenStatus::Internal,
            step_error_detail: "injected step failure".to_string(),
            panic_at_step: -1,
            stall_at_step: -1,
            stall_on_open: false,
            stall_on_start: false,
            stall_on_resume: false,
            stall_on_yield: false,
            stall_on_resume_hw: false,
            stall_on_drop_speech: false,
            stall_on_drop_model: false,
            stall_on_progress: false,
            uncooperative_stall_ms: 0,
            step_delay_ms: 0,
            call_timeout_ms: 0,
            apply_faults_in_speed_test: false,
            fail_on_resume_hw: false,
            panic_on_yield: false,
            panic_on_resume_hw: false,
        }
    }
}

/// Configuration serialized to `config.json` inside a [`FakeModelDir`].
#[derive(Debug, Clone)]
pub struct FakeModelConfig {
    pub model_id: String,
    pub family: String,
    pub name: String,
    pub sample_rate: i32,
    pub min_speed: f32,
    pub max_speed: f32,
    pub samples_per_word: i32,
    pub route_order: Vec<Route>,
    pub route_behaviors: BTreeMap<Route, FakeRouteBehavior>,
    pub route_memory_bytes: BTreeMap<Route, u64>,
    pub drop_word_index: i32,
    pub speed_test_text: String,
    pub default_voice: String,
    pub voices: Vec<Voice>,
    pub languages: Vec<String>,
}

impl Default for FakeModelConfig {
    fn default() -> Self {
        Self {
            model_id: "fake-tone-v1".to_string(),
            family: "fake".to_string(),
            name: "Fake Tone Model".to_string(),
            sample_rate: 16_000,
            min_speed: 0.5,
            max_speed: 2.0,
            samples_per_word: 800,
            route_order: vec![Route::Npu, Route::Gpu, Route::Cpu],
            route_behaviors: BTreeMap::new(),
            route_memory_bytes: BTreeMap::new(),
            drop_word_index: -1,
            speed_test_text: "alpha beta".to_string(),
            default_voice: "v1".to_string(),
            voices: vec![
                Voice {
                    id: "v1".to_string(),
                    name: "Voice One".to_string(),
                    language: "en-US".to_string(),
                },
                Voice {
                    id: "v2".to_string(),
                    name: "Voice Two".to_string(),
                    language: "en-US".to_string(),
                },
            ],
            languages: vec!["en-US".to_string()],
        }
    }
}

/// Hooks and atomic counters attached to a `model_id` via [`ScopedFakeHooks`].
#[derive(Default)]
pub struct FakeHooks {
    pub on_open_enter: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_open_with_wait_fn:
        Option<Arc<dyn Fn(Route, Option<Duration>) -> SirenResult<()> + Send + Sync>>,
    pub on_start_enter: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_start_sentence_fn: Option<Arc<dyn Fn(Route, usize) -> SirenResult<()> + Send + Sync>>,
    pub on_resume_enter: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_step_enter: Option<Arc<dyn Fn(Route, usize) + Send + Sync>>,
    pub on_step_exit: Option<Arc<dyn Fn(Route, usize) + Send + Sync>>,
    pub on_yield_enter: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_yield_hook: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_yield_with_timeout_fn:
        Option<Arc<dyn Fn(Route, Duration) -> SirenResult<()> + Send + Sync>>,
    pub on_clear_yield_idle_hook: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_resume_hw_enter: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_resume_hw_fn: Option<Arc<dyn Fn(Route) -> SirenResult<()> + Send + Sync>>,
    pub on_resume_hook: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_speak_start_fn: Option<Arc<dyn Fn(Route) -> SirenResult<()> + Send + Sync>>,
    pub on_speak_start_with_wait_fn:
        Option<Arc<dyn Fn(Route, Option<Duration>) -> SirenResult<()> + Send + Sync>>,
    pub on_speak_end_hook: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_drop_speech: Option<Arc<dyn Fn(Route) + Send + Sync>>,
    pub on_drop_model: Option<Arc<dyn Fn(Route) + Send + Sync>>,

    pub active_cancel: Mutex<Option<Arc<dyn Fn() -> bool + Send + Sync>>>,
    pub waiting_hook: Mutex<Option<HardwareWaitHook>>,
    pub last_npu_wait_limit: Mutex<Option<Duration>>,
    pub last_low_priority: Mutex<Option<bool>>,

    pub yield_count: AtomicUsize,
    pub clear_yield_idle_count: AtomicUsize,
    pub resume_count: AtomicUsize,
    pub speak_start_count: AtomicUsize,
    pub speak_start_count_npu: AtomicUsize,
    pub speak_end_count: AtomicUsize,
    pub hardware_yielded: AtomicBool,
    pub in_step: AtomicBool,
    pub model_dropped_during_step: AtomicBool,
    pub drop_speech_count: AtomicUsize,
    pub drop_model_count: AtomicUsize,
    pub open_count_npu: AtomicUsize,
    pub open_count_gpu: AtomicUsize,
    pub open_count_cpu: AtomicUsize,
    pub live_workers_npu: AtomicUsize,
    pub live_workers_gpu: AtomicUsize,
    pub live_workers_cpu: AtomicUsize,
}

impl FakeHooks {
    pub fn open_count(&self, route: Route) -> usize {
        match route {
            Route::Npu => self.open_count_npu.load(Ordering::Acquire),
            Route::Gpu => self.open_count_gpu.load(Ordering::Acquire),
            Route::Cpu => self.open_count_cpu.load(Ordering::Acquire),
            Route::Auto => 0,
        }
    }

    pub fn live_workers(&self, route: Route) -> usize {
        match route {
            Route::Npu => self.live_workers_npu.load(Ordering::Acquire),
            Route::Gpu => self.live_workers_gpu.load(Ordering::Acquire),
            Route::Cpu => self.live_workers_cpu.load(Ordering::Acquire),
            Route::Auto => 0,
        }
    }

    pub fn npu_speak_start_count(&self) -> usize {
        self.speak_start_count_npu.load(Ordering::Acquire)
    }

    pub fn cancel_check(&self) -> Option<Arc<dyn Fn() -> bool + Send + Sync>> {
        self.active_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub fn fire_waiting_hook(&self) {
        let hook = self
            .waiting_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        if let Some(h) = hook {
            h.call();
        }
    }

    pub fn last_npu_wait_limit(&self) -> Option<Duration> {
        *self
            .last_npu_wait_limit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn last_low_priority(&self) -> Option<bool> {
        *self
            .last_low_priority
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub fn reset_counts(&self) {
        self.yield_count.store(0, Ordering::Release);
        self.clear_yield_idle_count.store(0, Ordering::Release);
        self.resume_count.store(0, Ordering::Release);
        self.speak_start_count.store(0, Ordering::Release);
        self.speak_start_count_npu.store(0, Ordering::Release);
        self.speak_end_count.store(0, Ordering::Release);
        self.hardware_yielded.store(false, Ordering::Release);
        self.in_step.store(false, Ordering::Release);
        self.model_dropped_during_step
            .store(false, Ordering::Release);
        self.drop_speech_count.store(0, Ordering::Release);
        self.drop_model_count.store(0, Ordering::Release);
        self.open_count_npu.store(0, Ordering::Release);
        self.open_count_gpu.store(0, Ordering::Release);
        self.open_count_cpu.store(0, Ordering::Release);
    }

    fn record_open(&self, route: Route) {
        match route {
            Route::Npu => {
                self.open_count_npu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Gpu => {
                self.open_count_gpu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Cpu => {
                self.open_count_cpu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Auto => {}
        }
    }

    fn inc_live(&self, route: Route) {
        match route {
            Route::Npu => {
                self.live_workers_npu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Gpu => {
                self.live_workers_gpu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Cpu => {
                self.live_workers_cpu.fetch_add(1, Ordering::AcqRel);
            }
            Route::Auto => {}
        }
    }

    fn dec_live(&self, route: Route) {
        match route {
            Route::Npu => {
                self.live_workers_npu.fetch_sub(1, Ordering::AcqRel);
            }
            Route::Gpu => {
                self.live_workers_gpu.fetch_sub(1, Ordering::AcqRel);
            }
            Route::Cpu => {
                self.live_workers_cpu.fetch_sub(1, Ordering::AcqRel);
            }
            Route::Auto => {}
        }
    }
}

fn hooks_map() -> &'static Mutex<HashMap<String, Arc<FakeHooks>>> {
    static MAP: OnceLock<Mutex<HashMap<String, Arc<FakeHooks>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lookup_hooks(model_id: &str) -> Option<Arc<FakeHooks>> {
    let guard = match hooks_map().lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.get(model_id).cloned()
}

/// RAII guard that registers [`FakeHooks`] for a `model_id` until dropped.
pub struct ScopedFakeHooks {
    model_id: String,
    hooks: Arc<FakeHooks>,
}

impl ScopedFakeHooks {
    pub fn new(model_id: impl Into<String>, hooks: Arc<FakeHooks>) -> Self {
        let model_id = model_id.into();
        let mut guard = match hooks_map().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(model_id.clone(), Arc::clone(&hooks));
        Self { model_id, hooks }
    }
}

impl Drop for ScopedFakeHooks {
    fn drop(&mut self) {
        let mut guard = match hooks_map().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard
            .get(&self.model_id)
            .is_some_and(|existing| Arc::ptr_eq(existing, &self.hooks))
        {
            guard.remove(&self.model_id);
        }
    }
}

/// Temporary directory holding valid `siren.json` and `config.json` files.
pub struct FakeModelDir {
    pub path: PathBuf,
}

impl FakeModelDir {
    pub fn new(config: &FakeModelConfig, tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let safe_tag: String = tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let path = std::env::temp_dir().join(format!(
            "siren-fake-{safe_tag}-{}-{id}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create fake model dir");

        let cfg_bytes = serialize_config(config);
        write_file_bytes(&path.join("config.json"), cfg_bytes.as_bytes());

        let voices_json: Vec<String> = config
            .voices
            .iter()
            .map(|v| {
                format!(
                    r#"{{"id":{},"name":{},"language":{}}}"#,
                    json_str(&v.id),
                    json_str(&v.name),
                    json_str(&v.language)
                )
            })
            .collect();
        let langs_json: Vec<String> = config.languages.iter().map(|l| json_str(l)).collect();
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": {id},
  "family": {family},
  "name": {name},
  "license": "MIT",
  "languages": [{langs}],
  "default_voice": {default_voice},
  "files": {{
    "config": {{
      "path": "config.json",
      "size": {cfg_size},
      "sha256": {cfg_sha}
    }}
  }},
  "voices": [{voices}]
}}"#,
            id = json_str(&config.model_id),
            family = json_str(&config.family),
            name = json_str(&config.name),
            langs = langs_json.join(", "),
            default_voice = json_str(&config.default_voice),
            cfg_size = cfg_bytes.len(),
            cfg_sha = json_str(&sha256_hex(cfg_bytes.as_bytes())),
            voices = voices_json.join(", "),
        );
        write_file_bytes(&path.join("siren.json"), manifest.as_bytes());

        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for FakeModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// One tokenized word paired with any unknown symbols attached to its step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeWordToken {
    pub word: String,
    pub unknown_symbols: i32,
}

/// Result of tokenizing text for the fake family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FakeTokenized {
    pub words: Vec<FakeWordToken>,
    pub trailing_unknown: i32,
}

/// Progress payload stored inside [`Progress::state`] by [`FakeSpeech`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FakeProgressState {
    pub next_word: usize,
    pub samples_delivered: i64,
}

fn is_normal_punct(ch: char) -> bool {
    matches!(
        ch,
        '.' | ','
            | '!'
            | '?'
            | ';'
            | ':'
            | '\''
            | '"'
            | '('
            | ')'
            | '-'
            | '\u{2014}' // em dash
            | '\u{2013}' // en dash
            | '\u{2026}' // ellipsis
            | '['
            | ']'
            | '{'
            | '}'
            | '\u{2018}' // left single quote
            | '\u{2019}' // right single quote
            | '\u{201C}' // left double quote
            | '\u{201D}' // right double quote
    )
}

fn is_word_apostrophe(ch: char) -> bool {
    ch == '\'' || ch == '\u{2019}'
}

/// Splits text into alphanumeric word tokens and counts unknown non-punctuation symbols.
pub fn tokenize_fake_text(text: &str) -> FakeTokenized {
    let mut words: Vec<FakeWordToken> = Vec::new();
    let mut pending_unknown = 0i32;
    let mut iter = text.chars().peekable();

    while let Some(ch) = iter.next() {
        if ch.is_whitespace() || (is_normal_punct(ch) && !is_word_apostrophe(ch)) {
            continue;
        }
        if ch.is_alphanumeric() {
            let mut word = String::new();
            word.push(ch);
            while let Some(&next) = iter.peek() {
                if next.is_alphanumeric() || is_word_apostrophe(next) {
                    word.push(next);
                    iter.next();
                } else {
                    break;
                }
            }
            while word.ends_with(is_word_apostrophe) {
                word.pop();
            }
            if !word.is_empty() {
                words.push(FakeWordToken {
                    word,
                    unknown_symbols: pending_unknown,
                });
                pending_unknown = 0;
            }
            continue;
        }
        if is_word_apostrophe(ch) {
            continue;
        }
        pending_unknown = pending_unknown.saturating_add(1);
    }

    let trailing_unknown = if words.is_empty() {
        pending_unknown
    } else {
        if pending_unknown > 0
            && let Some(last) = words.last_mut()
        {
            last.unknown_symbols = last.unknown_symbols.saturating_add(pending_unknown);
        }
        0
    };

    FakeTokenized {
        words,
        trailing_unknown,
    }
}

fn fnv1a_64(word: &str, voice_id: &str) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for b in voice_id.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash ^= 0xff;
    hash = hash.wrapping_mul(PRIME);
    for b in word.bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

/// Deterministic tone frequency (Hz) derived from `(word, voice_id)` via FNV-1a.
pub fn fake_word_frequency(word: &str, voice_id: &str) -> f64 {
    let h = fnv1a_64(word, voice_id);
    220.0 + (h % 660) as f64
}

/// Synthesizes one deterministic sine-wave tone for a single word.
pub fn synthesize_fake_word(
    word: &str,
    voice_id: &str,
    speed: f32,
    sample_rate: i32,
    samples_per_word: i32,
) -> Vec<i16> {
    if sample_rate <= 0 || samples_per_word <= 0 || !speed.is_finite() || speed <= 0.0 {
        return Vec::new();
    }
    let count = (f64::from(samples_per_word) / f64::from(speed))
        .round()
        .max(1.0) as usize;
    let freq = fake_word_frequency(word, voice_id);
    let sr = f64::from(sample_rate);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let phase = TAU * freq * (i as f64) / sr;
        out.push((12_000.0 * phase.sin()).round() as i16);
    }
    out
}

/// Concatenated expected PCM output for `text` using default synthesis rules.
pub fn expected_fake_audio(
    text: &str,
    voice_id: &str,
    speed: f32,
    sample_rate: i32,
    samples_per_word: i32,
) -> Vec<i16> {
    let tok = tokenize_fake_text(text);
    let mut out = Vec::new();
    for w in &tok.words {
        out.extend(synthesize_fake_word(
            &w.word,
            voice_id,
            speed,
            sample_rate,
            samples_per_word,
        ));
    }
    out
}

/// Generates a unique model identifier so parallel tests never share hook keys.
pub fn make_unique_model_id(prefix: &str) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    format!("{prefix}-{}-{id}-{nanos}", std::process::id())
}

/// Returns the default `"fake"` test family implementation.
pub fn fake_family() -> Arc<dyn Family> {
    static INSTANCE: OnceLock<Arc<dyn Family>> = OnceLock::new();
    Arc::clone(INSTANCE.get_or_init(|| fake_family_with_id("fake")))
}

/// Constructs a fake family instance reporting the supplied stable `id`.
pub fn fake_family_with_id(id: &'static str) -> Arc<dyn Family> {
    Arc::new(FakeFamily { id })
}

struct FakeFamily {
    id: &'static str,
}

fn stall_with_behavior(behavior: &FakeRouteBehavior, abort_signal: &RouteAbortSignal) {
    if behavior.uncooperative_stall_ms > 0 {
        thread::sleep(Duration::from_millis(behavior.uncooperative_stall_ms));
    }
    abort_signal.wait();
}

impl Family for FakeFamily {
    fn id(&self) -> &'static str {
        self.id
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        let cfg_file = package.find_file("config").ok_or_else(|| {
            SirenError::model_invalid("fake package missing required 'config' file role")
        })?;
        let _ = load_config(&cfg_file.resolved_path, package)?;
        Ok(())
    }

    fn routes(&self, package: &Package, _phone: &Phone) -> Vec<Route> {
        let Some(cfg_file) = package.find_file("config") else {
            return Vec::new();
        };
        let Ok(cfg) = load_config(&cfg_file.resolved_path, package) else {
            return Vec::new();
        };
        cfg.route_order
    }

    fn memory_bytes(&self, package: &Package, route: Route) -> u64 {
        let Some(cfg_file) = package.find_file("config") else {
            return 0;
        };
        let Ok(cfg) = load_config(&cfg_file.resolved_path, package) else {
            return 0;
        };
        cfg.route_memory_bytes.get(&route).copied().unwrap_or(0)
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        self.open_with_busy_wait(package, ctx, None)
    }

    fn open_with_busy_wait(
        &self,
        package: &Package,
        ctx: &RouteContext,
        busy_wait_override: Option<Duration>,
    ) -> SirenResult<Box<dyn Model>> {
        if !ctx.route.is_concrete() {
            return Err(SirenError::invalid_use(
                "fake family open requires a concrete route",
            ));
        }

        let cfg_file = package.find_file("config").ok_or_else(|| {
            SirenError::model_invalid("fake package missing required 'config' file role")
        })?;
        let cfg = load_config(&cfg_file.resolved_path, package)?;
        let behavior = cfg
            .route_behaviors
            .get(&ctx.route)
            .cloned()
            .unwrap_or_default();

        if let Some(hooks) = lookup_hooks(&cfg.model_id) {
            hooks.record_open(ctx.route);
            *hooks.waiting_hook.lock().unwrap_or_else(|e| e.into_inner()) =
                ctx.on_npu_waiting.clone();
            *hooks
                .last_npu_wait_limit
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(ctx.npu_wait_limit);
            *hooks
                .last_low_priority
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(ctx.low_priority);
            if let Some(ref cb) = hooks.on_open_enter {
                cb(ctx.route);
            }
            if let Some(ref cb) = hooks.on_open_with_wait_fn {
                cb(ctx.route, busy_wait_override)?;
            }
        }

        if behavior.panic_on_open {
            panic!("injected open panic on {}", ctx.route.as_str());
        }
        if behavior.stall_on_open {
            stall_with_behavior(&behavior, &ctx.abort_signal);
            return Err(SirenError::timeout("fake open stalled and aborted"));
        }
        if behavior.fail_open {
            return Err(SirenError::new(
                behavior.open_error,
                behavior.open_error_detail,
            ));
        }

        let info = ModelInfo {
            id: cfg.model_id.clone(),
            name: cfg.name.clone(),
            family: package.family.clone(),
            license: package.license.clone(),
            sample_rate: cfg.sample_rate,
            min_speed: cfg.min_speed,
            max_speed: cfg.max_speed,
            default_voice: cfg.default_voice.clone(),
            memory_bytes: 0,
            voices: cfg.voices.clone(),
        };

        if let Some(hooks) = lookup_hooks(&cfg.model_id) {
            hooks.inc_live(ctx.route);
        }

        Ok(Box::new(FakeModel {
            family_id: self.id,
            info,
            config: cfg,
            route: ctx.route,
            behavior,
            abort_signal: Arc::clone(&ctx.abort_signal),
            fail_once_fired: Arc::new(AtomicBool::new(false)),
        }))
    }
}

struct FakeModel {
    family_id: &'static str,
    info: ModelInfo,
    config: FakeModelConfig,
    route: Route,
    behavior: FakeRouteBehavior,
    abort_signal: Arc<RouteAbortSignal>,
    fail_once_fired: Arc<AtomicBool>,
}

impl FakeModel {
    fn resolve_voice(&self, voice: &Voice) -> SirenResult<Voice> {
        let lookup_id = if voice.id.is_empty() {
            self.info.default_voice.as_str()
        } else {
            voice.id.as_str()
        };
        self.info
            .find_voice(lookup_id)
            .cloned()
            .ok_or_else(|| SirenError::invalid_use(format!("unknown voice: {lookup_id}")))
    }

    fn validate_speed(&self, speed: f32) -> SirenResult<()> {
        self.info.validate_speed(speed)
    }

    fn make_speech(
        &self,
        sentence: Sentence,
        voice: Voice,
        speed: f32,
        next_word: usize,
        samples_delivered: i64,
    ) -> Box<dyn Speech> {
        let is_speed_test = sentence.text == self.config.speed_test_text;
        let tokens = tokenize_fake_text(&sentence.text);
        Box::new(FakeSpeech {
            family_id: self.family_id.to_string(),
            model_id: self.info.id.clone(),
            sentence,
            voice,
            speed,
            sample_rate: self.config.sample_rate,
            samples_per_word: self.config.samples_per_word,
            route: self.route,
            behavior: self.behavior.clone(),
            drop_word_index: self.config.drop_word_index,
            is_speed_test,
            abort_signal: Arc::clone(&self.abort_signal),
            fail_once_fired: Arc::clone(&self.fail_once_fired),
            tokens,
            next_word,
            samples_delivered,
            empty_done: false,
        })
    }
}

impl Model for FakeModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        let is_speed_test = sentence.text == self.config.speed_test_text;
        let faults_enabled = !is_speed_test || self.behavior.apply_faults_in_speed_test;
        if !is_speed_test && let Some(hooks) = lookup_hooks(&self.info.id) {
            if let Some(ref cb) = hooks.on_start_enter {
                cb(self.route);
            }
            if let Some(ref cb) = hooks.on_start_sentence_fn {
                cb(self.route, sentence.segment.max(0) as usize)?;
            }
        }
        if faults_enabled && self.behavior.stall_on_start {
            stall_with_behavior(&self.behavior, &self.abort_signal);
            return Err(SirenError::timeout("fake start stalled and aborted"));
        }
        let resolved = self.resolve_voice(voice)?;
        self.validate_speed(speed)?;
        Ok(self.make_speech(sentence.clone(), resolved, speed, 0, 0))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        if let Some(hooks) = lookup_hooks(&self.info.id)
            && let Some(ref cb) = hooks.on_resume_enter
        {
            cb(self.route);
        }
        if self.behavior.stall_on_resume {
            stall_with_behavior(&self.behavior, &self.abort_signal);
            return Err(SirenError::timeout("fake resume stalled and aborted"));
        }
        if progress.family_id != self.family_id {
            return Err(SirenError::internal("progress family mismatch"));
        }
        let state = progress
            .state_as::<FakeProgressState>()
            .ok_or_else(|| SirenError::internal("missing fake progress state"))?;
        let resolved = self.resolve_voice(&progress.voice)?;
        self.validate_speed(progress.speed)?;
        Ok(self.make_speech(
            progress.sentence.clone(),
            resolved,
            progress.speed,
            state.next_word,
            state.samples_delivered,
        ))
    }

    fn speed_test_text(&self) -> &str {
        &self.config.speed_test_text
    }

    fn on_yield(&mut self) -> SirenResult<()> {
        if let Some(hooks) = lookup_hooks(&self.info.id)
            && let Some(ref cb) = hooks.on_yield_enter
        {
            cb(self.route);
        }
        if self.behavior.panic_on_yield {
            panic!("injected yield panic on {}", self.route.as_str());
        }
        if self.behavior.stall_on_yield {
            stall_with_behavior(&self.behavior, &self.abort_signal);
            return Ok(());
        }
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            hooks.yield_count.fetch_add(1, Ordering::AcqRel);
            hooks.hardware_yielded.store(true, Ordering::Release);
            if let Some(ref cb) = hooks.on_yield_hook {
                cb(self.route);
            }
        }
        Ok(())
    }

    fn on_yield_with_timeout(&mut self, max_wait: Duration) -> SirenResult<()> {
        if let Some(hooks) = lookup_hooks(&self.info.id)
            && let Some(ref cb) = hooks.on_yield_with_timeout_fn
        {
            return cb(self.route, max_wait);
        }
        self.on_yield()
    }

    fn on_clear_yield_idle(&mut self) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            hooks.clear_yield_idle_count.fetch_add(1, Ordering::AcqRel);
            hooks.hardware_yielded.store(false, Ordering::Release);
            if let Some(ref cb) = hooks.on_clear_yield_idle_hook {
                cb(self.route);
            }
        }
    }

    fn on_resume(&mut self) -> SirenResult<()> {
        if let Some(hooks) = lookup_hooks(&self.info.id)
            && let Some(ref cb) = hooks.on_resume_hw_enter
        {
            cb(self.route);
        }
        if self.behavior.panic_on_resume_hw {
            panic!("injected resume panic on {}", self.route.as_str());
        }
        if self.behavior.stall_on_resume_hw {
            stall_with_behavior(&self.behavior, &self.abort_signal);
            return Err(SirenError::timeout("fake on_resume stalled and aborted"));
        }
        if self.behavior.fail_on_resume_hw {
            return Err(SirenError::hardware_failed("injected resume failure"));
        }
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            if let Some(ref cb) = hooks.on_resume_hw_fn {
                cb(self.route)?;
            }
            hooks.resume_count.fetch_add(1, Ordering::AcqRel);
            hooks.hardware_yielded.store(false, Ordering::Release);
            if let Some(ref cb) = hooks.on_resume_hook {
                cb(self.route);
            }
        }
        Ok(())
    }

    fn on_speak_start(&mut self) -> SirenResult<()> {
        self.on_speak_start_with_wait(None)
    }

    fn on_speak_start_with_wait(&mut self, max_wait: Option<Duration>) -> SirenResult<()> {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            hooks.speak_start_count.fetch_add(1, Ordering::AcqRel);
            if self.route == Route::Npu {
                hooks.speak_start_count_npu.fetch_add(1, Ordering::AcqRel);
            }
            if let Some(ref cb) = hooks.on_speak_start_with_wait_fn {
                return cb(self.route, max_wait);
            }
            if let Some(ref cb) = hooks.on_speak_start_fn {
                return cb(self.route);
            }
        }
        Ok(())
    }

    fn on_speak_end(&mut self) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            hooks.speak_end_count.fetch_add(1, Ordering::AcqRel);
            if let Some(ref cb) = hooks.on_speak_end_hook {
                cb(self.route);
            }
        }
    }

    fn set_waiting_hook(&mut self, hook: Option<HardwareWaitHook>) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            *hooks.waiting_hook.lock().unwrap_or_else(|e| e.into_inner()) = hook;
        }
    }

    fn set_npu_wait_limit(&mut self, limit: Duration) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            *hooks
                .last_npu_wait_limit
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(limit);
        }
    }

    fn set_cancel_signal(
        &mut self,
        canceller: Option<Arc<siren_core::cancel::Canceller>>,
        job: i64,
    ) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            let check: Option<Arc<dyn Fn() -> bool + Send + Sync>> =
                canceller.map(|c| Arc::new(move || c.is_cancelled(job)) as _);
            *hooks
                .active_cancel
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = check;
        }
    }

    fn call_timeout(&self) -> Option<Duration> {
        if self.behavior.call_timeout_ms > 0 {
            Some(Duration::from_millis(self.behavior.call_timeout_ms))
        } else {
            None
        }
    }
}

impl Drop for FakeModel {
    fn drop(&mut self) {
        if let Some(hooks) = lookup_hooks(&self.info.id) {
            if hooks.in_step.load(Ordering::Acquire) {
                hooks
                    .model_dropped_during_step
                    .store(true, Ordering::Release);
            }
            hooks.drop_model_count.fetch_add(1, Ordering::AcqRel);
            hooks.dec_live(self.route);
            if let Some(ref cb) = hooks.on_drop_model {
                cb(self.route);
            }
        }
        if self.behavior.stall_on_drop_model {
            stall_with_behavior(&self.behavior, &self.abort_signal);
        }
    }
}

struct StepExitGuard {
    hooks: Option<Arc<FakeHooks>>,
    route: Route,
    step_index: usize,
}

impl Drop for StepExitGuard {
    fn drop(&mut self) {
        if let Some(ref hooks) = self.hooks {
            if let Some(ref cb) = hooks.on_step_exit {
                cb(self.route, self.step_index);
            }
            hooks.in_step.store(false, Ordering::Release);
        }
    }
}

struct FakeSpeech {
    family_id: String,
    model_id: String,
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    sample_rate: i32,
    samples_per_word: i32,
    route: Route,
    behavior: FakeRouteBehavior,
    drop_word_index: i32,
    is_speed_test: bool,
    abort_signal: Arc<RouteAbortSignal>,
    fail_once_fired: Arc<AtomicBool>,
    tokens: FakeTokenized,
    next_word: usize,
    samples_delivered: i64,
    empty_done: bool,
}

impl Speech for FakeSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        if self.tokens.words.is_empty() {
            if self.empty_done {
                return Ok(Step::done(0));
            }
            self.empty_done = true;
            return Ok(Step::done(self.tokens.trailing_unknown));
        }

        if self.next_word >= self.tokens.words.len() {
            return Ok(Step::done(0));
        }

        let word_index = self.next_word;
        let token = self.tokens.words[word_index].clone();

        let hooks = if self.is_speed_test {
            None
        } else {
            lookup_hooks(&self.model_id)
        };
        if let Some(ref h) = hooks {
            h.in_step.store(true, Ordering::Release);
            if let Some(ref cb) = h.on_step_enter {
                cb(self.route, word_index);
            }
        }
        let _exit_guard = StepExitGuard {
            hooks,
            route: self.route,
            step_index: word_index,
        };

        let faults_enabled = !self.is_speed_test || self.behavior.apply_faults_in_speed_test;

        if faults_enabled && self.behavior.panic_at_step == word_index as i32 {
            panic!(
                "injected step panic on {} step {word_index}",
                self.route.as_str()
            );
        }

        if faults_enabled && self.behavior.stall_at_step == word_index as i32 {
            stall_with_behavior(&self.behavior, &self.abort_signal);
            return Err(SirenError::timeout("fake step stalled and aborted"));
        }

        if faults_enabled && self.behavior.fail_at_step == word_index as i32 {
            let should_fail =
                !self.behavior.fail_once || !self.fail_once_fired.swap(true, Ordering::AcqRel);
            if should_fail {
                return Err(SirenError::new(
                    self.behavior.step_error,
                    self.behavior.step_error_detail.clone(),
                ));
            }
        }

        if self.behavior.step_delay_ms > 0
            && self
                .abort_signal
                .wait_timeout(Duration::from_millis(self.behavior.step_delay_ms))
        {
            return Err(SirenError::timeout("fake step aborted during delay"));
        }

        let unknown = token.unknown_symbols;
        if self.drop_word_index == word_index as i32 {
            self.next_word += 1;
            return if self.next_word >= self.tokens.words.len() {
                Ok(Step::done(unknown))
            } else {
                Ok(Step::more(unknown))
            };
        }

        let pcm = synthesize_fake_word(
            &token.word,
            &self.voice.id,
            self.speed,
            self.sample_rate,
            self.samples_per_word,
        );
        if !pcm.is_empty() {
            sink.emit(&pcm);
        }
        self.samples_delivered += pcm.len() as i64;
        self.next_word += 1;

        if self.next_word >= self.tokens.words.len() {
            Ok(Step::done(unknown))
        } else {
            Ok(Step::more(unknown))
        }
    }

    fn progress(&self) -> Progress {
        let faults_enabled = !self.is_speed_test || self.behavior.apply_faults_in_speed_test;
        if faults_enabled && self.behavior.stall_on_progress {
            stall_with_behavior(&self.behavior, &self.abort_signal);
        }
        Progress {
            family_id: self.family_id.clone(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.samples_delivered,
            state: Some(Arc::new(FakeProgressState {
                next_word: self.next_word,
                samples_delivered: self.samples_delivered,
            })),
        }
    }
}

impl Drop for FakeSpeech {
    fn drop(&mut self) {
        let faults_enabled = !self.is_speed_test || self.behavior.apply_faults_in_speed_test;
        if let Some(hooks) = lookup_hooks(&self.model_id) {
            hooks.drop_speech_count.fetch_add(1, Ordering::AcqRel);
            if let Some(ref cb) = hooks.on_drop_speech {
                cb(self.route);
            }
        }
        if faults_enabled && self.behavior.stall_on_drop_speech {
            stall_with_behavior(&self.behavior, &self.abort_signal);
        }
    }
}

fn write_file_bytes(path: &Path, bytes: &[u8]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("create fake parent dir");
    }
    let mut f = File::create(path).expect("create fake file");
    f.write_all(bytes).expect("write fake file");
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn serialize_behavior(b: &FakeRouteBehavior) -> String {
    format!(
        r#"{{
      "fail_open": {},
      "open_error": {},
      "open_error_detail": {},
      "panic_on_open": {},
      "fail_at_step": {},
      "fail_once": {},
      "step_error": {},
      "step_error_detail": {},
      "panic_at_step": {},
      "stall_at_step": {},
      "stall_on_open": {},
      "stall_on_start": {},
      "stall_on_resume": {},
      "stall_on_yield": {},
      "stall_on_resume_hw": {},
      "stall_on_drop_speech": {},
      "stall_on_drop_model": {},
      "stall_on_progress": {},
      "uncooperative_stall_ms": {},
      "step_delay_ms": {},
      "call_timeout_ms": {},
      "apply_faults_in_speed_test": {},
      "fail_on_resume_hw": {},
      "panic_on_yield": {},
      "panic_on_resume_hw": {}
    }}"#,
        b.fail_open,
        b.open_error as i32,
        json_str(&b.open_error_detail),
        b.panic_on_open,
        b.fail_at_step,
        b.fail_once,
        b.step_error as i32,
        json_str(&b.step_error_detail),
        b.panic_at_step,
        b.stall_at_step,
        b.stall_on_open,
        b.stall_on_start,
        b.stall_on_resume,
        b.stall_on_yield,
        b.stall_on_resume_hw,
        b.stall_on_drop_speech,
        b.stall_on_drop_model,
        b.stall_on_progress,
        b.uncooperative_stall_ms,
        b.step_delay_ms,
        b.call_timeout_ms,
        b.apply_faults_in_speed_test,
        b.fail_on_resume_hw,
        b.panic_on_yield,
        b.panic_on_resume_hw,
    )
}

fn serialize_config(cfg: &FakeModelConfig) -> String {
    let route_order: Vec<String> = cfg
        .route_order
        .iter()
        .map(|r| json_str(r.as_str()))
        .collect();
    let route_behaviors: Vec<String> = cfg
        .route_behaviors
        .iter()
        .map(|(r, b)| format!("{}: {}", json_str(r.as_str()), serialize_behavior(b)))
        .collect();
    let route_memory_bytes: Vec<String> = cfg
        .route_memory_bytes
        .iter()
        .map(|(r, &bytes)| format!("{}: {bytes}", json_str(r.as_str())))
        .collect();
    let voices: Vec<String> = cfg
        .voices
        .iter()
        .map(|v| {
            format!(
                r#"{{"id":{},"name":{},"language":{}}}"#,
                json_str(&v.id),
                json_str(&v.name),
                json_str(&v.language)
            )
        })
        .collect();
    let languages: Vec<String> = cfg.languages.iter().map(|l| json_str(l)).collect();

    format!(
        r#"{{
  "model_id": {},
  "family": {},
  "name": {},
  "sample_rate": {},
  "min_speed": {},
  "max_speed": {},
  "samples_per_word": {},
  "route_order": [{}],
  "route_behaviors": {{{}}},
  "route_memory_bytes": {{{}}},
  "drop_word_index": {},
  "speed_test_text": {},
  "default_voice": {},
  "voices": [{}],
  "languages": [{}]
}}"#,
        json_str(&cfg.model_id),
        json_str(&cfg.family),
        json_str(&cfg.name),
        cfg.sample_rate,
        cfg.min_speed,
        cfg.max_speed,
        cfg.samples_per_word,
        route_order.join(", "),
        route_behaviors.join(", "),
        route_memory_bytes.join(", "),
        cfg.drop_word_index,
        json_str(&cfg.speed_test_text),
        json_str(&cfg.default_voice),
        voices.join(", "),
        languages.join(", "),
    )
}

fn parse_route_str(s: &str) -> Option<Route> {
    match s {
        "npu" => Some(Route::Npu),
        "gpu" => Some(Route::Gpu),
        "cpu" => Some(Route::Cpu),
        _ => None,
    }
}

fn opt_bool(obj: &BTreeMap<String, JsonValue>, key: &str, default: bool) -> bool {
    obj.get(key).and_then(JsonValue::as_bool).unwrap_or(default)
}

fn opt_i32(obj: &BTreeMap<String, JsonValue>, key: &str, default: i32) -> i32 {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .unwrap_or(default)
}

fn opt_u64(obj: &BTreeMap<String, JsonValue>, key: &str, default: u64) -> u64 {
    obj.get(key).and_then(JsonValue::as_u64).unwrap_or(default)
}

fn opt_f32(obj: &BTreeMap<String, JsonValue>, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(JsonValue::as_f64)
        .map_or(default, |v| v as f32)
}

fn opt_string(obj: &BTreeMap<String, JsonValue>, key: &str, default: String) -> String {
    obj.get(key)
        .and_then(JsonValue::as_str)
        .map_or(default, str::to_string)
}

fn opt_status(obj: &BTreeMap<String, JsonValue>, key: &str, default: SirenStatus) -> SirenStatus {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .and_then(|v| i32::try_from(v).ok())
        .and_then(SirenStatus::from_i32)
        .unwrap_or(default)
}

fn deserialize_behavior(val: &JsonValue) -> SirenResult<FakeRouteBehavior> {
    let obj = val
        .as_object()
        .ok_or_else(|| SirenError::model_invalid("route behavior entry must be a JSON object"))?;
    let def = FakeRouteBehavior::default();
    Ok(FakeRouteBehavior {
        fail_open: opt_bool(obj, "fail_open", def.fail_open),
        open_error: opt_status(obj, "open_error", def.open_error),
        open_error_detail: opt_string(obj, "open_error_detail", def.open_error_detail),
        panic_on_open: opt_bool(obj, "panic_on_open", def.panic_on_open),
        fail_at_step: opt_i32(obj, "fail_at_step", def.fail_at_step),
        fail_once: opt_bool(obj, "fail_once", def.fail_once),
        step_error: opt_status(obj, "step_error", def.step_error),
        step_error_detail: opt_string(obj, "step_error_detail", def.step_error_detail),
        panic_at_step: opt_i32(obj, "panic_at_step", def.panic_at_step),
        stall_at_step: opt_i32(obj, "stall_at_step", def.stall_at_step),
        stall_on_open: opt_bool(obj, "stall_on_open", def.stall_on_open),
        stall_on_start: opt_bool(obj, "stall_on_start", def.stall_on_start),
        stall_on_resume: opt_bool(obj, "stall_on_resume", def.stall_on_resume),
        stall_on_yield: opt_bool(obj, "stall_on_yield", def.stall_on_yield),
        stall_on_resume_hw: opt_bool(obj, "stall_on_resume_hw", def.stall_on_resume_hw),
        stall_on_drop_speech: opt_bool(obj, "stall_on_drop_speech", def.stall_on_drop_speech),
        stall_on_drop_model: opt_bool(obj, "stall_on_drop_model", def.stall_on_drop_model),
        stall_on_progress: opt_bool(obj, "stall_on_progress", def.stall_on_progress),
        uncooperative_stall_ms: opt_u64(obj, "uncooperative_stall_ms", def.uncooperative_stall_ms),
        step_delay_ms: opt_u64(obj, "step_delay_ms", def.step_delay_ms),
        call_timeout_ms: opt_u64(obj, "call_timeout_ms", def.call_timeout_ms),
        apply_faults_in_speed_test: opt_bool(
            obj,
            "apply_faults_in_speed_test",
            def.apply_faults_in_speed_test,
        ),
        fail_on_resume_hw: opt_bool(obj, "fail_on_resume_hw", def.fail_on_resume_hw),
        panic_on_yield: opt_bool(obj, "panic_on_yield", def.panic_on_yield),
        panic_on_resume_hw: opt_bool(obj, "panic_on_resume_hw", def.panic_on_resume_hw),
    })
}

fn load_config(path: &Path, pkg: &Package) -> SirenResult<FakeModelConfig> {
    let val = parse_json_file(path)?;
    let obj = val
        .as_object()
        .ok_or_else(|| SirenError::model_invalid("fake config.json root must be a JSON object"))?;
    let def = FakeModelConfig::default();

    let model_id = opt_string(obj, "model_id", pkg.id.clone());
    let family = opt_string(obj, "family", pkg.family.clone());
    let name = opt_string(obj, "name", pkg.name.clone());
    let sample_rate = opt_i32(obj, "sample_rate", def.sample_rate);
    let min_speed = opt_f32(obj, "min_speed", def.min_speed);
    let max_speed = opt_f32(obj, "max_speed", def.max_speed);
    let samples_per_word = opt_i32(obj, "samples_per_word", def.samples_per_word);
    let drop_word_index = opt_i32(obj, "drop_word_index", def.drop_word_index);
    let speed_test_text = opt_string(obj, "speed_test_text", def.speed_test_text);
    let default_voice = opt_string(obj, "default_voice", pkg.default_voice.clone());

    if sample_rate <= 0 || samples_per_word <= 0 {
        return Err(SirenError::model_invalid(
            "fake model sample_rate and samples_per_word must be positive",
        ));
    }

    let route_order = if let Some(arr) = obj.get("route_order") {
        let items = arr
            .as_array()
            .ok_or_else(|| SirenError::model_invalid("route_order must be an array"))?;
        let mut routes = Vec::with_capacity(items.len());
        for item in items {
            let s = item
                .as_str()
                .ok_or_else(|| SirenError::model_invalid("route_order entry must be a string"))?;
            let r = parse_route_str(s).ok_or_else(|| {
                SirenError::model_invalid(format!("unknown route in route_order: {s}"))
            })?;
            routes.push(r);
        }
        routes
    } else {
        def.route_order
    };

    let mut route_behaviors = BTreeMap::new();
    if let Some(map_val) = obj.get("route_behaviors") {
        let map = map_val
            .as_object()
            .ok_or_else(|| SirenError::model_invalid("route_behaviors must be a JSON object"))?;
        for (k, v) in map {
            let r = parse_route_str(k).ok_or_else(|| {
                SirenError::model_invalid(format!("unknown route in route_behaviors: {k}"))
            })?;
            route_behaviors.insert(r, deserialize_behavior(v)?);
        }
    }

    let mut route_memory_bytes = BTreeMap::new();
    if let Some(map_val) = obj.get("route_memory_bytes") {
        let map = map_val
            .as_object()
            .ok_or_else(|| SirenError::model_invalid("route_memory_bytes must be a JSON object"))?;
        for (k, v) in map {
            if let (Some(r), Some(bytes)) = (parse_route_str(k), v.as_u64()) {
                route_memory_bytes.insert(r, bytes);
            }
        }
    }

    let voices = if let Some(arr_val) = obj.get("voices") {
        let items = arr_val
            .as_array()
            .ok_or_else(|| SirenError::model_invalid("voices must be an array"))?;
        let mut list = Vec::with_capacity(items.len());
        for item in items {
            let Some(vobj) = item.as_object() else {
                continue;
            };
            let id = opt_string(vobj, "id", String::new());
            if id.is_empty() {
                continue;
            }
            let name = opt_string(vobj, "name", id.clone());
            let language = opt_string(vobj, "language", "en-US".to_string());
            list.push(Voice { id, name, language });
        }
        list
    } else {
        pkg.voices
            .iter()
            .map(|pv| Voice {
                id: pv.id.clone(),
                name: pv.name.clone(),
                language: pv.language.clone(),
            })
            .collect()
    };

    let languages = if let Some(arr_val) = obj.get("languages") {
        let items = arr_val
            .as_array()
            .ok_or_else(|| SirenError::model_invalid("languages must be an array"))?;
        let mut list = Vec::with_capacity(items.len());
        for item in items {
            if let Some(s) = item.as_str() {
                list.push(s.to_string());
            }
        }
        list
    } else {
        pkg.languages.clone()
    };

    Ok(FakeModelConfig {
        model_id,
        family,
        name,
        sample_rate,
        min_speed,
        max_speed,
        samples_per_word,
        route_order,
        route_behaviors,
        route_memory_bytes,
        drop_word_index,
        speed_test_text,
        default_voice,
        voices,
        languages,
    })
}
