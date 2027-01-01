// SPDX-License-Identifier: MIT

//! Shared text-to-speech engine loop, cancellation, yield, and route fallback.
//!
//! # Lock Ordering & Panic-Free State Discipline
//!
//! 1. `control.state_mu: Mutex<ControlState>` protects ONLY lightweight scalar
//!    control state (`speaking`, `hw_transitioning`, `unloading`,
//!    `in_flight_calls`, `current_job`, `cancel_requested`, `yield_requested`,
//!    `hardware_yielded`, `yield_timed_out`, `poisoned_reason`).
//! 2. `route_mu: Mutex<RouteRuntime>` protects only the active `RouteWorker`
//!    handle (`Option<RouteWorker>`), `route`, and `failed_routes`. Callers
//!    always `take()` the worker out before invoking it so `route_mu` is NEVER
//!    held across any family/model/speech call.
//! 3. `worker.chan.mu` and `abandoned_mu` are leaf locks owned by
//!    `crate::worker`. `RouteWorker` holds no reference to `Control`.
//! 4. The only nested lock edge is the single acyclic leaf edge
//!    `abandoned_mu -> worker.chan.mu` inside `reap_finished_abandoned` (no
//!    lock is held across `handle.join()`).
//! 5. NEVER invoke any `Family`/`Model`/`Speech` method or user
//!    `on_audio`/`on_result` callback while holding any engine lock.

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use siren_core::cancel::Canceller;
use siren_core::cpu_time::ProcessCpuTime;
use siren_core::error::{SirenError, SirenResult, SirenStatus};
use siren_core::family::{
    Family, HardwareWaitHook, ModelInfo, Phone, Progress, Route, RouteAbortSignal, RouteContext,
    Sentence, StepKind, Voice,
};
use siren_core::package::{Package, load_package};
use siren_core::sentences::split_sentences_for_language;
use siren_hexagon::QUICK_NPU_PROBE_WAIT;

use crate::events::{
    EventDispatcher, HardwareEvent, HardwareEventType, HardwareListener, HardwareReason,
};
use crate::log::{log_info, log_warn};
use crate::registry::find_family;
use crate::routes::{detect_phone_with, probe_gpu, route_supported_on_phone};
use crate::sanity::SegmentSanityTracker;
use crate::worker::{
    AbandonedWorker, ExecOutcome, RouteWorker, SHUTDOWN_ABANDON_TIMEOUT, WorkerCmd, WorkerResp,
    drain_abandoned_threads, lock_unpoison, reap_finished_abandoned,
};

const DEFAULT_SPEED_TEST_TEXT: &str = "The quick brown fox jumps.";

/// Default idle duration before a warm temporary fallback worker (kept alive
/// across consecutive busy speeches) exits on its own thread to free memory.
pub const DEFAULT_FALLBACK_IDLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum valid job identifier (inclusive), keeping IDs exact in JavaScript.
pub const MAX_JOB_ID: i64 = (1i64 << 53) - 1;

/// Default wall-clock NPU busy-wait limit for siren (Draft 6 Section 1).
pub const DEFAULT_NPU_WAIT_MS: i32 = 1000;

/// Default minimum interval between mid-speak NPU re-promotion probes
/// at sentence boundaries while running on a temporary busy fallback (Draft 7).
pub const DEFAULT_MID_SPEAK_PROMOTE_INTERVAL: Duration = Duration::from_secs(5);

/// Default idle duration before an explicitly prepared/requested secondary
/// route copy (GPU or CPU) exits on its own thread to free memory (Draft 9).
pub const DEFAULT_EXPLICIT_ROUTE_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Valid concrete route skip bits (`1 << (route as i32)` for NPU, GPU, CPU).
const VALID_SKIP_ROUTES_MASK: i32 =
    (1 << (Route::Npu as i32)) | (1 << (Route::Gpu as i32)) | (1 << (Route::Cpu as i32));

/// Returns the `EngineConfig::skip_routes` bit for a concrete `Route` (0 for `Route::Auto`).
pub const fn route_skip_bit(route: Route) -> i32 {
    match route {
        Route::Auto => 0,
        Route::Npu | Route::Gpu | Route::Cpu => 1 << (route as i32),
    }
}

/// Injectable GPU availability probe for lazy Vulkan probing.
#[derive(Clone)]
pub struct GpuProbe(Arc<dyn Fn() -> bool + Send + Sync>);

impl GpuProbe {
    pub fn new<F>(f: F) -> Self
    where
        F: Fn() -> bool + Send + Sync + 'static,
    {
        Self(Arc::new(f))
    }

    pub fn run(&self) -> bool {
        (self.0)()
    }
}

impl std::fmt::Debug for GpuProbe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GpuProbe(..)")
    }
}

/// Configuration for [`Engine::load`].
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub route: Route,
    pub threads: i32,
    pub dsp_lib_dir: Option<PathBuf>,
    pub pipeline_cache_dir: Option<PathBuf>,
    pub low_priority: bool,
    /// Maximum wall-clock milliseconds a job waits for a busy NPU (default 1000).
    pub npu_wait_ms: i32,
    /// Bit mask of concrete routes `Route::Auto` must not try (`1 << (route as i32)`).
    /// Ignored when `route` is a forced concrete route.
    pub skip_routes: i32,
    pub phone_override: Option<Phone>,
    /// Optional custom GPU availability probe used instead of `siren_vulkan::probe_gpu`
    /// when `phone_override` is `None`. Invoked lazily only when `Route::Gpu` is forced
    /// or reached as a non-skipped `Route::Auto` candidate.
    pub gpu_probe: Option<GpuProbe>,
    pub npu_call_timeout: Duration,
    /// Timeout applied to `Family::open` and initial metadata extraction.
    /// `Duration::ZERO` disables the timeout.
    pub open_timeout: Duration,
    pub max_realtime_factor: f64,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            route: Route::Auto,
            threads: 0,
            dsp_lib_dir: None,
            pipeline_cache_dir: None,
            low_priority: true,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS,
            skip_routes: 0,
            phone_override: None,
            gpu_probe: None,
            npu_call_timeout: Duration::from_secs(3),
            open_timeout: Duration::from_secs(30),
            max_realtime_factor: 0.8,
        }
    }
}

/// A streamed audio chunk delivered to the caller's callback during [`Engine::speak`].
#[derive(Debug, Clone, Copy)]
pub struct Chunk<'a> {
    pub samples: &'a [i16],
    pub sample_rate: i32,
    pub text_start: usize,
    pub text_end: usize,
    pub segment: i32,
    pub segment_end: bool,
}

/// Parameters for one [`Engine::speak`] request.
pub struct SpeakRequest<'a> {
    pub text: &'a str,
    pub voice: Option<&'a str>,
    pub speed: f32,
    pub job: i64,
    /// Per-job execution route (`Auto` follows the load route; `Npu` is invalid here).
    pub route: Route,
    /// Whether context-sensitive pronunciation rules are enabled (default `true`).
    /// Ignored by families without pronunciation rules.
    pub pronunciation_rules: bool,
}

impl<'a> SpeakRequest<'a> {
    pub const fn new(text: &'a str, job: i64) -> Self {
        Self {
            text,
            voice: None,
            speed: 1.0,
            job,
            route: Route::Auto,
            pronunciation_rules: true,
        }
    }
}

/// Summary populated on both success and failure of [`Engine::speak`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakResult {
    pub job: i64,
    pub route: Route,
    pub fell_back: bool,
    pub fallback_reason: HardwareReason,
    pub hardware_wait_ms: f64,
    pub first_output_ms: f64,
    pub total_ms: f64,
    pub stopped: bool,
    pub fallbacks: i32,
    pub unknown_symbols: i32,
    pub text_done: usize,
    pub samples: i64,
    pub cpu_ms: f64,
}

impl Default for SpeakResult {
    fn default() -> Self {
        Self {
            job: 0,
            route: Route::Auto,
            fell_back: false,
            fallback_reason: HardwareReason::None,
            hardware_wait_ms: 0.0,
            first_output_ms: 0.0,
            total_ms: 0.0,
            stopped: false,
            fallbacks: 0,
            unknown_symbols: 0,
            text_done: 0,
            samples: 0,
            cpu_ms: 0.0,
        }
    }
}

/// Successful output of [`Engine::load`], carrying optional fallback details.
pub struct LoadOutput {
    pub engine: Engine,
    pub detail: String,
}

#[derive(Default)]
struct ControlState {
    speaking: bool,
    hw_transitioning: bool,
    unloading: bool,
    in_flight_calls: usize,
    current_job: i64,
    cancel_requested: bool,
    active_canceller: Option<Arc<Canceller>>,
    yield_requested: bool,
    hardware_yielded: bool,
    yield_release_pending: bool,
    yield_timed_out: bool,
    needs_idle_resume: bool,
    in_audio_callback_thread: Option<ThreadId>,
    waiting_for_prepare: Vec<i64>,
    cancelled_waiting_jobs: BTreeSet<i64>,
    poisoned_reason: Option<String>,
}

struct Control {
    state_mu: Mutex<ControlState>,
    state_cv: Condvar,
    yield_cv: Condvar,
    idle_cv: Condvar,
}

impl Default for Control {
    fn default() -> Self {
        Self {
            state_mu: Mutex::new(ControlState::default()),
            state_cv: Condvar::new(),
            yield_cv: Condvar::new(),
            idle_cv: Condvar::new(),
        }
    }
}

struct RouteRuntime {
    worker: Option<RouteWorker>,
    route: Route,
    parked_primary: Option<(Route, RouteWorker)>,
    primary_yielded: bool,
    on_fallback: bool,
    secondary_is_explicit: bool,
    npu_dropped_emitted: bool,
    last_npu_try: Option<Instant>,
    failed_routes: BTreeSet<Route>,
    phone: Phone,
    gpu_probed: bool,
}

// The large `Resp` variant is the normal hot-path outcome; keep it unboxed to
// avoid a heap allocation on every synthesis step.
#[allow(clippy::large_enum_variant)]
enum WorkerCallResult {
    Resp(WorkerResp),
    TimedOut,
    NoWorker,
    Exited,
}

enum GateOutcome {
    Continue,
    Cancelled,
    RouteBusy {
        error: SirenError,
    },
    RouteFailed {
        panicked: bool,
        timed_out: bool,
        error: SirenError,
    },
}

enum InvokeYieldResult {
    Ok,
    NoWorker,
    PendingRelease,
    Err(SirenError),
    TimedOut,
    Panicked,
    Exited,
}

enum InvokeResumeResult {
    Ok,
    NoWorker,
    Err(SirenError),
    TimedOut,
    Panicked,
    Exited,
}

/// Loaded speech synthesis engine.
pub struct Engine {
    config: EngineConfig,
    package: Package,
    family: Arc<dyn Family>,
    auto_mode: bool,
    load_route: Route,
    candidate_routes: Vec<Route>,
    model_info: ModelInfo,
    load_speed_test: Option<(f64, f64)>,
    active_route_code: Arc<AtomicI32>,
    fallback_idle_timeout_ns: AtomicU64,
    explicit_route_idle_timeout_ns: AtomicU64,
    mid_speak_promote_interval_ns: AtomicU64,
    control: Arc<Control>,
    events: Arc<EventDispatcher>,
    route_mu: Mutex<RouteRuntime>,
    abandoned_mu: Mutex<Vec<AbandonedWorker>>,
    #[cfg(any(test, feature = "test-family"))]
    before_speak_gate_hook: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
}

#[inline]
fn cancel_applies(state: &ControlState, job: i64) -> bool {
    state.unloading || (state.cancel_requested && (job == 0 || state.current_job == job))
}

const MAX_NPU_DIAG_CHARS: usize = 160;

fn is_safe_npu_diag(msg: &str) -> bool {
    // Allow the exact hardware token "VTCM/HMX" emitted by siren-hexagon while
    // rejecting all other path separators ('/' and '\\').
    !msg.is_empty()
        && (msg.starts_with("npu: ") || msg.starts_with("hexagon: "))
        && !msg.contains('\\')
        && !msg.replace("VTCM/HMX", "VTCM_HMX").contains('/')
}

fn sanitize_npu_diag(msg: &str) -> String {
    msg.chars()
        .take(MAX_NPU_DIAG_CHARS)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect()
}

fn format_npu_or_plain_warn(
    prefix: &str,
    route: Route,
    status: SirenStatus,
    error_msg: &str,
) -> String {
    if route == Route::Npu && is_safe_npu_diag(error_msg) {
        format!(
            "{prefix} status={} detail={}",
            status.as_str(),
            sanitize_npu_diag(error_msg)
        )
    } else {
        format!("{prefix} status={}", status.as_str())
    }
}

fn log_npu_or_plain_warn(prefix: &str, route: Route, status: SirenStatus, error_msg: &str) {
    log_warn(&format_npu_or_plain_warn(prefix, route, status, error_msg));
}

fn map_forced_open_status(status: SirenStatus) -> SirenStatus {
    match status {
        SirenStatus::ModelInvalid
        | SirenStatus::OutOfMemory
        | SirenStatus::Timeout
        | SirenStatus::NpuBusy
        | SirenStatus::InvalidUse => status,
        _ => SirenStatus::HardwareFailed,
    }
}

fn open_timeout_opt(config: &EngineConfig) -> Option<Duration> {
    if config.open_timeout.is_zero() {
        None
    } else {
        Some(config.open_timeout)
    }
}

fn effective_timeout(
    model_timeout: Option<Duration>,
    route: Route,
    npu_call_timeout: Duration,
) -> Option<Duration> {
    if let Some(d) = model_timeout
        && !d.is_zero()
    {
        return Some(d);
    }
    if route == Route::Npu && !npu_call_timeout.is_zero() {
        return Some(npu_call_timeout);
    }
    None
}

fn make_route_context(
    config: &EngineConfig,
    route: Route,
    abort_signal: Arc<RouteAbortSignal>,
    on_npu_waiting: Option<HardwareWaitHook>,
) -> RouteContext {
    let call_timeout = if route == Route::Npu {
        config.npu_call_timeout
    } else {
        Duration::ZERO
    };
    let resolved_threads = if config.threads == 0 {
        2
    } else {
        config.threads
    };
    let npu_wait_limit = Duration::from_millis(config.npu_wait_ms.max(0) as u64);
    RouteContext {
        route,
        threads: resolved_threads,
        dsp_lib_dir: config.dsp_lib_dir.clone(),
        pipeline_cache_dir: config.pipeline_cache_dir.clone(),
        low_priority: config.low_priority,
        call_timeout,
        npu_wait_limit,
        on_npu_waiting,
        abort_signal,
    }
}

fn open_route_worker(
    family: &Arc<dyn Family>,
    package: &Package,
    config: &EngineConfig,
    route: Route,
    abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
) -> SirenResult<RouteWorker> {
    open_route_worker_with_wait(family, package, config, route, None, None, abandoned_mu)
}

fn open_route_worker_with_wait(
    family: &Arc<dyn Family>,
    package: &Package,
    config: &EngineConfig,
    route: Route,
    busy_wait_override: Option<Duration>,
    on_npu_waiting: Option<HardwareWaitHook>,
    abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
) -> SirenResult<RouteWorker> {
    let abort_signal = RouteAbortSignal::new();
    let ctx = make_route_context(config, route, abort_signal, on_npu_waiting);
    RouteWorker::open_with_wait(
        family,
        package,
        ctx,
        busy_wait_override,
        open_timeout_opt(config),
        abandoned_mu,
    )
}

fn run_speed_test(
    worker: RouteWorker,
    config: &EngineConfig,
    control: &Arc<Control>,
    abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    job: i64,
    track_cancel: bool,
    check_sanity: bool,
) -> Result<(RouteWorker, f64, f64), Box<(Option<RouteWorker>, SirenError)>> {
    let info = worker.info().clone();
    let voice = match info
        .find_voice(&info.default_voice)
        .or_else(|| info.voices.first())
        .cloned()
    {
        Some(v) => v,
        None => {
            return Err(Box::new((
                Some(worker),
                SirenError::internal("model declares no voices"),
            )));
        }
    };

    let text = {
        let t = worker.speed_test_text();
        if t.is_empty() {
            DEFAULT_SPEED_TEST_TEXT
        } else {
            t
        }
    };
    let speed = 1.0f32.clamp(info.min_speed, info.max_speed);
    let sent = Sentence {
        text: text.to_string(),
        text_start: 0,
        text_end: text.len(),
        segment: 0,
    };
    let timeout = effective_timeout(
        worker.model_timeout(),
        worker.route(),
        config.npu_call_timeout,
    );

    if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
        return Err(Box::new((Some(worker), SirenError::cancelled())));
    }

    let t0 = Instant::now();
    let mut worker = match worker.exec(
        WorkerCmd::Start {
            sentence: sent,
            next_sentence: None,
            next_next_text: None,
            voice,
            speed,
            pronunciation_rules: true,
            cancel_signal: None,
        },
        timeout,
        abandoned_mu,
    ) {
        ExecOutcome::Done(w, WorkerResp::Started) => w,
        ExecOutcome::Done(w, WorkerResp::Err(err)) => {
            if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                return Err(Box::new((Some(w), SirenError::cancelled())));
            }
            return Err(Box::new((Some(w), err)));
        }
        ExecOutcome::Done(w, WorkerResp::Panicked(msg)) => {
            return Err(Box::new((Some(w), SirenError::internal(msg))));
        }
        ExecOutcome::Done(w, _) => {
            return Err(Box::new((
                Some(w),
                SirenError::internal("unexpected speed test start response"),
            )));
        }
        ExecOutcome::TimedOut => {
            if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                return Err(Box::new((None, SirenError::cancelled())));
            }
            return Err(Box::new((
                None,
                SirenError::timeout("speed test start timed out"),
            )));
        }
        ExecOutcome::Exited => {
            return Err(Box::new((
                None,
                SirenError::internal("speed test worker exited"),
            )));
        }
    };

    let mut total_samples: i64 = 0;
    let mut sanity = SegmentSanityTracker::new(info.sample_rate);

    loop {
        if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
            return clear_speed_test_and_return(
                worker,
                timeout,
                abandoned_mu,
                SirenError::cancelled(),
            );
        }

        match worker.exec(WorkerCmd::Next, timeout, abandoned_mu) {
            ExecOutcome::Done(w, WorkerResp::Step { step, samples, .. }) => {
                worker = w;
                let is_done = step.kind == StepKind::Done;
                total_samples = total_samples.saturating_add(samples.len() as i64);
                if check_sanity && let Err(reason) = sanity.check_chunk(&samples, is_done) {
                    return clear_speed_test_and_return(
                        worker,
                        timeout,
                        abandoned_mu,
                        SirenError::hardware_failed(format!(
                            "speed test audio failed sanity check: {reason}"
                        )),
                    );
                }
                if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                    return clear_speed_test_and_return(
                        worker,
                        timeout,
                        abandoned_mu,
                        SirenError::cancelled(),
                    );
                }
                if is_done {
                    break;
                }
            }
            ExecOutcome::Done(w, WorkerResp::Err(err)) => {
                if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                    return clear_speed_test_and_return(
                        w,
                        timeout,
                        abandoned_mu,
                        SirenError::cancelled(),
                    );
                }
                return clear_speed_test_and_return(w, timeout, abandoned_mu, err);
            }
            ExecOutcome::Done(w, WorkerResp::Panicked(msg)) => {
                return Err(Box::new((Some(w), SirenError::internal(msg))));
            }
            ExecOutcome::Done(w, _) => {
                return Err(Box::new((
                    Some(w),
                    SirenError::internal("unexpected speed test step response"),
                )));
            }
            ExecOutcome::TimedOut => {
                if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                    return Err(Box::new((None, SirenError::cancelled())));
                }
                return Err(Box::new((
                    None,
                    SirenError::timeout("speed test timed out"),
                )));
            }
            ExecOutcome::Exited => {
                return Err(Box::new((
                    None,
                    SirenError::internal("speed test worker exited"),
                )));
            }
        }
    }

    worker = match worker.exec(WorkerCmd::ClearSpeech, timeout, abandoned_mu) {
        ExecOutcome::Done(w, WorkerResp::SpeechCleared) => w,
        ExecOutcome::Done(w, _) => {
            return Err(Box::new((
                Some(w),
                SirenError::internal("unexpected speed test clear response"),
            )));
        }
        ExecOutcome::TimedOut => {
            if track_cancel && cancel_applies(&lock_unpoison(&control.state_mu), job) {
                return Err(Box::new((None, SirenError::cancelled())));
            }
            return Err(Box::new((
                None,
                SirenError::timeout("speed test clear speech timed out"),
            )));
        }
        ExecOutcome::Exited => {
            return Err(Box::new((
                None,
                SirenError::internal("speed test worker exited"),
            )));
        }
    };

    if total_samples <= 0 || info.sample_rate <= 0 {
        return Err(Box::new((
            Some(worker),
            SirenError::internal("speed test produced no audio"),
        )));
    }

    let wall_secs = t0.elapsed().as_secs_f64();
    let wall_ms = wall_secs * 1000.0;
    let audio_secs = (total_samples as f64) / (info.sample_rate as f64);
    let rtf = wall_secs / audio_secs;

    if rtf > config.max_realtime_factor {
        return Err(Box::new((
            Some(worker),
            SirenError::hardware_failed(format!(
                "too slow (rtf {rtf:.2} > {:.2})",
                config.max_realtime_factor
            )),
        )));
    }
    Ok((worker, rtf, wall_ms))
}

fn clear_speed_test_and_return(
    worker: RouteWorker,
    timeout: Option<Duration>,
    abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    err: SirenError,
) -> Result<(RouteWorker, f64, f64), Box<(Option<RouteWorker>, SirenError)>> {
    match worker.exec(WorkerCmd::ClearSpeech, timeout, abandoned_mu) {
        ExecOutcome::Done(w, _) => Err(Box::new((Some(w), err))),
        ExecOutcome::TimedOut => {
            if err.status == SirenStatus::Cancelled {
                Err(Box::new((None, err)))
            } else {
                Err(Box::new((
                    None,
                    SirenError::timeout("speed test clear speech timed out"),
                )))
            }
        }
        ExecOutcome::Exited => Err(Box::new((None, err))),
    }
}

fn dedup_routes(routes: Vec<Route>) -> Vec<Route> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(routes.len());
    for r in routes {
        if r.is_concrete() && seen.insert(r) {
            out.push(r);
        }
    }
    out
}

impl Engine {
    /// Loads a model package and opens an execution route.
    pub fn load(config: EngineConfig) -> SirenResult<LoadOutput> {
        if config.model_dir.as_os_str().is_empty() {
            return Err(SirenError::invalid_use("model_dir must not be empty"));
        }
        if !matches!(
            config.route,
            Route::Auto | Route::Npu | Route::Gpu | Route::Cpu
        ) {
            return Err(SirenError::invalid_use("invalid route"));
        }
        if !(0..=8).contains(&config.threads) {
            return Err(SirenError::invalid_use("threads must be in 0..=8"));
        }
        if config.npu_wait_ms < 0 {
            return Err(SirenError::invalid_use("npu_wait_ms must be >= 0"));
        }
        if config.route == Route::Auto {
            if (config.skip_routes & !VALID_SKIP_ROUTES_MASK) != 0 {
                return Err(SirenError::invalid_use("invalid skip_routes bitmask"));
            }
            if config.skip_routes == VALID_SKIP_ROUTES_MASK {
                return Err(SirenError::invalid_use(
                    "skip_routes must not skip all routes",
                ));
            }
        }

        let package = load_package(&config.model_dir)?;
        let family = find_family(&package.family).ok_or_else(|| {
            SirenError::model_invalid(format!("unknown family: {}", package.family))
        })?;

        match catch_unwind(AssertUnwindSafe(|| family.check(&package))) {
            Ok(Ok(())) => {}
            Ok(Err(err)) => return Err(err),
            Err(_) => return Err(SirenError::internal("family package check panicked")),
        }

        let skip_npu_probe = matches!(config.route, Route::Gpu | Route::Cpu)
            || (config.route == Route::Auto
                && (config.skip_routes & route_skip_bit(Route::Npu)) != 0);
        let (mut phone, mut gpu_probed) = match config.phone_override {
            Some(p) => (p, true),
            None if skip_npu_probe => (
                Phone {
                    has_cpu: true,
                    has_gpu: false,
                    has_npu: false,
                    npu_arch: 0,
                },
                false,
            ),
            None => (detect_phone_with(config.dsp_lib_dir.as_deref()), false),
        };
        let run_gpu_probe = |cfg: &EngineConfig| -> bool {
            match &cfg.gpu_probe {
                Some(probe) => probe.run(),
                None => probe_gpu(),
            }
        };
        let control = Arc::new(Control::default());
        let abandoned_mu: Mutex<Vec<AbandonedWorker>> = Mutex::new(Vec::new());

        if config.route != Route::Auto {
            let route = config.route;
            if route == Route::Gpu && !gpu_probed {
                phone.has_gpu = run_gpu_probe(&config);
                gpu_probed = true;
            }
            if let Err(why) = route_supported_on_phone(route, &phone) {
                return Err(SirenError::hardware_failed(format!("{route}: {why}")));
            }
            let worker = match open_route_worker(&family, &package, &config, route, &abandoned_mu) {
                Ok(w) => w,
                Err(err) => {
                    drain_abandoned_threads(&abandoned_mu);
                    let mapped = map_forced_open_status(err.status);
                    return Err(SirenError::new(mapped, format!("{route}: {}", err.message)));
                }
            };
            let mut model_info = worker.info().clone();
            model_info.memory_bytes = family.memory_bytes(&package, route);
            log_info(&format!("loaded route={route} mode=forced"));
            let engine = Self {
                config,
                package,
                family,
                auto_mode: false,
                load_route: route,
                candidate_routes: vec![route],
                model_info,
                load_speed_test: None,
                active_route_code: Arc::new(AtomicI32::new(route as i32)),
                fallback_idle_timeout_ns: AtomicU64::new(
                    DEFAULT_FALLBACK_IDLE_TIMEOUT.as_nanos() as u64
                ),
                explicit_route_idle_timeout_ns: AtomicU64::new(
                    DEFAULT_EXPLICIT_ROUTE_IDLE_TIMEOUT.as_nanos() as u64,
                ),
                mid_speak_promote_interval_ns: AtomicU64::new(
                    DEFAULT_MID_SPEAK_PROMOTE_INTERVAL.as_nanos() as u64,
                ),
                control,
                events: EventDispatcher::new(),
                route_mu: Mutex::new(RouteRuntime {
                    worker: Some(worker),
                    route,
                    parked_primary: None,
                    primary_yielded: false,
                    on_fallback: false,
                    secondary_is_explicit: false,
                    npu_dropped_emitted: false,
                    last_npu_try: None,
                    failed_routes: BTreeSet::new(),
                    phone,
                    gpu_probed,
                }),
                abandoned_mu,
                #[cfg(any(test, feature = "test-family"))]
                before_speak_gate_hook: Mutex::new(None),
            };
            return Ok(LoadOutput {
                engine,
                detail: String::new(),
            });
        }

        // Let families declare their route order before touching the Vulkan driver:
        // when GPU has not been probed yet, advertise `has_gpu: true` during discovery
        // and lazily probe Vulkan only if `Route::Gpu` survives `skip_routes` and is reached.
        let discovery_phone = if gpu_probed {
            phone
        } else {
            Phone {
                has_gpu: true,
                ..phone
            }
        };
        let raw_candidates = match catch_unwind(AssertUnwindSafe(|| {
            family.routes(&package, &discovery_phone)
        })) {
            Ok(v) => v,
            Err(_) => return Err(SirenError::internal("family route discovery panicked")),
        };
        let all_candidates = dedup_routes(raw_candidates);
        if all_candidates.is_empty() {
            return Err(SirenError::hardware_failed(
                "family returned no candidate routes",
            ));
        }
        let mut skipped: Vec<Route> = Vec::new();
        let mut candidates: Vec<Route> = Vec::with_capacity(all_candidates.len());
        for route in all_candidates {
            if (config.skip_routes & route_skip_bit(route)) != 0 {
                skipped.push(route);
            } else {
                candidates.push(route);
            }
        }
        if candidates.is_empty() {
            let names: Vec<String> = skipped.iter().map(|r| r.to_string()).collect();
            return Err(SirenError::hardware_failed(format!(
                "all candidate routes skipped by skip_routes ({})",
                names.join(", ")
            )));
        }

        let mut reasons: Vec<String> = Vec::new();
        let mut failed_routes: BTreeSet<Route> = BTreeSet::new();
        let mut any_load = false;
        let mut any_busy = false;
        let mut any_timeout = false;
        let mut any_oom = false;

        for &route in &candidates {
            if route == Route::Gpu && !gpu_probed {
                phone.has_gpu = run_gpu_probe(&config);
                gpu_probed = true;
            }
            if let Err(why) = route_supported_on_phone(route, &phone) {
                reasons.push(format!("{route}: {why}"));
                failed_routes.insert(route);
                continue;
            }

            let mut worker =
                match open_route_worker(&family, &package, &config, route, &abandoned_mu) {
                    Ok(w) => w,
                    Err(err) => {
                        if err.status == SirenStatus::ModelInvalid {
                            any_load = true;
                            if route == Route::Npu {
                                log_npu_or_plain_warn(
                                    &format!("load route={route} failed"),
                                    route,
                                    err.status,
                                    &err.message,
                                );
                            }
                            reasons.push(format!("{route}: {}", err.message));
                            failed_routes.insert(route);
                            break;
                        }
                        if err.status == SirenStatus::NpuBusy {
                            // Busy is temporary: leave the route out of failed_routes so a
                            // later speak can promote to it once the accelerator is free.
                            any_busy = true;
                            if route == Route::Npu {
                                log_npu_or_plain_warn(
                                    &format!("load route={route} busy (temporary)"),
                                    route,
                                    err.status,
                                    &err.message,
                                );
                            }
                            reasons.push(format!("{route}: busy (will retry)"));
                            continue;
                        }
                        if err.status == SirenStatus::Timeout {
                            any_timeout = true;
                        } else if err.status == SirenStatus::OutOfMemory {
                            any_oom = true;
                        }
                        if route == Route::Npu {
                            log_npu_or_plain_warn(
                                &format!("load route={route} failed"),
                                route,
                                err.status,
                                &err.message,
                            );
                        }
                        reasons.push(format!("{route}: {}", err.message));
                        failed_routes.insert(route);
                        continue;
                    }
                };

            let mut load_speed_test: Option<(f64, f64)> = None;
            if route != Route::Npu {
                let check_sanity = route != Route::Cpu;
                let retire_timeout =
                    effective_timeout(worker.model_timeout(), route, config.npu_call_timeout);
                match run_speed_test(
                    worker,
                    &config,
                    &control,
                    &abandoned_mu,
                    0,
                    false,
                    check_sanity,
                ) {
                    Ok((w, rtf, wall_ms)) => {
                        worker = w;
                        load_speed_test = Some((rtf, wall_ms));
                        log_info(&format!(
                            "speed_test route={route} rtf={rtf:.2} ms={wall_ms:.1}"
                        ));
                    }
                    Err(boxed) => {
                        let (maybe_worker, err) = *boxed;
                        let mut retire_failed = maybe_worker.is_none();
                        if let Some(w) = maybe_worker
                            && !w.retire(retire_timeout, &abandoned_mu)
                        {
                            retire_failed = true;
                        }
                        if err.status == SirenStatus::NpuBusy && !retire_failed {
                            any_busy = true;
                            reasons.push(format!("{route}: busy (will retry)"));
                            continue;
                        }
                        if err.status == SirenStatus::Timeout {
                            any_timeout = true;
                        } else if err.status == SirenStatus::OutOfMemory {
                            any_oom = true;
                        }
                        reasons.push(format!("{route}: {}", err.message));
                        failed_routes.insert(route);
                        continue;
                    }
                }
            }

            reap_finished_abandoned(&abandoned_mu);

            let mut model_info = worker.info().clone();
            model_info.memory_bytes = family.memory_bytes(&package, route);
            let detail = reasons.join("; ");
            let preferred_route = candidates
                .iter()
                .copied()
                .find(|r| !failed_routes.contains(r))
                .unwrap_or(route);
            let on_fallback = candidates.contains(&Route::Npu)
                && !failed_routes.contains(&Route::Npu)
                && route != Route::Npu;
            let npu_dropped_emitted = failed_routes.contains(&Route::Npu);
            log_info(&format!(
                "loaded route={route} preferred={preferred_route} mode=auto"
            ));
            let engine = Self {
                config,
                package,
                family,
                auto_mode: true,
                load_route: route,
                candidate_routes: candidates,
                model_info,
                load_speed_test,
                active_route_code: Arc::new(AtomicI32::new(preferred_route as i32)),
                fallback_idle_timeout_ns: AtomicU64::new(
                    DEFAULT_FALLBACK_IDLE_TIMEOUT.as_nanos() as u64
                ),
                explicit_route_idle_timeout_ns: AtomicU64::new(
                    DEFAULT_EXPLICIT_ROUTE_IDLE_TIMEOUT.as_nanos() as u64,
                ),
                mid_speak_promote_interval_ns: AtomicU64::new(
                    DEFAULT_MID_SPEAK_PROMOTE_INTERVAL.as_nanos() as u64,
                ),
                control,
                events: EventDispatcher::new(),
                route_mu: Mutex::new(RouteRuntime {
                    worker: Some(worker),
                    route,
                    parked_primary: None,
                    primary_yielded: false,
                    on_fallback,
                    secondary_is_explicit: false,
                    npu_dropped_emitted,
                    last_npu_try: None,
                    failed_routes,
                    phone,
                    gpu_probed,
                }),
                abandoned_mu,
                #[cfg(any(test, feature = "test-family"))]
                before_speak_gate_hook: Mutex::new(None),
            };
            return Ok(LoadOutput { engine, detail });
        }

        // Wait briefly for any abandoned open/speed-test workers before returning load error.
        drain_abandoned_threads(&abandoned_mu);

        let status = if any_load {
            SirenStatus::ModelInvalid
        } else if any_busy {
            SirenStatus::NpuBusy
        } else if any_timeout {
            SirenStatus::Timeout
        } else if any_oom {
            SirenStatus::OutOfMemory
        } else {
            SirenStatus::HardwareFailed
        };
        Err(SirenError::new(status, reasons.join("; ")))
    }

    /// Returns what the next job will try first.
    ///
    /// A temporary busy fallback does not change this; `NPU_DROPPED` does.
    pub fn active_route(&self) -> Route {
        Route::from_i32(self.active_route_code.load(Ordering::Acquire)).unwrap_or(Route::Auto)
    }

    fn executing_route(&self) -> Route {
        lock_unpoison(&self.route_mu).route
    }

    fn compute_preferred_route(&self, rt: &RouteRuntime) -> Route {
        if !self.auto_mode {
            return self.candidate_routes.first().copied().unwrap_or(rt.route);
        }
        self.candidate_routes
            .iter()
            .copied()
            .find(|r| !rt.failed_routes.contains(r))
            .unwrap_or(rt.route)
    }

    fn is_below_preferred(&self, rt: &RouteRuntime) -> bool {
        self.auto_mode && self.compute_preferred_route(rt) != rt.route
    }

    fn sync_active_route(&self, rt: &RouteRuntime) {
        let preferred = self.compute_preferred_route(rt);
        self.active_route_code
            .store(preferred as i32, Ordering::Release);
    }

    fn mark_route_failed(
        &self,
        rt: &mut RouteRuntime,
        route: Route,
        job: i64,
        waited_ms: f64,
    ) -> Option<HardwareEvent> {
        rt.failed_routes.insert(route);
        let new_active = self.compute_preferred_route(rt);
        self.active_route_code
            .store(new_active as i32, Ordering::Release);
        if route == Route::Npu && !rt.npu_dropped_emitted {
            rt.npu_dropped_emitted = true;
            let event_route = if self.auto_mode && new_active != Route::Npu {
                new_active
            } else {
                Route::Npu
            };
            Some(HardwareEvent {
                event_type: HardwareEventType::NpuDropped,
                route: event_route,
                reason: HardwareReason::NpuFailed,
                waited_ms,
                job,
            })
        } else {
            None
        }
    }

    fn make_waiting_hook(&self, job: i64) -> (HardwareWaitHook, Arc<AtomicBool>) {
        let events = Arc::clone(&self.events);
        let fired = Arc::new(AtomicBool::new(false));
        let fired_cb = Arc::clone(&fired);
        let hook = HardwareWaitHook(Arc::new(move || {
            if !fired_cb.swap(true, Ordering::AcqRel) {
                events.emit(HardwareEvent {
                    event_type: HardwareEventType::Waiting,
                    route: Route::Npu,
                    reason: HardwareReason::NpuBusy,
                    waited_ms: 0.0,
                    job,
                });
            }
        }));
        (hook, fired)
    }

    /// Registers or clears the hardware lifecycle event listener.
    ///
    /// Replacing or clearing the listener waits for any in-flight callback
    /// on another thread to complete before returning.
    pub fn set_hardware_listener(&self, listener: Option<HardwareListener>) {
        self.events.set_listener(listener);
    }

    /// Validates a per-job or `prepare` route override (Draft 9).
    fn validate_job_route(&self, route: Route) -> SirenResult<()> {
        if !matches!(route, Route::Auto | Route::Npu | Route::Gpu | Route::Cpu) {
            return Err(SirenError::invalid_use("invalid route"));
        }
        if route == Route::Npu {
            return Err(SirenError::invalid_use(
                "Route::Npu is not allowed per job; select it at load",
            ));
        }
        if !self.auto_mode {
            let fixed = self.candidate_routes[0];
            if route != Route::Auto && route != fixed {
                return Err(SirenError::invalid_use(format!(
                    "route {route} does not match fixed engine route {fixed}"
                )));
            }
        }
        Ok(())
    }

    /// Preloads a secondary route copy (`Gpu` or `Cpu`) so the first job on
    /// that route does not pay load cost, or drops any extra secondary copy when
    /// passed `Route::Auto` (Draft 9).
    pub fn prepare(&self, route: Route) -> SirenResult<()> {
        self.validate_job_route(route)?;

        {
            let mut st = lock_unpoison(&self.control.state_mu);
            loop {
                if st.unloading {
                    return Err(SirenError::cancelled());
                }
                if st.speaking {
                    return Err(SirenError::engine_busy("engine is already speaking"));
                }
                if route == Route::Gpu
                    && (st.yield_requested || st.hardware_yielded || st.yield_release_pending)
                {
                    st = match self.control.state_cv.wait(st) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    continue;
                }
                if st.hw_transitioning {
                    st = match self.control.state_cv.wait(st) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    continue;
                }
                st.hw_transitioning = true;
                break;
            }
        }

        struct PrepareGuard<'a>(&'a Arc<Control>);
        impl Drop for PrepareGuard<'_> {
            fn drop(&mut self) {
                let mut st = lock_unpoison(&self.0.state_mu);
                st.hw_transitioning = false;
                self.0.state_cv.notify_all();
                self.0.yield_cv.notify_all();
                self.0.idle_cv.notify_all();
            }
        }
        let _guard = PrepareGuard(&self.control);

        self.reap_idle_dropped_fallback();

        if route == Route::Auto {
            self.restore_parked_primary_and_drop_fallback();
            return Ok(());
        }
        if !self.auto_mode {
            return Ok(());
        }
        if self.try_reuse_explicit_worker(route, true) {
            return Ok(());
        }

        let mut dummy_res = SpeakResult::default();
        self.load_secondary_route(route, 0, false, true, &mut dummy_res)
    }

    /// Returns `true` when hardware is currently paused after [`Self::yield_hardware`].
    pub fn is_hardware_yielded(&self) -> bool {
        let st = lock_unpoison(&self.control.state_mu);
        st.yield_requested && st.hardware_yielded
    }

    pub fn model_info(&self) -> &ModelInfo {
        &self.model_info
    }

    /// Rough load-peak RAM estimate in bytes for `route`'s copy alone (whether loaded or not).
    ///
    /// Reports the peak RAM reached during load (including shared NPU/GPU buffers), not the lower
    /// settled RSS after speech, so callers can decide what fits in memory. `Route::Auto` returns
    /// the load route's figure, matching [`ModelInfo::memory_bytes`].
    pub fn memory_bytes(&self, route: Route) -> u64 {
        let target = match route {
            Route::Auto => self.load_route,
            r => r,
        };
        self.family.memory_bytes(&self.package, target)
    }

    /// Returns `(rtf, wall_ms)` from the load-time speed test when one ran in `Route::Auto`.
    pub fn load_speed_test(&self) -> Option<(f64, f64)> {
        self.load_speed_test
    }

    pub fn speak<F>(&self, req: &SpeakRequest<'_>, on_audio: F) -> (SirenStatus, SpeakResult)
    where
        F: FnMut(&Chunk<'_>) -> i32,
    {
        let mut out = SpeakResult::default();
        let status = self.speak_into(req, on_audio, |res| {
            out = *res;
        });
        (status, out)
    }

    pub fn speak_into<F, R>(&self, req: &SpeakRequest<'_>, on_audio: F, on_result: R) -> SirenStatus
    where
        F: FnMut(&Chunk<'_>) -> i32,
        R: FnOnce(&SpeakResult),
    {
        match self.speak_into_detailed(req, on_audio, on_result) {
            Ok(()) => SirenStatus::Ok,
            Err(err) => err.status,
        }
    }

    pub fn speak_into_detailed<F, R>(
        &self,
        req: &SpeakRequest<'_>,
        mut on_audio: F,
        on_result: R,
    ) -> SirenResult<()>
    where
        F: FnMut(&Chunk<'_>) -> i32,
        R: FnOnce(&SpeakResult),
    {
        let t0 = Instant::now();
        let cpu_t0 = ProcessCpuTime::now();
        {
            let mut st = lock_unpoison(&self.control.state_mu);
            st.in_flight_calls = st.in_flight_calls.saturating_add(1);
        }
        struct InFlightGuard<'a> {
            control: &'a Arc<Control>,
        }
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                let mut st = lock_unpoison(&self.control.state_mu);
                st.in_flight_calls = st.in_flight_calls.saturating_sub(1);
                if st.in_flight_calls == 0 {
                    self.control.idle_cv.notify_all();
                }
            }
        }
        let _in_flight_guard = InFlightGuard {
            control: &self.control,
        };

        let mut res = SpeakResult {
            job: req.job,
            route: self.executing_route(),
            ..Default::default()
        };

        let finalize_early = |res: &mut SpeakResult, on_result: R, err: SirenError| {
            res.total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            res.cpu_ms = cpu_t0.map_or(0.0, |c| c.elapsed_ms());
            let _ = catch_unwind(AssertUnwindSafe(|| on_result(res)));
            Err(err)
        };

        // Argument validation happens before acquiring the speaking slot.
        if req.job <= 0 || req.job > MAX_JOB_ID {
            return finalize_early(
                &mut res,
                on_result,
                SirenError::invalid_use("job id must be in 1..2^53"),
            );
        }
        if let Err(err) = self.validate_job_route(req.route) {
            return finalize_early(&mut res, on_result, err);
        }
        if let Err(err) = self.model_info.validate_speed(req.speed) {
            return finalize_early(&mut res, on_result, err);
        }
        let voice_id = req
            .voice
            .filter(|v| !v.is_empty())
            .unwrap_or(&self.model_info.default_voice);
        let voice = match self.model_info.find_voice(voice_id) {
            Some(v) => v.clone(),
            None => {
                return finalize_early(
                    &mut res,
                    on_result,
                    SirenError::invalid_use(format!("unknown voice: {voice_id}")),
                );
            }
        };

        // Acquire the speaking slot under state_mu.
        {
            let mut st = lock_unpoison(&self.control.state_mu);
            if st.hw_transitioning && !st.unloading {
                st.waiting_for_prepare.push(req.job);
                while st.hw_transitioning
                    && !st.unloading
                    && !st.cancelled_waiting_jobs.contains(&req.job)
                {
                    st = match self.control.state_cv.wait(st) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
                st.waiting_for_prepare.retain(|&j| j != req.job);
                if st.cancelled_waiting_jobs.remove(&req.job) {
                    drop(st);
                    return finalize_early(&mut res, on_result, SirenError::cancelled());
                }
            }
            if st.unloading {
                drop(st);
                return finalize_early(&mut res, on_result, SirenError::cancelled());
            }
            if st.speaking {
                drop(st);
                return finalize_early(
                    &mut res,
                    on_result,
                    SirenError::engine_busy("engine is already speaking"),
                );
            }
            if let Some(reason) = st.poisoned_reason.clone() {
                drop(st);
                return finalize_early(&mut res, on_result, SirenError::hardware_failed(reason));
            }
            st.speaking = true;
            st.current_job = req.job;
            st.cancel_requested = false;
            st.active_canceller = Some(Arc::new(Canceller::new()));
        }
        res.route = self.executing_route();

        // Guard ensures on_result runs and speaking is released on every exit path.
        struct SpeakExitGuard<'a, R: FnOnce(&SpeakResult)> {
            engine: &'a Engine,
            t0: Instant,
            cpu_t0: Option<ProcessCpuTime>,
            res: &'a mut SpeakResult,
            on_result: Option<R>,
            speak_end_done: bool,
        }

        impl<R: FnOnce(&SpeakResult)> Drop for SpeakExitGuard<'_, R> {
            fn drop(&mut self) {
                self.res.total_ms = self.t0.elapsed().as_secs_f64() * 1000.0;
                self.res.cpu_ms = self.cpu_t0.map_or(0.0, |c| c.elapsed_ms());
                if let Some(cb) = self.on_result.take() {
                    let res_ref = &*self.res;
                    let _ = catch_unwind(AssertUnwindSafe(|| cb(res_ref)));
                }

                // Reconcile pending yield/resume transitions before releasing `speaking`.
                // Skipped when unloading or poisoned, or when a parked primary will be
                // restored and yielded directly after dropping the temporary fallback.
                let mut need_clear_yield_idle = false;
                let skip_loop_yield = lock_unpoison(&self.engine.route_mu)
                    .parked_primary
                    .is_some();
                loop {
                    let action = {
                        let st = lock_unpoison(&self.engine.control.state_mu);
                        if st.unloading || st.poisoned_reason.is_some() {
                            None
                        } else if st.yield_requested && !st.hardware_yielded && !skip_loop_yield {
                            Some(true) // yield
                        } else if !st.yield_requested
                            && (st.hardware_yielded || st.yield_release_pending)
                        {
                            Some(false) // clear yielded flag without acquiring hardware
                        } else {
                            None
                        }
                    };
                    let Some(do_yield) = action else {
                        break;
                    };
                    if do_yield {
                        let released_route = self.engine.executing_route();
                        let res = self.engine.invoke_model_yield(None);
                        let (keep_looping, cleared_not_yielded) = self
                            .engine
                            .apply_speak_exit_yield_result(res, released_route, self.res.job);
                        if cleared_not_yielded {
                            need_clear_yield_idle = true;
                        }
                        if !keep_looping {
                            break;
                        }
                    } else {
                        // Do not call invoke_model_resume() while a speak is exiting:
                        // on_speak_end() releases any active lease, and re-acquiring VTCM
                        // here would waste time or poison/downgrade the route if busy.
                        // Instead, clear the model's latched yielded flag via the
                        // non-acquiring on_clear_yield_idle() hook after on_speak_end().
                        let mut st = lock_unpoison(&self.engine.control.state_mu);
                        st.hardware_yielded = false;
                        st.yield_release_pending = false;
                        need_clear_yield_idle = true;
                        self.engine.control.yield_cv.notify_all();
                        self.engine.control.state_cv.notify_all();
                    }
                }

                let has_parked_primary = lock_unpoison(&self.engine.route_mu)
                    .parked_primary
                    .is_some();
                let release_hw = {
                    let st = lock_unpoison(&self.engine.control.state_mu);
                    !st.unloading && st.poisoned_reason.is_none()
                };
                if release_hw && !self.speak_end_done {
                    self.engine.invoke_model_speak_end();
                }

                if has_parked_primary {
                    let (unloading, poisoned, yield_requested) = {
                        let st = lock_unpoison(&self.engine.control.state_mu);
                        (
                            st.unloading,
                            st.poisoned_reason.is_some(),
                            st.yield_requested,
                        )
                    };
                    if unloading || poisoned {
                        // shutdown() will retire both workers cleanly.
                    } else if yield_requested {
                        // Drop the idle fallback worker immediately and ensure the
                        // restored primary worker is yielded.
                        if self.engine.restore_parked_primary_and_drop_fallback() {
                            let released_route = self.engine.executing_route();
                            let res = self.engine.invoke_model_yield(None);
                            let (_, cleared_not_yielded) = self
                                .engine
                                .apply_speak_exit_yield_result(res, released_route, self.res.job);
                            if cleared_not_yielded {
                                let clear_ok = {
                                    let st = lock_unpoison(&self.engine.control.state_mu);
                                    !st.unloading
                                        && st.poisoned_reason.is_none()
                                        && !st.yield_requested
                                };
                                if clear_ok {
                                    self.engine.invoke_model_clear_yield_idle();
                                }
                            }
                        }
                    } else {
                        // Keep the warm secondary worker alive on its own existing thread:
                        // explicit GPU/CPU copies keep a 60 s idle timer; busy-fallback copies
                        // keep their 10 s idle timer.
                        let rt = lock_unpoison(&self.engine.route_mu);
                        if rt.parked_primary.is_some()
                            && let Some(ref w) = rt.worker
                        {
                            let timeout = if rt.secondary_is_explicit {
                                self.engine.explicit_route_idle_timeout()
                            } else {
                                self.engine.fallback_idle_timeout()
                            };
                            let preferred = self.engine.compute_preferred_route(&rt);
                            w.arm_idle_drop(
                                timeout,
                                Some((Arc::clone(&self.engine.active_route_code), preferred)),
                            );
                        }
                    }
                } else if need_clear_yield_idle {
                    let clear_ok = {
                        let st = lock_unpoison(&self.engine.control.state_mu);
                        !st.unloading && st.poisoned_reason.is_none() && !st.yield_requested
                    };
                    if clear_ok {
                        self.engine.invoke_model_clear_yield_idle();
                    }
                }

                let mut st = lock_unpoison(&self.engine.control.state_mu);
                st.speaking = false;
                st.current_job = 0;
                st.cancel_requested = false;
                st.active_canceller = None;
                self.engine.control.state_cv.notify_all();
                self.engine.control.yield_cv.notify_all();
                self.engine.control.idle_cv.notify_all();
                drop(st);

                // Reap any previously abandoned worker threads that have already exited so
                // long-lived engines never retain finished thread handles until shutdown.
                reap_finished_abandoned(&self.engine.abandoned_mu);
            }
        }

        let mut exit_guard = SpeakExitGuard {
            engine: self,
            t0,
            cpu_t0,
            res: &mut res,
            on_result: Some(on_result),
            speak_end_done: false,
        };

        self.speak_inner(
            req,
            &voice,
            t0,
            exit_guard.res,
            &mut exit_guard.speak_end_done,
            &mut on_audio,
        )
    }

    /// Applies the outcome of `invoke_model_yield` during `SpeakExitGuard::drop`.
    /// Returns `(keep_looping, cleared_not_yielded)`.
    fn apply_speak_exit_yield_result(
        &self,
        res: InvokeYieldResult,
        released_route: Route,
        job: i64,
    ) -> (bool, bool) {
        match res {
            InvokeYieldResult::Ok | InvokeYieldResult::NoWorker => {
                let (emit, cleared_not_yielded) = {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    if st.yield_requested && !st.unloading {
                        let was_yielded = st.hardware_yielded;
                        st.hardware_yielded = true;
                        st.yield_release_pending = false;
                        self.control.yield_cv.notify_all();
                        self.control.state_cv.notify_all();
                        (!was_yielded, false)
                    } else {
                        st.hardware_yielded = false;
                        st.yield_release_pending = false;
                        self.control.yield_cv.notify_all();
                        self.control.state_cv.notify_all();
                        (false, true)
                    }
                };
                if emit {
                    self.events.emit(HardwareEvent {
                        event_type: HardwareEventType::Yielded,
                        route: released_route,
                        reason: HardwareReason::AppRequest,
                        waited_ms: 0.0,
                        job,
                    });
                }
                (true, cleared_not_yielded)
            }
            InvokeYieldResult::PendingRelease => {
                let mut st = lock_unpoison(&self.control.state_mu);
                st.hardware_yielded = false;
                st.yield_release_pending = true;
                self.control.yield_cv.notify_all();
                self.control.state_cv.notify_all();
                (false, false)
            }
            InvokeYieldResult::Err(err) => {
                let has_untried = self.has_untried_routes();
                let mut st = lock_unpoison(&self.control.state_mu);
                st.hardware_yielded = false;
                st.yield_release_pending = true;
                if self.auto_mode && has_untried {
                    st.yield_timed_out = true;
                } else {
                    st.poisoned_reason = Some(format!("yield failed: {}", err.status.as_str()));
                }
                self.control.yield_cv.notify_all();
                self.control.state_cv.notify_all();
                (false, false)
            }
            InvokeYieldResult::TimedOut => {
                let has_untried = self.has_untried_routes();
                let mut st = lock_unpoison(&self.control.state_mu);
                st.yield_release_pending = false;
                if self.auto_mode && has_untried {
                    st.hardware_yielded = true;
                    st.yield_timed_out = true;
                } else {
                    st.hardware_yielded = false;
                    st.poisoned_reason = Some("yield timed out".to_string());
                }
                self.control.yield_cv.notify_all();
                self.control.state_cv.notify_all();
                (false, false)
            }
            InvokeYieldResult::Panicked | InvokeYieldResult::Exited => {
                self.retire_current_route(true, job, 0.0);
                let mut st = lock_unpoison(&self.control.state_mu);
                st.hardware_yielded = false;
                st.yield_release_pending = false;
                st.poisoned_reason = Some("yield panicked".to_string());
                self.control.yield_cv.notify_all();
                self.control.state_cv.notify_all();
                (false, false)
            }
        }
    }

    fn speak_inner<F>(
        &self,
        req: &SpeakRequest<'_>,
        voice: &Voice,
        t0: Instant,
        res: &mut SpeakResult,
        speak_end_done: &mut bool,
        on_audio: &mut F,
    ) -> SirenResult<()>
    where
        F: FnMut(&Chunk<'_>) -> i32,
    {
        let spans = split_sentences_for_language(req.text, &voice.language);
        if spans.is_empty() {
            res.text_done = 0;
            return Err(SirenError::input("no speakable text"));
        }

        let explicit_route = req.route != Route::Auto;

        // If the engine is already running on a warm fallback while the primary route
        // (NPU) is untried or parked, reflect that unless this is an explicit route job
        // or promotion succeeds below.
        if !explicit_route {
            let rt = lock_unpoison(&self.route_mu);
            if rt.on_fallback && rt.route != Route::Npu {
                res.fell_back = true;
                res.fallback_reason = HardwareReason::NpuBusy;
            }
        }

        let mut recorded_first_output = false;
        let sample_rate = self.model_info.sample_rate;

        for (seg_idx, span) in spans.iter().enumerate() {
            let sent = Sentence {
                text: span.slice(req.text).to_string(),
                text_start: span.start,
                text_end: span.end,
                segment: seg_idx as i32,
            };
            let next_sent = spans.get(seg_idx + 1).map(|next_span| Sentence {
                text: next_span.slice(req.text).to_string(),
                text_start: next_span.start,
                text_end: next_span.end,
                segment: (seg_idx + 1) as i32,
            });
            let next_next_text = spans
                .get(seg_idx + 2)
                .map(|nn_span| nn_span.slice(req.text).to_string());
            let has_next = next_sent.is_some();

            let mut seg0_started = false;
            if seg_idx == 0 {
                // Deferred idle resume: resume_hardware() never blocks, so clear any
                // latched yielded flag on the model before acquiring hardware here.
                let needs_idle_resume = {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    let flag = st.needs_idle_resume;
                    st.needs_idle_resume = false;
                    flag
                };
                if needs_idle_resume {
                    let has_parked = lock_unpoison(&self.route_mu).parked_primary.is_some();
                    if !has_parked {
                        self.invoke_model_clear_yield_idle();
                    }
                }
                #[cfg(any(test, feature = "test-family"))]
                {
                    let hook = lock_unpoison(&self.before_speak_gate_hook).clone();
                    if let Some(h) = hook {
                        h();
                    }
                }
                // Honor pending yield/cancel before lazily acquiring per-speak hardware resources.
                match self.yield_and_cancel_gate(req.job, res) {
                    GateOutcome::Continue => {}
                    GateOutcome::Cancelled => {
                        self.clear_active_speech_on_cancel(req.job);
                        return Err(SirenError::cancelled());
                    }
                    GateOutcome::RouteBusy { error } => {
                        match self.handle_route_busy(
                            error,
                            true,
                            true,
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            None,
                            res,
                            speak_end_done,
                        ) {
                            Ok(()) => seg0_started = true,
                            Err(err) => return Err(err),
                        }
                    }
                    GateOutcome::RouteFailed {
                        panicked,
                        timed_out,
                        error,
                    } => {
                        match self.handle_route_failure(
                            panicked,
                            timed_out,
                            error,
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            None,
                            res,
                        ) {
                            Ok(()) => seg0_started = true,
                            Err(err) => return Err(err),
                        }
                    }
                }
                let mut speak_start_done = false;
                if !seg0_started {
                    if explicit_route {
                        if self.auto_mode {
                            if self.reap_idle_dropped_fallback() {
                                res.route = self.executing_route();
                            }
                            if !self.try_reuse_explicit_worker(req.route, false) {
                                self.load_secondary_route(req.route, req.job, true, false, res)?;
                            } else {
                                res.route = self.executing_route();
                            }
                        }
                    } else {
                        speak_start_done =
                            self.try_promote_or_recheck_primary(req.job, res, false)?;
                    }
                }
                if !seg0_started && !speak_start_done {
                    let wait_t0 = Instant::now();
                    let (speak_start_res, waited_flag) =
                        self.invoke_model_speak_start(req.job, true);
                    match speak_start_res {
                        InvokeResumeResult::Ok | InvokeResumeResult::NoWorker => {
                            if waited_flag.load(Ordering::Acquire) {
                                res.hardware_wait_ms += wait_t0.elapsed().as_secs_f64() * 1000.0;
                            }
                        }
                        InvokeResumeResult::Err(error) => {
                            if waited_flag.load(Ordering::Acquire)
                                || error.status == SirenStatus::NpuBusy
                            {
                                res.hardware_wait_ms += wait_t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                return Err(SirenError::cancelled());
                            }
                            let dispatch = if error.status == SirenStatus::NpuBusy {
                                self.handle_route_busy(
                                    error,
                                    false,
                                    true,
                                    explicit_route,
                                    &sent,
                                    voice,
                                    req.speed,
                                    req.job,
                                    req.pronunciation_rules,
                                    None,
                                    res,
                                    speak_end_done,
                                )
                            } else {
                                self.handle_route_failure(
                                    false,
                                    false,
                                    error,
                                    explicit_route,
                                    &sent,
                                    voice,
                                    req.speed,
                                    req.job,
                                    req.pronunciation_rules,
                                    None,
                                    res,
                                )
                            };
                            match dispatch {
                                Ok(()) => seg0_started = true,
                                Err(err) => return Err(err),
                            }
                        }
                        InvokeResumeResult::TimedOut => {
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                return Err(SirenError::cancelled());
                            }
                            match self.handle_route_failure(
                                false,
                                true,
                                SirenError::timeout("route on_speak_start timed out"),
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                None,
                                res,
                            ) {
                                Ok(()) => seg0_started = true,
                                Err(err) => return Err(err),
                            }
                        }
                        InvokeResumeResult::Panicked | InvokeResumeResult::Exited => {
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                return Err(SirenError::cancelled());
                            }
                            self.retire_current_route(true, req.job, res.hardware_wait_ms);
                            match self.handle_route_failure(
                                true,
                                false,
                                SirenError::internal("route on_speak_start panicked"),
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                None,
                                res,
                            ) {
                                Ok(()) => seg0_started = true,
                                Err(err) => return Err(err),
                            }
                        }
                    }
                }
            }

            // Draft 13 Section 6 Rule 7: while on a temporary busy fallback with an
            // already-loaded primary copy parked (Case A, switches almost for free),
            // re-probe NPU at sentence boundaries at most once per `mid_speak_promote_interval`.
            // Case B (NPU was busy at load and never loaded yet) skips mid-speak cold loading;
            // the next speak() promotes instead. Skipped for explicit GPU/CPU jobs (Draft 9).
            if seg_idx > 0 && self.auto_mode && !explicit_route {
                let interval = self.mid_speak_promote_interval();
                let should_probe = {
                    let rt = lock_unpoison(&self.route_mu);
                    let on_temp_fb = rt.on_fallback && rt.parked_primary.is_some();
                    on_temp_fb
                        && rt
                            .last_npu_try
                            .is_none_or(|last| last.elapsed() >= interval)
                };
                if should_probe {
                    let route_before = self.executing_route();
                    let prepared = self.try_promote_or_recheck_primary(req.job, res, true)?;
                    if !prepared && self.executing_route() != route_before {
                        // Dead-fallback restore put the parked primary back without calling
                        // `on_speak_start` yet; acquire its lease now.
                        let wait_t0 = Instant::now();
                        let (speak_start_res, waited_flag) =
                            self.invoke_model_speak_start(req.job, false);
                        match speak_start_res {
                            InvokeResumeResult::Ok | InvokeResumeResult::NoWorker => {
                                if waited_flag.load(Ordering::Acquire) {
                                    res.hardware_wait_ms +=
                                        wait_t0.elapsed().as_secs_f64() * 1000.0;
                                }
                            }
                            InvokeResumeResult::Err(error) => {
                                if waited_flag.load(Ordering::Acquire)
                                    || error.status == SirenStatus::NpuBusy
                                {
                                    res.hardware_wait_ms +=
                                        wait_t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                    return Err(SirenError::cancelled());
                                }
                                let dispatch = if error.status == SirenStatus::NpuBusy {
                                    self.handle_route_busy(
                                        error,
                                        false,
                                        true,
                                        false,
                                        &sent,
                                        voice,
                                        req.speed,
                                        req.job,
                                        req.pronunciation_rules,
                                        None,
                                        res,
                                        speak_end_done,
                                    )
                                } else {
                                    self.handle_route_failure(
                                        false,
                                        false,
                                        error,
                                        false,
                                        &sent,
                                        voice,
                                        req.speed,
                                        req.job,
                                        req.pronunciation_rules,
                                        None,
                                        res,
                                    )
                                };
                                match dispatch {
                                    Ok(()) => seg0_started = true,
                                    Err(err) => return Err(err),
                                }
                            }
                            InvokeResumeResult::TimedOut => {
                                if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                    return Err(SirenError::cancelled());
                                }
                                match self.handle_route_failure(
                                    false,
                                    true,
                                    SirenError::timeout("route on_speak_start timed out"),
                                    false,
                                    &sent,
                                    voice,
                                    req.speed,
                                    req.job,
                                    req.pronunciation_rules,
                                    None,
                                    res,
                                ) {
                                    Ok(()) => seg0_started = true,
                                    Err(err) => return Err(err),
                                }
                            }
                            InvokeResumeResult::Panicked | InvokeResumeResult::Exited => {
                                if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                    return Err(SirenError::cancelled());
                                }
                                self.retire_current_route(true, req.job, res.hardware_wait_ms);
                                match self.handle_route_failure(
                                    true,
                                    false,
                                    SirenError::internal("route on_speak_start panicked"),
                                    false,
                                    &sent,
                                    voice,
                                    req.speed,
                                    req.job,
                                    req.pronunciation_rules,
                                    None,
                                    res,
                                ) {
                                    Ok(()) => seg0_started = true,
                                    Err(err) => return Err(err),
                                }
                            }
                        }
                    }
                }
            }

            if !seg0_started
                && let Err(err) = self.start_sentence_with_fallback(
                    &sent,
                    next_sent.as_ref(),
                    next_next_text.as_deref(),
                    voice,
                    req.speed,
                    req.job,
                    req.pronunciation_rules,
                    explicit_route,
                    res,
                    speak_end_done,
                )
            {
                return Err(err);
            }

            let mut last_good_progress: Option<Progress> = None;
            let mut sent_samples: i64 = 0;
            let mut segment_sanity = SegmentSanityTracker::new(sample_rate);
            let mut sanity_route = self.executing_route();

            loop {
                match self.yield_and_cancel_gate(req.job, res) {
                    GateOutcome::Continue => {}
                    GateOutcome::Cancelled => {
                        self.clear_active_speech_on_cancel(req.job);
                        return Err(SirenError::cancelled());
                    }
                    GateOutcome::RouteBusy { error } => {
                        match self.handle_route_busy(
                            error,
                            true,
                            false,
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                            speak_end_done,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                    GateOutcome::RouteFailed {
                        panicked,
                        timed_out,
                        error,
                    } => {
                        match self.handle_route_failure(
                            panicked,
                            timed_out,
                            error,
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                }

                match self.call_on_active_worker(WorkerCmd::Next, req.job, res.hardware_wait_ms) {
                    WorkerCallResult::NoWorker => {
                        return Err(SirenError::hardware_failed("no active route worker"));
                    }
                    WorkerCallResult::TimedOut => {
                        if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                            let failed_route = self.executing_route();
                            if !self.auto_mode || !self.has_untried_routes() {
                                let mut st = lock_unpoison(&self.control.state_mu);
                                st.poisoned_reason = Some(format!(
                                    "route {failed_route} abandoned after cancel timeout"
                                ));
                            }
                            return Err(SirenError::cancelled());
                        }
                        match self.handle_route_failure(
                            false,
                            true,
                            SirenError::timeout("step timed out"),
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                    WorkerCallResult::Exited => {
                        match self.handle_route_failure(
                            true,
                            false,
                            SirenError::internal("route worker exited"),
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                    WorkerCallResult::Resp(WorkerResp::Panicked(msg)) => {
                        match self.handle_route_failure(
                            true,
                            false,
                            SirenError::internal(msg),
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                    WorkerCallResult::Resp(WorkerResp::Err(error)) => {
                        if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                            self.clear_active_speech_on_cancel(req.job);
                            return Err(SirenError::cancelled());
                        }
                        let dispatch = if error.status == SirenStatus::NpuBusy {
                            self.handle_route_busy(
                                error,
                                false,
                                false,
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                last_good_progress.as_ref(),
                                res,
                                speak_end_done,
                            )
                        } else {
                            self.handle_route_failure(
                                false,
                                false,
                                error,
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                last_good_progress.as_ref(),
                                res,
                            )
                        };
                        match dispatch {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                    WorkerCallResult::Resp(WorkerResp::Step {
                        step,
                        samples,
                        progress,
                    }) => {
                        // Never deliver audio after cancel; keep the healthy route alive.
                        if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                            self.clear_active_speech_on_cancel(req.job);
                            return Err(SirenError::cancelled());
                        }

                        if matches!(progress, Some(Err(()))) {
                            match self.handle_route_failure(
                                true,
                                false,
                                SirenError::internal("progress panicked"),
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                last_good_progress.as_ref(),
                                res,
                            ) {
                                Ok(()) => continue,
                                Err(err) => return Err(err),
                            }
                        }

                        let is_done = step.kind == StepKind::Done;
                        let should_emit = !samples.is_empty() || (is_done && sent_samples > 0);

                        let exec_route = self.executing_route();
                        if exec_route != sanity_route {
                            segment_sanity = SegmentSanityTracker::new(sample_rate);
                            sanity_route = exec_route;
                        }
                        if should_emit
                            && exec_route != Route::Cpu
                            && let Err(reason) = segment_sanity.check_chunk(&samples, is_done)
                        {
                            let err = SirenError::hardware_failed(format!(
                                "non-cpu audio failed sanity check: {reason}"
                            ));
                            match self.handle_route_failure(
                                false,
                                false,
                                err,
                                explicit_route,
                                &sent,
                                voice,
                                req.speed,
                                req.job,
                                req.pronunciation_rules,
                                last_good_progress.as_ref(),
                                res,
                            ) {
                                Ok(()) => {
                                    segment_sanity = SegmentSanityTracker::new(sample_rate);
                                    continue;
                                }
                                Err(err) => return Err(err),
                            }
                        }

                        res.unknown_symbols =
                            res.unknown_symbols.saturating_add(step.unknown_symbols);

                        if should_emit {
                            let first_output_ms = if !recorded_first_output && !samples.is_empty() {
                                Some(t0.elapsed().as_secs_f64() * 1000.0)
                            } else {
                                None
                            };
                            let chunk = Chunk {
                                samples: &samples,
                                sample_rate,
                                text_start: sent.text_start,
                                text_end: sent.text_end,
                                segment: sent.segment,
                                segment_end: is_done,
                            };
                            {
                                let st = lock_unpoison(&self.control.state_mu);
                                if cancel_applies(&st, req.job) {
                                    drop(st);
                                    self.clear_active_speech_on_cancel(req.job);
                                    return Err(SirenError::cancelled());
                                }
                            }
                            if let Some(ms) = first_output_ms {
                                res.first_output_ms = ms;
                                recorded_first_output = true;
                            }
                            struct AudioCbGuard<'a> {
                                control: &'a Arc<Control>,
                            }
                            impl Drop for AudioCbGuard<'_> {
                                fn drop(&mut self) {
                                    let mut st = lock_unpoison(&self.control.state_mu);
                                    st.in_audio_callback_thread = None;
                                }
                            }
                            let cb_res = {
                                {
                                    let mut st = lock_unpoison(&self.control.state_mu);
                                    st.in_audio_callback_thread = Some(thread::current().id());
                                }
                                let _cb_guard = AudioCbGuard {
                                    control: &self.control,
                                };
                                catch_unwind(AssertUnwindSafe(|| on_audio(&chunk)))
                            };
                            let cb_rc = match cb_res {
                                Ok(rc) => rc,
                                Err(_) => {
                                    log_warn("audio callback panicked");
                                    {
                                        let mut st = lock_unpoison(&self.control.state_mu);
                                        st.cancel_requested = true;
                                        if let Some(c) = st.active_canceller.as_ref() {
                                            c.cancel(req.job);
                                        }
                                        self.control.state_cv.notify_all();
                                        self.control.yield_cv.notify_all();
                                    }
                                    self.clear_active_speech_on_cancel(req.job);
                                    return Err(SirenError::internal("audio callback panicked"));
                                }
                            };
                            sent_samples = sent_samples.saturating_add(samples.len() as i64);
                            res.samples = res.samples.saturating_add(samples.len() as i64);
                            // Draft 6: 1 (non-zero) = continue, 0 = normal stop with stopped = true.
                            if cb_rc == 0 {
                                res.stopped = true;
                                {
                                    let st = lock_unpoison(&self.control.state_mu);
                                    if let Some(c) = st.active_canceller.as_ref() {
                                        c.cancel(req.job);
                                    }
                                    self.control.state_cv.notify_all();
                                    self.control.yield_cv.notify_all();
                                }
                                self.clear_active_speech_on_cancel(req.job);
                                return Ok(());
                            }
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                                self.clear_active_speech_on_cancel(req.job);
                                return Err(SirenError::cancelled());
                            }
                        } else if cancel_applies(&lock_unpoison(&self.control.state_mu), req.job) {
                            self.clear_active_speech_on_cancel(req.job);
                            return Err(SirenError::cancelled());
                        }

                        if is_done {
                            if sent_samples > 0 {
                                res.text_done = sent.text_end;
                            }
                            self.clear_active_speech_after_done(has_next, req.job)?;
                            break;
                        }

                        if let Some(Ok(prog)) = progress {
                            last_good_progress = Some(prog);
                        }
                    }
                    WorkerCallResult::Resp(_) => {
                        match self.handle_route_failure(
                            true,
                            false,
                            SirenError::internal("unexpected step worker response"),
                            explicit_route,
                            &sent,
                            voice,
                            req.speed,
                            req.job,
                            req.pronunciation_rules,
                            last_good_progress.as_ref(),
                            res,
                        ) {
                            Ok(()) => continue,
                            Err(err) => return Err(err),
                        }
                    }
                }
            }
        }

        if res.samples == 0 {
            res.text_done = 0;
            Err(SirenError::input("no speakable audio generated"))
        } else {
            res.text_done = spans.last().map_or(0, |s| s.end);
            Ok(())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn start_sentence_with_fallback(
        &self,
        sent: &Sentence,
        next_sent: Option<&Sentence>,
        next_next_text: Option<&str>,
        voice: &Voice,
        speed: f32,
        job: i64,
        pronunciation_rules: bool,
        explicit_route: bool,
        res: &mut SpeakResult,
        speak_end_done: &mut bool,
    ) -> SirenResult<()> {
        match self.yield_and_cancel_gate(job, res) {
            GateOutcome::Continue => {}
            GateOutcome::Cancelled => {
                self.clear_active_speech_on_cancel(job);
                return Err(SirenError::cancelled());
            }
            GateOutcome::RouteBusy { error } => {
                return self.handle_route_busy(
                    error,
                    true,
                    false,
                    explicit_route,
                    sent,
                    voice,
                    speed,
                    job,
                    pronunciation_rules,
                    None,
                    res,
                    speak_end_done,
                );
            }
            GateOutcome::RouteFailed {
                panicked,
                timed_out,
                error,
            } => {
                return self.handle_route_failure(
                    panicked,
                    timed_out,
                    error,
                    explicit_route,
                    sent,
                    voice,
                    speed,
                    job,
                    pronunciation_rules,
                    None,
                    res,
                );
            }
        }

        let cancel_signal = {
            let st = lock_unpoison(&self.control.state_mu);
            st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
        };
        match self.call_on_active_worker(
            WorkerCmd::Start {
                sentence: sent.clone(),
                next_sentence: next_sent.cloned(),
                next_next_text: next_next_text.map(ToOwned::to_owned),
                voice: voice.clone(),
                speed,
                pronunciation_rules,
                cancel_signal,
            },
            job,
            res.hardware_wait_ms,
        ) {
            WorkerCallResult::NoWorker => {
                if self.auto_mode {
                    self.handle_route_failure(
                        false,
                        false,
                        SirenError::hardware_failed("previous route retired"),
                        explicit_route,
                        sent,
                        voice,
                        speed,
                        job,
                        pronunciation_rules,
                        None,
                        res,
                    )
                } else {
                    Err(SirenError::hardware_failed("no active route worker"))
                }
            }
            WorkerCallResult::Resp(WorkerResp::Started) => {
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    self.clear_active_speech_on_cancel(job);
                    return Err(SirenError::cancelled());
                }
                Ok(())
            }
            WorkerCallResult::Resp(WorkerResp::Err(error)) => {
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    return Err(SirenError::cancelled());
                }
                if error.status == SirenStatus::NpuBusy {
                    return self.handle_route_busy(
                        error,
                        false,
                        false,
                        explicit_route,
                        sent,
                        voice,
                        speed,
                        job,
                        pronunciation_rules,
                        None,
                        res,
                        speak_end_done,
                    );
                }
                self.handle_route_failure(
                    false,
                    false,
                    error,
                    explicit_route,
                    sent,
                    voice,
                    speed,
                    job,
                    pronunciation_rules,
                    None,
                    res,
                )
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(msg)) => self.handle_route_failure(
                true,
                false,
                SirenError::internal(msg),
                explicit_route,
                sent,
                voice,
                speed,
                job,
                pronunciation_rules,
                None,
                res,
            ),
            WorkerCallResult::Resp(_) => self.handle_route_failure(
                true,
                false,
                SirenError::internal("unexpected start worker response"),
                explicit_route,
                sent,
                voice,
                speed,
                job,
                pronunciation_rules,
                None,
                res,
            ),
            WorkerCallResult::TimedOut => {
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    let failed_route = self.executing_route();
                    if !self.auto_mode || !self.has_untried_routes() {
                        let mut st = lock_unpoison(&self.control.state_mu);
                        st.poisoned_reason = Some(format!(
                            "route {failed_route} abandoned after cancel timeout"
                        ));
                    }
                    return Err(SirenError::cancelled());
                }
                self.handle_route_failure(
                    false,
                    true,
                    SirenError::timeout("start timed out"),
                    explicit_route,
                    sent,
                    voice,
                    speed,
                    job,
                    pronunciation_rules,
                    None,
                    res,
                )
            }
            WorkerCallResult::Exited => self.handle_route_failure(
                true,
                false,
                SirenError::internal("route worker exited"),
                explicit_route,
                sent,
                voice,
                speed,
                job,
                pronunciation_rules,
                None,
                res,
            ),
        }
    }

    fn yield_and_cancel_gate(&self, job: i64, res: &mut SpeakResult) -> GateOutcome {
        loop {
            enum Pending {
                None,
                Cancelled,
                NeedYield,
                WaitForResume,
                NeedResume,
            }

            let pending = {
                let st = lock_unpoison(&self.control.state_mu);
                if cancel_applies(&st, job) {
                    Pending::Cancelled
                } else if st.yield_requested && !st.hardware_yielded {
                    Pending::NeedYield
                } else if st.hardware_yielded && st.yield_requested {
                    Pending::WaitForResume
                } else if !st.yield_requested && (st.hardware_yielded || st.yield_release_pending) {
                    Pending::NeedResume
                } else {
                    Pending::None
                }
            };

            match pending {
                Pending::None => return GateOutcome::Continue,
                Pending::Cancelled => return GateOutcome::Cancelled,
                Pending::NeedYield => {
                    let released_route = self.executing_route();
                    match self.invoke_model_yield(None) {
                        InvokeYieldResult::Ok | InvokeYieldResult::NoWorker => {
                            let emit = {
                                let mut st = lock_unpoison(&self.control.state_mu);
                                if st.yield_requested && !st.unloading {
                                    let was_yielded = st.hardware_yielded;
                                    st.hardware_yielded = true;
                                    st.yield_release_pending = false;
                                    self.control.yield_cv.notify_all();
                                    self.control.state_cv.notify_all();
                                    !was_yielded
                                } else {
                                    st.hardware_yielded = false;
                                    st.yield_release_pending = true;
                                    self.control.yield_cv.notify_all();
                                    self.control.state_cv.notify_all();
                                    false
                                }
                            };
                            if emit {
                                self.events.emit(HardwareEvent {
                                    event_type: HardwareEventType::Yielded,
                                    route: released_route,
                                    reason: HardwareReason::AppRequest,
                                    waited_ms: 0.0,
                                    job,
                                });
                            }
                        }
                        InvokeYieldResult::PendingRelease => {
                            return GateOutcome::RouteFailed {
                                panicked: false,
                                timed_out: true,
                                error: SirenError::timeout("route on_yield release still pending"),
                            };
                        }
                        InvokeYieldResult::Err(error) => {
                            return GateOutcome::RouteFailed {
                                panicked: false,
                                timed_out: false,
                                error,
                            };
                        }
                        InvokeYieldResult::TimedOut => {
                            return GateOutcome::RouteFailed {
                                panicked: false,
                                timed_out: true,
                                error: SirenError::timeout("route on_yield timed out"),
                            };
                        }
                        InvokeYieldResult::Panicked | InvokeYieldResult::Exited => {
                            self.retire_current_route(true, job, res.hardware_wait_ms);
                            return GateOutcome::RouteFailed {
                                panicked: true,
                                timed_out: false,
                                error: SirenError::internal("route yield panicked"),
                            };
                        }
                    }
                }
                Pending::WaitForResume => {
                    let st = lock_unpoison(&self.control.state_mu);
                    let _st = match self.control.state_cv.wait_while(st, |s| {
                        s.yield_requested && s.hardware_yielded && !cancel_applies(s, job)
                    }) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
                Pending::NeedResume => {
                    let wait_t0 = Instant::now();
                    let (resume_res, waited_flag) = self.invoke_model_resume(Some(job));
                    match resume_res {
                        InvokeResumeResult::Ok | InvokeResumeResult::NoWorker => {
                            if waited_flag.load(Ordering::Acquire) {
                                res.hardware_wait_ms += wait_t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            let mut st = lock_unpoison(&self.control.state_mu);
                            st.hardware_yielded = false;
                            st.yield_release_pending = false;
                            self.control.yield_cv.notify_all();
                            self.control.state_cv.notify_all();
                        }
                        InvokeResumeResult::Err(error) => {
                            if waited_flag.load(Ordering::Acquire)
                                || error.status == SirenStatus::NpuBusy
                            {
                                res.hardware_wait_ms += wait_t0.elapsed().as_secs_f64() * 1000.0;
                            }
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                                return GateOutcome::Cancelled;
                            }
                            if error.status == SirenStatus::NpuBusy {
                                // Leave yield_requested = false so SpeakExitGuard clears the
                                // latched yielded flag without touching VTCM and a plain
                                // retry of speak() re-attempts acquisition cleanly.
                                return GateOutcome::RouteBusy { error };
                            }
                            if !self.auto_mode {
                                // Keep yield_requested aligned with hardware_yielded so a retry
                                // does not leave inconsistent state on a forced route.
                                let mut st = lock_unpoison(&self.control.state_mu);
                                st.yield_requested = true;
                            }
                            return GateOutcome::RouteFailed {
                                panicked: false,
                                timed_out: false,
                                error,
                            };
                        }
                        InvokeResumeResult::TimedOut => {
                            let cancelled =
                                cancel_applies(&lock_unpoison(&self.control.state_mu), job);
                            let mut st = lock_unpoison(&self.control.state_mu);
                            st.hardware_yielded = false;
                            st.yield_release_pending = false;
                            self.control.yield_cv.notify_all();
                            self.control.state_cv.notify_all();
                            if cancelled {
                                return GateOutcome::Cancelled;
                            }
                            return GateOutcome::RouteFailed {
                                panicked: false,
                                timed_out: true,
                                error: SirenError::timeout("route on_resume timed out"),
                            };
                        }
                        InvokeResumeResult::Panicked | InvokeResumeResult::Exited => {
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                                return GateOutcome::Cancelled;
                            }
                            self.retire_current_route(true, job, res.hardware_wait_ms);
                            let mut st = lock_unpoison(&self.control.state_mu);
                            st.hardware_yielded = false;
                            st.yield_release_pending = false;
                            self.control.yield_cv.notify_all();
                            self.control.state_cv.notify_all();
                            return GateOutcome::RouteFailed {
                                panicked: true,
                                timed_out: false,
                                error: SirenError::internal("route resume panicked"),
                            };
                        }
                    }
                }
            }
        }
    }

    fn call_on_active_worker(&self, cmd: WorkerCmd, job: i64, waited_ms: f64) -> WorkerCallResult {
        let worker = {
            let mut rt = lock_unpoison(&self.route_mu);
            rt.worker.take()
        };
        let Some(worker) = worker else {
            return WorkerCallResult::NoWorker;
        };
        let timeout = effective_timeout(
            worker.model_timeout(),
            worker.route(),
            self.config.npu_call_timeout,
        );
        match worker.exec(cmd, timeout, &self.abandoned_mu) {
            ExecOutcome::Done(w, resp) => {
                let mut rt = lock_unpoison(&self.route_mu);
                rt.worker = Some(w);
                WorkerCallResult::Resp(resp)
            }
            ExecOutcome::TimedOut => {
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let r = rt.route;
                    self.mark_route_failed(&mut rt, r, job, waited_ms)
                };
                if let Some(ev) = dropped_ev {
                    self.events.emit(ev);
                }
                WorkerCallResult::TimedOut
            }
            ExecOutcome::Exited => {
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let r = rt.route;
                    self.mark_route_failed(&mut rt, r, job, waited_ms)
                };
                if let Some(ev) = dropped_ev {
                    self.events.emit(ev);
                }
                WorkerCallResult::Exited
            }
        }
    }

    fn clear_active_speech_on_cancel(&self, job: i64) {
        match self.call_on_active_worker(WorkerCmd::ClearSpeech, job, 0.0) {
            WorkerCallResult::Resp(WorkerResp::SpeechCleared) | WorkerCallResult::NoWorker => {}
            WorkerCallResult::TimedOut => {
                let failed_route = self.executing_route();
                if !self.auto_mode || !self.has_untried_routes() {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason = Some(format!(
                        "route {failed_route} abandoned after clear_speech timeout"
                    ));
                }
            }
            WorkerCallResult::Exited | WorkerCallResult::Resp(_) => {
                let failed_route = self.executing_route();
                self.retire_current_route(true, job, 0.0);
                if !self.auto_mode || !self.has_untried_routes() {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason =
                        Some(format!("route {failed_route} failed during clear_speech"));
                }
            }
        }
    }

    fn clear_active_speech_after_done(&self, keep_lookahead: bool, job: i64) -> SirenResult<()> {
        let cmd = if keep_lookahead {
            WorkerCmd::ClearSpeechKeepLookahead
        } else {
            WorkerCmd::ClearSpeech
        };
        match self.call_on_active_worker(cmd, job, 0.0) {
            WorkerCallResult::Resp(WorkerResp::SpeechCleared) | WorkerCallResult::NoWorker => {
                Ok(())
            }
            WorkerCallResult::TimedOut => {
                let failed_route = self.executing_route();
                log_warn(&format!("route={failed_route} clear_speech timed out"));
                if self.auto_mode && self.has_untried_routes() {
                    Ok(())
                } else {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason =
                        Some(format!("route {failed_route} clear_speech timed out"));
                    Err(SirenError::timeout(format!(
                        "route {failed_route} clear_speech timed out"
                    )))
                }
            }
            WorkerCallResult::Exited | WorkerCallResult::Resp(_) => {
                let failed_route = self.executing_route();
                self.retire_current_route(true, job, 0.0);
                if self.auto_mode && self.has_untried_routes() {
                    Ok(())
                } else {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason = Some(format!("route {failed_route} clear_speech failed"));
                    Err(SirenError::hardware_failed(format!(
                        "route {failed_route} clear_speech failed"
                    )))
                }
            }
        }
    }

    fn clear_active_speech_on_forced_err(&self, error: SirenError, job: i64) -> SirenResult<()> {
        match self.call_on_active_worker(WorkerCmd::ClearSpeech, job, 0.0) {
            WorkerCallResult::Resp(WorkerResp::SpeechCleared) | WorkerCallResult::NoWorker => {
                Err(error)
            }
            WorkerCallResult::TimedOut => {
                let failed_route = self.executing_route();
                let mut st = lock_unpoison(&self.control.state_mu);
                st.poisoned_reason = Some(format!("route {failed_route} clear_speech timed out"));
                Err(SirenError::timeout(format!(
                    "route {failed_route} clear_speech timed out"
                )))
            }
            WorkerCallResult::Exited | WorkerCallResult::Resp(_) => {
                let failed_route = self.executing_route();
                self.retire_current_route(true, job, 0.0);
                let mut st = lock_unpoison(&self.control.state_mu);
                st.poisoned_reason = Some(format!("route {failed_route} clear_speech failed"));
                Err(SirenError::hardware_failed(format!(
                    "route {failed_route} clear_speech failed"
                )))
            }
        }
    }

    fn invoke_model_yield(&self, max_wait: Option<Duration>) -> InvokeYieldResult {
        match self.call_on_active_worker(WorkerCmd::Yield { max_wait }, 0, 0.0) {
            WorkerCallResult::Resp(WorkerResp::Yielded) => InvokeYieldResult::Ok,
            WorkerCallResult::NoWorker => InvokeYieldResult::NoWorker,
            WorkerCallResult::Resp(WorkerResp::Err(err)) => {
                if err.status == SirenStatus::Timeout {
                    if max_wait.is_some() {
                        log_warn("route on_yield release still pending");
                        InvokeYieldResult::PendingRelease
                    } else {
                        log_warn("route on_yield timed out");
                        InvokeYieldResult::TimedOut
                    }
                } else {
                    log_warn(&format!(
                        "route on_yield failed status={}",
                        err.status.as_str()
                    ));
                    InvokeYieldResult::Err(err)
                }
            }
            WorkerCallResult::TimedOut => {
                log_warn("route on_yield timed out");
                InvokeYieldResult::TimedOut
            }
            WorkerCallResult::Exited => {
                log_warn("route worker exited during on_yield");
                InvokeYieldResult::Exited
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(_)) | WorkerCallResult::Resp(_) => {
                log_warn("route on_yield panicked");
                InvokeYieldResult::Panicked
            }
        }
    }

    fn invoke_model_resume(&self, job: Option<i64>) -> (InvokeResumeResult, Arc<AtomicBool>) {
        let cancel_signal = job.and_then(|j| {
            let st = lock_unpoison(&self.control.state_mu);
            st.active_canceller.as_ref().map(|c| (Arc::clone(c), j))
        });
        let is_npu = self.executing_route() == Route::Npu;
        if is_npu {
            lock_unpoison(&self.route_mu).last_npu_try = Some(Instant::now());
        }
        let (waiting_hook, waited_flag) = match job {
            Some(j) if is_npu => {
                let (h, f) = self.make_waiting_hook(j);
                (Some(h), f)
            }
            _ => (None, Arc::new(AtomicBool::new(false))),
        };
        let res = match self.call_on_active_worker(
            WorkerCmd::ResumeHardware {
                cancel_signal,
                waiting_hook,
            },
            job.unwrap_or(0),
            0.0,
        ) {
            WorkerCallResult::Resp(WorkerResp::HardwareResumed) => InvokeResumeResult::Ok,
            WorkerCallResult::NoWorker => InvokeResumeResult::NoWorker,
            WorkerCallResult::Resp(WorkerResp::Err(err)) => InvokeResumeResult::Err(err),
            WorkerCallResult::TimedOut => {
                log_warn("route on_resume timed out");
                InvokeResumeResult::TimedOut
            }
            WorkerCallResult::Exited => {
                log_warn("route worker exited during on_resume");
                InvokeResumeResult::Exited
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(_)) | WorkerCallResult::Resp(_) => {
                log_warn("route on_resume panicked");
                InvokeResumeResult::Panicked
            }
        };
        (res, waited_flag)
    }

    fn invoke_model_speak_start(
        &self,
        job: i64,
        allow_rule8_increment: bool,
    ) -> (InvokeResumeResult, Arc<AtomicBool>) {
        let cancel_signal = {
            let st = lock_unpoison(&self.control.state_mu);
            st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
        };
        let is_npu = self.executing_route() == Route::Npu;
        if is_npu {
            lock_unpoison(&self.route_mu).last_npu_try = Some(Instant::now());
        }
        let (waiting_hook, waited_flag) = if is_npu {
            let (h, f) = self.make_waiting_hook(job);
            (Some(h), f)
        } else {
            (None, Arc::new(AtomicBool::new(false)))
        };
        let res = match self.call_on_active_worker(
            WorkerCmd::PrepareSpeak {
                cancel_signal,
                waiting_hook,
                max_wait: None,
                allow_rule8_increment,
            },
            job,
            0.0,
        ) {
            WorkerCallResult::Resp(WorkerResp::SpeakPrepared) => InvokeResumeResult::Ok,
            WorkerCallResult::NoWorker => InvokeResumeResult::NoWorker,
            WorkerCallResult::Resp(WorkerResp::Err(err)) => InvokeResumeResult::Err(err),
            WorkerCallResult::TimedOut => {
                log_warn("route on_speak_start timed out");
                InvokeResumeResult::TimedOut
            }
            WorkerCallResult::Exited => {
                log_warn("route worker exited during on_speak_start");
                InvokeResumeResult::Exited
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(_)) | WorkerCallResult::Resp(_) => {
                log_warn("route on_speak_start panicked");
                InvokeResumeResult::Panicked
            }
        };
        (res, waited_flag)
    }

    fn invoke_model_clear_yield_idle(&self) {
        match self.call_on_active_worker(WorkerCmd::ClearYieldIdle, 0, 0.0) {
            WorkerCallResult::Resp(WorkerResp::YieldCleared) | WorkerCallResult::NoWorker => {}
            WorkerCallResult::TimedOut => {
                log_warn("route on_clear_yield_idle timed out");
            }
            WorkerCallResult::Exited => {
                log_warn("route worker exited during on_clear_yield_idle");
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(_)) | WorkerCallResult::Resp(_) => {
                log_warn("route on_clear_yield_idle panicked");
                self.retire_current_route(true, 0, 0.0);
            }
        }
    }

    fn invoke_model_speak_end(&self) {
        match self.call_on_active_worker(WorkerCmd::FinishSpeak, 0, 0.0) {
            WorkerCallResult::Resp(WorkerResp::SpeakFinished) | WorkerCallResult::NoWorker => {}
            WorkerCallResult::TimedOut => {
                log_warn("route on_speak_end timed out");
            }
            WorkerCallResult::Exited => {
                log_warn("route worker exited during on_speak_end");
            }
            WorkerCallResult::Resp(WorkerResp::Panicked(_)) | WorkerCallResult::Resp(_) => {
                log_warn("route on_speak_end panicked");
                self.retire_current_route(true, 0, 0.0);
            }
        }
    }

    fn fallback_idle_timeout(&self) -> Duration {
        Duration::from_nanos(self.fallback_idle_timeout_ns.load(Ordering::Acquire))
    }

    fn explicit_route_idle_timeout(&self) -> Duration {
        Duration::from_nanos(self.explicit_route_idle_timeout_ns.load(Ordering::Acquire))
    }

    fn mid_speak_promote_interval(&self) -> Duration {
        Duration::from_nanos(self.mid_speak_promote_interval_ns.load(Ordering::Acquire))
    }

    /// Reuses an already-live worker on `requested_route` without reloading.
    /// Marks it as an explicit secondary (60 s idle timer, `on_fallback = false`)
    /// when a primary worker is parked.
    fn try_reuse_explicit_worker(&self, requested_route: Route, rearm_idle: bool) -> bool {
        let timeout = self.explicit_route_idle_timeout();
        let mut rt = lock_unpoison(&self.route_mu);
        if rt.route != requested_route {
            return false;
        }
        let has_parked = rt.parked_primary.is_some();
        let Some(ref w) = rt.worker else {
            return false;
        };
        if !w.disarm_idle_drop() {
            return false;
        }
        if has_parked && rearm_idle {
            let preferred = self.compute_preferred_route(&rt);
            w.arm_idle_drop(
                timeout,
                Some((Arc::clone(&self.active_route_code), preferred)),
            );
        }
        if has_parked {
            rt.secondary_is_explicit = true;
            rt.on_fallback = false;
        }
        true
    }

    /// Loads an explicitly requested secondary route (`Gpu` or `Cpu`) while
    /// keeping the primary route (`Npu`) parked and holding nothing. Never
    /// probes or waits for NPU, never modifies `active_route_code`, and emits
    /// no `FELL_BACK`/`RETURNED`/`WAITING` events.
    fn load_secondary_route(
        &self,
        requested_route: Route,
        job: i64,
        allow_gpu_to_cpu_failover: bool,
        arm_idle_after: bool,
        res: &mut SpeakResult,
    ) -> SirenResult<()> {
        let candidates: Vec<Route> = if allow_gpu_to_cpu_failover && requested_route == Route::Gpu {
            vec![Route::Gpu, Route::Cpu]
        } else {
            vec![requested_route]
        };

        // Ensure primary is parked (holding nothing) and retire any unrelated secondary.
        let engine_yielded = {
            let st = lock_unpoison(&self.control.state_mu);
            st.hardware_yielded || st.yield_release_pending || st.needs_idle_resume
        };
        let prev_secondary = {
            let mut rt = lock_unpoison(&self.route_mu);
            if rt.parked_primary.is_none() && rt.route == Route::Npu {
                if let Some(pw) = rt.worker.take() {
                    rt.parked_primary = Some((Route::Npu, pw));
                    rt.primary_yielded = rt.primary_yielded || engine_yielded;
                }
                None
            } else if rt.parked_primary.is_some()
                && (rt.route != requested_route
                    || rt.worker.as_ref().is_some_and(RouteWorker::is_idle_dropped))
            {
                rt.worker.take()
            } else if rt.parked_primary.is_none() && rt.route != requested_route {
                if let Some(pw) = rt.worker.take() {
                    let prev_r = rt.route;
                    rt.parked_primary = Some((prev_r, pw));
                    rt.primary_yielded = rt.primary_yielded || engine_yielded;
                }
                None
            } else {
                None
            }
        };
        if let Some(old) = prev_secondary {
            if old.is_idle_dropped() {
                old.reap_or_abandon(Some(SHUTDOWN_ABANDON_TIMEOUT), &self.abandoned_mu);
            } else {
                let timeout = effective_timeout(
                    old.model_timeout(),
                    old.route(),
                    self.config.npu_call_timeout,
                );
                old.retire(timeout, &self.abandoned_mu);
            }
        }

        let mut last_err: Option<SirenError> = None;
        for candidate in candidates {
            if job != 0 && cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                self.restore_parked_primary_and_drop_fallback();
                return Err(SirenError::cancelled());
            }
            let parked_match = {
                let rt = lock_unpoison(&self.route_mu);
                rt.parked_primary
                    .as_ref()
                    .is_some_and(|(r, _)| *r == candidate)
            };
            if parked_match {
                self.restore_parked_primary_and_drop_fallback();
                res.route = candidate;
                if candidate != requested_route {
                    res.fell_back = true;
                    res.fallback_reason = HardwareReason::None;
                    res.fallbacks = res.fallbacks.saturating_add(1);
                } else {
                    res.fell_back = false;
                    res.fallback_reason = HardwareReason::None;
                }
                return Ok(());
            }
            if lock_unpoison(&self.route_mu)
                .failed_routes
                .contains(&candidate)
            {
                last_err = Some(SirenError::hardware_failed(format!(
                    "{candidate}: route previously failed"
                )));
                continue;
            }
            let phone_snapshot = {
                let (phone, need_probe) = {
                    let rt = lock_unpoison(&self.route_mu);
                    (rt.phone, candidate == Route::Gpu && !rt.gpu_probed)
                };
                if need_probe {
                    let has_gpu = match &self.config.gpu_probe {
                        Some(probe) => probe.run(),
                        None => probe_gpu(),
                    };
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.phone.has_gpu = has_gpu;
                    rt.gpu_probed = true;
                    rt.phone
                } else {
                    phone
                }
            };
            if let Err(why) = route_supported_on_phone(candidate, &phone_snapshot) {
                let mut rt = lock_unpoison(&self.route_mu);
                rt.failed_routes.insert(candidate);
                last_err = Some(SirenError::hardware_failed(format!("{candidate}: {why}")));
                continue;
            }

            let mut worker = match open_route_worker(
                &self.family,
                &self.package,
                &self.config,
                candidate,
                &self.abandoned_mu,
            ) {
                Ok(w) => w,
                Err(err) => {
                    if job != 0
                        && (cancel_applies(&lock_unpoison(&self.control.state_mu), job)
                            || err.status == SirenStatus::Cancelled)
                    {
                        self.restore_parked_primary_and_drop_fallback();
                        return Err(SirenError::cancelled());
                    }
                    if err.status != SirenStatus::NpuBusy {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.failed_routes.insert(candidate);
                    }
                    last_err = Some(err);
                    continue;
                }
            };

            let candidate_timeout = effective_timeout(
                worker.model_timeout(),
                candidate,
                self.config.npu_call_timeout,
            );
            if job != 0 && cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                worker.retire(candidate_timeout, &self.abandoned_mu);
                self.restore_parked_primary_and_drop_fallback();
                return Err(SirenError::cancelled());
            }
            let check_sanity = candidate != Route::Cpu;
            match run_speed_test(
                worker,
                &self.config,
                &self.control,
                &self.abandoned_mu,
                job,
                job != 0,
                check_sanity,
            ) {
                Ok((w, rtf, wall_ms)) => {
                    worker = w;
                    log_info(&format!(
                        "explicit route={candidate} speed_test rtf={rtf:.2} ms={wall_ms:.1}"
                    ));
                }
                Err(boxed) => {
                    let (maybe_worker, st_err) = *boxed;
                    let mut retire_failed = maybe_worker.is_none();
                    if let Some(w) = maybe_worker
                        && !w.retire(candidate_timeout, &self.abandoned_mu)
                    {
                        retire_failed = true;
                    }
                    if retire_failed
                        || (st_err.status != SirenStatus::Cancelled
                            && st_err.status != SirenStatus::NpuBusy)
                    {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.failed_routes.insert(candidate);
                    }
                    if st_err.status == SirenStatus::Cancelled
                        || (job != 0 && cancel_applies(&lock_unpoison(&self.control.state_mu), job))
                    {
                        self.restore_parked_primary_and_drop_fallback();
                        return Err(SirenError::cancelled());
                    }
                    last_err = Some(st_err);
                    continue;
                }
            }

            if job != 0 && cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                worker.retire(candidate_timeout, &self.abandoned_mu);
                self.restore_parked_primary_and_drop_fallback();
                return Err(SirenError::cancelled());
            }

            let timeout = self.explicit_route_idle_timeout();
            {
                let mut rt = lock_unpoison(&self.route_mu);
                if arm_idle_after && rt.parked_primary.is_some() {
                    let preferred = self.compute_preferred_route(&rt);
                    worker.arm_idle_drop(
                        timeout,
                        Some((Arc::clone(&self.active_route_code), preferred)),
                    );
                }
                rt.worker = Some(worker);
                rt.route = candidate;
                rt.secondary_is_explicit = true;
                rt.on_fallback = false;
                // Keep active_route_code unchanged (never emit FELL_BACK/RETURNED).
            }
            res.route = candidate;
            if candidate != requested_route {
                res.fell_back = true;
                res.fallback_reason = HardwareReason::None;
                res.fallbacks = res.fallbacks.saturating_add(1);
            } else {
                res.fell_back = false;
                res.fallback_reason = HardwareReason::None;
            }
            return Ok(());
        }

        // Could not open the requested route (or its allowed failover): restore parked primary.
        self.restore_parked_primary_and_drop_fallback();
        Err(last_err.unwrap_or_else(|| {
            SirenError::hardware_failed(format!("{requested_route}: unable to open route"))
        }))
    }

    fn retire_replaced_fallback(&self, fb: RouteWorker, finish_speak: bool) {
        let fb_timeout =
            effective_timeout(fb.model_timeout(), fb.route(), self.config.npu_call_timeout);
        if finish_speak {
            match fb.exec(WorkerCmd::FinishSpeak, fb_timeout, &self.abandoned_mu) {
                ExecOutcome::Done(fb2, _) => {
                    fb2.retire(fb_timeout, &self.abandoned_mu);
                }
                ExecOutcome::TimedOut | ExecOutcome::Exited => {}
            }
        } else {
            fb.retire(fb_timeout, &self.abandoned_mu);
        }
    }

    /// Reaps a warm temporary fallback worker if its own thread already exited
    /// on the idle drop deadline, restoring the parked primary worker.
    fn reap_idle_dropped_fallback(&self) -> bool {
        let taken = {
            let mut rt = lock_unpoison(&self.route_mu);
            let dropped = rt.worker.as_ref().is_some_and(RouteWorker::is_idle_dropped);
            if dropped && rt.parked_primary.is_some() {
                let fb = rt.worker.take();
                let (pr, pw) = rt.parked_primary.take().expect("checked is_some");
                let was_yielded = std::mem::take(&mut rt.primary_yielded);
                rt.worker = Some(pw);
                rt.route = pr;
                rt.on_fallback = self.is_below_preferred(&rt);
                rt.secondary_is_explicit = false;
                self.sync_active_route(&rt);
                Some((fb, was_yielded))
            } else {
                None
            }
        };
        let Some((fb, was_yielded)) = taken else {
            return false;
        };
        if let Some(w) = fb {
            w.reap_or_abandon(Some(SHUTDOWN_ABANDON_TIMEOUT), &self.abandoned_mu);
        }
        if was_yielded && !lock_unpoison(&self.control.state_mu).yield_requested {
            self.invoke_model_clear_yield_idle();
        }
        true
    }

    /// Immediately drops any warm temporary fallback worker and restores the
    /// parked primary worker in a usable state.
    ///
    /// If the parked primary was yielded and no yield is currently requested,
    /// clears both the engine's and model's latched yielded flags without
    /// acquiring hardware so the next speak retries cleanly instead of failing
    /// with "cannot acquire lease while hardware is yielded".
    fn restore_parked_primary_and_drop_fallback(&self) -> bool {
        self.restore_parked_primary_and_drop_fallback_with_timeout(None)
    }

    fn restore_parked_primary_and_drop_fallback_with_timeout(
        &self,
        max_wait: Option<Duration>,
    ) -> bool {
        let taken = {
            let mut rt = lock_unpoison(&self.route_mu);
            if let Some((pr, pw)) = rt.parked_primary.take() {
                let fb = rt.worker.take();
                let was_yielded = std::mem::take(&mut rt.primary_yielded);
                rt.worker = Some(pw);
                rt.route = pr;
                rt.on_fallback = self.is_below_preferred(&rt);
                rt.secondary_is_explicit = false;
                self.sync_active_route(&rt);
                Some((fb, was_yielded))
            } else {
                None
            }
        };
        let Some((fb, was_yielded)) = taken else {
            return false;
        };
        if let Some(w) = fb {
            if w.is_idle_dropped() {
                w.reap_or_abandon(
                    Some(max_wait.unwrap_or(SHUTDOWN_ABANDON_TIMEOUT)),
                    &self.abandoned_mu,
                );
            } else {
                let base_timeout =
                    effective_timeout(w.model_timeout(), w.route(), self.config.npu_call_timeout);
                let capped = match max_wait {
                    Some(mw) => Some(base_timeout.map_or(mw, |bt| bt.min(mw))),
                    None => base_timeout,
                };
                if capped == Some(Duration::ZERO) {
                    w.reap_or_abandon(Some(Duration::ZERO), &self.abandoned_mu);
                } else {
                    w.retire(capped, &self.abandoned_mu);
                }
            }
        }
        if was_yielded {
            let should_clear = {
                let mut st = lock_unpoison(&self.control.state_mu);
                if !st.yield_requested && !st.unloading && st.poisoned_reason.is_none() {
                    st.hardware_yielded = false;
                    st.yield_release_pending = false;
                    self.control.yield_cv.notify_all();
                    self.control.state_cv.notify_all();
                    true
                } else {
                    false
                }
            };
            if should_clear {
                self.invoke_model_clear_yield_idle();
            }
        }
        true
    }

    /// At the start of a speak request, reaps any idle-dropped fallback and
    /// performs ONE quick non-stalling probe try on either:
    /// - a parked primary worker (Case A: warm fallback kept after busy speak), or
    /// - a higher-priority untried route (Case B: primary was busy at `load()`).
    ///
    /// Returns `Ok(true)` if the primary worker is now active AND its
    /// `on_speak_start` lease has already been acquired.
    fn try_promote_or_recheck_primary(
        &self,
        job: i64,
        res: &mut SpeakResult,
        mid_speak: bool,
    ) -> SirenResult<bool> {
        if self.reap_idle_dropped_fallback() {
            res.route = self.executing_route();
        }

        // Case A: warm fallback worker is active with a parked primary worker.
        let parked = {
            let mut rt = lock_unpoison(&self.route_mu);
            if rt.parked_primary.is_some() {
                let alive = rt
                    .worker
                    .as_ref()
                    .is_some_and(RouteWorker::disarm_idle_drop);
                if !alive {
                    Some(None)
                } else {
                    let (pr, pw) = rt.parked_primary.take().expect("checked is_some");
                    let was_yielded = std::mem::take(&mut rt.primary_yielded);
                    let fb_route = rt.route;
                    Some(Some((pr, pw, was_yielded, fb_route)))
                }
            } else {
                None
            }
        };

        let parked = match parked {
            None => {
                // Draft 13 §6 Rule 7: never cold-load an unloaded NPU copy mid-speech;
                // Case B promotes at the start of the next speak().
                if mid_speak {
                    return Ok(false);
                }
                return self.try_promote_busy_at_load(job, res, false, false);
            }
            Some(p) => p,
        };

        let Some((primary_route, mut primary_worker, was_yielded, fb_route)) = parked else {
            // The fallback worker is missing, idle-dropped, or unexpectedly exited/abandoned.
            let dead_fallback = {
                let mut rt = lock_unpoison(&self.route_mu);
                if let Some((pr, pw)) = rt.parked_primary.take() {
                    let fb = rt.worker.take();
                    let dropped_ev = if let Some(ref w) = fb
                        && !w.is_idle_dropped()
                    {
                        let failed_fb = rt.route;
                        self.mark_route_failed(&mut rt, failed_fb, job, res.hardware_wait_ms)
                    } else {
                        None
                    };
                    let was_yielded = std::mem::take(&mut rt.primary_yielded);
                    rt.worker = Some(pw);
                    rt.route = pr;
                    rt.on_fallback = self.is_below_preferred(&rt);
                    rt.secondary_is_explicit = false;
                    self.sync_active_route(&rt);
                    Some((fb, was_yielded, dropped_ev))
                } else {
                    None
                }
            };
            if let Some((fb, was_yielded, dropped_ev)) = dead_fallback {
                if let Some(ev) = dropped_ev {
                    self.events.emit(ev);
                }
                if let Some(w) = fb {
                    w.reap_or_abandon(Some(SHUTDOWN_ABANDON_TIMEOUT), &self.abandoned_mu);
                }
                if was_yielded {
                    let should_clear = {
                        let mut st = lock_unpoison(&self.control.state_mu);
                        if !st.yield_requested && !st.unloading && st.poisoned_reason.is_none() {
                            st.hardware_yielded = false;
                            st.yield_release_pending = false;
                            self.control.yield_cv.notify_all();
                            self.control.state_cv.notify_all();
                            true
                        } else {
                            false
                        }
                    };
                    if should_clear {
                        self.invoke_model_clear_yield_idle();
                    }
                }
                res.route = self.executing_route();
            }
            return Ok(false);
        };

        let primary_timeout = effective_timeout(
            primary_worker.model_timeout(),
            primary_route,
            self.config.npu_call_timeout,
        );

        if was_yielded {
            match primary_worker.exec(
                WorkerCmd::ClearYieldIdle,
                primary_timeout,
                &self.abandoned_mu,
            ) {
                ExecOutcome::Done(w, WorkerResp::YieldCleared) => {
                    primary_worker = w;
                }
                ExecOutcome::Done(w, _) => {
                    log_warn(&format!(
                        "parked route={primary_route} clear_yield_idle failed"
                    ));
                    w.retire(primary_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, primary_route, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    return Ok(false);
                }
                ExecOutcome::TimedOut | ExecOutcome::Exited => {
                    log_warn(&format!(
                        "parked route={primary_route} clear_yield_idle timed out/exited"
                    ));
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, primary_route, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    return Ok(false);
                }
            }
        }

        let cancel_signal = {
            let st = lock_unpoison(&self.control.state_mu);
            st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
        };
        let (waiting_hook, waited_flag) = if primary_route == Route::Npu {
            let (h, f) = self.make_waiting_hook(job);
            (Some(h), f)
        } else {
            (None, Arc::new(AtomicBool::new(false)))
        };
        let probe_t0 = Instant::now();
        if primary_route == Route::Npu {
            lock_unpoison(&self.route_mu).last_npu_try = Some(probe_t0);
        }
        match primary_worker.exec(
            WorkerCmd::PrepareSpeak {
                cancel_signal,
                waiting_hook,
                max_wait: Some(QUICK_NPU_PROBE_WAIT),
                allow_rule8_increment: !mid_speak && primary_route == Route::Npu,
            },
            primary_timeout,
            &self.abandoned_mu,
        ) {
            ExecOutcome::Done(mut w, WorkerResp::SpeakPrepared) => {
                let probe_ms = probe_t0.elapsed().as_secs_f64() * 1000.0;
                if waited_flag.load(Ordering::Acquire) {
                    res.hardware_wait_ms += probe_ms;
                }
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    if let ExecOutcome::Done(w2, _) =
                        w.exec(WorkerCmd::FinishSpeak, primary_timeout, &self.abandoned_mu)
                    {
                        w = w2;
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.parked_primary = Some((primary_route, w));
                    } else {
                        let dropped_ev = {
                            let mut rt = lock_unpoison(&self.route_mu);
                            self.mark_route_failed(
                                &mut rt,
                                primary_route,
                                job,
                                res.hardware_wait_ms,
                            )
                        };
                        if let Some(ev) = dropped_ev {
                            res.fallback_reason = HardwareReason::NpuFailed;
                            self.events.emit(ev);
                        }
                    }
                    return Err(SirenError::cancelled());
                }
                let (old_fb, emit_returned, need_case_b) = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let old_fb = rt.worker.replace(w);
                    rt.route = primary_route;
                    rt.primary_yielded = false;
                    rt.secondary_is_explicit = false;
                    let was_fallback = rt.on_fallback;
                    let below_preferred = self.is_below_preferred(&rt);
                    rt.on_fallback = below_preferred;
                    self.sync_active_route(&rt);
                    (
                        old_fb,
                        was_fallback && primary_route == Route::Npu,
                        below_preferred,
                    )
                };
                if let Some(fb) = old_fb {
                    self.retire_replaced_fallback(fb, mid_speak);
                }
                res.route = primary_route;
                if !mid_speak && !need_case_b {
                    res.fell_back = false;
                    res.fallback_reason = HardwareReason::None;
                }
                if emit_returned {
                    self.events.emit(HardwareEvent {
                        event_type: HardwareEventType::Returned,
                        route: Route::Npu,
                        reason: HardwareReason::None,
                        waited_ms: probe_ms,
                        job,
                    });
                }
                log_info(&format!("promoted route={fb_route}->{primary_route}"));
                if need_case_b {
                    let b_prepared = self.try_promote_busy_at_load(job, res, mid_speak, true)?;
                    return Ok(b_prepared || self.executing_route() == primary_route);
                }
                Ok(true)
            }
            ExecOutcome::Done(w, WorkerResp::Err(err)) if err.status == SirenStatus::NpuBusy => {
                res.hardware_wait_ms += probe_t0.elapsed().as_secs_f64() * 1000.0;
                if primary_route == Route::Npu {
                    log_npu_or_plain_warn(
                        &format!("parked route={primary_route} busy (temporary)"),
                        primary_route,
                        err.status,
                        &err.message,
                    );
                }
                {
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.parked_primary = Some((primary_route, w));
                    rt.primary_yielded = false;
                }
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    return Err(SirenError::cancelled());
                }
                res.fell_back = true;
                res.fallback_reason = HardwareReason::NpuBusy;
                Ok(false)
            }
            ExecOutcome::Done(w, WorkerResp::Err(err)) => {
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.parked_primary = Some((primary_route, w));
                    return Err(SirenError::cancelled());
                }
                log_npu_or_plain_warn(
                    &format!("parked route={primary_route} failed"),
                    primary_route,
                    err.status,
                    &err.message,
                );
                w.retire(primary_timeout, &self.abandoned_mu);
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let ev =
                        self.mark_route_failed(&mut rt, primary_route, job, res.hardware_wait_ms);
                    rt.on_fallback = self.is_below_preferred(&rt);
                    ev
                };
                if let Some(ev) = dropped_ev {
                    res.fallback_reason = HardwareReason::NpuFailed;
                    self.events.emit(ev);
                }
                Ok(false)
            }
            ExecOutcome::Done(w, _) => {
                log_warn(&format!("parked route={primary_route} panicked"));
                w.retire(primary_timeout, &self.abandoned_mu);
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let ev =
                        self.mark_route_failed(&mut rt, primary_route, job, res.hardware_wait_ms);
                    rt.on_fallback = self.is_below_preferred(&rt);
                    ev
                };
                if let Some(ev) = dropped_ev {
                    res.fallback_reason = HardwareReason::NpuFailed;
                    self.events.emit(ev);
                }
                Ok(false)
            }
            ExecOutcome::TimedOut | ExecOutcome::Exited => {
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let ev = self.mark_route_failed(
                            &mut rt,
                            primary_route,
                            job,
                            res.hardware_wait_ms,
                        );
                        rt.on_fallback = self.is_below_preferred(&rt);
                        ev
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    return Err(SirenError::cancelled());
                }
                log_warn(&format!("parked route={primary_route} timed out/exited"));
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    let ev =
                        self.mark_route_failed(&mut rt, primary_route, job, res.hardware_wait_ms);
                    rt.on_fallback = self.is_below_preferred(&rt);
                    ev
                };
                if let Some(ev) = dropped_ev {
                    res.fallback_reason = HardwareReason::NpuFailed;
                    self.events.emit(ev);
                }
                Ok(false)
            }
        }
    }

    /// Case B: when a higher-priority route was busy at `Engine::load(AUTO)`,
    /// probe it once with `QUICK_NPU_PROBE_WAIT` before speaking on the warm fallback.
    fn try_promote_busy_at_load(
        &self,
        job: i64,
        res: &mut SpeakResult,
        mid_speak: bool,
        replaced_has_active_speak: bool,
    ) -> SirenResult<bool> {
        if !self.auto_mode {
            return Ok(false);
        }
        let (current_route, candidates_before) = {
            let rt = lock_unpoison(&self.route_mu);
            let cur = rt.route;
            let mut list = Vec::new();
            for &r in &self.candidate_routes {
                if r == cur {
                    break;
                }
                if !rt.failed_routes.contains(&r) {
                    list.push(r);
                }
            }
            (cur, list)
        };
        if candidates_before.is_empty() {
            return Ok(false);
        }

        for candidate in candidates_before {
            let phone_snapshot = {
                let (phone, need_probe) = {
                    let rt = lock_unpoison(&self.route_mu);
                    (rt.phone, candidate == Route::Gpu && !rt.gpu_probed)
                };
                if need_probe {
                    let has_gpu = match &self.config.gpu_probe {
                        Some(probe) => probe.run(),
                        None => probe_gpu(),
                    };
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.phone.has_gpu = has_gpu;
                    rt.gpu_probed = true;
                    rt.phone
                } else {
                    phone
                }
            };
            if route_supported_on_phone(candidate, &phone_snapshot).is_err() {
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                };
                if let Some(ev) = dropped_ev {
                    res.fallback_reason = HardwareReason::NpuFailed;
                    self.events.emit(ev);
                }
                continue;
            }

            let (waiting_hook, waited_flag) = if candidate == Route::Npu {
                let (h, f) = self.make_waiting_hook(job);
                (Some(h), f)
            } else {
                (None, Arc::new(AtomicBool::new(false)))
            };
            let probe_t0 = Instant::now();
            if candidate == Route::Npu {
                lock_unpoison(&self.route_mu).last_npu_try = Some(probe_t0);
            }
            let mut new_worker = match open_route_worker_with_wait(
                &self.family,
                &self.package,
                &self.config,
                candidate,
                Some(QUICK_NPU_PROBE_WAIT),
                waiting_hook,
                &self.abandoned_mu,
            ) {
                Ok(w) => {
                    if waited_flag.load(Ordering::Acquire) {
                        res.hardware_wait_ms += probe_t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    w
                }
                Err(err) if err.status == SirenStatus::NpuBusy => {
                    res.hardware_wait_ms += probe_t0.elapsed().as_secs_f64() * 1000.0;
                    if candidate == Route::Npu {
                        log_npu_or_plain_warn(
                            &format!("promote open route={candidate} busy (temporary)"),
                            candidate,
                            err.status,
                            &err.message,
                        );
                    }
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        return Err(SirenError::cancelled());
                    }
                    // Still busy: leave candidate out of failed_routes and keep probing
                    // any other higher-priority routes before falling back.
                    res.fell_back = true;
                    res.fallback_reason = HardwareReason::NpuBusy;
                    continue;
                }
                Err(err) => {
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job)
                        || err.status == SirenStatus::Cancelled
                    {
                        return Err(SirenError::cancelled());
                    }
                    log_npu_or_plain_warn(
                        &format!("promote open failed route={candidate}"),
                        candidate,
                        err.status,
                        &err.message,
                    );
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let ev =
                            self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms);
                        rt.on_fallback = self.is_below_preferred(&rt);
                        ev
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    continue;
                }
            };
            let probe_ms = probe_t0.elapsed().as_secs_f64() * 1000.0;

            let candidate_timeout = effective_timeout(
                new_worker.model_timeout(),
                candidate,
                self.config.npu_call_timeout,
            );
            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                new_worker.retire(candidate_timeout, &self.abandoned_mu);
                return Err(SirenError::cancelled());
            }

            if candidate != Route::Npu {
                let check_sanity = candidate != Route::Cpu;
                match run_speed_test(
                    new_worker,
                    &self.config,
                    &self.control,
                    &self.abandoned_mu,
                    job,
                    true,
                    check_sanity,
                ) {
                    Ok((w, rtf, wall_ms)) => {
                        new_worker = w;
                        log_info(&format!(
                            "promote speed_test route={candidate} rtf={rtf:.2} ms={wall_ms:.1}"
                        ));
                    }
                    Err(boxed) => {
                        let (maybe_worker, st_err) = *boxed;
                        let mut retire_failed = maybe_worker.is_none();
                        if let Some(w) = maybe_worker
                            && !w.retire(candidate_timeout, &self.abandoned_mu)
                        {
                            retire_failed = true;
                        }
                        if st_err.status == SirenStatus::Cancelled {
                            return Err(SirenError::cancelled());
                        }
                        if retire_failed || st_err.status != SirenStatus::NpuBusy {
                            let mut rt = lock_unpoison(&self.route_mu);
                            rt.failed_routes.insert(candidate);
                            self.sync_active_route(&rt);
                        }
                        continue;
                    }
                }
            }

            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                new_worker.retire(candidate_timeout, &self.abandoned_mu);
                return Err(SirenError::cancelled());
            }

            let cancel_signal = {
                let st = lock_unpoison(&self.control.state_mu);
                st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
            };
            let (prep_hook, prep_waited) = if candidate == Route::Npu {
                let (h, f) = self.make_waiting_hook(job);
                (Some(h), f)
            } else {
                (None, Arc::new(AtomicBool::new(false)))
            };
            let prep_t0 = Instant::now();
            match new_worker.exec(
                WorkerCmd::PrepareSpeak {
                    cancel_signal,
                    waiting_hook: prep_hook,
                    max_wait: Some(QUICK_NPU_PROBE_WAIT),
                    allow_rule8_increment: !mid_speak && candidate == Route::Npu,
                },
                candidate_timeout,
                &self.abandoned_mu,
            ) {
                ExecOutcome::Done(w, WorkerResp::SpeakPrepared) => {
                    if prep_waited.load(Ordering::Acquire) {
                        res.hardware_wait_ms += prep_t0.elapsed().as_secs_f64() * 1000.0;
                    }
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        if let ExecOutcome::Done(w2, _) = w.exec(
                            WorkerCmd::FinishSpeak,
                            candidate_timeout,
                            &self.abandoned_mu,
                        ) {
                            w2.retire(candidate_timeout, &self.abandoned_mu);
                        }
                        return Err(SirenError::cancelled());
                    }
                    let (old_fb, emit_returned, new_on_fallback) = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let old_fb = rt.worker.replace(w);
                        rt.route = candidate;
                        rt.secondary_is_explicit = false;
                        let was_fallback = rt.on_fallback;
                        let below_preferred = self.is_below_preferred(&rt);
                        rt.on_fallback = below_preferred;
                        self.sync_active_route(&rt);
                        (
                            old_fb,
                            was_fallback && candidate == Route::Npu,
                            below_preferred,
                        )
                    };
                    if let Some(fb) = old_fb {
                        self.retire_replaced_fallback(fb, mid_speak || replaced_has_active_speak);
                    }
                    res.route = candidate;
                    if !mid_speak && !new_on_fallback {
                        res.fell_back = false;
                        res.fallback_reason = HardwareReason::None;
                    }
                    if emit_returned {
                        self.events.emit(HardwareEvent {
                            event_type: HardwareEventType::Returned,
                            route: Route::Npu,
                            reason: HardwareReason::None,
                            waited_ms: probe_ms,
                            job,
                        });
                    }
                    log_info(&format!("promoted route={current_route}->{candidate}"));
                    return Ok(true);
                }
                ExecOutcome::Done(w, WorkerResp::Err(err))
                    if err.status == SirenStatus::NpuBusy =>
                {
                    res.hardware_wait_ms += prep_t0.elapsed().as_secs_f64() * 1000.0;
                    if candidate == Route::Npu {
                        log_npu_or_plain_warn(
                            &format!("promote on_speak_start route={candidate} busy (temporary)"),
                            candidate,
                            err.status,
                            &err.message,
                        );
                    }
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        return Err(SirenError::cancelled());
                    }
                    res.fell_back = true;
                    res.fallback_reason = HardwareReason::NpuBusy;
                    continue;
                }
                ExecOutcome::Done(w, WorkerResp::Err(err)) => {
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job)
                        || err.status == SirenStatus::Cancelled
                    {
                        return Err(SirenError::cancelled());
                    }
                    log_npu_or_plain_warn(
                        &format!("promote on_speak_start failed route={candidate}"),
                        candidate,
                        err.status,
                        &err.message,
                    );
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let ev =
                            self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms);
                        rt.on_fallback = self.is_below_preferred(&rt);
                        ev
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    continue;
                }
                ExecOutcome::Done(w, _) => {
                    log_warn(&format!(
                        "promote on_speak_start panicked route={candidate}"
                    ));
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let ev =
                            self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms);
                        rt.on_fallback = self.is_below_preferred(&rt);
                        ev
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        return Err(SirenError::cancelled());
                    }
                    continue;
                }
                ExecOutcome::TimedOut | ExecOutcome::Exited => {
                    log_warn(&format!(
                        "promote on_speak_start timed out/exited route={candidate}"
                    ));
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        let ev =
                            self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms);
                        rt.on_fallback = self.is_below_preferred(&rt);
                        ev
                    };
                    if let Some(ev) = dropped_ev {
                        res.fallback_reason = HardwareReason::NpuFailed;
                        self.events.emit(ev);
                    }
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        return Err(SirenError::cancelled());
                    }
                    continue;
                }
            }
        }
        Ok(false)
    }

    /// Handles `SirenStatus::NpuBusy` without poisoning the engine or marking the
    /// busy route failed. In AUTO mode, parks the busy primary worker (keeping
    /// its thread & DDR slabs alive with 0 VTCM held) and opens a warm fallback
    /// worker for this and subsequent busy speeches.
    #[allow(clippy::too_many_arguments)]
    fn handle_route_busy(
        &self,
        error: SirenError,
        from_resume: bool,
        at_speak_start: bool,
        explicit_route: bool,
        sent: &Sentence,
        voice: &Voice,
        speed: f32,
        job: i64,
        pronunciation_rules: bool,
        last_good_progress: Option<&Progress>,
        res: &mut SpeakResult,
        speak_end_done: &mut bool,
    ) -> SirenResult<()> {
        let busy_route = self.executing_route();
        log_npu_or_plain_warn(
            &format!("route={busy_route} busy (temporary)"),
            busy_route,
            error.status,
            &error.message,
        );

        if !self.auto_mode {
            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                return Err(SirenError::cancelled());
            }
            if !at_speak_start {
                // SpeakExitGuard::drop sends FinishSpeak once on the forced route worker.
                let _ =
                    self.call_on_active_worker(WorkerCmd::ClearSpeech, job, res.hardware_wait_ms);
            }
            return Err(error);
        }

        if explicit_route {
            // Explicit GPU/CPU job must never touch NPU or emit FELL_BACK.
            if busy_route == Route::Gpu {
                return self.handle_route_failure(
                    false,
                    false,
                    error,
                    true,
                    sent,
                    voice,
                    speed,
                    job,
                    pronunciation_rules,
                    last_good_progress,
                    res,
                );
            }
            return Err(error);
        }

        // Park the busy primary worker after releasing any speech / active lease on it.
        // Always clear stale Speech/in_speak state (including when from_resume == true)
        // while preserving primary_yielded so a later idle pause/resume takes
        // on_idle_resume() and never holds VTCM while idle.
        let engine_yielded = {
            let st = lock_unpoison(&self.control.state_mu);
            st.hardware_yielded || st.yield_release_pending || st.needs_idle_resume
        };
        let mut finished_busy_primary = false;
        let busy_worker = {
            let mut rt = lock_unpoison(&self.route_mu);
            rt.worker.take()
        };
        if let Some(w) = busy_worker {
            let timeout =
                effective_timeout(w.model_timeout(), busy_route, self.config.npu_call_timeout);
            let mut cur_w = Some(w);
            if !at_speak_start && let Some(w) = cur_w.take() {
                match w.exec(WorkerCmd::ClearSpeech, timeout, &self.abandoned_mu) {
                    ExecOutcome::Done(w2, _) => cur_w = Some(w2),
                    ExecOutcome::TimedOut | ExecOutcome::Exited => {
                        let dropped_ev = {
                            let mut rt = lock_unpoison(&self.route_mu);
                            self.mark_route_failed(&mut rt, busy_route, job, res.hardware_wait_ms)
                        };
                        if let Some(ev) = dropped_ev {
                            self.events.emit(ev);
                        }
                    }
                }
            }
            if !at_speak_start && let Some(w) = cur_w.take() {
                match w.exec(WorkerCmd::FinishSpeak, timeout, &self.abandoned_mu) {
                    ExecOutcome::Done(w2, _) => {
                        cur_w = Some(w2);
                        finished_busy_primary = true;
                    }
                    ExecOutcome::TimedOut | ExecOutcome::Exited => {
                        let dropped_ev = {
                            let mut rt = lock_unpoison(&self.route_mu);
                            self.mark_route_failed(&mut rt, busy_route, job, res.hardware_wait_ms)
                        };
                        if let Some(ev) = dropped_ev {
                            self.events.emit(ev);
                        }
                    }
                }
            }
            if let Some(w) = cur_w {
                let mut rt = lock_unpoison(&self.route_mu);
                if rt.parked_primary.is_none() {
                    rt.parked_primary = Some((busy_route, w));
                    rt.primary_yielded = rt.primary_yielded || from_resume || engine_yielded;
                } else {
                    drop(rt);
                    w.retire(timeout, &self.abandoned_mu);
                }
            }
        }

        let start_idx = self
            .candidate_routes
            .iter()
            .position(|&r| r == busy_route)
            .map_or(0, |i| i + 1);
        let mut tried_fallback = BTreeSet::new();

        loop {
            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                self.restore_parked_primary_and_drop_fallback();
                if finished_busy_primary {
                    *speak_end_done = true;
                }
                return Err(SirenError::cancelled());
            }

            let next_route = {
                let rt = lock_unpoison(&self.route_mu);
                let parked_route = rt.parked_primary.as_ref().map(|(r, _)| *r);
                self.candidate_routes
                    .iter()
                    .skip(start_idx)
                    .copied()
                    .find(|r| {
                        *r != busy_route
                            && Some(*r) != parked_route
                            && !rt.failed_routes.contains(r)
                            && !tried_fallback.contains(r)
                    })
            };
            let Some(candidate) = next_route else {
                // No fallback route available: restore a usable parked primary without
                // marking it failed or leaving yield_requested && hardware_yielded stuck.
                self.restore_parked_primary_and_drop_fallback();
                if finished_busy_primary {
                    *speak_end_done = true;
                }
                return Err(error);
            };
            tried_fallback.insert(candidate);

            let phone_snapshot = {
                let (phone, need_probe) = {
                    let rt = lock_unpoison(&self.route_mu);
                    (rt.phone, candidate == Route::Gpu && !rt.gpu_probed)
                };
                if need_probe {
                    let has_gpu = match &self.config.gpu_probe {
                        Some(probe) => probe.run(),
                        None => probe_gpu(),
                    };
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.phone.has_gpu = has_gpu;
                    rt.gpu_probed = true;
                    rt.phone
                } else {
                    phone
                }
            };
            if route_supported_on_phone(candidate, &phone_snapshot).is_err() {
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                };
                if let Some(ev) = dropped_ev {
                    self.events.emit(ev);
                }
                continue;
            }

            let mut worker = match open_route_worker(
                &self.family,
                &self.package,
                &self.config,
                candidate,
                &self.abandoned_mu,
            ) {
                Ok(w) => w,
                Err(open_err) => {
                    if open_err.status != SirenStatus::NpuBusy {
                        let dropped_ev = {
                            let mut rt = lock_unpoison(&self.route_mu);
                            self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                        };
                        if let Some(ev) = dropped_ev {
                            self.events.emit(ev);
                        }
                    }
                    log_npu_or_plain_warn(
                        &format!("busy fallback open failed route={candidate}"),
                        candidate,
                        open_err.status,
                        &open_err.message,
                    );
                    continue;
                }
            };

            let candidate_timeout = effective_timeout(
                worker.model_timeout(),
                candidate,
                self.config.npu_call_timeout,
            );

            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                worker.retire(candidate_timeout, &self.abandoned_mu);
                self.restore_parked_primary_and_drop_fallback();
                if finished_busy_primary {
                    *speak_end_done = true;
                }
                return Err(SirenError::cancelled());
            }

            if candidate != Route::Npu {
                let check_sanity = candidate != Route::Cpu;
                match run_speed_test(
                    worker,
                    &self.config,
                    &self.control,
                    &self.abandoned_mu,
                    job,
                    true,
                    check_sanity,
                ) {
                    Ok((w, rtf, wall_ms)) => {
                        worker = w;
                        log_info(&format!(
                            "busy fallback speed_test route={candidate} rtf={rtf:.2} ms={wall_ms:.1}"
                        ));
                    }
                    Err(boxed) => {
                        let (maybe_worker, st_err) = *boxed;
                        if let Some(w) = maybe_worker {
                            w.retire(candidate_timeout, &self.abandoned_mu);
                        }
                        if st_err.status == SirenStatus::Cancelled {
                            self.restore_parked_primary_and_drop_fallback();
                            if finished_busy_primary {
                                *speak_end_done = true;
                            }
                            return Err(SirenError::cancelled());
                        }
                        if st_err.status != SirenStatus::NpuBusy {
                            let mut rt = lock_unpoison(&self.route_mu);
                            rt.failed_routes.insert(candidate);
                            self.sync_active_route(&rt);
                        }
                        continue;
                    }
                }
            }

            let cancel_signal = {
                let st = lock_unpoison(&self.control.state_mu);
                st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
            };
            let prep_cancel = cancel_signal.clone();
            match worker.exec(
                WorkerCmd::PrepareSpeak {
                    cancel_signal: prep_cancel,
                    waiting_hook: None,
                    max_wait: None,
                    allow_rule8_increment: false,
                },
                candidate_timeout,
                &self.abandoned_mu,
            ) {
                ExecOutcome::Done(w, WorkerResp::SpeakPrepared) => worker = w,
                ExecOutcome::Done(w, WorkerResp::Err(sr_err)) => {
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    if sr_err.status != SirenStatus::NpuBusy {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.failed_routes.insert(candidate);
                        self.sync_active_route(&rt);
                    }
                    continue;
                }
                ExecOutcome::Done(w, _) => {
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.failed_routes.insert(candidate);
                    self.sync_active_route(&rt);
                    continue;
                }
                ExecOutcome::TimedOut | ExecOutcome::Exited => {
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.failed_routes.insert(candidate);
                    self.sync_active_route(&rt);
                    continue;
                }
            }

            let cmd = match last_good_progress {
                Some(prog) => WorkerCmd::Resume {
                    progress: prog.clone(),
                    pronunciation_rules,
                    cancel_signal,
                },
                None => WorkerCmd::Start {
                    sentence: sent.clone(),
                    next_sentence: None,
                    next_next_text: None,
                    voice: voice.clone(),
                    speed,
                    pronunciation_rules,
                    cancel_signal,
                },
            };

            match worker.exec(cmd, candidate_timeout, &self.abandoned_mu) {
                ExecOutcome::Done(w, WorkerResp::Started) => {
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        if let ExecOutcome::Done(w2, _) = w.exec(
                            WorkerCmd::ClearSpeech,
                            candidate_timeout,
                            &self.abandoned_mu,
                        ) {
                            w2.retire(candidate_timeout, &self.abandoned_mu);
                        }
                        self.restore_parked_primary_and_drop_fallback();
                        if finished_busy_primary {
                            *speak_end_done = true;
                        }
                        return Err(SirenError::cancelled());
                    }
                    let emit_fell_back = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.worker = Some(w);
                        rt.route = candidate;
                        let was_fallback = rt.on_fallback;
                        rt.on_fallback = true;
                        // Keep active_route_code pointing to the preferred route (e.g. Npu).
                        self.sync_active_route(&rt);
                        !was_fallback
                    };
                    {
                        let mut st = lock_unpoison(&self.control.state_mu);
                        st.hardware_yielded = false;
                        st.yield_release_pending = false;
                        self.control.yield_cv.notify_all();
                        self.control.state_cv.notify_all();
                    }
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    res.route = candidate;
                    res.fell_back = true;
                    res.fallback_reason = HardwareReason::NpuBusy;
                    if emit_fell_back {
                        self.events.emit(HardwareEvent {
                            event_type: HardwareEventType::FellBack,
                            route: candidate,
                            reason: HardwareReason::NpuBusy,
                            waited_ms: res.hardware_wait_ms,
                            job,
                        });
                    }
                    log_info(&format!("busy fallback route={busy_route}->{candidate}"));
                    return Ok(());
                }
                ExecOutcome::Done(w, WorkerResp::Err(sr_err)) => {
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    if sr_err.status != SirenStatus::NpuBusy {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.failed_routes.insert(candidate);
                        self.sync_active_route(&rt);
                    }
                }
                ExecOutcome::Done(w, _) => {
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.failed_routes.insert(candidate);
                    self.sync_active_route(&rt);
                }
                ExecOutcome::TimedOut | ExecOutcome::Exited => {
                    let mut rt = lock_unpoison(&self.route_mu);
                    rt.failed_routes.insert(candidate);
                    self.sync_active_route(&rt);
                }
            }
        }
    }

    fn has_untried_routes(&self) -> bool {
        let rt = lock_unpoison(&self.route_mu);
        self.candidate_routes
            .iter()
            .any(|r| !rt.failed_routes.contains(r))
    }

    fn retire_current_route(&self, mark_failed: bool, job: i64, waited_ms: f64) {
        let (worker, dropped_ev) = {
            let mut rt = lock_unpoison(&self.route_mu);
            let ev = if mark_failed {
                let r = rt.route;
                self.mark_route_failed(&mut rt, r, job, waited_ms)
            } else {
                None
            };
            (rt.worker.take(), ev)
        };
        if let Some(ev) = dropped_ev {
            self.events.emit(ev);
        }
        if let Some(w) = worker {
            let timeout =
                effective_timeout(w.model_timeout(), w.route(), self.config.npu_call_timeout);
            w.retire(timeout, &self.abandoned_mu);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_route_failure(
        &self,
        panicked: bool,
        timed_out: bool,
        error: SirenError,
        explicit_route: bool,
        sent: &Sentence,
        voice: &Voice,
        speed: f32,
        job: i64,
        pronunciation_rules: bool,
        last_good_progress: Option<&Progress>,
        res: &mut SpeakResult,
    ) -> SirenResult<()> {
        let failed_route = self.executing_route();
        if panicked {
            log_warn(&format!("route={failed_route} panicked"));
        } else if timed_out {
            log_warn(&format!("route={failed_route} timed out"));
        } else {
            log_npu_or_plain_warn(
                &format!("route={failed_route} failed"),
                failed_route,
                error.status,
                &error.message,
            );
        }

        if !self.auto_mode {
            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                return Err(SirenError::cancelled());
            }
            if panicked || timed_out {
                self.retire_current_route(true, job, res.hardware_wait_ms);
                let mut st = lock_unpoison(&self.control.state_mu);
                if panicked {
                    st.poisoned_reason = Some(format!("route {failed_route} panicked"));
                    return Err(SirenError::internal(format!(
                        "route {failed_route} panicked"
                    )));
                }
                st.poisoned_reason = Some(format!("route {failed_route} timed out"));
                return Err(SirenError::timeout(format!(
                    "route {failed_route} timed out"
                )));
            }
            if failed_route == Route::Npu && error.status == SirenStatus::HardwareFailed {
                let dropped_ev = {
                    let mut rt = lock_unpoison(&self.route_mu);
                    self.mark_route_failed(&mut rt, Route::Npu, job, res.hardware_wait_ms)
                };
                if let Some(ev) = dropped_ev {
                    self.events.emit(ev);
                }
            }
            return self.clear_active_speech_on_forced_err(error, job);
        }

        // AUTO mode: retire failed route and walk remaining candidate routes.
        self.retire_current_route(true, job, res.hardware_wait_ms);
        let mut any_busy = false;
        let mut last_busy_err: Option<SirenError> = None;
        let mut last_timeout = timed_out;
        let mut tried_this_call = BTreeSet::new();

        loop {
            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                if explicit_route {
                    res.route = failed_route;
                }
                self.restore_parked_primary_and_drop_fallback();
                return Err(SirenError::cancelled());
            }

            let next_route = {
                let rt = lock_unpoison(&self.route_mu);
                let parked_route = rt.parked_primary.as_ref().map(|(r, _)| *r);
                self.candidate_routes.iter().copied().find(|r| {
                    if explicit_route
                        && (*r == Route::Npu
                            || (failed_route == Route::Cpu)
                            || (failed_route == Route::Gpu && *r != Route::Cpu))
                    {
                        return false;
                    }
                    let allow_parked_cpu =
                        explicit_route && failed_route == Route::Gpu && *r == Route::Cpu;
                    !rt.failed_routes.contains(r)
                        && (allow_parked_cpu || Some(*r) != parked_route)
                        && !tried_this_call.contains(r)
                })
            };
            let Some(candidate) = next_route else {
                // Honor late cancellation before restoring or returning NpuBusy (LOW-2).
                if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                    if explicit_route {
                        res.route = failed_route;
                    }
                    self.restore_parked_primary_and_drop_fallback();
                    return Err(SirenError::cancelled());
                }
                if explicit_route {
                    res.route = failed_route;
                    self.restore_parked_primary_and_drop_fallback();
                    return Err(error);
                }
                // If a healthy primary was only parked because it was temporarily busy,
                // restore it instead of poisoning the engine when a fallback fails.
                if self.restore_parked_primary_and_drop_fallback() {
                    return Err(last_busy_err.unwrap_or_else(|| {
                        SirenError::npu_busy("primary route busy and fallback failed")
                    }));
                }
                if any_busy {
                    return Err(last_busy_err
                        .unwrap_or_else(|| SirenError::npu_busy("fallback route busy")));
                }
                let mut st = lock_unpoison(&self.control.state_mu);
                if cancel_applies(&st, job) {
                    return Err(SirenError::cancelled());
                }
                st.poisoned_reason = Some("all candidate routes failed".to_string());
                if last_timeout {
                    return Err(SirenError::timeout("all candidate routes failed (timeout)"));
                }
                return Err(if panicked {
                    SirenError::internal("all candidate routes failed")
                } else {
                    error
                });
            };
            tried_this_call.insert(candidate);

            let reused_parked =
                if explicit_route && failed_route == Route::Gpu && candidate == Route::Cpu {
                    let mut rt = lock_unpoison(&self.route_mu);
                    if rt
                        .parked_primary
                        .as_ref()
                        .is_some_and(|(r, _)| *r == Route::Cpu)
                    {
                        let (_, pw) = rt.parked_primary.take().expect("checked is_some");
                        let was_yielded = std::mem::take(&mut rt.primary_yielded);
                        Some((pw, was_yielded))
                    } else {
                        None
                    }
                } else {
                    None
                };

            let (mut worker, skip_speed_test) = if let Some((mut pw, was_yielded)) = reused_parked {
                if was_yielded {
                    let pw_timeout = effective_timeout(
                        pw.model_timeout(),
                        candidate,
                        self.config.npu_call_timeout,
                    );
                    match pw.exec(WorkerCmd::ClearYieldIdle, pw_timeout, &self.abandoned_mu) {
                        ExecOutcome::Done(w, WorkerResp::YieldCleared) => pw = w,
                        ExecOutcome::Done(w, _) => {
                            w.retire(pw_timeout, &self.abandoned_mu);
                            let mut rt = lock_unpoison(&self.route_mu);
                            rt.failed_routes.insert(candidate);
                            self.sync_active_route(&rt);
                            continue;
                        }
                        ExecOutcome::TimedOut | ExecOutcome::Exited => {
                            let mut rt = lock_unpoison(&self.route_mu);
                            rt.failed_routes.insert(candidate);
                            self.sync_active_route(&rt);
                            continue;
                        }
                    }
                }
                (pw, true)
            } else {
                let phone_snapshot = {
                    let (phone, need_probe) = {
                        let rt = lock_unpoison(&self.route_mu);
                        (rt.phone, candidate == Route::Gpu && !rt.gpu_probed)
                    };
                    if need_probe {
                        let has_gpu = match &self.config.gpu_probe {
                            Some(probe) => probe.run(),
                            None => probe_gpu(),
                        };
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.phone.has_gpu = has_gpu;
                        rt.gpu_probed = true;
                        rt.phone
                    } else {
                        phone
                    }
                };
                if route_supported_on_phone(candidate, &phone_snapshot).is_err() {
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    continue;
                }

                let w = match open_route_worker(
                    &self.family,
                    &self.package,
                    &self.config,
                    candidate,
                    &self.abandoned_mu,
                ) {
                    Ok(w) => w,
                    Err(open_err) => {
                        if open_err.status == SirenStatus::NpuBusy {
                            any_busy = true;
                            last_busy_err = Some(open_err.clone());
                            log_npu_or_plain_warn(
                                &format!("fallback open route={candidate} busy (temporary)"),
                                candidate,
                                open_err.status,
                                &open_err.message,
                            );
                            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                                if explicit_route {
                                    res.route = failed_route;
                                }
                                self.restore_parked_primary_and_drop_fallback();
                                return Err(SirenError::cancelled());
                            }
                            continue;
                        }
                        if open_err.status == SirenStatus::Timeout {
                            last_timeout = true;
                        }
                        log_npu_or_plain_warn(
                            &format!("fallback open failed route={candidate}"),
                            candidate,
                            open_err.status,
                            &open_err.message,
                        );
                        let (has_untried, dropped_ev) = {
                            let mut rt = lock_unpoison(&self.route_mu);
                            let ev = self.mark_route_failed(
                                &mut rt,
                                candidate,
                                job,
                                res.hardware_wait_ms,
                            );
                            let untried = self
                                .candidate_routes
                                .iter()
                                .any(|r| !rt.failed_routes.contains(r));
                            (untried, ev)
                        };
                        if let Some(ev) = dropped_ev {
                            self.events.emit(ev);
                        }
                        if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                            let restored = self.restore_parked_primary_and_drop_fallback();
                            if !restored && !has_untried {
                                let mut st = lock_unpoison(&self.control.state_mu);
                                st.poisoned_reason =
                                    Some("all candidate routes failed".to_string());
                            }
                            return Err(SirenError::cancelled());
                        }
                        continue;
                    }
                };
                (w, false)
            };

            let candidate_timeout = effective_timeout(
                worker.model_timeout(),
                candidate,
                self.config.npu_call_timeout,
            );

            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                let retire_ok = worker.retire(candidate_timeout, &self.abandoned_mu);
                if !retire_ok {
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                }
                let restored = self.restore_parked_primary_and_drop_fallback();
                if !retire_ok && !restored && !self.has_untried_routes() {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason = Some("all candidate routes failed".to_string());
                }
                return Err(SirenError::cancelled());
            }

            if !skip_speed_test && candidate != Route::Npu {
                let check_sanity = candidate != Route::Cpu;
                match run_speed_test(
                    worker,
                    &self.config,
                    &self.control,
                    &self.abandoned_mu,
                    job,
                    true,
                    check_sanity,
                ) {
                    Ok((w, rtf, wall_ms)) => {
                        worker = w;
                        log_info(&format!(
                            "fallback speed_test route={candidate} rtf={rtf:.2} ms={wall_ms:.1}"
                        ));
                    }
                    Err(boxed) => {
                        let (maybe_worker, st_err) = *boxed;
                        let mut retire_failed = maybe_worker.is_none();
                        if let Some(w) = maybe_worker
                            && !w.retire(candidate_timeout, &self.abandoned_mu)
                        {
                            retire_failed = true;
                        }
                        if retire_failed
                            || (st_err.status != SirenStatus::Cancelled
                                && st_err.status != SirenStatus::NpuBusy)
                        {
                            let mut rt = lock_unpoison(&self.route_mu);
                            rt.failed_routes.insert(candidate);
                            self.sync_active_route(&rt);
                        }
                        if st_err.status == SirenStatus::Cancelled {
                            let restored = self.restore_parked_primary_and_drop_fallback();
                            if retire_failed && !restored && !self.has_untried_routes() {
                                let mut st = lock_unpoison(&self.control.state_mu);
                                st.poisoned_reason =
                                    Some("all candidate routes failed".to_string());
                            }
                            return Err(SirenError::cancelled());
                        }
                        if st_err.status == SirenStatus::NpuBusy {
                            any_busy = true;
                            log_warn(&format!(
                                "fallback speed_test route={candidate} busy (temporary)"
                            ));
                            continue;
                        }
                        if st_err.status == SirenStatus::Timeout {
                            last_timeout = true;
                        }
                        log_warn(&format!(
                            "fallback speed_test failed route={candidate} status={}",
                            st_err.status.as_str()
                        ));
                        continue;
                    }
                }
            }

            if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                let retire_ok = worker.retire(candidate_timeout, &self.abandoned_mu);
                if !retire_ok {
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                }
                let restored = self.restore_parked_primary_and_drop_fallback();
                if !retire_ok && !restored && !self.has_untried_routes() {
                    let mut st = lock_unpoison(&self.control.state_mu);
                    st.poisoned_reason = Some("all candidate routes failed".to_string());
                }
                return Err(SirenError::cancelled());
            }

            let cancel_signal = {
                let st = lock_unpoison(&self.control.state_mu);
                st.active_canceller.as_ref().map(|c| (Arc::clone(c), job))
            };
            let prep_cancel = cancel_signal.clone();
            let cmd = match last_good_progress {
                Some(prog) => WorkerCmd::Resume {
                    progress: prog.clone(),
                    pronunciation_rules,
                    cancel_signal,
                },
                None => WorkerCmd::Start {
                    sentence: sent.clone(),
                    next_sentence: None,
                    next_next_text: None,
                    voice: voice.clone(),
                    speed,
                    pronunciation_rules,
                    cancel_signal,
                },
            };

            match worker.exec(
                WorkerCmd::PrepareSpeak {
                    cancel_signal: prep_cancel,
                    waiting_hook: None,
                    max_wait: None,
                    allow_rule8_increment: false,
                },
                candidate_timeout,
                &self.abandoned_mu,
            ) {
                ExecOutcome::Done(w, WorkerResp::SpeakPrepared) => {
                    worker = w;
                }
                ExecOutcome::Done(w, WorkerResp::Err(sr_err)) => {
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        w.retire(candidate_timeout, &self.abandoned_mu);
                        self.restore_parked_primary_and_drop_fallback();
                        return Err(SirenError::cancelled());
                    }
                    if sr_err.status == SirenStatus::NpuBusy {
                        any_busy = true;
                        last_busy_err = Some(sr_err.clone());
                        log_npu_or_plain_warn(
                            &format!("fallback on_speak_start route={candidate} busy (temporary)"),
                            candidate,
                            sr_err.status,
                            &sr_err.message,
                        );
                        w.retire(candidate_timeout, &self.abandoned_mu);
                        continue;
                    }
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    log_npu_or_plain_warn(
                        &format!("fallback on_speak_start failed route={candidate}"),
                        candidate,
                        sr_err.status,
                        &sr_err.message,
                    );
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    continue;
                }
                ExecOutcome::Done(w, WorkerResp::Panicked(_)) | ExecOutcome::Done(w, _) => {
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    log_warn(&format!(
                        "fallback on_speak_start panicked route={candidate}"
                    ));
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    continue;
                }
                ExecOutcome::TimedOut => {
                    last_timeout = true;
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    continue;
                }
                ExecOutcome::Exited => {
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    continue;
                }
            }

            match worker.exec(cmd, candidate_timeout, &self.abandoned_mu) {
                ExecOutcome::Done(w, WorkerResp::Started) => {
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        let retired_cleanly = match w.exec(
                            WorkerCmd::ClearSpeech,
                            candidate_timeout,
                            &self.abandoned_mu,
                        ) {
                            ExecOutcome::Done(w2, _) => {
                                w2.retire(candidate_timeout, &self.abandoned_mu)
                            }
                            ExecOutcome::TimedOut | ExecOutcome::Exited => false,
                        };
                        if !retired_cleanly {
                            let dropped_ev = {
                                let mut rt = lock_unpoison(&self.route_mu);
                                self.mark_route_failed(
                                    &mut rt,
                                    candidate,
                                    job,
                                    res.hardware_wait_ms,
                                )
                            };
                            if let Some(ev) = dropped_ev {
                                self.events.emit(ev);
                            }
                        }
                        let restored = self.restore_parked_primary_and_drop_fallback();
                        if !retired_cleanly && !restored && !self.has_untried_routes() {
                            let mut st = lock_unpoison(&self.control.state_mu);
                            st.poisoned_reason = Some("all candidate routes failed".to_string());
                        }
                        return Err(SirenError::cancelled());
                    }
                    let (failed_is_dropped, emit_fell_back) = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        rt.worker = Some(w);
                        rt.route = candidate;
                        if explicit_route {
                            let has_parked = rt.parked_primary.is_some();
                            rt.secondary_is_explicit = has_parked;
                            rt.on_fallback = if has_parked {
                                false
                            } else {
                                self.is_below_preferred(&rt)
                            };
                            // Keep active_route_code unchanged on explicit route jobs (Draft 9).
                            (false, false)
                        } else {
                            let primary_still_alive = rt.parked_primary.is_some()
                                || (self.candidate_routes.contains(&Route::Npu)
                                    && !rt.failed_routes.contains(&Route::Npu));
                            rt.on_fallback = primary_still_alive && candidate != Route::Npu;
                            rt.secondary_is_explicit = false;
                            self.sync_active_route(&rt);
                            (
                                failed_route == Route::Npu
                                    && rt.failed_routes.contains(&Route::Npu),
                                candidate != failed_route,
                            )
                        }
                    };
                    // New route starts un-yielded; any pending yield_requested will be
                    // honored immediately on the next yield_and_cancel_gate iteration.
                    {
                        let mut st = lock_unpoison(&self.control.state_mu);
                        st.hardware_yielded = false;
                        st.yield_release_pending = false;
                        self.control.yield_cv.notify_all();
                        self.control.state_cv.notify_all();
                    }
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    res.route = candidate;
                    res.fell_back = true;
                    res.fallback_reason = if explicit_route {
                        HardwareReason::None
                    } else if failed_is_dropped {
                        HardwareReason::NpuFailed
                    } else if error.status == SirenStatus::NpuBusy {
                        HardwareReason::NpuBusy
                    } else {
                        HardwareReason::NpuFailed
                    };
                    if emit_fell_back {
                        self.events.emit(HardwareEvent {
                            event_type: HardwareEventType::FellBack,
                            route: candidate,
                            reason: res.fallback_reason,
                            waited_ms: res.hardware_wait_ms,
                            job,
                        });
                    }
                    log_info(&format!("fallback route={failed_route}->{candidate}"));
                    return Ok(());
                }
                ExecOutcome::Done(w, WorkerResp::Err(sr_err)) => {
                    if sr_err.status == SirenStatus::NpuBusy {
                        any_busy = true;
                        last_busy_err = Some(sr_err.clone());
                        log_npu_or_plain_warn(
                            &format!("fallback start/resume route={candidate} busy (temporary)"),
                            candidate,
                            sr_err.status,
                            &sr_err.message,
                        );
                        w.retire(candidate_timeout, &self.abandoned_mu);
                        continue;
                    }
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    log_npu_or_plain_warn(
                        &format!("fallback start/resume failed route={candidate}"),
                        candidate,
                        sr_err.status,
                        &sr_err.message,
                    );
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                }
                ExecOutcome::Done(w, _) => {
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    log_warn(&format!("fallback start/resume panicked route={candidate}"));
                    w.retire(candidate_timeout, &self.abandoned_mu);
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                }
                ExecOutcome::TimedOut => {
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    last_timeout = true;
                    log_warn(&format!(
                        "fallback start/resume timed out route={candidate}"
                    ));
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                    if cancel_applies(&lock_unpoison(&self.control.state_mu), job) {
                        let restored = self.restore_parked_primary_and_drop_fallback();
                        if !restored && !self.has_untried_routes() {
                            let mut st = lock_unpoison(&self.control.state_mu);
                            st.poisoned_reason = Some("all candidate routes failed".to_string());
                        }
                        return Err(SirenError::cancelled());
                    }
                }
                ExecOutcome::Exited => {
                    res.fallbacks = res.fallbacks.saturating_add(1);
                    log_warn(&format!(
                        "fallback worker exited during start/resume route={candidate}"
                    ));
                    let dropped_ev = {
                        let mut rt = lock_unpoison(&self.route_mu);
                        self.mark_route_failed(&mut rt, candidate, job, res.hardware_wait_ms)
                    };
                    if let Some(ev) = dropped_ev {
                        self.events.emit(ev);
                    }
                }
            }
        }
    }

    /// Cancels `job`, or the currently active job when `job == 0` (`CURRENT_JOB`).
    ///
    /// Safe no-op when idle. Never clears an active hardware yield.
    pub fn cancel(&self, job: i64) {
        let mut st = lock_unpoison(&self.control.state_mu);
        let mut changed = false;
        if st.speaking && (job == 0 || st.current_job == job) {
            let target_job = st.current_job;
            st.cancel_requested = true;
            if let Some(c) = st.active_canceller.as_ref() {
                c.cancel(target_job);
            }
            changed = true;
        }
        if !st.waiting_for_prepare.is_empty() {
            if job == 0 {
                let waiting: Vec<i64> = st.waiting_for_prepare.clone();
                for j in waiting {
                    st.cancelled_waiting_jobs.insert(j);
                }
                changed = true;
            } else if st.waiting_for_prepare.contains(&job) {
                st.cancelled_waiting_jobs.insert(job);
                changed = true;
            }
        }
        if changed {
            self.control.state_cv.notify_all();
            self.control.yield_cv.notify_all();
        }
    }

    pub fn yield_hardware(&self, timeout_ms: i32) -> SirenStatus {
        match self.yield_hardware_detailed(timeout_ms) {
            Ok(()) => SirenStatus::Ok,
            Err(err) => err.status,
        }
    }

    pub fn yield_hardware_detailed(&self, timeout_ms: i32) -> SirenResult<()> {
        if timeout_ms < 0 {
            return Err(SirenError::invalid_use("timeout_ms must be >= 0"));
        }
        let caller_id = thread::current().id();
        let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);

        // Inside the audio listener, only timeout_ms == 0 is allowed: request
        // the yield and return Timeout immediately without waiting for self.
        {
            let mut st = lock_unpoison(&self.control.state_mu);
            if st.in_audio_callback_thread == Some(caller_id) {
                if timeout_ms != 0 {
                    return Err(SirenError::invalid_use(
                        "cannot wait for yieldHardware inside audio listener; use timeoutMs = 0",
                    ));
                }
                if !st.hardware_yielded {
                    st.yield_timed_out = false;
                }
                st.yield_requested = true;
                self.control.state_cv.notify_all();
                return if st.unloading || st.hardware_yielded {
                    Ok(())
                } else {
                    Err(SirenError::timeout("yield requested from audio listener"))
                };
            }
        }

        loop {
            enum Action {
                ReturnOk,
                ReturnTimeout,
                DoIdleYield,
                Wait,
            }

            let action = {
                let mut st = lock_unpoison(&self.control.state_mu);
                if !st.hardware_yielded {
                    st.yield_timed_out = false;
                }
                st.yield_requested = true;
                self.control.state_cv.notify_all();

                if st.unloading || st.hardware_yielded {
                    Action::ReturnOk
                } else if !st.speaking && !st.hw_transitioning {
                    st.hw_transitioning = true;
                    Action::DoIdleYield
                } else if timeout_ms == 0 {
                    Action::ReturnTimeout
                } else {
                    Action::Wait
                }
            };

            match action {
                Action::ReturnOk => return Ok(()),
                Action::ReturnTimeout => {
                    return Err(SirenError::timeout("yield requested; release pending"));
                }
                Action::DoIdleYield => {
                    // Drop any idle temporary fallback worker within the remaining yield
                    // deadline and restore the parked primary before running idle yield.
                    let rem = deadline.saturating_duration_since(Instant::now());
                    self.restore_parked_primary_and_drop_fallback_with_timeout(Some(rem));
                    let released_route = self.executing_route();
                    let rem = deadline.saturating_duration_since(Instant::now());
                    let max_wait = if timeout_ms == 0 {
                        Some(Duration::ZERO)
                    } else {
                        Some(rem)
                    };
                    let result = if timeout_ms == 0 && released_route != Route::Npu {
                        InvokeYieldResult::Ok
                    } else {
                        self.invoke_model_yield(max_wait)
                    };
                    if matches!(result, InvokeYieldResult::Panicked) {
                        self.retire_current_route(true, 0, 0.0);
                    }
                    let has_untried = if matches!(
                        result,
                        InvokeYieldResult::TimedOut | InvokeYieldResult::Err(_)
                    ) {
                        self.has_untried_routes()
                    } else {
                        false
                    };
                    let (status, emit_yielded) = {
                        let mut st = lock_unpoison(&self.control.state_mu);
                        st.hw_transitioning = false;
                        let mut emit = false;
                        let res = match result {
                            InvokeYieldResult::Ok | InvokeYieldResult::NoWorker => {
                                if st.yield_requested && !st.unloading {
                                    let was_yielded = st.hardware_yielded;
                                    st.hardware_yielded = true;
                                    st.yield_release_pending = false;
                                    emit = !was_yielded;
                                } else {
                                    // resume_hardware() ran while idle yield was in flight.
                                    st.hardware_yielded = false;
                                    st.yield_release_pending = false;
                                    st.needs_idle_resume = true;
                                }
                                Ok(())
                            }
                            InvokeYieldResult::PendingRelease => {
                                st.hardware_yielded = false;
                                st.yield_release_pending = true;
                                Err(SirenError::timeout("idle yield release still pending"))
                            }
                            InvokeYieldResult::Err(err) => {
                                st.hardware_yielded = false;
                                st.yield_release_pending = true;
                                if self.auto_mode && has_untried {
                                    st.yield_timed_out = true;
                                } else {
                                    st.poisoned_reason =
                                        Some(format!("idle yield failed: {}", err.status.as_str()));
                                }
                                Err(err)
                            }
                            InvokeYieldResult::TimedOut => {
                                st.yield_release_pending = false;
                                if self.auto_mode && has_untried {
                                    st.hardware_yielded = true;
                                    st.yield_timed_out = true;
                                } else {
                                    st.hardware_yielded = false;
                                    st.poisoned_reason = Some("idle yield timed out".to_string());
                                }
                                Err(SirenError::timeout("idle yield timed out"))
                            }
                            InvokeYieldResult::Panicked | InvokeYieldResult::Exited => {
                                st.hardware_yielded = false;
                                st.yield_release_pending = false;
                                st.poisoned_reason = Some("idle yield panicked".to_string());
                                Err(SirenError::internal("idle yield panicked"))
                            }
                        };
                        self.control.state_cv.notify_all();
                        self.control.yield_cv.notify_all();
                        self.control.idle_cv.notify_all();
                        (res, emit)
                    };
                    if emit_yielded {
                        self.events.emit(HardwareEvent {
                            event_type: HardwareEventType::Yielded,
                            route: released_route,
                            reason: HardwareReason::AppRequest,
                            waited_ms: 0.0,
                            job: 0,
                        });
                    }
                    return status;
                }
                Action::Wait => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return Err(SirenError::timeout("yield wait timed out"));
                    }
                    let st = lock_unpoison(&self.control.state_mu);
                    let (st, wait_res) =
                        match self.control.yield_cv.wait_timeout_while(st, rem, |s| {
                            !s.unloading
                                && s.poisoned_reason.is_none()
                                && !s.hardware_yielded
                                && !s.yield_timed_out
                                && s.yield_requested
                                && (s.speaking || s.hw_transitioning)
                        }) {
                            Ok(v) => v,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    if let Some(ref reason) = st.poisoned_reason {
                        return Err(SirenError::hardware_failed(reason.clone()));
                    }
                    if st.yield_timed_out {
                        return Err(SirenError::timeout("yield timed out"));
                    }
                    if st.unloading || st.hardware_yielded || !st.yield_requested {
                        return Ok(());
                    }
                    if !st.speaking && !st.hw_transitioning {
                        continue;
                    }
                    if wait_res.timed_out() {
                        return Err(SirenError::timeout("yield wait timed out"));
                    }
                }
            }
        }
    }

    /// Clears any active hardware yield immediately without blocking.
    ///
    /// Safe to call from any thread, including inside the audio or hardware
    /// event listener. If the engine is idle and yielded, the model's latched
    /// yield flag is cleared lazily at the start of the next `speak()`.
    pub fn resume_hardware(&self) -> SirenStatus {
        let emit_job = {
            let mut st = lock_unpoison(&self.control.state_mu);
            let was_active = st.yield_requested || st.hardware_yielded;
            let current_job = st.current_job;
            let unloading = st.unloading;
            st.yield_requested = false;
            st.yield_timed_out = false;
            if !st.speaking
                && !st.hw_transitioning
                && (st.hardware_yielded || st.yield_release_pending)
            {
                st.hardware_yielded = false;
                st.yield_release_pending = false;
                st.needs_idle_resume = true;
            }
            self.control.state_cv.notify_all();
            self.control.yield_cv.notify_all();
            if was_active && !unloading {
                Some(current_job)
            } else {
                None
            }
        };
        if let Some(job) = emit_job {
            self.events.emit(HardwareEvent {
                event_type: HardwareEventType::Resumed,
                route: self.active_route(),
                reason: HardwareReason::AppRequest,
                waited_ms: 0.0,
                job,
            });
        }
        SirenStatus::Ok
    }

    pub fn shutdown(&self) {
        {
            let mut st = lock_unpoison(&self.control.state_mu);
            st.unloading = true;
            st.cancel_requested = true;
            if let Some(c) = st.active_canceller.as_ref() {
                c.cancel(st.current_job);
            }
            st.yield_requested = false;
            self.control.state_cv.notify_all();
            self.control.yield_cv.notify_all();
        }

        // Wait until any in-flight speak() or idle yield/resume finishes.
        // Healthy calls complete within their own deadlines; stuck calls
        // abandon their worker (keeping Model/Speech owned on the worker)
        // before returning.
        {
            let st = lock_unpoison(&self.control.state_mu);
            drop(self.control.idle_cv.wait_while(st, |s| {
                s.speaking || s.hw_transitioning || s.in_flight_calls > 0
            }));
        }

        self.retire_current_route(false, 0, 0.0);
        let parked = {
            let mut rt = lock_unpoison(&self.route_mu);
            rt.parked_primary.take()
        };
        if let Some((pr, pw)) = parked {
            let timeout = effective_timeout(pw.model_timeout(), pr, self.config.npu_call_timeout);
            pw.retire(timeout, &self.abandoned_mu);
        }
        drain_abandoned_threads(&self.abandoned_mu);
        // After shutdown() returns, no more hardware events can ever be delivered.
        self.events.shutdown();
    }

    /// Test-only helper to override how long a warm temporary fallback worker stays alive idle.
    #[cfg(any(test, feature = "test-family"))]
    pub fn set_fallback_idle_timeout(&self, timeout: Duration) {
        self.fallback_idle_timeout_ns
            .store(timeout.as_nanos() as u64, Ordering::Release);
    }

    /// Test-only helper to override how long an explicitly prepared/requested
    /// secondary route copy (GPU or CPU) stays alive idle.
    #[cfg(any(test, feature = "test-family"))]
    pub fn set_explicit_route_idle_timeout(&self, timeout: Duration) {
        self.explicit_route_idle_timeout_ns
            .store(timeout.as_nanos() as u64, Ordering::Release);
    }

    /// Test-only helper to override the minimum interval between mid-speak NPU
    /// re-promotion probes at sentence boundaries.
    #[cfg(any(test, feature = "test-family"))]
    pub fn set_mid_speak_promote_interval(&self, interval: Duration) {
        self.mid_speak_promote_interval_ns
            .store(interval.as_nanos() as u64, Ordering::Release);
    }

    /// Test-only helper returning `true` while a warm temporary fallback worker is live
    /// alongside a parked primary worker.
    #[cfg(any(test, feature = "test-family"))]
    pub fn is_fallback_worker_live(&self) -> bool {
        let rt = lock_unpoison(&self.route_mu);
        rt.parked_primary.is_some() && rt.worker.as_ref().is_some_and(|w| !w.is_idle_dropped())
    }

    /// Test-only helper to observe whether a yield request is currently pending.
    #[cfg(any(test, feature = "test-family"))]
    pub fn is_yield_requested(&self) -> bool {
        lock_unpoison(&self.control.state_mu).yield_requested
    }

    /// Test-only helper to observe whether a speak call currently holds the speaking slot.
    #[doc(hidden)]
    pub fn is_speaking(&self) -> bool {
        lock_unpoison(&self.control.state_mu).speaking
    }

    /// Test-only hook invoked right after `speaking = true` and before `yield_and_cancel_gate`.
    #[cfg(any(test, feature = "test-family"))]
    pub fn set_before_speak_gate_hook(&self, hook: Option<Arc<dyn Fn() + Send + Sync>>) {
        *lock_unpoison(&self.before_speak_gate_hook) = hook;
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn engine_is_send_and_sync() {
        assert_send_sync::<Engine>();
    }

    #[test]
    fn log_npu_or_plain_warn_restricts_detail_to_safe_npu_diagnostics() {
        let vtcm = "npu: VTCM/HMX contended status=0 vtcm=4194304 hmx_ok=0 hmx_step=8 hmx_rc=-1";
        let hex_busy = "hexagon: method=1 invoke busy rc=0x00000010";
        assert_eq!(
            format_npu_or_plain_warn("route=npu failed", Route::Npu, SirenStatus::NpuBusy, vtcm),
            format!(
                "route=npu failed status={} detail={vtcm}",
                SirenStatus::NpuBusy.as_str()
            )
        );
        assert_eq!(
            format_npu_or_plain_warn(
                "route=npu failed",
                Route::Npu,
                SirenStatus::NpuBusy,
                hex_busy
            ),
            format!(
                "route=npu failed status={} detail={hex_busy}",
                SirenStatus::NpuBusy.as_str()
            )
        );

        // Paths, non-NPU prefixes, arbitrary text, and non-NPU routes must omit detail=.
        let gguf_path = "/data/local/tmp/model.gguf: no such file";
        let skel_path = "hexagon: missing DSP skeleton '/vendor/dsp/libsiren-htp-v75.so'";
        let mixed_path = "npu: VTCM/HMX /vendor/dsp/libsiren-htp-v75.so";
        let win_path = "npu: failed C:\\tmp\\model.gguf";
        let spoken = "hello world sensitive spoken text";
        for bad in [gguf_path, skel_path, mixed_path, win_path, spoken, ""] {
            assert_eq!(
                format_npu_or_plain_warn(
                    "route=npu failed",
                    Route::Npu,
                    SirenStatus::HardwareFailed,
                    bad
                ),
                format!(
                    "route=npu failed status={}",
                    SirenStatus::HardwareFailed.as_str()
                ),
                "must exclude detail for {bad:?}"
            );
        }
        assert_eq!(
            format_npu_or_plain_warn("route=gpu failed", Route::Gpu, SirenStatus::NpuBusy, vtcm),
            format!("route=gpu failed status={}", SirenStatus::NpuBusy.as_str())
        );

        // Control chars become spaces and output is truncated to MAX_NPU_DIAG_CHARS.
        let long_ctrl = format!("npu: {}\n\t{}", "a".repeat(180), "b".repeat(20));
        let formatted = format_npu_or_plain_warn(
            "route=npu failed",
            Route::Npu,
            SirenStatus::NpuBusy,
            &long_ctrl,
        );
        let prefix = format!(
            "route=npu failed status={} detail=",
            SirenStatus::NpuBusy.as_str()
        );
        let detail = formatted.strip_prefix(&prefix).expect("detail present");
        assert_eq!(detail.chars().count(), MAX_NPU_DIAG_CHARS);
        assert!(!detail.chars().any(char::is_control));
    }
}
