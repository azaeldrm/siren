// SPDX-License-Identifier: MIT

//! Family-agnostic model traits, route types, progress snapshots, and abort signals.

use std::any::Any;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::cancel::Canceller;
use crate::error::{SirenError, SirenResult};
use crate::package::Package;

/// Execution route matching `siren_route` in `include/siren.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Route {
    Auto = 0,
    Npu = 1,
    Gpu = 2,
    Cpu = 3,
}

impl Route {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Npu => "npu",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }

    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Auto),
            1 => Some(Self::Npu),
            2 => Some(Self::Gpu),
            3 => Some(Self::Cpu),
            _ => None,
        }
    }

    pub const fn is_concrete(self) -> bool {
        !matches!(self, Self::Auto)
    }
}

impl fmt::Display for Route {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Hardware capabilities of the host device as seen by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phone {
    pub has_cpu: bool,
    pub has_gpu: bool,
    pub has_npu: bool,
    /// NPU architecture version (for example `75` for Hexagon v75, or `0` if unavailable).
    pub npu_arch: i32,
}

impl Default for Phone {
    fn default() -> Self {
        Self {
            has_cpu: true,
            has_gpu: false,
            has_npu: false,
            npu_arch: 0,
        }
    }
}

/// Cooperative abort signal shared between the engine and an opened route.
///
/// Triggered when a step times out or when the engine is shutting down so
/// cooperative routes can stop waiting and release resources promptly.
#[derive(Default)]
pub struct RouteAbortSignal {
    aborted: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

impl fmt::Debug for RouteAbortSignal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RouteAbortSignal")
            .field("aborted", &self.is_aborted())
            .finish()
    }
}

impl RouteAbortSignal {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn trigger(&self) {
        let _guard = match self.mu.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.aborted.store(true, Ordering::Release);
        self.cv.notify_all();
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    /// Waits up to `dur` for the abort signal to be triggered.
    ///
    /// Returns `true` if aborted, `false` if the timeout elapsed first.
    pub fn wait_timeout(&self, dur: Duration) -> bool {
        if self.is_aborted() {
            return true;
        }
        let guard = match self.mu.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let result = self
            .cv
            .wait_timeout_while(guard, dur, |_| !self.is_aborted());
        match result {
            Ok(_) => self.is_aborted(),
            Err(poisoned) => {
                let _ = poisoned.into_inner();
                self.is_aborted()
            }
        }
    }

    /// Blocks indefinitely until the abort signal is triggered.
    pub fn wait(&self) {
        if self.is_aborted() {
            return;
        }
        let guard = match self.mu.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        drop(self.cv.wait_while(guard, |_| !self.is_aborted()));
    }
}

/// Optional callback invoked when an NPU acquire enters its busy-wait loop.
#[derive(Clone)]
pub struct HardwareWaitHook(pub Arc<dyn Fn() + Send + Sync>);

impl HardwareWaitHook {
    pub fn call(&self) {
        (self.0)();
    }
}

impl fmt::Debug for HardwareWaitHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("HardwareWaitHook(..)")
    }
}

/// Route-specific configuration passed to [`Family::open`].
#[derive(Debug, Clone)]
pub struct RouteContext {
    pub route: Route,
    pub threads: i32,
    pub dsp_lib_dir: Option<PathBuf>,
    pub pipeline_cache_dir: Option<PathBuf>,
    pub low_priority: bool,
    pub call_timeout: Duration,
    /// Maximum wall-clock duration an NPU acquire may wait on contention.
    pub npu_wait_limit: Duration,
    /// Optional callback invoked once when an NPU acquire starts waiting on contention.
    pub on_npu_waiting: Option<HardwareWaitHook>,
    /// Optional cooperative abort hook triggered by the engine on open/call
    /// timeout or shutdown.
    ///
    /// Families with long-running `open` or `Speech::next` operations may poll
    /// [`RouteAbortSignal::is_aborted`] to release hardware and exit promptly;
    /// routes whose steps are already short and bounded may ignore it.
    pub abort_signal: Arc<RouteAbortSignal>,
}

/// Public voice metadata exposed by a loaded [`Model`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub language: String,
}

/// Public model metadata exposed by a loaded [`Model`].
#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub family: String,
    pub license: String,
    pub sample_rate: i32,
    pub min_speed: f32,
    pub max_speed: f32,
    pub default_voice: String,
    /// Rough load-peak RAM estimate in bytes for the loaded model on its load route (`0` if unknown).
    pub memory_bytes: u64,
    pub voices: Vec<Voice>,
}

impl ModelInfo {
    /// Builds a [`ModelInfo`] from validated package metadata and model audio/speed parameters.
    pub fn from_package(
        package: &Package,
        sample_rate: i32,
        min_speed: f32,
        max_speed: f32,
    ) -> Self {
        Self {
            id: package.id.clone(),
            name: package.name.clone(),
            family: package.family.clone(),
            license: package.license.clone(),
            sample_rate,
            min_speed,
            max_speed,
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
        }
    }

    pub fn find_voice(&self, id: &str) -> Option<&Voice> {
        self.voices.iter().find(|v| v.id == id)
    }

    /// Returns `true` when this model only supports a single fixed speaking speed.
    #[inline]
    pub fn is_fixed_speed(&self) -> bool {
        self.min_speed == self.max_speed
    }

    /// Validates `speed`: rejects non-finite, `<= 0.0`, or values outside
    /// `[min_speed, max_speed]` with `InvalidUse`.
    pub fn validate_speed(&self, speed: f32) -> SirenResult<()> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(SirenError::invalid_use(format!(
                "speed must be finite and > 0, got {speed}"
            )));
        }
        if speed < self.min_speed || speed > self.max_speed {
            return Err(SirenError::invalid_use(format!(
                "speed {speed} out of range [{}, {}]",
                self.min_speed, self.max_speed
            )));
        }
        Ok(())
    }
}

/// A single sentence slice paired with its UTF-8 byte range in the caller's text.
///
/// Its `Debug` implementation intentionally omits `text` to preserve privacy.
#[derive(Clone, PartialEq, Eq)]
pub struct Sentence {
    pub text: String,
    pub text_start: usize,
    pub text_end: usize,
    pub segment: i32,
}

impl fmt::Debug for Sentence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Sentence")
            .field("text_len", &self.text.len())
            .field("text_start", &self.text_start)
            .field("text_end", &self.text_end)
            .field("segment", &self.segment)
            .finish()
    }
}

/// Processor-independent speech progress snapshot kept in normal memory so
/// another route can continue mid-sentence with no word lost or repeated.
///
/// Its `Debug` implementation intentionally omits spoken text.
#[derive(Clone)]
pub struct Progress {
    pub family_id: String,
    pub sentence: Sentence,
    pub voice: Voice,
    pub speed: f32,
    pub samples_delivered: i64,
    pub state: Option<Arc<dyn Any + Send + Sync>>,
}

impl Progress {
    /// Downcasts the family-private state payload to concrete type `T`.
    pub fn state_as<T: Any + Send + Sync>(&self) -> Option<&T> {
        self.state.as_deref()?.downcast_ref::<T>()
    }
}

impl fmt::Debug for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Progress")
            .field("family_id", &self.family_id)
            .field("sentence", &self.sentence)
            .field("voice_id", &self.voice.id)
            .field("speed", &self.speed)
            .field("samples_delivered", &self.samples_delivered)
            .field("has_state", &self.state.is_some())
            .finish()
    }
}

/// Result kind of one bounded [`Speech::next`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind {
    More,
    Done,
}

/// Outcome of one successful [`Speech::next`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub kind: StepKind,
    pub unknown_symbols: i32,
}

impl Step {
    pub const fn more(unknown_symbols: i32) -> Self {
        Self {
            kind: StepKind::More,
            unknown_symbols,
        }
    }

    pub const fn done(unknown_symbols: i32) -> Self {
        Self {
            kind: StepKind::Done,
            unknown_symbols,
        }
    }
}

/// Sink that receives mono 16-bit PCM audio produced during [`Speech::next`].
///
/// The engine buffers samples emitted during a step and checks caller
/// cancellation between [`Speech::next`] calls, not inside `emit`.
pub trait AudioSink {
    /// Appends mono 16-bit PCM samples for the current step.
    fn emit(&mut self, samples: &[i16]);
}

/// Incremental synthesis state for one sentence on one route.
///
/// Owned (`'static + Send`) so timeout-guarded execution can safely run on a
/// dedicated per-route worker thread without borrowing the engine or model.
pub trait Speech: Send + 'static {
    /// Performs one bounded unit of work, writing PCM to `sink`.
    ///
    /// Cancellation waits for a running `next` call up to the route's own call
    /// deadline so a normal cancel never retires a healthy route. Families
    /// should aim for under 0.8 s per step (and at most 0.5 s on their
    /// first-choice route) so the 1 s cancel target is met comfortably.
    ///
    /// # Streaming Step-Limit Rule
    /// Autoregressive streaming families must enforce an upper bound on frames
    /// or steps per chunk so a run that never signals end-of-speech terminates.
    /// If a chunk hits its limit *before* any audio has been emitted for that
    /// chunk, the family may split the chunk and retry. Once any audio for the
    /// current chunk has already been emitted via `sink.emit`, the family must
    /// **not** retry-split the chunk (which would repeat spoken words); it must
    /// truncate the chunk cleanly and advance to the next chunk or finish.
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step>;

    /// Snapshots processor-independent progress in normal memory.
    fn progress(&self) -> Progress;
}

/// A model opened on one concrete execution route.
///
/// The engine owns each opened `Model` (and its active `Speech`) on a
/// dedicated per-route worker thread. Every call that may touch hardware
/// (`start`, `resume`, `Speech::next`, `on_yield`, `on_resume`, and dropping
/// `Speech` or `Model`) executes on that worker under the route's call
/// timeout (`Family::open` uses the longer open timeout).
pub trait Model: Send + 'static {
    /// Immutable metadata describing sample rate, voices, and speed bounds.
    fn info(&self) -> &ModelInfo;

    /// Begins synthesizing `sentence` with `voice` and `speed`.
    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>>;

    /// Optional lookahead hint supplying the next sentence in the same speak request
    /// so routes with independent host/accelerator stages can overlap host-side prep
    /// with accelerator execution. Implementations must discard any cached prefetch
    /// when `clear_lookahead` or `on_yield` is called, or when `start` receives a
    /// different sentence/voice/speed.
    fn set_next_sentence(&mut self, _sentence: Option<&Sentence>, _voice: &Voice, _speed: f32) {}

    /// Optional depth-2 lookahead hint supplying the text of the sentence after
    /// the next one in the same speak request. Implementations must discard any
    /// cached prefetch when `clear_lookahead` or `on_yield` is called, or when
    /// the voice or speed changes.
    fn set_next_next_sentence(&mut self, _text: Option<&str>, _voice_id: &str, _speed: f32) {}

    /// Discards any prefetched lookahead state (called on cancel, yield, or end of speak).
    fn clear_lookahead(&mut self) {}

    /// Optional cooperative per-job cancel signal supplied before `start`/`resume`
    /// so overlapped speculative work can abort promptly when the job is cancelled.
    /// Implementations should clear the signal when `None` is passed (on clear/yield).
    fn set_cancel_signal(&mut self, _canceller: Option<Arc<Canceller>>, _job: i64) {}

    /// Optional callback invoked once when an NPU acquire starts waiting on contention.
    fn set_waiting_hook(&mut self, _hook: Option<HardwareWaitHook>) {}

    /// Updates the configured wall-clock NPU busy-wait limit used by `on_speak_start`
    /// and `on_resume` when no per-call override is passed.
    fn set_npu_wait_limit(&mut self, _limit: Duration) {}

    /// Sets whether context-sensitive pronunciation rules apply to subsequent
    /// [`start`](Self::start), lookahead, and fallback calls. Families without
    /// pronunciation rules ignore this setting.
    fn set_pronunciation_rules(&mut self, _enabled: bool) {}

    /// Resumes synthesizing from a [`Progress`] snapshot produced by another route.
    ///
    /// # Resume Contract
    /// - **Continuity:** Must continue from the saved progress boundary with no
    ///   spoken words lost or repeated. Acoustic continuity is required across
    ///   heterogeneous routes (for example FP16 NPU/GPU falling back to FP32 CPU);
    ///   bit-for-bit identical PCM is only expected when both routes share
    ///   identical arithmetic.
    /// - **Missing payload guard:** If `progress.state` is `None` and
    ///   `progress.samples_delivered > 0`, `resume` must return
    ///   [`SirenStatus::InvalidUse`](crate::error::SirenStatus::InvalidUse)
    ///   rather than restarting from sample 0 and repeating audio.
    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>>;

    /// Built-in short (~1 s) text used for automatic speed checks on non-NPU routes.
    fn speed_test_text(&self) -> &str {
        "The quick brown fox jumps."
    }

    /// Optional hardware yield hook (called between `next` steps or while idle).
    fn on_yield(&mut self) -> SirenResult<()> {
        Ok(())
    }

    /// Optional bounded hardware yield hook. Backends waiting on a shared
    /// accelerator release may return `Err(SirenStatus::Timeout)` early without
    /// poisoning when the release is still in progress.
    fn on_yield_with_timeout(&mut self, _max_wait: Duration) -> SirenResult<()> {
        self.on_yield()
    }

    /// Optional hardware resume hook (called when resuming after yield).
    fn on_resume(&mut self) -> SirenResult<()> {
        Ok(())
    }

    /// Optional non-acquiring hook called when a speak exits after a resume
    /// cleared a pending yield without invoking [`on_resume`](Self::on_resume).
    ///
    /// Backends that latch an internal yielded flag should clear it here
    /// without acquiring hardware or blocking on busy resources.
    fn on_clear_yield_idle(&mut self) {}

    /// Optional hook called at the start of a speak request, before sentence 0.
    ///
    /// Backends that release shared hardware between jobs (such as NPU VTCM/HMX)
    /// re-acquire resources here so they stay warm across all sentences of one speak.
    fn on_speak_start(&mut self) -> SirenResult<()> {
        Ok(())
    }

    /// Optional variant of [`on_speak_start`](Self::on_speak_start) accepting a
    /// caller-supplied busy-wait cap (e.g. a single non-retrying probe try when
    /// a warm fallback route is already ready).
    fn on_speak_start_with_wait(&mut self, max_wait: Option<Duration>) -> SirenResult<()> {
        let _ = max_wait;
        self.on_speak_start()
    }

    /// Optional variant of [`on_speak_start_with_wait`](Self::on_speak_start_with_wait)
    /// specifying whether this attempt may count toward Rule 8's consecutive
    /// all-free busy-job counter (and promote a quick probe to the full wait limit).
    fn on_speak_start_with_options(
        &mut self,
        max_wait: Option<Duration>,
        allow_rule8_increment: bool,
    ) -> SirenResult<()> {
        let _ = allow_rule8_increment;
        self.on_speak_start_with_wait(max_wait)
    }

    /// Optional hook called when a speak request exits (done, cancelled, no speech, or failed).
    ///
    /// Backends that release shared hardware between jobs free it here while keeping
    /// sessions and DDR mappings warm for the next request.
    fn on_speak_end(&mut self) {}

    /// Optional per-call timeout override. `None` uses the engine default
    /// (3 s on NPU; no wrapper on other routes unless overridden).
    fn call_timeout(&self) -> Option<Duration> {
        None
    }
}

/// Compiled-in speech model family registered with the engine.
pub trait Family: Send + Sync + 'static {
    /// Stable family identifier matching `siren.json`'s `"family"` field.
    fn id(&self) -> &'static str;

    /// Validates package files, roles, and format versions without opening hardware.
    fn check(&self, package: &Package) -> SirenResult<()>;

    /// Returns concrete candidate routes ordered best-first for this package and device.
    fn routes(&self, package: &Package, phone: &Phone) -> Vec<Route>;

    /// Rough load-peak RAM used by one loaded copy of this package on `route` (0 if unknown).
    ///
    /// Reports the peak memory reached during load (including shared NPU/GPU driver buffers)
    /// from phone measurements rather than on-disk file sizes or post-warmup settled RSS, so
    /// apps can decide what fits together in memory.
    fn memory_bytes(&self, _package: &Package, _route: Route) -> u64 {
        0
    }

    /// Opens the model on the concrete route described by `ctx`.
    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>>;

    /// Opens the model on `ctx` with an optional busy-wait cap override for
    /// shared-accelerator contention (for example a single quick probe try when
    /// promoting back from an already-warm fallback route).
    fn open_with_busy_wait(
        &self,
        package: &Package,
        ctx: &RouteContext,
        busy_wait_override: Option<Duration>,
    ) -> SirenResult<Box<dyn Model>> {
        let _ = busy_wait_override;
        self.open(package, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_roundtrip_and_names() {
        let cases = [
            (Route::Auto, 0, "auto", false),
            (Route::Npu, 1, "npu", true),
            (Route::Gpu, 2, "gpu", true),
            (Route::Cpu, 3, "cpu", true),
        ];
        for (route, code, name, concrete) in cases {
            assert_eq!(route as i32, code);
            assert_eq!(Route::from_i32(code), Some(route));
            assert_eq!(route.as_str(), name);
            assert_eq!(route.to_string(), name);
            assert_eq!(route.is_concrete(), concrete);
        }
        assert_eq!(Route::from_i32(-1), None);
        assert_eq!(Route::from_i32(4), None);
    }

    #[test]
    fn abort_signal_wakes_waiter_promptly() {
        let sig = RouteAbortSignal::new();
        assert!(!sig.is_aborted());
        assert!(!sig.wait_timeout(Duration::from_millis(5)));

        let sig2 = Arc::clone(&sig);
        let handle = std::thread::spawn(move || {
            sig2.wait();
            sig2.is_aborted()
        });
        sig.trigger();
        assert!(handle.join().unwrap());
        assert!(sig.wait_timeout(Duration::from_millis(1)));
    }

    #[test]
    fn sentence_and_progress_debug_omit_spoken_text() {
        let secret = "top-secret-spoken-phrase";
        let sent = Sentence {
            text: secret.to_string(),
            text_start: 0,
            text_end: secret.len(),
            segment: 0,
        };
        let prog = Progress {
            family_id: "test".to_string(),
            sentence: sent.clone(),
            voice: Voice {
                id: "v1".to_string(),
                name: "Voice 1".to_string(),
                language: "en-US".to_string(),
            },
            speed: 1.0,
            samples_delivered: 160,
            state: Some(Arc::new(42usize)),
        };

        let s_dbg = format!("{sent:?}");
        let p_dbg = format!("{prog:?}");
        assert!(!s_dbg.contains(secret));
        assert!(!p_dbg.contains(secret));
        assert_eq!(prog.state_as::<usize>(), Some(&42usize));
        assert_eq!(prog.state_as::<String>(), None);
    }

    #[test]
    fn model_info_from_package_and_validate_speed() {
        use crate::error::SirenStatus;
        use crate::package::PackageVoice;
        use std::collections::{BTreeMap, BTreeSet};

        let pkg = Package {
            dir: PathBuf::from("/tmp/example"),
            format: 1,
            id: "demo-v1".to_string(),
            family: "demo".to_string(),
            name: "Demo Model".to_string(),
            license: "MIT".to_string(),
            languages: vec!["en-US".to_string()],
            default_voice: "v1".to_string(),
            files: BTreeMap::new(),
            optional_missing_files: BTreeSet::new(),
            voices: vec![PackageVoice {
                id: "v1".to_string(),
                name: "Voice 1".to_string(),
                language: "en-US".to_string(),
                file_role: None,
            }],
        };

        let fixed = ModelInfo::from_package(&pkg, 24_000, 1.0, 1.0);
        assert_eq!(fixed.id, "demo-v1");
        assert_eq!(fixed.family, "demo");
        assert_eq!(fixed.sample_rate, 24_000);
        assert_eq!(fixed.default_voice, "v1");
        assert_eq!(fixed.memory_bytes, 0);
        assert_eq!(fixed.voices.len(), 1);
        assert!(fixed.is_fixed_speed());
        assert!(fixed.validate_speed(1.0).is_ok());
        for bad in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                fixed.validate_speed(bad).unwrap_err().status,
                SirenStatus::InvalidUse
            );
        }
        for out_of_range in [0.9, 1.0 + 1e-6, 1.5] {
            assert_eq!(
                fixed.validate_speed(out_of_range).unwrap_err().status,
                SirenStatus::InvalidUse
            );
        }

        let variable = ModelInfo::from_package(&pkg, 24_000, 0.5, 2.0);
        assert!(!variable.is_fixed_speed());
        assert!(variable.validate_speed(0.5).is_ok());
        assert!(variable.validate_speed(2.0).is_ok());
        assert_eq!(
            variable.validate_speed(0.49).unwrap_err().status,
            SirenStatus::InvalidUse
        );
        assert_eq!(
            variable.validate_speed(2.01).unwrap_err().status,
            SirenStatus::InvalidUse
        );
    }
}
