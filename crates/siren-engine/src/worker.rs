// SPDX-License-Identifier: MIT

//! Dedicated long-lived per-route worker thread with full-lifecycle timeouts.
//!
//! Each opened route owns exactly one background thread that exclusively owns
//! `Box<dyn Model>` and `Option<Box<dyn Speech>>`. Every call that may touch
//! hardware (`Family::open`, metadata extraction, `start`, `resume`,
//! `Speech::next`, `Speech::progress`, `on_yield`, `on_resume`, and dropping
//! `Speech` or `Model`) executes on that worker thread with no engine locks
//! held and under a bounded timeout.
//!
//! `RouteWorker` has NO reference to engine control state (`Control` /
//! `state_mu` / `route_mu`). Its channel lock (`chan.mu`) and `abandoned_mu`
//! are independent leaf locks.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use siren_core::cancel::Canceller;
use siren_core::error::{SirenError, SirenResult};
use siren_core::family::{
    AudioSink, Family, HardwareWaitHook, Model, ModelInfo, Progress, Route, RouteAbortSignal,
    RouteContext, Sentence, Speech, Step, StepKind, Voice,
};
use siren_core::package::Package;
use siren_core::timing;

pub(crate) const SHUTDOWN_ABANDON_TIMEOUT: Duration = Duration::from_millis(500);

#[inline]
pub(crate) fn lock_unpoison<T>(mu: &Mutex<T>) -> MutexGuard<'_, T> {
    match mu.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct BufferSink {
    samples: Vec<i16>,
}

impl BufferSink {
    fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }
}

impl AudioSink for BufferSink {
    fn emit(&mut self, samples: &[i16]) {
        self.samples.extend_from_slice(samples);
    }
}

pub(crate) enum WorkerCmd {
    Start {
        sentence: Sentence,
        next_sentence: Option<Sentence>,
        next_next_text: Option<String>,
        voice: Voice,
        speed: f32,
        pronunciation_rules: bool,
        cancel_signal: Option<(Arc<Canceller>, i64)>,
    },
    Resume {
        progress: Progress,
        pronunciation_rules: bool,
        cancel_signal: Option<(Arc<Canceller>, i64)>,
    },
    Next,
    ClearSpeech,
    /// Drops the active `Speech` between consecutive sentences of the same speak
    /// request without discarding lookahead state prefetched for the next sentence.
    ClearSpeechKeepLookahead,
    Yield {
        max_wait: Option<Duration>,
    },
    ClearYieldIdle,
    ResumeHardware {
        cancel_signal: Option<(Arc<Canceller>, i64)>,
        waiting_hook: Option<HardwareWaitHook>,
    },
    PrepareSpeak {
        cancel_signal: Option<(Arc<Canceller>, i64)>,
        waiting_hook: Option<HardwareWaitHook>,
        max_wait: Option<Duration>,
        allow_rule8_increment: bool,
    },
    FinishSpeak,
    Shutdown,
}

pub(crate) enum WorkerResp {
    Started,
    Step {
        step: Step,
        samples: Vec<i16>,
        /// `None` when `step.kind == StepKind::Done`; otherwise the snapshot
        /// result (`Err(())` if `Speech::progress` panicked, in which case
        /// `speech` has already been dropped on the worker).
        progress: Option<Result<Progress, ()>>,
    },
    SpeechCleared,
    Yielded,
    YieldCleared,
    HardwareResumed,
    SpeakPrepared,
    SpeakFinished,
    ShutDown,
    Err(SirenError),
    Panicked(&'static str),
}

// The large `Done` variant is the normal hot-path outcome; keep it unboxed to
// avoid a heap allocation on every synthesis step.
#[allow(clippy::large_enum_variant)]
pub(crate) enum ExecOutcome {
    Done(RouteWorker, WorkerResp),
    /// The worker exceeded its deadline, has been marked abandoned, its
    /// `abort_signal` has been triggered, and its handle has been placed in
    /// `abandoned_mu`.
    TimedOut,
    /// The worker thread exited unexpectedly before producing a response.
    /// Its `JoinHandle` has already been joined.
    Exited,
}

struct CachedModelMeta {
    info: ModelInfo,
    speed_test_text: String,
    model_timeout: Option<Duration>,
}

enum OpenState {
    Pending,
    Ok(CachedModelMeta),
    Err(SirenError),
}

struct ChannelState {
    open: OpenState,
    cmd: Option<WorkerCmd>,
    resp: Option<WorkerResp>,
    idle_drop_deadline: Option<Instant>,
    idle_drop_restore_route: Option<(Arc<AtomicI32>, i32)>,
    idle_dropped: bool,
    abandoned: bool,
    exited: bool,
}

struct WorkerChannel {
    mu: Mutex<ChannelState>,
    cv: Condvar,
}

impl WorkerChannel {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            mu: Mutex::new(ChannelState {
                open: OpenState::Pending,
                cmd: None,
                resp: None,
                idle_drop_deadline: None,
                idle_drop_restore_route: None,
                idle_dropped: false,
                abandoned: false,
                exited: false,
            }),
            cv: Condvar::new(),
        })
    }
}

struct WorkerExitGuard {
    chan: Arc<WorkerChannel>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let mut st = lock_unpoison(&self.chan.mu);
        st.exited = true;
        self.chan.cv.notify_all();
    }
}

pub(crate) struct AbandonedWorker {
    handle: JoinHandle<()>,
    chan: Arc<WorkerChannel>,
    abort_signal: Arc<RouteAbortSignal>,
}

impl AbandonedWorker {
    fn is_exited(&self) -> bool {
        lock_unpoison(&self.chan.mu).exited
    }
}

pub(crate) struct RouteWorker {
    route: Route,
    info: ModelInfo,
    speed_test_text: String,
    model_timeout: Option<Duration>,
    abort_signal: Arc<RouteAbortSignal>,
    chan: Arc<WorkerChannel>,
    handle: Option<JoinHandle<()>>,
}

impl RouteWorker {
    #[allow(dead_code)]
    pub(crate) fn open(
        family: &Arc<dyn Family>,
        package: &Package,
        ctx: RouteContext,
        open_timeout: Option<Duration>,
        abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    ) -> SirenResult<Self> {
        Self::open_with_wait(family, package, ctx, None, open_timeout, abandoned_mu)
    }

    pub(crate) fn open_with_wait(
        family: &Arc<dyn Family>,
        package: &Package,
        ctx: RouteContext,
        busy_wait_override: Option<Duration>,
        open_timeout: Option<Duration>,
        abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    ) -> SirenResult<Self> {
        let route = ctx.route;
        let abort_signal = Arc::clone(&ctx.abort_signal);
        let chan = WorkerChannel::new();

        let worker_family = Arc::clone(family);
        let worker_pkg = package.clone();
        let worker_chan = Arc::clone(&chan);

        let handle = thread::Builder::new()
            .spawn(move || {
                worker_thread_main(
                    worker_family,
                    worker_pkg,
                    ctx,
                    busy_wait_override,
                    worker_chan,
                );
            })
            .map_err(|_| SirenError::internal("failed to spawn route worker thread"))?;

        let timed_out = {
            let st = lock_unpoison(&chan.mu);
            let st = match open_timeout {
                Some(dur) => {
                    match chan.cv.wait_timeout_while(st, dur, |s| {
                        matches!(s.open, OpenState::Pending) && !s.exited
                    }) {
                        Ok((g, _)) => g,
                        Err(poisoned) => poisoned.into_inner().0,
                    }
                }
                None => match chan
                    .cv
                    .wait_while(st, |s| matches!(s.open, OpenState::Pending) && !s.exited)
                {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                },
            };

            let mut st = st;
            if matches!(st.open, OpenState::Pending) && !st.exited {
                st.abandoned = true;
                chan.cv.notify_all();
                true
            } else {
                false
            }
        };

        if timed_out {
            abort_signal.trigger();
            push_abandoned(
                abandoned_mu,
                AbandonedWorker {
                    handle,
                    chan,
                    abort_signal,
                },
            );
            return Err(SirenError::timeout(format!("{route} open timed out")));
        }

        let open_state = {
            let mut st = lock_unpoison(&chan.mu);
            std::mem::replace(&mut st.open, OpenState::Pending)
        };

        match open_state {
            OpenState::Ok(meta) => Ok(Self {
                route,
                info: meta.info,
                speed_test_text: meta.speed_test_text,
                model_timeout: meta.model_timeout,
                abort_signal,
                chan,
                handle: Some(handle),
            }),
            OpenState::Err(err) => {
                let _ = handle.join();
                Err(err)
            }
            OpenState::Pending => {
                let _ = handle.join();
                Err(SirenError::internal(
                    "route open worker exited unexpectedly",
                ))
            }
        }
    }

    #[inline]
    pub(crate) fn route(&self) -> Route {
        self.route
    }

    #[inline]
    pub(crate) fn info(&self) -> &ModelInfo {
        &self.info
    }

    #[inline]
    pub(crate) fn speed_test_text(&self) -> &str {
        &self.speed_test_text
    }

    #[inline]
    pub(crate) fn model_timeout(&self) -> Option<Duration> {
        self.model_timeout
    }

    /// Arms a timed idle drop on this worker's existing thread. When `timeout`
    /// elapses with no incoming command, the thread exits and drops `Model`
    /// immediately (freeing route memory without touching any other route).
    /// When `restore_route` is provided, the shared atomic route code is updated
    /// atomically as `idle_dropped` flips to `true`.
    pub(crate) fn arm_idle_drop(
        &self,
        timeout: Duration,
        restore_route: Option<(Arc<AtomicI32>, Route)>,
    ) {
        let mut st = lock_unpoison(&self.chan.mu);
        if !st.abandoned && !st.exited && !st.idle_dropped {
            st.idle_drop_deadline = Some(Instant::now() + timeout);
            st.idle_drop_restore_route = restore_route.map(|(atom, route)| (atom, route as i32));
            self.chan.cv.notify_all();
        }
    }

    /// Cancels any armed idle drop timer. Returns `true` if the worker is still
    /// alive, or `false` if it already timed out and began exiting.
    pub(crate) fn disarm_idle_drop(&self) -> bool {
        let mut st = lock_unpoison(&self.chan.mu);
        st.idle_drop_deadline = None;
        st.idle_drop_restore_route = None;
        !st.idle_dropped && !st.abandoned && !st.exited
    }

    /// Returns `true` once the worker thread decided to exit due to idle timeout.
    pub(crate) fn is_idle_dropped(&self) -> bool {
        lock_unpoison(&self.chan.mu).idle_dropped
    }

    /// Triggers `abort_signal` and waits up to `timeout` (or
    /// `SHUTDOWN_ABANDON_TIMEOUT` when `None`) for the worker thread to exit.
    /// Returns `true` if the thread exited and was joined, or `false` if it was
    /// abandoned to `abandoned_mu`.
    pub(crate) fn reap_or_abandon(
        mut self,
        timeout: Option<Duration>,
        abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    ) -> bool {
        self.abort_signal.trigger();
        let wait = timeout.unwrap_or(SHUTDOWN_ABANDON_TIMEOUT);
        let exited = {
            let mut st = lock_unpoison(&self.chan.mu);
            if !st.exited && !wait.is_zero() {
                st = match self.chan.cv.wait_timeout_while(st, wait, |s| !s.exited) {
                    Ok((g, _)) => g,
                    Err(poisoned) => poisoned.into_inner().0,
                };
            }
            if st.exited {
                true
            } else {
                st.abandoned = true;
                self.chan.cv.notify_all();
                false
            }
        };
        if exited {
            self.join_handle();
            return true;
        }
        if let Some(handle) = self.handle.take() {
            let chan = Arc::clone(&self.chan);
            let abort_signal = Arc::clone(&self.abort_signal);
            push_abandoned(
                abandoned_mu,
                AbandonedWorker {
                    handle,
                    chan,
                    abort_signal,
                },
            );
        }
        false
    }

    pub(crate) fn exec(
        mut self,
        cmd: WorkerCmd,
        timeout: Option<Duration>,
        abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    ) -> ExecOutcome {
        {
            let mut st = lock_unpoison(&self.chan.mu);
            if st.exited {
                drop(st);
                self.join_handle();
                return ExecOutcome::Exited;
            }
            if st.idle_dropped {
                drop(st);
                let wait = Some(timeout.unwrap_or(SHUTDOWN_ABANDON_TIMEOUT));
                return if self.reap_or_abandon(wait, abandoned_mu) {
                    ExecOutcome::Exited
                } else {
                    ExecOutcome::TimedOut
                };
            }
            st.idle_drop_deadline = None;
            st.idle_drop_restore_route = None;
            st.resp = None;
            st.cmd = Some(cmd);
            self.chan.cv.notify_all();
        }

        let outcome = {
            let st = lock_unpoison(&self.chan.mu);
            let mut st = match timeout {
                Some(dur) => match self
                    .chan
                    .cv
                    .wait_timeout_while(st, dur, |s| s.resp.is_none() && !s.exited)
                {
                    Ok((g, _)) => g,
                    Err(poisoned) => poisoned.into_inner().0,
                },
                None => match self
                    .chan
                    .cv
                    .wait_while(st, |s| s.resp.is_none() && !s.exited)
                {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                },
            };

            if let Some(resp) = st.resp.take() {
                Ok(resp)
            } else if st.exited {
                Err(false)
            } else {
                st.abandoned = true;
                self.chan.cv.notify_all();
                Err(true)
            }
        };

        match outcome {
            Ok(resp) => ExecOutcome::Done(self, resp),
            Err(false) => {
                self.join_handle();
                ExecOutcome::Exited
            }
            Err(true) => {
                self.abort_signal.trigger();
                if let Some(handle) = self.handle.take() {
                    let chan = Arc::clone(&self.chan);
                    let abort_signal = Arc::clone(&self.abort_signal);
                    push_abandoned(
                        abandoned_mu,
                        AbandonedWorker {
                            handle,
                            chan,
                            abort_signal,
                        },
                    );
                }
                ExecOutcome::TimedOut
            }
        }
    }

    /// Shuts down the worker thread and returns `true` on clean exit, or
    /// `false` if `Shutdown` timed out (abandoned) or exited unexpectedly.
    pub(crate) fn retire(
        self,
        timeout: Option<Duration>,
        abandoned_mu: &Mutex<Vec<AbandonedWorker>>,
    ) -> bool {
        match self.exec(WorkerCmd::Shutdown, timeout, abandoned_mu) {
            ExecOutcome::Done(mut worker, _) => {
                worker.join_handle();
                true
            }
            ExecOutcome::TimedOut | ExecOutcome::Exited => false,
        }
    }

    fn join_handle(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for RouteWorker {
    fn drop(&mut self) {
        // Safety net if a RouteWorker is ever dropped directly without retire().
        if let Some(handle) = self.handle.take() {
            {
                let mut st = lock_unpoison(&self.chan.mu);
                st.abandoned = true;
                self.chan.cv.notify_all();
            }
            self.abort_signal.trigger();
            drop(handle);
        }
    }
}

fn worker_thread_main(
    family: Arc<dyn Family>,
    package: Package,
    ctx: RouteContext,
    busy_wait_override: Option<Duration>,
    chan: Arc<WorkerChannel>,
) {
    let _exit_guard = WorkerExitGuard {
        chan: Arc::clone(&chan),
    };

    let open_res = catch_unwind(AssertUnwindSafe(|| match busy_wait_override {
        Some(wait) => family.open_with_busy_wait(&package, &ctx, Some(wait)),
        None => family.open(&package, &ctx),
    }));
    let model = match open_res {
        Ok(Ok(m)) => m,
        Ok(Err(err)) => {
            let mut st = lock_unpoison(&chan.mu);
            st.open = OpenState::Err(err);
            chan.cv.notify_all();
            return;
        }
        Err(_) => {
            let mut st = lock_unpoison(&chan.mu);
            st.open = OpenState::Err(SirenError::internal("route open panicked"));
            chan.cv.notify_all();
            return;
        }
    };

    let meta_res = catch_unwind(AssertUnwindSafe(|| {
        let info = model.info().clone();
        let speed_test_text = model.speed_test_text().to_string();
        let model_timeout = model.call_timeout();
        CachedModelMeta {
            info,
            speed_test_text,
            model_timeout,
        }
    }));

    let meta = match meta_res {
        Ok(m) => m,
        Err(_) => {
            let _ = catch_unwind(AssertUnwindSafe(|| drop(model)));
            let mut st = lock_unpoison(&chan.mu);
            st.open = OpenState::Err(SirenError::internal("route metadata panicked"));
            chan.cv.notify_all();
            return;
        }
    };

    let mut model = Some(model);
    let mut speech: Option<Box<dyn Speech>> = None;

    {
        let mut st = lock_unpoison(&chan.mu);
        if st.abandoned {
            drop(st);
            let _ = catch_unwind(AssertUnwindSafe(|| drop(model.take())));
            return;
        }
        st.open = OpenState::Ok(meta);
        chan.cv.notify_all();
    }

    loop {
        let (cmd, idle_drop_fired) = {
            let mut st = lock_unpoison(&chan.mu);
            loop {
                if st.abandoned {
                    break (None, false);
                }
                if let Some(c) = st.cmd.take() {
                    st.idle_drop_deadline = None;
                    st.idle_drop_restore_route = None;
                    break (Some(c), false);
                }
                if let Some(dl) = st.idle_drop_deadline {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        st.idle_dropped = true;
                        st.idle_drop_deadline = None;
                        st.abandoned = true;
                        if let Some((atom, code)) = st.idle_drop_restore_route.take() {
                            atom.store(code, Ordering::Release);
                        }
                        break (None, true);
                    }
                    st = match chan.cv.wait_timeout(st, rem) {
                        Ok((g, _)) => g,
                        Err(poisoned) => poisoned.into_inner().0,
                    };
                } else {
                    st = match chan.cv.wait(st) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
        };

        let Some(cmd) = cmd else {
            if idle_drop_fired {
                ctx.abort_signal.trigger();
            }
            break;
        };

        let (resp, should_exit) = run_worker_cmd(&mut model, &mut speech, cmd);
        let abandoned = {
            let mut st = lock_unpoison(&chan.mu);
            if st.abandoned {
                true
            } else {
                st.resp = Some(resp);
                chan.cv.notify_all();
                false
            }
        };
        if abandoned || should_exit {
            break;
        }
    }

    // Ensure any lingering speech and model are dropped inside catch_unwind
    // on this worker thread before marking `exited = true`.
    if let Some(s) = speech.take() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(s)));
    }
    if let Some(m) = model.take() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(m)));
    }
}

fn run_worker_cmd(
    model: &mut Option<Box<dyn Model>>,
    speech: &mut Option<Box<dyn Speech>>,
    cmd: WorkerCmd,
) -> (WorkerResp, bool) {
    match cmd {
        WorkerCmd::Start {
            sentence,
            next_sentence,
            next_next_text,
            voice,
            speed,
            pronunciation_rules,
            cancel_signal,
        } => {
            if let Some(prev) = speech.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(prev)));
            }
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::Err(SirenError::internal("route closed")), false);
            };
            match catch_unwind(AssertUnwindSafe(|| {
                m.set_pronunciation_rules(pronunciation_rules);
                let (canceller, job) = match cancel_signal {
                    Some((c, j)) => (Some(c), j),
                    None => (None, 0),
                };
                m.set_cancel_signal(canceller, job);
                m.set_next_sentence(next_sentence.as_ref(), &voice, speed);
                m.set_next_next_sentence(next_next_text.as_deref(), &voice.id, speed);
                m.start(&sentence, &voice, speed)
            })) {
                Ok(Ok(s)) => {
                    *speech = Some(s);
                    (WorkerResp::Started, false)
                }
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => (WorkerResp::Panicked("start panicked"), false),
            }
        }
        WorkerCmd::Resume {
            progress,
            pronunciation_rules,
            cancel_signal,
        } => {
            if let Some(prev) = speech.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(prev)));
            }
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::Err(SirenError::internal("route closed")), false);
            };
            match catch_unwind(AssertUnwindSafe(|| {
                m.set_pronunciation_rules(pronunciation_rules);
                let (canceller, job) = match cancel_signal {
                    Some((c, j)) => (Some(c), j),
                    None => (None, 0),
                };
                m.set_cancel_signal(canceller, job);
                m.clear_lookahead();
                m.resume(&progress)
            })) {
                Ok(Ok(s)) => {
                    *speech = Some(s);
                    (WorkerResp::Started, false)
                }
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => (WorkerResp::Panicked("resume panicked"), false),
            }
        }
        WorkerCmd::Next => {
            let Some(s) = speech.as_deref_mut() else {
                return (
                    WorkerResp::Err(SirenError::internal("no active speech")),
                    false,
                );
            };
            let mut sink = BufferSink::new();
            let step_t0 = timing::is_enabled().then(Instant::now);
            let step_res = catch_unwind(AssertUnwindSafe(|| s.next(&mut sink)));
            if let Some(t0) = step_t0 {
                timing::record(
                    "speech_step",
                    t0.elapsed().as_secs_f64() * 1000.0,
                    0.0,
                    sink.samples.len(),
                );
            }
            match step_res {
                Ok(Ok(step)) => {
                    if step.kind == StepKind::More {
                        match catch_unwind(AssertUnwindSafe(|| s.progress())) {
                            Ok(prog) => (
                                WorkerResp::Step {
                                    step,
                                    samples: sink.samples,
                                    progress: Some(Ok(prog)),
                                },
                                false,
                            ),
                            Err(_) => {
                                if let Some(bad) = speech.take() {
                                    let _ = catch_unwind(AssertUnwindSafe(|| drop(bad)));
                                }
                                (
                                    WorkerResp::Step {
                                        step,
                                        samples: Vec::new(),
                                        progress: Some(Err(())),
                                    },
                                    false,
                                )
                            }
                        }
                    } else {
                        (
                            WorkerResp::Step {
                                step,
                                samples: sink.samples,
                                progress: None,
                            },
                            false,
                        )
                    }
                }
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => {
                    if let Some(bad) = speech.take() {
                        let _ = catch_unwind(AssertUnwindSafe(|| drop(bad)));
                    }
                    (WorkerResp::Panicked("step panicked"), false)
                }
            }
        }
        WorkerCmd::ClearSpeech => {
            if let Some(s) = speech.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(s)));
            }
            if let Some(m) = model.as_deref_mut() {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    m.set_cancel_signal(None, 0);
                    m.clear_lookahead();
                }));
            }
            (WorkerResp::SpeechCleared, false)
        }
        WorkerCmd::ClearSpeechKeepLookahead => {
            if let Some(s) = speech.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(s)));
            }
            (WorkerResp::SpeechCleared, false)
        }
        WorkerCmd::Yield { max_wait } => {
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::Yielded, false);
            };
            match catch_unwind(AssertUnwindSafe(|| {
                m.set_cancel_signal(None, 0);
                m.clear_lookahead();
                match max_wait {
                    Some(w) => m.on_yield_with_timeout(w),
                    None => m.on_yield(),
                }
            })) {
                Ok(Ok(())) => (WorkerResp::Yielded, false),
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => (WorkerResp::Panicked("on_yield panicked"), false),
            }
        }
        WorkerCmd::ClearYieldIdle => {
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::YieldCleared, false);
            };
            match catch_unwind(AssertUnwindSafe(|| m.on_clear_yield_idle())) {
                Ok(()) => (WorkerResp::YieldCleared, false),
                Err(_) => (WorkerResp::Panicked("on_clear_yield_idle panicked"), false),
            }
        }
        WorkerCmd::ResumeHardware {
            cancel_signal,
            waiting_hook,
        } => {
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::HardwareResumed, false);
            };
            match catch_unwind(AssertUnwindSafe(|| {
                let (canceller, job) = match cancel_signal {
                    Some((c, j)) => (Some(c), j),
                    None => (None, 0),
                };
                m.set_cancel_signal(canceller, job);
                m.set_waiting_hook(waiting_hook);
                let res = m.on_resume();
                m.set_waiting_hook(None);
                res
            })) {
                Ok(Ok(())) => (WorkerResp::HardwareResumed, false),
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => (WorkerResp::Panicked("on_resume panicked"), false),
            }
        }
        WorkerCmd::PrepareSpeak {
            cancel_signal,
            waiting_hook,
            max_wait,
            allow_rule8_increment,
        } => {
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::SpeakPrepared, false);
            };
            match catch_unwind(AssertUnwindSafe(|| {
                let (canceller, job) = match cancel_signal {
                    Some((c, j)) => (Some(c), j),
                    None => (None, 0),
                };
                m.set_cancel_signal(canceller, job);
                m.set_waiting_hook(waiting_hook);
                let res = m.on_speak_start_with_options(max_wait, allow_rule8_increment);
                m.set_waiting_hook(None);
                res
            })) {
                Ok(Ok(())) => (WorkerResp::SpeakPrepared, false),
                Ok(Err(err)) => (WorkerResp::Err(err), false),
                Err(_) => (WorkerResp::Panicked("on_speak_start panicked"), false),
            }
        }
        WorkerCmd::FinishSpeak => {
            let Some(m) = model.as_deref_mut() else {
                return (WorkerResp::SpeakFinished, false);
            };
            match catch_unwind(AssertUnwindSafe(|| m.on_speak_end())) {
                Ok(()) => (WorkerResp::SpeakFinished, false),
                Err(_) => (WorkerResp::Panicked("on_speak_end panicked"), false),
            }
        }
        WorkerCmd::Shutdown => {
            if let Some(s) = speech.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| drop(s)));
            }
            if let Some(mut m) = model.take() {
                let _ = catch_unwind(AssertUnwindSafe(|| {
                    m.clear_lookahead();
                    drop(m);
                }));
            }
            (WorkerResp::ShutDown, true)
        }
    }
}

fn push_abandoned(abandoned_mu: &Mutex<Vec<AbandonedWorker>>, worker: AbandonedWorker) {
    reap_finished_abandoned(abandoned_mu);
    let mut guard = lock_unpoison(abandoned_mu);
    guard.push(worker);
}

pub(crate) fn reap_finished_abandoned(abandoned_mu: &Mutex<Vec<AbandonedWorker>>) {
    let finished = {
        let mut guard = lock_unpoison(abandoned_mu);
        let mut done = Vec::new();
        let mut i = 0;
        while i < guard.len() {
            if guard[i].is_exited() {
                done.push(guard.swap_remove(i));
            } else {
                i += 1;
            }
        }
        done
    };
    for w in finished {
        let _ = w.handle.join();
    }
}

pub(crate) fn drain_abandoned_threads(abandoned_mu: &Mutex<Vec<AbandonedWorker>>) {
    let workers = {
        let mut guard = lock_unpoison(abandoned_mu);
        std::mem::take(&mut *guard)
    };
    if workers.is_empty() {
        return;
    }
    for w in &workers {
        w.abort_signal.trigger();
    }
    let deadline = Instant::now() + SHUTDOWN_ABANDON_TIMEOUT;
    for w in workers {
        let exited = {
            let st = lock_unpoison(&w.chan.mu);
            if st.exited {
                true
            } else {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    false
                } else {
                    match w.chan.cv.wait_timeout_while(st, rem, |s| !s.exited) {
                        Ok((g, _)) => g.exited,
                        Err(poisoned) => poisoned.into_inner().0.exited,
                    }
                }
            }
        };
        if exited {
            let _ = w.handle.join();
        }
        // If still hung past SHUTDOWN_ABANDON_TIMEOUT, detach JoinHandle so
        // load()/shutdown() always return in bounded time.
    }
}
