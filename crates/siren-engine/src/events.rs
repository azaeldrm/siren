// SPDX-License-Identifier: MIT

//! Hardware lifecycle events and dedicated non-blocking FIFO dispatcher.
//!
//! Events are delivered strictly in emission order on a single engine-owned
//! thread with no engine locks held. A slow or panicking listener never delays
//! or breaks synthesis, and no event is ever delivered after
//! [`EventDispatcher::shutdown`] returns.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle, ThreadId};

use siren_core::family::Route;

use crate::log::log_warn;

/// Public hardware event kind matching `siren_hardware_event_type` in `include/siren.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareEventType {
    Yielded = 0,
    Resumed = 1,
    Waiting = 2,
    FellBack = 3,
    Returned = 4,
    NpuDropped = 5,
}

impl HardwareEventType {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Yielded => "YIELDED",
            Self::Resumed => "RESUMED",
            Self::Waiting => "WAITING",
            Self::FellBack => "FELL_BACK",
            Self::Returned => "RETURNED",
            Self::NpuDropped => "NPU_DROPPED",
        }
    }

    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::Yielded),
            1 => Some(Self::Resumed),
            2 => Some(Self::Waiting),
            3 => Some(Self::FellBack),
            4 => Some(Self::Returned),
            5 => Some(Self::NpuDropped),
            _ => None,
        }
    }
}

/// Public hardware event reason matching `siren_hardware_reason` in `include/siren.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HardwareReason {
    None = 0,
    NpuBusy = 1,
    NpuFailed = 2,
    NotSupported = 3,
    AppRequest = 4,
}

impl HardwareReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::NpuBusy => "NPU_BUSY",
            Self::NpuFailed => "NPU_FAILED",
            Self::NotSupported => "NOT_SUPPORTED",
            Self::AppRequest => "APP_REQUEST",
        }
    }

    pub const fn from_i32(value: i32) -> Option<Self> {
        match value {
            0 => Some(Self::None),
            1 => Some(Self::NpuBusy),
            2 => Some(Self::NpuFailed),
            3 => Some(Self::NotSupported),
            4 => Some(Self::AppRequest),
            _ => None,
        }
    }
}

/// One hardware lifecycle event delivered to a [`HardwareListener`].
///
/// Events never carry spoken text, phonemes, or audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareEvent {
    pub event_type: HardwareEventType,
    pub route: Route,
    pub reason: HardwareReason,
    pub waited_ms: f64,
    pub job: i64,
}

/// Callback invoked on the engine's dedicated event dispatcher thread.
pub type HardwareListener = Arc<dyn Fn(&HardwareEvent) + Send + Sync>;

#[inline]
fn lock_unpoison<T>(mu: &Mutex<T>) -> MutexGuard<'_, T> {
    match mu.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

struct DispatcherState {
    queue: VecDeque<HardwareEvent>,
    listener: Option<HardwareListener>,
    stopped: bool,
    in_callback: bool,
    dispatcher_thread: Option<ThreadId>,
}

struct DispatcherInner {
    mu: Mutex<DispatcherState>,
    cv: Condvar,
}

/// Single-threaded FIFO dispatcher for [`HardwareEvent`] notifications.
pub struct EventDispatcher {
    inner: Arc<DispatcherInner>,
    join_handle: Mutex<Option<JoinHandle<()>>>,
}

impl EventDispatcher {
    /// Creates and starts the dedicated dispatcher thread.
    pub fn new() -> Arc<Self> {
        let inner = Arc::new(DispatcherInner {
            mu: Mutex::new(DispatcherState {
                queue: VecDeque::new(),
                listener: None,
                stopped: false,
                in_callback: false,
                dispatcher_thread: None,
            }),
            cv: Condvar::new(),
        });
        let worker_inner = Arc::clone(&inner);
        let handle = match thread::Builder::new()
            .name("siren-events".to_string())
            .spawn(move || dispatcher_loop(worker_inner))
        {
            Ok(h) => {
                let mut st = lock_unpoison(&inner.mu);
                st.dispatcher_thread = Some(h.thread().id());
                Some(h)
            }
            Err(_) => {
                log_warn("failed to spawn hardware event dispatcher thread");
                let mut st = lock_unpoison(&inner.mu);
                st.stopped = true;
                None
            }
        };
        Arc::new(Self {
            inner,
            join_handle: Mutex::new(handle),
        })
    }

    /// Enqueues `event` in O(1) without blocking or invoking the listener.
    ///
    /// Dropped silently when no listener is registered or after [`shutdown`](Self::shutdown).
    pub fn emit(&self, event: HardwareEvent) {
        let mut st = lock_unpoison(&self.inner.mu);
        if st.stopped || st.listener.is_none() {
            return;
        }
        st.queue.push_back(event);
        self.inner.cv.notify_all();
    }

    /// Replaces the current listener.
    ///
    /// When called from a thread other than the dispatcher thread, waits until
    /// any in-flight callback (and drop of the previous listener clone) finishes
    /// before returning, so C/JNI callers can safely free user data immediately
    /// after this returns. Re-entrant calls from inside the listener update
    /// without waiting.
    pub fn set_listener(&self, listener: Option<HardwareListener>) {
        let caller = thread::current().id();
        let old = {
            let mut st = lock_unpoison(&self.inner.mu);
            let old = if st.stopped {
                st.listener.take()
            } else {
                std::mem::replace(&mut st.listener, listener)
            };
            if st.dispatcher_thread != Some(caller) && st.in_callback {
                let mut guard = st;
                while guard.in_callback {
                    guard = match self.inner.cv.wait(guard) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            }
            old
        };
        drop(old);
    }

    /// Stops the dispatcher, discards queued undelivered events, and joins the
    /// dispatcher thread (unless called from the dispatcher thread itself).
    ///
    /// After this returns, no more events can ever be delivered.
    pub fn shutdown(&self) {
        let caller = thread::current().id();
        {
            let mut st = lock_unpoison(&self.inner.mu);
            st.stopped = true;
            st.queue.clear();
            st.listener = None;
            self.inner.cv.notify_all();
        }
        let handle = {
            let mut jh = lock_unpoison(&self.join_handle);
            if jh.as_ref().is_some_and(|h| h.thread().id() == caller) {
                None
            } else {
                jh.take()
            }
        };
        if let Some(h) = handle {
            let _ = h.join();
        }
    }
}

impl Drop for EventDispatcher {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct CallbackExitGuard<'a> {
    inner: &'a DispatcherInner,
}

impl Drop for CallbackExitGuard<'_> {
    fn drop(&mut self) {
        let mut st = lock_unpoison(&self.inner.mu);
        st.in_callback = false;
        self.inner.cv.notify_all();
    }
}

fn dispatcher_loop(inner: Arc<DispatcherInner>) {
    {
        let mut st = lock_unpoison(&inner.mu);
        if st.dispatcher_thread.is_none() {
            st.dispatcher_thread = Some(thread::current().id());
        }
    }

    loop {
        let (event, listener) = {
            let mut st = lock_unpoison(&inner.mu);
            loop {
                if st.stopped {
                    st.queue.clear();
                    st.listener = None;
                    return;
                }
                if let Some(ev) = st.queue.pop_front() {
                    if let Some(listener) = st.listener.clone() {
                        st.in_callback = true;
                        break (ev, listener);
                    }
                    continue;
                }
                st = match inner.cv.wait(st) {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        };

        let guard = CallbackExitGuard { inner: &inner };
        let res = catch_unwind(AssertUnwindSafe(|| listener(&event)));
        // Drop the listener clone before clearing `in_callback` so callers of
        // `set_listener` observe full completion including closure drop.
        drop(listener);
        drop(guard);

        if res.is_err() {
            log_warn("hardware event listener panicked");
        }
    }
}
