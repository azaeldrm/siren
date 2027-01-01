// SPDX-License-Identifier: MIT

//! Safe, privacy-preserving engine logging hook.
//!
//! Callers must never pass spoken text or phonemes into log messages — only
//! statuses, routes, counts, durations, and timings.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Log severity matching `siren_log_level` in `include/siren.h`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    Info = 0,
    Warn = 1,
}

pub type LogSink = Arc<dyn Fn(LogLevel, &str) + Send + Sync>;

static LOG_ENABLED: AtomicBool = AtomicBool::new(false);
static LOG_SINK: Mutex<Option<LogSink>> = Mutex::new(None);

/// Installs or clears the process-wide engine log sink.
pub fn set_log_sink(sink: Option<LogSink>) {
    let mut guard = match LOG_SINK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let enabled = sink.is_some();
    *guard = sink;
    LOG_ENABLED.store(enabled, Ordering::Release);
}

#[inline]
pub fn log_enabled() -> bool {
    LOG_ENABLED.load(Ordering::Acquire)
}

/// Emits one log line if a log sink is registered. Never panics.
pub fn log_line(level: LogLevel, line: &str) {
    if !log_enabled() {
        return;
    }
    let sink = {
        let guard = match LOG_SINK.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clone()
    };
    if let Some(f) = sink {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            f(level, line);
        }));
    }
}

#[inline]
pub fn log_info(line: &str) {
    if log_enabled() {
        log_line(LogLevel::Info, line);
    }
}

#[inline]
pub fn log_warn(line: &str) {
    if log_enabled() {
        log_line(LogLevel::Warn, line);
    }
}
