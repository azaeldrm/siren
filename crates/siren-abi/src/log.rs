// Adapted from Roar (MIT)

use std::cell::Cell;
use std::ffi::{CString, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::types::{SIREN_LOG_INFO, SIREN_LOG_WARN, SirenLogFn};

struct LogState {
    func: Option<SirenLogFn>,
    user: usize,
    active_calls: usize,
}

// Rust statics never run `Drop`, so these primitives are never destroyed on process teardown.
static LOG_ENABLED: AtomicBool = AtomicBool::new(false);
static LOG_STATE: Mutex<LogState> = Mutex::new(LogState {
    func: None,
    user: 0,
    active_calls: 0,
});
static LOG_CV: Condvar = Condvar::new();

thread_local! {
    static IN_LOG_CB: Cell<bool> = const { Cell::new(false) };
}

#[inline]
pub fn log_enabled() -> bool {
    LOG_ENABLED.load(Ordering::Acquire)
}

pub fn log_line(level: i32, msg: &str) {
    if !log_enabled() {
        return;
    }
    let (func, user) = {
        let mut guard = match LOG_STATE.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let Some(f) = guard.func else {
            return;
        };
        guard.active_calls = guard.active_calls.saturating_add(1);
        (f, guard.user)
    };

    struct LogCallGuard {
        prev_in_cb: bool,
    }
    impl Drop for LogCallGuard {
        fn drop(&mut self) {
            IN_LOG_CB.with(|flag| flag.set(self.prev_in_cb));
            let mut guard = match LOG_STATE.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.active_calls = guard.active_calls.saturating_sub(1);
            if guard.active_calls == 0 {
                LOG_CV.notify_all();
            }
        }
    }
    let prev_in_cb = IN_LOG_CB.with(|flag| flag.replace(true));
    let _guard = LogCallGuard { prev_in_cb };

    let Ok(cstr) = CString::new(msg.replace('\0', " ")) else {
        return;
    };
    // SAFETY: Caller registered `func` and `user` as valid until replaced or cleared via
    // `siren_log_set`, which waits for `active_calls == 0` before returning;
    // `cstr` is a valid NUL-terminated string alive across the call.
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        func(level, cstr.as_ptr(), user as *mut c_void);
    }));
}

#[inline]
pub fn log_info(msg: &str) {
    if log_enabled() {
        log_line(SIREN_LOG_INFO, msg);
    }
}

#[inline]
pub fn log_warn(msg: &str) {
    if log_enabled() {
        log_line(SIREN_LOG_WARN, msg);
    }
}

/// Atomically install a default process-wide log callback only if no callback
/// is currently registered. Returns `true` if `func` was installed, or `false`
/// if an existing callback was left untouched.
///
/// Callers must pass a static callback valid for the process lifetime (ignoring `user`).
#[cfg_attr(not(any(target_os = "android", test)), allow(dead_code))]
pub(crate) fn install_default_log_sink(func: SirenLogFn) -> bool {
    let mut guard = match LOG_STATE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.func.is_some() {
        return false;
    }
    guard.func = Some(func);
    guard.user = 0;
    LOG_ENABLED.store(true, Ordering::Release);
    // Route engine logs through `log_line` so clearing the callback stops delivery
    // immediately even if an engine thread already cloned the sink Arc.
    let sink: siren_engine::log::LogSink = Arc::new(|level, line| {
        log_line(level as i32, line);
    });
    siren_engine::log::set_log_sink(Some(sink));
    true
}

/// Register or clear the process-wide log callback.
///
/// # Safety
/// `func`, if `Some`, must remain safe to invoke with `user` and a valid
/// NUL-terminated UTF-8 string until replaced or cleared with `None`.
/// `siren_log_set` waits for any in-flight callback on other threads to finish before returning
/// (unless called re-entrantly from inside the callback itself). Callers must still ensure
/// `user` and `func` remain valid until `siren_log_set(None, NULL)` returns (and across any
/// re-entrant invocation).
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: C ABI entry point; `func` may be null to disable logging, and panics are caught.
pub unsafe extern "C" fn siren_log_set(func: Option<SirenLogFn>, user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = match LOG_STATE.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.func = func;
        guard.user = user as usize;
        let enabled = func.is_some();
        LOG_ENABLED.store(enabled, Ordering::Release);
        if enabled {
            // Route engine logs through `log_line` so clearing the callback stops delivery
            // immediately even if an engine thread already cloned the sink Arc.
            let sink: siren_engine::log::LogSink = Arc::new(|level, line| {
                log_line(level as i32, line);
            });
            siren_engine::log::set_log_sink(Some(sink));
        } else {
            siren_engine::log::set_log_sink(None);
        }
        // Wait for any in-flight callback on another thread to finish before returning
        // so callers can safely free `user` after `siren_log_set(NULL, NULL)` returns.
        if !IN_LOG_CB.with(Cell::get) {
            while guard.active_calls > 0 {
                guard = match LOG_CV.wait(guard) {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use std::ffi::c_char;
    use std::ptr;
    use std::sync::atomic::AtomicUsize;

    use super::*;

    static TEST_LOG_MU: Mutex<()> = Mutex::new(());
    static DEFAULT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static CUSTOM_CALLS: AtomicUsize = AtomicUsize::new(0);

    // SAFETY: Test-only static `extern "C"` callback; ignores all pointer arguments.
    unsafe extern "C" fn default_cb(_level: i32, _line: *const c_char, _user: *mut c_void) {
        DEFAULT_CALLS.fetch_add(1, Ordering::AcqRel);
    }

    // SAFETY: Test-only static `extern "C"` callback; ignores all pointer arguments.
    unsafe extern "C" fn custom_cb(_level: i32, _line: *const c_char, _user: *mut c_void) {
        CUSTOM_CALLS.fetch_add(1, Ordering::AcqRel);
    }

    #[test]
    fn install_default_log_sink_only_sets_when_empty() {
        let _lock = TEST_LOG_MU.lock().unwrap_or_else(|e| e.into_inner());
        DEFAULT_CALLS.store(0, Ordering::Release);
        CUSTOM_CALLS.store(0, Ordering::Release);

        // SAFETY: Clearing the log sink with `None` and null user is always valid.
        unsafe { siren_log_set(None, ptr::null_mut()) };
        assert!(!log_enabled());

        assert!(install_default_log_sink(default_cb));
        assert!(log_enabled());
        log_info("default");
        assert_eq!(DEFAULT_CALLS.load(Ordering::Acquire), 1);
        assert_eq!(CUSTOM_CALLS.load(Ordering::Acquire), 0);

        // Calling again must not overwrite the currently registered sink.
        assert!(!install_default_log_sink(custom_cb));
        log_info("still default");
        assert_eq!(DEFAULT_CALLS.load(Ordering::Acquire), 2);
        assert_eq!(CUSTOM_CALLS.load(Ordering::Acquire), 0);

        // Installing a custom callback via `siren_log_set` must not be clobbered by default.
        // SAFETY: `custom_cb` is a static `extern "C"` callback ignoring `user`.
        unsafe { siren_log_set(Some(custom_cb), ptr::null_mut()) };
        assert!(!install_default_log_sink(default_cb));
        log_info("custom");
        assert_eq!(DEFAULT_CALLS.load(Ordering::Acquire), 2);
        assert_eq!(CUSTOM_CALLS.load(Ordering::Acquire), 1);

        // Clearing resets state cleanly for subsequent tests.
        // SAFETY: Clearing the log sink with `None` and null user is always valid.
        unsafe { siren_log_set(None, ptr::null_mut()) };
        assert!(!log_enabled());
    }
}
