// SPDX-License-Identifier: MIT

//! Optional, family-agnostic stage timing observer for profiling and benchmarks.
//!
//! When no observer is installed (the default), [`is_enabled`] performs a single
//! relaxed atomic load so synthesis incurs zero overhead. Observers receive only
//! static stage labels, millisecond durations, and numeric counts — never spoken
//! text or phonemes.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Callback invoked with `(stage, wall_ms, dsp_ms, count)` when timing is enabled.
pub type TimingObserver = fn(&str, f64, f64, usize);

/// One per-op timing record emitted by a batched hardware stage when op-level profiling is enabled.
/// Contains only static stage/op labels, numeric shapes/flags, and elapsed microseconds.
#[derive(Debug, Clone, Copy)]
pub struct OpTimingRecord<'a> {
    pub stage: &'a str,
    pub index: usize,
    pub op: u32,
    pub op_name: &'a str,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub kernel: u32,
    pub stride: u32,
    pub dilation: u32,
    pub flags: u32,
    pub elapsed_us: u32,
}

/// Callback invoked for each op in a hardware batch when op-level timing is enabled.
pub type OpTimingObserver = fn(&OpTimingRecord<'_>);

/// One span on the unified monotonic CPU+GPU timeline.
/// Contains only static stage/track labels, monotonic millisecond timestamps,
/// hardware GPU duration, and numeric counts — never spoken text or phonemes.
#[derive(Debug, Clone, Copy)]
pub struct TimelineSpan<'a> {
    pub label: &'a str,
    pub track: &'a str, // e.g. "cpu_main", "cpu_bg", "gpu_lock", "gpu_submit"
    pub t0_ms: f64,     // ms since timeline epoch (Instant::now())
    pub t1_ms: f64,     // ms since timeline epoch
    pub hw_ms: f64,     // GPU hardware timestamp duration (0.0 for CPU spans)
    pub count: usize,   // frames/tokens/dispatches/bytes
}

/// Callback invoked for each span when unified timeline tracing is enabled.
pub type TimelineObserver = fn(&TimelineSpan<'_>);

static ENABLED: AtomicBool = AtomicBool::new(false);
static OBSERVER: Mutex<Option<TimingObserver>> = Mutex::new(None);
static OP_ENABLED: AtomicBool = AtomicBool::new(false);
static OP_OBSERVER: Mutex<Option<OpTimingObserver>> = Mutex::new(None);
static TIMELINE_ENABLED: AtomicBool = AtomicBool::new(false);
static TIMELINE_OBSERVER: Mutex<Option<TimelineObserver>> = Mutex::new(None);
static TIMELINE_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Installs or clears the process-wide stage timing observer.
pub fn set_observer(cb: Option<TimingObserver>) {
    let mut guard = OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
    *guard = cb;
    ENABLED.store(cb.is_some(), Ordering::Release);
}

/// Returns `true` when a stage timing observer is currently installed.
#[inline]
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Installs or clears the process-wide per-op timing observer.
pub fn set_op_observer(cb: Option<OpTimingObserver>) {
    let mut guard = OP_OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
    *guard = cb;
    OP_ENABLED.store(cb.is_some(), Ordering::Release);
}

/// Returns `true` when a per-op timing observer is currently installed.
#[inline]
pub fn is_op_enabled() -> bool {
    OP_ENABLED.load(Ordering::Relaxed)
}

/// Installs or clears the process-wide unified timeline observer.
pub fn set_timeline_observer(cb: Option<TimelineObserver>) {
    if cb.is_some() {
        let _ = TIMELINE_EPOCH.get_or_init(Instant::now);
    }
    let mut guard = TIMELINE_OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
    *guard = cb;
    TIMELINE_ENABLED.store(cb.is_some(), Ordering::Release);
}

/// Returns `true` when a unified timeline observer is currently installed.
#[inline]
pub fn is_timeline_enabled() -> bool {
    TIMELINE_ENABLED.load(Ordering::Relaxed)
}

/// Returns elapsed milliseconds since the monotonic timeline epoch.
#[inline]
pub fn timeline_now_ms() -> f64 {
    TIMELINE_EPOCH
        .get_or_init(Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1000.0
}

/// Emits one stage timing record if an observer is installed.
#[inline]
pub fn record(stage: &str, wall_ms: f64, dsp_ms: f64, count: usize) {
    if !is_enabled() {
        return;
    }
    let cb = {
        let guard = OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
        *guard
    };
    if let Some(f) = cb {
        f(stage, wall_ms, dsp_ms, count);
    }
}

/// Emits one per-op timing record if an op observer is installed.
#[inline]
pub fn record_op(rec: &OpTimingRecord<'_>) {
    if !is_op_enabled() {
        return;
    }
    let cb = {
        let guard = OP_OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
        *guard
    };
    if let Some(f) = cb {
        f(rec);
    }
}

/// Emits one unified timeline span if a timeline observer is installed.
#[inline]
pub fn record_timeline(span: &TimelineSpan<'_>) {
    if !is_timeline_enabled() {
        return;
    }
    let cb = {
        let guard = TIMELINE_OBSERVER.lock().unwrap_or_else(|e| e.into_inner());
        *guard
    };
    if let Some(f) = cb {
        f(span);
    }
}

/// Convenience helper that checks [`is_timeline_enabled`] and records `[t0_ms, timeline_now_ms()]`.
#[inline]
pub fn record_span(label: &str, track: &str, t0_ms: f64, hw_ms: f64, count: usize) {
    if !is_timeline_enabled() {
        return;
    }
    record_timeline(&TimelineSpan {
        label,
        track,
        t0_ms,
        t1_ms: timeline_now_ms(),
        hw_ms,
        count,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    static CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_COUNT: AtomicUsize = AtomicUsize::new(0);
    static OP_CALLS: AtomicUsize = AtomicUsize::new(0);
    static LAST_OP_US: AtomicUsize = AtomicUsize::new(0);

    fn test_cb(_stage: &str, _wall_ms: f64, _dsp_ms: f64, count: usize) {
        CALLS.fetch_add(1, Ordering::Relaxed);
        LAST_COUNT.store(count, Ordering::Relaxed);
    }

    fn test_op_cb(rec: &OpTimingRecord<'_>) {
        OP_CALLS.fetch_add(1, Ordering::Relaxed);
        LAST_OP_US.store(rec.elapsed_us as usize, Ordering::Relaxed);
    }

    #[test]
    fn observer_toggle_and_record() {
        set_observer(None);
        assert!(!is_enabled());
        let before = CALLS.load(Ordering::Relaxed);
        record("noop", 1.0, 0.0, 7);
        assert_eq!(CALLS.load(Ordering::Relaxed), before);

        set_observer(Some(test_cb));
        assert!(is_enabled());
        record("stage", 2.5, 1.25, 42);
        assert_eq!(CALLS.load(Ordering::Relaxed), before + 1);
        assert_eq!(LAST_COUNT.load(Ordering::Relaxed), 42);

        set_observer(None);
        assert!(!is_enabled());

        set_op_observer(None);
        assert!(!is_op_enabled());
        let op_before = OP_CALLS.load(Ordering::Relaxed);
        let rec = OpTimingRecord {
            stage: "decoder",
            index: 3,
            op: 16,
            op_name: "adain_snake_1d",
            m: 128,
            n: 128,
            k: 0,
            kernel: 0,
            stride: 0,
            dilation: 0,
            flags: 0,
            elapsed_us: 321,
        };
        record_op(&rec);
        assert_eq!(OP_CALLS.load(Ordering::Relaxed), op_before);

        set_op_observer(Some(test_op_cb));
        assert!(is_op_enabled());
        record_op(&rec);
        assert_eq!(OP_CALLS.load(Ordering::Relaxed), op_before + 1);
        assert_eq!(LAST_OP_US.load(Ordering::Relaxed), 321);

        set_op_observer(None);
        assert!(!is_op_enabled());
    }

    static TL_CALLS: AtomicUsize = AtomicUsize::new(0);
    static TL_LAST_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn test_tl_cb(span: &TimelineSpan<'_>) {
        assert!(span.t1_ms >= span.t0_ms);
        TL_CALLS.fetch_add(1, Ordering::Relaxed);
        TL_LAST_COUNT.store(span.count, Ordering::Relaxed);
    }

    #[test]
    fn timeline_observer_toggle_and_monotonic() {
        set_timeline_observer(None);
        assert!(!is_timeline_enabled());
        let before = TL_CALLS.load(Ordering::Relaxed);
        let t0 = timeline_now_ms();
        let t1 = timeline_now_ms();
        assert!(t1 >= t0);
        record_span("noop", "cpu_main", t0, 0.0, 9);
        assert_eq!(TL_CALLS.load(Ordering::Relaxed), before);

        set_timeline_observer(Some(test_tl_cb));
        assert!(is_timeline_enabled());
        let s0 = timeline_now_ms();
        record_span("stage_bert", "cpu_main", s0, 0.0, 77);
        assert_eq!(TL_CALLS.load(Ordering::Relaxed), before + 1);
        assert_eq!(TL_LAST_COUNT.load(Ordering::Relaxed), 77);

        let s1 = timeline_now_ms();
        assert!(s1 >= s0);
        record_timeline(&TimelineSpan {
            label: "gpu_decoder",
            track: "gpu_submit",
            t0_ms: s0,
            t1_ms: s1,
            hw_ms: 12.5,
            count: 3,
        });
        assert_eq!(TL_CALLS.load(Ordering::Relaxed), before + 2);
        assert_eq!(TL_LAST_COUNT.load(Ordering::Relaxed), 3);

        set_timeline_observer(None);
        assert!(!is_timeline_enabled());
    }
}
