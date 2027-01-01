// SPDX-License-Identifier: MIT

//! Shared text-to-speech engine loop, traits, cancellation, yield, and fallback.

#![forbid(unsafe_code)]

pub mod engine;
pub mod events;
#[cfg(any(test, feature = "test-family"))]
pub mod fake_family;
pub mod log;
pub mod registry;
pub mod routes;
pub mod sanity;
#[cfg(any(test, feature = "test-family"))]
pub mod suite;
mod worker;

pub use engine::{
    Chunk, Engine, EngineConfig, GpuProbe, LoadOutput, MAX_JOB_ID, SpeakRequest, SpeakResult,
};
pub use events::{
    EventDispatcher, HardwareEvent, HardwareEventType, HardwareListener, HardwareReason,
};
pub use log::{LogLevel, LogSink, log_enabled, log_info, log_line, log_warn, set_log_sink};
pub use registry::{all_families, find_family, supports_family};
pub use routes::{detect_phone, route_supported_on_phone};
