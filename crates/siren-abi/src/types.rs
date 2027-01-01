// Adapted from Roar (MIT)

use std::ffi::{CString, c_char, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::ptr;
use std::sync::Arc;

use siren_core::family::ModelInfo;

pub const SIREN_ABI_VERSION: i32 = 1;

pub const SIREN_OK: i32 = 0;
pub const SIREN_ERR_INVALID_USE: i32 = 1;
pub const SIREN_ERR_OUT_OF_MEMORY: i32 = 2;
pub const SIREN_ERR_MODEL_INVALID: i32 = 3;
pub const SIREN_ERR_HARDWARE_FAILED: i32 = 4;
pub const SIREN_ERR_NPU_BUSY: i32 = 5;
pub const SIREN_ERR_ENGINE_BUSY: i32 = 6;
pub const SIREN_ERR_CANCELLED: i32 = 7;
pub const SIREN_ERR_TIMEOUT: i32 = 8;
pub const SIREN_ERR_INPUT: i32 = 9;
pub const SIREN_ERR_INPUT_TOO_LONG: i32 = 10;
pub const SIREN_ERR_PERMISSION: i32 = 11;
pub const SIREN_ERR_INTERNAL: i32 = 12;

pub const SIREN_ROUTE_AUTO: i32 = 0;
pub const SIREN_ROUTE_NPU: i32 = 1;
pub const SIREN_ROUTE_GPU: i32 = 2;
pub const SIREN_ROUTE_CPU: i32 = 3;

pub const SIREN_SKIP_NPU: i32 = 0x02;
pub const SIREN_SKIP_GPU: i32 = 0x04;
pub const SIREN_SKIP_CPU: i32 = 0x08;

pub const SIREN_SPEAK_NO_PRONUNCIATION_RULES: i32 = 0x01;

pub const SIREN_LOG_INFO: i32 = 0;
pub const SIREN_LOG_WARN: i32 = 1;

pub const SIREN_EVENT_YIELDED: i32 = 0;
pub const SIREN_EVENT_RESUMED: i32 = 1;
pub const SIREN_EVENT_WAITING: i32 = 2;
pub const SIREN_EVENT_FELL_BACK: i32 = 3;
pub const SIREN_EVENT_RETURNED: i32 = 4;
pub const SIREN_EVENT_NPU_DROPPED: i32 = 5;

pub const SIREN_REASON_NONE: i32 = 0;
pub const SIREN_REASON_NPU_BUSY: i32 = 1;
pub const SIREN_REASON_NPU_FAILED: i32 = 2;
pub const SIREN_REASON_NOT_SUPPORTED: i32 = 3;
pub const SIREN_REASON_APP_REQUEST: i32 = 4;

// SAFETY: Caller-supplied C callback invoked only via `log_line` under `catch_unwind`.
pub type SirenLogFn = unsafe extern "C" fn(level: i32, line: *const c_char, user: *mut c_void);
// SAFETY: Caller-supplied C callback invoked only during `siren_speak` with valid chunk pointers.
pub type SirenAudioFn = unsafe extern "C" fn(chunk: *const SirenChunk, user: *mut c_void) -> i32;
// SAFETY: Caller-supplied C callback invoked only on the engine event dispatcher thread with valid event pointers.
pub type SirenHardwareFn =
    unsafe extern "C" fn(event: *const SirenHardwareEvent, user: *mut c_void);

pub(crate) struct CachedVoice {
    pub id: CString,
    pub name: CString,
    pub language: CString,
}

/// Opaque loaded engine handle.
pub struct SirenEngine {
    pub(crate) engine: Arc<siren_engine::Engine>,
    pub(crate) model_id: CString,
    pub(crate) model_name: CString,
    pub(crate) model_family: CString,
    pub(crate) model_license: CString,
    pub(crate) memory_bytes: i64,
    pub(crate) default_voice: CString,
    pub(crate) sample_rate: i32,
    pub(crate) min_speed: f32,
    pub(crate) max_speed: f32,
    pub(crate) voices: Vec<CachedVoice>,
}

fn to_cstring(s: &str) -> CString {
    if s.contains('\0') {
        CString::new(s.replace('\0', " ")).unwrap_or_default()
    } else {
        CString::new(s).unwrap_or_default()
    }
}

impl SirenEngine {
    pub(crate) fn new(engine: siren_engine::Engine) -> Self {
        let info: &ModelInfo = engine.model_info();
        let model_id = to_cstring(&info.id);
        let model_name = to_cstring(&info.name);
        let model_family = to_cstring(&info.family);
        let model_license = to_cstring(&info.license);
        let memory_bytes = i64::try_from(info.memory_bytes).unwrap_or(i64::MAX);
        let default_voice = to_cstring(&info.default_voice);
        let sample_rate = info.sample_rate;
        let min_speed = info.min_speed;
        let max_speed = info.max_speed;
        let voices = info
            .voices
            .iter()
            .map(|v| CachedVoice {
                id: to_cstring(&v.id),
                name: to_cstring(&v.name),
                language: to_cstring(&v.language),
            })
            .collect();
        Self {
            engine: Arc::new(engine),
            model_id,
            model_name,
            model_family,
            model_license,
            memory_bytes,
            default_voice,
            sample_rate,
            min_speed,
            max_speed,
            voices,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenHardwareEvent {
    pub struct_size: usize,
    pub r#type: i32,
    pub route: i32,
    pub reason: i32,
    pub job: i64,
    pub waited_ms: f64,
}

impl Default for SirenHardwareEvent {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            r#type: SIREN_EVENT_YIELDED,
            route: SIREN_ROUTE_AUTO,
            reason: SIREN_REASON_NONE,
            job: 0,
            waited_ms: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenOptions {
    pub struct_size: usize,
    pub model_dir: *const c_char,
    pub route: i32,
    pub threads: i32,
    pub low_priority: i32,
    pub npu_wait_ms: i32,
    pub dsp_lib_dir: *const c_char,
    pub pipeline_cache_dir: *const c_char,
    pub skip_routes: i32,
}

impl Default for SirenOptions {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            model_dir: ptr::null(),
            route: SIREN_ROUTE_AUTO,
            threads: 0,
            low_priority: 1,
            npu_wait_ms: 1000,
            dsp_lib_dir: ptr::null(),
            pipeline_cache_dir: ptr::null(),
            skip_routes: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenModelInfo {
    pub struct_size: usize,
    pub id: *const c_char,
    pub name: *const c_char,
    pub family: *const c_char,
    pub license: *const c_char,
    pub memory_bytes: i64,
    pub sample_rate: i32,
    pub min_speed: f32,
    pub max_speed: f32,
    pub voices: i32,
    pub default_voice: *const c_char,
}

impl Default for SirenModelInfo {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            id: ptr::null(),
            name: ptr::null(),
            family: ptr::null(),
            license: ptr::null(),
            memory_bytes: 0,
            sample_rate: 0,
            min_speed: 1.0,
            max_speed: 1.0,
            voices: 0,
            default_voice: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenVoice {
    pub struct_size: usize,
    pub id: *const c_char,
    pub name: *const c_char,
    pub language: *const c_char,
}

impl Default for SirenVoice {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            id: ptr::null(),
            name: ptr::null(),
            language: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenChunk {
    pub struct_size: usize,
    pub samples: *const i16,
    pub count: usize,
    pub sample_rate: i32,
    pub text_start: usize,
    pub text_end: usize,
    pub segment: i32,
    pub segment_end: i32,
}

impl Default for SirenChunk {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            samples: ptr::null(),
            count: 0,
            sample_rate: 0,
            text_start: 0,
            text_end: 0,
            segment: 0,
            segment_end: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenSpeakParams {
    pub struct_size: usize,
    pub text: *const c_char,
    pub voice: *const c_char,
    pub speed: f32,
    pub job: i64,
    pub route: i32,
    pub on_audio: Option<SirenAudioFn>,
    pub user: *mut c_void,
    pub flags: i32,
}

impl Default for SirenSpeakParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            text: ptr::null(),
            voice: ptr::null(),
            speed: 1.0,
            job: 0,
            route: SIREN_ROUTE_AUTO,
            on_audio: None,
            user: ptr::null_mut(),
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SirenResult {
    pub struct_size: usize,
    pub job: i64,
    pub route: i32,
    pub fell_back: i32,
    pub fallback_reason: i32,
    pub stopped: i32,
    pub hardware_wait_ms: f64,
    pub first_output_ms: f64,
    pub total_ms: f64,
    pub fallbacks: i32,
    pub unknown_symbols: i32,
    pub text_done: usize,
    pub samples: i64,
    pub cpu_ms: f64,
}

impl Default for SirenResult {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            job: 0,
            route: SIREN_ROUTE_AUTO,
            fell_back: 0,
            fallback_reason: SIREN_REASON_NONE,
            stopped: 0,
            hardware_wait_ms: 0.0,
            first_output_ms: 0.0,
            total_ms: 0.0,
            fallbacks: 0,
            unknown_symbols: 0,
            text_done: 0,
            samples: 0,
            cpu_ms: 0.0,
        }
    }
}

const MAX_ABI_STRUCT_BYTES: usize = 256;

#[inline]
fn put_bytes(dst: &mut [u8], offset: usize, bytes: &[u8]) {
    dst[offset..offset + bytes.len()].copy_from_slice(bytes);
}

/// Internal serializer that writes all initialized fields into a zeroed byte buffer
/// so implicit C struct padding bytes are always deterministically zeroed rather than
/// read as uninitialized memory.
pub(crate) trait AbiWriteBytes: Copy {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]);
}

impl AbiWriteBytes for SirenHardwareEvent {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, r#type), &self.r#type.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, route), &self.route.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, reason), &self.reason.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, job), &self.job.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, waited_ms),
            &self.waited_ms.to_ne_bytes(),
        );
    }
}

impl AbiWriteBytes for SirenOptions {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, model_dir),
            &(self.model_dir as usize).to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, route), &self.route.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, threads), &self.threads.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, low_priority),
            &self.low_priority.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, npu_wait_ms),
            &self.npu_wait_ms.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, dsp_lib_dir),
            &(self.dsp_lib_dir as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, pipeline_cache_dir),
            &(self.pipeline_cache_dir as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, skip_routes),
            &self.skip_routes.to_ne_bytes(),
        );
    }
}

impl AbiWriteBytes for SirenModelInfo {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, id), &(self.id as usize).to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, name),
            &(self.name as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, family),
            &(self.family as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, license),
            &(self.license as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, memory_bytes),
            &self.memory_bytes.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, sample_rate),
            &self.sample_rate.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, min_speed),
            &self.min_speed.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, max_speed),
            &self.max_speed.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, voices), &self.voices.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, default_voice),
            &(self.default_voice as usize).to_ne_bytes(),
        );
    }
}

impl AbiWriteBytes for SirenVoice {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, id), &(self.id as usize).to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, name),
            &(self.name as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, language),
            &(self.language as usize).to_ne_bytes(),
        );
    }
}

impl AbiWriteBytes for SirenChunk {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, samples),
            &(self.samples as usize).to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, count), &self.count.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, sample_rate),
            &self.sample_rate.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, text_start),
            &self.text_start.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, text_end),
            &self.text_end.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, segment), &self.segment.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, segment_end),
            &self.segment_end.to_ne_bytes(),
        );
    }
}

impl AbiWriteBytes for SirenSpeakParams {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        const {
            assert!(size_of::<Option<SirenAudioFn>>() == size_of::<usize>());
        }
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, text),
            &(self.text as usize).to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, voice),
            &(self.voice as usize).to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, speed), &self.speed.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, job), &self.job.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, route), &self.route.to_ne_bytes());
        let fn_addr: usize = match self.on_audio {
            Some(f) => f as usize,
            None => 0,
        };
        put_bytes(dst, offset_of!(Self, on_audio), &fn_addr.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, user),
            &(self.user as usize).to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, flags), &self.flags.to_ne_bytes());
    }
}

impl AbiWriteBytes for SirenResult {
    fn write_zero_padded(&self, written_size: usize, dst: &mut [u8]) {
        put_bytes(
            dst,
            offset_of!(Self, struct_size),
            &written_size.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, job), &self.job.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, route), &self.route.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, fell_back),
            &self.fell_back.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, fallback_reason),
            &self.fallback_reason.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, stopped), &self.stopped.to_ne_bytes());
        put_bytes(
            dst,
            offset_of!(Self, hardware_wait_ms),
            &self.hardware_wait_ms.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, first_output_ms),
            &self.first_output_ms.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, total_ms),
            &self.total_ms.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, fallbacks),
            &self.fallbacks.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, unknown_symbols),
            &self.unknown_symbols.to_ne_bytes(),
        );
        put_bytes(
            dst,
            offset_of!(Self, text_done),
            &self.text_done.to_ne_bytes(),
        );
        put_bytes(dst, offset_of!(Self, samples), &self.samples.to_ne_bytes());
        put_bytes(dst, offset_of!(Self, cpu_ms), &self.cpu_ms.to_ne_bytes());
    }
}

/// Write `src` into caller-provided `out` limited to `min(caller_size, size_of::<T>())` bytes,
/// storing the written size into `out->struct_size` and zeroing all padding bytes.
// SAFETY: Caller must guarantee `out` points to at least `caller_size` writable bytes when non-null.
pub(crate) unsafe fn init_sized_struct<T: AbiWriteBytes>(
    src: &T,
    out: *mut T,
    caller_size: usize,
) -> i32 {
    const {
        assert!(
            size_of::<T>() >= size_of::<usize>()
                && align_of::<T>() >= align_of::<usize>()
                && size_of::<T>() <= MAX_ABI_STRUCT_BYTES
        );
    }
    if out.is_null() || caller_size < size_of::<usize>() {
        return SIREN_ERR_INVALID_USE;
    }
    let n = caller_size.min(size_of::<T>());
    let mut buf = [0u8; MAX_ABI_STRUCT_BYTES];
    src.write_zero_padded(n, &mut buf[..size_of::<T>()]);
    // SAFETY: `buf[..n]` is fully initialized and `out` is valid for `n` writable bytes.
    unsafe {
        ptr::copy_nonoverlapping(buf.as_ptr(), out as *mut u8, n);
    }
    SIREN_OK
}

/// Write `src` into caller-provided `out` respecting `out->struct_size`.
// SAFETY: Caller must guarantee `out` points to at least `out->struct_size` writable bytes when non-null.
pub(crate) unsafe fn write_sized_struct<T: AbiWriteBytes>(src: &T, out: *mut T) -> i32 {
    if out.is_null() {
        return SIREN_ERR_INVALID_USE;
    }
    // SAFETY: `out` is non-null and starts with `struct_size: usize`; `read_unaligned`
    // avoids UB if a caller passes an unaligned pointer.
    let caller_size = unsafe { ptr::read_unaligned(out as *const usize) };
    // SAFETY: Caller guarantees `out` has at least `caller_size` writable bytes.
    unsafe { init_sized_struct(src, out, caller_size) }
}

/// Copy a field at `offset` from `src` (limited by `caller_size`) into `dst`.
// SAFETY: Caller must guarantee `src` is valid for `caller_size` readable bytes.
pub(crate) unsafe fn copy_field_if_present<T: Copy>(
    src: *const u8,
    caller_size: usize,
    offset: usize,
    dst: &mut T,
) {
    let end = offset.saturating_add(size_of::<T>());
    if caller_size >= end {
        // SAFETY: `offset + size_of::<T>() <= caller_size`, so reading from `src.add(offset)`
        // stays within the caller-provided struct buffer.
        unsafe {
            ptr::copy_nonoverlapping(src.add(offset), dst as *mut T as *mut u8, size_of::<T>());
        }
    }
}
