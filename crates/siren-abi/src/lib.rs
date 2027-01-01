// Adapted from Roar (MIT)

//! Platform-neutral shared engine contract C ABI v1 matching `include/siren.h`.

pub mod jni;
pub mod last_error;
pub mod log;
pub mod types;

use std::ffi::{CStr, c_char, c_void};
use std::mem::{offset_of, size_of};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use siren_core::family::Route;
use siren_core::package::verify_package;
use siren_engine::{Engine, EngineConfig, LoadOutput, SpeakRequest};

pub use last_error::siren_last_error;
pub use types::*;

static NEXT_JOB_ID: AtomicU64 = AtomicU64::new(1);

fn next_job_id() -> i64 {
    let limit = siren_engine::MAX_JOB_ID as u64;
    let raw = NEXT_JOB_ID.fetch_add(1, Ordering::Relaxed);
    (raw.wrapping_sub(1) % limit + 1) as i64
}

#[inline]
// SAFETY: Caller must guarantee non-null `ptr` points to a valid NUL-terminated C string.
unsafe fn read_required_utf8<'a>(ptr: *const c_char) -> Result<&'a str, &'static str> {
    if ptr.is_null() {
        return Err("invalid argument");
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|_| "invalid UTF-8 string")
}

#[inline]
// SAFETY: Caller must guarantee non-null `ptr` points to a valid NUL-terminated C string.
unsafe fn read_optional_utf8<'a>(ptr: *const c_char) -> Result<Option<&'a str>, &'static str> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees non-null `ptr` is a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map(Some)
        .map_err(|_| "invalid UTF-8 string")
}

#[inline]
// SAFETY: Caller must guarantee non-null `out` starts with a readable `struct_size: usize`
// and points to at least `out->struct_size` writable bytes.
unsafe fn zero_result_if_valid(out: *mut SirenResult) -> bool {
    if out.is_null() {
        return true;
    }
    // SAFETY: `out` is non-null and starts with `struct_size: usize`.
    let caller_size = unsafe { ptr::read_unaligned(out as *const usize) };
    if caller_size < size_of::<usize>() {
        return false;
    }
    let empty = SirenResult::default();
    // SAFETY: Caller guarantees `out` is writable for `caller_size` bytes.
    unsafe { write_sized_struct(&empty, out) == SIREN_OK }
}

/// Return the compiled C ABI version number (`SIREN_ABI_VERSION`).
///
/// # Safety
/// Always safe to call; takes no pointers and performs no memory accesses.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Pure constant return with no pointer dereferences.
pub unsafe extern "C" fn siren_abi_version() -> i32 {
    SIREN_ABI_VERSION
}

/// Return a static NUL-terminated uppercase name for `status`.
///
/// # Safety
/// Always safe to call; returns a static string valid for the lifetime of the library.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Returns a static NUL-terminated ASCII string with no pointer dereferences.
pub unsafe extern "C" fn siren_status_name(status: i32) -> *const c_char {
    let bytes: &'static [u8] = match status {
        SIREN_OK => b"OK\0",
        SIREN_ERR_INVALID_USE => b"INVALID_USE\0",
        SIREN_ERR_OUT_OF_MEMORY => b"OUT_OF_MEMORY\0",
        SIREN_ERR_MODEL_INVALID => b"MODEL_INVALID\0",
        SIREN_ERR_HARDWARE_FAILED => b"HARDWARE_FAILED\0",
        SIREN_ERR_NPU_BUSY => b"NPU_BUSY\0",
        SIREN_ERR_ENGINE_BUSY => b"ENGINE_BUSY\0",
        SIREN_ERR_CANCELLED => b"CANCELLED\0",
        SIREN_ERR_TIMEOUT => b"TIMEOUT\0",
        SIREN_ERR_INPUT => b"INPUT\0",
        SIREN_ERR_INPUT_TOO_LONG => b"INPUT_TOO_LONG\0",
        SIREN_ERR_PERMISSION => b"PERMISSION\0",
        SIREN_ERR_INTERNAL => b"INTERNAL\0",
        _ => b"UNKNOWN\0",
    };
    bytes.as_ptr() as *const c_char
}

/// Initialize `SirenOptions` defaults up to `min(struct_size, size_of::<SirenOptions>())`.
///
/// # Safety
/// `p` must be null or point to at least `struct_size` writable bytes.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Writes at most `min(struct_size, sizeof(SirenOptions))` bytes into valid `p`.
pub unsafe extern "C" fn siren_options_init(p: *mut SirenOptions, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = SirenOptions::default();
        // SAFETY: Caller guarantees `p` is null or writable for `struct_size` bytes.
        unsafe {
            let _ = init_sized_struct(&defaults, p, struct_size);
        }
    }));
}

/// Initialize `SirenSpeakParams` defaults up to `min(struct_size, size_of::<SirenSpeakParams>())`.
///
/// Assigns a monotonic non-zero `job` identifier strictly less than `2^53`.
///
/// # Safety
/// `p` must be null or point to at least `struct_size` writable bytes.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Writes at most `min(struct_size, sizeof(SirenSpeakParams))` bytes into valid `p`.
pub unsafe extern "C" fn siren_speak_params_init(p: *mut SirenSpeakParams, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = SirenSpeakParams {
            job: next_job_id(),
            ..SirenSpeakParams::default()
        };
        // SAFETY: Caller guarantees `p` is null or writable for `struct_size` bytes.
        unsafe {
            let _ = init_sized_struct(&defaults, p, struct_size);
        }
    }));
}

/// Return `1` if the named model family is compiled into this build, otherwise `0`.
///
/// # Safety
/// `family` must be null or point to a valid NUL-terminated C string.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: `family` must be null or a valid NUL-terminated UTF-8 string; panics are caught.
pub unsafe extern "C" fn siren_supports_family(family: *const c_char) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if family.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees non-null `family` is a valid NUL-terminated C string.
        let Ok(name) = unsafe { CStr::from_ptr(family) }.to_str() else {
            return 0;
        };
        i32::from(siren_engine::supports_family(name))
    }));
    res.unwrap_or(0)
}

/// Verify SHA-256 checksums for a model folder.
///
/// # Safety
/// Non-null `model` must point to a valid NUL-terminated C string.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates pointer argument and catches panics before returning across C ABI.
pub unsafe extern "C" fn siren_verify_model(model: *const c_char) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if model.is_null() {
            last_error::set_last_error("model is null");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `model` is a valid NUL-terminated C string.
        let dir = match unsafe { read_required_utf8(model) } {
            Ok(s) => s,
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };
        match verify_package(Path::new(dir)) {
            Ok(_) => SIREN_OK,
            Err(err) => {
                last_error::set_last_error(&err.message);
                err.status as i32
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Load a model engine.
///
/// # Safety
/// Non-null `p` must start with `struct_size` and be readable for that many bytes.
/// Non-null `out` must point to a valid writable engine pointer slot.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates pointer arguments, respects `p->struct_size`, and catches panics.
pub unsafe extern "C" fn siren_load(p: *const SirenOptions, out: *mut *mut SirenEngine) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if !out.is_null() {
            // SAFETY: `out` is non-null caller storage for an engine handle pointer.
            unsafe {
                *out = ptr::null_mut();
            }
        }

        if p.is_null() || out.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }

        // SAFETY: Caller guarantees non-null `p` starts with a readable `struct_size: usize`.
        let caller_size = unsafe { ptr::read_unaligned(p as *const usize) };
        if caller_size < size_of::<usize>() {
            last_error::set_last_error("invalid struct_size");
            return SIREN_ERR_INVALID_USE;
        }

        let mut params = SirenOptions::default();
        let src = p as *const u8;
        // SAFETY: Caller guarantees `src` is readable for `caller_size` bytes, and
        // `copy_field_if_present` bounds every read by `caller_size`.
        unsafe {
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, model_dir),
                &mut params.model_dir,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, route),
                &mut params.route,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, threads),
                &mut params.threads,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, low_priority),
                &mut params.low_priority,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, npu_wait_ms),
                &mut params.npu_wait_ms,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, dsp_lib_dir),
                &mut params.dsp_lib_dir,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, pipeline_cache_dir),
                &mut params.pipeline_cache_dir,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenOptions, skip_routes),
                &mut params.skip_routes,
            );
        }

        if params.model_dir.is_null() {
            last_error::set_last_error("model_dir is null");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `params.model_dir` is a valid NUL-terminated C string.
        let model_dir = match unsafe { read_required_utf8(params.model_dir) } {
            Ok(s) => s,
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };

        let Some(route) = Route::from_i32(params.route) else {
            last_error::set_last_error("invalid route");
            return SIREN_ERR_INVALID_USE;
        };

        // SAFETY: Caller guarantees non-null `params.dsp_lib_dir` is a valid NUL-terminated C string.
        let dsp_lib_dir = match unsafe { read_optional_utf8(params.dsp_lib_dir) } {
            Ok(opt) => opt.filter(|s| !s.is_empty()).map(PathBuf::from),
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };

        // SAFETY: Caller guarantees non-null `params.pipeline_cache_dir` is a valid NUL-terminated C string.
        let pipeline_cache_dir = match unsafe { read_optional_utf8(params.pipeline_cache_dir) } {
            Ok(opt) => opt.filter(|s| !s.is_empty()).map(PathBuf::from),
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };

        let config = EngineConfig {
            model_dir: PathBuf::from(model_dir),
            route,
            threads: params.threads,
            dsp_lib_dir,
            pipeline_cache_dir,
            low_priority: params.low_priority != 0,
            npu_wait_ms: params.npu_wait_ms,
            skip_routes: params.skip_routes,
            ..EngineConfig::default()
        };

        match Engine::load(config) {
            Ok(LoadOutput { engine, .. }) => {
                let handle = Box::new(SirenEngine::new(engine));
                // SAFETY: `out` was verified non-null above.
                unsafe {
                    *out = Box::into_raw(handle);
                }
                SIREN_OK
            }
            Err(err) => {
                last_error::set_last_error(&err.message);
                err.status as i32
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Unload an engine handle.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load` that has not yet been unloaded.
/// The caller must make no other `siren_*` call on the same handle during or after `siren_unload`.
/// An already-entered `siren_speak` call is safely drained before `siren_unload` returns.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Takes ownership of a handle produced by `Box::into_raw` in `siren_load` and catches panics.
pub unsafe extern "C" fn siren_unload(engine: *mut SirenEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        // Borrow shared handle first and drain all in-flight speech and events before taking
        // unique ownership via `Box::from_raw`.
        // SAFETY: Caller guarantees non-null `engine` came from `siren_load` and is freed once.
        let engine_arc = unsafe { Arc::clone(&(*engine).engine) };
        engine_arc.shutdown();
        drop(engine_arc);
        // SAFETY: `shutdown()` has drained all in-flight calls and events and caller makes no
        // other calls during or after `siren_unload`, so reclaiming unique ownership is sound.
        let handle = unsafe { Box::from_raw(engine) };
        drop(handle);
    }));
}

/// Return the preferred route for the next job.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Reads active route from a valid engine handle; null returns `SIREN_ROUTE_AUTO`.
pub unsafe extern "C" fn siren_active_route(engine: *const SirenEngine) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return SIREN_ROUTE_AUTO;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        handle.engine.active_route() as i32
    }));
    res.unwrap_or(SIREN_ROUTE_AUTO)
}

/// Return `1` if hardware is currently yielded on `engine`, otherwise `0`.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Reads yield state from a valid engine handle; null returns `0`.
pub unsafe extern "C" fn siren_is_hardware_yielded(engine: *const SirenEngine) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return 0;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        i32::from(handle.engine.is_hardware_yielded())
    }));
    res.unwrap_or(0)
}

/// Query model metadata for a loaded engine.
///
/// # Safety
/// Non-null `engine` must be a valid handle returned by `siren_load`.
/// Non-null `out` must start with `struct_size` and be writable for that many bytes.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates pointers and `out->struct_size`, returning pointers backed by `SirenEngine`.
pub unsafe extern "C" fn siren_get_model_info(
    engine: *const SirenEngine,
    out: *mut SirenModelInfo,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if engine.is_null() || out.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `out` starts with a readable `struct_size: usize`.
        let caller_size = unsafe { ptr::read_unaligned(out as *const usize) };
        if caller_size < size_of::<usize>() {
            last_error::set_last_error("invalid struct_size");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        let voices = i32::try_from(handle.voices.len()).unwrap_or(i32::MAX);
        let info = SirenModelInfo {
            struct_size: size_of::<SirenModelInfo>(),
            id: handle.model_id.as_ptr(),
            name: handle.model_name.as_ptr(),
            family: handle.model_family.as_ptr(),
            license: handle.model_license.as_ptr(),
            memory_bytes: handle.memory_bytes,
            sample_rate: handle.sample_rate,
            min_speed: handle.min_speed,
            max_speed: handle.max_speed,
            voices,
            default_voice: handle.default_voice.as_ptr(),
        };
        // SAFETY: Caller guarantees `out` is writable for `caller_size` bytes.
        unsafe { write_sized_struct(&info, out) }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Query voice metadata by index.
///
/// # Safety
/// Non-null `engine` must be a valid handle returned by `siren_load`.
/// Non-null `out` must start with `struct_size` and be writable for that many bytes.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates pointers, bounds, and `out->struct_size`, returning pointers backed by `SirenEngine`.
pub unsafe extern "C" fn siren_voice_at(
    engine: *const SirenEngine,
    index: i32,
    out: *mut SirenVoice,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if engine.is_null() || out.is_null() || index < 0 {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `out` starts with a readable `struct_size: usize`.
        let caller_size = unsafe { ptr::read_unaligned(out as *const usize) };
        if caller_size < size_of::<usize>() {
            last_error::set_last_error("invalid struct_size");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        let Some(voice) = handle.voices.get(index as usize) else {
            last_error::set_last_error("voice index out of range");
            return SIREN_ERR_INVALID_USE;
        };
        let c_voice = SirenVoice {
            struct_size: size_of::<SirenVoice>(),
            id: voice.id.as_ptr(),
            name: voice.name.as_ptr(),
            language: voice.language.as_ptr(),
        };
        // SAFETY: Caller guarantees `out` is writable for `caller_size` bytes.
        unsafe { write_sized_struct(&c_voice, out) }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Synthesize speech and optionally stream mono 16-bit PCM chunks via `p->on_audio`.
///
/// The audio callback returns `1` to continue and `0` to stop cleanly (`stopped = 1`).
///
/// # Safety
/// Non-null `engine` must be a valid handle returned by `siren_load`.
/// Non-null `p` must start with `struct_size` and be readable for that many bytes.
/// Non-null `out` must start with `struct_size` and be writable for that many bytes.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates pointers and struct sizes, clones `Arc<Engine>`, and catches panics.
pub unsafe extern "C" fn siren_speak(
    engine: *mut SirenEngine,
    p: *const SirenSpeakParams,
    out: *mut SirenResult,
) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        // SAFETY: Caller guarantees non-null `out` starts with valid `struct_size` bytes.
        let out_valid = unsafe { zero_result_if_valid(out) };
        if !out_valid || engine.is_null() || p.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }

        // SAFETY: Caller guarantees non-null `p` starts with a readable `struct_size: usize`.
        let caller_size = unsafe { ptr::read_unaligned(p as *const usize) };
        if caller_size < size_of::<usize>() {
            last_error::set_last_error("invalid struct_size");
            return SIREN_ERR_INVALID_USE;
        }

        let mut params = SirenSpeakParams::default();
        let src = p as *const u8;
        // SAFETY: Caller guarantees `src` is readable for `caller_size` bytes, and
        // `copy_field_if_present` bounds every read by `caller_size`.
        unsafe {
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, text),
                &mut params.text,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, voice),
                &mut params.voice,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, speed),
                &mut params.speed,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, job),
                &mut params.job,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, route),
                &mut params.route,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, on_audio),
                &mut params.on_audio,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, user),
                &mut params.user,
            );
            copy_field_if_present(
                src,
                caller_size,
                offset_of!(SirenSpeakParams, flags),
                &mut params.flags,
            );
        }

        if (params.flags & !SIREN_SPEAK_NO_PRONUNCIATION_RULES) != 0 {
            last_error::set_last_error("unknown speak flags");
            return SIREN_ERR_INVALID_USE;
        }

        let Some(route) = Route::from_i32(params.route) else {
            last_error::set_last_error("invalid route");
            return SIREN_ERR_INVALID_USE;
        };

        if params.text.is_null() {
            last_error::set_last_error("text is null");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `params.text` is a valid NUL-terminated C string.
        let text = match unsafe { read_required_utf8(params.text) } {
            Ok(s) => s,
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };
        // SAFETY: Caller guarantees non-null `params.voice` is a valid NUL-terminated C string.
        let voice = match unsafe { read_optional_utf8(params.voice) } {
            Ok(v) => v,
            Err(msg) => {
                last_error::set_last_error(msg);
                return SIREN_ERR_INVALID_USE;
            }
        };

        // Clone `Arc<Engine>` so concurrent `siren_unload` cannot free `Engine` while
        // `speak_into_detailed` is executing.
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let engine_arc: Arc<Engine> = unsafe { Arc::clone(&(*engine).engine) };
        let req = SpeakRequest {
            text,
            voice,
            speed: params.speed,
            job: params.job,
            route,
            pronunciation_rules: (params.flags & SIREN_SPEAK_NO_PRONUNCIATION_RULES) == 0,
        };
        let on_audio = params.on_audio;
        let user = params.user;

        let outcome = engine_arc.speak_into_detailed(
            &req,
            |chunk| {
                let Some(cb) = on_audio else {
                    return 1;
                };
                let c_chunk = SirenChunk {
                    struct_size: size_of::<SirenChunk>(),
                    samples: if chunk.samples.is_empty() {
                        ptr::null()
                    } else {
                        chunk.samples.as_ptr()
                    },
                    count: chunk.samples.len(),
                    sample_rate: chunk.sample_rate,
                    text_start: chunk.text_start,
                    text_end: chunk.text_end,
                    segment: chunk.segment,
                    segment_end: i32::from(chunk.segment_end),
                };
                // SAFETY: Caller supplied `on_audio` and `user` as valid for the duration of
                // `siren_speak`; `c_chunk` and its sample slice stay alive during the callback.
                unsafe { cb(&c_chunk, user) }
            },
            |sres| {
                if !out.is_null() {
                    let c_res = SirenResult {
                        struct_size: size_of::<SirenResult>(),
                        job: sres.job,
                        route: sres.route as i32,
                        fell_back: i32::from(sres.fell_back),
                        fallback_reason: sres.fallback_reason as i32,
                        stopped: i32::from(sres.stopped),
                        hardware_wait_ms: sres.hardware_wait_ms,
                        first_output_ms: sres.first_output_ms,
                        total_ms: sres.total_ms,
                        fallbacks: sres.fallbacks,
                        unknown_symbols: sres.unknown_symbols,
                        text_done: sres.text_done,
                        samples: sres.samples,
                        cpu_ms: sres.cpu_ms,
                    };
                    // SAFETY: `out` was verified non-null and has valid `struct_size` bytes;
                    // `on_result` runs before `speaking` is released and before `siren_unload` returns.
                    unsafe {
                        let _ = write_sized_struct(&c_res, out);
                    }
                }
            },
        );
        match outcome {
            Ok(()) => SIREN_OK,
            Err(err) => {
                last_error::set_last_error(&err.message);
                err.status as i32
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Preload a secondary route copy (`GPU` or `CPU`), or drop any extra copy with `AUTO`.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates engine pointer and route, delegates to `Engine::prepare`, and catches panics.
pub unsafe extern "C" fn siren_prepare(engine: *mut SirenEngine, route: i32) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if engine.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }
        let Some(r) = Route::from_i32(route) else {
            last_error::set_last_error("invalid route");
            return SIREN_ERR_INVALID_USE;
        };
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        match handle.engine.prepare(r) {
            Ok(()) => SIREN_OK,
            Err(err) => {
                last_error::set_last_error(&err.message);
                err.status as i32
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Return rough RAM estimate in bytes for `route`'s copy alone (0 if unknown).
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Null handle or unknown route returns `0`; valid handle delegates to `Engine::memory_bytes`.
pub unsafe extern "C" fn siren_memory_bytes(engine: *const SirenEngine, route: i32) -> i64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return 0;
        }
        let Some(r) = Route::from_i32(route) else {
            return 0;
        };
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        i64::try_from(handle.engine.memory_bytes(r)).unwrap_or(i64::MAX)
    }));
    res.unwrap_or(0)
}

/// Cancel an active or waiting synthesis job (`0` targets the current job).
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Null is a no-op; non-null delegates to thread-safe `Engine::cancel`.
pub unsafe extern "C" fn siren_cancel(engine: *mut SirenEngine, job: i64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        handle.engine.cancel(job);
    }));
}

/// Yield hardware resources held by an engine.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates non-null `engine` and delegates to thread-safe `Engine::yield_hardware_detailed`.
pub unsafe extern "C" fn siren_yield(engine: *mut SirenEngine, timeout_ms: i32) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if engine.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        match handle.engine.yield_hardware_detailed(timeout_ms) {
            Ok(()) => SIREN_OK,
            Err(err) => {
                last_error::set_last_error(&err.message);
                err.status as i32
            }
        }
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Resume synthesis after `siren_yield`.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Validates non-null `engine` and delegates to thread-safe `Engine::resume_hardware`.
pub unsafe extern "C" fn siren_resume(engine: *mut SirenEngine) -> i32 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        last_error::clear_last_error();
        if engine.is_null() {
            last_error::set_last_error("invalid argument");
            return SIREN_ERR_INVALID_USE;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        handle.engine.resume_hardware() as i32
    }));
    match res {
        Ok(code) => code,
        Err(_) => {
            last_error::set_last_error("internal panic");
            SIREN_ERR_INTERNAL
        }
    }
}

/// Register or clear the hardware lifecycle event listener on `engine`.
///
/// Replacing or clearing waits for any in-flight callback on the dispatcher thread
/// to complete before returning so callers may safely free `user` afterwards.
///
/// # Safety
/// `engine` must be null or a valid handle returned by `siren_load`.
/// If `func` is `Some`, `func` and `user` must remain valid until replaced,
/// cleared with `None`, or `siren_unload` returns.
// SAFETY: Exported C ABI symbol matching `include/siren.h`.
#[unsafe(no_mangle)]
// SAFETY: Null engine is a no-op; wraps `(func, user)` and drains old calls via `set_hardware_listener`.
pub unsafe extern "C" fn siren_hardware_listener_set(
    engine: *mut SirenEngine,
    func: Option<SirenHardwareFn>,
    user: *mut c_void,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        // SAFETY: Caller guarantees non-null `engine` is a valid live handle.
        let handle = unsafe { &*engine };
        let listener = func.map(|cb| {
            let user_addr = user as usize;
            let f: siren_engine::HardwareListener = Arc::new(move |ev| {
                let c_ev = SirenHardwareEvent {
                    struct_size: size_of::<SirenHardwareEvent>(),
                    r#type: ev.event_type as i32,
                    route: ev.route as i32,
                    reason: ev.reason as i32,
                    job: ev.job,
                    waited_ms: ev.waited_ms,
                };
                // SAFETY: Caller keeps `cb` and `user` valid until replaced/cleared or unloaded,
                // and the dispatcher drains in-flight callbacks before either returns.
                let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                    cb(&c_ev, user_addr as *mut c_void);
                }));
            });
            f
        });
        handle.engine.set_hardware_listener(listener);
    }));
}
