// SPDX-License-Identifier: MIT

use std::ffi::{CStr, CString, c_char, c_void};
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;
use std::ptr;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use siren::log::siren_log_set;
use siren::*;
use siren_core::family::Route;
use siren_engine::fake_family::{
    FakeHooks, FakeModelConfig, FakeModelDir, FakeRouteBehavior, ScopedFakeHooks,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn cstr_to_string(ptr: *const c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null C string");
    // SAFETY: Caller verified `ptr` is non-null and comes from a NUL-terminated ABI string.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("valid UTF-8 C string")
        .to_string()
}

fn last_error_string() -> String {
    // SAFETY: `siren_last_error()` always returns a valid non-null NUL-terminated UTF-8 pointer.
    cstr_to_string(unsafe { siren_last_error() })
}

static LOG_TEST_LOCK: Mutex<()> = Mutex::new(());

struct LogGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl LogGuard {
    fn acquire(logs: &Mutex<CapturedLogs>) -> Self {
        let lock = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `logs` outlives the returned `LogGuard`, which clears the callback before releasing the lock.
        unsafe {
            siren_log_set(Some(capture_log_cb), logs as *const _ as *mut c_void);
        }
        Self { _lock: lock }
    }
}

impl Drop for LogGuard {
    fn drop(&mut self) {
        // SAFETY: Clearing the log callback is always safe.
        unsafe { siren_log_set(None, ptr::null_mut()) };
    }
}

#[derive(Default)]
struct CapturedLogs {
    lines: Vec<(i32, String)>,
}

// SAFETY: Exported callback signature matches `SirenLogFn`; `user` points to `&Mutex<CapturedLogs>`.
unsafe extern "C" fn capture_log_cb(level: i32, line: *const c_char, user: *mut c_void) {
    // SAFETY: `user` is passed as `&Mutex<CapturedLogs>` for the duration logging is enabled.
    let logs = unsafe { &*(user as *const Mutex<CapturedLogs>) };
    // SAFETY: `line` is a valid NUL-terminated UTF-8 C string alive during the callback.
    let text = unsafe { CStr::from_ptr(line) }
        .to_string_lossy()
        .into_owned();
    logs.lock().unwrap().lines.push((level, text));
}

#[derive(Default)]
struct CapturedAudio {
    samples: Vec<i16>,
    ranges: Vec<(i32, usize, usize, i32)>,
    sample_rate: i32,
    stop_after_chunks: Option<usize>,
    chunks: usize,
}

// SAFETY: Exported callback signature matches `SirenAudioFn`; returns 1 to continue, 0 to stop.
unsafe extern "C" fn capture_audio_cb(chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    // SAFETY: `chunk` is valid for the duration of the callback; `user` points to `&mut CapturedAudio`.
    let (c, cap) = unsafe { (&*chunk, &mut *(user as *mut CapturedAudio)) };
    assert_eq!(c.struct_size, size_of::<SirenChunk>());
    cap.chunks += 1;
    cap.sample_rate = c.sample_rate;
    cap.ranges
        .push((c.segment, c.text_start, c.text_end, c.segment_end));
    if c.count > 0 {
        assert!(!c.samples.is_null());
        // SAFETY: `c.samples` is valid for `c.count` elements during the callback.
        let slice = unsafe { std::slice::from_raw_parts(c.samples, c.count) };
        cap.samples.extend_from_slice(slice);
    }
    if let Some(limit) = cap.stop_after_chunks
        && cap.chunks >= limit
    {
        return 0;
    }
    1
}

// SAFETY: No-op callback matching `SirenAudioFn`; returns 1 to continue.
unsafe extern "C" fn noop_audio_cb(_chunk: *const SirenChunk, _user: *mut c_void) -> i32 {
    1
}

fn load_fake(cfg: &FakeModelConfig, route: i32, tag: &str) -> (FakeModelDir, *mut SirenEngine) {
    let dir = FakeModelDir::new(cfg, tag);
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();
    let opt = SirenOptions {
        model_dir: c_dir.as_ptr(),
        route,
        threads: 2,
        ..Default::default()
    };

    let mut engine: *mut SirenEngine = ptr::null_mut();
    // SAFETY: All pointers reference live stack values for the call.
    let rc = unsafe { siren_load(&opt, &mut engine) };
    assert_eq!(rc, SIREN_OK, "siren_load failed: {}", last_error_string());
    assert!(!engine.is_null());
    (dir, engine)
}

#[test]
fn capi_null_pointers_and_invalid_args() {
    let bad_utf8: [c_char; 3] = [0xFFu8 as c_char, 0xFEu8 as c_char, 0];

    // SAFETY: Testing explicit null and invalid-arg handling across every C ABI function.
    unsafe {
        assert_eq!(siren_supports_family(ptr::null()), 0);
        assert_eq!(siren_supports_family(bad_utf8.as_ptr()), 0);

        assert_eq!(siren_verify_model(ptr::null()), SIREN_ERR_INVALID_USE);
        assert!(!last_error_string().is_empty());

        assert_eq!(siren_verify_model(bad_utf8.as_ptr()), SIREN_ERR_INVALID_USE);
        assert!(!last_error_string().is_empty());

        let mut engine: *mut SirenEngine = ptr::dangling_mut();
        assert_eq!(siren_load(ptr::null(), &mut engine), SIREN_ERR_INVALID_USE);
        assert!(engine.is_null());
        assert!(!last_error_string().is_empty());

        assert_eq!(
            siren_load(ptr::null(), ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );

        let mut bad_opt = SirenOptions {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(siren_load(&bad_opt, &mut engine), SIREN_ERR_INVALID_USE);
        bad_opt.struct_size = 1;
        assert_eq!(siren_load(&bad_opt, &mut engine), SIREN_ERR_INVALID_USE);

        let dir = FakeModelDir::new(&FakeModelConfig::default(), "capi_invalid_args");
        let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();

        let mut opt = SirenOptions {
            model_dir: bad_utf8.as_ptr(),
            ..Default::default()
        };
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);

        opt.model_dir = c_dir.as_ptr();
        opt.route = 99;
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);

        // threads = 0 means "engine picks (2)" and must succeed.
        opt.route = SIREN_ROUTE_CPU;
        opt.threads = 0;
        assert_eq!(siren_load(&opt, &mut engine), SIREN_OK);
        siren_unload(engine);
        engine = ptr::null_mut();

        opt.threads = -1;
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);
        opt.threads = 9;
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);

        opt.threads = 2;
        opt.dsp_lib_dir = bad_utf8.as_ptr();
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);
        opt.dsp_lib_dir = ptr::null();
        opt.pipeline_cache_dir = bad_utf8.as_ptr();
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);

        assert_eq!(siren_active_route(ptr::null()), SIREN_ROUTE_AUTO);
        assert_eq!(siren_is_hardware_yielded(ptr::null()), 0);
        assert_eq!(
            siren_get_model_info(ptr::null(), ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(
            siren_voice_at(ptr::null(), 0, ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(
            siren_speak(ptr::null_mut(), ptr::null(), ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(
            siren_prepare(ptr::null_mut(), SIREN_ROUTE_CPU),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(siren_memory_bytes(ptr::null(), SIREN_ROUTE_CPU), 0);
        assert_eq!(siren_yield(ptr::null_mut(), 100), SIREN_ERR_INVALID_USE);
        assert_eq!(siren_resume(ptr::null_mut()), SIREN_ERR_INVALID_USE);
        siren_hardware_listener_set(ptr::null_mut(), None, ptr::null_mut());
        siren_cancel(ptr::null_mut(), 1);
        siren_unload(ptr::null_mut());

        // Now load a valid engine and check per-call argument validation.
        let (_dir2, eng) = load_fake(
            &FakeModelConfig::default(),
            SIREN_ROUTE_CPU,
            "capi_valid_for_invalid_calls",
        );

        let mut bad_info = SirenModelInfo {
            struct_size: 1,
            ..Default::default()
        };
        assert_eq!(
            siren_get_model_info(eng, &mut bad_info),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(
            siren_get_model_info(eng, ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );

        let mut bad_voice = SirenVoice {
            struct_size: 1,
            ..Default::default()
        };
        assert_eq!(
            siren_voice_at(eng, 0, &mut bad_voice),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(
            siren_voice_at(eng, 0, ptr::null_mut()),
            SIREN_ERR_INVALID_USE
        );
        let mut voice = SirenVoice::default();
        assert_eq!(siren_voice_at(eng, -1, &mut voice), SIREN_ERR_INVALID_USE);
        assert_eq!(siren_voice_at(eng, 999, &mut voice), SIREN_ERR_INVALID_USE);

        let mut res = SirenResult {
            struct_size: size_of::<SirenResult>(),
            route: 77,
            samples: 77,
            ..Default::default()
        };
        assert_eq!(
            siren_speak(eng, ptr::null(), &mut res),
            SIREN_ERR_INVALID_USE
        );
        assert_eq!(res.route, SIREN_ROUTE_AUTO);
        assert_eq!(res.samples, 0);

        let mut bad_res = SirenResult {
            struct_size: 1,
            ..Default::default()
        };
        let hello = CString::new("hello").unwrap();
        let sp_ok = SirenSpeakParams {
            text: hello.as_ptr(),
            job: 1,
            on_audio: Some(noop_audio_cb),
            ..Default::default()
        };
        assert_eq!(
            siren_speak(eng, &sp_ok, &mut bad_res),
            SIREN_ERR_INVALID_USE
        );

        let mut sp = sp_ok;
        sp.struct_size = 1;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        sp = sp_ok;
        sp.text = ptr::null();
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        sp = sp_ok;
        sp.text = bad_utf8.as_ptr();
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        sp = sp_ok;
        sp.voice = bad_utf8.as_ptr();
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        sp = sp_ok;
        sp.route = 99;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        sp = sp_ok;
        sp.route = SIREN_ROUTE_NPU;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        // NULL `on_audio` is valid under Draft 6.
        sp = sp_ok;
        sp.on_audio = None;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_OK);
        assert!(res.samples > 0);
        assert_eq!(res.stopped, 0);

        // Zero job -> SIREN_ERR_INVALID_USE with populated route.
        sp = sp_ok;
        sp.job = 0;
        res.route = SIREN_ROUTE_AUTO;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);
        assert_eq!(res.route, SIREN_ROUTE_CPU);

        // Invalid speeds: 0.0, -1.0, NaN, Inf -> SIREN_ERR_INVALID_USE.
        for bad_speed in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            sp = sp_ok;
            sp.speed = bad_speed;
            assert_eq!(
                siren_speak(eng, &sp, &mut res),
                SIREN_ERR_INVALID_USE,
                "speed={bad_speed}"
            );
        }

        // Out-of-range finite positive speed -> SIREN_ERR_INVALID_USE.
        sp = sp_ok;
        sp.speed = 5.0;
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        // Unknown voice -> SIREN_ERR_INVALID_USE.
        let missing_voice = CString::new("no_such_voice").unwrap();
        sp = sp_ok;
        sp.voice = missing_voice.as_ptr();
        assert_eq!(siren_speak(eng, &sp, &mut res), SIREN_ERR_INVALID_USE);

        // `prepare` validates route.
        assert_eq!(siren_prepare(eng, SIREN_ROUTE_NPU), SIREN_ERR_INVALID_USE);
        assert_eq!(siren_prepare(eng, 99), SIREN_ERR_INVALID_USE);
        assert_eq!(siren_prepare(eng, SIREN_ROUTE_CPU), SIREN_OK);
        assert_eq!(siren_prepare(eng, SIREN_ROUTE_AUTO), SIREN_OK);

        // Negative timeout on yield -> SIREN_ERR_INVALID_USE.
        assert_eq!(siren_yield(eng, -5), SIREN_ERR_INVALID_USE);

        siren_unload(eng);
    }
}

#[test]
fn capi_short_struct_size_forward_compat() {
    let cfg = FakeModelConfig::default();
    let dir = FakeModelDir::new(&cfg, "capi_short_struct");
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();
    let sentinel = 0xCCu8;

    // Short SirenOptions: only up through `threads`.
    let opt_short_len = offset_of!(SirenOptions, low_priority);
    let mut opt_buf = vec![sentinel; size_of::<SirenOptions>()];
    // SAFETY: Buffer is allocated and sized for `SirenOptions`; we write aligned fields within `opt_short_len`.
    let engine = unsafe {
        let opt_ptr = opt_buf.as_mut_ptr() as *mut SirenOptions;
        ptr::addr_of_mut!((*opt_ptr).struct_size).write(opt_short_len);
        ptr::addr_of_mut!((*opt_ptr).model_dir).write(c_dir.as_ptr());
        ptr::addr_of_mut!((*opt_ptr).route).write(SIREN_ROUTE_CPU);
        ptr::addr_of_mut!((*opt_ptr).threads).write(2);

        let mut engine: *mut SirenEngine = ptr::null_mut();
        let rc = siren_load(opt_ptr, &mut engine);
        assert_eq!(rc, SIREN_OK);
        assert!(last_error_string().is_empty());
        engine
    };
    assert!(opt_buf[opt_short_len..].iter().all(|&b| b == sentinel));

    // Short SirenModelInfo: only up through `family`.
    let mi_short_len = offset_of!(SirenModelInfo, license);
    let mut mi_buf = vec![sentinel; size_of::<SirenModelInfo>()];
    // SAFETY: Buffer is sized for `SirenModelInfo` with `struct_size` set to `mi_short_len`.
    unsafe {
        let mi_ptr = mi_buf.as_mut_ptr() as *mut SirenModelInfo;
        ptr::addr_of_mut!((*mi_ptr).struct_size).write(mi_short_len);
        assert_eq!(siren_get_model_info(engine, mi_ptr), SIREN_OK);
        assert_eq!(ptr::addr_of!((*mi_ptr).struct_size).read(), mi_short_len);
        assert_eq!(
            cstr_to_string(ptr::addr_of!((*mi_ptr).family).read()),
            "fake"
        );
    }
    assert!(mi_buf[mi_short_len..].iter().all(|&b| b == sentinel));

    // Older caller passing pre-default_voice SirenModelInfo size.
    let mi_legacy_len = offset_of!(SirenModelInfo, default_voice);
    let mut mi_legacy_buf = vec![sentinel; size_of::<SirenModelInfo>()];
    // SAFETY: Buffer is sized for `SirenModelInfo` with `struct_size` set to `mi_legacy_len`.
    unsafe {
        let mi_ptr = mi_legacy_buf.as_mut_ptr() as *mut SirenModelInfo;
        ptr::addr_of_mut!((*mi_ptr).struct_size).write(mi_legacy_len);
        assert_eq!(siren_get_model_info(engine, mi_ptr), SIREN_OK);
        assert_eq!(ptr::addr_of!((*mi_ptr).struct_size).read(), mi_legacy_len);
        assert_eq!(
            cstr_to_string(ptr::addr_of!((*mi_ptr).id).read()),
            cfg.model_id
        );
        assert_eq!(
            cstr_to_string(ptr::addr_of!((*mi_ptr).family).read()),
            "fake"
        );
        assert_eq!(
            cstr_to_string(ptr::addr_of!((*mi_ptr).license).read()),
            "MIT"
        );
        assert_eq!(ptr::addr_of!((*mi_ptr).sample_rate).read(), cfg.sample_rate);
        assert_eq!(ptr::addr_of!((*mi_ptr).voices).read(), 2);
    }
    assert!(
        mi_legacy_buf[mi_legacy_len..]
            .iter()
            .all(|&b| b == sentinel)
    );

    // Short SirenVoice: only up through `id`.
    let v_short_len = offset_of!(SirenVoice, name);
    let mut v_buf = vec![sentinel; size_of::<SirenVoice>()];
    // SAFETY: Buffer is sized for `SirenVoice` with `struct_size` set to `v_short_len`.
    unsafe {
        let v_ptr = v_buf.as_mut_ptr() as *mut SirenVoice;
        ptr::addr_of_mut!((*v_ptr).struct_size).write(v_short_len);
        assert_eq!(siren_voice_at(engine, 0, v_ptr), SIREN_OK);
        assert_eq!(ptr::addr_of!((*v_ptr).struct_size).read(), v_short_len);
        assert_eq!(cstr_to_string(ptr::addr_of!((*v_ptr).id).read()), "v1");
    }
    assert!(v_buf[v_short_len..].iter().all(|&b| b == sentinel));

    // Short SirenSpeakParams (omitting `user` & `flags`) and short SirenResult (up through `route`).
    let sp_short_len = offset_of!(SirenSpeakParams, user);
    let mut sp_buf = vec![sentinel; size_of::<SirenSpeakParams>()];
    let r_short_len = offset_of!(SirenResult, fell_back);
    let mut r_buf = vec![sentinel; size_of::<SirenResult>()];
    let hello = CString::new("hello").unwrap();

    // SAFETY: Buffers are sized for their structs with `struct_size` limited to the short lengths.
    unsafe {
        let sp_ptr = sp_buf.as_mut_ptr() as *mut SirenSpeakParams;
        ptr::addr_of_mut!((*sp_ptr).struct_size).write(sp_short_len);
        ptr::addr_of_mut!((*sp_ptr).text).write(hello.as_ptr());
        ptr::addr_of_mut!((*sp_ptr).voice).write(ptr::null());
        ptr::addr_of_mut!((*sp_ptr).speed).write(1.0);
        ptr::addr_of_mut!((*sp_ptr).job).write(10);
        ptr::addr_of_mut!((*sp_ptr).route).write(SIREN_ROUTE_AUTO);
        ptr::addr_of_mut!((*sp_ptr).on_audio).write(Some(noop_audio_cb));

        let r_ptr = r_buf.as_mut_ptr() as *mut SirenResult;
        ptr::addr_of_mut!((*r_ptr).struct_size).write(r_short_len);

        assert_eq!(siren_speak(engine, sp_ptr, r_ptr), SIREN_OK);
        assert_eq!(ptr::addr_of!((*r_ptr).struct_size).read(), r_short_len);
        assert_eq!(ptr::addr_of!((*r_ptr).job).read(), 10);
        assert_eq!(ptr::addr_of!((*r_ptr).route).read(), SIREN_ROUTE_CPU);
        siren_unload(engine);
    }
    assert!(sp_buf[sp_short_len..].iter().all(|&b| b == sentinel));
    assert!(r_buf[r_short_len..].iter().all(|&b| b == sentinel));
}

#[test]
fn capi_verify_model_valid_and_tampered() {
    let dir = FakeModelDir::new(&FakeModelConfig::default(), "capi_verify");
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();

    // SAFETY: Valid NUL-terminated path.
    let ok_rc = unsafe { siren_verify_model(c_dir.as_ptr()) };
    assert_eq!(ok_rc, SIREN_OK);
    assert!(last_error_string().is_empty());

    // Tamper with config.json while preserving its byte length.
    let cfg_path = dir.path().join("config.json");
    let mut bytes = std::fs::read(&cfg_path).unwrap();
    assert!(!bytes.is_empty());
    let last = bytes.len() - 1;
    bytes[last] = if bytes[last] == b' ' { b'\n' } else { b' ' };
    std::fs::write(&cfg_path, &bytes).unwrap();

    // SAFETY: Valid NUL-terminated path.
    let err_rc = unsafe { siren_verify_model(c_dir.as_ptr()) };
    assert_eq!(err_rc, SIREN_ERR_MODEL_INVALID);
    let msg = last_error_string();
    assert!(
        msg.to_ascii_lowercase().contains("sha256"),
        "expected sha256 error detail, got: {msg}"
    );
}

#[test]
fn capi_end_to_end_speak_cancel_yield_resume_and_log() {
    let logs = Mutex::new(CapturedLogs::default());
    let _log_guard = LogGuard::acquire(&logs);

    let cfg = FakeModelConfig {
        model_id: "capi-e2e-v1".to_string(),
        ..Default::default()
    };
    let hooks = Arc::new(FakeHooks::default());
    let _hooks_guard = ScopedFakeHooks::new(cfg.model_id.clone(), Arc::clone(&hooks));

    let (_dir, engine) = load_fake(&cfg, SIREN_ROUTE_CPU, "capi_e2e");

    // SAFETY: `engine` is a valid live handle from `load_fake`.
    unsafe {
        assert_eq!(siren_active_route(engine), SIREN_ROUTE_CPU);

        let mut info = SirenModelInfo::default();
        assert_eq!(siren_get_model_info(engine, &mut info), SIREN_OK);
        assert_eq!(cstr_to_string(info.id), "capi-e2e-v1");
        assert_eq!(cstr_to_string(info.family), "fake");
        assert_eq!(cstr_to_string(info.license), "MIT");
        assert_eq!(info.sample_rate, 16_000);
        assert_eq!(info.voices, 2);
        assert_eq!(cstr_to_string(info.default_voice), "v1");
        assert_eq!(
            siren_memory_bytes(engine, SIREN_ROUTE_AUTO),
            info.memory_bytes
        );

        let mut voice = SirenVoice::default();
        assert_eq!(siren_voice_at(engine, 1, &mut voice), SIREN_OK);
        assert_eq!(cstr_to_string(voice.id), "v2");

        // Multi-sentence synthesis verifying exact text ranges and segment_end.
        let phrase = "Private alpha phrase. Secret beta sentence.";
        let c_phrase = CString::new(phrase).unwrap();
        let mut audio = CapturedAudio::default();
        let mut sp = SirenSpeakParams {
            text: c_phrase.as_ptr(),
            voice: ptr::null(),
            speed: 1.0,
            job: 1,
            on_audio: Some(capture_audio_cb),
            user: &mut audio as *mut _ as *mut c_void,
            ..Default::default()
        };
        let mut res = SirenResult::default();
        assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
        assert_eq!(res.job, 1);
        assert_eq!(res.route, SIREN_ROUTE_CPU);
        assert_eq!(res.stopped, 0);
        assert_eq!(res.fallbacks, 0);
        assert_eq!(res.text_done, phrase.len());
        assert_eq!(res.samples, audio.samples.len() as i64);
        assert!(audio.samples.iter().any(|&s| s != 0));
        assert_eq!(audio.sample_rate, 16_000);
        let seg_ends: Vec<_> = audio.ranges.iter().filter(|r| r.3 == 1).copied().collect();
        assert_eq!(seg_ends.len(), 2);
        assert_eq!(seg_ends[0].0, 0);
        assert_eq!(seg_ends[1].0, 1);
        assert_eq!(seg_ends[1].2, phrase.len());

        // Callback-driven stop (return 0) -> SIREN_OK with stopped=1.
        let mut cb_stop = CapturedAudio {
            stop_after_chunks: Some(1),
            ..Default::default()
        };
        sp.job = 2;
        sp.user = &mut cb_stop as *mut _ as *mut c_void;
        res = SirenResult::default();
        assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
        assert_eq!(res.stopped, 1);
        assert_eq!(cb_stop.chunks, 1);

        // Idle yield & resume.
        assert_eq!(siren_yield(engine, 1000), SIREN_OK);
        assert_eq!(siren_is_hardware_yielded(engine), 1);
        assert_eq!(
            hooks.yield_count.load(std::sync::atomic::Ordering::Acquire),
            1
        );
        assert_eq!(siren_resume(engine), SIREN_OK);
        assert_eq!(siren_is_hardware_yielded(engine), 0);
        // Idle resume is non-blocking and clears the model's yield latch via
        // on_clear_yield_idle() on the next speak() without calling on_resume().
        assert_eq!(
            hooks
                .resume_count
                .load(std::sync::atomic::Ordering::Acquire),
            0
        );
        sp.job = 3;
        sp.on_audio = Some(noop_audio_cb);
        sp.user = ptr::null_mut();
        res = SirenResult::default();
        assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
        assert_eq!(res.stopped, 0);
        assert!(res.samples > 0);

        siren_unload(engine);
    }

    // Cross-thread cancellation with step delay.
    let mut slow_cfg = FakeModelConfig {
        model_id: "capi-cancel-v1".to_string(),
        ..Default::default()
    };
    slow_cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 40,
            ..Default::default()
        },
    );
    let (_slow_dir, slow_engine) = load_fake(&slow_cfg, SIREN_ROUTE_CPU, "capi_xthread_cancel");
    let eng_addr = slow_engine as usize;
    let cancel_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(60));
        // SAFETY: `slow_engine` stays alive until after `cancel_thread.join()`.
        unsafe { siren_cancel(eng_addr as *mut SirenEngine, 42) };
    });

    let long_phrase = CString::new("one two three four five six seven eight nine ten").unwrap();
    let mut res = SirenResult::default();
    let sp = SirenSpeakParams {
        text: long_phrase.as_ptr(),
        job: 42,
        on_audio: Some(noop_audio_cb),
        ..Default::default()
    };
    // SAFETY: `slow_engine`, `sp`, and `res` are valid across the call.
    let cancel_rc = unsafe { siren_speak(slow_engine, &sp, &mut res) };
    cancel_thread.join().unwrap();
    assert_eq!(cancel_rc, SIREN_ERR_CANCELLED);
    // SAFETY: `slow_engine` is valid and `cancel_thread` has already joined.
    unsafe { siren_unload(slow_engine) };

    // Verify engine logs reached callback and contain zero spoken text.
    let captured = logs.lock().unwrap();
    assert!(
        !captured.lines.is_empty(),
        "expected at least one engine log line"
    );
    for (_lvl, line) in &captured.lines {
        assert!(!line.contains("Private alpha"));
        assert!(!line.contains("Secret beta"));
        assert!(!line.contains("one two three"));
    }
}

#[test]
fn capi_panic_in_family_held_inside_boundary() {
    // Panic during open on forced CPU -> SIREN_ERR_HARDWARE_FAILED with non-empty detail.
    let mut open_panic_cfg = FakeModelConfig {
        model_id: "capi-open-panic".to_string(),
        ..Default::default()
    };
    open_panic_cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            panic_on_open: true,
            ..Default::default()
        },
    );
    let open_dir = FakeModelDir::new(&open_panic_cfg, "capi_open_panic");
    let c_open_dir = CString::new(open_dir.path().to_str().unwrap()).unwrap();
    let opt = SirenOptions {
        model_dir: c_open_dir.as_ptr(),
        route: SIREN_ROUTE_CPU,
        threads: 2,
        ..Default::default()
    };
    let mut engine: *mut SirenEngine = ptr::null_mut();
    // SAFETY: Valid stack pointers for `siren_load`.
    let rc = unsafe { siren_load(&opt, &mut engine) };
    assert_eq!(rc, SIREN_ERR_HARDWARE_FAILED);
    assert!(engine.is_null());
    assert!(
        last_error_string().to_ascii_lowercase().contains("panic"),
        "expected panic detail, got: {}",
        last_error_string()
    );

    // Panic at step 1 on forced CPU -> SIREN_ERR_INTERNAL, then poisoned SIREN_ERR_HARDWARE_FAILED.
    let mut step_panic_cfg = FakeModelConfig {
        model_id: "capi-step-panic".to_string(),
        ..Default::default()
    };
    step_panic_cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            panic_at_step: 1,
            ..Default::default()
        },
    );
    let (_step_dir, step_engine) = load_fake(&step_panic_cfg, SIREN_ROUTE_CPU, "capi_step_panic");
    let text = CString::new("alpha beta gamma").unwrap();
    let mut sp = SirenSpeakParams {
        text: text.as_ptr(),
        job: 1,
        on_audio: Some(noop_audio_cb),
        ..Default::default()
    };
    let mut res = SirenResult::default();
    // SAFETY: `step_engine`, `sp`, and `res` are valid across calls.
    unsafe {
        assert_eq!(siren_speak(step_engine, &sp, &mut res), SIREN_ERR_INTERNAL);
        sp.job = 2;
        assert_eq!(
            siren_speak(step_engine, &sp, &mut res),
            SIREN_ERR_HARDWARE_FAILED
        );
        siren_unload(step_engine);
    }
}

#[test]
fn capi_standalone_c11_program_using_public_header() {
    let root = repo_root();
    let tmp_base = std::env::var_os("CARGO_TARGET_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target/tmp"));
    let target_dir = tmp_base.join("capi_c11_target");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());

    let build_out = Command::new(&cargo)
        .current_dir(&root)
        .args([
            "build",
            "--locked",
            "-j",
            "3",
            "--lib",
            "-p",
            "siren-abi",
            "--features",
            "test-family",
            "--target-dir",
        ])
        .arg(&target_dir)
        .output()
        .expect("run cargo build for libsiren.so");
    assert!(
        build_out.status.success(),
        "cargo build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build_out.stdout),
        String::from_utf8_lossy(&build_out.stderr)
    );

    let so_dir = target_dir.join("debug");
    assert!(
        so_dir.join("libsiren.so").exists(),
        "expected libsiren.so in {}",
        so_dir.display()
    );

    let smoke_c = root.join("crates/siren-abi/tests/capi_smoke.c");
    let smoke_bin = tmp_base.join("capi_smoke");
    let rpath_arg = format!("-Wl,-rpath,{}", so_dir.display());
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(root.join("include"))
        .arg(&smoke_c)
        .arg("-L")
        .arg(&so_dir)
        .arg(&rpath_arg)
        .args(["-lsiren", "-o"])
        .arg(&smoke_bin)
        .output()
        .expect("compile capi_smoke.c");
    assert!(
        cc_out.status.success(),
        "cc failed:\nstderr:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let fake_dir = FakeModelDir::new(&FakeModelConfig::default(), "capi_c11_smoke");
    let run_out = Command::new(&smoke_bin)
        .env("LD_LIBRARY_PATH", &so_dir)
        .arg(fake_dir.path())
        .output()
        .expect("run capi_smoke");
    let _ = std::fs::remove_file(&smoke_bin);
    assert!(
        run_out.status.success(),
        "capi_smoke failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
        run_out.status.code(),
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );
}

#[test]
fn capi_skip_routes_auto_forced_and_errors() {
    let dir = FakeModelDir::new(&FakeModelConfig::default(), "capi_skip_routes");
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();

    // 1. AUTO with SIREN_SKIP_GPU succeeds on CPU.
    {
        let opt = SirenOptions {
            model_dir: c_dir.as_ptr(),
            route: SIREN_ROUTE_AUTO,
            threads: 2,
            skip_routes: SIREN_SKIP_GPU,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack arguments.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_OK);
        assert!(!engine.is_null());
        // SAFETY: Valid loaded engine handle.
        assert_eq!(unsafe { siren_active_route(engine) }, SIREN_ROUTE_CPU);
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(engine) };
    }

    // 2. AUTO skipping every route returns SIREN_ERR_INVALID_USE with clear detail (Draft 14).
    {
        let opt = SirenOptions {
            model_dir: c_dir.as_ptr(),
            route: SIREN_ROUTE_AUTO,
            threads: 2,
            skip_routes: SIREN_SKIP_NPU | SIREN_SKIP_GPU | SIREN_SKIP_CPU,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack arguments.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_ERR_INVALID_USE);
        assert!(engine.is_null());
        let msg = last_error_string();
        assert!(
            msg.contains("skip_routes"),
            "expected clear skip_routes detail, got: {msg}"
        );
    }

    // 3. Forced route ignores skip_routes even when all skip bits are set.
    {
        let opt = SirenOptions {
            model_dir: c_dir.as_ptr(),
            route: SIREN_ROUTE_CPU,
            threads: 2,
            skip_routes: SIREN_SKIP_NPU | SIREN_SKIP_GPU | SIREN_SKIP_CPU,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack arguments.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_OK);
        assert!(!engine.is_null());
        // SAFETY: Valid loaded engine handle.
        assert_eq!(unsafe { siren_active_route(engine) }, SIREN_ROUTE_CPU);
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(engine) };
    }

    // 4. Unknown bits in skip_routes on AUTO return SIREN_ERR_INVALID_USE.
    for bad_mask in [0x01, 0x10, -1] {
        let opt = SirenOptions {
            model_dir: c_dir.as_ptr(),
            route: SIREN_ROUTE_AUTO,
            threads: 2,
            skip_routes: bad_mask,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack arguments.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_ERR_INVALID_USE, "bad_mask={bad_mask:#x}");
        assert!(engine.is_null());
    }

    // 5. Short struct_size ending before `skip_routes` defaults `skip_routes` to 0.
    {
        let short_size = offset_of!(SirenOptions, skip_routes);
        let opt = SirenOptions {
            struct_size: short_size,
            model_dir: c_dir.as_ptr(),
            route: SIREN_ROUTE_AUTO,
            threads: 2,
            skip_routes: SIREN_SKIP_NPU | SIREN_SKIP_GPU | SIREN_SKIP_CPU,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: `opt` is readable for `short_size` bytes.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_OK);
        assert!(!engine.is_null());
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(engine) };
    }

    // 6. AUTO with SIREN_SKIP_GPU still runs the engine speed test (HARDWARE_FAILED).
    {
        let mut slow_cfg = FakeModelConfig {
            samples_per_word: 800,
            speed_test_text: "one two three".to_string(),
            ..Default::default()
        };
        slow_cfg.route_behaviors.insert(
            Route::Cpu,
            FakeRouteBehavior {
                step_delay_ms: 80,
                ..Default::default()
            },
        );
        let slow_dir = FakeModelDir::new(&slow_cfg, "capi_skip_gpu_too_slow");
        let c_slow = CString::new(slow_dir.path().to_str().unwrap()).unwrap();
        let opt = SirenOptions {
            model_dir: c_slow.as_ptr(),
            route: SIREN_ROUTE_AUTO,
            threads: 2,
            skip_routes: SIREN_SKIP_GPU,
            ..Default::default()
        };
        let mut engine: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack arguments.
        let rc = unsafe { siren_load(&opt, &mut engine) };
        assert_eq!(rc, SIREN_ERR_HARDWARE_FAILED);
        assert!(engine.is_null());
    }
}

#[test]
fn capi_speak_flags_struct_size_garbage_and_unknown_bits() {
    let (_dir, eng) = load_fake(
        &FakeModelConfig::default(),
        SIREN_ROUTE_CPU,
        "capi_speak_flags_compat",
    );
    let text = CString::new("I read that book yesterday. Close the door.").unwrap();

    fn run_c_speak(
        eng: *mut SirenEngine,
        mut sp: SirenSpeakParams,
        caller_size: usize,
        garbage_after_flags_off: bool,
    ) -> (i32, CapturedAudio, SirenResult) {
        let mut cap = CapturedAudio::default();
        sp.struct_size = caller_size;
        sp.on_audio = Some(capture_audio_cb);
        sp.user = (&mut cap as *mut CapturedAudio).cast::<c_void>();

        let mut res = SirenResult::default();
        let rc = if garbage_after_flags_off {
            #[repr(C, align(8))]
            struct OldAndGarbage {
                bytes: [u8; 72],
            }
            let mut buf = OldAndGarbage {
                bytes: [0xFFu8; 72],
            };
            let old_len = offset_of!(SirenSpeakParams, flags);
            assert_eq!(
                old_len, 64,
                "LP64 siren_speak_params flags offset must be 64"
            );
            // SAFETY: Copy only the first 64 bytes of `sp`, leaving bytes 64..72 filled with 0xFF garbage.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (&sp as *const SirenSpeakParams).cast::<u8>(),
                    buf.bytes.as_mut_ptr(),
                    old_len,
                );
                siren_speak(eng, buf.bytes.as_ptr().cast::<SirenSpeakParams>(), &mut res)
            }
        } else {
            // SAFETY: `sp` is valid for `size_of::<SirenSpeakParams>()` >= `caller_size` bytes.
            unsafe { siren_speak(eng, &sp, &mut res) }
        };
        (rc, cap, res)
    }

    let base_sp = SirenSpeakParams {
        text: text.as_ptr(),
        job: 1,
        ..Default::default()
    };

    // 1. Full 72-byte struct with default flags=0 (rules on).
    assert_eq!(size_of::<SirenSpeakParams>(), 72);
    let (rc_default, cap_default, res_default) =
        run_c_speak(eng, base_sp, size_of::<SirenSpeakParams>(), false);
    assert_eq!(rc_default, SIREN_OK);
    assert!(!cap_default.samples.is_empty());
    assert_eq!(res_default.samples as usize, cap_default.samples.len());

    // 2. Old 64-byte struct_size (omits `flags`) succeeds and matches default.
    let old_size = offset_of!(SirenSpeakParams, flags);
    assert_eq!(old_size, 64);
    let (rc_old, cap_old, _) = run_c_speak(
        eng,
        SirenSpeakParams {
            job: 2,
            flags: 0x7FFF_FFFE, // must NOT be read when struct_size == 64
            ..base_sp
        },
        old_size,
        false,
    );
    assert_eq!(rc_old, SIREN_OK);
    assert_eq!(cap_old.samples, cap_default.samples);

    // 3. Garbage (0xFF) immediately after a 64-byte struct (and partial 66-byte flags) must NOT be read.
    for (idx, partial_size) in [old_size, old_size + 2].into_iter().enumerate() {
        let (rc_garbage, cap_garbage, _) = run_c_speak(
            eng,
            SirenSpeakParams {
                job: 3 + idx as i64,
                ..base_sp
            },
            partial_size,
            true,
        );
        assert_eq!(rc_garbage, SIREN_OK, "partial_size={partial_size}");
        assert_eq!(cap_garbage.samples, cap_default.samples);
    }

    // 4. Full 72-byte struct with SIREN_SPEAK_NO_PRONUNCIATION_RULES succeeds.
    let (rc_off, cap_off, _) = run_c_speak(
        eng,
        SirenSpeakParams {
            job: 5,
            flags: SIREN_SPEAK_NO_PRONUNCIATION_RULES,
            ..base_sp
        },
        size_of::<SirenSpeakParams>(),
        false,
    );
    assert_eq!(rc_off, SIREN_OK);
    assert_eq!(cap_off.samples, cap_default.samples);

    // 5. Unknown bits in `flags` return SIREN_ERR_INVALID_USE.
    for (idx, bad_flags) in [0x02, 0x03, 0x10, -1, i32::MIN].into_iter().enumerate() {
        let (rc_bad, cap_bad, _) = run_c_speak(
            eng,
            SirenSpeakParams {
                job: 10 + idx as i64,
                flags: bad_flags,
                ..base_sp
            },
            size_of::<SirenSpeakParams>(),
            false,
        );
        assert_eq!(
            rc_bad, SIREN_ERR_INVALID_USE,
            "expected INVALID_USE for unknown speak flags {bad_flags:#x}"
        );
        assert!(cap_bad.samples.is_empty());
    }

    // SAFETY: Unload valid handle once.
    unsafe { siren_unload(eng) };
}

#[cfg(feature = "kokoro")]
#[test]
fn capi_kokoro_pronunciation_rules_default_on_toggle_off_and_sentence_ranges() {
    let root = repo_root();
    let model_dir = [
        root.join(".local/scratch/kokoro-model"),
        root.join("../../scratch/kokoro-model"),
    ]
    .into_iter()
    .find(|p| p.join("siren.json").is_file() && p.join("siren-kokoro-82m-f16.gguf").is_file());
    let Some(model_dir) = model_dir else {
        eprintln!("SKIP: capi_kokoro_pronunciation_rules (kokoro-model not found)");
        return;
    };

    let c_dir = CString::new(model_dir.to_str().unwrap()).unwrap();
    let opt = SirenOptions {
        model_dir: c_dir.as_ptr(),
        route: SIREN_ROUTE_CPU,
        threads: 2,
        ..Default::default()
    };
    let mut eng: *mut SirenEngine = ptr::null_mut();
    // SAFETY: Valid stack arguments for `siren_load`.
    let rc = unsafe { siren_load(&opt, &mut eng) };
    assert_eq!(rc, SIREN_OK, "failed to load kokoro model");

    let text = "I read that book yesterday. She used to live in a quiet house.";
    let c_text = CString::new(text).unwrap();

    for (v_idx, voice_id) in ["af_heart", "bf_emma"].into_iter().enumerate() {
        let c_voice = CString::new(voice_id).unwrap();

        let run_with = |job: i64, flags: i32, struct_size: usize, garbage_tail: bool| {
            let mut cap = CapturedAudio::default();
            let sp = SirenSpeakParams {
                struct_size,
                text: c_text.as_ptr(),
                voice: c_voice.as_ptr(),
                speed: 1.0,
                job,
                route: SIREN_ROUTE_AUTO,
                on_audio: Some(capture_audio_cb),
                user: (&mut cap as *mut CapturedAudio).cast::<c_void>(),
                flags,
            };
            let mut res = SirenResult::default();
            let status = if garbage_tail {
                #[repr(C, align(8))]
                struct OldBuf([u8; 72]);
                let mut raw = OldBuf([0xFFu8; 72]);
                let old_len = offset_of!(SirenSpeakParams, flags);
                // SAFETY: Copy only the 64-byte prefix, leaving 0xFF garbage past struct_size.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (&sp as *const SirenSpeakParams).cast::<u8>(),
                        raw.0.as_mut_ptr(),
                        old_len,
                    );
                    siren_speak(eng, raw.0.as_ptr().cast::<SirenSpeakParams>(), &mut res)
                }
            } else {
                // SAFETY: `sp` is valid for `struct_size` bytes.
                unsafe { siren_speak(eng, &sp, &mut res) }
            };
            assert_eq!(status, SIREN_OK, "siren_speak failed for {voice_id}");
            (cap, res)
        };

        let base_job = (v_idx as i64) * 10 + 1;
        let full = size_of::<SirenSpeakParams>();
        let old = offset_of!(SirenSpeakParams, flags);

        let assert_sentence_ranges = |cap: &CapturedAudio, mode: &str| {
            let mut ranges: Vec<(i32, &str)> = Vec::new();
            for &(seg, start, end, seg_end) in &cap.ranges {
                assert!(start <= end && end <= text.len());
                if seg_end != 0 {
                    ranges.push((seg, &text[start..end]));
                }
            }
            assert_eq!(
                ranges,
                vec![
                    (0, "I read that book yesterday."),
                    (1, "She used to live in a quiet house."),
                ],
                "sentence ranges drifted with {mode} for {voice_id}"
            );
        };

        let (cap_on, res_on) = run_with(base_job, 0, full, false);
        assert_eq!(res_on.text_done, text.len());
        assert_eq!(res_on.unknown_symbols, 0);
        assert_sentence_ranges(&cap_on, "rules ON");

        let (cap_old_garbage, _) = run_with(base_job + 1, 0, old, true);
        assert_eq!(
            cap_old_garbage.samples, cap_on.samples,
            "64-byte caller with garbage tail must match rules ON for {voice_id}"
        );

        let (cap_off, res_off) = run_with(
            base_job + 2,
            SIREN_SPEAK_NO_PRONUNCIATION_RULES,
            full,
            false,
        );
        assert_eq!(res_off.text_done, text.len());
        assert_sentence_ranges(&cap_off, "rules OFF");
        assert_ne!(
            cap_off.samples, cap_on.samples,
            "rules OFF must differ from rules ON for {voice_id}"
        );

        let (cap_on_again, _) = run_with(base_job + 3, 0, full, false);
        assert_eq!(
            cap_on_again.samples, cap_on.samples,
            "switching rules OFF -> ON must restore byte-equal PCM for {voice_id}"
        );
    }

    // SAFETY: Unload valid engine handle once.
    unsafe { siren_unload(eng) };
}

#[test]
fn capi_rough_text_and_invalid_utf8() {
    let logs = Mutex::new(CapturedLogs::default());
    let _log_guard = LogGuard::acquire(&logs);

    let (_dir, eng) = load_fake(
        &FakeModelConfig::default(),
        SIREN_ROUTE_CPU,
        "capi_rough_text",
    );
    let hello = CString::new("hello").unwrap();

    // 1. Multiple invalid UTF-8 byte patterns in `text` and `voice` -> INVALID_USE, 0 callbacks, zeroed result.
    let bad_utf8_cases: [&[u8]; 5] = [
        &[0x80, 0],
        &[0xC3, 0],
        &[0xC0, 0xAF, 0],
        &[0xED, 0xA0, 0x80, 0],
        &[0xFF, 0xFE, 0],
    ];
    for (idx, bad_bytes) in bad_utf8_cases.into_iter().enumerate() {
        let bad_ptr = bad_bytes.as_ptr().cast::<c_char>();
        for (is_voice, text_ptr, voice_ptr) in [
            (false, bad_ptr, ptr::null()),
            (true, hello.as_ptr(), bad_ptr),
        ] {
            let mut cap = CapturedAudio::default();
            let sp = SirenSpeakParams {
                text: text_ptr,
                voice: voice_ptr,
                speed: 1.0,
                job: 1 + (idx as i64) * 2 + i64::from(is_voice),
                on_audio: Some(capture_audio_cb),
                user: (&mut cap as *mut CapturedAudio).cast::<c_void>(),
                ..Default::default()
            };
            let mut res = SirenResult {
                struct_size: size_of::<SirenResult>(),
                route: 99,
                samples: 99,
                text_done: 99,
                unknown_symbols: 99,
                ..Default::default()
            };
            // SAFETY: Pointers reference live NUL-terminated buffers and stack structs.
            let rc = unsafe { siren_speak(eng, &sp, &mut res) };
            assert_eq!(
                rc, SIREN_ERR_INVALID_USE,
                "invalid UTF-8 case {idx} (voice={is_voice})"
            );
            assert_eq!(cap.chunks, 0);
            assert_eq!(res.route, SIREN_ROUTE_AUTO);
            assert_eq!(res.samples, 0);
            assert_eq!(res.text_done, 0);
            assert_eq!(res.unknown_symbols, 0);
        }
    }

    // 2. Empty, ASCII whitespace, and Unicode whitespace -> SIREN_ERR_INPUT, 0 callbacks, 0 samples.
    for (idx, ws) in ["", "   \t\r\n  ", "\u{00A0}\u{2003}\u{3000}"]
        .into_iter()
        .enumerate()
    {
        let c_ws = CString::new(ws).unwrap();
        let mut cap = CapturedAudio::default();
        let sp = SirenSpeakParams {
            text: c_ws.as_ptr(),
            speed: 1.0,
            job: 20 + idx as i64,
            on_audio: Some(capture_audio_cb),
            user: (&mut cap as *mut CapturedAudio).cast::<c_void>(),
            ..Default::default()
        };
        let mut res = SirenResult::default();
        // SAFETY: Valid C string and live stack structs.
        let rc = unsafe { siren_speak(eng, &sp, &mut res) };
        assert_eq!(rc, SIREN_ERR_INPUT, "whitespace case {ws:?}");
        assert_eq!(cap.chunks, 0);
        assert_eq!(res.samples, 0);
    }

    // 3. Multi-sentence rough text.
    let unpunct = "alpha beta gamma delta epsilon zeta eta theta iota kappa "
        .repeat(22)
        .trim_end()
        .to_string();
    let mega = "a".repeat(10_000);
    let rough = format!(
        "Visit https://example.com/search?q=rust&page=2 today. \
         if (x != 0) {{ println!(\"hi\"); }} or opt?.unwrap(). \
         **Bold** and *italic* text. \
         \u{00AB}Hello.\u{00BB} \u{00AB}Wait!\u{00BB} she said. \
         Emoji 😀🎉 and scripts 你好世界 مرحبا. \
         Control \x01\x07\x1B\x7Fend. \
         {unpunct}. \
         {mega}."
    );
    let expected_spans = siren_core::sentences::split_sentences(&rough);
    assert!(expected_spans.len() >= 8);

    let c_rough = CString::new(rough.as_str()).unwrap();
    let mut cap = CapturedAudio::default();
    let sp = SirenSpeakParams {
        text: c_rough.as_ptr(),
        speed: 1.0,
        job: 100,
        on_audio: Some(capture_audio_cb),
        user: (&mut cap as *mut CapturedAudio).cast::<c_void>(),
        ..Default::default()
    };
    let mut res = SirenResult::default();
    // SAFETY: Valid C string, loaded engine, and live stack structs.
    let rc = unsafe { siren_speak(eng, &sp, &mut res) };
    assert_eq!(rc, SIREN_OK);
    assert_eq!(res.samples, cap.samples.len() as i64);
    assert_eq!(res.text_done, expected_spans.last().unwrap().end);

    let mut seg_ends = Vec::new();
    let mut prev_seg = -1i32;
    for &(seg, start, end, seg_end) in &cap.ranges {
        assert!(start <= end && end <= rough.len());
        assert!(rough.is_char_boundary(start));
        assert!(rough.is_char_boundary(end));
        assert!(seg >= prev_seg, "segment went backwards");
        prev_seg = seg;
        if seg_end != 0 {
            assert_eq!(seg_end, 1);
            seg_ends.push((seg, start, end));
        }
    }
    assert_eq!(seg_ends.len(), expected_spans.len());
    for (i, (&(seg, start, end), &sp_exp)) in seg_ends.iter().zip(expected_spans.iter()).enumerate()
    {
        assert_eq!(seg, i as i32);
        assert_eq!((start, end), (sp_exp.start, sp_exp.end));
    }

    // SAFETY: Unload valid handle once.
    unsafe { siren_unload(eng) };

    // Verify captured logs contain zero spoken text.
    let captured = logs.lock().unwrap();
    for (_lvl, line) in &captured.lines {
        assert!(!line.contains("example.com"));
        assert!(!line.contains("println"));
        assert!(!line.contains("Bold"));
        assert!(!line.contains("你好世界"));
        assert!(!line.contains("alpha beta"));
    }
}
