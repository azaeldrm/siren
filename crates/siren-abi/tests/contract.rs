// SPDX-License-Identifier: MIT

//! Shared engine contract interface & behavior tests (Draft 6 Section 8, C ABI side).

use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren::*;
use siren_core::family::Route;
use siren_engine::fake_family::{
    FakeModelConfig, FakeModelDir, FakeRouteBehavior, make_unique_model_id,
};

fn load_cpu(cfg: &FakeModelConfig, tag: &str) -> (FakeModelDir, *mut SirenEngine) {
    let dir = FakeModelDir::new(cfg, tag);
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();
    let mut opt = SirenOptions::default();
    // SAFETY: `opt` is valid stack storage for `SirenOptions`.
    unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
    opt.model_dir = c_dir.as_ptr();
    opt.route = SIREN_ROUTE_CPU;
    let mut engine: *mut SirenEngine = ptr::null_mut();
    // SAFETY: All pointers reference live stack values for `siren_load`.
    let rc = unsafe { siren_load(&opt, &mut engine) };
    assert_eq!(rc, SIREN_OK, "siren_load failed: rc={rc}");
    assert!(!engine.is_null());
    (dir, engine)
}

#[derive(Default)]
struct EventCapture {
    events: Vec<(i32, i32, i32, i64, f64)>,
}

// SAFETY: Callback signature matches `SirenHardwareFn`; `user` points to `&Mutex<EventCapture>`.
unsafe extern "C" fn record_hw_event(ev: *const SirenHardwareEvent, user: *mut c_void) {
    // SAFETY: `ev` is valid for the duration of the callback; `user` stays valid until cleared/unloaded.
    let (e, cap) = unsafe { (&*ev, &*(user as *const Mutex<EventCapture>)) };
    assert_eq!(e.struct_size, std::mem::size_of::<SirenHardwareEvent>());
    cap.lock()
        .unwrap()
        .events
        .push((e.r#type, e.route, e.reason, e.job, e.waited_ms));
}

fn wait_for_event(
    cap: &Mutex<EventCapture>,
    event_type: i32,
    timeout: Duration,
) -> Option<(i32, i32, i32, i64, f64)> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(found) = cap
            .lock()
            .unwrap()
            .events
            .iter()
            .copied()
            .find(|e| e.0 == event_type)
        {
            return Some(found);
        }
        if Instant::now() >= deadline {
            return None;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn contract_enums_version_and_status_names_literal() {
    assert_eq!(SIREN_ABI_VERSION, 1);
    // SAFETY: Pure constant return.
    assert_eq!(unsafe { siren_abi_version() }, 1);

    let statuses = [
        (SIREN_OK, 0, "OK"),
        (SIREN_ERR_INVALID_USE, 1, "INVALID_USE"),
        (SIREN_ERR_OUT_OF_MEMORY, 2, "OUT_OF_MEMORY"),
        (SIREN_ERR_MODEL_INVALID, 3, "MODEL_INVALID"),
        (SIREN_ERR_HARDWARE_FAILED, 4, "HARDWARE_FAILED"),
        (SIREN_ERR_NPU_BUSY, 5, "NPU_BUSY"),
        (SIREN_ERR_ENGINE_BUSY, 6, "ENGINE_BUSY"),
        (SIREN_ERR_CANCELLED, 7, "CANCELLED"),
        (SIREN_ERR_TIMEOUT, 8, "TIMEOUT"),
        (SIREN_ERR_INPUT, 9, "INPUT"),
        (SIREN_ERR_INPUT_TOO_LONG, 10, "INPUT_TOO_LONG"),
        (SIREN_ERR_PERMISSION, 11, "PERMISSION"),
        (SIREN_ERR_INTERNAL, 12, "INTERNAL"),
    ];
    for (c_val, num, name) in statuses {
        assert_eq!(c_val, num);
        // SAFETY: `siren_status_name` always returns a valid static NUL-terminated string.
        let got = unsafe { CStr::from_ptr(siren_status_name(num)) }
            .to_str()
            .unwrap();
        assert_eq!(got, name);
    }
    for bad in [i32::MIN, -1, 13, 99, i32::MAX] {
        // SAFETY: `siren_status_name` always returns a valid static NUL-terminated string.
        let got = unsafe { CStr::from_ptr(siren_status_name(bad)) }
            .to_str()
            .unwrap();
        assert_eq!(got, "UNKNOWN");
    }

    assert_eq!(SIREN_ROUTE_AUTO, 0);
    assert_eq!(SIREN_ROUTE_NPU, 1);
    assert_eq!(SIREN_ROUTE_GPU, 2);
    assert_eq!(SIREN_ROUTE_CPU, 3);

    assert_eq!(SIREN_LOG_INFO, 0);
    assert_eq!(SIREN_LOG_WARN, 1);

    assert_eq!(SIREN_EVENT_YIELDED, 0);
    assert_eq!(SIREN_EVENT_RESUMED, 1);
    assert_eq!(SIREN_EVENT_WAITING, 2);
    assert_eq!(SIREN_EVENT_FELL_BACK, 3);
    assert_eq!(SIREN_EVENT_RETURNED, 4);
    assert_eq!(SIREN_EVENT_NPU_DROPPED, 5);

    assert_eq!(SIREN_REASON_NONE, 0);
    assert_eq!(SIREN_REASON_NPU_BUSY, 1);
    assert_eq!(SIREN_REASON_NPU_FAILED, 2);
    assert_eq!(SIREN_REASON_NOT_SUPPORTED, 3);
    assert_eq!(SIREN_REASON_APP_REQUEST, 4);
}

#[test]
fn contract_init_defaults_monotonic_job_and_last_error_thread_local() {
    let mut opt = SirenOptions::default();
    // SAFETY: Valid stack storage.
    unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
    assert_eq!(opt.route, SIREN_ROUTE_AUTO);
    assert_eq!(opt.threads, 0);
    assert_eq!(opt.low_priority, 1);
    assert_eq!(opt.npu_wait_ms, 1000);
    assert_eq!(opt.skip_routes, 0);

    let mut sp1 = SirenSpeakParams::default();
    let mut sp2 = SirenSpeakParams::default();
    // SAFETY: Valid stack storage.
    unsafe {
        siren_speak_params_init(&mut sp1, std::mem::size_of::<SirenSpeakParams>());
        siren_speak_params_init(&mut sp2, std::mem::size_of::<SirenSpeakParams>());
    }
    assert!(sp1.job >= 1 && sp1.job < (1i64 << 53));
    assert!(sp2.job > sp1.job && sp2.job < (1i64 << 53));
    assert_eq!(sp1.route, SIREN_ROUTE_AUTO);
    assert!(sp1.on_audio.is_none());

    // Cause a failure on this thread; verify `siren_last_error()` is non-empty here
    // and empty on a fresh sibling thread.
    // SAFETY: Null model triggers `SIREN_ERR_INVALID_USE` and populates thread-local detail.
    let rc = unsafe { siren_verify_model(ptr::null()) };
    assert_eq!(rc, SIREN_ERR_INVALID_USE);
    // SAFETY: `siren_last_error()` is always non-null and NUL-terminated.
    let main_err = unsafe { CStr::from_ptr(siren_last_error()) }
        .to_str()
        .unwrap()
        .to_string();
    assert!(!main_err.is_empty());

    let other_err = thread::spawn(|| {
        // SAFETY: `siren_last_error()` is always non-null and NUL-terminated.
        unsafe { CStr::from_ptr(siren_last_error()) }
            .to_str()
            .unwrap()
            .to_string()
    })
    .join()
    .unwrap();
    assert_eq!(other_err, "");
}

struct StopState {
    chunks: AtomicUsize,
}

// SAFETY: Returns 0 on the first chunk to stop cleanly (Draft 6 polarity: 1=continue, 0=stop).
unsafe extern "C" fn stop_after_one_cb(_chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    // SAFETY: `user` points to `&StopState`.
    let st = unsafe { &*(user as *const StopState) };
    st.chunks.fetch_add(1, Ordering::Relaxed);
    0
}

#[test]
fn contract_audio_listener_polarity_and_nullable() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("contract-audio-pol"),
        ..Default::default()
    };
    let (_dir, eng) = load_cpu(&cfg, "contract_audio_pol");
    let text = CString::new("First sentence. Second sentence. Third sentence.").unwrap();

    // 1. Return 0 stops cleanly: SIREN_OK with stopped=1 and 1 chunk.
    let stop_state = StopState {
        chunks: AtomicUsize::new(0),
    };
    let mut sp = SirenSpeakParams::default();
    // SAFETY: Valid stack struct.
    unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
    sp.text = text.as_ptr();
    sp.on_audio = Some(stop_after_one_cb);
    sp.user = &stop_state as *const StopState as *mut c_void;
    let mut res = SirenResult::default();
    // SAFETY: Valid live engine handle and stack structs.
    let rc = unsafe { siren_speak(eng, &sp, &mut res) };
    assert_eq!(rc, SIREN_OK);
    assert_eq!(res.stopped, 1);
    assert_eq!(res.job, sp.job);
    assert_eq!(stop_state.chunks.load(Ordering::Relaxed), 1);

    // 2. NULL `on_audio` succeeds and synthesizes full output with stopped=0.
    // SAFETY: Valid stack struct.
    unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
    sp.text = text.as_ptr();
    sp.on_audio = None;
    sp.user = ptr::null_mut();
    res = SirenResult::default();
    // SAFETY: Valid live engine handle and stack structs.
    let rc_null = unsafe { siren_speak(eng, &sp, &mut res) };
    assert_eq!(rc_null, SIREN_OK);
    assert_eq!(res.stopped, 0);
    assert!(res.samples > 0);
    assert_eq!(res.text_done, text.to_bytes().len());

    // SAFETY: Unload valid handle once.
    unsafe { siren_unload(eng) };
}

struct CancelStartState {
    started: (Mutex<bool>, Condvar),
}

// SAFETY: Signals first chunk and returns 1 to continue until cancelled.
unsafe extern "C" fn signal_first_chunk_cb(_chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    // SAFETY: `user` points to `&CancelStartState`.
    let st = unsafe { &*(user as *const CancelStartState) };
    let (mu, cv) = &st.started;
    let mut g = mu.lock().unwrap();
    if !*g {
        *g = true;
        cv.notify_all();
    }
    1
}

#[test]
fn contract_cancel_zero_cancels_current_job() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("contract-cancel-zero"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 25,
            ..Default::default()
        },
    );
    let (_dir, eng) = load_cpu(&cfg, "contract_cancel_zero");
    let sync = Arc::new(CancelStartState {
        started: (Mutex::new(false), Condvar::new()),
    });
    let sync_t = Arc::clone(&sync);
    let eng_addr = eng as usize;

    let th = thread::spawn(move || {
        let text = CString::new("one two three four five six seven eight nine ten").unwrap();
        let mut sp = SirenSpeakParams::default();
        // SAFETY: Valid stack struct.
        unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
        sp.text = text.as_ptr();
        sp.on_audio = Some(signal_first_chunk_cb);
        sp.user = Arc::as_ptr(&sync_t) as *mut c_void;
        let mut res = SirenResult::default();
        // SAFETY: `eng_addr` outlives `th.join()`.
        unsafe { siren_speak(eng_addr as *mut SirenEngine, &sp, &mut res) }
    });

    let (mu, cv) = &sync.started;
    let g = mu.lock().unwrap();
    let (g, _) = cv
        .wait_timeout_while(g, Duration::from_secs(2), |s| !*s)
        .unwrap();
    assert!(*g);
    drop(g);

    // SAFETY: `eng` is valid and `0` cancels the current active job.
    unsafe { siren_cancel(eng, 0) };
    let rc = th.join().unwrap();
    assert_eq!(rc, SIREN_ERR_CANCELLED);

    // SAFETY: Unload valid handle once.
    unsafe { siren_unload(eng) };
}

struct YieldInCallbackState {
    eng: *mut SirenEngine,
    triggered: AtomicBool,
    nonzero_rc: AtomicI32,
    zero_rc: AtomicI32,
}

// SAFETY: Tests Draft 6 yield rules inside the audio callback.
unsafe extern "C" fn yield_in_cb(chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    let _ = chunk;
    // SAFETY: `user` points to `&YieldInCallbackState`.
    let st = unsafe { &*(user as *const YieldInCallbackState) };
    if !st.triggered.swap(true, Ordering::AcqRel) {
        // Non-zero timeout inside listener must fail with INVALID_USE.
        // SAFETY: `st.eng` is the active engine handle for this call.
        let rc_nz = unsafe { siren_yield(st.eng, 100) };
        st.nonzero_rc.store(rc_nz, Ordering::Release);
        // Zero timeout requests yield without waiting and returns TIMEOUT.
        // SAFETY: `st.eng` is the active engine handle for this call.
        let rc_z = unsafe { siren_yield(st.eng, 0) };
        st.zero_rc.store(rc_z, Ordering::Release);
    }
    1
}

#[test]
fn contract_yield_in_callback_and_hardware_events_order_and_unload() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("contract-yield-ev"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 10,
            ..Default::default()
        },
    );
    let (_dir, eng) = load_cpu(&cfg, "contract_yield_ev");
    let ev_cap = Arc::new(Mutex::new(EventCapture::default()));

    // SAFETY: `ev_cap` remains alive until cleared/unloaded below.
    unsafe {
        siren_hardware_listener_set(
            eng,
            Some(record_hw_event),
            Arc::as_ptr(&ev_cap) as *mut c_void,
        );
    }

    let cb_state = YieldInCallbackState {
        eng,
        triggered: AtomicBool::new(false),
        nonzero_rc: AtomicI32::new(-1),
        zero_rc: AtomicI32::new(-1),
    };
    let eng_addr = eng as usize;
    let cb_state_addr = &cb_state as *const YieldInCallbackState as usize;
    let speak_th = thread::spawn(move || {
        let text = CString::new("First sentence. Second sentence.").unwrap();
        let mut sp = SirenSpeakParams::default();
        // SAFETY: Valid stack struct.
        unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
        sp.text = text.as_ptr();
        sp.on_audio = Some(yield_in_cb);
        sp.user = cb_state_addr as *mut c_void;
        let mut res = SirenResult::default();
        // SAFETY: `eng_addr` and `cb_state_addr` outlive `speak_th.join()`.
        unsafe { siren_speak(eng_addr as *mut SirenEngine, &sp, &mut res) }
    });

    // Wait for YIELDED event emitted when job hits its next safe point.
    let yielded = wait_for_event(&ev_cap, SIREN_EVENT_YIELDED, Duration::from_secs(2))
        .expect("expected SIREN_EVENT_YIELDED");
    assert_eq!(yielded.0, SIREN_EVENT_YIELDED);
    assert_eq!(yielded.1, SIREN_ROUTE_CPU);
    assert_eq!(yielded.2, SIREN_REASON_APP_REQUEST);
    // SAFETY: Engine is now yielded.
    assert_eq!(unsafe { siren_is_hardware_yielded(eng) }, 1);

    assert_eq!(
        cb_state.nonzero_rc.load(Ordering::Acquire),
        SIREN_ERR_INVALID_USE
    );
    assert_eq!(cb_state.zero_rc.load(Ordering::Acquire), SIREN_ERR_TIMEOUT);

    // Resume so the job finishes cleanly.
    // SAFETY: Valid live handle.
    assert_eq!(unsafe { siren_resume(eng) }, SIREN_OK);
    let resumed = wait_for_event(&ev_cap, SIREN_EVENT_RESUMED, Duration::from_secs(2))
        .expect("expected SIREN_EVENT_RESUMED");
    assert_eq!(resumed.0, SIREN_EVENT_RESUMED);
    assert_eq!(resumed.1, SIREN_ROUTE_CPU);
    assert_eq!(resumed.2, SIREN_REASON_APP_REQUEST);

    assert_eq!(speak_th.join().unwrap(), SIREN_OK);

    // Verify ordering: YIELDED appeared before RESUMED.
    let types: Vec<i32> = ev_cap.lock().unwrap().events.iter().map(|e| e.0).collect();
    let y_pos = types
        .iter()
        .position(|&t| t == SIREN_EVENT_YIELDED)
        .unwrap();
    let r_pos = types
        .iter()
        .position(|&t| t == SIREN_EVENT_RESUMED)
        .unwrap();
    assert!(y_pos < r_pos, "expected YIELDED before RESUMED: {types:?}");

    // Unload drains dispatcher; zero further events may arrive afterwards.
    // SAFETY: Unload valid handle once.
    unsafe { siren_unload(eng) };
    let count_after_unload = ev_cap.lock().unwrap().events.len();
    thread::sleep(Duration::from_millis(50));
    assert_eq!(ev_cap.lock().unwrap().events.len(), count_after_unload);
}

#[test]
fn contract_skip_routes_draft14() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("contract-skip-routes-d14"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "contract_skip_routes_d14");
    let c_dir = CString::new(dir.path().to_str().unwrap()).unwrap();

    // 1. AUTO bit (0x01) and all three concrete bits (0x0e) return SIREN_ERR_INVALID_USE
    //    without probing NPU or Vulkan.
    let npu_before = siren_hexagon::probe_call_count();
    let vk_before = siren_vulkan::library_open_count();
    for bad in [
        1 << SIREN_ROUTE_AUTO,
        SIREN_SKIP_NPU | SIREN_SKIP_GPU | SIREN_SKIP_CPU,
        0x10,
        -1,
    ] {
        let mut opt = SirenOptions::default();
        // SAFETY: Valid stack storage.
        unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
        opt.model_dir = c_dir.as_ptr();
        opt.route = SIREN_ROUTE_AUTO;
        opt.skip_routes = bad;
        let mut eng: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack pointers.
        let rc = unsafe { siren_load(&opt, &mut eng) };
        assert_eq!(rc, SIREN_ERR_INVALID_USE, "bad skip_routes={bad:#x}");
        assert!(eng.is_null());
    }
    assert_eq!(siren_hexagon::probe_call_count(), npu_before);
    assert_eq!(siren_vulkan::library_open_count(), vk_before);

    // 2. Fixed route ignores skip_routes (AUTO bit, all three, or own route).
    for mask in [
        1 << SIREN_ROUTE_AUTO,
        SIREN_SKIP_NPU | SIREN_SKIP_GPU | SIREN_SKIP_CPU,
        SIREN_SKIP_CPU,
    ] {
        let mut opt = SirenOptions::default();
        // SAFETY: Valid stack storage.
        unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
        opt.model_dir = c_dir.as_ptr();
        opt.route = SIREN_ROUTE_CPU;
        opt.skip_routes = mask;
        let mut eng: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack pointers.
        let rc = unsafe { siren_load(&opt, &mut eng) };
        assert_eq!(rc, SIREN_OK, "fixed CPU mask={mask:#x}");
        assert!(!eng.is_null());
        // SAFETY: Valid handle.
        assert_eq!(unsafe { siren_active_route(eng) }, SIREN_ROUTE_CPU);
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(eng) };
    }

    // 3. AUTO + SIREN_SKIP_GPU succeeds on CPU without opening Vulkan.
    {
        let vk_pre = siren_vulkan::library_open_count();
        let mut opt = SirenOptions::default();
        // SAFETY: Valid stack storage.
        unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
        opt.model_dir = c_dir.as_ptr();
        opt.route = SIREN_ROUTE_AUTO;
        opt.skip_routes = SIREN_SKIP_GPU;
        let mut eng: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack pointers.
        let rc = unsafe { siren_load(&opt, &mut eng) };
        assert_eq!(rc, SIREN_OK);
        assert!(!eng.is_null());
        // SAFETY: Valid handle.
        assert_eq!(unsafe { siren_active_route(eng) }, SIREN_ROUTE_CPU);
        assert_eq!(siren_vulkan::library_open_count(), vk_pre);
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(eng) };
    }

    // 4. AUTO + SIREN_SKIP_NPU succeeds without probing NPU.
    {
        let npu_pre = siren_hexagon::probe_call_count();
        let mut opt = SirenOptions::default();
        // SAFETY: Valid stack storage.
        unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
        opt.model_dir = c_dir.as_ptr();
        opt.route = SIREN_ROUTE_AUTO;
        opt.skip_routes = SIREN_SKIP_NPU;
        let mut eng: *mut SirenEngine = ptr::null_mut();
        // SAFETY: Valid stack pointers.
        let rc = unsafe { siren_load(&opt, &mut eng) };
        assert_eq!(rc, SIREN_OK);
        assert!(!eng.is_null());
        assert_eq!(siren_hexagon::probe_call_count(), npu_pre);
        // SAFETY: Unload valid handle once.
        unsafe { siren_unload(eng) };
    }
}
