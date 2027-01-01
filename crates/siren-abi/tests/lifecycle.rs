// SPDX-License-Identifier: MIT

//! C ABI lifecycle, dual-engine concurrency, speech-during-unload, and resource-leak tests.

use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use siren::*;
use siren_core::family::Route;
use siren_engine::fake_family::{
    FakeModelConfig, FakeModelDir, FakeRouteBehavior, make_unique_model_id,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn find_local_model_dir(subdir: &str) -> Option<PathBuf> {
    let root = repo_root();
    [
        root.join(".local/scratch").join(subdir),
        root.join("../../scratch").join(subdir),
    ]
    .into_iter()
    .find(|p| p.join("siren.json").is_file())
}

fn load_c_engine(model_dir: &Path, route: i32, threads: i32) -> *mut SirenEngine {
    let c_dir = CString::new(model_dir.to_str().expect("utf8 path")).expect("CString");
    let mut opt = SirenOptions::default();
    // SAFETY: `opt` is valid for `size_of::<SirenOptions>()` bytes.
    unsafe { siren_options_init(&mut opt, std::mem::size_of::<SirenOptions>()) };
    opt.model_dir = c_dir.as_ptr();
    opt.route = route;
    opt.threads = threads;

    let mut engine: *mut SirenEngine = ptr::null_mut();
    // SAFETY: All pointers refer to live stack values for the duration of `siren_load`.
    let rc = unsafe { siren_load(&opt, &mut engine) };
    assert_eq!(
        rc,
        SIREN_OK,
        "siren_load failed (rc={rc}): {}",
        // SAFETY: `siren_last_error()` always returns a valid NUL-terminated UTF-8 string.
        unsafe { CStr::from_ptr(siren_last_error()) }.to_string_lossy()
    );
    assert!(!engine.is_null());
    engine
}

// SAFETY: Callback signature matches `SirenAudioFn`; returns 1 to continue.
unsafe extern "C" fn count_audio_cb(chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    // SAFETY: `chunk` is valid during the callback; `user` points to `&AtomicUsize`.
    let (c, total) = unsafe { (&*chunk, &*(user as *const AtomicUsize)) };
    total.fetch_add(c.count, Ordering::Relaxed);
    1
}

struct UnloadSyncState {
    first_chunk: (Mutex<bool>, Condvar),
    hold_in_cb_ms: u64,
    cb_finished: AtomicBool,
    unload_returned: AtomicBool,
    cb_after_unload: AtomicBool,
    chunks: AtomicUsize,
}

// SAFETY: Callback signature matches `SirenAudioFn`; returns 1 to continue.
unsafe extern "C" fn sync_audio_cb(_chunk: *const SirenChunk, user: *mut c_void) -> i32 {
    // SAFETY: `user` points to a live `UnloadSyncState` outliving `siren_speak`.
    let state = unsafe { &*(user as *const UnloadSyncState) };
    if state.unload_returned.load(Ordering::Acquire) {
        state.cb_after_unload.store(true, Ordering::Release);
    }
    let n = state.chunks.fetch_add(1, Ordering::AcqRel);
    if n == 0 {
        let (mu, cv) = &state.first_chunk;
        let mut g = mu.lock().unwrap();
        *g = true;
        cv.notify_all();
        drop(g);
        if state.hold_in_cb_ms > 0 {
            thread::sleep(Duration::from_millis(state.hold_in_cb_ms));
            state.cb_finished.store(true, Ordering::Release);
        }
    }
    1
}

#[cfg(target_os = "linux")]
#[derive(Debug, Clone, Copy)]
struct ProcResources {
    threads: usize,
    fds: usize,
    rss_kb: u64,
}

#[cfg(target_os = "linux")]
fn read_proc_resources() -> ProcResources {
    let status = fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
    let mut threads = 0usize;
    let mut rss_kb = 0u64;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Threads:")
            && let Some(num) = rest.split_whitespace().next()
        {
            threads = num.parse().expect("parse Threads");
        } else if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(num) = rest.split_whitespace().next()
        {
            rss_kb = num.parse().expect("parse VmRSS");
        }
    }
    let fds = fs::read_dir("/proc/self/fd")
        .expect("read /proc/self/fd")
        .count();
    ProcResources {
        threads,
        fds,
        rss_kb,
    }
}

#[cfg(target_os = "linux")]
fn count_mapped_model_files() -> usize {
    let maps = fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    maps.lines()
        .filter(|line| line.ends_with(".gguf") || line.ends_with(".safetensors"))
        .count()
}

#[cfg(target_os = "linux")]
fn wait_for_resources_settle(expected_threads: usize, expected_fds: usize) -> ProcResources {
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        let cur = read_proc_resources();
        if cur.threads <= expected_threads && cur.fds <= expected_fds {
            return cur;
        }
        if Instant::now() >= deadline {
            return cur;
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn lifecycle_capi_two_engines_at_once() {
    let mut cfg_a = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-dual-a"),
        sample_rate: 16_000,
        ..Default::default()
    };
    cfg_a.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 20,
            ..Default::default()
        },
    );
    let cfg_b = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-dual-b"),
        sample_rate: 32_000,
        ..Default::default()
    };

    let dir_a = FakeModelDir::new(&cfg_a, "capi_lc_dual_a");
    let dir_b = FakeModelDir::new(&cfg_b, "capi_lc_dual_b");

    let eng_a = load_c_engine(dir_a.path(), SIREN_ROUTE_CPU, 2);
    let eng_b = load_c_engine(dir_b.path(), SIREN_ROUTE_CPU, 2);

    let eng_a_addr = eng_a as usize;
    let eng_b_addr = eng_b as usize;
    let sync_a = Arc::new(UnloadSyncState {
        first_chunk: (Mutex::new(false), Condvar::new()),
        hold_in_cb_ms: 0,
        cb_finished: AtomicBool::new(false),
        unload_returned: AtomicBool::new(false),
        cb_after_unload: AtomicBool::new(false),
        chunks: AtomicUsize::new(0),
    });
    let sync_a_t = Arc::clone(&sync_a);

    let th_a = thread::spawn(move || {
        let text = CString::new("one two three four five six seven eight nine ten").unwrap();
        let mut sp = SirenSpeakParams::default();
        // SAFETY: `sp` is valid for `size_of::<SirenSpeakParams>()` bytes.
        unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
        sp.text = text.as_ptr();
        sp.job = 100;
        sp.on_audio = Some(sync_audio_cb);
        sp.user = Arc::as_ptr(&sync_a_t) as *mut c_void;
        let mut res = SirenResult::default();
        // SAFETY: `eng_a_addr` is kept alive until after `th_a.join()`.
        let rc = unsafe { siren_speak(eng_a_addr as *mut SirenEngine, &sp, &mut res) };
        (rc, res)
    });

    let th_b = thread::spawn(move || {
        let text = CString::new("alpha beta gamma delta.").unwrap();
        let samples = AtomicUsize::new(0);
        let mut sp = SirenSpeakParams::default();
        // SAFETY: `sp` is valid for `size_of::<SirenSpeakParams>()` bytes.
        unsafe { siren_speak_params_init(&mut sp, std::mem::size_of::<SirenSpeakParams>()) };
        sp.text = text.as_ptr();
        sp.job = 200;
        sp.on_audio = Some(count_audio_cb);
        sp.user = &samples as *const AtomicUsize as *mut c_void;
        let mut res = SirenResult::default();
        // SAFETY: `eng_b_addr` is kept alive until after `th_b.join()`.
        let rc = unsafe { siren_speak(eng_b_addr as *mut SirenEngine, &sp, &mut res) };
        (rc, res, samples.load(Ordering::Relaxed))
    });

    {
        let (mu, cv) = &sync_a.first_chunk;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard);
    }
    // Cancel engine A while engine B continues unaffected.
    // SAFETY: `eng_a` is valid until unloaded below.
    unsafe { siren_cancel(eng_a, 100) };

    let (rc_a, _res_a) = th_a.join().expect("join A");
    let (rc_b, res_b, samples_b) = th_b.join().expect("join B");
    assert_eq!(rc_a, SIREN_ERR_CANCELLED);
    assert_eq!(rc_b, SIREN_OK);
    assert!(samples_b > 0);
    assert_eq!(res_b.samples, samples_b as i64);

    // Unload A; B must remain fully functional.
    // SAFETY: `eng_a` has no active calls and is unloaded once.
    unsafe { siren_unload(eng_a) };

    let text = CString::new("Still works.").unwrap();
    let samples = AtomicUsize::new(0);
    let sp = SirenSpeakParams {
        text: text.as_ptr(),
        job: 201,
        on_audio: Some(count_audio_cb),
        user: &samples as *const AtomicUsize as *mut c_void,
        ..Default::default()
    };
    let mut res = SirenResult::default();
    // SAFETY: `eng_b` is still alive and valid.
    let rc_b2 = unsafe { siren_speak(eng_b, &sp, &mut res) };
    assert_eq!(rc_b2, SIREN_OK);
    assert!(samples.load(Ordering::Relaxed) > 0);

    // SAFETY: `eng_b` is unloaded once after all calls finish.
    unsafe { siren_unload(eng_b) };
}

#[test]
fn lifecycle_capi_repeated_load_speak_unload() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-repeat"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "capi_lc_repeat");
    let phrase = CString::new("First sentence. Second sentence.").unwrap();

    for i in 0..25i64 {
        let engine = load_c_engine(dir.path(), SIREN_ROUTE_CPU, 2);
        let mut info = SirenModelInfo::default();
        let mut voice = SirenVoice::default();
        let samples = AtomicUsize::new(0);
        let sp = SirenSpeakParams {
            text: phrase.as_ptr(),
            job: i + 1,
            on_audio: Some(count_audio_cb),
            user: &samples as *const AtomicUsize as *mut c_void,
            ..Default::default()
        };
        let mut res = SirenResult::default();
        // SAFETY: `engine` and all stack structs are valid across each C ABI call.
        unsafe {
            assert_eq!(siren_get_model_info(engine, &mut info), SIREN_OK);
            assert!(info.voices >= 1);
            assert_eq!(siren_voice_at(engine, 0, &mut voice), SIREN_OK);
            assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
            assert!(samples.load(Ordering::Relaxed) > 0);
            assert_eq!(res.samples, samples.load(Ordering::Relaxed) as i64);
            siren_unload(engine);
        }
    }
}

#[test]
fn lifecycle_capi_speech_during_siren_unload() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-unload-speak"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 25,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&cfg, "capi_lc_unload_speak");
    let engine = load_c_engine(dir.path(), SIREN_ROUTE_CPU, 2);

    let sync = Arc::new(UnloadSyncState {
        first_chunk: (Mutex::new(false), Condvar::new()),
        hold_in_cb_ms: 60,
        cb_finished: AtomicBool::new(false),
        unload_returned: AtomicBool::new(false),
        cb_after_unload: AtomicBool::new(false),
        chunks: AtomicUsize::new(0),
    });
    let sync_t = Arc::clone(&sync);
    let eng_addr = engine as usize;

    let speak_thread = thread::spawn(move || {
        let text =
            CString::new("one two three four five six seven eight nine ten. second sentence here.")
                .unwrap();
        let sp = SirenSpeakParams {
            text: text.as_ptr(),
            job: 301,
            on_audio: Some(sync_audio_cb),
            user: Arc::as_ptr(&sync_t) as *mut c_void,
            ..Default::default()
        };
        let mut res = SirenResult::default();
        // SAFETY: `siren_speak` enters before `siren_unload` is called (synchronized via `first_chunk`),
        // and `siren_unload` drains `siren_speak` before freeing `SirenEngine`.
        let rc = unsafe { siren_speak(eng_addr as *mut SirenEngine, &sp, &mut res) };
        (rc, res)
    });

    {
        let (mu, cv) = &sync.first_chunk;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard, "expected first chunk before siren_unload");
    }

    // Call siren_unload while siren_speak is actively executing inside its callback.
    let t0 = Instant::now();
    // SAFETY: `engine` was returned by `siren_load` and is unloaded once; `siren_speak` is already entered.
    unsafe { siren_unload(engine) };
    let elapsed = t0.elapsed();
    assert!(
        sync.cb_finished.load(Ordering::Acquire),
        "siren_unload returned before active audio callback completed"
    );
    sync.unload_returned.store(true, Ordering::Release);

    let (rc, res) = speak_thread.join().expect("join siren_speak");
    assert_eq!(rc, SIREN_ERR_CANCELLED);
    assert_eq!(res.route, SIREN_ROUTE_CPU);
    assert!(res.samples > 0);
    assert!(!sync.cb_after_unload.load(Ordering::Acquire));
    assert!(
        elapsed < Duration::from_secs(2),
        "siren_unload during speech took {elapsed:?}"
    );
}

#[test]
fn lifecycle_capi_speech_during_siren_unload_while_yielded() {
    let mut cfg = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-unload-yielded"),
        ..Default::default()
    };
    cfg.route_behaviors.insert(
        Route::Cpu,
        FakeRouteBehavior {
            step_delay_ms: 20,
            ..Default::default()
        },
    );
    let dir = FakeModelDir::new(&cfg, "capi_lc_unload_yielded");
    let engine = load_c_engine(dir.path(), SIREN_ROUTE_CPU, 2);

    let sync = Arc::new(UnloadSyncState {
        first_chunk: (Mutex::new(false), Condvar::new()),
        hold_in_cb_ms: 0,
        cb_finished: AtomicBool::new(false),
        unload_returned: AtomicBool::new(false),
        cb_after_unload: AtomicBool::new(false),
        chunks: AtomicUsize::new(0),
    });
    let sync_t = Arc::clone(&sync);
    let eng_addr = engine as usize;

    let speak_thread = thread::spawn(move || {
        let text = CString::new("one two three four five six seven eight nine ten.").unwrap();
        let sp = SirenSpeakParams {
            text: text.as_ptr(),
            job: 401,
            on_audio: Some(sync_audio_cb),
            user: Arc::as_ptr(&sync_t) as *mut c_void,
            ..Default::default()
        };
        let mut res = SirenResult::default();
        // SAFETY: `siren_speak` is entered before `siren_yield` and `siren_unload`.
        let rc = unsafe { siren_speak(eng_addr as *mut SirenEngine, &sp, &mut res) };
        (rc, res)
    });

    {
        let (mu, cv) = &sync.first_chunk;
        let guard = mu.lock().unwrap();
        let (guard, _) = cv
            .wait_timeout_while(guard, Duration::from_secs(2), |s| !*s)
            .unwrap();
        assert!(*guard);
    }

    // SAFETY: `engine` is valid while yielding, then unloaded once.
    unsafe {
        assert_eq!(siren_yield(engine, 2_000), SIREN_OK);
        siren_unload(engine);
    }

    let (rc, _res) = speak_thread.join().expect("join siren_speak");
    assert_eq!(rc, SIREN_ERR_CANCELLED);
}

#[test]
fn lifecycle_capi_sized_struct_writes_zero_padding_bytes() {
    let sentinel = 0xA5u8;

    // SirenOptions tail padding (52..56 on LP64) must be zeroed over sentinel memory.
    let opt_size = std::mem::size_of::<SirenOptions>();
    let mut opt_raw = vec![sentinel; opt_size];
    let mut opt_box = Box::new(SirenOptions::default());
    // SAFETY: Filling `opt_box` raw bytes with sentinel before `siren_options_init` overwrites it.
    unsafe {
        ptr::write_bytes(
            opt_box.as_mut() as *mut SirenOptions as *mut u8,
            sentinel,
            opt_size,
        );
        siren_options_init(opt_box.as_mut(), opt_size);
        ptr::copy_nonoverlapping(
            opt_box.as_ref() as *const SirenOptions as *const u8,
            opt_raw.as_mut_ptr(),
            opt_size,
        );
    }
    let sr_end = std::mem::offset_of!(SirenOptions, skip_routes) + std::mem::size_of::<i32>();
    assert!(
        opt_raw[sr_end..opt_size].iter().all(|&b| b == 0),
        "SirenOptions tail padding was not zeroed: {:?}",
        &opt_raw[sr_end..opt_size]
    );

    // SirenSpeakParams has internal padding between `speed` and `job`, `route` and `on_audio`, and tail.
    let sp_size = std::mem::size_of::<SirenSpeakParams>();
    let mut sp_box = Box::new(SirenSpeakParams::default());
    let mut sp_raw = vec![sentinel; sp_size];
    // SAFETY: Filling `sp_box` with sentinel bytes before `siren_speak_params_init` overwrites it.
    unsafe {
        ptr::write_bytes(
            sp_box.as_mut() as *mut SirenSpeakParams as *mut u8,
            sentinel,
            sp_size,
        );
        siren_speak_params_init(sp_box.as_mut(), sp_size);
        ptr::copy_nonoverlapping(
            sp_box.as_ref() as *const SirenSpeakParams as *const u8,
            sp_raw.as_mut_ptr(),
            sp_size,
        );
    }
    let sp_pad1_start = std::mem::offset_of!(SirenSpeakParams, speed) + std::mem::size_of::<f32>();
    let sp_pad1_end = std::mem::offset_of!(SirenSpeakParams, job);
    assert!(
        sp_raw[sp_pad1_start..sp_pad1_end].iter().all(|&b| b == 0),
        "SirenSpeakParams speed->job padding was not zeroed: {:?}",
        &sp_raw[sp_pad1_start..sp_pad1_end]
    );
    let sp_pad2_start = std::mem::offset_of!(SirenSpeakParams, route) + std::mem::size_of::<i32>();
    let sp_pad2_end = std::mem::offset_of!(SirenSpeakParams, on_audio);
    assert!(
        sp_raw[sp_pad2_start..sp_pad2_end].iter().all(|&b| b == 0),
        "SirenSpeakParams route->on_audio padding was not zeroed: {:?}",
        &sp_raw[sp_pad2_start..sp_pad2_end]
    );
    let sp_tail_start = std::mem::offset_of!(SirenSpeakParams, flags) + std::mem::size_of::<i32>();
    assert!(
        sp_raw[sp_tail_start..sp_size].iter().all(|&b| b == 0),
        "SirenSpeakParams tail padding was not zeroed: {:?}",
        &sp_raw[sp_tail_start..sp_size]
    );

    // SirenHardwareEvent has internal padding between `reason` and `job`.
    let he_size = std::mem::size_of::<SirenHardwareEvent>();
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-pad-result"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "capi_lc_pad_result");
    let engine = load_c_engine(dir.path(), SIREN_ROUTE_CPU, 2);
    let phrase = CString::new("Hello.").unwrap();
    let samples = AtomicUsize::new(0);
    let sp = SirenSpeakParams {
        text: phrase.as_ptr(),
        job: 1,
        on_audio: Some(count_audio_cb),
        user: &samples as *const AtomicUsize as *mut c_void,
        ..Default::default()
    };
    let r_size = std::mem::size_of::<SirenResult>();
    let mut r_box = Box::new(SirenResult::default());
    let mut r_raw = vec![sentinel; r_size];
    // SAFETY: `r_box` is filled with sentinel, `struct_size` set to `r_size`, then overwritten by `siren_speak`.
    unsafe {
        ptr::write_bytes(
            r_box.as_mut() as *mut SirenResult as *mut u8,
            sentinel,
            r_size,
        );
        r_box.struct_size = r_size;
        assert_eq!(siren_speak(engine, &sp, r_box.as_mut()), SIREN_OK);
        ptr::copy_nonoverlapping(
            r_box.as_ref() as *const SirenResult as *const u8,
            r_raw.as_mut_ptr(),
            r_size,
        );
        siren_unload(engine);
    }
    assert_eq!(he_size, 40);
    assert!(
        r_raw.iter().any(|&b| b != sentinel),
        "SirenResult was not written"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn lifecycle_capi_no_thread_fd_or_memory_leaks() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(&exe)
        .env("MALLOC_ARENA_MAX", "1")
        .env("MALLOC_MMAP_THRESHOLD_", "131072")
        .args([
            "--test-threads=1",
            "--exact",
            "lifecycle_capi_leak_probe_subprocess",
            "--ignored",
            "--nocapture",
        ])
        .output()
        .expect("spawn isolated capi leak probe");

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "isolated capi leak probe failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[cfg(target_os = "linux")]
#[test]
#[ignore]
fn lifecycle_capi_leak_probe_subprocess() {
    let cfg = FakeModelConfig {
        model_id: make_unique_model_id("capi-lc-leak"),
        ..Default::default()
    };
    let dir = FakeModelDir::new(&cfg, "capi_lc_leak");
    let phrase = CString::new("Alpha beta gamma delta.").unwrap();

    let run_cycle = |i: i64| {
        let engine = load_c_engine(dir.path(), SIREN_ROUTE_CPU, 2);
        let samples = AtomicUsize::new(0);
        let sp = SirenSpeakParams {
            text: phrase.as_ptr(),
            job: i + 1,
            on_audio: Some(count_audio_cb),
            user: &samples as *const AtomicUsize as *mut c_void,
            ..Default::default()
        };
        let mut res = SirenResult::default();
        // SAFETY: `engine` and stack structs are valid across `siren_speak` and `siren_unload`.
        unsafe {
            assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
            assert!(samples.load(Ordering::Relaxed) > 0);
            siren_unload(engine);
        }
    };

    for i in 0..5 {
        run_cycle(i);
    }
    let baseline = wait_for_resources_settle(1, usize::MAX);

    for i in 5..35 {
        run_cycle(i);
    }
    let after = wait_for_resources_settle(baseline.threads, baseline.fds);

    assert_eq!(
        after.threads, baseline.threads,
        "C ABI thread leak: baseline={baseline:?} after={after:?}"
    );
    assert_eq!(
        after.fds, baseline.fds,
        "C ABI fd leak: baseline={baseline:?} after={after:?}"
    );
    assert!(
        after.rss_kb <= baseline.rss_kb + 8_192,
        "C ABI RSS leak: baseline={baseline:?} after={after:?}"
    );
    eprintln!(
        "[lifecycle_capi] fake 30x: threads {}->{}, fds {}->{}, rss_kb {}->{}",
        baseline.threads, after.threads, baseline.fds, after.fds, baseline.rss_kb, after.rss_kb
    );

    // Optional real Kokoro + Phonon C ABI alternating cycle when both families are compiled in
    // and local model files exist.
    // SAFETY: Static NUL-terminated C string literals.
    let both_compiled = unsafe {
        siren_supports_family(c"kokoro".as_ptr()) == 1
            && siren_supports_family(c"phonon".as_ptr()) == 1
    };
    if both_compiled
        && let (Some(kokoro_dir), Some(phonon_dir)) = (
            find_local_model_dir("kokoro-model"),
            find_local_model_dir("phonon-model"),
        )
    {
        let short_phrase = CString::new("Hello.").unwrap();
        let run_real_pair = |round: i64| {
            for model_dir in [&kokoro_dir, &phonon_dir] {
                let engine = load_c_engine(model_dir, SIREN_ROUTE_CPU, 2);
                let samples = AtomicUsize::new(0);
                let sp = SirenSpeakParams {
                    text: short_phrase.as_ptr(),
                    job: round + 1,
                    on_audio: Some(count_audio_cb),
                    user: &samples as *const AtomicUsize as *mut c_void,
                    ..Default::default()
                };
                let mut res = SirenResult::default();
                // SAFETY: `engine` and stack structs are valid across `siren_speak` and `siren_unload`.
                unsafe {
                    assert_eq!(siren_speak(engine, &sp, &mut res), SIREN_OK);
                    assert!(samples.load(Ordering::Relaxed) > 0);
                    siren_unload(engine);
                }
            }
        };

        run_real_pair(0);
        let real_base = wait_for_resources_settle(baseline.threads, baseline.fds);
        run_real_pair(1);
        let real_after = wait_for_resources_settle(real_base.threads, real_base.fds);

        assert_eq!(
            real_after.threads, real_base.threads,
            "C ABI real model thread leak: base={real_base:?} after={real_after:?}"
        );
        assert_eq!(
            real_after.fds, real_base.fds,
            "C ABI real model fd leak: base={real_base:?} after={real_after:?}"
        );
        assert_eq!(
            count_mapped_model_files(),
            0,
            "C ABI model .gguf/.safetensors mmap remained mapped after unload"
        );
        assert!(
            real_after.rss_kb <= real_base.rss_kb + 8_192,
            "C ABI real model RSS leak: base={real_base:?} after={real_after:?}"
        );
        eprintln!(
            "[lifecycle_capi] real kokoro+phonon 2x: threads {}->{}, fds {}->{}, rss_kb {}->{}",
            real_base.threads,
            real_after.threads,
            real_base.fds,
            real_after.fds,
            real_base.rss_kb,
            real_after.rss_kb
        );
    }
}
