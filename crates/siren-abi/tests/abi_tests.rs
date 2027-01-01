use std::ffi::{CStr, CString};
use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;
use std::ptr;

use siren::log::siren_log_set;
use siren::*;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn abi_version_and_status_names() {
    // SAFETY: Pure constant return.
    assert_eq!(unsafe { siren_abi_version() }, SIREN_ABI_VERSION);
    let expected = [
        (SIREN_OK, "OK"),
        (SIREN_ERR_INVALID_USE, "INVALID_USE"),
        (SIREN_ERR_OUT_OF_MEMORY, "OUT_OF_MEMORY"),
        (SIREN_ERR_MODEL_INVALID, "MODEL_INVALID"),
        (SIREN_ERR_HARDWARE_FAILED, "HARDWARE_FAILED"),
        (SIREN_ERR_NPU_BUSY, "NPU_BUSY"),
        (SIREN_ERR_ENGINE_BUSY, "ENGINE_BUSY"),
        (SIREN_ERR_CANCELLED, "CANCELLED"),
        (SIREN_ERR_TIMEOUT, "TIMEOUT"),
        (SIREN_ERR_INPUT, "INPUT"),
        (SIREN_ERR_INPUT_TOO_LONG, "INPUT_TOO_LONG"),
        (SIREN_ERR_PERMISSION, "PERMISSION"),
        (SIREN_ERR_INTERNAL, "INTERNAL"),
        (999, "UNKNOWN"),
        (-1, "UNKNOWN"),
    ];
    for (code, name) in expected {
        // SAFETY: `siren_status_name` always returns a valid static NUL-terminated string.
        let got = unsafe { CStr::from_ptr(siren_status_name(code)) }
            .to_str()
            .unwrap();
        assert_eq!(got, name, "status={code}");
    }
}

#[test]
fn param_init_handles_full_short_and_null() {
    // Null and tiny sizes must be safely ignored.
    // SAFETY: Null pointer is explicitly handled.
    unsafe {
        siren_options_init(ptr::null_mut(), size_of::<SirenOptions>());
        siren_speak_params_init(ptr::null_mut(), size_of::<SirenSpeakParams>());
    }

    let mut full_opt = SirenOptions {
        struct_size: 0,
        model_dir: ptr::dangling(),
        route: 99,
        threads: 99,
        low_priority: 99,
        npu_wait_ms: 99,
        dsp_lib_dir: ptr::dangling(),
        pipeline_cache_dir: ptr::dangling(),
        skip_routes: 99,
    };
    // SAFETY: `full_opt` is valid for `size_of::<SirenOptions>()` bytes.
    unsafe { siren_options_init(&mut full_opt, size_of::<SirenOptions>()) };
    assert_eq!(full_opt.struct_size, size_of::<SirenOptions>());
    assert!(full_opt.model_dir.is_null());
    assert_eq!(full_opt.route, SIREN_ROUTE_AUTO);
    assert_eq!(full_opt.threads, 0);
    assert_eq!(full_opt.low_priority, 1);
    assert_eq!(full_opt.npu_wait_ms, 1000);
    assert!(full_opt.dsp_lib_dir.is_null());
    assert!(full_opt.pipeline_cache_dir.is_null());
    assert_eq!(full_opt.skip_routes, 0);

    // Older caller passing only up through `threads`.
    let short_len = offset_of!(SirenOptions, low_priority);
    let sentinel = 0xAAu8;
    let mut raw = vec![sentinel; size_of::<SirenOptions>()];
    // SAFETY: `raw` holds a full aligned buffer of `SirenOptions` size.
    unsafe {
        siren_options_init(raw.as_mut_ptr() as *mut SirenOptions, short_len);
        let written_size = *(raw.as_ptr() as *const usize);
        assert_eq!(written_size, short_len);
    }
    assert!(raw[short_len..].iter().all(|&b| b == sentinel));

    let mut full_sp = SirenSpeakParams {
        struct_size: 0,
        text: ptr::dangling(),
        voice: ptr::dangling(),
        speed: 9.0,
        job: 0,
        route: 99,
        on_audio: None,
        user: ptr::dangling_mut(),
        flags: 0x7F,
    };
    // SAFETY: `full_sp` is valid for `size_of::<SirenSpeakParams>()` bytes.
    unsafe { siren_speak_params_init(&mut full_sp, size_of::<SirenSpeakParams>()) };
    assert_eq!(full_sp.struct_size, size_of::<SirenSpeakParams>());
    assert!(full_sp.text.is_null());
    assert!(full_sp.voice.is_null());
    assert_eq!(full_sp.speed, 1.0);
    assert!(full_sp.job >= 1 && full_sp.job < (1i64 << 53));
    assert_eq!(full_sp.route, SIREN_ROUTE_AUTO);
    assert!(full_sp.on_audio.is_none());
    assert!(full_sp.user.is_null());
    assert_eq!(full_sp.flags, 0);
}

#[test]
fn supports_family_reflects_compiled_features_and_handles_null() {
    // SAFETY: Null pointer is explicitly handled.
    assert_eq!(unsafe { siren_supports_family(ptr::null()) }, 0);
    let unknown = CString::new("does_not_exist").unwrap();
    // SAFETY: `unknown` is a valid NUL-terminated C string.
    assert_eq!(unsafe { siren_supports_family(unknown.as_ptr()) }, 0);

    for &fam in siren_families::compiled_families() {
        let c = CString::new(fam).unwrap();
        // SAFETY: `c` is a valid NUL-terminated C string.
        assert_eq!(unsafe { siren_supports_family(c.as_ptr()) }, 1);
    }
}

#[test]
fn stubs_and_log_set_do_not_crash() {
    // SAFETY: Safe stub calls with valid or null pointers.
    unsafe {
        siren_log_set(None, ptr::null_mut());
        let mut engine: *mut SirenEngine = ptr::dangling_mut();
        assert_eq!(siren_load(ptr::null(), &mut engine), SIREN_ERR_INVALID_USE);
        assert!(engine.is_null());
        assert!(!siren_last_error().is_null());
        assert!(!CStr::from_ptr(siren_last_error()).to_bytes().is_empty());

        let opt = SirenOptions::default();
        assert_eq!(siren_load(&opt, &mut engine), SIREN_ERR_INVALID_USE);
        assert!(engine.is_null());
        assert!(!CStr::from_ptr(siren_last_error()).to_bytes().is_empty());

        assert_eq!(siren_active_route(ptr::null()), SIREN_ROUTE_AUTO);
        assert_eq!(siren_is_hardware_yielded(ptr::null()), 0);
        assert_eq!(siren_verify_model(ptr::null()), SIREN_ERR_INVALID_USE);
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
    }
}

#[test]
fn c_header_struct_layouts_match_rust() {
    let header_dir = repo_root().join("include");
    let out_dir =
        PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
    let c_src = out_dir.join("siren_layout_check.c");
    let c_bin = out_dir.join("siren_layout_check");

    let program = format!(
        r#"
#include <stddef.h>
#include <stdio.h>
#include "siren.h"

#define CHECK_SIZE(T, expected) do {{ \
    if (sizeof(T) != (expected)) {{ \
        fprintf(stderr, "sizeof(%s): C=%zu Rust=%zu\n", #T, sizeof(T), (size_t)(expected)); \
        return 1; \
    }} \
}} while (0)

#define CHECK_OFF(T, f, expected) do {{ \
    if (offsetof(T, f) != (expected)) {{ \
        fprintf(stderr, "offsetof(%s, %s): C=%zu Rust=%zu\n", #T, #f, offsetof(T, f), (size_t)(expected)); \
        return 1; \
    }} \
}} while (0)

int main(void) {{
    CHECK_SIZE(siren_hardware_event, {he_sz});
    CHECK_OFF(siren_hardware_event, struct_size, {he_ss});
    CHECK_OFF(siren_hardware_event, type, {he_ty});
    CHECK_OFF(siren_hardware_event, route, {he_rt});
    CHECK_OFF(siren_hardware_event, reason, {he_rs});
    CHECK_OFF(siren_hardware_event, job, {he_jb});
    CHECK_OFF(siren_hardware_event, waited_ms, {he_wm});

    CHECK_SIZE(siren_options, {opt_sz});
    CHECK_OFF(siren_options, struct_size, {opt_ss});
    CHECK_OFF(siren_options, model_dir, {opt_md});
    CHECK_OFF(siren_options, route, {opt_rt});
    CHECK_OFF(siren_options, threads, {opt_th});
    CHECK_OFF(siren_options, low_priority, {opt_lp});
    CHECK_OFF(siren_options, npu_wait_ms, {opt_nw});
    CHECK_OFF(siren_options, dsp_lib_dir, {opt_dsp});
    CHECK_OFF(siren_options, pipeline_cache_dir, {opt_pc});
    CHECK_OFF(siren_options, skip_routes, {opt_sr});

    CHECK_SIZE(siren_model_info, {mi_sz});
    CHECK_OFF(siren_model_info, struct_size, {mi_ss});
    CHECK_OFF(siren_model_info, id, {mi_id});
    CHECK_OFF(siren_model_info, name, {mi_name});
    CHECK_OFF(siren_model_info, family, {mi_fam});
    CHECK_OFF(siren_model_info, license, {mi_lic});
    CHECK_OFF(siren_model_info, memory_bytes, {mi_mem});
    CHECK_OFF(siren_model_info, sample_rate, {mi_sr});
    CHECK_OFF(siren_model_info, min_speed, {mi_min});
    CHECK_OFF(siren_model_info, max_speed, {mi_max});
    CHECK_OFF(siren_model_info, voices, {mi_v});
    CHECK_OFF(siren_model_info, default_voice, {mi_dv});

    CHECK_SIZE(siren_voice, {v_sz});
    CHECK_OFF(siren_voice, struct_size, {v_ss});
    CHECK_OFF(siren_voice, id, {v_id});
    CHECK_OFF(siren_voice, name, {v_name});
    CHECK_OFF(siren_voice, language, {v_lang});

    CHECK_SIZE(siren_chunk, {c_sz});
    CHECK_OFF(siren_chunk, struct_size, {c_ss});
    CHECK_OFF(siren_chunk, samples, {c_s});
    CHECK_OFF(siren_chunk, count, {c_cnt});
    CHECK_OFF(siren_chunk, sample_rate, {c_sr});
    CHECK_OFF(siren_chunk, text_start, {c_ts});
    CHECK_OFF(siren_chunk, text_end, {c_te});
    CHECK_OFF(siren_chunk, segment, {c_seg});
    CHECK_OFF(siren_chunk, segment_end, {c_se});

    CHECK_SIZE(siren_speak_params, {sp_sz});
    CHECK_OFF(siren_speak_params, struct_size, {sp_ss});
    CHECK_OFF(siren_speak_params, text, {sp_t});
    CHECK_OFF(siren_speak_params, voice, {sp_v});
    CHECK_OFF(siren_speak_params, speed, {sp_sp});
    CHECK_OFF(siren_speak_params, job, {sp_j});
    CHECK_OFF(siren_speak_params, route, {sp_rt});
    CHECK_OFF(siren_speak_params, on_audio, {sp_oa});
    CHECK_OFF(siren_speak_params, user, {sp_u});
    CHECK_OFF(siren_speak_params, flags, {sp_fl});

    CHECK_SIZE(siren_result, {r_sz});
    CHECK_OFF(siren_result, struct_size, {r_ss});
    CHECK_OFF(siren_result, job, {r_job});
    CHECK_OFF(siren_result, route, {r_r});
    CHECK_OFF(siren_result, fell_back, {r_fback});
    CHECK_OFF(siren_result, fallback_reason, {r_fbr});
    CHECK_OFF(siren_result, stopped, {r_st});
    CHECK_OFF(siren_result, hardware_wait_ms, {r_hw});
    CHECK_OFF(siren_result, first_output_ms, {r_fo});
    CHECK_OFF(siren_result, total_ms, {r_tot});
    CHECK_OFF(siren_result, fallbacks, {r_fb});
    CHECK_OFF(siren_result, unknown_symbols, {r_u});
    CHECK_OFF(siren_result, text_done, {r_td});
    CHECK_OFF(siren_result, samples, {r_s});
    CHECK_OFF(siren_result, cpu_ms, {r_cpu});

    return 0;
}}
"#,
        he_sz = size_of::<SirenHardwareEvent>(),
        he_ss = offset_of!(SirenHardwareEvent, struct_size),
        he_ty = offset_of!(SirenHardwareEvent, r#type),
        he_rt = offset_of!(SirenHardwareEvent, route),
        he_rs = offset_of!(SirenHardwareEvent, reason),
        he_jb = offset_of!(SirenHardwareEvent, job),
        he_wm = offset_of!(SirenHardwareEvent, waited_ms),
        opt_sz = size_of::<SirenOptions>(),
        opt_ss = offset_of!(SirenOptions, struct_size),
        opt_md = offset_of!(SirenOptions, model_dir),
        opt_rt = offset_of!(SirenOptions, route),
        opt_th = offset_of!(SirenOptions, threads),
        opt_lp = offset_of!(SirenOptions, low_priority),
        opt_nw = offset_of!(SirenOptions, npu_wait_ms),
        opt_dsp = offset_of!(SirenOptions, dsp_lib_dir),
        opt_pc = offset_of!(SirenOptions, pipeline_cache_dir),
        opt_sr = offset_of!(SirenOptions, skip_routes),
        mi_sz = size_of::<SirenModelInfo>(),
        mi_ss = offset_of!(SirenModelInfo, struct_size),
        mi_id = offset_of!(SirenModelInfo, id),
        mi_name = offset_of!(SirenModelInfo, name),
        mi_fam = offset_of!(SirenModelInfo, family),
        mi_lic = offset_of!(SirenModelInfo, license),
        mi_mem = offset_of!(SirenModelInfo, memory_bytes),
        mi_sr = offset_of!(SirenModelInfo, sample_rate),
        mi_min = offset_of!(SirenModelInfo, min_speed),
        mi_max = offset_of!(SirenModelInfo, max_speed),
        mi_v = offset_of!(SirenModelInfo, voices),
        mi_dv = offset_of!(SirenModelInfo, default_voice),
        v_sz = size_of::<SirenVoice>(),
        v_ss = offset_of!(SirenVoice, struct_size),
        v_id = offset_of!(SirenVoice, id),
        v_name = offset_of!(SirenVoice, name),
        v_lang = offset_of!(SirenVoice, language),
        c_sz = size_of::<SirenChunk>(),
        c_ss = offset_of!(SirenChunk, struct_size),
        c_s = offset_of!(SirenChunk, samples),
        c_cnt = offset_of!(SirenChunk, count),
        c_sr = offset_of!(SirenChunk, sample_rate),
        c_ts = offset_of!(SirenChunk, text_start),
        c_te = offset_of!(SirenChunk, text_end),
        c_seg = offset_of!(SirenChunk, segment),
        c_se = offset_of!(SirenChunk, segment_end),
        sp_sz = size_of::<SirenSpeakParams>(),
        sp_ss = offset_of!(SirenSpeakParams, struct_size),
        sp_t = offset_of!(SirenSpeakParams, text),
        sp_v = offset_of!(SirenSpeakParams, voice),
        sp_sp = offset_of!(SirenSpeakParams, speed),
        sp_j = offset_of!(SirenSpeakParams, job),
        sp_rt = offset_of!(SirenSpeakParams, route),
        sp_oa = offset_of!(SirenSpeakParams, on_audio),
        sp_u = offset_of!(SirenSpeakParams, user),
        sp_fl = offset_of!(SirenSpeakParams, flags),
        r_sz = size_of::<SirenResult>(),
        r_ss = offset_of!(SirenResult, struct_size),
        r_job = offset_of!(SirenResult, job),
        r_r = offset_of!(SirenResult, route),
        r_fback = offset_of!(SirenResult, fell_back),
        r_fbr = offset_of!(SirenResult, fallback_reason),
        r_st = offset_of!(SirenResult, stopped),
        r_hw = offset_of!(SirenResult, hardware_wait_ms),
        r_fo = offset_of!(SirenResult, first_output_ms),
        r_tot = offset_of!(SirenResult, total_ms),
        r_fb = offset_of!(SirenResult, fallbacks),
        r_u = offset_of!(SirenResult, unknown_symbols),
        r_td = offset_of!(SirenResult, text_done),
        r_s = offset_of!(SirenResult, samples),
        r_cpu = offset_of!(SirenResult, cpu_ms),
    );

    std::fs::write(&c_src, program).expect("write layout test C source");
    let cc = Command::new("cc")
        .arg("-I")
        .arg(&header_dir)
        .arg("-o")
        .arg(&c_bin)
        .arg(&c_src)
        .output();

    let Ok(cc_out) = cc else {
        eprintln!("skipping C layout check: cc not found");
        return;
    };
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&c_bin).output().expect("run layout check");
    assert!(
        run_out.status.success(),
        "layout mismatch: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let _ = std::fs::remove_file(&c_src);
    let _ = std::fs::remove_file(&c_bin);
}

#[cfg(target_os = "linux")]
#[test]
fn cdylib_exports_only_siren_symbols() {
    use std::collections::BTreeSet;

    let exe = std::env::current_exe().expect("current_exe");
    let mut candidates = Vec::new();
    if let Some(profile_dir) = exe.parent().and_then(|p| p.parent()) {
        candidates.push(profile_dir.join("libsiren.so"));
    }
    candidates.push(repo_root().join("target/debug/libsiren.so"));
    candidates.push(repo_root().join("target/release/libsiren.so"));
    let Some(so_path) = candidates.into_iter().find(|p| p.exists()) else {
        eprintln!("skipping nm check: libsiren.so not built yet");
        return;
    };

    let nm_out = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&so_path)
        .output()
        .expect("run nm");
    assert!(nm_out.status.success(), "nm failed");

    let mut exported = BTreeSet::new();
    let mut jni_exports = BTreeSet::new();
    for line in String::from_utf8_lossy(&nm_out.stdout).lines() {
        let mut parts = line.split_whitespace();
        let Some(_addr) = parts.next() else {
            continue;
        };
        let Some(kind) = parts.next() else {
            continue;
        };
        let Some(sym) = parts.next() else {
            continue;
        };
        if kind == "T" {
            if sym.starts_with("Java_dev_azaeldrm_siren_") {
                jni_exports.insert(sym.to_string());
            } else {
                assert!(
                    sym.starts_with("siren_"),
                    "non-siren_*/JNI text symbol leaked in {}: {sym}",
                    so_path.display()
                );
                exported.insert(sym.to_string());
            }
        }
    }
    let expected_jni: BTreeSet<String> = [
        "Java_dev_azaeldrm_siren_NativeCore_abiVersion",
        "Java_dev_azaeldrm_siren_NativeCore_statusName",
        "Java_dev_azaeldrm_siren_NativeCore_lastError",
        "Java_dev_azaeldrm_siren_NativeCore_supportsFamily",
        "Java_dev_azaeldrm_siren_NativeCore_verifyModel",
        "Java_dev_azaeldrm_siren_NativeCore_probeNpuArch",
        "Java_dev_azaeldrm_siren_NativeCore_isSupportedNpuArch",
        "Java_dev_azaeldrm_siren_NativeCore_probeGpu",
        "Java_dev_azaeldrm_siren_NativeCore_setLogger",
        "Java_dev_azaeldrm_siren_NativeCore_load",
        "Java_dev_azaeldrm_siren_NativeCore_unload",
        "Java_dev_azaeldrm_siren_NativeCore_activeRoute",
        "Java_dev_azaeldrm_siren_NativeCore_isHardwareYielded",
        "Java_dev_azaeldrm_siren_NativeCore_getModelInfo",
        "Java_dev_azaeldrm_siren_NativeCore_voiceAt",
        "Java_dev_azaeldrm_siren_NativeCore_speak",
        "Java_dev_azaeldrm_siren_NativeCore_prepare",
        "Java_dev_azaeldrm_siren_NativeCore_memoryBytes",
        "Java_dev_azaeldrm_siren_NativeCore_cancel",
        "Java_dev_azaeldrm_siren_NativeCore_yieldHardware",
        "Java_dev_azaeldrm_siren_NativeCore_resumeHardware",
        "Java_dev_azaeldrm_siren_NativeCore_setHardwareListener",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(
        jni_exports,
        expected_jni,
        "exported JNI symbol set mismatch in {}",
        so_path.display()
    );

    let expected: BTreeSet<String> = [
        "siren_abi_version",
        "siren_status_name",
        "siren_log_set",
        "siren_options_init",
        "siren_speak_params_init",
        "siren_load",
        "siren_unload",
        "siren_verify_model",
        "siren_last_error",
        "siren_get_model_info",
        "siren_speak",
        "siren_cancel",
        "siren_yield",
        "siren_resume",
        "siren_hardware_listener_set",
        "siren_active_route",
        "siren_is_hardware_yielded",
        "siren_supports_family",
        "siren_voice_at",
        "siren_prepare",
        "siren_memory_bytes",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let missing: Vec<_> = expected.difference(&exported).collect();
    let extra: Vec<_> = exported.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "export mismatch in {}: missing={missing:?} extra={extra:?}",
        so_path.display()
    );
}
