// SPDX-License-Identifier: MIT

//! Recorded shared engine contract C ABI v1 layout, enum, and status-name tests.
//!
//! Unlike a purely comparative Rust-vs-C check (which still passes if a field is
//! moved in both places), every size, alignment, field byte offset, enum value,
//! and status name below is pinned against fixed recorded values for LP64
//! (`x86_64` and `aarch64`). Moving, resizing, or reordering any field in either
//! `crates/siren-abi/src/types.rs` or `include/siren.h` fails this test.

use std::collections::BTreeSet;
use std::ffi::{CStr, c_char, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;

use siren::*;
use siren_core::SirenStatus;
use siren_core::family::Route;
use siren_engine::{HardwareEventType, HardwareReason};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FieldLayout {
    name: &'static str,
    offset: usize,
    size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StructLayout<'a> {
    name: &'static str,
    size: usize,
    align: usize,
    fields: &'a [FieldLayout],
}

/// Recorded LP64 (`x86_64` / `aarch64`) layout of all public C ABI structs.
#[cfg(target_pointer_width = "64")]
const RECORDED_STRUCTS_LP64: &[StructLayout<'static>] = &[
    StructLayout {
        name: "siren_hardware_event",
        size: 40,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "type",
                offset: 8,
                size: 4,
            },
            FieldLayout {
                name: "route",
                offset: 12,
                size: 4,
            },
            FieldLayout {
                name: "reason",
                offset: 16,
                size: 4,
            },
            FieldLayout {
                name: "job",
                offset: 24,
                size: 8,
            },
            FieldLayout {
                name: "waited_ms",
                offset: 32,
                size: 8,
            },
        ],
    },
    StructLayout {
        name: "siren_options",
        size: 56,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "model_dir",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "route",
                offset: 16,
                size: 4,
            },
            FieldLayout {
                name: "threads",
                offset: 20,
                size: 4,
            },
            FieldLayout {
                name: "low_priority",
                offset: 24,
                size: 4,
            },
            FieldLayout {
                name: "npu_wait_ms",
                offset: 28,
                size: 4,
            },
            FieldLayout {
                name: "dsp_lib_dir",
                offset: 32,
                size: 8,
            },
            FieldLayout {
                name: "pipeline_cache_dir",
                offset: 40,
                size: 8,
            },
            FieldLayout {
                name: "skip_routes",
                offset: 48,
                size: 4,
            },
        ],
    },
    StructLayout {
        name: "siren_model_info",
        size: 72,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "id",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "name",
                offset: 16,
                size: 8,
            },
            FieldLayout {
                name: "family",
                offset: 24,
                size: 8,
            },
            FieldLayout {
                name: "license",
                offset: 32,
                size: 8,
            },
            FieldLayout {
                name: "memory_bytes",
                offset: 40,
                size: 8,
            },
            FieldLayout {
                name: "sample_rate",
                offset: 48,
                size: 4,
            },
            FieldLayout {
                name: "min_speed",
                offset: 52,
                size: 4,
            },
            FieldLayout {
                name: "max_speed",
                offset: 56,
                size: 4,
            },
            FieldLayout {
                name: "voices",
                offset: 60,
                size: 4,
            },
            FieldLayout {
                name: "default_voice",
                offset: 64,
                size: 8,
            },
        ],
    },
    StructLayout {
        name: "siren_voice",
        size: 32,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "id",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "name",
                offset: 16,
                size: 8,
            },
            FieldLayout {
                name: "language",
                offset: 24,
                size: 8,
            },
        ],
    },
    StructLayout {
        name: "siren_chunk",
        size: 56,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "samples",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "count",
                offset: 16,
                size: 8,
            },
            FieldLayout {
                name: "sample_rate",
                offset: 24,
                size: 4,
            },
            FieldLayout {
                name: "text_start",
                offset: 32,
                size: 8,
            },
            FieldLayout {
                name: "text_end",
                offset: 40,
                size: 8,
            },
            FieldLayout {
                name: "segment",
                offset: 48,
                size: 4,
            },
            FieldLayout {
                name: "segment_end",
                offset: 52,
                size: 4,
            },
        ],
    },
    StructLayout {
        name: "siren_speak_params",
        size: 72,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "text",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "voice",
                offset: 16,
                size: 8,
            },
            FieldLayout {
                name: "speed",
                offset: 24,
                size: 4,
            },
            FieldLayout {
                name: "job",
                offset: 32,
                size: 8,
            },
            FieldLayout {
                name: "route",
                offset: 40,
                size: 4,
            },
            FieldLayout {
                name: "on_audio",
                offset: 48,
                size: 8,
            },
            FieldLayout {
                name: "user",
                offset: 56,
                size: 8,
            },
            FieldLayout {
                name: "flags",
                offset: 64,
                size: 4,
            },
        ],
    },
    StructLayout {
        name: "siren_result",
        size: 88,
        align: 8,
        fields: &[
            FieldLayout {
                name: "struct_size",
                offset: 0,
                size: 8,
            },
            FieldLayout {
                name: "job",
                offset: 8,
                size: 8,
            },
            FieldLayout {
                name: "route",
                offset: 16,
                size: 4,
            },
            FieldLayout {
                name: "fell_back",
                offset: 20,
                size: 4,
            },
            FieldLayout {
                name: "fallback_reason",
                offset: 24,
                size: 4,
            },
            FieldLayout {
                name: "stopped",
                offset: 28,
                size: 4,
            },
            FieldLayout {
                name: "hardware_wait_ms",
                offset: 32,
                size: 8,
            },
            FieldLayout {
                name: "first_output_ms",
                offset: 40,
                size: 8,
            },
            FieldLayout {
                name: "total_ms",
                offset: 48,
                size: 8,
            },
            FieldLayout {
                name: "fallbacks",
                offset: 56,
                size: 4,
            },
            FieldLayout {
                name: "unknown_symbols",
                offset: 60,
                size: 4,
            },
            FieldLayout {
                name: "text_done",
                offset: 64,
                size: 8,
            },
            FieldLayout {
                name: "samples",
                offset: 72,
                size: 8,
            },
            FieldLayout {
                name: "cpu_ms",
                offset: 80,
                size: 8,
            },
        ],
    },
];

/// Recorded C ABI status enum values and uppercase status names.
const RECORDED_STATUSES: &[(&str, i32, &str, SirenStatus)] = &[
    ("SIREN_OK", 0, "OK", SirenStatus::Ok),
    (
        "SIREN_ERR_INVALID_USE",
        1,
        "INVALID_USE",
        SirenStatus::InvalidUse,
    ),
    (
        "SIREN_ERR_OUT_OF_MEMORY",
        2,
        "OUT_OF_MEMORY",
        SirenStatus::OutOfMemory,
    ),
    (
        "SIREN_ERR_MODEL_INVALID",
        3,
        "MODEL_INVALID",
        SirenStatus::ModelInvalid,
    ),
    (
        "SIREN_ERR_HARDWARE_FAILED",
        4,
        "HARDWARE_FAILED",
        SirenStatus::HardwareFailed,
    ),
    ("SIREN_ERR_NPU_BUSY", 5, "NPU_BUSY", SirenStatus::NpuBusy),
    (
        "SIREN_ERR_ENGINE_BUSY",
        6,
        "ENGINE_BUSY",
        SirenStatus::EngineBusy,
    ),
    (
        "SIREN_ERR_CANCELLED",
        7,
        "CANCELLED",
        SirenStatus::Cancelled,
    ),
    ("SIREN_ERR_TIMEOUT", 8, "TIMEOUT", SirenStatus::Timeout),
    ("SIREN_ERR_INPUT", 9, "INPUT", SirenStatus::Input),
    (
        "SIREN_ERR_INPUT_TOO_LONG",
        10,
        "INPUT_TOO_LONG",
        SirenStatus::InputTooLong,
    ),
    (
        "SIREN_ERR_PERMISSION",
        11,
        "PERMISSION",
        SirenStatus::Permission,
    ),
    ("SIREN_ERR_INTERNAL", 12, "INTERNAL", SirenStatus::Internal),
];

/// Recorded C ABI route enum values.
const RECORDED_ROUTES: &[(&str, i32, Route)] = &[
    ("SIREN_ROUTE_AUTO", 0, Route::Auto),
    ("SIREN_ROUTE_NPU", 1, Route::Npu),
    ("SIREN_ROUTE_GPU", 2, Route::Gpu),
    ("SIREN_ROUTE_CPU", 3, Route::Cpu),
];

/// Recorded C ABI hardware event type enum values.
const RECORDED_EVENT_TYPES: &[(&str, i32, HardwareEventType)] = &[
    ("SIREN_EVENT_YIELDED", 0, HardwareEventType::Yielded),
    ("SIREN_EVENT_RESUMED", 1, HardwareEventType::Resumed),
    ("SIREN_EVENT_WAITING", 2, HardwareEventType::Waiting),
    ("SIREN_EVENT_FELL_BACK", 3, HardwareEventType::FellBack),
    ("SIREN_EVENT_RETURNED", 4, HardwareEventType::Returned),
    ("SIREN_EVENT_NPU_DROPPED", 5, HardwareEventType::NpuDropped),
];

/// Recorded C ABI hardware reason enum values.
const RECORDED_REASONS: &[(&str, i32, HardwareReason)] = &[
    ("SIREN_REASON_NONE", 0, HardwareReason::None),
    ("SIREN_REASON_NPU_BUSY", 1, HardwareReason::NpuBusy),
    ("SIREN_REASON_NPU_FAILED", 2, HardwareReason::NpuFailed),
    (
        "SIREN_REASON_NOT_SUPPORTED",
        3,
        HardwareReason::NotSupported,
    ),
    ("SIREN_REASON_APP_REQUEST", 4, HardwareReason::AppRequest),
];

/// Recorded C ABI `skip_routes` bit-flag constants (`1 << siren_route`).
const RECORDED_SKIP_FLAGS: &[(&str, i32)] = &[
    ("SIREN_SKIP_NPU", 0x02),
    ("SIREN_SKIP_GPU", 0x04),
    ("SIREN_SKIP_CPU", 0x08),
];

/// Recorded C ABI `siren_speak_params.flags` bit-flag constants.
const RECORDED_SPEAK_FLAGS: &[(&str, i32)] = &[("SIREN_SPEAK_NO_PRONUNCIATION_RULES", 0x01)];

/// Recorded C ABI log-level enum values.
const RECORDED_LOG_LEVELS: &[(&str, i32)] = &[("SIREN_LOG_INFO", 0), ("SIREN_LOG_WARN", 1)];

/// Recorded shared contract C ABI v1 exported functions: `(symbol_name, c11_fn_ptr_decl)`.
const RECORDED_EXPORTS: &[(&str, &str)] = &[
    ("siren_abi_version", "int32_t (*const _c)(void)"),
    ("siren_status_name", "const char *(*const _c)(siren_status)"),
    ("siren_log_set", "void (*const _c)(siren_log_fn, void *)"),
    (
        "siren_options_init",
        "void (*const _c)(siren_options *, size_t)",
    ),
    (
        "siren_speak_params_init",
        "void (*const _c)(siren_speak_params *, size_t)",
    ),
    (
        "siren_load",
        "siren_status (*const _c)(const siren_options *, siren_engine **)",
    ),
    ("siren_unload", "void (*const _c)(siren_engine *)"),
    (
        "siren_verify_model",
        "siren_status (*const _c)(const char *)",
    ),
    ("siren_last_error", "const char *(*const _c)(void)"),
    (
        "siren_get_model_info",
        "siren_status (*const _c)(const siren_engine *, siren_model_info *)",
    ),
    (
        "siren_speak",
        "siren_status (*const _c)(siren_engine *, const siren_speak_params *, siren_result *)",
    ),
    ("siren_cancel", "void (*const _c)(siren_engine *, int64_t)"),
    (
        "siren_yield",
        "siren_status (*const _c)(siren_engine *, int32_t)",
    ),
    ("siren_resume", "siren_status (*const _c)(siren_engine *)"),
    (
        "siren_hardware_listener_set",
        "void (*const _c)(siren_engine *, siren_hardware_fn, void *)",
    ),
    (
        "siren_active_route",
        "siren_route (*const _c)(const siren_engine *)",
    ),
    (
        "siren_is_hardware_yielded",
        "int32_t (*const _c)(const siren_engine *)",
    ),
    ("siren_supports_family", "int32_t (*const _c)(const char *)"),
    (
        "siren_voice_at",
        "siren_status (*const _c)(const siren_engine *, int32_t, siren_voice *)",
    ),
    (
        "siren_prepare",
        "siren_status (*const _c)(siren_engine *, siren_route)",
    ),
    (
        "siren_memory_bytes",
        "int64_t (*const _c)(const siren_engine *, siren_route)",
    ),
];

fn strip_c_block_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        let after_start = &rest[start + 2..];
        if let Some(end) = after_start.find("*/") {
            rest = &after_start[end + 2..];
        } else {
            return out;
        }
    }
    out.push_str(rest);
    out
}

fn collect_header_siren_exports(header: &str) -> BTreeSet<String> {
    let cleaned = strip_c_block_comments(header);
    let mut found = BTreeSet::new();
    for raw_line in cleaned.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("typedef") {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if line[i..].starts_with("siren_")
                && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            {
                let start = i;
                i += "siren_".len();
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                let name = &line[start..i];
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'(' {
                    found.insert(name.to_string());
                }
            } else {
                i += 1;
            }
        }
    }
    found
}

fn collect_rust_no_mangle_siren_exports(src_dir: &std::path::Path) -> BTreeSet<String> {
    fn visit(dir: &std::path::Path, is_root: bool, found: &mut BTreeSet<String>) {
        for entry in std::fs::read_dir(dir).expect("read siren-abi/src") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                if is_root && path.file_name().and_then(|s| s.to_str()) == Some("bin") {
                    continue;
                }
                visit(&path, false, found);
                continue;
            }
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read rs file");
            let lines: Vec<&str> = text.lines().collect();
            for idx in 0..lines.len() {
                if !lines[idx].contains("no_mangle") {
                    continue;
                }
                for &decl in lines[idx..].iter().take(7) {
                    if let Some(pos) = decl.find("extern \"C\" fn ") {
                        let rest = &decl[pos + "extern \"C\" fn ".len()..];
                        let name: String = rest
                            .chars()
                            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                            .collect();
                        if name.starts_with("siren_") {
                            found.insert(name);
                        }
                        break;
                    }
                }
            }
        }
    }

    let mut found = BTreeSet::new();
    visit(src_dir, true, &mut found);
    found
}

fn parse_version_map_section(map: &str, section: &str) -> Vec<String> {
    let marker = format!("{section}:");
    let Some(start) = map.find(&marker) else {
        return Vec::new();
    };
    let rest = &map[start + marker.len()..];
    let mut entries = Vec::new();
    for raw_line in rest.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.ends_with(':') || line.starts_with('}') {
            break;
        }
        for tok in line.split(';') {
            let sym = tok.trim();
            if !sym.is_empty() {
                entries.push(sym.to_string());
            }
        }
    }
    entries
}

fn glob_matches(pattern: &str, value: &str) -> bool {
    if let Some(prefix) = pattern.strip_suffix('*') {
        value.starts_with(prefix)
    } else {
        pattern == value
    }
}

fn verify_struct_layout(
    recorded: &StructLayout<'_>,
    actual: &StructLayout<'_>,
) -> Result<(), String> {
    if actual.name != recorded.name {
        return Err(format!(
            "struct name mismatch: expected {}, got {}",
            recorded.name, actual.name
        ));
    }
    if actual.size != recorded.size {
        return Err(format!(
            "{}: size mismatch: expected {}, got {}",
            recorded.name, recorded.size, actual.size
        ));
    }
    if actual.align != recorded.align {
        return Err(format!(
            "{}: align mismatch: expected {}, got {}",
            recorded.name, recorded.align, actual.align
        ));
    }
    if actual.fields.len() != recorded.fields.len() {
        return Err(format!(
            "{}: field count mismatch: expected {}, got {}",
            recorded.name,
            recorded.fields.len(),
            actual.fields.len()
        ));
    }
    for (exp, got) in recorded.fields.iter().zip(actual.fields.iter()) {
        if got != exp {
            return Err(format!(
                "{}.{}: expected offset={} size={}, got name={} offset={} size={}",
                recorded.name, exp.name, exp.offset, exp.size, got.name, got.offset, got.size
            ));
        }
    }
    Ok(())
}

#[cfg(target_pointer_width = "64")]
fn actual_rust_structs_lp64() -> Vec<StructLayout<'static>> {
    vec![
        StructLayout {
            name: "siren_hardware_event",
            size: size_of::<SirenHardwareEvent>(),
            align: align_of::<SirenHardwareEvent>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenHardwareEvent, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "type",
                    offset: offset_of!(SirenHardwareEvent, r#type),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "route",
                    offset: offset_of!(SirenHardwareEvent, route),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "reason",
                    offset: offset_of!(SirenHardwareEvent, reason),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "job",
                    offset: offset_of!(SirenHardwareEvent, job),
                    size: size_of::<i64>(),
                },
                FieldLayout {
                    name: "waited_ms",
                    offset: offset_of!(SirenHardwareEvent, waited_ms),
                    size: size_of::<f64>(),
                },
            ],
        },
        StructLayout {
            name: "siren_options",
            size: size_of::<SirenOptions>(),
            align: align_of::<SirenOptions>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenOptions, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "model_dir",
                    offset: offset_of!(SirenOptions, model_dir),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "route",
                    offset: offset_of!(SirenOptions, route),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "threads",
                    offset: offset_of!(SirenOptions, threads),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "low_priority",
                    offset: offset_of!(SirenOptions, low_priority),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "npu_wait_ms",
                    offset: offset_of!(SirenOptions, npu_wait_ms),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "dsp_lib_dir",
                    offset: offset_of!(SirenOptions, dsp_lib_dir),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "pipeline_cache_dir",
                    offset: offset_of!(SirenOptions, pipeline_cache_dir),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "skip_routes",
                    offset: offset_of!(SirenOptions, skip_routes),
                    size: size_of::<i32>(),
                },
            ],
        },
        StructLayout {
            name: "siren_model_info",
            size: size_of::<SirenModelInfo>(),
            align: align_of::<SirenModelInfo>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenModelInfo, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "id",
                    offset: offset_of!(SirenModelInfo, id),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "name",
                    offset: offset_of!(SirenModelInfo, name),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "family",
                    offset: offset_of!(SirenModelInfo, family),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "license",
                    offset: offset_of!(SirenModelInfo, license),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "memory_bytes",
                    offset: offset_of!(SirenModelInfo, memory_bytes),
                    size: size_of::<i64>(),
                },
                FieldLayout {
                    name: "sample_rate",
                    offset: offset_of!(SirenModelInfo, sample_rate),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "min_speed",
                    offset: offset_of!(SirenModelInfo, min_speed),
                    size: size_of::<f32>(),
                },
                FieldLayout {
                    name: "max_speed",
                    offset: offset_of!(SirenModelInfo, max_speed),
                    size: size_of::<f32>(),
                },
                FieldLayout {
                    name: "voices",
                    offset: offset_of!(SirenModelInfo, voices),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "default_voice",
                    offset: offset_of!(SirenModelInfo, default_voice),
                    size: size_of::<*const c_char>(),
                },
            ],
        },
        StructLayout {
            name: "siren_voice",
            size: size_of::<SirenVoice>(),
            align: align_of::<SirenVoice>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenVoice, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "id",
                    offset: offset_of!(SirenVoice, id),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "name",
                    offset: offset_of!(SirenVoice, name),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "language",
                    offset: offset_of!(SirenVoice, language),
                    size: size_of::<*const c_char>(),
                },
            ],
        },
        StructLayout {
            name: "siren_chunk",
            size: size_of::<SirenChunk>(),
            align: align_of::<SirenChunk>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenChunk, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "samples",
                    offset: offset_of!(SirenChunk, samples),
                    size: size_of::<*const i16>(),
                },
                FieldLayout {
                    name: "count",
                    offset: offset_of!(SirenChunk, count),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "sample_rate",
                    offset: offset_of!(SirenChunk, sample_rate),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "text_start",
                    offset: offset_of!(SirenChunk, text_start),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "text_end",
                    offset: offset_of!(SirenChunk, text_end),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "segment",
                    offset: offset_of!(SirenChunk, segment),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "segment_end",
                    offset: offset_of!(SirenChunk, segment_end),
                    size: size_of::<i32>(),
                },
            ],
        },
        StructLayout {
            name: "siren_speak_params",
            size: size_of::<SirenSpeakParams>(),
            align: align_of::<SirenSpeakParams>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenSpeakParams, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "text",
                    offset: offset_of!(SirenSpeakParams, text),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "voice",
                    offset: offset_of!(SirenSpeakParams, voice),
                    size: size_of::<*const c_char>(),
                },
                FieldLayout {
                    name: "speed",
                    offset: offset_of!(SirenSpeakParams, speed),
                    size: size_of::<f32>(),
                },
                FieldLayout {
                    name: "job",
                    offset: offset_of!(SirenSpeakParams, job),
                    size: size_of::<i64>(),
                },
                FieldLayout {
                    name: "route",
                    offset: offset_of!(SirenSpeakParams, route),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "on_audio",
                    offset: offset_of!(SirenSpeakParams, on_audio),
                    size: size_of::<Option<SirenAudioFn>>(),
                },
                FieldLayout {
                    name: "user",
                    offset: offset_of!(SirenSpeakParams, user),
                    size: size_of::<*mut c_void>(),
                },
                FieldLayout {
                    name: "flags",
                    offset: offset_of!(SirenSpeakParams, flags),
                    size: size_of::<i32>(),
                },
            ],
        },
        StructLayout {
            name: "siren_result",
            size: size_of::<SirenResult>(),
            align: align_of::<SirenResult>(),
            fields: &[
                FieldLayout {
                    name: "struct_size",
                    offset: offset_of!(SirenResult, struct_size),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "job",
                    offset: offset_of!(SirenResult, job),
                    size: size_of::<i64>(),
                },
                FieldLayout {
                    name: "route",
                    offset: offset_of!(SirenResult, route),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "fell_back",
                    offset: offset_of!(SirenResult, fell_back),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "fallback_reason",
                    offset: offset_of!(SirenResult, fallback_reason),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "stopped",
                    offset: offset_of!(SirenResult, stopped),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "hardware_wait_ms",
                    offset: offset_of!(SirenResult, hardware_wait_ms),
                    size: size_of::<f64>(),
                },
                FieldLayout {
                    name: "first_output_ms",
                    offset: offset_of!(SirenResult, first_output_ms),
                    size: size_of::<f64>(),
                },
                FieldLayout {
                    name: "total_ms",
                    offset: offset_of!(SirenResult, total_ms),
                    size: size_of::<f64>(),
                },
                FieldLayout {
                    name: "fallbacks",
                    offset: offset_of!(SirenResult, fallbacks),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "unknown_symbols",
                    offset: offset_of!(SirenResult, unknown_symbols),
                    size: size_of::<i32>(),
                },
                FieldLayout {
                    name: "text_done",
                    offset: offset_of!(SirenResult, text_done),
                    size: size_of::<usize>(),
                },
                FieldLayout {
                    name: "samples",
                    offset: offset_of!(SirenResult, samples),
                    size: size_of::<i64>(),
                },
                FieldLayout {
                    name: "cpu_ms",
                    offset: offset_of!(SirenResult, cpu_ms),
                    size: size_of::<f64>(),
                },
            ],
        },
    ]
}

#[cfg(target_pointer_width = "64")]
#[test]
fn abi_recorded_rust_struct_layouts_lp64() {
    let actual = actual_rust_structs_lp64();
    assert_eq!(actual.len(), RECORDED_STRUCTS_LP64.len());
    for (rec, got) in RECORDED_STRUCTS_LP64.iter().zip(actual.iter()) {
        verify_struct_layout(rec, got).expect("Rust ABI struct layout drifted from recorded v1");
    }
}

#[test]
fn abi_recorded_enums_version_and_status_names() {
    assert_eq!(SIREN_ABI_VERSION, 1);
    // SAFETY: Pure constant C ABI call.
    assert_eq!(unsafe { siren_abi_version() }, 1);

    let rust_status_consts = [
        SIREN_OK,
        SIREN_ERR_INVALID_USE,
        SIREN_ERR_OUT_OF_MEMORY,
        SIREN_ERR_MODEL_INVALID,
        SIREN_ERR_HARDWARE_FAILED,
        SIREN_ERR_NPU_BUSY,
        SIREN_ERR_ENGINE_BUSY,
        SIREN_ERR_CANCELLED,
        SIREN_ERR_TIMEOUT,
        SIREN_ERR_INPUT,
        SIREN_ERR_INPUT_TOO_LONG,
        SIREN_ERR_PERMISSION,
        SIREN_ERR_INTERNAL,
    ];
    assert_eq!(rust_status_consts.len(), RECORDED_STATUSES.len());

    for (&c_val, &(sym, rec_val, rec_name, core_status)) in
        rust_status_consts.iter().zip(RECORDED_STATUSES.iter())
    {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
        assert_eq!(
            core_status as i32, rec_val,
            "{sym} SirenStatus value drifted"
        );
        assert_eq!(
            SirenStatus::from_i32(rec_val),
            Some(core_status),
            "{sym} SirenStatus::from_i32 mismatch"
        );
        assert_eq!(
            core_status.as_str(),
            rec_name,
            "{sym} SirenStatus::as_str drifted"
        );
        // SAFETY: `siren_status_name` always returns a valid static NUL-terminated ASCII string.
        let got_name = unsafe { CStr::from_ptr(siren_status_name(rec_val)) }
            .to_str()
            .expect("utf8 status name");
        assert_eq!(got_name, rec_name, "{sym} siren_status_name drifted");
    }

    for bad in [i32::MIN, -1, 13, 999, i32::MAX] {
        // SAFETY: `siren_status_name` handles any `i32` and returns a static string.
        let got_name = unsafe { CStr::from_ptr(siren_status_name(bad)) }
            .to_str()
            .expect("utf8 fallback status name");
        assert_eq!(got_name, "UNKNOWN", "unexpected name for status={bad}");
    }

    let rust_route_consts = [
        SIREN_ROUTE_AUTO,
        SIREN_ROUTE_NPU,
        SIREN_ROUTE_GPU,
        SIREN_ROUTE_CPU,
    ];
    assert_eq!(rust_route_consts.len(), RECORDED_ROUTES.len());
    for (&c_val, &(sym, rec_val, core_route)) in
        rust_route_consts.iter().zip(RECORDED_ROUTES.iter())
    {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
        assert_eq!(core_route as i32, rec_val, "{sym} Route value drifted");
        assert_eq!(Route::from_i32(rec_val), Some(core_route));
    }

    let rust_event_consts = [
        SIREN_EVENT_YIELDED,
        SIREN_EVENT_RESUMED,
        SIREN_EVENT_WAITING,
        SIREN_EVENT_FELL_BACK,
        SIREN_EVENT_RETURNED,
        SIREN_EVENT_NPU_DROPPED,
    ];
    assert_eq!(rust_event_consts.len(), RECORDED_EVENT_TYPES.len());
    for (&c_val, &(sym, rec_val, eng_ev)) in
        rust_event_consts.iter().zip(RECORDED_EVENT_TYPES.iter())
    {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
        assert_eq!(eng_ev as i32, rec_val, "{sym} HardwareEventType drifted");
        assert_eq!(HardwareEventType::from_i32(rec_val), Some(eng_ev));
    }

    let rust_reason_consts = [
        SIREN_REASON_NONE,
        SIREN_REASON_NPU_BUSY,
        SIREN_REASON_NPU_FAILED,
        SIREN_REASON_NOT_SUPPORTED,
        SIREN_REASON_APP_REQUEST,
    ];
    assert_eq!(rust_reason_consts.len(), RECORDED_REASONS.len());
    for (&c_val, &(sym, rec_val, eng_reason)) in
        rust_reason_consts.iter().zip(RECORDED_REASONS.iter())
    {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
        assert_eq!(eng_reason as i32, rec_val, "{sym} HardwareReason drifted");
        assert_eq!(HardwareReason::from_i32(rec_val), Some(eng_reason));
    }

    let rust_skip_consts = [SIREN_SKIP_NPU, SIREN_SKIP_GPU, SIREN_SKIP_CPU];
    assert_eq!(rust_skip_consts.len(), RECORDED_SKIP_FLAGS.len());
    for (&c_val, &(sym, rec_val)) in rust_skip_consts.iter().zip(RECORDED_SKIP_FLAGS.iter()) {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
    }

    let rust_speak_consts = [SIREN_SPEAK_NO_PRONUNCIATION_RULES];
    assert_eq!(rust_speak_consts.len(), RECORDED_SPEAK_FLAGS.len());
    for (&c_val, &(sym, rec_val)) in rust_speak_consts.iter().zip(RECORDED_SPEAK_FLAGS.iter()) {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
    }

    let rust_log_consts = [SIREN_LOG_INFO, SIREN_LOG_WARN];
    assert_eq!(rust_log_consts.len(), RECORDED_LOG_LEVELS.len());
    for (&c_val, &(sym, rec_val)) in rust_log_consts.iter().zip(RECORDED_LOG_LEVELS.iter()) {
        assert_eq!(c_val, rec_val, "{sym} constant value drifted");
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn abi_recorded_c_header_layout_and_enums_lp64() {
    let header_dir = repo_root().join("include");
    let out_dir =
        PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
    let c_src = out_dir.join("siren_recorded_abi_check.c");
    let c_bin = out_dir.join("siren_recorded_abi_check");

    let mut code = String::from(
        r#"#include <stddef.h>
#include <stdint.h>
#include "siren.h"

_Static_assert(SIREN_ABI_VERSION == 1, "SIREN_ABI_VERSION drifted");
_Static_assert(sizeof(siren_status) == 4, "sizeof(siren_status) drifted");
_Static_assert(sizeof(siren_route) == 4, "sizeof(siren_route) drifted");
_Static_assert(sizeof(siren_log_level) == 4, "sizeof(siren_log_level) drifted");
_Static_assert(sizeof(siren_hardware_event_type) == 4, "sizeof(siren_hardware_event_type) drifted");
_Static_assert(sizeof(siren_hardware_reason) == 4, "sizeof(siren_hardware_reason) drifted");
"#,
    );

    for &(sym, val, _, _) in RECORDED_STATUSES {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} enum value drifted\");\n"
        ));
    }
    for &(sym, val, _) in RECORDED_ROUTES {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} enum value drifted\");\n"
        ));
    }
    for &(sym, val, _) in RECORDED_EVENT_TYPES {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} enum value drifted\");\n"
        ));
    }
    for &(sym, val, _) in RECORDED_REASONS {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} enum value drifted\");\n"
        ));
    }
    for &(sym, val) in RECORDED_SKIP_FLAGS {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} flag value drifted\");\n"
        ));
    }
    for &(sym, val) in RECORDED_SPEAK_FLAGS {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} flag value drifted\");\n"
        ));
    }
    for &(sym, val) in RECORDED_LOG_LEVELS {
        code.push_str(&format!(
            "_Static_assert({sym} == {val}, \"{sym} enum value drifted\");\n"
        ));
    }

    for st in RECORDED_STRUCTS_LP64 {
        code.push_str(&format!(
            "_Static_assert(sizeof({name}) == {size}, \"sizeof({name}) drifted\");\n\
             _Static_assert(_Alignof({name}) == {align}, \"alignof({name}) drifted\");\n",
            name = st.name,
            size = st.size,
            align = st.align,
        ));
        for f in st.fields {
            code.push_str(&format!(
                "_Static_assert(offsetof({sname}, {fname}) == {off}, \"offsetof({sname}, {fname}) drifted\");\n\
                 _Static_assert(sizeof((({sname} *)0)->{fname}) == {fsz}, \"sizeof({sname}.{fname}) drifted\");\n",
                sname = st.name,
                fname = f.name,
                off = f.offset,
                fsz = f.size,
            ));
        }
    }

    code.push_str("int main(void) { return 0; }\n");

    std::fs::write(&c_src, &code).expect("write recorded C11 ABI layout test");
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(&header_dir)
        .arg(&c_src)
        .arg("-o")
        .arg(&c_bin)
        .output()
        .expect("invoke cc for recorded C11 ABI layout check");
    assert!(
        cc_out.status.success(),
        "C11 recorded ABI static assertions failed:\nstderr:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );

    let run_out = Command::new(&c_bin)
        .output()
        .expect("run recorded C11 ABI binary");
    let _ = std::fs::remove_file(&c_src);
    let _ = std::fs::remove_file(&c_bin);
    assert!(
        run_out.status.success(),
        "recorded C11 ABI binary exited non-zero: {:?}",
        run_out.status
    );
}

#[cfg(target_pointer_width = "64")]
#[test]
fn abi_recorded_layout_fails_when_field_moves() {
    let mut moved_fields: Vec<FieldLayout> = RECORDED_STRUCTS_LP64[1].fields.to_vec();
    let route_idx = moved_fields
        .iter()
        .position(|f| f.name == "route")
        .expect("route field");
    let threads_idx = moved_fields
        .iter()
        .position(|f| f.name == "threads")
        .expect("threads field");
    let orig_route_off = moved_fields[route_idx].offset;
    let orig_threads_off = moved_fields[threads_idx].offset;
    moved_fields[route_idx].offset = orig_threads_off;
    moved_fields[threads_idx].offset = orig_route_off;

    let mutated = StructLayout {
        name: RECORDED_STRUCTS_LP64[1].name,
        size: RECORDED_STRUCTS_LP64[1].size,
        align: RECORDED_STRUCTS_LP64[1].align,
        fields: &moved_fields,
    };
    let err = verify_struct_layout(&RECORDED_STRUCTS_LP64[1], &mutated)
        .expect_err("moving a field must fail the recorded ABI layout check");
    assert!(
        err.contains("route") && err.contains("offset"),
        "unexpected mismatch message: {err}"
    );
}

#[test]
fn abi_header_is_frozen_v1() {
    let header_path = repo_root().join("include/siren.h");
    let header = std::fs::read_to_string(&header_path).expect("read include/siren.h");
    assert!(
        !header.contains("not final"),
        "include/siren.h must not retain \"not final\""
    );
    assert!(
        !header.contains("Draft C ABI"),
        "include/siren.h must not retain \"Draft C ABI\""
    );
    assert!(
        header.contains("#define SIREN_ABI_VERSION 1"),
        "include/siren.h must pin SIREN_ABI_VERSION 1"
    );
}

#[test]
fn abi_recorded_exports_and_signatures() {
    let root = repo_root();
    let expected: BTreeSet<String> = RECORDED_EXPORTS
        .iter()
        .map(|(name, _)| (*name).to_string())
        .collect();
    assert_eq!(expected.len(), 21, "expected 21 contract C ABI exports");

    let header_dir = root.join("include");
    let header = std::fs::read_to_string(header_dir.join("siren.h")).expect("read include/siren.h");
    let header_exports = collect_header_siren_exports(&header);
    assert_eq!(
        header_exports, expected,
        "include/siren.h declarations drifted from RECORDED_EXPORTS"
    );

    let rust_exports = collect_rust_no_mangle_siren_exports(&root.join("crates/siren-abi/src"));
    assert_eq!(
        rust_exports, expected,
        "crates/siren-abi/src exports drifted from RECORDED_EXPORTS"
    );

    let map = std::fs::read_to_string(root.join("crates/siren-abi/siren.map"))
        .expect("read crates/siren-abi/siren.map");
    let globals = parse_version_map_section(&map, "global");
    let locals = parse_version_map_section(&map, "local");
    assert!(
        !globals.iter().any(|g| g == "*"),
        "siren.map global: must not expose wildcard '*'"
    );
    for sym in &expected {
        assert!(
            globals.iter().any(|pat| glob_matches(pat, sym)),
            "siren.map global: does not cover {sym}"
        );
    }
    assert!(
        locals.iter().any(|l| l == "*"),
        "siren.map local: must hide unexported symbols with '*'"
    );

    let out_dir =
        PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
    let c_src = out_dir.join("siren_recorded_exports_check.c");
    let c_obj = out_dir.join("siren_recorded_exports_check.o");
    let mut code = String::from(
        "#include <stddef.h>\n#include <stdint.h>\n#include \"siren.h\"\n\nint siren_abi_sig_check(void) {\n    int ok = 1;\n",
    );
    for (idx, &(sym, fp_decl)) in RECORDED_EXPORTS.iter().enumerate() {
        let local = format!("_c_{idx}");
        let typed = fp_decl.replace("_c", &local);
        code.push_str(&format!("    {typed} = &{sym};\n"));
        code.push_str(&format!("    ok = ok && ({local} != NULL);\n"));
    }
    code.push_str("    return ok;\n}\n");

    std::fs::write(&c_src, &code).expect("write recorded C11 export signature check");
    let cc_out = Command::new("cc")
        .args(["-std=c11", "-Wall", "-Wextra", "-Werror", "-c", "-I"])
        .arg(&header_dir)
        .arg(&c_src)
        .arg("-o")
        .arg(&c_obj)
        .output()
        .expect("invoke cc for recorded C11 export signature check");
    let _ = std::fs::remove_file(&c_src);
    let _ = std::fs::remove_file(&c_obj);
    assert!(
        cc_out.status.success(),
        "C11 recorded export signature check failed:\nstderr:\n{}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
}
