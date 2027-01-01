// SPDX-License-Identifier: MIT

//! Build-time GLSL -> SPIR-V compilation and validation for `siren-vulkan`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const SHADERS: &[(&str, &str)] = &[
    ("vk_elem_1d", "vulkan1.1"),
    ("vk_gemm_f32", "vulkan1.1"),
    ("vk_gemm_f16", "vulkan1.2"),
    ("vk_im2col_1d", "vulkan1.1"),
    ("vk_ola_convt1d", "vulkan1.1"),
    ("vk_dw_convt1d_k3_s2", "vulkan1.1"),
    ("vk_bidir_attn", "vulkan1.1"),
    ("vk_layernorm", "vulkan1.1"),
    ("vk_adain_1d", "vulkan1.1"),
    ("vk_ada_ln_concat", "vulkan1.1"),
    ("vk_conv1d_direct_ssbo", "vulkan1.2"),
    ("vk_conv1d_direct_texel", "vulkan1.2"),
    ("vk_gemm_f16_v2_ssbo", "vulkan1.2"),
    ("vk_gemm_f16_v2_texel", "vulkan1.2"),
    ("vk_convt1d_direct_ssbo", "vulkan1.2"),
    ("vk_adain_tc4", "vulkan1.2"),
    ("vk_adain_stats_tc4", "vulkan1.2"),
    ("vk_elem_tc4", "vulkan1.2"),
    ("vk_wino_f44_in", "vulkan1.2"),
    ("vk_wino_f44_out", "vulkan1.2"),
    ("vk_wino_f63_in", "vulkan1.2"),
    ("vk_wino_f63_out", "vulkan1.2"),
    ("vk_wino_batched_gemm", "vulkan1.2"),
    ("vk_convt1d_direct_texel", "vulkan1.2"),
    ("vk_convt1d_margin_utexel", "vulkan1.2"),
    ("vk_gemm_f16_v3_margin", "vulkan1.2"),
    ("vk_bilstm_gpu", "vulkan1.2"),
    ("vk_har_sinegen", "vulkan1.1"),
    ("vk_har_stft", "vulkan1.1"),
    ("vk_istft_idft", "vulkan1.1"),
    ("vk_istft_ola", "vulkan1.1"),
];
const PINNED_NDK: &str = "27.1.12297006";

fn exe_name(base: &str) -> String {
    if cfg!(windows) {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn host_shader_tool_tags() -> &'static [&'static str] {
    if cfg!(target_os = "linux") {
        &["linux-x86_64"]
    } else if cfg!(target_os = "macos") {
        &["darwin-arm64", "darwin-x86_64"]
    } else if cfg!(target_os = "windows") {
        &["windows-x86_64"]
    } else {
        &[]
    }
}

fn find_in_ndk(ndk_root: &Path, tool: &str) -> Option<PathBuf> {
    let exe = exe_name(tool);
    for tag in host_shader_tool_tags() {
        let candidate = ndk_root.join("shader-tools").join(tag).join(&exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_in_sdk(sdk_root: &Path, tool: &str) -> Option<PathBuf> {
    let ndk_parent = sdk_root.join("ndk");
    let pinned = ndk_parent.join(PINNED_NDK);
    if let Some(p) = find_in_ndk(&pinned, tool) {
        return Some(p);
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&ndk_parent)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs.into_iter().rev() {
        if let Some(p) = find_in_ndk(&dir, tool) {
            return Some(p);
        }
    }
    None
}

fn find_in_path(tool: &str) -> Option<PathBuf> {
    let exe = exe_name(tool);
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(&exe);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn find_tool(env_key: &str, tool: &str) -> PathBuf {
    if let Some(explicit) = env::var_os(env_key) {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return path;
        }
        panic!(
            "{env_key}={} does not point to an existing file",
            path.display()
        );
    }

    for ndk_env in ["ANDROID_NDK", "ANDROID_NDK_ROOT", "ANDROID_NDK_HOME"] {
        if let Some(root) = env::var_os(ndk_env)
            && let Some(found) = find_in_ndk(Path::new(&root), tool)
        {
            return found;
        }
    }

    for sdk_env in ["ANDROID_HOME", "ANDROID_SDK_ROOT"] {
        if let Some(root) = env::var_os(sdk_env)
            && let Some(found) = find_in_sdk(Path::new(&root), tool)
        {
            return found;
        }
    }

    if let Some(home) = env::var_os("HOME") {
        let default_sdk = PathBuf::from(home).join("Android").join("Sdk");
        if let Some(found) = find_in_sdk(&default_sdk, tool) {
            return found;
        }
    }

    if let Some(found) = find_in_path(tool) {
        return found;
    }

    panic!(
        "could not locate '{tool}' (set {env_key}, ANDROID_NDK_ROOT, ANDROID_HOME, or install NDK {PINNED_NDK} shader-tools)"
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for key in [
        "GLSLC",
        "SPIRV_VAL",
        "ANDROID_NDK",
        "ANDROID_NDK_ROOT",
        "ANDROID_NDK_HOME",
        "ANDROID_HOME",
        "ANDROID_SDK_ROOT",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }

    let manifest_dir =
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let shaders_dir = manifest_dir.join("../../shaders");

    let glslc = find_tool("GLSLC", "glslc");
    let spirv_val = find_tool("SPIRV_VAL", "spirv-val");

    for &(name, target_env) in SHADERS {
        let src = shaders_dir.join(format!("{name}.comp"));
        let dst = out_dir.join(format!("{name}.spv"));
        println!("cargo:rerun-if-changed={}", src.display());
        if !src.is_file() {
            panic!("missing shader source: {}", src.display());
        }

        let compile = Command::new(&glslc)
            .arg("-O")
            .arg(format!("--target-env={target_env}"))
            .arg(&src)
            .arg("-o")
            .arg(&dst)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", glslc.display()));
        if !compile.status.success() {
            panic!(
                "glslc failed for {} (status {}):\n{}\n{}",
                src.display(),
                compile.status,
                String::from_utf8_lossy(&compile.stdout),
                String::from_utf8_lossy(&compile.stderr),
            );
        }

        let validate = Command::new(&spirv_val)
            .arg("--target-env")
            .arg(target_env)
            .arg(&dst)
            .output()
            .unwrap_or_else(|e| panic!("failed to run {}: {e}", spirv_val.display()));
        if !validate.status.success() {
            panic!(
                "spirv-val failed for {} (status {}):\n{}\n{}",
                dst.display(),
                validate.status,
                String::from_utf8_lossy(&validate.stdout),
                String::from_utf8_lossy(&validate.stderr),
            );
        }
    }
}
