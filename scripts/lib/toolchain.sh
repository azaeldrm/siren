#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Shared toolchain discovery helpers for siren build and test scripts.

siren_repo_root() {
    local dir
    dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
    printf '%s\n' "$dir"
}

siren_sdk_root() {
    if [ -n "${ANDROID_HOME:-}" ] && [ -d "${ANDROID_HOME}" ]; then
        printf '%s\n' "${ANDROID_HOME}"
    elif [ -n "${ANDROID_SDK_ROOT:-}" ] && [ -d "${ANDROID_SDK_ROOT}" ]; then
        printf '%s\n' "${ANDROID_SDK_ROOT}"
    elif [ -d "${HOME}/Android/Sdk" ]; then
        printf '%s\n' "${HOME}/Android/Sdk"
    fi
}

siren_find_cargo() {
    if [ -n "${CARGO:-}" ] && [ -x "${CARGO}" ]; then
        printf '%s\n' "${CARGO}"
        return 0
    fi
    if command -v cargo >/dev/null 2>&1; then
        command -v cargo
        return 0
    fi
    if [ -x "${HOME}/.cargo/bin/cargo" ]; then
        printf '%s\n' "${HOME}/.cargo/bin/cargo"
        return 0
    fi
    echo "siren: cargo not found (set CARGO or install Rust toolchain in ~/.cargo/bin)" >&2
    return 1
}

siren_find_ndk() {
    local pinned="27.1.12297006"
    if [ -n "${ANDROID_NDK:-}" ] && [ -d "${ANDROID_NDK}" ]; then
        printf '%s\n' "${ANDROID_NDK}"
        return 0
    fi
    if [ -n "${ANDROID_NDK_HOME:-}" ] && [ -d "${ANDROID_NDK_HOME}" ]; then
        printf '%s\n' "${ANDROID_NDK_HOME}"
        return 0
    fi
    if [ -n "${ANDROID_NDK_ROOT:-}" ] && [ -d "${ANDROID_NDK_ROOT}" ]; then
        printf '%s\n' "${ANDROID_NDK_ROOT}"
        return 0
    fi
    local sdk
    sdk="$(siren_sdk_root)"
    if [ -n "$sdk" ] && [ -d "$sdk/ndk/$pinned" ]; then
        printf '%s\n' "$sdk/ndk/$pinned"
        return 0
    fi
    echo "siren: Android NDK $pinned not found (set ANDROID_NDK or ANDROID_HOME)" >&2
    return 1
}

siren_default_jobs() {
    local n
    n="$(nproc 2>/dev/null || echo 4)"
    if [ "$n" -gt 8 ]; then
        n=8
    fi
    printf '%s\n' "$n"
}
