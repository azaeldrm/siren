#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Build pure-Rust Android arm64-v8a artifacts (libsiren.so and siren-cli) and
# verify exports, DT_NEEDED entries, 16 KiB PT_LOAD alignment, and path hygiene.
#
# Usage:
#   scripts/build-android.sh [--out-dir <dir>] [--target-dir <dir>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
CARGO_BIN="$(siren_find_cargo)"
NDK="$(siren_find_ndk)"
JOBS="${SIREN_JOBS:-$(siren_default_jobs)}"

OUT_DIR="${ROOT}/build/android/arm64-v8a"
TARGET_DIR="${CARGO_TARGET_DIR:-${ROOT}/target}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --target-dir)
            TARGET_DIR="$2"
            shift 2
            ;;
        -h|--help)
            sed -n '2,7p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

NDK_BIN="${NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin"
: "${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER:=${NDK_BIN}/aarch64-linux-android31-clang}"
: "${CARGO_TARGET_AARCH64_LINUX_ANDROID_AR:=${NDK_BIN}/llvm-ar}"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER
export CARGO_TARGET_AARCH64_LINUX_ANDROID_AR

if [ ! -x "${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER}" ]; then
    echo "siren: Android linker not found: ${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER}" >&2
    exit 1
fi

CARGO_HOME_DIR="${CARGO_HOME:-${HOME}/.cargo}"
RUSTUP_HOME_DIR="${RUSTUP_HOME:-${HOME}/.rustup}"

SEP=$'\x1f'
ANDROID_RUSTFLAGS="-Clink-arg=-Wl,-z,max-page-size=16384"
ANDROID_RUSTFLAGS+="${SEP}-Clink-arg=-Wl,-z,common-page-size=16384"
ANDROID_RUSTFLAGS+="${SEP}-Cstrip=symbols"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${HOME}=/home-dir"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${CARGO_HOME_DIR}=/cargo"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${RUSTUP_HOME_DIR}=/rustup"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${ROOT}=/siren"
ANDROID_RUSTFLAGS+="${SEP}--remap-path-prefix=${TARGET_DIR}=/target"
if [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
    ANDROID_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS}${SEP}${ANDROID_RUSTFLAGS}"
elif [ -n "${RUSTFLAGS:-}" ]; then
    read -r -a USER_RUSTFLAGS <<< "${RUSTFLAGS}"
    for ((i = ${#USER_RUSTFLAGS[@]} - 1; i >= 0; i--)); do
        ANDROID_RUSTFLAGS="${USER_RUSTFLAGS[i]}${SEP}${ANDROID_RUSTFLAGS}"
    done
fi
export CARGO_ENCODED_RUSTFLAGS="${ANDROID_RUSTFLAGS}"

mkdir -p "${OUT_DIR}/include"

echo "=== Building Android arm64-v8a libsiren.so (jobs=${JOBS}) ==="
"${CARGO_BIN}" rustc --locked -j "${JOBS}" \
    --manifest-path "${ROOT}/Cargo.toml" \
    --target aarch64-linux-android \
    --release -p siren-abi --lib \
    --target-dir "${TARGET_DIR}" \
    -- -C link-arg=-Wl,-soname,libsiren.so

echo "=== Building Android arm64-v8a siren-cli (jobs=${JOBS}) ==="
"${CARGO_BIN}" build --locked -j "${JOBS}" \
    --manifest-path "${ROOT}/Cargo.toml" \
    --target aarch64-linux-android \
    --release --bin siren-cli -p siren-abi \
    --target-dir "${TARGET_DIR}"

ARM64_OUT="${TARGET_DIR}/aarch64-linux-android/release"
cp -f "${ARM64_OUT}/libsiren.so" "${OUT_DIR}/libsiren.so"
cp -f "${ARM64_OUT}/siren-cli" "${OUT_DIR}/siren-cli"
cp -f "${ROOT}/include/siren.h" "${OUT_DIR}/include/siren.h"

echo "=== Verifying Android arm64-v8a ELF invariants ==="
python3 "${ROOT}/scripts/lib/check_android_elf.py" \
    --so "${OUT_DIR}/libsiren.so" \
    --bin "${OUT_DIR}/siren-cli" \
    --forbid-path "${HOME}" \
    --forbid-path "${CARGO_HOME_DIR}" \
    --forbid-path "${RUSTUP_HOME_DIR}" \
    --forbid-path "${ROOT}" \
    --forbid-path "${TARGET_DIR}"

echo "=== Android arm64-v8a build complete ==="
ls -lh "${OUT_DIR}/libsiren.so" "${OUT_DIR}/siren-cli" "${OUT_DIR}/include/siren.h"
