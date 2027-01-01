#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run PC checks for siren.
# Usage:
#   scripts/check.sh [--policy-only] [-- <cargo test args...>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

POLICY_ONLY=0
TEST_ARGS=()
while [ "$#" -gt 0 ]; do
    case "$1" in
        --policy-only)
            POLICY_ONLY=1
            shift
            ;;
        -h|--help)
            sed -n '2,5p' "$0"
            exit 0
            ;;
        --)
            shift
            TEST_ARGS+=("$@")
            break
            ;;
        *)
            TEST_ARGS+=("$1")
            shift
            ;;
    esac
done

TOTAL_START="$(date +%s%3N)"
step_num=0
if [ "${POLICY_ONLY}" -eq 1 ]; then
    total_steps=2
else
    total_steps=15
fi

run_step() {
    local label="$1"
    shift
    step_num=$((step_num + 1))
    echo "=== ${step_num}/${total_steps} ${label} ==="
    local start end elapsed_ms
    start="$(date +%s%3N)"
    "$@"
    end="$(date +%s%3N)"
    elapsed_ms=$((end - start))
    printf '    ok (%d.%03ds)\n' "$((elapsed_ms / 1000))" "$((elapsed_ms % 1000))"
}

run_step "Policy self-tests" python3 "${ROOT}/scripts/policy/test_policy.py"
run_step "Repository policy check" python3 "${ROOT}/scripts/policy/check_policy.py" --root "${ROOT}"

if [ "${POLICY_ONLY}" -eq 1 ]; then
    TOTAL_END="$(date +%s%3N)"
    total_ms=$((TOTAL_END - TOTAL_START))
    printf 'POLICY CHECKS PASSED (%d.%03ds)\n' "$((total_ms / 1000))" "$((total_ms % 1000))"
    exit 0
fi

CARGO="$(siren_find_cargo)"
JOBS="${SIREN_JOBS:-$(siren_default_jobs)}"
SHELLCHECK_BIN="${ROOT}/.toolchain/shellcheck/shellcheck"

run_ruff() {
    if ! command -v ruff >/dev/null 2>&1; then
        echo "error: ruff not found (expected version pinned in ruff.toml)" >&2
        return 1
    fi
    (cd "${ROOT}" && ruff check)
}

run_shellcheck() {
    if [ ! -x "${SHELLCHECK_BIN}" ]; then
        echo "error: ${SHELLCHECK_BIN} is missing. Run: scripts/setup-linters.sh" >&2
        return 1
    fi
    (cd "${ROOT}" && "${SHELLCHECK_BIN}" -x -P scripts scripts/*.sh scripts/lib/*.sh)
}

run_dsp_rt_test() (
    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "${tmp_dir}"' EXIT
    # Compilers that target FMA by default (x86-64-v3) otherwise fuse the exact error terms in
    # rt_math.inc, which puts powf 7 ULP off.
    cc -O2 -ffp-contract=off -Wall -Wextra -Werror -DSIREN_RT_TEST_PREFIX=rt_test_ -I"${ROOT}/dsp" "${ROOT}/dsp/test_rt.c" -lm -o "${tmp_dir}/test_rt"
    "${tmp_dir}/test_rt"
)

run_fmt() {
    (cd "${ROOT}" && "${CARGO}" fmt --all -- --check)
}

run_clippy() {
    (cd "${ROOT}" && "${CARGO}" clippy --workspace --all-targets --locked -j "${JOBS}" -- -D warnings)
}

run_feature_matrix() {
    (
        cd "${ROOT}"
        "${CARGO}" clippy --locked -j "${JOBS}" -p siren-families -p siren-engine -p siren-abi --all-targets --no-default-features -- -D warnings
        for fam in kokoro phonon soprano; do
            "${CARGO}" clippy --locked -j "${JOBS}" -p siren-families -p siren-engine -p siren-abi --all-targets --no-default-features --features "${fam}" -- -D warnings
        done
    )
}

run_release_tests() {
    # Disable ThinLTO + single-CGU for host test binaries only (48 separate test binaries
    # otherwise spend ~5 min linking). Keeps opt-level=3, debug-assertions=false,
    # panic=unwind, and 100% test coverage; shipped release artifacts keep [profile.release].
    CARGO_PROFILE_RELEASE_LTO=off \
    CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
        "${ROOT}/scripts/test.sh" --release "${TEST_ARGS[@]}"
}

run_android_jvm_tests() {
    local sdk
    sdk="$(siren_sdk_root)"
    if [ -z "${sdk}" ]; then
        echo "error: Android SDK not found (set ANDROID_HOME or ANDROID_SDK_ROOT)" >&2
        return 1
    fi
    (cd "${ROOT}" && "${CARGO}" build --locked -j "${JOBS}" -p siren-abi --lib --features test-family)
    local host_lib="${ROOT}/target/debug/libsiren.so"
    (
        cd "${ROOT}/android-core"
        ANDROID_HOME="${sdk}" ./gradlew --no-daemon testDebugUnitTest "-Psiren.native.library=${host_lib}"
    )
}

run_android_models_jvm_tests() {
    local sdk
    sdk="$(siren_sdk_root)"
    if [ -z "${sdk}" ]; then
        echo "error: Android SDK not found (set ANDROID_HOME or ANDROID_SDK_ROOT)" >&2
        return 1
    fi
    local host_lib="${ROOT}/target/debug/libsiren.so"
    (
        cd "${ROOT}/android-models"
        ANDROID_HOME="${sdk}" ./gradlew --no-daemon testDebugUnitTest "-Psiren.native.library=${host_lib}"
    )
}

run_step "Ruff lint check" run_ruff
run_step "ShellCheck lint check" run_shellcheck
run_step "Android ELF verifier self-tests" python3 "${ROOT}/scripts/lib/test_check_android_elf.py"
run_step "Sound checker self-tests" python3 "${ROOT}/scripts/lib/test_sound_check.py"
run_step "Teacher-forced checker self-tests" python3 "${ROOT}/scripts/lib/test_teacher_check.py"
run_step "DSP host runtime tests (dsp/test_rt.c)" run_dsp_rt_test
run_step "Format check (cargo fmt)" run_fmt
run_step "Lint check (cargo clippy)" run_clippy
run_step "Family feature-gate check (none, kokoro, phonon, soprano)" run_feature_matrix
run_step "Workspace unit tests (debug)" "${ROOT}/scripts/test.sh" "${TEST_ARGS[@]}"
run_step "Workspace unit tests (release)" run_release_tests
run_step "Android host JVM tests (android-core)" run_android_jvm_tests
run_step "Android host JVM tests (android-models)" run_android_models_jvm_tests

TOTAL_END="$(date +%s%3N)"
total_ms=$((TOTAL_END - TOTAL_START))
printf 'ALL PC CHECKS PASSED (%d.%03ds)\n' "$((total_ms / 1000))" "$((total_ms % 1000))"
