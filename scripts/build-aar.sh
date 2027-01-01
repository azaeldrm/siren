#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Adapted from Roar (MIT)
# Build and verify the Siren Android arm64-v8a release AARs (android-core + android-models).
#
# Usage:
#   scripts/build-aar.sh [--version <ver>] [--out <dir>] [--llvm <path>] [--no-hexagon]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
JOBS="${SIREN_JOBS:-$(siren_default_jobs)}"
SDK="$(siren_sdk_root)"

VERSION=""
OUT_DIR="${ROOT}/build/aar"
LLVM_DIR="${SIREN_HEXAGON_LLVM:-}"
HEXAGON=1

usage() {
    cat <<EOF
Usage: $(basename "$0") [--version <ver>] [--out <dir>] [--llvm <path>] [--no-hexagon]

Builds arm64-v8a libsiren.so, optional Hexagon v75 libsiren-htp-v75.so, the
android-core release AAR, and the separate android-models release AAR using
./gradlew --no-daemon, then runs scripts/verify-aar.sh on both.

Options:
  --version <ver>    Semver version (default: read from Cargo.toml)
  --out <dir>        Output directory (default: build/aar)
  --llvm <path>      Hexagon LLVM build root (default: \$SIREN_HEXAGON_LLVM or .local/toolchain/llvm-hmx/build)
  --no-hexagon       Omit Hexagon DSP asset (CPU-only core AAR, no Hexagon LLVM needed)
  -h, --help         Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --version)
            VERSION="$2"
            shift 2
            ;;
        --out)
            OUT_DIR="$2"
            shift 2
            ;;
        --llvm)
            LLVM_DIR="$2"
            shift 2
            ;;
        --no-hexagon)
            HEXAGON=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "siren: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [ -z "${SDK}" ] || [ ! -d "${SDK}" ]; then
    echo "siren: Android SDK not found (set ANDROID_HOME or ANDROID_SDK_ROOT)" >&2
    exit 1
fi

if [ -z "${VERSION}" ]; then
    VERSION="$(python3 -c 'import pathlib, tomllib; print(tomllib.loads(pathlib.Path("'"${ROOT}/Cargo.toml"'").read_text())["workspace"]["package"]["version"])')"
fi
STRIPPED_VERSION="${VERSION#v}"
SEMVER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?$'
if ! [[ "${STRIPPED_VERSION}" =~ ${SEMVER_RE} ]]; then
    echo "siren: invalid version '${VERSION}' (expected semver)" >&2
    exit 1
fi

echo "=== 1/5 Building arm64-v8a libsiren.so (jobs=${JOBS}) ==="
SIREN_JOBS="${JOBS}" "${ROOT}/scripts/build-android.sh"

DSP_SO="${ROOT}/build/hexagon/libsiren-htp-v75.so"
if [ "${HEXAGON}" -eq 1 ]; then
    echo "=== 2/5 Building Hexagon v75 libsiren-htp-v75.so ==="
    HEX_ARGS=()
    if [ -n "${LLVM_DIR}" ]; then
        HEX_ARGS+=(--llvm "${LLVM_DIR}")
    fi
    "${ROOT}/scripts/build-hexagon.sh" "${HEX_ARGS[@]}"
else
    echo "=== 2/5 Skipping Hexagon DSP build (--no-hexagon) ==="
fi

echo "=== 3/5 Assembling android-core release AAR (version=${STRIPPED_VERSION}) ==="
GRADLE_PROPS=(
    "-PsirenVersion=${STRIPPED_VERSION}"
    "-PsirenNativeLib=${ROOT}/build/android/arm64-v8a/libsiren.so"
)
if [ "${HEXAGON}" -eq 1 ]; then
    GRADLE_PROPS+=("-PsirenHexagon=true" "-PsirenDspLib=${DSP_SO}")
else
    GRADLE_PROPS+=("-PsirenHexagon=false")
fi

(
    cd "${ROOT}/android-core"
    ANDROID_HOME="${SDK}" ./gradlew --no-daemon assembleRelease "${GRADLE_PROPS[@]}"
)

BUILT_CORE_AAR="${ROOT}/android-core/build/outputs/aar/siren-android-core-release.aar"
if [ ! -f "${BUILT_CORE_AAR}" ]; then
    echo "siren: expected core release AAR not found at ${BUILT_CORE_AAR}" >&2
    exit 1
fi

echo "=== 4/5 Assembling android-models release AAR (version=${STRIPPED_VERSION}) ==="
"${ROOT}/scripts/gen-catalog.py" --check
(
    cd "${ROOT}/android-models"
    ANDROID_HOME="${SDK}" ./gradlew --no-daemon assembleRelease "-PsirenVersion=${STRIPPED_VERSION}"
)

BUILT_MODELS_AAR="${ROOT}/android-models/build/outputs/aar/siren-android-models-release.aar"
if [ ! -f "${BUILT_MODELS_AAR}" ]; then
    echo "siren: expected models release AAR not found at ${BUILT_MODELS_AAR}" >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"
CORE_AAR_NAME="siren-android-${STRIPPED_VERSION}.aar"
MODELS_AAR_NAME="siren-android-models-${STRIPPED_VERSION}.aar"
OUT_CORE_AAR="${OUT_DIR_ABS}/${CORE_AAR_NAME}"
OUT_MODELS_AAR="${OUT_DIR_ABS}/${MODELS_AAR_NAME}"
cp -f "${BUILT_CORE_AAR}" "${OUT_CORE_AAR}"
cp -f "${BUILT_MODELS_AAR}" "${OUT_MODELS_AAR}"

echo "=== 5/5 Verifying both release AARs ==="
VERIFY_ARGS=()
if [ "${HEXAGON}" -eq 0 ]; then
    VERIFY_ARGS+=(--no-hexagon)
fi
"${ROOT}/scripts/verify-aar.sh" "${VERIFY_ARGS[@]}" "${OUT_CORE_AAR}"
"${ROOT}/scripts/verify-aar.sh" --models "${OUT_MODELS_AAR}"

(
    cd "${OUT_DIR_ABS}"
    sha256sum "${CORE_AAR_NAME}" "${MODELS_AAR_NAME}" > SHA256SUMS.txt
    sha256sum -c SHA256SUMS.txt
)

CORE_BYTES="$(stat -c%s "${OUT_CORE_AAR}")"
MODELS_BYTES="$(stat -c%s "${OUT_MODELS_AAR}")"
echo "=== AAR build complete ==="
echo "  core:   ${OUT_CORE_AAR} (${CORE_BYTES} bytes)"
echo "  models: ${OUT_MODELS_AAR} (${MODELS_BYTES} bytes)"
ls -lh "${OUT_CORE_AAR}" "${OUT_MODELS_AAR}" "${OUT_DIR_ABS}/SHA256SUMS.txt"
