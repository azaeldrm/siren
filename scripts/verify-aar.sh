#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Adapted from Roar (MIT)
# Verify Siren Android AARs (android-core and/or android-models) against all
# packaging, ABI, ELF, manifest, ProGuard, attribution, permission, and zero-model invariants.
#
# Usage:
#   scripts/verify-aar.sh [--no-hexagon] [--header <path>] [--self-test] [--models] [<path-to-aar>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
HEADER_PATH="${ROOT}/include/siren.h"
HEXAGON=1
SELF_TEST=0
MODE="auto"
AAR_PATH=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [--no-hexagon] [--header <path>] [--self-test] [--models] [<path-to-aar>]

Options:
  --no-hexagon      Verify a core AAR built without Hexagon DSP assets
  --header <path>   Path to siren.h (default: include/siren.h)
  --models          Verify an android-models AAR instead of an android-core AAR
  --self-test       Verify the AAR(s), then tamper copies for every forbidden item and assert each fails
  -h, --help        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --no-hexagon)
            HEXAGON=0
            shift
            ;;
        --header)
            HEADER_PATH="$2"
            shift 2
            ;;
        --models)
            MODE="models"
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        -*)
            echo "siren: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            if [ -n "${AAR_PATH}" ]; then
                echo "siren: unexpected extra argument: $1" >&2
                usage >&2
                exit 2
            fi
            AAR_PATH="$1"
            shift
            ;;
    esac
done

verify_core_one() {
    local core_aar="$1"
    if [ ! -f "${core_aar}" ]; then
        echo "siren: core AAR not found: ${core_aar}" >&2
        exit 1
    fi
    if [ ! -f "${HEADER_PATH}" ]; then
        echo "siren: header not found: ${HEADER_PATH}" >&2
        exit 1
    fi
    python3 -B "${ROOT}/scripts/verify-aar/verify.py" "${core_aar}" "${HEADER_PATH}" "${HEXAGON}"
    if [ "${SELF_TEST}" -eq 1 ]; then
        echo ""
        echo "=== Running verify-aar.sh --self-test against tampered core copies ==="
        local tmp_dir rc=0
        tmp_dir="$(mktemp -d)"
        python3 -B "${ROOT}/scripts/verify-aar/self_test.py" \
            "${core_aar}" "${HEADER_PATH}" "${HEXAGON}" "${tmp_dir}" "$0" || rc=$?
        rm -rf "${tmp_dir}"
        return "${rc}"
    fi
}

verify_models_one() {
    local models_aar="$1"
    if [ ! -f "${models_aar}" ]; then
        echo "siren: models AAR not found: ${models_aar}" >&2
        exit 1
    fi
    python3 -B "${ROOT}/scripts/verify-aar/verify_models.py" "${models_aar}"
    if [ "${SELF_TEST}" -eq 1 ]; then
        echo ""
        echo "=== Running verify-aar.sh --self-test against tampered models copies ==="
        local tmp_dir rc=0
        tmp_dir="$(mktemp -d)"
        python3 -B "${ROOT}/scripts/verify-aar/verify_models.py" \
            --self-test "${models_aar}" "${tmp_dir}" "$0" || rc=$?
        rm -rf "${tmp_dir}"
        return "${rc}"
    fi
}

if [ -n "${AAR_PATH}" ]; then
    base_name="$(basename "${AAR_PATH}")"
    if [ "${MODE}" = "models" ] || [[ "${base_name}" == siren-android-models-* ]]; then
        verify_models_one "${AAR_PATH}"
    else
        verify_core_one "${AAR_PATH}"
    fi
    exit 0
fi

if [ "${MODE}" = "models" ]; then
    matches=("${ROOT}"/build/aar/siren-android-models-*.aar)
    if [ "${#matches[@]}" -eq 1 ] && [ -f "${matches[0]}" ]; then
        verify_models_one "${matches[0]}"
        exit 0
    fi
    echo "siren: missing <path-to-aar> (and no single build/aar/siren-android-models-*.aar found)" >&2
    exit 2
fi

core_matches=("${ROOT}"/build/aar/siren-android-[0-9]*.aar)
models_matches=("${ROOT}"/build/aar/siren-android-models-[0-9]*.aar)
if [ "${#core_matches[@]}" -eq 1 ] && [ -f "${core_matches[0]}" ]; then
    verify_core_one "${core_matches[0]}"
else
    echo "siren: missing <path-to-aar> (and no single build/aar/siren-android-<ver>.aar found)" >&2
    usage >&2
    exit 2
fi

if [ "${#models_matches[@]}" -eq 1 ] && [ -f "${models_matches[0]}" ]; then
    echo ""
    verify_models_one "${models_matches[0]}"
fi
