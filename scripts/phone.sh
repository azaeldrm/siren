#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Phone benchmark and sound-check runner for siren-cli on an already-connected Android serial.
# Does not manage adb connections (the caller must grant an active device serial).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REMOTE_DIR="/data/local/tmp/siren"

usage() {
    cat <<'EOF'
Usage:
  scripts/phone.sh --help
  scripts/phone.sh bench <family> <route> [options]

Options:
  --serial <serial>         Target Android device serial (required unless set via ANDROID_SERIAL)
  --model-dir <dir>         Local model directory to push (default: .local/scratch/<family>-model if present)
  --text-file <file>        Local plain-text file to push (default: .local/scratch/app-probe/cpu/push/sents.txt if present)
  --phonemes-file <file>    Local phoneme input file to push (mutually exclusive with --text-file)
  --voice <id>              Voice identifier passed to siren-cli
  --threads <n>             Worker thread count (default: 2)
  --warmup <n>              Warmup runs before timing (default: 1)
  --repeats <n>             Timed runs to record (default: 3; defaults to 1 with --loop-secs)
  --loop-secs <f64>         Run a timed loop until elapsed seconds >= value (forwarded to siren-cli bench)
  --ref <wav>               Reference WAV for scripts/lib/sound_check.py
  --out-dir <dir>           Local output directory (default: build/phone/<family>-<route>)
  --bin <path>              Local siren-cli binary (default: build/android/arm64-v8a/siren-cli)
  --dsp-dir <dir>           Optional local DSP runtime directory to push
  --max-spec-db <float>     Optional spectrum threshold forwarded to sound_check.py
  --min-corr <float>        Optional Pearson correlation threshold forwarded to sound_check.py
  --dry-run                 Print planned commands without invoking adb
  -h, --help                Show this help text

Note: assumes the target serial is already reachable; cleans up /data/local/tmp/siren on exit.
EOF
}

if [ "$#" -eq 0 ]; then
    usage >&2
    exit 2
fi

case "$1" in
    -h|--help)
        usage
        exit 0
        ;;
    bench)
        shift
        ;;
    *)
        echo "error: unknown command '$1'" >&2
        usage >&2
        exit 2
        ;;
esac

if [ "$#" -lt 2 ]; then
    echo "error: bench requires <family> and <route>" >&2
    usage >&2
    exit 2
fi

FAMILY="$1"
ROUTE="$2"
shift 2

SERIAL="${ANDROID_SERIAL:-}"
MODEL_DIR=""
TEXT_FILE=""
PHONEMES_FILE=""
VOICE=""
THREADS="2"
WARMUP="1"
REPEATS="3"
REPEATS_SET=0
LOOP_SECS=""
REF_WAV=""
OUT_DIR=""
CLI_BIN="${ROOT}/build/android/arm64-v8a/siren-cli"
DSP_DIR=""
MAX_SPEC_DB=""
MIN_CORR=""
DRY_RUN=0

while [ "$#" -gt 0 ]; do
    case "$1" in
        --serial)
            SERIAL="${2:?missing value for --serial}"
            shift 2
            ;;
        --model-dir)
            MODEL_DIR="${2:?missing value for --model-dir}"
            shift 2
            ;;
        --text-file)
            TEXT_FILE="${2:?missing value for --text-file}"
            shift 2
            ;;
        --phonemes-file)
            PHONEMES_FILE="${2:?missing value for --phonemes-file}"
            shift 2
            ;;
        --voice)
            VOICE="${2:?missing value for --voice}"
            shift 2
            ;;
        --threads)
            THREADS="${2:?missing value for --threads}"
            shift 2
            ;;
        --warmup)
            WARMUP="${2:?missing value for --warmup}"
            shift 2
            ;;
        --repeats)
            REPEATS="${2:?missing value for --repeats}"
            REPEATS_SET=1
            shift 2
            ;;
        --loop-secs)
            LOOP_SECS="${2:?missing value for --loop-secs}"
            shift 2
            ;;
        --ref)
            REF_WAV="${2:?missing value for --ref}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:?missing value for --out-dir}"
            shift 2
            ;;
        --bin)
            CLI_BIN="${2:?missing value for --bin}"
            shift 2
            ;;
        --dsp-dir)
            DSP_DIR="${2:?missing value for --dsp-dir}"
            shift 2
            ;;
        --max-spec-db)
            MAX_SPEC_DB="${2:?missing value for --max-spec-db}"
            shift 2
            ;;
        --min-corr)
            MIN_CORR="${2:?missing value for --min-corr}"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

resolve_default_path() {
    local rel="$1"
    if [ -e "${ROOT}/${rel}" ]; then
        printf '%s\n' "${ROOT}/${rel}"
        return 0
    fi
    if command -v git >/dev/null 2>&1; then
        local common_dir
        if common_dir="$(git -C "${ROOT}" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
            local common_root
            common_root="$(dirname "${common_dir}")"
            if [ -e "${common_root}/${rel}" ]; then
                printf '%s\n' "${common_root}/${rel}"
                return 0
            fi
        fi
    fi
    return 1
}

if [ -n "${TEXT_FILE}" ] && [ -n "${PHONEMES_FILE}" ]; then
    echo "error: pass at most one of --text-file or --phonemes-file" >&2
    exit 2
fi

if [ -z "${MODEL_DIR}" ]; then
    if default_model_dir="$(resolve_default_path ".local/scratch/${FAMILY}-model")"; then
        MODEL_DIR="${default_model_dir}"
    fi
fi

if [ -z "${TEXT_FILE}" ] && [ -z "${PHONEMES_FILE}" ]; then
    if default_text_file="$(resolve_default_path ".local/scratch/app-probe/cpu/push/sents.txt")"; then
        TEXT_FILE="${default_text_file}"
    fi
fi

if [ -z "${OUT_DIR}" ]; then
    OUT_DIR="${ROOT}/build/phone/${FAMILY}-${ROUTE}"
fi

if [ -z "${SERIAL}" ]; then
    echo "error: --serial <serial> is required (or set ANDROID_SERIAL)" >&2
    exit 2
fi

if ! [[ "${THREADS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --threads must be a positive integer" >&2
    exit 2
fi
if ! [[ "${WARMUP}" =~ ^[0-9]+$ ]]; then
    echo "error: --warmup must be a non-negative integer" >&2
    exit 2
fi
if ! [[ "${REPEATS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --repeats must be a positive integer" >&2
    exit 2
fi
if [ -n "${LOOP_SECS}" ] && ! [[ "${LOOP_SECS}" =~ ^([0-9]+(\.[0-9]*)?|\.[0-9]+)$ ]]; then
    echo "error: --loop-secs must be a non-negative finite number" >&2
    exit 2
fi

quote_cmd() {
    local out=""
    local arg
    for arg in "$@"; do
        out+="$(printf '%q ' "${arg}")"
    done
    printf '%s\n' "${out% }"
}

run_cmd() {
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run] %s\n' "$(quote_cmd "$@")"
    else
        "$@"
    fi
}

build_remote_cli_args() {
    local out_wav="$1"
    local include_loop="${2:-0}"
    local args=("${REMOTE_DIR}/siren-cli" "bench" "--family" "${FAMILY}" "--route" "${ROUTE}" "--threads" "${THREADS}" "--out" "${out_wav}")
    if [ -n "${MODEL_DIR}" ]; then
        args+=("--model-dir" "${REMOTE_DIR}/model")
    fi
    if [ -n "${TEXT_FILE}" ]; then
        args+=("--text-file" "${REMOTE_DIR}/input.txt")
    elif [ -n "${PHONEMES_FILE}" ]; then
        args+=("--phonemes-file" "${REMOTE_DIR}/input.txt")
    fi
    if [ -n "${VOICE}" ]; then
        args+=("--voice" "${VOICE}")
    fi
    if [ "${include_loop}" -eq 1 ] && [ -n "${LOOP_SECS}" ]; then
        local loop_repeats="1"
        if [ "${REPEATS_SET}" -eq 1 ]; then
            loop_repeats="${REPEATS}"
        fi
        args+=("--repeats" "${loop_repeats}" "--loop-secs" "${LOOP_SECS}")
    fi
    local env_prefix=""
    if [ -n "${DSP_DIR}" ]; then
        env_prefix="ADSP_LIBRARY_PATH=${REMOTE_DIR}/dsp "
    fi
    printf 'nice -n 10 %s%s\n' "${env_prefix}" "$(quote_cmd "${args[@]}")"
}

if [ "${DRY_RUN}" -eq 0 ]; then
    command -v adb >/dev/null 2>&1 || {
        echo "error: adb not found in PATH" >&2
        exit 1
    }
    [ -f "${CLI_BIN}" ] || {
        echo "error: siren-cli binary not found: ${CLI_BIN}" >&2
        exit 1
    }
    if [ -n "${MODEL_DIR}" ] && [ ! -d "${MODEL_DIR}" ]; then
        echo "error: model directory not found: ${MODEL_DIR}" >&2
        exit 1
    fi
    if [ -n "${TEXT_FILE}" ] && [ ! -f "${TEXT_FILE}" ]; then
        echo "error: text file not found: ${TEXT_FILE}" >&2
        exit 1
    fi
    if [ -n "${PHONEMES_FILE}" ] && [ ! -f "${PHONEMES_FILE}" ]; then
        echo "error: phonemes file not found: ${PHONEMES_FILE}" >&2
        exit 1
    fi
    if [ -n "${DSP_DIR}" ] && [ ! -d "${DSP_DIR}" ]; then
        echo "error: DSP directory not found: ${DSP_DIR}" >&2
        exit 1
    fi
    if [ -n "${REF_WAV}" ] && [ ! -f "${REF_WAV}" ]; then
        echo "error: reference WAV not found: ${REF_WAV}" >&2
        exit 1
    fi

    device_state="$(adb -s "${SERIAL}" get-state 2>&1)" || {
        echo "error: device '${SERIAL}' is not reachable: ${device_state}" >&2
        exit 1
    }
    if [ "${device_state}" != "device" ]; then
        echo "error: device '${SERIAL}' state is '${device_state}', expected 'device'" >&2
        exit 1
    fi

    mkdir -p "${OUT_DIR}"
    : > "${OUT_DIR}/runs.jsonl"

    cleanup() {
        adb -s "${SERIAL}" shell rm -rf "${REMOTE_DIR}" >/dev/null 2>&1 || true
    }
    trap cleanup EXIT
fi

echo "=== Preparing ${REMOTE_DIR} on ${SERIAL} (family=${FAMILY}, route=${ROUTE}, threads=${THREADS}) ==="
run_cmd adb -s "${SERIAL}" shell "rm -rf ${REMOTE_DIR} && mkdir -p ${REMOTE_DIR}/out"
run_cmd adb -s "${SERIAL}" push "${CLI_BIN}" "${REMOTE_DIR}/siren-cli"
run_cmd adb -s "${SERIAL}" shell "chmod +x ${REMOTE_DIR}/siren-cli"

if [ -n "${DSP_DIR}" ]; then
    run_cmd adb -s "${SERIAL}" push "${DSP_DIR}/." "${REMOTE_DIR}/dsp"
fi
if [ -n "${MODEL_DIR}" ]; then
    run_cmd adb -s "${SERIAL}" push "${MODEL_DIR}/." "${REMOTE_DIR}/model"
fi
if [ -n "${TEXT_FILE}" ]; then
    run_cmd adb -s "${SERIAL}" push "${TEXT_FILE}" "${REMOTE_DIR}/input.txt"
elif [ -n "${PHONEMES_FILE}" ]; then
    run_cmd adb -s "${SERIAL}" push "${PHONEMES_FILE}" "${REMOTE_DIR}/input.txt"
fi

echo "=== Warmup (${WARMUP} run(s)) ==="
for ((w = 1; w <= WARMUP; w++)); do
    remote_cmd="$(build_remote_cli_args "${REMOTE_DIR}/out/warmup.wav")"
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" shell "${remote_cmd}")"
    else
        echo "warmup ${w}/${WARMUP}"
        adb -s "${SERIAL}" shell "${remote_cmd}" >/dev/null
    fi
done

FINAL_WAV="${OUT_DIR}/output.wav"
if [ -n "${LOOP_SECS}" ]; then
    echo "=== Timed loop (${LOOP_SECS}s) ==="
    remote_wav="${REMOTE_DIR}/out/loop.wav"
    remote_cmd="$(build_remote_cli_args "${remote_wav}" 1)"
    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" shell "${remote_cmd}")"
        printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" pull "${remote_wav}" "${FINAL_WAV}")"
    else
        adb -s "${SERIAL}" shell "${remote_cmd}" | tr -d '\r' >> "${OUT_DIR}/runs.jsonl"
        adb -s "${SERIAL}" pull "${remote_wav}" "${FINAL_WAV}" >/dev/null
    fi
else
    echo "=== Timed runs (${REPEATS} run(s)) ==="
    for ((r = 1; r <= REPEATS; r++)); do
        remote_wav="${REMOTE_DIR}/out/run-${r}.wav"
        remote_cmd="$(build_remote_cli_args "${remote_wav}")"
        if [ "${DRY_RUN}" -eq 1 ]; then
            printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" shell "${remote_cmd}")"
            printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" pull "${remote_wav}" "${OUT_DIR}/run-${r}.wav")"
        else
            echo "run ${r}/${REPEATS}"
            line="$(adb -s "${SERIAL}" shell "${remote_cmd}")"
            printf '%s\n' "${line}" | tr -d '\r' >> "${OUT_DIR}/runs.jsonl"
            adb -s "${SERIAL}" pull "${remote_wav}" "${OUT_DIR}/run-${r}.wav" >/dev/null
        fi
    done

    if [ "${DRY_RUN}" -eq 1 ]; then
        printf '[dry-run] cp -f %q %q\n' "${OUT_DIR}/run-${REPEATS}.wav" "${FINAL_WAV}"
    else
        cp -f "${OUT_DIR}/run-${REPEATS}.wav" "${FINAL_WAV}"
    fi
fi

if [ -n "${REF_WAV}" ]; then
    check_args=(python3 "${ROOT}/scripts/lib/sound_check.py" "${FINAL_WAV}" --ref "${REF_WAV}" --json-out "${OUT_DIR}/sound_check.json")
    if [ -n "${MAX_SPEC_DB}" ]; then
        check_args+=(--max-spec-db "${MAX_SPEC_DB}")
    fi
    if [ -n "${MIN_CORR}" ]; then
        check_args+=(--min-corr "${MIN_CORR}")
    fi
    echo "=== Running sound check ==="
    run_cmd "${check_args[@]}"
fi

if [ "${DRY_RUN}" -eq 1 ]; then
    printf '[dry-run] %s\n' "$(quote_cmd adb -s "${SERIAL}" shell rm -rf "${REMOTE_DIR}")"
    echo "Dry run complete."
else
    echo "Results saved in ${OUT_DIR}"
fi
