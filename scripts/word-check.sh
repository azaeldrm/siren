#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run 2,000-word ASR word-error-rate checks for siren models and optional reference WAVs.
# Usage:
#   scripts/word-check.sh [options]
#
# Options:
#   --text-file <path>          Input text corpus (default: built-in 2,000-word prose corpus)
#   --kokoro-dir <dir>          Kokoro model directory (default: .local/scratch/kokoro-model)
#   --phonon-dir <dir>          Phonon model directory (default: .local/scratch/phonon-model)
#   --soprano-dir <dir>         Soprano model directory (default: .local/scratch/soprano-model)
#   --out-dir <dir>             Output directory (default: .local/scratch/word-check)
#   --threads <n>               Synthesis threads for siren-cli (default: 4)
#   --siren-cli <path>          Path to release siren-cli binary
#   --models <csv>              Comma-separated subset: kokoro-us,kokoro-uk,phonon,soprano
#   --compare-wav <label=path>  Additional WAV to transcribe and score (repeatable)
#   --self-test                 Run unit tests for alignment, WER, and corpus stats
#   -h, --help                  Show this help message
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

TEXT_FILE=""
KOKORO_DIR="${ROOT}/.local/scratch/kokoro-model"
PHONON_DIR="${ROOT}/.local/scratch/phonon-model"
SOPRANO_DIR="${ROOT}/.local/scratch/soprano-model"
OUT_DIR="${ROOT}/.local/scratch/word-check"
THREADS=4
SIREN_CLI=""
MODELS_CSV="kokoro-us,kokoro-uk,phonon,soprano"
SELF_TEST=0
COMPARE_WAVS=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --text-file)
            TEXT_FILE="$2"
            shift 2
            ;;
        --kokoro-dir)
            KOKORO_DIR="$2"
            shift 2
            ;;
        --phonon-dir)
            PHONON_DIR="$2"
            shift 2
            ;;
        --soprano-dir)
            SOPRANO_DIR="$2"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="$2"
            shift 2
            ;;
        --threads)
            THREADS="$2"
            shift 2
            ;;
        --siren-cli)
            SIREN_CLI="$2"
            shift 2
            ;;
        --models)
            MODELS_CSV="$2"
            shift 2
            ;;
        --compare-wav)
            COMPARE_WAVS+=("$2")
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            exit 2
            ;;
    esac
done

PY_HELPER="${ROOT}/scripts/lib/word_check.py"

if [ "${SELF_TEST}" -eq 1 ]; then
    exec python3 "${PY_HELPER}" --self-test
fi

mkdir -p "${OUT_DIR}"

if [ -z "${TEXT_FILE}" ]; then
    TEXT_FILE="${OUT_DIR}/corpus.txt"
    echo "[word-check] writing built-in corpus to ${TEXT_FILE}"
    python3 "${PY_HELPER}" --write-corpus "${TEXT_FILE}"
fi

if [ ! -f "${TEXT_FILE}" ]; then
    echo "error: text file not found: ${TEXT_FILE}" >&2
    exit 2
fi

wants_model() {
    local target="$1"
    local padded=",${MODELS_CSV},"
    [[ "${padded}" == *",${target},"* ]]
}

ensure_siren_cli() {
    if [ -n "${SIREN_CLI}" ] && [ -x "${SIREN_CLI}" ]; then
        return 0
    fi
    if [ -x "${ROOT}/target/release/siren-cli" ]; then
        SIREN_CLI="${ROOT}/target/release/siren-cli"
        return 0
    fi
    local cargo_bin
    cargo_bin="$(siren_find_cargo)"
    echo "[word-check] building release siren-cli"
    (cd "${ROOT}" && "${cargo_bin}" build --release --locked -p siren-abi --bin siren-cli -j "${THREADS}")
    SIREN_CLI="${ROOT}/target/release/siren-cli"
}

run_uv_whisper() {
    if uv run --offline --with faster-whisper python3 "$@" 2>/dev/null; then
        return 0
    fi
    uv run --with faster-whisper python3 "$@"
}

ENTRIES_TSV="${OUT_DIR}/entries.tsv"
: > "${ENTRIES_TSV}"

run_synth() {
    local label="$1"
    local slug="$2"
    local model_dir="$3"
    local voice="$4"
    local wav_path="${OUT_DIR}/${slug}.wav"
    local log_path="${OUT_DIR}/${slug}.synth.json"
    local start_ms end_ms elapsed_s

    ensure_siren_cli
    echo "[word-check] synthesizing ${label} (voice=${voice}, threads=${THREADS})"
    start_ms="$(date +%s%3N)"
    "${SIREN_CLI}" speak \
        --model-dir "${model_dir}" \
        --threads "${THREADS}" \
        --voice "${voice}" \
        --text-file "${TEXT_FILE}" \
        --out "${wav_path}" > "${log_path}"
    end_ms="$(date +%s%3N)"
    elapsed_s="$(python3 -c 'import sys; print(f"{(int(sys.argv[2])-int(sys.argv[1]))/1000.0:.3f}")' "${start_ms}" "${end_ms}")"
    printf '%s\t%s\t%s\t%s\n' "${label}" "${wav_path}" "${elapsed_s}" "${OUT_DIR}/${slug}.transcript.txt" >> "${ENTRIES_TSV}"
}

if wants_model "kokoro-us" && [ -d "${KOKORO_DIR}" ]; then
    run_synth "siren Kokoro US (af_heart)" "siren-kokoro-us" "${KOKORO_DIR}" "af_heart"
fi

if wants_model "kokoro-uk" && [ -d "${KOKORO_DIR}" ]; then
    run_synth "siren Kokoro UK (bf_emma)" "siren-kokoro-uk" "${KOKORO_DIR}" "bf_emma"
fi

if wants_model "phonon" && [ -d "${PHONON_DIR}" ]; then
    run_synth "siren Phonon (default)" "siren-phonon" "${PHONON_DIR}" "default"
fi

if wants_model "soprano" && [ -d "${SOPRANO_DIR}" ]; then
    run_synth "siren Soprano (default)" "siren-soprano" "${SOPRANO_DIR}" "default"
fi

cmp_idx=0
for spec in "${COMPARE_WAVS[@]}"; do
    cmp_idx=$((cmp_idx + 1))
    label="${spec%%=*}"
    wav_path="${spec#*=}"
    if [ "${label}" = "${spec}" ] || [ -z "${label}" ] || [ ! -f "${wav_path}" ]; then
        echo "error: invalid --compare-wav '${spec}' (expected label=existing.wav)" >&2
        exit 2
    fi
    safe_slug="$(python3 -c 'import re, sys; print(re.sub(r"[^a-z0-9]+", "-", sys.argv[1].lower()).strip("-") or "cmp")' "${label}")"
    printf '%s\t%s\t\t%s\n' "${label}" "${wav_path}" "${OUT_DIR}/cmp-${cmp_idx}-${safe_slug}.transcript.txt" >> "${ENTRIES_TSV}"
done

if [ ! -s "${ENTRIES_TSV}" ]; then
    echo "error: no models found and no --compare-wav entries provided" >&2
    exit 2
fi

SPEC_JSON="${OUT_DIR}/batch-spec.json"
python3 - "${TEXT_FILE}" "${ENTRIES_TSV}" "${SPEC_JSON}" <<'PY'
import json
import sys
from pathlib import Path

text_file, tsv_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
entries = []
for line in Path(tsv_path).read_text(encoding="utf-8").splitlines():
    if not line:
        continue
    label, wav, synth_s, tx_out = line.split("\t")
    item = {"label": label, "wav": wav, "transcript_out": tx_out}
    if synth_s:
        item["synth_s"] = float(synth_s)
    entries.append(item)
Path(out_path).write_text(json.dumps({"text_file": text_file, "entries": entries}, indent=2) + "\n", encoding="utf-8")
PY

echo "[word-check] running ASR scoring with faster-whisper (base.en)"
run_uv_whisper "${PY_HELPER}" \
    --score-batch "${SPEC_JSON}" \
    --json-out "${OUT_DIR}/results.json" \
    --md-out "${OUT_DIR}/results.md"
