#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Stage the local Hugging Face mirror folder (.local/mirror/) from verified local model files,
# write README.md (model card), NOTICE, LICENSES.md, per-model siren.json, and SHA256SUMS.txt,
# then verify everything with scripts/check-mirror.sh. Does NOT create a repo or upload anything.
#
# Usage:
#   scripts/prepare-mirror.sh [--mirror <dir>] [--kokoro-src <dir>] [--phonon-src <dir>] [--soprano-src <dir>]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
python3 -B "${ROOT}/scripts/lib/mirror.py" --root "${ROOT}" --prepare "$@"
