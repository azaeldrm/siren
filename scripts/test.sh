#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run siren Rust workspace tests on the PC.
# Usage:
#   scripts/test.sh [filter...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
CARGO="$(siren_find_cargo)"
JOBS="${SIREN_JOBS:-$(siren_default_jobs)}"

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
    sed -n '2,5p' "$0"
    exit 0
fi

cd "${ROOT}"
exec "${CARGO}" test --workspace --locked -j "${JOBS}" "$@"
