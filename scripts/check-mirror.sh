#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Verify the local mirror staging folder (.local/mirror/) against models/catalog.json:
# exact byte sizes, SHA-256 digests, sharing-permissible licences, model card, notices,
# zero forbidden files, and optional --self-test against tampered synthetic mirrors.
#
# Usage:
#   scripts/check-mirror.sh [--mirror <dir>] [--self-test]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
python3 -B "${ROOT}/scripts/lib/mirror.py" --root "${ROOT}" "$@"
