#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Check host linters and fetch pinned ShellCheck into .toolchain/ (gitignored).
# Does not modify system/shared tools (e.g., global ruff or rustup components).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/toolchain.sh
source "${SCRIPT_DIR}/lib/toolchain.sh"

ROOT="$(siren_repo_root)"
export PATH="${HOME}/.cargo/bin:${HOME}/.local/bin:${PATH}"

PINS_FILE="${ROOT}/third_party/pins.json"
TOOLCHAIN_DIR="${ROOT}/.toolchain"
SC_DIR="${TOOLCHAIN_DIR}/shellcheck"
SC_BIN="${SC_DIR}/shellcheck"

read_pin_field() {
    local field="$1"
    python3 -c '
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
print(data["dev_tools"]["shellcheck"][sys.argv[2]])
' "${PINS_FILE}" "${field}"
}

SC_VERSION="$(read_pin_field version)"
SC_URL="$(read_pin_field url)"
SC_SHA256="$(read_pin_field sha256)"

check_sc_bin() {
    local bin="$1"
    [ -x "${bin}" ] && "${bin}" --version 2>/dev/null | grep -q "version: ${SC_VERSION}\$"
}

mkdir -p "${SC_DIR}"
if ! check_sc_bin "${SC_BIN}"; then
    arch="$(uname -s)-$(uname -m)"
    if [ "${arch}" != "Linux-x86_64" ]; then
        echo "error: pinned ShellCheck download in pins.json is for Linux-x86_64 (got ${arch})" >&2
        exit 1
    fi
    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "${tmp_dir}"' EXIT
    archive="${tmp_dir}/shellcheck.tar.xz"
    echo "Downloading ShellCheck v${SC_VERSION} into .toolchain/shellcheck/..."
    curl -fsSL -o "${archive}" "${SC_URL}"
    printf '%s  %s\n' "${SC_SHA256}" "${archive}" | sha256sum -c --status
    tar -xJf "${archive}" -C "${tmp_dir}"
    mv -f "${tmp_dir}/shellcheck-v${SC_VERSION}/shellcheck" "${SC_BIN}"
    chmod +x "${SC_BIN}"
    rm -rf "${tmp_dir}"
    trap - EXIT
fi

echo "shellcheck: $("${SC_BIN}" --version | awk '/^version:/ {print $2}')"

RUFF_REQUIRED="$(python3 -c '
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    print(tomllib.load(f)["required-version"].lstrip("="))
' "${ROOT}/ruff.toml")"

if command -v ruff >/dev/null 2>&1; then
    ruff_actual="$(ruff --version | awk '{print $2}')"
    if [ "${ruff_actual}" != "${RUFF_REQUIRED}" ]; then
        echo "warning: ruff is ${ruff_actual}, expected ${RUFF_REQUIRED} (leaving shared tool untouched)" >&2
    else
        echo "ruff: ${ruff_actual}"
    fi
else
    echo "error: ruff ${RUFF_REQUIRED} is not installed (install manually; this script does not alter shared tools)" >&2
    exit 1
fi

CARGO="$(siren_find_cargo)"
if "${CARGO}" clippy --version >/dev/null 2>&1; then
    echo "clippy: $("${CARGO}" clippy --version)"
else
    echo "error: cargo clippy is not installed" >&2
    exit 1
fi
if "${CARGO}" fmt --version >/dev/null 2>&1; then
    echo "rustfmt: $("${CARGO}" fmt --version)"
else
    echo "error: cargo fmt is not installed" >&2
    exit 1
fi
