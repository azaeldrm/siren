#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds and ELF-verifies the zero-SDK Hexagon v75 DSP library (libsiren-htp-v75.so)
# directly with Hexagon LLVM (clang, llvm-mc, ld.lld) — zero CMake, zero network fetch.
# Output: build/hexagon/libsiren-htp-v75.so
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dsp_dir="${repo_root}/dsp"
build_dir="${repo_root}/build/hexagon"
llvm_dir="${SIREN_HEXAGON_LLVM:-${repo_root}/.local/toolchain/llvm-hmx/build}"
debug_build=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --llvm)
            if [[ $# -lt 2 ]]; then
                echo "error: --llvm requires a path" >&2
                exit 2
            fi
            llvm_dir="$2"
            shift 2
            ;;
        --debug)
            debug_build=1
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: scripts/build-hexagon.sh [--llvm <path>] [--debug]

Options:
  --llvm <path>   Hexagon LLVM build root (containing bin/clang) or bin/ dir.
                  Defaults to $SIREN_HEXAGON_LLVM or .local/toolchain/llvm-hmx/build.
  --debug         Compile with -DHTP_DEBUG=1 instead of -DNDEBUG=1.
EOF
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -x "${llvm_dir}/bin/clang" ]]; then
    hex_llvm_bin="${llvm_dir}/bin"
elif [[ -x "${llvm_dir}/clang" ]]; then
    hex_llvm_bin="${llvm_dir}"
else
    cat >&2 <<EOF
error: Hexagon LLVM toolchain not found at '${llvm_dir}'.
Pass --llvm <path/to/llvm-hmx/build> or set SIREN_HEXAGON_LLVM.
Expected an upstream LLVM build (see third_party/pins.json 'llvm_hexagon') with clang, ld.lld, and llvm-mc.
EOF
    exit 1
fi

hex_clang="${hex_llvm_bin}/clang"
hex_lld="${hex_llvm_bin}/ld.lld"
hex_mc="${hex_llvm_bin}/llvm-mc"
for tool in "${hex_clang}" "${hex_lld}" "${hex_mc}"; do
    if [[ ! -x "${tool}" ]]; then
        echo "error: required Hexagon LLVM tool not found: ${tool}" >&2
        exit 1
    fi
done

resource_dir="$("${hex_clang}" -print-resource-dir)"
if [[ ! -d "${resource_dir}/include" ]]; then
    echo "error: clang resource include dir not found: ${resource_dir}/include" >&2
    exit 1
fi

dsp_version="v75"
hex_cpu="hexagon${dsp_version}"
hex_arch_flag="0x75"
soname="libsiren-htp-${dsp_version}.so"

obj_dir="${build_dir}/obj"
stub_dir="${build_dir}/stub_dso"
mkdir -p "${obj_dir}" "${stub_dir}"

cflags=(
    --target=hexagon-unknown-unknown-elf
    "-mcpu=${hex_cpu}"
    "-mhvx=${dsp_version}"
    -mhvx-length=128b
    -mhmx
    -O3
    -G0
    -fPIC
    -fvisibility=hidden
    -fno-math-errno
    -fno-trapping-math
    -ffinite-math-only
    -fno-strict-aliasing
    -fno-stack-protector
    -ffunction-sections
    -fdata-sections
    -ffreestanding
    -nostdinc
    -Wall
    -Wextra
    -Wno-unused-function
    -Werror
    "-ffile-prefix-map=${repo_root}=siren"
    "-ffile-prefix-map=${dsp_dir}=dsp"
    "-ffile-prefix-map=${llvm_dir}=llvm"
    "-ffile-prefix-map=${HOME:-/nonexistent}=u"
    -isystem "${resource_dir}/include"
    -isystem "${dsp_dir}/include"
    "-I${dsp_dir}"
)

if [[ "${debug_build}" -eq 1 ]]; then
    cflags+=(-DHTP_DEBUG=1)
else
    cflags+=(-DNDEBUG=1)
fi

sources=(
    "${dsp_dir}/siren_dsp_skel.c"
    "${dsp_dir}/rt.c"
)

objects=()
for src in "${sources[@]}"; do
    base="$(basename "${src}" .c)"
    obj="${obj_dir}/${base}.o"
    echo "Compiling ${base}.c"
    extra_flags=()
    if [[ "${base}" == "rt" ]]; then
        extra_flags+=(-fno-finite-math-only)
    fi
    "${hex_clang}" "${cflags[@]}" "${extra_flags[@]}" -c "${src}" -o "${obj}"
    objects+=("${obj}")
done

# Empty stub DSOs record DT_NEEDED for firmware libc.so and libgcc.so.
empty_obj="${stub_dir}/empty.o"
"${hex_mc}" -triple=hexagon "-mcpu=${hex_cpu}" -filetype=obj /dev/null -o "${empty_obj}"

stub_dsos=()
for lib in libc.so libgcc.so; do
    stub="${stub_dir}/${lib}"
    "${hex_lld}" -shared -soname "${lib}" "${empty_obj}" -o "${stub}"
    stub_dsos+=("${stub}")
done

raw_so="${build_dir}/${soname}.unswiv"
out_so="${build_dir}/${soname}"

"${hex_lld}" \
    -shared \
    -soname "${soname}" \
    --hash-style=sysv \
    --gc-sections \
    -Bsymbolic \
    --strip-all \
    --version-script "${dsp_dir}/exports.map" \
    -T "${dsp_dir}/v75.ld" \
    -z nognustack \
    -z norelro \
    -z max-page-size=4096 \
    -z common-page-size=4096 \
    --allow-shlib-undefined \
    -o "${raw_so}" \
    "${objects[@]}" \
    --no-as-needed "${stub_dsos[@]}"

python3 -I "${dsp_dir}/add_swiv.py" -i "${raw_so}" -o "${out_so}"
python3 -I "${dsp_dir}/check_dsp_elf.py" \
    --so "${out_so}" \
    --allowlist "${dsp_dir}/imports-allowlist.txt" \
    --soname "${soname}" \
    --export siren_dsp_skel_handle_invoke \
    --arch-flag "${hex_arch_flag}"

echo "Built and verified ${out_so}"
