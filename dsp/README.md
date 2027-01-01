# Zero-SDK Hexagon (HMX/HVX) DSP Library

Builds the clean-room zero-SDK Hexagon v75 FastRPC DSP shared library
**`libsiren-htp-v75.so`** without any Qualcomm Hexagon SDK, CMake, or network fetch.

The DSP library is packaged under `assets/siren/dsp/` on Android so `siren` stays self-contained
and never ships proprietary runtime libraries (`libcdsprpc.so` or `libvulkan.so`).

## Layout (`dsp/`)

- `siren_dsp_skel.c` — Minimal clean-room FastRPC skeleton exporting only
  `siren_dsp_skel_handle_invoke` (open, close, probe; extended with kernels in Step 5).
- `rt.c`, `rt_div.inc`, `rt_half.inc`, `rt_math.inc`, `rt_printf.inc` — Self-contained compiler,
  half-float, integer division, single-precision libm, and minimal `snprintf` helpers.
- `test_rt.c` — Host PC unit tests for `rt.c`.
- `include/` — Clean-room freestanding C, QuRT, HAP, FastRPC, and `hmx-utils.h` headers
  (compiled with `-ffreestanding -nostdinc`).
- `v75.ld` — Linker script (4 KiB pages, `p_offset == p_vaddr`).
- `exports.map` — Version script exporting only `siren_dsp_skel_handle_invoke`.
- `imports-allowlist.txt` — Checked-in allowlist of permitted unsigned-PD firmware imports.
- `add_swiv.py` — Clean-room script appending the Hexagon SWIV ELF section (`0xD3574956`).
- `check_dsp_elf.py` — ELF32 layout, SWIV, SONAME, `DT_NEEDED`, export, and import verifier.

## How to build

Provide an upstream LLVM build with the Hexagon target enabled (default path:
`.local/toolchain/llvm-hmx/build`; pinned commit in `third_party/pins.json` under `llvm_hexagon`),
then run:

```sh
scripts/build-hexagon.sh --llvm /path/to/llvm-hmx/build
```

You can also pass the path via `SIREN_HEXAGON_LLVM`. This compiles `dsp/siren_dsp_skel.c` and
`dsp/rt.c` directly with `clang`, generates empty `libc.so`/`libgcc.so` `DT_NEEDED` stubs with
`llvm-mc` and `ld.lld`, appends the SWIV section with `dsp/add_swiv.py`, and verifies the output
with `dsp/check_dsp_elf.py`, producing `build/hexagon/libsiren-htp-v75.so`.

## Host runtime tests

```sh
cc -O2 -Wall -Wextra -Werror -DSIREN_RT_TEST_PREFIX=rt_test_ -Idsp dsp/test_rt.c -lm -o /tmp/siren_test_rt
/tmp/siren_test_rt
```

(`scripts/check.sh` runs this automatically using a temporary directory.)

## Provenance

See [LICENSES.md](../LICENSES.md) and [NOTICE](../NOTICE) for full provenance and licence texts.
