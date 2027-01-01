# AGENTS.md

`siren`: pure-Rust, modular, zero-dependency on-device text-to-speech engine (no `ggml`, no `llama.cpp`, no C++).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the crate map, dependency boundaries, and end-to-end speech request flow.

## Commands

```sh
scripts/setup-linters.sh      # Fetch pinned ShellCheck into .toolchain/; check ruff/clippy/fmt
scripts/check.sh --policy-only # Policy self-tests + repo policy checks (~3s)
scripts/check.sh              # All checks: policy, ruff, shellcheck, DSP host tests, fmt, clippy, debug+release tests
scripts/test.sh [filter]      # Rust workspace tests
```

## Non-obvious rules

- **Zero external Rust dependencies:** `Cargo.lock` holds only workspace `crates/siren-*` packages (no `source =`), including tests and build scripts.
- **No C++ or CMake:** Only C allowed is clean-room Hexagon DSP code under `dsp/`, `include/siren.h`, and C ABI test fixtures. No `.patch` files, no `ggml`/`llama.cpp`.
- **Families stay isolated:** Engine/shared crates never name a model family (except `crates/siren-engine/src/registry.rs`, `models/`, `tests/`, docs). Families are compiled in, feature-gated, and never reference each other.
- **`unsafe` policy:** `#![forbid(unsafe_code)]` in `siren-engine` and `siren-families`. Elsewhere under `crates/*/src/`, every `unsafe` needs a `// SAFETY:` comment on the same line or within 3 preceding non-blank lines.
- **No env reads in library crates:** Outside `crates/siren-abi/src/bin/`, `build.rs`, and `#[cfg(test)]`. Sole exception: `ADSP_LIBRARY_PATH` in `siren-hexagon` marked `policy-allow: fastrpc-env-interop`.
- **Allowed `dlopen` targets only:** `libvulkan.so`, `libcdsprpc.so`, `libsiren.so`, (in `siren-hexagon`) `libsiren-htp-v*.so`, and (in `siren-vulkan`, non-Android desktop Linux only) `libvulkan.so.1`. Never package `libcdsprpc.so` or `libvulkan.so`.
- **Single homes:** Source/toolchain/linter archives live only in `third_party/pins.json`; HF model URLs live only in `models/catalog.json`; shared shell helpers live in `scripts/lib/toolchain.sh`; keep one root `dsp/` and one root `shaders/`.
- **Clean-room & licence hygiene:** No Qualcomm SDK or proprietary runtime, no GPL/LGPL/AGPL code, no `espeak`/`espeak-ng`, no Phonemis `tagger.json`, no `ArifiLabs/llama-voice.cpp`. `hmx-utils.h` lives only at `dsp/include/hmx-utils.h`.
- **Search visibility:** `.ignore` hides lockfiles and bulky fixtures from `rg`/agent search (use `rg --no-ignore` when needed).
- **Release ABI safety:** Keep `panic = "unwind"` in `[profile.release]` so `catch_unwind` catches panics at the C ABI boundary.
- **Privacy:** Never log spoken text or phonemes — only statuses, counts, durations, and timings.
- **Gradle daemons:** Always pass `--no-daemon`; never run `./gradlew --stop`.
- **Agent files:** Only root `AGENTS.md` (no `CLAUDE.md`, `GEMINI.md`, or tracked symlinks).
