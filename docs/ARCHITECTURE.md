# Architecture

`siren` is a pure-Rust, zero-dependency, modular on-device text-to-speech engine. Every Rust crate in `Cargo.lock` lives inside this workspace (no external crates, no C++, no CMake).

## Crate map and dependencies

| Crate | Role | Internal dependencies | `unsafe` policy |
|---|---|---|---|
| `crates/siren-core` | Errors, cancellation, WAV I/O, JSON, safetensors, GGUF reader | none | `// SAFETY:` required |
| `crates/siren-cpu` | Thread pool, kernels, conv, LSTM, ops, STFT | `siren-core` | `// SAFETY:` required |
| `crates/siren-engine` | Family-agnostic engine loop, traits, yield, fallback (scaffold) | none | `#![forbid(unsafe_code)]` |
| `crates/siren-families` | Compiled-in, feature-gated TTS families (`kokoro`; placeholder features `phonon`, `soprano`) | `siren-core`, `siren-cpu` (via `kokoro` feature) | `#![forbid(unsafe_code)]` |
| `crates/siren-vulkan` | Optional Vulkan GPU backend skeleton (`libvulkan.so` loaded dynamically, never packaged) | none | `// SAFETY:` required |
| `crates/siren-hexagon` | Optional Hexagon NPU host backend skeleton (`libcdsprpc.so` loaded dynamically, never packaged) | none | `// SAFETY:` required |
| `crates/siren-abi` | Public C ABI (`libsiren.{so,a}` matching `include/siren.h`) and `siren-cli` binary | `siren-core`, `siren-cpu`, `siren-families` | `// SAFETY:` required |

Non-Rust directories:

- `include/siren.h`: public C ABI header.
- `dsp/`: clean-room zero-SDK Hexagon v75 FastRPC DSP library (`libsiren-htp-v75.so`).
- `models/`: catalog (`models/catalog.json`), per-model manifests, and conversion scripts.
- `third_party/pins.json`: single home for pinned source/toolchain/linter archives and checksums.
- `scripts/`: build, test, linter setup, and modular repository policy checks (`scripts/policy/`).

```text
siren-abi (C ABI + siren-cli)
   ├── siren-families (feature-gated per family; no cross-family deps)
   │      ├── siren-cpu
   │      └── siren-core
   ├── siren-cpu ──► siren-core
   └── siren-core

Standalone scaffolds: siren-engine, siren-vulkan, siren-hexagon
```

### Boundaries

- Shared crates never name a model family (except the single registration list at `crates/siren-engine/src/registry.rs`, `models/`, `tests/`, and docs).
- A family under `crates/siren-families/src/<name>/` never references another family.
- Only `libvulkan.so`, `libcdsprpc.so`, `libsiren.so`, and (inside `siren-hexagon`) `libsiren-htp-v*.so` may be referenced as shared libraries from Rust crate source.
- Library crates do not read environment variables (except `ADSP_LIBRARY_PATH` in `siren-hexagon` with `policy-allow: fastrpc-env-interop`).

## One speech request, start to finish

### CLI path (implemented today)

1. `crates/siren-abi/src/bin/siren_cli.rs` parses flags (`--model` / `--model-dir`, `--phonemes` / `--phonemes-file`, `--voice`, `--speed`, `--threads`, `--seed`, `--out`).
2. `CliModel::load` in `crates/siren-families/src/lib.rs` reads either a model folder's `siren.json` (validating that the relative model path stays inside the folder after canonicalization) or a standalone `.gguf` file via `siren-core::gguf::GgufFile`.
3. It detects the family from metadata (`siren.family` or `general.architecture`) and dispatches to the compiled-in family loader (`kokoro::KokoroModel::load_from_gguf`).
4. `siren_cli` creates a `siren_cpu::CpuPool` (1..=8 worker threads) and calls `CliModel::synthesize_phonemes`.
5. Inside `crates/siren-families/src/kokoro/`, synthesis runs its stages in order (`bert` -> `text_cnn` -> `prosody` -> `f0n` -> `har` -> `decoder` -> `istft`), returning float audio, sample rate, unknown-symbol count, and per-stage timings.
6. `siren_cli` converts samples with `siren_core::wav::float_to_pcm16`, writes the WAV with `write_pcm16_wav_file`, and prints timing counts only (never spoken text or phonemes).

### C ABI path

`include/siren.h` and `crates/siren-abi/src/lib.rs` define the versioned C ABI (`siren_abi_version`, `siren_status_name`, `siren_log_set`, `siren_options_init`, `siren_speak_params_init`, `siren_load`, `siren_unload`, `siren_verify_model`, `siren_last_error`, `siren_get_model_info`, `siren_speak`, `siren_cancel`, `siren_yield`, `siren_resume`, `siren_hardware_listener_set`, plus engine-only extras `siren_active_route`, `siren_is_hardware_yielded`, `siren_supports_family`, `siren_voice_at`, `siren_prepare`, and `siren_memory_bytes`). `siren_load`/`siren_speak` delegate through the shared `siren-engine` runtime, with `on_audio` returning `1` to continue or `0` to stop cleanly (`stopped = 1`), and uppercase status names (`"OK"`, `"INVALID_USE"`, ..., `"INTERNAL"`). Release builds keep `panic = "unwind"` so `catch_unwind` prevents Rust panics from crossing the C ABI boundary.

## Deliberate model-output improvements

- **Soprano (`zero_dc_nyquist = true` by default):** Upstream Soprano's Vocos decoder emits a constant ~-64 dBFS 16,000 Hz tone (exact Nyquist at 32 kHz) because `exp(log_mag) > 0` at bin 1024 sums coherently in phase across even-hop (`hop = 512`) overlap-add frames, along with a ~-69.5 dBFS DC offset at bin 0. `siren` deliberately defaults `VocosDecodeOptions::zero_dc_nyquist = true` to zero STFT bins `0` and `n_fft / 2` before inverse FFT, eliminating the audible 16 kHz tone (`-64.0 -> -111.8 dBFS`) while leaving all audible speech frequencies (`47 Hz .. 15 kHz`) unchanged (`< -112 dBFS` difference).
