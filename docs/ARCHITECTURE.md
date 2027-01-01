# Architecture

`siren` is a pure-Rust, zero-dependency, modular on-device text-to-speech engine. Every Rust crate in `Cargo.lock` lives inside this workspace (no external crates, no C++, no CMake).

## Crate map and dependencies

| Crate | Role | Internal dependencies | `unsafe` policy |
|---|---|---|---|
| `crates/siren-core` | Errors, cancellation, model packages, text normalization, sentences, phonemes, WAV, JSON, safetensors and GGUF readers | none | `// SAFETY:` required |
| `crates/siren-cpu` | Thread pool, kernels, conv, LSTM, ops, STFT | `siren-core` | `// SAFETY:` required |
| `crates/siren-vulkan` | Vulkan GPU backend (`libvulkan.so` loaded dynamically, never packaged) | `siren-core` | `// SAFETY:` required |
| `crates/siren-hexagon` | Hexagon NPU host backend (`libcdsprpc.so` loaded dynamically, never packaged) | `siren-core` | `// SAFETY:` required |
| `crates/siren-families` | Compiled-in, feature-gated voice families (`kokoro`, `phonon`, `soprano`) | `siren-core`, and optionally `siren-cpu`, `siren-vulkan`, `siren-hexagon` | `#![forbid(unsafe_code)]` |
| `crates/siren-engine` | Family-agnostic engine: routes, fallback, yielding, job lifecycle | `siren-core`, `siren-families`, `siren-vulkan`, `siren-hexagon` | `#![forbid(unsafe_code)]` |
| `crates/siren-abi` | Public C ABI (`libsiren.{so,a}` matching `include/siren.h`), JNI, and the `siren-cli` binary | all of the above | `// SAFETY:` required |

Non-Rust directories:

- `include/siren.h`: public C ABI header.
- `android-core/`, `android-models/`: the two Android libraries.
- `apps/`: internal test and benchmark apps, not part of a release.
- `shaders/`: Vulkan compute shaders.
- `dsp/`: clean-room zero-SDK Hexagon v75 FastRPC DSP library (`libsiren-htp-v75.so`).
- `models/`: catalog (`models/catalog.json`), per-model manifests, and conversion scripts.
- `third_party/pins.json`: single home for pinned source/toolchain/linter archives and checksums.
- `scripts/`: build, test, linter setup, and modular repository policy checks (`scripts/policy/`).

```text
Android app
   ├── android-models (optional downloader, the only part that uses the network)
   └── android-core (Kotlin API)
          └── siren-abi (C ABI, JNI, siren-cli)
                 └── siren-engine (routes, fallback, yielding)
                        ├── siren-families (one module per family; no cross-family deps)
                        │      ├── siren-cpu
                        │      ├── siren-vulkan
                        │      └── siren-hexagon ──► dsp/ (runs on the NPU)
                        └── siren-core (used by every crate)
```

### Boundaries

- Shared crates never name a model family (except the single registration list at `crates/siren-engine/src/registry.rs`, `models/`, `tests/`, and docs).
- A family under `crates/siren-families/src/<name>/` never references another family.
- Only `libvulkan.so`, `libcdsprpc.so`, `libsiren.so`, and (inside `siren-hexagon`) `libsiren-htp-v*.so` may be referenced as shared libraries from Rust crate source.
- Library crates do not read environment variables (except `ADSP_LIBRARY_PATH` in `siren-hexagon` with `policy-allow: fastrpc-env-interop`).

## One speech request, start to finish

1. The caller (the Kotlin `Siren` class, a C program or `siren-cli`) loads a model folder. `siren-core` checks its `siren.json`, and `siren-engine` picks the route: the fixed one, or the first of NPU, GPU and CPU that works.
2. `speak` hands the text to the engine, which runs one job at a time on the route's worker thread.
3. The family splits the text into sentences, then turns each into spoken words and into the model's own units (phonemes or text tokens).
4. The family runs its model on the chosen backend and returns audio piece by piece. Kokoro runs `bert` -> `text_cnn` -> `prosody` -> `f0n` -> `har` -> `decoder` -> `istft`; Phonon and Soprano generate step by step.
5. The engine passes each piece to the caller with the sentence's position in the original text. Between pieces it handles cancelling, yielding, and falling back or returning to the NPU.
6. The result holds counts and timings only, never text or phonemes.

### C ABI path

`include/siren.h` and `crates/siren-abi/src/lib.rs` define the versioned C ABI (`siren_abi_version`, `siren_status_name`, `siren_log_set`, `siren_options_init`, `siren_speak_params_init`, `siren_load`, `siren_unload`, `siren_verify_model`, `siren_last_error`, `siren_get_model_info`, `siren_speak`, `siren_cancel`, `siren_yield`, `siren_resume`, `siren_hardware_listener_set`, plus engine-only extras `siren_active_route`, `siren_is_hardware_yielded`, `siren_supports_family`, `siren_voice_at`, `siren_prepare`, and `siren_memory_bytes`). `siren_load`/`siren_speak` delegate through the shared `siren-engine` runtime, with `on_audio` returning `1` to continue or `0` to stop cleanly (`stopped = 1`), and uppercase status names (`"OK"`, `"INVALID_USE"`, ..., `"INTERNAL"`). Release builds keep `panic = "unwind"` so `catch_unwind` prevents Rust panics from crossing the C ABI boundary.

## Deliberate model-output improvements

- **Soprano (`zero_dc_nyquist = true` by default):** Upstream Soprano's Vocos decoder emits a constant ~-64 dBFS 16,000 Hz tone (exact Nyquist at 32 kHz) because `exp(log_mag) > 0` at bin 1024 sums coherently in phase across even-hop (`hop = 512`) overlap-add frames, along with a ~-69.5 dBFS DC offset at bin 0. `siren` deliberately defaults `VocosDecodeOptions::zero_dc_nyquist = true` to zero STFT bins `0` and `n_fft / 2` before inverse FFT, eliminating the audible 16 kHz tone (`-64.0 -> -111.8 dBFS`) while leaving all audible speech frequencies (`47 Hz .. 15 kHz`) unchanged (`< -112 dBFS` difference).
