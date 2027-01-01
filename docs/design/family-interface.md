<!-- SPDX-License-Identifier: MIT -->

# Family Interface & Engine Boundary Review (Step 7)

**Status:** Updated for the shared engine contract (Draft 11, `SIREN_ABI_VERSION 1`). Sections 1–6 preserve the original Step 7 Part 1 pre-merge review record (written against the initial Kokoro + Phonon tree plus read-only NPU and Soprano branches). Sections 7–9 record the post-Soprano duplication audit, the shared engine contract C ABI reference record, and the Step 8 Soprano outside-folder diff audit.

---

## 1. Executive Summary

The core design holds up well across three very different TTS architectures:

- **Kokoro** (non-autoregressive phoneme encoder + acoustic predictor + vocoder, 24 kHz, speed `0.5..=2.0`, CPU + Hexagon NPU, 28 voices, US/UK G2P).
- **Phonon** (continuous-latent autoregressive transformer + flow-matching head + streaming Mimi decoder, 24 kHz, fixed speed `1.0`, CPU, 43 per-file voices, Unigram tokenizer).
- **Soprano** (discrete-token Qwen3 autoregressive LM + windowed ConvNeXt/Vocos decoder, 32 kHz, fixed speed `1.0`, CPU, 1 built-in voice, BPE tokenizer).

No redesign of `Family`, `Model`, `Speech`, `Progress`, or `RouteWorker` is needed. The issues found are small, localized rough edges: one dead return value (`AudioSink::emit -> bool`), duplicated validation and GGUF/PRNG boilerplate across families, two NPU-branch coupling points (`detect_phone` ignoring `dsp_lib_dir` + 24 kHz assumption in `sanity.rs`), one minor C ABI omission (`siren_model_info` lacks `default_voice`), and one internal `siren-abi` struct-copy hazard around padding bytes (fixable internally without touching the ABI).

---

## 2. Issues Found

### 2.1 `AudioSink::emit` returns an unused `bool`

- **What is awkward:** `AudioSink::emit(&mut self, samples: &[i16]) -> bool` (`crates/siren-core/src/family.rs:280`) implies a family should stop early mid-step when `emit` returns `false`. In reality, the engine's `BufferSink` (`crates/siren-engine/src/worker.rs:50-55`) unconditionally returns `true`, buffers the entire step's PCM on the worker thread, and checks caller cancellation only *after* `Speech::next` returns. As a result, `KokoroSpeech::next` (`kokoro/family.rs:450`) discards `let _ = sink.emit(&pcm)`, and `PhononSpeech::flush_buffered` (`phonon/family.rs:258, 360`) threads `keep_going: bool` upward only to discard `let _keep_going`.
- **Who it affects:** Every family (`Kokoro`, `Phonon`, `Soprano`, `FakeFamily`) and `siren-engine/src/worker.rs`.
- **Smallest change:** Change `AudioSink::emit(&mut self, samples: &[i16])` to return `()` and document explicitly that cancellation is observed between `Speech::next` calls, not inside `emit`. (Alternative if mid-step cancellation is ever wanted: keep `bool` and document that `BufferSink` always returns `true` in v1; returning `()` is cleaner and removes dead control flow.)
- **Breakage in NPU and Soprano:**
  - **NPU:** `kokoro/family.rs:450` calls `sink.emit(&pcm)`; changing the return type is a 1-line edit in `kokoro/family.rs` (a file NPU also modifies). `kokoro/npu.rs` does not touch `AudioSink`.
  - **Soprano:** Zero breakage — Soprano has not implemented `Speech` yet and benefits from a cleaner trait when it joins the engine.

### 2.2 Speed validation is duplicated and subtly inconsistent between `Engine` and families

- **What is awkward:** `Engine::speak_into` (`crates/siren-engine/src/engine.rs:777-782`) validates `speed.is_finite() && speed > 0.0` (`InvalidArg`) and `min_speed <= speed <= max_speed` (`Unsupported`). Both `KokoroEngineModel::validate_request` (`kokoro/family.rs:294-305`) and `PhononEngineModel::validate_request` (`phonon/family.rs:95-105`) repeat those checks, and Phonon checks `(speed - 1.0).abs() > 1e-6` while `Engine` uses exact `<` / `>`. A value like `1.0 + 5e-7` is therefore rejected by `Engine::speak` (`Unsupported`) yet accepted by direct `Model::start`. Soprano is also fixed-speed (`1.0`) and would duplicate the same check a third time.
- **Who it affects:** `siren-core::family::ModelInfo`, `siren-engine`, `Kokoro`, `Phonon`, and `Soprano`.
- **Smallest change:** Add `ModelInfo::validate_speed(&self, speed: f32) -> SirenResult<()>` (and optionally `is_fixed_speed(&self) -> bool`) on `ModelInfo` in `siren-core/src/family.rs` with one shared rule, and call it from `Engine::speak_into` and every family's `validate_request`.
- **Breakage in NPU and Soprano:**
  - **NPU:** None if additive; calling it from `kokoro/family.rs` should wait until after NPU merges to avoid a conflict in `kokoro/family.rs`.
  - **Soprano:** None — Soprano can call `self.info.validate_speed(speed)` directly when implementing `soprano/family.rs`.

### 2.3 `detect_phone()` ignores `EngineConfig::dsp_lib_dir`, and NPU arch `75` is hardcoded in three crates

- **What is awkward:**
  1. In the NPU branch, `siren-engine/src/routes.rs:12` calls `siren_hexagon::probe_npu_arch(None)`, discarding `EngineConfig::dsp_lib_dir` during `Engine::load` (`engine.rs:573`). If an Android app supplies a custom `dsp_lib_dir`, the initial probe does not receive it.
  2. Supported NPU generation `75` is duplicated in three places: `siren-hexagon/src/fastrpc.rs:369` (`SUPPORTED_ARCHES`), `siren-engine/src/routes.rs:41` (`phone.npu_arch != 75`), and `kokoro/family.rs:222` (`phone.has_npu && phone.npu_arch == 75`). Adding Hexagon v79 later would require touching engine, backend, and every NPU-capable family.
- **Who it affects:** NPU branch (`siren-engine/src/routes.rs`, `kokoro/family.rs`, `siren-hexagon`) and any future NPU generation or NPU-enabled family.
- **Smallest change:** Add `detect_phone_with(dsp_lib_dir: Option<&Path>) -> Phone` (keeping `detect_phone()` as a wrapper calling `None`) and call `detect_phone_with(config.dsp_lib_dir.as_deref())` in `Engine::load`. Have `route_supported_on_phone` query `siren_hexagon::validate_dsp_arch` (when the NPU backend is compiled in) instead of duplicating `!= 75`, and let `KokoroFamily::routes` check `phone.has_npu` (or a `siren-hexagon` helper) rather than hardcoding `75`.
- **Breakage in NPU and Soprano:**
  - **NPU:** Directly touches `siren-engine/src/routes.rs` and `kokoro/family.rs` — must be applied *after* NPU merges (or folded into the NPU merge).
  - **Soprano:** Zero breakage (CPU-only in 0.1.0).

### 2.4 NPU branch's `SegmentSanityTracker` hardcodes a 24 kHz sample-count threshold

- **What is awkward:** In the NPU branch, `crates/siren-engine/src/sanity.rs:25-26` sets `MIN_SILENCE_SAMPLES = 4_800` ("200 ms at 24 kHz") and `Engine::speak_inner` constructs `SegmentSanityTracker::new()` without passing `sample_rate`. Soprano outputs **32 kHz** audio (where 200 ms is `6_400` samples, not `4_800`). Although `sanity.rs` only runs on non-CPU routes (`active_route != Route::Cpu`) and Soprano is CPU-only in 0.1.0, baking a 24 kHz constant into the shared engine breaks the "nothing may assume 24 kHz" invariant as soon as any 32 kHz or 48 kHz family gets a GPU or NPU route.
- **Who it affects:** NPU branch (`siren-engine/src/sanity.rs`, `engine.rs`), Soprano (32 kHz), and any future non-24 kHz family on GPU/NPU.
- **Smallest change:** Pass `sample_rate: i32` into `SegmentSanityTracker::new(sample_rate)` so `min_silence_samples = (sample_rate.max(1) as usize / 5).max(1)` (200 ms at any rate) and scale `min_window_samples` cleanly (or floor at 1024).
- **Breakage in NPU and Soprano:**
  - **NPU:** Modifies `crates/siren-engine/src/sanity.rs`, `engine.rs`, and `tests/sanity_fallback.rs` — apply right after NPU merges.
  - **Soprano:** None now; prevents a silent 32 kHz threshold mismatch later.

### 2.5 `Model::resume` and streaming budget-truncation contracts are underspecified (and Kokoro has a guard gap)

- **What is awkward:**
  1. **Missing-payload guard asymmetry:** `PhononEngineModel::resume` (`phonon/family.rs:165-169`) explicitly rejects `progress.state.is_none() && progress.samples_delivered > 0` with `InvalidArg` to prevent repeating already-delivered audio. `KokoroEngineModel::resume` (`kokoro/family.rs:398`) instead falls back to `self.start(...)`, which would silently repeat audio from sample 0 if a caller or test ever passed a state-less `Progress` with `samples_delivered > 0`.
  2. **Cross-precision resume expectation:** `SPEC.md §3.2` guarantees *word/boundary continuity* ("without losing or repeating words") on route fallback, whereas `PhononProgressState` documents "bit-identical resume". On NPU-to-CPU or future GPU-to-CPU fallback, arithmetic precision differs slightly (`<= 1.5 dB` acoustic match, not bit-for-bit).
  3. **Streaming split-retry vs frame/step limit:** For streaming autoregressive families (Phonon and Soprano), once any audio for the current chunk has been emitted (`frames_delivered_in_chunk > 0`), hitting the frame/step limit cannot retry-split the chunk without repeating words; the family must truncate cleanly and advance (`phonon/family.rs:267`).
- **Who it affects:** `Kokoro`, `Phonon`, `Soprano`, and `siren-core/src/family.rs` documentation.
- **Smallest change:** Document all three invariants on `Model::resume` and `Speech::next` in `siren-core/src/family.rs`, and add the 4-line `if progress.samples_delivered > 0 { return Err(SirenError::invalid_arg(...)); }` guard to `KokoroEngineModel::resume`.
- **Breakage in NPU and Soprano:**
  - **NPU:** Zero breakage (`KokoroSpeech::progress` always populates `state: Some(...)`); wait until after NPU merges before editing `kokoro/family.rs`.
  - **Soprano:** Zero breakage; gives Soprano a clear `resume()` and step-limit contract before implementing `soprano/family.rs`.

### 2.6 `Package` lacks `voice_file` and `ModelInfo::from_package` helpers

- **What is awkward:**
  1. Resolving a voice's optional file role (`find_voice` -> `file_role` -> `find_file`) is hand-rolled in `phonon/weights.rs:1166-1180` (also flagged in `rust-phonon/report.md` §5.4).
  2. Constructing `ModelInfo` from `Package` (cloning `id`, `name`, `family`, `license`, `default_voice`, and mapping `package.voices` into `Vec<Voice>`) is duplicated verbatim in `kokoro/family.rs:240-258` (and NPU's `load_weights_and_info`), `phonon/family.rs:53-71`, and will be repeated in `soprano/family.rs`.
- **Who it affects:** `siren-core::package`, `siren-core::family`, and all three families.
- **Smallest change:** Add `Package::voice_file(&self, voice_id: &str) -> SirenResult<Option<&PackageFile>>` in `siren-core/src/package.rs` and `ModelInfo::from_package(pkg: &Package, sample_rate: i32, min_speed: f32, max_speed: f32) -> Self` in `siren-core/src/family.rs`.
- **Breakage in NPU and Soprano:**
  - **NPU:** Purely additive in `siren-core` (zero breakage); refactoring `kokoro/family.rs` waits until after NPU merges.
  - **Soprano:** Purely additive; Soprano can call `ModelInfo::from_package` directly when joining the engine.

### 2.7 `CliPhonemeRunner` leaks a Kokoro-only CLI concern into `siren-families/src/lib.rs` and breaks Soprano-only feature builds

- **What is awkward:** `crates/siren-families/src/lib.rs:25-170` defines `CliPhonemeRun` and `CliPhonemeRunner` purely for `siren-cli --phonemes` (a test/comparison flag that only Kokoro implements). Two problems follow:
  1. `crates/siren-abi/Cargo.toml` depends directly on `siren-families` solely for the `siren-cli` binary, even though `libsiren.so` only needs `siren-engine`.
  2. `CliPhonemeRunner` is gated behind `#[cfg(any(feature = "kokoro", feature = "phonon"))]` — building the workspace with `--no-default-features --features soprano` (or `--no-default-features`) will fail to compile `siren-cli` because `siren_families::CliPhonemeRunner` disappears.
- **Who it affects:** `siren-families/src/lib.rs`, `siren-abi/Cargo.toml`, `siren-abi/src/bin/siren_cli.rs`, and feature-subset builds (especially Soprano-only builds).
- **Smallest change:** Remove the outer `#[cfg(any(feature = "kokoro", feature = "phonon"))]` on `CliPhonemeRun` / `CliPhonemeRunner` so the type always compiles and returns `SirenError::unsupported` when `"kokoro"` is not enabled. (Longer-term optional cleanup: keep `siren-cli` in its own small workspace binary crate so `siren-abi` never depends on `siren-families`.)
- **Breakage in NPU and Soprano:**
  - **NPU:** Zero breakage in `siren_cli.rs` (NPU adds `--stage-timings`, `--op-timings`, `--test-yield` to `siren_cli.rs`, which stays untouched by this fix).
  - **Soprano:** Minor 2-line merge in `siren-families/src/lib.rs` (where Soprano adds `pub mod soprano;`), and immediately makes `--no-default-features --features soprano` compile cleanly.

### 2.8 `siren_core::timing` (NPU branch) puts DSP-shaped `OpTimingRecord` fields in `siren-core` and uses process-wide statics

- **What is awkward:** The NPU branch adds `crates/siren-core/src/timing.rs` with two global observers:
  - `TimingObserver = fn(&str, f64, f64, usize)` — family-agnostic, zero-overhead when disabled (`AtomicBool` relaxed load), privacy-clean, and directly reusable by Phonon and Soprano for Step 10 (`scripts/phone.sh profile`).
  - `OpTimingRecord` — carries DSP-kernel-specific fields (`op: u32`, `m/n/k`, `kernel`, `stride`, `dilation`, `flags`, `elapsed_us`) inside `siren-core`. Also, because both observers are process-wide statics without an engine identifier, two concurrent engines in the same process interleave timing records if profiling is enabled.
- **Who it affects:** NPU branch (`siren-core/src/timing.rs`, `kokoro/npu.rs`, `siren_cli.rs`), and future Step 10 profiling for Phonon and Soprano.
- **Smallest change:** Keep stage timing (`timing::record`) in `siren-core` — it is genuinely shared across all three families and stays strictly outside the C ABI. Mark `OpTimingRecord` as an internal CLI/profiling hook (never exposed through C ABI), or relocate `OpTimingRecord` to `siren-hexagon` after NPU merges if desired. Do **not** change `timing.rs` before NPU merges.
- **Breakage in NPU and Soprano:**
  - **NPU:** Moving or renaming anything in `timing.rs` before NPU merges would break `kokoro/family.rs`, `kokoro/npu.rs`, and `siren_cli.rs`.
  - **Soprano:** Zero breakage; after NPU merges, Soprano can emit `stage_lm` / `stage_vocos` through `siren_core::timing::record`.

### 2.9 `ctx.abort_signal` is wired in `RouteContext` but ignored by real families

- **What is awkward:** `RouteWorker` allocates and triggers `ctx.abort_signal` (`siren-core/src/family.rs:82-149`) on open/call timeout and shutdown, yet neither `KokoroFamily::open` (CPU or NPU) nor `PhononFamily::open` retains or polls `ctx.abort_signal`. On NPU, `acquire_global_npu_owner` takes only `timeout`, not `abort_signal`; on CPU, a slow step (e.g., Kokoro's 1.4–2.8 s CPU decode step) cannot exit early on timeout or `siren_unload`.
- **Who it affects:** `siren-engine/src/worker.rs`, `Kokoro` (CPU and NPU), `Phonon`, and `Soprano`.
- **Smallest change:** Keep `abort_signal` in `RouteContext` (no signature change) and document it as an optional cooperative cancellation signal; adopt it opportunistically in long-running loops (e.g., Step 10 Kokoro CPU step shortening and `NpuOwner` wait loops).
- **Breakage in NPU and Soprano:** None.

### 2.10 `siren_model_info` in `include/siren.h` omits `default_voice`

- **What is awkward:** `siren.json` requires `"default_voice"`, `siren_core::family::ModelInfo` exposes `pub default_voice: String`, and `siren_speak_params.voice = NULL` uses it, yet `siren_model_info` (`include/siren.h:56-66`) exposes only `voices` (count) and not `default_voice`. Because `load_package` does not require `voices[0]` to be `default_voice`, a C or Android/Kotlin caller building a voice picker cannot tell which voice is the default without reading `siren.json` itself.
- **Who it affects:** `include/siren.h`, `crates/siren-abi/src/{types.rs, lib.rs}`, and the upcoming Android/Kotlin layer (Step 12).
- **Smallest change:** Before removing `"not final"` from `include/siren.h`, either append `const char *default_voice;` at the end of `siren_model_info` (expanding `siren_model_info` from 56 to 64 bytes on LP64, backed by a cached `CString` on `SirenEngine`) or leave `siren_model_info` unchanged (since `struct_size` allows appending fields later without breaking ABI v1 callers). Appending `default_voice` before freezing v1 is cleanest and avoids an immediate v1.1 extension in Step 12.
- **Breakage in NPU and Soprano:** **Zero** — neither NPU nor Soprano modifies `include/siren.h` or `siren-abi/src/types.rs`.

### 2.11 Internal padding bytes in `siren-abi` `init_sized_struct` copy

- **What is awkward:** On 64-bit LP64 (`x86_64` and `aarch64`), several C ABI structs contain implicit alignment padding holes (in the Draft 6 layout: `siren_options` 4 B trailing; `siren_chunk` 4 B after `sample_rate`; `siren_speak_params` 4 B after `speed` and 4 B trailing; `siren_hardware_event` 4 B after `reason`). That is completely standard C11/Rust `#[repr(C)]` layout. Inside the earlier `crates/siren-abi/src/types.rs`, `init_sized_struct` copied `let mut tmp = *src;` as raw `*const u8` bytes into `out`, which read uninitialized struct padding bytes under Rust's abstract machine (UB under Miri / potential stack-byte leakage).
- **Who it affects:** `crates/siren-abi/src/types.rs` internal implementation only (not the C ABI layout or signatures).
- **Smallest change:** Fix internally in `crates/siren-abi/src/types.rs` without changing any struct layout or public signature (zero the destination prefix up to `n` and write fields / zero-padded bytes cleanly).
- **Breakage in NPU and Soprano:** **Zero.**

### 2.12 GGUF tokenizer metadata key policy exception (`scripts/policy/hygiene.py`)

- **What is awkward:** Standard GGUF files store tokenizer tables under `"tokenizer.<vendor>.*"` metadata keys whose vendor segment matches a repo hygiene ban. The Soprano branch adds a narrow 11-key allowlist scoped to `crates/siren-core/src/tokenizer_bpe.rs`. If a future family reads a GGUF-embedded Unigram or WordPiece tokenizer, it will hit the same policy rule.
- **Who it affects:** Soprano (`tokenizer_bpe.rs`), `scripts/policy/hygiene.py`, and future GGUF-tokenizer families.
- **Smallest change:** Keep Soprano's narrow exception for now; if a second GGUF tokenizer reader is added later, centralize those metadata key constants in one shared module (`crates/siren-core/src/gguf/`).
- **Breakage in NPU and Soprano:** None.

### 2.13 Load-time peak RSS from overlapping mmap and unpacked weight copies

- **What is awkward:** NPU Session 2 profiling (`rust-npu/log.md`) revealed `~552 MB` peak RSS (`VmHWM`) for Kokoro on both CPU and NPU because `KokoroWeights::load` holds the full 208 MiB mapped GGUF file simultaneously with ~325 MiB of unpacked FP32 `Vec<f32>` tensors, and `NpuStageRunner::new` packs 144 MiB of DSP slabs while those FP32 weights are still live. This is **not** a trait limitation — `Family::open` owns the entire load sequence — so it can be fixed internally inside `kokoro` without changing `Family`.
- **Who it affects:** Kokoro CPU and NPU memory footprint on mobile devices.
- **Smallest change:** Drop the GGUF mapping as soon as tensor decoding completes, and stream/consume weights during `NpuStageRunner::new` (internal to `kokoro/`, after NPU merges).
- **Breakage in NPU and Soprano:** Do not touch `kokoro/weights.rs` or `kokoro/npu.rs` before NPU merges.

### 2.14 Minor notes (no action required now)

- **`UnigramTokenizer::decode_piece_bytes` visibility** (`rust-phonon/report.md` §5.6): Soprano uses `tokenizer_bpe.rs` with its own byte decoder, so there is still only one consumer. Keep private until a second caller needs it.
- **`siren_verify_model` vs `family.check`:** `siren_verify_model(model)` verifies `siren.json`, path containment, sizes, and SHA-256 checksums, reporting error detail via `siren_last_error()`. Callers check family availability with `siren_supports_family`, and `siren_load(p, out)` runs `family.check`. Keep as-is.
- **Speed check skipped on `Route::Npu`:** `Engine::load` (`engine.rs:650`) skips `run_speed_test` for `Route::Npu` so load remains fast, while the NPU branch's `sanity.rs` guards every non-CPU chunk before `on_audio` and falls back silently if NPU output is corrupt. Keep as-is.

---

## 3. Shared Code Duplication Inventory (Step 7 Part 2 Input)

When Step 7 Part 2 ("Move parts used by both families into the shared crates") runs, these concrete duplications across Kokoro, Phonon, and Soprano should move into `siren-core` / `siren-cpu`:

| Duplicated piece | Current locations | Recommended shared home | Conflicts with NPU / Soprano? |
|---|---|---|---|
| `ModelInfo` construction from `Package` | `kokoro/family.rs:240-258`, `phonon/family.rs:53-71` (+ needed by Soprano) | `siren_core::family::ModelInfo::from_package` | Additive in `siren-core`; refactor `kokoro/family.rs` after NPU merges |
| Speed range & finiteness check | `engine.rs:777-782`, `kokoro/family.rs:294-305`, `phonon/family.rs:95-105` (+ needed by Soprano) | `siren_core::family::ModelInfo::validate_speed` | Additive in `siren-core`; refactor `kokoro/family.rs` after NPU merges |
| Voice file role lookup | `phonon/weights.rs:1166-1180` | `siren_core::package::Package::voice_file` | None |
| Bounded regular-file reader (`read_file_bounded`) | `siren-core/src/package.rs:265`, `phonon/weights.rs:112` | `siren_core::package::read_file_bounded` | None |
| SplitMix64 PRNG (+ Box-Muller Gaussian) | `kokoro/stages.rs:600`, `phonon/model.rs:388`, `soprano/lm.rs:89` | `siren_core::rng::SplitMix64` | Additive; refactor Soprano/Phonon/Kokoro after branches merge |
| GGUF shape-checked 1D/2D/F32/Q8_0 tensor readers | `kokoro/weights.rs:433`, `phonon/flow.rs:362`, `phonon/mimi.rs:107`, `phonon/seanet.rs:496`, `phonon/weights.rs:410,648`, `soprano/weights.rs:634,648` | `siren_core::gguf::GgufFile` (`read_tensor_1d`, `read_tensor_2d`, `read_tensor_f32_checked`) + `siren_cpu::transformer` weight loader helper | Additive in `siren-core`; migrate families after merges |

**Intentionally NOT shared (keep per-family):**
- Post-normalization character allowlists (`fix_kokoro_phonemes`, `normalize_for_phonon`, `normalize_for_soprano`): each model's vocabulary and punctuation rules are architecture-specific; only `siren_core::normalize::normalize_english` is shared.
- Sub-sentence chunking budgets and retry policies (`KOKORO_PIECE_MAX_PHONEMES` / `KOKORO_PIECE_MAX_FRAMES`, `PHONON_MAX_CHUNK_TOKENS`, `SOPRANO_MAX_CHUNK_CHARS` / `SOPRANO_DEFAULT_MAX_STEPS`): all three reuse shared `siren_core::split::{split_text_by, split_text_once}`, while keeping their own limits.

---

## 4. What Should Stay Unchanged

1. **The three-trait family boundary (`Family` -> `Model` -> `Speech`)** in `crates/siren-core/src/family.rs`: cleanly separates stateless validation/route listing (`Family: Send + Sync`), route-bound weights/hardware (`Model: Send + 'static`), and per-sentence streaming state (`Speech: Send + 'static`). It fits Kokoro, Phonon, and Soprano without leaking any model-specific concept into `siren-core` or `siren-engine`.
2. **Engine-owned `RouteWorker` thread and timeout/abandonment discipline** (`crates/siren-engine/src/worker.rs`): isolates hardware calls from caller threads, ensures zero engine locks are held across family or callback invocations, catches panics at every boundary, and aligns cleanly with Hexagon FastRPC single-owner thread affinity (`NpuOwner`).
3. **Opaque, processor-independent `Progress`** (`Arc<dyn Any + Send + Sync>`): lets Kokoro snapshot `PreparedPiece` (avoiding re-running BERT/Prosody/F0N on NPU->CPU fallback) and lets Phonon/Soprano snapshot generated latents/tokens for KV-cache rebuild, with zero family-specific fields in `siren-core`.
4. **Engine-owned sentence splitting (`split_sentences`) and per-sentence `Chunk` metadata** (`sample_rate`, `text_start..text_end`, `segment`, `segment_end`): natively supports mixed sample rates (24 kHz and 32 kHz), preserves UTF-8 byte provenance, and keeps spoken text out of all logs and `Debug` output.
5. **Single registration point (`siren-engine/src/registry.rs`) and feature-gated isolation (`siren-families`)** with `#![forbid(unsafe_code)]` in both `siren-engine` and `siren-families`.
6. **Flat `RouteContext` struct** (`route`, `threads`, `dsp_lib_dir`, `pipeline_cache_dir`, `low_priority`, `call_timeout`, `abort_signal`): simpler, type-safe, and zero-overhead compared to a generic key-value map.
7. **C ABI versioned `struct_size` convention, 16-symbol export map (`siren.map`), `panic = "unwind"` + `catch_unwind`, and `siren_log_set` drain safety.**

---

## 5. C ABI v1 Pre-Freeze Checklist

Before dropping `/* Draft C ABI — not final until step 7. */` from `include/siren.h`:

1. **Decide `siren_model_info.default_voice` (Issue 2.10):** recommended — append `const char *default_voice;` at the end of `siren_model_info` before freezing v1 so Android/Kotlin callers can identify the default voice directly.
2. **Keep current LP64 struct field order:** matches `SPEC.md §5.1` verbatim; exact sizes, alignments, offsets, enum values, and status names are now locked by `scripts/test.sh abi` (both Rust and C11).
3. **Keep `siren_unload` contract:** cancels active speech, drains in-flight `siren_speak`, retires workers, and frees resources; caller makes no other calls during or after `siren_unload`.
4. **Verify `scripts/test.sh lifecycle` and `scripts/test.sh abi` pass** in both debug and release with zero memory/thread/fd leaks.

---

## 6. Recommended Merge & Change Order

To avoid cross-branch merge pain while completing Step 7 and Step 8 cleanly:

1. **Merge `feature/v0.1.0-interface` (this mission) first:** adds this review, lifecycle/leak tests (plus internal-only fixes), and the recorded C ABI layout test. Zero interface changes and zero merge conflicts with NPU or Soprano.
2. **Merge `feature/v0.1.0-npu` second** (once NPU phone verification & DSP review conclude): lands `siren_core::timing`, `siren-engine/src/sanity.rs`, `routes.rs` NPU probing, and `kokoro/family.rs` NPU route.
3. **Run Step 7 Part 2 on top of the merged branch (interface freeze + shared refactor):**
   - Add `siren-core` shared helpers (`ModelInfo::from_package`, `ModelInfo::validate_speed`, `Package::voice_file`, `read_file_bounded`, `SplitMix64`, `GgufFile` 1D/2D helpers).
   - Apply the small cross-cutting fixes in one clean pass: `AudioSink::emit -> ()`, `detect_phone_with(dsp_lib_dir)` + single `SUPPORTED_ARCHES` source of truth, sample-rate-aware `SegmentSanityTracker::new(sample_rate)`, Kokoro `resume()` `samples_delivered > 0` guard, and `CliPhonemeRunner` feature-gate fix.
   - Apply the settled `siren_model_info.default_voice` decision, update the recorded C ABI layout test, and remove the `"not final"` notice in `include/siren.h`.
4. **Merge `feature/v0.1.0-soprano` and wire Soprano into `siren-engine` (Step 8 join) fourth:** Soprano implements `soprano/family.rs` directly against the frozen v1 interface (`ModelInfo::from_package`, `validate_speed`, `AudioSink::emit`, `siren_core::timing`), validating the Step 8 milestone without touching engine or C ABI code.
5. **Merge `feature/v0.1.0-text` (Follow-up 3 pronunciation rules) independently** whenever the owner approves the listening samples — it is confined to `siren-core/src/phonemes/` and Kokoro tests and does not interact with Steps 7 or 8.

---

## 7. Post-Refactor Duplication Audit (Step 7 Final — All 3 Families)

With Kokoro (CPU/GPU/NPU), Phonon (CPU), and Soprano (CPU) integrated and Step 7 complete, all shared utilities listed in Section 3 plus the teacher-forced diagnostic trace layer are centralized:

- `ModelInfo::from_package`, `ModelInfo::is_fixed_speed`, `ModelInfo::validate_speed` (`crates/siren-core/src/family.rs`) — used by `siren-engine`, Kokoro, Phonon, and Soprano.
- `Package::voice_file`, `read_file_bounded` (`crates/siren-core/src/package.rs`) — used by `siren-core` and Phonon.
- `SplitMix64` (`crates/siren-core/src/rng.rs`) — used by Kokoro (`GaussianRng::new`), Phonon (`sample_gaussian_noise`), and Soprano (`SopranoLmSession`).
- `GgufFile::{tensor_f16, check_tensor_shape, read_tensor_f32_checked, read_tensor_1d, read_tensor_2d, read_tensor_3d}` and `GgufStream::check_tensor_shape` (`crates/siren-core/src/gguf/mod.rs`) — used by Kokoro, Phonon, and Soprano.
- `siren_hexagon::{SUPPORTED_ARCHES, is_supported_dsp_arch}` (`crates/siren-hexagon/src/fastrpc.rs`) — single source of truth for supported NPU generations across `siren-hexagon`, `siren-engine/src/routes.rs`, and `kokoro/family.rs`.
- `SegmentSanityTracker::new(sample_rate)` and `check_pcm_sanity_for_rate` (`crates/siren-engine/src/sanity.rs`) — sample-rate-aware across 16/24/32/48 kHz models.
- `crates/siren-families/src/teacher_trace.rs` (`pub(crate)`, `#![forbid(unsafe_code)]`, zero family names, gated behind `#[cfg(any(feature = "phonon", feature = "soprano"))]`) — extracts the ~250 lines of duplicated `TRACE_MAGIC`, `TRACE_VERSION`, `TraceWriter`, `TraceReader`, `VecMetrics`, `compare_vecs`, `fmt_f64`, `fmt_opt_f64`, and `emit_stage_metrics` previously copy-pasted verbatim between `phonon/teacher_diag.rs` and `soprano/teacher_diag.rs`, with unit tests covering round-trip, bad magic/version/tag rejection, truncation/trailing/length-overflow rejection, and `compare_vecs` edge cases.
- Existing shared building blocks already reused across families: `siren_core::normalize::normalize_english`, `siren_core::split::{split_text_by, split_text_once}`, `siren_core::wav::float_to_pcm16`, `siren_core::timing`, `siren_core::tokenizer_bpe`, and `siren_cpu` kernels (`dwconv_tm`, `linear_f16_fast`, `streaming_istft`, etc.).
- Cross-family isolation verified: zero references from any of `kokoro/`, `phonon/`, or `soprano/` to another family; `#![forbid(unsafe_code)]` preserved in `siren-engine` and `siren-families`.

### Remaining duplication between families (and why each piece should stay)

| Piece still duplicated / parallel | Locations | Reason to keep per-family |
|---|---|---|
| 2D transpose loops (`transpose_2d` vs `transpose_tc_to_ct` / `transpose_ct_to_tc`) | `kokoro/stages.rs`, `phonon/seanet.rs` | ~10-line nested loops with opposite layout naming (`[rows, cols]` vs `[T, C]`/`[C, T]`). Keeping them local preserves dimension-order clarity at each call site and avoids a micro-utility with no real reuse savings. |
| Inline `sigmoid_f32` helper | `kokoro/stages.rs`, `kokoro/npu.rs` | Single-line `1.0 / (1.0 + (-x).exp())` scalar helper; trivial and inlined by LLVM. |
| Box-Muller Gaussian / sampling wrappers over `SplitMix64` | `kokoro/stages.rs` (`GaussianRng` / `Xoshiro256**`), `phonon/model.rs` (`sample_gaussian_noise` stateless counter), `soprano/lm.rs` (nucleus/rep-penalty sampler) | Each family's exact bit-deterministic sequence is coupled to its architecture: Kokoro streams harmonic noise via `Xoshiro256**`, Phonon indexes `(frame, dim)` statelessly via `SplitMix64::mix` for mid-sentence `resume()`, and Soprano samples discrete tokens from logits. |
| Weight storage enums and layer structs (`WeightBuf`, `LinearWeights`, `Conv1dWeights` vs `LinearMatrix`, `SeanetWeights` vs `WeightMatrix`, `VocosWeightStorage`) | `kokoro/weights.rs`, `phonon/{weights,flow,mimi,seanet}.rs`, `soprano/{weights,vocos}.rs` | Each family carries a distinct dtype mix and layout (F16/F32 + HMX-tiled NPU slabs, `Q8_0`/`F32` + causal streaming convs, `Q8_0`/`F16`/`F32` + windowed Vocos). A single generic wrapper would add runtime dispatch overhead or force memory-regressing conversions. |
| Thin GGUF tensor/metadata validation wrappers | `kokoro/weights.rs`, `phonon/{weights,flow,mimi,seanet}.rs`, `soprano/weights.rs` | Core shape/dtype validation now lives in `GgufFile`/`GgufStream::check_tensor_shape` and `read_tensor_{1d,2d,3d}`. Remaining thin wrappers carry family-specific rules (Kokoro binary16 finiteness and header-only `load_data: bool`; Phonon `Q8_0` blocks and dual names; Soprano `check_tensor` error prefixing). |
| `check_len` slice-length helpers | `phonon/{flow,seanet}.rs`, inline closures in `{phonon,soprano}/teacher_diag.rs` | 5-line error-formatting helpers with family-specific stage prefixes; negligible size and clearer locally. |
| `kokoro/diag.rs` comparison stats vs `teacher_trace::compare_vecs` | `kokoro/diag.rs`, `teacher_trace.rs` | Different metric schemas: Kokoro stage diagnostics track `non_finite`, `frame_diff`, and Pearson `corr` against CPU output; Phonon/Soprano teacher-forced traces track `cosine` and `snr_db` against saved reference traces. |
| `first_chunk_from_text_file` vs `first_prompt_from_text_file` | `phonon/teacher_diag.rs`, `soprano/teacher_diag.rs` | ~12 lines reading the first sentence and calling family-specific normalization, chunking, and tokenization. |
| Post-normalization text/phoneme filters & spoken-content guards | `kokoro/family.rs` (`fix_kokoro_phonemes`, `has_spoken_phoneme`), `phonon/model.rs` (`normalize_for_phonon`), `soprano/lm.rs` (`normalize_for_soprano`) | All three start from `siren_core::normalize::normalize_english`; the post-pass character/phoneme allowlists and substitutions are tied directly to each model's training vocabulary. |
| Sub-sentence chunking budgets and split-retry loops | `kokoro/family.rs`, `phonon/family.rs`, `soprano/family.rs` | All three reuse `siren_core::split::{split_text_by, split_text_once}` with architecture-specific limits (Kokoro 510 phonemes / 400 frames; Phonon 64 tokens / 50 words; Soprano char/token/step budgets). |
| `set_cli_{first,later}_group_override` atomics | `phonon/family.rs`, `soprano/family.rs` | 3-line `AtomicUsize` overrides dispatched from `siren-families/src/lib.rs` with zero cross-family coupling. |
| `Family::check` / `Model::resume` family-id & missing-payload guards, and internal runner traits | `kokoro/{family,runner}.rs`, `phonon/{family,model}.rs`, `soprano/{family,pipeline}.rs` | Explicit ~15-line checks keep every family self-contained and isolated under feature gates; internal runners reflect distinct execution graphs. |

---

## 8. Shared Engine Contract C ABI Reference Record (Draft 11)

`include/siren.h` implements the shared engine contract at **`SIREN_ABI_VERSION == 1`**. All struct layouts, enum values, bit flags, uppercase status names, C11 function signatures (`-std=c11 -Wall -Wextra -Werror`), and Rust `no_mangle` export names are enforced by `crates/siren-abi/tests/abi.rs` (`scripts/test.sh abi`) and `crates/siren-abi/tests/contract.rs`, C-vs-Rust signature parity is enforced by `scripts/policy/abi.py` (`c-abi-match`), and symbol visibility is enforced via `crates/siren-abi/siren.map` (`global: siren_*; Java_*; local: *;`).

### 8.1 LP64 Struct Layouts (`x86_64` / `aarch64`)

| Struct | Size | Align | Fields (`offset: size type name`) |
|---|---:|---:|---|
| `siren_options` | 56 | 8 | `0:8 size_t struct_size`, `8:8 const char *model_dir`, `16:4 int32_t route`, `20:4 int32_t threads`, `24:4 int32_t low_priority`, `28:4 int32_t npu_wait_ms`, `32:8 const char *dsp_lib_dir`, `40:8 const char *pipeline_cache_dir`, `48:4 int32_t skip_routes` *(4 B tail pad at `52..56`)* |
| `siren_model_info` | 72 | 8 | `0:8 size_t struct_size`, `8:8 const char *id`, `16:8 const char *name`, `24:8 const char *family`, `32:8 const char *license`, `40:8 int64_t memory_bytes`, `48:4 int32_t sample_rate`, `52:4 float min_speed`, `56:4 float max_speed`, `60:4 int32_t voices`, `64:8 const char *default_voice` |
| `siren_voice` | 32 | 8 | `0:8 size_t struct_size`, `8:8 const char *id`, `16:8 const char *name`, `24:8 const char *language` |
| `siren_chunk` | 56 | 8 | `0:8 size_t struct_size`, `8:8 const int16_t *samples`, `16:8 size_t count`, `24:4 int32_t sample_rate`, `32:8 size_t text_start`, `40:8 size_t text_end`, `48:4 int32_t segment`, `52:4 int32_t segment_end` *(4 B pad at `28..32`)* |
| `siren_speak_params` | 72 | 8 | `0:8 size_t struct_size`, `8:8 const char *text`, `16:8 const char *voice`, `24:4 float speed`, `32:8 int64_t job`, `40:4 int32_t route`, `48:8 siren_audio_fn on_audio`, `56:8 void *user`, `64:4 int32_t flags` *(4 B pad at `28..32`, 4 B pad at `44..48`, 4 B tail pad at `68..72`)* |
| `siren_result` | 88 | 8 | `0:8 size_t struct_size`, `8:8 int64_t job`, `16:4 int32_t route`, `20:4 int32_t fell_back`, `24:4 int32_t fallback_reason`, `28:4 int32_t stopped`, `32:8 double hardware_wait_ms`, `40:8 double first_output_ms`, `48:8 double total_ms`, `56:4 int32_t fallbacks`, `60:4 int32_t unknown_symbols`, `64:8 size_t text_done`, `72:8 int64_t samples`, `80:8 double cpu_ms` |
| `siren_hardware_event` | 40 | 8 | `0:8 size_t struct_size`, `8:4 int32_t type`, `12:4 int32_t route`, `16:4 int32_t reason`, `24:8 int64_t job`, `32:8 double waited_ms` *(4 B pad at `20..24`)* |

`siren-abi/src/types.rs` writes all structs through `AbiWriteBytes::write_zero_padded` into a zeroed buffer before copying `min(caller_size, size_of::<T>())` bytes, so padding holes are deterministically zeroed.

### 8.2 Enums, Flags, and Status Names

- **`siren_status` (`sizeof == 4`):**
  - `0` `SIREN_OK` (`"OK"`), `1` `SIREN_ERR_INVALID_USE` (`"INVALID_USE"`), `2` `SIREN_ERR_OUT_OF_MEMORY` (`"OUT_OF_MEMORY"`), `3` `SIREN_ERR_MODEL_INVALID` (`"MODEL_INVALID"`), `4` `SIREN_ERR_HARDWARE_FAILED` (`"HARDWARE_FAILED"`), `5` `SIREN_ERR_NPU_BUSY` (`"NPU_BUSY"`), `6` `SIREN_ERR_ENGINE_BUSY` (`"ENGINE_BUSY"`), `7` `SIREN_ERR_CANCELLED` (`"CANCELLED"`), `8` `SIREN_ERR_TIMEOUT` (`"TIMEOUT"`), `9` `SIREN_ERR_INPUT` (`"INPUT"`), `10` `SIREN_ERR_INPUT_TOO_LONG` (`"INPUT_TOO_LONG"`), `11` `SIREN_ERR_PERMISSION` (`"PERMISSION"`), `12` `SIREN_ERR_INTERNAL` (`"INTERNAL"`). Out-of-range values return `"UNKNOWN"`.
- **`siren_route` (`sizeof == 4`):** `0` `SIREN_ROUTE_AUTO`, `1` `SIREN_ROUTE_NPU`, `2` `SIREN_ROUTE_GPU`, `3` `SIREN_ROUTE_CPU`.
- **`siren_options.skip_routes` flags (`1 << siren_route`):** `SIREN_SKIP_NPU = 0x02`, `SIREN_SKIP_GPU = 0x04`, `SIREN_SKIP_CPU = 0x08`.
- **`siren_speak_params.flags`:** `SIREN_SPEAK_NO_PRONUNCIATION_RULES = 0x01`.
- **`siren_log_level` (`sizeof == 4`):** `0` `SIREN_LOG_INFO`, `1` `SIREN_LOG_WARN`.
- **`siren_hardware_event_type` (`sizeof == 4`):** `0` `SIREN_EVENT_YIELDED`, `1` `SIREN_EVENT_RESUMED`, `2` `SIREN_EVENT_WAITING`, `3` `SIREN_EVENT_FELL_BACK`, `4` `SIREN_EVENT_RETURNED`, `5` `SIREN_EVENT_NPU_DROPPED`.
- **`siren_hardware_reason` (`sizeof == 4`):** `0` `SIREN_REASON_NONE`, `1` `SIREN_REASON_NPU_BUSY`, `2` `SIREN_REASON_NPU_FAILED`, `3` `SIREN_REASON_NOT_SUPPORTED`, `4` `SIREN_REASON_APP_REQUEST`.

### 8.3 Exported Functions (All 21)

1. `int32_t siren_abi_version(void);`
2. `const char *siren_status_name(siren_status status);`
3. `void siren_log_set(siren_log_fn fn, void *user);`
4. `void siren_options_init(siren_options *p, size_t struct_size);`
5. `void siren_speak_params_init(siren_speak_params *p, size_t struct_size);`
6. `siren_status siren_load(const siren_options *p, siren_engine **out);`
7. `void siren_unload(siren_engine *engine);`
8. `siren_status siren_verify_model(const char *model);`
9. `const char *siren_last_error(void);`
10. `siren_status siren_get_model_info(const siren_engine *engine, siren_model_info *out);`
11. `siren_status siren_speak(siren_engine *engine, const siren_speak_params *p, siren_result *out);`
12. `void siren_cancel(siren_engine *engine, int64_t job);`
13. `siren_status siren_yield(siren_engine *engine, int32_t timeout_ms);`
14. `siren_status siren_resume(siren_engine *engine);`
15. `void siren_hardware_listener_set(siren_engine *engine, siren_hardware_fn fn, void *user);`
16. `siren_route siren_active_route(const siren_engine *engine);` *(engine-only extra)*
17. `int32_t siren_is_hardware_yielded(const siren_engine *engine);` *(engine-only extra)*
18. `int32_t siren_supports_family(const char *family);` *(engine-only extra)*
19. `siren_status siren_voice_at(const siren_engine *engine, int32_t index, siren_voice *out);` *(engine-only extra)*
20. `siren_status siren_prepare(siren_engine *engine, siren_route route);` *(siren-only extra)*
21. `int64_t siren_memory_bytes(const siren_engine *engine, siren_route route);` *(siren-only extra; reports load-peak RAM in bytes for one copy on `route`, including shared NPU/GPU buffers; `AUTO` matches `siren_model_info.memory_bytes`)*

Callback typedefs: `typedef int32_t (*siren_audio_fn)(const siren_chunk *chunk, void *user);` (returns `1` to continue, `0` to stop cleanly with `stopped = 1`), `typedef void (*siren_hardware_fn)(const siren_hardware_event *event, void *user);`, and `typedef void (*siren_log_fn)(int32_t level, const char *line, void *user);`.

---

## 9. Step 8 Outside-Folder Diff Audit (Soprano)

**Base range:** `git diff --stat 4e69a76..a0d45c8` (46 files total: 6 inside `crates/siren-families/src/soprano/`, **40 outside**). Zero files were modified in `siren-engine/src/` outside `registry.rs`, zero files in `include/siren.h`, zero files in `crates/siren-abi/src/`, and zero changes to `crates/siren-core/src/family.rs` traits.

### 9.1 Core Step 8 Integration (`4e69a76..a0d45c8`) — 40 files outside `crates/siren-families/src/soprano/`

| File(s) | Classification | Notes |
|---|---|---|
| `crates/siren-core/src/tokenizer_bpe.rs` (+986), `crates/siren-core/src/lib.rs` (+1) | **Shared part** | Reusable GGUF BPE tokenizer for any future BPE-based family. |
| `crates/siren-cpu/src/dwconv_tm.rs` (+1337), `crates/siren-cpu/src/linear_f16_fast.rs` (+692), `crates/siren-cpu/src/streaming_istft.rs` (+866), `crates/siren-cpu/src/lib.rs` (+3) | **Shared part** | Reusable CPU kernels (time-major depthwise conv, fast FP16 linear, streaming overlap-add ISTFT). |
| `crates/siren-engine/src/registry.rs` (+2), `crates/siren-families/src/lib.rs` (+2) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Feature-gated family registration (`#[cfg(feature = "soprano")]`). |
| `crates/siren-abi/Cargo.toml` (+1/-1), `crates/siren-engine/Cargo.toml` (+1/-1), `crates/siren-families/Cargo.toml` (+2/-2) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Enable `soprano` by default and attach `dep:siren-cpu`. |
| `models/catalog.json` (+24), `models/soprano/siren.json` (+25) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Catalog entry and model manifest for Soprano 1.1 80M (32 kHz). |
| `crates/siren-engine/tests/suite.rs` (+373), `crates/siren-families/examples/soprano_run.rs` (+382), `crates/siren-families/tests/soprano_{family,lm,load,vocos}.rs` (+2209), `crates/siren-families/tests/voices.rs` (+82/-1) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Conformance suite (including 32 kHz + fallback continuity), example runner, unit/integration tests, and voice manifest test. |
| `tests/fixtures/soprano/*` (18 files: `fox_*`, `hello_*`, `manifest.json`, `tokenizer_cases.json`) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Deterministic CPU reference fixtures for Soprano LM, Vocos, and BPE tests. |
| `scripts/policy/hygiene.py` (+33), `scripts/policy/test_hygiene.py` (+81) | **Fix** | Narrow 11-key allowlist scoped strictly to `crates/siren-core/src/tokenizer_bpe.rs` for standard GGUF BPE metadata keys, plus unit tests (the temporary pinned catalog URL exception added here was removed in `e134066`). |

### 9.2 Follow-up Soprano Commits Outside `crates/siren-families/src/soprano/`

| Commit | Files outside `soprano/` | Classification | Notes |
|---|---|---|---|
| `a989616` | `crates/siren-engine/tests/suite.rs` (+57/-4), `crates/siren-families/examples/soprano_run.rs` (+2/-1), `crates/siren-families/tests/soprano_vocos.rs` (+276) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Regression tests for `zero_dc_nyquist = true` default eliminating the 16 kHz Nyquist tone at 32 kHz. |
| `c6685d5` | `docs/ARCHITECTURE.md` (+4) | **Fix** | Documents deliberate `zero_dc_nyquist = true` default and low-band invariance. |
| `c6685d5` | `crates/siren-families/tests/soprano_vocos.rs` (+19/-3), `tests/fixtures/soprano/manifest.json` (+3/-1) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Low-band invariance test and fixture manifest annotation. |
| `46d652a` | `android-models/.../GeneratedCatalog.kt` (+6/-2), `models/catalog.json` (+10/-4) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Initial catalog hosting update with secondary mirror address. |
| `46d652a` | `scripts/policy/hygiene.py` (+6/-2), `scripts/policy/test_hygiene.py` (+10) | **Fix** | Temporary allowlist update for secondary catalog URL (later reverted in `e134066`). |
| `e134066` | `android-models/.../GeneratedCatalog.kt` (-2), `models/catalog.json` (-2) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Restrict Soprano downloads solely to Siren's own release host. |
| `e134066` | `scripts/policy/hygiene.py` (-22), `scripts/policy/test_hygiene.py` (+2/-47) | **Fix** | Removed the temporary third-party catalog URL policy exception and its tests. |
| `78bd808` | `crates/siren-core/src/normalize/{mod.rs,unicode_norm.rs}`, `crates/siren-core/src/phonemes/english.rs`, `crates/siren-core/src/sentences.rs` | **Fix** | Cross-family rough-text hardening (Unicode normalization, sentence splitting) discovered during Soprano testing; zero trait/ABI changes. |
| `78bd808` | `crates/siren-abi/tests/capi.rs`, `crates/siren-core/tests/normalize.rs`, `crates/siren-engine/tests/rough_text.rs`, `crates/siren-families/tests/{phonon_family,soprano_family,soprano_lm}.rs` | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Rough-text regression tests across core, engine, C ABI, Phonon, and Soprano (`phonon/model.rs` also received a +10/-1 rough-text guard). |
| `3b3b5a1` | `crates/siren-core/src/sentences.rs` (+46/-4), `scripts/lib/word_check.py` (+117/-49) | **Fix** | Code-review fixes in shared sentence splitter and word-check tooling. |
| `3b3b5a1` | `crates/siren-engine/tests/rough_text.rs` (+2/-1), `crates/siren-families/tests/soprano_lm.rs` (+28/-2) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Accompanying regression tests. |
| `4850195` | `crates/siren-families/tests/soprano_lm.rs` (+2/-2) | **Registration / Feature / Catalog / Manifest / Test / Fixture** | Test update for `"Ms." -> "Mizz"` expansion inside `soprano/lm.rs`. |

**Step 8 conclusion:** Adding Soprano — a completely different architecture (discrete-token Qwen3 autoregressive LM + windowed Vocos decoder at 32 kHz with BPE tokenization) — required **zero redesign and zero breaking changes** to `siren-engine`, `include/siren.h`, or `siren_core::family` traits. Every outside-folder change was a reusable shared part (`tokenizer_bpe`, `dwconv_tm`, `linear_f16_fast`, `streaming_istft`), expected registration/catalog/test/fixture wiring, or a localized hygiene/text/doc fix.
