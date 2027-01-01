<!-- SPDX-License-Identifier: MIT -->

# Adding a Model Family

This guide is a self-contained recipe for adding a new compiled-in TTS model family to `siren` without changing `siren-engine` logic or the C ABI (`include/siren.h`, `crates/siren-abi/src/`). Soprano is used throughout as the concrete reference example (based on HEAD, including the Soprano integration `4e69a76..a0d45c8` and follow-up `teacher_diag.rs`).

A fresh family lives under `crates/siren-families/src/<name>/`, registers in a single line in `crates/siren-engine/src/registry.rs`, is gated behind a Cargo feature flag, and is verified by the shared conformance suite in `crates/siren-engine/src/suite.rs`.

---

## 1. Architecture & Hard Rules

Every new family must obey all repository policy rules enforced by `scripts/check.sh --policy-only` (see `AGENTS.md` and `scripts/policy/`):

- **Zero external Rust crates:** `Cargo.lock` may contain only workspace `crates/siren-*` packages (no `source =` entries), including tests and build scripts.
- **No `unsafe` in engine or families:** `#![forbid(unsafe_code)]` is enforced in both `crates/siren-engine/src/` and `crates/siren-families/src/`. Elsewhere under `crates/*/src/`, every `unsafe` block/fn/impl/trait/extern requires a `// SAFETY:` comment on the same line or within 3 preceding non-blank lines.
- **No C++ or CMake:** Only clean-room Hexagon DSP C code under `dsp/`, `include/siren.h`, and C ABI test fixtures are allowed. No C++ files, CMake files, `.patch` files, or prohibited third-party tensor/inference engines.
- **Family isolation:** Shared crates (`include/`, `crates/siren-core/src/`, `crates/siren-cpu/src/`, `crates/siren-engine/src/` except `registry.rs`, `crates/siren-hexagon/src/`, `crates/siren-vulkan/src/`, `crates/siren-abi/src/`, `android-core/`, `android-models/` except `GeneratedCatalog.kt`, `apps/`) must never name a model family.
- **No cross-family references:** Code under `crates/siren-families/src/<name>/` must never reference any other family by name.
- **No environment variable reads in library crates:** Outside `crates/siren-abi/src/bin/`, `build.rs`, and `#[cfg(test)]` (sole exception: `ADSP_LIBRARY_PATH` in `siren-hexagon`).
- **Allowed dynamic-library targets only:** `libvulkan.so`, `libcdsprpc.so`, `libsiren.so`, `libsiren-htp-v*.so` (in `siren-hexagon`), and `libvulkan.so.1` (in `siren-vulkan`, non-Android desktop Linux only). Never package `libcdsprpc.so` or `libvulkan.so`.
- **Single homes:** Source/toolchain/linter archives belong only in `third_party/pins.json`; model download URLs belong only in `models/catalog.json` (plus generated `GeneratedCatalog.kt`); shared shell helpers belong only in `scripts/lib/toolchain.sh`. Keep one root `dsp/` and one root `shaders/`.
- **Privacy:** Never log, panic with, or format spoken text, normalized text, phonemes, or token IDs — including inside `Debug` implementations and `SirenError` messages. Log only statuses, counts, lengths, durations, and timings.
- **No committed binaries or local paths:** `.so`, `.a`, `.dll`, `.dylib`, `.wav`, `.mp3`, `.pcm`, model weight files, and personal home paths are rejected by `scripts/policy/hygiene.py`.
- **Release ABI safety:** Keep `panic = "unwind"` in `[profile.release]` so `catch_unwind` catches panics at the C ABI boundary.

### Licence & Clean-Room Check (Do This First)

Before writing code or importing any data/weights:

1. Confirm the model weights, tokenizer, config, and any voice files use a **permissive licence** from the catalog allowlist in `scripts/policy/catalog.py`:
   `Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `CC-BY-4.0`, or `CC0-1.0`.
2. Do **not** use copyleft licences, research-only/restricted licences, proprietary SDKs/runtimes, or prohibited G2P/tagger data files (see `AGENTS.md` and `scripts/policy/hygiene.py` for the exact blocklist).
3. Update `LICENSES.md`, `NOTICE`, and `third_party/pins.json` **only** if you add third-party source code, data, or pinned dev tools. Pure-Rust clean-room family implementations that read standard model weights need no `pins.json` entry.

---

## 2. Reference Checklist: Every File Soprano Added

This table maps the files added for Soprano (`git diff --stat 4e69a76..a0d45c8`, plus follow-up `teacher_diag.rs`), distinguishing **family-private files**, **shared toolbox additions**, and **wiring**.

| Path | Category | Purpose |
|---|---|---|
| `crates/siren-families/src/soprano/mod.rs` | Family-private | Module exports and doc note on deliberate improvements (e.g. `zero_dc_nyquist = true`) |
| `crates/siren-families/src/soprano/family.rs` | Family-private | `Family`, `Model`, `Speech`, `Progress` payload, runner trait, CPU runner, split-retry, loop guard |
| `crates/siren-families/src/soprano/weights.rs` | Family-private | Package validation, model config parsing, tokenizer/backbone/decoder weight loaders |
| `crates/siren-families/src/soprano/lm.rs` | Family-private | Causal LM session, prompt framing, sampler, text normalization, chunking, step budget, loop detection |
| `crates/siren-families/src/soprano/vocos.rs` | Family-private | Windowed acoustic decoder and STFT-to-PCM synthesis |
| `crates/siren-families/src/soprano/pipeline.rs` | Family-private | High-level streaming and PCM16 helpers |
| `crates/siren-families/src/soprano/teacher_diag.rs` | Family-private (follow-up) | Optional teacher-forced diagnostic hooked into `siren_families::run_teacher_diag` |
| `crates/siren-families/examples/soprano_run.rs` | Family-private | Standalone dev example binary |
| `crates/siren-families/tests/soprano_load.rs` | Family-private | Package/weight loading & validation tests |
| `crates/siren-families/tests/soprano_lm.rs` | Family-private | LM/tokenizer parity tests |
| `crates/siren-families/tests/soprano_vocos.rs` | Family-private | Decoder/ISTFT parity tests |
| `crates/siren-families/tests/soprano_family.rs` | Family-private | `Family`/`Model`/`Speech`/`resume()` contract & mock runner tests |
| `tests/fixtures/soprano/*` | Family-private | Small deterministic `.f32`/`.i32`/`.json` reference fixtures + `manifest.json` SHA-256 index |
| `models/soprano/siren.json` | Manifest | Local/published package manifest (`format: 1`, files, voices) |
| `crates/siren-core/src/tokenizer_bpe.rs` | Shared toolbox | General byte-level BPE tokenizer added to `siren-core` (exported in `crates/siren-core/src/lib.rs`) |
| `crates/siren-cpu/src/dwconv_tm.rs` | Shared toolbox | General depthwise Conv1d kernel added to `siren-cpu` (exported in `crates/siren-cpu/src/lib.rs`) |
| `crates/siren-cpu/src/linear_f16_fast.rs` | Shared toolbox | General fast F16 linear kernel added to `siren-cpu` |
| `crates/siren-cpu/src/streaming_istft.rs` | Shared toolbox | General streaming inverse STFT added to `siren-cpu` |
| `scripts/policy/hygiene.py`, `scripts/policy/test_hygiene.py` | Policy (only if needed) | Narrow allowlist for standard BPE tokenizer metadata keys inside `crates/siren-core/src/tokenizer_bpe.rs` |
| `crates/siren-families/Cargo.toml` | Wiring | Feature `<name>` and `default` list |
| `crates/siren-families/src/lib.rs` | Wiring | `#[cfg(feature = "<name>")] pub mod <name>;` and `compiled_families()` entry (+ unit test assertion) |
| `crates/siren-engine/Cargo.toml` | Wiring | Feature `<name> = ["siren-families/<name>"]` and `default` list |
| `crates/siren-engine/src/registry.rs` | Wiring | One-line `families.push(...)` registration inside `builtin_families()` |
| `crates/siren-abi/Cargo.toml` | Wiring | Feature `<name> = ["siren-engine/<name>"]` and `default` list |
| `crates/siren-engine/tests/suite.rs` | Wiring / tests | `#[cfg(feature = "<name>")] mod <name>_suite` running `check_family_suite` / `run_family_suite` |
| `crates/siren-families/tests/voices.rs` | Wiring / tests | Manifest vs catalog consistency checks for shipped voices/files |
| `models/catalog.json` | Catalog | Pinned downloadable artifact metadata (only when shipping downloads) |
| `scripts/policy/registry.py` | Policy (permanent family) | Add family name to `FAMILY_NAMES` and `FAMILY_NAME_RE` |
| `scripts/check.sh` | CI matrix (permanent family) | Add `<name>` to `run_feature_matrix` loop |

**You do NOT need to touch:** `crates/siren-engine/src/engine.rs`, `routes.rs`, `worker.rs`, `suite.rs`, `include/siren.h`, `crates/siren-abi/src/*`, or `crates/siren-abi/siren.map`. `siren_supports_family` in `crates/siren-abi/src/lib.rs` delegates straight to `siren_engine::supports_family`.

---

## 3. Step-by-Step Implementation Recipe

### Step A: Reference Data & Deterministic Fixtures

For a **real neural model**, capture small CPU-only deterministic reference tensors under `tests/fixtures/<name>/`:

- Store raw little-endian `.f32` and `.i32` tensors plus small `.json` metadata (note: `.ignore` allows `tests/fixtures/<name>/manifest.json` and `tests/fixtures/**/*.f32` / `.i32` as search-hidden fixtures).
- Record exact model file names, byte sizes, SHA-256 digests, architecture settings, sampling/decoding settings, and per-case dimensions in `tests/fixtures/<name>/manifest.json`.
- For example, `tests/fixtures/soprano/manifest.json` records `schema_version: 1`, `model`/`decoder` SHA-256s, `special_tokens`, `settings` (including `sample_rate: 32000`, `reference_backend: "cpu-only"`, greedy decoding), and per-case expected counts (`n_prompt_tokens`, `n_gen_tokens`, `n_frames`, `n_samples`).
- Gate tests that require large local model weights cleanly with a `SKIP:` message when the model directory is absent, while keeping unit/contract tests runnable everywhere with mock runners or small synthetic fixtures.

For a **synthetic / made-up family** (e.g., deterministic waveform/tone generator):

- You do not need large external weights or fixture dumps. Generate a tiny deterministic payload file in a temp directory during tests (or keep a small text/JSON config file), compute its exact byte length and SHA-256 with `siren_core::sha256::sha256_hex`, and write a matching `siren.json`.

### Step B: Model Package Manifest (`models/<name>/siren.json`)

`siren_core::package::load_package(model_dir: &Path)` loads and validates `<model_dir>/siren.json`. Note that the package loader verifies file containment (no `..`, no absolute paths, no escaping symlinks, regular files only) and exact byte `size`; call `siren_core::package::verify_package(model_dir)` when you also want SHA-256 verification.

**Exact JSON schema enforced by `crates/siren-core/src/package.rs`:**

- `format`: integer, **must be `1`** (extra unknown JSON fields are ignored).
- `id`: non-empty string (unique model identifier).
- `family`: non-empty string matching `Family::id()`.
- `name`: non-empty human-readable model name.
- `license`: non-empty SPDX licence string.
- `languages`: non-empty JSON array of non-empty BCP-47 strings (e.g., `["en-US"]`).
- `default_voice`: non-empty string; must match an `id` in `voices`.
- `files`: JSON **object** mapping role name -> file entry object (each non-empty role key maps to `{ "path": "<safe-relative-posix-path>", "size": <u64>, "sha256": "<64-hex-chars>" }`). Uppercase or lowercase hex is accepted and normalized to lowercase by `load_package`, though lowercase is required in `models/catalog.json`. An empty `{}` object is accepted by `load_package`, though real models declare their weight/tokenizer/voice files.
- `voices`: non-empty JSON array of voice objects:
  - `id`: non-empty unique string.
  - `name`: non-empty display name.
  - `language`: non-empty language string.
  - `file`: **optional** string (or `null`/omitted) naming a role key that must exist in `files`.

Concrete example — `models/soprano/siren.json`:

```json
{
  "format": 1,
  "id": "soprano-1.1-80m",
  "family": "soprano",
  "name": "Soprano 1.1 80M",
  "languages": ["en-US"],
  "license": "Apache-2.0",
  "default_voice": "default",
  "published": true,
  "files": {
    "backbone": {
      "path": "Soprano-1.1-80M-Q8_0.gguf",
      "size": 84921216,
      "sha256": "749b45e4cfecdde096d15def0ad9311453dcaff2ad44685278281e1d0d48bb2a"
    },
    "decoder": {
      "path": "mmproj-Soprano-1.1-80M-F16.gguf",
      "size": 60821216,
      "sha256": "6ffe378cf5a89512bcd78d87f1b0bbcc95f76afdddaab44896bc11f144c08286"
    }
  },
  "voices": [
    { "id": "default", "name": "Default", "language": "en-US" }
  ]
}
```

### Step C: Shared Toolbox vs Family Module

Reuse existing shared modules before writing new code. Add to `siren-core` or `siren-cpu` **only** when a primitive is genuinely general or needed by a second family — keep model-specific architecture, weights, prompting, and decoding inside `crates/siren-families/src/<name>/`.

Already available in `siren-core` (`crates/siren-core/src/lib.rs`):

- `package`: `Package`, `PackageFile` (`path: String`, `resolved_path: PathBuf`, `size: u64`, `sha256: String`), `PackageVoice`, `load_package`, `verify_package`, `check_package_family`, `read_file_bounded(path: &Path, max_bytes: usize, label: &str) -> SirenResult<Vec<u8>>`
- `family`: traits & types listed in Step D
- `error`: `SirenError`, `SirenResult`, `SirenStatus` — constructors on `SirenError`: `invalid_use`, `out_of_memory`, `model_invalid`, `file_not_found`, `bad_file`, `hardware_failed`, `npu_busy`, `engine_busy`, `cancelled()`, `timeout`, `input`, `input_too_long`, `permission`, `internal`
- `cancel`: `CancelCheck`, `Canceller`
- `normalize`: shared text normalization helpers
- `sentences`: `split_sentences`, `TextSpan`
- `split`: `split_text_once`, `split_text`, `split_text_by`
- `rng`: `SplitMix64` (deterministic PRNG)
- `gguf` and `safetensors`: binary weight readers
- `json`: `JsonValue`, `parse_json_bytes`, `parse_json_file`
- `sha256`: `sha256_hex`, `sha256_file_hex`
- `wav`: `DEFAULT_SAMPLE_RATE`, `float_to_pcm16`, WAV read/write helpers
- `timing`: `is_enabled`, `record`, `record_op`, `record_timeline`, `record_span`
- `cpu_time`: `ProcessCpuTime`
- `phonemes`, `tokenizer_bpe`, `tokenizer_unigram`

Already available in `siren-cpu` (`crates/siren-cpu/src/lib.rs`):

- `CpuPool` (`pool`), `activations`, `conv`, `dwconv_tm`, `kernels`, `linear_f16_fast`, `lstm`, `ops`, `self_check`, `stft`, `streaming_istft`, `transformer`

### Step D: Implementing `Family`, `Model`, `Speech`, and `Progress`

#### Exact Core Types & Traits (`crates/siren-core/src/family.rs`)

```rust
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Route {
    Auto = 0,
    Npu = 1,
    Gpu = 2,
    Cpu = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Phone {
    pub has_cpu: bool,
    pub has_gpu: bool,
    pub has_npu: bool,
    pub npu_arch: i32,
}

#[derive(Debug, Clone)]
pub struct RouteContext {
    pub route: Route,
    pub threads: i32,
    pub dsp_lib_dir: Option<PathBuf>,
    pub pipeline_cache_dir: Option<PathBuf>,
    pub low_priority: bool,
    pub call_timeout: Duration,
    pub abort_signal: Arc<RouteAbortSignal>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Voice {
    pub id: String,
    pub name: String,
    pub language: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub family: String,
    pub license: String,
    pub sample_rate: i32,
    pub min_speed: f32,
    pub max_speed: f32,
    pub default_voice: String,
    pub voices: Vec<Voice>,
}
// Key helpers on ModelInfo:
//   pub fn from_package(package: &Package, sample_rate: i32, min_speed: f32, max_speed: f32) -> Self
//   pub fn find_voice(&self, id: &str) -> Option<&Voice>
//   pub fn is_fixed_speed(&self) -> bool
//   pub fn validate_speed(&self, speed: f32) -> SirenResult<()>
//     - rejects non-finite or <= 0.0 with SirenStatus::InvalidUse
//     - rejects outside [min_speed, max_speed] with SirenStatus::InvalidUse

#[derive(Clone, PartialEq, Eq)]
pub struct Sentence {
    pub text: String,
    pub text_start: usize,
    pub text_end: usize,
    pub segment: i32,
} // Debug intentionally omits `text`.

#[derive(Clone)]
pub struct Progress {
    pub family_id: String,
    pub sentence: Sentence,
    pub voice: Voice,
    pub speed: f32,
    pub samples_delivered: i64,
    pub state: Option<Arc<dyn Any + Send + Sync>>,
}
// Helper:
//   pub fn state_as<T: Any + Send + Sync>(&self) -> Option<&T>
// Debug intentionally omits spoken text.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepKind { More, Done }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Step {
    pub kind: StepKind,
    pub unknown_symbols: i32,
}
// Constructors: Step::more(unknown_symbols), Step::done(unknown_symbols)

pub trait AudioSink {
    fn emit(&mut self, samples: &[i16]);
}

pub trait Speech: Send + 'static {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step>;
    fn progress(&self) -> Progress;
}

pub trait Model: Send + 'static {
    fn info(&self) -> &ModelInfo;
    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>>;
    fn set_next_sentence(&mut self, _sentence: Option<&Sentence>, _voice: &Voice, _speed: f32) {}
    fn set_next_next_sentence(&mut self, _text: Option<&str>, _voice_id: &str, _speed: f32) {}
    fn clear_lookahead(&mut self) {}
    fn set_cancel_signal(&mut self, _canceller: Option<Arc<Canceller>>, _job: i64) {}
    fn set_pronunciation_rules(&mut self, _enabled: bool) {}
    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>>;
    fn speed_test_text(&self) -> &str { "The quick brown fox jumps." }
    fn on_yield(&mut self) -> SirenResult<()> { Ok(()) }
    fn on_yield_with_timeout(&mut self, _max_wait: Duration) -> SirenResult<()> { self.on_yield() }
    fn on_resume(&mut self) -> SirenResult<()> { Ok(()) }
    fn on_clear_yield_idle(&mut self) {}
    fn call_timeout(&self) -> Option<Duration> { None }
}

pub trait Family: Send + Sync + 'static {
    fn id(&self) -> &'static str;
    fn check(&self, package: &Package) -> SirenResult<()>;
    fn routes(&self, package: &Package, phone: &Phone) -> Vec<Route>;
    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>>;
}
```

`RouteAbortSignal` exposes `new() -> Arc<Self>`, `trigger(&self)`, `is_aborted(&self) -> bool`, `wait_timeout(&self, dur: Duration) -> bool`, and `wait(&self)`.

#### Behavioral Contracts to Get Right

- **Yield / resume semantics:** Once yielded (mid-speech or while idle), a yield stays in effect until `on_resume()` is called (or the engine unloads); `cancel()` only cancels the waiting or active `speak()`. `on_yield()` and `on_yield_with_timeout()` return `SirenResult<()>` so the engine never reports hardware free when a release has not completed. Backends that latch an internal yielded flag must reject `on_speak_start()` while yielded, clear the flag on `on_resume()`, and also clear it without acquiring hardware in `on_clear_yield_idle()` when a speak exits after `resume()` raced with `cancel()`.
- **Bounded `Speech::next` steps:** Aim for `< 0.8 s` per step (ideally `<= 0.5 s` on your first-choice route) so cancel and yield stay under `1 s`. Check `abort_signal.is_aborted()` inside long loops and return `Err(SirenError::cancelled())`.
- **Empty / unpronounceable text:** If a sentence produces no speakable units, return `Ok(Step::done(unknown_symbols))` without calling `sink.emit`. The engine returns `SirenStatus::Input` when total emitted samples across a request is `0`.
- **Determinism:** For the same `(text, voice, speed)`, output PCM must be deterministic (the conformance suite compares repeat runs and yield/resume runs for exact PCM equality).
- **Split-retry & step/frame limits (autoregressive families):** Enforce a finite upper bound on frames/steps per chunk (and loop detection if applicable). Before **any** audio is emitted for the current chunk, you may split the chunk with `siren_core::split::split_text_once` and retry. **Once any sample for that chunk has been emitted via `sink.emit`, never retry-split** (which would repeat spoken words) — truncate cleanly and advance or finish.
- **Route order:** `routes()` returns **concrete** routes (`Route::Npu`, `Route::Gpu`, `Route::Cpu` — never `Route::Auto`) ordered best-first, filtered by `phone.has_npu`, `phone.has_gpu`, and `phone.has_cpu`. `open()` returns `Err(SirenError::hardware_failed(...))` for unsupported routes.
- **Any positive sample rate:** Report the model's native sample rate in `ModelInfo::sample_rate` (e.g., Soprano uses `32_000` Hz). Never assume `24_000` Hz.
- **Speed validation:** Use `ModelInfo::validate_speed(speed)` in both `start()` and `resume()`. Fixed-speed models pass `min_speed == max_speed` (e.g., `1.0, 1.0`).
- **Strict `resume()` validation:** Always reject:
  - `progress.family_id != self.info.family` -> `InvalidUse`
  - invalid/out-of-range `progress.speed` -> `validate_speed`
  - unknown `progress.voice.id` -> `InvalidUse`
  - `progress.samples_delivered < 0` -> `InvalidUse`
  - `progress.state` is `None` and `progress.samples_delivered > 0` -> `InvalidUse` (never restart from sample 0!)
  - `progress.state` is `Some(...)` with wrong concrete type -> `InvalidUse`
  - inconsistent internal payload counters (e.g., `payload.samples_delivered != progress.samples_delivered` or out-of-bounds indices) -> `InvalidUse`
  - Continue from the exact saved boundary with no lost or repeated audio.
- **Privacy in `Debug`:** Implement `fmt::Debug` manually on your progress payload and chunk structs so they print only lengths/counts/indices, never spoken text or tokens.

#### Minimal Compilable Skeleton (`crates/siren-families/src/<name>/mod.rs`)

Replace `demo` with your family name (lowercase ASCII slug). This skeleton needs only `siren-core`:

```rust
// SPDX-License-Identifier: MIT

use std::fmt;
use std::sync::Arc;

use siren_core::family::{
    AudioSink, Family, Model, ModelInfo, Phone, Progress, Route, RouteAbortSignal, RouteContext,
    Sentence, Speech, Step, Voice,
};
use siren_core::package::Package;
use siren_core::{SirenError, SirenResult};

const FAMILY_ID: &str = "demo";
const SAMPLE_RATE: i32 = 16_000;
const MIN_SPEED: f32 = 0.5;
const MAX_SPEED: f32 = 2.0;

pub fn family() -> Arc<dyn Family> {
    Arc::new(DemoFamily)
}

pub struct DemoFamily;

impl Family for DemoFamily {
    fn id(&self) -> &'static str {
        FAMILY_ID
    }

    fn check(&self, package: &Package) -> SirenResult<()> {
        if package.family != FAMILY_ID {
            return Err(SirenError::model_invalid(format!(
                "{FAMILY_ID}: unexpected package family '{}'",
                package.family
            )));
        }
        // Validate required file roles with `package.find_file("weights")` -> `PackageFile { path, resolved_path, size, sha256 }`,
        // and read bounded payloads with `siren_core::package::read_file_bounded(&entry.resolved_path, max_bytes, label)?`.
        // Return `SirenError::model_invalid(...)` / `SirenError::bad_file(...)` if a required file is missing or malformed.
        Ok(())
    }

    fn routes(&self, _package: &Package, phone: &Phone) -> Vec<Route> {
        let mut out = Vec::new();
        if phone.has_cpu {
            out.push(Route::Cpu);
        }
        out
    }

    fn open(&self, package: &Package, ctx: &RouteContext) -> SirenResult<Box<dyn Model>> {
        if ctx.route != Route::Cpu {
            return Err(SirenError::hardware_failed(format!(
                "{FAMILY_ID}: route '{}' is not supported",
                ctx.route
            )));
        }
        self.check(package)?;
        if ctx.abort_signal.is_aborted() {
            return Err(SirenError::cancelled());
        }
        let info = ModelInfo::from_package(package, SAMPLE_RATE, MIN_SPEED, MAX_SPEED);
        Ok(Box::new(DemoModel {
            info,
            abort_signal: Arc::clone(&ctx.abort_signal),
        }))
    }
}

struct DemoModel {
    info: ModelInfo,
    abort_signal: Arc<RouteAbortSignal>,
}

impl DemoModel {
    fn validate(&self, voice: &Voice, speed: f32) -> SirenResult<()> {
        self.info.validate_speed(speed)?;
        if self.info.find_voice(&voice.id).is_none() {
            return Err(SirenError::invalid_use(format!(
                "{FAMILY_ID}: unknown voice '{}'",
                voice.id
            )));
        }
        Ok(())
    }
}

fn count_speakable_words(text: &str) -> (usize, i32) {
    let mut words = 0usize;
    let mut unknown = 0i32;
    for tok in text.split_whitespace() {
        if tok.chars().any(char::is_alphanumeric) {
            words += 1;
        } else {
            unknown = unknown.saturating_add(1);
        }
    }
    (words, unknown)
}

#[derive(Clone)]
struct DemoState {
    next_word: usize,
    total_words: usize,
    unknown_pending: i32,
    samples_delivered: i64,
}

impl fmt::Debug for DemoState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DemoState")
            .field("next_word", &self.next_word)
            .field("total_words", &self.total_words)
            .field("unknown_pending", &self.unknown_pending)
            .field("samples_delivered", &self.samples_delivered)
            .finish()
    }
}

impl Model for DemoModel {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn start(
        &mut self,
        sentence: &Sentence,
        voice: &Voice,
        speed: f32,
    ) -> SirenResult<Box<dyn Speech>> {
        self.validate(voice, speed)?;
        let (total_words, unknown_pending) = count_speakable_words(&sentence.text);
        Ok(Box::new(DemoSpeech {
            sentence: sentence.clone(),
            voice: voice.clone(),
            speed,
            state: DemoState {
                next_word: 0,
                total_words,
                unknown_pending,
                samples_delivered: 0,
            },
            abort_signal: Arc::clone(&self.abort_signal),
        }))
    }

    fn resume(&mut self, progress: &Progress) -> SirenResult<Box<dyn Speech>> {
        if progress.family_id != FAMILY_ID {
            return Err(SirenError::invalid_use(format!(
                "{FAMILY_ID}: cannot resume progress from family '{}'",
                progress.family_id
            )));
        }
        self.validate(&progress.voice, progress.speed)?;
        if progress.samples_delivered < 0 {
            return Err(SirenError::invalid_use(format!(
                "{FAMILY_ID}: negative samples_delivered ({})",
                progress.samples_delivered
            )));
        }
        let state = match progress.state_as::<DemoState>() {
            Some(s) => {
                if s.samples_delivered != progress.samples_delivered
                    || s.next_word > s.total_words
                {
                    return Err(SirenError::invalid_use(format!(
                        "{FAMILY_ID}: inconsistent progress payload"
                    )));
                }
                s.clone()
            }
            None => {
                if progress.state.is_some() {
                    return Err(SirenError::invalid_use(format!(
                        "{FAMILY_ID}: mismatched progress payload type"
                    )));
                }
                if progress.samples_delivered > 0 {
                    return Err(SirenError::invalid_use(format!(
                        "{FAMILY_ID}: missing progress payload for mid-sentence resume"
                    )));
                }
                let (total_words, unknown_pending) = count_speakable_words(&progress.sentence.text);
                DemoState {
                    next_word: 0,
                    total_words,
                    unknown_pending,
                    samples_delivered: 0,
                }
            }
        };
        Ok(Box::new(DemoSpeech {
            sentence: progress.sentence.clone(),
            voice: progress.voice.clone(),
            speed: progress.speed,
            state,
            abort_signal: Arc::clone(&self.abort_signal),
        }))
    }
}

struct DemoSpeech {
    sentence: Sentence,
    voice: Voice,
    speed: f32,
    state: DemoState,
    abort_signal: Arc<RouteAbortSignal>,
}

impl Speech for DemoSpeech {
    fn next(&mut self, sink: &mut dyn AudioSink) -> SirenResult<Step> {
        if self.abort_signal.is_aborted() {
            return Err(SirenError::cancelled());
        }
        if self.state.next_word >= self.state.total_words {
            let unk = std::mem::take(&mut self.state.unknown_pending);
            return Ok(Step::done(unk));
        }

        // Produce one bounded, deterministic chunk per step (never assume 24 kHz).
        let n_samples = ((800.0_f32 / self.speed).round() as usize).max(160);
        let voice_shift = i32::from(self.voice.id.bytes().fold(0u8, u8::wrapping_add));
        let word_idx = self.state.next_word as i32;
        let samples: Vec<i16> = (0..n_samples)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE as f32;
                let freq = 220.0 + (word_idx % 5) as f32 * 55.0 + (voice_shift % 7) as f32 * 20.0;
                ((t * freq * std::f32::consts::TAU).sin() * 8_000.0) as i16
            })
            .collect();

        sink.emit(&samples);
        self.state.samples_delivered = self
            .state
            .samples_delivered
            .saturating_add(i64::try_from(samples.len()).unwrap_or(i64::MAX));
        self.state.next_word += 1;

        if self.state.next_word >= self.state.total_words {
            let unk = std::mem::take(&mut self.state.unknown_pending);
            Ok(Step::done(unk))
        } else {
            Ok(Step::more(0))
        }
    }

    fn progress(&self) -> Progress {
        Progress {
            family_id: FAMILY_ID.to_string(),
            sentence: self.sentence.clone(),
            voice: self.voice.clone(),
            speed: self.speed,
            samples_delivered: self.state.samples_delivered,
            state: Some(Arc::new(self.state.clone())),
        }
    }
}
```

### Step E: Wiring Feature Flags & Registration (Exact Files)

Replace `<name>` with your family's lowercase identifier (matching `Family::id()`):

1. **`crates/siren-families/Cargo.toml`:**
   - Add `"<name>"` to `default = [...]`.
   - Add `<name> = []` if the family uses only `siren-core`, or `<name> = ["dep:siren-cpu"]` (plus `dep:siren-vulkan` / `dep:siren-hexagon` only if needed).
2. **`crates/siren-families/src/lib.rs`:**
   - Add:
     ```rust
     #[cfg(feature = "<name>")]
     pub mod <name>;
     ```
   - Add inside `compiled_families()`:
     ```rust
     #[cfg(feature = "<name>")]
     "<name>",
     ```
   - Add inside `tests::compiled_families_matches_enabled_features()`:
     ```rust
     assert_eq!(families.contains(&"<name>"), cfg!(feature = "<name>"));
     ```
   - *(Optional — only if your family adds a `teacher_diag.rs` cross-ISA verifier like Soprano/Phonon):* add `feature = "<name>"` to the `#[cfg(any(...))] pub(crate) mod teacher_trace;` gate at the top of `crates/siren-families/src/lib.rs`, and add a `"<name>" => <name>::teacher_diag::run_teacher_diag(opts)` arm inside `run_teacher_diag(...)`.
3. **`crates/siren-engine/Cargo.toml`:**
   - Add `"<name>"` to `default = [...]`.
   - Add `<name> = ["siren-families/<name>"]`.
4. **`crates/siren-engine/src/registry.rs`:**
   - Add inside `builtin_families()` (the single permitted family-referencing file in `siren-engine`):
     ```rust
     #[cfg(feature = "<name>")]
     families.push(siren_families::<name>::family());
     ```
5. **`crates/siren-abi/Cargo.toml`:**
   - Add `"<name>"` to `default = [...]`.
   - Add `<name> = ["siren-engine/<name>"]` (note: `siren-engine/<name>` already enables `siren-families/<name>`, so `siren-abi` forwards only to `siren-engine`).
6. **`scripts/policy/registry.py`** (for permanent shipped families):
   - Add `"<name>"` to `FAMILY_NAMES` and `FAMILY_NAME_RE` so `family-isolation` and `no-cross-family-deps` police the new family name across the repository.
   - `scripts/policy/test_registry.py` only needs updating if you want new unit tests covering the added name (its existing tests use the already-registered names).
   - For a temporary/throwaway test family, updating `FAMILY_NAMES` is optional unless you want isolation checks enforced for that name.
7. **`scripts/check.sh`** (for permanent shipped families):
   - Add `<name>` to the `for fam in kokoro phonon soprano; do` loop inside `run_feature_matrix()`.

Do **not** modify `crates/siren-abi/src/*`, `include/siren.h`, or `crates/siren-engine/src/{engine,routes,worker,suite}.rs`.

### Step F: Model Catalog (`models/catalog.json` & Android Catalog)

Skip this step for local, synthetic, or unit-test-only families that are not published for download.

When publishing a real downloadable model:

1. Add an entry to `models/catalog.json` (`"format": 1`, `"models": [...]`) with:
   - `id`, `family`, `name`, `languages`, `license` (must be in the permissive allowlist from Section 1), `default_voice`, `published` (boolean), and `"manifest": "models/<name>/siren.json"`.
   - `files`: object keyed by role, where each file has `path` (safe relative POSIX path, never `siren.json` or `*.part`), `size` (positive integer), `sha256` (**64 lowercase hex characters**), optional per-file `license`, `source`, and `url` (optional additional `urls` list).
   - Every published file requires at least one pinned `https://` URL (no credentials, default port 443, non-loopback host, no floating branch/tag refs like `main`/`master`/`head`, and a 40-char commit SHA for Hugging Face / GitHub raw/media URLs).
   - `id`, `family`, `license`, `published`, `default_voice`, and every file's `path`/`size`/`sha256` must match `models/<name>/siren.json`.
2. Regenerate the Kotlin catalog (required whenever `android-models/` exists, enforced by `scripts/policy/catalog.py`):
   ```sh
   python3 scripts/gen-catalog.py
   ```
   (Verify with `python3 scripts/gen-catalog.py --check` or `scripts/check.sh --policy-only`.)
3. Add manifest/catalog consistency assertions in `crates/siren-families/tests/voices.rs` for the new model's voices and file roles.

### Step G: Testing & Conformance Suite (`scripts/test.sh suite`)

`crates/siren-engine/src/suite.rs` (exported whenever `test` or `feature = "test-family"` is active — already enabled by `siren-engine`'s self `[dev-dependencies]`) provides the shared family conformance suite.

**Exact public API (`crates/siren-engine/src/suite.rs`):**

```rust
pub type ReferenceAudioFn = Arc<dyn Fn(&str, Option<&str>, f32) -> Vec<i16> + Send + Sync>;

#[derive(Clone)]
pub struct FamilySuiteSpec {
    pub family_id: &'static str,
    pub model_dir: PathBuf,
    pub route: Route,
    pub phone: Option<Phone>,
    pub reference_audio: Option<ReferenceAudioFn>,
    pub fallback_model_dir: Option<PathBuf>,
    pub non_default_voice: Option<String>,
    pub long_text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuiteFailure {
    pub check: &'static str,
    pub detail: String,
}

#[macro_export]
macro_rules! siren_family_suite {
    ($test_name:ident, $spec_fn:path) => { ... };
}

pub fn run_family_suite(spec: &FamilySuiteSpec);
pub fn check_family_suite(spec: &FamilySuiteSpec) -> Result<(), SuiteFailure>;
```

`check_family_suite` runs all 7 checks and shuts the engine down cleanly:

1. `registered_and_load`: verifies `supports_family`, `Engine::load`, `sample_rate > 0`, non-empty `voices`, valid speed bounds, and `default_voice` lookup.
2. `streaming_order_and_text_ranges`: speaks `"Hello world! Second café sentence? Done."`, verifies chunk `sample_rate`, UTF-8 byte ranges, monotonic segments, `segment_end`, non-empty audio for every sentence, `res.text_done == text.len()`, optional `reference_audio` match, and repeat-run PCM equality.
3. `voices_and_errors`: verifies unknown voice -> `InvalidUse`, invalid speeds (`0.0`, `-1.0`, `NaN`) -> `InvalidUse`, out-of-range speeds -> `InvalidUse`, job `0` -> `InvalidUse`, empty/whitespace text -> `Input` with 0 callbacks, and optional `non_default_voice`.
4. `cancel_from_callback_and_wrong_job`: returning `0` from chunk 0 stops cleanly (`Ok` with `stopped == true`) with a valid prefix of full PCM; cancelling a different job ID does not abort the active job.
5. `yield_and_resume_no_word_lost_or_repeated`: idle yield/resume and mid-speech yield/resume both produce PCM identical to an uninterrupted run.
6. `route_fallback_continuity` (when `fallback_model_dir` is `Some`): loads with `Route::Auto`, verifies `fallbacks >= 1`, and asserts fallback PCM equals healthy PCM.
7. `long_and_rough_text`: runs `long_text` (or built-in 64-word default) and `"Hello 😀 world @#!"`, verifying `Ok`, non-empty PCM, and `res.text_done == text.len()`.

**Minimal integration test** (add as `#[cfg(feature = "<name>")] mod <name>_suite` inside `crates/siren-engine/tests/suite.rs` — gating by feature keeps single-family and `--no-default-features` builds green):

```rust
#[cfg(feature = "demo")]
mod demo_suite {
    use std::fs;
    use std::path::PathBuf;

    use siren_core::family::{Phone, Route};
    use siren_core::sha256::sha256_hex;
    use siren_engine::suite::FamilySuiteSpec;

    struct DemoFixture {
        spec: FamilySuiteSpec,
        dir: PathBuf,
    }

    impl AsRef<FamilySuiteSpec> for DemoFixture {
        fn as_ref(&self) -> &FamilySuiteSpec {
            &self.spec
        }
    }

    impl Drop for DemoFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn demo_suite_spec() -> DemoFixture {
        let dir = std::env::temp_dir().join(format!("siren-demo-suite-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp model dir");

        let payload = b"demo-v1";
        fs::write(dir.join("weights.bin"), payload).expect("write dummy weights");
        let sha = sha256_hex(payload);
        let manifest = format!(
            r#"{{
  "format": 1,
  "id": "demo-v1",
  "family": "demo",
  "name": "Demo Model",
  "license": "MIT",
  "languages": ["en-US"],
  "default_voice": "v1",
  "files": {{
    "weights": {{ "path": "weights.bin", "size": {}, "sha256": "{sha}" }}
  }},
  "voices": [
    {{ "id": "v1", "name": "Voice One", "language": "en-US" }},
    {{ "id": "v2", "name": "Voice Two", "language": "en-US" }}
  ]
}}"#,
            payload.len()
        );
        fs::write(dir.join("siren.json"), manifest).expect("write siren.json");

        let spec = FamilySuiteSpec {
            family_id: "demo",
            model_dir: dir.clone(),
            route: Route::Cpu,
            phone: Some(Phone {
                has_cpu: true,
                has_gpu: false,
                has_npu: false,
                npu_arch: 0,
            }),
            reference_audio: None,
            fallback_model_dir: None,
            non_default_voice: Some("v2".to_string()),
            long_text: None,
        };
        DemoFixture { spec, dir }
    }

    siren_engine::siren_family_suite!(suite_demo, demo_suite_spec);
}
```

### Step H: Verification Checklist

Run these checks for **every** new family (synthetic or real):

```sh
# 1. Policy checks (zero violations, including isolation and Cargo.lock hygiene)
scripts/check.sh --policy-only

# 2. Format and strict lint across the workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings

# 3. Single-family & zero-family feature isolation builds
cargo clippy --locked -p siren-families -p siren-engine -p siren-abi --all-targets --no-default-features -- -D warnings
cargo clippy --locked -p siren-families -p siren-engine -p siren-abi --all-targets --no-default-features --features <name> -- -D warnings

# 4. Shared conformance suite (all enabled families) and single-family run
scripts/test.sh suite
cargo test --locked -p siren-engine --no-default-features --features <name> --test suite

# 5. Family unit tests & voice manifest/catalog check (when a manifest/catalog entry exists)
scripts/test.sh <name>
scripts/test.sh voices
```

**Additional checks for real shipped models:**

- **Full PC suite:** `scripts/check.sh` (includes ruff, ShellCheck, DSP host tests, fmt, clippy, feature matrix, debug + release tests, and Android JVM tests — Gradle commands always use `--no-daemon`).
- **Audio health & reference checks:** Run `python3 scripts/lib/sound_check.py --tier tier1` (teacher-forced spectral parity) and `--tier tier2` (perceptual loudness, clipping, noise floor, click, silence, speaking rate).
- **Intelligibility & rough text:** Run `scripts/word-check.sh` on the 2,000-word prose corpus (update its `--<name>-dir` / `--models` support only if adding a permanent shipped model) and test plain-text normalization (e.g., `"$5 on 3 May."`), punctuation, emoji, and long paragraphs.
- **On-device benchmark:** Verify first-audio latency, real-time factor, memory, and playback gaps on target hardware using `scripts/phone.sh`.
