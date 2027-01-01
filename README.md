# siren

Pure-Rust, zero-dependency, modular on-device text-to-speech engine targeting desktop PCs and Android (`arm64-v8a`), with no `ggml`, no `llama.cpp`, and no external crates.

## Workspace layout

| Crate / Directory | Role |
|---|---|
| `crates/siren-core` | Safe core types, tensor containers, safetensors/binary loading, math primitives |
| `crates/siren-cpu` | CPU backend kernels (plain reference + SIMD fast paths) |
| `crates/siren-engine` | Family-agnostic engine lifecycle, scheduling, and package validation (`#![forbid(unsafe_code)]`) |
| `crates/siren-families` | Compiled-in TTS model families (`#![forbid(unsafe_code)]`, feature-gated, isolated per family) |
| `crates/siren-vulkan` | Optional Vulkan GPU backend (loads device `libvulkan.so` dynamically; never packaged) |
| `crates/siren-hexagon` | Optional Hexagon NPU host backend (loads device `libcdsprpc.so` dynamically; never packaged) |
| `crates/siren-abi` | Public C ABI (`include/siren.h`) and CLI binary |
| `include/siren.h` | Public C ABI header |
| `dsp/` | Zero-SDK clean-room Hexagon v75 FastRPC DSP library (`libsiren-htp-v75.so`) |
| `android-core/` | Permission-free, zero-dependency Android library AAR (`dev.azaeldrm.siren`) |
| `android-models/` | Optional catalog and verified HTTPS downloader AAR (package `dev.azaeldrm.siren`, Android namespace `dev.azaeldrm.siren.models`) |
| `third_party/pins.json` | Pinned external toolchain and data-only sources |
| `scripts/` | Build, test, AAR packaging, and repository policy checks |

## Android app developers

Siren ships two zero-runtime-dependency Android AARs targeting `arm64-v8a` on Android 12+ (`minSdk 31`):

- **`siren-android-<version>.aar` (`android-core/`):** offline TTS engine (`libsiren.so` + optional Hexagon v75 DSP asset). Declares **no permissions** and `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`.
- **`siren-android-models-<version>.aar` (`android-models/`, optional):** catalog and verified HTTPS downloader. Declares `INTERNET` and `ACCESS_NETWORK_STATE`, keeping `android-core` offline for apps that supply their own model folders.

### Load and speak

`Siren.load` and `Siren.speak` block and must be called on a background thread (calling either on the Android main thread throws `SirenException` with `ErrorKind.INVALID_USE`). `cancel`, `yieldHardware`, `resumeHardware`, `isHardwareYielded`, `hardwareListener`, `route`, and `close` are safe to call from any thread.

```kotlin
import dev.azaeldrm.siren.*
import java.io.File

// Optional: route engine logs (never contains spoken text or phonemes).
Siren.setLogger { level, message -> /* LogLevel.INFO or LogLevel.WARN */ }

// Check route availability on this device before loading.
val npuAvailable = Siren.isSupported(context, Route.NPU)

// Run on a background thread (never the main thread).
val options = SirenOptions(
  route = Route.AUTO, // NPU -> GPU -> CPU; temporary busy fallback does not change Siren.route, only NPU_DROPPED does
  threads = 0,        // 0 lets the engine pick
  lowPriority = true,
  npuWaitMs = 1000,   // ms to wait for a busy NPU before falling back
  skipRoutes = emptySet(), // routes AUTO must never probe, load, or use (ignored for fixed routes)
  wakeLock = true,    // holds PARTIAL_WAKE_LOCK during speak() if app declares WAKE_LOCK
)

Siren.load(context, modelDir, options).use { siren ->
  // Rough RAM footprint in bytes while loaded (0 if unknown).
  val ramBytes = siren.model.memoryBytes
  siren.hardwareListener = HardwareListener { event ->
    // Ordered HardwareEvent: YIELDED, RESUMED, WAITING, FELL_BACK, RETURNED, NPU_DROPPED
  }
  val job = nextJob()
  val result = siren.speak(
    text = text,
    options = SpeakOptions(
      voice = siren.model.defaultVoice,
      speed = 1.0f, // within siren.model.minSpeed..siren.model.maxSpeed
      job = job,
    ),
  ) { chunk ->
    // chunk.samples: mono 16-bit PCM at chunk.sampleRate Hz
    // chunk.textStart..chunk.textEnd: Kotlin String (UTF-16) indices of the current sentence
    player.writePcm(chunk.samples, chunk.sampleRate)
    true // return false to stop cleanly (result.stopped == true); cancel() throws ErrorKind.CANCELLED
  }
  // result.firstOutputMs, result.totalMs, result.fellBack, result.fallbackReason, result.hardwareWaitMs, result.stopped
}
```

To pause hardware accelerators while another task runs (for example, switching to on-device speech recognition), call `siren.yieldHardware()` (inspect state with `siren.isHardwareYielded`) and later `siren.resumeHardware()`. For per-job route overrides (such as `SpeakOptions(route = Route.GPU)`), call `siren.prepare(Route.GPU)` beforehand to avoid first-use load cost, and inspect per-route load-peak RAM estimates (including shared NPU/GPU buffers) with `siren.memoryBytes(route)` (and `siren.model.memoryBytes` for the load route). Calling `siren.close()` during active speech cancels synthesis, drains native calls, and frees the engine safely. Errors throw `SirenException(kind: ErrorKind, retryable: Boolean, detail: String, cause: Throwable?)`.

### Staying awake with the screen off

Android suspends the CPU shortly after the screen turns off, which stalls synthesis and causes audio gaps.

1. **Declare `WAKE_LOCK` in your app's `AndroidManifest.xml`:**
   ```xml
   <uses-permission android:name="android.permission.WAKE_LOCK" />
   ```
   When `SirenOptions.wakeLock` is `true` (the default) and your app declares `WAKE_LOCK`, `Siren.speak()` holds a bounded `PowerManager.PARTIAL_WAKE_LOCK` (`siren:speak`) while synthesizing and releases it on completion, cancellation, error, `yieldHardware()`, and `close()`. Because `android-core` declares no permissions itself, if your app omits `WAKE_LOCK`, Siren logs a single warning (without any spoken text) and continues without a lock. Pass `SirenOptions(wakeLock = false)` to disable wake-lock handling completely.
2. **Run a `mediaPlayback` foreground service for long screen-off listening:**
   A wake lock alone does not exempt a background process from Android 12+ background execution limits. Any player or audiobook app that speaks with the screen off must run synthesis and playback inside its own foreground service declared with `android:foregroundServiceType="mediaPlayback"` (and the `FOREGROUND_SERVICE` + `FOREGROUND_SERVICE_MEDIA_PLAYBACK` permissions in the host app manifest).

### Downloading models (`android-models`)

Add `siren-android-models-<version>.aar` alongside `siren-android-<version>.aar` to fetch, resume, SHA-256-verify, and atomically install models into private storage without adding network permissions to `android-core`:

```kotlin
import dev.azaeldrm.siren.*

SirenModels(context).use { models ->
  // Built-in published models whose family is compiled into this build:
  val entry = models.catalog.first()

  if (models.state(entry.id) != ModelState.Ready) {
    // Waits for unmetered Wi-Fi by default; pass mobileData = true to allow cellular.
    models.download(entry.id, mobileData = false) { state ->
      when (state) {
        is ModelState.Downloading -> updateProgress(state.percent)
        ModelState.Verifying -> showVerifying()
        ModelState.Ready -> onModelReady(models.folder(entry.id)!!)
        is ModelState.Failed -> showError(state.error, state.message)
        else -> Unit
      }
    }
  }

  // Later, pass the verified folder directly to Siren.load:
  val modelDir = models.folder(entry.id) ?: return@use
  Siren.load(context, modelDir).use { siren -> /* ... */ }
}
```

- Downloads are **Wi-Fi only by default**, **HTTPS-only** with pinned addresses, and send a neutral `User-Agent`.
- Call `models.pause(id)` to stop a transfer while keeping partial files for HTTP `Range` resume; call `models.delete(id)` to remove installed and partial files.
- Updates stage into a new revision folder and switch atomically only after every file passes SHA-256 verification, so an interrupted update never breaks an installed model.
- **Single multi-language download:** `kokoro-82m` bundles every language supported by Siren in one package (storing the shared model weights once), so one loaded `Siren` instance speaks all bundled languages and voices without reloading.
- Use `models.add(entryJson)` to register app-hosted models under the same validation rules.

## Build and verify commands

```sh
# Run all PC checks: policy self-tests, policy check, DSP host rt.c test, fmt, clippy, workspace & Android JVM tests
scripts/check.sh

# Run Rust workspace tests (optionally filtered by test name)
scripts/test.sh [filter]

# Build Android arm64-v8a native library (requires Android NDK 27.1.12297006)
scripts/build-android.sh

# Build and ELF-verify the zero-SDK Hexagon v75 DSP library (libsiren-htp-v75.so)
SIREN_HEXAGON_LLVM=/path/to/llvm-hmx/build scripts/build-hexagon.sh

# Build and verify both Android release AARs (android-core + android-models)
SIREN_HEXAGON_LLVM=/path/to/llvm-hmx/build scripts/build-aar.sh
scripts/verify-aar.sh --self-test
```

Set `ANDROID_NDK` (or `ANDROID_HOME`) if the Android SDK/NDK is not in `$HOME/Android/Sdk`.

## Licence

MIT — see [LICENSE](LICENSE), [NOTICE](NOTICE), and [LICENSES.md](LICENSES.md).
