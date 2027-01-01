# Bench App Designer Handoff Notes

This document describes the state, action, playback, and privacy contract for designing the real UI screens of `apps/bench`.

## 1. Architecture Boundary

- **Replaceable harness:** `ui/BenchActivity.kt` is a temporary, unstyled screen using only bare Android system default widgets. Replace it with the real design.
- **Reusable core (keep as-is):**
  - `state/BenchState.kt` — immutable `BenchUiState` and nested data models.
  - `state/BenchPresenter.kt` — thread-safe controller pushing `BenchUiState` snapshots via `addListener` / `removeListener`.
  - `state/BenchContracts.kt` — engine, catalog, telemetry, clock, and speech-controller interfaces.
  - `state/SirenAdapters.kt` — production wrappers around `Siren`, `SirenModels`, `/proc/self/status`, battery, thermal, and screen state.
  - `service/BenchSpeechService.kt` — `mediaPlayback` foreground service owning playback, hardware yielding, silent two-minute loops, and JSONL output.
  - `service/BenchLoopRunner.kt` — pure-Kotlin single-speak and loop execution runner.
- **Zero family names:** Never hardcode model family names anywhere under `apps/` (code, strings, tests, or docs). Every family-dependent capability comes dynamically from `ModelInfo`.

## 2. State Contract (`BenchUiState`)

| Field | Type | UI Purpose |
|---|---|---|
| `models` | `List<BenchModelItem>` | Combined catalog and sideloaded local model list. |
| `selectedModelId` | `String?` | Currently selected model ID in the picker. |
| `loadedModel` | `ModelInfo?` | Metadata of the active loaded model (`null` when unloaded). |
| `loadMs` | `Double` | Last model load time in milliseconds. |
| `voices` | `List<Voice>` | Voices offered by the currently loaded model only. |
| `selectedVoiceId` | `String?` | Currently selected voice ID. |
| `selectedRoute` | `Route` | Requested route (`AUTO`, `NPU`, `GPU`, `CPU`). |
| `activeRoute` | `Route?` | Route actually used by the loaded model or last run. |
| `speed` | `Float` | Current playback speed, clamped to `[minSpeed, maxSpeed]`. |
| `pronunciationRules` | `Boolean` | Toggle context-sensitive pronunciation rules (ignored by models without rules). |
| `mobileDataAllowed` | `Boolean` | Allow catalog downloads on cellular data. |
| `silentPlayback` | `Boolean` | Route playback through `SilentAudioSink` (no audible sound). |
| `text` | `String` | Text buffer to synthesize (never logged). |
| `phase` | `BenchPhase` | Lifecycle state: `IDLE`, `LOADING`, `SPEAKING`, `YIELDED`, `LOOP_RUNNING`. |
| `currentRange` | `TextRange?` | Active sentence highlight range (`start`, `end`, `segment`) synced to playback head. |
| `lastTimings` | `BenchTimings?` | Last single-speak result (`route`, `fallbacks`, `unknownSymbols`, `loadMs`, `firstAudioMs`, `totalMs`, `cpuMs`, `audioMs`, `samples`, `gapCount`, `totalGapMs`, `maxGapMs`). |
| `loopProgress` | `LoopProgress?` | Live metrics while `phase == LOOP_RUNNING` (`runId`, `iterations`, `elapsedMs`, `targetSecs`, `readingPaceSecs`, `silent`, `routeUsed`, `gapCount`, `totalGapMs`, `maxGapMs`, `asleepDeltaMs`, `lastFirstAudioMs`, `lastTotalMs`). |
| `lastLoopSummary` | `LoopRunSummary?` | Final summary after a loop ends (`runId`, `modelId`, `modelFamily`, `sampleRate`, `routeRequested`, `routeUsed`, `silent`, `loopSecsRequested`, `readingPaceSecs`, `iterations`, `elapsedWallMs`, `elapsedUptimeMs`, `asleepDeltaMs`, `gapCount`, `totalGapMs`, `maxGapMs`, `totalAudioMs`, `totalSamples`, `totalCpuMs`, `lastFirstAudioMs`, `telemetryStart`, `telemetryEnd`, `error`). |
| `telemetry` | `DeviceTelemetry` | Point-in-time `memoryMb`, `vmHwmKb`, `vmRssKb`, `thermalStatus`, `batteryPercent`, `charging`, `screenOn`. |
| `error` | `BenchError?` | Dismissible banner (`code`, `message`). Never contains spoken text. |

Derived convenience flags on `BenchUiState`: `speedAdjustable`, `minSpeed`, `maxSpeed`, `sampleRate`, `selectedModel`, `canSpeak`, `canStop`, `canGiveWay`, `canResume`, `canStartLoop`.

## 3. Model Items & Download States (`BenchModelItem`)

Each `BenchModelItem` has `id`, `name`, `totalBytes`, `source`, `downloadState`, `installed`, and `folderPath`.

- **`ModelSource.CATALOG`:** downloadable via HTTPS from `SirenModels.catalog`.
- **`ModelSource.LOCAL_ADB`:** sideloaded local folder placed in app storage over `adb` (already installed).
- **`ModelState` variants:**
  - `Missing` — not installed (show download trigger).
  - `Waiting` — waiting on network/policy (show waiting state and allow mobile-data toggle).
  - `Downloading(bytesDownloaded, totalBytes, percent)` — show progress + pause action.
  - `Verifying` — checking integrity after download.
  - `Ready` — downloaded and verified (`installed == true`).
  - `Failed(error, message)` — download failed (error surfaced in `BenchUiState.error`).

## 4. Model-Driven Dynamic UI Rules

- **Voices:** Always populate from `state.voices` (only from the currently loaded model). Disable when empty.
- **Speed control:** Use `state.speedAdjustable` (`loadedModel != null && maxSpeed > minSpeed`). Hide or disable the speed slider when `false` (models with fixed speed where `minSpeed == maxSpeed`). Map linearly across `[state.minSpeed, state.maxSpeed]`.
- **Sample rate:** Display `state.sampleRate` dynamically from `loadedModel` (do not assume a single fixed rate).
- **Route picker:** Expose `AUTO`, `NPU`, `GPU`, `CPU` (`selectedRoute`), and clearly show the actual `activeRoute` (which may differ from `selectedRoute` on fallback or `AUTO`).
- **Toggles:** Provide toggles for `pronunciationRules`, `silentPlayback`, and `mobileDataAllowed`.

## 5. Sentence Highlighting Contract

- `currentRange: TextRange?` provides UTF-16 `Char` indices (`start`, `end`) into `state.text` plus `segment`.
- Indices are updated from the active `AudioTrack` (or `SilentAudioSink`) playback head, so highlight advances with audible speech rather than ahead during synthesis buffering.
- Always clamp `start` and `end` defensively to `0..state.text.length` in case the user edits text concurrently.
- Spoken text and sentence slices are display-only in the UI and must never be logged or sent to telemetry/JSONL.

## 6. Interactive Actions (`BenchPresenter`)

- Model lifecycle: `refreshModels()`, `selectModel(id)`, `loadSelectedModel()`, `downloadModel(id)`, `pauseDownload(id)`, `deleteModel(id)`
- Configuration: `setRoute(route)`, `setVoice(voiceId)`, `setSpeed(speed)`, `setPronunciationRules(enabled)`, `setMobileDataAllowed(allowed)`, `setSilentPlayback(silent)`, `setText(text)`
- Playback & soak loop: `speak(silentOverride = null)`, `stop()`, `giveWay(timeoutMs = 1000)`, `resume()`, `startLoop(durationSecs = 120, silent = true, readingPaceSecs = 0)`
- Telemetry & errors: `refreshTelemetry()`, `clearError()`
- Lifecycle & subscription: `addListener(listener)`, `removeListener(listener)`, `close()`

**Threading requirements:**
- `addListener` callbacks fire on whichever thread triggers the state change (UI, load executor, download callback, or service worker). UI listeners MUST marshal onto the main thread, coalesce redundant posts, and read the latest `presenter.state` inside the main-thread runnable (do not render a stale captured snapshot).
- `loadExecutor` passed to `BenchPresenter` MUST run off the main thread (`Siren.load` rejects calls on the main thread with `IllegalStateException`). The default inline executor is intended only for host JVM tests.

Button enablement should mirror `canSpeak`, `canStop`, `canGiveWay`, `canResume`, and `canStartLoop`.

## 7. Errors, Permissions & Foreground Notification

- **Error banner:** Render `BenchError(code, message)` with a dismiss action calling `clearError()`. Errors contain codes/diagnostics only — never spoken text.
- **Notifications permission (API 33+):** On Android 13+ (`Build.VERSION.SDK_INT >= 33`), request `Manifest.permission.POST_NOTIFICATIONS` at runtime so the foreground notification and its `Stop` action are visible in the notification drawer.
- **Foreground notification:** `BenchSpeechService` posts a plain, low-importance `mediaPlayback` system notification titled `"Siren bench"` with status text (`Idle`, `Loading model`, `Speaking`, `Speaking (silent)`, `Paused (hardware yielded)`, `Loop running (...)`) and a `Stop` action button. It never displays spoken text.
- **External stop sync:** Hook `BenchSpeechService.onExternalStop` so tapping `Stop` in the notification updates `BenchPresenter` cleanly to `IDLE`.
