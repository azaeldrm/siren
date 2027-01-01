# Getting Started

Prebuilt libraries are on [GitHub Releases](https://github.com/azaeldrm/siren/releases/latest). siren is not on Maven Central or npm. Below, replace `<version>` with the release you are installing.

## Release files

| File | What it is |
| --- | --- |
| `siren-android-<version>.aar` | The engine, for Kotlin and Java apps. Offline, and declares no permissions |
| `siren-android-models-<version>.aar` | Optional. Downloads and verifies the voices. Declares `INTERNET` and `ACCESS_NETWORK_STATE` |

The release notes list the SHA-256 of each file. Compare it before you install:

```sh
sha256sum siren-android-<version>.aar
```

---

## Android (Kotlin / Java)

Needs Android 12 or newer (`minSdk 31`) and an `arm64-v8a` device. Put the files in `app/libs/`:

```groovy
// app/build.gradle
android {
  defaultConfig { minSdk 31 }
}
dependencies {
  implementation files("libs/siren-android-<version>.aar")
  implementation files("libs/siren-android-models-<version>.aar") // optional downloader
}
```

R8 rules are included in the library.

### 1. Download a voice model

```kotlin
import dev.azaeldrm.siren.*

SirenModels(context).use { models ->
  if (models.state("kokoro-82m") != ModelState.Ready) {
    // Waits for Wi-Fi by default; pass mobileData = true to allow mobile data.
    models.download("kokoro-82m", mobileData = false) { state ->
      when (state) {
        is ModelState.Downloading -> updateProgress(state.percent)
        ModelState.Verifying -> showVerifying()
        ModelState.Ready -> onModelReady(models.folder("kokoro-82m")!!)
        is ModelState.Failed -> showError(state.error, state.message)
        else -> Unit
      }
    }
  }
}
```

- `models.catalog` lists every model this build can use, and `models.folder(id)` gives the folder of an installed one.
- `models.pause(id)` stops a download and keeps the partial files, so it can carry on later. `models.delete(id)` removes the model.
- Every file is checked by SHA-256 before the model becomes usable, so an interrupted update never breaks an installed one.
- `models.add(entryJson)` registers a model you host yourself, under the same checks.

You can also skip this library and give siren a folder your app fetched on its own. `Siren.verifyModel(folder)` checks it.

### 2. Load and speak

`Siren.load` and `Siren.speak` block, so call them on a background thread. On the main thread they throw `ErrorKind.INVALID_USE`.

```kotlin
Siren.load(context, modelDir, SirenOptions()).use { siren ->
  val result = siren.speak(
    text = "Hello from siren.",
    options = SpeakOptions(voice = "af_heart", speed = 1.0f),
  ) { chunk ->
    // chunk.samples: mono 16-bit audio at chunk.sampleRate
    // chunk.textStart..chunk.textEnd: the current sentence's place in your text
    player.writePcm(chunk.samples, chunk.sampleRate)
    true // return false to stop cleanly (result.stopped == true)
  }
  // result.firstOutputMs, result.totalMs, result.fellBack, ...
}
```

- `siren.model` describes the loaded model: its voices, default voice, speed range (`minSpeed`..`maxSpeed`) and approximate memory use.
- One loaded model speaks all of its languages. The voice decides the language.
- `cancel`, `yieldHardware`, `resumeHardware` and `close` are safe from any thread. `close()` during speech cancels it first.
- Errors throw `SirenException(kind, retryable, detail, cause)`.
- `Siren.setLogger { level, message -> }` receives the engine's log lines. They never contain the text.

`SirenOptions` and hardware choices are explained in [Hardware & Coexistence](HARDWARE.md).

### 3. Keep speaking with the screen off

Android pauses the processor soon after the screen turns off, which causes gaps.

1. Declare the wake lock permission in your app. siren then holds a wake lock only while it is speaking:
   ```xml
   <uses-permission android:name="android.permission.WAKE_LOCK" />
   ```
   Without the permission, siren logs one warning and carries on. `SirenOptions(wakeLock = false)` turns this off.
2. For long listening, speak and play from your app's own foreground service with `android:foregroundServiceType="mediaPlayback"`, and declare `FOREGROUND_SERVICE` and `FOREGROUND_SERVICE_MEDIA_PLAYBACK`. A wake lock alone does not lift Android's background limits.

---

## C / C++

The same engine has a C interface, [`include/siren.h`](../include/siren.h). Build the library from source (see [Development](DEVELOPMENT.md)):

```c
#include "siren.h"

static int32_t on_audio(const siren_chunk *chunk, void *user) {
  /* chunk->samples is only valid during this call */
  return 1; /* 0 stops cleanly */
}

siren_options opts;
siren_options_init(&opts, sizeof(opts));
opts.model_dir = "/path/to/kokoro-82m"; /* the folder holding siren.json */
opts.route = SIREN_ROUTE_CPU;

siren_engine *engine = NULL;
if (siren_load(&opts, &engine) != SIREN_OK) {
  /* siren_last_error() explains why */
  return 1;
}

siren_speak_params params;
siren_speak_params_init(&params, sizeof(params));
params.text = "Hello from siren.";
params.voice = "af_heart"; /* NULL for the default voice */
params.job = 1;
params.on_audio = on_audio;

siren_result result;
memset(&result, 0, sizeof(result));
result.struct_size = sizeof(result);
siren_status status = siren_speak(engine, &params, &result);

siren_unload(engine);
```
