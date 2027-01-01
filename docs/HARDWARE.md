# Hardware & Coexistence

## Choosing a route

Each loaded `Siren` runs one job at a time. A second `speak` during a job fails at once with `ErrorKind.ENGINE_BUSY`.

| Model family | NPU | GPU | CPU |
| --- | :---: | :---: | :---: |
| Kokoro | ✓ | ✓ | ✓ |
| Phonon | | | ✓ |
| Soprano | | | ✓ |

- **NPU:** Hexagon v75, found in the Snapdragon 8 Gen 3.
- **GPU:** Vulkan 1.2. Tested on the Adreno 750.
- **CPU:** any `arm64-v8a` device.

`Siren.isSupported(context, route)` says whether a route can work on this device.

**`Route.AUTO`** (the default) tries the NPU, then the GPU, then the CPU, and uses the first one that works. The GPU and CPU must also pass a short test run when the model loads. If loading on the GPU crashed the app before, AUTO skips the GPU until the app is updated.

**A fixed route** (`NPU`, `GPU` or `CPU`) uses only that route or fails. It never switches, and the GPU crash protection doesn't apply to it.

**`skipRoutes`** removes routes from AUTO. They are never tested, loaded or used:

```kotlin
SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.GPU)) // NPU, then CPU
```

Other load options:

| Option | Default | Meaning |
| --- | ---: | --- |
| `threads` | `0` | CPU threads; `0` lets siren choose |
| `lowPriority` | `true` | Lets the screen go first on the GPU, so scrolling stays smooth |
| `npuWaitMs` | `1000` | How long a job waits for a busy NPU |
| `wakeLock` | `true` | Holds a wake lock while speaking, if your app has the permission |

## When the NPU is busy

Only one program can use the NPU at a time. If another one holds it, siren waits up to `npuWaitMs`. Then:

- with AUTO, that job moves to the next allowed route, and siren tries the NPU again later. No speech is lost;
- with a fixed NPU route, the job fails with `ErrorKind.NPU_BUSY`, which is safe to retry.

Only a real hardware failure makes siren give up on the NPU until the model is loaded again. While idle, siren doesn't hold the NPU.

## Sharing with other engines

Apps that also run speech recognition or a language model can share the hardware without unloading anything.

```kotlin
siren.yieldHardware()   // pause at the end of the current piece and free the NPU and GPU
// ... let another engine work ...
siren.resumeHardware()  // continue where it stopped
```

- `yieldHardware(timeoutMs)` returns `true` once the hardware is free. On `false`, the request stays active and a `YIELDED` event follows. Inside a speech callback, use `timeoutMs = 0`.
- One `resumeHardware()` ends any number of yields.

**Events.** `siren.hardwareListener` reports changes: `YIELDED`, `RESUMED`, `WAITING`, `FELL_BACK`, `RETURNED` and `NPU_DROPPED`. They arrive in order on siren's own thread and never delay speech.

**A route for one job.** When another engine has the NPU, a siren loaded with AUTO can speak on the GPU or CPU for one job:

```kotlin
siren.prepare(Route.GPU) // optional, on a background thread: loads it ahead of time
siren.speak(text, SpeakOptions(route = Route.GPU)) { chunk -> play(chunk) }
```

This uses extra memory for a second copy, which siren drops after about a minute without use. `siren.memoryBytes(route)` estimates the memory for each route.

## Known limits

- Tested on one phone model, the Galaxy S24 Ultra. Other phones may behave differently.
- The NPU route works only on Hexagon v75.
- On the CPU, a warm phone can pause briefly after a very short first sentence (0.17 s, seen once).
- Cancelling stops at the next step, so it can take a moment on a slow CPU.

## Reference speeds

Measured on a Galaxy S24 Ultra (Snapdragon 8 Gen 3) in December 2026, just before the first release. The same paragraph was spoken from an installed app with the screen off. The times are typical (median) runs after warm-up.

| Model | Route | Speech made | Time to make it | First sound | Peak app memory |
| --- | --- | ---: | ---: | ---: | ---: |
| Kokoro 82M | NPU | 27.0 s | 1.5 s | 0.36 s | 211 MiB |
| Kokoro 82M | GPU | 27.0 s | 1.7 s | 0.39 s | 603 MiB |
| Kokoro 82M | CPU | 27.0 s | 7.2 s | 1.24 s | 651 MiB |
| Phonon 31M | CPU | 22.6 s | 3.8 s | 0.04 s | 246 MiB |
| Soprano 1.1 80M | CPU | 24.5 s | 3.3 s | 0.10 s | 246 MiB |

In two-minute runs without a break, none of the five had a gap in playback. The GPU and CPU slow down as the phone heats up.
