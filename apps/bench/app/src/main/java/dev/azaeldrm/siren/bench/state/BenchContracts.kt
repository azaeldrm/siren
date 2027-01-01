// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import dev.azaeldrm.siren.CatalogEntry
import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakListener
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.SpeakResult
import dev.azaeldrm.siren.Voice
import java.io.File

/** Injectable monotonic & wall clock for deterministic host JVM tests. */
interface BenchClock {
  fun wallTimeMs(): Long
  fun nanoTime(): Long
  fun elapsedRealtimeMs(): Long
  fun uptimeMillis(): Long
}

/** Real JVM / Android clock (uses `System.nanoTime` on host if Android clocks are unavailable). */
object SystemBenchClock : BenchClock {
  override fun wallTimeMs(): Long = System.currentTimeMillis()
  override fun nanoTime(): Long = System.nanoTime()
  override fun elapsedRealtimeMs(): Long = System.nanoTime() / 1_000_000L
  override fun uptimeMillis(): Long = System.nanoTime() / 1_000_000L
}

/** Reads point-in-time memory, thermal, battery, and screen state. */
fun interface TelemetryReader {
  fun read(): DeviceTelemetry
}

/** Thin interface over `dev.azaeldrm.siren.Siren` so host tests can inject deterministic fakes. */
interface BenchEngine : AutoCloseable {
  val model: ModelInfo
  val route: Route
  val voices: List<Voice>
  fun speak(text: String, options: SpeakOptions, listener: SpeakListener): SpeakResult
  fun cancel(job: Long)
  fun yieldHardware(timeoutMs: Int = 1000): Boolean
  fun resumeHardware()
}

/** Loads and verifies [BenchEngine] instances from model directories. */
interface BenchEngineFactory {
  fun load(modelDir: File, options: SirenOptions): BenchEngine
  fun verifyModel(modelDir: File)
}

/** Local sideloaded model folder discovered in app storage (e.g. placed over adb). */
data class LocalModelEntry(
  val id: String,
  val name: String,
  val folder: File,
  val totalBytes: Long,
)

/** Thin interface over `SirenModels` plus optional local sideloaded folders. */
interface BenchCatalog : AutoCloseable {
  val catalog: List<CatalogEntry>
  fun localModels(): List<LocalModelEntry>
  fun state(id: String): ModelState
  fun download(id: String, mobileData: Boolean, listener: (ModelState) -> Unit)
  fun pause(id: String)
  fun folder(id: String): File?
  fun delete(id: String)
}

/** Parameters for a single speak execution dispatched by [BenchPresenter]. */
data class SpeakRequest(
  val engine: BenchEngine,
  val text: String,
  val options: SpeakOptions,
  val silent: Boolean,
)

/** Parameters for a two-minute loop dispatched by [BenchPresenter]. */
data class LoopRequest(
  val engine: BenchEngine,
  val text: String,
  val voiceId: String?,
  val speed: Float,
  val pronunciationRules: Boolean,
  val routeRequested: Route,
  val durationSecs: Int,
  val readingPaceSecs: Int,
  val silent: Boolean,
)

/** Callbacks delivered from [BenchSpeakController] back to [BenchPresenter]. */
interface SpeakRunCallbacks {
  fun onTextRange(range: TextRange)
  fun onCompleted(timings: BenchTimings, activeRoute: Route)
  fun onError(error: BenchError)
  fun onCancelled(partialTimings: BenchTimings?)
}

/** Callbacks delivered from [BenchSpeakController] during a two-minute loop. */
interface LoopRunCallbacks {
  fun onProgress(progress: LoopProgress, range: TextRange?)
  fun onCompleted(summary: LoopRunSummary)
  fun onError(error: BenchError)
}

/**
 * Execution owner for speech and two-minute loops.
 *
 * In production this delegates to `BenchSpeechService` (a `mediaPlayback` foreground service);
 * in host tests it can run synchronously or on an injected executor with `SilentAudioSink`.
 */
interface BenchSpeakController {
  fun startSpeak(request: SpeakRequest, callbacks: SpeakRunCallbacks)
  fun stop()
  fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean
  fun resume(engine: BenchEngine)
  fun startLoop(request: LoopRequest, callbacks: LoopRunCallbacks)
}
