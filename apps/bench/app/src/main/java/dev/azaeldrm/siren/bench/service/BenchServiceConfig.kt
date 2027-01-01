// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.service

import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.bench.state.BenchPhase

/** Parsed parameters for starting a headless loop run via `adb` intent extras. */
data class AdbLoopParams(
  val modelDir: String,
  val route: Route,
  val loopSecs: Int,
  val readingPaceSecs: Int,
  val silent: Boolean,
  val runId: String,
  val voice: String?,
  val speed: Float,
  val textFile: String?,
)

/**
 * Pure-Kotlin constants and parsers for [BenchSpeechService].
 *
 * Kept free of `android.*` imports so every rule is host-testable.
 * Privacy invariant: notification text never includes spoken text.
 */
object BenchServiceConfig {
  const val ACTION_START_LOOP: String = "dev.azaeldrm.siren.bench.action.START_LOOP"
  const val ACTION_STOP: String = "dev.azaeldrm.siren.bench.action.STOP"
  const val ACTION_ENSURE_FOREGROUND: String = "dev.azaeldrm.siren.bench.action.ENSURE_FOREGROUND"

  const val EXTRA_MODEL_DIR: String = "model_dir"
  const val EXTRA_ROUTE: String = "route"
  const val EXTRA_LOOP_SECS: String = "loop_secs"
  const val EXTRA_READING_PACE_S: String = "reading_pace_s"
  const val EXTRA_SILENT: String = "silent"
  const val EXTRA_RUN_ID: String = "run_id"
  const val EXTRA_VOICE: String = "voice"
  const val EXTRA_SPEED: String = "speed"
  const val EXTRA_TEXT_FILE: String = "text_file"

  const val DEFAULT_LOOP_SECS: Int = 120
  const val DEFAULT_READING_PACE_S: Int = 0
  const val DEFAULT_SILENT: Boolean = true
  const val DEFAULT_SPEED: Float = 1.0f

  /** Parses a route intent string (`auto`, `npu`, `gpu`, `cpu`). Null/blank maps to [Route.AUTO]. */
  fun parseRoute(raw: String?): Route {
    val normalized = raw?.trim()?.lowercase().orEmpty()
    if (normalized.isEmpty()) return Route.AUTO
    return when (normalized) {
      "auto" -> Route.AUTO
      "npu" -> Route.NPU
      "gpu" -> Route.GPU
      "cpu" -> Route.CPU
      else -> throw IllegalArgumentException("Unknown route: '$raw'")
    }
  }

  /** Normalizes raw intent extras into validated [AdbLoopParams]. */
  fun parseAdbLoopParams(
    modelDir: String?,
    route: String?,
    loopSecs: Int,
    readingPaceSecs: Int,
    silent: Boolean,
    runId: String?,
    voice: String?,
    speed: Float,
    textFile: String?,
    fallbackRunId: String,
  ): AdbLoopParams {
    val trimmedModelDir = modelDir?.trim().orEmpty()
    val parsedRoute = parseRoute(route)
    val safeLoopSecs = loopSecs.coerceAtLeast(1)
    val safeReadingPace = readingPaceSecs.coerceAtLeast(0)
    val safeRunId = runId?.trim()?.takeIf { it.isNotEmpty() } ?: fallbackRunId
    val safeVoice = voice?.trim()?.takeIf { it.isNotEmpty() }
    val safeSpeed = if (speed.isFinite() && speed > 0f) speed else DEFAULT_SPEED
    val safeTextFile = textFile?.trim()?.takeIf { it.isNotEmpty() }
    return AdbLoopParams(
      modelDir = trimmedModelDir,
      route = parsedRoute,
      loopSecs = safeLoopSecs,
      readingPaceSecs = safeReadingPace,
      silent = silent,
      runId = safeRunId,
      voice = safeVoice,
      speed = safeSpeed,
      textFile = safeTextFile,
    )
  }

  /**
   * Builds status text for the `mediaPlayback` foreground notification.
   * Contains only phase, mode, and iteration count — never spoken text.
   */
  fun notificationStatusText(phase: BenchPhase, silent: Boolean, iterations: Int): String = when (phase) {
    BenchPhase.IDLE -> "Idle"
    BenchPhase.LOADING -> "Loading model"
    BenchPhase.SPEAKING -> if (silent) "Speaking (silent)" else "Speaking"
    BenchPhase.YIELDED -> "Paused (hardware yielded)"
    BenchPhase.LOOP_RUNNING -> {
      val mode = if (silent) "silent" else "audible"
      "Loop running ($mode) · $iterations done"
    }
  }
}
