// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.Voice

/** Origin of a model entry shown in the bench model picker. */
enum class ModelSource {
  /** Entry from `SirenModels.catalog` (downloadable via HTTPS). */
  CATALOG,
  /** Unpublished or sideloaded model directory placed in app storage over adb. */
  LOCAL_ADB,
}

/** One selectable model row in [BenchUiState.models]. */
data class BenchModelItem(
  val id: String,
  val name: String,
  val totalBytes: Long,
  val source: ModelSource,
  val downloadState: ModelState,
  val installed: Boolean,
  val folderPath: String?,
)

/** High-level lifecycle phase of the bench screen. */
enum class BenchPhase {
  IDLE,
  LOADING,
  SPEAKING,
  YIELDED,
  LOOP_RUNNING,
}

/** Active sentence range in UTF-16 `Char` indices into [BenchUiState.text], synced to playback. */
data class TextRange(
  val start: Int,
  val end: Int,
  val segment: Int,
)

/** Timings and continuity counts from a single synthesis/playback run. */
data class BenchTimings(
  val route: Route,
  val fallbacks: Int = 0,
  val unknownSymbols: Int = 0,
  val loadMs: Double = 0.0,
  val firstAudioMs: Double = 0.0,
  val totalMs: Double = 0.0,
  val cpuMs: Double = 0.0,
  val audioMs: Double = 0.0,
  val samples: Long = 0L,
  val gapCount: Int = 0,
  val totalGapMs: Double = 0.0,
  val maxGapMs: Double = 0.0,
)

/** Point-in-time hardware/device metrics shown in the bench footer and recorded in JSONL. */
data class DeviceTelemetry(
  val memoryMb: Double = 0.0,
  val vmHwmKb: Long = -1L,
  val vmRssKb: Long = -1L,
  val thermalStatus: Int = -1,
  val batteryPercent: Int = -1,
  val charging: Boolean = false,
  val screenOn: Boolean = false,
)

/** Live progress during a two-minute loop. */
data class LoopProgress(
  val runId: String,
  val iterations: Int,
  val elapsedMs: Long,
  val targetSecs: Int,
  val readingPaceSecs: Int,
  val silent: Boolean,
  val routeUsed: Route?,
  val gapCount: Int,
  val totalGapMs: Double,
  val maxGapMs: Double,
  val asleepDeltaMs: Long,
  val lastFirstAudioMs: Double,
  val lastTotalMs: Double,
)

/** Final summary produced when a two-minute loop ends (contains zero spoken text). */
data class LoopRunSummary(
  val runId: String,
  val modelId: String,
  val modelFamily: String,
  val sampleRate: Int,
  val routeRequested: String,
  val routeUsed: String,
  val silent: Boolean,
  val loopSecsRequested: Int,
  val readingPaceSecs: Int,
  val iterations: Int,
  val elapsedWallMs: Long,
  val elapsedUptimeMs: Long,
  val asleepDeltaMs: Long,
  val gapCount: Int,
  val totalGapMs: Double,
  val maxGapMs: Double,
  val totalAudioMs: Double,
  val totalSamples: Long,
  val totalCpuMs: Double,
  val lastFirstAudioMs: Double,
  val telemetryStart: DeviceTelemetry,
  val telemetryEnd: DeviceTelemetry,
  val error: String? = null,
)

/** User-visible error banner (never contains spoken text). */
data class BenchError(
  val code: String,
  val message: String,
)

/**
 * Complete immutable state snapshot for the internal bench app (SPEC §6).
 *
 * Every model-dependent field (voices, speed bounds, sample rate, active route) comes from the
 * loaded [ModelInfo]; zero family names are hardcoded anywhere in this layer.
 */
data class BenchUiState(
  val models: List<BenchModelItem> = emptyList(),
  val selectedModelId: String? = null,
  val loadedModel: ModelInfo? = null,
  val loadMs: Double = 0.0,
  val voices: List<Voice> = emptyList(),
  val selectedVoiceId: String? = null,
  val selectedRoute: Route = Route.AUTO,
  val activeRoute: Route? = null,
  val speed: Float = 1.0f,
  val pronunciationRules: Boolean = true,
  val mobileDataAllowed: Boolean = false,
  val silentPlayback: Boolean = false,
  val text: String = DEFAULT_SAMPLE_TEXT,
  val phase: BenchPhase = BenchPhase.IDLE,
  val currentRange: TextRange? = null,
  val lastTimings: BenchTimings? = null,
  val loopProgress: LoopProgress? = null,
  val lastLoopSummary: LoopRunSummary? = null,
  val telemetry: DeviceTelemetry = DeviceTelemetry(),
  val error: BenchError? = null,
) {
  /** True only when the loaded model supports adjusting speed (`maxSpeed > minSpeed`). */
  val speedAdjustable: Boolean
    get() = loadedModel != null && loadedModel.maxSpeed > loadedModel.minSpeed

  val minSpeed: Float
    get() = loadedModel?.minSpeed ?: 1.0f

  val maxSpeed: Float
    get() = loadedModel?.maxSpeed ?: 1.0f

  val sampleRate: Int
    get() = loadedModel?.sampleRate ?: 0

  val selectedModel: BenchModelItem?
    get() = models.firstOrNull { it.id == selectedModelId }

  val canSpeak: Boolean
    get() = loadedModel != null && phase == BenchPhase.IDLE && text.isNotBlank()

  val canStop: Boolean
    get() = phase == BenchPhase.SPEAKING || phase == BenchPhase.YIELDED || phase == BenchPhase.LOOP_RUNNING

  val canGiveWay: Boolean
    get() = phase == BenchPhase.SPEAKING

  val canResume: Boolean
    get() = phase == BenchPhase.YIELDED

  val canStartLoop: Boolean
    get() = loadedModel != null && phase == BenchPhase.IDLE

  companion object {
    const val DEFAULT_SAMPLE_TEXT: String =
      "Steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier. " +
        "Nearby, cool wind moved through tall pine trees above the narrow coastal road. " +
        "Every wave returned in an even rhythm while gulls circled high above the water."
  }
}
