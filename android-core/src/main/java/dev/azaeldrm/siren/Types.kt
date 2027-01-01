// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.util.concurrent.atomic.AtomicLong

internal const val MAX_JOB_ID: Long = (1L shl 53) - 1L

private val NEXT_JOB_ID = AtomicLong(1L)

/** Allocates a monotonic job identifier strictly below 2^53 for [SpeakOptions]. */
fun nextJob(): Long {
  while (true) {
    val current = NEXT_JOB_ID.get()
    val next = if (current >= MAX_JOB_ID) 1L else current + 1L
    if (NEXT_JOB_ID.compareAndSet(current, next)) {
      return current
    }
  }
}

/** Log severity levels matching `siren_log_level` in `include/siren.h`. */
enum class LogLevel(val code: Int) {
  INFO(0),
  WARN(1);

  companion object {
    fun fromCode(code: Int): LogLevel = entries.firstOrNull { it.code == code } ?: INFO
  }
}

/** Callback installed via [Siren.setLogger]. Never receives spoken text or phonemes. */
fun interface LogListener {
  fun onLog(level: LogLevel, message: String)
}

/** Hardware lifecycle event types matching `siren_hardware_event_type` in `include/siren.h`. */
enum class HardwareEventType(val code: Int) {
  YIELDED(0),
  RESUMED(1),
  WAITING(2),
  FELL_BACK(3),
  RETURNED(4),
  NPU_DROPPED(5);

  companion object {
    fun fromCode(code: Int): HardwareEventType? = entries.firstOrNull { it.code == code }
  }
}

/** Reasons for hardware waits, fallbacks, or drops matching `siren_hardware_reason`. */
enum class HardwareReason(val code: Int) {
  NPU_BUSY(1),
  NPU_FAILED(2),
  NOT_SUPPORTED(3),
  APP_REQUEST(4);

  companion object {
    fun fromCode(code: Int): HardwareReason? =
      if (code == 0) null else entries.firstOrNull { it.code == code }
  }
}

/**
 * Hardware lifecycle event delivered to [HardwareListener].
 *
 * [reason] is `null` when the native code is `SIREN_REASON_NONE` (0). [job] is `0` when no job
 * is associated with the event.
 */
class HardwareEvent(
  val type: HardwareEventType,
  val route: Route,
  val reason: HardwareReason?,
  val waitedMs: Double,
  val job: Long,
) {
  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is HardwareEvent) return false
    return type == other.type &&
      route == other.route &&
      reason == other.reason &&
      waitedMs == other.waitedMs &&
      job == other.job
  }

  override fun hashCode(): Int {
    var result = type.hashCode()
    result = 31 * result + route.hashCode()
    result = 31 * result + (reason?.hashCode() ?: 0)
    result = 31 * result + waitedMs.hashCode()
    result = 31 * result + job.hashCode()
    return result
  }

  override fun toString(): String =
    "HardwareEvent(type=$type, route=$route, reason=$reason, waitedMs=$waitedMs, job=$job)"
}

/** Listener notified in order on an engine-owned thread whenever hardware state changes. */
fun interface HardwareListener {
  fun onHardwareEvent(event: HardwareEvent)
}

/**
 * Options passed to [Siren.load].
 *
 * @property threads Worker thread count (`0` lets the engine pick).
 * @property npuWaitMs Wall-clock milliseconds a job waits for a busy NPU (default `1000`).
 * @property skipRoutes Routes that [Route.AUTO] must never probe, load, or use (default empty).
 *   Ignored for fixed routes. Including [Route.AUTO] or all three concrete routes throws
 *   [SirenException] with [ErrorKind.INVALID_USE] at load.
 * @property wakeLock When `true` (default), [Siren.speak] holds a bounded
 *   `PowerManager.PARTIAL_WAKE_LOCK` only if the host app declares
 *   `android.permission.WAKE_LOCK`. If the permission is absent, [Siren] logs a single warning and
 *   synthesis proceeds without a wake lock. Long screen-off playback also requires the host app's
 *   own foreground service of type `mediaPlayback`.
 */
data class SirenOptions(
  val route: Route = Route.AUTO,
  val threads: Int = 0,
  val lowPriority: Boolean = true,
  val npuWaitMs: Int = 1000,
  val skipRoutes: Set<Route> = emptySet(),
  val wakeLock: Boolean = true,
)

/**
 * Metadata for a loaded model, matching `siren_model_info` in `include/siren.h`.
 *
 * @property memoryBytes Rough load-peak RAM estimate in bytes for the load route (`0L` if unknown),
 *   including shared NPU/GPU buffers, so apps can decide what fits in memory.
 */
data class ModelInfo(
  val id: String,
  val name: String,
  val family: String,
  val license: String,
  val memoryBytes: Long,
  val sampleRate: Int,
  val minSpeed: Float,
  val maxSpeed: Float,
  val voiceCount: Int,
  val defaultVoice: String,
)

/** Metadata for a voice offered by a loaded model. */
data class Voice(
  val id: String,
  val name: String,
  val language: String,
)

/** Per-call options passed to [Siren.speak]. */
data class SpeakOptions(
  val voice: String? = null,
  val speed: Float = 1f,
  val job: Long = nextJob(),
  /** Apply context-sensitive pronunciation rules (default `true`; ignored by models without rules). */
  val pronunciationRules: Boolean = true,
  /** Per-job route override (`AUTO` follows load route; `GPU`/`CPU` keep NPU parked; `NPU` fails with `INVALID_USE`). */
  val route: Route = Route.AUTO,
)

/**
 * A mono 16-bit PCM chunk emitted during [Siren.speak].
 *
 * [textStart] and [textEnd] are Kotlin [String] (UTF-16 `Char`) indices into the input text.
 */
class AudioChunk(
  val samples: ShortArray,
  val sampleRate: Int,
  val textStart: Int,
  val textEnd: Int,
  val segment: Int,
  val segmentEnd: Boolean,
) {
  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is AudioChunk) return false
    return samples.contentEquals(other.samples) &&
      sampleRate == other.sampleRate &&
      textStart == other.textStart &&
      textEnd == other.textEnd &&
      segment == other.segment &&
      segmentEnd == other.segmentEnd
  }

  override fun hashCode(): Int {
    var result = samples.contentHashCode()
    result = 31 * result + sampleRate
    result = 31 * result + textStart
    result = 31 * result + textEnd
    result = 31 * result + segment
    result = 31 * result + segmentEnd.hashCode()
    return result
  }

  override fun toString(): String =
    "AudioChunk(count=${samples.size}, sampleRate=$sampleRate, textRange=$textStart..$textEnd, segment=$segment, segmentEnd=$segmentEnd)"
}

/**
 * Callback invoked synchronously on the calling thread of [Siren.speak].
 * Return `true` to continue or `false` to stop cleanly (`SpeakResult.stopped == true`).
 */
fun interface SpeakListener {
  fun onAudio(chunk: AudioChunk): Boolean
}

/**
 * Summary returned by [Siren.speak].
 *
 * [textDone] is a Kotlin [String] (UTF-16 `Char`) index up to which all audio was delivered.
 */
data class SpeakResult(
  val job: Long,
  val route: Route,
  val fellBack: Boolean,
  val fallbackReason: HardwareReason?,
  val hardwareWaitMs: Double,
  val firstOutputMs: Double,
  val totalMs: Double,
  val stopped: Boolean,
  val fallbacks: Int = 0,
  val unknownSymbols: Int = 0,
  val textDone: Int = 0,
  val samples: Long = 0L,
  val cpuMs: Double = 0.0,
)
