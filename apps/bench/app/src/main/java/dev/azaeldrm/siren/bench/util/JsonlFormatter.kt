// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.util

import dev.azaeldrm.siren.bench.state.BenchTimings
import dev.azaeldrm.siren.bench.state.DeviceTelemetry
import dev.azaeldrm.siren.bench.state.LoopRunSummary

/**
 * Formats single-line JSONL records for single-speak runs and two-minute loops (SPEC §6).
 *
 * Pure Kotlin (no `org.json` dependency) so host JVM tests run without Android runtime stubs.
 * Privacy invariant: NEVER accepts or emits spoken text, voice text, or transcripts — only
 * identifiers, routes, counts, timings, memory, heat, battery, charging, and screen state.
 */
object JsonlFormatter {
  fun formatSpeakLine(
    timestampMs: Long,
    modelId: String,
    modelFamily: String,
    sampleRate: Int,
    voiceId: String,
    speed: Float,
    silent: Boolean,
    timings: BenchTimings,
    telemetry: DeviceTelemetry,
  ): String = buildJsonObject(
    "type" to jsonString("speak"),
    "ts_ms" to timestampMs.toString(),
    "model_id" to jsonString(modelId),
    "family" to jsonString(modelFamily),
    "sample_rate" to sampleRate.toString(),
    "voice_id" to jsonString(voiceId),
    "speed" to formatNumber(speed.toDouble()),
    "silent" to silent.toString(),
    "route" to jsonString(timings.route.name),
    "fallbacks" to timings.fallbacks.toString(),
    "unknown_symbols" to timings.unknownSymbols.toString(),
    "load_ms" to formatNumber(timings.loadMs),
    "first_audio_ms" to formatNumber(timings.firstAudioMs),
    "total_ms" to formatNumber(timings.totalMs),
    "cpu_ms" to formatNumber(timings.cpuMs),
    "audio_ms" to formatNumber(timings.audioMs),
    "samples" to timings.samples.toString(),
    "gap_count" to timings.gapCount.toString(),
    "total_gap_ms" to formatNumber(timings.totalGapMs),
    "max_gap_ms" to formatNumber(timings.maxGapMs),
    "memory_mb" to formatNumber(telemetry.memoryMb),
    "vm_hwm_kb" to telemetry.vmHwmKb.toString(),
    "vm_rss_kb" to telemetry.vmRssKb.toString(),
    "heat" to telemetry.thermalStatus.toString(),
    "battery" to telemetry.batteryPercent.toString(),
    "charging" to telemetry.charging.toString(),
    "screen_on" to telemetry.screenOn.toString(),
  )

  fun formatLoopIterationLine(
    runId: String,
    timestampMs: Long,
    iteration: Int,
    modelId: String,
    modelFamily: String,
    sampleRate: Int,
    silent: Boolean,
    timings: BenchTimings,
    telemetry: DeviceTelemetry,
  ): String = buildJsonObject(
    "type" to jsonString("loop_iter"),
    "run_id" to jsonString(runId),
    "ts_ms" to timestampMs.toString(),
    "iteration" to iteration.toString(),
    "model_id" to jsonString(modelId),
    "family" to jsonString(modelFamily),
    "sample_rate" to sampleRate.toString(),
    "silent" to silent.toString(),
    "route" to jsonString(timings.route.name),
    "fallbacks" to timings.fallbacks.toString(),
    "unknown_symbols" to timings.unknownSymbols.toString(),
    "first_audio_ms" to formatNumber(timings.firstAudioMs),
    "total_ms" to formatNumber(timings.totalMs),
    "cpu_ms" to formatNumber(timings.cpuMs),
    "audio_ms" to formatNumber(timings.audioMs),
    "samples" to timings.samples.toString(),
    "gap_count" to timings.gapCount.toString(),
    "total_gap_ms" to formatNumber(timings.totalGapMs),
    "max_gap_ms" to formatNumber(timings.maxGapMs),
    "memory_mb" to formatNumber(telemetry.memoryMb),
    "vm_hwm_kb" to telemetry.vmHwmKb.toString(),
    "vm_rss_kb" to telemetry.vmRssKb.toString(),
    "heat" to telemetry.thermalStatus.toString(),
    "battery" to telemetry.batteryPercent.toString(),
    "charging" to telemetry.charging.toString(),
    "screen_on" to telemetry.screenOn.toString(),
  )

  fun formatLoopSummaryLine(
    timestampMs: Long,
    summary: LoopRunSummary,
  ): String = buildJsonObject(
    "type" to jsonString("loop_summary"),
    "run_id" to jsonString(summary.runId),
    "ts_ms" to timestampMs.toString(),
    "model_id" to jsonString(summary.modelId),
    "family" to jsonString(summary.modelFamily),
    "sample_rate" to summary.sampleRate.toString(),
    "route_requested" to jsonString(summary.routeRequested),
    "route" to jsonString(summary.routeUsed),
    "silent" to summary.silent.toString(),
    "loop_secs_requested" to summary.loopSecsRequested.toString(),
    "reading_pace_s" to summary.readingPaceSecs.toString(),
    "iterations" to summary.iterations.toString(),
    "elapsed_wall_ms" to summary.elapsedWallMs.toString(),
    "elapsed_uptime_ms" to summary.elapsedUptimeMs.toString(),
    "asleep_delta_ms" to summary.asleepDeltaMs.toString(),
    "gap_count" to summary.gapCount.toString(),
    "total_gap_ms" to formatNumber(summary.totalGapMs),
    "max_gap_ms" to formatNumber(summary.maxGapMs),
    "total_audio_ms" to formatNumber(summary.totalAudioMs),
    "total_samples" to summary.totalSamples.toString(),
    "total_cpu_ms" to formatNumber(summary.totalCpuMs),
    "last_first_audio_ms" to formatNumber(summary.lastFirstAudioMs),
    "memory_mb" to formatNumber(summary.telemetryEnd.memoryMb),
    "vm_hwm_kb" to summary.telemetryEnd.vmHwmKb.toString(),
    "vm_rss_kb" to summary.telemetryEnd.vmRssKb.toString(),
    "heat_start" to summary.telemetryStart.thermalStatus.toString(),
    "heat_end" to summary.telemetryEnd.thermalStatus.toString(),
    "battery_start" to summary.telemetryStart.batteryPercent.toString(),
    "battery_end" to summary.telemetryEnd.batteryPercent.toString(),
    "charging_start" to summary.telemetryStart.charging.toString(),
    "charging_end" to summary.telemetryEnd.charging.toString(),
    "screen_on_start" to summary.telemetryStart.screenOn.toString(),
    "screen_on_end" to summary.telemetryEnd.screenOn.toString(),
    "error" to (summary.error?.let { jsonString(it) } ?: "null"),
  )

  private fun buildJsonObject(vararg entries: Pair<String, String>): String {
    val sb = StringBuilder(256)
    sb.append('{')
    for (i in entries.indices) {
      if (i > 0) sb.append(',')
      val (k, rawVal) = entries[i]
      sb.append(jsonString(k)).append(':').append(rawVal)
    }
    sb.append('}')
    return sb.toString()
  }

  internal fun jsonString(value: String): String {
    val sb = StringBuilder(value.length + 2)
    sb.append('"')
    for (ch in value) {
      when (ch) {
        '"' -> sb.append("\\\"")
        '\\' -> sb.append("\\\\")
        '\b' -> sb.append("\\b")
        '\u000C' -> sb.append("\\f")
        '\n' -> sb.append("\\n")
        '\r' -> sb.append("\\r")
        '\t' -> sb.append("\\t")
        else -> if (ch.code < 0x20) {
          sb.append("\\u%04x".format(ch.code))
        } else {
          sb.append(ch)
        }
      }
    }
    sb.append('"')
    return sb.toString()
  }

  private fun formatNumber(v: Double): String {
    if (!v.isFinite()) return "0.0"
    return "%.3f".format(java.util.Locale.US, v)
  }
}
