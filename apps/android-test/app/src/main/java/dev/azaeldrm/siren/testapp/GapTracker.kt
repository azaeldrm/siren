// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

/** Immutable summary produced by [GapTracker.snapshot]. */
data class GapSummary(
  val gapCount: Int,
  val totalGapMs: Double,
  val maxGapMs: Double,
  val totalAudioMs: Double,
  val chunkCount: Int,
  val firstAudioMs: Double,
)

/**
 * Tracks simulated real-time playback continuity from monotonic chunk arrival timestamps without
 * playing any audio out loud.
 */
class GapTracker(private val sampleRate: Int) {
  init {
    require(sampleRate > 0) { "sampleRate must be positive, got $sampleRate" }
  }

  private var started: Boolean = false
  private var playheadEndMs: Double = 0.0
  private var gapCount: Int = 0
  private var totalGapMs: Double = 0.0
  private var maxGapMs: Double = 0.0
  private var totalAudioMs: Double = 0.0
  private var chunkCount: Int = 0

  private var utteranceStartMs: Double? = null
  private var utteranceGotFirstChunk: Boolean = false
  private var lastFirstAudioMs: Double = 0.0

  /** Marks the monotonic timestamp when a new `speak()` call begins. */
  fun beginUtterance(callStartMs: Double) {
    utteranceStartMs = callStartMs
    utteranceGotFirstChunk = false
  }

  /**
   * Resets the playback head for a paced utterance so intentional inter-utterance sleeps are not
   * counted as playback gaps, while preserving cumulative gap and audio counters.
   */
  fun resetPlayheadForNewUtterance() {
    started = false
    playheadEndMs = 0.0
  }

  /** Records one arrived PCM chunk of [sampleCount] samples at monotonic time [nowMs]. */
  fun onChunk(sampleCount: Int, nowMs: Double) {
    if (sampleCount <= 0) return

    if (!utteranceGotFirstChunk) {
      val start = utteranceStartMs
      if (start != null) {
        lastFirstAudioMs = (nowMs - start).coerceAtLeast(0.0)
      }
      utteranceGotFirstChunk = true
    }

    val chunkDurMs = sampleCount * 1000.0 / sampleRate.toDouble()
    if (!started) {
      started = true
      playheadEndMs = nowMs + chunkDurMs
    } else if (nowMs > playheadEndMs) {
      val gapMs = nowMs - playheadEndMs
      gapCount++
      totalGapMs += gapMs
      if (gapMs > maxGapMs) {
        maxGapMs = gapMs
      }
      playheadEndMs = nowMs + chunkDurMs
    } else {
      playheadEndMs += chunkDurMs
    }

    totalAudioMs += chunkDurMs
    chunkCount++
  }

  /** Returns a snapshot of accumulated playback continuity statistics. */
  fun snapshot(): GapSummary = GapSummary(
    gapCount = gapCount,
    totalGapMs = totalGapMs,
    maxGapMs = maxGapMs,
    totalAudioMs = totalAudioMs,
    chunkCount = chunkCount,
    firstAudioMs = lastFirstAudioMs,
  )
}
