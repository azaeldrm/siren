// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import dev.azaeldrm.siren.bench.state.TextRange

/** Immutable snapshot of playback continuity and hardware underrun metrics. */
data class GapMetrics(
  val gapCount: Int,
  val totalGapMs: Double,
  val maxGapMs: Double,
  val totalAudioMs: Double,
  val chunkCount: Int,
  val hwUnderrunDelta: Int,
)

/**
 * Exact playback gap counter and frame-to-[TextRange] mapper driven by playback position,
 * monotonic clock timestamps, and hardware underrun counts.
 *
 * Paused intervals notified via [onPaused] / [onResumed] and intentional inter-utterance sleeps
 * separated by [resetPlayheadForNewUtterance] are never counted as gaps.
 */
class PlaybackGapCounter {
  private data class FrameTextRange(
    val startFrame: Long,
    val endFrame: Long,
    val range: TextRange,
  )

  private var sampleRate: Int = 0

  // Cumulative totals preserved across resetPlayheadForNewUtterance().
  private var gapCount: Int = 0
  private var totalGapMs: Double = 0.0
  private var maxGapMs: Double = 0.0
  private var totalAudioMs: Double = 0.0
  private var chunkCount: Int = 0
  private var hwUnderrunDelta: Int = 0

  // Per-iteration totals reset by beginIteration().
  private var iterGapCount: Int = 0
  private var iterTotalGapMs: Double = 0.0
  private var iterMaxGapMs: Double = 0.0
  private var iterTotalAudioMs: Double = 0.0
  private var iterChunkCount: Int = 0
  private var iterHwUnderrunStart: Int = 0

  // Per-playhead-window state.
  private var hasChunkInWindow: Boolean = false
  private var totalWrittenFrames: Long = 0L
  private var playStarted: Boolean = false
  private var expectedDrainMs: Double = 0.0
  private var paused: Boolean = false
  private var pauseStartedMs: Double = 0.0
  private var lastHwUnderruns: Int? = null
  private val ranges: MutableList<FrameTextRange> = mutableListOf()

  /**
   * Inspects playback continuity immediately before writing the next chunk.
   *
   * Detects starvation gaps when the playback head has caught up to [totalWrittenFrames] while
   * actively playing and not paused, and tracks any increase in [hwUnderruns].
   */
  fun beforeChunk(
    sampleRate: Int,
    playbackHeadFrames: Long,
    hwUnderruns: Int,
    nowMs: Double,
    isPlaying: Boolean,
  ) {
    require(sampleRate > 0) { "sampleRate must be positive, got $sampleRate" }

    recordHardwareUnderruns(hwUnderruns)

    if (this.sampleRate != sampleRate) {
      resetWindowState()
      this.sampleRate = sampleRate
    }

    if (hasChunkInWindow && playStarted && !paused && isPlaying && playbackHeadFrames >= totalWrittenFrames) {
      val gapMs = (nowMs - expectedDrainMs).coerceAtLeast(0.0)
      if (gapMs > 0.0) {
        gapCount++
        totalGapMs += gapMs
        if (gapMs > maxGapMs) {
          maxGapMs = gapMs
        }
        iterGapCount++
        iterTotalGapMs += gapMs
        if (gapMs > iterMaxGapMs) {
          iterMaxGapMs = gapMs
        }
        expectedDrainMs = nowMs
      }
    }
  }

  /**
   * Records a chunk of [writtenFrames] samples written to the sink and registers its frame span
   * `[startFrame, endFrame)` for [range].
   */
  fun afterChunk(
    sampleRate: Int,
    writtenFrames: Int,
    range: TextRange,
    nowMs: Double,
  ) {
    require(sampleRate > 0) { "sampleRate must be positive, got $sampleRate" }
    if (writtenFrames <= 0) return

    if (this.sampleRate != sampleRate) {
      resetWindowState()
      this.sampleRate = sampleRate
    }

    val startFrame = totalWrittenFrames
    val endFrame = startFrame + writtenFrames.toLong()
    totalWrittenFrames = endFrame
    ranges.add(FrameTextRange(startFrame = startFrame, endFrame = endFrame, range = range))

    val chunkDurMs = writtenFrames.toDouble() * 1000.0 / sampleRate.toDouble()
    if (!hasChunkInWindow) {
      hasChunkInWindow = true
      expectedDrainMs = nowMs + chunkDurMs
    } else if (playStarted) {
      expectedDrainMs += chunkDurMs
    } else {
      expectedDrainMs = nowMs + totalWrittenFrames.toDouble() * 1000.0 / sampleRate.toDouble()
    }

    totalAudioMs += chunkDurMs
    chunkCount++
    iterTotalAudioMs += chunkDurMs
    iterChunkCount++
  }

  /** Marks the monotonic timestamp when playback started after the first chunk was written. */
  fun onPlaybackStarted(nowMs: Double) {
    playStarted = true
    if (sampleRate > 0) {
      expectedDrainMs = nowMs + totalWrittenFrames.toDouble() * 1000.0 / sampleRate.toDouble()
    } else {
      expectedDrainMs = nowMs
    }
  }

  /** Freezes gap tracking at monotonic timestamp [nowMs] while playback is paused or yielded. */
  fun onPaused(nowMs: Double) {
    if (paused) return
    paused = true
    pauseStartedMs = nowMs
  }

  /** Shifts expected playhead drain time forward by the paused duration ending at [nowMs]. */
  fun onResumed(nowMs: Double) {
    if (!paused) return
    val pausedDurationMs = (nowMs - pauseStartedMs).coerceAtLeast(0.0)
    if (playStarted) {
      expectedDrainMs += pausedDurationMs
    }
    paused = false
    pauseStartedMs = 0.0
  }

  /** Records any increase in hardware underrun counter since the previous observation. */
  fun recordHardwareUnderruns(hwUnderruns: Int) {
    val prev = lastHwUnderruns
    if (prev == null) {
      lastHwUnderruns = hwUnderruns
    } else if (hwUnderruns > prev) {
      hwUnderrunDelta += (hwUnderruns - prev)
      lastHwUnderruns = hwUnderruns
    } else if (hwUnderruns < prev) {
      // Safety net: re-baseline if an underlying sink counter reset lower.
      lastHwUnderruns = hwUnderruns
    }
  }

  /** Total frames written in the current playhead window (reset by [resetPlayheadForNewUtterance]). */
  fun writtenFrames(): Long = totalWrittenFrames

  /** Starts a fresh per-iteration metrics window without resetting cumulative totals. */
  fun beginIteration() {
    iterGapCount = 0
    iterTotalGapMs = 0.0
    iterMaxGapMs = 0.0
    iterTotalAudioMs = 0.0
    iterChunkCount = 0
    iterHwUnderrunStart = hwUnderrunDelta
  }

  /**
   * Resets playhead/window tracking for a new utterance while preserving cumulative gap and audio
   * totals so intentional reading-pace sleeps between utterances are not counted as gaps.
   */
  fun resetPlayheadForNewUtterance() {
    resetWindowState()
  }

  /** Returns the sentence [TextRange] covering [playbackHeadFrames], or `null` if none written. */
  fun currentTextRange(playbackHeadFrames: Long): TextRange? {
    if (ranges.isEmpty()) return null
    if (playbackHeadFrames < 0L) return ranges.first().range
    for (entry in ranges) {
      if (playbackHeadFrames >= entry.startFrame && playbackHeadFrames < entry.endFrame) {
        return entry.range
      }
    }
    return ranges.last().range
  }

  /** Returns an immutable snapshot of cumulative gap and audio metrics. */
  fun snapshot(): GapMetrics = GapMetrics(
    gapCount = gapCount,
    totalGapMs = totalGapMs,
    maxGapMs = maxGapMs,
    totalAudioMs = totalAudioMs,
    chunkCount = chunkCount,
    hwUnderrunDelta = hwUnderrunDelta,
  )

  /** Returns an immutable snapshot of gap and audio metrics for the current iteration. */
  fun snapshotIteration(): GapMetrics = GapMetrics(
    gapCount = iterGapCount,
    totalGapMs = iterTotalGapMs,
    maxGapMs = iterMaxGapMs,
    totalAudioMs = iterTotalAudioMs,
    chunkCount = iterChunkCount,
    hwUnderrunDelta = (hwUnderrunDelta - iterHwUnderrunStart).coerceAtLeast(0),
  )

  private fun resetWindowState() {
    hasChunkInWindow = false
    totalWrittenFrames = 0L
    playStarted = false
    expectedDrainMs = 0.0
    paused = false
    pauseStartedMs = 0.0
    ranges.clear()
  }
}
