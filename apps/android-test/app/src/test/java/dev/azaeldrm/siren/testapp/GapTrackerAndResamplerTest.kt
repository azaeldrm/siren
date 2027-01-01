// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GapTrackerAndResamplerTest {
  @Test
  fun gapTrackerZeroGapsWhenFasterThanRealTime() {
    val tracker = GapTracker(sampleRate = 24_000)
    // Each chunk is 12,000 samples = 500 ms of audio, arriving every 100 ms.
    tracker.beginUtterance(callStartMs = 0.0)
    tracker.onChunk(sampleCount = 12_000, nowMs = 80.0)
    tracker.onChunk(sampleCount = 12_000, nowMs = 180.0)
    tracker.onChunk(sampleCount = 12_000, nowMs = 280.0)

    val s = tracker.snapshot()
    assertEquals(0, s.gapCount)
    assertEquals(0.0, s.totalGapMs, 1e-6)
    assertEquals(0.0, s.maxGapMs, 1e-6)
    assertEquals(1500.0, s.totalAudioMs, 1e-6)
    assertEquals(3, s.chunkCount)
    assertEquals(80.0, s.firstAudioMs, 1e-6)
  }

  @Test
  fun gapTrackerCountsExactSingleAndMultipleGaps() {
    val tracker = GapTracker(sampleRate = 24_000)
    // Chunk 1: 12,000 samples (500 ms) at t=100 -> playheadEnd=600
    tracker.onChunk(sampleCount = 12_000, nowMs = 100.0)
    // Chunk 2: arrives at t=750 -> gap of 150 ms, playheadEnd=1250
    tracker.onChunk(sampleCount = 12_000, nowMs = 750.0)
    // Chunk 3: arrives at t=1200 -> buffered (no gap), playheadEnd=1750
    tracker.onChunk(sampleCount = 12_000, nowMs = 1200.0)
    // Chunk 4: arrives at t=2050 -> gap of 300 ms, playheadEnd=2550
    tracker.onChunk(sampleCount = 12_000, nowMs = 2050.0)

    val s = tracker.snapshot()
    assertEquals(2, s.gapCount)
    assertEquals(450.0, s.totalGapMs, 1e-6)
    assertEquals(300.0, s.maxGapMs, 1e-6)
    assertEquals(2000.0, s.totalAudioMs, 1e-6)
    assertEquals(4, s.chunkCount)
  }

  @Test
  fun gapTrackerHandlesMultiUtteranceBufferedAndDelayed() {
    val tracker = GapTracker(sampleRate = 16_000)
    // Utterance 1: two 500 ms chunks arriving quickly.
    tracker.beginUtterance(0.0)
    tracker.onChunk(8_000, nowMs = 50.0) // end=550
    tracker.onChunk(8_000, nowMs = 150.0) // end=1050
    // Utterance 2 buffered: starts at 200, first chunk at 900 (still before 1050).
    tracker.beginUtterance(200.0)
    tracker.onChunk(8_000, nowMs = 900.0) // end=1550
    assertEquals(0, tracker.snapshot().gapCount)
    assertEquals(700.0, tracker.snapshot().firstAudioMs, 1e-6)

    // Utterance 3 delayed: first chunk arrives at 1800 -> gap of 250 ms.
    tracker.beginUtterance(1600.0)
    tracker.onChunk(8_000, nowMs = 1800.0) // end=2300
    val s = tracker.snapshot()
    assertEquals(1, s.gapCount)
    assertEquals(250.0, s.totalGapMs, 1e-6)
    assertEquals(250.0, s.maxGapMs, 1e-6)
    assertEquals(200.0, s.firstAudioMs, 1e-6)
  }

  @Test
  fun gapTrackerResetPlayheadIgnoresPacingSleepButCountsMidUtteranceGap() {
    val tracker = GapTracker(sampleRate = 24_000)
    // Utterance 1: two 500 ms chunks, zero gaps.
    tracker.resetPlayheadForNewUtterance()
    tracker.beginUtterance(0.0)
    tracker.onChunk(12_000, nowMs = 80.0)
    tracker.onChunk(12_000, nowMs = 200.0)

    // Intentional 25 s pacing sleep before utterance 2 -> must NOT count as a gap.
    tracker.resetPlayheadForNewUtterance()
    tracker.beginUtterance(27_000.0)
    tracker.onChunk(12_000, nowMs = 27_100.0) // playheadEnd=27600
    tracker.onChunk(12_000, nowMs = 27_300.0) // buffered -> playheadEnd=28100
    assertEquals(0, tracker.snapshot().gapCount)

    // Real 200 ms mid-utterance stall inside utterance 2 -> MUST still count.
    tracker.onChunk(12_000, nowMs = 28_300.0)
    val s = tracker.snapshot()
    assertEquals(1, s.gapCount)
    assertEquals(200.0, s.totalGapMs, 1e-6)
    assertEquals(200.0, s.maxGapMs, 1e-6)
    assertEquals(2500.0, s.totalAudioMs, 1e-6)
    assertEquals(5, s.chunkCount)
  }

  @Test
  fun resamplerPreservesSineWaveFor24kAnd32kTo16k() {
    for (srcRate in intArrayOf(24_000, 32_000, 16_000)) {
      val freqHz = 440.0
      val amp = 0.5
      val srcSamples = ShortArray(srcRate) { i ->
        (sin(2.0 * PI * freqHz * i / srcRate) * amp * 32767.0).toInt().toShort()
      }
      val out = PcmResampler.resampleTo16kFloat(srcSamples, srcRate)
      assertEquals(16_000, out.size)

      // Check zero crossings approximate 2 * freqHz per second.
      var zeroCrossings = 0
      var maxAbs = 0.0f
      for (i in 1 until out.size) {
        val v = abs(out[i])
        if (v > maxAbs) maxAbs = v
        if (out[i - 1] <= 0.0f && out[i] > 0.0f) {
          zeroCrossings++
        }
      }
      assertTrue("srcRate=$srcRate crossings=$zeroCrossings", abs(zeroCrossings - 440) <= 2)
      assertTrue("srcRate=$srcRate peak=$maxAbs", abs(maxAbs - amp.toFloat()) < 0.02f)
    }
  }

  @Test
  fun resamplerEmptyAndRms() {
    assertEquals(0, PcmResampler.resampleTo16kFloat(ShortArray(0), 24_000).size)
    assertEquals(0.0, PcmResampler.computeRms(ShortArray(0)), 1e-9)
    val dc = ShortArray(100) { 16384 }
    assertEquals(0.5, PcmResampler.computeRms(dc), 1e-4)
  }

  @Test
  fun wordOverlapStatsHandlesPunctuationAndFrequencyCap() {
    val (hits, total) = PcmResampler.wordOverlapStats(
      expected = "The quick brown fox jumps over the lazy dog.",
      actual = "the quick brown fox jumped over lazy dog",
    )
    assertEquals(9, total)
    assertEquals(7, hits)

    // Repeating a single word must not inflate recall.
    val (repHits, repTotal) = PcmResampler.wordOverlapStats(
      expected = "one two three",
      actual = "one one one one",
    )
    assertEquals(3, repTotal)
    assertEquals(1, repHits)
  }

  @Test
  fun procMemoryParsesVmHwmAndVmRss() {
    val sample = """
      Name:   siren.testapp
      VmPeak:   512000 kB
      VmHWM:    384120 kB
      VmRSS:    291456 kB
    """.trimIndent()
    assertEquals(384120L to 291456L, ProcMemory.parseStatusText(sample))
    assertEquals(-1L to -1L, ProcMemory.parseStatusText("Name: empty\n"))
  }
}
