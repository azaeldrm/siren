// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import dev.azaeldrm.siren.bench.state.BenchClock
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private class LocalFakeClock(private var nowNs: Long = 0L) : BenchClock {
  override fun wallTimeMs(): Long = nowNs / 1_000_000L
  override fun nanoTime(): Long = nowNs
  override fun elapsedRealtimeMs(): Long = nowNs / 1_000_000L
  override fun uptimeMillis(): Long = nowNs / 1_000_000L

  fun advanceMs(ms: Long) {
    nowNs += ms * 1_000_000L
  }
}

class SilentAudioSinkTest {
  @Test(expected = IllegalArgumentException::class)
  fun openRejectsZeroSampleRate() {
    SilentAudioSink(LocalFakeClock()).open(0)
  }

  @Test(expected = IllegalArgumentException::class)
  fun openRejectsNegativeSampleRate() {
    SilentAudioSink(LocalFakeClock()).open(-24_000)
  }

  @Test
  fun headAdvancesWhilePlayingAndClampsWithUnderrun() {
    val clock = LocalFakeClock()
    val sink = SilentAudioSink(clock)
    sink.open(24_000)

    sink.write(ShortArray(2_400)) // 100 ms
    assertEquals(0L, sink.playbackHeadFrames())
    assertFalse(sink.isPlaying)

    sink.play()
    assertTrue(sink.isPlaying)

    clock.advanceMs(50)
    assertEquals(1_200L, sink.playbackHeadFrames())
    assertEquals(0, sink.underrunCount())

    clock.advanceMs(50) // exact end of buffer (100 ms)
    assertEquals(2_400L, sink.playbackHeadFrames())
    assertEquals(0, sink.underrunCount())

    clock.advanceMs(25) // strictly past end -> underrun
    assertEquals(2_400L, sink.playbackHeadFrames())
    assertEquals(1, sink.underrunCount())

    // Repeated reads while starved do not double-count the same starvation event.
    clock.advanceMs(50)
    assertEquals(2_400L, sink.playbackHeadFrames())
    assertEquals(1, sink.underrunCount())
  }

  @Test
  fun pauseFreezesHeadWithoutCountingUnderrunAndResumesFromFrozenPosition() {
    val clock = LocalFakeClock()
    val sink = SilentAudioSink(clock)
    sink.open(32_000)
    sink.write(ShortArray(3_200)) // 100 ms

    sink.play()
    clock.advanceMs(40)
    sink.pause()
    assertFalse(sink.isPlaying)
    assertEquals(1_280L, sink.playbackHeadFrames())

    clock.advanceMs(10_000) // long pause
    assertEquals(1_280L, sink.playbackHeadFrames())
    assertEquals(0, sink.underrunCount())

    sink.play()
    assertTrue(sink.isPlaying)
    clock.advanceMs(30)
    assertEquals(2_240L, sink.playbackHeadFrames())
    assertEquals(0, sink.underrunCount())
  }

  @Test
  fun stopFlushAndReopenResetStateCleanly() {
    val clock = LocalFakeClock()
    val sink = SilentAudioSink(clock)
    sink.open(24_000)
    sink.setVolume(0.4f)
    sink.write(ShortArray(2_400))
    sink.play()
    clock.advanceMs(50)
    assertEquals(1_200L, sink.playbackHeadFrames())

    sink.stop()
    assertFalse(sink.isPlaying)
    assertEquals(0L, sink.writtenFrames)
    assertEquals(0L, sink.playbackHeadFrames())

    sink.write(ShortArray(2_400))
    sink.play()
    clock.advanceMs(25)
    sink.flush()
    assertFalse(sink.isPlaying)
    assertEquals(0L, sink.writtenFrames)
    assertEquals(0L, sink.playbackHeadFrames())

    // Reopen at a new sample rate cleanly reconfigures while preserving clamped volume.
    sink.open(32_000)
    assertEquals(32_000, sink.sampleRate)
    assertEquals(0.4f, sink.volume, 1e-6f)
    sink.write(ShortArray(3_200))
    sink.play()
    clock.advanceMs(50)
    assertEquals(1_600L, sink.playbackHeadFrames())

    sink.close()
    assertTrue(sink.isClosed)
  }

  @Test
  fun setVolumeClampsToUnitRange() {
    val sink = SilentAudioSink(LocalFakeClock())
    sink.setVolume(-1.5f)
    assertEquals(0.0f, sink.volume, 1e-6f)
    sink.setVolume(2.5f)
    assertEquals(1.0f, sink.volume, 1e-6f)
    sink.setVolume(0.25f)
    assertEquals(0.25f, sink.volume, 1e-6f)
  }
}
