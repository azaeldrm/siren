// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import dev.azaeldrm.siren.AudioChunk
import dev.azaeldrm.siren.bench.state.BenchClock
import dev.azaeldrm.siren.bench.state.TextRange
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

private class FakeClock(private var nowNs: Long = 0L) : BenchClock {
  override fun wallTimeMs(): Long = nowNs / 1_000_000L
  override fun nanoTime(): Long = nowNs
  override fun elapsedRealtimeMs(): Long = nowNs / 1_000_000L
  override fun uptimeMillis(): Long = nowNs / 1_000_000L

  fun advanceMs(ms: Long) {
    nowNs += ms * 1_000_000L
  }
}

private class SpyAudioSink(private val delegate: AudioSink) : AudioSink {
  val events: MutableList<String> = mutableListOf()
  var playCalls: Int = 0
  var pauseCalls: Int = 0
  var stopCalls: Int = 0
  var flushCalls: Int = 0
  var openCalls: MutableList<Int> = mutableListOf()
  var lastVolume: Float = 1.0f
  var extraHwUnderruns: Int = 0

  override val sampleRate: Int get() = delegate.sampleRate
  override val isPlaying: Boolean get() = delegate.isPlaying

  override fun open(sampleRate: Int) {
    events.add("open:$sampleRate")
    openCalls.add(sampleRate)
    delegate.open(sampleRate)
  }

  override fun play() {
    events.add("play")
    playCalls++
    delegate.play()
  }

  override fun pause() {
    events.add("pause")
    pauseCalls++
    delegate.pause()
  }

  override fun stop() {
    events.add("stop")
    stopCalls++
    delegate.stop()
  }

  override fun flush() {
    events.add("flush")
    flushCalls++
    delegate.flush()
  }

  override fun setVolume(gain: Float) {
    events.add("volume:$gain")
    lastVolume = gain
    delegate.setVolume(gain)
  }

  override fun write(samples: ShortArray, offset: Int, length: Int): Int {
    events.add("write:$length")
    return delegate.write(samples, offset, length)
  }

  override fun playbackHeadFrames(): Long = delegate.playbackHeadFrames()

  override fun underrunCount(): Int = delegate.underrunCount() + extraHwUnderruns

  override fun close() {
    events.add("close")
    delegate.close()
  }
}

private class FakeFocusController(
  private val grantFocus: Boolean = true,
) : AudioFocusController {
  var requestCount: Int = 0
  var abandonCount: Int = 0
  var closeCount: Int = 0
  private var listener: ((FocusEvent) -> Unit)? = null

  override fun requestFocus(listener: (FocusEvent) -> Unit): Boolean {
    requestCount++
    this.listener = listener
    return grantFocus
  }

  override fun abandonFocus() {
    abandonCount++
    listener = null
  }

  override fun close() {
    closeCount++
    abandonFocus()
  }

  fun emit(event: FocusEvent) {
    listener?.invoke(event)
  }
}

private class FakeBecomingNoisyMonitor : BecomingNoisyMonitor {
  var active: Boolean = false
  var startCount: Int = 0
  var stopCount: Int = 0
  var closeCount: Int = 0
  private var callback: (() -> Unit)? = null

  override fun start(onBecomingNoisy: () -> Unit) {
    active = true
    startCount++
    callback = onBecomingNoisy
  }

  override fun stop() {
    active = false
    stopCount++
    callback = null
  }

  override fun close() {
    closeCount++
    stop()
  }

  fun trigger() {
    callback?.invoke()
  }
}

private fun chunk(
  frames: Int,
  sampleRate: Int,
  textStart: Int = 0,
  textEnd: Int = 10,
  segment: Int = 0,
  segmentEnd: Boolean = false,
): AudioChunk = AudioChunk(
  samples = ShortArray(frames),
  sampleRate = sampleRate,
  textStart = textStart,
  textEnd = textEnd,
  segment = segment,
  segmentEnd = segmentEnd,
)

class StreamingAudioPlayerTest {
  @Test
  fun startsPlaybackRightAfterFirstChunk() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val player = StreamingAudioPlayer(sink = spy, clock = clock)

    player.beginUtterance()
    assertEquals(0, spy.playCalls)
    assertTrue(spy.events.isEmpty())

    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 12, 0)))
    assertEquals(listOf("open:24000", "write:2400", "play"), spy.events)
    assertEquals(1, spy.playCalls)

    clock.advanceMs(20)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 13, 25, 1)))
    assertEquals(1, spy.playCalls)
  }

  @Test
  fun fasterThanRealTimeStreamAt24kAnd32kProducesZeroGaps() {
    for (sampleRate in listOf(24_000, 32_000)) {
      val clock = FakeClock()
      val sink = SilentAudioSink(clock)
      val player = StreamingAudioPlayer(sink = sink, clock = clock)
      val framesPer100ms = sampleRate / 10

      player.beginUtterance()
      repeat(5) { idx ->
        assertTrue(player.onChunk(chunk(framesPer100ms, sampleRate, idx * 10, idx * 10 + 9, idx)))
        clock.advanceMs(40) // 2.5x faster than real-time
      }
      player.finishUtterance()

      val metrics = player.snapshot()
      assertEquals("rate=$sampleRate gaps", 0, metrics.gapCount)
      assertEquals("rate=$sampleRate totalGapMs", 0.0, metrics.totalGapMs, 1e-6)
      assertEquals("rate=$sampleRate maxGapMs", 0.0, metrics.maxGapMs, 1e-6)
      assertEquals("rate=$sampleRate totalAudioMs", 500.0, metrics.totalAudioMs, 1e-6)
      assertEquals("rate=$sampleRate chunkCount", 5, metrics.chunkCount)
      assertEquals("rate=$sampleRate hwUnderrunDelta", 0, metrics.hwUnderrunDelta)
    }
  }

  @Test
  fun slowedSourceCountsExactGapsAt24kAnd32k() {
    for (sampleRate in listOf(24_000, 32_000)) {
      val clock = FakeClock()
      val sink = SilentAudioSink(clock)
      val player = StreamingAudioPlayer(sink = sink, clock = clock)
      val framesPer100ms = sampleRate / 10

      player.beginUtterance()
      // Chunk 0: plays [0, 100]
      assertTrue(player.onChunk(chunk(framesPer100ms, sampleRate, 0, 5, 0)))

      // Arrive at 145 ms -> 45 ms gap! Chunk 1 plays [145, 245].
      clock.advanceMs(145)
      assertTrue(player.onChunk(chunk(framesPer100ms, sampleRate, 6, 12, 1)))

      // Arrive at 205 ms (40 ms early) -> no gap! Chunk 2 plays [245, 345].
      clock.advanceMs(60)
      assertTrue(player.onChunk(chunk(framesPer100ms, sampleRate, 13, 20, 2)))

      // Arrive at 425 ms -> 80 ms gap! Chunk 3 plays [425, 525].
      clock.advanceMs(220)
      assertTrue(player.onChunk(chunk(framesPer100ms, sampleRate, 21, 30, 3)))

      val metrics = player.snapshot()
      assertEquals("rate=$sampleRate gapCount", 2, metrics.gapCount)
      assertEquals("rate=$sampleRate totalGapMs", 125.0, metrics.totalGapMs, 1e-6)
      assertEquals("rate=$sampleRate maxGapMs", 80.0, metrics.maxGapMs, 1e-6)
      assertEquals("rate=$sampleRate totalAudioMs", 400.0, metrics.totalAudioMs, 1e-6)
      assertEquals("rate=$sampleRate chunkCount", 4, metrics.chunkCount)
      assertEquals("rate=$sampleRate hwUnderrunDelta", 2, metrics.hwUnderrunDelta)
    }
  }

  @Test
  fun hardwareUnderrunDeltaCapturedFromFakeSink() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val player = StreamingAudioPlayer(sink = spy, clock = clock)

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0)))

    // Simulate a transient hardware underrun reported by AudioTrack even though producer is fast.
    clock.advanceMs(30)
    spy.extraHwUnderruns = 2
    assertTrue(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))

    clock.advanceMs(30)
    spy.extraHwUnderruns = 5
    player.finishUtterance()

    val metrics = player.snapshot()
    assertEquals(0, metrics.gapCount)
    assertEquals(5, metrics.hwUnderrunDelta)
  }

  @Test
  fun sampleRateSwitchFrom24kTo32kReopensSinkWithAccurateDuration() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val player = StreamingAudioPlayer(sink = spy, clock = clock)

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0))) // 100 ms at 24 kHz
    clock.advanceMs(50)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0))) // 100 ms at 24 kHz

    // Switch to a 32 kHz model.
    clock.advanceMs(50)
    assertTrue(player.onChunk(chunk(3_200, 32_000, 0, 8, 0))) // 100 ms at 32 kHz
    clock.advanceMs(20)
    assertTrue(player.onChunk(chunk(6_400, 32_000, 9, 18, 1))) // 200 ms at 32 kHz

    assertEquals(listOf(24_000, 32_000), spy.openCalls)
    assertEquals(32_000, spy.sampleRate)
    assertEquals(2, spy.playCalls)

    val metrics = player.snapshot()
    assertEquals(500.0, metrics.totalAudioMs, 1e-6)
    assertEquals(4, metrics.chunkCount)
    assertEquals(0, metrics.gapCount)
  }

  @Test
  fun textRangeTracksPlaybackHeadAcrossSentencesAndPauseResume() {
    val clock = FakeClock()
    val emitted = mutableListOf<TextRange>()
    val player = StreamingAudioPlayer(
      sink = SilentAudioSink(clock),
      clock = clock,
      onRangeChanged = { emitted.add(it) },
    )

    val r0 = TextRange(0, 10, 0)
    val r1 = TextRange(11, 25, 1)
    val r2 = TextRange(26, 40, 2)

    player.beginUtterance()
    // Queue 3 sentences of 100 ms each (at 24 kHz) ahead of playback.
    assertTrue(player.onChunk(chunk(2_400, 24_000, r0.start, r0.end, r0.segment)))
    assertTrue(player.onChunk(chunk(2_400, 24_000, r1.start, r1.end, r1.segment)))
    assertTrue(player.onChunk(chunk(2_400, 24_000, r2.start, r2.end, r2.segment)))

    assertEquals(listOf(r0), emitted)
    assertEquals(r0, player.currentTextRange())

    clock.advanceMs(99)
    assertEquals(r0, player.currentTextRange())

    clock.advanceMs(1) // 100 ms -> enters sentence 1
    assertEquals(r1, player.currentTextRange())

    clock.advanceMs(40) // 140 ms -> pause inside sentence 1
    player.pause()
    clock.advanceMs(5_000) // stays on sentence 1 while paused
    assertEquals(r1, player.currentTextRange())

    player.resume()
    clock.advanceMs(59) // 199 ms of played audio -> still sentence 1
    assertEquals(r1, player.currentTextRange())

    clock.advanceMs(1) // 200 ms of played audio -> enters sentence 2
    assertEquals(r2, player.currentTextRange())
  }

  @Test
  fun pauseLongSleepAndResumeProducesZeroFalseGaps() {
    val clock = FakeClock()
    val player = StreamingAudioPlayer(sink = SilentAudioSink(clock), clock = clock)

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0))) // 100 ms

    clock.advanceMs(40)
    player.pause()

    // Long pause far longer than the buffered chunk duration.
    clock.advanceMs(60_000)
    player.resume()

    // Next chunk arrives 20 ms after resume (40 ms of chunk 0 still remaining!).
    clock.advanceMs(20)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))

    val metrics = player.snapshot()
    assertEquals(0, metrics.gapCount)
    assertEquals(0.0, metrics.totalGapMs, 1e-6)
    assertEquals(0.0, metrics.maxGapMs, 1e-6)
    assertEquals(0, metrics.hwUnderrunDelta)
    assertEquals(200.0, metrics.totalAudioMs, 1e-6)
  }

  @Test
  fun stopStopsAndFlushesSinkAbandonsFocusUnregistersNoisyAndCancelsOnChunk() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val focus = FakeFocusController()
    val noisy = FakeBecomingNoisyMonitor()
    val player = StreamingAudioPlayer(
      sink = spy,
      focusController = focus,
      noisyMonitor = noisy,
      clock = clock,
    )

    player.beginUtterance()
    assertEquals(1, focus.requestCount)
    assertTrue(noisy.active)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0)))

    player.stop()
    assertEquals(1, spy.stopCalls)
    assertEquals(1, spy.flushCalls)
    assertFalse(spy.isPlaying)
    assertEquals(1, focus.abandonCount)
    assertFalse(noisy.active)
    assertEquals(1, noisy.stopCount)
    assertNull(player.currentTextRange())

    // Subsequent onChunk must return false so synthesis cancels cleanly.
    assertFalse(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))
  }

  @Test
  fun audioFocusEventsHandleTransientDuckGainAndPermanentLoss() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val focus = FakeFocusController()
    val autoPauses = mutableListOf<String>()
    val autoStops = mutableListOf<String>()
    val player = StreamingAudioPlayer(
      sink = spy,
      focusController = focus,
      clock = clock,
      onAutoPause = { autoPauses.add(it) },
      onAutoStop = { autoStops.add(it) },
    )

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertTrue(spy.isPlaying)

    // Duck lowers volume to 0.25f and keeps playing.
    focus.emit(FocusEvent.LOSS_TRANSIENT_CAN_DUCK)
    assertEquals(0.25f, spy.lastVolume, 1e-6f)
    assertTrue(spy.isPlaying)

    // Gain restores volume to 1.0f.
    focus.emit(FocusEvent.GAIN)
    assertEquals(1.0f, spy.lastVolume, 1e-6f)
    assertTrue(spy.isPlaying)

    // Transient loss pauses and fires auto-pause.
    focus.emit(FocusEvent.LOSS_TRANSIENT)
    assertFalse(spy.isPlaying)
    assertEquals(listOf("audio_focus_transient"), autoPauses)

    // Wait while paused by transient focus loss -> no gap on gain resume.
    clock.advanceMs(5_000)
    focus.emit(FocusEvent.GAIN)
    assertEquals(1.0f, spy.lastVolume, 1e-6f)
    assertTrue(spy.isPlaying)
    assertEquals(0, player.snapshot().gapCount)

    // Permanent loss stops playback and fires auto-stop.
    focus.emit(FocusEvent.LOSS_PERMANENT)
    assertFalse(spy.isPlaying)
    assertEquals(1, spy.stopCalls)
    assertEquals(1, spy.flushCalls)
    assertEquals(listOf("audio_focus_loss"), autoStops)
    assertFalse(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))
  }

  @Test
  fun becomingNoisyPausesPlaybackAndFiresAutoPauseWithoutAutoResumeOnFocusGain() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val focus = FakeFocusController()
    val noisy = FakeBecomingNoisyMonitor()
    val autoPauses = mutableListOf<String>()
    val player = StreamingAudioPlayer(
      sink = spy,
      focusController = focus,
      noisyMonitor = noisy,
      clock = clock,
      onAutoPause = { autoPauses.add(it) },
    )

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertTrue(spy.isPlaying)

    noisy.trigger()
    assertFalse(spy.isPlaying)
    assertEquals(listOf("becoming_noisy"), autoPauses)

    // A subsequent audio focus gain must NOT blast audio out of speakers.
    focus.emit(FocusEvent.GAIN)
    assertFalse(spy.isPlaying)
  }

  @Test
  fun resetPlayheadForNewUtteranceIgnoresPacingSleepButCountsMidUtteranceGaps() {
    val clock = FakeClock()
    val sink = SilentAudioSink(clock)
    val player = StreamingAudioPlayer(sink = sink, clock = clock)

    // Utterance 1: clean faster-than-real-time (200 ms total, 0 gaps).
    player.beginUtterance(resetPlayhead = true)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    clock.advanceMs(30)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))
    player.finishUtterance()

    // Intentional 15-second reading-pace sleep between utterances.
    clock.advanceMs(15_000)

    // Utterance 2: resetPlayhead = true ignores the 15 s sleep, but still catches a 60 ms mid-utterance gap.
    player.beginUtterance(resetPlayhead = true)
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0))) // plays [0, 100]
    clock.advanceMs(160) // 60 ms gap!
    assertTrue(player.onChunk(chunk(2_400, 24_000, 11, 20, 1)))
    player.finishUtterance()

    val metrics = player.snapshot()
    assertEquals(1, metrics.gapCount)
    assertEquals(60.0, metrics.totalGapMs, 1e-6)
    assertEquals(60.0, metrics.maxGapMs, 1e-6)
    assertEquals(400.0, metrics.totalAudioMs, 1e-6)
    assertEquals(4, metrics.chunkCount)
    assertEquals(1, metrics.hwUnderrunDelta)
  }

  @Test
  fun audibleDrainWaitsUntilPlayheadReachesWrittenFramesAndAbortsOnStop() {
    val clock = FakeClock()
    val spy = SpyAudioSink(SilentAudioSink(clock))
    val player = StreamingAudioPlayer(sink = spy, clock = clock)
    val sleeps = mutableListOf<Long>()

    player.beginUtterance()
    assertTrue(player.onChunk(chunk(2_400, 24_000, 0, 10, 0))) // 100 ms of audio
    player.finishUtterance()

    player.drain(timeoutMs = 5_000L) { ms ->
      sleeps.add(ms)
      clock.advanceMs(ms)
    }

    assertEquals(2_400L, spy.playbackHeadFrames())
    assertTrue("drain should have waited for buffered frames", sleeps.isNotEmpty())
    assertEquals(100L, sleeps.sum())

    // Stopping mid-drain aborts immediately without waiting for timeout.
    val stopClock = FakeClock()
    val stopSpy = SpyAudioSink(SilentAudioSink(stopClock))
    val stopPlayer = StreamingAudioPlayer(sink = stopSpy, clock = stopClock)
    var stopSleeps = 0
    stopPlayer.beginUtterance()
    assertTrue(stopPlayer.onChunk(chunk(24_000, 24_000, 0, 10, 0))) // 1000 ms
    stopPlayer.finishUtterance()
    stopPlayer.drain(timeoutMs = 5_000L) { ms ->
      stopSleeps++
      stopClock.advanceMs(ms)
      if (stopSleeps == 2) stopPlayer.stop()
    }
    assertEquals(2, stopSleeps)
  }

  @Test
  fun pacedLoopDoesNotAutoResumeAfterBecomingNoisyOrTransientFocusUntilExplicitResume() {
    // Case 1: becoming noisy during iteration 1 must stay paused in iteration 2 even across focus GAIN.
    val noisyClock = FakeClock()
    val noisySpy = SpyAudioSink(SilentAudioSink(noisyClock))
    val noisyFocus = FakeFocusController()
    val noisyMonitor = FakeBecomingNoisyMonitor()
    val noisyPlayer = StreamingAudioPlayer(
      sink = noisySpy,
      focusController = noisyFocus,
      noisyMonitor = noisyMonitor,
      clock = noisyClock,
    )

    noisyPlayer.beginUtterance(resetPlayhead = true)
    assertTrue(noisyPlayer.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertTrue(noisySpy.isPlaying)

    noisyMonitor.trigger()
    assertFalse(noisySpy.isPlaying)

    // Iteration 2 starts in paced loop.
    noisyClock.advanceMs(10_000)
    noisyPlayer.beginUtterance(resetPlayhead = true)
    assertTrue(noisyPlayer.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertFalse("must not auto-resume after becoming noisy in paced loop", noisySpy.isPlaying)

    // Focus GAIN must still not resume because noisy pause is active.
    noisyFocus.emit(FocusEvent.GAIN)
    assertFalse(noisySpy.isPlaying)

    // Explicit user resume clears noisy pause and starts playback of buffered chunk.
    noisyPlayer.resume()
    assertTrue(noisySpy.isPlaying)

    // Case 2: LOSS_TRANSIENT during iteration 1 must stay paused in iteration 2 until GAIN or resume.
    val focusClock = FakeClock()
    val focusSpy = SpyAudioSink(SilentAudioSink(focusClock))
    val focusCtrl = FakeFocusController()
    val focusPlayer = StreamingAudioPlayer(
      sink = focusSpy,
      focusController = focusCtrl,
      clock = focusClock,
    )

    focusPlayer.beginUtterance(resetPlayhead = true)
    assertTrue(focusPlayer.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertTrue(focusSpy.isPlaying)

    focusCtrl.emit(FocusEvent.LOSS_TRANSIENT)
    assertFalse(focusSpy.isPlaying)

    focusClock.advanceMs(10_000)
    focusPlayer.beginUtterance(resetPlayhead = true)
    assertTrue(focusPlayer.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    assertFalse("must not auto-resume while transient focus is lost", focusSpy.isPlaying)

    // Focus GAIN auto-resumes when only transient focus (not noisy) caused the pause.
    focusCtrl.emit(FocusEvent.GAIN)
    assertTrue(focusSpy.isPlaying)

    // If noisy happens while already paused by transient focus, GAIN must NOT auto-resume.
    val comboClock = FakeClock()
    val comboSpy = SpyAudioSink(SilentAudioSink(comboClock))
    val comboFocus = FakeFocusController()
    val comboNoisy = FakeBecomingNoisyMonitor()
    val comboPlayer = StreamingAudioPlayer(
      sink = comboSpy,
      focusController = comboFocus,
      noisyMonitor = comboNoisy,
      clock = comboClock,
    )
    comboPlayer.beginUtterance(resetPlayhead = true)
    assertTrue(comboPlayer.onChunk(chunk(2_400, 24_000, 0, 10, 0)))
    comboFocus.emit(FocusEvent.LOSS_TRANSIENT)
    comboNoisy.trigger()
    comboFocus.emit(FocusEvent.GAIN)
    assertFalse("GAIN must not auto-resume if noisy occurred while paused", comboSpy.isPlaying)
  }

  @Test
  fun gapCounterRebaselinesWhenHardwareUnderrunsResetLower() {
    val counter = PlaybackGapCounter()
    counter.recordHardwareUnderruns(0)
    counter.recordHardwareUnderruns(3)
    assertEquals(3, counter.snapshot().hwUnderrunDelta)

    // Simulate a sink reset dropping reported underruns back to 0, then climbing to 2.
    counter.recordHardwareUnderruns(0)
    counter.recordHardwareUnderruns(2)
    assertEquals(5, counter.snapshot().hwUnderrunDelta)
  }
}
