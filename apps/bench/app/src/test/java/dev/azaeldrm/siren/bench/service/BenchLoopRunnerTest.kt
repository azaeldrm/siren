// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.service

import dev.azaeldrm.siren.AudioChunk
import dev.azaeldrm.siren.ErrorKind
import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SpeakListener
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.SpeakResult
import dev.azaeldrm.siren.Voice
import dev.azaeldrm.siren.bench.audio.AudioFocusController
import dev.azaeldrm.siren.bench.audio.BecomingNoisyMonitor
import dev.azaeldrm.siren.bench.audio.FocusEvent
import dev.azaeldrm.siren.bench.audio.SilentAudioSink
import dev.azaeldrm.siren.bench.state.BenchClock
import dev.azaeldrm.siren.bench.state.BenchEngine
import dev.azaeldrm.siren.bench.state.BenchError
import dev.azaeldrm.siren.bench.state.BenchPhase
import dev.azaeldrm.siren.bench.state.BenchTimings
import dev.azaeldrm.siren.bench.state.DeviceTelemetry
import dev.azaeldrm.siren.bench.state.LoopProgress
import dev.azaeldrm.siren.bench.state.LoopRequest
import dev.azaeldrm.siren.bench.state.LoopRunCallbacks
import dev.azaeldrm.siren.bench.state.LoopRunSummary
import dev.azaeldrm.siren.bench.state.SpeakRequest
import dev.azaeldrm.siren.bench.state.SpeakRunCallbacks
import dev.azaeldrm.siren.bench.state.TelemetryReader
import dev.azaeldrm.siren.bench.state.TextRange
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class BenchLoopRunnerTest {

  private class FakeClock(
    var wallMs: Long = 10_000L,
    var nanos: Long = 0L,
    var elapsedMs: Long = 0L,
    var uptimeMs: Long = 0L,
  ) : BenchClock {
    override fun wallTimeMs(): Long = wallMs
    override fun nanoTime(): Long = nanos
    override fun elapsedRealtimeMs(): Long = elapsedMs
    override fun uptimeMillis(): Long = uptimeMs

    fun advanceMs(ms: Long, asleepMs: Long = 0L) {
      nanos += ms * 1_000_000L
      wallMs += ms
      elapsedMs += ms
      uptimeMs += (ms - asleepMs).coerceAtLeast(0L)
    }
  }

  private class FakeFocus : AudioFocusController {
    private var listener: ((FocusEvent) -> Unit)? = null
    override fun requestFocus(listener: (FocusEvent) -> Unit): Boolean {
      this.listener = listener
      return true
    }

    override fun abandonFocus() {
      listener = null
    }

    override fun close() = abandonFocus()

    fun emit(event: FocusEvent) {
      listener?.invoke(event)
    }
  }

  private class FakeNoisy : BecomingNoisyMonitor {
    private var callback: (() -> Unit)? = null
    override fun start(onBecomingNoisy: () -> Unit) {
      callback = onBecomingNoisy
    }

    override fun stop() {
      callback = null
    }

    override fun close() = stop()

    fun trigger() {
      callback?.invoke()
    }
  }

  private class FakeEngine(
    override val model: ModelInfo = ModelInfo(
      id = "test-model",
      name = "Test Model",
      family = "fam-a",
      license = "MIT",
      memoryBytes = 0L,
      sampleRate = 24_000,
      minSpeed = 0.5f,
      maxSpeed = 2.0f,
      voiceCount = 1,
      defaultVoice = "v1",
    ),
    override val route: Route = Route.CPU,
    override val voices: List<Voice> = listOf(Voice("v1", "Voice One", "en-US")),
    private val speakFn: (String, SpeakOptions, SpeakListener) -> SpeakResult,
  ) : BenchEngine {
    val cancelledJobs = mutableListOf<Long>()
    val yieldTimeouts = mutableListOf<Int>()
    var resumeCalls = 0
    var yieldReturn = true

    override fun speak(text: String, options: SpeakOptions, listener: SpeakListener): SpeakResult =
      speakFn(text, options, listener)

    override fun cancel(job: Long) {
      synchronized(cancelledJobs) { cancelledJobs.add(job) }
    }

    override fun yieldHardware(timeoutMs: Int): Boolean {
      synchronized(yieldTimeouts) { yieldTimeouts.add(timeoutMs) }
      return yieldReturn
    }

    override fun resumeHardware() {
      resumeCalls++
    }

    override fun close() = Unit
  }

  private fun telemetry(memMb: Double = 96.0, heat: Int = 0, battery: Int = 85) =
    DeviceTelemetry(
      memoryMb = memMb,
      vmHwmKb = 100_000L,
      vmRssKb = 98_304L,
      thermalStatus = heat,
      batteryPercent = battery,
      charging = true,
      screenOn = false,
    )

  @Test
  fun singleSpeakEmitsRangeTimingsAndPrivateJsonl() {
    val canary = "CANARY_SECRET_PHRASE_42"
    val clock = FakeClock()
    val lines = mutableListOf<String>()
    val ranges = mutableListOf<TextRange>()
    var completedTimings: BenchTimings? = null
    var completedRoute: Route? = null
    var runError: BenchError? = null

    val engine = FakeEngine { text, _, listener ->
      assertTrue(text.contains(canary))
      val chunkFrames = 2_400 // 100ms at 24kHz
      // Chunk 0 covers [0ms, 100ms), head is at 0ms -> emits range 0..10.
      assertTrue(listener.onAudio(AudioChunk(ShortArray(chunkFrames), 24_000, 0, 10, 0, true)))
      // Advance 50ms: chunk 1 buffered while chunk 0 is still playing -> 0 gaps, range stays 0..10.
      clock.advanceMs(50)
      assertTrue(listener.onAudio(AudioChunk(ShortArray(chunkFrames), 24_000, 11, text.length, 1, true)))
      // Advance 60ms (total 110ms): head is now inside chunk 1 while chunk 1 covers [100ms, 200ms) -> 0 gaps, emits 11..length.
      clock.advanceMs(60)
      assertTrue(listener.onAudio(AudioChunk(ShortArray(chunkFrames), 24_000, 11, text.length, 1, true)))
      SpeakResult(job = 7L, route = Route.NPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 12.0, totalMs = 110.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 7_200L, cpuMs = 25.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
      jsonlSink = { lines.add(it) },
    )

    runner.runSpeak(
      request = SpeakRequest(engine, canary, SpeakOptions(voice = "v1", speed = 1.0f, job = 7L), silent = true),
      callbacks = object : SpeakRunCallbacks {
        override fun onTextRange(range: TextRange) {
          ranges.add(range)
        }

        override fun onCompleted(timings: BenchTimings, activeRoute: Route) {
          completedTimings = timings
          completedRoute = activeRoute
        }

        override fun onError(error: BenchError) {
          runError = error
        }

        override fun onCancelled(partialTimings: BenchTimings?) = fail("unexpected cancel")
      },
    )

    assertNull(runError)
    assertEquals(Route.NPU, completedRoute)
    assertEquals(listOf(TextRange(0, 10, 0), TextRange(11, canary.length, 1)), ranges)
    assertNotNull(completedTimings)
    assertEquals(0, completedTimings!!.gapCount)
    assertEquals(300.0, completedTimings!!.audioMs, 1e-6)
    assertEquals(1, lines.size)
    assertFalse(lines[0].contains('\n'))
    assertTrue(lines[0].contains("\"type\":\"speak\""))
    assertFalse("JSONL must never contain spoken text", lines[0].contains(canary))
  }

  @Test
  fun giveWayPausesPlayerAndYieldsEngineAndResumeRestoresBoth() {
    val clock = FakeClock()
    var lastSink: SilentAudioSink? = null
    lateinit var runner: BenchLoopRunner
    var pausedInsideSpeak = false
    var resumedInsideSpeak = false

    lateinit var engine: FakeEngine
    engine = FakeEngine { text, _, listener ->
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, false)))
      val yielded = runner.giveWay(engine, 750)
      assertTrue(yielded)
      pausedInsideSpeak = lastSink?.isPlaying == false
      runner.resume(engine)
      resumedInsideSpeak = lastSink?.isPlaying == true
      SpeakResult(job = 9L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 20.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 10.0)
    }

    runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock).also { lastSink = it } },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
    )

    runner.runSpeak(
      request = SpeakRequest(engine, "test sentence", SpeakOptions(job = 9L), silent = true),
      callbacks = object : SpeakRunCallbacks {
        override fun onTextRange(range: TextRange) = Unit
        override fun onCompleted(timings: BenchTimings, activeRoute: Route) = Unit
        override fun onError(error: BenchError) = fail("unexpected error: $error")
        override fun onCancelled(partialTimings: BenchTimings?) = fail("unexpected cancel")
      },
    )

    assertTrue(pausedInsideSpeak)
    assertTrue(resumedInsideSpeak)
    assertEquals(listOf(750), engine.yieldTimeouts)
    assertEquals(1, engine.resumeCalls)
  }

  @Test
  fun stopCancelsActiveJobAndInvokesOnCancelledWithoutError() {
    val clock = FakeClock()
    val started = CountDownLatch(1)
    val cancelled = CountDownLatch(1)
    var onCancelledCalled = false
    var partial: BenchTimings? = null
    var error: BenchError? = null

    val engine = FakeEngine { _, _, listener ->
      listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, 5, 0, false))
      started.countDown()
      assertTrue(cancelled.await(3, TimeUnit.SECONDS))
      throw SirenException(
        ErrorKind.CANCELLED,
        ErrorKind.CANCELLED.retryable,
        "cancelled",
      )
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
    )

    val t = Thread {
      runner.runSpeak(
        request = SpeakRequest(engine, "hello world", SpeakOptions(job = 42L), silent = true),
        callbacks = object : SpeakRunCallbacks {
          override fun onTextRange(range: TextRange) = Unit
          override fun onCompleted(timings: BenchTimings, activeRoute: Route) = fail("unexpected complete")
          override fun onError(e: BenchError) {
            error = e
          }

          override fun onCancelled(partialTimings: BenchTimings?) {
            onCancelledCalled = true
            partial = partialTimings
          }
        },
      )
    }
    t.start()
    assertTrue(started.await(3, TimeUnit.SECONDS))
    runner.stop()
    cancelled.countDown()
    t.join(3_000)

    assertNull(error)
    assertTrue(onCancelledCalled)
    // partialResult constructor is internal to android-core.
    assertNull(partial)
    assertEquals(listOf(42L), engine.cancelledJobs)
  }

  @Test
  fun becomingNoisyYieldsAndPermanentFocusLossCancels() {
    val clock = FakeClock()
    val focus = FakeFocus()
    val noisy = FakeNoisy()

    val engine = FakeEngine { text, _, listener ->
      listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, false))
      noisy.trigger()
      focus.emit(FocusEvent.LOSS_PERMANENT)
      SpeakResult(job = 1L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 10.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 5.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { focus },
      noisyFactory = { noisy },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
    )

    runner.runSpeak(
      request = SpeakRequest(engine, "quiet sample", SpeakOptions(job = 101L), silent = false),
      callbacks = object : SpeakRunCallbacks {
        override fun onTextRange(range: TextRange) = Unit
        override fun onCompleted(timings: BenchTimings, activeRoute: Route) = Unit
        override fun onError(error: BenchError) = fail("unexpected error: $error")
        override fun onCancelled(partialTimings: BenchTimings?) = Unit
      },
    )

    assertEquals(listOf(1000), engine.yieldTimeouts)
    assertEquals(listOf(101L), engine.cancelledJobs)
  }

  @Test
  fun nonstopLoopCountsZeroGapsFastAndExactGapsSlowAndRecordsAsleepDelta() {
    val canary = "CANARY_SECRET_PHRASE_42"

    // Fast source: 100ms chunks every 40ms across 120s? Use 1s chunk every 250ms -> 4x RT across 120s.
    val fastClock = FakeClock()
    val fastLines = mutableListOf<String>()
    val fastProgress = mutableListOf<LoopProgress>()
    var fastCompleted: LoopRunSummary? = null

    val fastEngine = FakeEngine { text, _, listener ->
      repeat(10) { i ->
        assertTrue(listener.onAudio(AudioChunk(ShortArray(24_000), 24_000, 0, text.length, i, true)))
        fastClock.advanceMs(250, asleepMs = if (i == 0) 10L else 0L)
      }
      SpeakResult(job = 1L, route = Route.NPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 20.0, totalMs = 2_500.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 240_000L, cpuMs = 800.0)
    }

    val fastRunner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(fastClock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = fastClock,
      jsonlSink = { fastLines.add(it) },
    )

    val fastSummary = fastRunner.runLoop(
      request = LoopRequest(fastEngine, canary, "v1", 1.0f, true, Route.AUTO, 120, 0, true),
      runId = "fast-120",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) {
          fastProgress.add(progress)
        }

        override fun onCompleted(summary: LoopRunSummary) {
          fastCompleted = summary
        }

        override fun onError(error: BenchError) = fail("unexpected error: $error")
      },
    )

    assertEquals(fastSummary, fastCompleted)
    assertTrue(fastSummary.iterations >= 40)
    assertEquals(0, fastSummary.gapCount)
    assertEquals(0.0, fastSummary.totalGapMs, 1e-6)
    assertEquals(fastSummary.iterations * 10L, fastSummary.asleepDeltaMs)
    assertEquals(fastSummary.iterations, fastProgress.size)
    assertEquals(fastSummary.iterations + 1, fastLines.size)
    assertTrue(fastLines.last().contains("\"type\":\"loop_summary\""))
    for (line in fastLines) {
      assertFalse(line.contains(canary))
    }

    // Slow source: 100ms chunk, then wait 145ms (45ms gap), then 100ms chunk, then 180ms (80ms gap).
    val slowClock = FakeClock()
    val slowEngine = FakeEngine { text, _, listener ->
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, false)))
      slowClock.advanceMs(145)
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 1, false)))
      slowClock.advanceMs(180)
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 2, true)))
      slowClock.advanceMs(1_000)
      SpeakResult(job = 1L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 10.0, totalMs = 1_325.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 7_200L, cpuMs = 400.0)
    }

    val slowRunner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(slowClock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = slowClock,
    )

    val slowSummary = slowRunner.runLoop(
      request = LoopRequest(slowEngine, "slow test", "v1", 1.0f, true, Route.CPU, 1, 0, true),
      runId = "slow-1",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = Unit
        override fun onCompleted(summary: LoopRunSummary) = Unit
        override fun onError(error: BenchError) = fail("unexpected error: $error")
      },
    )

    assertEquals(1, slowSummary.iterations)
    assertEquals(2, slowSummary.gapCount)
    assertEquals(125.0, slowSummary.totalGapMs, 1e-6)
    assertEquals(80.0, slowSummary.maxGapMs, 1e-6)
  }

  @Test
  fun readingPaceLoopSleepsBetweenIterationsWithZeroFalseGaps() {
    val clock = FakeClock()
    val sleeps = mutableListOf<Long>()
    val engine = FakeEngine { text, _, listener ->
      assertTrue(listener.onAudio(AudioChunk(ShortArray(24_000), 24_000, 0, text.length, 0, true)))
      clock.advanceMs(500)
      SpeakResult(job = 1L, route = Route.NPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 10.0, totalMs = 500.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 24_000L, cpuMs = 200.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
      sleepFn = { ms ->
        sleeps.add(ms)
        clock.advanceMs(ms)
      },
    )

    val summary = runner.runLoop(
      request = LoopRequest(engine, "paced test", "v1", 1.0f, true, Route.AUTO, 60, 27, true),
      runId = "pace-60",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = Unit
        override fun onCompleted(summary: LoopRunSummary) = Unit
        override fun onError(error: BenchError) = fail("unexpected error: $error")
      },
    )

    assertEquals(3, summary.iterations)
    assertEquals(0, summary.gapCount)
    assertTrue(sleeps.isNotEmpty())
    assertTrue(sleeps.all { it <= 250L })
  }

  @Test
  fun serviceConfigParsesRoutesAndNeverIncludesSpokenText() {
    assertEquals(Route.AUTO, BenchServiceConfig.parseRoute(null))
    assertEquals(Route.AUTO, BenchServiceConfig.parseRoute("  "))
    assertEquals(Route.AUTO, BenchServiceConfig.parseRoute("auto"))
    assertEquals(Route.NPU, BenchServiceConfig.parseRoute("NPU"))
    assertEquals(Route.GPU, BenchServiceConfig.parseRoute("Gpu"))
    assertEquals(Route.CPU, BenchServiceConfig.parseRoute("cpu"))

    try {
      BenchServiceConfig.parseRoute("invalid-route")
      fail("expected IllegalArgumentException")
    } catch (_: IllegalArgumentException) {
      // expected
    }

    val text = BenchServiceConfig.notificationStatusText(BenchPhase.LOOP_RUNNING, silent = true, iterations = 4)
    assertTrue(text.contains("silent"))
    assertTrue(text.contains("4"))
    assertFalse(text.contains("CANARY_SECRET_PHRASE_42"))
    assertEquals("Idle", BenchServiceConfig.notificationStatusText(BenchPhase.IDLE, silent = false, iterations = 0))
    assertEquals("Speaking", BenchServiceConfig.notificationStatusText(BenchPhase.SPEAKING, silent = false, iterations = 0))
  }

  @Test
  fun stopBeforeStartAbortsSpeakAndLoopWithoutCallingEngine() {
    val clock = FakeClock()
    var speakCalls = 0
    val engine = FakeEngine { text, _, _ ->
      speakCalls++
      SpeakResult(job = 1L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 10.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 5.0)
    }
    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
    )

    val speakToken = runner.prepareRun()
    runner.stop()
    var speakCancelled = false
    runner.runSpeak(
      request = SpeakRequest(engine, "never spoken", SpeakOptions(job = 1L), silent = true),
      callbacks = object : SpeakRunCallbacks {
        override fun onTextRange(range: TextRange) = Unit
        override fun onCompleted(timings: BenchTimings, activeRoute: Route) = fail("must not complete")
        override fun onError(error: BenchError) = fail("must not error: $error")
        override fun onCancelled(partialTimings: BenchTimings?) {
          speakCancelled = true
        }
      },
      runToken = speakToken,
    )
    assertTrue(speakCancelled)
    assertEquals(0, speakCalls)

    val loopToken = runner.prepareRun()
    runner.stop()
    var loopSummary: LoopRunSummary? = null
    val returned = runner.runLoop(
      request = LoopRequest(engine, "never looped", "v1", 1.0f, true, Route.AUTO, 60, 0, true),
      runId = "cancelled-before-start",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = fail("must not progress")
        override fun onCompleted(summary: LoopRunSummary) {
          loopSummary = summary
        }
        override fun onError(error: BenchError) = fail("must not error: $error")
      },
      runToken = loopToken,
    )
    assertEquals(0, speakCalls)
    assertEquals(0, returned.iterations)
    assertEquals("CANCELLED", returned.error)
    assertEquals(returned, loopSummary)
  }

  @Test
  fun multiIterationLoopEmitsPerIterationGapsAndCumulativeSummary() {
    val clock = FakeClock()
    val lines = mutableListOf<String>()
    var iterCall = 0
    val engine = FakeEngine { text, _, listener ->
      iterCall++
      // Chunk 0: 100 ms of audio.
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, false)))
      if (iterCall == 1) {
        // Fast iteration: no gap.
        clock.advanceMs(30)
      } else {
        // Slow iteration 2: 160 ms elapsed on 100 ms buffer -> 60 ms gap!
        clock.advanceMs(160)
      }
      assertTrue(listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 1, true)))
      clock.advanceMs(500)
      SpeakResult(job = 1L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 10.0, totalMs = 530.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 4_800L, cpuMs = 50.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
      jsonlSink = { lines.add(it) },
      sleepFn = { ms -> clock.advanceMs(ms) },
    )

    val summary = runner.runLoop(
      request = LoopRequest(engine, "gap attribution", "v1", 1.0f, true, Route.CPU, 2, 1, true),
      runId = "iter-gap-2",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = Unit
        override fun onCompleted(summary: LoopRunSummary) = Unit
        override fun onError(error: BenchError) = fail("unexpected error: $error")
      },
    )

    assertEquals(2, summary.iterations)
    assertEquals(1, summary.gapCount)
    val iterLines = lines.filter { it.contains("\"type\":\"loop_iter\"") }
    assertEquals(2, iterLines.size)
    assertTrue("iter 1 should have gap_count=0: ${iterLines[0]}", iterLines[0].contains("\"gap_count\":0"))
    assertTrue("iter 2 should have gap_count=1: ${iterLines[1]}", iterLines[1].contains("\"gap_count\":1"))
    assertTrue("summary should have cumulative gap_count=1: ${lines.last()}", lines.last().contains("\"gap_count\":1"))
  }

  @Test
  fun loopTerminatedByPermanentFocusLossReportsError() {
    val clock = FakeClock()
    val focus = FakeFocus()
    var reportedError: BenchError? = null
    var completedCalled = false
    val engine = FakeEngine { text, _, listener ->
      listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, true))
      focus.emit(FocusEvent.LOSS_PERMANENT)
      SpeakResult(job = 9L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 20.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 10.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { focus },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
    )

    val summary = runner.runLoop(
      request = LoopRequest(engine, "focus test", "v1", 1.0f, true, Route.CPU, 60, 0, false),
      runId = "focus-loss",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = Unit
        override fun onCompleted(summary: LoopRunSummary) {
          completedCalled = true
        }
        override fun onError(error: BenchError) {
          reportedError = error
        }
      },
    )

    assertFalse(completedCalled)
    assertEquals("AUDIO_FOCUS_LOSS", summary.error)
    assertEquals("AUDIO_FOCUS_LOSS", reportedError?.code)
  }

  @Test
  fun unexpectedExceptionInsideLoopDeliversError() {
    val clock = FakeClock()
    var reportedError: BenchError? = null
    val engine = FakeEngine { text, _, listener ->
      listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, true))
      SpeakResult(job = 9L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 20.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 10.0)
    }

    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock) },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
      jsonlSink = { throw IllegalStateException("disk full") },
    )

    val summary = runner.runLoop(
      request = LoopRequest(engine, "exception test", "v1", 1.0f, true, Route.CPU, 60, 0, true),
      runId = "boom",
      callbacks = object : LoopRunCallbacks {
        override fun onProgress(progress: LoopProgress, range: TextRange?) = Unit
        override fun onCompleted(summary: LoopRunSummary) = fail("must not complete")
        override fun onError(error: BenchError) {
          reportedError = error
        }
      },
    )

    assertNotNull(reportedError)
    assertNotNull(summary.error)
    assertTrue(summary.error!!.contains("disk full"))
  }

  @Test
  fun audibleSpeakDrainsBeforeClosingPlayer() {
    val clock = FakeClock()
    var sink: SilentAudioSink? = null
    var headAtComplete = -1L
    var drainSleptMs = 0L
    val engine = FakeEngine { text, _, listener ->
      listener.onAudio(AudioChunk(ShortArray(2_400), 24_000, 0, text.length, 0, true)) // 100 ms
      SpeakResult(job = 1L, route = Route.CPU, fellBack = false, fallbackReason = null, hardwareWaitMs = 0.0, firstOutputMs = 5.0, totalMs = 10.0, stopped = false, fallbacks = 0, unknownSymbols = 0, textDone = text.length, samples = 2_400L, cpuMs = 5.0)
    }
    val runner = BenchLoopRunner(
      sinkFactory = { SilentAudioSink(clock).also { sink = it } },
      focusFactory = { FakeFocus() },
      noisyFactory = { FakeNoisy() },
      telemetryReader = TelemetryReader { telemetry() },
      clock = clock,
      sleepFn = { ms ->
        drainSleptMs += ms
        clock.advanceMs(ms)
      },
    )

    runner.runSpeak(
      request = SpeakRequest(engine, "audible", SpeakOptions(job = 55L), silent = false),
      callbacks = object : SpeakRunCallbacks {
        override fun onTextRange(range: TextRange) = Unit
        override fun onCompleted(timings: BenchTimings, activeRoute: Route) {
          headAtComplete = sink?.playbackHeadFrames() ?: -1L
        }
        override fun onError(error: BenchError) = fail("unexpected error: $error")
        override fun onCancelled(partialTimings: BenchTimings?) = fail("unexpected cancel")
      },
    )

    assertEquals(100L, drainSleptMs)
    assertEquals(2_400L, headAtComplete)
  }
}
