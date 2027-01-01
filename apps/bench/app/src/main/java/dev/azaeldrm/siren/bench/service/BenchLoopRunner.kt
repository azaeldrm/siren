// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.service

import dev.azaeldrm.siren.ErrorKind
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.bench.audio.AudioFocusController
import dev.azaeldrm.siren.bench.audio.AudioSink
import dev.azaeldrm.siren.bench.audio.BecomingNoisyMonitor
import dev.azaeldrm.siren.bench.audio.StreamingAudioPlayer
import dev.azaeldrm.siren.bench.state.BenchClock
import dev.azaeldrm.siren.bench.state.BenchEngine
import dev.azaeldrm.siren.bench.state.BenchError
import dev.azaeldrm.siren.bench.state.BenchTimings
import dev.azaeldrm.siren.bench.state.LoopProgress
import dev.azaeldrm.siren.bench.state.LoopRequest
import dev.azaeldrm.siren.bench.state.LoopRunCallbacks
import dev.azaeldrm.siren.bench.state.LoopRunSummary
import dev.azaeldrm.siren.bench.state.SpeakRequest
import dev.azaeldrm.siren.bench.state.SpeakRunCallbacks
import dev.azaeldrm.siren.bench.state.SystemBenchClock
import dev.azaeldrm.siren.bench.state.TelemetryReader
import dev.azaeldrm.siren.bench.state.TextRange
import dev.azaeldrm.siren.bench.util.JsonlFormatter
import dev.azaeldrm.siren.nextJob

/**
 * Pure-Kotlin execution runner for single `speak()` calls and continuous two-minute loops.
 *
 * Contains zero `android.app.Service` dependencies so all coordination, gap accounting, focus
 * callbacks, sleep pacing, and JSONL privacy invariants can be verified in host JVM tests.
 */
class BenchLoopRunner(
  private val sinkFactory: (silent: Boolean) -> AudioSink,
  private val focusFactory: (silent: Boolean) -> AudioFocusController,
  private val noisyFactory: (silent: Boolean) -> BecomingNoisyMonitor,
  private val telemetryReader: TelemetryReader,
  private val clock: BenchClock = SystemBenchClock,
  private val jsonlSink: (String) -> Unit = {},
  private val sleepFn: (Long) -> Unit = { Thread.sleep(it) },
) {
  private val lock = Any()
  private var runSeq: Long = 0L
  private var cancelledUpToSeq: Long = 0L
  private var stopRequested: Boolean = false
  private var stopReason: String? = null
  private var activeEngine: BenchEngine? = null
  private var activeJobId: Long = 0L
  private var activePlayer: StreamingAudioPlayer? = null

  /** Reserves a monotonic run token synchronously before dispatching onto a worker thread. */
  fun prepareRun(): Long = synchronized(lock) {
    ++runSeq
  }

  /** Executes a single synthesis and playback request synchronously on the calling thread. */
  fun runSpeak(
    request: SpeakRequest,
    callbacks: SpeakRunCallbacks,
    runToken: Long = prepareRun(),
  ) {
    val player = StreamingAudioPlayer(
      sink = sinkFactory(request.silent),
      focusController = focusFactory(request.silent),
      noisyMonitor = noisyFactory(request.silent),
      clock = clock,
      onRangeChanged = callbacks::onTextRange,
      onAutoPause = { request.engine.yieldHardware(AUTO_YIELD_TIMEOUT_MS) },
      onAutoStop = { request.engine.cancel(request.options.job) },
    )

    val preCancelled = synchronized(lock) {
      if (runToken <= cancelledUpToSeq) {
        true
      } else {
        stopRequested = false
        stopReason = null
        activeEngine = request.engine
        activeJobId = request.options.job
        activePlayer = player
        false
      }
    }
    if (preCancelled) {
      runCatching { player.close() }
      callbacks.onCancelled(null)
      return
    }

    try {
      player.beginUtterance(resetPlayhead = false)
      val res = request.engine.speak(request.text, request.options) { chunk ->
        player.onChunk(chunk)
      }
      player.finishUtterance()
      if (!request.silent) {
        player.drain(sleepFn = sleepFn)
      }
      val gap = player.snapshot()
      val telemetry = telemetryReader.read()
      val audioMs = resolveAudioMs(gap.totalAudioMs, res.samples, request.engine.model.sampleRate)
      val timings = BenchTimings(
        route = res.route,
        fallbacks = res.fallbacks,
        unknownSymbols = res.unknownSymbols,
        loadMs = 0.0,
        firstAudioMs = res.firstOutputMs,
        totalMs = res.totalMs,
        cpuMs = res.cpuMs,
        audioMs = audioMs,
        samples = res.samples,
        gapCount = gap.gapCount,
        totalGapMs = gap.totalGapMs,
        maxGapMs = gap.maxGapMs,
      )
      if (res.stopped) {
        callbacks.onCancelled(timings)
        return
      }
      val voiceId = request.options.voice ?: request.engine.model.defaultVoice
      jsonlSink(
        JsonlFormatter.formatSpeakLine(
          timestampMs = clock.wallTimeMs(),
          modelId = request.engine.model.id,
          modelFamily = request.engine.model.family,
          sampleRate = request.engine.model.sampleRate,
          voiceId = voiceId,
          speed = request.options.speed,
          silent = request.silent,
          timings = timings,
          telemetry = telemetry,
        ),
      )
      callbacks.onCompleted(timings, res.route)
    } catch (e: SirenException) {
      if (e.kind == ErrorKind.CANCELLED) {
        val gap = player.snapshot()
        val partial = e.partialResult?.let { p ->
          BenchTimings(
            route = p.route,
            fallbacks = p.fallbacks,
            unknownSymbols = p.unknownSymbols,
            loadMs = 0.0,
            firstAudioMs = p.firstOutputMs,
            totalMs = p.totalMs,
            cpuMs = p.cpuMs,
            audioMs = resolveAudioMs(gap.totalAudioMs, p.samples, request.engine.model.sampleRate),
            samples = p.samples,
            gapCount = gap.gapCount,
            totalGapMs = gap.totalGapMs,
            maxGapMs = gap.maxGapMs,
          )
        }
        callbacks.onCancelled(partial)
      } else {
        callbacks.onError(BenchError(e.kind.name, e.detail.ifBlank { e.kind.name }))
      }
    } catch (t: Throwable) {
      val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
      callbacks.onError(BenchError("SPEAK", msg))
    } finally {
      clearActive(player)
      runCatching { player.close() }
    }
  }

  /**
   * Executes a continuous or reading-pace loop synchronously on the calling thread.
   *
   * Returns the final [LoopRunSummary] after emitting per-iteration `loop_iter` lines and the
   * final `loop_summary` line to [jsonlSink]. Zero spoken text is ever emitted.
   */
  fun runLoop(
    request: LoopRequest,
    runId: String,
    callbacks: LoopRunCallbacks,
    runToken: Long = prepareRun(),
  ): LoopRunSummary {
    val model = request.engine.model
    val targetMs = request.durationSecs.coerceAtLeast(1) * 1000L
    val paceMs = request.readingPaceSecs.coerceAtLeast(0) * 1000L
    val startElapsed = clock.elapsedRealtimeMs()
    val startUptime = clock.uptimeMillis()
    val telemetryStart = telemetryReader.read()

    var lastRange: TextRange? = null
    val player = StreamingAudioPlayer(
      sink = sinkFactory(request.silent),
      focusController = focusFactory(request.silent),
      noisyMonitor = noisyFactory(request.silent),
      clock = clock,
      onRangeChanged = { range -> lastRange = range },
      onAutoPause = { request.engine.yieldHardware(AUTO_YIELD_TIMEOUT_MS) },
      onAutoStop = {
        val (engine, jobId) = synchronized(lock) {
          stopRequested = true
          stopReason = STOP_REASON_FOCUS_LOSS
          activeEngine to activeJobId
        }
        if (engine != null && jobId != 0L) {
          runCatching { engine.cancel(jobId) }
        }
      },
    )

    val preCancelled = synchronized(lock) {
      if (runToken <= cancelledUpToSeq) {
        true
      } else {
        stopRequested = false
        stopReason = null
        activeEngine = request.engine
        activeJobId = 0L
        activePlayer = player
        false
      }
    }
    if (preCancelled) {
      runCatching { player.close() }
      val endElapsed = clock.elapsedRealtimeMs()
      val endUptime = clock.uptimeMillis()
      val reason = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
      val cancelledSummary = LoopRunSummary(
        runId = runId,
        modelId = model.id,
        modelFamily = model.family,
        sampleRate = model.sampleRate,
        routeRequested = request.routeRequested.name,
        routeUsed = request.routeRequested.name,
        silent = request.silent,
        loopSecsRequested = request.durationSecs.coerceAtLeast(1),
        readingPaceSecs = request.readingPaceSecs.coerceAtLeast(0),
        iterations = 0,
        elapsedWallMs = (endElapsed - startElapsed).coerceAtLeast(0L),
        elapsedUptimeMs = (endUptime - startUptime).coerceAtLeast(0L),
        asleepDeltaMs = (endElapsed - endUptime) - (startElapsed - startUptime),
        gapCount = 0,
        totalGapMs = 0.0,
        maxGapMs = 0.0,
        totalAudioMs = 0.0,
        totalSamples = 0L,
        totalCpuMs = 0.0,
        lastFirstAudioMs = 0.0,
        telemetryStart = telemetryStart,
        telemetryEnd = telemetryStart,
        error = reason,
      )
      runCatching {
        jsonlSink(
          JsonlFormatter.formatLoopSummaryLine(
            timestampMs = clock.wallTimeMs(),
            summary = cancelledSummary,
          ),
        )
      }
      if (reason == STOP_REASON_FOCUS_LOSS) {
        callbacks.onError(BenchError(STOP_REASON_FOCUS_LOSS, "Loop stopped due to permanent audio focus loss"))
      } else {
        callbacks.onCompleted(cancelledSummary)
      }
      return cancelledSummary
    }

    var iterations = 0
    var totalSamples = 0L
    var totalAudioMsFallback = 0.0
    var totalCpuMs = 0.0
    var lastFirstAudioMs = 0.0
    var routeUsed: Route = request.routeRequested
    var errorMsg: String? = null

    val finalSnap = try {
      if (paceMs == 0L) {
        player.beginUtterance(resetPlayhead = false)
      }

      while (!isStopRequested()) {
        val elapsedBefore = (clock.elapsedRealtimeMs() - startElapsed).coerceAtLeast(0L)
        if (elapsedBefore >= targetMs) break

        player.beginIteration()
        if (paceMs > 0L) {
          player.beginUtterance(resetPlayhead = true)
        }

        val jobId = nextJob()
        synchronized(lock) {
          activeJobId = jobId
        }
        if (isStopRequested()) {
          errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
          break
        }

        val options = SpeakOptions(
          voice = request.voiceId,
          speed = request.speed,
          job = jobId,
          pronunciationRules = request.pronunciationRules,
        )

        val res = try {
          request.engine.speak(request.text, options) { chunk ->
            player.onChunk(chunk)
          }
        } catch (e: SirenException) {
          if (e.kind == ErrorKind.CANCELLED || isStopRequested()) {
            errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
            break
          }
          errorMsg = "${e.kind.name}: ${e.detail.ifBlank { e.kind.name }}"
          break
        } catch (t: Throwable) {
          if (isStopRequested()) {
            errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
            break
          }
          errorMsg = "${t::class.java.simpleName}: ${t.message ?: "loop failed"}"
          break
        }

        if (res.stopped || isStopRequested()) {
          errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
          break
        }

        player.finishUtterance()
        if (paceMs > 0L && !request.silent) {
          player.drain(sleepFn = sleepFn)
        }
        val iterSnap = player.snapshotIteration()
        val snap = player.snapshot()
        val iterTelemetry = telemetryReader.read()
        val iterAudioMs = if (model.sampleRate > 0) {
          res.samples.toDouble() * 1000.0 / model.sampleRate.toDouble()
        } else {
          0.0
        }
        iterations++
        totalSamples += res.samples
        totalAudioMsFallback += iterAudioMs
        totalCpuMs += res.cpuMs
        lastFirstAudioMs = res.firstOutputMs
        routeUsed = res.route

        val iterTimings = BenchTimings(
          route = res.route,
          fallbacks = res.fallbacks,
          unknownSymbols = res.unknownSymbols,
          loadMs = 0.0,
          firstAudioMs = res.firstOutputMs,
          totalMs = res.totalMs,
          cpuMs = res.cpuMs,
          audioMs = iterAudioMs,
          samples = res.samples,
          gapCount = iterSnap.gapCount,
          totalGapMs = iterSnap.totalGapMs,
          maxGapMs = iterSnap.maxGapMs,
        )

        jsonlSink(
          JsonlFormatter.formatLoopIterationLine(
            runId = runId,
            timestampMs = clock.wallTimeMs(),
            iteration = iterations,
            modelId = model.id,
            modelFamily = model.family,
            sampleRate = model.sampleRate,
            silent = request.silent,
            timings = iterTimings,
            telemetry = iterTelemetry,
          ),
        )

        val nowElapsed = clock.elapsedRealtimeMs()
        val nowUptime = clock.uptimeMillis()
        val elapsedMs = (nowElapsed - startElapsed).coerceAtLeast(0L)
        val asleepDeltaMs = (nowElapsed - nowUptime) - (startElapsed - startUptime)
        val progress = LoopProgress(
          runId = runId,
          iterations = iterations,
          elapsedMs = elapsedMs,
          targetSecs = request.durationSecs.coerceAtLeast(1),
          readingPaceSecs = request.readingPaceSecs.coerceAtLeast(0),
          silent = request.silent,
          routeUsed = routeUsed,
          gapCount = snap.gapCount,
          totalGapMs = snap.totalGapMs,
          maxGapMs = snap.maxGapMs,
          asleepDeltaMs = asleepDeltaMs,
          lastFirstAudioMs = res.firstOutputMs,
          lastTotalMs = res.totalMs,
        )
        callbacks.onProgress(progress, lastRange)

        if (paceMs > 0L) {
          val wakeTargetMs = minOf(targetMs, iterations.toLong() * paceMs)
          sleepUntil(startElapsed + wakeTargetMs)
        }
      }
      if (errorMsg == null && isStopRequested()) {
        errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
      }
      player.snapshot()
    } catch (e: SirenException) {
      if (e.kind == ErrorKind.CANCELLED || isStopRequested()) {
        errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
      } else {
        errorMsg = "${e.kind.name}: ${e.detail.ifBlank { e.kind.name }}"
      }
      runCatching { player.snapshot() }.getOrDefault(
        dev.azaeldrm.siren.bench.audio.GapMetrics(0, 0.0, 0.0, 0.0, 0, 0),
      )
    } catch (t: Throwable) {
      if (isStopRequested()) {
        errorMsg = synchronized(lock) { stopReason ?: STOP_REASON_CANCELLED }
      } else {
        errorMsg = "${t::class.java.simpleName}: ${t.message ?: "loop failed"}"
      }
      runCatching { player.snapshot() }.getOrDefault(
        dev.azaeldrm.siren.bench.audio.GapMetrics(0, 0.0, 0.0, 0.0, 0, 0),
      )
    } finally {
      clearActive(player)
      runCatching { player.close() }
    }

    val endElapsed = clock.elapsedRealtimeMs()
    val endUptime = clock.uptimeMillis()
    val elapsedWallMs = (endElapsed - startElapsed).coerceAtLeast(0L)
    val elapsedUptimeMs = (endUptime - startUptime).coerceAtLeast(0L)
    val asleepDeltaMs = (endElapsed - endUptime) - (startElapsed - startUptime)
    val telemetryEnd = runCatching { telemetryReader.read() }.getOrDefault(telemetryStart)
    val totalAudioMs = if (finalSnap.totalAudioMs > 0.0) finalSnap.totalAudioMs else totalAudioMsFallback

    var summary = LoopRunSummary(
      runId = runId,
      modelId = model.id,
      modelFamily = model.family,
      sampleRate = model.sampleRate,
      routeRequested = request.routeRequested.name,
      routeUsed = routeUsed.name,
      silent = request.silent,
      loopSecsRequested = request.durationSecs.coerceAtLeast(1),
      readingPaceSecs = request.readingPaceSecs.coerceAtLeast(0),
      iterations = iterations,
      elapsedWallMs = elapsedWallMs,
      elapsedUptimeMs = elapsedUptimeMs,
      asleepDeltaMs = asleepDeltaMs,
      gapCount = finalSnap.gapCount,
      totalGapMs = finalSnap.totalGapMs,
      maxGapMs = finalSnap.maxGapMs,
      totalAudioMs = totalAudioMs,
      totalSamples = totalSamples,
      totalCpuMs = totalCpuMs,
      lastFirstAudioMs = lastFirstAudioMs,
      telemetryStart = telemetryStart,
      telemetryEnd = telemetryEnd,
      error = errorMsg,
    )

    runCatching {
      jsonlSink(
        JsonlFormatter.formatLoopSummaryLine(
          timestampMs = clock.wallTimeMs(),
          summary = summary,
        ),
      )
    }.onFailure { t ->
      if (errorMsg == null) {
        errorMsg = "${t::class.java.simpleName}: ${t.message ?: "summary write failed"}"
        summary = summary.copy(error = errorMsg)
      }
    }

    when {
      errorMsg == null || errorMsg == STOP_REASON_CANCELLED -> callbacks.onCompleted(summary)
      errorMsg == STOP_REASON_FOCUS_LOSS -> callbacks.onError(
        BenchError(STOP_REASON_FOCUS_LOSS, "Loop stopped due to permanent audio focus loss"),
      )
      else -> callbacks.onError(BenchError("LOOP", errorMsg))
    }
    return summary
  }

  /** Signals cancellation to any running speak/loop, cancels the engine job, and stops playback. */
  fun stop() {
    val engine: BenchEngine?
    val jobId: Long
    val player: StreamingAudioPlayer?
    synchronized(lock) {
      stopRequested = true
      cancelledUpToSeq = maxOf(cancelledUpToSeq, runSeq)
      if (stopReason == null) {
        stopReason = STOP_REASON_CANCELLED
      }
      engine = activeEngine
      jobId = activeJobId
      player = activePlayer
    }
    if (engine != null && jobId != 0L) {
      runCatching { engine.cancel(jobId) }
    }
    player?.let { runCatching { it.stop() } }
  }

  /** Pauses active playback and yields hardware accelerators on [engine]. */
  fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean {
    val player = synchronized(lock) { activePlayer }
    player?.pause()
    return engine.yieldHardware(timeoutMs)
  }

  /** Resumes active playback and restores hardware accelerators on [engine]. */
  fun resume(engine: BenchEngine) {
    val player = synchronized(lock) { activePlayer }
    player?.resume()
    engine.resumeHardware()
  }

  private fun sleepUntil(targetElapsedMs: Long) {
    while (!isStopRequested()) {
      val remaining = targetElapsedMs - clock.elapsedRealtimeMs()
      if (remaining <= 0L) return
      sleepFn(minOf(remaining, SLEEP_CHUNK_MS))
    }
  }

  private fun isStopRequested(): Boolean = synchronized(lock) { stopRequested }

  private fun clearActive(player: StreamingAudioPlayer) {
    synchronized(lock) {
      if (activePlayer === player) {
        activeEngine = null
        activeJobId = 0L
        activePlayer = null
      }
    }
  }

  private fun resolveAudioMs(gapAudioMs: Double, samples: Long, sampleRate: Int): Double {
    if (gapAudioMs > 0.0) return gapAudioMs
    if (sampleRate <= 0 || samples <= 0L) return 0.0
    return samples.toDouble() * 1000.0 / sampleRate.toDouble()
  }

  private companion object {
    const val AUTO_YIELD_TIMEOUT_MS: Int = 1000
    const val SLEEP_CHUNK_MS: Long = 250L
    const val STOP_REASON_CANCELLED: String = "CANCELLED"
    const val STOP_REASON_FOCUS_LOSS: String = "AUDIO_FOCUS_LOSS"
  }
}
