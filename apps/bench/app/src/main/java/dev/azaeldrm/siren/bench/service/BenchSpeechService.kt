// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Binder
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.bench.audio.AndroidAudioFocusController
import dev.azaeldrm.siren.bench.audio.AndroidBecomingNoisyMonitor
import dev.azaeldrm.siren.bench.audio.AudioTrackSink
import dev.azaeldrm.siren.bench.audio.NoOpAudioFocusController
import dev.azaeldrm.siren.bench.audio.NoOpBecomingNoisyMonitor
import dev.azaeldrm.siren.bench.audio.SilentAudioSink
import dev.azaeldrm.siren.bench.state.AndroidBenchClock
import dev.azaeldrm.siren.bench.state.AndroidTelemetryReader
import dev.azaeldrm.siren.bench.state.BenchEngine
import dev.azaeldrm.siren.bench.state.BenchError
import dev.azaeldrm.siren.bench.state.BenchPhase
import dev.azaeldrm.siren.bench.state.BenchSpeakController
import dev.azaeldrm.siren.bench.state.BenchTimings
import dev.azaeldrm.siren.bench.state.BenchUiState
import dev.azaeldrm.siren.bench.state.DeviceTelemetry
import dev.azaeldrm.siren.bench.state.LoopProgress
import dev.azaeldrm.siren.bench.state.LoopRequest
import dev.azaeldrm.siren.bench.state.LoopRunCallbacks
import dev.azaeldrm.siren.bench.state.LoopRunSummary
import dev.azaeldrm.siren.bench.state.SirenBenchEngineFactory
import dev.azaeldrm.siren.bench.state.SpeakRequest
import dev.azaeldrm.siren.bench.state.SpeakRunCallbacks
import dev.azaeldrm.siren.bench.state.TextRange
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * `mediaPlayback` foreground service owning playback, hardware yielding, and two-minute loops.
 *
 * Uses a plain system notification with a `Stop` action button.
 * Privacy invariant: never logs or displays spoken text in notifications, Logcat, or JSONL.
 */
class BenchSpeechService : Service(), BenchSpeakController {
  inner class LocalBinder : Binder() {
    fun service(): BenchSpeechService = this@BenchSpeechService
  }

  private val binder = LocalBinder()
  private val fileLock = Any()
  private val bound = AtomicBoolean(false)
  private val inForeground = AtomicBoolean(false)
  private val activeWork = AtomicBoolean(false)

  private lateinit var telemetryReader: AndroidTelemetryReader
  private lateinit var runner: BenchLoopRunner
  private lateinit var worker: ExecutorService
  private var wakeLock: PowerManager.WakeLock? = null

  @Volatile
  private var activeSilent: Boolean = false

  @Volatile
  private var activeIterations: Int = 0

  @Volatile
  var onExternalStop: (() -> Unit)? = null

  override fun onCreate() {
    super.onCreate()
    telemetryReader = AndroidTelemetryReader(this)
    runner = BenchLoopRunner(
      sinkFactory = { silent -> if (silent) SilentAudioSink(AndroidBenchClock) else AudioTrackSink() },
      focusFactory = { silent -> if (silent) NoOpAudioFocusController else AndroidAudioFocusController(this) },
      noisyFactory = { silent -> if (silent) NoOpBecomingNoisyMonitor else AndroidBecomingNoisyMonitor(this) },
      telemetryReader = telemetryReader,
      clock = AndroidBenchClock,
      jsonlSink = ::appendJsonlLine,
    )
    worker = Executors.newSingleThreadExecutor { runnable ->
      Thread(runnable, "siren-bench-worker")
    }
    ensureNotificationChannel()
  }

  override fun onBind(intent: Intent?): IBinder {
    bound.set(true)
    return binder
  }

  override fun onUnbind(intent: Intent?): Boolean {
    bound.set(false)
    return false
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    when (intent?.action) {
      BenchServiceConfig.ACTION_STOP -> {
        stop()
        releaseWakeLock()
        onExternalStop?.invoke()
        exitForeground()
        stopSelf()
      }
      BenchServiceConfig.ACTION_ENSURE_FOREGROUND -> {
        if (!inForeground.get()) {
          enterForeground(BenchPhase.SPEAKING, silent = false, iterations = 0)
        }
      }
      BenchServiceConfig.ACTION_START_LOOP -> handleAdbStartLoop(intent)
      else -> Unit
    }
    return START_NOT_STICKY
  }

  override fun startSpeak(request: SpeakRequest, callbacks: SpeakRunCallbacks) {
    if (!activeWork.compareAndSet(false, true)) {
      callbacks.onError(BenchError("BUSY", "Speech service is already running"))
      return
    }
    activeSilent = request.silent
    activeIterations = 0
    if (!enterForeground(BenchPhase.SPEAKING, request.silent, iterations = 0)) {
      activeWork.set(false)
      callbacks.onError(BenchError("SERVICE", "Unable to enter foreground playback"))
      return
    }

    val runToken = runner.prepareRun()
    acquireWakeLock()
    worker.execute {
      try {
        runner.runSpeak(
          request = request,
          runToken = runToken,
          callbacks = object : SpeakRunCallbacks {
            override fun onTextRange(range: TextRange) = callbacks.onTextRange(range)
            override fun onCompleted(timings: BenchTimings, activeRoute: dev.azaeldrm.siren.Route) =
              callbacks.onCompleted(timings, activeRoute)
            override fun onError(error: BenchError) = callbacks.onError(error)
            override fun onCancelled(partialTimings: BenchTimings?) = callbacks.onCancelled(partialTimings)
          },
        )
      } catch (t: Throwable) {
        val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
        callbacks.onError(BenchError("SPEAK", msg))
      } finally {
        releaseWakeLock()
        activeWork.set(false)
        exitForegroundAndMaybeStopSelf()
      }
    }
  }

  override fun startLoop(request: LoopRequest, callbacks: LoopRunCallbacks) {
    if (!activeWork.compareAndSet(false, true)) {
      callbacks.onError(BenchError("BUSY", "Speech service is already running"))
      return
    }
    activeSilent = request.silent
    activeIterations = 0
    if (!enterForeground(BenchPhase.LOOP_RUNNING, request.silent, iterations = 0)) {
      activeWork.set(false)
      callbacks.onError(BenchError("SERVICE", "Unable to enter foreground playback"))
      return
    }

    val runId = "ui-${NEXT_RUN_SEQ.getAndIncrement()}"
    val runToken = runner.prepareRun()
    acquireWakeLock()
    worker.execute {
      try {
        runner.runLoop(
          request = request,
          runId = runId,
          runToken = runToken,
          callbacks = object : LoopRunCallbacks {
            override fun onProgress(progress: LoopProgress, range: TextRange?) {
              acquireWakeLock()
              activeIterations = progress.iterations
              updateNotification(BenchPhase.LOOP_RUNNING, request.silent, progress.iterations)
              callbacks.onProgress(progress, range)
            }

            override fun onCompleted(summary: LoopRunSummary) = callbacks.onCompleted(summary)

            override fun onError(error: BenchError) = callbacks.onError(error)
          },
        )
      } catch (t: Throwable) {
        val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
        callbacks.onError(BenchError("LOOP", msg))
      } finally {
        releaseWakeLock()
        activeWork.set(false)
        exitForegroundAndMaybeStopSelf()
      }
    }
  }

  override fun stop() {
    runner.stop()
  }

  override fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean {
    val yielded = runner.giveWay(engine, timeoutMs)
    releaseWakeLock()
    if (inForeground.get()) {
      updateNotification(BenchPhase.YIELDED, silent = activeSilent, iterations = activeIterations)
    }
    return yielded
  }

  override fun resume(engine: BenchEngine) {
    if (activeWork.get()) {
      acquireWakeLock()
    }
    runner.resume(engine)
    if (inForeground.get()) {
      updateNotification(BenchPhase.SPEAKING, silent = activeSilent, iterations = activeIterations)
    }
  }

  override fun onDestroy() {
    runner.stop()
    worker.shutdownNow()
    releaseWakeLock()
    exitForeground()
    super.onDestroy()
  }

  private fun handleAdbStartLoop(intent: Intent) {
    val fallbackRunId = "adb-${NEXT_RUN_SEQ.getAndIncrement()}"
    val params = try {
      BenchServiceConfig.parseAdbLoopParams(
        modelDir = intent.getStringExtra(BenchServiceConfig.EXTRA_MODEL_DIR),
        route = intent.getStringExtra(BenchServiceConfig.EXTRA_ROUTE),
        loopSecs = intent.getIntExtra(BenchServiceConfig.EXTRA_LOOP_SECS, BenchServiceConfig.DEFAULT_LOOP_SECS),
        readingPaceSecs = intent.getIntExtra(
          BenchServiceConfig.EXTRA_READING_PACE_S,
          BenchServiceConfig.DEFAULT_READING_PACE_S,
        ),
        silent = intent.getBooleanExtra(BenchServiceConfig.EXTRA_SILENT, BenchServiceConfig.DEFAULT_SILENT),
        runId = intent.getStringExtra(BenchServiceConfig.EXTRA_RUN_ID),
        voice = intent.getStringExtra(BenchServiceConfig.EXTRA_VOICE),
        speed = intent.getFloatExtra(BenchServiceConfig.EXTRA_SPEED, BenchServiceConfig.DEFAULT_SPEED),
        textFile = intent.getStringExtra(BenchServiceConfig.EXTRA_TEXT_FILE),
        fallbackRunId = fallbackRunId,
      )
    } catch (t: Throwable) {
      val runId = intent.getStringExtra(BenchServiceConfig.EXTRA_RUN_ID)?.trim().takeUnless { it.isNullOrEmpty() }
        ?: fallbackRunId
      val err = "${t::class.java.simpleName}: ${t.message ?: "invalid loop parameters"}"
      completeAdbLoop(runId, errorSummary(runId, "", "AUTO", true, 0, 0, err))
      stopSelf()
      return
    }

    if (!activeWork.compareAndSet(false, true)) {
      completeAdbLoop(
        params.runId,
        errorSummary(
          params.runId,
          params.modelDir,
          params.route.name,
          params.silent,
          params.loopSecs,
          params.readingPaceSecs,
          "Speech service is already running",
        ),
      )
      return
    }

    activeSilent = params.silent
    activeIterations = 0
    if (!enterForeground(BenchPhase.LOOP_RUNNING, params.silent, iterations = 0)) {
      activeWork.set(false)
      completeAdbLoop(
        params.runId,
        errorSummary(
          params.runId,
          params.modelDir,
          params.route.name,
          params.silent,
          params.loopSecs,
          params.readingPaceSecs,
          "Unable to enter foreground playback",
        ),
      )
      stopSelf()
      return
    }

    val runToken = runner.prepareRun()
    acquireWakeLock()
    worker.execute {
      var engine: BenchEngine? = null
      var summary: LoopRunSummary? = null
      try {
        val modelDir = File(params.modelDir)
        require(params.modelDir.isNotEmpty() && modelDir.isDirectory) {
          "Model directory missing: ${params.modelDir}"
        }
        val text = if (params.textFile != null) {
          val tf = File(params.textFile)
          require(tf.isFile) { "Text file missing: ${params.textFile}" }
          tf.readText(Charsets.UTF_8).ifBlank { BenchUiState.DEFAULT_SAMPLE_TEXT }
        } else {
          BenchUiState.DEFAULT_SAMPLE_TEXT
        }

        val factory = SirenBenchEngineFactory(this)
        val loaded = factory.load(modelDir, SirenOptions(route = params.route, threads = 2, wakeLock = true))
        engine = loaded
        val clampedSpeed = if (loaded.model.maxSpeed > loaded.model.minSpeed) {
          params.speed.coerceIn(loaded.model.minSpeed, loaded.model.maxSpeed)
        } else {
          loaded.model.minSpeed
        }
        val request = LoopRequest(
          engine = loaded,
          text = text,
          voiceId = params.voice,
          speed = clampedSpeed,
          pronunciationRules = true,
          routeRequested = params.route,
          durationSecs = params.loopSecs,
          readingPaceSecs = params.readingPaceSecs,
          silent = params.silent,
        )
        summary = runner.runLoop(
          request = request,
          runId = params.runId,
          runToken = runToken,
          callbacks = object : LoopRunCallbacks {
            override fun onProgress(progress: LoopProgress, range: TextRange?) {
              acquireWakeLock()
              activeIterations = progress.iterations
              updateNotification(BenchPhase.LOOP_RUNNING, params.silent, progress.iterations)
            }

            override fun onCompleted(summary: LoopRunSummary) = Unit

            override fun onError(error: BenchError) = Unit
          },
        )
      } catch (t: Throwable) {
        val err = "${t::class.java.simpleName}: ${t.message ?: "loop failed"}"
        summary = errorSummary(
          params.runId,
          params.modelDir,
          params.route.name,
          params.silent,
          params.loopSecs,
          params.readingPaceSecs,
          err,
        )
      } finally {
        runCatching { engine?.close() }
        releaseWakeLock()
        activeWork.set(false)
        completeAdbLoop(
          params.runId,
          summary ?: errorSummary(
            params.runId,
            params.modelDir,
            params.route.name,
            params.silent,
            params.loopSecs,
            params.readingPaceSecs,
            "Loop ended without summary",
          ),
        )
        exitForeground()
        stopSelf()
      }
    }
  }

  private fun errorSummary(
    runId: String,
    modelId: String,
    routeRequested: String,
    silent: Boolean,
    loopSecs: Int,
    readingPaceSecs: Int,
    error: String,
  ): LoopRunSummary {
    val telemetry = runCatching { telemetryReader.read() }.getOrDefault(DeviceTelemetry())
    return LoopRunSummary(
      runId = runId,
      modelId = modelId,
      modelFamily = "",
      sampleRate = 0,
      routeRequested = routeRequested,
      routeUsed = "",
      silent = silent,
      loopSecsRequested = loopSecs,
      readingPaceSecs = readingPaceSecs,
      iterations = 0,
      elapsedWallMs = 0L,
      elapsedUptimeMs = 0L,
      asleepDeltaMs = 0L,
      gapCount = 0,
      totalGapMs = 0.0,
      maxGapMs = 0.0,
      totalAudioMs = 0.0,
      totalSamples = 0L,
      totalCpuMs = 0.0,
      lastFirstAudioMs = 0.0,
      telemetryStart = telemetry,
      telemetryEnd = telemetry,
      error = error,
    )
  }

  private fun acquireWakeLock() {
    runCatching {
      val wl = wakeLock ?: getSystemService(PowerManager::class.java)
        ?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, WAKE_LOCK_TAG)
        ?.apply { setReferenceCounted(false) }
        ?.also { wakeLock = it }
      wl?.acquire(WAKE_LOCK_TIMEOUT_MS)
    }
  }

  private fun releaseWakeLock() {
    runCatching {
      val wl = wakeLock
      if (wl != null && wl.isHeld) {
        wl.release()
      }
    }
  }

  private fun enterForeground(phase: BenchPhase, silent: Boolean, iterations: Int): Boolean = runCatching {
    val notification = buildNotification(phase, silent, iterations)
    startForeground(NOTIF_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
    inForeground.set(true)
    true
  }.getOrElse { t ->
    Log.w(TAG, "startForeground failed: ${t::class.java.simpleName}")
    false
  }

  private fun updateNotification(phase: BenchPhase, silent: Boolean, iterations: Int) {
    if (!inForeground.get()) return
    val nm = getSystemService(NotificationManager::class.java) ?: return
    runCatching { nm.notify(NOTIF_ID, buildNotification(phase, silent, iterations)) }
  }

  private fun exitForeground() {
    if (inForeground.compareAndSet(true, false)) {
      runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
    }
  }

  private fun exitForegroundAndMaybeStopSelf() {
    exitForeground()
    if (!bound.get()) {
      stopSelf()
    }
  }

  private fun ensureNotificationChannel() {
    val nm = getSystemService(NotificationManager::class.java) ?: return
    val channel = NotificationChannel(CHANNEL_ID, "Siren bench playback", NotificationManager.IMPORTANCE_LOW).apply {
      setSound(null, null)
      enableVibration(false)
      enableLights(false)
    }
    nm.createNotificationChannel(channel)
  }

  private fun buildNotification(phase: BenchPhase, silent: Boolean, iterations: Int): Notification {
    val stopIntent = Intent(this, BenchSpeechService::class.java).setAction(BenchServiceConfig.ACTION_STOP)
    val stopPendingIntent = PendingIntent.getService(
      this,
      STOP_REQUEST_CODE,
      stopIntent,
      PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT,
    )
    val stopAction = Notification.Action.Builder(null, "Stop", stopPendingIntent).build()
    return Notification.Builder(this, CHANNEL_ID)
      .setContentTitle("Siren bench")
      .setContentText(BenchServiceConfig.notificationStatusText(phase, silent, iterations))
      .setSmallIcon(android.R.drawable.ic_media_play)
      .setOngoing(true)
      .addAction(stopAction)
      .build()
  }

  private fun appendJsonlLine(line: String) {
    Log.i(JSONL_TAG, line)
    synchronized(fileLock) {
      runCatching {
        val outFile = File(filesDir, JSONL_FILE_NAME)
        FileOutputStream(outFile, true).use { stream ->
          stream.write(line.toByteArray(Charsets.UTF_8))
          stream.write('\n'.code)
          stream.flush()
        }
      }.onFailure { t ->
        Log.w(TAG, "failed to append jsonl: ${t::class.java.simpleName}")
      }
    }
  }

  companion object {
    const val CHANNEL_ID: String = "siren_bench_playback"
    const val NOTIF_ID: Int = 4102
    const val JSONL_FILE_NAME: String = "bench-runs.jsonl"
    const val JSONL_TAG: String = "SirenBenchJsonl"

    private const val TAG: String = "BenchSpeechService"
    private const val STOP_REQUEST_CODE: Int = 1
    private const val WAKE_LOCK_TAG: String = "siren:bench-service"
    private const val WAKE_LOCK_TIMEOUT_MS: Long = 10L * 60L * 1000L

    private val NEXT_RUN_SEQ = AtomicLong(1L)
    private val adbLock = Any()
    private val adbLatches = mutableMapOf<String, CountDownLatch>()
    private val adbSummaries = mutableMapOf<String, LoopRunSummary>()
    private val latestSummaryRef = AtomicReference<LoopRunSummary?>(null)

    /** Arms a completion latch for an upcoming `ACTION_START_LOOP` test run and returns its runId. */
    fun prepareAdbLoopRun(runId: String = "adb-test-${NEXT_RUN_SEQ.getAndIncrement()}"): String {
      synchronized(adbLock) {
        adbLatches[runId] = CountDownLatch(1)
        adbSummaries.remove(runId)
      }
      return runId
    }

    /** Waits for [runId] to finish and returns its [LoopRunSummary], or `null` on timeout. */
    fun awaitAdbLoopSummary(runId: String, timeoutMs: Long): LoopRunSummary? {
      val latch = synchronized(adbLock) { adbLatches[runId] } ?: return latestAdbLoopSummary()
      if (!latch.await(timeoutMs, TimeUnit.MILLISECONDS)) {
        return null
      }
      return synchronized(adbLock) { adbSummaries.remove(runId) } ?: latestAdbLoopSummary()
    }

    /** Returns the most recently completed `ACTION_START_LOOP` summary, if any. */
    fun latestAdbLoopSummary(): LoopRunSummary? = latestSummaryRef.get()

    private fun completeAdbLoop(runId: String, summary: LoopRunSummary) {
      latestSummaryRef.set(summary)
      val latch = synchronized(adbLock) {
        adbSummaries[runId] = summary
        adbLatches.remove(runId)
      }
      latch?.countDown()
    }
  }
}
