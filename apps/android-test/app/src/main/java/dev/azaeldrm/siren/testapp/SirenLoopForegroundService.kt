// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakOptions
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/** Structured summary produced by [SirenLoopForegroundService]. Contains zero spoken text. */
data class LoopResult(
  val modelFamily: String,
  val modelId: String,
  val routeRequested: String,
  val routeUsed: String,
  val sampleRate: Int,
  val iterations: Int,
  val elapsedWallMs: Long,
  val elapsedUptimeMs: Long,
  val asleepDeltaMs: Long,
  val screenInteractiveStart: Boolean,
  val screenInteractiveEnd: Boolean,
  val gapSummary: GapSummary,
  val totalSamples: Long,
  val totalCpuMs: Double,
  val error: String?,
  val readingPaceS: Int = 0,
  val iterTotalMs: List<Double> = emptyList(),
  val iterFirstAudioMs: List<Double> = emptyList(),
  val iterCpuMs: List<Double> = emptyList(),
  val vmHwmKb: Long = -1L,
)

/**
 * Headless mediaPlayback foreground service that runs continuous synthesis without playing sound
 * out loud, measuring playback gap continuity and deep-sleep deltas across screen-off operation.
 */
class SirenLoopForegroundService : Service() {
  private val running = AtomicBoolean(false)
  private var workerThread: Thread? = null

  override fun onBind(intent: Intent?): IBinder? = null

  override fun onCreate() {
    super.onCreate()
    ensureSilentChannel()
  }

  override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
    if (!running.compareAndSet(false, true)) {
      Log.w(TAG, "ignoring duplicate startId=$startId while loop is already running")
      return START_NOT_STICKY
    }

    val runId = intent?.getLongExtra(EXTRA_RUN_ID, activeRunId.get()) ?: activeRunId.get()
    val modelDirPath = intent?.getStringExtra(EXTRA_MODEL_DIR).orEmpty()
    val loopSecs = intent?.getIntExtra(EXTRA_LOOP_SECS, DEFAULT_LOOP_SECS) ?: DEFAULT_LOOP_SECS
    val routeName = intent?.getStringExtra(EXTRA_ROUTE) ?: "auto"
    val textFilePath = intent?.getStringExtra(EXTRA_TEXT_FILE)?.trim().orEmpty()
    val readingPaceS = (intent?.getIntExtra(EXTRA_READING_PACE_S, 0) ?: 0).coerceAtLeast(0)
    val requestedRoute = parseRoute(routeName)

    try {
      val notification = Notification.Builder(this, CHANNEL_ID)
        .setContentTitle("Siren test running")
        .setContentText("Synthesizing silently for continuity check")
        .setSmallIcon(android.R.drawable.ic_media_play)
        .setOngoing(true)
        .build()
      startForeground(NOTIF_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)

      val thread = Thread({
        val result = runLoop(modelDirPath, loopSecs, requestedRoute, textFilePath, readingPaceS)
        running.set(false)
        completeRun(runId, result)
        runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
        stopSelf()
      }, "siren-loop-fgs")
      workerThread = thread
      thread.start()
    } catch (t: Throwable) {
      running.set(false)
      val err = "${t.javaClass.simpleName}: ${t.message ?: "startForeground failed"}"
      Log.w(TAG, "service start failed: $err")
      completeRun(
        runId,
        LoopResult(
          modelFamily = "",
          modelId = "",
          routeRequested = requestedRoute.name,
          routeUsed = "",
          sampleRate = 0,
          iterations = 0,
          elapsedWallMs = 0L,
          elapsedUptimeMs = 0L,
          asleepDeltaMs = 0L,
          screenInteractiveStart = false,
          screenInteractiveEnd = false,
          gapSummary = GapSummary(0, 0.0, 0.0, 0.0, 0, 0.0),
          totalSamples = 0L,
          totalCpuMs = 0.0,
          error = err,
        ),
      )
      stopSelf()
    }
    return START_NOT_STICKY
  }

  override fun onDestroy() {
    running.set(false)
    val t = workerThread
    workerThread = null
    if (t != null && t.isAlive) {
      t.interrupt()
      runCatching { t.join(2_000L) }
    }
    super.onDestroy()
  }

  private fun runLoop(
    modelDirPath: String,
    loopSecs: Int,
    requestedRoute: Route,
    textFilePath: String,
    readingPaceS: Int,
  ): LoopResult {
    val pm = getSystemService(PowerManager::class.java)
    val screenStart = pm?.isInteractive ?: false
    val startElapsed = SystemClock.elapsedRealtime()
    val startUptime = SystemClock.uptimeMillis()
    val startNano = System.nanoTime()

    var modelFamily = ""
    var modelId = ""
    var routeUsed = ""
    var sampleRate = 0
    var iterations = 0
    var totalSamples = 0L
    var totalCpuMs = 0.0
    var tracker = GapTracker(24_000)
    val iterTotalMs = ArrayList<Double>()
    val iterFirstAudioMs = ArrayList<Double>()
    val iterCpuMs = ArrayList<Double>()
    var vmHwmKb = -1L
    var errorMsg: String? = null

    try {
      val modelDir = File(modelDirPath)
      require(modelDir.isDirectory) { "model directory missing: ${modelDir.path}" }
      val loopText = if (textFilePath.isNotEmpty()) {
        val tf = File(textFilePath)
        require(tf.isFile) { "text file missing: ${tf.path}" }
        tf.readText(Charsets.UTF_8).trim().also { require(it.isNotEmpty()) { "text file is empty" } }
      } else {
        LOOP_PARAGRAPH
      }
      val targetWallMs = loopSecs.coerceAtLeast(1) * 1000L
      val paceMs = readingPaceS.toLong() * 1000L

      Siren.load(
        context = this,
        model = modelDir,
        options = SirenOptions(route = requestedRoute, threads = 2, wakeLock = true),
      ).use { siren ->
        modelFamily = siren.model.family
        modelId = siren.model.id
        routeUsed = siren.route.name
        sampleRate = siren.model.sampleRate
        tracker = GapTracker(sampleRate)

        while (running.get() && (SystemClock.elapsedRealtime() - startElapsed) < targetWallMs) {
          if (paceMs > 0L && iterations > 0) {
            val nextStartMs = iterations.toLong() * paceMs
            while (running.get()) {
              val elapsedNow = SystemClock.elapsedRealtime() - startElapsed
              if (elapsedNow >= targetWallMs || elapsedNow >= nextStartMs) break
              val sleepMs = minOf(250L, minOf(targetWallMs, nextStartMs) - elapsedNow)
              if (sleepMs > 0L) Thread.sleep(sleepMs)
            }
            if (!running.get() || (SystemClock.elapsedRealtime() - startElapsed) >= targetWallMs) {
              break
            }
            tracker.resetPlayheadForNewUtterance()
          }
          val callStartMs = (System.nanoTime() - startNano) / 1_000_000.0
          tracker.beginUtterance(callStartMs)
          val res = siren.speak(loopText, SpeakOptions()) { chunk ->
            val nowMs = (System.nanoTime() - startNano) / 1_000_000.0
            tracker.onChunk(chunk.samples.size, nowMs)
            running.get()
          }
          iterations++
          totalSamples += res.samples
          totalCpuMs += res.cpuMs
          routeUsed = res.route.name
          iterTotalMs.add(res.totalMs)
          iterFirstAudioMs.add(res.firstOutputMs)
          iterCpuMs.add(res.cpuMs)
        }
        vmHwmKb = ProcMemory.readVmHwmAndRssKb().first
      }
    } catch (t: Throwable) {
      errorMsg = "${t.javaClass.simpleName}: ${t.message ?: "failed"}"
      Log.w(TAG, "loop error: $errorMsg")
    }
    if (vmHwmKb < 0L) {
      vmHwmKb = ProcMemory.readVmHwmAndRssKb().first
    }

    val endElapsed = SystemClock.elapsedRealtime()
    val endUptime = SystemClock.uptimeMillis()
    val screenEnd = pm?.isInteractive ?: false
    val elapsedWallMs = (endElapsed - startElapsed).coerceAtLeast(0L)
    val elapsedUptimeMs = (endUptime - startUptime).coerceAtLeast(0L)
    val asleepDeltaMs = (endElapsed - endUptime) - (startElapsed - startUptime)
    val summary = tracker.snapshot()

    Log.i(
      TAG,
      "done family=$modelFamily route=$routeUsed paceS=$readingPaceS iter=$iterations wallMs=$elapsedWallMs " +
        "asleepMs=$asleepDeltaMs gaps=${summary.gapCount} audioMs=${summary.totalAudioMs.toLong()} " +
        "vmHwmKb=$vmHwmKb err=${errorMsg != null}",
    )

    return LoopResult(
      modelFamily = modelFamily,
      modelId = modelId,
      routeRequested = requestedRoute.name,
      routeUsed = routeUsed,
      sampleRate = sampleRate,
      iterations = iterations,
      elapsedWallMs = elapsedWallMs,
      elapsedUptimeMs = elapsedUptimeMs,
      asleepDeltaMs = asleepDeltaMs,
      screenInteractiveStart = screenStart,
      screenInteractiveEnd = screenEnd,
      gapSummary = summary,
      totalSamples = totalSamples,
      totalCpuMs = totalCpuMs,
      error = errorMsg,
      readingPaceS = readingPaceS,
      iterTotalMs = iterTotalMs,
      iterFirstAudioMs = iterFirstAudioMs,
      iterCpuMs = iterCpuMs,
      vmHwmKb = vmHwmKb,
    )
  }

  private fun ensureSilentChannel() {
    val nm = getSystemService(NotificationManager::class.java) ?: return
    val channel = NotificationChannel(
      CHANNEL_ID,
      "Silent synthesis check",
      NotificationManager.IMPORTANCE_LOW,
    ).apply {
      setSound(null, null)
      enableVibration(false)
      enableLights(false)
    }
    nm.createNotificationChannel(channel)
  }

  companion object {
    const val EXTRA_MODEL_DIR = "model_dir"
    const val EXTRA_LOOP_SECS = "loop_secs"
    const val EXTRA_ROUTE = "route"
    const val EXTRA_RUN_ID = "run_id"
    const val EXTRA_TEXT_FILE = "text_file"
    const val EXTRA_READING_PACE_S = "reading_pace_s"
    const val DEFAULT_LOOP_SECS = 120

    private const val TAG = "SirenTestFgs"
    private const val CHANNEL_ID = "siren_silent_loop"
    private const val NOTIF_ID = 7001

    private const val LOOP_PARAGRAPH =
      "Steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier. " +
        "Nearby, cool wind moved through tall pine trees above the narrow coastal road. " +
        "Every wave returned in an even rhythm while gulls circled high above the water. " +
        "By noon, the distant hills stood clear against a calm pale blue sky."

    private val runLock = Any()
    private val activeRunId = AtomicLong(0L)
    private val lastResult = AtomicReference<LoopResult?>(null)
    private val latchRef = AtomicReference<CountDownLatch?>(null)

    /** Arms a fresh completion latch and returns `(runId, latch)` before `startForegroundService`. */
    fun prepareRun(): Pair<Long, CountDownLatch> = synchronized(runLock) {
      val id = activeRunId.incrementAndGet()
      lastResult.set(null)
      val latch = CountDownLatch(1)
      latchRef.set(latch)
      id to latch
    }

    /** Returns the most recent completed [LoopResult], or null if not yet finished. */
    fun latestResult(): LoopResult? = lastResult.get()

    private fun completeRun(runId: Long, result: LoopResult) {
      val latchToRelease = synchronized(runLock) {
        if (runId != activeRunId.get()) {
          null
        } else {
          lastResult.set(result)
          latchRef.getAndSet(null)
        }
      }
      latchToRelease?.countDown()
    }

    fun parseRoute(raw: String): Route = when (raw.trim().lowercase()) {
      "npu" -> Route.NPU
      "gpu" -> Route.GPU
      "cpu" -> Route.CPU
      else -> Route.AUTO
    }
  }
}
