// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench

import android.content.Intent
import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.azaeldrm.siren.CatalogEntry
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.bench.audio.NoOpAudioFocusController
import dev.azaeldrm.siren.bench.audio.NoOpBecomingNoisyMonitor
import dev.azaeldrm.siren.bench.audio.SilentAudioSink
import dev.azaeldrm.siren.bench.service.BenchLoopRunner
import dev.azaeldrm.siren.bench.service.BenchServiceConfig
import dev.azaeldrm.siren.bench.service.BenchSpeechService
import dev.azaeldrm.siren.bench.state.AndroidBenchClock
import dev.azaeldrm.siren.bench.state.AndroidTelemetryReader
import dev.azaeldrm.siren.bench.state.BenchCatalog
import dev.azaeldrm.siren.bench.state.BenchEngine
import dev.azaeldrm.siren.bench.state.BenchPhase
import dev.azaeldrm.siren.bench.state.BenchPresenter
import dev.azaeldrm.siren.bench.state.BenchSpeakController
import dev.azaeldrm.siren.bench.state.BenchUiState
import dev.azaeldrm.siren.bench.state.LocalModelEntry
import dev.azaeldrm.siren.bench.state.LoopRequest
import dev.azaeldrm.siren.bench.state.LoopRunCallbacks
import dev.azaeldrm.siren.bench.state.ModelSource
import dev.azaeldrm.siren.bench.state.SirenBenchCatalog
import dev.azaeldrm.siren.bench.state.SirenBenchEngineFactory
import dev.azaeldrm.siren.bench.state.SpeakRequest
import dev.azaeldrm.siren.bench.state.SpeakRunCallbacks
import dev.azaeldrm.siren.bench.state.TextRange
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** On-device proof tests for `BenchPresenter`, `BenchLoopRunner`, and `BenchSpeechService`. */
@RunWith(AndroidJUnit4::class)
class BenchAppProofTest {

  private class StaticLocalCatalog(private val entries: List<LocalModelEntry>) : BenchCatalog {
    override val catalog: List<CatalogEntry> = emptyList()
    override fun localModels(): List<LocalModelEntry> = entries
    override fun state(id: String): ModelState = ModelState.Ready
    override fun download(id: String, mobileData: Boolean, listener: (ModelState) -> Unit) = Unit
    override fun pause(id: String) = Unit
    override fun folder(id: String): File? = entries.firstOrNull { it.id == id }?.folder
    override fun delete(id: String) = Unit
    override fun close() = Unit
  }

  private fun createRunner(jsonlLines: MutableList<String>): BenchLoopRunner {
    val ctx = BenchTestHelpers.targetContext()
    return BenchLoopRunner(
      sinkFactory = { SilentAudioSink(AndroidBenchClock) },
      focusFactory = { NoOpAudioFocusController },
      noisyFactory = { NoOpBecomingNoisyMonitor },
      telemetryReader = AndroidTelemetryReader(ctx),
      clock = AndroidBenchClock,
      jsonlSink = { line ->
        synchronized(jsonlLines) { jsonlLines.add(line) }
      },
    )
  }

  private fun createController(runner: BenchLoopRunner, executor: ExecutorService): BenchSpeakController =
    object : BenchSpeakController {
      override fun startSpeak(request: SpeakRequest, callbacks: SpeakRunCallbacks) {
        val token = runner.prepareRun()
        executor.execute { runner.runSpeak(request, callbacks, runToken = token) }
      }

      override fun stop() = runner.stop()

      override fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean = runner.giveWay(engine, timeoutMs)

      override fun resume(engine: BenchEngine) = runner.resume(engine)

      override fun startLoop(request: LoopRequest, callbacks: LoopRunCallbacks) {
        val token = runner.prepareRun()
        executor.execute { runner.runLoop(request, "android-test-loop", callbacks, runToken = token) }
      }
    }

  private fun awaitLoadedIdle(
    presenter: BenchPresenter,
    timeoutMs: Long = 60_000L,
  ): Boolean {
    val deadline = SystemClock.elapsedRealtime() + timeoutMs
    while (SystemClock.elapsedRealtime() < deadline) {
      val st = presenter.state
      if (st.phase == BenchPhase.IDLE && (st.loadedModel != null || st.error != null)) {
        return true
      }
      Thread.sleep(20)
    }
    return presenter.state.phase == BenchPhase.IDLE
  }

  private fun awaitPhase(
    presenter: BenchPresenter,
    target: BenchPhase,
    timeoutMs: Long = 120_000L,
  ): Boolean {
    val deadline = System.currentTimeMillis() + timeoutMs
    while (System.currentTimeMillis() < deadline) {
      if (presenter.state.phase == target) return true
      Thread.sleep(20)
    }
    return presenter.state.phase == target
  }

  @Test
  fun testPresenterAndSilentPlayerAllModels() {
    val args = BenchTestHelpers.args()
    val rawDirs = args.getString("family_dirs")?.trim().orEmpty()
      .split(',')
      .map { it.trim() }
      .filter { it.isNotEmpty() }
    check(rawDirs.isNotEmpty()) { "Pass -e family_dirs <dir1,dir2,...>" }

    val ctx = BenchTestHelpers.targetContext()
    val localEntries = mutableListOf<LocalModelEntry>()
    val accessModes = mutableMapOf<String, String>()
    for ((idx, rawPath) in rawDirs.withIndex()) {
      val (dir, mode) = BenchTestHelpers.ensureReadableModelDir(rawPath)
      val id = dir.name.ifEmpty { "model-$idx" }
      localEntries.add(LocalModelEntry(id = id, name = id, folder = dir, totalBytes = 0L))
      accessModes[id] = mode
    }

    val sampleText = "Clear morning light filled the harbor. Boats drifted past the pier."
    val jsonlLines = mutableListOf<String>()
    val executor = Executors.newSingleThreadExecutor()
    val runner = createRunner(jsonlLines)
    val presenter = BenchPresenter(
      catalog = StaticLocalCatalog(localEntries),
      engineFactory = SirenBenchEngineFactory(ctx),
      speakController = createController(runner, executor),
      telemetryReader = AndroidTelemetryReader(ctx),
      clock = AndroidBenchClock,
    )

    val modelResults = JSONArray()
    try {
      presenter.refreshModels()
      presenter.setText(sampleText)
      presenter.setSilentPlayback(true)

      for (entry in localEntries) {
        val observedRanges = mutableListOf<TextRange>()
        val listener: (dev.azaeldrm.siren.bench.state.BenchUiState) -> Unit = { st ->
          val r = st.currentRange
          if (r != null) {
            synchronized(observedRanges) {
              if (observedRanges.lastOrNull() != r) observedRanges.add(r)
            }
          }
        }
        presenter.addListener(listener)
        try {
          presenter.selectModel(entry.id)
          val loaded = presenter.state.loadedModel
          assertNotNull("model failed to load: ${entry.id} err=${presenter.state.error}", loaded)
          assertNull("load error for ${entry.id}", presenter.state.error)
          assertTrue("voices empty for ${entry.id}", presenter.state.voices.isNotEmpty())
          assertTrue("sampleRate invalid for ${entry.id}", loaded!!.sampleRate > 0)
          assertEquals(loaded.maxSpeed > loaded.minSpeed, presenter.state.speedAdjustable)

          presenter.speak(silentOverride = true)
          assertTrue("speak did not return to IDLE for ${entry.id}", awaitPhase(presenter, BenchPhase.IDLE, 120_000L))
          assertNull("speak error for ${entry.id}", presenter.state.error)

          val timings = presenter.state.lastTimings
          assertNotNull("missing timings for ${entry.id}", timings)
          assertEquals("gap_count for ${entry.id}", 0, timings!!.gapCount)
          assertTrue("no text ranges emitted for ${entry.id}", observedRanges.isNotEmpty())
          for (r in observedRanges) {
            assertTrue("start boundary invalid: $r", BenchTestHelpers.isUtf16Boundary(sampleText, r.start))
            assertTrue("end boundary invalid: $r", BenchTestHelpers.isUtf16Boundary(sampleText, r.end))
            assertTrue("range ordering invalid: $r", r.start in 0..r.end && r.end <= sampleText.length)
          }

          modelResults.put(
            JSONObject()
              .put("model_id", loaded.id)
              .put("family", loaded.family)
              .put("access_mode", accessModes[entry.id] ?: "")
              .put("sample_rate", loaded.sampleRate)
              .put("voice_count", presenter.state.voices.size)
              .put("min_speed", loaded.minSpeed.toDouble())
              .put("max_speed", loaded.maxSpeed.toDouble())
              .put("speed_adjustable", presenter.state.speedAdjustable)
              .put("route", timings.route.name)
              .put("gap_count", timings.gapCount)
              .put("audio_ms", timings.audioMs)
              .put("first_audio_ms", timings.firstAudioMs)
              .put("total_ms", timings.totalMs)
              .put("range_count", observedRanges.size),
          )
        } finally {
          presenter.removeListener(listener)
        }
      }

      assertEquals("expected one JSONL line per model", localEntries.size, jsonlLines.size)
      for (line in jsonlLines) {
        val parsed = JSONObject(line)
        assertEquals("speak", parsed.getString("type"))
        assertTrue("JSONL leaked spoken text", !line.contains(sampleText) && !line.contains("harbor"))
      }

      val distinctFamilies = LinkedHashSet<String>()
      for (i in 0 until modelResults.length()) {
        distinctFamilies.add(modelResults.getJSONObject(i).getString("family"))
      }

      BenchTestHelpers.emitResult(
        "01_presenter_models",
        JSONObject()
          .put("passed", true)
          .put("model_count", localEntries.size)
          .put("distinct_family_count", distinctFamilies.size)
          .put("jsonl_lines", jsonlLines.size)
          .put("models", modelResults),
      )
    } finally {
      presenter.close()
      executor.shutdownNow()
    }
  }

  @Test
  fun testPresenterControls() {
    val args = BenchTestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    check(rawDir.isNotEmpty()) { "Pass -e multi_route_dir <dir>" }
    val (dir, accessMode) = BenchTestHelpers.ensureReadableModelDir(rawDir)

    val ctx = BenchTestHelpers.targetContext()
    val entry = LocalModelEntry(id = dir.name, name = dir.name, folder = dir, totalBytes = 0L)
    val jsonlLines = mutableListOf<String>()
    val executor = Executors.newSingleThreadExecutor()
    val runner = createRunner(jsonlLines)
    val presenter = BenchPresenter(
      catalog = StaticLocalCatalog(listOf(entry)),
      engineFactory = SirenBenchEngineFactory(ctx),
      speakController = createController(runner, executor),
      telemetryReader = AndroidTelemetryReader(ctx),
      clock = AndroidBenchClock,
    )

    try {
      val longText = List(8) {
        "Steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier."
      }.joinToString(" ")
      presenter.refreshModels()
      presenter.setText(longText)
      presenter.setSilentPlayback(true)
      presenter.selectModel(entry.id)
      assertNotNull("load failed: ${presenter.state.error}", presenter.state.loadedModel)
      val initialRoute = presenter.state.activeRoute?.name ?: ""

      val rangeSeen = CountDownLatch(1)
      val listener: (dev.azaeldrm.siren.bench.state.BenchUiState) -> Unit = { st ->
        if (st.currentRange != null) rangeSeen.countDown()
      }
      presenter.addListener(listener)
      try {
        presenter.speak(silentOverride = true)
        assertTrue("timed out waiting for first text range", rangeSeen.await(60, TimeUnit.SECONDS))
        val rangeBeforeYield = presenter.state.currentRange
        val yielded = presenter.giveWay(1000)
        assertEquals(BenchPhase.YIELDED, presenter.state.phase)
        assertEquals("currentRange changed on giveWay", rangeBeforeYield, presenter.state.currentRange)

        presenter.resume()
        assertTrue(presenter.state.phase == BenchPhase.SPEAKING || presenter.state.phase == BenchPhase.IDLE)

        presenter.stop()
        assertTrue("stop did not return to IDLE", awaitPhase(presenter, BenchPhase.IDLE, 15_000L))
        assertNull("stop produced error", presenter.state.error)

        presenter.setRoute(Route.CPU)
        assertEquals(Route.CPU, presenter.state.activeRoute)

        BenchTestHelpers.emitResult(
          "02_presenter_controls",
          JSONObject()
            .put("passed", true)
            .put("access_mode", accessMode)
            .put("initial_route", initialRoute)
            .put("yielded", yielded)
            .put("range_preserved", rangeBeforeYield != null)
            .put("route_after_switch", presenter.state.activeRoute?.name ?: ""),
        )
      } finally {
        presenter.removeListener(listener)
      }
    } finally {
      presenter.close()
      executor.shutdownNow()
    }
  }

  @Test
  fun testForegroundServiceScreenOffLoop() {
    val args = BenchTestHelpers.args()
    val rawDir = args.getString("loop_model_dir")?.trim()?.takeIf { it.isNotEmpty() }
      ?: args.getString("multi_route_dir")?.trim()?.takeIf { it.isNotEmpty() }
      ?: args.getString("family_dirs")?.trim()?.split(',')?.firstOrNull()?.trim().orEmpty()
    check(rawDir.isNotEmpty()) { "Pass -e loop_model_dir <dir> (or multi_route_dir / family_dirs)" }

    val loopSecs = args.getString("loop_secs")?.toIntOrNull() ?: BenchServiceConfig.DEFAULT_LOOP_SECS
    val routeRaw = args.getString("route")?.trim()?.ifEmpty { "auto" } ?: "auto"
    val readingPaceSecs = args.getString("reading_pace_s")?.toIntOrNull() ?: 0
    val maxAsleepMs = args.getString("max_asleep_ms")?.toLongOrNull() ?: 50L

    val (dir, accessMode) = BenchTestHelpers.ensureReadableModelDir(rawDir)
    val ctx = BenchTestHelpers.targetContext()
    val jsonlFile = File(ctx.filesDir, BenchSpeechService.JSONL_FILE_NAME)
    if (jsonlFile.exists()) jsonlFile.delete()

    val runId = BenchSpeechService.prepareAdbLoopRun()
    val intent = Intent(ctx, BenchSpeechService::class.java).apply {
      action = BenchServiceConfig.ACTION_START_LOOP
      putExtra(BenchServiceConfig.EXTRA_MODEL_DIR, dir.absolutePath)
      putExtra(BenchServiceConfig.EXTRA_ROUTE, routeRaw)
      putExtra(BenchServiceConfig.EXTRA_LOOP_SECS, loopSecs)
      putExtra(BenchServiceConfig.EXTRA_READING_PACE_S, readingPaceSecs)
      putExtra(BenchServiceConfig.EXTRA_SILENT, true)
      putExtra(BenchServiceConfig.EXTRA_RUN_ID, runId)
    }
    ctx.startForegroundService(intent)

    val timeoutMs = (loopSecs.coerceAtLeast(1) + 90L) * 1000L
    val summary = BenchSpeechService.awaitAdbLoopSummary(runId, timeoutMs)
    assertNotNull("FGS loop timed out after ${timeoutMs}ms", summary)
    val s = summary!!

    val lines = if (jsonlFile.isFile) {
      jsonlFile.readLines(Charsets.UTF_8).filter { it.isNotBlank() }
    } else {
      emptyList()
    }

    BenchTestHelpers.emitResult(
      "03_fgs_screen_off_loop",
      JSONObject()
        .put("passed", s.error == null && s.iterations >= 1 && s.gapCount == 0 && s.asleepDeltaMs <= maxAsleepMs)
        .put("access_mode", accessMode)
        .put("run_id", s.runId)
        .put("model_id", s.modelId)
        .put("family", s.modelFamily)
        .put("route", s.routeUsed)
        .put("iterations", s.iterations)
        .put("elapsed_wall_ms", s.elapsedWallMs)
        .put("elapsed_uptime_ms", s.elapsedUptimeMs)
        .put("asleep_delta_ms", s.asleepDeltaMs)
        .put("max_asleep_ms_allowed", maxAsleepMs)
        .put("gap_count", s.gapCount)
        .put("total_audio_ms", s.totalAudioMs)
        .put("jsonl_lines", lines.size)
        .put("error", s.error ?: JSONObject.NULL),
    )

    assertNull("FGS loop error: ${s.error}", s.error)
    assertTrue("iterations=${s.iterations}", s.iterations >= 1)
    assertEquals("gap_count", 0, s.gapCount)
    assertTrue("asleep_delta_ms=${s.asleepDeltaMs} > $maxAsleepMs", s.asleepDeltaMs <= maxAsleepMs)
    assertTrue(
      "totalAudioMs=${s.totalAudioMs} <= elapsedWallMs=${s.elapsedWallMs}",
      s.totalAudioMs > s.elapsedWallMs.toDouble(),
    )

    assertTrue("JSONL output file missing", jsonlFile.isFile)
    assertTrue("expected at least loop_iter + loop_summary lines", lines.size >= 2)
    var sawSummary = false
    for (line in lines) {
      val obj = JSONObject(line)
      if (obj.optString("type") == "loop_summary") sawSummary = true
      assertTrue("JSONL leaked spoken text", !line.contains("quiet harbor") && !line.contains("coastal road"))
    }
    assertTrue("missing loop_summary line in bench-runs.jsonl", sawSummary)
  }

  /**
   * Downloads the smallest built-in catalog model (or `-e download_model_id`) through the real
   * [BenchPresenter], [SirenBenchCatalog], and [SirenBenchEngineFactory], explicitly verifies
   * every file SHA-256 via `verifyModel()`, loads it, and speaks silently via [SilentAudioSink].
   */
  @Test
  fun testPresenterDownloadVerifyLoadAndSpeak() {
    val args = BenchTestHelpers.args()
    val requestedId = args.getString("download_model_id")?.trim().orEmpty()
    val downloadTimeoutS = (args.getString("download_timeout_s")?.toLongOrNull() ?: 240L).coerceAtLeast(30L)
    val waitingFailMs = 20_000L

    val ctx = BenchTestHelpers.targetContext()
    val catalog = SirenBenchCatalog(ctx)
    val engineFactory = SirenBenchEngineFactory(ctx)
    val jsonlLines = mutableListOf<String>()
    val speakExecutor = Executors.newSingleThreadExecutor { Thread(it, "bench-dl-speak") }
    val loadExecutor = Executors.newSingleThreadExecutor { Thread(it, "bench-dl-load") }
    val runner = createRunner(jsonlLines)
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = engineFactory,
      speakController = createController(runner, speakExecutor),
      telemetryReader = AndroidTelemetryReader(ctx),
      clock = AndroidBenchClock,
      loadExecutor = loadExecutor,
    )

    val sampleText = "Clear morning light filled the quiet harbor. Small boats drifted past the stone pier."
    val sawDownloading = AtomicBoolean(false)
    val sawVerifying = AtomicBoolean(false)
    val sawReady = AtomicBoolean(false)
    val maxBytes = AtomicLong(0L)
    val waitingSinceMs = AtomicLong(0L)
    val observedRanges = mutableListOf<TextRange>()
    var targetId = ""
    var targetBytes = 0L
    var downloadWallMs = 0L
    var sha256Verified = false
    var loadedFamily = ""
    var loadedSampleRate = 0
    var loadedVoiceCount = 0
    var spokenRoute = ""
    var spokenSamples = 0L
    var spokenGaps = -1
    var spokenAudioMs = 0.0
    var failureDetail: String? = null

    val listener: (BenchUiState) -> Unit = { st ->
      val item = st.models.firstOrNull { it.id == targetId }
      when (val ds = item?.downloadState) {
        is ModelState.Waiting -> waitingSinceMs.compareAndSet(0L, SystemClock.elapsedRealtime())
        is ModelState.Downloading -> {
          waitingSinceMs.set(0L)
          sawDownloading.set(true)
          while (true) {
            val prev = maxBytes.get()
            if (ds.bytesDownloaded <= prev || maxBytes.compareAndSet(prev, ds.bytesDownloaded)) break
          }
        }
        is ModelState.Verifying -> {
          waitingSinceMs.set(0L)
          sawVerifying.set(true)
        }
        is ModelState.Ready -> {
          waitingSinceMs.set(0L)
          sawReady.set(true)
        }
        else -> Unit
      }
      val r = st.currentRange
      if (r != null) {
        synchronized(observedRanges) {
          if (observedRanges.lastOrNull() != r) observedRanges.add(r)
        }
      }
    }

    try {
      presenter.refreshModels()
      val catalogItems = presenter.state.models.filter { it.source == ModelSource.CATALOG }
      assertTrue("Built-in catalog must be non-empty", catalogItems.isNotEmpty())
      val target = if (requestedId.isNotEmpty()) {
        catalogItems.firstOrNull { it.id == requestedId }
      } else {
        catalogItems.minByOrNull { it.totalBytes }
      }
      assertNotNull("Target catalog model not found (requested='$requestedId')", target)
      targetId = target!!.id
      targetBytes = target.totalBytes

      // Ensure a genuine fresh download through BenchPresenter + SirenBenchCatalog.
      if (target.installed) {
        presenter.deleteModel(targetId)
      }
      presenter.selectModel(targetId)
      assertNull("Uninstalled model must not be loaded yet", presenter.state.loadedModel)

      presenter.addListener(listener)
      val dlStartMs = SystemClock.elapsedRealtime()
      presenter.downloadModel(targetId)

      val deadline = dlStartMs + downloadTimeoutS * 1000L
      while (SystemClock.elapsedRealtime() < deadline) {
        val st = presenter.state
        val item = st.models.firstOrNull { it.id == targetId }
        val ds = item?.downloadState
        if (ds is ModelState.Failed) {
          failureDetail = "Download failed (${ds.error.name}): ${ds.message}"
          break
        }
        if (st.error != null) {
          failureDetail = "Presenter error (${st.error.code}): ${st.error.message}"
          break
        }
        val ws = waitingSinceMs.get()
        if (ws > 0L && (SystemClock.elapsedRealtime() - ws) > waitingFailMs) {
          presenter.pauseDownload(targetId)
          failureDetail = "Model $targetId stuck in Waiting (Wi-Fi required) for > ${waitingFailMs / 1000}s"
          break
        }
        if (item?.installed == true && item.folderPath != null && st.loadedModel != null && st.phase == BenchPhase.IDLE) {
          break
        }
        Thread.sleep(100)
      }
      downloadWallMs = SystemClock.elapsedRealtime() - dlStartMs

      if (failureDetail == null) {
        val stAfterLoad = presenter.state
        val itemAfterLoad = stAfterLoad.models.firstOrNull { it.id == targetId }
        val folderPath = itemAfterLoad?.folderPath
        if (itemAfterLoad?.installed != true || folderPath == null) {
          failureDetail = "Timed out downloading $targetId after ${downloadTimeoutS}s (state=${itemAfterLoad?.downloadState})"
        } else if (stAfterLoad.loadedModel == null) {
          failureDetail = "Downloaded $targetId did not auto-load (phase=${stAfterLoad.phase} err=${stAfterLoad.error})"
        } else {
          // Explicit SHA-256 verification across every file declared in siren.json.
          engineFactory.verifyModel(File(folderPath))
          sha256Verified = true

          val loaded = stAfterLoad.loadedModel
          loadedFamily = loaded.family
          loadedSampleRate = loaded.sampleRate
          loadedVoiceCount = stAfterLoad.voices.size

          presenter.setText(sampleText)
          presenter.setSilentPlayback(true)
          presenter.speak(silentOverride = true)
          if (!awaitPhase(presenter, BenchPhase.IDLE, 120_000L)) {
            failureDetail = "Silent speak did not return to IDLE for $targetId"
          } else if (presenter.state.error != null) {
            val e = presenter.state.error!!
            failureDetail = "Silent speak error (${e.code}): ${e.message}"
          } else {
            val timings = presenter.state.lastTimings
            if (timings == null) {
              failureDetail = "Missing timings after silent speak for $targetId"
            } else {
              spokenRoute = timings.route.name
              spokenSamples = timings.samples
              spokenGaps = timings.gapCount
              spokenAudioMs = timings.audioMs
            }
          }
        }
      }

      val rangeSnapshot = synchronized(observedRanges) { observedRanges.toList() }
      val jsonlSnapshot = synchronized(jsonlLines) { jsonlLines.toList() }
      val jsonlPrivate = jsonlSnapshot.isNotEmpty() &&
        jsonlSnapshot.all { !it.contains(sampleText) && !it.contains("harbor") }
      val rangesValid = rangeSnapshot.isNotEmpty() && rangeSnapshot.all { r ->
        BenchTestHelpers.isUtf16Boundary(sampleText, r.start) &&
          BenchTestHelpers.isUtf16Boundary(sampleText, r.end) &&
          r.start in 0..r.end && r.end <= sampleText.length
      }

      BenchTestHelpers.emitResult(
        "01_presenter_download",
        JSONObject()
          .put("passed", failureDetail == null && sha256Verified && spokenSamples > 0L && spokenGaps == 0 && rangesValid && jsonlPrivate)
          .put("model_id", targetId)
          .put("family", loadedFamily)
          .put("total_bytes", targetBytes)
          .put("max_bytes_downloaded", maxBytes.get())
          .put("download_wall_ms", downloadWallMs)
          .put("saw_downloading", sawDownloading.get())
          .put("saw_verifying", sawVerifying.get())
          .put("saw_ready", sawReady.get())
          .put("sha256_verified", sha256Verified)
          .put("sample_rate", loadedSampleRate)
          .put("voice_count", loadedVoiceCount)
          .put("route", spokenRoute)
          .put("samples", spokenSamples)
          .put("audio_ms", spokenAudioMs)
          .put("gap_count", spokenGaps)
          .put("range_count", rangeSnapshot.size)
          .put("ranges_valid", rangesValid)
          .put("jsonl_lines", jsonlSnapshot.size)
          .put("jsonl_private", jsonlPrivate)
          .put("error", failureDetail ?: JSONObject.NULL),
      )

      assertNull("Download/load/speak failed: $failureDetail", failureDetail)
      assertTrue("Expected ModelState.Downloading during fresh download", sawDownloading.get())
      assertTrue("Expected ModelState.Ready after download", sawReady.get())
      assertTrue("SHA-256 verification did not succeed", sha256Verified)
      assertTrue("Loaded voices must be non-empty", loadedVoiceCount > 0)
      assertTrue("Loaded sampleRate must be > 0", loadedSampleRate > 0)
      assertTrue("Spoken samples must be > 0", spokenSamples > 0L)
      assertEquals("Expected zero playback gaps", 0, spokenGaps)
      assertTrue("Expected valid UTF-16 text ranges", rangesValid)
      assertTrue("Expected privacy-safe JSONL output", jsonlPrivate)
    } finally {
      presenter.removeListener(listener)
      presenter.close()
      speakExecutor.shutdownNow()
      loadExecutor.shutdownNow()
    }
  }

  /**
   * Proves `giveWay` (with `currentRange` kept across the yield pause), `resume` (continuing from
   * `>= rangeAtYield.start`), `stop` (cancelling active speech and unblocking native synthesis),
   * and `setRoute` (`AUTO -> CPU -> speak -> AUTO`) across all staged models (`-e family_dirs`).
   */
  @Test
  fun testPresenterControlsAllModels() {
    val args = BenchTestHelpers.args()
    val rawDirs = args.getString("family_dirs")?.trim().orEmpty()
      .split(',')
      .map { it.trim() }
      .filter { it.isNotEmpty() }
    check(rawDirs.size >= 3) { "Pass -e family_dirs <dir1,dir2,dir3> (got ${rawDirs.size})" }

    val ctx = BenchTestHelpers.targetContext()
    val localEntries = mutableListOf<LocalModelEntry>()
    val accessModes = mutableMapOf<String, String>()
    for ((idx, rawPath) in rawDirs.withIndex()) {
      val (dir, mode) = BenchTestHelpers.ensureReadableModelDir(rawPath)
      val id = dir.name.ifEmpty { "model-$idx" }
      localEntries.add(LocalModelEntry(id = id, name = id, folder = dir, totalBytes = 0L))
      accessModes[id] = mode
    }

    val longText = List(10) { i ->
      "Sentence ${i + 1}: steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier."
    }.joinToString(" ")
    val shortText = "Cool wind moved gently through tall pine trees above the narrow coastal road."

    val jsonlLines = mutableListOf<String>()
    val speakExecutor = Executors.newSingleThreadExecutor { Thread(it, "bench-ctrl-speak") }
    val loadExecutor = Executors.newSingleThreadExecutor { Thread(it, "bench-ctrl-load") }
    val runner = createRunner(jsonlLines)
    val presenter = BenchPresenter(
      catalog = StaticLocalCatalog(localEntries),
      engineFactory = SirenBenchEngineFactory(ctx),
      speakController = createController(runner, speakExecutor),
      telemetryReader = AndroidTelemetryReader(ctx),
      clock = AndroidBenchClock,
      loadExecutor = loadExecutor,
    )

    val resultsJson = JSONArray()
    val distinctFamilies = LinkedHashSet<String>()
    var failureDetail: String? = null

    try {
      presenter.refreshModels()
      presenter.setSilentPlayback(true)

      for (entry in localEntries) {
        if (presenter.state.selectedRoute != Route.AUTO) {
          presenter.setRoute(Route.AUTO)
        }
        presenter.selectModel(entry.id)
        if (!awaitLoadedIdle(presenter, 60_000L) || presenter.state.loadedModel == null || presenter.state.error != null) {
          failureDetail = "Load failed for ${entry.id}: err=${presenter.state.error}"
          break
        }
        val loaded = presenter.state.loadedModel!!
        val initialRoute = presenter.state.activeRoute!!
        distinctFamilies.add(loaded.family)

        // Sub-test A: giveWay (range kept during pause) -> resume (continues from >= rangeAtYield.start).
        presenter.setText(longText)
        val firstRangeLatch = CountDownLatch(1)
        val postResumeLatch = CountDownLatch(1)
        val resumedFlag = AtomicBoolean(false)
        val postResumeRangeRef = AtomicReference<TextRange?>(null)

        val yieldListener: (BenchUiState) -> Unit = { st ->
          val r = st.currentRange
          if (r != null) {
            firstRangeLatch.countDown()
            if (resumedFlag.get()) {
              postResumeRangeRef.set(r)
              postResumeLatch.countDown()
            }
          }
          if (resumedFlag.get() && st.phase == BenchPhase.IDLE) {
            postResumeLatch.countDown()
          }
        }
        presenter.addListener(yieldListener)
        val yielded: Boolean
        val rangeAtYield: TextRange?
        val rangeKeptDuringYield: Boolean
        val postResumeOk: Boolean
        val postResumeRangeStart: Int
        try {
          presenter.speak(silentOverride = true)
          if (!firstRangeLatch.await(60, TimeUnit.SECONDS)) {
            failureDetail = "Timed out waiting for first range on ${loaded.family}"
            break
          }
          yielded = presenter.giveWay(1000)
          if (presenter.state.phase != BenchPhase.YIELDED) {
            failureDetail = "Expected YIELDED after giveWay on ${loaded.family}, got ${presenter.state.phase}"
            break
          }
          rangeAtYield = presenter.state.currentRange
          Thread.sleep(150L)
          val rangeAfterHold = presenter.state.currentRange
          rangeKeptDuringYield = rangeAtYield != null &&
            rangeAfterHold == rangeAtYield &&
            BenchTestHelpers.isUtf16Boundary(longText, rangeAtYield.start) &&
            BenchTestHelpers.isUtf16Boundary(longText, rangeAtYield.end)

          resumedFlag.set(true)
          presenter.resume()
          val phaseAfterResume = presenter.state.phase
          val resumedProgressed = postResumeLatch.await(30, TimeUnit.SECONDS)
          val postRange = postResumeRangeRef.get()
          postResumeRangeStart = postRange?.start ?: (rangeAtYield?.start ?: -1)
          postResumeOk = (phaseAfterResume == BenchPhase.SPEAKING || phaseAfterResume == BenchPhase.IDLE) &&
            resumedProgressed &&
            (rangeAtYield != null && postResumeRangeStart >= rangeAtYield.start)

          // Cleanly stop any remaining speech from sub-test A before sub-test B.
          presenter.stop()
          awaitPhase(presenter, BenchPhase.IDLE, 15_000L)
          speakExecutor.submit {}.get(15, TimeUnit.SECONDS)
        } finally {
          presenter.removeListener(yieldListener)
        }
        if (!rangeKeptDuringYield) {
          failureDetail = "currentRange not preserved during giveWay on ${loaded.family} (range=$rangeAtYield)"
          break
        }
        if (!postResumeOk) {
          failureDetail = "resume did not progress cleanly on ${loaded.family}"
          break
        }

        // Sub-test B: dedicated stop() mid-speech unblocks native speak and returns to IDLE cleanly.
        val stopRangeLatch = CountDownLatch(1)
        val stopListener: (BenchUiState) -> Unit = { st ->
          if (st.currentRange != null) stopRangeLatch.countDown()
        }
        presenter.addListener(stopListener)
        val stopOk: Boolean
        try {
          presenter.speak(silentOverride = true)
          if (!stopRangeLatch.await(60, TimeUnit.SECONDS)) {
            failureDetail = "Timed out waiting for range before stop on ${loaded.family}"
            break
          }
          presenter.stop()
          val idleOk = awaitPhase(presenter, BenchPhase.IDLE, 15_000L)
          speakExecutor.submit {}.get(15, TimeUnit.SECONDS)
          stopOk = idleOk && presenter.state.phase == BenchPhase.IDLE && presenter.state.error == null
        } finally {
          presenter.removeListener(stopListener)
        }
        if (!stopOk) {
          failureDetail = "stop() failed on ${loaded.family} (phase=${presenter.state.phase} err=${presenter.state.error})"
          break
        }

        // Sub-test C: explicit route choice (AUTO -> forced CPU + silent speak -> restore AUTO).
        presenter.setRoute(Route.CPU)
        if (!awaitLoadedIdle(presenter, 60_000L) || presenter.state.activeRoute != Route.CPU || presenter.state.error != null) {
          failureDetail = "setRoute(CPU) failed on ${loaded.family} (active=${presenter.state.activeRoute} err=${presenter.state.error})"
          break
        }
        presenter.setText(shortText)
        presenter.speak(silentOverride = true)
        if (!awaitPhase(presenter, BenchPhase.IDLE, 120_000L) || presenter.state.error != null) {
          failureDetail = "Forced CPU speak failed on ${loaded.family} (err=${presenter.state.error})"
          break
        }
        val cpuTimings = presenter.state.lastTimings
        if (cpuTimings == null || cpuTimings.route != Route.CPU || cpuTimings.samples <= 0L || cpuTimings.gapCount != 0) {
          failureDetail = "Forced CPU speak timings invalid on ${loaded.family}: $cpuTimings"
          break
        }

        presenter.setRoute(Route.AUTO)
        if (!awaitLoadedIdle(presenter, 60_000L) || presenter.state.activeRoute != initialRoute || presenter.state.error != null) {
          failureDetail = "setRoute(AUTO) restore failed on ${loaded.family} (expected=$initialRoute actual=${presenter.state.activeRoute} err=${presenter.state.error})"
          break
        }

        resultsJson.put(
          JSONObject()
            .put("model_id", loaded.id)
            .put("family", loaded.family)
            .put("access_mode", accessModes[entry.id] ?: "")
            .put("initial_route", initialRoute.name)
            .put("cpu_route_spoken", cpuTimings.route.name)
            .put("restored_auto_route", presenter.state.activeRoute?.name ?: "")
            .put("yielded", yielded)
            .put("range_at_yield_start", rangeAtYield?.start ?: -1)
            .put("range_at_yield_end", rangeAtYield?.end ?: -1)
            .put("range_kept_during_yield", rangeKeptDuringYield)
            .put("post_resume_range_start", postResumeRangeStart)
            .put("post_resume_ok", postResumeOk)
            .put("stop_ok", stopOk)
            .put("cpu_samples", cpuTimings.samples)
            .put("cpu_gap_count", cpuTimings.gapCount),
        )
      }

      val allDistinct = distinctFamilies.size == localEntries.size
      BenchTestHelpers.emitResult(
        "02_presenter_controls_all",
        JSONObject()
          .put("passed", failureDetail == null && allDistinct)
          .put("model_count", localEntries.size)
          .put("distinct_family_count", distinctFamilies.size)
          .put("results", resultsJson)
          .put("error", failureDetail ?: JSONObject.NULL),
      )

      assertNull("Controls all-models failed: $failureDetail", failureDetail)
      assertEquals("Expected ${localEntries.size} distinct families", localEntries.size, distinctFamilies.size)
    } finally {
      presenter.close()
      speakExecutor.shutdownNow()
      loadExecutor.shutdownNow()
    }
  }
}
