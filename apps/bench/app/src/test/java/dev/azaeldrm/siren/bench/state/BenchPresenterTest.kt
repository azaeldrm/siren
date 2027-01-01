// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import dev.azaeldrm.siren.CatalogEntry
import dev.azaeldrm.siren.DownloadError
import dev.azaeldrm.siren.ErrorKind
import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakListener
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.SpeakResult
import dev.azaeldrm.siren.Voice
import java.io.File
import java.util.concurrent.Executor
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchPresenterTest {

  private fun catalogEntry(id: String, name: String, family: String = "fam-a", bytes: Long = 1000L): CatalogEntry =
    CatalogEntry(
      id = id,
      family = family,
      name = name,
      languages = listOf("en-US"),
      license = "MIT",
      defaultVoice = "v1",
      published = true,
      files = emptyList(),
      voices = emptyList(),
      totalBytes = bytes,
    )

  private fun modelInfo(
    id: String,
    family: String = "fam-a",
    sampleRate: Int = 24000,
    minSpeed: Float = 0.5f,
    maxSpeed: Float = 2.0f,
    defaultVoice: String = "v1",
  ): ModelInfo = ModelInfo(
    id = id,
    name = "Model $id",
    family = family,
    license = "MIT",
    memoryBytes = 0L,
    sampleRate = sampleRate,
    minSpeed = minSpeed,
    maxSpeed = maxSpeed,
    voiceCount = 2,
    defaultVoice = defaultVoice,
  )

  private class FakeClock(
    var wall: Long = 1_000L,
    var nanos: Long = 1_000_000_000L,
    var elapsed: Long = 500L,
    var uptime: Long = 400L,
  ) : BenchClock {
    override fun wallTimeMs(): Long = wall
    override fun nanoTime(): Long = nanos
    override fun elapsedRealtimeMs(): Long = elapsed
    override fun uptimeMillis(): Long = uptime
  }

  private class FakeEngine(
    override val model: ModelInfo,
    override val route: Route = Route.CPU,
    override val voices: List<Voice> = listOf(
      Voice("v1", "Voice One", "en-US"),
      Voice("v2", "Voice Two", "en-US"),
    ),
  ) : BenchEngine {
    var closed = false
    var closeCount = 0

    override fun speak(text: String, options: SpeakOptions, listener: SpeakListener): SpeakResult =
      SpeakResult(
        job = options.job,
        route = route,
        fellBack = false,
        fallbackReason = null,
        hardwareWaitMs = 0.0,
        firstOutputMs = 10.0,
        totalMs = 20.0,
        stopped = false,
        fallbacks = 0,
        unknownSymbols = 0,
        textDone = text.length,
        samples = 100L,
        cpuMs = 15.0,
      )

    override fun cancel(job: Long) = Unit

    override fun yieldHardware(timeoutMs: Int): Boolean = true

    override fun resumeHardware() = Unit

    override fun close() {
      closed = true
      closeCount++
    }
  }

  private class FakeCatalog : BenchCatalog {
    val entries = mutableListOf<CatalogEntry>()
    val locals = mutableListOf<LocalModelEntry>()
    val states = mutableMapOf<String, ModelState>()
    val folders = mutableMapOf<String, File>()
    val paused = mutableListOf<String>()
    val deleted = mutableListOf<String>()
    val downloadListeners = mutableMapOf<String, (ModelState) -> Unit>()
    val lastMobileData = mutableMapOf<String, Boolean>()
    var closed = false

    override val catalog: List<CatalogEntry>
      get() = entries.toList()

    override fun localModels(): List<LocalModelEntry> = locals.toList()

    override fun state(id: String): ModelState = states[id] ?: ModelState.Missing

    override fun download(id: String, mobileData: Boolean, listener: (ModelState) -> Unit) {
      lastMobileData[id] = mobileData
      downloadListeners[id] = listener
    }

    override fun pause(id: String) {
      paused.add(id)
    }

    override fun folder(id: String): File? = folders[id]

    override fun delete(id: String) {
      deleted.add(id)
      folders.remove(id)
      states[id] = ModelState.Missing
      locals.removeAll { it.id == id }
    }

    override fun close() {
      closed = true
    }
  }

  private class FakeEngineFactory(
    private val loader: (File, SirenOptions) -> BenchEngine,
  ) : BenchEngineFactory {
    val requests: MutableList<Pair<File, SirenOptions>> = java.util.Collections.synchronizedList(mutableListOf())
    val created: MutableList<FakeEngine> = java.util.Collections.synchronizedList(mutableListOf())

    override fun load(modelDir: File, options: SirenOptions): BenchEngine {
      requests.add(modelDir to options)
      val engine = loader(modelDir, options)
      if (engine is FakeEngine) created.add(engine)
      return engine
    }

    override fun verifyModel(modelDir: File) = Unit
  }

  private class FakeSpeakController : BenchSpeakController {
    var lastSpeakRequest: SpeakRequest? = null
    var lastSpeakCallbacks: SpeakRunCallbacks? = null
    var lastLoopRequest: LoopRequest? = null
    var lastLoopCallbacks: LoopRunCallbacks? = null
    var stopCount = 0
    var giveWayResult = true
    var giveWayCount = 0
    var resumeCount = 0
    var throwOnSpeak: Throwable? = null

    override fun startSpeak(request: SpeakRequest, callbacks: SpeakRunCallbacks) {
      lastSpeakRequest = request
      lastSpeakCallbacks = callbacks
      throwOnSpeak?.let { throw it }
    }

    override fun stop() {
      stopCount++
    }

    override fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean {
      giveWayCount++
      return giveWayResult
    }

    override fun resume(engine: BenchEngine) {
      resumeCount++
    }

    override fun startLoop(request: LoopRequest, callbacks: LoopRunCallbacks) {
      lastLoopRequest = request
      lastLoopCallbacks = callbacks
    }
  }

  private class QueueExecutor : Executor {
    private val queue = ArrayDeque<Runnable>()

    override fun execute(command: Runnable) {
      queue.add(command)
    }

    fun runNext() {
      queue.removeFirst().run()
    }

    fun runAll() {
      while (queue.isNotEmpty()) {
        queue.removeFirst().run()
      }
    }
  }

  private fun telemetry(memMb: Double = 128.0, thermal: Int = 1, battery: Int = 80, charging: Boolean = true, screenOn: Boolean = true) =
    DeviceTelemetry(
      memoryMb = memMb,
      vmHwmKb = 150_000L,
      vmRssKb = 131_072L,
      thermalStatus = thermal,
      batteryPercent = battery,
      charging = charging,
      screenOn = screenOn,
    )

  @Test
  fun refreshModelsMergesCatalogAndLocalAndAutoSelectsInstalled() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A", "fam-a", 100L))
      entries.add(catalogEntry("model-b", "Model B", "fam-b", 200L))
      locals.add(LocalModelEntry("model-b", "Model B Local", File("/local/model-b"), 220L))
      locals.add(LocalModelEntry("model-c", "Model C Local", File("/local/model-c"), 300L))
      states["model-a"] = ModelState.Missing
      states["model-b"] = ModelState.Missing
    }
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, cfg -> FakeEngine(modelInfo("model-b", "fam-b"), cfg.route) },
      speakController = FakeSpeakController(),
    )

    presenter.refreshModels()

    val models = presenter.state.models
    assertEquals(3, models.size)
    assertEquals(ModelSource.CATALOG, models[0].source)
    assertFalse(models[0].installed)
    // Uninstalled catalog entry is overridden by local sideloaded folder with the same ID.
    assertEquals(ModelSource.LOCAL_ADB, models[1].source)
    assertTrue(models[1].installed)
    assertEquals("/local/model-b", models[1].folderPath)
    assertEquals(ModelSource.LOCAL_ADB, models[2].source)
    assertEquals("model-b", presenter.state.selectedModelId)

    // Installed catalog entry takes precedence over local copy with same ID.
    catalog.folders["model-a"] = File("/catalog/model-a")
    catalog.states["model-a"] = ModelState.Ready
    catalog.locals.add(LocalModelEntry("model-a", "Model A Local", File("/local/model-a"), 99L))
    presenter.refreshModels()
    val aItem = presenter.state.models.first { it.id == "model-a" }
    assertEquals(ModelSource.CATALOG, aItem.source)
    assertEquals("/catalog/model-a", aItem.folderPath)
    // Existing selection is preserved.
    assertEquals("model-b", presenter.state.selectedModelId)
  }

  @Test
  fun selectInstalledModelLoadsAndPopulatesModelMetadata() {
    val clock = FakeClock()
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A", "fam-a"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val factory = FakeEngineFactory { _, cfg ->
      clock.nanos += 42_500_000L
      FakeEngine(
        model = modelInfo("model-a", "fam-a", sampleRate = 24000, minSpeed = 0.5f, maxSpeed = 2.0f, defaultVoice = "v2"),
        route = Route.GPU,
        voices = listOf(Voice("v1", "Voice One", "en-US"), Voice("v2", "Voice Two", "en-US")),
      )
    }
    val observed = mutableListOf<BenchUiState>()
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = factory,
      speakController = FakeSpeakController(),
      telemetryReader = { telemetry(memMb = 256.0) },
      clock = clock,
    )
    presenter.addListener { observed.add(it) }
    presenter.refreshModels()
    presenter.selectModel("model-a")

    val st = presenter.state
    assertEquals(BenchPhase.IDLE, st.phase)
    assertEquals("model-a", st.loadedModel?.id)
    assertEquals("v2", st.selectedVoiceId)
    assertEquals(2, st.voices.size)
    assertEquals(24000, st.sampleRate)
    assertEquals(0.5f, st.minSpeed, 0.0001f)
    assertEquals(2.0f, st.maxSpeed, 0.0001f)
    assertTrue(st.speedAdjustable)
    assertEquals(Route.GPU, st.activeRoute)
    assertEquals(42.5, st.loadMs, 0.001)
    assertEquals(256.0, st.telemetry.memoryMb, 0.001)
    assertTrue(observed.any { it.phase == BenchPhase.LOADING })
    assertEquals(Route.AUTO, factory.requests.single().second.route)
  }

  @Test
  fun speedClampsForVariableModelAndPinsForFixedSpeedModel() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("var", "Var Model", "fam-a"))
      entries.add(catalogEntry("fixed", "Fixed Model", "fam-b"))
      folders["var"] = File("/models/var")
      folders["fixed"] = File("/models/fixed")
      states["var"] = ModelState.Ready
      states["fixed"] = ModelState.Ready
    }
    val factory = FakeEngineFactory { dir, _ ->
      if (dir.name == "var") {
        FakeEngine(modelInfo("var", "fam-a", minSpeed = 0.5f, maxSpeed = 2.0f))
      } else {
        FakeEngine(modelInfo("fixed", "fam-b", minSpeed = 1.0f, maxSpeed = 1.0f))
      }
    }
    val presenter = BenchPresenter(catalog, factory, FakeSpeakController())
    presenter.refreshModels()
    presenter.selectModel("var")

    assertTrue(presenter.state.speedAdjustable)
    presenter.setSpeed(0.1f)
    assertEquals(0.5f, presenter.state.speed, 0.0001f)
    presenter.setSpeed(5.0f)
    assertEquals(2.0f, presenter.state.speed, 0.0001f)
    presenter.setSpeed(1.25f)
    assertEquals(1.25f, presenter.state.speed, 0.0001f)

    presenter.selectModel("fixed")
    assertFalse(presenter.state.speedAdjustable)
    assertEquals(1.0f, presenter.state.speed, 0.0001f)
    presenter.setSpeed(1.5f)
    assertEquals(1.0f, presenter.state.speed, 0.0001f)
  }

  @Test
  fun downloadPauseFailReadyAutoLoadAndDeleteLifecycle() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A", "fam-a", bytes = 1000L))
      states["model-a"] = ModelState.Missing
    }
    val factory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a", "fam-a")) }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(catalog, factory, controller)
    presenter.refreshModels()
    assertEquals("model-a", presenter.state.selectedModelId)

    presenter.setMobileDataAllowed(true)
    presenter.downloadModel("model-a")
    assertEquals(true, catalog.lastMobileData["model-a"])

    val cb = catalog.downloadListeners.getValue("model-a")
    cb(ModelState.Waiting)
    assertEquals(ModelState.Waiting, presenter.state.selectedModel?.downloadState)

    cb(ModelState.Downloading(500L, 1000L, 50))
    assertEquals(ModelState.Downloading(500L, 1000L, 50), presenter.state.selectedModel?.downloadState)

    cb(ModelState.Verifying)
    assertEquals(ModelState.Verifying, presenter.state.selectedModel?.downloadState)

    cb(ModelState.Failed(DownloadError.CONNECTION, "network dropped"))
    assertEquals("DOWNLOAD_CONNECTION", presenter.state.error?.code)
    assertEquals("network dropped", presenter.state.error?.message)

    presenter.pauseDownload("model-a")
    assertEquals(listOf("model-a"), catalog.paused)

    catalog.folders["model-a"] = File("/models/a")
    catalog.states["model-a"] = ModelState.Ready
    cb(ModelState.Ready)
    // Auto-loaded because it is selected and previously unloaded.
    assertEquals("model-a", presenter.state.loadedModel?.id)
    assertNull(presenter.state.error)

    val loadedEngine = factory.created.single()
    presenter.deleteModel("model-a")
    assertTrue(loadedEngine.closed)
    assertNull(presenter.state.loadedModel)
    assertEquals(listOf("model-a"), catalog.deleted)
  }

  @Test
  fun setRouteReloadsInstalledModelWithNewRoute() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val factory = FakeEngineFactory { _, cfg -> FakeEngine(modelInfo("model-a"), route = cfg.route) }
    val presenter = BenchPresenter(catalog, factory, FakeSpeakController())
    presenter.refreshModels()
    presenter.selectModel("model-a")

    presenter.setRoute(Route.GPU)

    assertEquals(Route.GPU, presenter.state.selectedRoute)
    assertEquals(Route.GPU, presenter.state.activeRoute)
    assertEquals(2, factory.requests.size)
    assertEquals(Route.GPU, factory.requests[1].second.route)
    assertTrue(factory.created[0].closed)
    assertFalse(factory.created[1].closed)
  }

  @Test
  fun voiceSelectionValidatesAgainstLoadedVoices() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a")) },
      speakController = FakeSpeakController(),
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")

    presenter.setVoice("v2")
    assertEquals("v2", presenter.state.selectedVoiceId)
    assertNull(presenter.state.error)

    presenter.setVoice("missing-voice")
    assertEquals("v2", presenter.state.selectedVoiceId)
    assertEquals("VOICE", presenter.state.error?.code)
  }

  @Test
  fun speakLifecycleUpdatesRangeTimingsAndTelemetry() {
    val clock = FakeClock()
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val controller = FakeSpeakController()
    var mem = 100.0
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, _ ->
        clock.nanos += 30_000_000L
        FakeEngine(modelInfo("model-a"), route = Route.NPU)
      },
      speakController = controller,
      telemetryReader = { telemetry(memMb = mem) },
      clock = clock,
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")
    presenter.setText("Sample text for testing.")
    presenter.setPronunciationRules(false)
    mem = 180.0

    presenter.speak()

    assertEquals(BenchPhase.SPEAKING, presenter.state.phase)
    assertFalse(controller.lastSpeakRequest!!.options.pronunciationRules)

    val range = TextRange(0, 6, 0)
    controller.lastSpeakCallbacks!!.onTextRange(range)
    assertEquals(range, presenter.state.currentRange)

    controller.lastSpeakCallbacks!!.onCompleted(
      BenchTimings(
        route = Route.CPU,
        firstAudioMs = 120.0,
        totalMs = 500.0,
        cpuMs = 210.0,
        audioMs = 900.0,
        samples = 21600L,
        gapCount = 1,
        totalGapMs = 12.5,
        maxGapMs = 12.5,
      ),
      activeRoute = Route.CPU,
    )

    val st = presenter.state
    assertEquals(BenchPhase.IDLE, st.phase)
    assertNull(st.currentRange)
    assertEquals(Route.CPU, st.activeRoute)
    assertEquals(30.0, st.lastTimings!!.loadMs, 0.001)
    assertEquals(120.0, st.lastTimings!!.firstAudioMs, 0.001)
    assertEquals(500.0, st.lastTimings!!.totalMs, 0.001)
    assertEquals(210.0, st.lastTimings!!.cpuMs, 0.001)
    assertEquals(1, st.lastTimings!!.gapCount)
    assertEquals(180.0, st.telemetry.memoryMb, 0.001)
  }

  @Test
  fun giveWayResumeAndStopPreserveRangeAndClearErrorOnCancel() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(
      catalog,
      FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a")) },
      controller,
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")
    presenter.speak()

    val range = TextRange(7, 20, 1)
    controller.lastSpeakCallbacks!!.onTextRange(range)
    assertTrue(presenter.giveWay(timeoutMs = 750))
    assertEquals(BenchPhase.YIELDED, presenter.state.phase)
    assertEquals(range, presenter.state.currentRange)
    assertEquals(1, controller.giveWayCount)

    presenter.resume()
    assertEquals(BenchPhase.SPEAKING, presenter.state.phase)
    assertEquals(range, presenter.state.currentRange)
    assertEquals(1, controller.resumeCount)

    presenter.stop()
    assertEquals(1, controller.stopCount)
    assertEquals(BenchPhase.IDLE, presenter.state.phase)
    assertNull(presenter.state.currentRange)
    assertNull(presenter.state.error)
  }

  @Test
  fun speakErrorsAndBlankTextSurfaceCleanBenchErrorsWithoutSpokenText() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(
      catalog,
      FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a")) },
      controller,
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")

    presenter.setText("   ")
    presenter.speak()
    assertEquals("TEXT", presenter.state.error?.code)
    assertEquals(BenchPhase.IDLE, presenter.state.phase)

    val secretText = "PRIVATE_PHRASE_MUST_NOT_LEAK"
    presenter.setText(secretText)
    for (kind in listOf(ErrorKind.HARDWARE_FAILED, ErrorKind.INPUT, ErrorKind.TIMEOUT)) {
      controller.throwOnSpeak = SirenException(kind, kind.retryable, "engine ${kind.name.lowercase()}")
      presenter.speak()
      assertEquals(BenchPhase.IDLE, presenter.state.phase)
      assertEquals(kind.name, presenter.state.error?.code)
      assertFalse(presenter.state.error!!.message.contains(secretText))
    }
  }

  @Test
  fun loopTransitionsThroughProgressToSummary() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(
      catalog,
      FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a", "fam-a")) },
      controller,
      telemetryReader = { telemetry(memMb = 140.0, thermal = 2) },
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")

    presenter.startLoop(durationSecs = 120, silent = true, readingPaceSecs = 0)
    assertEquals(BenchPhase.LOOP_RUNNING, presenter.state.phase)
    assertEquals(120, controller.lastLoopRequest!!.durationSecs)
    assertTrue(controller.lastLoopRequest!!.silent)

    val progress = LoopProgress(
      runId = "run-1",
      iterations = 3,
      elapsedMs = 15_000L,
      targetSecs = 120,
      readingPaceSecs = 0,
      silent = true,
      routeUsed = Route.GPU,
      gapCount = 0,
      totalGapMs = 0.0,
      maxGapMs = 0.0,
      asleepDeltaMs = 0L,
      lastFirstAudioMs = 80.0,
      lastTotalMs = 450.0,
    )
    val range = TextRange(0, 10, 0)
    controller.lastLoopCallbacks!!.onProgress(progress, range)
    assertEquals(progress, presenter.state.loopProgress)
    assertEquals(range, presenter.state.currentRange)
    assertEquals(Route.GPU, presenter.state.activeRoute)

    val summary = LoopRunSummary(
      runId = "run-1",
      modelId = "model-a",
      modelFamily = "fam-a",
      sampleRate = 24000,
      routeRequested = "AUTO",
      routeUsed = "GPU",
      silent = true,
      loopSecsRequested = 120,
      readingPaceSecs = 0,
      iterations = 24,
      elapsedWallMs = 120_050L,
      elapsedUptimeMs = 120_050L,
      asleepDeltaMs = 0L,
      gapCount = 0,
      totalGapMs = 0.0,
      maxGapMs = 0.0,
      totalAudioMs = 110_000.0,
      totalSamples = 2_640_000L,
      totalCpuMs = 55_000.0,
      lastFirstAudioMs = 78.0,
      telemetryStart = telemetry(memMb = 120.0, thermal = 0),
      telemetryEnd = telemetry(memMb = 140.0, thermal = 2),
    )
    controller.lastLoopCallbacks!!.onCompleted(summary)

    assertEquals(BenchPhase.IDLE, presenter.state.phase)
    assertNull(presenter.state.loopProgress)
    assertNull(presenter.state.currentRange)
    assertEquals(summary, presenter.state.lastLoopSummary)
    assertEquals(140.0, presenter.state.telemetry.memoryMb, 0.001)
  }

  @Test
  fun queuedStaleLoadIsSkippedBeforeCallingEngineFactory() {
    val executor = QueueExecutor()
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      entries.add(catalogEntry("model-b", "Model B"))
      folders["model-a"] = File("/models/a")
      folders["model-b"] = File("/models/b")
      states["model-a"] = ModelState.Ready
      states["model-b"] = ModelState.Ready
    }
    val factory = FakeEngineFactory { dir, _ ->
      FakeEngine(modelInfo(if (dir.name == "a") "model-a" else "model-b"))
    }
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = factory,
      speakController = FakeSpeakController(),
      loadExecutor = executor,
    )
    presenter.refreshModels()

    presenter.selectModel("model-a")
    assertEquals(BenchPhase.LOADING, presenter.state.phase)

    presenter.selectModel("model-b")
    assertEquals(BenchPhase.LOADING, presenter.state.phase)

    // Queued stale task is skipped before calling engineFactory.load.
    executor.runNext()
    assertEquals(0, factory.created.size)
    assertEquals(BenchPhase.LOADING, presenter.state.phase)
    assertNull(presenter.state.loadedModel)

    executor.runNext()
    assertEquals(1, factory.created.size)
    assertFalse(factory.created[0].closed)
    assertEquals(BenchPhase.IDLE, presenter.state.phase)
    assertEquals("model-b", presenter.state.loadedModel?.id)
  }

  @Test
  fun staleInFlightLoadIsClosedAndDoesNotOverwriteNewerModel() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      entries.add(catalogEntry("model-b", "Model B"))
      folders["model-a"] = File("/models/a")
      folders["model-b"] = File("/models/b")
      states["model-a"] = ModelState.Ready
      states["model-b"] = ModelState.Ready
    }
    val modelAEntered = java.util.concurrent.CountDownLatch(1)
    val releaseModelA = java.util.concurrent.CountDownLatch(1)
    val pool = java.util.concurrent.Executors.newFixedThreadPool(2)
    try {
      val factory = FakeEngineFactory { dir, _ ->
        if (dir.name == "a") {
          modelAEntered.countDown()
          releaseModelA.await(5, java.util.concurrent.TimeUnit.SECONDS)
          FakeEngine(modelInfo("model-a"))
        } else {
          FakeEngine(modelInfo("model-b"))
        }
      }
      val presenter = BenchPresenter(
        catalog = catalog,
        engineFactory = factory,
        speakController = FakeSpeakController(),
        loadExecutor = pool,
      )
      presenter.refreshModels()

      presenter.selectModel("model-a")
      assertTrue(modelAEntered.await(5, java.util.concurrent.TimeUnit.SECONDS))

      // Switch to model-b while model-a is still in flight inside engineFactory.load.
      presenter.selectModel("model-b")
      releaseModelA.countDown()

      val deadline = System.nanoTime() + 5_000_000_000L
      while (System.nanoTime() < deadline) {
        if (presenter.state.phase == BenchPhase.IDLE && factory.created.size == 2) break
        Thread.sleep(10L)
      }
      val staleEngine = factory.created.first { it.model.id == "model-a" }
      val activeEngine = factory.created.first { it.model.id == "model-b" }
      val closeDeadline = System.nanoTime() + 5_000_000_000L
      while (!staleEngine.closed && System.nanoTime() < closeDeadline) {
        Thread.sleep(10L)
      }

      assertTrue("stale engine must be closed immediately", staleEngine.closed)
      assertFalse(activeEngine.closed)
      assertEquals(BenchPhase.IDLE, presenter.state.phase)
      assertEquals("model-b", presenter.state.loadedModel?.id)
    } finally {
      releaseModelA.countDown()
      pool.shutdownNow()
    }
  }

  @Test
  fun closeStopsControllerAndClosesEngineAndCatalog() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val factory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a")) }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(catalog, factory, controller)
    presenter.refreshModels()
    presenter.selectModel("model-a")
    assertNotNull(presenter.state.loadedModel)

    presenter.close()
    assertEquals(1, controller.stopCount)
    assertTrue(factory.created.single().closed)
    assertTrue(catalog.closed)
  }

  @Test
  fun downloadModelRejectsLocalAndUnknownIdsWithoutThrowing() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("cat-a", "Catalog A"))
      states["cat-a"] = ModelState.Missing
      locals.add(LocalModelEntry("local-only", "Local Only", File("/local/only"), 500L))
    }
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("local-only")) },
      speakController = FakeSpeakController(),
    )
    presenter.refreshModels()

    presenter.downloadModel("local-only")
    assertEquals("DOWNLOAD_UNSUPPORTED", presenter.state.error?.code)
    assertFalse(catalog.downloadListeners.containsKey("local-only"))

    presenter.downloadModel("does-not-exist")
    assertEquals("DOWNLOAD_UNSUPPORTED", presenter.state.error?.code)
    assertFalse(catalog.downloadListeners.containsKey("does-not-exist"))
  }

  @Test
  fun deletingSelectedLocalOnlyModelUpdatesSelection() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("cat-a", "Catalog A"))
      states["cat-a"] = ModelState.Missing
      locals.add(LocalModelEntry("local-only", "Local Only", File("/local/only"), 500L))
    }
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("local-only")) },
      speakController = FakeSpeakController(),
    )
    presenter.refreshModels()
    assertEquals("local-only", presenter.state.selectedModelId)

    presenter.deleteModel("local-only")
    assertEquals("cat-a", presenter.state.selectedModelId)
    assertNull(presenter.state.loadedModel)
  }

  @Test
  fun lateCompletionAfterStopIsIgnored() {
    val catalog = FakeCatalog().apply {
      entries.add(catalogEntry("model-a", "Model A"))
      folders["model-a"] = File("/models/a")
      states["model-a"] = ModelState.Ready
    }
    val controller = FakeSpeakController()
    val presenter = BenchPresenter(
      catalog = catalog,
      engineFactory = FakeEngineFactory { _, _ -> FakeEngine(modelInfo("model-a", "fam-a")) },
      speakController = controller,
    )
    presenter.refreshModels()
    presenter.selectModel("model-a")

    presenter.startLoop(durationSecs = 120, silent = true, readingPaceSecs = 0)
    val staleCallbacks = controller.lastLoopCallbacks!!
    presenter.stop()
    assertEquals(BenchPhase.IDLE, presenter.state.phase)

    staleCallbacks.onCompleted(
      LoopRunSummary(
        runId = "stale-run",
        modelId = "model-a",
        modelFamily = "fam-a",
        sampleRate = 24000,
        routeRequested = "AUTO",
        routeUsed = "NPU",
        silent = true,
        loopSecsRequested = 120,
        readingPaceSecs = 0,
        iterations = 1,
        elapsedWallMs = 1000L,
        elapsedUptimeMs = 1000L,
        asleepDeltaMs = 0L,
        gapCount = 0,
        totalGapMs = 0.0,
        maxGapMs = 0.0,
        totalAudioMs = 500.0,
        totalSamples = 12000L,
        totalCpuMs = 100.0,
        lastFirstAudioMs = 20.0,
        telemetryStart = telemetry(),
        telemetryEnd = telemetry(),
      ),
    )

    assertNull("late onCompleted after stop must be ignored", presenter.state.lastLoopSummary)
  }
}
