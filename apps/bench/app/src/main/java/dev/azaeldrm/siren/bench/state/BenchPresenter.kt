// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.nextJob
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.Executor

/**
 * Pure-Kotlin, thread-safe presenter driving [BenchUiState] for the internal bench app.
 *
 * Contains zero Android view/widget dependencies so every state transition is host-testable.
 * Privacy invariant: never logs spoken text or includes spoken text in [BenchError] messages.
 */
class BenchPresenter(
  private val catalog: BenchCatalog,
  private val engineFactory: BenchEngineFactory,
  private val speakController: BenchSpeakController,
  private val telemetryReader: TelemetryReader = TelemetryReader { DeviceTelemetry() },
  private val clock: BenchClock = SystemBenchClock,
  private val loadExecutor: Executor = Executor { it.run() },
) : AutoCloseable {

  private val lock = Any()
  private val listeners = CopyOnWriteArrayList<(BenchUiState) -> Unit>()

  private var currentState: BenchUiState = BenchUiState()
  private var loadedEngine: BenchEngine? = null
  private var loadGeneration: Long = 0L
  private var activeRunGeneration: Long = 0L
  private var closed: Boolean = false

  /** Current immutable UI state snapshot. */
  val state: BenchUiState
    get() = synchronized(lock) { currentState }

  /** Subscribes [listener] to state updates and immediately delivers the current snapshot. */
  fun addListener(listener: (BenchUiState) -> Unit) {
    listeners.add(listener)
    listener(state)
  }

  /** Unsubscribes [listener] from future state updates. */
  fun removeListener(listener: (BenchUiState) -> Unit) {
    listeners.remove(listener)
  }

  /**
   * Merges catalog entries with sideloaded local folders and refreshes installation state.
   * Auto-selects the first installed model (or first catalog model if none installed) when
   * [BenchUiState.selectedModelId] is `null`.
   */
  fun refreshModels() {
    val catalogEntries = catalog.catalog
    val localEntries = catalog.localModels()

    val merged = LinkedHashMap<String, BenchModelItem>(catalogEntries.size + localEntries.size)
    for (entry in catalogEntries) {
      val dlState = catalog.state(entry.id)
      val folder = catalog.folder(entry.id)
      merged[entry.id] = BenchModelItem(
        id = entry.id,
        name = entry.name,
        totalBytes = entry.totalBytes,
        source = ModelSource.CATALOG,
        downloadState = dlState,
        installed = folder != null,
        folderPath = folder?.path,
      )
    }
    for (local in localEntries) {
      val existing = merged[local.id]
      if (existing == null || !existing.installed) {
        merged[local.id] = BenchModelItem(
          id = local.id,
          name = local.name,
          totalBytes = local.totalBytes,
          source = ModelSource.LOCAL_ADB,
          downloadState = ModelState.Ready,
          installed = true,
          folderPath = local.folder.path,
        )
      }
    }

    val items = merged.values.toList()
    updateState { s ->
      val nextSelected = s.selectedModelId
        ?.takeIf { id -> items.any { it.id == id } }
        ?: items.firstOrNull { it.installed }?.id
        ?: items.firstOrNull { it.source == ModelSource.CATALOG }?.id
        ?: items.firstOrNull()?.id
      s.copy(
        models = items,
        selectedModelId = nextSelected,
      )
    }
  }

  /**
   * Selects model [id]. If installed, loads it immediately on [loadExecutor]; otherwise unloads
   * any currently loaded engine so the UI reflects that [id] must be downloaded first.
   */
  fun selectModel(id: String) {
    val item = updateState { s ->
      s.copy(selectedModelId = id, error = null)
    }.models.firstOrNull { it.id == id }

    if (item?.folderPath != null) {
      loadSelectedModel()
    } else {
      unloadActiveEngine()
    }
  }

  /**
   * Loads the currently selected installed model on [loadExecutor] using a monotonic generation
   * counter so stale loads are discarded and closed cleanly if selection or route changes mid-load.
   */
  fun loadSelectedModel() {
    val prevEngine: BenchEngine?
    val shouldStop: Boolean
    val gen: Long
    val folderPath: String
    val route: Route

    synchronized(lock) {
      if (closed) return
      val item = currentState.models.firstOrNull { it.id == currentState.selectedModelId }
      val path = item?.folderPath
      if (path == null) {
        prevEngine = loadedEngine
        loadedEngine = null
        loadGeneration++
        activeRunGeneration++
        shouldStop = currentState.phase == BenchPhase.SPEAKING ||
          currentState.phase == BenchPhase.YIELDED ||
          currentState.phase == BenchPhase.LOOP_RUNNING
        val next = currentState.copy(
          phase = BenchPhase.IDLE,
          loadedModel = null,
          voices = emptyList(),
          selectedVoiceId = null,
          activeRoute = null,
          loadMs = 0.0,
          currentRange = null,
          loopProgress = null,
          error = BenchError("MODEL", "Selected model is not installed"),
        )
        currentState = next
        folderPath = ""
        gen = -1L
        route = currentState.selectedRoute
      } else {
        folderPath = path
        route = currentState.selectedRoute
        gen = ++loadGeneration
        activeRunGeneration++
        prevEngine = loadedEngine
        loadedEngine = null
        shouldStop = currentState.phase == BenchPhase.SPEAKING ||
          currentState.phase == BenchPhase.YIELDED ||
          currentState.phase == BenchPhase.LOOP_RUNNING
        currentState = currentState.copy(
          phase = BenchPhase.LOADING,
          error = null,
          currentRange = null,
          loopProgress = null,
          loadedModel = null,
          voices = emptyList(),
          selectedVoiceId = null,
          activeRoute = null,
          loadMs = 0.0,
        )
      }
    }

    if (shouldStop) {
      runCatching { speakController.stop() }
    }
    if (prevEngine != null) {
      runCatching { prevEngine.close() }
    }
    emitCurrent()
    if (gen < 0L) return

    loadExecutor.execute {
      if (isLoadStale(gen)) return@execute
      val startNs = clock.nanoTime()
      val config = SirenOptions(route = route, threads = 2, wakeLock = true)
      var candidate: BenchEngine? = null
      try {
        val engine = engineFactory.load(File(folderPath), config)
        candidate = engine
        val loadMs = ((clock.nanoTime() - startNs).coerceAtLeast(0L)) / 1_000_000.0
        val model = engine.model
        val voices = engine.voices
        val activeRoute = engine.route
        val telemetry = safeReadTelemetry()

        val stale = synchronized(lock) {
          if (closed || gen != loadGeneration) {
            true
          } else {
            loadedEngine = engine
            candidate = null
            val defaultVoice = model.defaultVoice
              .takeIf { dv -> dv.isNotEmpty() && voices.any { it.id == dv } }
              ?: voices.firstOrNull()?.id
            currentState = currentState.copy(
              loadedModel = model,
              voices = voices,
              selectedVoiceId = defaultVoice,
              activeRoute = activeRoute,
              speed = clampSpeed(currentState.speed, model),
              loadMs = loadMs,
              telemetry = telemetry,
              phase = BenchPhase.IDLE,
              error = null,
            )
            false
          }
        }
        if (stale) {
          runCatching { engine.close() }
          return@execute
        }
        emitCurrent()
      } catch (e: SirenException) {
        candidate?.let { runCatching { it.close() } }
        val telemetry = safeReadTelemetry()
        val updated = synchronized(lock) {
          if (closed || gen != loadGeneration) {
            false
          } else {
            loadedEngine = null
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              loadedModel = null,
              voices = emptyList(),
              selectedVoiceId = null,
              activeRoute = null,
              loadMs = 0.0,
              telemetry = telemetry,
              error = BenchError(e.kind.name, e.detail.ifBlank { e.kind.name }),
            )
            true
          }
        }
        if (updated) emitCurrent()
      } catch (t: Throwable) {
        candidate?.let { runCatching { it.close() } }
        val telemetry = safeReadTelemetry()
        val msg = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
        val updated = synchronized(lock) {
          if (closed || gen != loadGeneration) {
            false
          } else {
            loadedEngine = null
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              loadedModel = null,
              voices = emptyList(),
              selectedVoiceId = null,
              activeRoute = null,
              loadMs = 0.0,
              telemetry = telemetry,
              error = BenchError("LOAD", msg),
            )
            true
          }
        }
        if (updated) emitCurrent()
      }
    }
  }

  /**
   * Starts or resumes downloading model [id] and tracks progress in [BenchUiState.models].
   * Automatically loads [id] once [ModelState.Ready] arrives if it is selected and unloaded.
   */
  fun downloadModel(id: String) {
    val item = synchronized(lock) {
      if (closed) return
      currentState.models.firstOrNull { it.id == id }
    }
    if (item == null || item.source != ModelSource.CATALOG || item.installed) {
      val msg = when {
        item == null -> "Unknown model id"
        item.source != ModelSource.CATALOG -> "Local sideloaded models cannot be downloaded"
        else -> "Model is already installed"
      }
      updateState { s -> s.copy(error = BenchError("DOWNLOAD_UNSUPPORTED", msg)) }
      return
    }

    val mobileData = state.mobileDataAllowed
    runCatching {
      catalog.download(id, mobileData = mobileData) { modelState ->
        if (synchronized(lock) { closed }) return@download

        val readyFolder = if (modelState is ModelState.Ready) catalog.folder(id) else null
        var shouldAutoLoad = false

        updateState { s ->
          val updatedModels = s.models.map { existing ->
            if (existing.id != id) {
              existing
            } else if (modelState is ModelState.Ready) {
              existing.copy(
                downloadState = modelState,
                installed = readyFolder != null,
                folderPath = readyFolder?.path,
              )
            } else {
              existing.copy(downloadState = modelState)
            }
          }
          val nextError = when (modelState) {
            is ModelState.Failed -> BenchError("DOWNLOAD_${modelState.error.name}", modelState.message)
            is ModelState.Ready -> if (s.error?.code?.startsWith("DOWNLOAD_") == true) null else s.error
            else -> s.error
          }
          if (
            modelState is ModelState.Ready &&
            readyFolder != null &&
            id == s.selectedModelId &&
            s.loadedModel == null &&
            s.phase != BenchPhase.LOADING
          ) {
            shouldAutoLoad = true
          }
          s.copy(models = updatedModels, error = nextError)
        }

        if (shouldAutoLoad) {
          loadSelectedModel()
        }
      }
    }.onFailure { t ->
      val safeMessage = t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName
      updateState { s -> s.copy(error = BenchError("DOWNLOAD", safeMessage)) }
    }
  }

  /** Pauses an active or waiting download for [id] and refreshes model states. */
  fun pauseDownload(id: String) {
    catalog.pause(id)
    refreshModels()
  }

  /** Deletes model [id], unloading it first if it is currently active. */
  fun deleteModel(id: String) {
    val needsUnload = synchronized(lock) {
      currentState.selectedModelId == id && (loadedEngine != null || currentState.phase == BenchPhase.LOADING)
    }
    if (needsUnload) {
      unloadActiveEngine()
    }
    catalog.delete(id)
    refreshModels()
  }

  fun setMobileDataAllowed(allowed: Boolean) {
    updateState { it.copy(mobileDataAllowed = allowed) }
  }

  fun setSilentPlayback(silent: Boolean) {
    updateState { it.copy(silentPlayback = silent) }
  }

  /** Updates the requested execution [route], reloading the selected installed model if any. */
  fun setRoute(route: Route) {
    val shouldReload = updateState { s ->
      s.copy(selectedRoute = route)
    }.selectedModel?.folderPath != null
    if (shouldReload) {
      loadSelectedModel()
    }
  }

  /** Selects [voiceId] if offered by the loaded model; otherwise surfaces a `VOICE` error. */
  fun setVoice(voiceId: String) {
    updateState { s ->
      if (s.voices.any { it.id == voiceId }) {
        val nextError = if (s.error?.code == "VOICE") null else s.error
        s.copy(selectedVoiceId = voiceId, error = nextError)
      } else {
        s.copy(error = BenchError("VOICE", "Voice is not available for the loaded model"))
      }
    }
  }

  /** Updates playback speed, clamped to the loaded model's `[minSpeed, maxSpeed]` range. */
  fun setSpeed(speed: Float) {
    updateState { s ->
      val clamped = s.loadedModel?.let { clampSpeed(speed, it) }
        ?: if (speed.isFinite()) speed.coerceIn(0.5f, 2.0f) else 1.0f
      s.copy(speed = clamped)
    }
  }

  fun setPronunciationRules(enabled: Boolean) {
    updateState { it.copy(pronunciationRules = enabled) }
  }

  /** Updates the text buffer to speak. Never logged or copied into errors. */
  fun setText(text: String) {
    updateState { it.copy(text = text) }
  }

  /** Starts a single speak run for the current text buffer. */
  fun speak(silentOverride: Boolean? = null) {
    var request: SpeakRequest? = null
    var runGen = -1L
    var errorState: BenchUiState? = null

    synchronized(lock) {
      if (closed) return
      val engine = loadedEngine
      val model = currentState.loadedModel
      when {
        engine == null || model == null -> {
          errorState = currentState.copy(error = BenchError("MODEL", "Load a model before speaking"))
          currentState = errorState!!
        }
        currentState.phase != BenchPhase.IDLE -> {
          errorState = currentState.copy(
            error = BenchError("BUSY", "Cannot start speech while ${currentState.phase.name.lowercase()}"),
          )
          currentState = errorState!!
        }
        currentState.text.isBlank() -> {
          errorState = currentState.copy(error = BenchError("TEXT", "Enter text to speak"))
          currentState = errorState!!
        }
        else -> {
          runGen = ++activeRunGeneration
          val speed = clampSpeed(currentState.speed, model)
          val options = SpeakOptions(
            voice = currentState.selectedVoiceId,
            speed = speed,
            job = nextJob(),
            pronunciationRules = currentState.pronunciationRules,
          )
          request = SpeakRequest(
            engine = engine,
            text = currentState.text,
            options = options,
            silent = silentOverride ?: currentState.silentPlayback,
          )
          currentState = currentState.copy(
            phase = BenchPhase.SPEAKING,
            error = null,
            currentRange = null,
          )
        }
      }
    }

    errorState?.let {
      emit(it)
      return
    }
    val activeRequest = request ?: return
    emitCurrent()

    val callbacks = object : SpeakRunCallbacks {
      override fun onTextRange(range: TextRange) {
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(currentRange = range)
            true
          }
        }
        if (updated) emitCurrent()
      }

      override fun onCompleted(timings: BenchTimings, activeRoute: Route) {
        val telemetry = safeReadTelemetry()
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              activeRoute = activeRoute,
              lastTimings = timings.copy(loadMs = currentState.loadMs),
              telemetry = telemetry,
              currentRange = null,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }

      override fun onCancelled(partialTimings: BenchTimings?) {
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              currentRange = null,
              lastTimings = partialTimings?.copy(loadMs = currentState.loadMs) ?: currentState.lastTimings,
              error = null,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }

      override fun onError(error: BenchError) {
        val telemetry = safeReadTelemetry()
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              currentRange = null,
              telemetry = telemetry,
              error = error,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }
    }

    try {
      speakController.startSpeak(activeRequest, callbacks)
    } catch (e: SirenException) {
      callbacks.onError(BenchError(e.kind.name, e.detail.ifBlank { e.kind.name }))
    } catch (t: Throwable) {
      callbacks.onError(BenchError("SPEAK", t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName))
    }
  }

  /** Stops any active speech or loop and returns the UI state cleanly to [BenchPhase.IDLE]. */
  fun stop() {
    val wasActive = synchronized(lock) {
      val active = currentState.phase == BenchPhase.SPEAKING ||
        currentState.phase == BenchPhase.YIELDED ||
        currentState.phase == BenchPhase.LOOP_RUNNING
      if (active) {
        activeRunGeneration++
      }
      active
    }
    speakController.stop()
    if (wasActive) {
      val updated = synchronized(lock) {
        if (currentState.phase != BenchPhase.LOADING && currentState.phase != BenchPhase.IDLE) {
          currentState = currentState.copy(
            phase = BenchPhase.IDLE,
            currentRange = null,
            loopProgress = null,
            error = null,
          )
          true
        } else {
          false
        }
      }
      if (updated) emitCurrent()
    }
  }

  /** Yields hardware accelerators during active speech while preserving [BenchUiState.currentRange]. */
  fun giveWay(timeoutMs: Int = 1000): Boolean {
    val engine = synchronized(lock) {
      if (closed || currentState.phase != BenchPhase.SPEAKING) return false
      loadedEngine ?: return false
    }
    val yielded = speakController.giveWay(engine, timeoutMs)
    val updated = synchronized(lock) {
      if (!closed && currentState.phase == BenchPhase.SPEAKING) {
        currentState = currentState.copy(phase = BenchPhase.YIELDED)
        true
      } else {
        false
      }
    }
    if (updated) emitCurrent()
    return yielded
  }

  /** Resumes speech after [giveWay]. */
  fun resume() {
    val engine = synchronized(lock) {
      if (closed || currentState.phase != BenchPhase.YIELDED) return
      loadedEngine ?: return
    }
    speakController.resume(engine)
    val updated = synchronized(lock) {
      if (!closed && currentState.phase == BenchPhase.YIELDED) {
        currentState = currentState.copy(phase = BenchPhase.SPEAKING)
        true
      } else {
        false
      }
    }
    if (updated) emitCurrent()
  }

  /** Starts a continuous soak loop (default 120 seconds, silent). */
  fun startLoop(durationSecs: Int = 120, silent: Boolean = true, readingPaceSecs: Int = 0) {
    var request: LoopRequest? = null
    var runGen = -1L
    var errorState: BenchUiState? = null

    synchronized(lock) {
      if (closed) return
      val engine = loadedEngine
      val model = currentState.loadedModel
      when {
        engine == null || model == null -> {
          errorState = currentState.copy(error = BenchError("MODEL", "Load a model before starting a loop"))
          currentState = errorState!!
        }
        currentState.phase != BenchPhase.IDLE -> {
          errorState = currentState.copy(
            error = BenchError("BUSY", "Cannot start loop while ${currentState.phase.name.lowercase()}"),
          )
          currentState = errorState!!
        }
        currentState.text.isBlank() -> {
          errorState = currentState.copy(error = BenchError("TEXT", "Enter text to speak"))
          currentState = errorState!!
        }
        else -> {
          runGen = ++activeRunGeneration
          request = LoopRequest(
            engine = engine,
            text = currentState.text,
            voiceId = currentState.selectedVoiceId,
            speed = clampSpeed(currentState.speed, model),
            pronunciationRules = currentState.pronunciationRules,
            routeRequested = currentState.selectedRoute,
            durationSecs = durationSecs,
            readingPaceSecs = readingPaceSecs,
            silent = silent,
          )
          currentState = currentState.copy(
            phase = BenchPhase.LOOP_RUNNING,
            error = null,
            loopProgress = null,
            currentRange = null,
          )
        }
      }
    }

    errorState?.let {
      emit(it)
      return
    }
    val activeRequest = request ?: return
    emitCurrent()

    val callbacks = object : LoopRunCallbacks {
      override fun onProgress(progress: LoopProgress, range: TextRange?) {
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              loopProgress = progress,
              currentRange = range,
              activeRoute = progress.routeUsed ?: currentState.activeRoute,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }

      override fun onCompleted(summary: LoopRunSummary) {
        val telemetry = safeReadTelemetry()
        val routeUsed = Route.entries.firstOrNull { it.name == summary.routeUsed }
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              loopProgress = null,
              currentRange = null,
              lastLoopSummary = summary,
              activeRoute = routeUsed ?: currentState.activeRoute,
              telemetry = telemetry,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }

      override fun onError(error: BenchError) {
        val telemetry = safeReadTelemetry()
        val updated = synchronized(lock) {
          if (closed || runGen != activeRunGeneration) {
            false
          } else {
            currentState = currentState.copy(
              phase = BenchPhase.IDLE,
              loopProgress = null,
              currentRange = null,
              telemetry = telemetry,
              error = error,
            )
            true
          }
        }
        if (updated) emitCurrent()
      }
    }

    try {
      speakController.startLoop(activeRequest, callbacks)
    } catch (e: SirenException) {
      callbacks.onError(BenchError(e.kind.name, e.detail.ifBlank { e.kind.name }))
    } catch (t: Throwable) {
      callbacks.onError(BenchError("LOOP", t.message?.takeIf { it.isNotBlank() } ?: t::class.java.simpleName))
    }
  }

  /** Refreshes device telemetry (memory, thermal status, battery, screen state). */
  fun refreshTelemetry() {
    val telemetry = safeReadTelemetry()
    updateState { it.copy(telemetry = telemetry) }
  }

  /** Dismisses the currently visible error banner. */
  fun clearError() {
    updateState { it.copy(error = null) }
  }

  override fun close() {
    val engineToClose: BenchEngine?
    synchronized(lock) {
      if (closed) return
      closed = true
      loadGeneration++
      activeRunGeneration++
      engineToClose = loadedEngine
      loadedEngine = null
    }
    runCatching { speakController.stop() }
    runCatching { engineToClose?.close() }
    runCatching { catalog.close() }
  }

  private fun unloadActiveEngine() {
    val prevEngine: BenchEngine?
    val shouldStop: Boolean
    synchronized(lock) {
      loadGeneration++
      activeRunGeneration++
      prevEngine = loadedEngine
      loadedEngine = null
      shouldStop = currentState.phase == BenchPhase.SPEAKING ||
        currentState.phase == BenchPhase.YIELDED ||
        currentState.phase == BenchPhase.LOOP_RUNNING
      currentState = currentState.copy(
        phase = BenchPhase.IDLE,
        loadedModel = null,
        voices = emptyList(),
        selectedVoiceId = null,
        activeRoute = null,
        loadMs = 0.0,
        currentRange = null,
        loopProgress = null,
      )
    }
    if (shouldStop) {
      runCatching { speakController.stop() }
    }
    if (prevEngine != null) {
      runCatching { prevEngine.close() }
    }
    emitCurrent()
  }

  private fun isLoadStale(gen: Long): Boolean = synchronized(lock) {
    closed || gen != loadGeneration
  }

  private fun safeReadTelemetry(): DeviceTelemetry = runCatching {
    telemetryReader.read()
  }.getOrDefault(DeviceTelemetry())

  private fun clampSpeed(speed: Float, model: ModelInfo): Float {
    val min = model.minSpeed
    val max = model.maxSpeed
    if (!speed.isFinite()) return min
    if (max <= min) return min
    return speed.coerceIn(min, max)
  }

  private fun updateState(transform: (BenchUiState) -> BenchUiState): BenchUiState {
    val next = synchronized(lock) {
      val updated = transform(currentState)
      currentState = updated
      updated
    }
    emit(next)
    return next
  }

  private fun emitCurrent() {
    emit(state)
  }

  private fun emit(snapshot: BenchUiState) {
    for (listener in listeners) {
      listener(snapshot)
    }
  }
}
