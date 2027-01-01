// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.ui

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.Spinner
import android.widget.TextView
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.bench.service.BenchServiceConfig
import dev.azaeldrm.siren.bench.service.BenchSpeechService
import dev.azaeldrm.siren.bench.state.AndroidBenchClock
import dev.azaeldrm.siren.bench.state.AndroidTelemetryReader
import dev.azaeldrm.siren.bench.state.BenchEngine
import dev.azaeldrm.siren.bench.state.BenchError
import dev.azaeldrm.siren.bench.state.BenchModelItem
import dev.azaeldrm.siren.bench.state.BenchPresenter
import dev.azaeldrm.siren.bench.state.BenchSpeakController
import dev.azaeldrm.siren.bench.state.BenchUiState
import dev.azaeldrm.siren.bench.state.LoopRequest
import dev.azaeldrm.siren.bench.state.LoopRunCallbacks
import dev.azaeldrm.siren.bench.state.SirenBenchCatalog
import dev.azaeldrm.siren.bench.state.SirenBenchEngineFactory
import dev.azaeldrm.siren.bench.state.SpeakRequest
import dev.azaeldrm.siren.bench.state.SpeakRunCallbacks
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Unstyled functional harness activity using only bare Android system default widgets.
 *
 * Visual design, layout, theming, and UX are intentionally deferred to the designer handoff
 * (see `apps/bench/DESIGNER_NOTES.md`).
 *
 * Privacy invariant: never logs spoken text. The current sentence slice is displayed only inside
 * [rangeView].
 */
class BenchActivity : Activity() {
  private lateinit var presenter: BenchPresenter
  private lateinit var loadExecutor: ExecutorService

  @Volatile
  private var speechService: BenchSpeechService? = null
  private var serviceBound: Boolean = false
  private var rendering: Boolean = false

  private var modelIds: List<String> = emptyList()
  private var modelLabels: List<String> = emptyList()
  private var voiceIds: List<String> = emptyList()
  private var voiceLabels: List<String> = emptyList()

  private lateinit var textInput: EditText
  private lateinit var modelSpinner: Spinner
  private lateinit var getButton: Button
  private lateinit var pauseButton: Button
  private lateinit var deleteButton: Button
  private lateinit var modelStatusView: TextView
  private lateinit var voiceSpinner: Spinner
  private lateinit var speedLabelView: TextView
  private lateinit var speedSeekBar: SeekBar
  private lateinit var routeGroup: RadioGroup
  private lateinit var routeAutoRadio: RadioButton
  private lateinit var routeNpuRadio: RadioButton
  private lateinit var routeGpuRadio: RadioButton
  private lateinit var routeCpuRadio: RadioButton
  private lateinit var rulesCheckBox: CheckBox
  private lateinit var silentCheckBox: CheckBox
  private lateinit var mobileDataCheckBox: CheckBox
  private lateinit var speakButton: Button
  private lateinit var stopButton: Button
  private lateinit var giveWayButton: Button
  private lateinit var resumeButton: Button
  private lateinit var loopButton: Button
  private lateinit var phaseView: TextView
  private lateinit var rangeView: TextView
  private lateinit var timingsView: TextView
  private lateinit var telemetryView: TextView
  private lateinit var loopView: TextView
  private lateinit var errorView: TextView
  private lateinit var clearErrorButton: Button

  private val renderPending = AtomicBoolean(false)

  private val stateListener: (BenchUiState) -> Unit = {
    if (renderPending.compareAndSet(false, true)) {
      runOnUiThread {
        renderPending.set(false)
        if (!isDestroyed) {
          render(presenter.state)
        }
      }
    }
  }

  private val serviceConnection = object : ServiceConnection {
    override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
      val svc = (service as? BenchSpeechService.LocalBinder)?.service()
      svc?.onExternalStop = {
        runOnUiThread {
          if (!isDestroyed) {
            presenter.stop()
          }
        }
      }
      speechService = svc
    }

    override fun onServiceDisconnected(name: ComponentName?) {
      speechService?.onExternalStop = null
      speechService = null
    }
  }

  private val speakController = object : BenchSpeakController {
    override fun startSpeak(request: SpeakRequest, callbacks: SpeakRunCallbacks) {
      val svc = speechService
      if (svc == null) {
        callbacks.onError(BenchError("SERVICE", "Speech service is not bound yet"))
        return
      }
      startForegroundService(
        Intent(this@BenchActivity, BenchSpeechService::class.java)
          .setAction(BenchServiceConfig.ACTION_ENSURE_FOREGROUND),
      )
      svc.startSpeak(request, callbacks)
    }

    override fun stop() {
      speechService?.stop()
    }

    override fun giveWay(engine: BenchEngine, timeoutMs: Int): Boolean =
      speechService?.giveWay(engine, timeoutMs) ?: false

    override fun resume(engine: BenchEngine) {
      speechService?.resume(engine)
    }

    override fun startLoop(request: LoopRequest, callbacks: LoopRunCallbacks) {
      val svc = speechService
      if (svc == null) {
        callbacks.onError(BenchError("SERVICE", "Speech service is not bound yet"))
        return
      }
      startForegroundService(
        Intent(this@BenchActivity, BenchSpeechService::class.java)
          .setAction(BenchServiceConfig.ACTION_ENSURE_FOREGROUND),
      )
      svc.startLoop(request, callbacks)
    }
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    if (Build.VERSION.SDK_INT >= 33 &&
      checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
    ) {
      requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQ_POST_NOTIFICATIONS)
    }
    buildViews()

    loadExecutor = Executors.newSingleThreadExecutor { runnable ->
      Thread(runnable, "siren-bench-load")
    }
    presenter = BenchPresenter(
      catalog = SirenBenchCatalog(this),
      engineFactory = SirenBenchEngineFactory(this),
      speakController = speakController,
      telemetryReader = AndroidTelemetryReader(this),
      clock = AndroidBenchClock,
      loadExecutor = loadExecutor,
    )

    wireListeners()
    presenter.addListener(stateListener)
    presenter.refreshModels()
    if (presenter.state.selectedModel?.installed == true) {
      presenter.loadSelectedModel()
    }
    presenter.refreshTelemetry()

    val bindIntent = Intent(this, BenchSpeechService::class.java)
    serviceBound = bindService(bindIntent, serviceConnection, Context.BIND_AUTO_CREATE)
  }

  override fun onDestroy() {
    presenter.removeListener(stateListener)
    speechService?.onExternalStop = null
    if (serviceBound) {
      runCatching { unbindService(serviceConnection) }
      serviceBound = false
    }
    speechService = null
    presenter.close()
    loadExecutor.shutdownNow()
    super.onDestroy()
  }

  private fun buildViews() {
    val root = LinearLayout(this).apply {
      orientation = LinearLayout.VERTICAL
      layoutParams = ViewGroup.LayoutParams(
        ViewGroup.LayoutParams.MATCH_PARENT,
        ViewGroup.LayoutParams.WRAP_CONTENT,
      )
    }

    val title = TextView(this).apply { text = "Siren bench" }
    root.addView(title)

    textInput = EditText(this).apply {
      inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
      minLines = 3
      gravity = Gravity.TOP or Gravity.START
    }
    root.addView(textInput)

    val modelRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    modelSpinner = Spinner(this)
    modelRow.addView(modelSpinner, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
    getButton = Button(this).apply { text = "Get" }
    pauseButton = Button(this).apply { text = "Pause" }
    deleteButton = Button(this).apply { text = "Delete" }
    modelRow.addView(getButton)
    modelRow.addView(pauseButton)
    modelRow.addView(deleteButton)
    root.addView(modelRow)

    modelStatusView = TextView(this)
    root.addView(modelStatusView)

    val voiceRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    voiceRow.addView(TextView(this).apply { text = "Voice " })
    voiceSpinner = Spinner(this)
    voiceRow.addView(voiceSpinner, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
    root.addView(voiceRow)

    val speedRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    speedLabelView = TextView(this).apply { text = "Speed 1.00" }
    speedSeekBar = SeekBar(this).apply { max = SPEED_STEPS }
    speedRow.addView(speedLabelView)
    speedRow.addView(speedSeekBar, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
    root.addView(speedRow)

    routeGroup = RadioGroup(this).apply { orientation = RadioGroup.HORIZONTAL }
    routeAutoRadio = RadioButton(this).apply { id = View.generateViewId(); text = "Auto" }
    routeNpuRadio = RadioButton(this).apply { id = View.generateViewId(); text = "NPU" }
    routeGpuRadio = RadioButton(this).apply { id = View.generateViewId(); text = "GPU" }
    routeCpuRadio = RadioButton(this).apply { id = View.generateViewId(); text = "CPU" }
    routeGroup.addView(routeAutoRadio)
    routeGroup.addView(routeNpuRadio)
    routeGroup.addView(routeGpuRadio)
    routeGroup.addView(routeCpuRadio)
    root.addView(routeGroup)

    val optionsRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    rulesCheckBox = CheckBox(this).apply { text = "Pronunciation rules" }
    silentCheckBox = CheckBox(this).apply { text = "Silent playback" }
    mobileDataCheckBox = CheckBox(this).apply { text = "Mobile data" }
    optionsRow.addView(rulesCheckBox)
    optionsRow.addView(silentCheckBox)
    optionsRow.addView(mobileDataCheckBox)
    root.addView(optionsRow)

    val actionsRow = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
    speakButton = Button(this).apply { text = "Speak" }
    stopButton = Button(this).apply { text = "Stop" }
    giveWayButton = Button(this).apply { text = "Give way" }
    resumeButton = Button(this).apply { text = "Resume" }
    loopButton = Button(this).apply { text = "2-min loop" }
    actionsRow.addView(speakButton)
    actionsRow.addView(stopButton)
    actionsRow.addView(giveWayButton)
    actionsRow.addView(resumeButton)
    actionsRow.addView(loopButton)
    root.addView(actionsRow)

    phaseView = TextView(this)
    rangeView = TextView(this)
    timingsView = TextView(this)
    telemetryView = TextView(this)
    loopView = TextView(this)
    errorView = TextView(this)
    clearErrorButton = Button(this).apply { text = "Clear error" }

    root.addView(phaseView)
    root.addView(rangeView)
    root.addView(timingsView)
    root.addView(telemetryView)
    root.addView(loopView)
    root.addView(errorView)
    root.addView(clearErrorButton)

    val scroll = ScrollView(this)
    scroll.addView(root)
    setContentView(scroll)
  }

  private fun wireListeners() {
    textInput.addTextChangedListener(object : TextWatcher {
      override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
      override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
      override fun afterTextChanged(s: Editable?) {
        if (!rendering) {
          presenter.setText(s?.toString().orEmpty())
        }
      }
    })

    modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
      override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
        if (rendering || position !in modelIds.indices) return
        val chosenId = modelIds[position]
        if (chosenId != presenter.state.selectedModelId) {
          presenter.selectModel(chosenId)
        }
      }

      override fun onNothingSelected(parent: AdapterView<*>?) = Unit
    }

    getButton.setOnClickListener {
      presenter.state.selectedModelId?.let { presenter.downloadModel(it) }
    }
    pauseButton.setOnClickListener {
      presenter.state.selectedModelId?.let { presenter.pauseDownload(it) }
    }
    deleteButton.setOnClickListener {
      presenter.state.selectedModelId?.let { presenter.deleteModel(it) }
    }

    voiceSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
      override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
        if (rendering || position !in voiceIds.indices) return
        val chosenId = voiceIds[position]
        if (chosenId != presenter.state.selectedVoiceId) {
          presenter.setVoice(chosenId)
        }
      }

      override fun onNothingSelected(parent: AdapterView<*>?) = Unit
    }

    speedSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
      override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
        if (rendering || !fromUser) return
        val state = presenter.state
        if (!state.speedAdjustable) return
        val frac = progress.toFloat() / SPEED_STEPS.toFloat()
        val speed = state.minSpeed + frac * (state.maxSpeed - state.minSpeed)
        presenter.setSpeed(speed)
      }

      override fun onStartTrackingTouch(seekBar: SeekBar?) = Unit
      override fun onStopTrackingTouch(seekBar: SeekBar?) = Unit
    })

    routeGroup.setOnCheckedChangeListener { _, checkedId ->
      if (rendering) return@setOnCheckedChangeListener
      val route = when (checkedId) {
        routeNpuRadio.id -> Route.NPU
        routeGpuRadio.id -> Route.GPU
        routeCpuRadio.id -> Route.CPU
        else -> Route.AUTO
      }
      if (route != presenter.state.selectedRoute) {
        presenter.setRoute(route)
      }
    }

    rulesCheckBox.setOnCheckedChangeListener { _, isChecked ->
      if (!rendering) presenter.setPronunciationRules(isChecked)
    }
    silentCheckBox.setOnCheckedChangeListener { _, isChecked ->
      if (!rendering) presenter.setSilentPlayback(isChecked)
    }
    mobileDataCheckBox.setOnCheckedChangeListener { _, isChecked ->
      if (!rendering) presenter.setMobileDataAllowed(isChecked)
    }

    speakButton.setOnClickListener { presenter.speak() }
    stopButton.setOnClickListener { presenter.stop() }
    giveWayButton.setOnClickListener { presenter.giveWay() }
    resumeButton.setOnClickListener { presenter.resume() }
    loopButton.setOnClickListener {
      presenter.startLoop(durationSecs = 120, silent = true)
    }
    clearErrorButton.setOnClickListener { presenter.clearError() }
  }

  private fun render(state: BenchUiState) {
    rendering = true
    try {
      if (textInput.text.toString() != state.text) {
        textInput.setText(state.text)
      }

      syncModelSpinner(state)
      val selectedModel = state.selectedModel
      modelStatusView.text = formatModelStatus(selectedModel)
      getButton.isEnabled = selectedModel != null && !selectedModel.installed
      pauseButton.isEnabled = selectedModel != null &&
        (selectedModel.downloadState is ModelState.Downloading || selectedModel.downloadState is ModelState.Waiting)
      deleteButton.isEnabled = selectedModel != null && selectedModel.installed

      syncVoiceSpinner(state)

      speedSeekBar.isEnabled = state.speedAdjustable
      speedLabelView.text = String.format(Locale.US, "Speed %.2f", state.speed)
      if (state.speedAdjustable && state.maxSpeed > state.minSpeed) {
        val frac = ((state.speed - state.minSpeed) / (state.maxSpeed - state.minSpeed)).coerceIn(0f, 1f)
        val target = (frac * SPEED_STEPS).toInt()
        if (speedSeekBar.progress != target) {
          speedSeekBar.progress = target
        }
      } else if (speedSeekBar.progress != 0) {
        speedSeekBar.progress = 0
      }

      val routeId = when (state.selectedRoute) {
        Route.AUTO -> routeAutoRadio.id
        Route.NPU -> routeNpuRadio.id
        Route.GPU -> routeGpuRadio.id
        Route.CPU -> routeCpuRadio.id
      }
      if (routeGroup.checkedRadioButtonId != routeId) {
        routeGroup.check(routeId)
      }

      if (rulesCheckBox.isChecked != state.pronunciationRules) {
        rulesCheckBox.isChecked = state.pronunciationRules
      }
      if (silentCheckBox.isChecked != state.silentPlayback) {
        silentCheckBox.isChecked = state.silentPlayback
      }
      if (mobileDataCheckBox.isChecked != state.mobileDataAllowed) {
        mobileDataCheckBox.isChecked = state.mobileDataAllowed
      }

      speakButton.isEnabled = state.canSpeak
      stopButton.isEnabled = state.canStop
      giveWayButton.isEnabled = state.canGiveWay
      resumeButton.isEnabled = state.canResume
      loopButton.isEnabled = state.canStartLoop

      val activeRoute = state.activeRoute?.name ?: "-"
      phaseView.text = "Phase: ${state.phase.name} · route: $activeRoute · rate: ${state.sampleRate} Hz"

      val range = state.currentRange
      rangeView.text = if (range != null) {
        val safeStart = range.start.coerceIn(0, state.text.length)
        val safeEnd = range.end.coerceIn(safeStart, state.text.length)
        val slice = state.text.substring(safeStart, safeEnd)
        "Range: ${range.start}..${range.end} | $slice"
      } else {
        "Range: -"
      }

      val timings = state.lastTimings
      timingsView.text = if (timings != null) {
        String.format(
          Locale.US,
          "%s · first %.2fs · total %.2fs · CPU %.2fs · gaps %d",
          timings.route.name,
          timings.firstAudioMs / 1000.0,
          timings.totalMs / 1000.0,
          timings.cpuMs / 1000.0,
          timings.gapCount,
        )
      } else {
        "Timings: -"
      }

      val t = state.telemetry
      val chargeText = if (t.charging) "charging" else "battery"
      val screenText = if (t.screenOn) "screen on" else "screen off"
      telemetryView.text = String.format(
        Locale.US,
        "%.0f MB · heat %d · battery %d%% · %s · %s",
        t.memoryMb,
        t.thermalStatus,
        t.batteryPercent,
        chargeText,
        screenText,
      )

      val lp = state.loopProgress
      val ls = state.lastLoopSummary
      loopView.text = when {
        lp != null -> String.format(
          Locale.US,
          "Loop: %d iter · %.1f / %ds · gaps %d · asleep %dms",
          lp.iterations,
          lp.elapsedMs / 1000.0,
          lp.targetSecs,
          lp.gapCount,
          lp.asleepDeltaMs,
        )
        ls != null -> String.format(
          Locale.US,
          "Last loop: %d iter · %.1f / %ds · gaps %d · asleep %dms",
          ls.iterations,
          ls.elapsedWallMs / 1000.0,
          ls.loopSecsRequested,
          ls.gapCount,
          ls.asleepDeltaMs,
        )
        else -> "Loop: -"
      }

      val err = state.error
      errorView.text = if (err != null) "Error (${err.code}): ${err.message}" else "Error: -"
      clearErrorButton.isEnabled = err != null
    } finally {
      rendering = false
    }
  }

  private fun syncModelSpinner(state: BenchUiState) {
    val newIds = state.models.map { it.id }
    val newLabels = state.models.map { "${it.name} (${it.source.name})" }
    if (newIds != modelIds || newLabels != modelLabels) {
      modelIds = newIds
      modelLabels = newLabels
      modelSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, newLabels).apply {
        setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
      }
    }
    val idx = modelIds.indexOf(state.selectedModelId)
    if (idx >= 0 && modelSpinner.selectedItemPosition != idx) {
      modelSpinner.setSelection(idx)
    }
  }

  private fun syncVoiceSpinner(state: BenchUiState) {
    val newIds = state.voices.map { it.id }
    val newLabels = state.voices.map { "${it.name} (${it.language})" }
    if (newIds != voiceIds || newLabels != voiceLabels) {
      voiceIds = newIds
      voiceLabels = newLabels
      voiceSpinner.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, newLabels).apply {
        setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
      }
    }
    val idx = voiceIds.indexOf(state.selectedVoiceId)
    if (idx >= 0 && voiceSpinner.selectedItemPosition != idx) {
      voiceSpinner.setSelection(idx)
    }
    voiceSpinner.isEnabled = voiceIds.isNotEmpty()
  }

  private fun formatModelStatus(item: BenchModelItem?): String {
    if (item == null) return "Model: none"
    return when (val st = item.downloadState) {
      is ModelState.Missing -> "Model: not installed"
      is ModelState.Waiting -> "Waiting"
      is ModelState.Downloading -> "Downloading: ${st.percent}% (${st.bytesDownloaded} / ${st.totalBytes} bytes)"
      is ModelState.Verifying -> "Verifying"
      is ModelState.Ready -> if (item.installed) "Installed" else "Ready"
      is ModelState.Failed -> "Failed (${st.error.name}): ${st.message}"
    }
  }

  private companion object {
    const val SPEED_STEPS: Int = 1000
    const val REQ_POST_NOTIFICATIONS: Int = 1001
  }
}
