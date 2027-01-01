// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 0.1.0 release-candidate three-engine instrumentation tests (items a-d).
 *
 * Delegates all execution to [ReleaseCandidateRunner] so JVM unit tests exercise the exact same
 * logic against strict throw-after-close fakes. Strictly neutral naming, zero direct engine SDK
 * imports, and privacy-safe telemetry (counts, timings, memory, routes, statuses, safe technical
 * error details, and SHA-256 hashes only — never spoken, heard, or generated text).
 */
@RunWith(AndroidJUnit4::class)
class ReleaseCandidateTest {

  private companion object {
    const val LOG_TAG = "SirenRc"
    const val DEFAULT_REST_MS = 15_000L
    const val MAX_REST_MS = 60_000L
    const val THERMAL_MAX_WAIT_SEC = 600L
    const val THERMAL_POLL_MS = 5_000L

    val CONCURRENT_TTS_TEXT: String =
      ThreeEnginesSupport.BOOK_PARAGRAPHS[0] + " " +
        ThreeEnginesSupport.BOOK_PARAGRAPHS[1] + " " +
        ThreeEnginesSupport.BOOK_PARAGRAPHS[2] + " " +
        ThreeEnginesSupport.LONG_PARAGRAPH

    val CLIP_SPECS = listOf(
      ClipSpec("clip_00_fox", "clip_00_fox.wav", "The quick brown fox jumps over the lazy dog near the quiet river."),
      ClipSpec("clip_01_q1", "clip_01_q1.wav", "What time does the train leave for Boston at seven thirty tomorrow morning?"),
      ClipSpec("clip_02_q2", "clip_02_q2.wav", "Can you remind Elena Alvarez to bring the blue folder on Friday?"),
    )
  }

  private data class ClipSpec(
    val id: String,
    val fileName: String,
    val expectedText: String,
  )

  private fun BackupRoute.toEngineRoute(): EngineRoute = when (this) {
    BackupRoute.AUTO -> EngineRoute.AUTO
    BackupRoute.NPU -> EngineRoute.NPU
    BackupRoute.GPU -> EngineRoute.GPU
    BackupRoute.CPU -> EngineRoute.CPU
  }

  private fun loadSingleModelArg(pathKey: String, shaKey: String): File {
    val bundle = TestHelpers.args()
    val rawPath = bundle.getString(pathKey)?.trim().orEmpty()
    val rawSha = bundle.getString(shaKey)?.trim().takeUnless { it.isNullOrEmpty() }
    assertTrue("Missing -e $pathKey argument", rawPath.isNotEmpty())
    val (file, _) = TestHelpers.ensureReadableSingleFile(rawPath, rawSha)
    assertTrue("$pathKey missing: ${file.absolutePath}", file.isFile)
    return file
  }

  private fun loadRestMs(): Long {
    val raw = TestHelpers.args().getString("rest_ms")?.trim()?.toLongOrNull() ?: DEFAULT_REST_MS
    return raw.coerceIn(0L, MAX_REST_MS)
  }

  private fun loadClipsById(): Map<String, BackupClip> {
    val rawDir = TestHelpers.args().getString("clips_dir")?.trim()?.trimEnd('/').orEmpty()
    assertTrue("Missing -e clips_dir argument", rawDir.isNotEmpty())
    val map = LinkedHashMap<String, BackupClip>(CLIP_SPECS.size)
    for (spec in CLIP_SPECS) {
      val fullPath = "$rawDir/${spec.fileName}"
      val (file, _) = TestHelpers.ensureReadableSingleFile(fullPath)
      assertTrue("Clip missing: ${spec.fileName}", file.isFile)
      val pcm = ThreeEnginesSupport.readWavTo16kFloat(file)
      assertTrue("Clip PCM must be non-empty: ${spec.fileName}", pcm.isNotEmpty())
      map[spec.id] = BackupClip(
        id = spec.id,
        expectedText = spec.expectedText,
        pcm16k = pcm,
      )
    }
    return map
  }

  private fun readGpuClockMhz(): Int = runCatching {
    File("/sys/class/kgsl/kgsl-3d0/clock_mhz").readText(Charsets.UTF_8).trim().toIntOrNull() ?: -1
  }.getOrDefault(-1)

  private fun readMemAvailKb(): Long = runCatching {
    val text = File("/proc/meminfo").readText(Charsets.UTF_8)
    for (line in text.lineSequence()) {
      if (line.startsWith("MemAvailable:")) {
        val parts = line.substringAfter(':').trim().split(Regex("\\s+"))
        return@runCatching parts.firstOrNull()?.toLongOrNull() ?: -1L
      }
    }
    -1L
  }.getOrDefault(-1L)

  private fun jsonToMap(obj: JSONObject): Map<String, Any?> {
    val out = LinkedHashMap<String, Any?>()
    val keys = obj.keys()
    while (keys.hasNext()) {
      val key = keys.next()
      val v = obj.opt(key)
      out[key] = when (v) {
        JSONObject.NULL -> null
        is JSONObject -> jsonToMap(v)
        is JSONArray -> jsonArrayToList(v)
        else -> v
      }
    }
    return out
  }

  private fun jsonArrayToList(arr: JSONArray): List<Any?> {
    val out = ArrayList<Any?>(arr.length())
    for (i in 0 until arr.length()) {
      val v = arr.opt(i)
      out.add(
        when (v) {
          JSONObject.NULL -> null
          is JSONObject -> jsonToMap(v)
          is JSONArray -> jsonArrayToList(v)
          else -> v
        },
      )
    }
    return out
  }

  private fun anyToJson(value: Any?): Any = when (value) {
    null -> JSONObject.NULL
    is JSONObject, is JSONArray, is Boolean, is Number, is String -> value
    is Map<*, *> -> mapToJson(value)
    is Iterable<*> -> listToJson(value)
    is Array<*> -> listToJson(value.asList())
    else -> value.toString()
  }

  private fun mapToJson(map: Map<*, *>): JSONObject {
    val obj = JSONObject()
    for ((k, v) in map) {
      if (k != null) obj.put(k.toString(), anyToJson(v))
    }
    return obj
  }

  private fun listToJson(items: Iterable<*>): JSONArray {
    val arr = JSONArray()
    for (item in items) arr.put(anyToJson(item))
    return arr
  }

  private fun asrResultToBackup(r: AsrJobResult): BackupAsrResult = BackupAsrResult(
    route = r.route,
    routeDetail = r.routeDetail,
    fellBack = r.fellBack,
    fallbackReason = r.fallbackReason,
    hardwareWaitMs = r.hardwareWaitMs,
    firstOutputMs = r.firstOutputMs,
    totalMs = r.totalMs,
    audioMs = r.audioMs,
    melMs = r.melMs,
    encodeMs = r.encodeMs,
    decodeMs = r.decodeMs,
    swapMs = r.swapMs,
    wordHits = r.wordHits,
    wordTotal = r.wordTotal,
    wordRecall = r.wordRecall,
    heardWordCount = r.heardWordCount,
    heardCharCount = r.heardCharCount,
    textSha256 = r.textSha256,
    errorCode = r.errorCode,
  )

  private fun llmRawToBackup(raw: LlmRawGenResult): BackupLlmResult {
    val tps = when {
      raw.errorStatus != null -> 0.0
      raw.decodeTokensPerSec > 0.0 -> raw.decodeTokensPerSec
      raw.totalMs > 0.0 && raw.tokenIds.isNotEmpty() -> raw.tokenIds.size * 1000.0 / raw.totalMs
      else -> 0.0
    }
    return BackupLlmResult(
      route = raw.route,
      fellBack = raw.fellBack,
      fallbackReason = raw.fallbackReason,
      tokens = raw.tokenIds.size,
      tokensPerSec = tps,
      firstTokenMs = raw.firstTokenMs,
      totalMs = raw.totalMs,
      prefillTokens = raw.prefillTokens,
      prefillMs = raw.prefillMs,
      decodeTokens = raw.decodeTokens,
      decodeMs = raw.decodeMs,
      hardwareWaitMs = raw.hardwareWaitMs,
      textSha256 = raw.textSha256,
      textLen = raw.textLen,
      errorStatus = raw.errorStatus,
    )
  }

  private fun adaptAsr(handle: AsrHandle): BackupAsrHandle = object : BackupAsrHandle {
    override val route: String
      get() = handle.route

    override val initialLoadMs: Long
      get() = handle.initialLoadMs

    override val modelMemoryBytes: Long
      get() = handle.modelMemoryBytes

    override fun transcribe(pcm16k: FloatArray, expectedText: String, allowError: Boolean): BackupAsrResult =
      asrResultToBackup(handle.transcribe(pcm16k, expectedText, allowError = allowError))

    override fun setHardwareListener(listener: ((BackupHwEvent) -> Unit)?) {
      handle.setHardwareListener(
        listener?.let { cb ->
          { ev ->
            cb(
              BackupHwEvent(
                type = ev.type,
                route = ev.route,
                reason = ev.reason,
                waitedMs = ev.waitedMs,
                job = ev.job,
              ),
            )
          }
        },
      )
    }

    override fun cancel() {
      handle.cancel()
    }

    override fun close() {
      handle.close()
    }
  }

  private fun adaptLlm(handle: LlmHandle): RcLlmHandle = object : RcLlmHandle {
    override val route: String
      get() = handle.route

    override val loadMs: Long
      get() = handle.loadMs

    override val modelMemoryBytes: Long
      get() = handle.modelMemoryBytes

    override fun reset() {
      handle.reset()
    }

    override fun generate(
      prompt: String,
      maxTokens: Int,
      allowError: Boolean,
      onTokenCount: ((Int) -> Unit)?,
    ): BackupLlmResult {
      var seen = 0
      val raw = try {
        handle.generate(
          prompt = prompt,
          maxTokens = maxTokens,
          resetFirst = true,
          allowError = allowError,
        ) { tokenId, _ ->
          if (tokenId >= 0) seen++
          onTokenCount?.invoke(seen)
          true
        }
      } catch (t: Throwable) {
        throw ThreeEnginesSupport.sanitizeThrowable(t, "llm_generate")
      }
      return llmRawToBackup(raw)
    }

    override fun generateStream(
      prompt: String,
      maxTokens: Int,
      resetFirst: Boolean,
      allowError: Boolean,
      onToken: ((Int, String) -> Boolean)?,
    ): BackupLlmResult {
      val raw = try {
        handle.generate(
          prompt = prompt,
          maxTokens = maxTokens,
          resetFirst = resetFirst,
          allowError = allowError,
          onToken = onToken,
        )
      } catch (t: Throwable) {
        throw ThreeEnginesSupport.sanitizeThrowable(t, "llm_generate_stream")
      }
      return llmRawToBackup(raw)
    }

    override fun cancel() {
      handle.cancel()
    }

    override fun close() {
      handle.close()
    }
  }

  private fun adaptTts(handle: TtsHandle): RcTtsHandle = object : RcTtsHandle {
    override val route: String
      get() = handle.route

    override val sampleRate: Int
      get() = handle.sampleRate

    override val modelMemoryBytes: Long
      get() = handle.modelMemoryBytes

    override fun setHardwareListener(listener: ((BackupHwEvent) -> Unit)?) {
      handle.setHardwareListener(
        listener?.let { cb ->
          { ev ->
            cb(
              BackupHwEvent(
                type = ev.type,
                route = ev.route,
                reason = ev.reason,
                waitedMs = ev.waitedMs,
                job = ev.job,
              ),
            )
          }
        },
      )
    }

    override fun speak(
      text: String,
      allowError: Boolean,
      onChunk: ((Int, Double) -> Unit)?,
    ): RcTtsResult {
      return try {
        val out = ThreeEnginesSupport.runSirenSpeak(
          handle,
          text,
          route = EngineRoute.AUTO,
          preserveCancelStatus = allowError,
          onChunk = onChunk,
        ).result
        RcTtsResult(
          route = out.route,
          fellBack = out.fellBack,
          fallbackReason = out.fallbackReason,
          hardwareWaitMs = out.hardwareWaitMs,
          firstOutputMs = out.firstOutputMs,
          totalMs = out.totalMs,
          audioMs = out.audioMs,
          rms = out.rms,
          textDone = out.textDone,
          textLen = out.textLen,
          errorStatus = null,
        )
      } catch (e: TtsEngineException) {
        if (!allowError) throw ThreeEnginesSupport.sanitizeThrowable(e, "tts_speak")
        RcTtsResult(
          route = "ERROR",
          fellBack = true,
          fallbackReason = null,
          hardwareWaitMs = -1.0,
          firstOutputMs = -1.0,
          totalMs = -1.0,
          audioMs = 0.0,
          rms = 0.0,
          textDone = 0,
          textLen = text.length,
          errorStatus = e.statusName,
        )
      }
    }

    override fun cancel() {
      handle.cancel()
    }

    override fun close() {
      handle.close()
    }
  }

  private fun createEnv(
    ctx: Context,
    mem: ThreeEnginesSupport.MemoryTracker,
    devStart: ThreeEnginesSupport.DeviceSnapshot,
    nanoFile: File?,
    ttsDir: File?,
    llmFile: File,
  ): RcEnv = object : RcEnv {
    override fun openAsr(
      route: BackupRoute,
      skipRoutes: Set<BackupRoute>,
      strict: Boolean?,
      lowPriority: Boolean,
    ): BackupAsrHandle {
      val file = checkNotNull(nanoFile) { "Missing lightweight ASR model file" }
      return adaptAsr(
        AsrHandle.open(
          ctx = ctx,
          modelFile = file,
          route = route.toEngineRoute(),
          lowPriority = lowPriority,
          strict = strict,
          skipRoutes = skipRoutes.map { it.toEngineRoute() }.toSet(),
        ),
      )
    }

    override fun openLlm(
      route: BackupRoute,
      lowPriority: Boolean,
    ): RcLlmHandle = adaptLlm(
      LlmHandle.open(
        ctx = ctx,
        modelFile = llmFile,
        route = route.toEngineRoute(),
        lowPriority = lowPriority,
        npuWaitMs = 2000,
        maxContextLen = 2048,
      ),
    )

    override fun openTts(
      route: BackupRoute,
      lowPriority: Boolean,
      skipRoutes: Set<BackupRoute>,
    ): RcTtsHandle {
      val dir = checkNotNull(ttsDir) { "Missing TTS model directory" }
      return adaptTts(
        TtsHandle.open(
          ctx = ctx,
          modelDir = dir,
          route = route.toEngineRoute(),
          lowPriority = lowPriority,
          skipRoutes = skipRoutes.map { it.toEngineRoute() }.toSet(),
        ),
      )
    }

    override fun setAsrLogger(listener: ((level: String, line: String) -> Unit)?) {
      AsrHandle.setLogger(listener)
    }

    override fun waitThermalCool(): BackupThermalSample {
      val startNs = SystemClock.elapsedRealtimeNanos()
      val first = ThreeEnginesSupport.readDeviceSnapshot()
      val thermalBefore = first.thermalStatus
      var current = first
      while (current.thermalStatus > 1) {
        val elapsedSec = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e9
        if (elapsedSec >= THERMAL_MAX_WAIT_SEC.toDouble()) break
        Thread.sleep(THERMAL_POLL_MS)
        current = ThreeEnginesSupport.readDeviceSnapshot()
      }
      val waitedSec = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e9
      return BackupThermalSample(
        waitedCoolS = waitedSec,
        thermalBefore = thermalBefore,
        thermalAtStart = current.thermalStatus,
        skinC = current.skinTempC,
        gpuCurMhz = readGpuClockMhz(),
        memAvailKb = readMemAvailKb(),
      )
    }

    override fun <T> measureMem(label: String, block: () -> T): Pair<T, BackupMemSample> {
      val (value, stats) = ThreeEnginesSupport.measureCopyMemory(mem, label, block = block)
      return value to BackupMemSample(
        peakRssKb = stats.optLong("peak_rss_kb", -1L),
        settledRssKb = stats.optLong("settled_rss_kb", -1L),
        extra = jsonToMap(stats),
      )
    }

    override fun emitResult(tag: String, payload: Map<String, Any?>) {
      TestHelpers.emitResult(tag, mapToJson(payload))
    }

    override fun logProgress(line: String) {
      Log.i(LOG_TAG, line)
    }

    override fun sleepMs(ms: Long) {
      Thread.sleep(ms)
    }

    override fun nowNanos(): Long = SystemClock.elapsedRealtimeNanos()

    override fun sanitizeError(t: Throwable, context: String): String {
      val sanitized = ThreeEnginesSupport.sanitizeThrowable(t, context)
      return sanitized.message ?: sanitized.javaClass.simpleName
    }

    override fun baseMetadata(): Map<String, Any?> {
      val devEnd = ThreeEnginesSupport.readDeviceSnapshot()
      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      mem.finish()
      val obj = JSONObject().put("adsp_path", adspFinal.toJson())
      ThreeEnginesSupport.putDeviceSnapshots(obj, devStart, devEnd)
      mem.putInto(obj)
      return jsonToMap(obj)
    }

    override fun afterSetupCheck(label: String) {
      val adspStart = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspStart, expectSiren = false, expectRoar = false, expectAegon = true, label = label)
    }
  }

  private fun assertOutcome(name: String, outcome: ReleaseCandidateRunner.RunOutcome) {
    assertTrue("$name failed to emit result", outcome.emitted)
    assertTrue(
      "$name completed ${outcome.completedParts}/${outcome.expectedParts} parts",
      outcome.completedParts == outcome.expectedParts,
    )
    assertTrue(
      "$name assertions failed: ${outcome.failures.joinToString("; ")}",
      outcome.allAssertionsPassed,
    )
  }

  // ---------------------------------------------------------------------------
  // Test (a): Lightweight ASR AUTO + skipRoutes={GPU} + strict=true
  // ---------------------------------------------------------------------------

  @Test
  fun testRcASkipRoutesGpuSilentAndSpeaking() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val foxClip = clips.getValue(ReleaseCandidateRunner.RETURN_CLIP_ID)
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = nanoFile, ttsDir = ttsArgs.ttsDir, llmFile = llmArgs.llmModelFile)

    val outcome = ReleaseCandidateRunner.runSkipRoutesGpu(
      env = env,
      clipsById = clips,
      foxClip = foxClip,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      promptGeneral = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL),
      shortTtsText = ThreeEnginesSupport.SHORT_SENTENCE,
      concurrentTtsText = CONCURRENT_TTS_TEXT,
      restMs = restMs,
    )
    assertOutcome("rc_a_skip_routes_gpu", outcome)
  }

  // ---------------------------------------------------------------------------
  // Test (b): Fixed NPU fails with NPU_BUSY and never switches
  // ---------------------------------------------------------------------------

  @Test
  fun testRcBFixedNpuBusyNeverSwitches() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val qClip = clips.getValue(ReleaseCandidateRunner.QUESTION_CLIP_IDS.first())
    val foxClip = clips.getValue(ReleaseCandidateRunner.RETURN_CLIP_ID)
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = nanoFile, ttsDir = ttsArgs.ttsDir, llmFile = llmArgs.llmModelFile)

    val outcome = ReleaseCandidateRunner.runFixedNpuBusy(
      env = env,
      qClip = qClip,
      foxClip = foxClip,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      promptGeneral = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL),
      shortTtsText = ThreeEnginesSupport.SHORT_SENTENCE,
      restMs = restMs,
    )
    assertOutcome("rc_b_fixed_npu_busy", outcome)
  }

  // ---------------------------------------------------------------------------
  // Test (c): Short voice question (release 0.1.0 three-engine setup)
  // ---------------------------------------------------------------------------

  @Test
  fun testRcCShortVoiceQuestion() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = nanoFile, ttsDir = ttsArgs.ttsDir, llmFile = llmArgs.llmModelFile)

    val outcome = ReleaseCandidateRunner.runShortVoiceQuestion(
      env = env,
      clipsById = clips,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      shortTtsText = ThreeEnginesSupport.SHORT_SENTENCE,
      restMs = restMs,
    )
    assertOutcome("rc_c_short_voice_question", outcome)
  }

  // ---------------------------------------------------------------------------
  // Test (d): LLM close and load on NPU and GPU (nothing else loaded)
  // ---------------------------------------------------------------------------

  @Test
  fun testRcDLlmCloseAndLoadNpuAndGpu() {
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = null, ttsDir = null, llmFile = llmArgs.llmModelFile)

    val outcome = ReleaseCandidateRunner.runLlmCloseAndLoadNpuAndGpu(
      env = env,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      restMs = restMs,
    )
    assertOutcome("rc_d_llm_close_load_npu_gpu", outcome)
  }
}
