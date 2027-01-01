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
 * Test N2: Lightweight ASR backup behavior when the NPU is busy (GPU swap vs NPU_BUSY + CPU load),
 * both alternating alone with LLM on NPU and concurrently with TTS speaking on GPU.
 *
 * Delegates all trial execution to [NanoBackupRunner] so JVM unit tests exercise the exact same
 * logic against strict close-enforcing fakes. Strictly neutral naming, zero direct engine SDK
 * imports, and privacy-safe telemetry (counts, timings, memory, routes, statuses, safe technical
 * error details, and SHA-256 hashes only — never spoken, heard, or generated text).
 */
@RunWith(AndroidJUnit4::class)
class ThreeEnginesNanoBackupTest {

  private companion object {
    const val LOG_TAG = "SirenN2"
    const val RETURN_LOG_TAG = "SirenN2ReturnLog"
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
      ClipSpec("clip_03_q3", "clip_03_q3.wav", "How many cups of water do I need for three cups of rice?"),
      ClipSpec("clip_04_q4", "clip_04_q4.wav", "Did Doctor Patel call back about my appointment on May fourteen?"),
      ClipSpec("clip_05_q5", "clip_05_q5.wav", "What is the weather forecast for this weekend in Seattle?"),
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

  private fun llmResultToBackup(r: ThreeEnginesSupport.AegonJobResult): BackupLlmResult = BackupLlmResult(
    route = r.route,
    fellBack = r.fellBack,
    fallbackReason = r.fallbackReason,
    tokens = r.tokens,
    tokensPerSec = r.tokensPerSec,
    firstTokenMs = r.firstTokenMs,
    totalMs = r.totalMs,
    prefillTokens = r.prefillTokens,
    prefillMs = r.prefillMs,
    decodeTokens = r.decodeTokens,
    decodeMs = r.decodeMs,
    hardwareWaitMs = r.hardwareWaitMs,
    textSha256 = r.textSha256,
    textLen = r.textLen,
    errorStatus = r.errorStatus,
  )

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

  private fun adaptLlm(handle: LlmHandle): BackupLlmHandle = object : BackupLlmHandle {
    override val route: String
      get() = handle.route

    override fun generate(
      prompt: String,
      maxTokens: Int,
      allowError: Boolean,
      onTokenCount: ((Int) -> Unit)?,
    ): BackupLlmResult = llmResultToBackup(
      ThreeEnginesSupport.runAegonGenerate(
        handle,
        prompt,
        maxTokens = maxTokens,
        allowError = allowError,
        onTokenSeen = onTokenCount,
      ),
    )

    override fun cancel() {
      handle.cancel()
    }

    override fun close() {
      handle.close()
    }
  }

  private fun adaptTts(handle: TtsHandle): BackupTtsHandle = object : BackupTtsHandle {
    override val route: String
      get() = handle.route

    override val sampleRate: Int
      get() = handle.sampleRate

    override fun speak(text: String, onChunk: ((Int, Double) -> Unit)?): BackupTtsResult {
      val out = ThreeEnginesSupport.runSirenSpeak(handle, text, route = EngineRoute.AUTO, onChunk = onChunk).result
      return BackupTtsResult(
        route = out.route,
        fellBack = out.fellBack,
        fallbackReason = out.fallbackReason,
        totalMs = out.totalMs,
        audioMs = out.audioMs,
        rms = out.rms,
        textDone = out.textDone,
        textLen = out.textLen,
      )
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
    turboFile: File?,
    ttsDir: File?,
    llmFile: File,
  ): BackupEnv = object : BackupEnv {
    override fun openNano(route: BackupRoute): BackupAsrHandle {
      val file = checkNotNull(nanoFile) { "Missing lightweight ASR model file" }
      return adaptAsr(AsrHandle.open(ctx, file, route = route.toEngineRoute(), lowPriority = true))
    }

    override fun openTurbo(route: BackupRoute): BackupAsrHandle {
      val file = checkNotNull(turboFile) { "Missing turbo ASR model file" }
      return adaptAsr(AsrHandle.open(ctx, file, route = route.toEngineRoute(), lowPriority = true))
    }

    override fun openLlm(): BackupLlmHandle =
      adaptLlm(ThreeEnginesSupport.createAegonHandle(ctx, llmFile, route = EngineRoute.AUTO))

    override fun openTtsGpu(): BackupTtsHandle {
      val dir = checkNotNull(ttsDir) { "Missing TTS model directory" }
      return adaptTts(TtsHandle.open(ctx, dir, route = EngineRoute.GPU, lowPriority = true))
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

    override fun logReturnLine(line: String) {
      Log.i(RETURN_LOG_TAG, line)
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

  private fun assertOutcome(name: String, outcome: NanoBackupRunner.RunOutcome) {
    assertTrue("$name failed to emit result", outcome.emitted)
    assertTrue("$name completed ${outcome.trialCount}/${outcome.expectedTrials} trials", outcome.trialCount == outcome.expectedTrials)
    assertTrue("$name assertions failed: ${outcome.failures.joinToString("; ")}", outcome.allAssertionsPassed)
  }

  // ---------------------------------------------------------------------------
  // Test 1: Alternating Way A (GPU swap) vs Way B (NPU_BUSY + CPU load)
  // ---------------------------------------------------------------------------

  @Test
  fun testN2NanoBackupAlternating() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val foxClip = clips.getValue(NanoBackupRunner.RETURN_CLIP_ID)
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = nanoFile, turboFile = null, ttsDir = ttsArgs.ttsDir, llmFile = llmArgs.llmModelFile)

    val outcome = NanoBackupRunner.runAlternating(
      env = env,
      clipsById = clips,
      foxClip = foxClip,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      promptGeneral = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL),
      shortTtsText = ThreeEnginesSupport.SHORT_SENTENCE,
      restMs = restMs,
    )
    assertOutcome("n2_nano_backup_alternating", outcome)
  }

  // ---------------------------------------------------------------------------
  // Test 2: Way A vs Way B while TTS speaks concurrently on GPU
  // ---------------------------------------------------------------------------

  @Test
  fun testN2NanoBackupWithSirenSpeaking() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val foxClip = clips.getValue(NanoBackupRunner.RETURN_CLIP_ID)
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = nanoFile, turboFile = null, ttsDir = ttsArgs.ttsDir, llmFile = llmArgs.llmModelFile)

    val outcome = NanoBackupRunner.runConcurrentWithTts(
      env = env,
      clipsById = clips,
      foxClip = foxClip,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      promptGeneral = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL),
      shortTtsText = ThreeEnginesSupport.SHORT_SENTENCE,
      concurrentTtsText = CONCURRENT_TTS_TEXT,
      restMs = restMs,
    )
    assertOutcome("n2_nano_backup_with_tts", outcome)
  }

  // ---------------------------------------------------------------------------
  // Test 3: Turbo 43 s clip while LLM holds NPU (twice with rest), saving npu_return_check
  // ---------------------------------------------------------------------------

  @Test
  fun testN2TurboLongNpuReturnCheck() {
    val turboFile = loadSingleModelArg("turbo_model", "turbo_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClipsById()
    val foxClip = clips.getValue(NanoBackupRunner.RETURN_CLIP_ID)
    val longPcm43s = ThreeEnginesSupport.repeatToMinSeconds(foxClip.pcm16k, ThreeEnginesSupport.LONG_AUDIO_MIN_SECONDS)
    val restMs = loadRestMs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val env = createEnv(ctx, mem, devStart, nanoFile = null, turboFile = turboFile, ttsDir = null, llmFile = llmArgs.llmModelFile)

    val outcome = NanoBackupRunner.runTurboLongReturn(
      env = env,
      foxClip = foxClip,
      longPcm43s = longPcm43s,
      promptShort = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA),
      promptGeneral = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL),
      restMs = restMs,
    )
    assertOutcome("n2_turbo_43s_npu_return", outcome)
  }
}
