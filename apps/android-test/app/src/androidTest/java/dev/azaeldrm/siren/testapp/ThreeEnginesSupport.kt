// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Context
import android.os.SystemClock
import android.system.Os
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.sqrt
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue

internal object ThreeEnginesSupport {
  const val MIN_RMS = 0.005
  const val MIN_ROAR_RECALL = 0.70
  const val ROAR_MODEL_ID = "whisper-three-engines"
  const val LONG_AUDIO_MIN_SECONDS = 42.0

  const val SHORT_SENTENCE =
    "The clear morning breeze drifted gently across the quiet harbor."

  const val ROAR_ROUNDTRIP_SENTENCE =
    "The quick brown fox jumps over the lazy dog near the quiet river."

  const val LONG_PARAGRAPH =
    "Steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier. " +
      "Nearby, cool wind moved through tall pine trees above the narrow coastal road. " +
      "Every wave returned in an even rhythm while gulls circled high above the water. " +
      "Inside the wooden boathouse, ropes and brass lanterns hung in neat rows beside freshly painted oars. " +
      "By noon, the distant hills stood clear against a calm pale blue sky while the tide carried white foam past the rocks."

  const val PROMPT_GENERAL =
    "In exactly four concise sentences, explain how rain forms in clouds and falls to the ground."

  const val PROMPT_NUMBERS_ABBREV =
    "Write exactly four concise sentences about a clinic visit that mention Dr. Alvarez, 3.5 kilometers, St. Jude, and 98.6 degrees."

  const val PROMPT_SHORT_QA =
    "In two concise sentences, explain why ocean tides rise and fall twice each day."

  val BOOK_PARAGRAPHS = listOf(
    "Early mist hovered above the salt marsh while the ferry whistle echoed softly from the far dock. " +
      "Two deckhands coiled wet mooring lines beneath the yellow lantern and checked the tide chart pinned inside the cabin.",
    "Across the valley, pine shadows stretched across the gravel road as hikers paused near the stone bridge. " +
      "The stream below ran cold and clear, carrying bright leaves past smooth granite boulders toward the mill pond.",
    "Inside the old library, tall shelves held leather journals bound in faded green cloth and brass corners. " +
      "Afternoon sunlight drifted through narrow arched windows and warmed the wooden reading table beside the globe.",
    "Along the ridge trail, gusts brushed wild grass flat before settling back into a steady hum among the cedars. " +
      "From the lookout bench, distant rooftops glowed pale amber under a wide band of thin silver cloud.",
    "Down at the harbor market, wooden crates of apples and fresh bread lined the cobblestones before sunrise. " +
      "Shopkeepers lifted striped awnings into place while steam rose from copper kettles behind the corner counter.",
    "As evening closed over the headland, the lighthouse beam swept slowly across the dark outer channel. " +
      "Small fishing boats turned homeward in single file, their lanterns bobbing gently against the calm incoming swell.",
  )

  private val BATTERY_LEVEL_RE = Regex("^\\s*level:\\s*(-?\\d+)", RegexOption.MULTILINE)
  private val BATTERY_TEMP_RE = Regex("^\\s*temperature:\\s*(-?\\d+)", RegexOption.MULTILINE)
  private val THERMAL_STATUS_RE = Regex("Thermal Status:\\s*(-?\\d+)")
  private val THERMAL_TEMP_RE = Regex(
    "Temperature\\{mValue=([-+]?\\d+(?:\\.\\d+)?),\\s*mType=(\\d+),\\s*mName=([^,}]+)",
  )
  private val MULTI_WS_RE = Regex("\\s+")

  // ---------------------------------------------------------------------------
  // Lazy per-engine instrumentation arguments (C1 + L3)
  // ---------------------------------------------------------------------------

  data class TtsArgs(val ttsDir: File)

  data class AsrArgs(
    val asrModelFile: File,
    val asrPcm16k: FloatArray,
    val asrLongPcm16k: FloatArray?,
  )

  data class LlmArgs(val llmModelFile: File)

  data class TimingArgs(
    val durationSecs: Long,
    val questionIntervalSecs: Long,
  )

  fun loadTtsArgs(): TtsArgs {
    val rawTtsDir = TestHelpers.args().getString("tts_dir")?.trim().orEmpty()
    assertTrue("Missing -e tts_dir argument", rawTtsDir.isNotEmpty())
    val (ttsDir, _) = TestHelpers.ensureReadableModelDir(rawTtsDir)
    assertTrue("tts_dir missing: ${ttsDir.absolutePath}", ttsDir.isDirectory)
    return TtsArgs(ttsDir = ttsDir)
  }

  fun loadAsrArgs(needLongPcm: Boolean = false): AsrArgs {
    val bundle = TestHelpers.args()
    val rawAsrModel = bundle.getString("asr_model")?.trim().orEmpty()
    val rawAsrSha = bundle.getString("asr_model_sha256")?.trim().takeUnless { it.isNullOrEmpty() }
    val rawAsrWav = bundle.getString("asr_input_wav")?.trim().orEmpty()
    val rawAsrWavSha = bundle.getString("asr_input_wav_sha256")?.trim().takeUnless { it.isNullOrEmpty() }

    assertTrue("Missing -e asr_model argument", rawAsrModel.isNotEmpty())
    assertTrue("Missing -e asr_input_wav argument", rawAsrWav.isNotEmpty())

    val (asrModelFile, _) = TestHelpers.ensureReadableSingleFile(rawAsrModel, rawAsrSha)
    assertTrue("asr_model missing: ${asrModelFile.absolutePath}", asrModelFile.isFile)

    val (wavFile, _) = TestHelpers.ensureReadableSingleFile(rawAsrWav, rawAsrWavSha)
    assertTrue("asr_input_wav missing: ${wavFile.absolutePath}", wavFile.isFile)

    val asrPcm16k = readWavTo16kFloat(wavFile)
    assertTrue("asr_input_wav PCM must be non-empty", asrPcm16k.isNotEmpty())
    val asrLongPcm16k = if (needLongPcm) repeatToMinSeconds(asrPcm16k, LONG_AUDIO_MIN_SECONDS) else null

    return AsrArgs(
      asrModelFile = asrModelFile,
      asrPcm16k = asrPcm16k,
      asrLongPcm16k = asrLongPcm16k,
    )
  }

  fun loadLlmArgs(): LlmArgs {
    val bundle = TestHelpers.args()
    val rawLlmDir = bundle.getString("llm_dir")?.trim().orEmpty()
    val rawLlmSha = bundle.getString("llm_sha256")?.trim().takeUnless { it.isNullOrEmpty() }
    assertTrue("Missing -e llm_dir argument", rawLlmDir.isNotEmpty())
    val llmModelFile = resolveLlmModelFile(rawLlmDir, rawLlmSha)
    assertTrue("llm model file missing: ${llmModelFile.absolutePath}", llmModelFile.isFile)
    return LlmArgs(llmModelFile = llmModelFile)
  }

  fun loadTimingArgs(): TimingArgs {
    val bundle = TestHelpers.args()
    val durationSecs = bundle.getString("duration_secs")?.trim()?.toLongOrNull() ?: 600L
    val questionIntervalSecs = bundle.getString("question_interval_secs")?.trim()?.toLongOrNull() ?: 120L
    return TimingArgs(
      durationSecs = durationSecs.coerceAtLeast(1L),
      questionIntervalSecs = questionIntervalSecs.coerceAtLeast(1L),
    )
  }

  private fun resolveLlmModelFile(rawLlmDir: String, llmSha: String?): File {
    val trimmed = rawLlmDir.trim().trimEnd('/')
    val dir = File(trimmed)
    require(dir.isAbsolute) { "llm_dir must be absolute: '$trimmed'" }

    val directMatches = runCatching {
      if (!dir.isDirectory) emptyList()
      else dir.listFiles()?.filter { it.isFile && it.name.endsWith(".aegon") }?.sortedBy { it.name }.orEmpty()
    }.getOrDefault(emptyList())

    val modelPath = if (directMatches.isNotEmpty()) {
      require(directMatches.size == 1) {
        "Expected exactly 1 .aegon file in $trimmed, found ${directMatches.size}"
      }
      directMatches.first().absolutePath
    } else {
      TestHelpers.requireSafePath(trimmed)
      val shellMatches = TestHelpers.runShellText("ls -1 $trimmed")
        .lineSequence()
        .map { it.trim() }
        .filter { it.isNotEmpty() && it.endsWith(".aegon") }
        .sorted()
        .toList()
      require(shellMatches.size == 1) {
        "Expected exactly 1 .aegon file in $trimmed via shell, found ${shellMatches.size}"
      }
      "$trimmed/${shellMatches.first()}"
    }

    val (readable, _) = TestHelpers.ensureReadableSingleFile(modelPath, llmSha)
    return readable
  }

  // ---------------------------------------------------------------------------
  // Privacy-safe exception sanitization (M6)
  // ---------------------------------------------------------------------------

  fun sanitizeThrowable(t: Throwable, context: String): Throwable =
    sanitizeEngineThrowable(t, context)

  // ---------------------------------------------------------------------------
  // Fail-closed thread joining (H4)
  // ---------------------------------------------------------------------------

  fun joinWorkerOrMarkHung(t: Thread?, timeoutMs: Long, hungFlag: AtomicBoolean): Boolean {
    if (t == null) return true
    runCatching { t.join(timeoutMs) }
    if (t.isAlive) {
      hungFlag.set(true)
      return false
    }
    return true
  }

  // ---------------------------------------------------------------------------
  // Overlap timing helper (H3)
  // ---------------------------------------------------------------------------

  data class OverlapTiming(
    val aStartMs: Long,
    val aEndMs: Long,
    val bStartMs: Long,
    val bEndMs: Long,
    val aAliveWhenBStarted: Boolean,
  ) {
    val overlapObserved: Boolean = aAliveWhenBStarted && (aStartMs < bEndMs) && (bStartMs < aEndMs)
    val aWallMs: Long = (aEndMs - aStartMs).coerceAtLeast(0L)
    val bWallMs: Long = (bEndMs - bStartMs).coerceAtLeast(0L)
    val bStartOffsetMs: Long = bStartMs - aStartMs

    fun putInto(json: JSONObject): JSONObject = json
      .put("overlap_observed", overlapObserved)
      .put("a_wall_ms", aWallMs)
      .put("b_wall_ms", bWallMs)
      .put("b_start_offset_ms", bStartOffsetMs)
      .put("a_alive_when_b_started", aAliveWhenBStarted)
  }

  // ---------------------------------------------------------------------------
  // Device thermal / battery / memory / ADSP snapshots
  // ---------------------------------------------------------------------------

  data class DeviceSnapshot(
    val batteryPct: Int,
    val batteryTempC: Double,
    val skinTempC: Double,
    val thermalStatus: Int,
  )

  fun readDeviceSnapshot(): DeviceSnapshot {
    var batteryPct = -1
    var batteryTempC = -1.0
    runCatching {
      val batteryDump = TestHelpers.runShellText("dumpsys battery")
      BATTERY_LEVEL_RE.find(batteryDump)?.groupValues?.get(1)?.toIntOrNull()?.let { batteryPct = it }
      BATTERY_TEMP_RE.find(batteryDump)?.groupValues?.get(1)?.toIntOrNull()?.let {
        batteryTempC = it / 10.0
      }
    }

    var skinTempC = -1.0
    var thermalStatus = -1
    runCatching {
      val thermalDump = TestHelpers.runShellText("dumpsys thermalservice")
      THERMAL_STATUS_RE.find(thermalDump)?.groupValues?.get(1)?.toIntOrNull()?.let { thermalStatus = it }
      val currentSection = thermalDump.substringAfter("Current temperatures", thermalDump)
      var fallbackSkin = -1.0
      for (m in THERMAL_TEMP_RE.findAll(currentSection)) {
        val value = m.groupValues[1].toDoubleOrNull() ?: continue
        val type = m.groupValues[2].toIntOrNull() ?: -1
        val name = m.groupValues[3].uppercase()
        if (type == 3) {
          skinTempC = value
          break
        }
        if (fallbackSkin < 0.0 && name.contains("SKIN")) {
          fallbackSkin = value
        }
      }
      if (skinTempC < 0.0 && fallbackSkin >= 0.0) {
        skinTempC = fallbackSkin
      }
    }

    return DeviceSnapshot(
      batteryPct = batteryPct,
      batteryTempC = batteryTempC,
      skinTempC = skinTempC,
      thermalStatus = thermalStatus,
    )
  }

  fun putDeviceSnapshots(json: JSONObject, start: DeviceSnapshot, end: DeviceSnapshot): JSONObject =
    json
      .put("battery_start_pct", start.batteryPct)
      .put("battery_end_pct", end.batteryPct)
      .put("battery_temp_start_c", start.batteryTempC)
      .put("battery_temp_end_c", end.batteryTempC)
      .put("skin_temp_start_c", start.skinTempC)
      .put("skin_temp_end_c", end.skinTempC)
      .put("thermal_status_start", start.thermalStatus)
      .put("thermal_status_end", end.thermalStatus)

  class MemoryTracker {
    val startHwmKb: Long
    val startRssKb: Long
    private val peakHwm = AtomicLong(-1L)
    private val peakRss = AtomicLong(-1L)
    private var endHwmKb: Long = -1L
    private var endRssKb: Long = -1L

    init {
      val (hwm, rss) = ProcMemory.readVmHwmAndRssKb()
      startHwmKb = hwm
      startRssKb = rss
      peakHwm.set(hwm)
      peakRss.set(rss)
    }

    fun peakRssKb(): Long = peakRss.get()

    fun sample(): Pair<Long, Long> {
      val (hwm, rss) = ProcMemory.readVmHwmAndRssKb()
      if (hwm > 0L) peakHwm.accumulateAndGet(hwm) { prev, cur -> maxOf(prev, cur) }
      if (rss > 0L) peakRss.accumulateAndGet(rss) { prev, cur -> maxOf(prev, cur) }
      return hwm to rss
    }

    fun finish(): Pair<Long, Long> {
      val (hwm, rss) = sample()
      endHwmKb = hwm
      endRssKb = rss
      return hwm to rss
    }

    fun putInto(json: JSONObject): JSONObject {
      if (endHwmKb < 0L || endRssKb < 0L) finish()
      return json
        .put("vm_rss_start_kb", startRssKb)
        .put("vm_hwm_start_kb", startHwmKb)
        .put("vm_rss_peak_kb", peakRss.get())
        .put("vm_hwm_peak_kb", peakHwm.get())
        .put("vm_rss_end_kb", endRssKb)
        .put("vm_hwm_end_kb", endHwmKb)
    }
  }

  /**
   * Samples `/proc/self/status` RSS/HWM every 20 ms while [block] runs, then waits 250 ms to
   * capture settled memory usage alongside peak and delta metrics.
   */
  fun <T> measureCopyMemory(
    mem: MemoryTracker,
    label: String,
    pollIntervalMs: Long = 20L,
    settleMs: Long = 250L,
    block: () -> T,
  ): Pair<T, JSONObject> {
    val (beforeHwmKb, beforeKb) = mem.sample()
    val peakRss = AtomicLong(beforeKb.coerceAtLeast(0L))
    val peakHwm = AtomicLong(beforeHwmKb.coerceAtLeast(0L))
    val polling = AtomicBoolean(true)
    val poller = Thread({
      while (polling.get()) {
        val (hwm, rss) = mem.sample()
        if (rss > 0L) peakRss.accumulateAndGet(rss, ::maxOf)
        if (hwm > 0L) peakHwm.accumulateAndGet(hwm, ::maxOf)
        try {
          Thread.sleep(pollIntervalMs)
        } catch (_: InterruptedException) {
          break
        }
      }
    }, "mem-poll-$label").apply {
      isDaemon = true
      start()
    }
    val result = try {
      block()
    } finally {
      polling.set(false)
      poller.interrupt()
      runCatching { poller.join(1_000L) }
    }
    val (hwmImmediateKb, rssImmediateKb) = mem.sample()
    if (rssImmediateKb > 0L) peakRss.accumulateAndGet(rssImmediateKb, ::maxOf)
    if (hwmImmediateKb > 0L) peakHwm.accumulateAndGet(hwmImmediateKb, ::maxOf)
    Thread.sleep(settleMs)
    val (hwmSettledKb, rssSettledKb) = mem.sample()
    val peakKb = peakRss.get()
    val peakDeltaBytes = if (beforeKb > 0L && peakKb > 0L) (peakKb - beforeKb) * 1024L else -1L
    val settledDeltaBytes = if (beforeKb > 0L && rssSettledKb > 0L) (rssSettledKb - beforeKb) * 1024L else -1L
    val stats = JSONObject()
      .put("before_rss_kb", beforeKb)
      .put("peak_rss_kb", peakKb)
      .put("immediate_rss_kb", rssImmediateKb)
      .put("settled_rss_kb", rssSettledKb)
      .put("peak_hwm_kb", maxOf(peakHwm.get(), hwmSettledKb))
      .put("peak_delta_bytes", peakDeltaBytes)
      .put("settled_delta_bytes", settledDeltaBytes)
    return Pair(result, stats)
  }

  data class AdspPathSnapshot(
    val hasSiren: Boolean,
    val hasRoar: Boolean,
    val hasAegon: Boolean,
    val entryCount: Int,
    val uniqueCount: Int,
  ) {
    fun toJson(): JSONObject = JSONObject()
      .put("has_siren", hasSiren)
      .put("has_roar", hasRoar)
      .put("has_aegon", hasAegon)
      .put("entry_count", entryCount)
      .put("unique_count", uniqueCount)
  }

  fun inspectAdspLibraryPath(): AdspPathSnapshot {
    val raw = Os.getenv("ADSP_LIBRARY_PATH").orEmpty()
    val entries = raw.split(Regex("[;:]")).map { it.trim() }.filter { it.isNotEmpty() }
    var hasSiren = false
    var hasRoar = false
    var hasAegon = false
    for (entry in entries) {
      val d = File(entry)
      if (!d.isDirectory) continue
      val names = d.list() ?: continue
      if (names.any { it.startsWith("libsiren-htp-v") && it.endsWith(".so") }) {
        hasSiren = true
      }
      if (names.any { it.startsWith("libroar_dsp_skel_v") && it.endsWith(".so") }) {
        hasRoar = true
      }
      if (names.any { it.startsWith("libaegon_dsp_skel") && it.endsWith(".so") }) {
        hasAegon = true
      }
    }
    return AdspPathSnapshot(
      hasSiren = hasSiren,
      hasRoar = hasRoar,
      hasAegon = hasAegon,
      entryCount = entries.size,
      uniqueCount = entries.toSet().size,
    )
  }

  fun assertAdspHealthy(
    snapshot: AdspPathSnapshot,
    expectSiren: Boolean,
    expectRoar: Boolean,
    expectAegon: Boolean,
    label: String,
  ) {
    if (expectSiren) assertTrue("$label: ADSP_LIBRARY_PATH missing Siren skel", snapshot.hasSiren)
    if (expectRoar) assertTrue("$label: ADSP_LIBRARY_PATH missing Roar skel", snapshot.hasRoar)
    if (expectAegon) assertTrue("$label: ADSP_LIBRARY_PATH missing Aegon skel", snapshot.hasAegon)
    assertEquals(
      "$label: ADSP_LIBRARY_PATH has duplicate entries (count=${snapshot.entryCount}, unique=${snapshot.uniqueCount})",
      snapshot.uniqueCount,
      snapshot.entryCount,
    )
  }

  fun sha256Utf8(text: String): String {
    val md = MessageDigest.getInstance("SHA-256")
    val digest = md.digest(text.toByteArray(Charsets.UTF_8))
    val digits = "0123456789abcdef"
    val out = CharArray(digest.size * 2)
    for (i in digest.indices) {
      val v = digest[i].toInt() and 0xFF
      out[i * 2] = digits[v ushr 4]
      out[i * 2 + 1] = digits[v and 0x0F]
    }
    return String(out)
  }

  fun normalizeWs(text: String): String = text.trim().replace(MULTI_WS_RE, " ")

  fun formatLfm3Prompt(userPrompt: String): String =
    LlmHandle.formatPrompt(null, userPrompt)

  // ---------------------------------------------------------------------------
  // Siren (TTS) helpers
  // ---------------------------------------------------------------------------

  data class SirenJobResult(
    val route: String,
    val fallbacks: Int,
    val fellBack: Boolean,
    val fallbackReason: String?,
    val hardwareWaitMs: Double,
    val firstOutputMs: Double,
    val firstAudioMs: Double,
    val totalMs: Double,
    val stopped: Boolean,
    val audioMs: Double,
    val samples: Long,
    val rms: Double,
    val textDone: Int,
    val textLen: Int,
    val pcmExactMatch: Boolean,
    val pcmMaxAbsDiff: Int,
    val pcmCosine: Double,
    val chunkCount: Int,
    val speakStartMs: Double,
    val errorStatus: String? = null,
  ) {
    fun toJson(): JSONObject {
      val obj = JSONObject()
        .put("route", route)
        .put("fallbacks", fallbacks)
        .put("fell_back", fellBack)
        .put("fallback_reason", fallbackReason ?: JSONObject.NULL)
        .put("hardware_wait_ms", hardwareWaitMs)
        .put("first_output_ms", firstOutputMs)
        .put("first_audio_ms", firstAudioMs)
        .put("total_ms", totalMs)
        .put("stopped", stopped)
        .put("audio_ms", audioMs)
        .put("samples", samples)
        .put("rms", rms)
        .put("text_done", textDone)
        .put("text_len", textLen)
        .put("pcm_exact_match", pcmExactMatch)
        .put("pcm_max_abs_diff", pcmMaxAbsDiff)
        .put("pcm_cosine", pcmCosine)
        .put("chunk_count", chunkCount)
      if (errorStatus != null) obj.put("error_status", errorStatus)
      return obj
    }
  }

  data class SirenOutcome(
    val result: SirenJobResult,
    val pcm: ShortArray,
  )

  fun runSirenSpeak(
    siren: TtsHandle,
    text: String,
    baselinePcm: ShortArray? = null,
    jobId: Long = siren.nextJobId(),
    route: EngineRoute = EngineRoute.AUTO,
    preserveCancelStatus: Boolean = false,
    onChunk: ((Int, Double) -> Unit)? = null,
  ): SirenOutcome {
    val res = siren.speak(
      text = text,
      jobId = jobId,
      route = route,
      collectPcm = true,
      preserveCancelStatus = preserveCancelStatus,
      onChunk = onChunk,
    )
    val diff = if (baselinePcm != null) comparePcm(baselinePcm, res.pcm) else PcmDiff(true, 0, 1.0)
    val result = SirenJobResult(
      route = res.route,
      fallbacks = res.fallbacks,
      fellBack = res.fellBack,
      fallbackReason = res.fallbackReason,
      hardwareWaitMs = res.hardwareWaitMs,
      firstOutputMs = res.firstOutputMs,
      firstAudioMs = res.firstAudioMs,
      totalMs = res.totalMs,
      stopped = res.stopped,
      audioMs = res.audioMs,
      samples = res.samples,
      rms = res.rms,
      textDone = res.textDone,
      textLen = text.length,
      pcmExactMatch = diff.exactMatch,
      pcmMaxAbsDiff = diff.maxAbsDiff,
      pcmCosine = diff.cosine,
      chunkCount = res.chunkCount,
      speakStartMs = res.speakStartMs,
    )
    return SirenOutcome(result, res.pcm)
  }

  fun assertSirenNpu(result: SirenJobResult, expectExactPcm: Boolean, label: String) {
    assertEquals("$label: Siren route must be NPU", "NPU", result.route)
    assertEquals("$label: Siren fallbacks must be 0", 0, result.fallbacks)
    assertEquals("$label: Siren textDone mismatch", result.textLen, result.textDone)
    assertTrue("$label: Siren rms=${result.rms} too low", result.rms >= MIN_RMS)
    assertTrue("$label: Siren samples must be > 0", result.samples > 0L)
    if (expectExactPcm) {
      assertTrue(
        "$label: Siren PCM must match baseline exactly (maxDiff=${result.pcmMaxAbsDiff}, cosine=${result.pcmCosine})",
        result.pcmExactMatch,
      )
    }
  }

  data class PcmDiff(
    val exactMatch: Boolean,
    val maxAbsDiff: Int,
    val cosine: Double,
  )

  fun comparePcm(baseline: ShortArray, actual: ShortArray): PcmDiff {
    var dot = 0.0
    var normA = 0.0
    var normB = 0.0
    var maxDiff = 0
    var exact = (baseline.size == actual.size)
    val nCmp = minOf(baseline.size, actual.size)
    for (i in 0 until nCmp) {
      val a = baseline[i].toInt()
      val b = actual[i].toInt()
      val d = abs(a - b)
      if (d != 0) exact = false
      if (d > maxDiff) maxDiff = d
      dot += a.toDouble() * b.toDouble()
      normA += a.toDouble() * a.toDouble()
      normB += b.toDouble() * b.toDouble()
    }
    val cosine = if (normA > 0.0 && normB > 0.0) dot / sqrt(normA * normB) else 0.0
    return PcmDiff(exactMatch = exact, maxAbsDiff = maxDiff, cosine = cosine)
  }

  // ---------------------------------------------------------------------------
  // Roar (ASR) helpers
  // ---------------------------------------------------------------------------

  data class RoarJobResult(
    val route: String,
    val routeDetail: String,
    val processor: String,
    val fellBack: Boolean,
    val hardwareWaitMs: Double,
    val firstOutputMs: Double,
    val totalMs: Double,
    val transcriptionMs: Long,
    val waitMs: Long,
    val loadMs: Long,
    val audioMs: Long,
    val melMs: Double,
    val encodeMs: Double,
    val decodeMs: Double,
    val swapMs: Double = 0.0,
    val wordHits: Int,
    val wordTotal: Int,
    val wordRecall: Double,
    val textSha256: String,
    val fallbackReason: String,
    val errorCode: String? = null,
  ) {
    fun toJson(): JSONObject {
      val obj = JSONObject()
        .put("route", route)
        .put("route_detail", routeDetail)
        .put("processor", processor)
        .put("fell_back", fellBack)
        .put("hardware_wait_ms", hardwareWaitMs)
        .put("first_output_ms", firstOutputMs)
        .put("total_ms", totalMs)
        .put("transcription_ms", transcriptionMs)
        .put("wait_ms", waitMs)
        .put("load_ms", loadMs)
        .put("audio_ms", audioMs)
        .put("mel_ms", melMs)
        .put("encode_ms", encodeMs)
        .put("decode_ms", decodeMs)
        .put("swap_ms", swapMs)
        .put("word_hits", wordHits)
        .put("word_total", wordTotal)
        .put("word_recall", wordRecall)
        .put("text_sha256", textSha256)
      if (fallbackReason.isNotEmpty()) obj.put("fallback_reason", fallbackReason)
      if (errorCode != null) obj.put("error_status", errorCode)
      return obj
    }
  }

  fun createAndLoadRoar(
    ctx: Context,
    modelFile: File,
    @Suppress("UNUSED_PARAMETER") modelId: String = ROAR_MODEL_ID,
    @Suppress("UNUSED_PARAMETER") timeoutSec: Long = 90L,
    route: EngineRoute = EngineRoute.AUTO,
    npuWaitMs: Int = 250,
  ): AsrHandle = AsrHandle.open(
    ctx = ctx,
    modelFile = modelFile,
    route = route,
    npuWaitMs = npuWaitMs,
  )

  fun runRoarTranscribe(
    roar: AsrHandle,
    pcm16k: FloatArray,
    expectedText: String = ROAR_ROUNDTRIP_SENTENCE,
    @Suppress("UNUSED_PARAMETER") timeoutSec: Long = 120L,
    allowError: Boolean = false,
  ): RoarJobResult {
    val r = roar.transcribe(
      pcm16k = pcm16k,
      expectedSentence = expectedText,
      allowError = allowError,
    )
    return RoarJobResult(
      route = r.route,
      routeDetail = r.routeDetail,
      processor = r.processor,
      fellBack = r.fellBack,
      hardwareWaitMs = r.hardwareWaitMs,
      firstOutputMs = r.firstOutputMs,
      totalMs = r.totalMs,
      transcriptionMs = r.transcriptionMs,
      waitMs = r.waitMs,
      loadMs = r.loadMs,
      audioMs = r.audioMs,
      melMs = r.melMs,
      encodeMs = r.encodeMs,
      decodeMs = r.decodeMs,
      swapMs = r.swapMs,
      wordHits = r.wordHits,
      wordTotal = r.wordTotal,
      wordRecall = r.wordRecall,
      textSha256 = r.textSha256,
      fallbackReason = r.fallbackReason,
      errorCode = r.errorCode,
    )
  }

  fun assertRoarNpu(
    result: RoarJobResult,
    label: String,
    minRecall: Double = MIN_ROAR_RECALL,
    primeLoadMs: Long? = null,
  ) {
    assertEquals("$label: Roar processor must be NPU (got ${result.processor}, route=${result.route})", "NPU", result.processor)
    assertTrue("$label: Roar route must start with NPU (got ${result.route})", result.route.startsWith("NPU"))
    assertTrue("$label: Roar fellBack must be false", !result.fellBack)
    assertTrue("$label: Roar recall=${result.wordRecall} < $minRecall (${result.wordHits}/${result.wordTotal})", result.wordRecall >= minRecall)
    if (primeLoadMs != null) {
      assertTrue(
        "$label: Roar must not have reloaded (primeLoadMs=$primeLoadMs, nextLoadMs=${result.loadMs})",
        result.loadMs == 0L || result.loadMs == primeLoadMs,
      )
    }
  }

  fun unloadAndCloseRoar(roar: AsrHandle) {
    runCatching { roar.close() }
  }

  // ---------------------------------------------------------------------------
  // Aegon (LLM) helpers
  // ---------------------------------------------------------------------------

  fun createAegonHandle(
    ctx: Context,
    modelFile: File,
    maxContextLen: Int = 2048,
    route: EngineRoute = EngineRoute.AUTO,
    npuWaitMs: Int = 2000,
  ): LlmHandle = LlmHandle.open(
    ctx = ctx,
    modelFile = modelFile,
    route = route,
    npuWaitMs = npuWaitMs,
    maxContextLen = maxContextLen,
  )

  fun assertAegonNoReload(llm: LlmHandle, label: String) {
    assertTrue("$label: Aegon handle was closed", llm.isOpen())
  }

  data class AegonJobResult(
    val route: String,
    val fellBack: Boolean,
    val fallbackReason: String?,
    val hardwareWaitMs: Double,
    val firstOutputMs: Double,
    val firstTokenMs: Double,
    val totalMs: Double,
    val prefillTokens: Int,
    val prefillMs: Double,
    val decodeTokens: Int,
    val decodeMs: Double,
    val tokens: Int,
    val tokensPerSec: Double,
    val vtcmBytes: Long,
    val stoppedEarly: Boolean,
    val tokenIds: List<Int>,
    val textSha256: String,
    val textLen: Int,
    val errorStatus: String? = null,
  ) {
    fun toJson(): JSONObject {
      val obj = JSONObject()
        .put("route", route)
        .put("fell_back", fellBack)
        .put("fallback_reason", fallbackReason ?: JSONObject.NULL)
        .put("hardware_wait_ms", hardwareWaitMs)
        .put("first_output_ms", firstOutputMs)
        .put("first_token_ms", firstTokenMs)
        .put("total_ms", totalMs)
        .put("prefill_tokens", prefillTokens)
        .put("prefill_ms", prefillMs)
        .put("decode_tokens", decodeTokens)
        .put("decode_ms", decodeMs)
        .put("tokens", tokens)
        .put("tokens_per_sec", tokensPerSec)
        .put("vtcm_bytes", vtcmBytes)
        .put("stopped_early", stoppedEarly)
        .put("text_sha256", textSha256)
        .put("text_len", textLen)
      if (errorStatus != null) obj.put("error_status", errorStatus)
      return obj
    }
  }

  fun runAegonGenerate(
    llm: LlmHandle,
    formattedPrompt: String,
    maxTokens: Int,
    resetFirst: Boolean = true,
    allowError: Boolean = false,
    onTokenSeen: ((Int) -> Unit)? = null,
  ): AegonJobResult {
    var seenTokens = 0
    val raw = try {
      llm.generate(
        prompt = formattedPrompt,
        maxTokens = maxTokens,
        resetFirst = resetFirst,
        allowError = allowError,
      ) { tokenId, _ ->
        if (tokenId >= 0) seenTokens++
        onTokenSeen?.invoke(seenTokens)
        true
      }
    } catch (t: Throwable) {
      throw sanitizeThrowable(t, "aegon_generate")
    }
    if (raw.errorStatus != null) {
      return AegonJobResult(
        route = raw.route,
        fellBack = raw.fellBack,
        fallbackReason = raw.fallbackReason,
        hardwareWaitMs = raw.hardwareWaitMs,
        firstOutputMs = raw.firstOutputMs,
        firstTokenMs = raw.firstTokenMs,
        totalMs = raw.totalMs,
        prefillTokens = raw.prefillTokens,
        prefillMs = raw.prefillMs,
        decodeTokens = raw.decodeTokens,
        decodeMs = raw.decodeMs,
        tokens = raw.tokenIds.size,
        tokensPerSec = 0.0,
        vtcmBytes = raw.vtcmBytes,
        stoppedEarly = raw.stoppedEarly,
        tokenIds = raw.tokenIds,
        textSha256 = raw.textSha256,
        textLen = raw.textLen,
        errorStatus = raw.errorStatus,
      )
    }
    val tps = if (raw.decodeTokensPerSec > 0.0) {
      raw.decodeTokensPerSec
    } else if (raw.totalMs > 0.0 && raw.tokenIds.isNotEmpty()) {
      raw.tokenIds.size * 1000.0 / raw.totalMs
    } else {
      0.0
    }
    return AegonJobResult(
      route = raw.route,
      fellBack = raw.fellBack,
      fallbackReason = raw.fallbackReason,
      hardwareWaitMs = raw.hardwareWaitMs,
      firstOutputMs = raw.firstOutputMs,
      firstTokenMs = raw.firstTokenMs,
      totalMs = raw.totalMs,
      prefillTokens = raw.prefillTokens,
      prefillMs = raw.prefillMs,
      decodeTokens = raw.decodeTokens,
      decodeMs = raw.decodeMs,
      tokens = raw.tokenIds.size,
      tokensPerSec = tps,
      vtcmBytes = raw.vtcmBytes,
      stoppedEarly = raw.stoppedEarly,
      tokenIds = raw.tokenIds,
      textSha256 = raw.textSha256,
      textLen = raw.textLen,
    )
  }

  fun assertAegonHexagon(
    result: AegonJobResult,
    label: String,
    minTokens: Int = 8,
    baseline: AegonJobResult? = null,
  ) {
    assertEquals("$label: Aegon route must be NPU (got ${result.route}, err=${result.errorStatus})", "NPU", result.route)
    assertTrue("$label: Aegon fellBack must be false", !result.fellBack)
    assertTrue("$label: Aegon tokens=${result.tokens} < $minTokens", result.tokens >= minTokens)
    if (baseline != null) {
      assertEquals("$label: Aegon greedy token list mismatch vs baseline", baseline.tokenIds, result.tokenIds)
      assertEquals("$label: Aegon greedy text sha256 mismatch vs baseline", baseline.textSha256, result.textSha256)
    }
  }

  // ---------------------------------------------------------------------------
  // Tier 3: Option A (turn-taking on NPU) & Option B (concurrent)
  // ---------------------------------------------------------------------------

  data class TurnTakingResult(
    val route: String,
    val fellBack: Boolean,
    val anySirenFellBack: Boolean,
    val firstTokenMs: Double,
    val totalMs: Double,
    val timeToFirstSoundMs: Double,
    val tokens: Int,
    val tokensPerSec: Double,
    val vtcmBytes: Long,
    val sentenceCount: Int,
    val falseSplits: Int,
    val textSha256: String,
    val textLen: Int,
    val exactTokensMatch: Boolean,
    val exactTextShaMatch: Boolean,
    val textCoverageMatch: Boolean,
    val maxListenerGapMs: Double,
    val segments: JSONArray,
    val tokenIds: List<Int>,
  ) {
    fun toJson(): JSONObject = JSONObject()
      .put("route", route)
      .put("fell_back", fellBack)
      .put("any_siren_fell_back", anySirenFellBack)
      .put("first_token_ms", firstTokenMs)
      .put("total_ms", totalMs)
      .put("time_to_first_sound_ms", timeToFirstSoundMs)
      .put("tokens", tokens)
      .put("tokens_per_sec", tokensPerSec)
      .put("vtcm_bytes", vtcmBytes)
      .put("sentence_count", sentenceCount)
      .put("false_splits", falseSplits)
      .put("text_sha256", textSha256)
      .put("text_len", textLen)
      .put("exact_tokens_match", exactTokensMatch)
      .put("exact_text_sha_match", exactTextShaMatch)
      .put("text_coverage_match", textCoverageMatch)
      .put("max_listener_gap_ms", maxListenerGapMs)
      .put("segments", segments)
  }

  fun runAegonTurnTaking(
    llm: LlmHandle,
    siren: TtsHandle,
    formattedPrompt: String,
    maxTokens: Int,
    baseline: AegonJobResult? = null,
    memTracker: MemoryTracker? = null,
  ): TurnTakingResult {
    try {
      llm.reset()
    } catch (t: Throwable) {
      throw sanitizeThrowable(t, "turn_taking_reset")
    }
    val chunker = SentenceChunker()
    val allTokenIds = ArrayList<Int>()
    val rawJoined = StringBuilder()
    val spokenSentences = ArrayList<String>()
    val segments = JSONArray()

    var remaining = maxTokens
    var nextPrompt = formattedPrompt
    var firstTokenOverallMs = -1.0
    var timeToFirstSoundMs = -1.0
    var prevAegonStopNs = -1L
    var prevSirenAudioEndMs = -1.0
    var maxListenerGapMs = 0.0
    var lastRoute = ""
    var lastVtcmBytes = 0L
    var lastDecodeTps = 0.0
    var anyAegonFellBack = false
    var anySirenFellBack = false
    val totalStartNs = SystemClock.elapsedRealtimeNanos()
    var segIdx = 0

    fun speakSentence(sentence: String, segAegonRoute: String, segPauseInTextMs: Double, resumeOverheadMs: Double, segEmitted: Int) {
      val sOut = runSirenSpeak(siren, sentence)
      memTracker?.sample()
      val sr = sOut.result
      // M1: Validate every spoken sentence in Option A.
      assertTrue("turn_taking seg#$segIdx: Siren samples must be > 0", sr.samples > 0L)
      assertTrue("turn_taking seg#$segIdx: Siren rms=${sr.rms} < $MIN_RMS", sr.rms >= MIN_RMS)
      assertEquals("turn_taking seg#$segIdx: Siren textDone mismatch", sr.textLen, sr.textDone)

      if (sr.fellBack) anySirenFellBack = true
      val firstAudioAbsMs = sr.speakStartMs + sr.firstAudioMs
      if (timeToFirstSoundMs < 0.0) {
        timeToFirstSoundMs = (firstAudioAbsMs - (totalStartNs / 1e6)).coerceAtLeast(0.0)
      }
      val gapBeforeMs = if (prevSirenAudioEndMs >= 0.0) {
        (firstAudioAbsMs - prevSirenAudioEndMs).coerceAtLeast(0.0)
      } else {
        0.0
      }
      if (gapBeforeMs > maxListenerGapMs) maxListenerGapMs = gapBeforeMs
      prevSirenAudioEndMs = maxOf(prevSirenAudioEndMs, firstAudioAbsMs + sr.audioMs)
      spokenSentences.add(sentence)

      segments.put(
        JSONObject()
          .put("index", segIdx)
          .put("aegon_route", segAegonRoute)
          .put("seg_tokens", segEmitted)
          .put("pause_in_text_ms", segPauseInTextMs)
          .put("aegon_resume_overhead_ms", resumeOverheadMs)
          .put("siren_route", sr.route)
          .put("siren_fallbacks", sr.fallbacks)
          .put("siren_fell_back", sr.fellBack)
          .put("siren_speak_ms", sr.totalMs)
          .put("siren_first_audio_ms", sr.firstAudioMs)
          .put("siren_audio_ms", sr.audioMs)
          .put("siren_rms", sr.rms)
          .put("siren_text_done", sr.textDone)
          .put("siren_text_len", sr.textLen)
          .put("listener_gap_before_ms", gapBeforeMs),
      )
      segIdx++
    }

    while (remaining > 0) {
      val segStartNs = SystemClock.elapsedRealtimeNanos()
      var segFirstTokenNs = -1L
      var segEmitted = 0
      var readySentence: String? = null

      val genRes = try {
        llm.generate(nextPrompt, remaining, resetFirst = false, allowError = false) { tokenId, piece ->
          val nowNs = SystemClock.elapsedRealtimeNanos()
          if (segFirstTokenNs < 0L) segFirstTokenNs = nowNs
          if (firstTokenOverallMs < 0.0) firstTokenOverallMs = (nowNs - totalStartNs) / 1e6
          if (tokenId >= 0) {
            segEmitted++
            allTokenIds.add(tokenId)
          }
          rawJoined.append(piece)
          val emitted = chunker.feed(piece)
          if (emitted != null) {
            readySentence = emitted
            false
          } else {
            true
          }
        }
      } catch (t: Throwable) {
        throw sanitizeThrowable(t, "turn_taking_generate_seg$segIdx")
      }
      val stoppedEarly = genRes.stoppedEarly
      val segStopNs = SystemClock.elapsedRealtimeNanos()
      memTracker?.sample()

      val segRoute = genRes.route
      lastRoute = segRoute
      lastVtcmBytes = genRes.vtcmBytes
      if (genRes.decodeTokensPerSec > 0.0) lastDecodeTps = genRes.decodeTokensPerSec
      if (genRes.fellBack) anyAegonFellBack = true

      val pauseInTextMs = if (prevAegonStopNs >= 0L && segFirstTokenNs >= 0L) {
        (segFirstTokenNs - prevAegonStopNs) / 1e6
      } else {
        0.0
      }
      val resumeOverheadMs = if (prevAegonStopNs >= 0L && segFirstTokenNs >= 0L) {
        (segFirstTokenNs - segStartNs) / 1e6
      } else {
        0.0
      }

      val toSpeak = readySentence ?: if (!stoppedEarly) chunker.flush() else null
      if (toSpeak != null) {
        speakSentence(toSpeak, segRoute, pauseInTextMs, resumeOverheadMs, segEmitted)
      }

      prevAegonStopNs = segStopNs
      if (!stoppedEarly || segEmitted == 0) break
      remaining -= segEmitted
      nextPrompt = ""
    }

    val leftover = chunker.flush()
    if (leftover != null) {
      speakSentence(leftover, lastRoute, 0.0, 0.0, 0)
    }

    val totalMs = (SystemClock.elapsedRealtimeNanos() - totalStartNs) / 1e6
    val fullText = rawJoined.toString()
    val textSha = sha256Utf8(fullText)
    val falseSplits = SentenceChunker.countFalseBoundarySplits(spokenSentences, fullText)
    val exactTokens = baseline == null || allTokenIds == baseline.tokenIds
    val exactText = baseline == null || textSha == baseline.textSha256
    val textCoverageMatch = normalizeWs(spokenSentences.joinToString(" ")) == normalizeWs(fullText)
    assertTrue("turn_taking: spoken sentences did not cover full generated text", textCoverageMatch)

    return TurnTakingResult(
      route = lastRoute,
      fellBack = anyAegonFellBack,
      anySirenFellBack = anySirenFellBack,
      firstTokenMs = firstTokenOverallMs,
      totalMs = totalMs,
      timeToFirstSoundMs = timeToFirstSoundMs,
      tokens = allTokenIds.size,
      tokensPerSec = if (lastDecodeTps > 0.0) lastDecodeTps else if (totalMs > 0.0) allTokenIds.size * 1000.0 / totalMs else 0.0,
      vtcmBytes = lastVtcmBytes,
      sentenceCount = spokenSentences.size,
      falseSplits = falseSplits,
      textSha256 = textSha,
      textLen = fullText.length,
      exactTokensMatch = exactTokens,
      exactTextShaMatch = exactText,
      textCoverageMatch = textCoverageMatch,
      maxListenerGapMs = maxListenerGapMs,
      segments = segments,
      tokenIds = allTokenIds,
    )
  }

  data class OptionBResult(
    val aegonRoute: String,
    val aegonFellBack: Boolean,
    val aegonTokens: Int,
    val aegonFirstTokenMs: Double,
    val aegonTotalMs: Double,
    val aegonTokensPerSec: Double,
    val aegonVtcmBytes: Long,
    val textSha256: String,
    val exactTokensMatch: Boolean,
    val exactTextShaMatch: Boolean,
    val timeToFirstSoundMs: Double,
    val maxAudioGapMs: Double,
    val totalAnswerTimeMs: Double,
    val sentenceCount: Int,
    val falseSplits: Int,
    val sirenRouteCounts: JSONObject,
    val sirenSegments: JSONArray,
    val errorStatus: String? = null,
  ) {
    fun toJson(): JSONObject {
      val obj = JSONObject()
        .put("route", aegonRoute)
        .put("fell_back", aegonFellBack)
        .put("tokens", aegonTokens)
        .put("first_token_ms", aegonFirstTokenMs)
        .put("total_ms", aegonTotalMs)
        .put("tokens_per_sec", aegonTokensPerSec)
        .put("vtcm_bytes", aegonVtcmBytes)
        .put("text_sha256", textSha256)
        .put("exact_tokens_match", exactTokensMatch)
        .put("exact_text_sha_match", exactTextShaMatch)
        .put("time_to_first_sound_ms", timeToFirstSoundMs)
        .put("max_audio_gap_ms", maxAudioGapMs)
        .put("total_answer_time_ms", totalAnswerTimeMs)
        .put("sentence_count", sentenceCount)
        .put("false_splits", falseSplits)
        .put("siren_route_counts", sirenRouteCounts)
        .put("segments", sirenSegments)
      if (errorStatus != null) obj.put("error_status", errorStatus)
      return obj
    }
  }

  private const val QUEUE_END_SENTINEL = "\u0000__END__\u0000"

  fun runOptionBConcurrent(
    llm: LlmHandle,
    siren: TtsHandle,
    formattedPrompt: String,
    maxTokens: Int,
    baseline: AegonJobResult,
    memTracker: MemoryTracker,
    aegonHung: AtomicBoolean,
    sirenHung: AtomicBoolean,
    sirenRoute: EngineRoute = EngineRoute.AUTO,
  ): OptionBResult {
    val queue = LinkedBlockingQueue<String>()
    val startNs = SystemClock.elapsedRealtimeNanos()
    val startMs = startNs / 1e6

    val aegonErr = AtomicReference<Throwable?>(null)
    val aegonResRef = AtomicReference<AegonJobResult?>(null)
    val rawJoined = StringBuilder()

    val aegonThread = Thread({
      try {
        llm.reset()
        val chunker = SentenceChunker()
        val genRes = llm.generate(formattedPrompt, maxTokens, resetFirst = false, allowError = false) { _, piece ->
          synchronized(rawJoined) { rawJoined.append(piece) }
          chunker.feed(piece)?.let { queue.put(it) }
          true
        }
        chunker.flush()?.let { queue.put(it) }
        aegonResRef.set(
          AegonJobResult(
            route = genRes.route,
            fellBack = genRes.fellBack,
            fallbackReason = genRes.fallbackReason,
            hardwareWaitMs = genRes.hardwareWaitMs,
            firstOutputMs = genRes.firstOutputMs,
            firstTokenMs = genRes.firstTokenMs,
            totalMs = genRes.totalMs,
            prefillTokens = genRes.prefillTokens,
            prefillMs = genRes.prefillMs,
            decodeTokens = genRes.decodeTokens,
            decodeMs = genRes.decodeMs,
            tokens = genRes.tokenIds.size,
            tokensPerSec = if (genRes.decodeTokensPerSec > 0.0) {
              genRes.decodeTokensPerSec
            } else if (genRes.totalMs > 0.0) {
              genRes.tokenIds.size * 1000.0 / genRes.totalMs
            } else {
              0.0
            },
            vtcmBytes = genRes.vtcmBytes,
            stoppedEarly = genRes.stoppedEarly,
            tokenIds = genRes.tokenIds,
            textSha256 = genRes.textSha256,
            textLen = genRes.textLen,
          ),
        )
      } catch (t: Throwable) {
        aegonErr.set(sanitizeThrowable(t, "option_b_llm"))
      } finally {
        queue.put(QUEUE_END_SENTINEL)
      }
    }, "option-b-llm")

    val sirenErr = AtomicReference<Throwable?>(null)
    val spokenSentences = ArrayList<String>()
    val sirenSegments = JSONArray()
    val routeCounts = HashMap<String, Int>()
    var timeToFirstSoundMs = -1.0
    var prevAudioEndMs = -1.0
    var maxAudioGapMs = 0.0
    val sentenceCounter = AtomicInteger(0)

    val sirenThread = Thread({
      try {
        while (true) {
          val sentence = queue.poll(120, TimeUnit.SECONDS)
            ?: throw AssertionError("Option B Siren consumer timed out waiting for sentence")
          if (sentence == QUEUE_END_SENTINEL) break
          val out = runSirenSpeak(siren, sentence, route = sirenRoute)
          memTracker.sample()
          val sr = out.result
          assertTrue("Option B Siren rms=${sr.rms} too low", sr.rms >= MIN_RMS)
          assertEquals("Option B Siren textDone mismatch", sr.textLen, sr.textDone)
          routeCounts[sr.route] = (routeCounts[sr.route] ?: 0) + 1
          val firstAudioAbsMs = sr.speakStartMs + sr.firstAudioMs
          if (timeToFirstSoundMs < 0.0) {
            timeToFirstSoundMs = (firstAudioAbsMs - startMs).coerceAtLeast(0.0)
          }
          val gapBeforeMs = if (prevAudioEndMs >= 0.0) {
            (firstAudioAbsMs - prevAudioEndMs).coerceAtLeast(0.0)
          } else {
            0.0
          }
          if (gapBeforeMs > maxAudioGapMs) maxAudioGapMs = gapBeforeMs
          prevAudioEndMs = maxOf(prevAudioEndMs, firstAudioAbsMs + sr.audioMs)
          val idx = sentenceCounter.getAndIncrement()
          spokenSentences.add(sentence)
          sirenSegments.put(
            JSONObject()
              .put("index", idx)
              .put("route", sr.route)
              .put("fallbacks", sr.fallbacks)
              .put("fell_back", sr.fellBack)
              .put("speak_ms", sr.totalMs)
              .put("first_audio_ms", sr.firstAudioMs)
              .put("audio_ms", sr.audioMs)
              .put("rms", sr.rms)
              .put("gap_before_ms", gapBeforeMs),
          )
        }
      } catch (t: Throwable) {
        sirenErr.set(sanitizeThrowable(t, "option_b_siren"))
      }
    }, "option-b-siren")

    aegonThread.start()
    sirenThread.start()
    try {
      aegonThread.join(180_000L)
      sirenThread.join(180_000L)
    } finally {
      if (aegonThread.isAlive) {
        runCatching { llm.cancel() }
        joinWorkerOrMarkHung(aegonThread, 90_000L, aegonHung)
      }
      if (sirenThread.isAlive) {
        sirenThread.interrupt()
        joinWorkerOrMarkHung(sirenThread, 90_000L, sirenHung)
      }
    }
    assertTrue("Option B Aegon thread hung; refusing unsafe close", !aegonHung.get())
    assertTrue("Option B Siren thread hung; refusing unsafe close", !sirenHung.get())
    aegonErr.get()?.let { throw sanitizeThrowable(it, "option_b_aegon") }
    sirenErr.get()?.let { throw sanitizeThrowable(it, "option_b_siren") }

    val totalAnswerTimeMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e6
    val aRes = aegonResRef.get() ?: error("Option B Aegon returned null result")
    val joined = synchronized(rawJoined) { rawJoined.toString() }
    val routeCountsJson = JSONObject()
    for ((k, v) in routeCounts) routeCountsJson.put(k, v)

    return OptionBResult(
      aegonRoute = aRes.route,
      aegonFellBack = aRes.fellBack,
      aegonTokens = aRes.tokens,
      aegonFirstTokenMs = aRes.firstTokenMs,
      aegonTotalMs = aRes.totalMs,
      aegonTokensPerSec = aRes.tokensPerSec,
      aegonVtcmBytes = aRes.vtcmBytes,
      textSha256 = aRes.textSha256,
      exactTokensMatch = aRes.tokenIds == baseline.tokenIds,
      exactTextShaMatch = aRes.textSha256 == baseline.textSha256,
      timeToFirstSoundMs = timeToFirstSoundMs,
      maxAudioGapMs = maxAudioGapMs,
      totalAnswerTimeMs = totalAnswerTimeMs,
      sentenceCount = spokenSentences.size,
      falseSplits = SentenceChunker.countFalseBoundarySplits(spokenSentences, joined),
      sirenRouteCounts = routeCountsJson,
      sirenSegments = sirenSegments,
    )
  }

  // ---------------------------------------------------------------------------
  // WAV loading & utilities
  // ---------------------------------------------------------------------------

  fun readWavTo16kFloat(file: File): FloatArray {
    val bytes = file.readBytes()
    require(bytes.size >= 12) { "WAV file too short: ${bytes.size} bytes" }
    val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
    val riff = String(bytes, 0, 4, Charsets.US_ASCII)
    val wave = String(bytes, 8, 4, Charsets.US_ASCII)
    require(riff == "RIFF" && wave == "WAVE") { "Unsupported WAV header in ${file.name}" }

    var audioFormat = -1
    var channels = -1
    var sampleRate = -1
    var bitsPerSample = -1
    var dataOffset = -1
    var dataSize = -1

    var pos = 12
    while (pos + 8 <= bytes.size) {
      val chunkId = String(bytes, pos, 4, Charsets.US_ASCII)
      val chunkSizeLong = bb.getInt(pos + 4).toLong() and 0xFFFFFFFFL
      val payloadStart = pos + 8
      if (chunkSizeLong > (bytes.size - payloadStart).toLong()) break
      val chunkSize = chunkSizeLong.toInt()
      if (chunkId == "fmt " && chunkSize >= 16) {
        audioFormat = bb.getShort(payloadStart).toInt() and 0xFFFF
        channels = bb.getShort(payloadStart + 2).toInt() and 0xFFFF
        sampleRate = bb.getInt(payloadStart + 4)
        bitsPerSample = bb.getShort(payloadStart + 14).toInt() and 0xFFFF
      } else if (chunkId == "data") {
        dataOffset = payloadStart
        dataSize = chunkSize
      }
      pos = payloadStart + chunkSize + (chunkSize and 1)
    }

    require(channels > 0 && sampleRate > 0 && dataOffset >= 0 && dataSize > 0) {
      "Invalid WAV chunks in ${file.name}: fmt=$audioFormat ch=$channels sr=$sampleRate bits=$bitsPerSample data=$dataSize"
    }

    if (audioFormat == 1 && bitsPerSample == 16) {
      val frameBytes = channels * 2
      val frameCount = dataSize / frameBytes
      val mono = ShortArray(frameCount)
      for (i in 0 until frameCount) {
        val base = dataOffset + i * frameBytes
        if (channels == 1) {
          mono[i] = bb.getShort(base)
        } else {
          var sum = 0
          for (c in 0 until channels) sum += bb.getShort(base + c * 2).toInt()
          mono[i] = (sum / channels).toShort()
        }
      }
      return PcmResampler.resampleTo16kFloat(mono, sampleRate)
    }

    if (audioFormat == 3 && bitsPerSample == 32) {
      val frameBytes = channels * 4
      val frameCount = dataSize / frameBytes
      val mono = ShortArray(frameCount)
      for (i in 0 until frameCount) {
        val base = dataOffset + i * frameBytes
        var sum = 0f
        for (c in 0 until channels) sum += bb.getFloat(base + c * 4)
        val avg = (sum / channels.toFloat()).coerceIn(-1.0f, 1.0f)
        mono[i] = (avg * 32767.0f).toInt().coerceIn(-32768, 32767).toShort()
      }
      return PcmResampler.resampleTo16kFloat(mono, sampleRate)
    }

    throw IllegalArgumentException(
      "Unsupported WAV encoding in ${file.name}: format=$audioFormat bitsPerSample=$bitsPerSample",
    )
  }

  fun repeatToMinSeconds(pcm16k: FloatArray, minSeconds: Double): FloatArray {
    val targetLen = (minSeconds * PcmResampler.TARGET_RATE_HZ).toInt()
    if (pcm16k.size >= targetLen) return pcm16k
    val gapLen = PcmResampler.TARGET_RATE_HZ / 4
    val out = ArrayList<FloatArray>()
    var total = 0
    while (total < targetLen) {
      out.add(pcm16k)
      total += pcm16k.size
      if (total < targetLen) {
        val gap = FloatArray(gapLen)
        out.add(gap)
        total += gapLen
      }
    }
    val joined = FloatArray(total)
    var pos = 0
    for (chunk in out) {
      chunk.copyInto(joined, pos)
      pos += chunk.size
    }
    return joined
  }

  fun waitQuietly(latch: CountDownLatch, timeoutMs: Long): Boolean =
    runCatching { latch.await(timeoutMs, TimeUnit.MILLISECONDS) }.getOrDefault(false)
}
