// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.os.SystemClock
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Test N1: Lightweight ASR on CPU alongside LLM on NPU and TTS on GPU.
 *
 * Strictly neutral class/method/thread naming, zero direct engine SDK imports, and privacy-safe
 * telemetry (counts, timings, memory, and SHA-256 hashes only — never heard, spoken, or generated
 * text).
 */
@RunWith(AndroidJUnit4::class)
class ThreeEnginesNanoCpuTest {

  private companion object {
    const val SYNTHETIC_SPEECH_NOTE =
      "8 question clips synthesized with siren on PC; clean synthetic speech is not a real-world accuracy benchmark"
    const val QUEUE_END_SENTINEL = "\u0000__END__\u0000"
    const val ROUNDS = 3
    const val SETTLE_MS = 250L
    const val MIN_LLM_TOKENS = 8

    val CLIP_SPECS = listOf(
      ClipSpec("clip_00_fox", "clip_00_fox.wav", "The quick brown fox jumps over the lazy dog near the quiet river."),
      ClipSpec("clip_01_q1", "clip_01_q1.wav", "What time does the train leave for Boston at seven thirty tomorrow morning?"),
      ClipSpec("clip_02_q2", "clip_02_q2.wav", "Can you remind Elena Alvarez to bring the blue folder on Friday?"),
      ClipSpec("clip_03_q3", "clip_03_q3.wav", "How many cups of water do I need for three cups of rice?"),
      ClipSpec("clip_04_q4", "clip_04_q4.wav", "Did Doctor Patel call back about my appointment on May fourteen?"),
      ClipSpec("clip_05_q5", "clip_05_q5.wav", "What is the weather forecast for this weekend in Seattle?"),
      ClipSpec("clip_06_q6", "clip_06_q6.wav", "Could you set a timer for fifteen minutes while the soup simmers?"),
      ClipSpec("clip_07_q7", "clip_07_q7.wav", "Where did Marcus leave the spare keys for the garage door?"),
      ClipSpec("clip_08_q8", "clip_08_q8.wav", "How do I turn off notifications after ten o'clock at night?"),
    )

    val STEP5_CLIP_IDS = listOf("clip_01_q1", "clip_02_q2", "clip_04_q4")
    val TOPOLOGY_LOG_KEYWORDS = listOf(
      "thread",
      "topolog",
      "simd",
      "neon",
      "i8mm",
      "dotprod",
      "fp16",
      "sve",
      "cpu",
      "core",
      "big",
      "little",
      "pool",
      "init",
      "arch",
      "backend",
      "route",
    )
    const val TOPOLOGY_LOG_MAX_LINES = 64
    const val TOPOLOGY_LOG_MAX_CHARS = 240
  }

  private data class ClipSpec(
    val id: String,
    val fileName: String,
    val expectedText: String,
  )

  private data class LoadedClip(
    val id: String,
    val fileName: String,
    val expectedText: String,
    val pcm16k: FloatArray,
  )

  private data class TimedAsrSample(
    val clipId: String,
    val startNs: Long,
    val endNs: Long,
    val result: AsrJobResult,
  )

  private data class StreamedPipelineResult(
    val llmResult: ThreeEnginesSupport.AegonJobResult,
    val llmStartNs: Long,
    val firstSoundNs: Long,
    val ttsReloadMs: Long,
    val llmAliveAtTtsReloadStart: Boolean,
    val ttsReloadStartNs: Long,
    val ttsReloadEndNs: Long,
    val gapSummary: GapSummary,
    val sentenceCount: Int,
    val falseSplits: Int,
    val ttsSegments: JSONArray,
  )

  // ---------------------------------------------------------------------------
  // Argument, clip, and JSON helpers
  // ---------------------------------------------------------------------------

  private fun loadSingleModelArg(pathKey: String, shaKey: String): File {
    val bundle = TestHelpers.args()
    val rawPath = bundle.getString(pathKey)?.trim().orEmpty()
    val rawSha = bundle.getString(shaKey)?.trim().takeUnless { it.isNullOrEmpty() }
    assertTrue("Missing -e $pathKey argument", rawPath.isNotEmpty())
    val (file, _) = TestHelpers.ensureReadableSingleFile(rawPath, rawSha)
    assertTrue("$pathKey missing: ${file.absolutePath}", file.isFile)
    return file
  }

  private fun loadClips(): List<LoadedClip> {
    val rawDir = TestHelpers.args().getString("clips_dir")?.trim()?.trimEnd('/').orEmpty()
    assertTrue("Missing -e clips_dir argument", rawDir.isNotEmpty())
    return CLIP_SPECS.map { spec ->
      val fullPath = "$rawDir/${spec.fileName}"
      val (file, _) = TestHelpers.ensureReadableSingleFile(fullPath)
      assertTrue("Clip missing: ${spec.fileName}", file.isFile)
      val pcm = ThreeEnginesSupport.readWavTo16kFloat(file)
      assertTrue("Clip PCM must be non-empty: ${spec.fileName}", pcm.isNotEmpty())
      LoadedClip(
        id = spec.id,
        fileName = spec.fileName,
        expectedText = spec.expectedText,
        pcm16k = pcm,
      )
    }
  }

  private fun baseResult(
    mem: ThreeEnginesSupport.MemoryTracker,
    devStart: ThreeEnginesSupport.DeviceSnapshot,
    adsp: ThreeEnginesSupport.AdspPathSnapshot,
  ): JSONObject {
    val devEnd = ThreeEnginesSupport.readDeviceSnapshot()
    mem.finish()
    val obj = JSONObject()
      .put("synthetic_speech_not_accuracy_benchmark", true)
      .put("synthetic_speech_note", SYNTHETIC_SPEECH_NOTE)
      .put("adsp_path", adsp.toJson())
    ThreeEnginesSupport.putDeviceSnapshots(obj, devStart, devEnd)
    mem.putInto(obj)
    return obj
  }

  private fun closeEnginesSafely(
    tts: TtsHandle?,
    ttsHung: AtomicBoolean,
    asr: AsrHandle?,
    asrHung: AtomicBoolean,
    llm: LlmHandle?,
    llmHung: AtomicBoolean,
  ) {
    if (asr != null && !asrHung.get()) {
      runCatching { asr.close() }
    }
    if (llm != null && !llmHung.get()) {
      runCatching { llm.close() }
    }
    if (tts != null && !ttsHung.get()) {
      runCatching { tts.close() }
    }
  }

  private fun asrJobToJson(clipId: String, r: AsrJobResult): JSONObject {
    val obj = JSONObject()
      .put("clip_id", clipId)
      .put("audio_ms", r.audioMs)
      .put("total_ms", r.totalMs)
      .put("first_output_ms", r.firstOutputMs)
      .put("mel_ms", r.melMs)
      .put("encode_ms", r.encodeMs)
      .put("decode_ms", r.decodeMs)
      .put("swap_ms", r.swapMs)
      .put("hardware_wait_ms", r.hardwareWaitMs)
      .put("route", r.route)
      .put("route_detail", r.routeDetail)
      .put("fell_back", r.fellBack)
      .put("word_hits", r.wordHits)
      .put("word_total", r.wordTotal)
      .put("word_recall", r.wordRecall)
      .put("heard_word_count", r.heardWordCount)
      .put("heard_char_count", r.heardCharCount)
      .put("text_sha256", r.textSha256)
    if (r.fallbackReason.isNotEmpty()) obj.put("fallback_reason", r.fallbackReason)
    if (r.errorCode != null) obj.put("error_status", r.errorCode)
    return obj
  }

  private fun assertAsrJob(r: AsrJobResult, expectedRoute: String, label: String) {
    assertEquals("$label: unexpected ASR error=${r.errorCode}", null, r.errorCode)
    assertEquals("$label: ASR route must be $expectedRoute (got ${r.route})", expectedRoute, r.route)
    assertTrue("$label: ASR fellBack must be false (reason=${r.fallbackReason})", !r.fellBack)
    assertTrue("$label: ASR heardWordCount must be > 0 (got ${r.heardWordCount})", r.heardWordCount > 0)
  }

  private fun assertTtsSegmentGpu(sr: ThreeEnginesSupport.SirenJobResult, label: String) {
    assertEquals("$label: TTS route must be GPU (got ${sr.route})", "GPU", sr.route)
    assertTrue("$label: TTS fellBack must be false (reason=${sr.fallbackReason})", !sr.fellBack)
    assertTrue("$label: TTS samples must be > 0", sr.samples > 0L)
    assertTrue("$label: TTS rms=${sr.rms} too low", sr.rms >= ThreeEnginesSupport.MIN_RMS)
    assertEquals("$label: TTS textDone mismatch", sr.textLen, sr.textDone)
  }

  private fun assertLlmNpu(
    result: ThreeEnginesSupport.AegonJobResult,
    label: String,
    minTokens: Int = MIN_LLM_TOKENS,
    baseline: ThreeEnginesSupport.AegonJobResult? = null,
  ) {
    assertEquals("$label: LLM route must be NPU (got ${result.route}, err=${result.errorStatus})", "NPU", result.route)
    assertTrue("$label: LLM fellBack must be false", !result.fellBack)
    assertTrue("$label: LLM tokens=${result.tokens} < $minTokens", result.tokens >= minTokens)
    if (baseline != null) {
      assertEquals("$label: LLM greedy token list mismatch vs baseline", baseline.tokenIds, result.tokenIds)
      assertEquals("$label: LLM greedy text sha256 mismatch vs baseline", baseline.textSha256, result.textSha256)
    }
  }

  private fun toLlmJobResult(raw: LlmRawGenResult): ThreeEnginesSupport.AegonJobResult {
    val tps = if (raw.decodeTokensPerSec > 0.0) {
      raw.decodeTokensPerSec
    } else if (raw.totalMs > 0.0 && raw.tokenIds.isNotEmpty()) {
      raw.tokenIds.size * 1000.0 / raw.totalMs
    } else {
      0.0
    }
    return ThreeEnginesSupport.AegonJobResult(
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
      errorStatus = raw.errorStatus,
    )
  }

  private fun median(values: List<Double>): Double {
    if (values.isEmpty()) return 0.0
    val sorted = values.sorted()
    val mid = sorted.size / 2
    return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2.0
  }

  private fun mean(values: List<Double>): Double =
    if (values.isEmpty()) 0.0 else values.sum() / values.size.toDouble()

  private fun runAsrBaselineClips(
    asr: AsrHandle,
    clips: List<LoadedClip>,
    count: Int,
    expectedRoute: String,
    labelPrefix: String,
  ): Pair<JSONArray, Double> {
    val arr = JSONArray()
    val totals = ArrayList<Double>()
    val n = minOf(count, clips.size)
    for (i in 0 until n) {
      val clip = clips[i]
      val res = asr.transcribe(clip.pcm16k, clip.expectedText)
      assertAsrJob(res, expectedRoute, "${labelPrefix}_${clip.id}")
      totals.add(res.totalMs)
      arr.put(asrJobToJson(clip.id, res))
    }
    return arr to median(totals)
  }

  private fun runStreamedLlmToTts(
    llm: LlmHandle,
    loadedTts: TtsHandle?,
    openTtsForReload: (() -> TtsHandle)?,
    formattedPrompt: String,
    maxTokens: Int,
    baseline: ThreeEnginesSupport.AegonJobResult,
    mem: ThreeEnginesSupport.MemoryTracker,
    llmHung: AtomicBoolean,
    ttsHung: AtomicBoolean,
    threadPrefix: String,
    onTtsReady: ((TtsHandle) -> Unit)? = null,
    closeTtsOnExit: Boolean = false,
  ): StreamedPipelineResult {
    val queue = LinkedBlockingQueue<String>()
    val llmStartNsRef = AtomicLong(-1L)
    val firstSoundNsRef = AtomicLong(-1L)
    val ttsReloadStartNsRef = AtomicLong(-1L)
    val ttsReloadEndNsRef = AtomicLong(-1L)
    val ttsReloadMsRef = AtomicLong(0L)
    val llmAliveAtReloadStart = AtomicBoolean(false)

    val llmErr = AtomicReference<Throwable?>(null)
    val llmResRef = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
    val rawJoined = StringBuilder()

    val llmThread = Thread({
      try {
        llm.reset()
        val chunker = SentenceChunker()
        llmStartNsRef.set(SystemClock.elapsedRealtimeNanos())
        val raw = llm.generate(formattedPrompt, maxTokens, resetFirst = false, allowError = false) { _, piece ->
          synchronized(rawJoined) { rawJoined.append(piece) }
          chunker.feed(piece)?.let { queue.put(it) }
          true
        }
        chunker.flush()?.let { queue.put(it) }
        llmResRef.set(toLlmJobResult(raw))
      } catch (t: Throwable) {
        llmErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "${threadPrefix}_llm"))
      } finally {
        queue.put(QUEUE_END_SENTINEL)
      }
    }, "$threadPrefix-llm")

    val ttsErr = AtomicReference<Throwable?>(null)
    val spokenSentences = ArrayList<String>()
    val ttsSegments = JSONArray()
    val sentenceIdx = AtomicInteger(0)
    val gapTrackerRef = AtomicReference<GapTracker?>(null)
    val acquiredTtsRef = AtomicReference<TtsHandle?>(loadedTts)

    val ttsThread = Thread({
      var localTts: TtsHandle? = loadedTts
      try {
        if (localTts == null) {
          val openFn = openTtsForReload ?: error("$threadPrefix: missing TTS reload supplier")
          val startNs = SystemClock.elapsedRealtimeNanos()
          ttsReloadStartNsRef.set(startNs)
          llmAliveAtReloadStart.set(llmThread.isAlive)
          val reopened = openFn()
          val endNs = SystemClock.elapsedRealtimeNanos()
          ttsReloadEndNsRef.set(endNs)
          ttsReloadMsRef.set(((endNs - startNs) / 1e6).toLong().coerceAtLeast(0L))
          acquiredTtsRef.set(reopened)
          assertEquals("$threadPrefix: reloaded TTS must be GPU", "GPU", reopened.route)
          localTts = reopened
          onTtsReady?.invoke(reopened)
        }
        val activeTts = localTts
        val gapTracker = GapTracker(activeTts.sampleRate)
        gapTrackerRef.set(gapTracker)
        var prevAudioEndMs = -1.0

        while (true) {
          val sentence = queue.poll(120L, TimeUnit.SECONDS)
            ?: throw AssertionError("$threadPrefix: TTS consumer timed out waiting for sentence")
          if (sentence == QUEUE_END_SENTINEL) break
          val idx = sentenceIdx.getAndIncrement()
          val uttStartNs = SystemClock.elapsedRealtimeNanos()
          gapTracker.beginUtterance(uttStartNs / 1e6)
          val out = ThreeEnginesSupport.runSirenSpeak(activeTts, sentence, route = EngineRoute.AUTO) { count, nowMs ->
            firstSoundNsRef.compareAndSet(-1L, SystemClock.elapsedRealtimeNanos())
            gapTracker.onChunk(count, nowMs)
          }
          mem.sample()
          val sr = out.result
          assertTtsSegmentGpu(sr, "${threadPrefix}_seg$idx")
          val firstAudioAbsMs = sr.speakStartMs + sr.firstAudioMs
          val gapBeforeMs = if (prevAudioEndMs >= 0.0) {
            (firstAudioAbsMs - prevAudioEndMs).coerceAtLeast(0.0)
          } else {
            0.0
          }
          prevAudioEndMs = maxOf(prevAudioEndMs, firstAudioAbsMs + sr.audioMs)
          spokenSentences.add(sentence)
          ttsSegments.put(
            JSONObject()
              .put("index", idx)
              .put("route", sr.route)
              .put("fallbacks", sr.fallbacks)
              .put("fell_back", sr.fellBack)
              .put("speak_ms", sr.totalMs)
              .put("first_output_ms", sr.firstOutputMs)
              .put("audio_ms", sr.audioMs)
              .put("rms", sr.rms)
              .put("text_done", sr.textDone)
              .put("text_len", sr.textLen)
              .put("gap_before_ms", gapBeforeMs),
          )
        }
      } catch (t: Throwable) {
        ttsErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "${threadPrefix}_tts"))
        if (llmThread.isAlive) {
          runCatching { llm.cancel() }
        }
      }
    }, "$threadPrefix-tts")

    llmThread.start()
    ttsThread.start()
    try {
      llmThread.join(180_000L)
      ttsThread.join(180_000L)
    } finally {
      if (llmThread.isAlive) {
        runCatching { llm.cancel() }
        ThreeEnginesSupport.joinWorkerOrMarkHung(llmThread, 90_000L, llmHung)
      }
      if (ttsThread.isAlive) {
        ttsThread.interrupt()
        ThreeEnginesSupport.joinWorkerOrMarkHung(ttsThread, 90_000L, ttsHung)
      }
      if (closeTtsOnExit && !ttsHung.get()) {
        val toClose = acquiredTtsRef.get()
        if (toClose != null && toClose !== loadedTts) {
          runCatching { toClose.close() }
        }
      }
    }
    assertTrue("$threadPrefix: LLM thread hung; refusing unsafe close", !llmHung.get())
    assertTrue("$threadPrefix: TTS thread hung; refusing unsafe close", !ttsHung.get())
    llmErr.get()?.let { throw it }
    ttsErr.get()?.let { throw it }

    val llmRes = llmResRef.get() ?: error("$threadPrefix: LLM returned null result")
    assertLlmNpu(llmRes, "${threadPrefix}_llm", baseline = baseline)

    val joined = synchronized(rawJoined) { rawJoined.toString() }
    val coverageOk = ThreeEnginesSupport.normalizeWs(spokenSentences.joinToString(" ")) ==
      ThreeEnginesSupport.normalizeWs(joined)
    assertTrue("$threadPrefix: spoken sentences did not cover full generated text", coverageOk)
    val falseSplits = SentenceChunker.countFalseBoundarySplits(spokenSentences, joined)
    assertEquals("$threadPrefix: false sentence splits", 0, falseSplits)
    assertTrue("$threadPrefix: expected at least 1 spoken sentence", spokenSentences.isNotEmpty())

    val gapSnap = gapTrackerRef.get()?.snapshot() ?: error("$threadPrefix: missing gap tracker")
    assertEquals("$threadPrefix: expected 0 playback gaps (max=${gapSnap.maxGapMs} ms)", 0, gapSnap.gapCount)
    val firstSoundNs = firstSoundNsRef.get()
    assertTrue("$threadPrefix: never received first TTS audio chunk", firstSoundNs > 0L)

    return StreamedPipelineResult(
      llmResult = llmRes,
      llmStartNs = llmStartNsRef.get(),
      firstSoundNs = firstSoundNs,
      ttsReloadMs = ttsReloadMsRef.get(),
      llmAliveAtTtsReloadStart = llmAliveAtReloadStart.get(),
      ttsReloadStartNs = ttsReloadStartNsRef.get(),
      ttsReloadEndNs = ttsReloadEndNsRef.get(),
      gapSummary = gapSnap,
      sentenceCount = spokenSentences.size,
      falseSplits = falseSplits,
      ttsSegments = ttsSegments,
    )
  }

  // ---------------------------------------------------------------------------
  // Step 1: Alone, same 9 clips (Nano CPU, Nano NPU, Turbo NPU)
  // ---------------------------------------------------------------------------

  private data class Step1Config(
    val name: String,
    val modelFile: File,
    val requestedRoute: EngineRoute,
    val expectedRoute: String,
  )

  @Test
  fun testN1Step1AloneSameClips() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val turboFile = loadSingleModelArg("turbo_model", "turbo_model_sha256")
    val clips = loadClips()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()

    val configs = listOf(
      Step1Config("nano_cpu", nanoFile, EngineRoute.CPU, "CPU"),
      Step1Config("nano_npu", nanoFile, EngineRoute.AUTO, "NPU"),
      Step1Config("turbo_npu", turboFile, EngineRoute.AUTO, "NPU"),
    )

    val configsJson = JSONArray()
    var activeAsr: AsrHandle? = null
    try {
      for (cfg in configs) {
        val (asr, loadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s1-${cfg.name}-load") {
          AsrHandle.open(ctx, cfg.modelFile, route = cfg.requestedRoute, lowPriority = true)
        }
        activeAsr = asr
        assertEquals(
          "N1 S1 ${cfg.name}: loaded route must be ${cfg.expectedRoute} (got ${asr.route})",
          cfg.expectedRoute,
          asr.route,
        )
        val modelMemoryBytes = asr.modelMemoryBytes
        val loadMs = asr.initialLoadMs

        val allTotalMs = ArrayList<Double>()
        val allFirstOutputMs = ArrayList<Double>()
        val perClipTotals = HashMap<String, MutableList<Double>>()
        val roundsArr = JSONArray()

        val (_, postRoundsMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s1-${cfg.name}-rounds") {
          for (round in 1..ROUNDS) {
            val clipsArr = JSONArray()
            val roundTotalMs = ArrayList<Double>()
            var roundHits = 0
            var roundTotal = 0
            for (clip in clips) {
              val res = asr.transcribe(clip.pcm16k, clip.expectedText)
              assertAsrJob(res, cfg.expectedRoute, "n1_s1_${cfg.name}_r${round}_${clip.id}")
              allTotalMs.add(res.totalMs)
              allFirstOutputMs.add(res.firstOutputMs)
              roundTotalMs.add(res.totalMs)
              perClipTotals.getOrPut(clip.id) { ArrayList() }.add(res.totalMs)
              roundHits += res.wordHits
              roundTotal += res.wordTotal
              clipsArr.put(asrJobToJson(clip.id, res))
            }
            val roundRecall = if (roundTotal > 0) roundHits.toDouble() / roundTotal.toDouble() else 0.0
            roundsArr.put(
              JSONObject()
                .put("round", round)
                .put("median_total_ms", median(roundTotalMs))
                .put("mean_total_ms", mean(roundTotalMs))
                .put("word_hits", roundHits)
                .put("word_total", roundTotal)
                .put("word_recall", roundRecall)
                .put("clips", clipsArr),
            )
          }
        }

        val perClipMedianJson = JSONObject()
        for (clip in clips) {
          perClipMedianJson.put(clip.id, median(perClipTotals[clip.id].orEmpty()))
        }
        var totalHits = 0
        var totalWords = 0
        for (i in 0 until roundsArr.length()) {
          val rObj = roundsArr.getJSONObject(i)
          totalHits += rObj.getInt("word_hits")
          totalWords += rObj.getInt("word_total")
        }
        val overallRecall = if (totalWords > 0) totalHits.toDouble() / totalWords.toDouble() else 0.0

        configsJson.put(
          JSONObject()
            .put("config", cfg.name)
            .put("requested_route", cfg.requestedRoute.name)
            .put("loaded_route", asr.route)
            .put("load_ms", loadMs)
            .put("load_mem", loadMem)
            .put("model_memory_bytes", modelMemoryBytes)
            .put("post_rounds_mem", postRoundsMem)
            .put("summary", JSONObject()
              .put("median_total_ms", median(allTotalMs))
              .put("mean_total_ms", mean(allTotalMs))
              .put("median_first_output_ms", median(allFirstOutputMs))
              .put("mean_first_output_ms", mean(allFirstOutputMs))
              .put("total_word_hits", totalHits)
              .put("total_word_total", totalWords)
              .put("word_recall", overallRecall)
              .put("per_clip_median_total_ms", perClipMedianJson))
            .put("rounds", roundsArr),
        )

        asr.close()
        activeAsr = null
        Thread.sleep(SETTLE_MS)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("rounds_per_config", ROUNDS)
        .put("clip_count", clips.size)
        .put("configs", configsJson)
      TestHelpers.emitResult("n1_step1_alone_same_clips", json)
    } finally {
      runCatching { activeAsr?.close() }
    }
  }

  // ---------------------------------------------------------------------------
  // Step 2: Nano CPU while LLM writes a long answer on NPU
  // ---------------------------------------------------------------------------

  @Test
  fun testN1Step2CpuAsrWhileLlmNpu() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val clips = loadClips()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var asr: AsrHandle? = null
    var llm: LlmHandle? = null
    val asrHung = AtomicBoolean(false)
    val llmHung = AtomicBoolean(false)
    val noTtsHung = AtomicBoolean(false)
    try {
      val (loadedAsr, asrLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s2-asr-load") {
        AsrHandle.open(ctx, nanoFile, route = EngineRoute.CPU, lowPriority = true)
      }
      asr = loadedAsr
      assertEquals("N1 S2: Nano must load on CPU", "CPU", loadedAsr.route)

      val (loadedLlm, llmLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s2-llm-load") {
        ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
      }
      llm = loadedLlm
      assertEquals("N1 S2: LLM must load on NPU", "NPU", loadedLlm.route)

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = false, expectRoar = false, expectAegon = true, label = "n1_s2")

      // Baselines: LLM alone (160 tokens, greedy) + Nano CPU alone on clips 0, 1, 2.
      val llmBase = ThreeEnginesSupport.runAegonGenerate(loadedLlm, prompt, maxTokens = 160)
      assertLlmNpu(llmBase, "n1_s2_llm_base", minTokens = 12)
      val (asrBaseArr, asrBaseMedianMs) = runAsrBaselineClips(loadedAsr, clips, 3, "CPU", "n1_s2_asr_base")
      mem.sample()

      val roundsArr = JSONArray()
      for (round in 1..ROUNDS) {
        val (roundObj, roundMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s2-r$round") {
          val llmStarted = CountDownLatch(1)
          val llmDone = AtomicBoolean(false)
          val llmStartNs = AtomicLong(-1L)
          val llmEndNs = AtomicLong(-1L)
          val llmResRef = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
          val llmErr = AtomicReference<Throwable?>(null)
          val asrSamples = Collections.synchronizedList(ArrayList<TimedAsrSample>())
          val asrErr = AtomicReference<Throwable?>(null)

          val tLlm = Thread({
            try {
              llmStartNs.set(SystemClock.elapsedRealtimeNanos())
              val res = ThreeEnginesSupport.runAegonGenerate(loadedLlm, prompt, maxTokens = 160) { seen ->
                if (seen >= 2) llmStarted.countDown()
              }
              llmResRef.set(res)
            } catch (t: Throwable) {
              llmErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "n1_s2_r${round}_llm"))
            } finally {
              llmEndNs.set(SystemClock.elapsedRealtimeNanos())
              llmDone.set(true)
              llmStarted.countDown()
            }
          }, "n1-s2-llm")

          val tAsr = Thread({
            try {
              assertTrue("N1 S2 r$round: timed out waiting for LLM token 2", ThreeEnginesSupport.waitQuietly(llmStarted, 60_000L))
              if (llmDone.get() && llmErr.get() != null) return@Thread
              var idx = 0
              while (!llmDone.get() || idx == 0) {
                val clip = clips[idx % clips.size]
                val sNs = SystemClock.elapsedRealtimeNanos()
                val res = loadedAsr.transcribe(clip.pcm16k, clip.expectedText)
                val eNs = SystemClock.elapsedRealtimeNanos()
                asrSamples.add(TimedAsrSample(clip.id, sNs, eNs, res))
                idx++
                if (llmDone.get()) break
              }
            } catch (t: Throwable) {
              asrErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "n1_s2_r${round}_asr"))
            }
          }, "n1-s2-asr")

          tLlm.start()
          tAsr.start()
          try {
            tLlm.join(180_000L)
            tAsr.join(180_000L)
          } finally {
            llmDone.set(true)
            llmStarted.countDown()
            if (tLlm.isAlive) runCatching { loadedLlm.cancel() }
            if (tAsr.isAlive) runCatching { loadedAsr.cancel() }
            ThreeEnginesSupport.joinWorkerOrMarkHung(tLlm, 90_000L, llmHung)
            ThreeEnginesSupport.joinWorkerOrMarkHung(tAsr, 90_000L, asrHung)
          }
          assertTrue("N1 S2 r$round: LLM thread hung", !llmHung.get())
          assertTrue("N1 S2 r$round: ASR thread hung", !asrHung.get())
          llmErr.get()?.let { throw it }
          asrErr.get()?.let { throw it }

          val llmRes = llmResRef.get() ?: error("N1 S2 r$round: LLM returned null result")
          assertLlmNpu(llmRes, "n1_s2_r${round}_llm", baseline = llmBase)

          val lStart = llmStartNs.get()
          val lEnd = llmEndNs.get()
          val jobsSnap = synchronized(asrSamples) { ArrayList(asrSamples) }
          val jobsArr = JSONArray()
          val totals = ArrayList<Double>()
          var overlapCount = 0
          for ((i, sample) in jobsSnap.withIndex()) {
            assertAsrJob(sample.result, "CPU", "n1_s2_r${round}_asr_$i")
            val overlapped = sample.startNs < lEnd && sample.endNs > lStart
            if (overlapped) overlapCount++
            totals.add(sample.result.totalMs)
            jobsArr.put(
              asrJobToJson(sample.clipId, sample.result)
                .put("overlapped_llm", overlapped)
                .put("start_offset_ms", (sample.startNs - lStart) / 1e6)
                .put("end_offset_ms", (sample.endNs - lStart) / 1e6),
            )
          }
          assertTrue("N1 S2 r$round: expected >= 1 overlapping Nano CPU job", overlapCount >= 1)

          val medAsrMs = median(totals)
          JSONObject()
            .put("round", round)
            .put("llm", llmRes.toJson())
            .put("llm_ttft_delta_ms", llmRes.firstOutputMs - llmBase.firstOutputMs)
            .put("llm_total_delta_ms", llmRes.totalMs - llmBase.totalMs)
            .put("llm_tps_ratio", if (llmBase.tokensPerSec > 0.0) llmRes.tokensPerSec / llmBase.tokensPerSec else 0.0)
            .put("asr_job_count", jobsSnap.size)
            .put("asr_overlapping_count", overlapCount)
            .put("asr_median_total_ms", medAsrMs)
            .put("asr_vs_alone_ratio", if (asrBaseMedianMs > 0.0) medAsrMs / asrBaseMedianMs else 0.0)
            .put("asr_jobs", jobsArr)
        }
        roundObj.put("mem", roundMem)
        roundsArr.put(roundObj)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("asr_load_ms", loadedAsr.initialLoadMs)
        .put("asr_load_mem", asrLoadMem)
        .put("asr_model_memory_bytes", loadedAsr.modelMemoryBytes)
        .put("llm_load_ms", loadedLlm.loadMs)
        .put("llm_load_mem", llmLoadMem)
        .put("llm_model_memory_bytes", loadedLlm.modelMemoryBytes)
        .put("llm_baseline", llmBase.toJson())
        .put("asr_baseline_clips", asrBaseArr)
        .put("asr_baseline_median_ms", asrBaseMedianMs)
        .put("rounds", roundsArr)
      TestHelpers.emitResult("n1_step2_cpu_asr_while_llm_npu", json)
    } finally {
      closeEnginesSafely(null, noTtsHung, asr, asrHung, llm, llmHung)
    }
  }

  // ---------------------------------------------------------------------------
  // Step 3: Nano CPU while TTS speaks on GPU
  // ---------------------------------------------------------------------------

  @Test
  fun testN1Step3CpuAsrWhileTtsGpu() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val clips = loadClips()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()

    var asr: AsrHandle? = null
    var tts: TtsHandle? = null
    val asrHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val noLlmHung = AtomicBoolean(false)
    try {
      val (loadedAsr, asrLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s3-asr-load") {
        AsrHandle.open(ctx, nanoFile, route = EngineRoute.CPU, lowPriority = true)
      }
      asr = loadedAsr
      assertEquals("N1 S3: Nano must load on CPU", "CPU", loadedAsr.route)

      val (loadedTts, ttsLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s3-tts-load") {
        TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
      }
      tts = loadedTts
      assertEquals("N1 S3: TTS must load on GPU", "GPU", loadedTts.route)

      // Baselines: TTS alone on LONG_PARAGRAPH (default AUTO) + Nano CPU alone on clips 0, 1, 2.
      val baseGapTracker = GapTracker(loadedTts.sampleRate)
      baseGapTracker.beginUtterance(SystemClock.elapsedRealtimeNanos() / 1e6)
      val ttsBase = ThreeEnginesSupport.runSirenSpeak(loadedTts, ThreeEnginesSupport.LONG_PARAGRAPH) { count, nowMs ->
        baseGapTracker.onChunk(count, nowMs)
      }
      val ttsBaseGaps = baseGapTracker.snapshot()
      assertTtsSegmentGpu(ttsBase.result, "n1_s3_tts_base")
      assertEquals("N1 S3 base TTS must have 0 gaps", 0, ttsBaseGaps.gapCount)

      val (asrBaseArr, asrBaseMedianMs) = runAsrBaselineClips(loadedAsr, clips, 3, "CPU", "n1_s3_asr_base")
      mem.sample()

      val paragraphs = listOf(
        ThreeEnginesSupport.BOOK_PARAGRAPHS[0],
        ThreeEnginesSupport.BOOK_PARAGRAPHS[1],
      )
      val roundsArr = JSONArray()
      for (round in 1..ROUNDS) {
        val (roundObj, roundMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s3-r$round") {
          val ttsStarted = CountDownLatch(1)
          val ttsDone = AtomicBoolean(false)
          val ttsStartNs = AtomicLong(-1L)
          val ttsEndNs = AtomicLong(-1L)
          val ttsErr = AtomicReference<Throwable?>(null)
          val ttsGapTracker = GapTracker(loadedTts.sampleRate)
          val ttsParagraphsArr = JSONArray()
          var ttsFirstOutputMs = -1.0
          var ttsTotalMs = 0.0

          val asrSamples = Collections.synchronizedList(ArrayList<TimedAsrSample>())
          val asrErr = AtomicReference<Throwable?>(null)

          val tTts = Thread({
            try {
              ttsStartNs.set(SystemClock.elapsedRealtimeNanos())
              for ((pIdx, para) in paragraphs.withIndex()) {
                ttsGapTracker.beginUtterance(SystemClock.elapsedRealtimeNanos() / 1e6)
                val out = ThreeEnginesSupport.runSirenSpeak(loadedTts, para, route = EngineRoute.AUTO) { count, nowMs ->
                  ttsStarted.countDown()
                  ttsGapTracker.onChunk(count, nowMs)
                }
                ttsStarted.countDown()
                val sr = out.result
                assertTtsSegmentGpu(sr, "n1_s3_r${round}_p$pIdx")
                if (pIdx == 0) ttsFirstOutputMs = sr.firstOutputMs
                ttsTotalMs += sr.totalMs
                ttsParagraphsArr.put(sr.toJson().put("paragraph_index", pIdx))
              }
            } catch (t: Throwable) {
              ttsErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "n1_s3_r${round}_tts"))
            } finally {
              ttsEndNs.set(SystemClock.elapsedRealtimeNanos())
              ttsDone.set(true)
              ttsStarted.countDown()
            }
          }, "n1-s3-tts")

          val tAsr = Thread({
            try {
              assertTrue("N1 S3 r$round: timed out waiting for TTS start", ThreeEnginesSupport.waitQuietly(ttsStarted, 60_000L))
              if (ttsDone.get() && ttsErr.get() != null) return@Thread
              var idx = 0
              while (!ttsDone.get() || idx == 0) {
                val clip = clips[idx % clips.size]
                val sNs = SystemClock.elapsedRealtimeNanos()
                val res = loadedAsr.transcribe(clip.pcm16k, clip.expectedText)
                val eNs = SystemClock.elapsedRealtimeNanos()
                asrSamples.add(TimedAsrSample(clip.id, sNs, eNs, res))
                idx++
                if (ttsDone.get()) break
              }
            } catch (t: Throwable) {
              asrErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "n1_s3_r${round}_asr"))
            }
          }, "n1-s3-asr")

          tTts.start()
          tAsr.start()
          try {
            tTts.join(180_000L)
            tAsr.join(180_000L)
          } finally {
            ttsDone.set(true)
            ttsStarted.countDown()
            if (tTts.isAlive) runCatching { loadedTts.cancel() }
            if (tAsr.isAlive) runCatching { loadedAsr.cancel() }
            ThreeEnginesSupport.joinWorkerOrMarkHung(tTts, 90_000L, ttsHung)
            ThreeEnginesSupport.joinWorkerOrMarkHung(tAsr, 90_000L, asrHung)
          }
          assertTrue("N1 S3 r$round: TTS thread hung", !ttsHung.get())
          assertTrue("N1 S3 r$round: ASR thread hung", !asrHung.get())
          ttsErr.get()?.let { throw it }
          asrErr.get()?.let { throw it }

          val gapSnap = ttsGapTracker.snapshot()
          assertEquals("N1 S3 r$round: TTS must have 0 gaps (max=${gapSnap.maxGapMs} ms)", 0, gapSnap.gapCount)

          val tStart = ttsStartNs.get()
          val tEnd = ttsEndNs.get()
          val jobsSnap = synchronized(asrSamples) { ArrayList(asrSamples) }
          val jobsArr = JSONArray()
          val totals = ArrayList<Double>()
          var overlapCount = 0
          for ((i, sample) in jobsSnap.withIndex()) {
            assertAsrJob(sample.result, "CPU", "n1_s3_r${round}_asr_$i")
            val overlapped = sample.startNs < tEnd && sample.endNs > tStart
            if (overlapped) overlapCount++
            totals.add(sample.result.totalMs)
            jobsArr.put(
              asrJobToJson(sample.clipId, sample.result)
                .put("overlapped_tts", overlapped)
                .put("start_offset_ms", (sample.startNs - tStart) / 1e6)
                .put("end_offset_ms", (sample.endNs - tStart) / 1e6),
            )
          }
          assertTrue("N1 S3 r$round: expected >= 1 overlapping Nano CPU job", overlapCount >= 1)

          val medAsrMs = median(totals)
          JSONObject()
            .put("round", round)
            .put("tts_first_output_ms", ttsFirstOutputMs)
            .put("tts_first_output_delta_ms", ttsFirstOutputMs - ttsBase.result.firstOutputMs)
            .put("tts_total_ms", ttsTotalMs)
            .put("tts_wall_ms", (tEnd - tStart) / 1e6)
            .put("tts_gap_count", gapSnap.gapCount)
            .put("tts_max_gap_ms", gapSnap.maxGapMs)
            .put("tts_total_gap_ms", gapSnap.totalGapMs)
            .put("tts_paragraphs", ttsParagraphsArr)
            .put("asr_job_count", jobsSnap.size)
            .put("asr_overlapping_count", overlapCount)
            .put("asr_median_total_ms", medAsrMs)
            .put("asr_vs_alone_ratio", if (asrBaseMedianMs > 0.0) medAsrMs / asrBaseMedianMs else 0.0)
            .put("asr_jobs", jobsArr)
        }
        roundObj.put("mem", roundMem)
        roundsArr.put(roundObj)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("asr_load_ms", loadedAsr.initialLoadMs)
        .put("asr_load_mem", asrLoadMem)
        .put("asr_model_memory_bytes", loadedAsr.modelMemoryBytes)
        .put("tts_load_mem", ttsLoadMem)
        .put("tts_model_memory_bytes", loadedTts.modelMemoryBytes)
        .put("tts_baseline", ttsBase.result.toJson())
        .put("tts_baseline_gap_count", ttsBaseGaps.gapCount)
        .put("tts_baseline_max_gap_ms", ttsBaseGaps.maxGapMs)
        .put("asr_baseline_clips", asrBaseArr)
        .put("asr_baseline_median_ms", asrBaseMedianMs)
        .put("rounds", roundsArr)
      TestHelpers.emitResult("n1_step3_cpu_asr_while_tts_gpu", json)
    } finally {
      closeEnginesSafely(tts, ttsHung, asr, asrHung, null, noLlmHung)
    }
  }

  // ---------------------------------------------------------------------------
  // Step 4: All three concurrent (LLM NPU -> TTS GPU + Nano CPU)
  // ---------------------------------------------------------------------------

  @Test
  fun testN1Step4AllThreeConcurrent() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val clips = loadClips()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var llm: LlmHandle? = null
    var tts: TtsHandle? = null
    var asr: AsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)
    try {
      val (_, allThreeLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s4-all-load") {
        val l = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
        llm = l
        assertEquals("N1 S4: LLM must load on NPU", "NPU", l.route)

        val t = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
        tts = t
        assertEquals("N1 S4: TTS must load on GPU", "GPU", t.route)

        val a = AsrHandle.open(ctx, nanoFile, route = EngineRoute.CPU, lowPriority = true)
        asr = a
        assertEquals("N1 S4: Nano must load on CPU", "CPU", a.route)
      }
      val loadedLlm = llm!!
      val loadedTts = tts!!
      val loadedAsr = asr!!

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = false, expectRoar = false, expectAegon = true, label = "n1_s4")

      // Baselines: LLM alone (128 tokens, greedy) + TTS alone (LONG_PARAGRAPH, default AUTO).
      val llmBase = ThreeEnginesSupport.runAegonGenerate(loadedLlm, prompt, maxTokens = 128)
      assertLlmNpu(llmBase, "n1_s4_llm_base", minTokens = 12)

      val baseGapTracker = GapTracker(loadedTts.sampleRate)
      baseGapTracker.beginUtterance(SystemClock.elapsedRealtimeNanos() / 1e6)
      val ttsBase = ThreeEnginesSupport.runSirenSpeak(loadedTts, ThreeEnginesSupport.LONG_PARAGRAPH) { count, nowMs ->
        baseGapTracker.onChunk(count, nowMs)
      }
      val ttsBaseGaps = baseGapTracker.snapshot()
      assertTtsSegmentGpu(ttsBase.result, "n1_s4_tts_base")
      assertEquals("N1 S4 base TTS must have 0 gaps", 0, ttsBaseGaps.gapCount)
      mem.sample()

      val roundsArr = JSONArray()
      for (round in 1..ROUNDS) {
        val (roundObj, roundMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s4-r$round") {
          val pipelineDone = AtomicBoolean(false)
          val pipelineStartNs = SystemClock.elapsedRealtimeNanos()
          val pipelineEndNs = AtomicLong(-1L)
          val asrSamples = Collections.synchronizedList(ArrayList<TimedAsrSample>())
          val asrErr = AtomicReference<Throwable?>(null)

          val tAsr = Thread({
            try {
              var idx = 0
              while (!pipelineDone.get() || idx == 0) {
                val clip = clips[idx % clips.size]
                val sNs = SystemClock.elapsedRealtimeNanos()
                val res = loadedAsr.transcribe(clip.pcm16k, clip.expectedText)
                val eNs = SystemClock.elapsedRealtimeNanos()
                asrSamples.add(TimedAsrSample(clip.id, sNs, eNs, res))
                idx++
                if (pipelineDone.get()) break
              }
            } catch (t: Throwable) {
              asrErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "n1_s4_r${round}_asr"))
            }
          }, "n1-s4-asr")

          tAsr.start()
          val pipeRes = try {
            runStreamedLlmToTts(
              llm = loadedLlm,
              loadedTts = loadedTts,
              openTtsForReload = null,
              formattedPrompt = prompt,
              maxTokens = 128,
              baseline = llmBase,
              mem = mem,
              llmHung = llmHung,
              ttsHung = ttsHung,
              threadPrefix = "n1-s4-r$round",
            )
          } finally {
            pipelineEndNs.set(SystemClock.elapsedRealtimeNanos())
            pipelineDone.set(true)
            runCatching { tAsr.join(180_000L) }
            if (tAsr.isAlive) {
              runCatching { loadedAsr.cancel() }
              ThreeEnginesSupport.joinWorkerOrMarkHung(tAsr, 90_000L, asrHung)
            }
          }
          assertTrue("N1 S4 r$round: ASR thread hung", !asrHung.get())
          asrErr.get()?.let { throw it }

          val pEnd = pipelineEndNs.get()
          val jobsSnap = synchronized(asrSamples) { ArrayList(asrSamples) }
          assertTrue("N1 S4 r$round: expected >= 1 Nano CPU job", jobsSnap.isNotEmpty())
          val jobsArr = JSONArray()
          val totals = ArrayList<Double>()
          var overlapCount = 0
          for ((i, sample) in jobsSnap.withIndex()) {
            assertAsrJob(sample.result, "CPU", "n1_s4_r${round}_asr_$i")
            val overlapped = sample.startNs < pEnd && sample.endNs > pipelineStartNs
            if (overlapped) overlapCount++
            totals.add(sample.result.totalMs)
            jobsArr.put(
              asrJobToJson(sample.clipId, sample.result)
                .put("overlapped_pipeline", overlapped),
            )
          }
          assertTrue("N1 S4 r$round: expected >= 1 overlapping Nano CPU job", overlapCount >= 1)

          val firstSoundFromStartMs = (pipeRes.firstSoundNs - pipelineStartNs) / 1e6
          JSONObject()
            .put("round", round)
            .put("llm", pipeRes.llmResult.toJson())
            .put("llm_ttft_delta_ms", pipeRes.llmResult.firstOutputMs - llmBase.firstOutputMs)
            .put("llm_tps_ratio", if (llmBase.tokensPerSec > 0.0) pipeRes.llmResult.tokensPerSec / llmBase.tokensPerSec else 0.0)
            .put("tts_first_sound_ms", firstSoundFromStartMs)
            .put("tts_first_sound_vs_base_ms", firstSoundFromStartMs - ttsBase.result.firstOutputMs)
            .put("tts_gap_count", pipeRes.gapSummary.gapCount)
            .put("tts_max_gap_ms", pipeRes.gapSummary.maxGapMs)
            .put("tts_total_gap_ms", pipeRes.gapSummary.totalGapMs)
            .put("tts_sentence_count", pipeRes.sentenceCount)
            .put("tts_false_splits", pipeRes.falseSplits)
            .put("tts_segments", pipeRes.ttsSegments)
            .put("asr_job_count", jobsSnap.size)
            .put("asr_overlapping_count", overlapCount)
            .put("asr_median_total_ms", median(totals))
            .put("asr_jobs", jobsArr)
        }
        roundObj.put("mem", roundMem)
        roundsArr.put(roundObj)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("all_three_load_mem", allThreeLoadMem)
        .put("llm_load_ms", loadedLlm.loadMs)
        .put("llm_model_memory_bytes", loadedLlm.modelMemoryBytes)
        .put("tts_model_memory_bytes", loadedTts.modelMemoryBytes)
        .put("asr_load_ms", loadedAsr.initialLoadMs)
        .put("asr_model_memory_bytes", loadedAsr.modelMemoryBytes)
        .put("llm_baseline", llmBase.toJson())
        .put("tts_baseline", ttsBase.result.toJson())
        .put("tts_baseline_gap_count", ttsBaseGaps.gapCount)
        .put("tts_baseline_max_gap_ms", ttsBaseGaps.maxGapMs)
        .put("rounds", roundsArr)
      TestHelpers.emitResult("n1_step4_all_three_concurrent", json)
    } finally {
      closeEnginesSafely(tts, ttsHung, asr, asrHung, llm, llmHung)
    }
  }

  // ---------------------------------------------------------------------------
  // Step 5: Voice question — Part A (all kept loaded) vs Part B (M2 reload flow)
  // ---------------------------------------------------------------------------

  @Test
  fun testN1Step5VoiceQuestionAllKeptLoaded() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val turboFile = loadSingleModelArg("turbo_model", "turbo_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val allClips = loadClips()
    val clipById = allClips.associateBy { it.id }
    val stepClips = STEP5_CLIP_IDS.map { id ->
      clipById[id] ?: error("Missing step5 clip: $id")
    }
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    var llm: LlmHandle? = null
    var tts: TtsHandle? = null
    var asr: AsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)
    try {
      // --- Part A: All three kept loaded (LLM NPU + TTS GPU + Nano CPU) ---
      val (_, allThreeLoadedMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s5a-all-load") {
        val l = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
        llm = l
        assertEquals("N1 S5A: LLM must load on NPU", "NPU", l.route)

        val t = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
        tts = t
        assertEquals("N1 S5A: TTS must load on GPU", "GPU", t.route)

        val a = AsrHandle.open(ctx, nanoFile, route = EngineRoute.CPU, lowPriority = true)
        asr = a
        assertEquals("N1 S5A: Nano must load on CPU", "CPU", a.route)
      }
      val loadedLlm = llm!!
      val loadedTtsA = tts!!
      val loadedNano = asr!!

      val nanoModelMemoryBytes = loadedNano.modelMemoryBytes
      val ttsModelMemoryBytes = loadedTtsA.modelMemoryBytes
      val llmModelMemoryBytes = loadedLlm.modelMemoryBytes
      val nanoLoadMs = loadedNano.initialLoadMs

      // Warm TTS GPU once with SHORT_SENTENCE.
      val warmOut = ThreeEnginesSupport.runSirenSpeak(loadedTtsA, ThreeEnginesSupport.SHORT_SENTENCE, route = EngineRoute.AUTO)
      assertTtsSegmentGpu(warmOut.result, "n1_s5a_warm_tts")

      val llmBase = ThreeEnginesSupport.runAegonGenerate(loadedLlm, prompt, maxTokens = 96)
      assertLlmNpu(llmBase, "n1_s5a_llm_base")
      mem.sample()

      val partARounds = JSONArray()
      val partAEoqToSound = ArrayList<Double>()
      for ((idx, clip) in stepClips.withIndex()) {
        val round = idx + 1
        val (roundObj, roundMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s5a-r$round") {
          val tQuestionEndNs = SystemClock.elapsedRealtimeNanos()
          val asrRes = loadedNano.transcribe(clip.pcm16k, clip.expectedText)
          assertAsrJob(asrRes, "CPU", "n1_s5a_r${round}_${clip.id}")
          val asrEndNs = SystemClock.elapsedRealtimeNanos()

          val pipeRes = runStreamedLlmToTts(
            llm = loadedLlm,
            loadedTts = loadedTtsA,
            openTtsForReload = null,
            formattedPrompt = prompt,
            maxTokens = 96,
            baseline = llmBase,
            mem = mem,
            llmHung = llmHung,
            ttsHung = ttsHung,
            threadPrefix = "n1-s5a-r$round",
          )
          val eoQToSoundMs = (pipeRes.firstSoundNs - tQuestionEndNs) / 1e6
          val soundFromLlmStartMs = (pipeRes.firstSoundNs - pipeRes.llmStartNs) / 1e6
          partAEoqToSound.add(eoQToSoundMs)

          JSONObject()
            .put("round", round)
            .put("clip_id", clip.id)
            .put("asr_ms", (asrEndNs - tQuestionEndNs) / 1e6)
            .put("asr", asrJobToJson(clip.id, asrRes))
            .put("llm", pipeRes.llmResult.toJson())
            .put("llm_first_token_ms", pipeRes.llmResult.firstOutputMs)
            .put("time_to_first_sound_from_llm_start_ms", soundFromLlmStartMs)
            .put("end_of_question_to_siren_first_sound_ms", eoQToSoundMs)
            .put("tts_gap_count", pipeRes.gapSummary.gapCount)
            .put("tts_max_gap_ms", pipeRes.gapSummary.maxGapMs)
            .put("tts_sentence_count", pipeRes.sentenceCount)
            .put("tts_false_splits", pipeRes.falseSplits)
            .put("tts_segments", pipeRes.ttsSegments)
        }
        roundObj.put("mem", roundMem)
        partARounds.put(roundObj)
      }

      // Close Nano and TTS before Part B (keep LLM open).
      loadedNano.close()
      asr = null
      loadedTtsA.close()
      tts = null
      Thread.sleep(SETTLE_MS)

      // --- Part B: M2 reload flow (TTS closed -> Turbo NPU -> LLM NPU || TTS GPU reload -> speak -> close) ---
      val (loadedTurbo, turboLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s5b-turbo-load") {
        AsrHandle.open(ctx, turboFile, route = EngineRoute.AUTO, lowPriority = true)
      }
      asr = loadedTurbo
      assertEquals("N1 S5B: Turbo must load on NPU", "NPU", loadedTurbo.route)
      val turboModelMemoryBytes = loadedTurbo.modelMemoryBytes
      val turboLoadMs = loadedTurbo.initialLoadMs

      val partBRounds = JSONArray()
      val partBEoqToSound = ArrayList<Double>()
      val (_, partBPeakMem) = ThreeEnginesSupport.measureCopyMemory(mem, "n1-s5b-rounds") {
        for ((idx, clip) in stepClips.withIndex()) {
          val round = idx + 1
          val tQuestionEndNs = SystemClock.elapsedRealtimeNanos()
          val asrRes = loadedTurbo.transcribe(clip.pcm16k, clip.expectedText)
          assertAsrJob(asrRes, "NPU", "n1_s5b_r${round}_${clip.id}")
          val asrEndNs = SystemClock.elapsedRealtimeNanos()

          val pipeRes = runStreamedLlmToTts(
            llm = loadedLlm,
            loadedTts = null,
            openTtsForReload = {
              TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
            },
            formattedPrompt = prompt,
            maxTokens = 96,
            baseline = llmBase,
            mem = mem,
            llmHung = llmHung,
            ttsHung = ttsHung,
            threadPrefix = "n1-s5b-r$round",
            closeTtsOnExit = true,
          )
          val eoQToSoundMs = (pipeRes.firstSoundNs - tQuestionEndNs) / 1e6
          val soundFromLlmStartMs = (pipeRes.firstSoundNs - pipeRes.llmStartNs) / 1e6
          partBEoqToSound.add(eoQToSoundMs)

          partBRounds.put(
            JSONObject()
              .put("round", round)
              .put("clip_id", clip.id)
              .put("asr_ms", (asrEndNs - tQuestionEndNs) / 1e6)
              .put("asr", asrJobToJson(clip.id, asrRes))
              .put("tts_gpu_reload_ms", pipeRes.ttsReloadMs)
              .put("llm_alive_at_tts_reload_start", pipeRes.llmAliveAtTtsReloadStart)
              .put("llm", pipeRes.llmResult.toJson())
              .put("llm_first_token_ms", pipeRes.llmResult.firstOutputMs)
              .put("time_to_first_sound_from_llm_start_ms", soundFromLlmStartMs)
              .put("end_of_question_to_siren_first_sound_ms", eoQToSoundMs)
              .put("tts_gap_count", pipeRes.gapSummary.gapCount)
              .put("tts_max_gap_ms", pipeRes.gapSummary.maxGapMs)
              .put("tts_sentence_count", pipeRes.sentenceCount)
              .put("tts_false_splits", pipeRes.falseSplits)
              .put("tts_segments", pipeRes.ttsSegments),
          )
        }
      }

      val partAMedian = median(partAEoqToSound)
      val partBMedian = median(partBEoqToSound)
      val savedMs = partBMedian - partAMedian

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("clip_ids", JSONArray().apply { STEP5_CLIP_IDS.forEach { put(it) } })
        .put("all_three_loaded_mem", allThreeLoadedMem)
        .put("llm_model_memory_bytes", llmModelMemoryBytes)
        .put("tts_model_memory_bytes", ttsModelMemoryBytes)
        .put("nano_model_memory_bytes", nanoModelMemoryBytes)
        .put("nano_load_ms", nanoLoadMs)
        .put("turbo_model_memory_bytes", turboModelMemoryBytes)
        .put("turbo_load_ms", turboLoadMs)
        .put("turbo_load_mem", turboLoadMem)
        .put("warm_tts", warmOut.result.toJson())
        .put("llm_baseline", llmBase.toJson())
        .put("all_kept_loaded_rounds", partARounds)
        .put("all_kept_loaded_median_end_of_question_to_first_sound_ms", partAMedian)
        .put("m2_reload_flow_rounds", partBRounds)
        .put("m2_peak_mem", partBPeakMem)
        .put("m2_reload_flow_median_end_of_question_to_first_sound_ms", partBMedian)
        .put("end_of_question_to_first_sound_saved_ms", savedMs)
      TestHelpers.emitResult("n1_step5_voice_question_all_loaded", json)
    } finally {
      closeEnginesSafely(tts, ttsHung, asr, asrHung, llm, llmHung)
    }
  }

  // ---------------------------------------------------------------------------
  // Diagnosis: Turbo pushed off NPU while TTS or LLM holds NPU
  // ---------------------------------------------------------------------------

  private fun deviceSnapshotToJson(snap: ThreeEnginesSupport.DeviceSnapshot): JSONObject =
    JSONObject()
      .put("battery_pct", snap.batteryPct)
      .put("battery_temp_c", snap.batteryTempC)
      .put("skin_temp_c", snap.skinTempC)
      .put("thermal_status", snap.thermalStatus)

  private fun sanitizeErrorTag(t: Throwable): String = when (t) {
    is TtsEngineException -> t.statusName
    is AsrEngineException -> t.code
    is LlmEngineException -> t.statusName
    else -> t.javaClass.simpleName
  }

  private fun loadSingleClip(spec: ClipSpec): LoadedClip {
    val rawDir = TestHelpers.args().getString("clips_dir")?.trim()?.trimEnd('/').orEmpty()
    assertTrue("Missing -e clips_dir argument", rawDir.isNotEmpty())
    val fullPath = "$rawDir/${spec.fileName}"
    val (file, _) = TestHelpers.ensureReadableSingleFile(fullPath)
    assertTrue("Clip missing: ${spec.fileName}", file.isFile)
    val pcm = ThreeEnginesSupport.readWavTo16kFloat(file)
    assertTrue("Clip PCM must be non-empty: ${spec.fileName}", pcm.isNotEmpty())
    return LoadedClip(
      id = spec.id,
      fileName = spec.fileName,
      expectedText = spec.expectedText,
      pcm16k = pcm,
    )
  }

  private fun isPriorityDiagThread(thread: Thread, frames: Array<StackTraceElement>): Boolean {
    val name = thread.name.lowercase()
    if (
      name.contains("n1-diag-") ||
      name.contains("binder") ||
      name.contains("instr") ||
      name.contains("main") ||
      name.contains("siren") ||
      name.contains("test") ||
      name.contains("asr") ||
      name.contains("llm") ||
      name.contains("tts") ||
      name.contains("npu") ||
      name.contains("htp") ||
      name.contains("cdsp") ||
      name.contains("dsp") ||
      name.contains("hexagon") ||
      name.contains("fastrpc") ||
      name.contains("whisper") ||
      name.contains("vulkan") ||
      name.contains("gpu")
    ) {
      return true
    }
    if (thread.state == Thread.State.RUNNABLE || thread.state == Thread.State.BLOCKED) {
      return true
    }
    for (f in frames) {
      val cls = f.className.lowercase()
      if (
        cls.contains("siren") ||
        cls.contains("testapp") ||
        cls.contains("npu") ||
        cls.contains("htp") ||
        cls.contains("cdsp") ||
        cls.contains("dsp") ||
        cls.contains("hexagon") ||
        cls.contains("fastrpc") ||
        cls.contains("whisper") ||
        cls.contains("vulkan")
      ) {
        return true
      }
    }
    return false
  }

  private fun formatDiagThreadJson(thread: Thread, frames: Array<StackTraceElement>): JSONObject {
    val frameArr = JSONArray()
    val limit = minOf(frames.size, 24)
    for (i in 0 until limit) {
      val f = frames[i]
      val raw = "${f.className}.${f.methodName}(${f.fileName ?: "?"}:${f.lineNumber})"
      frameArr.put(if (raw.length > 200) raw.substring(0, 200) else raw)
    }
    return JSONObject()
      .put("name", thread.name)
      .put("id", thread.id)
      .put("state", thread.state.name)
      .put("priority", thread.priority)
      .put("frame_count", frames.size)
      .put("frames", frameArr)
  }

  private fun emitDiagStacks(
    emitLock: Any,
    runTag: String,
    holderKind: String,
    clipMs: Long,
    runStartNs: Long,
    sampleMem: () -> Pair<Long, Long>,
    trigger: String,
  ) {
    val snapshot = runCatching { Thread.getAllStackTraces() }.getOrElse { emptyMap() }
    val entries = snapshot.entries.sortedWith(
      compareByDescending<Map.Entry<Thread, Array<StackTraceElement>>> { isPriorityDiagThread(it.key, it.value) }
        .thenBy { it.key.name }
        .thenBy { it.key.id },
    )
    val totalThreads = entries.size
    val maxThreads = minOf(totalThreads, 256)
    val batches = ArrayList<JSONArray>()
    var currentBatch = JSONArray()
    var currentChars = 0
    for (i in 0 until maxThreads) {
      val entry = entries[i]
      val tObj = formatDiagThreadJson(entry.key, entry.value)
      val tLen = tObj.toString().length
      if (currentBatch.length() > 0 && (currentBatch.length() >= 12 || currentChars + tLen > 36_000)) {
        batches.add(currentBatch)
        currentBatch = JSONArray()
        currentChars = 0
      }
      currentBatch.put(tObj)
      currentChars += tLen
    }
    if (currentBatch.length() > 0 || batches.isEmpty()) {
      batches.add(currentBatch)
    }

    val (hwmKb, rssKb) = sampleMem()
    val elapsedMs = (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6
    val progressObj = JSONObject()
      .put("run_tag", runTag)
      .put("holder", holderKind)
      .put("clip_ms", clipMs)
      .put("stage", "stack_dump_triggered")
      .put("elapsed_ms", elapsedMs)
      .put("rss_kb", rssKb)
      .put("hwm_kb", hwmKb)
      .put("trigger", trigger)
      .put("total_threads", totalThreads)
      .put("emitted_threads", maxThreads)
      .put("batch_count", batches.size)
    synchronized(emitLock) {
      TestHelpers.emitMarker("SIREN_DIAG_PROGRESS", progressObj)
      for ((idx, batch) in batches.withIndex()) {
        val stackObj = JSONObject()
          .put("run_tag", runTag)
          .put("holder", holderKind)
          .put("clip_ms", clipMs)
          .put("elapsed_ms", elapsedMs)
          .put("trigger", trigger)
          .put("batch_index", idx)
          .put("batch_count", batches.size)
          .put("total_threads", totalThreads)
          .put("threads", batch)
        TestHelpers.emitMarker("SIREN_DIAG_STACKS", stackObj)
      }
    }
  }

  private fun runTurboOffNpuDiagnosis(
    holderKind: String,
    useLongClip: Boolean,
    resultTag: String,
  ) {
    val args = TestHelpers.args()
    val timeoutSecs = (args.getString("diag_timeout_secs")?.trim()?.toLongOrNull() ?: 300L).coerceAtLeast(1L)
    val stackDumpSecs = (args.getString("diag_stack_dump_secs")?.trim()?.toLongOrNull() ?: 120L).coerceAtLeast(1L)
    val heartbeatSecs = (args.getString("diag_heartbeat_secs")?.trim()?.toLongOrNull() ?: 15L).coerceAtLeast(1L)

    val turboFile = loadSingleModelArg("turbo_model", "turbo_model_sha256")
    val clipSpec = CLIP_SPECS[0]
    val clip0 = loadSingleClip(clipSpec)
    val pcm = if (useLongClip) {
      ThreeEnginesSupport.repeatToMinSeconds(clip0.pcm16k, 40.0)
    } else {
      clip0.pcm16k
    }
    val clipMs = (pcm.size * 1000.0 / PcmResampler.TARGET_RATE_HZ).toLong()

    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val peakRssKb = AtomicLong(mem.startRssKb)
    val peakHwmKb = AtomicLong(mem.startHwmKb)
    val runStartNs = SystemClock.elapsedRealtimeNanos()
    val emitLock = Any()

    fun sampleMem(): Pair<Long, Long> {
      val (hwm, rss) = mem.sample()
      if (hwm > 0L) peakHwmKb.accumulateAndGet(hwm, ::maxOf)
      if (rss > 0L) peakRssKb.accumulateAndGet(rss, ::maxOf)
      return hwm to rss
    }

    fun emitProgress(stage: String, extra: JSONObject? = null) {
      val (hwmKb, rssKb) = sampleMem()
      val obj = JSONObject()
        .put("run_tag", resultTag)
        .put("holder", holderKind)
        .put("clip_ms", clipMs)
        .put("stage", stage)
        .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6)
        .put("rss_kb", rssKb)
        .put("hwm_kb", hwmKb)
      if (extra != null) {
        val keys = extra.keys()
        while (keys.hasNext()) {
          val k = keys.next()
          obj.put(k, extra.get(k))
        }
      }
      synchronized(emitLock) {
        TestHelpers.emitMarker("SIREN_DIAG_PROGRESS", obj)
      }
    }

    val asrEvents = Collections.synchronizedList(ArrayList<JSONObject>())
    val holderEvents = Collections.synchronizedList(ArrayList<JSONObject>())
    val dumpedStacks = AtomicBoolean(false)
    val dumpedStacksAtThreshold = AtomicBoolean(false)
    var tts: TtsHandle? = null
    var llm: LlmHandle? = null
    var asr: AsrHandle? = null
    val ttsHung = AtomicBoolean(false)
    val llmHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)

    var holderLoadMs = -1L
    var holderLoadedRoute = ""
    var asrLoadMs = -1L
    var asrLoadedRoute = ""
    var timedOut = false
    val holderResultRef = AtomicReference<JSONObject?>(null)
    val asrResultRef = AtomicReference<JSONObject?>(null)
    val holderDone = AtomicBoolean(false)
    val holderErrorRef = AtomicReference<String?>(null)
    var holderAliveAtEnd = false
    var asrAliveAtEnd = false

    emitProgress(
      "run_start",
      JSONObject()
        .put("use_long_clip", useLongClip)
        .put("timeout_secs", timeoutSecs)
        .put("stack_dump_secs", stackDumpSecs)
        .put("heartbeat_secs", heartbeatSecs)
        .put("device", deviceSnapshotToJson(devStart)),
    )

    try {
      // Load holder engine on AUTO (must land on NPU).
      emitProgress("holder_loading")
      val holderLoadStartNs = SystemClock.elapsedRealtimeNanos()
      when (holderKind) {
        "tts" -> {
          val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
          val loadedTts = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.AUTO, lowPriority = true)
          tts = loadedTts
          holderLoadMs = ((SystemClock.elapsedRealtimeNanos() - holderLoadStartNs) / 1e6).toLong().coerceAtLeast(0L)
          holderLoadedRoute = loadedTts.route
          loadedTts.setHardwareListener { ev ->
            runCatching {
              val evObj = ev.toJson()
                .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6)
              holderEvents.add(evObj)
              emitProgress("holder_hw_event", evObj)
            }
          }
          emitProgress(
            "holder_loaded",
            JSONObject()
              .put("holder_route", holderLoadedRoute)
              .put("holder_load_ms", holderLoadMs),
          )
          assertEquals("$resultTag: TTS holder must load on NPU (got $holderLoadedRoute)", "NPU", holderLoadedRoute)
          // Warm TTS once with a short sentence so graphs/sessions are ready before racing Turbo.
          val warmOut = ThreeEnginesSupport.runSirenSpeak(loadedTts, ThreeEnginesSupport.SHORT_SENTENCE, route = EngineRoute.AUTO)
          assertSirenNpuOrOk(warmOut.result, "${resultTag}_warm_tts")
        }

        "llm" -> {
          val llmArgs = ThreeEnginesSupport.loadLlmArgs()
          val loadedLlm = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
          llm = loadedLlm
          holderLoadMs = ((SystemClock.elapsedRealtimeNanos() - holderLoadStartNs) / 1e6).toLong().coerceAtLeast(0L)
          holderLoadedRoute = loadedLlm.route
          loadedLlm.setHardwareListener { ev ->
            runCatching {
              val evObj = ev.toJson()
                .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6)
              holderEvents.add(evObj)
              emitProgress("holder_hw_event", evObj)
            }
          }
          emitProgress(
            "holder_loaded",
            JSONObject()
              .put("holder_route", holderLoadedRoute)
              .put("holder_load_ms", holderLoadMs),
          )
          assertEquals("$resultTag: LLM holder must load on NPU (got $holderLoadedRoute)", "NPU", holderLoadedRoute)
        }

        else -> error("Unsupported holderKind: $holderKind")
      }

      // Load Turbo ASR on AUTO, lowPriority = true, npuWaitMs = 250 (must land on NPU).
      emitProgress("asr_loading")
      val asrLoadStartNs = SystemClock.elapsedRealtimeNanos()
      val loadedAsr = AsrHandle.open(ctx, turboFile, route = EngineRoute.AUTO, lowPriority = true, npuWaitMs = 250)
      asr = loadedAsr
      asrLoadMs = ((SystemClock.elapsedRealtimeNanos() - asrLoadStartNs) / 1e6).toLong().coerceAtLeast(0L)
      asrLoadedRoute = loadedAsr.route
      loadedAsr.setHardwareListener { ev ->
        runCatching {
          val evObj = ev.toJson()
            .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6)
          asrEvents.add(evObj)
          emitProgress("asr_hw_event", evObj)
        }
      }
      emitProgress(
        "asr_loaded",
        JSONObject()
          .put("asr_route", asrLoadedRoute)
          .put("asr_load_ms", asrLoadMs),
      )
      assertEquals("$resultTag: ASR must load on NPU (got $asrLoadedRoute)", "NPU", asrLoadedRoute)

      val holderStarted = CountDownLatch(1)
      val holderHoldingEmitted = AtomicBoolean(false)
      val holderAbort = AtomicBoolean(false)
      val prompt = if (holderKind == "llm") ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL) else ""
      val ttsParagraphs = if (useLongClip) 2 else 1

      val holderThread = Thread({
        val hStartNs = SystemClock.elapsedRealtimeNanos()
        var hRoute = ""
        var hFellBack = false
        var hFallbackReason: String? = null
        var hWaitMs = -1.0
        var hFirstOutputMs = -1.0
        var hTotalMs = -1.0
        var hError: String? = null
        val hExtra = JSONObject()
        try {
          emitProgress("holder_starting")
          when (holderKind) {
            "tts" -> {
              val activeTts = tts!!
              var totalSamples = 0L
              var totalChunks = 0
              var sumMs = 0.0
              var segsDone = 0
              val segArr = JSONArray()
              holderStarted.countDown()
              for (p in 0 until ttsParagraphs) {
                if (holderAbort.get()) break
                val out = ThreeEnginesSupport.runSirenSpeak(
                  activeTts,
                  ThreeEnginesSupport.LONG_PARAGRAPH,
                  route = EngineRoute.AUTO,
                  preserveCancelStatus = true,
                ) { _, _ ->
                  if (holderHoldingEmitted.compareAndSet(false, true)) {
                    emitProgress("holder_holding_npu", JSONObject().put("trigger", "first_chunk"))
                  }
                }
                val sr = out.result
                hRoute = sr.route
                hFellBack = hFellBack || sr.fellBack
                if (sr.fallbackReason != null && hFallbackReason == null) hFallbackReason = sr.fallbackReason
                if (p == 0) {
                  hWaitMs = sr.hardwareWaitMs
                  hFirstOutputMs = sr.firstOutputMs
                }
                sumMs += sr.totalMs
                totalSamples += sr.samples
                totalChunks += sr.chunkCount
                segsDone++
                segArr.put(sr.toJson().put("segment_index", p))
              }
              hTotalMs = sumMs
              hExtra
                .put("segments_done", segsDone)
                .put("segments_requested", ttsParagraphs)
                .put("samples", totalSamples)
                .put("chunks", totalChunks)
                .put("segments", segArr)
            }

            "llm" -> {
              val activeLlm = llm!!
              val res = ThreeEnginesSupport.runAegonGenerate(
                activeLlm,
                prompt,
                maxTokens = 160,
                resetFirst = true,
                allowError = true,
              ) { seen ->
                if (seen >= 2 && holderHoldingEmitted.compareAndSet(false, true)) {
                  emitProgress("holder_holding_npu", JSONObject().put("trigger", "token_2"))
                  holderStarted.countDown()
                }
              }
              hRoute = res.route
              hFellBack = res.fellBack
              hFallbackReason = res.fallbackReason
              hWaitMs = res.hardwareWaitMs
              hFirstOutputMs = res.firstOutputMs
              hTotalMs = res.totalMs
              hError = res.errorStatus
              hExtra
                .put("tokens", res.tokens)
                .put("tokens_per_sec", res.tokensPerSec)
                .put("prefill_tokens", res.prefillTokens)
                .put("prefill_ms", res.prefillMs)
                .put("decode_tokens", res.decodeTokens)
                .put("decode_ms", res.decodeMs)
                .put("stopped_early", res.stoppedEarly)
                .put("text_sha256", res.textSha256)
                .put("text_len", res.textLen)
            }
          }
        } catch (t: Throwable) {
          hError = sanitizeErrorTag(t)
          hTotalMs = (SystemClock.elapsedRealtimeNanos() - hStartNs) / 1e6
        } finally {
          if (hTotalMs < 0.0) {
            hTotalMs = (SystemClock.elapsedRealtimeNanos() - hStartNs) / 1e6
          }
          holderErrorRef.set(hError)
          holderDone.set(true)
          holderStarted.countDown()
          val hObj = JSONObject()
            .put("holder", holderKind)
            .put("route", hRoute)
            .put("fell_back", hFellBack)
            .put("fallback_reason", hFallbackReason ?: JSONObject.NULL)
            .put("hardware_wait_ms", hWaitMs)
            .put("first_output_ms", hFirstOutputMs)
            .put("total_ms", hTotalMs)
            .put("error", hError ?: JSONObject.NULL)
          val extraKeys = hExtra.keys()
          while (extraKeys.hasNext()) {
            val k = extraKeys.next()
            hObj.put(k, hExtra.get(k))
          }
          holderResultRef.set(hObj)
          emitProgress(
            "holder_finished",
            JSONObject()
              .put("holder_route", hRoute)
              .put("holder_total_ms", hTotalMs)
              .put("holder_error", hError ?: JSONObject.NULL),
          )
        }
      }, "n1-diag-holder")

      val asrThread = Thread({
        var resObj: JSONObject? = null
        var aError: String? = null
        var aRoute = ""
        var aFellBack = false
        var aFallbackReason = ""
        var aTotalMs = -1.0
        var aMelMs = -1.0
        var aEncodeMs = -1.0
        var aDecodeMs = -1.0
        var aWordHits = 0
        var aWordTotal = 0
        var aHeardWordCount = 0
        try {
          if (!ThreeEnginesSupport.waitQuietly(holderStarted, 60_000L)) {
            aError = "holder_start_timeout"
            return@Thread
          }
          if (holderDone.get() && holderErrorRef.get() != null) {
            aError = "holder_failed_before_asr"
            return@Thread
          }
          if (holderKind == "tts") {
            Thread.sleep(120L)
            if (holderHoldingEmitted.compareAndSet(false, true)) {
              emitProgress("holder_holding_npu", JSONObject().put("trigger", "delay_120ms"))
            }
          }
          emitProgress("asr_starting")
          val r = loadedAsr.transcribe(pcm, clipSpec.expectedText, allowError = true)
          aRoute = r.route
          aFellBack = r.fellBack
          aFallbackReason = r.fallbackReason
          aTotalMs = r.totalMs
          aMelMs = r.melMs
          aEncodeMs = r.encodeMs
          aDecodeMs = r.decodeMs
          aWordHits = r.wordHits
          aWordTotal = r.wordTotal
          aHeardWordCount = r.heardWordCount
          aError = r.errorCode
          resObj = asrJobToJson(clipSpec.id, r)
            .put("error", r.errorCode ?: JSONObject.NULL)
        } catch (t: Throwable) {
          aError = sanitizeErrorTag(t)
        } finally {
          if (resObj == null) {
            resObj = JSONObject()
              .put("clip_id", clipSpec.id)
              .put("audio_ms", clipMs)
              .put("route", aRoute)
              .put("fell_back", aFellBack)
              .put("fallback_reason", aFallbackReason)
              .put("total_ms", aTotalMs)
              .put("mel_ms", aMelMs)
              .put("encode_ms", aEncodeMs)
              .put("decode_ms", aDecodeMs)
              .put("word_hits", aWordHits)
              .put("word_total", aWordTotal)
              .put("heard_word_count", aHeardWordCount)
              .put("error", aError ?: JSONObject.NULL)
          }
          asrResultRef.set(resObj)
          emitProgress(
            "asr_finished",
            JSONObject()
              .put("asr_route", aRoute)
              .put("asr_fell_back", aFellBack)
              .put("asr_fallback_reason", aFallbackReason)
              .put("asr_total_ms", aTotalMs)
              .put("asr_mel_ms", aMelMs)
              .put("asr_encode_ms", aEncodeMs)
              .put("asr_decode_ms", aDecodeMs)
              .put("asr_word_hits", aWordHits)
              .put("asr_word_total", aWordTotal)
              .put("asr_heard_word_count", aHeardWordCount)
              .put("asr_error", aError ?: JSONObject.NULL),
          )
        }
      }, "n1-diag-asr")

      holderThread.start()
      asrThread.start()

      val loopStartNs = SystemClock.elapsedRealtimeNanos()
      val timeoutMs = timeoutSecs * 1000L
      val stackDumpMs = stackDumpSecs * 1000L
      val heartbeatMs = heartbeatSecs * 1000L
      var nextHeartbeatMs = heartbeatMs

      while (holderThread.isAlive || asrThread.isAlive) {
        val loopElapsedMs = ((SystemClock.elapsedRealtimeNanos() - loopStartNs) / 1e6).toLong()
        if (loopElapsedMs >= stackDumpMs && dumpedStacks.compareAndSet(false, true)) {
          dumpedStacksAtThreshold.set(true)
          emitDiagStacks(
            emitLock = emitLock,
            runTag = resultTag,
            holderKind = holderKind,
            clipMs = clipMs,
            runStartNs = runStartNs,
            sampleMem = ::sampleMem,
            trigger = "stack_dump_${stackDumpSecs}s",
          )
        }
        if (loopElapsedMs >= timeoutMs) {
          timedOut = true
          holderAbort.set(true)
          emitProgress(
            "timeout_300s",
            JSONObject()
              .put("timeout_secs", timeoutSecs)
              .put("holder_alive", holderThread.isAlive)
              .put("asr_alive", asrThread.isAlive),
          )
          if (dumpedStacks.compareAndSet(false, true)) {
            emitDiagStacks(
              emitLock = emitLock,
              runTag = resultTag,
              holderKind = holderKind,
              clipMs = clipMs,
              runStartNs = runStartNs,
              sampleMem = ::sampleMem,
              trigger = "timeout",
            )
          }
          if (asrThread.isAlive) runCatching { loadedAsr.cancel() }
          if (holderThread.isAlive) {
            runCatching { tts?.cancel() }
            runCatching { llm?.cancel() }
          }
          val exitDeadlineMs = SystemClock.elapsedRealtime() + 10_000L
          while (holderThread.isAlive || asrThread.isAlive) {
            val rem = exitDeadlineMs - SystemClock.elapsedRealtime()
            if (rem <= 0L) break
            if (holderThread.isAlive) runCatching { holderThread.join(minOf(rem, 250L)) }
            val rem2 = exitDeadlineMs - SystemClock.elapsedRealtime()
            if (rem2 <= 0L) break
            if (asrThread.isAlive) runCatching { asrThread.join(minOf(rem2, 250L)) }
          }
          if (holderThread.isAlive) {
            if (holderKind == "tts") ttsHung.set(true) else llmHung.set(true)
          }
          if (asrThread.isAlive) {
            asrHung.set(true)
          }
          break
        }
        if (loopElapsedMs >= nextHeartbeatMs) {
          val devNow = ThreeEnginesSupport.readDeviceSnapshot()
          emitProgress(
            "heartbeat",
            JSONObject()
              .put("elapsed_s", loopElapsedMs / 1000L)
              .put("holder_alive", holderThread.isAlive)
              .put("asr_alive", asrThread.isAlive)
              .put("asr_events_count", synchronized(asrEvents) { asrEvents.size })
              .put("holder_events_count", synchronized(holderEvents) { holderEvents.size })
              .put("thermal_status", devNow.thermalStatus)
              .put("skin_temp_c", devNow.skinTempC),
          )
          nextHeartbeatMs = ((loopElapsedMs / heartbeatMs) + 1L) * heartbeatMs
        }
        sampleMem()
        try {
          Thread.sleep(500L)
        } catch (_: InterruptedException) {
          break
        }
      }

      holderAliveAtEnd = holderThread.isAlive
      asrAliveAtEnd = asrThread.isAlive

      val devEnd = ThreeEnginesSupport.readDeviceSnapshot()
      sampleMem()
      mem.finish()
      val asrEventsArr = JSONArray()
      synchronized(asrEvents) { for (ev in asrEvents) asrEventsArr.put(ev) }
      val holderEventsArr = JSONArray()
      synchronized(holderEvents) { for (ev in holderEvents) holderEventsArr.put(ev) }
      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()

      val json = JSONObject()
        .put("run_tag", resultTag)
        .put("holder", holderKind)
        .put("use_long_clip", useLongClip)
        .put("clip_id", clipSpec.id)
        .put("clip_ms", clipMs)
        .put("timed_out", timedOut)
        .put("timeout_secs", timeoutSecs)
        .put("stack_dump_secs", stackDumpSecs)
        .put("heartbeat_secs", heartbeatSecs)
        .put("dumped_stacks_at_120s", dumpedStacksAtThreshold.get())
        .put("dumped_stacks_any", dumpedStacks.get())
        .put("elapsed_ms", (SystemClock.elapsedRealtimeNanos() - runStartNs) / 1e6)
        .put("holder_alive_at_end", holderAliveAtEnd)
        .put("asr_alive_at_end", asrAliveAtEnd)
        .put("holder_load_ms", holderLoadMs)
        .put("holder_route", holderLoadedRoute)
        .put("asr_load_ms", asrLoadMs)
        .put("asr_route", asrLoadedRoute)
        .put("holder_result", holderResultRef.get() ?: JSONObject.NULL)
        .put("asr_result", asrResultRef.get() ?: JSONObject.NULL)
        .put("asr_events", asrEventsArr)
        .put("holder_events", holderEventsArr)
        .put("peak_rss_kb", peakRssKb.get())
        .put("peak_hwm_kb", peakHwmKb.get())
        .put("device_start", deviceSnapshotToJson(devStart))
        .put("device_end", deviceSnapshotToJson(devEnd))
        .put("adsp_path", adspFinal.toJson())
      TestHelpers.emitResult(resultTag, json)
    } finally {
      if (!asrHung.get()) runCatching { asr?.setHardwareListener(null) }
      if (!ttsHung.get()) runCatching { tts?.setHardwareListener(null) }
      if (!llmHung.get()) runCatching { llm?.setHardwareListener(null) }
      closeEnginesSafely(tts, ttsHung, asr, asrHung, llm, llmHung)
    }
    assertTrue(
      "$resultTag: timed out after ${timeoutSecs}s (holderAlive=$holderAliveAtEnd, asrAlive=$asrAliveAtEnd)",
      !timedOut,
    )
  }

  private fun assertSirenNpuOrOk(sr: ThreeEnginesSupport.SirenJobResult, label: String) {
    assertEquals("$label: TTS holder warmup route must be NPU (got ${sr.route})", "NPU", sr.route)
    assertTrue("$label: TTS holder warmup samples must be > 0", sr.samples > 0L)
    assertTrue("$label: TTS holder warmup rms=${sr.rms} too low", sr.rms >= ThreeEnginesSupport.MIN_RMS)
  }

  @Test
  fun testN1DiagTurboOffNpuTtsShort() {
    runTurboOffNpuDiagnosis(
      holderKind = "tts",
      useLongClip = false,
      resultTag = "n1_diag_turbo_off_npu_tts_short",
    )
  }

  @Test
  fun testN1DiagTurboOffNpuTtsLong() {
    runTurboOffNpuDiagnosis(
      holderKind = "tts",
      useLongClip = true,
      resultTag = "n1_diag_turbo_off_npu_tts_long",
    )
  }

  @Test
  fun testN1DiagTurboOffNpuLlmShort() {
    runTurboOffNpuDiagnosis(
      holderKind = "llm",
      useLongClip = false,
      resultTag = "n1_diag_turbo_off_npu_llm_short",
    )
  }

  @Test
  fun testN1DiagTurboOffNpuLlmLong() {
    runTurboOffNpuDiagnosis(
      holderKind = "llm",
      useLongClip = true,
      resultTag = "n1_diag_turbo_off_npu_llm_long",
    )
  }

  // ---------------------------------------------------------------------------
  // Final session tests: Nano NPU vs M2 reload, and Nano CPU with topology log
  // ---------------------------------------------------------------------------

  @Test
  fun testFinalVoiceQuestionNanoNpuVsToday() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val turboFile = loadSingleModelArg("turbo_model", "turbo_model_sha256")
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val allClips = loadClips()
    val clipById = allClips.associateBy { it.id }
    val stepClips = STEP5_CLIP_IDS.map { id ->
      clipById[id] ?: error("Missing final voice-question clip: $id")
    }
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    var llm: LlmHandle? = null
    var tts: TtsHandle? = null
    var asr: AsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)
    try {
      // --- Part A: All three kept loaded (LLM NPU + TTS GPU + Nano NPU) ---
      val (_, allThreeLoadedMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-vq-a-all-load") {
        val l = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
        llm = l
        assertEquals("Final VQ A: LLM must load on NPU", "NPU", l.route)

        val t = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
        tts = t
        assertEquals("Final VQ A: TTS must load on GPU", "GPU", t.route)

        val a = AsrHandle.open(ctx, nanoFile, route = EngineRoute.AUTO, lowPriority = true)
        asr = a
        assertEquals("Final VQ A: Nano must load on NPU", "NPU", a.route)
      }
      val loadedLlm = llm!!
      val loadedTtsA = tts!!
      val loadedNano = asr!!

      val nanoModelMemoryBytes = loadedNano.modelMemoryBytes
      val ttsModelMemoryBytes = loadedTtsA.modelMemoryBytes
      val llmModelMemoryBytes = loadedLlm.modelMemoryBytes
      val nanoLoadMs = loadedNano.initialLoadMs

      // Warm TTS GPU once with SHORT_SENTENCE.
      val warmOut = ThreeEnginesSupport.runSirenSpeak(loadedTtsA, ThreeEnginesSupport.SHORT_SENTENCE, route = EngineRoute.AUTO)
      assertTtsSegmentGpu(warmOut.result, "final_vq_a_warm_tts")

      val llmBase = ThreeEnginesSupport.runAegonGenerate(loadedLlm, prompt, maxTokens = 96)
      assertLlmNpu(llmBase, "final_vq_a_llm_base")
      mem.sample()

      val partARounds = JSONArray()
      val partAEoqToSound = ArrayList<Double>()
      for ((idx, clip) in stepClips.withIndex()) {
        val round = idx + 1
        val (roundObj, roundMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-vq-a-r$round") {
          val tQuestionEndNs = SystemClock.elapsedRealtimeNanos()
          val asrRes = loadedNano.transcribe(clip.pcm16k, clip.expectedText)
          assertAsrJob(asrRes, "NPU", "final_vq_a_r${round}_${clip.id}")
          val asrEndNs = SystemClock.elapsedRealtimeNanos()

          val pipeRes = runStreamedLlmToTts(
            llm = loadedLlm,
            loadedTts = loadedTtsA,
            openTtsForReload = null,
            formattedPrompt = prompt,
            maxTokens = 96,
            baseline = llmBase,
            mem = mem,
            llmHung = llmHung,
            ttsHung = ttsHung,
            threadPrefix = "final-vq-a-r$round",
          )
          val eoQToSoundMs = (pipeRes.firstSoundNs - tQuestionEndNs) / 1e6
          val soundFromLlmStartMs = (pipeRes.firstSoundNs - pipeRes.llmStartNs) / 1e6
          partAEoqToSound.add(eoQToSoundMs)

          JSONObject()
            .put("round", round)
            .put("clip_id", clip.id)
            .put("asr_ms", (asrEndNs - tQuestionEndNs) / 1e6)
            .put("asr", asrJobToJson(clip.id, asrRes))
            .put("llm", pipeRes.llmResult.toJson())
            .put("llm_first_token_ms", pipeRes.llmResult.firstOutputMs)
            .put("tts_first_sound_ms", soundFromLlmStartMs)
            .put("time_to_first_sound_from_llm_start_ms", soundFromLlmStartMs)
            .put("end_of_question_to_siren_first_sound_ms", eoQToSoundMs)
            .put("tts_gap_count", pipeRes.gapSummary.gapCount)
            .put("tts_max_gap_ms", pipeRes.gapSummary.maxGapMs)
            .put("tts_sentence_count", pipeRes.sentenceCount)
            .put("tts_false_splits", pipeRes.falseSplits)
            .put("tts_segments", pipeRes.ttsSegments)
        }
        roundObj.put("mem", roundMem)
        partARounds.put(roundObj)
      }

      // Close Nano and TTS before Part B (keep LLM open).
      loadedNano.close()
      asr = null
      loadedTtsA.close()
      tts = null
      Thread.sleep(SETTLE_MS)

      // --- Part B: M2 reload flow (TTS closed -> Turbo NPU -> LLM NPU || TTS GPU reload -> speak -> close) ---
      val (loadedTurbo, turboLoadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-vq-b-turbo-load") {
        AsrHandle.open(ctx, turboFile, route = EngineRoute.AUTO, lowPriority = true)
      }
      asr = loadedTurbo
      assertEquals("Final VQ B: Turbo must load on NPU", "NPU", loadedTurbo.route)
      val turboModelMemoryBytes = loadedTurbo.modelMemoryBytes
      val turboLoadMs = loadedTurbo.initialLoadMs

      val partBRounds = JSONArray()
      val partBEoqToSound = ArrayList<Double>()
      val (_, partBPeakMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-vq-b-rounds") {
        for ((idx, clip) in stepClips.withIndex()) {
          val round = idx + 1
          val tQuestionEndNs = SystemClock.elapsedRealtimeNanos()
          val asrRes = loadedTurbo.transcribe(clip.pcm16k, clip.expectedText)
          assertAsrJob(asrRes, "NPU", "final_vq_b_r${round}_${clip.id}")
          val asrEndNs = SystemClock.elapsedRealtimeNanos()

          val pipeRes = runStreamedLlmToTts(
            llm = loadedLlm,
            loadedTts = null,
            openTtsForReload = {
              TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
            },
            formattedPrompt = prompt,
            maxTokens = 96,
            baseline = llmBase,
            mem = mem,
            llmHung = llmHung,
            ttsHung = ttsHung,
            threadPrefix = "final-vq-b-r$round",
            closeTtsOnExit = true,
          )
          val eoQToSoundMs = (pipeRes.firstSoundNs - tQuestionEndNs) / 1e6
          val soundFromLlmStartMs = (pipeRes.firstSoundNs - pipeRes.llmStartNs) / 1e6
          partBEoqToSound.add(eoQToSoundMs)

          partBRounds.put(
            JSONObject()
              .put("round", round)
              .put("clip_id", clip.id)
              .put("asr_ms", (asrEndNs - tQuestionEndNs) / 1e6)
              .put("asr", asrJobToJson(clip.id, asrRes))
              .put("tts_gpu_reload_ms", pipeRes.ttsReloadMs)
              .put("llm_alive_at_tts_reload_start", pipeRes.llmAliveAtTtsReloadStart)
              .put("llm", pipeRes.llmResult.toJson())
              .put("llm_first_token_ms", pipeRes.llmResult.firstOutputMs)
              .put("tts_first_sound_ms", soundFromLlmStartMs)
              .put("time_to_first_sound_from_llm_start_ms", soundFromLlmStartMs)
              .put("end_of_question_to_siren_first_sound_ms", eoQToSoundMs)
              .put("tts_gap_count", pipeRes.gapSummary.gapCount)
              .put("tts_max_gap_ms", pipeRes.gapSummary.maxGapMs)
              .put("tts_sentence_count", pipeRes.sentenceCount)
              .put("tts_false_splits", pipeRes.falseSplits)
              .put("tts_segments", pipeRes.ttsSegments),
          )
        }
      }

      val partAMedian = median(partAEoqToSound)
      val partBMedian = median(partBEoqToSound)
      val savedMs = partBMedian - partAMedian

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("clip_ids", JSONArray().apply { STEP5_CLIP_IDS.forEach { put(it) } })
        .put("all_three_loaded_mem", allThreeLoadedMem)
        .put("llm_model_memory_bytes", llmModelMemoryBytes)
        .put("tts_model_memory_bytes", ttsModelMemoryBytes)
        .put("nano_model_memory_bytes", nanoModelMemoryBytes)
        .put("nano_load_ms", nanoLoadMs)
        .put("turbo_model_memory_bytes", turboModelMemoryBytes)
        .put("turbo_load_ms", turboLoadMs)
        .put("turbo_load_mem", turboLoadMem)
        .put("warm_tts", warmOut.result.toJson())
        .put("llm_baseline", llmBase.toJson())
        .put("all_kept_loaded_rounds", partARounds)
        .put("all_kept_loaded_median_end_of_question_to_first_sound_ms", partAMedian)
        .put("m2_reload_flow_rounds", partBRounds)
        .put("m2_peak_mem", partBPeakMem)
        .put("m2_reload_flow_median_end_of_question_to_first_sound_ms", partBMedian)
        .put("end_of_question_to_first_sound_saved_ms", savedMs)
      TestHelpers.emitResult("final_voice_question_nano_npu_vs_today", json)
    } finally {
      closeEnginesSafely(tts, ttsHung, asr, asrHung, llm, llmHung)
    }
  }

  @Test
  fun testFinalNanoCpuWithTopologyLog() {
    val nanoFile = loadSingleModelArg("nano_model", "nano_model_sha256")
    val clips = loadClips()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()

    val capturingAllOpenLogs = AtomicBoolean(true)
    val capturingKeywordFallbackLogs = AtomicBoolean(false)
    val capturedLines = ArrayList<String>()
    val captureLock = Any()

    var activeAsr: AsrHandle? = null
    try {
      AsrHandle.setLogger { level, line ->
        val trimmed = line.trim()
        if (trimmed.isEmpty()) return@setLogger
        val allOpen = capturingAllOpenLogs.get()
        val kwFallback = capturingKeywordFallbackLogs.get()
        if (!allOpen && !kwFallback) return@setLogger
        if (!allOpen) {
          val lower = trimmed.lowercase()
          if (TOPOLOGY_LOG_KEYWORDS.none { lower.contains(it) }) return@setLogger
        }
        val formatted = "[$level] $trimmed"
        val capped = if (formatted.length > TOPOLOGY_LOG_MAX_CHARS) {
          formatted.substring(0, TOPOLOGY_LOG_MAX_CHARS)
        } else {
          formatted
        }
        android.util.Log.i("SirenFinalAsrTopo", capped)
        synchronized(captureLock) {
          if (capturedLines.size < TOPOLOGY_LOG_MAX_LINES) {
            capturedLines.add(capped)
          }
        }
      }

      val (asr, loadMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-nano-cpu-load") {
        try {
          AsrHandle.open(ctx, nanoFile, route = EngineRoute.CPU, lowPriority = true)
        } finally {
          capturingAllOpenLogs.set(false)
        }
      }
      activeAsr = asr
      val hasTopologyAfterOpen = synchronized(captureLock) {
        capturedLines.any { entry ->
          val lower = entry.lowercase()
          TOPOLOGY_LOG_KEYWORDS.any { lower.contains(it) }
        }
      }
      if (hasTopologyAfterOpen) {
        runCatching { AsrHandle.setLogger(null) }
      } else {
        // Some backends initialize their CPU threadpool lazily on the first transcribe.
        capturingKeywordFallbackLogs.set(true)
      }
      assertEquals("Final Nano CPU: loaded route must be CPU (got ${asr.route})", "CPU", asr.route)
      val modelMemoryBytes = asr.modelMemoryBytes
      val loadMs = asr.initialLoadMs

      val allTotalMs = ArrayList<Double>()
      val allFirstOutputMs = ArrayList<Double>()
      val perClipTotals = HashMap<String, MutableList<Double>>()
      val roundsArr = JSONArray()

      val (_, postRoundsMem) = ThreeEnginesSupport.measureCopyMemory(mem, "final-nano-cpu-rounds") {
        for (round in 1..ROUNDS) {
          val clipsArr = JSONArray()
          val roundTotalMs = ArrayList<Double>()
          var roundHits = 0
          var roundTotal = 0
          for ((clipIdx, clip) in clips.withIndex()) {
            val res = try {
              asr.transcribe(clip.pcm16k, clip.expectedText)
            } finally {
              if (round == 1 && clipIdx == 0 && capturingKeywordFallbackLogs.getAndSet(false)) {
                runCatching { AsrHandle.setLogger(null) }
              }
            }
            assertAsrJob(res, "CPU", "final_nano_cpu_r${round}_${clip.id}")
            allTotalMs.add(res.totalMs)
            allFirstOutputMs.add(res.firstOutputMs)
            roundTotalMs.add(res.totalMs)
            perClipTotals.getOrPut(clip.id) { ArrayList() }.add(res.totalMs)
            roundHits += res.wordHits
            roundTotal += res.wordTotal
            clipsArr.put(asrJobToJson(clip.id, res))
          }
          val roundRecall = if (roundTotal > 0) roundHits.toDouble() / roundTotal.toDouble() else 0.0
          roundsArr.put(
            JSONObject()
              .put("round", round)
              .put("median_total_ms", median(roundTotalMs))
              .put("mean_total_ms", mean(roundTotalMs))
              .put("word_hits", roundHits)
              .put("word_total", roundTotal)
              .put("word_recall", roundRecall)
              .put("clips", clipsArr),
          )
        }
      }

      val perClipMedianJson = JSONObject()
      for (clip in clips) {
        perClipMedianJson.put(clip.id, median(perClipTotals[clip.id].orEmpty()))
      }
      var totalHits = 0
      var totalWords = 0
      for (i in 0 until roundsArr.length()) {
        val rObj = roundsArr.getJSONObject(i)
        totalHits += rObj.getInt("word_hits")
        totalWords += rObj.getInt("word_total")
      }
      val overallRecall = if (totalWords > 0) totalHits.toDouble() / totalWords.toDouble() else 0.0

      val logLinesArr = JSONArray()
      synchronized(captureLock) {
        for (entry in capturedLines) logLinesArr.put(entry)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("requested_route", EngineRoute.CPU.name)
        .put("loaded_route", asr.route)
        .put("load_ms", loadMs)
        .put("load_mem", loadMem)
        .put("post_rounds_mem", postRoundsMem)
        .put("model_memory_bytes", modelMemoryBytes)
        .put("asr_topology_log_lines", logLinesArr)
        .put("rounds_per_config", ROUNDS)
        .put("clip_count", clips.size)
        .put(
          "summary",
          JSONObject()
            .put("median_total_ms", median(allTotalMs))
            .put("mean_total_ms", mean(allTotalMs))
            .put("median_first_output_ms", median(allFirstOutputMs))
            .put("mean_first_output_ms", mean(allFirstOutputMs))
            .put("total_word_hits", totalHits)
            .put("total_word_total", totalWords)
            .put("word_recall", overallRecall)
            .put("per_clip_median_total_ms", perClipMedianJson),
        )
        .put("rounds", roundsArr)
      TestHelpers.emitResult("final_nano_cpu_with_topology_log", json)
    } finally {
      capturingAllOpenLogs.set(false)
      capturingKeywordFallbackLogs.set(false)
      runCatching { AsrHandle.setLogger(null) }
      runCatching { activeAsr?.close() }
    }
  }
}
