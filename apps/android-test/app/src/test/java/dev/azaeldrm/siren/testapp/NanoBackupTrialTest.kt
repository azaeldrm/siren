// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * JVM unit tests executing [NanoBackupRunner] directly against strict fake engines that throw
 * `INVALID_USE` on ANY property getter or method call after `close()`.
 *
 * Strictly neutral naming, zero engine SDK imports, and zero `org.json` dependency.
 */
class NanoBackupTrialTest {

  private class StrictClosedEngineException(detail: String) : RuntimeException(detail)

  private data class EmittedRecord(
    val tag: String,
    val payload: Map<String, Any?>,
  )

  private class StrictCloseAsrEngine(
    private val label: String,
    private val initialRoute: String,
    private val loadMsValue: Long,
    private val memoryBytesValue: Long,
    private val llmBusy: AtomicBoolean,
    private val isTurbo: Boolean = false,
    private val emitLog: ((level: String, line: String) -> Unit)? = null,
    private val onTranscribe: ((callIndex: Int, route: String) -> Unit)? = null,
  ) : BackupAsrHandle {
    private val closed = AtomicBoolean(false)
    private val transcribeCalls = AtomicInteger(0)
    private val listenerRef = AtomicReference<((BackupHwEvent) -> Unit)?>(null)

    val isClosed: Boolean
      get() = closed.get()

    private fun ensureOpen(op: String) {
      if (closed.get()) {
        throw StrictClosedEngineException("INVALID_USE: engine is closed ($label.$op)")
      }
    }

    override val route: String
      get() {
        ensureOpen("route")
        return initialRoute
      }

    override val initialLoadMs: Long
      get() {
        ensureOpen("initialLoadMs")
        return loadMsValue
      }

    override val modelMemoryBytes: Long
      get() {
        ensureOpen("modelMemoryBytes")
        return memoryBytesValue
      }

    override fun setHardwareListener(listener: ((BackupHwEvent) -> Unit)?) {
      ensureOpen("setHardwareListener")
      listenerRef.set(listener)
    }

    override fun transcribe(pcm16k: FloatArray, expectedText: String, allowError: Boolean): BackupAsrResult {
      ensureOpen("transcribe")
      val callIdx = transcribeCalls.incrementAndGet()
      onTranscribe?.invoke(callIdx, initialRoute)
      val busy = llmBusy.get()

      return when {
        initialRoute == "CPU" -> BackupAsrResult(
          route = "CPU",
          routeDetail = "cpu-threads-4",
          fellBack = false,
          fallbackReason = "",
          hardwareWaitMs = 0.0,
          firstOutputMs = 12.0,
          totalMs = 45.0,
          audioMs = 2000L,
          melMs = 2.0,
          encodeMs = 25.0,
          decodeMs = 18.0,
          swapMs = 0.0,
          wordHits = 10,
          wordTotal = 10,
          wordRecall = 1.0,
          heardWordCount = 10,
          heardCharCount = 52,
          textSha256 = "cpu_hash_$callIdx",
          errorCode = null,
        )

        busy && label == "nano_npu" -> BackupAsrResult(
          route = "ERROR",
          routeDetail = "ERROR",
          fellBack = true,
          fallbackReason = "NPU_BUSY",
          hardwareWaitMs = 5.0,
          firstOutputMs = -1.0,
          totalMs = 5.0,
          audioMs = 2000L,
          melMs = 0.0,
          encodeMs = 0.0,
          decodeMs = 0.0,
          swapMs = 0.0,
          wordHits = 0,
          wordTotal = 0,
          wordRecall = 0.0,
          heardWordCount = 0,
          heardCharCount = 0,
          textSha256 = "",
          errorCode = "NPU_BUSY",
        )

        busy -> {
          if (isTurbo) {
            emitLog?.invoke("INFO", "npu_return_check: deferred while NPU busy (call=$callIdx)")
            listenerRef.get()?.invoke(
              BackupHwEvent(type = "SWAPPED", route = "GPU", reason = "NPU_BUSY", waitedMs = 12.0, job = callIdx.toLong()),
            )
          }
          BackupAsrResult(
            route = "GPU",
            routeDetail = "gpu-fallback",
            fellBack = true,
            fallbackReason = "NPU_BUSY",
            hardwareWaitMs = 12.0,
            firstOutputMs = 30.0,
            totalMs = 80.0,
            audioMs = (pcm16k.size * 1000L) / 16_000L,
            melMs = 3.0,
            encodeMs = 45.0,
            decodeMs = 20.0,
            swapMs = 15.0,
            wordHits = 9,
            wordTotal = 10,
            wordRecall = 0.9,
            heardWordCount = 9,
            heardCharCount = 48,
            textSha256 = "gpu_hash_$callIdx",
            errorCode = null,
          )
        }

        else -> {
          if (isTurbo) {
            emitLog?.invoke("INFO", "npu_return_check: returned to NPU (call=$callIdx)")
            listenerRef.get()?.invoke(
              BackupHwEvent(type = "RETURNED", route = "NPU", reason = null, waitedMs = 4.0, job = callIdx.toLong()),
            )
          }
          BackupAsrResult(
            route = "NPU",
            routeDetail = "npu-htp",
            fellBack = false,
            fallbackReason = "",
            hardwareWaitMs = 0.0,
            firstOutputMs = 8.0,
            totalMs = 24.0,
            audioMs = 2000L,
            melMs = 1.5,
            encodeMs = 14.0,
            decodeMs = 8.5,
            swapMs = 6.0,
            wordHits = 10,
            wordTotal = 10,
            wordRecall = 1.0,
            heardWordCount = 10,
            heardCharCount = 52,
            textSha256 = "npu_hash_$callIdx",
            errorCode = null,
          )
        }
      }
    }

    override fun cancel() {
      ensureOpen("cancel")
    }

    override fun close() {
      closed.set(true)
    }
  }

  private class StrictCloseLlmEngine(
    private val llmBusy: AtomicBoolean,
    private val holdDurationMs: Long = 120L,
  ) : BackupLlmHandle {
    private val closed = AtomicBoolean(false)

    val isClosed: Boolean
      get() = closed.get()

    private fun ensureOpen(op: String) {
      if (closed.get()) {
        throw StrictClosedEngineException("INVALID_USE: engine is closed (llm.$op)")
      }
    }

    override val route: String
      get() {
        ensureOpen("route")
        return "NPU"
      }

    override fun generate(
      prompt: String,
      maxTokens: Int,
      allowError: Boolean,
      onTokenCount: ((Int) -> Unit)?,
    ): BackupLlmResult {
      ensureOpen("generate")
      val isWarm = maxTokens <= NanoBackupRunner.LLM_WARM_MAX_TOKENS
      if (!isWarm) {
        llmBusy.set(true)
      }
      try {
        onTokenCount?.invoke(1)
        if (!isWarm) {
          Thread.sleep(holdDurationMs)
        }
        return BackupLlmResult(
          route = "NPU",
          fellBack = false,
          fallbackReason = null,
          tokens = maxTokens,
          tokensPerSec = 42.0,
          firstTokenMs = 10.0,
          totalMs = if (isWarm) 20.0 else holdDurationMs.toDouble(),
          prefillTokens = 16,
          prefillMs = 6.0,
          decodeTokens = maxTokens,
          decodeMs = if (isWarm) 14.0 else (holdDurationMs - 6L).coerceAtLeast(1L).toDouble(),
          hardwareWaitMs = 0.0,
          textSha256 = "llm_hash_$maxTokens",
          textLen = maxTokens * 4,
          errorStatus = null,
        )
      } finally {
        if (!isWarm) {
          llmBusy.set(false)
        }
      }
    }

    override fun cancel() {
      ensureOpen("cancel")
    }

    override fun close() {
      closed.set(true)
    }
  }

  private class StrictCloseTtsEngine(
    private val chunkCount: Int = 3,
    private val chunkSleepMs: Long = 10L,
  ) : BackupTtsHandle {
    private val closed = AtomicBoolean(false)

    val isClosed: Boolean
      get() = closed.get()

    private fun ensureOpen(op: String) {
      if (closed.get()) {
        throw StrictClosedEngineException("INVALID_USE: engine is closed (tts.$op)")
      }
    }

    override val route: String
      get() {
        ensureOpen("route")
        return "GPU"
      }

    override val sampleRate: Int
      get() {
        ensureOpen("sampleRate")
        return 24_000
      }

    override fun speak(text: String, onChunk: ((Int, Double) -> Unit)?): BackupTtsResult {
      ensureOpen("speak")
      for (i in 1..chunkCount) {
        onChunk?.invoke(2400, System.nanoTime() / 1e6)
        if (onChunk != null && i < chunkCount && chunkSleepMs > 0L) {
          Thread.sleep(chunkSleepMs)
        }
      }
      return BackupTtsResult(
        route = "GPU",
        fellBack = false,
        fallbackReason = null,
        totalMs = (chunkCount * chunkSleepMs).toDouble(),
        audioMs = chunkCount * 100.0,
        rms = 0.12,
        textDone = text.length,
        textLen = text.length,
      )
    }

    override fun close() {
      closed.set(true)
    }
  }

  private class FakeBackupEnv(
    private val failOnOpenNanoCount: Int? = null,
    private val failDetail: String = "INVALID_USE: simulated closed handle on trial 3",
    private val llmHoldMs: Long = 120L,
  ) : BackupEnv {
    val llmBusy = AtomicBoolean(false)
    val emitted = Collections.synchronizedList(ArrayList<EmittedRecord>())
    val openedAsr = Collections.synchronizedList(ArrayList<StrictCloseAsrEngine>())
    val openedLlm = Collections.synchronizedList(ArrayList<StrictCloseLlmEngine>())
    val openedTts = Collections.synchronizedList(ArrayList<StrictCloseTtsEngine>())
    val progressLines = Collections.synchronizedList(ArrayList<String>())
    val returnLines = Collections.synchronizedList(ArrayList<String>())
    private val nanoOpenCounter = AtomicInteger(0)
    private val loggerRef = AtomicReference<((String, String) -> Unit)?>(null)
    private val clockNanos = AtomicLong(1_000_000_000L)

    override fun openNano(route: BackupRoute): BackupAsrHandle {
      val openIndex = if (route != BackupRoute.CPU) nanoOpenCounter.incrementAndGet() else -1
      if (failOnOpenNanoCount != null && openIndex == failOnOpenNanoCount) {
        throw StrictClosedEngineException(failDetail)
      }
      val label = when (route) {
        BackupRoute.AUTO -> "nano_auto"
        BackupRoute.NPU -> "nano_npu"
        BackupRoute.CPU -> "nano_cpu"
        BackupRoute.GPU -> "nano_gpu"
      }
      val resolvedRoute = if (route == BackupRoute.AUTO) "NPU" else route.name
      val engine = StrictCloseAsrEngine(
        label = label,
        initialRoute = resolvedRoute,
        loadMsValue = if (route == BackupRoute.CPU) 35L else 55L,
        memoryBytesValue = if (route == BackupRoute.CPU) 64_000_000L else 96_000_000L,
        llmBusy = llmBusy,
        isTurbo = false,
        emitLog = { lvl, line -> loggerRef.get()?.invoke(lvl, line) },
      )
      openedAsr.add(engine)
      return engine
    }

    override fun openTurbo(route: BackupRoute): BackupAsrHandle {
      val engine = StrictCloseAsrEngine(
        label = "turbo",
        initialRoute = "NPU",
        loadMsValue = 120L,
        memoryBytesValue = 420_000_000L,
        llmBusy = llmBusy,
        isTurbo = true,
        emitLog = { lvl, line -> loggerRef.get()?.invoke(lvl, line) },
      )
      openedAsr.add(engine)
      return engine
    }

    override fun openLlm(): BackupLlmHandle {
      val engine = StrictCloseLlmEngine(llmBusy = llmBusy, holdDurationMs = llmHoldMs)
      openedLlm.add(engine)
      return engine
    }

    override fun openTtsGpu(): BackupTtsHandle {
      val engine = StrictCloseTtsEngine()
      openedTts.add(engine)
      return engine
    }

    override fun setAsrLogger(listener: ((level: String, line: String) -> Unit)?) {
      loggerRef.set(listener)
    }

    override fun waitThermalCool(): BackupThermalSample = BackupThermalSample(
      waitedCoolS = 0.0,
      thermalBefore = 0,
      thermalAtStart = 0,
      skinC = 30.0,
      gpuCurMhz = 450,
      memAvailKb = 4_000_000L,
    )

    override fun <T> measureMem(label: String, block: () -> T): Pair<T, BackupMemSample> {
      val res = block()
      return res to BackupMemSample(
        peakRssKb = 512_000L,
        settledRssKb = 480_000L,
        extra = linkedMapOf(
          "before_rss_kb" to 470_000L,
          "immediate_rss_kb" to 490_000L,
          "peak_hwm_kb" to 520_000L,
          "peak_delta_bytes" to 43_008_000L,
          "settled_delta_bytes" to 10_240_000L,
        ),
      )
    }

    override fun emitResult(tag: String, payload: Map<String, Any?>) {
      emitted.add(EmittedRecord(tag, LinkedHashMap(payload)))
    }

    override fun logProgress(line: String) {
      progressLines.add(line)
    }

    override fun logReturnLine(line: String) {
      returnLines.add(line)
    }

    override fun sleepMs(ms: Long) {
      if (ms > 0L) Thread.sleep(ms)
    }

    override fun nowNanos(): Long = clockNanos.addAndGet(5_000_000L)

    override fun sanitizeError(t: Throwable, context: String): String =
      "$context: ${t.javaClass.simpleName} detail=${t.message.orEmpty()}"

    override fun baseMetadata(): Map<String, Any?> = linkedMapOf("fake_env" to true)

    fun assertAllEnginesClosed() {
      for ((i, e) in openedAsr.withIndex()) {
        assertTrue("ASR engine #$i was not closed", e.isClosed)
      }
      for ((i, e) in openedLlm.withIndex()) {
        assertTrue("LLM engine #$i was not closed", e.isClosed)
      }
      for ((i, e) in openedTts.withIndex()) {
        assertTrue("TTS engine #$i was not closed", e.isClosed)
      }
    }
  }

  private fun sampleClips(): Map<String, BackupClip> {
    val pcm = FloatArray(16_000) { 0.01f }
    return linkedMapOf(
      "clip_00_fox" to BackupClip("clip_00_fox", "The quick brown fox.", pcm),
      "clip_01_q1" to BackupClip("clip_01_q1", "Question one.", pcm),
      "clip_02_q2" to BackupClip("clip_02_q2", "Question two.", pcm),
      "clip_03_q3" to BackupClip("clip_03_q3", "Question three.", pcm),
      "clip_04_q4" to BackupClip("clip_04_q4", "Question four.", pcm),
      "clip_05_q5" to BackupClip("clip_05_q5", "Question five.", pcm),
    )
  }

  @Test
  fun strictFakeEngineThrowsInvalidUseOnAnyPropertyOrCallAfterClose() {
    val busy = AtomicBoolean(false)
    val npuEngine = StrictCloseAsrEngine("nano_npu", "NPU", 40L, 1024L, busy)
    val cpuEngine = StrictCloseAsrEngine("nano_cpu", "CPU", 20L, 512L, busy)
    npuEngine.close()
    cpuEngine.close()

    for (engine in listOf(npuEngine, cpuEngine)) {
      val ops = listOf<Pair<String, () -> Unit>>(
        "route" to { engine.route },
        "initialLoadMs" to { engine.initialLoadMs },
        "modelMemoryBytes" to { engine.modelMemoryBytes },
        "transcribe" to { engine.transcribe(FloatArray(16), "test", true) },
        "setHardwareListener" to { engine.setHardwareListener(null) },
      )
      for ((name, call) in ops) {
        try {
          call()
          fail("Expected INVALID_USE after close for $name")
        } catch (e: StrictClosedEngineException) {
          assertTrue(
            "Expected INVALID_USE message for $name, got: ${e.message}",
            e.message?.contains("INVALID_USE: engine is closed") == true,
          )
        }
      }
    }

    val llm = StrictCloseLlmEngine(busy)
    llm.close()
    try {
      llm.route
      fail("Expected INVALID_USE on closed LLM.route")
    } catch (e: StrictClosedEngineException) {
      assertTrue(e.message?.contains("INVALID_USE: engine is closed") == true)
    }

    val tts = StrictCloseTtsEngine()
    tts.close()
    try {
      tts.sampleRate
      fail("Expected INVALID_USE on closed TTS.sampleRate")
    } catch (e: StrictClosedEngineException) {
      assertTrue(e.message?.contains("INVALID_USE: engine is closed") == true)
    }
  }

  @Test
  fun alternatingTrialsPassWithStrictCloseFakeEnginesAndEmitEachTrialImmediately() {
    val env = FakeBackupEnv(llmHoldMs = 120L)
    val clips = sampleClips()
    val outcome = NanoBackupRunner.runAlternating(
      env = env,
      clipsById = clips,
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "short tts",
      restMs = 0L,
      llmSettleMs = 5L,
    )

    assertTrue("Expected outcome emitted", outcome.emitted)
    assertTrue("Expected all assertions passed, got: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(10, outcome.trialCount)

    val expectedTags = (1..10).map { "n2_alt_trial_$it" } + "n2_nano_backup_alternating"
    assertEquals(expectedTags, env.emitted.map { it.tag })

    @Suppress("UNCHECKED_CAST")
    val trials = outcome.summary["trials"] as List<Map<String, Any?>>
    assertEquals(
      listOf("A", "B", "B", "A", "A", "B", "B", "A", "A", "B"),
      trials.map { it["way"] },
    )
    assertEquals(15, env.openedAsr.size) // 10 primary + 5 CPU = 15 total ASR handles
    env.assertAllEnginesClosed()
  }

  @Test
  fun concurrentTtsTrialsPassWithStrictCloseFakeEnginesAndEmitEachTrialImmediately() {
    val env = FakeBackupEnv(llmHoldMs = 140L)
    val clips = sampleClips()
    val outcome = NanoBackupRunner.runConcurrentWithTts(
      env = env,
      clipsById = clips,
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "short tts",
      concurrentTtsText = "longer concurrent tts sentence",
      restMs = 0L,
      llmSettleMs = 5L,
      ttsDelayAfterAsrMs = 10L,
    )

    assertTrue("Expected outcome emitted", outcome.emitted)
    assertTrue("Expected all assertions passed, got: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(4, outcome.trialCount)

    val expectedTags = (1..4).map { "n2_tts_trial_$it" } + "n2_nano_backup_with_tts"
    assertEquals(expectedTags, env.emitted.map { it.tag })

    @Suppress("UNCHECKED_CAST")
    val trials = outcome.summary["trials"] as List<Map<String, Any?>>
    assertEquals(listOf("A", "B", "B", "A"), trials.map { it["way"] })
    assertEquals(6, env.openedAsr.size) // 4 primary + 2 CPU
    env.assertAllEnginesClosed()
  }

  @Test
  fun turboReturnTrialsPassWithStrictCloseFakeEnginesAndCaptureReturnCheckLines() {
    val env = FakeBackupEnv(llmHoldMs = 120L)
    val clips = sampleClips()
    val outcome = NanoBackupRunner.runTurboLongReturn(
      env = env,
      foxClip = clips.getValue("clip_00_fox"),
      longPcm43s = FloatArray(16_000) { 0.01f },
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      restMs = 0L,
      llmSettleMs = 5L,
    )

    assertTrue("Expected outcome emitted", outcome.emitted)
    assertTrue("Expected all assertions passed, got: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(2, outcome.trialCount)

    val expectedTags = listOf("n2_turbo_trial_1", "n2_turbo_trial_2", "n2_turbo_43s_npu_return")
    assertEquals(expectedTags, env.emitted.map { it.tag })

    val lineCount = (outcome.summary["npu_return_check_line_count"] as Number).toInt()
    val returnedCount = (outcome.summary["returned_event_count"] as Number).toInt()
    assertTrue("Expected npu_return_check_line_count >= 2, got $lineCount", lineCount >= 2)
    assertTrue("Expected returned_event_count >= 2, got $returnedCount", returnedCount >= 2)
    assertEquals(1, env.openedAsr.size)
    env.assertAllEnginesClosed()
  }

  @Test
  fun midRunFatalErrorPreservesEarlierEmittedTrialsAndIncludesErrorDetail() {
    val detail = "INVALID_USE: simulated closed handle on trial 3"
    val env = FakeBackupEnv(
      failOnOpenNanoCount = 3,
      failDetail = detail,
      llmHoldMs = 120L,
    )
    val clips = sampleClips()
    val outcome = NanoBackupRunner.runAlternating(
      env = env,
      clipsById = clips,
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "short tts",
      restMs = 0L,
      llmSettleMs = 5L,
    )

    assertTrue("Expected outcome emitted", outcome.emitted)
    assertEquals(listOf("n2_alt_trial_1", "n2_alt_trial_2", "n2_nano_backup_alternating"), env.emitted.map { it.tag })
    assertEquals(2, outcome.trialCount)

    @Suppress("UNCHECKED_CAST")
    val trials = outcome.summary["trials"] as List<Map<String, Any?>>
    assertEquals(2, trials.size)

    val fatalError = outcome.summary["fatal_error"] as? String
    assertNotNull("Expected fatal_error in summary", fatalError)
    assertTrue(
      "Expected fatal_error to contain '$detail', got: $fatalError",
      fatalError!!.contains("simulated closed handle on trial 3"),
    )
    assertTrue("Expected all_assertions_passed to be false", !outcome.allAssertionsPassed)
    env.assertAllEnginesClosed()
  }
}
