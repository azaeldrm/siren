// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * JVM unit tests executing [ReleaseCandidateRunner] directly against strict fake engines that
 * throw `INVALID_USE` on ANY property getter or method call after `close()`.
 *
 * Strictly neutral naming, zero engine SDK imports, and zero `org.json` dependency.
 */
class ReleaseCandidateTrialTest {

  private class StrictClosedEngineException(detail: String) : RuntimeException(detail)

  private data class EmittedRecord(
    val tag: String,
    val payload: Map<String, Any?>,
  )

  private class StrictCloseAsrEngine(
    private val label: String,
    private val initialRoute: String,
    private val skipRoutes: Set<BackupRoute>,
    private val strictFlag: Boolean?,
    private val loadMsValue: Long,
    private val memoryBytesValue: Long,
    private val llmBusy: AtomicBoolean,
    private val emitLog: ((level: String, line: String) -> Unit)? = null,
    private val simulateGpuLeak: Boolean = false,
  ) : BackupAsrHandle {
    private val closed = AtomicBoolean(false)
    private val calls = AtomicInteger(0)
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
      val callIdx = calls.incrementAndGet()
      val busy = llmBusy.get()

      if (simulateGpuLeak && busy) {
        emitLog?.invoke("INFO", "loading vulkan backend for GPU fallback")
        listenerRef.get()?.invoke(
          BackupHwEvent(type = "FELL_BACK", route = "GPU", reason = "NPU_BUSY", waitedMs = 4.0, job = callIdx.toLong()),
        )
        return BackupAsrResult(
          route = "GPU",
          routeDetail = "gpu-vulkan",
          fellBack = true,
          fallbackReason = "NPU_BUSY",
          hardwareWaitMs = 4.0,
          firstOutputMs = 15.0,
          totalMs = 55.0,
          audioMs = 2000L,
          melMs = 2.0,
          encodeMs = 30.0,
          decodeMs = 18.0,
          swapMs = 9.0,
          wordHits = 10,
          wordTotal = 10,
          wordRecall = 1.0,
          heardWordCount = 10,
          heardCharCount = 50,
          textSha256 = "leak_$callIdx",
          errorCode = null,
        )
      }

      return when {
        busy && initialRoute == "NPU" && skipRoutes.contains(BackupRoute.GPU) -> {
          emitLog?.invoke("INFO", "AUTO skip_routes=GPU: excluded GPU backend; falling back to CPU")
          listenerRef.get()?.invoke(
            BackupHwEvent(type = "FELL_BACK", route = "CPU", reason = "NPU_BUSY", waitedMs = 3.0, job = callIdx.toLong()),
          )
          BackupAsrResult(
            route = "CPU",
            routeDetail = "cpu-strict-fallback",
            fellBack = true,
            fallbackReason = "NPU_BUSY",
            hardwareWaitMs = 3.0,
            firstOutputMs = 14.0,
            totalMs = 48.0,
            audioMs = (pcm16k.size * 1000L) / 16_000L,
            melMs = 2.0,
            encodeMs = 28.0,
            decodeMs = 18.0,
            swapMs = 6.0,
            wordHits = 9,
            wordTotal = 10,
            wordRecall = 0.9,
            heardWordCount = 9,
            heardCharCount = 46,
            textSha256 = "cpu_fb_${strictFlag}_$callIdx",
            errorCode = null,
          )
        }

        busy && label == "asr_fixed_npu" -> {
          BackupAsrResult(
            route = "ERROR",
            routeDetail = "ERROR",
            fellBack = true,
            fallbackReason = "NPU_BUSY",
            hardwareWaitMs = 2.0,
            firstOutputMs = -1.0,
            totalMs = 2.0,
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
        }

        else -> {
          emitLog?.invoke("INFO", "npu_return_check: active on NPU (call=$callIdx)")
          listenerRef.get()?.invoke(
            BackupHwEvent(type = "RETURNED", route = "NPU", reason = null, waitedMs = 1.0, job = callIdx.toLong()),
          )
          BackupAsrResult(
            route = "NPU",
            routeDetail = "npu-htp",
            fellBack = false,
            fallbackReason = "",
            hardwareWaitMs = 0.0,
            firstOutputMs = 8.0,
            totalMs = 22.0,
            audioMs = (pcm16k.size * 1000L) / 16_000L,
            melMs = 1.5,
            encodeMs = 12.0,
            decodeMs = 8.5,
            swapMs = 4.0,
            wordHits = 10,
            wordTotal = 10,
            wordRecall = 1.0,
            heardWordCount = 10,
            heardCharCount = 52,
            textSha256 = "npu_asr_$callIdx",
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
    private val label: String,
    private val actualRoute: String,
    private val loadMsValue: Long,
    private val memoryBytesValue: Long,
    private val llmBusy: AtomicBoolean,
    private val holdDurationMs: Long = 140L,
    private val streamPieces: List<String> = listOf("Tides rise ", "twice daily. ", "The moon pulls ", "ocean water."),
  ) : RcLlmHandle {
    private val closed = AtomicBoolean(false)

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
        return actualRoute
      }

    override val loadMs: Long
      get() {
        ensureOpen("loadMs")
        return loadMsValue
      }

    override val modelMemoryBytes: Long
      get() {
        ensureOpen("modelMemoryBytes")
        return memoryBytesValue
      }

    override fun reset() {
      ensureOpen("reset")
    }

    override fun generate(
      prompt: String,
      maxTokens: Int,
      allowError: Boolean,
      onTokenCount: ((Int) -> Unit)?,
    ): BackupLlmResult {
      ensureOpen("generate")
      val isHold = maxTokens >= ReleaseCandidateRunner.LLM_SILENT_MAX_TOKENS
      if (isHold) llmBusy.set(true)
      try {
        onTokenCount?.invoke(1)
        if (isHold) Thread.sleep(holdDurationMs)
        val tokens = minOf(maxTokens, 32)
        return BackupLlmResult(
          route = actualRoute,
          fellBack = false,
          fallbackReason = null,
          tokens = tokens,
          tokensPerSec = if (actualRoute == "NPU") 48.0 else 19.5,
          firstTokenMs = 11.0,
          totalMs = if (isHold) holdDurationMs.toDouble() else 35.0,
          prefillTokens = 14,
          prefillMs = 5.0,
          decodeTokens = tokens,
          decodeMs = if (isHold) (holdDurationMs - 5L).coerceAtLeast(1L).toDouble() else 30.0,
          hardwareWaitMs = 0.0,
          textSha256 = "llm_${actualRoute}_$maxTokens",
          textLen = tokens * 4,
          errorStatus = null,
        )
      } finally {
        if (isHold) llmBusy.set(false)
      }
    }

    override fun generateStream(
      prompt: String,
      maxTokens: Int,
      resetFirst: Boolean,
      allowError: Boolean,
      onToken: ((Int, String) -> Boolean)?,
    ): BackupLlmResult {
      ensureOpen("generateStream")
      var count = 0
      var totalLen = 0
      for (piece in streamPieces) {
        count++
        totalLen += piece.length
        val keepGoing = onToken?.invoke(count, piece) ?: true
        if (!keepGoing) break
      }
      return BackupLlmResult(
        route = actualRoute,
        fellBack = false,
        fallbackReason = null,
        tokens = count,
        tokensPerSec = 50.0,
        firstTokenMs = 9.0,
        totalMs = 40.0,
        prefillTokens = 12,
        prefillMs = 4.0,
        decodeTokens = count,
        decodeMs = 36.0,
        hardwareWaitMs = 0.0,
        textSha256 = "stream_$count",
        textLen = totalLen,
        errorStatus = null,
      )
    }

    override fun cancel() {
      ensureOpen("cancel")
    }

    override fun close() {
      closed.set(true)
    }
  }

  private class StrictCloseTtsEngine(
    private val label: String,
    private val initialRoute: String,
    private val sampleRateValue: Int,
    private val memoryBytesValue: Long,
    private val llmBusy: AtomicBoolean,
    private val clockNanos: () -> Long,
    private val speakDelayMs: Long = 0L,
  ) : RcTtsHandle {
    private val closed = AtomicBoolean(false)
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

    override val sampleRate: Int
      get() {
        ensureOpen("sampleRate")
        return sampleRateValue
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

    override fun speak(
      text: String,
      allowError: Boolean,
      onChunk: ((Int, Double) -> Unit)?,
    ): RcTtsResult {
      ensureOpen("speak")
      if (initialRoute == "NPU" && llmBusy.get()) {
        if (!allowError) throw RuntimeException("NPU_BUSY")
        return RcTtsResult(
          route = "ERROR",
          fellBack = true,
          fallbackReason = null,
          hardwareWaitMs = 2.0,
          firstOutputMs = -1.0,
          totalMs = 2.0,
          audioMs = 0.0,
          rms = 0.0,
          textDone = 0,
          textLen = text.length,
          errorStatus = "NPU_BUSY",
        )
      }
      if (speakDelayMs > 0L) Thread.sleep(speakDelayMs)
      // Emit 4 contiguous 4800-sample (200ms) chunks with zero gaps.
      val t0 = clockNanos() / 1e6
      for (i in 0 until 4) {
        onChunk?.invoke(4_800, t0 + i * 50.0)
      }
      return RcTtsResult(
        route = initialRoute,
        fellBack = false,
        fallbackReason = null,
        hardwareWaitMs = 0.0,
        firstOutputMs = 15.0,
        totalMs = 80.0,
        audioMs = 800.0,
        rms = 0.08,
        textDone = text.length,
        textLen = text.length,
        errorStatus = null,
      )
    }

    override fun cancel() {
      ensureOpen("cancel")
    }

    override fun close() {
      closed.set(true)
    }
  }

  private class FakeRcEnv(
    private val llmBusy: AtomicBoolean,
    private val simulateGpuLeak: Boolean = false,
    private val llmHoldMs: Long = 140L,
    private val ttsSpeakDelayMs: Long = 0L,
  ) : RcEnv {
    val emitted: MutableList<EmittedRecord> = Collections.synchronizedList(ArrayList())
    val openedAsr: MutableList<StrictCloseAsrEngine> = Collections.synchronizedList(ArrayList())
    val openedLlm: MutableList<StrictCloseLlmEngine> = Collections.synchronizedList(ArrayList())
    val openedTts: MutableList<StrictCloseTtsEngine> = Collections.synchronizedList(ArrayList())
    val activeEngineCountsAtLlmOpen: MutableList<Int> = Collections.synchronizedList(ArrayList())
    private val loggerRef = AtomicReference<((String, String) -> Unit)?>(null)
    private val fakeRss = AtomicLong(200_000L)

    override fun openAsr(
      route: BackupRoute,
      skipRoutes: Set<BackupRoute>,
      strict: Boolean?,
      lowPriority: Boolean,
    ): BackupAsrHandle {
      val resolved = if (route == BackupRoute.AUTO) "NPU" else route.name
      val label = if (route == BackupRoute.NPU) "asr_fixed_npu" else "asr_auto"
      val engine = StrictCloseAsrEngine(
        label = label,
        initialRoute = resolved,
        skipRoutes = skipRoutes,
        strictFlag = strict,
        loadMsValue = 120L,
        memoryBytesValue = 96_000_000L,
        llmBusy = llmBusy,
        emitLog = { lvl, line -> loggerRef.get()?.invoke(lvl, line) },
        simulateGpuLeak = simulateGpuLeak,
      )
      openedAsr.add(engine)
      return engine
    }

    override fun openLlm(route: BackupRoute, lowPriority: Boolean): RcLlmHandle {
      val aliveOther = openedAsr.count { !it.isClosed } + openedTts.count { !it.isClosed } + openedLlm.count { !it.isClosed }
      activeEngineCountsAtLlmOpen.add(aliveOther)
      val resolved = if (route == BackupRoute.AUTO) "NPU" else route.name
      val engine = StrictCloseLlmEngine(
        label = "llm_${resolved.lowercase()}",
        actualRoute = resolved,
        loadMsValue = if (resolved == "NPU") 850L else 620L,
        memoryBytesValue = if (resolved == "NPU") 900_000_000L else 850_000_000L,
        llmBusy = llmBusy,
        holdDurationMs = llmHoldMs,
      )
      openedLlm.add(engine)
      return engine
    }

    override fun openTts(
      route: BackupRoute,
      lowPriority: Boolean,
      skipRoutes: Set<BackupRoute>,
    ): RcTtsHandle {
      val resolved = if (route == BackupRoute.AUTO) "GPU" else route.name
      val engine = StrictCloseTtsEngine(
        label = "tts_${resolved.lowercase()}",
        initialRoute = resolved,
        sampleRateValue = 24_000,
        memoryBytesValue = 180_000_000L,
        llmBusy = llmBusy,
        clockNanos = { System.nanoTime() },
        speakDelayMs = ttsSpeakDelayMs,
      )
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
      skinC = 32.0,
      gpuCurMhz = 400,
      memAvailKb = 6_000_000L,
    )

    override fun <T> measureMem(label: String, block: () -> T): Pair<T, BackupMemSample> {
      val before = fakeRss.getAndAdd(1024L)
      val value = block()
      return value to BackupMemSample(
        peakRssKb = before + 4096L,
        settledRssKb = before + 1024L,
        extra = linkedMapOf("label" to label, "before_rss_kb" to before),
      )
    }

    override fun emitResult(tag: String, payload: Map<String, Any?>) {
      emitted.add(EmittedRecord(tag, payload))
    }

    override fun logProgress(line: String) {}

    override fun sleepMs(ms: Long) {
      if (ms > 0L) Thread.sleep(minOf(ms, 20L))
    }

    override fun nowNanos(): Long = System.nanoTime()

    override fun sanitizeError(t: Throwable, context: String): String =
      "$context: ${t.javaClass.simpleName}: ${t.message.orEmpty()}"

    override fun baseMetadata(): Map<String, Any?> = linkedMapOf("vm_rss_peak_kb" to fakeRss.get())

    fun tags(): List<String> = emitted.map { it.tag }

    fun assertAllHandlesClosed() {
      assertTrue("Unclosed ASR handle(s)", openedAsr.all { it.isClosed })
      assertTrue("Unclosed LLM handle(s)", openedLlm.all { it.isClosed })
      assertTrue("Unclosed TTS handle(s)", openedTts.all { it.isClosed })
    }
  }

  private fun sampleClips(): Map<String, BackupClip> = linkedMapOf(
    "clip_00_fox" to BackupClip("clip_00_fox", "The quick brown fox jumps.", FloatArray(32_000)),
    "clip_01_q1" to BackupClip("clip_01_q1", "What time does the train leave?", FloatArray(32_000)),
    "clip_02_q2" to BackupClip("clip_02_q2", "Can you remind Elena Alvarez?", FloatArray(32_000)),
  )

  @Test
  fun rcASkipRoutesGpuPassesStrictCloseAndVerifiesGpuNeverLoaded() {
    val llmBusy = AtomicBoolean(false)
    val env = FakeRcEnv(llmBusy = llmBusy, llmHoldMs = 180L, ttsSpeakDelayMs = 40L)
    val clips = sampleClips()

    val outcome = ReleaseCandidateRunner.runSkipRoutesGpu(
      env = env,
      clipsById = clips,
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "Hello world.",
      concurrentTtsText = "A long enough sentence to overlap with ASR and LLM.",
      restMs = 0L,
      llmSettleMs = 20L,
      ttsDelayAfterAsrMs = 15L,
    )

    assertTrue("Expected emitted=true", outcome.emitted)
    assertEquals(4, outcome.completedParts)
    assertTrue("Unexpected failures: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(true, outcome.summary["gpu_never_loaded_by_asr"])
    assertEquals(0, outcome.summary["gpu_hw_event_count"])
    assertEquals(0, outcome.summary["gpu_log_load_suspect_count"])
    assertTrue("Expected benign skip_routes log line to be captured", (outcome.summary["gpu_log_hit_count"] as Int) > 0)

    val tags = env.tags()
    assertEquals(
      listOf(
        "rc_a_silent_trial_1",
        "rc_a_silent_trial_2",
        "rc_a_speaking_trial_1",
        "rc_a_speaking_trial_2",
        "rc_a_skip_routes_gpu",
      ),
      tags,
    )
    env.assertAllHandlesClosed()
  }

  @Test
  fun rcASkipRoutesGpuDetectsGpuLeak() {
    val llmBusy = AtomicBoolean(false)
    val env = FakeRcEnv(llmBusy = llmBusy, simulateGpuLeak = true, llmHoldMs = 150L)
    val clips = sampleClips()

    val outcome = ReleaseCandidateRunner.runSkipRoutesGpu(
      env = env,
      clipsById = clips,
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "Hello world.",
      concurrentTtsText = "Overlapping speech.",
      restMs = 0L,
      llmSettleMs = 15L,
      ttsDelayAfterAsrMs = 10L,
    )

    assertTrue(outcome.emitted)
    assertFalse("Expected failure when GPU leak occurs", outcome.allAssertionsPassed)
    assertEquals(false, outcome.summary["gpu_never_loaded_by_asr"])
    assertTrue((outcome.summary["gpu_hw_event_count"] as Int) > 0)
    assertTrue((outcome.summary["gpu_log_load_suspect_count"] as Int) > 0)
    env.assertAllHandlesClosed()
  }

  @Test
  fun rcBFixedNpuBusyNeverSwitchesPassesStrictClose() {
    val llmBusy = AtomicBoolean(false)
    val env = FakeRcEnv(llmBusy = llmBusy, llmHoldMs = 140L)
    val clips = sampleClips()

    val outcome = ReleaseCandidateRunner.runFixedNpuBusy(
      env = env,
      qClip = clips.getValue("clip_01_q1"),
      foxClip = clips.getValue("clip_00_fox"),
      promptShort = "short prompt",
      promptGeneral = "general prompt",
      shortTtsText = "Hello world.",
      restMs = 0L,
      llmSettleMs = 20L,
    )

    assertTrue(outcome.emitted)
    assertEquals(2, outcome.completedParts)
    assertTrue("Unexpected failures: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(
      listOf("rc_b_nano_fixed_npu", "rc_b_tts_fixed_npu", "rc_b_fixed_npu_busy"),
      env.tags(),
    )
    @Suppress("UNCHECKED_CAST")
    val nanoSection = outcome.summary["nano_fixed_npu"] as Map<String, Any?>
    assertEquals("NPU", nanoSection["route_after_busy"])
    assertEquals(0, nanoSection["fell_back_event_count"])
    @Suppress("UNCHECKED_CAST")
    val ttsSection = outcome.summary["tts_fixed_npu"] as Map<String, Any?>
    assertEquals("NPU", ttsSection["route_after_busy"])
    assertEquals(0, ttsSection["fell_back_event_count"])
    env.assertAllHandlesClosed()
  }

  @Test
  fun rcCShortVoiceQuestionPassesStrictCloseAndEmitsPerRound() {
    val llmBusy = AtomicBoolean(false)
    val env = FakeRcEnv(llmBusy = llmBusy)
    val clips = sampleClips()

    val outcome = ReleaseCandidateRunner.runShortVoiceQuestion(
      env = env,
      clipsById = clips,
      promptShort = "short prompt",
      shortTtsText = "Hello world.",
      restMs = 0L,
    )

    assertTrue(outcome.emitted)
    assertEquals(2, outcome.completedParts)
    assertTrue("Unexpected failures: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(listOf("rc_c_round_1", "rc_c_round_2", "rc_c_short_voice_question"), env.tags())
    assertNotNull(outcome.summary["all_three_loaded_mem"])
    val r1 = env.emitted.first { it.tag == "rc_c_round_1" }.payload
    assertEquals(0, r1["tts_gap_count"])
    assertEquals(true, r1["tts_coverage_ok"])
    assertEquals(0, r1["tts_false_splits"])
    assertTrue((r1["tts_sentence_count"] as Int) >= 2)
    env.assertAllHandlesClosed()
  }

  @Test
  fun rcDLlmCloseAndLoadNpuAndGpuPassesStrictClose() {
    val llmBusy = AtomicBoolean(false)
    val env = FakeRcEnv(llmBusy = llmBusy)

    val outcome = ReleaseCandidateRunner.runLlmCloseAndLoadNpuAndGpu(
      env = env,
      promptShort = "short prompt",
      restMs = 0L,
    )

    assertTrue(outcome.emitted)
    assertEquals(2, outcome.completedParts)
    assertTrue("Unexpected failures: ${outcome.failures}", outcome.allAssertionsPassed)
    assertEquals(listOf("rc_d_llm_npu", "rc_d_llm_gpu", "rc_d_llm_close_load_npu_gpu"), env.tags())
    assertEquals("Nothing else may be loaded when LLM opens", listOf(0, 0), env.activeEngineCountsAtLlmOpen)
    @Suppress("UNCHECKED_CAST")
    val npuSection = outcome.summary["llm_npu"] as Map<String, Any?>
    @Suppress("UNCHECKED_CAST")
    val gpuSection = outcome.summary["llm_gpu"] as Map<String, Any?>
    assertEquals("NPU", npuSection["loaded_route"])
    assertEquals("GPU", gpuSection["loaded_route"])
    assertTrue((npuSection["load_wall_ms"] as Double) >= 0.0)
    assertTrue((npuSection["close_ms"] as Double) >= 0.0)
    assertTrue((gpuSection["load_wall_ms"] as Double) >= 0.0)
    assertTrue((gpuSection["close_ms"] as Double) >= 0.0)
    env.assertAllHandlesClosed()
  }
}
