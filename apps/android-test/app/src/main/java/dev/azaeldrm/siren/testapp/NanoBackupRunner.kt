// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

/**
 * Pure-Kotlin runner for the N2 lightweight ASR backup suite (GPU swap vs NPU_BUSY + CPU load),
 * shared verbatim between Android instrumentation tests and JVM unit tests.
 *
 * Strictly neutral naming, zero engine SDK imports, zero `org.json` dependency, and privacy-safe
 * telemetry (counts, timings, memory, routes, statuses, safe technical error details, and SHA-256
 * hashes only — never spoken, heard, or generated text).
 */
enum class BackupRoute {
  AUTO,
  NPU,
  GPU,
  CPU,
}

data class BackupHwEvent(
  val type: String,
  val route: String,
  val reason: String?,
  val waitedMs: Double,
  val job: Long,
) {
  fun toMap(): Map<String, Any?> = linkedMapOf(
    "type" to type,
    "route" to route,
    "reason" to reason,
    "waited_ms" to waitedMs,
    "job" to job,
  )
}

data class BackupAsrResult(
  val route: String,
  val routeDetail: String,
  val fellBack: Boolean,
  val fallbackReason: String,
  val hardwareWaitMs: Double,
  val firstOutputMs: Double,
  val totalMs: Double,
  val audioMs: Long,
  val melMs: Double,
  val encodeMs: Double,
  val decodeMs: Double,
  val swapMs: Double,
  val wordHits: Int,
  val wordTotal: Int,
  val wordRecall: Double,
  val heardWordCount: Int,
  val heardCharCount: Int,
  val textSha256: String,
  val errorCode: String? = null,
) {
  fun toMap(clipId: String): Map<String, Any?> {
    val out = linkedMapOf<String, Any?>(
      "clip_id" to clipId,
      "audio_ms" to audioMs,
      "total_ms" to totalMs,
      "first_output_ms" to firstOutputMs,
      "mel_ms" to melMs,
      "encode_ms" to encodeMs,
      "decode_ms" to decodeMs,
      "swap_ms" to swapMs,
      "hardware_wait_ms" to hardwareWaitMs,
      "route" to route,
      "route_detail" to routeDetail,
      "fell_back" to fellBack,
      "word_hits" to wordHits,
      "word_total" to wordTotal,
      "word_recall" to wordRecall,
      "heard_word_count" to heardWordCount,
      "heard_char_count" to heardCharCount,
      "text_sha256" to textSha256,
    )
    if (fallbackReason.isNotEmpty()) out["fallback_reason"] = fallbackReason
    if (errorCode != null) out["error_status"] = errorCode
    return out
  }
}

data class BackupLlmResult(
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
  val tokens: Int,
  val tokensPerSec: Double,
  val firstTokenMs: Double,
  val totalMs: Double,
  val prefillTokens: Int,
  val prefillMs: Double,
  val decodeTokens: Int,
  val decodeMs: Double,
  val hardwareWaitMs: Double,
  val textSha256: String,
  val textLen: Int,
  val errorStatus: String? = null,
) {
  fun toMap(): Map<String, Any?> {
    val out = linkedMapOf<String, Any?>(
      "route" to route,
      "fell_back" to fellBack,
      "tokens" to tokens,
      "tokens_per_sec" to tokensPerSec,
      "first_token_ms" to firstTokenMs,
      "total_ms" to totalMs,
      "prefill_tokens" to prefillTokens,
      "prefill_ms" to prefillMs,
      "decode_tokens" to decodeTokens,
      "decode_ms" to decodeMs,
      "hardware_wait_ms" to hardwareWaitMs,
      "text_sha256" to textSha256,
      "text_len" to textLen,
    )
    if (fallbackReason != null) out["fallback_reason"] = fallbackReason
    if (errorStatus != null) out["error_status"] = errorStatus
    return out
  }
}

data class BackupTtsResult(
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
  val totalMs: Double,
  val audioMs: Double,
  val rms: Double,
  val textDone: Int,
  val textLen: Int,
)

data class BackupClip(
  val id: String,
  val expectedText: String,
  val pcm16k: FloatArray,
)

data class BackupMemSample(
  val peakRssKb: Long,
  val settledRssKb: Long,
  val extra: Map<String, Any?> = emptyMap(),
) {
  fun toMap(): Map<String, Any?> {
    val out = LinkedHashMap<String, Any?>(extra.size + 2)
    out.putAll(extra)
    out["peak_rss_kb"] = peakRssKb
    out["settled_rss_kb"] = settledRssKb
    return out
  }
}

data class BackupThermalSample(
  val waitedCoolS: Double,
  val thermalBefore: Int,
  val thermalAtStart: Int,
  val skinC: Double,
  val gpuCurMhz: Int,
  val memAvailKb: Long,
) {
  fun toMap(): Map<String, Any?> = linkedMapOf(
    "waited_cool_s" to waitedCoolS,
    "thermal_before" to thermalBefore,
    "thermal_at_start" to thermalAtStart,
    "skin_c" to skinC,
    "gpu_cur_mhz" to gpuCurMhz,
    "mem_avail_kb" to memAvailKb,
  )
}

interface BackupAsrHandle : AutoCloseable {
  val route: String
  val initialLoadMs: Long
  val modelMemoryBytes: Long

  fun transcribe(pcm16k: FloatArray, expectedText: String, allowError: Boolean = true): BackupAsrResult
  fun setHardwareListener(listener: ((BackupHwEvent) -> Unit)?)
  fun cancel() {}
  override fun close()
}

interface BackupLlmHandle : AutoCloseable {
  val route: String

  fun generate(
    prompt: String,
    maxTokens: Int,
    allowError: Boolean = true,
    onTokenCount: ((Int) -> Unit)? = null,
  ): BackupLlmResult

  fun cancel()
  override fun close()
}

interface BackupTtsHandle : AutoCloseable {
  val route: String
  val sampleRate: Int

  fun speak(text: String, onChunk: ((Int, Double) -> Unit)? = null): BackupTtsResult
  fun cancel() {}
  override fun close()
}

interface BackupEnv {
  fun openNano(route: BackupRoute): BackupAsrHandle
  fun openTurbo(route: BackupRoute): BackupAsrHandle
  fun openLlm(): BackupLlmHandle
  fun openTtsGpu(): BackupTtsHandle
  fun setAsrLogger(listener: ((level: String, line: String) -> Unit)?)
  fun waitThermalCool(): BackupThermalSample
  fun <T> measureMem(label: String, block: () -> T): Pair<T, BackupMemSample>
  fun emitResult(tag: String, payload: Map<String, Any?>)
  fun logProgress(line: String)
  fun logReturnLine(line: String)
  fun sleepMs(ms: Long)
  fun nowNanos(): Long
  fun sanitizeError(t: Throwable, context: String): String
  fun baseMetadata(): Map<String, Any?>
  fun isLlmWarmNeeded(): Boolean = true
  fun afterSetupCheck(label: String) {}
}

object NanoBackupRunner {
  const val MIN_RMS = 0.005
  const val LLM_START_WAIT_MS = 15_000L
  const val LLM_ALT_MAX_TOKENS = 220
  const val LLM_WITH_TTS_MAX_TOKENS = 240
  const val LLM_WARM_MAX_TOKENS = 64
  const val RETURN_CLIP_ID = "clip_00_fox"

  private val RETURN_LOG_KEYWORDS = listOf(
    "npu_return_check",
    "npu_return",
    "return",
    "reprobe",
    "swap",
    "fallback",
    "npu_busy",
    "route",
  )

  data class TrialSpec(
    val trial: Int,
    val way: String,
    val clipId: String,
  )

  val ALT_SCHEDULE: List<TrialSpec> = listOf(
    TrialSpec(1, "A", "clip_01_q1"),
    TrialSpec(2, "B", "clip_01_q1"),
    TrialSpec(3, "B", "clip_02_q2"),
    TrialSpec(4, "A", "clip_02_q2"),
    TrialSpec(5, "A", "clip_03_q3"),
    TrialSpec(6, "B", "clip_03_q3"),
    TrialSpec(7, "B", "clip_04_q4"),
    TrialSpec(8, "A", "clip_04_q4"),
    TrialSpec(9, "A", "clip_05_q5"),
    TrialSpec(10, "B", "clip_05_q5"),
  )

  val WITH_TTS_SCHEDULE: List<TrialSpec> = listOf(
    TrialSpec(1, "A", "clip_01_q1"),
    TrialSpec(2, "B", "clip_01_q1"),
    TrialSpec(3, "B", "clip_02_q2"),
    TrialSpec(4, "A", "clip_02_q2"),
  )

  const val TURBO_TRIAL_COUNT = 2

  data class RunOutcome(
    val emitted: Boolean,
    val trialCount: Int,
    val expectedTrials: Int,
    val allAssertionsPassed: Boolean,
    val failures: List<String>,
    val fatalError: String?,
    val summary: Map<String, Any?>,
  )

  private data class WayBExecution(
    val part1NpuFailMs: Double,
    val npuAttempt: BackupAsrResult,
    val part2CpuLoadMs: Double,
    val cpuLoadedRoute: String,
    val cpuLoadMs: Long,
    val cpuModelMemoryBytes: Long,
    val part3CpuTranscribeWallMs: Double,
    val part3CpuTranscribeMs: Double,
    val sumPartsMs: Double,
    val endToEndWallMs: Double,
    val cpuResult: BackupAsrResult,
  )

  private data class CloseOutcome(
    val closeMs: Double,
    val mem: Map<String, Any?>,
    val error: String?,
  )

  private data class ReturnCheckOutcome(
    val backOnNpu: Boolean,
    val map: Map<String, Any?>,
  )

  private data class LlmHolderRun(
    val thread: Thread,
    val startedLatch: CountDownLatch,
    val resultRef: AtomicReference<BackupLlmResult?>,
    val errorRef: AtomicReference<String?>,
  )

  // ---------------------------------------------------------------------------
  // Shared internal helpers
  // ---------------------------------------------------------------------------

  private fun median(values: List<Double>): Double {
    if (values.isEmpty()) return 0.0
    val sorted = values.sorted()
    val mid = sorted.size / 2
    return if (sorted.size % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2.0
  }

  private fun mean(values: List<Double>): Double =
    if (values.isEmpty()) 0.0 else values.sum() / values.size.toDouble()

  private fun llmSummaryToMap(r: BackupLlmResult?): Map<String, Any?> {
    if (r == null) {
      return linkedMapOf(
        "route" to "ERROR",
        "fell_back" to true,
        "tokens" to 0,
        "tokens_per_sec" to 0.0,
        "first_token_ms" to -1.0,
        "total_ms" to -1.0,
        "error_status" to "NULL_RESULT",
      )
    }
    return r.toMap()
  }

  private fun closeEnginesSafely(
    tts: BackupTtsHandle?,
    ttsHung: AtomicBoolean,
    asr: BackupAsrHandle?,
    asrHung: AtomicBoolean,
    cpuAsr: BackupAsrHandle?,
    cpuAsrHung: AtomicBoolean,
    llm: BackupLlmHandle?,
    llmHung: AtomicBoolean,
  ) {
    if (cpuAsr != null && !cpuAsrHung.get()) {
      runCatching { cpuAsr.close() }
    }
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

  private fun joinWorkerOrMarkHung(t: Thread?, timeoutMs: Long, hungFlag: AtomicBoolean): Boolean {
    if (t == null) return true
    runCatching { t.join(timeoutMs) }
    if (t.isAlive) {
      hungFlag.set(true)
      return false
    }
    return true
  }

  private fun waitQuietly(latch: CountDownLatch, timeoutMs: Long): Boolean =
    runCatching { latch.await(timeoutMs, TimeUnit.MILLISECONDS) }.getOrDefault(false)

  private fun startLlmHolder(
    env: BackupEnv,
    llm: BackupLlmHandle,
    formattedPrompt: String,
    maxTokens: Int,
    threadName: String,
    label: String,
  ): LlmHolderRun {
    val startedLatch = CountDownLatch(1)
    val resultRef = AtomicReference<BackupLlmResult?>(null)
    val errorRef = AtomicReference<String?>(null)
    val startedNpuFlag = AtomicBoolean(false)
    val thread = Thread({
      try {
        val res = llm.generate(formattedPrompt, maxTokens = maxTokens, allowError = true) { seen ->
          if (seen >= 1 && startedNpuFlag.compareAndSet(false, true)) {
            startedLatch.countDown()
          }
        }
        resultRef.set(res)
      } catch (t: Throwable) {
        errorRef.set(env.sanitizeError(t, label))
      } finally {
        startedLatch.countDown()
      }
    }, threadName)
    thread.start()
    return LlmHolderRun(thread, startedLatch, resultRef, errorRef)
  }

  private fun joinLlmHolder(
    holder: LlmHolderRun,
    llm: BackupLlmHandle,
    llmHung: AtomicBoolean,
  ): BackupLlmResult? {
    runCatching { holder.thread.join(120_000L) }
    if (holder.thread.isAlive) {
      runCatching { llm.cancel() }
      joinWorkerOrMarkHung(holder.thread, 90_000L, llmHung)
    }
    return holder.resultRef.get()
  }

  private fun runAfterFreeReturnCheck(
    env: BackupEnv,
    asr: BackupAsrHandle,
    foxClip: BackupClip,
    memLabel: String,
  ): ReturnCheckOutcome {
    val (ret, retMem) = env.measureMem(memLabel) {
      asr.transcribe(foxClip.pcm16k, foxClip.expectedText, allowError = true)
    }
    val backOnNpu = (ret.route == "NPU" && !ret.fellBack && ret.errorCode == null)
    val out = linkedMapOf<String, Any?>(
      "clip_id" to foxClip.id,
      "back_on_npu" to backOnNpu,
      "route" to ret.route,
      "route_detail" to ret.routeDetail,
      "fell_back" to ret.fellBack,
      "swap_ms" to ret.swapMs,
      "hardware_wait_ms" to ret.hardwareWaitMs,
      "total_ms" to ret.totalMs,
      "word_hits" to ret.wordHits,
      "word_total" to ret.wordTotal,
      "heard_word_count" to ret.heardWordCount,
      "mem" to retMem.toMap(),
    )
    if (ret.fallbackReason.isNotEmpty()) out["fallback_reason"] = ret.fallbackReason
    if (ret.errorCode != null) out["error_status"] = ret.errorCode
    return ReturnCheckOutcome(backOnNpu, out)
  }

  private fun closeAsrMeasured(
    env: BackupEnv,
    asr: BackupAsrHandle,
    memLabel: String,
  ): CloseOutcome {
    var closeMs = 0.0
    var closeError: String? = null
    val (_, closeMem) = env.measureMem(memLabel) {
      val t0 = env.nowNanos()
      runCatching { asr.close() }.onFailure { t ->
        closeError = env.sanitizeError(t, memLabel)
      }
      closeMs = (env.nowNanos() - t0) / 1e6
    }
    return CloseOutcome(closeMs = closeMs, mem = closeMem.toMap(), error = closeError)
  }

  private fun formatProgressLine(
    phase: String,
    trial: Int,
    way: String,
    clipId: String,
    route: String,
    ms: Double,
    backOnNpu: Boolean,
    thermalAtStart: Int,
  ): String = String.format(
    Locale.US,
    "SIREN_N2_PROGRESS: phase=%s trial=%d way=%s clip=%s route=%s ms=%.1f back_on_npu=%s thermal=%d",
    phase,
    trial,
    way,
    clipId,
    route,
    ms,
    backOnNpu,
    thermalAtStart,
  )

  private fun recordLlmAndReturnChecks(
    label: String,
    llmAliveAtAsrStart: Boolean,
    llmHung: AtomicBoolean,
    llmErr: String?,
    llmRes: BackupLlmResult?,
    ret: ReturnCheckOutcome,
    failures: MutableList<String>,
  ) {
    if (!llmAliveAtAsrStart) failures.add("$label: llm_alive_at_asr_start was false")
    if (llmHung.get()) failures.add("$label: LLM thread hung")
    if (llmErr != null) failures.add("$label: LLM error=$llmErr")
    if (llmRes == null) {
      failures.add("$label: LLM result was null")
    } else {
      if (llmRes.route != "NPU") {
        failures.add("$label: LLM route=${llmRes.route} (expected NPU, err=${llmRes.errorStatus})")
      }
      if (llmRes.fellBack) {
        failures.add("$label: LLM fellBack=true (reason=${llmRes.fallbackReason})")
      }
    }
    if (!ret.backOnNpu) {
      failures.add(
        "$label: after_free_npu_return back_on_npu=false " +
          "(route=${ret.map["route"]}, err=${ret.map["error_status"]})",
      )
    }
  }

  private fun recordWayAAsrChecks(
    label: String,
    res: BackupAsrResult,
    failures: MutableList<String>,
  ) {
    if (res.errorCode != null) failures.add("$label: Way A ASR error=${res.errorCode}")
    if (res.route != "GPU") failures.add("$label: Way A ASR route=${res.route} (expected GPU)")
    if (!res.fellBack) failures.add("$label: Way A ASR fellBack=false (expected true)")
    if (res.heardWordCount <= 0) failures.add("$label: Way A ASR heardWordCount=${res.heardWordCount} <= 0")
  }

  private fun recordWayBAsrChecks(
    label: String,
    exec: WayBExecution,
    failures: MutableList<String>,
  ) {
    if (exec.npuAttempt.errorCode != "NPU_BUSY") {
      failures.add("$label: Way B npu_attempt_error=${exec.npuAttempt.errorCode} (expected NPU_BUSY)")
    }
    val cpu = exec.cpuResult
    if (cpu.errorCode != null) failures.add("$label: Way B CPU ASR error=${cpu.errorCode}")
    if (cpu.route != "CPU") failures.add("$label: Way B CPU ASR route=${cpu.route} (expected CPU)")
    if (cpu.fellBack) failures.add("$label: Way B CPU ASR fellBack=true (expected false)")
    if (cpu.heardWordCount <= 0) failures.add("$label: Way B CPU ASR heardWordCount=${cpu.heardWordCount} <= 0")
  }

  // ---------------------------------------------------------------------------
  // Test 1: Alternating Way A (GPU swap) vs Way B (NPU_BUSY + CPU load)
  // ---------------------------------------------------------------------------

  fun runAlternating(
    env: BackupEnv,
    clipsById: Map<String, BackupClip>,
    foxClip: BackupClip,
    promptShort: String,
    promptGeneral: String,
    shortTtsText: String,
    restMs: Long,
    llmSettleMs: Long = 250L,
  ): RunOutcome {
    var llm: BackupLlmHandle? = null
    var tts: BackupTtsHandle? = null
    var activeNano: BackupAsrHandle? = null
    var activeCpu: BackupAsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)
    val cpuHung = AtomicBoolean(false)

    val trialsList = ArrayList<Map<String, Any?>>()
    val failures = ArrayList<String>()
    var emitted = false

    val wayAWaitMs = ArrayList<Double>()
    val wayASwapMs = ArrayList<Double>()
    val wayATotalMs = ArrayList<Double>()
    val wayARecall = ArrayList<Double>()
    val wayAReturnSwapMs = ArrayList<Double>()
    val wayAReturnTotalMs = ArrayList<Double>()
    var wayABackOnNpuCount = 0
    val wayAPeakRssKb = ArrayList<Long>()
    val wayASettledRssKb = ArrayList<Double>()
    val wayALlmTps = ArrayList<Double>()

    val wayBPart1Ms = ArrayList<Double>()
    val wayBPart2Ms = ArrayList<Double>()
    val wayBPart3Ms = ArrayList<Double>()
    val wayBSumPartsMs = ArrayList<Double>()
    val wayBEndToEndMs = ArrayList<Double>()
    val wayBRecall = ArrayList<Double>()
    val wayBReturnSwapMs = ArrayList<Double>()
    val wayBReturnTotalMs = ArrayList<Double>()
    var wayBBackOnNpuCount = 0
    val wayBPeakRssKb = ArrayList<Long>()
    val wayBSettledRssKb = ArrayList<Double>()
    val wayBAfterCpuCloseRssKb = ArrayList<Double>()
    val wayBLlmTps = ArrayList<Double>()

    var llmBaseline: BackupLlmResult? = null
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()

    try {
      // 1. Load LLM (AUTO -> NPU)
      val loadedLlm = env.openLlm()
      llm = loadedLlm
      val llmRoute = loadedLlm.route
      check(llmRoute == "NPU") { "N2 alt setup: LLM must load on NPU (got $llmRoute)" }

      // 2. Load TTS (GPU, lowPriority = true) and warm once
      val loadedTts = env.openTtsGpu()
      tts = loadedTts
      val ttsRoute = loadedTts.route
      check(ttsRoute == "GPU") { "N2 alt setup: TTS must load on GPU (got $ttsRoute)" }
      val ttsWarm = loadedTts.speak(shortTtsText, null)
      check(ttsWarm.route == "GPU") { "N2 alt setup: TTS warm must be GPU (got ${ttsWarm.route})" }

      // 3. Warm LLM once (64 tokens)
      if (env.isLlmWarmNeeded()) {
        val warmRes = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = false)
        check(warmRes.route == "NPU") { "N2 alt setup: LLM warm must be NPU (got ${warmRes.route})" }
        check(!warmRes.fellBack) { "N2 alt setup: LLM warm fellBack must be false" }
        llmBaseline = warmRes
      }

      env.afterSetupCheck("n2_alt")

      for ((idx, spec) in ALT_SCHEDULE.withIndex()) {
        val clip = clipsById.getValue(spec.clipId)
        val thermal = env.waitThermalCool()
        val thermalAtStart = thermal.thermalAtStart
        val trialLabel = "n2_alt_t${spec.trial}_${spec.way}_${spec.clipId}"
        val trialMap = linkedMapOf<String, Any?>(
          "trial" to spec.trial,
          "way" to spec.way,
          "clip_id" to spec.clipId,
          "thermal" to thermal.toMap(),
        )

        if (spec.way == "A") {
          val (nanoAuto, loadMem) = env.measureMem("n2-a-t${spec.trial}-load") {
            env.openNano(BackupRoute.AUTO)
          }
          activeNano = nanoAuto
          // Capture every handle property immediately after open, before any close.
          val loadedRoute = nanoAuto.route
          val loadMs = nanoAuto.initialLoadMs
          val modelMemBytes = nanoAuto.modelMemoryBytes
          if (loadedRoute != "NPU") {
            failures.add("$trialLabel: nanoAuto loaded route=$loadedRoute (expected NPU)")
          }

          val holder = startLlmHolder(
            env,
            loadedLlm,
            promptGeneral,
            LLM_ALT_MAX_TOKENS,
            "n2-alt-t${spec.trial}-llm",
            "${trialLabel}_llm",
          )
          waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
          if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
          val llmAliveAtStart = holder.thread.isAlive

          val (busyRes, busyMem) = env.measureMem("n2-a-t${spec.trial}-busy") {
            nanoAuto.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
          }
          val llmAliveAtEnd = holder.thread.isAlive

          val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)
          if (llmHung.get()) {
            failures.add("$trialLabel: LLM thread hung; aborting remaining trials")
            trialMap["llm_hung"] = true
            trialsList.add(trialMap)
            env.emitResult("n2_alt_trial_${spec.trial}", trialMap)
            break
          }

          val ret = runAfterFreeReturnCheck(env, nanoAuto, foxClip, "n2-a-t${spec.trial}-ret")
          val closeOut = closeAsrMeasured(env, nanoAuto, "n2-a-t${spec.trial}-close")
          activeNano = null

          val restAfterMs = if (idx < ALT_SCHEDULE.lastIndex) restMs else 0L
          trialMap["requested_route"] = BackupRoute.AUTO.name
          trialMap["loaded_route"] = loadedRoute
          trialMap["load_ms"] = loadMs
          trialMap["load_mem"] = loadMem.toMap()
          trialMap["model_memory_bytes"] = modelMemBytes
          trialMap["llm_alive_at_asr_start"] = llmAliveAtStart
          trialMap["llm_alive_at_asr_end"] = llmAliveAtEnd
          trialMap["busy_asr"] = busyRes.toMap(clip.id)
          trialMap["busy_mem"] = busyMem.toMap()
          trialMap["wait_ms"] = busyRes.hardwareWaitMs
          trialMap["swap_ms"] = busyRes.swapMs
          trialMap["total_ms"] = busyRes.totalMs
          trialMap["words_hits"] = busyRes.wordHits
          trialMap["words_total"] = busyRes.wordTotal
          trialMap["heard_word_count"] = busyRes.heardWordCount
          trialMap["word_recall"] = busyRes.wordRecall
          trialMap["llm"] = llmSummaryToMap(llmRes)
          trialMap["after_free_npu_return"] = ret.map
          trialMap["close_ms"] = closeOut.closeMs
          trialMap["after_close_mem"] = closeOut.mem
          if (closeOut.error != null) trialMap["close_error"] = closeOut.error
          trialMap["rest_after_ms"] = restAfterMs

          trialsList.add(trialMap)

          wayAWaitMs.add(busyRes.hardwareWaitMs)
          wayASwapMs.add(busyRes.swapMs)
          wayATotalMs.add(busyRes.totalMs)
          wayARecall.add(busyRes.wordRecall)
          wayAReturnSwapMs.add((ret.map["swap_ms"] as Number).toDouble())
          wayAReturnTotalMs.add((ret.map["total_ms"] as Number).toDouble())
          if (ret.backOnNpu) wayABackOnNpuCount++
          wayAPeakRssKb.add(busyMem.peakRssKb)
          wayASettledRssKb.add(busyMem.settledRssKb.toDouble())
          if (llmRes != null && llmRes.tokensPerSec > 0.0) wayALlmTps.add(llmRes.tokensPerSec)

          recordWayAAsrChecks(trialLabel, busyRes, failures)
          recordLlmAndReturnChecks(trialLabel, llmAliveAtStart, llmHung, holder.errorRef.get(), llmRes, ret, failures)
          env.logProgress(formatProgressLine("alt", spec.trial, "A", clip.id, busyRes.route, busyRes.totalMs, ret.backOnNpu, thermalAtStart))

          // Persist trial immediately before resting or starting the next trial.
          env.emitResult("n2_alt_trial_${spec.trial}", trialMap)

          if (restAfterMs > 0L) env.sleepMs(restAfterMs)
        } else {
          val (nanoNpu, loadNpuMem) = env.measureMem("n2-b-t${spec.trial}-load-npu") {
            env.openNano(BackupRoute.NPU)
          }
          activeNano = nanoNpu
          // Capture every handle property immediately after open, before any close.
          val loadedRoute = nanoNpu.route
          val loadMs = nanoNpu.initialLoadMs
          val modelMemBytes = nanoNpu.modelMemoryBytes
          if (loadedRoute != "NPU") {
            failures.add("$trialLabel: nanoNpu loaded route=$loadedRoute (expected NPU)")
          }

          val holder = startLlmHolder(
            env,
            loadedLlm,
            promptGeneral,
            LLM_ALT_MAX_TOKENS,
            "n2-alt-t${spec.trial}-llm",
            "${trialLabel}_llm",
          )
          waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
          if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
          val llmAliveAtStart = holder.thread.isAlive

          val (exec, busyMem) = env.measureMem("n2-b-t${spec.trial}-busy") {
            val t0 = env.nowNanos()
            val npuRes = nanoNpu.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
            val t1 = env.nowNanos()
            val part1Ms = (t1 - t0) / 1e6

            val t2 = env.nowNanos()
            val nanoCpu = env.openNano(BackupRoute.CPU)
            activeCpu = nanoCpu
            // Capture every CPU handle property immediately after open, before transcribe or close.
            val cpuLoadedRoute = nanoCpu.route
            val cpuLoadMs = nanoCpu.initialLoadMs
            val cpuModelMemBytes = nanoCpu.modelMemoryBytes
            val t3 = env.nowNanos()
            val cpuRes = nanoCpu.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
            val t4 = env.nowNanos()

            val part2Ms = (t3 - t2) / 1e6
            val part3WallMs = (t4 - t3) / 1e6
            WayBExecution(
              part1NpuFailMs = part1Ms,
              npuAttempt = npuRes,
              part2CpuLoadMs = part2Ms,
              cpuLoadedRoute = cpuLoadedRoute,
              cpuLoadMs = cpuLoadMs,
              cpuModelMemoryBytes = cpuModelMemBytes,
              part3CpuTranscribeWallMs = part3WallMs,
              part3CpuTranscribeMs = cpuRes.totalMs,
              sumPartsMs = part1Ms + part2Ms + part3WallMs,
              endToEndWallMs = (t4 - t0) / 1e6,
              cpuResult = cpuRes,
            )
          }
          val llmAliveAtEnd = holder.thread.isAlive

          var cpuCloseMs = 0.0
          var afterCpuCloseMem: Map<String, Any?> = emptyMap()
          var cpuCloseError: String? = null
          var cpuSettledRssKb: Double? = null
          val cpuToClose = activeCpu
          if (cpuToClose != null) {
            val closeOut = closeAsrMeasured(env, cpuToClose, "n2-b-t${spec.trial}-cpu-close")
            cpuCloseMs = closeOut.closeMs
            afterCpuCloseMem = closeOut.mem
            cpuCloseError = closeOut.error
            cpuSettledRssKb = (closeOut.mem["settled_rss_kb"] as? Number)?.toDouble()
            activeCpu = null
          }

          val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)
          if (llmHung.get()) {
            failures.add("$trialLabel: LLM thread hung; aborting remaining trials")
            trialMap["llm_hung"] = true
            trialsList.add(trialMap)
            env.emitResult("n2_alt_trial_${spec.trial}", trialMap)
            break
          }

          val ret = runAfterFreeReturnCheck(env, nanoNpu, foxClip, "n2-b-t${spec.trial}-ret")
          val closeOut = closeAsrMeasured(env, nanoNpu, "n2-b-t${spec.trial}-close")
          activeNano = null

          val restAfterMs = if (idx < ALT_SCHEDULE.lastIndex) restMs else 0L
          trialMap["requested_route"] = BackupRoute.NPU.name
          trialMap["loaded_route"] = loadedRoute
          trialMap["load_ms"] = loadMs
          trialMap["load_npu_mem"] = loadNpuMem.toMap()
          trialMap["model_memory_bytes"] = modelMemBytes
          trialMap["llm_alive_at_asr_start"] = llmAliveAtStart
          trialMap["llm_alive_at_asr_end"] = llmAliveAtEnd
          trialMap["busy_peak_and_settled_mem"] = busyMem.toMap()
          trialMap["part1_npu_fail_ms"] = exec.part1NpuFailMs
          trialMap["npu_attempt_error"] = exec.npuAttempt.errorCode
          trialMap["npu_attempt"] = exec.npuAttempt.toMap(clip.id)
          trialMap["part2_cpu_load_ms"] = exec.part2CpuLoadMs
          trialMap["cpu_loaded_route"] = exec.cpuLoadedRoute
          trialMap["cpu_load_ms"] = exec.cpuLoadMs
          trialMap["cpu_model_memory_bytes"] = exec.cpuModelMemoryBytes
          trialMap["part3_cpu_transcribe_wall_ms"] = exec.part3CpuTranscribeWallMs
          trialMap["part3_cpu_transcribe_ms"] = exec.part3CpuTranscribeMs
          trialMap["sum_parts_ms"] = exec.sumPartsMs
          trialMap["end_to_end_wall_ms"] = exec.endToEndWallMs
          trialMap["busy_asr"] = exec.cpuResult.toMap(clip.id)
          trialMap["words_hits"] = exec.cpuResult.wordHits
          trialMap["words_total"] = exec.cpuResult.wordTotal
          trialMap["heard_word_count"] = exec.cpuResult.heardWordCount
          trialMap["word_recall"] = exec.cpuResult.wordRecall
          trialMap["cpu_close_ms"] = cpuCloseMs
          trialMap["after_cpu_close_mem"] = afterCpuCloseMem
          if (cpuCloseError != null) trialMap["cpu_close_error"] = cpuCloseError
          trialMap["llm"] = llmSummaryToMap(llmRes)
          trialMap["after_free_npu_return"] = ret.map
          trialMap["close_ms"] = closeOut.closeMs
          trialMap["after_close_mem"] = closeOut.mem
          if (closeOut.error != null) trialMap["close_error"] = closeOut.error
          trialMap["rest_after_ms"] = restAfterMs

          trialsList.add(trialMap)

          wayBPart1Ms.add(exec.part1NpuFailMs)
          wayBPart2Ms.add(exec.part2CpuLoadMs)
          wayBPart3Ms.add(exec.part3CpuTranscribeMs)
          wayBSumPartsMs.add(exec.sumPartsMs)
          wayBEndToEndMs.add(exec.endToEndWallMs)
          wayBRecall.add(exec.cpuResult.wordRecall)
          wayBReturnSwapMs.add((ret.map["swap_ms"] as Number).toDouble())
          wayBReturnTotalMs.add((ret.map["total_ms"] as Number).toDouble())
          if (ret.backOnNpu) wayBBackOnNpuCount++
          wayBPeakRssKb.add(busyMem.peakRssKb)
          wayBSettledRssKb.add(busyMem.settledRssKb.toDouble())
          if (cpuSettledRssKb != null) wayBAfterCpuCloseRssKb.add(cpuSettledRssKb)
          if (llmRes != null && llmRes.tokensPerSec > 0.0) wayBLlmTps.add(llmRes.tokensPerSec)

          recordWayBAsrChecks(trialLabel, exec, failures)
          recordLlmAndReturnChecks(trialLabel, llmAliveAtStart, llmHung, holder.errorRef.get(), llmRes, ret, failures)
          env.logProgress(formatProgressLine("alt", spec.trial, "B", clip.id, exec.cpuResult.route, exec.sumPartsMs, ret.backOnNpu, thermalAtStart))

          // Persist trial immediately before resting or starting the next trial.
          env.emitResult("n2_alt_trial_${spec.trial}", trialMap)

          if (restAfterMs > 0L) env.sleepMs(restAfterMs)
        }
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "n2_alt_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      closeEnginesSafely(tts, ttsHung, activeNano, asrHung, activeCpu, cpuHung, llm, llmHung)
      val wayASummary = linkedMapOf<String, Any?>(
        "trial_count" to wayATotalMs.size,
        "wait_ms_median" to median(wayAWaitMs),
        "wait_ms_mean" to mean(wayAWaitMs),
        "swap_ms_median" to median(wayASwapMs),
        "swap_ms_mean" to mean(wayASwapMs),
        "total_ms_median" to median(wayATotalMs),
        "total_ms_mean" to mean(wayATotalMs),
        "word_recall_median" to median(wayARecall),
        "word_recall_mean" to mean(wayARecall),
        "return_swap_ms_median" to median(wayAReturnSwapMs),
        "return_swap_ms_mean" to mean(wayAReturnSwapMs),
        "return_total_ms_median" to median(wayAReturnTotalMs),
        "return_total_ms_mean" to mean(wayAReturnTotalMs),
        "return_back_on_npu_count" to wayABackOnNpuCount,
        "peak_rss_kb_max" to (wayAPeakRssKb.maxOrNull() ?: -1L),
        "settled_rss_kb_median" to median(wayASettledRssKb),
        "llm_tokens_per_sec_median" to median(wayALlmTps),
      )

      val wayBSummary = linkedMapOf<String, Any?>(
        "trial_count" to wayBSumPartsMs.size,
        "part1_npu_fail_ms_median" to median(wayBPart1Ms),
        "part1_npu_fail_ms_mean" to mean(wayBPart1Ms),
        "part2_cpu_load_ms_median" to median(wayBPart2Ms),
        "part2_cpu_load_ms_mean" to mean(wayBPart2Ms),
        "part3_cpu_transcribe_ms_median" to median(wayBPart3Ms),
        "part3_cpu_transcribe_ms_mean" to mean(wayBPart3Ms),
        "sum_parts_ms_median" to median(wayBSumPartsMs),
        "sum_parts_ms_mean" to mean(wayBSumPartsMs),
        "end_to_end_wall_ms_median" to median(wayBEndToEndMs),
        "end_to_end_wall_ms_mean" to mean(wayBEndToEndMs),
        "word_recall_median" to median(wayBRecall),
        "word_recall_mean" to mean(wayBRecall),
        "return_swap_ms_median" to median(wayBReturnSwapMs),
        "return_swap_ms_mean" to mean(wayBReturnSwapMs),
        "return_total_ms_median" to median(wayBReturnTotalMs),
        "return_total_ms_mean" to mean(wayBReturnTotalMs),
        "return_back_on_npu_count" to wayBBackOnNpuCount,
        "peak_rss_kb_max" to (wayBPeakRssKb.maxOrNull() ?: -1L),
        "settled_rss_kb_median" to median(wayBSettledRssKb),
        "after_cpu_close_rss_kb_median" to median(wayBAfterCpuCloseRssKb),
        "llm_tokens_per_sec_median" to median(wayBLlmTps),
      )

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["llm_max_tokens"] = LLM_ALT_MAX_TOKENS
      out["llm_baseline_tokens_per_sec"] = llmBaseline?.tokensPerSec ?: -1.0
      out["llm_baseline"] = llmSummaryToMap(llmBaseline)
      out["trial_count"] = trialsList.size
      out["trials"] = trialsList
      out["way_a_summary"] = wayASummary
      out["way_b_summary"] = wayBSummary
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("n2_nano_backup_alternating", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      trialCount = trialsList.size,
      expectedTrials = ALT_SCHEDULE.size,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }

  // ---------------------------------------------------------------------------
  // Test 2: Way A vs Way B while TTS speaks concurrently on GPU
  // ---------------------------------------------------------------------------

  fun runConcurrentWithTts(
    env: BackupEnv,
    clipsById: Map<String, BackupClip>,
    foxClip: BackupClip,
    promptShort: String,
    promptGeneral: String,
    shortTtsText: String,
    concurrentTtsText: String,
    restMs: Long,
    llmSettleMs: Long = 250L,
    ttsDelayAfterAsrMs: Long = 300L,
  ): RunOutcome {
    var llm: BackupLlmHandle? = null
    var tts: BackupTtsHandle? = null
    var activeNano: BackupAsrHandle? = null
    val activeCpuRef = AtomicReference<BackupAsrHandle?>(null)
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)
    val cpuHung = AtomicBoolean(false)

    val trialsList = ArrayList<Map<String, Any?>>()
    val failures = ArrayList<String>()
    var emitted = false

    var llmBaseline: BackupLlmResult? = null
    var ttsBaselineMap: Map<String, Any?> = emptyMap()
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()

    var wayAGapTotal = 0
    var wayAMaxGapMs = 0.0
    val wayATtsFirstSoundMs = ArrayList<Double>()
    val wayALlmTps = ArrayList<Double>()
    val wayAAsrMs = ArrayList<Double>()
    val wayAPeakRssKb = ArrayList<Long>()
    val wayASettledRssKb = ArrayList<Double>()
    var wayABackOnNpuCount = 0

    var wayBGapTotal = 0
    var wayBMaxGapMs = 0.0
    val wayBTtsFirstSoundMs = ArrayList<Double>()
    val wayBLlmTps = ArrayList<Double>()
    val wayBAsrMs = ArrayList<Double>()
    val wayBPeakRssKb = ArrayList<Long>()
    val wayBSettledRssKb = ArrayList<Double>()
    var wayBBackOnNpuCount = 0

    try {
      // 1. Load LLM (AUTO -> NPU) and warm once
      val loadedLlm = env.openLlm()
      llm = loadedLlm
      val llmRoute = loadedLlm.route
      check(llmRoute == "NPU") { "N2 tts setup: LLM must load on NPU (got $llmRoute)" }
      if (env.isLlmWarmNeeded()) {
        val warmRes = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = false)
        check(warmRes.route == "NPU") { "N2 tts setup: LLM warm must be NPU (got ${warmRes.route})" }
        check(!warmRes.fellBack) { "N2 tts setup: LLM warm fellBack must be false" }
        llmBaseline = warmRes
      }

      // 2. Load TTS (GPU, lowPriority = true), warm once, then 1 baseline speak alone on GPU
      val loadedTts = env.openTtsGpu()
      tts = loadedTts
      val ttsRoute = loadedTts.route
      val ttsSampleRate = loadedTts.sampleRate
      check(ttsRoute == "GPU") { "N2 tts setup: TTS must load on GPU (got $ttsRoute)" }
      val ttsWarm = loadedTts.speak(shortTtsText, null)
      check(ttsWarm.route == "GPU") { "N2 tts setup: TTS warm must be GPU (got ${ttsWarm.route})" }

      val baseGapTracker = GapTracker(ttsSampleRate)
      baseGapTracker.beginUtterance(env.nowNanos() / 1e6)
      val ttsBase = loadedTts.speak(concurrentTtsText) { count, nowMs ->
        baseGapTracker.onChunk(count, nowMs)
      }
      val baseGaps = baseGapTracker.snapshot()
      ttsBaselineMap = linkedMapOf(
        "route" to ttsBase.route,
        "fell_back" to ttsBase.fellBack,
        "first_audio_ms" to baseGaps.firstAudioMs,
        "gap_count" to baseGaps.gapCount,
        "max_gap_ms" to baseGaps.maxGapMs,
        "total_ms" to ttsBase.totalMs,
        "audio_ms" to ttsBase.audioMs,
        "rms" to ttsBase.rms,
        "text_done" to ttsBase.textDone,
        "text_len" to ttsBase.textLen,
        "chunk_count" to baseGaps.chunkCount,
      )
      check(ttsBase.route == "GPU") { "N2 tts setup: TTS baseline must be GPU (got ${ttsBase.route})" }
      check(!ttsBase.fellBack) { "N2 tts setup: TTS baseline fellBack must be false" }

      env.afterSetupCheck("n2_tts")

      for ((idx, spec) in WITH_TTS_SCHEDULE.withIndex()) {
        val clip = clipsById.getValue(spec.clipId)
        val thermal = env.waitThermalCool()
        val thermalAtStart = thermal.thermalAtStart
        val trialLabel = "n2_tts_t${spec.trial}_${spec.way}_${spec.clipId}"
        val requestedRoute = if (spec.way == "A") BackupRoute.AUTO else BackupRoute.NPU

        val (loadedNano, loadMem) = env.measureMem(
          "n2-tts-${spec.way.lowercase(Locale.US)}-t${spec.trial}-load",
        ) {
          env.openNano(requestedRoute)
        }
        activeNano = loadedNano
        // Capture every handle property immediately after open, before any close.
        val loadedRoute = loadedNano.route
        val loadMs = loadedNano.initialLoadMs
        val modelMemBytes = loadedNano.modelMemoryBytes
        if (loadedRoute != "NPU") {
          failures.add("$trialLabel: Nano loaded route=$loadedRoute (expected NPU)")
        }

        val wayAResRef = AtomicReference<BackupAsrResult?>(null)
        val wayBExecRef = AtomicReference<WayBExecution?>(null)
        val asrErrRef = AtomicReference<String?>(null)
        val llmAliveAtAsrStartRef = AtomicBoolean(false)
        val llmAliveAtAsrEndRef = AtomicBoolean(false)
        val llmAliveAtTtsStartRef = AtomicBoolean(false)
        val asrAliveAtTtsStartRef = AtomicBoolean(false)
        val ttsResRef = AtomicReference<BackupTtsResult?>(null)
        val ttsGapRef = AtomicReference<GapSummary?>(null)
        val ttsErrRef = AtomicReference<String?>(null)

        var holderRef: LlmHolderRun? = null

        val (_, burstMem) = env.measureMem("n2-tts-t${spec.trial}-burst") {
          val holder = startLlmHolder(
            env,
            loadedLlm,
            promptGeneral,
            LLM_WITH_TTS_MAX_TOKENS,
            "n2-tts-t${spec.trial}-llm",
            "${trialLabel}_llm",
          )
          holderRef = holder
          waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
          if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
          llmAliveAtAsrStartRef.set(holder.thread.isAlive)

          val asrThread = Thread({
            try {
              if (spec.way == "A") {
                val res = loadedNano.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
                wayAResRef.set(res)
              } else {
                val t0 = env.nowNanos()
                val npuRes = loadedNano.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
                val t1 = env.nowNanos()
                val part1Ms = (t1 - t0) / 1e6

                val t2 = env.nowNanos()
                val nanoCpu = env.openNano(BackupRoute.CPU)
                activeCpuRef.set(nanoCpu)
                // Capture every CPU handle property immediately after open, before transcribe or close.
                val cpuLoadedRoute = nanoCpu.route
                val cpuLoadMs = nanoCpu.initialLoadMs
                val cpuModelMemBytes = nanoCpu.modelMemoryBytes
                val t3 = env.nowNanos()
                val cpuRes = nanoCpu.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
                val t4 = env.nowNanos()

                val part2Ms = (t3 - t2) / 1e6
                val part3WallMs = (t4 - t3) / 1e6
                wayBExecRef.set(
                  WayBExecution(
                    part1NpuFailMs = part1Ms,
                    npuAttempt = npuRes,
                    part2CpuLoadMs = part2Ms,
                    cpuLoadedRoute = cpuLoadedRoute,
                    cpuLoadMs = cpuLoadMs,
                    cpuModelMemoryBytes = cpuModelMemBytes,
                    part3CpuTranscribeWallMs = part3WallMs,
                    part3CpuTranscribeMs = cpuRes.totalMs,
                    sumPartsMs = part1Ms + part2Ms + part3WallMs,
                    endToEndWallMs = (t4 - t0) / 1e6,
                    cpuResult = cpuRes,
                  ),
                )
              }
            } catch (t: Throwable) {
              asrErrRef.set(env.sanitizeError(t, "${trialLabel}_asr"))
            } finally {
              llmAliveAtAsrEndRef.set(holder.thread.isAlive)
            }
          }, "n2-tts-t${spec.trial}-asr")
          asrThread.start()

          if (ttsDelayAfterAsrMs > 0L) env.sleepMs(ttsDelayAfterAsrMs)
          llmAliveAtTtsStartRef.set(holder.thread.isAlive)
          asrAliveAtTtsStartRef.set(asrThread.isAlive)

          val ttsThread = Thread({
            try {
              val gapTracker = GapTracker(ttsSampleRate)
              gapTracker.beginUtterance(env.nowNanos() / 1e6)
              val out = loadedTts.speak(concurrentTtsText) { count, nowMs ->
                gapTracker.onChunk(count, nowMs)
              }
              ttsGapRef.set(gapTracker.snapshot())
              ttsResRef.set(out)
            } catch (t: Throwable) {
              ttsErrRef.set(env.sanitizeError(t, "${trialLabel}_tts"))
            }
          }, "n2-tts-t${spec.trial}-tts")
          ttsThread.start()

          runCatching { ttsThread.join(180_000L) }
          if (ttsThread.isAlive) {
            runCatching { loadedTts.cancel() }
            joinWorkerOrMarkHung(ttsThread, 90_000L, ttsHung)
          }
          runCatching { asrThread.join(120_000L) }
          if (asrThread.isAlive) {
            runCatching { activeCpuRef.get()?.cancel() }
            runCatching { loadedNano.cancel() }
            joinWorkerOrMarkHung(asrThread, 90_000L, asrHung)
          }
          joinLlmHolder(holder, loadedLlm, llmHung)
        }

        val holder = holderRef
        val llmRes = holder?.resultRef?.get()
        val llmErr = holder?.errorRef?.get()
        val asrErr = asrErrRef.get()
        val ttsErr = ttsErrRef.get()
        val ttsRes = ttsResRef.get()
        val ttsGap = ttsGapRef.get()

        if (ttsHung.get() || asrHung.get() || llmHung.get()) {
          if (asrHung.get()) cpuHung.set(true)
          failures.add("$trialLabel: thread hung (tts=${ttsHung.get()}, asr=${asrHung.get()}, llm=${llmHung.get()}); aborting")
          val hungMap = linkedMapOf<String, Any?>(
            "trial" to spec.trial,
            "way" to spec.way,
            "clip_id" to spec.clipId,
            "thermal" to thermal.toMap(),
            "hung" to true,
          )
          trialsList.add(hungMap)
          env.emitResult("n2_tts_trial_${spec.trial}", hungMap)
          break
        }

        var cpuCloseMs = 0.0
        var afterCpuCloseMem: Map<String, Any?>? = null
        var cpuCloseError: String? = null
        val cpuToClose = activeCpuRef.getAndSet(null)
        if (cpuToClose != null) {
          val closeOut = closeAsrMeasured(env, cpuToClose, "n2-tts-b-t${spec.trial}-cpu-close")
          cpuCloseMs = closeOut.closeMs
          afterCpuCloseMem = closeOut.mem
          cpuCloseError = closeOut.error
        }

        val ret = runAfterFreeReturnCheck(env, loadedNano, foxClip, "n2-tts-t${spec.trial}-ret")
        val closeOut = closeAsrMeasured(env, loadedNano, "n2-tts-t${spec.trial}-close")
        activeNano = null

        val ttsMap: Map<String, Any?> = if (ttsRes != null && ttsGap != null) {
          linkedMapOf(
            "gap_count" to ttsGap.gapCount,
            "max_gap_ms" to ttsGap.maxGapMs,
            "total_gap_ms" to ttsGap.totalGapMs,
            "first_sound_ms" to ttsGap.firstAudioMs,
            "total_ms" to ttsRes.totalMs,
            "audio_ms" to ttsRes.audioMs,
            "route" to ttsRes.route,
            "fell_back" to ttsRes.fellBack,
            "fallback_reason" to ttsRes.fallbackReason,
            "rms" to ttsRes.rms,
            "text_done" to ttsRes.textDone,
            "text_len" to ttsRes.textLen,
            "chunk_count" to ttsGap.chunkCount,
          )
        } else {
          linkedMapOf("error_status" to (ttsErr ?: "NULL_RESULT"))
        }

        val asrMap = LinkedHashMap<String, Any?>()
        val progressRoute: String
        val progressMs: Double

        if (spec.way == "A") {
          val busyRes = wayAResRef.get()
          if (busyRes != null) {
            asrMap["requested_route"] = BackupRoute.AUTO.name
            asrMap["loaded_route"] = loadedRoute
            asrMap["load_ms"] = loadMs
            asrMap["load_mem"] = loadMem.toMap()
            asrMap["model_memory_bytes"] = modelMemBytes
            asrMap["busy_asr"] = busyRes.toMap(clip.id)
            asrMap["wait_ms"] = busyRes.hardwareWaitMs
            asrMap["swap_ms"] = busyRes.swapMs
            asrMap["total_ms"] = busyRes.totalMs
            asrMap["words_hits"] = busyRes.wordHits
            asrMap["words_total"] = busyRes.wordTotal
            asrMap["heard_word_count"] = busyRes.heardWordCount
            asrMap["word_recall"] = busyRes.wordRecall
            recordWayAAsrChecks(trialLabel, busyRes, failures)
            progressRoute = busyRes.route
            progressMs = busyRes.totalMs
            wayAAsrMs.add(busyRes.totalMs)
          } else {
            asrMap["error_status"] = asrErr ?: "NULL_RESULT"
            failures.add("$trialLabel: Way A ASR result null (err=$asrErr)")
            progressRoute = "ERROR"
            progressMs = -1.0
          }
          if (ttsGap != null) {
            wayAGapTotal += ttsGap.gapCount
            if (ttsGap.maxGapMs > wayAMaxGapMs) wayAMaxGapMs = ttsGap.maxGapMs
            wayATtsFirstSoundMs.add(ttsGap.firstAudioMs)
          }
          if (llmRes != null && llmRes.tokensPerSec > 0.0) wayALlmTps.add(llmRes.tokensPerSec)
          wayAPeakRssKb.add(burstMem.peakRssKb)
          wayASettledRssKb.add(burstMem.settledRssKb.toDouble())
          if (ret.backOnNpu) wayABackOnNpuCount++
        } else {
          val exec = wayBExecRef.get()
          if (exec != null) {
            asrMap["requested_route"] = BackupRoute.NPU.name
            asrMap["loaded_route"] = loadedRoute
            asrMap["load_ms"] = loadMs
            asrMap["load_npu_mem"] = loadMem.toMap()
            asrMap["model_memory_bytes"] = modelMemBytes
            asrMap["part1_npu_fail_ms"] = exec.part1NpuFailMs
            asrMap["npu_attempt_error"] = exec.npuAttempt.errorCode
            asrMap["npu_attempt"] = exec.npuAttempt.toMap(clip.id)
            asrMap["part2_cpu_load_ms"] = exec.part2CpuLoadMs
            asrMap["cpu_loaded_route"] = exec.cpuLoadedRoute
            asrMap["cpu_load_ms"] = exec.cpuLoadMs
            asrMap["cpu_model_memory_bytes"] = exec.cpuModelMemoryBytes
            asrMap["part3_cpu_transcribe_wall_ms"] = exec.part3CpuTranscribeWallMs
            asrMap["part3_cpu_transcribe_ms"] = exec.part3CpuTranscribeMs
            asrMap["sum_parts_ms"] = exec.sumPartsMs
            asrMap["end_to_end_wall_ms"] = exec.endToEndWallMs
            asrMap["busy_asr"] = exec.cpuResult.toMap(clip.id)
            asrMap["words_hits"] = exec.cpuResult.wordHits
            asrMap["words_total"] = exec.cpuResult.wordTotal
            asrMap["heard_word_count"] = exec.cpuResult.heardWordCount
            asrMap["word_recall"] = exec.cpuResult.wordRecall
            asrMap["cpu_close_ms"] = cpuCloseMs
            asrMap["after_cpu_close_mem"] = afterCpuCloseMem ?: emptyMap<String, Any?>()
            if (cpuCloseError != null) asrMap["cpu_close_error"] = cpuCloseError
            recordWayBAsrChecks(trialLabel, exec, failures)
            progressRoute = exec.cpuResult.route
            progressMs = exec.sumPartsMs
            wayBAsrMs.add(exec.sumPartsMs)
          } else {
            asrMap["error_status"] = asrErr ?: "NULL_RESULT"
            failures.add("$trialLabel: Way B ASR result null (err=$asrErr)")
            progressRoute = "ERROR"
            progressMs = -1.0
          }
          if (ttsGap != null) {
            wayBGapTotal += ttsGap.gapCount
            if (ttsGap.maxGapMs > wayBMaxGapMs) wayBMaxGapMs = ttsGap.maxGapMs
            wayBTtsFirstSoundMs.add(ttsGap.firstAudioMs)
          }
          if (llmRes != null && llmRes.tokensPerSec > 0.0) wayBLlmTps.add(llmRes.tokensPerSec)
          wayBPeakRssKb.add(burstMem.peakRssKb)
          wayBSettledRssKb.add(burstMem.settledRssKb.toDouble())
          if (ret.backOnNpu) wayBBackOnNpuCount++
        }

        // Overlap & TTS checks (do NOT assert tts_gap_count == 0 — we measure contention!)
        if (!llmAliveAtTtsStartRef.get()) failures.add("$trialLabel: llm_alive_at_tts_start was false")
        if (ttsErr != null) failures.add("$trialLabel: TTS error=$ttsErr")
        if (ttsRes == null) {
          failures.add("$trialLabel: TTS result was null")
        } else {
          if (ttsRes.route != "GPU") failures.add("$trialLabel: TTS route=${ttsRes.route} (expected GPU)")
          if (ttsRes.fellBack) failures.add("$trialLabel: TTS fellBack=true (reason=${ttsRes.fallbackReason})")
          if (ttsRes.rms < MIN_RMS) failures.add("$trialLabel: TTS rms=${ttsRes.rms} < $MIN_RMS")
          if (ttsRes.textDone != ttsRes.textLen) {
            failures.add("$trialLabel: TTS textDone=${ttsRes.textDone} != textLen=${ttsRes.textLen}")
          }
        }
        recordLlmAndReturnChecks(trialLabel, llmAliveAtAsrStartRef.get(), llmHung, llmErr, llmRes, ret, failures)

        val restAfterMs = if (idx < WITH_TTS_SCHEDULE.lastIndex) restMs else 0L
        val trialMap = linkedMapOf<String, Any?>(
          "trial" to spec.trial,
          "way" to spec.way,
          "clip_id" to spec.clipId,
          "thermal" to thermal.toMap(),
          "llm_alive_at_asr_start" to llmAliveAtAsrStartRef.get(),
          "llm_alive_at_asr_end" to llmAliveAtAsrEndRef.get(),
          "llm_alive_at_tts_start" to llmAliveAtTtsStartRef.get(),
          "asr_alive_at_tts_start" to asrAliveAtTtsStartRef.get(),
          "burst_mem" to burstMem.toMap(),
          "tts" to ttsMap,
          "llm" to llmSummaryToMap(llmRes),
          "asr" to asrMap,
          "after_free_npu_return" to ret.map,
          "close_ms" to closeOut.closeMs,
          "after_close_mem" to closeOut.mem,
          "rest_after_ms" to restAfterMs,
        )
        if (closeOut.error != null) trialMap["close_error"] = closeOut.error
        trialsList.add(trialMap)

        env.logProgress(formatProgressLine("with_tts", spec.trial, spec.way, clip.id, progressRoute, progressMs, ret.backOnNpu, thermalAtStart))

        // Persist trial immediately before resting or starting the next trial.
        env.emitResult("n2_tts_trial_${spec.trial}", trialMap)

        if (restAfterMs > 0L) env.sleepMs(restAfterMs)
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "n2_tts_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      closeEnginesSafely(tts, ttsHung, activeNano, asrHung, activeCpuRef.get(), cpuHung, llm, llmHung)

      val wayASummary = linkedMapOf<String, Any?>(
        "trial_count" to wayAPeakRssKb.size,
        "tts_gap_count_total" to wayAGapTotal,
        "tts_max_gap_ms_max" to wayAMaxGapMs,
        "tts_first_sound_ms_median" to median(wayATtsFirstSoundMs),
        "llm_tokens_per_sec_median" to median(wayALlmTps),
        "asr_total_or_sum_ms_median" to median(wayAAsrMs),
        "peak_rss_kb_max" to (wayAPeakRssKb.maxOrNull() ?: -1L),
        "settled_rss_kb_median" to median(wayASettledRssKb),
        "return_back_on_npu_count" to wayABackOnNpuCount,
      )

      val wayBSummary = linkedMapOf<String, Any?>(
        "trial_count" to wayBPeakRssKb.size,
        "tts_gap_count_total" to wayBGapTotal,
        "tts_max_gap_ms_max" to wayBMaxGapMs,
        "tts_first_sound_ms_median" to median(wayBTtsFirstSoundMs),
        "llm_tokens_per_sec_median" to median(wayBLlmTps),
        "asr_total_or_sum_ms_median" to median(wayBAsrMs),
        "peak_rss_kb_max" to (wayBPeakRssKb.maxOrNull() ?: -1L),
        "settled_rss_kb_median" to median(wayBSettledRssKb),
        "return_back_on_npu_count" to wayBBackOnNpuCount,
      )

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["llm_max_tokens"] = LLM_WITH_TTS_MAX_TOKENS
      out["llm_baseline_tokens_per_sec"] = llmBaseline?.tokensPerSec ?: -1.0
      out["llm_baseline"] = llmSummaryToMap(llmBaseline)
      out["tts_baseline"] = ttsBaselineMap
      out["trial_count"] = trialsList.size
      out["trials"] = trialsList
      out["way_a_summary"] = wayASummary
      out["way_b_summary"] = wayBSummary
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("n2_nano_backup_with_tts", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      trialCount = trialsList.size,
      expectedTrials = WITH_TTS_SCHEDULE.size,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }

  // ---------------------------------------------------------------------------
  // Test 3: Turbo 43 s clip while LLM holds NPU (twice with rest), saving npu_return_check
  // ---------------------------------------------------------------------------

  fun runTurboLongReturn(
    env: BackupEnv,
    foxClip: BackupClip,
    longPcm43s: FloatArray,
    promptShort: String,
    promptGeneral: String,
    restMs: Long,
    llmSettleMs: Long = 250L,
  ): RunOutcome {
    val logLock = Any()
    val allNpuReturnCheckLines = ArrayList<String>()
    val allReturnRelatedLines = ArrayList<String>()
    val trialReturnCheckLines = ArrayList<String>()
    val hwEventsLock = Any()
    val allHwEvents = ArrayList<BackupHwEvent>()
    val trialHwEvents = ArrayList<BackupHwEvent>()

    var llm: BackupLlmHandle? = null
    var turbo: BackupAsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val turboHung = AtomicBoolean(false)
    val trialsList = ArrayList<Map<String, Any?>>()
    val failures = ArrayList<String>()
    var llmBaseline: BackupLlmResult? = null
    var turboLoadMs = -1L
    var turboModelMemoryBytes = -1L
    var fatalError: String? = null
    var emitted = false
    var summaryMap: Map<String, Any?> = emptyMap()

    try {
      env.setAsrLogger { level, line ->
        val trimmed = line.trim()
        if (trimmed.isEmpty()) return@setAsrLogger
        val lower = trimmed.lowercase(Locale.US)
        val isReturnCheck = lower.contains("npu_return_check")
        val isRelated = isReturnCheck || RETURN_LOG_KEYWORDS.any { lower.contains(it) }
        if (!isRelated) return@setAsrLogger
        val formatted = "[$level] $trimmed"
        val capped = if (formatted.length > 280) formatted.substring(0, 280) else formatted
        env.logReturnLine(capped)
        synchronized(logLock) {
          if (isReturnCheck) {
            if (allNpuReturnCheckLines.size < 96) allNpuReturnCheckLines.add(capped)
            if (trialReturnCheckLines.size < 64) trialReturnCheckLines.add(capped)
          }
          if (allReturnRelatedLines.size < 128) allReturnRelatedLines.add(capped)
        }
      }

      val loadedLlm = env.openLlm()
      llm = loadedLlm
      val llmRoute = loadedLlm.route
      if (llmRoute != "NPU") {
        failures.add("setup: LLM route=$llmRoute (expected NPU)")
      }
      if (env.isLlmWarmNeeded()) {
        val baseLlm = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = true)
        llmBaseline = baseLlm
        if (baseLlm.route != "NPU" || baseLlm.fellBack || baseLlm.errorStatus != null) {
          failures.add("setup: LLM baseline route=${baseLlm.route} fellBack=${baseLlm.fellBack} err=${baseLlm.errorStatus}")
        }
      }

      val (loadedTurbo, turboLoadMem) = env.measureMem("n2-turbo-load") {
        env.openTurbo(BackupRoute.AUTO)
      }
      turbo = loadedTurbo
      // Capture every handle property immediately after open, before any close.
      val turboRoute = loadedTurbo.route
      turboLoadMs = loadedTurbo.initialLoadMs
      turboModelMemoryBytes = loadedTurbo.modelMemoryBytes
      if (turboRoute != "NPU") {
        failures.add("setup: Turbo initial route=$turboRoute (expected NPU)")
      }
      loadedTurbo.setHardwareListener { ev ->
        synchronized(hwEventsLock) {
          if (allHwEvents.size < 128) allHwEvents.add(ev)
          if (trialHwEvents.size < 64) trialHwEvents.add(ev)
        }
      }

      for (trial in 1..TURBO_TRIAL_COUNT) {
        val trialLabel = "turbo_t$trial"
        val thermal = env.waitThermalCool()
        val thermalAtStart = thermal.thermalAtStart

        synchronized(logLock) { trialReturnCheckLines.clear() }
        synchronized(hwEventsLock) { trialHwEvents.clear() }

        val holder = startLlmHolder(
          env,
          loadedLlm,
          promptGeneral,
          LLM_ALT_MAX_TOKENS,
          "n2-turbo-llm-t$trial",
          "${trialLabel}_llm",
        )
        waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
        if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
        val llmAliveAtStart = holder.thread.isAlive

        val (longRes, longMem) = env.measureMem("n2-turbo-t$trial-43s") {
          loadedTurbo.transcribe(longPcm43s, foxClip.expectedText, allowError = true)
        }
        val llmAliveAtEnd = holder.thread.isAlive
        val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)
        val llmErr = holder.errorRef.get()

        val ret = runAfterFreeReturnCheck(env, loadedTurbo, foxClip, "n2-turbo-t$trial-return")

        val trialLines = synchronized(logLock) { trialReturnCheckLines.toList() }
        var trialReturnedEvents = 0
        val trialHwList = synchronized(hwEventsLock) {
          trialHwEvents.map { ev ->
            if (ev.type == "RETURNED") trialReturnedEvents++
            ev.toMap()
          }
        }

        if (!llmAliveAtStart) failures.add("$trialLabel: llm_alive_at_asr_start was false")
        if (llmHung.get()) failures.add("$trialLabel: LLM thread hung")
        if (llmErr != null) failures.add("$trialLabel: LLM error=$llmErr")
        if (llmRes == null || llmRes.route != "NPU" || llmRes.fellBack) {
          failures.add("$trialLabel: LLM route=${llmRes?.route} fellBack=${llmRes?.fellBack}")
        }
        if (longRes.errorCode != null) failures.add("$trialLabel: long ASR error=${longRes.errorCode}")
        if (longRes.heardWordCount <= 0) failures.add("$trialLabel: long ASR heardWordCount=${longRes.heardWordCount} <= 0")
        if (!ret.backOnNpu) {
          failures.add("$trialLabel: after_free_npu_return back_on_npu=false (route=${ret.map["route"]})")
        }

        val restAfterMs = if (trial < TURBO_TRIAL_COUNT) restMs else 0L
        val trialMap = linkedMapOf<String, Any?>(
          "trial" to trial,
          "thermal" to thermal.toMap(),
          "turbo_load_mem" to if (trial == 1) turboLoadMem.toMap() else null,
          "loaded_route" to turboRoute,
          "llm_alive_at_asr_start" to llmAliveAtStart,
          "llm_alive_at_asr_end" to llmAliveAtEnd,
          "llm" to llmSummaryToMap(llmRes),
          "long_asr" to longRes.toMap("clip_00_fox_43s"),
          "long_mem" to longMem.toMap(),
          "trial_npu_return_check_lines" to trialLines,
          "trial_returned_event_count" to trialReturnedEvents,
          "trial_hardware_events" to trialHwList,
          "after_free_npu_return" to ret.map,
          "rest_after_ms" to restAfterMs,
        )
        trialsList.add(trialMap)

        env.logProgress(formatProgressLine("turbo_43s", trial, "AUTO", "clip_00_fox_43s", longRes.route, longRes.totalMs, ret.backOnNpu, thermalAtStart))

        // Persist trial immediately before resting or starting the next trial.
        env.emitResult("n2_turbo_trial_$trial", trialMap)

        if (restAfterMs > 0L) env.sleepMs(restAfterMs)
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "n2_turbo_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      runCatching { turbo?.setHardwareListener(null) }
      runCatching { env.setAsrLogger(null) }
      closeEnginesSafely(null, AtomicBoolean(false), turbo, turboHung, null, AtomicBoolean(false), llm, llmHung)

      val retCheckLines = synchronized(logLock) { allNpuReturnCheckLines.toList() }
      val relatedLines = synchronized(logLock) { allReturnRelatedLines.toList() }
      var totalReturnedEvents = 0
      val allHwList = synchronized(hwEventsLock) {
        allHwEvents.map { ev ->
          if (ev.type == "RETURNED") totalReturnedEvents++
          ev.toMap()
        }
      }

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["long_audio_samples"] = longPcm43s.size
      out["long_audio_sec"] = longPcm43s.size / 16_000.0
      out["turbo_load_ms"] = turboLoadMs
      out["turbo_model_memory_bytes"] = turboModelMemoryBytes
      out["llm_baseline"] = llmSummaryToMap(llmBaseline)
      out["trial_count"] = trialsList.size
      out["trials"] = trialsList
      out["npu_return_check_line_count"] = retCheckLines.size
      out["npu_return_check_lines"] = retCheckLines
      out["return_related_log_lines"] = relatedLines
      out["returned_event_count"] = totalReturnedEvents
      out["hardware_events"] = allHwList
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("n2_turbo_43s_npu_return", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      trialCount = trialsList.size,
      expectedTrials = TURBO_TRIAL_COUNT,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }
}
