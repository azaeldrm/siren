// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Pure-Kotlin runner for the 0.1.0 release-candidate three-engine test suite (items a-d),
 * shared verbatim between Android instrumentation tests and JVM unit tests.
 *
 * Strictly neutral naming, zero engine SDK imports, zero `org.json` dependency, and privacy-safe
 * telemetry (counts, timings, memory, routes, statuses, safe technical error details, and SHA-256
 * hashes only — never spoken, heard, or generated text).
 */
data class RcTtsResult(
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
  val hardwareWaitMs: Double,
  val firstOutputMs: Double,
  val totalMs: Double,
  val audioMs: Double,
  val rms: Double,
  val textDone: Int,
  val textLen: Int,
  val errorStatus: String? = null,
) {
  fun toBackupTtsResult(): BackupTtsResult = BackupTtsResult(
    route = route,
    fellBack = fellBack,
    fallbackReason = fallbackReason,
    totalMs = totalMs,
    audioMs = audioMs,
    rms = rms,
    textDone = textDone,
    textLen = textLen,
  )

  fun toMap(): Map<String, Any?> {
    val out = linkedMapOf<String, Any?>(
      "route" to route,
      "fell_back" to fellBack,
      "hardware_wait_ms" to hardwareWaitMs,
      "first_output_ms" to firstOutputMs,
      "total_ms" to totalMs,
      "audio_ms" to audioMs,
      "rms" to rms,
      "text_done" to textDone,
      "text_len" to textLen,
    )
    if (fallbackReason != null) out["fallback_reason"] = fallbackReason
    if (errorStatus != null) out["error_status"] = errorStatus
    return out
  }
}

interface RcLlmHandle : BackupLlmHandle {
  val loadMs: Long
  val modelMemoryBytes: Long

  fun reset()

  fun generateStream(
    prompt: String,
    maxTokens: Int,
    resetFirst: Boolean = false,
    allowError: Boolean = true,
    onToken: ((Int, String) -> Boolean)? = null,
  ): BackupLlmResult
}

interface RcTtsHandle : AutoCloseable {
  val route: String
  val sampleRate: Int
  val modelMemoryBytes: Long

  fun setHardwareListener(listener: ((BackupHwEvent) -> Unit)?)

  fun speak(
    text: String,
    allowError: Boolean = false,
    onChunk: ((Int, Double) -> Unit)? = null,
  ): RcTtsResult

  fun cancel() {}
  override fun close()
}

interface RcEnv {
  fun openAsr(
    route: BackupRoute,
    skipRoutes: Set<BackupRoute> = emptySet(),
    strict: Boolean? = null,
    lowPriority: Boolean = true,
  ): BackupAsrHandle

  fun openLlm(
    route: BackupRoute = BackupRoute.AUTO,
    lowPriority: Boolean = true,
  ): RcLlmHandle

  fun openTts(
    route: BackupRoute,
    lowPriority: Boolean = true,
    skipRoutes: Set<BackupRoute> = emptySet(),
  ): RcTtsHandle

  fun setAsrLogger(listener: ((level: String, line: String) -> Unit)?)
  fun waitThermalCool(): BackupThermalSample
  fun <T> measureMem(label: String, block: () -> T): Pair<T, BackupMemSample>
  fun emitResult(tag: String, payload: Map<String, Any?>)
  fun logProgress(line: String)
  fun sleepMs(ms: Long)
  fun nowNanos(): Long
  fun sanitizeError(t: Throwable, context: String): String
  fun baseMetadata(): Map<String, Any?>
  fun isLlmWarmNeeded(): Boolean = true
  fun afterSetupCheck(label: String) {}
}

object ReleaseCandidateRunner {
  const val MIN_RMS = 0.005
  const val LLM_START_WAIT_MS = 15_000L
  const val LLM_WARM_MAX_TOKENS = 64
  const val LLM_SILENT_MAX_TOKENS = 220
  const val LLM_SPEAKING_MAX_TOKENS = 240
  const val LLM_VOICE_Q_MAX_TOKENS = 96
  const val LLM_SANITY_MAX_TOKENS = 32
  const val LLM_SANITY_MIN_TOKENS = 8
  const val RETURN_CLIP_ID = "clip_00_fox"
  const val MAX_LOG_LINES = 64
  const val MAX_LOG_LINE_LEN = 240
  const val MAX_HW_EVENTS = 256

  val QUESTION_CLIP_IDS: List<String> = listOf("clip_01_q1", "clip_02_q2")

  private const val QUEUE_END_SENTINEL = "\u0000__RC_END__\u0000"

  private val GPU_SKIP_CONTEXT_RE = Regex(
    "\\b(skip|skipped|skipping|skip_routes|skiproutes|excluded|excluding|disabled|omitted|ignoring|ignored|never)\\b",
  )
  private val GPU_LOAD_ACTION_RE = Regex(
    "\\b(load|loaded|loading|open|opened|opening|init|initialized|initializing|create|created|probe|probed|probing|select|selected|using|use)\\b",
  )
  private val GPU_SWITCH_PHRASE_RE = Regex(
    "\\b(fallback to gpu|fell back to gpu|swapped to gpu|switched to gpu|running on gpu)\\b",
  )

  private val ROUTE_LOG_KEYWORDS = listOf("swap", "fallback", "return", "cpu", "npu")
  private val MULTI_WS_RE = Regex("\\s+")

  data class RunOutcome(
    val emitted: Boolean,
    val completedParts: Int,
    val expectedParts: Int,
    val allAssertionsPassed: Boolean,
    val failures: List<String>,
    val fatalError: String?,
    val summary: Map<String, Any?>,
  )

  private data class LlmHolderRun(
    val thread: Thread,
    val startedLatch: CountDownLatch,
    val resultRef: AtomicReference<BackupLlmResult?>,
    val errorRef: AtomicReference<String?>,
  )

  private data class CloseOutcome(
    val closeMs: Double,
    val mem: Map<String, Any?>,
    val error: String?,
  )

  private data class ReturnCheckOutcome(
    val backOnNpu: Boolean,
    val result: BackupAsrResult,
    val map: Map<String, Any?>,
  )

  // ---------------------------------------------------------------------------
  // Shared internal helpers
  // ---------------------------------------------------------------------------

  internal fun sanitizeLogLine(raw: String): String {
    val clean = raw
      .replace('\r', ' ')
      .replace('\n', ' ')
      .replace('\t', ' ')
      .trim()
    return if (clean.length > MAX_LOG_LINE_LEN) clean.substring(0, MAX_LOG_LINE_LEN) else clean
  }

  internal fun mentionsGpu(line: String): Boolean {
    val lower = line.lowercase(Locale.US)
    return lower.contains("gpu") ||
      lower.contains("vulkan") ||
      lower.contains("opencl") ||
      lower.contains("adreno")
  }

  internal fun mentionsRoute(line: String): Boolean {
    val lower = line.lowercase(Locale.US)
    return ROUTE_LOG_KEYWORDS.any { lower.contains(it) }
  }

  internal fun isGpuLoadSuspect(line: String): Boolean {
    val lower = line.lowercase(Locale.US)
    if (!mentionsGpu(lower)) return false
    if (GPU_SWITCH_PHRASE_RE.containsMatchIn(lower)) return true
    if (GPU_SKIP_CONTEXT_RE.containsMatchIn(lower) && !GPU_LOAD_ACTION_RE.containsMatchIn(lower)) {
      return false
    }
    if (
      GPU_SKIP_CONTEXT_RE.containsMatchIn(lower) &&
      (lower.contains("skip_routes") || lower.contains("skiproutes") || lower.contains("skipping gpu") || lower.contains("skipped gpu")) &&
      !lower.contains("vulkan") &&
      !lower.contains("opencl") &&
      !lower.contains("adreno") &&
      !lower.contains("loaded") &&
      !lower.contains("opened") &&
      !lower.contains("initialized") &&
      !lower.contains("created")
    ) {
      return false
    }
    return true
  }

  private fun normalizeWs(text: String): String = text.trim().replace(MULTI_WS_RE, " ")

  private fun waitQuietly(latch: CountDownLatch, timeoutMs: Long): Boolean =
    runCatching { latch.await(timeoutMs, TimeUnit.MILLISECONDS) }.getOrDefault(false)

  private fun joinWorkerOrMarkHung(t: Thread?, timeoutMs: Long, hungFlag: AtomicBoolean): Boolean {
    if (t == null) return true
    runCatching { t.join(timeoutMs) }
    if (t.isAlive) {
      hungFlag.set(true)
      return false
    }
    return true
  }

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

  private fun startLlmHolder(
    env: RcEnv,
    llm: RcLlmHandle,
    formattedPrompt: String,
    maxTokens: Int,
    threadName: String,
    label: String,
  ): LlmHolderRun {
    val startedLatch = CountDownLatch(1)
    val resultRef = AtomicReference<BackupLlmResult?>(null)
    val errorRef = AtomicReference<String?>(null)
    val firstSeen = AtomicBoolean(false)
    val thread = Thread({
      try {
        val res = llm.generate(formattedPrompt, maxTokens = maxTokens, allowError = true) { seen ->
          if (seen >= 1 && firstSeen.compareAndSet(false, true)) {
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
    llm: RcLlmHandle,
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
    env: RcEnv,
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
    return ReturnCheckOutcome(backOnNpu, ret, out)
  }

  private fun closeMeasured(
    env: RcEnv,
    closeable: AutoCloseable,
    memLabel: String,
  ): CloseOutcome {
    var closeMs = 0.0
    var closeError: String? = null
    val (_, closeMem) = env.measureMem(memLabel) {
      val t0 = env.nowNanos()
      runCatching { closeable.close() }.onFailure { t ->
        closeError = env.sanitizeError(t, memLabel)
      }
      closeMs = (env.nowNanos() - t0) / 1e6
    }
    return CloseOutcome(closeMs = closeMs, mem = closeMem.toMap(), error = closeError)
  }

  private fun closeSafely(handle: AutoCloseable?, hung: AtomicBoolean) {
    if (handle != null && !hung.get()) {
      runCatching { handle.close() }
    }
  }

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
          "(route=${ret.result.route}, fell_back=${ret.result.fellBack}, err=${ret.result.errorCode})",
      )
    }
  }

  private fun recordCpuFallbackChecks(
    label: String,
    res: BackupAsrResult,
    failures: MutableList<String>,
  ) {
    if (res.errorCode != null) failures.add("$label: busy ASR error=${res.errorCode}")
    if (res.route != "CPU") failures.add("$label: busy ASR route=${res.route} (expected CPU)")
    if (!res.fellBack) failures.add("$label: busy ASR fellBack=false (expected true)")
    if (res.heardWordCount <= 0) failures.add("$label: busy ASR heardWordCount=${res.heardWordCount} <= 0")
  }

  private fun checkGpuAsrResult(res: BackupAsrResult, label: String, hits: MutableList<String>) {
    val detailLower = res.routeDetail.lowercase(Locale.US)
    if (res.route.equals("GPU", ignoreCase = true) || detailLower.contains("gpu") || detailLower.contains("vulkan")) {
      hits.add("$label: route=${res.route} route_detail=${res.routeDetail}")
    }
  }

  private fun <T> snapshotList(lock: Any, items: List<T>, fromIndex: Int = 0): List<T> =
    synchronized(lock) {
      if (fromIndex >= items.size) emptyList() else items.subList(fromIndex, items.size).toList()
    }

  private fun boundedAdd(lock: Any, items: MutableList<String>, value: String, limit: Int = MAX_LOG_LINES) {
    synchronized(lock) {
      if (items.size < limit) items.add(value)
    }
  }

  private fun boundedAddEvent(lock: Any, events: MutableList<BackupHwEvent>, ev: BackupHwEvent) {
    synchronized(lock) {
      if (events.size < MAX_HW_EVENTS) events.add(ev)
    }
  }

  // ---------------------------------------------------------------------------
  // Test (a): ASR AUTO + skipRoutes={GPU} + strict=true (silent + TTS speaking)
  // ---------------------------------------------------------------------------

  fun runSkipRoutesGpu(
    env: RcEnv,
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
    var llm: RcLlmHandle? = null
    var tts: RcTtsHandle? = null
    var asr: BackupAsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)
    val asrHung = AtomicBoolean(false)

    val logLock = Any()
    val gpuLogHits = ArrayList<String>()
    val routeLogLines = ArrayList<String>()
    val hwLock = Any()
    val hwEvents = ArrayList<BackupHwEvent>()
    val gpuAsrResultHits = ArrayList<String>()

    val silentTrials = ArrayList<Map<String, Any?>>()
    val speakingTrials = ArrayList<Map<String, Any?>>()
    val failures = ArrayList<String>()
    var emitted = false
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()

    var llmRoute = ""
    var llmLoadMs = -1L
    var llmMemBytes = -1L
    var ttsRoute = ""
    var ttsSampleRate = -1
    var ttsMemBytes = -1L
    var asrRoute = ""
    var asrLoadMs = -1L
    var asrMemBytes = -1L
    var llmBaseline: BackupLlmResult? = null
    var completedParts = 0
    val expectedParts = QUESTION_CLIP_IDS.size * 2

    try {
      // 1. Load LLM (AUTO -> NPU) and capture properties immediately.
      val loadedLlm = env.openLlm(BackupRoute.AUTO, lowPriority = true)
      llm = loadedLlm
      llmRoute = loadedLlm.route
      llmLoadMs = loadedLlm.loadMs
      llmMemBytes = loadedLlm.modelMemoryBytes
      check(llmRoute == "NPU") { "rc_a setup: LLM must load on NPU (got $llmRoute)" }
      if (env.isLlmWarmNeeded()) {
        val warmRes = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = false)
        check(warmRes.route == "NPU") { "rc_a setup: LLM warm must be NPU (got ${warmRes.route})" }
        check(!warmRes.fellBack) { "rc_a setup: LLM warm fellBack must be false" }
        llmBaseline = warmRes
      }

      // 2. Load TTS (GPU, lowPriority = true), capture properties immediately, and warm once.
      val loadedTts = env.openTts(BackupRoute.GPU, lowPriority = true)
      tts = loadedTts
      ttsRoute = loadedTts.route
      ttsSampleRate = loadedTts.sampleRate
      ttsMemBytes = loadedTts.modelMemoryBytes
      check(ttsRoute == "GPU") { "rc_a setup: TTS must load on GPU (got $ttsRoute)" }
      val ttsWarm = loadedTts.speak(shortTtsText, allowError = false)
      check(ttsWarm.route == "GPU") { "rc_a setup: TTS warm must be GPU (got ${ttsWarm.route})" }

      // 3. Install ASR logger BEFORE loading ASR so load-time GPU logs are captured too.
      env.setAsrLogger { level, line ->
        val sanitized = sanitizeLogLine("$level: $line")
        if (mentionsGpu(sanitized)) {
          boundedAdd(logLock, gpuLogHits, sanitized)
        }
        if (mentionsRoute(sanitized)) {
          boundedAdd(logLock, routeLogLines, sanitized)
        }
      }

      // 4. Load lightweight ASR with AUTO + skipRoutes={GPU} + strict=true + lowPriority=true.
      val loadedAsr = env.openAsr(
        route = BackupRoute.AUTO,
        skipRoutes = setOf(BackupRoute.GPU),
        strict = true,
        lowPriority = true,
      )
      asr = loadedAsr
      asrRoute = loadedAsr.route
      asrLoadMs = loadedAsr.initialLoadMs
      asrMemBytes = loadedAsr.modelMemoryBytes
      check(asrRoute == "NPU") { "rc_a setup: ASR must load on NPU (got $asrRoute)" }
      loadedAsr.setHardwareListener { ev ->
        boundedAddEvent(hwLock, hwEvents, ev)
      }

      env.afterSetupCheck("rc_a")

      // Part (a1): TTS silent (2 trials)
      var aborted = false
      for ((idx, clipId) in QUESTION_CLIP_IDS.withIndex()) {
        val trial = idx + 1
        val clip = clipsById.getValue(clipId)
        val thermal = env.waitThermalCool()
        val label = "rc_a_silent_t${trial}_$clipId"
        val hwStart = synchronized(hwLock) { hwEvents.size }

        val holder = startLlmHolder(
          env,
          loadedLlm,
          promptGeneral,
          LLM_SILENT_MAX_TOKENS,
          "rc-a-s-t$trial-llm",
          "${label}_llm",
        )
        waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
        if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
        val llmAliveAtStart = holder.thread.isAlive

        val (busyRes, busyMem) = env.measureMem("rc-a-s-t$trial-busy") {
          loadedAsr.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
        }
        val llmAliveAtEnd = holder.thread.isAlive
        val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)

        if (llmHung.get()) {
          failures.add("$label: LLM thread hung; aborting remaining trials")
          val hungMap = linkedMapOf<String, Any?>(
            "trial" to trial,
            "mode" to "silent",
            "clip_id" to clipId,
            "thermal" to thermal.toMap(),
            "llm_hung" to true,
          )
          silentTrials.add(hungMap)
          completedParts++
          env.emitResult("rc_a_silent_trial_$trial", hungMap)
          aborted = true
          break
        }

        val ret = runAfterFreeReturnCheck(env, loadedAsr, foxClip, "rc-a-s-t$trial-ret")
        val trialEvents = snapshotList(hwLock, hwEvents, hwStart).map { it.toMap() }
        checkGpuAsrResult(busyRes, "${label}_busy", gpuAsrResultHits)
        checkGpuAsrResult(ret.result, "${label}_ret", gpuAsrResultHits)

        val trialMap = linkedMapOf<String, Any?>(
          "trial" to trial,
          "mode" to "silent",
          "clip_id" to clipId,
          "thermal" to thermal.toMap(),
          "llm_alive_at_asr_start" to llmAliveAtStart,
          "llm_alive_at_asr_end" to llmAliveAtEnd,
          "busy_asr" to busyRes.toMap(clipId),
          "busy_mem" to busyMem.toMap(),
          "llm" to llmSummaryToMap(llmRes),
          "after_free_npu_return" to ret.map,
          "hw_events" to trialEvents,
          "rest_after_ms" to restMs,
        )
        silentTrials.add(trialMap)
        completedParts++

        recordCpuFallbackChecks(label, busyRes, failures)
        recordLlmAndReturnChecks(label, llmAliveAtStart, llmHung, holder.errorRef.get(), llmRes, ret, failures)
        env.logProgress(
          String.format(
            Locale.US,
            "SIREN_RC_PROGRESS: test=a mode=silent trial=%d clip=%s route=%s ms=%.1f back_on_npu=%s thermal=%d",
            trial,
            clipId,
            busyRes.route,
            busyRes.totalMs,
            ret.backOnNpu,
            thermal.thermalAtStart,
          ),
        )
        env.emitResult("rc_a_silent_trial_$trial", trialMap)
        if (restMs > 0L) env.sleepMs(restMs)
      }

      // Part (a2): TTS speaking concurrently on GPU (2 trials)
      if (!aborted) {
        for ((idx, clipId) in QUESTION_CLIP_IDS.withIndex()) {
          val trial = idx + 1
          val clip = clipsById.getValue(clipId)
          val thermal = env.waitThermalCool()
          val label = "rc_a_speak_t${trial}_$clipId"
          val hwStart = synchronized(hwLock) { hwEvents.size }

          val asrResRef = AtomicReference<BackupAsrResult?>(null)
          val asrErrRef = AtomicReference<String?>(null)
          val ttsResRef = AtomicReference<RcTtsResult?>(null)
          val ttsGapRef = AtomicReference<GapSummary?>(null)
          val ttsErrRef = AtomicReference<String?>(null)
          val llmAliveAtAsrStartRef = AtomicBoolean(false)
          val llmAliveAtAsrEndRef = AtomicBoolean(false)
          val llmAliveAtTtsStartRef = AtomicBoolean(false)
          val asrAliveAtTtsStartRef = AtomicBoolean(false)
          var holderRef: LlmHolderRun? = null

          val (_, burstMem) = env.measureMem("rc-a-p-t$trial-burst") {
            val holder = startLlmHolder(
              env,
              loadedLlm,
              promptGeneral,
              LLM_SPEAKING_MAX_TOKENS,
              "rc-a-p-t$trial-llm",
              "${label}_llm",
            )
            holderRef = holder
            waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
            if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
            llmAliveAtAsrStartRef.set(holder.thread.isAlive)

            val asrThread = Thread({
              try {
                asrResRef.set(loadedAsr.transcribe(clip.pcm16k, clip.expectedText, allowError = true))
              } catch (t: Throwable) {
                asrErrRef.set(env.sanitizeError(t, "${label}_asr"))
              } finally {
                llmAliveAtAsrEndRef.set(holder.thread.isAlive)
              }
            }, "rc-a-p-t$trial-asr")
            asrThread.start()

            if (ttsDelayAfterAsrMs > 0L) env.sleepMs(ttsDelayAfterAsrMs)
            llmAliveAtTtsStartRef.set(holder.thread.isAlive)
            asrAliveAtTtsStartRef.set(asrThread.isAlive)

            val ttsThread = Thread({
              try {
                val gapTracker = GapTracker(ttsSampleRate)
                gapTracker.beginUtterance(env.nowNanos() / 1e6)
                val out = loadedTts.speak(concurrentTtsText, allowError = false) { count, nowMs ->
                  gapTracker.onChunk(count, nowMs)
                }
                ttsGapRef.set(gapTracker.snapshot())
                ttsResRef.set(out)
              } catch (t: Throwable) {
                ttsErrRef.set(env.sanitizeError(t, "${label}_tts"))
              }
            }, "rc-a-p-t$trial-tts")
            ttsThread.start()

            runCatching { ttsThread.join(180_000L) }
            if (ttsThread.isAlive) {
              runCatching { loadedTts.cancel() }
              joinWorkerOrMarkHung(ttsThread, 90_000L, ttsHung)
            }
            runCatching { asrThread.join(120_000L) }
            if (asrThread.isAlive) {
              runCatching { loadedAsr.cancel() }
              joinWorkerOrMarkHung(asrThread, 90_000L, asrHung)
            }
            joinLlmHolder(holder, loadedLlm, llmHung)
          }

          val holder = holderRef
          val llmRes = holder?.resultRef?.get()
          val llmErr = holder?.errorRef?.get()
          val busyRes = asrResRef.get()
          val asrErr = asrErrRef.get()
          val ttsRes = ttsResRef.get()
          val ttsGap = ttsGapRef.get()
          val ttsErr = ttsErrRef.get()

          if (ttsHung.get() || asrHung.get() || llmHung.get()) {
            failures.add("$label: thread hung (tts=${ttsHung.get()}, asr=${asrHung.get()}, llm=${llmHung.get()}); aborting")
            val hungMap = linkedMapOf<String, Any?>(
              "trial" to trial,
              "mode" to "speaking",
              "clip_id" to clipId,
              "thermal" to thermal.toMap(),
              "hung" to true,
            )
            speakingTrials.add(hungMap)
            completedParts++
            env.emitResult("rc_a_speaking_trial_$trial", hungMap)
            break
          }

          val ret = runAfterFreeReturnCheck(env, loadedAsr, foxClip, "rc-a-p-t$trial-ret")
          val trialEvents = snapshotList(hwLock, hwEvents, hwStart).map { it.toMap() }
          if (busyRes != null) checkGpuAsrResult(busyRes, "${label}_busy", gpuAsrResultHits)
          checkGpuAsrResult(ret.result, "${label}_ret", gpuAsrResultHits)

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

          val restAfterMs = if (idx < QUESTION_CLIP_IDS.lastIndex) restMs else 0L
          val trialMap = linkedMapOf<String, Any?>(
            "trial" to trial,
            "mode" to "speaking",
            "clip_id" to clipId,
            "thermal" to thermal.toMap(),
            "llm_alive_at_asr_start" to llmAliveAtAsrStartRef.get(),
            "llm_alive_at_asr_end" to llmAliveAtAsrEndRef.get(),
            "llm_alive_at_tts_start" to llmAliveAtTtsStartRef.get(),
            "asr_alive_at_tts_start" to asrAliveAtTtsStartRef.get(),
            "busy_asr" to (busyRes?.toMap(clipId) ?: linkedMapOf("error_status" to (asrErr ?: "NULL_RESULT"))),
            "tts" to ttsMap,
            "llm" to llmSummaryToMap(llmRes),
            "burst_mem" to burstMem.toMap(),
            "after_free_npu_return" to ret.map,
            "hw_events" to trialEvents,
            "rest_after_ms" to restAfterMs,
          )
          speakingTrials.add(trialMap)
          completedParts++

          if (busyRes != null) {
            recordCpuFallbackChecks(label, busyRes, failures)
          } else {
            failures.add("$label: busy ASR result was null (err=$asrErr)")
          }
          if (!llmAliveAtTtsStartRef.get()) failures.add("$label: llm_alive_at_tts_start was false")
          if (ttsErr != null) failures.add("$label: TTS error=$ttsErr")
          if (ttsRes == null) {
            failures.add("$label: TTS result was null")
          } else {
            if (ttsRes.route != "GPU") failures.add("$label: TTS route=${ttsRes.route} (expected GPU)")
            if (ttsRes.fellBack) failures.add("$label: TTS fellBack=true (reason=${ttsRes.fallbackReason})")
            if (ttsRes.rms < MIN_RMS) failures.add("$label: TTS rms=${ttsRes.rms} < $MIN_RMS")
            if (ttsRes.textDone != ttsRes.textLen) {
              failures.add("$label: TTS textDone=${ttsRes.textDone} != textLen=${ttsRes.textLen}")
            }
          }
          recordLlmAndReturnChecks(label, llmAliveAtAsrStartRef.get(), llmHung, llmErr, llmRes, ret, failures)
          env.logProgress(
            String.format(
              Locale.US,
              "SIREN_RC_PROGRESS: test=a mode=speaking trial=%d clip=%s route=%s ms=%.1f tts_gaps=%d back_on_npu=%s thermal=%d",
              trial,
              clipId,
              busyRes?.route ?: "ERROR",
              busyRes?.totalMs ?: -1.0,
              ttsGap?.gapCount ?: -1,
              ret.backOnNpu,
              thermal.thermalAtStart,
            ),
          )
          env.emitResult("rc_a_speaking_trial_$trial", trialMap)
          if (restAfterMs > 0L) env.sleepMs(restAfterMs)
        }
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "rc_a_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      runCatching { env.setAsrLogger(null) }
      closeSafely(asr, asrHung)
      closeSafely(llm, llmHung)
      closeSafely(tts, ttsHung)

      val allEvents = snapshotList(hwLock, hwEvents)
      val gpuHwEvents = allEvents.filter { it.route.equals("GPU", ignoreCase = true) }
      val capturedGpuLogs = snapshotList(logLock, gpuLogHits)
      val capturedRouteLogs = snapshotList(logLock, routeLogLines)
      val gpuLogLoadSuspects = capturedGpuLogs.filter { isGpuLoadSuspect(it) }
      val gpuNeverLoaded =
        gpuHwEvents.isEmpty() && gpuAsrResultHits.isEmpty() && gpuLogLoadSuspects.isEmpty()

      if (gpuHwEvents.isNotEmpty()) {
        failures.add("gpu_never_loaded_by_asr: observed ${gpuHwEvents.size} GPU hardware event(s)")
      }
      if (gpuAsrResultHits.isNotEmpty()) {
        failures.add("gpu_never_loaded_by_asr: GPU route/detail in ASR result(s): ${gpuAsrResultHits.joinToString("; ")}")
      }
      if (gpuLogLoadSuspects.isNotEmpty()) {
        failures.add("gpu_never_loaded_by_asr: GPU backend log suspect(s): ${gpuLogLoadSuspects.size}")
      }

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["llm_loaded_route"] = llmRoute
      out["llm_load_ms"] = llmLoadMs
      out["llm_model_memory_bytes"] = llmMemBytes
      out["llm_baseline"] = llmSummaryToMap(llmBaseline)
      out["tts_loaded_route"] = ttsRoute
      out["tts_sample_rate"] = ttsSampleRate
      out["tts_model_memory_bytes"] = ttsMemBytes
      out["asr_requested_route"] = BackupRoute.AUTO.name
      out["asr_skip_routes"] = listOf(BackupRoute.GPU.name)
      out["asr_strict"] = true
      out["asr_loaded_route"] = asrRoute
      out["asr_load_ms"] = asrLoadMs
      out["asr_model_memory_bytes"] = asrMemBytes
      out["silent_trials"] = silentTrials
      out["speaking_trials"] = speakingTrials
      out["completed_parts"] = completedParts
      out["expected_parts"] = expectedParts
      out["gpu_never_loaded_by_asr"] = gpuNeverLoaded
      out["gpu_hw_event_count"] = gpuHwEvents.size
      out["gpu_hw_events"] = gpuHwEvents.map { it.toMap() }
      out["gpu_asr_result_hits"] = gpuAsrResultHits
      out["gpu_log_hit_count"] = capturedGpuLogs.size
      out["gpu_log_lines"] = capturedGpuLogs
      out["gpu_log_load_suspect_count"] = gpuLogLoadSuspects.size
      out["gpu_log_load_suspects"] = gpuLogLoadSuspects
      out["route_log_lines"] = capturedRouteLogs
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("rc_a_skip_routes_gpu", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      completedParts = completedParts,
      expectedParts = expectedParts,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }

  // ---------------------------------------------------------------------------
  // Test (b): Fixed NPU fails with NPU_BUSY and never switches (ASR + TTS)
  // ---------------------------------------------------------------------------

  fun runFixedNpuBusy(
    env: RcEnv,
    qClip: BackupClip,
    foxClip: BackupClip,
    promptShort: String,
    promptGeneral: String,
    shortTtsText: String,
    restMs: Long,
    llmSettleMs: Long = 250L,
  ): RunOutcome {
    var llm: RcLlmHandle? = null
    var activeAsr: BackupAsrHandle? = null
    var activeTts: RcTtsHandle? = null
    val llmHung = AtomicBoolean(false)

    val failures = ArrayList<String>()
    var emitted = false
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()
    var asrSection: Map<String, Any?> = emptyMap()
    var ttsSection: Map<String, Any?> = emptyMap()
    var llmRoute = ""
    var llmLoadMs = -1L
    var llmMemBytes = -1L
    var completedParts = 0
    val expectedParts = 2

    try {
      // 1. Load LLM (AUTO -> NPU) and warm once.
      val loadedLlm = env.openLlm(BackupRoute.AUTO, lowPriority = true)
      llm = loadedLlm
      llmRoute = loadedLlm.route
      llmLoadMs = loadedLlm.loadMs
      llmMemBytes = loadedLlm.modelMemoryBytes
      check(llmRoute == "NPU") { "rc_b setup: LLM must load on NPU (got $llmRoute)" }
      if (env.isLlmWarmNeeded()) {
        val warmRes = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = false)
        check(warmRes.route == "NPU") { "rc_b setup: LLM warm must be NPU (got ${warmRes.route})" }
        check(!warmRes.fellBack) { "rc_b setup: LLM warm fellBack must be false" }
      }

      // 2. Part (b1): ASR fixed NPU while LLM holds NPU.
      run {
        val thermal = env.waitThermalCool()
        val hwLock = Any()
        val hwEvents = ArrayList<BackupHwEvent>()
        val loadedAsr = env.openAsr(
          route = BackupRoute.NPU,
          skipRoutes = emptySet(),
          strict = null,
          lowPriority = true,
        )
        activeAsr = loadedAsr
        // Capture every handle property immediately after open, before any work or close.
        val initialRoute = loadedAsr.route
        val initialLoadMs = loadedAsr.initialLoadMs
        val modelMemBytes = loadedAsr.modelMemoryBytes
        loadedAsr.setHardwareListener { ev -> boundedAddEvent(hwLock, hwEvents, ev) }
        if (initialRoute != "NPU") {
          failures.add("rc_b_nano_fixed_npu: initial route=$initialRoute (expected NPU)")
        }

        val holder = startLlmHolder(
          env,
          loadedLlm,
          promptGeneral,
          LLM_SILENT_MAX_TOKENS,
          "rc-b-asr-llm",
          "rc_b_asr_llm",
        )
        waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
        if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
        val llmAliveAtBusyCall = holder.thread.isAlive

        val t0 = env.nowNanos()
        val busyRes = loadedAsr.transcribe(qClip.pcm16k, qClip.expectedText, allowError = true)
        val busyWallMs = (env.nowNanos() - t0) / 1e6
        // Safe: handle is still open; capture before close.
        val routeAfterBusy = loadedAsr.route
        val busyEvents = snapshotList(hwLock, hwEvents)

        val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)
        val afterFreeRes = if (!llmHung.get()) {
          loadedAsr.transcribe(foxClip.pcm16k, foxClip.expectedText, allowError = true)
        } else {
          null
        }
        val allEvents = snapshotList(hwLock, hwEvents)
        val fellBackEvents = allEvents.filter { it.type.equals("FELL_BACK", ignoreCase = true) }

        val closeOut = closeMeasured(env, loadedAsr, "rc-b-asr-close")
        activeAsr = null

        val section = linkedMapOf<String, Any?>(
          "thermal" to thermal.toMap(),
          "requested_route" to BackupRoute.NPU.name,
          "initial_route" to initialRoute,
          "initial_load_ms" to initialLoadMs,
          "model_memory_bytes" to modelMemBytes,
          "llm_alive_at_busy_call" to llmAliveAtBusyCall,
          "busy_wall_ms" to busyWallMs,
          "busy_asr" to busyRes.toMap(qClip.id),
          "route_after_busy" to routeAfterBusy,
          "fell_back_event_count" to fellBackEvents.size,
          "busy_hw_events" to busyEvents.map { it.toMap() },
          "hw_events" to allEvents.map { it.toMap() },
          "llm" to llmSummaryToMap(llmRes),
          "after_free_asr" to (afterFreeRes?.toMap(foxClip.id) ?: linkedMapOf("error_status" to "LLM_HUNG")),
          "close_ms" to closeOut.closeMs,
          "after_close_mem" to closeOut.mem,
        )
        if (closeOut.error != null) section["close_error"] = closeOut.error
        asrSection = section
        completedParts++

        if (!llmAliveAtBusyCall) failures.add("rc_b_nano_fixed_npu: llm_alive_at_busy_call was false")
        if (busyRes.errorCode != "NPU_BUSY") {
          failures.add("rc_b_nano_fixed_npu: busy errorCode=${busyRes.errorCode} (expected NPU_BUSY)")
        }
        if (routeAfterBusy != "NPU") {
          failures.add("rc_b_nano_fixed_npu: route_after_busy=$routeAfterBusy (expected NPU)")
        }
        if (fellBackEvents.isNotEmpty()) {
          failures.add("rc_b_nano_fixed_npu: observed ${fellBackEvents.size} FELL_BACK event(s)")
        }
        if (llmHung.get()) {
          failures.add("rc_b_nano_fixed_npu: LLM thread hung")
        } else if (afterFreeRes == null) {
          failures.add("rc_b_nano_fixed_npu: after_free_asr was null")
        } else {
          if (afterFreeRes.errorCode != null) {
            failures.add("rc_b_nano_fixed_npu: after_free errorCode=${afterFreeRes.errorCode}")
          }
          if (afterFreeRes.route != "NPU") {
            failures.add("rc_b_nano_fixed_npu: after_free route=${afterFreeRes.route} (expected NPU)")
          }
          if (afterFreeRes.fellBack) {
            failures.add("rc_b_nano_fixed_npu: after_free fellBack=true")
          }
          if (afterFreeRes.heardWordCount <= 0) {
            failures.add("rc_b_nano_fixed_npu: after_free heardWordCount=${afterFreeRes.heardWordCount} <= 0")
          }
        }
        env.emitResult("rc_b_nano_fixed_npu", section)
      }

      if (!llmHung.get()) {
        if (restMs > 0L) env.sleepMs(restMs)

        // 3. Part (b2): TTS fixed NPU while LLM holds NPU.
        val thermal = env.waitThermalCool()
        val hwLock = Any()
        val hwEvents = ArrayList<BackupHwEvent>()
        val loadedTts = env.openTts(
          route = BackupRoute.NPU,
          lowPriority = true,
          skipRoutes = emptySet(),
        )
        activeTts = loadedTts
        // Capture every handle property immediately after open, before any work or close.
        val initialRoute = loadedTts.route
        val sampleRate = loadedTts.sampleRate
        val modelMemBytes = loadedTts.modelMemoryBytes
        loadedTts.setHardwareListener { ev -> boundedAddEvent(hwLock, hwEvents, ev) }
        if (initialRoute != "NPU") {
          failures.add("rc_b_tts_fixed_npu: initial route=$initialRoute (expected NPU)")
        }

        val holder = startLlmHolder(
          env,
          loadedLlm,
          promptGeneral,
          LLM_SILENT_MAX_TOKENS,
          "rc-b-tts-llm",
          "rc_b_tts_llm",
        )
        waitQuietly(holder.startedLatch, LLM_START_WAIT_MS)
        if (llmSettleMs > 0L) env.sleepMs(llmSettleMs)
        val llmAliveAtBusyCall = holder.thread.isAlive

        val t0 = env.nowNanos()
        val busyRes = loadedTts.speak(shortTtsText, allowError = true)
        val busyWallMs = (env.nowNanos() - t0) / 1e6
        // Safe: handle is still open; capture before close.
        val routeAfterBusy = loadedTts.route
        val busyEvents = snapshotList(hwLock, hwEvents)

        val llmRes = joinLlmHolder(holder, loadedLlm, llmHung)
        val afterFreeRes = if (!llmHung.get()) {
          loadedTts.speak(shortTtsText, allowError = true)
        } else {
          null
        }
        val allEvents = snapshotList(hwLock, hwEvents)
        val fellBackEvents = allEvents.filter { it.type.equals("FELL_BACK", ignoreCase = true) }

        val closeOut = closeMeasured(env, loadedTts, "rc-b-tts-close")
        activeTts = null

        val section = linkedMapOf<String, Any?>(
          "thermal" to thermal.toMap(),
          "requested_route" to BackupRoute.NPU.name,
          "initial_route" to initialRoute,
          "sample_rate" to sampleRate,
          "model_memory_bytes" to modelMemBytes,
          "llm_alive_at_busy_call" to llmAliveAtBusyCall,
          "busy_wall_ms" to busyWallMs,
          "busy_tts" to busyRes.toMap(),
          "route_after_busy" to routeAfterBusy,
          "fell_back_event_count" to fellBackEvents.size,
          "busy_hw_events" to busyEvents.map { it.toMap() },
          "hw_events" to allEvents.map { it.toMap() },
          "llm" to llmSummaryToMap(llmRes),
          "after_free_tts" to (afterFreeRes?.toMap() ?: linkedMapOf("error_status" to "LLM_HUNG")),
          "close_ms" to closeOut.closeMs,
          "after_close_mem" to closeOut.mem,
        )
        if (closeOut.error != null) section["close_error"] = closeOut.error
        ttsSection = section
        completedParts++

        if (!llmAliveAtBusyCall) failures.add("rc_b_tts_fixed_npu: llm_alive_at_busy_call was false")
        if (busyRes.errorStatus != "NPU_BUSY") {
          failures.add("rc_b_tts_fixed_npu: busy errorStatus=${busyRes.errorStatus} (expected NPU_BUSY)")
        }
        if (routeAfterBusy != "NPU") {
          failures.add("rc_b_tts_fixed_npu: route_after_busy=$routeAfterBusy (expected NPU)")
        }
        if (fellBackEvents.isNotEmpty()) {
          failures.add("rc_b_tts_fixed_npu: observed ${fellBackEvents.size} FELL_BACK event(s)")
        }
        if (llmHung.get()) {
          failures.add("rc_b_tts_fixed_npu: LLM thread hung")
        } else if (afterFreeRes == null) {
          failures.add("rc_b_tts_fixed_npu: after_free_tts was null")
        } else {
          if (afterFreeRes.errorStatus != null) {
            failures.add("rc_b_tts_fixed_npu: after_free errorStatus=${afterFreeRes.errorStatus}")
          }
          if (afterFreeRes.route != "NPU") {
            failures.add("rc_b_tts_fixed_npu: after_free route=${afterFreeRes.route} (expected NPU)")
          }
          if (afterFreeRes.fellBack) {
            failures.add("rc_b_tts_fixed_npu: after_free fellBack=true")
          }
          if (afterFreeRes.rms < MIN_RMS) {
            failures.add("rc_b_tts_fixed_npu: after_free rms=${afterFreeRes.rms} < $MIN_RMS")
          }
        }
        env.emitResult("rc_b_tts_fixed_npu", section)
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "rc_b_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      closeSafely(activeAsr, AtomicBoolean(false))
      closeSafely(activeTts, AtomicBoolean(false))
      closeSafely(llm, llmHung)

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["llm_loaded_route"] = llmRoute
      out["llm_load_ms"] = llmLoadMs
      out["llm_model_memory_bytes"] = llmMemBytes
      out["completed_parts"] = completedParts
      out["expected_parts"] = expectedParts
      out["nano_fixed_npu"] = asrSection
      out["tts_fixed_npu"] = ttsSection
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("rc_b_fixed_npu_busy", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      completedParts = completedParts,
      expectedParts = expectedParts,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }

  // ---------------------------------------------------------------------------
  // Test (c): Short voice question (release 0.1.0 three-engine configuration)
  // ---------------------------------------------------------------------------

  fun runShortVoiceQuestion(
    env: RcEnv,
    clipsById: Map<String, BackupClip>,
    promptShort: String,
    shortTtsText: String,
    restMs: Long,
  ): RunOutcome {
    var llm: RcLlmHandle? = null
    var tts: RcTtsHandle? = null
    var asr: BackupAsrHandle? = null
    val llmHung = AtomicBoolean(false)
    val ttsHung = AtomicBoolean(false)

    val rounds = ArrayList<Map<String, Any?>>()
    val failures = ArrayList<String>()
    var emitted = false
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()

    var llmRoute = ""
    var llmLoadMs = -1L
    var llmMemBytes = -1L
    var ttsRoute = ""
    var ttsSampleRate = -1
    var ttsMemBytes = -1L
    var asrRoute = ""
    var asrLoadMs = -1L
    var asrMemBytes = -1L
    var allThreeLoadedMem: Map<String, Any?> = emptyMap()
    var llmBaseline: BackupLlmResult? = null
    val expectedParts = QUESTION_CLIP_IDS.size

    try {
      // Load all three engines in release configuration under memory sampling.
      val (_, loadAllMem) = env.measureMem("rc-c-load-all") {
        val loadedLlm = env.openLlm(BackupRoute.AUTO, lowPriority = true)
        llm = loadedLlm
        llmRoute = loadedLlm.route
        llmLoadMs = loadedLlm.loadMs
        llmMemBytes = loadedLlm.modelMemoryBytes
        check(llmRoute == "NPU") { "rc_c setup: LLM must load on NPU (got $llmRoute)" }

        val loadedTts = env.openTts(BackupRoute.GPU, lowPriority = true)
        tts = loadedTts
        ttsRoute = loadedTts.route
        ttsSampleRate = loadedTts.sampleRate
        ttsMemBytes = loadedTts.modelMemoryBytes
        check(ttsRoute == "GPU") { "rc_c setup: TTS must load on GPU (got $ttsRoute)" }
        val ttsWarm = loadedTts.speak(shortTtsText, allowError = false)
        check(ttsWarm.route == "GPU") { "rc_c setup: TTS warm must be GPU (got ${ttsWarm.route})" }

        val loadedAsr = env.openAsr(
          route = BackupRoute.AUTO,
          skipRoutes = setOf(BackupRoute.GPU),
          strict = true,
          lowPriority = true,
        )
        asr = loadedAsr
        asrRoute = loadedAsr.route
        asrLoadMs = loadedAsr.initialLoadMs
        asrMemBytes = loadedAsr.modelMemoryBytes
        check(asrRoute == "NPU") { "rc_c setup: ASR must load on NPU (got $asrRoute)" }
      }
      allThreeLoadedMem = loadAllMem.toMap()

      val loadedLlm = checkNotNull(llm)
      val loadedTts = checkNotNull(tts)
      val loadedAsr = checkNotNull(asr)

      if (env.isLlmWarmNeeded()) {
        val warmRes = loadedLlm.generate(promptShort, maxTokens = LLM_WARM_MAX_TOKENS, allowError = false)
        check(warmRes.route == "NPU") { "rc_c setup: LLM warm must be NPU (got ${warmRes.route})" }
        check(!warmRes.fellBack) { "rc_c setup: LLM warm fellBack must be false" }
        llmBaseline = warmRes
      }

      env.afterSetupCheck("rc_c")

      for ((idx, clipId) in QUESTION_CLIP_IDS.withIndex()) {
        val round = idx + 1
        val clip = clipsById.getValue(clipId)
        val thermal = env.waitThermalCool()
        val label = "rc_c_round_$round"

        var asrRes: BackupAsrResult? = null
        var asrWallMs = -1.0
        var llmRes: BackupLlmResult? = null
        var llmErr: String? = null
        var ttsErr: String? = null
        var firstSpeakStartNs = -1L
        var firstSoundNs = -1L
        var endOfQuestionNs = -1L
        var gapSnap: GapSummary? = null
        val spokenSentences = ArrayList<String>()
        val segmentMaps = ArrayList<Map<String, Any?>>()
        val rawJoined = StringBuilder()

        val (_, roundMem) = env.measureMem("rc-c-round-$round") {
          val tAsr0 = env.nowNanos()
          val res = loadedAsr.transcribe(clip.pcm16k, clip.expectedText, allowError = true)
          val tAsr1 = env.nowNanos()
          asrRes = res
          asrWallMs = (tAsr1 - tAsr0) / 1e6
          endOfQuestionNs = tAsr1

          val queue = LinkedBlockingQueue<String>()
          val llmResRef = AtomicReference<BackupLlmResult?>(null)
          val llmErrRef = AtomicReference<String?>(null)
          val ttsErrRef = AtomicReference<String?>(null)
          val firstSpeakStartNsRef = AtomicLong(-1L)
          val firstSoundNsRef = AtomicLong(-1L)
          val gapTracker = GapTracker(ttsSampleRate)
          val sentenceIdx = AtomicInteger(0)

          val llmThread = Thread({
            try {
              val chunker = SentenceChunker()
              val raw = loadedLlm.generateStream(
                prompt = promptShort,
                maxTokens = LLM_VOICE_Q_MAX_TOKENS,
                resetFirst = true,
                allowError = true,
              ) { _, piece ->
                synchronized(rawJoined) { rawJoined.append(piece) }
                chunker.feed(piece)?.let { queue.put(it) }
                true
              }
              chunker.flush()?.let { queue.put(it) }
              llmResRef.set(raw)
            } catch (t: Throwable) {
              llmErrRef.set(env.sanitizeError(t, "${label}_llm"))
            } finally {
              queue.put(QUEUE_END_SENTINEL)
            }
          }, "rc-c-r$round-llm")

          val ttsThread = Thread({
            try {
              while (true) {
                val sentence = queue.poll(120L, TimeUnit.SECONDS)
                  ?: error("$label: TTS consumer timed out waiting for sentence")
                if (sentence == QUEUE_END_SENTINEL) break
                val sIdx = sentenceIdx.getAndIncrement()
                val uttStartNs = env.nowNanos()
                if (sIdx == 0) firstSpeakStartNsRef.compareAndSet(-1L, uttStartNs)
                gapTracker.beginUtterance(uttStartNs / 1e6)
                val sr = loadedTts.speak(sentence, allowError = false) { count, nowMs ->
                  firstSoundNsRef.compareAndSet(-1L, env.nowNanos())
                  gapTracker.onChunk(count, nowMs)
                }
                synchronized(spokenSentences) { spokenSentences.add(sentence) }
                synchronized(segmentMaps) {
                  segmentMaps.add(
                    linkedMapOf(
                      "index" to sIdx,
                      "route" to sr.route,
                      "fell_back" to sr.fellBack,
                      "fallback_reason" to sr.fallbackReason,
                      "first_output_ms" to sr.firstOutputMs,
                      "total_ms" to sr.totalMs,
                      "audio_ms" to sr.audioMs,
                      "rms" to sr.rms,
                      "text_done" to sr.textDone,
                      "text_len" to sr.textLen,
                    ),
                  )
                }
              }
            } catch (t: Throwable) {
              ttsErrRef.set(env.sanitizeError(t, "${label}_tts"))
              if (llmThread.isAlive) runCatching { loadedLlm.cancel() }
            }
          }, "rc-c-r$round-tts")

          llmThread.start()
          ttsThread.start()
          runCatching { llmThread.join(180_000L) }
          if (llmThread.isAlive) {
            runCatching { loadedLlm.cancel() }
            joinWorkerOrMarkHung(llmThread, 90_000L, llmHung)
          }
          runCatching { ttsThread.join(180_000L) }
          if (ttsThread.isAlive) {
            runCatching { loadedTts.cancel() }
            ttsThread.interrupt()
            joinWorkerOrMarkHung(ttsThread, 90_000L, ttsHung)
          }

          llmRes = llmResRef.get()
          llmErr = llmErrRef.get()
          ttsErr = ttsErrRef.get()
          firstSpeakStartNs = firstSpeakStartNsRef.get()
          firstSoundNs = firstSoundNsRef.get()
          gapSnap = gapTracker.snapshot()
        }

        val finalGap = gapSnap
        val finalAsr = asrRes
        val finalLlm = llmRes
        val joined = synchronized(rawJoined) { rawJoined.toString() }
        val spokenSnapshot = synchronized(spokenSentences) { spokenSentences.toList() }
        val segSnapshot = synchronized(segmentMaps) { segmentMaps.toList() }
        val coverageOk = spokenSnapshot.isNotEmpty() &&
          normalizeWs(spokenSnapshot.joinToString(" ")) == normalizeWs(joined)
        val falseSplits = SentenceChunker.countFalseBoundarySplits(spokenSnapshot, joined)
        val ttsFirstSoundMs = if (firstSpeakStartNs > 0L && firstSoundNs >= firstSpeakStartNs) {
          (firstSoundNs - firstSpeakStartNs) / 1e6
        } else {
          -1.0
        }
        val endToSoundMs = if (endOfQuestionNs > 0L && firstSoundNs >= endOfQuestionNs) {
          (firstSoundNs - endOfQuestionNs) / 1e6
        } else {
          -1.0
        }

        val restAfterMs = if (idx < QUESTION_CLIP_IDS.lastIndex) restMs else 0L
        val roundMap = linkedMapOf<String, Any?>(
          "round" to round,
          "clip_id" to clipId,
          "thermal" to thermal.toMap(),
          "asr_ms" to (finalAsr?.totalMs ?: -1.0),
          "asr_wall_ms" to asrWallMs,
          "asr" to (finalAsr?.toMap(clipId) ?: linkedMapOf("error_status" to "NULL_RESULT")),
          "llm_first_token_ms" to (finalLlm?.firstTokenMs ?: -1.0),
          "llm_tokens_per_sec" to (finalLlm?.tokensPerSec ?: -1.0),
          "llm" to llmSummaryToMap(finalLlm),
          "tts_first_sound_ms" to ttsFirstSoundMs,
          "end_of_question_to_siren_first_sound_ms" to endToSoundMs,
          "tts_gap_count" to (finalGap?.gapCount ?: -1),
          "tts_max_gap_ms" to (finalGap?.maxGapMs ?: -1.0),
          "tts_total_gap_ms" to (finalGap?.totalGapMs ?: -1.0),
          "tts_chunk_count" to (finalGap?.chunkCount ?: 0),
          "tts_sentence_count" to spokenSnapshot.size,
          "tts_coverage_ok" to coverageOk,
          "tts_false_splits" to falseSplits,
          "tts_segments" to segSnapshot,
          "round_mem" to roundMem.toMap(),
          "rest_after_ms" to restAfterMs,
        )
        if (llmErr != null) roundMap["llm_error"] = llmErr
        if (ttsErr != null) roundMap["tts_error"] = ttsErr
        rounds.add(roundMap)

        if (finalAsr == null) {
          failures.add("$label: ASR result null")
        } else {
          if (finalAsr.errorCode != null) failures.add("$label: ASR error=${finalAsr.errorCode}")
          if (finalAsr.route != "NPU") failures.add("$label: ASR route=${finalAsr.route} (expected NPU)")
          if (finalAsr.fellBack) failures.add("$label: ASR fellBack=true")
          if (finalAsr.heardWordCount <= 0) failures.add("$label: ASR heardWordCount=${finalAsr.heardWordCount} <= 0")
        }
        if (llmHung.get()) failures.add("$label: LLM thread hung")
        if (ttsHung.get()) failures.add("$label: TTS thread hung")
        if (llmErr != null) failures.add("$label: LLM error=$llmErr")
        if (ttsErr != null) failures.add("$label: TTS error=$ttsErr")
        if (finalLlm == null) {
          failures.add("$label: LLM result null")
        } else {
          if (finalLlm.errorStatus != null) failures.add("$label: LLM errorStatus=${finalLlm.errorStatus}")
          if (finalLlm.route != "NPU") failures.add("$label: LLM route=${finalLlm.route} (expected NPU)")
          if (finalLlm.fellBack) failures.add("$label: LLM fellBack=true")
        }
        if (finalGap == null) {
          failures.add("$label: missing gap summary")
        } else if (finalGap.gapCount != 0) {
          failures.add("$label: tts_gap_count=${finalGap.gapCount} (max=${finalGap.maxGapMs} ms)")
        }
        if (firstSoundNs <= 0L) failures.add("$label: never received first TTS audio chunk")
        if (spokenSnapshot.isEmpty()) failures.add("$label: expected at least 1 spoken sentence")
        if (!coverageOk) failures.add("$label: spoken sentences did not cover full generated text")
        if (falseSplits != 0) failures.add("$label: false sentence splits=$falseSplits")
        for (seg in segSnapshot) {
          val sIdx = seg["index"]
          val sRoute = seg["route"]
          val sFellBack = seg["fell_back"] as Boolean
          val sRms = (seg["rms"] as Number).toDouble()
          val sDone = (seg["text_done"] as Number).toInt()
          val sLen = (seg["text_len"] as Number).toInt()
          if (sRoute != "GPU") failures.add("$label seg$sIdx: TTS route=$sRoute (expected GPU)")
          if (sFellBack) failures.add("$label seg$sIdx: TTS fellBack=true")
          if (sRms < MIN_RMS) failures.add("$label seg$sIdx: TTS rms=$sRms < $MIN_RMS")
          if (sDone != sLen) failures.add("$label seg$sIdx: TTS textDone=$sDone != textLen=$sLen")
        }

        env.logProgress(
          String.format(
            Locale.US,
            "SIREN_RC_PROGRESS: test=c round=%d clip=%s asr_ms=%.1f e2s_ms=%.1f gaps=%d sentences=%d thermal=%d",
            round,
            clipId,
            finalAsr?.totalMs ?: -1.0,
            endToSoundMs,
            finalGap?.gapCount ?: -1,
            spokenSnapshot.size,
            thermal.thermalAtStart,
          ),
        )
        env.emitResult("rc_c_round_$round", roundMap)
        if (llmHung.get() || ttsHung.get()) break
        if (restAfterMs > 0L) env.sleepMs(restAfterMs)
      }
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "rc_c_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      closeSafely(asr, AtomicBoolean(false))
      closeSafely(llm, llmHung)
      closeSafely(tts, ttsHung)

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["llm_loaded_route"] = llmRoute
      out["llm_load_ms"] = llmLoadMs
      out["llm_model_memory_bytes"] = llmMemBytes
      out["llm_baseline"] = llmSummaryToMap(llmBaseline)
      out["tts_loaded_route"] = ttsRoute
      out["tts_sample_rate"] = ttsSampleRate
      out["tts_model_memory_bytes"] = ttsMemBytes
      out["asr_requested_route"] = BackupRoute.AUTO.name
      out["asr_skip_routes"] = listOf(BackupRoute.GPU.name)
      out["asr_strict"] = true
      out["asr_loaded_route"] = asrRoute
      out["asr_load_ms"] = asrLoadMs
      out["asr_model_memory_bytes"] = asrMemBytes
      out["all_three_loaded_mem"] = allThreeLoadedMem
      out["completed_parts"] = rounds.size
      out["expected_parts"] = expectedParts
      out["rounds"] = rounds
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("rc_c_short_voice_question", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      completedParts = rounds.size,
      expectedParts = expectedParts,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }

  // ---------------------------------------------------------------------------
  // Test (d): LLM close & load timing on NPU and GPU (nothing else loaded)
  // ---------------------------------------------------------------------------

  fun runLlmCloseAndLoadNpuAndGpu(
    env: RcEnv,
    promptShort: String,
    restMs: Long,
  ): RunOutcome {
    var activeLlm: RcLlmHandle? = null
    val failures = ArrayList<String>()
    var emitted = false
    var fatalError: String? = null
    var summaryMap: Map<String, Any?> = emptyMap()
    var npuSection: Map<String, Any?> = emptyMap()
    var gpuSection: Map<String, Any?> = emptyMap()
    var completedParts = 0
    val expectedParts = 2

    fun runSingleRoute(route: BackupRoute, tag: String, memPrefix: String): Map<String, Any?> {
      val thermal = env.waitThermalCool()
      var loadWallMs = -1.0
      val (loaded, loadMem) = env.measureMem("$memPrefix-load") {
        val t0 = env.nowNanos()
        val handle = env.openLlm(route = route, lowPriority = true)
        loadWallMs = (env.nowNanos() - t0) / 1e6
        handle
      }
      activeLlm = loaded
      // Capture every handle property immediately after open, before any work or close.
      val actualRoute = loaded.route
      val loadMs = loaded.loadMs
      val modelMemBytes = loaded.modelMemoryBytes

      var genRes: BackupLlmResult? = null
      var genErr: String? = null
      try {
        genRes = loaded.generate(promptShort, maxTokens = LLM_SANITY_MAX_TOKENS, allowError = true)
      } catch (t: Throwable) {
        genErr = env.sanitizeError(t, "${tag}_gen")
      }

      val closeOut = closeMeasured(env, loaded, "$memPrefix-close")
      activeLlm = null

      val section = linkedMapOf<String, Any?>(
        "thermal" to thermal.toMap(),
        "requested_route" to route.name,
        "loaded_route" to actualRoute,
        "load_ms" to loadMs,
        "load_wall_ms" to loadWallMs,
        "load_mem" to loadMem.toMap(),
        "model_memory_bytes" to modelMemBytes,
        "sanity_gen" to llmSummaryToMap(genRes),
        "close_ms" to closeOut.closeMs,
        "after_close_mem" to closeOut.mem,
      )
      if (genErr != null) section["gen_error"] = genErr
      if (closeOut.error != null) section["close_error"] = closeOut.error

      if (actualRoute != route.name) {
        failures.add("$tag: loaded_route=$actualRoute (expected ${route.name})")
      }
      if (genErr != null) failures.add("$tag: gen_error=$genErr")
      if (genRes == null) {
        failures.add("$tag: sanity_gen was null")
      } else {
        if (genRes.errorStatus != null) failures.add("$tag: sanity_gen errorStatus=${genRes.errorStatus}")
        if (genRes.route != route.name) {
          failures.add("$tag: sanity_gen route=${genRes.route} (expected ${route.name})")
        }
        if (genRes.fellBack) failures.add("$tag: sanity_gen fellBack=true")
        if (genRes.tokens < LLM_SANITY_MIN_TOKENS) {
          failures.add("$tag: sanity_gen tokens=${genRes.tokens} < $LLM_SANITY_MIN_TOKENS")
        }
      }
      if (closeOut.error != null) failures.add("$tag: close_error=${closeOut.error}")

      env.logProgress(
        String.format(
          Locale.US,
          "SIREN_RC_PROGRESS: test=d route=%s loaded=%s load_wall_ms=%.1f close_ms=%.1f tokens=%d tps=%.1f thermal=%d",
          route.name,
          actualRoute,
          loadWallMs,
          closeOut.closeMs,
          genRes?.tokens ?: -1,
          genRes?.tokensPerSec ?: -1.0,
          thermal.thermalAtStart,
        ),
      )
      env.emitResult(tag, section)
      return section
    }

    try {
      npuSection = runSingleRoute(BackupRoute.NPU, "rc_d_llm_npu", "rc-d-npu")
      completedParts++
      if (restMs > 0L) env.sleepMs(restMs)
      gpuSection = runSingleRoute(BackupRoute.GPU, "rc_d_llm_gpu", "rc-d-gpu")
      completedParts++
    } catch (t: Throwable) {
      val sanitized = env.sanitizeError(t, "rc_d_fatal")
      fatalError = sanitized
      failures.add("fatal: $sanitized")
    } finally {
      closeSafely(activeLlm, AtomicBoolean(false))

      val out = LinkedHashMap<String, Any?>()
      out.putAll(env.baseMetadata())
      out["rest_ms"] = restMs
      out["nothing_else_loaded"] = true
      out["completed_parts"] = completedParts
      out["expected_parts"] = expectedParts
      out["llm_npu"] = npuSection
      out["llm_gpu"] = gpuSection
      out["all_assertions_passed"] = failures.isEmpty()
      out["assertion_failures"] = failures.toList()
      if (fatalError != null) out["fatal_error"] = fatalError

      summaryMap = out
      env.emitResult("rc_d_llm_close_load_npu_gpu", out)
      emitted = true
    }

    return RunOutcome(
      emitted = emitted,
      completedParts = completedParts,
      expectedParts = expectedParts,
      allAssertionsPassed = failures.isEmpty(),
      failures = failures,
      fatalError = fatalError,
      summary = summaryMap,
    )
  }
}
