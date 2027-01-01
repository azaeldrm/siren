// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Context
import android.os.SystemClock
import dev.aegoninfer.aegon.Aegon
import dev.aegoninfer.aegon.AegonChatMessage
import dev.aegoninfer.aegon.AegonChatTemplate
import dev.aegoninfer.aegon.AegonException
import dev.aegoninfer.aegon.AegonOptions
import dev.aegoninfer.aegon.AegonSession
import dev.aegoninfer.aegon.AegonSessionOptions
import dev.aegoninfer.aegon.GenerateOptions
import dev.aegoninfer.aegon.HardwareEvent as AegonHardwareEvent
import dev.aegoninfer.aegon.HardwareListener as AegonHardwareListener
import dev.aegoninfer.aegon.Route as AegonRoute
import dev.azaeldrm.roar.HardwareEvent as RoarHardwareEvent
import dev.azaeldrm.roar.HardwareListener as RoarHardwareListener
import dev.azaeldrm.roar.LogLevel as RoarLogLevel
import dev.azaeldrm.roar.LogListener as RoarLogListener
import dev.azaeldrm.roar.Roar
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.RoarOptions
import dev.azaeldrm.roar.Route as RoarRoute
import dev.azaeldrm.roar.TranscribeOptions
import dev.azaeldrm.siren.ErrorKind as SirenErrorKind
import dev.azaeldrm.siren.HardwareEvent as SirenHardwareEvent
import dev.azaeldrm.siren.HardwareListener as SirenHardwareListener
import dev.azaeldrm.siren.Route as SirenRoute
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.nextJob
import java.io.Closeable
import java.io.File
import java.security.MessageDigest
import kotlin.math.sqrt
import org.json.JSONObject

/**
 * Sole thin adapter isolating direct Siren, Roar, and Aegon SDK imports and calls
 * for the three-engine test suite, aligned to the shared Draft 11 engine contract.
 */

internal enum class EngineRoute {
  AUTO,
  NPU,
  GPU,
  CPU,
}

internal data class EngineHardwareEvent(
  val type: String,
  val route: String,
  val reason: String?,
  val waitedMs: Double,
  val job: Long,
) {
  fun toJson(): JSONObject = JSONObject()
    .put("type", type)
    .put("route", route)
    .put("reason", reason ?: JSONObject.NULL)
    .put("waited_ms", waitedMs)
    .put("job", job)
}

private fun EngineRoute.toSiren(): SirenRoute = when (this) {
  EngineRoute.AUTO -> SirenRoute.AUTO
  EngineRoute.NPU -> SirenRoute.NPU
  EngineRoute.GPU -> SirenRoute.GPU
  EngineRoute.CPU -> SirenRoute.CPU
}

private fun EngineRoute.toRoar(): RoarRoute = when (this) {
  EngineRoute.AUTO -> RoarRoute.AUTO
  EngineRoute.NPU -> RoarRoute.NPU
  EngineRoute.GPU -> RoarRoute.GPU
  EngineRoute.CPU -> RoarRoute.CPU
}

private fun EngineRoute.toAegon(): AegonRoute = when (this) {
  EngineRoute.AUTO -> AegonRoute.AUTO
  EngineRoute.NPU -> AegonRoute.NPU
  EngineRoute.GPU -> AegonRoute.GPU
  EngineRoute.CPU -> AegonRoute.CPU
}

private fun SirenHardwareEvent.toNeutral(): EngineHardwareEvent = EngineHardwareEvent(
  type = type.name,
  route = route.name,
  reason = reason?.name,
  waitedMs = waitedMs,
  job = job,
)

private fun RoarHardwareEvent.toNeutral(): EngineHardwareEvent = EngineHardwareEvent(
  type = type.name,
  route = route.name,
  reason = reason?.name,
  waitedMs = waitedMs,
  job = job,
)

private fun AegonHardwareEvent.toNeutral(): EngineHardwareEvent = EngineHardwareEvent(
  type = type.name,
  route = route.name,
  reason = reason?.name,
  waitedMs = waitedMs,
  job = job,
)

private val ERROR_DETAIL_WS_RE = Regex("\\s+")

private fun safeErrorDetail(raw: String?): String {
  if (raw.isNullOrBlank()) return ""
  val normalized = raw
    .replace('\r', ' ')
    .replace('\n', ' ')
    .replace('\t', ' ')
    .trim()
    .replace(ERROR_DETAIL_WS_RE, " ")
  if (normalized.isEmpty()) return ""
  val capped = if (normalized.length > 180) normalized.substring(0, 180) else normalized
  return " detail=$capped"
}

internal class TtsEngineException(
  val statusName: String,
  val isCancelled: Boolean,
  val detail: String = "",
) : RuntimeException(
  if (detail.isBlank()) "TtsEngineException kind=$statusName" else "TtsEngineException kind=$statusName${safeErrorDetail(detail)}",
)

internal class AsrEngineException(
  val code: String,
  val detail: String = "",
) : RuntimeException(
  if (detail.isBlank()) "AsrEngineException kind=$code" else "AsrEngineException kind=$code${safeErrorDetail(detail)}",
)

internal class LlmEngineException(
  val statusName: String,
  val detail: String = "",
) : RuntimeException(
  if (detail.isBlank()) "LlmEngineException kind=$statusName" else "LlmEngineException kind=$statusName${safeErrorDetail(detail)}",
)

internal fun sanitizeEngineThrowable(t: Throwable, context: String): Throwable = when (t) {
  is AegonException -> AssertionError("$context: AegonException kind=${t.kind.name}${safeErrorDetail(t.detail.ifBlank { t.message })}")
  is SirenException -> AssertionError("$context: SirenException kind=${t.kind.name}${safeErrorDetail(t.detail.ifBlank { t.message })}")
  is RoarException -> AssertionError("$context: RoarException kind=${t.kind.name}${safeErrorDetail(t.detail.ifBlank { t.message })}")
  is LlmEngineException -> AssertionError("$context: AegonException kind=${t.statusName}${safeErrorDetail(t.detail)}")
  is TtsEngineException -> AssertionError("$context: SirenException kind=${t.statusName}${safeErrorDetail(t.detail)}")
  is AsrEngineException -> AssertionError("$context: RoarException kind=${t.code}${safeErrorDetail(t.detail)}")
  is AssertionError -> t
  else -> AssertionError("$context: ${t.javaClass.simpleName}${safeErrorDetail(t.message)}")
}

private fun sha256Utf8Internal(text: String): String {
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

internal data class TtsJobResult(
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
  val hardwareWaitMs: Double,
  val firstOutputMs: Double,
  val firstAudioMs: Double,
  val totalMs: Double,
  val stopped: Boolean,
  val fallbacks: Int,
  val audioMs: Double,
  val samples: Long,
  val rms: Double,
  val textDone: Int,
  val chunkCount: Int,
  val speakStartMs: Double,
  val pcm: ShortArray,
)

internal class TtsHandle private constructor(private val siren: Siren) : Closeable {
  val route: String
    get() = siren.route.name

  val sampleRate: Int
    get() = siren.model.sampleRate

  val modelMemoryBytes: Long
    get() = siren.model.memoryBytes

  val isHardwareYielded: Boolean
    get() = siren.isHardwareYielded

  fun memoryBytes(route: EngineRoute): Long = siren.memoryBytes(route.toSiren())

  fun prepare(route: EngineRoute) {
    try {
      siren.prepare(route.toSiren())
    } catch (t: Throwable) {
      throw sanitizeEngineThrowable(t, "siren_prepare")
    }
  }

  fun setHardwareListener(listener: ((EngineHardwareEvent) -> Unit)?) {
    siren.hardwareListener = listener?.let { cb ->
      SirenHardwareListener { ev -> cb(ev.toNeutral()) }
    }
  }

  fun nextJobId(): Long = nextJob()

  fun speak(
    text: String,
    jobId: Long = nextJobId(),
    route: EngineRoute = EngineRoute.AUTO,
    onFirstChunk: ((Int, Double) -> Unit)? = null,
    collectPcm: Boolean = true,
    preserveCancelStatus: Boolean = false,
    onChunk: ((Int, Double) -> Unit)? = null,
  ): TtsJobResult {
    val chunks = if (collectPcm) ArrayList<ShortArray>() else null
    var chunkCount = 0
    var sampleCount = 0L
    var sumSq = 0.0
    var firstChunkFired = false
    val startMs = SystemClock.elapsedRealtimeNanos() / 1e6

    val res = try {
      siren.speak(text, SpeakOptions(job = jobId, route = route.toSiren())) { chunk ->
        val nowMs = SystemClock.elapsedRealtimeNanos() / 1e6
        val samples = chunk.samples
        if (chunks != null) {
          chunks.add(samples.copyOf())
        }
        for (s in samples) {
          val v = s / 32768.0
          sumSq += v * v
        }
        sampleCount += samples.size
        chunkCount++
        if (!firstChunkFired) {
          firstChunkFired = true
          onFirstChunk?.invoke(samples.size, nowMs)
        }
        onChunk?.invoke(samples.size, nowMs)
        true
      }
    } catch (t: Throwable) {
      if (preserveCancelStatus && t is SirenException) {
        throw TtsEngineException(t.kind.name, t.kind == SirenErrorKind.CANCELLED, t.detail.ifBlank { t.message.orEmpty() })
      }
      throw sanitizeEngineThrowable(t, "siren_speak")
    }

    val pcm = if (chunks != null) TestHelpers.concatPcm(chunks) else ShortArray(0)
    val rms = if (sampleCount > 0L) sqrt(sumSq / sampleCount.toDouble()) else 0.0
    val audioMs = res.samples * 1000.0 / sampleRate.toDouble()
    return TtsJobResult(
      route = res.route.name,
      fellBack = res.fellBack,
      fallbackReason = res.fallbackReason?.name,
      hardwareWaitMs = res.hardwareWaitMs,
      firstOutputMs = res.firstOutputMs,
      firstAudioMs = res.firstOutputMs,
      totalMs = res.totalMs,
      stopped = res.stopped,
      fallbacks = res.fallbacks,
      audioMs = audioMs,
      samples = res.samples,
      rms = rms,
      textDone = res.textDone,
      chunkCount = chunkCount,
      speakStartMs = startMs,
      pcm = pcm,
    )
  }

  fun cancel(jobId: Long = 0L) {
    siren.cancel(jobId)
  }

  fun yieldHardware(timeoutMs: Int = 1000): Boolean = siren.yieldHardware(timeoutMs)

  fun resumeHardware() {
    siren.resumeHardware()
  }

  override fun close() {
    siren.close()
  }

  companion object {
    fun open(
      ctx: Context,
      modelDir: File,
      route: EngineRoute = EngineRoute.AUTO,
      threads: Int = 0,
      lowPriority: Boolean = true,
      npuWaitMs: Int = 1000,
      skipRoutes: Set<EngineRoute> = emptySet(),
    ): TtsHandle = try {
      TtsHandle(
        Siren.load(
          ctx,
          modelDir,
          SirenOptions(
            route = route.toSiren(),
            threads = threads,
            lowPriority = lowPriority,
            npuWaitMs = npuWaitMs,
            skipRoutes = skipRoutes.map { it.toSiren() }.toSet(),
          ),
        ),
      )
    } catch (t: Throwable) {
      throw sanitizeEngineThrowable(t, "siren_load")
    }
  }
}

internal data class AsrJobResult(
  val route: String,
  val routeDetail: String,
  val processor: String,
  val fellBack: Boolean,
  val fallbackReason: String,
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
  val heardWordCount: Int = 0,
  val heardCharCount: Int = 0,
  val textSha256: String,
  val errorCode: String? = null,
)

internal class AsrHandle private constructor(
  private val roar: Roar,
  val initialLoadMs: Long,
) : Closeable {

  val route: String
    get() = roar.route.name

  val modelMemoryBytes: Long
    get() = roar.model.memoryBytes

  val isHardwareYielded: Boolean
    get() = roar.isHardwareYielded

  fun setHardwareListener(listener: ((EngineHardwareEvent) -> Unit)?) {
    roar.hardwareListener = listener?.let { cb ->
      RoarHardwareListener { ev -> cb(ev.toNeutral()) }
    }
  }

  fun transcribe(
    pcm16k: FloatArray,
    expectedSentence: String,
    language: String = "en",
    allowError: Boolean = false,
    strict: Boolean? = null,
  ): AsrJobResult {
    return try {
      val res = roar.transcribe(
        pcm16k,
        TranscribeOptions(language = language, strict = strict),
      )
      val (hits, total) = PcmResampler.wordOverlapStats(expectedSentence, res.text)
      val recall = if (total > 0) hits.toDouble() / total.toDouble() else 0.0
      val heardWordCount = res.text.trim().split(Regex("\\s+")).count { it.isNotEmpty() }
      val heardCharCount = res.text.length
      AsrJobResult(
        route = res.route.name,
        routeDetail = res.routeDetail,
        processor = res.route.name,
        fellBack = res.fellBack,
        fallbackReason = res.fallbackReason?.name.orEmpty(),
        hardwareWaitMs = res.hardwareWaitMs,
        firstOutputMs = res.firstOutputMs,
        totalMs = res.totalMs,
        transcriptionMs = res.totalMs.toLong(),
        waitMs = res.hardwareWaitMs.toLong(),
        loadMs = 0L,
        audioMs = res.audioMs,
        melMs = res.melMs,
        encodeMs = res.encodeMs,
        decodeMs = res.decodeMs,
        swapMs = res.swapMs,
        wordHits = hits,
        wordTotal = total,
        wordRecall = recall,
        heardWordCount = heardWordCount,
        heardCharCount = heardCharCount,
        textSha256 = sha256Utf8Internal(res.text),
      )
    } catch (t: Throwable) {
      if (allowError && t is RoarException) {
        return AsrJobResult(
          route = "ERROR",
          routeDetail = "ERROR",
          processor = "ERROR",
          fellBack = true,
          fallbackReason = "",
          hardwareWaitMs = -1.0,
          firstOutputMs = -1.0,
          totalMs = -1.0,
          transcriptionMs = -1L,
          waitMs = -1L,
          loadMs = -1L,
          audioMs = -1L,
          melMs = -1.0,
          encodeMs = -1.0,
          decodeMs = -1.0,
          swapMs = -1.0,
          wordHits = 0,
          wordTotal = 0,
          wordRecall = 0.0,
          heardWordCount = 0,
          heardCharCount = 0,
          textSha256 = "",
          errorCode = t.kind.name,
        )
      }
      throw sanitizeEngineThrowable(t, "roar_transcribe")
    }
  }

  fun cancel(jobId: Long = 0L) {
    roar.cancel(jobId)
  }

  fun yieldHardware(timeoutMs: Int = 1000): Boolean = roar.yieldHardware(timeoutMs)

  fun resumeHardware() {
    roar.resumeHardware()
  }

  override fun close() {
    runCatching { roar.close() }
  }

  companion object {
    fun isSupported(ctx: Context, route: EngineRoute): Boolean =
      Roar.isSupported(ctx, route.toRoar())

    fun setLogger(listener: ((level: String, line: String) -> Unit)?) {
      Roar.setLogger(
        listener?.let { cb ->
          object : RoarLogListener {
            override fun onLog(level: RoarLogLevel, message: String) {
              cb(level.name, message)
            }
          }
        },
      )
    }

    fun open(
      ctx: Context,
      modelFile: File,
      route: EngineRoute = EngineRoute.AUTO,
      threads: Int = 0,
      lowPriority: Boolean = true,
      npuWaitMs: Int = 250,
      strict: Boolean? = null,
      skipRoutes: Set<EngineRoute> = emptySet(),
    ): AsrHandle {
      val startMs = SystemClock.elapsedRealtime()
      return try {
        val roar = Roar.load(
          ctx,
          modelFile,
          RoarOptions(
            route = route.toRoar(),
            threads = threads,
            lowPriority = lowPriority,
            npuWaitMs = npuWaitMs,
            strict = strict,
            skipRoutes = skipRoutes.map { it.toRoar() }.toSet(),
          ),
        )
        val loadMs = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(0L)
        AsrHandle(roar, loadMs)
      } catch (t: Throwable) {
        throw sanitizeEngineThrowable(t, "roar_load")
      }
    }
  }
}

internal data class LlmRawGenResult(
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
  val decodeTokensPerSec: Double,
  val vtcmBytes: Long,
  val stoppedEarly: Boolean,
  val tokenIds: List<Int>,
  val textSha256: String,
  val textLen: Int,
  val errorStatus: String? = null,
)

internal class LlmHandle private constructor(
  private val aegon: Aegon,
  private val session: AegonSession,
  private val maxContextLen: Int,
  val loadMs: Long,
) : Closeable {

  val route: String
    get() = aegon.route.name

  val modelMemoryBytes: Long
    get() = aegon.model.memoryBytes

  val isHardwareYielded: Boolean
    get() = aegon.isHardwareYielded

  fun setHardwareListener(listener: ((EngineHardwareEvent) -> Unit)?) {
    aegon.hardwareListener = listener?.let { cb ->
      AegonHardwareListener { ev -> cb(ev.toNeutral()) }
    }
  }

  fun resetSession() {
    try {
      session.reset()
    } catch (t: Throwable) {
      throw sanitizeEngineThrowable(t, "aegon_reset")
    }
  }

  fun reset() {
    resetSession()
  }

  /**
   * Generates tokens from [prompt].
   * [onToken] follows the Draft 11 shared listener polarity: return `true` to continue, `false` to stop.
   */
  fun generate(
    prompt: String,
    maxTokens: Int,
    resetFirst: Boolean = false,
    allowError: Boolean = false,
    onToken: ((Int, String) -> Boolean)? = null,
  ): LlmRawGenResult {
    val startNs = SystemClock.elapsedRealtimeNanos()
    var firstTokenNs = -1L
    val tokenIds = ArrayList<Int>()
    val rawText = StringBuilder()

    return try {
      if (resetFirst) session.reset()
      val res = session.generate(
        prompt,
        GenerateOptions(
          maxNewTokens = maxTokens,
          maxContextLen = maxContextLen,
          temperature = 0f,
          topP = 1f,
          topK = 1,
          seed = 42L,
        ),
      ) { tokenId, piece ->
        if (firstTokenNs < 0L) firstTokenNs = SystemClock.elapsedRealtimeNanos()
        if (tokenId >= 0) tokenIds.add(tokenId)
        rawText.append(piece)
        onToken?.invoke(tokenId, piece) ?: true
      }
      val decodeTps = if (res.decodeMs > 0.0 && res.decodeTokens > 0) {
        res.decodeTokens * 1000.0 / res.decodeMs
      } else {
        0.0
      }
      LlmRawGenResult(
        route = res.route.name,
        fellBack = res.fellBack,
        fallbackReason = res.fallbackReason?.name,
        hardwareWaitMs = res.hardwareWaitMs,
        firstOutputMs = res.firstOutputMs,
        firstTokenMs = res.firstOutputMs,
        totalMs = res.totalMs,
        prefillTokens = res.prefillTokens,
        prefillMs = res.prefillMs,
        decodeTokens = res.decodeTokens,
        decodeMs = res.decodeMs,
        decodeTokensPerSec = decodeTps,
        vtcmBytes = res.vtcmBytes,
        stoppedEarly = res.stopped,
        tokenIds = tokenIds,
        textSha256 = sha256Utf8Internal(rawText.toString()),
        textLen = rawText.length,
      )
    } catch (e: AegonException) {
      if (!allowError) throw LlmEngineException(e.kind.name, e.detail.ifBlank { e.message.orEmpty() })
      val totalMs = (SystemClock.elapsedRealtimeNanos() - startNs) / 1e6
      val firstTokenMs = if (firstTokenNs >= 0L) (firstTokenNs - startNs) / 1e6 else -1.0
      LlmRawGenResult(
        route = "ERROR",
        fellBack = true,
        fallbackReason = null,
        hardwareWaitMs = -1.0,
        firstOutputMs = firstTokenMs,
        firstTokenMs = firstTokenMs,
        totalMs = totalMs,
        prefillTokens = 0,
        prefillMs = 0.0,
        decodeTokens = 0,
        decodeMs = 0.0,
        decodeTokensPerSec = 0.0,
        vtcmBytes = 0L,
        stoppedEarly = false,
        tokenIds = tokenIds,
        textSha256 = sha256Utf8Internal(rawText.toString()),
        textLen = rawText.length,
        errorStatus = e.kind.name,
      )
    } catch (t: Throwable) {
      throw sanitizeEngineThrowable(t, "aegon_generate")
    }
  }

  fun cancel(jobId: Long = 0L) {
    session.cancel(jobId)
  }

  fun yieldHardware(timeoutMs: Int = 1000): Boolean = aegon.yieldHardware(timeoutMs)

  fun resumeHardware() {
    aegon.resumeHardware()
  }

  fun isOpen(): Boolean = !aegon.isClosed && !session.isClosed

  override fun close() {
    runCatching { session.close() }
    runCatching { aegon.close() }
  }

  companion object {
    fun isHexagonAvailable(ctx: Context): Boolean = Aegon.isSupported(ctx, AegonRoute.NPU)

    fun formatPrompt(systemPrompt: String?, userPrompt: String): String =
      AegonChatTemplate.format(
        listOf(AegonChatMessage.user(userPrompt)),
        AegonChatTemplate.LFM3,
        systemPrompt?.takeIf { it.isNotEmpty() },
        true,
      )

    fun open(
      ctx: Context,
      modelFile: File,
      route: EngineRoute = EngineRoute.AUTO,
      threads: Int = 0,
      lowPriority: Boolean = true,
      npuWaitMs: Int = 2000,
      maxContextLen: Int = 1024,
    ): LlmHandle {
      val startMs = SystemClock.elapsedRealtime()
      var aegon: Aegon? = null
      var session: AegonSession? = null
      try {
        aegon = Aegon.load(
          ctx,
          modelFile,
          AegonOptions(
            route = route.toAegon(),
            threads = threads,
            lowPriority = lowPriority,
            npuWaitMs = npuWaitMs,
            maxContextLen = maxContextLen,
          ),
        )
        session = aegon.createSession(
          AegonSessionOptions(
            maxContextLen = maxContextLen,
            temperature = 0f,
            topP = 1f,
            topK = 1,
            seed = 42L,
          ),
        )
        val loadMs = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(0L)
        return LlmHandle(aegon, session, maxContextLen, loadMs)
      } catch (t: Throwable) {
        runCatching { session?.close() }
        runCatching { aegon?.close() }
        throw sanitizeEngineThrowable(t, "aegon_load")
      }
    }
  }
}
