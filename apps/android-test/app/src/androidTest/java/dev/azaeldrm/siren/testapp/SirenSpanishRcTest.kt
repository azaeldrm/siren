// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.azaeldrm.siren.ErrorKind
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakOptions
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

/**
 * 0.1.0 release-candidate phone proof for Spanish (Slot e).
 *
 * Exercises all three Spanish voices (`ef_dora`, `em_alex`, `em_santa`) across GPU, CPU, and NPU,
 * checks `skipRoutes` integration, verifies unsupported non-0.1.0 voices fail cleanly with
 * `INVALID_USE`, and confirms English (`af_heart`) stays unchanged on the same package.
 *
 * Never logs spoken text or phonemes — only statuses, counts, durations, hashes, and timings.
 */
@RunWith(AndroidJUnit4::class)
class SirenSpanishRcTest {
  @Test
  fun testSpanishReleaseCandidate() {
    val args = TestHelpers.args()
    val rawModelDir = args.getString("siren_model_dir")?.trim().orEmpty()
    assertTrue("Missing -e siren_model_dir instrumentation argument", rawModelDir.isNotEmpty())
    val (modelDir, accessMode) = TestHelpers.ensureReadableModelDir(rawModelDir)
    assertTrue("Model directory missing: ${modelDir.absolutePath}", modelDir.isDirectory)

    val wavDir = resolveWavDir(args.getString("siren_wav_dir"))
    val threads = args.getString("siren_threads")?.trim()?.toIntOrNull()?.coerceIn(1, 8) ?: 4
    val rawRoutes = args.getString("siren_routes")?.trim().takeUnless { it.isNullOrEmpty() } ?: "gpu,cpu,npu"
    val routes = rawRoutes
      .split(",")
      .map { it.trim() }
      .filter { it.isNotEmpty() }
      .map(TestHelpers::parseExplicitRoute)
    assertTrue("siren_routes must not be empty", routes.isNotEmpty())
    assertTrue(
      "siren_routes must contain only concrete routes (gpu, cpu, npu)",
      routes.none { it == Route.AUTO },
    )
    val rawEnModelDir = args.getString("siren_en_model_dir")?.trim().orEmpty()
    val enModelDir = if (rawEnModelDir.isNotEmpty()) {
      val (d, _) = TestHelpers.ensureReadableModelDir(rawEnModelDir)
      assertTrue("English model directory missing: ${d.absolutePath}", d.isDirectory)
      Siren.verifyModel(d)
      d
    } else {
      null
    }

    Siren.verifyModel(modelDir)

    val ctx = TestHelpers.targetContext()
    val (startHwmKb, startRssKb) = ProcMemory.readVmHwmAndRssKb()
    val routeResults = JSONArray()
    var unsupportedVoiceRejected = false
    var modelId = ""
    var sampleRate = 0
    var totalVoiceCount = 0

    for (route in routes) {
      val loadStartMs = SystemClock.elapsedRealtimeNanos() / 1_000_000.0
      Siren.load(
        ctx,
        modelDir,
        SirenOptions(route = route, threads = threads, wakeLock = false),
      ).use { siren ->
        val loadMs = (SystemClock.elapsedRealtimeNanos() / 1_000_000.0) - loadStartMs
        modelId = siren.model.id
        sampleRate = siren.model.sampleRate
        totalVoiceCount = siren.voices.size

        val voiceMap = siren.voices.associateBy { it.id }
        for (vid in SPANISH_VOICES) {
          val v = voiceMap[vid]
          assertTrue("Missing Spanish voice '$vid' on route ${route.name}", v != null)
          assertEquals("Voice '$vid' language mismatch", "es", v!!.language)
        }
        val hasEnglishInPackage = voiceMap.containsKey(ENGLISH_VOICE)

        if (!unsupportedVoiceRejected) {
          try {
            siren.speak(SPANISH_BENCH_TEXT, SpeakOptions(voice = UNSUPPORTED_VOICE)) { true }
            fail("Expected unsupported voice '$UNSUPPORTED_VOICE' to fail with INVALID_USE")
          } catch (e: SirenException) {
            assertEquals(
              "Expected INVALID_USE for unsupported voice, got ${e.kind}",
              ErrorKind.INVALID_USE,
              e.kind,
            )
            unsupportedVoiceRejected = true
          }
          if (!hasEnglishInPackage) {
            try {
              siren.speak(ENGLISH_INVARIANCE_TEXT, SpeakOptions(voice = ENGLISH_VOICE)) { true }
              fail("Expected Spanish-only pack to reject English voice '$ENGLISH_VOICE' with INVALID_USE")
            } catch (e: SirenException) {
              assertEquals(
                "Expected INVALID_USE for missing English voice, got ${e.kind}",
                ErrorKind.INVALID_USE,
                e.kind,
              )
            }
          }
        }

        val voiceRuns = JSONArray()
        var enBeforeSha: String? = null
        if (hasEnglishInPackage) {
          val enBefore = runVoiceCheck(
            siren = siren,
            expectedRoute = route,
            voiceId = ENGLISH_VOICE,
            languageTag = "en-US",
            text = ENGLISH_INVARIANCE_TEXT,
            wavOut = wavDir?.let { File(it, "${ENGLISH_VOICE}_${route.name.lowercase()}.wav") },
          )
          enBefore.put("phase", "en_before_es")
          enBeforeSha = enBefore.getString("pcm_sha256")
          voiceRuns.put(enBefore)
        }
        for (vid in SPANISH_VOICES) {
          voiceRuns.put(
            runVoiceCheck(
              siren = siren,
              expectedRoute = route,
              voiceId = vid,
              languageTag = "es",
              text = SPANISH_BENCH_TEXT,
              wavOut = wavDir?.let { File(it, "${vid}_${route.name.lowercase()}.wav") },
            ),
          )
        }
        if (hasEnglishInPackage) {
          val enAfter = runVoiceCheck(
            siren = siren,
            expectedRoute = route,
            voiceId = ENGLISH_VOICE,
            languageTag = "en-US",
            text = ENGLISH_INVARIANCE_TEXT,
            wavOut = null,
          )
          enAfter.put("phase", "en_after_es")
          assertEquals(
            "English PCM changed after speaking Spanish on the same loaded engine (${route.name})",
            enBeforeSha,
            enAfter.getString("pcm_sha256"),
          )
          voiceRuns.put(enAfter)
        } else if (enModelDir != null) {
          Siren.load(
            ctx,
            enModelDir,
            SirenOptions(route = route, threads = threads, wakeLock = false),
          ).use { enSiren ->
            voiceRuns.put(
              runVoiceCheck(
                siren = enSiren,
                expectedRoute = route,
                voiceId = ENGLISH_VOICE,
                languageTag = "en-US",
                text = ENGLISH_INVARIANCE_TEXT,
                wavOut = wavDir?.let { File(it, "${ENGLISH_VOICE}_${route.name.lowercase()}.wav") },
              ),
            )
          }
        }

        val (hwmKb, rssKb) = ProcMemory.readVmHwmAndRssKb()
        Log.i(
          TAG,
          "route=${route.name} loadMs=${"%.1f".format(loadMs)} voices=${voiceRuns.length()} " +
            "vmHwmKb=$hwmKb vmRssKb=$rssKb",
        )
        routeResults.put(
          JSONObject()
            .put("route", route.name)
            .put("load_ms", loadMs)
            .put("model_memory_bytes", siren.model.memoryBytes)
            .put("vm_hwm_kb", hwmKb)
            .put("vm_rss_kb", rssKb)
            .put("runs", voiceRuns),
        )
      }
    }

    // Verify Draft 14 skipRoutes integration on Spanish: AUTO with NPU skipped never picks NPU.
    val skipNpuResult = Siren.load(
      ctx,
      modelDir,
      SirenOptions(
        route = Route.AUTO,
        threads = threads,
        skipRoutes = setOf(Route.NPU),
        wakeLock = false,
      ),
    ).use { siren ->
      val chunks = ArrayList<ShortArray>()
      val res = siren.speak(SPANISH_SHORT_TEXT, SpeakOptions(voice = "ef_dora")) { chunk ->
        chunks.add(chunk.samples.copyOf())
        true
      }
      assertTrue("skipRoutes(NPU) must not select NPU", res.route != Route.NPU)
      assertTrue("skipRoutes(NPU) produced empty audio", res.samples > 0L)
      assertEquals("skipRoutes(NPU) unknown symbols must be 0", 0, res.unknownSymbols)
      val rms = TestHelpers.computeRms(chunks)
      assertTrue("skipRoutes(NPU) rms=$rms too low", rms >= MIN_RMS)
      JSONObject()
        .put("voice", "ef_dora")
        .put("skipped", "NPU")
        .put("selected_route", res.route.name)
        .put("samples", res.samples)
        .put("first_audio_ms", res.firstOutputMs)
        .put("total_ms", res.totalMs)
        .put("rms", rms)
    }

    val (endHwmKb, endRssKb) = ProcMemory.readVmHwmAndRssKb()
    val payload = JSONObject()
      .put("status", "PASS")
      .put("model_id", modelId)
      .put("access_mode", accessMode)
      .put("sample_rate", sampleRate)
      .put("voice_count", totalVoiceCount)
      .put("spanish_voices", JSONArray(SPANISH_VOICES))
      .put("english_invariance_voice", ENGLISH_VOICE)
      .put("unsupported_voice_rejected", unsupportedVoiceRejected)
      .put("wav_dir", wavDir?.absolutePath ?: "")
      .put("start_vm_hwm_kb", startHwmKb)
      .put("start_vm_rss_kb", startRssKb)
      .put("end_vm_hwm_kb", endHwmKb)
      .put("end_vm_rss_kb", endRssKb)
      .put("skip_npu_check", skipNpuResult)
      .put("routes", routeResults)

    TestHelpers.emitResult("rc_e_spanish", payload)
  }

  private fun runVoiceCheck(
    siren: Siren,
    expectedRoute: Route,
    voiceId: String,
    languageTag: String,
    text: String,
    wavOut: File?,
  ): JSONObject {
    val sampleRate = siren.model.sampleRate
    val tracker = GapTracker(sampleRate)
    val chunks = ArrayList<ShortArray>()
    var validUtf16Ranges = true
    var lastStart = 0

    tracker.beginUtterance(SystemClock.elapsedRealtimeNanos() / 1_000_000.0)
    val res = siren.speak(text, SpeakOptions(voice = voiceId)) { chunk ->
      val nowMs = SystemClock.elapsedRealtimeNanos() / 1_000_000.0
      if (!TestHelpers.isUtf16Boundary(text, chunk.textStart) ||
        !TestHelpers.isUtf16Boundary(text, chunk.textEnd) ||
        chunk.textStart > chunk.textEnd ||
        chunk.textStart < lastStart
      ) {
        validUtf16Ranges = false
      }
      lastStart = maxOf(lastStart, chunk.textStart)
      tracker.onChunk(chunk.samples.size, nowMs)
      chunks.add(chunk.samples.copyOf())
      true
    }

    val gaps = tracker.snapshot()
    val rms = TestHelpers.computeRms(chunks)
    val pcm = TestHelpers.concatPcm(chunks)
    val pcmSha256 = sha256PcmLe(pcm)
    val audioMs = res.samples * 1000.0 / sampleRate.toDouble()
    val rtf = if (audioMs > 0.0) res.totalMs / audioMs else Double.POSITIVE_INFINITY

    var wavSha256 = ""
    if (wavOut != null) {
      writePcm16Wav(wavOut, pcm, sampleRate)
      wavSha256 = TestHelpers.sha256File(wavOut).orEmpty()
    }

    assertEquals("Route mismatch for $voiceId", expectedRoute, res.route)
    assertEquals("Unexpected fallback on explicit route ${expectedRoute.name} for $voiceId", 0, res.fallbacks)
    assertEquals("Unexpected unknown symbols for $voiceId", 0, res.unknownSymbols)
    assertTrue("No audio produced for $voiceId on ${expectedRoute.name}", res.samples > 0L)
    assertTrue("Audio too quiet (rms=$rms) for $voiceId on ${expectedRoute.name}", rms >= MIN_RMS)
    assertTrue("Invalid UTF-16 chunk boundaries for $voiceId on ${expectedRoute.name}", validUtf16Ranges)
    assertEquals("textDone mismatch for $voiceId on ${expectedRoute.name}", text.length, res.textDone)

    Log.i(
      TAG,
      "voice=$voiceId lang=$languageTag route=${res.route.name} samples=${res.samples} " +
        "audioMs=${"%.1f".format(audioMs)} totalMs=${"%.1f".format(res.totalMs)} " +
        "rtf=${"%.4f".format(rtf)} ttfaMs=${"%.1f".format(res.firstOutputMs)} " +
        "gaps=${gaps.gapCount} maxGapMs=${"%.1f".format(gaps.maxGapMs)} rms=${"%.4f".format(rms)}",
    )

    return JSONObject()
      .put("voice", voiceId)
      .put("language", languageTag)
      .put("route", res.route.name)
      .put("fallbacks", res.fallbacks)
      .put("unknown_symbols", res.unknownSymbols)
      .put("samples", res.samples)
      .put("audio_ms", audioMs)
      .put("first_audio_ms", res.firstOutputMs)
      .put("total_ms", res.totalMs)
      .put("cpu_ms", res.cpuMs)
      .put("rtf", rtf)
      .put("rms", rms)
      .put("chunk_count", gaps.chunkCount)
      .put("gap_count", gaps.gapCount)
      .put("total_gap_ms", gaps.totalGapMs)
      .put("max_gap_ms", gaps.maxGapMs)
      .put("text_len", text.length)
      .put("text_done", res.textDone)
      .put("valid_utf16_ranges", validUtf16Ranges)
      .put("pcm_sha256", pcmSha256)
      .put("wav_file", wavOut?.name ?: "")
      .put("wav_sha256", wavSha256)
  }

  private fun resolveWavDir(raw: String?): File? {
    val trimmed = raw?.trim().orEmpty()
    if (trimmed.isEmpty()) return null
    val ctx = TestHelpers.targetContext()
    val externalFallback = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "rc-spanish-wavs")
    if (trimmed.equals("external", ignoreCase = true)) {
      return ensureWritableDir(externalFallback)
    }
    val requested = File(trimmed)
    if (isWritableDir(requested)) {
      return requested
    }
    return ensureWritableDir(externalFallback)
  }

  private fun isWritableDir(dir: File): Boolean = runCatching {
    if (!dir.exists() && !dir.mkdirs() && !dir.isDirectory) return@runCatching false
    if (!dir.isDirectory) return@runCatching false
    val probe = File(dir, ".siren-write-probe")
    FileOutputStream(probe).use { it.write(0) }
    probe.delete()
    true
  }.getOrDefault(false)

  private fun ensureWritableDir(dir: File): File {
    check(isWritableDir(dir)) { "WAV output directory is not writable: ${dir.absolutePath}" }
    return dir
  }

  private fun sha256PcmLe(samples: ShortArray): String {
    val md = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(8192)
    var i = 0
    while (i < samples.size) {
      val take = minOf(samples.size - i, buf.size / 2)
      for (j in 0 until take) {
        val s = samples[i + j].toInt()
        buf[j * 2] = (s and 0xFF).toByte()
        buf[j * 2 + 1] = ((s ushr 8) and 0xFF).toByte()
      }
      md.update(buf, 0, take * 2)
      i += take
    }
    val digest = md.digest()
    val hex = "0123456789abcdef"
    val out = CharArray(digest.size * 2)
    for (k in digest.indices) {
      val b = digest[k].toInt() and 0xFF
      out[k * 2] = hex[b ushr 4]
      out[k * 2 + 1] = hex[b and 0x0F]
    }
    return String(out)
  }

  private fun writePcm16Wav(file: File, samples: ShortArray, sampleRate: Int) {
    val parent = file.parentFile
    if (parent != null && !parent.exists() && !parent.mkdirs() && !parent.isDirectory) {
      error("Failed to create WAV directory: ${parent.absolutePath}")
    }
    val dataBytes = samples.size * 2
    val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
    header.put("RIFF".toByteArray(Charsets.US_ASCII))
    header.putInt(36 + dataBytes)
    header.put("WAVE".toByteArray(Charsets.US_ASCII))
    header.put("fmt ".toByteArray(Charsets.US_ASCII))
    header.putInt(16)
    header.putShort(1) // PCM
    header.putShort(1) // mono
    header.putInt(sampleRate)
    header.putInt(sampleRate * 2)
    header.putShort(2) // block align
    header.putShort(16) // bits per sample
    header.put("data".toByteArray(Charsets.US_ASCII))
    header.putInt(dataBytes)

    val tmp = File(file.parentFile, "${file.name}.tmp")
    try {
      FileOutputStream(tmp).use { out ->
        out.write(header.array())
        val buf = ByteArray(8192)
        var i = 0
        while (i < samples.size) {
          val take = minOf(samples.size - i, buf.size / 2)
          for (j in 0 until take) {
            val s = samples[i + j].toInt()
            buf[j * 2] = (s and 0xFF).toByte()
            buf[j * 2 + 1] = ((s ushr 8) and 0xFF).toByte()
          }
          out.write(buf, 0, take * 2)
          i += take
        }
        out.flush()
      }
      if (!tmp.renameTo(file)) {
        if (file.exists()) file.delete()
        check(tmp.renameTo(file)) { "Failed to rename ${tmp.absolutePath} -> ${file.absolutePath}" }
      }
    } catch (t: Throwable) {
      runCatching { tmp.delete() }
      throw t
    }
  }

  companion object {
    private const val TAG = "SirenSpanishRcTest"
    private const val MIN_RMS = 0.01
    private val SPANISH_VOICES = listOf("ef_dora", "em_alex", "em_santa")
    private const val ENGLISH_VOICE = "af_heart"
    private const val UNSUPPORTED_VOICE = "ff_siwis"

    // Multi-sentence Spanish probe covering "y", tap vs trill ("pero"/"perro"), spaced "a. m.",
    // inverted punctuation, dates, and currency. Never logged.
    private const val SPANISH_BENCH_TEXT =
      "La cita con la Dra. Carmen Morales está confirmada para el 14 de octubre de 2026 a las 10:30 a. m. en la Av. Central, y la consulta cuesta 45,00 €. ¿Trajiste café y bollos para el perro, pero sin azúcar? ¡Treinta y dos minutos después salió el sol!"

    private const val SPANISH_SHORT_TEXT = "El tren llegó a tiempo y los pasajeros bajaron con calma."

    private const val ENGLISH_INVARIANCE_TEXT =
      "Good morning! On 14 October 2025, Dr. Hannah Sato arrived in Chicago at 7:40 a.m."
  }
}
