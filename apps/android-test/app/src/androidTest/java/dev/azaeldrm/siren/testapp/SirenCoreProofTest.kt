// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Intent
import android.os.Process
import android.os.SystemClock
import android.system.Os
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.azaeldrm.roar.Roar
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.RoarOptions
import dev.azaeldrm.roar.TranscribeOptions
import dev.azaeldrm.roar.TranscribeResult
import dev.azaeldrm.siren.ErrorKind
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenException
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.nextJob
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SirenCoreProofTest {
  @Test
  fun testLoadAndSpeakAllFamilies() {
    val rawDirs = TestHelpers.args().getString("family_dirs")?.trim().orEmpty()
    assertTrue("Missing -e family_dirs instrumentation argument", rawDirs.isNotEmpty())
    val rawPaths = rawDirs.split(",").map { it.trim() }.filter { it.isNotEmpty() }
    assertTrue("family_dirs must contain at least one directory", rawPaths.isNotEmpty())

    val ctx = TestHelpers.targetContext()
    val distinctFamilies = LinkedHashSet<String>()
    val entriesJson = JSONArray()

    for (rawPath in rawPaths) {
      val (dir, accessMode) = TestHelpers.ensureReadableModelDir(rawPath)
      assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)
      Siren.verifyModel(dir)

      Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
        assertTrue("voices must be non-empty for ${siren.model.id}", siren.voices.isNotEmpty())
        assertTrue("sampleRate must be > 0 for ${siren.model.id}", siren.model.sampleRate > 0)

        val chunks = ArrayList<ShortArray>()
        var validRanges = true
        var lastStart = 0
        val res = siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
          if (!TestHelpers.isUtf16Boundary(SENTENCE_FAMILIES, chunk.textStart) ||
            !TestHelpers.isUtf16Boundary(SENTENCE_FAMILIES, chunk.textEnd) ||
            chunk.textStart > chunk.textEnd ||
            chunk.textStart < lastStart
          ) {
            validRanges = false
          }
          lastStart = maxOf(lastStart, chunk.textStart)
          chunks.add(chunk.samples.copyOf())
          true
        }

        val rms = TestHelpers.computeRms(chunks)
        assertTrue("samples must be > 0 for ${siren.model.family}", res.samples > 0L)
        assertTrue("rms=$rms too low for ${siren.model.family}", rms >= MIN_RMS)
        assertTrue("invalid UTF-16 chunk ranges for ${siren.model.family}", validRanges)
        assertEquals("textDone mismatch for ${siren.model.family}", SENTENCE_FAMILIES.length, res.textDone)

        distinctFamilies.add(siren.model.family)
        val audioMs = res.samples * 1000.0 / siren.model.sampleRate.toDouble()
        Log.i(
          TAG,
          "family=${siren.model.family} id=${siren.model.id} access=$accessMode route=${res.route.name} " +
            "samples=${res.samples} rms=${"%.4f".format(rms)} totalMs=${"%.1f".format(res.totalMs)}",
        )

        entriesJson.put(
          JSONObject()
            .put("dir_name", dir.name)
            .put("access_mode", accessMode)
            .put("family", siren.model.family)
            .put("model_id", siren.model.id)
            .put("sample_rate", siren.model.sampleRate)
            .put("voice_count", siren.voices.size)
            .put("route", res.route.name)
            .put("fallbacks", res.fallbacks)
            .put("unknown_symbols", res.unknownSymbols)
            .put("samples", res.samples)
            .put("audio_ms", audioMs)
            .put("rms", rms)
            .put("first_audio_ms", res.firstOutputMs)
            .put("total_ms", res.totalMs)
            .put("cpu_ms", res.cpuMs)
            .put("text_done", res.textDone)
            .put("text_len", SENTENCE_FAMILIES.length)
            .put("chunk_count", chunks.size)
            .put("valid_utf16_ranges", validRanges),
        )
      }
    }

    TestHelpers.emitResult(
      "01_families",
      JSONObject()
        .put("expected_count", rawPaths.size)
        .put("distinct_family_count", distinctFamilies.size)
        .put("results", entriesJson),
    )

    assertEquals(
      "Expected ${rawPaths.size} distinct families, got ${distinctFamilies.size}",
      rawPaths.size,
      distinctFamilies.size,
    )
  }

  @Test
  fun testMultiRouteNpuGpuCpu() {
    val rawDir = TestHelpers.args().getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, accessMode) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoutes = TestHelpers.args().getString("routes")?.trim().takeUnless { it.isNullOrEmpty() } ?: "npu,gpu,cpu"
    val routes = rawRoutes.split(",").map { it.trim() }.filter { it.isNotEmpty() }.map(TestHelpers::parseExplicitRoute)
    assertTrue("routes must not be empty", routes.isNotEmpty())

    val ctx = TestHelpers.targetContext()
    val resultsJson = JSONArray()

    for (requested in routes) {
      Siren.load(ctx, dir, SirenOptions(route = requested, threads = 2)).use { siren ->
        assertEquals("loaded route mismatch", requested, siren.route)
        val chunks = ArrayList<ShortArray>()
        val res = siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
          chunks.add(chunk.samples.copyOf())
          true
        }
        val rms = TestHelpers.computeRms(chunks)
        assertEquals("speak route mismatch", requested, res.route)
        assertTrue("samples must be > 0 for $requested", res.samples > 0L)
        assertTrue("rms=$rms too low for $requested", rms >= MIN_RMS)

        Log.i(
          TAG,
          "route=${requested.name} samples=${res.samples} rms=${"%.4f".format(rms)} " +
            "firstAudioMs=${"%.1f".format(res.firstOutputMs)} totalMs=${"%.1f".format(res.totalMs)}",
        )
        resultsJson.put(
          JSONObject()
            .put("route_requested", requested.name)
            .put("route_loaded", siren.route.name)
            .put("route_spoken", res.route.name)
            .put("family", siren.model.family)
            .put("model_id", siren.model.id)
            .put("sample_rate", siren.model.sampleRate)
            .put("fallbacks", res.fallbacks)
            .put("samples", res.samples)
            .put("audio_ms", res.samples * 1000.0 / siren.model.sampleRate.toDouble())
            .put("rms", rms)
            .put("first_audio_ms", res.firstOutputMs)
            .put("total_ms", res.totalMs)
            .put("cpu_ms", res.cpuMs)
            .put("chunk_count", chunks.size),
        )
      }
    }

    TestHelpers.emitResult(
      "02_routes",
      JSONObject()
        .put("dir_name", dir.name)
        .put("access_mode", accessMode)
        .put("results", resultsJson),
    )
  }

  @Test
  fun testCancelYieldResumeAndCloseDuringSpeech() {
    val rawDir = TestHelpers.args().getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val ctx = TestHelpers.targetContext()
    val siren = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
    val routeName = siren.route.name

    var yieldReturnedTrue = false
    var resumedChunkReceived = false
    var cancelStatus = ""
    var cancelPartialSamples = 0L
    var recoverySamples = 0L
    var recoveryRms = 0.0
    var closeUnblockedStatus = ""
    var postCloseThrewIllegalState = false

    try {
      // Part 1: yieldHardware -> wait 150 ms -> resume -> post-resume chunk -> cancel(jobId).
      val firstChunkLatch = CountDownLatch(1)
      val resumedLatch = CountDownLatch(1)
      val waitPostResume = AtomicBoolean(false)
      val jobId = nextJob()
      val workerError = AtomicReference<Throwable?>(null)
      val chunkCount = AtomicInteger(0)

      val t1 = Thread({
        try {
          siren.speak(LONG_PARAGRAPH, SpeakOptions(job = jobId)) {
            chunkCount.incrementAndGet()
            firstChunkLatch.countDown()
            if (waitPostResume.get()) {
              resumedLatch.countDown()
            }
            true
          }
        } catch (t: Throwable) {
          workerError.set(t)
        }
      }, "siren-ctrl-1")
      t1.start()

      assertTrue("timed out waiting for first chunk", firstChunkLatch.await(30, TimeUnit.SECONDS))
      yieldReturnedTrue = siren.yieldHardware(2000)
      assertTrue("yieldHardware(2000) should return true", yieldReturnedTrue)
      Thread.sleep(150L)
      waitPostResume.set(true)
      siren.resumeHardware()
      resumedChunkReceived = resumedLatch.await(15, TimeUnit.SECONDS)
      assertTrue("timed out waiting for post-resume chunk", resumedChunkReceived)
      siren.cancel(jobId)
      t1.join(15_000L)
      assertTrue("worker thread 1 did not finish after cancel", !t1.isAlive)

      val err1 = workerError.get()
      assertTrue("expected SirenException on cancel, got $err1", err1 is SirenException)
      val se1 = err1 as SirenException
      cancelStatus = se1.kind.name
      cancelPartialSamples = se1.partialResult?.samples ?: 0L
      assertEquals(ErrorKind.CANCELLED, se1.kind)
      assertNotNull("partialResult should not be null on cancel", se1.partialResult)
      assertTrue("partialResult.samples should be > 0", cancelPartialSamples > 0L)

      // Part 2: confirm engine is still healthy after cancel.
      val recChunks = ArrayList<ShortArray>()
      val recRes = siren.speak("The engine recovered cleanly after cancellation.", SpeakOptions()) { chunk ->
        recChunks.add(chunk.samples.copyOf())
        true
      }
      recoverySamples = recRes.samples
      recoveryRms = TestHelpers.computeRms(recChunks)
      assertTrue("recovery samples must be > 0", recoverySamples > 0L)
      assertTrue("recovery rms=$recoveryRms too low", recoveryRms >= MIN_RMS)

      // Part 3: close() mid-speech unblocks worker with CANCELLED (latch-gated so fast NPU cannot finish before close).
      val secondFirstChunk = CountDownLatch(1)
      val releaseCallback = CountDownLatch(1)
      val worker2Error = AtomicReference<Throwable?>(null)
      val t2 = Thread({
        try {
          siren.speak(LONG_PARAGRAPH, SpeakOptions()) {
            secondFirstChunk.countDown()
            releaseCallback.await(5, TimeUnit.SECONDS)
            true
          }
        } catch (t: Throwable) {
          worker2Error.set(t)
        }
      }, "siren-ctrl-2")
      t2.start()

      assertTrue("timed out waiting for chunk in close test", secondFirstChunk.await(30, TimeUnit.SECONDS))
      val closer = Thread({ siren.close() }, "siren-ctrl-close")
      closer.start()
      Thread.sleep(50L)
      releaseCallback.countDown()
      closer.join(15_000L)
      t2.join(15_000L)
      assertTrue("closer thread did not finish", !closer.isAlive)
      assertTrue("worker thread 2 did not unblock after close()", !t2.isAlive)

      val err2 = worker2Error.get()
      assertTrue("expected SirenException on close mid-speech, got $err2", err2 is SirenException)
      val se2 = err2 as SirenException
      closeUnblockedStatus = se2.kind.name
      assertEquals(ErrorKind.CANCELLED, se2.kind)

      // Part 4: post-close speak() throws SirenException(ErrorKind.INVALID_USE).
      try {
        siren.speak("Should fail after close.", SpeakOptions()) { true }
        fail("expected SirenException(ErrorKind.INVALID_USE) after close()")
      } catch (se: SirenException) {
        assertEquals(ErrorKind.INVALID_USE, se.kind)
        postCloseThrewIllegalState = true
      }
    } finally {
      runCatching { siren.close() }
    }

    Log.i(
      TAG,
      "controls route=$routeName yield=$yieldReturnedTrue resumed=$resumedChunkReceived " +
        "cancel=$cancelStatus partialSamples=$cancelPartialSamples recoverySamples=$recoverySamples " +
        "closeStatus=$closeUnblockedStatus postCloseIse=$postCloseThrewIllegalState",
    )
    TestHelpers.emitResult(
      "03_controls",
      JSONObject()
        .put("dir_name", dir.name)
        .put("route", routeName)
        .put("yield_returned_true", yieldReturnedTrue)
        .put("resumed_chunk_received", resumedChunkReceived)
        .put("cancel_status", cancelStatus)
        .put("cancel_partial_samples", cancelPartialSamples)
        .put("recovery_samples", recoverySamples)
        .put("recovery_rms", recoveryRms)
        .put("close_unblocked_status", closeUnblockedStatus)
        .put("post_close_threw_illegal_state", postCloseThrewIllegalState),
    )
  }

  @Test
  fun testSirenThenRoarCoexistence() {
    val rawDir = TestHelpers.args().getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = TestHelpers.args().getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = TestHelpers.args().getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val ctx = TestHelpers.targetContext()
    val chunks = ArrayList<ShortArray>()
    val sirenRoute1: String
    val sirenFamily: String
    val sirenSampleRate: Int
    val sirenSamples1: Long
    val sirenRms1: Double

    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      sirenFamily = siren.model.family
      sirenSampleRate = siren.model.sampleRate
      val res = siren.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        chunks.add(chunk.samples.copyOf())
        true
      }
      sirenRoute1 = res.route.name
      sirenSamples1 = res.samples
      sirenRms1 = TestHelpers.computeRms(chunks)
      assertTrue("initial Siren samples must be > 0", sirenSamples1 > 0L)
      assertTrue("initial Siren rms=$sirenRms1 too low", sirenRms1 >= MIN_RMS)
      assertEquals("initial Siren must run on NPU for coexistence proof", "NPU", sirenRoute1)
    }

    val pcm = TestHelpers.concatPcm(chunks)
    val pcm16k = PcmResampler.resampleTo16kFloat(pcm, sirenSampleRate)
    assertTrue("resampled PCM must be non-empty", pcm16k.isNotEmpty())

    val (roarRes, roarLoadMs) = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, pcm16k)
    assertEquals(
      "Roar must run on NPU for Criterion 29 (got route=${roarRes.route}, detail=${roarRes.routeDetail}, fellBack=${roarRes.fellBack})",
      dev.azaeldrm.roar.Route.NPU,
      roarRes.route,
    )
    val (hits, total) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, roarRes.text)
    val recall = if (total > 0) hits.toDouble() / total.toDouble() else 0.0

    // Re-open Siren after Roar closes to prove clean accelerator hand-back.
    val sirenRoute2: String
    val sirenSamples2: Long
    val sirenRms2: Double
    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      val chunks2 = ArrayList<ShortArray>()
      val res2 = siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        chunks2.add(chunk.samples.copyOf())
        true
      }
      sirenRoute2 = res2.route.name
      sirenSamples2 = res2.samples
      sirenRms2 = TestHelpers.computeRms(chunks2)
      assertTrue("hand-back Siren samples must be > 0", sirenSamples2 > 0L)
      assertTrue("hand-back Siren rms=$sirenRms2 too low", sirenRms2 >= MIN_RMS)
      assertEquals("hand-back Siren must run on NPU after Roar NPU", "NPU", sirenRoute2)
    }

    Log.i(
      TAG,
      "roar_coex family=$sirenFamily s1_route=$sirenRoute1 roar_route=${roarRes.route.name} " +
        "roar_detail=${roarRes.routeDetail} hits=$hits/$total recall=${"%.3f".format(recall)} s2_route=$sirenRoute2",
    )

    // ZERO spoken text or transcript text emitted!
    TestHelpers.emitResult(
      "04_roar_coexistence",
      JSONObject()
        .put("dir_name", dir.name)
        .put("family", sirenFamily)
        .put("siren_sample_rate", sirenSampleRate)
        .put("siren_first_route", sirenRoute1)
        .put("siren_first_samples", sirenSamples1)
        .put("siren_first_rms", sirenRms1)
        .put("pcm_16k_samples", pcm16k.size)
        .put("roar_model_name", roarModelFile.name)
        .put("roar_access_mode", roarAccessMode)
        .put("roar_processor", roarRes.route.name)
        .put("roar_route", roarRes.routeDetail.ifEmpty { roarRes.route.name })
        .put("roar_fell_back", roarRes.fellBack)
        .put("roar_audio_ms", roarRes.audioMs)
        .put("roar_ms", roarRes.totalMs)
        .put("roar_load_ms", roarLoadMs)
        .put("roar_wait_ms", roarRes.hardwareWaitMs)
        .put("word_hits", hits)
        .put("word_total", total)
        .put("word_recall", recall)
        .put("siren_reopen_route", sirenRoute2)
        .put("siren_reopen_samples", sirenSamples2)
        .put("siren_reopen_rms", sirenRms2),
    )

    assertTrue("Expected recall >= 0.70, got $recall ($hits/$total)", recall >= 0.70)
  }

  @Test
  fun testTwoMinuteScreenOffForegroundService() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, accessMode) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val loopSecs = args.getString("loop_secs")?.toIntOrNull()
      ?: SirenLoopForegroundService.DEFAULT_LOOP_SECS
    val routeArg = args.getString("route")?.trim().takeUnless { it.isNullOrEmpty() } ?: "auto"
    val maxAsleepMs = args.getString("max_asleep_ms")?.toLongOrNull() ?: 50L
    val readingPaceS = (args.getString("reading_pace_s")?.trim()?.toIntOrNull() ?: 0).coerceAtLeast(0)
    val resultTag = TestHelpers.sanitizeTag(args.getString("tag"), fallback = "05_screen_off_loop")
    val rawTextFile = args.getString("text_file")?.trim().orEmpty()
    val stagedTextPath = if (rawTextFile.isNotEmpty()) {
      val (tf, _) = TestHelpers.ensureReadableSingleFile(rawTextFile)
      tf.absolutePath
    } else {
      ""
    }

    val ctx = TestHelpers.targetContext()
    val (runId, latch) = SirenLoopForegroundService.prepareRun()
    val intent = Intent(ctx, SirenLoopForegroundService::class.java)
      .putExtra(SirenLoopForegroundService.EXTRA_MODEL_DIR, dir.absolutePath)
      .putExtra(SirenLoopForegroundService.EXTRA_LOOP_SECS, loopSecs)
      .putExtra(SirenLoopForegroundService.EXTRA_ROUTE, routeArg)
      .putExtra(SirenLoopForegroundService.EXTRA_RUN_ID, runId)
      .putExtra(SirenLoopForegroundService.EXTRA_READING_PACE_S, readingPaceS)
    if (stagedTextPath.isNotEmpty()) {
      intent.putExtra(SirenLoopForegroundService.EXTRA_TEXT_FILE, stagedTextPath)
    }
    ctx.startForegroundService(intent)

    val timeoutSecs = (loopSecs + 90).toLong()
    assertTrue("foreground service timed out after ${timeoutSecs}s", latch.await(timeoutSecs, TimeUnit.SECONDS))
    val result = SirenLoopForegroundService.latestResult()
    assertNotNull("LoopResult was null", result)
    val r = result!!

    val iterTotalArr = JSONArray().apply { r.iterTotalMs.forEach { put(it) } }
    val iterFirstArr = JSONArray().apply { r.iterFirstAudioMs.forEach { put(it) } }
    val iterCpuArr = JSONArray().apply { r.iterCpuMs.forEach { put(it) } }

    TestHelpers.emitResult(
      resultTag,
      JSONObject()
        .put("dir_name", dir.name)
        .put("access_mode", accessMode)
        .put("family", r.modelFamily)
        .put("model_id", r.modelId)
        .put("route_requested", r.routeRequested)
        .put("route_used", r.routeUsed)
        .put("sample_rate", r.sampleRate)
        .put("loop_secs_requested", loopSecs)
        .put("reading_pace_s", r.readingPaceS)
        .put("iterations", r.iterations)
        .put("elapsed_wall_ms", r.elapsedWallMs)
        .put("elapsed_uptime_ms", r.elapsedUptimeMs)
        .put("asleep_delta_ms", r.asleepDeltaMs)
        .put("max_asleep_ms_allowed", maxAsleepMs)
        .put("screen_interactive_start", r.screenInteractiveStart)
        .put("screen_interactive_end", r.screenInteractiveEnd)
        .put("gap_count", r.gapSummary.gapCount)
        .put("total_gap_ms", r.gapSummary.totalGapMs)
        .put("max_gap_ms", r.gapSummary.maxGapMs)
        .put("total_audio_ms", r.gapSummary.totalAudioMs)
        .put("chunk_count", r.gapSummary.chunkCount)
        .put("last_first_audio_ms", r.gapSummary.firstAudioMs)
        .put("total_samples", r.totalSamples)
        .put("total_cpu_ms", r.totalCpuMs)
        .put("iter_total_ms", iterTotalArr)
        .put("iter_first_audio_ms", iterFirstArr)
        .put("iter_cpu_ms", iterCpuArr)
        .put("vm_hwm_kb", r.vmHwmKb)
        .put("error", r.error ?: JSONObject.NULL),
    )

    assertNull("Foreground service error: ${r.error}", r.error)
    assertTrue("Expected iterations >= 1, got ${r.iterations}", r.iterations >= 1)
    assertTrue(
      "Expected elapsedWallMs >= ${(loopSecs - 5) * 1000L}, got ${r.elapsedWallMs}",
      r.elapsedWallMs >= (loopSecs - 5) * 1000L,
    )
    assertEquals("Expected zero playback gaps", 0, r.gapSummary.gapCount)
    assertTrue("Expected asleepDeltaMs <= $maxAsleepMs, got ${r.asleepDeltaMs}", r.asleepDeltaMs <= maxAsleepMs)
    if (readingPaceS > 0) {
      assertTrue("Expected totalAudioMs > 0 in reading-pace mode", r.gapSummary.totalAudioMs > 0.0)
    } else {
      assertTrue(
        "Expected totalAudioMs (${r.gapSummary.totalAudioMs}) > elapsedWallMs (${r.elapsedWallMs})",
        r.gapSummary.totalAudioMs > r.elapsedWallMs.toDouble(),
      )
    }
  }

  @Test
  fun testProcessKillPhase1StartAndHold() {
    val rawDir = TestHelpers.args().getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val token = TestHelpers.args().getString("phase1_token")?.trim().takeUnless { it.isNullOrEmpty() } ?: "p1"
    val ctx = TestHelpers.targetContext()
    val startElapsed = SystemClock.elapsedRealtime()
    val wroteMarker = AtomicBoolean(false)

    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      val routeName = siren.route.name
      while ((SystemClock.elapsedRealtime() - startElapsed) < 30_000L) {
        siren.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
          if (wroteMarker.compareAndSet(false, true)) {
            val marker = JSONObject()
              .put("token", token)
              .put("pid", Process.myPid())
              .put("route", routeName)
              .put("sample_rate", siren.model.sampleRate)
              .put("first_chunk_samples", chunk.samples.size)
            TestHelpers.emitMarker("SIREN_PHASE1_READY", marker)
            Log.i("SirenPhase1Ready", "token=$token pid=${Process.myPid()} route=$routeName chunk=${chunk.samples.size}")
          }
          (SystemClock.elapsedRealtime() - startElapsed) < 30_000L
        }
      }
    }
    assertTrue("phase1 never produced a chunk", wroteMarker.get())
  }

  @Test
  fun testProcessKillPhase2Reopen() {
    val rawDir = TestHelpers.args().getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val phase1Pid = TestHelpers.args().getString("phase1_pid")?.trim()?.toIntOrNull()
    assertNotNull("Missing or invalid -e phase1_pid instrumentation argument", phase1Pid)
    val phase2Pid = Process.myPid()
    assertNotEquals("Phase 2 must run in a fresh process after kill", phase1Pid, phase2Pid)

    val ctx = TestHelpers.targetContext()
    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      val chunks = ArrayList<ShortArray>()
      val res = siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        chunks.add(chunk.samples.copyOf())
        true
      }
      val rms = TestHelpers.computeRms(chunks)
      assertTrue("reopen samples must be > 0", res.samples > 0L)
      assertTrue("reopen rms=$rms too low", rms >= MIN_RMS)
      assertEquals("reopen textDone mismatch", SENTENCE_FAMILIES.length, res.textDone)

      Log.i(
        TAG,
        "phase2_reopen p1=$phase1Pid p2=$phase2Pid route=${res.route.name} samples=${res.samples} rms=${"%.4f".format(rms)}",
      )
      TestHelpers.emitResult(
        "06_process_kill_reopen",
        JSONObject()
          .put("dir_name", dir.name)
          .put("phase1_pid", phase1Pid)
          .put("phase2_pid", phase2Pid)
          .put("family", siren.model.family)
          .put("route", res.route.name)
          .put("sample_rate", siren.model.sampleRate)
          .put("samples", res.samples)
          .put("rms", rms)
          .put("text_done", res.textDone)
          .put("text_len", SENTENCE_FAMILIES.length)
          .put("first_audio_ms", res.firstOutputMs)
          .put("total_ms", res.totalMs),
      )
    }
  }

  @Test
  fun testAcceptanceBench() {
    val args = TestHelpers.args()
    val rawDir = args.getString("model_dir")?.trim().orEmpty()
    assertTrue("Missing -e model_dir instrumentation argument", rawDir.isNotEmpty())
    val routeRaw = args.getString("route")?.trim().takeUnless { it.isNullOrEmpty() } ?: "auto"
    val requestedRoute = TestHelpers.parseExplicitRoute(routeRaw)
    val voiceArg = args.getString("voice")?.trim().takeUnless { it.isNullOrEmpty() }
    val warmup = (args.getString("warmup")?.trim()?.toIntOrNull() ?: 1).coerceAtLeast(0)
    val repeats = (args.getString("repeats")?.trim()?.toIntOrNull() ?: 3).coerceAtLeast(1)
    val threads = (args.getString("threads")?.trim()?.toIntOrNull() ?: 2).coerceAtLeast(1)
    val tag = TestHelpers.sanitizeTag(args.getString("tag"), fallback = "bench")
    val rawTextFile = args.getString("text_file")?.trim().orEmpty()

    val stageStartNs = System.nanoTime()
    val (dir, accessMode) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)
    val text = if (rawTextFile.isNotEmpty()) {
      val (textFile, _) = TestHelpers.ensureReadableSingleFile(rawTextFile)
      textFile.readText(Charsets.UTF_8).trim()
    } else {
      LONG_PARAGRAPH
    }
    assertTrue("Bench text must be non-empty", text.isNotEmpty())
    val stageMs = (System.nanoTime() - stageStartNs) / 1_000_000.0

    val ctx = TestHelpers.targetContext()
    val loadStartNs = System.nanoTime()
    Siren.load(ctx, dir, SirenOptions(route = requestedRoute, threads = threads, wakeLock = true)).use { siren ->
      val loadMs = (System.nanoTime() - loadStartNs) / 1_000_000.0
      val (vmHwmAfterLoadKb, vmRssAfterLoadKb) = ProcMemory.readVmHwmAndRssKb()
      val speakOpts = SpeakOptions(voice = voiceArg)

      var coolFirstAudioMs: Double? = null
      var coolTotalMs: Double? = null
      var coolCpuMs: Double? = null
      var coolAudioMs: Double? = null
      var coolSamples: Long? = null
      var coolRms: Double? = null

      for (w in 0 until warmup) {
        val chunks = ArrayList<ShortArray>()
        val res = siren.speak(text, speakOpts) { chunk ->
          chunks.add(chunk.samples.copyOf())
          true
        }
        val rms = TestHelpers.computeRms(chunks)
        assertTrue("warmup[$w] samples must be > 0", res.samples > 0L)
        assertTrue("warmup[$w] rms=$rms too low", rms >= MIN_RMS)
        assertEquals("warmup[$w] textDone mismatch", text.length, res.textDone)
        if (w == 0) {
          coolFirstAudioMs = res.firstOutputMs
          coolTotalMs = res.totalMs
          coolCpuMs = res.cpuMs
          coolAudioMs = res.samples * 1000.0 / siren.model.sampleRate.toDouble()
          coolSamples = res.samples
          coolRms = rms
        }
      }

      val runsJson = JSONArray()
      for (rIdx in 0 until repeats) {
        val chunks = ArrayList<ShortArray>()
        val res = siren.speak(text, speakOpts) { chunk ->
          chunks.add(chunk.samples.copyOf())
          true
        }
        val rms = TestHelpers.computeRms(chunks)
        assertTrue("run[$rIdx] samples must be > 0", res.samples > 0L)
        assertTrue("run[$rIdx] rms=$rms too low", rms >= MIN_RMS)
        assertEquals("run[$rIdx] textDone mismatch", text.length, res.textDone)
        val audioMs = res.samples * 1000.0 / siren.model.sampleRate.toDouble()
        runsJson.put(
          JSONObject()
            .put("first_audio_ms", res.firstOutputMs)
            .put("total_ms", res.totalMs)
            .put("cpu_ms", res.cpuMs)
            .put("audio_ms", audioMs)
            .put("samples", res.samples)
            .put("rms", rms)
            .put("chunk_count", chunks.size)
            .put("fallbacks", res.fallbacks)
            .put("unknown_symbols", res.unknownSymbols)
            .put("text_done", res.textDone)
            .put("text_len", text.length),
        )
      }

      val (vmHwmKb, vmRssKb) = ProcMemory.readVmHwmAndRssKb()
      val report = JSONObject()
        .put("tag", tag)
        .put("dir_name", dir.name)
        .put("access_mode", accessMode)
        .put("family", siren.model.family)
        .put("model_id", siren.model.id)
        .put("sample_rate", siren.model.sampleRate)
        .put("route_requested", requestedRoute.name)
        .put("route_loaded", siren.route.name)
        .put("voice_requested", voiceArg ?: JSONObject.NULL)
        .put("threads", threads)
        .put("warmup", warmup)
        .put("repeats", repeats)
        .put("text_len", text.length)
        .put("stage_ms", stageMs)
        .put("load_ms", loadMs)
        .put("vm_hwm_after_load_kb", vmHwmAfterLoadKb)
        .put("vm_rss_after_load_kb", vmRssAfterLoadKb)
        .put("vm_hwm_kb", vmHwmKb)
        .put("vm_rss_kb", vmRssKb)
        .put("runs", runsJson)

      if (coolTotalMs != null) {
        report
          .put("cool_first_audio_ms", coolFirstAudioMs)
          .put("cool_total_ms", coolTotalMs)
          .put("cool_cpu_ms", coolCpuMs)
          .put("cool_audio_ms", coolAudioMs)
          .put("cool_samples", coolSamples)
          .put("cool_rms", coolRms)
      }

      Log.i(
        TAG,
        "accept_bench tag=$tag family=${siren.model.family} route=${siren.route.name} " +
          "loadMs=${"%.1f".format(loadMs)} stageMs=${"%.1f".format(stageMs)} " +
          "vmHwmKb=$vmHwmKb vmRssKb=$vmRssKb repeats=$repeats",
      )
      TestHelpers.emitResult("accept_bench_$tag", report)
    }
  }

  @Test
  fun testAcceptanceBehaviour() {
    val args = TestHelpers.args()
    val rawDirs = args.getString("family_dirs")?.trim().orEmpty()
    assertTrue("Missing -e family_dirs instrumentation argument", rawDirs.isNotEmpty())
    val rawFamilyPaths = rawDirs.split(",").map { it.trim() }.filter { it.isNotEmpty() }
    assertTrue("family_dirs must contain at least 3 directories", rawFamilyPaths.size >= 3)

    val rawMultiDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawMultiDir.isNotEmpty())
    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()

    val (multiDir, _) = TestHelpers.ensureReadableModelDir(rawMultiDir)
    assertTrue("Model directory missing: ${multiDir.absolutePath}", multiDir.isDirectory)
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)
    val familyDirs = rawFamilyPaths.map { TestHelpers.ensureReadableModelDir(it).first }
    for (d in familyDirs) {
      assertTrue("Model directory missing: ${d.absolutePath}", d.isDirectory)
    }

    val ctx = TestHelpers.targetContext()

    // --- 1. Criterion 13 (BUSY) & 2. Criterion 15 (yield -> Roar -> resume) ---
    var busyStatus = ""
    var busyFirstSamples = 0L
    var busyFirstTextDone = 0
    var yieldReturnedTrue = false
    var yieldMs = -1L
    var resumeMs = -1L
    var baselineSamples = 0L
    var baselineSentences = 0
    var segmentsBeforeResume = 0
    var segmentsAfterResume = 0
    var chunksDuringYieldDelta = -1
    var samplesBeforeResume = 0L
    var textEndBeforeResume = 0
    var rangesMatchBaseline = false
    var pcmExactMatch = false
    var pcmMaxAbsDiff = -1
    var pcmCosine = 0.0
    var resumedSamples = 0L
    var resumedTextDone = 0
    var resumedRms = 0.0
    var multiRouteName = ""
    var roarRoute = ""
    var roarProcessor = ""
    var roarWordHits = 0
    var roarWordTotal = 0
    var roarWordRecall = 0.0

    Siren.load(ctx, multiDir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2, wakeLock = true)).use { siren ->
      multiRouteName = siren.route.name
      assertEquals("Siren must load on NPU for yield->Roar NPU->resume proof", "NPU", multiRouteName)

      // 1. Concurrent speak() must throw SirenException(ErrorKind.ENGINE_BUSY) while first speak() completes cleanly.
      val busyFirstChunk = CountDownLatch(1)
      val busyReleaseCb = CountDownLatch(1)
      val busyWorkerErr = AtomicReference<Throwable?>(null)
      val busyWorkerChunks = ArrayList<ShortArray>()
      val busyWorkerRes = AtomicReference<dev.azaeldrm.siren.SpeakResult?>(null)

      val tBusy = Thread({
        try {
          val r = siren.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
            synchronized(busyWorkerChunks) { busyWorkerChunks.add(chunk.samples.copyOf()) }
            busyFirstChunk.countDown()
            busyReleaseCb.await(5, TimeUnit.SECONDS)
            true
          }
          busyWorkerRes.set(r)
        } catch (t: Throwable) {
          busyWorkerErr.set(t)
        }
      }, "siren-accept-busy")
      tBusy.start()

      assertTrue("timed out waiting for first chunk in BUSY check", busyFirstChunk.await(30, TimeUnit.SECONDS))
      try {
        try {
          siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { true }
          fail("expected SirenException(ErrorKind.ENGINE_BUSY) on concurrent speak()")
        } catch (se: SirenException) {
          busyStatus = se.kind.name
          assertEquals("expected ErrorKind.ENGINE_BUSY", ErrorKind.ENGINE_BUSY, se.kind)
        }
      } finally {
        busyReleaseCb.countDown()
      }

      tBusy.join(30_000L)
      assertTrue("BUSY worker thread did not finish", !tBusy.isAlive)
      assertNull("BUSY worker threw unexpected error: ${busyWorkerErr.get()}", busyWorkerErr.get())
      val rBusy = busyWorkerRes.get()
      assertNotNull("BUSY worker SpeakResult was null", rBusy)
      busyFirstSamples = rBusy!!.samples
      busyFirstTextDone = rBusy.textDone
      val busyRms = TestHelpers.computeRms(busyWorkerChunks)
      assertTrue("BUSY first speak samples must be > 0", busyFirstSamples > 0L)
      assertTrue("BUSY first speak rms=$busyRms too low", busyRms >= MIN_RMS)
      assertEquals("BUSY first speak textDone mismatch", LONG_PARAGRAPH.length, busyFirstTextDone)

      // 2a. Prepare synthetic 16 kHz PCM for Roar + uninterrupted baseline PCM & sentence ranges for LONG_PARAGRAPH.
      val roarSrcChunks = ArrayList<ShortArray>()
      siren.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        roarSrcChunks.add(chunk.samples.copyOf())
        true
      }
      val pcm16k = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(roarSrcChunks), siren.model.sampleRate)
      assertTrue("resampled PCM for Roar must be non-empty", pcm16k.isNotEmpty())

      val baselineChunks = ArrayList<ShortArray>()
      val baselineSegmentRanges = ArrayList<String>()
      val baseRes = siren.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        baselineChunks.add(chunk.samples.copyOf())
        if (chunk.segmentEnd) {
          baselineSegmentRanges.add("${chunk.segment}:${chunk.textStart}:${chunk.textEnd}")
        }
        true
      }
      baselineSamples = baseRes.samples
      baselineSentences = baselineSegmentRanges.size
      val baselinePcm = TestHelpers.concatPcm(baselineChunks)
      assertTrue("baseline samples must be > 0", baselineSamples > 0L)
      assertEquals("baseline PCM length mismatch", baselineSamples, baselinePcm.size.toLong())
      assertTrue("LONG_PARAGRAPH must have >= 2 sentences for post-sentence-1 yield proof, got $baselineSentences", baselineSentences >= 2)

      // 2b. Yield strictly AFTER sentence 1 finishes (< 1000 ms) -> run Roar while yielded -> resume -> prove zero lost/repeated words.
      val firstSentenceDone = CountDownLatch(1)
      val yieldCallArmed = CountDownLatch(1)
      val pauseTriggered = java.util.concurrent.atomic.AtomicBoolean(false)
      val yLock = Any()
      val yWorkerErr = AtomicReference<Throwable?>(null)
      val yWorkerChunks = ArrayList<ShortArray>()
      val ySegmentRanges = ArrayList<String>()
      var ySamplesSoFar = 0L
      var yLastSegmentTextEnd = 0
      val yWorkerRes = AtomicReference<dev.azaeldrm.siren.SpeakResult?>(null)

      val tYield = Thread({
        try {
          val r = siren.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
            synchronized(yLock) {
              yWorkerChunks.add(chunk.samples.copyOf())
              ySamplesSoFar += chunk.samples.size.toLong()
              if (chunk.segmentEnd) {
                ySegmentRanges.add("${chunk.segment}:${chunk.textStart}:${chunk.textEnd}")
                yLastSegmentTextEnd = chunk.textEnd
              }
            }
            if (chunk.segmentEnd && pauseTriggered.compareAndSet(false, true)) {
              firstSentenceDone.countDown()
              // Brief sync so main thread calls yieldHardware(1000) and sets yield_requested
              // before speak() starts sentence 2 (prevents fast NPU racing to completion).
              yieldCallArmed.await(5, TimeUnit.SECONDS)
              Thread.sleep(30L)
            }
            true
          }
          yWorkerRes.set(r)
        } catch (t: Throwable) {
          yWorkerErr.set(t)
        }
      }, "siren-accept-yield")
      tYield.start()

      assertTrue("timed out waiting for sentence 1 completion in yield check", firstSentenceDone.await(30, TimeUnit.SECONDS))
      val yStart = SystemClock.elapsedRealtime()
      yieldCallArmed.countDown()
      yieldReturnedTrue = siren.yieldHardware(1000)
      yieldMs = SystemClock.elapsedRealtime() - yStart
      try {
        assertTrue("yieldHardware(1000) should return true", yieldReturnedTrue)
        assertTrue("yieldHardware(1000) took ${yieldMs}ms >= 1000ms", yieldMs < 1000L)

        val chunksBeforeResume: Int
        synchronized(yLock) {
          segmentsBeforeResume = ySegmentRanges.size
          chunksBeforeResume = yWorkerChunks.size
          samplesBeforeResume = ySamplesSoFar
          textEndBeforeResume = yLastSegmentTextEnd
        }
        assertTrue(
          "yield must pause after sentence 1 (segmentsBeforeResume=$segmentsBeforeResume, total=$baselineSentences)",
          segmentsBeforeResume >= 1 && segmentsBeforeResume < baselineSentences,
        )
        assertTrue(
          "textEndBeforeResume=$textEndBeforeResume must lie strictly inside (0, ${LONG_PARAGRAPH.length})",
          textEndBeforeResume > 0 && textEndBeforeResume < LONG_PARAGRAPH.length,
        )

        val heard = runRoarNpuTranscribe(ctx, roarModelFile, pcm16k)
        roarRoute = heard.routeDetail.ifEmpty { heard.route.name }
        roarProcessor = heard.route.name
        assertEquals(
          "Roar must run on NPU while Siren is yielded (got processor=$roarProcessor, route=$roarRoute, fellBack=${heard.fellBack})",
          "NPU",
          roarProcessor,
        )
        assertTrue("Roar route must start with NPU while Siren is yielded (got $roarRoute)", roarRoute.startsWith("NPU"))
        val (hits, total) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, heard.text)
        roarWordHits = hits
        roarWordTotal = total
        roarWordRecall = if (total > 0) hits.toDouble() / total.toDouble() else 0.0
        assertTrue("Expected Roar recall >= 0.70 while yielded, got $roarWordRecall ($hits/$total)", roarWordRecall >= 0.70)

        val chunksAtEndOfYield = synchronized(yLock) { yWorkerChunks.size }
        chunksDuringYieldDelta = chunksAtEndOfYield - chunksBeforeResume
        assertEquals("Siren must emit 0 chunks while yielded for Roar", 0, chunksDuringYieldDelta)
      } finally {
        yieldCallArmed.countDown()
        val rStart = SystemClock.elapsedRealtime()
        siren.resumeHardware()
        resumeMs = SystemClock.elapsedRealtime() - rStart
      }

      tYield.join(30_000L)
      assertTrue("yield worker thread did not finish after resume", !tYield.isAlive)
      assertNull("yield worker threw unexpected error: ${yWorkerErr.get()}", yWorkerErr.get())
      val rResumed = yWorkerRes.get()
      assertNotNull("yield worker SpeakResult was null", rResumed)
      resumedSamples = rResumed!!.samples
      resumedTextDone = rResumed.textDone
      resumedRms = TestHelpers.computeRms(yWorkerChunks)
      val resumedPcm = TestHelpers.concatPcm(yWorkerChunks)
      segmentsAfterResume = ySegmentRanges.size - segmentsBeforeResume
      rangesMatchBaseline = (ySegmentRanges == baselineSegmentRanges)
      assertTrue("resumed samples must be > 0", resumedSamples > 0L)
      assertTrue("resumed rms=$resumedRms too low", resumedRms >= MIN_RMS)
      assertEquals("resumed textDone mismatch", LONG_PARAGRAPH.length, resumedTextDone)
      assertTrue("remaining sentences must be synthesized after resume (got $segmentsAfterResume)", segmentsAfterResume > 0)
      assertEquals("sentence ranges after yield/resume must match uninterrupted baseline exactly", baselineSegmentRanges, ySegmentRanges)
      assertEquals("resumed sample count must match uninterrupted baseline", baselineSamples, resumedSamples)

      var dot = 0.0
      var normA = 0.0
      var normB = 0.0
      var maxDiff = 0
      var exact = (baselinePcm.size == resumedPcm.size)
      val nCmp = minOf(baselinePcm.size, resumedPcm.size)
      for (i in 0 until nCmp) {
        val a = baselinePcm[i].toInt()
        val b = resumedPcm[i].toInt()
        val d = kotlin.math.abs(a - b)
        if (d != 0) exact = false
        if (d > maxDiff) maxDiff = d
        dot += a.toDouble() * b.toDouble()
        normA += a.toDouble() * a.toDouble()
        normB += b.toDouble() * b.toDouble()
      }
      pcmExactMatch = exact
      pcmMaxAbsDiff = maxDiff
      pcmCosine = if (normA > 0.0 && normB > 0.0) dot / kotlin.math.sqrt(normA * normB) else 0.0
      assertTrue(
        "resumed PCM diverged from uninterrupted baseline (cosine=$pcmCosine, maxAbsDiff=$pcmMaxAbsDiff)",
        pcmCosine >= 0.99,
      )
    }

    // --- 3. Criterion 25 (all 3 engines loaded simultaneously) ---
    val liveEngines = ArrayList<Siren>()
    val distinctFamilies = LinkedHashSet<String>()
    val liveResultsJson = JSONArray()
    var live3VmHwmKb = -1L
    var live3VmRssKb = -1L
    try {
      for (dir in familyDirs) {
        liveEngines.add(Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)))
      }
      for (engine in liveEngines) {
        val chunks = ArrayList<ShortArray>()
        val res = engine.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
          chunks.add(chunk.samples.copyOf())
          true
        }
        val rms = TestHelpers.computeRms(chunks)
        assertTrue("live3 samples must be > 0 for ${engine.model.family}", res.samples > 0L)
        assertTrue("live3 rms=$rms too low for ${engine.model.family}", rms >= MIN_RMS)
        assertEquals("live3 textDone mismatch for ${engine.model.family}", SENTENCE_FAMILIES.length, res.textDone)
        distinctFamilies.add(engine.model.family)
        liveResultsJson.put(
          JSONObject()
            .put("family", engine.model.family)
            .put("model_id", engine.model.id)
            .put("route", res.route.name)
            .put("samples", res.samples)
            .put("rms", rms)
            .put("text_done", res.textDone)
            .put("text_len", SENTENCE_FAMILIES.length)
            .put("total_ms", res.totalMs),
        )
      }
      val (hwm, rss) = ProcMemory.readVmHwmAndRssKb()
      live3VmHwmKb = hwm
      live3VmRssKb = rss
    } finally {
      for (engine in liveEngines) {
        runCatching { engine.close() }
      }
    }
    assertEquals("Expected ${familyDirs.size} distinct live families", familyDirs.size, distinctFamilies.size)

    Log.i(
      TAG,
      "accept_behaviour route=$multiRouteName busy=$busyStatus yield=$yieldReturnedTrue(${yieldMs}ms) resume=${resumeMs}ms " +
        "pauseSeg=$segmentsBeforeResume/$baselineSentences afterSeg=$segmentsAfterResume yieldDelta=$chunksDuringYieldDelta " +
        "roar=$roarRoute/$roarProcessor hits=$roarWordHits/$roarWordTotal " +
        "baseSmp=$baselineSamples resumedSmp=$resumedSamples rangesEq=$rangesMatchBaseline " +
        "pcmCos=$pcmCosine pcmMaxDiff=$pcmMaxAbsDiff live3=${distinctFamilies.size} " +
        "vmHwmKb=$live3VmHwmKb vmRssKb=$live3VmRssKb",
    )

    // ZERO spoken text or transcript text emitted!
    TestHelpers.emitResult(
      "accept_behaviour",
      JSONObject()
        .put("multi_route", multiRouteName)
        .put("busy_status", busyStatus)
        .put("busy_first_samples", busyFirstSamples)
        .put("busy_first_text_done", busyFirstTextDone)
        .put("busy_text_len", LONG_PARAGRAPH.length)
        .put("yield_returned_true", yieldReturnedTrue)
        .put("yield_ms", yieldMs)
        .put("resume_ms", resumeMs)
        .put("baseline_samples", baselineSamples)
        .put("baseline_sentences", baselineSentences)
        .put("segments_before_resume", segmentsBeforeResume)
        .put("segments_after_resume", segmentsAfterResume)
        .put("chunks_during_yield_delta", chunksDuringYieldDelta)
        .put("samples_before_resume", samplesBeforeResume)
        .put("text_end_before_resume", textEndBeforeResume)
        .put("ranges_match_baseline", rangesMatchBaseline)
        .put("pcm_exact_match", pcmExactMatch)
        .put("pcm_max_abs_diff", pcmMaxAbsDiff)
        .put("pcm_cosine", pcmCosine)
        .put("resumed_samples", resumedSamples)
        .put("resumed_text_done", resumedTextDone)
        .put("resumed_rms", resumedRms)
        .put("roar_access_mode", roarAccessMode)
        .put("roar_route", roarRoute)
        .put("roar_processor", roarProcessor)
        .put("roar_word_hits", roarWordHits)
        .put("roar_word_total", roarWordTotal)
        .put("roar_word_recall", roarWordRecall)
        .put("live_engines_count", liveEngines.size)
        .put("live_distinct_families", distinctFamilies.size)
        .put("live_engines_results", liveResultsJson)
        .put("vm_hwm_kb", live3VmHwmKb)
        .put("vm_rss_kb", live3VmRssKb),
    )
  }

  @Test
  fun testRoarSirenAlternatingCoexistence() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val rawRoarInputWav = args.getString("roar_input_wav")?.trim().orEmpty()
    val roarInputWavSha = args.getString("roar_input_wav_sha256")?.trim()

    val ctx = TestHelpers.targetContext()
    val roarInputSource: String
    val roarInputAccessMode: String
    val initialPcm16k: FloatArray
    if (rawRoarInputWav.isNotEmpty()) {
      val (wavFile, wavAccess) = TestHelpers.ensureReadableSingleFile(rawRoarInputWav, roarInputWavSha)
      assertTrue("roar_input_wav file missing: ${wavFile.absolutePath}", wavFile.isFile)
      roarInputSource = "wav"
      roarInputAccessMode = wavAccess
      initialPcm16k = readWavTo16kFloat(wavFile)
    } else {
      // CPU-only fallback keeps NPU completely untouched before Roar #1.
      roarInputSource = "cpu_synth"
      roarInputAccessMode = "internal"
      val cpuChunks = ArrayList<ShortArray>()
      val cpuSampleRate: Int
      Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.CPU, threads = 2)).use { cpuSiren ->
        assertEquals("fallback synth must run on CPU", dev.azaeldrm.siren.Route.CPU, cpuSiren.route)
        cpuSampleRate = cpuSiren.model.sampleRate
        val res = cpuSiren.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
          cpuChunks.add(chunk.samples.copyOf())
          true
        }
        assertEquals("fallback synth speak must run on CPU", dev.azaeldrm.siren.Route.CPU, res.route)
        assertTrue("fallback synth samples must be > 0", res.samples > 0L)
      }
      initialPcm16k = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(cpuChunks), cpuSampleRate)
    }
    assertTrue("initial 16 kHz PCM for Roar #1 must be non-empty", initialPcm16k.isNotEmpty())

    // 1. Roar #1 (strictly before Siren has ever opened NPU in this process).
    val (heard1, load1Ms) = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, initialPcm16k)
    val h1Route = heard1.routeDetail.ifEmpty { heard1.route.name }
    val h1Proc = heard1.route.name
    assertEquals(
      "Roar #1 must run on NPU (got processor=$h1Proc, route=$h1Route, fellBack=${heard1.fellBack})",
      "NPU",
      h1Proc,
    )
    assertTrue("Roar #1 route must start with NPU (got $h1Route)", h1Route.startsWith("NPU"))
    val (hits1, total1) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, heard1.text)
    val recall1 = if (total1 > 0) hits1.toDouble() / total1.toDouble() else 0.0
    assertTrue("Expected Roar #1 recall >= 0.70, got $recall1 ($hits1/$total1)", recall1 >= 0.70)

    // 2. Siren #1 on NPU.
    val siren1Chunks = ArrayList<ShortArray>()
    val sirenFamily: String
    val sirenSampleRate: Int
    val siren1LoadRoute: String
    val siren1SpeakRoute: String
    val siren1Fallbacks: Int
    val siren1Samples: Long
    val siren1Rms: Double
    val siren1FirstAudioMs: Double
    val siren1TotalMs: Double
    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      assertEquals("Siren #1 must load on NPU", dev.azaeldrm.siren.Route.NPU, siren.route)
      sirenFamily = siren.model.family
      sirenSampleRate = siren.model.sampleRate
      siren1LoadRoute = siren.route.name
      val res = siren.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        siren1Chunks.add(chunk.samples.copyOf())
        true
      }
      siren1SpeakRoute = res.route.name
      siren1Fallbacks = res.fallbacks
      siren1Samples = res.samples
      siren1Rms = TestHelpers.computeRms(siren1Chunks)
      siren1FirstAudioMs = res.firstOutputMs
      siren1TotalMs = res.totalMs
      assertEquals("Siren #1 speak must run on NPU", dev.azaeldrm.siren.Route.NPU, res.route)
      assertEquals("Siren #1 must have 0 fallbacks", 0, res.fallbacks)
      assertTrue("Siren #1 samples must be > 0", res.samples > 0L)
      assertTrue("Siren #1 rms=$siren1Rms too low", siren1Rms >= MIN_RMS)
    }
    val siren1Pcm16k = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(siren1Chunks), sirenSampleRate)
    assertTrue("resampled Siren #1 PCM must be non-empty", siren1Pcm16k.isNotEmpty())

    // 3. Roar #2 on NPU transcribing Siren #1 output.
    val (heard2, load2Ms) = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, siren1Pcm16k)
    val h2Route = heard2.routeDetail.ifEmpty { heard2.route.name }
    val h2Proc = heard2.route.name
    assertEquals(
      "Roar #2 must run on NPU (got processor=$h2Proc, route=$h2Route, fellBack=${heard2.fellBack})",
      "NPU",
      h2Proc,
    )
    assertTrue("Roar #2 route must start with NPU (got $h2Route)", h2Route.startsWith("NPU"))
    val (hits2, total2) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, heard2.text)
    val recall2 = if (total2 > 0) hits2.toDouble() / total2.toDouble() else 0.0
    assertTrue("Expected Roar #2 recall >= 0.70, got $recall2 ($hits2/$total2)", recall2 >= 0.70)

    // 4. Siren #2 on NPU.
    val siren2LoadRoute: String
    val siren2SpeakRoute: String
    val siren2Fallbacks: Int
    val siren2Samples: Long
    val siren2Rms: Double
    val siren2FirstAudioMs: Double
    val siren2TotalMs: Double
    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2)).use { siren ->
      assertEquals("Siren #2 must load on NPU", dev.azaeldrm.siren.Route.NPU, siren.route)
      siren2LoadRoute = siren.route.name
      val chunks2 = ArrayList<ShortArray>()
      val res2 = siren.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        chunks2.add(chunk.samples.copyOf())
        true
      }
      siren2SpeakRoute = res2.route.name
      siren2Fallbacks = res2.fallbacks
      siren2Samples = res2.samples
      siren2Rms = TestHelpers.computeRms(chunks2)
      siren2FirstAudioMs = res2.firstOutputMs
      siren2TotalMs = res2.totalMs
      assertEquals("Siren #2 speak must run on NPU", dev.azaeldrm.siren.Route.NPU, res2.route)
      assertEquals("Siren #2 must have 0 fallbacks", 0, res2.fallbacks)
      assertTrue("Siren #2 samples must be > 0", res2.samples > 0L)
      assertTrue("Siren #2 rms=$siren2Rms too low", siren2Rms >= MIN_RMS)
    }

    Log.i(
      TAG,
      "roar_siren_alt input=$roarInputSource r1=$h1Route/$h1Proc($hits1/$total1) " +
        "s1=$siren1SpeakRoute(fb=$siren1Fallbacks) r2=$h2Route/$h2Proc($hits2/$total2) " +
        "s2=$siren2SpeakRoute(fb=$siren2Fallbacks)",
    )

    // ZERO spoken text or transcript text emitted!
    TestHelpers.emitResult(
      "roar_siren_alternating",
      JSONObject()
        .put("dir_name", dir.name)
        .put("family", sirenFamily)
        .put("siren_sample_rate", sirenSampleRate)
        .put("roar_model_name", roarModelFile.name)
        .put("roar_access_mode", roarAccessMode)
        .put("roar_input_source", roarInputSource)
        .put("roar_input_access_mode", roarInputAccessMode)
        .put("roar_input_16k_samples", initialPcm16k.size)
        .put("roar1_processor", h1Proc)
        .put("roar1_route", h1Route)
        .put("roar1_fell_back", heard1.fellBack)
        .put("roar1_audio_ms", heard1.audioMs)
        .put("roar1_ms", heard1.totalMs)
        .put("roar1_load_ms", load1Ms)
        .put("roar1_wait_ms", heard1.hardwareWaitMs)
        .put("roar1_word_hits", hits1)
        .put("roar1_word_total", total1)
        .put("roar1_word_recall", recall1)
        .put("siren1_load_route", siren1LoadRoute)
        .put("siren1_speak_route", siren1SpeakRoute)
        .put("siren1_fallbacks", siren1Fallbacks)
        .put("siren1_samples", siren1Samples)
        .put("siren1_rms", siren1Rms)
        .put("siren1_first_audio_ms", siren1FirstAudioMs)
        .put("siren1_total_ms", siren1TotalMs)
        .put("siren1_pcm_16k_samples", siren1Pcm16k.size)
        .put("roar2_processor", h2Proc)
        .put("roar2_route", h2Route)
        .put("roar2_fell_back", heard2.fellBack)
        .put("roar2_audio_ms", heard2.audioMs)
        .put("roar2_ms", heard2.totalMs)
        .put("roar2_load_ms", load2Ms)
        .put("roar2_wait_ms", heard2.hardwareWaitMs)
        .put("roar2_word_hits", hits2)
        .put("roar2_word_total", total2)
        .put("roar2_word_recall", recall2)
        .put("siren2_load_route", siren2LoadRoute)
        .put("siren2_speak_route", siren2SpeakRoute)
        .put("siren2_fallbacks", siren2Fallbacks)
        .put("siren2_samples", siren2Samples)
        .put("siren2_rms", siren2Rms)
        .put("siren2_first_audio_ms", siren2FirstAudioMs)
        .put("siren2_total_ms", siren2TotalMs),
    )
  }

  @Test
  fun testTwoKokoroEnginesOneYields() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val ctx = TestHelpers.targetContext()
    var sirenA: Siren? = null
    var sirenB: Siren? = null
    try {
      val a = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      sirenA = a
      val b = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      sirenB = b
      assertEquals("sirenA must load on NPU", dev.azaeldrm.siren.Route.NPU, a.route)
      assertEquals("sirenB must load on NPU", dev.azaeldrm.siren.Route.NPU, b.route)

      val family = a.model.family
      val sampleRate = a.model.sampleRate

      // Prepare 16 kHz PCM for Roar from sirenA.
      val roarSrcChunks = ArrayList<ShortArray>()
      val roarPrepRes = a.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        roarSrcChunks.add(chunk.samples.copyOf())
        true
      }
      assertEquals("sirenA prep speak must run on NPU", dev.azaeldrm.siren.Route.NPU, roarPrepRes.route)
      assertEquals("sirenA prep speak must have 0 fallbacks", 0, roarPrepRes.fallbacks)
      val pcm16k = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(roarSrcChunks), sampleRate)
      assertTrue("resampled PCM for Roar must be non-empty", pcm16k.isNotEmpty())

      // Loaded-but-silent coexistence check: neither sirenA nor sirenB is yielded or closed.
      // After speak() finishes, Siren must hold no VTCM/HMX so Roar runs cleanly on NPU.
      val (silentHeard, silentLoadMs) = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, pcm16k)
      val silentRoute = silentHeard.routeDetail.ifEmpty { silentHeard.route.name }
      val silentProc = silentHeard.route.name
      assertEquals(
        "Roar must run on NPU while Siren is loaded-but-silent (got processor=$silentProc, route=$silentRoute, fellBack=${silentHeard.fellBack})",
        "NPU",
        silentProc,
      )
      assertTrue(
        "Roar route must start with NPU while Siren is loaded-but-silent (got $silentRoute)",
        silentRoute.startsWith("NPU"),
      )
      val (silentHits, silentTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, silentHeard.text)
      val silentRecall = if (silentTotal > 0) silentHits.toDouble() / silentTotal.toDouble() else 0.0
      assertTrue(
        "Expected silent-idle Roar recall >= 0.70, got $silentRecall ($silentHits/$silentTotal)",
        silentRecall >= 0.70,
      )

      // Capture uninterrupted baseline PCM for LONG_PARAGRAPH on sirenB (also measures re-acquire firstAudioMs after silent-idle Roar).
      val baselineChunks = ArrayList<ShortArray>()
      val baseRes = b.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        baselineChunks.add(chunk.samples.copyOf())
        true
      }
      assertEquals("sirenB baseline speak must run on NPU", dev.azaeldrm.siren.Route.NPU, baseRes.route)
      assertEquals("sirenB baseline speak must have 0 fallbacks", 0, baseRes.fallbacks)
      val baselinePcm = TestHelpers.concatPcm(baselineChunks)
      val baselineSamples = baseRes.samples
      assertTrue("baseline samples must be > 0", baselineSamples > 0L)
      assertEquals("baseline PCM length mismatch", baselineSamples, baselinePcm.size.toLong())

      // Start sirenB speaking LONG_PARAGRAPH on a background thread; yield sirenA while sirenB is active.
      val bFirstChunk = CountDownLatch(1)
      val bChunks = ArrayList<ShortArray>()
      val bErr = AtomicReference<Throwable?>(null)
      val bResRef = AtomicReference<dev.azaeldrm.siren.SpeakResult?>(null)
      val tB = Thread({
        try {
          val res = b.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
            synchronized(bChunks) { bChunks.add(chunk.samples.copyOf()) }
            bFirstChunk.countDown()
            true
          }
          bResRef.set(res)
        } catch (t: Throwable) {
          bErr.set(t)
        }
      }, "siren-two-b")
      tB.start()

      assertTrue("timed out waiting for first chunk from sirenB", bFirstChunk.await(30, TimeUnit.SECONDS))
      val bAliveDuringYieldA = tB.isAlive
      val yieldAStart = SystemClock.elapsedRealtime()
      val yieldAOk = a.yieldHardware(1000)
      val yieldAMs = SystemClock.elapsedRealtime() - yieldAStart
      assertTrue("sirenA.yieldHardware(1000) should return true", yieldAOk)
      assertTrue("sirenA.yieldHardware(1000) took ${yieldAMs}ms >= 1000ms", yieldAMs < 1000L)

      tB.join(30_000L)
      assertTrue("sirenB worker thread did not finish", !tB.isAlive)
      assertNull("sirenB threw unexpected error while sirenA yielded: ${bErr.get()}", bErr.get())
      val bRes = bResRef.get()
      assertNotNull("sirenB SpeakResult was null", bRes)
      assertEquals("sirenB must stay on NPU while sirenA yields", dev.azaeldrm.siren.Route.NPU, bRes!!.route)
      assertEquals("sirenB must have 0 fallbacks while sirenA yields", 0, bRes.fallbacks)
      assertEquals("sirenB samples must match baseline", baselineSamples, bRes.samples)
      val bPcm = synchronized(bChunks) { TestHelpers.concatPcm(bChunks) }
      val bDiff = comparePcm(baselinePcm, bPcm)
      assertTrue(
        "sirenB PCM diverged from baseline while sirenA yielded (cosine=${bDiff.cosine}, maxAbsDiff=${bDiff.maxAbsDiff})",
        bDiff.cosine >= 0.9999,
      )

      // Yield sirenB too so active_clients == 0 and VTCM is free for Roar.
      val yieldBStart = SystemClock.elapsedRealtime()
      val yieldBOk = b.yieldHardware(1000)
      val yieldBMs = SystemClock.elapsedRealtime() - yieldBStart
      assertTrue("sirenB.yieldHardware(1000) should return true", yieldBOk)
      assertTrue("sirenB.yieldHardware(1000) took ${yieldBMs}ms >= 1000ms", yieldBMs < 1000L)

      // Run Roar on NPU while both Siren engines are yielded.
      val (heard, heardLoadMs) = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, pcm16k)
      val heardRoute = heard.routeDetail.ifEmpty { heard.route.name }
      val heardProc = heard.route.name
      assertEquals(
        "Roar must run on NPU while both Siren engines are yielded (got processor=$heardProc, route=$heardRoute, fellBack=${heard.fellBack})",
        "NPU",
        heardProc,
      )
      assertTrue("Roar route must start with NPU (got $heardRoute)", heardRoute.startsWith("NPU"))
      val (hits, total) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, heard.text)
      val recall = if (total > 0) hits.toDouble() / total.toDouble() else 0.0
      assertTrue("Expected Roar recall >= 0.70, got $recall ($hits/$total)", recall >= 0.70)

      // Resume both engines (measuring resume ms for each) and verify both speak cleanly on NPU.
      val resumeAStart = SystemClock.elapsedRealtime()
      a.resumeHardware()
      val resumeAMs = SystemClock.elapsedRealtime() - resumeAStart

      val resumeBStart = SystemClock.elapsedRealtime()
      b.resumeHardware()
      val resumeBMs = SystemClock.elapsedRealtime() - resumeBStart

      val postAChunks = ArrayList<ShortArray>()
      val postARes = a.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        postAChunks.add(chunk.samples.copyOf())
        true
      }
      val postARms = TestHelpers.computeRms(postAChunks)
      assertEquals("post-resume sirenA must run on NPU", dev.azaeldrm.siren.Route.NPU, postARes.route)
      assertEquals("post-resume sirenA must have 0 fallbacks", 0, postARes.fallbacks)
      assertTrue("post-resume sirenA samples must be > 0", postARes.samples > 0L)
      assertTrue("post-resume sirenA rms=$postARms too low", postARms >= MIN_RMS)

      val postBChunks = ArrayList<ShortArray>()
      val postBRes = b.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        postBChunks.add(chunk.samples.copyOf())
        true
      }
      val postBRms = TestHelpers.computeRms(postBChunks)
      assertEquals("post-resume sirenB must run on NPU", dev.azaeldrm.siren.Route.NPU, postBRes.route)
      assertEquals("post-resume sirenB must have 0 fallbacks", 0, postBRes.fallbacks)
      assertTrue("post-resume sirenB samples must be > 0", postBRes.samples > 0L)
      assertTrue("post-resume sirenB rms=$postBRms too low", postBRms >= MIN_RMS)

      Log.i(
        TAG,
        "two_kokoro silentRoar=$silentRoute/$silentProc($silentHits/$silentTotal) " +
          "baseFirstMs=${"%.1f".format(baseRes.firstOutputMs)} " +
          "yieldA=$yieldAOk(${yieldAMs}ms) bAlive=$bAliveDuringYieldA bCos=${bDiff.cosine} " +
          "bExact=${bDiff.exactMatch} yieldB=$yieldBOk(${yieldBMs}ms) " +
          "roar=$heardRoute/$heardProc($hits/$total) " +
          "resumeA=${resumeAMs}ms postAFirstMs=${"%.1f".format(postARes.firstOutputMs)} " +
          "resumeB=${resumeBMs}ms postBFirstMs=${"%.1f".format(postBRes.firstOutputMs)}",
      )

      // ZERO spoken text or transcript text emitted!
      TestHelpers.emitResult(
        "two_kokoro_one_yields",
        JSONObject()
          .put("dir_name", dir.name)
          .put("family", family)
          .put("sample_rate", sampleRate)
          .put("roar_model_name", roarModelFile.name)
          .put("roar_access_mode", roarAccessMode)
          .put("siren_a_load_route", a.route.name)
          .put("siren_b_load_route", b.route.name)
          .put("silent_roar_processor", silentProc)
          .put("silent_roar_route", silentRoute)
          .put("silent_roar_fell_back", silentHeard.fellBack)
          .put("silent_roar_audio_ms", silentHeard.audioMs)
          .put("silent_roar_ms", silentHeard.totalMs)
          .put("silent_roar_load_ms", silentLoadMs)
          .put("silent_roar_wait_ms", silentHeard.hardwareWaitMs)
          .put("silent_roar_word_hits", silentHits)
          .put("silent_roar_word_total", silentTotal)
          .put("silent_roar_word_recall", silentRecall)
          .put("b_baseline_first_audio_ms", baseRes.firstOutputMs)
          .put("b_alive_during_yield_a", bAliveDuringYieldA)
          .put("yield_a_ok", yieldAOk)
          .put("yield_a_ms", yieldAMs)
          .put("baseline_samples", baselineSamples)
          .put("b_samples", bRes.samples)
          .put("b_route", bRes.route.name)
          .put("b_fallbacks", bRes.fallbacks)
          .put("b_first_audio_ms", bRes.firstOutputMs)
          .put("b_pcm_exact_match", bDiff.exactMatch)
          .put("b_pcm_max_abs_diff", bDiff.maxAbsDiff)
          .put("b_pcm_cosine", bDiff.cosine)
          .put("yield_b_ok", yieldBOk)
          .put("yield_b_ms", yieldBMs)
          .put("roar_processor", heardProc)
          .put("roar_route", heardRoute)
          .put("roar_fell_back", heard.fellBack)
          .put("roar_audio_ms", heard.audioMs)
          .put("roar_ms", heard.totalMs)
          .put("roar_load_ms", heardLoadMs)
          .put("roar_wait_ms", heard.hardwareWaitMs)
          .put("roar_word_hits", hits)
          .put("roar_word_total", total)
          .put("roar_word_recall", recall)
          .put("resume_a_ms", resumeAMs)
          .put("resume_b_ms", resumeBMs)
          .put("post_a_route", postARes.route.name)
          .put("post_a_fallbacks", postARes.fallbacks)
          .put("post_a_samples", postARes.samples)
          .put("post_a_rms", postARms)
          .put("post_a_first_audio_ms", postARes.firstOutputMs)
          .put("post_b_route", postBRes.route.name)
          .put("post_b_fallbacks", postBRes.fallbacks)
          .put("post_b_samples", postBRes.samples)
          .put("post_b_rms", postBRms)
          .put("post_b_first_audio_ms", postBRes.firstOutputMs),
      )
    } finally {
      runCatching { sirenA?.close() }
      runCatching { sirenB?.close() }
    }
  }

  @Test
  fun testCorruptModelLoadStatus() {
    val rawSourceDir = TestHelpers.args().getString("corrupt_source_dir")?.trim().orEmpty()
    assertTrue("Missing -e corrupt_source_dir instrumentation argument", rawSourceDir.isNotEmpty())
    val (sourceDir, _) = TestHelpers.ensureReadableModelDir(rawSourceDir)
    val sourceManifestFile = File(sourceDir, "siren.json")
    assertTrue("Missing manifest: ${sourceManifestFile.absolutePath}", sourceManifestFile.isFile)
    val sourceManifest = JSONObject(sourceManifestFile.readText(Charsets.UTF_8))
    val sourceFiles = sourceManifest.getJSONObject("files")
    val targetRole: String? = when {
      sourceFiles.has("model") && sourceFiles.getJSONObject("model").getString("path").endsWith(".gguf") -> "model"
      sourceFiles.has("backbone") && sourceFiles.getJSONObject("backbone").getString("path").endsWith(".gguf") -> "backbone"
      else -> {
        val sortedRoles = ArrayList<String>()
        val roleKeys = sourceFiles.keys()
        while (roleKeys.hasNext()) sortedRoles.add(roleKeys.next())
        sortedRoles.sort()
        sortedRoles.firstOrNull { role -> sourceFiles.getJSONObject(role).getString("path").endsWith(".gguf") }
      }
    }
    val corruptRole = targetRole ?: fail("No .gguf file entry found in ${sourceManifestFile.absolutePath}")

    val ctx = TestHelpers.targetContext()
    val root = File(ctx.cacheDir, "c22_load_proof")
    root.deleteRecursively()
    assertTrue("Failed to create temp dir ${root.absolutePath}", root.mkdirs())

    val casesJson = JSONArray()
    try {
      val companionBytes = ByteArray(1024) { i -> ((i * 73 + 19) and 0xFF).toByte() }
      val truncatedGgufHeader = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN).apply {
        put('G'.code.toByte())
        put('G'.code.toByte())
        put('U'.code.toByte())
        put('F'.code.toByte())
        putInt(3)
        putLong(1L)
        putLong(1L)
      }.array()
      val garbage1024 = ByteArray(1024) { i -> ((i * 131 + 47) and 0xFF).toByte() }
      val wrongVersion1024 = ByteArray(1024).also { buf ->
        buf[0] = 'G'.code.toByte()
        buf[1] = 'G'.code.toByte()
        buf[2] = 'U'.code.toByte()
        buf[3] = 'F'.code.toByte()
        buf[4] = 99.toByte()
        buf[5] = 0
        buf[6] = 0
        buf[7] = 0
      }

      data class CorruptCase(
        val name: String,
        val declaredSize: Long,
        val bytes: ByteArray,
      )

      val cases = listOf(
        CorruptCase(
          name = "a1_size_mismatch",
          declaredSize = 1024L,
          bytes = "CORRUPT_TRUNCATED".toByteArray(Charsets.US_ASCII),
        ),
        CorruptCase(
          name = "a2_truncated_gguf_header",
          declaredSize = 24L,
          bytes = truncatedGgufHeader,
        ),
        CorruptCase(
          name = "b_damaged_same_size",
          declaredSize = 1024L,
          bytes = garbage1024,
        ),
        CorruptCase(
          name = "c_wrong_gguf_version",
          declaredSize = 1024L,
          bytes = wrongVersion1024,
        ),
      )

      val routes = listOf(dev.azaeldrm.siren.Route.AUTO, dev.azaeldrm.siren.Route.CPU)
      for (case in cases) {
        val caseDir = File(root, case.name)
        assertTrue("Failed to create ${caseDir.absolutePath}", caseDir.mkdirs())

        val manifest = JSONObject(sourceManifest.toString())
        val filesObj = manifest.getJSONObject("files")
        val keys = filesObj.keys()
        while (keys.hasNext()) {
          val role = keys.next()
          val entry = filesObj.getJSONObject(role)
          val relPath = entry.getString("path")
          val outFile = File(caseDir, relPath)
          outFile.parentFile?.mkdirs()
          if (role == corruptRole) {
            outFile.writeBytes(case.bytes)
            entry.put("size", case.declaredSize)
            entry.put("sha256", TestHelpers.sha256File(outFile) ?: "0".repeat(64))
          } else {
            outFile.writeBytes(companionBytes)
            entry.put("size", companionBytes.size.toLong())
            entry.put("sha256", TestHelpers.sha256File(outFile) ?: "0".repeat(64))
          }
        }
        File(caseDir, "siren.json").writeText(manifest.toString(2), Charsets.UTF_8)

        for (route in routes) {
          var gotStatus: ErrorKind? = null
          try {
            val loaded = Siren.load(ctx, caseDir, SirenOptions(route = route, threads = 2))
            loaded.close()
            fail("Expected SirenException(ErrorKind.MODEL_INVALID) for ${case.name} on ${route.name}, but load succeeded")
          } catch (se: SirenException) {
            gotStatus = se.kind
            assertEquals(
              "Expected ErrorKind.MODEL_INVALID for ${case.name} on ${route.name}, got ${se.kind} (${se.message})",
              ErrorKind.MODEL_INVALID,
              se.kind,
            )
          }
          casesJson.put(
            JSONObject()
              .put("case", case.name)
              .put("route", route.name)
              .put("status", gotStatus?.name ?: "NONE")
              .put("status_code", gotStatus?.code ?: -1),
          )
        }
      }

      TestHelpers.emitResult(
        "c22_corrupt_load_status",
        JSONObject()
          .put("source_family", sourceManifest.optString("family", "unknown"))
          .put("corrupt_role", corruptRole)
          .put("case_count", cases.size)
          .put("route_count", routes.size)
          .put("results", casesJson),
      )
    } finally {
      root.deleteRecursively()
    }
  }

  @Test
  fun testRoarAndSirenBothStayLoaded() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val rawRoarInputWav = args.getString("roar_input_wav")?.trim().orEmpty()
    val roarInputWavSha = args.getString("roar_input_wav_sha256")?.trim()

    val ctx = TestHelpers.targetContext()
    val (initialPcm16k, roarInputSource) = loadInitialRoarPcm16k(ctx, dir, rawRoarInputWav, roarInputWavSha)

    val roarLoadStart = SystemClock.elapsedRealtime()
    val roar = Roar.load(ctx, roarModelFile, RoarOptions(route = dev.azaeldrm.roar.Route.AUTO))
    val roarLoadMs = (SystemClock.elapsedRealtime() - roarLoadStart).coerceAtLeast(0L)
    var siren: Siren? = null
    try {
      // 1. Load Roar and transcribe once (NO unload: Roar stays loaded for the whole test!).
      val initHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val initRoute = initHeard.routeDetail.ifEmpty { initHeard.route.name }
      val initProc = initHeard.route.name
      assertEquals(
        "Initial Roar must run on NPU (got processor=$initProc, route=$initRoute, fellBack=${initHeard.fellBack})",
        "NPU",
        initProc,
      )
      assertTrue("Initial Roar route must start with NPU (got $initRoute)", initRoute.startsWith("NPU"))
      val (initHits, initTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, initHeard.text)
      val initRecall = if (initTotal > 0) initHits.toDouble() / initTotal.toDouble() else 0.0
      assertTrue("Expected initial Roar recall >= 0.70, got $initRecall ($initHits/$initTotal)", initRecall >= 0.70)
      val adspAfterRoar = inspectAdspLibraryPath()

      // 2. Load Siren (AUTO) while Roar stays loaded and idle (NO roar.unload()): Siren MUST load on NPU.
      val s = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      siren = s
      Log.i(TAG, "both_loaded_siren_load_route=${s.route.name}")
      assertEquals(
        "Siren must load on NPU while Roar stays loaded (got route=${s.route})",
        dev.azaeldrm.siren.Route.NPU,
        s.route,
      )
      val adspAfterSirenLoad = inspectAdspLibraryPath()
      assertTrue(
        "ADSP_LIBRARY_PATH must retain both Siren and Roar entries after Siren load " +
          "(siren=${adspAfterSirenLoad.hasSirenEntry}, roar=${adspAfterSirenLoad.hasRoarEntry}, entries=${adspAfterSirenLoad.entryCount})",
        adspAfterSirenLoad.hasSirenEntry && adspAfterSirenLoad.hasRoarEntry,
      )
      assertTrue(
        "ADSP_LIBRARY_PATH must not have duplicate entries (count=${adspAfterSirenLoad.entryCount}, unique=${adspAfterSirenLoad.uniqueCount})",
        adspAfterSirenLoad.entryCount == adspAfterSirenLoad.uniqueCount,
      )

      val family = s.model.family
      val sampleRate = s.model.sampleRate

      // 3. 5 rounds: Siren speaks -> Roar transcribes that audio; both stay loaded, every step on NPU.
      val roundsJson = JSONArray()
      for (round in 1..5) {
        val spChunks = ArrayList<ShortArray>()
        val spRes = s.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
          spChunks.add(chunk.samples.copyOf())
          true
        }
        val spRms = TestHelpers.computeRms(spChunks)
        assertEquals("Round $round Siren must run on NPU", dev.azaeldrm.siren.Route.NPU, spRes.route)
        assertEquals("Round $round Siren must have 0 fallbacks", 0, spRes.fallbacks)
        assertTrue("Round $round Siren samples must be > 0", spRes.samples > 0L)
        assertTrue("Round $round Siren rms=$spRms too low", spRms >= MIN_RMS)

        val roundPcm16k = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(spChunks), sampleRate)
        assertTrue("Round $round resampled PCM must be non-empty", roundPcm16k.isNotEmpty())

        val rHeard = runRoarTranscribeNoUnload(roar, roundPcm16k)
        val rRoute = rHeard.routeDetail.ifEmpty { rHeard.route.name }
        val rProc = rHeard.route.name
        assertEquals(
          "Round $round Roar must run on NPU (got processor=$rProc, route=$rRoute, fellBack=${rHeard.fellBack})",
          "NPU",
          rProc,
        )
        assertTrue("Round $round Roar route must start with NPU (got $rRoute)", rRoute.startsWith("NPU"))
        val (rHits, rTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, rHeard.text)
        val rRecall = if (rTotal > 0) rHits.toDouble() / rTotal.toDouble() else 0.0
        assertTrue("Round $round expected Roar recall >= 0.70, got $rRecall ($rHits/$rTotal)", rRecall >= 0.70)

        roundsJson.put(
          JSONObject()
            .put("round", round)
            .put("siren_route", spRes.route.name)
            .put("siren_fallbacks", spRes.fallbacks)
            .put("siren_first_audio_ms", spRes.firstOutputMs)
            .put("siren_total_ms", spRes.totalMs)
            .put("siren_samples", spRes.samples)
            .put("siren_rms", spRms)
            .put("roar_route", rRoute)
            .put("roar_processor", rProc)
            .put("roar_fell_back", rHeard.fellBack)
            .put("roar_wait_ms", rHeard.hardwareWaitMs)
            .put("roar_ms", rHeard.totalMs)
            .put("roar_load_ms", 0L)
            .put("roar_word_hits", rHits)
            .put("roar_word_total", rTotal)
            .put("roar_word_recall", rRecall),
        )
      }

      // 4. Pause Siren after sentence 1 of LONG_PARAGRAPH, Roar transcribes on NPU (NO unload),
      //    resume Siren: resumed PCM and UTF-16 ranges must equal the uninterrupted baseline.
      val baselineChunks = ArrayList<ShortArray>()
      val baselineRanges = ArrayList<Pair<Int, Int>>()
      var baselineLastSeg = -1
      val baseRes = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        baselineChunks.add(chunk.samples.copyOf())
        if (chunk.segment != baselineLastSeg) {
          baselineRanges.add(chunk.textStart to chunk.textEnd)
          baselineLastSeg = chunk.segment
        }
        true
      }
      assertEquals("Baseline speak must run on NPU", dev.azaeldrm.siren.Route.NPU, baseRes.route)
      assertEquals("Baseline speak must have 0 fallbacks", 0, baseRes.fallbacks)
      assertTrue("Baseline must emit >= 2 sentences (got ${baselineRanges.size})", baselineRanges.size >= 2)
      val baselinePcm = TestHelpers.concatPcm(baselineChunks)
      assertEquals("Baseline sample count mismatch", baseRes.samples, baselinePcm.size.toLong())

      val yLock = Any()
      val yChunks = ArrayList<ShortArray>()
      val yRanges = ArrayList<Pair<Int, Int>>()
      var yLastSeg = -1
      val firstSegSeen = CountDownLatch(1)
      val yieldArmed = CountDownLatch(1)
      val yErr = AtomicReference<Throwable?>(null)
      val yResRef = AtomicReference<dev.azaeldrm.siren.SpeakResult?>(null)
      val tYield = Thread({
        try {
          val res = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
            val segJustFinished: Boolean
            synchronized(yLock) {
              yChunks.add(chunk.samples.copyOf())
              if (chunk.segment != yLastSeg) {
                yRanges.add(chunk.textStart to chunk.textEnd)
                yLastSeg = chunk.segment
              }
              segJustFinished = (yRanges.size == 1)
            }
            if (segJustFinished) {
              firstSegSeen.countDown()
              yieldArmed.await(5, TimeUnit.SECONDS)
            }
            true
          }
          yResRef.set(res)
        } catch (t: Throwable) {
          yErr.set(t)
        }
      }, "siren-both-loaded-yield")
      tYield.start()

      assertTrue("Timed out waiting for sentence 1", firstSegSeen.await(30, TimeUnit.SECONDS))
      var yieldReturnedTrue = false
      var yieldMs = -1L
      var resumeMs = -1L
      var segmentsBeforeResume = 0
      var chunksDuringYieldDelta = -1
      var midHeard: TranscribeResult? = null
      var midHits = 0
      var midTotal = 0
      var midRecall = 0.0
      try {
        val yStart = SystemClock.elapsedRealtime()
        val yThread = Thread({
          yieldReturnedTrue = s.yieldHardware(1000)
          yieldMs = SystemClock.elapsedRealtime() - yStart
        }, "siren-both-loaded-yield-caller")
        yThread.start()
        Thread.sleep(20)
        yieldArmed.countDown()
        yThread.join(10_000L)
        assertTrue("yieldHardware caller did not finish", !yThread.isAlive)
        assertTrue("yieldHardware(1000) must return true", yieldReturnedTrue)
        assertTrue("yieldHardware(1000) took ${yieldMs}ms >= 1000ms", yieldMs < 1000L)

        val chunksBeforeResume: Int
        synchronized(yLock) {
          segmentsBeforeResume = yRanges.size
          chunksBeforeResume = yChunks.size
        }
        assertTrue(
          "Yield must pause mid-paragraph (segmentsBeforeResume=$segmentsBeforeResume, total=${baselineRanges.size})",
          segmentsBeforeResume in 1 until baselineRanges.size,
        )

        val h = runRoarTranscribeNoUnload(roar, initialPcm16k)
        midHeard = h
        val midRoute = h.routeDetail.ifEmpty { h.route.name }
        val midProc = h.route.name
        assertEquals(
          "Mid-speech pause Roar must run on NPU (got processor=$midProc, route=$midRoute, fellBack=${h.fellBack})",
          "NPU",
          midProc,
        )
        assertTrue("Mid-speech pause Roar route must start with NPU (got $midRoute)", midRoute.startsWith("NPU"))
        val stats = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, h.text)
        midHits = stats.first
        midTotal = stats.second
        midRecall = if (midTotal > 0) midHits.toDouble() / midTotal.toDouble() else 0.0
        assertTrue("Expected mid-speech Roar recall >= 0.70, got $midRecall ($midHits/$midTotal)", midRecall >= 0.70)

        val chunksAtEndOfYield = synchronized(yLock) { yChunks.size }
        chunksDuringYieldDelta = chunksAtEndOfYield - chunksBeforeResume
        assertEquals("Siren must emit 0 chunks while yielded", 0, chunksDuringYieldDelta)
      } finally {
        yieldArmed.countDown()
        val rStart = SystemClock.elapsedRealtime()
        s.resumeHardware()
        resumeMs = SystemClock.elapsedRealtime() - rStart
      }

      tYield.join(30_000L)
      assertTrue("Paused speak thread did not finish after resume", !tYield.isAlive)
      assertNull("Paused speak threw unexpected error: ${yErr.get()}", yErr.get())
      val yRes = yResRef.get()
      assertNotNull("Paused speak result was null", yRes)
      assertEquals("Resumed speak must stay on NPU", dev.azaeldrm.siren.Route.NPU, yRes!!.route)
      assertEquals("Resumed speak must have 0 fallbacks", 0, yRes.fallbacks)
      assertEquals("Resumed textDone mismatch", LONG_PARAGRAPH.length, yRes.textDone)
      assertEquals("Resumed UTF-16 ranges must match baseline", baselineRanges, yRanges)
      val resumedPcm = TestHelpers.concatPcm(yChunks)
      val pcmDiff = comparePcm(baselinePcm, resumedPcm)
      assertEquals("Resumed sample count must match baseline", baseRes.samples, yRes.samples)
      assertTrue(
        "Resumed PCM must match baseline (exact=${pcmDiff.exactMatch}, maxDiff=${pcmDiff.maxAbsDiff}, cosine=${pcmDiff.cosine})",
        pcmDiff.exactMatch && pcmDiff.maxAbsDiff == 0,
      )

      val adspFinal = inspectAdspLibraryPath()
      assertTrue(
        "ADSP_LIBRARY_PATH must retain both Siren and Roar entries at end " +
          "(siren=${adspFinal.hasSirenEntry}, roar=${adspFinal.hasRoarEntry})",
        adspFinal.hasSirenEntry && adspFinal.hasRoarEntry,
      )
      assertTrue(
        "ADSP_LIBRARY_PATH must stay deduplicated (count=${adspFinal.entryCount}, unique=${adspFinal.uniqueCount})",
        adspFinal.entryCount == adspFinal.uniqueCount,
      )

      Log.i(
        TAG,
        "both_loaded initRoar=$initRoute/$initProc($initHits/$initTotal) " +
          "sirenLoad=${s.route.name} rounds=5 pauseSeg=$segmentsBeforeResume/${baselineRanges.size} " +
          "yield=${yieldMs}ms resume=${resumeMs}ms midRoar=${midHeard?.routeDetail}/${midHeard?.route?.name}($midHits/$midTotal) " +
          "pcmExact=${pcmDiff.exactMatch} adsp(siren=${adspFinal.hasSirenEntry},roar=${adspFinal.hasRoarEntry},n=${adspFinal.entryCount})",
      )

      // ZERO spoken text or transcript text emitted!
      TestHelpers.emitResult(
        "roar_siren_both_loaded",
        JSONObject()
          .put("dir_name", dir.name)
          .put("family", family)
          .put("sample_rate", sampleRate)
          .put("roar_model_name", roarModelFile.name)
          .put("roar_access_mode", roarAccessMode)
          .put("roar_input_source", roarInputSource)
          .put("init_roar_route", initRoute)
          .put("init_roar_processor", initProc)
          .put("init_roar_wait_ms", initHeard.hardwareWaitMs)
          .put("init_roar_ms", initHeard.totalMs)
          .put("init_roar_load_ms", roarLoadMs)
          .put("init_roar_word_hits", initHits)
          .put("init_roar_word_total", initTotal)
          .put("init_roar_word_recall", initRecall)
          .put("siren_load_route", s.route.name)
          .put("rounds", roundsJson)
          .put("baseline_first_audio_ms", baseRes.firstOutputMs)
          .put("baseline_total_ms", baseRes.totalMs)
          .put("baseline_samples", baseRes.samples)
          .put("baseline_sentences", baselineRanges.size)
          .put("yield_ms", yieldMs)
          .put("resume_ms", resumeMs)
          .put("segments_before_resume", segmentsBeforeResume)
          .put("chunks_during_yield_delta", chunksDuringYieldDelta)
          .put("mid_roar_route", midHeard?.routeDetail?.ifEmpty { midHeard.route.name } ?: "")
          .put("mid_roar_processor", midHeard?.route?.name ?: "")
          .put("mid_roar_wait_ms", midHeard?.hardwareWaitMs ?: -1.0)
          .put("mid_roar_ms", midHeard?.totalMs ?: -1.0)
          .put("mid_roar_word_hits", midHits)
          .put("mid_roar_word_total", midTotal)
          .put("mid_roar_word_recall", midRecall)
          .put("resumed_route", yRes.route.name)
          .put("resumed_fallbacks", yRes.fallbacks)
          .put("resumed_first_audio_ms", yRes.firstOutputMs)
          .put("resumed_total_ms", yRes.totalMs)
          .put("ranges_match_baseline", yRanges == baselineRanges)
          .put("pcm_exact_match", pcmDiff.exactMatch)
          .put("pcm_max_abs_diff", pcmDiff.maxAbsDiff)
          .put("pcm_cosine", pcmDiff.cosine)
          .put("adsp_after_roar_has_roar", adspAfterRoar.hasRoarEntry)
          .put("adsp_after_siren_load_has_siren", adspAfterSirenLoad.hasSirenEntry)
          .put("adsp_after_siren_load_has_roar", adspAfterSirenLoad.hasRoarEntry)
          .put("adsp_final_has_siren", adspFinal.hasSirenEntry)
          .put("adsp_final_has_roar", adspFinal.hasRoarEntry)
          .put("adsp_final_entry_count", adspFinal.entryCount)
          .put("adsp_final_unique_count", adspFinal.uniqueCount),
      )
    } finally {
      runCatching { siren?.close() }
      runCatching { roar.close() }
    }
  }

  @Test
  fun testRoarAndSirenOverlap() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val rawRoarInputWav = args.getString("roar_input_wav")?.trim().orEmpty()
    val roarInputWavSha = args.getString("roar_input_wav_sha256")?.trim()

    val ctx = TestHelpers.targetContext()
    val (initialPcm16k, roarInputSource) = loadInitialRoarPcm16k(ctx, dir, rawRoarInputWav, roarInputWavSha)

    val roar = Roar.load(ctx, roarModelFile, RoarOptions(route = dev.azaeldrm.roar.Route.AUTO))
    var siren: Siren? = null
    try {
      // Prime Roar once and load Siren (AUTO) so both engines are loaded before overlap.
      val primeHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val s = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      siren = s

      // Capture uninterrupted baseline ranges for LONG_PARAGRAPH.
      val baselineRanges = ArrayList<Pair<Int, Int>>()
      var baselineLastSeg = -1
      val baseRes = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        if (chunk.segment != baselineLastSeg) {
          baselineRanges.add(chunk.textStart to chunk.textEnd)
          baselineLastSeg = chunk.segment
        }
        true
      }
      assertEquals("Baseline textDone mismatch", LONG_PARAGRAPH.length, baseRes.textDone)
      assertTrue("Baseline must emit >= 2 sentences", baselineRanges.size >= 2)

      // Run Roar simultaneously while Siren speaks LONG_PARAGRAPH WITHOUT yielding/pausing.
      val overlapChunks = ArrayList<ShortArray>()
      val overlapRanges = ArrayList<Pair<Int, Int>>()
      var overlapLastSeg = -1
      val sirenStarted = CountDownLatch(1)
      val sirenErr = AtomicReference<Throwable?>(null)
      val sirenResRef = AtomicReference<dev.azaeldrm.siren.SpeakResult?>(null)
      val tSiren = Thread({
        try {
          val res = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
            synchronized(overlapChunks) {
              overlapChunks.add(chunk.samples.copyOf())
              if (chunk.segment != overlapLastSeg) {
                overlapRanges.add(chunk.textStart to chunk.textEnd)
                overlapLastSeg = chunk.segment
              }
            }
            sirenStarted.countDown()
            true
          }
          sirenResRef.set(res)
        } catch (t: Throwable) {
          sirenErr.set(t)
          sirenStarted.countDown()
        }
      }, "siren-overlap-speak")
      tSiren.start()

      assertTrue("Timed out waiting for Siren overlap speak to start", sirenStarted.await(30, TimeUnit.SECONDS))
      val sirenAliveWhenRoarStarted = tSiren.isAlive
      val overlapHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)

      tSiren.join(60_000L)
      assertTrue("Siren overlap speak hung (>60s)", !tSiren.isAlive)
      assertNull("Siren overlap speak threw error: ${sirenErr.get()}", sirenErr.get())
      val overlapSirenRes = sirenResRef.get()
      assertNotNull("Siren overlap SpeakResult was null", overlapSirenRes)
      val overlapSirenRms = synchronized(overlapChunks) { TestHelpers.computeRms(overlapChunks) }
      val rangesMatchBaseline = (overlapRanges == baselineRanges)
      assertEquals("Overlap Siren must speak all text once (textDone)", LONG_PARAGRAPH.length, overlapSirenRes!!.textDone)
      assertTrue("Overlap Siren samples must be > 0", overlapSirenRes.samples > 0L)
      assertTrue("Overlap Siren rms=$overlapSirenRms too low", overlapSirenRms >= MIN_RMS)
      assertTrue(
        "Overlap Siren UTF-16 ranges must match baseline without missing/repeated sentences " +
          "(baseline=${baselineRanges.size}, got=${overlapRanges.size})",
        rangesMatchBaseline,
      )

      val (ovHits, ovTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, overlapHeard.text)
      val ovRecall = if (ovTotal > 0) ovHits.toDouble() / ovTotal.toDouble() else 0.0
      assertTrue("Overlap Roar recall must be >= 0.70, got $ovRecall ($ovHits/$ovTotal)", ovRecall >= 0.70)

      // Next job for each engine after overlap completes (record whether each returns to NPU).
      val nextSirenChunks = ArrayList<ShortArray>()
      val nextSirenRes = s.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        nextSirenChunks.add(chunk.samples.copyOf())
        true
      }
      val nextSirenRms = TestHelpers.computeRms(nextSirenChunks)
      assertTrue("Post-overlap Siren samples must be > 0", nextSirenRes.samples > 0L)
      assertTrue("Post-overlap Siren rms=$nextSirenRms too low", nextSirenRms >= MIN_RMS)
      val sirenBackOnNpu = (nextSirenRes.route == dev.azaeldrm.siren.Route.NPU)

      val nextRoarHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val (nrHits, nrTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, nextRoarHeard.text)
      val nrRecall = if (nrTotal > 0) nrHits.toDouble() / nrTotal.toDouble() else 0.0
      assertTrue("Post-overlap Roar recall must be >= 0.70, got $nrRecall ($nrHits/$nrTotal)", nrRecall >= 0.70)
      val roarBackOnNpu = (nextRoarHeard.route == dev.azaeldrm.roar.Route.NPU)
      assertTrue(
        "Post-overlap Roar must return to NPU (got route=${nextRoarHeard.routeDetail}, processor=${nextRoarHeard.route.name})",
        roarBackOnNpu,
      )

      Log.i(
        TAG,
        "overlap primeRoar=${primeHeard.routeDetail}/${primeHeard.route.name} sirenLoad=${s.route.name} " +
          "aliveAtRoar=$sirenAliveWhenRoarStarted " +
          "ovSiren=${overlapSirenRes.route.name}(fb=${overlapSirenRes.fallbacks},rangesEq=$rangesMatchBaseline) " +
          "ovRoar=${overlapHeard.routeDetail}/${overlapHeard.route.name}(fb=${overlapHeard.fellBack},rec=${"%.2f".format(ovRecall)}) " +
          "nextSiren=${nextSirenRes.route.name}(fb=${nextSirenRes.fallbacks},npu=$sirenBackOnNpu) " +
          "nextRoar=${nextRoarHeard.routeDetail}/${nextRoarHeard.route.name}(fb=${nextRoarHeard.fellBack},npu=$roarBackOnNpu)",
      )

      // ZERO spoken text or transcript text emitted!
      TestHelpers.emitResult(
        "roar_siren_overlap",
        JSONObject()
          .put("dir_name", dir.name)
          .put("family", s.model.family)
          .put("roar_model_name", roarModelFile.name)
          .put("roar_access_mode", roarAccessMode)
          .put("roar_input_source", roarInputSource)
          .put("prime_roar_route", primeHeard.routeDetail.ifEmpty { primeHeard.route.name })
          .put("prime_roar_processor", primeHeard.route.name)
          .put("siren_load_route", s.route.name)
          .put("siren_alive_when_roar_started", sirenAliveWhenRoarStarted)
          .put("siren_overlap_route", overlapSirenRes.route.name)
          .put("siren_overlap_fallbacks", overlapSirenRes.fallbacks)
          .put("siren_overlap_first_audio_ms", overlapSirenRes.firstOutputMs)
          .put("siren_overlap_total_ms", overlapSirenRes.totalMs)
          .put("siren_overlap_samples", overlapSirenRes.samples)
          .put("siren_overlap_rms", overlapSirenRms)
          .put("siren_overlap_text_done", overlapSirenRes.textDone)
          .put("siren_overlap_text_len", LONG_PARAGRAPH.length)
          .put("siren_overlap_ranges_match_baseline", rangesMatchBaseline)
          .put("roar_overlap_route", overlapHeard.routeDetail.ifEmpty { overlapHeard.route.name })
          .put("roar_overlap_processor", overlapHeard.route.name)
          .put("roar_overlap_fell_back", overlapHeard.fellBack)
          .put("roar_overlap_wait_ms", overlapHeard.hardwareWaitMs)
          .put("roar_overlap_ms", overlapHeard.totalMs)
          .put("roar_overlap_word_hits", ovHits)
          .put("roar_overlap_word_total", ovTotal)
          .put("roar_overlap_word_recall", ovRecall)
          .put("siren_next_route", nextSirenRes.route.name)
          .put("siren_next_fallbacks", nextSirenRes.fallbacks)
          .put("siren_next_first_audio_ms", nextSirenRes.firstOutputMs)
          .put("siren_next_total_ms", nextSirenRes.totalMs)
          .put("siren_back_on_npu", sirenBackOnNpu)
          .put("roar_next_route", nextRoarHeard.routeDetail.ifEmpty { nextRoarHeard.route.name })
          .put("roar_next_processor", nextRoarHeard.route.name)
          .put("roar_next_fell_back", nextRoarHeard.fellBack)
          .put("roar_next_wait_ms", nextRoarHeard.hardwareWaitMs)
          .put("roar_next_ms", nextRoarHeard.totalMs)
          .put("roar_next_word_hits", nrHits)
          .put("roar_next_word_total", nrTotal)
          .put("roar_next_word_recall", nrRecall)
          .put("roar_back_on_npu", roarBackOnNpu),
      )
    } finally {
      runCatching { siren?.close() }
      runCatching { roar.close() }
    }
  }

  @Test
  fun testSirenStartsWhileRoarTranscribesLongRecording() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val roarSha = args.getString("roar_model_sha256")?.trim()
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val rawRoarInputWav = args.getString("roar_input_wav")?.trim().orEmpty()
    val roarInputWavSha = args.getString("roar_input_wav_sha256")?.trim()

    val ctx = TestHelpers.targetContext()
    val (initialPcm16k, roarInputSource) = loadInitialRoarPcm16k(ctx, dir, rawRoarInputWav, roarInputWavSha)

    val roarLoadStart = SystemClock.elapsedRealtime()
    val roar = Roar.load(ctx, roarModelFile, RoarOptions(route = dev.azaeldrm.roar.Route.AUTO))
    val roarLoadMs = (SystemClock.elapsedRealtime() - roarLoadStart).coerceAtLeast(0L)
    var siren: Siren? = null
    var tRoar: Thread? = null
    try {
      // 1. Prime Roar once and load Siren (AUTO) so both engines stay loaded for the whole test.
      val primeHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val primeRoute = primeHeard.routeDetail.ifEmpty { primeHeard.route.name }
      val primeProc = primeHeard.route.name
      assertEquals(
        "Prime Roar must run on NPU (got processor=$primeProc, route=$primeRoute, fellBack=${primeHeard.fellBack})",
        "NPU",
        primeProc,
      )
      assertTrue("Prime Roar route must start with NPU (got $primeRoute)", primeRoute.startsWith("NPU"))
      val (primeHits, primeTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, primeHeard.text)
      val primeRecall = if (primeTotal > 0) primeHits.toDouble() / primeTotal.toDouble() else 0.0
      assertTrue("Expected prime Roar recall >= 0.70, got $primeRecall ($primeHits/$primeTotal)", primeRecall >= 0.70)

      val s = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      siren = s
      assertEquals(
        "Siren must load on NPU while Roar stays loaded (got route=${s.route})",
        dev.azaeldrm.siren.Route.NPU,
        s.route,
      )

      // 2. Capture uninterrupted NPU baseline for LONG_PARAGRAPH.
      val baselineChunks = ArrayList<ShortArray>()
      val baselineRanges = ArrayList<Pair<Int, Int>>()
      var baselineLastSeg = -1
      val baseRes = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        baselineChunks.add(chunk.samples.copyOf())
        if (chunk.segment != baselineLastSeg) {
          baselineRanges.add(chunk.textStart to chunk.textEnd)
          baselineLastSeg = chunk.segment
        }
        true
      }
      assertEquals("Baseline speak must run on NPU", dev.azaeldrm.siren.Route.NPU, baseRes.route)
      assertEquals("Baseline speak must have 0 fallbacks", 0, baseRes.fallbacks)
      assertEquals("Baseline textDone mismatch", LONG_PARAGRAPH.length, baseRes.textDone)
      assertTrue("Baseline must emit >= 2 sentences (got ${baselineRanges.size})", baselineRanges.size >= 2)
      val baselineSamples = baseRes.samples
      assertTrue("Baseline samples must be > 0", baselineSamples > 0L)
      val baselinePcm = TestHelpers.concatPcm(baselineChunks)
      assertEquals("Baseline PCM length mismatch", baselineSamples, baselinePcm.size.toLong())
      val (vmHwmBeforeOverlapKb, vmRssBeforeOverlapKb) = ProcMemory.readVmHwmAndRssKb()

      // 3. Build a long 16 kHz recording (> 32 s, targeting ~35-40 s) so Whisper runs 2 full 30 s NPU windows.
      val gapSamples = 5_600 // 0.35 s silence at 16 kHz
      val minLongSamples = 35 * 16_000
      val perRep = initialPcm16k.size + gapSamples
      val reps = maxOf(2, (minLongSamples + gapSamples + perRep - 1) / perRep)
      val totalLongSamples = reps * initialPcm16k.size + (reps - 1) * gapSamples
      val longPcm16k = FloatArray(totalLongSamples)
      var copyOffset = 0
      for (i in 0 until reps) {
        initialPcm16k.copyInto(longPcm16k, destinationOffset = copyOffset)
        copyOffset += initialPcm16k.size
        if (i + 1 < reps) {
          copyOffset += gapSamples
        }
      }
      val longDurationS = longPcm16k.size / 16_000.0
      assertTrue("longPcm16k must exceed 32 s (got $longDurationS s)", longPcm16k.size > 32 * 16_000)

      // 4. Reverse overlap: start Roar on long recording, wait 150 ms so it holds VTCM, then start Siren.
      val roarHeardRef = AtomicReference<TranscribeResult?>(null)
      val roarErrRef = AtomicReference<Throwable?>(null)
      val roarEndElapsedMs = AtomicReference(-1L)
      val roarStartElapsedMs = SystemClock.elapsedRealtime()
      val roarThread = Thread({
        try {
          roarHeardRef.set(runRoarTranscribeNoUnload(roar, longPcm16k))
        } catch (t: Throwable) {
          roarErrRef.set(t)
        } finally {
          roarEndElapsedMs.set(SystemClock.elapsedRealtime())
        }
      }, "roar-reverse-overlap-long")
      tRoar = roarThread
      roarThread.start()

      Thread.sleep(150L)
      val roarAliveWhenSirenStarted = roarThread.isAlive

      val overlapChunks = ArrayList<ShortArray>()
      val overlapRanges = ArrayList<Pair<Int, Int>>()
      var overlapLastSeg = -1
      val sirenStartElapsedMs = SystemClock.elapsedRealtime()
      val overlapSirenRes = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        overlapChunks.add(chunk.samples.copyOf())
        if (chunk.segment != overlapLastSeg) {
          overlapRanges.add(chunk.textStart to chunk.textEnd)
          overlapLastSeg = chunk.segment
        }
        true
      }
      val sirenEndElapsedMs = SystemClock.elapsedRealtime()

      roarThread.join(60_000L)
      assertTrue("Roar long transcribe hung (>60s)", !roarThread.isAlive)
      assertNull("Roar long transcribe threw error: ${roarErrRef.get()}", roarErrRef.get())
      val longHeard = roarHeardRef.get()
      assertNotNull("Roar long transcribe returned null Heard", longHeard)

      val overlapSirenRms = TestHelpers.computeRms(overlapChunks)
      val overlapRangesMatchBaseline = (overlapRanges == baselineRanges)
      val overlapPcmDiff = comparePcm(baselinePcm, TestHelpers.concatPcm(overlapChunks))
      assertEquals("Overlap Siren must speak all text once (textDone)", LONG_PARAGRAPH.length, overlapSirenRes.textDone)
      assertTrue("Overlap Siren samples must be > 0", overlapSirenRes.samples > 0L)
      assertTrue("Overlap Siren rms=$overlapSirenRms too low", overlapSirenRms >= MIN_RMS)
      assertTrue(
        "Overlap Siren UTF-16 ranges must match baseline without missing/repeated sentences " +
          "(baseline=${baselineRanges.size}, got=${overlapRanges.size})",
        overlapRangesMatchBaseline,
      )

      val (longHits, longTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, longHeard!!.text)
      val longWordRecall = if (longTotal > 0) longHits.toDouble() / longTotal.toDouble() else 0.0
      assertTrue("Long Roar recall must be >= 0.70, got $longWordRecall ($longHits/$longTotal)", longWordRecall >= 0.70)

      val roarEndMs = roarEndElapsedMs.get()
      val roarWallMs = if (roarEndMs >= roarStartElapsedMs) roarEndMs - roarStartElapsedMs else -1L
      val sirenStartOffsetMs = sirenStartElapsedMs - roarStartElapsedMs
      val sirenWallMs = sirenEndElapsedMs - sirenStartElapsedMs
      val overlapObserved = roarAliveWhenSirenStarted && (roarEndMs > sirenStartElapsedMs)
      assertTrue(
        "Expected real overlap between Roar long transcribe and Siren speak " +
          "(roarAliveWhenSirenStarted=$roarAliveWhenSirenStarted, roarWallMs=$roarWallMs, " +
          "sirenStartOffsetMs=$sirenStartOffsetMs)",
        overlapObserved,
      )
      val (vmHwmAfterOverlapKb, vmRssAfterOverlapKb) = ProcMemory.readVmHwmAndRssKb()

      // 5. Rule 3 post-overlap recovery proof: NO reload of Siren or Roar!
      val nextSirenChunks = ArrayList<ShortArray>()
      val nextRanges = ArrayList<Pair<Int, Int>>()
      var nextLastSeg = -1
      val nextSirenRes = s.speak(LONG_PARAGRAPH, SpeakOptions()) { chunk ->
        nextSirenChunks.add(chunk.samples.copyOf())
        if (chunk.segment != nextLastSeg) {
          nextRanges.add(chunk.textStart to chunk.textEnd)
          nextLastSeg = chunk.segment
        }
        true
      }
      val nextSirenRms = TestHelpers.computeRms(nextSirenChunks)
      val nextPcm = TestHelpers.concatPcm(nextSirenChunks)
      val nextPcmDiff = comparePcm(baselinePcm, nextPcm)
      val nextRangesMatchBaseline = (nextRanges == baselineRanges)
      val sirenBackOnNpu = (nextSirenRes.route == dev.azaeldrm.siren.Route.NPU)

      assertEquals(
        "Post-overlap Siren must return to NPU without reload (got ${nextSirenRes.route})",
        dev.azaeldrm.siren.Route.NPU,
        nextSirenRes.route,
      )
      assertEquals(
        "Post-overlap Siren must have 0 fallbacks without reload (got ${nextSirenRes.fallbacks})",
        0,
        nextSirenRes.fallbacks,
      )
      assertEquals("Post-overlap Siren textDone mismatch", LONG_PARAGRAPH.length, nextSirenRes.textDone)
      assertTrue("Post-overlap Siren samples must be > 0", nextSirenRes.samples > 0L)
      assertTrue("Post-overlap Siren rms=$nextSirenRms too low", nextSirenRms >= MIN_RMS)
      assertEquals("Post-overlap Siren UTF-16 ranges must match baseline", baselineRanges, nextRanges)
      assertTrue(
        "Post-overlap Siren NPU PCM must be bit-identical to baseline " +
          "(exact=${nextPcmDiff.exactMatch}, maxDiff=${nextPcmDiff.maxAbsDiff}, cosine=${nextPcmDiff.cosine}, " +
          "baseLen=${baselinePcm.size}, nextLen=${nextPcm.size})",
        nextPcmDiff.exactMatch,
      )
      val (vmHwmAfterRecoveryKb, vmRssAfterRecoveryKb) = ProcMemory.readVmHwmAndRssKb()

      val nextRoarHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val (nrHits, nrTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, nextRoarHeard.text)
      val nextRoarRecall = if (nrTotal > 0) nrHits.toDouble() / nrTotal.toDouble() else 0.0
      assertTrue("Post-overlap Roar recall must be >= 0.70, got $nextRoarRecall ($nrHits/$nrTotal)", nextRoarRecall >= 0.70)
      val roarBackOnNpu = (nextRoarHeard.route == dev.azaeldrm.roar.Route.NPU)
      assertTrue(
        "Post-overlap Roar must return to NPU (got route=${nextRoarHeard.routeDetail}, processor=${nextRoarHeard.route.name})",
        roarBackOnNpu,
      )

      Log.i(
        TAG,
        "reverse_overlap_long primeRoar=$primeRoute/$primeProc sirenLoad=${s.route.name} " +
          "longDurS=${"%.2f".format(longDurationS)} reps=$reps roarAliveAtSiren=$roarAliveWhenSirenStarted " +
          "ovSiren=${overlapSirenRes.route.name}(fb=${overlapSirenRes.fallbacks},rangesEq=$overlapRangesMatchBaseline," +
          "firstMs=${"%.1f".format(overlapSirenRes.firstOutputMs)},totalMs=${"%.1f".format(overlapSirenRes.totalMs)}) " +
          "ovRoar=${longHeard.routeDetail}/${longHeard.route.name}(fb=${longHeard.fellBack},ms=${longHeard.totalMs},waitMs=${longHeard.hardwareWaitMs},rec=${"%.2f".format(longWordRecall)}) " +
          "nextSiren=${nextSirenRes.route.name}(fb=${nextSirenRes.fallbacks},npu=$sirenBackOnNpu,exact=${nextPcmDiff.exactMatch}) " +
          "nextRoar=${nextRoarHeard.routeDetail}/${nextRoarHeard.route.name}(fb=${nextRoarHeard.fellBack},npu=$roarBackOnNpu) " +
          "rssKb=$vmRssBeforeOverlapKb/$vmRssAfterOverlapKb/$vmRssAfterRecoveryKb " +
          "hwmKb=$vmHwmBeforeOverlapKb/$vmHwmAfterOverlapKb/$vmHwmAfterRecoveryKb",
      )

      // 6. Emit result (ZERO spoken or transcribed text!).
      TestHelpers.emitResult(
        "siren_starts_during_roar_long",
        JSONObject()
          .put("dir_name", dir.name)
          .put("family", s.model.family)
          .put("roar_model_name", roarModelFile.name)
          .put("roar_access_mode", roarAccessMode)
          .put("roar_input_source", roarInputSource)
          .put("prime_roar_route", primeRoute)
          .put("prime_roar_processor", primeProc)
          .put("prime_roar_wait_ms", primeHeard.hardwareWaitMs)
          .put("prime_roar_ms", primeHeard.totalMs)
          .put("prime_roar_load_ms", roarLoadMs)
          .put("prime_roar_word_hits", primeHits)
          .put("prime_roar_word_total", primeTotal)
          .put("prime_roar_word_recall", primeRecall)
          .put("siren_load_route", s.route.name)
          .put("siren_baseline_route", baseRes.route.name)
          .put("siren_baseline_fallbacks", baseRes.fallbacks)
          .put("siren_baseline_first_audio_ms", baseRes.firstOutputMs)
          .put("siren_baseline_total_ms", baseRes.totalMs)
          .put("siren_baseline_samples", baselineSamples)
          .put("siren_baseline_sentences", baselineRanges.size)
          .put("long_pcm_reps", reps)
          .put("long_pcm_gap_samples", gapSamples)
          .put("long_pcm_16k_samples", longPcm16k.size)
          .put("long_pcm_duration_s", longDurationS)
          .put("roar_alive_when_siren_started", roarAliveWhenSirenStarted)
          .put("overlap_observed", overlapObserved)
          .put("roar_wall_ms", roarWallMs)
          .put("siren_start_offset_ms", sirenStartOffsetMs)
          .put("siren_wall_ms", sirenWallMs)
          .put("siren_overlap_route", overlapSirenRes.route.name)
          .put("siren_overlap_fallbacks", overlapSirenRes.fallbacks)
          .put("siren_overlap_first_audio_ms", overlapSirenRes.firstOutputMs)
          .put("siren_overlap_total_ms", overlapSirenRes.totalMs)
          .put("siren_overlap_samples", overlapSirenRes.samples)
          .put("siren_overlap_rms", overlapSirenRms)
          .put("siren_overlap_text_done", overlapSirenRes.textDone)
          .put("siren_overlap_text_len", LONG_PARAGRAPH.length)
          .put("siren_overlap_ranges_match_baseline", overlapRangesMatchBaseline)
          .put("siren_overlap_pcm_exact_match", overlapPcmDiff.exactMatch)
          .put("siren_overlap_pcm_max_abs_diff", overlapPcmDiff.maxAbsDiff)
          .put("siren_overlap_pcm_cosine", overlapPcmDiff.cosine)
          .put("roar_overlap_route", longHeard.routeDetail.ifEmpty { longHeard.route.name })
          .put("roar_overlap_processor", longHeard.route.name)
          .put("roar_overlap_fell_back", longHeard.fellBack)
          .put("roar_overlap_wait_ms", longHeard.hardwareWaitMs)
          .put("roar_overlap_ms", longHeard.totalMs)
          .put("roar_overlap_audio_ms", longHeard.audioMs)
          .put("roar_overlap_word_hits", longHits)
          .put("roar_overlap_word_total", longTotal)
          .put("roar_overlap_word_recall", longWordRecall)
          .put("siren_next_route", nextSirenRes.route.name)
          .put("siren_next_fallbacks", nextSirenRes.fallbacks)
          .put("siren_next_first_audio_ms", nextSirenRes.firstOutputMs)
          .put("siren_next_total_ms", nextSirenRes.totalMs)
          .put("siren_next_samples", nextSirenRes.samples)
          .put("siren_next_rms", nextSirenRms)
          .put("siren_next_text_done", nextSirenRes.textDone)
          .put("siren_next_ranges_match_baseline", nextRangesMatchBaseline)
          .put("next_pcm_exact_match", nextPcmDiff.exactMatch)
          .put("next_pcm_max_abs_diff", nextPcmDiff.maxAbsDiff)
          .put("next_pcm_cosine", nextPcmDiff.cosine)
          .put("siren_back_on_npu", sirenBackOnNpu)
          .put("roar_next_route", nextRoarHeard.routeDetail.ifEmpty { nextRoarHeard.route.name })
          .put("roar_next_processor", nextRoarHeard.route.name)
          .put("roar_next_fell_back", nextRoarHeard.fellBack)
          .put("roar_next_wait_ms", nextRoarHeard.hardwareWaitMs)
          .put("roar_next_ms", nextRoarHeard.totalMs)
          .put("roar_next_word_hits", nrHits)
          .put("roar_next_word_total", nrTotal)
          .put("roar_next_word_recall", nextRoarRecall)
          .put("roar_back_on_npu", roarBackOnNpu)
          .put("vm_rss_before_overlap_kb", vmRssBeforeOverlapKb)
          .put("vm_hwm_before_overlap_kb", vmHwmBeforeOverlapKb)
          .put("vm_rss_after_overlap_kb", vmRssAfterOverlapKb)
          .put("vm_hwm_after_overlap_kb", vmHwmAfterOverlapKb)
          .put("vm_rss_after_recovery_kb", vmRssAfterRecoveryKb)
          .put("vm_hwm_after_recovery_kb", vmHwmAfterRecoveryKb),
      )
    } finally {
      runCatching { tRoar?.join(60_000L) }
      runCatching { siren?.close() }
      runCatching { roar.close() }
    }
  }

  /**
   * Murmur-style multi-speech overlap test (F2): Roar transcribes a long recording (>= 270 s of
   * dense speech -> 9+ Whisper 30 s windows, holding the NPU for >= 6 s) while Siren runs 5
   * separate short speeches back-to-back, followed by an 11 s idle window (to observe the 10 s
   * fallback idle drop on memory) and Speech 6 + Roar next job after Roar completes.
   */
  @Test
  fun testSirenShortSpeechesDuringLongRoarHold() {
    val args = TestHelpers.args()
    val rawDir = args.getString("multi_route_dir")?.trim().orEmpty()
    assertTrue("Missing -e multi_route_dir instrumentation argument", rawDir.isNotEmpty())
    val (dir, _) = TestHelpers.ensureReadableModelDir(rawDir)
    assertTrue("Model directory missing: ${dir.absolutePath}", dir.isDirectory)

    val rawRoarModel = args.getString("roar_model")?.trim().orEmpty()
    val roarSha = args.getString("roar_model_sha256")?.trim()
    assertTrue("Missing -e roar_model instrumentation argument", rawRoarModel.isNotEmpty())
    val (roarModelFile, roarAccessMode) = TestHelpers.ensureReadableSingleFile(rawRoarModel, roarSha)
    assertTrue("Roar model file missing: ${roarModelFile.absolutePath}", roarModelFile.isFile)

    val rawRoarInputWav = args.getString("roar_input_wav")?.trim().orEmpty()
    val roarInputWavSha = args.getString("roar_input_wav_sha256")?.trim()

    val ctx = TestHelpers.targetContext()
    val (initialPcm16k, roarInputSource) = loadInitialRoarPcm16k(ctx, dir, rawRoarInputWav, roarInputWavSha)

    val roar = Roar.load(ctx, roarModelFile, RoarOptions(route = dev.azaeldrm.roar.Route.AUTO))
    var siren: Siren? = null
    var tRoar: Thread? = null
    try {
      // 1. Prime Roar once and load Siren (AUTO) so both engines stay loaded.
      val primeHeard = runRoarTranscribeNoUnload(roar, initialPcm16k)
      val primeRoute = primeHeard.routeDetail.ifEmpty { primeHeard.route.name }
      val primeProc = primeHeard.route.name
      assertEquals(
        "Prime Roar must run on NPU (got processor=$primeProc, route=$primeRoute)",
        "NPU",
        primeProc,
      )
      assertTrue("Prime Roar route must start with NPU (got $primeRoute)", primeRoute.startsWith("NPU"))
      val (primeHits, primeTotal) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, primeHeard.text)
      val primeRecall = if (primeTotal > 0) primeHits.toDouble() / primeTotal.toDouble() else 0.0
      assertTrue("Expected prime Roar recall >= 0.70, got $primeRecall ($primeHits/$primeTotal)", primeRecall >= 0.70)

      val s = Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.AUTO, threads = 2))
      siren = s
      assertEquals(
        "Siren must load on NPU while Roar stays loaded (got route=${s.route})",
        dev.azaeldrm.siren.Route.NPU,
        s.route,
      )
      val sampleRate = s.model.sampleRate.toDouble()

      // 2. Capture uninterrupted NPU baseline for the post-hold speech (Speech 6).
      val baseChunks = ArrayList<ShortArray>()
      val baseRes = s.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
        baseChunks.add(chunk.samples.copyOf())
        true
      }
      assertEquals("Baseline speak must run on NPU", dev.azaeldrm.siren.Route.NPU, baseRes.route)
      assertEquals("Baseline speak must have 0 fallbacks", 0, baseRes.fallbacks)
      assertEquals("Baseline textDone mismatch", SENTENCE_FAMILIES.length, baseRes.textDone)
      val baselinePcm = TestHelpers.concatPcm(baseChunks)
      assertTrue("Baseline PCM must be non-empty", baselinePcm.isNotEmpty())
      val (vmHwmBeforeKb, vmRssBeforeKb) = ProcMemory.readVmHwmAndRssKb()

      // 3. Build a dense >= 270 s 16 kHz recording (~9 full 30 s Whisper windows) so Roar holds NPU >= 6 s.
      val gapSamples = 5_600 // 0.35 s silence at 16 kHz
      val minLongSamples = 270 * 16_000
      val perRep = initialPcm16k.size + gapSamples
      val reps = maxOf(6, (minLongSamples + gapSamples + perRep - 1) / perRep)
      val totalLongSamples = reps * initialPcm16k.size + (reps - 1) * gapSamples
      val longPcm16k = FloatArray(totalLongSamples)
      var copyOffset = 0
      for (i in 0 until reps) {
        initialPcm16k.copyInto(longPcm16k, destinationOffset = copyOffset)
        copyOffset += initialPcm16k.size
        if (i + 1 < reps) {
          copyOffset += gapSamples
        }
      }
      val longDurationS = longPcm16k.size / 16_000.0
      assertTrue("longPcm16k must exceed 240 s (got $longDurationS s)", longPcm16k.size > 240 * 16_000)

      // 4. Start Roar on long recording, wait 150 ms so it holds VTCM, then run 5 short speeches back-to-back.
      val roarHeardRef = AtomicReference<TranscribeResult?>(null)
      val roarErrRef = AtomicReference<Throwable?>(null)
      val roarEndElapsedMs = AtomicReference(-1L)
      val roarStartElapsedMs = SystemClock.elapsedRealtime()
      val roarThread = Thread({
        try {
          roarHeardRef.set(runRoarTranscribeNoUnload(roar, longPcm16k))
        } catch (t: Throwable) {
          roarErrRef.set(t)
        } finally {
          roarEndElapsedMs.set(SystemClock.elapsedRealtime())
        }
      }, "roar-long-hold-6s")
      tRoar = roarThread
      roarThread.start()

      Thread.sleep(150L)
      val roarAliveWhenSirenStarted = roarThread.isAlive
      val timelineStartMs = SystemClock.elapsedRealtime()

      val speechesJson = JSONArray()
      var vmRssDuringMaxKb = vmRssBeforeKb
      var vmHwmDuringMaxKb = vmHwmBeforeKb
      var prevPlayEndMs = 0.0
      var maxListenerGapMs = 0.0
      var totalListenerGapMs = 0.0
      var gpuLoadCount = 0
      var consecutiveGpuReloads = 0
      var sawGpuDuringHold = false
      var npuWindowGapsObserved = false
      var npuSpeechesDuringRoar = 0
      var prevRoute: dev.azaeldrm.siren.Route? = null

      for ((idx, text) in SHORT_HOLD_SPEECHES.withIndex()) {
        val speechIndex = idx + 1
        val roarAliveAtStart = roarThread.isAlive
        val callStartMs = (SystemClock.elapsedRealtime() - timelineStartMs).toDouble()
        val chunks = ArrayList<ShortArray>()
        var firstChunkAbsMs = -1.0
        val res = s.speak(text, SpeakOptions()) { chunk ->
          if (firstChunkAbsMs < 0.0 && chunk.samples.isNotEmpty()) {
            firstChunkAbsMs = (SystemClock.elapsedRealtime() - timelineStartMs).toDouble()
          }
          chunks.add(chunk.samples.copyOf())
          true
        }
        val callEndMs = (SystemClock.elapsedRealtime() - timelineStartMs).toDouble()
        val roarAliveAtEnd = roarThread.isAlive
        val rms = TestHelpers.computeRms(chunks)
        val audioMs = res.samples * 1000.0 / sampleRate
        val (hwmNowKb, rssNowKb) = ProcMemory.readVmHwmAndRssKb()
        if (rssNowKb > vmRssDuringMaxKb) vmRssDuringMaxKb = rssNowKb
        if (hwmNowKb > vmHwmDuringMaxKb) vmHwmDuringMaxKb = hwmNowKb

        assertEquals("Speech $speechIndex must speak all text", text.length, res.textDone)
        assertTrue("Speech $speechIndex samples must be > 0", res.samples > 0L)
        assertTrue("Speech $speechIndex rms=$rms too low", rms >= MIN_RMS)

        val effectiveFirstChunkMs = if (firstChunkAbsMs >= 0.0) firstChunkAbsMs else callStartMs + res.firstOutputMs
        val gapBeforeMs: Double
        val playStartMs: Double
        if (idx == 0) {
          gapBeforeMs = 0.0
          playStartMs = effectiveFirstChunkMs
        } else {
          gapBeforeMs = maxOf(0.0, effectiveFirstChunkMs - prevPlayEndMs)
          playStartMs = maxOf(prevPlayEndMs, effectiveFirstChunkMs)
          if (gapBeforeMs > maxListenerGapMs) maxListenerGapMs = gapBeforeMs
          totalListenerGapMs += gapBeforeMs
        }
        val playEndMs = maxOf(playStartMs + audioMs, callEndMs)
        prevPlayEndMs = playEndMs

        if (res.route == dev.azaeldrm.siren.Route.GPU) {
          if (res.fallbacks > 0) {
            gpuLoadCount += 1
            if (prevRoute == dev.azaeldrm.siren.Route.GPU) {
              consecutiveGpuReloads += 1
            }
          }
          sawGpuDuringHold = true
        } else if (res.route == dev.azaeldrm.siren.Route.NPU && roarAliveAtStart) {
          npuSpeechesDuringRoar += 1
          if (sawGpuDuringHold || roarAliveAtEnd) {
            npuWindowGapsObserved = true
          }
        }
        prevRoute = res.route

        speechesJson.put(
          JSONObject()
            .put("index", speechIndex)
            .put("route", res.route.name)
            .put("fallbacks", res.fallbacks)
            .put("first_audio_ms", res.firstOutputMs)
            .put("total_ms", res.totalMs)
            .put("audio_ms", audioMs)
            .put("samples", res.samples)
            .put("text_done", res.textDone)
            .put("text_len", text.length)
            .put("rms", rms)
            .put("call_start_ms", callStartMs)
            .put("first_chunk_ms", effectiveFirstChunkMs)
            .put("call_end_ms", callEndMs)
            .put("play_start_ms", playStartMs)
            .put("play_end_ms", playEndMs)
            .put("gap_before_ms", gapBeforeMs)
            .put("roar_alive_at_start", roarAliveAtStart)
            .put("roar_alive_at_end", roarAliveAtEnd)
            .put("vm_rss_kb", rssNowKb)
            .put("vm_hwm_kb", hwmNowKb),
        )
      }

      roarThread.join(190_000L)
      val roarHung = roarThread.isAlive
      val roarErr = roarErrRef.get()
      val longHeard = roarHeardRef.get()

      val (longHits, longTotal) = if (longHeard != null) {
        PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, longHeard.text)
      } else {
        0 to 0
      }
      val longWordRecall = if (longTotal > 0) longHits.toDouble() / longTotal.toDouble() else 0.0

      val roarEndMs = roarEndElapsedMs.get()
      val roarWallMs = if (roarEndMs >= roarStartElapsedMs) roarEndMs - roarStartElapsedMs else -1L
      val overlapObserved = roarAliveWhenSirenStarted && (roarEndMs > timelineStartMs)

      // 5. Record memory right after overlap, then wait 11 s idle (> 10 s idle drop timeout) and record memory again.
      val (vmHwmRightAfterKb, vmRssRightAfterKb) = ProcMemory.readVmHwmAndRssKb()
      Thread.sleep(11_000L)
      val (vmHwmAfterIdleKb, vmRssAfterIdleKb) = ProcMemory.readVmHwmAndRssKb()

      // 6. Speech 6 after Roar is done + 10 s idle: capture all fields before strict assertions.
      var speech6RouteName = ""
      var speech6Fallbacks = -1
      var speech6FirstAudioMs = -1.0
      var speech6TotalMs = -1.0
      var speech6AudioMs = -1.0
      var speech6Samples = -1L
      var speech6TextDone = -1
      var speech6Rms = 0.0
      var speech6ExactMatch = false
      var speech6MaxAbsDiff = -1
      var speech6Cosine = 0.0
      val speech6Err = runCatching {
        val speech6Chunks = ArrayList<ShortArray>()
        val speech6Res = s.speak(SENTENCE_FAMILIES, SpeakOptions()) { chunk ->
          speech6Chunks.add(chunk.samples.copyOf())
          true
        }
        speech6RouteName = speech6Res.route.name
        speech6Fallbacks = speech6Res.fallbacks
        speech6FirstAudioMs = speech6Res.firstOutputMs
        speech6TotalMs = speech6Res.totalMs
        speech6Samples = speech6Res.samples
        speech6TextDone = speech6Res.textDone
        speech6Rms = TestHelpers.computeRms(speech6Chunks)
        speech6AudioMs = speech6Res.samples * 1000.0 / sampleRate
        val speech6Pcm = TestHelpers.concatPcm(speech6Chunks)
        val speech6PcmDiff = comparePcm(baselinePcm, speech6Pcm)
        speech6ExactMatch = speech6PcmDiff.exactMatch
        speech6MaxAbsDiff = speech6PcmDiff.maxAbsDiff
        speech6Cosine = speech6PcmDiff.cosine
      }.exceptionOrNull()
      val (vmHwmAfterSpeech6Kb, vmRssAfterSpeech6Kb) = ProcMemory.readVmHwmAndRssKb()

      // 7. Roar next job after overlap: capture all fields before strict assertions.
      var nextRoarHeard: TranscribeResult? = null
      var nrHits = 0
      var nrTotal = 0
      var nextRoarRecall = 0.0
      var roarBackOnNpu = false
      val nextRoarErr = if (!roarHung) {
        runCatching {
          val nh = runRoarTranscribeNoUnload(roar, initialPcm16k)
          nextRoarHeard = nh
          val (hits, total) = PcmResampler.wordOverlapStats(ROAR_ROUNDTRIP_SENTENCE, nh.text)
          nrHits = hits
          nrTotal = total
          nextRoarRecall = if (nrTotal > 0) nrHits.toDouble() / nrTotal.toDouble() else 0.0
          roarBackOnNpu = (nh.route == dev.azaeldrm.roar.Route.NPU)
        }.exceptionOrNull()
      } else {
        IllegalStateException("skipped because Roar long hold thread hung")
      }

      // 8. Always emit Log.i and JSON BEFORE strict assertions so phone failures keep full telemetry.
      Log.i(
        TAG,
        "short_speeches_long_hold longDurS=${"%.1f".format(longDurationS)} roarWallMs=$roarWallMs " +
          "roarOv=${longHeard?.routeDetail ?: "null"}/${longHeard?.route?.name ?: "null"}(ms=${longHeard?.totalMs ?: -1.0}) " +
          "gpuLoads=$gpuLoadCount consecReloads=$consecutiveGpuReloads npuGaps=$npuWindowGapsObserved " +
          "maxGapMs=${"%.1f".format(maxListenerGapMs)} speech6=$speech6RouteName(fb=$speech6Fallbacks,exact=$speech6ExactMatch) " +
          "nextRoar=${nextRoarHeard?.routeDetail ?: "null"}/${nextRoarHeard?.route?.name ?: "null"}(npu=$roarBackOnNpu) " +
          "rssKb=before:$vmRssBeforeKb/duringMax:$vmRssDuringMaxKb/rightAfter:$vmRssRightAfterKb/after10sIdle:$vmRssAfterIdleKb/afterS6:$vmRssAfterSpeech6Kb",
      )

      // ZERO spoken or transcribed text emitted!
      TestHelpers.emitResult(
        "siren_short_speeches_during_long_hold",
        JSONObject()
          .put("dir_name", dir.name)
          .put("family", s.model.family)
          .put("sample_rate", s.model.sampleRate)
          .put("roar_model_name", roarModelFile.name)
          .put("roar_access_mode", roarAccessMode)
          .put("roar_input_source", roarInputSource)
          .put("prime_roar_route", primeRoute)
          .put("prime_roar_processor", primeProc)
          .put("siren_load_route", s.route.name)
          .put("long_pcm_reps", reps)
          .put("long_pcm_duration_s", longDurationS)
          .put("roar_wall_ms", roarWallMs)
          .put("roar_held_ge_6s", roarWallMs >= 6_000L)
          .put("roar_alive_when_siren_started", roarAliveWhenSirenStarted)
          .put("overlap_observed", overlapObserved)
          .put("roar_overlap_hung", roarHung)
          .put("roar_overlap_error", roarErr?.toString() ?: JSONObject.NULL)
          .put("roar_overlap_route", longHeard?.routeDetail?.ifEmpty { longHeard.route.name } ?: JSONObject.NULL)
          .put("roar_overlap_processor", longHeard?.route?.name ?: JSONObject.NULL)
          .put("roar_overlap_fell_back", longHeard?.fellBack ?: JSONObject.NULL)
          .put("roar_overlap_wait_ms", longHeard?.hardwareWaitMs ?: JSONObject.NULL)
          .put("roar_overlap_ms", longHeard?.totalMs ?: JSONObject.NULL)
          .put("roar_overlap_audio_ms", longHeard?.audioMs ?: JSONObject.NULL)
          .put("roar_overlap_word_hits", longHits)
          .put("roar_overlap_word_total", longTotal)
          .put("roar_overlap_word_recall", longWordRecall)
          .put("speeches", speechesJson)
          .put("gpu_load_count", gpuLoadCount)
          .put("consecutive_gpu_reload_fallbacks", consecutiveGpuReloads)
          .put("npu_window_gaps_observed", npuWindowGapsObserved)
          .put("npu_speeches_during_roar", npuSpeechesDuringRoar)
          .put("max_listener_gap_ms", maxListenerGapMs)
          .put("total_listener_gap_ms", totalListenerGapMs)
          .put("speech6_error", speech6Err?.toString() ?: JSONObject.NULL)
          .put("speech6_route", speech6RouteName)
          .put("speech6_fallbacks", speech6Fallbacks)
          .put("speech6_first_audio_ms", speech6FirstAudioMs)
          .put("speech6_total_ms", speech6TotalMs)
          .put("speech6_audio_ms", speech6AudioMs)
          .put("speech6_samples", speech6Samples)
          .put("speech6_text_done", speech6TextDone)
          .put("speech6_text_len", SENTENCE_FAMILIES.length)
          .put("speech6_rms", speech6Rms)
          .put("speech6_pcm_exact_match", speech6ExactMatch)
          .put("speech6_pcm_max_abs_diff", speech6MaxAbsDiff)
          .put("speech6_pcm_cosine", speech6Cosine)
          .put("roar_next_error", nextRoarErr?.toString() ?: JSONObject.NULL)
          .put("roar_next_route", nextRoarHeard?.routeDetail?.ifEmpty { nextRoarHeard.route.name } ?: JSONObject.NULL)
          .put("roar_next_processor", nextRoarHeard?.route?.name ?: JSONObject.NULL)
          .put("roar_next_fell_back", nextRoarHeard?.fellBack ?: JSONObject.NULL)
          .put("roar_next_wait_ms", nextRoarHeard?.hardwareWaitMs ?: JSONObject.NULL)
          .put("roar_next_ms", nextRoarHeard?.totalMs ?: JSONObject.NULL)
          .put("roar_next_word_hits", nrHits)
          .put("roar_next_word_total", nrTotal)
          .put("roar_next_word_recall", nextRoarRecall)
          .put("roar_back_on_npu", roarBackOnNpu)
          .put("vm_rss_before_kb", vmRssBeforeKb)
          .put("vm_hwm_before_kb", vmHwmBeforeKb)
          .put("vm_rss_during_max_kb", vmRssDuringMaxKb)
          .put("vm_hwm_during_max_kb", vmHwmDuringMaxKb)
          .put("vm_rss_right_after_kb", vmRssRightAfterKb)
          .put("vm_hwm_right_after_kb", vmHwmRightAfterKb)
          .put("vm_rss_after_10s_idle_kb", vmRssAfterIdleKb)
          .put("vm_hwm_after_10s_idle_kb", vmHwmAfterIdleKb)
          .put("vm_rss_after_speech6_kb", vmRssAfterSpeech6Kb)
          .put("vm_hwm_after_speech6_kb", vmHwmAfterSpeech6Kb),
      )

      // 9. Strict assertions AFTER JSON emission.
      assertTrue("Roar long hold transcribe hung (>190s)", !roarHung)
      assertNull("Roar long hold transcribe threw error: $roarErr", roarErr)
      assertNotNull("Roar long hold transcribe returned null Heard", longHeard)
      assertTrue("Long Roar recall must be >= 0.70, got $longWordRecall ($longHits/$longTotal)", longWordRecall >= 0.70)
      assertTrue(
        "Expected real overlap between Roar long hold and Siren short speeches " +
          "(roarAliveWhenSirenStarted=$roarAliveWhenSirenStarted, roarWallMs=$roarWallMs)",
        overlapObserved,
      )
      assertEquals(
        "Warm GPU fallback must never reload on consecutive GPU speeches",
        0,
        consecutiveGpuReloads,
      )
      if (!npuWindowGapsObserved) {
        assertTrue(
          "Expected at most one GPU load during continuous Roar hold (got gpuLoadCount=$gpuLoadCount)",
          gpuLoadCount <= 1,
        )
      }
      assertNull("Speech 6 threw error: $speech6Err", speech6Err)
      assertEquals(
        "Last speech (Speech 6) after Roar finishes must run on NPU (got $speech6RouteName)",
        "NPU",
        speech6RouteName,
      )
      assertEquals(
        "Last speech (Speech 6) must have 0 fallbacks (got $speech6Fallbacks)",
        0,
        speech6Fallbacks,
      )
      assertEquals("Speech 6 textDone mismatch", SENTENCE_FAMILIES.length, speech6TextDone)
      assertTrue("Speech 6 samples must be > 0", speech6Samples > 0L)
      assertTrue("Speech 6 rms=$speech6Rms too low", speech6Rms >= MIN_RMS)
      assertTrue(
        "Speech 6 NPU PCM must be bit-identical to baseline " +
          "(exact=$speech6ExactMatch, maxDiff=$speech6MaxAbsDiff, cosine=$speech6Cosine)",
        speech6ExactMatch,
      )
      assertNull("Post-overlap Roar threw error: $nextRoarErr", nextRoarErr)
      assertNotNull("Post-overlap Roar returned null Heard", nextRoarHeard)
      assertTrue("Post-overlap Roar recall must be >= 0.70, got $nextRoarRecall ($nrHits/$nrTotal)", nextRoarRecall >= 0.70)
      assertTrue(
        "Post-overlap Roar must return to NPU (got route=${nextRoarHeard!!.routeDetail}, processor=${nextRoarHeard.route.name})",
        roarBackOnNpu,
      )
    } finally {
      runCatching { tRoar?.join(120_000L) }
      runCatching { siren?.close() }
      runCatching { roar.close() }
    }
  }

  private data class AdspPathCheck(
    val hasSirenEntry: Boolean,
    val hasRoarEntry: Boolean,
    val entryCount: Int,
    val uniqueCount: Int,
  )

  private fun inspectAdspLibraryPath(): AdspPathCheck {
    val raw = Os.getenv("ADSP_LIBRARY_PATH").orEmpty()
    val entries = raw.split(Regex("[;:]")).map { it.trim() }.filter { it.isNotEmpty() }
    var hasSiren = false
    var hasRoar = false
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
    }
    return AdspPathCheck(
      hasSirenEntry = hasSiren,
      hasRoarEntry = hasRoar,
      entryCount = entries.size,
      uniqueCount = entries.toSet().size,
    )
  }

  private fun loadInitialRoarPcm16k(
    ctx: android.content.Context,
    dir: File,
    rawRoarInputWav: String,
    roarInputWavSha: String?,
  ): Pair<FloatArray, String> {
    if (rawRoarInputWav.isNotEmpty()) {
      val (wavFile, _) = TestHelpers.ensureReadableSingleFile(rawRoarInputWav, roarInputWavSha)
      assertTrue("roar_input_wav file missing: ${wavFile.absolutePath}", wavFile.isFile)
      val pcm = readWavTo16kFloat(wavFile)
      assertTrue("initial 16 kHz PCM from WAV must be non-empty", pcm.isNotEmpty())
      return pcm to "wav"
    }
    val cpuChunks = ArrayList<ShortArray>()
    val cpuSampleRate: Int
    Siren.load(ctx, dir, SirenOptions(route = dev.azaeldrm.siren.Route.CPU, threads = 2)).use { cpuSiren ->
      assertEquals("fallback synth must run on CPU", dev.azaeldrm.siren.Route.CPU, cpuSiren.route)
      cpuSampleRate = cpuSiren.model.sampleRate
      val res = cpuSiren.speak(ROAR_ROUNDTRIP_SENTENCE, SpeakOptions()) { chunk ->
        cpuChunks.add(chunk.samples.copyOf())
        true
      }
      assertEquals("fallback synth speak must run on CPU", dev.azaeldrm.siren.Route.CPU, res.route)
      assertTrue("fallback synth samples must be > 0", res.samples > 0L)
    }
    val pcm = PcmResampler.resampleTo16kFloat(TestHelpers.concatPcm(cpuChunks), cpuSampleRate)
    assertTrue("initial 16 kHz PCM from CPU synth must be non-empty", pcm.isNotEmpty())
    return pcm to "cpu_synth"
  }

  private fun runRoarTranscribeNoUnload(
    roar: Roar,
    pcm16k: FloatArray,
  ): TranscribeResult {
    return try {
      roar.transcribe(pcm16k, TranscribeOptions(language = "en"))
    } catch (e: RoarException) {
      throw AssertionError("Roar error: ${e.kind.name}")
    }
  }

  private data class PcmDiff(
    val exactMatch: Boolean,
    val maxAbsDiff: Int,
    val cosine: Double,
  )

  private fun comparePcm(baseline: ShortArray, actual: ShortArray): PcmDiff {
    var dot = 0.0
    var normA = 0.0
    var normB = 0.0
    var maxDiff = 0
    var exact = (baseline.size == actual.size)
    val nCmp = minOf(baseline.size, actual.size)
    for (i in 0 until nCmp) {
      val a = baseline[i].toInt()
      val b = actual[i].toInt()
      val d = kotlin.math.abs(a - b)
      if (d != 0) exact = false
      if (d > maxDiff) maxDiff = d
      dot += a.toDouble() * b.toDouble()
      normA += a.toDouble() * a.toDouble()
      normB += b.toDouble() * b.toDouble()
    }
    val cosine = if (normA > 0.0 && normB > 0.0) dot / kotlin.math.sqrt(normA * normB) else 0.0
    return PcmDiff(exactMatch = exact, maxAbsDiff = maxDiff, cosine = cosine)
  }

  private fun runRoarNpuTranscribe(
    ctx: android.content.Context,
    roarModelFile: File,
    pcm16k: FloatArray,
  ): TranscribeResult = runRoarNpuTranscribeWithLoadMs(ctx, roarModelFile, pcm16k).first

  private fun runRoarNpuTranscribeWithLoadMs(
    ctx: android.content.Context,
    roarModelFile: File,
    pcm16k: FloatArray,
  ): Pair<TranscribeResult, Long> {
    val loadStart = SystemClock.elapsedRealtime()
    return try {
      Roar.load(ctx, roarModelFile, RoarOptions(route = dev.azaeldrm.roar.Route.AUTO)).use { roar ->
        val loadMs = (SystemClock.elapsedRealtime() - loadStart).coerceAtLeast(0L)
        val res = roar.transcribe(pcm16k, TranscribeOptions(language = "en"))
        res to loadMs
      }
    } catch (e: RoarException) {
      throw AssertionError("Roar error: ${e.kind.name}")
    }
  }

  private fun readWavTo16kFloat(file: File): FloatArray {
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
          for (c in 0 until channels) {
            sum += bb.getShort(base + c * 2).toInt()
          }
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
        for (c in 0 until channels) {
          sum += bb.getFloat(base + c * 4)
        }
        val avg = (sum / channels.toFloat()).coerceIn(-1.0f, 1.0f)
        mono[i] = (avg * 32767.0f).toInt().coerceIn(-32768, 32767).toShort()
      }
      return PcmResampler.resampleTo16kFloat(mono, sampleRate)
    }

    throw IllegalArgumentException(
      "Unsupported WAV encoding in ${file.name}: format=$audioFormat bitsPerSample=$bitsPerSample",
    )
  }

  companion object {
    private const val TAG = "SirenCoreProof"
    private const val MIN_RMS = 0.005

    private const val SENTENCE_FAMILIES =
      "The clear morning breeze drifted gently across the quiet harbor."

    private const val ROAR_ROUNDTRIP_SENTENCE =
      "The quick brown fox jumps over the lazy dog near the quiet river."

    private const val LONG_PARAGRAPH =
      "Steady morning light crossed the quiet harbor as small boats drifted slowly along the stone pier. " +
        "Nearby, cool wind moved through tall pine trees above the narrow coastal road. " +
        "Every wave returned in an even rhythm while gulls circled high above the water. " +
        "Inside the wooden boathouse, ropes and brass lanterns hung in neat rows beside freshly painted oars. " +
        "By noon, the distant hills stood clear against a calm pale blue sky while the tide carried white foam past the rocks."

    private val SHORT_HOLD_SPEECHES = listOf(
      "The harbor ferry leaves at eight each morning from the north pier.",
      "Fresh rain cooled the stone courtyard before the bells began to ring.",
      "Two silver trains crossed the valley bridge under a bright winter sky.",
      "Small lanterns glowed along the market lane as evening settled in.",
      "Calm waters reflected the cedar ridge until the ferry turned home.",
    )
  }
}
