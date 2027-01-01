// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Context
import android.content.Intent
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.util.Collections
import java.util.concurrent.CountDownLatch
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

@RunWith(AndroidJUnit4::class)
class ThreeEnginesTierTest {

  private fun baseResult(
    mem: ThreeEnginesSupport.MemoryTracker,
    devStart: ThreeEnginesSupport.DeviceSnapshot,
    adsp: ThreeEnginesSupport.AdspPathSnapshot,
  ): JSONObject {
    val devEnd = ThreeEnginesSupport.readDeviceSnapshot()
    mem.finish()
    val obj = JSONObject().put("adsp_path", adsp.toJson())
    ThreeEnginesSupport.putDeviceSnapshots(obj, devStart, devEnd)
    mem.putInto(obj)
    return obj
  }

  private fun closeEnginesSafely(
    siren: TtsHandle?,
    sirenHung: AtomicBoolean,
    roar: AsrHandle?,
    roarHung: AtomicBoolean,
    aegon: LlmHandle?,
    aegonHung: AtomicBoolean,
  ) {
    if (roar != null && !roarHung.get()) {
      ThreeEnginesSupport.unloadAndCloseRoar(roar)
    }
    if (aegon != null && !aegonHung.get()) {
      runCatching { aegon.close() }
    }
    if (siren != null && !sirenHung.get()) {
      runCatching { siren.close() }
    }
  }

  // ---------------------------------------------------------------------------
  // Tier 1: Pairwise alternating turns (5 rounds each)
  // ---------------------------------------------------------------------------

  @Test
  fun testTier1PairTtsAsrTurns() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()

    var siren: TtsHandle? = null
    var roar: AsrHandle? = null
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = true, expectAegon = false, label = "tier1_tts_asr")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier1_tts_asr_base_siren")

      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier1_tts_asr_base_roar")
      mem.sample()

      val rounds = JSONArray()
      for (i in 1..5) {
        val sOut = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(sOut.result, expectExactPcm = true, label = "tier1_tts_asr_r${i}_siren")

        val rOut = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(rOut, label = "tier1_tts_asr_r${i}_roar", primeLoadMs = roarBase.loadMs)
        mem.sample()

        rounds.put(JSONObject().put("round", i).put("siren", sOut.result.toJson()).put("roar", rOut.toJson()))
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = true, expectAegon = false, label = "tier1_tts_asr_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("roar_initial_load_ms", r.initialLoadMs)
        .put("siren_baseline", sirenBase.result.toJson())
        .put("roar_baseline", roarBase.toJson())
        .put("rounds", rounds)
      TestHelpers.emitResult("tier1_pair_tts_asr", json)
    } finally {
      roar?.let { ThreeEnginesSupport.unloadAndCloseRoar(it) }
      runCatching { siren?.close() }
    }
  }

  @Test
  fun testTier1PairTtsLlmTurns() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    var siren: TtsHandle? = null
    var aegon: LlmHandle? = null
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier1_tts_llm")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier1_tts_llm_base_siren")

      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "tier1_tts_llm_base_aegon")
      mem.sample()

      val rounds = JSONArray()
      for (i in 1..5) {
        val sOut = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(sOut.result, expectExactPcm = true, label = "tier1_tts_llm_r${i}_siren")

        val aOut = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonNoReload(a, label = "tier1_tts_llm_r${i}_aegon")
        ThreeEnginesSupport.assertAegonHexagon(aOut, label = "tier1_tts_llm_r${i}_aegon", baseline = aegonBase)
        mem.sample()

        rounds.put(JSONObject().put("round", i).put("siren", sOut.result.toJson()).put("aegon", aOut.toJson()))
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier1_tts_llm_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("aegon_load_ms", a.loadMs)
        .put("siren_baseline", sirenBase.result.toJson())
        .put("aegon_baseline", aegonBase.toJson())
        .put("rounds", rounds)
      TestHelpers.emitResult("tier1_pair_tts_llm", json)
    } finally {
      runCatching { aegon?.close() }
      runCatching { siren?.close() }
    }
  }

  @Test
  fun testTier1PairAsrLlmTurns() {
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    try {
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = false, expectRoar = true, expectAegon = true, label = "tier1_asr_llm")

      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier1_asr_llm_base_roar")

      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "tier1_asr_llm_base_aegon")
      mem.sample()

      val rounds = JSONArray()
      for (i in 1..5) {
        val rOut = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(rOut, label = "tier1_asr_llm_r${i}_roar", primeLoadMs = roarBase.loadMs)

        val aOut = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonNoReload(a, label = "tier1_asr_llm_r${i}_aegon")
        ThreeEnginesSupport.assertAegonHexagon(aOut, label = "tier1_asr_llm_r${i}_aegon", baseline = aegonBase)
        mem.sample()

        rounds.put(JSONObject().put("round", i).put("roar", rOut.toJson()).put("aegon", aOut.toJson()))
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = false, expectRoar = true, expectAegon = true, label = "tier1_asr_llm_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("roar_initial_load_ms", r.initialLoadMs)
        .put("aegon_load_ms", a.loadMs)
        .put("roar_baseline", roarBase.toJson())
        .put("aegon_baseline", aegonBase.toJson())
        .put("rounds", rounds)
      TestHelpers.emitResult("tier1_pair_asr_llm", json)
    } finally {
      runCatching { aegon?.close() }
      roar?.let { ThreeEnginesSupport.unloadAndCloseRoar(it) }
    }
  }

  // ---------------------------------------------------------------------------
  // Tier 2: Pairwise overlaps (3 runs each direction) & concurrent load
  // ---------------------------------------------------------------------------

  @Test
  fun testTier2OverlapTtsAsr() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = true)
    val asrLongPcm16k = asrArgs.asrLongPcm16k!!
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()

    var siren: TtsHandle? = null
    var roar: AsrHandle? = null
    val sirenHung = AtomicBoolean(false)
    val roarHung = AtomicBoolean(false)
    val noAegonHung = AtomicBoolean(false)
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = true, expectAegon = false, label = "tier2_tts_asr")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier2_tts_asr_base_siren")
      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier2_tts_asr_base_roar")

      val dirARuns = JSONArray()
      for (run in 1..3) {
        val firstChunk = CountDownLatch(1)
        val sStart = AtomicLong(-1L)
        val sEnd = AtomicLong(-1L)
        val rStart = AtomicLong(-1L)
        val rEnd = AtomicLong(-1L)
        val sAliveAtRStart = AtomicBoolean(false)
        val sErr = AtomicReference<Throwable?>(null)
        val sRes = AtomicReference<ThreeEnginesSupport.SirenJobResult?>(null)
        val tSiren = Thread({
          try {
            sStart.set(SystemClock.elapsedRealtime())
            sRes.set(
              ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.LONG_PARAGRAPH) { _, _ ->
                firstChunk.countDown()
              }.result,
            )
          } catch (t: Throwable) {
            sErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sr_a_siren"))
          } finally {
            sEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sr-a-siren-$run")

        val rErr = AtomicReference<Throwable?>(null)
        val rRes = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
        val tRoar = Thread({
          try {
            assertTrue("Dir A run $run: timed out waiting for Siren first chunk", ThreeEnginesSupport.waitQuietly(firstChunk, 30_000L))
            sAliveAtRStart.set(tSiren.isAlive)
            rStart.set(SystemClock.elapsedRealtime())
            rRes.set(ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k))
          } catch (t: Throwable) {
            rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sr_a_roar"))
          } finally {
            rEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sr-a-roar-$run")

        tSiren.start()
        tRoar.start()
        try {
          tSiren.join(120_000L)
          tRoar.join(120_000L)
        } finally {
          ThreeEnginesSupport.joinWorkerOrMarkHung(tSiren, 90_000L, sirenHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        }
        assertTrue("Dir A run $run: Siren thread hung; refusing unsafe close", !sirenHung.get())
        assertTrue("Dir A run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        sErr.get()?.let { throw it }
        rErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(sStart.get(), sEnd.get(), rStart.get(), rEnd.get(), sAliveAtRStart.get())
        assertTrue("Dir A run $run: expected real overlap between Siren and Roar (offset=${timing.bStartOffsetMs}ms, sWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val sOverlap = sRes.get()!!
        val rOverlap = rRes.get()!!
        assertEquals("Dir A run $run: Siren full text mismatch", sOverlap.textLen, sOverlap.textDone)
        assertTrue("Dir A run $run: Siren rms too low", sOverlap.rms >= ThreeEnginesSupport.MIN_RMS)
        assertTrue("Dir A run $run: Roar recall=${rOverlap.wordRecall} < 0.70", rOverlap.wordRecall >= ThreeEnginesSupport.MIN_ROAR_RECALL)

        val postSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(postSiren.result, expectExactPcm = true, label = "t2_sr_a_r${run}_post_siren")
        val postRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_sr_a_r${run}_post_roar", primeLoadMs = roarBase.loadMs)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("siren_same_instance", true)
          .put("roar_load_ms_unchanged", postRoar.loadMs == 0L || postRoar.loadMs == roarBase.loadMs)
          .put("overlap_siren", sOverlap.toJson())
          .put("overlap_roar", rOverlap.toJson())
          .put("post_siren", postSiren.result.toJson())
          .put("post_roar", postRoar.toJson())
        timing.putInto(runJson)
        dirARuns.put(runJson)
      }

      val dirBRuns = JSONArray()
      for (run in 1..3) {
        val roarStarted = CountDownLatch(1)
        val rStart = AtomicLong(-1L)
        val rEnd = AtomicLong(-1L)
        val sStart = AtomicLong(-1L)
        val sEnd = AtomicLong(-1L)
        val rAliveAtSStart = AtomicBoolean(false)
        val rErr = AtomicReference<Throwable?>(null)
        val rRes = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
        val tRoar = Thread({
          try {
            rStart.set(SystemClock.elapsedRealtime())
            roarStarted.countDown()
            rRes.set(
              ThreeEnginesSupport.runRoarTranscribe(
                r,
                asrLongPcm16k,
                timeoutSec = 180L,
              ),
            )
          } catch (t: Throwable) {
            rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sr_b_roar"))
          } finally {
            rEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sr-b-roar-$run")

        val sErr = AtomicReference<Throwable?>(null)
        val sRes = AtomicReference<ThreeEnginesSupport.SirenJobResult?>(null)
        val tSiren = Thread({
          try {
            assertTrue("Dir B run $run: timed out waiting for Roar start", ThreeEnginesSupport.waitQuietly(roarStarted, 10_000L))
            Thread.sleep(150L)
            rAliveAtSStart.set(tRoar.isAlive)
            sStart.set(SystemClock.elapsedRealtime())
            sRes.set(ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE).result)
          } catch (t: Throwable) {
            sErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sr_b_siren"))
          } finally {
            sEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sr-b-siren-$run")

        tRoar.start()
        tSiren.start()
        try {
          tSiren.join(120_000L)
          tRoar.join(180_000L)
        } finally {
          ThreeEnginesSupport.joinWorkerOrMarkHung(tSiren, 90_000L, sirenHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        }
        assertTrue("Dir B run $run: Siren thread hung; refusing unsafe close", !sirenHung.get())
        assertTrue("Dir B run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        rErr.get()?.let { throw it }
        sErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(rStart.get(), rEnd.get(), sStart.get(), sEnd.get(), rAliveAtSStart.get())
        assertTrue("Dir B run $run: expected real overlap between Roar and Siren (offset=${timing.bStartOffsetMs}ms, rWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val sOverlap = sRes.get()!!
        val rOverlap = rRes.get()!!
        assertEquals("Dir B run $run: Siren full text mismatch", sOverlap.textLen, sOverlap.textDone)
        assertTrue("Dir B run $run: Siren rms too low", sOverlap.rms >= ThreeEnginesSupport.MIN_RMS)
        assertTrue("Dir B run $run: Roar long recall=${rOverlap.wordRecall} < 0.70", rOverlap.wordRecall >= ThreeEnginesSupport.MIN_ROAR_RECALL)

        val postSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(postSiren.result, expectExactPcm = true, label = "t2_sr_b_r${run}_post_siren")
        val postRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_sr_b_r${run}_post_roar", primeLoadMs = roarBase.loadMs)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("siren_same_instance", true)
          .put("roar_load_ms_unchanged", postRoar.loadMs == 0L || postRoar.loadMs == roarBase.loadMs)
          .put("overlap_siren", sOverlap.toJson())
          .put("overlap_roar", rOverlap.toJson())
          .put("post_siren", postSiren.result.toJson())
          .put("post_roar", postRoar.toJson())
        timing.putInto(runJson)
        dirBRuns.put(runJson)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = true, expectAegon = false, label = "tier2_tts_asr_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("direction_a_roar_during_siren", dirARuns)
        .put("direction_b_siren_during_roar", dirBRuns)
      TestHelpers.emitResult("tier2_overlap_tts_asr", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, roar, roarHung, null, noAegonHung)
    }
  }

  @Test
  fun testTier2OverlapTtsLlm() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var siren: TtsHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val noRoarHung = AtomicBoolean(false)
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier2_tts_llm")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier2_tts_llm_base_siren")
      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "tier2_tts_llm_base_aegon")

      val dirARuns = JSONArray()
      for (run in 1..3) {
        val aegonTokenSeen = CountDownLatch(1)
        val aStart = AtomicLong(-1L)
        val aEnd = AtomicLong(-1L)
        val sStart = AtomicLong(-1L)
        val sEnd = AtomicLong(-1L)
        val aAliveAtSStart = AtomicBoolean(false)
        val aErr = AtomicReference<Throwable?>(null)
        val aRes = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
        val tAegon = Thread({
          try {
            aStart.set(SystemClock.elapsedRealtime())
            aRes.set(
              ThreeEnginesSupport.runAegonGenerate(
                a,
                prompt,
                maxTokens = 128,
                allowError = true,
                onTokenSeen = { if (it >= 2) aegonTokenSeen.countDown() },
              ),
            )
          } catch (t: Throwable) {
            aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sa_a_aegon"))
          } finally {
            aEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sa-a-aegon-$run")

        val sErr = AtomicReference<Throwable?>(null)
        val sRes = AtomicReference<ThreeEnginesSupport.SirenJobResult?>(null)
        val tSiren = Thread({
          try {
            assertTrue("Dir A run $run: timed out waiting for Aegon token", ThreeEnginesSupport.waitQuietly(aegonTokenSeen, 60_000L))
            aAliveAtSStart.set(tAegon.isAlive)
            sStart.set(SystemClock.elapsedRealtime())
            sRes.set(ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE).result)
          } catch (t: Throwable) {
            sErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sa_a_siren"))
          } finally {
            sEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sa-a-siren-$run")

        tAegon.start()
        tSiren.start()
        try {
          tAegon.join(180_000L)
          tSiren.join(120_000L)
        } finally {
          if (tAegon.isAlive) runCatching { a.cancel() }
          ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tSiren, 90_000L, sirenHung)
        }
        assertTrue("Dir A run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        assertTrue("Dir A run $run: Siren thread hung; refusing unsafe close", !sirenHung.get())
        aErr.get()?.let { throw it }
        sErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(aStart.get(), aEnd.get(), sStart.get(), sEnd.get(), aAliveAtSStart.get())
        assertTrue("Dir A run $run: expected real overlap between Aegon and Siren (offset=${timing.bStartOffsetMs}ms, aWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val sOverlap = sRes.get()!!
        val aOverlap = aRes.get()!!
        assertEquals("Dir A run $run: Siren full text mismatch", sOverlap.textLen, sOverlap.textDone)
        assertTrue("Dir A run $run: Siren rms too low", sOverlap.rms >= ThreeEnginesSupport.MIN_RMS)

        val postSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(postSiren.result, expectExactPcm = true, label = "t2_sa_a_r${run}_post_siren")
        ThreeEnginesSupport.assertAegonNoReload(a, label = "t2_sa_a_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_sa_a_r${run}_post_aegon", baseline = aegonBase)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("siren_same_instance", true)
          .put("aegon_same_instance", true)
          .put("overlap_siren", sOverlap.toJson())
          .put("overlap_aegon", aOverlap.toJson())
          .put("post_siren", postSiren.result.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirARuns.put(runJson)
      }

      val dirBRuns = JSONArray()
      for (run in 1..3) {
        val sirenChunkSeen = CountDownLatch(1)
        val sStart = AtomicLong(-1L)
        val sEnd = AtomicLong(-1L)
        val aStart = AtomicLong(-1L)
        val aEnd = AtomicLong(-1L)
        val sAliveAtAStart = AtomicBoolean(false)
        val sErr = AtomicReference<Throwable?>(null)
        val sRes = AtomicReference<ThreeEnginesSupport.SirenJobResult?>(null)
        val tSiren = Thread({
          try {
            sStart.set(SystemClock.elapsedRealtime())
            sRes.set(
              ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.LONG_PARAGRAPH) { _, _ ->
                sirenChunkSeen.countDown()
              }.result,
            )
          } catch (t: Throwable) {
            sErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sa_b_siren"))
          } finally {
            sEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sa-b-siren-$run")

        val aErr = AtomicReference<Throwable?>(null)
        val aRes = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
        val tAegon = Thread({
          try {
            assertTrue("Dir B run $run: timed out waiting for Siren chunk", ThreeEnginesSupport.waitQuietly(sirenChunkSeen, 30_000L))
            sAliveAtAStart.set(tSiren.isAlive)
            aStart.set(SystemClock.elapsedRealtime())
            aRes.set(ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64, allowError = true))
          } catch (t: Throwable) {
            aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_sa_b_aegon"))
          } finally {
            aEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-sa-b-aegon-$run")

        tSiren.start()
        tAegon.start()
        try {
          tSiren.join(120_000L)
          tAegon.join(180_000L)
        } finally {
          if (tAegon.isAlive) runCatching { a.cancel() }
          ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tSiren, 90_000L, sirenHung)
        }
        assertTrue("Dir B run $run: Siren thread hung; refusing unsafe close", !sirenHung.get())
        assertTrue("Dir B run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        sErr.get()?.let { throw it }
        aErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(sStart.get(), sEnd.get(), aStart.get(), aEnd.get(), sAliveAtAStart.get())
        assertTrue("Dir B run $run: expected real overlap between Siren and Aegon (offset=${timing.bStartOffsetMs}ms, sWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val sOverlap = sRes.get()!!
        val aOverlap = aRes.get()!!
        assertEquals("Dir B run $run: Siren full text mismatch", sOverlap.textLen, sOverlap.textDone)
        assertTrue("Dir B run $run: Siren rms too low", sOverlap.rms >= ThreeEnginesSupport.MIN_RMS)

        val postSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(postSiren.result, expectExactPcm = true, label = "t2_sa_b_r${run}_post_siren")
        ThreeEnginesSupport.assertAegonNoReload(a, label = "t2_sa_b_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_sa_b_r${run}_post_aegon", baseline = aegonBase)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("siren_same_instance", true)
          .put("aegon_same_instance", true)
          .put("overlap_siren", sOverlap.toJson())
          .put("overlap_aegon", aOverlap.toJson())
          .put("post_siren", postSiren.result.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirBRuns.put(runJson)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier2_tts_llm_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("direction_a_siren_during_aegon", dirARuns)
        .put("direction_b_aegon_during_siren", dirBRuns)
      TestHelpers.emitResult("tier2_overlap_tts_llm", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, null, noRoarHung, aegon, aegonHung)
    }
  }

  @Test
  fun testTier2OverlapAsrLlm() {
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = true)
    val asrLongPcm16k = asrArgs.asrLongPcm16k!!
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    val roarHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val noSirenHung = AtomicBoolean(false)
    try {
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = false, expectRoar = true, expectAegon = true, label = "tier2_asr_llm")

      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier2_asr_llm_base_roar")
      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "tier2_asr_llm_base_aegon")

      val dirARuns = JSONArray()
      for (run in 1..3) {
        val aegonTokenSeen = CountDownLatch(1)
        val aStart = AtomicLong(-1L)
        val aEnd = AtomicLong(-1L)
        val rStart = AtomicLong(-1L)
        val rEnd = AtomicLong(-1L)
        val aAliveAtRStart = AtomicBoolean(false)
        val aErr = AtomicReference<Throwable?>(null)
        val aRes = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
        val tAegon = Thread({
          try {
            aStart.set(SystemClock.elapsedRealtime())
            aRes.set(
              ThreeEnginesSupport.runAegonGenerate(
                a,
                prompt,
                maxTokens = 128,
                allowError = true,
                onTokenSeen = { if (it >= 2) aegonTokenSeen.countDown() },
              ),
            )
          } catch (t: Throwable) {
            aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_ra_a_aegon"))
          } finally {
            aEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-ra-a-aegon-$run")

        val rErr = AtomicReference<Throwable?>(null)
        val rRes = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
        val tRoar = Thread({
          try {
            assertTrue("Dir A run $run: timed out waiting for Aegon token", ThreeEnginesSupport.waitQuietly(aegonTokenSeen, 60_000L))
            aAliveAtRStart.set(tAegon.isAlive)
            rStart.set(SystemClock.elapsedRealtime())
            rRes.set(
              ThreeEnginesSupport.runRoarTranscribe(
                r,
                asrArgs.asrPcm16k,
                allowError = true,
              ),
            )
          } catch (t: Throwable) {
            rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_ra_a_roar"))
          } finally {
            rEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-ra-a-roar-$run")

        tAegon.start()
        tRoar.start()
        try {
          tAegon.join(180_000L)
          tRoar.join(120_000L)
        } finally {
          if (tAegon.isAlive) runCatching { a.cancel() }
          ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        }
        assertTrue("Dir A run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        assertTrue("Dir A run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        aErr.get()?.let { throw it }
        rErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(aStart.get(), aEnd.get(), rStart.get(), rEnd.get(), aAliveAtRStart.get())
        assertTrue("Dir A run $run: expected real overlap between Aegon and Roar (offset=${timing.bStartOffsetMs}ms, aWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val postRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_ra_a_r${run}_post_roar", primeLoadMs = roarBase.loadMs)
        ThreeEnginesSupport.assertAegonNoReload(a, label = "t2_ra_a_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_ra_a_r${run}_post_aegon", baseline = aegonBase)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("roar_load_ms_unchanged", postRoar.loadMs == 0L || postRoar.loadMs == roarBase.loadMs)
          .put("aegon_same_instance", true)
          .put("overlap_roar", rRes.get()!!.toJson())
          .put("overlap_aegon", aRes.get()!!.toJson())
          .put("post_roar", postRoar.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirARuns.put(runJson)
      }

      val dirBRuns = JSONArray()
      for (run in 1..3) {
        val roarStarted = CountDownLatch(1)
        val rStart = AtomicLong(-1L)
        val rEnd = AtomicLong(-1L)
        val aStart = AtomicLong(-1L)
        val aEnd = AtomicLong(-1L)
        val rAliveAtAStart = AtomicBoolean(false)
        val rErr = AtomicReference<Throwable?>(null)
        val rRes = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
        val tRoar = Thread({
          try {
            rStart.set(SystemClock.elapsedRealtime())
            roarStarted.countDown()
            rRes.set(
              ThreeEnginesSupport.runRoarTranscribe(
                r,
                asrLongPcm16k,
                timeoutSec = 180L,
                allowError = true,
              ),
            )
          } catch (t: Throwable) {
            rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_ra_b_roar"))
          } finally {
            rEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-ra-b-roar-$run")

        val aErr = AtomicReference<Throwable?>(null)
        val aRes = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
        val tAegon = Thread({
          try {
            assertTrue("Dir B run $run: timed out waiting for Roar start", ThreeEnginesSupport.waitQuietly(roarStarted, 10_000L))
            Thread.sleep(150L)
            rAliveAtAStart.set(tRoar.isAlive)
            aStart.set(SystemClock.elapsedRealtime())
            aRes.set(ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64, allowError = true))
          } catch (t: Throwable) {
            aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_ra_b_aegon"))
          } finally {
            aEnd.set(SystemClock.elapsedRealtime())
          }
        }, "t2-ra-b-aegon-$run")

        tRoar.start()
        tAegon.start()
        try {
          tRoar.join(180_000L)
          tAegon.join(180_000L)
        } finally {
          if (tAegon.isAlive) runCatching { a.cancel() }
          ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        }
        assertTrue("Dir B run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        assertTrue("Dir B run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        rErr.get()?.let { throw it }
        aErr.get()?.let { throw it }

        val timing = ThreeEnginesSupport.OverlapTiming(rStart.get(), rEnd.get(), aStart.get(), aEnd.get(), rAliveAtAStart.get())
        assertTrue("Dir B run $run: expected real overlap between Roar and Aegon (offset=${timing.bStartOffsetMs}ms, rWall=${timing.aWallMs}ms, alive=${timing.aAliveWhenBStarted})", timing.overlapObserved)

        val postRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_ra_b_r${run}_post_roar", primeLoadMs = roarBase.loadMs)
        ThreeEnginesSupport.assertAegonNoReload(a, label = "t2_ra_b_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_ra_b_r${run}_post_aegon", baseline = aegonBase)
        mem.sample()

        val runJson = JSONObject()
          .put("run", run)
          .put("roar_load_ms_unchanged", postRoar.loadMs == 0L || postRoar.loadMs == roarBase.loadMs)
          .put("aegon_same_instance", true)
          .put("overlap_roar", rRes.get()!!.toJson())
          .put("overlap_aegon", aRes.get()!!.toJson())
          .put("post_roar", postRoar.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirBRuns.put(runJson)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = false, expectRoar = true, expectAegon = true, label = "tier2_asr_llm_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("direction_a_roar_during_aegon", dirARuns)
        .put("direction_b_aegon_during_roar", dirBRuns)
      TestHelpers.emitResult("tier2_overlap_asr_llm", json)
    } finally {
      closeEnginesSafely(null, noSirenHung, roar, roarHung, aegon, aegonHung)
    }
  }

  @Test
  fun testTier2ConcurrentLoadAsrLlm() {
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    val dirARuns = JSONArray()
    val dirBRuns = JSONArray()
    val noSirenHung = AtomicBoolean(false)

    for (run in 1..3) {
      // Direction A: Aegon loads while Roar loads & transcribes.
      val roarRef = AtomicReference<AsrHandle?>(null)
      val aegonRef = AtomicReference<LlmHandle?>(null)
      val rErr = AtomicReference<Throwable?>(null)
      val aErr = AtomicReference<Throwable?>(null)
      val rLoadMs = AtomicReference(-1L)
      val rOverlapRef = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
      val rStart = AtomicLong(-1L)
      val rEnd = AtomicLong(-1L)
      val aStart = AtomicLong(-1L)
      val aEnd = AtomicLong(-1L)
      val rAliveAtAStart = AtomicBoolean(false)
      val startGate = CountDownLatch(1)
      val roarHung = AtomicBoolean(false)
      val aegonHung = AtomicBoolean(false)

      val tRoar = Thread({
        try {
          ThreeEnginesSupport.waitQuietly(startGate, 10_000L)
          rStart.set(SystemClock.elapsedRealtime())
          val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
          roarRef.set(r)
          rLoadMs.set(r.initialLoadMs)
          rOverlapRef.set(
            ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k, allowError = true),
          )
        } catch (t: Throwable) {
          rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_load_a_roar"))
        } finally {
          rEnd.set(SystemClock.elapsedRealtime())
        }
      }, "t2-load-a-roar-$run")

      val tAegon = Thread({
        try {
          ThreeEnginesSupport.waitQuietly(startGate, 10_000L)
          Thread.sleep(100L)
          rAliveAtAStart.set(tRoar.isAlive)
          aStart.set(SystemClock.elapsedRealtime())
          aegonRef.set(ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile))
        } catch (t: Throwable) {
          aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_load_a_aegon"))
        } finally {
          aEnd.set(SystemClock.elapsedRealtime())
        }
      }, "t2-load-a-aegon-$run")

      try {
        tRoar.start()
        tAegon.start()
        startGate.countDown()
        tRoar.join(180_000L)
        tAegon.join(180_000L)
        ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
        assertTrue("Dir A load run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        assertTrue("Dir A load run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        rErr.get()?.let { throw it }
        aErr.get()?.let { throw it }

        // M3: Check ADSP_LIBRARY_PATH immediately after concurrent load, BEFORE any post job repairs it.
        val adspRightAfterLoad = ThreeEnginesSupport.inspectAdspLibraryPath()
        ThreeEnginesSupport.assertAdspHealthy(
          adspRightAfterLoad,
          expectSiren = false,
          expectRoar = true,
          expectAegon = true,
          label = "t2_load_a_r${run}_immediately_after_load",
        )

        val timing = ThreeEnginesSupport.OverlapTiming(rStart.get(), rEnd.get(), aStart.get(), aEnd.get(), rAliveAtAStart.get())
        assertTrue("Dir A load run $run: expected real overlap during concurrent load", timing.overlapObserved)

        val roar = roarRef.get()!!
        val aegon = aegonRef.get()!!
        mem.sample()
        val postRoar = ThreeEnginesSupport.runRoarTranscribe(roar, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_load_a_r${run}_post_roar")
        ThreeEnginesSupport.assertAegonNoReload(aegon, label = "t2_load_a_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(aegon, prompt, maxTokens = 48)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_load_a_r${run}_post_aegon")

        val runJson = JSONObject()
          .put("run", run)
          .put("roar_load_ms", rLoadMs.get())
          .put("aegon_load_ms", aegon.loadMs)
          .put("adsp_right_after_concurrent_load", adspRightAfterLoad.toJson())
          .put("overlap_roar", rOverlapRef.get()!!.toJson())
          .put("post_roar", postRoar.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirARuns.put(runJson)
      } finally {
        closeEnginesSafely(null, noSirenHung, roarRef.get(), roarHung, aegonRef.get(), aegonHung)
      }
    }

    for (run in 1..3) {
      // Direction B: Roar loads & transcribes while Aegon loads.
      val roarRef = AtomicReference<AsrHandle?>(null)
      val aegonRef = AtomicReference<LlmHandle?>(null)
      val rErr = AtomicReference<Throwable?>(null)
      val aErr = AtomicReference<Throwable?>(null)
      val rLoadMs = AtomicReference(-1L)
      val rOverlapRef = AtomicReference<ThreeEnginesSupport.RoarJobResult?>(null)
      val aStart = AtomicLong(-1L)
      val aEnd = AtomicLong(-1L)
      val rStart = AtomicLong(-1L)
      val rEnd = AtomicLong(-1L)
      val aAliveAtRStart = AtomicBoolean(false)
      val startGate = CountDownLatch(1)
      val roarHung = AtomicBoolean(false)
      val aegonHung = AtomicBoolean(false)

      val tAegon = Thread({
        try {
          ThreeEnginesSupport.waitQuietly(startGate, 10_000L)
          aStart.set(SystemClock.elapsedRealtime())
          aegonRef.set(ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile))
        } catch (t: Throwable) {
          aErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_load_b_aegon"))
        } finally {
          aEnd.set(SystemClock.elapsedRealtime())
        }
      }, "t2-load-b-aegon-$run")

      val tRoar = Thread({
        try {
          ThreeEnginesSupport.waitQuietly(startGate, 10_000L)
          Thread.sleep(100L)
          aAliveAtRStart.set(tAegon.isAlive)
          rStart.set(SystemClock.elapsedRealtime())
          val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
          roarRef.set(r)
          rLoadMs.set(r.initialLoadMs)
          rOverlapRef.set(
            ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k, allowError = true),
          )
        } catch (t: Throwable) {
          rErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "t2_load_b_roar"))
        } finally {
          rEnd.set(SystemClock.elapsedRealtime())
        }
      }, "t2-load-b-roar-$run")

      try {
        tAegon.start()
        tRoar.start()
        startGate.countDown()
        tAegon.join(180_000L)
        tRoar.join(180_000L)
        ThreeEnginesSupport.joinWorkerOrMarkHung(tAegon, 90_000L, aegonHung)
        ThreeEnginesSupport.joinWorkerOrMarkHung(tRoar, 90_000L, roarHung)
        assertTrue("Dir B load run $run: Aegon thread hung; refusing unsafe close", !aegonHung.get())
        assertTrue("Dir B load run $run: Roar thread hung; refusing unsafe close", !roarHung.get())
        aErr.get()?.let { throw it }
        rErr.get()?.let { throw it }

        // M3: Check ADSP_LIBRARY_PATH immediately after concurrent load, BEFORE any post job repairs it.
        val adspRightAfterLoad = ThreeEnginesSupport.inspectAdspLibraryPath()
        ThreeEnginesSupport.assertAdspHealthy(
          adspRightAfterLoad,
          expectSiren = false,
          expectRoar = true,
          expectAegon = true,
          label = "t2_load_b_r${run}_immediately_after_load",
        )

        val timing = ThreeEnginesSupport.OverlapTiming(aStart.get(), aEnd.get(), rStart.get(), rEnd.get(), aAliveAtRStart.get())
        assertTrue("Dir B load run $run: expected real overlap during concurrent load", timing.overlapObserved)

        val roar = roarRef.get()!!
        val aegon = aegonRef.get()!!
        mem.sample()
        val postRoar = ThreeEnginesSupport.runRoarTranscribe(roar, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(postRoar, label = "t2_load_b_r${run}_post_roar")
        ThreeEnginesSupport.assertAegonNoReload(aegon, label = "t2_load_b_r${run}_post_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(aegon, prompt, maxTokens = 48)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "t2_load_b_r${run}_post_aegon")

        val runJson = JSONObject()
          .put("run", run)
          .put("roar_load_ms", rLoadMs.get())
          .put("aegon_load_ms", aegon.loadMs)
          .put("adsp_right_after_concurrent_load", adspRightAfterLoad.toJson())
          .put("overlap_roar", rOverlapRef.get()!!.toJson())
          .put("post_roar", postRoar.toJson())
          .put("post_aegon", postAegon.toJson())
        timing.putInto(runJson)
        dirBRuns.put(runJson)
      } finally {
        closeEnginesSafely(null, noSirenHung, roarRef.get(), roarHung, aegonRef.get(), aegonHung)
      }
    }

    val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
    ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = false, expectRoar = true, expectAegon = true, label = "tier2_load_asr_llm_final")

    val json = baseResult(mem, devStart, adspFinal)
      .put("direction_a_aegon_during_roar_load", dirARuns)
      .put("direction_b_roar_during_aegon_load", dirBRuns)
    TestHelpers.emitResult("tier2_load_asr_llm", json)
  }

  // ---------------------------------------------------------------------------
  // Tier 3: Siren reads while Aegon writes (Option A turn-taking vs Option B)
  // ---------------------------------------------------------------------------

  @Test
  fun testTier3StreamRead() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompts = listOf(
      "prompt_general" to ThreeEnginesSupport.PROMPT_GENERAL,
      "prompt_numbers_abbrev" to ThreeEnginesSupport.PROMPT_NUMBERS_ABBREV,
    )

    var siren: TtsHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val noRoarHung = AtomicBoolean(false)
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier3_stream_read")

      val sirenVerifyBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenVerifyBase.result, expectExactPcm = false, label = "tier3_siren_verify_base")

      val promptResults = JSONArray()
      for ((promptId, rawPrompt) in prompts) {
        val formatted = ThreeEnginesSupport.formatLfm3Prompt(rawPrompt)

        // 1. Uninterrupted greedy baseline on Aegon (NPU).
        val baseline = ThreeEnginesSupport.runAegonGenerate(a, formatted, maxTokens = 160)
        ThreeEnginesSupport.assertAegonHexagon(baseline, label = "tier3_${promptId}_baseline", minTokens = 12)
        mem.sample()

        // 2. Option A: Turn-taking on NPU via SentenceChunker.
        val optionA = ThreeEnginesSupport.runAegonTurnTaking(
          a,
          s,
          formatted,
          maxTokens = 160,
          baseline = baseline,
          memTracker = mem,
        )
        assertEquals("tier3_${promptId}_optA: Aegon must stay on NPU", "NPU", optionA.route)
        assertTrue("tier3_${promptId}_optA: Aegon fell back", !optionA.fellBack)
        assertTrue("tier3_${promptId}_optA: Siren fell back during turn-taking", !optionA.anySirenFellBack)
        assertTrue("tier3_${promptId}_optA: token list must match baseline", optionA.exactTokensMatch)
        assertTrue("tier3_${promptId}_optA: text SHA-256 must match baseline", optionA.exactTextShaMatch)
        assertTrue("tier3_${promptId}_optA: spoken text coverage mismatch", optionA.textCoverageMatch)
        assertEquals("tier3_${promptId}_optA: false sentence splits detected", 0, optionA.falseSplits)
        assertTrue("tier3_${promptId}_optA: must emit at least 1 sentence", optionA.sentenceCount >= 1)

        // 3. Option B: Concurrent (Siren AUTO/GPU while Aegon writes continuously on NPU).
        val optionB = ThreeEnginesSupport.runOptionBConcurrent(
          a,
          s,
          formatted,
          maxTokens = 160,
          baseline = baseline,
          memTracker = mem,
          aegonHung = aegonHung,
          sirenHung = sirenHung,
        )
        assertEquals("tier3_${promptId}_optB: Aegon must stay on NPU", "NPU", optionB.aegonRoute)
        assertEquals("tier3_${promptId}_optB: Aegon tokens must match baseline", baseline.tokens, optionB.aegonTokens)
        assertTrue("tier3_${promptId}_optB: Aegon exact tokens mismatch", optionB.exactTokensMatch)
        assertEquals("tier3_${promptId}_optB: false sentence splits detected", 0, optionB.falseSplits)
        assertTrue("tier3_${promptId}_optB: must emit at least 1 sentence", optionB.sentenceCount >= 1)

        // Post Option B verification: both return to NPU with zero reload.
        val postSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenVerifyBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(postSiren.result, expectExactPcm = true, label = "tier3_${promptId}_postB_siren")
        ThreeEnginesSupport.assertAegonNoReload(a, label = "tier3_${promptId}_postB_aegon")
        val postAegon = ThreeEnginesSupport.runAegonGenerate(a, formatted, maxTokens = 160)
        ThreeEnginesSupport.assertAegonHexagon(postAegon, label = "tier3_${promptId}_postB_aegon", baseline = baseline)
        mem.sample()

        promptResults.put(
          JSONObject()
            .put("prompt_id", promptId)
            .put("baseline", baseline.toJson())
            .put("option_a", optionA.toJson())
            .put("option_b", optionB.toJson())
            .put("post_option_b_siren", postSiren.result.toJson())
            .put("post_option_b_aegon", postAegon.toJson()),
        )
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = false, expectAegon = true, label = "tier3_stream_read_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("prompts", promptResults)
      TestHelpers.emitResult("tier3_stream_read", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, null, noRoarHung, aegon, aegonHung)
    }
  }

  // ---------------------------------------------------------------------------
  // Tier 4: All three loaded together — rounds, interruptions, reload orders, long book
  // ---------------------------------------------------------------------------

  @Test
  fun testTier4AllThreeConversationRounds() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)
    val longPrompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    var siren: TtsHandle? = null
    val roarHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val sirenHung = AtomicBoolean(false)
    try {
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      val aegonLoadMs = a.loadMs
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = true, expectAegon = true, label = "tier4_all_three")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier4_base_siren")
      val longSirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.LONG_PARAGRAPH)
      ThreeEnginesSupport.assertSirenNpu(longSirenBase.result, expectExactPcm = false, label = "tier4_base_long_siren")
      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "tier4_base_aegon")
      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier4_base_roar")
      mem.sample()

      val rounds = JSONArray()
      for (i in 1..5) {
        val listen1 = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(listen1, label = "tier4_r${i}_listen1", primeLoadMs = roarBase.loadMs)

        val answer = ThreeEnginesSupport.runAegonTurnTaking(a, s, prompt, maxTokens = 96, baseline = null, memTracker = mem)
        assertEquals("tier4_r${i}_answer: Aegon must be NPU", "NPU", answer.route)
        assertTrue("tier4_r${i}_answer: Siren fell back", !answer.anySirenFellBack)
        assertEquals("tier4_r${i}_answer: false splits", 0, answer.falseSplits)

        val listen2 = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(listen2, label = "tier4_r${i}_listen2", primeLoadMs = roarBase.loadMs)

        // Post-round device check: 1 job per engine on NPU.
        val checkSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
        ThreeEnginesSupport.assertSirenNpu(checkSiren.result, expectExactPcm = true, label = "tier4_r${i}_check_siren")
        val checkRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(checkRoar, label = "tier4_r${i}_check_roar", primeLoadMs = roarBase.loadMs)
        ThreeEnginesSupport.assertAegonNoReload(a, label = "tier4_r${i}_check_aegon")
        val checkAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
        ThreeEnginesSupport.assertAegonHexagon(checkAegon, label = "tier4_r${i}_check_aegon", baseline = aegonBase)
        mem.sample()

        rounds.put(
          JSONObject()
            .put("round", i)
            .put("listen1", listen1.toJson())
            .put("answer", answer.toJson())
            .put("listen2", listen2.toJson())
            .put("check_siren", checkSiren.result.toJson())
            .put("check_roar", checkRoar.toJson())
            .put("check_aegon", checkAegon.toJson()),
        )
      }

      // Interruption 1: cancel Aegon mid-answer via session.cancel() after ~8 tokens, then recover on NPU.
      val cancelAt8Latch = CountDownLatch(1)
      val cancelIssued = AtomicBoolean(false)
      val interruptAegonRef = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
      val interruptErrRef = AtomicReference<Throwable?>(null)
      val tAegonCancel = Thread({
        try {
          interruptAegonRef.set(
            ThreeEnginesSupport.runAegonGenerate(
              a,
              longPrompt,
              maxTokens = 160,
              allowError = true,
              onTokenSeen = { count -> if (count >= 8) cancelAt8Latch.countDown() },
            ),
          )
        } catch (t: Throwable) {
          interruptErrRef.set(ThreeEnginesSupport.sanitizeThrowable(t, "tier4_cancel_aegon"))
        }
      }, "tier4-cancel-aegon")
      tAegonCancel.start()
      if (ThreeEnginesSupport.waitQuietly(cancelAt8Latch, 60_000L)) {
        a.cancel()
        cancelIssued.set(true)
      }
      ThreeEnginesSupport.joinWorkerOrMarkHung(tAegonCancel, 90_000L, aegonHung)
      assertTrue("tier4: cancelled Aegon thread hung; refusing unsafe close", !aegonHung.get())
      interruptErrRef.get()?.let { throw it }
      val interruptAegon = interruptAegonRef.get()!!
      // M4: Verify cancellation actually fired and stopped Aegon early.
      assertTrue("tier4: Aegon mid-answer cancel was never issued", cancelIssued.get())
      assertTrue(
        "tier4: Aegon mid-answer did not stop early (tokens=${interruptAegon.tokens}, err=${interruptAegon.errorStatus})",
        interruptAegon.tokens < 160 || interruptAegon.errorStatus == "CANCELLED",
      )

      val cancelMidAnswerAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(cancelMidAnswerAegon, label = "tier4_interrupt_answer_aegon", baseline = aegonBase)
      val cancelMidAnswerSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
      ThreeEnginesSupport.assertSirenNpu(cancelMidAnswerSiren.result, expectExactPcm = true, label = "tier4_interrupt_answer_siren")

      // Interruption 2: cancel Siren mid-sentence after chunk 1, then recover Roar -> Aegon -> Siren on NPU.
      val cancelJob = s.nextJobId()
      val cancelledFlag = AtomicBoolean(false)
      val cancelStatusRef = AtomicReference("")
      val cancelPartialSamples = AtomicLong(0L)
      val cancelErrRef = AtomicReference<Throwable?>(null)
      val firstChunkLatch = CountDownLatch(1)
      val tSpeak = Thread({
        try {
          val out = ThreeEnginesSupport.runSirenSpeak(
            s,
            ThreeEnginesSupport.LONG_PARAGRAPH,
            jobId = cancelJob,
            preserveCancelStatus = true,
          ) { sampleCount, _ ->
            cancelPartialSamples.addAndGet(sampleCount.toLong())
            firstChunkLatch.countDown()
          }
          cancelStatusRef.set("COMPLETED")
          cancelPartialSamples.set(out.result.samples)
        } catch (e: TtsEngineException) {
          cancelStatusRef.set(e.statusName)
          if (!e.isCancelled) {
            cancelErrRef.set(ThreeEnginesSupport.sanitizeThrowable(e, "tier4_cancel_siren"))
          }
        } catch (t: Throwable) {
          cancelErrRef.set(ThreeEnginesSupport.sanitizeThrowable(t, "tier4_cancel_siren"))
        }
      }, "tier4-cancel-siren")
      tSpeak.start()
      val reachedChunk1 = ThreeEnginesSupport.waitQuietly(firstChunkLatch, 30_000L)
      assertTrue("tier4: timed out waiting for Siren chunk 1 to cancel", reachedChunk1)
      s.cancel(cancelJob)
      cancelledFlag.set(true)
      ThreeEnginesSupport.joinWorkerOrMarkHung(tSpeak, 90_000L, sirenHung)
      assertTrue("tier4: cancelled Siren thread hung; refusing unsafe close", !sirenHung.get())
      cancelErrRef.get()?.let { throw it }

      val cancelStatus = cancelStatusRef.get()
      val partialSamples = cancelPartialSamples.get()
      // M4: Verify Siren actually stopped early or reported CANCELLED.
      assertTrue(
        "tier4: Siren mid-sentence cancel did not stop early (status=$cancelStatus, partial=$partialSamples, full=${longSirenBase.result.samples})",
        cancelStatus == "CANCELLED" || (partialSamples > 0L && partialSamples < longSirenBase.result.samples),
      )

      val afterCancelRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(afterCancelRoar, label = "tier4_interrupt_sentence_roar", primeLoadMs = roarBase.loadMs)
      val afterCancelAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(afterCancelAegon, label = "tier4_interrupt_sentence_aegon", baseline = aegonBase)
      val afterCancelSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
      ThreeEnginesSupport.assertSirenNpu(afterCancelSiren.result, expectExactPcm = true, label = "tier4_interrupt_sentence_siren")

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = true, expectAegon = true, label = "tier4_all_three_final")

      // Capture peak RSS before unload, then explicitly unload all 3 and measure RSS reclamation.
      val peakRssBeforeUnloadKb = mem.peakRssKb()
      ThreeEnginesSupport.unloadAndCloseRoar(r)
      roar = null
      a.close()
      aegon = null
      s.close()
      siren = null
      System.gc()
      Thread.sleep(300L)
      val afterUnload = ProcMemory.readVmHwmAndRssKb()
      val hwmAfterUnloadKb = afterUnload.first
      val rssAfterUnloadKb = afterUnload.second
      val rssReclaimedKb = if (peakRssBeforeUnloadKb > 0L && rssAfterUnloadKb > 0L) {
        peakRssBeforeUnloadKb - rssAfterUnloadKb
      } else {
        -1L
      }
      // M5: Prove memory dropped after unloading all three engines.
      assertTrue(
        "tier4: expected RSS to drop after unloading all 3 engines (peak=$peakRssBeforeUnloadKb, afterUnload=$rssAfterUnloadKb)",
        rssAfterUnloadKb > 0L && peakRssBeforeUnloadKb > 0L && rssAfterUnloadKb < peakRssBeforeUnloadKb,
      )

      val json = baseResult(mem, devStart, adspFinal)
        .put("roar_load_ms", r.initialLoadMs)
        .put("aegon_load_ms", aegonLoadMs)
        .put("rounds", rounds)
        .put("interrupt_mid_answer_cancel_issued", cancelIssued.get())
        .put("interrupt_mid_answer_stopped_tokens", interruptAegon.tokens)
        .put("interrupt_mid_answer_error_status", interruptAegon.errorStatus ?: "")
        .put("interrupt_mid_answer_recovery_aegon", cancelMidAnswerAegon.toJson())
        .put("interrupt_mid_answer_recovery_siren", cancelMidAnswerSiren.result.toJson())
        .put("interrupt_mid_sentence_cancelled", cancelledFlag.get())
        .put("interrupt_mid_sentence_status", cancelStatus)
        .put("interrupt_mid_sentence_partial_samples", partialSamples)
        .put("interrupt_mid_sentence_full_samples", longSirenBase.result.samples)
        .put("interrupt_mid_sentence_recovery_roar", afterCancelRoar.toJson())
        .put("interrupt_mid_sentence_recovery_aegon", afterCancelAegon.toJson())
        .put("interrupt_mid_sentence_recovery_siren", afterCancelSiren.result.toJson())
        .put("vm_rss_after_unload_kb", rssAfterUnloadKb)
        .put("vm_hwm_after_unload_kb", hwmAfterUnloadKb)
        .put("rss_reclaimed_kb", rssReclaimedKb)
      TestHelpers.emitResult("tier4_all_three_rounds", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, roar, roarHung, aegon, aegonHung)
    }
  }

  @Test
  fun testTier4UnloadReloadOrders() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    val orders = listOf(
      listOf("roar", "aegon", "siren"),
      listOf("siren", "roar", "aegon"),
      listOf("aegon", "siren", "roar"),
    )

    val runs = JSONArray()
    var lastAdsp = ThreeEnginesSupport.inspectAdspLibraryPath()
    for ((idx, order) in orders.withIndex()) {
      var roar: AsrHandle? = null
      var aegon: LlmHandle? = null
      var siren: TtsHandle? = null
      val loadMs = JSONObject()
      try {
        for (name in order) {
          when (name) {
            "roar" -> {
              val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
              roar = r
              loadMs.put("roar", r.initialLoadMs)
            }
            "aegon" -> {
              val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
              aegon = a
              loadMs.put("aegon", a.loadMs)
            }
            "siren" -> {
              val t0 = SystemClock.elapsedRealtime()
              siren = TtsHandle.open(ctx, ttsArgs.ttsDir)
              loadMs.put("siren", (SystemClock.elapsedRealtime() - t0).coerceAtLeast(0L))
            }
          }
        }
        mem.sample()
        val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
        lastAdsp = adsp
        ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = true, expectAegon = true, label = "tier4_order_${idx + 1}")

        val rOut = ThreeEnginesSupport.runRoarTranscribe(roar!!, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(rOut, label = "tier4_order_${idx + 1}_roar")
        val aOut = ThreeEnginesSupport.runAegonGenerate(aegon!!, prompt, maxTokens = 48)
        ThreeEnginesSupport.assertAegonHexagon(aOut, label = "tier4_order_${idx + 1}_aegon")
        val sOut = ThreeEnginesSupport.runSirenSpeak(siren!!, ThreeEnginesSupport.SHORT_SENTENCE)
        ThreeEnginesSupport.assertSirenNpu(sOut.result, expectExactPcm = false, label = "tier4_order_${idx + 1}_siren")

        runs.put(
          JSONObject()
            .put("order_index", idx + 1)
            .put("order", order.joinToString("->"))
            .put("load_ms", loadMs)
            .put("adsp_path", adsp.toJson())
            .put("roar", rOut.toJson())
            .put("aegon", aOut.toJson())
            .put("siren", sOut.result.toJson()),
        )
      } finally {
        roar?.let { ThreeEnginesSupport.unloadAndCloseRoar(it) }
        runCatching { aegon?.close() }
        runCatching { siren?.close() }
      }
      System.gc()
      Thread.sleep(300L)
      val (_, rssAfter) = mem.sample()
      runs.getJSONObject(runs.length() - 1).put("vm_rss_after_unload_kb", rssAfter)
    }

    val json = baseResult(mem, devStart, lastAdsp)
      .put("orders", runs)
    TestHelpers.emitResult("tier4_unload_reload_orders", json)
  }

  @Test
  fun testTier4LongBookReadAloud() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val timing = ThreeEnginesSupport.loadTimingArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    var siren: TtsHandle? = null
    try {
      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile)
      roar = r
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile)
      aegon = a
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir)
      siren = s
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = true, expectRoar = true, expectAegon = true, label = "tier4_long_book")

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "tier4_long_base_siren")
      val roarBase = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(roarBase, label = "tier4_long_base_roar")

      val gapTracker = GapTracker(s.sampleRate)
      val startMs = SystemClock.elapsedRealtime()
      val endMs = startMs + timing.durationSecs * 1000L
      val intervalMs = timing.questionIntervalSecs * 1000L
      var nextQuestionMs = startMs + intervalMs
      var nextSampleMs = startMs + 60_000L
      var lastSampleElapsedS = -100L

      var paragraphsSpoken = 0
      var questionsDone = 0
      var sirenNpuCount = 0
      var sirenFallbackCount = 0
      val minuteSamples = JSONArray()
      val questionsJson = JSONArray()

      fun recordSample(elapsedS: Long) {
        val (hwm, rss) = mem.sample()
        val dev = ThreeEnginesSupport.readDeviceSnapshot()
        val gaps = gapTracker.snapshot()
        lastSampleElapsedS = elapsedS
        minuteSamples.put(
          JSONObject()
            .put("elapsed_s", elapsedS)
            .put("paragraphs_spoken", paragraphsSpoken)
            .put("questions_done", questionsDone)
            .put("siren_npu_count", sirenNpuCount)
            .put("siren_fallback_count", sirenFallbackCount)
            .put("max_gap_ms", gaps.maxGapMs)
            .put("vm_rss_kb", rss)
            .put("vm_hwm_kb", hwm)
            .put("battery_pct", dev.batteryPct)
            .put("battery_temp_c", dev.batteryTempC)
            .put("skin_temp_c", dev.skinTempC)
            .put("thermal_status", dev.thermalStatus),
        )
        Log.i(
          TAG,
          "long_book elapsed=${elapsedS}s paras=$paragraphsSpoken q=$questionsDone " +
            "sirenNpu=$sirenNpuCount fallback=$sirenFallbackCount maxGapMs=${"%.1f".format(gaps.maxGapMs)} rssKb=$rss",
        )
      }

      while (true) {
        val now = SystemClock.elapsedRealtime()
        if (now >= endMs && paragraphsSpoken >= 1) break

        val para = ThreeEnginesSupport.BOOK_PARAGRAPHS[paragraphsSpoken % ThreeEnginesSupport.BOOK_PARAGRAPHS.size]
        gapTracker.resetPlayheadForNewUtterance()
        val uttStartMs = SystemClock.elapsedRealtimeNanos() / 1e6
        gapTracker.beginUtterance(uttStartMs)
        val out = ThreeEnginesSupport.runSirenSpeak(s, para) { sampleCount, chunkNowMs ->
          gapTracker.onChunk(sampleCount, chunkNowMs)
        }
        paragraphsSpoken++
        if (out.result.route == "NPU" && out.result.fallbacks == 0) {
          sirenNpuCount++
        } else {
          sirenFallbackCount++
        }
        assertTrue("tier4_long_book: paragraph $paragraphsSpoken rms too low", out.result.rms >= ThreeEnginesSupport.MIN_RMS)
        assertEquals("tier4_long_book: paragraph $paragraphsSpoken textDone mismatch", out.result.textLen, out.result.textDone)

        // Pace to real-time audio playback so listener timing reflects actual read-aloud.
        val targetEndMs = uttStartMs + out.result.audioMs
        val sleepMs = (targetEndMs - (SystemClock.elapsedRealtimeNanos() / 1e6)).toLong()
        if (sleepMs > 0L) {
          val remainingMs = (endMs - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
          val boundedSleep = minOf(sleepMs, remainingMs)
          if (boundedSleep > 0L) Thread.sleep(boundedSleep)
        }

        val afterParaMs = SystemClock.elapsedRealtime()
        if (afterParaMs >= nextQuestionMs && (afterParaMs < endMs || questionsDone == 0)) {
          val yielded = s.yieldHardware(2000)
          assertTrue("tier4_long_q${questionsDone + 1}: yieldHardware(2000) returned false", yielded)
          val qRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
          ThreeEnginesSupport.assertRoarNpu(qRoar, label = "tier4_long_q${questionsDone + 1}_roar", primeLoadMs = roarBase.loadMs)
          s.resumeHardware()

          val qAnswer = ThreeEnginesSupport.runAegonTurnTaking(a, s, prompt, maxTokens = 80, memTracker = mem)
          assertEquals("tier4_long_q${questionsDone + 1}: Aegon must be NPU", "NPU", qAnswer.route)
          assertTrue("tier4_long_q${questionsDone + 1}: Siren fell back", !qAnswer.anySirenFellBack)

          val resumeCheck = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
          ThreeEnginesSupport.assertSirenNpu(resumeCheck.result, expectExactPcm = true, label = "tier4_long_q${questionsDone + 1}_resume_siren")

          questionsDone++
          questionsJson.put(
            JSONObject()
              .put("index", questionsDone)
              .put("elapsed_s", (SystemClock.elapsedRealtime() - startMs) / 1000L)
              .put("yielded", yielded)
              .put("roar", qRoar.toJson())
              .put("answer", qAnswer.toJson())
              .put("resume_siren", resumeCheck.result.toJson()),
          )
          nextQuestionMs = SystemClock.elapsedRealtime() + intervalMs
        }

        val afterCycleMs = SystemClock.elapsedRealtime()
        if (afterCycleMs >= nextSampleMs) {
          recordSample((afterCycleMs - startMs) / 1000L)
          nextSampleMs += 60_000L
        }
        if (afterCycleMs >= endMs) break
      }

      // Final device check across all 3 engines on NPU.
      val finalSiren = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
      ThreeEnginesSupport.assertSirenNpu(finalSiren.result, expectExactPcm = true, label = "tier4_long_final_siren")
      val finalRoar = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
      ThreeEnginesSupport.assertRoarNpu(finalRoar, label = "tier4_long_final_roar", primeLoadMs = roarBase.loadMs)
      ThreeEnginesSupport.assertAegonNoReload(a, label = "tier4_long_final_aegon")
      val finalAegon = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 64)
      ThreeEnginesSupport.assertAegonHexagon(finalAegon, label = "tier4_long_final_aegon")
      val finalDeviceCheckAllNpu =
        (finalSiren.result.route == "NPU" && finalSiren.result.fallbacks == 0) &&
          (finalRoar.processor == "NPU" && !finalRoar.fellBack) &&
          (finalAegon.route == "NPU" && !finalAegon.fellBack)

      val totalElapsedS = (SystemClock.elapsedRealtime() - startMs) / 1000L
      if (totalElapsedS - lastSampleElapsedS >= 5L) {
        recordSample(totalElapsedS)
      }

      // M5: Stronger long-book assertions.
      assertTrue("tier4_long_book: expected paragraphs_spoken >= 1", paragraphsSpoken >= 1)
      assertTrue("tier4_long_book: expected siren_npu_count > 0", sirenNpuCount > 0)
      assertTrue("tier4_long_book: final device check must pass on NPU for all 3", finalDeviceCheckAllNpu)
      val expectedQuestions = timing.durationSecs / timing.questionIntervalSecs
      if (expectedQuestions >= 2L) {
        assertTrue(
          "tier4_long_book: expected questions_done >= ${expectedQuestions - 1} (target=$expectedQuestions, got=$questionsDone)",
          questionsDone >= (expectedQuestions - 1L).toInt(),
        )
      } else if (expectedQuestions == 1L) {
        assertTrue(
          "tier4_long_book: expected questions_done >= 1 (target=$expectedQuestions, got=$questionsDone)",
          questionsDone >= 1,
        )
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adspFinal, expectSiren = true, expectRoar = true, expectAegon = true, label = "tier4_long_final")

      val json = baseResult(mem, devStart, adspFinal)
        .put("duration_secs_requested", timing.durationSecs)
        .put("question_interval_secs", timing.questionIntervalSecs)
        .put("elapsed_secs", totalElapsedS)
        .put("paragraphs_spoken", paragraphsSpoken)
        .put("questions_done", questionsDone)
        .put("expected_questions", expectedQuestions)
        .put("siren_npu_count", sirenNpuCount)
        .put("siren_fallback_count", sirenFallbackCount)
        .put("final_device_check_all_npu", finalDeviceCheckAllNpu)
        .put("max_gap_ms", gapTracker.snapshot().maxGapMs)
        .put("minute_samples", minuteSamples)
        .put("questions", questionsJson)
        .put("final_siren", finalSiren.result.toJson())
        .put("final_roar", finalRoar.toJson())
        .put("final_aegon", finalAegon.toJson())
      TestHelpers.emitResult("tier4_long_book", json)
    } finally {
      roar?.let { ThreeEnginesSupport.unloadAndCloseRoar(it) }
      runCatching { aegon?.close() }
      runCatching { siren?.close() }
    }
  }

  // ---------------------------------------------------------------------------
  // Draft 11 scenarios: Murmur M1-M3 (TTS on GPU) and Siren proofs S1-S2
  // ---------------------------------------------------------------------------

  @Test
  fun scenarioM1AnswerParallelGpu() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val args = TestHelpers.args()
    val useOverlay = args.getString("screen_on_overlay")?.trim()?.equals("true", ignoreCase = true) == true
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    var launchedOverlay: MotionOverlayActivity? = null
    var siren: TtsHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val noRoarHung = AtomicBoolean(false)
    try {
      if (useOverlay && !MotionOverlayActivity.isActive()) {
        val intent = Intent(ctx, MotionOverlayActivity::class.java)
          .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        launchedOverlay = InstrumentationRegistry.getInstrumentation().startActivitySync(intent) as? MotionOverlayActivity
        val waitDeadline = SystemClock.elapsedRealtime() + 3_000L
        while (!MotionOverlayActivity.isActive() && SystemClock.elapsedRealtime() < waitDeadline) {
          Thread.sleep(50L)
        }
      }

      val s = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
      siren = s
      assertEquals("M1: TTS must load on GPU", "GPU", s.route)
      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
      aegon = a
      assertEquals("M1: LLM must load on NPU", "NPU", a.route)
      mem.sample()

      val adsp = ThreeEnginesSupport.inspectAdspLibraryPath()
      ThreeEnginesSupport.assertAdspHealthy(adsp, expectSiren = false, expectRoar = false, expectAegon = true, label = "m1_init")

      val overlayActive = MotionOverlayActivity.isActive()
      if (useOverlay) {
        assertTrue("M1: screen_on_overlay=true requested, but MotionOverlayActivity did not become active", overlayActive)
      }
      val idleFrames: MotionOverlayActivity.FrameTimeStats? = if (overlayActive) {
        MotionOverlayActivity.startFrameCapture()
        Thread.sleep(1500L)
        MotionOverlayActivity.stopFrameCapture().also {
          assertTrue("M1: idle frame capture recorded 0 frames", it.frameCount > 0)
        }
      } else {
        null
      }

      // Baselines: LLM alone on NPU, TTS alone on GPU (using default SpeakOptions.route = AUTO per Murmur Draft 11).
      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 128)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "m1_base_llm", minTokens = 12)
      mem.sample()

      val sirenGapTracker = GapTracker(s.sampleRate)
      if (overlayActive) MotionOverlayActivity.startFrameCapture()
      val sirenBaseStartMs = SystemClock.elapsedRealtimeNanos() / 1e6
      sirenGapTracker.beginUtterance(sirenBaseStartMs)
      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.LONG_PARAGRAPH) { count, nowMs ->
        sirenGapTracker.onChunk(count, nowMs)
      }
      val sirenBaseFrames = if (overlayActive) {
        MotionOverlayActivity.stopFrameCapture().also {
          assertTrue("M1: TTS-alone frame capture recorded 0 frames", it.frameCount > 0)
        }
      } else {
        null
      }
      val sirenBaseGaps = sirenGapTracker.snapshot()
      assertEquals("M1 base TTS must stay on GPU", "GPU", sirenBase.result.route)
      assertTrue("M1 base TTS must not fall back", !sirenBase.result.fellBack)
      assertTrue("M1 base TTS rms too low", sirenBase.result.rms >= ThreeEnginesSupport.MIN_RMS)
      assertEquals("M1 base TTS textDone mismatch", sirenBase.result.textLen, sirenBase.result.textDone)
      assertEquals("M1 base TTS must have 0 gaps", 0, sirenBaseGaps.gapCount)
      mem.sample()

      val roundCount = (TestHelpers.args().getString("rounds")?.trim()?.toIntOrNull() ?: 3).coerceIn(1, 10)
      val rounds = JSONArray()
      val frameRuns = JSONArray()
      for (round in 1..roundCount) {
        if (overlayActive) MotionOverlayActivity.startFrameCapture()
        val parallel = ThreeEnginesSupport.runOptionBConcurrent(
          llm = a,
          siren = s,
          formattedPrompt = prompt,
          maxTokens = 128,
          baseline = aegonBase,
          memTracker = mem,
          aegonHung = aegonHung,
          sirenHung = sirenHung,
          sirenRoute = EngineRoute.AUTO,
        )
        val roundFrames = if (overlayActive) {
          MotionOverlayActivity.stopFrameCapture().also {
            assertTrue("M1 r$round: parallel frame capture recorded 0 frames", it.frameCount > 0)
          }
        } else {
          null
        }
        mem.sample()

        assertEquals("M1 r$round: LLM must stay on NPU", "NPU", parallel.aegonRoute)
        assertTrue("M1 r$round: LLM must not fall back", !parallel.aegonFellBack)
        assertTrue("M1 r$round: LLM tokens must match baseline", parallel.exactTokensMatch)
        assertTrue("M1 r$round: LLM text sha256 must match baseline", parallel.exactTextShaMatch)
        assertEquals("M1 r$round: false sentence splits", 0, parallel.falseSplits)
        assertTrue("M1 r$round: must emit at least 1 sentence", parallel.sentenceCount >= 1)
        for (idx in 0 until parallel.sirenSegments.length()) {
          val seg = parallel.sirenSegments.getJSONObject(idx)
          assertEquals("M1 r$round seg#$idx: TTS must stay on GPU", "GPU", seg.getString("route"))
          assertTrue("M1 r$round seg#$idx: TTS must not fall back", !seg.getBoolean("fell_back"))
        }

        val rJson = JSONObject()
          .put("round", round)
          .put("parallel", parallel.toJson())
          .put("llm_ttft_delta_ms", parallel.aegonFirstTokenMs - aegonBase.firstOutputMs)
          .put("llm_tps_ratio", if (aegonBase.tokensPerSec > 0.0) parallel.aegonTokensPerSec / aegonBase.tokensPerSec else 0.0)
          .put("tts_first_sound_vs_base_ms", parallel.timeToFirstSoundMs - sirenBase.result.firstOutputMs)
        if (roundFrames != null) {
          rJson.put("frame_times", roundFrames.toJson())
          frameRuns.put(roundFrames.toJson())
        }
        rounds.put(rJson)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("screen_on_overlay_arg", useOverlay)
        .put("overlay_launched", launchedOverlay != null)
        .put("overlay_active", overlayActive)
        .put("idle_frame_times", idleFrames?.toJson() ?: JSONObject.NULL)
        .put("tts_base_frame_times", sirenBaseFrames?.toJson() ?: JSONObject.NULL)
        .put("llm_baseline", aegonBase.toJson())
        .put("tts_baseline", sirenBase.result.toJson())
        .put("tts_baseline_gaps", sirenBaseGaps.gapCount)
        .put("tts_baseline_max_gap_ms", sirenBaseGaps.maxGapMs)
        .put("rounds", rounds)
        .put("parallel_frame_times", frameRuns)
      TestHelpers.emitResult("scenario_m1_answer_parallel_gpu", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, null, noRoarHung, aegon, aegonHung)
      launchedOverlay?.let { act ->
        runCatching { act.runOnUiThread { act.finish() } }
      }
    }
  }

  @Test
  fun scenarioM2VoiceQuestionGpuReload() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)

    val allEvents = Collections.synchronizedList(ArrayList<JSONObject>())
    fun attachEvents(tag: String, ev: EngineHardwareEvent) {
      allEvents.add(ev.toJson().put("engine", tag))
    }

    var siren: TtsHandle? = null
    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val roarHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    try {
      // Initial warm TTS on GPU (default SpeakOptions.route = AUTO), then close before ASR listens.
      val warmOut = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true).use { warmTts ->
        warmTts.setHardwareListener { attachEvents("tts_warm", it) }
        assertEquals("M2 warm TTS must be on GPU", "GPU", warmTts.route)
        val out = ThreeEnginesSupport.runSirenSpeak(warmTts, ThreeEnginesSupport.SHORT_SENTENCE)
        assertEquals("M2 warm speak must be on GPU", "GPU", out.result.route)
        assertTrue("M2 warm speak must not fall back", !out.result.fellBack)
        out
      }
      mem.sample()

      val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile, route = EngineRoute.AUTO)
      roar = r
      r.setHardwareListener { attachEvents("asr", it) }
      assertEquals("M2 ASR must load on NPU", "NPU", r.route)

      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
      aegon = a
      a.setHardwareListener { attachEvents("llm", it) }
      assertEquals("M2 LLM must load on NPU", "NPU", a.route)
      mem.sample()

      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 96)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "m2_base_llm")

      val rounds = JSONArray()
      for (round in 1..3) {
        val asrRes = ThreeEnginesSupport.runRoarTranscribe(r, asrArgs.asrPcm16k)
        ThreeEnginesSupport.assertRoarNpu(asrRes, label = "m2_r${round}_asr", primeLoadMs = r.initialLoadMs)

        val reloadStartNs = SystemClock.elapsedRealtimeNanos()
        val reloadEndNs = AtomicLong(-1L)
        val reloadMsRef = AtomicLong(-1L)
        val reloadedRef = AtomicReference<TtsHandle?>(null)
        val reloadErr = AtomicReference<Throwable?>(null)
        val llmResRef = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
        val llmErr = AtomicReference<Throwable?>(null)
        val llmStartMs = AtomicLong(-1L)
        val llmEndMs = AtomicLong(-1L)
        val reloadStartMs = SystemClock.elapsedRealtime()
        val llmAliveAtReloadStart = AtomicBoolean(false)

        val tLlm = Thread({
          try {
            llmStartMs.set(SystemClock.elapsedRealtime())
            llmResRef.set(ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 96))
          } catch (t: Throwable) {
            llmErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "m2_r${round}_llm"))
          } finally {
            llmEndMs.set(SystemClock.elapsedRealtime())
          }
        }, "m2-llm-$round")

        val tReload = Thread({
          try {
            llmAliveAtReloadStart.set(tLlm.isAlive)
            val s2 = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
            s2.setHardwareListener { attachEvents("tts_r$round", it) }
            reloadedRef.set(s2)
          } catch (t: Throwable) {
            reloadErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "m2_r${round}_tts_reload"))
          } finally {
            val endNs = SystemClock.elapsedRealtimeNanos()
            reloadEndNs.set(endNs)
            reloadMsRef.set(((endNs - reloadStartNs) / 1e6).toLong())
          }
        }, "m2-tts-reload-$round")

        tLlm.start()
        tReload.start()
        try {
          tLlm.join(120_000L)
          tReload.join(120_000L)
        } finally {
          if (tLlm.isAlive) runCatching { a.cancel() }
          ThreeEnginesSupport.joinWorkerOrMarkHung(tLlm, 90_000L, aegonHung)
          ThreeEnginesSupport.joinWorkerOrMarkHung(tReload, 90_000L, sirenHung)
        }
        assertTrue("M2 r$round: LLM thread hung", !aegonHung.get())
        assertTrue("M2 r$round: TTS reload thread hung", !sirenHung.get())
        llmErr.get()?.let { throw it }
        reloadErr.get()?.let { throw it }

        val s2 = reloadedRef.get()!!
        siren = s2
        val llmRes = llmResRef.get()!!
        assertEquals("M2 r$round: reloaded TTS must be GPU", "GPU", s2.route)
        ThreeEnginesSupport.assertAegonHexagon(llmRes, label = "m2_r${round}_llm", baseline = aegonBase)

        val speakRes = ThreeEnginesSupport.runSirenSpeak(s2, ThreeEnginesSupport.SHORT_SENTENCE)
        assertEquals("M2 r$round: reloaded speak must be GPU", "GPU", speakRes.result.route)
        assertTrue("M2 r$round: reloaded speak must not fall back", !speakRes.result.fellBack)
        assertTrue("M2 r$round: reloaded speak rms too low", speakRes.result.rms >= ThreeEnginesSupport.MIN_RMS)
        mem.sample()

        s2.close()
        siren = null

        val reloadEndMs = reloadStartMs + reloadMsRef.get().coerceAtLeast(0L)
        val timing = ThreeEnginesSupport.OverlapTiming(
          aStartMs = llmStartMs.get(),
          aEndMs = llmEndMs.get(),
          bStartMs = reloadStartMs,
          bEndMs = reloadEndMs,
          aAliveWhenBStarted = llmAliveAtReloadStart.get(),
        )
        val rObj = JSONObject()
          .put("round", round)
          .put("asr", asrRes.toJson())
          .put("llm", llmRes.toJson())
          .put("llm_ttft_delta_ms", llmRes.firstOutputMs - aegonBase.firstOutputMs)
          .put("tts_gpu_reload_ms", reloadMsRef.get())
          .put("tts_first_sentence", speakRes.result.toJson())
        timing.putInto(rObj)
        rounds.put(rObj)
      }

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val eventsArr = JSONArray()
      synchronized(allEvents) { allEvents.forEach { eventsArr.put(it) } }
      val json = baseResult(mem, devStart, adspFinal)
        .put("warm_tts", warmOut.result.toJson())
        .put("asr_initial_load_ms", r.initialLoadMs)
        .put("llm_load_ms", a.loadMs)
        .put("llm_baseline", aegonBase.toJson())
        .put("rounds", rounds)
        .put("events", eventsArr)
      TestHelpers.emitResult("scenario_m2_voice_question_gpu_reload", json)
    } finally {
      closeEnginesSafely(siren, sirenHung, roar, roarHung, aegon, aegonHung)
    }
  }

  @Test
  fun scenarioM3BookLongGpuWithNpuBusy() {
    val args = TestHelpers.args()
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val durationSecs = (args.getString("duration_secs")?.trim()?.toLongOrNull() ?: 600L).coerceAtLeast(1L)
    val npuIntervalSecs = (args.getString("npu_interval_secs")?.trim()?.toLongOrNull() ?: 15L).coerceAtLeast(1L)
    val npuStandin = args.getString("npu_standin")?.trim()?.lowercase().takeUnless { it.isNullOrEmpty() } ?: "llm"
    assertTrue("M3: invalid npu_standin=$npuStandin (expected llm or asr)", npuStandin == "llm" || npuStandin == "asr")

    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val events = Collections.synchronizedList(ArrayList<JSONObject>())

    val pm = ctx.getSystemService(Context.POWER_SERVICE) as? PowerManager
    val wakeLock = runCatching {
      pm?.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "siren:m3_book_gpu")?.apply {
        setReferenceCounted(false)
        acquire((durationSecs + 120L) * 1000L)
      }
    }.getOrNull()

    var siren: TtsHandle? = null
    var roar: AsrHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val roarHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val stopNpu = AtomicBoolean(false)
    val npuJobsDone = AtomicInteger(0)
    val npuErrors = AtomicInteger(0)
    val npuLastRoute = AtomicReference("NONE")
    var tNpu: Thread? = null

    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
      siren = s
      s.setHardwareListener { events.add(it.toJson().put("engine", "tts")) }
      assertEquals("M3: TTS must load on GPU", "GPU", s.route)

      val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_SHORT_QA)
      var asrPcm: FloatArray? = null
      if (npuStandin == "llm") {
        val llmArgs = ThreeEnginesSupport.loadLlmArgs()
        val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
        aegon = a
        a.setHardwareListener { events.add(it.toJson().put("engine", "npu_standin")) }
        assertEquals("M3: stand-in LLM must load on NPU", "NPU", a.route)
      } else {
        val asrArgs = ThreeEnginesSupport.loadAsrArgs(needLongPcm = false)
        asrPcm = asrArgs.asrPcm16k
        val r = ThreeEnginesSupport.createAndLoadRoar(ctx, asrArgs.asrModelFile, route = EngineRoute.AUTO)
        roar = r
        r.setHardwareListener { events.add(it.toJson().put("engine", "npu_standin")) }
        assertEquals("M3: stand-in ASR must load on NPU", "NPU", r.route)
      }
      mem.sample()

      tNpu = Thread({
        var nextRunAt = SystemClock.elapsedRealtime()
        while (!stopNpu.get()) {
          val now = SystemClock.elapsedRealtime()
          if (now < nextRunAt) {
            runCatching { Thread.sleep(minOf(250L, nextRunAt - now)) }
            continue
          }
          try {
            if (npuStandin == "llm") {
              val res = ThreeEnginesSupport.runAegonGenerate(aegon!!, prompt, maxTokens = 48, allowError = true)
              npuLastRoute.set(res.route)
              if (res.errorStatus != null) npuErrors.incrementAndGet() else npuJobsDone.incrementAndGet()
            } else {
              val res = ThreeEnginesSupport.runRoarTranscribe(roar!!, asrPcm!!, allowError = true)
              npuLastRoute.set(res.route)
              if (res.errorCode != null) npuErrors.incrementAndGet() else npuJobsDone.incrementAndGet()
            }
          } catch (_: Throwable) {
            npuErrors.incrementAndGet()
          }
          nextRunAt = SystemClock.elapsedRealtime() + npuIntervalSecs * 1000L
        }
      }, "m3-npu-standin")
      tNpu.start()

      val gapTracker = GapTracker(s.sampleRate)
      val startMs = SystemClock.elapsedRealtime()
      val endMs = startMs + durationSecs * 1000L
      var nextSampleMs = startMs + 60_000L
      var paragraphsSpoken = 0
      var gpuCount = 0
      var fallbackCount = 0
      var freezeDetected = false
      var maxClockJumpMs = 0L
      val freezeEvents = JSONArray()
      val samples = JSONArray()

      fun recordSample(elapsedS: Long) {
        val (hwm, rss) = mem.sample()
        val dev = ThreeEnginesSupport.readDeviceSnapshot()
        val g = gapTracker.snapshot()
        samples.put(
          JSONObject()
            .put("elapsed_s", elapsedS)
            .put("paragraphs_spoken", paragraphsSpoken)
            .put("gpu_count", gpuCount)
            .put("fallback_count", fallbackCount)
            .put("npu_jobs_done", npuJobsDone.get())
            .put("npu_errors", npuErrors.get())
            .put("max_gap_ms", g.maxGapMs)
            .put("gap_count", g.gapCount)
            .put("vm_rss_kb", rss)
            .put("vm_hwm_kb", hwm)
            .put("battery_pct", dev.batteryPct)
            .put("battery_temp_c", dev.batteryTempC)
            .put("skin_temp_c", dev.skinTempC)
            .put("thermal_status", dev.thermalStatus),
        )
      }

      while (true) {
        val loopBeforeMs = SystemClock.elapsedRealtime()
        if (loopBeforeMs >= endMs && paragraphsSpoken >= 1) break

        val para = ThreeEnginesSupport.BOOK_PARAGRAPHS[paragraphsSpoken % ThreeEnginesSupport.BOOK_PARAGRAPHS.size]
        gapTracker.resetPlayheadForNewUtterance()
        val uttStartMs = SystemClock.elapsedRealtimeNanos() / 1e6
        gapTracker.beginUtterance(uttStartMs)
        var lastChunkWallMs = SystemClock.elapsedRealtime()
        val out = ThreeEnginesSupport.runSirenSpeak(s, para) { count, chunkNowMs ->
          val wallNow = SystemClock.elapsedRealtime()
          val chunkJump = wallNow - lastChunkWallMs
          if (chunkJump > maxClockJumpMs) maxClockJumpMs = chunkJump
          if (chunkJump > 5_000L) {
            freezeDetected = true
            freezeEvents.put(JSONObject().put("where", "chunk").put("jump_ms", chunkJump).put("elapsed_s", (wallNow - startMs) / 1000L))
          }
          lastChunkWallMs = wallNow
          gapTracker.onChunk(count, chunkNowMs)
        }
        paragraphsSpoken++
        if (out.result.route == "GPU" && !out.result.fellBack) gpuCount++ else fallbackCount++
        assertTrue("M3 para#$paragraphsSpoken rms too low", out.result.rms >= ThreeEnginesSupport.MIN_RMS)
        assertEquals("M3 para#$paragraphsSpoken textDone mismatch", out.result.textLen, out.result.textDone)

        val targetEndMs = uttStartMs + out.result.audioMs
        val sleepMs = (targetEndMs - (SystemClock.elapsedRealtimeNanos() / 1e6)).toLong()
        if (sleepMs > 0L) {
          val remainingMs = (endMs - SystemClock.elapsedRealtime()).coerceAtLeast(0L)
          val boundedSleep = minOf(sleepMs, remainingMs)
          if (boundedSleep > 0L) {
            val sleepStart = SystemClock.elapsedRealtime()
            Thread.sleep(boundedSleep)
            val actualSlept = SystemClock.elapsedRealtime() - sleepStart
            val overshoot = actualSlept - boundedSleep
            if (overshoot > maxClockJumpMs) maxClockJumpMs = overshoot
            if (overshoot > 5_000L) {
              freezeDetected = true
              freezeEvents.put(JSONObject().put("where", "sleep").put("overshoot_ms", overshoot).put("elapsed_s", (SystemClock.elapsedRealtime() - startMs) / 1000L))
            }
          }
        }

        val now = SystemClock.elapsedRealtime()
        if (now >= nextSampleMs) {
          recordSample((now - startMs) / 1000L)
          nextSampleMs += 60_000L
        }
        if (now >= endMs) break
      }

      stopNpu.set(true)
      aegon?.let { runCatching { it.cancel() } }
      ThreeEnginesSupport.joinWorkerOrMarkHung(tNpu, 60_000L, if (npuStandin == "llm") aegonHung else roarHung)
      val totalElapsedS = (SystemClock.elapsedRealtime() - startMs) / 1000L
      recordSample(totalElapsedS)

      val gapSnap = gapTracker.snapshot()
      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val eventsArr = JSONArray()
      synchronized(events) { events.forEach { eventsArr.put(it) } }
      val json = baseResult(mem, devStart, adspFinal)
        .put("duration_secs_requested", durationSecs)
        .put("elapsed_secs", totalElapsedS)
        .put("npu_standin", npuStandin)
        .put("npu_interval_secs", npuIntervalSecs)
        .put("proprietary_passage_search_unavailable", true)
        .put("wake_lock_acquired", wakeLock?.isHeld ?: false)
        .put("paragraphs_spoken", paragraphsSpoken)
        .put("gpu_count", gpuCount)
        .put("fallback_count", fallbackCount)
        .put("npu_jobs_done", npuJobsDone.get())
        .put("npu_errors", npuErrors.get())
        .put("npu_last_route", npuLastRoute.get())
        .put("gap_count", gapSnap.gapCount)
        .put("total_gap_ms", gapSnap.totalGapMs)
        .put("max_gap_ms", gapSnap.maxGapMs)
        .put("freeze_detected", freezeDetected)
        .put("max_clock_jump_ms", maxClockJumpMs)
        .put("freeze_events", freezeEvents)
        .put("samples", samples)
        .put("events", eventsArr)
      TestHelpers.emitResult("scenario_m3_book_long_gpu_npu_busy", json)

      assertTrue("M3: stand-in NPU worker hung", !aegonHung.get() && !roarHung.get())
      assertTrue("M3: clock jump / freeze detected (invalid run; maxJumpMs=$maxClockJumpMs)", !freezeDetected)
      assertEquals("M3: expected 0 TTS fallbacks off GPU", 0, fallbackCount)
      assertEquals("M3: expected 0 playback gaps", 0, gapSnap.gapCount)
      assertTrue("M3: expected at least 1 stand-in NPU job", npuJobsDone.get() >= 1)
    } finally {
      stopNpu.set(true)
      aegon?.let { runCatching { it.cancel() } }
      ThreeEnginesSupport.joinWorkerOrMarkHung(tNpu, 30_000L, if (npuStandin == "llm") aegonHung else roarHung)
      closeEnginesSafely(siren, sirenHung, roar, roarHung, aegon, aegonHung)
      runCatching { if (wakeLock?.isHeld == true) wakeLock.release() }
    }
  }

  @Test
  fun proofS1BusyFallbackAutoReturn() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val llmArgs = ThreeEnginesSupport.loadLlmArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val prompt = ThreeEnginesSupport.formatLfm3Prompt(ThreeEnginesSupport.PROMPT_GENERAL)

    val sirenEvents = Collections.synchronizedList(ArrayList<EngineHardwareEvent>())
    var siren: TtsHandle? = null
    var aegon: LlmHandle? = null
    val sirenHung = AtomicBoolean(false)
    val aegonHung = AtomicBoolean(false)
    val noRoarHung = AtomicBoolean(false)
    try {
      val s = TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.AUTO, npuWaitMs = 1000)
      siren = s
      s.setHardwareListener { sirenEvents.add(it) }
      assertEquals("S1: TTS must load on NPU", "NPU", s.route)

      val a = ThreeEnginesSupport.createAegonHandle(ctx, llmArgs.llmModelFile, route = EngineRoute.AUTO)
      aegon = a
      assertEquals("S1: LLM must load on NPU", "NPU", a.route)
      mem.sample()

      val sirenBase = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      ThreeEnginesSupport.assertSirenNpu(sirenBase.result, expectExactPcm = false, label = "s1_base_tts")
      val aegonBase = ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 160)
      ThreeEnginesSupport.assertAegonHexagon(aegonBase, label = "s1_base_llm")
      sirenEvents.clear()

      // Hold NPU with long LLM generation (> 2 s), then run TTS speak expecting wait -> fallback GPU.
      val llmStarted = CountDownLatch(1)
      val llmResRef = AtomicReference<ThreeEnginesSupport.AegonJobResult?>(null)
      val llmErr = AtomicReference<Throwable?>(null)
      val tLlm = Thread({
        try {
          llmResRef.set(
            ThreeEnginesSupport.runAegonGenerate(a, prompt, maxTokens = 160) { seen ->
              if (seen >= 2) llmStarted.countDown()
            },
          )
        } catch (t: Throwable) {
          llmErr.set(ThreeEnginesSupport.sanitizeThrowable(t, "s1_llm_hold"))
          llmStarted.countDown()
        }
      }, "s1-llm-hold")
      tLlm.start()

      assertTrue("S1: timed out waiting for LLM to hold NPU", ThreeEnginesSupport.waitQuietly(llmStarted, 60_000L))
      val busySpeak = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE)
      val eventsDuringBusy = synchronized(sirenEvents) { ArrayList(sirenEvents) }
      val routePropDuringBusy = s.route

      try {
        tLlm.join(120_000L)
      } finally {
        if (tLlm.isAlive) runCatching { a.cancel() }
        ThreeEnginesSupport.joinWorkerOrMarkHung(tLlm, 90_000L, aegonHung)
      }
      assertTrue("S1: LLM thread hung", !aegonHung.get())
      llmErr.get()?.let { throw it }

      // After LLM releases NPU, next TTS speak must automatically return to NPU with no reload.
      val returnSpeak = ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, baselinePcm = sirenBase.pcm)
      // Give the engine-owned event dispatch thread a brief window to deliver trailing RETURNED events.
      val waitDeadlineMs = SystemClock.elapsedRealtime() + 500L
      while (SystemClock.elapsedRealtime() < waitDeadlineMs) {
        val snap = synchronized(sirenEvents) { ArrayList(sirenEvents) }
        if (snap.any { it.type == "WAITING" && it.route == "NPU" } &&
          snap.any { it.type == "FELL_BACK" && it.reason == "NPU_BUSY" } &&
          snap.any { it.type == "RETURNED" && it.route == "NPU" }
        ) {
          break
        }
        Thread.sleep(20L)
      }
      val allEvents = synchronized(sirenEvents) { ArrayList(sirenEvents) }
      val eventsArr = JSONArray().apply { allEvents.forEach { put(it.toJson()) } }
      val waitingIdx = allEvents.indexOfFirst { it.type == "WAITING" && it.route == "NPU" }
      val fellBackIdx = allEvents.indexOfFirst {
        it.type == "FELL_BACK" && it.route == "GPU" && it.reason == "NPU_BUSY"
      }
      val returnedIdx = allEvents.indexOfFirst { it.type == "RETURNED" && it.route == "NPU" }
      val sawWaiting = waitingIdx >= 0
      val sawFellBack = fellBackIdx >= 0
      val sawReturned = returnedIdx >= 0
      val orderedCorrectly = sawWaiting && sawFellBack && sawReturned &&
        waitingIdx < fellBackIdx && fellBackIdx < returnedIdx &&
        allEvents[waitingIdx].job == allEvents[fellBackIdx].job &&
        allEvents[returnedIdx].job != allEvents[fellBackIdx].job

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("tts_baseline", sirenBase.result.toJson())
        .put("llm_hold", llmResRef.get()!!.toJson())
        .put("busy_speak", busySpeak.result.toJson())
        .put("route_prop_after_busy", routePropDuringBusy)
        .put("return_speak", returnSpeak.result.toJson())
        .put("saw_waiting", sawWaiting)
        .put("saw_fell_back_npu_busy", sawFellBack)
        .put("saw_returned_npu", sawReturned)
        .put("events_ordered_correctly", orderedCorrectly)
        .put("events_during_busy_count", eventsDuringBusy.size)
        .put("events", eventsArr)
      TestHelpers.emitResult("proof_s1_busy_fallback_auto_return", json)

      assertEquals("S1: busy speak must fall back to GPU", "GPU", busySpeak.result.route)
      assertTrue("S1: busy speak fellBack must be true", busySpeak.result.fellBack)
      assertEquals("S1: busy speak fallbackReason must be NPU_BUSY", "NPU_BUSY", busySpeak.result.fallbackReason)
      assertEquals("S1: Siren.route must remain NPU after busy fallback", "NPU", routePropDuringBusy)
      assertTrue("S1: expected WAITING(NPU) event", sawWaiting)
      assertTrue("S1: expected FELL_BACK(GPU, NPU_BUSY) event", sawFellBack)
      assertTrue("S1: expected RETURNED(NPU) event", sawReturned)
      assertTrue(
        "S1: expected WAITING -> FELL_BACK(same job) -> RETURNED(next job) order, events=$eventsArr",
        orderedCorrectly,
      )
      ThreeEnginesSupport.assertSirenNpu(returnSpeak.result, expectExactPcm = true, label = "s1_return_tts")
      assertTrue("S1: return speak fellBack must be false", !returnSpeak.result.fellBack)
    } finally {
      closeEnginesSafely(siren, sirenHung, null, noRoarHung, aegon, aegonHung)
    }
  }

  @Test
  fun proofS2RoutePerJobAndPrepare() {
    val ttsArgs = ThreeEnginesSupport.loadTtsArgs()
    val ctx = TestHelpers.targetContext()
    val devStart = ThreeEnginesSupport.readDeviceSnapshot()
    val mem = ThreeEnginesSupport.MemoryTracker()
    val events = Collections.synchronizedList(ArrayList<EngineHardwareEvent>())

    fun <T> measureCopyMemory(label: String, block: () -> T): Pair<T, JSONObject> {
      val (_, beforeKb) = mem.sample()
      val peakRss = AtomicLong(beforeKb.coerceAtLeast(0L))
      val peakHwm = AtomicLong(0L)
      val polling = AtomicBoolean(true)
      val poller = Thread({
        while (polling.get()) {
          val (hwm, rss) = mem.sample()
          if (rss > 0L) peakRss.accumulateAndGet(rss, ::maxOf)
          if (hwm > 0L) peakHwm.accumulateAndGet(hwm, ::maxOf)
          try {
            Thread.sleep(20L)
          } catch (_: InterruptedException) {
            break
          }
        }
      }, "s2-rss-poll-$label").apply { isDaemon = true; start() }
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
      Thread.sleep(250L)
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

    var siren: TtsHandle? = null
    var gpuOnlySiren: TtsHandle? = null
    try {
      val (s, npuLoadMem) = measureCopyMemory("npu_load") {
        TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.AUTO)
      }
      siren = s
      s.setHardwareListener { events.add(it) }
      assertEquals("S2: TTS must load on NPU", "NPU", s.route)

      val memModel = s.modelMemoryBytes
      val memAuto = s.memoryBytes(EngineRoute.AUTO)
      val memNpu = s.memoryBytes(EngineRoute.NPU)
      val memGpu = s.memoryBytes(EngineRoute.GPU)
      val memCpu = s.memoryBytes(EngineRoute.CPU)
      assertEquals("S2: memoryBytes(AUTO) must match model.memoryBytes", memModel, memAuto)
      assertTrue("S2: memoryBytes(NPU) must be > 0", memNpu > 0L)
      assertTrue("S2: memoryBytes(GPU) must be > 0", memGpu > 0L)
      assertTrue("S2: memoryBytes(CPU) must be > 0", memCpu > 0L)
      val rssAfterLoadKb = npuLoadMem.getLong("settled_rss_kb")

      // Step 1: AUTO job on NPU.
      val (step1, step1NpuMem) = measureCopyMemory("step1_npu") {
        ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, route = EngineRoute.AUTO)
      }
      ThreeEnginesSupport.assertSirenNpu(step1.result, expectExactPcm = false, label = "s2_step1_npu")
      val rssAfterStep1Kb = step1NpuMem.getLong("settled_rss_kb")

      // Step 2: prepare(GPU) and measure time + peak & settled RSS delta.
      val (prepareGpuMs, prepareGpuMem) = measureCopyMemory("prepare_gpu") {
        val prepStartNs = SystemClock.elapsedRealtimeNanos()
        s.prepare(EngineRoute.GPU)
        (SystemClock.elapsedRealtimeNanos() - prepStartNs) / 1e6
      }
      val rssAfterPrepareGpuKb = prepareGpuMem.getLong("settled_rss_kb")
      val rssPreparePeakDeltaBytes = prepareGpuMem.getLong("peak_delta_bytes")
      val rssPrepareSettledDeltaBytes = prepareGpuMem.getLong("settled_delta_bytes")

      // Step 3: explicit GPU job (no fallback, no FELL_BACK/RETURNED events); measure peak & settled.
      val (step3, step3GpuMem) = measureCopyMemory("step3_gpu") {
        ThreeEnginesSupport.runSirenSpeak(s, ThreeEnginesSupport.SHORT_SENTENCE, route = EngineRoute.GPU)
      }
      val hwmAfterStep3Kb = step3GpuMem.getLong("peak_hwm_kb")
      val rssAfterStep3Kb = step3GpuMem.getLong("settled_rss_kb")
      val gpuCopyCombinedPeakDeltaBytes = if (rssAfterStep1Kb > 0L) {
        (maxOf(prepareGpuMem.getLong("peak_rss_kb"), step3GpuMem.getLong("peak_rss_kb")) - rssAfterStep1Kb) * 1024L
      } else {
        -1L
      }
      val gpuCopyCombinedSettledDeltaBytes = if (rssAfterStep1Kb > 0L && rssAfterStep3Kb > 0L) {
        (rssAfterStep3Kb - rssAfterStep1Kb) * 1024L
      } else {
        -1L
      }
      assertEquals("S2 step3: must run on GPU", "GPU", step3.result.route)
      assertTrue("S2 step3: explicit GPU job must have fellBack=false", !step3.result.fellBack)
      assertTrue("S2 step3: rms too low", step3.result.rms >= ThreeEnginesSupport.MIN_RMS)
      assertEquals("S2 step3: textDone mismatch", step3.result.textLen, step3.result.textDone)
      assertEquals("S2 step3: Siren.route must remain NPU", "NPU", s.route)

      // Step 4: AUTO job back on NPU (drops extra GPU copy, bit-identical vs step 1).
      val step4 = ThreeEnginesSupport.runSirenSpeak(
        s,
        ThreeEnginesSupport.SHORT_SENTENCE,
        baselinePcm = step1.pcm,
        route = EngineRoute.AUTO,
      )
      val (_, rssAfterDropImmediateKb) = mem.sample()
      Thread.sleep(250L)
      val (_, rssAfterDropSettledKb) = mem.sample()
      ThreeEnginesSupport.assertSirenNpu(step4.result, expectExactPcm = true, label = "s2_step4_npu")
      assertTrue("S2 step4: fellBack must be false", !step4.result.fellBack)
      val allEvents = synchronized(events) { ArrayList(events) }
      val hadFallbackOrReturn = allEvents.any { it.type == "FELL_BACK" || it.type == "RETURNED" }
      val eventsArr = JSONArray().apply { allEvents.forEach { put(it.toJson()) } }

      // Close AUTO engine, wait to settle, then measure a standalone GPU-only copy (peak & settled).
      s.close()
      siren = null
      Thread.sleep(250L)
      val (g, gpuOnlyLoadMem) = measureCopyMemory("gpu_only_load") {
        TtsHandle.open(ctx, ttsArgs.ttsDir, route = EngineRoute.GPU, lowPriority = true)
      }
      gpuOnlySiren = g
      assertEquals("S2 standalone GPU: must load on GPU", "GPU", g.route)
      val (gpuOnlySpeak, gpuOnlySpeakMem) = measureCopyMemory("gpu_only_speak") {
        ThreeEnginesSupport.runSirenSpeak(g, ThreeEnginesSupport.SHORT_SENTENCE)
      }
      assertEquals("S2 standalone GPU speak: must run on GPU", "GPU", gpuOnlySpeak.result.route)
      assertTrue("S2 standalone GPU speak: must not fall back", !gpuOnlySpeak.result.fellBack)
      g.close()
      gpuOnlySiren = null
      Thread.sleep(250L)
      val (_, rssAfterGpuOnlyCloseKb) = mem.sample()

      val adspFinal = ThreeEnginesSupport.inspectAdspLibraryPath()
      val json = baseResult(mem, devStart, adspFinal)
        .put("reported_memory_bytes_model", memModel)
        .put("reported_memory_bytes_auto", memAuto)
        .put("reported_memory_bytes_npu", memNpu)
        .put("reported_memory_bytes_gpu", memGpu)
        .put("reported_memory_bytes_cpu", memCpu)
        .put("npu_copy_load_mem", npuLoadMem)
        .put("npu_copy_step1_mem", step1NpuMem)
        .put("gpu_extra_copy_prepare_mem", prepareGpuMem)
        .put("gpu_extra_copy_step3_mem", step3GpuMem)
        .put("gpu_extra_copy_combined_peak_delta_bytes", gpuCopyCombinedPeakDeltaBytes)
        .put("gpu_extra_copy_combined_settled_delta_bytes", gpuCopyCombinedSettledDeltaBytes)
        .put("gpu_only_copy_load_mem", gpuOnlyLoadMem)
        .put("gpu_only_copy_speak_mem", gpuOnlySpeakMem)
        .put("gpu_only_after_close_settled_rss_kb", rssAfterGpuOnlyCloseKb)
        .put("rss_after_load_kb", rssAfterLoadKb)
        .put("rss_after_step1_npu_kb", rssAfterStep1Kb)
        .put("prepare_gpu_ms", prepareGpuMs)
        .put("rss_after_prepare_gpu_kb", rssAfterPrepareGpuKb)
        .put("rss_prepare_peak_delta_bytes", rssPreparePeakDeltaBytes)
        .put("rss_prepare_delta_bytes", rssPrepareSettledDeltaBytes)
        .put(
          "rss_prepare_delta_vs_reported_ratio",
          if (memGpu > 0L && rssPrepareSettledDeltaBytes >= 0L) rssPrepareSettledDeltaBytes.toDouble() / memGpu.toDouble() else JSONObject.NULL,
        )
        .put("rss_after_step3_gpu_kb", rssAfterStep3Kb)
        .put("hwm_after_step3_gpu_kb", hwmAfterStep3Kb)
        .put("rss_after_step4_drop_immediate_kb", rssAfterDropImmediateKb)
        .put("rss_after_step4_drop_settled_kb", rssAfterDropSettledKb)
        .put("had_fallback_or_return_event", hadFallbackOrReturn)
        .put("step1_auto_npu", step1.result.toJson())
        .put("step3_explicit_gpu", step3.result.toJson())
        .put("step4_auto_npu", step4.result.toJson())
        .put("gpu_only_speak", gpuOnlySpeak.result.toJson())
        .put("events", eventsArr)
      TestHelpers.emitResult("proof_s2_route_per_job_and_prepare", json)

      assertTrue("S2: explicit GPU route-per-job must emit zero FELL_BACK/RETURNED events", !hadFallbackOrReturn)
    } finally {
      runCatching { gpuOnlySiren?.close() }
      runCatching { siren?.close() }
    }
  }

  companion object {
    private const val TAG = "ThreeEnginesTier"
  }
}
