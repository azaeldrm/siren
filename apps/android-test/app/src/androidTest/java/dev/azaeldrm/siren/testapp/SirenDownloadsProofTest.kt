// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import dev.azaeldrm.siren.CatalogEntry
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SirenModels
import dev.azaeldrm.siren.SpeakOptions
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class SirenDownloadsProofTest {
  @Test
  fun testRealDownloadsInterruptResumeVerifyAndSpeak() {
    val args = TestHelpers.args()
    val expectedModels = args.getString("expected_models")?.toIntOrNull() ?: 3
    val requestedResumeIndex = args.getString("resume_index")?.toIntOrNull() ?: -1
    val perModelTimeoutS = args.getString("per_model_timeout_s")?.toLongOrNull() ?: 300L
    val rawMobileData = args.getString("mobile_data")?.trim()?.lowercase()
    val mobileData = rawMobileData == "true" || rawMobileData == "1"

    val ctx = TestHelpers.targetContext()
    val networkStart = describeActiveNetwork(ctx)
    val modelsRoot = File(ctx.noBackupFilesDir ?: ctx.filesDir, "siren-models")
    val entriesJson = JSONArray()

    SirenModels(ctx).use { models ->
      val catalog = models.catalog
      assertEquals("catalog.size mismatch", expectedModels, catalog.size)

      val alreadyVerifiedIds = LinkedHashSet<String>()
      for (entry in catalog) {
        if (isAlreadyVerified(models, entry)) {
          alreadyVerifiedIds.add(entry.id)
        }
      }

      val resumeTargetId = chooseResumeTarget(catalog, alreadyVerifiedIds, requestedResumeIndex)
      Log.i(
        TAG,
        "catalog=${catalog.size} alreadyVerified=${alreadyVerifiedIds.size} " +
          "resumeTarget=${resumeTargetId ?: "none"} mobileData=$mobileData " +
          "networkStart=${networkStart.optString("type")}(unmetered=${networkStart.opt("unmetered")})",
      )

      for (entry in catalog) {
        val entryObj = JSONObject()
          .put("id", entry.id)
          .put("family", entry.family)
          .put("total_bytes", entry.totalBytes)

        val skippedInitially = entry.id in alreadyVerifiedIds
        entryObj.put("skipped_already_verified", skippedInitially)

        if (!skippedInitially) {
          val downloadStart = SystemClock.elapsedRealtime()
          if (entry.id == resumeTargetId) {
            val resumeStats = downloadWithInterruptAndResume(
              models = models,
              modelsRoot = modelsRoot,
              entry = entry,
              timeoutS = perModelTimeoutS,
              mobileData = mobileData,
            )
            entryObj
              .put("interrupt_resume_tested", true)
              .put("paused_bytes", resumeStats.pausedBytes)
              .put("staging_bytes_after_pause", resumeStats.stagingBytesAfterPause)
              .put("resumed_from_bytes", resumeStats.resumedFromBytes)
            assertTrue("staging bytes must be > 0 after pause for ${entry.id}", resumeStats.stagingBytesAfterPause > 0L)
            assertTrue(
              "resumedFromBytes (${resumeStats.resumedFromBytes}) must be >= stagingBytesAfterPause (${resumeStats.stagingBytesAfterPause}) for ${entry.id}",
              resumeStats.resumedFromBytes >= resumeStats.stagingBytesAfterPause,
            )
          } else {
            awaitDownloadReady(models, entry, perModelTimeoutS, mobileData)
            entryObj.put("interrupt_resume_tested", false)
          }
          entryObj.put("download_wall_ms", SystemClock.elapsedRealtime() - downloadStart)
        }

        // Full SHA-256 verification on the installed folder.
        val folder = models.folder(entry.id)
        assertNotNull("models.folder(${entry.id}) returned null after Ready", folder)
        Siren.verifyModel(folder!!)
        entryObj.put("sha256_verified", true)

        // Second download call must emit Ready immediately (< 1500 ms) with zero Downloading states.
        val recheckStart = SystemClock.elapsedRealtime()
        val recheckLatch = CountDownLatch(1)
        val sawDownloadingOnRecheck = AtomicBoolean(false)
        val recheckError = AtomicReference<String?>(null)
        models.download(entry.id, mobileData = mobileData) { st ->
          when (st) {
            is ModelState.Downloading -> sawDownloadingOnRecheck.set(true)
            is ModelState.Ready -> recheckLatch.countDown()
            is ModelState.Failed -> {
              recheckError.set("${st.error.name}: ${st.message}")
              recheckLatch.countDown()
            }
            else -> Unit
          }
        }
        assertTrue("recheck download(${entry.id}) timed out", recheckLatch.await(1500L, TimeUnit.MILLISECONDS))
        val recheckMs = SystemClock.elapsedRealtime() - recheckStart
        assertTrue("recheck failed for ${entry.id}: ${recheckError.get()}", recheckError.get() == null)
        assertTrue("recheck emitted Downloading for ${entry.id}", !sawDownloadingOnRecheck.get())
        entryObj
          .put("recheck_ready_ms", recheckMs)
          .put("recheck_saw_downloading", sawDownloadingOnRecheck.get())

        // Load and speak silently to prove end-to-end usability.
        Siren.load(ctx, folder, SirenOptions(route = Route.AUTO, threads = 2)).use { siren ->
          val chunks = ArrayList<ShortArray>()
          val res = siren.speak(SPEAK_CHECK_SENTENCE, SpeakOptions()) { chunk ->
            chunks.add(chunk.samples.copyOf())
            true
          }
          val rms = TestHelpers.computeRms(chunks)
          assertTrue("samples must be > 0 for ${entry.id}", res.samples > 0L)
          assertTrue("rms=$rms too low for ${entry.id}", rms >= MIN_RMS)
          assertEquals("textDone mismatch for ${entry.id}", SPEAK_CHECK_SENTENCE.length, res.textDone)

          entryObj
            .put("speak_route", res.route.name)
            .put("sample_rate", siren.model.sampleRate)
            .put("samples", res.samples)
            .put("rms", rms)
            .put("first_audio_ms", res.firstOutputMs)
            .put("total_ms", res.totalMs)
            .put("text_done", res.textDone)
            .put("text_len", SPEAK_CHECK_SENTENCE.length)
        }

        Log.i(
          TAG,
          "model=${entry.id} family=${entry.family} skipped=$skippedInitially " +
            "resume=${entry.id == resumeTargetId} recheckMs=$recheckMs",
        )
        entriesJson.put(entryObj)
      }
    }

    val networkEnd = describeActiveNetwork(ctx)
    val networkType = networkStart.optString("type", "unknown")
    Log.i(
      TAG,
      "done mobileData=$mobileData networkStart=$networkType networkEnd=${networkEnd.optString("type", "unknown")}",
    )

    TestHelpers.emitResult(
      "downloads_proof",
      JSONObject()
        .put("expected_models", expectedModels)
        .put("resume_target_requested_index", requestedResumeIndex)
        .put("mobile_data_allowed", mobileData)
        .put("network_type", networkType)
        .put("network_start", networkStart)
        .put("network_end", networkEnd)
        .put("results", entriesJson),
    )
  }

  private data class ResumeStats(
    val pausedBytes: Long,
    val stagingBytesAfterPause: Long,
    val resumedFromBytes: Long,
  )

  private fun isAlreadyVerified(models: SirenModels, entry: CatalogEntry): Boolean {
    if (models.state(entry.id) != ModelState.Ready) return false
    val folder = models.folder(entry.id) ?: return false
    return runCatching {
      Siren.verifyModel(folder)
      true
    }.getOrDefault(false)
  }

  private fun chooseResumeTarget(
    catalog: List<CatalogEntry>,
    alreadyVerifiedIds: Set<String>,
    requestedIndex: Int,
  ): String? {
    if (requestedIndex >= 0 && requestedIndex < catalog.size) {
      val candidate = catalog[requestedIndex]
      if (candidate.id !in alreadyVerifiedIds) return candidate.id
    }
    val missing = catalog.filter { it.id !in alreadyVerifiedIds }
    if (missing.isEmpty()) return null
    val atLeast50Mb = missing.filter { it.totalBytes >= 50_000_000L }
    return (atLeast50Mb.minByOrNull { it.totalBytes } ?: missing.first()).id
  }

  private fun awaitDownloadReady(
    models: SirenModels,
    entry: CatalogEntry,
    timeoutS: Long,
    mobileData: Boolean,
  ) {
    val doneLatch = CountDownLatch(1)
    val errorRef = AtomicReference<String?>(null)
    val waitingSinceMs = AtomicLong(0L)
    val startMs = SystemClock.elapsedRealtime()

    models.download(entry.id, mobileData = mobileData) { st ->
      when (st) {
        is ModelState.Waiting -> waitingSinceMs.compareAndSet(0L, SystemClock.elapsedRealtime())
        is ModelState.Downloading -> waitingSinceMs.set(0L)
        is ModelState.Verifying -> waitingSinceMs.set(0L)
        is ModelState.Ready -> doneLatch.countDown()
        is ModelState.Failed -> {
          errorRef.set("${st.error.name}: ${st.message}")
          doneLatch.countDown()
        }
        is ModelState.Missing -> Unit
      }
    }

    while (doneLatch.count > 0L) {
      val now = SystemClock.elapsedRealtime()
      val ws = waitingSinceMs.get()
      if (ws > 0L && now - ws > WAITING_FAIL_MS) {
        models.pause(entry.id)
        fail("Model ${entry.id} stuck in Waiting (mobileData=$mobileData) for > ${WAITING_FAIL_MS / 1000}s")
      }
      if (now - startMs > timeoutS * 1000L) {
        models.pause(entry.id)
        fail("Timed out downloading ${entry.id} after ${timeoutS}s")
      }
      doneLatch.await(250L, TimeUnit.MILLISECONDS)
    }

    errorRef.get()?.let { fail("Download failed for ${entry.id}: $it") }
  }

  private fun downloadWithInterruptAndResume(
    models: SirenModels,
    modelsRoot: File,
    entry: CatalogEntry,
    timeoutS: Long,
    mobileData: Boolean,
  ): ResumeStats {
    val pauseThreshold = if (entry.totalBytes > 4_000_000L) {
      2_000_000L
    } else {
      (entry.totalBytes / 4L).coerceAtLeast(64_000L)
    }
    val pauseUpperLimit = (entry.totalBytes * 85L / 100L).coerceAtLeast(pauseThreshold + 1L)

    val hitPausePoint = CountDownLatch(1)
    val lastBytes = AtomicLong(0L)
    val earlyDone = AtomicBoolean(false)
    val errorRef = AtomicReference<String?>(null)
    val waitingSinceMs = AtomicLong(0L)
    val startMs = SystemClock.elapsedRealtime()

    models.download(entry.id, mobileData = mobileData) { st ->
      when (st) {
        is ModelState.Waiting -> waitingSinceMs.compareAndSet(0L, SystemClock.elapsedRealtime())
        is ModelState.Downloading -> {
          waitingSinceMs.set(0L)
          lastBytes.set(st.bytesDownloaded)
          if (st.bytesDownloaded in pauseThreshold..pauseUpperLimit) {
            hitPausePoint.countDown()
          }
        }
        is ModelState.Verifying -> waitingSinceMs.set(0L)
        is ModelState.Ready -> {
          earlyDone.set(true)
          hitPausePoint.countDown()
        }
        is ModelState.Failed -> {
          errorRef.set("${st.error.name}: ${st.message}")
          hitPausePoint.countDown()
        }
        is ModelState.Missing -> Unit
      }
    }

    while (hitPausePoint.count > 0L) {
      val now = SystemClock.elapsedRealtime()
      val ws = waitingSinceMs.get()
      if (ws > 0L && now - ws > WAITING_FAIL_MS) {
        models.pause(entry.id)
        fail("Model ${entry.id} stuck in Waiting (mobileData=$mobileData) before pause point")
      }
      if (now - startMs > timeoutS * 1000L) {
        models.pause(entry.id)
        fail("Timed out waiting to reach pause point for ${entry.id}")
      }
      hitPausePoint.await(100L, TimeUnit.MILLISECONDS)
    }

    errorRef.get()?.let { fail("Download failed before pause for ${entry.id}: $it") }
    assertTrue("Model ${entry.id} finished before pause could trigger", !earlyDone.get())

    models.pause(entry.id)
    val pausedBytes = waitForStagingToSettle(modelsRoot, entry.id, lastBytes.get())
    val stagingBytesAfterPause = stagingBytesOnDisk(modelsRoot, entry.id)

    // Resume from paused state and capture the very first Downloading event.
    val doneLatch = CountDownLatch(1)
    val resumedFromBytes = AtomicLong(-1L)
    val dlEventCount = AtomicInteger(0)
    val resumeError = AtomicReference<String?>(null)
    val resumeWaitingSince = AtomicLong(0L)
    val resumeStart = SystemClock.elapsedRealtime()

    models.download(entry.id, mobileData = mobileData) { st ->
      when (st) {
        is ModelState.Waiting -> resumeWaitingSince.compareAndSet(0L, SystemClock.elapsedRealtime())
        is ModelState.Downloading -> {
          resumeWaitingSince.set(0L)
          if (dlEventCount.incrementAndGet() == 1) {
            resumedFromBytes.compareAndSet(-1L, st.bytesDownloaded)
          }
        }
        is ModelState.Verifying -> resumeWaitingSince.set(0L)
        is ModelState.Ready -> doneLatch.countDown()
        is ModelState.Failed -> {
          resumeError.set("${st.error.name}: ${st.message}")
          doneLatch.countDown()
        }
        is ModelState.Missing -> Unit
      }
    }

    while (doneLatch.count > 0L) {
      val now = SystemClock.elapsedRealtime()
      val ws = resumeWaitingSince.get()
      if (ws > 0L && now - ws > WAITING_FAIL_MS) {
        models.pause(entry.id)
        fail("Model ${entry.id} stuck in Waiting (mobileData=$mobileData) after resume")
      }
      if (now - resumeStart > timeoutS * 1000L) {
        models.pause(entry.id)
        fail("Timed out resuming ${entry.id} after ${timeoutS}s")
      }
      doneLatch.await(250L, TimeUnit.MILLISECONDS)
    }

    resumeError.get()?.let { fail("Resume failed for ${entry.id}: $it") }
    return ResumeStats(
      pausedBytes = pausedBytes,
      stagingBytesAfterPause = stagingBytesAfterPause,
      resumedFromBytes = resumedFromBytes.get(),
    )
  }

  private fun describeActiveNetwork(ctx: Context): JSONObject {
    val obj = JSONObject()
    val caps = runCatching {
      val cm = ctx.getSystemService(ConnectivityManager::class.java)
      val active = cm?.activeNetwork
      if (active != null) cm.getNetworkCapabilities(active) else null
    }.getOrNull()
    if (caps == null) {
      return obj
        .put("type", "none")
        .put("unmetered", false)
        .put("transports", JSONArray())
    }
    val transports = JSONArray()
    val hasWifi = caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
    val hasCellular = caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR)
    val hasEthernet = caps.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET)
    val hasVpn = caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN)
    if (hasWifi) transports.put("wifi")
    if (hasCellular) transports.put("cellular")
    if (hasEthernet) transports.put("ethernet")
    if (hasVpn) transports.put("vpn")
    val primary = when {
      hasWifi -> "wifi"
      hasCellular -> "cellular"
      hasEthernet -> "ethernet"
      hasVpn -> "vpn"
      else -> "other"
    }
    val unmetered = caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) ||
      caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_TEMPORARILY_NOT_METERED)
    return obj
      .put("type", primary)
      .put("unmetered", unmetered)
      .put("transports", transports)
  }

  private fun waitForStagingToSettle(modelsRoot: File, modelId: String, reportedBytes: Long): Long {
    var prev = stagingBytesOnDisk(modelsRoot, modelId)
    val deadline = SystemClock.elapsedRealtime() + 5_000L
    while (SystemClock.elapsedRealtime() < deadline) {
      Thread.sleep(500L)
      val cur = stagingBytesOnDisk(modelsRoot, modelId)
      if (cur == prev) break
      prev = cur
    }
    return reportedBytes
  }

  private fun stagingBytesOnDisk(modelsRoot: File, modelId: String): Long {
    val modelDir = File(modelsRoot, modelId)
    if (!modelDir.isDirectory) return 0L
    var total = 0L
    val children = modelDir.listFiles() ?: return 0L
    for (child in children) {
      if (child.isDirectory && child.name.startsWith("staging-")) {
        total += child.walkTopDown().filter { it.isFile }.sumOf { it.length() }
      }
    }
    return total
  }

  companion object {
    private const val TAG = "SirenDownloadsProof"
    private const val MIN_RMS = 0.005
    private const val WAITING_FAIL_MS = 15_000L
    private const val SPEAK_CHECK_SENTENCE = "The clear morning breeze drifted gently across the quiet harbor."
  }
}
