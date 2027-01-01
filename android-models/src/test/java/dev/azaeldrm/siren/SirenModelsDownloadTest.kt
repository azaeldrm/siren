// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.File
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SirenModelsDownloadTest {
  private fun makeFakeConfigBytes(modelId: String = "fake-dl-v1", sampleRate: Int = 16_000): ByteArray = """
    {
      "model_id": "$modelId",
      "family": "fake",
      "name": "Fake Downloaded Model",
      "sample_rate": $sampleRate,
      "min_speed": 0.5,
      "max_speed": 2.0,
      "samples_per_word": 800,
      "route_order": ["cpu"],
      "route_behaviors": {},
      "drop_word_index": -1,
      "speed_test_text": "one two three",
      "default_voice": "v_default",
      "voices": [{"id": "v_default", "name": "Default", "language": "en-US"}],
      "languages": ["en-US"]
    }
  """.trimIndent().toByteArray(Charsets.UTF_8)

  private fun makeEntry(
    id: String,
    files: List<CatalogFile>,
    family: String = "fake",
    defaultVoice: String = "v_default",
  ): CatalogEntry = CatalogEntry(
    id = id,
    family = family,
    name = "Test Model $id",
    languages = listOf("en-US"),
    license = "MIT",
    defaultVoice = defaultVoice,
    published = true,
    files = files,
    voices = listOf(CatalogVoice(defaultVoice, "Default", "en-US", null)),
    totalBytes = files.sumOf { it.size },
  )

  private fun awaitTerminal(
    models: SirenModels,
    id: String,
    mobileData: Boolean = false,
  ): Pair<ModelState, List<ModelState>> {
    val events = CopyOnWriteArrayList<ModelState>()
    val done = CountDownLatch(1)
    val terminal = AtomicReference<ModelState>()
    models.download(id, mobileData = mobileData) { st ->
      events += st
      if (st == ModelState.Ready || st is ModelState.Failed) {
        terminal.set(st)
        done.countDown()
      }
    }
    assertTrue("download did not finish in time; events=$events", done.await(15, TimeUnit.SECONDS))
    return terminal.get() to events.toList()
  }

  @Test
  fun multiFileDownloadResumeVerifyInstallAndLoadIntoRealCore() {
    val root = Files.createTempDirectory("siren-dl-ok-").toFile()
    LocalModelServer().use { server ->
      try {
        val cfgBytes = makeFakeConfigBytes()
        val extraBytes = ByteArray(120_000) { (it * 31 + 13).toByte() }
        val cfgPath = "/m/config.json"
        val extraPath = "/m/sub/weights.bin"

        server.routeBytes(cfgPath, cfgBytes)
        // Cut the TCP stream mid-way on attempt 1, then serve 206 Partial Content on resume!
        server.route(extraPath) { attempt, _ ->
          if (attempt == 1) {
            ScriptedResponse.ServeBytes(extraBytes, cutAfterBytes = 32_768)
          } else {
            ScriptedResponse.ServeBytes(extraBytes)
          }
        }

        val entry = makeEntry(
          id = "fake-multi",
          files = listOf(
            CatalogFile("config", "config.json", listOf(server.urlFor(cfgPath)), cfgBytes.size.toLong(), LocalTestDownloadHost.sha256Hex(cfgBytes), "MIT"),
            CatalogFile("weights", "sub/weights.bin", listOf(server.urlFor(extraPath)), extraBytes.size.toLong(), LocalTestDownloadHost.sha256Hex(extraBytes), "MIT"),
          ),
        )
        val host = LocalTestDownloadHost(root, server.port)
        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          assertEquals(ModelState.Missing, models.state("fake-multi"))
          assertNull(models.folder("fake-multi"))

          // Attempt 1 cuts connection mid-file -> fails with CONNECTION and leaves no usable folder.
          val (firstState, _) = awaitTerminal(models, "fake-multi")
          assertTrue("expected CONNECTION failure after cut, got $firstState", firstState is ModelState.Failed && firstState.error == DownloadError.CONNECTION)
          assertNull("half-downloaded model must not be usable", models.folder("fake-multi"))

          // Attempt 2 resumes with Range header, verifies all files, and installs atomically!
          val (secondState, events) = awaitTerminal(models, "fake-multi")
          assertEquals(ModelState.Ready, secondState)
          assertTrue("must pass through Verifying state", events.any { it == ModelState.Verifying })

          val installed = models.folder("fake-multi")
          assertNotNull(installed)
          assertArrayEquals(cfgBytes, File(installed!!, "config.json").readBytes())
          assertArrayEquals(extraBytes, File(installed, "sub/weights.bin").readBytes())
          assertTrue(File(installed, "siren.json").isFile)

          // Verify Range resume occurred and privacy headers carried zero device/app/user details.
          val extraReqs = server.requests.filter { it.path == extraPath }
          assertTrue("expected resumed Range request, got $extraReqs", extraReqs.any { it.headers["range"] == "bytes=32768-" })
          for (req in server.requests) {
            assertEquals("neutral User-Agent required", ModelDownloader.USER_AGENT, req.headers["user-agent"])
            assertEquals("identity", req.headers["accept-encoding"])
            assertFalse("no Cookie header", "cookie" in req.headers)
            assertFalse("no Authorization header", "authorization" in req.headers)
          }

          // Installed folder passes real C ABI Siren.verifyModel() via libsiren.so!
          Siren.verifyModel(installed)
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun rejectsHttpRedirectWrongBytesWrongSizeMissingServerAndFullStorage() {
    val root = Files.createTempDirectory("siren-dl-err-").toFile()
    LocalModelServer().use { server ->
      try {
        val goodBytes = ByteArray(16_384) { (it * 7 + 1).toByte() }
        val goodSha = LocalTestDownloadHost.sha256Hex(goodBytes)
        val badBytes = goodBytes.copyOf().also { it[0] = (it[0].toInt() xor 0xFF).toByte() }

        // 1. Redirect to disallowed plain HTTP host.
        server.route("/redir-http") { _, _ ->
          ScriptedResponse.Redirect(302, "http://example.com/evil.bin")
        }
        // 2. Wrong bytes (corrupt payload matching length but wrong SHA-256).
        server.routeBytes("/wrong-bytes", badBytes)
        // 3. Wrong Content-Length.
        server.route("/wrong-size") { _, _ ->
          ScriptedResponse.ServeBytes(goodBytes, contentLengthOverride = goodBytes.size.toLong() + 100L)
        }
        // 4. Truncated stream (cuts early, never finishes).
        server.route("/truncated") { _, _ ->
          ScriptedResponse.ServeBytes(goodBytes, cutAfterBytes = 1024)
        }
        // 5. Missing 404.
        server.route("/missing") { _, _ -> ScriptedResponse.StatusCode(404) }

        val entries = listOf(
          makeEntry("m-redir", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/redir-http")), goodBytes.size.toLong(), goodSha, "MIT"))),
          makeEntry("m-bytes", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/wrong-bytes")), goodBytes.size.toLong(), goodSha, "MIT"))),
          makeEntry("m-size", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/wrong-size")), goodBytes.size.toLong(), goodSha, "MIT"))),
          makeEntry("m-trunc", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/truncated")), goodBytes.size.toLong(), goodSha, "MIT"))),
          makeEntry("m-404", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/missing")), goodBytes.size.toLong(), goodSha, "MIT"))),
          makeEntry("m-space", listOf(CatalogFile("f", "f.bin", listOf(server.urlFor("/ok")), goodBytes.size.toLong(), goodSha, "MIT"))),
        )
        server.routeBytes("/ok", goodBytes)

        val host = LocalTestDownloadHost(root, server.port)
        SirenModels(host, entries, supportsFamily = { true }).use { models ->
          val (r1, _) = awaitTerminal(models, "m-redir")
          assertTrue("expected SERVER error on HTTP redirect, got $r1", r1 is ModelState.Failed && r1.error == DownloadError.SERVER)
          assertNull(models.folder("m-redir"))

          val (r2, _) = awaitTerminal(models, "m-bytes")
          assertTrue("expected VERIFICATION error on bad SHA-256, got $r2", r2 is ModelState.Failed && r2.error == DownloadError.VERIFICATION)
          assertNull(models.folder("m-bytes"))

          val (r3, _) = awaitTerminal(models, "m-size")
          assertTrue("expected SERVER error on bad Content-Length, got $r3", r3 is ModelState.Failed && r3.error == DownloadError.SERVER)
          assertNull(models.folder("m-size"))

          val (r4, _) = awaitTerminal(models, "m-trunc")
          assertTrue("expected CONNECTION error on truncated body, got $r4", r4 is ModelState.Failed && r4.error == DownloadError.CONNECTION)
          assertNull(models.folder("m-trunc"))

          val (r5, _) = awaitTerminal(models, "m-404")
          assertTrue("expected SERVER error on 404, got $r5", r5 is ModelState.Failed && r5.error == DownloadError.SERVER)
          assertNull(models.folder("m-404"))

          // Full storage fails before touching network!
          host.usableSpaceOverride = 1_000_000L // below 8 MiB headroom
          val beforeReqs = server.requests.size
          val (r6, _) = awaitTerminal(models, "m-space")
          assertTrue("expected SPACE error on full storage, got $r6", r6 is ModelState.Failed && r6.error == DownloadError.SPACE)
          assertEquals("must not make HTTP requests when storage is full", beforeReqs, server.requests.size)
          assertNull(models.folder("m-space"))
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun secondAddressFallbackWifiOnlyPauseDeleteAndSafeUpdates() {
    val root = Files.createTempDirectory("siren-dl-feat-").toFile()
    LocalModelServer().use { server ->
      try {
        val v1Bytes = makeFakeConfigBytes("fake-upd-v1", sampleRate = 16_000)
        val v1Sha = LocalTestDownloadHost.sha256Hex(v1Bytes)
        val v2Bytes = makeFakeConfigBytes("fake-upd-v2", sampleRate = 24_000)
        val v2Sha = LocalTestDownloadHost.sha256Hex(v2Bytes)
        val bigBytes = ByteArray(128_000) { (it * 19 + 5).toByte() }
        val bigSha = LocalTestDownloadHost.sha256Hex(bigBytes)

        // 1. Primary address fails (500) or serves corrupt bytes; second address serves exact bytes!
        server.route("/primary-500") { _, _ -> ScriptedResponse.StatusCode(500) }
        server.routeBytes("/mirror-v1", v1Bytes)

        val mirrorEntry = makeEntry(
          id = "m-mirror",
          files = listOf(
            CatalogFile(
              role = "config",
              path = "config.json",
              urls = listOf(server.urlFor("/primary-500"), server.urlFor("/mirror-v1")),
              size = v1Bytes.size.toLong(),
              sha256 = v1Sha,
              license = "MIT",
            ),
          ),
        )

        // 2. Wi-Fi only by default + mobileData override.
        server.routeBytes("/wifi-file", v1Bytes)
        val wifiEntry = makeEntry(
          id = "m-wifi",
          files = listOf(CatalogFile("config", "config.json", listOf(server.urlFor("/wifi-file")), v1Bytes.size.toLong(), v1Sha, "MIT")),
        )

        // 3. Pause + resume mid-download.
        val firstChunkSent = CountDownLatch(1)
        val holdStream = CountDownLatch(1)
        val pauseAttempts = AtomicInteger(0)
        server.route("/pausable") { attempt, _ ->
          pauseAttempts.set(attempt)
          if (attempt == 1) {
            ScriptedResponse.ServeBytes(bigBytes, pauseLatch = holdStream, onFirstChunkSent = firstChunkSent)
          } else {
            ScriptedResponse.ServeBytes(bigBytes)
          }
        }
        val pauseEntry = makeEntry(
          id = "m-pause",
          files = listOf(CatalogFile("weights", "weights.bin", listOf(server.urlFor("/pausable")), bigBytes.size.toLong(), bigSha, "MIT")),
        )

        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)
        SirenModels(host, listOf(mirrorEntry, wifiEntry, pauseEntry), supportsFamily = { true }).use { models ->
          // Second address fallback succeeds!
          val (mState, _) = awaitTerminal(models, "m-mirror")
          assertEquals(ModelState.Ready, mState)
          val v1Folder = models.folder("m-mirror")
          assertNotNull(v1Folder)
          assertArrayEquals(v1Bytes, File(v1Folder!!, "config.json").readBytes())
          Siren.verifyModel(v1Folder)

          // Safe update: switch m-mirror to v2 with a broken server -> old v1 folder stays 100% intact!
          server.route("/v2-broken") { _, _ -> ScriptedResponse.StatusCode(503) }
          val v2Broken = makeEntry(
            id = "m-mirror",
            files = listOf(CatalogFile("config", "config.json", listOf(server.urlFor("/v2-broken")), v2Bytes.size.toLong(), v2Sha, "MIT")),
          )
          models.replaceCatalogEntryForUpdate(v2Broken)
          val (updFail, _) = awaitTerminal(models, "m-mirror")
          assertTrue("expected SERVER failure on broken update, got $updFail", updFail is ModelState.Failed)
          val stillV1 = models.folder("m-mirror")
          assertEquals("old installed version must stay intact when update fails", v1Folder, stillV1)
          assertArrayEquals(v1Bytes, File(stillV1!!, "config.json").readBytes())
          Siren.verifyModel(stillV1)

          // Now provide valid v2 -> update succeeds, flips atomically to v2, and removes old v1 folder!
          server.routeBytes("/v2-ok", v2Bytes)
          val v2Good = makeEntry(
            id = "m-mirror",
            files = listOf(CatalogFile("config", "config.json", listOf(server.urlFor("/v2-ok")), v2Bytes.size.toLong(), v2Sha, "MIT")),
          )
          models.replaceCatalogEntryForUpdate(v2Good)
          val (updOk, _) = awaitTerminal(models, "m-mirror")
          assertEquals(ModelState.Ready, updOk)
          val nowV2 = models.folder("m-mirror")
          assertNotNull(nowV2)
          assertFalse("new revision must live in a new revision directory", nowV2 == v1Folder)
          assertFalse("old revision directory must be cleaned up after activation", v1Folder.exists())
          val staleStaging = File(root, "m-mirror").listFiles()?.filter { it.name.startsWith("staging-") }.orEmpty()
          assertTrue("stale staging dirs must be cleaned after update: $staleStaging", staleStaging.isEmpty())
          assertArrayEquals(v2Bytes, File(nowV2!!, "config.json").readBytes())
          Siren.verifyModel(nowV2)

          // Verify listener callback runs outside ModelDownloader.lock (cross-thread state() call never deadlocks).
          models.delete("m-mirror")
          val listenerChecked = CountDownLatch(1)
          val doneReentry = CountDownLatch(1)
          models.download("m-mirror") { st ->
            if (st is ModelState.Downloading && listenerChecked.count > 0L) {
              val t = Thread { assertNotNull(models.state("m-mirror")) }
              t.start()
              t.join(2_000)
              assertFalse("cross-thread state() inside listener must not deadlock", t.isAlive)
              listenerChecked.countDown()
            }
            if (st == ModelState.Ready) doneReentry.countDown()
          }
          assertTrue(doneReentry.await(10, TimeUnit.SECONDS))
          assertEquals(0L, listenerChecked.count)

          // Delete removes everything cleanly.
          models.delete("m-mirror")
          assertEquals(ModelState.Missing, models.state("m-mirror"))
          assertNull(models.folder("m-mirror"))
          assertFalse(nowV2.exists())

          // Wi-Fi only by default: metered network enters Waiting without making any HTTP request.
          host.unmeteredValue = false
          val wifiEvents = CopyOnWriteArrayList<ModelState>()
          val wifiReady = CountDownLatch(1)
          val reqsBeforeWifi = server.requests.size
          models.download("m-wifi", mobileData = false) { st ->
            wifiEvents += st
            if (st == ModelState.Ready) wifiReady.countDown()
          }
          assertEquals(ModelState.Waiting, models.state("m-wifi"))
          assertTrue(wifiEvents.contains(ModelState.Waiting))
          assertEquals("must not download on metered network when mobileData=false", reqsBeforeWifi, server.requests.size)

          // When Wi-Fi returns, Waiting download starts and finishes automatically!
          host.simulateWifiConnected()
          assertTrue("expected Waiting download to finish on Wi-Fi", wifiReady.await(10, TimeUnit.SECONDS))
          assertEquals(ModelState.Ready, models.state("m-wifi"))
          assertNotNull(models.folder("m-wifi"))

          // Delete and re-download with mobileData = true on metered network -> starts immediately!
          models.delete("m-wifi")
          host.unmeteredValue = false
          val (mobState, _) = awaitTerminal(models, "m-wifi", mobileData = true)
          assertEquals(ModelState.Ready, mobState)
          host.unmeteredValue = true

          // Pause mid-download keeps .part, then resumes cleanly via Range header.
          val clientWroteBytes = CountDownLatch(1)
          models.download("m-pause") { st ->
            if (st is ModelState.Downloading && st.bytesDownloaded > 0L) {
              clientWroteBytes.countDown()
            }
          }
          assertTrue("waiting for client to write first bytes before pause", clientWroteBytes.await(5, TimeUnit.SECONDS))
          models.pause("m-pause")
          holdStream.countDown()
          assertEquals(ModelState.Missing, models.state("m-pause"))
          assertNull(models.folder("m-pause"))

          val (resumedState, _) = awaitTerminal(models, "m-pause")
          assertEquals(ModelState.Ready, resumedState)
          val pauseReqs = server.requests.filter { it.path == "/pausable" }
          assertTrue("resumed download must send Range header, got $pauseReqs", pauseReqs.any { it.headers["range"]?.startsWith("bytes=") == true })
          assertArrayEquals(bigBytes, File(models.folder("m-pause")!!, "weights.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun wifiDropBetweenFilesWaitsWithoutRequestingSecondFileAndResumes() {
    val root = Files.createTempDirectory("siren-dl-wifi-files-").toFile()
    LocalModelServer().use { server ->
      try {
        val file1 = ByteArray(16_384) { (it * 11 + 3).toByte() }
        val file2 = ByteArray(24_576) { (it * 17 + 7).toByte() }
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)

        server.route("/two/file1") { _, _ ->
          ScriptedResponse.ServeBytes(
            bytes = file1,
            onAfterSend = { host.unmeteredValue = false },
          )
        }
        server.routeBytes("/two/file2", file2)

        val entry = makeEntry(
          id = "m-two-files",
          files = listOf(
            CatalogFile("f1", "file1.bin", listOf(server.urlFor("/two/file1")), file1.size.toLong(), LocalTestDownloadHost.sha256Hex(file1), "MIT"),
            CatalogFile("f2", "file2.bin", listOf(server.urlFor("/two/file2")), file2.size.toLong(), LocalTestDownloadHost.sha256Hex(file2), "MIT"),
          ),
        )

        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          val waitingLatch = CountDownLatch(1)
          val readyLatch = CountDownLatch(1)
          val events = CopyOnWriteArrayList<ModelState>()
          models.download("m-two-files", mobileData = false) { st ->
            events += st
            if (st == ModelState.Waiting) waitingLatch.countDown()
            if (st == ModelState.Ready) readyLatch.countDown()
          }

          val waited = waitingLatch.await(5, TimeUnit.SECONDS)
          assertTrue("expected Waiting when Wi-Fi drops after first file; events=$events", waited)
          assertEquals(ModelState.Waiting, models.state("m-two-files"))
          assertEquals("must not request second file over mobile data", 0, server.requests.count { it.path == "/two/file2" })
          assertNull(models.folder("m-two-files"))

          // Wi-Fi returns: same listener observes Ready, file1 is kept (not re-fetched), file2 completes.
          host.simulateWifiConnected()
          val finished = readyLatch.await(10, TimeUnit.SECONDS)
          assertTrue("expected download to finish after Wi-Fi returns; events=$events", finished)
          assertEquals(ModelState.Ready, models.state("m-two-files"))
          assertEquals("already verified first file must not be re-downloaded", 1, server.requests.count { it.path == "/two/file1" })
          assertEquals(1, server.requests.count { it.path == "/two/file2" })
          val folder = models.folder("m-two-files")
          assertNotNull(folder)
          assertArrayEquals(file1, File(folder!!, "file1.bin").readBytes())
          assertArrayEquals(file2, File(folder, "file2.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun wifiDropAfterFirstAddressCutWaitsWithoutTryingSecondAddressAndResumes() {
    val root = Files.createTempDirectory("siren-dl-wifi-addr-").toFile()
    LocalModelServer().use { server ->
      try {
        val payload = ByteArray(96_000) { (it * 23 + 9).toByte() }
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)

        server.route("/addr/primary") { attempt, _ ->
          if (attempt == 1) {
            ScriptedResponse.ServeBytes(
              bytes = payload,
              cutAfterBytes = 24_576,
              onAfterSend = { host.unmeteredValue = false },
            )
          } else {
            ScriptedResponse.ServeBytes(payload)
          }
        }
        server.routeBytes("/addr/secondary", payload)

        val entry = makeEntry(
          id = "m-two-addrs",
          files = listOf(
            CatalogFile(
              role = "weights",
              path = "weights.bin",
              urls = listOf(server.urlFor("/addr/primary"), server.urlFor("/addr/secondary")),
              size = payload.size.toLong(),
              sha256 = LocalTestDownloadHost.sha256Hex(payload),
              license = "MIT",
            ),
          ),
        )

        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          val waitingLatch = CountDownLatch(1)
          val readyLatch = CountDownLatch(1)
          val events = CopyOnWriteArrayList<ModelState>()
          models.download("m-two-addrs", mobileData = false) { st ->
            events += st
            if (st == ModelState.Waiting) waitingLatch.countDown()
            if (st == ModelState.Ready) readyLatch.countDown()
          }

          val waited = waitingLatch.await(5, TimeUnit.SECONDS)
          assertTrue("expected Waiting after first address cut + Wi-Fi drop; events=$events", waited)
          assertEquals(ModelState.Waiting, models.state("m-two-addrs"))
          assertEquals("must not request second address over mobile data", 0, server.requests.count { it.path == "/addr/secondary" })
          assertNull(models.folder("m-two-addrs"))

          // Wi-Fi returns: resumes kept partial bytes via Range and installs cleanly.
          host.simulateWifiConnected()
          val finished = readyLatch.await(10, TimeUnit.SECONDS)
          assertTrue("expected download to finish after Wi-Fi returns; events=$events", finished)
          assertEquals(ModelState.Ready, models.state("m-two-addrs"))
          val primaryReqs = server.requests.filter { it.path == "/addr/primary" }
          assertTrue(
            "expected kept bytes to resume via Range header, got $primaryReqs",
            primaryReqs.any { it.headers["range"] == "bytes=24576-" },
          )
          assertArrayEquals(payload, File(models.folder("m-two-addrs")!!, "weights.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun unknownOrAbsentNetworkAtStartWaitsAndResumesWhenWifiReturns() {
    val root = Files.createTempDirectory("siren-dl-wifi-null-").toFile()
    LocalModelServer().use { server ->
      try {
        val payload = ByteArray(16_384) { (it * 5 + 2).toByte() }
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = null)
        server.routeBytes("/null/file", payload)

        val entry = makeEntry(
          id = "m-null-net",
          files = listOf(
            CatalogFile("f", "file.bin", listOf(server.urlFor("/null/file")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )

        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          val waitingLatch = CountDownLatch(1)
          val readyLatch = CountDownLatch(1)
          val events = CopyOnWriteArrayList<ModelState>()
          models.download("m-null-net", mobileData = false) { st ->
            events += st
            if (st == ModelState.Waiting) waitingLatch.countDown()
            if (st == ModelState.Ready) readyLatch.countDown()
          }

          val waited = waitingLatch.await(5, TimeUnit.SECONDS)
          assertTrue("expected Waiting when network is unknown/absent; events=$events", waited)
          assertEquals(ModelState.Waiting, models.state("m-null-net"))
          assertEquals("must not make any request when network is unknown/absent", 0, server.requests.count { it.path == "/null/file" })

          host.simulateWifiConnected()
          val finished = readyLatch.await(10, TimeUnit.SECONDS)
          assertTrue("expected download to finish after Wi-Fi returns; events=$events", finished)
          assertEquals(ModelState.Ready, models.state("m-null-net"))
          assertArrayEquals(payload, File(models.folder("m-null-net")!!, "file.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun mobileDataTrueCarriesOnWhenWifiDropsBetweenFilesOrAddresses() {
    val root = Files.createTempDirectory("siren-dl-mob-carry-").toFile()
    LocalModelServer().use { server ->
      try {
        val file1 = ByteArray(16_384) { (it * 3 + 1).toByte() }
        val file2 = ByteArray(20_480) { (it * 7 + 4).toByte() }
        val payload = ByteArray(64_000) { (it * 13 + 5).toByte() }
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)

        server.route("/mob-two/file1") { _, _ ->
          ScriptedResponse.ServeBytes(file1, onAfterSend = { host.unmeteredValue = false })
        }
        server.routeBytes("/mob-two/file2", file2)

        server.route("/mob-addr/primary") { _, _ ->
          ScriptedResponse.ServeBytes(payload, cutAfterBytes = 16_384, onAfterSend = { host.unmeteredValue = false })
        }
        server.routeBytes("/mob-addr/secondary", payload)

        val entries = listOf(
          makeEntry(
            id = "m-mob-files",
            files = listOf(
              CatalogFile("f1", "file1.bin", listOf(server.urlFor("/mob-two/file1")), file1.size.toLong(), LocalTestDownloadHost.sha256Hex(file1), "MIT"),
              CatalogFile("f2", "file2.bin", listOf(server.urlFor("/mob-two/file2")), file2.size.toLong(), LocalTestDownloadHost.sha256Hex(file2), "MIT"),
            ),
          ),
          makeEntry(
            id = "m-mob-addrs",
            files = listOf(
              CatalogFile(
                role = "weights",
                path = "weights.bin",
                urls = listOf(server.urlFor("/mob-addr/primary"), server.urlFor("/mob-addr/secondary")),
                size = payload.size.toLong(),
                sha256 = LocalTestDownloadHost.sha256Hex(payload),
                license = "MIT",
              ),
            ),
          ),
        )

        SirenModels(host, entries, supportsFamily = { true }).use { models ->
          val (st1, ev1) = awaitTerminal(models, "m-mob-files", mobileData = true)
          assertEquals(ModelState.Ready, st1)
          assertFalse("mobileData=true must not wait when Wi-Fi drops between files", ev1.contains(ModelState.Waiting))
          assertArrayEquals(file2, File(models.folder("m-mob-files")!!, "file2.bin").readBytes())

          host.unmeteredValue = true
          val (st2, ev2) = awaitTerminal(models, "m-mob-addrs", mobileData = true)
          assertEquals(ModelState.Ready, st2)
          assertFalse("mobileData=true must not wait when Wi-Fi drops between addresses", ev2.contains(ModelState.Waiting))
          assertArrayEquals(payload, File(models.folder("m-mob-addrs")!!, "weights.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun activeTransferStopsImmediatelyWhenDefaultNetworkBecomesMetered() {
    val root = Files.createTempDirectory("siren-dl-mid-metered-").toFile()
    LocalModelServer().use { server ->
      try {
        val payload = ByteArray(128_000) { (it * 29 + 7).toByte() }
        val holdStream = CountDownLatch(1)
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)

        server.route("/mid/weights") { attempt, _ ->
          if (attempt == 1) {
            ScriptedResponse.ServeBytes(bytes = payload, pauseLatch = holdStream)
          } else {
            ScriptedResponse.ServeBytes(bytes = payload)
          }
        }

        val entry = makeEntry(
          id = "m-mid-metered",
          files = listOf(
            CatalogFile("w", "weights.bin", listOf(server.urlFor("/mid/weights")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )

        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          val wroteBytes = CountDownLatch(1)
          val waitingLatch = CountDownLatch(1)
          val readyLatch = CountDownLatch(1)
          val events = CopyOnWriteArrayList<ModelState>()
          models.download("m-mid-metered", mobileData = false) { st ->
            events += st
            if (st is ModelState.Downloading && st.bytesDownloaded > 0L) wroteBytes.countDown()
            if (st == ModelState.Waiting) waitingLatch.countDown()
            if (st == ModelState.Ready) readyLatch.countDown()
          }

          assertTrue("expected client to write initial bytes before network becomes metered", wroteBytes.await(5, TimeUnit.SECONDS))

          // Default network becomes metered (e.g., Wi-Fi marked metered or switched to hotspot) while stream is held!
          host.simulateNetworkChanged(false)
          val enteredWaiting = waitingLatch.await(5, TimeUnit.SECONDS)
          assertTrue("active transfer must abort and enter Waiting immediately when network becomes metered; events=$events", enteredWaiting)
          assertEquals(ModelState.Waiting, models.state("m-mid-metered"))
          assertNull(models.folder("m-mid-metered"))
          holdStream.countDown()

          // Wi-Fi becomes unmetered again -> same listener receives Ready, kept bytes resume via Range!
          host.simulateWifiConnected()
          val finished = readyLatch.await(10, TimeUnit.SECONDS)
          assertTrue("expected resumed download to finish when Wi-Fi returns; events=$events", finished)
          assertEquals(ModelState.Ready, models.state("m-mid-metered"))
          val reqs = server.requests.filter { it.path == "/mid/weights" }
          assertTrue("expected Range resume after mid-transfer meter switch, got $reqs", reqs.any { it.headers["range"]?.startsWith("bytes=") == true })
          assertArrayEquals(payload, File(models.folder("m-mid-metered")!!, "weights.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun wifiDropBeforeRedirectHopWaitsWithoutFollowingRedirect() {
    val root = Files.createTempDirectory("siren-dl-wifi-redir-").toFile()
    LocalModelServer().use { server ->
      try {
        val payload = ByteArray(16_384) { (it * 13 + 2).toByte() }
        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = true)
        val redirAttempts = AtomicInteger(0)

        server.route("/redir/start") { _, _ ->
          if (redirAttempts.incrementAndGet() == 1) {
            host.unmeteredValue = false
          }
          ScriptedResponse.Redirect(302, server.urlFor("/redir/target"))
        }
        server.routeBytes("/redir/target", payload)

        val entry = makeEntry(
          id = "m-wifi-redir",
          files = listOf(
            CatalogFile("f", "file.bin", listOf(server.urlFor("/redir/start")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )

        SirenModels(host, listOf(entry), supportsFamily = { true }).use { models ->
          val waitingLatch = CountDownLatch(1)
          val readyLatch = CountDownLatch(1)
          val events = CopyOnWriteArrayList<ModelState>()
          models.download("m-wifi-redir", mobileData = false) { st ->
            events += st
            if (st == ModelState.Waiting) waitingLatch.countDown()
            if (st == ModelState.Ready) readyLatch.countDown()
          }

          val waited = waitingLatch.await(5, TimeUnit.SECONDS)
          assertTrue("expected Waiting before following redirect over mobile data; events=$events", waited)
          assertEquals("must not follow redirect hop over mobile data", 0, server.requests.count { it.path == "/redir/target" })

          host.simulateWifiConnected()
          val finished = readyLatch.await(10, TimeUnit.SECONDS)
          assertTrue("expected redirected download to finish when Wi-Fi returns; events=$events", finished)
          assertEquals(ModelState.Ready, models.state("m-wifi-redir"))
          assertArrayEquals(payload, File(models.folder("m-wifi-redir")!!, "file.bin").readBytes())
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }

  @Test
  fun networkCallbackBeforeWaitingRegistrationIsNotLostAndOfflineMobileDataFailsClearly() {
    val root = Files.createTempDirectory("siren-dl-wifi-race-").toFile()
    LocalModelServer().use { server ->
      try {
        val payload = ByteArray(16_384) { (it * 31 + 1).toByte() }
        server.routeBytes("/race/file", payload)

        val host = LocalTestDownloadHost(root, server.port, unmeteredValue = false)
        // Fire unmetered callback synchronously inside watchNetwork() BEFORE watchNetwork returns!
        host.onWatchRegistered = { cb ->
          host.onWatchRegistered = null
          host.unmeteredValue = true
          cb(true)
        }

        val raceEntry = makeEntry(
          id = "m-race",
          files = listOf(
            CatalogFile("f", "file.bin", listOf(server.urlFor("/race/file")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )
        val raceMissedCbEntry = makeEntry(
          id = "m-race-missed-cb",
          files = listOf(
            CatalogFile("f", "file.bin", listOf(server.urlFor("/race/file")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )
        val offlineEntry = makeEntry(
          id = "m-offline-mob",
          files = listOf(
            CatalogFile("f", "file.bin", listOf(server.urlFor("/race/file")), payload.size.toLong(), LocalTestDownloadHost.sha256Hex(payload), "MIT"),
          ),
        )

        SirenModels(host, listOf(raceEntry, raceMissedCbEntry, offlineEntry), supportsFamily = { true }).use { models ->
          val (raceState, _) = awaitTerminal(models, "m-race", mobileData = false)
          assertEquals("synchronous callback during watchNetwork must not be lost", ModelState.Ready, raceState)
          assertArrayEquals(payload, File(models.folder("m-race")!!, "file.bin").readBytes())

          // Case 2: Wi-Fi turns on in the gap BEFORE watchNetwork finishes registering (no callback delivered).
          host.unmeteredValue = false
          host.onWatchRegistered = { _ ->
            host.onWatchRegistered = null
            host.unmeteredValue = true
          }
          val (missedCbState, _) = awaitTerminal(models, "m-race-missed-cb", mobileData = false)
          assertEquals("Wi-Fi returning before watchNetwork completes must not be lost", ModelState.Ready, missedCbState)
          assertArrayEquals(payload, File(models.folder("m-race-missed-cb")!!, "file.bin").readBytes())

          // Absent network with mobileData = true returns a clear CONNECTION failure.
          host.unmeteredValue = null
          val (offlineState, _) = awaitTerminal(models, "m-offline-mob", mobileData = true)
          assertTrue(
            "expected clear CONNECTION failure when offline with mobileData=true, got $offlineState",
            offlineState is ModelState.Failed && offlineState.error == DownloadError.CONNECTION,
          )
        }
      } finally {
        root.deleteRecursively()
      }
    }
  }
}
