// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.File
import java.net.URL
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class CatalogAndCustomAddTest {
  private val validSha = "a".repeat(64)
  private val hfHost = "https://hugging" + "face.co"
  private val pinnedUrl =
    "$hfHost/example-org/demo-model/resolve/0123456789abcdef0123456789abcdef01234567/model.gguf"
  private val pinnedMirrorUrl =
    "https://cdn.example.org/models/0123456789abcdef0123456789abcdef01234567/model.gguf"

  private fun productionHost(root: File): DownloadHost = object : DownloadHost {
    override fun rootDir(): File = root
    override fun mobileDataChosen(modelId: String): Boolean = false
    override fun setMobileDataChosen(modelId: String, chosen: Boolean) = Unit
    override fun clearMobileDataChosen(modelId: String) = Unit
    override fun unmetered(): Boolean = true
    override fun watchNetwork(onNetworkChanged: (Boolean?) -> Unit): (() -> Unit)? = null
    override fun openHop(url: URL, from: Long): TransferConnection {
      throw AssertionError("network must not be called in catalog/add validation tests")
    }
  }

  private fun customJson(
    id: String = "custom-model-v1",
    family: String = "fake",
    license: String = "MIT",
    url: String = pinnedUrl,
    extraUrls: String = "",
    path: String = "model.gguf",
    sha: String = validSha,
    size: Long = 1024L,
  ): String = """
    {
      "format": 1,
      "id": "$id",
      "family": "$family",
      "name": "Custom Test Model",
      "languages": ["en-US"],
      "license": "$license",
      "default_voice": "v1",
      "files": {
        "model": {
          "path": "$path",
          "url": "$url",
          $extraUrls
          "size": $size,
          "sha256": "$sha"
        }
      },
      "voices": [
        { "id": "v1", "name": "Voice 1", "language": "en-US" }
      ]
    }
  """.trimIndent()

  /** The generated catalog with its first model marked unpublished. */
  private fun withFirstUnpublished(): List<CatalogEntry> =
    GeneratedCatalog.entries.mapIndexed { i, e -> if (i == 0) e.copy(published = false) else e }

  @Test
  fun productionUrlPolicyStrictlyRefusesHttpAndFloatingRefs() {
    // HTTPS-only with zero exceptions in production, including loopback (even over HTTPS)!
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("http://127.0.0.1:8080/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("http://example.com/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("https://127.0.0.1/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("https://localhost/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("https://[::1]/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("https://user:pass@example.com/model.gguf")))
    assertFalse(ModelUrlPolicy.isSafeHttps(URL("https://example.com:8443/model.gguf")))
    assertTrue(ModelUrlPolicy.isSafeHttps(URL(pinnedUrl)))

    // Reject floating refs, :443/trailing-dot host tricks, /raw/<non-sha>, and /../main/ traversal.
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("http://127.0.0.1:8080/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost/org/repo/resolve/main/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost/org/repo/resolve/master/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost/org/repo/resolve/deadbeef/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost:443/org/repo/resolve/v1.0/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost./org/repo/resolve/dev/model.gguf"))
    assertFalse(ModelUrlPolicy.isPinnedHttpsUrl("$hfHost/org/repo/raw/dev/model.gguf"))
    assertFalse(
      ModelUrlPolicy.isPinnedHttpsUrl(
        "$hfHost/org/repo/resolve/0123456789abcdef0123456789abcdef01234567/../main/model.gguf",
      ),
    )
    assertTrue(ModelUrlPolicy.isPinnedHttpsUrl(pinnedUrl))
    assertTrue(ModelUrlPolicy.isPinnedHttpsUrl(pinnedMirrorUrl))

    // Wi-Fi-only policy: only known unmetered (true) may proceed when mobileData = false.
    assertTrue(ModelUrlPolicy.waitsForWifi(mobileData = false, unmetered = false))
    assertTrue(ModelUrlPolicy.waitsForWifi(mobileData = false, unmetered = null))
    assertFalse(ModelUrlPolicy.waitsForWifi(mobileData = false, unmetered = true))
    assertFalse(ModelUrlPolicy.waitsForWifi(mobileData = true, unmetered = false))
    assertFalse(ModelUrlPolicy.waitsForWifi(mobileData = true, unmetered = null))
    assertFalse(ModelUrlPolicy.waitsForWifi(mobileData = true, unmetered = true))
  }

  @Test
  fun generatedCatalogHidesUnpublishedModelsAndUncompiledFamilies() {
    val root = Files.createTempDirectory("siren-cat-").toFile()
    try {
      // Built-in generated catalog has 3 published downloadable entries.
      assertEquals(3, GeneratedCatalog.entries.size)
      assertTrue(GeneratedCatalog.entries.all { it.published })
      assertTrue(GeneratedCatalog.entries.all { e -> e.files.all { it.urls.isNotEmpty() } })

      // The same catalog with its first model marked unpublished.
      val entries = withFirstUnpublished()
      val unpublished = entries.filter { !it.published }
      val published = entries.filter { it.published }
      assertEquals(1, unpublished.size)
      assertEquals(2, published.size)

      // With all families compiled in: only published models appear in catalog!
      SirenModels(productionHost(root), entries, supportsFamily = { true }).use { models ->
        assertEquals(published.map { it.id }, models.catalog.map { it.id })
        assertFalse(models.catalog.any { !it.published })
        // Attempting to download an unpublished model fails with IllegalArgumentException.
        try {
          models.download(unpublished.first().id) { _ -> }
          fail("expected unpublished model download to be refused")
        } catch (_: IllegalArgumentException) {
          // expected
        }
      }

      // Leaving out one family hides its models cleanly.
      val allowedFamily = published.first().family
      val expectedAllowedCount = published.count { it.family == allowedFamily }
      SirenModels(productionHost(root), entries, supportsFamily = { it == allowedFamily }).use { models ->
        assertTrue(models.catalog.isNotEmpty())
        assertTrue(models.catalog.all { it.family == allowedFamily })
        assertEquals(expectedAllowedCount, models.catalog.size)
      }

      // Real native Siren.supportsFamily integration via libsiren.so!
      SirenModels(productionHost(root), entries, supportsFamily = { Siren.supportsFamily(it) }).use { models ->
        assertEquals(published.map { it.id }, models.catalog.map { it.id })
      }
    } finally {
      root.deleteRecursively()
    }
  }

  @Test
  fun addValidatesEntriesAndRejectsHttpDuplicateUnknownFamilyAndBadInputs() {
    val root = Files.createTempDirectory("siren-add-").toFile()
    try {
      SirenModels(
        host = productionHost(root),
        builtInEntries = withFirstUnpublished(),
        supportsFamily = { it == "fake" || Siren.supportsFamily(it) },
      ).use { models ->
        // Valid custom entry with secondary mirror address succeeds.
        val added = models.add(
          customJson(
            id = "app-custom-1",
            extraUrls = """"urls": ["$pinnedMirrorUrl"],""",
          ),
        )
        assertEquals("app-custom-1", added.id)
        assertEquals(listOf(pinnedUrl, pinnedMirrorUrl), added.files.single().urls)
        assertTrue(models.catalog.any { it.id == "app-custom-1" })

        val badCases = listOf(
          "malformed JSON" to "{not json",
          "HTTP address" to customJson(id = "bad-http", url = "http://127.0.0.1:8080/m.gguf"),
          "floating main ref" to customJson(id = "bad-main", url = "$hfHost/o/r/resolve/main/m.gguf"),
          "duplicate custom ID" to customJson(id = "app-custom-1"),
          "duplicate unpublished built-in ID" to customJson(id = withFirstUnpublished().first { !it.published }.id),
          "duplicate published built-in ID" to customJson(id = withFirstUnpublished().first { it.published }.id),
          "unknown family" to customJson(id = "bad-fam", family = "missing-family"),
          "forbidden licence" to customJson(id = "bad-lic", license = "CC-BY-" + "NC-4.0"),
          "underscore non-allowlisted licence" to customJson(id = "bad-lic2", license = "CC_BY_" + "NC_4.0"),
          "All Rights Reserved licence" to customJson(id = "bad-lic3", license = "All Rights Reserved"),
          "short sha256" to customJson(id = "bad-sha", sha = "1234"),
          "path traversal" to customJson(id = "bad-path", path = "../escape.gguf"),
          "reserved siren.json path" to customJson(id = "bad-man", path = "siren.json"),
          "reserved .part path" to customJson(id = "bad-part", path = "weights.bin.part"),
          "banned file name" to customJson(id = "bad-banned", path = "en-us/" + "tag" + "ger.json"),
          "zero size" to customJson(id = "bad-size", size = 0L),
          "duplicate JSON keys" to """{"format":1,"id":"dup-k","id":"dup-k2","family":"fake"}""",
          "signed \\u escape" to """{"id":"bad-\u-001"}""",
          "unpaired high surrogate" to """{"id":"bad-\uD800"}""",
          "overlapping file/dir paths" to """
            {
              "format": 1,
              "id": "bad-overlap",
              "family": "fake",
              "name": "Overlap",
              "license": "MIT",
              "default_voice": "v1",
              "files": {
                "a": {"path": "sub", "url": "$pinnedUrl", "size": 10, "sha256": "$validSha"},
                "b": {"path": "sub/file.bin", "url": "$pinnedUrl", "size": 10, "sha256": "$validSha"}
              }
            }
          """.trimIndent(),
        )

        for ((label, payload) in badCases) {
          try {
            models.add(payload)
            fail("expected add() to reject: $label")
          } catch (_: IllegalArgumentException) {
            // expected
          }
        }
      }
    } finally {
      root.deleteRecursively()
    }
  }
}
