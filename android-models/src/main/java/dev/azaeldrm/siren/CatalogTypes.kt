// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.security.MessageDigest

/** High-level error categories for failed model downloads. */
enum class DownloadError {
  /** Network or transport interruption. */
  CONNECTION,
  /** HTTP status, redirect policy, missing/bad response, or unexpected file length. */
  SERVER,
  /** Insufficient free space in app private storage. */
  SPACE,
  /** Downloaded bytes did not match the pinned size or SHA-256 digest. */
  VERIFICATION,
  /** Model is unpublished, has no downloadable addresses, or its family is not in this build. */
  UNSUPPORTED,
}

/** Current download and installation state of one model in [SirenModels]. */
sealed interface ModelState {
  data object Missing : ModelState
  data object Waiting : ModelState
  data class Downloading(
    val bytesDownloaded: Long,
    val totalBytes: Long,
    val percent: Int,
  ) : ModelState
  data object Verifying : ModelState
  data object Ready : ModelState
  data class Failed(val error: DownloadError, val message: String) : ModelState
}

/** One pinned file belonging to a [CatalogEntry]. */
data class CatalogFile(
  val role: String,
  val path: String,
  val urls: List<String>,
  val size: Long,
  val sha256: String,
  val license: String,
  val source: String = "",
)

/** One voice declared by a [CatalogEntry]. */
data class CatalogVoice(
  val id: String,
  val name: String,
  val language: String,
  val file: String? = null,
)

/** One model entry in the built-in catalog or registered via [SirenModels.add]. */
data class CatalogEntry(
  val id: String,
  val family: String,
  val name: String,
  val languages: List<String>,
  val license: String,
  val defaultVoice: String,
  val published: Boolean,
  val files: List<CatalogFile>,
  val voices: List<CatalogVoice>,
  val totalBytes: Long,
) {
  /**
   * Stable 16-hex content revision fingerprint derived from all declared files and voice metadata.
   * Any update to a file hash, size, path, or voice list yields a distinct revision folder so
   * installing an update never disturbs an already-installed version.
   */
  internal fun revisionTag(): String {
    val md = MessageDigest.getInstance("SHA-256")
    fun feed(s: String) {
      md.update(s.toByteArray(Charsets.UTF_8))
      md.update(0.toByte())
    }
    feed(id)
    feed(family)
    feed(name)
    feed(license)
    feed(defaultVoice)
    languages.forEach(::feed)
    files.sortedBy { it.role }.forEach { f ->
      feed(f.role)
      feed(f.path)
      feed(f.size.toString())
      feed(f.sha256.lowercase())
    }
    voices.forEach { v ->
      feed(v.id)
      feed(v.name)
      feed(v.language)
      feed(v.file.orEmpty())
    }
    val digest = md.digest()
    val hex = CharArray(16)
    val digits = "0123456789abcdef"
    for (i in 0 until 8) {
      val b = digest[i].toInt() and 0xFF
      hex[i * 2] = digits[b ushr 4]
      hex[i * 2 + 1] = digits[b and 0x0F]
    }
    return String(hex)
  }

  /** Renders the `siren.json` manifest written into an installed model folder. */
  internal fun toSirenManifestJson(): String {
    val filesObj = LinkedHashMap<String, Any?>()
    for (f in files) {
      filesObj[f.role] = linkedMapOf(
        "path" to f.path,
        "size" to f.size,
        "sha256" to f.sha256.lowercase(),
      )
    }
    val voicesList = voices.map { v ->
      val m = LinkedHashMap<String, Any?>()
      m["id"] = v.id
      m["name"] = v.name
      m["language"] = v.language
      if (v.file != null) m["file"] = v.file
      m
    }
    val root = linkedMapOf<String, Any?>(
      "format" to 1L,
      "id" to id,
      "family" to family,
      "name" to name,
      "languages" to languages,
      "license" to license,
      "default_voice" to defaultVoice,
      "published" to published,
      "files" to filesObj,
      "voices" to voicesList,
    )
    return MiniJson.toJson(root) + "\n"
  }
}
