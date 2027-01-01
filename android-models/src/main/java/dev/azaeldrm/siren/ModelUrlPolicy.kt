// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import java.net.URL

/** Parsed HTTP `Content-Range: bytes <start>-<end>/<total>` covering through the end of the file. */
internal data class ContentRange(val start: Long, val end: Long, val total: Long)

/**
 * Pure URL, hash, licence, path, and catalog entry validation rules shared across catalog loading,
 * [SirenModels.add], and HTTP redirect checks.
 *
 * Production builds enforce HTTPS on the default port with no exceptions.
 */
internal object ModelUrlPolicy {
  private val idRegex = Regex("^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
  private val sha256Regex = Regex("^[0-9a-fA-F]{64}$")
  private val hex40Regex = Regex("^[0-9a-f]{40}$", RegexOption.IGNORE_CASE)
  private val contentRangeRegex = Regex("^bytes (\\d+)-(\\d+)/(\\d+)$")
  private val floatingRefs = setOf("main", "master", "head")
  private val allowedLicenses = setOf(
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "CC-BY-4.0",
    "CC0-1.0",
  )
  private val bannedFileName = "tag" + "ger.json"

  private fun normalizeHost(rawHost: String): String = rawHost.trimEnd('.').lowercase()

  private fun isLoopbackHost(host: String): Boolean =
    host == "localhost" ||
      host.endsWith(".localhost") ||
      host == "::1" ||
      host == "[::1]" ||
      host == "0.0.0.0" ||
      host.startsWith("127.")

  /** HTTPS on the default port, with a non-empty non-loopback host and no embedded credentials. */
  fun isSafeHttps(url: URL): Boolean {
    if (!url.protocol.equals("https", ignoreCase = false)) return false
    val host = normalizeHost(url.host)
    if (host.isEmpty() || isLoopbackHost(host)) return false
    if (url.userInfo != null) return false
    if (url.port !in listOf(-1, 443)) return false
    return true
  }

  /** True iff [raw] is a valid, pinned HTTPS URL (no HTTP, no loopback, no credentials, no floating ref). */
  fun isPinnedHttpsUrl(raw: String): Boolean {
    if (raw.isBlank() || raw.any { it.isWhitespace() }) return false
    val parsed = try {
      URL(raw)
    } catch (_: Exception) {
      return false
    }
    if (!isSafeHttps(parsed)) return false
    val path = parsed.path ?: ""
    val segments = path.split('/').filter { it.isNotEmpty() }
    if (segments.isEmpty()) return false
    if (segments.any { it == "." || it == ".." }) return false

    // Reject floating refs in standard archive/resolve/raw/blob/media path positions.
    for (i in 0 until segments.size - 1) {
      val kind = segments[i].lowercase()
      if (kind in setOf("resolve", "blob", "raw", "archive", "media")) {
        if (segments[i + 1].lowercase() in floatingRefs) return false
      }
    }

    val host = normalizeHost(parsed.host)
    if (host == "huggingface.co" || host.endsWith(".huggingface.co")) {
      // Must be /<org>/<repo>/(resolve|raw)/<40-hex-sha>/<file...>
      val idx = segments.indexOfFirst { it.equals("resolve", ignoreCase = true) || it.equals("raw", ignoreCase = true) }
      if (idx < 0 || idx + 2 >= segments.size) return false
      if (!hex40Regex.matches(segments[idx + 1])) return false
    }
    if (host == "media.githubusercontent.com") {
      // Must be /media/<org>/<repo>/<40-hex-sha>/<file...>
      if (segments.size < 5 || !segments[0].equals("media", ignoreCase = true)) return false
      if (!hex40Regex.matches(segments[3])) return false
    }
    if (host == "raw.githubusercontent.com") {
      // Must be /<org>/<repo>/<40-hex-sha>/<file...>
      if (segments.size < 4 || !hex40Regex.matches(segments[2])) return false
    }
    return true
  }

  /** Parses `Content-Range: bytes <start>-<end>/<total>` when `end == total - 1`. */
  fun parseContentRange(header: String?): ContentRange? {
    val m = header?.trim()?.let { contentRangeRegex.matchEntire(it) } ?: return null
    val start = m.groupValues[1].toLongOrNull() ?: return null
    val end = m.groupValues[2].toLongOrNull() ?: return null
    val total = m.groupValues[3].toLongOrNull() ?: return null
    if (start < 0L || end < start || total != end + 1L) return null
    return ContentRange(start, end, total)
  }

  /** Whether a `206 Partial Content` header continues cleanly from [from] to [expectedSize]. */
  fun resumes(contentRange: String?, from: Long, expectedSize: Long): Boolean {
    val parsed = parseContentRange(contentRange) ?: return false
    return parsed.start == from && parsed.total == expectedSize
  }

  /**
   * Wi-Fi-first downloads only proceed on a known unmetered network unless [mobileData] was
   * explicitly requested. Both metered (`false`) and unknown/absent (`null`) networks wait.
   */
  fun waitsForWifi(mobileData: Boolean, unmetered: Boolean?): Boolean =
    !mobileData && unmetered != true

  fun isValidSha256(value: String): Boolean = sha256Regex.matches(value)

  fun isSafeRelativePath(path: String): Boolean {
    if (path.isEmpty() || path.startsWith("/") || path.startsWith("\\") || '\u0000' in path || '\\' in path) {
      return false
    }
    val segments = path.split('/')
    if (segments.any { it.isEmpty() || it == "." || it == ".." }) return false
    val leaf = segments.last().lowercase()
    if (leaf == bannedFileName || leaf == "siren.json" || leaf == "siren.json.tmp" || leaf.endsWith(".part")) {
      return false
    }
    return true
  }

  fun isPermissibleLicense(license: String): Boolean = license.trim() in allowedLicenses

  fun hexDigest(digest: ByteArray): String {
    val hex = CharArray(digest.size * 2)
    val digits = "0123456789abcdef"
    for (i in digest.indices) {
      val b = digest[i].toInt() and 0xFF
      hex[i * 2] = digits[b ushr 4]
      hex[i * 2 + 1] = digits[b and 0x0F]
    }
    return String(hex)
  }

  /**
   * Parses and validates a custom model JSON entry passed to [SirenModels.add], enforcing the same
   * rules as `models/catalog.json` (ID format, uniqueness, compiled-in family, permissible licence,
   * safe relative paths, positive sizes, 64-hex SHA-256, and pinned HTTPS URLs).
   */
  fun parseAndValidateCustomEntry(
    entryJson: String,
    existingIds: Set<String>,
    supportsFamily: (String) -> Boolean,
    urlCheck: (String) -> Boolean,
  ): CatalogEntry {
    val obj = MiniJson.parseObject(entryJson)

    val formatVal = obj["format"]
    if (formatVal != null) {
      val fmt = (formatVal as? Long)
        ?: throw IllegalArgumentException("model 'format' must be integer 1")
      if (fmt != 1L) throw IllegalArgumentException("unsupported model format: $fmt")
    }

    val id = requireNonBlankString(obj, "id")
    if (!idRegex.matches(id)) {
      throw IllegalArgumentException("invalid model id '$id'")
    }
    if (id in existingIds) {
      throw IllegalArgumentException("duplicate model id '$id'")
    }

    val family = requireNonBlankString(obj, "family")
    if (!supportsFamily(family)) {
      throw IllegalArgumentException("unsupported or uncompiled model family '$family'")
    }

    val name = requireNonBlankString(obj, "name")
    val license = requireNonBlankString(obj, "license")
    if (!isPermissibleLicense(license)) {
      throw IllegalArgumentException("forbidden model license '$license'")
    }

    val published = when (val p = obj["published"]) {
      null -> true
      is Boolean -> p
      else -> throw IllegalArgumentException("'published' must be a boolean")
    }
    if (!published) {
      throw IllegalArgumentException("custom model '$id' must have published=true")
    }

    val languages = when (val rawLangs = obj["languages"]) {
      null -> listOf("en-US")
      is List<*> -> {
        val parsed = rawLangs.map { item ->
          (item as? String)?.takeIf { it.isNotBlank() }
            ?: throw IllegalArgumentException("'languages' entries must be non-empty strings")
        }
        if (parsed.isEmpty()) throw IllegalArgumentException("'languages' must not be empty")
        parsed
      }
      else -> throw IllegalArgumentException("'languages' must be a list of strings")
    }

    val defaultVoice = requireNonBlankString(obj, "default_voice")

    @Suppress("UNCHECKED_CAST")
    val filesMap = obj["files"] as? Map<String, Any?>
      ?: throw IllegalArgumentException("model '$id' missing 'files' object")
    if (filesMap.isEmpty()) {
      throw IllegalArgumentException("model '$id' 'files' object must not be empty")
    }

    val parsedFiles = ArrayList<CatalogFile>(filesMap.size)
    val seenPaths = HashSet<String>()
    var totalBytes = 0L
    for ((role, rawMeta) in filesMap) {
      if (role.isBlank()) throw IllegalArgumentException("file role must not be blank")
      @Suppress("UNCHECKED_CAST")
      val meta = rawMeta as? Map<String, Any?>
        ?: throw IllegalArgumentException("file '$role' must be an object")

      val relPath = requireNonBlankString(meta, "path")
      if (!isSafeRelativePath(relPath)) {
        throw IllegalArgumentException("file '$role' has unsafe path '$relPath'")
      }
      if (!seenPaths.add(relPath)) {
        throw IllegalArgumentException("duplicate file path '$relPath'")
      }
      if (seenPaths.any { other -> other != relPath && (other.startsWith("$relPath/") || relPath.startsWith("$other/")) }) {
        throw IllegalArgumentException("file path '$relPath' overlaps another file's directory prefix")
      }

      val size = (meta["size"] as? Long)?.takeIf { it > 0L }
        ?: throw IllegalArgumentException("file '$role' requires positive integer 'size'")

      val sha = requireNonBlankString(meta, "sha256")
      if (!sha256Regex.matches(sha)) {
        throw IllegalArgumentException("file '$role' requires 64-character hex 'sha256'")
      }

      val fileLicense = when (val rawLic = meta["license"]) {
        null -> license
        is String -> rawLic.takeIf { it.isNotBlank() }
          ?: throw IllegalArgumentException("file '$role' has blank 'license'")
        else -> throw IllegalArgumentException("file '$role' 'license' must be a string")
      }
      if (!isPermissibleLicense(fileLicense)) {
        throw IllegalArgumentException("file '$role' has forbidden license '$fileLicense'")
      }

      val source = when (val rawSrc = meta["source"]) {
        null -> ""
        is String -> rawSrc
        else -> throw IllegalArgumentException("file '$role' 'source' must be a string")
      }

      val urls = collectAndValidateUrls(role, meta, urlCheck)
      if (urls.isEmpty()) {
        throw IllegalArgumentException("file '$role' requires at least one pinned HTTPS URL")
      }

      totalBytes = Math.addExact(totalBytes, size)
      parsedFiles += CatalogFile(
        role = role,
        path = relPath,
        urls = urls,
        size = size,
        sha256 = sha.lowercase(),
        license = fileLicense,
        source = source,
      )
    }

    val fileRoles = parsedFiles.map { it.role }.toSet()
    val parsedVoices = parseVoices(obj["voices"], defaultVoice, languages.first(), fileRoles)

    return CatalogEntry(
      id = id,
      family = family,
      name = name,
      languages = languages,
      license = license,
      defaultVoice = defaultVoice,
      published = true,
      files = parsedFiles,
      voices = parsedVoices,
      totalBytes = totalBytes,
    )
  }

  private fun collectAndValidateUrls(
    role: String,
    meta: Map<String, Any?>,
    urlCheck: (String) -> Boolean,
  ): List<String> {
    val urls = ArrayList<String>()
    when (val primary = meta["url"]) {
      null -> Unit
      is String -> {
        if (!urlCheck(primary)) {
          throw IllegalArgumentException("file '$role' has invalid or non-HTTPS/unpinned URL")
        }
        urls += primary
      }
      else -> throw IllegalArgumentException("file '$role' 'url' must be a string")
    }
    when (val extra = meta["urls"]) {
      null -> Unit
      is List<*> -> {
        for (item in extra) {
          val u = item as? String
            ?: throw IllegalArgumentException("file '$role' 'urls' entries must be strings")
          if (!urlCheck(u)) {
            throw IllegalArgumentException("file '$role' has invalid or non-HTTPS/unpinned URL in 'urls'")
          }
          if (u !in urls) urls += u
        }
      }
      else -> throw IllegalArgumentException("file '$role' 'urls' must be a list of strings")
    }
    return urls
  }

  private fun parseVoices(
    rawVoices: Any?,
    defaultVoice: String,
    defaultLanguage: String,
    fileRoles: Set<String>,
  ): List<CatalogVoice> {
    if (rawVoices == null) {
      return listOf(CatalogVoice(defaultVoice, defaultVoice, defaultLanguage, null))
    }
    val list = rawVoices as? List<*>
      ?: throw IllegalArgumentException("'voices' must be a list")
    if (list.isEmpty()) throw IllegalArgumentException("'voices' must not be empty")
    val out = ArrayList<CatalogVoice>(list.size)
    val seenIds = HashSet<String>()
    for (item in list) {
      @Suppress("UNCHECKED_CAST")
      val vm = item as? Map<String, Any?>
        ?: throw IllegalArgumentException("each entry in 'voices' must be an object")
      val vid = requireNonBlankString(vm, "id")
      if (!seenIds.add(vid)) throw IllegalArgumentException("duplicate voice id '$vid'")
      val vname = (vm["name"] as? String)?.takeIf { it.isNotBlank() } ?: vid
      val vlang = (vm["language"] as? String)?.takeIf { it.isNotBlank() } ?: defaultLanguage
      val vfile = when (val vf = vm["file"]) {
        null -> null
        is String -> {
          if (vf !in fileRoles) {
            throw IllegalArgumentException("voice '$vid' references unknown file role '$vf'")
          }
          vf
        }
        else -> throw IllegalArgumentException("voice '$vid' 'file' must be a string")
      }
      out += CatalogVoice(vid, vname, vlang, vfile)
    }
    if (out.none { it.id == defaultVoice }) {
      throw IllegalArgumentException("default_voice '$defaultVoice' not found in 'voices'")
    }
    return out
  }

  private fun requireNonBlankString(obj: Map<String, Any?>, key: String): String {
    val value = obj[key] as? String
      ?: throw IllegalArgumentException("missing string field '$key'")
    if (value.isBlank()) throw IllegalArgumentException("field '$key' must not be blank")
    return value
  }
}
