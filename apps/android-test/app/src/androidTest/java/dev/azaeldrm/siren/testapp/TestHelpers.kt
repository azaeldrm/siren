// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.app.Instrumentation
import android.content.Context
import android.os.Bundle
import android.os.ParcelFileDescriptor
import androidx.test.platform.app.InstrumentationRegistry
import dev.azaeldrm.siren.Route
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.security.MessageDigest
import org.json.JSONObject

internal object TestHelpers {
  private const val STATUS_IN_PROGRESS = 2
  private val SAFE_PATH_RE = Regex("^[A-Za-z0-9_./-]+$")
  private val SAFE_TAG_RE = Regex("^[A-Za-z0-9_-]+$")

  fun sanitizeTag(raw: String?, fallback: String): String {
    val trimmed = raw?.trim().orEmpty()
    if (trimmed.isEmpty()) return fallback
    require(SAFE_TAG_RE.matches(trimmed)) { "Unsafe characters in tag: '$trimmed'" }
    return trimmed
  }

  fun args(): Bundle = InstrumentationRegistry.getArguments()

  fun targetContext(): Context = InstrumentationRegistry.getInstrumentation().targetContext

  /**
   * Emits a compact single-line JSON result over [Instrumentation.sendStatus] using
   * [Instrumentation.REPORT_KEY_STREAMRESULT], so `am instrument -w` prints it directly to stdout
   * without touching any shared filesystem directory.
   */
  fun emitResult(name: String, json: JSONObject) {
    emitMarker("SIREN_RESULT:$name", json)
  }

  /** Emits a prefixed single-line JSON status marker via [Instrumentation.sendStatus]. */
  fun emitMarker(prefix: String, json: JSONObject) {
    val compact = json.toString().replace('\n', ' ').replace('\r', ' ')
    val bundle = Bundle().apply {
      putString(Instrumentation.REPORT_KEY_STREAMRESULT, "\n$prefix:$compact\n")
    }
    InstrumentationRegistry.getInstrumentation().sendStatus(STATUS_IN_PROGRESS, bundle)
  }

  /** Runs a shell command via `UiAutomation.executeShellCommand` and returns stdout as UTF-8 text. */
  fun runShellText(command: String): String {
    val pfd = InstrumentationRegistry.getInstrumentation().uiAutomation.executeShellCommand(command)
    ParcelFileDescriptor.AutoCloseInputStream(pfd).use { input ->
      val out = ByteArrayOutputStream()
      val buf = ByteArray(8192)
      while (true) {
        val n = input.read(buf)
        if (n < 0) break
        if (n > 0) out.write(buf, 0, n)
      }
      return out.toString(Charsets.UTF_8.name())
    }
  }

  /** Runs a shell command via `UiAutomation.executeShellCommand` and returns up to [maxBytes]. */
  fun runShellBytes(command: String, maxBytes: Int = Int.MAX_VALUE): ByteArray {
    val pfd = InstrumentationRegistry.getInstrumentation().uiAutomation.executeShellCommand(command)
    ParcelFileDescriptor.AutoCloseInputStream(pfd).use { input ->
      val out = ByteArrayOutputStream()
      val buf = ByteArray(8192)
      var remaining = maxBytes
      while (remaining > 0) {
        val n = input.read(buf, 0, minOf(buf.size, remaining))
        if (n < 0) break
        if (n > 0) {
          out.write(buf, 0, n)
          remaining -= n
        }
      }
      return out.toByteArray()
    }
  }

  fun requireSafePath(path: String) {
    require(SAFE_PATH_RE.matches(path)) { "Unsafe characters in path: '$path'" }
  }

  /** Returns `ls -ldZ <path>` output via UiAutomation for diagnostics on access failure. */
  fun shellLsZ(path: String): String {
    if (!SAFE_PATH_RE.matches(path)) return "<unsafe path>"
    return runCatching { runShellText("ls -ldZ $path").trim() }.getOrElse { "ls failed: ${it.message}" }
  }

  /**
   * Ensures a model directory at [rawPath] is readable by the app.
   *
   * 1. First tries direct read (zero copy) of `siren.json` and 1 byte of its first declared file.
   * 2. If direct read is refused (e.g. SELinux `shell_data_file` restriction), streams every file
   *    into `targetContext.filesDir/staged-models/<dirName>/` via `UiAutomation.executeShellCommand("cat ...")`
   *    with SHA-256 verification, reusing already-verified copies across test invocations.
   *
   * Returns `(readableDir, accessMode)` where `accessMode` is `"direct"` or `"uiautomation_stream"`.
   */
  fun ensureReadableModelDir(rawPath: String): Pair<File, String> {
    val trimmed = rawPath.trim()
    val srcDir = File(trimmed)
    require(srcDir.isAbsolute) { "Model path must be absolute: '$trimmed'" }

    // 1. Try direct zero-copy read of manifest + 1 byte of every declared file.
    val directOk = runCatching {
      val manifestFile = File(srcDir, "siren.json")
      if (!srcDir.isDirectory || !manifestFile.isFile) return@runCatching false
      val manifest = JSONObject(manifestFile.readText(Charsets.UTF_8))
      val filesObj = manifest.getJSONObject("files")
      val keys = filesObj.keys()
      var count = 0
      while (keys.hasNext()) {
        val rel = filesObj.getJSONObject(keys.next()).getString("path")
        val ok = FileInputStream(File(srcDir, rel)).use { it.read() >= 0 }
        if (!ok) return@runCatching false
        count++
      }
      count > 0
    }.getOrDefault(false)
    if (directOk) {
      return srcDir to "direct"
    }

    // 2. Fallback: stream via UiAutomation into app-private filesDir with SHA-256 check.
    require(SAFE_PATH_RE.matches(trimmed)) { "Unsafe characters in model path: '$trimmed'" }
    val manifestBytes = runShellBytes("cat $trimmed/siren.json")
    require(manifestBytes.isNotEmpty()) {
      "UiAutomation failed to read $trimmed/siren.json (ls -ldZ: ${shellLsZ(trimmed)})"
    }
    val manifestText = manifestBytes.toString(Charsets.UTF_8)
    val manifest = JSONObject(manifestText)
    val filesObj = manifest.getJSONObject("files")

    val dstDir = File(File(targetContext().filesDir, "staged-models"), srcDir.name)
    if (!dstDir.exists() && !dstDir.mkdirs() && !dstDir.isDirectory) {
      error("Failed to create staged model dir: ${dstDir.absolutePath}")
    }

    val keys = filesObj.keys()
    while (keys.hasNext()) {
      val role = keys.next()
      val meta = filesObj.getJSONObject(role)
      val relPath = meta.getString("path")
      val expectedSize = meta.getLong("size")
      val expectedSha = meta.getString("sha256").lowercase()
      val srcFilePath = "$trimmed/$relPath"
      require(SAFE_PATH_RE.matches(srcFilePath)) { "Unsafe characters in file path: '$srcFilePath'" }
      val dstFile = File(dstDir, relPath)
      if (dstFile.isFile && dstFile.length() == expectedSize && sha256File(dstFile) == expectedSha) {
        continue
      }
      streamShellFileChecked(srcFilePath, dstFile, expectedSize, expectedSha)
    }

    val dstManifest = File(dstDir, "siren.json")
    val tmpManifest = File(dstDir, "siren.json.tmp")
    tmpManifest.writeBytes(manifestBytes)
    if (!tmpManifest.renameTo(dstManifest)) {
      dstManifest.writeBytes(manifestBytes)
      tmpManifest.delete()
    }
    return dstDir to "uiautomation_stream"
  }

  /**
   * Ensures a single file at [rawPath] (e.g. a local Roar GGUF model) is readable by the app.
   * Tries direct read first; falls back to `UiAutomation.executeShellCommand("cat ...")` into
   * `targetContext.filesDir/staged-files/<name>` with SHA-256 verification.
   */
  fun ensureReadableSingleFile(rawPath: String, expectedSha256: String? = null): Pair<File, String> {
    val trimmed = rawPath.trim()
    val srcFile = File(trimmed)
    require(srcFile.isAbsolute) { "File path must be absolute: '$trimmed'" }

    val directOk = runCatching {
      srcFile.isFile && FileInputStream(srcFile).use { it.read() >= 0 }
    }.getOrDefault(false)
    if (directOk) {
      return srcFile to "direct"
    }

    require(SAFE_PATH_RE.matches(trimmed)) { "Unsafe characters in file path: '$trimmed'" }
    val wantSha = expectedSha256?.trim()?.lowercase()?.takeIf { it.length == 64 }
      ?: runShellText("sha256sum $trimmed").trim().split(Regex("\\s+")).firstOrNull()?.lowercase()
      ?: error("Unable to compute SHA-256 for $trimmed (ls -ldZ: ${shellLsZ(trimmed)})")
    require(wantSha.length == 64) { "Invalid SHA-256 '$wantSha' for $trimmed" }

    val dstDir = File(targetContext().filesDir, "staged-files")
    if (!dstDir.exists() && !dstDir.mkdirs() && !dstDir.isDirectory) {
      error("Failed to create staged files dir: ${dstDir.absolutePath}")
    }
    val dstFile = File(dstDir, srcFile.name)
    if (dstFile.isFile && sha256File(dstFile) == wantSha) {
      return dstFile to "uiautomation_stream"
    }
    streamShellFileChecked(trimmed, dstFile, expectedSize = -1L, expectedSha = wantSha)
    return dstFile to "uiautomation_stream"
  }

  private fun streamShellFileChecked(
    srcShellPath: String,
    dstFile: File,
    expectedSize: Long,
    expectedSha: String,
  ) {
    val parent = dstFile.parentFile
    if (parent != null && !parent.exists() && !parent.mkdirs() && !parent.isDirectory) {
      error("Failed to create directory: ${parent.absolutePath}")
    }
    val tmp = File(dstFile.parentFile, "${dstFile.name}.tmp")
    val pfd = InstrumentationRegistry.getInstrumentation().uiAutomation.executeShellCommand("cat $srcShellPath")
    val md = MessageDigest.getInstance("SHA-256")
    var total = 0L
    try {
      ParcelFileDescriptor.AutoCloseInputStream(pfd).use { input ->
        FileOutputStream(tmp).use { output ->
          val buf = ByteArray(65_536)
          while (true) {
            val n = input.read(buf)
            if (n < 0) break
            if (n > 0) {
              md.update(buf, 0, n)
              output.write(buf, 0, n)
              total += n
            }
          }
          output.flush()
        }
      }
      if (expectedSize >= 0L && total != expectedSize) {
        error("Streamed size mismatch for $srcShellPath: got $total, expected $expectedSize")
      }
      val actualSha = hexDigest(md.digest())
      if (actualSha != expectedSha) {
        error("Streamed SHA-256 mismatch for $srcShellPath: got $actualSha, expected $expectedSha")
      }
      if (!tmp.renameTo(dstFile)) {
        if (dstFile.exists()) dstFile.delete()
        check(tmp.renameTo(dstFile)) { "Failed to rename ${tmp.absolutePath} -> ${dstFile.absolutePath}" }
      }
    } catch (t: Throwable) {
      runCatching { tmp.delete() }
      throw t
    }
  }

  fun sha256File(file: File): String? = runCatching {
    val md = MessageDigest.getInstance("SHA-256")
    FileInputStream(file).use { input ->
      val buf = ByteArray(65_536)
      while (true) {
        val n = input.read(buf)
        if (n < 0) break
        if (n > 0) md.update(buf, 0, n)
      }
    }
    hexDigest(md.digest())
  }.getOrNull()

  private fun hexDigest(bytes: ByteArray): String {
    val digits = "0123456789abcdef"
    val out = CharArray(bytes.size * 2)
    for (i in bytes.indices) {
      val v = bytes[i].toInt() and 0xFF
      out[i * 2] = digits[v ushr 4]
      out[i * 2 + 1] = digits[v and 0x0F]
    }
    return String(out)
  }

  fun parseExplicitRoute(raw: String): Route = when (raw.trim().lowercase()) {
    "auto" -> Route.AUTO
    "npu" -> Route.NPU
    "gpu" -> Route.GPU
    "cpu" -> Route.CPU
    else -> throw IllegalArgumentException("Unknown route argument: '$raw'")
  }

  /**
   * Returns true if [index] lies on a valid UTF-16 code-point boundary in [text]
   * (never strictly between a high surrogate and a low surrogate).
   */
  fun isUtf16Boundary(text: String, index: Int): Boolean {
    if (index < 0 || index > text.length) return false
    if (index == 0 || index == text.length) return true
    return !(Character.isHighSurrogate(text[index - 1]) && Character.isLowSurrogate(text[index]))
  }

  fun concatPcm(chunks: List<ShortArray>): ShortArray {
    var total = 0
    for (c in chunks) total += c.size
    val out = ShortArray(total)
    var pos = 0
    for (c in chunks) {
      c.copyInto(out, destinationOffset = pos)
      pos += c.size
    }
    return out
  }

  /** Computes RMS over a list of chunks without allocating a concatenated copy. */
  fun computeRms(chunks: List<ShortArray>): Double {
    var count = 0L
    var sumSq = 0.0
    for (c in chunks) {
      for (s in c) {
        val v = s / 32768.0
        sumSq += v * v
      }
      count += c.size
    }
    if (count == 0L) return 0.0
    return kotlin.math.sqrt(sumSq / count.toDouble())
  }
}
