// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import android.content.res.AssetManager
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicLong

internal const val DSP_ASSET_DIR = "siren/dsp"
internal const val DSP_SKEL_NAME = "libsiren-htp-v75.so"
internal const val DSP_SKEL_ASSET = "$DSP_ASSET_DIR/$DSP_SKEL_NAME"
internal const val DSP_HASH_ASSET = "$DSP_ASSET_DIR/$DSP_SKEL_NAME.sha256"

/** Where the packaged Hexagon DSP library and its build-time SHA-256 live (e.g. Android AssetManager). */
internal interface DspAssetSource {
  /** Cheap check that `assets/siren/dsp/libsiren-htp-v75.so` is packaged, without opening or copying it. */
  fun hasSkel(): Boolean

  /** 64-char hex SHA-256 recorded at build time, or `null` when the asset is absent. */
  fun expectedSha256(): String?

  /** Opens a fresh stream for `assets/siren/dsp/libsiren-htp-v75.so`, or `null` when absent. */
  fun openSkel(): InputStream?
}

/** Result of [DspAssets.ensureExtracted]. */
internal sealed class DspExtractResult {
  data class Ready(
    val dir: File,
    val file: File,
    val sha256: String,
    val extracted: Boolean,
  ) : DspExtractResult()

  data object NotPackaged : DspExtractResult()

  data class Failed(val reason: String) : DspExtractResult()
}

/** [DspAssetSource] backed by Android's [AssetManager]. */
internal class AndroidDspAssetSource(private val assets: AssetManager) : DspAssetSource {
  override fun hasSkel(): Boolean = runCatching {
    assets.list(DSP_ASSET_DIR)?.contains(DSP_SKEL_NAME) == true
  }.getOrDefault(false)

  override fun expectedSha256(): String? = runCatching {
    assets.open(DSP_HASH_ASSET).use { it.readBytes().toString(Charsets.UTF_8) }
  }.getOrNull()

  override fun openSkel(): InputStream? = runCatching {
    assets.open(DSP_SKEL_ASSET)
  }.getOrNull()
}

/**
 * Safely unpacks `assets/siren/dsp/libsiren-htp-v75.so` into app private storage (`<filesDir>/siren-dsp/`):
 * - Writes to a temporary file, flushes and `fsync`s, checks SHA-256 against the build-time digest,
 *   then atomically renames into place.
 * - Replaces the extracted file whenever [appVersionTag] or the expected/on-disk SHA-256 changes.
 * - Cleans leftover `.tmp` files from interrupted copies and never overwrites a good file with
 *   partial or corrupt bytes.
 * - Serializes concurrent callers in-process on [lock] and across processes via an advisory file lock.
 */
internal object DspAssets {
  private const val STAMP_NAME = ".siren-dsp-stamp"
  private const val LOCK_NAME = ".siren-dsp.lock"
  private val lock = Any()
  private val tmpSeq = AtomicLong(0L)

  fun hasPackagedSkel(source: DspAssetSource): Boolean =
    runCatching { source.hasSkel() }.getOrDefault(false)

  fun ensureExtracted(
    targetDir: File,
    appVersionTag: String,
    source: DspAssetSource,
  ): DspExtractResult = synchronized(lock) {
    val hasSkel = runCatching { source.hasSkel() }.getOrDefault(false)
    val rawHash = runCatching { source.expectedSha256() }.getOrNull()
    if (!hasSkel && rawHash == null) {
      return@synchronized DspExtractResult.NotPackaged
    }
    if (!hasSkel) {
      return@synchronized DspExtractResult.Failed("DSP checksum present without $DSP_SKEL_NAME asset")
    }
    val expected = parseSha256(rawHash)
      ?: return@synchronized DspExtractResult.Failed("missing or malformed SHA-256 for $DSP_SKEL_NAME")

    if (!targetDir.exists() && !targetDir.mkdirs() && !targetDir.isDirectory) {
      return@synchronized DspExtractResult.Failed("failed to create DSP directory ${targetDir.path}")
    }

    withCrossProcessLock(File(targetDir, LOCK_NAME)) {
      ensureExtractedLocked(targetDir, appVersionTag, expected, source)
    }
  }

  private fun <T> withCrossProcessLock(lockFile: File, block: () -> T): T {
    val raf = runCatching { RandomAccessFile(lockFile, "rw") }.getOrNull() ?: return block()
    return raf.use { f ->
      val fileLock = runCatching { f.channel.lock() }.getOrNull()
      try {
        block()
      } finally {
        runCatching { fileLock?.release() }
      }
    }
  }

  private fun ensureExtractedLocked(
    targetDir: File,
    appVersionTag: String,
    expected: String,
    source: DspAssetSource,
  ): DspExtractResult {
    // Remove leftover temporary copies from any earlier interrupted extraction.
    cleanupTempFiles(targetDir)

    val dest = File(targetDir, DSP_SKEL_NAME)
    val stamp = File(targetDir, STAMP_NAME)
    val cleanVersion = appVersionTag.replace('\n', ' ').replace('\r', ' ').trim()
    val expectedStamp = "$expected:$cleanVersion"

    if (dest.isFile && stamp.isFile) {
      val currentStamp = runCatching { stamp.readText(Charsets.UTF_8).trim() }.getOrNull()
      if (currentStamp == expectedStamp && sha256File(dest) == expected) {
        return DspExtractResult.Ready(
          dir = targetDir,
          file = dest,
          sha256 = expected,
          extracted = false,
        )
      }
    }

    val input = runCatching { source.openSkel() }.getOrNull()
      ?: return DspExtractResult.Failed("failed to open $DSP_SKEL_ASSET")

    val tmp = File(targetDir, "$DSP_SKEL_NAME.${System.nanoTime()}.${tmpSeq.incrementAndGet()}.tmp")
    val actualHash = try {
      input.use { src ->
        val md = MessageDigest.getInstance("SHA-256")
        FileOutputStream(tmp).use { out ->
          val buf = ByteArray(65536)
          while (true) {
            val n = src.read(buf)
            if (n < 0) break
            if (n > 0) {
              md.update(buf, 0, n)
              out.write(buf, 0, n)
            }
          }
          out.flush()
          runCatching { out.fd.sync() }
        }
        hexDigest(md.digest())
      }
    } catch (t: Throwable) {
      runCatching { tmp.delete() }
      return DspExtractResult.Failed("interrupted DSP copy: ${t.message ?: t.javaClass.simpleName}")
    }

    if (actualHash != expected) {
      runCatching { tmp.delete() }
      return DspExtractResult.Failed("SHA-256 mismatch for $DSP_SKEL_NAME")
    }

    // Restrict permissions to owner-only read/write before moving into place.
    runCatching {
      tmp.setReadable(false, false)
      tmp.setReadable(true, true)
      tmp.setWritable(false, false)
      tmp.setWritable(true, true)
    }
    if (!atomicReplace(tmp, dest)) {
      runCatching { tmp.delete() }
      return DspExtractResult.Failed("failed to move $DSP_SKEL_NAME into place")
    }

    val stampTmp = File(targetDir, "$STAMP_NAME.${System.nanoTime()}.${tmpSeq.incrementAndGet()}.tmp")
    val stampOk = try {
      FileOutputStream(stampTmp).use { out ->
        out.write(expectedStamp.toByteArray(Charsets.UTF_8))
        out.flush()
        runCatching { out.fd.sync() }
      }
      atomicReplace(stampTmp, stamp)
    } catch (_: Throwable) {
      false
    } finally {
      if (stampTmp.exists()) runCatching { stampTmp.delete() }
    }
    if (!stampOk) {
      return DspExtractResult.Failed("failed to write DSP stamp")
    }

    return DspExtractResult.Ready(
      dir = targetDir,
      file = dest,
      sha256 = expected,
      extracted = true,
    )
  }

  internal fun sha256File(file: File): String? = runCatching {
    val md = MessageDigest.getInstance("SHA-256")
    FileInputStream(file).use { input ->
      val buf = ByteArray(65536)
      while (true) {
        val n = input.read(buf)
        if (n < 0) break
        if (n > 0) md.update(buf, 0, n)
      }
    }
    hexDigest(md.digest())
  }.getOrNull()

  internal fun hexDigest(bytes: ByteArray): String {
    val hex = CharArray(bytes.size * 2)
    val digits = "0123456789abcdef"
    for (i in bytes.indices) {
      val v = bytes[i].toInt() and 0xFF
      hex[i * 2] = digits[v ushr 4]
      hex[i * 2 + 1] = digits[v and 0x0F]
    }
    return String(hex)
  }

  private fun parseSha256(raw: String?): String? {
    val token = raw?.trim()?.split(Regex("\\s+"))?.firstOrNull()?.lowercase() ?: return null
    return if (token.length == 64 && token.all { it in '0'..'9' || it in 'a'..'f' }) token else null
  }

  private fun cleanupTempFiles(dir: File) {
    dir.listFiles { _, name -> name.endsWith(".tmp") }?.forEach { runCatching { it.delete() } }
  }

  private fun atomicReplace(from: File, to: File): Boolean = try {
    Files.move(
      from.toPath(),
      to.toPath(),
      StandardCopyOption.REPLACE_EXISTING,
      StandardCopyOption.ATOMIC_MOVE,
    )
    true
  } catch (_: AtomicMoveNotSupportedException) {
    runCatching {
      Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING)
      true
    }.getOrDefault(false)
  } catch (_: Throwable) {
    false
  }
}
