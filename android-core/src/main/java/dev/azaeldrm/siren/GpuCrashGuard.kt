// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import java.io.File
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Guards against native Vulkan GPU driver crashes that terminate the process before fallback can run.
 *
 * Follows SPEC §4.5:
 * - Before GPU setup (while not yet verified in this process), atomically writes a marker file
 *   tagged with the current [appVersionTag] (app version + OS fingerprint).
 * - Removes the marker after the first successful GPU run, or immediately if the load chose a
 *   non-GPU route, failed cleanly, or was cancelled/closed before completing a run.
 * - If the marker is found on the next load for the same [appVersionTag], [Route.AUTO] skips the
 *   GPU until [appVersionTag] changes (app update or OS update).
 * - Storage I/O errors are swallowed so marker failures never break synthesis.
 */
internal class GpuCrashGuard(
  private val markerFile: File,
  appVersionTag: String,
) {
  private val cleanTag: String = sanitizeTag(appVersionTag)
  private var disabled: Boolean? = null
  private var verified: Boolean = false
  private var activeAttempts: Int = 0

  /** True if a prior unfinished GPU marker exists on disk for the current [appVersionTag]. */
  @Synchronized
  fun isDisabled(): Boolean {
    disabled?.let { return it }
    val saved = readMarkerTag()
    val tripped = saved != null && saved == cleanTag
    if (saved != null && saved != cleanTag) {
      // Stale marker from an older app version or OS fingerprint: clear it.
      deleteMarker()
    }
    disabled = tripped
    return tripped
  }

  /**
   * Arms the crash marker before attempting GPU setup. Returns `false` if GPU is disabled for
   * this [appVersionTag]. Refcounts concurrent attempts in-process and performs no disk I/O once
   * [verified] in this process.
   */
  @Synchronized
  fun beforeGpuTry(): Boolean {
    if (isDisabled()) return false
    if (verified) return true
    if (activeAttempts == 0) {
      writeMarkerAtomically(cleanTag)
    }
    activeAttempts++
    return true
  }

  /** Called after the first GPU speech run succeeds in this process; removes the marker. */
  @Synchronized
  fun onGpuSuccess() {
    if (verified) return
    verified = true
    activeAttempts = 0
    disabled = false
    deleteMarker()
  }

  /**
   * Called when an armed load chose a non-GPU route, failed cleanly without crashing, or was
   * cancelled/closed before completing its first GPU run. Only removes the marker once no other
   * in-process GPU attempt remains active.
   */
  @Synchronized
  fun onCleanExitWithoutGpuCrash() {
    if (verified || activeAttempts == 0) return
    activeAttempts--
    if (activeAttempts == 0) {
      deleteMarker()
    }
  }

  private fun readMarkerTag(): String? = runCatching {
    if (!markerFile.isFile) return null
    val lines = markerFile.readLines(Charsets.UTF_8)
    if (lines.size < 2) return null
    val count = lines[0].trim().toIntOrNull() ?: return null
    if (count < 1) return null
    lines[1].trim()
  }.getOrNull()

  private fun writeMarkerAtomically(tag: String) {
    runCatching {
      val parent = markerFile.parentFile ?: return
      if (!parent.exists()) parent.mkdirs()
      val tmp = File(parent, "${markerFile.name}.${System.nanoTime()}.tmp")
      try {
        FileOutputStream(tmp).use { out ->
          out.write("1\n$tag\n".toByteArray(Charsets.UTF_8))
          out.flush()
          runCatching { out.fd.sync() }
        }
        try {
          Files.move(
            tmp.toPath(),
            markerFile.toPath(),
            StandardCopyOption.ATOMIC_MOVE,
            StandardCopyOption.REPLACE_EXISTING,
          )
        } catch (_: AtomicMoveNotSupportedException) {
          Files.move(tmp.toPath(), markerFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
      } finally {
        if (tmp.exists()) runCatching { tmp.delete() }
      }
    }
  }

  private fun deleteMarker() {
    runCatching { if (markerFile.exists()) markerFile.delete() }
  }

  companion object {
    private val registryLock = Any()
    private val registry = HashMap<Pair<String, String>, GpuCrashGuard>()

    private fun sanitizeTag(raw: String): String =
      raw.replace('\n', ' ').replace('\r', ' ').trim()

    /**
     * Returns the process-wide [GpuCrashGuard] shared for `(markerFile, appVersionTag)` so
     * concurrent [Siren.load] calls in the same process coordinate marker refcounting and do not
     * mistake each other's active marker for a prior-process crash.
     */
    fun forFile(markerFile: File, appVersionTag: String): GpuCrashGuard {
      val pathKey = runCatching { markerFile.canonicalPath }.getOrElse { markerFile.absolutePath }
      val key = pathKey to sanitizeTag(appVersionTag)
      return synchronized(registryLock) {
        registry.getOrPut(key) { GpuCrashGuard(markerFile, appVersionTag) }
      }
    }

    /** Clears process-wide cached instances so tests can simulate a fresh process start. */
    internal fun resetRegistryForTests() {
      synchronized(registryLock) {
        registry.clear()
      }
    }
  }
}
