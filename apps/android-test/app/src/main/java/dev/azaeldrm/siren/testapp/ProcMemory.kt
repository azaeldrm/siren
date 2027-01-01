// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.io.File

/** Reads process-local memory counters (`VmHWM`, `VmRSS` in KiB) from `/proc/self/status`. */
object ProcMemory {
  fun readVmHwmAndRssKb(): Pair<Long, Long> = runCatching {
    parseStatusText(File("/proc/self/status").readText(Charsets.UTF_8))
  }.getOrDefault(-1L to -1L)

  internal fun parseStatusText(text: String): Pair<Long, Long> {
    var hwm = -1L
    var rss = -1L
    for (line in text.lineSequence()) {
      when {
        line.startsWith("VmHWM:") -> hwm = parseKbValue(line)
        line.startsWith("VmRSS:") -> rss = parseKbValue(line)
      }
      if (hwm >= 0L && rss >= 0L) break
    }
    return hwm to rss
  }

  private fun parseKbValue(line: String): Long {
    val parts = line.substringAfter(':').trim().split(Regex("\\s+"))
    return parts.firstOrNull()?.toLongOrNull() ?: -1L
  }
}
