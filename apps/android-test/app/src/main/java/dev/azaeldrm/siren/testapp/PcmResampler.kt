// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Locale
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure-Kotlin PCM resampling, signal energy, and text-overlap helpers for headless verification.
 */
object PcmResampler {
  const val TARGET_RATE_HZ: Int = 16_000
  private const val PCM16_SCALE: Float = 32768.0f

  /**
   * Resamples mono 16-bit PCM at [srcRate] Hz to 16 kHz mono float PCM in `[-1.0f, 1.0f]` using
   * linear interpolation. Returns an empty array if [samples] is empty.
   */
  fun resampleTo16kFloat(samples: ShortArray, srcRate: Int): FloatArray {
    require(srcRate > 0) { "srcRate must be positive, got $srcRate" }
    if (samples.isEmpty()) return FloatArray(0)

    if (srcRate == TARGET_RATE_HZ) {
      return FloatArray(samples.size) { i ->
        (samples[i] / PCM16_SCALE).coerceIn(-1.0f, 1.0f)
      }
    }

    val outLen = ((samples.size.toLong() * TARGET_RATE_HZ.toLong()) / srcRate.toLong())
      .toInt()
      .coerceAtLeast(1)
    val step = srcRate.toDouble() / TARGET_RATE_HZ.toDouble()
    val lastIdx = samples.size - 1
    val out = FloatArray(outLen)
    for (i in 0 until outLen) {
      val srcPos = i * step
      val idx0 = srcPos.toInt().coerceIn(0, lastIdx)
      val idx1 = (idx0 + 1).coerceAtMost(lastIdx)
      val frac = (srcPos - idx0).toFloat()
      val s0 = samples[idx0] / PCM16_SCALE
      val s1 = samples[idx1] / PCM16_SCALE
      out[i] = (s0 + (s1 - s0) * frac).coerceIn(-1.0f, 1.0f)
    }
    return out
  }

  /** Computes normalized root-mean-square amplitude in `[0.0, 1.0]` for 16-bit PCM samples. */
  fun computeRms(samples: ShortArray): Double {
    if (samples.isEmpty()) return 0.0
    var sumSq = 0.0
    for (s in samples) {
      val v = s / 32768.0
      sumSq += v * v
    }
    return sqrt(sumSq / samples.size.toDouble())
  }

  /** Normalizes [text] into lowercase ASCII/letter-digit word tokens. */
  fun normalizeWords(text: String): List<String> {
    if (text.isBlank()) return emptyList()
    val out = ArrayList<String>()
    val buf = StringBuilder()
    for (ch in text.lowercase(Locale.ROOT)) {
      if (ch.isLetterOrDigit() || ch == '\'') {
        buf.append(ch)
      } else if (buf.isNotEmpty()) {
        val word = buf.toString().trim('\'')
        if (word.isNotEmpty()) out.add(word)
        buf.setLength(0)
      }
    }
    if (buf.isNotEmpty()) {
      val word = buf.toString().trim('\'')
      if (word.isNotEmpty()) out.add(word)
    }
    return out
  }

  /**
   * Computes `(hits, totalExpected)` word-overlap recall statistics using frequency-capped bag
   * matching so callers can verify transcription quality without logging words.
   */
  fun wordOverlapStats(expected: String, actual: String): Pair<Int, Int> {
    val expWords = normalizeWords(expected)
    if (expWords.isEmpty()) return Pair(0, 0)
    val actCounts = HashMap<String, Int>()
    for (w in normalizeWords(actual)) {
      actCounts[w] = (actCounts[w] ?: 0) + 1
    }
    var hits = 0
    for (w in expWords) {
      val left = actCounts[w] ?: 0
      if (left > 0) {
        hits++
        actCounts[w] = left - 1
      }
    }
    return Pair(hits, expWords.size)
  }

  /** Convenience helper returning integer percentage `[0, 100]` for a ratio. */
  fun percentOf(hits: Int, total: Int): Int =
    if (total <= 0) 0 else ((hits * 100.0) / total.toDouble()).roundToInt()
}
