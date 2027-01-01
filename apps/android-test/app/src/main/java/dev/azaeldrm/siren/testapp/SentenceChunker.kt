// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import java.util.Locale

/**
 * Pure-Kotlin streaming sentence-boundary chunker for token-by-token LLM output.
 *
 * Uses 1-token lookahead after `.`, `!`, and `?` so decimals (`3.5`, `98.6`), multi-dot
 * abbreviations (`e.g.`, `U.S.`, `a.m.`), ellipses (`...`), common honorific/address
 * abbreviations (`Dr.`, `Mr.`, `St.`), and closing quotes/brackets arriving in the next token
 * never trigger false or misplaced sentence splits. Also scans internally within multi-sentence
 * pieces. Callers separately track all raw token IDs and raw pieces to verify exact uninterrupted
 * equivalence.
 */
class SentenceChunker {
  private val buffer = StringBuilder()

  /**
   * Feeds the next raw token [piece]. Returns a trimmed complete sentence when a sentence boundary
   * is confirmed, or `null` when more tokens are needed.
   */
  fun feed(piece: String): String? {
    if (piece.isEmpty()) return null
    buffer.append(piece)
    return findAndConsumeFirstBoundary()
  }

  /** Flushes any remaining buffered spoken text at end-of-stream. */
  fun flush(): String? {
    val remaining = buffer.toString().trim()
    buffer.setLength(0)
    return if (hasSpokenContent(remaining)) remaining else null
  }

  /** Clears all buffered state. */
  fun reset() {
    buffer.setLength(0)
  }

  /**
   * Scans [buffer] from start for the earliest confirmed sentence boundary:
   * - Paragraph break (`\n\n` or `\r\n\r\n`) preceded by spoken content.
   * - `.`, `!`, or `?` (optionally followed by closing quotes/brackets) followed by whitespace,
   *   provided a `.` is not part of a decimal, ellipsis, known abbreviation, or single-letter
   *   uppercase initial.
   *
   * Boundaries at the very end of [buffer] wait for the next token so closing quotes/brackets
   * (`"`, `'`, `)`, `]`) and decimal digits (`3.` + `5`) stay attached.
   */
  private fun findAndConsumeFirstBoundary(): String? {
    val current = buffer.toString()
    val len = current.length

    var i = 0
    while (i < len) {
      // Paragraph break ("\n\n" or "\r\n\r\n") splits immediately when preceded by spoken content.
      val paraLen = paragraphBreakLength(current, i)
      if (paraLen > 0) {
        val head = current.substring(0, i).trim()
        if (hasSpokenContent(head)) {
          buffer.delete(0, i + paraLen)
          return head
        }
        i += paraLen
        continue
      }

      val ch = current[i]
      if (ch == '.' || ch == '!' || ch == '?') {
        // Group consecutive terminal punctuation (e.g. "...", "?!", "!!").
        var end = i + 1
        while (end < len && (current[end] == '.' || current[end] == '!' || current[end] == '?')) {
          end++
        }
        // Attach any immediately following closing quotes/brackets.
        var afterClose = end
        while (afterClose < len && current[afterClose] in CLOSING_CHARS) {
          afterClose++
        }

        // Need at least one lookahead character after the terminator/closing chars.
        if (afterClose >= len) {
          return null
        }

        val nextCh = current[afterClose]
        if (nextCh.isWhitespace()) {
          val candidate = current.substring(0, afterClose).trim()
          val lastTerm = current[end - 1]
          val isMultiDot = (end - i) >= 2 && current.substring(i, end).all { it == '.' }
          val shouldHold =
            !hasSpokenContent(candidate) ||
              (lastTerm == '.' && (isMultiDot || isNonBreakingPeriod(candidate)))

          if (!shouldHold) {
            buffer.delete(0, afterClose)
            return candidate
          }
        }
        i = afterClose
        continue
      }

      i++
    }

    return null
  }

  private fun paragraphBreakLength(text: String, idx: Int): Int {
    if (idx + 1 < text.length && text[idx] == '\n' && text[idx + 1] == '\n') {
      return 2
    }
    if (
      idx + 3 < text.length &&
      text[idx] == '\r' &&
      text[idx + 1] == '\n' &&
      text[idx + 2] == '\r' &&
      text[idx + 3] == '\n'
    ) {
      return 4
    }
    return 0
  }

  companion object {
    private val CLOSING_CHARS = charArrayOf('"', '\'', ')', ']', '}', '\u201D', '\u2019')
    private val OPENING_CHARS = charArrayOf('"', '\'', '(', '[', '{', '\u201C', '\u2018')
    private val DECIMAL_TAIL_RE = Regex("\\d\\.$")
    private val SINGLE_UPPER_INITIAL_RE = Regex("^[A-Z]\\.$")

    private val ABBREVIATIONS = setOf(
      "dr.",
      "mr.",
      "mrs.",
      "ms.",
      "prof.",
      "sr.",
      "jr.",
      "st.",
      "vs.",
      "etc.",
      "e.g.",
      "i.e.",
      "no.",
      "fig.",
      "u.s.",
      "a.m.",
      "p.m.",
      "ph.d.",
      "b.c.",
      "a.d.",
    )

    // Abbreviations that clearly expect a following name/number/clause rather than ending a sentence.
    private val TITLE_AND_LABEL_ABBREVS = setOf(
      "dr.",
      "mr.",
      "mrs.",
      "ms.",
      "prof.",
      "st.",
      "fig.",
      "ph.d.",
    )

    internal fun hasSpokenContent(text: String): Boolean = text.any { it.isLetterOrDigit() }

    /**
     * Returns true if [sentence] ends with a period that should NOT trigger a streaming split:
     * ellipses (`..` / `...`), known abbreviations (`Dr.`, `St.`, `e.g.`, `U.S.`, etc.), or a
     * single uppercase middle initial (`J.`).
     */
    internal fun isNonBreakingPeriod(sentence: String): Boolean {
      val core = sentence.trimEnd().trimEnd { it in CLOSING_CHARS }
      if (!core.endsWith('.')) return false
      if (core.endsWith("..")) return true

      val lastTokenStart = core.indexOfLast { it.isWhitespace() } + 1
      val rawLastToken = core.substring(lastTokenStart).trimStart { it in OPENING_CHARS }
      val lowerLastToken = rawLastToken.lowercase(Locale.ROOT)
      if (lowerLastToken in ABBREVIATIONS) return true
      if (SINGLE_UPPER_INITIAL_RE.matches(rawLastToken)) return true
      return false
    }

    /**
     * Counts split boundaries between consecutive [emittedSentences] that cut inside a decimal
     * (`3.` / `5`), broke after a title/label abbreviation (`Dr.`, `St.`, `Fig.`), broke before a
     * lowercase/digit continuation after an abbreviation (`e.g.`, `no.`, `etc.`), or split two
     * parts of a token with no intervening whitespace in [fullText].
     *
     * Legitimate sentence endings such as `"The answer is no."` followed by `"Next we check."` are
     * NOT flagged as false splits.
     */
    fun countFalseBoundarySplits(emittedSentences: List<String>, fullText: String): Int {
      if (emittedSentences.size <= 1) return 0
      var falseSplits = 0
      var cursor = 0

      for (i in 0 until emittedSentences.size - 1) {
        val prev = emittedSentences[i].trim()
        val next = emittedSentences[i + 1].trim()
        if (prev.isEmpty() || next.isEmpty()) continue

        val prevCore = prev.trimEnd { it in CLOSING_CHARS }
        val prevStart = fullText.indexOf(prev, cursor)
        val prevEnd = if (prevStart >= 0) prevStart + prev.length else -1
        val nextStart = if (prevEnd >= 0) fullText.indexOf(next, prevEnd) else -1
        val adjacentWithoutWhitespace = prevEnd >= 0 && nextStart == prevEnd

        val lastTokenStart = prevCore.indexOfLast { it.isWhitespace() } + 1
        val rawLastToken = prevCore.substring(lastTokenStart).trimStart { it in OPENING_CHARS }
        val lowerLastToken = rawLastToken.lowercase(Locale.ROOT)

        val isDecimalSplit =
          DECIMAL_TAIL_RE.containsMatchIn(prevCore) && next[0].isDigit()
        val isMidTokenDotSplit =
          prevCore.endsWith('.') && adjacentWithoutWhitespace && !next[0].isWhitespace()
        val isTitleAbbrevSplit = lowerLastToken in TITLE_AND_LABEL_ABBREVS
        val isAmbiguousAbbrevSplit =
          (lowerLastToken in ABBREVIATIONS && lowerLastToken !in TITLE_AND_LABEL_ABBREVS) &&
            (next[0].isLowerCase() || next[0].isDigit())

        if (isDecimalSplit || isMidTokenDotSplit || isTitleAbbrevSplit || isAmbiguousAbbrevSplit) {
          falseSplits++
        }

        if (prevEnd >= 0) {
          cursor = prevEnd
        }
      }
      return falseSplits
    }
  }
}
