// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/**
 * Maps UTF-8 byte offsets from the native engine back to Kotlin [String] (UTF-16 `Char`) indices.
 *
 * Handles ASCII, multi-byte BMP characters (accents, CJK), supplementary Unicode codepoints
 * encoded as UTF-16 surrogate pairs (emoji, flags), and unpaired surrogates encoded by
 * [Charsets.UTF_8] as 3-byte U+FFFD replacement sequences.
 */
internal class Utf8IndexMap private constructor(
  val utf8Bytes: ByteArray,
  private val byteToCharTable: IntArray,
  private val charLength: Int,
) {
  fun byteToChar(byteOffset: Int): Int {
    if (byteOffset <= 0) return 0
    if (byteOffset >= byteToCharTable.size) return charLength
    return byteToCharTable[byteOffset]
  }

  companion object {
    fun build(text: String): Utf8IndexMap {
      val utf8 = text.toByteArray(Charsets.UTF_8)
      val table = IntArray(utf8.size + 1)
      var charIdx = 0
      var byteIdx = 0
      val len = text.length
      while (charIdx < len) {
        val c = text[charIdx]
        val code = c.code
        val byteLen: Int
        val charStep: Int
        if (code < 0x80) {
          byteLen = 1
          charStep = 1
        } else if (code < 0x800) {
          byteLen = 2
          charStep = 1
        } else if (
          Character.isHighSurrogate(c) &&
          charIdx + 1 < len &&
          Character.isLowSurrogate(text[charIdx + 1])
        ) {
          byteLen = 4
          charStep = 2
        } else {
          // BMP U+0800..U+FFFF or an unpaired surrogate encoded as U+FFFD (3 UTF-8 bytes).
          byteLen = 3
          charStep = 1
        }
        val endByte = (byteIdx + byteLen).coerceAtMost(utf8.size)
        for (b in byteIdx until endByte) {
          table[b] = charIdx
        }
        byteIdx = endByte
        charIdx += charStep
      }
      for (b in byteIdx..utf8.size) {
        table[b] = len
      }
      return Utf8IndexMap(utf8, table, len)
    }
  }
}
