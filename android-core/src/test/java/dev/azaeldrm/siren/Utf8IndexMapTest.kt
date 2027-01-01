// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import org.junit.Assert.assertEquals
import org.junit.Test

class Utf8IndexMapTest {
  @Test
  fun mapsAsciiAccentsCjkEmojiAndFlagsExactly() {
    val text = "Hi 😀! Café 日本語 🇺🇸 ok."
    val map = Utf8IndexMap.build(text)

    // Verify every char boundary round-trips from UTF-8 byte length back to Kotlin char index.
    var i = 0
    while (i <= text.length) {
      val prefixBytes = text.substring(0, i).toByteArray(Charsets.UTF_8).size
      assertEquals("at char index $i", i, map.byteToChar(prefixBytes))
      if (i < text.length && Character.isHighSurrogate(text[i]) && i + 1 < text.length && Character.isLowSurrogate(text[i + 1])) {
        i += 2
      } else {
        i += 1
      }
    }

    // Emoji U+1F600 occupies Kotlin chars 3..5 and UTF-8 bytes 3..7.
    assertEquals("😀", text.substring(map.byteToChar(3), map.byteToChar(7)))
    // Clamping out-of-range offsets never throws.
    assertEquals(0, map.byteToChar(-5))
    assertEquals(text.length, map.byteToChar(map.utf8Bytes.size + 100))
  }
}
