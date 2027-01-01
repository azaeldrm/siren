// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/**
 * Minimal zero-dependency RFC 8259 JSON parser and serializer so `android-models` works identically
 * on Android and host JVM tests without external JSON libraries or Android `org.json` test stubs.
 */
internal object MiniJson {
  private const val MAX_DEPTH = 32

  fun parseObject(text: String): Map<String, Any?> {
    val parser = Parser(text)
    val value = parser.parseValue(0)
    parser.skipWs()
    if (!parser.eof()) {
      throw IllegalArgumentException("unexpected trailing characters in JSON at index ${parser.pos}")
    }
    @Suppress("UNCHECKED_CAST")
    return value as? Map<String, Any?>
      ?: throw IllegalArgumentException("expected top-level JSON object")
  }

  fun toJson(value: Any?): String {
    val sb = StringBuilder(256)
    writeValue(value, sb, 0)
    return sb.toString()
  }

  private fun writeValue(value: Any?, sb: StringBuilder, indent: Int) {
    when (value) {
      null -> sb.append("null")
      is Boolean -> sb.append(if (value) "true" else "false")
      is Int -> sb.append(value)
      is Long -> sb.append(value)
      is Double -> {
        require(value.isFinite()) { "cannot serialize non-finite JSON number" }
        sb.append(value)
      }
      is String -> writeString(value, sb)
      is List<*> -> {
        if (value.isEmpty()) {
          sb.append("[]")
          return
        }
        sb.append("[\n")
        val nextIndent = indent + 2
        for (i in value.indices) {
          repeat(nextIndent) { sb.append(' ') }
          writeValue(value[i], sb, nextIndent)
          if (i + 1 < value.size) sb.append(',')
          sb.append('\n')
        }
        repeat(indent) { sb.append(' ') }
        sb.append(']')
      }
      is Map<*, *> -> {
        if (value.isEmpty()) {
          sb.append("{}")
          return
        }
        sb.append("{\n")
        val nextIndent = indent + 2
        val entries = value.entries.toList()
        for (i in entries.indices) {
          val (k, v) = entries[i]
          repeat(nextIndent) { sb.append(' ') }
          writeString(k.toString(), sb)
          sb.append(": ")
          writeValue(v, sb, nextIndent)
          if (i + 1 < entries.size) sb.append(',')
          sb.append('\n')
        }
        repeat(indent) { sb.append(' ') }
        sb.append('}')
      }
      else -> throw IllegalArgumentException("unsupported JSON value type: ${value.javaClass.name}")
    }
  }

  private fun writeString(s: String, sb: StringBuilder) {
    sb.append('"')
    for (ch in s) {
      when (ch) {
        '"' -> sb.append("\\\"")
        '\\' -> sb.append("\\\\")
        '\b' -> sb.append("\\b")
        '\u000C' -> sb.append("\\f")
        '\n' -> sb.append("\\n")
        '\r' -> sb.append("\\r")
        '\t' -> sb.append("\\t")
        else -> {
          if (ch.code < 0x20) {
            sb.append("\\u%04x".format(ch.code))
          } else {
            sb.append(ch)
          }
        }
      }
    }
    sb.append('"')
  }

  private class Parser(private val s: String) {
    var pos: Int = 0

    fun eof(): Boolean = pos >= s.length

    fun skipWs() {
      while (pos < s.length) {
        when (s[pos]) {
          ' ', '\t', '\n', '\r' -> pos++
          else -> return
        }
      }
    }

    fun parseValue(depth: Int): Any? {
      if (depth > MAX_DEPTH) throw IllegalArgumentException("JSON nesting depth exceeded")
      skipWs()
      if (eof()) throw IllegalArgumentException("unexpected end of JSON")
      return when (val ch = s[pos]) {
        '{' -> parseObject(depth + 1)
        '[' -> parseArray(depth + 1)
        '"' -> parseString()
        't' -> parseLiteral("true", true)
        'f' -> parseLiteral("false", false)
        'n' -> parseLiteral("null", null)
        '-', in '0'..'9' -> parseNumber()
        else -> throw IllegalArgumentException("unexpected character '$ch' in JSON at index $pos")
      }
    }

    private fun parseLiteral(expected: String, result: Any?): Any? {
      if (!s.startsWith(expected, pos)) {
        throw IllegalArgumentException("invalid literal at index $pos")
      }
      pos += expected.length
      return result
    }

    private fun parseObject(depth: Int): Map<String, Any?> {
      pos++ // '{'
      skipWs()
      val map = LinkedHashMap<String, Any?>()
      if (!eof() && s[pos] == '}') {
        pos++
        return map
      }
      while (true) {
        skipWs()
        if (eof() || s[pos] != '"') {
          throw IllegalArgumentException("expected JSON object key at index $pos")
        }
        val key = parseString()
        skipWs()
        if (eof() || s[pos] != ':') {
          throw IllegalArgumentException("expected ':' after key at index $pos")
        }
        pos++
        if (key in map) {
          throw IllegalArgumentException("duplicate JSON key '$key'")
        }
        val value = parseValue(depth)
        map[key] = value
        skipWs()
        if (eof()) throw IllegalArgumentException("unterminated JSON object")
        when (s[pos]) {
          ',' -> pos++
          '}' -> {
            pos++
            return map
          }
          else -> throw IllegalArgumentException("expected ',' or '}' at index $pos")
        }
      }
    }

    private fun parseArray(depth: Int): List<Any?> {
      pos++ // '['
      skipWs()
      val list = ArrayList<Any?>()
      if (!eof() && s[pos] == ']') {
        pos++
        return list
      }
      while (true) {
        list.add(parseValue(depth))
        skipWs()
        if (eof()) throw IllegalArgumentException("unterminated JSON array")
        when (s[pos]) {
          ',' -> pos++
          ']' -> {
            pos++
            return list
          }
          else -> throw IllegalArgumentException("expected ',' or ']' at index $pos")
        }
      }
    }

    private fun parseString(): String {
      pos++ // '"'
      val sb = StringBuilder()
      while (pos < s.length) {
        val ch = s[pos++]
        if (ch == '"') return sb.toString()
        if (ch.code < 0x20) {
          throw IllegalArgumentException("unescaped control character in JSON string at index ${pos - 1}")
        }
        if (ch != '\\') {
          sb.append(ch)
          continue
        }
        if (eof()) throw IllegalArgumentException("unterminated escape sequence in JSON string")
        when (val esc = s[pos++]) {
          '"' -> sb.append('"')
          '\\' -> sb.append('\\')
          '/' -> sb.append('/')
          'b' -> sb.append('\b')
          'f' -> sb.append('\u000C')
          'n' -> sb.append('\n')
          'r' -> sb.append('\r')
          't' -> sb.append('\t')
          'u' -> {
            val code = parseHex4()
            val chVal = code.toChar()
            if (Character.isHighSurrogate(chVal)) {
              if (pos + 6 > s.length || s[pos] != '\\' || s[pos + 1] != 'u') {
                throw IllegalArgumentException("unpaired high surrogate in JSON string")
              }
              pos += 2
              val low = parseHex4().toChar()
              if (!Character.isLowSurrogate(low)) {
                throw IllegalArgumentException("expected low surrogate after high surrogate in JSON string")
              }
              sb.append(chVal)
              sb.append(low)
            } else if (Character.isLowSurrogate(chVal)) {
              throw IllegalArgumentException("unpaired low surrogate in JSON string")
            } else {
              sb.append(chVal)
            }
          }
          else -> throw IllegalArgumentException("invalid JSON escape '\\$esc'")
        }
      }
      throw IllegalArgumentException("unterminated JSON string")
    }

    private fun parseHex4(): Int {
      if (pos + 4 > s.length) throw IllegalArgumentException("truncated \\u escape")
      var value = 0
      for (i in 0 until 4) {
        val c = s[pos++]
        val digit = when (c) {
          in '0'..'9' -> c - '0'
          in 'a'..'f' -> c - 'a' + 10
          in 'A'..'F' -> c - 'A' + 10
          else -> throw IllegalArgumentException("invalid hex digit '$c' in \\u escape")
        }
        value = (value shl 4) or digit
      }
      return value
    }

    private fun parseNumber(): Number {
      val start = pos
      if (s[pos] == '-') pos++
      if (eof() || s[pos] !in '0'..'9') {
        throw IllegalArgumentException("invalid JSON number at index $start")
      }
      if (s[pos] == '0') {
        pos++
      } else {
        while (!eof() && s[pos] in '0'..'9') pos++
      }
      var isFloat = false
      if (!eof() && s[pos] == '.') {
        isFloat = true
        pos++
        if (eof() || s[pos] !in '0'..'9') {
          throw IllegalArgumentException("invalid JSON fraction at index $start")
        }
        while (!eof() && s[pos] in '0'..'9') pos++
      }
      if (!eof() && (s[pos] == 'e' || s[pos] == 'E')) {
        isFloat = true
        pos++
        if (!eof() && (s[pos] == '+' || s[pos] == '-')) pos++
        if (eof() || s[pos] !in '0'..'9') {
          throw IllegalArgumentException("invalid JSON exponent at index $start")
        }
        while (!eof() && s[pos] in '0'..'9') pos++
      }
      val raw = s.substring(start, pos)
      return if (isFloat) {
        raw.toDoubleOrNull()?.takeIf { it.isFinite() }
          ?: throw IllegalArgumentException("invalid JSON float '$raw'")
      } else {
        raw.toLongOrNull()
          ?: throw IllegalArgumentException("invalid JSON integer '$raw'")
      }
    }
  }
}
