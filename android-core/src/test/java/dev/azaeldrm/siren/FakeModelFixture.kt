// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.File
import java.nio.file.Files
import java.security.MessageDigest

internal object FakeModelFixture {
  fun create(
    modelId: String = "fake-tone-v1",
    name: String = "Fake Tone Model",
    sampleRate: Int = 16_000,
    minSpeed: Float = 0.5f,
    maxSpeed: Float = 2.0f,
    samplesPerWord: Int = 800,
    stepDelayMs: Long = 0L,
    routeOrder: List<String> = listOf("npu", "gpu", "cpu"),
    voices: List<Voice> = listOf(
      Voice("v_default", "Default", "en-US"),
      Voice("v_uk", "British", "en-GB"),
    ),
    defaultVoice: String = voices.first().id,
  ): File {
    val dir = Files.createTempDirectory("siren-android-fake-").toFile()
    val behaviorJson = if (stepDelayMs > 0L) {
      """"cpu": {"step_delay_ms": $stepDelayMs}"""
    } else {
      ""
    }
    val voicesJson = voices.joinToString(", ") { v ->
      """{"id": "${v.id}", "name": "${v.name}", "language": "${v.language}"}"""
    }
    val routesJson = routeOrder.joinToString(", ") { """"$it"""" }
    val langsJson = voices.map { it.language }.distinct().joinToString(", ") { """"$it"""" }

    val cfgText = """
      {
        "model_id": "$modelId",
        "family": "fake",
        "name": "$name",
        "sample_rate": $sampleRate,
        "min_speed": $minSpeed,
        "max_speed": $maxSpeed,
        "samples_per_word": $samplesPerWord,
        "route_order": [$routesJson],
        "route_behaviors": {$behaviorJson},
        "drop_word_index": -1,
        "speed_test_text": "one two three",
        "default_voice": "$defaultVoice",
        "voices": [$voicesJson],
        "languages": [$langsJson]
      }
    """.trimIndent()
    val cfgBytes = cfgText.toByteArray(Charsets.UTF_8)
    File(dir, "config.json").writeBytes(cfgBytes)

    val manifestText = """
      {
        "format": 1,
        "id": "$modelId",
        "family": "fake",
        "name": "$name",
        "license": "MIT",
        "languages": [$langsJson],
        "default_voice": "$defaultVoice",
        "files": {
          "config": {
            "path": "config.json",
            "size": ${cfgBytes.size},
            "sha256": "${sha256Hex(cfgBytes)}"
          }
        },
        "voices": [$voicesJson]
      }
    """.trimIndent()
    File(dir, "siren.json").writeText(manifestText, Charsets.UTF_8)
    return dir
  }

  fun sha256Hex(bytes: ByteArray): String {
    val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
    val hex = CharArray(digest.size * 2)
    val chars = "0123456789abcdef"
    for (i in digest.indices) {
      val v = digest[i].toInt() and 0xFF
      hex[i * 2] = chars[v ushr 4]
      hex[i * 2 + 1] = chars[v and 0x0F]
    }
    return String(hex)
  }
}
