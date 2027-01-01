// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.bench.util.JsonlFormatter
import dev.azaeldrm.siren.bench.util.ProcMemory
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class JsonlAndMemoryTest {

  private fun sampleTelemetry(
    memoryMb: Double = 192.5,
    hwmKb: Long = 220_000L,
    rssKb: Long = 197_120L,
    thermal: Int = 2,
    battery: Int = 74,
    charging: Boolean = false,
    screenOn: Boolean = true,
  ) = DeviceTelemetry(
    memoryMb = memoryMb,
    vmHwmKb = hwmKb,
    vmRssKb = rssKb,
    thermalStatus = thermal,
    batteryPercent = battery,
    charging = charging,
    screenOn = screenOn,
  )

  @Test
  fun procMemoryParsesStatusText() {
    val sample = """
      Name:	bench-app
      State:	S (sleeping)
      VmPeak:	 2048000 kB
      VmHWM:	  245760 kB
      VmRSS:	  196608 kB
      Threads:	12
    """.trimIndent()
    assertEquals(245_760L to 196_608L, ProcMemory.parseStatusText(sample))
    assertEquals(-1L to -1L, ProcMemory.parseStatusText("Name:\tempty\n"))
  }

  @Test
  fun speakLineIncludesAllSpecFieldsAndZeroSpokenText() {
    val timings = BenchTimings(
      route = Route.GPU,
      fallbacks = 1,
      unknownSymbols = 2,
      loadMs = 45.25,
      firstAudioMs = 112.5,
      totalMs = 834.0,
      cpuMs = 310.75,
      audioMs = 1500.0,
      samples = 36000L,
      gapCount = 3,
      totalGapMs = 18.0,
      maxGapMs = 9.5,
    )
    val line = JsonlFormatter.formatSpeakLine(
      timestampMs = 1_700_000_000_000L,
      modelId = "model-a",
      modelFamily = "fam-a",
      sampleRate = 24000,
      voiceId = "v1",
      speed = 1.25f,
      silent = false,
      timings = timings,
      telemetry = sampleTelemetry(),
    )

    assertSingleLineJsonObject(line)
    for (field in listOf(
      "\"type\":\"speak\"",
      "\"model_id\":\"model-a\"",
      "\"family\":\"fam-a\"",
      "\"route\":\"GPU\"",
      "\"fallbacks\":1",
      "\"unknown_symbols\":2",
      "\"load_ms\":45.250",
      "\"first_audio_ms\":112.500",
      "\"total_ms\":834.000",
      "\"cpu_ms\":310.750",
      "\"audio_ms\":1500.000",
      "\"samples\":36000",
      "\"gap_count\":3",
      "\"total_gap_ms\":18.000",
      "\"max_gap_ms\":9.500",
      "\"memory_mb\":192.500",
      "\"vm_hwm_kb\":220000",
      "\"vm_rss_kb\":197120",
      "\"heat\":2",
      "\"battery\":74",
      "\"charging\":false",
      "\"screen_on\":true",
    )) {
      assertTrue("Missing $field in $line", line.contains(field))
    }
    assertFalse(line.contains("\"text\""))
    assertFalse(line.contains("phoneme"))
  }

  @Test
  fun loopIterationAndSummaryLinesIncludeRequiredFields() {
    val iterLine = JsonlFormatter.formatLoopIterationLine(
      runId = "loop-1",
      timestampMs = 1_700_000_001_000L,
      iteration = 5,
      modelId = "model-b",
      modelFamily = "fam-b",
      sampleRate = 22050,
      silent = true,
      timings = BenchTimings(
        route = Route.CPU,
        firstAudioMs = 95.0,
        totalMs = 640.0,
        cpuMs = 280.0,
        audioMs = 1200.0,
        samples = 26460L,
        gapCount = 0,
      ),
      telemetry = sampleTelemetry(charging = true, screenOn = false),
    )

    assertSingleLineJsonObject(iterLine)
    for (field in listOf(
      "\"type\":\"loop_iter\"",
      "\"run_id\":\"loop-1\"",
      "\"iteration\":5",
      "\"route\":\"CPU\"",
      "\"first_audio_ms\":95.000",
      "\"total_ms\":640.000",
      "\"cpu_ms\":280.000",
      "\"gap_count\":0",
      "\"memory_mb\":192.500",
      "\"heat\":2",
      "\"battery\":74",
      "\"charging\":true",
      "\"screen_on\":false",
    )) {
      assertTrue("Missing $field in $iterLine", iterLine.contains(field))
    }

    val summary = LoopRunSummary(
      runId = "loop-1",
      modelId = "model-b",
      modelFamily = "fam-b",
      sampleRate = 22050,
      routeRequested = "AUTO",
      routeUsed = "CPU",
      silent = true,
      loopSecsRequested = 120,
      readingPaceSecs = 0,
      iterations = 18,
      elapsedWallMs = 120_100L,
      elapsedUptimeMs = 119_500L,
      asleepDeltaMs = 600L,
      gapCount = 2,
      totalGapMs = 14.0,
      maxGapMs = 8.0,
      totalAudioMs = 96_000.0,
      totalSamples = 2_116_800L,
      totalCpuMs = 42_000.0,
      lastFirstAudioMs = 91.5,
      telemetryStart = sampleTelemetry(thermal = 0, battery = 80, charging = true, screenOn = false),
      telemetryEnd = sampleTelemetry(thermal = 2, battery = 78, charging = true, screenOn = false),
      error = null,
    )
    val summaryLine = JsonlFormatter.formatLoopSummaryLine(1_700_000_120_000L, summary)

    assertSingleLineJsonObject(summaryLine)
    for (field in listOf(
      "\"type\":\"loop_summary\"",
      "\"run_id\":\"loop-1\"",
      "\"route_requested\":\"AUTO\"",
      "\"route\":\"CPU\"",
      "\"iterations\":18",
      "\"elapsed_wall_ms\":120100",
      "\"elapsed_uptime_ms\":119500",
      "\"asleep_delta_ms\":600",
      "\"gap_count\":2",
      "\"total_gap_ms\":14.000",
      "\"max_gap_ms\":8.000",
      "\"total_cpu_ms\":42000.000",
      "\"memory_mb\":192.500",
      "\"heat_start\":0",
      "\"heat_end\":2",
      "\"battery_start\":80",
      "\"battery_end\":78",
      "\"charging_start\":true",
      "\"charging_end\":true",
      "\"screen_on_start\":false",
      "\"screen_on_end\":false",
      "\"error\":null",
    )) {
      assertTrue("Missing $field in $summaryLine", summaryLine.contains(field))
    }
    assertFalse(summaryLine.contains("\"text\""))
  }

  private fun assertSingleLineJsonObject(line: String) {
    assertFalse("JSONL record must be single-line", line.contains('\n'))
    assertFalse("JSONL record must not contain CR", line.contains('\r'))
    assertTrue("Must start with '{'", line.startsWith('{'))
    assertTrue("Must end with '}'", line.endsWith('}'))
  }
}
