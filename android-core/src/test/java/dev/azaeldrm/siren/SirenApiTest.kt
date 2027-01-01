// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SirenApiTest {
  @Test
  fun abiVersionSupportsFamilyAndVerifyModel() {
    assertEquals(1, Siren.abiVersion())
    assertTrue("fake test-family must be compiled into host test libsiren.so", Siren.supportsFamily("fake"))
    assertFalse(Siren.supportsFamily("no_such_family"))

    val dir = FakeModelFixture.create()
    try {
      Siren.verifyModel(dir)

      // Tamper config.json -> verifyModel must reject with MODEL_INVALID.
      File(dir, "config.json").appendText(" ")
      try {
        Siren.verifyModel(dir)
        fail("expected SirenException(MODEL_INVALID) for tampered file")
      } catch (e: SirenException) {
        assertEquals(ErrorKind.MODEL_INVALID, e.kind)
        assertFalse(e.retryable)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun loadMetadataSpeakAndEmojiByteRangesToStringIndices() {
    val dir = FakeModelFixture.create(
      modelId = "fake-emoji-v1",
      name = "Fake Emoji",
      sampleRate = 16_000,
      minSpeed = 0.5f,
      maxSpeed = 2.0f,
    )
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU, threads = 2)).use { siren ->
        assertEquals("fake-emoji-v1", siren.model.id)
        assertEquals("Fake Emoji", siren.model.name)
        assertEquals("fake", siren.model.family)
        assertEquals("MIT", siren.model.license)
        assertTrue(siren.model.memoryBytes >= 0L)
        assertEquals(16_000, siren.model.sampleRate)
        assertEquals(0.5f, siren.model.minSpeed, 1e-6f)
        assertEquals(2.0f, siren.model.maxSpeed, 1e-6f)
        assertEquals("v_default", siren.model.defaultVoice)
        assertEquals(2, siren.model.voiceCount)
        assertEquals(2, siren.voices.size)
        assertEquals(Route.CPU, siren.route)

        val text = "Hello 😀 café! Second 🇺🇸 sentence."
        val chunks = mutableListOf<AudioChunk>()
        val result = siren.speak(text) { chunk ->
          chunks.add(chunk)
          true
        }

        assertTrue("expected chunks", chunks.isNotEmpty())
        assertTrue(result.job > 0L)
        assertEquals(Route.CPU, result.route)
        assertFalse(result.fellBack)
        assertFalse(result.stopped)
        assertEquals(0, result.fallbacks)
        assertTrue("expected non-zero unknown symbols for emoji", result.unknownSymbols >= 2)
        assertEquals(text.length, result.textDone)
        assertEquals(chunks.sumOf { it.samples.size.toLong() }, result.samples)
        assertTrue(result.firstOutputMs >= 0.0)
        assertTrue(result.totalMs >= 0.0)

        // Check sentence ranges slice Kotlin String cleanly on valid Char boundaries (no split surrogates).
        val sentencesBySeg = linkedMapOf<Int, String>()
        for (c in chunks) {
          assertEquals(16_000, c.sampleRate)
          assertTrue("start <= end", c.textStart in 0..c.textEnd && c.textEnd <= text.length)
          val slice = text.substring(c.textStart, c.textEnd)
          assertFalse("high surrogate split at end", c.textEnd > 0 && Character.isHighSurrogate(text[c.textEnd - 1]))
          assertFalse("low surrogate split at start", c.textStart < text.length && Character.isLowSurrogate(text[c.textStart]))
          sentencesBySeg[c.segment] = slice
        }
        assertEquals(2, sentencesBySeg.size)
        assertEquals("Hello 😀 café!", sentencesBySeg[0])
        assertEquals("Second 🇺🇸 sentence.", sentencesBySeg[1])

        // SpeakOptions defaults pronunciationRules to true; disabling it passes cleanly through JNI.
        assertTrue(SpeakOptions().pronunciationRules)
        val chunksOff = mutableListOf<AudioChunk>()
        val resultOff = siren.speak(text, SpeakOptions(pronunciationRules = false)) { chunk ->
          chunksOff.add(chunk)
          true
        }
        assertEquals(result.samples, resultOff.samples)
        assertEquals(text.length, resultOff.textDone)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun listenerFalseStopsNormallyAndPropagatesException() {
    val dir = FakeModelFixture.create()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        val seen = AtomicInteger(0)
        val stoppedResult = siren.speak("one two three four five six") { _ ->
          seen.incrementAndGet() < 2
        }
        assertTrue("listener returning false must set stopped = true", stoppedResult.stopped)
        assertEquals(2, seen.get())
        assertTrue(stoppedResult.samples > 0L)

        // Listener exception propagates cleanly back to Kotlin without crashing native code.
        try {
          siren.speak("alpha beta gamma") { _ ->
            throw IllegalArgumentException("boom from listener")
          }
          fail("expected listener exception to propagate")
        } catch (e: IllegalArgumentException) {
          assertEquals("boom from listener", e.message)
        }

        // Engine remains healthy after listener exception.
        val res = siren.speak("still healthy") { true }
        assertFalse(res.stopped)
        assertTrue(res.samples > 0L)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun cancelMatchesJobOnlyAndYieldResumeWorks() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        val firstChunk = CountDownLatch(1)
        val jobId = nextJob()
        val wrongJobId = nextJob()
        val outcome = AtomicReference<Throwable?>()

        val speaker = Thread {
          try {
            siren.speak(
              "one two three four five six seven eight nine ten",
              SpeakOptions(job = jobId),
            ) { _ ->
              firstChunk.countDown()
              true
            }
          } catch (t: Throwable) {
            outcome.set(t)
          }
        }
        speaker.start()
        assertTrue("waiting for first chunk", firstChunk.await(5, TimeUnit.SECONDS))

        // Cancelling a different job must NOT stop our speech.
        siren.cancel(wrongJobId)
        assertTrue(siren.yieldHardware(1000))
        assertTrue(siren.isHardwareYielded)
        siren.resumeHardware()
        assertFalse(siren.isHardwareYielded)

        // Cancelling the matching job stops speech promptly.
        siren.cancel(jobId)
        speaker.join(5_000)
        assertFalse("speaker thread must finish after cancel", speaker.isAlive)
        val err = outcome.get()
        assertTrue(
          "expected SirenException(CANCELLED), got $err",
          err is SirenException && err.kind == ErrorKind.CANCELLED,
        )
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun errorsAreMappedCorrectly() {
    // Missing model dir -> MODEL_INVALID
    val missing = File(System.getProperty("java.io.tmpdir"), "siren-does-not-exist-${System.nanoTime()}")
    try {
      Siren.loadInternal(missing)
      fail("expected MODEL_INVALID error")
    } catch (e: SirenException) {
      assertEquals(ErrorKind.MODEL_INVALID, e.kind)
      assertFalse(e.retryable)
    }

    val dir = FakeModelFixture.create(stepDelayMs = 30L)
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        // Unknown voice -> INVALID_USE
        try {
          siren.speak("hello", SpeakOptions(voice = "no_such_voice")) { true }
          fail("expected INVALID_USE error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }

        // Speed outside range -> INVALID_USE
        try {
          siren.speak("hello", SpeakOptions(speed = 9.0f)) { true }
          fail("expected INVALID_USE error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }

        // Empty / punctuation-only -> INPUT
        try {
          siren.speak("   ...   ") { true }
          fail("expected INPUT error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INPUT, e.kind)
        }

        // Job == 0 -> INVALID_USE
        try {
          siren.speak("hello", SpeakOptions(job = 0L)) { true }
          fail("expected INVALID_USE error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }

        // Job >= 2^53 -> INVALID_USE
        try {
          siren.speak("hello", SpeakOptions(job = 1L shl 53)) { true }
          fail("expected INVALID_USE error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }

        // Overlapping speak -> ENGINE_BUSY (retryable)
        val entered = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val t1 = Thread {
          siren.speak("one two three four") { _ ->
            entered.countDown()
            allowFinish.await(5, TimeUnit.SECONDS)
            true
          }
        }
        t1.start()
        assertTrue(entered.await(5, TimeUnit.SECONDS))
        try {
          siren.speak("overlapping") { true }
          fail("expected ENGINE_BUSY error")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.ENGINE_BUSY, e.kind)
          assertTrue(e.retryable)
        } finally {
          allowFinish.countDown()
          t1.join(5_000)
        }
      }
    } finally {
      dir.deleteRecursively()
    }
  }
}
