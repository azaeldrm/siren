// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class MainThreadAndCloseTest {
  @Test
  fun loadAndSpeakRefuseMainThread() {
    val dir = FakeModelFixture.create()
    try {
      // load() on main thread throws SirenException(INVALID_USE) immediately.
      try {
        Siren.loadInternal(
          dir,
          SirenOptions(route = Route.CPU),
          SirenHostEnv(isMainThread = { true }),
        )
        fail("expected SirenException(INVALID_USE) for load on main thread")
      } catch (e: SirenException) {
        assertEquals(ErrorKind.INVALID_USE, e.kind)
        assertFalse(e.retryable)
        assertTrue(e.message.orEmpty().contains("main thread"))
      }

      // Dynamic main-thread check: allowed on background thread, refused when on main thread.
      val onMain = AtomicBoolean(false)
      Siren.loadInternal(
        dir,
        SirenOptions(route = Route.CPU),
        SirenHostEnv(isMainThread = { onMain.get() }),
      ).use { siren ->
        val bgRes = siren.speak("background speech works") { true }
        assertTrue(bgRes.samples > 0L)

        onMain.set(true)
        try {
          siren.speak("main thread speech refused") { true }
          fail("expected SirenException(INVALID_USE) for speak on main thread")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
          assertTrue(e.message.orEmpty().contains("main thread"))
        } finally {
          onMain.set(false)
        }
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun closeDuringActiveSpeechCancelsSafelyAndRejectsSubsequentCalls() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    try {
      // Run 5 cycles to catch any close/speak race.
      repeat(5) { cycle ->
        val siren = Siren.loadInternal(dir, SirenOptions(route = Route.CPU))
        val firstChunk = CountDownLatch(1)
        val speakError = AtomicReference<Throwable?>()

        val speaker = Thread {
          try {
            siren.speak("one two three four five six seven eight nine ten eleven twelve") { _ ->
              firstChunk.countDown()
              true
            }
          } catch (t: Throwable) {
            speakError.set(t)
          }
        }
        speaker.start()
        assertTrue("cycle $cycle waiting for first chunk", firstChunk.await(5, TimeUnit.SECONDS))

        // Calling close() during active speech cancels speech, waits for drain, and unloads safely.
        siren.close()
        // Second close() is an idempotent no-op.
        siren.close()

        speaker.join(5_000)
        assertFalse("cycle $cycle speaker thread must finish", speaker.isAlive)
        val err = speakError.get()
        assertTrue(
          "cycle $cycle expected SirenException(CANCELLED), got $err",
          err is SirenException && err.kind == ErrorKind.CANCELLED,
        )

        // Post-close calls throw SirenException(INVALID_USE) cleanly (never use-after-free).
        try {
          siren.speak("after close") { true }
          fail("expected SirenException(INVALID_USE) after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        try {
          siren.yieldHardware()
          fail("expected SirenException(INVALID_USE) on yieldHardware after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        try {
          siren.resumeHardware()
          fail("expected SirenException(INVALID_USE) on resumeHardware after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        try {
          siren.isHardwareYielded
          fail("expected SirenException(INVALID_USE) on isHardwareYielded after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        try {
          siren.hardwareListener = HardwareListener { }
          fail("expected SirenException(INVALID_USE) on hardwareListener setter after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        try {
          siren.route
          fail("expected SirenException(INVALID_USE) on route after close")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        // cancel() after close is a harmless no-op.
        siren.cancel(nextJob())
        siren.cancel()
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun closeDuringYieldedSpeechUnblocksCleanly() {
    val dir = FakeModelFixture.create(stepDelayMs = 20L)
    try {
      val siren = Siren.loadInternal(dir, SirenOptions(route = Route.CPU))
      val firstChunk = CountDownLatch(1)
      val speakError = AtomicReference<Throwable?>()

      val speaker = Thread {
        try {
          siren.speak("one two three four five six seven eight nine ten") { _ ->
            firstChunk.countDown()
            true
          }
        } catch (t: Throwable) {
          speakError.set(t)
        }
      }
      speaker.start()
      assertTrue(firstChunk.await(5, TimeUnit.SECONDS))
      assertTrue(siren.yieldHardware(1000))

      siren.close()
      speaker.join(5_000)
      assertFalse("speaker thread must exit when closed while yielded", speaker.isAlive)
      val err = speakError.get()
      assertTrue(
        "expected SirenException(CANCELLED), got $err",
        err is SirenException && err.kind == ErrorKind.CANCELLED,
      )
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun closeInsideSpeakListenerThrowsWithoutDeadlocking() {
    val dir = FakeModelFixture.create(stepDelayMs = 5L)
    try {
      val siren = Siren.loadInternal(dir, SirenOptions(route = Route.CPU))
      val threwInCallback = AtomicBoolean(false)
      val res = siren.speak("hello callback close check") { _ ->
        try {
          siren.close()
        } catch (e: SirenException) {
          if (e.kind == ErrorKind.INVALID_USE && e.message.orEmpty().contains("SpeakListener")) {
            threwInCallback.set(true)
          }
        }
        true
      }
      assertTrue("close() inside SpeakListener must throw SirenException(INVALID_USE)", threwInCallback.get())
      assertTrue("speak should still finish cleanly after rejected re-entrant close()", res.samples > 0L)
      // Normal close() afterward succeeds cleanly.
      siren.close()
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun closeFromInterruptedThreadAndConcurrentSecondCloseCompleteCleanly() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    try {
      val siren = Siren.loadInternal(dir, SirenOptions(route = Route.CPU))
      val inAudio = CountDownLatch(1)
      val releaseAudio = CountDownLatch(1)
      val speaker = Thread {
        try {
          siren.speak("one two three four five six seven eight nine ten") { _ ->
            inAudio.countDown()
            releaseAudio.await(5, TimeUnit.SECONDS)
            true
          }
        } catch (_: SirenException) {
          // expected CANCELLED
        }
      }
      speaker.start()
      assertTrue(inAudio.await(5, TimeUnit.SECONDS))

      val firstCloserStillInterrupted = AtomicBoolean(false)
      val secondCloserFinishedBeforeRelease = AtomicBoolean(false)
      val firstCloser = Thread {
        Thread.currentThread().interrupt()
        siren.close()
        firstCloserStillInterrupted.set(Thread.currentThread().isInterrupted)
      }
      val secondCloser = Thread {
        siren.close()
        if (releaseAudio.count > 0L) {
          secondCloserFinishedBeforeRelease.set(true)
        }
      }

      firstCloser.start()
      Thread.sleep(50L)
      secondCloser.start()
      Thread.sleep(50L)
      assertTrue("second close() must wait for unload completion", secondCloser.isAlive)

      releaseAudio.countDown()
      firstCloser.join(5_000)
      secondCloser.join(5_000)
      speaker.join(5_000)

      assertFalse(firstCloser.isAlive)
      assertFalse(secondCloser.isAlive)
      assertFalse(speaker.isAlive)
      assertTrue("interrupt status must be preserved after close()", firstCloserStillInterrupted.get())
      assertFalse("second close() must not return before unload finishes", secondCloserFinishedBeforeRelease.get())
    } finally {
      dir.deleteRecursively()
    }
  }
}
