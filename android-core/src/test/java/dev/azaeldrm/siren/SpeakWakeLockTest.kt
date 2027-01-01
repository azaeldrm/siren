// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class SpeakWakeLockTest {

  private class FakeWakeLockLease(
    private val throwOnAcquire: (() -> RuntimeException?) = { null },
    private val onRelease: (() -> Unit)? = null,
  ) : WakeLockLease {
    private val lock = Any()
    val acquireTimeouts: MutableList<Long> = Collections.synchronizedList(mutableListOf())
    private val releaseCounter = AtomicInteger(0)
    private val heldFlag = AtomicBoolean(false)

    val acquireCount: Int get() = acquireTimeouts.size
    val releaseCount: Int get() = releaseCounter.get()

    override val isHeld: Boolean
      get() = heldFlag.get()

    override fun acquire(timeoutMs: Long) {
      val err = throwOnAcquire()
      if (err != null) throw err
      synchronized(lock) {
        acquireTimeouts.add(timeoutMs)
        heldFlag.set(true)
      }
    }

    override fun release() {
      val wasHeld = heldFlag.getAndSet(false)
      if (wasHeld) {
        releaseCounter.incrementAndGet()
        onRelease?.invoke()
      } else {
        releaseCounter.incrementAndGet()
      }
    }
  }

  private class FakeWakeLockProvider(
    private val permissionGranted: Boolean = true,
    private val leaseFactory: (String) -> FakeWakeLockLease? = { FakeWakeLockLease() },
  ) : WakeLockProvider {
    val permissionChecks = AtomicInteger(0)
    val createCalls = AtomicInteger(0)
    val createdTags: MutableList<String> = Collections.synchronizedList(mutableListOf())
    val warnings: MutableList<String> = Collections.synchronizedList(mutableListOf())
    val createdLeases: MutableList<FakeWakeLockLease> = Collections.synchronizedList(mutableListOf())

    val firstLease: FakeWakeLockLease
      get() = createdLeases.first()

    override fun hasWakeLockPermission(): Boolean {
      permissionChecks.incrementAndGet()
      return permissionGranted
    }

    override fun createPartialWakeLock(tag: String): WakeLockLease? {
      createCalls.incrementAndGet()
      createdTags.add(tag)
      val lease = leaseFactory(tag) ?: return null
      createdLeases.add(lease)
      return lease
    }

    override fun warnMissingPermission(message: String) {
      warnings.add(message)
    }
  }

  private fun envWith(
    provider: WakeLockProvider,
    timeoutMs: Long = SpeakWakeLock.DEFAULT_TIMEOUT_MS,
    clockNanos: () -> Long = { System.nanoTime() },
  ): SirenHostEnv = SirenHostEnv(
    isMainThread = { false },
    wakeLockProvider = provider,
    wakeLockTimeoutMs = timeoutMs,
    wakeLockClockNanos = clockNanos,
  )

  @Test
  fun normalSpeakAcquiresBoundedLockAndReleasesOnFinish() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        var sawHeldInCallback = false
        var callbacks = 0
        val res = siren.speak("hello world one two") { _ ->
          callbacks++
          sawHeldInCallback = provider.firstLease.isHeld
          true
        }
        assertTrue(res.samples > 0L)
        assertTrue(callbacks > 0)
        assertTrue("wake lock must be held during SpeakListener callback", sawHeldInCallback)
        assertEquals(listOf(SpeakWakeLock.LOCK_TAG), provider.createdTags)
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(SpeakWakeLock.DEFAULT_TIMEOUT_MS, lease.acquireTimeouts.single())
        assertTrue("timeout must be positive", lease.acquireTimeouts.single() > 0L)
        assertEquals(1, lease.releaseCount)
        assertFalse("wake lock must be released after speak()", lease.isHeld)
        assertTrue(provider.warnings.isEmpty())
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun sequentialSpeakCallsAcquireAndReleaseTwice() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val res1 = siren.speak("first utterance") { true }
        val lease = provider.firstLease
        assertTrue(res1.samples > 0L)
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)

        val res2 = siren.speak("second utterance") { true }
        assertTrue(res2.samples > 0L)
        assertEquals(1, provider.createCalls.get())
        assertEquals(2, lease.acquireCount)
        assertEquals(2, lease.releaseCount)
        assertFalse(lease.isHeld)
        assertTrue(provider.warnings.isEmpty())
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun stopViaListenerFalseReleasesWakeLock() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val seen = AtomicInteger(0)
        val result = siren.speak("one two three four five six") { _ ->
          assertTrue(provider.firstLease.isHeld)
          seen.incrementAndGet() < 2
        }
        assertTrue(result.stopped)
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun cancelFromAnotherThreadReleasesWakeLock() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val firstChunk = CountDownLatch(1)
        val jobId = nextJob()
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
        assertTrue(firstChunk.await(5, TimeUnit.SECONDS))
        assertTrue(provider.firstLease.isHeld)

        siren.cancel(jobId)
        speaker.join(5_000)
        assertFalse(speaker.isAlive)

        val err = outcome.get()
        assertTrue("expected CANCELLED, got $err", err is SirenException && err.kind == ErrorKind.CANCELLED)
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun errorPathsAndListenerExceptionReleaseWakeLock() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        // Native unknown voice error -> INVALID_USE.
        try {
          siren.speak("hello", SpeakOptions(voice = "no_such_voice")) { true }
          fail("expected ErrorKind.INVALID_USE")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)

        // Native empty input error -> INPUT.
        try {
          siren.speak("   ...   ") { true }
          fail("expected ErrorKind.INPUT")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INPUT, e.kind)
        }
        assertEquals(2, lease.acquireCount)
        assertEquals(2, lease.releaseCount)
        assertFalse(lease.isHeld)

        // Exception thrown by SpeakListener.
        try {
          siren.speak("alpha beta gamma") { _ ->
            assertTrue(lease.isHeld)
            throw IllegalStateException("listener boom")
          }
          fail("expected listener exception")
        } catch (e: IllegalStateException) {
          assertEquals("listener boom", e.message)
        }
        assertEquals(3, lease.acquireCount)
        assertEquals(3, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun overlappingBusySpeakDoesNotReleaseActiveSpeakersWakeLock() {
    val dir = FakeModelFixture.create(stepDelayMs = 20L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val entered = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val speakerError = AtomicReference<Throwable?>()
        val heldAfterBusy = AtomicBoolean(false)

        val speaker = Thread {
          try {
            siren.speak("one two three four") { _ ->
              entered.countDown()
              allowFinish.await(5, TimeUnit.SECONDS)
              heldAfterBusy.set(provider.firstLease.isHeld)
              true
            }
          } catch (t: Throwable) {
            speakerError.set(t)
          }
        }
        speaker.start()
        assertTrue(entered.await(5, TimeUnit.SECONDS))
        val lease = provider.firstLease
        assertTrue(lease.isHeld)

        // Overlapping caller fails with ENGINE_BUSY and MUST NOT release the active lock.
        try {
          siren.speak("overlapping phrase") { true }
          fail("expected ErrorKind.ENGINE_BUSY")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.ENGINE_BUSY, e.kind)
        }
        assertTrue("wake lock must stay held after overlapping ENGINE_BUSY", lease.isHeld)
        assertEquals(1, lease.acquireCount)
        assertEquals(0, lease.releaseCount)

        allowFinish.countDown()
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        assertEquals(null, speakerError.get())
        assertTrue("active speaker must still hold wake lock after ENGINE_BUSY caller exits", heldAfterBusy.get())
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun yieldReleasesImmediatelyAndResumeReacquiresWhileActive() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        // Yield/resume when idle must never acquire a wake lock.
        assertTrue(siren.yieldHardware(1000))
        siren.resumeHardware()
        assertEquals(0, provider.createCalls.get())

        val firstChunk = CountDownLatch(1)
        val yieldReturned = AtomicBoolean(false)
        val resumeCompleted = CountDownLatch(1)
        val inResumedChunk = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val chunkCount = AtomicInteger(0)
        val heldOnResumedChunk = AtomicBoolean(false)
        val speakError = AtomicReference<Throwable?>()

        val speaker = Thread {
          try {
            siren.speak("one two three four five six seven eight nine ten eleven twelve") { _ ->
              val n = chunkCount.incrementAndGet()
              if (n == 1) {
                // Return immediately so yieldHardware() pauses between chunks without timing out.
                firstChunk.countDown()
              } else if (yieldReturned.get() && inResumedChunk.count > 0L) {
                resumeCompleted.await(5, TimeUnit.SECONDS)
                heldOnResumedChunk.set(provider.firstLease.isHeld)
                inResumedChunk.countDown()
                allowFinish.await(5, TimeUnit.SECONDS)
              }
              true
            }
          } catch (t: Throwable) {
            speakError.set(t)
          }
        }
        speaker.start()
        assertTrue(firstChunk.await(5, TimeUnit.SECONDS))
        val lease = provider.firstLease
        assertTrue(lease.isHeld)
        assertEquals(1, lease.acquireCount)
        assertEquals(0, lease.releaseCount)

        // Yield releases wake lock immediately while speech is paused.
        assertTrue(siren.yieldHardware(1000))
        yieldReturned.set(true)
        assertFalse("wake lock must be released on yieldHardware()", lease.isHeld)
        assertEquals(1, lease.releaseCount)

        // Resume re-acquires while speech is still active.
        siren.resumeHardware()
        resumeCompleted.countDown()
        assertTrue("waiting for chunk after resumeHardware()", inResumedChunk.await(5, TimeUnit.SECONDS))
        assertTrue("wake lock must be re-acquired on resumeHardware() during active speak()", lease.isHeld)
        assertEquals(2, lease.acquireCount)
        assertEquals(1, lease.releaseCount)

        allowFinish.countDown()
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        assertEquals(null, speakError.get())
        assertTrue("wake lock must remain held on resumed audio callbacks", heldOnResumedChunk.get())
        assertEquals(2, lease.acquireCount)
        assertEquals(2, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun yieldFollowedByCancelWithoutResumeDoesNotDoubleRelease() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val firstChunk = CountDownLatch(1)
        val jobId = nextJob()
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
        assertTrue(firstChunk.await(5, TimeUnit.SECONDS))
        val lease = provider.firstLease
        assertTrue(lease.isHeld)

        assertTrue(siren.yieldHardware(1000))
        assertFalse(lease.isHeld)
        assertEquals(1, lease.releaseCount)

        siren.cancel(jobId)
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        val err = outcome.get()
        assertTrue("expected CANCELLED, got $err", err is SirenException && err.kind == ErrorKind.CANCELLED)
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun closeDuringActiveSpeakReleasesImmediatelyWithoutDoubleRelease() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    val released = CountDownLatch(1)
    val provider = FakeWakeLockProvider(
      leaseFactory = { FakeWakeLockLease(onRelease = { released.countDown() }) },
    )
    try {
      val siren = Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider))
      val inAudio = CountDownLatch(1)
      val releaseAudio = CountDownLatch(1)
      val outcome = AtomicReference<Throwable?>()

      val speaker = Thread {
        try {
          siren.speak("one two three four five six seven eight nine ten") { _ ->
            inAudio.countDown()
            releaseAudio.await(5, TimeUnit.SECONDS)
            true
          }
        } catch (t: Throwable) {
          outcome.set(t)
        }
      }
      speaker.start()
      assertTrue(inAudio.await(5, TimeUnit.SECONDS))
      val lease = provider.firstLease
      assertTrue(lease.isHeld)

      val closer = Thread {
        siren.close()
        // Idempotent second close must not re-acquire or double-release.
        siren.close()
      }
      closer.start()

      // Release must happen immediately on close() even while speaker is still blocked in callback.
      assertTrue("wake lock must release immediately on close()", released.await(5, TimeUnit.SECONDS))
      assertFalse(lease.isHeld)
      assertEquals(1, lease.releaseCount)

      releaseAudio.countDown()
      closer.join(5_000)
      speaker.join(5_000)
      assertFalse(closer.isAlive)
      assertFalse(speaker.isAlive)

      val err = outcome.get()
      assertTrue("expected CANCELLED, got $err", err is SirenException && err.kind == ErrorKind.CANCELLED)
      assertEquals(1, lease.acquireCount)
      assertEquals(1, lease.releaseCount)
      assertFalse(lease.isHeld)
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun missingPermissionWarnsOnceWithoutSpokenTextAndContinues() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider(permissionGranted = false)
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val res1 = siren.speak("secret phrase alpha") { true }
        val res2 = siren.speak("secret phrase beta") { true }
        assertTrue(res1.samples > 0L)
        assertTrue(res2.samples > 0L)
        assertEquals(0, provider.createCalls.get())
        assertEquals(1, provider.warnings.size)
        val warning = provider.warnings.single()
        assertFalse("warning must not contain spoken text", warning.contains("secret phrase", ignoreCase = true))
        assertFalse("warning must not contain spoken text", warning.contains("alpha", ignoreCase = true))
        assertFalse("warning must not contain spoken text", warning.contains("beta", ignoreCase = true))
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun securityExceptionOnAcquireWarnsOnceWithoutSpokenTextAndContinues() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider(
      permissionGranted = true,
      leaseFactory = { FakeWakeLockLease(throwOnAcquire = { SecurityException("missing WAKE_LOCK") }) },
    )
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val res1 = siren.speak("secret phrase gamma") { true }
        val res2 = siren.speak("secret phrase delta") { true }
        assertTrue(res1.samples > 0L)
        assertTrue(res2.samples > 0L)
        val lease = provider.firstLease
        assertEquals(0, lease.acquireCount)
        assertEquals(0, lease.releaseCount)
        assertFalse(lease.isHeld)
        assertEquals(1, provider.warnings.size)
        val warning = provider.warnings.single()
        assertFalse("warning must not contain spoken text", warning.contains("secret phrase", ignoreCase = true))
        assertFalse("warning must not contain spoken text", warning.contains("gamma", ignoreCase = true))
        assertFalse("warning must not contain spoken text", warning.contains("delta", ignoreCase = true))
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun disabledWakeLockSkipsPermissionCheckWarningAndAllocation() {
    val dir = FakeModelFixture.create()
    val provider = FakeWakeLockProvider(permissionGranted = false)
    try {
      Siren.loadInternal(
        dir,
        SirenOptions(route = Route.CPU, wakeLock = false),
        envWith(provider),
      ).use { siren ->
        val res = siren.speak("hello without wake lock") { true }
        assertTrue(res.samples > 0L)
        assertEquals(0, provider.permissionChecks.get())
        assertEquals(0, provider.createCalls.get())
        assertTrue(provider.warnings.isEmpty())
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun longUtteranceRefreshesBoundedTimeoutWhenClockPassesHalfInterval() {
    val dir = FakeModelFixture.create()
    val fakeClockNanos = AtomicLong(0L)
    val timeoutMs = 60_000L
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(
        dir,
        SirenOptions(route = Route.CPU),
        envWith(provider, timeoutMs = timeoutMs, clockNanos = { fakeClockNanos.get() }),
      ).use { siren ->
        var chunkIndex = 0
        val res = siren.speak("one two three four five six") { _ ->
          chunkIndex++
          when (chunkIndex) {
            1 -> fakeClockNanos.addAndGet(TimeUnit.MILLISECONDS.toNanos(10_000L)) // < half (30s): no refresh
            2 -> fakeClockNanos.addAndGet(TimeUnit.MILLISECONDS.toNanos(25_000L)) // total 35s >= 30s: refresh
            3 -> fakeClockNanos.addAndGet(TimeUnit.MILLISECONDS.toNanos(5_000L))  // 5s since refresh: no refresh
            4 -> fakeClockNanos.addAndGet(TimeUnit.MILLISECONDS.toNanos(30_000L)) // 35s since refresh: refresh
          }
          true
        }
        assertTrue(res.samples > 0L)
        assertTrue("expected at least 5 chunks for refresh check, got $chunkIndex", chunkIndex >= 5)
        val lease = provider.firstLease
        assertEquals(3, lease.acquireCount)
        assertEquals(listOf(timeoutMs, timeoutMs, timeoutMs), lease.acquireTimeouts)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun failedYieldDoesNotDisableWakeLock() {
    val dir = FakeModelFixture.create(stepDelayMs = 20L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        try {
          siren.yieldHardware(-1)
          fail("expected SirenException(INVALID_USE) for negative timeout")
        } catch (e: SirenException) {
          assertEquals(ErrorKind.INVALID_USE, e.kind)
        }
        // Subsequent speak must still acquire and release normally.
        val res = siren.speak("still acquires wake lock after failed yield") { true }
        assertTrue(res.samples > 0L)
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun refreshExceptionReleasesHeldWakeLockImmediately() {
    val dir = FakeModelFixture.create()
    val fakeClockNanos = AtomicLong(0L)
    val timeoutMs = 60_000L
    val acquireCalls = AtomicInteger(0)
    val provider = FakeWakeLockProvider(
      leaseFactory = {
        FakeWakeLockLease(
          throwOnAcquire = {
            if (acquireCalls.incrementAndGet() >= 2) {
              SecurityException("revoked during refresh")
            } else {
              null
            }
          },
        )
      },
    )
    try {
      Siren.loadInternal(
        dir,
        SirenOptions(route = Route.CPU),
        envWith(provider, timeoutMs = timeoutMs, clockNanos = { fakeClockNanos.get() }),
      ).use { siren ->
        var chunks = 0
        val res = siren.speak("one two three four five six") { _ ->
          if (++chunks == 1) {
            fakeClockNanos.addAndGet(TimeUnit.MILLISECONDS.toNanos(40_000L))
          }
          true
        }
        assertTrue(res.samples > 0L)
        val lease = provider.firstLease
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse("held wake lock must be released on refresh exception", lease.isHeld)
        assertEquals(1, provider.warnings.size)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun yieldTimeoutKeepsWakeLockUntilCurrentPieceParksThenReleasesAndResumeReacquires() {
    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    val released = CountDownLatch(1)
    val provider = FakeWakeLockProvider(
      leaseFactory = { FakeWakeLockLease(onRelease = { released.countDown() }) },
    )
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val inChunk1 = CountDownLatch(1)
        val allowChunk1Exit = CountDownLatch(1)
        val inResumedChunk = CountDownLatch(1)
        val chunkCount = AtomicInteger(0)
        val heldDuringTimeout = AtomicBoolean(false)
        val heldAfterResume = AtomicBoolean(false)
        val speakError = AtomicReference<Throwable?>()

        val speaker = Thread {
          try {
            siren.speak("one two three four five six seven eight nine ten") { _ ->
              val n = chunkCount.incrementAndGet()
              if (n == 1) {
                inChunk1.countDown()
                allowChunk1Exit.await(5, TimeUnit.SECONDS)
                heldDuringTimeout.set(provider.firstLease.isHeld)
              } else if (n == 2) {
                heldAfterResume.set(provider.firstLease.isHeld)
                inResumedChunk.countDown()
              }
              true
            }
          } catch (t: Throwable) {
            speakError.set(t)
          }
        }
        speaker.start()
        assertTrue(inChunk1.await(5, TimeUnit.SECONDS))
        val lease = provider.firstLease
        assertTrue(lease.isHeld)

        // Short yield timeout while piece #1 is still active -> returns false (TIMEOUT).
        // Wake lock MUST stay held while the piece is still running!
        assertFalse("expected yieldHardware(20) to time out while chunk 1 is active", siren.yieldHardware(20))
        assertTrue("wake lock must stay held after yieldHardware TIMEOUT", lease.isHeld)
        assertEquals(0, lease.releaseCount)

        // Allow piece #1 to finish and park at the native yield barrier -> wake lock releases!
        allowChunk1Exit.countDown()
        assertTrue("wake lock must release once piece parks", released.await(5, TimeUnit.SECONDS))
        assertTrue("wake lock must have been held throughout piece #1", heldDuringTimeout.get())
        assertFalse("wake lock must be released while parked in yield", lease.isHeld)
        assertEquals(1, lease.releaseCount)

        // Resuming re-acquires the wake lock for remaining pieces and releases cleanly on finish.
        siren.resumeHardware()
        assertTrue("waiting for chunk after resumeHardware", inResumedChunk.await(5, TimeUnit.SECONDS))
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        assertEquals(null, speakError.get())
        assertTrue("wake lock must be re-acquired on resumeHardware", heldAfterResume.get())
        assertEquals(2, lease.acquireCount)
        assertEquals(2, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun yieldTimeoutOnFinalPieceReleasesWhenSpeakEnds() {
    val dir = FakeModelFixture.create(stepDelayMs = 20L)
    val provider = FakeWakeLockProvider()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU), envWith(provider)).use { siren ->
        val inFinalChunk = CountDownLatch(1)
        val allowFinish = CountDownLatch(1)
        val speakError = AtomicReference<Throwable?>()

        val speaker = Thread {
          try {
            siren.speak("one") { _ ->
              inFinalChunk.countDown()
              allowFinish.await(5, TimeUnit.SECONDS)
              true
            }
          } catch (t: Throwable) {
            speakError.set(t)
          }
        }
        speaker.start()
        assertTrue(inFinalChunk.await(5, TimeUnit.SECONDS))
        val lease = provider.firstLease
        assertTrue(lease.isHeld)

        // Yield times out while final piece is still running -> lock stays held.
        assertFalse(siren.yieldHardware(20))
        assertTrue("wake lock must stay held until final piece ends", lease.isHeld)
        assertEquals(0, lease.releaseCount)

        // Final piece ends -> speak() exits and releases lock once.
        allowFinish.countDown()
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        assertEquals(null, speakError.get())
        assertEquals(1, lease.acquireCount)
        assertEquals(1, lease.releaseCount)
        assertFalse(lease.isHeld)

        // Resume restores normal non-yielded state for the next speak().
        siren.resumeHardware()
        val res2 = siren.speak("two") { true }
        assertTrue(res2.samples > 0L)
        assertEquals(2, lease.acquireCount)
        assertEquals(2, lease.releaseCount)
        assertFalse(lease.isHeld)
      }
    } finally {
      dir.deleteRecursively()
    }
  }
}
