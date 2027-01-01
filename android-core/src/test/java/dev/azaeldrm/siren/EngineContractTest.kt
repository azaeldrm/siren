// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import android.content.Context
import java.io.File
import java.lang.reflect.Modifier
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

/**
 * Shared engine contract test (shared engine contract / Draft 11).
 *
 * Verifies exact Kotlin type names, enum declaration orders and codes, constructor/method
 * signatures, defaults, and live JNI behavior.
 */
class EngineContractTest {
  private fun hasNativeLibrary(): Boolean {
    val path = System.getProperty("siren.native.library")
    return !path.isNullOrBlank() && File(path).isFile
  }

  @Test
  fun constantsAndNextJobContract() {
    assertEquals(0L, Siren.CURRENT_JOB)
    val limit = 1L shl 53
    val j1 = nextJob()
    val j2 = nextJob()
    assertTrue("nextJob() must be positive", j1 >= 1L)
    assertTrue("nextJob() must be strictly below 2^53", j1 < limit && j2 < limit)
    assertTrue("nextJob() must advance monotonically", j2 > j1)
  }

  @Test
  fun exactEnumOrdersCodesAndRetryableFlags() {
    assertEquals(
      listOf("AUTO", "NPU", "GPU", "CPU"),
      Route.entries.map { it.name },
    )
    assertEquals(listOf(0, 1, 2, 3), Route.entries.map { it.code })

    val expectedErrors = listOf(
      Triple("INVALID_USE", 1, false),
      Triple("OUT_OF_MEMORY", 2, false),
      Triple("MODEL_INVALID", 3, false),
      Triple("HARDWARE_FAILED", 4, false),
      Triple("NPU_BUSY", 5, true),
      Triple("ENGINE_BUSY", 6, true),
      Triple("CANCELLED", 7, false),
      Triple("TIMEOUT", 8, false),
      Triple("INPUT", 9, false),
      Triple("INPUT_TOO_LONG", 10, false),
      Triple("PERMISSION", 11, false),
      Triple("INTERNAL", 12, false),
    )
    assertEquals(expectedErrors.map { it.first }, ErrorKind.entries.map { it.name })
    assertEquals(expectedErrors.map { it.second }, ErrorKind.entries.map { it.code })
    assertEquals(expectedErrors.map { it.third }, ErrorKind.entries.map { it.retryable })
    assertEquals(ErrorKind.INTERNAL, ErrorKind.fromCode(999))
    assertEquals(ErrorKind.NPU_BUSY, ErrorKind.fromCode(5))
    assertEquals(ErrorKind.ENGINE_BUSY, ErrorKind.fromCode(6))

    assertEquals(listOf("INFO", "WARN"), LogLevel.entries.map { it.name })
    assertEquals(listOf(0, 1), LogLevel.entries.map { it.code })

    assertEquals(
      listOf("YIELDED", "RESUMED", "WAITING", "FELL_BACK", "RETURNED", "NPU_DROPPED"),
      HardwareEventType.entries.map { it.name },
    )
    assertEquals(listOf(0, 1, 2, 3, 4, 5), HardwareEventType.entries.map { it.code })

    assertEquals(
      listOf("NPU_BUSY", "NPU_FAILED", "NOT_SUPPORTED", "APP_REQUEST"),
      HardwareReason.entries.map { it.name },
    )
    assertEquals(listOf(1, 2, 3, 4), HardwareReason.entries.map { it.code })
    assertNull(HardwareReason.fromCode(0))
    assertEquals(HardwareReason.NPU_BUSY, HardwareReason.fromCode(1))
    assertEquals(HardwareReason.APP_REQUEST, HardwareReason.fromCode(4))
  }

  @Test
  fun exceptionOptionsModelInfoResultAndEventShapes() {
    val cause = IllegalStateException("root")
    val ex = SirenException(ErrorKind.NPU_BUSY, true, "busy detail", cause)
    assertEquals(ErrorKind.NPU_BUSY, ex.kind)
    assertTrue(ex.retryable)
    assertEquals("busy detail", ex.detail)
    assertEquals(cause, ex.cause)
    assertNull(ex.partialResult)

    val ctor = SirenException::class.java.getConstructor(
      ErrorKind::class.java,
      Boolean::class.javaPrimitiveType,
      String::class.java,
      Throwable::class.java,
    )
    assertNotNull(ctor)

    val opts = SirenOptions()
    assertEquals(Route.AUTO, opts.route)
    assertEquals(0, opts.threads)
    assertTrue(opts.lowPriority)
    assertEquals(1000, opts.npuWaitMs)
    assertEquals(emptySet<Route>(), opts.skipRoutes)
    assertTrue(opts.wakeLock)

    val speakOpts = SpeakOptions()
    assertEquals(Route.AUTO, speakOpts.route)

    val modelFields = ModelInfo::class.java.declaredFields.map { it.name }.toSet()
    assertTrue(modelFields.containsAll(listOf("id", "name", "family", "license", "memoryBytes")))

    val resultFields = SpeakResult::class.java.declaredFields.map { it.name }.toSet()
    assertTrue(
      resultFields.containsAll(
        listOf(
          "job",
          "route",
          "fellBack",
          "fallbackReason",
          "hardwareWaitMs",
          "firstOutputMs",
          "totalMs",
          "stopped",
        ),
      ),
    )

    val ev = HardwareEvent(HardwareEventType.FELL_BACK, Route.GPU, HardwareReason.NPU_BUSY, 12.5, 42L)
    assertEquals(HardwareEventType.FELL_BACK, ev.type)
    assertEquals(Route.GPU, ev.route)
    assertEquals(HardwareReason.NPU_BUSY, ev.reason)
    assertEquals(12.5, ev.waitedMs, 1e-9)
    assertEquals(42L, ev.job)
    assertEquals(ev, HardwareEvent(HardwareEventType.FELL_BACK, Route.GPU, HardwareReason.NPU_BUSY, 12.5, 42L))
  }

  @Test
  fun sirenAndNativeCoreMethodSignatures() {
    assertTrue(AutoCloseable::class.java.isAssignableFrom(Siren::class.java))

    val companionClass = Siren.Companion::class.java
    assertNotNull(companionClass.getMethod("load", Context::class.java, File::class.java, SirenOptions::class.java))
    assertNotNull(companionClass.getMethod("verifyModel", File::class.java))
    assertNotNull(companionClass.getMethod("isSupported", Context::class.java, Route::class.java))
    assertNotNull(companionClass.getMethod("setLogger", LogListener::class.java))

    val sirenClass = Siren::class.java
    assertNotNull(sirenClass.getMethod("speak", String::class.java, SpeakOptions::class.java, SpeakListener::class.java))
    assertNotNull(sirenClass.getMethod("prepare", Route::class.java))
    assertNotNull(sirenClass.getMethod("memoryBytes", Route::class.java))
    assertNotNull(sirenClass.getMethod("getModel"))
    assertNotNull(sirenClass.getMethod("getRoute"))
    assertNotNull(sirenClass.getMethod("cancel", Long::class.javaPrimitiveType))
    assertNotNull(sirenClass.getMethod("yieldHardware", Int::class.javaPrimitiveType))
    assertNotNull(sirenClass.getMethod("resumeHardware"))
    assertNotNull(sirenClass.getMethod("isHardwareYielded"))
    assertNotNull(sirenClass.getMethod("getHardwareListener"))
    assertNotNull(sirenClass.getMethod("setHardwareListener", HardwareListener::class.java))
    assertNotNull(sirenClass.getMethod("close"))

    val nativeMethods = NativeCore::class.java.declaredMethods
      .filter { Modifier.isNative(it.modifiers) }
      .map { it.name }
      .toSet()
    val expectedNative = setOf(
      "abiVersion",
      "statusName",
      "lastError",
      "supportsFamily",
      "verifyModel",
      "probeNpuArch",
      "isSupportedNpuArch",
      "probeGpu",
      "setLogger",
      "load",
      "unload",
      "activeRoute",
      "isHardwareYielded",
      "getModelInfo",
      "voiceAt",
      "speak",
      "prepare",
      "memoryBytes",
      "cancel",
      "yieldHardware",
      "resumeHardware",
      "setHardwareListener",
    )
    assertEquals(expectedNative, nativeMethods)
  }

  private class StubDspAssetSource(private val skelPresent: Boolean) : DspAssetSource {
    override fun hasSkel(): Boolean = skelPresent
    override fun expectedSha256(): String? = null
    override fun openSkel(): java.io.InputStream? = null
  }

  @Test
  fun isSupportedInternalCoversAllRoutes() {
    val fakeDspDir = File("fake-dsp-dir")

    // AUTO and CPU always return true and never probe GPU or NPU.
    var gpuCalls = 0
    var npuCalls = 0
    val autoCpuEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = StubDspAssetSource(skelPresent = false),
      probeGpu = {
        gpuCalls++
        false
      },
      probeNpuArch = {
        npuCalls++
        75
      },
      isSupportedNpuArch = { true },
    )
    assertTrue(Siren.isSupportedInternal(Route.AUTO, autoCpuEnv))
    assertTrue(Siren.isSupportedInternal(Route.CPU, autoCpuEnv))
    assertEquals(0, gpuCalls)
    assertEquals(0, npuCalls)

    // GPU delegates to probeGpu and never probes NPU.
    for (gpuSupported in listOf(true, false)) {
      var localGpuCalls = 0
      var localNpuCalls = 0
      val gpuEnv = SirenHostEnv(
        dspLibDir = fakeDspDir,
        probeGpu = {
          localGpuCalls++
          gpuSupported
        },
        probeNpuArch = {
          localNpuCalls++
          75
        },
      )
      assertEquals(gpuSupported, Siren.isSupportedInternal(Route.GPU, gpuEnv))
      assertEquals(1, localGpuCalls)
      assertEquals(0, localNpuCalls)
    }

    // NPU requires non-zero arch, supported arch, and packaged skeleton.
    val observedDirs = mutableListOf<File?>()
    val npuOkEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = StubDspAssetSource(skelPresent = true),
      probeNpuArch = { dir ->
        observedDirs.add(dir)
        75
      },
      isSupportedNpuArch = { arch -> arch == 75 },
    )
    assertTrue(Siren.isSupportedInternal(Route.NPU, npuOkEnv))
    assertEquals(listOf<File?>(fakeDspDir), observedDirs)

    val npuZeroArchEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = StubDspAssetSource(skelPresent = true),
      probeNpuArch = { 0 },
      isSupportedNpuArch = { true },
    )
    assertFalse(Siren.isSupportedInternal(Route.NPU, npuZeroArchEnv))

    val npuUnsupportedArchEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = StubDspAssetSource(skelPresent = true),
      probeNpuArch = { 73 },
      isSupportedNpuArch = { arch -> arch == 75 },
    )
    assertFalse(Siren.isSupportedInternal(Route.NPU, npuUnsupportedArchEnv))

    val npuMissingSkelEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = StubDspAssetSource(skelPresent = false),
      probeNpuArch = { 75 },
      isSupportedNpuArch = { arch -> arch == 75 },
    )
    assertFalse(Siren.isSupportedInternal(Route.NPU, npuMissingSkelEnv))

    val npuNullAssetSourceEnv = SirenHostEnv(
      dspLibDir = fakeDspDir,
      dspAssetSource = null,
      probeNpuArch = { 75 },
      isSupportedNpuArch = { arch -> arch == 75 },
    )
    assertFalse(Siren.isSupportedInternal(Route.NPU, npuNullAssetSourceEnv))
  }

  @Test
  fun liveJniHardwareListenerReassignsSelfToNullWithoutDeadlock() {
    assumeTrue("siren.native.library not configured", hasNativeLibrary())

    val dir = FakeModelFixture.create()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        val reassigned = CountDownLatch(1)
        val callbackError = AtomicReference<Throwable?>()
        val calls = AtomicInteger(0)
        siren.hardwareListener = HardwareListener { _ ->
          if (calls.incrementAndGet() == 1) {
            try {
              siren.hardwareListener = null
            } catch (t: Throwable) {
              callbackError.set(t)
            } finally {
              reassigned.countDown()
            }
          }
        }
        assertTrue(siren.yieldHardware(1000))
        assertTrue(
          "hardwareListener callback must reassign itself to null without deadlocking",
          reassigned.await(5, TimeUnit.SECONDS),
        )
        assertNull("unexpected error reassigning hardwareListener inside callback", callbackError.get())
        assertNull(siren.hardwareListener)
        siren.resumeHardware()
        assertFalse(siren.isHardwareYielded)
        Thread.sleep(50L)
        assertEquals("cleared listener must not receive further events", 1, calls.get())
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun liveJniSetLoggerReentrantDoesNotDeadlock() {
    assumeTrue("siren.native.library not configured", hasNativeLibrary())

    val firstInvoked = CountDownLatch(1)
    val reentrantDone = CountDownLatch(1)
    val callbackError = AtomicReference<Throwable?>()
    val reentered = AtomicBoolean(false)
    val dir = FakeModelFixture.create()
    val worker = Thread({
      Siren.setLogger(LogListener { _, _ ->
        if (reentered.compareAndSet(false, true)) {
          firstInvoked.countDown()
          try {
            Siren.setLogger(null)
          } catch (t: Throwable) {
            callbackError.set(t)
          } finally {
            reentrantDone.countDown()
          }
        }
      })
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        siren.speak("logger reentrancy check") { true }
      }
    }, "siren-reentrant-logger-test").apply { isDaemon = true }
    try {
      worker.start()
      assertTrue("first log callback must fire", firstInvoked.await(5, TimeUnit.SECONDS))
      assertTrue(
        "re-entrant setLogger must complete without deadlocking",
        reentrantDone.await(5, TimeUnit.SECONDS),
      )
      worker.join(5_000)
      assertFalse("worker thread must finish without deadlocking", worker.isAlive)
      assertNull("unexpected error from re-entrant setLogger", callbackError.get())
    } finally {
      if (!worker.isAlive) {
        Siren.setLogger(null)
      }
      dir.deleteRecursively()
    }
  }

  @Test
  fun liveJniPrepareAndMemoryBytesContract() {
    assumeTrue("siren.native.library not configured", hasNativeLibrary())

    val dir = FakeModelFixture.create()
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.AUTO)).use { siren ->
        val npuPrepareErr = try {
          siren.prepare(Route.NPU)
          null
        } catch (e: SirenException) {
          e
        }
        assertNotNull("prepare(Route.NPU) must throw SirenException", npuPrepareErr)
        assertEquals(ErrorKind.INVALID_USE, npuPrepareErr!!.kind)

        siren.prepare(Route.AUTO)
        assertEquals(siren.model.memoryBytes, siren.memoryBytes(Route.AUTO))
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun liveJniContractLoggerEventsYieldAndCancel() {
    assumeTrue("siren.native.library not configured", hasNativeLibrary())

    val logs = Collections.synchronizedList(mutableListOf<Pair<LogLevel, String>>())
    val logCalls = AtomicInteger(0)
    Siren.setLogger(LogListener { level, message ->
      logs.add(level to message)
      if (logCalls.incrementAndGet() == 1) {
        throw RuntimeException("logger exception must not break native")
      }
    })

    val dir = FakeModelFixture.create(stepDelayMs = 25L)
    try {
      Siren.loadInternal(dir, SirenOptions(route = Route.CPU)).use { siren ->
        assertTrue(siren.model.memoryBytes >= 0L)

        // 1. speak with listener = null succeeds cleanly.
        val nullListenerRes = siren.speak("null listener contract check")
        assertFalse(nullListenerRes.stopped)
        assertTrue(nullListenerRes.samples > 0L)
        assertTrue(nullListenerRes.firstOutputMs >= 0.0)

        // 2. SpeakListener returning false returns stopped = true without throwing.
        val stoppedRes = siren.speak("one two three four five") { _ -> false }
        assertTrue(stoppedRes.stopped)

        // 3. HardwareListener receives YIELDED & RESUMED; slow and throwing listener never breaks jobs.
        val events = Collections.synchronizedList(mutableListOf<HardwareEvent>())
        val firstYielded = CountDownLatch(1)
        val resumedAfterThrow = CountDownLatch(1)
        val listenerCalls = AtomicInteger(0)
        val listener = HardwareListener { event ->
          events.add(event)
          val n = listenerCalls.incrementAndGet()
          if (event.type == HardwareEventType.YIELDED) {
            firstYielded.countDown()
          }
          if (event.type == HardwareEventType.RESUMED && n >= 2) {
            resumedAfterThrow.countDown()
          }
          if (n == 1) {
            Thread.sleep(60L)
            throw IllegalStateException("throwing hardware listener")
          }
        }
        siren.hardwareListener = listener
        assertEquals(listener, siren.hardwareListener)

        val speakStart = System.nanoTime()
        assertTrue(siren.yieldHardware(1000))
        assertTrue(siren.isHardwareYielded)
        siren.resumeHardware()
        assertFalse(siren.isHardwareYielded)
        val afterToggle = siren.speak("fast speak after listener throw") { true }
        val elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - speakStart)
        assertTrue(afterToggle.samples > 0L)
        assertTrue("waiting for YIELDED event", firstYielded.await(5, TimeUnit.SECONDS))
        assertTrue("waiting for RESUMED event", resumedAfterThrow.await(5, TimeUnit.SECONDS))
        assertTrue("expected non-negative elapsed time", elapsedMs >= 0L)

        // 4. Inside SpeakListener: yieldHardware(100) throws INVALID_USE, yieldHardware(0) returns false
        //    and emits YIELDED, resumeHardware() succeeds immediately without blocking.
        val yieldZeroEvents = CountDownLatch(1)
        val invalidUseThrown = AtomicBoolean(false)
        val yieldZeroReturnedFalse = AtomicBoolean(false)
        val resumedInCallback = AtomicBoolean(false)
        val yieldedTypes = Collections.synchronizedList(mutableListOf<HardwareEventType>())
        siren.hardwareListener = HardwareListener { ev ->
          yieldedTypes.add(ev.type)
          if (ev.type == HardwareEventType.YIELDED) {
            yieldZeroEvents.countDown()
          }
        }

        val callbackCount = AtomicInteger(0)
        val unpauser = Thread {
          if (yieldZeroEvents.await(5, TimeUnit.SECONDS)) {
            siren.resumeHardware()
          }
        }
        unpauser.start()
        val cbRes = siren.speak("one two three four five") { _ ->
          when (callbackCount.incrementAndGet()) {
            1 -> {
              try {
                siren.yieldHardware(100)
              } catch (e: SirenException) {
                invalidUseThrown.set(e.kind == ErrorKind.INVALID_USE)
              }
              yieldZeroReturnedFalse.set(!siren.yieldHardware(0))
            }
            2 -> {
              siren.resumeHardware()
              resumedInCallback.set(true)
            }
          }
          true
        }
        unpauser.join(5_000)
        assertFalse("unpauser thread must finish", unpauser.isAlive)
        assertTrue(cbRes.samples > 0L)
        assertTrue("yieldHardware(100) inside SpeakListener must throw INVALID_USE", invalidUseThrown.get())
        assertTrue("yieldHardware(0) inside SpeakListener must return false", yieldZeroReturnedFalse.get())
        assertTrue("waiting for YIELDED after yieldHardware(0)", yieldZeroEvents.await(5, TimeUnit.SECONDS))
        assertTrue("resumeHardware() inside SpeakListener must succeed without blocking", resumedInCallback.get())

        // 5. cancel() with default CURRENT_JOB cancels active speech with CANCELLED.
        val inSpeak = CountDownLatch(1)
        val cancelOutcome = AtomicReference<Throwable?>()
        val speaker = Thread {
          try {
            siren.speak("one two three four five six seven eight nine ten") { _ ->
              inSpeak.countDown()
              true
            }
          } catch (t: Throwable) {
            cancelOutcome.set(t)
          }
        }
        speaker.start()
        assertTrue(inSpeak.await(5, TimeUnit.SECONDS))
        siren.cancel()
        speaker.join(5_000)
        assertFalse(speaker.isAlive)
        val err = cancelOutcome.get()
        assertTrue("expected CANCELLED from cancel(), got $err", err is SirenException && err.kind == ErrorKind.CANCELLED)
      }

      // 6. Zero events after close().
      val eventsAfterClose = AtomicInteger(0)
      val second = Siren.loadInternal(dir, SirenOptions(route = Route.CPU))
      second.hardwareListener = HardwareListener { eventsAfterClose.incrementAndGet() }
      assertTrue(second.yieldHardware(1000))
      second.close()
      val countAtClose = eventsAfterClose.get()
      Thread.sleep(100L)
      assertEquals("no hardware events may arrive after close()", countAtClose, eventsAfterClose.get())
      assertNull(second.hardwareListener)
    } finally {
      Siren.setLogger(null)
      dir.deleteRecursively()
    }
  }

  @Test
  fun liveJniSkipRoutesContract() {
    assumeTrue("siren.native.library not configured", hasNativeLibrary())

    val dir = FakeModelFixture.create(routeOrder = listOf("npu", "cpu"))
    try {
      // AUTO + skipRoutes = {GPU} succeeds on CPU.
      Siren.loadInternal(dir, SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.GPU))).use { siren ->
        assertEquals(Route.CPU, siren.route)
        val res = siren.speak("skip gpu test.") { true }
        assertEquals(Route.CPU, res.route)
        assertTrue(res.samples > 0L)
      }

      // AUTO in skipRoutes and all three routes throw INVALID_USE.
      for (bad in listOf(setOf(Route.AUTO), setOf(Route.NPU, Route.GPU, Route.CPU))) {
        val ex = try {
          Siren.loadInternal(dir, SirenOptions(route = Route.AUTO, skipRoutes = bad)).close()
          null
        } catch (e: SirenException) {
          e
        }
        assertNotNull("expected INVALID_USE for skipRoutes=$bad", ex)
        assertEquals(ErrorKind.INVALID_USE, ex!!.kind)
      }
    } finally {
      dir.deleteRecursively()
    }
  }
}
