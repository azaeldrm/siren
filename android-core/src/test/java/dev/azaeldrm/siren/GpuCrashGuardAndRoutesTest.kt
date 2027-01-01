// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.ByteArrayInputStream
import java.io.File
import java.io.InputStream
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class GpuCrashGuardAndRoutesTest {
  private class CountingDspSource(private val payload: ByteArray) : DspAssetSource {
    val openCount = AtomicInteger(0)
    override fun hasSkel(): Boolean = true
    override fun expectedSha256(): String = FakeModelFixture.sha256Hex(payload)
    override fun openSkel(): InputStream {
      openCount.incrementAndGet()
      return ByteArrayInputStream(payload)
    }
  }

  @Test
  fun noLibcdsprpcLoadsCleanlyOnCpuWithoutUnpackingDsp() {
    val modelDir = FakeModelFixture.create(routeOrder = listOf("npu", "cpu"))
    val tmpRoot = Files.createTempDirectory("siren-nonpu-").toFile()
    try {
      val dspDir = File(tmpRoot, "siren-dsp")
      val dspSource = CountingDspSource("fake-dsp-elf".toByteArray())
      val env = SirenHostEnv(
        dspExtractDir = dspDir,
        dspAssetSource = dspSource,
        gpuGuardFile = File(tmpRoot, "siren-gpu-guard"),
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { 0 }, // No libcdsprpc.so on device
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), env).use { siren ->
        assertEquals(Route.CPU, siren.route)
        assertEquals("must not unpack DSP when libcdsprpc.so absent", 0, dspSource.openCount.get())
        val res = siren.speak("hello without npu") { true }
        assertEquals(Route.CPU, res.route)
        assertTrue(res.samples > 0)
      }
      assertFalse("marker must not remain after CPU load", File(tmpRoot, "siren-gpu-guard").exists())
    } finally {
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun otherNpuGenerationSkipsNpuWithoutUnpackingDsp() {
    val modelDir = FakeModelFixture.create(routeOrder = listOf("npu", "cpu"))
    val tmpRoot = Files.createTempDirectory("siren-v73-").toFile()
    try {
      val dspSource = CountingDspSource("fake-dsp-elf".toByteArray())
      val observedRoutes = mutableListOf<Route>()
      val observedDspDirs = mutableListOf<File?>()
      val env = SirenHostEnv(
        dspExtractDir = File(tmpRoot, "siren-dsp"),
        dspAssetSource = dspSource,
        gpuGuardFile = File(tmpRoot, "siren-gpu-guard"),
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { 73 }, // Hexagon v73 (unsupported generation)
        isSupportedNpuArch = { arch -> NativeCore.isSupportedNpuArch(arch) },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          observedRoutes.add(route)
          observedDspDirs.add(dspLibDir)
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), env).use { siren ->
        assertEquals(Route.CPU, siren.route)
        assertEquals(0, dspSource.openCount.get())
        assertEquals(listOf(Route.AUTO), observedRoutes)
        assertNull("must not supply dspLibDir on unsupported NPU generation", observedDspDirs.single())
      }
    } finally {
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun crashMarkerSkipsGpuInAutoAndResetsOnNewAppVersion() {
    val modelDir = FakeModelFixture.create(routeOrder = listOf("npu", "cpu"))
    val tmpRoot = Files.createTempDirectory("siren-gpu-guard-").toFile()
    try {
      val markerFile = File(tmpRoot, "siren-gpu-guard")

      // 1. Simulate a driver crash in a previous process for version 0.1.0:1|fp1:
      //    beforeGpuTry() wrote the marker and the process died before onGpuSuccess().
      GpuCrashGuard.resetRegistryForTests()
      val crashedProcessGuard = GpuCrashGuard(markerFile, "0.1.0:1|fp1")
      assertFalse(crashedProcessGuard.isDisabled())
      assertTrue(crashedProcessGuard.beforeGpuTry())
      assertTrue("crash marker must exist on disk", markerFile.isFile)
      // Simulate fresh process start so Siren.loadInternal reads the leftover marker from disk.
      GpuCrashGuard.resetRegistryForTests()

      // 2. Next start with SAME app version and NO NPU: AUTO stays in engine AUTO with SKIP_ROUTE_GPU.
      val triedNoNpu = mutableListOf<Pair<Route, Int>>()
      val envNoNpu = SirenHostEnv(
        gpuGuardFile = markerFile,
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { 0 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          triedNoNpu.add(route to skipRoutes)
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), envNoNpu).use { siren ->
        assertEquals(listOf(Route.AUTO to NativeCore.SKIP_ROUTE_GPU), triedNoNpu)
        assertEquals(Route.CPU, siren.route)
      }
      assertTrue("crash marker stays intact for crashed version", markerFile.isFile)

      // 3. Next start with SAME app version and v75 NPU: AUTO stays in engine AUTO with SKIP_ROUTE_GPU
      //    and unpacked dspLibDir so the engine runs its real AUTO speed test and NPU->CPU fallback!
      val triedWithV75 = mutableListOf<Pair<Route, Int>>()
      val dspSource = CountingDspSource("v75-dsp-elf".toByteArray())
      val envWithV75 = SirenHostEnv(
        dspExtractDir = File(tmpRoot, "siren-dsp"),
        dspAssetSource = dspSource,
        gpuGuardFile = markerFile,
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { 75 },
        isSupportedNpuArch = { it == 75 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          triedWithV75.add(route to skipRoutes)
          assertNotNull("dspLibDir must be unpacked for v75 NPU", dspLibDir)
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), envWithV75).use { siren ->
        assertEquals(listOf(Route.AUTO to NativeCore.SKIP_ROUTE_GPU), triedWithV75)
        assertEquals(Route.CPU, siren.route)
      }

      // 4. Slow CPU model after GPU crash STILL hits engine AUTO's speed test (ErrorKind.HARDWARE_FAILED)!
      val slowModelDir = FakeModelFixture.create(stepDelayMs = 80L, routeOrder = listOf("npu", "cpu"))
      try {
        val envSlowAfterCrash = SirenHostEnv(
          gpuGuardFile = markerFile,
          appVersionTag = "0.1.0:1|fp1",
          isMainThread = { false },
          probeNpuArch = { 0 },
        )
        var gotKind: ErrorKind? = null
        try {
          Siren.loadInternal(slowModelDir, SirenOptions(route = Route.AUTO), envSlowAfterCrash).close()
        } catch (e: SirenException) {
          gotKind = e.kind
        }
        assertEquals(
          "AUTO after GPU crash must still run engine speed test (HARDWARE_FAILED)",
          ErrorKind.HARDWARE_FAILED,
          gotKind,
        )
      } finally {
        slowModelDir.deleteRecursively()
      }

      // 5. New app version (0.1.1:2|fp1): stale marker is ignored/cleared and AUTO has skipRoutes == 0!
      val triedNewVersion = mutableListOf<Pair<Route, Int>>()
      val envNewVersion = SirenHostEnv(
        gpuGuardFile = markerFile,
        appVersionTag = "0.1.1:2|fp1",
        isMainThread = { false },
        probeNpuArch = { 0 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          triedNewVersion.add(route to skipRoutes)
          // Verify marker is armed on disk during load!
          assertTrue("GPU guard marker must be armed during AUTO load on new version", markerFile.isFile)
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), envNewVersion).use { siren ->
        assertEquals(listOf(Route.AUTO to 0), triedNewVersion)
        assertEquals(Route.CPU, siren.route)
      }
      assertFalse("marker cleared cleanly after non-GPU load", markerFile.exists())
    } finally {
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun gpuGuardClearsMarkerAfterFirstSuccessfulGpuRunAndOnCancel() {
    val tmpRoot = Files.createTempDirectory("siren-gpu-state-").toFile()
    try {
      val marker = File(tmpRoot, "siren-gpu-guard")
      val guard = GpuCrashGuard(marker, "0.1.0:1|fp1")

      // Clean cancel restores/deletes marker without tripping disabled state.
      assertTrue(guard.beforeGpuTry())
      assertTrue(marker.isFile)
      guard.onCleanExitWithoutGpuCrash()
      assertFalse(marker.exists())
      assertFalse(GpuCrashGuard(marker, "0.1.0:1|fp1").isDisabled())

      // First successful GPU run deletes marker and marks verified (no further writes in-process).
      assertTrue(guard.beforeGpuTry())
      assertTrue(marker.isFile)
      guard.onGpuSuccess()
      assertFalse(marker.exists())
      assertTrue(guard.beforeGpuTry())
      assertFalse("verified process must not rewrite marker on subsequent calls", marker.exists())
    } finally {
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun concurrentEnginesShareGuardAndBusyOrEarlyCloseKeepsMarkerArmedUntilGpuDone() {
    val modelDir = FakeModelFixture.create(stepDelayMs = 25L)
    val tmpRoot = Files.createTempDirectory("siren-gpu-conc-").toFile()
    try {
      GpuCrashGuard.resetRegistryForTests()
      val marker = File(tmpRoot, "siren-gpu-guard")
      val observedRoutes = mutableListOf<Route>()

      // Loader that reports Route.GPU as the active route while backed by the real CPU fake handle.
      val fakeGpuEnv = SirenHostEnv(
        gpuGuardFile = marker,
        appVersionTag = "0.1.0:1|fp-conc",
        isMainThread = { false },
        probeNpuArch = { 0 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          observedRoutes.add(route)
          val real = RealNativeLoader.load(dir, Route.CPU, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
          real.copy(activeRoute = Route.GPU)
        },
      )

      // 1. Engine 1 opens on simulated GPU -> marker armed on disk.
      val engine1 = Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), fakeGpuEnv)
      assertTrue("marker must be armed while GPU engine 1 has not yet succeeded", marker.isFile)

      // 2. Engine 2 opens in the SAME process -> must NOT treat Engine 1's active marker as a crash!
      val engine2 = Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO), fakeGpuEnv)
      assertEquals(listOf(Route.AUTO, Route.AUTO), observedRoutes)
      assertTrue("marker stays armed while both engines are unverified", marker.isFile)

      // 3. Closing Engine 2 leaves marker armed because Engine 1 still holds an active GPU attempt.
      engine2.close()
      assertTrue("marker must remain armed while Engine 1 is still active", marker.isFile)

      // 4. While Engine 1 is speaking, a concurrent ENGINE_BUSY call and early close() must NOT delete the
      //    marker before Engine 1's in-flight speak drains and unloads.
      val inAudio = java.util.concurrent.CountDownLatch(1)
      val allowFinish = java.util.concurrent.CountDownLatch(1)
      val busyResult = java.util.concurrent.atomic.AtomicReference<ErrorKind?>()
      val speaker = Thread {
        try {
          engine1.speak("one two three four five six seven eight") { _ ->
            inAudio.countDown()
            allowFinish.await(5, java.util.concurrent.TimeUnit.SECONDS)
            true
          }
        } catch (_: SirenException) {
          // cancelled by close
        }
      }
      speaker.start()
      assertTrue(inAudio.await(5, java.util.concurrent.TimeUnit.SECONDS))

      // Concurrent speak hits ENGINE_BUSY -> must NOT remove crash marker!
      try {
        engine1.speak("concurrent busy") { true }
      } catch (e: SirenException) {
        busyResult.set(e.kind)
      }
      assertEquals(ErrorKind.ENGINE_BUSY, busyResult.get())
      assertTrue("ENGINE_BUSY must not disarm GPU crash guard", marker.isFile)

      // Start close() while speaker is still blocked in callback -> marker must stay until drain completes.
      val closer = Thread { engine1.close() }
      closer.start()
      Thread.sleep(60L)
      assertTrue("early close() must not delete marker before speak drains", marker.isFile)

      allowFinish.countDown()
      closer.join(5_000)
      speaker.join(5_000)
      assertFalse(closer.isAlive)
      assertFalse(speaker.isAlive)
      assertFalse("marker must be removed after Engine 1 cleanly finishes close()", marker.exists())
    } finally {
      GpuCrashGuard.resetRegistryForTests()
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun nativeSkipAllRoutesFailsClearlyAndForcedRouteIgnoresSkipMask() {
    val modelDir = FakeModelFixture.create()
    try {
      val allSkip = NativeCore.SKIP_ROUTE_NPU or NativeCore.SKIP_ROUTE_GPU or NativeCore.SKIP_ROUTE_CPU

      // AUTO skipping every route fails with INVALID_USE and clear detail.
      val failAttempt = RealNativeLoader.load(
        modelDir = modelDir,
        route = Route.AUTO,
        threads = 2,
        lowPriority = true,
        npuWaitMs = 1000,
        dspLibDir = null,
        pipelineCacheDir = null,
        skipRoutes = allSkip,
      )
      assertEquals(ErrorKind.INVALID_USE, failAttempt.errorKind)
      assertEquals(0L, failAttempt.handle)
      assertTrue(
        "expected clear skip_routes error detail, got '${failAttempt.detail}'",
        failAttempt.detail.contains("skip_routes"),
      )

      // Forced CPU ignores skipRoutes even when all bits are set.
      val forcedAttempt = RealNativeLoader.load(
        modelDir = modelDir,
        route = Route.CPU,
        threads = 2,
        lowPriority = true,
        npuWaitMs = 1000,
        dspLibDir = null,
        pipelineCacheDir = null,
        skipRoutes = allSkip,
      )
      assertNull(forcedAttempt.errorKind)
      assertEquals(Route.CPU, forcedAttempt.activeRoute)
      assertTrue(forcedAttempt.handle != 0L)
      NativeCore.unload(forcedAttempt.handle)
    } finally {
      modelDir.deleteRecursively()
    }
  }

  @Test
  fun gpuOnlyLoadSpeakCloseReloadNeverTouchesNpuAndForwardsLowPriority() {
    val modelDir = FakeModelFixture.create()
    val tmpRoot = Files.createTempDirectory("siren-gpu-only-test").toFile()
    try {
      var npuProbeCalls = 0
      val dspSource = CountingDspSource("v75-dsp-elf".toByteArray())
      val seenCalls = mutableListOf<Triple<Route, Boolean, File?>>()

      val env = SirenHostEnv(
        dspExtractDir = File(tmpRoot, "siren-dsp"),
        dspAssetSource = dspSource,
        isMainThread = { false },
        probeNpuArch = {
          npuProbeCalls++
          75
        },
        isSupportedNpuArch = {
          npuProbeCalls++
          true
        },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          seenCalls.add(Triple(route, lowPriority, dspLibDir))
          // Delegate to CPU under the hood on host machines without Vulkan while asserting
          // exact Route.GPU, lowPriority, and dspLibDir == null reached NativeLoader.
          RealNativeLoader.load(dir, Route.CPU, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )

      // Cycle 1: load(GPU, lowPriority = true) -> speak -> close.
      Siren.loadInternal(modelDir, SirenOptions(route = Route.GPU, lowPriority = true), env).use { s ->
        val res = s.speak("Hello world.", SpeakOptions()) { true }
        assertTrue(res.samples > 0L)
      }
      // Cycle 2: load(GPU, lowPriority = false) -> speak -> close.
      Siren.loadInternal(modelDir, SirenOptions(route = Route.GPU, lowPriority = false), env).use { s ->
        val res = s.speak("Hello again.", SpeakOptions()) { true }
        assertTrue(res.samples > 0L)
      }

      assertEquals("GPU-only path must never probe NPU", 0, npuProbeCalls)
      assertEquals("GPU-only path must never extract DSP assets", 0, dspSource.openCount.get())
      assertEquals(
        listOf(
          Triple(Route.GPU, true, null),
          Triple(Route.GPU, false, null),
        ),
        seenCalls,
      )
    } finally {
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }

  @Test
  fun draft14SkipRoutesAutoValidationAndCrashGuard() {
    val modelDir = FakeModelFixture.create(routeOrder = listOf("npu", "cpu"))
    val tmpRoot = Files.createTempDirectory("siren-skip-routes-d14-").toFile()
    try {
      // 1. AUTO + skipRoutes = {GPU}: passes SKIP_ROUTE_GPU and does NOT arm crash guard.
      GpuCrashGuard.resetRegistryForTests()
      val marker1 = File(tmpRoot, "guard-skip-gpu")
      var seenSkip = -1
      var npuProbes = 0
      val envSkipGpu = SirenHostEnv(
        gpuGuardFile = marker1,
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { npuProbes++; 0 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          seenSkip = skipRoutes
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.GPU)), envSkipGpu).use { s ->
        assertEquals(Route.CPU, s.route)
        assertEquals(NativeCore.SKIP_ROUTE_GPU, seenSkip)
        assertFalse("GPU crash guard must not be armed when GPU is skipped", marker1.exists())
      }

      // 2. AUTO + skipRoutes = {NPU}: passes SKIP_ROUTE_NPU, never calls probeNpuArch, dspLibDir == null.
      var npuSkipProbes = 0
      var npuSkipDspDir: File? = File("sentinel")
      var npuSkipMask = -1
      val envSkipNpu = SirenHostEnv(
        isMainThread = { false },
        probeNpuArch = { npuSkipProbes++; 75 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          npuSkipDspDir = dspLibDir
          npuSkipMask = skipRoutes
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU)), envSkipNpu).use { s ->
        assertEquals(Route.CPU, s.route)
        assertEquals(NativeCore.SKIP_ROUTE_NPU, npuSkipMask)
        assertEquals(0, npuSkipProbes)
        assertNull(npuSkipDspDir)
      }

      // 3. Route.AUTO in skipRoutes or all three routes -> INVALID_USE (0 NPU probes, 0 native loads).
      for (bad in listOf(setOf(Route.AUTO), setOf(Route.NPU, Route.GPU, Route.CPU))) {
        var probes = 0
        var loads = 0
        val envBad = SirenHostEnv(
          isMainThread = { false },
          probeNpuArch = { probes++; 75 },
          nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
            loads++
            RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
          },
        )
        val ex = try {
          Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO, skipRoutes = bad), envBad).close()
          null
        } catch (e: SirenException) {
          e
        }
        assertNotNull("expected INVALID_USE for skipRoutes=$bad", ex)
        assertEquals(ErrorKind.INVALID_USE, ex!!.kind)
        assertEquals(0, probes)
        assertEquals(0, loads)
      }

      // 4. Fixed routes (CPU, GPU, NPU) ignore skipRoutes (AUTO, all three, own route).
      for (fixedRoute in listOf(Route.CPU, Route.GPU, Route.NPU)) {
        for (mask in listOf(setOf(Route.AUTO), setOf(Route.NPU, Route.GPU, Route.CPU), setOf(fixedRoute))) {
          var seenMask = -1
          val envFixed = SirenHostEnv(
            dspLibDir = if (fixedRoute == Route.NPU) tmpRoot else null,
            isMainThread = { false },
            probeNpuArch = { 75 },
            isSupportedNpuArch = { true },
            nativeLoader = { dir, _, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
              seenMask = skipRoutes
              RealNativeLoader.load(dir, Route.CPU, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
            },
          )
          Siren.loadInternal(modelDir, SirenOptions(route = fixedRoute, skipRoutes = mask), envFixed).use {
            assertEquals("fixed $fixedRoute must ignore skipRoutes=$mask", 0, seenMask)
          }
        }
      }

      // 5. Crash guard disabled GPU + skipRoutes = {NPU} -> passes SKIP_NPU | SKIP_GPU, succeeds on CPU.
      GpuCrashGuard.resetRegistryForTests()
      val marker2 = File(tmpRoot, "guard-disabled-1")
      GpuCrashGuard(marker2, "0.1.0:1|fp1").beforeGpuTry()
      GpuCrashGuard.resetRegistryForTests()
      var comboMask = -1
      var comboProbes = 0
      val envCombo = SirenHostEnv(
        gpuGuardFile = marker2,
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { comboProbes++; 75 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          comboMask = skipRoutes
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      Siren.loadInternal(modelDir, SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU)), envCombo).use { s ->
        assertEquals(Route.CPU, s.route)
        assertEquals(NativeCore.SKIP_ROUTE_NPU or NativeCore.SKIP_ROUTE_GPU, comboMask)
        assertEquals(0, comboProbes)
      }

      // 6. Crash guard disabled GPU + skipRoutes = {NPU, CPU} -> HARDWARE_FAILED (NOT INVALID_USE,
      //    0 NPU probes, 0 native loads).
      GpuCrashGuard.resetRegistryForTests()
      val marker3 = File(tmpRoot, "guard-disabled-2")
      GpuCrashGuard(marker3, "0.1.0:1|fp1").beforeGpuTry()
      GpuCrashGuard.resetRegistryForTests()
      var exhaustedProbes = 0
      var exhaustedLoads = 0
      val envExhausted = SirenHostEnv(
        gpuGuardFile = marker3,
        appVersionTag = "0.1.0:1|fp1",
        isMainThread = { false },
        probeNpuArch = { exhaustedProbes++; 75 },
        nativeLoader = { dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes ->
          exhaustedLoads++
          RealNativeLoader.load(dir, route, threads, lowPriority, npuWaitMs, dspLibDir, cacheDir, skipRoutes)
        },
      )
      val exExhausted = try {
        Siren.loadInternal(
          modelDir,
          SirenOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU, Route.CPU)),
          envExhausted,
        ).close()
        null
      } catch (e: SirenException) {
        e
      }
      assertNotNull("expected HARDWARE_FAILED when crash guard disables last route", exExhausted)
      assertEquals(ErrorKind.HARDWARE_FAILED, exExhausted!!.kind)
      assertEquals(0, exhaustedProbes)
      assertEquals(0, exhaustedLoads)
    } finally {
      GpuCrashGuard.resetRegistryForTests()
      modelDir.deleteRecursively()
      tmpRoot.deleteRecursively()
    }
  }
}
