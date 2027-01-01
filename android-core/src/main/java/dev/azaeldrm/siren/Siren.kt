// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import android.content.Context
import android.os.Build
import android.os.Looper
import java.io.File

/** Result returned by a single native load attempt. [errorKind] is `null` on success (`SIREN_OK`). */
internal data class NativeLoadAttempt(
  val errorKind: ErrorKind?,
  val handle: Long,
  val activeRoute: Route,
  val detail: String,
)

/** Injectable native loader hook (defaults to real [NativeCore.load]). */
internal fun interface NativeLoader {
  fun load(
    modelDir: File,
    route: Route,
    threads: Int,
    lowPriority: Boolean,
    npuWaitMs: Int,
    dspLibDir: File?,
    pipelineCacheDir: File?,
    skipRoutes: Int,
  ): NativeLoadAttempt
}

internal object RealNativeLoader : NativeLoader {
  override fun load(
    modelDir: File,
    route: Route,
    threads: Int,
    lowPriority: Boolean,
    npuWaitMs: Int,
    dspLibDir: File?,
    pipelineCacheDir: File?,
    skipRoutes: Int,
  ): NativeLoadAttempt {
    val handleOut = LongArray(1)
    val detailOut = arrayOfNulls<String>(1)
    val code = NativeCore.load(
      modelDirUtf8 = modelDir.path.toByteArray(Charsets.UTF_8),
      route = route.code,
      threads = threads,
      lowPriority = lowPriority,
      npuWaitMs = npuWaitMs,
      dspLibDirUtf8 = dspLibDir?.path?.toByteArray(Charsets.UTF_8),
      pipelineCacheDirUtf8 = pipelineCacheDir?.path?.toByteArray(Charsets.UTF_8),
      skipRoutes = skipRoutes,
      handleOut = handleOut,
      detailOut = detailOut,
    )
    val errorKind = if (code == 0) null else ErrorKind.fromCode(code)
    val handle = handleOut[0]
    val active = if (errorKind == null && handle != 0L) {
      Route.fromCode(NativeCore.activeRoute(handle))
    } else {
      Route.AUTO
    }
    return NativeLoadAttempt(
      errorKind = errorKind,
      handle = handle,
      activeRoute = active,
      detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(code),
    )
  }
}

/**
 * Injectable environment hooks so [Siren] runs identically on Android and host JVM tests.
 */
internal class SirenHostEnv(
  val dspLibDir: File? = null,
  val dspExtractDir: File? = null,
  val dspAssetSource: DspAssetSource? = null,
  val pipelineCacheDir: File? = null,
  val gpuGuardFile: File? = null,
  val appVersionTag: String = "host-test",
  val isMainThread: () -> Boolean = { isAndroidMainThread() },
  val probeNpuArch: (File?) -> Int = { dir -> NativeCore.probeNpuArch(dir?.path?.toByteArray(Charsets.UTF_8)) },
  val isSupportedNpuArch: (Int) -> Boolean = { arch -> NativeCore.isSupportedNpuArch(arch) },
  val probeGpu: () -> Boolean = { NativeCore.probeGpu() },
  val nativeLoader: NativeLoader = RealNativeLoader,
  val wakeLockProvider: WakeLockProvider? = null,
  val wakeLockTimeoutMs: Long = SpeakWakeLock.DEFAULT_TIMEOUT_MS,
  val wakeLockClockNanos: () -> Long = { System.nanoTime() },
)

private fun isAndroidMainThread(): Boolean {
  val mainLooper = Looper.getMainLooper() ?: return false
  return Looper.myLooper() === mainLooper
}

private fun buildAndroidVersionTag(context: Context): String {
  val versionPart = runCatching {
    val pm = context.packageManager
    val info = pm.getPackageInfo(context.packageName, 0)
    "${info.versionName ?: "0"}:${info.longVersionCode}"
  }.getOrDefault("unknown")
  val fp = runCatching { Build.FINGERPRINT }.getOrDefault("unknown")
  return "$versionPart|$fp"
}

/**
 * On-device text-to-speech engine backed by pure-Rust `libsiren.so`.
 *
 * [load] and [speak] block and must not be called on the Android main thread.
 * [cancel], [yieldHardware], [resumeHardware], [isHardwareYielded], [route], and [close] are
 * thread-safe.
 *
 * When [SirenOptions.wakeLock] is `true` (default), [speak] holds a bounded
 * `PowerManager.PARTIAL_WAKE_LOCK` only if the host app declares `android.permission.WAKE_LOCK`.
 * `android-core` itself declares no permissions. For long screen-off listening, the host app must
 * also run its own foreground service of type `mediaPlayback`.
 */
class Siren private constructor(
  initialHandle: Long,
  val model: ModelInfo,
  val voices: List<Voice>,
  private val isMainThread: () -> Boolean,
  private val gpuCrashGuard: GpuCrashGuard?,
  private val gpuGuardArmedOnOpen: Boolean,
  wakeLockEnabled: Boolean,
  wakeLockProvider: WakeLockProvider?,
  wakeLockTimeoutMs: Long,
  wakeLockClockNanos: () -> Long,
) : AutoCloseable {

  private val speakWakeLock = SpeakWakeLock(
    enabled = wakeLockEnabled,
    provider = wakeLockProvider,
    timeoutMs = wakeLockTimeoutMs,
    clockNanos = wakeLockClockNanos,
  )

  private val stateLock = Any()
  @Volatile private var hardwareListenerField: HardwareListener? = null
  private var nativeHandle: Long = initialHandle
  private var closed: Boolean = false
  private var unloaded: Boolean = false
  private var activeCalls: Int = 0
  private var activeSpeakJob: Long = 0L
  private var gpuGuardTokenHeld: Boolean = gpuGuardArmedOnOpen
  private val threadCallDepth = ThreadLocal<Int>()

  /** Route the next job will try first (unchanged by a busy fallback; updated on `NPU_DROPPED`). */
  val route: Route
    get() = withHandle("route") { h -> Route.fromCode(NativeCore.activeRoute(h)) }

  /** `true` while hardware is yielded until [resumeHardware] or [close]. */
  val isHardwareYielded: Boolean
    get() = withHandle("isHardwareYielded") { h -> NativeCore.isHardwareYielded(h) }

  /**
   * Listener notified in order on an engine-owned thread when hardware state changes.
   * No events are delivered after [close] returns.
   */
  var hardwareListener: HardwareListener?
    get() = hardwareListenerField
    set(value) {
      withHandle("hardwareListener") { h ->
        val wrapper = value?.let { listener ->
          NativeHardwareCallback { typeCode, routeCode, reasonCode, waitedMs, job ->
            val eventType = HardwareEventType.fromCode(typeCode) ?: return@NativeHardwareCallback
            val event = HardwareEvent(
              type = eventType,
              route = Route.fromCode(routeCode),
              reason = HardwareReason.fromCode(reasonCode),
              waitedMs = waitedMs,
              job = job,
            )
            runCatching { listener.onHardwareEvent(event) }
          }
        }
        hardwareListenerField = value
        NativeCore.setHardwareListener(h, wrapper)
      }
    }

  /**
   * Synthesizes [text] synchronously, invoking [listener] (if non-null) on the calling thread for
   * each PCM chunk.
   *
   * Returning `false` from [listener] ends synthesis normally with [SpeakResult.stopped] set to
   * `true`. Calling [cancel] throws [SirenException] with [ErrorKind.CANCELLED].
   *
   * Throws [SirenException] with [ErrorKind.INVALID_USE] if called on the main thread, after
   * [close], or with an out-of-range job id.
   */
  fun speak(
    text: String,
    options: SpeakOptions = SpeakOptions(),
    listener: SpeakListener? = null,
  ): SpeakResult {
    if (isMainThread()) {
      throw SirenException(ErrorKind.INVALID_USE, false, "Siren.speak must not be called on the main thread")
    }
    if (options.job <= 0L || options.job > MAX_JOB_ID) {
      throw SirenException(ErrorKind.INVALID_USE, false, "job must be in 1..2^53-1")
    }
    val indexMap = Utf8IndexMap.build(text)
    val voiceBytes = options.voice?.toByteArray(Charsets.UTF_8)
    val intsOut = IntArray(6)
    val longsOut = LongArray(3)
    val doublesOut = DoubleArray(4)
    val detailOut = arrayOfNulls<String>(1)

    val handle = enterSpeak(options.job)
    var wakeToken = false
    try {
      wakeToken = speakWakeLock.onSpeakEnter()
      val callback = listener?.let { userListener ->
        NativeAudioCallback { samples, sampleRate, textStartByte, textEndByte, segment, segmentEnd ->
          speakWakeLock.onSpeakChunk()
          val chunk = AudioChunk(
            samples = samples,
            sampleRate = sampleRate,
            textStart = indexMap.byteToChar(textStartByte),
            textEnd = indexMap.byteToChar(textEndByte),
            segment = segment,
            segmentEnd = segmentEnd,
          )
          val keepGoing = userListener.onAudio(chunk)
          speakWakeLock.onSpeakChunkDone()
          keepGoing
        }
      }
      val statusCode = NativeCore.speak(
        handle = handle,
        textUtf8 = indexMap.utf8Bytes,
        voiceUtf8 = voiceBytes,
        speed = options.speed,
        job = options.job,
        route = options.route.code,
        pronunciationRules = options.pronunciationRules,
        callback = callback,
        intsOut = intsOut,
        longsOut = longsOut,
        doublesOut = doublesOut,
        detailOut = detailOut,
      )
      val result = SpeakResult(
        job = longsOut[0],
        route = Route.fromCode(intsOut[0]),
        fellBack = intsOut[1] != 0,
        fallbackReason = HardwareReason.fromCode(intsOut[2]),
        hardwareWaitMs = doublesOut[0],
        firstOutputMs = doublesOut[1],
        totalMs = doublesOut[2],
        stopped = intsOut[3] != 0,
        fallbacks = intsOut[4],
        unknownSymbols = intsOut[5],
        textDone = indexMap.byteToChar(longsOut[1].coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()),
        samples = longsOut[2],
        cpuMs = doublesOut[3],
      )
      if (statusCode != 0) {
        val kind = ErrorKind.fromCode(statusCode)
        // Do not disarm the GPU crash guard on ENGINE_BUSY: another thread still owns the active GPU call.
        if (kind != ErrorKind.ENGINE_BUSY && consumeGpuGuardToken()) {
          gpuCrashGuard?.onCleanExitWithoutGpuCrash()
        }
        val detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(statusCode)
        throw SirenException(kind, kind.retryable, detail, cause = null, partialResult = result)
      }
      if (consumeGpuGuardToken()) {
        if (result.route == Route.GPU) {
          gpuCrashGuard?.onGpuSuccess()
        } else {
          gpuCrashGuard?.onCleanExitWithoutGpuCrash()
        }
      }
      return result
    } finally {
      if (wakeToken) {
        speakWakeLock.onSpeakExit()
      }
      exitSpeak(options.job)
    }
  }

  /**
   * Preloads a secondary copy on [route] (`GPU` or `CPU`) so the first per-job [speak] call on
   * that route pays no load cost, or drops any extra copy when [route] is [Route.AUTO].
   *
   * Blocks and must not be called on the Android main thread. Fails with [ErrorKind.INVALID_USE]
   * for [Route.NPU] or a mismatched fixed load route, and [ErrorKind.ENGINE_BUSY] while a [speak]
   * job is running.
   */
  fun prepare(route: Route) {
    if (isMainThread()) {
      throw SirenException(
        ErrorKind.INVALID_USE,
        false,
        "Siren.prepare must not be called on the main thread",
      )
    }
    withHandle("prepare") { h ->
      val detailOut = arrayOfNulls<String>(1)
      val code = NativeCore.prepare(h, route.code, detailOut)
      if (code != 0) {
        val kind = ErrorKind.fromCode(code)
        val detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(code)
        throw SirenException(kind, kind.retryable, detail)
      }
    }
  }

  /**
   * Rough load-peak RAM in bytes for one copy of this model on [route], whether currently loaded
   * or not (`0L` if unknown). Reports the peak reached at load (including shared NPU/GPU buffers),
   * rather than the lower settled RSS after speech, so apps can decide what fits in memory.
   * [Route.AUTO] returns the load route's figure, matching [ModelInfo.memoryBytes].
   */
  fun memoryBytes(route: Route): Long = withHandle("memoryBytes") { h ->
    NativeCore.memoryBytes(h, route.code)
  }

  /**
   * Cancels the active or pending synthesis job matching [job], or the current job when
   * [job] is [CURRENT_JOB]. Safe to call from any thread and when idle or closed.
   */
  fun cancel(job: Long = CURRENT_JOB) {
    val handle = synchronized(stateLock) {
      if (closed || nativeHandle == 0L) return
      activeCalls++
      nativeHandle
    }
    pushThreadCall()
    try {
      NativeCore.cancel(handle, job)
    } finally {
      popThreadCall()
      exitCall()
    }
  }

  /**
   * Requests that hardware accelerators be yielded at the next safe point, waiting up to
   * [timeoutMs] milliseconds.
   *
   * `timeoutMs = 0` requests yield without waiting and is the only form allowed inside
   * [SpeakListener.onAudio]. Returns `true` when hardware is free, `false` if [timeoutMs] elapsed
   * (the request remains in force and `YIELDED` follows when it completes).
   */
  fun yieldHardware(timeoutMs: Int = 1000): Boolean = withHandle("yieldHardware") { h ->
    val detailOut = arrayOfNulls<String>(1)
    val code = NativeCore.yieldHardware(h, timeoutMs, detailOut)
    when {
      code == 0 -> {
        speakWakeLock.onYieldHardware()
        true
      }
      code == ErrorKind.TIMEOUT.code -> {
        speakWakeLock.onYieldHardwareTimeout()
        false
      }
      else -> {
        val kind = ErrorKind.fromCode(code)
        val detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(code)
        throw SirenException(kind, kind.retryable, detail)
      }
    }
  }

  /**
   * Clears any active yield request so paused or waiting [speak] calls may acquire hardware and
   * continue. Never blocks and may be called from any thread (including inside [SpeakListener]).
   */
  fun resumeHardware() = withHandle("resumeHardware") { h ->
    val detailOut = arrayOfNulls<String>(1)
    val code = NativeCore.resumeHardware(h, detailOut)
    if (code != 0) {
      val kind = ErrorKind.fromCode(code)
      val detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(code)
      throw SirenException(kind, kind.retryable, detail)
    }
    speakWakeLock.onResume()
  }

  /**
   * Cancels any active speech, waits for in-flight native calls and hardware events to drain, and
   * frees the engine. Idempotent and safe to call while another thread is inside [speak].
   *
   * Throws [SirenException] with [ErrorKind.INVALID_USE] if called synchronously from inside a
   * [SpeakListener] callback or another active [Siren] call on the same thread.
   */
  override fun close() {
    if ((threadCallDepth.get() ?: 0) > 0) {
      throw SirenException(
        ErrorKind.INVALID_USE,
        false,
        "Siren.close() cannot be called from inside an active Siren call or SpeakListener callback",
      )
    }
    val handleToUnload: Long
    var interrupted = false
    try {
      synchronized(stateLock) {
        if (closed) {
          while (!unloaded) {
            try {
              (stateLock as Object).wait(20L)
            } catch (_: InterruptedException) {
              interrupted = true
            }
          }
          return
        }
        closed = true
        handleToUnload = nativeHandle
        if (handleToUnload == 0L) {
          hardwareListenerField = null
          unloaded = true
          (stateLock as Object).notifyAll()
        }
      }
      speakWakeLock.onClose()
      if (handleToUnload == 0L) {
        return
      }

      try {
        while (true) {
          val jobToCancel: Long
          synchronized(stateLock) {
            if (activeCalls == 0) {
              nativeHandle = 0L
              break
            }
            jobToCancel = activeSpeakJob
          }
          if (jobToCancel != 0L) {
            NativeCore.cancel(handleToUnload, jobToCancel)
          }
          synchronized(stateLock) {
            if (activeCalls > 0) {
              try {
                (stateLock as Object).wait(20L)
              } catch (_: InterruptedException) {
                interrupted = true
              }
            }
          }
        }
        NativeCore.unload(handleToUnload)
        hardwareListenerField = null
      } finally {
        speakWakeLock.onClose()
        if (consumeGpuGuardToken()) {
          gpuCrashGuard?.onCleanExitWithoutGpuCrash()
        }
        synchronized(stateLock) {
          unloaded = true
          (stateLock as Object).notifyAll()
        }
      }
    } finally {
      if (interrupted) {
        Thread.currentThread().interrupt()
      }
    }
  }

  private fun consumeGpuGuardToken(): Boolean = synchronized(stateLock) {
    if (!gpuGuardTokenHeld) {
      false
    } else {
      gpuGuardTokenHeld = false
      true
    }
  }

  private fun pushThreadCall() {
    threadCallDepth.set((threadCallDepth.get() ?: 0) + 1)
  }

  private fun popThreadCall() {
    val next = (threadCallDepth.get() ?: 1) - 1
    if (next <= 0) {
      threadCallDepth.remove()
    } else {
      threadCallDepth.set(next)
    }
  }

  private fun enterSpeak(job: Long): Long {
    val handle = synchronized(stateLock) {
      if (closed || nativeHandle == 0L) {
        throw SirenException(ErrorKind.INVALID_USE, false, "Siren engine is closed")
      }
      activeCalls++
      if (activeSpeakJob == 0L) {
        activeSpeakJob = job
      }
      nativeHandle
    }
    pushThreadCall()
    return handle
  }

  private fun exitSpeak(job: Long) {
    popThreadCall()
    synchronized(stateLock) {
      if (activeSpeakJob == job) {
        activeSpeakJob = 0L
      }
      activeCalls--
      if (closed && activeCalls == 0) {
        (stateLock as Object).notifyAll()
      }
    }
  }

  private inline fun <T> withHandle(op: String, block: (Long) -> T): T {
    val handle = synchronized(stateLock) {
      if (closed || nativeHandle == 0L) {
        throw SirenException(ErrorKind.INVALID_USE, false, "Siren.$op called on closed engine")
      }
      activeCalls++
      nativeHandle
    }
    pushThreadCall()
    return try {
      block(handle)
    } finally {
      popThreadCall()
      exitCall()
    }
  }

  private fun exitCall() {
    synchronized(stateLock) {
      activeCalls--
      if (closed && activeCalls == 0) {
        (stateLock as Object).notifyAll()
      }
    }
  }

  companion object {
    /** Sentinel job id passed to [cancel] meaning the currently active job. */
    const val CURRENT_JOB: Long = 0L

    /** Returns the native C ABI version (`SIREN_ABI_VERSION`). */
    fun abiVersion(): Int = NativeCore.abiVersion()

    /** Returns `true` if the named model family is compiled into this library. */
    fun supportsFamily(family: String): Boolean =
      NativeCore.supportsFamily(family.toByteArray(Charsets.UTF_8))

    /**
     * Installs a process-wide log listener, or passes `null` to restore the default Android logcat
     * sink (tag `"Siren"`). Log messages never contain spoken text or phonemes.
     */
    fun setLogger(logger: LogListener?) {
      if (logger == null) {
        NativeCore.setLogger(null)
      } else {
        NativeCore.setLogger(
          NativeLogCallback { level, message ->
            runCatching { logger.onLog(LogLevel.fromCode(level), message) }
          },
        )
      }
    }

    /** Returns `true` when [route] can be used on this device with this build. */
    fun isSupported(context: Context, route: Route): Boolean {
      val appCtx = context.applicationContext ?: context
      val env = SirenHostEnv(dspAssetSource = AndroidDspAssetSource(appCtx.assets))
      return isSupportedInternal(route, env)
    }

    internal fun isSupportedInternal(route: Route, env: SirenHostEnv): Boolean = when (route) {
      Route.CPU, Route.AUTO -> true
      Route.GPU -> env.probeGpu()
      Route.NPU -> {
        val arch = env.probeNpuArch(env.dspLibDir)
        arch != 0 && env.isSupportedNpuArch(arch) &&
          (env.dspAssetSource?.let { DspAssets.hasPackagedSkel(it) } == true)
      }
    }

    /** Verifies SHA-256 checksums of every file declared in [model]/siren.json. */
    fun verifyModel(model: File) {
      val detailOut = arrayOfNulls<String>(1)
      val code = NativeCore.verifyModel(model.path.toByteArray(Charsets.UTF_8), detailOut)
      if (code != 0) {
        val kind = ErrorKind.fromCode(code)
        val detail = detailOut[0].takeUnless { it.isNullOrEmpty() } ?: NativeCore.statusName(code)
        throw SirenException(kind, kind.retryable, detail)
      }
    }

    /**
     * Loads a model package from [model]. Blocks and must not be called on the main thread.
     *
     * Automatically unpacks `libsiren-htp-v75.so` on supported Hexagon v75 phones, supplies a
     * private GPU shader cache folder, and enforces the GPU crash guard for [Route.AUTO].
     */
    fun load(
      context: Context,
      model: File,
      options: SirenOptions = SirenOptions(),
    ): Siren {
      val appCtx = context.applicationContext ?: context
      val privateRoot = appCtx.noBackupFilesDir ?: appCtx.filesDir
      val env = SirenHostEnv(
        dspExtractDir = File(appCtx.filesDir, "siren-dsp"),
        dspAssetSource = AndroidDspAssetSource(appCtx.assets),
        pipelineCacheDir = File(appCtx.cacheDir, "siren-pipeline-cache"),
        gpuGuardFile = File(privateRoot, "siren-gpu-guard"),
        appVersionTag = buildAndroidVersionTag(appCtx),
        isMainThread = { isAndroidMainThread() },
        wakeLockProvider = AndroidWakeLockProvider(appCtx),
      )
      return loadInternal(model, options, env)
    }

    internal fun loadInternal(
      model: File,
      options: SirenOptions = SirenOptions(),
      env: SirenHostEnv = SirenHostEnv(isMainThread = { false }),
    ): Siren {
      if (env.isMainThread()) {
        throw SirenException(ErrorKind.INVALID_USE, false, "Siren.load must not be called on the main thread")
      }

      val allSkipRoutesMask =
        NativeCore.SKIP_ROUTE_NPU or NativeCore.SKIP_ROUTE_GPU or NativeCore.SKIP_ROUTE_CPU
      val appSkipMask = if (options.route == Route.AUTO) {
        if (Route.AUTO in options.skipRoutes) {
          throw SirenException(
            ErrorKind.INVALID_USE,
            false,
            "skipRoutes must not contain Route.AUTO",
          )
        }
        var mask = 0
        for (r in options.skipRoutes) {
          mask = mask or when (r) {
            Route.NPU -> NativeCore.SKIP_ROUTE_NPU
            Route.GPU -> NativeCore.SKIP_ROUTE_GPU
            Route.CPU -> NativeCore.SKIP_ROUTE_CPU
            Route.AUTO -> 0
          }
        }
        if (mask == allSkipRoutesMask) {
          throw SirenException(
            ErrorKind.INVALID_USE,
            false,
            "skipRoutes must not skip all routes",
          )
        }
        mask
      } else {
        0
      }

      val gpuGuard = env.gpuGuardFile?.let { GpuCrashGuard.forFile(it, env.appVersionTag) }
      val gpuDisabledForAuto = options.route == Route.AUTO && (gpuGuard?.isDisabled() == true)
      val skipRoutesMask = if (options.route == Route.AUTO) {
        appSkipMask or (if (gpuDisabledForAuto) NativeCore.SKIP_ROUTE_GPU else 0)
      } else {
        0
      }
      if (options.route == Route.AUTO && skipRoutesMask == allSkipRoutesMask) {
        throw SirenException(
          ErrorKind.HARDWARE_FAILED,
          false,
          "all allowed routes unavailable: GPU disabled by crash guard",
        )
      }

      val npuAllowed = options.route == Route.NPU ||
        (options.route == Route.AUTO && (appSkipMask and NativeCore.SKIP_ROUTE_NPU) == 0)
      val (resolvedDspDir, _) = if (npuAllowed) {
        prepareDspDir(options.route, env)
      } else {
        Pair(null, false)
      }

      val gpuSkippedForAuto = (skipRoutesMask and NativeCore.SKIP_ROUTE_GPU) != 0
      val armGpuGuard = gpuGuard != null &&
        ((options.route == Route.AUTO && !gpuSkippedForAuto) || options.route == Route.GPU)
      if (armGpuGuard) {
        gpuGuard.beforeGpuTry()
      }

      val attempt = env.nativeLoader.load(
        modelDir = model,
        route = options.route,
        threads = options.threads,
        lowPriority = options.lowPriority,
        npuWaitMs = options.npuWaitMs,
        dspLibDir = if (npuAllowed) resolvedDspDir else null,
        pipelineCacheDir = env.pipelineCacheDir,
        skipRoutes = skipRoutesMask,
      )
      if (attempt.errorKind != null || attempt.handle == 0L) {
        if (attempt.handle != 0L) {
          NativeCore.unload(attempt.handle)
        }
        if (armGpuGuard) {
          gpuGuard.onCleanExitWithoutGpuCrash()
        }
        val kind = attempt.errorKind ?: ErrorKind.INTERNAL
        throw SirenException(kind, kind.retryable, attempt.detail)
      }
      val winner = attempt

      val keepGpuGuardArmed = armGpuGuard && winner.activeRoute == Route.GPU
      if (armGpuGuard && !keepGpuGuardArmed) {
        // Load succeeded on NPU or CPU without using GPU: remove marker immediately.
        gpuGuard.onCleanExitWithoutGpuCrash()
      }

      return try {
        val modelInfo = readModelInfo(winner.handle)
        val voices = readVoices(winner.handle, modelInfo.voiceCount)
        Siren(
          initialHandle = winner.handle,
          model = modelInfo,
          voices = voices,
          isMainThread = env.isMainThread,
          gpuCrashGuard = gpuGuard,
          gpuGuardArmedOnOpen = keepGpuGuardArmed,
          wakeLockEnabled = options.wakeLock,
          wakeLockProvider = env.wakeLockProvider,
          wakeLockTimeoutMs = env.wakeLockTimeoutMs,
          wakeLockClockNanos = env.wakeLockClockNanos,
        )
      } catch (t: Throwable) {
        if (keepGpuGuardArmed) {
          gpuGuard.onCleanExitWithoutGpuCrash()
        }
        NativeCore.unload(winner.handle)
        throw t
      }
    }

    private fun prepareDspDir(route: Route, env: SirenHostEnv): Pair<File?, Boolean> {
      if (route != Route.AUTO && route != Route.NPU) {
        return Pair(null, false)
      }
      val arch = env.probeNpuArch(env.dspLibDir)
      if (arch == 0) {
        // Phone lacks libcdsprpc.so / NPU: skip extraction completely.
        return Pair(null, false)
      }
      if (!env.isSupportedNpuArch(arch)) {
        // Unsupported Hexagon generation (e.g. v73 or v79): skip extraction completely.
        return Pair(null, false)
      }
      if (env.dspLibDir != null) {
        return Pair(env.dspLibDir, true)
      }
      val extractDir = env.dspExtractDir ?: return Pair(null, false)
      val source = env.dspAssetSource ?: return Pair(null, false)
      return when (val res = DspAssets.ensureExtracted(extractDir, env.appVersionTag, source)) {
        is DspExtractResult.Ready -> Pair(res.dir, true)
        is DspExtractResult.NotPackaged -> {
          if (route == Route.NPU) {
            throw SirenException(ErrorKind.HARDWARE_FAILED, false, "npu: DSP library not packaged in this build")
          }
          Pair(null, false)
        }
        is DspExtractResult.Failed -> {
          if (route == Route.NPU) {
            throw SirenException(ErrorKind.HARDWARE_FAILED, false, "npu: ${res.reason}")
          }
          Pair(null, false)
        }
      }
    }

    private fun readModelInfo(handle: Long): ModelInfo {
      val strings = arrayOfNulls<String>(5)
      val ints = IntArray(2)
      val floats = FloatArray(2)
      val longs = LongArray(1)
      val code = NativeCore.getModelInfo(handle, strings, ints, floats, longs)
      if (code != 0) {
        val kind = ErrorKind.fromCode(code)
        val detail = NativeCore.lastError().ifEmpty { NativeCore.statusName(code) }
        throw SirenException(kind, kind.retryable, detail)
      }
      return ModelInfo(
        id = strings[0].orEmpty(),
        name = strings[1].orEmpty(),
        family = strings[2].orEmpty(),
        license = strings[3].orEmpty(),
        memoryBytes = longs[0],
        sampleRate = ints[0],
        minSpeed = floats[0],
        maxSpeed = floats[1],
        voiceCount = ints[1],
        defaultVoice = strings[4].orEmpty(),
      )
    }

    private fun readVoices(handle: Long, count: Int): List<Voice> {
      val out = ArrayList<Voice>(count.coerceAtLeast(0))
      val strings = arrayOfNulls<String>(3)
      for (i in 0 until count) {
        val code = NativeCore.voiceAt(handle, i, strings)
        if (code != 0) {
          val kind = ErrorKind.fromCode(code)
          val detail = NativeCore.lastError().ifEmpty { NativeCore.statusName(code) }
          throw SirenException(kind, kind.retryable, detail)
        }
        out.add(
          Voice(
            id = strings[0].orEmpty(),
            name = strings[1].orEmpty(),
            language = strings[2].orEmpty(),
          ),
        )
      }
      return out.toList()
    }
  }
}
