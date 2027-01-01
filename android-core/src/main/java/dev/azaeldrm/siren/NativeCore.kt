// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/**
 * Callback interface invoked from `Java_dev_azaeldrm_siren_NativeCore_speak`.
 * Method name and signature `([SIIIIZ)Z` are kept by `consumer-rules.pro`.
 */
internal fun interface NativeAudioCallback {
  fun onChunk(
    samples: ShortArray,
    sampleRate: Int,
    textStartByte: Int,
    textEndByte: Int,
    segment: Int,
    segmentEnd: Boolean,
  ): Boolean
}

/**
 * Callback interface invoked from `Java_dev_azaeldrm_siren_NativeCore_setHardwareListener`.
 * Method name and signature `(IIIDJ)V` are kept by `consumer-rules.pro`.
 */
internal fun interface NativeHardwareCallback {
  fun onEvent(
    type: Int,
    route: Int,
    reason: Int,
    waitedMs: Double,
    job: Long,
  )
}

/**
 * Callback interface invoked from `Java_dev_azaeldrm_siren_NativeCore_setLogger`.
 * Method name and signature `(ILjava/lang/String;)V` are kept by `consumer-rules.pro`.
 */
internal fun interface NativeLogCallback {
  fun onLog(
    level: Int,
    message: String,
  )
}

/**
 * Low-level JNI bridge into `libsiren.so`.
 *
 * On host JVM tests, set system property `siren.native.library` to the absolute path of
 * `libsiren.so`; on Android, loads `siren` via [System.loadLibrary].
 */
internal object NativeCore {
  init {
    val overridePath = System.getProperty("siren.native.library")
    if (!overridePath.isNullOrBlank()) {
      System.load(overridePath)
    } else {
      System.loadLibrary("siren")
    }
  }

  internal const val SKIP_ROUTE_NPU: Int = 1 shl 1
  internal const val SKIP_ROUTE_GPU: Int = 1 shl 2
  internal const val SKIP_ROUTE_CPU: Int = 1 shl 3

  external fun abiVersion(): Int

  external fun statusName(status: Int): String

  external fun lastError(): String

  external fun supportsFamily(familyUtf8: ByteArray): Boolean

  external fun verifyModel(modelDirUtf8: ByteArray, detailOut: Array<String?>): Int

  external fun probeNpuArch(dspLibDirUtf8: ByteArray?): Int

  external fun isSupportedNpuArch(arch: Int): Boolean

  external fun probeGpu(): Boolean

  external fun setLogger(callback: NativeLogCallback?)

  external fun load(
    modelDirUtf8: ByteArray,
    route: Int,
    threads: Int,
    lowPriority: Boolean,
    npuWaitMs: Int,
    dspLibDirUtf8: ByteArray?,
    pipelineCacheDirUtf8: ByteArray?,
    skipRoutes: Int,
    handleOut: LongArray,
    detailOut: Array<String?>,
  ): Int

  external fun unload(handle: Long)

  external fun activeRoute(handle: Long): Int

  external fun isHardwareYielded(handle: Long): Boolean

  external fun getModelInfo(
    handle: Long,
    stringsOut: Array<String?>,
    intsOut: IntArray,
    floatsOut: FloatArray,
    longsOut: LongArray,
  ): Int

  external fun voiceAt(handle: Long, index: Int, stringsOut: Array<String?>): Int

  external fun speak(
    handle: Long,
    textUtf8: ByteArray,
    voiceUtf8: ByteArray?,
    speed: Float,
    job: Long,
    route: Int,
    pronunciationRules: Boolean,
    callback: NativeAudioCallback?,
    intsOut: IntArray,
    longsOut: LongArray,
    doublesOut: DoubleArray,
    detailOut: Array<String?>,
  ): Int

  external fun prepare(handle: Long, route: Int, detailOut: Array<String?>): Int

  external fun memoryBytes(handle: Long, route: Int): Long

  external fun cancel(handle: Long, job: Long)

  external fun yieldHardware(handle: Long, timeoutMs: Int, detailOut: Array<String?>): Int

  external fun resumeHardware(handle: Long, detailOut: Array<String?>): Int

  external fun setHardwareListener(handle: Long, callback: NativeHardwareCallback?)
}
