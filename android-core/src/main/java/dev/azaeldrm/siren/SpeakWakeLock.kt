// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.PowerManager
import android.util.Log
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** Minimal wake-lock handle used by [SpeakWakeLock] (injectable for JVM unit tests). */
internal interface WakeLockLease {
  val isHeld: Boolean
  fun acquire(timeoutMs: Long)
  fun release()
}

/** Platform provider for permission check, wake-lock allocation, and single-shot warning log. */
internal interface WakeLockProvider {
  fun hasWakeLockPermission(): Boolean
  fun createPartialWakeLock(tag: String): WakeLockLease?
  fun warnMissingPermission(message: String)
}

/**
 * Android [WakeLockProvider] backed by [PowerManager.PARTIAL_WAKE_LOCK].
 *
 * Does not require `android-core` to declare any manifest permission: it checks whether the host
 * app declares `android.permission.WAKE_LOCK` before creating or acquiring a wake lock.
 */
internal class AndroidWakeLockProvider(context: Context) : WakeLockProvider {
  private val appContext: Context = context.applicationContext ?: context

  override fun hasWakeLockPermission(): Boolean = runCatching {
    appContext.checkSelfPermission(Manifest.permission.WAKE_LOCK) == PackageManager.PERMISSION_GRANTED
  }.getOrDefault(false)

  override fun createPartialWakeLock(tag: String): WakeLockLease? = runCatching {
    val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager ?: return null
    val wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, tag) ?: return null
    wl.setReferenceCounted(false)
    AndroidWakeLockLease(wl)
  }.getOrNull()

  override fun warnMissingPermission(message: String) {
    if (PROCESS_WARNED_MISSING_PERMISSION.compareAndSet(false, true)) {
      runCatching { Log.w(LOG_TAG, message) }
    }
  }

  private class AndroidWakeLockLease(private val wakeLock: PowerManager.WakeLock) : WakeLockLease {
    override val isHeld: Boolean
      get() = runCatching { wakeLock.isHeld }.getOrDefault(false)

    override fun acquire(timeoutMs: Long) {
      wakeLock.acquire(timeoutMs)
    }

    override fun release() {
      if (wakeLock.isHeld) {
        wakeLock.release()
      }
    }
  }

  companion object {
    private const val LOG_TAG = "siren"
    private val PROCESS_WARNED_MISSING_PERMISSION = AtomicBoolean(false)
  }
}

/**
 * Coordinates a bounded `PARTIAL_WAKE_LOCK` across `speak()`, `yieldHardware()`, `resumeHardware()`, and
 * `close()` calls.
 *
 * Thread-safe under an internal leaf lock (never invokes user callbacks or native code while held).
 */
internal class SpeakWakeLock(
  private val enabled: Boolean,
  private val provider: WakeLockProvider?,
  timeoutMs: Long = DEFAULT_TIMEOUT_MS,
  private val clockNanos: () -> Long = { System.nanoTime() },
) {
  init {
    require(timeoutMs > 0L) { "wakeLock timeoutMs must be positive" }
  }

  private val timeoutMs: Long = timeoutMs
  private val refreshIntervalNanos: Long = TimeUnit.MILLISECONDS.toNanos((timeoutMs / 2L).coerceAtLeast(1L))
  private val lock = Any()

  private var lease: WakeLockLease? = null
  private var held: Boolean = false
  private var activeSpeaks: Int = 0
  private var yielded: Boolean = false
  private var yieldPending: Boolean = false
  private var closed: Boolean = false
  private var permissionDenied: Boolean = false
  private var warnedOnce: Boolean = false
  private var lastAcquireNanos: Long = 0L

  fun onSpeakEnter(): Boolean {
    synchronized(lock) {
      if (!enabled || provider == null || closed) {
        return false
      }
      activeSpeaks++
      if (!held && !yielded) {
        acquireLocked()
      }
      return true
    }
  }

  fun onSpeakChunk() {
    synchronized(lock) {
      if (!enabled || !held || closed || yielded || permissionDenied) {
        return
      }
      val elapsedNanos = clockNanos() - lastAcquireNanos
      if (elapsedNanos < refreshIntervalNanos) {
        return
      }
      val wl = lease ?: return
      try {
        wl.acquire(timeoutMs)
        lastAcquireNanos = clockNanos()
      } catch (_: RuntimeException) {
        permissionDenied = true
        runCatching { wl.release() }
        held = false
        provider?.let { warnOnceLocked(it, MISSING_PERMISSION_MESSAGE) }
      }
    }
  }

  fun onSpeakChunkDone() {
    synchronized(lock) {
      if (yieldPending) {
        yieldPending = false
        yielded = true
        releaseLocked()
      }
    }
  }

  fun onSpeakExit() {
    synchronized(lock) {
      activeSpeaks = (activeSpeaks - 1).coerceAtLeast(0)
      if (activeSpeaks == 0) {
        if (yieldPending) {
          yieldPending = false
          yielded = true
        }
        releaseLocked()
      }
    }
  }

  fun onYieldHardware() {
    synchronized(lock) {
      yieldPending = false
      yielded = true
      releaseLocked()
    }
  }

  /**
   * Called when `yieldHardware(timeoutMs)` timed out while a synthesis piece is still running on
   * hardware. Keeps the wake lock held until that piece parks ([onSpeakChunkDone]) or finishes
   * ([onSpeakExit]). If no speech is active, marks yielded and releases immediately.
   */
  fun onYieldHardwareTimeout() {
    synchronized(lock) {
      if (activeSpeaks > 0) {
        yieldPending = true
      } else {
        yieldPending = false
        yielded = true
        releaseLocked()
      }
    }
  }

  fun onResume() {
    synchronized(lock) {
      yieldPending = false
      yielded = false
      if (enabled && activeSpeaks > 0 && !closed && !held) {
        acquireLocked()
      }
    }
  }

  fun onClose() {
    synchronized(lock) {
      closed = true
      yieldPending = false
      releaseLocked()
    }
  }

  private fun acquireLocked() {
    val p = provider ?: return
    if (permissionDenied) {
      return
    }
    if (!p.hasWakeLockPermission()) {
      permissionDenied = true
      warnOnceLocked(p, MISSING_PERMISSION_MESSAGE)
      return
    }
    val wl = lease ?: runCatching { p.createPartialWakeLock(LOCK_TAG) }.getOrNull().also { lease = it }
    if (wl == null) {
      return
    }
    try {
      wl.acquire(timeoutMs)
      held = true
      lastAcquireNanos = clockNanos()
    } catch (_: RuntimeException) {
      permissionDenied = true
      held = false
      warnOnceLocked(p, MISSING_PERMISSION_MESSAGE)
    }
  }

  private fun releaseLocked() {
    if (!held) {
      return
    }
    held = false
    val wl = lease ?: return
    runCatching { wl.release() }
  }

  private fun warnOnceLocked(p: WakeLockProvider, message: String) {
    if (!warnedOnce) {
      warnedOnce = true
      runCatching { p.warnMissingPermission(message) }
    }
  }

  companion object {
    const val LOCK_TAG = "siren:speak"
    const val DEFAULT_TIMEOUT_MS = 10L * 60L * 1000L
    internal const val MISSING_PERMISSION_MESSAGE =
      "WAKE_LOCK permission not declared by host app; continuing synthesis without PARTIAL_WAKE_LOCK. " +
        "Declare android.permission.WAKE_LOCK (and run a mediaPlayback foreground service for long screen-off playback) to stay awake."
  }
}
