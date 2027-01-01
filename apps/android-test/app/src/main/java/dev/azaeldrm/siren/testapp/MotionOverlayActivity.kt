// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.app.Activity
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import android.os.SystemClock
import android.view.Choreographer
import android.view.View
import android.view.WindowManager
import java.util.concurrent.atomic.AtomicBoolean
import org.json.JSONObject

/**
 * TEST-APP-ONLY locked-phone activity rendering a plain moving geometric pattern
 * (zero text from any engine) so screen-on frame-time jank can be measured safely
 * over the lock screen without unlocking the device.
 */
class MotionOverlayActivity : Activity() {
  private var motionView: MotionPatternView? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    setShowWhenLocked(true)
    setTurnScreenOn(true)
    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

    val view = MotionPatternView(this)
    motionView = view
    setContentView(view)
  }

  override fun onResume() {
    super.onResume()
    activeFlag.set(true)
    motionView?.startLoop()
  }

  override fun onPause() {
    motionView?.stopLoop()
    activeFlag.set(false)
    super.onPause()
  }

  override fun onDestroy() {
    motionView?.stopLoop()
    activeFlag.set(false)
    super.onDestroy()
  }

  private class MotionPatternView(context: Context) : View(context), Choreographer.FrameCallback {
    private val bgColor = Color.rgb(18, 22, 28)
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      color = Color.rgb(72, 168, 232)
      style = Paint.Style.FILL
    }
    private val circlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      color = Color.rgb(240, 178, 76)
      style = Paint.Style.FILL
    }
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
      color = Color.rgb(44, 52, 64)
      style = Paint.Style.FILL
    }
    private val running = AtomicBoolean(false)
    private var startFrameNanos: Long = -1L
    private var phase: Double = 0.0

    fun startLoop() {
      if (running.compareAndSet(false, true)) {
        startFrameNanos = -1L
        Choreographer.getInstance().postFrameCallback(this)
      }
    }

    fun stopLoop() {
      if (running.compareAndSet(true, false)) {
        Choreographer.getInstance().removeFrameCallback(this)
      }
    }

    override fun doFrame(frameTimeNanos: Long) {
      if (!running.get()) return
      if (startFrameNanos < 0L) startFrameNanos = frameTimeNanos
      val elapsedSec = (frameTimeNanos - startFrameNanos) / 1e9
      phase = elapsedSec
      recordFrame(frameTimeNanos, SystemClock.elapsedRealtimeNanos())
      invalidate()
      Choreographer.getInstance().postFrameCallback(this)
    }

    override fun onDraw(canvas: Canvas) {
      canvas.drawColor(bgColor)
      val w = width.toFloat()
      val h = height.toFloat()
      if (w <= 0f || h <= 0f) return

      val margin = w * 0.10f
      val usableW = (w - margin * 2f).coerceAtLeast(1f)
      val t = ((kotlin.math.sin(phase * 2.2) + 1.0) * 0.5).toFloat()

      val barY = h * 0.36f
      val barH = h * 0.045f
      val barW = usableW * 0.22f
      canvas.drawRect(margin, barY, w - margin, barY + barH, trackPaint)
      val barX = margin + (usableW - barW) * t
      canvas.drawRect(barX, barY, barX + barW, barY + barH, barPaint)

      val t2 = ((kotlin.math.cos(phase * 1.7) + 1.0) * 0.5).toFloat()
      val radius = minOf(w, h) * 0.055f
      val cx = margin + radius + (usableW - radius * 2f).coerceAtLeast(0f) * t2
      val cy = h * 0.60f
      canvas.drawCircle(cx, cy, radius, circlePaint)
    }
  }

  data class FrameTimeStats(
    val frameCount: Int,
    val medianMs: Double,
    val p95Ms: Double,
    val p99Ms: Double,
    val maxMs: Double,
    val jankGt16_7Ms: Int,
    val jankGt33_3Ms: Int,
    val totalWallMs: Double,
    val maxClockJumpMs: Double,
  ) {
    fun toJson(): JSONObject = JSONObject()
      .put("frame_count", frameCount)
      .put("median_ms", medianMs)
      .put("p95_ms", p95Ms)
      .put("p99_ms", p99Ms)
      .put("max_ms", maxMs)
      .put("jank_gt_16_7_ms", jankGt16_7Ms)
      .put("jank_gt_33_3_ms", jankGt33_3Ms)
      .put("total_wall_ms", totalWallMs)
      .put("max_clock_jump_ms", maxClockJumpMs)
  }

  companion object {
    private val activeFlag = AtomicBoolean(false)
    private val captureLock = Any()
    private var capturing = false
    private var captureStartWallNanos = -1L
    private var prevFrameNanos = -1L
    private var prevWallNanos = -1L
    private var maxClockJumpMs = 0.0
    private val frameDeltasMs = ArrayList<Double>(2048)

    fun isActive(): Boolean = activeFlag.get()

    fun startFrameCapture() {
      synchronized(captureLock) {
        capturing = true
        captureStartWallNanos = SystemClock.elapsedRealtimeNanos()
        prevFrameNanos = -1L
        prevWallNanos = captureStartWallNanos
        maxClockJumpMs = 0.0
        frameDeltasMs.clear()
      }
    }

    fun stopFrameCapture(): FrameTimeStats {
      val nowWallNanos = SystemClock.elapsedRealtimeNanos()
      val deltas: DoubleArray
      val totalWallMs: Double
      val jumpMs: Double
      synchronized(captureLock) {
        capturing = false
        deltas = DoubleArray(frameDeltasMs.size) { frameDeltasMs[it] }
        totalWallMs = if (captureStartWallNanos >= 0L) {
          (nowWallNanos - captureStartWallNanos) / 1e6
        } else {
          0.0
        }
        jumpMs = maxClockJumpMs
        captureStartWallNanos = -1L
        prevFrameNanos = -1L
        prevWallNanos = -1L
        maxClockJumpMs = 0.0
        frameDeltasMs.clear()
      }

      if (deltas.isEmpty()) {
        return FrameTimeStats(
          frameCount = 0,
          medianMs = 0.0,
          p95Ms = 0.0,
          p99Ms = 0.0,
          maxMs = 0.0,
          jankGt16_7Ms = 0,
          jankGt33_3Ms = 0,
          totalWallMs = totalWallMs,
          maxClockJumpMs = jumpMs,
        )
      }

      deltas.sort()
      var jank16 = 0
      var jank33 = 0
      for (d in deltas) {
        if (d > 16.7) jank16++
        if (d > 33.3) jank33++
      }

      return FrameTimeStats(
        frameCount = deltas.size,
        medianMs = percentile(deltas, 0.50),
        p95Ms = percentile(deltas, 0.95),
        p99Ms = percentile(deltas, 0.99),
        maxMs = deltas[deltas.size - 1],
        jankGt16_7Ms = jank16,
        jankGt33_3Ms = jank33,
        totalWallMs = totalWallMs,
        maxClockJumpMs = jumpMs,
      )
    }

    private fun recordFrame(frameTimeNanos: Long, wallNowNanos: Long) {
      synchronized(captureLock) {
        if (!capturing) return
        if (prevFrameNanos >= 0L) {
          val dtMs = (frameTimeNanos - prevFrameNanos) / 1e6
          if (dtMs >= 0.0) {
            frameDeltasMs.add(dtMs)
          }
        }
        if (prevWallNanos >= 0L) {
          val wallDtMs = (wallNowNanos - prevWallNanos) / 1e6
          if (wallDtMs > maxClockJumpMs) {
            maxClockJumpMs = wallDtMs
          }
        }
        prevFrameNanos = frameTimeNanos
        prevWallNanos = wallNowNanos
      }
    }

    private fun percentile(sorted: DoubleArray, p: Double): Double {
      if (sorted.isEmpty()) return 0.0
      val idx = ((sorted.size - 1) * p).toInt().coerceIn(0, sorted.size - 1)
      return sorted[idx]
    }
  }
}
