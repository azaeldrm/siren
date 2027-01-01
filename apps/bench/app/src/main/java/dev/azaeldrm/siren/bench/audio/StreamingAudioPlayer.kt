// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import dev.azaeldrm.siren.AudioChunk
import dev.azaeldrm.siren.bench.state.BenchClock
import dev.azaeldrm.siren.bench.state.SystemBenchClock
import dev.azaeldrm.siren.bench.state.TextRange

/**
 * Coordinates streaming PCM playback through an [AudioSink] with audio focus handling,
 * becoming-noisy monitoring, exact gap counting, and playback-head [TextRange] synchronization.
 */
class StreamingAudioPlayer(
  private val sink: AudioSink,
  private val focusController: AudioFocusController = NoOpAudioFocusController,
  private val noisyMonitor: BecomingNoisyMonitor = NoOpBecomingNoisyMonitor,
  private val clock: BenchClock = SystemBenchClock,
  private val onRangeChanged: (TextRange) -> Unit = {},
  private val onAutoPause: (reason: String) -> Unit = {},
  private val onAutoStop: (reason: String) -> Unit = {},
) : AutoCloseable {
  private val lock = Any()
  // Serializes sink control calls (play/pause/stop/flush) without holding a lock during blocking writes.
  // Lock ordering: sinkControlLock -> lock.
  private val sinkControlLock = Any()
  private val gapCounter = PlaybackGapCounter()

  private var stopped: Boolean = false
  private var paused: Boolean = false
  private var pausedByNoisy: Boolean = false
  private var pausedByTransientFocus: Boolean = false
  private var playbackStarted: Boolean = false
  private var focusHeld: Boolean = false
  private var noisyActive: Boolean = false
  private var closed: Boolean = false
  private var lastNotifiedRange: TextRange? = null

  /**
   * Prepares playback for a new utterance, acquiring audio focus and starting the becoming-noisy
   * monitor if not already active. Set [resetPlayhead] to `true` for reading-pace loops so
   * inter-utterance sleeps are not counted as playback gaps.
   *
   * Never clears external pause causes ([pausedByNoisy] or [pausedByTransientFocus]).
   */
  fun beginUtterance(resetPlayhead: Boolean = false) {
    val needFocus: Boolean
    val needNoisy: Boolean
    synchronized(lock) {
      if (closed) return
      stopped = false
      if (!pausedByNoisy && !pausedByTransientFocus) {
        paused = false
      }
      if (resetPlayhead) {
        playbackStarted = false
        lastNotifiedRange = null
      }
      needFocus = !focusHeld
      needNoisy = !noisyActive
    }

    if (resetPlayhead) {
      synchronized(sinkControlLock) {
        val canReset = synchronized(lock) { !stopped && !closed }
        if (canReset) {
          sink.stop()
          sink.flush()
          synchronized(lock) {
            gapCounter.resetPlayheadForNewUtterance()
          }
        }
      }
    }

    if (needFocus) {
      val granted = focusController.requestFocus(::handleFocusEvent)
      synchronized(lock) {
        if (!stopped && !closed) {
          focusHeld = granted
        }
      }
    }

    if (needNoisy) {
      noisyMonitor.start(::handleBecomingNoisy)
      synchronized(lock) {
        if (!stopped && !closed) {
          noisyActive = true
        }
      }
    }
  }

  /** Resets per-iteration gap metrics while preserving cumulative loop totals. */
  fun beginIteration() {
    synchronized(lock) {
      gapCounter.beginIteration()
    }
  }

  /**
   * Feeds one PCM chunk into the sink, starts playback immediately after the first chunk, tracks
   * continuity metrics, and emits updated [TextRange] callbacks matching the playback head.
   *
   * Returns `false` if playback has been stopped or closed so synthesis can cancel cleanly.
   */
  fun onChunk(chunk: AudioChunk): Boolean {
    synchronized(lock) {
      if (stopped || closed) return false
    }
    if (chunk.samples.isEmpty()) return true

    val reopened = sink.sampleRate != chunk.sampleRate
    if (reopened) {
      sink.open(chunk.sampleRate)
      synchronized(lock) {
        playbackStarted = false
      }
    }

    val nowMs = clock.nanoTime() / NANOS_PER_MS
    val headBefore = sink.playbackHeadFrames()
    val hwUnderruns = sink.underrunCount()
    val isPlayingBefore = sink.isPlaying

    synchronized(lock) {
      if (stopped || closed) return false
      gapCounter.beforeChunk(
        sampleRate = chunk.sampleRate,
        playbackHeadFrames = headBefore,
        hwUnderruns = hwUnderruns,
        nowMs = nowMs,
        isPlaying = isPlayingBefore,
      )
    }

    val written = sink.write(chunk.samples, 0, chunk.samples.size)

    val chunkRange = TextRange(
      start = chunk.textStart,
      end = chunk.textEnd,
      segment = chunk.segment,
    )

    val shouldStartPlay: Boolean
    val isStoppedAfterWrite: Boolean
    synchronized(lock) {
      if (stopped || closed) {
        isStoppedAfterWrite = true
        shouldStartPlay = false
      } else {
        isStoppedAfterWrite = false
        gapCounter.afterChunk(
          sampleRate = chunk.sampleRate,
          writtenFrames = written,
          range = chunkRange,
          nowMs = nowMs,
        )
        shouldStartPlay = written > 0 && !playbackStarted && !paused && !pausedByNoisy && !pausedByTransientFocus
        if (shouldStartPlay) {
          playbackStarted = true
        }
      }
    }
    if (isStoppedAfterWrite) return false

    if (shouldStartPlay) {
      synchronized(sinkControlLock) {
        val canPlayNow = synchronized(lock) {
          if (!stopped && !closed && !paused && !pausedByNoisy && !pausedByTransientFocus) {
            true
          } else {
            playbackStarted = false
            false
          }
        }
        if (canPlayNow) {
          sink.play()
          val playStartMs = clock.nanoTime() / NANOS_PER_MS
          synchronized(lock) {
            if (!stopped && !closed && !paused && !pausedByNoisy && !pausedByTransientFocus) {
              gapCounter.onPlaybackStarted(playStartMs)
            }
          }
        }
      }
    }

    val headAfter = sink.playbackHeadFrames()
    val rangeToEmit: TextRange?
    synchronized(lock) {
      if (stopped || closed) return false
      val matched = gapCounter.currentTextRange(headAfter) ?: chunkRange
      if (matched != lastNotifiedRange) {
        lastNotifiedRange = matched
        rangeToEmit = matched
      } else {
        rangeToEmit = null
      }
    }
    if (rangeToEmit != null) {
      onRangeChanged(rangeToEmit)
    }
    return true
  }

  /** Pauses playback and excludes the paused duration from gap accounting. */
  fun pause() {
    pauseInternal(byTransientFocus = false, byNoisy = false)
  }

  /** Resumes paused playback (re-requesting audio focus if needed). */
  fun resume() {
    val needFocus: Boolean
    synchronized(lock) {
      if ((!paused && !pausedByNoisy && !pausedByTransientFocus) || stopped || closed) return
      needFocus = !focusHeld
    }

    if (needFocus) {
      val granted = focusController.requestFocus(::handleFocusEvent)
      synchronized(lock) {
        if (!stopped && !closed) {
          focusHeld = granted
        }
      }
    }

    val shouldPlay: Boolean
    synchronized(lock) {
      if ((!paused && !pausedByNoisy && !pausedByTransientFocus) || stopped || closed) return
      paused = false
      pausedByNoisy = false
      pausedByTransientFocus = false
      gapCounter.onResumed(clock.nanoTime() / NANOS_PER_MS)
      val canStart = playbackStarted || gapCounter.writtenFrames() > 0L
      if (canStart) {
        playbackStarted = true
      }
      shouldPlay = canStart
    }
    if (shouldPlay) {
      synchronized(sinkControlLock) {
        val stillPlayable = synchronized(lock) {
          !stopped && !closed && !paused && !pausedByNoisy && !pausedByTransientFocus
        }
        if (stillPlayable) {
          sink.play()
        }
      }
    }
  }

  /** Stops and flushes playback, abandons audio focus, and stops becoming-noisy monitoring. */
  fun stop() {
    val dropFocus: Boolean
    val dropNoisy: Boolean
    synchronized(lock) {
      stopped = true
      paused = false
      pausedByNoisy = false
      pausedByTransientFocus = false
      playbackStarted = false
      lastNotifiedRange = null
      dropFocus = focusHeld
      focusHeld = false
      dropNoisy = noisyActive
      noisyActive = false
      gapCounter.resetPlayheadForNewUtterance()
    }

    synchronized(sinkControlLock) {
      val stillStopped = synchronized(lock) { stopped || closed }
      if (stillStopped) {
        sink.stop()
        sink.flush()
      }
    }
    if (dropFocus) {
      focusController.abandonFocus()
    }
    if (dropNoisy) {
      noisyMonitor.stop()
    }
  }

  /**
   * Waits until `sink.playbackHeadFrames()` reaches the total written frames for the current
   * utterance, [timeoutMs] elapses, or playback is stopped, paused, or closed.
   */
  fun drain(timeoutMs: Long = DEFAULT_DRAIN_TIMEOUT_MS, sleepFn: (Long) -> Unit = { Thread.sleep(it) }) {
    if (timeoutMs <= 0L) return
    val targetFrames: Long
    val shouldWait = synchronized(lock) {
      targetFrames = gapCounter.writtenFrames()
      playbackStarted && !stopped && !closed && !paused && !pausedByNoisy && !pausedByTransientFocus && targetFrames > 0L
    }
    if (!shouldWait) return

    val startNs = clock.nanoTime()
    val timeoutNs = timeoutMs * NANOS_PER_MS.toLong()
    var lastHead = -1L
    var stalledSlices = 0
    while (true) {
      val active = synchronized(lock) {
        playbackStarted && !stopped && !closed && !paused && !pausedByNoisy && !pausedByTransientFocus
      }
      if (!active) return
      val head = sink.playbackHeadFrames()
      if (head >= targetFrames) return
      val elapsedNs = (clock.nanoTime() - startNs).coerceAtLeast(0L)
      if (elapsedNs >= timeoutNs) return
      if (head == lastHead && elapsedNs == 0L) {
        if (++stalledSlices >= MAX_FROZEN_CLOCK_SLICES) return
      } else {
        stalledSlices = 0
      }
      lastHead = head
      val remainingMs = ((timeoutNs - elapsedNs) / NANOS_PER_MS.toLong()).coerceAtLeast(1L)
      sleepFn(minOf(DRAIN_SLICE_MS, remainingMs))
    }
  }

  /** Records final hardware underrun counts without abruptly cutting off buffered audio. */
  fun finishUtterance() {
    val hwUnderruns = synchronized(lock) {
      if (closed) return
      sink.underrunCount()
    }
    synchronized(lock) {
      gapCounter.recordHardwareUnderruns(hwUnderruns)
    }
  }

  /** Returns an immutable snapshot of cumulative playback continuity metrics. */
  fun snapshot(): GapMetrics {
    val isClosed = synchronized(lock) { closed }
    if (!isClosed) {
      val hwUnderruns = sink.underrunCount()
      synchronized(lock) {
        gapCounter.recordHardwareUnderruns(hwUnderruns)
      }
    }
    return synchronized(lock) { gapCounter.snapshot() }
  }

  /** Returns an immutable snapshot of playback continuity metrics for the current iteration. */
  fun snapshotIteration(): GapMetrics {
    val isClosed = synchronized(lock) { closed }
    if (!isClosed) {
      val hwUnderruns = sink.underrunCount()
      synchronized(lock) {
        gapCounter.recordHardwareUnderruns(hwUnderruns)
      }
    }
    return synchronized(lock) { gapCounter.snapshotIteration() }
  }

  /** Returns the sentence [TextRange] matching the current playback head position. */
  fun currentTextRange(): TextRange? {
    val isClosed = synchronized(lock) { closed }
    if (isClosed) return null
    val head = sink.playbackHeadFrames()
    return synchronized(lock) {
      gapCounter.currentTextRange(head)
    }
  }

  override fun close() {
    val alreadyClosed: Boolean
    val dropFocus: Boolean
    val dropNoisy: Boolean
    synchronized(lock) {
      alreadyClosed = closed
      closed = true
      stopped = true
      paused = false
      pausedByNoisy = false
      pausedByTransientFocus = false
      playbackStarted = false
      lastNotifiedRange = null
      dropFocus = focusHeld
      focusHeld = false
      dropNoisy = noisyActive
      noisyActive = false
    }
    if (alreadyClosed) return

    synchronized(sinkControlLock) {
      sink.stop()
      sink.flush()
    }
    if (dropFocus) {
      focusController.abandonFocus()
    }
    if (dropNoisy) {
      noisyMonitor.stop()
    }
    synchronized(sinkControlLock) {
      sink.close()
    }
    focusController.close()
    noisyMonitor.close()
  }

  private fun pauseInternal(byTransientFocus: Boolean, byNoisy: Boolean): Boolean {
    val newlyPaused: Boolean
    synchronized(lock) {
      if (stopped || closed) return false
      if (byTransientFocus) {
        pausedByTransientFocus = true
      }
      if (byNoisy) {
        pausedByNoisy = true
      }
      if (paused) return false
      paused = true
      newlyPaused = true
      gapCounter.onPaused(clock.nanoTime() / NANOS_PER_MS)
    }
    if (newlyPaused) {
      synchronized(sinkControlLock) {
        val stillPaused = synchronized(lock) {
          (paused || pausedByNoisy || pausedByTransientFocus) && !stopped && !closed
        }
        if (stillPaused) {
          sink.pause()
        }
      }
    }
    return newlyPaused
  }

  private fun handleFocusEvent(event: FocusEvent) {
    when (event) {
      FocusEvent.LOSS_TRANSIENT -> {
        if (pauseInternal(byTransientFocus = true, byNoisy = false)) {
          onAutoPause(REASON_FOCUS_TRANSIENT)
        }
      }
      FocusEvent.LOSS_TRANSIENT_CAN_DUCK -> {
        sink.setVolume(DUCK_VOLUME)
      }
      FocusEvent.GAIN -> {
        sink.setVolume(FULL_VOLUME)
        val shouldAutoResume = synchronized(lock) {
          pausedByTransientFocus && !pausedByNoisy && !stopped && !closed
        }
        if (shouldAutoResume) {
          resume()
        }
      }
      FocusEvent.LOSS_PERMANENT -> {
        stop()
        onAutoStop(REASON_FOCUS_LOSS)
      }
    }
  }

  private fun handleBecomingNoisy() {
    if (pauseInternal(byTransientFocus = false, byNoisy = true)) {
      onAutoPause(REASON_BECOMING_NOISY)
    }
  }

  private companion object {
    const val NANOS_PER_MS: Double = 1_000_000.0
    const val DEFAULT_DRAIN_TIMEOUT_MS: Long = 5_000L
    const val DRAIN_SLICE_MS: Long = 10L
    const val MAX_FROZEN_CLOCK_SLICES: Int = 5
    const val DUCK_VOLUME: Float = 0.25f
    const val FULL_VOLUME: Float = 1.0f
    const val REASON_FOCUS_TRANSIENT: String = "audio_focus_transient"
    const val REASON_FOCUS_LOSS: String = "audio_focus_loss"
    const val REASON_BECOMING_NOISY: String = "becoming_noisy"
  }
}
