// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import dev.azaeldrm.siren.bench.state.BenchClock
import dev.azaeldrm.siren.bench.state.SystemBenchClock

/**
 * Deterministic clock-driven silent [AudioSink] used in host JVM tests and silent phone loops.
 *
 * Never opens an Android `AudioTrack` or emits audible sound. While playing, the simulated
 * playback head advances at [sampleRate] frames per second according to [clock]. If elapsed
 * frames advance past written frames while playing, the head clamps to written frames and records
 * an underrun. Paused intervals never advance the head or increment underruns.
 */
class SilentAudioSink(
  private val clock: BenchClock = SystemBenchClock,
) : AudioSink {
  private val lock = Any()

  private var _sampleRate: Int = 0
  private var opened: Boolean = false
  private var playing: Boolean = false
  private var totalWrittenFrames: Long = 0L
  private var playedFramesBase: Long = 0L
  private var playStartedNs: Long = 0L
  private var underruns: Int = 0
  private var starved: Boolean = false
  private var _volume: Float = 1.0f
  private var closed: Boolean = false

  override val sampleRate: Int
    get() = synchronized(lock) { _sampleRate }

  override val isPlaying: Boolean
    get() = synchronized(lock) { playing }

  /** Current linear gain in `[0f, 1f]`. */
  val volume: Float
    get() = synchronized(lock) { _volume }

  /** True once [close] has been called (until re-opened). */
  val isClosed: Boolean
    get() = synchronized(lock) { closed }

  /** Total frames written since last [open] (rate change), [stop], or [flush]. */
  val writtenFrames: Long
    get() = synchronized(lock) { totalWrittenFrames }

  override fun open(sampleRate: Int) {
    require(sampleRate > 0) { "sampleRate must be positive, got $sampleRate" }
    synchronized(lock) {
      if (opened && !closed && _sampleRate == sampleRate) {
        return
      }
      _sampleRate = sampleRate
      opened = true
      closed = false
      playing = false
      totalWrittenFrames = 0L
      playedFramesBase = 0L
      playStartedNs = 0L
      starved = false
    }
  }

  override fun play() {
    synchronized(lock) {
      check(opened && !closed) { "SilentAudioSink is not open" }
      if (playing) return
      playing = true
      playStartedNs = clock.nanoTime()
      starved = false
    }
  }

  override fun pause() {
    synchronized(lock) {
      if (!playing) return
      playedFramesBase = advanceLocked(clock.nanoTime())
      playing = false
      playStartedNs = 0L
    }
  }

  override fun stop() {
    synchronized(lock) {
      playing = false
      totalWrittenFrames = 0L
      playedFramesBase = 0L
      playStartedNs = 0L
      starved = false
    }
  }

  override fun flush() {
    synchronized(lock) {
      playing = false
      totalWrittenFrames = 0L
      playedFramesBase = 0L
      playStartedNs = 0L
      starved = false
    }
  }

  override fun setVolume(gain: Float) {
    synchronized(lock) {
      _volume = gain.coerceIn(0f, 1f)
    }
  }

  override fun write(samples: ShortArray, offset: Int, length: Int): Int {
    require(offset >= 0 && length >= 0 && offset + length <= samples.size) {
      "Invalid slice offset=$offset length=$length size=${samples.size}"
    }
    synchronized(lock) {
      check(opened && !closed && _sampleRate > 0) { "SilentAudioSink is not open" }
      if (length == 0) return 0
      if (playing) {
        advanceLocked(clock.nanoTime())
      }
      totalWrittenFrames += length.toLong()
      starved = false
      return length
    }
  }

  override fun playbackHeadFrames(): Long = synchronized(lock) {
    if (!playing) return playedFramesBase
    advanceLocked(clock.nanoTime())
  }

  override fun underrunCount(): Int = synchronized(lock) {
    if (playing) {
      advanceLocked(clock.nanoTime())
    }
    underruns
  }

  override fun close() {
    synchronized(lock) {
      playing = false
      totalWrittenFrames = 0L
      playedFramesBase = 0L
      playStartedNs = 0L
      starved = false
      opened = false
      closed = true
    }
  }

  private fun advanceLocked(nowNs: Long): Long {
    val elapsedNs = (nowNs - playStartedNs).coerceAtLeast(0L)
    val wholeSec = elapsedNs / NANOS_PER_SEC
    val remNs = elapsedNs % NANOS_PER_SEC
    val elapsedFrames = wholeSec * _sampleRate.toLong() + (remNs * _sampleRate.toLong()) / NANOS_PER_SEC
    val rawHead = playedFramesBase + elapsedFrames
    return if (rawHead > totalWrittenFrames) {
      if (!starved) {
        underruns++
        starved = true
      }
      playedFramesBase = totalWrittenFrames
      playStartedNs = nowNs
      totalWrittenFrames
    } else {
      rawHead
    }
  }

  private companion object {
    const val NANOS_PER_SEC: Long = 1_000_000_000L
  }
}
