// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack

/**
 * Android `AudioTrack`-backed streaming mono PCM16 [AudioSink] (minSdk 31).
 *
 * Handles 32-bit unsigned `playbackHeadPosition` wrap-around, blocking writes that can be
 * unblocked cleanly by [stop] / [flush] without deadlocking, and sample-rate reconfiguration.
 */
class AudioTrackSink : AudioSink {
  private val lock = Object()
  // Serializes stop(), flush(), and playbackHeadFrames() without blocking active writes.
  // Lock ordering: trackControlLock -> lock.
  private val trackControlLock = Any()

  private var track: AudioTrack? = null
  private var _sampleRate: Int = 0
  private var playing: Boolean = false
  private var closed: Boolean = false
  private var _volume: Float = 1.0f
  private var generation: Long = 0L
  private var inWrite: Int = 0
  private var lastRawHead: Long = 0L
  private var headWrapOffset: Long = 0L
  private var historicalUnderruns: Int = 0
  private var lastKnownUnderruns: Int = 0

  override val sampleRate: Int
    get() = synchronized(lock) { _sampleRate }

  override val isPlaying: Boolean
    get() = synchronized(lock) { playing }

  override fun open(sampleRate: Int) {
    require(sampleRate > 0) { "sampleRate must be positive, got $sampleRate" }

    val oldTrack: AudioTrack?
    synchronized(lock) {
      if (track != null && !closed && _sampleRate == sampleRate) {
        return
      }
      oldTrack = track
      track = null
      playing = false
      closed = false
      generation++
      lastRawHead = 0L
      headWrapOffset = 0L
      _sampleRate = sampleRate
    }

    if (oldTrack != null) {
      releaseTrackSafely(oldTrack)
    }

    val newTrack = buildAudioTrack(sampleRate)
    val volumeToApply: Float
    synchronized(lock) {
      if (closed || _sampleRate != sampleRate) {
        newTrack.release()
        return
      }
      track = newTrack
      volumeToApply = _volume
      lastKnownUnderruns = 0
    }
    newTrack.setVolume(volumeToApply)
  }

  override fun play() {
    val active = synchronized(lock) {
      val t = track ?: throw IllegalStateException("AudioTrackSink is not open")
      check(!closed) { "AudioTrackSink is closed" }
      if (playing) return
      playing = true
      t
    }
    active.play()
  }

  override fun pause() {
    val active = synchronized(lock) {
      val t = track ?: return
      if (!playing) return
      playing = false
      t
    }
    active.pause()
  }

  override fun stop() {
    synchronized(trackControlLock) {
      val active = synchronized(lock) {
        playing = false
        generation++
        val t = track ?: return@synchronized null
        foldUnderrunsLocked(t)
        t
      } ?: return
      runCatching { active.pause() }
      runCatching { active.flush() }
      runCatching { active.stop() }
      synchronized(lock) {
        if (track === active) {
          lastRawHead = 0L
          headWrapOffset = 0L
        }
        generation++
      }
    }
  }

  override fun flush() {
    synchronized(trackControlLock) {
      val active = synchronized(lock) {
        playing = false
        generation++
        val t = track ?: return@synchronized null
        foldUnderrunsLocked(t)
        t
      } ?: return
      runCatching { active.pause() }
      runCatching { active.flush() }
      synchronized(lock) {
        if (track === active) {
          lastRawHead = 0L
          headWrapOffset = 0L
        }
        generation++
      }
    }
  }

  override fun setVolume(gain: Float) {
    val clamped = gain.coerceIn(0f, 1f)
    val active = synchronized(lock) {
      _volume = clamped
      track
    }
    active?.setVolume(clamped)
  }

  override fun write(samples: ShortArray, offset: Int, length: Int): Int {
    require(offset >= 0 && length >= 0 && offset + length <= samples.size) {
      "Invalid slice offset=$offset length=$length size=${samples.size}"
    }
    if (length == 0) return 0

    val active: AudioTrack
    val startGen: Long
    synchronized(lock) {
      check(!closed) { "AudioTrackSink is closed" }
      active = track ?: throw IllegalStateException("AudioTrackSink is not open")
      startGen = generation
      inWrite++
    }

    var written = 0
    try {
      var curOffset = offset
      var remaining = length
      while (remaining > 0) {
        val aborted = synchronized(lock) {
          closed || generation != startGen || track !== active
        }
        if (aborted) break

        val n = active.write(samples, curOffset, remaining, AudioTrack.WRITE_BLOCKING)
        if (n <= 0) break
        written += n
        curOffset += n
        remaining -= n
      }
    } finally {
      synchronized(lock) {
        inWrite--
        if (inWrite == 0) lock.notifyAll()
      }
    }
    return written
  }

  override fun playbackHeadFrames(): Long = synchronized(trackControlLock) {
    synchronized(lock) {
      val t = track ?: return 0L
      val genBefore = generation
      val rawUnsigned = t.playbackHeadPosition.toLong() and 0xFFFF_FFFFL
      if (generation != genBefore) {
        lastRawHead = rawUnsigned
        return headWrapOffset + rawUnsigned
      }
      if (rawUnsigned < lastRawHead) {
        val delta = lastRawHead - rawUnsigned
        if (delta > WRAP_THRESHOLD) {
          headWrapOffset += WRAP_MODULUS
        } else if (delta <= HEAD_JITTER_TOLERANCE_FRAMES) {
          return headWrapOffset + lastRawHead
        }
        // Larger backwards jump (e.g. post-flush reset to 0) re-baselines cleanly.
      }
      lastRawHead = rawUnsigned
      headWrapOffset + rawUnsigned
    }
  }

  override fun underrunCount(): Int = synchronized(lock) {
    val t = track
    if (t != null) {
      lastKnownUnderruns = t.underrunCount
    }
    historicalUnderruns + lastKnownUnderruns
  }

  override fun close() {
    val oldTrack: AudioTrack?
    synchronized(lock) {
      if (closed && track == null) return
      closed = true
      playing = false
      generation++
      lastRawHead = 0L
      headWrapOffset = 0L
      oldTrack = track
      track = null
    }
    if (oldTrack != null) {
      releaseTrackSafely(oldTrack)
    }
  }

  private fun foldUnderrunsLocked(t: AudioTrack) {
    val count = runCatching { t.underrunCount }.getOrDefault(lastKnownUnderruns)
    historicalUnderruns += maxOf(count, lastKnownUnderruns)
    lastKnownUnderruns = 0
  }

  private fun releaseTrackSafely(oldTrack: AudioTrack) {
    runCatching { oldTrack.pause() }
    runCatching { oldTrack.flush() }
    runCatching { oldTrack.stop() }
    val deadlineNs = System.nanoTime() + RELEASE_WAIT_DEADLINE_NS
    synchronized(lock) {
      while (inWrite > 0) {
        val remainingNs = deadlineNs - System.nanoTime()
        if (remainingNs <= 0L) break
        val waitMs = minOf(WAIT_TIMEOUT_MS, maxOf(1L, remainingNs / 1_000_000L))
        lock.wait(waitMs)
      }
      foldUnderrunsLocked(oldTrack)
    }
    runCatching { oldTrack.release() }
  }

  private fun buildAudioTrack(sampleRate: Int): AudioTrack {
    val minBufBytes = AudioTrack.getMinBufferSize(
      sampleRate,
      AudioFormat.CHANNEL_OUT_MONO,
      AudioFormat.ENCODING_PCM_16BIT,
    )
    check(minBufBytes > 0) {
      "AudioTrack.getMinBufferSize failed for sampleRate=$sampleRate: $minBufBytes"
    }
    var bufBytes = maxOf(minBufBytes * 2, sampleRate * 2 / 4)
    if (bufBytes % 2 != 0) bufBytes++

    val attrs = AudioAttributes.Builder()
      .setUsage(AudioAttributes.USAGE_MEDIA)
      .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
      .build()
    val format = AudioFormat.Builder()
      .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
      .setSampleRate(sampleRate)
      .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
      .build()

    val built = AudioTrack.Builder()
      .setAudioAttributes(attrs)
      .setAudioFormat(format)
      .setBufferSizeInBytes(bufBytes)
      .setTransferMode(AudioTrack.MODE_STREAM)
      .build()

    if (built.state != AudioTrack.STATE_INITIALIZED) {
      built.release()
      throw IllegalStateException("AudioTrack failed to initialize for sampleRate=$sampleRate")
    }
    return built
  }

  private companion object {
    const val WRAP_THRESHOLD: Long = 1L shl 31
    const val WRAP_MODULUS: Long = 1L shl 32
    const val HEAD_JITTER_TOLERANCE_FRAMES: Long = 4096L
    const val WAIT_TIMEOUT_MS: Long = 50L
    const val RELEASE_WAIT_DEADLINE_NS: Long = 500_000_000L
  }
}
