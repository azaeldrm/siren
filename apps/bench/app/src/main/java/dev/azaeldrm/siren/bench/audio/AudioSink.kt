// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

/**
 * Mono 16-bit PCM playback sink abstraction used by [StreamingAudioPlayer].
 *
 * Implementations must support any positive sample rate (including 24_000 Hz and 32_000 Hz) and
 * cleanly release or reconfigure resources when [open] is called with a different sample rate.
 */
interface AudioSink : AutoCloseable {
  val sampleRate: Int
  val isPlaying: Boolean
  fun open(sampleRate: Int)
  fun play()
  fun pause()
  fun stop()
  fun flush()
  fun setVolume(gain: Float)
  fun write(samples: ShortArray, offset: Int = 0, length: Int = samples.size): Int
  fun playbackHeadFrames(): Long
  fun underrunCount(): Int
  override fun close()
}
