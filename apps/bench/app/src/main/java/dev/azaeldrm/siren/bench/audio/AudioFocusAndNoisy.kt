// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.audio

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.media.AudioAttributes
import android.media.AudioFocusRequest
import android.media.AudioManager
import android.os.Build

/** Audio focus transitions delivered by [AudioFocusController]. */
enum class FocusEvent {
  GAIN,
  LOSS_TRANSIENT,
  LOSS_TRANSIENT_CAN_DUCK,
  LOSS_PERMANENT,
}

/** Testable abstraction over Android audio focus acquisition and abandonment. */
interface AudioFocusController : AutoCloseable {
  fun requestFocus(listener: (FocusEvent) -> Unit): Boolean
  fun abandonFocus()
  override fun close()
}

/** No-op focus controller that always grants focus (used in silent runs and host tests). */
object NoOpAudioFocusController : AudioFocusController {
  override fun requestFocus(listener: (FocusEvent) -> Unit): Boolean = true
  override fun abandonFocus() {}
  override fun close() {}
}

/** Android `AudioManager` implementation of [AudioFocusController] (API 31+). */
class AndroidAudioFocusController(context: Context) : AudioFocusController {
  private val lock = Any()
  private val appContext: Context = context.applicationContext ?: context
  private val audioManager: AudioManager? = appContext.getSystemService(AudioManager::class.java)
  private var currentRequest: AudioFocusRequest? = null

  override fun requestFocus(listener: (FocusEvent) -> Unit): Boolean {
    val manager = audioManager ?: return false
    val attrs = AudioAttributes.Builder()
      .setUsage(AudioAttributes.USAGE_MEDIA)
      .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
      .build()
    val request = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
      .setAudioAttributes(attrs)
      .setOnAudioFocusChangeListener { change ->
        val event = when (change) {
          AudioManager.AUDIOFOCUS_GAIN -> FocusEvent.GAIN
          AudioManager.AUDIOFOCUS_LOSS_TRANSIENT -> FocusEvent.LOSS_TRANSIENT
          AudioManager.AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK -> FocusEvent.LOSS_TRANSIENT_CAN_DUCK
          AudioManager.AUDIOFOCUS_LOSS -> FocusEvent.LOSS_PERMANENT
          else -> null
        }
        if (event != null) {
          listener(event)
        }
      }
      .build()

    val previous: AudioFocusRequest?
    synchronized(lock) {
      previous = currentRequest
      currentRequest = request
    }
    if (previous != null) {
      manager.abandonAudioFocusRequest(previous)
    }

    val result = manager.requestAudioFocus(request)
    if (result == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
      return true
    }
    synchronized(lock) {
      if (currentRequest === request) {
        currentRequest = null
      }
    }
    return false
  }

  override fun abandonFocus() {
    val manager = audioManager ?: return
    val toAbandon = synchronized(lock) {
      val req = currentRequest
      currentRequest = null
      req
    } ?: return
    manager.abandonAudioFocusRequest(toAbandon)
  }

  override fun close() {
    abandonFocus()
  }
}

/** Testable abstraction over `AudioManager.ACTION_AUDIO_BECOMING_NOISY` monitoring. */
interface BecomingNoisyMonitor : AutoCloseable {
  fun start(onBecomingNoisy: () -> Unit)
  fun stop()
  override fun close()
}

/** No-op becoming-noisy monitor for silent runs and host tests. */
object NoOpBecomingNoisyMonitor : BecomingNoisyMonitor {
  override fun start(onBecomingNoisy: () -> Unit) {}
  override fun stop() {}
  override fun close() {}
}

/** Android `BroadcastReceiver` monitor for `ACTION_AUDIO_BECOMING_NOISY`. */
class AndroidBecomingNoisyMonitor(context: Context) : BecomingNoisyMonitor {
  private val lock = Any()
  private val appContext: Context = context.applicationContext ?: context
  private var receiver: BroadcastReceiver? = null

  override fun start(onBecomingNoisy: () -> Unit) {
    synchronized(lock) {
      if (receiver != null) return
      val newReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
          if (intent?.action == AudioManager.ACTION_AUDIO_BECOMING_NOISY) {
            onBecomingNoisy()
          }
        }
      }
      val filter = IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY)
      if (Build.VERSION.SDK_INT >= 33) {
        appContext.registerReceiver(newReceiver, filter, Context.RECEIVER_NOT_EXPORTED)
      } else {
        appContext.registerReceiver(newReceiver, filter)
      }
      receiver = newReceiver
    }
  }

  override fun stop() {
    val toUnregister = synchronized(lock) {
      val r = receiver
      receiver = null
      r
    } ?: return
    try {
      appContext.unregisterReceiver(toUnregister)
    } catch (_: IllegalArgumentException) {
      // Already unregistered.
    }
  }

  override fun close() {
    stop()
  }
}
