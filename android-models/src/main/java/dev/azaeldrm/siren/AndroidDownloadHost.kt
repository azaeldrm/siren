// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.URL
import javax.net.ssl.HttpsURLConnection

/**
 * Production Android [DownloadHost]: stores models under `<noBackupFilesDir>/siren-models/`,
 * checks unmetered Wi-Fi via [ConnectivityManager], and enforces strict HTTPS-only requests with a
 * neutral `User-Agent` carrying no device, OS, app, or user details.
 */
internal class AndroidDownloadHost(context: Context) : DownloadHost {
  private val app = context.applicationContext ?: context

  override fun rootDir(): File = File(app.noBackupFilesDir ?: app.filesDir, "siren-models")

  private fun prefs() = app.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

  override fun mobileDataChosen(modelId: String): Boolean =
    prefs().getBoolean("mobileData-$modelId", false)

  override fun setMobileDataChosen(modelId: String, chosen: Boolean) {
    prefs().edit().putBoolean("mobileData-$modelId", chosen).apply()
  }

  override fun clearMobileDataChosen(modelId: String) {
    prefs().edit().remove("mobileData-$modelId").apply()
  }

  private fun isUnmetered(caps: NetworkCapabilities): Boolean =
    caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) ||
      caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_TEMPORARILY_NOT_METERED)

  override fun unmetered(): Boolean? {
    val cm = app.getSystemService(ConnectivityManager::class.java) ?: return null
    val active = cm.activeNetwork ?: return null
    val caps = cm.getNetworkCapabilities(active) ?: return null
    return isUnmetered(caps)
  }

  override fun watchNetwork(onNetworkChanged: (unmetered: Boolean?) -> Unit): (() -> Unit)? {
    val cm = app.getSystemService(ConnectivityManager::class.java) ?: return null
    val cb = object : ConnectivityManager.NetworkCallback() {
      override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) {
        onNetworkChanged(isUnmetered(capabilities))
      }

      override fun onLost(network: Network) {
        val active = cm.activeNetwork
        val next = if (active == null || active == network) {
          null
        } else {
          cm.getNetworkCapabilities(active)?.let(::isUnmetered)
        }
        onNetworkChanged(next)
      }

      override fun onUnavailable() {
        onNetworkChanged(null)
      }
    }
    val registered = runCatching { cm.registerDefaultNetworkCallback(cb); true }.getOrDefault(false)
    return if (registered) ({ runCatching { cm.unregisterNetworkCallback(cb) } }) else null
  }

  override fun openHop(url: URL, from: Long): TransferConnection {
    if (!ModelUrlPolicy.isSafeHttps(url)) {
      throw IOException("only HTTPS URLs on the default port without credentials are allowed")
    }
    val conn = url.openConnection() as? HttpsURLConnection
      ?: throw IOException("expected HttpsURLConnection")
    conn.instanceFollowRedirects = false
    conn.connectTimeout = 15_000
    conn.readTimeout = 45_000
    // Neutral User-Agent: Android's default names the phone model and OS build.
    conn.setRequestProperty("User-Agent", ModelDownloader.USER_AGENT)
    conn.setRequestProperty("Accept-Encoding", "identity")
    if (from > 0L) {
      conn.setRequestProperty("Range", "bytes=$from-")
    }
    return object : TransferConnection {
      override val responseCode: Int get() = conn.responseCode
      override fun header(name: String): String? = conn.getHeaderField(name)
      override fun inputStream(): InputStream = conn.inputStream
      override fun disconnect() = conn.disconnect()
    }
  }

  override fun isAllowedUrl(url: URL): Boolean = ModelUrlPolicy.isSafeHttps(url)

  override fun isAllowedCatalogUrl(raw: String): Boolean = ModelUrlPolicy.isPinnedHttpsUrl(raw)

  companion object {
    private const val PREFS_NAME = "siren-models"
  }
}
