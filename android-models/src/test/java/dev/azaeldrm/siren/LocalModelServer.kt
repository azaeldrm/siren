// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/** Recorded HTTP request received by [LocalModelServer]. */
internal data class RecordedRequest(
  val method: String,
  val path: String,
  val headers: Map<String, String>,
)

/** Per-path scripted response behavior for [LocalModelServer]. */
internal sealed interface ScriptedResponse {
  data class ServeBytes(
    val bytes: ByteArray,
    val cutAfterBytes: Int? = null,
    val contentLengthOverride: Long? = null,
    val pauseLatch: CountDownLatch? = null,
    val onFirstChunkSent: CountDownLatch? = null,
    val onAfterSend: (() -> Unit)? = null,
    val badContentRange: Boolean = false,
  ) : ScriptedResponse

  data class Redirect(val code: Int = 302, val location: String) : ScriptedResponse
  data class StatusCode(val code: Int, val body: String = "error") : ScriptedResponse
}

/**
 * Minimal loopback TCP/HTTP test server for deterministic fault injection (connection cuts,
 * Range resume, HTTP redirects, wrong Content-Length, corrupt bytes, pause latches, header capture).
 *
 * Lives strictly in `src/test/` and is never compiled into the release AAR.
 */
internal class LocalModelServer : AutoCloseable {
  private val socket = ServerSocket(0, 32, InetAddress.getByName("127.0.0.1"))
  val port: Int get() = socket.localPort
  val requests = CopyOnWriteArrayList<RecordedRequest>()

  private val handlers = HashMap<String, (Int, Long?) -> ScriptedResponse>()
  private val hitCounts = HashMap<String, AtomicInteger>()

  @Volatile private var stopped = false
  private val acceptThread: Thread

  init {
    acceptThread = Thread({
      while (!stopped) {
        val client = try {
          socket.accept()
        } catch (_: IOException) {
          break
        }
        Thread({ handleClient(client) }, "local-model-server-conn").apply {
          isDaemon = true
          start()
        }
      }
    }, "local-model-server-accept").apply {
      isDaemon = true
      start()
    }
  }

  fun urlFor(path: String): String = "http://127.0.0.1:$port$path"

  @Synchronized
  fun route(path: String, handler: (attempt: Int, rangeStart: Long?) -> ScriptedResponse) {
    handlers[path] = handler
    hitCounts[path] = AtomicInteger(0)
  }

  fun routeBytes(path: String, bytes: ByteArray) {
    route(path) { _, _ -> ScriptedResponse.ServeBytes(bytes) }
  }

  private fun handleClient(client: Socket) {
    client.use { sock ->
      sock.soTimeout = 10_000
      val input = BufferedInputStream(sock.getInputStream())
      val output = BufferedOutputStream(sock.getOutputStream())
      val requestLine = readLineCrlf(input) ?: return
      val parts = requestLine.split(' ')
      if (parts.size < 2) return
      val method = parts[0]
      val path = parts[1]

      val headers = LinkedHashMap<String, String>()
      while (true) {
        val line = readLineCrlf(input) ?: break
        if (line.isEmpty()) break
        val idx = line.indexOf(':')
        if (idx > 0) {
          headers[line.substring(0, idx).trim().lowercase()] = line.substring(idx + 1).trim()
        }
      }
      requests += RecordedRequest(method, path, headers)

      val rangeStart = headers["range"]?.let { raw ->
        Regex("^bytes=(\\d+)-$").matchEntire(raw)?.groupValues?.get(1)?.toLongOrNull()
      }

      val (handler, attempt) = synchronized(this) {
        val h = handlers[path]
        val n = hitCounts[path]?.incrementAndGet() ?: 1
        h to n
      }

      val script = handler?.invoke(attempt, rangeStart) ?: ScriptedResponse.StatusCode(404, "not found")
      when (script) {
        is ScriptedResponse.StatusCode -> {
          val body = script.body.toByteArray(Charsets.UTF_8)
          writeStatus(output, script.code, "Error")
          writeHeader(output, "Content-Length", body.size.toString())
          writeHeader(output, "Connection", "close")
          output.write("\r\n".toByteArray(Charsets.US_ASCII))
          output.write(body)
          output.flush()
        }
        is ScriptedResponse.Redirect -> {
          writeStatus(output, script.code, "Found")
          writeHeader(output, "Location", script.location)
          writeHeader(output, "Content-Length", "0")
          writeHeader(output, "Connection", "close")
          output.write("\r\n".toByteArray(Charsets.US_ASCII))
          output.flush()
        }
        is ScriptedResponse.ServeBytes -> {
          val full = script.bytes
          val from = if (rangeStart != null && rangeStart > 0L) rangeStart else 0L
          if (from >= full.size.toLong() && full.isNotEmpty()) {
            writeStatus(output, 416, "Range Not Satisfiable")
            writeHeader(output, "Content-Range", "bytes */${full.size}")
            writeHeader(output, "Content-Length", "0")
            writeHeader(output, "Connection", "close")
            output.write("\r\n".toByteArray(Charsets.US_ASCII))
            output.flush()
            return
          }

          val isPartial = from > 0L
          val slice = full.copyOfRange(from.toInt(), full.size)
          val announcedLen = script.contentLengthOverride ?: slice.size.toLong()
          if (isPartial) {
            writeStatus(output, 206, "Partial Content")
            val cr = if (script.badContentRange) {
              "bytes 0-${full.size - 1}/${full.size}"
            } else {
              "bytes $from-${full.size - 1}/${full.size}"
            }
            writeHeader(output, "Content-Range", cr)
          } else {
            writeStatus(output, 200, "OK")
          }
          writeHeader(output, "Content-Length", announcedLen.toString())
          writeHeader(output, "Connection", "close")
          output.write("\r\n".toByteArray(Charsets.US_ASCII))
          output.flush()

          val maxSend = script.cutAfterBytes?.coerceAtMost(slice.size) ?: slice.size
          var sent = 0
          val step = 4096
          while (sent < maxSend) {
            val n = minOf(step, maxSend - sent)
            output.write(slice, sent, n)
            output.flush()
            sent += n
            script.onFirstChunkSent?.countDown()
            script.pauseLatch?.await()
          }
          script.onAfterSend?.invoke()
        }
      }
    }
  }

  private fun writeStatus(out: BufferedOutputStream, code: Int, reason: String) {
    out.write("HTTP/1.1 $code $reason\r\n".toByteArray(Charsets.US_ASCII))
  }

  private fun writeHeader(out: BufferedOutputStream, name: String, value: String) {
    out.write("$name: $value\r\n".toByteArray(Charsets.US_ASCII))
  }

  private fun readLineCrlf(input: BufferedInputStream): String? {
    val buf = ByteArrayOutputStream()
    while (true) {
      val b = input.read()
      if (b == -1) {
        return if (buf.size() == 0) null else buf.toString(Charsets.US_ASCII.name())
      }
      if (b == '\n'.code) break
      if (b != '\r'.code) buf.write(b)
    }
    return buf.toString(Charsets.US_ASCII.name())
  }

  override fun close() {
    stopped = true
    runCatching { socket.close() }
    acceptThread.join(2000)
  }
}

/**
 * Test-only [DownloadHost] allowing loopback HTTP strictly to a single [LocalModelServer] port,
 * while exercising all real redirect, Range, header, space, and Wi-Fi-only logic.
 */
internal class LocalTestDownloadHost(
  private val root: File,
  private val allowedPort: Int,
  @Volatile var unmeteredValue: Boolean? = true,
  @Volatile var usableSpaceOverride: Long? = null,
) : DownloadHost {
  private val mobileChoices = HashMap<String, Boolean>()
  private val networkCallback = AtomicReference<((Boolean?) -> Unit)?>(null)

  @Volatile var onWatchRegistered: (((Boolean?) -> Unit) -> Unit)? = null

  override fun rootDir(): File = root

  override fun usableSpace(dir: File): Long = usableSpaceOverride ?: super.usableSpace(dir)

  @Synchronized
  override fun mobileDataChosen(modelId: String): Boolean = mobileChoices[modelId] == true

  @Synchronized
  override fun setMobileDataChosen(modelId: String, chosen: Boolean) {
    mobileChoices[modelId] = chosen
  }

  @Synchronized
  override fun clearMobileDataChosen(modelId: String) {
    mobileChoices.remove(modelId)
  }

  override fun unmetered(): Boolean? = unmeteredValue

  override fun watchNetwork(onNetworkChanged: (unmetered: Boolean?) -> Unit): (() -> Unit) {
    networkCallback.set(onNetworkChanged)
    onWatchRegistered?.invoke(onNetworkChanged)
    return { networkCallback.compareAndSet(onNetworkChanged, null) }
  }

  fun simulateNetworkChanged(unmetered: Boolean?) {
    unmeteredValue = unmetered
    networkCallback.get()?.invoke(unmetered)
  }

  fun simulateWifiConnected() {
    simulateNetworkChanged(true)
  }

  override fun isAllowedUrl(url: URL): Boolean {
    if (ModelUrlPolicy.isSafeHttps(url)) return true
    return url.protocol == "http" &&
      url.host == "127.0.0.1" &&
      url.port == allowedPort &&
      url.userInfo == null
  }

  override fun isAllowedCatalogUrl(raw: String): Boolean {
    if (ModelUrlPolicy.isPinnedHttpsUrl(raw)) return true
    val parsed = runCatching { URL(raw) }.getOrNull() ?: return false
    return isAllowedUrl(parsed)
  }

  override fun openHop(url: URL, from: Long): TransferConnection {
    if (unmeteredValue == null) {
      throw IOException("no active network")
    }
    val conn = url.openConnection() as HttpURLConnection
    conn.instanceFollowRedirects = false
    conn.connectTimeout = 5_000
    conn.readTimeout = 10_000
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

  companion object {
    fun sha256Hex(bytes: ByteArray): String {
      val md = MessageDigest.getInstance("SHA-256")
      return ModelUrlPolicy.hexDigest(md.digest(bytes))
    }
  }
}
