// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.URL
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal interface TransferConnection {
  val responseCode: Int
  fun header(name: String): String?
  fun inputStream(): InputStream
  fun disconnect()
}

internal interface DownloadHost {
  fun rootDir(): File
  fun usableSpace(dir: File): Long = dir.usableSpace
  fun mobileDataChosen(modelId: String): Boolean
  fun setMobileDataChosen(modelId: String, chosen: Boolean)
  fun clearMobileDataChosen(modelId: String)
  fun unmetered(): Boolean?
  /**
   * Registers a network callback invoked when default-network meteredness changes (`true` =
   * unmetered, `false` = metered, `null` = absent or unknown).
   */
  fun watchNetwork(onNetworkChanged: (unmetered: Boolean?) -> Unit): (() -> Unit)?
  /** Opens one HTTP(S) hop for [url] at byte offset [from] without following redirects. */
  fun openHop(url: URL, from: Long): TransferConnection
  /** Validates every URL hop (initial URL and every redirect target). Production is HTTPS-only. */
  fun isAllowedUrl(url: URL): Boolean = ModelUrlPolicy.isSafeHttps(url)
  /** Validates URLs registered via [SirenModels.add]. Production is pinned HTTPS-only. */
  fun isAllowedCatalogUrl(raw: String): Boolean = ModelUrlPolicy.isPinnedHttpsUrl(raw)
}

/**
 * Pure-Kotlin multi-file download, resume, verification, and atomic install state machine for one
 * model entry (adapted from Roar's `ModelDownload.kt`).
 *
 * Layout under `<root>/<id>/`:
 * - `current`: atomically replaced pointer containing `rev-<rev16>\n`.
 * - `rev-<rev16>/`: fully verified installed model folder (`siren.json` + all files).
 * - `staging-<rev16>/`: partial download area (files download to `<path>.part` then move atomically
 *   to `<path>` after SHA-256 verification).
 *
 * An update downloads into `staging-<newRev>/` and never disturbs `rev-<oldRev>/` or `current`
 * until every file is verified and the new folder is moved into place.
 */
internal class ModelDownloader(
  initialEntry: CatalogEntry,
  private val host: DownloadHost,
  private val spawnThread: (name: String, body: () -> Unit) -> Unit = { name, body ->
    Thread(body, name).start()
  },
) {
  private class Failure(val error: DownloadError, val detail: String) : Exception(detail)
  private class Stopped : Exception()
  private class NeedsWifi : Exception()

  private data class PendingNotify(
    val state: ModelState,
    val targets: List<(ModelState) -> Unit>,
  )

  private data class StartAction(
    val pending: PendingNotify? = null,
    val oldUnreg: (() -> Unit)? = null,
    val spawn: (() -> Unit)? = null,
    val installWatcherEpoch: Int? = null,
    val recheckWaiting: Boolean = false,
  )

  private val lock = Any()

  @Volatile
  var entry: CatalogEntry = initialEntry
    private set

  @Volatile
  private var currentState: ModelState = ModelState.Missing

  private val listeners = LinkedHashSet<(ModelState) -> Unit>()

  private var closed = false
  private var running = false
  private var waiting = false
  private var generation = 0
  private var activeConnection: TransferConnection? = null
  private var unregisterNetwork: (() -> Unit)? = null
  private var watcherRegistering = false
  private var watcherEpoch = 0

  init {
    currentState = if (installedFolder() != null) ModelState.Ready else ModelState.Missing
  }

  fun state(): ModelState = synchronized(lock) {
    if (!running && !waiting && currentState !is ModelState.Failed) {
      val ready = installedFolder() != null
      currentState = if (ready) ModelState.Ready else ModelState.Missing
    }
    currentState
  }

  /**
   * Switches this downloader to a newer catalog revision of the same model ID without modifying
   * any already-installed revision on disk. If a transfer for an older revision is active or
   * waiting, it is cancelled cleanly so it cannot overwrite the new revision.
   */
  fun updateEntry(newEntry: CatalogEntry) {
    require(newEntry.id == entry.id) { "cannot switch model id from ${entry.id} to ${newEntry.id}" }
    var conn: TransferConnection? = null
    var unregNet: (() -> Unit)? = null
    synchronized(lock) {
      val revChanged = entry.revisionTag() != newEntry.revisionTag()
      entry = newEntry
      if (revChanged && (running || waiting)) {
        generation++
        running = false
        waiting = false
        conn = activeConnection
        activeConnection = null
        unregNet = clearWatcherLocked()
      }
    }
    unregNet?.let { runCatching { it() } }
    if (conn != null) disconnectAsync(conn)
  }

  /**
   * Returns the verified installed model folder (suitable for `Siren.load`), or `null` if no valid
   * installed revision exists on disk.
   */
  fun installedFolder(): File? {
    val modelDir = modelRoot()
    val pointerFile = File(modelDir, POINTER_FILE)
    if (!pointerFile.isFile || Files.isSymbolicLink(pointerFile.toPath())) return null
    val revName = runCatching { pointerFile.readText(Charsets.UTF_8).trim() }.getOrNull()
    if (revName.isNullOrEmpty() || !revName.startsWith("rev-") || '/' in revName || ".." in revName) {
      return null
    }
    val revDir = File(modelDir, revName)
    if (!revDir.isDirectory || Files.isSymbolicLink(revDir.toPath())) return null
    val manifestFile = File(revDir, "siren.json")
    if (!manifestFile.isFile || Files.isSymbolicLink(manifestFile.toPath())) return null
    return if (validateInstalledFolder(revDir, manifestFile)) revDir else null
  }

  fun download(mobileData: Boolean, listener: (ModelState) -> Unit) {
    var action: StartAction? = null
    synchronized(lock) {
      if (closed) return
      listeners += listener
      val target = entry
      if (!target.published) {
        val fail = ModelState.Failed(DownloadError.UNSUPPORTED, "model '${target.id}' is not published")
        action = StartAction(pending = transitionLocked(fail, clearListeners = true))
      } else if (target.files.any { it.urls.isEmpty() }) {
        val fail = ModelState.Failed(DownloadError.UNSUPPORTED, "model '${target.id}' has a file with no download URL")
        action = StartAction(pending = transitionLocked(fail, clearListeners = true))
      } else {
        if (mobileData) {
          host.setMobileDataChosen(target.id, true)
        }
        if (isTargetRevisionInstalledLocked(target)) {
          val oldUnreg = clearWatcherLocked()
          action = StartAction(
            pending = transitionLocked(ModelState.Ready, forceNotify = listener, clearListeners = true),
            oldUnreg = oldUnreg,
          )
        } else if (running) {
          val oldUnreg = if (mobileData) clearWatcherLocked() else null
          // Notify newly attached listener of current active progress outside lock.
          action = StartAction(
            pending = PendingNotify(currentState, listOf(listener)),
            oldUnreg = oldUnreg,
          )
        } else {
          action = beginTransferLocked(target, mobileData = mobileData, forceNotify = listener)
        }
      }
    }
    action?.let { executeStartAction(it) }
  }

  /** Cancels an active or waiting download while preserving partial files for resume. */
  fun pause() {
    val conn: TransferConnection?
    val unregNet: (() -> Unit)?
    val pending: PendingNotify?
    synchronized(lock) {
      if (closed) return
      generation++
      running = false
      waiting = false
      conn = activeConnection
      activeConnection = null
      unregNet = clearWatcherLocked()
      val next = if (installedFolder() != null) ModelState.Ready else ModelState.Missing
      pending = transitionLocked(next, clearListeners = true)
    }
    unregNet?.let { runCatching { it() } }
    if (conn != null) disconnectAsync(conn)
    dispatch(pending)
  }

  /** Stops any active download and deletes all installed and staged files for this model. */
  fun delete() {
    val conn: TransferConnection?
    val unregNet: (() -> Unit)?
    val pending: PendingNotify?
    val modelId = entry.id
    synchronized(lock) {
      generation++
      running = false
      waiting = false
      conn = activeConnection
      activeConnection = null
      unregNet = clearWatcherLocked()
      modelRoot().deleteRecursively()
      host.clearMobileDataChosen(modelId)
      pending = if (!closed) {
        transitionLocked(ModelState.Missing, clearListeners = true)
      } else {
        listeners.clear()
        null
      }
    }
    unregNet?.let { runCatching { it() } }
    if (conn != null) disconnectAsync(conn)
    dispatch(pending)
  }

  fun close() {
    val conn: TransferConnection?
    val unregNet: (() -> Unit)?
    synchronized(lock) {
      if (closed) return
      closed = true
      generation++
      running = false
      waiting = false
      listeners.clear()
      conn = activeConnection
      activeConnection = null
      unregNet = clearWatcherLocked()
    }
    unregNet?.let { runCatching { it() } }
    if (conn != null) disconnectAsync(conn)
  }

  private fun modelRoot(): File = File(host.rootDir(), entry.id)

  private fun isTargetRevisionInstalledLocked(target: CatalogEntry): Boolean {
    val pointer = File(modelRoot(), POINTER_FILE)
    if (!pointer.isFile) return false
    val expectedName = "rev-${target.revisionTag()}"
    val actual = runCatching { pointer.readText(Charsets.UTF_8).trim() }.getOrNull() ?: return false
    if (actual != expectedName) return false
    val revDir = File(modelRoot(), expectedName)
    return validateInstalledFolder(revDir, File(revDir, "siren.json"))
  }

  private fun clearWatcherLocked(): (() -> Unit)? {
    watcherEpoch++
    watcherRegistering = false
    val old = unregisterNetwork
    unregisterNetwork = null
    return old
  }

  private fun ensureWatcherEpochLocked(): Int? {
    if (unregisterNetwork != null || watcherRegistering) return null
    watcherRegistering = true
    return ++watcherEpoch
  }

  private fun beginTransferLocked(
    target: CatalogEntry,
    mobileData: Boolean,
    forceNotify: ((ModelState) -> Unit)? = null,
  ): StartAction {
    val allowMobile = mobileData || host.mobileDataChosen(target.id)
    if (ModelUrlPolicy.waitsForWifi(allowMobile, host.unmetered())) {
      running = false
      waiting = true
      val pending = transitionLocked(ModelState.Waiting, forceNotify = forceNotify)
      val watchEp = ensureWatcherEpochLocked()
      return StartAction(
        pending = pending,
        installWatcherEpoch = watchEp,
        recheckWaiting = watchEp == null,
      )
    }

    val oldUnreg = if (allowMobile) clearWatcherLocked() else null
    running = true
    waiting = false
    val mine = ++generation
    val stagingDir = File(modelRoot(), "staging-${target.revisionTag()}")
    val initialDone = stagedBytes(stagingDir, target)
    val startPending = transitionLocked(
      ModelState.Downloading(
        bytesDownloaded = initialDone,
        totalBytes = target.totalBytes,
        percent = percent(initialDone, target.totalBytes),
      ),
      forceNotify = forceNotify,
    )
    val watchEp = if (!allowMobile) ensureWatcherEpochLocked() else null

    return StartAction(
      pending = startPending,
      oldUnreg = oldUnreg,
      installWatcherEpoch = watchEp,
      spawn = { launchWorker(target, stagingDir, mine) },
    )
  }

  private fun executeStartAction(action: StartAction) {
    action.oldUnreg?.let { runCatching { it() } }
    dispatch(action.pending)
    if (action.installWatcherEpoch != null) {
      installWatcher(action.installWatcherEpoch)
    } else if (action.recheckWaiting) {
      recheckWaitingState()
    }
    action.spawn?.invoke()
  }

  private fun installWatcher(epoch: Int) {
    val unreg = runCatching {
      host.watchNetwork { nowUnmetered ->
        handleNetworkChanged(nowUnmetered)
      }
    }.getOrNull()
    var disposeUnreg: (() -> Unit)? = null
    var abortConn: TransferConnection? = null
    var followUp: StartAction? = null
    synchronized(lock) {
      val allowMobile = host.mobileDataChosen(entry.id)
      val stillRelevant = !closed && watcherEpoch == epoch &&
        (waiting || (running && !allowMobile))
      if (!stillRelevant) {
        if (watcherEpoch == epoch) watcherRegistering = false
        disposeUnreg = unreg
      } else {
        watcherRegistering = false
        unregisterNetwork = unreg
        // Re-check current network state after registration so a change that happened before or
        // during watchNetwork registration can never be lost.
        val nowUnmetered = host.unmetered()
        if (waiting && !running && !ModelUrlPolicy.waitsForWifi(allowMobile, nowUnmetered)) {
          followUp = beginTransferLocked(entry, mobileData = false)
        } else if (running && !allowMobile && ModelUrlPolicy.waitsForWifi(false, nowUnmetered)) {
          generation++
          running = false
          waiting = true
          abortConn = activeConnection
          activeConnection = null
          followUp = StartAction(pending = transitionLocked(ModelState.Waiting))
        }
      }
    }
    disposeUnreg?.let { runCatching { it() } }
    if (abortConn != null) disconnectAsync(abortConn!!)
    followUp?.let { executeStartAction(it) }
  }

  private fun recheckWaitingState() {
    var followUp: StartAction? = null
    synchronized(lock) {
      if (!closed && waiting && !running &&
        !ModelUrlPolicy.waitsForWifi(host.mobileDataChosen(entry.id), host.unmetered())
      ) {
        followUp = beginTransferLocked(entry, mobileData = false)
      }
    }
    followUp?.let { executeStartAction(it) }
  }

  private fun handleNetworkChanged(nowUnmetered: Boolean?) {
    var abortConn: TransferConnection? = null
    var followUp: StartAction? = null
    synchronized(lock) {
      if (closed) return
      val allowMobile = host.mobileDataChosen(entry.id)
      if (waiting && !running) {
        if (!ModelUrlPolicy.waitsForWifi(allowMobile, nowUnmetered)) {
          followUp = beginTransferLocked(entry, mobileData = false)
        }
      } else if (running && !allowMobile && ModelUrlPolicy.waitsForWifi(false, nowUnmetered)) {
        // Default network became metered or was lost mid-transfer: abort the active socket
        // immediately, keep partial files and listeners, and wait for unmetered Wi-Fi.
        generation++
        running = false
        waiting = true
        abortConn = activeConnection
        activeConnection = null
        val watchEp = ensureWatcherEpochLocked()
        followUp = StartAction(
          pending = transitionLocked(ModelState.Waiting),
          installWatcherEpoch = watchEp,
          recheckWaiting = watchEp == null,
        )
      }
    }
    if (abortConn != null) disconnectAsync(abortConn!!)
    followUp?.let { executeStartAction(it) }
  }

  private fun launchWorker(target: CatalogEntry, stagingDir: File, mine: Int) {
    val stillOwned = synchronized(lock) { !closed && running && generation == mine }
    if (!stillOwned) return

    spawnThread("siren-dl-${target.id}") {
      val outcome: ModelState? = try {
        downloadAndInstall(target, stagingDir, mine)
        ModelState.Ready
      } catch (_: Stopped) {
        null
      } catch (_: NeedsWifi) {
        ModelState.Waiting
      } catch (e: Failure) {
        ModelState.Failed(e.error, e.detail)
      } catch (e: IOException) {
        val spaceDir = host.rootDir().apply { mkdirs() }
        val err = if (host.usableSpace(spaceDir) < MIN_FREE_HEADROOM_BYTES) {
          DownloadError.SPACE
        } else {
          DownloadError.CONNECTION
        }
        ModelState.Failed(err, e.message ?: "I/O error during download")
      } catch (e: Exception) {
        ModelState.Failed(DownloadError.SERVER, e.message ?: "unexpected download error")
      }

      val finishAction: StartAction? = synchronized(lock) {
        if (closed || generation != mine) {
          null
        } else {
          running = false
          val enterWaiting = outcome == ModelState.Waiting ||
            (outcome is ModelState.Failed &&
              outcome.error == DownloadError.CONNECTION &&
              ModelUrlPolicy.waitsForWifi(host.mobileDataChosen(target.id), host.unmetered()))
          when {
            outcome == null -> null
            enterWaiting -> {
              waiting = true
              val watchEp = ensureWatcherEpochLocked()
              StartAction(
                pending = transitionLocked(ModelState.Waiting),
                installWatcherEpoch = watchEp,
                recheckWaiting = watchEp == null,
              )
            }
            else -> {
              if (outcome == ModelState.Ready) {
                host.clearMobileDataChosen(target.id)
              }
              val oldUnreg = clearWatcherLocked()
              StartAction(
                pending = transitionLocked(outcome, clearListeners = true),
                oldUnreg = oldUnreg,
              )
            }
          }
        }
      }
      finishAction?.let { executeStartAction(it) }
    }
  }

  private fun downloadAndInstall(target: CatalogEntry, stagingDir: File, mine: Int) {
    val root = host.rootDir()
    if (!root.exists() && !root.mkdirs() && !root.isDirectory) {
      throw Failure(DownloadError.SPACE, "failed to create models directory")
    }
    val modelDir = modelRoot()
    if (!modelDir.exists() && !modelDir.mkdirs() && !modelDir.isDirectory) {
      throw Failure(DownloadError.SPACE, "failed to create model folder")
    }
    if (!stagingDir.exists() && !stagingDir.mkdirs() && !stagingDir.isDirectory) {
      throw Failure(DownloadError.SPACE, "failed to create staging folder")
    }

    // Free space check upfront across all remaining bytes in this revision.
    val alreadyStaged = stagedBytes(stagingDir, target)
    val remaining = maxOf(0L, target.totalBytes - alreadyStaged)
    if (host.usableSpace(root) <= remaining + MIN_FREE_HEADROOM_BYTES) {
      throw Failure(DownloadError.SPACE, "insufficient free storage for model '${target.id}'")
    }

    var completedBytes = 0L
    for (file in target.files) {
      checkOwned(mine)
      val destFile = File(stagingDir, file.path)
      if (destFile.isFile && destFile.length() == file.size && sha256Hex(destFile) == file.sha256) {
        completedBytes += file.size
        emitProgress(mine, completedBytes, target.totalBytes)
        continue
      }
      checkWifiAllowed(target, mine)
      if (destFile.exists()) {
        owned(mine) { destFile.delete() }
      }
      downloadOneFile(target, file, stagingDir, destFile, completedBytes, target.totalBytes, mine)
      completedBytes += file.size
      emitProgress(mine, completedBytes, target.totalBytes)
    }

    checkOwned(mine)
    val verifyPending = synchronized(lock) {
      if (closed || generation != mine) throw Stopped()
      transitionLocked(ModelState.Verifying)
    }
    dispatch(verifyPending)

    // Final full verification pass of every staged file before writing siren.json and activating.
    for (file in target.files) {
      checkOwned(mine)
      val staged = File(stagingDir, file.path)
      if (!staged.isFile || staged.length() != file.size) {
        throw Failure(DownloadError.VERIFICATION, "file '${file.path}' size mismatch during verification")
      }
      val actualSha = sha256Hex(staged)
      if (actualSha != file.sha256) {
        owned(mine) { staged.delete() }
        throw Failure(DownloadError.VERIFICATION, "file '${file.path}' SHA-256 mismatch during verification")
      }
    }

    // Atomically write siren.json into stagingDir.
    val manifestTmp = File(stagingDir, "siren.json.tmp")
    val manifestFile = File(stagingDir, "siren.json")
    owned(mine) {
      FileOutputStream(manifestTmp).use { out ->
        out.write(target.toSirenManifestJson().toByteArray(Charsets.UTF_8))
        out.flush()
        runCatching { out.fd.sync() }
      }
      if (!atomicMove(manifestTmp, manifestFile)) {
        manifestTmp.delete()
        throw Failure(DownloadError.SPACE, "failed to write siren.json")
      }
    }

    // Atomically move stagingDir -> rev-<rev16> and flip `current` pointer.
    val revName = "rev-${target.revisionTag()}"
    val revDir = File(modelDir, revName)
    val pointerFile = File(modelDir, POINTER_FILE)
    val pointerTmp = File(modelDir, "$POINTER_FILE.tmp")

    owned(mine) {
      if (revDir.exists()) {
        revDir.deleteRecursively()
      }
      if (!atomicMove(stagingDir, revDir)) {
        throw Failure(DownloadError.SPACE, "failed to move verified model folder into place")
      }
      FileOutputStream(pointerTmp).use { out ->
        out.write("$revName\n".toByteArray(Charsets.UTF_8))
        out.flush()
        runCatching { out.fd.sync() }
      }
      if (!atomicMove(pointerTmp, pointerFile)) {
        pointerTmp.delete()
        throw Failure(DownloadError.SPACE, "failed to update active model pointer")
      }
      // Clean up superseded revisions and any stale staging folders AFTER the new pointer is in place.
      modelDir.listFiles()?.forEach { child ->
        if (child.isDirectory && ((child.name.startsWith("rev-") && child.name != revName) || child.name.startsWith("staging-"))) {
          child.deleteRecursively()
        }
      }
    }
  }

  private fun downloadOneFile(
    target: CatalogEntry,
    file: CatalogFile,
    stagingDir: File,
    destFile: File,
    completedPrefixBytes: Long,
    modelTotalBytes: Long,
    mine: Int,
  ) {
    val parent = destFile.parentFile
    if (parent != null && !parent.exists() && !parent.mkdirs() && !parent.isDirectory) {
      throw Failure(DownloadError.SPACE, "failed to create folder for '${file.path}'")
    }
    val partFile = File(destFile.parentFile ?: stagingDir, "${destFile.name}.part")
    var lastFailure: Failure? = null

    // Note: if an earlier URL disconnects mid-stream (IOException), the partial file is kept so the
    // next address can resume via Range; if those partial bytes were corrupt, SHA-256 verification
    // deletes the .part file and the single clean retry from byte 0 on that mirror recovers safely.
    for (rawUrl in file.urls) {
      checkWifiAllowed(target, mine)
      try {
        val resumedBefore = owned(mine) { partFile.isFile && partFile.length() > 0L }
        val ok = transferFromUrl(
          target = target,
          rawUrl = rawUrl,
          file = file,
          partFile = partFile,
          destFile = destFile,
          completedPrefixBytes = completedPrefixBytes,
          modelTotalBytes = modelTotalBytes,
          mine = mine,
        )
        if (ok) return
        // If a resumed partial failed SHA-256, retry once cleanly from byte 0 on the same URL.
        if (resumedBefore) {
          checkWifiAllowed(target, mine)
          val retryOk = transferFromUrl(
            target = target,
            rawUrl = rawUrl,
            file = file,
            partFile = partFile,
            destFile = destFile,
            completedPrefixBytes = completedPrefixBytes,
            modelTotalBytes = modelTotalBytes,
            mine = mine,
          )
          if (retryOk) return
        }
        lastFailure = Failure(DownloadError.VERIFICATION, "SHA-256 mismatch for '${file.path}'")
      } catch (s: Stopped) {
        throw s
      } catch (w: NeedsWifi) {
        throw w
      } catch (f: Failure) {
        if (f.error == DownloadError.SPACE) throw f
        // Discard corrupt partial if server returned bad bytes/size before trying next address.
        if (f.error == DownloadError.VERIFICATION || f.error == DownloadError.SERVER) {
          owned(mine) { if (partFile.exists()) partFile.delete() }
        }
        lastFailure = f
      } catch (io: IOException) {
        checkWifiAllowed(target, mine)
        val spaceDir = host.rootDir()
        if (host.usableSpace(spaceDir) < MIN_FREE_HEADROOM_BYTES) {
          throw Failure(DownloadError.SPACE, "out of storage while downloading '${file.path}'")
        }
        lastFailure = Failure(DownloadError.CONNECTION, io.message ?: "connection interrupted")
      }
    }

    throw lastFailure ?: Failure(DownloadError.SERVER, "all addresses failed for '${file.path}'")
  }

  /** Returns `false` (after deleting [partFile]) when downloaded bytes fail SHA-256 verification. */
  private fun transferFromUrl(
    target: CatalogEntry,
    rawUrl: String,
    file: CatalogFile,
    partFile: File,
    destFile: File,
    completedPrefixBytes: Long,
    modelTotalBytes: Long,
    mine: Int,
  ): Boolean {
    val expectedSize = file.size
    owned(mine) {
      if (partFile.isFile && partFile.length() > expectedSize) {
        partFile.delete()
      }
    }

    val digest = MessageDigest.getInstance("SHA-256")
    var total = owned(mine) { if (partFile.isFile) partFile.length() else 0L }
    if (total > 0L) {
      partFile.inputStream().use { input ->
        pump(input, mine) { buf, n -> digest.update(buf, 0, n) }
      }
    }

    // If partFile already has the exact expected length, verify immediately without a network call.
    if (total == expectedSize) {
      return finishPart(file, partFile, destFile, total, digest.digest(), mine)
    }

    var http = openUrl(target, rawUrl, total, mine)
    if (total > 0L) {
      val badResume = if (http == null) {
        total < expectedSize
      } else {
        http.responseCode == 206 && !ModelUrlPolicy.resumes(http.header("Content-Range"), total, expectedSize)
      }
      if (badResume) {
        if (http != null) {
          clearConnection(http)
          runCatching { http.disconnect() }
        }
        owned(mine) { partFile.delete() }
        total = 0L
        digest.reset()
        http = openUrl(target, rawUrl, 0L, mine)
          ?: throw Failure(DownloadError.SERVER, "unexpected 416 from byte 0 for '${file.path}'")
      }
    }

    if (http != null) {
      try {
        when (http.responseCode) {
          200 -> {
            val cl = http.header("Content-Length")?.trim()?.toLongOrNull()
            if (cl != null && cl != expectedSize) {
              throw Failure(DownloadError.SERVER, "unexpected Content-Length $cl (expected $expectedSize) for '${file.path}'")
            }
            total = 0L
            digest.reset()
          }
          206 -> {
            if (!ModelUrlPolicy.resumes(http.header("Content-Range"), total, expectedSize)) {
              throw Failure(DownloadError.SERVER, "invalid Content-Range for '${file.path}'")
            }
          }
          else -> throw Failure(DownloadError.SERVER, "unexpected HTTP ${http.responseCode} for '${file.path}'")
        }

        val remaining = maxOf(0L, expectedSize - total)
        if (host.usableSpace(host.rootDir()) <= remaining + MIN_FREE_HEADROOM_BYTES) {
          throw Failure(DownloadError.SPACE, "insufficient free storage for '${file.path}'")
        }

        http.inputStream().use { input ->
          owned(mine) { FileOutputStream(partFile, total > 0L) }.use { output ->
            var lastPercent = -1
            pump(input, mine) { buf, count ->
              total += count
              if (total > expectedSize) {
                throw Failure(DownloadError.SERVER, "server sent more bytes than expected for '${file.path}'")
              }
              digest.update(buf, 0, count)
              checkOwned(mine)
              output.write(buf, 0, count)
              val modelDone = completedPrefixBytes + total
              val pct = percent(modelDone, modelTotalBytes)
              if (pct != lastPercent) {
                lastPercent = pct
                val pending = owned(mine) {
                  transitionLocked(ModelState.Downloading(modelDone, modelTotalBytes, pct))
                }
                dispatch(pending)
              }
            }
            checkOwned(mine)
            output.flush()
            runCatching { output.fd.sync() }
          }
        }
      } finally {
        clearConnection(http)
        runCatching { http.disconnect() }
      }
    }

    checkOwned(mine)
    if (total < expectedSize) {
      throw IOException("connection closed early at $total/$expectedSize bytes for '${file.path}'")
    }
    return finishPart(file, partFile, destFile, total, digest.digest(), mine)
  }

  private fun finishPart(
    file: CatalogFile,
    partFile: File,
    destFile: File,
    total: Long,
    digest: ByteArray,
    mine: Int,
  ): Boolean {
    if (total != file.size || ModelUrlPolicy.hexDigest(digest) != file.sha256) {
      owned(mine) { partFile.delete() }
      return false
    }
    owned(mine) {
      if (!atomicMove(partFile, destFile)) {
        partFile.delete()
        throw Failure(DownloadError.SPACE, "failed to finalize '${file.path}'")
      }
    }
    return true
  }

  private fun openUrl(entryTarget: CatalogEntry, rawUrl: String, from: Long, mine: Int): TransferConnection? {
    var target = try {
      URL(rawUrl)
    } catch (_: Exception) {
      throw Failure(DownloadError.SERVER, "malformed URL")
    }
    repeat(MAX_REDIRECTS + 1) {
      checkWifiAllowed(entryTarget, mine)
      if (!host.isAllowedUrl(target)) {
        throw Failure(DownloadError.SERVER, "disallowed URL scheme or redirect target")
      }
      val conn = host.openHop(target, from)
      registerConnection(mine, conn)
      var keepOpen = false
      try {
        when (conn.responseCode) {
          200, 206 -> {
            keepOpen = true
            return conn
          }
          416 -> return null
          301, 302, 303, 307, 308 -> {
            val location = conn.header("Location")
              ?: throw Failure(DownloadError.SERVER, "redirect without Location header")
            target = try {
              URL(target, location)
            } catch (_: Exception) {
              throw Failure(DownloadError.SERVER, "invalid redirect Location")
            }
          }
          else -> throw Failure(DownloadError.SERVER, "HTTP ${conn.responseCode}")
        }
      } finally {
        if (!keepOpen) {
          clearConnection(conn)
          runCatching { conn.disconnect() }
        }
      }
    }
    throw Failure(DownloadError.SERVER, "too many HTTP redirects")
  }

  private fun checkWifiAllowed(target: CatalogEntry, mine: Int) {
    checkOwned(mine)
    if (ModelUrlPolicy.waitsForWifi(host.mobileDataChosen(target.id), host.unmetered())) {
      throw NeedsWifi()
    }
  }

  private fun emitProgress(mine: Int, done: Long, total: Long) {
    val pending = synchronized(lock) {
      if (closed || generation != mine) throw Stopped()
      transitionLocked(ModelState.Downloading(done, total, percent(done, total)))
    }
    dispatch(pending)
  }

  private fun transitionLocked(
    next: ModelState,
    forceNotify: ((ModelState) -> Unit)? = null,
    clearListeners: Boolean = false,
  ): PendingNotify? {
    val changed = currentState != next
    currentState = next
    val targets = when {
      changed -> listeners.toList()
      forceNotify != null -> listOf(forceNotify)
      else -> emptyList()
    }
    if (clearListeners) {
      listeners.clear()
    }
    return if (targets.isEmpty()) null else PendingNotify(next, targets)
  }

  private fun dispatch(pending: PendingNotify?) {
    if (pending == null) return
    for (cb in pending.targets) {
      runCatching { cb(pending.state) }
    }
  }

  private fun checkOwned(mine: Int) {
    synchronized(lock) {
      if (closed || generation != mine) throw Stopped()
    }
  }

  private fun <T> owned(mine: Int, action: () -> T): T = synchronized(lock) {
    if (closed || generation != mine) throw Stopped()
    action()
  }

  private fun registerConnection(mine: Int, conn: TransferConnection) {
    val stillOwned = synchronized(lock) {
      if (closed || generation != mine) {
        false
      } else {
        activeConnection = conn
        true
      }
    }
    if (!stillOwned) {
      runCatching { conn.disconnect() }
      throw Stopped()
    }
  }

  private fun clearConnection(conn: TransferConnection) {
    synchronized(lock) {
      if (activeConnection === conn) activeConnection = null
    }
  }

  private fun disconnectAsync(conn: TransferConnection) {
    Thread({ runCatching { conn.disconnect() } }, "siren-dl-disconnect").apply {
      isDaemon = true
      start()
    }
  }

  private inline fun pump(input: InputStream, mine: Int, each: (ByteArray, Int) -> Unit) {
    val buffer = ByteArray(65_536)
    while (true) {
      checkOwned(mine)
      val count = input.read(buffer)
      if (count == -1) break
      if (count == 0) continue
      each(buffer, count)
    }
  }

  private fun stagedBytes(stagingDir: File, target: CatalogEntry): Long {
    if (!stagingDir.isDirectory) return 0L
    var sum = 0L
    for (f in target.files) {
      val complete = File(stagingDir, f.path)
      val part = File(complete.parentFile ?: stagingDir, "${complete.name}.part")
      sum += when {
        complete.isFile -> complete.length().coerceAtMost(f.size)
        part.isFile -> part.length().coerceAtMost(f.size)
        else -> 0L
      }
    }
    return sum
  }

  private fun validateInstalledFolder(revDir: File, manifestFile: File): Boolean {
    val text = runCatching { manifestFile.readText(Charsets.UTF_8) }.getOrNull() ?: return false
    val obj = runCatching { MiniJson.parseObject(text) }.getOrNull() ?: return false
    @Suppress("UNCHECKED_CAST")
    val filesObj = obj["files"] as? Map<String, Any?> ?: return false
    if (filesObj.isEmpty()) return false
    for ((_, rawMeta) in filesObj) {
      @Suppress("UNCHECKED_CAST")
      val meta = rawMeta as? Map<String, Any?> ?: return false
      val path = meta["path"] as? String ?: return false
      val size = meta["size"] as? Long ?: return false
      val sha = meta["sha256"] as? String ?: return false
      if (!ModelUrlPolicy.isSafeRelativePath(path) || size <= 0L || !ModelUrlPolicy.isValidSha256(sha)) {
        return false
      }
      val f = File(revDir, path)
      if (!f.isFile || Files.isSymbolicLink(f.toPath()) || f.length() != size) return false
    }
    return true
  }

  private fun sha256Hex(file: File): String? = runCatching {
    val md = MessageDigest.getInstance("SHA-256")
    file.inputStream().use { input ->
      val buf = ByteArray(65_536)
      while (true) {
        val n = input.read(buf)
        if (n < 0) break
        if (n > 0) md.update(buf, 0, n)
      }
    }
    ModelUrlPolicy.hexDigest(md.digest())
  }.getOrNull()

  private fun percent(done: Long, total: Long): Int =
    if (total <= 0L) 0 else (done.coerceIn(0L, total) * 100L / total).toInt().coerceAtMost(99)

  private fun atomicMove(from: File, to: File): Boolean = try {
    Files.move(
      from.toPath(),
      to.toPath(),
      StandardCopyOption.ATOMIC_MOVE,
      StandardCopyOption.REPLACE_EXISTING,
    )
    true
  } catch (_: AtomicMoveNotSupportedException) {
    runCatching {
      Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING)
      true
    }.getOrDefault(false)
  } catch (_: Throwable) {
    false
  }

  companion object {
    internal const val USER_AGENT = "siren-model-download/1"
    private const val POINTER_FILE = "current"
    private const val MAX_REDIRECTS = 5
    private const val MIN_FREE_HEADROOM_BYTES = 8_000_000L
  }
}
