// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)
package dev.azaeldrm.siren

import android.content.Context
import java.io.File

/**
 * Optional catalog and verified HTTPS downloader for Siren speech models (SPEC §5.3).
 *
 * Lives in a separate AAR (`android-models`) so apps that bundle their own model folders never
 * acquire network permissions from `android-core`.
 */
class SirenModels internal constructor(
  private val host: DownloadHost,
  builtInEntries: List<CatalogEntry>,
  private val supportsFamily: (String) -> Boolean,
) : AutoCloseable {

  /** Creates a [SirenModels] manager backed by Android private storage and [Siren.supportsFamily]. */
  constructor(context: Context) : this(
    host = AndroidDownloadHost(context),
    builtInEntries = GeneratedCatalog.entries,
    supportsFamily = { family -> Siren.supportsFamily(family) },
  )

  private val lock = Any()
  private val allKnownIds = LinkedHashSet<String>()
  private val entries = LinkedHashMap<String, CatalogEntry>()
  private val downloaders = LinkedHashMap<String, ModelDownloader>()
  private var closed = false

  init {
    for (entry in builtInEntries) {
      allKnownIds += entry.id
      // Hide unpublished models and families not compiled into this build.
      if (entry.published && supportsFamily(entry.family)) {
        entries[entry.id] = entry
        downloaders[entry.id] = ModelDownloader(entry, host)
      }
    }
  }

  /**
   * Available downloadable models: built-in published entries whose family is compiled into this
   * build, plus any custom models registered via [add].
   */
  val catalog: List<CatalogEntry>
    get() = synchronized(lock) { entries.values.toList() }

  /**
   * Registers an app-provided model entry under the same rules as `models/catalog.json` (valid
   * unique ID, compiled-in family, permissible licence, safe paths, pinned HTTPS addresses, sizes,
   * and SHA-256 digests).
   */
  fun add(entryJson: String): CatalogEntry = synchronized(lock) {
    checkNotClosedLocked()
    val parsed = ModelUrlPolicy.parseAndValidateCustomEntry(
      entryJson = entryJson,
      existingIds = allKnownIds,
      supportsFamily = supportsFamily,
      urlCheck = host::isAllowedCatalogUrl,
    )
    allKnownIds += parsed.id
    entries[parsed.id] = parsed
    downloaders[parsed.id] = ModelDownloader(parsed, host)
    parsed
  }

  /** Returns the current [ModelState] for [id]. */
  fun state(id: String): ModelState {
    val dl = synchronized(lock) { downloaders[id] } ?: return ModelState.Missing
    return dl.state()
  }

  /**
   * Starts or resumes downloading [id]. Waits for an unmetered (Wi-Fi) network by default unless
   * [mobileData] is `true` (once chosen, mobile-data permission persists until completion or [delete]).
   */
  fun download(
    id: String,
    mobileData: Boolean = false,
    listener: (ModelState) -> Unit,
  ) {
    val dl = synchronized(lock) {
      checkNotClosedLocked()
      downloaders[id]
        ?: throw IllegalArgumentException("unknown or unavailable model id '$id'")
    }
    dl.download(mobileData = mobileData, listener = listener)
  }

  /** Pauses an active or waiting download for [id], preserving partial files for resume. */
  fun pause(id: String) {
    val dl = synchronized(lock) { downloaders[id] } ?: return
    dl.pause()
  }

  /**
   * Returns the verified installed model folder for [id] (ready to pass to [Siren.load]), or `null`
   * if not installed.
   */
  fun folder(id: String): File? {
    val dl = synchronized(lock) { downloaders[id] } ?: return null
    return dl.installedFolder()
  }

  /** Stops any active download and removes all installed and partial files for [id]. */
  fun delete(id: String) {
    val dl = synchronized(lock) { downloaders[id] } ?: return
    dl.delete()
  }

  /** Stops all active transfers and unregisters network callbacks without deleting partial files. */
  override fun close() {
    val toClose = synchronized(lock) {
      if (closed) return
      closed = true
      downloaders.values.toList()
    }
    toClose.forEach { it.close() }
  }

  /** Internal helper for tests to simulate an app update supplying a newer revision of [entry]. */
  internal fun replaceCatalogEntryForUpdate(entry: CatalogEntry) {
    synchronized(lock) {
      checkNotClosedLocked()
      require(entry.id in entries) { "cannot update unknown model '${entry.id}'" }
      entries[entry.id] = entry
      downloaders.getValue(entry.id).updateEntry(entry)
    }
  }

  private fun checkNotClosedLocked() {
    if (closed) throw IllegalStateException("SirenModels is closed")
  }
}
