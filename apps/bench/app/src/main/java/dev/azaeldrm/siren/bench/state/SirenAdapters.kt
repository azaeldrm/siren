// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench.state

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import dev.azaeldrm.siren.CatalogEntry
import dev.azaeldrm.siren.ModelInfo
import dev.azaeldrm.siren.ModelState
import dev.azaeldrm.siren.Route
import dev.azaeldrm.siren.Siren
import dev.azaeldrm.siren.SirenModels
import dev.azaeldrm.siren.SirenOptions
import dev.azaeldrm.siren.SpeakListener
import dev.azaeldrm.siren.SpeakOptions
import dev.azaeldrm.siren.SpeakResult
import dev.azaeldrm.siren.Voice
import dev.azaeldrm.siren.bench.util.ProcMemory
import java.io.File
import org.json.JSONObject

/** Production [BenchEngine] delegating directly to [Siren]. */
class SirenBenchEngine(private val siren: Siren) : BenchEngine {
  override val model: ModelInfo
    get() = siren.model

  override val route: Route
    get() = siren.route

  override val voices: List<Voice>
    get() = siren.voices

  override fun speak(text: String, options: SpeakOptions, listener: SpeakListener): SpeakResult =
    siren.speak(text, options, listener)

  override fun cancel(job: Long) = siren.cancel(job)

  override fun yieldHardware(timeoutMs: Int): Boolean = siren.yieldHardware(timeoutMs)

  override fun resumeHardware() = siren.resumeHardware()

  override fun close() = siren.close()
}

/** Production [BenchEngineFactory] backed by [Siren.load] and [Siren.verifyModel]. */
class SirenBenchEngineFactory(context: Context) : BenchEngineFactory {
  private val appCtx: Context = context.applicationContext ?: context

  override fun load(modelDir: File, options: SirenOptions): BenchEngine =
    SirenBenchEngine(Siren.load(appCtx, modelDir, options))

  override fun verifyModel(modelDir: File) {
    Siren.verifyModel(modelDir)
  }
}

/**
 * Production [BenchCatalog] wrapping [SirenModels] plus sideloaded local model folders placed
 * in [localModelsDir] (e.g. over adb for unpublished models).
 */
class SirenBenchCatalog(
  context: Context,
  private val localModelsDir: File = File((context.applicationContext ?: context).filesDir, "sideloaded-models"),
) : BenchCatalog {
  private val models: SirenModels = SirenModels(context.applicationContext ?: context)

  override val catalog: List<CatalogEntry>
    get() = models.catalog

  override fun localModels(): List<LocalModelEntry> {
    val children = localModelsDir.listFiles() ?: return emptyList()
    val entries = ArrayList<LocalModelEntry>()
    for (dir in children) {
      if (!dir.isDirectory) continue
      val manifest = File(dir, "siren.json")
      if (!manifest.isFile) continue
      val parsed = parseLocalManifest(dir, manifest) ?: continue
      entries.add(parsed)
    }
    entries.sortWith(compareBy({ it.name }, { it.id }))
    return entries
  }

  override fun state(id: String): ModelState = models.state(id)

  override fun download(id: String, mobileData: Boolean, listener: (ModelState) -> Unit) {
    models.download(id, mobileData = mobileData, listener = listener)
  }

  override fun pause(id: String) = models.pause(id)

  override fun folder(id: String): File? = models.folder(id)

  override fun delete(id: String) {
    models.delete(id)
    val localRoot = runCatching { localModelsDir.canonicalFile }.getOrNull() ?: return
    val matching = localModels().firstOrNull { it.id == id } ?: return
    val target = runCatching { matching.folder.canonicalFile }.getOrNull() ?: return
    if (target.parentFile == localRoot) {
      target.deleteRecursively()
    }
  }

  override fun close() = models.close()

  private fun parseLocalManifest(dir: File, manifest: File): LocalModelEntry? = runCatching {
    val obj = JSONObject(manifest.readText(Charsets.UTF_8))
    val id = obj.optString("id").trim().ifEmpty { dir.name }
    val name = obj.optString("name").trim().ifEmpty { id }
    val totalBytes = folderSizeBytes(dir)
    LocalModelEntry(
      id = id,
      name = name,
      folder = dir,
      totalBytes = totalBytes,
    )
  }.getOrNull()

  private fun folderSizeBytes(dir: File): Long {
    var total = 0L
    val stack = ArrayDeque<File>()
    stack.add(dir)
    while (stack.isNotEmpty()) {
      val current = stack.removeLast()
      val files = current.listFiles() ?: continue
      for (f in files) {
        if (f.isFile) {
          total += f.length().coerceAtLeast(0L)
        } else if (f.isDirectory) {
          stack.add(f)
        }
      }
    }
    return total
  }
}

/** Reads process-local memory, thermal status, battery level/charging, and screen state. */
class AndroidTelemetryReader(context: Context) : TelemetryReader {
  private val appCtx: Context = context.applicationContext ?: context

  override fun read(): DeviceTelemetry {
    val (hwmKb, rssKb) = ProcMemory.readVmHwmAndRssKb()
    val memoryMb = if (rssKb >= 0L) rssKb / 1024.0 else 0.0

    val powerManager = runCatching { appCtx.getSystemService(PowerManager::class.java) }.getOrNull()
    val thermalStatus = runCatching { powerManager?.currentThermalStatus ?: -1 }.getOrDefault(-1)
    val screenOn = runCatching { powerManager?.isInteractive ?: false }.getOrDefault(false)

    val batteryIntent = runCatching {
      appCtx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    }.getOrNull()
    val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
    val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
    val batteryPercent = if (level >= 0 && scale > 0) ((level * 100) / scale).coerceIn(0, 100) else -1
    val plugged = batteryIntent?.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) ?: 0
    val charging = plugged != 0

    return DeviceTelemetry(
      memoryMb = memoryMb,
      vmHwmKb = hwmKb,
      vmRssKb = rssKb,
      thermalStatus = thermalStatus,
      batteryPercent = batteryPercent,
      charging = charging,
      screenOn = screenOn,
    )
  }
}

/** Production [BenchClock] backed by Android monotonic clocks. */
object AndroidBenchClock : BenchClock {
  override fun wallTimeMs(): Long = System.currentTimeMillis()
  override fun nanoTime(): Long = System.nanoTime()
  override fun elapsedRealtimeMs(): Long = SystemClock.elapsedRealtime()
  override fun uptimeMillis(): Long = SystemClock.uptimeMillis()
}
