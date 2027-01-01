// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DspAssetsTest {
  private class MemoryDspSource(
    private val payload: ByteArray,
    private val shaOverride: String? = null,
    private val failAfterBytes: Int? = null,
    private val packaged: Boolean = true,
  ) : DspAssetSource {
    val openCount = AtomicInteger(0)

    override fun hasSkel(): Boolean = packaged

    override fun expectedSha256(): String? =
      if (!packaged) null else (shaOverride ?: FakeModelFixture.sha256Hex(payload))

    override fun openSkel(): InputStream? {
      if (!packaged) return null
      openCount.incrementAndGet()
      val cut = failAfterBytes ?: return ByteArrayInputStream(payload)
      return object : InputStream() {
        private var pos = 0
        override fun read(): Int {
          if (pos >= cut) throw IOException("simulated interrupted copy")
          if (pos >= payload.size) return -1
          return payload[pos++].toInt() and 0xFF
        }

        override fun read(b: ByteArray, off: Int, len: Int): Int {
          if (pos >= cut) throw IOException("simulated interrupted copy")
          if (pos >= payload.size) return -1
          val take = minOf(len, cut - pos, payload.size - pos)
          System.arraycopy(payload, pos, b, off, take)
          pos += take
          return take
        }
      }
    }
  }

  @Test
  fun extractsVerifiesAndReusesWhenStampAndHashMatch() {
    val dir = Files.createTempDirectory("siren-dsp-ok-").toFile()
    try {
      val payload = ByteArray(128 * 1024) { (it * 31 + 7).toByte() }
      val source = MemoryDspSource(payload)

      val r1 = DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", source)
      assertTrue("expected Ready, got $r1", r1 is DspExtractResult.Ready)
      r1 as DspExtractResult.Ready
      assertTrue(r1.extracted)
      assertEquals(1, source.openCount.get())
      assertArrayEquals(payload, r1.file.readBytes())
      assertTrue("no leftover .tmp files", dir.listFiles { _, n -> n.endsWith(".tmp") }.isNullOrEmpty())

      // Second call with same version & intact file reuses without reopening asset.
      val r2 = DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", source)
      assertTrue(r2 is DspExtractResult.Ready)
      assertFalse((r2 as DspExtractResult.Ready).extracted)
      assertEquals(1, source.openCount.get())
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun interruptedCopyCleansTempAndPreservesExistingGoodFile() {
    val dir = Files.createTempDirectory("siren-dsp-int-").toFile()
    try {
      val goodPayload = "good-dsp-binary-v1".repeat(512).toByteArray()
      val goodSource = MemoryDspSource(goodPayload)
      val init = DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", goodSource)
      assertTrue(init is DspExtractResult.Ready)

      // Leave a stale .tmp file and trigger an interrupted upgrade copy.
      File(dir, "$DSP_SKEL_NAME.stale.tmp").writeBytes(byteArrayOf(1, 2, 3))
      val newPayload = "good-dsp-binary-v2".repeat(512).toByteArray()
      val failingSource = MemoryDspSource(newPayload, failAfterBytes = 1024)
      val failed = DspAssets.ensureExtracted(dir, "1.0.1:2|fp1", failingSource)
      assertTrue("expected Failed on interrupted copy, got $failed", failed is DspExtractResult.Failed)

      // Stale and partial .tmp files are gone, and prior good file is untouched!
      assertTrue(dir.listFiles { _, n -> n.endsWith(".tmp") }.isNullOrEmpty())
      assertArrayEquals(goodPayload, File(dir, DSP_SKEL_NAME).readBytes())

      // Retrying with intact stream upgrades cleanly.
      val retry = DspAssets.ensureExtracted(dir, "1.0.1:2|fp1", MemoryDspSource(newPayload))
      assertTrue(retry is DspExtractResult.Ready)
      assertTrue((retry as DspExtractResult.Ready).extracted)
      assertArrayEquals(newPayload, File(dir, DSP_SKEL_NAME).readBytes())
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun damagedDiskFileReextractsAndDamagedAssetRefused() {
    val dir = Files.createTempDirectory("siren-dsp-dmg-").toFile()
    try {
      val payload = "verified-dsp-payload".repeat(256).toByteArray()
      val source = MemoryDspSource(payload)
      assertTrue(DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", source) is DspExtractResult.Ready)

      // Corrupt the file on disk -> next call detects SHA-256 mismatch and re-extracts cleanly.
      val dest = File(dir, DSP_SKEL_NAME)
      dest.writeBytes(byteArrayOf(0x00, 0x11, 0x22))
      val repaired = DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", source)
      assertTrue(repaired is DspExtractResult.Ready)
      assertTrue((repaired as DspExtractResult.Ready).extracted)
      assertArrayEquals(payload, dest.readBytes())

      // Damaged asset whose bytes don't match expected SHA-256 is refused without overwriting good file.
      val badAsset = MemoryDspSource(
        payload = "corrupted-bytes".toByteArray(),
        shaOverride = FakeModelFixture.sha256Hex("expected-other-bytes".toByteArray()),
      )
      val rejected = DspAssets.ensureExtracted(dir, "2.0.0:2|fp1", badAsset)
      assertTrue("expected Failed on hash mismatch, got $rejected", rejected is DspExtractResult.Failed)
      assertArrayEquals(payload, dest.readBytes())
      assertTrue(dir.listFiles { _, n -> n.endsWith(".tmp") }.isNullOrEmpty())
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun concurrentCallersSerializeCleanly() {
    val dir = Files.createTempDirectory("siren-dsp-conc-").toFile()
    try {
      val payload = ByteArray(256 * 1024) { (it * 17 + 3).toByte() }
      val source = MemoryDspSource(payload)
      val startGate = CountDownLatch(1)
      val threads = 4
      val pool = Executors.newFixedThreadPool(threads)
      try {
        val futures = (0 until threads).map {
          pool.submit<DspExtractResult> {
            startGate.await(5, TimeUnit.SECONDS)
            DspAssets.ensureExtracted(dir, "1.0.0:1|fp1", source)
          }
        }
        startGate.countDown()
        val results = futures.map { it.get(10, TimeUnit.SECONDS) }
        for (r in results) {
          assertTrue("expected Ready, got $r", r is DspExtractResult.Ready)
        }
        assertEquals("only one thread should extract, others reuse", 1, source.openCount.get())
        assertArrayEquals(payload, File(dir, DSP_SKEL_NAME).readBytes())
        assertTrue(dir.listFiles { _, n -> n.endsWith(".tmp") }.isNullOrEmpty())
      } finally {
        pool.shutdownNow()
      }
    } finally {
      dir.deleteRecursively()
    }
  }

  @Test
  fun appUpdateRefreshesExtractedFileAndNotPackagedReturnsNotPackaged() {
    val dir = Files.createTempDirectory("siren-dsp-upd-").toFile()
    try {
      val payloadV1 = "dsp-v1".repeat(256).toByteArray()
      val s1 = MemoryDspSource(payloadV1)
      val r1 = DspAssets.ensureExtracted(dir, "0.1.0:1|fpA", s1) as DspExtractResult.Ready
      assertTrue(r1.extracted)
      assertEquals(1, s1.openCount.get())

      // Same payload, new app version tag -> refreshes stamp and re-verifies.
      val r2 = DspAssets.ensureExtracted(dir, "0.1.1:2|fpA", s1) as DspExtractResult.Ready
      assertTrue(r2.extracted)
      assertEquals(2, s1.openCount.get())

      // Not packaged source returns NotPackaged cleanly.
      val absent = MemoryDspSource(ByteArray(0), packaged = false)
      assertEquals(DspExtractResult.NotPackaged, DspAssets.ensureExtracted(dir, "0.1.1:2|fpA", absent))
    } finally {
      dir.deleteRecursively()
    }
  }
}
