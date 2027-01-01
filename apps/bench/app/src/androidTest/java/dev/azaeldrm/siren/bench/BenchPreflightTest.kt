// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.bench

import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import java.io.FileInputStream
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Fast preflight I/O and status-channel check (<= 10 s) for the bench app. */
@RunWith(AndroidJUnit4::class)
class BenchPreflightTest {
  @Test
  fun testPreflight() {
    val args = BenchTestHelpers.args()
    val smallPath = args.getString("small_file")?.trim().orEmpty()
    val bigPath = args.getString("big_file")?.trim().orEmpty()
    val uid = Process.myUid()
    val pid = Process.myPid()

    val report = JSONObject()
      .put("uid", uid)
      .put("pid", pid)
      .put("passed", false)

    var errorDetail: String? = null
    try {
      val filesDir = BenchTestHelpers.targetContext().filesDir
      val probe = File(filesDir, "siren-bench-preflight.probe")
      val payload = "siren-bench-preflight-ok:$uid:$pid"
      probe.writeText(payload, Charsets.UTF_8)
      val readBack = probe.readText(Charsets.UTF_8)
      probe.delete()
      check(readBack == payload) { "filesDir probe mismatch" }
      report.put("files_dir_ok", true)

      if (smallPath.isNotEmpty() || bigPath.isNotEmpty()) {
        require(smallPath.isNotEmpty() && bigPath.isNotEmpty()) {
          "Both -e small_file and -e big_file must be provided together"
        }
        BenchTestHelpers.requireSafePath(smallPath)
        BenchTestHelpers.requireSafePath(bigPath)
        val parentDir = File(smallPath).parent.orEmpty()
        val lsDir = if (parentDir.isNotEmpty()) BenchTestHelpers.shellLsZ(parentDir) else ""
        val lsSmall = BenchTestHelpers.shellLsZ(smallPath)
        val lsBig = BenchTestHelpers.shellLsZ(bigPath)
        report.put("ls_dir", lsDir).put("ls_small", lsSmall).put("ls_big", lsBig)

        var accessMode = "direct"
        var directError: String? = null
        val smallBytesLen: Int
        val bigFirstByte: Int

        val directRes = runCatching {
          val smallBytes = File(smallPath).readBytes()
          val firstByte = FileInputStream(File(bigPath)).use { it.read() }
          check(smallBytes.isNotEmpty()) { "small_file is empty" }
          check(firstByte >= 0) { "big_file EOF on first byte" }
          smallBytes.size to firstByte
        }
        if (directRes.isSuccess) {
          val (sLen, b0) = directRes.getOrThrow()
          smallBytesLen = sLen
          bigFirstByte = b0
        } else {
          val err = directRes.exceptionOrNull()
          directError = "${err?.javaClass?.simpleName}: ${err?.message}"
          accessMode = "uiautomation_stream"
          val smallBytes = BenchTestHelpers.runShellBytes("cat $smallPath")
          val firstBytes = BenchTestHelpers.runShellBytes("dd if=$bigPath bs=1 count=1", maxBytes = 1)
          check(smallBytes.isNotEmpty()) {
            "Direct read failed ($directError) AND UiAutomation cat failed on $smallPath (uid=$uid, ls=$lsSmall)"
          }
          check(firstBytes.size == 1) {
            "Direct read failed ($directError) AND UiAutomation 1-byte read failed on $bigPath (uid=$uid, ls=$lsBig)"
          }
          smallBytesLen = smallBytes.size
          bigFirstByte = firstBytes[0].toInt() and 0xFF
        }

        report
          .put("access_mode", accessMode)
          .put("small_bytes", smallBytesLen)
          .put("big_first_byte", bigFirstByte)
          .put("direct_error", directError ?: JSONObject.NULL)
      } else {
        report.put("access_mode", "files_dir_only")
      }

      report.put("passed", true)
    } catch (t: Throwable) {
      errorDetail = "${t.javaClass.simpleName}: ${t.message} (uid=$uid)"
      report.put("error", errorDetail)
    }

    BenchTestHelpers.emitResult("00_preflight", report)
    assertTrue("Preflight failed: $errorDetail", errorDetail == null)
  }
}
