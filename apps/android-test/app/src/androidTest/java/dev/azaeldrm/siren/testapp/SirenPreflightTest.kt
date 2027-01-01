// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import android.os.Process
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.io.File
import java.io.FileInputStream
import org.json.JSONObject
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Fast preflight I/O and status-channel check (<= 10 s).
 *
 * Verifies:
 *  1. The app can write, read back, and delete a probe file inside `targetContext.filesDir`.
 *  2. When `-e small_file` and `-e big_file` are provided, the app can read the small file and
 *     the first byte of the big model file directly (or via `UiAutomation.executeShellCommand`
 *     streaming fallback if direct read is refused).
 *  3. Results stream back over `Instrumentation.sendStatus` with zero shared directory usage.
 *
 * On any failure, reports the exact error, app UID, and `ls -ldZ` of the target path.
 */
@RunWith(AndroidJUnit4::class)
class SirenPreflightTest {
  @Test
  fun testPreflight() {
    val args = TestHelpers.args()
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
      // 1. Verify private filesDir read/write.
      val filesDir = TestHelpers.targetContext().filesDir
      val probe = File(filesDir, "siren-preflight.probe")
      val payload = "siren-preflight-ok:$uid:$pid"
      probe.writeText(payload, Charsets.UTF_8)
      val readBack = probe.readText(Charsets.UTF_8)
      probe.delete()
      check(readBack == payload) { "filesDir probe mismatch" }
      report.put("files_dir_ok", true)

      // 2. When staged model paths are supplied, verify small file + 1 byte of big model file.
      if (smallPath.isNotEmpty() || bigPath.isNotEmpty()) {
        require(smallPath.isNotEmpty() && bigPath.isNotEmpty()) {
          "Both -e small_file and -e big_file must be provided together"
        }
        TestHelpers.requireSafePath(smallPath)
        TestHelpers.requireSafePath(bigPath)
        val parentDir = File(smallPath).parent.orEmpty()
        val lsDir = if (parentDir.isNotEmpty()) TestHelpers.shellLsZ(parentDir) else ""
        val lsSmall = TestHelpers.shellLsZ(smallPath)
        val lsBig = TestHelpers.shellLsZ(bigPath)
        report.put("ls_dir", lsDir).put("ls_small", lsSmall).put("ls_big", lsBig)

        var accessMode = "direct"
        var directError: String? = null
        var smallBytesLen = 0
        var bigFirstByte = -1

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
          val smallBytes = TestHelpers.runShellBytes("cat $smallPath")
          val firstBytes = TestHelpers.runShellBytes("dd if=$bigPath bs=1 count=1", maxBytes = 1)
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

    TestHelpers.emitResult("00_preflight", report)
    assertTrue("Preflight failed: $errorDetail", errorDetail == null)
  }
}
