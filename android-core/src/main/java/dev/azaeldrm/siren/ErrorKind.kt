// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/** Error categories matching `siren_status` (1..12) in `include/siren.h`. */
enum class ErrorKind(val code: Int, val retryable: Boolean) {
  INVALID_USE(1, false),
  OUT_OF_MEMORY(2, false),
  MODEL_INVALID(3, false),
  HARDWARE_FAILED(4, false),
  NPU_BUSY(5, true),
  ENGINE_BUSY(6, true),
  CANCELLED(7, false),
  TIMEOUT(8, false),
  INPUT(9, false),
  INPUT_TOO_LONG(10, false),
  PERMISSION(11, false),
  INTERNAL(12, false);

  companion object {
    fun fromCode(code: Int): ErrorKind = entries.firstOrNull { it.code == code } ?: INTERNAL
  }
}
