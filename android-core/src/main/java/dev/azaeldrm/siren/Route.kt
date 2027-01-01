// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/** Execution routes matching `siren_route` in `include/siren.h`. */
enum class Route(val code: Int) {
  AUTO(0),
  NPU(1),
  GPU(2),
  CPU(3);

  companion object {
    fun fromCode(code: Int): Route = entries.firstOrNull { it.code == code } ?: AUTO
  }
}
