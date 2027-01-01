// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren

/**
 * Exception thrown by [Siren] operations when the native engine returns a non-OK status or the
 * caller violates contract preconditions (e.g. main thread, closed engine, invalid job id).
 *
 * When thrown by [Siren.speak], [partialResult] carries the progress delivered before failure
 * or cancellation so callers can resume from [SpeakResult.textDone].
 */
class SirenException(
  val kind: ErrorKind,
  val retryable: Boolean,
  val detail: String = "",
  cause: Throwable? = null,
) : RuntimeException(buildMessage(kind, detail), cause) {
  private var partialResultStorage: SpeakResult? = null

  /** Progress delivered before failure or cancellation when thrown by [Siren.speak]. */
  val partialResult: SpeakResult?
    get() = partialResultStorage

  internal constructor(
    kind: ErrorKind,
    retryable: Boolean,
    detail: String,
    cause: Throwable?,
    partialResult: SpeakResult?,
  ) : this(kind, retryable, detail, cause) {
    this.partialResultStorage = partialResult
  }

  private companion object {
    fun buildMessage(kind: ErrorKind, detail: String): String =
      if (detail.isEmpty()) "siren error: ${kind.name}" else "siren error (${kind.name}): $detail"
  }
}
