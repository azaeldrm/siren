// SPDX-License-Identifier: MIT
package dev.azaeldrm.siren.testapp

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SentenceChunkerTest {
  private fun chunkPieces(pieces: List<String>): List<String> {
    val chunker = SentenceChunker()
    val out = ArrayList<String>()
    for (p in pieces) {
      val ready = chunker.feed(p)
      if (ready != null) out.add(ready)
    }
    chunker.flush()?.let { out.add(it) }
    return out
  }

  @Test
  fun splitsNormalMultiSentenceText() {
    val pieces = listOf("The", " sky", " is", " blue", ".", " Clouds", " form", " high", ".", " Rain", " falls", ".")
    val fullText = pieces.joinToString("")
    val sentences = chunkPieces(pieces)

    assertEquals(
      listOf("The sky is blue.", "Clouds form high.", "Rain falls."),
      sentences,
    )
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(sentences, fullText))
  }

  @Test
  fun preservesDecimalsSplitAcrossTokens() {
    val pieces = listOf("The", " value", " is", " 3", ".", "5", " meters", ".", " Body", " temp", " is", " 98", ".", "6", " degrees", ".")
    val fullText = pieces.joinToString("")
    val sentences = chunkPieces(pieces)

    assertEquals(
      listOf("The value is 3.5 meters.", "Body temp is 98.6 degrees."),
      sentences,
    )
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(sentences, fullText))
    assertEquals("The value is 3.5 meters. Body temp is 98.6 degrees.", fullText)
  }

  @Test
  fun preservesAbbreviationsAcrossTokens() {
    val pieces = listOf(
      "Dr", ".", " Alvarez", " visited", " St", ".", " Jude", " in", " the", " U", ".", "S", ".",
      " today", ",", " e", ".", "g", ".", " around", " 9", " a", ".", "m", ".", " sharp", ".",
      " Mr", ".", " Lee", " arrived", " later", ".",
    )
    val fullText = pieces.joinToString("")
    val sentences = chunkPieces(pieces)

    assertEquals(
      listOf(
        "Dr. Alvarez visited St. Jude in the U.S. today, e.g. around 9 a.m. sharp.",
        "Mr. Lee arrived later.",
      ),
      sentences,
    )
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(sentences, fullText))
  }

  @Test
  fun splitsSentenceEndingInNumberWhenFollowedByWhitespace() {
    val pieces = listOf("The", " total", " is", " 3", ".", " Next", ",", " add", " 2", ".", "5", " more", ".")
    val fullText = pieces.joinToString("")
    val sentences = chunkPieces(pieces)

    assertEquals(
      listOf("The total is 3.", "Next, add 2.5 more."),
      sentences,
    )
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(sentences, fullText))
  }

  @Test
  fun splitsExclamationQuestionAndParagraphBreaksWithLookahead() {
    val chunker = SentenceChunker()
    val out = ArrayList<String>()

    assertEquals(null, chunker.feed("Watch"))
    assertEquals(null, chunker.feed(" out!"))
    assertEquals("Watch out!", chunker.feed(" Are"))
    assertEquals(null, chunker.feed(" you ready?"))
    assertEquals("Are you ready?", chunker.feed(" Line one"))
    assertEquals("Line one", chunker.feed("\n\nLine two"))
    chunker.flush()?.let { out.add(it) }
    assertEquals(listOf("Line two"), out)
  }

  @Test
  fun keepsClosingQuotesAttachedAfterExclamationAndQuestion() {
    val pieces1 = listOf("Hi!", "\"", " Next.")
    assertEquals(listOf("Hi!\"", "Next."), chunkPieces(pieces1))

    val pieces2 = listOf("Really?", "\"")
    assertEquals(listOf("Really?\""), chunkPieces(pieces2))

    val pieces3 = listOf("Wait", "?!", ")", " Done.")
    assertEquals(listOf("Wait?!)", "Done."), chunkPieces(pieces3))
  }

  @Test
  fun splitsMultiSentenceSinglePieceInternally() {
    val chunker1 = SentenceChunker()
    assertEquals("Hello.", chunker1.feed("Hello. World."))
    assertEquals("World.", chunker1.flush())

    val chunker2 = SentenceChunker()
    assertEquals("Hi!", chunker2.feed("Hi! Bye."))
    assertEquals("Bye.", chunker2.flush())

    val chunker3 = SentenceChunker()
    assertEquals("First", chunker3.feed("First\r\n\r\nSecond."))
    assertEquals("Second.", chunker3.flush())
  }

  @Test
  fun handlesTrailingSpaceAndClosingQuotesAndEllipsis() {
    val pieces = listOf(
      "Wait", "...", " did", " she", " say", " \"", "hello", ".", "\"", " Yes", ",", " she", " did", ". ",
      "Done", ".",
    )
    val fullText = pieces.joinToString("")
    val sentences = chunkPieces(pieces)

    assertEquals(
      listOf("Wait... did she say \"hello.\"", "Yes, she did.", "Done."),
      sentences,
    )
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(sentences, fullText))
  }

  @Test
  fun exactJoinedTextMatchesWhenRawPiecesTrackedSeparately() {
    val pieces = listOf(
      "Dr.", " Smith", " measured", " 3", ".", "5", " km", " near", " St.", " Jude", ".",
      "\n", "Next", " stop", " was", " 98", ".", "6", " F", ".",
    )
    val chunker = SentenceChunker()
    val rawJoined = StringBuilder()
    val emitted = ArrayList<String>()
    for (p in pieces) {
      rawJoined.append(p)
      chunker.feed(p)?.let { emitted.add(it) }
    }
    chunker.flush()?.let { emitted.add(it) }

    assertEquals(pieces.joinToString(""), rawJoined.toString())
    assertEquals(2, emitted.size)
    assertEquals("Dr. Smith measured 3.5 km near St. Jude.", emitted[0])
    assertEquals("Next stop was 98.6 F.", emitted[1])
    assertEquals(0, SentenceChunker.countFalseBoundarySplits(emitted, rawJoined.toString()))
  }

  @Test
  fun falseBoundaryDetectorCatchesRealErrorsAndAllowsLegitimateNoEnd() {
    assertTrue(
      SentenceChunker.countFalseBoundarySplits(
        listOf("The value is 3.", "5 meters."),
        "The value is 3.5 meters.",
      ) == 1,
    )
    assertTrue(
      SentenceChunker.countFalseBoundarySplits(
        listOf("Dr.", "Alvarez arrived."),
        "Dr. Alvarez arrived.",
      ) == 1,
    )
    assertTrue(
      SentenceChunker.countFalseBoundarySplits(
        listOf("See e.", "g. this."),
        "See e.g. this.",
      ) == 1,
    )
    assertEquals(
      0,
      SentenceChunker.countFalseBoundarySplits(
        listOf("The total is 3.", "Next item."),
        "The total is 3. Next item.",
      ),
    )
    assertEquals(
      0,
      SentenceChunker.countFalseBoundarySplits(
        listOf("The answer is no.", "Next we check."),
        "The answer is no. Next we check.",
      ),
    )
    assertEquals(
      0,
      SentenceChunker.countFalseBoundarySplits(
        listOf("We packed fruit, bread, etc.", "Then we left."),
        "We packed fruit, bread, etc. Then we left.",
      ),
    )
  }
}
