//! Document buffer with exact UTF-8 byte-range provenance tracking across rewrite passes.

use crate::sentences::TextSpan;

/// A contiguous UTF-8 byte range in normalized text mapped to its original UTF-8 byte span.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpanRun {
    pub norm_start: usize,
    pub norm_end: usize,
    pub orig: TextSpan,
}

/// Pending edit queued against the current committed snapshot of a [`Doc`].
struct Edit {
    start: usize,
    end: usize,
    replacement: Vec<char>,
}

/// Mutable code-point document keeping a parallel original-byte [`TextSpan`] for every char.
pub(crate) struct Doc {
    chars: Vec<char>,
    spans: Vec<TextSpan>,
    orig_len: usize,
    edits: Vec<Edit>,
}

impl Doc {
    /// Creates a document from a UTF-8 input slice, recording each char's exact byte span.
    pub fn new(input: &str) -> Self {
        let mut chars = Vec::with_capacity(input.len());
        let mut spans = Vec::with_capacity(input.len());
        for (byte_idx, ch) in input.char_indices() {
            chars.push(ch);
            spans.push(TextSpan::new(byte_idx, byte_idx + ch.len_utf8()));
        }
        Self {
            chars,
            spans,
            orig_len: input.len(),
            edits: Vec::new(),
        }
    }

    #[inline]
    pub fn chars(&self) -> &[char] {
        &self.chars
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    /// Queues a replacement of char range `[start, end)` with `replacement`.
    ///
    /// Out-of-bounds or overlapping edits are safely ignored (never panics).
    pub fn replace(&mut self, start: usize, end: usize, replacement: &str) {
        if start > end || end > self.chars.len() {
            return;
        }
        let pos = self.edits.partition_point(|e| e.start <= start);
        if pos > 0
            && let Some(prev) = self.edits.get(pos - 1)
            && prev.end > start
        {
            return;
        }
        if let Some(next) = self.edits.get(pos)
            && next.start < end
        {
            return;
        }
        self.edits.insert(
            pos,
            Edit {
                start,
                end,
                replacement: replacement.chars().collect(),
            },
        );
    }

    /// Applies all queued edits in order, preserving monotonic UTF-8 byte spans.
    pub fn commit(&mut self) {
        if self.edits.is_empty() {
            return;
        }

        let edits = std::mem::take(&mut self.edits);
        let mut new_chars = Vec::with_capacity(self.chars.len());
        let mut new_spans = Vec::with_capacity(self.spans.len());
        let mut cursor = 0usize;

        for edit in edits {
            if edit.start > cursor
                && let (Some(cs), Some(ss)) = (
                    self.chars.get(cursor..edit.start),
                    self.spans.get(cursor..edit.start),
                )
            {
                new_chars.extend_from_slice(cs);
                new_spans.extend_from_slice(ss);
            }

            let orig_span = if edit.start < edit.end {
                let mut min_start = self.orig_len;
                let mut max_end = 0usize;
                if let Some(slice) = self.spans.get(edit.start..edit.end) {
                    for &sp in slice {
                        if sp.start < min_start {
                            min_start = sp.start;
                        }
                        if sp.end > max_end {
                            max_end = sp.end;
                        }
                    }
                }
                if min_start > max_end {
                    let pos = self.insertion_offset(edit.start);
                    TextSpan::new(pos, pos)
                } else {
                    TextSpan::new(min_start, max_end)
                }
            } else {
                let pos = self.insertion_offset(edit.start);
                TextSpan::new(pos, pos)
            };

            for ch in edit.replacement {
                new_chars.push(ch);
                new_spans.push(orig_span);
            }
            cursor = edit.end;
        }

        if let (Some(cs), Some(ss)) = (self.chars.get(cursor..), self.spans.get(cursor..)) {
            new_chars.extend_from_slice(cs);
            new_spans.extend_from_slice(ss);
        }

        self.chars = new_chars;
        self.spans = new_spans;
    }

    fn insertion_offset(&self, char_idx: usize) -> usize {
        if char_idx > 0
            && let Some(prev) = self.spans.get(char_idx - 1)
        {
            return prev.end;
        }
        if let Some(cur) = self.spans.get(char_idx) {
            return cur.start;
        }
        self.orig_len
    }

    /// Consumes the document into normalized UTF-8 text, per-word spans, and run-compressed mapping.
    pub fn into_parts(self) -> (String, Vec<(String, TextSpan)>, Vec<SpanRun>, usize) {
        let mut text = String::with_capacity(self.chars.len());
        let mut runs: Vec<SpanRun> = Vec::with_capacity(self.chars.len().min(64));
        let mut words: Vec<(String, TextSpan)> = Vec::new();

        let mut cur_word = String::new();
        let mut cur_word_start = self.orig_len;
        let mut cur_word_end = 0usize;

        for (ch, orig) in self.chars.into_iter().zip(self.spans) {
            let norm_start = text.len();
            text.push(ch);
            let norm_end = text.len();

            if let Some(last) = runs.last_mut()
                && last.orig == orig
                && last.norm_end == norm_start
            {
                last.norm_end = norm_end;
            } else {
                runs.push(SpanRun {
                    norm_start,
                    norm_end,
                    orig,
                });
            }

            if ch.is_whitespace() {
                if !cur_word.is_empty() {
                    let word_text = std::mem::take(&mut cur_word);
                    let span = if cur_word_start <= cur_word_end {
                        TextSpan::new(cur_word_start, cur_word_end)
                    } else {
                        TextSpan::new(0, 0)
                    };
                    words.push((word_text, span));
                    cur_word_start = self.orig_len;
                    cur_word_end = 0;
                }
            } else {
                cur_word.push(ch);
                if orig.start < cur_word_start {
                    cur_word_start = orig.start;
                }
                if orig.end > cur_word_end {
                    cur_word_end = orig.end;
                }
            }
        }

        if !cur_word.is_empty() {
            let span = if cur_word_start <= cur_word_end {
                TextSpan::new(cur_word_start, cur_word_end)
            } else {
                TextSpan::new(0, 0)
            };
            words.push((cur_word, span));
        }

        (text, words, runs, self.orig_len)
    }
}

/// Maps a byte range `[norm_start, norm_end)` in normalized text back to original UTF-8 bytes.
pub(crate) fn lookup_source_span(
    runs: &[SpanRun],
    norm_len: usize,
    orig_len: usize,
    norm_start: usize,
    norm_end: usize,
) -> TextSpan {
    let start = norm_start.min(norm_len);
    let end = norm_end.max(start).min(norm_len);
    if runs.is_empty() {
        return TextSpan::new(0, 0);
    }
    if start == end {
        let idx = runs.partition_point(|r| r.norm_end <= start);
        if let Some(run) = runs.get(idx) {
            return if start == run.norm_start {
                TextSpan::new(run.orig.start, run.orig.start)
            } else {
                run.orig
            };
        }
        return TextSpan::new(orig_len, orig_len);
    }

    let first_idx = runs.partition_point(|r| r.norm_end <= start);
    let mut min_orig = orig_len;
    let mut max_orig = 0usize;
    let mut found = false;

    for run in runs.iter().skip(first_idx) {
        if run.norm_start >= end {
            break;
        }
        if run.orig.start < min_orig {
            min_orig = run.orig.start;
        }
        if run.orig.end > max_orig {
            max_orig = run.orig.end;
        }
        found = true;
    }

    if !found || min_orig > max_orig {
        TextSpan::new(orig_len, orig_len)
    } else {
        TextSpan::new(min_orig, max_orig)
    }
}
