//! Compact arena-backed pronunciation lexicon with a strict RFC 8259 streaming JSON parser.
//!
//! Stores all keys and values in a single contiguous UTF-8 byte arena indexed by
//! 12-byte [`LexEntry`] records. Lookups run via zero-allocation binary search.

use std::cmp::Ordering;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::mem::size_of;
use std::path::Path;

use crate::{SirenError, SirenResult};

const MAX_LEXICON_BYTES: u64 = 64 * 1024 * 1024;
const MAX_LEXICON_ENTRIES: usize = 2_000_000;
const STREAM_BUF_SIZE: usize = 64 * 1024;

#[derive(Clone, Copy)]
struct LexEntry {
    key_off: u32,
    val_off: u32,
    key_len: u16,
    val_len: u16,
}

/// Read-only word-to-phoneme dictionary loaded from a JSON object (`{"word": "ipa", ...}`).
pub struct Lexicon {
    arena: Vec<u8>,
    entries: Vec<LexEntry>,
}

impl fmt::Debug for Lexicon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lexicon")
            .field("entry_count", &self.entries.len())
            .field("arena_bytes", &self.arena.len())
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl Lexicon {
    /// Loads a lexicon JSON file with bounded memory using a streaming single-pass parser.
    pub fn load(path: &Path) -> SirenResult<Self> {
        let mut file = File::open(path)
            .map_err(|e| SirenError::model_invalid(format!("failed to open lexicon file: {e}")))?;
        let file_len = file
            .metadata()
            .map_err(|e| SirenError::model_invalid(format!("failed to stat lexicon file: {e}")))?
            .len();
        if file_len > MAX_LEXICON_BYTES {
            return Err(SirenError::model_invalid(format!(
                "lexicon file exceeds {MAX_LEXICON_BYTES} byte limit ({file_len} bytes)"
            )));
        }

        let est_arena = (file_len as usize).saturating_mul(7) / 10;
        let est_entries = (file_len as usize) / 31;
        let mut sink = StoreSink {
            arena: Vec::with_capacity(est_arena),
            entries: Vec::with_capacity(est_entries),
            str_start: 0,
            sorted: true,
            prev_off: 0,
            prev_len: 0,
            has_prev: false,
        };

        let reader = FileByteReader::new(&mut file, file_len);
        parse_json_object(reader, &mut sink)?;
        Ok(sink.finish())
    }

    /// Parses a lexicon directly from UTF-8 JSON object bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> SirenResult<Self> {
        if bytes.len() as u64 > MAX_LEXICON_BYTES {
            return Err(SirenError::model_invalid(format!(
                "lexicon data exceeds {MAX_LEXICON_BYTES} byte limit ({} bytes)",
                bytes.len()
            )));
        }

        let est_arena = bytes.len().saturating_mul(7) / 10;
        let est_entries = bytes.len() / 31;
        let mut sink = StoreSink {
            arena: Vec::with_capacity(est_arena),
            entries: Vec::with_capacity(est_entries),
            str_start: 0,
            sorted: true,
            prev_off: 0,
            prev_len: 0,
            has_prev: false,
        };

        let reader = SliceByteReader::new(bytes);
        parse_json_object(reader, &mut sink)?;
        Ok(sink.finish())
    }

    /// Validates a lexicon JSON file strictly in O(1) memory without keeping entries.
    pub fn validate_file(path: &Path) -> SirenResult<()> {
        let mut file = File::open(path)
            .map_err(|e| SirenError::model_invalid(format!("failed to open lexicon file: {e}")))?;
        let file_len = file
            .metadata()
            .map_err(|e| SirenError::model_invalid(format!("failed to stat lexicon file: {e}")))?
            .len();
        if file_len > MAX_LEXICON_BYTES {
            return Err(SirenError::model_invalid(format!(
                "lexicon file exceeds {MAX_LEXICON_BYTES} byte limit ({file_len} bytes)"
            )));
        }

        let mut sink = ValidateSink {
            scratch: Vec::with_capacity(128),
            entries: 0,
        };
        let reader = FileByteReader::new(&mut file, file_len);
        parse_json_object(reader, &mut sink)
    }

    /// Number of entries in the lexicon.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the lexicon contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up `key` by exact UTF-8 byte match in `O(log n)` with zero allocations.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&str> {
        let needle = key.as_bytes();
        let arena = self.arena.as_slice();
        let idx = self
            .entries
            .binary_search_by(|entry| {
                let start = entry.key_off as usize;
                let end = start.saturating_add(entry.key_len as usize);
                let hay = arena.get(start..end).unwrap_or(&[]);
                hay.cmp(needle)
            })
            .ok()?;

        let entry = self.entries.get(idx)?;
        let start = entry.val_off as usize;
        let end = start.saturating_add(entry.val_len as usize);
        let bytes = arena.get(start..end)?;
        std::str::from_utf8(bytes).ok()
    }

    /// Returns `true` if `key` is present in the lexicon.
    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }

    /// Total heap memory owned by this lexicon in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.arena.capacity()
            + self
                .entries
                .capacity()
                .saturating_mul(size_of::<LexEntry>())
    }
}

trait EntrySink {
    fn begin_key(&mut self) -> SirenResult<usize>;
    fn push_bytes(&mut self, bytes: &[u8]) -> SirenResult<()>;
    fn push_byte(&mut self, byte: u8) -> SirenResult<()>;
    fn end_key(&mut self, start: usize) -> SirenResult<(usize, usize)>;
    fn begin_val(&mut self) -> SirenResult<usize>;
    fn end_val(&mut self, key: (usize, usize), val_start: usize) -> SirenResult<()>;
}

struct StoreSink {
    arena: Vec<u8>,
    entries: Vec<LexEntry>,
    str_start: usize,
    sorted: bool,
    prev_off: u32,
    prev_len: u16,
    has_prev: bool,
}

impl StoreSink {
    fn finish(mut self) -> Lexicon {
        if !self.sorted && self.entries.len() > 1 {
            let arena = &self.arena;
            // Stable sort preserves JSON object "last duplicate key wins" semantics.
            self.entries.sort_by(|a, b| {
                let ka = entry_bytes(arena, a.key_off, a.key_len);
                let kb = entry_bytes(arena, b.key_off, b.key_len);
                ka.cmp(kb)
            });

            let mut write = 0usize;
            for read in 0..self.entries.len() {
                if read + 1 < self.entries.len() {
                    let cur = entry_bytes(
                        arena,
                        self.entries[read].key_off,
                        self.entries[read].key_len,
                    );
                    let nxt = entry_bytes(
                        arena,
                        self.entries[read + 1].key_off,
                        self.entries[read + 1].key_len,
                    );
                    if cur == nxt {
                        continue;
                    }
                }
                self.entries[write] = self.entries[read];
                write += 1;
            }
            self.entries.truncate(write);
        }

        if self.arena.capacity().saturating_sub(self.arena.len()) > 64 * 1024 {
            self.arena.shrink_to_fit();
        }
        if self.entries.capacity().saturating_sub(self.entries.len()) > 4096 {
            self.entries.shrink_to_fit();
        }

        Lexicon {
            arena: self.arena,
            entries: self.entries,
        }
    }
}

#[inline]
fn entry_bytes(arena: &[u8], off: u32, len: u16) -> &[u8] {
    let start = off as usize;
    let end = start.saturating_add(len as usize);
    arena.get(start..end).unwrap_or(&[])
}

impl EntrySink for StoreSink {
    #[inline]
    fn begin_key(&mut self) -> SirenResult<usize> {
        let start = self.arena.len();
        self.str_start = start;
        Ok(start)
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) -> SirenResult<()> {
        let cur_str_len = self.arena.len().saturating_sub(self.str_start);
        let next_str_len = cur_str_len
            .checked_add(bytes.len())
            .ok_or_else(|| SirenError::model_invalid("lexicon string overflow"))?;
        if next_str_len > u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon string exceeds u16 length limit",
            ));
        }
        let new_len = self
            .arena
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| SirenError::model_invalid("lexicon arena size overflow"))?;
        if new_len > u32::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon arena exceeds u32 offset limit",
            ));
        }
        self.arena.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    fn push_byte(&mut self, byte: u8) -> SirenResult<()> {
        if self.arena.len().saturating_sub(self.str_start) >= u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon string exceeds u16 length limit",
            ));
        }
        if self.arena.len() >= u32::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon arena exceeds u32 offset limit",
            ));
        }
        self.arena.push(byte);
        Ok(())
    }

    #[inline]
    fn end_key(&mut self, start: usize) -> SirenResult<(usize, usize)> {
        let len = self.arena.len().saturating_sub(start);
        if len > u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon key exceeds u16 length limit",
            ));
        }
        if std::str::from_utf8(self.arena.get(start..).unwrap_or(&[])).is_err() {
            return Err(SirenError::model_invalid(
                "lexicon key contains invalid UTF-8",
            ));
        }
        Ok((start, len))
    }

    #[inline]
    fn begin_val(&mut self) -> SirenResult<usize> {
        let start = self.arena.len();
        self.str_start = start;
        Ok(start)
    }

    #[inline]
    fn end_val(&mut self, (key_off, key_len): (usize, usize), val_start: usize) -> SirenResult<()> {
        if self.entries.len() >= MAX_LEXICON_ENTRIES {
            return Err(SirenError::model_invalid(format!(
                "lexicon exceeds {MAX_LEXICON_ENTRIES} entry limit"
            )));
        }
        let val_len = self.arena.len().saturating_sub(val_start);
        if val_len > u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon value exceeds u16 length limit",
            ));
        }
        if std::str::from_utf8(self.arena.get(val_start..).unwrap_or(&[])).is_err() {
            return Err(SirenError::model_invalid(
                "lexicon value contains invalid UTF-8",
            ));
        }

        if self.sorted && self.has_prev {
            let prev = entry_bytes(&self.arena, self.prev_off, self.prev_len);
            let cur = entry_bytes(&self.arena, key_off as u32, key_len as u16);
            if prev.cmp(cur) != Ordering::Less {
                self.sorted = false;
            }
        }

        let entry = LexEntry {
            key_off: key_off as u32,
            val_off: val_start as u32,
            key_len: key_len as u16,
            val_len: val_len as u16,
        };
        self.prev_off = entry.key_off;
        self.prev_len = entry.key_len;
        self.has_prev = true;
        self.entries.push(entry);
        Ok(())
    }
}

struct ValidateSink {
    scratch: Vec<u8>,
    entries: usize,
}

impl EntrySink for ValidateSink {
    #[inline]
    fn begin_key(&mut self) -> SirenResult<usize> {
        self.scratch.clear();
        Ok(0)
    }

    #[inline]
    fn push_bytes(&mut self, bytes: &[u8]) -> SirenResult<()> {
        let new_len = self
            .scratch
            .len()
            .checked_add(bytes.len())
            .ok_or_else(|| SirenError::model_invalid("lexicon string overflow"))?;
        if new_len > u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon string exceeds u16 length limit",
            ));
        }
        self.scratch.extend_from_slice(bytes);
        Ok(())
    }

    #[inline]
    fn push_byte(&mut self, byte: u8) -> SirenResult<()> {
        if self.scratch.len() >= u16::MAX as usize {
            return Err(SirenError::model_invalid(
                "lexicon string exceeds u16 length limit",
            ));
        }
        self.scratch.push(byte);
        Ok(())
    }

    #[inline]
    fn end_key(&mut self, _start: usize) -> SirenResult<(usize, usize)> {
        if std::str::from_utf8(&self.scratch).is_err() {
            return Err(SirenError::model_invalid(
                "lexicon key contains invalid UTF-8",
            ));
        }
        Ok((0, self.scratch.len()))
    }

    #[inline]
    fn begin_val(&mut self) -> SirenResult<usize> {
        self.scratch.clear();
        Ok(0)
    }

    #[inline]
    fn end_val(&mut self, _key: (usize, usize), _val_start: usize) -> SirenResult<()> {
        if self.entries >= MAX_LEXICON_ENTRIES {
            return Err(SirenError::model_invalid(format!(
                "lexicon exceeds {MAX_LEXICON_ENTRIES} entry limit"
            )));
        }
        if std::str::from_utf8(&self.scratch).is_err() {
            return Err(SirenError::model_invalid(
                "lexicon value contains invalid UTF-8",
            ));
        }
        self.entries += 1;
        Ok(())
    }
}

trait ByteReader {
    /// Returns the remaining buffered slice, refilling from the source if empty.
    /// Returns an empty slice only on clean EOF.
    fn fill_buf(&mut self) -> SirenResult<&[u8]>;
    fn consume(&mut self, n: usize);

    #[inline]
    fn next_byte(&mut self) -> SirenResult<Option<u8>> {
        let buf = self.fill_buf()?;
        let Some(&b) = buf.first() else {
            return Ok(None);
        };
        self.consume(1);
        Ok(Some(b))
    }

    #[inline]
    fn skip_ws(&mut self) -> SirenResult<Option<u8>> {
        loop {
            let buf = self.fill_buf()?;
            if buf.is_empty() {
                return Ok(None);
            }
            let mut i = 0;
            while i < buf.len() {
                let b = buf[i];
                if !matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.consume(i + 1);
                    return Ok(Some(b));
                }
                i += 1;
            }
            self.consume(i);
        }
    }
}

struct SliceByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> SliceByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
}

impl ByteReader for SliceByteReader<'_> {
    #[inline]
    fn fill_buf(&mut self) -> SirenResult<&[u8]> {
        Ok(self.bytes.get(self.pos..).unwrap_or(&[]))
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.bytes.len());
    }
}

struct FileByteReader<'a> {
    file: &'a mut File,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
    total_read: u64,
    max_bytes: u64,
    eof: bool,
}

impl<'a> FileByteReader<'a> {
    fn new(file: &'a mut File, expected_len: u64) -> Self {
        let cap = STREAM_BUF_SIZE.min(expected_len.max(1) as usize);
        Self {
            file,
            buf: vec![0u8; cap],
            pos: 0,
            filled: 0,
            total_read: 0,
            max_bytes: MAX_LEXICON_BYTES,
            eof: false,
        }
    }
}

impl ByteReader for FileByteReader<'_> {
    #[inline]
    fn fill_buf(&mut self) -> SirenResult<&[u8]> {
        if self.pos >= self.filled && !self.eof {
            self.pos = 0;
            self.filled = 0;
            let n = self.file.read(&mut self.buf).map_err(|e| {
                SirenError::model_invalid(format!("failed reading lexicon file: {e}"))
            })?;
            if n == 0 {
                self.eof = true;
            } else {
                self.total_read = self.total_read.saturating_add(n as u64);
                if self.total_read > self.max_bytes {
                    return Err(SirenError::model_invalid(format!(
                        "lexicon file grew past {MAX_LEXICON_BYTES} byte limit"
                    )));
                }
                self.filled = n;
            }
        }
        Ok(self.buf.get(self.pos..self.filled).unwrap_or(&[]))
    }

    #[inline]
    fn consume(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.filled);
    }
}

fn parse_json_object<R: ByteReader, S: EntrySink>(mut r: R, sink: &mut S) -> SirenResult<()> {
    match r.skip_ws()? {
        Some(b'{') => {}
        Some(_) => {
            return Err(SirenError::model_invalid(
                "lexicon JSON root must be an object",
            ));
        }
        None => return Err(SirenError::model_invalid("lexicon JSON is empty")),
    }

    let mut first = r.skip_ws()?;
    if first == Some(b'}') {
        return expect_eof(&mut r);
    }

    loop {
        match first {
            Some(b'"') => {}
            Some(_) => {
                return Err(SirenError::model_invalid(
                    "lexicon JSON key must be a string",
                ));
            }
            None => return Err(SirenError::model_invalid("truncated lexicon JSON object")),
        }

        let key_start = sink.begin_key()?;
        parse_string_contents(&mut r, sink)?;
        let key = sink.end_key(key_start)?;

        match r.skip_ws()? {
            Some(b':') => {}
            Some(_) => {
                return Err(SirenError::model_invalid(
                    "expected ':' after lexicon JSON key",
                ));
            }
            None => {
                return Err(SirenError::model_invalid(
                    "truncated lexicon JSON after key",
                ));
            }
        }

        match r.skip_ws()? {
            Some(b'"') => {}
            Some(_) => {
                return Err(SirenError::model_invalid(
                    "lexicon JSON value must be a string",
                ));
            }
            None => {
                return Err(SirenError::model_invalid(
                    "truncated lexicon JSON after ':'",
                ));
            }
        }

        let val_start = sink.begin_val()?;
        parse_string_contents(&mut r, sink)?;
        sink.end_val(key, val_start)?;

        match r.skip_ws()? {
            Some(b',') => {
                first = r.skip_ws()?;
            }
            Some(b'}') => {
                return expect_eof(&mut r);
            }
            Some(_) => {
                return Err(SirenError::model_invalid(
                    "expected ',' or '}' in lexicon JSON object",
                ));
            }
            None => return Err(SirenError::model_invalid("truncated lexicon JSON object")),
        }
    }
}

fn expect_eof<R: ByteReader>(r: &mut R) -> SirenResult<()> {
    match r.skip_ws()? {
        None => Ok(()),
        Some(_) => Err(SirenError::model_invalid(
            "trailing data after lexicon JSON object",
        )),
    }
}

#[inline]
fn parse_string_contents<R: ByteReader, S: EntrySink>(r: &mut R, sink: &mut S) -> SirenResult<()> {
    enum Action {
        Done(usize),
        Escape(usize),
        More(usize),
    }

    loop {
        let action = {
            let buf = r.fill_buf()?;
            if buf.is_empty() {
                return Err(SirenError::model_invalid(
                    "unterminated string in lexicon JSON",
                ));
            }

            let mut i = 0;
            let mut found = None;
            while i < buf.len() {
                let b = buf[i];
                if b == b'"' {
                    if i > 0 {
                        sink.push_bytes(&buf[..i])?;
                    }
                    found = Some(Action::Done(i + 1));
                    break;
                }
                if b == b'\\' {
                    if i > 0 {
                        sink.push_bytes(&buf[..i])?;
                    }
                    found = Some(Action::Escape(i + 1));
                    break;
                }
                if b < 0x20 {
                    return Err(SirenError::model_invalid(
                        "unescaped control character in lexicon JSON string",
                    ));
                }
                i += 1;
            }

            match found {
                Some(a) => a,
                None => {
                    sink.push_bytes(buf)?;
                    Action::More(i)
                }
            }
        };

        match action {
            Action::Done(n) => {
                r.consume(n);
                return Ok(());
            }
            Action::Escape(n) => {
                r.consume(n);
                parse_escape(r, sink)?;
            }
            Action::More(n) => {
                r.consume(n);
            }
        }
    }
}

fn parse_escape<R: ByteReader, S: EntrySink>(r: &mut R, sink: &mut S) -> SirenResult<()> {
    let esc = r
        .next_byte()?
        .ok_or_else(|| SirenError::model_invalid("truncated escape sequence in lexicon JSON"))?;
    match esc {
        b'"' => sink.push_byte(b'"'),
        b'\\' => sink.push_byte(b'\\'),
        b'/' => sink.push_byte(b'/'),
        b'b' => sink.push_byte(0x08),
        b'f' => sink.push_byte(0x0C),
        b'n' => sink.push_byte(b'\n'),
        b'r' => sink.push_byte(b'\r'),
        b't' => sink.push_byte(b'\t'),
        b'u' => {
            let hi = read_hex4(r)?;
            let ch = if (0xD800..=0xDBFF).contains(&hi) {
                if r.next_byte()? != Some(b'\\') || r.next_byte()? != Some(b'u') {
                    return Err(SirenError::model_invalid(
                        "unpaired high surrogate in lexicon JSON string",
                    ));
                }
                let lo = read_hex4(r)?;
                if !(0xDC00..=0xDFFF).contains(&lo) {
                    return Err(SirenError::model_invalid(
                        "invalid low surrogate in lexicon JSON string",
                    ));
                }
                let cp = 0x10000 + (((hi - 0xD800) as u32) << 10) + ((lo - 0xDC00) as u32);
                char::from_u32(cp)
                    .ok_or_else(|| SirenError::model_invalid("invalid Unicode surrogate pair"))?
            } else if (0xDC00..=0xDFFF).contains(&hi) {
                return Err(SirenError::model_invalid(
                    "unpaired low surrogate in lexicon JSON string",
                ));
            } else {
                char::from_u32(hi as u32).ok_or_else(|| {
                    SirenError::model_invalid("invalid Unicode escape in lexicon JSON")
                })?
            };
            let mut utf8 = [0u8; 4];
            sink.push_bytes(ch.encode_utf8(&mut utf8).as_bytes())
        }
        _ => Err(SirenError::model_invalid(
            "invalid escape sequence in lexicon JSON",
        )),
    }
}

fn read_hex4<R: ByteReader>(r: &mut R) -> SirenResult<u16> {
    let mut val = 0u16;
    for _ in 0..4 {
        let b = r
            .next_byte()?
            .ok_or_else(|| SirenError::model_invalid("truncated \\u escape in lexicon JSON"))?;
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as u16,
            b'a'..=b'f' => (b - b'a' + 10) as u16,
            b'A'..=b'F' => (b - b'A' + 10) as u16,
            _ => return Err(SirenError::model_invalid("invalid hex digit in \\u escape")),
        };
        val = (val << 4) | digit;
    }
    Ok(val)
}
