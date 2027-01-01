// SPDX-License-Identifier: MIT

//! Zero-dependency, untrusted-input-safe RFC 8259 JSON parser.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use crate::error::{SirenError, SirenResult};

/// Default maximum input size (16 MiB) for small JSON files.
pub const DEFAULT_MAX_BYTES: usize = 16 * 1024 * 1024;

/// Default maximum container nesting depth for JSON arrays and objects.
pub const DEFAULT_MAX_DEPTH: usize = 64;

/// Parsed RFC 8259 JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    #[inline]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(v) => Some(*v),
            _ => None,
        }
    }

    /// Returns the number as `i64` if it is a finite integer within `[i64::MIN, i64::MAX]`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
        let v = self.as_f64()?;
        if !v.is_finite() || v.fract() != 0.0 || v < (i64::MIN as f64) || v >= TWO_POW_63 {
            return None;
        }
        Some(v as i64)
    }

    /// Returns the number as `u64` if it is a finite integer within `[0, u64::MAX]`.
    #[inline]
    pub fn as_u64(&self) -> Option<u64> {
        const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
        let v = self.as_f64()?;
        if !v.is_finite() || v.fract() != 0.0 || v < 0.0 || v >= TWO_POW_64 {
            return None;
        }
        Some(v as u64)
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

/// Parses a JSON string using [`DEFAULT_MAX_BYTES`] and [`DEFAULT_MAX_DEPTH`].
///
/// Duplicate object keys follow RFC 8259 last-wins semantics.
pub fn parse_json(input: &str) -> SirenResult<JsonValue> {
    parse_json_with_limits(input.as_bytes(), DEFAULT_MAX_BYTES, DEFAULT_MAX_DEPTH)
}

/// Validates UTF-8 and parses JSON bytes using [`DEFAULT_MAX_BYTES`] and [`DEFAULT_MAX_DEPTH`].
///
/// Duplicate object keys follow RFC 8259 last-wins semantics.
pub fn parse_json_bytes(input: &[u8]) -> SirenResult<JsonValue> {
    parse_json_with_limits(input, DEFAULT_MAX_BYTES, DEFAULT_MAX_DEPTH)
}

/// Parses JSON bytes enforcing explicit byte-length and nesting-depth caps.
///
/// Duplicate object keys follow RFC 8259 last-wins semantics.
pub fn parse_json_with_limits(
    input: &[u8],
    max_bytes: usize,
    max_depth: usize,
) -> SirenResult<JsonValue> {
    parse_json_inner(input, max_bytes, max_depth, false)
}

/// Parses JSON bytes enforcing explicit limits and rejecting duplicate object keys.
pub(crate) fn parse_json_no_duplicate_keys(
    input: &[u8],
    max_bytes: usize,
    max_depth: usize,
) -> SirenResult<JsonValue> {
    parse_json_inner(input, max_bytes, max_depth, true)
}

/// Reads and parses a JSON file, rejecting files larger than [`DEFAULT_MAX_BYTES`]
/// before reading them into memory.
pub fn parse_json_file(path: &Path) -> SirenResult<JsonValue> {
    let file = File::open(path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            SirenError::model_invalid(format!("json: file not found: {}: {e}", path.display()))
        } else {
            SirenError::model_invalid(format!("json: cannot open {}: {e}", path.display()))
        }
    })?;
    let meta = file.metadata().map_err(|e| {
        SirenError::model_invalid(format!("json: cannot stat {}: {e}", path.display()))
    })?;
    if !meta.is_file() {
        return Err(SirenError::model_invalid(format!(
            "json: path is not a regular file: {}",
            path.display()
        )));
    }
    let len = meta.len();
    if len > DEFAULT_MAX_BYTES as u64 {
        return Err(SirenError::model_invalid(format!(
            "json: file size {len} exceeds max {DEFAULT_MAX_BYTES} bytes"
        )));
    }
    let cap = (len as usize).min(DEFAULT_MAX_BYTES);
    let mut buf = Vec::with_capacity(cap);
    let limit = (DEFAULT_MAX_BYTES as u64).saturating_add(1);
    file.take(limit).read_to_end(&mut buf).map_err(|e| {
        SirenError::model_invalid(format!("json: read failed for {}: {e}", path.display()))
    })?;
    if buf.len() > DEFAULT_MAX_BYTES {
        return Err(SirenError::model_invalid(format!(
            "json: file grew past max {DEFAULT_MAX_BYTES} bytes while reading"
        )));
    }
    parse_json_bytes(&buf)
}

fn parse_json_inner(
    input: &[u8],
    max_bytes: usize,
    max_depth: usize,
    reject_duplicate_keys: bool,
) -> SirenResult<JsonValue> {
    if input.len() > max_bytes {
        return Err(SirenError::model_invalid(format!(
            "json: input size {} exceeds max {max_bytes} bytes",
            input.len()
        )));
    }
    let src = std::str::from_utf8(input)
        .map_err(|e| SirenError::model_invalid(format!("json: invalid UTF-8: {e}")))?;
    let mut parser = Parser {
        src,
        bytes: src.as_bytes(),
        pos: 0,
        max_depth,
        reject_duplicate_keys,
    };
    parser.parse()
}

enum Frame {
    Array(Vec<JsonValue>),
    Object {
        map: BTreeMap<String, JsonValue>,
        key: String,
    },
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    max_depth: usize,
    reject_duplicate_keys: bool,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    fn expect_literal(&mut self, lit: &[u8]) -> SirenResult<()> {
        let end = self
            .pos
            .checked_add(lit.len())
            .ok_or_else(|| SirenError::model_invalid("json: offset overflow"))?;
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(())
        } else {
            Err(SirenError::model_invalid(format!(
                "json: invalid token at byte {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> SirenResult<u16> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| SirenError::model_invalid("json: offset overflow"))?;
        let slice = self
            .src
            .get(self.pos..end)
            .ok_or_else(|| SirenError::model_invalid("json: truncated \\u escape"))?;
        if !slice.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(SirenError::model_invalid(format!(
                "json: invalid \\u hex escape at byte {}",
                self.pos
            )));
        }
        let code = u16::from_str_radix(slice, 16).map_err(|_| {
            SirenError::model_invalid(format!("json: invalid \\u hex escape at byte {}", self.pos))
        })?;
        self.pos = end;
        Ok(code)
    }

    fn parse_string(&mut self) -> SirenResult<String> {
        if self.peek() != Some(b'"') {
            return Err(SirenError::model_invalid(format!(
                "json: expected '\"' at byte {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;

        while let Some(&b) = self.bytes.get(self.pos) {
            match b {
                b'"' => {
                    let chunk = self.src.get(chunk_start..self.pos).ok_or_else(|| {
                        SirenError::model_invalid("json: invalid UTF-8 string boundary")
                    })?;
                    out.push_str(chunk);
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    let chunk = self.src.get(chunk_start..self.pos).ok_or_else(|| {
                        SirenError::model_invalid("json: invalid UTF-8 string boundary")
                    })?;
                    out.push_str(chunk);
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| {
                        SirenError::model_invalid("json: unterminated escape sequence")
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate must be followed by `\u` and a low surrogate.
                                let next_two = self
                                    .pos
                                    .checked_add(2)
                                    .and_then(|end| self.bytes.get(self.pos..end));
                                if next_two != Some(b"\\u") {
                                    return Err(SirenError::model_invalid(format!(
                                        "json: lone high surrogate at byte {}",
                                        self.pos
                                    )));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(SirenError::model_invalid(format!(
                                        "json: invalid low surrogate at byte {}",
                                        self.pos
                                    )));
                                }
                                let scalar = 0x10000u32
                                    + ((u32::from(code) - 0xD800) << 10)
                                    + (u32::from(low) - 0xDC00);
                                let ch = char::from_u32(scalar).ok_or_else(|| {
                                    SirenError::model_invalid("json: invalid surrogate pair")
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(SirenError::model_invalid(format!(
                                    "json: lone low surrogate at byte {}",
                                    self.pos
                                )));
                            } else {
                                let ch = char::from_u32(u32::from(code)).ok_or_else(|| {
                                    SirenError::model_invalid("json: invalid unicode scalar")
                                })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(SirenError::model_invalid(format!(
                                "json: invalid escape sequence at byte {}",
                                self.pos - 1
                            )));
                        }
                    }
                    chunk_start = self.pos;
                }
                0x00..=0x1F => {
                    return Err(SirenError::model_invalid(format!(
                        "json: unescaped control character at byte {}",
                        self.pos
                    )));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }

        Err(SirenError::model_invalid("json: unterminated string"))
    }

    fn parse_number(&mut self) -> SirenResult<f64> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(SirenError::model_invalid(format!(
                        "json: leading zero in number at byte {start}"
                    )));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(SirenError::model_invalid(format!(
                    "json: invalid number at byte {start}"
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SirenError::model_invalid(format!(
                    "json: invalid fractional number at byte {start}"
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(SirenError::model_invalid(format!(
                    "json: invalid exponent in number at byte {start}"
                )));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let slice = self
            .src
            .get(start..self.pos)
            .ok_or_else(|| SirenError::model_invalid("json: invalid number slice"))?;
        let val = slice.parse::<f64>().map_err(|_| {
            SirenError::model_invalid(format!("json: unparseable number at byte {start}"))
        })?;
        if !val.is_finite() {
            return Err(SirenError::model_invalid(format!(
                "json: non-finite number at byte {start}"
            )));
        }
        Ok(val)
    }

    fn parse_object_key_and_colon(&mut self) -> SirenResult<String> {
        let key = self.parse_string()?;
        self.skip_ws();
        if self.peek() != Some(b':') {
            return Err(SirenError::model_invalid(format!(
                "json: expected ':' after object key at byte {}",
                self.pos
            )));
        }
        self.pos += 1;
        Ok(key)
    }

    fn parse(&mut self) -> SirenResult<JsonValue> {
        let mut stack: Vec<Frame> = Vec::new();

        'expect_value: loop {
            self.skip_ws();
            let b = self
                .peek()
                .ok_or_else(|| SirenError::model_invalid("json: unexpected EOF"))?;
            let mut value = match b {
                b'[' => {
                    self.pos += 1;
                    if stack.len() >= self.max_depth {
                        return Err(SirenError::model_invalid(format!(
                            "json: nesting depth exceeds max {}",
                            self.max_depth
                        )));
                    }
                    self.skip_ws();
                    if self.peek() == Some(b']') {
                        self.pos += 1;
                        JsonValue::Array(Vec::new())
                    } else {
                        stack.push(Frame::Array(Vec::new()));
                        continue 'expect_value;
                    }
                }
                b'{' => {
                    self.pos += 1;
                    if stack.len() >= self.max_depth {
                        return Err(SirenError::model_invalid(format!(
                            "json: nesting depth exceeds max {}",
                            self.max_depth
                        )));
                    }
                    self.skip_ws();
                    if self.peek() == Some(b'}') {
                        self.pos += 1;
                        JsonValue::Object(BTreeMap::new())
                    } else {
                        let key = self.parse_object_key_and_colon()?;
                        stack.push(Frame::Object {
                            map: BTreeMap::new(),
                            key,
                        });
                        continue 'expect_value;
                    }
                }
                b'"' => JsonValue::String(self.parse_string()?),
                b't' => {
                    self.expect_literal(b"true")?;
                    JsonValue::Bool(true)
                }
                b'f' => {
                    self.expect_literal(b"false")?;
                    JsonValue::Bool(false)
                }
                b'n' => {
                    self.expect_literal(b"null")?;
                    JsonValue::Null
                }
                b'-' | b'0'..=b'9' => JsonValue::Number(self.parse_number()?),
                _ => {
                    return Err(SirenError::model_invalid(format!(
                        "json: unexpected byte 0x{b:02x} at byte {}",
                        self.pos
                    )));
                }
            };

            loop {
                match stack.pop() {
                    None => {
                        self.skip_ws();
                        if self.pos != self.bytes.len() {
                            return Err(SirenError::model_invalid(format!(
                                "json: trailing data at byte {}",
                                self.pos
                            )));
                        }
                        return Ok(value);
                    }
                    Some(Frame::Array(mut items)) => {
                        items.push(value);
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                stack.push(Frame::Array(items));
                                continue 'expect_value;
                            }
                            Some(b']') => {
                                self.pos += 1;
                                value = JsonValue::Array(items);
                            }
                            Some(_) => {
                                return Err(SirenError::model_invalid(format!(
                                    "json: expected ',' or ']' in array at byte {}",
                                    self.pos
                                )));
                            }
                            None => {
                                return Err(SirenError::model_invalid(
                                    "json: unexpected EOF in array",
                                ));
                            }
                        }
                    }
                    Some(Frame::Object { mut map, key }) => {
                        if self.reject_duplicate_keys && map.contains_key(&key) {
                            return Err(SirenError::model_invalid(format!(
                                "json: duplicate object key at byte {}",
                                self.pos
                            )));
                        }
                        map.insert(key, value);
                        self.skip_ws();
                        match self.peek() {
                            Some(b',') => {
                                self.pos += 1;
                                self.skip_ws();
                                let next_key = self.parse_object_key_and_colon()?;
                                stack.push(Frame::Object { map, key: next_key });
                                continue 'expect_value;
                            }
                            Some(b'}') => {
                                self.pos += 1;
                                value = JsonValue::Object(map);
                            }
                            Some(_) => {
                                return Err(SirenError::model_invalid(format!(
                                    "json: expected ',' or '}}' in object at byte {}",
                                    self.pos
                                )));
                            }
                            None => {
                                return Err(SirenError::model_invalid(
                                    "json: unexpected EOF in object",
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SirenStatus;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempFile(std::path::PathBuf);
    impl TempFile {
        fn create(tag: &str, contents: &[u8]) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siren-core-json-{}-{}-{tag}.json",
                std::process::id(),
                id
            ));
            let mut f = File::create(&path).unwrap();
            f.write_all(contents).unwrap();
            Self(path)
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn json_valid_values_and_accessors() {
        let input = r#"
        {
            "null": null,
            "bool_t": true,
            "bool_f": false,
            "int_pos": 42,
            "int_neg": -17,
            "float": 3.5,
            "sci": -1.25e+2,
            "sci_small": 5E-2,
            "str": "hello \"world\" \\ \/ \b \f \n \r \t \u0041 \uD83D\uDE00",
            "empty_arr": [],
            "empty_obj": {},
            "arr": [1, "two", {"nested": true}]
        }
        "#;
        let v = parse_json(input).unwrap();
        assert!(v.get("null").unwrap().is_null());
        assert_eq!(v.get("bool_t").unwrap().as_bool(), Some(true));
        assert_eq!(v.get("bool_f").unwrap().as_bool(), Some(false));
        assert_eq!(v.get("int_pos").unwrap().as_u64(), Some(42));
        assert_eq!(v.get("int_pos").unwrap().as_i64(), Some(42));
        assert_eq!(v.get("int_neg").unwrap().as_i64(), Some(-17));
        assert_eq!(v.get("int_neg").unwrap().as_u64(), None);
        assert_eq!(v.get("float").unwrap().as_f64(), Some(3.5));
        assert_eq!(v.get("float").unwrap().as_i64(), None);
        assert_eq!(v.get("sci").unwrap().as_f64(), Some(-125.0));
        assert_eq!(v.get("sci_small").unwrap().as_f64(), Some(0.05));
        assert_eq!(
            v.get("str").unwrap().as_str(),
            Some("hello \"world\" \\ / \u{0008} \u{000C} \n \r \t A \u{1F600}")
        );
        assert_eq!(v.get("empty_arr").unwrap().as_array(), Some(&[][..]));
        assert_eq!(v.get("empty_obj").unwrap().as_object().unwrap().len(), 0);
        assert_eq!(
            v.get("arr").unwrap().as_array().unwrap()[2]
                .get("nested")
                .unwrap()
                .as_bool(),
            Some(true)
        );
    }

    #[test]
    fn json_integer_bounds() {
        assert_eq!(JsonValue::Number(0.0).as_u64(), Some(0));
        assert_eq!(JsonValue::Number(f64::NAN).as_i64(), None);
        assert_eq!(JsonValue::Number(f64::INFINITY).as_u64(), None);
        // 2^63 is outside i64::MAX.
        assert_eq!(
            JsonValue::Number(9_223_372_036_854_775_808.0).as_i64(),
            None
        );
        assert_eq!(JsonValue::Number(i64::MIN as f64).as_i64(), Some(i64::MIN));
        // 2^64 is outside u64::MAX.
        assert_eq!(
            JsonValue::Number(18_446_744_073_709_551_616.0).as_u64(),
            None
        );
    }

    #[test]
    fn json_duplicate_keys_policy() {
        let input = br#"{"a": 1, "a": 2}"#;
        let last_wins = parse_json_bytes(input).unwrap();
        assert_eq!(last_wins.get("a").unwrap().as_i64(), Some(2));

        let err =
            parse_json_no_duplicate_keys(input, DEFAULT_MAX_BYTES, DEFAULT_MAX_DEPTH).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
    }

    #[test]
    fn json_rejects_damaged_and_invalid_inputs() {
        let bad_cases = [
            "",
            "   ",
            "\"unterminated",
            "\"bad\\xescape\"",
            "\"raw\nnewline\"",
            "\"raw\x00nul\"",
            "\"\\u123\"",
            "\"\\uZZZZ\"",
            "\"\\uD800\"",
            "\"\\uD800\\u0041\"",
            "\"\\uD800abc\"",
            "\"\\uDC00\"",
            "[1,]",
            "{\"a\":1,}",
            "{a:1}",
            "{\"a\" 1}",
            "01",
            "-01",
            "+1",
            "-",
            "1.",
            "1e",
            "1e+",
            "1e500",
            "-1e500",
            "NaN",
            "Infinity",
            "true false",
            "tru",
            "fals",
            "nul",
            "{\"a\":1} extra",
        ];
        for case in bad_cases {
            let err = parse_json(case).expect_err(&format!("expected error for: {case:?}"));
            assert_eq!(err.status, SirenStatus::ModelInvalid, "case={case:?}");
        }

        // Invalid UTF-8 bytes
        let err = parse_json_bytes(&[b'"', 0xFF, b'"']).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
    }

    #[test]
    fn json_rejects_truncated_inputs() {
        let full = r#"{"a":[1,2,3],"b":"hello\u0020world","c":true}"#;
        for len in 0..full.len() {
            let slice = &full[..len];
            let err = parse_json(slice).expect_err(&format!("truncated at {len} should fail"));
            assert_eq!(err.status, SirenStatus::ModelInvalid);
        }
    }

    #[test]
    fn json_rejects_huge_input_and_oversized_file() {
        let err = parse_json_with_limits(b"[1,2,3]", 4, DEFAULT_MAX_DEPTH).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        let big = vec![b' '; DEFAULT_MAX_BYTES + 1];
        let err = parse_json_bytes(&big).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        let tmp = TempFile::create("valid", br#"{"ok": true}"#);
        let parsed = parse_json_file(&tmp.0).unwrap();
        assert_eq!(parsed.get("ok").unwrap().as_bool(), Some(true));

        let big_file = TempFile::create("oversized", &vec![b'a'; DEFAULT_MAX_BYTES + 1]);
        let err = parse_json_file(&big_file.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
    }

    #[test]
    fn json_rejects_deeply_nested_structures() {
        // Exact boundary for arrays
        let ok_arr = format!(
            "{}{}",
            "[".repeat(DEFAULT_MAX_DEPTH),
            "]".repeat(DEFAULT_MAX_DEPTH)
        );
        assert!(parse_json(&ok_arr).is_ok());

        let too_deep_arr = format!(
            "{}{}",
            "[".repeat(DEFAULT_MAX_DEPTH + 1),
            "]".repeat(DEFAULT_MAX_DEPTH + 1)
        );
        assert_eq!(
            parse_json(&too_deep_arr).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // 10,000 nested arrays must return Err without overflowing the stack
        let huge_arr = "[".repeat(10_000);
        assert_eq!(
            parse_json(&huge_arr).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // 10,000 nested objects must return Err without overflowing the stack
        let huge_obj = "{\"a\":".repeat(10_000);
        assert_eq!(
            parse_json(&huge_obj).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }
}
