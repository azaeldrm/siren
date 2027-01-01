// SPDX-License-Identifier: MIT

//! Zero-dependency, untrusted-input-safe `.safetensors` reader.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use crate::error::{SirenError, SirenResult};
use crate::gguf::MmapFile;
use crate::gguf::quant::{bf16_to_f32, f16_to_f32};
use crate::json::{JsonValue, parse_json_no_duplicate_keys};

/// Default maximum allowed JSON header size (16 MiB).
pub const DEFAULT_MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;

/// Maximum JSON nesting depth allowed inside a safetensors header.
pub const MAX_HEADER_DEPTH: usize = 8;

/// Maximum supported tensor rank (number of dimensions).
pub const MAX_TENSOR_DIMS: usize = 16;

/// Element data types defined by the safetensors format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafeDtype {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
}

impl SafeDtype {
    pub fn parse(s: &str) -> SirenResult<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F64" => Ok(Self::F64),
            "I64" => Ok(Self::I64),
            "I32" => Ok(Self::I32),
            "I16" => Ok(Self::I16),
            "I8" => Ok(Self::I8),
            "U64" => Ok(Self::U64),
            "U32" => Ok(Self::U32),
            "U16" => Ok(Self::U16),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            other => Err(SirenError::model_invalid(format!(
                "safetensors: unknown dtype '{other}'"
            ))),
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::F64 => "F64",
            Self::I64 => "I64",
            Self::I32 => "I32",
            Self::I16 => "I16",
            Self::I8 => "I8",
            Self::U64 => "U64",
            Self::U32 => "U32",
            Self::U16 => "U16",
            Self::U8 => "U8",
            Self::Bool => "BOOL",
        }
    }

    #[inline]
    pub const fn element_size(self) -> usize {
        match self {
            Self::F64 | Self::I64 | Self::U64 => 8,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::BF16 | Self::I16 | Self::U16 => 2,
            Self::I8 | Self::U8 | Self::Bool => 1,
        }
    }
}

/// Validated metadata for a single tensor in a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafeTensorInfo {
    pub name: String,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    /// Byte offset range `[start, end)` relative to the start of the tensor data section.
    pub data_offsets: (usize, usize),
}

#[derive(Debug)]
enum Backing {
    Mmap(MmapFile),
    Owned(Vec<u8>),
}

impl Backing {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_slice(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Safe, validated reader for `.safetensors` files backed by mmap or an owned buffer.
#[derive(Debug)]
pub struct SafetensorsFile {
    backing: Backing,
    data_offset: usize,
    metadata: BTreeMap<String, String>,
    tensors: Vec<SafeTensorInfo>,
    tensor_map: HashMap<String, usize>,
}

impl SafetensorsFile {
    /// Opens and validates a `.safetensors` file via read-only memory mapping.
    pub fn open(path: &Path) -> SirenResult<Self> {
        let mmap = MmapFile::open(path)?;
        Self::from_backing(Backing::Mmap(mmap))
    }

    /// Validates a `.safetensors` archive already loaded in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> SirenResult<Self> {
        Self::from_backing(Backing::Owned(bytes))
    }

    fn from_backing(backing: Backing) -> SirenResult<Self> {
        let bytes = backing.as_slice();
        if bytes.len() < 8 {
            return Err(SirenError::model_invalid(
                "safetensors: file too short for header length (< 8 bytes)",
            ));
        }

        let header_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        if header_len_u64 == 0 {
            return Err(SirenError::model_invalid(
                "safetensors: header length is zero",
            ));
        }
        if header_len_u64 > DEFAULT_MAX_HEADER_BYTES as u64 {
            return Err(SirenError::model_invalid(format!(
                "safetensors: header length {header_len_u64} exceeds max {DEFAULT_MAX_HEADER_BYTES} bytes"
            )));
        }
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| SirenError::model_invalid("safetensors: header length overflow"))?;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| SirenError::model_invalid("safetensors: data offset overflow"))?;
        if data_offset > bytes.len() {
            return Err(SirenError::model_invalid(format!(
                "safetensors: header length {header_len} exceeds file length {}",
                bytes.len()
            )));
        }

        let header_bytes = &bytes[8..data_offset];
        let data_len = bytes.len() - data_offset;

        let root =
            parse_json_no_duplicate_keys(header_bytes, DEFAULT_MAX_HEADER_BYTES, MAX_HEADER_DEPTH)?;
        let root_obj = root.as_object().ok_or_else(|| {
            SirenError::model_invalid("safetensors: header root must be a JSON object")
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = Vec::new();
        let mut tensor_map = HashMap::new();
        let mut non_empty_ranges: Vec<(usize, usize, usize)> = Vec::new();

        for (key, value) in root_obj {
            if key == "__metadata__" {
                let meta_obj = value.as_object().ok_or_else(|| {
                    SirenError::model_invalid("safetensors: __metadata__ must be a JSON object")
                })?;
                for (mk, mv) in meta_obj {
                    let s = mv.as_str().ok_or_else(|| {
                        SirenError::model_invalid(format!(
                            "safetensors: __metadata__ value for '{mk}' must be a string"
                        ))
                    })?;
                    metadata.insert(mk.clone(), s.to_owned());
                }
                continue;
            }

            if key.is_empty() {
                return Err(SirenError::model_invalid("safetensors: empty tensor name"));
            }

            let obj = value.as_object().ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' must be a JSON object"
                ))
            })?;

            let dtype_str = obj
                .get("dtype")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| {
                    SirenError::model_invalid(format!(
                        "safetensors: tensor '{key}' missing string dtype"
                    ))
                })?;
            let dtype = SafeDtype::parse(dtype_str)?;

            let shape_arr = obj
                .get("shape")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    SirenError::model_invalid(format!(
                        "safetensors: tensor '{key}' missing array shape"
                    ))
                })?;
            if shape_arr.len() > MAX_TENSOR_DIMS {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' has {} dims (max {MAX_TENSOR_DIMS})",
                    shape_arr.len()
                )));
            }
            let mut shape = Vec::with_capacity(shape_arr.len());
            let mut n_elems: usize = 1;
            for item in shape_arr {
                let dim = parse_exact_usize(item).ok_or_else(|| {
                    SirenError::model_invalid(format!(
                        "safetensors: tensor '{key}' has invalid shape dimension"
                    ))
                })?;
                n_elems = n_elems.checked_mul(dim).ok_or_else(|| {
                    SirenError::model_invalid(format!("safetensors: tensor '{key}' shape overflow"))
                })?;
                shape.push(dim);
            }

            let offsets_arr = obj
                .get("data_offsets")
                .and_then(JsonValue::as_array)
                .ok_or_else(|| {
                    SirenError::model_invalid(format!(
                        "safetensors: tensor '{key}' missing array data_offsets"
                    ))
                })?;
            if offsets_arr.len() != 2 {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' data_offsets must have length 2"
                )));
            }
            let start = parse_exact_usize(&offsets_arr[0]).ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' has invalid start offset"
                ))
            })?;
            let end = parse_exact_usize(&offsets_arr[1]).ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' has invalid end offset"
                ))
            })?;
            if start > end {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' has start offset {start} > end offset {end}"
                )));
            }
            if end > data_len {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' range [{start}, {end}) exceeds data length {data_len}"
                )));
            }
            let abs_start = data_offset.checked_add(start).ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' start offset overflow"
                ))
            })?;
            let abs_end = data_offset.checked_add(end).ok_or_else(|| {
                SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' end offset overflow"
                ))
            })?;
            if abs_end > bytes.len() || abs_start > abs_end {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' out of file bounds"
                )));
            }

            let expected_bytes = n_elems.checked_mul(dtype.element_size()).ok_or_else(|| {
                SirenError::model_invalid(format!("safetensors: tensor '{key}' byte size overflow"))
            })?;
            let actual_bytes = end - start;
            if expected_bytes != actual_bytes {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: tensor '{key}' byte length mismatch (expected {expected_bytes}, got {actual_bytes})"
                )));
            }

            let idx = tensors.len();
            if start < end {
                non_empty_ranges.push((start, end, idx));
            }
            tensor_map.insert(key.clone(), idx);
            tensors.push(SafeTensorInfo {
                name: key.clone(),
                dtype,
                shape,
                data_offsets: (start, end),
            });
        }

        // Reject overlapping non-empty tensor byte ranges.
        non_empty_ranges.sort_unstable_by_key(|&(start, end, _)| (start, end));
        for pair in non_empty_ranges.windows(2) {
            let (prev_start, prev_end, prev_idx) = pair[0];
            let (cur_start, _cur_end, cur_idx) = pair[1];
            if prev_end > cur_start {
                return Err(SirenError::model_invalid(format!(
                    "safetensors: overlapping tensor byte ranges for '{}' [{prev_start}, {prev_end}) and '{}' [{cur_start}, ...)",
                    tensors[prev_idx].name, tensors[cur_idx].name
                )));
            }
        }

        Ok(Self {
            backing,
            data_offset,
            metadata,
            tensors,
            tensor_map,
        })
    }

    #[inline]
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    #[inline]
    pub fn tensors(&self) -> impl Iterator<Item = &SafeTensorInfo> {
        self.tensors.iter()
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&SafeTensorInfo> {
        self.tensor_map.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Returns the raw little-endian bytes for the named tensor.
    pub fn tensor_bytes(&self, name: &str) -> SirenResult<&[u8]> {
        let info = self.tensor_info(name).ok_or_else(|| {
            SirenError::model_invalid(format!("safetensors: missing tensor '{name}'"))
        })?;
        let (start, end) = info.data_offsets;
        let abs_start = self.data_offset.checked_add(start).ok_or_else(|| {
            SirenError::model_invalid(format!("safetensors: tensor '{name}' overflow"))
        })?;
        let abs_end = self.data_offset.checked_add(end).ok_or_else(|| {
            SirenError::model_invalid(format!("safetensors: tensor '{name}' overflow"))
        })?;
        self.backing
            .as_slice()
            .get(abs_start..abs_end)
            .ok_or_else(|| {
                SirenError::model_invalid(format!("safetensors: tensor '{name}' out of bounds"))
            })
    }

    /// Reads an `F32`, `F16`, or `BF16` tensor as owned `f32` values.
    pub fn tensor_f32(&self, name: &str) -> SirenResult<Vec<f32>> {
        let info = self.tensor_info(name).ok_or_else(|| {
            SirenError::model_invalid(format!("safetensors: missing tensor '{name}'"))
        })?;
        let bytes = self.tensor_bytes(name)?;
        match info.dtype {
            SafeDtype::F32 => {
                if !bytes.len().is_multiple_of(4) {
                    return Err(SirenError::model_invalid(format!(
                        "safetensors: F32 tensor '{name}' byte length not divisible by 4"
                    )));
                }
                let mut out = Vec::with_capacity(bytes.len() / 4);
                for &chunk in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes(chunk));
                }
                Ok(out)
            }
            SafeDtype::F16 => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(SirenError::model_invalid(format!(
                        "safetensors: F16 tensor '{name}' byte length not divisible by 2"
                    )));
                }
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            SafeDtype::BF16 => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(SirenError::model_invalid(format!(
                        "safetensors: BF16 tensor '{name}' byte length not divisible by 2"
                    )));
                }
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for &chunk in bytes.as_chunks::<2>().0 {
                    out.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(out)
            }
            other => Err(SirenError::model_invalid(format!(
                "safetensors: tensor '{name}' dtype {} cannot be read as f32",
                other.as_str()
            ))),
        }
    }
}

fn parse_exact_usize(value: &JsonValue) -> Option<usize> {
    let f = value.as_f64()?;
    if f.is_sign_negative() {
        return None;
    }
    let u = value.as_u64()?;
    usize::try_from(u).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SirenStatus;
    use crate::gguf::quant::f32_to_f16;
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempFile(std::path::PathBuf);
    impl TempFile {
        fn create(tag: &str, bytes: &[u8]) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siren-core-safetensors-{}-{}-{tag}.safetensors",
                std::process::id(),
                id
            ));
            let mut f = File::create(&path).unwrap();
            f.write_all(bytes).unwrap();
            Self(path)
        }
    }
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn build_safetensors(header_json: &str, data: &[u8]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + header_json.len() + data.len());
        buf.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
        buf.extend_from_slice(header_json.as_bytes());
        buf.extend_from_slice(data);
        buf
    }

    #[test]
    fn safetensors_valid_roundtrip_memory_and_file() {
        let mut data = Vec::new();
        // F32: [1.5, -2.25] -> 8 bytes [0..8]
        for v in [1.5f32, -2.25f32] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        // F16: [0.5, 4.0] -> 4 bytes [8..12]
        for v in [0.5f32, 4.0f32] {
            data.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        // BF16: [1.0, -3.0] -> 4 bytes [12..16]
        for v in [1.0f32, -3.0f32] {
            let top = (v.to_bits() >> 16) as u16;
            data.extend_from_slice(&top.to_le_bytes());
        }
        // I32: [42, -7] -> 8 bytes [16..24]
        for v in [42i32, -7i32] {
            data.extend_from_slice(&v.to_le_bytes());
        }

        // Intentional odd header length (trailing space) checks unaligned LE reads.
        let mut header = r#"{"__metadata__":{"format":"pt","note":"unit"},"t_f32":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"t_f16":{"dtype":"F16","shape":[1,2],"data_offsets":[8,12]},"t_bf16":{"dtype":"BF16","shape":[2],"data_offsets":[12,16]},"t_i32":{"dtype":"I32","shape":[2],"data_offsets":[16,24]},"t_empty":{"dtype":"F32","shape":[0,4],"data_offsets":[0,0]}}"#.to_owned();
        if (8 + header.len()).is_multiple_of(4) {
            header.push(' ');
        }

        let raw = build_safetensors(&header, &data);
        let tmp = TempFile::create("valid", &raw);

        for st in [
            SafetensorsFile::from_bytes(raw.clone()).unwrap(),
            SafetensorsFile::open(&tmp.0).unwrap(),
        ] {
            assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
            assert_eq!(st.metadata().get("note").map(String::as_str), Some("unit"));
            assert_eq!(st.tensors().count(), 5);

            assert_eq!(st.tensor_f32("t_f32").unwrap(), vec![1.5, -2.25]);
            assert_eq!(st.tensor_f32("t_f16").unwrap(), vec![0.5, 4.0]);
            assert_eq!(st.tensor_f32("t_bf16").unwrap(), vec![1.0, -3.0]);
            assert_eq!(st.tensor_f32("t_empty").unwrap(), Vec::<f32>::new());

            let i32_bytes = st.tensor_bytes("t_i32").unwrap();
            assert_eq!(i32_bytes.len(), 8);
            assert_eq!(
                i32::from_le_bytes([i32_bytes[0], i32_bytes[1], i32_bytes[2], i32_bytes[3]]),
                42
            );
            assert_eq!(
                i32::from_le_bytes([i32_bytes[4], i32_bytes[5], i32_bytes[6], i32_bytes[7]]),
                -7
            );
            assert_eq!(
                st.tensor_f32("t_i32").unwrap_err().status,
                SirenStatus::ModelInvalid
            );
            assert_eq!(st.tensor_info("t_f16").unwrap().shape, vec![1, 2]);
            assert!(st.tensor_info("missing").is_none());
            assert_eq!(
                st.tensor_bytes("missing").unwrap_err().status,
                SirenStatus::ModelInvalid
            );
        }
    }

    #[test]
    fn safetensors_rejects_cut_short_files() {
        for len in 0..8 {
            let err = SafetensorsFile::from_bytes(vec![0u8; len]).unwrap_err();
            assert_eq!(err.status, SirenStatus::ModelInvalid);
        }

        // Truncated inside header
        let header = r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let full = build_safetensors(header, &[0u8; 4]);
        let trunc_header = full[..8 + 10].to_vec();
        assert_eq!(
            SafetensorsFile::from_bytes(trunc_header)
                .unwrap_err()
                .status,
            SirenStatus::ModelInvalid
        );

        // Truncated inside tensor data
        let trunc_data = full[..full.len() - 1].to_vec();
        assert_eq!(
            SafetensorsFile::from_bytes(trunc_data).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn safetensors_rejects_huge_header_lengths_without_allocating() {
        for len in [0u64, 100_000_000u64, u64::MAX] {
            let bytes = len.to_le_bytes().to_vec();
            let err = SafetensorsFile::from_bytes(bytes).unwrap_err();
            assert_eq!(err.status, SirenStatus::ModelInvalid);
        }

        // Header claims more bytes than the file contains
        let mut bytes = 1024u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert_eq!(
            SafetensorsFile::from_bytes(bytes).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn safetensors_rejects_damaged_headers_and_invariants() {
        // Invalid UTF-8 in header
        let mut bad_utf8 = 2u64.to_le_bytes().to_vec();
        bad_utf8.extend_from_slice(&[0xFF, 0xFE]);
        assert_eq!(
            SafetensorsFile::from_bytes(bad_utf8).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let cases: &[(&str, &[u8])] = &[
            // Invalid JSON
            ("{bad", &[]),
            // Non-object root
            ("[]", &[]),
            // Duplicate tensor key
            (
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            // Bad __metadata__
            (r#"{"__metadata__":[]}"#, &[]),
            (r#"{"__metadata__":{"k":123}}"#, &[]),
            // Empty tensor name
            (
                r#"{"":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            // Unknown dtype
            (
                r#"{"t":{"dtype":"F8","shape":[1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            // Bad shape (negative, float, too many dims)
            (
                r#"{"t":{"dtype":"U8","shape":[-1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[1.5],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"data_offsets":[0,1]}}"#,
                &[0u8; 1],
            ),
            // Wrong data_offsets length
            (
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0]}}"#,
                &[0u8; 1],
            ),
            (
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[0,1,2]}}"#,
                &[0u8; 2],
            ),
            // start > end
            (
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[2,1]}}"#,
                &[0u8; 4],
            ),
            // Byte length mismatch vs shape * dtype
            (
                r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
                &[0u8; 8],
            ),
            // Overlapping tensor byte ranges
            (
                r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#,
                &[0u8; 6],
            ),
            // Negative zero offset
            (
                r#"{"t":{"dtype":"U8","shape":[1],"data_offsets":[-0,1]}}"#,
                &[0u8; 1],
            ),
            // Shape multiplication overflow (1 << 40) * (1 << 40)
            (
                r#"{"t":{"dtype":"F32","shape":[1099511627776,1099511627776],"data_offsets":[0,0]}}"#,
                &[],
            ),
            // Deeply nested JSON inside header
            (
                r#"{"a":{"b":{"c":{"d":{"e":{"f":{"g":{"h":{"i":1}}}}}}}}}"#,
                &[],
            ),
        ];

        for &(header, data) in cases {
            let raw = build_safetensors(header, data);
            let err = SafetensorsFile::from_bytes(raw)
                .expect_err(&format!("expected error for header: {header}"));
            assert_eq!(err.status, SirenStatus::ModelInvalid, "header={header}");
        }
    }
}
