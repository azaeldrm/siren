// Adapted from Roar (MIT)

pub mod kv;
pub mod quant;

pub use kv::{
    GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufArray, GgufMeta, GgufType, GgufValue, TensorInfo,
};

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::{SirenError, SirenResult};

const MAX_ARRAY_DEPTH: usize = 16;
const MAX_TENSOR_DIMS: usize = 16;

/// Read-only memory-mapped file backing zero-copy GGUF tensor access.
///
/// # External Truncation Invariant
/// As with any POSIX `mmap` mapping, the caller must ensure the backing file is
/// not truncated or shrunk by another process while this `MmapFile` is alive;
/// reading mapped pages past a truncated EOF raises `SIGBUS`.
#[cfg(unix)]
pub struct MmapFile {
    ptr: *mut std::ffi::c_void,
    len: usize,
}

#[cfg(unix)]
// SAFETY: `MmapFile` owns an immutable `PROT_READ | MAP_PRIVATE` mapping that is
// unmapped only in `Drop` when exclusive ownership (`&mut self`) is held.
unsafe impl Send for MmapFile {}
#[cfg(unix)]
// SAFETY: Shared references only expose `&[u8]` over the immutable read-only mapping.
unsafe impl Sync for MmapFile {}

#[cfg(unix)]
impl MmapFile {
    pub fn open(path: &Path) -> SirenResult<Self> {
        use std::os::unix::io::AsRawFd;

        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

        #[cfg(target_pointer_width = "64")]
        type OffT = i64;
        #[cfg(target_pointer_width = "32")]
        type OffT = i32;

        // SAFETY: Standard POSIX `mmap`/`munmap` declarations matching libc signatures.
        unsafe extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: OffT,
            ) -> *mut std::ffi::c_void;
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        // Silence unused lint inside impl block if drop calls its own extern.
        // SAFETY: Function pointer cast to the matching POSIX `munmap` extern signature.
        let _ = munmap as unsafe extern "C" fn(*mut std::ffi::c_void, usize) -> i32;

        let file = File::open(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                SirenError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                SirenError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;

        let meta = file
            .metadata()
            .map_err(|e| SirenError::bad_file(format!("{}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(SirenError::bad_file(format!(
                "{}: path is not a regular file",
                path.display()
            )));
        }
        let len_u64 = meta.len();
        if len_u64 == 0 {
            return Err(SirenError::bad_file(format!(
                "{}: empty file",
                path.display()
            )));
        }
        let len = usize::try_from(len_u64)
            .map_err(|_| SirenError::bad_file(format!("{}: file too large", path.display())))?;
        if len > isize::MAX as usize {
            return Err(SirenError::model_invalid(format!(
                "{}: file exceeds isize::MAX bytes ({len})",
                path.display()
            )));
        }

        // SAFETY: `file` is a valid open regular file descriptor, `len > 0`, and
        // `PROT_READ | MAP_PRIVATE` creates an isolated read-only mapping.
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == MAP_FAILED || ptr.is_null() {
            let err = io::Error::last_os_error();
            return Err(SirenError::bad_file(format!(
                "{}: mmap failed: {err}",
                path.display()
            )));
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` is a valid read-only mapping of `self.len` bytes
            // kept alive for the lifetime of `&self`.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(unix)]
impl Drop for MmapFile {
    fn drop(&mut self) {
        // SAFETY: Standard POSIX `munmap` declaration matching libc signature.
        unsafe extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: `self.ptr` and `self.len` come from a successful `mmap` call
            // and are cleared immediately so they are never unmapped twice.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

#[cfg(not(unix))]
pub struct MmapFile {
    data: Vec<u8>,
}

#[cfg(not(unix))]
impl MmapFile {
    pub fn open(path: &Path) -> SirenResult<Self> {
        let meta = std::fs::metadata(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                SirenError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                SirenError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;
        if !meta.is_file() {
            return Err(SirenError::bad_file(format!(
                "{}: path is not a regular file",
                path.display()
            )));
        }
        if meta.len() == 0 {
            return Err(SirenError::bad_file(format!(
                "{}: empty file",
                path.display()
            )));
        }
        let data = std::fs::read(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                SirenError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                SirenError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;
        Ok(Self { data })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile")
            .field("len", &self.len())
            .finish()
    }
}

trait HeaderReader {
    fn pos(&self) -> u64;
    fn remaining(&self) -> u64;
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> SirenResult<()>;
    fn read_u8_vec(&mut self, n: usize) -> SirenResult<Vec<u8>>;

    #[inline]
    fn read_u8(&mut self) -> SirenResult<u8> {
        let mut b = [0u8; 1];
        self.read_exact_bytes(&mut b)?;
        Ok(b[0])
    }

    #[inline]
    fn read_i8(&mut self) -> SirenResult<i8> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> SirenResult<u16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    #[inline]
    fn read_i16(&mut self) -> SirenResult<i16> {
        let mut b = [0u8; 2];
        self.read_exact_bytes(&mut b)?;
        Ok(i16::from_le_bytes(b))
    }

    #[inline]
    fn read_u32(&mut self) -> SirenResult<u32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    #[inline]
    fn read_i32(&mut self) -> SirenResult<i32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }

    #[inline]
    fn read_u64(&mut self) -> SirenResult<u64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    #[inline]
    fn read_i64(&mut self) -> SirenResult<i64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(i64::from_le_bytes(b))
    }

    #[inline]
    fn read_f32(&mut self) -> SirenResult<f32> {
        let mut b = [0u8; 4];
        self.read_exact_bytes(&mut b)?;
        Ok(f32::from_le_bytes(b))
    }

    #[inline]
    fn read_f64(&mut self) -> SirenResult<f64> {
        let mut b = [0u8; 8];
        self.read_exact_bytes(&mut b)?;
        Ok(f64::from_le_bytes(b))
    }

    #[inline]
    fn read_bool(&mut self) -> SirenResult<bool> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            v => Err(SirenError::bad_file(format!("gguf: invalid bool byte {v}"))),
        }
    }

    fn read_string(&mut self) -> SirenResult<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| SirenError::bad_file("gguf: string length overflow"))?;
        if len_u64 > self.remaining() {
            return Err(SirenError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {len} bytes, have {})",
                self.pos(),
                self.remaining()
            )));
        }
        let bytes = self.read_u8_vec(len)?;
        String::from_utf8(bytes)
            .map_err(|e| SirenError::bad_file(format!("gguf: invalid UTF-8 string: {e}")))
    }

    fn check_array_count(&self, count_u64: u64, min_elem_bytes: u64) -> SirenResult<usize> {
        let count = usize::try_from(count_u64)
            .map_err(|_| SirenError::bad_file("gguf: array length overflow"))?;
        if min_elem_bytes > 0 && count_u64 > self.remaining() / min_elem_bytes {
            return Err(SirenError::bad_file(format!(
                "gguf: array length {count} exceeds remaining {} bytes",
                self.remaining()
            )));
        }
        Ok(count)
    }

    fn read_array(&mut self, depth: usize) -> SirenResult<GgufArray> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(SirenError::bad_file("gguf: array nesting depth exceeded"));
        }
        let elem_type = self.read_u32()?;
        let count_u64 = self.read_u64()?;
        match elem_type {
            0 => {
                let n = self.check_array_count(count_u64, 1)?;
                Ok(GgufArray::U8(self.read_u8_vec(n)?))
            }
            1 => {
                let n = self.check_array_count(count_u64, 1)?;
                let bytes = self.read_u8_vec(n)?;
                let mut v = Vec::with_capacity(n);
                for b in bytes {
                    v.push(b as i8);
                }
                Ok(GgufArray::I8(v))
            }
            2 => {
                let n = self.check_array_count(count_u64, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u16()?);
                }
                Ok(GgufArray::U16(v))
            }
            3 => {
                let n = self.check_array_count(count_u64, 2)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i16()?);
                }
                Ok(GgufArray::I16(v))
            }
            4 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u32()?);
                }
                Ok(GgufArray::U32(v))
            }
            5 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i32()?);
                }
                Ok(GgufArray::I32(v))
            }
            6 => {
                let n = self.check_array_count(count_u64, 4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_f32()?);
                }
                Ok(GgufArray::F32(v))
            }
            7 => {
                let n = self.check_array_count(count_u64, 1)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_bool()?);
                }
                Ok(GgufArray::Bool(v))
            }
            8 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_string()?);
                }
                Ok(GgufArray::String(v))
            }
            9 => {
                let n = self.check_array_count(count_u64, 12)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(GgufValue::Array(self.read_array(depth + 1)?));
                }
                Ok(GgufArray::Nested(v))
            }
            10 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_u64()?);
                }
                Ok(GgufArray::U64(v))
            }
            11 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_i64()?);
                }
                Ok(GgufArray::I64(v))
            }
            12 => {
                let n = self.check_array_count(count_u64, 8)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.read_f64()?);
                }
                Ok(GgufArray::F64(v))
            }
            other => Err(SirenError::bad_file(format!(
                "gguf: unknown array element type {other}"
            ))),
        }
    }

    fn read_value(&mut self, type_id: u32, depth: usize) -> SirenResult<GgufValue> {
        match type_id {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_i8()?)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_i16()?)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_i32()?)),
            6 => Ok(GgufValue::F32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_bool()?)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => Ok(GgufValue::Array(self.read_array(depth)?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_i64()?)),
            12 => Ok(GgufValue::F64(self.read_f64()?)),
            other => Err(SirenError::bad_file(format!(
                "gguf: unknown value type {other}"
            ))),
        }
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
}

impl HeaderReader for Cursor<'_> {
    #[inline]
    fn pos(&self) -> u64 {
        self.pos as u64
    }

    #[inline]
    fn remaining(&self) -> u64 {
        self.data.len().saturating_sub(self.pos) as u64
    }

    #[inline]
    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> SirenResult<()> {
        let end = self
            .pos
            .checked_add(dst.len())
            .ok_or_else(|| SirenError::bad_file("gguf: cursor overflow"))?;
        if end > self.data.len() {
            return Err(SirenError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {} bytes, have {})",
                self.pos,
                dst.len(),
                self.remaining()
            )));
        }
        dst.copy_from_slice(&self.data[self.pos..end]);
        self.pos = end;
        Ok(())
    }

    #[inline]
    fn read_u8_vec(&mut self, n: usize) -> SirenResult<Vec<u8>> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SirenError::bad_file("gguf: cursor overflow"))?;
        if end > self.data.len() {
            return Err(SirenError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {n} bytes, have {})",
                self.pos,
                self.remaining()
            )));
        }
        let v = self.data[self.pos..end].to_vec();
        self.pos = end;
        Ok(v)
    }
}

struct StreamReader {
    reader: BufReader<File>,
    pos: u64,
    file_len: u64,
}

impl StreamReader {
    fn new(file: File, file_len: u64) -> Self {
        Self {
            reader: BufReader::new(file),
            pos: 0,
            file_len,
        }
    }

    fn into_file(self) -> File {
        self.reader.into_inner()
    }
}

impl HeaderReader for StreamReader {
    #[inline]
    fn pos(&self) -> u64 {
        self.pos
    }

    #[inline]
    fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.pos)
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8]) -> SirenResult<()> {
        let n_u64 = dst.len() as u64;
        let end = self
            .pos
            .checked_add(n_u64)
            .ok_or_else(|| SirenError::bad_file("gguf: stream offset overflow"))?;
        if end > self.file_len {
            return Err(SirenError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {} bytes, have {})",
                self.pos,
                dst.len(),
                self.remaining()
            )));
        }
        self.reader.read_exact(dst).map_err(|e| {
            SirenError::bad_file(format!("gguf: unexpected EOF at offset {}: {e}", self.pos))
        })?;
        self.pos = end;
        Ok(())
    }

    fn read_u8_vec(&mut self, n: usize) -> SirenResult<Vec<u8>> {
        let n_u64 = n as u64;
        if n_u64 > self.remaining() {
            return Err(SirenError::bad_file(format!(
                "gguf: unexpected EOF at offset {} (need {n} bytes, have {})",
                self.pos,
                self.remaining()
            )));
        }
        let mut buf = vec![0u8; n];
        self.read_exact_bytes(&mut buf)?;
        Ok(buf)
    }
}

struct ParsedHeader {
    version: u32,
    alignment: usize,
    data_offset: u64,
    kv: HashMap<String, GgufValue>,
    kv_order: Vec<String>,
    tensors: Vec<TensorInfo>,
    tensor_map: HashMap<String, usize>,
}

fn align_up_u64(offset: u64, alignment: u64) -> SirenResult<u64> {
    if alignment == 0 {
        return Err(SirenError::bad_file("gguf: zero alignment"));
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or_else(|| SirenError::bad_file("gguf: alignment overflow"))
    }
}

#[cfg(test)]
fn align_up(offset: usize, alignment: usize) -> SirenResult<usize> {
    let aligned = align_up_u64(offset as u64, alignment as u64)?;
    usize::try_from(aligned).map_err(|_| SirenError::bad_file("gguf: alignment overflow"))
}

fn parse_header<R: HeaderReader>(reader: &mut R, file_len: u64) -> SirenResult<ParsedHeader> {
    let mut magic = [0u8; 4];
    reader.read_exact_bytes(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(SirenError::bad_file("gguf: bad magic"));
    }

    let version = reader.read_u32()?;
    if version != 2 && version != 3 {
        return Err(SirenError::bad_file(format!(
            "gguf: unsupported version {version} (expected 2 or 3)"
        )));
    }

    let n_tensors_u64 = reader.read_u64()?;
    let n_kv_u64 = reader.read_u64()?;

    // Guard pre-allocation against corrupted headers.
    // Minimum KV entry: 8B key len + 4B value type + 1B min value = 13 bytes.
    let n_kv =
        usize::try_from(n_kv_u64).map_err(|_| SirenError::bad_file("gguf: n_kv overflow"))?;
    if n_kv_u64 > reader.remaining() / 13 {
        return Err(SirenError::bad_file("gguf: n_kv exceeds file size"));
    }

    let mut kv = HashMap::with_capacity(n_kv);
    let mut kv_order = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        let key = reader.read_string()?;
        let value_type = reader.read_u32()?;
        let value = reader.read_value(value_type, 0)?;
        if !kv.contains_key(&key) {
            kv_order.push(key.clone());
        }
        kv.insert(key, value);
    }

    // Minimum tensor descriptor: 8B name len + 4B n_dims + 4B dtype + 8B offset = 24 bytes.
    let n_tensors = usize::try_from(n_tensors_u64)
        .map_err(|_| SirenError::bad_file("gguf: n_tensors overflow"))?;
    if n_tensors_u64 > reader.remaining() / 24 {
        return Err(SirenError::bad_file("gguf: n_tensors exceeds file size"));
    }

    let mut tensors = Vec::with_capacity(n_tensors);
    let mut tensor_map = HashMap::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = reader.read_string()?;
        if name.is_empty() {
            return Err(SirenError::bad_file("gguf: empty tensor name"));
        }
        let n_dims = reader.read_u32()? as usize;
        if n_dims > MAX_TENSOR_DIMS {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{name}' has too many dims ({n_dims})"
            )));
        }
        if (n_dims as u64) > reader.remaining() / 8 {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{name}' dims exceed remaining bytes"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(reader.read_u64()?);
        }
        let dtype = GgufType::from_u32(reader.read_u32()?);
        let offset = reader.read_u64()?;
        let nbytes = dtype.tensor_bytes(&dims)?;

        let idx = tensors.len();
        if tensor_map.insert(name.clone(), idx).is_some() {
            return Err(SirenError::bad_file(format!(
                "gguf: duplicate tensor name '{name}'"
            )));
        }
        tensors.push(TensorInfo {
            name,
            dims,
            dtype,
            offset,
            nbytes,
        });
    }

    let alignment = match kv.get("general.alignment") {
        Some(GgufValue::U32(a)) => {
            let a = *a as usize;
            if a == 0 || !a.is_power_of_two() {
                return Err(SirenError::bad_file(format!(
                    "gguf: invalid general.alignment {a}"
                )));
            }
            a
        }
        Some(_) => {
            return Err(SirenError::bad_file("gguf: general.alignment must be u32"));
        }
        None => GGUF_DEFAULT_ALIGNMENT,
    };

    let data_offset = align_up_u64(reader.pos(), alignment as u64)?;
    if !tensors.is_empty() && data_offset > file_len {
        return Err(SirenError::bad_file(format!(
            "gguf: data_offset {data_offset} exceeds file length {file_len}"
        )));
    }

    for t in &tensors {
        let start = data_offset.checked_add(t.offset).ok_or_else(|| {
            SirenError::bad_file(format!("gguf: tensor '{}' start overflow", t.name))
        })?;
        let end = start.checked_add(t.nbytes as u64).ok_or_else(|| {
            SirenError::bad_file(format!("gguf: tensor '{}' end overflow", t.name))
        })?;
        if end > file_len {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{}' [{start}..{end}] exceeds file length {file_len}",
                t.name
            )));
        }
    }

    Ok(ParsedHeader {
        version,
        alignment,
        data_offset,
        kv,
        kv_order,
        tensors,
        tensor_map,
    })
}

/// Zero-copy GGUF v2/v3 reader backed by an OS memory mapping.
#[derive(Debug)]
pub struct GgufFile {
    version: u32,
    alignment: usize,
    data_offset: usize,
    kv: HashMap<String, GgufValue>,
    kv_order: Vec<String>,
    tensors: Vec<TensorInfo>,
    tensor_map: HashMap<String, usize>,
    mmap: MmapFile,
}

impl GgufFile {
    pub fn open(path: &Path) -> SirenResult<Self> {
        let mmap = MmapFile::open(path)?;
        let bytes = mmap.as_slice();
        let mut cursor = Cursor::new(bytes);
        let parsed = parse_header(&mut cursor, bytes.len() as u64)?;
        let data_offset = usize::try_from(parsed.data_offset)
            .map_err(|_| SirenError::bad_file("gguf: data_offset overflow"))?;

        Ok(Self {
            version: parsed.version,
            alignment: parsed.alignment,
            data_offset,
            kv: parsed.kv,
            kv_order: parsed.kv_order,
            tensors: parsed.tensors,
            tensor_map: parsed.tensor_map,
            mmap,
        })
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    #[inline]
    pub fn kv_keys(&self) -> &[String] {
        &self.kv_order
    }

    #[inline]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensor_bytes(&self, name: &str) -> SirenResult<&[u8]> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        let rel = usize::try_from(info.offset)
            .map_err(|_| SirenError::bad_file(format!("gguf: tensor '{name}' offset overflow")))?;
        let start = self
            .data_offset
            .checked_add(rel)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' start overflow")))?;
        let end = start
            .checked_add(info.nbytes)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' end overflow")))?;
        self.mmap
            .as_slice()
            .get(start..end)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' out of bounds")))
    }

    pub fn tensor_f32(&self, name: &str) -> SirenResult<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        let bytes = self.tensor_bytes(name)?;
        let n_elems = info
            .checked_n_elements()
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' size overflow")))?;
        quant::dequantize_tensor_to_f32(info.dtype, bytes, n_elems)
    }

    pub fn tensor_f16(&self, name: &str) -> SirenResult<Vec<u16>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        if info.dtype != GgufType::F16 {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{name}' has dtype {:?}, expected F16",
                info.dtype
            )));
        }
        let n_elems = info
            .checked_n_elements()
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' size overflow")))?;
        let bytes = self.tensor_bytes(name)?;
        let needed = n_elems
            .checked_mul(2)
            .ok_or_else(|| SirenError::bad_file("F16 tensor byte size overflow"))?;
        if bytes.len() < needed {
            return Err(SirenError::bad_file("F16 tensor bytes truncated"));
        }
        let mut out = Vec::with_capacity(n_elems);
        for b in bytes[..needed].as_chunks::<2>().0 {
            out.push(u16::from_le_bytes(*b));
        }
        Ok(out)
    }

    /// Validates that tensor `name` exists, has exact `expected_dims`, and
    /// optionally matches `expected_dtype`.
    pub fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo> {
        check_tensor_info_shape(self.tensor_info(name), name, expected_dims, expected_dtype)
    }

    /// Validates exact tensor dimensions and reads tensor `name` as `Vec<f32>`.
    pub fn read_tensor_f32_checked(
        &self,
        name: &str,
        expected_dims: &[u64],
    ) -> SirenResult<Vec<f32>> {
        self.check_tensor_shape(name, expected_dims, None)?;
        self.tensor_f32(name)
    }

    /// Reads a 1D tensor as `Vec<f32>`, optionally asserting its exact length.
    pub fn read_tensor_1d(&self, name: &str, expected_len: Option<usize>) -> SirenResult<Vec<f32>> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::model_invalid(format!("gguf: missing tensor '{name}'")))?;
        if info.dims.len() != 1 {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' expected 1D, got {}D ({:?})",
                info.dims.len(),
                info.dims
            )));
        }
        let len = usize::try_from(info.dims[0]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' dim overflow"))
        })?;
        if let Some(exp) = expected_len
            && len != exp
        {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' len {len} != expected {exp}"
            )));
        }
        self.tensor_f32(name)
    }

    /// Reads a 2D tensor as `(data, ne0, ne1)`, optionally checking `ne0` and `ne1`.
    pub fn read_tensor_2d(
        &self,
        name: &str,
        expected_ne0: Option<usize>,
        expected_ne1: Option<usize>,
    ) -> SirenResult<(Vec<f32>, usize, usize)> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::model_invalid(format!("gguf: missing tensor '{name}'")))?;
        if info.dims.len() != 2 {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' expected 2D, got {}D ({:?})",
                info.dims.len(),
                info.dims
            )));
        }
        let ne0 = usize::try_from(info.dims[0]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' ne[0] overflow"))
        })?;
        let ne1 = usize::try_from(info.dims[1]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' ne[1] overflow"))
        })?;
        if let Some(exp) = expected_ne0
            && ne0 != exp
        {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' ne[0]={ne0} != expected {exp}"
            )));
        }
        if let Some(exp) = expected_ne1
            && ne1 != exp
        {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' ne[1]={ne1} != expected {exp}"
            )));
        }
        Ok((self.tensor_f32(name)?, ne0, ne1))
    }

    /// Reads a 3D tensor as `(data, ne0, ne1, ne2)`.
    pub fn read_tensor_3d(&self, name: &str) -> SirenResult<(Vec<f32>, usize, usize, usize)> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| SirenError::model_invalid(format!("gguf: missing tensor '{name}'")))?;
        if info.dims.len() != 3 {
            return Err(SirenError::model_invalid(format!(
                "gguf: tensor '{name}' expected 3D, got {}D ({:?})",
                info.dims.len(),
                info.dims
            )));
        }
        let ne0 = usize::try_from(info.dims[0]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' ne[0] overflow"))
        })?;
        let ne1 = usize::try_from(info.dims[1]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' ne[1] overflow"))
        })?;
        let ne2 = usize::try_from(info.dims[2]).map_err(|_| {
            SirenError::model_invalid(format!("gguf: tensor '{name}' ne[2] overflow"))
        })?;
        Ok((self.tensor_f32(name)?, ne0, ne1, ne2))
    }
}

fn check_tensor_info_shape<'a>(
    info: Option<&'a TensorInfo>,
    name: &str,
    expected_dims: &[u64],
    expected_dtype: Option<GgufType>,
) -> SirenResult<&'a TensorInfo> {
    let info =
        info.ok_or_else(|| SirenError::model_invalid(format!("gguf: missing tensor '{name}'")))?;
    if info.dims.as_slice() != expected_dims {
        return Err(SirenError::model_invalid(format!(
            "gguf: tensor '{name}' shape {:?} != expected {:?}",
            info.dims, expected_dims
        )));
    }
    if let Some(dt) = expected_dtype
        && info.dtype != dt
    {
        return Err(SirenError::model_invalid(format!(
            "gguf: tensor '{name}' dtype {:?} != expected {:?}",
            info.dtype, dt
        )));
    }
    Ok(info)
}

impl GgufMeta for GgufFile {
    fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }
}

/// Safe streaming GGUF v2/v3 reader backed by `std::fs::File`.
///
/// Parses only the header and reads one tensor at a time on demand without
/// memory-mapping or buffering the whole file.
pub struct GgufStream {
    file: File,
    file_len: u64,
    version: u32,
    alignment: usize,
    data_offset: u64,
    kv: HashMap<String, GgufValue>,
    kv_order: Vec<String>,
    tensors: Vec<TensorInfo>,
    tensor_map: HashMap<String, usize>,
    scratch: Vec<u8>,
}

impl std::fmt::Debug for GgufStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufStream")
            .field("file_len", &self.file_len)
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .field("n_kv", &self.kv.len())
            .field("n_tensors", &self.tensors.len())
            .field("scratch_cap", &self.scratch.capacity())
            .finish()
    }
}

impl GgufStream {
    pub fn open(path: &Path) -> SirenResult<Self> {
        let file = File::open(path).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                SirenError::file_not_found(format!("{}: {e}", path.display()))
            } else {
                SirenError::bad_file(format!("{}: {e}", path.display()))
            }
        })?;
        let meta = file
            .metadata()
            .map_err(|e| SirenError::bad_file(format!("{}: {e}", path.display())))?;
        if !meta.is_file() {
            return Err(SirenError::bad_file(format!(
                "{}: path is not a regular file",
                path.display()
            )));
        }
        let file_len = meta.len();
        if file_len == 0 {
            return Err(SirenError::bad_file(format!(
                "{}: empty file",
                path.display()
            )));
        }

        let mut reader = StreamReader::new(file, file_len);
        let parsed = parse_header(&mut reader, file_len)?;
        let file = reader.into_file();

        Ok(Self {
            file,
            file_len,
            version: parsed.version,
            alignment: parsed.alignment,
            data_offset: parsed.data_offset,
            kv: parsed.kv,
            kv_order: parsed.kv_order,
            tensors: parsed.tensors,
            tensor_map: parsed.tensor_map,
            scratch: Vec::new(),
        })
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[inline]
    pub fn kv_keys(&self) -> &[String] {
        &self.kv_order
    }

    #[inline]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    #[inline]
    pub fn n_tensors(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_info(name)
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Validates that tensor `name` exists, has exact `expected_dims`, and
    /// optionally matches `expected_dtype`.
    pub fn check_tensor_shape(
        &self,
        name: &str,
        expected_dims: &[u64],
        expected_dtype: Option<GgufType>,
    ) -> SirenResult<&TensorInfo> {
        check_tensor_info_shape(self.tensor_info(name), name, expected_dims, expected_dtype)
    }

    fn tensor_span(&self, name: &str) -> SirenResult<(usize, u64, usize, GgufType, usize)> {
        let &idx = self
            .tensor_map
            .get(name)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: missing tensor '{name}'")))?;
        let info = &self.tensors[idx];
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' start overflow")))?;
        let end = start
            .checked_add(info.nbytes as u64)
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' end overflow")))?;
        if end > self.file_len {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{name}' [{start}..{end}] exceeds file length {}",
                self.file_len
            )));
        }
        let n_elems = info
            .checked_n_elements()
            .ok_or_else(|| SirenError::bad_file(format!("gguf: tensor '{name}' size overflow")))?;
        Ok((idx, start, info.nbytes, info.dtype, n_elems))
    }

    pub fn read_tensor_bytes_into(
        &mut self,
        name: &str,
        out: &mut Vec<u8>,
    ) -> SirenResult<&TensorInfo> {
        let (idx, start, nbytes, _dtype, _n_elems) = self.tensor_span(name)?;
        out.resize(nbytes, 0);
        if nbytes > 0 {
            self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
            })?;
            self.file.read_exact(out).map_err(|e| {
                SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
            })?;
        }
        Ok(&self.tensors[idx])
    }

    fn read_span_into_scratch(&mut self, name: &str, start: u64, nbytes: usize) -> SirenResult<()> {
        self.scratch.resize(nbytes, 0);
        if nbytes > 0 {
            self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
            })?;
            self.file.read_exact(&mut self.scratch).map_err(|e| {
                SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
            })?;
        }
        Ok(())
    }

    pub fn read_tensor_f32(&mut self, name: &str) -> SirenResult<Vec<f32>> {
        let mut out = Vec::new();
        self.read_tensor_f32_into(name, &mut out)?;
        Ok(out)
    }

    pub fn read_tensor_f32_into(&mut self, name: &str, out: &mut Vec<f32>) -> SirenResult<()> {
        let (_idx, start, nbytes, dtype, n_elems) = self.tensor_span(name)?;
        match dtype {
            GgufType::F32 => {
                let needed = n_elems
                    .checked_mul(4)
                    .ok_or_else(|| SirenError::bad_file("F32 tensor byte size overflow"))?;
                if nbytes < needed {
                    return Err(SirenError::bad_file("F32 tensor bytes truncated"));
                }
                out.clear();
                out.reserve(n_elems);
                if n_elems > 0 {
                    self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                        SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
                    })?;
                    let mut chunk = [0u8; 64 * 1024];
                    let mut rem = needed;
                    while rem > 0 {
                        let take = rem.min(chunk.len());
                        self.file.read_exact(&mut chunk[..take]).map_err(|e| {
                            SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
                        })?;
                        for b in chunk[..take].as_chunks::<4>().0 {
                            out.push(f32::from_le_bytes(*b));
                        }
                        rem -= take;
                    }
                }
                Ok(())
            }
            GgufType::F16 => {
                let needed = n_elems
                    .checked_mul(2)
                    .ok_or_else(|| SirenError::bad_file("F16 tensor byte size overflow"))?;
                if nbytes < needed {
                    return Err(SirenError::bad_file("F16 tensor bytes truncated"));
                }
                out.clear();
                out.reserve(n_elems);
                if n_elems > 0 {
                    self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                        SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
                    })?;
                    let mut chunk = [0u8; 64 * 1024];
                    let mut rem = needed;
                    while rem > 0 {
                        let take = rem.min(chunk.len());
                        self.file.read_exact(&mut chunk[..take]).map_err(|e| {
                            SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
                        })?;
                        for b in chunk[..take].as_chunks::<2>().0 {
                            out.push(quant::f16_to_f32(u16::from_le_bytes(*b)));
                        }
                        rem -= take;
                    }
                }
                Ok(())
            }
            GgufType::BF16 => {
                let needed = n_elems
                    .checked_mul(2)
                    .ok_or_else(|| SirenError::bad_file("BF16 tensor byte size overflow"))?;
                if nbytes < needed {
                    return Err(SirenError::bad_file("BF16 tensor bytes truncated"));
                }
                out.clear();
                out.reserve(n_elems);
                if n_elems > 0 {
                    self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                        SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
                    })?;
                    let mut chunk = [0u8; 64 * 1024];
                    let mut rem = needed;
                    while rem > 0 {
                        let take = rem.min(chunk.len());
                        self.file.read_exact(&mut chunk[..take]).map_err(|e| {
                            SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
                        })?;
                        for b in chunk[..take].as_chunks::<2>().0 {
                            out.push(quant::bf16_to_f32(u16::from_le_bytes(*b)));
                        }
                        rem -= take;
                    }
                }
                Ok(())
            }
            GgufType::Q8_0 => {
                if !n_elems.is_multiple_of(quant::Q8_0_BLOCK_ELEMS) {
                    return Err(SirenError::invalid_use(
                        "Q8_0 output len not multiple of 32",
                    ));
                }
                let needed = (n_elems / quant::Q8_0_BLOCK_ELEMS)
                    .checked_mul(quant::Q8_0_BLOCK_BYTES)
                    .ok_or_else(|| SirenError::bad_file("Q8_0 tensor byte size overflow"))?;
                if nbytes < needed {
                    return Err(SirenError::bad_file("Q8_0 buffer too short"));
                }
                self.read_span_into_scratch(name, start, nbytes)?;
                out.resize(n_elems, 0.0);
                quant::dequantize_q8_0(&self.scratch, out)
            }
            GgufType::Q4_0 => {
                if !n_elems.is_multiple_of(quant::Q4_0_BLOCK_ELEMS) {
                    return Err(SirenError::invalid_use(
                        "Q4_0 output len not multiple of 32",
                    ));
                }
                let needed = (n_elems / quant::Q4_0_BLOCK_ELEMS)
                    .checked_mul(quant::Q4_0_BLOCK_BYTES)
                    .ok_or_else(|| SirenError::bad_file("Q4_0 tensor byte size overflow"))?;
                if nbytes < needed {
                    return Err(SirenError::bad_file("Q4_0 buffer too short"));
                }
                self.read_span_into_scratch(name, start, nbytes)?;
                out.resize(n_elems, 0.0);
                quant::dequantize_q4_0(&self.scratch, out)
            }
            other => Err(SirenError::bad_file(format!(
                "unsupported dtype for dequantize_tensor_to_f32: {other:?}"
            ))),
        }
    }

    pub fn read_tensor_f16(&mut self, name: &str) -> SirenResult<Vec<u16>> {
        let (_idx, start, nbytes, dtype, n_elems) = self.tensor_span(name)?;
        if dtype != GgufType::F16 {
            return Err(SirenError::bad_file(format!(
                "gguf: tensor '{name}' has dtype {dtype:?}, expected F16"
            )));
        }
        let needed = n_elems
            .checked_mul(2)
            .ok_or_else(|| SirenError::bad_file("F16 tensor byte size overflow"))?;
        if nbytes < needed {
            return Err(SirenError::bad_file("F16 tensor bytes truncated"));
        }
        let mut out = Vec::with_capacity(n_elems);
        if n_elems > 0 {
            self.file.seek(SeekFrom::Start(start)).map_err(|e| {
                SirenError::bad_file(format!("gguf: seek tensor '{name}' failed: {e}"))
            })?;
            let mut chunk = [0u8; 64 * 1024];
            let mut rem = needed;
            while rem > 0 {
                let take = rem.min(chunk.len());
                self.file.read_exact(&mut chunk[..take]).map_err(|e| {
                    SirenError::bad_file(format!("gguf: read tensor '{name}' failed: {e}"))
                })?;
                for b in chunk[..take].as_chunks::<2>().0 {
                    out.push(u16::from_le_bytes(*b));
                }
                rem -= take;
            }
        }
        Ok(out)
    }

    pub fn shrink_scratch(&mut self) {
        self.scratch = Vec::new();
    }
}

impl GgufMeta for GgufStream {
    fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.kv.get(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SirenStatus;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn write_temp_file(tag: &str, bytes: &[u8]) -> std::path::PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "siren-core-gguf-{}-{}-{tag}.gguf",
            std::process::id(),
            id
        ));
        let mut f = File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        path
    }

    struct TempGuard(std::path::PathBuf);
    impl Drop for TempGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_header(buf: &mut Vec<u8>, key: &str, ty: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&ty.to_le_bytes());
    }

    fn build_synthetic_gguf(version: u32, alignment: Option<u32>) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        let n_kv: u64 = 14 + u64::from(alignment.is_some());
        buf.extend_from_slice(&n_kv.to_le_bytes());

        push_kv_header(&mut buf, "t.u8", 0);
        buf.push(200);
        push_kv_header(&mut buf, "t.i8", 1);
        buf.push((-5i8) as u8);
        push_kv_header(&mut buf, "t.u16", 2);
        buf.extend_from_slice(&50000u16.to_le_bytes());
        push_kv_header(&mut buf, "t.i16", 3);
        buf.extend_from_slice(&(-1234i16).to_le_bytes());
        push_kv_header(&mut buf, "t.u32", 4);
        buf.extend_from_slice(&42u32.to_le_bytes());
        push_kv_header(&mut buf, "t.i32", 5);
        buf.extend_from_slice(&(-99i32).to_le_bytes());
        push_kv_header(&mut buf, "t.f32", 6);
        buf.extend_from_slice(&1.25f32.to_le_bytes());
        push_kv_header(&mut buf, "t.bool", 7);
        buf.push(1);
        push_kv_header(&mut buf, "t.str", 8);
        push_str(&mut buf, "hello gguf");
        // Array of strings
        push_kv_header(&mut buf, "t.arr_str", 9);
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "alpha");
        push_str(&mut buf, "beta");
        // Nested array: [[1, 2], [3]]
        push_kv_header(&mut buf, "t.arr_nested", 9);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3i32.to_le_bytes());
        push_kv_header(&mut buf, "t.u64", 10);
        buf.extend_from_slice(&123_456_789_012u64.to_le_bytes());
        push_kv_header(&mut buf, "t.i64", 11);
        buf.extend_from_slice(&(-987_654_321i64).to_le_bytes());
        push_kv_header(&mut buf, "t.f64", 12);
        buf.extend_from_slice(&std::f64::consts::PI.to_le_bytes());

        if let Some(align) = alignment {
            push_kv_header(&mut buf, "general.alignment", 4);
            buf.extend_from_slice(&align.to_le_bytes());
        }

        // Tensor 0: weights.f32 [4], F32 (16 bytes) at offset 0
        push_str(&mut buf, "weights.f32");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: weights.q8 [32], Q8_0 (34 bytes) at offset 32
        push_str(&mut buf, "weights.q8");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes()); // Q8_0
        buf.extend_from_slice(&32u64.to_le_bytes());

        let align = alignment.unwrap_or(GGUF_DEFAULT_ALIGNMENT as u32) as usize;
        let pad = if align == 0 {
            0
        } else {
            align_up(buf.len(), align).unwrap() - buf.len()
        };
        buf.resize(buf.len() + pad, 0);

        // Data for tensor 0
        for v in [1.0f32, -2.5, 3.75, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.resize(buf.len() + 16, 0); // pad to offset 32

        // Data for tensor 1 (Q8_0 block)
        let src: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.25).collect();
        let mut q8 = [0u8; quant::Q8_0_BLOCK_BYTES];
        quant::quantize_q8_0(&src, &mut q8).unwrap();
        buf.extend_from_slice(&q8);

        buf
    }

    #[test]
    fn synthetic_gguf_v3_and_v2_roundtrip() {
        for (ver, align) in [(3u32, None), (2u32, Some(64u32))] {
            let bytes = build_synthetic_gguf(ver, align);
            let path = write_temp_file(&format!("v{ver}"), &bytes);
            let _g = TempGuard(path.clone());

            let gguf = GgufFile::open(&path).unwrap();
            assert_eq!(gguf.version(), ver);
            assert_eq!(gguf.alignment(), align.unwrap_or(32) as usize);
            assert_eq!(gguf.data_offset() % gguf.alignment(), 0);
            assert_eq!(gguf.kv_keys().len(), 14 + usize::from(align.is_some()));
            assert_eq!(gguf.kv_keys()[0], "t.u8");

            assert!(matches!(gguf.get_kv("t.u8"), Some(GgufValue::U8(200))));
            assert!(matches!(gguf.get_kv("t.i8"), Some(GgufValue::I8(-5))));
            assert!(matches!(gguf.get_kv("t.u16"), Some(GgufValue::U16(50000))));
            assert!(matches!(gguf.get_kv("t.i16"), Some(GgufValue::I16(-1234))));
            assert_eq!(gguf.kv_u32("t.u32").unwrap(), 42);
            assert_eq!(gguf.kv_i32("t.i32").unwrap(), -99);
            assert_eq!(gguf.kv_f32("t.f32").unwrap(), 1.25);
            assert!(gguf.kv_bool("t.bool").unwrap());
            assert_eq!(gguf.kv_str("t.str").unwrap(), "hello gguf");
            assert_eq!(
                gguf.kv_str_array("t.arr_str").unwrap(),
                &["alpha".to_string(), "beta".to_string()]
            );
            match gguf.get_kv("t.arr_nested").unwrap() {
                GgufValue::Array(GgufArray::Nested(items)) => {
                    assert_eq!(items.len(), 2);
                    assert!(matches!(
                        &items[0],
                        GgufValue::Array(GgufArray::I32(v)) if v == &[1, 2]
                    ));
                    assert!(matches!(
                        &items[1],
                        GgufValue::Array(GgufArray::I32(v)) if v == &[3]
                    ));
                }
                other => panic!("expected nested array, got {other:?}"),
            }
            assert!(matches!(
                gguf.get_kv("t.u64"),
                Some(GgufValue::U64(123_456_789_012))
            ));
            assert!(matches!(
                gguf.get_kv("t.i64"),
                Some(GgufValue::I64(-987_654_321))
            ));
            assert!((gguf.kv_f64("t.f64").unwrap() - std::f64::consts::PI).abs() < 1e-12);

            assert_eq!(gguf.tensors().len(), 2);
            assert_eq!(gguf.tensor_info("weights.f32").unwrap().nbytes, 16);
            assert_eq!(gguf.tensor_bytes("weights.f32").unwrap().len(), 16);
            assert_eq!(
                gguf.tensor_f32("weights.f32").unwrap(),
                vec![1.0, -2.5, 3.75, 0.0]
            );

            let q8 = gguf.tensor_f32("weights.q8").unwrap();
            assert_eq!(q8.len(), 32);
            for (i, &val) in q8.iter().enumerate() {
                let expected = (i as f32 - 16.0) * 0.25;
                assert!(
                    (val - expected).abs() < 0.05,
                    "i={i} val={val} expected={expected}"
                );
            }
        }
    }

    #[test]
    fn missing_and_malformed_files_return_clean_errors() {
        let missing = Path::new("/tmp/siren-definitely-does-not-exist-987654321.gguf");
        let err = GgufFile::open(missing).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("file not found"));

        // Bad magic
        let p_magic = write_temp_file(
            "magic",
            b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        );
        let _g1 = TempGuard(p_magic.clone());
        assert_eq!(
            GgufFile::open(&p_magic).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Bad version
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&GGUF_MAGIC);
        bad_ver.extend_from_slice(&99u32.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        bad_ver.extend_from_slice(&0u64.to_le_bytes());
        let p_ver = write_temp_file("ver", &bad_ver);
        let _g2 = TempGuard(p_ver.clone());
        assert_eq!(
            GgufFile::open(&p_ver).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Huge n_kv header
        let mut huge_kv = Vec::new();
        huge_kv.extend_from_slice(&GGUF_MAGIC);
        huge_kv.extend_from_slice(&3u32.to_le_bytes());
        huge_kv.extend_from_slice(&0u64.to_le_bytes());
        huge_kv.extend_from_slice(&u64::MAX.to_le_bytes());
        let p_kv = write_temp_file("hugekv", &huge_kv);
        let _g3 = TempGuard(p_kv.clone());
        assert_eq!(
            GgufFile::open(&p_kv).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Huge n_tensors header
        let mut huge_t = Vec::new();
        huge_t.extend_from_slice(&GGUF_MAGIC);
        huge_t.extend_from_slice(&3u32.to_le_bytes());
        huge_t.extend_from_slice(&u64::MAX.to_le_bytes());
        huge_t.extend_from_slice(&0u64.to_le_bytes());
        let p_t = write_temp_file("huget", &huge_t);
        let _g4 = TempGuard(p_t.clone());
        assert_eq!(
            GgufFile::open(&p_t).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Truncated tensor payload
        let mut trunc = build_synthetic_gguf(3, None);
        trunc.pop();
        let p_trunc = write_temp_file("trunc", &trunc);
        let _g5 = TempGuard(p_trunc.clone());
        assert_eq!(
            GgufFile::open(&p_trunc).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Non-power-of-two alignment
        let bad_align = build_synthetic_gguf(3, Some(48));
        let p_align = write_temp_file("align", &bad_align);
        let _g6 = TempGuard(p_align.clone());
        assert_eq!(
            GgufFile::open(&p_align).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Zero alignment
        let zero_align = build_synthetic_gguf(3, Some(0));
        let p_zalign = write_temp_file("zalign", &zero_align);
        let _g7 = TempGuard(p_zalign.clone());
        assert_eq!(
            GgufFile::open(&p_zalign).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Overflowing tensor offset
        let mut ovf = Vec::new();
        ovf.extend_from_slice(&GGUF_MAGIC);
        ovf.extend_from_slice(&3u32.to_le_bytes());
        ovf.extend_from_slice(&1u64.to_le_bytes());
        ovf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut ovf, "t");
        ovf.extend_from_slice(&1u32.to_le_bytes());
        ovf.extend_from_slice(&4u64.to_le_bytes());
        ovf.extend_from_slice(&0u32.to_le_bytes());
        ovf.extend_from_slice(&u64::MAX.to_le_bytes());
        let p_ovf = write_temp_file("ovfoff", &ovf);
        let _g8 = TempGuard(p_ovf.clone());
        assert_eq!(
            GgufFile::open(&p_ovf).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Duplicate tensor name
        let mut dup = Vec::new();
        dup.extend_from_slice(&GGUF_MAGIC);
        dup.extend_from_slice(&3u32.to_le_bytes());
        dup.extend_from_slice(&2u64.to_le_bytes());
        dup.extend_from_slice(&0u64.to_le_bytes());
        for _ in 0..2 {
            push_str(&mut dup, "same");
            dup.extend_from_slice(&1u32.to_le_bytes());
            dup.extend_from_slice(&1u64.to_le_bytes());
            dup.extend_from_slice(&0u32.to_le_bytes());
            dup.extend_from_slice(&0u64.to_le_bytes());
        }
        dup.resize(dup.len() + 64, 0);
        let p_dup = write_temp_file("dup", &dup);
        let _g9 = TempGuard(p_dup.clone());
        assert_eq!(
            GgufFile::open(&p_dup).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn gguf_bf16_tensor_reads_and_rejects_truncation_or_overflow() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut buf, "w.bf16");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&30u32.to_le_bytes()); // GgufType::BF16
        buf.extend_from_slice(&0u64.to_le_bytes());
        let data_off = align_up(buf.len(), GGUF_DEFAULT_ALIGNMENT).unwrap();
        buf.resize(data_off, 0);
        for bits in [0x3F80u16, 0xBF80, 0x4000, 0xC040] {
            buf.extend_from_slice(&bits.to_le_bytes());
        }

        let p_ok = write_temp_file("bf16_ok", &buf);
        let _g_ok = TempGuard(p_ok.clone());
        let f = GgufFile::open(&p_ok).expect("valid bf16 gguf");
        let info = f.tensor_info("w.bf16").expect("tensor info");
        assert_eq!(info.dtype, GgufType::BF16);
        assert_eq!(info.nbytes, 8);
        assert_eq!(f.tensor_f32("w.bf16").unwrap(), vec![1.0, -1.0, 2.0, -3.0]);

        // Truncated by 1 byte -> Load error.
        let mut trunc = buf.clone();
        trunc.pop();
        let p_trunc = write_temp_file("bf16_trunc", &trunc);
        let _g_trunc = TempGuard(p_trunc.clone());
        assert_eq!(
            GgufFile::open(&p_trunc).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Overflowing dims for BF16 -> Load error.
        let mut ovf = Vec::new();
        ovf.extend_from_slice(&GGUF_MAGIC);
        ovf.extend_from_slice(&3u32.to_le_bytes());
        ovf.extend_from_slice(&1u64.to_le_bytes());
        ovf.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut ovf, "w.ovf");
        ovf.extend_from_slice(&2u32.to_le_bytes());
        ovf.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        ovf.extend_from_slice(&4u64.to_le_bytes());
        ovf.extend_from_slice(&30u32.to_le_bytes()); // GgufType::BF16
        ovf.extend_from_slice(&0u64.to_le_bytes());
        let p_ovf = write_temp_file("bf16_ovf", &ovf);
        let _g_ovf = TempGuard(p_ovf.clone());
        assert_eq!(
            GgufFile::open(&p_ovf).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            GgufStream::open(&p_ovf).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn gguf_stream_matches_mmap_across_dtypes_and_rejects_bad_files() {
        // Synthetic v3 + v2 roundtrip equivalence.
        for (ver, align) in [(3u32, None), (2u32, Some(64u32))] {
            let bytes = build_synthetic_gguf(ver, align);
            let path = write_temp_file(&format!("stream_v{ver}"), &bytes);
            let _g = TempGuard(path.clone());

            let mapped = GgufFile::open(&path).unwrap();
            let mut stream = GgufStream::open(&path).unwrap();
            assert_eq!(stream.version(), mapped.version());
            assert_eq!(stream.alignment(), mapped.alignment());
            assert_eq!(stream.data_offset(), mapped.data_offset() as u64);
            assert_eq!(stream.file_len(), mapped.file_len() as u64);
            assert_eq!(stream.kv_keys(), mapped.kv_keys());
            assert_eq!(stream.n_tensors(), mapped.tensors().len());
            assert_eq!(
                stream.kv_u32("t.u32").unwrap(),
                mapped.kv_u32("t.u32").unwrap()
            );
            assert_eq!(
                stream.kv_f32("t.f32").unwrap(),
                mapped.kv_f32("t.f32").unwrap()
            );
            assert_eq!(
                stream.kv_str("t.str").unwrap(),
                mapped.kv_str("t.str").unwrap()
            );
            assert_eq!(
                stream.kv_str_array("t.arr_str").unwrap(),
                mapped.kv_str_array("t.arr_str").unwrap()
            );

            for t in mapped.tensors() {
                let st = stream.tensor(&t.name).expect("stream tensor info");
                assert_eq!(st.name, t.name);
                assert_eq!(st.dims, t.dims);
                assert_eq!(st.dtype, t.dtype);
                assert_eq!(st.offset, t.offset);
                assert_eq!(st.nbytes, t.nbytes);

                let mut raw = Vec::new();
                let info = stream.read_tensor_bytes_into(&t.name, &mut raw).unwrap();
                assert_eq!(info.nbytes, t.nbytes);
                assert_eq!(raw.as_slice(), mapped.tensor_bytes(&t.name).unwrap());

                let expected = mapped.tensor_f32(&t.name).unwrap();
                let got = stream.read_tensor_f32(&t.name).unwrap();
                assert_eq!(got.len(), expected.len());
                for (a, b) in got.iter().zip(expected.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }

                let mut reused = vec![123.0f32; 4];
                stream.read_tensor_f32_into(&t.name, &mut reused).unwrap();
                assert_eq!(reused.len(), expected.len());
                for (a, b) in reused.iter().zip(expected.iter()) {
                    assert_eq!(a.to_bits(), b.to_bits());
                }
            }

            // Calling read_tensor_f16 on F32 must fail cleanly.
            assert_eq!(
                stream.read_tensor_f16("weights.f32").unwrap_err().status,
                SirenStatus::ModelInvalid
            );
            stream.shrink_scratch();
        }

        // F16 + BF16 + Q4_0 equivalence (including raw u16 read for F16).
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 0: w.f16 [6] (12B) at offset 0
        push_str(&mut buf, "w.f16");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // F16
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: w.bf16 [4] (8B) at offset 32
        push_str(&mut buf, "w.bf16");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&30u32.to_le_bytes()); // BF16
        buf.extend_from_slice(&32u64.to_le_bytes());

        // Tensor 2: w.q4 [32] (18B) at offset 64
        push_str(&mut buf, "w.q4");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes()); // Q4_0
        buf.extend_from_slice(&64u64.to_le_bytes());

        let data_off = align_up(buf.len(), GGUF_DEFAULT_ALIGNMENT).unwrap();
        buf.resize(data_off, 0);
        let f16_bits: [u16; 6] = [0x0000, 0x3C00, 0xBC00, 0x3800, 0x4200, 0x0001];
        for h in f16_bits {
            buf.extend_from_slice(&h.to_le_bytes());
        }
        buf.resize(data_off + 32, 0);
        for b in [0x3F80u16, 0xBF80, 0x4000, 0xC040] {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        buf.resize(data_off + 64, 0);
        let scale = quant::f32_to_f16(0.5).to_le_bytes();
        buf.extend_from_slice(&scale);
        buf.extend_from_slice(&[0x69u8; 16]);

        let p_dt = write_temp_file("stream_dtypes", &buf);
        let _g_dt = TempGuard(p_dt.clone());
        let mapped = GgufFile::open(&p_dt).unwrap();
        let mut stream = GgufStream::open(&p_dt).unwrap();
        assert_eq!(stream.read_tensor_f16("w.f16").unwrap(), f16_bits.to_vec());
        for name in ["w.f16", "w.bf16", "w.q4"] {
            let a = mapped.tensor_f32(name).unwrap();
            let b = stream.read_tensor_f32(name).unwrap();
            assert_eq!(
                a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                b.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        assert!(stream.read_tensor_f16("w.bf16").is_err());

        // Missing file & malformed files must fail identically with GgufStream.
        let missing = Path::new("/tmp/siren-definitely-does-not-exist-987654321.gguf");
        assert!(
            GgufStream::open(missing)
                .unwrap_err()
                .message
                .contains("file not found")
        );

        let empty = write_temp_file("stream_empty", &[]);
        let _g_e = TempGuard(empty.clone());
        assert_eq!(
            GgufStream::open(&empty).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let bad_magic = write_temp_file(
            "stream_magic",
            b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        );
        let _g_m = TempGuard(bad_magic.clone());
        assert_eq!(
            GgufStream::open(&bad_magic).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let mut trunc = buf.clone();
        trunc.pop();
        let p_trunc = write_temp_file("stream_trunc", &trunc);
        let _g_t = TempGuard(p_trunc.clone());
        assert_eq!(
            GgufStream::open(&p_trunc).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let bad_align = build_synthetic_gguf(3, Some(48));
        let p_align = write_temp_file("stream_align", &bad_align);
        let _g_a = TempGuard(p_align.clone());
        assert_eq!(
            GgufStream::open(&p_align).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let mut ovf_off = Vec::new();
        ovf_off.extend_from_slice(&GGUF_MAGIC);
        ovf_off.extend_from_slice(&3u32.to_le_bytes());
        ovf_off.extend_from_slice(&1u64.to_le_bytes());
        ovf_off.extend_from_slice(&0u64.to_le_bytes());
        push_str(&mut ovf_off, "t");
        ovf_off.extend_from_slice(&1u32.to_le_bytes());
        ovf_off.extend_from_slice(&4u64.to_le_bytes());
        ovf_off.extend_from_slice(&0u32.to_le_bytes());
        ovf_off.extend_from_slice(&u64::MAX.to_le_bytes());
        let p_ovf_off = write_temp_file("stream_ovf_off", &ovf_off);
        let _g_oo = TempGuard(p_ovf_off.clone());
        assert_eq!(
            GgufStream::open(&p_ovf_off).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Duplicate tensor name
        let mut dup = Vec::new();
        dup.extend_from_slice(&GGUF_MAGIC);
        dup.extend_from_slice(&3u32.to_le_bytes());
        dup.extend_from_slice(&2u64.to_le_bytes());
        dup.extend_from_slice(&0u64.to_le_bytes());
        for _ in 0..2 {
            push_str(&mut dup, "same");
            dup.extend_from_slice(&1u32.to_le_bytes());
            dup.extend_from_slice(&1u64.to_le_bytes());
            dup.extend_from_slice(&0u32.to_le_bytes());
            dup.extend_from_slice(&0u64.to_le_bytes());
        }
        dup.resize(dup.len() + 64, 0);
        let p_dup = write_temp_file("stream_dup", &dup);
        let _g_d = TempGuard(p_dup.clone());
        assert_eq!(
            GgufStream::open(&p_dup).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn gguf_checked_tensor_readers_validate_rank_dims_and_dtype() {
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv

        // t1: 1D [4] F32 at offset 0 (16 bytes)
        push_str(&mut buf, "t1");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // t2: 2D [2, 3] F32 at offset 32 (24 bytes)
        push_str(&mut buf, "t2");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes());

        // t3: 3D [2, 2, 1] F32 at offset 64 (16 bytes)
        push_str(&mut buf, "t3");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&64u64.to_le_bytes());

        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        let data_start = buf.len();
        buf.resize(data_start + 96, 0);
        for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            buf[data_start + i * 4..data_start + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [10.0f32, 11.0, 12.0, 13.0, 14.0, 15.0].iter().enumerate() {
            buf[data_start + 32 + i * 4..data_start + 32 + (i + 1) * 4]
                .copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in [5.0f32, 6.0, 7.0, 8.0].iter().enumerate() {
            buf[data_start + 64 + i * 4..data_start + 64 + (i + 1) * 4]
                .copy_from_slice(&v.to_le_bytes());
        }

        let p = write_temp_file("checked_readers", &buf);
        let _g = TempGuard(p.clone());
        let f = GgufFile::open(&p).expect("open gguf");

        assert!(
            f.check_tensor_shape("t1", &[4], Some(GgufType::F32))
                .is_ok()
        );
        assert_eq!(
            f.check_tensor_shape("t1", &[4], Some(GgufType::F16))
                .unwrap_err()
                .status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            f.read_tensor_f32_checked("t1", &[4]).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            f.read_tensor_1d("t1", Some(4)).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            f.read_tensor_1d("t1", Some(5)).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            f.read_tensor_1d("t2", None).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let (d2, ne0, ne1) = f.read_tensor_2d("t2", Some(2), Some(3)).unwrap();
        assert_eq!((ne0, ne1), (2, 3));
        assert_eq!(d2, vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        assert_eq!(
            f.read_tensor_2d("t2", Some(9), None).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let (d3, a, b, c) = f.read_tensor_3d("t3").unwrap();
        assert_eq!((a, b, c), (2, 2, 1));
        assert_eq!(d3, vec![5.0, 6.0, 7.0, 8.0]);
        assert_eq!(
            f.read_tensor_3d("t2").unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        let s = GgufStream::open(&p).expect("open gguf stream");
        assert!(
            s.check_tensor_shape("t1", &[4], Some(GgufType::F32))
                .is_ok()
        );
        assert_eq!(
            s.check_tensor_shape("t1", &[5], None).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            f.tensor_f16("t1").unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }
}
