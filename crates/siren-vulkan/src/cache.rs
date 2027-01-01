// SPDX-License-Identifier: MIT

//! Integrity-verified disk-backed Vulkan pipeline cache format.
//!
//! Header layout (little-endian, 112 bytes):
//! - `magic`: `b"SIRNVKPC"` (8 B)
//! - `version`: `u32` (4 B, currently `1`)
//! - `vendor_id`: `u32` (4 B)
//! - `device_id`: `u32` (4 B)
//! - `driver_version`: `u32` (4 B)
//! - `pipeline_cache_uuid`: `[u8; 16]` (16 B)
//! - `shader_hash`: `[u8; 32]` (32 B)
//! - `payload_len`: `u64` (8 B)
//! - `payload_sha256`: `[u8; 32]` (32 B)
//!
//! Followed by raw Vulkan pipeline cache bytes (`payload_len` bytes).

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use siren_core::sha256::{Sha256, sha256_bytes};
use siren_core::{SirenError, SirenResult};

pub const CACHE_MAGIC: &[u8; 8] = b"SIRNVKPC";
pub const CACHE_VERSION: u32 = 1;
pub const CACHE_HEADER_LEN: usize = 8 + 4 + 4 + 4 + 4 + 16 + 32 + 8 + 32;
pub const CACHE_FILE_NAME: &str = "siren_vk_cache.bin";
pub const MAX_CACHE_FILE_BYTES: usize = 64 * 1024 * 1024;

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result of attempting to load a disk-backed pipeline cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheLoadOutcome {
    Disabled,
    CreatedFresh,
    Loaded,
    RebuiltCorrupt,
    RebuiltMismatch,
}

/// Device and shader identity stored in the pipeline cache header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheIdentity {
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub pipeline_cache_uuid: [u8; 16],
    pub shader_hash: [u8; 32],
}

/// Computes a deterministic SHA-256 digest over a sequence of SPIR-V shader blobs.
pub fn compute_shader_hash(spvs: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(&(spvs.len() as u64).to_le_bytes());
    for spv in spvs {
        hasher.update(&(spv.len() as u64).to_le_bytes());
        hasher.update(spv);
    }
    hasher.finalize()
}

/// Serializes a cache header and raw Vulkan pipeline cache payload.
pub fn encode_cache_blob(identity: &CacheIdentity, payload: &[u8]) -> Vec<u8> {
    let digest = sha256_bytes(payload);
    let mut out = Vec::with_capacity(CACHE_HEADER_LEN + payload.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&CACHE_VERSION.to_le_bytes());
    out.extend_from_slice(&identity.vendor_id.to_le_bytes());
    out.extend_from_slice(&identity.device_id.to_le_bytes());
    out.extend_from_slice(&identity.driver_version.to_le_bytes());
    out.extend_from_slice(&identity.pipeline_cache_uuid);
    out.extend_from_slice(&identity.shader_hash);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    out
}

/// Validates a serialized cache blob and returns its raw Vulkan payload slice.
pub fn decode_and_verify_cache_blob<'a>(
    bytes: &'a [u8],
    expected: &CacheIdentity,
) -> Result<&'a [u8], CacheLoadOutcome> {
    if bytes.len() < CACHE_HEADER_LEN || bytes.len() > MAX_CACHE_FILE_BYTES {
        return Err(CacheLoadOutcome::RebuiltCorrupt);
    }

    if &bytes[0..8] != CACHE_MAGIC {
        return Err(CacheLoadOutcome::RebuiltCorrupt);
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != CACHE_VERSION {
        return Err(CacheLoadOutcome::RebuiltMismatch);
    }

    let vendor_id = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    let device_id = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let driver_version = u32::from_le_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&bytes[24..40]);
    let mut shader_hash = [0u8; 32];
    shader_hash.copy_from_slice(&bytes[40..72]);

    let payload_len = u64::from_le_bytes([
        bytes[72], bytes[73], bytes[74], bytes[75], bytes[76], bytes[77], bytes[78], bytes[79],
    ]);
    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&bytes[80..112]);

    let payload = &bytes[CACHE_HEADER_LEN..];
    if payload_len != payload.len() as u64 {
        return Err(CacheLoadOutcome::RebuiltCorrupt);
    }

    if vendor_id != expected.vendor_id
        || device_id != expected.device_id
        || driver_version != expected.driver_version
        || uuid != expected.pipeline_cache_uuid
        || shader_hash != expected.shader_hash
    {
        return Err(CacheLoadOutcome::RebuiltMismatch);
    }

    if sha256_bytes(payload) != expected_sha {
        return Err(CacheLoadOutcome::RebuiltCorrupt);
    }

    Ok(payload)
}

/// Reads and verifies `<dir>/siren_vk_cache.bin`, bounding reads to [`MAX_CACHE_FILE_BYTES`].
pub fn load_cache_file(dir: &Path, expected: &CacheIdentity) -> (Vec<u8>, CacheLoadOutcome) {
    let path = dir.join(CACHE_FILE_NAME);
    let file = match File::open(&path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return (Vec::new(), CacheLoadOutcome::CreatedFresh);
        }
        Err(_) => {
            return (Vec::new(), CacheLoadOutcome::RebuiltCorrupt);
        }
    };

    if let Ok(meta) = file.metadata()
        && meta.len() > MAX_CACHE_FILE_BYTES as u64
    {
        return (Vec::new(), CacheLoadOutcome::RebuiltCorrupt);
    }

    let mut bytes = Vec::new();
    let limit = (MAX_CACHE_FILE_BYTES as u64) + 1;
    if file.take(limit).read_to_end(&mut bytes).is_err() {
        return (Vec::new(), CacheLoadOutcome::RebuiltCorrupt);
    }
    if bytes.len() > MAX_CACHE_FILE_BYTES {
        return (Vec::new(), CacheLoadOutcome::RebuiltCorrupt);
    }

    match decode_and_verify_cache_blob(&bytes, expected) {
        Ok(payload) => (payload.to_vec(), CacheLoadOutcome::Loaded),
        Err(outcome) => (Vec::new(), outcome),
    }
}

/// Atomically writes `<dir>/siren_vk_cache.bin` via temp file + rename.
pub fn save_cache_file(dir: &Path, identity: &CacheIdentity, payload: &[u8]) -> SirenResult<()> {
    let total_len = CACHE_HEADER_LEN.saturating_add(payload.len());
    if total_len > MAX_CACHE_FILE_BYTES {
        return Err(SirenError::hardware_failed(format!(
            "vulkan: pipeline cache size {total_len} exceeds limit {MAX_CACHE_FILE_BYTES}"
        )));
    }
    fs::create_dir_all(dir).map_err(|e| {
        SirenError::hardware_failed(format!("vulkan: create cache dir failed: {e}"))
    })?;

    let blob = encode_cache_blob(identity, payload);
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path = dir.join(format!(
        ".{CACHE_FILE_NAME}.{}.{id}.tmp",
        std::process::id()
    ));
    let final_path = dir.join(CACHE_FILE_NAME);

    let write_res = (|| -> io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&blob)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(SirenError::hardware_failed(format!(
            "vulkan: write pipeline cache temp file failed: {e}"
        )));
    }

    if let Err(e) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(SirenError::hardware_failed(format!(
            "vulkan: rename pipeline cache failed: {e}"
        )));
    }

    Ok(())
}
