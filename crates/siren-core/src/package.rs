// SPDX-License-Identifier: MIT

//! Model package manifest (`siren.json`) loading, containment checks, and SHA-256 verification.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use crate::error::{SirenError, SirenResult};
use crate::json::{DEFAULT_MAX_BYTES, JsonValue, parse_json_bytes};
use crate::sha256::sha256_file_hex;

const MAX_SYMLINK_HOPS: usize = 40;
const MANIFEST_NAME: &str = "siren.json";

/// Metadata for a single file declared in `siren.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageFile {
    pub path: String,
    pub resolved_path: PathBuf,
    pub size: u64,
    pub sha256: String,
}

/// Metadata for a single voice declared in `siren.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageVoice {
    pub id: String,
    pub name: String,
    pub language: String,
    pub file_role: Option<String>,
}

/// Validated model package loaded from a directory containing `siren.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Package {
    pub dir: PathBuf,
    pub format: u32,
    pub id: String,
    pub family: String,
    pub name: String,
    pub license: String,
    pub languages: Vec<String>,
    pub default_voice: String,
    pub files: BTreeMap<String, PackageFile>,
    pub optional_missing_files: BTreeSet<String>,
    pub voices: Vec<PackageVoice>,
}

impl Package {
    /// Looks up a declared file entry by its role key.
    pub fn find_file(&self, role: &str) -> Option<&PackageFile> {
        self.files.get(role)
    }

    /// Looks up a declared voice entry by its voice ID.
    pub fn find_voice(&self, voice_id: &str) -> Option<&PackageVoice> {
        self.voices.iter().find(|v| v.id == voice_id)
    }

    /// Returns the total declared byte size across all files in this package.
    pub fn total_file_bytes(&self) -> u64 {
        self.files
            .values()
            .fold(0u64, |acc, f| acc.saturating_add(f.size))
    }

    /// Returns `true` if `role` is declared with `"optional": true` in `siren.json`
    /// and is absent from [`Self::files`].
    pub fn is_optional_file_missing(&self, role: &str) -> bool {
        !role.is_empty()
            && !self.files.contains_key(role)
            && self.optional_missing_files.contains(role)
    }

    /// Returns `true` if `voice_id` exists and either has no file role or its file is loaded.
    pub fn voice_file_available(&self, voice_id: &str) -> bool {
        match self.find_voice(voice_id) {
            None => false,
            Some(voice) => match voice.file_role.as_deref() {
                None => true,
                Some(role) => self.files.contains_key(role),
            },
        }
    }

    /// Resolves the optional file entry associated with `voice_id`.
    ///
    /// Returns `Err(InvalidUse)` if `voice_id` is not declared in `siren.json` or if
    /// its optional file role is not installed, `Ok(None)` if the voice has no
    /// associated file role, `Ok(Some(file))` when present, or `Err(ModelInvalid)` if
    /// a required file role is missing.
    pub fn voice_file(&self, voice_id: &str) -> SirenResult<Option<&PackageFile>> {
        let voice = self
            .find_voice(voice_id)
            .ok_or_else(|| SirenError::invalid_use(format!("unknown voice: {voice_id}")))?;
        match voice.file_role.as_deref() {
            None => Ok(None),
            Some(role) => match self.find_file(role) {
                Some(file) => Ok(Some(file)),
                None if self.is_optional_file_missing(role) => Err(SirenError::invalid_use(
                    format!("voice '{voice_id}' files are not installed"),
                )),
                None => Err(SirenError::model_invalid(format!(
                    "voice '{voice_id}' references missing file role: {role}"
                ))),
            },
        }
    }
}

enum PathStep {
    Parent,
    Normal(OsString),
}

enum ResolveError {
    Missing,
    Escape,
    Loop,
    NotRegularFile,
    Io(String),
}

fn is_symlink_loop(err: &io::Error) -> bool {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        err.raw_os_error() == Some(40)
    }
    #[cfg(any(target_os = "macos", target_os = "ios", target_os = "freebsd"))]
    {
        err.raw_os_error() == Some(62)
    }
    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd"
    )))]
    {
        let _ = err;
        false
    }
}

fn is_strictly_inside(root: &Path, candidate: &Path) -> bool {
    candidate.starts_with(root) && candidate != root
}

fn normalize_sha256(input: &str) -> Option<String> {
    if input.len() != 64 {
        return None;
    }
    if !input.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(input.to_ascii_lowercase())
}

fn validate_relative_path(rel: &str) -> Result<Vec<PathStep>, &'static str> {
    if rel.is_empty() {
        return Err("path is empty");
    }
    if rel.contains('\0') {
        return Err("path contains NUL byte");
    }
    if rel.contains('\\') {
        return Err("path contains backslash");
    }
    if rel.starts_with('/') {
        return Err("absolute path is not allowed");
    }
    let bytes = rel.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err("absolute drive path is not allowed");
    }

    let mut steps = Vec::new();
    for segment in rel.split('/') {
        if segment.is_empty() {
            return Err("path contains empty segment");
        }
        if segment == ".." {
            return Err("path traversal ('..') is not allowed");
        }
        if segment == "." {
            return Err("dot path segment ('.') is not allowed");
        }
        steps.push(PathStep::Normal(OsString::from(segment)));
    }

    if steps.is_empty() {
        return Err("path is empty");
    }
    Ok(steps)
}

fn push_front_path_steps(queue: &mut VecDeque<PathStep>, path: &Path) {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => parts.push(PathStep::Parent),
            Component::Normal(s) => parts.push(PathStep::Normal(s.to_os_string())),
            Component::RootDir | Component::Prefix(_) => {}
        }
    }
    for step in parts.into_iter().rev() {
        queue.push_front(step);
    }
}

fn resolve_contained_file(
    canonical_root: &Path,
    initial_steps: Vec<PathStep>,
) -> Result<PathBuf, ResolveError> {
    let mut queue: VecDeque<PathStep> = initial_steps.into();
    let mut current = canonical_root.to_path_buf();
    let mut hops = 0usize;

    while let Some(step) = queue.pop_front() {
        match step {
            PathStep::Parent => {
                if !is_strictly_inside(canonical_root, &current) {
                    return Err(ResolveError::Escape);
                }
                let Some(parent) = current.parent() else {
                    return Err(ResolveError::Escape);
                };
                current = parent.to_path_buf();
                if !current.starts_with(canonical_root) {
                    return Err(ResolveError::Escape);
                }
            }
            PathStep::Normal(name) => {
                let next = current.join(&name);
                let lstat = match fs::symlink_metadata(&next) {
                    Ok(meta) => meta,
                    Err(e)
                        if matches!(
                            e.kind(),
                            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                        ) =>
                    {
                        return Err(ResolveError::Missing);
                    }
                    Err(e) => return Err(ResolveError::Io(e.to_string())),
                };

                if lstat.file_type().is_symlink() {
                    hops += 1;
                    if hops > MAX_SYMLINK_HOPS {
                        return Err(ResolveError::Loop);
                    }
                    let target =
                        fs::read_link(&next).map_err(|e| ResolveError::Io(e.to_string()))?;
                    if target.is_absolute() {
                        if let Ok(rel) = target.strip_prefix(canonical_root) {
                            // Keep stepping from canonical_root so nested symlinks and '..'
                            // are checked with the same hop limit and containment guard.
                            push_front_path_steps(&mut queue, rel);
                            current = canonical_root.to_path_buf();
                        } else {
                            let canonical_target = match fs::canonicalize(&target) {
                                Ok(p) => p,
                                Err(e) if is_symlink_loop(&e) => {
                                    return Err(ResolveError::Loop);
                                }
                                Err(_) => return Err(ResolveError::Escape),
                            };
                            if !is_strictly_inside(canonical_root, &canonical_target) {
                                return Err(ResolveError::Escape);
                            }
                            let Ok(rel) = canonical_target.strip_prefix(canonical_root) else {
                                return Err(ResolveError::Escape);
                            };
                            push_front_path_steps(&mut queue, rel);
                            current = canonical_root.to_path_buf();
                        }
                    } else {
                        push_front_path_steps(&mut queue, &target);
                    }
                } else {
                    current = next;
                }
            }
        }
    }

    if !is_strictly_inside(canonical_root, &current) {
        return Err(ResolveError::Escape);
    }

    let canonical_file = match fs::canonicalize(&current) {
        Ok(p) => p,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(ResolveError::Missing),
        Err(e) if is_symlink_loop(&e) => return Err(ResolveError::Loop),
        Err(e) => return Err(ResolveError::Io(e.to_string())),
    };

    if !is_strictly_inside(canonical_root, &canonical_file) {
        return Err(ResolveError::Escape);
    }

    let meta = fs::metadata(&canonical_file).map_err(|e| ResolveError::Io(e.to_string()))?;
    if !meta.is_file() {
        return Err(ResolveError::NotRegularFile);
    }

    Ok(canonical_file)
}

/// Reads a regular file up to `max_bytes`, rejecting non-regular files and
/// files that exceed `max_bytes` either before or during reading.
pub fn read_file_bounded(path: &Path, max_bytes: usize, label: &str) -> SirenResult<Vec<u8>> {
    let file = File::open(path)
        .map_err(|e| SirenError::model_invalid(format!("cannot open {label}: {e}")))?;
    let meta = file
        .metadata()
        .map_err(|e| SirenError::model_invalid(format!("cannot stat {label}: {e}")))?;
    if !meta.is_file() {
        return Err(SirenError::model_invalid(format!(
            "{label} is not a regular file"
        )));
    }
    let len = meta.len();
    if len > max_bytes as u64 {
        return Err(SirenError::model_invalid(format!(
            "{label} size {len} exceeds max {max_bytes} bytes"
        )));
    }
    let mut buf = Vec::with_capacity(len as usize);
    let limit = (max_bytes as u64).saturating_add(1);
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| SirenError::model_invalid(format!("failed to read {label}: {e}")))?;
    if buf.len() > max_bytes {
        return Err(SirenError::model_invalid(format!(
            "{label} grew past max {max_bytes} bytes while reading"
        )));
    }
    Ok(buf)
}

fn read_manifest_bytes(path: &Path) -> SirenResult<Vec<u8>> {
    read_file_bounded(path, DEFAULT_MAX_BYTES, MANIFEST_NAME)
}

fn read_required_string(obj: &BTreeMap<String, JsonValue>, key: &str) -> SirenResult<String> {
    let val = obj
        .get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| SirenError::model_invalid(format!("missing or invalid '{key}'")))?;
    if val.is_empty() {
        return Err(SirenError::model_invalid(format!("empty '{key}'")));
    }
    Ok(val.to_string())
}

fn map_resolve_error(role: &str, path: &str, err: ResolveError) -> SirenError {
    match err {
        ResolveError::Missing => {
            SirenError::model_invalid(format!("missing file for {role}: {path}"))
        }
        ResolveError::Escape => {
            SirenError::model_invalid(format!("symlink escapes model folder: {role}"))
        }
        ResolveError::Loop => {
            SirenError::model_invalid(format!("too many symlinks resolving {role}"))
        }
        ResolveError::NotRegularFile => SirenError::model_invalid(format!(
            "file path is not a regular file for {role}: {path}"
        )),
        ResolveError::Io(msg) => {
            SirenError::model_invalid(format!("failed to access file for {role}: {path}: {msg}"))
        }
    }
}

/// Loads and validates `siren.json` and all declared file metadata in `model_dir`.
///
/// File sizes and containment are verified, but file contents are not hashed; call
/// [`verify_package`] to verify SHA-256 checksums.
pub fn load_package(model_dir: &Path) -> SirenResult<Package> {
    if model_dir.as_os_str().is_empty() {
        return Err(SirenError::model_invalid("model directory path is empty"));
    }

    let dir_meta = fs::metadata(model_dir)
        .map_err(|e| SirenError::model_invalid(format!("model directory not accessible: {e}")))?;
    if !dir_meta.is_dir() {
        return Err(SirenError::model_invalid("model path is not a directory"));
    }

    let canonical_root = fs::canonicalize(model_dir).map_err(|e| {
        SirenError::model_invalid(format!("cannot canonicalize model directory: {e}"))
    })?;

    let manifest_path = resolve_contained_file(
        &canonical_root,
        vec![PathStep::Normal(OsString::from(MANIFEST_NAME))],
    )
    .map_err(|e| map_resolve_error(MANIFEST_NAME, MANIFEST_NAME, e))?;

    let manifest_bytes = read_manifest_bytes(&manifest_path)?;
    let doc = parse_json_bytes(&manifest_bytes).map_err(|e| {
        SirenError::model_invalid(format!("invalid {MANIFEST_NAME}: {}", e.message))
    })?;
    let root = doc.as_object().ok_or_else(|| {
        SirenError::model_invalid(format!("{MANIFEST_NAME} root must be a JSON object"))
    })?;

    // format
    let format_int = root
        .get("format")
        .and_then(JsonValue::as_i64)
        .ok_or_else(|| SirenError::model_invalid("missing or invalid 'format'"))?;
    if format_int != 1 {
        return Err(SirenError::model_invalid(format!(
            "unsupported format version: {format_int}"
        )));
    }
    let format = 1u32;

    // required scalar strings
    let id = read_required_string(root, "id")?;
    let family = read_required_string(root, "family")?;
    let name = read_required_string(root, "name")?;
    let license = read_required_string(root, "license")?;
    let default_voice = read_required_string(root, "default_voice")?;

    // languages
    let languages_arr = root
        .get("languages")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SirenError::model_invalid("missing or invalid 'languages'"))?;
    if languages_arr.is_empty() {
        return Err(SirenError::model_invalid("missing or invalid 'languages'"));
    }
    let mut languages = Vec::with_capacity(languages_arr.len());
    for entry in languages_arr {
        let lang = entry
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| SirenError::model_invalid("invalid entry in 'languages'"))?;
        languages.push(lang.to_string());
    }

    // files
    let files_obj = root
        .get("files")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| SirenError::model_invalid("missing or invalid 'files'"))?;
    let mut files = BTreeMap::new();
    let mut optional_missing = BTreeSet::new();
    for (role, entry) in files_obj {
        if role.is_empty() {
            return Err(SirenError::model_invalid("empty file role in 'files'"));
        }
        let entry_obj = entry
            .as_object()
            .ok_or_else(|| SirenError::model_invalid(format!("invalid file entry for {role}")))?;

        let is_optional = match entry_obj.get("optional") {
            None => false,
            Some(JsonValue::Bool(b)) => *b,
            Some(_) => {
                return Err(SirenError::model_invalid(format!(
                    "invalid 'optional' for {role}"
                )));
            }
        };

        let rel_path = read_required_string(entry_obj, "path").map_err(|e| {
            SirenError::model_invalid(format!("invalid file path for {role}: {}", e.message))
        })?;
        let steps = validate_relative_path(&rel_path).map_err(|reason| {
            SirenError::model_invalid(format!("invalid file path for {role}: {reason}"))
        })?;

        let size = entry_obj
            .get("size")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| {
                SirenError::model_invalid(format!("missing or invalid 'size' for {role}"))
            })?;

        let raw_sha = read_required_string(entry_obj, "sha256").map_err(|_| {
            SirenError::model_invalid(format!("missing or invalid 'sha256' for {role}"))
        })?;
        let sha256 = normalize_sha256(&raw_sha)
            .ok_or_else(|| SirenError::model_invalid(format!("invalid 'sha256' for {role}")))?;

        let resolved_path = match resolve_contained_file(&canonical_root, steps) {
            Ok(p) => p,
            Err(ResolveError::Missing) if is_optional => {
                optional_missing.insert(role.clone());
                continue;
            }
            Err(e) => return Err(map_resolve_error(role, &rel_path, e)),
        };

        let actual_size = fs::metadata(&resolved_path)
            .map_err(|e| SirenError::model_invalid(format!("failed to stat file for {role}: {e}")))?
            .len();
        if actual_size != size {
            return Err(SirenError::model_invalid(format!(
                "wrong file size for {role}: expected {size}, got {actual_size}"
            )));
        }

        files.insert(
            role.clone(),
            PackageFile {
                path: rel_path,
                resolved_path,
                size,
                sha256,
            },
        );
    }

    // voices
    let voices_arr = root
        .get("voices")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SirenError::model_invalid("missing or invalid 'voices'"))?;
    if voices_arr.is_empty() {
        return Err(SirenError::model_invalid("missing or invalid 'voices'"));
    }

    let mut seen_voice_ids = BTreeSet::new();
    let mut voices = Vec::with_capacity(voices_arr.len());
    for entry in voices_arr {
        let entry_obj = entry
            .as_object()
            .ok_or_else(|| SirenError::model_invalid("invalid entry in 'voices'"))?;

        let voice_id = read_required_string(entry_obj, "id")
            .map_err(|e| SirenError::model_invalid(format!("voice entry: {}", e.message)))?;
        let voice_name = read_required_string(entry_obj, "name")
            .map_err(|e| SirenError::model_invalid(format!("voice entry: {}", e.message)))?;
        let voice_language = read_required_string(entry_obj, "language")
            .map_err(|e| SirenError::model_invalid(format!("voice entry: {}", e.message)))?;

        if !seen_voice_ids.insert(voice_id.clone()) {
            return Err(SirenError::model_invalid(format!(
                "duplicate voice id: {voice_id}"
            )));
        }

        let file_role = match entry_obj.get("file") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(role)) if role.is_empty() => None,
            Some(JsonValue::String(role)) => {
                if !files.contains_key(role) && !optional_missing.contains(role) {
                    return Err(SirenError::model_invalid(format!(
                        "voice '{voice_id}' references unknown file role: {role}"
                    )));
                }
                Some(role.clone())
            }
            Some(_) => {
                return Err(SirenError::model_invalid(format!(
                    "invalid 'file' for voice {voice_id}"
                )));
            }
        };

        voices.push(PackageVoice {
            id: voice_id,
            name: voice_name,
            language: voice_language,
            file_role,
        });
    }

    if !seen_voice_ids.contains(&default_voice) {
        return Err(SirenError::model_invalid(
            "default_voice not found in voices",
        ));
    }

    Ok(Package {
        dir: canonical_root,
        format,
        id,
        family,
        name,
        license,
        languages,
        default_voice,
        files,
        optional_missing_files: optional_missing,
        voices,
    })
}

/// Checks whether a loaded package's model family is supported by the engine.
pub fn check_package_family<F>(pkg: &Package, is_known_family: F) -> SirenResult<()>
where
    F: FnOnce(&str) -> bool,
{
    if pkg.family.is_empty() || !is_known_family(&pkg.family) {
        return Err(SirenError::model_invalid(format!(
            "unsupported model family: {}",
            pkg.family
        )));
    }
    Ok(())
}

/// Loads a model package and verifies the SHA-256 digest of every declared file.
pub fn verify_package(model_dir: &Path) -> SirenResult<Package> {
    let pkg = load_package(model_dir)?;
    for (role, file) in &pkg.files {
        let actual_hex = sha256_file_hex(&file.resolved_path).map_err(|e| {
            SirenError::model_invalid(format!("failed to hash file for {role}: {}", e.message))
        })?;
        if actual_hex != file.sha256 {
            return Err(SirenError::model_invalid(format!(
                "sha256 mismatch for {role}: expected {}, got {actual_hex}",
                file.sha256
            )));
        }
    }
    Ok(pkg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::SirenStatus;
    use crate::sha256::sha256_hex;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "siren-core-package-{}-{}-{tag}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_bytes(path: &Path, data: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut f = File::create(path).unwrap();
        f.write_all(data).unwrap();
    }

    fn json_escape(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\0' => out.push_str("\\u0000"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c => out.push(c),
            }
        }
        out
    }

    fn make_manifest(
        format_json: &str,
        weights_path: &str,
        weights_data: &[u8],
        weights_sha: &str,
        voice_data: &[u8],
        default_voice: &str,
        voices_json: Option<&str>,
    ) -> String {
        let default_voices = r#"[
                {"id": "v1", "name": "Voice One", "language": "en-US", "file": "voice_v1", "extra_voice_field": "ignored"},
                {"id": "builtin", "name": "Built-in", "language": "en-US", "file": null}
            ]"#;
        let voices = voices_json.unwrap_or(default_voices);
        format!(
            r#"{{
                "format": {format_json},
                "id": "synth-demo-v1",
                "family": "synthetic",
                "name": "Synthetic Demo",
                "license": "MIT",
                "languages": ["en-US"],
                "default_voice": "{default_voice}",
                "extra_top_field": {{"nested": 123}},
                "files": {{
                    "weights": {{
                        "path": "{weights_path}",
                        "size": {weights_size},
                        "sha256": "{weights_sha}",
                        "extra_file_field": true
                    }},
                    "voice_v1": {{
                        "path": "voices/v1.bin",
                        "size": {voice_size},
                        "sha256": "{voice_sha}"
                    }}
                }},
                "voices": {voices}
            }}"#,
            weights_path = json_escape(weights_path),
            weights_size = weights_data.len(),
            weights_sha = json_escape(weights_sha),
            voice_size = voice_data.len(),
            voice_sha = sha256_hex(voice_data),
            default_voice = json_escape(default_voice),
        )
    }

    #[cfg(unix)]
    fn symlink(target: &Path, link: &Path) {
        std::os::unix::fs::symlink(target, link).unwrap();
    }

    #[test]
    fn package_valid_manifest_extra_fields_and_internal_symlink() {
        let tmp = TempDir::new("valid");
        let weights = b"fake-weights-payload";
        let voice = b"voice-embedding-bytes";

        write_bytes(&tmp.0.join("real/weights.bin"), weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);
        #[cfg(unix)]
        symlink(Path::new("real/weights.bin"), &tmp.0.join("weights.bin"));
        #[cfg(not(unix))]
        write_bytes(&tmp.0.join("weights.bin"), weights);

        let upper_sha = sha256_hex(weights).to_ascii_uppercase();
        let manifest = make_manifest("1", "weights.bin", weights, &upper_sha, voice, "v1", None);
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());

        let pkg = load_package(&tmp.0).unwrap();
        assert_eq!(pkg.format, 1);
        assert_eq!(pkg.id, "synth-demo-v1");
        assert_eq!(pkg.family, "synthetic");
        assert_eq!(pkg.name, "Synthetic Demo");
        assert_eq!(pkg.license, "MIT");
        assert_eq!(pkg.languages, vec!["en-US"]);
        assert_eq!(pkg.default_voice, "v1");
        assert_eq!(pkg.dir, fs::canonicalize(&tmp.0).unwrap());

        let wf = pkg.find_file("weights").unwrap();
        assert_eq!(wf.path, "weights.bin");
        assert_eq!(wf.size, weights.len() as u64);
        assert_eq!(wf.sha256, sha256_hex(weights));
        assert_eq!(
            wf.resolved_path,
            fs::canonicalize(tmp.0.join("real/weights.bin")).unwrap()
        );
        assert!(pkg.find_file("nonexistent").is_none());

        let v1 = pkg.find_voice("v1").unwrap();
        assert_eq!(v1.file_role.as_deref(), Some("voice_v1"));
        assert_eq!(pkg.find_voice("builtin").unwrap().file_role, None);
        assert!(pkg.find_voice("missing").is_none());
        assert_eq!(
            pkg.total_file_bytes(),
            weights.len() as u64 + voice.len() as u64
        );
    }

    #[test]
    fn package_rejects_bad_paths() {
        let tmp = TempDir::new("bad_paths");
        let weights = b"abc";
        let voice = b"def";
        write_bytes(&tmp.0.join("weights.bin"), weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);
        let sha = sha256_hex(weights);

        let bad_paths = [
            "",
            "/etc/hosts",
            "../outside.bin",
            "a/../../outside.bin",
            "voices\\v1.bin",
            "C:weights.bin",
            "voices//v1.bin",
            "voices/./v1.bin",
            "voices/v1.bin/",
            "bad\0name.bin",
        ];

        for bad in bad_paths {
            let manifest = make_manifest("1", bad, weights, &sha, voice, "v1", None);
            write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
            let err = load_package(&tmp.0).expect_err(&format!("expected error for {bad:?}"));
            assert_eq!(err.status, SirenStatus::ModelInvalid, "bad={bad:?}");
            assert!(
                err.message.contains("invalid file path"),
                "bad={bad:?} msg={}",
                err.message
            );
            assert!(err.message.contains("weights"));
        }
    }

    #[cfg(unix)]
    #[test]
    fn package_rejects_escaping_symlinks_loops_and_directories() {
        let tmp = TempDir::new("symlinks");
        let model_dir = tmp.0.join("model");
        let outside_dir = tmp.0.join("outside");
        let weights = b"secret-outside";
        let voice = b"voice-data";
        let sha = sha256_hex(weights);

        write_bytes(&outside_dir.join("escape.bin"), weights);
        write_bytes(&model_dir.join("voices/v1.bin"), voice);
        let manifest = make_manifest("1", "weights.bin", weights, &sha, voice, "v1", None);
        write_bytes(&outside_dir.join("siren.json"), manifest.as_bytes());

        // Relative symlink escaping model folder
        write_bytes(&model_dir.join("siren.json"), manifest.as_bytes());
        symlink(
            Path::new("../outside/escape.bin"),
            &model_dir.join("weights.bin"),
        );
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("escapes"), "msg={}", err.message);
        fs::remove_file(model_dir.join("weights.bin")).unwrap();

        // Absolute symlink escaping model folder
        let abs_outside = fs::canonicalize(outside_dir.join("escape.bin")).unwrap();
        symlink(&abs_outside, &model_dir.join("weights.bin"));
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("escapes"), "msg={}", err.message);
        fs::remove_file(model_dir.join("weights.bin")).unwrap();

        // Dangling absolute symlink outside model folder
        symlink(
            Path::new("/tmp/siren-nonexistent-escape.bin"),
            &model_dir.join("weights.bin"),
        );
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("escapes"), "msg={}", err.message);
        fs::remove_file(model_dir.join("weights.bin")).unwrap();

        // Symlink loop
        symlink(Path::new("loop_b"), &model_dir.join("weights.bin"));
        symlink(Path::new("weights.bin"), &model_dir.join("loop_b"));
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(
            err.message.contains("too many symlinks"),
            "msg={}",
            err.message
        );
        fs::remove_file(model_dir.join("weights.bin")).unwrap();
        fs::remove_file(model_dir.join("loop_b")).unwrap();

        // Directory where regular file is expected
        fs::create_dir_all(model_dir.join("weights.bin")).unwrap();
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(
            err.message.contains("not a regular file"),
            "msg={}",
            err.message
        );
        fs::remove_dir_all(model_dir.join("weights.bin")).unwrap();

        // Escaping symlink on siren.json itself
        fs::remove_file(model_dir.join("siren.json")).unwrap();
        symlink(
            Path::new("../outside/siren.json"),
            &model_dir.join("siren.json"),
        );
        let err = load_package(&model_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("escapes"), "msg={}", err.message);
    }

    #[test]
    fn package_missing_manifest_bad_json_missing_file_and_wrong_size() {
        let tmp = TempDir::new("basics");

        // Missing directory and empty path
        assert_eq!(
            load_package(&tmp.0.join("missing")).unwrap_err().status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            load_package(Path::new("")).unwrap_err().status,
            SirenStatus::ModelInvalid
        );

        // Regular file passed as model_dir
        let not_dir = tmp.0.join("not_a_dir");
        write_bytes(&not_dir, b"hello");
        let err = load_package(&not_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("directory"));

        // Missing siren.json
        let empty_dir = tmp.0.join("empty");
        fs::create_dir_all(&empty_dir).unwrap();
        let err = load_package(&empty_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("siren.json"));

        // Damaged JSON
        let bad_json = tmp.0.join("bad_json");
        write_bytes(&bad_json.join("siren.json"), b"{not valid json");
        let err = load_package(&bad_json).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("siren.json"));

        // Non-object JSON root
        let arr_json = tmp.0.join("arr_json");
        write_bytes(&arr_json.join("siren.json"), b"[1, 2, 3]");
        let err = load_package(&arr_json).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("siren.json"));

        // Missing file and wrong size (too short & too long)
        let size_dir = tmp.0.join("size");
        let weights = b"0123456789";
        let voice = b"voice";
        write_bytes(&size_dir.join("voices/v1.bin"), voice);
        let manifest = make_manifest(
            "1",
            "weights.bin",
            weights,
            &sha256_hex(weights),
            voice,
            "v1",
            None,
        );
        write_bytes(&size_dir.join("siren.json"), manifest.as_bytes());

        let err = load_package(&size_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("missing file"));

        write_bytes(&size_dir.join("weights.bin"), b"01234");
        let err = load_package(&size_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("wrong file size"));

        write_bytes(&size_dir.join("weights.bin"), b"0123456789abcdef");
        let err = load_package(&size_dir).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("wrong file size"));
    }

    #[test]
    fn package_unknown_format_and_unknown_family() {
        let tmp = TempDir::new("format_family");
        let weights = b"weights";
        let voice = b"voice";
        let sha = sha256_hex(weights);
        write_bytes(&tmp.0.join("weights.bin"), weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);

        for bad_fmt in ["0", "2", "-1", "99"] {
            let manifest = make_manifest(bad_fmt, "weights.bin", weights, &sha, voice, "v1", None);
            write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
            let err = load_package(&tmp.0).unwrap_err();
            assert_eq!(err.status, SirenStatus::ModelInvalid, "fmt={bad_fmt}");
            assert!(err.message.contains("format"), "msg={}", err.message);
        }

        for non_int_fmt in ["1.5", "\"1\""] {
            let manifest =
                make_manifest(non_int_fmt, "weights.bin", weights, &sha, voice, "v1", None);
            write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
            let err = load_package(&tmp.0).unwrap_err();
            assert_eq!(err.status, SirenStatus::ModelInvalid, "fmt={non_int_fmt}");
            assert!(err.message.contains("format"), "msg={}", err.message);
        }

        let manifest = make_manifest("1", "weights.bin", weights, &sha, voice, "v1", None);
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let pkg = load_package(&tmp.0).unwrap();

        assert!(check_package_family(&pkg, |f| f == "synthetic").is_ok());
        let err = check_package_family(&pkg, |f| f == "other").unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("synthetic"));
    }

    #[test]
    fn package_bad_voice_metadata_and_invalid_sha256() {
        let tmp = TempDir::new("voice_sha");
        let weights = b"weights";
        let voice = b"voice";
        let sha = sha256_hex(weights);
        write_bytes(&tmp.0.join("weights.bin"), weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);

        // default_voice missing from voices
        let manifest = make_manifest("1", "weights.bin", weights, &sha, voice, "unknown", None);
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("default_voice"));

        // Duplicate voice id
        let dup_voices = r#"[
            {"id": "v1", "name": "One", "language": "en-US"},
            {"id": "v1", "name": "Two", "language": "en-US"}
        ]"#;
        let manifest = make_manifest(
            "1",
            "weights.bin",
            weights,
            &sha,
            voice,
            "v1",
            Some(dup_voices),
        );
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("duplicate voice id"));

        // Voice referencing unknown file role
        let bad_role_voices = r#"[
            {"id": "v1", "name": "One", "language": "en-US", "file": "missing_role"}
        ]"#;
        let manifest = make_manifest(
            "1",
            "weights.bin",
            weights,
            &sha,
            voice,
            "v1",
            Some(bad_role_voices),
        );
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("unknown file role"));

        // Non-string non-null file role
        let bad_type_voices = r#"[
            {"id": "v1", "name": "One", "language": "en-US", "file": 42}
        ]"#;
        let manifest = make_manifest(
            "1",
            "weights.bin",
            weights,
            &sha,
            voice,
            "v1",
            Some(bad_type_voices),
        );
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);

        // Invalid sha256 syntax (too short, non-hex)
        for bad_sha in [
            "abcd",
            "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz",
        ] {
            let manifest = make_manifest("1", "weights.bin", weights, bad_sha, voice, "v1", None);
            write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
            let err = load_package(&tmp.0).unwrap_err();
            assert_eq!(err.status, SirenStatus::ModelInvalid);
            assert!(err.message.contains("sha256"));
        }
    }

    #[test]
    fn package_verify_detects_tampered_bytes_with_same_size() {
        let tmp = TempDir::new("verify");
        let weights = vec![b'Z'; 150_000];
        let voice = b"small voice payload";
        let sha = sha256_hex(&weights);
        write_bytes(&tmp.0.join("data/weights.bin"), &weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);
        let manifest = make_manifest("1", "data/weights.bin", &weights, &sha, voice, "v1", None);
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());

        let pkg = verify_package(&tmp.0).unwrap();
        assert_eq!(pkg.id, "synth-demo-v1");

        let mut tampered = weights;
        tampered[75_000] = b'Y';
        write_bytes(&tmp.0.join("data/weights.bin"), &tampered);

        let err = verify_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(
            err.message.contains("sha256 mismatch"),
            "msg={}",
            err.message
        );
        assert!(err.message.contains("weights"), "msg={}", err.message);
    }

    #[test]
    fn package_voice_file_and_read_file_bounded() {
        let tmp = TempDir::new("voice_file_bounded");
        let weights = b"weights-data";
        let voice = b"voice-payload";
        let sha = sha256_hex(weights);
        write_bytes(&tmp.0.join("weights.bin"), weights);
        write_bytes(&tmp.0.join("voices/v1.bin"), voice);
        let manifest = make_manifest("1", "weights.bin", weights, &sha, voice, "v1", None);
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());

        let pkg = load_package(&tmp.0).unwrap();
        let vf = pkg.voice_file("v1").unwrap().expect("v1 has file");
        assert_eq!(vf.path, "voices/v1.bin");
        assert!(pkg.voice_file("builtin").unwrap().is_none());
        assert_eq!(
            pkg.voice_file("no_such_voice").unwrap_err().status,
            SirenStatus::InvalidUse
        );

        let bytes = read_file_bounded(&vf.resolved_path, 1024, "voice").unwrap();
        assert_eq!(bytes, voice);
        assert_eq!(
            read_file_bounded(&vf.resolved_path, voice.len() - 1, "voice")
                .unwrap_err()
                .status,
            SirenStatus::ModelInvalid
        );
        assert_eq!(
            read_file_bounded(&tmp.0, 1024, "dir").unwrap_err().status,
            SirenStatus::ModelInvalid
        );
    }

    #[test]
    fn package_optional_files_present_missing_corrupt_and_voice_ref() {
        let tmp = TempDir::new("optional_files");
        let weights = b"core-weights";
        let opt_voice = b"spanish-voice-data";
        let opt_sha = sha256_hex(opt_voice);
        write_bytes(&tmp.0.join("weights.bin"), weights);

        let manifest = format!(
            r#"{{
                "format": 1,
                "id": "multi-lang-v1",
                "family": "synthetic",
                "name": "Multi Lang",
                "license": "MIT",
                "languages": ["en-US", "es"],
                "default_voice": "builtin",
                "files": {{
                    "weights": {{
                        "path": "weights.bin",
                        "size": {w_size},
                        "sha256": "{w_sha}"
                    }},
                    "voice_es": {{
                        "path": "voices/es.bin",
                        "size": {o_size},
                        "sha256": "{o_sha}",
                        "optional": true
                    }},
                    "g2p_es": {{
                        "path": "g2p/es.bin",
                        "size": {g_size},
                        "sha256": "{g_sha}",
                        "optional": true
                    }}
                }},
                "voices": [
                    {{"id": "builtin", "name": "Built-in", "language": "en-US", "file": null}},
                    {{"id": "es_1", "name": "Spanish 1", "language": "es", "file": "voice_es"}}
                ]
            }}"#,
            w_size = weights.len(),
            w_sha = sha256_hex(weights),
            o_size = opt_voice.len(),
            o_sha = opt_sha,
            g_size = 16,
            g_sha = sha256_hex(b"0123456789abcdef"),
        );
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());

        // Missing optional files succeed and voice references remain intact.
        let pkg = verify_package(&tmp.0).unwrap();
        // Verify optional_missing_files is cached on Package without re-reading siren.json.
        let saved_manifest = fs::read(tmp.0.join("siren.json")).unwrap();
        fs::remove_file(tmp.0.join("siren.json")).unwrap();
        assert!(pkg.find_file("voice_es").is_none());
        assert!(pkg.is_optional_file_missing("voice_es"));
        assert!(pkg.is_optional_file_missing("g2p_es"));
        assert!(!pkg.is_optional_file_missing("weights"));
        assert!(!pkg.is_optional_file_missing("unknown_role"));
        assert!(pkg.voice_file_available("builtin"));
        assert!(!pkg.voice_file_available("es_1"));
        assert_eq!(
            pkg.find_voice("es_1").unwrap().file_role.as_deref(),
            Some("voice_es")
        );
        let err = pkg.voice_file("es_1").unwrap_err();
        assert_eq!(err.status, SirenStatus::InvalidUse);
        assert!(err.message.contains("not installed"), "msg={}", err.message);
        write_bytes(&tmp.0.join("siren.json"), &saved_manifest);

        // Wrong size on present optional file still fails load_package.
        write_bytes(&tmp.0.join("voices/es.bin"), b"too-short");
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("wrong file size"));

        // Corrupt sha256 with matching size on present optional file still fails verify_package.
        let mut tampered = opt_voice.to_vec();
        tampered[0] ^= 0xFF;
        write_bytes(&tmp.0.join("voices/es.bin"), &tampered);
        assert!(load_package(&tmp.0).is_ok());
        let err = verify_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("sha256 mismatch"));

        // Valid present optional file passes verify_package and resolves via voice_file.
        write_bytes(&tmp.0.join("voices/es.bin"), opt_voice);
        let pkg = verify_package(&tmp.0).unwrap();
        assert!(!pkg.is_optional_file_missing("voice_es"));
        assert!(pkg.is_optional_file_missing("g2p_es"));
        assert!(pkg.voice_file_available("es_1"));
        assert_eq!(
            pkg.voice_file("es_1").unwrap().unwrap().path,
            "voices/es.bin"
        );
    }

    #[test]
    fn package_optional_invalid_type_rejected() {
        let tmp = TempDir::new("optional_bad_type");
        let weights = b"w";
        write_bytes(&tmp.0.join("weights.bin"), weights);
        let manifest = format!(
            r#"{{
                "format": 1,
                "id": "bad-opt",
                "family": "synthetic",
                "name": "Bad Opt",
                "license": "MIT",
                "languages": ["en-US"],
                "default_voice": "builtin",
                "files": {{
                    "weights": {{
                        "path": "weights.bin",
                        "size": {w_size},
                        "sha256": "{w_sha}",
                        "optional": "yes"
                    }}
                }},
                "voices": [
                    {{"id": "builtin", "name": "Built-in", "language": "en-US"}}
                ]
            }}"#,
            w_size = weights.len(),
            w_sha = sha256_hex(weights),
        );
        write_bytes(&tmp.0.join("siren.json"), manifest.as_bytes());
        let err = load_package(&tmp.0).unwrap_err();
        assert_eq!(err.status, SirenStatus::ModelInvalid);
        assert!(err.message.contains("optional"));
    }
}
