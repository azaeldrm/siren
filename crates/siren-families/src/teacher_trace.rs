//! Shared binary trace I/O and vector-comparison helpers for teacher-forced diagnostics.
//!
//! Privacy: never logs spoken text, normalized text, or phonemes — only
//! numeric indices, shapes, counts, timings, and error metrics.

use std::fs;
use std::path::Path;

use siren_core::{SirenError, SirenResult};

pub(crate) const TRACE_MAGIC: &[u8; 8] = b"SIRTDG01";
pub(crate) const TRACE_VERSION: u32 = 1;

pub(crate) struct TraceWriter {
    buf: Vec<u8>,
}

impl TraceWriter {
    pub(crate) fn new(family_tag: u32) -> Self {
        let mut buf = Vec::with_capacity(64 * 1024);
        buf.extend_from_slice(TRACE_MAGIC);
        buf.extend_from_slice(&TRACE_VERSION.to_le_bytes());
        buf.extend_from_slice(&family_tag.to_le_bytes());
        Self { buf }
    }

    pub(crate) fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[allow(dead_code)]
    pub(crate) fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[allow(dead_code)]
    pub(crate) fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub(crate) fn write_i32_slice(&mut self, s: &[i32]) {
        self.write_u64(s.len() as u64);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub(crate) fn write_f32_slice(&mut self, s: &[f32]) {
        self.write_u64(s.len() as u64);
        for &v in s {
            self.buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    pub(crate) fn finish_to_file(&self, path: &Path) -> SirenResult<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).map_err(|e| {
                SirenError::internal(format!("failed to create {}: {e}", parent.display()))
            })?;
        }
        fs::write(path, &self.buf)
            .map_err(|e| SirenError::internal(format!("failed to write {}: {e}", path.display())))
    }

    #[cfg(test)]
    fn as_bytes(&self) -> &[u8] {
        &self.buf
    }
}

pub(crate) struct TraceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> TraceReader<'a> {
    pub(crate) fn new(data: &'a [u8], expected_family_tag: u32) -> SirenResult<Self> {
        let mut r = Self { data, pos: 0 };
        let magic = r.read_bytes(8)?;
        if magic != TRACE_MAGIC {
            return Err(SirenError::bad_file("teacher trace: invalid magic header"));
        }
        let version = r.read_u32()?;
        if version != TRACE_VERSION {
            return Err(SirenError::bad_file(format!(
                "teacher trace: unsupported version {version} (expected {TRACE_VERSION})"
            )));
        }
        let family_tag = r.read_u32()?;
        if family_tag != expected_family_tag {
            return Err(SirenError::bad_file(format!(
                "teacher trace: family tag mismatch ({family_tag} != {expected_family_tag})"
            )));
        }
        Ok(r)
    }

    pub(crate) fn read_bytes(&mut self, n: usize) -> SirenResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| SirenError::bad_file("teacher trace: offset overflow"))?;
        if end > self.data.len() {
            return Err(SirenError::bad_file("teacher trace: unexpected EOF"));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub(crate) fn read_u32(&mut self) -> SirenResult<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[allow(dead_code)]
    pub(crate) fn read_i32(&mut self) -> SirenResult<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_u64(&mut self) -> SirenResult<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[allow(dead_code)]
    pub(crate) fn read_f32(&mut self) -> SirenResult<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    pub(crate) fn read_i32_vec(&mut self) -> SirenResult<Vec<i32>> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| SirenError::bad_file("teacher trace: length overflow"))?;
        let nbytes = len
            .checked_mul(4)
            .ok_or_else(|| SirenError::bad_file("teacher trace: byte length overflow"))?;
        let b = self.read_bytes(nbytes)?;
        let mut out = Vec::with_capacity(len);
        for &chunk in b.as_chunks::<4>().0 {
            out.push(i32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub(crate) fn read_f32_vec(&mut self) -> SirenResult<Vec<f32>> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| SirenError::bad_file("teacher trace: length overflow"))?;
        let nbytes = len
            .checked_mul(4)
            .ok_or_else(|| SirenError::bad_file("teacher trace: byte length overflow"))?;
        let b = self.read_bytes(nbytes)?;
        let mut out = Vec::with_capacity(len);
        for &chunk in b.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    pub(crate) fn finish(self) -> SirenResult<()> {
        if self.pos != self.data.len() {
            return Err(SirenError::bad_file(format!(
                "teacher trace: {} trailing bytes",
                self.data.len() - self.pos
            )));
        }
        Ok(())
    }
}

pub(crate) struct VecMetrics {
    pub(crate) max_abs_err: f64,
    pub(crate) rmse: f64,
    pub(crate) cosine: f64,
    pub(crate) snr_db: f64,
}

pub(crate) fn compare_vecs(ref_v: &[f32], dev_v: &[f32]) -> SirenResult<VecMetrics> {
    if ref_v.len() != dev_v.len() {
        return Err(SirenError::bad_file(format!(
            "teacher diag: vector length mismatch ({} != {})",
            ref_v.len(),
            dev_v.len()
        )));
    }
    if ref_v.is_empty() {
        return Ok(VecMetrics {
            max_abs_err: 0.0,
            rmse: 0.0,
            cosine: 1.0,
            snr_db: f64::INFINITY,
        });
    }
    let mut max_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    let mut sum_sq_dev = 0.0f64;
    let mut dot = 0.0f64;
    for (&r, &d) in ref_v.iter().zip(dev_v.iter()) {
        let rf = f64::from(r);
        let df = f64::from(d);
        let diff = rf - df;
        let abs = diff.abs();
        if abs > max_abs {
            max_abs = abs;
        }
        sum_sq_err += diff * diff;
        sum_sq_ref += rf * rf;
        sum_sq_dev += df * df;
        dot += rf * df;
    }
    let rmse = (sum_sq_err / ref_v.len() as f64).sqrt();
    let cosine = if sum_sq_ref == 0.0 && sum_sq_dev == 0.0 {
        1.0
    } else if sum_sq_ref == 0.0 || sum_sq_dev == 0.0 {
        0.0
    } else {
        dot / (sum_sq_ref.sqrt() * sum_sq_dev.sqrt())
    };
    let snr_db = if sum_sq_err == 0.0 {
        f64::INFINITY
    } else if sum_sq_ref == 0.0 {
        f64::NEG_INFINITY
    } else {
        10.0 * (sum_sq_ref / sum_sq_err).log10()
    };
    Ok(VecMetrics {
        max_abs_err: max_abs,
        rmse,
        cosine,
        snr_db,
    })
}

pub(crate) fn fmt_f64(v: f64, sci: bool) -> String {
    if !v.is_finite() {
        "null".to_string()
    } else if sci {
        format!("{v:.6e}")
    } else {
        format!("{v:.8}")
    }
}

pub(crate) fn fmt_opt_f64(v: Option<f64>, sci: bool) -> String {
    match v {
        Some(x) => fmt_f64(x, sci),
        None => "null".to_string(),
    }
}

pub(crate) fn emit_stage_metrics(stage: &str, m: &VecMetrics, include_snr: bool) {
    if include_snr {
        println!(
            "{{\"teacher_check\":true,\"stage\":\"{}\",\"max_abs_err\":{},\"rmse\":{},\"snr_db\":{},\"cosine\":{}}}",
            stage,
            fmt_f64(m.max_abs_err, true),
            fmt_f64(m.rmse, true),
            fmt_f64(m.snr_db, false),
            fmt_f64(m.cosine, false),
        );
    } else {
        println!(
            "{{\"teacher_check\":true,\"stage\":\"{}\",\"max_abs_err\":{},\"rmse\":{},\"cosine\":{}}}",
            stage,
            fmt_f64(m.max_abs_err, true),
            fmt_f64(m.rmse, true),
            fmt_f64(m.cosine, false),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn teacher_trace_round_trip_all_types() {
        let mut w = TraceWriter::new(42);
        w.write_u32(24_000);
        w.write_i32(-7);
        w.write_u64(0x1234_5678_9abc_def0);
        w.write_f32(1.25);
        w.write_i32_slice(&[1, -2, 300]);
        w.write_f32_slice(&[0.5, -1.5, 2.25]);

        let mut r = TraceReader::new(w.as_bytes(), 42).expect("valid trace");
        assert_eq!(r.read_u32().unwrap(), 24_000);
        assert_eq!(r.read_i32().unwrap(), -7);
        assert_eq!(r.read_u64().unwrap(), 0x1234_5678_9abc_def0);
        assert_eq!(r.read_f32().unwrap(), 1.25);
        assert_eq!(r.read_i32_vec().unwrap(), vec![1, -2, 300]);
        assert_eq!(r.read_f32_vec().unwrap(), vec![0.5, -1.5, 2.25]);
        r.finish().expect("no trailing bytes");
    }

    #[test]
    fn teacher_trace_rejects_bad_magic_version_and_family_tag() {
        let w = TraceWriter::new(7);
        let good = w.as_bytes();

        let mut bad_magic = good.to_vec();
        bad_magic[0] ^= 0xff;
        assert!(TraceReader::new(&bad_magic, 7).is_err());

        let mut bad_ver = good.to_vec();
        bad_ver[8..12].copy_from_slice(&(TRACE_VERSION + 1).to_le_bytes());
        assert!(TraceReader::new(&bad_ver, 7).is_err());

        assert!(TraceReader::new(good, 8).is_err());
    }

    #[test]
    fn teacher_trace_rejects_truncated_trailing_and_overflow() {
        let mut w = TraceWriter::new(3);
        w.write_i32_slice(&[10, 20]);
        let good = w.as_bytes();

        for cut in [0, 4, 15, good.len() - 1] {
            let truncated = &good[..cut];
            let res = TraceReader::new(truncated, 3).and_then(|mut r| r.read_i32_vec());
            assert!(res.is_err(), "expected EOF error for cut={cut}");
        }

        let mut trailing = good.to_vec();
        trailing.push(0);
        let mut r = TraceReader::new(&trailing, 3).unwrap();
        assert_eq!(r.read_i32_vec().unwrap(), vec![10, 20]);
        assert!(r.finish().is_err());

        let mut overflow = TraceWriter::new(3);
        overflow.write_u64(u64::MAX);
        let mut r = TraceReader::new(overflow.as_bytes(), 3).unwrap();
        assert!(r.read_f32_vec().is_err());
    }

    #[test]
    fn teacher_trace_compare_vecs_accuracy_and_edge_cases() {
        let empty = compare_vecs(&[], &[]).unwrap();
        assert_eq!(empty.max_abs_err, 0.0);
        assert_eq!(empty.rmse, 0.0);
        assert_eq!(empty.cosine, 1.0);
        assert!(empty.snr_db.is_infinite() && empty.snr_db.is_sign_positive());

        let identical = compare_vecs(&[1.0, -2.0, 3.0], &[1.0, -2.0, 3.0]).unwrap();
        assert_eq!(identical.max_abs_err, 0.0);
        assert_eq!(identical.rmse, 0.0);
        assert!((identical.cosine - 1.0).abs() < 1e-12);
        assert!(identical.snr_db.is_infinite() && identical.snr_db.is_sign_positive());

        let zeros = compare_vecs(&[0.0, 0.0], &[0.0, 0.0]).unwrap();
        assert_eq!(zeros.cosine, 1.0);

        let zero_ref = compare_vecs(&[0.0, 0.0], &[1.0, 0.0]).unwrap();
        assert_eq!(zero_ref.cosine, 0.0);
        assert!(zero_ref.snr_db.is_infinite() && zero_ref.snr_db.is_sign_negative());

        let ortho = compare_vecs(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
        assert!(ortho.cosine.abs() < 1e-12);
        assert!((ortho.max_abs_err - 1.0).abs() < 1e-12);
        assert!((ortho.rmse - 1.0).abs() < 1e-12);

        let ref_v = [3.0f32, 4.0];
        let dev_v = [3.0f32, 3.0];
        let m = compare_vecs(&ref_v, &dev_v).unwrap();
        assert!((m.max_abs_err - 1.0).abs() < 1e-12);
        assert!((m.rmse - (0.5f64).sqrt()).abs() < 1e-12);
        let expected_snr = 10.0 * (25.0f64 / 1.0).log10();
        assert!((m.snr_db - expected_snr).abs() < 1e-12);

        assert!(compare_vecs(&[1.0], &[1.0, 2.0]).is_err());

        assert_eq!(fmt_f64(f64::NAN, true), "null");
        assert_eq!(fmt_f64(f64::INFINITY, false), "null");
        assert_eq!(fmt_opt_f64(None, true), "null");
        assert_eq!(fmt_opt_f64(Some(1.0), false), "1.00000000");
    }
}
