//! Pure-Rust Protophone neural G2P model loader and forward pass.
//!
//! Reads the 19-tensor little-endian binary format unchanged, repacks convolution
//! weights directly from `[out_ch, in_ch, k]` to `[out_ch, k, in_ch]` without an
//! intermediate unrepacked copy, and runs inference with local scratch buffers
//! (`Send + Sync`, zero mutexes).

use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::mem::size_of;
use std::path::Path;

use crate::phonemes::tokenizer::to_lower_cow;
use crate::{SirenError, SirenResult};

const MAX_MODEL_BYTES: u64 = 64 * 1024 * 1024;
const MAX_VOCAB_SIZE: usize = 4096;
const MAX_EMBED_DIM: usize = 1024;

const F: usize = 64;
const K3: usize = 28;
const K5: usize = 20;
const K7: usize = 10;
const TOTAL_K: usize = K3 + K5 + K7; // 58
const KF: usize = TOTAL_K * F; // 3712
const L: usize = 256;
const NUM_PHONEMES: usize = 116;
const MAX_PAD: usize = 3;
const MAX_SEQ_LEN: usize = 20;
const PAD_TOKEN: usize = 0;
const BLANK_TOKEN: usize = 0;
const TILE: usize = 4;

const CONV3_OUT: usize = K3 * 2 * F; // 3584
const CONV5_OUT: usize = K5 * 2 * F; // 2560
const CONV7_OUT: usize = K7 * 2 * F; // 1280

struct ConvWeights {
    /// Repacked as `[out_ch, k, embed_dim]`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct LinearWeights {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

/// Thread-safe Protophone neural grapheme-to-phoneme model.
pub struct ProtophoneModel {
    vocab_size: usize, // includes 1 trailing zero row for OOV fallback
    embed_dim: usize,
    embedding: Vec<f32>,
    conv3: ConvWeights,
    conv5: ConvWeights,
    conv7: ConvWeights,
    mixer: LinearWeights,
    shift_mlp: [LinearWeights; 4],
    ctc_proj: LinearWeights,
}

impl fmt::Debug for ProtophoneModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProtophoneModel")
            .field("vocab_size", &self.vocab_size.saturating_sub(1))
            .field("embed_dim", &self.embed_dim)
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl ProtophoneModel {
    /// Loads a Protophone `.bin` model from disk, validating all 19 tensors and exact file length.
    pub fn load(path: &Path) -> SirenResult<Self> {
        let mut file = File::open(path).map_err(|e| {
            SirenError::model_invalid(format!("failed to open G2P model file: {e}"))
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| SirenError::model_invalid(format!("failed to stat G2P model file: {e}")))?
            .len();
        if file_len > MAX_MODEL_BYTES {
            return Err(SirenError::model_invalid(format!(
                "G2P model file exceeds {MAX_MODEL_BYTES} byte limit ({file_len} bytes)"
            )));
        }

        let mut reader = FileTensorSource {
            file: &mut file,
            pos: 0,
            file_len,
            raw_buf: Vec::new(),
        };
        load_from_source(&mut reader)
    }

    /// Loads a Protophone model directly from raw `.bin` bytes.
    pub fn from_bytes(bytes: &[u8]) -> SirenResult<Self> {
        if bytes.len() as u64 > MAX_MODEL_BYTES {
            return Err(SirenError::model_invalid(format!(
                "G2P model data exceeds {MAX_MODEL_BYTES} byte limit ({} bytes)",
                bytes.len()
            )));
        }
        let mut reader = SliceTensorSource { bytes, pos: 0 };
        load_from_source(&mut reader)
    }

    /// Validates all 19 tensor headers and exact byte length by seeking without loading weights.
    pub fn validate_file(path: &Path) -> SirenResult<()> {
        let mut file = File::open(path).map_err(|e| {
            SirenError::model_invalid(format!("failed to open G2P model file: {e}"))
        })?;
        let file_len = file
            .metadata()
            .map_err(|e| SirenError::model_invalid(format!("failed to stat G2P model file: {e}")))?
            .len();
        if file_len > MAX_MODEL_BYTES {
            return Err(SirenError::model_invalid(format!(
                "G2P model file exceeds {MAX_MODEL_BYTES} byte limit ({file_len} bytes)"
            )));
        }

        let mut pos = 0u64;
        let emb_dims = read_header_seek(&mut file, &mut pos, file_len, 2, "embedding.weight")?;
        let vocab_size = emb_dims[0];
        let embed_dim = emb_dims[1];
        if vocab_size == 0 || vocab_size > MAX_VOCAB_SIZE {
            return Err(SirenError::model_invalid(format!(
                "invalid embedding vocab_size {vocab_size}"
            )));
        }
        if embed_dim == 0 || embed_dim > MAX_EMBED_DIM {
            return Err(SirenError::model_invalid(format!(
                "invalid embedding embed_dim {embed_dim}"
            )));
        }
        skip_f32_payload(&mut file, &mut pos, file_len, &emb_dims, "embedding.weight")?;

        let check =
            |file: &mut File, pos: &mut u64, expected: &[usize], name: &str| -> SirenResult<()> {
                let dims = read_header_seek(file, pos, file_len, expected.len(), name)?;
                if dims.as_slice() != expected {
                    return Err(SirenError::model_invalid(format!(
                        "unexpected shape for {name}: got {dims:?}, expected {expected:?}"
                    )));
                }
                skip_f32_payload(file, pos, file_len, &dims, name)
            };

        check(
            &mut file,
            &mut pos,
            &[CONV3_OUT, embed_dim, 3],
            "conv3.weight",
        )?;
        check(&mut file, &mut pos, &[CONV3_OUT], "conv3.bias")?;
        check(
            &mut file,
            &mut pos,
            &[CONV5_OUT, embed_dim, 5],
            "conv5.weight",
        )?;
        check(&mut file, &mut pos, &[CONV5_OUT], "conv5.bias")?;
        check(
            &mut file,
            &mut pos,
            &[CONV7_OUT, embed_dim, 7],
            "conv7.weight",
        )?;
        check(&mut file, &mut pos, &[CONV7_OUT], "conv7.bias")?;
        check(&mut file, &mut pos, &[L, KF], "kernel_mixer.weight")?;
        check(&mut file, &mut pos, &[L], "kernel_mixer.bias")?;
        for i in 0..4 {
            let wname = format!("shift_mlp.layer{i}.weight");
            let bname = format!("shift_mlp.layer{i}.bias");
            check(&mut file, &mut pos, &[L, L], &wname)?;
            check(&mut file, &mut pos, &[L], &bname)?;
        }
        check(&mut file, &mut pos, &[NUM_PHONEMES, L], "ctc_proj.weight")?;
        check(&mut file, &mut pos, &[NUM_PHONEMES], "ctc_proj.bias")?;

        if pos != file_len {
            return Err(SirenError::model_invalid(format!(
                "G2P model file has trailing bytes ({pos} consumed of {file_len})"
            )));
        }
        Ok(())
    }

    /// Total heap memory owned by model weights in bytes.
    pub fn memory_bytes(&self) -> usize {
        let mut floats = self.embedding.capacity()
            + self.conv3.weight.capacity()
            + self.conv3.bias.capacity()
            + self.conv5.weight.capacity()
            + self.conv5.bias.capacity()
            + self.conv7.weight.capacity()
            + self.conv7.bias.capacity()
            + self.mixer.weight.capacity()
            + self.mixer.bias.capacity()
            + self.ctc_proj.weight.capacity()
            + self.ctc_proj.bias.capacity();
        for layer in &self.shift_mlp {
            floats += layer.weight.capacity() + layer.bias.capacity();
        }
        floats.saturating_mul(size_of::<f32>())
    }

    /// Runs grapheme-to-phoneme prediction on a single word.
    ///
    /// Words longer than 20 Unicode scalar values are split iteratively at 20 characters,
    /// keeping any valid chunk outputs even if another chunk contains no grapheme tokens.
    /// Returns `None` if no valid input grapheme tokens exist in any chunk.
    pub fn phonemize_word(&self, word: &str) -> Option<String> {
        if word.is_empty() {
            return Some(String::new());
        }

        let mut out = String::new();
        let mut any = false;
        let mut rest = word;
        let mut tokens = Vec::with_capacity(MAX_SEQ_LEN);

        while !rest.is_empty() {
            let mut split_byte = rest.len();
            for (count, (byte_idx, _)) in rest.char_indices().enumerate() {
                if count == MAX_SEQ_LEN {
                    split_byte = byte_idx;
                    break;
                }
            }
            let chunk = &rest[..split_byte];
            rest = &rest[split_byte..];

            let lower = to_lower_cow(chunk);
            tokens.clear();
            for c in lower.chars() {
                if let Some(id) = char_to_token(c) {
                    tokens.push(id);
                }
            }

            if tokens.is_empty() || tokens.iter().all(|&t| t == PAD_TOKEN) {
                continue;
            }

            out.push_str(&self.forward_and_decode(&tokens));
            any = true;
        }

        if any { Some(out) } else { None }
    }

    fn forward_and_decode(&self, tokens: &[usize]) -> String {
        let seq_len = tokens.len();
        let up_len = seq_len * 2;
        let ed = self.embed_dim;

        // 1. Embed with MAX_PAD zero rows on each side.
        let padded_rows = seq_len + 2 * MAX_PAD;
        let mut emb_padded = vec![0.0f32; padded_rows * ed];
        for (t, &tok) in tokens.iter().enumerate() {
            let id = if tok >= self.vocab_size {
                self.vocab_size - 1
            } else {
                tok
            };
            let src_start = id * ed;
            let dst_start = (MAX_PAD + t) * ed;
            emb_padded[dst_start..dst_start + ed]
                .copy_from_slice(&self.embedding[src_start..src_start + ed]);
        }

        // 2. Multi-kernel Conv1d + GLU.
        let mut glu = vec![0.0f32; seq_len * KF];
        self.run_conv_glu(&self.conv3, 3, 1, K3, 0, seq_len, &emb_padded, &mut glu);
        self.run_conv_glu(
            &self.conv5,
            5,
            2,
            K5,
            K3 * F,
            seq_len,
            &emb_padded,
            &mut glu,
        );
        self.run_conv_glu(
            &self.conv7,
            7,
            3,
            K7,
            (K3 + K5) * F,
            seq_len,
            &emb_padded,
            &mut glu,
        );

        // 3. Kernel mixer: relu(glu[S, KF] @ W^T + b).
        let mut mixed = vec![0.0f32; seq_len * L];
        tiled_linear_relu(
            &self.mixer.weight,
            &self.mixer.bias,
            &glu,
            seq_len,
            L,
            KF,
            &mut mixed,
            None,
        );

        // 4. 2x linear upsample (align_corners = false).
        let mut shift_a = vec![0.0f32; up_len * L];
        let scale = (seq_len as f32) / (up_len as f32);
        for i in 0..up_len {
            let mut pos = scale * (i as f32 + 0.5) - 0.5;
            if pos < 0.0 {
                pos = 0.0;
            }
            let i0 = pos as usize;
            let i1 = (i0 + 1).min(seq_len - 1);
            let l1 = pos - i0 as f32;
            let l0 = 1.0 - l1;
            let src0 = &mixed[i0 * L..(i0 + 1) * L];
            let src1 = &mixed[i1 * L..(i1 + 1) * L];
            let dst = &mut shift_a[i * L..(i + 1) * L];
            for c in 0..L {
                dst[c] = l0 * src0[c] + l1 * src1[c];
            }
        }

        // 5. Four residual ShiftLinear layers (dilations 1, 2, 4, 8).
        let mut shift_b = vec![0.0f32; up_len * L];
        let mut shifted_tile = vec![0.0f32; TILE * L];
        const DILATIONS: [usize; 4] = [1, 2, 4, 8];
        const G: usize = L / 4;

        let mut in_buf = &mut shift_a;
        let mut out_buf = &mut shift_b;

        for (layer_idx, &d) in DILATIONS.iter().enumerate() {
            let layer = &self.shift_mlp[layer_idx];
            let mut t0 = 0;
            while t0 < up_len {
                let tn = TILE.min(up_len - t0);
                for i in 0..tn {
                    let t = t0 + i;
                    let dst = &mut shifted_tile[i * L..(i + 1) * L];
                    if t + d < up_len {
                        let s = (t + d) * L;
                        dst[..G].copy_from_slice(&in_buf[s..s + G]);
                    } else {
                        dst[..G].fill(0.0);
                    }
                    if t >= d {
                        let s = (t - d) * L + G;
                        dst[G..2 * G].copy_from_slice(&in_buf[s..s + G]);
                    } else {
                        dst[G..2 * G].fill(0.0);
                    }
                    let s = t * L + 2 * G;
                    dst[2 * G..L].copy_from_slice(&in_buf[s..s + (L - 2 * G)]);
                }

                tiled_linear_relu(
                    &layer.weight,
                    &layer.bias,
                    &shifted_tile[..tn * L],
                    tn,
                    L,
                    L,
                    &mut out_buf[t0 * L..(t0 + tn) * L],
                    Some(&in_buf[t0 * L..(t0 + tn) * L]),
                );
                t0 += TILE;
            }
            std::mem::swap(&mut in_buf, &mut out_buf);
        }
        // After 4 swaps, latest activations are back in `shift_a`.

        // 6. CTC projection -> argmax -> collapse duplicates -> drop BLANK_TOKEN -> decode.
        let mut out = String::with_capacity(up_len);
        let mut prev_tok: Option<usize> = None;
        let w = &self.ctc_proj.weight;
        let b = &self.ctc_proj.bias;

        for t in 0..up_len {
            let x = &shift_a[t * L..(t + 1) * L];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for o in 0..NUM_PHONEMES {
                let row = &w[o * L..(o + 1) * L];
                let v = b[o] + dot_f32(row, x);
                if v > best_val {
                    best_val = v;
                    best_id = o;
                }
            }
            if prev_tok != Some(best_id) {
                prev_tok = Some(best_id);
                if best_id != BLANK_TOKEN
                    && let Some(ch) = PHONEME_BY_TOKEN[best_id]
                {
                    out.push(ch);
                }
            }
        }

        out
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conv_glu(
        &self,
        cw: &ConvWeights,
        k: usize,
        pad: usize,
        num_kernels: usize,
        glu_off: usize,
        seq_len: usize,
        emb_padded: &[f32],
        glu: &mut [f32],
    ) {
        let ed = self.embed_dim;
        let wlen = k * ed;
        let ch_per_kernel = 2 * F;
        let mut raw = [0.0f32; 2 * F];

        for kk in 0..num_kernels {
            let kw_base = kk * ch_per_kernel * wlen;
            let kb_base = kk * ch_per_kernel;
            let dst_col = glu_off + kk * F;

            for t in 0..seq_len {
                let win_start = (MAX_PAD - pad + t) * ed;
                let window = &emb_padded[win_start..win_start + wlen];
                for ch in 0..ch_per_kernel {
                    let w_start = kw_base + ch * wlen;
                    let w_row = &cw.weight[w_start..w_start + wlen];
                    raw[ch] = cw.bias[kb_base + ch] + dot_f32(w_row, window);
                }
                let out_start = t * KF + dst_col;
                let dst = &mut glu[out_start..out_start + F];
                for fe in 0..F {
                    dst[fe] = raw[fe] / (1.0 + (-raw[F + fe]).exp());
                }
            }
        }
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Register-tiled matrix multiply `out = relu(x @ W^T + b) [+ residual]`.
#[allow(clippy::too_many_arguments)]
fn tiled_linear_relu(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    seq_len: usize,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
    residual: Option<&[f32]>,
) {
    let mut t0 = 0;
    while t0 < seq_len {
        let tn = TILE.min(seq_len - t0);
        for o in 0..out_dim {
            let wrow = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc0 = [0.0f32; TILE];
            let mut acc1 = [0.0f32; TILE];
            let mut acc2 = [0.0f32; TILE];
            let mut acc3 = [0.0f32; TILE];

            let mut c = 0;
            if tn == TILE {
                let x0 = &x[t0 * in_dim..(t0 + 1) * in_dim];
                let x1 = &x[(t0 + 1) * in_dim..(t0 + 2) * in_dim];
                let x2 = &x[(t0 + 2) * in_dim..(t0 + 3) * in_dim];
                let x3 = &x[(t0 + 3) * in_dim..(t0 + 4) * in_dim];
                while c + 4 <= in_dim {
                    let w0 = wrow[c];
                    let w1 = wrow[c + 1];
                    let w2 = wrow[c + 2];
                    let w3 = wrow[c + 3];

                    acc0[0] += w0 * x0[c];
                    acc1[0] += w1 * x0[c + 1];
                    acc2[0] += w2 * x0[c + 2];
                    acc3[0] += w3 * x0[c + 3];

                    acc0[1] += w0 * x1[c];
                    acc1[1] += w1 * x1[c + 1];
                    acc2[1] += w2 * x1[c + 2];
                    acc3[1] += w3 * x1[c + 3];

                    acc0[2] += w0 * x2[c];
                    acc1[2] += w1 * x2[c + 1];
                    acc2[2] += w2 * x2[c + 2];
                    acc3[2] += w3 * x2[c + 3];

                    acc0[3] += w0 * x3[c];
                    acc1[3] += w1 * x3[c + 1];
                    acc2[3] += w2 * x3[c + 2];
                    acc3[3] += w3 * x3[c + 3];
                    c += 4;
                }
                while c < in_dim {
                    let w0 = wrow[c];
                    acc0[0] += w0 * x0[c];
                    acc0[1] += w0 * x1[c];
                    acc0[2] += w0 * x2[c];
                    acc0[3] += w0 * x3[c];
                    c += 1;
                }
            } else {
                while c + 4 <= in_dim {
                    let w0 = wrow[c];
                    let w1 = wrow[c + 1];
                    let w2 = wrow[c + 2];
                    let w3 = wrow[c + 3];
                    for i in 0..tn {
                        let xr = &x[(t0 + i) * in_dim..(t0 + i + 1) * in_dim];
                        acc0[i] += w0 * xr[c];
                        acc1[i] += w1 * xr[c + 1];
                        acc2[i] += w2 * xr[c + 2];
                        acc3[i] += w3 * xr[c + 3];
                    }
                    c += 4;
                }
                while c < in_dim {
                    let w0 = wrow[c];
                    for i in 0..tn {
                        acc0[i] += w0 * x[(t0 + i) * in_dim + c];
                    }
                    c += 1;
                }
            }

            let bias = b[o];
            for i in 0..tn {
                let mut v = bias + ((acc0[i] + acc1[i]) + (acc2[i] + acc3[i]));
                if v < 0.0 {
                    v = 0.0;
                }
                let idx = (t0 + i) * out_dim + o;
                out[idx] = match residual {
                    Some(res) => v + res[idx],
                    None => v,
                };
            }
        }
        t0 += TILE;
    }
}

trait TensorSource {
    fn remaining(&self) -> u64;
    fn read_exact_bytes(&mut self, dst: &mut [u8], label: &str) -> SirenResult<()>;
    fn read_f32_vec(&mut self, expected: &[usize], label: &str) -> SirenResult<Vec<f32>>;
    fn read_conv_repacked(
        &mut self,
        oc: usize,
        ic: usize,
        k: usize,
        label: &str,
    ) -> SirenResult<Vec<f32>>;
}

fn read_header_from<S: TensorSource + ?Sized>(
    src: &mut S,
    expected_ndims: usize,
    label: &str,
) -> SirenResult<Vec<usize>> {
    if src.remaining() < 8 {
        return Err(SirenError::model_invalid(format!(
            "truncated tensor header (num_dims) for {label}"
        )));
    }
    let mut nd_buf = [0u8; 8];
    src.read_exact_bytes(&mut nd_buf, label)?;
    let ndims = i64::from_le_bytes(nd_buf);
    if ndims < 0 || ndims as usize != expected_ndims {
        return Err(SirenError::model_invalid(format!(
            "unexpected rank for {label}: got {ndims}, expected {expected_ndims}"
        )));
    }
    let header_bytes = (expected_ndims as u64).saturating_mul(8);
    if src.remaining() < header_bytes {
        return Err(SirenError::model_invalid(format!(
            "truncated tensor header (dims) for {label}"
        )));
    }
    let mut dims = Vec::with_capacity(expected_ndims);
    for _ in 0..expected_ndims {
        let mut d_buf = [0u8; 8];
        src.read_exact_bytes(&mut d_buf, label)?;
        let d = i64::from_le_bytes(d_buf);
        if d < 0 {
            return Err(SirenError::model_invalid(format!(
                "negative dimension {d} in tensor {label}"
            )));
        }
        dims.push(d as usize);
    }
    Ok(dims)
}

fn checked_byte_len(dims: &[usize], label: &str) -> SirenResult<(usize, u64)> {
    let mut elems = 1usize;
    for &d in dims {
        elems = elems.checked_mul(d).ok_or_else(|| {
            SirenError::model_invalid(format!("tensor element count overflow for {label}"))
        })?;
    }
    let bytes = (elems as u64).checked_mul(4).ok_or_else(|| {
        SirenError::model_invalid(format!("tensor byte size overflow for {label}"))
    })?;
    Ok((elems, bytes))
}

struct SliceTensorSource<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl TensorSource for SliceTensorSource<'_> {
    fn remaining(&self) -> u64 {
        self.bytes.len().saturating_sub(self.pos) as u64
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], label: &str) -> SirenResult<()> {
        let end = self
            .pos
            .checked_add(dst.len())
            .ok_or_else(|| SirenError::model_invalid(format!("offset overflow reading {label}")))?;
        let slice = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| SirenError::model_invalid(format!("truncated data reading {label}")))?;
        dst.copy_from_slice(slice);
        self.pos = end;
        Ok(())
    }

    fn read_f32_vec(&mut self, expected: &[usize], label: &str) -> SirenResult<Vec<f32>> {
        let dims = read_header_from(self, expected.len(), label)?;
        if dims.as_slice() != expected {
            return Err(SirenError::model_invalid(format!(
                "unexpected shape for {label}: got {dims:?}, expected {expected:?}"
            )));
        }
        let (elems, byte_len) = checked_byte_len(&dims, label)?;
        if self.remaining() < byte_len {
            return Err(SirenError::model_invalid(format!(
                "truncated tensor payload for {label}"
            )));
        }
        let end = self.pos + byte_len as usize;
        let payload = &self.bytes[self.pos..end];
        let mut out = Vec::with_capacity(elems);
        for &chunk in payload.as_chunks::<4>().0 {
            let v = f32::from_le_bytes(chunk);
            if !v.is_finite() {
                return Err(SirenError::model_invalid(format!(
                    "non-finite f32 weight in {label}"
                )));
            }
            out.push(v);
        }
        self.pos = end;
        Ok(out)
    }

    fn read_conv_repacked(
        &mut self,
        oc: usize,
        ic: usize,
        k: usize,
        label: &str,
    ) -> SirenResult<Vec<f32>> {
        let dims = read_header_from(self, 3, label)?;
        if dims.as_slice() != [oc, ic, k] {
            return Err(SirenError::model_invalid(format!(
                "unexpected shape for {label}: got {dims:?}, expected [{oc}, {ic}, {k}]"
            )));
        }
        let (elems, byte_len) = checked_byte_len(&dims, label)?;
        if self.remaining() < byte_len {
            return Err(SirenError::model_invalid(format!(
                "truncated tensor payload for {label}"
            )));
        }
        let end = self.pos + byte_len as usize;
        let payload = &self.bytes[self.pos..end];
        let mut out = vec![0.0f32; elems];
        repack_conv_bytes(payload, oc, ic, k, &mut out, label)?;
        self.pos = end;
        Ok(out)
    }
}

struct FileTensorSource<'a> {
    file: &'a mut File,
    pos: u64,
    file_len: u64,
    raw_buf: Vec<u8>,
}

impl TensorSource for FileTensorSource<'_> {
    fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.pos)
    }

    fn read_exact_bytes(&mut self, dst: &mut [u8], label: &str) -> SirenResult<()> {
        self.file
            .read_exact(dst)
            .map_err(|e| SirenError::model_invalid(format!("failed reading {label}: {e}")))?;
        self.pos = self.pos.saturating_add(dst.len() as u64);
        Ok(())
    }

    fn read_f32_vec(&mut self, expected: &[usize], label: &str) -> SirenResult<Vec<f32>> {
        let dims = read_header_from(self, expected.len(), label)?;
        if dims.as_slice() != expected {
            return Err(SirenError::model_invalid(format!(
                "unexpected shape for {label}: got {dims:?}, expected {expected:?}"
            )));
        }
        let (elems, byte_len) = checked_byte_len(&dims, label)?;
        if self.remaining() < byte_len {
            return Err(SirenError::model_invalid(format!(
                "truncated tensor payload for {label}"
            )));
        }
        let mut out = Vec::with_capacity(elems);
        let chunk_bytes = 64 * 1024;
        if self.raw_buf.len() < chunk_bytes {
            self.raw_buf.resize(chunk_bytes, 0);
        }
        let mut left = byte_len as usize;
        while left > 0 {
            let take = left.min(chunk_bytes);
            self.file
                .read_exact(&mut self.raw_buf[..take])
                .map_err(|e| SirenError::model_invalid(format!("failed reading {label}: {e}")))?;
            for &chunk in self.raw_buf[..take].as_chunks::<4>().0 {
                let v = f32::from_le_bytes(chunk);
                if !v.is_finite() {
                    return Err(SirenError::model_invalid(format!(
                        "non-finite f32 weight in {label}"
                    )));
                }
                out.push(v);
            }
            left -= take;
        }
        self.pos = self.pos.saturating_add(byte_len);
        Ok(out)
    }

    fn read_conv_repacked(
        &mut self,
        oc: usize,
        ic: usize,
        k: usize,
        label: &str,
    ) -> SirenResult<Vec<f32>> {
        let dims = read_header_from(self, 3, label)?;
        if dims.as_slice() != [oc, ic, k] {
            return Err(SirenError::model_invalid(format!(
                "unexpected shape for {label}: got {dims:?}, expected [{oc}, {ic}, {k}]"
            )));
        }
        let (elems, byte_len) = checked_byte_len(&dims, label)?;
        if self.remaining() < byte_len {
            return Err(SirenError::model_invalid(format!(
                "truncated tensor payload for {label}"
            )));
        }
        // Stream one output channel at a time (a few hundred bytes) to avoid holding
        // an unrepacked duplicate buffer in memory.
        let ch_elems = ic.saturating_mul(k);
        let ch_bytes = ch_elems.saturating_mul(4);
        if self.raw_buf.len() < ch_bytes {
            self.raw_buf.resize(ch_bytes, 0);
        }
        let mut out = vec![0.0f32; elems];
        for o in 0..oc {
            self.file
                .read_exact(&mut self.raw_buf[..ch_bytes])
                .map_err(|e| SirenError::model_invalid(format!("failed reading {label}: {e}")))?;
            let dst = &mut out[o * ch_elems..(o + 1) * ch_elems];
            for c in 0..ic {
                for j in 0..k {
                    let s = (c * k + j) * 4;
                    let v = f32::from_le_bytes([
                        self.raw_buf[s],
                        self.raw_buf[s + 1],
                        self.raw_buf[s + 2],
                        self.raw_buf[s + 3],
                    ]);
                    if !v.is_finite() {
                        return Err(SirenError::model_invalid(format!(
                            "non-finite f32 weight in {label}"
                        )));
                    }
                    dst[j * ic + c] = v;
                }
            }
        }
        self.pos = self.pos.saturating_add(byte_len);
        Ok(out)
    }
}

fn repack_conv_bytes(
    payload: &[u8],
    oc: usize,
    ic: usize,
    k: usize,
    out: &mut [f32],
    label: &str,
) -> SirenResult<()> {
    let ch_elems = ic * k;
    for o in 0..oc {
        let dst = &mut out[o * ch_elems..(o + 1) * ch_elems];
        let base = o * ch_elems;
        for c in 0..ic {
            for j in 0..k {
                let s = (base + c * k + j) * 4;
                let v = f32::from_le_bytes([
                    payload[s],
                    payload[s + 1],
                    payload[s + 2],
                    payload[s + 3],
                ]);
                if !v.is_finite() {
                    return Err(SirenError::model_invalid(format!(
                        "non-finite f32 weight in {label}"
                    )));
                }
                dst[j * ic + c] = v;
            }
        }
    }
    Ok(())
}

fn load_from_source<S: TensorSource>(src: &mut S) -> SirenResult<ProtophoneModel> {
    // 1. Embedding + 1 trailing zero row for OOV tokens.
    let emb_dims = read_header_from(src, 2, "embedding.weight")?;
    let raw_vocab = emb_dims[0];
    let embed_dim = emb_dims[1];
    if raw_vocab == 0 || raw_vocab > MAX_VOCAB_SIZE {
        return Err(SirenError::model_invalid(format!(
            "invalid embedding vocab_size {raw_vocab}"
        )));
    }
    if embed_dim == 0 || embed_dim > MAX_EMBED_DIM {
        return Err(SirenError::model_invalid(format!(
            "invalid embedding embed_dim {embed_dim}"
        )));
    }
    let (raw_elems, emb_bytes) = checked_byte_len(&emb_dims, "embedding.weight")?;
    if src.remaining() < emb_bytes {
        return Err(SirenError::model_invalid(
            "truncated tensor payload for embedding.weight",
        ));
    }
    let mut raw_emb_bytes = vec![0u8; emb_bytes as usize];
    src.read_exact_bytes(&mut raw_emb_bytes, "embedding.weight")?;
    let vocab_size = raw_vocab + 1;
    let mut embedding = Vec::with_capacity(vocab_size * embed_dim);
    for &chunk in raw_emb_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(SirenError::model_invalid(
                "non-finite f32 weight in embedding.weight",
            ));
        }
        embedding.push(v);
    }
    debug_assert_eq!(embedding.len(), raw_elems);
    embedding.resize(vocab_size * embed_dim, 0.0);
    drop(raw_emb_bytes);

    // 2-4. Multi-kernel convolutions, repacked on load.
    let conv3 = ConvWeights {
        weight: src.read_conv_repacked(CONV3_OUT, embed_dim, 3, "conv3.weight")?,
        bias: src.read_f32_vec(&[CONV3_OUT], "conv3.bias")?,
    };
    let conv5 = ConvWeights {
        weight: src.read_conv_repacked(CONV5_OUT, embed_dim, 5, "conv5.weight")?,
        bias: src.read_f32_vec(&[CONV5_OUT], "conv5.bias")?,
    };
    let conv7 = ConvWeights {
        weight: src.read_conv_repacked(CONV7_OUT, embed_dim, 7, "conv7.weight")?,
        bias: src.read_f32_vec(&[CONV7_OUT], "conv7.bias")?,
    };

    // 5. Kernel mixer.
    let mixer = LinearWeights {
        weight: src.read_f32_vec(&[L, KF], "kernel_mixer.weight")?,
        bias: src.read_f32_vec(&[L], "kernel_mixer.bias")?,
    };

    // 6-9. ShiftMLP layers.
    let s0 = LinearWeights {
        weight: src.read_f32_vec(&[L, L], "shift_mlp.layer0.weight")?,
        bias: src.read_f32_vec(&[L], "shift_mlp.layer0.bias")?,
    };
    let s1 = LinearWeights {
        weight: src.read_f32_vec(&[L, L], "shift_mlp.layer1.weight")?,
        bias: src.read_f32_vec(&[L], "shift_mlp.layer1.bias")?,
    };
    let s2 = LinearWeights {
        weight: src.read_f32_vec(&[L, L], "shift_mlp.layer2.weight")?,
        bias: src.read_f32_vec(&[L], "shift_mlp.layer2.bias")?,
    };
    let s3 = LinearWeights {
        weight: src.read_f32_vec(&[L, L], "shift_mlp.layer3.weight")?,
        bias: src.read_f32_vec(&[L], "shift_mlp.layer3.bias")?,
    };

    // 10. CTC projection.
    let ctc_proj = LinearWeights {
        weight: src.read_f32_vec(&[NUM_PHONEMES, L], "ctc_proj.weight")?,
        bias: src.read_f32_vec(&[NUM_PHONEMES], "ctc_proj.bias")?,
    };

    if src.remaining() != 0 {
        return Err(SirenError::model_invalid(format!(
            "G2P model has {} trailing byte(s)",
            src.remaining()
        )));
    }

    Ok(ProtophoneModel {
        vocab_size,
        embed_dim,
        embedding,
        conv3,
        conv5,
        conv7,
        mixer,
        shift_mlp: [s0, s1, s2, s3],
        ctc_proj,
    })
}

fn read_header_seek(
    file: &mut File,
    pos: &mut u64,
    file_len: u64,
    expected_ndims: usize,
    label: &str,
) -> SirenResult<Vec<usize>> {
    if file_len.saturating_sub(*pos) < 8 {
        return Err(SirenError::model_invalid(format!(
            "truncated tensor header (num_dims) for {label}"
        )));
    }
    let mut nd_buf = [0u8; 8];
    file.read_exact(&mut nd_buf).map_err(|e| {
        SirenError::model_invalid(format!("failed reading header for {label}: {e}"))
    })?;
    *pos = pos.saturating_add(8);

    let ndims = i64::from_le_bytes(nd_buf);
    if ndims < 0 || ndims as usize != expected_ndims {
        return Err(SirenError::model_invalid(format!(
            "unexpected rank for {label}: got {ndims}, expected {expected_ndims}"
        )));
    }
    let dims_bytes = (expected_ndims as u64).saturating_mul(8);
    if file_len.saturating_sub(*pos) < dims_bytes {
        return Err(SirenError::model_invalid(format!(
            "truncated tensor header (dims) for {label}"
        )));
    }
    let mut dims = Vec::with_capacity(expected_ndims);
    for _ in 0..expected_ndims {
        let mut d_buf = [0u8; 8];
        file.read_exact(&mut d_buf).map_err(|e| {
            SirenError::model_invalid(format!("failed reading dims for {label}: {e}"))
        })?;
        *pos = pos.saturating_add(8);
        let d = i64::from_le_bytes(d_buf);
        if d < 0 {
            return Err(SirenError::model_invalid(format!(
                "negative dimension {d} in tensor {label}"
            )));
        }
        dims.push(d as usize);
    }
    Ok(dims)
}

fn skip_f32_payload(
    file: &mut File,
    pos: &mut u64,
    file_len: u64,
    dims: &[usize],
    label: &str,
) -> SirenResult<()> {
    let (_, byte_len) = checked_byte_len(dims, label)?;
    if file_len.saturating_sub(*pos) < byte_len {
        return Err(SirenError::model_invalid(format!(
            "truncated tensor payload for {label}"
        )));
    }
    let next_pos = pos.checked_add(byte_len).ok_or_else(|| {
        SirenError::model_invalid(format!("offset overflow seeking past {label}"))
    })?;
    file.seek(SeekFrom::Start(next_pos))
        .map_err(|e| SirenError::model_invalid(format!("failed seeking past {label}: {e}")))?;
    *pos = next_pos;
    Ok(())
}

/// Default grapheme-to-token table matching Phonemis `DEFAULT_CHAR_TO_TOKEN`.
#[inline]
pub(crate) fn char_to_token(c: char) -> Option<usize> {
    let id = match c {
        '\'' => 1,
        'a' => 2,
        'b' => 3,
        'c' => 4,
        'd' => 5,
        'e' => 6,
        'f' => 7,
        'g' => 8,
        'h' => 9,
        'i' => 10,
        'j' => 11,
        'k' => 12,
        'l' => 13,
        'm' => 14,
        'n' => 15,
        'o' => 16,
        'p' => 17,
        'q' => 18,
        'r' => 19,
        's' => 20,
        't' => 21,
        'u' => 22,
        'v' => 23,
        'w' => 24,
        'x' => 25,
        'y' => 26,
        'z' => 27,
        'ß' => 28,
        'à' => 29,
        'á' => 30,
        'â' => 31,
        'ã' => 32,
        'ä' => 33,
        'å' => 34,
        'æ' => 35,
        'ç' => 36,
        'è' => 37,
        'é' => 38,
        'ê' => 39,
        'ë' => 40,
        'ì' => 41,
        'í' => 42,
        'î' => 43,
        'ï' => 44,
        'ð' => 45,
        'ñ' => 46,
        'ò' => 47,
        'ó' => 48,
        'ô' => 49,
        'õ' => 50,
        'ö' => 51,
        'ø' => 52,
        'ù' => 53,
        'ú' => 54,
        'û' => 55,
        'ü' => 56,
        'ý' => 57,
        'þ' => 58,
        'ÿ' => 59,
        'ā' => 60,
        'ă' => 61,
        'ą' => 62,
        'ć' => 63,
        'ĉ' => 64,
        'ċ' => 65,
        'č' => 66,
        'ď' => 67,
        'đ' => 68,
        'ē' => 69,
        'ĕ' => 70,
        'ė' => 71,
        'ę' => 72,
        'ě' => 73,
        'ĝ' => 74,
        'ğ' => 75,
        'ġ' => 76,
        'ģ' => 77,
        'ħ' => 78,
        'ĩ' => 79,
        'ī' => 80,
        'ĭ' => 81,
        'į' => 82,
        'ı' => 83,
        'ĵ' => 84,
        'ķ' => 85,
        'ĺ' => 86,
        'ļ' => 87,
        'ľ' => 88,
        'ł' => 89,
        'ń' => 90,
        'ņ' => 91,
        'ň' => 92,
        'ŋ' => 93,
        'ō' => 94,
        'ŏ' => 95,
        'ő' => 96,
        'œ' => 97,
        'ŗ' => 98,
        'ř' => 99,
        'ś' => 100,
        'ş' => 101,
        'š' => 102,
        'ţ' => 103,
        'ť' => 104,
        'ũ' => 105,
        'ū' => 106,
        'ŭ' => 107,
        'ů' => 108,
        'ű' => 109,
        'ų' => 110,
        'ŵ' => 111,
        'ŷ' => 112,
        'ź' => 113,
        'ż' => 114,
        'ž' => 115,
        'ƅ' => 116,
        'ƒ' => 117,
        'ƚ' => 118,
        'ơ' => 119,
        'ƭ' => 120,
        'ư' => 121,
        'ƿ' => 122,
        'ǎ' => 123,
        'ǐ' => 124,
        'ǒ' => 125,
        'ǔ' => 126,
        'ǘ' => 127,
        'ǝ' => 128,
        'ǣ' => 129,
        'ǧ' => 130,
        'ǫ' => 131,
        'ǭ' => 132,
        'ǰ' => 133,
        'ǵ' => 134,
        'ș' => 135,
        'ț' => 136,
        'ȝ' => 137,
        'ȟ' => 138,
        'ȧ' => 139,
        'ȯ' => 140,
        'ȳ' => 141,
        'ḍ' => 142,
        'ḏ' => 143,
        _ => return None,
    };
    Some(id)
}

/// Reverse table of Phonemis `DEFAULT_PHONEME_TO_TOKEN` (ID 0 is CTC blank).
const PHONEME_BY_TOKEN: [Option<char>; NUM_PHONEMES] = [
    None,             // 0: blank
    Some(';'),        // 1
    Some(':'),        // 2
    Some(','),        // 3
    Some('.'),        // 4
    Some('!'),        // 5
    Some('?'),        // 6
    Some('—'),        // 7
    Some('…'),        // 8
    Some('"'),        // 9
    Some('('),        // 10
    Some(')'),        // 11
    Some('“'),        // 12
    Some('”'),        // 13
    Some(' '),        // 14
    Some('\u{0303}'), // 15
    Some('ʣ'),        // 16
    Some('ʥ'),        // 17
    Some('ʦ'),        // 18
    Some('ʨ'),        // 19
    Some('ᵝ'),        // 20
    Some('\u{AB67}'), // 21
    Some('A'),        // 22
    Some('I'),        // 23
    Some('O'),        // 24
    Some('Q'),        // 25
    Some('S'),        // 26
    Some('T'),        // 27
    Some('W'),        // 28
    Some('Y'),        // 29
    Some('ᵊ'),        // 30
    Some('a'),        // 31
    Some('b'),        // 32
    Some('c'),        // 33
    Some('d'),        // 34
    Some('e'),        // 35
    Some('f'),        // 36
    Some('h'),        // 37
    Some('i'),        // 38
    Some('j'),        // 39
    Some('k'),        // 40
    Some('l'),        // 41
    Some('m'),        // 42
    Some('n'),        // 43
    Some('o'),        // 44
    Some('p'),        // 45
    Some('q'),        // 46
    Some('r'),        // 47
    Some('s'),        // 48
    Some('t'),        // 49
    Some('u'),        // 50
    Some('v'),        // 51
    Some('w'),        // 52
    Some('x'),        // 53
    Some('y'),        // 54
    Some('z'),        // 55
    Some('ɑ'),        // 56
    Some('ɐ'),        // 57
    Some('ɒ'),        // 58
    Some('æ'),        // 59
    Some('β'),        // 60
    Some('ɔ'),        // 61
    Some('ɕ'),        // 62
    Some('ç'),        // 63
    Some('ɖ'),        // 64
    Some('ð'),        // 65
    Some('ʤ'),        // 66
    Some('ə'),        // 67
    Some('ɚ'),        // 68
    Some('ɛ'),        // 69
    Some('ɜ'),        // 70
    Some('ɟ'),        // 71
    Some('ɡ'),        // 72
    Some('ɥ'),        // 73
    Some('ɨ'),        // 74
    Some('ɪ'),        // 75
    Some('ʝ'),        // 76
    Some('ɯ'),        // 77
    Some('ɰ'),        // 78
    Some('ŋ'),        // 79
    Some('ɳ'),        // 80
    Some('ɲ'),        // 81
    Some('ɴ'),        // 82
    Some('ø'),        // 83
    Some('ɸ'),        // 84
    Some('θ'),        // 85
    Some('œ'),        // 86
    Some('ɹ'),        // 87
    Some('ɾ'),        // 88
    Some('ɻ'),        // 89
    Some('ʁ'),        // 90
    Some('ɽ'),        // 91
    Some('ʂ'),        // 92
    Some('ʃ'),        // 93
    Some('ʈ'),        // 94
    Some('ʧ'),        // 95
    Some('ʊ'),        // 96
    Some('ʋ'),        // 97
    Some('ʌ'),        // 98
    Some('ɣ'),        // 99
    Some('ɤ'),        // 100
    Some('χ'),        // 101
    Some('ʎ'),        // 102
    Some('ʒ'),        // 103
    Some('ʔ'),        // 104
    Some('ˈ'),        // 105
    Some('ˌ'),        // 106
    Some('ː'),        // 107
    Some('ʰ'),        // 108
    Some('ʲ'),        // 109
    Some('↓'),        // 110
    Some('→'),        // 111
    Some('↗'),        // 112
    Some('↘'),        // 113
    Some('ᵻ'),        // 114
    Some('ʑ'),        // 115
];
