//! General causal Transformer with KV cache, head-major attention, and
//! reusable scratch buffers.
//!
//! Supports LayerNorm/RMSNorm, Normal/NeoX RoPE, GELU(erf/tanh)/SwiGLU FFN,
//! GQA, optional QKV/O biases, optional QK head RMSNorm, optional LayerScale,
//! and unbounded or sliding-window KV caches with zero allocations on the
//! steady-state decode path.

use std::sync::RwLock;

use siren_core::error::{SirenError, SirenResult};
use siren_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

use crate::activations::{apply_rope_normal_inplace, fill_rope_tables_range, gelu_erf_inplace};
use crate::kernels::{
    QuantizedMatrix, apply_rope_neox_inplace, linear_bf16, linear_f16, linear_f32,
    linear_q8_0_prequant, quantize_matrix_q8_0, rms_norm_heads_inplace, rms_norm_inplace,
    rms_norm_rows, silu_inplace, softmax_inplace,
};
use crate::ops::{gelu_tanh_inplace, layer_norm_f32, layer_norm_inplace};
use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only dereference disjoint index ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);

// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

// ============================================================================
// Attention vector helpers (plain + SIMD)
// ============================================================================

#[inline]
fn dot_f32_plain(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn axpy_f32_plain(acc: &mut [f32], v: &[f32], w: f32) {
    for (o, &x) in acc.iter_mut().zip(v.iter()) {
        *o += w * x;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees `a` and `b` are readable for `n` f32 elements.
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        let a0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        // SAFETY: `i + 16 <= n`.
        let b0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        // SAFETY: `i + 16 <= n`.
        let a1 = unsafe { _mm256_loadu_ps(a.add(i + 8)) };
        // SAFETY: `i + 16 <= n`.
        let b1 = unsafe { _mm256_loadu_ps(b.add(i + 8)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let a0 = unsafe { _mm256_loadu_ps(a.add(i)) };
        // SAFETY: `i + 8 <= n`.
        let b0 = unsafe { _mm256_loadu_ps(b.add(i)) };
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let s256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps(s256, 1);
    let mut s128 = _mm_add_ps(_mm256_castps256_ps128(s256), hi);
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    let mut sum = _mm_cvtss_f32(s128);
    while i < n {
        // SAFETY: `i < n`.
        sum += unsafe { *a.add(i) * *b.add(i) };
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and guarantees `acc` is uniquely writable and `v` is readable for `n` f32 elements.
unsafe fn axpy_f32_avx2(acc: *mut f32, v: *const f32, w: f32, n: usize) {
    use std::arch::x86_64::*;
    let vw = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n`.
        let a0 = unsafe { _mm256_loadu_ps(acc.add(i)) };
        // SAFETY: `i + 16 <= n`.
        let v0 = unsafe { _mm256_loadu_ps(v.add(i)) };
        // SAFETY: `i + 16 <= n`.
        let a1 = unsafe { _mm256_loadu_ps(acc.add(i + 8)) };
        // SAFETY: `i + 16 <= n`.
        let v1 = unsafe { _mm256_loadu_ps(v.add(i + 8)) };
        // SAFETY: `i + 16 <= n`.
        unsafe { _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, v0, a0)) };
        // SAFETY: `i + 16 <= n`.
        unsafe { _mm256_storeu_ps(acc.add(i + 8), _mm256_fmadd_ps(vw, v1, a1)) };
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`.
        let a0 = unsafe { _mm256_loadu_ps(acc.add(i)) };
        // SAFETY: `i + 8 <= n`.
        let v0 = unsafe { _mm256_loadu_ps(v.add(i)) };
        // SAFETY: `i + 8 <= n`.
        unsafe { _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(vw, v0, a0)) };
        i += 8;
    }
    while i < n {
        // SAFETY: `i < n`.
        unsafe { *acc.add(i) += w * *v.add(i) };
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64; caller guarantees `a` and `b` are readable for `n` f32 elements.
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed slice bounds.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            i += 8;
        }
        while i + 4 <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64; caller guarantees `acc` is uniquely writable and `v` is readable for `n` f32 elements.
unsafe fn axpy_f32_neon(acc: *mut f32, v: *const f32, w: f32, n: usize) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed slice bounds.
    unsafe {
        let vw = vdupq_n_f32(w);
        let mut i = 0usize;
        while i + 8 <= n {
            let a0 = vld1q_f32(acc.add(i));
            let v0 = vld1q_f32(v.add(i));
            let a1 = vld1q_f32(acc.add(i + 4));
            let v1 = vld1q_f32(v.add(i + 4));
            vst1q_f32(acc.add(i), vfmaq_f32(a0, vw, v0));
            vst1q_f32(acc.add(i + 4), vfmaq_f32(a1, vw, v1));
            i += 8;
        }
        while i + 4 <= n {
            let a0 = vld1q_f32(acc.add(i));
            let v0 = vld1q_f32(v.add(i));
            vst1q_f32(acc.add(i), vfmaq_f32(a0, vw, v0));
            i += 4;
        }
        while i < n {
            *acc.add(i) += w * *v.add(i);
            i += 1;
        }
    }
}

/// Plain scalar single-head attention over contiguous `[kv_len, head_dim]` K/V.
pub fn causal_attention_head_plain(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert!(q.len() >= head_dim, "q buffer too short");
    assert!(out.len() >= head_dim, "out buffer too short");
    let kv_elems = kv_len
        .checked_mul(head_dim)
        .expect("causal_attention_head_plain size overflow");
    assert!(k.len() >= kv_elems, "k buffer too short");
    assert!(v.len() >= kv_elems, "v buffer too short");
    assert!(scores.len() >= kv_len, "scores buffer too short");

    out[..head_dim].fill(0.0);
    if kv_len == 0 || head_dim == 0 {
        return;
    }

    let q_slice = &q[..head_dim];
    let s = &mut scores[..kv_len];
    let mut max_v = f32::NEG_INFINITY;
    for j in 0..kv_len {
        let kj = &k[j * head_dim..(j + 1) * head_dim];
        let val = dot_f32_plain(q_slice, kj) * scale;
        s[j] = val;
        if val > max_v {
            max_v = val;
        }
    }
    let mut sum = 0.0f32;
    for sv in s.iter_mut() {
        let e = (*sv - max_v).exp();
        *sv = e;
        sum += e;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for sv in s.iter_mut() {
        *sv *= inv;
    }
    let o = &mut out[..head_dim];
    for (j, &wj) in s.iter().enumerate() {
        let vj = &v[j * head_dim..(j + 1) * head_dim];
        axpy_f32_plain(o, vj, wj);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2+FMA and validates slice bounds for `q`, `k0`/`v0`/`len0`,
// `k1`/`v1`/`len1`, `scores`, and `out`.
unsafe fn attention_two_seg_avx2(
    q: *const f32,
    k0: *const f32,
    v0: *const f32,
    len0: usize,
    k1: *const f32,
    v1: *const f32,
    len1: usize,
    head_dim: usize,
    scale: f32,
    scores: *mut f32,
    out: *mut f32,
) {
    for j in 0..len0 {
        // SAFETY: Caller validated bounds; `j < len0`.
        let d = unsafe { dot_f32_avx2(q, k0.add(j * head_dim), head_dim) };
        // SAFETY: `j < len0 <= len0 + len1`.
        unsafe { *scores.add(j) = d * scale };
    }
    for j in 0..len1 {
        // SAFETY: Caller validated bounds; `j < len1`.
        let d = unsafe { dot_f32_avx2(q, k1.add(j * head_dim), head_dim) };
        // SAFETY: `len0 + j < len0 + len1`.
        unsafe { *scores.add(len0 + j) = d * scale };
    }
    let total = len0 + len1;
    // SAFETY: `scores` covers `total` uniquely writable elements.
    let s_slice = unsafe { std::slice::from_raw_parts_mut(scores, total) };
    softmax_inplace(s_slice);

    for j in 0..len0 {
        // SAFETY: `j < len0`.
        let w = unsafe { *scores.add(j) };
        if w != 0.0 {
            // SAFETY: Caller validated bounds; `j < len0`.
            unsafe { axpy_f32_avx2(out, v0.add(j * head_dim), w, head_dim) };
        }
    }
    for j in 0..len1 {
        // SAFETY: `len0 + j < total`.
        let w = unsafe { *scores.add(len0 + j) };
        if w != 0.0 {
            // SAFETY: Caller validated bounds; `j < len1`.
            unsafe { axpy_f32_avx2(out, v1.add(j * head_dim), w, head_dim) };
        }
    }
}

#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64; caller validates all slice bounds.
unsafe fn attention_two_seg_neon(
    q: *const f32,
    k0: *const f32,
    v0: *const f32,
    len0: usize,
    k1: *const f32,
    v1: *const f32,
    len1: usize,
    head_dim: usize,
    scale: f32,
    scores: *mut f32,
    out: *mut f32,
) {
    // SAFETY: Baseline aarch64 NEON with caller-validated slice bounds.
    unsafe {
        for j in 0..len0 {
            let d = dot_f32_neon(q, k0.add(j * head_dim), head_dim);
            *scores.add(j) = d * scale;
        }
        for j in 0..len1 {
            let d = dot_f32_neon(q, k1.add(j * head_dim), head_dim);
            *scores.add(len0 + j) = d * scale;
        }
        let total = len0 + len1;
        let s_slice = std::slice::from_raw_parts_mut(scores, total);
        softmax_inplace(s_slice);

        for j in 0..len0 {
            let w = *scores.add(j);
            if w != 0.0 {
                axpy_f32_neon(out, v0.add(j * head_dim), w, head_dim);
            }
        }
        for j in 0..len1 {
            let w = *scores.add(len0 + j);
            if w != 0.0 {
                axpy_f32_neon(out, v1.add(j * head_dim), w, head_dim);
            }
        }
    }
}

fn causal_attention_head_two_seg(
    q: &[f32],
    k0: &[f32],
    v0: &[f32],
    len0: usize,
    k1: &[f32],
    v1: &[f32],
    len1: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
    #[cfg(target_arch = "x86_64")] use_avx2_fma: bool,
) {
    let total = len0 + len1;
    out[..head_dim].fill(0.0);
    if total == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Runtime check verified AVX2+FMA and all segment bounds were validated by caller.
        unsafe {
            attention_two_seg_avx2(
                q.as_ptr(),
                k0.as_ptr(),
                v0.as_ptr(),
                len0,
                k1.as_ptr(),
                v1.as_ptr(),
                len1,
                head_dim,
                scale,
                scores.as_mut_ptr(),
                out.as_mut_ptr(),
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64 and all segment bounds were validated by caller.
        unsafe {
            attention_two_seg_neon(
                q.as_ptr(),
                k0.as_ptr(),
                v0.as_ptr(),
                len0,
                k1.as_ptr(),
                v1.as_ptr(),
                len1,
                head_dim,
                scale,
                scores.as_mut_ptr(),
                out.as_mut_ptr(),
            );
        }
        return;
    }

    #[allow(unreachable_code)]
    {
        let q_slice = &q[..head_dim];
        let s = &mut scores[..total];
        for j in 0..len0 {
            s[j] = dot_f32_plain(q_slice, &k0[j * head_dim..(j + 1) * head_dim]) * scale;
        }
        for j in 0..len1 {
            s[len0 + j] = dot_f32_plain(q_slice, &k1[j * head_dim..(j + 1) * head_dim]) * scale;
        }
        softmax_inplace(s);
        let o = &mut out[..head_dim];
        for (j, &w) in s[..len0].iter().enumerate() {
            if w != 0.0 {
                axpy_f32_plain(o, &v0[j * head_dim..(j + 1) * head_dim], w);
            }
        }
        for (j, &w) in s[len0..total].iter().enumerate() {
            if w != 0.0 {
                axpy_f32_plain(o, &v1[j * head_dim..(j + 1) * head_dim], w);
            }
        }
    }
}

/// Fast SIMD single-head attention over contiguous `[kv_len, head_dim]` K/V.
pub fn causal_attention_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert!(q.len() >= head_dim, "q buffer too short");
    assert!(out.len() >= head_dim, "out buffer too short");
    let kv_elems = kv_len
        .checked_mul(head_dim)
        .expect("causal_attention_head size overflow");
    assert!(k.len() >= kv_elems, "k buffer too short");
    assert!(v.len() >= kv_elems, "v buffer too short");
    assert!(scores.len() >= kv_len, "scores buffer too short");

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    causal_attention_head_two_seg(
        q,
        k,
        v,
        kv_len,
        &[],
        &[],
        0,
        head_dim,
        scale,
        scores,
        out,
        #[cfg(target_arch = "x86_64")]
        use_avx2_fma,
    );
}

// ============================================================================
// Weights & Configuration Types
// ============================================================================

/// Row-major `[rows, cols]` linear projection weight matrix (`out = x @ W^T`).
#[derive(Clone)]
pub enum WeightMatrix {
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
    F16 {
        data: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        data: Vec<u16>,
        rows: usize,
        cols: usize,
    },
    Q8_0 {
        data: Vec<u8>,
        rows: usize,
        cols: usize,
    },
}

impl WeightMatrix {
    /// Construct a validated `F32` weight matrix of shape `[rows, cols]`.
    pub fn f32(data: Vec<f32>, rows: usize, cols: usize) -> SirenResult<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| SirenError::invalid_use("f32 weight shape overflow"))?;
        if data.len() != expected {
            return Err(SirenError::invalid_use(format!(
                "f32 weight length mismatch: got {}, expected {expected} ({rows}x{cols})",
                data.len()
            )));
        }
        Ok(Self::F32 { data, rows, cols })
    }

    /// Construct a validated `F16` weight matrix of shape `[rows, cols]`.
    pub fn f16(data: Vec<u16>, rows: usize, cols: usize) -> SirenResult<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| SirenError::invalid_use("f16 weight shape overflow"))?;
        if data.len() != expected {
            return Err(SirenError::invalid_use(format!(
                "f16 weight length mismatch: got {}, expected {expected} ({rows}x{cols})",
                data.len()
            )));
        }
        Ok(Self::F16 { data, rows, cols })
    }

    /// Construct a validated `Bf16` weight matrix of shape `[rows, cols]`.
    pub fn bf16(data: Vec<u16>, rows: usize, cols: usize) -> SirenResult<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| SirenError::invalid_use("bf16 weight shape overflow"))?;
        if data.len() != expected {
            return Err(SirenError::invalid_use(format!(
                "bf16 weight length mismatch: got {}, expected {expected} ({rows}x{cols})",
                data.len()
            )));
        }
        Ok(Self::Bf16 { data, rows, cols })
    }

    /// Construct a validated `Q8_0` weight matrix of shape `[rows, cols]`.
    pub fn q8_0(data: Vec<u8>, rows: usize, cols: usize) -> SirenResult<Self> {
        if !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
            return Err(SirenError::invalid_use(format!(
                "q8_0 weight cols ({cols}) must be a multiple of {Q8_0_BLOCK_ELEMS}"
            )));
        }
        let nb = cols / Q8_0_BLOCK_ELEMS;
        let expected = rows
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
            .ok_or_else(|| SirenError::invalid_use("q8_0 weight shape overflow"))?;
        if data.len() != expected {
            return Err(SirenError::invalid_use(format!(
                "q8_0 weight byte length mismatch: got {}, expected {expected} ({rows}x{cols})",
                data.len()
            )));
        }
        Ok(Self::Q8_0 { data, rows, cols })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Q8_0 { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Q8_0 { cols, .. } => *cols,
        }
    }

    #[inline]
    pub fn is_q8_0(&self) -> bool {
        matches!(self, Self::Q8_0 { .. })
    }

    /// Validate internal shape and backing buffer length invariants.
    pub fn validate(&self) -> SirenResult<()> {
        match self {
            Self::F32 { data, rows, cols } => {
                let expected = rows
                    .checked_mul(*cols)
                    .ok_or_else(|| SirenError::invalid_use("f32 weight shape overflow"))?;
                if data.len() != expected {
                    return Err(SirenError::invalid_use(format!(
                        "f32 weight length mismatch: got {}, expected {expected}",
                        data.len()
                    )));
                }
            }
            Self::F16 { data, rows, cols } => {
                let expected = rows
                    .checked_mul(*cols)
                    .ok_or_else(|| SirenError::invalid_use("f16 weight shape overflow"))?;
                if data.len() != expected {
                    return Err(SirenError::invalid_use(format!(
                        "f16 weight length mismatch: got {}, expected {expected}",
                        data.len()
                    )));
                }
            }
            Self::Bf16 { data, rows, cols } => {
                let expected = rows
                    .checked_mul(*cols)
                    .ok_or_else(|| SirenError::invalid_use("bf16 weight shape overflow"))?;
                if data.len() != expected {
                    return Err(SirenError::invalid_use(format!(
                        "bf16 weight length mismatch: got {}, expected {expected}",
                        data.len()
                    )));
                }
            }
            Self::Q8_0 { data, rows, cols } => {
                if !cols.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                    return Err(SirenError::invalid_use(format!(
                        "q8_0 weight cols ({cols}) must be a multiple of {Q8_0_BLOCK_ELEMS}"
                    )));
                }
                let expected = rows
                    .checked_mul(cols / Q8_0_BLOCK_ELEMS)
                    .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
                    .ok_or_else(|| SirenError::invalid_use("q8_0 weight shape overflow"))?;
                if data.len() != expected {
                    return Err(SirenError::invalid_use(format!(
                        "q8_0 weight byte length mismatch: got {}, expected {expected}",
                        data.len()
                    )));
                }
            }
        }
        Ok(())
    }

    fn validate_linear_args(
        &self,
        bias: Option<&[f32]>,
        x_len: usize,
        m: usize,
        out_len: usize,
    ) -> SirenResult<()> {
        let rows = self.rows();
        let cols = self.cols();
        let need_x = m
            .checked_mul(cols)
            .ok_or_else(|| SirenError::invalid_use("linear input size overflow"))?;
        let need_out = m
            .checked_mul(rows)
            .ok_or_else(|| SirenError::invalid_use("linear output size overflow"))?;
        if x_len < need_x {
            return Err(SirenError::invalid_use(format!(
                "linear input too short: got {x_len}, need {need_x}"
            )));
        }
        if out_len < need_out {
            return Err(SirenError::invalid_use(format!(
                "linear output too short: got {out_len}, need {need_out}"
            )));
        }
        if let Some(b) = bias
            && b.len() != rows
        {
            return Err(SirenError::invalid_use(format!(
                "linear bias length mismatch: got {}, expected {rows}",
                b.len()
            )));
        }
        Ok(())
    }

    /// Compute `out[m, rows] = x[m, cols] @ W^T`.
    ///
    /// For `Q8_0` weights, uses a caller-supplied `QuantizedMatrix` scratch
    /// buffer via `linear_prequant` to avoid per-call allocations.
    pub fn linear(&self, pool: &CpuPool, x: &[f32], m: usize, out: &mut [f32]) -> SirenResult<()> {
        let mut scratch = QuantizedMatrix::new();
        self.linear_with_bias_scratch(pool, x, None, m, out, &mut scratch)
    }

    /// Compute `out[m, rows] = x[m, cols] @ W^T + bias[rows]`, reusing `q8_act`
    /// when this matrix is `Q8_0`.
    pub fn linear_with_bias_scratch(
        &self,
        pool: &CpuPool,
        x: &[f32],
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
        q8_act: &mut QuantizedMatrix,
    ) -> SirenResult<()> {
        self.validate_linear_args(bias, x.len(), m, out.len())?;
        let rows = self.rows();
        let cols = self.cols();
        if m == 0 || rows == 0 {
            return Ok(());
        }
        match self {
            Self::F32 { data, .. } => linear_f32(pool, x, data, bias, m, cols, rows, out),
            Self::F16 { data, .. } => linear_f16(pool, x, data, bias, m, cols, rows, out),
            Self::Bf16 { data, .. } => linear_bf16(pool, x, data, bias, m, cols, rows, out),
            Self::Q8_0 { data, .. } => {
                quantize_matrix_q8_0(pool, x, m, cols, q8_act);
                linear_q8_0_prequant(pool, q8_act, data, bias, rows, out);
            }
        }
        Ok(())
    }

    /// Compute `out[m, rows] = xq[m, cols] @ dequant(W)^T` using a pre-quantized
    /// activation buffer (for `Q8_0` weights).
    pub fn linear_prequant(
        &self,
        pool: &CpuPool,
        xq: &QuantizedMatrix,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> SirenResult<()> {
        let Self::Q8_0 { data, rows, cols } = self else {
            return Err(SirenError::invalid_use(
                "linear_prequant requires a Q8_0 WeightMatrix",
            ));
        };
        if xq.k != *cols {
            return Err(SirenError::invalid_use(format!(
                "linear_prequant k mismatch: got {}, expected {cols}",
                xq.k
            )));
        }
        let need_out =
            xq.m.checked_mul(*rows)
                .ok_or_else(|| SirenError::invalid_use("linear_prequant output overflow"))?;
        if out.len() < need_out {
            return Err(SirenError::invalid_use(format!(
                "linear_prequant output too short: got {}, need {need_out}",
                out.len()
            )));
        }
        if let Some(b) = bias
            && b.len() != *rows
        {
            return Err(SirenError::invalid_use(format!(
                "linear_prequant bias mismatch: got {}, expected {rows}",
                b.len()
            )));
        }
        if xq.m == 0 || *rows == 0 {
            return Ok(());
        }
        linear_q8_0_prequant(pool, xq, data, bias, *rows, out);
        Ok(())
    }

    #[inline]
    fn linear_unchecked_scratch(
        &self,
        pool: &CpuPool,
        x: &[f32],
        bias: Option<&[f32]>,
        m: usize,
        out: &mut [f32],
        q8_act: &mut QuantizedMatrix,
    ) {
        let rows = self.rows();
        let cols = self.cols();
        match self {
            Self::F32 { data, .. } => linear_f32(pool, x, data, bias, m, cols, rows, out),
            Self::F16 { data, .. } => linear_f16(pool, x, data, bias, m, cols, rows, out),
            Self::Bf16 { data, .. } => linear_bf16(pool, x, data, bias, m, cols, rows, out),
            Self::Q8_0 { data, .. } => {
                quantize_matrix_q8_0(pool, x, m, cols, q8_act);
                linear_q8_0_prequant(pool, q8_act, data, bias, rows, out);
            }
        }
    }

    #[inline]
    fn linear_prequant_unchecked(
        &self,
        pool: &CpuPool,
        xq: &QuantizedMatrix,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) {
        if let Self::Q8_0 { data, rows, .. } = self {
            linear_q8_0_prequant(pool, xq, data, bias, *rows, out);
        } else {
            debug_assert!(false, "expected Q8_0 weight matrix");
        }
    }
}

/// Normalization weights for pre-norm and final-norm layers.
#[derive(Clone)]
pub enum NormWeights {
    LayerNorm {
        weight: Vec<f32>,
        bias: Vec<f32>,
        eps: f32,
    },
    RmsNorm {
        weight: Vec<f32>,
        eps: f32,
    },
}

impl NormWeights {
    fn validate(&self, dim: usize, label: &str) -> SirenResult<()> {
        match self {
            Self::LayerNorm { weight, bias, eps } => {
                if weight.len() != dim {
                    return Err(SirenError::invalid_use(format!(
                        "{label} weight length mismatch: got {}, expected {dim}",
                        weight.len()
                    )));
                }
                if bias.len() != dim {
                    return Err(SirenError::invalid_use(format!(
                        "{label} bias length mismatch: got {}, expected {dim}",
                        bias.len()
                    )));
                }
                if !eps.is_finite() || *eps < 0.0 {
                    return Err(SirenError::invalid_use(format!(
                        "{label} invalid eps: {eps}"
                    )));
                }
            }
            Self::RmsNorm { weight, eps } => {
                if weight.len() != dim {
                    return Err(SirenError::invalid_use(format!(
                        "{label} weight length mismatch: got {}, expected {dim}",
                        weight.len()
                    )));
                }
                if !eps.is_finite() || *eps < 0.0 {
                    return Err(SirenError::invalid_use(format!(
                        "{label} invalid eps: {eps}"
                    )));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn apply(&self, src: &[f32], rows: usize, dim: usize, dst: &mut [f32]) {
        match self {
            Self::LayerNorm { weight, bias, eps } => {
                layer_norm_f32(src, Some(weight), Some(bias), rows, dim, *eps, dst);
            }
            Self::RmsNorm { weight, eps } => {
                rms_norm_rows(src, weight, *eps, rows, dim, dst);
            }
        }
    }

    #[inline]
    fn apply_inplace(&self, x: &mut [f32], rows: usize, dim: usize) {
        match self {
            Self::LayerNorm { weight, bias, eps } => {
                layer_norm_inplace(x, Some(weight), Some(bias), rows, dim, *eps);
            }
            Self::RmsNorm { weight, eps } => {
                rms_norm_inplace(x, weight, *eps, rows, dim);
            }
        }
    }
}

/// Rotary positional embedding pairing layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeStyle {
    /// Interleaved pairs `(2i, 2i+1)`.
    Normal,
    /// Split halves `(i, i + head_dim/2)`.
    Neox,
}

/// Feed-forward network weights for a single Transformer layer.
#[derive(Clone)]
pub enum FfnWeights {
    Gelu {
        up: WeightMatrix,
        down: WeightMatrix,
        /// `true` = exact erf GELU, `false` = tanh approximation GELU.
        exact_erf: bool,
    },
    SwiGlu {
        gate: WeightMatrix,
        up: WeightMatrix,
        down: WeightMatrix,
    },
}

/// Architecture configuration for a causal [`Transformer`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rope_style: RopeStyle,
    pub sliding_window: Option<usize>,
}

impl TransformerConfig {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    fn validate(&self) -> SirenResult<()> {
        if self.d_model == 0 {
            return Err(SirenError::invalid_use("d_model must be > 0"));
        }
        if self.n_heads == 0 {
            return Err(SirenError::invalid_use("n_heads must be > 0"));
        }
        if self.n_kv_heads == 0 {
            return Err(SirenError::invalid_use("n_kv_heads must be > 0"));
        }
        if self.head_dim == 0 {
            return Err(SirenError::invalid_use("head_dim must be > 0"));
        }
        if self.n_ff == 0 {
            return Err(SirenError::invalid_use("n_ff must be > 0"));
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(SirenError::invalid_use(format!(
                "head_dim ({}) must be even",
                self.head_dim
            )));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(SirenError::invalid_use(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        let expected_d = self
            .n_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| SirenError::invalid_use("n_heads * head_dim overflow"))?;
        if self.d_model != expected_d {
            return Err(SirenError::invalid_use(format!(
                "d_model ({}) must equal n_heads * head_dim ({expected_d})",
                self.d_model
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(SirenError::invalid_use(format!(
                "invalid rope_theta: {}",
                self.rope_theta
            )));
        }
        if let Some(w) = self.sliding_window {
            if w == 0 {
                return Err(SirenError::invalid_use("sliding_window must be > 0"));
            }
            w.checked_mul(self.head_dim)
                .ok_or_else(|| SirenError::invalid_use("sliding_window * head_dim overflow"))?;
        }
        self.max_seq_len
            .checked_mul(self.head_dim)
            .ok_or_else(|| SirenError::invalid_use("max_seq_len * head_dim overflow"))?;
        Ok(())
    }
}

/// Weights for one causal Transformer block.
#[derive(Clone)]
pub struct TransformerLayer {
    pub attn_norm: NormWeights,
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub bo: Option<Vec<f32>>,
    pub q_norm: Option<(Vec<f32>, f32)>,
    pub k_norm: Option<(Vec<f32>, f32)>,
    pub attn_scale: Option<Vec<f32>>,
    pub ffn_norm: NormWeights,
    pub ffn: FfnWeights,
    pub ffn_scale: Option<Vec<f32>>,
}

fn check_matrix_shape(w: &WeightMatrix, rows: usize, cols: usize, label: &str) -> SirenResult<()> {
    w.validate()
        .map_err(|e| SirenError::invalid_use(format!("{label}: {}", e.message)))?;
    if w.rows() != rows || w.cols() != cols {
        return Err(SirenError::invalid_use(format!(
            "{label} shape mismatch: got [{}x{}], expected [{rows}x{cols}]",
            w.rows(),
            w.cols()
        )));
    }
    Ok(())
}

fn check_opt_vec(v: &Option<Vec<f32>>, len: usize, label: &str) -> SirenResult<()> {
    if let Some(vec) = v
        && vec.len() != len
    {
        return Err(SirenError::invalid_use(format!(
            "{label} length mismatch: got {}, expected {len}",
            vec.len()
        )));
    }
    Ok(())
}

fn check_opt_qk_norm(v: &Option<(Vec<f32>, f32)>, head_dim: usize, label: &str) -> SirenResult<()> {
    if let Some((w, eps)) = v {
        if w.len() != head_dim {
            return Err(SirenError::invalid_use(format!(
                "{label} length mismatch: got {}, expected {head_dim}",
                w.len()
            )));
        }
        if !eps.is_finite() || *eps < 0.0 {
            return Err(SirenError::invalid_use(format!(
                "{label} invalid eps: {eps}"
            )));
        }
    }
    Ok(())
}

impl TransformerLayer {
    fn validate(&self, cfg: &TransformerConfig, layer_idx: usize) -> SirenResult<()> {
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let ff = cfg.n_ff;
        self.attn_norm
            .validate(d, &format!("layer {layer_idx} attn_norm"))?;
        check_matrix_shape(&self.wq, d, d, &format!("layer {layer_idx} wq"))?;
        check_matrix_shape(&self.wk, kv, d, &format!("layer {layer_idx} wk"))?;
        check_matrix_shape(&self.wv, kv, d, &format!("layer {layer_idx} wv"))?;
        check_matrix_shape(&self.wo, d, d, &format!("layer {layer_idx} wo"))?;
        check_opt_vec(&self.bq, d, &format!("layer {layer_idx} bq"))?;
        check_opt_vec(&self.bk, kv, &format!("layer {layer_idx} bk"))?;
        check_opt_vec(&self.bv, kv, &format!("layer {layer_idx} bv"))?;
        check_opt_vec(&self.bo, d, &format!("layer {layer_idx} bo"))?;
        check_opt_qk_norm(
            &self.q_norm,
            cfg.head_dim,
            &format!("layer {layer_idx} q_norm"),
        )?;
        check_opt_qk_norm(
            &self.k_norm,
            cfg.head_dim,
            &format!("layer {layer_idx} k_norm"),
        )?;
        check_opt_vec(
            &self.attn_scale,
            d,
            &format!("layer {layer_idx} attn_scale"),
        )?;
        self.ffn_norm
            .validate(d, &format!("layer {layer_idx} ffn_norm"))?;
        match &self.ffn {
            FfnWeights::Gelu { up, down, .. } => {
                check_matrix_shape(up, ff, d, &format!("layer {layer_idx} ffn.up"))?;
                check_matrix_shape(down, d, ff, &format!("layer {layer_idx} ffn.down"))?;
            }
            FfnWeights::SwiGlu { gate, up, down } => {
                check_matrix_shape(gate, ff, d, &format!("layer {layer_idx} ffn.gate"))?;
                check_matrix_shape(up, ff, d, &format!("layer {layer_idx} ffn.up"))?;
                check_matrix_shape(down, d, ff, &format!("layer {layer_idx} ffn.down"))?;
            }
        }
        check_opt_vec(&self.ffn_scale, d, &format!("layer {layer_idx} ffn_scale"))?;
        Ok(())
    }
}

// ============================================================================
// KV Cache (head-major `[n_kv_heads][slot][head_dim]`)
// ============================================================================

#[derive(Clone)]
struct LayerKvCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Per-layer head-major KV cache supporting both unbounded and sliding-window modes.
#[derive(Clone)]
pub struct KvCache {
    layers: Vec<LayerKvCache>,
    n_kv_heads: usize,
    head_dim: usize,
    /// Per-head slot capacity. For sliding window mode this is the ring length.
    capacity: usize,
    /// Total tokens processed (monotonically increasing RoPE position counter).
    total_pos: usize,
    sliding_window: Option<usize>,
}

impl KvCache {
    /// Allocate a KV cache sized from `config` and `n_layers`.
    ///
    /// - For unbounded mode, initializes capacity to `config.max_seq_len`.
    /// - For sliding-window mode (`Some(w)`), initializes a constant ring buffer
    ///   of `w + 63` slots (supports chunks up to 64 tokens without resizing).
    pub fn new(config: &TransformerConfig, n_layers: usize) -> Self {
        let cap = match config.sliding_window {
            Some(w) => w.saturating_add(63),
            None => config.max_seq_len,
        };
        Self::allocate(
            config.n_kv_heads,
            config.head_dim,
            n_layers,
            cap,
            config.sliding_window,
        )
    }

    /// Allocate a KV cache with an explicit capacity hint.
    ///
    /// - For unbounded mode, `capacity` is the initial number of sequence slots.
    /// - For sliding-window mode (`Some(w)`), `capacity` is the maximum chunk
    ///   size; the ring holds `w + capacity.saturating_sub(1)` slots.
    pub fn with_capacity(config: &TransformerConfig, n_layers: usize, capacity: usize) -> Self {
        let slots = match config.sliding_window {
            Some(w) => w.saturating_add(capacity.saturating_sub(1)).max(w),
            None => capacity,
        };
        Self::allocate(
            config.n_kv_heads,
            config.head_dim,
            n_layers,
            slots,
            config.sliding_window,
        )
    }

    fn allocate(
        n_kv_heads: usize,
        head_dim: usize,
        n_layers: usize,
        capacity: usize,
        sliding_window: Option<usize>,
    ) -> Self {
        let elems = n_kv_heads
            .checked_mul(capacity)
            .and_then(|v| v.checked_mul(head_dim))
            .expect("KvCache allocation overflow");
        let layers = (0..n_layers)
            .map(|_| LayerKvCache {
                k: vec![0.0; elems],
                v: vec![0.0; elems],
            })
            .collect();
        Self {
            layers,
            n_kv_heads,
            head_dim,
            capacity,
            total_pos: 0,
            sliding_window,
        }
    }

    /// Total number of tokens processed since creation or last `reset()`.
    #[inline]
    pub fn pos(&self) -> usize {
        self.total_pos
    }

    /// Number of valid cached entries currently available for attention.
    #[inline]
    pub fn len(&self) -> usize {
        match self.sliding_window {
            Some(w) => self.total_pos.min(w),
            None => self.total_pos,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_pos == 0
    }

    /// Current per-head slot capacity (ring buffer length in sliding-window mode).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn sliding_window(&self) -> Option<usize> {
        self.sliding_window
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    /// Clear all cached positions in O(1) without freeing memory.
    #[inline]
    pub fn reset(&mut self) {
        self.total_pos = 0;
    }

    /// Rewind the cache to `new_pos` in O(1).
    ///
    /// Returns an error if `new_pos > self.pos()`, or in sliding-window mode if
    /// rewinding would expose positions already evicted from the ring buffer.
    pub fn truncate(&mut self, new_pos: usize) -> SirenResult<()> {
        if new_pos > self.total_pos {
            return Err(SirenError::invalid_use(format!(
                "cannot truncate KvCache to {new_pos} beyond current pos {}",
                self.total_pos
            )));
        }
        if let Some(w) = self.sliding_window {
            let earliest = self.total_pos.saturating_sub(self.capacity);
            let need_from = new_pos.saturating_sub(w.saturating_sub(1));
            if earliest > need_from {
                return Err(SirenError::invalid_use(format!(
                    "cannot truncate sliding-window KvCache to {new_pos}: positions before {earliest} were evicted (need from {need_from})"
                )));
            }
        }
        self.total_pos = new_pos;
        Ok(())
    }

    /// Grow per-head slot capacity while preserving valid entries in order.
    fn ensure_capacity_for(&mut self, seq_len: usize) -> SirenResult<()> {
        let needed = match self.sliding_window {
            Some(w) => w
                .checked_add(seq_len.saturating_sub(1))
                .ok_or_else(|| SirenError::invalid_use("sliding window capacity overflow"))?
                .max(seq_len),
            None => self
                .total_pos
                .checked_add(seq_len)
                .ok_or_else(|| SirenError::invalid_use("kv cache position overflow"))?,
        };
        if needed <= self.capacity {
            return Ok(());
        }

        let new_cap = if self.sliding_window.is_some() {
            needed
        } else {
            needed.max(self.capacity.saturating_mul(2)).max(16)
        };
        let new_head_stride = new_cap
            .checked_mul(self.head_dim)
            .ok_or_else(|| SirenError::invalid_use("kv cache stride overflow"))?;
        let new_elems = self
            .n_kv_heads
            .checked_mul(new_head_stride)
            .ok_or_else(|| SirenError::invalid_use("kv cache allocation overflow"))?;

        let old_cap = self.capacity;
        let old_head_stride = old_cap * self.head_dim;
        let head_dim = self.head_dim;
        let n_kv_heads = self.n_kv_heads;
        let stored = self.total_pos.min(old_cap);
        let start_abs = self.total_pos - stored;

        for layer in &mut self.layers {
            let mut new_k = vec![0.0f32; new_elems];
            let mut new_v = vec![0.0f32; new_elems];
            if stored > 0 {
                if self.sliding_window.is_none() {
                    let copy_elems = stored * head_dim;
                    for h in 0..n_kv_heads {
                        let s = h * old_head_stride;
                        let d = h * new_head_stride;
                        new_k[d..d + copy_elems].copy_from_slice(&layer.k[s..s + copy_elems]);
                        new_v[d..d + copy_elems].copy_from_slice(&layer.v[s..s + copy_elems]);
                    }
                } else {
                    // Place each surviving absolute position `p` at `p % new_cap`
                    // so ring indexing stays invariant across the resize.
                    for i in 0..stored {
                        let abs_p = start_abs + i;
                        let old_slot = abs_p % old_cap;
                        let new_slot = abs_p % new_cap;
                        for h in 0..n_kv_heads {
                            let s = h * old_head_stride + old_slot * head_dim;
                            let d = h * new_head_stride + new_slot * head_dim;
                            new_k[d..d + head_dim].copy_from_slice(&layer.k[s..s + head_dim]);
                            new_v[d..d + head_dim].copy_from_slice(&layer.v[s..s + head_dim]);
                        }
                    }
                }
            }
            layer.k = new_k;
            layer.v = new_v;
        }
        self.capacity = new_cap;
        Ok(())
    }

    fn validate_against(&self, cfg: &TransformerConfig, n_layers: usize) -> SirenResult<()> {
        if self.layers.len() != n_layers {
            return Err(SirenError::invalid_use(format!(
                "KvCache layer count mismatch: got {}, expected {n_layers}",
                self.layers.len()
            )));
        }
        if self.n_kv_heads != cfg.n_kv_heads {
            return Err(SirenError::invalid_use(format!(
                "KvCache n_kv_heads mismatch: got {}, expected {}",
                self.n_kv_heads, cfg.n_kv_heads
            )));
        }
        if self.head_dim != cfg.head_dim {
            return Err(SirenError::invalid_use(format!(
                "KvCache head_dim mismatch: got {}, expected {}",
                self.head_dim, cfg.head_dim
            )));
        }
        if self.sliding_window != cfg.sliding_window {
            return Err(SirenError::invalid_use(format!(
                "KvCache sliding_window mismatch: got {:?}, expected {:?}",
                self.sliding_window, cfg.sliding_window
            )));
        }
        Ok(())
    }
}

// ============================================================================
// Reusable Scratch Buffers
// ============================================================================

/// Preallocated working buffers for zero-allocation steady-state execution.
pub struct TransformerScratch {
    hidden: Vec<f32>,
    norm_buf: Vec<f32>,
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    attn_out: Vec<f32>,
    proj_buf: Vec<f32>,
    ffn_buf: Vec<f32>,
    ffn_gate_buf: Vec<f32>,
    scores_buf: Vec<f32>,
    q8_act: QuantizedMatrix,
}

impl TransformerScratch {
    /// Preallocate scratch buffers sized for chunks up to `max_chunk` tokens.
    pub fn new(config: &TransformerConfig, max_chunk: usize) -> Self {
        let cap = max_chunk.max(1);
        let d = config.d_model;
        let kv = config.kv_dim();
        let ff = config.n_ff;
        let kv_cap = config.sliding_window.unwrap_or(config.max_seq_len).max(1);
        let q8_k = d.max(ff);
        let q8_act = if q8_k.is_multiple_of(Q8_0_BLOCK_ELEMS) {
            QuantizedMatrix::with_capacity(cap, q8_k)
        } else {
            QuantizedMatrix::new()
        };
        let cap_d = cap.checked_mul(d).unwrap_or(0);
        let cap_kv = cap.checked_mul(kv).unwrap_or(0);
        let cap_ff = cap.checked_mul(ff).unwrap_or(0);
        let cap_scores = cap
            .checked_mul(config.n_heads)
            .and_then(|v| v.checked_mul(kv_cap))
            .unwrap_or(0);
        Self {
            hidden: vec![0.0; cap_d],
            norm_buf: vec![0.0; cap_d],
            q_buf: vec![0.0; cap_d],
            k_buf: vec![0.0; cap_kv],
            v_buf: vec![0.0; cap_kv],
            attn_out: vec![0.0; cap_d],
            proj_buf: vec![0.0; cap_d],
            ffn_buf: vec![0.0; cap_ff],
            ffn_gate_buf: vec![0.0; cap_ff],
            scores_buf: vec![0.0; cap_scores],
            q8_act,
        }
    }

    fn ensure_len(buf: &mut Vec<f32>, needed: usize) {
        if buf.len() < needed {
            buf.resize(needed, 0.0);
        }
    }

    fn ensure_for(
        &mut self,
        cfg: &TransformerConfig,
        seq_len: usize,
        q_len: usize,
        max_kv_len: usize,
    ) -> SirenResult<()> {
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let ff = cfg.n_ff;
        let seq_d = seq_len
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("transformer scratch seq_len * d overflow"))?;
        let q_d = q_len
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("transformer scratch q_len * d overflow"))?;
        let seq_kv = seq_len
            .checked_mul(kv)
            .ok_or_else(|| SirenError::invalid_use("transformer scratch seq_len * kv overflow"))?;
        let q_ff = q_len
            .checked_mul(ff)
            .ok_or_else(|| SirenError::invalid_use("transformer scratch q_len * ff overflow"))?;
        let scores = q_len
            .checked_mul(cfg.n_heads)
            .and_then(|v| v.checked_mul(max_kv_len))
            .ok_or_else(|| SirenError::invalid_use("transformer scratch scores overflow"))?;
        Self::ensure_len(&mut self.hidden, seq_d);
        Self::ensure_len(&mut self.norm_buf, seq_d);
        Self::ensure_len(&mut self.q_buf, q_d);
        Self::ensure_len(&mut self.k_buf, seq_kv);
        Self::ensure_len(&mut self.v_buf, seq_kv);
        Self::ensure_len(&mut self.attn_out, q_d);
        Self::ensure_len(&mut self.proj_buf, q_d);
        Self::ensure_len(&mut self.ffn_buf, q_ff);
        Self::ensure_len(&mut self.ffn_gate_buf, q_ff);
        Self::ensure_len(&mut self.scores_buf, scores);
        Ok(())
    }
}

// ============================================================================
// Causal Transformer
// ============================================================================

struct RopeTables {
    cos: Vec<f32>,
    sin: Vec<f32>,
    len: usize,
}

/// Reusable causal Transformer with precomputed (dynamically growing) RoPE tables.
pub struct Transformer {
    config: TransformerConfig,
    layers: Vec<TransformerLayer>,
    final_norm: Option<NormWeights>,
    rope: RwLock<RopeTables>,
}

impl Transformer {
    /// Validate configuration and weights and precompute initial RoPE tables.
    pub fn new(
        config: TransformerConfig,
        layers: Vec<TransformerLayer>,
        final_norm: Option<NormWeights>,
    ) -> SirenResult<Self> {
        config.validate()?;
        for (i, layer) in layers.iter().enumerate() {
            layer.validate(&config, i)?;
        }
        if let Some(ref norm) = final_norm {
            norm.validate(config.d_model, "final_norm")?;
        }

        let init_len = config.max_seq_len;
        let init_elems = init_len
            .checked_mul(config.head_dim)
            .ok_or_else(|| SirenError::invalid_use("max_seq_len * head_dim overflow"))?;
        let mut cos = vec![0.0f32; init_elems];
        let mut sin = vec![0.0f32; init_elems];
        fill_rope_tables_range(
            config.rope_theta,
            config.head_dim,
            0,
            init_len,
            &mut cos,
            &mut sin,
        );

        Ok(Self {
            config,
            layers,
            final_norm,
            rope: RwLock::new(RopeTables {
                cos,
                sin,
                len: init_len,
            }),
        })
    }

    #[inline]
    pub fn config(&self) -> &TransformerConfig {
        &self.config
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn new_kv_cache(&self) -> KvCache {
        KvCache::new(&self.config, self.layers.len())
    }

    pub fn new_kv_cache_with_capacity(&self, capacity: usize) -> KvCache {
        KvCache::with_capacity(&self.config, self.layers.len(), capacity)
    }

    pub fn new_scratch(&self, max_chunk: usize) -> TransformerScratch {
        TransformerScratch::new(&self.config, max_chunk)
    }

    fn ensure_rope_len(&self, end_pos: usize) -> SirenResult<()> {
        {
            let guard = self
                .rope
                .read()
                .map_err(|_| SirenError::internal("rope table lock poisoned"))?;
            if guard.len >= end_pos {
                return Ok(());
            }
        }
        let mut guard = self
            .rope
            .write()
            .map_err(|_| SirenError::internal("rope table lock poisoned"))?;
        if guard.len >= end_pos {
            return Ok(());
        }
        let old_len = guard.len;
        let new_len = end_pos.max(old_len.saturating_mul(2)).max(64);
        let head_dim = self.config.head_dim;
        let new_elems = new_len
            .checked_mul(head_dim)
            .ok_or_else(|| SirenError::invalid_use("rope table size overflow"))?;
        let tables = &mut *guard;
        tables.cos.resize(new_elems, 0.0);
        tables.sin.resize(new_elems, 0.0);
        let start = old_len * head_dim;
        fill_rope_tables_range(
            self.config.rope_theta,
            head_dim,
            old_len,
            new_len - old_len,
            &mut tables.cos[start..],
            &mut tables.sin[start..],
        );
        tables.len = new_len;
        Ok(())
    }

    /// Run all `seq_len` tokens through every layer and write all `seq_len`
    /// output hidden states (`[seq_len * d_model]`) into `out`.
    pub fn forward(
        &self,
        pool: &CpuPool,
        x: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        scratch: &mut TransformerScratch,
        out: &mut [f32],
    ) -> SirenResult<()> {
        self.run(pool, x, seq_len, cache, scratch, out, false, None)
    }

    /// Run all `seq_len` tokens through every layer, invoking `on_layer(layer_idx, hidden)`
    /// with the post-residual hidden states (`[seq_len * d_model]`) after each block.
    pub fn forward_with_layer_hook<F>(
        &self,
        pool: &CpuPool,
        x: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        scratch: &mut TransformerScratch,
        out: &mut [f32],
        on_layer: &mut F,
    ) -> SirenResult<()>
    where
        F: FnMut(usize, &[f32]),
    {
        self.run(pool, x, seq_len, cache, scratch, out, false, Some(on_layer))
    }

    /// Run all `seq_len` tokens through every layer (updating the KV cache for
    /// all positions) and write only the final token's hidden state (`[d_model]`)
    /// into `out_last`.
    ///
    /// Skips Q projection, attention, output projection, and FFN for tokens
    /// `0..seq_len - 1` on the final layer.
    pub fn forward_last(
        &self,
        pool: &CpuPool,
        x: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        scratch: &mut TransformerScratch,
        out_last: &mut [f32],
    ) -> SirenResult<()> {
        if seq_len == 0 {
            return Err(SirenError::invalid_use(
                "forward_last requires seq_len >= 1",
            ));
        }
        self.run(pool, x, seq_len, cache, scratch, out_last, true, None)
    }

    /// Same as [`Self::forward_last`], invoking `on_layer(layer_idx, last_hidden)`
    /// with the final token's post-residual hidden state (`[d_model]`) after each block.
    pub fn forward_last_with_layer_hook<F>(
        &self,
        pool: &CpuPool,
        x: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        scratch: &mut TransformerScratch,
        out_last: &mut [f32],
        on_layer: &mut F,
    ) -> SirenResult<()>
    where
        F: FnMut(usize, &[f32]),
    {
        if seq_len == 0 {
            return Err(SirenError::invalid_use(
                "forward_last_with_layer_hook requires seq_len >= 1",
            ));
        }
        self.run(
            pool,
            x,
            seq_len,
            cache,
            scratch,
            out_last,
            true,
            Some(on_layer),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        pool: &CpuPool,
        x: &[f32],
        seq_len: usize,
        cache: &mut KvCache,
        scratch: &mut TransformerScratch,
        out: &mut [f32],
        last_only: bool,
        mut layer_hook: Option<&mut dyn FnMut(usize, &[f32])>,
    ) -> SirenResult<()> {
        let cfg = &self.config;
        let d = cfg.d_model;
        let kv_dim = cfg.kv_dim();
        let n_heads = cfg.n_heads;
        let n_kv_heads = cfg.n_kv_heads;
        let head_dim = cfg.head_dim;
        let gqa_group = n_heads / n_kv_heads;
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

        cache.validate_against(cfg, self.layers.len())?;

        let x_needed = seq_len
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("input size overflow"))?;
        if x.len() < x_needed {
            return Err(SirenError::invalid_use(format!(
                "input slice too short: got {}, need {x_needed}",
                x.len()
            )));
        }
        let out_tokens = if last_only { 1 } else { seq_len };
        let out_needed = out_tokens
            .checked_mul(d)
            .ok_or_else(|| SirenError::invalid_use("output size overflow"))?;
        if out.len() < out_needed {
            return Err(SirenError::invalid_use(format!(
                "output slice too short: got {}, need {out_needed}",
                out.len()
            )));
        }
        if seq_len == 0 {
            return Ok(());
        }

        let p0 = cache.total_pos;
        let end_pos = p0
            .checked_add(seq_len)
            .ok_or_else(|| SirenError::invalid_use("sequence position overflow"))?;

        let max_kv_len = match cfg.sliding_window {
            Some(w) => end_pos.min(w),
            None => end_pos,
        };

        // Perform all fallible checks and growth before mutating `cache`.
        self.ensure_rope_len(end_pos)?;
        cache.ensure_capacity_for(seq_len)?;
        scratch.ensure_for(cfg, seq_len, seq_len, max_kv_len)?;

        scratch.hidden[..x_needed].copy_from_slice(&x[..x_needed]);

        let rope_guard = self
            .rope
            .read()
            .map_err(|_| SirenError::internal("rope table lock poisoned"))?;
        let cos_all = &rope_guard.cos;
        let sin_all = &rope_guard.sin;
        let cache_cap = cache.capacity;
        let head_stride = cache_cap * head_dim;
        let sliding_window = cfg.sliding_window;
        let n_layers = self.layers.len();

        #[cfg(target_arch = "x86_64")]
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_last_layer_opt = last_only && layer_idx + 1 == n_layers;
            let q_len = if is_last_layer_opt { 1 } else { seq_len };
            let q_row_off = if is_last_layer_opt {
                (seq_len - 1) * d
            } else {
                0
            };
            let q_pos_off = if is_last_layer_opt { end_pos - 1 } else { p0 };

            // 1. Pre-attention norm.
            layer.attn_norm.apply(
                &scratch.hidden[..x_needed],
                seq_len,
                d,
                &mut scratch.norm_buf[..x_needed],
            );

            // 2. Q, K, V projections (single activation quantization when all Q8_0).
            let norm_all = &scratch.norm_buf[..x_needed];
            let k_out = &mut scratch.k_buf[..seq_len * kv_dim];
            let v_out = &mut scratch.v_buf[..seq_len * kv_dim];
            let q_out = &mut scratch.q_buf[..q_len * d];

            if !is_last_layer_opt && layer.wq.is_q8_0() && layer.wk.is_q8_0() && layer.wv.is_q8_0()
            {
                quantize_matrix_q8_0(pool, norm_all, seq_len, d, &mut scratch.q8_act);
                layer.wq.linear_prequant_unchecked(
                    pool,
                    &scratch.q8_act,
                    layer.bq.as_deref(),
                    q_out,
                );
                layer.wk.linear_prequant_unchecked(
                    pool,
                    &scratch.q8_act,
                    layer.bk.as_deref(),
                    k_out,
                );
                layer.wv.linear_prequant_unchecked(
                    pool,
                    &scratch.q8_act,
                    layer.bv.as_deref(),
                    v_out,
                );
            } else if is_last_layer_opt && layer.wk.is_q8_0() && layer.wv.is_q8_0() {
                quantize_matrix_q8_0(pool, norm_all, seq_len, d, &mut scratch.q8_act);
                layer.wk.linear_prequant_unchecked(
                    pool,
                    &scratch.q8_act,
                    layer.bk.as_deref(),
                    k_out,
                );
                layer.wv.linear_prequant_unchecked(
                    pool,
                    &scratch.q8_act,
                    layer.bv.as_deref(),
                    v_out,
                );
                layer.wq.linear_unchecked_scratch(
                    pool,
                    &norm_all[q_row_off..],
                    layer.bq.as_deref(),
                    1,
                    q_out,
                    &mut scratch.q8_act,
                );
            } else {
                layer.wq.linear_unchecked_scratch(
                    pool,
                    &norm_all[q_row_off..],
                    layer.bq.as_deref(),
                    q_len,
                    q_out,
                    &mut scratch.q8_act,
                );
                layer.wk.linear_unchecked_scratch(
                    pool,
                    norm_all,
                    layer.bk.as_deref(),
                    seq_len,
                    k_out,
                    &mut scratch.q8_act,
                );
                layer.wv.linear_unchecked_scratch(
                    pool,
                    norm_all,
                    layer.bv.as_deref(),
                    seq_len,
                    v_out,
                    &mut scratch.q8_act,
                );
            }

            // 3. Optional QK head RMSNorm.
            if let Some((ref w, eps)) = layer.q_norm {
                rms_norm_heads_inplace(q_out, w, eps, q_len, n_heads, head_dim);
            }
            if let Some((ref w, eps)) = layer.k_norm {
                rms_norm_heads_inplace(k_out, w, eps, seq_len, n_kv_heads, head_dim);
            }

            // 4. RoPE.
            let q_cos = &cos_all[q_pos_off * head_dim..];
            let q_sin = &sin_all[q_pos_off * head_dim..];
            let k_cos = &cos_all[p0 * head_dim..];
            let k_sin = &sin_all[p0 * head_dim..];
            match cfg.rope_style {
                RopeStyle::Normal => {
                    apply_rope_normal_inplace(q_out, q_cos, q_sin, q_len, n_heads, head_dim);
                    apply_rope_normal_inplace(k_out, k_cos, k_sin, seq_len, n_kv_heads, head_dim);
                }
                RopeStyle::Neox => {
                    apply_rope_neox_inplace(q_out, q_cos, q_sin, q_len, n_heads, head_dim);
                    apply_rope_neox_inplace(k_out, k_cos, k_sin, seq_len, n_kv_heads, head_dim);
                }
            }

            // 5. Store K and V in head-major layout `[n_kv_heads][slot][head_dim]`.
            let layer_cache = &mut cache.layers[layer_idx];
            if sliding_window.is_some() {
                for t in 0..seq_len {
                    let slot = (p0 + t) % cache_cap;
                    let src_tok = t * kv_dim;
                    for h in 0..n_kv_heads {
                        let s = src_tok + h * head_dim;
                        let dst = h * head_stride + slot * head_dim;
                        layer_cache.k[dst..dst + head_dim].copy_from_slice(&k_out[s..s + head_dim]);
                        layer_cache.v[dst..dst + head_dim].copy_from_slice(&v_out[s..s + head_dim]);
                    }
                }
            } else {
                for t in 0..seq_len {
                    let slot = p0 + t;
                    let src_tok = t * kv_dim;
                    for h in 0..n_kv_heads {
                        let s = src_tok + h * head_dim;
                        let dst = h * head_stride + slot * head_dim;
                        layer_cache.k[dst..dst + head_dim].copy_from_slice(&k_out[s..s + head_dim]);
                        layer_cache.v[dst..dst + head_dim].copy_from_slice(&v_out[s..s + head_dim]);
                    }
                }
            }

            // 6. Causal GQA attention over head-major K/V cache.
            let n_items = q_len * n_heads;
            let est_work = n_items.saturating_mul(max_kv_len).saturating_mul(head_dim);
            let min_chunk = if n_items <= 1 || est_work < 32 * 1024 {
                n_items
            } else {
                1
            };

            let q_ptr = SendConstPtr(q_out.as_ptr());
            let kc_ptr = SendConstPtr(layer_cache.k.as_ptr());
            let vc_ptr = SendConstPtr(layer_cache.v.as_ptr());
            let scores_ptr = SendMutPtr(scratch.scores_buf.as_mut_ptr());
            let attn_ptr = SendMutPtr(scratch.attn_out.as_mut_ptr());

            pool.parallel_for(n_items, min_chunk, |i0, i1| {
                for idx in i0..i1 {
                    let qi = idx / n_heads;
                    let h = idx % n_heads;
                    let kv_h = h / gqa_group;
                    let abs_q = q_pos_off + qi;
                    let p_start = match sliding_window {
                        Some(w) => abs_q.saturating_sub(w - 1),
                        None => 0,
                    };
                    let kv_len = abs_q + 1 - p_start;
                    let head_base = kv_h * head_stride;

                    let (s0, len0, len1) = if sliding_window.is_some() {
                        let s0 = p_start % cache_cap;
                        let len0 = kv_len.min(cache_cap - s0);
                        (s0, len0, kv_len - len0)
                    } else {
                        (p_start, kv_len, 0)
                    };

                    // SAFETY: Caller-validated sizes; each `idx` owns a disjoint row of
                    // `scores_buf` and `attn_out`, while `q`, `k`, and `v` are read-only.
                    let q_row = unsafe {
                        std::slice::from_raw_parts(q_ptr.as_ptr().add(idx * head_dim), head_dim)
                    };
                    // SAFETY: `head_base + (s0 + len0) * head_dim <= n_kv_heads * cache_cap * head_dim`.
                    let k0 = unsafe {
                        std::slice::from_raw_parts(
                            kc_ptr.as_ptr().add(head_base + s0 * head_dim),
                            len0 * head_dim,
                        )
                    };
                    // SAFETY: `head_base + (s0 + len0) * head_dim <= n_kv_heads * cache_cap * head_dim`.
                    let v0 = unsafe {
                        std::slice::from_raw_parts(
                            vc_ptr.as_ptr().add(head_base + s0 * head_dim),
                            len0 * head_dim,
                        )
                    };
                    // SAFETY: `len1 * head_dim <= cache_cap * head_dim`.
                    let k1 = unsafe {
                        std::slice::from_raw_parts(kc_ptr.as_ptr().add(head_base), len1 * head_dim)
                    };
                    // SAFETY: `len1 * head_dim <= cache_cap * head_dim`.
                    let v1 = unsafe {
                        std::slice::from_raw_parts(vc_ptr.as_ptr().add(head_base), len1 * head_dim)
                    };
                    // SAFETY: Disjoint `scores_buf` row owned exclusively by `idx`.
                    let s_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            scores_ptr.as_ptr().add(idx * max_kv_len),
                            kv_len,
                        )
                    };
                    // SAFETY: Disjoint `attn_out` row owned exclusively by `idx`.
                    let o_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            attn_ptr.as_ptr().add(idx * head_dim),
                            head_dim,
                        )
                    };

                    causal_attention_head_two_seg(
                        q_row,
                        k0,
                        v0,
                        len0,
                        k1,
                        v1,
                        len1,
                        head_dim,
                        attn_scale,
                        s_row,
                        o_row,
                        #[cfg(target_arch = "x86_64")]
                        use_avx2_fma,
                    );
                }
            });

            // 7. Output projection + optional LayerScale + residual.
            let proj_out = &mut scratch.proj_buf[..q_len * d];
            layer.wo.linear_unchecked_scratch(
                pool,
                &scratch.attn_out[..q_len * d],
                layer.bo.as_deref(),
                q_len,
                proj_out,
                &mut scratch.q8_act,
            );
            let hidden_dst = &mut scratch.hidden[q_row_off..q_row_off + q_len * d];
            if let Some(ref scale) = layer.attn_scale {
                for t in 0..q_len {
                    let row = &mut hidden_dst[t * d..(t + 1) * d];
                    let p = &proj_out[t * d..(t + 1) * d];
                    for c in 0..d {
                        row[c] += p[c] * scale[c];
                    }
                }
            } else {
                for (dst, &src) in hidden_dst.iter_mut().zip(proj_out.iter()) {
                    *dst += src;
                }
            }

            // 8. Pre-FFN norm.
            let norm_ffn = &mut scratch.norm_buf[..q_len * d];
            layer.ffn_norm.apply(hidden_dst, q_len, d, norm_ffn);

            // 9. FFN.
            let ff_elems = q_len * cfg.n_ff;
            match &layer.ffn {
                FfnWeights::Gelu {
                    up,
                    down,
                    exact_erf,
                } => {
                    let ffn_mid = &mut scratch.ffn_buf[..ff_elems];
                    up.linear_unchecked_scratch(
                        pool,
                        norm_ffn,
                        None,
                        q_len,
                        ffn_mid,
                        &mut scratch.q8_act,
                    );
                    if *exact_erf {
                        gelu_erf_inplace(ffn_mid);
                    } else {
                        gelu_tanh_inplace(ffn_mid);
                    }
                    down.linear_unchecked_scratch(
                        pool,
                        ffn_mid,
                        None,
                        q_len,
                        proj_out,
                        &mut scratch.q8_act,
                    );
                }
                FfnWeights::SwiGlu { gate, up, down } => {
                    let gate_mid = &mut scratch.ffn_gate_buf[..ff_elems];
                    let up_mid = &mut scratch.ffn_buf[..ff_elems];
                    if gate.is_q8_0() && up.is_q8_0() {
                        quantize_matrix_q8_0(pool, norm_ffn, q_len, d, &mut scratch.q8_act);
                        gate.linear_prequant_unchecked(pool, &scratch.q8_act, None, gate_mid);
                        up.linear_prequant_unchecked(pool, &scratch.q8_act, None, up_mid);
                    } else {
                        gate.linear_unchecked_scratch(
                            pool,
                            norm_ffn,
                            None,
                            q_len,
                            gate_mid,
                            &mut scratch.q8_act,
                        );
                        up.linear_unchecked_scratch(
                            pool,
                            norm_ffn,
                            None,
                            q_len,
                            up_mid,
                            &mut scratch.q8_act,
                        );
                    }
                    silu_inplace(gate_mid);
                    for (g, &u) in gate_mid.iter_mut().zip(up_mid.iter()) {
                        *g *= u;
                    }
                    down.linear_unchecked_scratch(
                        pool,
                        gate_mid,
                        None,
                        q_len,
                        proj_out,
                        &mut scratch.q8_act,
                    );
                }
            }

            // 10. Optional FFN LayerScale + residual.
            if let Some(ref scale) = layer.ffn_scale {
                for t in 0..q_len {
                    let row = &mut hidden_dst[t * d..(t + 1) * d];
                    let p = &proj_out[t * d..(t + 1) * d];
                    for c in 0..d {
                        row[c] += p[c] * scale[c];
                    }
                }
            } else {
                for (dst, &src) in hidden_dst.iter_mut().zip(proj_out.iter()) {
                    *dst += src;
                }
            }

            if let Some(hook) = layer_hook.as_deref_mut() {
                let slice = if last_only {
                    let start = (seq_len - 1) * d;
                    &scratch.hidden[start..start + d]
                } else {
                    &scratch.hidden[..x_needed]
                };
                hook(layer_idx, slice);
            }
        }

        // Write output and apply optional final norm.
        let src_start = if last_only { (seq_len - 1) * d } else { 0 };
        out[..out_needed].copy_from_slice(&scratch.hidden[src_start..src_start + out_needed]);
        if let Some(ref norm) = self.final_norm {
            norm.apply_inplace(&mut out[..out_needed], out_tokens, d);
        }

        cache.total_pos = end_pos;
        Ok(())
    }
}
