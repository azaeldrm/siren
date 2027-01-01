use crate::pool::CpuPool;

#[cfg(target_arch = "aarch64")]
use super::activations::{axpy_f32_neon, exp_ps_neon};
use super::{SendConstPtr, SendMutPtr, dot_f32_scalar, softmax_inplace};
#[cfg(target_arch = "x86_64")]
use super::{axpy_f32_avx2, dot_f32_avx2, exp_ps_avx2, hsum256_ps};

#[cfg(target_arch = "aarch64")]
#[inline]
// SAFETY: NEON is baseline on aarch64 and caller guarantees `a` and `b` are readable for `len` f32 elements.
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, len: usize) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed bounds of `len` elements.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 8 <= len {
            let va0 = vld1q_f32(a.add(i));
            let vb0 = vld1q_f32(b.add(i));
            let va1 = vld1q_f32(a.add(i + 4));
            let vb1 = vld1q_f32(b.add(i + 4));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            acc1 = vfmaq_f32(acc1, va1, vb1);
            i += 8;
        }
        if i + 4 <= len {
            let va0 = vld1q_f32(a.add(i));
            let vb0 = vld1q_f32(b.add(i));
            acc0 = vfmaq_f32(acc0, va0, vb0);
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < len {
            sum += *a.add(i) * *b.add(i);
            i += 1;
        }
        sum
    }
}

/// Compute dot product of `len` elements starting at `a` and `b`.
///
/// # Safety
/// Caller must ensure `a` and `b` are valid for reading `len` contiguous `f32`
/// elements, and if `use_avx2_fma` is true on `x86_64`, AVX2 and FMA must be available.
#[inline]
// SAFETY: Preconditions documented in `# Safety` above; callers must uphold bounds and feature flags.
unsafe fn dot_slice(a: *const f32, b: *const f32, len: usize, use_avx2_fma: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Caller guarantees CPU feature availability and valid bounds of `len` elements.
        return unsafe { dot_f32_avx2(a, b, len) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2_fma;
        // SAFETY: NEON is baseline on aarch64 and caller guarantees valid bounds of `len` elements.
        return unsafe { dot_f32_neon(a, b, len) };
    }
    #[allow(unreachable_code)]
    {
        let _ = use_avx2_fma;
        // SAFETY: Caller guarantees `a` and `b` are valid for reading `len` elements.
        let sa = unsafe { std::slice::from_raw_parts(a, len) };
        // SAFETY: Caller guarantees `b` is valid for reading `len` elements.
        let sb = unsafe { std::slice::from_raw_parts(b, len) };
        dot_f32_scalar(sa, sb)
    }
}

/// Accumulate `dst[i] += src[i] * scale` for `i in 0..len`.
///
/// # Safety
/// Caller must ensure `dst` is valid for unique read/write of `len` contiguous
/// `f32` elements, `src` is valid for reading `len` elements without overlapping
/// `dst`, and if `use_avx2_fma` is true on `x86_64`, AVX2 and FMA must be available.
#[inline]
// SAFETY: Preconditions documented in `# Safety` above; callers must uphold bounds, disjointness, and feature flags.
unsafe fn axpy_slice(dst: *mut f32, src: *const f32, scale: f32, len: usize, use_avx2_fma: bool) {
    #[cfg(target_arch = "x86_64")]
    if use_avx2_fma {
        // SAFETY: Caller guarantees CPU feature availability and valid disjoint bounds of `len` elements.
        unsafe { axpy_f32_avx2(dst, src, scale, len) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        let _ = use_avx2_fma;
        // SAFETY: NEON is baseline on aarch64 and caller guarantees valid disjoint bounds of `len` elements.
        unsafe { axpy_f32_neon(dst, src, scale, len) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let _ = use_avx2_fma;
        for i in 0..len {
            // SAFETY: Caller guarantees `dst` and `src` are valid and disjoint for `len` elements.
            unsafe { *dst.add(i) += *src.add(i) * scale };
        }
    }
}

/// Baseline ARMv8.0 NEON single-row attention kernel (Q*K dot -> fast softmax -> P*V).
#[cfg(target_arch = "aarch64")]
// SAFETY: NEON is baseline on aarch64 and caller bounds-checks query, key, value, score scratch, and disjoint output row buffers.
unsafe fn attn_row_neon(
    qp: *const f32,
    k_base: *const f32,
    v_base: *const f32,
    kv_stride: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: *mut f32,
) {
    use std::arch::aarch64::*;
    // SAFETY: Baseline aarch64 NEON with caller-guaranteed buffer bounds and disjointness.
    unsafe {
        // 1. scores[ki] = dot(q, k[ki]) * scale, tracking max_v in the same pass
        let mut max_v = f32::NEG_INFINITY;
        for ki in 0..kv_len {
            let kp = k_base.add(ki * kv_stride);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            let mut d = 0usize;
            while d + 8 <= head_dim {
                let q0 = vld1q_f32(qp.add(d));
                let k0 = vld1q_f32(kp.add(d));
                let q1 = vld1q_f32(qp.add(d + 4));
                let k1 = vld1q_f32(kp.add(d + 4));
                acc0 = vfmaq_f32(acc0, q0, k0);
                acc1 = vfmaq_f32(acc1, q1, k1);
                d += 8;
            }
            if d + 4 <= head_dim {
                let q0 = vld1q_f32(qp.add(d));
                let k0 = vld1q_f32(kp.add(d));
                acc0 = vfmaq_f32(acc0, q0, k0);
                d += 4;
            }
            let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
            while d < head_dim {
                s += *qp.add(d) * *kp.add(d);
                d += 1;
            }
            s *= scale;
            *scores.add(ki) = s;
            if s > max_v {
                max_v = s;
            }
        }

        // 2. Fast NEON softmax in place over scores[0..kv_len]
        let vm = vdupq_n_f32(max_v);
        let mut vsum = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j + 4 <= kv_len {
            let v = vld1q_f32(scores.add(j));
            let e = exp_ps_neon(vsubq_f32(v, vm));
            vst1q_f32(scores.add(j), e);
            vsum = vaddq_f32(vsum, e);
            j += 4;
        }
        let mut sum = vaddvq_f32(vsum);
        while j < kv_len {
            let e = (*scores.add(j) - max_v).exp();
            *scores.add(j) = e;
            sum += e;
            j += 1;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let vinv = vdupq_n_f32(inv);
        let mut j2 = 0usize;
        while j2 + 4 <= kv_len {
            let v = vld1q_f32(scores.add(j2));
            vst1q_f32(scores.add(j2), vmulq_f32(v, vinv));
            j2 += 4;
        }
        while j2 < kv_len {
            *scores.add(j2) *= inv;
            j2 += 1;
        }

        // 3. out = sum_ki scores[ki] * v[ki]
        let vzero = vdupq_n_f32(0.0);
        let mut d = 0usize;
        while d + 4 <= head_dim {
            vst1q_f32(op.add(d), vzero);
            d += 4;
        }
        while d < head_dim {
            *op.add(d) = 0.0;
            d += 1;
        }
        for ki in 0..kv_len {
            let w = *scores.add(ki);
            let vw = vdupq_n_f32(w);
            let vp = v_base.add(ki * kv_stride);
            let mut d = 0usize;
            while d + 8 <= head_dim {
                let o0 = vld1q_f32(op.add(d));
                let v0 = vld1q_f32(vp.add(d));
                let o1 = vld1q_f32(op.add(d + 4));
                let v1 = vld1q_f32(vp.add(d + 4));
                vst1q_f32(op.add(d), vfmaq_f32(o0, v0, vw));
                vst1q_f32(op.add(d + 4), vfmaq_f32(o1, v1, vw));
                d += 8;
            }
            if d + 4 <= head_dim {
                let o0 = vld1q_f32(op.add(d));
                let v0 = vld1q_f32(vp.add(d));
                vst1q_f32(op.add(d), vfmaq_f32(o0, v0, vw));
                d += 4;
            }
            while d < head_dim {
                *op.add(d) += *vp.add(d) * w;
                d += 1;
            }
        }
    }
}

/// Single `#[target_feature]` attention row kernel (Q*K dot -> fast softmax -> P*V),
/// avoiding per-vector function calls and `vzeroupper` transitions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
// SAFETY: Caller enables AVX2/FMA and bounds-checks query, key, value, score scratch, and disjoint output row buffers.
unsafe fn attn_row_avx2(
    qp: *const f32,
    k_base: *const f32,
    v_base: *const f32,
    kv_stride: usize,
    kv_len: usize,
    head_dim: usize,
    scale: f32,
    op: *mut f32,
    scores: *mut f32,
) {
    use std::arch::x86_64::*;

    // 1. scores[ki] = dot(q, k[ki]) * scale, tracking max_v in the same pass
    let mut max_v = f32::NEG_INFINITY;
    for ki in 0..kv_len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        let kp = unsafe { k_base.add(ki * kv_stride) };
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut d = 0usize;
        while d + 16 <= head_dim {
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let q0 = unsafe { _mm256_loadu_ps(qp.add(d)) };
            let k0 = unsafe { _mm256_loadu_ps(kp.add(d)) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let q1 = unsafe { _mm256_loadu_ps(qp.add(d + 8)) };
            let k1 = unsafe { _mm256_loadu_ps(kp.add(d + 8)) };
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);
            acc1 = _mm256_fmadd_ps(q1, k1, acc1);
            d += 16;
        }
        if d + 8 <= head_dim {
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let q0 = unsafe { _mm256_loadu_ps(qp.add(d)) };
            let k0 = unsafe { _mm256_loadu_ps(kp.add(d)) };
            acc0 = _mm256_fmadd_ps(q0, k0, acc0);
            d += 8;
        }
        // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
        let mut s = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
        while d < head_dim {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
            s += unsafe { *qp.add(d) * *kp.add(d) };
            d += 1;
        }
        s *= scale;
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        unsafe { *scores.add(ki) = s };
        if s > max_v {
            max_v = s;
        }
    }

    // 2. Fast AVX2 softmax in place over scores[0..kv_len]
    let vm = _mm256_set1_ps(max_v);
    let mut vsum = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= kv_len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(scores.add(j)) };
        let e = unsafe { exp_ps_avx2(_mm256_sub_ps(v, vm)) };
        // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
        unsafe { _mm256_storeu_ps(scores.add(j), e) };
        vsum = _mm256_add_ps(vsum, e);
        j += 8;
    }
    // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
    let mut sum = unsafe { hsum256_ps(vsum) };
    while j < kv_len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        let e = (unsafe { *scores.add(j) } - max_v).exp();
        unsafe { *scores.add(j) = e };
        sum += e;
        j += 1;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    let vinv = _mm256_set1_ps(inv);
    let mut j2 = 0usize;
    while j2 + 8 <= kv_len {
        // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
        let v = unsafe { _mm256_loadu_ps(scores.add(j2)) };
        unsafe { _mm256_storeu_ps(scores.add(j2), _mm256_mul_ps(v, vinv)) };
        j2 += 8;
    }
    while j2 < kv_len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        unsafe { *scores.add(j2) *= inv };
        j2 += 1;
    }

    // 3. out = sum_ki scores[ki] * v[ki]
    let mut d = 0usize;
    while d + 8 <= head_dim {
        // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
        unsafe { _mm256_storeu_ps(op.add(d), _mm256_setzero_ps()) };
        d += 8;
    }
    while d < head_dim {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        unsafe { *op.add(d) = 0.0 };
        d += 1;
    }
    for ki in 0..kv_len {
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        let w = unsafe { *scores.add(ki) };
        let vw = _mm256_set1_ps(w);
        // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
        let vp = unsafe { v_base.add(ki * kv_stride) };
        let mut d = 0usize;
        while d + 16 <= head_dim {
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = unsafe { _mm256_loadu_ps(vp.add(d)) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let o1 = unsafe { _mm256_loadu_ps(op.add(d + 8)) };
            let v1 = unsafe { _mm256_loadu_ps(vp.add(d + 8)) };
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
            unsafe {
                _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0));
                _mm256_storeu_ps(op.add(d + 8), _mm256_fmadd_ps(v1, vw, o1));
            }
            d += 16;
        }
        while d + 8 <= head_dim {
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            let o0 = unsafe { _mm256_loadu_ps(op.add(d)) };
            let v0 = unsafe { _mm256_loadu_ps(vp.add(d)) };
            // SAFETY: Target feature and buffer bounds are guaranteed by `attn_row_avx2` preconditions.
            unsafe { _mm256_storeu_ps(op.add(d), _mm256_fmadd_ps(v0, vw, o0)) };
            d += 8;
        }
        while d < head_dim {
            // SAFETY: Pointer offsets and accesses stay within bounds guaranteed by `attn_row_avx2`.
            unsafe { *op.add(d) += *vp.add(d) * w };
            d += 1;
        }
    }
}

/// Bidirectional encoder multi-head attention over `[t_full, n_heads, head_dim]`.
/// Attends only to keys/values in `0..t_valid`; output positions `>= t_valid` are zeroed.
pub fn encoder_mha(
    pool: &CpuPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_full: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads
        .checked_mul(head_dim)
        .expect("encoder_mha row_stride overflow");
    let total = t_full
        .checked_mul(row_stride)
        .expect("encoder_mha total overflow");
    assert!(q.len() >= total && k.len() >= total && v.len() >= total && out.len() >= total);
    let tv = t_valid.min(t_full);
    if tv < t_full {
        out[tv * row_stride..total].fill(0.0);
    }
    if tv == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    let _op = crate::op_profile::scope("encoder_mha", tv, n_heads, head_dim);

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k.as_ptr());
    let v_ptr = SendConstPtr(v.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Parallelize across (head, qi) tiles so 6 threads stay balanced even with 8 heads.
    let total_tasks = n_heads.checked_mul(tv).expect("encoder_mha tasks overflow");
    let min_task = if total_tasks.saturating_mul(tv).saturating_mul(head_dim) < 128 * 1024 {
        total_tasks
    } else {
        8
    };
    pool.parallel_for(total_tasks, min_task, |t0, t1| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if tv <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(tv, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for idx in t0..t1 {
                let h = idx / tv;
                let qi = idx % tv;
                let h_off = h * head_dim;
                // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                unsafe {
                    attn_row_avx2(
                        q_ptr.as_ptr().add(qi * row_stride + h_off),
                        k_ptr.as_ptr().add(h_off),
                        v_ptr.as_ptr().add(h_off),
                        row_stride,
                        tv,
                        head_dim,
                        scale,
                        out_ptr.as_ptr().add(qi * row_stride + h_off),
                        scores_ptr,
                    );
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx2_fma;
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if tv <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(tv, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for idx in t0..t1 {
                let h = idx / tv;
                let qi = idx % tv;
                let h_off = h * head_dim;
                // SAFETY: NEON is baseline on aarch64; pointers stay within validated bounds and disjoint worker range.
                unsafe {
                    attn_row_neon(
                        q_ptr.as_ptr().add(qi * row_stride + h_off),
                        k_ptr.as_ptr().add(h_off),
                        v_ptr.as_ptr().add(h_off),
                        row_stride,
                        tv,
                        head_dim,
                        scale,
                        out_ptr.as_ptr().add(qi * row_stride + h_off),
                        scores_ptr,
                    );
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        let mut scores = vec![0.0f32; tv];
        for idx in t0..t1 {
            let h = idx / tv;
            let qi = idx % tv;
            let h_off = h * head_dim;
            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
            for ki in 0..tv {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let kp = unsafe { k_ptr.as_ptr().add(ki * row_stride + h_off) };
                // SAFETY: `qp` and `kp` cover `head_dim` valid f32 elements; `use_avx2_fma` was checked at runtime.
                scores[ki] = unsafe { dot_slice(qp, kp, head_dim, use_avx2_fma) } * scale;
            }
            softmax_inplace(&mut scores);

            // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
            let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
            // SAFETY: `op` points to a disjoint writable slice of length `head_dim`.
            unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
            for ki in 0..tv {
                let w = scores[ki];
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let vp = unsafe { v_ptr.as_ptr().add(ki * row_stride + h_off) };
                // SAFETY: `op` and `vp` are disjoint and cover `head_dim` valid f32 elements.
                unsafe { axpy_slice(op, vp, w, head_dim, use_avx2_fma) };
            }
        }
    });
}

/// Causal decoder self-attention with GQA.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_cache`, `v_cache`: `[past_len + n_q, n_kv_heads, head_dim]`.
pub fn decoder_self_attn_gqa(
    pool: &CpuPool,
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    n_q: usize,
    past_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(n_kv_heads > 0 && n_heads.is_multiple_of(n_kv_heads));
    let q_stride = n_heads
        .checked_mul(head_dim)
        .expect("decoder_self_attn_gqa q_stride overflow");
    let kv_stride = n_kv_heads
        .checked_mul(head_dim)
        .expect("decoder_self_attn_gqa kv_stride overflow");
    let total_len = past_len
        .checked_add(n_q)
        .expect("decoder_self_attn_gqa total_len overflow");
    let q_total = n_q
        .checked_mul(q_stride)
        .expect("decoder_self_attn_gqa q size overflow");
    let kv_total = total_len
        .checked_mul(kv_stride)
        .expect("decoder_self_attn_gqa kv size overflow");
    assert!(q.len() >= q_total && out.len() >= q_total);
    assert!(k_cache.len() >= kv_total && v_cache.len() >= kv_total);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_cache.as_ptr());
    let v_ptr = SendConstPtr(v_cache.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if total_len <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(total_len, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let kvh = h / group;
                let q_off = h * head_dim;
                let kv_off = kvh * head_dim;
                for qi in 0..n_q {
                    let attend_len = past_len + qi + 1;
                    // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                    unsafe {
                        attn_row_avx2(
                            q_ptr.as_ptr().add(qi * q_stride + q_off),
                            k_ptr.as_ptr().add(kv_off),
                            v_ptr.as_ptr().add(kv_off),
                            kv_stride,
                            attend_len,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * q_stride + q_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx2_fma;
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if total_len <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(total_len, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let kvh = h / group;
                let q_off = h * head_dim;
                let kv_off = kvh * head_dim;
                for qi in 0..n_q {
                    let attend_len = past_len + qi + 1;
                    // SAFETY: NEON is baseline on aarch64; pointers stay within validated bounds and disjoint worker range.
                    unsafe {
                        attn_row_neon(
                            q_ptr.as_ptr().add(qi * q_stride + q_off),
                            k_ptr.as_ptr().add(kv_off),
                            v_ptr.as_ptr().add(kv_off),
                            kv_stride,
                            attend_len,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * q_stride + q_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        let mut scores = vec![0.0f32; total_len];
        for h in h0..h1 {
            let kvh = h / group;
            let q_off = h * head_dim;
            let kv_off = kvh * head_dim;
            for qi in 0..n_q {
                let attend_len = past_len + qi + 1;
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let qp = unsafe { q_ptr.as_ptr().add(qi * q_stride + q_off) };
                let s = &mut scores[..attend_len];
                for ki in 0..attend_len {
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let kp = unsafe { k_ptr.as_ptr().add(ki * kv_stride + kv_off) };
                    // SAFETY: `qp` and `kp` cover `head_dim` valid f32 elements; `use_avx2_fma` was checked at runtime.
                    s[ki] = unsafe { dot_slice(qp, kp, head_dim, use_avx2_fma) } * scale;
                }
                softmax_inplace(s);

                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let op = unsafe { out_ptr.as_ptr().add(qi * q_stride + q_off) };
                // SAFETY: `op` points to a disjoint writable slice of length `head_dim`.
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for ki in 0..attend_len {
                    let w = s[ki];
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let vp = unsafe { v_ptr.as_ptr().add(ki * kv_stride + kv_off) };
                    // SAFETY: `op` and `vp` are disjoint and cover `head_dim` valid f32 elements.
                    unsafe { axpy_slice(op, vp, w, head_dim, use_avx2_fma) };
                }
            }
        }
    });
}

/// Decoder cross-attention.
/// `q`, `out`: `[n_q, n_heads, head_dim]`,
/// `k_enc`, `v_enc`: `[t_valid, n_heads, head_dim]`.
pub fn decoder_cross_attn(
    pool: &CpuPool,
    q: &[f32],
    k_enc: &[f32],
    v_enc: &[f32],
    n_q: usize,
    t_valid: usize,
    n_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    let row_stride = n_heads
        .checked_mul(head_dim)
        .expect("decoder_cross_attn row_stride overflow");
    let q_total = n_q
        .checked_mul(row_stride)
        .expect("decoder_cross_attn q size overflow");
    let kv_total = t_valid
        .checked_mul(row_stride)
        .expect("decoder_cross_attn kv size overflow");
    assert!(q.len() >= q_total && out.len() >= q_total);
    assert!(k_enc.len() >= kv_total && v_enc.len() >= kv_total);
    if n_q == 0 || n_heads == 0 || head_dim == 0 {
        return;
    }
    if t_valid == 0 {
        out[..q_total].fill(0.0);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2_fma = false;

    let scale = 1.0 / (head_dim as f32).sqrt();
    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k_enc.as_ptr());
    let v_ptr = SendConstPtr(v_enc.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    pool.parallel_for(n_heads, 1, |h0, h1| {
        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if t_valid <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(t_valid, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let h_off = h * head_dim;
                for qi in 0..n_q {
                    // SAFETY: Index and pointer stay within caller-validated bounds and disjoint worker range.
                    unsafe {
                        attn_row_avx2(
                            q_ptr.as_ptr().add(qi * row_stride + h_off),
                            k_ptr.as_ptr().add(h_off),
                            v_ptr.as_ptr().add(h_off),
                            row_stride,
                            t_valid,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * row_stride + h_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            let _ = use_avx2_fma;
            let mut stack_scores = [0.0f32; 512];
            let mut heap_scores = Vec::new();
            let scores_ptr = if t_valid <= 512 {
                stack_scores.as_mut_ptr()
            } else {
                heap_scores.resize(t_valid, 0.0f32);
                heap_scores.as_mut_ptr()
            };
            for h in h0..h1 {
                let h_off = h * head_dim;
                for qi in 0..n_q {
                    // SAFETY: NEON is baseline on aarch64; pointers stay within validated bounds and disjoint worker range.
                    unsafe {
                        attn_row_neon(
                            q_ptr.as_ptr().add(qi * row_stride + h_off),
                            k_ptr.as_ptr().add(h_off),
                            v_ptr.as_ptr().add(h_off),
                            row_stride,
                            t_valid,
                            head_dim,
                            scale,
                            out_ptr.as_ptr().add(qi * row_stride + h_off),
                            scores_ptr,
                        );
                    }
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        let mut scores = vec![0.0f32; t_valid];
        for h in h0..h1 {
            let h_off = h * head_dim;
            for qi in 0..n_q {
                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let qp = unsafe { q_ptr.as_ptr().add(qi * row_stride + h_off) };
                for ki in 0..t_valid {
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let kp = unsafe { k_ptr.as_ptr().add(ki * row_stride + h_off) };
                    // SAFETY: `qp` and `kp` cover `head_dim` valid f32 elements; `use_avx2_fma` was checked at runtime.
                    scores[ki] = unsafe { dot_slice(qp, kp, head_dim, use_avx2_fma) } * scale;
                }
                softmax_inplace(&mut scores);

                // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                let op = unsafe { out_ptr.as_ptr().add(qi * row_stride + h_off) };
                // SAFETY: `op` points to a disjoint writable slice of length `head_dim`.
                unsafe { std::slice::from_raw_parts_mut(op, head_dim).fill(0.0) };
                for ki in 0..t_valid {
                    let w = scores[ki];
                    // SAFETY: Caller-validated bounds; each `parallel_for` worker writes a disjoint output slice.
                    let vp = unsafe { v_ptr.as_ptr().add(ki * row_stride + h_off) };
                    // SAFETY: `op` and `vp` are disjoint and cover `head_dim` valid f32 elements.
                    unsafe { axpy_slice(op, vp, w, head_dim, use_avx2_fma) };
                }
            }
        }
    });
}
