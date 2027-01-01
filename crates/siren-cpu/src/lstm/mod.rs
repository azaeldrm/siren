//! Unidirectional and bidirectional LSTM kernels (scalar, AVX2+FMA, NEON).
//!
//! Layout:
//! - Input `x`: `[T, D_in]` row-major.
//! - `w_ih`: `[4 * H, D_in]` row-major, gate order `(i, f, g, o)`.
//! - `w_hh`: `[4 * H, H]` row-major, gate order `(i, f, g, o)`.
//! - `bias`: `[4 * H]` combined `bias_ih + bias_hh`.
//! - Unidirectional output: `[T, H]`.
//! - Bidirectional output: `[T, 2 * H]` (`[0..H]` forward, `[H..2*H]` backward).

#[cfg(not(target_arch = "aarch64"))]
use crate::kernels::linear_f32;
use crate::pool::CpuPool;

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);

// SAFETY: Workers only write disjoint output ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Send for SendMutPtr<T> {}
// SAFETY: Workers only write disjoint output ranges guarded by the enclosing `parallel_for`.
unsafe impl<T: Send> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
pub(super) struct SendConstPtr<T>(*const T);

#[cfg(target_arch = "aarch64")]
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Send for SendConstPtr<T> {}
#[cfg(target_arch = "aarch64")]
// SAFETY: Shared read-only pointer kept alive for the full duration of the enclosing `parallel_for`.
unsafe impl<T: Sync> Sync for SendConstPtr<T> {}

#[cfg(target_arch = "aarch64")]
impl<T> SendConstPtr<T> {
    #[inline]
    pub(super) fn as_ptr(&self) -> *const T {
        self.0
    }
}

/// Borrowed weights for a single LSTM direction.
#[derive(Clone, Copy)]
pub struct LstmWeights<'a> {
    pub w_ih: &'a [f32],
    pub w_hh: &'a [f32],
    pub bias: &'a [f32],
    pub hidden_size: usize,
    pub input_size: usize,
}

/// Borrowed weights for a single LSTM direction stored in IEEE-754 F16 (`u16` bit patterns).
#[derive(Clone, Copy)]
pub struct LstmWeightsF16<'a> {
    pub w_ih: &'a [u16],
    pub w_hh: &'a [u16],
    pub bias: &'a [f32],
    pub hidden_size: usize,
    pub input_size: usize,
}

fn validate_lstm(x: &[f32], t_steps: usize, weights: &LstmWeights<'_>) {
    let h = weights.hidden_size;
    let d = weights.input_size;
    let x_len = t_steps.checked_mul(d).expect("lstm input size overflow");
    let h4 = 4usize.checked_mul(h).expect("lstm gates size overflow");
    let w_ih_len = h4.checked_mul(d).expect("lstm w_ih size overflow");
    let w_hh_len = h4.checked_mul(h).expect("lstm w_hh size overflow");
    assert!(x.len() >= x_len, "lstm input buffer too short");
    assert!(weights.w_ih.len() >= w_ih_len, "lstm w_ih buffer too short");
    assert!(weights.w_hh.len() >= w_hh_len, "lstm w_hh buffer too short");
    assert!(weights.bias.len() >= h4, "lstm bias buffer too short");
}

fn validate_lstm_f16(x: &[f32], t_steps: usize, weights: &LstmWeightsF16<'_>) {
    let h = weights.hidden_size;
    let d = weights.input_size;
    let x_len = t_steps.checked_mul(d).expect("lstm input size overflow");
    let h4 = 4usize.checked_mul(h).expect("lstm gates size overflow");
    let w_ih_len = h4.checked_mul(d).expect("lstm w_ih size overflow");
    let w_hh_len = h4.checked_mul(h).expect("lstm w_hh size overflow");
    assert!(x.len() >= x_len, "lstm input buffer too short");
    assert!(weights.w_ih.len() >= w_ih_len, "lstm w_ih buffer too short");
    assert!(weights.w_hh.len() >= w_hh_len, "lstm w_hh buffer too short");
    assert!(weights.bias.len() >= h4, "lstm bias buffer too short");
}

#[inline]
pub(super) fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

// ============================================================================
// Plain scalar reference implementations
// ============================================================================

fn lstm_f32_plain_into(
    x: &[f32],
    t_steps: usize,
    weights: &LstmWeights<'_>,
    reverse: bool,
    out: &mut [f32],
    out_stride: usize,
    out_offset: usize,
) {
    let h = weights.hidden_size;
    let d = weights.input_size;
    if t_steps == 0 || h == 0 {
        return;
    }
    let gates_len = 4 * h;
    let mut h_state = vec![0.0f32; h];
    let mut c_state = vec![0.0f32; h];
    let mut gates = vec![0.0f32; gates_len];

    for step in 0..t_steps {
        let t = if reverse { t_steps - 1 - step } else { step };
        let x_t = &x[t * d..(t + 1) * d];

        for g in 0..gates_len {
            let w_ih_row = &weights.w_ih[g * d..(g + 1) * d];
            let w_hh_row = &weights.w_hh[g * h..(g + 1) * h];
            gates[g] = weights.bias[g] + dot_scalar(w_ih_row, x_t) + dot_scalar(w_hh_row, &h_state);
        }

        let o_row = &mut out[t * out_stride + out_offset..t * out_stride + out_offset + h];
        for j in 0..h {
            let gi = sigmoid_f32(gates[j]);
            let gf = sigmoid_f32(gates[h + j]);
            let gg = gates[2 * h + j].tanh();
            let go = sigmoid_f32(gates[3 * h + j]);
            let c_new = gf * c_state[j] + gi * gg;
            let h_new = go * c_new.tanh();
            c_state[j] = c_new;
            h_state[j] = h_new;
            o_row[j] = h_new;
        }
    }
}

/// Scalar reference implementation of a unidirectional LSTM.
pub fn lstm_f32_plain(
    x: &[f32],
    t_steps: usize,
    weights: &LstmWeights<'_>,
    reverse: bool,
    out: &mut [f32],
) {
    validate_lstm(x, t_steps, weights);
    let h = weights.hidden_size;
    assert!(out.len() >= t_steps * h, "lstm output buffer too short");
    lstm_f32_plain_into(x, t_steps, weights, reverse, out, h, 0);
}

/// Scalar reference implementation of a bidirectional LSTM.
pub fn bilstm_f32_plain(
    x: &[f32],
    t_steps: usize,
    fwd: &LstmWeights<'_>,
    bwd: &LstmWeights<'_>,
    out: &mut [f32],
) {
    assert_eq!(
        fwd.hidden_size, bwd.hidden_size,
        "bilstm hidden_size mismatch"
    );
    assert_eq!(fwd.input_size, bwd.input_size, "bilstm input_size mismatch");
    validate_lstm(x, t_steps, fwd);
    validate_lstm(x, t_steps, bwd);
    let h = fwd.hidden_size;
    let out_stride = 2 * h;
    assert!(
        out.len() >= t_steps * out_stride,
        "bilstm output buffer too short"
    );
    lstm_f32_plain_into(x, t_steps, fwd, false, out, out_stride, 0);
    lstm_f32_plain_into(x, t_steps, bwd, true, out, out_stride, h);
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
use avx2::{lstm_step_avx2, lstm_step_avx2_f16};
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
use neon::{gemm_ih_neon_tile, lstm_step_neon, lstm_step_neon_f16};

// Scalar recurrence step from precomputed `x_proj`
// ============================================================================

#[allow(dead_code)]
fn lstm_step_scalar(
    w_hh: &[f32],
    h_state: &mut [f32],
    c_state: &mut [f32],
    x_proj_t: &[f32],
    gates: &mut [f32],
    out_row: &mut [f32],
    h: usize,
) {
    let gates_len = 4 * h;
    for g in 0..gates_len {
        let w_row = &w_hh[g * h..(g + 1) * h];
        gates[g] = x_proj_t[g] + dot_scalar(w_row, h_state);
    }
    for j in 0..h {
        let gi = sigmoid_f32(gates[j]);
        let gf = sigmoid_f32(gates[h + j]);
        let gg = gates[2 * h + j].tanh();
        let go = sigmoid_f32(gates[3 * h + j]);
        let c_new = gf * c_state[j] + gi * gg;
        let h_new = go * c_new.tanh();
        c_state[j] = c_new;
        h_state[j] = h_new;
        out_row[j] = h_new;
    }
}

// ============================================================================
// Projection & recurrence drivers
// ============================================================================

fn compute_x_proj(
    pool: &CpuPool,
    x: &[f32],
    t_steps: usize,
    weights: &LstmWeights<'_>,
    x_proj: &mut [f32],
) {
    let h = weights.hidden_size;
    let d = weights.input_size;
    let n = 4 * h;

    #[cfg(target_arch = "aarch64")]
    {
        let x_ptr = SendConstPtr(x.as_ptr());
        let w_ptr = SendConstPtr(weights.w_ih.as_ptr());
        let b_ptr = SendConstPtr(weights.bias.as_ptr());
        let out_ptr = SendMutPtr(x_proj.as_mut_ptr());
        let n_groups = n.div_ceil(4);
        let min_groups = if t_steps * n * d < 64 * 1024 {
            n_groups
        } else {
            2
        };
        pool.parallel_for(n_groups, min_groups, |g0, g1| {
            let n0 = g0 * 4;
            let n_end = (g1 * 4).min(n);
            if n0 < n_end {
                // SAFETY: Validated buffer dimensions and disjoint worker range `n0..n_end`.
                unsafe {
                    gemm_ih_neon_tile(
                        x_ptr.as_ptr(),
                        w_ptr.as_ptr(),
                        b_ptr.as_ptr(),
                        t_steps,
                        d,
                        n,
                        n0,
                        n_end,
                        out_ptr.as_ptr(),
                    );
                }
            }
        });
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        linear_f32(
            pool,
            x,
            weights.w_ih,
            Some(weights.bias),
            t_steps,
            d,
            n,
            x_proj,
        );
    }
}

// Runs recurrence given precomputed `x_proj[t_steps, 4 * h]`.
// SAFETY: Caller ensures `out_ptr` has capacity for `t_steps * out_stride` elements and
// no other thread writes `[t * out_stride + out_offset .. +h]` for `t in 0..t_steps`.
unsafe fn lstm_run_recurrence(
    x_proj: &[f32],
    t_steps: usize,
    weights: &LstmWeights<'_>,
    reverse: bool,
    out_ptr: *mut f32,
    out_stride: usize,
    out_offset: usize,
) {
    let h = weights.hidden_size;
    if t_steps == 0 || h == 0 {
        return;
    }
    let gates_len = 4 * h;
    let mut h_state = vec![0.0f32; h];
    let mut c_state = vec![0.0f32; h];
    let mut gates = vec![0.0f32; gates_len];

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    for step in 0..t_steps {
        let t = if reverse { t_steps - 1 - step } else { step };
        // SAFETY: Caller guarantees disjoint output row `[t * out_stride + out_offset .. +h]`.
        let out_row = unsafe { out_ptr.add(t * out_stride + out_offset) };
        let x_proj_t = &x_proj[t * gates_len..(t + 1) * gates_len];

        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma {
            // SAFETY: Runtime check confirmed AVX2+FMA and all slices match `[4*h, h]` / `[h]`.
            unsafe {
                lstm_step_avx2(
                    weights.w_hh.as_ptr(),
                    h_state.as_mut_ptr(),
                    c_state.as_mut_ptr(),
                    x_proj_t.as_ptr(),
                    gates.as_mut_ptr(),
                    out_row,
                    h,
                );
            }
            continue;
        }

        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is mandatory on aarch64 and all slices match `[4*h, h]` / `[h]`.
            unsafe {
                lstm_step_neon(
                    weights.w_hh.as_ptr(),
                    h_state.as_mut_ptr(),
                    c_state.as_mut_ptr(),
                    x_proj_t.as_ptr(),
                    gates.as_mut_ptr(),
                    out_row,
                    h,
                );
            }
            continue;
        }

        #[allow(unreachable_code)]
        {
            // SAFETY: Caller guarantees disjoint output row of length `h`.
            let o_slice = unsafe { std::slice::from_raw_parts_mut(out_row, h) };
            lstm_step_scalar(
                weights.w_hh,
                &mut h_state,
                &mut c_state,
                x_proj_t,
                &mut gates,
                o_slice,
                h,
            );
        }
    }
}

// ============================================================================
// Public fast multi-threaded LSTM API
// ============================================================================

/// Fast multi-threaded unidirectional LSTM using AVX2+FMA on `x86_64` and NEON on `aarch64`.
pub fn lstm_f32(
    pool: &CpuPool,
    x: &[f32],
    t_steps: usize,
    weights: &LstmWeights<'_>,
    reverse: bool,
    out: &mut [f32],
) {
    validate_lstm(x, t_steps, weights);
    let h = weights.hidden_size;
    let out_len = t_steps.checked_mul(h).expect("lstm output size overflow");
    assert!(out.len() >= out_len, "lstm output buffer too short");
    if t_steps == 0 || h == 0 {
        return;
    }

    let gates_total = t_steps
        .checked_mul(4)
        .and_then(|v| v.checked_mul(h))
        .expect("lstm x_proj size overflow");
    let mut x_proj = vec![0.0f32; gates_total];
    compute_x_proj(pool, x, t_steps, weights, &mut x_proj);
    // SAFETY: `out` is uniquely borrowed here and has length >= `t_steps * h`.
    unsafe {
        lstm_run_recurrence(&x_proj, t_steps, weights, reverse, out.as_mut_ptr(), h, 0);
    }
}

/// Fast multi-threaded bidirectional LSTM using AVX2+FMA on `x86_64` and NEON on `aarch64`.
///
/// Runs forward and backward directions concurrently on `pool` when `pool.num_threads() >= 2`.
pub fn bilstm_f32(
    pool: &CpuPool,
    x: &[f32],
    t_steps: usize,
    fwd: &LstmWeights<'_>,
    bwd: &LstmWeights<'_>,
    out: &mut [f32],
) {
    assert_eq!(
        fwd.hidden_size, bwd.hidden_size,
        "bilstm hidden_size mismatch"
    );
    assert_eq!(fwd.input_size, bwd.input_size, "bilstm input_size mismatch");
    validate_lstm(x, t_steps, fwd);
    validate_lstm(x, t_steps, bwd);
    let h = fwd.hidden_size;
    let out_stride = 2usize.checked_mul(h).expect("bilstm stride overflow");
    let out_len = t_steps
        .checked_mul(out_stride)
        .expect("bilstm output size overflow");
    assert!(out.len() >= out_len, "bilstm output buffer too short");
    if t_steps == 0 || h == 0 {
        return;
    }
    let _op = crate::op_profile::scope("bilstm_f32", t_steps, h, fwd.input_size);

    let gates_total = t_steps
        .checked_mul(4)
        .and_then(|v| v.checked_mul(h))
        .expect("bilstm x_proj size overflow");
    let n_threads = pool.num_threads();

    if n_threads <= 1 {
        let mut x_proj = vec![0.0f32; gates_total];
        compute_x_proj(pool, x, t_steps, fwd, &mut x_proj);
        // SAFETY: Single-threaded unique access to `out` of length >= `t_steps * 2 * h`.
        unsafe {
            lstm_run_recurrence(
                &x_proj,
                t_steps,
                fwd,
                false,
                out.as_mut_ptr(),
                out_stride,
                0,
            );
        }
        compute_x_proj(pool, x, t_steps, bwd, &mut x_proj);
        // SAFETY: Single-threaded unique access to `out` of length >= `t_steps * 2 * h`.
        unsafe {
            lstm_run_recurrence(&x_proj, t_steps, bwd, true, out.as_mut_ptr(), out_stride, h);
        }
        return;
    }

    let out_ptr = SendMutPtr(out.as_mut_ptr());

    if n_threads > 2 {
        // Use all threads for input projections first, then run fwd/bwd recurrence in parallel.
        let mut x_proj_fwd = vec![0.0f32; gates_total];
        let mut x_proj_bwd = vec![0.0f32; gates_total];
        compute_x_proj(pool, x, t_steps, fwd, &mut x_proj_fwd);
        compute_x_proj(pool, x, t_steps, bwd, &mut x_proj_bwd);

        pool.parallel_for(2, 1, |s, e| {
            for dir in s..e {
                if dir == 0 {
                    // SAFETY: `dir == 0` exclusively writes `[t * 2h .. t * 2h + h]`.
                    unsafe {
                        lstm_run_recurrence(
                            &x_proj_fwd,
                            t_steps,
                            fwd,
                            false,
                            out_ptr.as_ptr(),
                            out_stride,
                            0,
                        );
                    }
                } else {
                    // SAFETY: `dir == 1` exclusively writes `[t * 2h + h .. (t + 1) * 2h]`.
                    unsafe {
                        lstm_run_recurrence(
                            &x_proj_bwd,
                            t_steps,
                            bwd,
                            true,
                            out_ptr.as_ptr(),
                            out_stride,
                            h,
                        );
                    }
                }
            }
        });
    } else {
        // With 2 threads, run each direction end-to-end (x_proj + recurrence) with one barrier.
        pool.parallel_for(2, 1, |s, e| {
            for dir in s..e {
                let mut x_proj = vec![0.0f32; gates_total];
                if dir == 0 {
                    compute_x_proj(pool, x, t_steps, fwd, &mut x_proj);
                    // SAFETY: `dir == 0` exclusively writes `[t * 2h .. t * 2h + h]`.
                    unsafe {
                        lstm_run_recurrence(
                            &x_proj,
                            t_steps,
                            fwd,
                            false,
                            out_ptr.as_ptr(),
                            out_stride,
                            0,
                        );
                    }
                } else {
                    compute_x_proj(pool, x, t_steps, bwd, &mut x_proj);
                    // SAFETY: `dir == 1` exclusively writes `[t * 2h + h .. (t + 1) * 2h]`.
                    unsafe {
                        lstm_run_recurrence(
                            &x_proj,
                            t_steps,
                            bwd,
                            true,
                            out_ptr.as_ptr(),
                            out_stride,
                            h,
                        );
                    }
                }
            }
        });
    }
}

// ============================================================================
// F16-weight, pure-FP32-math projection & recurrence drivers
// ============================================================================

#[inline]
fn compute_x_proj_f16(
    pool: &CpuPool,
    x: &[f32],
    t_steps: usize,
    weights: &LstmWeightsF16<'_>,
    x_proj: &mut [f32],
) {
    let h = weights.hidden_size;
    let d = weights.input_size;
    crate::linear_f16_fast::linear_f16_fast(
        pool,
        x,
        weights.w_ih,
        Some(weights.bias),
        t_steps,
        d,
        4 * h,
        x_proj,
    );
}

// Runs recurrence directly from F16 `w_hh` with pure FP32 arithmetic given precomputed
// `x_proj[t_steps, 4 * h]`.
// SAFETY: Caller ensures `out_ptr` has capacity for `t_steps * out_stride` elements and
// no other thread writes `[t * out_stride + out_offset .. +h]` for `t in 0..t_steps`.
unsafe fn lstm_run_recurrence_f16(
    x_proj: &[f32],
    t_steps: usize,
    weights: &LstmWeightsF16<'_>,
    reverse: bool,
    out_ptr: *mut f32,
    out_stride: usize,
    out_offset: usize,
) {
    let h = weights.hidden_size;
    if t_steps == 0 || h == 0 {
        return;
    }
    let gates_len = 4 * h;

    #[cfg(target_arch = "x86_64")]
    let use_avx2_fma_f16c = is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c");

    // Fallback when neither native F16-load SIMD path is available: unpack `w_hh` once.
    #[cfg(target_arch = "x86_64")]
    let w_hh_fallback = if use_avx2_fma_f16c {
        Vec::new()
    } else {
        let mut unpacked = Vec::new();
        crate::ops::f16_slice_to_f32(&weights.w_hh[..gates_len * h], &mut unpacked);
        unpacked
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let w_hh_fallback = {
        let mut unpacked = Vec::new();
        crate::ops::f16_slice_to_f32(&weights.w_hh[..gates_len * h], &mut unpacked);
        unpacked
    };

    #[cfg(target_arch = "x86_64")]
    if !use_avx2_fma_f16c {
        let use_avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let mut h_state = vec![0.0f32; h];
        let mut c_state = vec![0.0f32; h];
        let mut gates = vec![0.0f32; gates_len];
        for step in 0..t_steps {
            let t = if reverse { t_steps - 1 - step } else { step };
            // SAFETY: Caller guarantees disjoint output row `[t * out_stride + out_offset .. +h]`.
            let out_row = unsafe { out_ptr.add(t * out_stride + out_offset) };
            let x_proj_t = &x_proj[t * gates_len..(t + 1) * gates_len];
            if use_avx2_fma {
                // SAFETY: Runtime check confirmed AVX2+FMA and all slices match `[4*h, h]` / `[h]`.
                unsafe {
                    lstm_step_avx2(
                        w_hh_fallback.as_ptr(),
                        h_state.as_mut_ptr(),
                        c_state.as_mut_ptr(),
                        x_proj_t.as_ptr(),
                        gates.as_mut_ptr(),
                        out_row,
                        h,
                    );
                }
            } else {
                // SAFETY: Caller guarantees disjoint output row of length `h`.
                let o_slice = unsafe { std::slice::from_raw_parts_mut(out_row, h) };
                lstm_step_scalar(
                    &w_hh_fallback,
                    &mut h_state,
                    &mut c_state,
                    x_proj_t,
                    &mut gates,
                    o_slice,
                    h,
                );
            }
        }
        return;
    }

    let mut h_state = vec![0.0f32; h];
    let mut c_state = vec![0.0f32; h];
    let mut gates = vec![0.0f32; gates_len];

    for step in 0..t_steps {
        let t = if reverse { t_steps - 1 - step } else { step };
        // SAFETY: Caller guarantees disjoint output row `[t * out_stride + out_offset .. +h]`.
        let out_row = unsafe { out_ptr.add(t * out_stride + out_offset) };
        let x_proj_t = &x_proj[t * gates_len..(t + 1) * gates_len];

        #[cfg(target_arch = "x86_64")]
        if use_avx2_fma_f16c {
            // SAFETY: Runtime check confirmed AVX2+FMA+F16C and all slices match `[4*h, h]` / `[h]`.
            unsafe {
                lstm_step_avx2_f16(
                    weights.w_hh.as_ptr(),
                    h_state.as_mut_ptr(),
                    c_state.as_mut_ptr(),
                    x_proj_t.as_ptr(),
                    gates.as_mut_ptr(),
                    out_row,
                    h,
                );
            }
            continue;
        }

        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: `fcvtl`/`fcvtl2` and NEON are mandatory on ARMv8.0 aarch64 and buffers match `[4*h, h]` / `[h]`.
            unsafe {
                lstm_step_neon_f16(
                    weights.w_hh.as_ptr(),
                    h_state.as_mut_ptr(),
                    c_state.as_mut_ptr(),
                    x_proj_t.as_ptr(),
                    gates.as_mut_ptr(),
                    out_row,
                    h,
                );
            }
            continue;
        }

        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            // SAFETY: Caller guarantees disjoint output row of length `h`.
            let o_slice = unsafe { std::slice::from_raw_parts_mut(out_row, h) };
            lstm_step_scalar(
                &w_hh_fallback,
                &mut h_state,
                &mut c_state,
                x_proj_t,
                &mut gates,
                o_slice,
                h,
            );
        }
    }
}

/// Fast multi-threaded bidirectional LSTM reading `w_ih` and `w_hh` directly from
/// compact IEEE-754 F16 storage while performing all arithmetic in pure FP32.
///
/// Runs forward and backward directions concurrently on `pool` when `pool.num_threads() >= 2`.
pub fn bilstm_f16_weights(
    pool: &CpuPool,
    x: &[f32],
    t_steps: usize,
    fwd: &LstmWeightsF16<'_>,
    bwd: &LstmWeightsF16<'_>,
    out: &mut [f32],
) {
    assert_eq!(
        fwd.hidden_size, bwd.hidden_size,
        "bilstm hidden_size mismatch"
    );
    assert_eq!(fwd.input_size, bwd.input_size, "bilstm input_size mismatch");
    validate_lstm_f16(x, t_steps, fwd);
    validate_lstm_f16(x, t_steps, bwd);
    let h = fwd.hidden_size;
    let out_stride = 2usize.checked_mul(h).expect("bilstm stride overflow");
    let out_len = t_steps
        .checked_mul(out_stride)
        .expect("bilstm output size overflow");
    assert!(out.len() >= out_len, "bilstm output buffer too short");
    if t_steps == 0 || h == 0 {
        return;
    }
    let _op = crate::op_profile::scope("bilstm_f16_w", t_steps, h, fwd.input_size);

    let gates_total = t_steps
        .checked_mul(4)
        .and_then(|v| v.checked_mul(h))
        .expect("bilstm x_proj size overflow");
    let n_threads = pool.num_threads();

    if n_threads <= 1 {
        let mut x_proj = vec![0.0f32; gates_total];
        compute_x_proj_f16(pool, x, t_steps, fwd, &mut x_proj);
        // SAFETY: Single-threaded unique access to `out` of length >= `t_steps * 2 * h`.
        unsafe {
            lstm_run_recurrence_f16(
                &x_proj,
                t_steps,
                fwd,
                false,
                out.as_mut_ptr(),
                out_stride,
                0,
            );
        }
        compute_x_proj_f16(pool, x, t_steps, bwd, &mut x_proj);
        // SAFETY: Single-threaded unique access to `out` of length >= `t_steps * 2 * h`.
        unsafe {
            lstm_run_recurrence_f16(&x_proj, t_steps, bwd, true, out.as_mut_ptr(), out_stride, h);
        }
        return;
    }

    let out_ptr = SendMutPtr(out.as_mut_ptr());

    if n_threads > 2 {
        let mut x_proj_fwd = vec![0.0f32; gates_total];
        let mut x_proj_bwd = vec![0.0f32; gates_total];
        compute_x_proj_f16(pool, x, t_steps, fwd, &mut x_proj_fwd);
        compute_x_proj_f16(pool, x, t_steps, bwd, &mut x_proj_bwd);

        pool.parallel_for(2, 1, |s, e| {
            for dir in s..e {
                if dir == 0 {
                    // SAFETY: `dir == 0` exclusively writes `[t * 2h .. t * 2h + h]`.
                    unsafe {
                        lstm_run_recurrence_f16(
                            &x_proj_fwd,
                            t_steps,
                            fwd,
                            false,
                            out_ptr.as_ptr(),
                            out_stride,
                            0,
                        );
                    }
                } else {
                    // SAFETY: `dir == 1` exclusively writes `[t * 2h + h .. (t + 1) * 2h]`.
                    unsafe {
                        lstm_run_recurrence_f16(
                            &x_proj_bwd,
                            t_steps,
                            bwd,
                            true,
                            out_ptr.as_ptr(),
                            out_stride,
                            h,
                        );
                    }
                }
            }
        });
    } else {
        // With 2 threads, run each direction end-to-end (x_proj + recurrence) with one barrier.
        pool.parallel_for(2, 1, |s, e| {
            for dir in s..e {
                let mut x_proj = vec![0.0f32; gates_total];
                if dir == 0 {
                    compute_x_proj_f16(pool, x, t_steps, fwd, &mut x_proj);
                    // SAFETY: `dir == 0` exclusively writes `[t * 2h .. t * 2h + h]`.
                    unsafe {
                        lstm_run_recurrence_f16(
                            &x_proj,
                            t_steps,
                            fwd,
                            false,
                            out_ptr.as_ptr(),
                            out_stride,
                            0,
                        );
                    }
                } else {
                    compute_x_proj_f16(pool, x, t_steps, bwd, &mut x_proj);
                    // SAFETY: `dir == 1` exclusively writes `[t * 2h + h .. (t + 1) * 2h]`.
                    unsafe {
                        lstm_run_recurrence_f16(
                            &x_proj,
                            t_steps,
                            bwd,
                            true,
                            out_ptr.as_ptr(),
                            out_stride,
                            h,
                        );
                    }
                }
            }
        });
    }
}

#[cfg(test)]
mod bilstm_f16_tests {
    use super::*;
    use siren_core::gguf::quant::{f16_to_f32, f32_to_f16};

    struct Lcg(u64);

    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            let bits = ((self.0 >> 32) as u32) & 0x00ff_ffff;
            ((bits as f32 / (0x00ff_ffff as f32)) * 2.0 - 1.0) * scale
        }

        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
    }

    fn make_f16_pair(
        rng: &mut Lcg,
        d: usize,
        h: usize,
    ) -> (Vec<u16>, Vec<u16>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let scale = 1.0 / (d.max(h) as f32).sqrt();
        let w_ih_f16: Vec<u16> = rng
            .vec(4 * h * d, scale)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let w_hh_f16: Vec<u16> = rng
            .vec(4 * h * h, scale)
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let bias = rng.vec(4 * h, 0.5);
        let w_ih_f32: Vec<f32> = w_ih_f16.iter().map(|&v| f16_to_f32(v)).collect();
        let w_hh_f32: Vec<f32> = w_hh_f16.iter().map(|&v| f16_to_f32(v)).collect();
        (w_ih_f16, w_hh_f16, bias, w_ih_f32, w_hh_f32)
    }

    fn check_case(rng: &mut Lcg, t_steps: usize, d: usize, h: usize, tag: &str) {
        let x = rng.vec(t_steps * d, 1.0);
        let (f_ih16, f_hh16, f_b, f_ih32, f_hh32) = make_f16_pair(rng, d, h);
        let (b_ih16, b_hh16, b_b, b_ih32, b_hh32) = make_f16_pair(rng, d, h);
        let fwd16 = LstmWeightsF16 {
            w_ih: &f_ih16,
            w_hh: &f_hh16,
            bias: &f_b,
            hidden_size: h,
            input_size: d,
        };
        let bwd16 = LstmWeightsF16 {
            w_ih: &b_ih16,
            w_hh: &b_hh16,
            bias: &b_b,
            hidden_size: h,
            input_size: d,
        };
        let fwd32 = LstmWeights {
            w_ih: &f_ih32,
            w_hh: &f_hh32,
            bias: &f_b,
            hidden_size: h,
            input_size: d,
        };
        let bwd32 = LstmWeights {
            w_ih: &b_ih32,
            w_hh: &b_hh32,
            bias: &b_b,
            hidden_size: h,
            input_size: d,
        };

        let mut want = vec![0.0f32; t_steps * 2 * h];
        bilstm_f32_plain(&x, t_steps, &fwd32, &bwd32, &mut want);

        for &threads in &[1usize, 2] {
            let pool = CpuPool::new(threads);
            let mut got = vec![f32::NAN; t_steps * 2 * h];
            bilstm_f16_weights(&pool, &x, t_steps, &fwd16, &bwd16, &mut got);

            let mut max_abs = 0.0f64;
            let mut err_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
                assert!(g.is_finite(), "{tag} t={threads}: non-finite at {i}");
                let diff = f64::from(g) - f64::from(w);
                max_abs = max_abs.max(diff.abs());
                err_sq += diff * diff;
                ref_sq += f64::from(w) * f64::from(w);
            }
            let rel_l2 = if ref_sq > 0.0 {
                (err_sq / ref_sq).sqrt()
            } else {
                err_sq.sqrt()
            };
            assert!(
                max_abs < 5e-5 && rel_l2 < 1e-5,
                "{tag} threads={threads}: max_abs={max_abs:.3e} rel_l2={rel_l2:.3e}"
            );
        }
    }

    #[test]
    fn bilstm_f16_weights_matches_plain_expanded() {
        let mut rng = Lcg(0xB115_7F16_0001);
        check_case(&mut rng, 0, 640, 256, "empty_t0");
        check_case(&mut rng, 1, 1, 1, "edge_1_1_1");
        check_case(&mut rng, 7, 19, 13, "odd_7_19_13");
        check_case(&mut rng, 16, 640, 256, "kokoro_16_640_256");
        check_case(&mut rng, 24, 512, 256, "kokoro_24_512_256");
    }
}

#[cfg(test)]
mod tests;
