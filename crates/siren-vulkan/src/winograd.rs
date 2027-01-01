// SPDX-License-Identifier: MIT

//! Exact `f64` Cook-Toom 1D Winograd transform matrices and BiLSTM weight packing helpers.

use siren_core::gguf::quant::f32_to_f16;

/// Cook-Toom 1D Winograd matrices for output tile `m`, filter tile `r`, and `n = m + r - 1` points.
#[derive(Clone, Debug)]
pub struct WinogradMats {
    pub m: usize,
    pub r: usize,
    pub n: usize,
    /// `B^T` row-major `[n, n]`.
    pub bt: Vec<f32>,
    /// `G` row-major `[n, r]`.
    pub g: Vec<f32>,
    /// `A^T` row-major `[m, n]`.
    pub at: Vec<f32>,
    /// Concatenated `[B^T, A^T]` buffer read by `vk_wino_*_in` and `vk_wino_*_out`.
    pub shader_buf: Vec<f32>,
}

fn invert_matrix_f64(a: &[f64], n: usize) -> Vec<f64> {
    let mut aug = vec![0.0f64; n * 2 * n];
    for r in 0..n {
        for c in 0..n {
            aug[r * 2 * n + c] = a[r * n + c];
        }
        aug[r * 2 * n + n + r] = 1.0;
    }
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        assert!(pivot_abs > 1e-14, "singular Vandermonde matrix");
        if pivot_row != col {
            for c in 0..(2 * n) {
                aug.swap(col * 2 * n + c, pivot_row * 2 * n + c);
            }
        }
        let diag = aug[col * 2 * n + col];
        for c in 0..(2 * n) {
            aug[col * 2 * n + c] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * n + col];
            if factor == 0.0 {
                continue;
            }
            for c in 0..(2 * n) {
                aug[r * 2 * n + c] -= factor * aug[col * 2 * n + c];
            }
        }
    }
    let mut inv = vec![0.0f64; n * n];
    for r in 0..n {
        for c in 0..n {
            inv[r * n + c] = aug[r * 2 * n + n + c];
        }
    }
    inv
}

/// Computes balanced exact Cook-Toom 1D Winograd cross-correlation matrices for output tile `m`,
/// kernel size `r`, and `n = m + r - 1` points (`None` denotes `∞`).
///
/// Satisfies `A^T ((G g) ⊙ (B^T d))[j] = sum_{k=0}^{r-1} d[j+k] g[k]`.
pub fn compute_winograd_mats(m: usize, r: usize, points: &[Option<f64>]) -> WinogradMats {
    let n = m + r - 1;
    assert_eq!(points.len(), n);

    let mut v = vec![0.0f64; n * n];
    let mut g64 = vec![0.0f64; n * r];
    let mut a64 = vec![0.0f64; n * m];
    for (s, &pt) in points.iter().enumerate() {
        match pt {
            Some(p) => {
                let mut pow = 1.0f64;
                for col in 0..n {
                    v[s * n + col] = pow;
                    if col < r {
                        g64[s * r + col] = pow;
                    }
                    if col < m {
                        a64[s * m + col] = pow;
                    }
                    pow *= p;
                }
            }
            None => {
                v[s * n + (n - 1)] = 1.0;
                g64[s * r + (r - 1)] = 1.0;
                a64[s * m + (m - 1)] = 1.0;
            }
        }
    }
    let v_inv = invert_matrix_f64(&v, n);
    // B^T = V^{-T} => bt[s, i] = v_inv[i, s].
    let mut bt64 = vec![0.0f64; n * n];
    for s in 0..n {
        for i in 0..n {
            bt64[s * n + i] = v_inv[i * n + s];
        }
    }
    // A^T[j, s] = a64[s, j].
    let mut at64 = vec![0.0f64; m * n];
    for j in 0..m {
        for s in 0..n {
            at64[j * n + s] = a64[s * m + j];
        }
    }

    // Balance per-point magnitudes so transformed V and U stay O(1) in FP16 storage.
    for s in 0..n {
        let g_max = (0..r).map(|k| g64[s * r + k].abs()).fold(0.0f64, f64::max);
        let b_max = (0..n).map(|i| bt64[s * n + i].abs()).fold(0.0f64, f64::max);
        let sg = if g_max > 0.0 { 1.0 / g_max } else { 1.0 };
        let sb = if b_max > 0.0 { 1.0 / b_max } else { 1.0 };
        let sa = 1.0 / (sg * sb);
        for k in 0..r {
            g64[s * r + k] *= sg;
        }
        for i in 0..n {
            bt64[s * n + i] *= sb;
        }
        for j in 0..m {
            at64[j * n + s] *= sa;
        }
    }

    let bt: Vec<f32> = bt64.into_iter().map(|x| x as f32).collect();
    let g: Vec<f32> = g64.into_iter().map(|x| x as f32).collect();
    let at: Vec<f32> = at64.into_iter().map(|x| x as f32).collect();
    let mut shader_buf = Vec::with_capacity(bt.len() + at.len());
    shader_buf.extend_from_slice(&bt);
    shader_buf.extend_from_slice(&at);
    WinogradMats {
        m,
        r,
        n,
        bt,
        g,
        at,
        shader_buf,
    }
}

/// Exact `F(6, 3)` Cook-Toom matrices (`0, ±1, ±2, ±1/2, ∞`).
pub fn winograd_f63_mats() -> WinogradMats {
    compute_winograd_mats(
        6,
        3,
        &[
            Some(0.0),
            Some(1.0),
            Some(-1.0),
            Some(2.0),
            Some(-2.0),
            Some(0.5),
            Some(-0.5),
            None,
        ],
    )
}

/// Exact `F(4, 4)` Cook-Toom matrices (`0, ±1, ±2, ±1/2`).
pub fn winograd_f44_mats() -> WinogradMats {
    compute_winograd_mats(
        4,
        4,
        &[
            Some(0.0),
            Some(1.0),
            Some(-1.0),
            Some(2.0),
            Some(-2.0),
            Some(0.5),
            Some(-0.5),
        ],
    )
}

/// Transforms Conv1d weight `[C_out, C_in, K]` into Winograd domain `[n_blk, N, C_out/4, C_in/4, 4]`
/// stored as packed `f16vec4` texels (`RGBA16F`).
pub fn pack_winograd_u_f16_words(
    w: &[f32],
    c_out: usize,
    c_in: usize,
    kernel: usize,
    mats: &WinogradMats,
    n_blk: usize,
) -> Vec<u32> {
    let co4_cnt = c_out.div_ceil(4);
    let ci4_cnt = c_in.div_ceil(4);
    let total_words = n_blk * mats.n * co4_cnt * ci4_cnt * 4 * 2;
    let mut out = Vec::with_capacity(total_words);
    for blk in 0..n_blk {
        let k_start = blk * mats.r;
        for pt in 0..mats.n {
            let g_row = &mats.g[pt * mats.r..(pt + 1) * mats.r];
            for co4 in 0..co4_cnt {
                for ci4 in 0..ci4_cnt {
                    for r in 0..4 {
                        let ci = ci4 * 4 + r;
                        let mut vals = [0.0f32; 4];
                        if ci < c_in {
                            for (lane, slot) in vals.iter_mut().enumerate() {
                                let co = co4 * 4 + lane;
                                if co < c_out {
                                    let mut acc = 0.0f64;
                                    for (q, &gq) in g_row.iter().enumerate() {
                                        let k = k_start + q;
                                        if k < kernel {
                                            acc += (gq as f64)
                                                * (w[(co * c_in + ci) * kernel + k] as f64);
                                        }
                                    }
                                    *slot = (acc as f32).clamp(-65504.0, 65504.0);
                                }
                            }
                        }
                        let lo =
                            (f32_to_f16(vals[0]) as u32) | ((f32_to_f16(vals[1]) as u32) << 16);
                        let hi =
                            (f32_to_f16(vals[2]) as u32) | ((f32_to_f16(vals[3]) as u32) << 16);
                        out.push(lo);
                        out.push(hi);
                    }
                }
            }
        }
    }
    out
}

/// Packs `W_hh` `[2, 4*H, H]` (PyTorch `[i, f, g, o]` row order per direction) into
/// `[2, H/2, H, 8]` of `uvec4` (FP16) `u32` words for `vk_bilstm_gpu.comp`.
pub fn pack_bilstm_whh_f16_words(w_hh: &[f32], h_dim: usize) -> Vec<u32> {
    assert_eq!(h_dim % 2, 0);
    let h_half = h_dim / 2;
    let mut out = Vec::with_capacity(2 * h_half * h_dim * 4);
    for dir in 0..2 {
        let dir_base = dir * (4 * h_dim) * h_dim;
        for j in 0..h_half {
            let je = j * 2;
            let jo = j * 2 + 1;
            for u in 0..h_dim {
                let mut e = [0.0f32; 4];
                let mut o = [0.0f32; 4];
                for g in 0..4 {
                    let row = dir_base + (g * h_dim + u) * h_dim;
                    e[g] = w_hh[row + je].clamp(-65504.0, 65504.0);
                    o[g] = w_hh[row + jo].clamp(-65504.0, 65504.0);
                }
                out.push((f32_to_f16(e[0]) as u32) | ((f32_to_f16(e[1]) as u32) << 16));
                out.push((f32_to_f16(e[2]) as u32) | ((f32_to_f16(e[3]) as u32) << 16));
                out.push((f32_to_f16(o[0]) as u32) | ((f32_to_f16(o[1]) as u32) << 16));
                out.push((f32_to_f16(o[2]) as u32) | ((f32_to_f16(o[3]) as u32) << 16));
            }
        }
    }
    out
}

/// Reorders `W_ih` `[2, 4*H, D_in]` and `bias` `[2, 4*H]` (PyTorch `[i, f, g, o]` row order per
/// direction) into `[2*H*4, D_in]` order `(dir, u, [i,f,g,o])` so GEMM v3 output `vec4` maps
/// directly to `gates_ih[t, dir, u]` = `(i, f, g, o)`.
pub fn pack_bilstm_wih_rows(
    w_ih_fwd: &[f32],
    w_ih_bwd: &[f32],
    b_fwd: &[f32],
    b_bwd: &[f32],
    d_in: usize,
    h_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = 2 * 4 * h_dim;
    let mut w_re = vec![0.0f32; n * d_in];
    let mut b_re = vec![0.0f32; n];
    for (dir, (w_ih, bias)) in [(w_ih_fwd, b_fwd), (w_ih_bwd, b_bwd)].iter().enumerate() {
        for u in 0..h_dim {
            for g in 0..4 {
                let dst_row = (dir * h_dim + u) * 4 + g;
                b_re[dst_row] = bias[g * h_dim + u];
                let dst = &mut w_re[dst_row * d_in..(dst_row + 1) * d_in];
                let src = &w_ih[(g * h_dim + u) * d_in..(g * h_dim + u + 1) * d_in];
                dst.copy_from_slice(src);
            }
        }
    }
    (w_re, b_re)
}
