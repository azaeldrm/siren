// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)

//! IEEE FP32<->FP16 helpers, power-of-2 HMX scaling, and pre-packed weight tile builders.

/// Maximum finite IEEE-754 binary16 magnitude.
pub const F16_MAX: f32 = 65504.0;

/// Elements (`u16`) per 32x32 HMX FP16 weight tile (2048 bytes).
pub const HMX_TILE_ELEMS: usize = 32 * 32;

/// Convert IEEE-754 binary16 bits to `f32` (handles normals, subnormals, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    siren_core::gguf::quant::f16_to_f32(bits)
}

/// Convert `f32` to IEEE-754 binary16 bits with round-to-nearest-even,
/// subnormal handling, NaN mapped to `+0.0`, and clamping to `[-65504.0, +65504.0]`.
#[inline]
pub fn f32_to_f16_clamped(x: f32) -> u16 {
    if x.is_nan() {
        return 0;
    }
    let xc = x.clamp(-F16_MAX, F16_MAX);
    let bits = xc.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let src_exp = ((bits >> 23) & 0xFF) as i32;
    let src_mant = bits & 0x007F_FFFF;

    // Convert exponent relative to binary16 bias (15).
    let dst_exp_cand = src_exp - 127 + 15;
    if (1..31).contains(&dst_exp_cand) {
        let mut dst_exp = dst_exp_cand as u16;
        let mut dst_mant = (src_mant >> 13) as u16;
        let round_bits = src_mant & 0x1FFF;
        if round_bits > 0x1000 || (round_bits == 0x1000 && (dst_mant & 1) != 0) {
            dst_mant += 1;
            if dst_mant >= 1024 {
                dst_mant = 0;
                dst_exp += 1;
            }
        }
        if dst_exp >= 31 {
            return sign | 0x7BFF;
        }
        return sign | (dst_exp << 10) | dst_mant;
    }

    if dst_exp_cand >= 31 {
        return sign | 0x7BFF;
    }

    // Subnormal or underflow to signed zero.
    let mut significand = src_mant;
    let mut shift = (127 - 15) - src_exp;
    if src_exp != 0 {
        significand |= 0x0080_0000;
        shift += 1;
    }
    if shift > 23 {
        return sign;
    }
    let sticky = if shift > 0 && (significand << (32 - shift)) != 0 {
        1u32
    } else {
        0u32
    };
    let denorm_sig = (significand >> shift) | sticky;
    let mut dst_mant = (denorm_sig >> 13) as u16;
    let round_bits = denorm_sig & 0x1FFF;
    if round_bits > 0x1000 || (round_bits == 0x1000 && (dst_mant & 1) != 0) {
        dst_mant += 1;
    }
    let dst_exp = if dst_mant >= 1024 {
        dst_mant = 0;
        1u16
    } else {
        0u16
    };
    sign | (dst_exp << 10) | dst_mant
}

/// Compute an exact power-of-2 scale pair `(s, 1.0 / s)` such that `amax / s <= 2.0`
/// for finite `amax > 0`.
///
/// For all normal `amax`, `1.0 <= amax / s < 2.0`, preventing both FP16 overflow
/// and subnormal precision loss when pre-scaling HMX weight tiles.
#[inline]
pub fn pow2_scale_for_max(amax: f32) -> (f32, f32) {
    if !amax.is_finite() || amax <= 0.0 {
        return (1.0, 1.0);
    }
    let bits = amax.to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    let exp = if raw_exp == 0 {
        // Subnormal f32: clamp to lowest normal power-of-2 scale so s and 1/s stay exact & finite.
        -126
    } else {
        (raw_exp - 127).clamp(-126, 127)
    };
    let s = f32::from_bits(((exp + 127) as u32) << 23);
    let inv_s = if exp <= 126 {
        f32::from_bits(((-exp + 127) as u32) << 23)
    } else {
        1.0 / s
    };
    (s, inv_s)
}

/// HMX FP16 weight tile element offset for local `(lk, ln)` in `0..32 x 0..32`.
#[inline]
pub const fn hmx_weight_tile_idx(lk: usize, ln: usize) -> usize {
    (lk >> 1) * 64 + ln * 2 + (lk & 1)
}

/// Pre-pack a row-major GEMM weight matrix `[n, k]` into HMX 32x32 FP16 tiles.
///
/// Returns `(w_tiles, sw)` where:
/// - `w_tiles` has layout `[nt][kt][1024]` (`nt = ceil(n / 32)`, `kt = ceil(k / 32)`).
/// - `sw` has length `nt * 32`, with power-of-2 row scales for `0..n` and `0.0` for pad rows.
pub fn pack_hmx_gemm_weights_f32(w_nk: &[f32], n: usize, k: usize) -> (Vec<u16>, Vec<f32>) {
    assert!(
        w_nk.len() >= n.checked_mul(k).expect("gemm weight size overflow"),
        "gemm weight buffer too short"
    );
    let nt = n.div_ceil(32);
    let kt = k.div_ceil(32);
    let n_pad = nt * 32;
    let mut w_tiles = vec![0u16; nt * kt * HMX_TILE_ELEMS];
    let mut sw = vec![0.0f32; n_pad];

    for row in 0..n {
        let w_row = &w_nk[row * k..(row + 1) * k];
        let mut amax = 0.0f32;
        for &v in w_row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let (s, inv_s) = pow2_scale_for_max(amax);
        sw[row] = s;

        let nt_i = row / 32;
        let ln = row % 32;
        let row_tile_base = nt_i * kt * HMX_TILE_ELEMS;

        for (col, &v) in w_row.iter().enumerate() {
            let kt_i = col / 32;
            let lk = col % 32;
            let off = row_tile_base + kt_i * HMX_TILE_ELEMS + hmx_weight_tile_idx(lk, ln);
            w_tiles[off] = f32_to_f16_clamped(v * inv_s);
        }
    }

    (w_tiles, sw)
}

/// Pre-pack a `conv1d` weight tensor `[c_out, c_in, kernel]` (matching `siren-cpu::conv`)
/// into HMX 32x32 FP16 tiles.
///
/// Returns `(w_tiles, sw)` where:
/// - `w_tiles` has layout `[nt][kernel][kc][1024]` (`nt = ceil(c_out / 32)`, `kc = ceil(c_in / 32)`).
/// - `sw` has length `nt * 32`, with one power-of-2 scale per output channel across all
///   `(c_in, kernel)` taps, and `0.0` for pad channels.
pub fn pack_hmx_conv1d_weights_f32(
    w_oik: &[f32],
    c_out: usize,
    c_in: usize,
    kernel: usize,
) -> (Vec<u16>, Vec<f32>) {
    let expected = c_out
        .checked_mul(c_in)
        .and_then(|v| v.checked_mul(kernel))
        .expect("conv1d weight size overflow");
    assert!(w_oik.len() >= expected, "conv1d weight buffer too short");

    let nt = c_out.div_ceil(32);
    let kc = c_in.div_ceil(32);
    let c_out_pad = nt * 32;
    let mut w_tiles = vec![0u16; nt * kernel * kc * HMX_TILE_ELEMS];
    let mut sw = vec![0.0f32; c_out_pad];

    for oc in 0..c_out {
        let oc_base = oc * c_in * kernel;
        let oc_slice = &w_oik[oc_base..oc_base + c_in * kernel];
        let mut amax = 0.0f32;
        for &v in oc_slice {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let (s, inv_s) = pow2_scale_for_max(amax);
        sw[oc] = s;

        let nt_i = oc / 32;
        let ln = oc % 32;
        let nt_base = nt_i * kernel * kc * HMX_TILE_ELEMS;

        for ic in 0..c_in {
            let kc_i = ic / 32;
            let lk = ic % 32;
            let inner = hmx_weight_tile_idx(lk, ln);
            let w_ic_base = ic * kernel;
            for tap in 0..kernel {
                let off = nt_base + (tap * kc + kc_i) * HMX_TILE_ELEMS + inner;
                w_tiles[off] = f32_to_f16_clamped(oc_slice[w_ic_base + tap] * inv_s);
            }
        }
    }

    (w_tiles, sw)
}

/// Pre-pack a `conv_transpose1d` upsample weight tensor `[c_in, c_out, kernel]`
/// (matching `siren-cpu::conv`) into HMX GEMM tiles of shape `[kernel * c_out, c_in]`.
///
/// Output rows are ordered `row = k * c_out + o` (`k = half * stride + r`, `0 <= k < kernel`,
/// `0 <= o < c_out`), matching the wire contract in `dsp/siren_wire.h`.
pub fn pack_hmx_convt1d_upsample_weights_f32(
    w_iok: &[f32],
    c_in: usize,
    c_out: usize,
    kernel: usize,
) -> (Vec<u16>, Vec<f32>) {
    let expected = c_in
        .checked_mul(c_out)
        .and_then(|v| v.checked_mul(kernel))
        .expect("convt1d weight size overflow");
    assert!(w_iok.len() >= expected, "convt1d weight buffer too short");

    let n_mm = kernel
        .checked_mul(c_out)
        .expect("convt1d GEMM row count overflow");
    let mut w_nk = vec![0.0f32; n_mm.checked_mul(c_in).expect("convt1d GEMM size overflow")];

    for ic in 0..c_in {
        let ic_base = ic * c_out * kernel;
        for oc in 0..c_out {
            let oc_base = ic_base + oc * kernel;
            for k in 0..kernel {
                let row = k * c_out + oc;
                w_nk[row * c_in + ic] = w_iok[oc_base + k];
            }
        }
    }

    pack_hmx_gemm_weights_f32(&w_nk, n_mm, c_in)
}

/// Pre-pack a BiLSTM recurrent weight matrix `[4 * hidden, hidden]` (gate order `i, f, g, o`)
/// into transposed `[hidden, 4 * hidden]` IEEE FP16 values with per-gate power-of-2 scales.
///
/// Returns `(w_hh_f16, sw)` where:
/// - `w_hh_f16` stores `w_hh[g, k] * inv_sw[g]` at index `k * (4 * hidden) + g`.
/// - `sw` has length `4 * hidden`, with exact power-of-2 scales per gate row.
pub fn pack_hmx_bilstm_whh_f32(w_hh_4h_h: &[f32], hidden: usize) -> (Vec<u16>, Vec<f32>) {
    let h4 = 4usize
        .checked_mul(hidden)
        .expect("bilstm gate count overflow");
    let expected = h4.checked_mul(hidden).expect("bilstm w_hh size overflow");
    assert!(w_hh_4h_h.len() >= expected, "bilstm w_hh buffer too short");

    let mut w_out = vec![0u16; expected];
    let mut sw = vec![0.0f32; h4];

    for g in 0..h4 {
        let row = &w_hh_4h_h[g * hidden..(g + 1) * hidden];
        let mut amax = 0.0f32;
        for &v in row {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let (s, inv_s) = pow2_scale_for_max(amax);
        sw[g] = s;
        for (k, &v) in row.iter().enumerate() {
            w_out[k * h4 + g] = f32_to_f16_clamped(v * inv_s);
        }
    }

    (w_out, sw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_clamp_and_round_nearest_even() {
        assert_eq!(f32_to_f16_clamped(f32::NAN), 0);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(1e9)), F16_MAX);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(-1e9)), -F16_MAX);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(f32::INFINITY)), F16_MAX);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(f32::NEG_INFINITY)), -F16_MAX);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(1.0)), 1.0);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(-2.5)), -2.5);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(0.0)), 0.0);

        // Subnormal round-trip check
        let tiny = 2.0f32.powi(-20);
        let h = f32_to_f16_clamped(tiny);
        assert_eq!(f16_to_f32(h), tiny);

        // Smallest positive subnormal 2^-24
        let min_sub = 2.0f32.powi(-24);
        let h_sub = f32_to_f16_clamped(min_sub);
        assert_eq!(h_sub, 1);
        assert_eq!(f16_to_f32(h_sub), min_sub);

        // Round-to-nearest-even tie: 1.0 + 2^-11 rounds to even (1.0),
        // 1.0 + 2^-10 + 2^-11 rounds to even (1.0 + 2^-9).
        let tie_even = 1.0 + 2.0f32.powi(-11);
        assert_eq!(f16_to_f32(f32_to_f16_clamped(tie_even)), 1.0);
        let tie_odd = 1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11);
        assert_eq!(
            f16_to_f32(f32_to_f16_clamped(tie_odd)),
            1.0 + 2.0f32.powi(-9)
        );
    }

    #[test]
    fn pow2_scale_bounds_normal_and_extremes() {
        for &amax in &[1e-30f32, 1e-4, 0.25, 1.0, 1.5, 2.0, 5000.0, 1e20] {
            let (s, inv_s) = pow2_scale_for_max(amax);
            assert!(s.is_finite() && s > 0.0);
            assert!(inv_s.is_finite() && inv_s > 0.0);
            assert_eq!(s.to_bits() & 0x007F_FFFF, 0, "s must be exact power of 2");
            assert_eq!(
                inv_s.to_bits() & 0x007F_FFFF,
                0,
                "inv_s must be exact power of 2"
            );
            let scaled = amax * inv_s;
            assert!((1.0..2.0).contains(&scaled), "amax={amax} scaled={scaled}");
        }
        assert_eq!(pow2_scale_for_max(0.0), (1.0, 1.0));
        assert_eq!(pow2_scale_for_max(-1.0), (1.0, 1.0));
        assert_eq!(pow2_scale_for_max(f32::NAN), (1.0, 1.0));
    }

    #[test]
    fn gemm_tile_coordinates_and_pad_rows() {
        let n = 35;
        let k = 37;
        let mut w = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                w[r * k + c] =
                    (r as f32 * 0.5 - c as f32 * 0.25) * if r == 33 { 1024.0 } else { 1.0 };
            }
        }
        let (tiles, sw) = pack_hmx_gemm_weights_f32(&w, n, k);
        assert_eq!(sw.len(), 64);
        assert_eq!(tiles.len(), 2 * 2 * HMX_TILE_ELEMS);
        for &pad_s in &sw[n..] {
            assert_eq!(pad_s, 0.0);
        }

        for r in 0..n {
            let nt_i = r / 32;
            let ln = r % 32;
            for c in 0..k {
                let kt_i = c / 32;
                let lk = c % 32;
                let idx = (nt_i * 2 + kt_i) * HMX_TILE_ELEMS + (lk >> 1) * 64 + ln * 2 + (lk & 1);
                let recon = f16_to_f32(tiles[idx]) * sw[r];
                let orig = w[r * k + c];
                let err = (recon - orig).abs();
                assert!(
                    err <= orig.abs() * 1e-3 + 1e-3,
                    "r={r} c={c} recon={recon} orig={orig}"
                );
            }
        }
    }

    #[test]
    fn conv1d_tile_coordinates_tap_major() {
        let (c_out, c_in, kernel) = (33, 34, 5);
        let mut w = vec![0.0f32; c_out * c_in * kernel];
        for oc in 0..c_out {
            for ic in 0..c_in {
                for tap in 0..kernel {
                    w[(oc * c_in + ic) * kernel + tap] =
                        (oc as f32 + 1.0) * 0.1 + (ic as f32) * 0.01 + (tap as f32) * 0.5;
                }
            }
        }
        let (tiles, sw) = pack_hmx_conv1d_weights_f32(&w, c_out, c_in, kernel);
        let nt = 2;
        let kc = 2;
        assert_eq!(sw.len(), 64);
        assert_eq!(tiles.len(), nt * kernel * kc * HMX_TILE_ELEMS);
        for oc in 0..c_out {
            let nt_i = oc / 32;
            let ln = oc % 32;
            for tap in 0..kernel {
                for ic in 0..c_in {
                    let kc_i = ic / 32;
                    let lk = ic % 32;
                    let off = ((nt_i * kernel + tap) * kc + kc_i) * HMX_TILE_ELEMS
                        + (lk >> 1) * 64
                        + ln * 2
                        + (lk & 1);
                    let recon = f16_to_f32(tiles[off]) * sw[oc];
                    let orig = w[(oc * c_in + ic) * kernel + tap];
                    assert!((recon - orig).abs() <= orig.abs() * 1e-3 + 1e-3);
                }
            }
        }
    }

    #[test]
    fn convt1d_upsample_row_mapping() {
        let (c_in, c_out, stride) = (4, 3, 2);
        let kernel = 2 * stride;
        let mut w = vec![0.0f32; c_in * c_out * kernel];
        for ic in 0..c_in {
            for oc in 0..c_out {
                for k in 0..kernel {
                    w[(ic * c_out + oc) * kernel + k] = (k * 100 + oc * 10 + ic) as f32;
                }
            }
        }
        let (tiles, sw) = pack_hmx_convt1d_upsample_weights_f32(&w, c_in, c_out, kernel);
        let n_mm = kernel * c_out;
        assert_eq!(sw.len(), 32);
        assert_eq!(tiles.len(), HMX_TILE_ELEMS);
        for k in 0..kernel {
            for oc in 0..c_out {
                let row = k * c_out + oc;
                for ic in 0..c_in {
                    let idx = hmx_weight_tile_idx(ic, row);
                    let recon = f16_to_f32(tiles[idx]) * sw[row];
                    let orig = w[(ic * c_out + oc) * kernel + k];
                    assert!((recon - orig).abs() <= orig.abs() * 1e-3 + 1e-3);
                }
            }
        }
        assert!(sw[n_mm..].iter().all(|&v| v == 0.0));
    }
}
