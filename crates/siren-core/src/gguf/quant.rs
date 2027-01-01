// Adapted from Roar (MIT)

use crate::error::{SirenError, SirenResult};
use crate::gguf::kv::GgufType;

pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

pub const Q4_0_BLOCK_ELEMS: usize = 32;
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, inf, NaN).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize mantissa.
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }

    if exp == 0x1F {
        let f_exp = 0xFFu32 << 23;
        let f_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | f_exp | f_mant);
    }

    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        let nan_m = ((mant >> 13) as u16) | 1;
        return sign | 0x7C00 | nan_m;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        // Subnormal half.
        let full = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_bit = 1u32 << (shift - 1);
        let rounded = full + half_bit - 1 + ((full >> shift) & 1);
        return sign | ((rounded >> shift) as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 0x0000_1000u32;
    let rounded = mant + round_bit - 1 + ((mant >> 13) & 1);
    let h_mant = rounded >> 13;
    sign | ((h_exp + h_mant) as u16)
}

/// bfloat16 -> f32.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Read the f32 scale of one 34-byte Q8_0 block (`[f16 scale (2B), i8 qs[32] (32B)]`).
#[inline]
pub fn q8_0_block_scale(block: &[u8]) -> f32 {
    debug_assert!(block.len() >= Q8_0_BLOCK_BYTES);
    let d_bits = u16::from_le_bytes([block[0], block[1]]);
    f16_to_f32(d_bits)
}

/// Dequantize a contiguous slice of `Q8_0` blocks into `out` (`out.len() == n_blocks * 32`).
pub fn dequantize_q8_0(src: &[u8], out: &mut [f32]) -> SirenResult<()> {
    if !out.len().is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(SirenError::invalid_use(
            "Q8_0 output len not multiple of 32",
        ));
    }
    let n_blocks = out.len() / Q8_0_BLOCK_ELEMS;
    let needed = n_blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| SirenError::bad_file("Q8_0 byte size overflow"))?;
    if src.len() < needed {
        return Err(SirenError::bad_file("Q8_0 buffer too short"));
    }
    for b in 0..n_blocks {
        let blk = &src[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d = q8_0_block_scale(blk);
        let dst = &mut out[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        for i in 0..Q8_0_BLOCK_ELEMS {
            dst[i] = f32::from(blk[2 + i] as i8) * d;
        }
    }
    Ok(())
}

/// Quantize `src` (length multiple of 32) into `Q8_0` blocks (`dst.len() >= (src.len()/32)*34`).
pub fn quantize_q8_0(src: &[f32], dst: &mut [u8]) -> SirenResult<()> {
    if !src.len().is_multiple_of(Q8_0_BLOCK_ELEMS) {
        return Err(SirenError::invalid_use("Q8_0 input len not multiple of 32"));
    }
    let n_blocks = src.len() / Q8_0_BLOCK_ELEMS;
    let needed = n_blocks
        .checked_mul(Q8_0_BLOCK_BYTES)
        .ok_or_else(|| SirenError::invalid_use("Q8_0 byte size overflow"))?;
    if dst.len() < needed {
        return Err(SirenError::invalid_use("Q8_0 output buffer too short"));
    }
    for b in 0..n_blocks {
        let s = &src[b * Q8_0_BLOCK_ELEMS..(b + 1) * Q8_0_BLOCK_ELEMS];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut dst[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
        let d_bits = f32_to_f16(d).to_le_bytes();
        blk[0] = d_bits[0];
        blk[1] = d_bits[1];
        for i in 0..Q8_0_BLOCK_ELEMS {
            let q = (s[i] * id).round().clamp(-127.0, 127.0) as i8;
            blk[2 + i] = q as u8;
        }
    }
    Ok(())
}

/// Dequantize a contiguous slice of `Q4_0` blocks (`[f16 scale (2B), nibbles[16]]`, split-half layout:
/// low nibbles -> `0..16`, high nibbles -> `16..32`, signed offset `-8`).
pub fn dequantize_q4_0(src: &[u8], out: &mut [f32]) -> SirenResult<()> {
    if !out.len().is_multiple_of(Q4_0_BLOCK_ELEMS) {
        return Err(SirenError::invalid_use(
            "Q4_0 output len not multiple of 32",
        ));
    }
    let n_blocks = out.len() / Q4_0_BLOCK_ELEMS;
    let needed = n_blocks
        .checked_mul(Q4_0_BLOCK_BYTES)
        .ok_or_else(|| SirenError::bad_file("Q4_0 byte size overflow"))?;
    if src.len() < needed {
        return Err(SirenError::bad_file("Q4_0 buffer too short"));
    }
    for b in 0..n_blocks {
        let blk = &src[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * Q4_0_BLOCK_ELEMS..(b + 1) * Q4_0_BLOCK_ELEMS];
        for i in 0..16 {
            let byte = blk[2 + i];
            let lo = i32::from(byte & 0x0F) - 8;
            let hi = i32::from(byte >> 4) - 8;
            dst[i] = (lo as f32) * d;
            dst[i + 16] = (hi as f32) * d;
        }
    }
    Ok(())
}

/// Dequantize raw tensor bytes of type `F32`, `F16`, `BF16`, `Q8_0`, or `Q4_0` into `Vec<f32>`.
pub fn dequantize_tensor_to_f32(
    dtype: GgufType,
    bytes: &[u8],
    n_elems: usize,
) -> SirenResult<Vec<f32>> {
    match dtype {
        GgufType::F32 => {
            let needed = n_elems
                .checked_mul(4)
                .ok_or_else(|| SirenError::bad_file("F32 tensor byte size overflow"))?;
            if bytes.len() < needed {
                return Err(SirenError::bad_file("F32 tensor bytes truncated"));
            }
            let mut out = vec![0.0f32; n_elems];
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 4;
                *dst = f32::from_le_bytes([
                    bytes[off],
                    bytes[off + 1],
                    bytes[off + 2],
                    bytes[off + 3],
                ]);
            }
            Ok(out)
        }
        GgufType::F16 => {
            let needed = n_elems
                .checked_mul(2)
                .ok_or_else(|| SirenError::bad_file("F16 tensor byte size overflow"))?;
            if bytes.len() < needed {
                return Err(SirenError::bad_file("F16 tensor bytes truncated"));
            }
            let mut out = vec![0.0f32; n_elems];
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 2;
                *dst = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
            }
            Ok(out)
        }
        GgufType::BF16 => {
            let needed = n_elems
                .checked_mul(2)
                .ok_or_else(|| SirenError::bad_file("BF16 tensor byte size overflow"))?;
            if bytes.len() < needed {
                return Err(SirenError::bad_file("BF16 tensor bytes truncated"));
            }
            let mut out = vec![0.0f32; n_elems];
            for (i, dst) in out.iter_mut().enumerate() {
                let off = i * 2;
                *dst = bf16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
            }
            Ok(out)
        }
        GgufType::Q8_0 => {
            if !n_elems.is_multiple_of(Q8_0_BLOCK_ELEMS) {
                return Err(SirenError::invalid_use(
                    "Q8_0 output len not multiple of 32",
                ));
            }
            let needed = (n_elems / Q8_0_BLOCK_ELEMS)
                .checked_mul(Q8_0_BLOCK_BYTES)
                .ok_or_else(|| SirenError::bad_file("Q8_0 tensor byte size overflow"))?;
            if bytes.len() < needed {
                return Err(SirenError::bad_file("Q8_0 buffer too short"));
            }
            let mut out = vec![0.0f32; n_elems];
            dequantize_q8_0(bytes, &mut out)?;
            Ok(out)
        }
        GgufType::Q4_0 => {
            if !n_elems.is_multiple_of(Q4_0_BLOCK_ELEMS) {
                return Err(SirenError::invalid_use(
                    "Q4_0 output len not multiple of 32",
                ));
            }
            let needed = (n_elems / Q4_0_BLOCK_ELEMS)
                .checked_mul(Q4_0_BLOCK_BYTES)
                .ok_or_else(|| SirenError::bad_file("Q4_0 tensor byte size overflow"))?;
            if bytes.len() < needed {
                return Err(SirenError::bad_file("Q4_0 buffer too short"));
            }
            let mut out = vec![0.0f32; n_elems];
            dequantize_q4_0(bytes, &mut out)?;
            Ok(out)
        }
        other => Err(SirenError::bad_file(format!(
            "unsupported dtype for dequantize_tensor_to_f32: {other:?}"
        ))),
    }
}

/// Dequantize a single row (length `cols`) from a quantized/float weight matrix `[rows, cols]`.
pub fn dequantize_row_to_f32(
    dtype: GgufType,
    row_bytes: &[u8],
    out: &mut [f32],
) -> SirenResult<()> {
    let cols = out.len();
    match dtype {
        GgufType::F32 => {
            let needed = cols
                .checked_mul(4)
                .ok_or_else(|| SirenError::bad_file("F32 row byte size overflow"))?;
            if row_bytes.len() < needed {
                return Err(SirenError::bad_file("F32 row truncated"));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let o = i * 4;
                *dst = f32::from_le_bytes([
                    row_bytes[o],
                    row_bytes[o + 1],
                    row_bytes[o + 2],
                    row_bytes[o + 3],
                ]);
            }
            Ok(())
        }
        GgufType::F16 => {
            let needed = cols
                .checked_mul(2)
                .ok_or_else(|| SirenError::bad_file("F16 row byte size overflow"))?;
            if row_bytes.len() < needed {
                return Err(SirenError::bad_file("F16 row truncated"));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let o = i * 2;
                *dst = f16_to_f32(u16::from_le_bytes([row_bytes[o], row_bytes[o + 1]]));
            }
            Ok(())
        }
        GgufType::BF16 => {
            let needed = cols
                .checked_mul(2)
                .ok_or_else(|| SirenError::bad_file("BF16 row byte size overflow"))?;
            if row_bytes.len() < needed {
                return Err(SirenError::bad_file("BF16 row truncated"));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let o = i * 2;
                *dst = bf16_to_f32(u16::from_le_bytes([row_bytes[o], row_bytes[o + 1]]));
            }
            Ok(())
        }
        GgufType::Q8_0 => dequantize_q8_0(row_bytes, out),
        GgufType::Q4_0 => dequantize_q4_0(row_bytes, out),
        other => Err(SirenError::bad_file(format!(
            "unsupported dtype for dequantize_row_to_f32: {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_normal_subnormal_special() {
        for &v in &[
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            65504.0,
            -65504.0,
            6.1035156e-5,
            5.9604645e-8,
        ] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert_eq!(back.to_bits(), v.to_bits(), "v={v} h=0x{h:04x} back={back}");
        }
        assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
        assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00).is_sign_negative());
        assert!(f16_to_f32(0x7E00).is_nan());
    }

    #[test]
    fn q8_0_roundtrip_accuracy() {
        let mut src = [0.0f32; 64];
        for (i, x) in src.iter_mut().enumerate() {
            *x = (i as f32 - 31.5) * 0.125;
        }
        let mut buf = [0u8; 2 * Q8_0_BLOCK_BYTES];
        quantize_q8_0(&src, &mut buf).unwrap();
        let mut dst = [0.0f32; 64];
        dequantize_q8_0(&buf, &mut dst).unwrap();
        for (a, b) in src.iter().zip(dst.iter()) {
            assert!((a - b).abs() < 0.05, "a={a} b={b}");
        }
    }

    #[test]
    fn q4_0_dequant_layout() {
        let mut blk = [0u8; Q4_0_BLOCK_BYTES];
        let scale = f32_to_f16(0.5).to_le_bytes();
        blk[0] = scale[0];
        blk[1] = scale[1];
        for i in 0..16 {
            // low = 9 (+1), high = 6 (-2)
            blk[2 + i] = (6u8 << 4) | 9u8;
        }
        let mut out = [0.0f32; 32];
        dequantize_q4_0(&blk, &mut out).unwrap();
        for i in 0..16 {
            assert!((out[i] - 0.5).abs() < 1e-6);
            assert!((out[i + 16] + 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn bf16_conversion_normal_special_and_damaged() {
        let cases: &[(u16, f32)] = &[
            (0x0000, 0.0),
            (0x3F80, 1.0),
            (0xBF80, -1.0),
            (0x4049, 3.140_625),
            (0x3E80, 0.25),
        ];
        for &(bits, expected) in cases {
            assert_eq!(bf16_to_f32(bits).to_bits(), expected.to_bits());
        }
        assert_eq!(bf16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert!(bf16_to_f32(0x7F80).is_infinite() && bf16_to_f32(0x7F80).is_sign_positive());
        assert!(bf16_to_f32(0xFF80).is_infinite() && bf16_to_f32(0xFF80).is_sign_negative());
        assert!(bf16_to_f32(0x7FC0).is_nan());

        let mut raw = Vec::new();
        for &(bits, _) in cases {
            raw.extend_from_slice(&bits.to_le_bytes());
        }
        let decoded = dequantize_tensor_to_f32(GgufType::BF16, &raw, cases.len()).unwrap();
        for (got, &(_, expected)) in decoded.iter().zip(cases.iter()) {
            assert_eq!(got.to_bits(), expected.to_bits());
        }
        let mut row = vec![0.0f32; cases.len()];
        dequantize_row_to_f32(GgufType::BF16, &raw, &mut row).unwrap();
        assert_eq!(row, decoded);

        // Truncated and overflowing BF16 buffers must return errors, never panic.
        assert!(
            dequantize_tensor_to_f32(GgufType::BF16, &raw[..raw.len() - 1], cases.len()).is_err()
        );
        assert!(dequantize_tensor_to_f32(GgufType::BF16, &[], usize::MAX).is_err());
        assert!(dequantize_row_to_f32(GgufType::BF16, &raw[..raw.len() - 1], &mut row).is_err());
    }

    #[test]
    fn dequantize_tensor_rejects_overflow_and_truncation() {
        assert!(dequantize_tensor_to_f32(GgufType::F32, &[], usize::MAX).is_err());
        assert!(dequantize_tensor_to_f32(GgufType::F16, &[], usize::MAX).is_err());
        assert!(dequantize_tensor_to_f32(GgufType::Q8_0, &[0u8; 33], 32).is_err());
        assert!(dequantize_tensor_to_f32(GgufType::Q4_0, &[0u8; 17], 32).is_err());
        assert!(dequantize_tensor_to_f32(GgufType::Q8_0, &[], 31).is_err());
    }
}
