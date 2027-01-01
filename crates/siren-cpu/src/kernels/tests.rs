use super::linear_q8::{dot_q8_0_q8_0_scalar, quantize_row_q8_0_scalar};
use super::*;
use crate::pool::CpuPool;
use siren_core::gguf::quant::{
    Q8_0_BLOCK_BYTES, bf16_to_f32, dequantize_q8_0, f16_to_f32, f32_to_f16, quantize_q8_0,
};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn bf16_from_f32(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

#[test]
fn test_quantize_matrix_avx2_matches_scalar() {
    let mut rng = Rng::new(0x1234_5678);
    let pool = CpuPool::new(4);
    for &(m, k) in &[(1, 32), (3, 96), (17, 768)] {
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-3.0, 3.0)).collect();
        let mut qm = QuantizedMatrix::new();
        quantize_matrix_q8_0(&pool, &x, m, k, &mut qm);

        let nb = k / 32;
        let mut ref_scales = vec![0.0f32; m * nb];
        let mut ref_qs = vec![0i8; m * k];
        for r in 0..m {
            quantize_row_q8_0_scalar(
                &x[r * k..(r + 1) * k],
                &mut ref_scales[r * nb..(r + 1) * nb],
                &mut ref_qs[r * k..(r + 1) * k],
            );
        }

        for i in 0..m * nb {
            assert_eq!(
                qm.scales[i].to_bits(),
                ref_scales[i].to_bits(),
                "scale bit mismatch at {i}: {} vs {}",
                qm.scales[i],
                ref_scales[i]
            );
        }
        for i in 0..m * k {
            assert_eq!(
                qm.qs[i], ref_qs[i],
                "q mismatch at {i}: {} vs {}",
                qm.qs[i], ref_qs[i]
            );
        }
    }
}

#[test]
fn test_linear_q8_0_matches_scalar_and_f32_ref() {
    let mut rng = Rng::new(0xDEAD_BEEF);
    let pool = CpuPool::new(4);

    let shapes = [
        (1, 32, 1),
        (1, 32, 4),
        (1, 32, 7),
        (3, 32, 7),
        (4, 768, 7),
        (17, 768, 19),
        (1, 1280, 13),
        (138, 768, 64),
    ];

    for &(m, k, n) in &shapes {
        let nb = k / 32;
        let row_bytes = nb * 34;
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.5, 0.5)).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.f32(-0.2, 0.2)).collect();
        let mut w_q8 = vec![0u8; n * row_bytes];
        for ni in 0..n {
            quantize_q8_0(
                &w_f32[ni * k..(ni + 1) * k],
                &mut w_q8[ni * row_bytes..(ni + 1) * row_bytes],
            )
            .unwrap();
        }

        // Test prequantized path against exact scalar Q8_0 x Q8_0 reference.
        let mut xq = QuantizedMatrix::new();
        quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
        let mut out = vec![0.0f32; m * n];
        linear_q8_0_prequant(&pool, &xq, &w_q8, Some(&bias), n, &mut out);

        let mut max_q8_diff = 0.0f32;
        for mi in 0..m {
            for ni in 0..n {
                let ref_v = dot_q8_0_q8_0_scalar(
                    &xq.scales[mi * nb..(mi + 1) * nb],
                    &xq.qs[mi * k..(mi + 1) * k],
                    &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                    nb,
                ) + bias[ni];
                let d = (out[mi * n + ni] - ref_v).abs();
                if d > max_q8_diff {
                    max_q8_diff = d;
                }
            }
        }
        assert!(
            max_q8_diff < 1e-4,
            "shape ({m},{k},{n}) max Q8 scalar diff = {max_q8_diff}"
        );

        // Also test linear_q8_0 vs f32-dequantized weight reference.
        if m * n * k <= 17 * 768 * 19 {
            let mut w_deq = vec![0.0f32; n * k];
            for ni in 0..n {
                dequantize_q8_0(
                    &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                    &mut w_deq[ni * k..(ni + 1) * k],
                )
                .unwrap();
            }
            let mut out2 = vec![0.0f32; m * n];
            linear_q8_0(&pool, &x, &w_q8, Some(&bias), m, k, n, &mut out2);
            let mut max_deq_diff = 0.0f32;
            let mut max_mag = 1.0f32;
            for mi in 0..m {
                for ni in 0..n {
                    let ref_v =
                        dot_f32_scalar(&x[mi * k..(mi + 1) * k], &w_deq[ni * k..(ni + 1) * k])
                            + bias[ni];
                    max_mag = max_mag.max(ref_v.abs());
                    let d = (out2[mi * n + ni] - ref_v).abs();
                    if d > max_deq_diff {
                        max_deq_diff = d;
                    }
                }
            }
            assert!(
                max_deq_diff < 0.05 * max_mag,
                "shape ({m},{k},{n}) max deq diff = {max_deq_diff} (max_mag={max_mag})"
            );
        }
    }
}

#[test]
fn test_linear_q8_0_handles_neg128_weights() {
    let pool = CpuPool::new(2);
    let m = 5;
    let k = 64;
    let n = 6;
    let nb = k / 32;
    let row_bytes = nb * 34;

    let mut rng = Rng::new(0xCAFE_BABE);
    let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-2.0, 2.0)).collect();
    let mut w_q8 = vec![0u8; n * row_bytes];
    for ni in 0..n {
        for b in 0..nb {
            let off = ni * row_bytes + b * 34;
            let d_bits = f32_to_f16(0.125).to_le_bytes();
            w_q8[off] = d_bits[0];
            w_q8[off + 1] = d_bits[1];
            for i in 0..32 {
                // Sprinkle -128 weights throughout to verify exactness.
                let q: i8 = if (ni + b + i) % 3 == 0 {
                    -128
                } else {
                    ((i as i32 * 7 + ni as i32 * 13) % 255 - 127) as i8
                };
                w_q8[off + 2 + i] = q as u8;
            }
        }
    }

    let mut xq = QuantizedMatrix::new();
    quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
    let mut out = vec![0.0f32; m * n];
    linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);

    for mi in 0..m {
        for ni in 0..n {
            let ref_v = dot_q8_0_q8_0_scalar(
                &xq.scales[mi * nb..(mi + 1) * nb],
                &xq.qs[mi * k..(mi + 1) * k],
                &w_q8[ni * row_bytes..(ni + 1) * row_bytes],
                nb,
            );
            let d = (out[mi * n + ni] - ref_v).abs();
            assert!(
                d < 1e-4,
                "neg128 mismatch at ({mi},{ni}): {} vs {}",
                out[mi * n + ni],
                ref_v
            );
        }
    }
}

#[test]
fn test_linear_f32_f16_bf16_and_embeddings() {
    let mut rng = Rng::new(0x9999_1111);
    let pool = CpuPool::new(4);
    let (m, k, n) = (7, 53, 11);
    let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
    let w: Vec<f32> = (0..n * k).map(|_| rng.f32(-1.0, 1.0)).collect();
    let b: Vec<f32> = (0..n).map(|_| rng.f32(-0.5, 0.5)).collect();

    let mut out_f32 = vec![0.0f32; m * n];
    linear_f32(&pool, &x, &w, Some(&b), m, k, n, &mut out_f32);
    for mi in 0..m {
        for ni in 0..n {
            let ref_v = dot_f32_scalar(&x[mi * k..(mi + 1) * k], &w[ni * k..(ni + 1) * k]) + b[ni];
            assert!((out_f32[mi * n + ni] - ref_v).abs() < 1e-4);
        }
    }

    let w_f16: Vec<u16> = w.iter().map(|&v| f32_to_f16(v)).collect();
    let mut out_f16 = vec![0.0f32; m * n];
    linear_f16(&pool, &x, &w_f16, Some(&b), m, k, n, &mut out_f16);
    for mi in 0..m {
        for ni in 0..n {
            let mut ref_v = b[ni];
            for i in 0..k {
                ref_v += x[mi * k + i] * f16_to_f32(w_f16[ni * k + i]);
            }
            assert!((out_f16[mi * n + ni] - ref_v).abs() < 1e-5);
        }
    }

    let w_bf16: Vec<u16> = w.iter().map(|&v| bf16_from_f32(v)).collect();
    let mut out_bf16 = vec![0.0f32; m * n];
    linear_bf16(&pool, &x, &w_bf16, Some(&b), m, k, n, &mut out_bf16);
    for mi in 0..m {
        for ni in 0..n {
            let mut ref_v = b[ni];
            for i in 0..k {
                ref_v += x[mi * k + i] * bf16_to_f32(w_bf16[ni * k + i]);
            }
            assert!((out_bf16[mi * n + ni] - ref_v).abs() < 1e-5);
        }
    }

    // Embeddings
    let dim = 64;
    let row_bytes = (dim / 32) * 34;
    let ew: Vec<f32> = (0..5 * dim).map(|_| rng.f32(-1.0, 1.0)).collect();
    let mut eq = vec![0u8; 5 * row_bytes];
    for r in 0..5 {
        quantize_q8_0(
            &ew[r * dim..(r + 1) * dim],
            &mut eq[r * row_bytes..(r + 1) * row_bytes],
        )
        .unwrap();
    }
    let mut out_e = vec![0.0f32; dim];
    let mut ref_e = vec![0.0f32; dim];
    embed_lookup_q8_0(&eq, 3, dim, &mut out_e);
    dequantize_q8_0(&eq[3 * row_bytes..4 * row_bytes], &mut ref_e).unwrap();
    assert_eq!(out_e, ref_e);
    embed_lookup_f32(&ew, 2, dim, &mut out_e);
    assert_eq!(&out_e[..], &ew[2 * dim..3 * dim]);
}

#[test]
fn test_norms_activations_and_rope() {
    let mut rng = Rng::new(0x55AA_55AA);
    let rows = 5;
    let dim = 16;
    let eps = 2.441_406_2e-10_f32;
    let x: Vec<f32> = (0..rows * dim).map(|_| rng.f32(-2.0, 2.0)).collect();
    let w: Vec<f32> = (0..dim).map(|_| rng.f32(0.5, 1.5)).collect();
    let mut out = vec![0.0f32; rows * dim];
    rms_norm_rows(&x, &w, eps, rows, dim, &mut out);
    let mut inp = x.clone();
    rms_norm_inplace(&mut inp, &w, eps, rows, dim);
    for i in 0..rows * dim {
        assert!((out[i] - inp[i]).abs() < 1e-6);
    }
    // Check unit RMS after dividing out weight.
    for r in 0..rows {
        let mut ss = 0.0f64;
        for i in 0..dim {
            let u = f64::from(out[r * dim + i] / w[i]);
            ss += u * u;
        }
        assert!((ss / dim as f64 - 1.0).abs() < 1e-5);
    }

    let mut h = x.clone();
    rms_norm_heads_inplace(&mut h, &w[..8], eps, rows, 2, 8);
    let mut h_ref = vec![0.0f32; rows * dim];
    rms_norm_rows(&x, &w[..8], eps, rows * 2, 8, &mut h_ref);
    for i in 0..rows * dim {
        assert!((h[i] - h_ref[i]).abs() < 1e-6);
    }

    // SiLU / SwiGLU / GLU / add_scaled / softmax
    let gate: Vec<f32> = (0..12).map(|_| rng.f32(-3.0, 3.0)).collect();
    let up: Vec<f32> = (0..12).map(|_| rng.f32(-2.0, 2.0)).collect();
    let mut sg = vec![0.0f32; 12];
    swiglu_split_into(&gate, &up, &mut sg);
    let mut g_silu = gate.clone();
    silu_inplace(&mut g_silu);
    for i in 0..12 {
        assert!((sg[i] - g_silu[i] * up[i]).abs() < 1e-6);
    }

    let g_in: Vec<f32> = (0..3 * 2 * 7).map(|_| rng.f32(-2.0, 2.0)).collect();
    let mut g_out = vec![0.0f32; 3 * 7];
    glu_rows(&g_in, 3, 7, &mut g_out);
    for r in 0..3 {
        for i in 0..7 {
            let a = g_in[r * 14 + i];
            let b = g_in[r * 14 + 7 + i];
            let ref_v = a * (1.0 / (1.0 + (-b).exp()));
            assert!((g_out[r * 7 + i] - ref_v).abs() < 1e-6);
        }
    }

    let mut dst = gate.clone();
    add_scaled_inplace(&mut dst, &up, 0.5);
    for i in 0..12 {
        assert!((dst[i] - (gate[i] + 0.5 * up[i])).abs() < 1e-6);
    }

    let mut sm = vec![1.0f32, 2.0, 3.0, -1.0];
    softmax_inplace(&mut sm);
    assert!((sm.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert!(sm[2] > sm[1] && sm[1] > sm[0] && sm[0] > sm[3]);

    // RoPE
    let mut cos = Vec::new();
    let mut sin = Vec::new();
    let hd = 8;
    fill_rope_tables(10000.0, hd, 3, 4, &mut cos, &mut sin);
    assert_eq!(cos.len(), 32);
    assert_eq!(cos[0], cos[4]);
    assert_eq!(sin[1], sin[5]);
    let mut rx: Vec<f32> = (0..4 * 2 * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let rorig = rx.clone();
    apply_rope_neox_inplace(&mut rx, &cos, &sin, 4, 2, hd);
    for t in 0..4 {
        for head in 0..2 {
            let base = (t * 2 + head) * hd;
            for i in 0..hd / 2 {
                let x1 = rorig[base + i];
                let x2 = rorig[base + i + hd / 2];
                let c = cos[t * hd + i];
                let s = sin[t * hd + i];
                assert!((rx[base + i] - (x1 * c - x2 * s)).abs() < 1e-6);
                assert!((rx[base + i + hd / 2] - (x2 * c + x1 * s)).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn test_convolutions_match_naive_ref() {
    let mut rng = Rng::new(0x7777_3333);
    let pool = CpuPool::new(4);

    // conv2d
    let (ci, hi, wi, co, kh, kw, st, pad) = (3, 7, 9, 5, 3, 3, 2, 1);
    let ho = (hi + 2 * pad - kh) / st + 1;
    let wo = (wi + 2 * pad - kw) / st + 1;
    let inp: Vec<f32> = (0..ci * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
    let w: Vec<f32> = (0..co * ci * kh * kw).map(|_| rng.f32(-1.0, 1.0)).collect();
    let b: Vec<f32> = (0..co).map(|_| rng.f32(-0.5, 0.5)).collect();
    let mut out = vec![0.0f32; co * ho * wo];
    conv2d_f32_nchw(
        &pool,
        &inp,
        &w,
        Some(&b),
        ci,
        hi,
        wi,
        co,
        kh,
        kw,
        st,
        pad,
        &mut out,
    );
    for oc in 0..co {
        for oh in 0..ho {
            for ow in 0..wo {
                let mut ref_v = b[oc];
                for ic in 0..ci {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let ih = (oh * st + ky) as isize - pad as isize;
                            let iw = (ow * st + kx) as isize - pad as isize;
                            if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                                ref_v += inp[(ic * hi + ih as usize) * wi + iw as usize]
                                    * w[((oc * ci + ic) * kh + ky) * kw + kx];
                            }
                        }
                    }
                }
                assert!((out[(oc * ho + oh) * wo + ow] - ref_v).abs() < 1e-5);
            }
        }
    }

    // dw conv2d
    let dw_w: Vec<f32> = (0..ci * kh * kw).map(|_| rng.f32(-1.0, 1.0)).collect();
    let dw_b: Vec<f32> = (0..ci).map(|_| rng.f32(-0.5, 0.5)).collect();
    let mut dw_out = vec![0.0f32; ci * ho * wo];
    conv2d_dw_f32_nchw(
        &pool,
        &inp,
        &dw_w,
        Some(&dw_b),
        ci,
        hi,
        wi,
        kh,
        kw,
        st,
        pad,
        &mut dw_out,
    );
    for c in 0..ci {
        for oh in 0..ho {
            for ow in 0..wo {
                let mut ref_v = dw_b[c];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let ih = (oh * st + ky) as isize - pad as isize;
                        let iw = (ow * st + kx) as isize - pad as isize;
                        if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                            ref_v += inp[(c * hi + ih as usize) * wi + iw as usize]
                                * dw_w[(c * kh + ky) * kw + kx];
                        }
                    }
                }
                assert!((dw_out[(c * ho + oh) * wo + ow] - ref_v).abs() < 1e-5);
            }
        }
    }

    // pw 1x1 conv2d
    let pw_w: Vec<f32> = (0..co * ci).map(|_| rng.f32(-1.0, 1.0)).collect();
    let mut pw_out = vec![0.0f32; co * hi * wi];
    conv2d_pw1x1_f32_nchw(&pool, &inp, &pw_w, Some(&b), ci, hi, wi, co, &mut pw_out);
    for oc in 0..co {
        for p in 0..hi * wi {
            let mut ref_v = b[oc];
            for ic in 0..ci {
                ref_v += inp[ic * hi * wi + p] * pw_w[oc * ci + ic];
            }
            assert!((pw_out[oc * hi * wi + p] - ref_v).abs() < 1e-5);
        }
    }

    // depthwise conv1d + bn + silu
    let (t_len, t_valid, ch, ks) = (11, 8, 6, 9);
    let c1_in: Vec<f32> = (0..t_len * ch).map(|_| rng.f32(-1.0, 1.0)).collect();
    let c1_w: Vec<f32> = (0..ch * ks).map(|_| rng.f32(-1.0, 1.0)).collect();
    let c1_b: Vec<f32> = (0..ch).map(|_| rng.f32(-0.5, 0.5)).collect();
    let c1_a: Vec<f32> = (0..ch).map(|_| rng.f32(0.5, 1.5)).collect();
    let c1_bt: Vec<f32> = (0..ch).map(|_| rng.f32(-0.3, 0.3)).collect();
    let mut c1_out = vec![99.0f32; t_len * ch];
    depthwise_conv1d_bn_silu(
        &pool,
        &c1_in,
        &c1_w,
        &c1_b,
        &c1_a,
        &c1_bt,
        t_len,
        t_valid,
        ch,
        ks,
        &mut c1_out,
    );
    let pad1 = (ks - 1) / 2;
    for t in 0..t_len {
        for c in 0..ch {
            if t >= t_valid {
                assert_eq!(c1_out[t * ch + c], 0.0);
                continue;
            }
            let mut acc = c1_b[c];
            for kk in 0..ks {
                let ti = (t + kk) as isize - pad1 as isize;
                if ti >= 0 && ti < t_valid as isize {
                    acc += c1_w[c * ks + kk] * c1_in[ti as usize * ch + c];
                }
            }
            let y = acc * c1_a[c] + c1_bt[c];
            let ref_v = silu(y);
            assert!((c1_out[t * ch + c] - ref_v).abs() < 1e-5);
        }
    }
}

#[test]
fn test_attention_matches_naive_ref() {
    let mut rng = Rng::new(0xABCD_1234);
    let pool = CpuPool::new(4);

    // Encoder MHA
    let (t_full, t_valid, nh, hd) = (9, 6, 4, 24);
    let n = t_full * nh * hd;
    let q: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
    let k: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
    let v: Vec<f32> = (0..n).map(|_| rng.f32(-1.0, 1.0)).collect();
    let mut out = vec![7.0f32; n];
    encoder_mha(&pool, &q, &k, &v, t_full, t_valid, nh, hd, &mut out);
    let scale = 1.0 / (hd as f32).sqrt();
    for t in 0..t_full {
        for h in 0..nh {
            let off = (t * nh + h) * hd;
            if t >= t_valid {
                assert!(out[off..off + hd].iter().all(|&x| x == 0.0));
                continue;
            }
            let mut scores = vec![0.0f32; t_valid];
            for ki in 0..t_valid {
                let koff = (ki * nh + h) * hd;
                scores[ki] = dot_f32_scalar(&q[off..off + hd], &k[koff..koff + hd]) * scale;
            }
            softmax_inplace(&mut scores);
            for d in 0..hd {
                let mut ref_v = 0.0f32;
                for ki in 0..t_valid {
                    ref_v += scores[ki] * v[(ki * nh + h) * hd + d];
                }
                assert!((out[off + d] - ref_v).abs() < 1e-5);
            }
        }
    }

    // Decoder self-attn GQA
    let (n_q, past_len, n_kv) = (4, 5, 2);
    let total = past_len + n_q;
    let dq: Vec<f32> = (0..n_q * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let dk: Vec<f32> = (0..total * n_kv * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let dv: Vec<f32> = (0..total * n_kv * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let mut dout = vec![0.0f32; n_q * nh * hd];
    decoder_self_attn_gqa(&pool, &dq, &dk, &dv, n_q, past_len, nh, n_kv, hd, &mut dout);
    for qi in 0..n_q {
        for h in 0..nh {
            let kvh = h / (nh / n_kv);
            let qoff = (qi * nh + h) * hd;
            let alen = past_len + qi + 1;
            let mut scores = vec![0.0f32; alen];
            for ki in 0..alen {
                let koff = (ki * n_kv + kvh) * hd;
                scores[ki] = dot_f32_scalar(&dq[qoff..qoff + hd], &dk[koff..koff + hd]) * scale;
            }
            softmax_inplace(&mut scores);
            for d in 0..hd {
                let mut ref_v = 0.0f32;
                for ki in 0..alen {
                    ref_v += scores[ki] * dv[(ki * n_kv + kvh) * hd + d];
                }
                assert!((dout[qoff + d] - ref_v).abs() < 1e-5);
            }
        }
    }

    // Decoder cross-attn
    let ck: Vec<f32> = (0..t_valid * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let cv: Vec<f32> = (0..t_valid * nh * hd).map(|_| rng.f32(-1.0, 1.0)).collect();
    let mut cout = vec![0.0f32; n_q * nh * hd];
    decoder_cross_attn(&pool, &dq, &ck, &cv, n_q, t_valid, nh, hd, &mut cout);
    for qi in 0..n_q {
        for h in 0..nh {
            let qoff = (qi * nh + h) * hd;
            let mut scores = vec![0.0f32; t_valid];
            for ki in 0..t_valid {
                let koff = (ki * nh + h) * hd;
                scores[ki] = dot_f32_scalar(&dq[qoff..qoff + hd], &ck[koff..koff + hd]) * scale;
            }
            softmax_inplace(&mut scores);
            for d in 0..hd {
                let mut ref_v = 0.0f32;
                for ki in 0..t_valid {
                    ref_v += scores[ki] * cv[(ki * nh + h) * hd + d];
                }
                assert!((cout[qoff + d] - ref_v).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn test_fast_avx2_conv_act_and_norm_large_shapes() {
    let mut rng = Rng::new(0xBEEF_4242);
    let pool = CpuPool::new(4);

    // Large silu_inplace across [-100, 100] (covers clamping, zero, extremes)
    let mut xs: Vec<f32> = (-1000..=1000).map(|i| i as f32 * 0.1).collect();
    let x_ref = xs.clone();
    silu_inplace(&mut xs);
    let mut max_silu_err = 0.0f32;
    for (got, orig) in xs.iter().zip(x_ref.iter()) {
        let ref_v = silu(*orig);
        max_silu_err = max_silu_err.max((got - ref_v).abs());
    }
    assert!(max_silu_err < 1e-5, "silu max abs err = {max_silu_err}");

    // Large softmax_inplace
    let mut sm: Vec<f32> = (0..138).map(|_| rng.f32(-6.0, 6.0)).collect();
    let mut sm_ref = sm.clone();
    softmax_inplace(&mut sm);
    let max_v = sm_ref.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = sm_ref.iter().map(|v| (v - max_v).exp()).sum();
    for v in &mut sm_ref {
        *v = (*v - max_v).exp() / sum;
    }
    let max_sm_err = sm
        .iter()
        .zip(sm_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_sm_err < 1e-6, "softmax max abs err = {max_sm_err}");

    // conv2d 3x3 stride 2 pad 1 hitting AVX2 4-channel interior fast path
    let (ci, hi, wi, co) = (1, 17, 32, 10);
    let ho = (hi + 2 - 3) / 2 + 1;
    let wo = (wi + 2 - 3) / 2 + 1;
    let inp: Vec<f32> = (0..ci * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
    let w: Vec<f32> = (0..co * ci * 9).map(|_| rng.f32(-0.5, 0.5)).collect();
    let b: Vec<f32> = (0..co).map(|_| rng.f32(-0.2, 0.2)).collect();
    let mut out = vec![0.0f32; co * ho * wo];
    conv2d_f32_nchw(
        &pool,
        &inp,
        &w,
        Some(&b),
        ci,
        hi,
        wi,
        co,
        3,
        3,
        2,
        1,
        &mut out,
    );
    for oc in 0..co {
        for oh in 0..ho {
            for ow in 0..wo {
                let mut ref_v = b[oc];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let ih = (oh * 2 + ky) as isize - 1;
                        let iw = (ow * 2 + kx) as isize - 1;
                        if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                            ref_v +=
                                inp[ih as usize * wi + iw as usize] * w[(oc * 3 + ky) * 3 + kx];
                        }
                    }
                }
                let d = (out[(oc * ho + oh) * wo + ow] - ref_v).abs();
                assert!(
                    d < 1e-5,
                    "conv2d fast path mismatch at ({oc},{oh},{ow}): {d}"
                );
            }
        }
    }

    // dw conv2d 3x3 stride 2 pad 1 hitting AVX2 interior fast path
    let (ch, hi, wi) = (10, 17, 32);
    let ho = (hi + 2 - 3) / 2 + 1;
    let wo = (wi + 2 - 3) / 2 + 1;
    let dinp: Vec<f32> = (0..ch * hi * wi).map(|_| rng.f32(-1.0, 1.0)).collect();
    let dw: Vec<f32> = (0..ch * 9).map(|_| rng.f32(-0.5, 0.5)).collect();
    let db: Vec<f32> = (0..ch).map(|_| rng.f32(-0.2, 0.2)).collect();
    let mut dout = vec![0.0f32; ch * ho * wo];
    conv2d_dw_f32_nchw(
        &pool,
        &dinp,
        &dw,
        Some(&db),
        ch,
        hi,
        wi,
        3,
        3,
        2,
        1,
        &mut dout,
    );
    for c in 0..ch {
        for oh in 0..ho {
            for ow in 0..wo {
                let mut ref_v = db[c];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let ih = (oh * 2 + ky) as isize - 1;
                        let iw = (ow * 2 + kx) as isize - 1;
                        if ih >= 0 && ih < hi as isize && iw >= 0 && iw < wi as isize {
                            ref_v += dinp[(c * hi + ih as usize) * wi + iw as usize]
                                * dw[(c * 3 + ky) * 3 + kx];
                        }
                    }
                }
                let d = (dout[(c * ho + oh) * wo + ow] - ref_v).abs();
                assert!(
                    d < 1e-5,
                    "dw conv2d fast path mismatch at ({c},{oh},{ow}): {d}"
                );
            }
        }
    }

    // pw1x1 hitting tiled 4x16 AVX2 fast path (including tail oc & tail hw)
    let (ci, h, w_dim, co) = (13, 5, 11, 10);
    let pinp: Vec<f32> = (0..ci * h * w_dim).map(|_| rng.f32(-1.0, 1.0)).collect();
    let pw: Vec<f32> = (0..co * ci).map(|_| rng.f32(-0.5, 0.5)).collect();
    let pb: Vec<f32> = (0..co).map(|_| rng.f32(-0.2, 0.2)).collect();
    let mut pout = vec![0.0f32; co * h * w_dim];
    conv2d_pw1x1_f32_nchw(&pool, &pinp, &pw, Some(&pb), ci, h, w_dim, co, &mut pout);
    for oc in 0..co {
        for p in 0..h * w_dim {
            let mut ref_v = pb[oc];
            for ic in 0..ci {
                ref_v += pinp[ic * h * w_dim + p] * pw[oc * ci + ic];
            }
            let d = (pout[oc * h * w_dim + p] - ref_v).abs();
            assert!(d < 1e-5, "pw1x1 fast path mismatch at ({oc},{p}): {d}");
        }
    }

    // depthwise conv1d + bn + silu hitting 8-channel AVX2 fast path (with odd tail channels)
    let (t_len, t_valid, ch, ks) = (25, 22, 19, 9);
    let c1_in: Vec<f32> = (0..t_len * ch).map(|_| rng.f32(-1.0, 1.0)).collect();
    let c1_w: Vec<f32> = (0..ch * ks).map(|_| rng.f32(-0.5, 0.5)).collect();
    let c1_b: Vec<f32> = (0..ch).map(|_| rng.f32(-0.2, 0.2)).collect();
    let c1_a: Vec<f32> = (0..ch).map(|_| rng.f32(0.5, 1.5)).collect();
    let c1_bt: Vec<f32> = (0..ch).map(|_| rng.f32(-0.3, 0.3)).collect();
    let mut c1_out = vec![99.0f32; t_len * ch];
    depthwise_conv1d_bn_silu(
        &pool,
        &c1_in,
        &c1_w,
        &c1_b,
        &c1_a,
        &c1_bt,
        t_len,
        t_valid,
        ch,
        ks,
        &mut c1_out,
    );
    let pad1 = (ks - 1) / 2;
    for t in 0..t_len {
        for c in 0..ch {
            if t >= t_valid {
                assert_eq!(c1_out[t * ch + c], 0.0);
                continue;
            }
            let mut acc = c1_b[c];
            for kk in 0..ks {
                let ti = (t + kk) as isize - pad1 as isize;
                if ti >= 0 && ti < t_valid as isize {
                    acc += c1_w[c * ks + kk] * c1_in[ti as usize * ch + c];
                }
            }
            let ref_v = silu(acc * c1_a[c] + c1_bt[c]);
            let d = (c1_out[t * ch + c] - ref_v).abs();
            assert!(d < 1e-5, "dw1d fast path mismatch at ({t},{c}): {d}");
        }
    }
}

#[test]
#[ignore = "timing benchmark; run with cargo test --release -- --ignored --nocapture"]
fn bench_linear_q8_0_6threads() {
    let mut rng = Rng::new(0x1337_C0DE);
    let pool = CpuPool::new(6);

    for &(label, m, k, n, iters) in &[
        ("enc_qkv", 138usize, 768usize, 2304usize, 50usize),
        ("dec_lm_head", 1usize, 1024usize, 16384usize, 100usize),
    ] {
        let nb = k / 32;
        let row_bytes = nb * 34;
        let x: Vec<f32> = (0..m * k).map(|_| rng.f32(-1.0, 1.0)).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|_| rng.f32(-0.5, 0.5)).collect();
        let mut w_q8 = vec![0u8; n * row_bytes];
        for ni in 0..n {
            quantize_q8_0(
                &w_f32[ni * k..(ni + 1) * k],
                &mut w_q8[ni * row_bytes..(ni + 1) * row_bytes],
            )
            .unwrap();
        }
        let mut xq = QuantizedMatrix::new();
        let mut out = vec![0.0f32; m * n];

        // Warmup
        quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
        linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);

        let t0 = Instant::now();
        for _ in 0..iters {
            quantize_matrix_q8_0(&pool, &x, m, k, &mut xq);
            linear_q8_0_prequant(&pool, &xq, &w_q8, None, n, &mut out);
        }
        let elapsed = t0.elapsed().as_secs_f64() / iters as f64;
        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let gflops = flops / elapsed / 1e9;
        println!(
            "{label} ({m}x{k}x{n}, 6T): {:.3} ms ({:.1} GFLOP/s)",
            elapsed * 1000.0,
            gflops
        );
    }
}

#[test]
#[should_panic(expected = "xq.scales buffer too short")]
fn linear_q8_0_prequant_rejects_short_scales() {
    let pool = CpuPool::new(1);
    let xq = QuantizedMatrix {
        m: 4,
        k: 32,
        scales: vec![],
        qs: vec![0i8; 4 * 32],
    };
    let w_q8 = vec![0u8; 4 * Q8_0_BLOCK_BYTES];
    let mut out = vec![0.0f32; 4 * 4];
    linear_q8_0_prequant(&pool, &xq, &w_q8, None, 4, &mut out);
}

#[test]
fn test_quantize_row_q8_0_exact_ties_and_clamp() {
    let pool = CpuPool::new(1);

    // Block 0: exact half-integer ties (amax = 127.0 => d = 1.0, id = 1.0).
    // Round-half-to-even must match across scalar, AVX2, and NEON.
    let mut x = vec![0.0f32; 96];
    let ties: [(f32, i8); 14] = [
        (0.5, 0),
        (-0.5, 0),
        (1.5, 2),
        (-1.5, -2),
        (2.5, 2),
        (-2.5, -2),
        (3.5, 4),
        (-3.5, -4),
        (125.5, 126),
        (-125.5, -126),
        (126.5, 126),
        (-126.5, -126),
        (127.0, 127),
        (-127.0, -127),
    ];
    for (i, &(val, _)) in ties.iter().enumerate() {
        x[i] = val;
    }

    // Block 1: all zeros.
    // (already 0.0)

    // Block 2: values where `d = amax / 127.0` rounds down slightly so `amax * (1.0 / d) > 127.0`,
    // exercising the ±127 clamp boundary on both positive and negative extremes.
    let clamp_amax = f32::from_bits(0x3F80_0003); // ~1.0000004
    let d_check = clamp_amax / 127.0;
    let id_check = 1.0 / d_check;
    assert!(
        clamp_amax * id_check >= 127.0,
        "expected extreme product >= 127.0"
    );
    x[64] = clamp_amax;
    x[65] = -clamp_amax;
    for i in 2..32 {
        x[64 + i] = clamp_amax * ((i as f32 - 16.0) / 16.0);
    }

    let mut qm = QuantizedMatrix::new();
    quantize_matrix_q8_0(&pool, &x, 1, 96, &mut qm);

    let mut ref_scales = vec![0.0f32; 3];
    let mut ref_qs = vec![0i8; 96];
    quantize_row_q8_0_scalar(&x, &mut ref_scales, &mut ref_qs);

    for b in 0..3 {
        assert_eq!(
            qm.scales[b].to_bits(),
            ref_scales[b].to_bits(),
            "scale bit mismatch in block {b}"
        );
    }
    assert_eq!(
        qm.qs, ref_qs,
        "SIMD and scalar Q8_0 quantization must match"
    );

    for (i, &(val, expected)) in ties.iter().enumerate() {
        assert_eq!(
            qm.qs[i], expected,
            "half-integer tie {val} must round to even {expected}"
        );
    }
    assert_eq!(qm.scales[1], 0.0);
    assert!(qm.qs[32..64].iter().all(|&v| v == 0));
    assert_eq!(qm.qs[64], 127);
    assert_eq!(qm.qs[65], -127);
}

#[test]
#[should_panic(expected = "xq.qs buffer too short")]
fn linear_q8_0_prequant_rejects_short_qs() {
    let pool = CpuPool::new(1);
    let xq = QuantizedMatrix {
        m: 4,
        k: 32,
        scales: vec![1.0f32; 4],
        qs: vec![],
    };
    let w_q8 = vec![0u8; 4 * Q8_0_BLOCK_BYTES];
    let mut out = vec![0.0f32; 4 * 4];
    linear_q8_0_prequant(&pool, &xq, &w_q8, None, 4, &mut out);
}
