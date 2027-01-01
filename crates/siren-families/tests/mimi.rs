#![cfg(feature = "phonon")]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use siren_core::gguf::GgufFile;
use siren_cpu::CpuPool;
use siren_cpu::transformer::{
    FfnWeights, NormWeights, RopeStyle, Transformer, TransformerConfig, TransformerLayer,
    WeightMatrix,
};
use siren_families::phonon::mimi::{MimiDecoder, MimiTransformerConfig};
use siren_families::phonon::seanet::{SeanetDecoder, SeanetStageWeights, SeanetWeights};

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((self.0 >> 33) as f32) / (u32::MAX as f32 / 2.0);
        (u - 1.0) * scale
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32(scale)).collect()
    }
}

fn find_fixture(name: &str) -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = manifest.join("../../tests/fixtures/phonon").join(name);
    p.is_file().then_some(p)
}

fn find_publisher_gguf() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/phonon-model/model.q8.gguf"),
        manifest.join("../../.local/scratch/phonon-model/model.q8.gguf"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn find_mmproj() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
        manifest.join("../../.local/scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "len mismatch {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = f64::from(x) - ma;
        let yb = f64::from(y) - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    num / (da.sqrt() * db.sqrt()).max(1e-12)
}

fn make_synthetic_mimi(seed: u64) -> MimiDecoder {
    let mut rng = Lcg::new(seed);
    let d_latent = 4;
    let d_model = 8;
    let make_stage = |r: &mut Lcg, c_in: usize, c_out: usize, stride: usize| {
        let c_res = (c_out / 2).max(1);
        SeanetStageWeights {
            stride,
            c_in,
            c_out,
            c_res,
            scale_kernel: stride * 2,
            res_kernel1: 3,
            res_kernel2: 1,
            scale_conv_w: r.vec(c_in * c_out * stride * 2, 0.2),
            scale_conv_b: r.vec(c_out, 0.05),
            res_conv1_w: r.vec(c_res * c_out * 3, 0.15),
            res_conv1_b: r.vec(c_res, 0.05),
            res_conv2_w: r.vec(c_out * c_res, 0.15),
            res_conv2_b: r.vec(c_out, 0.05),
        }
    };
    let seanet = SeanetDecoder::new(SeanetWeights {
        d_latent,
        d_model,
        emb_mean: rng.vec(d_latent, 0.2),
        emb_std: vec![0.7, 1.1, 0.9, 1.3],
        quant_out_w: rng.vec(d_model * d_latent, 0.25),
        upsample_stride: 4,
        upsample_kernel: 8,
        upsample_w: rng.vec(d_model * 8, 0.2),
        conv_in_c_in: d_model,
        conv_in_c_out: d_model,
        conv_in_kernel: 3,
        conv_in_w: rng.vec(d_model * d_model * 3, 0.15),
        conv_in_b: rng.vec(d_model, 0.05),
        stages: vec![
            make_stage(&mut rng, d_model, 4, 3),
            make_stage(&mut rng, 4, 2, 2),
        ],
        conv_out_c_in: 2,
        conv_out_c_out: 1,
        conv_out_kernel: 3,
        conv_out_w: rng.vec(2 * 3, 0.2),
        conv_out_b: rng.vec(1, 0.02),
    })
    .unwrap();

    let tcfg = TransformerConfig {
        d_model,
        n_heads: 2,
        n_kv_heads: 2,
        head_dim: 4,
        n_ff: 16,
        max_seq_len: 64,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Normal,
        sliding_window: Some(12),
    };
    let mut layers = Vec::new();
    for _ in 0..2 {
        layers.push(TransformerLayer {
            attn_norm: NormWeights::LayerNorm {
                weight: vec![1.0; d_model],
                bias: vec![0.0; d_model],
                eps: 1e-5,
            },
            wq: WeightMatrix::f32(rng.vec(d_model * d_model, 0.2), d_model, d_model).unwrap(),
            wk: WeightMatrix::f32(rng.vec(d_model * d_model, 0.2), d_model, d_model).unwrap(),
            wv: WeightMatrix::f32(rng.vec(d_model * d_model, 0.2), d_model, d_model).unwrap(),
            wo: WeightMatrix::f32(rng.vec(d_model * d_model, 0.2), d_model, d_model).unwrap(),
            bq: None,
            bk: None,
            bv: None,
            bo: None,
            q_norm: None,
            k_norm: None,
            attn_scale: Some(vec![0.1; d_model]),
            ffn_norm: NormWeights::LayerNorm {
                weight: vec![1.0; d_model],
                bias: vec![0.0; d_model],
                eps: 1e-5,
            },
            ffn: FfnWeights::Gelu {
                up: WeightMatrix::f32(rng.vec(16 * d_model, 0.2), 16, d_model).unwrap(),
                down: WeightMatrix::f32(rng.vec(d_model * 16, 0.2), d_model, 16).unwrap(),
                exact_erf: true,
            },
            ffn_scale: Some(vec![0.1; d_model]),
        });
    }
    let tfm = Transformer::new(tcfg, layers, None).unwrap();
    MimiDecoder::new(seanet, tfm).unwrap()
}

fn decode_grouped(
    decoder: &MimiDecoder,
    pool: &CpuPool,
    feats: &[f32],
    n_frames: usize,
    group: usize,
) -> (Vec<f32>, f64) {
    let d = decoder.d_latent();
    let mut state = decoder.new_state();
    let mut out = Vec::with_capacity(n_frames * decoder.samples_per_frame());
    let t0 = Instant::now();
    let mut off = 0usize;
    while off < n_frames {
        let take = (n_frames - off).min(group);
        let pcm = decoder
            .decode_frames(pool, &feats[off * d..(off + take) * d], take, &mut state)
            .unwrap();
        out.extend_from_slice(&pcm);
        off += take;
    }
    (out, t0.elapsed().as_secs_f64() * 1000.0)
}

#[test]
fn synthetic_mimi_streaming_invariance() {
    let decoder = make_synthetic_mimi(7);
    let pool = CpuPool::new(2);
    let n_frames = 9;
    let mut rng = Lcg::new(99);
    let feats = rng.vec(n_frames * decoder.d_latent(), 0.8);

    let (all_at_once, _) = decode_grouped(&decoder, &pool, &feats, n_frames, n_frames);
    let (by_4, _) = decode_grouped(&decoder, &pool, &feats, n_frames, 4);
    let (by_1, _) = decode_grouped(&decoder, &pool, &feats, n_frames, 1);

    let d4 = max_abs_diff(&all_at_once, &by_4);
    let d1 = max_abs_diff(&all_at_once, &by_1);
    assert!(d4 < 1e-5, "synthetic 4-frame vs all diff {d4}");
    assert!(d1 < 1e-5, "synthetic 1-frame vs all diff {d1}");
}

#[test]
fn real_mimi_streaming_and_reference_parity() {
    let (Some(pub_path), Some(mm_path)) = (find_publisher_gguf(), find_mmproj()) else {
        eprintln!("[mimi] skipping real test: model files not found");
        return;
    };
    let (Some(feats_p), Some(audio_p), Some(feats0_p), Some(audio0_p)) = (
        find_fixture("tiny_feats.f32"),
        find_fixture("tiny_audio.f32"),
        find_fixture("tiny_t0_feats.f32"),
        find_fixture("tiny_t0_audio.f32"),
    ) else {
        eprintln!("[mimi] skipping real test: tiny fixtures not found");
        return;
    };

    let pool = CpuPool::new(2);
    let pub_gguf = GgufFile::open(&pub_path).unwrap();
    let mm_gguf = GgufFile::open(&mm_path).unwrap();

    let pub_mimi =
        MimiDecoder::from_publisher_gguf(&pub_gguf, MimiTransformerConfig::default()).unwrap();
    let split_mimi_erf = MimiDecoder::from_split_gguf(
        &mm_gguf,
        MimiTransformerConfig {
            exact_erf: true,
            ..Default::default()
        },
    )
    .unwrap();
    let split_mimi_tanh = MimiDecoder::from_split_gguf(
        &mm_gguf,
        MimiTransformerConfig {
            exact_erf: false,
            ..Default::default()
        },
    )
    .unwrap();

    for (label, fp, ap) in [("tiny", feats_p, audio_p), ("tiny_t0", feats0_p, audio0_p)] {
        let feats = read_f32_file(&fp);
        let ref_audio = read_f32_file(&ap);
        let n_frames = feats.len() / 32;

        let (split_erf, _) = decode_grouped(&split_mimi_erf, &pool, &feats, n_frames, 8);
        let (split_tanh, _) = decode_grouped(&split_mimi_tanh, &pool, &feats, n_frames, 8);
        let (pub_all, ms_all) = decode_grouped(&pub_mimi, &pool, &feats, n_frames, n_frames);
        let (pub_4, ms_4) = decode_grouped(&pub_mimi, &pool, &feats, n_frames, 4);
        let (pub_1, ms_1) = decode_grouped(&pub_mimi, &pool, &feats, n_frames, 1);

        let stream_d4 = max_abs_diff(&pub_all, &pub_4);
        let stream_d1 = max_abs_diff(&pub_all, &pub_1);
        let split_erf_d = max_abs_diff(&split_erf, &ref_audio);
        let split_erf_r = pearson_corr(&split_erf, &ref_audio);
        let split_tanh_d = max_abs_diff(&split_tanh, &ref_audio);
        let split_tanh_r = pearson_corr(&split_tanh, &ref_audio);
        let pub_vs_ref_d = max_abs_diff(&pub_all, &ref_audio);
        let pub_vs_ref_r = pearson_corr(&pub_all, &ref_audio);
        let bf16_vs_f32_d = max_abs_diff(&pub_all, &split_erf);
        let bf16_vs_f32_r = pearson_corr(&pub_all, &split_erf);

        eprintln!(
            "[mimi] {label} ({n_frames}f, 2t):\n  \
             stream 4f vs all={stream_d4:.3e}, 1f vs all={stream_d1:.3e}\n  \
             split(erf) vs ref: max={split_erf_d:.4e} r={split_erf_r:.6}\n  \
             split(tanh) vs ref: max={split_tanh_d:.4e} r={split_tanh_r:.6}\n  \
             pub(BF16) vs ref: max={pub_vs_ref_d:.4e} r={pub_vs_ref_r:.6}\n  \
             pub(BF16) vs split(F32,erf): max={bf16_vs_f32_d:.4e} r={bf16_vs_f32_r:.6}\n  \
             ms/frame: all={:.2} 4f={:.2} 1f={:.2}",
            ms_all / n_frames as f64,
            ms_4 / n_frames as f64,
            ms_1 / n_frames as f64,
        );

        assert!(stream_d4 < 1e-4, "{label}: 4f vs all diff {stream_d4}");
        assert!(stream_d1 < 1e-4, "{label}: 1f vs all diff {stream_d1}");
        assert!(
            split_tanh_r > 0.9999 || split_erf_r > 0.9999,
            "{label}: split mimi correlation too low (erf={split_erf_r}, tanh={split_tanh_r})"
        );
        assert!(
            pub_vs_ref_r > 0.99,
            "{label}: publisher mimi correlation too low ({pub_vs_ref_r})"
        );
    }
}
