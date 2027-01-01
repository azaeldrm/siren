#![cfg(feature = "phonon")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use siren_core::gguf::GgufFile;
use siren_cpu::CpuPool;
use siren_families::phonon::seanet::{
    SeanetDecoder, SeanetStageWeights, SeanetWeights, transpose_ct_to_tc, transpose_tc_to_ct,
};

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

fn find_mmproj() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../../../scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
        manifest.join("../../.local/scratch/app-probe/phonon/mmproj-phonon-31m-en-F32.gguf"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn make_synthetic_weights(seed: u64) -> SeanetWeights {
    let mut rng = Lcg::new(seed);
    let d_latent = 4;
    let d_model = 8;
    let make_stage = |r: &mut Lcg, c_in: usize, c_out: usize, stride: usize| {
        let c_res = (c_out / 2).max(1);
        let scale_kernel = stride * 2;
        let res_kernel1 = 3;
        let res_kernel2 = 1;
        SeanetStageWeights {
            stride,
            c_in,
            c_out,
            c_res,
            scale_kernel,
            res_kernel1,
            res_kernel2,
            scale_conv_w: r.vec(c_in * c_out * scale_kernel, 0.25),
            scale_conv_b: r.vec(c_out, 0.1),
            res_conv1_w: r.vec(c_res * c_out * res_kernel1, 0.2),
            res_conv1_b: r.vec(c_res, 0.1),
            res_conv2_w: r.vec(c_out * c_res * res_kernel2, 0.2),
            res_conv2_b: r.vec(c_out, 0.1),
        }
    };

    SeanetWeights {
        d_latent,
        d_model,
        emb_mean: rng.vec(d_latent, 0.5),
        emb_std: (0..d_latent)
            .map(|_| 0.5 + rng.next_f32(0.3).abs())
            .collect(),
        quant_out_w: rng.vec(d_model * d_latent, 0.3),
        upsample_stride: 4,
        upsample_kernel: 8,
        upsample_w: rng.vec(d_model * 8, 0.3),
        conv_in_c_in: d_model,
        conv_in_c_out: 8,
        conv_in_kernel: 5,
        conv_in_w: rng.vec(8 * d_model * 5, 0.2),
        conv_in_b: rng.vec(8, 0.1),
        stages: vec![make_stage(&mut rng, 8, 4, 3), make_stage(&mut rng, 4, 2, 2)],
        conv_out_c_in: 2,
        conv_out_c_out: 1,
        conv_out_kernel: 3,
        conv_out_w: rng.vec(2 * 3, 0.2),
        conv_out_b: rng.vec(1, 0.05),
    }
}

fn ref_causal_conv1d(
    x: &[f32],
    c_in: usize,
    t_len: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; c_out * t_len];
    for oc in 0..c_out {
        for t in 0..t_len {
            let mut acc = b[oc];
            for ic in 0..c_in {
                for ki in 0..k {
                    // Causal left-pad of k - 1 zeros: x_pad[ti] = x[ti - (k - 1)]
                    let src_t = t + ki;
                    if src_t >= k - 1 {
                        let ti = src_t - (k - 1);
                        acc += x[ic * t_len + ti] * w[(oc * c_in + ic) * k + ki];
                    }
                }
            }
            out[oc * t_len + t] = acc;
        }
    }
    out
}

fn ref_causal_conv_t1d(
    x: &[f32],
    c_in: usize,
    t_len: usize,
    w: &[f32],
    b: Option<&[f32]>,
    c_out: usize,
    k: usize,
    stride: usize,
    groups: usize,
) -> Vec<f32> {
    let emit_len = t_len * stride;
    let full_len = emit_len + (k - stride);
    let ic_per_g = c_in / groups;
    let oc_per_g = c_out / groups;
    let mut full = vec![0.0f32; c_out * full_len];
    for ic in 0..c_in {
        let g = ic / ic_per_g;
        for ocl in 0..oc_per_g {
            let oc = g * oc_per_g + ocl;
            for ti in 0..t_len {
                let xv = x[ic * t_len + ti];
                for ki in 0..k {
                    full[oc * full_len + ti * stride + ki] +=
                        xv * w[(ic * oc_per_g + ocl) * k + ki];
                }
            }
        }
    }
    let mut out = vec![0.0f32; c_out * emit_len];
    for oc in 0..c_out {
        let bv = b.map_or(0.0, |bs| bs[oc]);
        for t in 0..emit_len {
            out[oc * emit_len + t] = full[oc * full_len + t] + bv;
        }
    }
    out
}

fn ref_elu(x: &[f32]) -> Vec<f32> {
    x.iter()
        .map(|&v| if v < 0.0 { v.exp_m1() } else { v })
        .collect()
}

#[test]
fn synthetic_seanet_matches_explicit_equations() {
    let w = make_synthetic_weights(0x5EA7_0001);
    let mut rng = Lcg::new(0xABCD_1234);
    let n_frames = 5;
    let feats = rng.vec(n_frames * w.d_latent, 1.0);
    let pool = CpuPool::new(1);
    let dec = SeanetDecoder::new(w.clone()).unwrap();

    // 1. denorm_and_quant_out
    let q_out = dec.denorm_and_quant_out(&pool, &feats, n_frames).unwrap();
    let mut ref_q = vec![0.0f32; n_frames * w.d_model];
    for f in 0..n_frames {
        let mut norm = vec![0.0f32; w.d_latent];
        for d in 0..w.d_latent {
            norm[d] = feats[f * w.d_latent + d] * w.emb_std[d] + w.emb_mean[d];
        }
        for o in 0..w.d_model {
            let mut acc = 0.0f32;
            for d in 0..w.d_latent {
                acc += w.quant_out_w[o * w.d_latent + d] * norm[d];
            }
            ref_q[f * w.d_model + o] = acc;
        }
    }
    assert!(max_abs_diff(&q_out, &ref_q) < 1e-6);

    // 2. transpose + depthwise upsample
    let mut q_ct = vec![0.0f32; q_out.len()];
    transpose_tc_to_ct(&q_out, n_frames, w.d_model, &mut q_ct);
    let mut up_state = dec.new_upsample_state();
    let up_ct = dec
        .upsample_step(&pool, &q_ct, n_frames, &mut up_state)
        .unwrap();
    let ref_up = ref_causal_conv_t1d(
        &q_ct,
        w.d_model,
        n_frames,
        &w.upsample_w,
        None,
        w.d_model,
        w.upsample_kernel,
        w.upsample_stride,
        w.d_model,
    );
    assert!(max_abs_diff(&up_ct, &ref_up) < 1e-6);

    // Round-trip transpose check
    let mut q_tc_rt = vec![0.0f32; q_out.len()];
    transpose_ct_to_tc(&q_ct, w.d_model, n_frames, &mut q_tc_rt);
    assert!(max_abs_diff(&q_tc_rt, &q_out) < 1e-7);

    // 3. full SEANet decode vs explicit equations
    let t_in = n_frames * w.upsample_stride;
    let mut dec_state = dec.new_seanet_state();
    let pcm = dec
        .seanet_decode(&pool, &up_ct, t_in, &mut dec_state)
        .unwrap();

    let mut cur = ref_causal_conv1d(
        &up_ct,
        w.conv_in_c_in,
        t_in,
        &w.conv_in_w,
        &w.conv_in_b,
        w.conv_in_c_out,
        w.conv_in_kernel,
    );
    let mut cur_t = t_in;
    for st in &w.stages {
        let e = ref_elu(&cur);
        let x = ref_causal_conv_t1d(
            &e,
            st.c_in,
            cur_t,
            &st.scale_conv_w,
            Some(&st.scale_conv_b),
            st.c_out,
            st.scale_kernel,
            st.stride,
            1,
        );
        cur_t *= st.stride;
        let h1 = ref_elu(&x);
        let h2 = ref_causal_conv1d(
            &h1,
            st.c_out,
            cur_t,
            &st.res_conv1_w,
            &st.res_conv1_b,
            st.c_res,
            st.res_kernel1,
        );
        let h3 = ref_elu(&h2);
        let h4 = ref_causal_conv1d(
            &h3,
            st.c_res,
            cur_t,
            &st.res_conv2_w,
            &st.res_conv2_b,
            st.c_out,
            st.res_kernel2,
        );
        cur = x.iter().zip(h4.iter()).map(|(&a, &b)| a + b).collect();
    }
    let e_out = ref_elu(&cur);
    let mut ref_pcm = ref_causal_conv1d(
        &e_out,
        w.conv_out_c_in,
        cur_t,
        &w.conv_out_w,
        &w.conv_out_b,
        w.conv_out_c_out,
        w.conv_out_kernel,
    );
    for v in &mut ref_pcm {
        *v = v.clamp(-1.0, 1.0);
    }
    let diff = max_abs_diff(&pcm, &ref_pcm);
    assert!(diff < 1e-5, "explicit equation diff={diff}");
}

#[test]
fn synthetic_streaming_chunk_invariance_and_reset() {
    let w = make_synthetic_weights(0xBEEF_9999);
    let dec = SeanetDecoder::new(w).unwrap();
    let pool = CpuPool::new(2);
    let mut rng = Lcg::new(0x9876_5432);
    let total_frames = 12;
    let d_model = dec.d_model();
    let x_full_tc = rng.vec(total_frames * d_model, 0.8);

    let run_chunks = |chunks: &[usize]| -> (Vec<f32>, Vec<f32>) {
        let mut up_state = dec.new_upsample_state();
        let mut dec_state = dec.new_seanet_state();
        let mut up_all_tc = Vec::new();
        let mut pcm_all = Vec::new();
        let mut pos = 0usize;
        for &c in chunks {
            let chunk_tc = &x_full_tc[pos * d_model..(pos + c) * d_model];
            let mut chunk_ct = vec![0.0f32; c * d_model];
            transpose_tc_to_ct(chunk_tc, c, d_model, &mut chunk_ct);
            let up_ct = dec
                .upsample_step(&pool, &chunk_ct, c, &mut up_state)
                .unwrap();
            let t_up = c * dec.upsample_stride();
            let mut up_tc = vec![0.0f32; d_model * t_up];
            transpose_ct_to_tc(&up_ct, d_model, t_up, &mut up_tc);
            up_all_tc.extend_from_slice(&up_tc);

            let pcm = dec
                .seanet_decode(&pool, &up_ct, t_up, &mut dec_state)
                .unwrap();
            pcm_all.extend_from_slice(&pcm);
            pos += c;
        }
        assert_eq!(pos, total_frames);
        (up_all_tc, pcm_all)
    };

    let (up_12, pcm_12) = run_chunks(&[12]);
    let (up_1, pcm_1) = run_chunks(&[1; 12]);
    let (up_4, pcm_4) = run_chunks(&[4, 4, 4]);
    let (up_odd, pcm_odd) = run_chunks(&[1, 4, 4, 3]);

    assert!(max_abs_diff(&up_1, &up_12) < 1e-6);
    assert!(max_abs_diff(&up_4, &up_12) < 1e-6);
    assert!(max_abs_diff(&up_odd, &up_12) < 1e-6);
    assert!(max_abs_diff(&pcm_1, &pcm_12) < 1e-5);
    assert!(max_abs_diff(&pcm_4, &pcm_12) < 1e-5);
    assert!(max_abs_diff(&pcm_odd, &pcm_12) < 1e-5);

    // Verify reset() restores identical cold-start output.
    let mut up_state = dec.new_upsample_state();
    let mut dec_state = dec.new_seanet_state();
    let mut first_ct = vec![0.0f32; 3 * d_model];
    transpose_tc_to_ct(&x_full_tc[..3 * d_model], 3, d_model, &mut first_ct);
    let up_a = dec
        .upsample_step(&pool, &first_ct, 3, &mut up_state)
        .unwrap();
    let pcm_a = dec
        .seanet_decode(&pool, &up_a, 3 * dec.upsample_stride(), &mut dec_state)
        .unwrap();

    // Advance state, then reset and rerun.
    let _ = dec
        .upsample_step(&pool, &first_ct, 3, &mut up_state)
        .unwrap();
    let _ = dec
        .seanet_decode(&pool, &up_a, 3 * dec.upsample_stride(), &mut dec_state)
        .unwrap();
    up_state.reset();
    dec_state.reset();

    let up_b = dec
        .upsample_step(&pool, &first_ct, 3, &mut up_state)
        .unwrap();
    let pcm_b = dec
        .seanet_decode(&pool, &up_b, 3 * dec.upsample_stride(), &mut dec_state)
        .unwrap();
    assert_eq!(up_a, up_b);
    assert_eq!(pcm_a, pcm_b);
}

#[test]
fn seanet_rejects_malformed_shapes() {
    let mut bad = make_synthetic_weights(42);
    bad.conv_in_w.pop();
    assert!(SeanetDecoder::new(bad).is_err());

    let mut bad_res2 = make_synthetic_weights(42);
    bad_res2.stages[0].res_kernel2 = 3;
    assert!(SeanetDecoder::new(bad_res2).is_err());

    let mut bad_ch = make_synthetic_weights(42);
    bad_ch.stages[1].c_in += 1;
    assert!(SeanetDecoder::new(bad_ch).is_err());

    let dec = SeanetDecoder::new(make_synthetic_weights(42)).unwrap();
    let pool = CpuPool::new(1);
    let mut up_state = dec.new_upsample_state();
    let mut dec_state = dec.new_seanet_state();
    assert!(dec.denorm_and_quant_out(&pool, &[0.0; 3], 1).is_err());
    assert!(
        dec.upsample_step(&pool, &[0.0; 3], 1, &mut up_state)
            .is_err()
    );
    assert!(
        dec.seanet_decode(&pool, &[0.0; 3], 1, &mut dec_state)
            .is_err()
    );
}

#[test]
fn real_phonon_seanet_streaming_invariance_and_timing() {
    let Some(path) = find_mmproj() else {
        eprintln!("skipping real_phonon_seanet_streaming_invariance_and_timing: mmproj not found");
        return;
    };
    let gguf = GgufFile::open(&path).unwrap();
    let dec = SeanetDecoder::from_gguf(&gguf).unwrap();
    assert_eq!(dec.d_latent(), 32);
    assert_eq!(dec.d_model(), 512);
    assert_eq!(dec.upsample_stride(), 16);
    assert_eq!(dec.seanet_factor(), 120);
    assert_eq!(dec.samples_per_frame(), 1920);
    assert_eq!(dec.out_channels(), 1);
    assert_eq!(dec.n_stages(), 3);

    let pool = CpuPool::new(2);
    let mut rng = Lcg::new(0xDECA_FBAD);
    let total_frames = 8usize;
    let feats = rng.vec(total_frames * dec.d_latent(), 0.5);
    let q_tc = dec
        .denorm_and_quant_out(&pool, &feats, total_frames)
        .unwrap();
    let d_model = dec.d_model();

    let run_chunks = |chunks: &[usize]| -> (Vec<f32>, f64) {
        let mut up_state = dec.new_upsample_state();
        let mut dec_state = dec.new_seanet_state();
        let mut pcm_all = Vec::with_capacity(total_frames * dec.samples_per_frame());
        let mut up_ct = Vec::new();
        let mut pcm_buf = Vec::new();

        // Time the steady-state streaming pass across chunks.
        let t0 = Instant::now();
        let mut pos = 0usize;
        for &c in chunks {
            let chunk_tc = &q_tc[pos * d_model..(pos + c) * d_model];
            let mut chunk_ct = vec![0.0f32; c * d_model];
            transpose_tc_to_ct(chunk_tc, c, d_model, &mut chunk_ct);
            let t_up = c * dec.upsample_stride();
            up_ct.resize(d_model * t_up, 0.0);
            dec.upsample_step_into(&pool, &chunk_ct, c, &mut up_state, &mut up_ct)
                .unwrap();
            pcm_buf.resize(t_up * dec.seanet_factor(), 0.0);
            dec.seanet_decode_into(&pool, &up_ct, t_up, &mut dec_state, &mut pcm_buf)
                .unwrap();
            pcm_all.extend_from_slice(&pcm_buf);
            pos += c;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        (pcm_all, elapsed_ms / (total_frames as f64))
    };

    // Warmup
    let _ = run_chunks(&[8]);

    let (pcm_8, ms_8) = run_chunks(&[8]);
    let (pcm_4, ms_4) = run_chunks(&[4, 4]);
    let (pcm_1, ms_1) = run_chunks(&[1; 8]);

    assert_eq!(pcm_8.len(), total_frames * 1920);
    assert!(
        pcm_8
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );

    let diff_1_vs_8 = max_abs_diff(&pcm_1, &pcm_8);
    let diff_4_vs_8 = max_abs_diff(&pcm_4, &pcm_8);
    println!(
        "phonon seanet (2 threads): 1-frame={ms_1:.3} ms/frame, 4-frame={ms_4:.3} ms/frame, 8-frame={ms_8:.3} ms/frame (budget 80 ms/frame)"
    );
    println!("phonon seanet streaming max-abs-diff: 1v8={diff_1_vs_8:.3e}, 4v8={diff_4_vs_8:.3e}");
    assert!(
        diff_1_vs_8 < 1e-4,
        "1-frame vs 8-frame diff too large: {diff_1_vs_8}"
    );
    assert!(
        diff_4_vs_8 < 1e-4,
        "4-frame vs 8-frame diff too large: {diff_4_vs_8}"
    );
}

fn find_fixtures_dir() -> Option<PathBuf> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let p = manifest.join("../../tests/fixtures/phonon");
    if p.exists() { Some(p) } else { None }
}

fn read_f32_file(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn real_phonon_seanet_matches_golden_fixtures() {
    let (Some(mmproj), Some(fix_dir)) = (find_mmproj(), find_fixtures_dir()) else {
        eprintln!("skipping real_phonon_seanet_matches_golden_fixtures: mmproj or fixtures absent");
        return;
    };
    let gguf = GgufFile::open(&mmproj).unwrap();
    let dec = SeanetDecoder::from_gguf(&gguf).unwrap();
    let pool = CpuPool::new(2);
    let d_model = dec.d_model();
    let stride = dec.upsample_stride();

    for prefix in ["tiny", "tiny_t0"] {
        let feats = read_f32_file(&fix_dir.join(format!("{prefix}_feats.f32")));
        let ref_quant_out = read_f32_file(&fix_dir.join(format!("{prefix}_mimi_quant_out.f32")));
        let ref_upsample_ct = read_f32_file(&fix_dir.join(format!("{prefix}_mimi_upsample.f32")));
        let ref_tfm_tc = read_f32_file(&fix_dir.join(format!("{prefix}_mimi_dec_tfm.f32")));
        let ref_audio = read_f32_file(&fix_dir.join(format!("{prefix}_audio.f32")));

        let n_frames = feats.len() / dec.d_latent();
        let t_up_total = n_frames * stride;

        // 1. denorm_and_quant_out: [n_frames, 32] -> [n_frames, 512]
        let quant_out = dec.denorm_and_quant_out(&pool, &feats, n_frames).unwrap();
        let q_err = max_abs_diff(&quant_out, &ref_quant_out);

        // 2. upsample streaming [8, 8, 4] matching fixture callback windows
        let mut up_state = dec.new_upsample_state();
        let mut up_all_ct = vec![0.0f32; d_model * t_up_total];
        let mut pos = 0usize;
        for &win in &[8usize, 8, 4] {
            let chunk_tc = &ref_quant_out[pos * d_model..(pos + win) * d_model];
            let mut chunk_ct = vec![0.0f32; win * d_model];
            transpose_tc_to_ct(chunk_tc, win, d_model, &mut chunk_ct);
            let up_ct = dec
                .upsample_step(&pool, &chunk_ct, win, &mut up_state)
                .unwrap();
            let t_win = win * stride;
            let t_off = pos * stride;
            for c in 0..d_model {
                up_all_ct[c * t_up_total + t_off..c * t_up_total + t_off + t_win]
                    .copy_from_slice(&up_ct[c * t_win..(c + 1) * t_win]);
            }
            pos += win;
        }
        let up_err = max_abs_diff(&up_all_ct, &ref_upsample_ct);

        // 3. seanet_decode streaming [8, 8, 4] frames from reference mimi_dec_tfm
        let mut dec_state = dec.new_seanet_state();
        let mut audio_all = Vec::with_capacity(ref_audio.len());
        let mut pos = 0usize;
        for &win in &[8usize, 8, 4] {
            let t_win = win * stride;
            let chunk_tc = &ref_tfm_tc[pos * stride * d_model..(pos + win) * stride * d_model];
            let mut chunk_ct = vec![0.0f32; t_win * d_model];
            transpose_tc_to_ct(chunk_tc, t_win, d_model, &mut chunk_ct);
            let pcm = dec
                .seanet_decode(&pool, &chunk_ct, t_win, &mut dec_state)
                .unwrap();
            audio_all.extend_from_slice(&pcm);
            pos += win;
        }
        let aud_err = max_abs_diff(&audio_all, &ref_audio);

        println!(
            "phonon seanet fixture '{prefix}' max-abs-diff: quant_out={q_err:.3e}, upsample={up_err:.3e}, audio={aud_err:.3e}"
        );
        assert!(q_err < 1e-4, "{prefix} quant_out diff={q_err}");
        assert!(up_err < 1e-4, "{prefix} upsample diff={up_err}");
        assert!(aud_err < 1e-3, "{prefix} audio diff={aud_err}");
    }
}
