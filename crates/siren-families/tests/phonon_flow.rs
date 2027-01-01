#![cfg(feature = "phonon")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use siren_core::gguf::GgufFile;
use siren_cpu::CpuPool;
use siren_families::phonon::flow::{FlowBlock, FlowHead, FlowWeights, TimeEmbedder};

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

fn make_synthetic_weights(
    seed: u64,
    flow_time_rms_norm: bool,
    n_step: usize,
    with_input_lin_bias: bool,
) -> FlowWeights {
    let mut rng = Lcg::new(seed);
    let d_cond = 6;
    let d_latent = 4;
    let d_flow = 8;
    let n_freq = 3;
    let make_te = |r: &mut Lcg| TimeEmbedder {
        freqs: r.vec(n_freq, 2.0),
        up_w: r.vec(d_flow * 2 * n_freq, 0.3),
        up_b: r.vec(d_flow, 0.1),
        down_w: r.vec(d_flow * d_flow, 0.3),
        down_b: r.vec(d_flow, 0.1),
        norm: r.vec(d_flow, 1.0),
    };
    let make_blk = |r: &mut Lcg| FlowBlock {
        norm_w: r.vec(d_flow, 1.0),
        norm_b: r.vec(d_flow, 0.1),
        ada_w: r.vec(3 * d_flow * d_flow, 0.2),
        ada_b: r.vec(3 * d_flow, 0.05),
        up_w: r.vec(d_flow * d_flow, 0.25),
        up_b: r.vec(d_flow, 0.05),
        down_w: r.vec(d_flow * d_flow, 0.25),
        down_b: r.vec(d_flow, 0.05),
    };
    FlowWeights {
        d_cond,
        d_latent,
        d_flow,
        flow_time_rms_norm,
        n_step,
        eos_threshold: 4.0,
        input_proj_w: rng.vec(d_flow * d_latent, 0.3),
        input_proj_b: rng.vec(d_flow, 0.1),
        cond_embd_w: rng.vec(d_flow * d_cond, 0.3),
        cond_embd_b: rng.vec(d_flow, 0.1),
        time: vec![make_te(&mut rng), make_te(&mut rng)],
        blocks: vec![make_blk(&mut rng), make_blk(&mut rng)],
        final_ada_w: rng.vec(2 * d_flow * d_flow, 0.2),
        final_ada_b: rng.vec(2 * d_flow, 0.05),
        final_proj_w: rng.vec(d_latent * d_flow, 0.3),
        final_proj_b: rng.vec(d_latent, 0.05),
        out_eos_w: rng.vec(d_cond, 0.4),
        out_eos_b: 0.35,
        input_lin_w: rng.vec(d_cond * d_latent, 0.3),
        input_lin_b: if with_input_lin_bias {
            Some(rng.vec(d_cond, 0.1))
        } else {
            None
        },
    }
}

fn matvec(w: &[f32], b: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    (0..out_dim)
        .map(|o| {
            let mut acc = b[o];
            for i in 0..in_dim {
                acc += w[o * in_dim + i] * x[i];
            }
            acc
        })
        .collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn ref_layer_norm(x: &[f32], w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len() as f64;
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = x
        .iter()
        .map(|&v| {
            let d = f64::from(v) - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv = 1.0 / (var + f64::from(eps)).sqrt();
    (0..x.len())
        .map(|i| {
            let mut y = (f64::from(x[i]) - mean) * inv;
            if let Some(ws) = w {
                y *= f64::from(ws[i]);
            }
            if let Some(bs) = b {
                y += f64::from(bs[i]);
            }
            y as f32
        })
        .collect()
}

fn ref_time_embed(te: &TimeEmbedder, t: f32, d_flow: usize, rms_norm: bool) -> Vec<f32> {
    let nf = te.freqs.len();
    let mut emb = vec![0.0f32; 2 * nf];
    for i in 0..nf {
        emb[i] = (te.freqs[i] * t).cos();
        emb[nf + i] = (te.freqs[i] * t).sin();
    }
    let mut h = matvec(&te.up_w, &te.up_b, &emb, d_flow, 2 * nf);
    for v in &mut h {
        *v = silu(*v);
    }
    let cur = matvec(&te.down_w, &te.down_b, &h, d_flow, d_flow);
    let n = d_flow as f64;
    if rms_norm {
        let ms = cur
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            / n;
        let inv = (1.0 / (ms + 1e-5).sqrt()) as f32;
        (0..d_flow).map(|i| cur[i] * inv * te.norm[i]).collect()
    } else {
        let mean = cur.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = cur
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0);
        let inv = (1.0 / (var + 1e-5).sqrt()) as f32;
        (0..d_flow).map(|i| cur[i] * inv * te.norm[i]).collect()
    }
}

fn ref_flow_step(w: &FlowWeights, cond: &[f32], noise: &[f32]) -> (f32, Vec<f32>, Vec<f32>) {
    let eos = w.out_eos_b
        + w.out_eos_w
            .iter()
            .zip(cond.iter())
            .map(|(&a, &b)| a * b)
            .sum::<f32>();

    let mut latent = noise.to_vec();
    let c = matvec(&w.cond_embd_w, &w.cond_embd_b, cond, w.d_flow, w.d_cond);

    for step in 0..w.n_step {
        let s = step as f32 / w.n_step as f32;
        let t = (step + 1) as f32 / w.n_step as f32;
        let es = ref_time_embed(&w.time[0], s, w.d_flow, w.flow_time_rms_norm);
        let et = ref_time_embed(&w.time[1], t, w.d_flow, w.flow_time_rms_norm);
        let y_silu: Vec<f32> = (0..w.d_flow)
            .map(|i| silu(0.5 * (es[i] + et[i]) + c[i]))
            .collect();

        let mut cur = matvec(
            &w.input_proj_w,
            &w.input_proj_b,
            &latent,
            w.d_flow,
            w.d_latent,
        );
        for blk in &w.blocks {
            let mod_v = matvec(&blk.ada_w, &blk.ada_b, &y_silu, 3 * w.d_flow, w.d_flow);
            let mut h = ref_layer_norm(&cur, Some(&blk.norm_w), Some(&blk.norm_b), 1e-6);
            for i in 0..w.d_flow {
                h[i] = h[i] * (1.0 + mod_v[w.d_flow + i]) + mod_v[i];
            }
            let mut mid = matvec(&blk.up_w, &blk.up_b, &h, w.d_flow, w.d_flow);
            for v in &mut mid {
                *v = silu(*v);
            }
            let out = matvec(&blk.down_w, &blk.down_b, &mid, w.d_flow, w.d_flow);
            for i in 0..w.d_flow {
                cur[i] += mod_v[2 * w.d_flow + i] * out[i];
            }
        }
        let mod_f = matvec(
            &w.final_ada_w,
            &w.final_ada_b,
            &y_silu,
            2 * w.d_flow,
            w.d_flow,
        );
        let mut h = ref_layer_norm(&cur, None, None, 1e-6);
        for i in 0..w.d_flow {
            h[i] = h[i] * (1.0 + mod_f[w.d_flow + i]) + mod_f[i];
        }
        let v = matvec(&w.final_proj_w, &w.final_proj_b, &h, w.d_latent, w.d_flow);
        for i in 0..w.d_latent {
            latent[i] += v[i] / w.n_step as f32;
        }
    }

    let bias = w.input_lin_b.clone().unwrap_or_else(|| vec![0.0; w.d_cond]);
    let embd = matvec(&w.input_lin_w, &bias, &latent, w.d_cond, w.d_latent);
    (eos, latent, embd)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn synthetic_flow_matches_reference_all_modes() {
    let pool = CpuPool::new(2);
    for &(rms_norm, n_step, with_bias) in &[
        (true, 1usize, true),
        (false, 1usize, false),
        (true, 4usize, true),
        (false, 4usize, false),
    ] {
        let w = make_synthetic_weights(0xF10B_0001 + n_step as u64, rms_norm, n_step, with_bias);
        let mut rng = Lcg::new(0x1234_5678);
        let cond = rng.vec(w.d_cond, 1.0);
        let noise = rng.vec(w.d_latent, 1.0);

        let (ref_eos, ref_lat, ref_embd) = ref_flow_step(&w, &cond, &noise);
        let head = FlowHead::new(w).unwrap();
        let mut scratch = head.new_scratch();
        let mut lat = vec![0.0f32; head.d_latent()];
        let mut embd = vec![0.0f32; head.d_cond()];
        let eos = head
            .step(&pool, &cond, &noise, &mut scratch, &mut lat, &mut embd)
            .unwrap();

        assert!(
            (eos - ref_eos).abs() < 1e-6,
            "eos diff for rms={rms_norm} step={n_step}: {eos} vs {ref_eos}"
        );
        assert!(
            max_abs_diff(&lat, &ref_lat) < 1e-5,
            "latent diff for rms={rms_norm} step={n_step}: {}",
            max_abs_diff(&lat, &ref_lat)
        );
        assert!(
            max_abs_diff(&embd, &ref_embd) < 1e-5,
            "embd diff for rms={rms_norm} step={n_step}: {}",
            max_abs_diff(&embd, &ref_embd)
        );
    }
}

#[test]
fn rms_norm_and_unbiased_var_modes_differ() {
    let w_rms = make_synthetic_weights(0xCAFE_BABE, true, 1, true);
    let w_var = make_synthetic_weights(0xCAFE_BABE, false, 1, true);
    let h_rms = FlowHead::new(w_rms).unwrap();
    let h_var = FlowHead::new(w_var).unwrap();
    let diff = max_abs_diff(
        h_rms.time_table_entry(0).unwrap(),
        h_var.time_table_entry(0).unwrap(),
    );
    assert!(
        diff > 1e-3,
        "expected distinct time norm modes, diff={diff}"
    );
}

#[test]
fn flow_rejects_malformed_shapes() {
    let mut bad = make_synthetic_weights(7, true, 1, true);
    bad.input_proj_w.pop();
    assert!(FlowHead::new(bad).is_err());

    let mut bad_step = make_synthetic_weights(7, true, 0, true);
    bad_step.n_step = 0;
    assert!(FlowHead::new(bad_step).is_err());

    let mut bad_time = make_synthetic_weights(7, true, 1, true);
    bad_time.time.pop();
    assert!(FlowHead::new(bad_time).is_err());

    let mut bad_blk = make_synthetic_weights(7, true, 1, true);
    bad_blk.blocks.clear();
    assert!(FlowHead::new(bad_blk).is_err());

    let good = FlowHead::new(make_synthetic_weights(7, true, 1, true)).unwrap();
    let pool = CpuPool::new(1);
    let mut scratch = good.new_scratch();
    let mut lat = vec![0.0; good.d_latent()];
    let mut embd = vec![0.0; good.d_cond()];
    assert!(
        good.step(
            &pool,
            &vec![0.0; good.d_cond() - 1],
            &vec![0.0; good.d_latent()],
            &mut scratch,
            &mut lat,
            &mut embd
        )
        .is_err()
    );
    assert!(
        good.flow_forward(
            &pool,
            &vec![0.0; good.d_cond()],
            &vec![0.0; good.d_latent()],
            1,
            &mut scratch,
            &mut lat
        )
        .is_err()
    );
}

#[test]
fn real_phonon_flow_head_finite_and_timed() {
    let Some(path) = find_mmproj() else {
        eprintln!("skipping real_phonon_flow_head_finite_and_timed: mmproj not found");
        return;
    };
    let gguf = GgufFile::open(&path).unwrap();
    let head = FlowHead::from_gguf(&gguf).unwrap();
    assert_eq!(head.d_cond(), 512);
    assert_eq!(head.d_latent(), 32);
    assert_eq!(head.d_flow(), 512);
    assert_eq!(head.n_blocks(), 6);
    assert_eq!(head.n_step(), 1);
    assert!(head.flow_time_rms_norm());
    assert!((head.eos_threshold() - 4.0).abs() < 1e-6);

    let pool = CpuPool::new(2);
    let mut rng = Lcg::new(0x51A7_0001);
    let cond = rng.vec(head.d_cond(), 0.5);
    let noise = rng.vec(head.d_latent(), 1.0);
    let mut scratch = head.new_scratch();
    let mut lat = vec![0.0f32; head.d_latent()];
    let mut embd = vec![0.0f32; head.d_cond()];

    // Warmup
    let eos = head
        .step(&pool, &cond, &noise, &mut scratch, &mut lat, &mut embd)
        .unwrap();
    assert!(eos.is_finite());
    assert!(lat.iter().all(|v| v.is_finite()));
    assert!(embd.iter().all(|v| v.is_finite()));

    let iters = 50usize;
    let start = Instant::now();
    for _ in 0..iters {
        let _ = head
            .step(&pool, &cond, &noise, &mut scratch, &mut lat, &mut embd)
            .unwrap();
    }
    let ms_per_frame = start.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
    println!(
        "phonon flow_head step (2 threads, n_step=1): {ms_per_frame:.3} ms/frame (eos={eos:.4})"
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
fn real_phonon_flow_matches_golden_fixtures() {
    let (Some(mmproj), Some(fix_dir)) = (find_mmproj(), find_fixtures_dir()) else {
        eprintln!("skipping real_phonon_flow_matches_golden_fixtures: mmproj or fixtures absent");
        return;
    };
    let gguf = GgufFile::open(&mmproj).unwrap();
    let head = FlowHead::from_gguf(&gguf).unwrap();
    let pool = CpuPool::new(2);
    let mut scratch = head.new_scratch();
    let mut lat = vec![0.0f32; head.d_latent()];
    let mut embd = vec![0.0f32; head.d_cond()];

    for prefix in ["tiny", "tiny_t0"] {
        let h_states = read_f32_file(&fix_dir.join(format!("{prefix}_h_states.f32")));
        let noise = read_f32_file(&fix_dir.join(format!("{prefix}_noise.f32")));
        let ref_eos = read_f32_file(&fix_dir.join(format!("{prefix}_eos_scores.f32")));
        let ref_feats = read_f32_file(&fix_dir.join(format!("{prefix}_feats.f32")));
        let ref_embd = read_f32_file(&fix_dir.join(format!("{prefix}_gen_embd.f32")));

        let n_steps = ref_eos.len();
        let n_kept = ref_feats.len() / head.d_latent();
        assert_eq!(h_states.len(), n_steps * head.d_cond());
        assert_eq!(noise.len(), n_steps * head.d_latent());
        assert_eq!(ref_embd.len(), n_steps * head.d_cond());

        let mut max_eos_err = 0.0f32;
        let mut max_lat_err = 0.0f32;
        let mut max_embd_err = 0.0f32;
        for step in 0..n_steps {
            let h = &h_states[step * head.d_cond()..(step + 1) * head.d_cond()];
            let n = &noise[step * head.d_latent()..(step + 1) * head.d_latent()];
            let eos = head
                .step(&pool, h, n, &mut scratch, &mut lat, &mut embd)
                .unwrap();
            max_eos_err = max_eos_err.max((eos - ref_eos[step]).abs());
            if step < n_kept {
                let want_lat = &ref_feats[step * head.d_latent()..(step + 1) * head.d_latent()];
                max_lat_err = max_lat_err.max(max_abs_diff(&lat, want_lat));
            }
            let want_embd = &ref_embd[step * head.d_cond()..(step + 1) * head.d_cond()];
            max_embd_err = max_embd_err.max(max_abs_diff(&embd, want_embd));
        }
        println!(
            "phonon flow fixture '{prefix}' max-abs-diff: eos={max_eos_err:.3e}, latent={max_lat_err:.3e}, gen_embd={max_embd_err:.3e}"
        );
        assert!(max_eos_err < 1e-4, "{prefix} eos diff={max_eos_err}");
        assert!(max_lat_err < 1e-4, "{prefix} latent diff={max_lat_err}");
        assert!(max_embd_err < 1e-4, "{prefix} gen_embd diff={max_embd_err}");
    }
}
