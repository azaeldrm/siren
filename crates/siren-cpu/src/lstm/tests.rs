use super::*;

struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        let bits = ((self.0 >> 32) as u32) & 0x00ff_ffff;
        ((bits as f32 / (0x00ff_ffff as f32)) * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut worst = 0usize;
    for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
            worst = i;
        }
    }
    assert!(
        max_diff <= tol,
        "{ctx}: max_diff={max_diff} > tol={tol} at idx={worst} (got {}, want {})",
        actual[worst],
        expected[worst]
    );
}

struct OwnedLstm {
    w_ih: Vec<f32>,
    w_hh: Vec<f32>,
    bias: Vec<f32>,
    h: usize,
    d: usize,
}

impl OwnedLstm {
    fn random(rng: &mut Lcg, d: usize, h: usize) -> Self {
        let scale = 1.0 / (d.max(h) as f32).sqrt();
        Self {
            w_ih: rng.vec(4 * h * d, scale),
            w_hh: rng.vec(4 * h * h, scale),
            bias: rng.vec(4 * h, 0.5),
            h,
            d,
        }
    }

    fn as_weights(&self) -> LstmWeights<'_> {
        LstmWeights {
            w_ih: &self.w_ih,
            w_hh: &self.w_hh,
            bias: &self.bias,
            hidden_size: self.h,
            input_size: self.d,
        }
    }
}

fn check_lstm_case(rng: &mut Lcg, t_steps: usize, d: usize, h: usize, tol: f32, tag: &str) {
    let x = rng.vec(t_steps * d, 1.0);
    let fwd = OwnedLstm::random(rng, d, h);
    let bwd = OwnedLstm::random(rng, d, h);

    // Unidirectional forward & reverse.
    for &reverse in &[false, true] {
        let mut want = vec![0.0f32; t_steps * h];
        lstm_f32_plain(&x, t_steps, &fwd.as_weights(), reverse, &mut want);

        for &threads in &[1usize, 2, 4] {
            let pool = CpuPool::new(threads);
            let mut got = vec![f32::NAN; t_steps * h];
            lstm_f32(&pool, &x, t_steps, &fwd.as_weights(), reverse, &mut got);
            assert_close(
                &got,
                &want,
                tol,
                &format!("{tag} uni rev={reverse} threads={threads}"),
            );
        }
    }

    // Bidirectional.
    let mut want_bi = vec![0.0f32; t_steps * 2 * h];
    bilstm_f32_plain(
        &x,
        t_steps,
        &fwd.as_weights(),
        &bwd.as_weights(),
        &mut want_bi,
    );
    for &threads in &[1usize, 2, 4] {
        let pool = CpuPool::new(threads);
        let mut got_bi = vec![f32::NAN; t_steps * 2 * h];
        bilstm_f32(
            &pool,
            &x,
            t_steps,
            &fwd.as_weights(),
            &bwd.as_weights(),
            &mut got_bi,
        );
        assert_close(
            &got_bi,
            &want_bi,
            tol,
            &format!("{tag} bi threads={threads}"),
        );
    }
}

#[test]
fn lstm_analytical_two_step_and_reverse() {
    // H = 1, D = 1 so every gate is hand-computable.
    // Gate order: (i, f, g, o).
    let w_ih = [0.5f32, -0.2, 0.8, 0.3];
    let w_hh = [0.1f32, 0.4, -0.3, 0.2];
    let bias = [0.1f32, 0.2, -0.1, 0.4];
    let weights = LstmWeights {
        w_ih: &w_ih,
        w_hh: &w_hh,
        bias: &bias,
        hidden_size: 1,
        input_size: 1,
    };
    let x = [1.0f32, -2.0f32];

    let step = |xv: f32, hp: f32, cp: f32| -> (f32, f32) {
        let gi = sigmoid_f32(bias[0] + w_ih[0] * xv + w_hh[0] * hp);
        let gf = sigmoid_f32(bias[1] + w_ih[1] * xv + w_hh[1] * hp);
        let gg = (bias[2] + w_ih[2] * xv + w_hh[2] * hp).tanh();
        let go = sigmoid_f32(bias[3] + w_ih[3] * xv + w_hh[3] * hp);
        let c_new = gf * cp + gi * gg;
        let h_new = go * c_new.tanh();
        (h_new, c_new)
    };

    // Forward: t=0 then t=1.
    let (hf0, cf0) = step(x[0], 0.0, 0.0);
    let (hf1, _) = step(x[1], hf0, cf0);
    let want_fwd = [hf0, hf1];

    // Reverse: t=1 then t=0.
    let (hr1, cr1) = step(x[1], 0.0, 0.0);
    let (hr0, _) = step(x[0], hr1, cr1);
    let want_rev = [hr0, hr1];

    let pool = CpuPool::new(2);
    let mut out_fwd_plain = [0.0f32; 2];
    let mut out_fwd_fast = [0.0f32; 2];
    lstm_f32_plain(&x, 2, &weights, false, &mut out_fwd_plain);
    lstm_f32(&pool, &x, 2, &weights, false, &mut out_fwd_fast);
    assert_close(&out_fwd_plain, &want_fwd, 1e-6, "analytical_fwd_plain");
    assert_close(&out_fwd_fast, &want_fwd, 1e-5, "analytical_fwd_fast");

    let mut out_rev_plain = [0.0f32; 2];
    let mut out_rev_fast = [0.0f32; 2];
    lstm_f32_plain(&x, 2, &weights, true, &mut out_rev_plain);
    lstm_f32(&pool, &x, 2, &weights, true, &mut out_rev_fast);
    assert_close(&out_rev_plain, &want_rev, 1e-6, "analytical_rev_plain");
    assert_close(&out_rev_fast, &want_rev, 1e-5, "analytical_rev_fast");

    let want_bi = [hf0, hr0, hf1, hr1];
    let mut out_bi_fast = [0.0f32; 4];
    bilstm_f32(&pool, &x, 2, &weights, &weights, &mut out_bi_fast);
    assert_close(&out_bi_fast, &want_bi, 1e-5, "analytical_bi_fast");
}

#[test]
fn lstm_tiny_odd_and_large_shapes() {
    let mut rng = Lcg::new(0x1570_0001);
    check_lstm_case(&mut rng, 1, 3, 2, 1e-4, "tiny_1_3_2");
    check_lstm_case(&mut rng, 7, 17, 13, 1e-4, "odd_7_17_13");
    check_lstm_case(&mut rng, 100, 64, 48, 1e-4, "large_100_64_48");
}

#[test]
fn lstm_tts_shapes() {
    let mut rng = Lcg::new(0x1570_7751);
    check_lstm_case(&mut rng, 11, 640, 256, 1e-4, "shape_d640_h256");
    check_lstm_case(&mut rng, 13, 512, 256, 1e-4, "shape_d512_h256");
}
