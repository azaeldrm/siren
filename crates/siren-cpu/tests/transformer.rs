use std::time::Instant;

use siren_core::gguf::quant::quantize_q8_0;
use siren_cpu::CpuPool;
use siren_cpu::activations::{
    apply_rope_normal_inplace, apply_rope_normal_inplace_plain, elu_inplace, elu_inplace_plain,
    fill_rope_tables_range, gelu_erf_inplace, gelu_erf_inplace_plain,
};
use siren_cpu::transformer::{
    FfnWeights, KvCache, NormWeights, RopeStyle, Transformer, TransformerConfig, TransformerLayer,
    WeightMatrix, causal_attention_head, causal_attention_head_plain,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn make_f32_weight(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> WeightMatrix {
    WeightMatrix::f32(rng.vec(rows * cols, scale), rows, cols).unwrap()
}

fn make_q8_weight(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> WeightMatrix {
    let f = rng.vec(rows * cols, scale);
    let mut q = vec![0u8; rows * (cols / 32) * 34];
    quantize_q8_0(&f, &mut q).unwrap();
    WeightMatrix::q8_0(q, rows, cols).unwrap()
}

fn make_layernorm(rng: &mut Rng, dim: usize) -> NormWeights {
    let weight: Vec<f32> = (0..dim).map(|_| 1.0 + rng.next_f32(0.1)).collect();
    let bias = rng.vec(dim, 0.05);
    NormWeights::LayerNorm {
        weight,
        bias,
        eps: 1e-5,
    }
}

fn make_rmsnorm(rng: &mut Rng, dim: usize) -> NormWeights {
    let weight: Vec<f32> = (0..dim).map(|_| 1.0 + rng.next_f32(0.1)).collect();
    NormWeights::RmsNorm { weight, eps: 1e-5 }
}

fn make_layer_gelu_ln(
    rng: &mut Rng,
    cfg: &TransformerConfig,
    exact_erf: bool,
    q8: bool,
    with_layer_scale: bool,
    with_bias: bool,
) -> TransformerLayer {
    let d = cfg.d_model;
    let kv = cfg.kv_dim();
    let ff = cfg.n_ff;
    let w_scale = 0.08;
    let mk = |rng: &mut Rng, r: usize, c: usize| {
        if q8 {
            make_q8_weight(rng, r, c, w_scale)
        } else {
            make_f32_weight(rng, r, c, w_scale)
        }
    };
    TransformerLayer {
        attn_norm: make_layernorm(rng, d),
        wq: mk(rng, d, d),
        wk: mk(rng, kv, d),
        wv: mk(rng, kv, d),
        wo: mk(rng, d, d),
        bq: with_bias.then(|| rng.vec(d, 0.05)),
        bk: with_bias.then(|| rng.vec(kv, 0.05)),
        bv: with_bias.then(|| rng.vec(kv, 0.05)),
        bo: with_bias.then(|| rng.vec(d, 0.05)),
        q_norm: None,
        k_norm: None,
        attn_scale: with_layer_scale.then(|| (0..d).map(|_| 0.5 + rng.next_f32(0.2)).collect()),
        ffn_norm: make_layernorm(rng, d),
        ffn: FfnWeights::Gelu {
            up: mk(rng, ff, d),
            down: mk(rng, d, ff),
            exact_erf,
        },
        ffn_scale: with_layer_scale.then(|| (0..d).map(|_| 0.5 + rng.next_f32(0.2)).collect()),
    }
}

fn make_layer_swiglu_rms_gqa(
    rng: &mut Rng,
    cfg: &TransformerConfig,
    with_qk_norm: bool,
) -> TransformerLayer {
    let d = cfg.d_model;
    let kv = cfg.kv_dim();
    let ff = cfg.n_ff;
    let w_scale = 0.08;
    TransformerLayer {
        attn_norm: make_rmsnorm(rng, d),
        wq: make_f32_weight(rng, d, d, w_scale),
        wk: make_f32_weight(rng, kv, d, w_scale),
        wv: make_f32_weight(rng, kv, d, w_scale),
        wo: make_f32_weight(rng, d, d, w_scale),
        bq: None,
        bk: None,
        bv: None,
        bo: None,
        q_norm: with_qk_norm.then(|| {
            (
                (0..cfg.head_dim).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                1e-5,
            )
        }),
        k_norm: with_qk_norm.then(|| {
            (
                (0..cfg.head_dim).map(|_| 1.0 + rng.next_f32(0.1)).collect(),
                1e-5,
            )
        }),
        attn_scale: None,
        ffn_norm: make_rmsnorm(rng, d),
        ffn: FfnWeights::SwiGlu {
            gate: make_f32_weight(rng, ff, d, w_scale),
            up: make_f32_weight(rng, ff, d, w_scale),
            down: make_f32_weight(rng, d, ff, w_scale),
        },
        ffn_scale: None,
    }
}

fn make_layer_swiglu_rms_q8(rng: &mut Rng, cfg: &TransformerConfig) -> TransformerLayer {
    let d = cfg.d_model;
    let kv = cfg.kv_dim();
    let ff = cfg.n_ff;
    let w_scale = 0.04;
    TransformerLayer {
        attn_norm: make_rmsnorm(rng, d),
        wq: make_q8_weight(rng, d, d, w_scale),
        wk: make_q8_weight(rng, kv, d, w_scale),
        wv: make_q8_weight(rng, kv, d, w_scale),
        wo: make_q8_weight(rng, d, d, w_scale),
        bq: None,
        bk: None,
        bv: None,
        bo: None,
        q_norm: Some(((0..cfg.head_dim).map(|_| 1.0).collect(), 1e-5)),
        k_norm: Some(((0..cfg.head_dim).map(|_| 1.0).collect(), 1e-5)),
        attn_scale: None,
        ffn_norm: make_rmsnorm(rng, d),
        ffn: FfnWeights::SwiGlu {
            gate: make_q8_weight(rng, ff, d, w_scale),
            up: make_q8_weight(rng, ff, d, w_scale),
            down: make_q8_weight(rng, d, ff, w_scale),
        },
        ffn_scale: None,
    }
}

// ============================================================================
// 1. Plain vs fast equivalence
// ============================================================================

#[test]
fn plain_vs_fast_activations_rope_and_attention() {
    let mut rng = Rng::new(42);
    let extremes = [
        -100.0f32, -88.0, -87.5, -10.0, -1.0, -0.0, 0.0, 1.0, 10.0, 100.0,
    ];

    for len in (1..=257)
        .step_by(7)
        .chain([1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 256, 257])
    {
        let mut base = rng.vec(len, 6.0);
        for (i, &e) in extremes.iter().enumerate() {
            if i < len {
                base[i] = e;
            }
        }

        let mut elu_p = base.clone();
        let mut elu_f = base.clone();
        elu_inplace_plain(&mut elu_p);
        elu_inplace(&mut elu_f);
        for (i, (&p, &f)) in elu_p.iter().zip(elu_f.iter()).enumerate() {
            let tol = 1e-5 * p.abs().max(1.0);
            assert!((p - f).abs() <= tol, "elu len={len} i={i}: {p} vs {f}");
        }

        let mut gelu_p = base.clone();
        let mut gelu_f = base;
        gelu_erf_inplace_plain(&mut gelu_p);
        gelu_erf_inplace(&mut gelu_f);
        for (i, (&p, &f)) in gelu_p.iter().zip(gelu_f.iter()).enumerate() {
            let tol = 1e-5 * p.abs().max(1.0);
            assert!((p - f).abs() <= tol, "gelu_erf len={len} i={i}: {p} vs {f}");
        }
    }

    // RoPE Normal plain vs fast.
    for head_dim in [2, 4, 6, 8, 14, 16, 22, 64] {
        let n_tokens = 9;
        let n_heads = 5;
        let mut cos = vec![0.0f32; n_tokens * head_dim];
        let mut sin = vec![0.0f32; n_tokens * head_dim];
        fill_rope_tables_range(10_000.0, head_dim, 7, n_tokens, &mut cos, &mut sin);
        let data = rng.vec(n_tokens * n_heads * head_dim, 3.0);
        let mut p = data.clone();
        let mut f = data;
        apply_rope_normal_inplace_plain(&mut p, &cos, &sin, n_tokens, n_heads, head_dim);
        apply_rope_normal_inplace(&mut f, &cos, &sin, n_tokens, n_heads, head_dim);
        assert!(max_abs_diff(&p, &f) <= 1e-5, "rope_normal dim={head_dim}");
    }

    // Causal attention plain vs fast (odd head_dim and kv_len, plus extreme values).
    for &(head_dim, kv_len) in &[
        (1, 1),
        (3, 5),
        (7, 17),
        (8, 16),
        (15, 33),
        (16, 64),
        (23, 129),
        (64, 257),
    ] {
        let q = rng.vec(head_dim, 1.5);
        let k = rng.vec(kv_len * head_dim, 1.5);
        let v = rng.vec(kv_len * head_dim, 1.5);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut sp = vec![0.0f32; kv_len];
        let mut sf = vec![0.0f32; kv_len];
        let mut op = vec![0.0f32; head_dim];
        let mut of = vec![0.0f32; head_dim];
        causal_attention_head_plain(&q, &k, &v, kv_len, head_dim, scale, &mut sp, &mut op);
        causal_attention_head(&q, &k, &v, kv_len, head_dim, scale, &mut sf, &mut of);
        let diff = max_abs_diff(&op, &of);
        assert!(
            diff <= 1e-5,
            "attention head_dim={head_dim} kv_len={kv_len}: diff={diff}"
        );
    }

    // Extreme attention scores (-100, 0, +100).
    let head_dim = 16;
    let kv_len = 24;
    let q = vec![10.0f32; head_dim];
    let mut k = vec![0.0f32; kv_len * head_dim];
    for i in 0..head_dim {
        k[i] = -10.0;
        k[7 * head_dim + i] = 10.0;
        k[23 * head_dim + i] = 0.0;
    }
    let v = rng.vec(kv_len * head_dim, 1.0);
    let mut sp = vec![0.0f32; kv_len];
    let mut sf = vec![0.0f32; kv_len];
    let mut op = vec![0.0f32; head_dim];
    let mut of = vec![0.0f32; head_dim];
    causal_attention_head_plain(&q, &k, &v, kv_len, head_dim, 1.0, &mut sp, &mut op);
    causal_attention_head(&q, &k, &v, kv_len, head_dim, 1.0, &mut sf, &mut of);
    assert!(max_abs_diff(&op, &of) <= 1e-5);
}

// ============================================================================
// 2. Step-by-step == full pass
// ============================================================================

fn assert_step_by_step_matches_full(
    model: &Transformer,
    pool: &CpuPool,
    x: &[f32],
    seq_len: usize,
    label: &str,
) {
    let d = model.config().d_model;

    let mut full_cache = model.new_kv_cache();
    let mut full_scratch = model.new_scratch(seq_len);
    let mut full_out = vec![0.0f32; seq_len * d];
    model
        .forward(
            pool,
            x,
            seq_len,
            &mut full_cache,
            &mut full_scratch,
            &mut full_out,
        )
        .unwrap();

    let mut step_cache = model.new_kv_cache();
    let mut step_scratch = model.new_scratch(1);
    let mut step_out = vec![0.0f32; seq_len * d];
    for t in 0..seq_len {
        model
            .forward(
                pool,
                &x[t * d..(t + 1) * d],
                1,
                &mut step_cache,
                &mut step_scratch,
                &mut step_out[t * d..(t + 1) * d],
            )
            .unwrap();
    }

    let diff = max_abs_diff(&full_out, &step_out);
    assert!(diff < 1e-4, "{label}: step vs full max diff = {diff}");

    // Also verify `forward_last` matches the last token of `forward`.
    let mut last_cache = model.new_kv_cache();
    let mut last_scratch = model.new_scratch(seq_len);
    let mut last_out = vec![0.0f32; d];
    model
        .forward_last(
            pool,
            x,
            seq_len,
            &mut last_cache,
            &mut last_scratch,
            &mut last_out,
        )
        .unwrap();
    let last_diff = max_abs_diff(&full_out[(seq_len - 1) * d..], &last_out);
    assert!(last_diff < 1e-4, "{label}: forward_last diff = {last_diff}");

    // Verify decoding one more token from `last_cache` matches `full_cache`.
    let mut extra_rng = Rng::new(999);
    let next_tok = extra_rng.vec(d, 0.5);
    let mut next_full = vec![0.0f32; d];
    let mut next_last = vec![0.0f32; d];
    model
        .forward(
            pool,
            &next_tok,
            1,
            &mut full_cache,
            &mut step_scratch,
            &mut next_full,
        )
        .unwrap();
    model
        .forward(
            pool,
            &next_tok,
            1,
            &mut last_cache,
            &mut step_scratch,
            &mut next_last,
        )
        .unwrap();
    let next_diff = max_abs_diff(&next_full, &next_last);
    assert!(
        next_diff < 1e-4,
        "{label}: post-forward_last next token diff = {next_diff}"
    );
}

#[test]
fn step_by_step_matches_full_all_architectures() {
    let pool = CpuPool::new(2);
    let mut rng = Rng::new(123);
    let seq_len = 19;

    // (a) LayerNorm + Normal RoPE + GELU(erf) + F32 + bias + LayerScale
    {
        let cfg = TransformerConfig {
            d_model: 64,
            n_heads: 4,
            n_kv_heads: 4,
            head_dim: 16,
            n_ff: 128,
            max_seq_len: 12, // intentionally smaller to test dynamic RoPE growth
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Normal,
            sliding_window: None,
        };
        let layers = (0..2)
            .map(|_| make_layer_gelu_ln(&mut rng, &cfg, true, false, true, true))
            .collect();
        let final_norm = Some(make_layernorm(&mut rng, cfg.d_model));
        let model = Transformer::new(cfg.clone(), layers, final_norm).unwrap();
        let x = rng.vec(seq_len * cfg.d_model, 0.5);
        assert_step_by_step_matches_full(&model, &pool, &x, seq_len, "ln_normal_gelu_erf_f32");
    }

    // (b) LayerNorm + Normal RoPE + GELU(tanh) + Q8_0 + bias
    {
        let cfg = TransformerConfig {
            d_model: 64,
            n_heads: 4,
            n_kv_heads: 4,
            head_dim: 16,
            n_ff: 128,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Normal,
            sliding_window: None,
        };
        let layers = (0..2)
            .map(|_| make_layer_gelu_ln(&mut rng, &cfg, false, true, false, true))
            .collect();
        let final_norm = Some(make_layernorm(&mut rng, cfg.d_model));
        let model = Transformer::new(cfg.clone(), layers, final_norm).unwrap();
        let x = rng.vec(seq_len * cfg.d_model, 0.5);
        assert_step_by_step_matches_full(&model, &pool, &x, seq_len, "ln_normal_gelu_tanh_q8");
    }

    // (c) RMSNorm + NeoX RoPE + SwiGLU + GQA (8 q heads, 2 kv heads) + QK-norm + F32
    {
        let cfg = TransformerConfig {
            d_model: 128,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 16,
            n_ff: 256,
            max_seq_len: 32,
            rope_theta: 10_000.0,
            rope_style: RopeStyle::Neox,
            sliding_window: None,
        };
        let layers = (0..2)
            .map(|_| make_layer_swiglu_rms_gqa(&mut rng, &cfg, true))
            .collect();
        let final_norm = Some(make_rmsnorm(&mut rng, cfg.d_model));
        let model = Transformer::new(cfg.clone(), layers, final_norm).unwrap();
        let x = rng.vec(seq_len * cfg.d_model, 0.5);
        assert_step_by_step_matches_full(&model, &pool, &x, seq_len, "rms_neox_swiglu_gqa_qknorm");
    }
}

// ============================================================================
// 3. Sliding-window streaming parity
// ============================================================================

#[test]
fn sliding_window_streaming_parity_and_constant_memory() {
    let pool = CpuPool::new(2);
    let mut rng = Rng::new(777);
    let window = 8;
    let total_tokens = 24;
    let d = 64;

    let cfg = TransformerConfig {
        d_model: d,
        n_heads: 4,
        n_kv_heads: 4,
        head_dim: 16,
        n_ff: 128,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Normal,
        sliding_window: Some(window),
    };
    let layers = (0..2)
        .map(|_| make_layer_gelu_ln(&mut rng, &cfg, true, false, true, true))
        .collect();
    let model = Transformer::new(cfg, layers, Some(make_layernorm(&mut rng, d))).unwrap();
    let x = rng.vec(total_tokens * d, 0.5);

    let run_chunks = |chunk: usize| -> Vec<f32> {
        let mut cache = model.new_kv_cache_with_capacity(chunk.max(1));
        let init_cap = cache.capacity();
        let mut scratch = model.new_scratch(chunk);
        let mut out = vec![0.0f32; total_tokens * d];
        let mut pos = 0;
        while pos < total_tokens {
            let n = chunk.min(total_tokens - pos);
            model
                .forward(
                    &pool,
                    &x[pos * d..(pos + n) * d],
                    n,
                    &mut cache,
                    &mut scratch,
                    &mut out[pos * d..(pos + n) * d],
                )
                .unwrap();
            assert_eq!(
                cache.capacity(),
                init_cap,
                "chunk={chunk} resized ring cache"
            );
            pos += n;
        }
        out
    };

    let out_all = run_chunks(total_tokens);
    for chunk in [1, 4, 6] {
        let out_c = run_chunks(chunk);
        let diff = max_abs_diff(&out_all, &out_c);
        assert!(diff < 1e-4, "sliding window chunk={chunk} diff={diff}");
    }

    // Stream past 3 * window (30 tokens) with chunk_cap=1 and verify constant ring size & parity.
    let long_n = 30;
    let x_long = rng.vec(long_n * d, 0.5);
    let mut cache_1 = model.new_kv_cache_with_capacity(1);
    let cap_1 = cache_1.capacity();
    let mut scratch_1 = model.new_scratch(1);
    let mut out_1 = vec![0.0f32; long_n * d];
    for t in 0..long_n {
        model
            .forward(
                &pool,
                &x_long[t * d..(t + 1) * d],
                1,
                &mut cache_1,
                &mut scratch_1,
                &mut out_1[t * d..(t + 1) * d],
            )
            .unwrap();
        assert_eq!(cache_1.capacity(), cap_1, "ring memory must stay constant");
        assert_eq!(cache_1.pos(), t + 1);
        assert_eq!(cache_1.len(), (t + 1).min(window));
    }

    let mut cache_all = model.new_kv_cache_with_capacity(long_n);
    let mut scratch_all = model.new_scratch(long_n);
    let mut out_long_all = vec![0.0f32; long_n * d];
    model
        .forward(
            &pool,
            &x_long,
            long_n,
            &mut cache_all,
            &mut scratch_all,
            &mut out_long_all,
        )
        .unwrap();
    let diff = max_abs_diff(&out_1, &out_long_all);
    assert!(diff < 1e-4, "long stream diff={diff}");
}

// ============================================================================
// 4. KV cache truncate and state rebuild
// ============================================================================

#[test]
fn kv_cache_truncate_and_rebuild() {
    let pool = CpuPool::new(2);
    let mut rng = Rng::new(314);
    let d = 64;
    let cfg = TransformerConfig {
        d_model: d,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 16,
        n_ff: 128,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Neox,
        sliding_window: None,
    };
    let layers = (0..2)
        .map(|_| make_layer_swiglu_rms_gqa(&mut rng, &cfg, true))
        .collect();
    let model = Transformer::new(cfg, layers, Some(make_rmsnorm(&mut rng, d))).unwrap();

    let prefix = rng.vec(10 * d, 0.5);
    let branch_a = rng.vec(5 * d, 0.5);
    let branch_b = rng.vec(5 * d, 0.5);

    let mut cache = model.new_kv_cache();
    let mut scratch = model.new_scratch(16);
    let mut tmp = vec![0.0f32; 15 * d];
    model
        .forward(
            &pool,
            &prefix,
            10,
            &mut cache,
            &mut scratch,
            &mut tmp[..10 * d],
        )
        .unwrap();
    model
        .forward(
            &pool,
            &branch_a,
            5,
            &mut cache,
            &mut scratch,
            &mut tmp[10 * d..15 * d],
        )
        .unwrap();
    assert_eq!(cache.pos(), 15);

    cache.truncate(10).unwrap();
    assert_eq!(cache.pos(), 10);

    let mut out_trunc = vec![0.0f32; 5 * d];
    for t in 0..5 {
        model
            .forward(
                &pool,
                &branch_b[t * d..(t + 1) * d],
                1,
                &mut cache,
                &mut scratch,
                &mut out_trunc[t * d..(t + 1) * d],
            )
            .unwrap();
    }

    let mut combined = prefix.clone();
    combined.extend_from_slice(&branch_b);
    let mut fresh_cache = model.new_kv_cache();
    let mut out_fresh = vec![0.0f32; 15 * d];
    model
        .forward(
            &pool,
            &combined,
            15,
            &mut fresh_cache,
            &mut scratch,
            &mut out_fresh,
        )
        .unwrap();
    assert!(max_abs_diff(&out_trunc, &out_fresh[10 * d..]) < 1e-4);

    // State rebuild from saved `[0..k]` on a fresh cache and continuing `[k..n]`.
    let k = 7;
    let n = 15;
    let mut rebuild_cache = model.new_kv_cache();
    let mut rebuild_out = vec![0.0f32; n * d];
    model
        .forward(
            &pool,
            &combined[..k * d],
            k,
            &mut rebuild_cache,
            &mut scratch,
            &mut rebuild_out[..k * d],
        )
        .unwrap();
    for t in k..n {
        model
            .forward(
                &pool,
                &combined[t * d..(t + 1) * d],
                1,
                &mut rebuild_cache,
                &mut scratch,
                &mut rebuild_out[t * d..(t + 1) * d],
            )
            .unwrap();
    }
    assert!(max_abs_diff(&rebuild_out, &out_fresh) < 1e-4);
}

// ============================================================================
// 5. Validation errors (no panics)
// ============================================================================

#[test]
fn validation_errors_return_err() {
    let pool = CpuPool::new(1);
    let mut rng = Rng::new(55);

    // Weight shape constructors.
    assert!(WeightMatrix::f32(vec![0.0; 3], 2, 2).is_err());
    assert!(WeightMatrix::f16(vec![0; 5], 2, 2).is_err());
    assert!(WeightMatrix::bf16(vec![0; 3], 2, 2).is_err());
    assert!(WeightMatrix::q8_0(vec![0; 34], 1, 30).is_err()); // cols not mult of 32
    assert!(WeightMatrix::q8_0(vec![0; 33], 1, 32).is_err());

    let bad_d = TransformerConfig {
        d_model: 32,
        n_heads: 4,
        n_kv_heads: 4,
        head_dim: 16, // 4 * 16 = 64 != 32
        n_ff: 64,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Normal,
        sliding_window: None,
    };
    assert!(Transformer::new(bad_d, vec![], None).is_err());

    let bad_gqa = TransformerConfig {
        d_model: 64,
        n_heads: 4,
        n_kv_heads: 3, // 4 % 3 != 0
        head_dim: 16,
        n_ff: 64,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Neox,
        sliding_window: None,
    };
    assert!(Transformer::new(bad_gqa, vec![], None).is_err());

    // Mismatched layer weight shape.
    let cfg = TransformerConfig {
        d_model: 64,
        n_heads: 4,
        n_kv_heads: 4,
        head_dim: 16,
        n_ff: 128,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Normal,
        sliding_window: None,
    };
    let mut bad_layer = make_layer_gelu_ln(&mut rng, &cfg, true, false, false, false);
    bad_layer.wo = make_f32_weight(&mut rng, 32, 64, 0.05);
    assert!(Transformer::new(cfg.clone(), vec![bad_layer], None).is_err());

    // Valid model runtime validation checks.
    let good = Transformer::new(
        cfg.clone(),
        vec![make_layer_gelu_ln(
            &mut rng, &cfg, true, false, false, false,
        )],
        None,
    )
    .unwrap();
    let mut cache = good.new_kv_cache();
    let mut scratch = good.new_scratch(4);
    assert!(cache.truncate(1).is_err());
    assert!(
        good.forward(
            &pool,
            &[0.0; 10],
            1,
            &mut cache,
            &mut scratch,
            &mut vec![0.0; 64]
        )
        .is_err()
    );
    assert!(
        good.forward(
            &pool,
            &vec![0.0; 64],
            1,
            &mut cache,
            &mut scratch,
            &mut [0.0; 10]
        )
        .is_err()
    );

    // Mismatched cache.
    let other_cfg = TransformerConfig {
        sliding_window: Some(4),
        ..cfg
    };
    let mut wrong_cache = KvCache::new(&other_cfg, 1);
    assert!(
        good.forward(
            &pool,
            &vec![0.0; 64],
            1,
            &mut wrong_cache,
            &mut scratch,
            &mut vec![0.0; 64]
        )
        .is_err()
    );
}

// ============================================================================
// 6. Quick speed check (2 threads)
// ============================================================================

#[test]
fn speed_check_two_threads() {
    let pool = CpuPool::new(2);
    let mut rng = Rng::new(2026);

    // (a) 6-layer d=512 ff=2048 Q8_0 single-step decode at kv_len=200.
    let cfg_q8 = TransformerConfig {
        d_model: 512,
        n_heads: 8,
        n_kv_heads: 8,
        head_dim: 64,
        n_ff: 2048,
        max_seq_len: 256,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Neox,
        sliding_window: None,
    };
    let layers_q8 = (0..6)
        .map(|_| make_layer_swiglu_rms_q8(&mut rng, &cfg_q8))
        .collect();
    let model_q8 =
        Transformer::new(cfg_q8.clone(), layers_q8, Some(make_rmsnorm(&mut rng, 512))).unwrap();
    let mut cache_q8 = model_q8.new_kv_cache();
    let mut scratch_q8 = model_q8.new_scratch(200);
    let prefill = rng.vec(200 * 512, 0.05);
    let mut prefill_out = vec![0.0f32; 512];
    model_q8
        .forward_last(
            &pool,
            &prefill,
            200,
            &mut cache_q8,
            &mut scratch_q8,
            &mut prefill_out,
        )
        .unwrap();

    let step_in = rng.vec(512, 0.05);
    let mut step_out = vec![0.0f32; 512];
    let steps = 20;
    // Warm up once so scratch is ready.
    cache_q8.truncate(200).unwrap();
    model_q8
        .forward(
            &pool,
            &step_in,
            1,
            &mut cache_q8,
            &mut scratch_q8,
            &mut step_out,
        )
        .unwrap();
    let t0 = Instant::now();
    for _ in 0..steps {
        cache_q8.truncate(200).unwrap();
        model_q8
            .forward(
                &pool,
                &step_in,
                1,
                &mut cache_q8,
                &mut scratch_q8,
                &mut step_out,
            )
            .unwrap();
    }
    let ms_per_step = t0.elapsed().as_secs_f64() * 1000.0 / steps as f64;
    eprintln!("BENCH 6L d=512 ff=2048 Q8_0 decode (kv_len=200, 2T): {ms_per_step:.2} ms/step");

    // (b) 2-layer d=512 ff=2048 F32 64-token forward (4 frames of 16 tokens).
    let cfg_f32 = TransformerConfig {
        d_model: 512,
        n_heads: 8,
        n_kv_heads: 8,
        head_dim: 64,
        n_ff: 2048,
        max_seq_len: 256,
        rope_theta: 10_000.0,
        rope_style: RopeStyle::Normal,
        sliding_window: None,
    };
    let layers_f32 = (0..2)
        .map(|_| make_layer_gelu_ln(&mut rng, &cfg_f32, true, false, true, true))
        .collect();
    let model_f32 = Transformer::new(
        cfg_f32.clone(),
        layers_f32,
        Some(make_layernorm(&mut rng, 512)),
    )
    .unwrap();
    let mut cache_f32 = model_f32.new_kv_cache();
    let mut scratch_f32 = model_f32.new_scratch(64);
    let x64 = rng.vec(64 * 512, 0.05);
    let mut out64 = vec![0.0f32; 64 * 512];
    // Warm up.
    model_f32
        .forward(
            &pool,
            &x64,
            64,
            &mut cache_f32,
            &mut scratch_f32,
            &mut out64,
        )
        .unwrap();
    let iters = 5;
    let t1 = Instant::now();
    for _ in 0..iters {
        cache_f32.reset();
        model_f32
            .forward(
                &pool,
                &x64,
                64,
                &mut cache_f32,
                &mut scratch_f32,
                &mut out64,
            )
            .unwrap();
    }
    let ms_f32 = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    eprintln!("BENCH 2L d=512 ff=2048 F32 64-tok forward (2T): {ms_f32:.2} ms/call");
}
