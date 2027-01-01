use std::f32::consts::PI;

use siren_core::rng::SplitMix64;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::conv::{
    Conv1dParams, ConvTranspose1dParams, FastConvAutoConfig, FastConvScratch, conv_transpose1d_f32,
    conv_transpose1d_f32_opt_fp16, conv1d_f32, conv1d_f32_opt_fp16,
    conv1d_fast_1d_streaming_with_scratch, select_fast_conv1d_mode,
};
use siren_cpu::kernels::{encoder_mha, linear_f32};
use siren_cpu::lstm::{LstmWeights, LstmWeightsF16, bilstm_f16_weights, bilstm_f32};
use siren_cpu::ops::{
    ada_layer_norm_f32, adain_1d_f32_par, adain_snake_1d_f32_par, add_scale_inplace_par,
    gelu_tanh_inplace, interleave_1d, layer_norm_f32, layer_norm_inplace, leaky_relu_inplace,
    snake_1d_inplace_par,
};
use siren_cpu::stft::StftPlan;

use super::weights::{
    AdaInResBlkWeights, AdaInWeights, BertWeights, BiLstmWeights, F0NWeights, KOKORO_DURATION_BINS,
    KOKORO_EMBD_DIM, KOKORO_FFN_DIM, KOKORO_HEAD_DIM, KOKORO_HIDDEN_DIM, KOKORO_HOP,
    KOKORO_MAX_FRAMES, KOKORO_N_FFT, KOKORO_N_HARM, KOKORO_N_HEADS, KOKORO_N_LAYERS,
    KOKORO_SAMPLE_RATE, KOKORO_STYLE_DIM, KOKORO_TOK_EMBD_DIM, KOKORO_UPS_TOTAL, ProsodyWeights,
    TextEncoderWeights, WeightBuf,
};

const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;

pub struct ProsodyOutput {
    pub durations: Vec<i32>,
    pub n_frames: usize,
    pub shared: Vec<f32>,
    pub asr: Vec<f32>,
}

#[inline]
pub fn transpose_2d(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    debug_assert_eq!(src.len(), rows * cols);
    debug_assert_eq!(dst.len(), rows * cols);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = row[c];
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn run_kokoro_conv1d_with_scratch_fp16(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    fast_scratch: &mut FastConvScratch,
    allow_fp16: bool,
    out: &mut [f32],
) {
    if super::family::cpu_fast_conv_enabled() {
        let cfg = FastConvAutoConfig { allow_fp16 };
        if let Some(mode) = select_fast_conv1d_mode(c_in, c_out, t_in, kernel, params, cfg) {
            let _ = conv1d_fast_1d_streaming_with_scratch(
                pool,
                x,
                c_in,
                t_in,
                weight,
                bias,
                c_out,
                kernel,
                params,
                mode,
                fast_scratch,
                out,
            );
            return;
        }
    }
    if allow_fp16 {
        conv1d_f32_opt_fp16(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    } else {
        conv1d_f32(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_kokoro_conv1d_with_scratch(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    fast_scratch: &mut FastConvScratch,
    out: &mut [f32],
) {
    run_kokoro_conv1d_with_scratch_fp16(
        pool,
        x,
        c_in,
        t_in,
        weight,
        bias,
        c_out,
        kernel,
        params,
        fast_scratch,
        super::family::cpu_fast_conv_fp16_enabled(),
        out,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_kokoro_conv1d_direct_dec(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: Conv1dParams,
    out: &mut [f32],
) {
    if super::family::cpu_fast_conv_fp16_enabled() {
        conv1d_f32_opt_fp16(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    } else {
        conv1d_f32(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_kokoro_conv_t1d_dec(
    pool: &CpuPool,
    x: &[f32],
    c_in: usize,
    t_in: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kernel: usize,
    params: ConvTranspose1dParams,
    out: &mut [f32],
) {
    if super::family::cpu_fast_conv_fp16_enabled() {
        conv_transpose1d_f32_opt_fp16(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    } else {
        conv_transpose1d_f32(
            pool, x, c_in, t_in, weight, bias, c_out, kernel, params, out,
        );
    }
}

#[inline]
pub fn apply_adain_1d(
    pool: &CpuPool,
    w: &AdaInWeights,
    x: &[f32],
    style: &[f32],
    channels: usize,
    t_len: usize,
    w_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let need = channels * 2;
    let mut stack_buf = [0.0f32; 1024];
    let mut heap_buf;
    let h: &mut [f32] = if need <= stack_buf.len() {
        &mut stack_buf[..need]
    } else {
        heap_buf = vec![0.0f32; need];
        &mut heap_buf
    };
    linear_f32(
        pool,
        style,
        w.fc.weight.as_f32(w_scratch),
        Some(&w.fc.bias),
        1,
        w.fc.in_dim,
        w.fc.out_dim,
        h,
    );
    adain_1d_f32_par(
        pool,
        x,
        &h[..channels],
        &h[channels..need],
        channels,
        t_len,
        1e-5,
        out,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_adain_snake_1d(
    pool: &CpuPool,
    w: &AdaInWeights,
    x: &[f32],
    style: &[f32],
    alpha: &[f32],
    channels: usize,
    t_len: usize,
    w_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let need = channels * 2;
    let mut stack_buf = [0.0f32; 1024];
    let mut heap_buf;
    let h: &mut [f32] = if need <= stack_buf.len() {
        &mut stack_buf[..need]
    } else {
        heap_buf = vec![0.0f32; need];
        &mut heap_buf
    };
    linear_f32(
        pool,
        style,
        w.fc.weight.as_f32(w_scratch),
        Some(&w.fc.bias),
        1,
        w.fc.in_dim,
        w.fc.out_dim,
        h,
    );
    if super::family::cpu_fused_ops_enabled() {
        adain_snake_1d_f32_par(
            pool,
            x,
            &h[..channels],
            &h[channels..need],
            alpha,
            channels,
            t_len,
            1e-5,
            out,
        );
    } else {
        adain_1d_f32_par(
            pool,
            x,
            &h[..channels],
            &h[channels..need],
            channels,
            t_len,
            1e-5,
            out,
        );
        snake_1d_inplace_par(pool, out, alpha, channels, t_len);
    }
}

pub(crate) fn run_adain_resblk_dec(
    pool: &CpuPool,
    w: &AdaInResBlkWeights,
    x: &[f32],
    t_in: usize,
    style: &[f32],
    fast_scratch: &mut FastConvScratch,
) -> (Vec<f32>, usize) {
    run_adain_resblk_inner(
        pool,
        w,
        x,
        t_in,
        style,
        super::family::cpu_fast_conv_fp16_enabled(),
        fast_scratch,
    )
}

fn run_adain_resblk_inner(
    pool: &CpuPool,
    w: &AdaInResBlkWeights,
    x: &[f32],
    t_in: usize,
    style: &[f32],
    allow_fp16: bool,
    fast_scratch: &mut FastConvScratch,
) -> (Vec<f32>, usize) {
    let c_in = w.conv1.c_in;
    let c_out = w.conv2.c_out;
    let mut w_scratch = Vec::new();
    let mut r = vec![0.0f32; c_in * t_in];
    apply_adain_1d(pool, &w.norm1, x, style, c_in, t_in, &mut w_scratch, &mut r);
    leaky_relu_inplace(&mut r, 0.2);

    let (r_up, t_out) = if let Some(ref pool_w) = w.pool {
        let t_out = t_in * 2;
        let mut up = vec![0.0f32; c_in * t_out];
        conv_transpose1d_f32(
            pool,
            &r,
            c_in,
            t_in,
            pool_w.weight.as_f32(&mut w_scratch),
            Some(&pool_w.bias),
            c_in,
            3,
            ConvTranspose1dParams {
                stride: 2,
                padding: 1,
                output_padding: 1,
                dilation: 1,
                groups: c_in,
            },
            &mut up,
        );
        (up, t_out)
    } else {
        (r, t_in)
    };

    let mut h1 = vec![0.0f32; c_out * t_out];
    run_kokoro_conv1d_with_scratch_fp16(
        pool,
        &r_up,
        c_in,
        t_out,
        w.conv1.weight.as_f32(&mut w_scratch),
        w.conv1.bias.as_deref(),
        c_out,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        fast_scratch,
        allow_fp16,
        &mut h1,
    );

    let mut n2 = vec![0.0f32; c_out * t_out];
    apply_adain_1d(
        pool,
        &w.norm2,
        &h1,
        style,
        c_out,
        t_out,
        &mut w_scratch,
        &mut n2,
    );
    leaky_relu_inplace(&mut n2, 0.2);

    let mut h2 = vec![0.0f32; c_out * t_out];
    run_kokoro_conv1d_with_scratch_fp16(
        pool,
        &n2,
        c_out,
        t_out,
        w.conv2.weight.as_f32(&mut w_scratch),
        w.conv2.bias.as_deref(),
        c_out,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        fast_scratch,
        allow_fp16,
        &mut h2,
    );

    let mut sc_buf = Vec::new();
    let sc_src: &[f32] = if w.pool.is_some() {
        sc_buf.resize(c_in * t_out, 0.0);
        interleave_1d(x, x, c_in, t_in, &mut sc_buf);
        &sc_buf
    } else {
        x
    };

    let mut sc_proj = Vec::new();
    let sc_final: &[f32] = if let Some(ref c1x1) = w.conv1x1 {
        sc_proj.resize(c_out * t_out, 0.0);
        let c1x1_params = Conv1dParams {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        };
        if allow_fp16 {
            conv1d_f32_opt_fp16(
                pool,
                sc_src,
                c_in,
                t_out,
                c1x1.weight.as_f32(&mut w_scratch),
                c1x1.bias.as_deref(),
                c_out,
                1,
                c1x1_params,
                &mut sc_proj,
            );
        } else {
            conv1d_f32(
                pool,
                sc_src,
                c_in,
                t_out,
                c1x1.weight.as_f32(&mut w_scratch),
                c1x1.bias.as_deref(),
                c_out,
                1,
                c1x1_params,
                &mut sc_proj,
            );
        }
        &sc_proj
    } else {
        sc_src
    };
    if super::family::cpu_fused_ops_enabled() {
        add_scale_inplace_par(pool, &mut h2, sc_final, SQRT1_2);
    } else {
        for (y, &s) in h2.iter_mut().zip(sc_final.iter()) {
            *y = (*y + s) * SQRT1_2;
        }
    }

    (h2, t_out)
}

struct BiLstmScratch {
    fwd_ih: Vec<f32>,
    fwd_hh: Vec<f32>,
    bwd_ih: Vec<f32>,
    bwd_hh: Vec<f32>,
}

impl BiLstmScratch {
    fn new() -> Self {
        Self {
            fwd_ih: Vec::new(),
            fwd_hh: Vec::new(),
            bwd_ih: Vec::new(),
            bwd_hh: Vec::new(),
        }
    }
}

fn run_bilstm(
    pool: &CpuPool,
    w: &BiLstmWeights,
    x: &[f32],
    t_steps: usize,
    scratch: &mut BiLstmScratch,
    out: &mut [f32],
) {
    if super::family::cpu_fused_ops_enabled()
        && let (
            WeightBuf::F16(fwd_ih),
            WeightBuf::F16(fwd_hh),
            WeightBuf::F16(bwd_ih),
            WeightBuf::F16(bwd_hh),
        ) = (&w.fwd.w_ih, &w.fwd.w_hh, &w.bwd.w_ih, &w.bwd.w_hh)
    {
        let fwd = LstmWeightsF16 {
            w_ih: fwd_ih,
            w_hh: fwd_hh,
            bias: &w.fwd.bias,
            hidden_size: w.fwd.hidden_size,
            input_size: w.fwd.input_size,
        };
        let bwd = LstmWeightsF16 {
            w_ih: bwd_ih,
            w_hh: bwd_hh,
            bias: &w.bwd.bias,
            hidden_size: w.bwd.hidden_size,
            input_size: w.bwd.input_size,
        };
        bilstm_f16_weights(pool, x, t_steps, &fwd, &bwd, out);
        return;
    }
    let fwd = LstmWeights {
        w_ih: w.fwd.w_ih.as_f32(&mut scratch.fwd_ih),
        w_hh: w.fwd.w_hh.as_f32(&mut scratch.fwd_hh),
        bias: &w.fwd.bias,
        hidden_size: w.fwd.hidden_size,
        input_size: w.fwd.input_size,
    };
    let bwd = LstmWeights {
        w_ih: w.bwd.w_ih.as_f32(&mut scratch.bwd_ih),
        w_hh: w.bwd.w_hh.as_f32(&mut scratch.bwd_hh),
        bias: &w.bwd.bias,
        hidden_size: w.bwd.hidden_size,
        input_size: w.bwd.input_size,
    };
    bilstm_f32(pool, x, t_steps, &fwd, &bwd, out);
}

fn align_rows(src: &[f32], durations: &[i32], cols: usize, n_frames: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_frames * cols);
    for (t, &dur) in durations.iter().enumerate() {
        let row = &src[t * cols..(t + 1) * cols];
        for _ in 0..dur {
            out.extend_from_slice(row);
        }
    }
    out
}

pub fn run_bert(pool: &CpuPool, w: &BertWeights, tokens: &[i32]) -> Vec<f32> {
    let n_tok = tokens.len();
    let eps = w.layer_norm_eps;

    let mut emb = vec![0.0f32; n_tok * KOKORO_TOK_EMBD_DIM];
    for (t, &tok) in tokens.iter().enumerate() {
        let tok_off = (tok as usize) * KOKORO_EMBD_DIM;
        let pos_off = t * KOKORO_TOK_EMBD_DIM;
        let dst = &mut emb[t * KOKORO_TOK_EMBD_DIM..(t + 1) * KOKORO_TOK_EMBD_DIM];
        for d in 0..KOKORO_TOK_EMBD_DIM {
            dst[d] = w.token_embd[tok_off + d] + w.position_embd[pos_off + d];
        }
    }

    layer_norm_inplace(
        &mut emb,
        Some(&w.token_embd_norm.weight),
        Some(&w.token_embd_norm.bias),
        n_tok,
        KOKORO_TOK_EMBD_DIM,
        eps,
    );

    let mut w_scratch = Vec::new();
    let mut hidden = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    linear_f32(
        pool,
        &emb,
        w.token_embd_proj.weight.as_f32(&mut w_scratch),
        Some(&w.token_embd_proj.bias),
        n_tok,
        KOKORO_TOK_EMBD_DIM,
        KOKORO_EMBD_DIM,
        &mut hidden,
    );

    let mut q = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    let mut k = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    let mut v = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    let mut attn = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    let mut proj = vec![0.0f32; n_tok * KOKORO_EMBD_DIM];
    let mut ffn_mid = vec![0.0f32; n_tok * KOKORO_FFN_DIM];

    // ALBERT shares the same 6 projection matrices across all 12 layers. Hoisting
    // their F16->F32 unpack once outside the loop avoids 11x redundant conversions
    // while keeping pure FP32 math (exact durations) and freeing the buffers on exit.
    let hoist = super::family::cpu_fused_ops_enabled();
    let mut w_q_buf = Vec::new();
    let mut w_k_buf = Vec::new();
    let mut w_v_buf = Vec::new();
    let mut w_out_buf = Vec::new();
    let mut w_up_buf = Vec::new();
    let mut w_down_buf = Vec::new();
    let hoisted = if hoist {
        Some((
            w.attn_q.weight.as_f32(&mut w_q_buf),
            w.attn_k.weight.as_f32(&mut w_k_buf),
            w.attn_v.weight.as_f32(&mut w_v_buf),
            w.attn_output.weight.as_f32(&mut w_out_buf),
            w.ffn_up.weight.as_f32(&mut w_up_buf),
            w.ffn_down.weight.as_f32(&mut w_down_buf),
        ))
    } else {
        None
    };

    for _ in 0..KOKORO_N_LAYERS {
        let w_q = if let Some((s, _, _, _, _, _)) = hoisted {
            s
        } else {
            w.attn_q.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &hidden,
            w_q,
            Some(&w.attn_q.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            KOKORO_EMBD_DIM,
            &mut q,
        );
        let w_k = if let Some((_, s, _, _, _, _)) = hoisted {
            s
        } else {
            w.attn_k.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &hidden,
            w_k,
            Some(&w.attn_k.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            KOKORO_EMBD_DIM,
            &mut k,
        );
        let w_v = if let Some((_, _, s, _, _, _)) = hoisted {
            s
        } else {
            w.attn_v.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &hidden,
            w_v,
            Some(&w.attn_v.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            KOKORO_EMBD_DIM,
            &mut v,
        );

        encoder_mha(
            pool,
            &q,
            &k,
            &v,
            n_tok,
            n_tok,
            KOKORO_N_HEADS,
            KOKORO_HEAD_DIM,
            &mut attn,
        );

        let w_out = if let Some((_, _, _, s, _, _)) = hoisted {
            s
        } else {
            w.attn_output.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &attn,
            w_out,
            Some(&w.attn_output.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            KOKORO_EMBD_DIM,
            &mut proj,
        );

        for (h, &p) in hidden.iter_mut().zip(proj.iter()) {
            *h += p;
        }
        layer_norm_inplace(
            &mut hidden,
            Some(&w.attn_output_norm.weight),
            Some(&w.attn_output_norm.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            eps,
        );

        let w_up = if let Some((_, _, _, _, s, _)) = hoisted {
            s
        } else {
            w.ffn_up.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &hidden,
            w_up,
            Some(&w.ffn_up.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            KOKORO_FFN_DIM,
            &mut ffn_mid,
        );
        gelu_tanh_inplace(&mut ffn_mid);
        let w_down = if let Some((_, _, _, _, _, s)) = hoisted {
            s
        } else {
            w.ffn_down.weight.as_f32(&mut w_scratch)
        };
        linear_f32(
            pool,
            &ffn_mid,
            w_down,
            Some(&w.ffn_down.bias),
            n_tok,
            KOKORO_FFN_DIM,
            KOKORO_EMBD_DIM,
            &mut proj,
        );

        for (h, &p) in hidden.iter_mut().zip(proj.iter()) {
            *h += p;
        }
        layer_norm_inplace(
            &mut hidden,
            Some(&w.layer_output_norm.weight),
            Some(&w.layer_output_norm.bias),
            n_tok,
            KOKORO_EMBD_DIM,
            eps,
        );
    }

    hidden
}

pub fn run_text_cnn(pool: &CpuPool, w: &TextEncoderWeights, tokens: &[i32]) -> Vec<f32> {
    let n_tok = tokens.len();
    let mut x_tc = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    for (t, &tok) in tokens.iter().enumerate() {
        let src_off = (tok as usize) * KOKORO_HIDDEN_DIM;
        let dst_off = t * KOKORO_HIDDEN_DIM;
        x_tc[dst_off..dst_off + KOKORO_HIDDEN_DIM]
            .copy_from_slice(&w.embedding[src_off..src_off + KOKORO_HIDDEN_DIM]);
    }

    let mut x_ct = vec![0.0f32; KOKORO_HIDDEN_DIM * n_tok];
    let mut y_ct = vec![0.0f32; KOKORO_HIDDEN_DIM * n_tok];
    let mut norm_tc = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    let mut w_scratch = Vec::new();

    for layer in &w.cnn {
        transpose_2d(&x_tc, n_tok, KOKORO_HIDDEN_DIM, &mut x_ct);
        conv1d_f32(
            pool,
            &x_ct,
            KOKORO_HIDDEN_DIM,
            n_tok,
            layer.conv.weight.as_f32(&mut w_scratch),
            layer.conv.bias.as_deref(),
            KOKORO_HIDDEN_DIM,
            5,
            Conv1dParams {
                stride: 1,
                padding: 2,
                dilation: 1,
                groups: 1,
            },
            &mut y_ct,
        );
        transpose_2d(&y_ct, KOKORO_HIDDEN_DIM, n_tok, &mut x_tc);
        layer_norm_f32(
            &x_tc,
            Some(&layer.norm.weight),
            Some(&layer.norm.bias),
            n_tok,
            KOKORO_HIDDEN_DIM,
            1e-5,
            &mut norm_tc,
        );
        leaky_relu_inplace(&mut norm_tc, 0.2);
        std::mem::swap(&mut x_tc, &mut norm_tc);
    }

    x_tc
}

#[allow(clippy::too_many_arguments)]
pub fn run_prosody(
    pool: &CpuPool,
    prosody: &ProsodyWeights,
    text: &TextEncoderWeights,
    bert: &[f32],
    text_cnn: &[f32],
    n_tok: usize,
    style_pred: &[f32],
    speed: f32,
) -> SirenResult<ProsodyOutput> {
    Ok(run_prosody_inner(
        pool, prosody, text, bert, text_cnn, n_tok, style_pred, speed, None,
    )?
    .0)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_prosody_with_forced_durations(
    pool: &CpuPool,
    prosody: &ProsodyWeights,
    text: &TextEncoderWeights,
    bert: &[f32],
    text_cnn: &[f32],
    n_tok: usize,
    style_pred: &[f32],
    speed: f32,
    forced_durations: Option<&[i32]>,
) -> SirenResult<(ProsodyOutput, Vec<f32>)> {
    run_prosody_inner(
        pool,
        prosody,
        text,
        bert,
        text_cnn,
        n_tok,
        style_pred,
        speed,
        forced_durations,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_prosody_inner(
    pool: &CpuPool,
    prosody: &ProsodyWeights,
    text: &TextEncoderWeights,
    bert: &[f32],
    text_cnn: &[f32],
    n_tok: usize,
    style_pred: &[f32],
    speed: f32,
    forced_durations: Option<&[i32]>,
) -> SirenResult<(ProsodyOutput, Vec<f32>)> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err(SirenError::invalid_use(format!(
            "kokoro: invalid speed {speed} (must be finite and > 0)"
        )));
    }

    let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
    let mut w_scratch = Vec::new();
    let mut lstm_scratch = BiLstmScratch::new();
    let mut bert_proj = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    linear_f32(
        pool,
        bert,
        prosody.bert_enc.weight.as_f32(&mut w_scratch),
        Some(&prosody.bert_enc.bias),
        n_tok,
        KOKORO_EMBD_DIM,
        KOKORO_HIDDEN_DIM,
        &mut bert_proj,
    );

    let mut x = vec![0.0f32; n_tok * n_cat];
    for t in 0..n_tok {
        let row = &mut x[t * n_cat..(t + 1) * n_cat];
        row[..KOKORO_HIDDEN_DIM]
            .copy_from_slice(&bert_proj[t * KOKORO_HIDDEN_DIM..(t + 1) * KOKORO_HIDDEN_DIM]);
        row[KOKORO_HIDDEN_DIM..n_cat].copy_from_slice(style_pred);
    }

    let mut y = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    let mut normed = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    let mut gb = vec![0.0f32; KOKORO_HIDDEN_DIM * 2];

    for il in 0..3 {
        run_bilstm(
            pool,
            &prosody.dur_lstms[il],
            &x,
            n_tok,
            &mut lstm_scratch,
            &mut y,
        );
        let fc = &prosody.dur_norms[il].fc;
        linear_f32(
            pool,
            style_pred,
            fc.weight.as_f32(&mut w_scratch),
            Some(&fc.bias),
            1,
            KOKORO_STYLE_DIM,
            KOKORO_HIDDEN_DIM * 2,
            &mut gb,
        );
        ada_layer_norm_f32(
            &y,
            &gb[..KOKORO_HIDDEN_DIM],
            &gb[KOKORO_HIDDEN_DIM..KOKORO_HIDDEN_DIM * 2],
            n_tok,
            KOKORO_HIDDEN_DIM,
            1e-5,
            &mut normed,
        );
        for t in 0..n_tok {
            x[t * n_cat..t * n_cat + KOKORO_HIDDEN_DIM]
                .copy_from_slice(&normed[t * KOKORO_HIDDEN_DIM..(t + 1) * KOKORO_HIDDEN_DIM]);
        }
    }

    run_bilstm(
        pool,
        &prosody.pred_lstm,
        &x,
        n_tok,
        &mut lstm_scratch,
        &mut y,
    );

    let mut logits = vec![0.0f32; n_tok * KOKORO_DURATION_BINS];
    linear_f32(
        pool,
        &y,
        prosody.duration_proj.weight.as_f32(&mut w_scratch),
        Some(&prosody.duration_proj.bias),
        n_tok,
        KOKORO_HIDDEN_DIM,
        KOKORO_DURATION_BINS,
        &mut logits,
    );

    let mut durations = Vec::with_capacity(n_tok);
    let mut unrounded = Vec::with_capacity(n_tok);
    let mut n_frames = 0usize;
    for t in 0..n_tok {
        let row = &logits[t * KOKORO_DURATION_BINS..(t + 1) * KOKORO_DURATION_BINS];
        let mut sum = 0.0f32;
        for &l in row {
            sum += sigmoid_f32(l);
        }
        let u = sum / speed;
        unrounded.push(u);
        let d = if let Some(fd) = forced_durations {
            fd[t]
        } else {
            u.round_ties_even().max(1.0) as i32
        };
        durations.push(d);
        n_frames += d as usize;
    }

    if n_frames > KOKORO_MAX_FRAMES {
        return Err(SirenError::invalid_use(format!(
            "kokoro: utterance has {n_frames} frames, max is {KOKORO_MAX_FRAMES}"
        )));
    }

    let x_aligned = align_rows(&x, &durations, n_cat, n_frames);
    let mut shared = vec![0.0f32; n_frames * KOKORO_HIDDEN_DIM];
    run_bilstm(
        pool,
        &prosody.shared_lstm,
        &x_aligned,
        n_frames,
        &mut lstm_scratch,
        &mut shared,
    );

    let mut text_lstm_out = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
    run_bilstm(
        pool,
        &text.lstm,
        text_cnn,
        n_tok,
        &mut lstm_scratch,
        &mut text_lstm_out,
    );
    let asr = align_rows(&text_lstm_out, &durations, KOKORO_HIDDEN_DIM, n_frames);

    Ok((
        ProsodyOutput {
            durations,
            n_frames,
            shared,
            asr,
        },
        unrounded,
    ))
}

pub fn run_f0n(
    pool: &CpuPool,
    w: &F0NWeights,
    shared: &[f32],
    n_frames: usize,
    style_pred: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let mut x_ct = vec![0.0f32; KOKORO_HIDDEN_DIM * n_frames];
    transpose_2d(shared, n_frames, KOKORO_HIDDEN_DIM, &mut x_ct);

    let mut fast_scratch = FastConvScratch::new();
    let mut run_curve = |blocks: &[AdaInResBlkWeights; 3], proj: &super::weights::Conv1dWeights| {
        let (h0, t0) = run_adain_resblk_inner(
            pool,
            &blocks[0],
            &x_ct,
            n_frames,
            style_pred,
            false,
            &mut fast_scratch,
        );
        let (h1, t1) = run_adain_resblk_inner(
            pool,
            &blocks[1],
            &h0,
            t0,
            style_pred,
            false,
            &mut fast_scratch,
        );
        let (h2, t2) = run_adain_resblk_inner(
            pool,
            &blocks[2],
            &h1,
            t1,
            style_pred,
            false,
            &mut fast_scratch,
        );
        let mut out = vec![0.0f32; t2];
        let mut w_scratch = Vec::new();
        conv1d_f32(
            pool,
            &h2,
            256,
            t2,
            proj.weight.as_f32(&mut w_scratch),
            proj.bias.as_deref(),
            1,
            1,
            Conv1dParams {
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: 1,
            },
            &mut out,
        );
        out
    };

    let f0 = run_curve(&w.f0_blocks, &w.f0_proj);
    let n = run_curve(&w.n_blocks, &w.n_proj);
    (f0, n)
}

/// Deterministic Xoshiro256** PRNG seeded via SplitMix64 with Box-Muller N(0, 1) output.
struct GaussianRng {
    state: [u64; 4],
    spare: Option<f32>,
}

impl GaussianRng {
    fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            state: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
            spare: None,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.state[1].wrapping_mul(5))
            .rotate_left(7)
            .wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    #[inline]
    fn next_unit_open(&mut self) -> f32 {
        // Uniform in (0, 1] using top 24 bits.
        let v = (self.next_u64() >> 40) as u32;
        (v as f32 + 0.5) * (1.0 / (1u32 << 24) as f32)
    }

    #[inline]
    fn next_normal(&mut self) -> f32 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_unit_open().max(f32::MIN_POSITIVE);
        let u2 = self.next_unit_open();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        let (s, c) = theta.sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

/// Computes the unwrapped cumulative harmonic phase `[n_f0 * 9]` in radians,
/// matching [`run_har_source`] exactly (pure FP32).
pub fn compute_har_phase(f0: &[f32]) -> Vec<f32> {
    let sr = KOKORO_SAMPLE_RATE as f32;
    let ups = KOKORO_UPS_TOTAL as f32;
    let mut phase = vec![0.0f32; f0.len() * KOKORO_N_HARM];
    for h in 0..KOKORO_N_HARM {
        let mut cum = 0.0f32;
        let harm = (h + 1) as f32;
        for (i, &f) in f0.iter().enumerate() {
            let mut rad = f * harm / sr;
            rad -= rad.floor();
            cum += rad;
            phase[i * KOKORO_N_HARM + h] = cum * 2.0 * PI * ups;
        }
    }
    phase
}

pub fn run_har_source(
    pool: &CpuPool,
    stft_plan: &StftPlan,
    lin_w: &[f32],
    lin_b: f32,
    f0: &[f32],
    external_noise: Option<&[f32]>,
    seed: u64,
) -> SirenResult<(Vec<f32>, Vec<f32>, usize)> {
    let n_f0 = f0.len();
    let n_wav = n_f0 * KOKORO_UPS_TOTAL;
    let needed_noise = n_wav * KOKORO_N_HARM;
    if let Some(noise) = external_noise
        && noise.len() != needed_noise
    {
        return Err(SirenError::invalid_use(format!(
            "kokoro: external noise length {} != expected {needed_noise}",
            noise.len()
        )));
    }

    let ups = KOKORO_UPS_TOTAL as f32;
    let phase = compute_har_phase(f0);

    let mut rng = GaussianRng::new(seed);
    let mut src = vec![0.0f32; n_wav];
    for t in 0..n_wav {
        let pos = ((t as f32 + 0.5) / ups - 0.5).max(0.0);
        let i0 = (pos as usize).min(n_f0 - 1);
        let i1 = (i0 + 1).min(n_f0 - 1);
        let frac = pos - i0 as f32;
        let uv = if f0[t / KOKORO_UPS_TOTAL] > 10.0 {
            1.0f32
        } else {
            0.0f32
        };
        let namp = uv * 0.003 + (1.0 - uv) * 0.1 / 3.0;
        let mut merged = lin_b;
        let base_p0 = i0 * KOKORO_N_HARM;
        let base_p1 = i1 * KOKORO_N_HARM;
        for h in 0..KOKORO_N_HARM {
            let ph = (1.0 - frac) * phase[base_p0 + h] + frac * phase[base_p1 + h];
            let noise_val = match external_noise {
                Some(n) => n[t * KOKORO_N_HARM + h],
                None => rng.next_normal(),
            };
            merged += lin_w[h] * (0.1 * ph.sin() * uv + namp * noise_val);
        }
        src[t] = merged.tanh();
    }

    debug_assert_eq!(stft_plan.n_fft(), KOKORO_N_FFT);
    debug_assert_eq!(stft_plan.hop_length(), KOKORO_HOP);
    let har = stft_plan.stft_mag_phase_par(pool, &src);
    let n_har = n_wav / KOKORO_HOP + 1;
    Ok((src, har, n_har))
}
