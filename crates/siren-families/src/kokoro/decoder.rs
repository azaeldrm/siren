use std::sync::Arc;

use siren_cpu::CpuPool;
use siren_cpu::conv::{
    Conv1dParams, ConvTranspose1dParams, FastConvScratch, conv_transpose1d_f32, conv1d_f32,
};
use siren_cpu::ops::{
    add_inplace_par, add_scale_inplace_par, interleave_1d, leaky_relu_inplace,
    leaky_relu_inplace_par, reflect_pad_1d, scale_inplace_par,
};
use siren_cpu::stft::StftPlan;

use super::stages::{
    apply_adain_1d, apply_adain_snake_1d, run_adain_resblk_dec, run_kokoro_conv_t1d_dec,
    run_kokoro_conv1d_direct_dec, run_kokoro_conv1d_with_scratch, transpose_2d,
};

#[inline]
fn add_slice_inplace(pool: &CpuPool, dst: &mut [f32], src: &[f32]) {
    if super::family::cpu_fused_ops_enabled() {
        add_inplace_par(pool, dst, src);
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }
}

#[inline]
fn scale_slice_inplace(pool: &CpuPool, dst: &mut [f32], scale: f32) {
    if super::family::cpu_fused_ops_enabled() {
        scale_inplace_par(pool, dst, scale);
    } else {
        for d in dst.iter_mut() {
            *d *= scale;
        }
    }
}

#[inline]
fn leaky_relu_slice_inplace(pool: &CpuPool, x: &mut [f32], alpha: f32) {
    if super::family::cpu_fused_ops_enabled() {
        leaky_relu_inplace_par(pool, x, alpha);
    } else {
        leaky_relu_inplace(x, alpha);
    }
}
use super::weights::{
    AdaInResBlkWeights, DecoderWeights, GEN_RESBLOCK_DILATIONS, GenResBlockWeights,
    GeneratorWeights, KOKORO_HIDDEN_DIM, KOKORO_STFT_CHANNELS, KokoroWeights,
};

struct GenResScratch {
    x: Vec<f32>,
    xt: Vec<f32>,
    h: Vec<f32>,
    w: Vec<f32>,
    fast_conv: FastConvScratch,
}

impl GenResScratch {
    fn new() -> Self {
        Self {
            x: Vec::new(),
            xt: Vec::new(),
            h: Vec::new(),
            w: Vec::new(),
            fast_conv: FastConvScratch::new(),
        }
    }

    fn ensure(&mut self, len: usize) {
        if self.x.capacity() < len {
            self.x = vec![0.0; len];
        } else if self.x.len() != len {
            self.x.resize(len, 0.0);
        }
        self.ensure_work(len);
    }

    fn ensure_work(&mut self, len: usize) {
        if self.xt.capacity() < len {
            self.xt = vec![0.0; len];
        } else if self.xt.len() != len {
            self.xt.resize(len, 0.0);
        }
        if self.h.capacity() < len {
            self.h = vec![0.0; len];
        } else if self.h.len() != len {
            self.h.resize(len, 0.0);
        }
    }
}

/// Captured real activation + weight snapshot for one decoder conv1d layer.
pub(crate) struct CapturedConv1d {
    pub layer: String,
    pub c_in: usize,
    pub c_out: usize,
    pub t: usize,
    pub kernel: usize,
    pub padding: usize,
    pub dilation: usize,
    pub x: Vec<f32>,
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

pub(crate) struct ConvCaptureState {
    pub current_rb: Option<usize>,
    pub items: Vec<CapturedConv1d>,
}

impl ConvCaptureState {
    pub(crate) fn new() -> Self {
        Self {
            current_rb: None,
            items: Vec::new(),
        }
    }

    fn want_layer(rb: usize, j: usize) -> Option<&'static str> {
        match (rb, j) {
            (0, 0) => Some("rb0_c256_k3_d1"),
            (1, 0) => Some("rb1_c256_k7_d1"),
            (1, 2) => Some("rb1_c256_k7_d5"),
            (2, 2) => Some("rb2_c256_k11_d5"),
            (3, 0) => Some("rb3_c128_k3_d1"),
            (5, 0) => Some("rb5_c128_k11_d1"),
            (5, 2) => Some("rb5_c128_k11_d5"),
            _ => None,
        }
    }
}

/// Runs an `AdaInResBlk` matching `stages::run_adain_resblk` while capturing `conv2`.
fn run_adain_resblk_with_conv2_capture(
    pool: &CpuPool,
    w: &AdaInResBlkWeights,
    x: &[f32],
    t_in: usize,
    style: &[f32],
    layer_name: &str,
    capture: &mut ConvCaptureState,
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
    conv1d_f32(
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

    let w2_f32 = w.conv2.weight.as_f32(&mut w_scratch);
    capture.items.push(CapturedConv1d {
        layer: layer_name.to_string(),
        c_in: w.conv2.c_in,
        c_out: w.conv2.c_out,
        t: t_out,
        kernel: 3,
        padding: 1,
        dilation: 1,
        x: n2.clone(),
        weight: w2_f32.to_vec(),
        bias: w.conv2.bias.clone(),
    });

    let mut h2 = vec![0.0f32; c_out * t_out];
    conv1d_f32(
        pool,
        &n2,
        w.conv2.c_in,
        t_out,
        w2_f32,
        w.conv2.bias.as_deref(),
        c_out,
        3,
        Conv1dParams {
            stride: 1,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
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

    if let Some(ref c1x1) = w.conv1x1 {
        let mut sc = vec![0.0f32; c_out * t_out];
        conv1d_f32(
            pool,
            sc_src,
            c_in,
            t_out,
            c1x1.weight.as_f32(&mut w_scratch),
            c1x1.bias.as_deref(),
            c_out,
            1,
            Conv1dParams {
                stride: 1,
                padding: 0,
                dilation: 1,
                groups: 1,
            },
            &mut sc,
        );
        for (y, &s) in h2.iter_mut().zip(sc.iter()) {
            *y = (*y + s) * std::f32::consts::FRAC_1_SQRT_2;
        }
    } else {
        for (y, &s) in h2.iter_mut().zip(sc_src.iter()) {
            *y = (*y + s) * std::f32::consts::FRAC_1_SQRT_2;
        }
    }

    (h2, t_out)
}

fn run_gen_resblock_half(
    pool: &CpuPool,
    w: &GenResBlockWeights,
    j: usize,
    half: usize,
    t_len: usize,
    style: &[f32],
    scratch: &mut GenResScratch,
) {
    run_gen_resblock_half_inner(pool, w, j, half, t_len, style, scratch, None);
}

#[allow(clippy::too_many_arguments)]
fn run_gen_resblock_half_inner(
    pool: &CpuPool,
    w: &GenResBlockWeights,
    j: usize,
    half: usize,
    t_len: usize,
    style: &[f32],
    scratch: &mut GenResScratch,
    capture: Option<&mut ConvCaptureState>,
) {
    let c = w.c;
    let k = w.kernel;
    let dil = GEN_RESBLOCK_DILATIONS[j];
    let pad1 = (k * dil - dil) / 2;
    let pad2 = (k - 1) / 2;

    if half == 0 {
        apply_adain_snake_1d(
            pool,
            &w.adain1[j],
            &scratch.x,
            style,
            &w.alpha1[j],
            c,
            t_len,
            &mut scratch.w,
            &mut scratch.xt,
        );
        let w_f32 = w.convs1[j].weight.as_f32(&mut scratch.w);
        let is_capture = capture.is_some();
        if let Some(cap) = capture
            && let Some(rb) = cap.current_rb
            && let Some(name) = ConvCaptureState::want_layer(rb, j)
        {
            cap.items.push(CapturedConv1d {
                layer: name.to_string(),
                c_in: c,
                c_out: c,
                t: t_len,
                kernel: k,
                padding: pad1,
                dilation: dil,
                x: scratch.xt.clone(),
                weight: w_f32.to_vec(),
                bias: w.convs1[j].bias.clone(),
            });
        }
        let params1 = Conv1dParams {
            stride: 1,
            padding: pad1,
            dilation: dil,
            groups: 1,
        };
        if is_capture {
            conv1d_f32(
                pool,
                &scratch.xt,
                c,
                t_len,
                w_f32,
                w.convs1[j].bias.as_deref(),
                c,
                k,
                params1,
                &mut scratch.h,
            );
        } else {
            run_kokoro_conv1d_with_scratch(
                pool,
                &scratch.xt,
                c,
                t_len,
                w_f32,
                w.convs1[j].bias.as_deref(),
                c,
                k,
                params1,
                &mut scratch.fast_conv,
                &mut scratch.h,
            );
        }
    } else {
        debug_assert_eq!(half, 1);
        apply_adain_snake_1d(
            pool,
            &w.adain2[j],
            &scratch.h,
            style,
            &w.alpha2[j],
            c,
            t_len,
            &mut scratch.w,
            &mut scratch.xt,
        );
        run_kokoro_conv1d_with_scratch(
            pool,
            &scratch.xt,
            c,
            t_len,
            w.convs2[j].weight.as_f32(&mut scratch.w),
            w.convs2[j].bias.as_deref(),
            c,
            k,
            Conv1dParams {
                stride: 1,
                padding: pad2,
                dilation: 1,
                groups: 1,
            },
            &mut scratch.fast_conv,
            &mut scratch.h,
        );

        add_slice_inplace(pool, &mut scratch.x, &scratch.h);
    }
}

fn concat_channels(slices: &[(&[f32], usize)], t_len: usize) -> Vec<f32> {
    let total_c: usize = slices.iter().map(|(_, c)| *c).sum();
    let mut out = Vec::with_capacity(total_c * t_len);
    for &(data, c) in slices {
        debug_assert_eq!(data.len(), c * t_len);
        out.extend_from_slice(data);
    }
    out
}

/// Intermediate decoder outputs captured at each major block boundary,
/// stored in `[T, C]` layout to match the NPU decoder layout directly.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecoderCheckpoints {
    pub encode: Vec<f32>,
    pub decode: [Vec<f32>; 4],
    pub ups_0: Vec<f32>,
    pub res_0_2: Vec<f32>,
    pub ups_1: Vec<f32>,
    pub res_3_5: Vec<f32>,
    pub spec: Vec<f32>,
}

fn ct_to_tc_vec(src_ct: &[f32], c: usize, t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; c * t];
    transpose_2d(src_ct, c, t, &mut out);
    out
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_prep_and_encode(
    pool: &CpuPool,
    w: &DecoderWeights,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
    scratch: &mut GenResScratch,
    mut checkpoints: Option<&mut DecoderCheckpoints>,
    mut conv_capture: Option<&mut ConvCaptureState>,
) -> (Vec<f32>, usize, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut asr_ct = vec![0.0f32; KOKORO_HIDDEN_DIM * n_frames];
    transpose_2d(asr, n_frames, KOKORO_HIDDEN_DIM, &mut asr_ct);

    let mut har_ct = vec![0.0f32; KOKORO_STFT_CHANNELS * n_har];
    transpose_2d(har, n_har, KOKORO_STFT_CHANNELS, &mut har_ct);

    let mut f0_down = vec![0.0f32; n_frames];
    conv1d_f32(
        pool,
        f0,
        1,
        2 * n_frames,
        w.f0_conv.weight.as_f32(&mut scratch.w),
        w.f0_conv.bias.as_deref(),
        1,
        3,
        Conv1dParams {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        &mut f0_down,
    );

    let mut n_down = vec![0.0f32; n_frames];
    conv1d_f32(
        pool,
        n,
        1,
        2 * n_frames,
        w.n_conv.weight.as_f32(&mut scratch.w),
        w.n_conv.bias.as_deref(),
        1,
        3,
        Conv1dParams {
            stride: 2,
            padding: 1,
            dilation: 1,
            groups: 1,
        },
        &mut n_down,
    );

    let enc_in = concat_channels(
        &[(&asr_ct, KOKORO_HIDDEN_DIM), (&f0_down, 1), (&n_down, 1)],
        n_frames,
    );
    let (mut x, mut t_len) = run_adain_resblk_dec(
        pool,
        &w.encode,
        &enc_in,
        n_frames,
        style_dec,
        &mut scratch.fast_conv,
    );
    if let Some(cp) = checkpoints.as_deref_mut() {
        cp.encode = ct_to_tc_vec(&x, w.encode.conv2.c_out, t_len);
    }

    let mut asr_res = vec![0.0f32; 64 * n_frames];
    run_kokoro_conv1d_direct_dec(
        pool,
        &asr_ct,
        KOKORO_HIDDEN_DIM,
        n_frames,
        w.asr_res.weight.as_f32(&mut scratch.w),
        w.asr_res.bias.as_deref(),
        64,
        1,
        Conv1dParams {
            stride: 1,
            padding: 0,
            dilation: 1,
            groups: 1,
        },
        &mut asr_res,
    );

    for (k, blk) in w.decode[..2].iter().enumerate() {
        let dec_in = concat_channels(
            &[
                (&x, blk.conv1.c_in - 66),
                (&asr_res, 64),
                (&f0_down, 1),
                (&n_down, 1),
            ],
            t_len,
        );
        let (next_x, next_t) = if k == 0
            && let Some(cap) = conv_capture.as_deref_mut()
        {
            run_adain_resblk_with_conv2_capture(
                pool,
                blk,
                &dec_in,
                t_len,
                style_dec,
                "dec0_c1024_k3_d1",
                cap,
            )
        } else {
            run_adain_resblk_dec(pool, blk, &dec_in, t_len, style_dec, &mut scratch.fast_conv)
        };
        x = next_x;
        t_len = next_t;
        if let Some(cp) = checkpoints.as_deref_mut() {
            cp.decode[k] = ct_to_tc_vec(&x, blk.conv2.c_out, t_len);
        }
    }

    (x, t_len, asr_res, f0_down, n_down, har_ct)
}

#[allow(clippy::too_many_arguments)]
fn run_decode_tail(
    pool: &CpuPool,
    w: &DecoderWeights,
    mut x: Vec<f32>,
    mut t_len: usize,
    asr_res: &[f32],
    f0_down: &[f32],
    n_down: &[f32],
    style_dec: &[f32],
    scratch: &mut GenResScratch,
    mut checkpoints: Option<&mut DecoderCheckpoints>,
) -> (Vec<f32>, usize) {
    for (idx, blk) in w.decode[2..].iter().enumerate() {
        let dec_in = concat_channels(
            &[
                (&x, blk.conv1.c_in - 66),
                (asr_res, 64),
                (f0_down, 1),
                (n_down, 1),
            ],
            t_len,
        );
        let (next_x, next_t) =
            run_adain_resblk_dec(pool, blk, &dec_in, t_len, style_dec, &mut scratch.fast_conv);
        x = next_x;
        t_len = next_t;
        if let Some(cp) = checkpoints.as_deref_mut() {
            cp.decode[2 + idx] = ct_to_tc_vec(&x, blk.conv2.c_out, t_len);
        }
    }
    (x, t_len)
}

fn run_stage_noise_conv(
    pool: &CpuPool,
    g: &GeneratorWeights,
    stage: usize,
    x: &mut [f32],
    har_ct: &[f32],
    n_har: usize,
    scratch: &mut GenResScratch,
) -> usize {
    leaky_relu_slice_inplace(pool, x, 0.1);

    let nc = &g.noise_convs[stage];
    debug_assert_eq!(nc.c_out, g.noise_res[stage].c);
    let src_k = nc.kernel;
    let src_s = if src_k > 1 { src_k / 2 } else { 1 };
    let src_p = if src_k > 1 { src_s.div_ceil(2) } else { 0 };
    let src_t = (n_har + 2 * src_p - src_k) / src_s + 1;
    scratch.ensure(nc.c_out * src_t);
    run_kokoro_conv1d_direct_dec(
        pool,
        har_ct,
        nc.c_in,
        n_har,
        nc.weight.as_f32(&mut scratch.w),
        nc.bias.as_deref(),
        nc.c_out,
        src_k,
        Conv1dParams {
            stride: src_s,
            padding: src_p,
            dilation: 1,
            groups: 1,
        },
        &mut scratch.x,
    );
    src_t
}

fn run_stage_ups(
    pool: &CpuPool,
    g: &GeneratorWeights,
    stage: usize,
    x: &[f32],
    t_len: usize,
    src_t: usize,
    scratch: &mut GenResScratch,
) -> (Vec<f32>, usize) {
    let up = &g.ups[stage];
    let stride = up.kernel / 2;
    let pad = stride / 2;
    let up_t = (t_len - 1) * stride + up.kernel - 2 * pad;
    let mut x_up = vec![0.0f32; up.c_out * up_t];
    run_kokoro_conv_t1d_dec(
        pool,
        x,
        up.c_in,
        t_len,
        up.weight.as_f32(&mut scratch.w),
        Some(&up.bias),
        up.c_out,
        up.kernel,
        ConvTranspose1dParams {
            stride,
            padding: pad,
            output_padding: 0,
            dilation: 1,
            groups: 1,
        },
        &mut x_up,
    );

    let (mut x_stage, stage_t) = if stage == 1 {
        let mut padded = vec![0.0f32; up.c_out * (up_t + 1)];
        reflect_pad_1d(&x_up, up.c_out, up_t, 1, 0, &mut padded);
        drop(x_up);
        (padded, up_t + 1)
    } else {
        (x_up, up_t)
    };

    debug_assert_eq!(stage_t, src_t);
    add_slice_inplace(pool, &mut x_stage, &scratch.x);

    (x_stage, stage_t)
}

fn run_post(
    pool: &CpuPool,
    g: &GeneratorWeights,
    mut x: Vec<f32>,
    t_len: usize,
    scratch: &mut GenResScratch,
) -> Vec<f32> {
    leaky_relu_slice_inplace(pool, &mut x, 0.01);
    let mut spec_ct = vec![0.0f32; KOKORO_STFT_CHANNELS * t_len];
    run_kokoro_conv1d_direct_dec(
        pool,
        &x,
        g.conv_post.c_in,
        t_len,
        g.conv_post.weight.as_f32(&mut scratch.w),
        g.conv_post.bias.as_deref(),
        KOKORO_STFT_CHANNELS,
        7,
        Conv1dParams {
            stride: 1,
            padding: 3,
            dilation: 1,
            groups: 1,
        },
        &mut spec_ct,
    );

    let mut spec = vec![0.0f32; t_len * KOKORO_STFT_CHANNELS];
    transpose_2d(&spec_ct, KOKORO_STFT_CHANNELS, t_len, &mut spec);
    spec
}

/// Result of advancing a [`CpuDecodeSession`] by one bounded step.
pub enum DecodeStep {
    More,
    Done(Vec<f32>),
}

enum DecodePhase {
    PrepAndEncode {
        asr: Vec<f32>,
        f0: Vec<f32>,
        n: Vec<f32>,
        har: Vec<f32>,
    },
    DecodeTail {
        x: Vec<f32>,
        t_len: usize,
        asr_res: Vec<f32>,
        f0_down: Vec<f32>,
        n_down: Vec<f32>,
        har_ct: Vec<f32>,
    },
    Stage0NoiseConv {
        x: Vec<f32>,
        t_len: usize,
        har_ct: Vec<f32>,
    },
    Stage0NoiseRes {
        x: Vec<f32>,
        t_len: usize,
        har_ct: Vec<f32>,
        src_t: usize,
        j: usize,
    },
    Stage0Ups {
        x: Vec<f32>,
        t_len: usize,
        har_ct: Vec<f32>,
        src_t: usize,
    },
    Stage0Resblock {
        x_stage: Vec<f32>,
        acc: Vec<f32>,
        stage_t: usize,
        har_ct: Vec<f32>,
        rb: usize,
        j: usize,
    },
    Stage1NoiseConv {
        x: Vec<f32>,
        t_len: usize,
        har_ct: Vec<f32>,
    },
    Stage1NoiseResHalf {
        x: Vec<f32>,
        t_len: usize,
        src_t: usize,
        j: usize,
        half: usize,
    },
    Stage1Ups {
        x: Vec<f32>,
        t_len: usize,
        src_t: usize,
    },
    Stage1ResblockHalf {
        x_stage: Vec<f32>,
        acc: Vec<f32>,
        stage_t: usize,
        rb: usize,
        j: usize,
        half: usize,
    },
    Post {
        x: Vec<f32>,
        t_len: usize,
    },
    Finished,
}

/// Incremental CPU decoder running the exact same math and operation order as
/// [`run_decoder_to_spec`] across bounded steps.
pub struct CpuDecodeSession {
    pool: Arc<CpuPool>,
    weights: Arc<KokoroWeights>,
    n_frames: usize,
    n_har: usize,
    style_dec: Vec<f32>,
    scratch: GenResScratch,
    phase: DecodePhase,
}

impl CpuDecodeSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pool: Arc<CpuPool>,
        weights: Arc<KokoroWeights>,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> Self {
        Self {
            pool,
            weights,
            n_frames,
            n_har,
            style_dec: style_dec.to_vec(),
            scratch: GenResScratch::new(),
            phase: DecodePhase::PrepAndEncode {
                asr: asr.to_vec(),
                f0: f0.to_vec(),
                n: n.to_vec(),
                har: har.to_vec(),
            },
        }
    }

    pub fn step(&mut self) -> DecodeStep {
        let w = &self.weights.decoder;
        let g = &w.generator;
        let pool = &self.pool;
        let style_dec = &self.style_dec;
        let scratch = &mut self.scratch;

        let phase = std::mem::replace(&mut self.phase, DecodePhase::Finished);
        match phase {
            DecodePhase::PrepAndEncode { asr, f0, n, har } => {
                let (x, t_len, asr_res, f0_down, n_down, har_ct) = run_prep_and_encode(
                    pool,
                    w,
                    &asr,
                    self.n_frames,
                    &f0,
                    &n,
                    &har,
                    self.n_har,
                    style_dec,
                    scratch,
                    None,
                    None,
                );
                self.phase = DecodePhase::DecodeTail {
                    x,
                    t_len,
                    asr_res,
                    f0_down,
                    n_down,
                    har_ct,
                };
                DecodeStep::More
            }
            DecodePhase::DecodeTail {
                x,
                t_len,
                asr_res,
                f0_down,
                n_down,
                har_ct,
            } => {
                let (x, t_len) = run_decode_tail(
                    pool, w, x, t_len, &asr_res, &f0_down, &n_down, style_dec, scratch, None,
                );
                self.phase = DecodePhase::Stage0NoiseConv { x, t_len, har_ct };
                DecodeStep::More
            }
            DecodePhase::Stage0NoiseConv {
                mut x,
                t_len,
                har_ct,
            } => {
                let src_t = run_stage_noise_conv(pool, g, 0, &mut x, &har_ct, self.n_har, scratch);
                self.phase = DecodePhase::Stage0NoiseRes {
                    x,
                    t_len,
                    har_ct,
                    src_t,
                    j: 0,
                };
                DecodeStep::More
            }
            DecodePhase::Stage0NoiseRes {
                x,
                t_len,
                har_ct,
                src_t,
                j,
            } => {
                run_gen_resblock_half(pool, &g.noise_res[0], j, 0, src_t, style_dec, scratch);
                run_gen_resblock_half(pool, &g.noise_res[0], j, 1, src_t, style_dec, scratch);
                if j + 1 < 3 {
                    self.phase = DecodePhase::Stage0NoiseRes {
                        x,
                        t_len,
                        har_ct,
                        src_t,
                        j: j + 1,
                    };
                } else {
                    self.phase = DecodePhase::Stage0Ups {
                        x,
                        t_len,
                        har_ct,
                        src_t,
                    };
                }
                DecodeStep::More
            }
            DecodePhase::Stage0Ups {
                x,
                t_len,
                har_ct,
                src_t,
            } => {
                let (x_stage, stage_t) = run_stage_ups(pool, g, 0, &x, t_len, src_t, scratch);
                drop(x);
                let acc = if super::family::cpu_fused_ops_enabled() {
                    Vec::new()
                } else {
                    vec![0.0f32; g.ups[0].c_out * stage_t]
                };
                self.phase = DecodePhase::Stage0Resblock {
                    x_stage,
                    acc,
                    stage_t,
                    har_ct,
                    rb: 0,
                    j: 0,
                };
                DecodeStep::More
            }
            DecodePhase::Stage0Resblock {
                mut x_stage,
                mut acc,
                stage_t,
                har_ct,
                rb,
                j,
            } => {
                let fused = super::family::cpu_fused_ops_enabled();
                let blk = &g.resblocks[rb];
                if j == 0 {
                    let total = blk.c * stage_t;
                    if fused && rb == 2 {
                        std::mem::swap(&mut scratch.x, &mut x_stage);
                        scratch.ensure_work(total);
                    } else {
                        scratch.ensure(total);
                        scratch.x.copy_from_slice(&x_stage);
                    }
                }
                run_gen_resblock_half(pool, blk, j, 0, stage_t, style_dec, scratch);
                run_gen_resblock_half(pool, blk, j, 1, stage_t, style_dec, scratch);
                if j == 2 {
                    if fused {
                        match rb {
                            0 => std::mem::swap(&mut acc, &mut scratch.x),
                            1 => add_slice_inplace(pool, &mut acc, &scratch.x),
                            _ => add_scale_inplace_par(pool, &mut acc, &scratch.x, 1.0f32 / 3.0),
                        }
                    } else {
                        add_slice_inplace(pool, &mut acc, &scratch.x);
                        if rb == 2 {
                            scale_slice_inplace(pool, &mut acc, 1.0f32 / 3.0);
                        }
                    }
                    if rb == 2 {
                        self.phase = DecodePhase::Stage1NoiseConv {
                            x: acc,
                            t_len: stage_t,
                            har_ct,
                        };
                    } else {
                        self.phase = DecodePhase::Stage0Resblock {
                            x_stage,
                            acc,
                            stage_t,
                            har_ct,
                            rb: rb + 1,
                            j: 0,
                        };
                    }
                } else {
                    self.phase = DecodePhase::Stage0Resblock {
                        x_stage,
                        acc,
                        stage_t,
                        har_ct,
                        rb,
                        j: j + 1,
                    };
                }
                DecodeStep::More
            }
            DecodePhase::Stage1NoiseConv {
                mut x,
                t_len,
                har_ct,
            } => {
                let src_t = run_stage_noise_conv(pool, g, 1, &mut x, &har_ct, self.n_har, scratch);
                drop(har_ct);
                self.phase = DecodePhase::Stage1NoiseResHalf {
                    x,
                    t_len,
                    src_t,
                    j: 0,
                    half: 0,
                };
                DecodeStep::More
            }
            DecodePhase::Stage1NoiseResHalf {
                x,
                t_len,
                src_t,
                j,
                half,
            } => {
                run_gen_resblock_half(pool, &g.noise_res[1], j, half, src_t, style_dec, scratch);
                if half == 0 {
                    self.phase = DecodePhase::Stage1NoiseResHalf {
                        x,
                        t_len,
                        src_t,
                        j,
                        half: 1,
                    };
                } else if j + 1 < 3 {
                    self.phase = DecodePhase::Stage1NoiseResHalf {
                        x,
                        t_len,
                        src_t,
                        j: j + 1,
                        half: 0,
                    };
                } else {
                    self.phase = DecodePhase::Stage1Ups { x, t_len, src_t };
                }
                DecodeStep::More
            }
            DecodePhase::Stage1Ups { x, t_len, src_t } => {
                let (x_stage, stage_t) = run_stage_ups(pool, g, 1, &x, t_len, src_t, scratch);
                drop(x);
                let acc = if super::family::cpu_fused_ops_enabled() {
                    Vec::new()
                } else {
                    vec![0.0f32; g.ups[1].c_out * stage_t]
                };
                self.phase = DecodePhase::Stage1ResblockHalf {
                    x_stage,
                    acc,
                    stage_t,
                    rb: 0,
                    j: 0,
                    half: 0,
                };
                DecodeStep::More
            }
            DecodePhase::Stage1ResblockHalf {
                mut x_stage,
                mut acc,
                stage_t,
                rb,
                j,
                half,
            } => {
                let fused = super::family::cpu_fused_ops_enabled();
                let blk = &g.resblocks[3 + rb];
                if j == 0 && half == 0 {
                    let total = blk.c * stage_t;
                    if fused && rb == 2 {
                        std::mem::swap(&mut scratch.x, &mut x_stage);
                        scratch.ensure_work(total);
                    } else {
                        scratch.ensure(total);
                        scratch.x.copy_from_slice(&x_stage);
                    }
                }
                run_gen_resblock_half(pool, blk, j, half, stage_t, style_dec, scratch);
                if half == 0 {
                    self.phase = DecodePhase::Stage1ResblockHalf {
                        x_stage,
                        acc,
                        stage_t,
                        rb,
                        j,
                        half: 1,
                    };
                } else if j == 2 {
                    if fused {
                        match rb {
                            0 => std::mem::swap(&mut acc, &mut scratch.x),
                            1 => add_slice_inplace(pool, &mut acc, &scratch.x),
                            _ => add_scale_inplace_par(pool, &mut acc, &scratch.x, 1.0f32 / 3.0),
                        }
                    } else {
                        add_slice_inplace(pool, &mut acc, &scratch.x);
                        if rb == 2 {
                            scale_slice_inplace(pool, &mut acc, 1.0f32 / 3.0);
                        }
                    }
                    if rb == 2 {
                        self.phase = DecodePhase::Post {
                            x: acc,
                            t_len: stage_t,
                        };
                    } else {
                        self.phase = DecodePhase::Stage1ResblockHalf {
                            x_stage,
                            acc,
                            stage_t,
                            rb: rb + 1,
                            j: 0,
                            half: 0,
                        };
                    }
                } else {
                    self.phase = DecodePhase::Stage1ResblockHalf {
                        x_stage,
                        acc,
                        stage_t,
                        rb,
                        j: j + 1,
                        half: 0,
                    };
                }
                DecodeStep::More
            }
            DecodePhase::Post { x, t_len } => {
                let spec = run_post(pool, g, x, t_len, scratch);
                DecodeStep::Done(spec)
            }
            DecodePhase::Finished => {
                unreachable!("CpuDecodeSession::step called after DecodeStep::Done")
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_decoder_to_spec(
    pool: &CpuPool,
    w: &DecoderWeights,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
) -> Vec<f32> {
    run_decoder_inner(
        pool, w, asr, n_frames, f0, n, har, n_har, style_dec, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_decoder_with_checkpoints(
    pool: &CpuPool,
    w: &DecoderWeights,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
) -> DecoderCheckpoints {
    let mut cp = DecoderCheckpoints::default();
    let spec = run_decoder_inner(
        pool,
        w,
        asr,
        n_frames,
        f0,
        n,
        har,
        n_har,
        style_dec,
        Some(&mut cp),
        None,
    );
    cp.spec = spec;
    cp
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_decoder_with_conv_captures(
    pool: &CpuPool,
    w: &DecoderWeights,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
) -> Vec<CapturedConv1d> {
    let mut cap = ConvCaptureState::new();
    let _ = run_decoder_inner(
        pool,
        w,
        asr,
        n_frames,
        f0,
        n,
        har,
        n_har,
        style_dec,
        None,
        Some(&mut cap),
    );
    cap.items
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_inner(
    pool: &CpuPool,
    w: &DecoderWeights,
    asr: &[f32],
    n_frames: usize,
    f0: &[f32],
    n: &[f32],
    har: &[f32],
    n_har: usize,
    style_dec: &[f32],
    mut checkpoints: Option<&mut DecoderCheckpoints>,
    mut conv_capture: Option<&mut ConvCaptureState>,
) -> Vec<f32> {
    let mut scratch = GenResScratch::new();
    let (x, t_len, asr_res, f0_down, n_down, har_ct) = run_prep_and_encode(
        pool,
        w,
        asr,
        n_frames,
        f0,
        n,
        har,
        n_har,
        style_dec,
        &mut scratch,
        checkpoints.as_deref_mut(),
        conv_capture.as_deref_mut(),
    );
    let (mut x, mut t_len) = run_decode_tail(
        pool,
        w,
        x,
        t_len,
        &asr_res,
        &f0_down,
        &n_down,
        style_dec,
        &mut scratch,
        checkpoints.as_deref_mut(),
    );
    drop(asr_res);
    drop(f0_down);
    drop(n_down);

    let g = &w.generator;
    for i in 0..2 {
        let src_t = run_stage_noise_conv(pool, g, i, &mut x, &har_ct, n_har, &mut scratch);
        for j in 0..3 {
            run_gen_resblock_half(pool, &g.noise_res[i], j, 0, src_t, style_dec, &mut scratch);
            run_gen_resblock_half(pool, &g.noise_res[i], j, 1, src_t, style_dec, &mut scratch);
        }

        let (mut x_stage, stage_t) = run_stage_ups(pool, g, i, &x, t_len, src_t, &mut scratch);
        if let Some(cp) = checkpoints.as_deref_mut() {
            let tc = ct_to_tc_vec(&x_stage, g.ups[i].c_out, stage_t);
            if i == 0 {
                cp.ups_0 = tc;
            } else {
                cp.ups_1 = tc;
            }
        }

        let fused = super::family::cpu_fused_ops_enabled();
        let mut acc = if fused {
            Vec::new()
        } else {
            vec![0.0f32; g.ups[i].c_out * stage_t]
        };
        for rb in 0..3 {
            let rb_idx = i * 3 + rb;
            if let Some(cap) = conv_capture.as_deref_mut() {
                cap.current_rb = Some(rb_idx);
            }
            let blk = &g.resblocks[rb_idx];
            let total = blk.c * stage_t;
            if fused && rb == 2 {
                std::mem::swap(&mut scratch.x, &mut x_stage);
                scratch.ensure_work(total);
            } else {
                scratch.ensure(total);
                scratch.x.copy_from_slice(&x_stage);
            }
            for j in 0..3 {
                run_gen_resblock_half_inner(
                    pool,
                    blk,
                    j,
                    0,
                    stage_t,
                    style_dec,
                    &mut scratch,
                    conv_capture.as_deref_mut(),
                );
                run_gen_resblock_half_inner(
                    pool,
                    blk,
                    j,
                    1,
                    stage_t,
                    style_dec,
                    &mut scratch,
                    None,
                );
            }
            if fused {
                match rb {
                    0 => std::mem::swap(&mut acc, &mut scratch.x),
                    1 => add_slice_inplace(pool, &mut acc, &scratch.x),
                    _ => add_scale_inplace_par(pool, &mut acc, &scratch.x, 1.0f32 / 3.0),
                }
            } else {
                add_slice_inplace(pool, &mut acc, &scratch.x);
            }
        }
        if let Some(cap) = conv_capture.as_deref_mut() {
            cap.current_rb = None;
        }
        if !fused {
            scale_slice_inplace(pool, &mut acc, 1.0f32 / 3.0);
        }
        if let Some(cp) = checkpoints.as_deref_mut() {
            let tc = ct_to_tc_vec(&acc, g.ups[i].c_out, stage_t);
            if i == 0 {
                cp.res_0_2 = tc;
            } else {
                cp.res_3_5 = tc;
            }
        }
        x = acc;
        t_len = stage_t;
    }

    run_post(pool, g, x, t_len, &mut scratch)
}

pub fn run_istft(pool: &CpuPool, stft_plan: &StftPlan, spec: &[f32], n_har: usize) -> Vec<f32> {
    stft_plan.istft_logmag_sinphase_par(pool, spec, n_har)
}
