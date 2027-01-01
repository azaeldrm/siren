// SPDX-License-Identifier: MIT

//! Vulkan GPU implementation of [`KokoroStageRunner`].
//!
//! Pre-packs heavy Kokoro weights into 3 paired direct-layout F16/F32 GPU slabs (each strictly
//! `<= 64 MiB`), drops the heavy CPU weight buffers after upload, and runs BERT, TextCNN, F0/N,
//! and the full Decoder/Generator on Vulkan compute shaders in `TC4 = [T, C/4]` layout with
//! zero `im2col`, zero `ola_convt1d`, and zero `[C,T] <-> [T,C]` transposes.
//!
//! Precision policy:
//! - Weights: packed `f16vec4` outer-product layout (`R16G16B16A16_SFLOAT` texel buffer view).
//! - Accumulation: ALWAYS FP32 (`ACC_FP16 = 0`).
//! - BERT, TextCNN, and F0N activations: ALWAYS FP32 (`ACT_FP16 = 0`) to preserve exact durations,
//!   pitch (`F0`), and formants.
//! - Decoder / Generator activations: controlled by `act_fp16` (`false` = FP32 default,
//!   `true` = FP16 via `--gpu-act-f16`).

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use siren_core::family::Route;
use siren_core::gguf::{GgufStream, GgufType};
use siren_core::timing as stage_timing;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::conv::{Conv1dParams, conv1d_f32};
use siren_cpu::kernels::linear_f32;
use siren_cpu::ops::{ada_layer_norm_f32, layer_norm_inplace};
use siren_cpu::stft::StftPlan;
use siren_vulkan::{
    AdaLnConcatArgs, AdainMode, AdainStatsTc4Args, AdainTc4Args, BiLstmWhhRef,
    DIRECT_FLAG_GELU_TANH, DirectConv1dArgs, DirectWeightRef, ElemTc4Args, ElemTc4Op, F32ParamRef,
    GemmV3Args, HarSineGenArgs, HarStftArgs, IstftIdftArgs, IstftOlaArgs, LN_FLAG_ADD_RES,
    LN_FLAG_BIAS, LN_FLAG_LEAKY_RELU, LN_FLAG_WEIGHT, LayerNormArgs, TexelConvT1dArgs,
    U128WeightRef, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
    VK_FORMAT_R32G32B32A32_UINT, VkBatch, VkBufferAlloc, VkBufferViewHandle, VkComputePipelines,
    VkConfig, VkContext, VkDeviceRequirements, VkProfileSnapshot, VkQueuePriorityMode, WeightSlab,
    WeightSlabBuilder, WinoConv1dFusedArgs, WinoWeightRef, pack_bilstm_wih_rows,
    vk_make_api_version, winograd_f44_mats, winograd_f63_mats,
};

use super::decoder;
use super::family::KOKORO_DEFAULT_SEED;
use super::runner::{
    FrontendMergedOutcome, FrontendOutput, HarSourceOutput, KokoroStageRunner, ProsodyOutput,
};
use super::stages;
use super::weights::{
    AdaInResBlkWeights, AdaInWeights, AdaLayerNormWeights, BiLstmWeights, Conv1dWeights,
    ConvTranspose1dWeights, GEN_RESBLOCK_DILATIONS, GEN_RESBLOCK_KERNELS, GenResBlockWeights,
    KOKORO_CONTEXT_LEN, KOKORO_DURATION_BINS, KOKORO_EMBD_DIM, KOKORO_FFN_DIM, KOKORO_HEAD_DIM,
    KOKORO_HIDDEN_DIM, KOKORO_HOP, KOKORO_MAX_FRAMES, KOKORO_N_FFT, KOKORO_N_HARM, KOKORO_N_HEADS,
    KOKORO_N_LAYERS, KOKORO_STFT_CHANNELS, KOKORO_STYLE_DIM, KOKORO_TOK_EMBD_DIM, KOKORO_UPS_TOTAL,
    KOKORO_VOCAB_SIZE, KokoroAssets, KokoroWeights, LayerNormWeights, LinearWeights,
    LstmDirWeights, WeightBuf, load_voices_stream, read_conv1d_stream, read_depthwise_pool_into,
    read_layer_norm_stream, read_linear_stream, read_m_source_stream, read_tensor_f32_checked,
    read_tensor_f32_checked_into, validate_metadata,
};

const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const INV_3: f32 = 1.0 / 3.0;
const DEFAULT_EPS: f32 = 1e-5;
const MIN_SCRATCH_BYTES: usize = 64;

#[inline]
fn check_finite(label: &str, data: &[f32]) -> SirenResult<()> {
    if data.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(SirenError::hardware_failed(format!(
            "gpu: kokoro {label} produced non-finite values"
        )))
    }
}

/// Device-only `TC4` workspace slot pairing a [`VkBufferAlloc`] with lazily created uniform
/// texel buffer views so `conv1d_direct_texel` and `gemm_v2_texel` share views across dispatches.
struct WsSlot {
    buf: VkBufferAlloc,
    view_f16: Option<VkBufferViewHandle>,
    view_f32: Option<VkBufferViewHandle>,
    view_u32: Option<VkBufferViewHandle>,
}

impl WsSlot {
    fn free(self, ctx: &VkContext) {
        if let Some(v) = self.view_u32 {
            ctx.destroy_buffer_view(v);
        }
        if let Some(v) = self.view_f16 {
            ctx.destroy_buffer_view(v);
        }
        if let Some(v) = self.view_f32 {
            ctx.destroy_buffer_view(v);
        }
        ctx.free_buffer(self.buf);
    }

    #[inline]
    fn view(&self, act_fp16: bool) -> &VkBufferViewHandle {
        if act_fp16 {
            self.view_f16.as_ref().expect("slot missing f16 texel view")
        } else {
            self.view_f32.as_ref().expect("slot missing f32 texel view")
        }
    }

    #[inline]
    fn view_u32(&self) -> &VkBufferViewHandle {
        self.view_u32.as_ref().expect("slot missing u32 texel view")
    }
}

/// Persistent grow-on-demand GPU workspace pool reused across all calls.
///
/// Frees the previous buffer and its texel views *before* allocating a larger one to avoid
/// peak doubling. Transfer buffers use CPU-cached memory on UMA; GPU-only TC4 slots use
/// pure `DEVICE_LOCAL` memory on UMA.
#[derive(Default)]
struct GpuWorkspace {
    xfer_in0: Option<VkBufferAlloc>,
    xfer_in1: Option<VkBufferAlloc>,
    xfer_in2: Option<VkBufferAlloc>,
    xfer_out0: Option<VkBufferAlloc>,
    xfer_out1: Option<VkBufferAlloc>,
    gb_buf: Option<VkBufferAlloc>,
    dummy: Option<VkBufferAlloc>,
    dummy_u32: Option<WsSlot>,

    // Six aliased TC4 slots shared across BERT / TextCNN / F0N / Decoder phases.
    s_a: Option<WsSlot>,
    s_b: Option<WsSlot>,
    s_c: Option<WsSlot>,
    s_d: Option<WsSlot>,
    s_e: Option<WsSlot>,
    s_f: Option<WsSlot>,

    // Winograd F(4,4)/F(6,3) transform scratch + tiny AdaIN stats buffer (allocated lazily).
    wino_v: Option<WsSlot>,
    wino_m: Option<WsSlot>,
    adain_stats: Option<VkBufferAlloc>,

    // GPU harmonic source scratch (allocated lazily when use_gpu_har is true).
    har_src: Option<VkBufferAlloc>,
    har_f0: Option<VkBufferAlloc>,
    har_phase: Option<VkBufferAlloc>,
    har_noise: Option<VkBufferAlloc>,

    // BiLSTM GPU scratch.
    lstm_x: Option<WsSlot>,
    lstm_gates: Option<VkBufferAlloc>,
    lstm_y: Option<WsSlot>,

    // Auxiliary TC4 slots.
    s_carry: Option<WsSlot>,
    dec_out: Option<WsSlot>,
    har_tc4: Option<WsSlot>,
    p1_asr_tc4: Option<WsSlot>,
    p1_asr_res: Option<WsSlot>,
    p1_f0n_tc4: Option<WsSlot>,
    p1_enc_in: Option<WsSlot>,
    p1_dec_in: Option<WsSlot>,
    b_hidden: Option<WsSlot>,
    b_hidden_next: Option<WsSlot>,
}

impl GpuWorkspace {
    fn free_all(&mut self, ctx: &VkContext) {
        let plain = [
            &mut self.xfer_in0,
            &mut self.xfer_in1,
            &mut self.xfer_in2,
            &mut self.xfer_out0,
            &mut self.xfer_out1,
            &mut self.gb_buf,
            &mut self.dummy,
            &mut self.lstm_gates,
            &mut self.adain_stats,
            &mut self.har_src,
            &mut self.har_f0,
            &mut self.har_phase,
            &mut self.har_noise,
        ];
        for slot in plain {
            if let Some(buf) = slot.take() {
                ctx.free_buffer(buf);
            }
        }
        let tc4 = [
            &mut self.dummy_u32,
            &mut self.s_a,
            &mut self.s_b,
            &mut self.s_c,
            &mut self.s_d,
            &mut self.s_e,
            &mut self.s_f,
            &mut self.wino_v,
            &mut self.wino_m,
            &mut self.lstm_x,
            &mut self.lstm_y,
            &mut self.s_carry,
            &mut self.dec_out,
            &mut self.har_tc4,
            &mut self.p1_asr_tc4,
            &mut self.p1_asr_res,
            &mut self.p1_f0n_tc4,
            &mut self.p1_enc_in,
            &mut self.p1_dec_in,
            &mut self.b_hidden,
            &mut self.b_hidden_next,
        ];
        for slot in tc4 {
            if let Some(s) = slot.take() {
                s.free(ctx);
            }
        }
    }

    fn allocated_bytes(&self) -> usize {
        let plain_bytes: usize = [
            &self.xfer_in0,
            &self.xfer_in1,
            &self.xfer_in2,
            &self.xfer_out0,
            &self.xfer_out1,
            &self.gb_buf,
            &self.dummy,
            &self.lstm_gates,
            &self.adain_stats,
            &self.har_src,
            &self.har_f0,
            &self.har_phase,
            &self.har_noise,
        ]
        .into_iter()
        .filter_map(|s| s.as_ref().map(|b| b.size))
        .sum();
        let tc4_bytes: usize = [
            &self.dummy_u32,
            &self.s_a,
            &self.s_b,
            &self.s_c,
            &self.s_d,
            &self.s_e,
            &self.s_f,
            &self.wino_v,
            &self.wino_m,
            &self.lstm_x,
            &self.lstm_y,
            &self.s_carry,
            &self.dec_out,
            &self.har_tc4,
            &self.p1_asr_tc4,
            &self.p1_asr_res,
            &self.p1_f0n_tc4,
            &self.p1_enc_in,
            &self.p1_dec_in,
            &self.b_hidden,
            &self.b_hidden_next,
        ]
        .into_iter()
        .filter_map(|s| s.as_ref().map(|w| w.buf.size))
        .sum();
        plain_bytes + tc4_bytes
    }
}

fn ensure_plain_slot(
    ctx: &VkContext,
    slot: &mut Option<VkBufferAlloc>,
    need_bytes: usize,
    transfer: bool,
) -> SirenResult<()> {
    let aligned = need_bytes
        .max(MIN_SCRATCH_BYTES)
        .checked_next_multiple_of(4096)
        .ok_or_else(|| SirenError::out_of_memory("gpu: workspace buffer size overflow"))?;
    if let Some(cur) = slot.as_ref()
        && cur.size >= aligned
    {
        return Ok(());
    }
    if let Some(old) = slot.take() {
        ctx.free_buffer(old);
    }
    let buf = if transfer {
        ctx.alloc_transfer_buffer(aligned)?
    } else {
        ctx.alloc_device_only_buffer(aligned)?
    };
    *slot = Some(buf);
    Ok(())
}

#[inline]
fn ensure_dummy(ctx: &VkContext, slot: &mut Option<VkBufferAlloc>) -> SirenResult<()> {
    if slot.is_some() {
        return Ok(());
    }
    *slot = Some(ctx.alloc_device_only_buffer(MIN_SCRATCH_BYTES)?);
    Ok(())
}

fn ensure_ws_slot(
    ctx: &VkContext,
    slot: &mut Option<WsSlot>,
    need_bytes: usize,
    want_f16_view: bool,
    want_f32_view: bool,
    want_u32_view: bool,
) -> SirenResult<()> {
    let aligned = need_bytes
        .max(MIN_SCRATCH_BYTES)
        .checked_next_multiple_of(4096)
        .ok_or_else(|| SirenError::out_of_memory("gpu: workspace TC4 buffer size overflow"))?;
    if let Some(cur) = slot.as_mut()
        && cur.buf.size >= aligned
    {
        if want_f16_view && cur.view_f16.is_none() {
            cur.view_f16 = Some(ctx.create_buffer_view(&cur.buf, VK_FORMAT_R16G16B16A16_SFLOAT)?);
        }
        if want_f32_view && cur.view_f32.is_none() {
            cur.view_f32 = Some(ctx.create_buffer_view(&cur.buf, VK_FORMAT_R32G32B32A32_SFLOAT)?);
        }
        if want_u32_view && cur.view_u32.is_none() {
            cur.view_u32 = Some(ctx.create_buffer_view(&cur.buf, VK_FORMAT_R32G32B32A32_UINT)?);
        }
        return Ok(());
    }
    // Destroy views and free old buffer FIRST to avoid peak doubling.
    if let Some(old) = slot.take() {
        old.free(ctx);
    }
    let buf = ctx.alloc_device_only_buffer(aligned)?;
    let view_f16 = if want_f16_view {
        match ctx.create_buffer_view(&buf, VK_FORMAT_R16G16B16A16_SFLOAT) {
            Ok(v) => Some(v),
            Err(err) => {
                ctx.free_buffer(buf);
                return Err(err);
            }
        }
    } else {
        None
    };
    let view_f32 = if want_f32_view {
        match ctx.create_buffer_view(&buf, VK_FORMAT_R32G32B32A32_SFLOAT) {
            Ok(v) => Some(v),
            Err(err) => {
                if let Some(v16) = view_f16 {
                    ctx.destroy_buffer_view(v16);
                }
                ctx.free_buffer(buf);
                return Err(err);
            }
        }
    } else {
        None
    };
    let view_u32 = if want_u32_view {
        match ctx.create_buffer_view(&buf, VK_FORMAT_R32G32B32A32_UINT) {
            Ok(v) => Some(v),
            Err(err) => {
                if let Some(v32) = view_f32 {
                    ctx.destroy_buffer_view(v32);
                }
                if let Some(v16) = view_f16 {
                    ctx.destroy_buffer_view(v16);
                }
                ctx.free_buffer(buf);
                return Err(err);
            }
        }
    } else {
        None
    };
    *slot = Some(WsSlot {
        buf,
        view_f16,
        view_f32,
        view_u32,
    });
    Ok(())
}

#[inline]
fn ensure_dummy_u32(ctx: &VkContext, slot: &mut Option<WsSlot>) -> SirenResult<()> {
    ensure_ws_slot(ctx, slot, MIN_SCRATCH_BYTES, false, true, true)
}

#[inline]
fn f32_bytes(elems: usize) -> SirenResult<usize> {
    elems
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| SirenError::out_of_memory("gpu: activation byte size overflow"))
}

#[inline]
fn tc4_bytes(elems_c4: usize, act_fp16: bool) -> SirenResult<usize> {
    let elem_b = if act_fp16 { 8usize } else { 16usize };
    elems_c4
        .checked_mul(elem_b)
        .ok_or_else(|| SirenError::out_of_memory("gpu: TC4 activation byte size overflow"))
}

fn ensure_f32_slot(
    ctx: &VkContext,
    slot: &mut Option<VkBufferAlloc>,
    elems: usize,
    transfer: bool,
) -> SirenResult<()> {
    ensure_plain_slot(ctx, slot, f32_bytes(elems)?, transfer)
}

fn ensure_tc4_slot(
    ctx: &VkContext,
    slot: &mut Option<WsSlot>,
    elems_c4: usize,
    act_fp16: bool,
    want_view: bool,
) -> SirenResult<()> {
    ensure_ws_slot(
        ctx,
        slot,
        tc4_bytes(elems_c4, act_fp16)?,
        want_view && act_fp16,
        want_view && !act_fp16,
        false,
    )
}

fn ensure_tc4_slot_u32(
    ctx: &VkContext,
    slot: &mut Option<WsSlot>,
    elems_c4: usize,
    act_fp16: bool,
) -> SirenResult<()> {
    ensure_ws_slot(
        ctx,
        slot,
        tc4_bytes(elems_c4, act_fp16)?,
        act_fp16,
        !act_fp16,
        act_fp16,
    )
}

#[inline]
fn plain_ref(slot: &Option<VkBufferAlloc>) -> &VkBufferAlloc {
    slot.as_ref().expect("workspace buffer must be ensured")
}

#[inline]
fn ws_ref(slot: &Option<WsSlot>) -> &WsSlot {
    slot.as_ref().expect("workspace TC4 slot must be ensured")
}

#[inline]
fn slab_w_view(slab: &WeightSlab) -> &VkBufferViewHandle {
    slab.w_view
        .as_ref()
        .expect("weight slab must have texel buffer view")
}

#[inline]
fn slab_w_view_u32(slab: &WeightSlab) -> &VkBufferViewHandle {
    slab.w_view_u32
        .as_ref()
        .expect("weight slab must have u32 texel buffer view")
}

/// Emits per-stage GPU timing and profiling breakdown on drop when `timing::is_enabled()`.
struct StageProfileGuard<'a> {
    ctx: &'a VkContext,
    stage: &'static str,
    t0: Option<Instant>,
    snap_before: Option<VkProfileSnapshot>,
}

impl<'a> StageProfileGuard<'a> {
    fn start(ctx: &'a VkContext, stage: &'static str) -> Self {
        if stage_timing::is_enabled() {
            Self {
                ctx,
                stage,
                t0: Some(Instant::now()),
                snap_before: Some(ctx.profile_snapshot()),
            }
        } else {
            Self {
                ctx,
                stage,
                t0: None,
                snap_before: None,
            }
        }
    }
}

impl Drop for StageProfileGuard<'_> {
    fn drop(&mut self) {
        let (Some(t0), Some(before)) = (self.t0, self.snap_before) else {
            return;
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let after = self.ctx.profile_snapshot();
        let delta = after.delta_since(&before);
        stage_timing::record(
            self.stage,
            wall_ms,
            delta.gpu_batch_ms(),
            delta.dispatches as usize,
        );
        stage_timing::record(
            "gpu_wait_fence",
            delta.wait_fence_ms(),
            delta.gpu_batch_ms(),
            delta.submits as usize,
        );
        stage_timing::record(
            "gpu_record_submit",
            delta.record_ms() + delta.submit_ms() + delta.desc_reset_ms(),
            delta.desc_reset_ms(),
            delta.barriers as usize,
        );
        stage_timing::record(
            "gpu_alloc_free",
            delta.alloc_ms() + delta.free_ms(),
            delta.free_ms(),
            delta.alloc_calls as usize,
        );
        stage_timing::record(
            "gpu_xfer",
            delta.upload_ms() + delta.download_ms(),
            delta.download_ms(),
            (delta.upload_bytes + delta.download_bytes) as usize,
        );
        stage_timing::record("gpu_mem_peak", 0.0, 0.0, after.peak_live_buffer_bytes);
    }
}

#[derive(Clone, Copy)]
struct GpuLinearV3 {
    w: U128WeightRef,
    b: F32ParamRef,
}

#[derive(Clone, Copy)]
struct GpuBiLstm {
    w_ih: U128WeightRef,
    b_ih: F32ParamRef,
    w_hh: BiLstmWhhRef,
    d_in: usize,
}

#[derive(Clone, Copy)]
struct GpuLayerNorm {
    w: F32ParamRef,
    b: F32ParamRef,
}

#[derive(Clone, Copy)]
struct GpuConv1d {
    w: DirectWeightRef,
    b: Option<u32>,
    kernel: usize,
}

#[derive(Clone, Copy)]
enum GpuConvOrWino {
    Direct(GpuConv1d),
    Wino { w: WinoWeightRef, b: Option<u32> },
}

#[derive(Clone, Copy)]
struct GpuDwPool {
    w_off: u32,
    b_off: u32,
}

#[derive(Clone, Copy)]
struct GpuConvT1d {
    w: DirectWeightRef,
    b: u32,
    kernel: usize,
}

#[derive(Clone, Copy)]
struct GpuConvT1dU128 {
    w: U128WeightRef,
    b: u32,
    kernel: usize,
}

#[derive(Clone, Copy)]
struct GpuAdaInResBlk {
    conv1: GpuConv1d,
    conv2: GpuConv1d,
    conv1x1: Option<GpuConv1d>,
    pool: Option<GpuDwPool>,
}

#[derive(Clone, Copy)]
struct GpuGenResBlock {
    c: usize,
    kernel: usize,
    convs1: [GpuConvOrWino; 3],
    convs2: [GpuConvOrWino; 3],
    alpha1: [u32; 3],
    alpha2: [u32; 3],
}

impl GpuGenResBlock {
    fn max_wino_scratch_c4(&self, t_len: usize) -> usize {
        let mut need = 0usize;
        for c in self.convs1.iter().chain(self.convs2.iter()) {
            if let GpuConvOrWino::Wino { w, .. } = c {
                for &dil in &GEN_RESBLOCK_DILATIONS {
                    need = need.max(VkComputePipelines::wino_scratch_c4_elems(
                        t_len as u32,
                        dil as u32,
                        *w,
                    ));
                }
            }
        }
        need
    }
}

struct GpuBertRefs {
    token_embd_proj: GpuLinearV3,
    attn_q: GpuLinearV3,
    attn_k: GpuLinearV3,
    attn_v: GpuLinearV3,
    attn_output: GpuLinearV3,
    attn_output_norm: GpuLayerNorm,
    ffn_up: GpuLinearV3,
    ffn_down: GpuLinearV3,
    layer_output_norm: GpuLayerNorm,
}

struct GpuProsodyRefs {
    bert_enc: GpuLinearV3,
    text_lstm: GpuBiLstm,
    dur_lstms: [GpuBiLstm; 3],
    pred_lstm: GpuBiLstm,
    duration_proj: GpuLinearV3,
    shared_lstm: GpuBiLstm,
}

struct GpuProsodyCpu {
    dur_norms: [AdaLayerNormWeights; 3],
}

struct GpuTextCnnLayer {
    conv: GpuConv1d,
    norm: GpuLayerNorm,
}

struct GpuFrontRefs {
    bert: GpuBertRefs,
    cnn: [GpuTextCnnLayer; 3],
    f0_blocks: [GpuAdaInResBlk; 3],
    f0_proj: GpuConv1d,
    n_blocks: [GpuAdaInResBlk; 3],
    n_proj: GpuConv1d,
}

struct GpuDecodeRefs {
    encode: GpuAdaInResBlk,
    asr_res: GpuConv1d,
    decode012: [GpuAdaInResBlk; 3],
}

struct GpuGenRefs {
    decode3: GpuAdaInResBlk,
    up0: GpuConvT1dU128,
    up1: GpuConvT1d,
    noise_convs: [GpuConv1d; 2],
    noise_res: [GpuGenResBlock; 2],
    resblocks: [GpuGenResBlock; 6],
    conv_post: GpuConv1d,
}

struct CpuAdaInState {
    f0_adain: [[AdaInWeights; 2]; 3],
    n_adain: [[AdaInWeights; 2]; 3],
    encode_adain: [AdaInWeights; 2],
    decode_adain: [[AdaInWeights; 2]; 4],
    noise_res_adain: [[AdaInWeights; 6]; 2],
    resblock_adain: [[AdaInWeights; 6]; 6],
}

fn push_dw_pool_padded4(
    sb: &mut WeightSlabBuilder,
    w: &[f32],
    b: &[f32],
    c_in: usize,
) -> SirenResult<GpuDwPool> {
    let c_pad = c_in.next_multiple_of(4);
    let w_off = if c_pad == c_in {
        sb.push_f32(w)?.f32_off
    } else {
        let mut wp = vec![0.0f32; c_pad * 3];
        wp[..c_in * 3].copy_from_slice(&w[..c_in * 3]);
        sb.push_f32(&wp)?.f32_off
    };
    let b_off = sb.push_f32_padded4(b)?.f32_off;
    Ok(GpuDwPool { w_off, b_off })
}

fn push_linear_v3(
    sb: &mut WeightSlabBuilder,
    w: &LinearWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuLinearV3> {
    let wf = sb.push_gemm_v3_u128(w.weight.as_f32(scratch), w.out_dim, w.in_dim)?;
    let bf = sb.push_f32_padded4(&w.bias)?;
    Ok(GpuLinearV3 { w: wf, b: bf })
}

fn push_linear_v3_pad_out(
    sb: &mut WeightSlabBuilder,
    w: &LinearWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuLinearV3> {
    let out_pad = w.out_dim.next_multiple_of(4);
    let src = w.weight.as_f32(scratch);
    let wf = if out_pad == w.out_dim {
        sb.push_gemm_v3_u128(src, w.out_dim, w.in_dim)?
    } else {
        let mut padded = vec![0.0f32; out_pad * w.in_dim];
        padded[..w.out_dim * w.in_dim].copy_from_slice(&src[..w.out_dim * w.in_dim]);
        sb.push_gemm_v3_u128(&padded, out_pad, w.in_dim)?
    };
    let bf = sb.push_f32_padded4(&w.bias)?;
    Ok(GpuLinearV3 { w: wf, b: bf })
}

fn push_bilstm(sb: &mut WeightSlabBuilder, b: &BiLstmWeights) -> SirenResult<GpuBiLstm> {
    let d_in = b.fwd.input_size;
    let h = b.fwd.hidden_size;
    let mut s_ih_f = Vec::new();
    let mut s_ih_b = Vec::new();
    let mut s_hh_f = Vec::new();
    let mut s_hh_b = Vec::new();
    let (w_re, b_re) = pack_bilstm_wih_rows(
        b.fwd.w_ih.as_f32(&mut s_ih_f),
        b.bwd.w_ih.as_f32(&mut s_ih_b),
        &b.fwd.bias,
        &b.bwd.bias,
        d_in,
        h,
    );
    let w_ih = sb.push_gemm_v3_u128(&w_re, 2 * 4 * h, d_in)?;
    let b_ih = sb.push_f32_padded4(&b_re)?;
    let w_hh = sb.push_bilstm_whh_u128(
        b.fwd.w_hh.as_f32(&mut s_hh_f),
        b.bwd.w_hh.as_f32(&mut s_hh_b),
        h,
    )?;
    Ok(GpuBiLstm {
        w_ih,
        b_ih,
        w_hh,
        d_in,
    })
}

fn push_bilstm_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
) -> SirenResult<GpuBiLstm> {
    let b = read_bilstm_stream(gguf, prefix, input_size, hidden_size)?;
    push_bilstm(sb, &b)
}

fn push_layer_norm(sb: &mut WeightSlabBuilder, ln: &LayerNormWeights) -> SirenResult<GpuLayerNorm> {
    let w = sb.push_f32(&ln.weight)?;
    let b = sb.push_f32(&ln.bias)?;
    Ok(GpuLayerNorm { w, b })
}

fn push_conv1d(
    sb: &mut WeightSlabBuilder,
    c: &Conv1dWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuConv1d> {
    let w = sb.push_conv1d_direct_f16(c.weight.as_f32(scratch), c.c_out, c.c_in, c.kernel)?;
    let b = match &c.bias {
        Some(bias) => Some(sb.push_f32_padded4(bias)?.f32_off),
        None => None,
    };
    Ok(GpuConv1d {
        w,
        b,
        kernel: c.kernel,
    })
}

fn push_conv_t1d(
    sb: &mut WeightSlabBuilder,
    c: &ConvTranspose1dWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvT1d> {
    let w = sb.push_convt1d_direct_f16(c.weight.as_f32(scratch), c.c_in, c.c_out, c.kernel)?;
    let b = sb.push_f32_padded4(&c.bias)?.f32_off;
    Ok(GpuConvT1d {
        w,
        b,
        kernel: c.kernel,
    })
}

fn push_conv_t1d_u128(
    sb: &mut WeightSlabBuilder,
    c: &ConvTranspose1dWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvT1dU128> {
    let w = sb.push_convt1d_u128(c.weight.as_f32(scratch), c.c_in, c.c_out, c.kernel)?;
    let b = sb.push_f32_padded4(&c.bias)?.f32_off;
    Ok(GpuConvT1dU128 {
        w,
        b,
        kernel: c.kernel,
    })
}

fn push_conv1d_wino(
    sb: &mut WeightSlabBuilder,
    c: &Conv1dWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvOrWino> {
    let wf32 = c.weight.as_f32(scratch);
    let w = if c.kernel == 3 {
        sb.push_wino_f63_u_f16(wf32, c.c_out, c.c_in, c.kernel)?
    } else {
        sb.push_wino_f44_u_f16(wf32, c.c_out, c.c_in, c.kernel)?
    };
    let b = match &c.bias {
        Some(bias) => Some(sb.push_f32_padded4(bias)?.f32_off),
        None => None,
    };
    Ok(GpuConvOrWino::Wino { w, b })
}

fn push_adain_resblk(
    sb: &mut WeightSlabBuilder,
    blk: &AdaInResBlkWeights,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuAdaInResBlk> {
    let conv1 = push_conv1d(sb, &blk.conv1, scratch)?;
    let conv2 = push_conv1d(sb, &blk.conv2, scratch)?;
    let conv1x1 = match &blk.conv1x1 {
        Some(c) => Some(push_conv1d(sb, c, scratch)?),
        None => None,
    };
    let pool = match &blk.pool {
        Some(p) => {
            let w = p.weight.as_f32(scratch);
            Some(push_dw_pool_padded4(sb, w, &p.bias, blk.conv1.c_in)?)
        }
        None => None,
    };
    Ok(GpuAdaInResBlk {
        conv1,
        conv2,
        conv1x1,
        pool,
    })
}

fn push_gen_resblk(
    sb: &mut WeightSlabBuilder,
    blk: &GenResBlockWeights,
    use_wino: bool,
    scratch: &mut Vec<f32>,
) -> SirenResult<GpuGenResBlock> {
    let mut push_one = |c: &Conv1dWeights| -> SirenResult<GpuConvOrWino> {
        if use_wino {
            push_conv1d_wino(sb, c, scratch)
        } else {
            Ok(GpuConvOrWino::Direct(push_conv1d(sb, c, scratch)?))
        }
    };
    let convs1 = [
        push_one(&blk.convs1[0])?,
        push_one(&blk.convs1[1])?,
        push_one(&blk.convs1[2])?,
    ];
    let convs2 = [
        push_one(&blk.convs2[0])?,
        push_one(&blk.convs2[1])?,
        push_one(&blk.convs2[2])?,
    ];
    let alpha1 = [
        sb.push_f32_padded4(&blk.alpha1[0])?.f32_off,
        sb.push_f32_padded4(&blk.alpha1[1])?.f32_off,
        sb.push_f32_padded4(&blk.alpha1[2])?.f32_off,
    ];
    let alpha2 = [
        sb.push_f32_padded4(&blk.alpha2[0])?.f32_off,
        sb.push_f32_padded4(&blk.alpha2[1])?.f32_off,
        sb.push_f32_padded4(&blk.alpha2[2])?.f32_off,
    ];
    Ok(GpuGenResBlock {
        c: blk.c,
        kernel: blk.kernel,
        convs1,
        convs2,
        alpha1,
        alpha2,
    })
}

fn read_tensor_buf_stream(
    gguf: &mut GgufStream,
    name: &str,
    expected_dims: &[u64],
) -> SirenResult<WeightBuf> {
    let info = gguf
        .check_tensor_shape(name, expected_dims, None)
        .map_err(|e| SirenError::model_invalid(format!("kokoro: {}", e.message)))?;
    match info.dtype {
        GgufType::F16 => {
            let data = gguf
                .read_tensor_f16(name)
                .map_err(|e| SirenError::model_invalid(format!("kokoro: {}", e.message)))?;
            if data.iter().any(|&h| (h & 0x7C00) == 0x7C00) {
                return Err(SirenError::model_invalid(format!(
                    "kokoro: tensor '{name}' contains non-finite values"
                )));
            }
            Ok(WeightBuf::F16(data))
        }
        GgufType::F32 => {
            let data = gguf
                .read_tensor_f32(name)
                .map_err(|e| SirenError::model_invalid(format!("kokoro: {}", e.message)))?;
            if data.iter().any(|v| !v.is_finite()) {
                return Err(SirenError::model_invalid(format!(
                    "kokoro: tensor '{name}' contains non-finite values"
                )));
            }
            Ok(WeightBuf::F32(data))
        }
        other => Err(SirenError::model_invalid(format!(
            "kokoro: tensor '{name}' has unsupported dtype {other:?}"
        ))),
    }
}

fn read_bilstm_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    input_size: usize,
    hidden_size: usize,
) -> SirenResult<BiLstmWeights> {
    let gate_dim = 4 * hidden_size;
    let fwd = LstmDirWeights {
        w_ih: read_tensor_buf_stream(
            gguf,
            &format!("{prefix}.weight_ih_l0"),
            &[input_size as u64, gate_dim as u64],
        )?,
        w_hh: read_tensor_buf_stream(
            gguf,
            &format!("{prefix}.weight_hh_l0"),
            &[hidden_size as u64, gate_dim as u64],
        )?,
        bias: read_tensor_f32_checked(
            gguf,
            &format!("{prefix}.bias_l0"),
            &[gate_dim as u64],
            false,
        )?,
        input_size,
        hidden_size,
    };
    let bwd = LstmDirWeights {
        w_ih: read_tensor_buf_stream(
            gguf,
            &format!("{prefix}.weight_ih_l0_reverse"),
            &[input_size as u64, gate_dim as u64],
        )?,
        w_hh: read_tensor_buf_stream(
            gguf,
            &format!("{prefix}.weight_hh_l0_reverse"),
            &[hidden_size as u64, gate_dim as u64],
        )?,
        bias: read_tensor_f32_checked(
            gguf,
            &format!("{prefix}.bias_l0_reverse"),
            &[gate_dim as u64],
            false,
        )?,
        input_size,
        hidden_size,
    };
    Ok(BiLstmWeights { fwd, bwd })
}

fn read_adain_pair_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
) -> SirenResult<[AdaInWeights; 2]> {
    Ok([
        AdaInWeights {
            fc: read_linear_stream(
                gguf,
                &format!("{prefix}.norm1.fc"),
                KOKORO_STYLE_DIM,
                c_in * 2,
            )?,
        },
        AdaInWeights {
            fc: read_linear_stream(
                gguf,
                &format!("{prefix}.norm2.fc"),
                KOKORO_STYLE_DIM,
                c_out * 2,
            )?,
        },
    ])
}

fn read_gen_adain_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    c: usize,
) -> SirenResult<[AdaInWeights; 6]> {
    let mut out = Vec::with_capacity(6);
    for group in ["adain1", "adain2"] {
        for idx in 0..3 {
            out.push(AdaInWeights {
                fc: read_linear_stream(
                    gguf,
                    &format!("{prefix}.{group}.{idx}.fc"),
                    KOKORO_STYLE_DIM,
                    c * 2,
                )?,
            });
        }
    }
    Ok(out
        .try_into()
        .unwrap_or_else(|_| unreachable!("exactly 6 adain weights")))
}

fn push_linear_v3_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuLinearV3> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[in_dim as u64, out_dim as u64],
        false,
        w_scratch,
    )?;
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.bias"),
        &[out_dim as u64],
        false,
        b_scratch,
    )?;
    let w = sb.push_gemm_v3_u128(w_scratch, out_dim, in_dim)?;
    let b = sb.push_f32_padded4(b_scratch)?;
    Ok(GpuLinearV3 { w, b })
}

fn push_linear_v3_pad_out_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuLinearV3> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[in_dim as u64, out_dim as u64],
        false,
        w_scratch,
    )?;
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.bias"),
        &[out_dim as u64],
        false,
        b_scratch,
    )?;
    let out_pad = out_dim.next_multiple_of(4);
    if out_pad != out_dim {
        w_scratch.resize(out_pad * in_dim, 0.0);
    }
    let w = sb.push_gemm_v3_u128(w_scratch, out_pad, in_dim)?;
    let b = sb.push_f32_padded4(b_scratch)?;
    Ok(GpuLinearV3 { w, b })
}

fn push_layer_norm_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    w_name: &str,
    b_name: &str,
    dim: usize,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuLayerNorm> {
    read_tensor_f32_checked_into(gguf, w_name, &[dim as u64], false, w_scratch)?;
    read_tensor_f32_checked_into(gguf, b_name, &[dim as u64], false, b_scratch)?;
    let w = sb.push_f32(w_scratch)?;
    let b = sb.push_f32(b_scratch)?;
    Ok(GpuLayerNorm { w, b })
}

#[allow(clippy::too_many_arguments)]
fn push_conv1d_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    has_bias: bool,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuConv1d> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_in as u64, c_out as u64],
        false,
        w_scratch,
    )?;
    let w = sb.push_conv1d_direct_f16(w_scratch, c_out, c_in, kernel)?;
    let b = if has_bias {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.bias"),
            &[c_out as u64],
            false,
            b_scratch,
        )?;
        Some(sb.push_f32_padded4(b_scratch)?.f32_off)
    } else {
        None
    };
    Ok(GpuConv1d { w, b, kernel })
}

#[allow(clippy::too_many_arguments)]
fn push_conv_t1d_u128_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvT1dU128> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_out as u64, c_in as u64],
        false,
        w_scratch,
    )?;
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.bias"),
        &[c_out as u64],
        false,
        b_scratch,
    )?;
    let w = sb.push_convt1d_u128(w_scratch, c_in, c_out, kernel)?;
    let b = sb.push_f32_padded4(b_scratch)?.f32_off;
    Ok(GpuConvT1dU128 { w, b, kernel })
}

#[allow(clippy::too_many_arguments)]
fn push_conv1d_wino_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    has_bias: bool,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvOrWino> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_in as u64, c_out as u64],
        false,
        w_scratch,
    )?;
    let w = if kernel == 3 {
        sb.push_wino_f63_u_f16(w_scratch, c_out, c_in, kernel)?
    } else {
        sb.push_wino_f44_u_f16(w_scratch, c_out, c_in, kernel)?
    };
    let b = if has_bias {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.bias"),
            &[c_out as u64],
            false,
            b_scratch,
        )?;
        Some(sb.push_f32_padded4(b_scratch)?.f32_off)
    } else {
        None
    };
    Ok(GpuConvOrWino::Wino { w, b })
}

#[allow(clippy::too_many_arguments)]
fn push_adain_resblk_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    has_conv1x1: bool,
    upsample: bool,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
    raw_scratch: &mut Vec<f32>,
) -> SirenResult<GpuAdaInResBlk> {
    let conv1 = push_conv1d_stream(
        sb,
        gguf,
        &format!("{prefix}.conv1"),
        c_in,
        c_out,
        3,
        true,
        w_scratch,
        b_scratch,
    )?;
    let conv2 = push_conv1d_stream(
        sb,
        gguf,
        &format!("{prefix}.conv2"),
        c_out,
        c_out,
        3,
        true,
        w_scratch,
        b_scratch,
    )?;
    let conv1x1 = if has_conv1x1 {
        Some(push_conv1d_stream(
            sb,
            gguf,
            &format!("{prefix}.conv1x1"),
            c_in,
            c_out,
            1,
            false,
            w_scratch,
            b_scratch,
        )?)
    } else {
        None
    };
    let pool = if upsample {
        read_depthwise_pool_into(
            gguf,
            &format!("{prefix}.pool"),
            c_in,
            raw_scratch,
            w_scratch,
            b_scratch,
        )?;
        Some(push_dw_pool_padded4(sb, w_scratch, b_scratch, c_in)?)
    } else {
        None
    };
    Ok(GpuAdaInResBlk {
        conv1,
        conv2,
        conv1x1,
        pool,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_gen_resblk_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c: usize,
    kernel: usize,
    use_wino: bool,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuGenResBlock> {
    let mut push_one = |name: String| -> SirenResult<GpuConvOrWino> {
        if use_wino {
            push_conv1d_wino_stream(sb, gguf, &name, c, c, kernel, true, w_scratch, b_scratch)
        } else {
            Ok(GpuConvOrWino::Direct(push_conv1d_stream(
                sb, gguf, &name, c, c, kernel, true, w_scratch, b_scratch,
            )?))
        }
    };
    let convs1 = [
        push_one(format!("{prefix}.convs1.0"))?,
        push_one(format!("{prefix}.convs1.1"))?,
        push_one(format!("{prefix}.convs1.2"))?,
    ];
    let convs2 = [
        push_one(format!("{prefix}.convs2.0"))?,
        push_one(format!("{prefix}.convs2.1"))?,
        push_one(format!("{prefix}.convs2.2"))?,
    ];
    let mut alpha1 = [0u32; 3];
    for (j, slot) in alpha1.iter_mut().enumerate() {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.alpha1.{j}"),
            &[c as u64],
            false,
            w_scratch,
        )?;
        *slot = sb.push_f32_padded4(w_scratch)?.f32_off;
    }
    let mut alpha2 = [0u32; 3];
    for (j, slot) in alpha2.iter_mut().enumerate() {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.alpha2.{j}"),
            &[c as u64],
            false,
            w_scratch,
        )?;
        *slot = sb.push_f32_padded4(w_scratch)?.f32_off;
    }
    Ok(GpuGenResBlock {
        c,
        kernel,
        convs1,
        convs2,
        alpha1,
        alpha2,
    })
}

#[allow(clippy::too_many_arguments)]
fn push_conv_t1d_stream(
    sb: &mut WeightSlabBuilder,
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
    kernel: usize,
    w_scratch: &mut Vec<f32>,
    b_scratch: &mut Vec<f32>,
) -> SirenResult<GpuConvT1d> {
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.weight"),
        &[kernel as u64, c_out as u64, c_in as u64],
        false,
        w_scratch,
    )?;
    read_tensor_f32_checked_into(
        gguf,
        &format!("{prefix}.bias"),
        &[c_out as u64],
        false,
        b_scratch,
    )?;
    let w = sb.push_convt1d_direct_f16(w_scratch, c_in, c_out, kernel)?;
    let b = sb.push_f32_padded4(b_scratch)?.f32_off;
    Ok(GpuConvT1d { w, b, kernel })
}

fn eval_fc_gb_into(fc: &LinearWeights, style: &[f32], out: &mut [f32]) {
    let in_dim = fc.in_dim;
    let out_dim = fc.out_dim;
    debug_assert_eq!(style.len(), in_dim);
    debug_assert_eq!(out.len(), out_dim);
    match &fc.weight {
        WeightBuf::F32(w) => {
            for (o, (row, &bias)) in out
                .iter_mut()
                .zip(w.chunks_exact(in_dim).zip(fc.bias.iter()))
            {
                let mut acc = bias;
                for (&wv, &sv) in row.iter().zip(style.iter()) {
                    acc += wv * sv;
                }
                *o = acc;
            }
        }
        WeightBuf::F16(w) => {
            siren_cpu::linear_f16_fast::matvec_f16_fast(
                style,
                w,
                Some(&fc.bias),
                in_dim,
                out_dim,
                out,
            );
        }
    }
}

/// Evaluates AdaIN `(gamma, beta)` on CPU and pads both halves to `c.next_multiple_of(4)` so
/// vectorized `vk_adain_tc4` reads for `c = 514` (`516`) and `1090` (`1092`) stay in bounds.
fn eval_adain_gb(w: &AdaInWeights, style: &[f32], gb_all: &mut Vec<f32>) -> (u32, u32) {
    let out_dim = w.fc.out_dim;
    let c = out_dim / 2;
    let c_pad = c.next_multiple_of(4);
    let base = gb_all.len();
    if c_pad == c {
        gb_all.resize(base + out_dim, 0.0);
        eval_fc_gb_into(&w.fc, style, &mut gb_all[base..base + out_dim]);
    } else {
        let mut tmp = vec![0.0f32; out_dim];
        eval_fc_gb_into(&w.fc, style, &mut tmp);
        gb_all.resize(base + c_pad * 2, 0.0);
        gb_all[base..base + c].copy_from_slice(&tmp[..c]);
        gb_all[base + c_pad..base + c_pad + c].copy_from_slice(&tmp[c..out_dim]);
    }
    (base as u32, (base + c_pad) as u32)
}

fn eval_resblk_gb(
    pair: &[AdaInWeights; 2],
    style: &[f32],
    gb_all: &mut Vec<f32>,
) -> ((u32, u32), (u32, u32)) {
    (
        eval_adain_gb(&pair[0], style, gb_all),
        eval_adain_gb(&pair[1], style, gb_all),
    )
}

fn eval_gen_resblk_gb(
    adains: &[AdaInWeights; 6],
    style: &[f32],
    gb_all: &mut Vec<f32>,
) -> [[(u32, u32); 2]; 3] {
    [
        [
            eval_adain_gb(&adains[0], style, gb_all),
            eval_adain_gb(&adains[3], style, gb_all),
        ],
        [
            eval_adain_gb(&adains[1], style, gb_all),
            eval_adain_gb(&adains[4], style, gb_all),
        ],
        [
            eval_adain_gb(&adains[2], style, gb_all),
            eval_adain_gb(&adains[5], style, gb_all),
        ],
    ]
}

#[allow(clippy::too_many_arguments)]
fn record_conv1d_tc4(
    pipes: &VkComputePipelines,
    batch: &mut VkBatch<'_>,
    slab: &WeightSlab,
    x: &WsSlot,
    y: &WsSlot,
    dummy: &VkBufferAlloc,
    c: &GpuConv1d,
    t_in: usize,
    stride: usize,
    padding: usize,
    dilation: usize,
    act_fp16: bool,
) -> SirenResult<usize> {
    let eff_k = (c.kernel - 1) * dilation + 1;
    let t_out = (t_in + 2 * padding - eff_k) / stride + 1;
    pipes.record_conv1d_direct_texel(
        batch,
        slab_w_view(slab),
        x.view(act_fp16),
        &slab.p_buf,
        &y.buf,
        dummy,
        DirectConv1dArgs {
            t_in: t_in as u32,
            t_out: t_out as u32,
            kernel: c.kernel as u32,
            stride: stride as u32,
            padding: padding as u32,
            dilation: dilation as u32,
            w_ref: c.w,
            b_f32_off: c.b,
            add_y: false,
            act_fp16,
        },
    )?;
    Ok(t_out)
}

#[allow(clippy::too_many_arguments)]
fn record_adain_resblk_tc4(
    pipes: &VkComputePipelines,
    batch: &mut VkBatch<'_>,
    slab: &WeightSlab,
    gb_buf: &VkBufferAlloc,
    dummy: &VkBufferAlloc,
    x_tc4: &WsSlot,
    b0: &WsSlot,
    b1: &WsSlot,
    sc0: &WsSlot,
    sc1: &WsSlot,
    out_tc4: &WsSlot,
    blk: &GpuAdaInResBlk,
    t_in: usize,
    gb_norm1: (u32, u32),
    gb_norm2: (u32, u32),
    act_fp16: bool,
) -> SirenResult<usize> {
    let ci4 = blk.conv1.w.ci4_cnt;
    let co4 = blk.conv2.w.co4_cnt;

    pipes.record_adain_tc4(
        batch,
        &x_tc4.buf,
        gb_buf,
        &slab.p_buf,
        &b0.buf,
        dummy,
        AdainTc4Args {
            c4_cnt: ci4,
            t_len: t_in as u32,
            g_f32_off: gb_norm1.0,
            b_f32_off: gb_norm1.1,
            a_f32_off: 0,
            mode: AdainMode::LeakyRelu,
            eps: DEFAULT_EPS,
            leaky_alpha: 0.2,
            act_fp16,
        },
    )?;
    batch.barrier_compute();

    let (t_out, cur, nxt) = if let Some(pool) = blk.pool {
        let t_out = t_in * 2;
        pipes.record_elem_tc4(
            batch,
            &b0.buf,
            dummy,
            &slab.p_buf,
            &b1.buf,
            dummy,
            dummy,
            ElemTc4Args {
                op: ElemTc4Op::DwConvT1dK3S2,
                n: (t_out as u32) * ci4,
                d0: t_in as u32,
                d1: ci4,
                d2: pool.w_off,
                d3: pool.b_off,
                param0: 1.0,
                param1: 0.0,
                act_fp16,
            },
        )?;
        batch.barrier_compute();
        record_conv1d_tc4(
            pipes, batch, slab, b1, b0, dummy, &blk.conv1, t_out, 1, 1, 1, act_fp16,
        )?;
        batch.barrier_compute();
        (t_out, b0, b1)
    } else {
        record_conv1d_tc4(
            pipes, batch, slab, b0, b1, dummy, &blk.conv1, t_in, 1, 1, 1, act_fp16,
        )?;
        batch.barrier_compute();
        (t_in, b1, b0)
    };

    pipes.record_adain_tc4(
        batch,
        &cur.buf,
        gb_buf,
        &slab.p_buf,
        &nxt.buf,
        dummy,
        AdainTc4Args {
            c4_cnt: co4,
            t_len: t_out as u32,
            g_f32_off: gb_norm2.0,
            b_f32_off: gb_norm2.1,
            a_f32_off: 0,
            mode: AdainMode::LeakyRelu,
            eps: DEFAULT_EPS,
            leaky_alpha: 0.2,
            act_fp16,
        },
    )?;
    batch.barrier_compute();

    record_conv1d_tc4(
        pipes, batch, slab, nxt, cur, dummy, &blk.conv2, t_out, 1, 1, 1, act_fp16,
    )?;
    batch.barrier_compute();

    let sc_src = if blk.pool.is_some() {
        pipes.record_elem_tc4(
            batch,
            &x_tc4.buf,
            dummy,
            dummy,
            &sc0.buf,
            dummy,
            dummy,
            ElemTc4Args {
                op: ElemTc4Op::Interleave2x,
                n: (t_out as u32) * ci4,
                d0: ci4,
                d1: 0,
                d2: 0,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
                act_fp16,
            },
        )?;
        batch.barrier_compute();
        sc0
    } else {
        x_tc4
    };

    let sc_final = if let Some(ref c1x1) = blk.conv1x1 {
        record_conv1d_tc4(
            pipes, batch, slab, sc_src, sc1, dummy, c1x1, t_out, 1, 0, 1, act_fp16,
        )?;
        batch.barrier_compute();
        sc1
    } else {
        sc_src
    };

    pipes.record_elem_tc4(
        batch,
        &cur.buf,
        &sc_final.buf,
        dummy,
        &out_tc4.buf,
        dummy,
        dummy,
        ElemTc4Args {
            op: ElemTc4Op::AddScale,
            n: (t_out as u32) * co4,
            d0: 0,
            d1: 0,
            d2: 0,
            d3: 0,
            param0: SQRT1_2,
            param1: 0.0,
            act_fp16,
        },
    )?;
    batch.barrier_compute();
    Ok(t_out)
}

struct WinoDispatchCtx<'a> {
    mat_f44: &'a VkBufferAlloc,
    mat_f63: &'a VkBufferAlloc,
    v_slot: &'a WsSlot,
    m_slot: &'a WsSlot,
    stats_buf: &'a VkBufferAlloc,
}

#[allow(clippy::too_many_arguments)]
fn record_conv_or_wino_tc4(
    pipes: &VkComputePipelines,
    batch: &mut VkBatch<'_>,
    slab: &WeightSlab,
    x: &WsSlot,
    y: &WsSlot,
    dummy: &VkBufferAlloc,
    c: &GpuConvOrWino,
    t_len: usize,
    padding: usize,
    dilation: usize,
    act_fp16: bool,
    wino_ctx: Option<&WinoDispatchCtx<'_>>,
    fused_adain_alpha_off: Option<u32>,
    add_res: Option<(&WsSlot, f32)>,
) -> SirenResult<()> {
    match c {
        GpuConvOrWino::Direct(dc) => {
            if fused_adain_alpha_off.is_some() || add_res.is_some() {
                return Err(SirenError::hardware_failed(
                    "gpu: fused AdaIN/add_res not supported on direct Conv1d",
                ));
            }
            record_conv1d_tc4(
                pipes, batch, slab, x, y, dummy, dc, t_len, 1, padding, dilation, act_fp16,
            )?;
            Ok(())
        }
        GpuConvOrWino::Wino { w, b } => {
            let wc = wino_ctx.ok_or_else(|| {
                SirenError::hardware_failed("gpu: missing winograd scratch context")
            })?;
            let mat_buf = if w.n_pts == 8 { wc.mat_f63 } else { wc.mat_f44 };
            let (res_buf, add_res_scale) = match add_res {
                Some((r, s)) => (&r.buf, Some(s)),
                None => (dummy, None),
            };
            pipes.record_conv1d_winograd_f16_fused(
                batch,
                slab_w_view(slab),
                mat_buf,
                &x.buf,
                &wc.v_slot.buf,
                wc.v_slot.view(true),
                &wc.m_slot.buf,
                &slab.p_buf,
                &y.buf,
                wc.stats_buf,
                &slab.p_buf,
                res_buf,
                dummy,
                WinoConv1dFusedArgs {
                    t_len: t_len as u32,
                    dilation: dilation as u32,
                    w_ref: *w,
                    b_f32_off: *b,
                    add_y: false,
                    fused_adain_alpha_off,
                    add_res_scale,
                },
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn record_gen_resblock_tc4(
    pipes: &VkComputePipelines,
    batch: &mut VkBatch<'_>,
    slab: &WeightSlab,
    gb_buf: &VkBufferAlloc,
    dummy: &VkBufferAlloc,
    x_in: &WsSlot,
    x_cur: &WsSlot,
    xt: &WsSlot,
    h: &WsSlot,
    x_out: &WsSlot,
    blk: &GpuGenResBlock,
    t_len: usize,
    gb: &[[(u32, u32); 2]; 3],
    act_fp16: bool,
    wino_ctx: Option<&WinoDispatchCtx<'_>>,
) -> SirenResult<()> {
    let c4 = (blk.c / 4) as u32;
    let k = blk.kernel;
    let n_c4 = (t_len as u32) * c4;

    for j in 0..3 {
        let dil = GEN_RESBLOCK_DILATIONS[j];
        let pad1 = (k * dil - dil) / 2;
        let pad2 = (k - 1) / 2;
        let (src, dst) = match j {
            0 => (x_in, x_out),
            1 => (x_out, x_cur),
            _ => (x_cur, x_out),
        };

        let fused_wino = act_fp16
            && wino_ctx.is_some()
            && matches!(blk.convs1[j], GpuConvOrWino::Wino { .. })
            && matches!(blk.convs2[j], GpuConvOrWino::Wino { .. });

        if fused_wino {
            let wc = wino_ctx.expect("checked is_some");
            pipes.record_adain_stats_tc4(
                batch,
                &src.buf,
                gb_buf,
                wc.stats_buf,
                dummy,
                AdainStatsTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: gb[j][0].0,
                    b_f32_off: gb[j][0].1,
                    eps: DEFAULT_EPS,
                    act_fp16: true,
                },
            )?;
            batch.barrier_compute();

            record_conv_or_wino_tc4(
                pipes,
                batch,
                slab,
                src,
                h,
                dummy,
                &blk.convs1[j],
                t_len,
                pad1,
                dil,
                true,
                wino_ctx,
                Some(blk.alpha1[j]),
                None,
            )?;
            batch.barrier_compute();

            pipes.record_adain_stats_tc4(
                batch,
                &h.buf,
                gb_buf,
                wc.stats_buf,
                dummy,
                AdainStatsTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: gb[j][1].0,
                    b_f32_off: gb[j][1].1,
                    eps: DEFAULT_EPS,
                    act_fp16: true,
                },
            )?;
            batch.barrier_compute();

            record_conv_or_wino_tc4(
                pipes,
                batch,
                slab,
                h,
                dst,
                dummy,
                &blk.convs2[j],
                t_len,
                pad2,
                1,
                true,
                wino_ctx,
                Some(blk.alpha2[j]),
                Some((src, 1.0)),
            )?;
            batch.barrier_compute();
        } else {
            pipes.record_adain_tc4(
                batch,
                &src.buf,
                gb_buf,
                &slab.p_buf,
                &xt.buf,
                dummy,
                AdainTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: gb[j][0].0,
                    b_f32_off: gb[j][0].1,
                    a_f32_off: blk.alpha1[j],
                    mode: AdainMode::Snake,
                    eps: DEFAULT_EPS,
                    leaky_alpha: 0.0,
                    act_fp16,
                },
            )?;
            batch.barrier_compute();

            record_conv_or_wino_tc4(
                pipes,
                batch,
                slab,
                xt,
                h,
                dummy,
                &blk.convs1[j],
                t_len,
                pad1,
                dil,
                act_fp16,
                wino_ctx,
                None,
                None,
            )?;
            batch.barrier_compute();

            pipes.record_adain_tc4(
                batch,
                &h.buf,
                gb_buf,
                &slab.p_buf,
                &xt.buf,
                dummy,
                AdainTc4Args {
                    c4_cnt: c4,
                    t_len: t_len as u32,
                    g_f32_off: gb[j][1].0,
                    b_f32_off: gb[j][1].1,
                    a_f32_off: blk.alpha2[j],
                    mode: AdainMode::Snake,
                    eps: DEFAULT_EPS,
                    leaky_alpha: 0.0,
                    act_fp16,
                },
            )?;
            batch.barrier_compute();

            record_conv_or_wino_tc4(
                pipes,
                batch,
                slab,
                xt,
                h,
                dummy,
                &blk.convs2[j],
                t_len,
                pad2,
                1,
                act_fp16,
                wino_ctx,
                None,
                None,
            )?;
            batch.barrier_compute();

            pipes.record_elem_tc4(
                batch,
                &src.buf,
                &h.buf,
                dummy,
                &dst.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: n_c4,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 1.0,
                    param1: 0.0,
                    act_fp16,
                },
            )?;
            batch.barrier_compute();
        }
    }
    Ok(())
}

/// Owns the Vulkan context, compiled pipelines, weight slabs, and persistent workspace,
/// guaranteeing all buffers, views, and pipelines are destroyed strictly before `VkContext` drops.
struct GpuVkHandles {
    ctx: VkContext,
    pipes: Option<VkComputePipelines>,
    front_slab: Option<WeightSlab>,
    prosody_slab: Option<WeightSlab>,
    decode_slab: Option<WeightSlab>,
    gen_slab: Option<WeightSlab>,
    wino_slab: Option<WeightSlab>,
    wino_mat_f44: Option<VkBufferAlloc>,
    wino_mat_f63: Option<VkBufferAlloc>,
    har_lin_wb: Option<VkBufferAlloc>,
    workspace: Mutex<GpuWorkspace>,
}

impl Drop for GpuVkHandles {
    fn drop(&mut self) {
        self.workspace
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .free_all(&self.ctx);
        if let Some(b) = self.har_lin_wb.take() {
            self.ctx.free_buffer(b);
        }
        if let Some(b) = self.wino_mat_f63.take() {
            self.ctx.free_buffer(b);
        }
        if let Some(b) = self.wino_mat_f44.take() {
            self.ctx.free_buffer(b);
        }
        if let Some(s) = self.wino_slab.take() {
            s.free(&self.ctx);
        }
        if let Some(s) = self.gen_slab.take() {
            s.free(&self.ctx);
        }
        if let Some(s) = self.decode_slab.take() {
            s.free(&self.ctx);
        }
        if let Some(s) = self.prosody_slab.take() {
            s.free(&self.ctx);
        }
        if let Some(s) = self.front_slab.take() {
            s.free(&self.ctx);
        }
        if let Some(p) = self.pipes.take() {
            p.destroy(&self.ctx);
        }
    }
}

/// Precomputed CPU-side AdaIN `(gamma, beta)` offsets and packed slab for one `style_dec`.
struct PrecomputedDecGb {
    gb_all: Vec<f32>,
    enc_gb: ((u32, u32), (u32, u32)),
    dec_gb: [((u32, u32), (u32, u32)); 4],
    nr_gb: [[[(u32, u32); 2]; 3]; 2],
    rb_gb: [[[(u32, u32); 2]; 3]; 6],
}

const DEC_GB_CACHE_CAP: usize = 8;
type DecGbCache = Vec<([u32; KOKORO_STYLE_DIM], Arc<PrecomputedDecGb>)>;

fn style_dec_key(style_dec: &[f32]) -> Option<[u32; KOKORO_STYLE_DIM]> {
    if style_dec.len() != KOKORO_STYLE_DIM {
        return None;
    }
    let mut key = [0u32; KOKORO_STYLE_DIM];
    for (dst, &v) in key.iter_mut().zip(style_dec.iter()) {
        *dst = v.to_bits();
    }
    Some(key)
}

/// Vulkan GPU implementation of [`KokoroStageRunner`].
pub struct GpuStageRunner {
    vk: GpuVkHandles,
    front: GpuFrontRefs,
    prosody_refs: GpuProsodyRefs,
    decode: GpuDecodeRefs,
    generator: GpuGenRefs,
    act_fp16: bool,
    use_winograd: bool,
    use_merge_frontend: bool,
    use_merge_decoder: bool,
    use_gpu_har: bool,
    use_gpu_istft: bool,
    dec_gb_cache: Mutex<DecGbCache>,
    slab_bytes: [usize; 3],
    prosody_slab_bytes: usize,
    wino_slab_bytes: usize,
    run_lock: Mutex<()>,

    pool: CpuPool,
    stft_plan: StftPlan,
    assets: KokoroAssets,
    bert_token_embd: Vec<f32>,
    bert_position_embd: Vec<f32>,
    bert_token_embd_norm: LayerNormWeights,
    bert_layer_norm_eps: f32,
    text_embedding: Vec<f32>,
    prosody_cpu: GpuProsodyCpu,
    f0_conv: Conv1dWeights,
    n_conv: Conv1dWeights,
    m_source_weight: Vec<f32>,
    m_source_bias: f32,
    adain: CpuAdaInState,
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

#[allow(clippy::too_many_arguments)]
fn eval_linear_v3_gpu(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    slab: &WeightSlab,
    ws: &mut GpuWorkspace,
    x: &[f32],
    m: usize,
    w: GpuLinearV3,
    out: &mut [f32],
) -> SirenResult<()> {
    if m == 0 {
        return Ok(());
    }
    let in_dim = w.w.c_in as usize;
    let out_dim = w.w.c_out as usize;
    let x_bytes = f32_bytes(m * in_dim)?;
    let y_bytes = f32_bytes(m * out_dim)?;
    ensure_dummy(ctx, &mut ws.dummy)?;
    ensure_dummy_u32(ctx, &mut ws.dummy_u32)?;
    ensure_plain_slot(ctx, &mut ws.xfer_in0, x_bytes, true)?;
    ensure_plain_slot(ctx, &mut ws.xfer_out0, y_bytes, true)?;
    ensure_ws_slot(ctx, &mut ws.lstm_x, x_bytes, false, true, false)?;
    ensure_ws_slot(ctx, &mut ws.lstm_y, y_bytes, false, false, false)?;

    let dummy = plain_ref(&ws.dummy);
    let dummy_u32 = ws_ref(&ws.dummy_u32);
    let xfer_in = plain_ref(&ws.xfer_in0);
    let xfer_out = plain_ref(&ws.xfer_out0);
    let x_slot = ws_ref(&ws.lstm_x);
    let y_slot = ws_ref(&ws.lstm_y);
    ctx.upload_f32_into(xfer_in, &x[..m * in_dim])?;

    let mut batch = ctx.begin_batch_labeled("gpu_prosody")?;
    batch.copy_buffer(xfer_in, 0, &x_slot.buf, 0, x_bytes as u64)?;
    batch.barrier_transfer_to_compute();
    pipes.record_gemm_v3(
        &mut batch,
        slab_w_view_u32(slab),
        x_slot.view(false),
        dummy_u32.view_u32(),
        &slab.p_buf,
        &y_slot.buf,
        dummy,
        GemmV3Args {
            m: m as u32,
            w_ref: w.w,
            b_f32_off: Some(w.b.f32_off),
            flags: 0,
        },
    )?;
    batch.barrier_compute_to_transfer();
    batch.copy_buffer(&y_slot.buf, 0, xfer_out, 0, y_bytes as u64)?;
    batch.submit_and_wait()?;

    let got = ctx.download_f32(xfer_out, m * out_dim)?;
    out[..m * out_dim].copy_from_slice(&got);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_bilstm_gpu(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    slab: &WeightSlab,
    ws: &mut GpuWorkspace,
    x: &[f32],
    t_len: usize,
    w: GpuBiLstm,
    out: &mut [f32],
) -> SirenResult<()> {
    if t_len == 0 {
        return Ok(());
    }
    let h = w.w_hh.h_dim as usize;
    let x_bytes = f32_bytes(t_len * w.d_in)?;
    let gates_bytes = f32_bytes(t_len * 2 * 4 * h)?;
    let y_bytes = f32_bytes(t_len * 2 * h)?;
    ensure_dummy(ctx, &mut ws.dummy)?;
    ensure_dummy_u32(ctx, &mut ws.dummy_u32)?;
    ensure_plain_slot(ctx, &mut ws.xfer_in0, x_bytes, true)?;
    ensure_plain_slot(ctx, &mut ws.xfer_out0, y_bytes, true)?;
    ensure_ws_slot(ctx, &mut ws.lstm_x, x_bytes, false, true, false)?;
    ensure_plain_slot(ctx, &mut ws.lstm_gates, gates_bytes, false)?;
    ensure_ws_slot(ctx, &mut ws.lstm_y, y_bytes, false, false, false)?;

    let dummy = plain_ref(&ws.dummy);
    let dummy_u32 = ws_ref(&ws.dummy_u32);
    let xfer_in = plain_ref(&ws.xfer_in0);
    let xfer_out = plain_ref(&ws.xfer_out0);
    let lstm_x = ws_ref(&ws.lstm_x);
    let lstm_gates = plain_ref(&ws.lstm_gates);
    let lstm_y = ws_ref(&ws.lstm_y);
    ctx.upload_f32_into(xfer_in, &x[..t_len * w.d_in])?;

    let mut batch = ctx.begin_batch_labeled("gpu_prosody")?;
    batch.copy_buffer(xfer_in, 0, &lstm_x.buf, 0, x_bytes as u64)?;
    batch.barrier_transfer_to_compute();
    pipes.record_gemm_v3(
        &mut batch,
        slab_w_view_u32(slab),
        lstm_x.view(false),
        dummy_u32.view_u32(),
        &slab.p_buf,
        lstm_gates,
        dummy,
        GemmV3Args {
            m: t_len as u32,
            w_ref: w.w_ih,
            b_f32_off: Some(w.b_ih.f32_off),
            flags: 0,
        },
    )?;
    batch.barrier_compute();
    pipes.record_bilstm_gpu(
        &mut batch,
        slab_w_view_u32(slab),
        lstm_gates,
        &lstm_y.buf,
        t_len as u32,
        w.w_hh,
    )?;
    batch.barrier_compute_to_transfer();
    batch.copy_buffer(&lstm_y.buf, 0, xfer_out, 0, y_bytes as u64)?;
    batch.submit_and_wait()?;

    let got = ctx.download_f32(xfer_out, t_len * 2 * h)?;
    out[..t_len * 2 * h].copy_from_slice(&got);
    Ok(())
}

/// Runs a BiLSTM followed immediately by a linear projection in one command batch,
/// reusing `lstm_gates` as the projection output buffer.
#[allow(clippy::too_many_arguments)]
fn eval_bilstm_then_linear_gpu(
    ctx: &VkContext,
    pipes: &VkComputePipelines,
    slab: &WeightSlab,
    ws: &mut GpuWorkspace,
    x: &[f32],
    t_len: usize,
    w_lstm: GpuBiLstm,
    w_proj: GpuLinearV3,
    out: &mut [f32],
) -> SirenResult<()> {
    if t_len == 0 {
        return Ok(());
    }
    let h = w_lstm.w_hh.h_dim as usize;
    let proj_in = w_proj.w.c_in as usize;
    let proj_out = w_proj.w.c_out as usize;
    debug_assert_eq!(proj_in, 2 * h);
    let x_bytes = f32_bytes(t_len * w_lstm.d_in)?;
    let gates_bytes = f32_bytes(t_len * (2 * 4 * h).max(proj_out))?;
    let y_bytes = f32_bytes(t_len * 2 * h)?;
    let out_bytes = f32_bytes(t_len * proj_out)?;
    ensure_dummy(ctx, &mut ws.dummy)?;
    ensure_dummy_u32(ctx, &mut ws.dummy_u32)?;
    ensure_plain_slot(ctx, &mut ws.xfer_in0, x_bytes, true)?;
    ensure_plain_slot(ctx, &mut ws.xfer_out0, out_bytes, true)?;
    ensure_ws_slot(ctx, &mut ws.lstm_x, x_bytes, false, true, false)?;
    ensure_plain_slot(ctx, &mut ws.lstm_gates, gates_bytes, false)?;
    ensure_ws_slot(ctx, &mut ws.lstm_y, y_bytes, false, true, false)?;

    let dummy = plain_ref(&ws.dummy);
    let dummy_u32 = ws_ref(&ws.dummy_u32);
    let xfer_in = plain_ref(&ws.xfer_in0);
    let xfer_out = plain_ref(&ws.xfer_out0);
    let lstm_x = ws_ref(&ws.lstm_x);
    let lstm_gates = plain_ref(&ws.lstm_gates);
    let lstm_y = ws_ref(&ws.lstm_y);
    ctx.upload_f32_into(xfer_in, &x[..t_len * w_lstm.d_in])?;

    let mut batch = ctx.begin_batch_labeled("gpu_prosody")?;
    batch.copy_buffer(xfer_in, 0, &lstm_x.buf, 0, x_bytes as u64)?;
    batch.barrier_transfer_to_compute();
    pipes.record_gemm_v3(
        &mut batch,
        slab_w_view_u32(slab),
        lstm_x.view(false),
        dummy_u32.view_u32(),
        &slab.p_buf,
        lstm_gates,
        dummy,
        GemmV3Args {
            m: t_len as u32,
            w_ref: w_lstm.w_ih,
            b_f32_off: Some(w_lstm.b_ih.f32_off),
            flags: 0,
        },
    )?;
    batch.barrier_compute();
    pipes.record_bilstm_gpu(
        &mut batch,
        slab_w_view_u32(slab),
        lstm_gates,
        &lstm_y.buf,
        t_len as u32,
        w_lstm.w_hh,
    )?;
    batch.barrier_compute();
    pipes.record_gemm_v3(
        &mut batch,
        slab_w_view_u32(slab),
        lstm_y.view(false),
        dummy_u32.view_u32(),
        &slab.p_buf,
        lstm_gates,
        dummy,
        GemmV3Args {
            m: t_len as u32,
            w_ref: w_proj.w,
            b_f32_off: Some(w_proj.b.f32_off),
            flags: 0,
        },
    )?;
    batch.barrier_compute_to_transfer();
    batch.copy_buffer(lstm_gates, 0, xfer_out, 0, out_bytes as u64)?;
    batch.submit_and_wait()?;

    let got = ctx.download_f32(xfer_out, t_len * proj_out)?;
    out[..t_len * proj_out].copy_from_slice(&got);
    Ok(())
}

/// Pre-flight Vulkan capability and limit requirements for Kokoro GPU execution.
pub const KOKORO_VK_REQUIREMENTS: VkDeviceRequirements = VkDeviceRequirements {
    min_api_version: vk_make_api_version(0, 1, 2, 0),
    require_fp16_compute: true,
    require_16bit_storage: true,
    require_texel_rgba16f: true,
    require_texel_rgba32f: true,
    require_texel_rgba32u: true,
    min_storage_buffer_range: siren_vulkan::MAX_SLAB_BYTES as u32,
    min_texel_buffer_elements: (siren_vulkan::MAX_SLAB_BYTES / 8) as u32,
    min_compute_shared_memory: 16_384,
    min_compute_workgroup_invocations: 256,
    min_compute_workgroup_size: [256, 16, 1],
    min_compute_workgroup_count: [65_535, 65_535, 1],
    min_push_constants_size: 64,
};

fn init_vk_handles(vk_cfg: VkConfig) -> SirenResult<GpuVkHandles> {
    let timing_on = stage_timing::is_enabled();
    let t_ctx = timing_on.then(Instant::now);
    let ctx = VkContext::new(vk_cfg)?;
    if let Some(t0) = t_ctx {
        stage_timing::record("gpu_load_ctx", t0.elapsed().as_secs_f64() * 1000.0, 0.0, 1);
        let prio_code = match ctx.info.active_priority_mode {
            VkQueuePriorityMode::Low => 0,
            VkQueuePriorityMode::Default => 1,
            VkQueuePriorityMode::None => 2,
        };
        stage_timing::record("gpu_prio_mode", 0.0, 0.0, prio_code);
    }
    ctx.info.check_requirements(&KOKORO_VK_REQUIREMENTS)?;
    let pipes = VkComputePipelines::new(&ctx)?;
    if !pipes.has_direct_tc4() {
        pipes.destroy(&ctx);
        return Err(SirenError::hardware_failed(
            "vulkan: direct TC4 pipelines require FP16 compute and 16-bit storage",
        ));
    }
    if timing_on {
        stage_timing::record(
            "gpu_load_pipelines",
            pipes.build_ms,
            0.0,
            pipes.pipeline_count(),
        );
    }
    Ok(GpuVkHandles {
        ctx,
        pipes: Some(pipes),
        front_slab: None,
        prosody_slab: None,
        decode_slab: None,
        gen_slab: None,
        wino_slab: None,
        wino_mat_f44: None,
        wino_mat_f63: None,
        har_lin_wb: None,
        workspace: Mutex::new(GpuWorkspace::default()),
    })
}

impl GpuStageRunner {
    /// Loads Kokoro weights from `model_path` with FP32 activations (default).
    pub fn load_from_path(
        model_path: &Path,
        voice_ids: &[&str],
        vk_cfg: VkConfig,
        threads: usize,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_modes(model_path, voice_ids, vk_cfg, threads, None, false, false)
    }

    /// Loads Kokoro weights from `model_path` with an optional FP16 flag (FP32 activations).
    pub fn load_from_path_with_fp16(
        model_path: &Path,
        voice_ids: &[&str],
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_modes(
            model_path, voice_ids, vk_cfg, threads, use_fp16, false, false,
        )
    }

    /// Loads Kokoro weights with explicit decoder activation precision (Winograd off).
    pub fn load_from_path_with_options(
        model_path: &Path,
        voice_ids: &[&str],
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
        act_fp16: bool,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_modes(
            model_path, voice_ids, vk_cfg, threads, use_fp16, act_fp16, false,
        )
    }

    /// Streams Kokoro weights directly from GGUF into direct-layout GPU slabs without
    /// materializing a full CPU `KokoroWeights` copy in RAM.
    ///
    /// Accumulation is always FP32 (`ACC_FP16 = 0`). BERT, TextCNN, Prosody/BiLSTM, and F0N
    /// activations are always FP32; `act_fp16` controls only Decoder/Generator activations.
    /// Winograd is enabled only when `act_fp16 && use_winograd`.
    pub fn load_from_path_with_modes(
        model_path: &Path,
        voice_ids: &[&str],
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
        act_fp16: bool,
        use_winograd: bool,
    ) -> SirenResult<Self> {
        if use_fp16 == Some(false) || !vk_cfg.prefer_fp16 {
            return Err(SirenError::invalid_use(
                "kokoro gpu: direct TC4 kernels require FP16 weights (with FP32 accumulation); use --gpu-act-f32 for FP32 activations",
            ));
        }
        let eff_winograd = act_fp16 && use_winograd;
        let timing_on = stage_timing::is_enabled();
        let t_gguf = timing_on.then(Instant::now);
        let mut gguf = GgufStream::open(model_path)?;
        KokoroWeights::check_stream(&gguf, voice_ids)?;
        let (bert_layer_norm_eps, sample_rate, default_voice, voice_names, vocab_map) =
            validate_metadata(&gguf)?;
        for &v in voice_ids {
            if !voice_names.iter().any(|name| name == v) {
                return Err(SirenError::model_invalid(format!(
                    "kokoro: package voice '{v}' is missing from model weights"
                )));
            }
        }
        if let Some(t0) = t_gguf {
            stage_timing::record(
                "gpu_load_gguf",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                voice_names.len(),
            );
        }

        let mut vk = init_vk_handles(vk_cfg)?;
        let t_slabs = timing_on.then(Instant::now);
        let mut w_scratch = Vec::new();
        let mut b_scratch = Vec::new();
        let mut raw_scratch = Vec::new();

        // Slab 0: BERT (128-bit gemm_v3) + TextCNN + F0N.
        let mut front_sb = WeightSlabBuilder::new();
        let bert = GpuBertRefs {
            token_embd_proj: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "token_embd_proj",
                KOKORO_TOK_EMBD_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            attn_q: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.attn_q",
                KOKORO_EMBD_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            attn_k: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.attn_k",
                KOKORO_EMBD_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            attn_v: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.attn_v",
                KOKORO_EMBD_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            attn_output: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.attn_output",
                KOKORO_EMBD_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            attn_output_norm: push_layer_norm_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.attn_output_norm.weight",
                "blk.0.attn_output_norm.bias",
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            ffn_up: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.ffn_up",
                KOKORO_EMBD_DIM,
                KOKORO_FFN_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            ffn_down: push_linear_v3_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.ffn_down",
                KOKORO_FFN_DIM,
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            layer_output_norm: push_layer_norm_stream(
                &mut front_sb,
                &mut gguf,
                "blk.0.layer_output_norm.weight",
                "blk.0.layer_output_norm.bias",
                KOKORO_EMBD_DIM,
                &mut w_scratch,
                &mut b_scratch,
            )?,
        };
        let mut push_cnn = |i: usize| -> SirenResult<GpuTextCnnLayer> {
            let p = format!("a.gen.text.cnn.{i}");
            let conv = push_conv1d_stream(
                &mut front_sb,
                &mut gguf,
                &format!("{p}.0"),
                512,
                512,
                5,
                true,
                &mut w_scratch,
                &mut b_scratch,
            )?;
            let norm = push_layer_norm_stream(
                &mut front_sb,
                &mut gguf,
                &format!("{p}.1.gamma"),
                &format!("{p}.1.beta"),
                512,
                &mut w_scratch,
                &mut b_scratch,
            )?;
            Ok(GpuTextCnnLayer { conv, norm })
        };
        let cnn = [push_cnn(0)?, push_cnn(1)?, push_cnn(2)?];
        let f0_blocks = [
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.F0.0",
                512,
                512,
                false,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.F0.1",
                512,
                256,
                true,
                true,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.F0.2",
                256,
                256,
                false,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
        ];
        let f0_proj = push_conv1d_stream(
            &mut front_sb,
            &mut gguf,
            "a.gen.pred.F0_proj",
            256,
            1,
            1,
            true,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let n_blocks = [
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.N.0",
                512,
                512,
                false,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.N.1",
                512,
                256,
                true,
                true,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut front_sb,
                &mut gguf,
                "a.gen.pred.N.2",
                256,
                256,
                false,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
        ];
        let n_proj = push_conv1d_stream(
            &mut front_sb,
            &mut gguf,
            "a.gen.pred.N_proj",
            256,
            1,
            1,
            true,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let front_bytes = front_sb.f16_bytes() + front_sb.f32_bytes();
        vk.front_slab = Some(front_sb.upload(&vk.ctx)?);
        drop(front_sb);

        // Slab 1: encode + asr_res + decode[0..2].
        let mut dec_sb = WeightSlabBuilder::new();
        let dec_encode = push_adain_resblk_stream(
            &mut dec_sb,
            &mut gguf,
            "a.gen.dec.encode",
            514,
            1024,
            true,
            false,
            &mut w_scratch,
            &mut b_scratch,
            &mut raw_scratch,
        )?;
        let dec_asr_res = push_conv1d_stream(
            &mut dec_sb,
            &mut gguf,
            "a.gen.dec.asr_res.0",
            512,
            64,
            1,
            true,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let dec_012 = [
            push_adain_resblk_stream(
                &mut dec_sb,
                &mut gguf,
                "a.gen.dec.decode.0",
                1090,
                1024,
                true,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut dec_sb,
                &mut gguf,
                "a.gen.dec.decode.1",
                1090,
                1024,
                true,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
            push_adain_resblk_stream(
                &mut dec_sb,
                &mut gguf,
                "a.gen.dec.decode.2",
                1090,
                1024,
                true,
                false,
                &mut w_scratch,
                &mut b_scratch,
                &mut raw_scratch,
            )?,
        ];
        let decode_bytes = dec_sb.f16_bytes() + dec_sb.f32_bytes();
        vk.decode_slab = Some(dec_sb.upload(&vk.ctx)?);
        drop(dec_sb);

        // Slab 2: decode[3] + ups[0..1] + noise_convs + noise_res + conv_post
        // (and resblocks[0..5] direct texel when Winograd is disabled).
        let mut gen_sb = WeightSlabBuilder::new();
        let decode3 = push_adain_resblk_stream(
            &mut gen_sb,
            &mut gguf,
            "a.gen.dec.decode.3",
            1090,
            512,
            true,
            true,
            &mut w_scratch,
            &mut b_scratch,
            &mut raw_scratch,
        )?;
        let g = "a.gen.dec.generator";
        let up0 = push_conv_t1d_u128_stream(
            &mut gen_sb,
            &mut gguf,
            &format!("{g}.ups.0"),
            512,
            256,
            20,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let up1 = push_conv_t1d_stream(
            &mut gen_sb,
            &mut gguf,
            &format!("{g}.ups.1"),
            256,
            128,
            12,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let noise_convs = [
            push_conv1d_stream(
                &mut gen_sb,
                &mut gguf,
                &format!("{g}.noise_convs.0"),
                KOKORO_STFT_CHANNELS,
                256,
                12,
                true,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_conv1d_stream(
                &mut gen_sb,
                &mut gguf,
                &format!("{g}.noise_convs.1"),
                KOKORO_STFT_CHANNELS,
                128,
                1,
                true,
                &mut w_scratch,
                &mut b_scratch,
            )?,
        ];
        let mut wino_sb_opt = eff_winograd.then(WeightSlabBuilder::new);
        let rb_sb: &mut WeightSlabBuilder = match wino_sb_opt.as_mut() {
            Some(wsb) => wsb,
            None => &mut gen_sb,
        };
        let noise_res = [
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.noise_res.0"),
                256,
                7,
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.noise_res.1"),
                128,
                11,
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
        ];
        let resblocks = [
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.0"),
                256,
                GEN_RESBLOCK_KERNELS[0],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.1"),
                256,
                GEN_RESBLOCK_KERNELS[1],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.2"),
                256,
                GEN_RESBLOCK_KERNELS[2],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.3"),
                128,
                GEN_RESBLOCK_KERNELS[0],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.4"),
                128,
                GEN_RESBLOCK_KERNELS[1],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
            push_gen_resblk_stream(
                rb_sb,
                &mut gguf,
                &format!("{g}.resblocks.5"),
                128,
                GEN_RESBLOCK_KERNELS[2],
                eff_winograd,
                &mut w_scratch,
                &mut b_scratch,
            )?,
        ];
        let conv_post = push_conv1d_stream(
            &mut gen_sb,
            &mut gguf,
            &format!("{g}.conv_post"),
            128,
            KOKORO_STFT_CHANNELS,
            7,
            true,
            &mut w_scratch,
            &mut b_scratch,
        )?;
        let gen_bytes = gen_sb.f16_bytes() + gen_sb.f32_bytes();
        vk.gen_slab = Some(gen_sb.upload(&vk.ctx)?);
        drop(gen_sb);
        let wino_slab_bytes = if let Some(wsb) = wino_sb_opt {
            let b = wsb.f16_bytes() + wsb.f32_bytes();
            vk.wino_slab = Some(wsb.upload(&vk.ctx)?);
            vk.wino_mat_f44 = Some(vk.ctx.upload_f32(&winograd_f44_mats().shader_buf)?);
            vk.wino_mat_f63 = Some(vk.ctx.upload_f32(&winograd_f63_mats().shader_buf)?);
            b
        } else {
            0
        };
        drop(w_scratch);
        drop(b_scratch);
        drop(raw_scratch);

        // Prosody slab: bert_enc, duration_proj, and all 6 BiLSTMs packed on GPU (128-bit gemm_v3 + bilstm_gpu).
        let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
        let mut prosody_w_scratch = Vec::new();
        let mut prosody_b_scratch = Vec::new();
        let mut prosody_sb = WeightSlabBuilder::new();
        let prosody_refs = GpuProsodyRefs {
            bert_enc: push_linear_v3_stream(
                &mut prosody_sb,
                &mut gguf,
                "a.gen.bert_enc",
                KOKORO_EMBD_DIM,
                KOKORO_HIDDEN_DIM,
                &mut prosody_w_scratch,
                &mut prosody_b_scratch,
            )?,
            text_lstm: push_bilstm_stream(&mut prosody_sb, &mut gguf, "a.gen.text.lstm", 512, 256)?,
            dur_lstms: [
                push_bilstm_stream(
                    &mut prosody_sb,
                    &mut gguf,
                    "a.gen.pred.text_encoder.lstms.0",
                    n_cat,
                    256,
                )?,
                push_bilstm_stream(
                    &mut prosody_sb,
                    &mut gguf,
                    "a.gen.pred.text_encoder.lstms.2",
                    n_cat,
                    256,
                )?,
                push_bilstm_stream(
                    &mut prosody_sb,
                    &mut gguf,
                    "a.gen.pred.text_encoder.lstms.4",
                    n_cat,
                    256,
                )?,
            ],
            pred_lstm: push_bilstm_stream(
                &mut prosody_sb,
                &mut gguf,
                "a.gen.pred.lstm",
                n_cat,
                256,
            )?,
            duration_proj: push_linear_v3_pad_out_stream(
                &mut prosody_sb,
                &mut gguf,
                "a.gen.pred.duration_proj.linear_layer",
                KOKORO_HIDDEN_DIM,
                KOKORO_DURATION_BINS,
                &mut prosody_w_scratch,
                &mut prosody_b_scratch,
            )?,
            shared_lstm: push_bilstm_stream(
                &mut prosody_sb,
                &mut gguf,
                "a.gen.pred.shared",
                n_cat,
                256,
            )?,
        };
        drop(prosody_w_scratch);
        drop(prosody_b_scratch);
        let prosody_slab_bytes = prosody_sb.f16_bytes() + prosody_sb.f32_bytes();
        vk.prosody_slab = Some(prosody_sb.upload(&vk.ctx)?);
        drop(prosody_sb);

        if let Some(t0) = t_slabs {
            stage_timing::record(
                "gpu_load_slabs",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                front_bytes + decode_bytes + gen_bytes + wino_slab_bytes + prosody_slab_bytes,
            );
        }

        let bert_token_embd = read_tensor_f32_checked(
            &mut gguf,
            "token_embd.weight",
            &[KOKORO_EMBD_DIM as u64, KOKORO_VOCAB_SIZE as u64],
            false,
        )?;
        let bert_position_embd = read_tensor_f32_checked(
            &mut gguf,
            "position_embd.weight",
            &[KOKORO_TOK_EMBD_DIM as u64, KOKORO_CONTEXT_LEN as u64],
            false,
        )?;
        let bert_token_embd_norm =
            read_layer_norm_stream(&mut gguf, "token_embd_norm", KOKORO_TOK_EMBD_DIM)?;
        let text_embedding = read_tensor_f32_checked(
            &mut gguf,
            "a.gen.text.embedding.weight",
            &[KOKORO_HIDDEN_DIM as u64, KOKORO_VOCAB_SIZE as u64],
            false,
        )?;
        let prosody_cpu = GpuProsodyCpu {
            dur_norms: [
                AdaLayerNormWeights {
                    fc: read_linear_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.1.fc",
                        KOKORO_STYLE_DIM,
                        KOKORO_HIDDEN_DIM * 2,
                    )?,
                },
                AdaLayerNormWeights {
                    fc: read_linear_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.3.fc",
                        KOKORO_STYLE_DIM,
                        KOKORO_HIDDEN_DIM * 2,
                    )?,
                },
                AdaLayerNormWeights {
                    fc: read_linear_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.5.fc",
                        KOKORO_STYLE_DIM,
                        KOKORO_HIDDEN_DIM * 2,
                    )?,
                },
            ],
        };
        let f0_conv = read_conv1d_stream(&mut gguf, "a.gen.dec.F0_conv", 1, 1, 3, true)?;
        let n_conv = read_conv1d_stream(&mut gguf, "a.gen.dec.N_conv", 1, 1, 3, true)?;
        let (m_source_weight, m_source_bias) = read_m_source_stream(&mut gguf, g)?;
        let mut lin_wb = [0.0f32; 16];
        lin_wb[..KOKORO_N_HARM].copy_from_slice(&m_source_weight[..KOKORO_N_HARM]);
        lin_wb[KOKORO_N_HARM] = m_source_bias;
        vk.har_lin_wb = Some(vk.ctx.upload_f32(&lin_wb)?);

        let adain = CpuAdaInState {
            f0_adain: [
                read_adain_pair_stream(&mut gguf, "a.gen.pred.F0.0", 512, 512)?,
                read_adain_pair_stream(&mut gguf, "a.gen.pred.F0.1", 512, 256)?,
                read_adain_pair_stream(&mut gguf, "a.gen.pred.F0.2", 256, 256)?,
            ],
            n_adain: [
                read_adain_pair_stream(&mut gguf, "a.gen.pred.N.0", 512, 512)?,
                read_adain_pair_stream(&mut gguf, "a.gen.pred.N.1", 512, 256)?,
                read_adain_pair_stream(&mut gguf, "a.gen.pred.N.2", 256, 256)?,
            ],
            encode_adain: read_adain_pair_stream(&mut gguf, "a.gen.dec.encode", 514, 1024)?,
            decode_adain: [
                read_adain_pair_stream(&mut gguf, "a.gen.dec.decode.0", 1090, 1024)?,
                read_adain_pair_stream(&mut gguf, "a.gen.dec.decode.1", 1090, 1024)?,
                read_adain_pair_stream(&mut gguf, "a.gen.dec.decode.2", 1090, 1024)?,
                read_adain_pair_stream(&mut gguf, "a.gen.dec.decode.3", 1090, 512)?,
            ],
            noise_res_adain: [
                read_gen_adain_stream(&mut gguf, &format!("{g}.noise_res.0"), 256)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.noise_res.1"), 128)?,
            ],
            resblock_adain: [
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.0"), 256)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.1"), 256)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.2"), 256)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.3"), 128)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.4"), 128)?,
                read_gen_adain_stream(&mut gguf, &format!("{g}.resblocks.5"), 128)?,
            ],
        };

        let voice_refs: Vec<&str> = voice_names.iter().map(String::as_str).collect();
        let voices = load_voices_stream(&mut gguf, &voice_refs, &default_voice)?;
        gguf.shrink_scratch();

        Ok(Self {
            vk,
            front: GpuFrontRefs {
                bert,
                cnn,
                f0_blocks,
                f0_proj,
                n_blocks,
                n_proj,
            },
            prosody_refs,
            decode: GpuDecodeRefs {
                encode: dec_encode,
                asr_res: dec_asr_res,
                decode012: dec_012,
            },
            generator: GpuGenRefs {
                decode3,
                up0,
                up1,
                noise_convs,
                noise_res,
                resblocks,
                conv_post,
            },
            act_fp16,
            use_winograd: eff_winograd,
            use_merge_frontend: true,
            use_merge_decoder: true,
            use_gpu_har: false,
            use_gpu_istft: true,
            dec_gb_cache: Mutex::new(Vec::new()),
            slab_bytes: [front_bytes, decode_bytes, gen_bytes],
            prosody_slab_bytes,
            wino_slab_bytes,
            run_lock: Mutex::new(()),
            pool: CpuPool::new(threads.clamp(1, 8)),
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
            assets: KokoroAssets {
                sample_rate,
                default_voice,
                voice_names,
                voices,
                vocab_map,
            },
            bert_token_embd,
            bert_position_embd,
            bert_token_embd_norm,
            bert_layer_norm_eps,
            text_embedding,
            prosody_cpu,
            f0_conv,
            n_conv,
            m_source_weight,
            m_source_bias,
            adain,
        })
    }

    /// Inserts externally loaded voice style tables into this runner's assets.
    pub fn insert_external_voices(&mut self, voices: Vec<(String, Vec<f32>)>) -> SirenResult<()> {
        for (id, table) in voices {
            self.assets.insert_voice(id, table)?;
        }
        Ok(())
    }

    /// Packs pre-loaded `KokoroWeights` into GPU slabs (FP32 activations, Winograd off).
    pub fn from_weights(
        weights: KokoroWeights,
        vk_cfg: VkConfig,
        threads: usize,
    ) -> SirenResult<Self> {
        Self::from_weights_with_modes(weights, vk_cfg, threads, None, false, false)
    }

    /// Packs pre-loaded `KokoroWeights` with an optional FP16 flag (FP32 activations).
    pub fn from_weights_with_fp16(
        weights: KokoroWeights,
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
    ) -> SirenResult<Self> {
        Self::from_weights_with_modes(weights, vk_cfg, threads, use_fp16, false, false)
    }

    /// Packs pre-loaded `KokoroWeights` with explicit decoder activation precision (Winograd off).
    pub fn from_weights_with_options(
        weights: KokoroWeights,
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
        act_fp16: bool,
    ) -> SirenResult<Self> {
        Self::from_weights_with_modes(weights, vk_cfg, threads, use_fp16, act_fp16, false)
    }

    /// Packs pre-loaded `KokoroWeights` into direct-layout GPU slabs with explicit decoder
    /// activation precision and Winograd toggle.
    pub fn from_weights_with_modes(
        weights: KokoroWeights,
        vk_cfg: VkConfig,
        threads: usize,
        use_fp16: Option<bool>,
        act_fp16: bool,
        use_winograd: bool,
    ) -> SirenResult<Self> {
        if use_fp16 == Some(false) || !vk_cfg.prefer_fp16 {
            return Err(SirenError::invalid_use(
                "kokoro gpu: direct TC4 kernels require FP16 weights (with FP32 accumulation); use --gpu-act-f32 for FP32 activations",
            ));
        }
        let eff_winograd = act_fp16 && use_winograd;
        let timing_on = stage_timing::is_enabled();
        let mut vk = init_vk_handles(vk_cfg)?;
        let t_slabs = timing_on.then(Instant::now);
        let mut scratch = Vec::new();

        // Slab 0: BERT (128-bit gemm_v3) + TextCNN + F0N.
        let mut front_sb = WeightSlabBuilder::new();
        let bert = GpuBertRefs {
            token_embd_proj: push_linear_v3(
                &mut front_sb,
                &weights.bert.token_embd_proj,
                &mut scratch,
            )?,
            attn_q: push_linear_v3(&mut front_sb, &weights.bert.attn_q, &mut scratch)?,
            attn_k: push_linear_v3(&mut front_sb, &weights.bert.attn_k, &mut scratch)?,
            attn_v: push_linear_v3(&mut front_sb, &weights.bert.attn_v, &mut scratch)?,
            attn_output: push_linear_v3(&mut front_sb, &weights.bert.attn_output, &mut scratch)?,
            attn_output_norm: push_layer_norm(&mut front_sb, &weights.bert.attn_output_norm)?,
            ffn_up: push_linear_v3(&mut front_sb, &weights.bert.ffn_up, &mut scratch)?,
            ffn_down: push_linear_v3(&mut front_sb, &weights.bert.ffn_down, &mut scratch)?,
            layer_output_norm: push_layer_norm(&mut front_sb, &weights.bert.layer_output_norm)?,
        };
        let cnn = [
            GpuTextCnnLayer {
                conv: push_conv1d(&mut front_sb, &weights.text.cnn[0].conv, &mut scratch)?,
                norm: push_layer_norm(&mut front_sb, &weights.text.cnn[0].norm)?,
            },
            GpuTextCnnLayer {
                conv: push_conv1d(&mut front_sb, &weights.text.cnn[1].conv, &mut scratch)?,
                norm: push_layer_norm(&mut front_sb, &weights.text.cnn[1].norm)?,
            },
            GpuTextCnnLayer {
                conv: push_conv1d(&mut front_sb, &weights.text.cnn[2].conv, &mut scratch)?,
                norm: push_layer_norm(&mut front_sb, &weights.text.cnn[2].norm)?,
            },
        ];
        let f0_blocks = [
            push_adain_resblk(&mut front_sb, &weights.f0n.f0_blocks[0], &mut scratch)?,
            push_adain_resblk(&mut front_sb, &weights.f0n.f0_blocks[1], &mut scratch)?,
            push_adain_resblk(&mut front_sb, &weights.f0n.f0_blocks[2], &mut scratch)?,
        ];
        let f0_proj = push_conv1d(&mut front_sb, &weights.f0n.f0_proj, &mut scratch)?;
        let n_blocks = [
            push_adain_resblk(&mut front_sb, &weights.f0n.n_blocks[0], &mut scratch)?,
            push_adain_resblk(&mut front_sb, &weights.f0n.n_blocks[1], &mut scratch)?,
            push_adain_resblk(&mut front_sb, &weights.f0n.n_blocks[2], &mut scratch)?,
        ];
        let n_proj = push_conv1d(&mut front_sb, &weights.f0n.n_proj, &mut scratch)?;
        let front_bytes = front_sb.f16_bytes() + front_sb.f32_bytes();
        vk.front_slab = Some(front_sb.upload(&vk.ctx)?);
        drop(front_sb);

        // Slab 1: encode + asr_res + decode[0..2].
        let mut dec_sb = WeightSlabBuilder::new();
        let dec_encode = push_adain_resblk(&mut dec_sb, &weights.decoder.encode, &mut scratch)?;
        let dec_asr_res = push_conv1d(&mut dec_sb, &weights.decoder.asr_res, &mut scratch)?;
        let dec_012 = [
            push_adain_resblk(&mut dec_sb, &weights.decoder.decode[0], &mut scratch)?,
            push_adain_resblk(&mut dec_sb, &weights.decoder.decode[1], &mut scratch)?,
            push_adain_resblk(&mut dec_sb, &weights.decoder.decode[2], &mut scratch)?,
        ];
        let decode_bytes = dec_sb.f16_bytes() + dec_sb.f32_bytes();
        vk.decode_slab = Some(dec_sb.upload(&vk.ctx)?);
        drop(dec_sb);

        // Slab 2: decode[3] + generator.
        let mut gen_sb = WeightSlabBuilder::new();
        let decode3 = push_adain_resblk(&mut gen_sb, &weights.decoder.decode[3], &mut scratch)?;
        let g = &weights.decoder.generator;
        let up0 = push_conv_t1d_u128(&mut gen_sb, &g.ups[0], &mut scratch)?;
        let up1 = push_conv_t1d(&mut gen_sb, &g.ups[1], &mut scratch)?;
        let noise_convs = [
            push_conv1d(&mut gen_sb, &g.noise_convs[0], &mut scratch)?,
            push_conv1d(&mut gen_sb, &g.noise_convs[1], &mut scratch)?,
        ];
        let mut wino_sb_opt = eff_winograd.then(WeightSlabBuilder::new);
        let rb_sb: &mut WeightSlabBuilder = match wino_sb_opt.as_mut() {
            Some(wsb) => wsb,
            None => &mut gen_sb,
        };
        let noise_res = [
            push_gen_resblk(rb_sb, &g.noise_res[0], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.noise_res[1], eff_winograd, &mut scratch)?,
        ];
        let resblocks = [
            push_gen_resblk(rb_sb, &g.resblocks[0], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.resblocks[1], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.resblocks[2], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.resblocks[3], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.resblocks[4], eff_winograd, &mut scratch)?,
            push_gen_resblk(rb_sb, &g.resblocks[5], eff_winograd, &mut scratch)?,
        ];
        let conv_post = push_conv1d(&mut gen_sb, &g.conv_post, &mut scratch)?;
        let gen_bytes = gen_sb.f16_bytes() + gen_sb.f32_bytes();
        vk.gen_slab = Some(gen_sb.upload(&vk.ctx)?);
        drop(gen_sb);
        let wino_slab_bytes = if let Some(wsb) = wino_sb_opt {
            let b = wsb.f16_bytes() + wsb.f32_bytes();
            vk.wino_slab = Some(wsb.upload(&vk.ctx)?);
            vk.wino_mat_f44 = Some(vk.ctx.upload_f32(&winograd_f44_mats().shader_buf)?);
            vk.wino_mat_f63 = Some(vk.ctx.upload_f32(&winograd_f63_mats().shader_buf)?);
            b
        } else {
            0
        };
        {
            let mut lin_wb = [0.0f32; 16];
            lin_wb[..KOKORO_N_HARM].copy_from_slice(&g.m_source_weight[..KOKORO_N_HARM]);
            lin_wb[KOKORO_N_HARM] = g.m_source_bias;
            vk.har_lin_wb = Some(vk.ctx.upload_f32(&lin_wb)?);
        }
        drop(scratch);

        // Prosody slab: bert_enc, duration_proj, and all 6 BiLSTMs.
        let mut prosody_scratch = Vec::new();
        let mut prosody_sb = WeightSlabBuilder::new();
        let prosody_refs = GpuProsodyRefs {
            bert_enc: push_linear_v3(
                &mut prosody_sb,
                &weights.prosody.bert_enc,
                &mut prosody_scratch,
            )?,
            text_lstm: push_bilstm(&mut prosody_sb, &weights.text.lstm)?,
            dur_lstms: [
                push_bilstm(&mut prosody_sb, &weights.prosody.dur_lstms[0])?,
                push_bilstm(&mut prosody_sb, &weights.prosody.dur_lstms[1])?,
                push_bilstm(&mut prosody_sb, &weights.prosody.dur_lstms[2])?,
            ],
            pred_lstm: push_bilstm(&mut prosody_sb, &weights.prosody.pred_lstm)?,
            duration_proj: push_linear_v3_pad_out(
                &mut prosody_sb,
                &weights.prosody.duration_proj,
                &mut prosody_scratch,
            )?,
            shared_lstm: push_bilstm(&mut prosody_sb, &weights.prosody.shared_lstm)?,
        };
        drop(prosody_scratch);
        let prosody_slab_bytes = prosody_sb.f16_bytes() + prosody_sb.f32_bytes();
        vk.prosody_slab = Some(prosody_sb.upload(&vk.ctx)?);
        drop(prosody_sb);

        if let Some(t0) = t_slabs {
            stage_timing::record(
                "gpu_load_slabs",
                t0.elapsed().as_secs_f64() * 1000.0,
                0.0,
                front_bytes + decode_bytes + gen_bytes + wino_slab_bytes + prosody_slab_bytes,
            );
        }

        let KokoroWeights {
            assets,
            bert: w_bert,
            text: w_text,
            prosody: w_prosody,
            f0n: w_f0n,
            decoder: w_dec,
        } = weights;
        let prosody_cpu = GpuProsodyCpu {
            dur_norms: w_prosody.dur_norms,
        };
        let [fb0, fb1, fb2] = w_f0n.f0_blocks;
        let [nb0, nb1, nb2] = w_f0n.n_blocks;
        let [db0, db1, db2, db3] = w_dec.decode;
        let [nr0, nr1] = w_dec.generator.noise_res;
        let [rb0, rb1, rb2, rb3, rb4, rb5] = w_dec.generator.resblocks;
        let pack_gen_adain = |blk: GenResBlockWeights| -> [AdaInWeights; 6] {
            let [a10, a11, a12] = blk.adain1;
            let [a20, a21, a22] = blk.adain2;
            [a10, a11, a12, a20, a21, a22]
        };

        Ok(Self {
            vk,
            front: GpuFrontRefs {
                bert,
                cnn,
                f0_blocks,
                f0_proj,
                n_blocks,
                n_proj,
            },
            prosody_refs,
            decode: GpuDecodeRefs {
                encode: dec_encode,
                asr_res: dec_asr_res,
                decode012: dec_012,
            },
            generator: GpuGenRefs {
                decode3,
                up0,
                up1,
                noise_convs,
                noise_res,
                resblocks,
                conv_post,
            },
            act_fp16,
            use_winograd: eff_winograd,
            use_merge_frontend: true,
            use_merge_decoder: true,
            use_gpu_har: false,
            use_gpu_istft: true,
            dec_gb_cache: Mutex::new(Vec::new()),
            slab_bytes: [front_bytes, decode_bytes, gen_bytes],
            prosody_slab_bytes,
            wino_slab_bytes,
            run_lock: Mutex::new(()),
            pool: CpuPool::new(threads.clamp(1, 8)),
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
            assets,
            bert_token_embd: w_bert.token_embd,
            bert_position_embd: w_bert.position_embd,
            bert_token_embd_norm: w_bert.token_embd_norm,
            bert_layer_norm_eps: w_bert.layer_norm_eps,
            text_embedding: w_text.embedding,
            prosody_cpu,
            f0_conv: w_dec.f0_conv,
            n_conv: w_dec.n_conv,
            m_source_weight: w_dec.generator.m_source_weight,
            m_source_bias: w_dec.generator.m_source_bias,
            adain: CpuAdaInState {
                f0_adain: [
                    [fb0.norm1, fb0.norm2],
                    [fb1.norm1, fb1.norm2],
                    [fb2.norm1, fb2.norm2],
                ],
                n_adain: [
                    [nb0.norm1, nb0.norm2],
                    [nb1.norm1, nb1.norm2],
                    [nb2.norm1, nb2.norm2],
                ],
                encode_adain: [w_dec.encode.norm1, w_dec.encode.norm2],
                decode_adain: [
                    [db0.norm1, db0.norm2],
                    [db1.norm1, db1.norm2],
                    [db2.norm1, db2.norm2],
                    [db3.norm1, db3.norm2],
                ],
                noise_res_adain: [pack_gen_adain(nr0), pack_gen_adain(nr1)],
                resblock_adain: [
                    pack_gen_adain(rb0),
                    pack_gen_adain(rb1),
                    pack_gen_adain(rb2),
                    pack_gen_adain(rb3),
                    pack_gen_adain(rb4),
                    pack_gen_adain(rb5),
                ],
            },
        })
    }

    pub fn ctx(&self) -> &VkContext {
        &self.vk.ctx
    }

    /// Returns `true`: Kokoro direct TC4 GPU kernels always store weights in FP16
    /// (with FP32 accumulation).
    pub fn use_fp16(&self) -> bool {
        true
    }

    /// Returns `true` when Decoder/Generator activations use FP16 (`f16vec4`).
    pub fn act_fp16(&self) -> bool {
        self.act_fp16
    }

    /// Returns `true` when 1D Winograd is active for Generator resblocks.
    pub fn use_winograd(&self) -> bool {
        self.use_winograd
    }

    /// Enables or disables merged 2-submit GPU frontend execution (default `true`).
    pub fn with_merge_frontend(mut self, enabled: bool) -> Self {
        self.use_merge_frontend = enabled;
        self
    }

    /// Returns `true` when merged 2-submit GPU frontend execution is active.
    pub fn use_merge_frontend(&self) -> bool {
        self.use_merge_frontend
    }

    /// Enables or disables merged 1-submit GPU decoder execution and off-path AdaIN
    /// style precomputation (default `true`).
    pub fn with_merge_decoder(mut self, enabled: bool) -> Self {
        self.use_merge_decoder = enabled;
        self
    }

    /// Returns `true` when merged 1-submit GPU decoder execution is active.
    pub fn use_merge_decoder(&self) -> bool {
        self.use_merge_decoder
    }

    /// Enables or disables GPU harmonic source generation fused into the decoder (default `false`).
    pub fn with_gpu_har(mut self, enabled: bool) -> Self {
        self.use_gpu_har = enabled;
        self
    }

    /// Returns `true` when GPU harmonic source generation is active.
    pub fn use_gpu_har(&self) -> bool {
        self.use_gpu_har
    }

    /// Enables or disables GPU inverse STFT fused into the decoder (default `true`).
    pub fn with_gpu_istft(mut self, enabled: bool) -> Self {
        self.use_gpu_istft = enabled;
        self
    }

    /// Returns `true` when GPU inverse STFT is active.
    pub fn use_gpu_istft(&self) -> bool {
        self.use_gpu_istft
    }

    fn compute_decoder_gb(&self, style_dec: &[f32]) -> PrecomputedDecGb {
        let mut gb_all = Vec::new();
        let enc_gb = eval_resblk_gb(&self.adain.encode_adain, style_dec, &mut gb_all);
        let dec_gb = [
            eval_resblk_gb(&self.adain.decode_adain[0], style_dec, &mut gb_all),
            eval_resblk_gb(&self.adain.decode_adain[1], style_dec, &mut gb_all),
            eval_resblk_gb(&self.adain.decode_adain[2], style_dec, &mut gb_all),
            eval_resblk_gb(&self.adain.decode_adain[3], style_dec, &mut gb_all),
        ];
        let nr_gb = [
            eval_gen_resblk_gb(&self.adain.noise_res_adain[0], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.noise_res_adain[1], style_dec, &mut gb_all),
        ];
        let rb_gb = [
            eval_gen_resblk_gb(&self.adain.resblock_adain[0], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.resblock_adain[1], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.resblock_adain[2], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.resblock_adain[3], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.resblock_adain[4], style_dec, &mut gb_all),
            eval_gen_resblk_gb(&self.adain.resblock_adain[5], style_dec, &mut gb_all),
        ];
        PrecomputedDecGb {
            gb_all,
            enc_gb,
            dec_gb,
            nr_gb,
            rb_gb,
        }
    }

    fn get_or_compute_decoder_gb(
        &self,
        style_dec: &[f32],
        record_miss_span: bool,
    ) -> Arc<PrecomputedDecGb> {
        let key = style_dec_key(style_dec);
        if let Some(ref k) = key {
            let cache = self
                .dec_gb_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((_, entry)) = cache.iter().find(|(ek, _)| ek == k) {
                return Arc::clone(entry);
            }
        }
        let t_prep = (record_miss_span && stage_timing::is_timeline_enabled())
            .then(stage_timing::timeline_now_ms);
        let computed = Arc::new(self.compute_decoder_gb(style_dec));
        if let Some(t0) = t_prep {
            stage_timing::record_span(
                "decoder_adain_gb_prep",
                "cpu_bg",
                t0,
                0.0,
                computed.gb_all.len(),
            );
        }
        if let Some(k) = key {
            let mut cache = self
                .dec_gb_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if !cache.iter().any(|(ek, _)| ek == &k) {
                if cache.len() >= DEC_GB_CACHE_CAP {
                    cache.remove(0);
                }
                cache.push((k, Arc::clone(&computed)));
            }
        }
        computed
    }

    fn run_frontend_merged_inner(
        &self,
        tokens: &[i32],
        style_pred: &[f32],
        speed: f32,
        max_frames: usize,
        should_abort: &dyn Fn() -> bool,
    ) -> SirenResult<FrontendMergedOutcome> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(SirenError::invalid_use(format!(
                "kokoro: invalid speed {speed} (must be finite and > 0)"
            )));
        }
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(FrontendMergedOutcome::Ready(FrontendOutput {
                durations: Vec::new(),
                n_frames: 0,
                asr: Vec::new(),
                f0: Vec::new(),
                n: Vec::new(),
            }));
        }
        if should_abort() {
            return Ok(FrontendMergedOutcome::Aborted);
        }

        // CPU prep before Submit 1: BERT emb + TextCNN x_tc + dur_norms[0..3] gb + style_pred.
        let eps = self.bert_layer_norm_eps;
        let mut emb = vec![0.0f32; n_tok * KOKORO_TOK_EMBD_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok_off = (tok as usize) * KOKORO_EMBD_DIM;
            let pos_off = t * KOKORO_TOK_EMBD_DIM;
            let dst = &mut emb[t * KOKORO_TOK_EMBD_DIM..(t + 1) * KOKORO_TOK_EMBD_DIM];
            for d in 0..KOKORO_TOK_EMBD_DIM {
                dst[d] = self.bert_token_embd[tok_off + d] + self.bert_position_embd[pos_off + d];
            }
        }
        layer_norm_inplace(
            &mut emb,
            Some(&self.bert_token_embd_norm.weight),
            Some(&self.bert_token_embd_norm.bias),
            n_tok,
            KOKORO_TOK_EMBD_DIM,
            eps,
        );

        let mut x_tc = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let src_off = (tok as usize) * KOKORO_HIDDEN_DIM;
            let dst_off = t * KOKORO_HIDDEN_DIM;
            x_tc[dst_off..dst_off + KOKORO_HIDDEN_DIM]
                .copy_from_slice(&self.text_embedding[src_off..src_off + KOKORO_HIDDEN_DIM]);
        }

        let gb_stride = KOKORO_HIDDEN_DIM * 2;
        let style_f32_off = 3 * gb_stride;
        let mut pros_gb_style = vec![0.0f32; style_f32_off + KOKORO_STYLE_DIM];
        let mut w_scratch = Vec::new();
        for il in 0..3 {
            let fc = &self.prosody_cpu.dur_norms[il].fc;
            linear_f32(
                &self.pool,
                style_pred,
                fc.weight.as_f32(&mut w_scratch),
                Some(&fc.bias),
                1,
                KOKORO_STYLE_DIM,
                gb_stride,
                &mut pros_gb_style[il * gb_stride..(il + 1) * gb_stride],
            );
        }
        pros_gb_style[style_f32_off..style_f32_off + KOKORO_STYLE_DIM].copy_from_slice(style_pred);

        let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
        let h_dim = 256usize;
        let dur_out_pad = self.prosody_refs.duration_proj.w.c_out as usize;
        let m = n_tok as u32;

        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let slab = self.front_slab()?;
        let p_slab = self.prosody_slab()?;
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // ---- Submit 1: BERT + bert_enc + 3x dur_lstm+ada_ln_concat + pred_lstm + duration_proj + TextCNN + text_lstm ----
        let (logits_pad, p1_packed) = {
            let _prof1 = StageProfileGuard::start(&self.vk.ctx, "gpu_frontend_p1");
            let emb_bytes = f32_bytes(n_tok * KOKORO_TOK_EMBD_DIM)?;
            let x_tc_bytes = f32_bytes(n_tok * KOKORO_HIDDEN_DIM)?;
            let gb_bytes = f32_bytes(pros_gb_style.len())?;
            let h_c4 = n_tok * (KOKORO_EMBD_DIM / 4);
            let logits_c4 = n_tok * dur_out_pad.div_ceil(4);
            let logits_bytes = f32_bytes(n_tok * dur_out_pad)?;
            let x_enc_elems = n_tok * n_cat;
            let x_enc_bytes = f32_bytes(x_enc_elems)?;
            let lstm_y_elems = n_tok * KOKORO_HIDDEN_DIM;
            let lstm_y_bytes = f32_bytes(lstm_y_elems)?;
            let gates_bytes = f32_bytes(n_tok * 2 * 4 * h_dim)?;
            let p1_out_elems = x_enc_elems + lstm_y_elems;
            let p1_out_bytes = f32_bytes(p1_out_elems)?;

            ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
            ensure_dummy_u32(&self.vk.ctx, &mut ws.dummy_u32)?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_in0, emb_bytes, true)?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_in1, x_tc_bytes, true)?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.gb_buf, gb_bytes, true)?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_out0, logits_bytes, true)?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_out1, p1_out_bytes, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.b_hidden, h_c4, false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.b_hidden_next, h_c4, false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.s_a, h_c4, false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, h_c4, false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.s_c, h_c4.max(logits_c4), false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.s_d, h_c4, false, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.s_e, h_c4, false, true)?;
            ensure_tc4_slot(
                &self.vk.ctx,
                &mut ws.s_f,
                n_tok * (KOKORO_FFN_DIM / 4),
                false,
                true,
            )?;
            ensure_plain_slot(&self.vk.ctx, &mut ws.lstm_gates, gates_bytes, false)?;
            ensure_ws_slot(
                &self.vk.ctx,
                &mut ws.lstm_y,
                lstm_y_bytes,
                false,
                true,
                false,
            )?;

            let dummy = plain_ref(&ws.dummy);
            let dummy_u32 = ws_ref(&ws.dummy_u32);
            let emb_buf = plain_ref(&ws.xfer_in0);
            let x_tc_buf = plain_ref(&ws.xfer_in1);
            let gb_buf = plain_ref(&ws.gb_buf);
            let logits_out = plain_ref(&ws.xfer_out0);
            let p1_out = plain_ref(&ws.xfer_out1);
            let hidden = ws_ref(&ws.b_hidden);
            let hidden_next = ws_ref(&ws.b_hidden_next);
            let q = ws_ref(&ws.s_a);
            let k = ws_ref(&ws.s_b);
            let v = ws_ref(&ws.s_c);
            let attn = ws_ref(&ws.s_d);
            let proj = ws_ref(&ws.s_e);
            let ffn_mid = ws_ref(&ws.s_f);
            let lstm_gates = plain_ref(&ws.lstm_gates);
            let lstm_y = ws_ref(&ws.lstm_y);

            self.vk.ctx.upload_f32_into(emb_buf, &emb)?;
            self.vk.ctx.upload_f32_into(x_tc_buf, &x_tc)?;
            self.vk.ctx.upload_f32_into(gb_buf, &pros_gb_style)?;

            let b = &self.front.bert;
            let w_view_u32 = slab_w_view_u32(slab);
            let pw_view_u32 = slab_w_view_u32(p_slab);
            let d_u32_view = dummy_u32.view_u32();

            let mut batch = self.vk.ctx.begin_batch_labeled("gpu_frontend_p1")?;
            batch.barrier_transfer_to_compute();

            // 1. Full BERT (12 layers) -> hidden ([n_tok, 768] F32)
            pipes.record_elem_tc4(
                &mut batch,
                dummy,
                dummy,
                emb_buf,
                &q.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::TcToTc4,
                    n: m * (KOKORO_TOK_EMBD_DIM as u32 / 4),
                    d0: KOKORO_TOK_EMBD_DIM as u32,
                    d1: (KOKORO_TOK_EMBD_DIM / 4) as u32,
                    d2: 0,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                    act_fp16: false,
                },
            )?;
            batch.barrier_compute();

            pipes.record_gemm_v3(
                &mut batch,
                w_view_u32,
                q.view(false),
                d_u32_view,
                &slab.p_buf,
                &hidden.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: b.token_embd_proj.w,
                    b_f32_off: Some(b.token_embd_proj.b.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            for _ in 0..KOKORO_N_LAYERS {
                for (lin, dst) in [(b.attn_q, q), (b.attn_k, k), (b.attn_v, v)] {
                    pipes.record_gemm_v3(
                        &mut batch,
                        w_view_u32,
                        hidden.view(false),
                        d_u32_view,
                        &slab.p_buf,
                        &dst.buf,
                        dummy,
                        GemmV3Args {
                            m,
                            w_ref: lin.w,
                            b_f32_off: Some(lin.b.f32_off),
                            flags: 0,
                        },
                    )?;
                }
                batch.barrier_compute();

                pipes.record_bidir_attn(
                    &mut batch,
                    &q.buf,
                    &k.buf,
                    &v.buf,
                    &attn.buf,
                    m,
                    KOKORO_N_HEADS as u32,
                    KOKORO_HEAD_DIM as u32,
                )?;
                batch.barrier_compute();

                pipes.record_gemm_v3(
                    &mut batch,
                    w_view_u32,
                    attn.view(false),
                    d_u32_view,
                    &slab.p_buf,
                    &proj.buf,
                    dummy,
                    GemmV3Args {
                        m,
                        w_ref: b.attn_output.w,
                        b_f32_off: Some(b.attn_output.b.f32_off),
                        flags: 0,
                    },
                )?;
                batch.barrier_compute();

                pipes.record_layernorm(
                    &mut batch,
                    &proj.buf,
                    &hidden.buf,
                    &slab.p_buf,
                    &hidden_next.buf,
                    LayerNormArgs {
                        rows: m,
                        cols: KOKORO_EMBD_DIM as u32,
                        w_f32_off: b.attn_output_norm.w.f32_off,
                        b_f32_off: b.attn_output_norm.b.f32_off,
                        flags: LN_FLAG_ADD_RES | LN_FLAG_WEIGHT | LN_FLAG_BIAS,
                        eps,
                        alpha: 0.0,
                    },
                )?;
                batch.barrier_compute();

                pipes.record_gemm_v3(
                    &mut batch,
                    w_view_u32,
                    hidden_next.view(false),
                    d_u32_view,
                    &slab.p_buf,
                    &ffn_mid.buf,
                    dummy,
                    GemmV3Args {
                        m,
                        w_ref: b.ffn_up.w,
                        b_f32_off: Some(b.ffn_up.b.f32_off),
                        flags: DIRECT_FLAG_GELU_TANH,
                    },
                )?;
                batch.barrier_compute();

                pipes.record_gemm_v3(
                    &mut batch,
                    w_view_u32,
                    ffn_mid.view(false),
                    d_u32_view,
                    &slab.p_buf,
                    &proj.buf,
                    dummy,
                    GemmV3Args {
                        m,
                        w_ref: b.ffn_down.w,
                        b_f32_off: Some(b.ffn_down.b.f32_off),
                        flags: 0,
                    },
                )?;
                batch.barrier_compute();

                pipes.record_layernorm(
                    &mut batch,
                    &proj.buf,
                    &hidden_next.buf,
                    &slab.p_buf,
                    &hidden.buf,
                    LayerNormArgs {
                        rows: m,
                        cols: KOKORO_EMBD_DIM as u32,
                        w_f32_off: b.layer_output_norm.w.f32_off,
                        b_f32_off: b.layer_output_norm.b.f32_off,
                        flags: LN_FLAG_ADD_RES | LN_FLAG_WEIGHT | LN_FLAG_BIAS,
                        eps,
                        alpha: 0.0,
                    },
                )?;
                batch.barrier_compute();
            }

            // 2. bert_enc (768 -> 512) -> ada_ln_concat(flags=0) -> x_enc (s_d, [n_tok, 640])
            let x_enc = attn; // s_d
            let logits_slot = v; // s_c
            pipes.record_gemm_v3(
                &mut batch,
                pw_view_u32,
                hidden.view(false),
                d_u32_view,
                &p_slab.p_buf,
                &lstm_y.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: self.prosody_refs.bert_enc.w,
                    b_f32_off: Some(self.prosody_refs.bert_enc.b.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_ada_ln_concat(
                &mut batch,
                &lstm_y.buf,
                gb_buf,
                gb_buf,
                &x_enc.buf,
                AdaLnConcatArgs {
                    n_tok: m,
                    dim: KOKORO_HIDDEN_DIM as u32,
                    style_dim: KOKORO_STYLE_DIM as u32,
                    gb_f32_off: 0,
                    style_f32_off: style_f32_off as u32,
                    eps: DEFAULT_EPS,
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            // 3. 3x dur_lstms + ada_ln_concat(flags=1) -> x_enc
            for il in 0..3 {
                let w_lstm = self.prosody_refs.dur_lstms[il];
                pipes.record_gemm_v3(
                    &mut batch,
                    pw_view_u32,
                    x_enc.view(false),
                    d_u32_view,
                    &p_slab.p_buf,
                    lstm_gates,
                    dummy,
                    GemmV3Args {
                        m,
                        w_ref: w_lstm.w_ih,
                        b_f32_off: Some(w_lstm.b_ih.f32_off),
                        flags: 0,
                    },
                )?;
                batch.barrier_compute();

                pipes.record_bilstm_gpu(
                    &mut batch,
                    pw_view_u32,
                    lstm_gates,
                    &lstm_y.buf,
                    m,
                    w_lstm.w_hh,
                )?;
                batch.barrier_compute();

                pipes.record_ada_ln_concat(
                    &mut batch,
                    &lstm_y.buf,
                    gb_buf,
                    gb_buf,
                    &x_enc.buf,
                    AdaLnConcatArgs {
                        n_tok: m,
                        dim: KOKORO_HIDDEN_DIM as u32,
                        style_dim: KOKORO_STYLE_DIM as u32,
                        gb_f32_off: (il * gb_stride) as u32,
                        style_f32_off: style_f32_off as u32,
                        eps: DEFAULT_EPS,
                        flags: 1,
                    },
                )?;
                batch.barrier_compute();
            }

            // 4. pred_lstm -> duration_proj -> logits_slot (s_c)
            let pred_lstm = self.prosody_refs.pred_lstm;
            pipes.record_gemm_v3(
                &mut batch,
                pw_view_u32,
                x_enc.view(false),
                d_u32_view,
                &p_slab.p_buf,
                lstm_gates,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: pred_lstm.w_ih,
                    b_f32_off: Some(pred_lstm.b_ih.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_bilstm_gpu(
                &mut batch,
                pw_view_u32,
                lstm_gates,
                &lstm_y.buf,
                m,
                pred_lstm.w_hh,
            )?;
            batch.barrier_compute();

            pipes.record_gemm_v3(
                &mut batch,
                pw_view_u32,
                lstm_y.view(false),
                d_u32_view,
                &p_slab.p_buf,
                &logits_slot.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: self.prosody_refs.duration_proj.w,
                    b_f32_off: Some(self.prosody_refs.duration_proj.b.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            // 5. TextCNN (uses s_a, s_b; leaves s_c=logits_slot and s_d=x_enc untouched)
            let tc_a = q; // s_a
            let tc_b = k; // s_b
            pipes.record_elem_tc4(
                &mut batch,
                dummy,
                dummy,
                x_tc_buf,
                &tc_a.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::TcToTc4,
                    n: (n_tok * (KOKORO_HIDDEN_DIM / 4)) as u32,
                    d0: KOKORO_HIDDEN_DIM as u32,
                    d1: (KOKORO_HIDDEN_DIM / 4) as u32,
                    d2: 0,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                    act_fp16: false,
                },
            )?;
            batch.barrier_compute();

            for layer in &self.front.cnn {
                record_conv1d_tc4(
                    pipes,
                    &mut batch,
                    slab,
                    tc_a,
                    tc_b,
                    dummy,
                    &layer.conv,
                    n_tok,
                    1,
                    2,
                    1,
                    false,
                )?;
                batch.barrier_compute();

                pipes.record_layernorm(
                    &mut batch,
                    &tc_b.buf,
                    &tc_b.buf,
                    &slab.p_buf,
                    &tc_a.buf,
                    LayerNormArgs {
                        rows: m,
                        cols: KOKORO_HIDDEN_DIM as u32,
                        w_f32_off: layer.norm.w.f32_off,
                        b_f32_off: layer.norm.b.f32_off,
                        flags: LN_FLAG_WEIGHT | LN_FLAG_BIAS | LN_FLAG_LEAKY_RELU,
                        eps: DEFAULT_EPS,
                        alpha: 0.2,
                    },
                )?;
                batch.barrier_compute();
            }

            // 6. text_lstm (tc_a -> lstm_gates -> lstm_y)
            let text_lstm = self.prosody_refs.text_lstm;
            pipes.record_gemm_v3(
                &mut batch,
                pw_view_u32,
                tc_a.view(false),
                d_u32_view,
                &p_slab.p_buf,
                lstm_gates,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: text_lstm.w_ih,
                    b_f32_off: Some(text_lstm.b_ih.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_bilstm_gpu(
                &mut batch,
                pw_view_u32,
                lstm_gates,
                &lstm_y.buf,
                m,
                text_lstm.w_hh,
            )?;

            // Copy logits_slot, x_enc, and text_lstm_out back to host-visible buffers.
            batch.barrier_compute_to_transfer();
            batch.copy_buffer(&logits_slot.buf, 0, logits_out, 0, logits_bytes as u64)?;
            batch.copy_buffer(&x_enc.buf, 0, p1_out, 0, x_enc_bytes as u64)?;
            batch.copy_buffer(
                &lstm_y.buf,
                0,
                p1_out,
                x_enc_bytes as u64,
                lstm_y_bytes as u64,
            )?;
            batch.submit_and_wait()?;

            if should_abort() {
                return Ok(FrontendMergedOutcome::Aborted);
            }
            let logits_pad = self.vk.ctx.download_f32(logits_out, n_tok * dur_out_pad)?;
            let p1_packed = self.vk.ctx.download_f32(p1_out, p1_out_elems)?;
            (logits_pad, p1_packed)
        };

        // ---- CPU between Submit 1 and Submit 2: durations, align, F0N AdaIN gb ----
        let mut durations = Vec::with_capacity(n_tok);
        let mut n_frames = 0usize;
        for t in 0..n_tok {
            let row = &logits_pad[t * dur_out_pad..t * dur_out_pad + KOKORO_DURATION_BINS];
            let mut sum = 0.0f32;
            for &l in row {
                sum += 1.0 / (1.0 + (-l).exp());
            }
            let d = (sum / speed).round_ties_even().max(1.0) as i32;
            durations.push(d);
            n_frames += d as usize;
        }
        if n_frames > KOKORO_MAX_FRAMES {
            return Err(SirenError::invalid_use(format!(
                "kokoro: utterance has {n_frames} frames, max is {KOKORO_MAX_FRAMES}"
            )));
        }
        if n_frames > max_frames {
            return Ok(FrontendMergedOutcome::ExceededMaxFrames(n_frames));
        }

        let x_enc_elems = n_tok * n_cat;
        let x_enc_cpu = &p1_packed[..x_enc_elems];
        let text_lstm_out = &p1_packed[x_enc_elems..];
        let x_aligned = align_rows(x_enc_cpu, &durations, n_cat, n_frames);
        let asr = align_rows(text_lstm_out, &durations, KOKORO_HIDDEN_DIM, n_frames);
        check_finite("prosody_asr", &asr)?;

        if n_frames == 0 {
            return Ok(FrontendMergedOutcome::Ready(FrontendOutput {
                durations,
                n_frames: 0,
                asr,
                f0: Vec::new(),
                n: Vec::new(),
            }));
        }
        if should_abort() {
            return Ok(FrontendMergedOutcome::Aborted);
        }

        let mut gb_all = Vec::new();
        let f0_gb = [
            eval_resblk_gb(&self.adain.f0_adain[0], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.f0_adain[1], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.f0_adain[2], style_pred, &mut gb_all),
        ];
        let n_gb = [
            eval_resblk_gb(&self.adain.n_adain[0], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.n_adain[1], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.n_adain[2], style_pred, &mut gb_all),
        ];

        // ---- Submit 2: shared_lstm -> F0N directly on GPU ----
        let _prof2 = StageProfileGuard::start(&self.vk.ctx, "gpu_frontend_p2");
        let t2 = n_frames * 2;
        let ws_c4 = 128 * t2;
        let x_aligned_bytes = f32_bytes(x_aligned.len())?;
        let shared_gates_bytes = f32_bytes(n_frames * 2 * 4 * h_dim)?;
        let shared_y_bytes = f32_bytes(n_frames * KOKORO_HIDDEN_DIM)?;

        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_dummy_u32(&self.vk.ctx, &mut ws.dummy_u32)?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_in0, x_aligned_bytes, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.gb_buf, gb_all.len(), true)?;
        ensure_ws_slot(
            &self.vk.ctx,
            &mut ws.lstm_x,
            x_aligned_bytes,
            false,
            true,
            false,
        )?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.lstm_gates, shared_gates_bytes, false)?;
        ensure_ws_slot(
            &self.vk.ctx,
            &mut ws.lstm_y,
            shared_y_bytes,
            false,
            true,
            false,
        )?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_a, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_c, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_d, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_e, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_f, ws_c4, false, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out0, t2, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out1, t2, true)?;

        let dummy = plain_ref(&ws.dummy);
        let dummy_u32 = ws_ref(&ws.dummy_u32);
        let x_aligned_in = plain_ref(&ws.xfer_in0);
        let gb_buf = plain_ref(&ws.gb_buf);
        let lstm_x = ws_ref(&ws.lstm_x);
        let lstm_gates = plain_ref(&ws.lstm_gates);
        let lstm_y = ws_ref(&ws.lstm_y);
        let b0 = ws_ref(&ws.s_a);
        let b1 = ws_ref(&ws.s_b);
        let sc0 = ws_ref(&ws.s_c);
        let sc1 = ws_ref(&ws.s_d);
        let h_a = ws_ref(&ws.s_e);
        let h_b = ws_ref(&ws.s_f);
        let f0_out = plain_ref(&ws.xfer_out0);
        let n_out = plain_ref(&ws.xfer_out1);

        self.vk.ctx.upload_f32_into(x_aligned_in, &x_aligned)?;
        self.vk.ctx.upload_f32_into(gb_buf, &gb_all)?;

        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_frontend_p2")?;
        batch.copy_buffer(x_aligned_in, 0, &lstm_x.buf, 0, x_aligned_bytes as u64)?;
        batch.barrier_transfer_to_compute();

        let shared_lstm = self.prosody_refs.shared_lstm;
        pipes.record_gemm_v3(
            &mut batch,
            slab_w_view_u32(p_slab),
            lstm_x.view(false),
            dummy_u32.view_u32(),
            &p_slab.p_buf,
            lstm_gates,
            dummy,
            GemmV3Args {
                m: n_frames as u32,
                w_ref: shared_lstm.w_ih,
                b_f32_off: Some(shared_lstm.b_ih.f32_off),
                flags: 0,
            },
        )?;
        batch.barrier_compute();

        pipes.record_bilstm_gpu(
            &mut batch,
            slab_w_view_u32(p_slab),
            lstm_gates,
            &lstm_y.buf,
            n_frames as u32,
            shared_lstm.w_hh,
        )?;
        batch.barrier_compute();

        // lstm_y is already [n_frames, 512] FP32 == [n_frames, 128] TC4 FP32; feed F0N directly.
        for (blocks, gbs, proj, out_buf) in [
            (&self.front.f0_blocks, &f0_gb, &self.front.f0_proj, f0_out),
            (&self.front.n_blocks, &n_gb, &self.front.n_proj, n_out),
        ] {
            let t0 = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, lstm_y, b0, b1, sc0, sc1, h_a, &blocks[0],
                n_frames, gbs[0].0, gbs[0].1, false,
            )?;
            let t1 = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, h_a, b0, b1, sc0, sc1, h_b, &blocks[1], t0,
                gbs[1].0, gbs[1].1, false,
            )?;
            let t_end = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, h_b, b0, b1, sc0, sc1, h_a, &blocks[2], t1,
                gbs[2].0, gbs[2].1, false,
            )?;
            record_conv1d_tc4(
                pipes, &mut batch, slab, h_a, b0, dummy, proj, t_end, 1, 0, 1, false,
            )?;
            batch.barrier_compute();
            pipes.record_elem_tc4(
                &mut batch,
                &b0.buf,
                dummy,
                dummy,
                dummy,
                out_buf,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::Tc4ToTc,
                    n: t_end as u32,
                    d0: 1,
                    d1: 1,
                    d2: 0,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                    act_fp16: false,
                },
            )?;
            batch.barrier_compute();
        }

        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        let f0 = self.vk.ctx.download_f32(f0_out, t2)?;
        let n = self.vk.ctx.download_f32(n_out, t2)?;
        check_finite("f0", &f0)?;
        check_finite("n", &n)?;
        Ok(FrontendMergedOutcome::Ready(FrontendOutput {
            durations,
            n_frames,
            asr,
            f0,
            n,
        }))
    }

    pub fn slab_bytes(&self) -> [usize; 3] {
        self.slab_bytes
    }

    pub fn prosody_slab_bytes(&self) -> usize {
        self.prosody_slab_bytes
    }

    pub fn wino_slab_bytes(&self) -> usize {
        self.wino_slab_bytes
    }

    pub fn all_slab_bytes(&self) -> [usize; 5] {
        [
            self.slab_bytes[0],
            self.prosody_slab_bytes,
            self.slab_bytes[1],
            self.slab_bytes[2],
            self.wino_slab_bytes,
        ]
    }

    /// Bytes currently held by the persistent grow-on-demand GPU workspace pool.
    pub fn workspace_allocated_bytes(&self) -> usize {
        self.vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .allocated_bytes()
    }

    #[inline]
    fn pipes(&self) -> SirenResult<&VkComputePipelines> {
        self.vk
            .pipes
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: compute pipelines unavailable"))
    }

    #[inline]
    fn front_slab(&self) -> SirenResult<&WeightSlab> {
        self.vk
            .front_slab
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: front weight slab unavailable"))
    }

    #[inline]
    fn prosody_slab(&self) -> SirenResult<&WeightSlab> {
        self.vk
            .prosody_slab
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: prosody weight slab unavailable"))
    }

    #[inline]
    fn decode_slab(&self) -> SirenResult<&WeightSlab> {
        self.vk
            .decode_slab
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: decode weight slab unavailable"))
    }

    #[inline]
    fn gen_slab(&self) -> SirenResult<&WeightSlab> {
        self.vk
            .gen_slab
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: generator weight slab unavailable"))
    }

    #[inline]
    fn rb_slab(&self) -> SirenResult<&WeightSlab> {
        if self.use_winograd {
            self.vk
                .wino_slab
                .as_ref()
                .ok_or_else(|| SirenError::hardware_failed("gpu: winograd weight slab unavailable"))
        } else {
            self.gen_slab()
        }
    }

    #[inline]
    fn lock_gpu(&self) -> std::sync::MutexGuard<'_, ()> {
        let t0 = stage_timing::is_timeline_enabled().then(stage_timing::timeline_now_ms);
        let guard = self
            .run_lock
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(t0) = t0 {
            stage_timing::record_span("gpu_lock_wait", "gpu_lock", t0, 0.0, 0);
        }
        guard
    }
}

impl KokoroStageRunner for GpuStageRunner {
    fn route(&self) -> Route {
        Route::Gpu
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn is_aborted(&self) -> bool {
        self.vk.ctx.is_aborted()
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        let eps = self.bert_layer_norm_eps;
        let mut emb = vec![0.0f32; n_tok * KOKORO_TOK_EMBD_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok_off = (tok as usize) * KOKORO_EMBD_DIM;
            let pos_off = t * KOKORO_TOK_EMBD_DIM;
            let dst = &mut emb[t * KOKORO_TOK_EMBD_DIM..(t + 1) * KOKORO_TOK_EMBD_DIM];
            for d in 0..KOKORO_TOK_EMBD_DIM {
                dst[d] = self.bert_token_embd[tok_off + d] + self.bert_position_embd[pos_off + d];
            }
        }
        layer_norm_inplace(
            &mut emb,
            Some(&self.bert_token_embd_norm.weight),
            Some(&self.bert_token_embd_norm.bias),
            n_tok,
            KOKORO_TOK_EMBD_DIM,
            eps,
        );

        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let slab = self.front_slab()?;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_bert");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let emb_bytes = f32_bytes(n_tok * KOKORO_TOK_EMBD_DIM)?;
        let h_c4 = n_tok * (KOKORO_EMBD_DIM / 4);
        let h_bytes = f32_bytes(n_tok * KOKORO_EMBD_DIM)?;
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_dummy_u32(&self.vk.ctx, &mut ws.dummy_u32)?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_in0, emb_bytes, true)?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_out0, h_bytes, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.b_hidden, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.b_hidden_next, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_a, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_c, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_d, h_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_e, h_c4, false, true)?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.s_f,
            n_tok * (KOKORO_FFN_DIM / 4),
            false,
            true,
        )?;

        let dummy = plain_ref(&ws.dummy);
        let dummy_u32 = ws_ref(&ws.dummy_u32);
        let emb_buf = plain_ref(&ws.xfer_in0);
        let out_buf = plain_ref(&ws.xfer_out0);
        let hidden = ws_ref(&ws.b_hidden);
        let hidden_next = ws_ref(&ws.b_hidden_next);
        let q = ws_ref(&ws.s_a);
        let k = ws_ref(&ws.s_b);
        let v = ws_ref(&ws.s_c);
        let attn = ws_ref(&ws.s_d);
        let proj = ws_ref(&ws.s_e);
        let ffn_mid = ws_ref(&ws.s_f);
        self.vk.ctx.upload_f32_into(emb_buf, &emb)?;

        let b = &self.front.bert;
        let m = n_tok as u32;
        let w_view_u32 = slab_w_view_u32(slab);
        let d_u32_view = dummy_u32.view_u32();

        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_bert")?;
        batch.barrier_transfer_to_compute();
        pipes.record_elem_tc4(
            &mut batch,
            dummy,
            dummy,
            emb_buf,
            &q.buf,
            dummy,
            dummy,
            ElemTc4Args {
                op: ElemTc4Op::TcToTc4,
                n: m * (KOKORO_TOK_EMBD_DIM as u32 / 4),
                d0: KOKORO_TOK_EMBD_DIM as u32,
                d1: (KOKORO_TOK_EMBD_DIM / 4) as u32,
                d2: 0,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
                act_fp16: false,
            },
        )?;
        batch.barrier_compute();

        pipes.record_gemm_v3(
            &mut batch,
            w_view_u32,
            q.view(false),
            d_u32_view,
            &slab.p_buf,
            &hidden.buf,
            dummy,
            GemmV3Args {
                m,
                w_ref: b.token_embd_proj.w,
                b_f32_off: Some(b.token_embd_proj.b.f32_off),
                flags: 0,
            },
        )?;
        batch.barrier_compute();

        for _ in 0..KOKORO_N_LAYERS {
            // Keep BERT X in FP32 to preserve exact durations/pitch (F16 X caused +0.28 dB regression).
            for (lin, dst) in [(b.attn_q, q), (b.attn_k, k), (b.attn_v, v)] {
                pipes.record_gemm_v3(
                    &mut batch,
                    w_view_u32,
                    hidden.view(false),
                    d_u32_view,
                    &slab.p_buf,
                    &dst.buf,
                    dummy,
                    GemmV3Args {
                        m,
                        w_ref: lin.w,
                        b_f32_off: Some(lin.b.f32_off),
                        flags: 0,
                    },
                )?;
            }
            batch.barrier_compute();

            pipes.record_bidir_attn(
                &mut batch,
                &q.buf,
                &k.buf,
                &v.buf,
                &attn.buf,
                m,
                KOKORO_N_HEADS as u32,
                KOKORO_HEAD_DIM as u32,
            )?;
            batch.barrier_compute();

            pipes.record_gemm_v3(
                &mut batch,
                w_view_u32,
                attn.view(false),
                d_u32_view,
                &slab.p_buf,
                &proj.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: b.attn_output.w,
                    b_f32_off: Some(b.attn_output.b.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_layernorm(
                &mut batch,
                &proj.buf,
                &hidden.buf,
                &slab.p_buf,
                &hidden_next.buf,
                LayerNormArgs {
                    rows: m,
                    cols: KOKORO_EMBD_DIM as u32,
                    w_f32_off: b.attn_output_norm.w.f32_off,
                    b_f32_off: b.attn_output_norm.b.f32_off,
                    flags: LN_FLAG_ADD_RES | LN_FLAG_WEIGHT | LN_FLAG_BIAS,
                    eps,
                    alpha: 0.0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_gemm_v3(
                &mut batch,
                w_view_u32,
                hidden_next.view(false),
                d_u32_view,
                &slab.p_buf,
                &ffn_mid.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: b.ffn_up.w,
                    b_f32_off: Some(b.ffn_up.b.f32_off),
                    flags: DIRECT_FLAG_GELU_TANH,
                },
            )?;
            batch.barrier_compute();

            pipes.record_gemm_v3(
                &mut batch,
                w_view_u32,
                ffn_mid.view(false),
                d_u32_view,
                &slab.p_buf,
                &proj.buf,
                dummy,
                GemmV3Args {
                    m,
                    w_ref: b.ffn_down.w,
                    b_f32_off: Some(b.ffn_down.b.f32_off),
                    flags: 0,
                },
            )?;
            batch.barrier_compute();

            pipes.record_layernorm(
                &mut batch,
                &proj.buf,
                &hidden_next.buf,
                &slab.p_buf,
                &hidden.buf,
                LayerNormArgs {
                    rows: m,
                    cols: KOKORO_EMBD_DIM as u32,
                    w_f32_off: b.layer_output_norm.w.f32_off,
                    b_f32_off: b.layer_output_norm.b.f32_off,
                    flags: LN_FLAG_ADD_RES | LN_FLAG_WEIGHT | LN_FLAG_BIAS,
                    eps,
                    alpha: 0.0,
                },
            )?;
            batch.barrier_compute();
        }

        batch.barrier_compute_to_transfer();
        batch.copy_buffer(&hidden.buf, 0, out_buf, 0, h_bytes as u64)?;
        batch.submit_and_wait()?;
        let out = self.vk.ctx.download_f32(out_buf, n_tok * KOKORO_EMBD_DIM)?;
        check_finite("bert", &out)?;
        Ok(out)
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Ok(Vec::new());
        }
        let mut x_tc = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let src_off = (tok as usize) * KOKORO_HIDDEN_DIM;
            let dst_off = t * KOKORO_HIDDEN_DIM;
            x_tc[dst_off..dst_off + KOKORO_HIDDEN_DIM]
                .copy_from_slice(&self.text_embedding[src_off..src_off + KOKORO_HIDDEN_DIM]);
        }

        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let slab = self.front_slab()?;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_text_cnn");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let act_c4 = n_tok * (KOKORO_HIDDEN_DIM / 4);
        let act_bytes = f32_bytes(n_tok * KOKORO_HIDDEN_DIM)?;
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_in0, act_bytes, true)?;
        ensure_plain_slot(&self.vk.ctx, &mut ws.xfer_out0, act_bytes, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_a, act_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, act_c4, false, true)?;

        let dummy = plain_ref(&ws.dummy);
        let in_buf = plain_ref(&ws.xfer_in0);
        let out_buf = plain_ref(&ws.xfer_out0);
        let tc_a = ws_ref(&ws.s_a);
        let tc_b = ws_ref(&ws.s_b);
        self.vk.ctx.upload_f32_into(in_buf, &x_tc)?;

        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_text_cnn")?;
        batch.barrier_transfer_to_compute();
        pipes.record_elem_tc4(
            &mut batch,
            dummy,
            dummy,
            in_buf,
            &tc_a.buf,
            dummy,
            dummy,
            ElemTc4Args {
                op: ElemTc4Op::TcToTc4,
                n: act_c4 as u32,
                d0: KOKORO_HIDDEN_DIM as u32,
                d1: (KOKORO_HIDDEN_DIM / 4) as u32,
                d2: 0,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
                act_fp16: false,
            },
        )?;
        batch.barrier_compute();

        for (i, layer) in self.front.cnn.iter().enumerate() {
            let dst = if i == 2 { out_buf } else { &tc_a.buf };
            record_conv1d_tc4(
                pipes,
                &mut batch,
                slab,
                tc_a,
                tc_b,
                dummy,
                &layer.conv,
                n_tok,
                1,
                2,
                1,
                false,
            )?;
            batch.barrier_compute();

            pipes.record_layernorm(
                &mut batch,
                &tc_b.buf,
                &tc_b.buf,
                &slab.p_buf,
                dst,
                LayerNormArgs {
                    rows: n_tok as u32,
                    cols: KOKORO_HIDDEN_DIM as u32,
                    w_f32_off: layer.norm.w.f32_off,
                    b_f32_off: layer.norm.b.f32_off,
                    flags: LN_FLAG_WEIGHT | LN_FLAG_BIAS | LN_FLAG_LEAKY_RELU,
                    eps: DEFAULT_EPS,
                    alpha: 0.2,
                },
            )?;
            batch.barrier_compute();
        }
        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        let out = self
            .vk
            .ctx
            .download_f32(out_buf, n_tok * KOKORO_HIDDEN_DIM)?;
        check_finite("text_cnn", &out)?;
        Ok(out)
    }

    fn run_prosody(
        &self,
        bert: &[f32],
        text_cnn: &[f32],
        n_tok: usize,
        style_pred: &[f32],
        speed: f32,
    ) -> SirenResult<ProsodyOutput> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(SirenError::invalid_use(format!(
                "kokoro: invalid speed {speed} (must be finite and > 0)"
            )));
        }
        if n_tok == 0 {
            return Ok(ProsodyOutput {
                durations: Vec::new(),
                n_frames: 0,
                shared: Vec::new(),
                asr: Vec::new(),
            });
        }

        let tl_on = stage_timing::is_timeline_enabled();
        let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
        let mut w_scratch = Vec::new();
        let mut bert_proj = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        let mut y = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        let mut normed = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        let mut gb = vec![0.0f32; KOKORO_HIDDEN_DIM * 2];

        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let slab = self.prosody_slab()?;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_prosody");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let t_bert_enc = tl_on.then(stage_timing::timeline_now_ms);
        eval_linear_v3_gpu(
            &self.vk.ctx,
            pipes,
            slab,
            &mut ws,
            bert,
            n_tok,
            self.prosody_refs.bert_enc,
            &mut bert_proj,
        )?;
        let mut x = vec![0.0f32; n_tok * n_cat];
        for t in 0..n_tok {
            let row = &mut x[t * n_cat..(t + 1) * n_cat];
            row[..KOKORO_HIDDEN_DIM]
                .copy_from_slice(&bert_proj[t * KOKORO_HIDDEN_DIM..(t + 1) * KOKORO_HIDDEN_DIM]);
            row[KOKORO_HIDDEN_DIM..n_cat].copy_from_slice(style_pred);
        }
        if let Some(t0) = t_bert_enc {
            stage_timing::record_span("prosody_bert_enc_gpu", "prosody_sub", t0, 0.0, n_tok);
        }

        for il in 0..3 {
            let t_bilstm = tl_on.then(stage_timing::timeline_now_ms);
            eval_bilstm_gpu(
                &self.vk.ctx,
                pipes,
                slab,
                &mut ws,
                &x,
                n_tok,
                self.prosody_refs.dur_lstms[il],
                &mut y,
            )?;
            if let Some(t0) = t_bilstm {
                stage_timing::record_span("prosody_bilstm_gpu", "prosody_sub", t0, 0.0, n_tok);
            }
            let t_glue = tl_on.then(stage_timing::timeline_now_ms);
            let fc = &self.prosody_cpu.dur_norms[il].fc;
            linear_f32(
                &self.pool,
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
                DEFAULT_EPS,
                &mut normed,
            );
            for t in 0..n_tok {
                x[t * n_cat..t * n_cat + KOKORO_HIDDEN_DIM]
                    .copy_from_slice(&normed[t * KOKORO_HIDDEN_DIM..(t + 1) * KOKORO_HIDDEN_DIM]);
            }
            if let Some(t0) = t_glue {
                stage_timing::record_span("prosody_cpu_glue", "prosody_sub", t0, 0.0, n_tok);
            }
        }

        let dur_out_pad = self.prosody_refs.duration_proj.w.c_out as usize;
        let mut logits_pad = vec![0.0f32; n_tok * dur_out_pad];
        let t_pred = tl_on.then(stage_timing::timeline_now_ms);
        eval_bilstm_then_linear_gpu(
            &self.vk.ctx,
            pipes,
            slab,
            &mut ws,
            &x,
            n_tok,
            self.prosody_refs.pred_lstm,
            self.prosody_refs.duration_proj,
            &mut logits_pad,
        )?;
        if let Some(t0) = t_pred {
            stage_timing::record_span("prosody_pred_dur_gpu", "prosody_sub", t0, 0.0, n_tok);
        }

        let t_align = tl_on.then(stage_timing::timeline_now_ms);
        let mut durations = Vec::with_capacity(n_tok);
        let mut n_frames = 0usize;
        for t in 0..n_tok {
            let row = &logits_pad[t * dur_out_pad..t * dur_out_pad + KOKORO_DURATION_BINS];
            let mut sum = 0.0f32;
            for &l in row {
                sum += 1.0 / (1.0 + (-l).exp());
            }
            let d = (sum / speed).round_ties_even().max(1.0) as i32;
            durations.push(d);
            n_frames += d as usize;
        }
        if n_frames > KOKORO_MAX_FRAMES {
            return Err(SirenError::invalid_use(format!(
                "kokoro: utterance has {n_frames} frames, max is {KOKORO_MAX_FRAMES}"
            )));
        }

        let x_aligned = align_rows(&x, &durations, n_cat, n_frames);
        if let Some(t0) = t_align {
            stage_timing::record_span("prosody_align_cpu", "prosody_sub", t0, 0.0, n_frames);
        }

        let mut shared = vec![0.0f32; n_frames * KOKORO_HIDDEN_DIM];
        let t_shared = tl_on.then(stage_timing::timeline_now_ms);
        eval_bilstm_gpu(
            &self.vk.ctx,
            pipes,
            slab,
            &mut ws,
            &x_aligned,
            n_frames,
            self.prosody_refs.shared_lstm,
            &mut shared,
        )?;
        if let Some(t0) = t_shared {
            stage_timing::record_span("prosody_bilstm_gpu", "prosody_sub", t0, 0.0, n_frames);
        }

        let mut text_lstm_out = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        let t_txt_lstm = tl_on.then(stage_timing::timeline_now_ms);
        eval_bilstm_gpu(
            &self.vk.ctx,
            pipes,
            slab,
            &mut ws,
            text_cnn,
            n_tok,
            self.prosody_refs.text_lstm,
            &mut text_lstm_out,
        )?;
        if let Some(t0) = t_txt_lstm {
            stage_timing::record_span("prosody_bilstm_gpu", "prosody_sub", t0, 0.0, n_tok);
        }
        let t_asr_align = tl_on.then(stage_timing::timeline_now_ms);
        let asr = align_rows(&text_lstm_out, &durations, KOKORO_HIDDEN_DIM, n_frames);
        if let Some(t0) = t_asr_align {
            stage_timing::record_span("prosody_align_cpu", "prosody_sub", t0, 0.0, n_frames);
        }

        check_finite("prosody_shared", &shared)?;
        check_finite("prosody_asr", &asr)?;
        Ok(ProsodyOutput {
            durations,
            n_frames,
            shared,
            asr,
        })
    }

    fn run_f0n(
        &self,
        shared: &[f32],
        n_frames: usize,
        style_pred: &[f32],
    ) -> SirenResult<(Vec<f32>, Vec<f32>)> {
        if n_frames == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let mut gb_all = Vec::new();
        let f0_gb = [
            eval_resblk_gb(&self.adain.f0_adain[0], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.f0_adain[1], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.f0_adain[2], style_pred, &mut gb_all),
        ];
        let n_gb = [
            eval_resblk_gb(&self.adain.n_adain[0], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.n_adain[1], style_pred, &mut gb_all),
            eval_resblk_gb(&self.adain.n_adain[2], style_pred, &mut gb_all),
        ];

        let t2 = n_frames * 2;
        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let slab = self.front_slab()?;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_f0n");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let ws_c4 = 128 * t2;
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_in0, shared.len(), true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.gb_buf, gb_all.len(), true)?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.p1_asr_tc4,
            128 * n_frames,
            false,
            true,
        )?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_a, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_c, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_d, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_e, ws_c4, false, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_f, ws_c4, false, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out0, t2, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out1, t2, true)?;

        let dummy = plain_ref(&ws.dummy);
        let shared_tc = plain_ref(&ws.xfer_in0);
        let gb_buf = plain_ref(&ws.gb_buf);
        let x_tc4 = ws_ref(&ws.p1_asr_tc4);
        let b0 = ws_ref(&ws.s_a);
        let b1 = ws_ref(&ws.s_b);
        let sc0 = ws_ref(&ws.s_c);
        let sc1 = ws_ref(&ws.s_d);
        let h_a = ws_ref(&ws.s_e);
        let h_b = ws_ref(&ws.s_f);
        let f0_out = plain_ref(&ws.xfer_out0);
        let n_out = plain_ref(&ws.xfer_out1);
        self.vk.ctx.upload_f32_into(shared_tc, shared)?;
        self.vk.ctx.upload_f32_into(gb_buf, &gb_all)?;

        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_f0n")?;
        batch.barrier_transfer_to_compute();
        pipes.record_elem_tc4(
            &mut batch,
            dummy,
            dummy,
            shared_tc,
            &x_tc4.buf,
            dummy,
            dummy,
            ElemTc4Args {
                op: ElemTc4Op::TcToTc4,
                n: (n_frames * 128) as u32,
                d0: KOKORO_HIDDEN_DIM as u32,
                d1: 128,
                d2: 0,
                d3: 0,
                param0: 0.0,
                param1: 0.0,
                act_fp16: false,
            },
        )?;
        batch.barrier_compute();

        for (blocks, gbs, proj, out_buf) in [
            (&self.front.f0_blocks, &f0_gb, &self.front.f0_proj, f0_out),
            (&self.front.n_blocks, &n_gb, &self.front.n_proj, n_out),
        ] {
            let t0 = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, x_tc4, b0, b1, sc0, sc1, h_a, &blocks[0],
                n_frames, gbs[0].0, gbs[0].1, false,
            )?;
            let t1 = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, h_a, b0, b1, sc0, sc1, h_b, &blocks[1], t0,
                gbs[1].0, gbs[1].1, false,
            )?;
            let t_end = record_adain_resblk_tc4(
                pipes, &mut batch, slab, gb_buf, dummy, h_b, b0, b1, sc0, sc1, h_a, &blocks[2], t1,
                gbs[2].0, gbs[2].1, false,
            )?;
            record_conv1d_tc4(
                pipes, &mut batch, slab, h_a, b0, dummy, proj, t_end, 1, 0, 1, false,
            )?;
            batch.barrier_compute();
            pipes.record_elem_tc4(
                &mut batch,
                &b0.buf,
                dummy,
                dummy,
                dummy,
                out_buf,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::Tc4ToTc,
                    n: t_end as u32,
                    d0: 1,
                    d1: 1,
                    d2: 0,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                    act_fp16: false,
                },
            )?;
            batch.barrier_compute();
        }

        batch.barrier_compute_to_transfer();
        batch.submit_and_wait()?;
        let f0 = self.vk.ctx.download_f32(f0_out, t2)?;
        let n = self.vk.ctx.download_f32(n_out, t2)?;
        check_finite("f0", &f0)?;
        check_finite("n", &n)?;
        Ok((f0, n))
    }

    fn run_frontend_merged(
        &self,
        tokens: &[i32],
        style_pred: &[f32],
        speed: f32,
        max_frames: usize,
        should_abort: &dyn Fn() -> bool,
    ) -> Option<SirenResult<FrontendMergedOutcome>> {
        if !self.use_merge_frontend {
            return None;
        }
        Some(self.run_frontend_merged_inner(tokens, style_pred, speed, max_frames, should_abort))
    }

    fn fuses_har_in_decoder(&self) -> bool {
        self.use_gpu_har
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        external_noise: Option<&[f32]>,
        seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        if !self.use_gpu_har {
            let (har_src, har, n_har) = stages::run_har_source(
                &self.pool,
                &self.stft_plan,
                &self.m_source_weight,
                self.m_source_bias,
                f0,
                external_noise,
                seed,
            )?;
            return Ok(HarSourceOutput {
                har_src,
                har,
                n_har,
            });
        }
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
        let n_har = n_wav / KOKORO_HOP + 1;
        if n_f0 == 0 {
            return Ok(HarSourceOutput {
                har_src: Vec::new(),
                har: Vec::new(),
                n_har,
            });
        }

        let phase = stages::compute_har_phase(f0);
        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let har_lin_wb = self
            .vk
            .har_lin_wb
            .as_ref()
            .ok_or_else(|| SirenError::hardware_failed("gpu: missing har_lin_wb buffer"))?;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_har");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.har_f0, n_f0, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.har_phase, phase.len(), true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.har_src, n_wav, false)?;
        if let Some(noise) = external_noise {
            ensure_f32_slot(&self.vk.ctx, &mut ws.har_noise, noise.len(), true)?;
        }
        ensure_f32_slot(
            &self.vk.ctx,
            &mut ws.xfer_out0,
            n_har * KOKORO_STFT_CHANNELS,
            true,
        )?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out1, n_wav, true)?;

        let dummy = plain_ref(&ws.dummy);
        let har_f0 = plain_ref(&ws.har_f0);
        let har_phase = plain_ref(&ws.har_phase);
        let har_src = plain_ref(&ws.har_src);
        let noise_buf = if external_noise.is_some() {
            plain_ref(&ws.har_noise)
        } else {
            dummy
        };
        let har_out = plain_ref(&ws.xfer_out0);
        let src_out = plain_ref(&ws.xfer_out1);

        self.vk.ctx.upload_f32_into(har_f0, f0)?;
        self.vk.ctx.upload_f32_into(har_phase, &phase)?;
        if let Some(noise) = external_noise {
            self.vk.ctx.upload_f32_into(noise_buf, noise)?;
        }

        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_har")?;
        batch.barrier_transfer_to_compute();
        pipes.record_har_sinegen(
            &mut batch,
            har_f0,
            har_phase,
            har_lin_wb,
            noise_buf,
            har_src,
            HarSineGenArgs {
                n_f0: n_f0 as u32,
                n_wav: n_wav as u32,
                ups: KOKORO_UPS_TOTAL as u32,
                seed,
                use_ext_noise: external_noise.is_some(),
            },
        )?;
        batch.barrier_compute();
        pipes.record_har_stft(
            &mut batch,
            har_src,
            har_out,
            dummy,
            dummy,
            HarStftArgs {
                n_wav: n_wav as u32,
                n_har: n_har as u32,
                to_tc4: false,
                out_fp16: false,
            },
        )?;
        batch.barrier_compute_to_transfer();
        batch.copy_buffer(har_src, 0, src_out, 0, f32_bytes(n_wav)? as u64)?;
        batch.submit_and_wait()?;

        let har = self
            .vk
            .ctx
            .download_f32(har_out, n_har * KOKORO_STFT_CHANNELS)?;
        let har_src_cpu = self.vk.ctx.download_f32(src_out, n_wav)?;
        check_finite("har", &har)?;
        check_finite("har_src", &har_src_cpu)?;
        Ok(HarSourceOutput {
            har_src: har_src_cpu,
            har,
            n_har,
        })
    }

    fn prepare_decoder_style(&self, style_dec: &[f32]) {
        if !self.use_merge_decoder {
            return;
        }
        let _ = self.get_or_compute_decoder_gb(style_dec, true);
    }

    fn run_decoder_to_spec(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<Vec<f32>> {
        self.run_decoder_inner(asr, n_frames, f0, n, har, n_har, style_dec, false)
    }

    fn run_decoder_to_pcm(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> Option<SirenResult<Vec<f32>>> {
        if !self.use_gpu_istft {
            return None;
        }
        Some(self.run_decoder_inner(asr, n_frames, f0, n, har, n_har, style_dec, true))
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        if !self.use_gpu_istft {
            return Ok(decoder::run_istft(&self.pool, &self.stft_plan, spec, n_har));
        }
        if n_har <= 1 {
            return Ok(Vec::new());
        }
        let need_spec = n_har
            .checked_mul(KOKORO_STFT_CHANNELS)
            .ok_or_else(|| SirenError::invalid_use("gpu: istft spec size overflow"))?;
        if spec.len() < need_spec {
            return Err(SirenError::invalid_use(format!(
                "gpu: istft spec buffer too short ({} < {need_spec})",
                spec.len()
            )));
        }
        let out_len = (n_har - 1)
            .checked_mul(KOKORO_HOP)
            .ok_or_else(|| SirenError::invalid_use("gpu: istft output length overflow"))?;
        let frames_f32 = n_har
            .checked_mul(20)
            .ok_or_else(|| SirenError::invalid_use("gpu: istft frames length overflow"))?;

        let _lock = self.lock_gpu();
        let pipes = self.pipes()?;
        let act_f16 = self.act_fp16;
        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_istft");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let unit_f32 = if act_f16 { 2usize } else { 4usize };
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_in0, need_spec, true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out0, out_len, true)?;
        ensure_tc4_slot_u32(
            &self.vk.ctx,
            &mut ws.s_a,
            frames_f32.div_ceil(unit_f32),
            act_f16,
        )?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.s_b,
            out_len.div_ceil(unit_f32),
            act_f16,
            true,
        )?;

        let dummy = plain_ref(&ws.dummy);
        let spec_in = plain_ref(&ws.xfer_in0);
        let pcm_out = plain_ref(&ws.xfer_out0);
        let frames_buf = &ws_ref(&ws.s_a).buf;
        let pcm_dev = &ws_ref(&ws.s_b).buf;

        self.vk.ctx.upload_f32_into(spec_in, &spec[..need_spec])?;
        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_istft")?;
        batch.barrier_transfer_to_compute();
        pipes.record_istft_idft(
            &mut batch,
            spec_in,
            dummy,
            dummy,
            frames_buf,
            IstftIdftArgs {
                n_frames: n_har as u32,
                from_tc4: false,
                in_fp16: false,
                logmag_sinphase: true,
            },
        )?;
        batch.barrier_compute();
        pipes.record_istft_ola(
            &mut batch,
            frames_buf,
            pcm_dev,
            IstftOlaArgs {
                n_frames: n_har as u32,
                out_len: out_len as u32,
            },
        )?;
        batch.barrier_compute_to_transfer();
        batch.copy_buffer(pcm_dev, 0, pcm_out, 0, f32_bytes(out_len)? as u64)?;
        batch.submit_and_wait()?;
        let pcm = self.vk.ctx.download_f32(pcm_out, out_len)?;
        check_finite("istft_pcm", &pcm)?;
        Ok(pcm)
    }

    fn on_yield(&self) -> SirenResult<()> {
        let _lock = self.lock_gpu();
        let _ = self.vk.ctx.wait_idle();
        self.dec_gb_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .free_all(&self.vk.ctx);
        Ok(())
    }

    fn on_resume(&self) -> SirenResult<()> {
        if self.vk.ctx.is_device_lost() {
            Err(SirenError::hardware_failed("vulkan: device lost"))
        } else {
            Ok(())
        }
    }
}

impl GpuStageRunner {
    #[allow(clippy::too_many_arguments)]
    fn run_decoder_inner(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
        fuse_istft: bool,
    ) -> SirenResult<Vec<f32>> {
        if n_frames == 0 || n_har == 0 {
            return Ok(Vec::new());
        }
        // Tiny 1ch convs on CPU (<5 us).
        let mut w_scratch = Vec::new();
        let mut f0_down = vec![0.0f32; n_frames];
        conv1d_f32(
            &self.pool,
            f0,
            1,
            2 * n_frames,
            self.f0_conv.weight.as_f32(&mut w_scratch),
            self.f0_conv.bias.as_deref(),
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
            &self.pool,
            n,
            1,
            2 * n_frames,
            self.n_conv.weight.as_f32(&mut w_scratch),
            self.n_conv.bias.as_deref(),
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

        let mut f0n_pair = vec![0.0f32; n_frames * 4];
        for t in 0..n_frames {
            f0n_pair[t * 4] = f0_down[t];
            f0n_pair[t * 4 + 1] = n_down[t];
        }

        // Precompute (or reuse cached) AdaIN (gamma, beta) pairs on CPU into one packed slab.
        let tl_on = stage_timing::is_timeline_enabled();
        let t_gb = tl_on.then(stage_timing::timeline_now_ms);
        let gb = if self.use_merge_decoder {
            self.get_or_compute_decoder_gb(style_dec, false)
        } else {
            Arc::new(self.compute_decoder_gb(style_dec))
        };
        let enc_gb = gb.enc_gb;
        let dec_gb = gb.dec_gb;
        let nr_gb = gb.nr_gb;
        let rb_gb = gb.rb_gb;
        if let Some(t0) = t_gb {
            stage_timing::record_span(
                "decoder_adain_gb_cpu",
                "decoder_sub",
                t0,
                0.0,
                gb.gb_all.len(),
            );
        }

        let t2 = n_frames * 2;
        let up0_t = (t2 - 1) * (self.generator.up0.kernel / 2) + self.generator.up0.kernel
            - 2 * ((self.generator.up0.kernel / 2) / 2);
        let stage0_t = up0_t;
        let up1_t = (stage0_t - 1) * (self.generator.up1.kernel / 2) + self.generator.up1.kernel
            - 2 * ((self.generator.up1.kernel / 2) / 2);
        let stage1_t = up1_t + 1;
        if fuse_istft && stage1_t <= 1 {
            return Ok(Vec::new());
        }
        let istft_out_len = if fuse_istft {
            (stage1_t - 1) * KOKORO_HOP
        } else {
            0
        };

        let nc0 = &self.generator.noise_convs[0];
        let nc0_s = if nc0.kernel > 1 { nc0.kernel / 2 } else { 1 };
        let nc0_p = if nc0.kernel > 1 { nc0_s.div_ceil(2) } else { 0 };
        let src0_t = (n_har + 2 * nc0_p - nc0.kernel) / nc0_s + 1;
        let nc1 = &self.generator.noise_convs[1];
        let nc1_s = if nc1.kernel > 1 { nc1.kernel / 2 } else { 1 };
        let nc1_p = if nc1.kernel > 1 { nc1_s.div_ceil(2) } else { 0 };
        let src1_t = (n_har + 2 * nc1_p - nc1.kernel) / nc1_s + 1;
        if src0_t != stage0_t || src1_t != stage1_t {
            return Err(SirenError::hardware_failed(format!(
                "gpu: kokoro generator length mismatch (src0={src0_t}/{stage0_t}, src1={src1_t}/{stage1_t})"
            )));
        }

        let use_fused_har = har.is_empty();
        if use_fused_har && !self.use_gpu_har {
            return Err(SirenError::invalid_use(
                "gpu: kokoro decoder received empty har with gpu_har disabled",
            ));
        }
        let n_f0 = f0.len();
        let n_wav = n_f0 * KOKORO_UPS_TOTAL;
        if use_fused_har {
            let expected_har = n_wav / KOKORO_HOP + 1;
            if n_har != expected_har {
                return Err(SirenError::invalid_use(format!(
                    "gpu: kokoro fused har length mismatch (n_har={n_har} != expected {expected_har} for n_f0={n_f0})"
                )));
            }
        }
        let har_phase_cpu = use_fused_har.then(|| stages::compute_har_phase(f0));

        let _lock = self.lock_gpu();
        let t_gpu_sub = tl_on.then(stage_timing::timeline_now_ms);
        let pipes = self.pipes()?;
        let dec_slab = self.decode_slab()?;
        let gen_slab = self.gen_slab()?;
        let rb_slab = self.rb_slab()?;
        let har_lin_wb = if use_fused_har {
            Some(
                self.vk
                    .har_lin_wb
                    .as_ref()
                    .ok_or_else(|| SirenError::hardware_failed("gpu: missing har_lin_wb buffer"))?,
            )
        } else {
            None
        };
        let act_f16 = self.act_fp16;

        let _prof = StageProfileGuard::start(&self.vk.ctx, "gpu_decoder");
        let mut ws = self
            .vk
            .workspace
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stage_c4 = (64 * stage0_t)
            .max(32 * stage1_t)
            .max(273 * t2)
            .max(256 * n_frames);
        let max_wino_c4 = if self.use_winograd {
            let s0 = self.generator.resblocks[0..3]
                .iter()
                .chain(std::iter::once(&self.generator.noise_res[0]))
                .map(|r| r.max_wino_scratch_c4(stage0_t))
                .max()
                .unwrap_or(0);
            let s1 = self.generator.resblocks[3..6]
                .iter()
                .chain(std::iter::once(&self.generator.noise_res[1]))
                .map(|r| r.max_wino_scratch_c4(stage1_t))
                .max()
                .unwrap_or(0);
            s0.max(s1)
        } else {
            0
        };
        ensure_dummy(&self.vk.ctx, &mut ws.dummy)?;
        ensure_dummy_u32(&self.vk.ctx, &mut ws.dummy_u32)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.gb_buf, gb.gb_all.len(), true)?;
        if let Some(ref phase) = har_phase_cpu {
            ensure_f32_slot(&self.vk.ctx, &mut ws.har_f0, n_f0, true)?;
            ensure_f32_slot(&self.vk.ctx, &mut ws.har_phase, phase.len(), true)?;
            ensure_f32_slot(&self.vk.ctx, &mut ws.har_src, n_wav, false)?;
        } else {
            ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_in0, har.len(), true)?;
        }
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_in1, asr.len(), true)?;
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_in2, f0n_pair.len(), true)?;
        let out_elems = if fuse_istft {
            istft_out_len
        } else {
            stage1_t * KOKORO_STFT_CHANNELS
        };
        ensure_f32_slot(&self.vk.ctx, &mut ws.xfer_out0, out_elems, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.har_tc4, 6 * n_har, act_f16, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.dec_out, 128 * t2, act_f16, false)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_carry, 64 * stage0_t, act_f16, false)?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.p1_asr_tc4,
            128 * n_frames,
            act_f16,
            true,
        )?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.p1_asr_res,
            16 * n_frames,
            act_f16,
            false,
        )?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.p1_f0n_tc4, n_frames, act_f16, false)?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.p1_enc_in,
            129 * n_frames,
            act_f16,
            true,
        )?;
        ensure_tc4_slot(
            &self.vk.ctx,
            &mut ws.p1_dec_in,
            273 * n_frames,
            act_f16,
            true,
        )?;
        ensure_tc4_slot_u32(&self.vk.ctx, &mut ws.s_a, stage_c4, act_f16)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_b, stage_c4, act_f16, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_c, stage_c4, act_f16, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_d, stage_c4, act_f16, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_e, stage_c4, act_f16, true)?;
        ensure_tc4_slot(&self.vk.ctx, &mut ws.s_f, stage_c4, act_f16, true)?;
        if max_wino_c4 > 0 {
            let max_adain_c4 = self
                .generator
                .resblocks
                .iter()
                .chain(self.generator.noise_res.iter())
                .map(|r| r.c.div_ceil(4))
                .max()
                .unwrap_or(0);
            ensure_tc4_slot(&self.vk.ctx, &mut ws.wino_v, max_wino_c4, true, true)?;
            ensure_tc4_slot(&self.vk.ctx, &mut ws.wino_m, max_wino_c4, true, false)?;
            ensure_plain_slot(
                &self.vk.ctx,
                &mut ws.adain_stats,
                max_adain_c4.max(1) * 3 * 16,
                false,
            )?;
        }

        let dummy = plain_ref(&ws.dummy);
        let dummy_u32 = ws_ref(&ws.dummy_u32);
        let gb_buf = plain_ref(&ws.gb_buf);
        let har_in = if use_fused_har {
            None
        } else {
            Some(plain_ref(&ws.xfer_in0))
        };
        let har_f0 = use_fused_har.then(|| plain_ref(&ws.har_f0));
        let har_phase = use_fused_har.then(|| plain_ref(&ws.har_phase));
        let har_src = use_fused_har.then(|| plain_ref(&ws.har_src));
        let asr_in = plain_ref(&ws.xfer_in1);
        let f0n_in = plain_ref(&ws.xfer_in2);
        let spec_out = plain_ref(&ws.xfer_out0);
        let har_tc4 = ws_ref(&ws.har_tc4);
        let dec_out = ws_ref(&ws.dec_out);
        let s_carry = ws_ref(&ws.s_carry);
        let asr_tc4 = ws_ref(&ws.p1_asr_tc4);
        let asr_res = ws_ref(&ws.p1_asr_res);
        let f0n_tc4 = ws_ref(&ws.p1_f0n_tc4);
        let enc_in = ws_ref(&ws.p1_enc_in);
        let dec_in = ws_ref(&ws.p1_dec_in);
        let s_a = ws_ref(&ws.s_a);
        let s_b = ws_ref(&ws.s_b);
        let s_c = ws_ref(&ws.s_c);
        let s_d = ws_ref(&ws.s_d);
        let s_e = ws_ref(&ws.s_e);
        let s_f = ws_ref(&ws.s_f);
        let wino_ctx = if max_wino_c4 > 0 {
            Some(WinoDispatchCtx {
                mat_f44: self
                    .vk
                    .wino_mat_f44
                    .as_ref()
                    .expect("wino_mat_f44 must exist"),
                mat_f63: self
                    .vk
                    .wino_mat_f63
                    .as_ref()
                    .expect("wino_mat_f63 must exist"),
                v_slot: ws_ref(&ws.wino_v),
                m_slot: ws_ref(&ws.wino_m),
                stats_buf: plain_ref(&ws.adain_stats),
            })
        } else {
            None
        };

        self.vk.ctx.upload_f32_into(gb_buf, &gb.gb_all)?;
        if let (Some(hf0), Some(hph), Some(phase)) = (har_f0, har_phase, har_phase_cpu.as_deref()) {
            self.vk.ctx.upload_f32_into(hf0, f0)?;
            self.vk.ctx.upload_f32_into(hph, phase)?;
        } else if let Some(hin) = har_in {
            self.vk.ctx.upload_f32_into(hin, har)?;
        }
        self.vk.ctx.upload_f32_into(asr_in, asr)?;
        self.vk.ctx.upload_f32_into(f0n_in, &f0n_pair)?;

        // Merged 1-submit mode records all 3 phases into one VkBatch separated by
        // compute barriers; legacy mode submits each phase separately.
        let mut batch = self.vk.ctx.begin_batch_labeled("gpu_decoder")?;

        // Phase 1: (optional fused har_sinegen + har_stft -> har_tc4) + encode + asr_res + decode[0..3] -> dec_out ([t2, 128]).
        {
            let x_a = s_a;
            let x_b = s_b;
            let b0 = s_c;
            let b1 = s_d;
            let sc0 = s_e;
            let sc1 = s_f;

            batch.barrier_transfer_to_compute();
            for (src, dst, c_orig, c4_cnt, t_len) in [
                (asr_in, asr_tc4, KOKORO_HIDDEN_DIM, 128u32, n_frames),
                (f0n_in, f0n_tc4, 4usize, 1u32, n_frames),
            ] {
                pipes.record_elem_tc4(
                    &mut batch,
                    dummy,
                    dummy,
                    src,
                    &dst.buf,
                    dummy,
                    dummy,
                    ElemTc4Args {
                        op: ElemTc4Op::TcToTc4,
                        n: (t_len as u32) * c4_cnt,
                        d0: c_orig as u32,
                        d1: c4_cnt,
                        d2: 0,
                        d3: 0,
                        param0: 0.0,
                        param1: 0.0,
                        act_fp16: act_f16,
                    },
                )?;
            }
            if let (Some(hf0), Some(hph), Some(hsrc), Some(hlwb)) =
                (har_f0, har_phase, har_src, har_lin_wb)
            {
                pipes.record_har_sinegen(
                    &mut batch,
                    hf0,
                    hph,
                    hlwb,
                    dummy,
                    hsrc,
                    HarSineGenArgs {
                        n_f0: n_f0 as u32,
                        n_wav: n_wav as u32,
                        ups: KOKORO_UPS_TOTAL as u32,
                        seed: KOKORO_DEFAULT_SEED,
                        use_ext_noise: false,
                    },
                )?;
            } else if let Some(hin) = har_in {
                pipes.record_elem_tc4(
                    &mut batch,
                    dummy,
                    dummy,
                    hin,
                    &har_tc4.buf,
                    dummy,
                    dummy,
                    ElemTc4Args {
                        op: ElemTc4Op::TcToTc4,
                        n: (n_har as u32) * 6u32,
                        d0: KOKORO_STFT_CHANNELS as u32,
                        d1: 6u32,
                        d2: 0,
                        d3: 0,
                        param0: 0.0,
                        param1: 0.0,
                        act_fp16: act_f16,
                    },
                )?;
            }
            batch.barrier_compute();
            if let Some(hsrc) = har_src {
                pipes.record_har_stft(
                    &mut batch,
                    hsrc,
                    dummy,
                    &har_tc4.buf,
                    &har_tc4.buf,
                    HarStftArgs {
                        n_wav: n_wav as u32,
                        n_har: n_har as u32,
                        to_tc4: true,
                        out_fp16: act_f16,
                    },
                )?;
            }

            for (src, src_c4, co4_off) in [(asr_tc4, 128u32, 0u32), (f0n_tc4, 1u32, 128u32)] {
                pipes.record_elem_tc4(
                    &mut batch,
                    &src.buf,
                    dummy,
                    dummy,
                    &enc_in.buf,
                    dummy,
                    dummy,
                    ElemTc4Args {
                        op: ElemTc4Op::ConcatChTc4,
                        n: (n_frames as u32) * src_c4,
                        d0: src_c4,
                        d1: 129,
                        d2: co4_off,
                        d3: 0,
                        param0: 0.0,
                        param1: 0.0,
                        act_fp16: act_f16,
                    },
                )?;
            }
            batch.barrier_compute();

            record_adain_resblk_tc4(
                pipes,
                &mut batch,
                dec_slab,
                gb_buf,
                dummy,
                enc_in,
                b0,
                b1,
                sc0,
                sc1,
                x_a,
                &self.decode.encode,
                n_frames,
                enc_gb.0,
                enc_gb.1,
                act_f16,
            )?;

            record_conv1d_tc4(
                pipes,
                &mut batch,
                dec_slab,
                asr_tc4,
                asr_res,
                dummy,
                &self.decode.asr_res,
                n_frames,
                1,
                0,
                1,
                act_f16,
            )?;
            batch.barrier_compute();

            let mut cur_x = x_a;
            let mut nxt_x = x_b;
            for i in 0..3 {
                for (src, src_c4, co4_off) in [
                    (cur_x, 256u32, 0u32),
                    (asr_res, 16u32, 256u32),
                    (f0n_tc4, 1u32, 272u32),
                ] {
                    pipes.record_elem_tc4(
                        &mut batch,
                        &src.buf,
                        dummy,
                        dummy,
                        &dec_in.buf,
                        dummy,
                        dummy,
                        ElemTc4Args {
                            op: ElemTc4Op::ConcatChTc4,
                            n: (n_frames as u32) * src_c4,
                            d0: src_c4,
                            d1: 273,
                            d2: co4_off,
                            d3: 0,
                            param0: 0.0,
                            param1: 0.0,
                            act_fp16: act_f16,
                        },
                    )?;
                }
                batch.barrier_compute();
                record_adain_resblk_tc4(
                    pipes,
                    &mut batch,
                    dec_slab,
                    gb_buf,
                    dummy,
                    dec_in,
                    b0,
                    b1,
                    sc0,
                    sc1,
                    nxt_x,
                    &self.decode.decode012[i],
                    n_frames,
                    dec_gb[i].0,
                    dec_gb[i].1,
                    act_f16,
                )?;
                std::mem::swap(&mut cur_x, &mut nxt_x);
            }

            for (src, src_c4, co4_off) in [
                (cur_x, 256u32, 0u32),
                (asr_res, 16u32, 256u32),
                (f0n_tc4, 1u32, 272u32),
            ] {
                pipes.record_elem_tc4(
                    &mut batch,
                    &src.buf,
                    dummy,
                    dummy,
                    &dec_in.buf,
                    dummy,
                    dummy,
                    ElemTc4Args {
                        op: ElemTc4Op::ConcatChTc4,
                        n: (n_frames as u32) * src_c4,
                        d0: src_c4,
                        d1: 273,
                        d2: co4_off,
                        d3: 0,
                        param0: 0.0,
                        param1: 0.0,
                        act_fp16: act_f16,
                    },
                )?;
            }
            batch.barrier_compute();
            record_adain_resblk_tc4(
                pipes,
                &mut batch,
                gen_slab,
                gb_buf,
                dummy,
                dec_in,
                b0,
                b1,
                sc0,
                sc1,
                dec_out,
                &self.generator.decode3,
                n_frames,
                dec_gb[3].0,
                dec_gb[3].1,
                act_f16,
            )?;
            if self.use_merge_decoder {
                batch.barrier_compute();
            } else {
                batch.submit_and_wait()?;
                batch = self.vk.ctx.begin_batch_labeled("gpu_decoder")?;
            }
        }

        // Phase 2 (6 aliased slots s_a..s_f): stage 0 (512@t2 -> 256@stage0_t) -> s_carry.
        {
            pipes.record_elem_tc4(
                &mut batch,
                &dec_out.buf,
                dummy,
                dummy,
                &s_a.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::LeakyRelu,
                    n: (128 * t2) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 0.1,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            record_conv1d_tc4(
                pipes, &mut batch, gen_slab, har_tc4, s_b, dummy, nc0, n_har, nc0_s, nc0_p, 1,
                act_f16,
            )?;
            batch.barrier_compute();

            let up0 = &self.generator.up0;
            let up0_s = up0.kernel / 2;
            let up0_p = up0_s / 2;
            let (up0_x_u32, up0_x_f32) = if act_f16 {
                (s_a.view_u32(), dummy_u32.view(false))
            } else {
                (dummy_u32.view_u32(), s_a.view(false))
            };
            pipes.record_convt1d_utexel(
                &mut batch,
                slab_w_view_u32(gen_slab),
                up0_x_u32,
                up0_x_f32,
                &gen_slab.p_buf,
                &s_c.buf,
                dummy,
                TexelConvT1dArgs {
                    t_in: t2 as u32,
                    t_out: up0_t as u32,
                    stride: up0_s as u32,
                    padding: up0_p as u32,
                    w_off: up0.w.w_off_u128,
                    c_out: up0.w.c_out,
                    c_in: up0.w.c_in,
                    co4_cnt: up0.w.co4_cnt,
                    ci4_cnt: up0.w.ci4_cnt,
                    kernel: up0.w.kernel,
                    b_f32_off: Some(up0.b),
                    add_y: false,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_a,
                s_d,
                s_e,
                s_f,
                &self.generator.noise_res[0],
                stage0_t,
                &nr_gb[0],
                act_f16,
                wino_ctx.as_ref(),
            )?;

            pipes.record_elem_tc4(
                &mut batch,
                &s_c.buf,
                &s_f.buf,
                dummy,
                &s_b.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (64 * stage0_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 1.0,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_c,
                s_d,
                s_e,
                s_a,
                &self.generator.resblocks[0],
                stage0_t,
                &rb_gb[0],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_c,
                s_d,
                s_e,
                s_f,
                &self.generator.resblocks[1],
                stage0_t,
                &rb_gb[1],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            pipes.record_elem_tc4(
                &mut batch,
                &s_a.buf,
                &s_f.buf,
                dummy,
                &s_c.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (64 * stage0_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 1.0,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_d,
                s_e,
                s_f,
                s_a,
                &self.generator.resblocks[2],
                stage0_t,
                &rb_gb[2],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            pipes.record_elem_tc4(
                &mut batch,
                &s_c.buf,
                &s_a.buf,
                dummy,
                &s_carry.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (64 * stage0_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: INV_3,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();
            if !self.use_merge_decoder {
                batch.submit_and_wait()?;
                batch = self.vk.ctx.begin_batch_labeled("gpu_decoder")?;
            }
        }

        // Phase 3 (6 aliased slots s_a..s_f): stage 1 + conv_post + TC4_TO_TC.
        {
            pipes.record_elem_tc4(
                &mut batch,
                &s_carry.buf,
                dummy,
                dummy,
                &s_a.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::LeakyRelu,
                    n: (64 * stage0_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 0.1,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            record_conv1d_tc4(
                pipes, &mut batch, gen_slab, har_tc4, s_b, dummy, nc1, n_har, nc1_s, nc1_p, 1,
                act_f16,
            )?;
            batch.barrier_compute();

            let up1 = &self.generator.up1;
            let up1_s = up1.kernel / 2;
            let up1_p = up1_s / 2;
            pipes.record_convt1d_direct_texel(
                &mut batch,
                slab_w_view(gen_slab),
                s_a.view(act_f16),
                &gen_slab.p_buf,
                &s_c.buf,
                dummy,
                TexelConvT1dArgs {
                    t_in: stage0_t as u32,
                    t_out: up1_t as u32,
                    stride: up1_s as u32,
                    padding: up1_p as u32,
                    w_off: up1.w.w_off,
                    c_out: up1.w.c_out,
                    c_in: up1.w.c_in,
                    co4_cnt: up1.w.co4_cnt,
                    ci4_cnt: up1.w.ci4_cnt,
                    kernel: up1.w.kernel,
                    b_f32_off: Some(up1.b),
                    add_y: false,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            pipes.record_elem_tc4(
                &mut batch,
                &s_c.buf,
                dummy,
                dummy,
                &s_a.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::ReflectPad1d,
                    n: (32 * stage1_t) as u32,
                    d0: up1_t as u32,
                    d1: 1,
                    d2: stage1_t as u32,
                    d3: 32,
                    param0: 0.0,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_c,
                s_d,
                s_e,
                s_f,
                &self.generator.noise_res[1],
                stage1_t,
                &nr_gb[1],
                act_f16,
                wino_ctx.as_ref(),
            )?;

            pipes.record_elem_tc4(
                &mut batch,
                &s_a.buf,
                &s_f.buf,
                dummy,
                &s_b.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (32 * stage1_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 1.0,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_c,
                s_d,
                s_e,
                s_a,
                &self.generator.resblocks[3],
                stage1_t,
                &rb_gb[3],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_c,
                s_d,
                s_e,
                s_f,
                &self.generator.resblocks[4],
                stage1_t,
                &rb_gb[4],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            pipes.record_elem_tc4(
                &mut batch,
                &s_a.buf,
                &s_f.buf,
                dummy,
                &s_c.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (32 * stage1_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 1.0,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_gen_resblock_tc4(
                pipes,
                &mut batch,
                rb_slab,
                gb_buf,
                dummy,
                s_b,
                s_d,
                s_e,
                s_f,
                s_a,
                &self.generator.resblocks[5],
                stage1_t,
                &rb_gb[5],
                act_f16,
                wino_ctx.as_ref(),
            )?;
            pipes.record_elem_tc4(
                &mut batch,
                &s_c.buf,
                &s_a.buf,
                dummy,
                &s_b.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::AddScale,
                    n: (32 * stage1_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: INV_3,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            pipes.record_elem_tc4(
                &mut batch,
                &s_b.buf,
                dummy,
                dummy,
                &s_c.buf,
                dummy,
                dummy,
                ElemTc4Args {
                    op: ElemTc4Op::LeakyRelu,
                    n: (32 * stage1_t) as u32,
                    d0: 0,
                    d1: 0,
                    d2: 0,
                    d3: 0,
                    param0: 0.01,
                    param1: 0.0,
                    act_fp16: act_f16,
                },
            )?;
            batch.barrier_compute();

            record_conv1d_tc4(
                pipes,
                &mut batch,
                gen_slab,
                s_c,
                s_d,
                dummy,
                &self.generator.conv_post,
                stage1_t,
                1,
                3,
                1,
                act_f16,
            )?;
            batch.barrier_compute();

            if fuse_istft {
                pipes.record_istft_idft(
                    &mut batch,
                    dummy,
                    if act_f16 { dummy } else { &s_d.buf },
                    if act_f16 { &s_d.buf } else { dummy },
                    &s_a.buf,
                    IstftIdftArgs {
                        n_frames: stage1_t as u32,
                        from_tc4: true,
                        in_fp16: act_f16,
                        logmag_sinphase: true,
                    },
                )?;
                batch.barrier_compute();
                pipes.record_istft_ola(
                    &mut batch,
                    &s_a.buf,
                    &s_b.buf,
                    IstftOlaArgs {
                        n_frames: stage1_t as u32,
                        out_len: istft_out_len as u32,
                    },
                )?;
                batch.barrier_compute_to_transfer();
                batch.copy_buffer(&s_b.buf, 0, spec_out, 0, f32_bytes(istft_out_len)? as u64)?;
                batch.submit_and_wait()?;
            } else {
                pipes.record_elem_tc4(
                    &mut batch,
                    &s_d.buf,
                    dummy,
                    dummy,
                    dummy,
                    spec_out,
                    dummy,
                    ElemTc4Args {
                        op: ElemTc4Op::Tc4ToTc,
                        n: (KOKORO_STFT_CHANNELS * stage1_t) as u32,
                        d0: KOKORO_STFT_CHANNELS as u32,
                        d1: 6,
                        d2: 0,
                        d3: 0,
                        param0: 0.0,
                        param1: 0.0,
                        act_fp16: act_f16,
                    },
                )?;
                batch.barrier_compute_to_transfer();
                batch.submit_and_wait()?;
            }
        }

        let out = if fuse_istft {
            let pcm = self.vk.ctx.download_f32(spec_out, istft_out_len)?;
            check_finite("pcm", &pcm)?;
            pcm
        } else {
            let spec = self
                .vk
                .ctx
                .download_f32(spec_out, stage1_t * KOKORO_STFT_CHANNELS)?;
            check_finite("spec", &spec)?;
            spec
        };
        if let Some(t0) = t_gpu_sub {
            stage_timing::record_span("decoder_gpu_submits", "decoder_sub", t0, 0.0, n_frames);
        }
        Ok(out)
    }
}
