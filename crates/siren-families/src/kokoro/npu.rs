// SPDX-License-Identifier: MIT

//! Hexagon NPU implementation of [`KokoroStageRunner`].
//!
//! Pre-packs all heavy Kokoro weights into two DDR slabs (`front_weights_slab` and
//! `dec_weights_slab`), executes each neural stage in 1 FastRPC `EXEC_BATCH` RPC
//! (2 RPCs for prosody due to CPU duration alignment), and runs only tiny scalar/STFT
//! steps (`embedding`, `AdaIN fc`, `f0_conv`/`n_conv`, `har_source`, `istft`) on CPU.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use siren_core::family::{HardwareWaitHook, Route, RouteAbortSignal};
use siren_core::gguf::GgufStream;
use siren_core::{SirenError, SirenResult};
use siren_cpu::CpuPool;
use siren_cpu::ops::layer_norm_inplace;
use siren_cpu::stft::StftPlan;
use siren_hexagon::DspSlab;
use siren_hexagon::owner::{CancelCheck, NpuClientId, NpuOwner, RESUME_VTCM_WAIT_LIMIT};
use siren_hexagon::pack::{
    HMX_TILE_ELEMS, f16_to_f32, pack_hmx_bilstm_whh_f32, pack_hmx_conv1d_weights_f32,
    pack_hmx_convt1d_upsample_weights_f32, pack_hmx_gemm_weights_f32,
};
use siren_hexagon::wire::{
    SIREN_ERR_NONFINITE, SIREN_KFLAG_ADD_RESIDUAL, SIREN_KFLAG_BROADCAST_B,
    SIREN_KFLAG_COMPUTE_STATS, SIREN_KFLAG_DCACHE_CLEAN, SIREN_KFLAG_FUSE_ADAIN_SNAKE,
    SIREN_KFLAG_NO_C3, SIREN_KFLAG_NO_FAST_KERNELS, SIREN_KFLAG_TEST_INJECT_INF,
    SIREN_KFLAG_TEST_INJECT_NAN, SIREN_KFLAG_TEST_NO_AUTO_DCACHE, SIREN_KFLAG_USE_PRECOMP_STATS,
    SIREN_MAX_BATCH_OPS, SIREN_OP_HMX_BIDIR_ATTN, SIREN_OP_HMX_CONV1D_F16,
    SIREN_OP_HMX_CONVT1D_UPS, SIREN_OP_HMX_GEMM_F16, SIREN_OP_HVX_ADA_LAYERNORM,
    SIREN_OP_HVX_ADAIN_LEAKY_1D, SIREN_OP_HVX_ADD_SCALE, SIREN_OP_HVX_BILSTM,
    SIREN_OP_HVX_CONCAT_CH, SIREN_OP_HVX_DW_CONVT1D_K3, SIREN_OP_HVX_GELU_TANH,
    SIREN_OP_HVX_INTERLEAVE_2X, SIREN_OP_HVX_LAYERNORM, SIREN_OP_HVX_LEAKY_RELU,
    SIREN_OP_HVX_REFLECT_PAD_1D, SirenAdainSnakeDesc, SirenBiLstmDesc, SirenKernelIn, as_bytes,
    copy_bytes_to_f32, dsp_op_name, f16_slice_as_bytes, f32_slice_as_bytes,
};

use super::decoder;
use super::runner::{HarSourceOutput, KokoroStageRunner, ProsodyOutput};
use super::stages;
use super::weights::{
    AdaInResBlkWeights, AdaInWeights, AdaLayerNormWeights, BiLstmWeights, Conv1dWeights,
    ConvTranspose1dWeights, GEN_RESBLOCK_DILATIONS, GEN_RESBLOCK_KERNELS, GenResBlockWeights,
    KOKORO_CONTEXT_LEN, KOKORO_DURATION_BINS, KOKORO_EMBD_DIM, KOKORO_FFN_DIM, KOKORO_HEAD_DIM,
    KOKORO_HIDDEN_DIM, KOKORO_HOP, KOKORO_MAX_FRAMES, KOKORO_N_FFT, KOKORO_N_HEADS,
    KOKORO_N_LAYERS, KOKORO_STFT_CHANNELS, KOKORO_STYLE_DIM, KOKORO_TOK_EMBD_DIM,
    KOKORO_VOCAB_SIZE, KokoroAssets, KokoroWeights, LayerNormWeights, LinearWeights, WeightBuf,
    load_voices_stream, read_conv1d_stream, read_depthwise_pool_into, read_layer_norm_stream,
    read_linear_stream, read_m_source_stream, read_tensor_f32_checked,
    read_tensor_f32_checked_into, validate_metadata,
};

const SLAB_ALIGN: usize = 128;
const SQRT1_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
const INV_3: f32 = 1.0 / 3.0;
const DEFAULT_EPS: f32 = 1e-5;
const MAX_ADAIN_GB_PAIRS: usize = 58;
const MAX_ADAIN_CH: usize = 1090;
const STATS_FLOATS: usize = 2 * 1024;
const BILSTM_DESC_COUNT: usize = 6;
const BILSTM_HIDDEN: usize = 256;
const N_CAT: usize = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

#[inline]
fn check_finite_tensor(label: &str, data: &[f32], max_abs_limit: f32) -> SirenResult<()> {
    for &v in data {
        if !v.is_finite() || v.abs() > max_abs_limit {
            return Err(SirenError::hardware_failed(format!(
                "npu: {label} tensor failed finiteness/range check"
            )));
        }
    }
    Ok(())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn make_op(op: u32) -> SirenKernelIn {
    SirenKernelIn {
        op,
        ..SirenKernelIn::default()
    }
}

/// Relative byte offset inside a weight slab before its base DSP VA is known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelGemm {
    tiles_off: usize,
    sw_off: usize,
    bias_off: Option<usize>,
    in_dim: usize,
    out_dim: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelConv1d {
    tiles_off: usize,
    sw_off: usize,
    bias_off: Option<usize>,
    c_in: usize,
    c_out: usize,
    kernel: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelConvT1dUps {
    tiles_off: usize,
    sw_off: usize,
    bias_off: usize,
    c_in: usize,
    c_out: usize,
    kernel: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelDwPool {
    weight_off: usize,
    bias_off: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelLayerNorm {
    weight_off: usize,
    bias_off: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelBiLstm {
    w_ih_fwd_tiles_off: usize,
    sw_ih_fwd_off: usize,
    bias_fwd_off: usize,
    w_ih_bwd_tiles_off: usize,
    sw_ih_bwd_off: usize,
    bias_bwd_off: usize,
    w_hh_fwd_f16_off: usize,
    sw_hh_fwd_off: usize,
    w_hh_bwd_f16_off: usize,
    sw_hh_bwd_off: usize,
    input_size: usize,
    hidden_size: usize,
}

impl RelBiLstm {
    fn to_desc(self, base_va: u64, gates_scratch_va: u64) -> SirenBiLstmDesc {
        SirenBiLstmDesc {
            w_ih_fwd_tiles_va: base_va + self.w_ih_fwd_tiles_off as u64,
            sw_ih_fwd_va: base_va + self.sw_ih_fwd_off as u64,
            bias_fwd_va: base_va + self.bias_fwd_off as u64,
            w_ih_bwd_tiles_va: base_va + self.w_ih_bwd_tiles_off as u64,
            sw_ih_bwd_va: base_va + self.sw_ih_bwd_off as u64,
            bias_bwd_va: base_va + self.bias_bwd_off as u64,
            w_hh_fwd_f16_va: base_va + self.w_hh_fwd_f16_off as u64,
            sw_hh_fwd_va: base_va + self.sw_hh_fwd_off as u64,
            w_hh_bwd_f16_va: base_va + self.w_hh_bwd_f16_off as u64,
            sw_hh_bwd_va: base_va + self.sw_hh_bwd_off as u64,
            gates_scratch_va,
            reserved: [0; 5],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelAdaInResBlk {
    c_in: usize,
    c_out: usize,
    conv1: RelConv1d,
    conv2: RelConv1d,
    conv1x1: Option<RelGemm>,
    pool: Option<RelDwPool>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RelGenResBlock {
    c: usize,
    kernel: usize,
    alpha1_off: [usize; 3],
    alpha2_off: [usize; 3],
    convs1: [RelConv1d; 3],
    convs2: [RelConv1d; 3],
}

/// Zero-allocation calculator for 128-byte aligned slab layouts and total sizes.
struct SlabSizer {
    cursor: usize,
}

impl SlabSizer {
    fn new() -> Self {
        Self { cursor: 0 }
    }

    fn reserve(&mut self, byte_len: usize) -> usize {
        let off = align_up(self.cursor, SLAB_ALIGN);
        self.cursor = off + byte_len;
        off
    }

    fn reserve_f16(&mut self, elems: usize) -> usize {
        self.reserve(elems * 2)
    }

    fn reserve_f32(&mut self, elems: usize) -> usize {
        self.reserve(elems * 4)
    }

    fn reserve_gemm(&mut self, in_dim: usize, out_dim: usize, has_bias: bool) -> RelGemm {
        let nt = out_dim.div_ceil(32);
        let kt = in_dim.div_ceil(32);
        let tiles_off = self.reserve_f16(nt * kt * HMX_TILE_ELEMS);
        let sw_off = self.reserve_f32(nt * 32);
        let bias_off = has_bias.then(|| self.reserve_f32(out_dim));
        RelGemm {
            tiles_off,
            sw_off,
            bias_off,
            in_dim,
            out_dim,
        }
    }

    fn reserve_conv1d(
        &mut self,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        has_bias: bool,
    ) -> RelConv1d {
        let nt = c_out.div_ceil(32);
        let kc = c_in.div_ceil(32);
        let tiles_off = self.reserve_f16(nt * kernel * kc * HMX_TILE_ELEMS);
        let sw_off = self.reserve_f32(nt * 32);
        let bias_off = has_bias.then(|| self.reserve_f32(c_out));
        RelConv1d {
            tiles_off,
            sw_off,
            bias_off,
            c_in,
            c_out,
            kernel,
        }
    }

    fn reserve_convt1d_ups(&mut self, c_in: usize, c_out: usize, kernel: usize) -> RelConvT1dUps {
        let n_mm = kernel * c_out;
        let nt = n_mm.div_ceil(32);
        let kt = c_in.div_ceil(32);
        let tiles_off = self.reserve_f16(nt * kt * HMX_TILE_ELEMS);
        let sw_off = self.reserve_f32(nt * 32);
        let bias_off = self.reserve_f32(c_out);
        RelConvT1dUps {
            tiles_off,
            sw_off,
            bias_off,
            c_in,
            c_out,
            kernel,
        }
    }

    fn reserve_dw_pool(&mut self, channels: usize) -> RelDwPool {
        let weight_off = self.reserve_f32(channels * 3);
        let bias_off = self.reserve_f32(channels);
        RelDwPool {
            weight_off,
            bias_off,
        }
    }

    fn reserve_layer_norm(&mut self, dim: usize) -> RelLayerNorm {
        let weight_off = self.reserve_f32(dim);
        let bias_off = self.reserve_f32(dim);
        RelLayerNorm {
            weight_off,
            bias_off,
        }
    }

    fn reserve_bilstm(&mut self, input_size: usize, hidden_size: usize) -> RelBiLstm {
        let h4 = 4 * hidden_size;
        let ih_nt = h4.div_ceil(32);
        let ih_kt = input_size.div_ceil(32);
        let ih_tiles = ih_nt * ih_kt * HMX_TILE_ELEMS;
        let ih_sw = ih_nt * 32;
        let hh_elems = h4 * hidden_size;

        let w_ih_fwd_tiles_off = self.reserve_f16(ih_tiles);
        let sw_ih_fwd_off = self.reserve_f32(ih_sw);
        let bias_fwd_off = self.reserve_f32(h4);
        let w_ih_bwd_tiles_off = self.reserve_f16(ih_tiles);
        let sw_ih_bwd_off = self.reserve_f32(ih_sw);
        let bias_bwd_off = self.reserve_f32(h4);
        let w_hh_fwd_f16_off = self.reserve_f16(hh_elems);
        let sw_hh_fwd_off = self.reserve_f32(h4);
        let w_hh_bwd_f16_off = self.reserve_f16(hh_elems);
        let sw_hh_bwd_off = self.reserve_f32(h4);

        RelBiLstm {
            w_ih_fwd_tiles_off,
            sw_ih_fwd_off,
            bias_fwd_off,
            w_ih_bwd_tiles_off,
            sw_ih_bwd_off,
            bias_bwd_off,
            w_hh_fwd_f16_off,
            sw_hh_fwd_off,
            w_hh_bwd_f16_off,
            sw_hh_bwd_off,
            input_size,
            hidden_size,
        }
    }

    fn reserve_adain_resblk(
        &mut self,
        c_in: usize,
        c_out: usize,
        has_conv1x1: bool,
        upsample: bool,
    ) -> RelAdaInResBlk {
        let conv1 = self.reserve_conv1d(c_in, c_out, 3, true);
        let conv2 = self.reserve_conv1d(c_out, c_out, 3, true);
        let conv1x1 = has_conv1x1.then(|| self.reserve_gemm(c_in, c_out, false));
        let pool = upsample.then(|| self.reserve_dw_pool(c_in));
        RelAdaInResBlk {
            c_in,
            c_out,
            conv1,
            conv2,
            conv1x1,
            pool,
        }
    }

    fn reserve_gen_resblock(&mut self, c: usize, kernel: usize) -> RelGenResBlock {
        let alpha1_off = [
            self.reserve_f32(c),
            self.reserve_f32(c),
            self.reserve_f32(c),
        ];
        let alpha2_off = [
            self.reserve_f32(c),
            self.reserve_f32(c),
            self.reserve_f32(c),
        ];
        let convs1 = [
            self.reserve_conv1d(c, c, kernel, true),
            self.reserve_conv1d(c, c, kernel, true),
            self.reserve_conv1d(c, c, kernel, true),
        ];
        let convs2 = [
            self.reserve_conv1d(c, c, kernel, true),
            self.reserve_conv1d(c, c, kernel, true),
            self.reserve_conv1d(c, c, kernel, true),
        ];
        RelGenResBlock {
            c,
            kernel,
            alpha1_off,
            alpha2_off,
            convs1,
            convs2,
        }
    }

    fn total_bytes(&self) -> usize {
        align_up(self.cursor.max(4096), 4096)
    }
}

fn compute_front_layout() -> (FrontLayout, usize) {
    let mut s = SlabSizer::new();
    let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
    let layout = FrontLayout {
        token_embd_proj: s.reserve_gemm(KOKORO_TOK_EMBD_DIM, KOKORO_EMBD_DIM, true),
        attn_q: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_EMBD_DIM, true),
        attn_k: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_EMBD_DIM, true),
        attn_v: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_EMBD_DIM, true),
        attn_output: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_EMBD_DIM, true),
        attn_output_norm: s.reserve_layer_norm(KOKORO_EMBD_DIM),
        ffn_up: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_FFN_DIM, true),
        ffn_down: s.reserve_gemm(KOKORO_FFN_DIM, KOKORO_EMBD_DIM, true),
        layer_output_norm: s.reserve_layer_norm(KOKORO_EMBD_DIM),
        text_cnn_conv: [
            s.reserve_conv1d(512, 512, 5, true),
            s.reserve_conv1d(512, 512, 5, true),
            s.reserve_conv1d(512, 512, 5, true),
        ],
        text_cnn_norm: [
            s.reserve_layer_norm(512),
            s.reserve_layer_norm(512),
            s.reserve_layer_norm(512),
        ],
        text_lstm: s.reserve_bilstm(512, 256),
        bert_enc: s.reserve_gemm(KOKORO_EMBD_DIM, KOKORO_HIDDEN_DIM, true),
        dur_lstms: [
            s.reserve_bilstm(n_cat, 256),
            s.reserve_bilstm(n_cat, 256),
            s.reserve_bilstm(n_cat, 256),
        ],
        pred_lstm: s.reserve_bilstm(n_cat, 256),
        duration_proj: s.reserve_gemm(KOKORO_HIDDEN_DIM, KOKORO_DURATION_BINS, true),
        shared_lstm: s.reserve_bilstm(n_cat, 256),
        f0_blocks: [
            s.reserve_adain_resblk(512, 512, false, false),
            s.reserve_adain_resblk(512, 256, true, true),
            s.reserve_adain_resblk(256, 256, false, false),
        ],
        f0_proj: s.reserve_gemm(256, 1, true),
        n_blocks: [
            s.reserve_adain_resblk(512, 512, false, false),
            s.reserve_adain_resblk(512, 256, true, true),
            s.reserve_adain_resblk(256, 256, false, false),
        ],
        n_proj: s.reserve_gemm(256, 1, true),
    };
    (layout, s.total_bytes())
}

fn compute_dec_layout() -> (DecLayout, usize) {
    let mut s = SlabSizer::new();
    let layout = DecLayout {
        asr_res: s.reserve_gemm(512, 64, true),
        encode: s.reserve_adain_resblk(514, 1024, true, false),
        decode: [
            s.reserve_adain_resblk(1090, 1024, true, false),
            s.reserve_adain_resblk(1090, 1024, true, false),
            s.reserve_adain_resblk(1090, 1024, true, false),
            s.reserve_adain_resblk(1090, 512, true, true),
        ],
        ups: [
            s.reserve_convt1d_ups(512, 256, 20),
            s.reserve_convt1d_ups(256, 128, 12),
        ],
        noise_convs_0: s.reserve_conv1d(KOKORO_STFT_CHANNELS, 256, 12, true),
        noise_convs_1: s.reserve_gemm(KOKORO_STFT_CHANNELS, 128, true),
        noise_res: [
            s.reserve_gen_resblock(256, 7),
            s.reserve_gen_resblock(128, 11),
        ],
        resblocks: [
            s.reserve_gen_resblock(256, GEN_RESBLOCK_KERNELS[0]),
            s.reserve_gen_resblock(256, GEN_RESBLOCK_KERNELS[1]),
            s.reserve_gen_resblock(256, GEN_RESBLOCK_KERNELS[2]),
            s.reserve_gen_resblock(128, GEN_RESBLOCK_KERNELS[0]),
            s.reserve_gen_resblock(128, GEN_RESBLOCK_KERNELS[1]),
            s.reserve_gen_resblock(128, GEN_RESBLOCK_KERNELS[2]),
        ],
        conv_post: s.reserve_conv1d(128, KOKORO_STFT_CHANNELS, 7, true),
    };
    (layout, s.total_bytes())
}

/// Zero-staging 128-byte aligned writer that packs tensors straight into a `DspSlab`.
struct SlabWriter<'a> {
    dst: &'a mut [u8],
    cursor: usize,
}

impl<'a> SlabWriter<'a> {
    fn new(dst: &'a mut [u8]) -> Self {
        Self { dst, cursor: 0 }
    }

    fn push_bytes(&mut self, data: &[u8]) -> usize {
        let off = align_up(self.cursor, SLAB_ALIGN);
        let end = off + data.len();
        assert!(
            end <= self.dst.len(),
            "npu slab writer overflow: end {end} > cap {}",
            self.dst.len()
        );
        self.dst[off..end].copy_from_slice(data);
        self.cursor = end;
        off
    }

    fn push_f16_slice(&mut self, data: &[u16]) -> usize {
        self.push_bytes(f16_slice_as_bytes(data))
    }

    fn push_f32_slice(&mut self, data: &[f32]) -> usize {
        self.push_bytes(f32_slice_as_bytes(data))
    }

    fn push_gemm(
        &mut self,
        w: &[f32],
        bias: Option<&[f32]>,
        in_dim: usize,
        out_dim: usize,
    ) -> RelGemm {
        let (tiles, sw) = pack_hmx_gemm_weights_f32(w, out_dim, in_dim);
        let tiles_off = self.push_f16_slice(&tiles);
        let sw_off = self.push_f32_slice(&sw);
        drop(tiles);
        drop(sw);
        let bias_off = bias.map(|b| self.push_f32_slice(b));
        RelGemm {
            tiles_off,
            sw_off,
            bias_off,
            in_dim,
            out_dim,
        }
    }

    fn push_linear(&mut self, l: &LinearWeights, scratch: &mut Vec<f32>) -> RelGemm {
        self.push_gemm(l.weight.as_f32(scratch), Some(&l.bias), l.in_dim, l.out_dim)
    }

    fn push_conv1d_raw(
        &mut self,
        w: &[f32],
        bias: Option<&[f32]>,
        c_in: usize,
        c_out: usize,
        kernel: usize,
    ) -> RelConv1d {
        let (tiles, sw) = pack_hmx_conv1d_weights_f32(w, c_out, c_in, kernel);
        let tiles_off = self.push_f16_slice(&tiles);
        let sw_off = self.push_f32_slice(&sw);
        drop(tiles);
        drop(sw);
        let bias_off = bias.map(|b| self.push_f32_slice(b));
        RelConv1d {
            tiles_off,
            sw_off,
            bias_off,
            c_in,
            c_out,
            kernel,
        }
    }

    fn push_conv1d(&mut self, c: &Conv1dWeights, scratch: &mut Vec<f32>) -> RelConv1d {
        self.push_conv1d_raw(
            c.weight.as_f32(scratch),
            c.bias.as_deref(),
            c.c_in,
            c.c_out,
            c.kernel,
        )
    }

    fn push_conv1x1_as_gemm(&mut self, c: &Conv1dWeights, scratch: &mut Vec<f32>) -> RelGemm {
        debug_assert_eq!(c.kernel, 1);
        self.push_gemm(c.weight.as_f32(scratch), c.bias.as_deref(), c.c_in, c.c_out)
    }

    fn push_convt1d_ups_raw(
        &mut self,
        w: &[f32],
        bias: &[f32],
        c_in: usize,
        c_out: usize,
        kernel: usize,
    ) -> RelConvT1dUps {
        let (tiles, sw) = pack_hmx_convt1d_upsample_weights_f32(w, c_in, c_out, kernel);
        let tiles_off = self.push_f16_slice(&tiles);
        let sw_off = self.push_f32_slice(&sw);
        drop(tiles);
        drop(sw);
        let bias_off = self.push_f32_slice(bias);
        RelConvT1dUps {
            tiles_off,
            sw_off,
            bias_off,
            c_in,
            c_out,
            kernel,
        }
    }

    fn push_convt1d_ups(
        &mut self,
        u: &ConvTranspose1dWeights,
        scratch: &mut Vec<f32>,
    ) -> RelConvT1dUps {
        self.push_convt1d_ups_raw(u.weight.as_f32(scratch), &u.bias, u.c_in, u.c_out, u.kernel)
    }

    fn push_dw_pool_raw(&mut self, w: &[f32], bias: &[f32]) -> RelDwPool {
        let weight_off = self.push_f32_slice(w);
        let bias_off = self.push_f32_slice(bias);
        RelDwPool {
            weight_off,
            bias_off,
        }
    }

    fn push_dw_pool(&mut self, p: &ConvTranspose1dWeights, scratch: &mut Vec<f32>) -> RelDwPool {
        debug_assert_eq!(p.kernel, 3);
        self.push_dw_pool_raw(p.weight.as_f32(scratch), &p.bias)
    }

    fn push_layer_norm(&mut self, ln: &LayerNormWeights) -> RelLayerNorm {
        let weight_off = self.push_f32_slice(&ln.weight);
        let bias_off = self.push_f32_slice(&ln.bias);
        RelLayerNorm {
            weight_off,
            bias_off,
        }
    }

    fn push_bilstm(&mut self, b: &BiLstmWeights, scratch: &mut Vec<f32>) -> RelBiLstm {
        let input_size = b.fwd.input_size;
        let hidden_size = b.fwd.hidden_size;
        let h4 = 4 * hidden_size;
        let (w_ih_fwd, sw_ih_fwd) =
            pack_hmx_gemm_weights_f32(b.fwd.w_ih.as_f32(scratch), h4, input_size);
        let w_ih_fwd_tiles_off = self.push_f16_slice(&w_ih_fwd);
        let sw_ih_fwd_off = self.push_f32_slice(&sw_ih_fwd);
        drop(w_ih_fwd);
        drop(sw_ih_fwd);
        let bias_fwd_off = self.push_f32_slice(&b.fwd.bias);

        let (w_ih_bwd, sw_ih_bwd) =
            pack_hmx_gemm_weights_f32(b.bwd.w_ih.as_f32(scratch), h4, input_size);
        let w_ih_bwd_tiles_off = self.push_f16_slice(&w_ih_bwd);
        let sw_ih_bwd_off = self.push_f32_slice(&sw_ih_bwd);
        drop(w_ih_bwd);
        drop(sw_ih_bwd);
        let bias_bwd_off = self.push_f32_slice(&b.bwd.bias);

        let (w_hh_fwd, sw_hh_fwd) =
            pack_hmx_bilstm_whh_f32(b.fwd.w_hh.as_f32(scratch), hidden_size);
        let w_hh_fwd_f16_off = self.push_f16_slice(&w_hh_fwd);
        let sw_hh_fwd_off = self.push_f32_slice(&sw_hh_fwd);
        drop(w_hh_fwd);
        drop(sw_hh_fwd);

        let (w_hh_bwd, sw_hh_bwd) =
            pack_hmx_bilstm_whh_f32(b.bwd.w_hh.as_f32(scratch), hidden_size);
        let w_hh_bwd_f16_off = self.push_f16_slice(&w_hh_bwd);
        let sw_hh_bwd_off = self.push_f32_slice(&sw_hh_bwd);
        drop(w_hh_bwd);
        drop(sw_hh_bwd);

        RelBiLstm {
            w_ih_fwd_tiles_off,
            sw_ih_fwd_off,
            bias_fwd_off,
            w_ih_bwd_tiles_off,
            sw_ih_bwd_off,
            bias_bwd_off,
            w_hh_fwd_f16_off,
            sw_hh_fwd_off,
            w_hh_bwd_f16_off,
            sw_hh_bwd_off,
            input_size,
            hidden_size,
        }
    }

    fn push_adain_resblk(
        &mut self,
        blk: &AdaInResBlkWeights,
        scratch: &mut Vec<f32>,
    ) -> RelAdaInResBlk {
        let conv1 = self.push_conv1d(&blk.conv1, scratch);
        let conv2 = self.push_conv1d(&blk.conv2, scratch);
        let conv1x1 = blk
            .conv1x1
            .as_ref()
            .map(|c| self.push_conv1x1_as_gemm(c, scratch));
        let pool = blk.pool.as_ref().map(|p| self.push_dw_pool(p, scratch));
        RelAdaInResBlk {
            c_in: blk.conv1.c_in,
            c_out: blk.conv2.c_out,
            conv1,
            conv2,
            conv1x1,
            pool,
        }
    }

    fn push_gen_resblock(
        &mut self,
        rb: &GenResBlockWeights,
        scratch: &mut Vec<f32>,
    ) -> RelGenResBlock {
        let alpha1_off = [
            self.push_f32_slice(&rb.alpha1[0]),
            self.push_f32_slice(&rb.alpha1[1]),
            self.push_f32_slice(&rb.alpha1[2]),
        ];
        let alpha2_off = [
            self.push_f32_slice(&rb.alpha2[0]),
            self.push_f32_slice(&rb.alpha2[1]),
            self.push_f32_slice(&rb.alpha2[2]),
        ];
        let convs1 = [
            self.push_conv1d(&rb.convs1[0], scratch),
            self.push_conv1d(&rb.convs1[1], scratch),
            self.push_conv1d(&rb.convs1[2], scratch),
        ];
        let convs2 = [
            self.push_conv1d(&rb.convs2[0], scratch),
            self.push_conv1d(&rb.convs2[1], scratch),
            self.push_conv1d(&rb.convs2[2], scratch),
        ];
        RelGenResBlock {
            c: rb.c,
            kernel: rb.kernel,
            alpha1_off,
            alpha2_off,
            convs1,
            convs2,
        }
    }

    fn push_gemm_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        in_dim: usize,
        out_dim: usize,
        has_bias: bool,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelGemm> {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight"),
            &[in_dim as u64, out_dim as u64],
            false,
            w_scratch,
        )?;
        let (tiles, sw) = pack_hmx_gemm_weights_f32(w_scratch, out_dim, in_dim);
        let tiles_off = self.push_f16_slice(&tiles);
        let sw_off = self.push_f32_slice(&sw);
        drop(tiles);
        drop(sw);
        let bias_off = if has_bias {
            read_tensor_f32_checked_into(
                gguf,
                &format!("{prefix}.bias"),
                &[out_dim as u64],
                false,
                bias_scratch,
            )?;
            Some(self.push_f32_slice(bias_scratch))
        } else {
            None
        };
        Ok(RelGemm {
            tiles_off,
            sw_off,
            bias_off,
            in_dim,
            out_dim,
        })
    }

    fn push_conv1d_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        has_bias: bool,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelConv1d> {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight"),
            &[kernel as u64, c_in as u64, c_out as u64],
            false,
            w_scratch,
        )?;
        let bias = if has_bias {
            read_tensor_f32_checked_into(
                gguf,
                &format!("{prefix}.bias"),
                &[c_out as u64],
                false,
                bias_scratch,
            )?;
            Some(bias_scratch.as_slice())
        } else {
            None
        };
        Ok(self.push_conv1d_raw(w_scratch, bias, c_in, c_out, kernel))
    }

    fn push_conv1x1_as_gemm_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        has_bias: bool,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelGemm> {
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight"),
            &[1, c_in as u64, c_out as u64],
            false,
            w_scratch,
        )?;
        let bias = if has_bias {
            read_tensor_f32_checked_into(
                gguf,
                &format!("{prefix}.bias"),
                &[c_out as u64],
                false,
                bias_scratch,
            )?;
            Some(bias_scratch.as_slice())
        } else {
            None
        };
        Ok(self.push_gemm(w_scratch, bias, c_in, c_out))
    }

    fn push_convt1d_ups_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        kernel: usize,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelConvT1dUps> {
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
            bias_scratch,
        )?;
        Ok(self.push_convt1d_ups_raw(w_scratch, bias_scratch, c_in, c_out, kernel))
    }

    fn push_layer_norm_stream(
        &mut self,
        gguf: &mut GgufStream,
        weight_name: &str,
        bias_name: &str,
        dim: usize,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelLayerNorm> {
        read_tensor_f32_checked_into(gguf, weight_name, &[dim as u64], false, w_scratch)?;
        read_tensor_f32_checked_into(gguf, bias_name, &[dim as u64], false, bias_scratch)?;
        let weight_off = self.push_f32_slice(w_scratch);
        let bias_off = self.push_f32_slice(bias_scratch);
        Ok(RelLayerNorm {
            weight_off,
            bias_off,
        })
    }

    fn push_bilstm_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        input_size: usize,
        hidden_size: usize,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelBiLstm> {
        let h4 = 4 * hidden_size;

        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight_ih_l0"),
            &[input_size as u64, h4 as u64],
            false,
            w_scratch,
        )?;
        let (w_ih_fwd, sw_ih_fwd) = pack_hmx_gemm_weights_f32(w_scratch, h4, input_size);
        let w_ih_fwd_tiles_off = self.push_f16_slice(&w_ih_fwd);
        let sw_ih_fwd_off = self.push_f32_slice(&sw_ih_fwd);
        drop(w_ih_fwd);
        drop(sw_ih_fwd);
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.bias_l0"),
            &[h4 as u64],
            false,
            bias_scratch,
        )?;
        let bias_fwd_off = self.push_f32_slice(bias_scratch);

        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight_ih_l0_reverse"),
            &[input_size as u64, h4 as u64],
            false,
            w_scratch,
        )?;
        let (w_ih_bwd, sw_ih_bwd) = pack_hmx_gemm_weights_f32(w_scratch, h4, input_size);
        let w_ih_bwd_tiles_off = self.push_f16_slice(&w_ih_bwd);
        let sw_ih_bwd_off = self.push_f32_slice(&sw_ih_bwd);
        drop(w_ih_bwd);
        drop(sw_ih_bwd);
        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.bias_l0_reverse"),
            &[h4 as u64],
            false,
            bias_scratch,
        )?;
        let bias_bwd_off = self.push_f32_slice(bias_scratch);

        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight_hh_l0"),
            &[hidden_size as u64, h4 as u64],
            false,
            w_scratch,
        )?;
        let (w_hh_fwd, sw_hh_fwd) = pack_hmx_bilstm_whh_f32(w_scratch, hidden_size);
        let w_hh_fwd_f16_off = self.push_f16_slice(&w_hh_fwd);
        let sw_hh_fwd_off = self.push_f32_slice(&sw_hh_fwd);
        drop(w_hh_fwd);
        drop(sw_hh_fwd);

        read_tensor_f32_checked_into(
            gguf,
            &format!("{prefix}.weight_hh_l0_reverse"),
            &[hidden_size as u64, h4 as u64],
            false,
            w_scratch,
        )?;
        let (w_hh_bwd, sw_hh_bwd) = pack_hmx_bilstm_whh_f32(w_scratch, hidden_size);
        let w_hh_bwd_f16_off = self.push_f16_slice(&w_hh_bwd);
        let sw_hh_bwd_off = self.push_f32_slice(&sw_hh_bwd);
        drop(w_hh_bwd);
        drop(sw_hh_bwd);

        Ok(RelBiLstm {
            w_ih_fwd_tiles_off,
            sw_ih_fwd_off,
            bias_fwd_off,
            w_ih_bwd_tiles_off,
            sw_ih_bwd_off,
            bias_bwd_off,
            w_hh_fwd_f16_off,
            sw_hh_fwd_off,
            w_hh_bwd_f16_off,
            sw_hh_bwd_off,
            input_size,
            hidden_size,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn push_adain_resblk_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        c_in: usize,
        c_out: usize,
        has_conv1x1: bool,
        upsample: bool,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
        raw_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelAdaInResBlk> {
        let conv1 = self.push_conv1d_stream(
            gguf,
            &format!("{prefix}.conv1"),
            c_in,
            c_out,
            3,
            true,
            w_scratch,
            bias_scratch,
        )?;
        let conv2 = self.push_conv1d_stream(
            gguf,
            &format!("{prefix}.conv2"),
            c_out,
            c_out,
            3,
            true,
            w_scratch,
            bias_scratch,
        )?;
        let conv1x1 = if has_conv1x1 {
            Some(self.push_conv1x1_as_gemm_stream(
                gguf,
                &format!("{prefix}.conv1x1"),
                c_in,
                c_out,
                false,
                w_scratch,
                bias_scratch,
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
                bias_scratch,
            )?;
            Some(self.push_dw_pool_raw(w_scratch, bias_scratch))
        } else {
            None
        };
        Ok(RelAdaInResBlk {
            c_in,
            c_out,
            conv1,
            conv2,
            conv1x1,
            pool,
        })
    }

    fn push_gen_resblock_stream(
        &mut self,
        gguf: &mut GgufStream,
        prefix: &str,
        c: usize,
        kernel: usize,
        w_scratch: &mut Vec<f32>,
        bias_scratch: &mut Vec<f32>,
    ) -> SirenResult<RelGenResBlock> {
        let mut alpha1_off = [0usize; 3];
        for (j, slot) in alpha1_off.iter_mut().enumerate() {
            read_tensor_f32_checked_into(
                gguf,
                &format!("{prefix}.alpha1.{j}"),
                &[c as u64],
                false,
                bias_scratch,
            )?;
            *slot = self.push_f32_slice(bias_scratch);
        }
        let mut alpha2_off = [0usize; 3];
        for (j, slot) in alpha2_off.iter_mut().enumerate() {
            read_tensor_f32_checked_into(
                gguf,
                &format!("{prefix}.alpha2.{j}"),
                &[c as u64],
                false,
                bias_scratch,
            )?;
            *slot = self.push_f32_slice(bias_scratch);
        }
        let convs1 = [
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs1.0"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs1.1"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs1.2"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
        ];
        let convs2 = [
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs2.0"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs2.1"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
            self.push_conv1d_stream(
                gguf,
                &format!("{prefix}.convs2.2"),
                c,
                c,
                kernel,
                true,
                w_scratch,
                bias_scratch,
            )?,
        ];
        Ok(RelGenResBlock {
            c,
            kernel,
            alpha1_off,
            alpha2_off,
            convs1,
            convs2,
        })
    }
}

#[derive(Debug, PartialEq, Eq)]
struct FrontLayout {
    token_embd_proj: RelGemm,
    attn_q: RelGemm,
    attn_k: RelGemm,
    attn_v: RelGemm,
    attn_output: RelGemm,
    attn_output_norm: RelLayerNorm,
    ffn_up: RelGemm,
    ffn_down: RelGemm,
    layer_output_norm: RelLayerNorm,
    text_cnn_conv: [RelConv1d; 3],
    text_cnn_norm: [RelLayerNorm; 3],
    text_lstm: RelBiLstm,
    bert_enc: RelGemm,
    dur_lstms: [RelBiLstm; 3],
    pred_lstm: RelBiLstm,
    duration_proj: RelGemm,
    shared_lstm: RelBiLstm,
    f0_blocks: [RelAdaInResBlk; 3],
    f0_proj: RelGemm,
    n_blocks: [RelAdaInResBlk; 3],
    n_proj: RelGemm,
}

#[derive(Debug, PartialEq, Eq)]
struct DecLayout {
    asr_res: RelGemm,
    encode: RelAdaInResBlk,
    decode: [RelAdaInResBlk; 4],
    ups: [RelConvT1dUps; 2],
    noise_convs_0: RelConv1d,
    noise_convs_1: RelGemm,
    noise_res: [RelGenResBlock; 2],
    resblocks: [RelGenResBlock; 6],
    conv_post: RelConv1d,
}

struct AdaInFcPair {
    norm1: LinearWeights,
    norm2: LinearWeights,
}

struct GenResFc {
    adain1: [LinearWeights; 3],
    adain2: [LinearWeights; 3],
}

fn take_adain_fc(w: &mut AdaInWeights) -> LinearWeights {
    std::mem::replace(
        &mut w.fc,
        LinearWeights {
            weight: WeightBuf::default(),
            bias: Vec::new(),
            in_dim: 0,
            out_dim: 0,
        },
    )
}

fn take_ada_ln_fc(w: &mut AdaLayerNormWeights) -> LinearWeights {
    std::mem::replace(
        &mut w.fc,
        LinearWeights {
            weight: WeightBuf::default(),
            bias: Vec::new(),
            in_dim: 0,
            out_dim: 0,
        },
    )
}

fn take_resblk_fc(b: &mut AdaInResBlkWeights) -> AdaInFcPair {
    AdaInFcPair {
        norm1: take_adain_fc(&mut b.norm1),
        norm2: take_adain_fc(&mut b.norm2),
    }
}

fn take_genres_fc(g: &mut GenResBlockWeights) -> GenResFc {
    GenResFc {
        adain1: [
            take_adain_fc(&mut g.adain1[0]),
            take_adain_fc(&mut g.adain1[1]),
            take_adain_fc(&mut g.adain1[2]),
        ],
        adain2: [
            take_adain_fc(&mut g.adain2[0]),
            take_adain_fc(&mut g.adain2[1]),
            take_adain_fc(&mut g.adain2[2]),
        ],
    }
}

fn read_adain_fc_pair_stream(
    gguf: &mut GgufStream,
    prefix: &str,
    c_in: usize,
    c_out: usize,
) -> SirenResult<AdaInFcPair> {
    Ok(AdaInFcPair {
        norm1: read_linear_stream(
            gguf,
            &format!("{prefix}.norm1.fc"),
            KOKORO_STYLE_DIM,
            c_in * 2,
        )?,
        norm2: read_linear_stream(
            gguf,
            &format!("{prefix}.norm2.fc"),
            KOKORO_STYLE_DIM,
            c_out * 2,
        )?,
    })
}

fn read_gen_res_fc_stream(gguf: &mut GgufStream, prefix: &str, c: usize) -> SirenResult<GenResFc> {
    Ok(GenResFc {
        adain1: [
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain1.0.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain1.1.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain1.2.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
        ],
        adain2: [
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain2.0.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain2.1.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
            read_linear_stream(
                gguf,
                &format!("{prefix}.adain2.2.fc"),
                KOKORO_STYLE_DIM,
                c * 2,
            )?,
        ],
    })
}

struct CpuSideWeights {
    token_embd: Vec<f32>,
    position_embd: Vec<f32>,
    token_embd_norm: LayerNormWeights,
    bert_layer_norm_eps: f32,
    text_embedding: Vec<f32>,
    dur_norms: [LinearWeights; 3],
    f0_fc: [AdaInFcPair; 3],
    n_fc: [AdaInFcPair; 3],
    f0_conv: Conv1dWeights,
    n_conv: Conv1dWeights,
    encode_fc: AdaInFcPair,
    decode_fc: [AdaInFcPair; 4],
    noise_res_fc: [GenResFc; 2],
    resblocks_fc: [GenResFc; 6],
    m_source_weight: Vec<f32>,
    m_source_bias: f32,
}

#[derive(Clone, Copy)]
struct WorkspaceLayout {
    total_bytes: usize,
    style_pred_off: usize,
    dur_gb_off: [usize; 3], // each holds gamma[512] then beta[512] (128B aligned each)
    adain_gb_off: [(usize, usize); MAX_ADAIN_GB_PAIRS], // (gamma_off, beta_off)
    adain_desc_base_off: usize, // contiguous MAX_ADAIN_GB_PAIRS * sizeof(SirenAdainSnakeDesc)
    bilstm_desc_off: [usize; BILSTM_DESC_COUNT],
    stats_off: usize,
    asr_off: usize,
    f0_down_off: usize,
    n_down_off: usize,
    asr_res_off: usize,
    har_off: usize,
    f0_out_off: usize,
    n_out_off: usize,
    spec_out_off: usize,
    gates_off: usize,
    big_off: [usize; 5],
}

impl WorkspaceLayout {
    fn compute(cap_frames: usize, cap_tok: usize) -> Self {
        let mut cur = 0usize;
        let mut alloc = |bytes: usize| -> usize {
            let off = align_up(cur, SLAB_ALIGN);
            cur = off + bytes;
            off
        };

        let style_pred_off = alloc(KOKORO_STYLE_DIM * 4);
        let mut dur_gb_off = [0usize; 3];
        for slot in &mut dur_gb_off {
            let g = alloc(KOKORO_HIDDEN_DIM * 4);
            let _b = alloc(KOKORO_HIDDEN_DIM * 4);
            *slot = g;
        }
        let mut adain_gb_off = [(0usize, 0usize); MAX_ADAIN_GB_PAIRS];
        for slot in &mut adain_gb_off {
            let g = alloc(MAX_ADAIN_CH * 4);
            let b = alloc(MAX_ADAIN_CH * 4);
            *slot = (g, b);
        }
        let adain_desc_base_off =
            alloc(MAX_ADAIN_GB_PAIRS * std::mem::size_of::<SirenAdainSnakeDesc>());
        let mut bilstm_desc_off = [0usize; BILSTM_DESC_COUNT];
        for slot in &mut bilstm_desc_off {
            *slot = alloc(std::mem::size_of::<SirenBiLstmDesc>());
        }
        let stats_off = alloc(STATS_FLOATS * 4);

        let cap_har = cap_frames * 120 + 1;
        let asr_off = alloc(cap_frames * KOKORO_HIDDEN_DIM * 4);
        let f0_down_off = alloc(cap_frames * 4);
        let n_down_off = alloc(cap_frames * 4);
        let asr_res_off = alloc(cap_frames * 64 * 4);
        let har_off = alloc(cap_har * KOKORO_STFT_CHANNELS * 4);
        let f0_out_off = alloc(cap_frames * 2 * 4);
        let n_out_off = alloc(cap_frames * 2 * 4);
        let spec_out_off = alloc(cap_har * KOKORO_STFT_CHANNELS * 4);

        let max_t = cap_frames.max(cap_tok);
        let gates_off = alloc(2 * max_t * 4 * BILSTM_HIDDEN * 4);

        let big_floats = (128 * cap_har)
            .max(cap_tok * KOKORO_FFN_DIM)
            .max(cap_frames * 2048);
        let big_bytes = big_floats * 4;
        let big_off = [
            alloc(big_bytes),
            alloc(big_bytes),
            alloc(big_bytes),
            alloc(big_bytes),
            alloc(big_bytes),
        ];

        Self {
            total_bytes: align_up(cur.max(4096), 4096),
            style_pred_off,
            dur_gb_off,
            adain_gb_off,
            adain_desc_base_off,
            bilstm_desc_off,
            stats_off,
            asr_off,
            f0_down_off,
            n_down_off,
            asr_res_off,
            har_off,
            f0_out_off,
            n_out_off,
            spec_out_off,
            gates_off,
            big_off,
        }
    }

    #[inline]
    fn dur_gamma_off(&self, i: usize) -> usize {
        self.dur_gb_off[i]
    }

    #[inline]
    fn dur_beta_off(&self, i: usize) -> usize {
        self.dur_gb_off[i] + align_up(KOKORO_HIDDEN_DIM * 4, SLAB_ALIGN)
    }

    #[inline]
    fn adain_desc_off(&self, pair_idx: usize) -> usize {
        self.adain_desc_base_off + pair_idx * std::mem::size_of::<SirenAdainSnakeDesc>()
    }
}

struct WorkspaceState {
    cap_frames: usize,
    cap_tok: usize,
    layout: WorkspaceLayout,
    slab: Option<Box<dyn DspSlab>>,
}

impl WorkspaceState {
    fn new() -> Self {
        Self {
            cap_frames: 0,
            cap_tok: 0,
            layout: WorkspaceLayout::compute(1, 1),
            slab: None,
        }
    }

    fn ensure(
        &mut self,
        owner: &NpuOwner,
        need_frames: usize,
        need_tok: usize,
    ) -> SirenResult<(&mut Box<dyn DspSlab>, WorkspaceLayout)> {
        let req_frames = need_frames.clamp(1, KOKORO_MAX_FRAMES);
        let req_tok = need_tok.max(1);
        if self.slab.is_none() || req_frames > self.cap_frames || req_tok > self.cap_tok {
            // Release old slab before allocating the larger one to avoid doubling peak DDR.
            self.slab = None;
            let new_frames = req_frames.max(self.cap_frames).clamp(64, KOKORO_MAX_FRAMES);
            let new_tok = req_tok.max(self.cap_tok).max(64);
            let layout = WorkspaceLayout::compute(new_frames, new_tok);
            let slab = owner.alloc_slab(layout.total_bytes)?;
            self.cap_frames = new_frames;
            self.cap_tok = new_tok;
            self.layout = layout;
            self.slab = Some(slab);
        }
        let slab = self
            .slab
            .as_mut()
            .ok_or_else(|| SirenError::hardware_failed("npu: workspace slab unavailable"))?;
        Ok((slab, self.layout))
    }
}

/// RAII wrapper ensuring an RO slab is removed from `NpuOwner::ro_slabs` strictly
/// BEFORE the underlying `DspSlab` drops and unmaps its DDR allocation.
struct RegisteredRoSlab {
    owner: Arc<NpuOwner>,
    va: u64,
    len: usize,
    slab: Mutex<Box<dyn DspSlab>>,
}

impl RegisteredRoSlab {
    fn new_registered(owner: Arc<NpuOwner>, slab: Box<dyn DspSlab>) -> SirenResult<Self> {
        let va = slab.dsp_va();
        let len = slab.len();
        owner.register_ro_slab(va, len)?;
        Ok(Self {
            owner,
            va,
            len,
            slab: Mutex::new(slab),
        })
    }

    #[inline]
    fn va(&self) -> u64 {
        self.va
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for RegisteredRoSlab {
    fn drop(&mut self) {
        self.owner.unregister_ro_slab(self.va, self.len);
        // `self.slab` drops after `Drop::drop` returns, so unmap always follows unregister.
    }
}

struct PackedWeights {
    front_slab: RegisteredRoSlab,
    front_bytes: usize,
    front_va: u64,
    front: FrontLayout,
    dec_slab: RegisteredRoSlab,
    dec_bytes: usize,
    dec_va: u64,
    dec: DecLayout,
}

/// Precomputed decoder AdaIN `(gamma, beta)` buffers keyed by exact `style_dec` bits.
struct CachedNpuDecoderStyle {
    style_bits: Vec<u32>,
    gb_data: Vec<f32>,
    ranges: [(usize, usize); MAX_ADAIN_GB_PAIRS],
}

impl CachedNpuDecoderStyle {
    #[inline]
    fn matches(&self, style_dec: &[f32]) -> bool {
        self.style_bits.len() == style_dec.len()
            && self
                .style_bits
                .iter()
                .zip(style_dec.iter())
                .all(|(&b, &v)| b == v.to_bits())
    }

    #[inline]
    fn pair(&self, pair_idx: usize) -> &[f32] {
        let (start, len) = self.ranges[pair_idx];
        &self.gb_data[start..start + len]
    }
}

/// Process-wide CLI-only override for NPU C2 fast DSP kernels (`0` = default on, `1` = off, `2` = on).
static CLI_NPU_FAST_KERNELS_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Process-wide CLI-only override for NPU Batch 2 C3 4-thread BiLSTM (`0` = default on, `1` = off, `2` = on).
static CLI_NPU_C3_OVERRIDE: AtomicU8 = AtomicU8::new(0);
/// Test-only non-finite HMX output injection mode (`0` = none, `1` = inf, `2` = nan).
static CLI_TEST_NPU_INJECT_NONFINITE: AtomicU8 = AtomicU8::new(0);

/// Test-only non-finite injection mode for verifying NPU -> GPU/CPU failover on HMX output errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpuInjectNonFinite {
    None,
    Inf,
    Nan,
}

/// Sets a process-wide CLI-only override for NPU fast DSP kernels (`Q6_Wqf32_vmpy_VhfVhf` unpack,
/// double-buffered Conv1d/GEMM, halo reuse, VTCM/UDMA GEMM & ConvT1d).
pub fn set_cli_npu_fast_kernels_override(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_NPU_FAST_KERNELS_OVERRIDE.store(v, Ordering::Relaxed);
}

#[inline]
fn npu_fast_kernels_enabled() -> bool {
    CLI_NPU_FAST_KERNELS_OVERRIDE.load(Ordering::Relaxed) != 1
}

/// Sets a process-wide CLI-only override for NPU Batch 2 C3 4-thread v75 BiLSTM.
pub fn set_cli_npu_c3_override(enabled: Option<bool>) {
    let v = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    CLI_NPU_C3_OVERRIDE.store(v, Ordering::Relaxed);
}

#[inline]
fn npu_c3_enabled() -> bool {
    CLI_NPU_C3_OVERRIDE.load(Ordering::Relaxed) != 1
}

/// Sets a process-wide test-only non-finite HMX output injection mode (`none`/`inf`/`nan`).
pub fn set_cli_test_npu_inject_nonfinite_override(mode: NpuInjectNonFinite) {
    let v = match mode {
        NpuInjectNonFinite::None => 0,
        NpuInjectNonFinite::Inf => 1,
        NpuInjectNonFinite::Nan => 2,
    };
    CLI_TEST_NPU_INJECT_NONFINITE.store(v, Ordering::Relaxed);
}

#[inline]
fn test_npu_inject_nonfinite() -> NpuInjectNonFinite {
    match CLI_TEST_NPU_INJECT_NONFINITE.load(Ordering::Relaxed) {
        1 => NpuInjectNonFinite::Inf,
        2 => NpuInjectNonFinite::Nan,
        _ => NpuInjectNonFinite::None,
    }
}

/// Pure-Rust Hexagon NPU implementation of [`KokoroStageRunner`].
pub struct NpuStageRunner {
    assets: KokoroAssets,
    cpu: CpuSideWeights,
    packed: PackedWeights,
    owner: Arc<NpuOwner>,
    client_id: NpuClientId,
    yielded: AtomicBool,
    abort_signal: Option<Arc<RouteAbortSignal>>,
    job_cancel: Mutex<Option<CancelCheck>>,
    waiting_hook: Mutex<Option<HardwareWaitHook>>,
    npu_wait_limit: Mutex<std::time::Duration>,
    workspace: Mutex<WorkspaceState>,
    dec_style_cache: Mutex<Option<Arc<CachedNpuDecoderStyle>>>,
    style_cache_enabled: bool,
    inject_nonfinite_override: Option<NpuInjectNonFinite>,
    stft_plan: StftPlan,
    pool: CpuPool,
}

impl Drop for NpuStageRunner {
    fn drop(&mut self) {
        self.owner
            .unregister_ro_slab(self.packed.front_va, self.packed.front_bytes);
        self.owner
            .unregister_ro_slab(self.packed.dec_va, self.packed.dec_bytes);
        self.owner.unregister_client(self.client_id);
    }
}

struct ClientInitGuard<'a> {
    owner: &'a NpuOwner,
    client_id: NpuClientId,
    committed: bool,
}

impl<'a> ClientInitGuard<'a> {
    fn new(owner: &'a NpuOwner, client_id: NpuClientId) -> Self {
        Self {
            owner,
            client_id,
            committed: false,
        }
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for ClientInitGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            self.owner.unregister_client(self.client_id);
        }
    }
}

impl NpuStageRunner {
    /// Inserts externally loaded voice style tables into this runner's assets.
    pub fn insert_external_voices(&mut self, voices: Vec<(String, Vec<f32>)>) -> SirenResult<()> {
        for (id, table) in voices {
            self.assets.insert_voice(id, table)?;
        }
        Ok(())
    }

    /// Streams and validates a Kokoro GGUF directly into two DDR weight slabs
    /// without materializing `KokoroWeights` or intermediate staging chunks.
    pub fn load_from_path(
        path: &Path,
        required_voices: &[&str],
        owner: Arc<NpuOwner>,
        threads: usize,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_abort(path, required_voices, owner, threads, None)
    }

    /// Streaming load variant honoring an optional cooperative [`RouteAbortSignal`]
    /// while waiting for VTCM acquisition on the shared [`NpuOwner`].
    pub fn load_from_path_with_abort(
        path: &Path,
        required_voices: &[&str],
        owner: Arc<NpuOwner>,
        threads: usize,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_abort_and_wait(
            path,
            required_voices,
            owner,
            threads,
            abort_signal,
            RESUME_VTCM_WAIT_LIMIT,
        )
    }

    /// Streaming load variant honoring both a cooperative [`RouteAbortSignal`]
    /// and a caller-supplied VTCM busy-wait cap.
    pub fn load_from_path_with_abort_and_wait(
        path: &Path,
        required_voices: &[&str],
        owner: Arc<NpuOwner>,
        threads: usize,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        busy_wait: std::time::Duration,
    ) -> SirenResult<Self> {
        Self::load_from_path_with_abort_wait_and_hook(
            path,
            required_voices,
            owner,
            threads,
            abort_signal,
            busy_wait,
            None,
        )
    }

    /// Streaming load variant honoring a cooperative [`RouteAbortSignal`], a
    /// caller-supplied VTCM busy-wait cap, and an optional waiting callback.
    pub fn load_from_path_with_abort_wait_and_hook(
        path: &Path,
        required_voices: &[&str],
        owner: Arc<NpuOwner>,
        threads: usize,
        abort_signal: Option<&Arc<RouteAbortSignal>>,
        busy_wait: std::time::Duration,
        on_waiting: Option<&HardwareWaitHook>,
    ) -> SirenResult<Self> {
        // Acquire VTCM before touching GGUF so a busy-at-load quick probe does
        // zero model file I/O; ClientInitGuard releases VTCM if GGUF checks fail.
        let client_id = owner.acquire_client_with_hook(
            busy_wait,
            busy_wait,
            false,
            abort_signal,
            on_waiting,
        )?;
        let init_guard = ClientInitGuard::new(&owner, client_id);

        let mut gguf = GgufStream::open(path)?;
        let (bert_layer_norm_eps, sample_rate, default_voice, voice_names, vocab_map) =
            validate_metadata(&gguf)?;
        KokoroWeights::check_stream(&gguf, required_voices)?;

        let mut w_scratch: Vec<f32> = Vec::new();
        let mut bias_scratch: Vec<f32> = Vec::new();
        let mut raw_scratch: Vec<f32> = Vec::new();

        // Pack front-end slab directly from disk stream.
        let (expected_front, front_total) = compute_front_layout();
        let mut front_slab = owner.alloc_slab(front_total)?;
        let front = {
            let mut fw = SlabWriter::new(front_slab.as_mut_slice());
            let n_cat = KOKORO_HIDDEN_DIM + KOKORO_STYLE_DIM;
            let layout = FrontLayout {
                token_embd_proj: fw.push_gemm_stream(
                    &mut gguf,
                    "token_embd_proj",
                    KOKORO_TOK_EMBD_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                attn_q: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.attn_q",
                    KOKORO_EMBD_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                attn_k: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.attn_k",
                    KOKORO_EMBD_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                attn_v: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.attn_v",
                    KOKORO_EMBD_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                attn_output: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.attn_output",
                    KOKORO_EMBD_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                attn_output_norm: fw.push_layer_norm_stream(
                    &mut gguf,
                    "blk.0.attn_output_norm.weight",
                    "blk.0.attn_output_norm.bias",
                    KOKORO_EMBD_DIM,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                ffn_up: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.ffn_up",
                    KOKORO_EMBD_DIM,
                    KOKORO_FFN_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                ffn_down: fw.push_gemm_stream(
                    &mut gguf,
                    "blk.0.ffn_down",
                    KOKORO_FFN_DIM,
                    KOKORO_EMBD_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                layer_output_norm: fw.push_layer_norm_stream(
                    &mut gguf,
                    "blk.0.layer_output_norm.weight",
                    "blk.0.layer_output_norm.bias",
                    KOKORO_EMBD_DIM,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                text_cnn_conv: [
                    fw.push_conv1d_stream(
                        &mut gguf,
                        "a.gen.text.cnn.0.0",
                        512,
                        512,
                        5,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_conv1d_stream(
                        &mut gguf,
                        "a.gen.text.cnn.1.0",
                        512,
                        512,
                        5,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_conv1d_stream(
                        &mut gguf,
                        "a.gen.text.cnn.2.0",
                        512,
                        512,
                        5,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                text_cnn_norm: [
                    fw.push_layer_norm_stream(
                        &mut gguf,
                        "a.gen.text.cnn.0.1.gamma",
                        "a.gen.text.cnn.0.1.beta",
                        512,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_layer_norm_stream(
                        &mut gguf,
                        "a.gen.text.cnn.1.1.gamma",
                        "a.gen.text.cnn.1.1.beta",
                        512,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_layer_norm_stream(
                        &mut gguf,
                        "a.gen.text.cnn.2.1.gamma",
                        "a.gen.text.cnn.2.1.beta",
                        512,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                text_lstm: fw.push_bilstm_stream(
                    &mut gguf,
                    "a.gen.text.lstm",
                    512,
                    256,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                bert_enc: fw.push_gemm_stream(
                    &mut gguf,
                    "a.gen.bert_enc",
                    KOKORO_EMBD_DIM,
                    KOKORO_HIDDEN_DIM,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                dur_lstms: [
                    fw.push_bilstm_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.0",
                        n_cat,
                        256,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_bilstm_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.2",
                        n_cat,
                        256,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    fw.push_bilstm_stream(
                        &mut gguf,
                        "a.gen.pred.text_encoder.lstms.4",
                        n_cat,
                        256,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                pred_lstm: fw.push_bilstm_stream(
                    &mut gguf,
                    "a.gen.pred.lstm",
                    n_cat,
                    256,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                duration_proj: fw.push_gemm_stream(
                    &mut gguf,
                    "a.gen.pred.duration_proj.linear_layer",
                    KOKORO_HIDDEN_DIM,
                    KOKORO_DURATION_BINS,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                shared_lstm: fw.push_bilstm_stream(
                    &mut gguf,
                    "a.gen.pred.shared",
                    n_cat,
                    256,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                f0_blocks: [
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.F0.0",
                        512,
                        512,
                        false,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.F0.1",
                        512,
                        256,
                        true,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.F0.2",
                        256,
                        256,
                        false,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                ],
                f0_proj: fw.push_conv1x1_as_gemm_stream(
                    &mut gguf,
                    "a.gen.pred.F0_proj",
                    256,
                    1,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                n_blocks: [
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.N.0",
                        512,
                        512,
                        false,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.N.1",
                        512,
                        256,
                        true,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    fw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.pred.N.2",
                        256,
                        256,
                        false,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                ],
                n_proj: fw.push_conv1x1_as_gemm_stream(
                    &mut gguf,
                    "a.gen.pred.N_proj",
                    256,
                    1,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
            };
            assert_eq!(layout, expected_front, "front slab layout mismatch");
            assert_eq!(
                align_up(fw.cursor.max(4096), 4096),
                front_total,
                "front slab size mismatch"
            );
            layout
        };
        front_slab.sync_for_device();
        let front_slab = RegisteredRoSlab::new_registered(Arc::clone(&owner), front_slab)?;
        let front_va = front_slab.va();
        let front_len = front_slab.len();
        gguf.shrink_scratch();

        // Pack decoder slab directly from disk stream.
        let (expected_dec, dec_total) = compute_dec_layout();
        let mut dec_slab = owner.alloc_slab(dec_total)?;
        let dec = {
            let mut dw = SlabWriter::new(dec_slab.as_mut_slice());
            let g = "a.gen.dec.generator";
            let layout = DecLayout {
                asr_res: dw.push_conv1x1_as_gemm_stream(
                    &mut gguf,
                    "a.gen.dec.asr_res.0",
                    512,
                    64,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                encode: dw.push_adain_resblk_stream(
                    &mut gguf,
                    "a.gen.dec.encode",
                    514,
                    1024,
                    true,
                    false,
                    &mut w_scratch,
                    &mut bias_scratch,
                    &mut raw_scratch,
                )?,
                decode: [
                    dw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.dec.decode.0",
                        1090,
                        1024,
                        true,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    dw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.dec.decode.1",
                        1090,
                        1024,
                        true,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    dw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.dec.decode.2",
                        1090,
                        1024,
                        true,
                        false,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                    dw.push_adain_resblk_stream(
                        &mut gguf,
                        "a.gen.dec.decode.3",
                        1090,
                        512,
                        true,
                        true,
                        &mut w_scratch,
                        &mut bias_scratch,
                        &mut raw_scratch,
                    )?,
                ],
                ups: [
                    dw.push_convt1d_ups_stream(
                        &mut gguf,
                        &format!("{g}.ups.0"),
                        512,
                        256,
                        20,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_convt1d_ups_stream(
                        &mut gguf,
                        &format!("{g}.ups.1"),
                        256,
                        128,
                        12,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                noise_convs_0: dw.push_conv1d_stream(
                    &mut gguf,
                    &format!("{g}.noise_convs.0"),
                    KOKORO_STFT_CHANNELS,
                    256,
                    12,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                noise_convs_1: dw.push_conv1x1_as_gemm_stream(
                    &mut gguf,
                    &format!("{g}.noise_convs.1"),
                    KOKORO_STFT_CHANNELS,
                    128,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
                noise_res: [
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.noise_res.0"),
                        256,
                        7,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.noise_res.1"),
                        128,
                        11,
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                resblocks: [
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.0"),
                        256,
                        GEN_RESBLOCK_KERNELS[0],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.1"),
                        256,
                        GEN_RESBLOCK_KERNELS[1],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.2"),
                        256,
                        GEN_RESBLOCK_KERNELS[2],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.3"),
                        128,
                        GEN_RESBLOCK_KERNELS[0],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.4"),
                        128,
                        GEN_RESBLOCK_KERNELS[1],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                    dw.push_gen_resblock_stream(
                        &mut gguf,
                        &format!("{g}.resblocks.5"),
                        128,
                        GEN_RESBLOCK_KERNELS[2],
                        &mut w_scratch,
                        &mut bias_scratch,
                    )?,
                ],
                conv_post: dw.push_conv1d_stream(
                    &mut gguf,
                    &format!("{g}.conv_post"),
                    128,
                    KOKORO_STFT_CHANNELS,
                    7,
                    true,
                    &mut w_scratch,
                    &mut bias_scratch,
                )?,
            };
            assert_eq!(layout, expected_dec, "decoder slab layout mismatch");
            assert_eq!(
                align_up(dw.cursor.max(4096), 4096),
                dec_total,
                "decoder slab size mismatch"
            );
            layout
        };
        dec_slab.sync_for_device();
        let dec_slab = RegisteredRoSlab::new_registered(Arc::clone(&owner), dec_slab)?;
        let dec_va = dec_slab.va();
        let dec_len = dec_slab.len();

        // Release transient packing scratch before loading CPU-side weights and voices.
        drop(w_scratch);
        drop(bias_scratch);
        drop(raw_scratch);
        gguf.shrink_scratch();

        let token_embd = read_tensor_f32_checked(
            &mut gguf,
            "token_embd.weight",
            &[KOKORO_EMBD_DIM as u64, KOKORO_VOCAB_SIZE as u64],
            false,
        )?;
        let position_embd = read_tensor_f32_checked(
            &mut gguf,
            "position_embd.weight",
            &[KOKORO_TOK_EMBD_DIM as u64, KOKORO_CONTEXT_LEN as u64],
            false,
        )?;
        let token_embd_norm =
            read_layer_norm_stream(&mut gguf, "token_embd_norm", KOKORO_TOK_EMBD_DIM)?;
        let text_embedding = read_tensor_f32_checked(
            &mut gguf,
            "a.gen.text.embedding.weight",
            &[KOKORO_HIDDEN_DIM as u64, KOKORO_VOCAB_SIZE as u64],
            false,
        )?;
        let dur_norms = [
            read_linear_stream(
                &mut gguf,
                "a.gen.pred.text_encoder.lstms.1.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
            )?,
            read_linear_stream(
                &mut gguf,
                "a.gen.pred.text_encoder.lstms.3.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
            )?,
            read_linear_stream(
                &mut gguf,
                "a.gen.pred.text_encoder.lstms.5.fc",
                KOKORO_STYLE_DIM,
                KOKORO_HIDDEN_DIM * 2,
            )?,
        ];
        let f0_fc = [
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.F0.0", 512, 512)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.F0.1", 512, 256)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.F0.2", 256, 256)?,
        ];
        let n_fc = [
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.N.0", 512, 512)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.N.1", 512, 256)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.pred.N.2", 256, 256)?,
        ];
        let f0_conv = read_conv1d_stream(&mut gguf, "a.gen.dec.F0_conv", 1, 1, 3, true)?;
        let n_conv = read_conv1d_stream(&mut gguf, "a.gen.dec.N_conv", 1, 1, 3, true)?;
        let encode_fc = read_adain_fc_pair_stream(&mut gguf, "a.gen.dec.encode", 514, 1024)?;
        let decode_fc = [
            read_adain_fc_pair_stream(&mut gguf, "a.gen.dec.decode.0", 1090, 1024)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.dec.decode.1", 1090, 1024)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.dec.decode.2", 1090, 1024)?,
            read_adain_fc_pair_stream(&mut gguf, "a.gen.dec.decode.3", 1090, 512)?,
        ];
        let noise_res_fc = [
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.noise_res.0", 256)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.noise_res.1", 128)?,
        ];
        let resblocks_fc = [
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.0", 256)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.1", 256)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.2", 256)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.3", 128)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.4", 128)?,
            read_gen_res_fc_stream(&mut gguf, "a.gen.dec.generator.resblocks.5", 128)?,
        ];
        let (m_source_weight, m_source_bias) =
            read_m_source_stream(&mut gguf, "a.gen.dec.generator")?;

        let voice_refs: Vec<&str> = voice_names.iter().map(String::as_str).collect();
        let voices = load_voices_stream(&mut gguf, &voice_refs, &default_voice)?;
        drop(gguf);

        // Free VTCM/HMX/power votes immediately after load finishes; DDR slabs stay mapped
        // and the next speak (or direct stage call) lazily re-acquires them.
        let _ = owner.release_active_lease(client_id);
        init_guard.commit();
        Ok(Self {
            assets: KokoroAssets {
                sample_rate,
                default_voice,
                voice_names,
                voices,
                vocab_map,
            },
            cpu: CpuSideWeights {
                token_embd,
                position_embd,
                token_embd_norm,
                bert_layer_norm_eps,
                text_embedding,
                dur_norms,
                f0_fc,
                n_fc,
                f0_conv,
                n_conv,
                encode_fc,
                decode_fc,
                noise_res_fc,
                resblocks_fc,
                m_source_weight,
                m_source_bias,
            },
            packed: PackedWeights {
                front_bytes: front_len,
                front_slab,
                front_va,
                front,
                dec_bytes: dec_len,
                dec_slab,
                dec_va,
                dec,
            },
            owner,
            client_id,
            yielded: AtomicBool::new(false),
            abort_signal: None,
            job_cancel: Mutex::new(None),
            waiting_hook: Mutex::new(None),
            npu_wait_limit: Mutex::new(RESUME_VTCM_WAIT_LIMIT),
            workspace: Mutex::new(WorkspaceState::new()),
            dec_style_cache: Mutex::new(None),
            style_cache_enabled: true,
            inject_nonfinite_override: None,
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
            pool: CpuPool::new(threads.clamp(1, 8)),
        })
    }

    /// Pre-packs Kokoro weights into DDR slabs owned by `owner` and drops heavy FP32 copies.
    pub fn new(
        mut weights: KokoroWeights,
        owner: Arc<NpuOwner>,
        threads: usize,
    ) -> SirenResult<Self> {
        let client_id = owner.acquire_client(RESUME_VTCM_WAIT_LIMIT, None)?;
        let init_guard = ClientInitGuard::new(&owner, client_id);
        let mut scratch = Vec::new();

        // Pack front-end slab (BERT, Text CNN, Prosody, F0/N).
        let (expected_front, front_total) = compute_front_layout();
        let mut front_slab = owner.alloc_slab(front_total)?;
        let front = {
            let mut fb = SlabWriter::new(front_slab.as_mut_slice());
            let layout = FrontLayout {
                token_embd_proj: fb.push_linear(&weights.bert.token_embd_proj, &mut scratch),
                attn_q: fb.push_linear(&weights.bert.attn_q, &mut scratch),
                attn_k: fb.push_linear(&weights.bert.attn_k, &mut scratch),
                attn_v: fb.push_linear(&weights.bert.attn_v, &mut scratch),
                attn_output: fb.push_linear(&weights.bert.attn_output, &mut scratch),
                attn_output_norm: fb.push_layer_norm(&weights.bert.attn_output_norm),
                ffn_up: fb.push_linear(&weights.bert.ffn_up, &mut scratch),
                ffn_down: fb.push_linear(&weights.bert.ffn_down, &mut scratch),
                layer_output_norm: fb.push_layer_norm(&weights.bert.layer_output_norm),
                text_cnn_conv: [
                    fb.push_conv1d(&weights.text.cnn[0].conv, &mut scratch),
                    fb.push_conv1d(&weights.text.cnn[1].conv, &mut scratch),
                    fb.push_conv1d(&weights.text.cnn[2].conv, &mut scratch),
                ],
                text_cnn_norm: [
                    fb.push_layer_norm(&weights.text.cnn[0].norm),
                    fb.push_layer_norm(&weights.text.cnn[1].norm),
                    fb.push_layer_norm(&weights.text.cnn[2].norm),
                ],
                text_lstm: fb.push_bilstm(&weights.text.lstm, &mut scratch),
                bert_enc: fb.push_linear(&weights.prosody.bert_enc, &mut scratch),
                dur_lstms: [
                    fb.push_bilstm(&weights.prosody.dur_lstms[0], &mut scratch),
                    fb.push_bilstm(&weights.prosody.dur_lstms[1], &mut scratch),
                    fb.push_bilstm(&weights.prosody.dur_lstms[2], &mut scratch),
                ],
                pred_lstm: fb.push_bilstm(&weights.prosody.pred_lstm, &mut scratch),
                duration_proj: fb.push_linear(&weights.prosody.duration_proj, &mut scratch),
                shared_lstm: fb.push_bilstm(&weights.prosody.shared_lstm, &mut scratch),
                f0_blocks: [
                    fb.push_adain_resblk(&weights.f0n.f0_blocks[0], &mut scratch),
                    fb.push_adain_resblk(&weights.f0n.f0_blocks[1], &mut scratch),
                    fb.push_adain_resblk(&weights.f0n.f0_blocks[2], &mut scratch),
                ],
                f0_proj: fb.push_conv1x1_as_gemm(&weights.f0n.f0_proj, &mut scratch),
                n_blocks: [
                    fb.push_adain_resblk(&weights.f0n.n_blocks[0], &mut scratch),
                    fb.push_adain_resblk(&weights.f0n.n_blocks[1], &mut scratch),
                    fb.push_adain_resblk(&weights.f0n.n_blocks[2], &mut scratch),
                ],
                n_proj: fb.push_conv1x1_as_gemm(&weights.f0n.n_proj, &mut scratch),
            };
            assert_eq!(layout, expected_front, "front slab layout mismatch");
            assert_eq!(
                align_up(fb.cursor.max(4096), 4096),
                front_total,
                "front slab size mismatch"
            );
            layout
        };
        front_slab.sync_for_device();
        let front_slab = RegisteredRoSlab::new_registered(Arc::clone(&owner), front_slab)?;
        let front_va = front_slab.va();
        let front_len = front_slab.len();

        // Extract CPU-side front-end weights and drop heavy FP32 front-end arrays.
        let token_embd = std::mem::take(&mut weights.bert.token_embd);
        let position_embd = std::mem::take(&mut weights.bert.position_embd);
        let token_embd_norm = LayerNormWeights {
            weight: std::mem::take(&mut weights.bert.token_embd_norm.weight),
            bias: std::mem::take(&mut weights.bert.token_embd_norm.bias),
        };
        let bert_layer_norm_eps = weights.bert.layer_norm_eps;
        let text_embedding = std::mem::take(&mut weights.text.embedding);
        let dur_norms = [
            take_ada_ln_fc(&mut weights.prosody.dur_norms[0]),
            take_ada_ln_fc(&mut weights.prosody.dur_norms[1]),
            take_ada_ln_fc(&mut weights.prosody.dur_norms[2]),
        ];
        let f0_fc = [
            take_resblk_fc(&mut weights.f0n.f0_blocks[0]),
            take_resblk_fc(&mut weights.f0n.f0_blocks[1]),
            take_resblk_fc(&mut weights.f0n.f0_blocks[2]),
        ];
        let n_fc = [
            take_resblk_fc(&mut weights.f0n.n_blocks[0]),
            take_resblk_fc(&mut weights.f0n.n_blocks[1]),
            take_resblk_fc(&mut weights.f0n.n_blocks[2]),
        ];

        // Pack decoder slab (asr_res, encode, decode[0..4], ups, noise_convs, noise_res, resblocks, conv_post).
        let (expected_dec, dec_total) = compute_dec_layout();
        let mut dec_slab = owner.alloc_slab(dec_total)?;
        let dec = {
            let mut db = SlabWriter::new(dec_slab.as_mut_slice());
            let g = &weights.decoder.generator;
            let layout = DecLayout {
                asr_res: db.push_conv1x1_as_gemm(&weights.decoder.asr_res, &mut scratch),
                encode: db.push_adain_resblk(&weights.decoder.encode, &mut scratch),
                decode: [
                    db.push_adain_resblk(&weights.decoder.decode[0], &mut scratch),
                    db.push_adain_resblk(&weights.decoder.decode[1], &mut scratch),
                    db.push_adain_resblk(&weights.decoder.decode[2], &mut scratch),
                    db.push_adain_resblk(&weights.decoder.decode[3], &mut scratch),
                ],
                ups: [
                    db.push_convt1d_ups(&g.ups[0], &mut scratch),
                    db.push_convt1d_ups(&g.ups[1], &mut scratch),
                ],
                noise_convs_0: db.push_conv1d(&g.noise_convs[0], &mut scratch),
                noise_convs_1: db.push_conv1x1_as_gemm(&g.noise_convs[1], &mut scratch),
                noise_res: [
                    db.push_gen_resblock(&g.noise_res[0], &mut scratch),
                    db.push_gen_resblock(&g.noise_res[1], &mut scratch),
                ],
                resblocks: [
                    db.push_gen_resblock(&g.resblocks[0], &mut scratch),
                    db.push_gen_resblock(&g.resblocks[1], &mut scratch),
                    db.push_gen_resblock(&g.resblocks[2], &mut scratch),
                    db.push_gen_resblock(&g.resblocks[3], &mut scratch),
                    db.push_gen_resblock(&g.resblocks[4], &mut scratch),
                    db.push_gen_resblock(&g.resblocks[5], &mut scratch),
                ],
                conv_post: db.push_conv1d(&g.conv_post, &mut scratch),
            };
            assert_eq!(layout, expected_dec, "decoder slab layout mismatch");
            assert_eq!(
                align_up(db.cursor.max(4096), 4096),
                dec_total,
                "decoder slab size mismatch"
            );
            layout
        };
        dec_slab.sync_for_device();
        let dec_slab = RegisteredRoSlab::new_registered(Arc::clone(&owner), dec_slab)?;
        let dec_va = dec_slab.va();
        let dec_len = dec_slab.len();

        // Extract CPU-side decoder pieces; remaining heavy FP32 arrays drop at end of `new`.
        let f0_conv = Conv1dWeights {
            weight: std::mem::take(&mut weights.decoder.f0_conv.weight),
            bias: weights.decoder.f0_conv.bias.take(),
            c_in: weights.decoder.f0_conv.c_in,
            c_out: weights.decoder.f0_conv.c_out,
            kernel: weights.decoder.f0_conv.kernel,
        };
        let n_conv = Conv1dWeights {
            weight: std::mem::take(&mut weights.decoder.n_conv.weight),
            bias: weights.decoder.n_conv.bias.take(),
            c_in: weights.decoder.n_conv.c_in,
            c_out: weights.decoder.n_conv.c_out,
            kernel: weights.decoder.n_conv.kernel,
        };
        let encode_fc = take_resblk_fc(&mut weights.decoder.encode);
        let decode_fc = [
            take_resblk_fc(&mut weights.decoder.decode[0]),
            take_resblk_fc(&mut weights.decoder.decode[1]),
            take_resblk_fc(&mut weights.decoder.decode[2]),
            take_resblk_fc(&mut weights.decoder.decode[3]),
        ];
        let noise_res_fc = [
            take_genres_fc(&mut weights.decoder.generator.noise_res[0]),
            take_genres_fc(&mut weights.decoder.generator.noise_res[1]),
        ];
        let resblocks_fc = [
            take_genres_fc(&mut weights.decoder.generator.resblocks[0]),
            take_genres_fc(&mut weights.decoder.generator.resblocks[1]),
            take_genres_fc(&mut weights.decoder.generator.resblocks[2]),
            take_genres_fc(&mut weights.decoder.generator.resblocks[3]),
            take_genres_fc(&mut weights.decoder.generator.resblocks[4]),
            take_genres_fc(&mut weights.decoder.generator.resblocks[5]),
        ];
        let m_source_weight = std::mem::take(&mut weights.decoder.generator.m_source_weight);
        let m_source_bias = weights.decoder.generator.m_source_bias;

        // Free VTCM/HMX/power votes immediately after load finishes; DDR slabs stay mapped
        // and the next speak (or direct stage call) lazily re-acquires them.
        let _ = owner.release_active_lease(client_id);
        init_guard.commit();
        Ok(Self {
            assets: weights.assets,
            cpu: CpuSideWeights {
                token_embd,
                position_embd,
                token_embd_norm,
                bert_layer_norm_eps,
                text_embedding,
                dur_norms,
                f0_fc,
                n_fc,
                f0_conv,
                n_conv,
                encode_fc,
                decode_fc,
                noise_res_fc,
                resblocks_fc,
                m_source_weight,
                m_source_bias,
            },
            packed: PackedWeights {
                front_bytes: front_len,
                front_slab,
                front_va,
                front,
                dec_bytes: dec_len,
                dec_slab,
                dec_va,
                dec,
            },
            owner,
            client_id,
            yielded: AtomicBool::new(false),
            abort_signal: None,
            job_cancel: Mutex::new(None),
            waiting_hook: Mutex::new(None),
            npu_wait_limit: Mutex::new(RESUME_VTCM_WAIT_LIMIT),
            workspace: Mutex::new(WorkspaceState::new()),
            dec_style_cache: Mutex::new(None),
            style_cache_enabled: true,
            inject_nonfinite_override: None,
            stft_plan: StftPlan::new(KOKORO_N_FFT, KOKORO_HOP),
            pool: CpuPool::new(threads.clamp(1, 8)),
        })
    }

    /// Attaches a cooperative abort signal used while waiting on the shared NPU owner queue.
    pub fn with_abort_signal(mut self, signal: Arc<RouteAbortSignal>) -> Self {
        self.abort_signal = Some(signal);
        self
    }

    /// Enables or disables off-path caching of decoder AdaIN `(gamma, beta)` pairs by `style_dec`.
    pub fn with_style_cache(mut self, enabled: bool) -> Self {
        self.style_cache_enabled = enabled;
        self
    }

    /// Overrides test-only non-finite HMX output injection for this runner instance.
    pub fn with_test_inject_nonfinite(mut self, mode: NpuInjectNonFinite) -> Self {
        self.inject_nonfinite_override = Some(mode);
        self
    }

    #[inline]
    fn inject_nonfinite(&self) -> NpuInjectNonFinite {
        self.inject_nonfinite_override
            .unwrap_or_else(test_npu_inject_nonfinite)
    }

    /// Size in bytes of the pre-packed front-end weight slab.
    pub fn front_weights_bytes(&self) -> usize {
        self.packed.front_bytes
    }

    /// Size in bytes of the pre-packed decoder weight slab.
    pub fn dec_weights_bytes(&self) -> usize {
        self.packed.dec_bytes
    }

    /// Allocated byte sizes of `(front_slab, dec_slab)`.
    pub fn weight_slab_sizes(&self) -> (usize, usize) {
        (self.packed.front_bytes, self.packed.dec_bytes)
    }

    /// SHA-256 digests of `(front_slab, dec_slab)` contents.
    pub fn weight_slab_sha256(&self) -> ([u8; 32], [u8; 32]) {
        let front = self
            .packed
            .front_slab
            .slab
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dec = self
            .packed
            .dec_slab
            .slab
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (
            siren_core::sha256::sha256_bytes(front.as_slice()),
            siren_core::sha256::sha256_bytes(dec.as_slice()),
        )
    }

    /// Current workspace slab capacity in bytes (0 if not yet allocated).
    pub fn workspace_bytes(&self) -> usize {
        let ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        ws.slab.as_ref().map_or(0, |s| s.len())
    }

    fn run_batch_checked(&self, stage: &str, mut ops: Vec<SirenKernelIn>) -> SirenResult<()> {
        if self.yielded.load(Ordering::Acquire) {
            return Err(SirenError::hardware_failed("npu: DSP yielded"));
        }
        // Direct NpuStageRunner callers (outside Engine::speak) lazily acquire VTCM for this
        // batch and immediately release it on exit so idle callers never hold VTCM.
        struct DirectLeaseGuard<'a> {
            owner: &'a NpuOwner,
            client_id: NpuClientId,
            active: bool,
        }
        impl Drop for DirectLeaseGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.owner.release_active_lease(self.client_id);
                }
            }
        }
        let mut _direct_lease = DirectLeaseGuard {
            owner: &self.owner,
            client_id: self.client_id,
            active: false,
        };
        if !self.owner.is_client_active(self.client_id) {
            let cancel_check = self
                .job_cancel
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let waiting_hook = self
                .waiting_hook
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            let wait_limit = *self
                .npu_wait_limit
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.owner.acquire_active_lease_with_cancel_and_hook(
                self.client_id,
                wait_limit,
                wait_limit,
                false,
                self.abort_signal.as_ref(),
                cancel_check.as_ref(),
                waiting_hook.as_ref(),
            )?;
            _direct_lease.active = true;
        }
        let n_ops = ops.len();
        if n_ops == 0 || n_ops > SIREN_MAX_BATCH_OPS {
            return Err(SirenError::hardware_failed(format!(
                "npu: stage {stage} op count {n_ops} exceeds limit {SIREN_MAX_BATCH_OPS}"
            )));
        }
        if !npu_fast_kernels_enabled() {
            for op in &mut ops {
                if matches!(
                    op.op,
                    SIREN_OP_HMX_CONV1D_F16
                        | SIREN_OP_HMX_GEMM_F16
                        | SIREN_OP_HMX_CONVT1D_UPS
                        | SIREN_OP_HVX_BILSTM
                ) {
                    op.flags |= SIREN_KFLAG_NO_FAST_KERNELS;
                }
            }
        }
        if !npu_c3_enabled() {
            for op in &mut ops {
                op.flags |= SIREN_KFLAG_NO_C3;
            }
        }
        if self.owner.test_disable_auto_dcache() {
            ops[0].flags |= SIREN_KFLAG_TEST_NO_AUTO_DCACHE;
        }
        if stage == "decoder" {
            let inject_flag = match self.inject_nonfinite() {
                NpuInjectNonFinite::None => 0,
                NpuInjectNonFinite::Inf => SIREN_KFLAG_TEST_INJECT_INF,
                NpuInjectNonFinite::Nan => SIREN_KFLAG_TEST_INJECT_NAN,
            };
            if inject_flag != 0
                && let Some(op) = ops.iter_mut().find(|o| o.op == SIREN_OP_HMX_CONV1D_F16)
            {
                op.flags |= inject_flag;
            }
        }
        let want_stage = siren_core::timing::is_enabled();
        let want_ops = siren_core::timing::is_op_enabled();
        let t0 = want_stage.then(std::time::Instant::now);
        let (bout, op_meta_and_us) = if want_ops {
            self.owner
                .submit_dsp_with_abort(self.abort_signal.as_ref(), move |t| {
                    let mut op_us = vec![0u32; n_ops];
                    let bout = t.run_batch_timed(&ops, Some(&mut op_us))?;
                    Ok((bout, Some((ops, op_us))))
                })?
        } else {
            let bout = self
                .owner
                .submit_dsp_with_abort(self.abort_signal.as_ref(), move |t| t.run_batch(&ops))?;
            (bout, None)
        };
        if let Some((ops_ran, op_us)) = op_meta_and_us {
            let emit_n = if bout.status == 0 {
                bout.ops_run as usize
            } else {
                (bout.failed_op as usize).saturating_add(1)
            };
            for (idx, (op, &us)) in ops_ran.iter().zip(op_us.iter()).take(emit_n).enumerate() {
                let rec = siren_core::timing::OpTimingRecord {
                    stage,
                    index: idx,
                    op: op.op,
                    op_name: dsp_op_name(op.op),
                    m: op.m,
                    n: op.n,
                    k: op.k,
                    kernel: op.kernel,
                    stride: op.stride,
                    dilation: op.dilation,
                    flags: op.flags,
                    elapsed_us: us,
                };
                siren_core::timing::record_op(&rec);
            }
        }
        if bout.status == SIREN_ERR_NONFINITE {
            return Err(SirenError::hardware_failed(format!(
                "kokoro npu {stage}: non-finite HMX/FP16 value (op {} status={})",
                bout.failed_op, bout.status
            )));
        }
        if bout.status != 0 {
            return Err(SirenError::hardware_failed(format!(
                "npu: stage {stage} batch failed at op {} (status {})",
                bout.failed_op, bout.status
            )));
        }
        if let Some(start) = t0 {
            let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
            let dsp_ms = bout.elapsed_us as f64 / 1000.0;
            let label = format!("dsp_{stage}");
            siren_core::timing::record(&label, wall_ms, dsp_ms, n_ops);
            let dcache_in_ms = bout.dcache_start_us as f64 / 1000.0;
            let dcache_out_ms = bout.dcache_end_us as f64 / 1000.0;
            let dcache_ms = dcache_in_ms + dcache_out_ms;
            siren_core::timing::record(
                "dsp_dcache",
                dcache_ms,
                dcache_ms,
                (bout.dcache_start_kib + bout.dcache_end_kib) as usize,
            );
            siren_core::timing::record(
                "dsp_dcache_in",
                dcache_in_ms,
                dcache_in_ms,
                bout.dcache_start_kib as usize,
            );
            siren_core::timing::record(
                "dsp_dcache_out",
                dcache_out_ms,
                dcache_out_ms,
                bout.dcache_end_kib as usize,
            );
        }
        Ok(())
    }

    /// Direct single-threaded dot-product for tiny `m=1` AdaIN style projections
    /// (zero threadpool dispatch, zero weight expansion allocation).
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

    fn eval_fc_gb(&self, fc: &LinearWeights, style: &[f32]) -> Vec<f32> {
        let mut gb = vec![0.0f32; fc.out_dim];
        Self::eval_fc_gb_into(fc, style, &mut gb);
        gb
    }

    fn conv1d_1ch_k3_s2_p1(x: &[f32], n_frames: usize, w: &WeightBuf, bias: f32, out: &mut [f32]) {
        let (w0, w1, w2) = match w {
            WeightBuf::F32(v) => (v[0], v[1], v[2]),
            WeightBuf::F16(v) => (f16_to_f32(v[0]), f16_to_f32(v[1]), f16_to_f32(v[2])),
        };
        let x_len = x.len();
        for (i, dst) in out[..n_frames].iter_mut().enumerate() {
            let base = i as isize * 2 - 1;
            let mut acc = bias;
            if base >= 0 && (base as usize) < x_len {
                acc += x[base as usize] * w0;
            }
            if base + 1 >= 0 && ((base + 1) as usize) < x_len {
                acc += x[(base + 1) as usize] * w1;
            }
            if base + 2 >= 0 && ((base + 2) as usize) < x_len {
                acc += x[(base + 2) as usize] * w2;
            }
            *dst = acc;
        }
    }

    fn write_adain_gb(
        dst: &mut [u8],
        lay: &WorkspaceLayout,
        pair_idx: usize,
        fc: &LinearWeights,
        style: &[f32],
        gb_scratch: &mut Vec<f32>,
    ) -> usize {
        gb_scratch.resize(fc.out_dim, 0.0);
        Self::eval_fc_gb_into(fc, style, &mut gb_scratch[..fc.out_dim]);
        let c = fc.out_dim / 2;
        let (g_off, b_off) = lay.adain_gb_off[pair_idx];
        let g_bytes = f32_slice_as_bytes(&gb_scratch[..c]);
        let b_bytes = f32_slice_as_bytes(&gb_scratch[c..2 * c]);
        dst[g_off..g_off + g_bytes.len()].copy_from_slice(g_bytes);
        dst[b_off..b_off + b_bytes.len()].copy_from_slice(b_bytes);
        b_off + b_bytes.len()
    }

    #[inline]
    fn write_cached_adain_gb(
        dst: &mut [u8],
        lay: &WorkspaceLayout,
        pair_idx: usize,
        gb: &[f32],
    ) -> usize {
        let c = gb.len() / 2;
        let (g_off, b_off) = lay.adain_gb_off[pair_idx];
        let g_bytes = f32_slice_as_bytes(&gb[..c]);
        let b_bytes = f32_slice_as_bytes(&gb[c..2 * c]);
        dst[g_off..g_off + g_bytes.len()].copy_from_slice(g_bytes);
        dst[b_off..b_off + b_bytes.len()].copy_from_slice(b_bytes);
        b_off + b_bytes.len()
    }

    fn compute_decoder_gb(&self, style_dec: &[f32]) -> CachedNpuDecoderStyle {
        let mut gb_data = Vec::with_capacity(40_000);
        let mut ranges = [(0usize, 0usize); MAX_ADAIN_GB_PAIRS];
        let mut p = 0usize;
        let mut push = |fc: &LinearWeights| {
            let start = gb_data.len();
            gb_data.resize(start + fc.out_dim, 0.0);
            Self::eval_fc_gb_into(fc, style_dec, &mut gb_data[start..start + fc.out_dim]);
            ranges[p] = (start, fc.out_dim);
            p += 1;
        };
        push(&self.cpu.encode_fc.norm1);
        push(&self.cpu.encode_fc.norm2);
        for blk_fc in &self.cpu.decode_fc {
            push(&blk_fc.norm1);
            push(&blk_fc.norm2);
        }
        for gr_fc in &self.cpu.noise_res_fc {
            for j in 0..3 {
                push(&gr_fc.adain1[j]);
                push(&gr_fc.adain2[j]);
            }
        }
        for gr_fc in &self.cpu.resblocks_fc {
            for j in 0..3 {
                push(&gr_fc.adain1[j]);
                push(&gr_fc.adain2[j]);
            }
        }
        debug_assert_eq!(p, MAX_ADAIN_GB_PAIRS);
        let style_bits = style_dec.iter().map(|v| v.to_bits()).collect();
        CachedNpuDecoderStyle {
            style_bits,
            gb_data,
            ranges,
        }
    }

    fn get_or_compute_decoder_gb(
        &self,
        style_dec: &[f32],
        record_miss_span: bool,
    ) -> Arc<CachedNpuDecoderStyle> {
        if !self.style_cache_enabled {
            return Arc::new(self.compute_decoder_gb(style_dec));
        }
        {
            let cache = self
                .dec_style_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ref entry) = *cache
                && entry.matches(style_dec)
            {
                return Arc::clone(entry);
            }
        }
        let t_prep = (record_miss_span && siren_core::timing::is_timeline_enabled())
            .then(siren_core::timing::timeline_now_ms);
        let computed = Arc::new(self.compute_decoder_gb(style_dec));
        if let Some(t0) = t_prep {
            siren_core::timing::record_span(
                "decoder_adain_gb_prep",
                "cpu_bg",
                t0,
                0.0,
                computed.gb_data.len(),
            );
        }
        {
            let mut cache = self
                .dec_style_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *cache = Some(Arc::clone(&computed));
        }
        computed
    }

    #[inline]
    fn write_adain_desc(
        dst: &mut [u8],
        lay: &WorkspaceLayout,
        ws_va: u64,
        w_base: u64,
        pair_idx: usize,
        alpha_off: usize,
        in_stats_va: u64,
    ) {
        let (g_off, b_off) = lay.adain_gb_off[pair_idx];
        let desc = SirenAdainSnakeDesc {
            gamma_va: ws_va + g_off as u64,
            beta_va: ws_va + b_off as u64,
            alpha_va: w_base + alpha_off as u64,
            in_stats_va,
            eps: DEFAULT_EPS,
            reserved: [0; 7],
        };
        let off = lay.adain_desc_off(pair_idx);
        let bytes = as_bytes(&desc);
        dst[off..off + bytes.len()].copy_from_slice(bytes);
    }

    #[inline]
    fn write_f32(dst: &mut [u8], off: usize, data: &[f32]) {
        let bytes = f32_slice_as_bytes(data);
        dst[off..off + bytes.len()].copy_from_slice(bytes);
    }

    #[inline]
    fn read_f32(src: &[u8], off: usize, len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; len];
        copy_bytes_to_f32(&src[off..off + len * 4], &mut out);
        out
    }

    #[inline]
    fn write_bilstm_desc(
        dst: &mut [u8],
        desc_off: usize,
        rel: RelBiLstm,
        w_base_va: u64,
        gates_va: u64,
    ) {
        let desc = rel.to_desc(w_base_va, gates_va);
        let bytes = as_bytes(&desc);
        dst[desc_off..desc_off + bytes.len()].copy_from_slice(bytes);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gemm_op(
        ops: &mut Vec<SirenKernelIn>,
        w_base: u64,
        g: RelGemm,
        m: usize,
        a_va: u64,
        residual_va: Option<u64>,
        extra_flags: u32,
        out_va: u64,
    ) {
        let mut op = make_op(SIREN_OP_HMX_GEMM_F16);
        op.flags = extra_flags
            | if residual_va.is_some() {
                SIREN_KFLAG_ADD_RESIDUAL
            } else {
                0
            };
        op.m = m as u32;
        op.n = g.out_dim as u32;
        op.k = g.in_dim as u32;
        op.a_va = a_va;
        op.b_va = w_base + g.tiles_off as u64;
        op.c_va = w_base + g.sw_off as u64;
        op.d_va = g.bias_off.map_or(0, |o| w_base + o as u64);
        op.e_va = residual_va.unwrap_or(0);
        op.out_va = out_va;
        ops.push(op);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_conv1d_op(
        ops: &mut Vec<SirenKernelIn>,
        w_base: u64,
        c: RelConv1d,
        t_in: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        a_va: u64,
        residual_va: Option<u64>,
        stats_va: Option<u64>,
        extra_flags: u32,
        out_va: u64,
    ) {
        let mut op = make_op(SIREN_OP_HMX_CONV1D_F16);
        op.flags = extra_flags
            | if residual_va.is_some() {
                SIREN_KFLAG_ADD_RESIDUAL
            } else {
                0
            }
            | if stats_va.is_some() {
                SIREN_KFLAG_COMPUTE_STATS
            } else {
                0
            };
        op.m = t_in as u32;
        op.n = c.c_out as u32;
        op.k = c.c_in as u32;
        op.kernel = c.kernel as u32;
        op.stride = stride as u32;
        op.pad = pad as u32;
        op.dilation = dilation as u32;
        op.groups = 1;
        op.a_va = a_va;
        op.b_va = w_base + c.tiles_off as u64;
        op.c_va = w_base + c.sw_off as u64;
        op.d_va = c.bias_off.map_or(0, |o| w_base + o as u64);
        op.e_va = residual_va.unwrap_or(0);
        op.f_va = stats_va.unwrap_or(0);
        op.out_va = out_va;
        ops.push(op);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_adain_resblk(
        ops: &mut Vec<SirenKernelIn>,
        w_base: u64,
        ws_va: u64,
        lay: &WorkspaceLayout,
        blk: RelAdaInResBlk,
        norm_pair_base: usize,
        t_in: usize,
        x_in_va: u64,
        tmp0_va: u64,
        tmp1_va: u64,
        tmp2_va: u64,
    ) -> (u64, usize) {
        // norm1 + leaky_relu(0.2): x_in -> tmp0
        let (g1, b1) = lay.adain_gb_off[norm_pair_base];
        let mut n1 = make_op(SIREN_OP_HVX_ADAIN_LEAKY_1D);
        n1.m = t_in as u32;
        n1.n = blk.c_in as u32;
        n1.fparam0 = DEFAULT_EPS;
        n1.fparam1 = 0.2;
        n1.a_va = x_in_va;
        n1.b_va = ws_va + g1 as u64;
        n1.c_va = ws_va + b1 as u64;
        n1.out_va = tmp0_va;
        ops.push(n1);

        // Optional depthwise upsample pool: tmp0 -> tmp1
        let (r_va, t_out) = if let Some(pool) = blk.pool {
            let mut dw = make_op(SIREN_OP_HVX_DW_CONVT1D_K3);
            dw.m = t_in as u32;
            dw.n = blk.c_in as u32;
            dw.a_va = tmp0_va;
            dw.b_va = w_base + pool.weight_off as u64;
            dw.d_va = w_base + pool.bias_off as u64;
            dw.out_va = tmp1_va;
            ops.push(dw);
            (tmp1_va, t_in * 2)
        } else {
            (tmp0_va, t_in)
        };

        // conv1 (k=3, p=1): r -> tmp2
        Self::push_conv1d_op(
            ops, w_base, blk.conv1, t_out, 1, 1, 1, r_va, None, None, 0, tmp2_va,
        );

        // norm2 + leaky_relu(0.2): tmp2 -> tmp0
        let (g2, b2) = lay.adain_gb_off[norm_pair_base + 1];
        let mut n2 = make_op(SIREN_OP_HVX_ADAIN_LEAKY_1D);
        n2.m = t_out as u32;
        n2.n = blk.c_out as u32;
        n2.fparam0 = DEFAULT_EPS;
        n2.fparam1 = 0.2;
        n2.a_va = tmp2_va;
        n2.b_va = ws_va + g2 as u64;
        n2.c_va = ws_va + b2 as u64;
        n2.out_va = tmp0_va;
        ops.push(n2);

        // conv2 (k=3, p=1): tmp0 -> tmp2
        Self::push_conv1d_op(
            ops, w_base, blk.conv2, t_out, 1, 1, 1, tmp0_va, None, None, 0, tmp2_va,
        );

        // Shortcut: optional interleave_2x (x_in -> tmp1), then optional conv1x1 (-> tmp0)
        let sc_src_va = if blk.pool.is_some() {
            let mut il = make_op(SIREN_OP_HVX_INTERLEAVE_2X);
            il.m = t_in as u32;
            il.n = blk.c_in as u32;
            il.a_va = x_in_va;
            il.out_va = tmp1_va;
            ops.push(il);
            tmp1_va
        } else {
            x_in_va
        };

        let sc_va = if let Some(c1x1) = blk.conv1x1 {
            Self::push_gemm_op(ops, w_base, c1x1, t_out, sc_src_va, None, 0, tmp0_va);
            tmp0_va
        } else {
            sc_src_va
        };

        // out = (h2 + sc) * SQRT1_2, in-place on tmp2 (distinct from sc_va)
        let mut add = make_op(SIREN_OP_HVX_ADD_SCALE);
        add.m = t_out as u32;
        add.n = blk.c_out as u32;
        add.fparam0 = SQRT1_2;
        add.fparam1 = SQRT1_2;
        add.a_va = tmp2_va;
        add.b_va = sc_va;
        add.out_va = tmp2_va;
        ops.push(add);

        (tmp2_va, t_out)
    }

    #[allow(clippy::too_many_arguments)]
    fn push_gen_resblock(
        ops: &mut Vec<SirenKernelIn>,
        w_base: u64,
        ws_va: u64,
        lay: &WorkspaceLayout,
        rb: RelGenResBlock,
        norm_pair_base: usize,
        t_len: usize,
        x_in_va: u64,
        mut buf_x_va: u64,
        mut buf_xt_va: u64,
        buf_h_va: u64,
        final_out_override: Option<u64>,
    ) -> u64 {
        let stats_va = ws_va + lay.stats_off as u64;
        let k = rb.kernel;
        let pad2 = (k - 1) / 2;

        for j in 0..3 {
            let dil = GEN_RESBLOCK_DILATIONS[j];
            let pad1 = (k * dil - dil) / 2;
            let src_x = if j == 0 { x_in_va } else { buf_x_va };

            // Fused (adain1 + snake1 + convs1[j]) in VTCM: src_x -> buf_h with COMPUTE_STATS
            let f1 = SIREN_KFLAG_FUSE_ADAIN_SNAKE
                | if j > 0 {
                    SIREN_KFLAG_USE_PRECOMP_STATS
                } else {
                    0
                };
            Self::push_conv1d_op(
                ops,
                w_base,
                rb.convs1[j],
                t_len,
                1,
                pad1,
                dil,
                src_x,
                None,
                Some(stats_va),
                f1,
                buf_h_va,
            );
            ops.last_mut().expect("conv1d just pushed").aux_va =
                ws_va + lay.adain_desc_off(norm_pair_base + j * 2) as u64;

            // Fused (adain2 + snake2 + convs2[j] + residual) in VTCM:
            // reads buf_h_va (+ aliasing stats_va) and residual src_x, writes non-aliasing dst_va!
            let dst_va = if j == 2 {
                final_out_override.unwrap_or(buf_xt_va)
            } else {
                buf_xt_va
            };
            let need_stats = j < 2;
            let f2 = SIREN_KFLAG_FUSE_ADAIN_SNAKE | SIREN_KFLAG_USE_PRECOMP_STATS;
            Self::push_conv1d_op(
                ops,
                w_base,
                rb.convs2[j],
                t_len,
                1,
                pad2,
                1,
                buf_h_va,
                Some(src_x),
                need_stats.then_some(stats_va),
                f2,
                dst_va,
            );
            ops.last_mut().expect("conv1d just pushed").aux_va =
                ws_va + lay.adain_desc_off(norm_pair_base + j * 2 + 1) as u64;

            if j == 2 && final_out_override.is_some() {
                return dst_va;
            }
            std::mem::swap(&mut buf_x_va, &mut buf_xt_va);
        }
        buf_x_va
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
}

impl KokoroStageRunner for NpuStageRunner {
    fn route(&self) -> Route {
        Route::Npu
    }

    fn assets(&self) -> &KokoroAssets {
        &self.assets
    }

    fn run_bert(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Err(SirenError::invalid_use("kokoro: empty token list"));
        }

        // CPU: token + pos embedding lookup + token_embd_norm.
        let mut emb = vec![0.0f32; n_tok * KOKORO_TOK_EMBD_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok_off = (tok as usize) * KOKORO_EMBD_DIM;
            let pos_off = t * KOKORO_TOK_EMBD_DIM;
            let dst = &mut emb[t * KOKORO_TOK_EMBD_DIM..(t + 1) * KOKORO_TOK_EMBD_DIM];
            for d in 0..KOKORO_TOK_EMBD_DIM {
                dst[d] = self.cpu.token_embd[tok_off + d] + self.cpu.position_embd[pos_off + d];
            }
        }
        layer_norm_inplace(
            &mut emb,
            Some(&self.cpu.token_embd_norm.weight),
            Some(&self.cpu.token_embd_norm.bias),
            n_tok,
            KOKORO_TOK_EMBD_DIM,
            self.cpu.bert_layer_norm_eps,
        );

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let (slab, lay) = ws.ensure(&self.owner, 1, n_tok)?;
        let ws_va = slab.dsp_va();
        let w_base = self.packed.front_va;
        let f = &self.packed.front;

        let b0 = ws_va + lay.big_off[0] as u64;
        let b1 = ws_va + lay.big_off[1] as u64;
        let b2 = ws_va + lay.big_off[2] as u64;
        let b3 = ws_va + lay.big_off[3] as u64;
        let b4 = ws_va + lay.big_off[4] as u64;

        Self::write_f32(slab.as_mut_slice(), lay.big_off[1], &emb);
        slab.sync_range_for_device(lay.big_off[1], emb.len() * 4);

        let eps = self.cpu.bert_layer_norm_eps;
        let mut ops = Vec::with_capacity(1 + KOKORO_N_LAYERS * 10);
        // token_embd_proj: b1 [n_tok, 128] -> b0 [n_tok, 768]
        Self::push_gemm_op(&mut ops, w_base, f.token_embd_proj, n_tok, b1, None, 0, b0);

        for layer_idx in 0..KOKORO_N_LAYERS {
            Self::push_gemm_op(&mut ops, w_base, f.attn_q, n_tok, b0, None, 0, b1);
            Self::push_gemm_op(&mut ops, w_base, f.attn_k, n_tok, b0, None, 0, b2);
            Self::push_gemm_op(&mut ops, w_base, f.attn_v, n_tok, b0, None, 0, b3);

            let mut attn = make_op(SIREN_OP_HMX_BIDIR_ATTN);
            attn.m = n_tok as u32;
            attn.groups = KOKORO_N_HEADS as u32;
            attn.head_dim = KOKORO_HEAD_DIM as u32;
            attn.a_va = b1;
            attn.b_va = b2;
            attn.c_va = b3;
            attn.out_va = b4;
            ops.push(attn);

            // attn_output + residual (b4, residual=b0 -> b1)
            Self::push_gemm_op(&mut ops, w_base, f.attn_output, n_tok, b4, Some(b0), 0, b1);

            // attn_output_norm (b1 -> b0)
            let mut ln1 = make_op(SIREN_OP_HVX_LAYERNORM);
            ln1.m = n_tok as u32;
            ln1.n = KOKORO_EMBD_DIM as u32;
            ln1.fparam0 = eps;
            ln1.a_va = b1;
            ln1.b_va = w_base + f.attn_output_norm.weight_off as u64;
            ln1.c_va = w_base + f.attn_output_norm.bias_off as u64;
            ln1.out_va = b0;
            ops.push(ln1);

            // ffn_up (b0 -> b1) + gelu_tanh (b1 -> b1) + ffn_down+residual (b1, res=b0 -> b2)
            Self::push_gemm_op(&mut ops, w_base, f.ffn_up, n_tok, b0, None, 0, b1);

            let mut gelu = make_op(SIREN_OP_HVX_GELU_TANH);
            gelu.m = n_tok as u32;
            gelu.n = KOKORO_FFN_DIM as u32;
            gelu.a_va = b1;
            gelu.out_va = b1;
            ops.push(gelu);

            Self::push_gemm_op(&mut ops, w_base, f.ffn_down, n_tok, b1, Some(b0), 0, b2);

            let mut ln2 = make_op(SIREN_OP_HVX_LAYERNORM);
            ln2.flags = if layer_idx + 1 == KOKORO_N_LAYERS {
                SIREN_KFLAG_DCACHE_CLEAN
            } else {
                0
            };
            ln2.m = n_tok as u32;
            ln2.n = KOKORO_EMBD_DIM as u32;
            ln2.fparam0 = eps;
            ln2.a_va = b2;
            ln2.b_va = w_base + f.layer_output_norm.weight_off as u64;
            ln2.c_va = w_base + f.layer_output_norm.bias_off as u64;
            ln2.out_va = b0;
            ops.push(ln2);
        }

        self.run_batch_checked("bert", ops)?;
        let out_len = n_tok * KOKORO_EMBD_DIM;
        slab.sync_range_for_host(lay.big_off[0], out_len * 4);
        Ok(Self::read_f32(slab.as_slice(), lay.big_off[0], out_len))
    }

    fn run_text_cnn(&self, tokens: &[i32]) -> SirenResult<Vec<f32>> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Err(SirenError::invalid_use("kokoro: empty token list"));
        }

        let mut x_tc = vec![0.0f32; n_tok * KOKORO_HIDDEN_DIM];
        for (t, &tok) in tokens.iter().enumerate() {
            let src_off = (tok as usize) * KOKORO_HIDDEN_DIM;
            let dst_off = t * KOKORO_HIDDEN_DIM;
            x_tc[dst_off..dst_off + KOKORO_HIDDEN_DIM]
                .copy_from_slice(&self.cpu.text_embedding[src_off..src_off + KOKORO_HIDDEN_DIM]);
        }

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let (slab, lay) = ws.ensure(&self.owner, 1, n_tok)?;
        let ws_va = slab.dsp_va();
        let w_base = self.packed.front_va;
        let f = &self.packed.front;
        let b0 = ws_va + lay.big_off[0] as u64;
        let b1 = ws_va + lay.big_off[1] as u64;

        Self::write_f32(slab.as_mut_slice(), lay.big_off[0], &x_tc);
        slab.sync_range_for_device(lay.big_off[0], x_tc.len() * 4);

        let mut ops = Vec::with_capacity(9);
        for i in 0..3 {
            Self::push_conv1d_op(
                &mut ops,
                w_base,
                f.text_cnn_conv[i],
                n_tok,
                1,
                2,
                1,
                b0,
                None,
                None,
                0,
                b1,
            );
            let mut ln = make_op(SIREN_OP_HVX_LAYERNORM);
            ln.m = n_tok as u32;
            ln.n = KOKORO_HIDDEN_DIM as u32;
            ln.fparam0 = DEFAULT_EPS;
            ln.a_va = b1;
            ln.b_va = w_base + f.text_cnn_norm[i].weight_off as u64;
            ln.c_va = w_base + f.text_cnn_norm[i].bias_off as u64;
            ln.out_va = b0;
            ops.push(ln);

            let mut lr = make_op(SIREN_OP_HVX_LEAKY_RELU);
            lr.flags = if i == 2 { SIREN_KFLAG_DCACHE_CLEAN } else { 0 };
            lr.m = n_tok as u32;
            lr.n = KOKORO_HIDDEN_DIM as u32;
            lr.fparam0 = 0.2;
            lr.a_va = b0;
            lr.out_va = b0;
            ops.push(lr);
        }

        self.run_batch_checked("text_cnn", ops)?;
        let out_len = n_tok * KOKORO_HIDDEN_DIM;
        slab.sync_range_for_host(lay.big_off[0], out_len * 4);
        Ok(Self::read_f32(slab.as_slice(), lay.big_off[0], out_len))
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
            return Err(SirenError::invalid_use("kokoro: empty token count"));
        }

        let dur_gb: [Vec<f32>; 3] = [
            self.eval_fc_gb(&self.cpu.dur_norms[0], style_pred),
            self.eval_fc_gb(&self.cpu.dur_norms[1], style_pred),
            self.eval_fc_gb(&self.cpu.dur_norms[2], style_pred),
        ];

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let w_base = self.packed.front_va;
        let f = &self.packed.front;

        // Batch 1: bert_enc + 3x(dur_lstm + ada_ln + concat) + pred_lstm + duration_proj.
        let (logits, x_final) = {
            let (slab, lay) = ws.ensure(&self.owner, 1, n_tok)?;
            let ws_va = slab.dsp_va();
            let gates_va = ws_va + lay.gates_off as u64;
            let style_va = ws_va + lay.style_pred_off as u64;
            let b0 = ws_va + lay.big_off[0] as u64;
            let b1 = ws_va + lay.big_off[1] as u64;
            let b2 = ws_va + lay.big_off[2] as u64;

            {
                let dst = slab.as_mut_slice();
                Self::write_f32(dst, lay.big_off[0], bert);
                Self::write_f32(dst, lay.style_pred_off, style_pred);
                for (il, gb) in dur_gb.iter().enumerate() {
                    Self::write_f32(dst, lay.dur_gamma_off(il), &gb[..KOKORO_HIDDEN_DIM]);
                    Self::write_f32(
                        dst,
                        lay.dur_beta_off(il),
                        &gb[KOKORO_HIDDEN_DIM..2 * KOKORO_HIDDEN_DIM],
                    );
                }
                for il in 0..3 {
                    Self::write_bilstm_desc(
                        dst,
                        lay.bilstm_desc_off[il],
                        f.dur_lstms[il],
                        w_base,
                        gates_va,
                    );
                }
                Self::write_bilstm_desc(dst, lay.bilstm_desc_off[3], f.pred_lstm, w_base, gates_va);
            }
            let desc_size = std::mem::size_of::<SirenBiLstmDesc>();
            slab.sync_range_for_device(lay.big_off[0], bert.len() * 4);
            slab.sync_range_for_device(lay.style_pred_off, style_pred.len() * 4);
            slab.sync_range_for_device(
                lay.dur_gamma_off(0),
                (lay.dur_beta_off(2) + KOKORO_HIDDEN_DIM * 4) - lay.dur_gamma_off(0),
            );
            slab.sync_range_for_device(
                lay.bilstm_desc_off[0],
                (lay.bilstm_desc_off[3] + desc_size) - lay.bilstm_desc_off[0],
            );

            let mut ops = Vec::with_capacity(13);
            // bert_enc: b0 [n_tok, 768] -> b1 [n_tok, 512]
            Self::push_gemm_op(&mut ops, w_base, f.bert_enc, n_tok, b0, None, 0, b1);

            let mut cat0 = make_op(SIREN_OP_HVX_CONCAT_CH);
            cat0.flags = SIREN_KFLAG_BROADCAST_B;
            cat0.m = n_tok as u32;
            cat0.n = KOKORO_HIDDEN_DIM as u32;
            cat0.k = KOKORO_STYLE_DIM as u32;
            cat0.a_va = b1;
            cat0.b_va = style_va;
            cat0.out_va = b0;
            ops.push(cat0);

            for il in 0..3 {
                let mut lstm = make_op(SIREN_OP_HVX_BILSTM);
                lstm.m = n_tok as u32;
                lstm.n = f.dur_lstms[il].hidden_size as u32;
                lstm.k = f.dur_lstms[il].input_size as u32;
                lstm.a_va = b0;
                lstm.b_va = ws_va + lay.bilstm_desc_off[il] as u64;
                lstm.out_va = b1;
                ops.push(lstm);

                let mut aln = make_op(SIREN_OP_HVX_ADA_LAYERNORM);
                aln.m = n_tok as u32;
                aln.n = KOKORO_HIDDEN_DIM as u32;
                aln.fparam0 = DEFAULT_EPS;
                aln.a_va = b1;
                aln.b_va = ws_va + lay.dur_gamma_off(il) as u64;
                aln.c_va = ws_va + lay.dur_beta_off(il) as u64;
                aln.out_va = b2;
                ops.push(aln);

                let mut cat = make_op(SIREN_OP_HVX_CONCAT_CH);
                cat.flags =
                    SIREN_KFLAG_BROADCAST_B | if il == 2 { SIREN_KFLAG_DCACHE_CLEAN } else { 0 };
                cat.m = n_tok as u32;
                cat.n = KOKORO_HIDDEN_DIM as u32;
                cat.k = KOKORO_STYLE_DIM as u32;
                cat.a_va = b2;
                cat.b_va = style_va;
                cat.out_va = b0;
                ops.push(cat);
            }

            let mut plstm = make_op(SIREN_OP_HVX_BILSTM);
            plstm.m = n_tok as u32;
            plstm.n = f.pred_lstm.hidden_size as u32;
            plstm.k = f.pred_lstm.input_size as u32;
            plstm.a_va = b0;
            plstm.b_va = ws_va + lay.bilstm_desc_off[3] as u64;
            plstm.out_va = b1;
            ops.push(plstm);

            Self::push_gemm_op(
                &mut ops,
                w_base,
                f.duration_proj,
                n_tok,
                b1,
                None,
                SIREN_KFLAG_DCACHE_CLEAN,
                b2,
            );

            self.run_batch_checked("prosody_1", ops)?;
            let logits_len = n_tok * KOKORO_DURATION_BINS;
            let x_final_len = n_tok * N_CAT;
            slab.sync_range_for_host(lay.big_off[2], logits_len * 4);
            slab.sync_range_for_host(lay.big_off[0], x_final_len * 4);
            let src = slab.as_slice();
            (
                Self::read_f32(src, lay.big_off[2], logits_len),
                Self::read_f32(src, lay.big_off[0], x_final_len),
            )
        };

        // CPU duration computation and alignment.
        let mut durations = Vec::with_capacity(n_tok);
        let mut n_frames = 0usize;
        for t in 0..n_tok {
            let row = &logits[t * KOKORO_DURATION_BINS..(t + 1) * KOKORO_DURATION_BINS];
            let mut sum = 0.0f32;
            for &l in row {
                sum += sigmoid_f32(l);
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

        let x_aligned = Self::align_rows(&x_final, &durations, N_CAT, n_frames);

        // Batch 2: shared_lstm + text.lstm.
        let (shared, text_lstm_out) = {
            let (slab, lay) = ws.ensure(&self.owner, n_frames, n_tok)?;
            let ws_va = slab.dsp_va();
            let gates_va = ws_va + lay.gates_off as u64;
            let b0 = ws_va + lay.big_off[0] as u64;
            let b1 = ws_va + lay.big_off[1] as u64;
            let b2 = ws_va + lay.big_off[2] as u64;
            let b3 = ws_va + lay.big_off[3] as u64;

            {
                let dst = slab.as_mut_slice();
                Self::write_f32(dst, lay.big_off[0], &x_aligned);
                Self::write_f32(dst, lay.big_off[1], text_cnn);
                Self::write_bilstm_desc(
                    dst,
                    lay.bilstm_desc_off[4],
                    f.shared_lstm,
                    w_base,
                    gates_va,
                );
                Self::write_bilstm_desc(dst, lay.bilstm_desc_off[5], f.text_lstm, w_base, gates_va);
            }
            let desc_size = std::mem::size_of::<SirenBiLstmDesc>();
            slab.sync_range_for_device(lay.big_off[0], x_aligned.len() * 4);
            slab.sync_range_for_device(lay.big_off[1], text_cnn.len() * 4);
            slab.sync_range_for_device(
                lay.bilstm_desc_off[4],
                (lay.bilstm_desc_off[5] + desc_size) - lay.bilstm_desc_off[4],
            );

            let mut s_op = make_op(SIREN_OP_HVX_BILSTM);
            s_op.flags = SIREN_KFLAG_DCACHE_CLEAN;
            s_op.m = n_frames as u32;
            s_op.n = f.shared_lstm.hidden_size as u32;
            s_op.k = f.shared_lstm.input_size as u32;
            s_op.a_va = b0;
            s_op.b_va = ws_va + lay.bilstm_desc_off[4] as u64;
            s_op.out_va = b2;

            let mut t_op = make_op(SIREN_OP_HVX_BILSTM);
            t_op.flags = SIREN_KFLAG_DCACHE_CLEAN;
            t_op.m = n_tok as u32;
            t_op.n = f.text_lstm.hidden_size as u32;
            t_op.k = f.text_lstm.input_size as u32;
            t_op.a_va = b1;
            t_op.b_va = ws_va + lay.bilstm_desc_off[5] as u64;
            t_op.out_va = b3;

            self.run_batch_checked("prosody_2", vec![s_op, t_op])?;
            let shared_len = n_frames * KOKORO_HIDDEN_DIM;
            let text_len = n_tok * KOKORO_HIDDEN_DIM;
            slab.sync_range_for_host(lay.big_off[2], shared_len * 4);
            slab.sync_range_for_host(lay.big_off[3], text_len * 4);
            let src = slab.as_slice();
            (
                Self::read_f32(src, lay.big_off[2], shared_len),
                Self::read_f32(src, lay.big_off[3], text_len),
            )
        };

        let asr = Self::align_rows(&text_lstm_out, &durations, KOKORO_HIDDEN_DIM, n_frames);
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
        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let (slab, lay) = ws.ensure(&self.owner, n_frames, 1)?;
        let ws_va = slab.dsp_va();
        let w_base = self.packed.front_va;
        let f = &self.packed.front;

        let adain_end = {
            let dst = slab.as_mut_slice();
            Self::write_f32(dst, lay.big_off[0], shared);
            let mut p = 0usize;
            let mut end = lay.adain_gb_off[0].0;
            let mut gb_scratch = Vec::with_capacity(MAX_ADAIN_CH * 2);
            for blk_fc in &self.cpu.f0_fc {
                end = end.max(Self::write_adain_gb(
                    dst,
                    &lay,
                    p,
                    &blk_fc.norm1,
                    style_pred,
                    &mut gb_scratch,
                ));
                end = end.max(Self::write_adain_gb(
                    dst,
                    &lay,
                    p + 1,
                    &blk_fc.norm2,
                    style_pred,
                    &mut gb_scratch,
                ));
                p += 2;
            }
            for blk_fc in &self.cpu.n_fc {
                end = end.max(Self::write_adain_gb(
                    dst,
                    &lay,
                    p,
                    &blk_fc.norm1,
                    style_pred,
                    &mut gb_scratch,
                ));
                end = end.max(Self::write_adain_gb(
                    dst,
                    &lay,
                    p + 1,
                    &blk_fc.norm2,
                    style_pred,
                    &mut gb_scratch,
                ));
                p += 2;
            }
            end
        };
        slab.sync_range_for_device(lay.big_off[0], shared.len() * 4);
        slab.sync_range_for_device(lay.adain_gb_off[0].0, adain_end - lay.adain_gb_off[0].0);

        let b0 = ws_va + lay.big_off[0] as u64;
        let b1 = ws_va + lay.big_off[1] as u64;
        let b2 = ws_va + lay.big_off[2] as u64;
        let b3 = ws_va + lay.big_off[3] as u64;
        let b4 = ws_va + lay.big_off[4] as u64;
        let f0_out_va = ws_va + lay.f0_out_off as u64;
        let n_out_va = ws_va + lay.n_out_off as u64;

        let mut ops = Vec::with_capacity(42);
        // F0 branch (b0 stays untouched for N branch)
        let (h0, t0) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.f0_blocks[0],
            0,
            n_frames,
            b0,
            b1,
            b2,
            b3,
        );
        let (h1, t1) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.f0_blocks[1],
            2,
            t0,
            h0,
            b1,
            b2,
            b4,
        );
        let (h2, t2) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.f0_blocks[2],
            4,
            t1,
            h1,
            b1,
            b2,
            b3,
        );
        Self::push_gemm_op(
            &mut ops,
            w_base,
            f.f0_proj,
            t2,
            h2,
            None,
            SIREN_KFLAG_DCACHE_CLEAN,
            f0_out_va,
        );

        // N branch
        let (h0, t0) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.n_blocks[0],
            6,
            n_frames,
            b0,
            b1,
            b2,
            b3,
        );
        let (h1, t1) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.n_blocks[1],
            8,
            t0,
            h0,
            b1,
            b2,
            b4,
        );
        let (h2, t2) = Self::push_adain_resblk(
            &mut ops,
            w_base,
            ws_va,
            &lay,
            f.n_blocks[2],
            10,
            t1,
            h1,
            b1,
            b2,
            b3,
        );
        Self::push_gemm_op(
            &mut ops,
            w_base,
            f.n_proj,
            t2,
            h2,
            None,
            SIREN_KFLAG_DCACHE_CLEAN,
            n_out_va,
        );

        self.run_batch_checked("f0n", ops)?;
        slab.sync_range_for_host(lay.f0_out_off, t2 * 4);
        slab.sync_range_for_host(lay.n_out_off, t2 * 4);
        let src = slab.as_slice();
        let f0 = Self::read_f32(src, lay.f0_out_off, t2);
        let n = Self::read_f32(src, lay.n_out_off, t2);
        check_finite_tensor("f0", &f0, 1e6)?;
        check_finite_tensor("n", &n, 1e6)?;
        Ok((f0, n))
    }

    fn run_har_source(
        &self,
        f0: &[f32],
        external_noise: Option<&[f32]>,
        seed: u64,
    ) -> SirenResult<HarSourceOutput> {
        let (har_src, har, n_har) = stages::run_har_source(
            &self.pool,
            &self.stft_plan,
            &self.cpu.m_source_weight,
            self.cpu.m_source_bias,
            f0,
            external_noise,
            seed,
        )?;
        Ok(HarSourceOutput {
            har_src,
            har,
            n_har,
        })
    }

    fn prepare_decoder_style(&self, style_dec: &[f32]) {
        if !self.style_cache_enabled || style_dec.len() != KOKORO_STYLE_DIM {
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
        let (spec, _) =
            self.run_decoder_impl(asr, n_frames, f0, n, har, n_har, style_dec, false)?;
        Ok(spec)
    }

    fn run_istft(&self, spec: &[f32], n_har: usize) -> SirenResult<Vec<f32>> {
        Ok(decoder::run_istft(&self.pool, &self.stft_plan, spec, n_har))
    }

    fn on_yield(&self) -> SirenResult<()> {
        self.yielded.store(true, Ordering::Release);
        self.owner.release_active_lease(self.client_id)
    }

    fn on_yield_with_timeout(&self, max_wait: std::time::Duration) -> SirenResult<()> {
        self.yielded.store(true, Ordering::Release);
        self.owner
            .release_active_lease_with_timeout(self.client_id, max_wait)
    }

    fn on_resume(&self) -> SirenResult<()> {
        let cancel_check = self
            .job_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let waiting_hook = self
            .waiting_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let wait_limit = *self
            .npu_wait_limit
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.owner.acquire_active_lease_with_cancel_and_hook(
            self.client_id,
            wait_limit,
            wait_limit,
            false,
            self.abort_signal.as_ref(),
            cancel_check.as_ref(),
            waiting_hook.as_ref(),
        )?;
        self.yielded.store(false, Ordering::Release);
        Ok(())
    }

    fn on_idle_resume(&self) -> SirenResult<()> {
        self.owner.wait_pending_shutdown()?;
        self.yielded.store(false, Ordering::Release);
        if self.owner.is_poisoned() {
            Err(SirenError::hardware_failed("npu: session poisoned"))
        } else {
            Ok(())
        }
    }

    fn on_clear_yield_idle(&self) {
        self.yielded.store(false, Ordering::Release);
    }

    fn on_speak_start(&self) -> SirenResult<()> {
        self.on_speak_start_with_wait(None)
    }

    fn on_speak_start_with_wait(&self, max_wait: Option<std::time::Duration>) -> SirenResult<()> {
        self.on_speak_start_with_options(max_wait, true)
    }

    fn on_speak_start_with_options(
        &self,
        max_wait: Option<std::time::Duration>,
        allow_rule8_increment: bool,
    ) -> SirenResult<()> {
        if self.yielded.load(Ordering::Acquire) {
            return Err(SirenError::hardware_failed(
                "npu: cannot acquire lease while hardware is yielded",
            ));
        }
        let cancel_check = self
            .job_cancel
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let waiting_hook = self
            .waiting_hook
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let full_wait_limit = *self
            .npu_wait_limit
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let wait_limit = max_wait.unwrap_or(full_wait_limit);
        self.owner.acquire_active_lease_with_cancel_and_hook(
            self.client_id,
            wait_limit,
            full_wait_limit,
            allow_rule8_increment,
            self.abort_signal.as_ref(),
            cancel_check.as_ref(),
            waiting_hook.as_ref(),
        )
    }

    fn on_speak_end(&self) {
        let _ = self.owner.release_active_lease(self.client_id);
    }

    fn set_cancel_check(&self, check: Option<Arc<dyn Fn() -> bool + Send + Sync>>) {
        *self.job_cancel.lock().unwrap_or_else(|e| e.into_inner()) = check;
    }

    fn set_waiting_hook(&self, hook: Option<HardwareWaitHook>) {
        *self.waiting_hook.lock().unwrap_or_else(|e| e.into_inner()) = hook;
    }

    fn set_npu_wait_limit(&self, limit: std::time::Duration) {
        *self
            .npu_wait_limit
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = limit;
    }

    fn is_aborted(&self) -> bool {
        self.abort_signal.as_ref().is_some_and(|s| s.is_aborted())
    }
}

impl NpuStageRunner {
    /// Runs the decoder split at exact block checkpoints using the exact same
    /// `WorkspaceLayout` and op sequence as `run_decoder_to_spec`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_decoder_with_checkpoints(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
    ) -> SirenResult<decoder::DecoderCheckpoints> {
        let (_spec, cp) =
            self.run_decoder_impl(asr, n_frames, f0, n, har, n_har, style_dec, true)?;
        cp.ok_or_else(|| SirenError::hardware_failed("npu: missing decoder checkpoints"))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_impl(
        &self,
        asr: &[f32],
        n_frames: usize,
        f0: &[f32],
        n: &[f32],
        har: &[f32],
        n_har: usize,
        style_dec: &[f32],
        capture_checkpoints: bool,
    ) -> SirenResult<(Vec<f32>, Option<decoder::DecoderCheckpoints>)> {
        // CPU: tiny f0_conv / n_conv (1->1, k=3, s=2, p=1) on calling thread (no pool wakeup).
        let mut f0_down = vec![0.0f32; n_frames];
        Self::conv1d_1ch_k3_s2_p1(
            f0,
            n_frames,
            &self.cpu.f0_conv.weight,
            self.cpu.f0_conv.bias.as_deref().map_or(0.0, |b| b[0]),
            &mut f0_down,
        );
        let mut n_down = vec![0.0f32; n_frames];
        Self::conv1d_1ch_k3_s2_p1(
            n,
            n_frames,
            &self.cpu.n_conv.weight,
            self.cpu.n_conv.bias.as_deref().map_or(0.0, |b| b[0]),
            &mut n_down,
        );

        let cached_gb = self.get_or_compute_decoder_gb(style_dec, false);

        let mut ws = self.workspace.lock().unwrap_or_else(|e| e.into_inner());
        let (slab, lay) = ws.ensure(&self.owner, n_frames, 1)?;
        let ws_va = slab.dsp_va();
        let w_base = self.packed.dec_va;
        let d = &self.packed.dec;
        let stats_va = ws_va + lay.stats_off as u64;

        let adain_end = {
            let dst = slab.as_mut_slice();
            Self::write_f32(dst, lay.asr_off, asr);
            Self::write_f32(dst, lay.f0_down_off, &f0_down);
            Self::write_f32(dst, lay.n_down_off, &n_down);
            Self::write_f32(dst, lay.har_off, har);

            // Copy precomputed 58 AdaIN (gamma, beta) pairs for style_dec and populate fused
            // SirenAdainSnakeDesc descriptors using the current workspace layout / VA.
            let mut end = lay.adain_gb_off[0].0;
            for p in 0..MAX_ADAIN_GB_PAIRS {
                end = end.max(Self::write_cached_adain_gb(dst, &lay, p, cached_gb.pair(p)));
            }
            let mut p = 2 + 2 * self.cpu.decode_fc.len();
            for i in 0..self.cpu.noise_res_fc.len() {
                for j in 0..3 {
                    Self::write_adain_desc(
                        dst,
                        &lay,
                        ws_va,
                        w_base,
                        p,
                        d.noise_res[i].alpha1_off[j],
                        if j > 0 { stats_va } else { 0 },
                    );
                    Self::write_adain_desc(
                        dst,
                        &lay,
                        ws_va,
                        w_base,
                        p + 1,
                        d.noise_res[i].alpha2_off[j],
                        stats_va,
                    );
                    p += 2;
                }
            }
            for i in 0..self.cpu.resblocks_fc.len() {
                for j in 0..3 {
                    Self::write_adain_desc(
                        dst,
                        &lay,
                        ws_va,
                        w_base,
                        p,
                        d.resblocks[i].alpha1_off[j],
                        if j > 0 { stats_va } else { 0 },
                    );
                    Self::write_adain_desc(
                        dst,
                        &lay,
                        ws_va,
                        w_base,
                        p + 1,
                        d.resblocks[i].alpha2_off[j],
                        stats_va,
                    );
                    p += 2;
                }
            }
            debug_assert_eq!(p, MAX_ADAIN_GB_PAIRS);
            end
        };
        slab.sync_range_for_device(lay.asr_off, asr.len() * 4);
        slab.sync_range_for_device(lay.f0_down_off, f0_down.len() * 4);
        slab.sync_range_for_device(lay.n_down_off, n_down.len() * 4);
        slab.sync_range_for_device(lay.har_off, har.len() * 4);
        slab.sync_range_for_device(lay.adain_gb_off[0].0, adain_end - lay.adain_gb_off[0].0);
        slab.sync_range_for_device(
            lay.adain_desc_base_off,
            MAX_ADAIN_GB_PAIRS * std::mem::size_of::<SirenAdainSnakeDesc>(),
        );

        let asr_va = ws_va + lay.asr_off as u64;
        let f0_down_va = ws_va + lay.f0_down_off as u64;
        let n_down_va = ws_va + lay.n_down_off as u64;
        let asr_res_va = ws_va + lay.asr_res_off as u64;
        let har_va = ws_va + lay.har_off as u64;
        let spec_out_va = ws_va + lay.spec_out_off as u64;

        let b0 = ws_va + lay.big_off[0] as u64;
        let b1 = ws_va + lay.big_off[1] as u64;
        let b2 = ws_va + lay.big_off[2] as u64;
        let b3 = ws_va + lay.big_off[3] as u64;
        let b4 = ws_va + lay.big_off[4] as u64;

        let mut ops = Vec::with_capacity(160);
        // Checkpoint markers: (end_op_idx_exclusive, buf_off, elem_len, tag)
        // tag: 0=encode, 1..=4=decode[0..4], 5=ups_0, 6=res_0_2, 7=ups_1, 8=res_3_5
        let mut marks: Vec<(usize, usize, usize, u8)> = Vec::new();

        // asr_res GEMM (512 -> 64)
        Self::push_gemm_op(
            &mut ops, w_base, d.asr_res, n_frames, asr_va, None, 0, asr_res_va,
        );

        // concat(asr, f0_down, n_down) -> b1, then encode -> b4
        let mut enc_cat = make_op(SIREN_OP_HVX_CONCAT_CH);
        enc_cat.m = n_frames as u32;
        enc_cat.n = KOKORO_HIDDEN_DIM as u32;
        enc_cat.k = 1;
        enc_cat.kernel = 1;
        enc_cat.a_va = asr_va;
        enc_cat.b_va = f0_down_va;
        enc_cat.c_va = n_down_va;
        enc_cat.out_va = b1;
        ops.push(enc_cat);

        let (mut x_va, mut t_len) = Self::push_adain_resblk(
            &mut ops, w_base, ws_va, &lay, d.encode, 0, n_frames, b1, b2, b3, b4,
        );
        marks.push((ops.len(), lay.big_off[4], t_len * d.encode.c_out, 0));

        // 4 decode AdaINResBlks (decode[3] upsamples and outputs into b0)
        for k in 0..4 {
            let mut dcat = make_op(SIREN_OP_HVX_CONCAT_CH);
            dcat.m = t_len as u32;
            dcat.n = (d.decode[k].c_in - 66) as u32;
            dcat.k = 64;
            dcat.kernel = 1;
            dcat.stride = 1;
            dcat.a_va = x_va;
            dcat.b_va = asr_res_va;
            dcat.c_va = f0_down_va;
            dcat.d_va = n_down_va;
            dcat.out_va = b1;
            ops.push(dcat);

            let tmp2 = if k == 3 { b0 } else { b4 };
            let (next_x, next_t) = Self::push_adain_resblk(
                &mut ops,
                w_base,
                ws_va,
                &lay,
                d.decode[k],
                2 + k * 2,
                t_len,
                b1,
                b2,
                b3,
                tmp2,
            );
            x_va = next_x;
            t_len = next_t;
            let out_off = if k == 3 {
                lay.big_off[0]
            } else {
                lay.big_off[4]
            };
            marks.push((ops.len(), out_off, t_len * d.decode[k].c_out, (1 + k) as u8));
        }
        debug_assert_eq!(x_va, b0);

        // 2 generator upsampling stages; output lands in b0 each stage.
        for i in 0..2 {
            let up = d.ups[i];
            let stride = up.kernel / 2;
            let pad = stride / 2;
            let up_t = (t_len - 1) * stride + up.kernel - 2 * pad;

            // leaky_relu(0.1) in-place on b0
            let mut lr = make_op(SIREN_OP_HVX_LEAKY_RELU);
            lr.m = t_len as u32;
            lr.n = up.c_in as u32;
            lr.fparam0 = 0.1;
            lr.a_va = b0;
            lr.out_va = b0;
            ops.push(lr);

            // HMX_CONVT1D_UPS: stage 0 writes directly to b1; stage 1 writes to b2 then reflect-pads into b1.
            let mut up_op = make_op(SIREN_OP_HMX_CONVT1D_UPS);
            up_op.m = t_len as u32;
            up_op.n = up.c_out as u32;
            up_op.k = up.c_in as u32;
            up_op.kernel = up.kernel as u32;
            up_op.stride = stride as u32;
            up_op.pad = pad as u32;
            up_op.groups = 1;
            up_op.a_va = b0;
            up_op.b_va = w_base + up.tiles_off as u64;
            up_op.c_va = w_base + up.sw_off as u64;
            up_op.d_va = w_base + up.bias_off as u64;
            up_op.out_va = if i == 0 { b1 } else { b2 };
            ops.push(up_op);

            let stage_t = if i == 1 {
                let mut rp = make_op(SIREN_OP_HVX_REFLECT_PAD_1D);
                rp.m = up_t as u32;
                rp.n = up.c_out as u32;
                rp.pad = 1;
                rp.dilation = 0;
                rp.a_va = b2;
                rp.out_va = b1;
                ops.push(rp);
                up_t + 1
            } else {
                up_t
            };

            // noise_convs[i]: har -> b0
            if i == 0 {
                Self::push_conv1d_op(
                    &mut ops,
                    w_base,
                    d.noise_convs_0,
                    n_har,
                    6,
                    3,
                    1,
                    har_va,
                    None,
                    None,
                    0,
                    b0,
                );
            } else {
                Self::push_gemm_op(
                    &mut ops,
                    w_base,
                    d.noise_convs_1,
                    n_har,
                    har_va,
                    None,
                    0,
                    b0,
                );
            }

            // noise_res[i]: input b0, scratch (b2, b3, b4) -> res_va
            let nr_pair = 10 + i * 6;
            let nr_out = Self::push_gen_resblock(
                &mut ops,
                w_base,
                ws_va,
                &lay,
                d.noise_res[i],
                nr_pair,
                stage_t,
                b0,
                b2,
                b3,
                b4,
                None,
            );

            // b1 = b1 + nr_out
            let mut add_nr = make_op(SIREN_OP_HVX_ADD_SCALE);
            add_nr.m = stage_t as u32;
            add_nr.n = up.c_out as u32;
            add_nr.fparam0 = 1.0;
            add_nr.fparam1 = 1.0;
            add_nr.a_va = b1;
            add_nr.b_va = nr_out;
            add_nr.out_va = b1;
            ops.push(add_nr);
            marks.push((
                ops.len(),
                lay.big_off[1],
                stage_t * up.c_out,
                if i == 0 { 5 } else { 7 },
            ));

            // 3 resblocks accumulated into b0 (j=0 writes directly to b0).
            for j in 0..3 {
                let rb_idx = i * 3 + j;
                let rb_pair = 22 + rb_idx * 6;
                let rb_out = Self::push_gen_resblock(
                    &mut ops,
                    w_base,
                    ws_va,
                    &lay,
                    d.resblocks[rb_idx],
                    rb_pair,
                    stage_t,
                    b1,
                    b2,
                    b3,
                    b4,
                    (j == 0).then_some(b0),
                );
                if j == 1 {
                    let mut acc = make_op(SIREN_OP_HVX_ADD_SCALE);
                    acc.m = stage_t as u32;
                    acc.n = up.c_out as u32;
                    acc.fparam0 = 1.0;
                    acc.fparam1 = 1.0;
                    acc.a_va = b0;
                    acc.b_va = rb_out;
                    acc.out_va = b0;
                    ops.push(acc);
                } else if j == 2 {
                    let mut acc = make_op(SIREN_OP_HVX_ADD_SCALE);
                    acc.m = stage_t as u32;
                    acc.n = up.c_out as u32;
                    acc.fparam0 = INV_3;
                    acc.fparam1 = INV_3;
                    acc.a_va = b0;
                    acc.b_va = rb_out;
                    acc.out_va = b0;
                    ops.push(acc);
                }
            }
            marks.push((
                ops.len(),
                lay.big_off[0],
                stage_t * up.c_out,
                if i == 0 { 6 } else { 8 },
            ));

            t_len = stage_t;
        }

        // leaky_relu(0.01) on b0, then conv_post (128 -> 22, k=7, p=3) -> spec_out
        let mut final_lr = make_op(SIREN_OP_HVX_LEAKY_RELU);
        final_lr.m = t_len as u32;
        final_lr.n = d.conv_post.c_in as u32;
        final_lr.fparam0 = 0.01;
        final_lr.a_va = b0;
        final_lr.out_va = b0;
        ops.push(final_lr);

        Self::push_conv1d_op(
            &mut ops,
            w_base,
            d.conv_post,
            t_len,
            1,
            3,
            1,
            b0,
            None,
            None,
            SIREN_KFLAG_DCACHE_CLEAN,
            spec_out_va,
        );

        if capture_checkpoints {
            let mut cp = decoder::DecoderCheckpoints::default();
            let mut start = 0usize;
            for (end, buf_off, elem_len, tag) in marks {
                let mut sub = ops[start..end].to_vec();
                if let Some(last) = sub.last_mut() {
                    last.flags |= SIREN_KFLAG_DCACHE_CLEAN;
                }
                self.run_batch_checked(&format!("decoder_cp_{tag}"), sub)?;
                slab.sync_range_for_host(buf_off, elem_len * 4);
                let data = Self::read_f32(slab.as_slice(), buf_off, elem_len);
                match tag {
                    0 => cp.encode = data,
                    1..=4 => cp.decode[(tag - 1) as usize] = data,
                    5 => cp.ups_0 = data,
                    6 => cp.res_0_2 = data,
                    7 => cp.ups_1 = data,
                    8 => cp.res_3_5 = data,
                    _ => {}
                }
                start = end;
            }
            let tail = ops[start..].to_vec();
            self.run_batch_checked("decoder_cp_spec", tail)?;
            let spec_len = t_len * KOKORO_STFT_CHANNELS;
            slab.sync_range_for_host(lay.spec_out_off, spec_len * 4);
            let spec = Self::read_f32(slab.as_slice(), lay.spec_out_off, spec_len);
            cp.spec = spec.clone();
            Ok((spec, Some(cp)))
        } else {
            self.run_batch_checked("decoder", ops)?;
            let spec_len = t_len * KOKORO_STFT_CHANNELS;
            slab.sync_range_for_host(lay.spec_out_off, spec_len * 4);
            let spec = Self::read_f32(slab.as_slice(), lay.spec_out_off, spec_len);
            check_finite_tensor("spec", &spec, 1e6)?;
            Ok((spec, None))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use siren_hexagon::fastrpc::{DspTransport, SlabMapMode};
    use siren_hexagon::wire::{
        SIREN_DCACHE_CTL_REGISTER_RO, SIREN_DSP_MAGIC, SIREN_DSP_METHOD_INIT,
        SIREN_DSP_METHOD_PROBE, SIREN_DSP_METHOD_SHUTDOWN, SIREN_DSP_WIRE_VER, SirenDcacheCtlIn,
        SirenDcacheCtlOut, SirenDspInitOut, SirenDspProbeOut,
    };
    use std::time::Duration;

    struct TrackingSlab {
        buf: Vec<u8>,
        va: u64,
        events: Arc<Mutex<Vec<String>>>,
        owner: Option<Arc<NpuOwner>>,
    }

    impl DspSlab for TrackingSlab {
        fn as_slice(&self) -> &[u8] {
            &self.buf
        }
        fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.buf
        }
        fn dsp_va(&self) -> u64 {
            self.va
        }
        fn len(&self) -> usize {
            self.buf.len()
        }
        fn map_mode(&self) -> SlabMapMode {
            SlabMapMode::RemoteMemMapCached4096
        }
    }

    impl Drop for TrackingSlab {
        fn drop(&mut self) {
            self.events.lock().unwrap().push("slab_drop".to_string());
            // Verify owner.ro_slabs no longer contains this VA before slab unmap completes:
            // re-init right here must NOT register this VA!
            if let Some(ref owner) = self.owner {
                let c = owner
                    .acquire_client(Duration::from_millis(200), None)
                    .unwrap();
                let _ = owner.release_active_lease(c);
            }
        }
    }

    struct TrackingTransport {
        events: Arc<Mutex<Vec<String>>>,
    }

    impl DspTransport for TrackingTransport {
        fn alloc_slab_with_mode(
            &self,
            bytes: usize,
            _mode: SlabMapMode,
        ) -> SirenResult<Box<dyn DspSlab>> {
            Ok(Box::new(TrackingSlab {
                buf: vec![0u8; bytes.max(4096)],
                va: 0xDEAD_0000,
                events: Arc::clone(&self.events),
                owner: None,
            }))
        }

        fn invoke(&self, method: u32, _ins: &[&[u8]], outs: &mut [&mut [u8]]) -> SirenResult<()> {
            match method {
                SIREN_DSP_METHOD_PROBE => {
                    let out = SirenDspProbeOut {
                        magic: SIREN_DSP_MAGIC,
                        wire_ver: SIREN_DSP_WIRE_VER,
                        dsp_arch: 75,
                        vtcm_avail_bytes: 8 * 1024 * 1024,
                        ..SirenDspProbeOut::default()
                    };
                    outs[0].copy_from_slice(as_bytes(&out));
                }
                SIREN_DSP_METHOD_INIT => {
                    self.events.lock().unwrap().push("init".to_string());
                    let out = SirenDspInitOut {
                        status: 0,
                        vtcm_bytes: 8 * 1024 * 1024,
                        hmx_ok: 1,
                        ..SirenDspInitOut::default()
                    };
                    outs[0].copy_from_slice(as_bytes(&out));
                }
                SIREN_DSP_METHOD_SHUTDOWN => {
                    self.events.lock().unwrap().push("shutdown".to_string());
                }
                _ => {}
            }
            Ok(())
        }

        fn dcache_ctl(&self, req: &SirenDcacheCtlIn) -> SirenResult<SirenDcacheCtlOut> {
            if req.op == SIREN_DCACHE_CTL_REGISTER_RO {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("register_ro:0x{:x}", req.va));
            }
            Ok(SirenDcacheCtlOut::default())
        }

        fn is_host_sim(&self) -> bool {
            true
        }

        fn dsp_arch(&self) -> u32 {
            75
        }
    }

    #[test]
    fn registered_ro_slab_unregisters_before_drop_and_never_reregisters_unmapped_va() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let owner = Arc::new(
            NpuOwner::new(
                Box::new(TrackingTransport {
                    events: Arc::clone(&events),
                }),
                Duration::from_secs(2),
            )
            .unwrap(),
        );
        let c = owner
            .acquire_client(Duration::from_millis(200), None)
            .unwrap();
        let slab = Box::new(TrackingSlab {
            buf: vec![0u8; 4096],
            va: 0xDEAD_0000,
            events: Arc::clone(&events),
            owner: Some(Arc::clone(&owner)),
        });
        let reg = RegisteredRoSlab::new_registered(Arc::clone(&owner), slab).unwrap();
        owner.release_active_lease(c).unwrap();
        events.lock().unwrap().clear();

        // Dropping RegisteredRoSlab must remove 0xDEAD_0000 from ro_slabs BEFORE TrackingSlab::drop
        // runs and triggers a re-init.
        drop(reg);
        let recorded = events.lock().unwrap().clone();
        assert!(
            !recorded.iter().any(|e| e == "register_ro:0xdead0000"),
            "re-init during slab drop must not re-register unmapped VA; events={recorded:?}"
        );
        assert_eq!(recorded.first().map(String::as_str), Some("slab_drop"));
    }
}
