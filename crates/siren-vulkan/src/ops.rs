// SPDX-License-Identifier: MIT

//! Weight slab packing, compute pipeline bundle, and batched kernel dispatch helpers.

use std::time::Instant;

use siren_core::gguf::quant::f32_to_f16;
use siren_core::{SirenError, SirenResult};

use crate::buffer::{MAX_GPU_BUFFER_BYTES, VkBufferAlloc, VkBufferViewHandle};
use crate::command::{VkBatch, VkDescriptorBinding, VkOpMeta};
use crate::context::{VkBindingKind, VkContext, VkPipeline, VkPipelineSpec};
use crate::ffi::{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_UINT};
use crate::shaders::{
    ElemOp, ElemTc4Op, SPV_ADA_LN_CONCAT, SPV_ADAIN_1D, SPV_ADAIN_STATS_TC4, SPV_ADAIN_TC4,
    SPV_BIDIR_ATTN, SPV_BILSTM_GPU, SPV_CONV1D_DIRECT_TEXEL, SPV_CONVT1D_DIRECT_SSBO,
    SPV_CONVT1D_DIRECT_TEXEL, SPV_CONVT1D_MARGIN_UTEXEL, SPV_DW_CONVT1D_K3_S2, SPV_ELEM_1D,
    SPV_ELEM_TC4, SPV_GEMM_F16, SPV_GEMM_F16_V2_TEXEL, SPV_GEMM_F16_V3_MARGIN, SPV_GEMM_F32,
    SPV_HAR_SINEGEN, SPV_HAR_STFT, SPV_IM2COL_1D, SPV_ISTFT_IDFT, SPV_ISTFT_OLA, SPV_LAYERNORM,
    SPV_OLA_CONVT1D, SPV_WINO_BATCHED_GEMM, SPV_WINO_F44_IN, SPV_WINO_F44_OUT, SPV_WINO_F63_IN,
    SPV_WINO_F63_OUT,
};
use crate::winograd::{
    WinogradMats, pack_bilstm_whh_f16_words, pack_winograd_u_f16_words, winograd_f44_mats,
    winograd_f63_mats,
};

/// Hard per-slab allocation cap (64 MiB), well below [`MAX_GPU_BUFFER_BYTES`].
pub const MAX_SLAB_BYTES: usize = 64 * 1024 * 1024;
/// Default scratch chunk budget for chunked `im2col` / overlap-add buffers (28 MiB).
pub const MAX_SCRATCH_CHUNK_BYTES: usize = 28 * 1024 * 1024;

pub const GEMM_FLAG_BIAS: u32 = 1;
pub const GEMM_FLAG_ADD_Y: u32 = 8;
pub const GEMM_FLAG_GELU_TANH: u32 = 16;

pub const DIRECT_FLAG_BIAS: u32 = 1;
pub const DIRECT_FLAG_ADD_Y: u32 = 2;
pub const DIRECT_FLAG_GELU_TANH: u32 = 4;

const TEXEL_DIRECT_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const SSBO_DIRECT_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const ADAIN_TC4_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const ELEM_TC4_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

// spec_u32: (0: TILE_CO=2, 1: ACC_FP16=0, 2: ACT_FP16, 3: WG_X=16, 4: WG_Y=4)
const DIRECT_SPEC_F32: &[(u32, u32)] = &[(0, 2), (1, 0), (2, 0), (3, 16), (4, 4)];
const DIRECT_SPEC_F16: &[(u32, u32)] = &[(0, 2), (1, 0), (2, 1), (3, 16), (4, 4)];
const TC4_UTIL_SPEC_F32: &[(u32, u32)] = &[(0, 0)];
const TC4_UTIL_SPEC_F16: &[(u32, u32)] = &[(0, 1)];

const ADAIN_STATS_TC4_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];

const WINO_IN_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
const WINO_OUT_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
const WINO_GEMM_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
// (0: TILE_CO=2, 1: TILE_T=4, 2: IO_FP16=1, 3: WG_X=16, 4: WG_Y=4)
const WINO_GEMM_SPEC_T4X8_F16: &[(u32, u32)] = &[(0, 2), (1, 4), (2, 1), (3, 16), (4, 4)];

const CONVT1D_TEXEL_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
// (0: TILE_CO=2, 1: TILE_T=4, 2: WG_X=16, 3: WG_Y=4, 4: ACT_FP16)
const CONVT1D_TEXEL_SPEC_F32: &[(u32, u32)] = &[(0, 2), (1, 4), (2, 16), (3, 4), (4, 0)];
const CONVT1D_TEXEL_SPEC_F16: &[(u32, u32)] = &[(0, 2), (1, 4), (2, 16), (3, 4), (4, 1)];

const UTEXEL_MIXED_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
// (0: TILE_CO, 1: TILE_M, 2: WG_X=8, 3: WG_Y=8, 4: ACT_FP16)
const GEMM_V3_SPEC_T4X4_F32: &[(u32, u32)] = &[(0, 1), (1, 4), (2, 8), (3, 8), (4, 0)];
const GEMM_V3_SPEC_T2X8_F32: &[(u32, u32)] = &[(0, 2), (1, 2), (2, 8), (3, 8), (4, 0)];

const BILSTM_GPU_BINDINGS: &[VkBindingKind] = &[
    VkBindingKind::UniformTexelBuffer,
    VkBindingKind::StorageBuffer,
    VkBindingKind::StorageBuffer,
];
const BILSTM_GPU_SPEC_256: &[(u32, u32)] = &[(0, 256)];

pub const LN_FLAG_ADD_RES: u32 = 1;
pub const LN_FLAG_LEAKY_RELU: u32 = 2;
pub const LN_FLAG_WEIGHT: u32 = 4;
pub const LN_FLAG_BIAS: u32 = 8;

/// Activation mode for `shaders/vk_adain_1d.comp`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdainMode {
    LeakyRelu = 0,
    Snake = 1,
    Plain = 2,
}

/// Handle to a packed F16 weight matrix inside a [`WeightSlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F16WeightRef {
    pub w_u4_off: u32,
    pub w_row_u4: u32,
    pub n: u32,
    pub k_orig: u32,
    pub k_pad: u32,
}

/// Handle to a packed `f16vec4` outer-product weight tensor inside a [`WeightSlab`].
///
/// Layout is `[K, C_out_pad/4, C_in_pad/4, 4]` of `f16vec4` (8-byte texel units).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectWeightRef {
    /// Offset into the slab's `f16vec4` buffer / texel buffer view (in 8-byte texels).
    pub w_off: u32,
    pub c_out: u32,
    pub c_in: u32,
    pub co4_cnt: u32,
    pub ci4_cnt: u32,
    pub kernel: u32,
}

/// Handle to a 16-byte-aligned 128-bit `uvec4` (`R32G32B32A32_UINT`) weight tensor inside a
/// [`WeightSlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct U128WeightRef {
    /// Offset into the slab's `w_view_u32` buffer view (in 16-byte `uvec4` texels).
    pub w_off_u128: u32,
    /// Offset into the slab's `w_view` buffer view (in 8-byte `f16vec4` texels).
    pub w_off_f16: u32,
    pub c_out: u32,
    pub c_in: u32,
    pub co4_cnt: u32,
    pub ci4_cnt: u32,
    pub kernel: u32,
}

/// Handle to a Winograd-domain `f16vec4` weight tensor `[n_blk, n_pts, C_out/4, C_in/4, 4]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WinoWeightRef {
    /// Offset into the slab's `w_view` buffer view (in 8-byte `f16vec4` texels).
    pub u_off: u32,
    pub c_out: u32,
    pub c_in: u32,
    pub co4_cnt: u32,
    pub ci4_cnt: u32,
    pub kernel: u32,
    pub n_pts: u32,
    pub n_blk: u32,
    pub tile_m: u32,
}

/// Handle to a packed BiLSTM `W_hh` weight tensor inside a [`WeightSlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BiLstmWhhRef {
    /// Offset into the slab's `w_view_u32` buffer view (in 16-byte `uvec4` texels).
    pub w_off_u128: u32,
    pub h_dim: u32,
}

/// Handle to a packed F32 parameter or bias vector inside a [`WeightSlab`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct F32ParamRef {
    pub f32_off: u32,
    pub len: u32,
}

/// Packs two `f32` values as a little-endian pair of IEEE 754 `f16` bits (`unpackHalf2x16`),
/// clamping finite inputs to `[-65504.0, 65504.0]` so direct/linear packers never emit `±Inf`.
#[inline]
pub fn pack_f16_pair(lo: f32, hi: f32) -> u32 {
    let lo_c = lo.clamp(-65504.0, 65504.0);
    let hi_c = hi.clamp(-65504.0, 65504.0);
    (f32_to_f16(lo_c) as u32) | ((f32_to_f16(hi_c) as u32) << 16)
}

/// Rounds `x` up to the next multiple of 8.
#[inline]
pub const fn align_up_8(x: usize) -> usize {
    x.next_multiple_of(8)
}

/// CPU-side builder for a paired F16 weight slab and F32 parameter/bias slab.
///
/// Each slab is strictly bounded to [`MAX_SLAB_BYTES`] (64 MiB).
#[derive(Debug, Default)]
pub struct WeightSlabBuilder {
    f16_words: Vec<u32>,
    f32_params: Vec<f32>,
}

impl WeightSlabBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current F16 weight slab size in bytes.
    pub fn f16_bytes(&self) -> usize {
        self.f16_words.len().saturating_mul(4)
    }

    /// Current F32 parameter slab size in bytes.
    pub fn f32_bytes(&self) -> usize {
        self.f32_params.len().saturating_mul(4)
    }

    /// Packs row-major `[n, k]` F32 weights into F16 rows padded to `k_pad = ceil(k / 8) * 8`.
    pub fn push_linear_f16(
        &mut self,
        w_f32: &[f32],
        n: usize,
        k: usize,
    ) -> SirenResult<F16WeightRef> {
        let expected = n
            .checked_mul(k)
            .ok_or_else(|| SirenError::invalid_use("vulkan: weight dimensions overflow"))?;
        if w_f32.len() < expected {
            return Err(SirenError::invalid_use(format!(
                "vulkan: weight slice too short ({} < {expected})",
                w_f32.len()
            )));
        }
        let k_pad = align_up_8(k);
        let w_row_u4 = k_pad / 8;
        let row_words = w_row_u4
            .checked_mul(4)
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight row size overflow"))?;
        let add_words = n
            .checked_mul(row_words)
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight slab size overflow"))?;
        self.align_f16_words_to_u128();
        let new_words = self
            .f16_words
            .len()
            .checked_add(add_words)
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight slab size overflow"))?;
        let new_bytes = new_words
            .checked_mul(4)
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight slab byte size overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F16 weight slab size {new_bytes} exceeds cap {cap}"
            )));
        }

        let w_u4_off = u32::try_from(self.f16_words.len() / 4)
            .map_err(|_| SirenError::out_of_memory("vulkan: weight slab uvec4 offset overflow"))?;
        let w_row_u4_u32 = u32::try_from(w_row_u4)
            .map_err(|_| SirenError::invalid_use("vulkan: w_row_u4 exceeds u32::MAX"))?;
        let n_u32 =
            u32::try_from(n).map_err(|_| SirenError::invalid_use("vulkan: n exceeds u32::MAX"))?;
        let k_orig_u32 =
            u32::try_from(k).map_err(|_| SirenError::invalid_use("vulkan: k exceeds u32::MAX"))?;
        let k_pad_u32 = u32::try_from(k_pad)
            .map_err(|_| SirenError::invalid_use("vulkan: k_pad exceeds u32::MAX"))?;

        self.f16_words.reserve(add_words);
        for row in 0..n {
            let src = &w_f32[row * k..(row + 1) * k];
            let mut col = 0usize;
            while col < k_pad {
                let lo = if col < k { src[col] } else { 0.0 };
                let hi = if col + 1 < k { src[col + 1] } else { 0.0 };
                self.f16_words.push(pack_f16_pair(lo, hi));
                col += 2;
            }
        }

        Ok(F16WeightRef {
            w_u4_off,
            w_row_u4: w_row_u4_u32,
            n: n_u32,
            k_orig: k_orig_u32,
            k_pad: k_pad_u32,
        })
    }

    /// Packs standard Conv1d weights `[c_out, c_in, kernel]` for `im2col + GEMM`.
    pub fn push_conv1d_f16(
        &mut self,
        w_f32: &[f32],
        c_out: usize,
        c_in: usize,
        kernel: usize,
    ) -> SirenResult<F16WeightRef> {
        let k = c_in
            .checked_mul(kernel)
            .ok_or_else(|| SirenError::invalid_use("vulkan: conv1d k dimensions overflow"))?;
        self.push_linear_f16(w_f32, c_out, k)
    }

    /// Packs ConvTranspose1d weights `[c_in, c_out, kernel]` transposed into `[c_out * kernel, c_in_pad]`.
    pub fn push_conv_transpose1d_f16(
        &mut self,
        w_f32: &[f32],
        c_in: usize,
        c_out: usize,
        kernel: usize,
    ) -> SirenResult<F16WeightRef> {
        let ck = c_out
            .checked_mul(kernel)
            .ok_or_else(|| SirenError::invalid_use("vulkan: convT1d c_out*kernel overflow"))?;
        let total = c_in
            .checked_mul(ck)
            .ok_or_else(|| SirenError::invalid_use("vulkan: convT1d weight size overflow"))?;
        if w_f32.len() < total {
            return Err(SirenError::invalid_use(format!(
                "vulkan: convT1d weight slice too short ({} < {total})",
                w_f32.len()
            )));
        }

        let mut transposed = vec![0.0f32; total];
        for ci in 0..c_in {
            let src_base = ci * ck;
            for co_k in 0..ck {
                transposed[co_k * c_in + ci] = w_f32[src_base + co_k];
            }
        }
        self.push_linear_f16(&transposed, ck, c_in)
    }

    /// Packs Conv1d weights `[c_out, c_in, kernel]` into direct outer-product `f16vec4` layout
    /// `[K, C_out_pad/4, C_in_pad/4, 4]` (zero-padding `C_in` and `C_out` to multiples of 4).
    pub fn push_conv1d_direct_f16(
        &mut self,
        w_f32: &[f32],
        c_out: usize,
        c_in: usize,
        kernel: usize,
    ) -> SirenResult<DirectWeightRef> {
        let expected = c_out
            .checked_mul(c_in)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or_else(|| SirenError::invalid_use("vulkan: direct conv1d dims overflow"))?;
        if w_f32.len() < expected {
            return Err(SirenError::invalid_use(format!(
                "vulkan: direct conv1d weight slice too short ({} < {expected})",
                w_f32.len()
            )));
        }
        let co4_cnt = c_out.div_ceil(4);
        let ci4_cnt = c_in.div_ceil(4);
        let num_texels = kernel
            .checked_mul(co4_cnt)
            .and_then(|v| v.checked_mul(ci4_cnt))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                SirenError::out_of_memory("vulkan: direct conv1d texel count overflow")
            })?;
        let add_words = num_texels.checked_mul(2).ok_or_else(|| {
            SirenError::out_of_memory("vulkan: direct conv1d word count overflow")
        })?;
        if !self.f16_words.len().is_multiple_of(2) {
            self.f16_words.push(0);
        }
        let new_bytes = self
            .f16_words
            .len()
            .checked_add(add_words)
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight slab byte size overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F16 weight slab size {new_bytes} exceeds cap {cap}"
            )));
        }
        let w_off = u32::try_from(self.f16_words.len() / 2).map_err(|_| {
            SirenError::out_of_memory("vulkan: direct weight texel offset overflow")
        })?;
        self.f16_words.reserve(add_words);
        let ci_k = c_in * kernel;
        for k in 0..kernel {
            for co4 in 0..co4_cnt {
                let co0 = co4 * 4;
                for ci4 in 0..ci4_cnt {
                    for lane in 0..4 {
                        let ci = ci4 * 4 + lane;
                        let mut v = [0.0f32; 4];
                        if ci < c_in {
                            for (o, slot) in v.iter_mut().enumerate() {
                                let co = co0 + o;
                                if co < c_out {
                                    *slot = w_f32[co * ci_k + ci * kernel + k];
                                }
                            }
                        }
                        self.f16_words.push(pack_f16_pair(v[0], v[1]));
                        self.f16_words.push(pack_f16_pair(v[2], v[3]));
                    }
                }
            }
        }
        Ok(DirectWeightRef {
            w_off,
            c_out: u32::try_from(c_out)
                .map_err(|_| SirenError::invalid_use("vulkan: c_out exceeds u32::MAX"))?,
            c_in: u32::try_from(c_in)
                .map_err(|_| SirenError::invalid_use("vulkan: c_in exceeds u32::MAX"))?,
            co4_cnt: u32::try_from(co4_cnt)
                .map_err(|_| SirenError::invalid_use("vulkan: co4_cnt exceeds u32::MAX"))?,
            ci4_cnt: u32::try_from(ci4_cnt)
                .map_err(|_| SirenError::invalid_use("vulkan: ci4_cnt exceeds u32::MAX"))?,
            kernel: u32::try_from(kernel)
                .map_err(|_| SirenError::invalid_use("vulkan: kernel exceeds u32::MAX"))?,
        })
    }

    /// Packs ConvTranspose1d weights `[c_in, c_out, kernel]` into direct outer-product `f16vec4`
    /// layout `[K, C_out_pad/4, C_in_pad/4, 4]` (zero-padding `C_in` and `C_out` to multiples of 4).
    pub fn push_convt1d_direct_f16(
        &mut self,
        w_f32: &[f32],
        c_in: usize,
        c_out: usize,
        kernel: usize,
    ) -> SirenResult<DirectWeightRef> {
        let expected = c_in
            .checked_mul(c_out)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or_else(|| SirenError::invalid_use("vulkan: direct convt1d dims overflow"))?;
        if w_f32.len() < expected {
            return Err(SirenError::invalid_use(format!(
                "vulkan: direct convt1d weight slice too short ({} < {expected})",
                w_f32.len()
            )));
        }
        let co4_cnt = c_out.div_ceil(4);
        let ci4_cnt = c_in.div_ceil(4);
        let num_texels = kernel
            .checked_mul(co4_cnt)
            .and_then(|v| v.checked_mul(ci4_cnt))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                SirenError::out_of_memory("vulkan: direct convt1d texel count overflow")
            })?;
        let add_words = num_texels.checked_mul(2).ok_or_else(|| {
            SirenError::out_of_memory("vulkan: direct convt1d word count overflow")
        })?;
        if !self.f16_words.len().is_multiple_of(2) {
            self.f16_words.push(0);
        }
        let new_bytes = self
            .f16_words
            .len()
            .checked_add(add_words)
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| SirenError::out_of_memory("vulkan: weight slab byte size overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F16 weight slab size {new_bytes} exceeds cap {cap}"
            )));
        }
        let w_off = u32::try_from(self.f16_words.len() / 2).map_err(|_| {
            SirenError::out_of_memory("vulkan: direct weight texel offset overflow")
        })?;
        self.f16_words.reserve(add_words);
        let co_k = c_out * kernel;
        for k in 0..kernel {
            for co4 in 0..co4_cnt {
                let co0 = co4 * 4;
                for ci4 in 0..ci4_cnt {
                    for lane in 0..4 {
                        let ci = ci4 * 4 + lane;
                        let mut v = [0.0f32; 4];
                        if ci < c_in {
                            for (o, slot) in v.iter_mut().enumerate() {
                                let co = co0 + o;
                                if co < c_out {
                                    *slot = w_f32[ci * co_k + co * kernel + k];
                                }
                            }
                        }
                        self.f16_words.push(pack_f16_pair(v[0], v[1]));
                        self.f16_words.push(pack_f16_pair(v[2], v[3]));
                    }
                }
            }
        }
        Ok(DirectWeightRef {
            w_off,
            c_out: u32::try_from(c_out)
                .map_err(|_| SirenError::invalid_use("vulkan: c_out exceeds u32::MAX"))?,
            c_in: u32::try_from(c_in)
                .map_err(|_| SirenError::invalid_use("vulkan: c_in exceeds u32::MAX"))?,
            co4_cnt: u32::try_from(co4_cnt)
                .map_err(|_| SirenError::invalid_use("vulkan: co4_cnt exceeds u32::MAX"))?,
            ci4_cnt: u32::try_from(ci4_cnt)
                .map_err(|_| SirenError::invalid_use("vulkan: ci4_cnt exceeds u32::MAX"))?,
            kernel: u32::try_from(kernel)
                .map_err(|_| SirenError::invalid_use("vulkan: kernel exceeds u32::MAX"))?,
        })
    }

    /// Packs linear weights `[n, k]` into GEMM v2 outer-product `f16vec4` layout
    /// `[N_pad/4, K_pad/4, 4]` (zero-padding `N` and `K` to multiples of 4).
    pub fn push_gemm_v2_f16(
        &mut self,
        w_f32: &[f32],
        n: usize,
        k: usize,
    ) -> SirenResult<DirectWeightRef> {
        self.push_conv1d_direct_f16(w_f32, n, k, 1)
    }

    fn align_f16_words_to_u128(&mut self) {
        let rem = self.f16_words.len() % 4;
        if rem != 0 {
            self.f16_words.resize(self.f16_words.len() + (4 - rem), 0);
        }
    }

    /// Packs ConvTranspose1d weights `[c_in, c_out, kernel]` aligned to 16 bytes for 128-bit
    /// `usamplerBuffer` (`vk_convt1d_margin_utexel`). Requires `(c_in.div_ceil(4)) % 2 == 0`.
    pub fn push_convt1d_u128(
        &mut self,
        w_f32: &[f32],
        c_in: usize,
        c_out: usize,
        kernel: usize,
    ) -> SirenResult<U128WeightRef> {
        let ci4_cnt = c_in.div_ceil(4);
        if !ci4_cnt.is_multiple_of(2) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: convt1d_u128 requires even ci4_cnt (got {ci4_cnt} for c_in={c_in})"
            )));
        }
        self.align_f16_words_to_u128();
        let w_off_u128 = u32::try_from(self.f16_words.len() / 4)
            .map_err(|_| SirenError::out_of_memory("vulkan: u128 weight offset overflow"))?;
        let dref = self.push_convt1d_direct_f16(w_f32, c_in, c_out, kernel)?;
        Ok(U128WeightRef {
            w_off_u128,
            w_off_f16: dref.w_off,
            c_out: dref.c_out,
            c_in: dref.c_in,
            co4_cnt: dref.co4_cnt,
            ci4_cnt: dref.ci4_cnt,
            kernel: dref.kernel,
        })
    }

    /// Packs linear weights `[n, k]` aligned to 16 bytes for 128-bit `usamplerBuffer`
    /// (`vk_gemm_f16_v3_margin`). Requires `k % 8 == 0` and `n % 4 == 0`.
    pub fn push_gemm_v3_u128(
        &mut self,
        w_f32: &[f32],
        n: usize,
        k: usize,
    ) -> SirenResult<U128WeightRef> {
        if !k.is_multiple_of(8) || !n.is_multiple_of(4) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: gemm_v3_u128 requires k%8==0 and n%4==0 (got n={n}, k={k})"
            )));
        }
        self.align_f16_words_to_u128();
        let w_off_u128 = u32::try_from(self.f16_words.len() / 4)
            .map_err(|_| SirenError::out_of_memory("vulkan: u128 weight offset overflow"))?;
        let dref = self.push_gemm_v2_f16(w_f32, n, k)?;
        Ok(U128WeightRef {
            w_off_u128,
            w_off_f16: dref.w_off,
            c_out: dref.c_out,
            c_in: dref.c_in,
            co4_cnt: dref.co4_cnt,
            ci4_cnt: dref.ci4_cnt,
            kernel: 1,
        })
    }

    fn push_wino_u_f16(
        &mut self,
        w_f32: &[f32],
        c_out: usize,
        c_in: usize,
        kernel: usize,
        mats: &WinogradMats,
        n_blk: usize,
    ) -> SirenResult<WinoWeightRef> {
        let expected = c_out
            .checked_mul(c_in)
            .and_then(|v| v.checked_mul(kernel))
            .ok_or_else(|| SirenError::invalid_use("vulkan: winograd weight dims overflow"))?;
        if w_f32.len() < expected {
            return Err(SirenError::invalid_use(format!(
                "vulkan: winograd weight slice too short ({} < {expected})",
                w_f32.len()
            )));
        }
        if !self.f16_words.len().is_multiple_of(2) {
            self.f16_words.push(0);
        }
        let words = pack_winograd_u_f16_words(w_f32, c_out, c_in, kernel, mats, n_blk);
        let new_bytes = self
            .f16_words
            .len()
            .checked_add(words.len())
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| SirenError::out_of_memory("vulkan: winograd slab byte overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F16 weight slab size {new_bytes} exceeds cap {cap}"
            )));
        }
        let u_off = u32::try_from(self.f16_words.len() / 2)
            .map_err(|_| SirenError::out_of_memory("vulkan: winograd texel offset overflow"))?;
        self.f16_words.extend_from_slice(&words);
        Ok(WinoWeightRef {
            u_off,
            c_out: u32::try_from(c_out)
                .map_err(|_| SirenError::invalid_use("vulkan: c_out exceeds u32::MAX"))?,
            c_in: u32::try_from(c_in)
                .map_err(|_| SirenError::invalid_use("vulkan: c_in exceeds u32::MAX"))?,
            co4_cnt: u32::try_from(c_out.div_ceil(4))
                .map_err(|_| SirenError::invalid_use("vulkan: co4_cnt exceeds u32::MAX"))?,
            ci4_cnt: u32::try_from(c_in.div_ceil(4))
                .map_err(|_| SirenError::invalid_use("vulkan: ci4_cnt exceeds u32::MAX"))?,
            kernel: u32::try_from(kernel)
                .map_err(|_| SirenError::invalid_use("vulkan: kernel exceeds u32::MAX"))?,
            n_pts: u32::try_from(mats.n)
                .map_err(|_| SirenError::invalid_use("vulkan: n_pts exceeds u32::MAX"))?,
            n_blk: u32::try_from(n_blk)
                .map_err(|_| SirenError::invalid_use("vulkan: n_blk exceeds u32::MAX"))?,
            tile_m: u32::try_from(mats.m)
                .map_err(|_| SirenError::invalid_use("vulkan: tile_m exceeds u32::MAX"))?,
        })
    }

    /// Packs Conv1d weights `[c_out, c_in, k]` into tiled Winograd `F(4, 4)` `f16vec4` domain.
    pub fn push_wino_f44_u_f16(
        &mut self,
        w_f32: &[f32],
        c_out: usize,
        c_in: usize,
        kernel: usize,
    ) -> SirenResult<WinoWeightRef> {
        let mats = winograd_f44_mats();
        let n_blk = kernel.div_ceil(mats.r);
        self.push_wino_u_f16(w_f32, c_out, c_in, kernel, &mats, n_blk)
    }

    /// Packs Conv1d weights `[c_out, c_in, k]` into Winograd `F(6, 3)` `f16vec4` domain.
    pub fn push_wino_f63_u_f16(
        &mut self,
        w_f32: &[f32],
        c_out: usize,
        c_in: usize,
        kernel: usize,
    ) -> SirenResult<WinoWeightRef> {
        if kernel != 3 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: winograd F(6,3) expects kernel=3, got {kernel}"
            )));
        }
        let mats = winograd_f63_mats();
        self.push_wino_u_f16(w_f32, c_out, c_in, kernel, &mats, 1)
    }

    /// Packs BiLSTM `W_hh` `[2, 4*h_dim, h_dim]` (fwd then bwd) into 128-bit `uvec4` layout.
    pub fn push_bilstm_whh_u128(
        &mut self,
        w_hh_fwd: &[f32],
        w_hh_bwd: &[f32],
        h_dim: usize,
    ) -> SirenResult<BiLstmWhhRef> {
        let expected = 4 * h_dim * h_dim;
        if w_hh_fwd.len() < expected || w_hh_bwd.len() < expected {
            return Err(SirenError::invalid_use(
                "vulkan: bilstm w_hh slice too short",
            ));
        }
        self.align_f16_words_to_u128();
        let mut combined = Vec::with_capacity(expected * 2);
        combined.extend_from_slice(&w_hh_fwd[..expected]);
        combined.extend_from_slice(&w_hh_bwd[..expected]);
        let words = pack_bilstm_whh_f16_words(&combined, h_dim);
        let new_bytes = self
            .f16_words
            .len()
            .checked_add(words.len())
            .and_then(|w| w.checked_mul(4))
            .ok_or_else(|| SirenError::out_of_memory("vulkan: bilstm slab byte overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F16 weight slab size {new_bytes} exceeds cap {cap}"
            )));
        }
        let w_off_u128 = u32::try_from(self.f16_words.len() / 4)
            .map_err(|_| SirenError::out_of_memory("vulkan: bilstm w_hh offset overflow"))?;
        self.f16_words.extend_from_slice(&words);
        Ok(BiLstmWhhRef {
            w_off_u128,
            h_dim: u32::try_from(h_dim)
                .map_err(|_| SirenError::invalid_use("vulkan: h_dim exceeds u32::MAX"))?,
        })
    }

    /// Appends F32 parameters or biases padded with trailing zeros to a multiple of 4 elements
    /// so `vec4` shader reads never go out of bounds.
    pub fn push_f32_padded4(&mut self, data: &[f32]) -> SirenResult<F32ParamRef> {
        let pad_len = data.len().next_multiple_of(4);
        if pad_len == data.len() {
            return self.push_f32(data);
        }
        let mut padded = Vec::with_capacity(pad_len);
        padded.extend_from_slice(data);
        padded.resize(pad_len, 0.0);
        let mut r = self.push_f32(&padded)?;
        r.len = u32::try_from(data.len())
            .map_err(|_| SirenError::invalid_use("vulkan: param length exceeds u32::MAX"))?;
        Ok(r)
    }

    /// Appends F32 parameters or biases into the parameter slab.
    pub fn push_f32(&mut self, data: &[f32]) -> SirenResult<F32ParamRef> {
        let new_len = self
            .f32_params
            .len()
            .checked_add(data.len())
            .ok_or_else(|| SirenError::out_of_memory("vulkan: F32 param slab overflow"))?;
        let new_bytes = new_len
            .checked_mul(4)
            .ok_or_else(|| SirenError::out_of_memory("vulkan: F32 param slab byte overflow"))?;
        let cap = MAX_SLAB_BYTES.min(MAX_GPU_BUFFER_BYTES);
        if new_bytes > cap {
            return Err(SirenError::out_of_memory(format!(
                "vulkan: F32 param slab size {new_bytes} exceeds cap {cap}"
            )));
        }
        let f32_off = u32::try_from(self.f32_params.len())
            .map_err(|_| SirenError::out_of_memory("vulkan: F32 param slab offset overflow"))?;
        let len = u32::try_from(data.len())
            .map_err(|_| SirenError::invalid_use("vulkan: param length exceeds u32::MAX"))?;
        self.f32_params.extend_from_slice(data);
        Ok(F32ParamRef { f32_off, len })
    }

    /// Uploads both slabs to device buffers. Pads `w_buf` to a 16-byte multiple so both
    /// `RGBA16F` and `RGBA32UI` uniform texel buffer views cover the full slab.
    pub fn upload(&self, ctx: &VkContext) -> SirenResult<WeightSlab> {
        let w_bytes: Vec<u8> = if self.f16_words.is_empty() {
            vec![0u8; 16]
        } else {
            let rem = self.f16_words.len() % 4;
            let pad_words = if rem == 0 { 0 } else { 4 - rem };
            let mut out = Vec::with_capacity((self.f16_words.len() + pad_words) * 4);
            for &word in &self.f16_words {
                out.extend_from_slice(&word.to_le_bytes());
            }
            for _ in 0..pad_words {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            out
        };
        let w_buf = ctx.upload_bytes(&w_bytes)?;

        let p_data: &[f32] = if self.f32_params.is_empty() {
            &[0.0f32]
        } else {
            &self.f32_params
        };
        let p_buf = match ctx.upload_f32(p_data) {
            Ok(b) => b,
            Err(err) => {
                ctx.free_buffer(w_buf);
                return Err(err);
            }
        };

        let w_view = match ctx.create_buffer_view(&w_buf, VK_FORMAT_R16G16B16A16_SFLOAT) {
            Ok(v) => Some(v),
            Err(err) => {
                ctx.free_buffer(p_buf);
                ctx.free_buffer(w_buf);
                return Err(err);
            }
        };

        let w_view_u32 = match ctx.create_buffer_view(&w_buf, VK_FORMAT_R32G32B32A32_UINT) {
            Ok(v) => Some(v),
            Err(err) => {
                if let Some(v) = w_view {
                    ctx.destroy_buffer_view(v);
                }
                ctx.free_buffer(p_buf);
                ctx.free_buffer(w_buf);
                return Err(err);
            }
        };

        Ok(WeightSlab {
            w_buf,
            w_view,
            w_view_u32,
            p_buf,
        })
    }
}

/// Uploaded device buffers for a paired F16 weight slab and F32 parameter slab.
pub struct WeightSlab {
    pub w_buf: VkBufferAlloc,
    pub w_view: Option<VkBufferViewHandle>,
    pub w_view_u32: Option<VkBufferViewHandle>,
    pub p_buf: VkBufferAlloc,
}

impl WeightSlab {
    pub fn free(self, ctx: &VkContext) {
        if let Some(v) = self.w_view_u32 {
            ctx.destroy_buffer_view(v);
        }
        if let Some(v) = self.w_view {
            ctx.destroy_buffer_view(v);
        }
        ctx.free_buffer(self.p_buf);
        ctx.free_buffer(self.w_buf);
    }
}

/// Arguments for [`VkComputePipelines::record_elem_1d`].
#[derive(Debug, Clone, Copy)]
pub struct Elem1dArgs {
    pub op: ElemOp,
    pub n: u32,
    pub d0: u32,
    pub d1: u32,
    pub d2: u32,
    pub d3: u32,
    pub param0: f32,
    pub param1: f32,
}

/// Arguments for [`VkComputePipelines::record_gemm`].
#[derive(Debug, Clone, Copy)]
pub struct GemmArgs {
    pub m: u32,
    pub n: u32,
    pub k_pad: u32,
    pub w_row_u4: u32,
    pub w_u4_off: u32,
    pub x_v4_off: u32,
    pub y_f32_off: u32,
    pub b_f32_off: u32,
    pub flags: u32,
    pub use_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_conv1d_via_gemm`].
#[derive(Debug, Clone, Copy)]
pub struct Conv1dGemmArgs {
    pub c_in: u32,
    pub t_in: u32,
    pub c_out: u32,
    pub t_out: u32,
    pub kernel: u32,
    pub stride: u32,
    pub padding: u32,
    pub dilation: u32,
    pub w_ref: F16WeightRef,
    pub b_f32_off: Option<u32>,
    pub use_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_conv_transpose1d_via_gemm`].
#[derive(Debug, Clone, Copy)]
pub struct ConvT1dGemmArgs {
    pub c_in: u32,
    pub t_in: u32,
    pub c_out: u32,
    pub t_out: u32,
    pub kernel: u32,
    pub stride: u32,
    pub padding: u32,
    pub w_ref: F16WeightRef,
    pub b_f32_off: Option<u32>,
    pub use_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_layernorm`].
#[derive(Debug, Clone, Copy)]
pub struct LayerNormArgs {
    pub rows: u32,
    pub cols: u32,
    pub w_f32_off: u32,
    pub b_f32_off: u32,
    pub flags: u32,
    pub eps: f32,
    pub alpha: f32,
}

/// Arguments for [`VkComputePipelines::record_adain_1d`].
#[derive(Debug, Clone, Copy)]
pub struct Adain1dArgs {
    pub channels: u32,
    pub t_len: u32,
    pub g_f32_off: u32,
    pub b_f32_off: u32,
    pub a_f32_off: u32,
    pub mode: AdainMode,
    pub eps: f32,
    pub leaky_alpha: f32,
}

/// Arguments for [`VkComputePipelines::record_ada_ln_concat`].
#[derive(Debug, Clone, Copy)]
pub struct AdaLnConcatArgs {
    pub n_tok: u32,
    pub dim: u32,
    pub style_dim: u32,
    pub gb_f32_off: u32,
    pub style_f32_off: u32,
    pub eps: f32,
    /// `0`: pure concat; `1`: AdaLayerNorm + style concat.
    pub flags: u32,
}

/// Arguments for [`VkComputePipelines::record_conv1d_direct_texel`].
#[derive(Debug, Clone, Copy)]
pub struct DirectConv1dArgs {
    pub t_in: u32,
    pub t_out: u32,
    pub kernel: u32,
    pub stride: u32,
    pub padding: u32,
    pub dilation: u32,
    pub w_ref: DirectWeightRef,
    pub b_f32_off: Option<u32>,
    pub add_y: bool,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_convt1d_direct_ssbo`].
#[derive(Debug, Clone, Copy)]
pub struct DirectConvT1dArgs {
    pub t_in: u32,
    pub t_out: u32,
    pub stride: u32,
    pub padding: u32,
    pub w_ref: DirectWeightRef,
    pub b_f32_off: Option<u32>,
    pub add_y: bool,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_gemm_v2_texel`].
#[derive(Debug, Clone, Copy)]
pub struct DirectGemmArgs {
    pub m: u32,
    pub w_ref: DirectWeightRef,
    pub b_f32_off: Option<u32>,
    pub flags: u32,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_adain_tc4`].
#[derive(Debug, Clone, Copy)]
pub struct AdainTc4Args {
    pub c4_cnt: u32,
    pub t_len: u32,
    pub g_f32_off: u32,
    pub b_f32_off: u32,
    pub a_f32_off: u32,
    pub mode: AdainMode,
    pub eps: f32,
    pub leaky_alpha: f32,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_elem_tc4`].
#[derive(Debug, Clone, Copy)]
pub struct ElemTc4Args {
    pub op: ElemTc4Op,
    pub n: u32,
    pub d0: u32,
    pub d1: u32,
    pub d2: u32,
    pub d3: u32,
    pub param0: f32,
    pub param1: f32,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_adain_stats_tc4`].
#[derive(Debug, Clone, Copy)]
pub struct AdainStatsTc4Args {
    pub c4_cnt: u32,
    pub t_len: u32,
    pub g_f32_off: u32,
    pub b_f32_off: u32,
    pub eps: f32,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_conv1d_winograd_f16`].
#[derive(Debug, Clone, Copy)]
pub struct WinoConv1dArgs {
    pub t_len: u32,
    pub dilation: u32,
    pub w_ref: WinoWeightRef,
    pub b_f32_off: Option<u32>,
    pub add_y: bool,
}

/// Arguments for [`VkComputePipelines::record_conv1d_winograd_f16_fused`].
#[derive(Debug, Clone, Copy)]
pub struct WinoConv1dFusedArgs {
    pub t_len: u32,
    pub dilation: u32,
    pub w_ref: WinoWeightRef,
    pub b_f32_off: Option<u32>,
    pub add_y: bool,
    /// When `Some(a_f32_off)`, fuses AdaIN (from `stats_buf`) + Snake into `wino_*_in`.
    pub fused_adain_alpha_off: Option<u32>,
    /// When `Some(scale)`, computes `y = (conv_out + res16) * scale` in `wino_*_out`.
    pub add_res_scale: Option<f32>,
}

/// Arguments for [`VkComputePipelines::record_convt1d_direct_texel`] and
/// [`VkComputePipelines::record_convt1d_utexel`].
#[derive(Debug, Clone, Copy)]
pub struct TexelConvT1dArgs {
    pub t_in: u32,
    pub t_out: u32,
    pub stride: u32,
    pub padding: u32,
    pub w_off: u32,
    pub c_out: u32,
    pub c_in: u32,
    pub co4_cnt: u32,
    pub ci4_cnt: u32,
    pub kernel: u32,
    pub b_f32_off: Option<u32>,
    pub add_y: bool,
    pub act_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_gemm_v3`].
#[derive(Debug, Clone, Copy)]
pub struct GemmV3Args {
    pub m: u32,
    pub w_ref: U128WeightRef,
    pub b_f32_off: Option<u32>,
    pub flags: u32,
}

/// Arguments for [`VkComputePipelines::record_har_sinegen`].
#[derive(Debug, Clone, Copy)]
pub struct HarSineGenArgs {
    pub n_f0: u32,
    pub n_wav: u32,
    pub ups: u32,
    pub seed: u64,
    pub use_ext_noise: bool,
}

/// Arguments for [`VkComputePipelines::record_har_stft`].
#[derive(Debug, Clone, Copy)]
pub struct HarStftArgs {
    pub n_wav: u32,
    pub n_har: u32,
    pub to_tc4: bool,
    pub out_fp16: bool,
}

/// Arguments for [`VkComputePipelines::record_istft_idft`].
#[derive(Debug, Clone, Copy)]
pub struct IstftIdftArgs {
    pub n_frames: u32,
    pub from_tc4: bool,
    pub in_fp16: bool,
    pub logmag_sinphase: bool,
}

/// Arguments for [`VkComputePipelines::record_istft_ola`].
#[derive(Debug, Clone, Copy)]
pub struct IstftOlaArgs {
    pub n_frames: u32,
    pub out_len: u32,
}

/// Owns all compiled Vulkan compute pipelines used for inference kernels.
pub struct VkComputePipelines {
    pub elem_1d: VkPipeline,
    pub gemm_f32: VkPipeline,
    pub gemm_f16: Option<VkPipeline>,
    pub im2col_1d: VkPipeline,
    pub ola_convt1d: VkPipeline,
    pub dw_convt1d_k3_s2: VkPipeline,
    pub bidir_attn: VkPipeline,
    pub layernorm: VkPipeline,
    pub adain_1d: VkPipeline,
    pub ada_ln_concat: VkPipeline,
    pub har_sinegen: VkPipeline,
    pub har_stft_f32: VkPipeline,
    pub har_stft_f16: VkPipeline,
    pub istft_idft_f32: VkPipeline,
    pub istft_idft_f16: VkPipeline,
    pub istft_ola: VkPipeline,
    pub conv1d_direct_texel_f32: Option<VkPipeline>,
    pub conv1d_direct_texel_f16: Option<VkPipeline>,
    pub convt1d_direct_ssbo_f32: Option<VkPipeline>,
    pub convt1d_direct_ssbo_f16: Option<VkPipeline>,
    pub gemm_v2_texel_f32: Option<VkPipeline>,
    pub gemm_v2_texel_f16: Option<VkPipeline>,
    pub adain_tc4_f32: Option<VkPipeline>,
    pub adain_tc4_f16: Option<VkPipeline>,
    pub adain_stats_tc4_f32: Option<VkPipeline>,
    pub adain_stats_tc4_f16: Option<VkPipeline>,
    pub elem_tc4_f32: Option<VkPipeline>,
    pub elem_tc4_f16: Option<VkPipeline>,
    pub wino_f44_in_f16: Option<VkPipeline>,
    pub wino_f44_out_f16: Option<VkPipeline>,
    pub wino_f63_in_f16: Option<VkPipeline>,
    pub wino_f63_out_f16: Option<VkPipeline>,
    pub wino_gemm_t4x8_f16: Option<VkPipeline>,
    pub convt1d_texel_f32: Option<VkPipeline>,
    pub convt1d_texel_f16: Option<VkPipeline>,
    pub convt1d_utexel_f32: Option<VkPipeline>,
    pub convt1d_utexel_f16: Option<VkPipeline>,
    pub gemm_v3_t4x4_f32: Option<VkPipeline>,
    pub gemm_v3_t2x8_f32: Option<VkPipeline>,
    pub bilstm_gpu: Option<VkPipeline>,
    pub build_ms: f64,
}

impl VkComputePipelines {
    /// Creates all compute pipelines backed by `ctx`'s pipeline cache and persists the cache.
    pub fn new(ctx: &VkContext) -> SirenResult<Self> {
        let t0 = Instant::now();
        let mut created: Vec<VkPipeline> = Vec::with_capacity(40);
        let build = |created: &mut Vec<VkPipeline>,
                     spv: &[u8],
                     bindings: u32,
                     push_bytes: u32|
         -> SirenResult<VkPipeline> {
            match ctx.create_compute_pipeline(spv, bindings, push_bytes) {
                Ok(p) => {
                    created.push(p);
                    Ok(p)
                }
                Err(err) => {
                    for p in created.drain(..) {
                        ctx.destroy_compute_pipeline(p);
                    }
                    Err(err)
                }
            }
        };
        let build_ex =
            |created: &mut Vec<VkPipeline>, spec: VkPipelineSpec| -> SirenResult<VkPipeline> {
                match ctx.create_compute_pipeline_ex(&spec) {
                    Ok(p) => {
                        created.push(p);
                        Ok(p)
                    }
                    Err(err) => {
                        for p in created.drain(..) {
                            ctx.destroy_compute_pipeline(p);
                        }
                        Err(err)
                    }
                }
            };

        let elem_1d = build(&mut created, SPV_ELEM_1D, 3, 32)?;
        let gemm_f32 = build(&mut created, SPV_GEMM_F32, 4, 36)?;
        let gemm_f16 = if ctx.info.has_fp16_compute {
            Some(build(&mut created, SPV_GEMM_F16, 4, 36)?)
        } else {
            None
        };
        let im2col_1d = build(&mut created, SPV_IM2COL_1D, 2, 40)?;
        let ola_convt1d = build(&mut created, SPV_OLA_CONVT1D, 3, 40)?;
        let dw_convt1d_k3_s2 = build(&mut created, SPV_DW_CONVT1D_K3_S2, 4, 20)?;
        let bidir_attn = build(&mut created, SPV_BIDIR_ATTN, 4, 16)?;
        let layernorm = build(&mut created, SPV_LAYERNORM, 4, 28)?;
        let adain_1d = build(&mut created, SPV_ADAIN_1D, 4, 32)?;
        let ada_ln_concat = build(&mut created, SPV_ADA_LN_CONCAT, 4, 28)?;
        let har_sinegen = build(&mut created, SPV_HAR_SINEGEN, 5, 24)?;
        let har_stft_f32 = build_ex(
            &mut created,
            VkPipelineSpec {
                spv: SPV_HAR_STFT,
                bindings: &[
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                ],
                push_bytes: 16,
                required_subgroup_size: None,
                spec_u32: TC4_UTIL_SPEC_F32,
            },
        )?;
        let har_stft_f16 = build_ex(
            &mut created,
            VkPipelineSpec {
                spv: SPV_HAR_STFT,
                bindings: &[
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                ],
                push_bytes: 16,
                required_subgroup_size: None,
                spec_u32: TC4_UTIL_SPEC_F16,
            },
        )?;
        let istft_idft_f32 = build_ex(
            &mut created,
            VkPipelineSpec {
                spv: SPV_ISTFT_IDFT,
                bindings: &[
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                ],
                push_bytes: 12,
                required_subgroup_size: None,
                spec_u32: TC4_UTIL_SPEC_F32,
            },
        )?;
        let istft_idft_f16 = build_ex(
            &mut created,
            VkPipelineSpec {
                spv: SPV_ISTFT_IDFT,
                bindings: &[
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                    VkBindingKind::StorageBuffer,
                ],
                push_bytes: 12,
                required_subgroup_size: None,
                spec_u32: TC4_UTIL_SPEC_F16,
            },
        )?;
        let istft_ola = build(&mut created, SPV_ISTFT_OLA, 2, 8)?;

        let has_direct = ctx.info.has_fp16_compute && ctx.info.has_16bit_storage;
        let req_sg64 = if ctx.can_require_subgroup_size(64) {
            Some(64)
        } else {
            None
        };
        let (
            conv1d_direct_texel_f32,
            conv1d_direct_texel_f16,
            convt1d_direct_ssbo_f32,
            convt1d_direct_ssbo_f16,
            gemm_v2_texel_f32,
            gemm_v2_texel_f16,
            adain_tc4_f32,
            adain_tc4_f16,
            elem_tc4_f32,
            elem_tc4_f16,
        ) = if has_direct {
            (
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONV1D_DIRECT_TEXEL,
                        bindings: TEXEL_DIRECT_BINDINGS,
                        push_bytes: 44,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONV1D_DIRECT_TEXEL,
                        bindings: TEXEL_DIRECT_BINDINGS,
                        push_bytes: 44,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_DIRECT_SSBO,
                        bindings: SSBO_DIRECT_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_DIRECT_SSBO,
                        bindings: SSBO_DIRECT_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_GEMM_F16_V2_TEXEL,
                        bindings: TEXEL_DIRECT_BINDINGS,
                        push_bytes: 24,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_GEMM_F16_V2_TEXEL,
                        bindings: TEXEL_DIRECT_BINDINGS,
                        push_bytes: 24,
                        required_subgroup_size: req_sg64,
                        spec_u32: DIRECT_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ADAIN_TC4,
                        bindings: ADAIN_TC4_BINDINGS,
                        push_bytes: 32,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ADAIN_TC4,
                        bindings: ADAIN_TC4_BINDINGS,
                        push_bytes: 32,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ELEM_TC4,
                        bindings: ELEM_TC4_BINDINGS,
                        push_bytes: 32,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ELEM_TC4,
                        bindings: ELEM_TC4_BINDINGS,
                        push_bytes: 32,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
            )
        } else {
            (None, None, None, None, None, None, None, None, None, None)
        };

        let (
            adain_stats_tc4_f32,
            adain_stats_tc4_f16,
            wino_f44_in_f16,
            wino_f44_out_f16,
            wino_f63_in_f16,
            wino_f63_out_f16,
            wino_gemm_t4x8_f16,
            convt1d_texel_f32,
            convt1d_texel_f16,
            convt1d_utexel_f32,
            convt1d_utexel_f16,
            gemm_v3_t4x4_f32,
            gemm_v3_t2x8_f32,
            bilstm_gpu,
        ) = if has_direct {
            (
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ADAIN_STATS_TC4,
                        bindings: ADAIN_STATS_TC4_BINDINGS,
                        push_bytes: 20,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_ADAIN_STATS_TC4,
                        bindings: ADAIN_STATS_TC4_BINDINGS,
                        push_bytes: 20,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_WINO_F44_IN,
                        bindings: WINO_IN_BINDINGS,
                        push_bytes: 36,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_WINO_F44_OUT,
                        bindings: WINO_OUT_BINDINGS,
                        push_bytes: 36,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_WINO_F63_IN,
                        bindings: WINO_IN_BINDINGS,
                        push_bytes: 36,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_WINO_F63_OUT,
                        bindings: WINO_OUT_BINDINGS,
                        push_bytes: 36,
                        required_subgroup_size: None,
                        spec_u32: TC4_UTIL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_WINO_BATCHED_GEMM,
                        bindings: WINO_GEMM_BINDINGS,
                        push_bytes: 24,
                        required_subgroup_size: req_sg64,
                        spec_u32: WINO_GEMM_SPEC_T4X8_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_DIRECT_TEXEL,
                        bindings: CONVT1D_TEXEL_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: CONVT1D_TEXEL_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_DIRECT_TEXEL,
                        bindings: CONVT1D_TEXEL_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: CONVT1D_TEXEL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_MARGIN_UTEXEL,
                        bindings: UTEXEL_MIXED_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: CONVT1D_TEXEL_SPEC_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_CONVT1D_MARGIN_UTEXEL,
                        bindings: UTEXEL_MIXED_BINDINGS,
                        push_bytes: 40,
                        required_subgroup_size: req_sg64,
                        spec_u32: CONVT1D_TEXEL_SPEC_F16,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_GEMM_F16_V3_MARGIN,
                        bindings: UTEXEL_MIXED_BINDINGS,
                        push_bytes: 24,
                        required_subgroup_size: req_sg64,
                        spec_u32: GEMM_V3_SPEC_T4X4_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_GEMM_F16_V3_MARGIN,
                        bindings: UTEXEL_MIXED_BINDINGS,
                        push_bytes: 24,
                        required_subgroup_size: req_sg64,
                        spec_u32: GEMM_V3_SPEC_T2X8_F32,
                    },
                )?),
                Some(build_ex(
                    &mut created,
                    VkPipelineSpec {
                        spv: SPV_BILSTM_GPU,
                        bindings: BILSTM_GPU_BINDINGS,
                        push_bytes: 12,
                        required_subgroup_size: req_sg64,
                        spec_u32: BILSTM_GPU_SPEC_256,
                    },
                )?),
            )
        } else {
            (
                None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            )
        };

        let _ = ctx.save_pipeline_cache();
        let build_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(Self {
            elem_1d,
            gemm_f32,
            gemm_f16,
            im2col_1d,
            ola_convt1d,
            dw_convt1d_k3_s2,
            bidir_attn,
            layernorm,
            adain_1d,
            ada_ln_concat,
            har_sinegen,
            har_stft_f32,
            har_stft_f16,
            istft_idft_f32,
            istft_idft_f16,
            istft_ola,
            conv1d_direct_texel_f32,
            conv1d_direct_texel_f16,
            convt1d_direct_ssbo_f32,
            convt1d_direct_ssbo_f16,
            gemm_v2_texel_f32,
            gemm_v2_texel_f16,
            adain_tc4_f32,
            adain_tc4_f16,
            adain_stats_tc4_f32,
            adain_stats_tc4_f16,
            elem_tc4_f32,
            elem_tc4_f16,
            wino_f44_in_f16,
            wino_f44_out_f16,
            wino_f63_in_f16,
            wino_f63_out_f16,
            wino_gemm_t4x8_f16,
            convt1d_texel_f32,
            convt1d_texel_f16,
            convt1d_utexel_f32,
            convt1d_utexel_f16,
            gemm_v3_t4x4_f32,
            gemm_v3_t2x8_f32,
            bilstm_gpu,
            build_ms,
        })
    }

    /// Returns `true` when all direct TC4 pipelines are available on this device.
    pub fn has_direct_tc4(&self) -> bool {
        self.conv1d_direct_texel_f32.is_some()
            && self.conv1d_direct_texel_f16.is_some()
            && self.convt1d_direct_ssbo_f32.is_some()
            && self.convt1d_direct_ssbo_f16.is_some()
            && self.gemm_v2_texel_f32.is_some()
            && self.gemm_v2_texel_f16.is_some()
            && self.adain_tc4_f32.is_some()
            && self.adain_tc4_f16.is_some()
            && self.adain_stats_tc4_f32.is_some()
            && self.adain_stats_tc4_f16.is_some()
            && self.elem_tc4_f32.is_some()
            && self.elem_tc4_f16.is_some()
            && self.wino_f44_in_f16.is_some()
            && self.wino_f44_out_f16.is_some()
            && self.wino_f63_in_f16.is_some()
            && self.wino_f63_out_f16.is_some()
            && self.wino_gemm_t4x8_f16.is_some()
            && self.convt1d_texel_f32.is_some()
            && self.convt1d_texel_f16.is_some()
            && self.convt1d_utexel_f32.is_some()
            && self.convt1d_utexel_f16.is_some()
            && self.gemm_v3_t4x4_f32.is_some()
            && self.gemm_v3_t2x8_f32.is_some()
            && self.bilstm_gpu.is_some()
    }

    /// Returns total number of compiled compute pipelines held by this bundle.
    pub fn pipeline_count(&self) -> usize {
        let opts = [
            self.gemm_f16,
            self.conv1d_direct_texel_f32,
            self.conv1d_direct_texel_f16,
            self.convt1d_direct_ssbo_f32,
            self.convt1d_direct_ssbo_f16,
            self.gemm_v2_texel_f32,
            self.gemm_v2_texel_f16,
            self.adain_tc4_f32,
            self.adain_tc4_f16,
            self.adain_stats_tc4_f32,
            self.adain_stats_tc4_f16,
            self.elem_tc4_f32,
            self.elem_tc4_f16,
            self.wino_f44_in_f16,
            self.wino_f44_out_f16,
            self.wino_f63_in_f16,
            self.wino_f63_out_f16,
            self.wino_gemm_t4x8_f16,
            self.convt1d_texel_f32,
            self.convt1d_texel_f16,
            self.convt1d_utexel_f32,
            self.convt1d_utexel_f16,
            self.gemm_v3_t4x4_f32,
            self.gemm_v3_t2x8_f32,
            self.bilstm_gpu,
        ];
        15 + opts.into_iter().filter(Option::is_some).count()
    }

    /// Destroys all owned pipelines and layouts.
    pub fn destroy(self, ctx: &VkContext) {
        for p in [
            self.bilstm_gpu,
            self.gemm_v3_t2x8_f32,
            self.gemm_v3_t4x4_f32,
            self.convt1d_utexel_f16,
            self.convt1d_utexel_f32,
            self.convt1d_texel_f16,
            self.convt1d_texel_f32,
            self.wino_gemm_t4x8_f16,
            self.wino_f63_out_f16,
            self.wino_f63_in_f16,
            self.wino_f44_out_f16,
            self.wino_f44_in_f16,
            self.elem_tc4_f16,
            self.elem_tc4_f32,
            self.adain_stats_tc4_f16,
            self.adain_stats_tc4_f32,
            self.adain_tc4_f16,
            self.adain_tc4_f32,
            self.gemm_v2_texel_f16,
            self.gemm_v2_texel_f32,
            self.convt1d_direct_ssbo_f16,
            self.convt1d_direct_ssbo_f32,
            self.conv1d_direct_texel_f16,
            self.conv1d_direct_texel_f32,
            self.gemm_f16,
        ]
        .into_iter()
        .flatten()
        {
            ctx.destroy_compute_pipeline(p);
        }
        ctx.destroy_compute_pipeline(self.istft_ola);
        ctx.destroy_compute_pipeline(self.istft_idft_f16);
        ctx.destroy_compute_pipeline(self.istft_idft_f32);
        ctx.destroy_compute_pipeline(self.har_stft_f16);
        ctx.destroy_compute_pipeline(self.har_stft_f32);
        ctx.destroy_compute_pipeline(self.har_sinegen);
        ctx.destroy_compute_pipeline(self.ada_ln_concat);
        ctx.destroy_compute_pipeline(self.adain_1d);
        ctx.destroy_compute_pipeline(self.layernorm);
        ctx.destroy_compute_pipeline(self.bidir_attn);
        ctx.destroy_compute_pipeline(self.dw_convt1d_k3_s2);
        ctx.destroy_compute_pipeline(self.ola_convt1d);
        ctx.destroy_compute_pipeline(self.im2col_1d);
        ctx.destroy_compute_pipeline(self.gemm_f32);
        ctx.destroy_compute_pipeline(self.elem_1d);
    }

    /// Records a `vk_elem_1d` dispatch.
    pub fn record_elem_1d(
        &self,
        batch: &mut VkBatch<'_>,
        buf_a: &VkBufferAlloc,
        buf_b: &VkBufferAlloc,
        buf_out: &VkBufferAlloc,
        args: Elem1dArgs,
    ) -> SirenResult<()> {
        if args.n == 0 {
            return Ok(());
        }
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(args.op as u32).to_le_bytes());
        push[4..8].copy_from_slice(&args.n.to_le_bytes());
        push[8..12].copy_from_slice(&args.d0.to_le_bytes());
        push[12..16].copy_from_slice(&args.d1.to_le_bytes());
        push[16..20].copy_from_slice(&args.d2.to_le_bytes());
        push[20..24].copy_from_slice(&args.d3.to_le_bytes());
        push[24..28].copy_from_slice(&args.param0.to_le_bytes());
        push[28..32].copy_from_slice(&args.param1.to_le_bytes());
        let gx = args.n.div_ceil(128);
        let op_name = elem_op_name(args.op);
        let meta = VkOpMeta {
            op: 10 + args.op as u32,
            op_name,
            m: args.d0,
            n: args.d1,
            k: args.n,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(
            meta,
            &self.elem_1d,
            &[buf_a, buf_b, buf_out],
            &push,
            gx,
            1,
            1,
        )
    }

    /// Records a tiled GEMM dispatch (uses F16 compute when available and `args.use_fp16`).
    pub fn record_gemm(
        &self,
        batch: &mut VkBatch<'_>,
        w_buf: &VkBufferAlloc,
        x_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        args: GemmArgs,
    ) -> SirenResult<()> {
        if args.m == 0 || args.n == 0 {
            return Ok(());
        }
        if !args.k_pad.is_multiple_of(8) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: GEMM k_pad ({}) must be a multiple of 8",
                args.k_pad
            )));
        }
        if args.w_row_u4 < args.k_pad / 8 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: GEMM w_row_u4 ({}) < k_pad / 8 ({})",
                args.w_row_u4,
                args.k_pad / 8
            )));
        }

        let (pipe, op, op_name) = match (args.use_fp16, self.gemm_f16.as_ref()) {
            (true, Some(p)) => (p, 1u32, "gemm_f16"),
            _ => (&self.gemm_f32, 2u32, "gemm_f32"),
        };

        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&args.m.to_le_bytes());
        push[4..8].copy_from_slice(&args.n.to_le_bytes());
        push[8..12].copy_from_slice(&args.k_pad.to_le_bytes());
        push[12..16].copy_from_slice(&args.w_row_u4.to_le_bytes());
        push[16..20].copy_from_slice(&args.w_u4_off.to_le_bytes());
        push[20..24].copy_from_slice(&args.x_v4_off.to_le_bytes());
        push[24..28].copy_from_slice(&args.y_f32_off.to_le_bytes());
        push[28..32].copy_from_slice(&args.b_f32_off.to_le_bytes());
        push[32..36].copy_from_slice(&args.flags.to_le_bytes());

        let gx = args.n.div_ceil(64);
        let gy = args.m.div_ceil(64);
        let meta = VkOpMeta {
            op,
            op_name,
            m: args.m,
            n: args.n,
            k: args.k_pad,
            flags: args.flags,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(meta, pipe, &[w_buf, x_buf, b_buf, y_buf], &push, gx, gy, 1)
    }

    /// Records a linear layer over row-major `x_tc[m, k_orig]`, padding to `k_pad` via
    /// `TRANSPOSE_2D` + `COPY_CT_SLICE_TO_TC` when `k_orig % 8 != 0`.
    pub fn record_linear_padded(
        &self,
        batch: &mut VkBatch<'_>,
        w_buf: &VkBufferAlloc,
        x_tc: &VkBufferAlloc,
        tmp_ct: &VkBufferAlloc,
        x_pad: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        m: u32,
        w_ref: F16WeightRef,
        b_f32_off: u32,
        flags: u32,
        use_fp16: bool,
    ) -> SirenResult<()> {
        if m == 0 || w_ref.n == 0 {
            return Ok(());
        }
        let x_input = if w_ref.k_orig == w_ref.k_pad {
            x_tc
        } else {
            let need_ct = (m as usize)
                .checked_mul(w_ref.k_orig as usize)
                .and_then(|e| e.checked_mul(4))
                .ok_or_else(|| SirenError::invalid_use("vulkan: linear tmp_ct size overflow"))?;
            let need_pad = (m as usize)
                .checked_mul(w_ref.k_pad as usize)
                .and_then(|e| e.checked_mul(4))
                .ok_or_else(|| SirenError::invalid_use("vulkan: linear x_pad size overflow"))?;
            if tmp_ct.size < need_ct {
                return Err(SirenError::invalid_use(format!(
                    "vulkan: linear tmp_ct buffer too small ({} < {need_ct})",
                    tmp_ct.size
                )));
            }
            if x_pad.size < need_pad {
                return Err(SirenError::invalid_use(format!(
                    "vulkan: linear x_pad buffer too small ({} < {need_pad})",
                    x_pad.size
                )));
            }
            self.record_elem_1d(
                batch,
                x_tc,
                x_tc,
                tmp_ct,
                Elem1dArgs {
                    op: ElemOp::Transpose2d,
                    n: m * w_ref.k_orig,
                    d0: m,
                    d1: w_ref.k_orig,
                    d2: 0,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                },
            )?;
            batch.barrier_compute();
            self.record_elem_1d(
                batch,
                tmp_ct,
                tmp_ct,
                x_pad,
                Elem1dArgs {
                    op: ElemOp::CopyCtSliceToTc,
                    n: m * w_ref.k_pad,
                    d0: w_ref.k_orig,
                    d1: w_ref.k_pad,
                    d2: m,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                },
            )?;
            batch.barrier_compute();
            x_pad
        };

        self.record_gemm(
            batch,
            w_buf,
            x_input,
            b_buf,
            y_buf,
            GemmArgs {
                m,
                n: w_ref.n,
                k_pad: w_ref.k_pad,
                w_row_u4: w_ref.w_row_u4,
                w_u4_off: w_ref.w_u4_off,
                x_v4_off: 0,
                y_f32_off: 0,
                b_f32_off,
                flags,
                use_fp16,
            },
        )
    }

    /// Records chunked Conv1d via `im2col_1d` + tiled `GEMM` + `COPY_TC_TO_CT_SLICE`.
    pub fn record_conv1d_via_gemm(
        &self,
        batch: &mut VkBatch<'_>,
        w_buf: &VkBufferAlloc,
        x_ct: &VkBufferAlloc,
        im2col_buf: &VkBufferAlloc,
        y_chunk_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_ct: &VkBufferAlloc,
        args: Conv1dGemmArgs,
    ) -> SirenResult<()> {
        if args.c_out == 0 || args.t_out == 0 {
            return Ok(());
        }
        let k_valid = (args.c_in as usize)
            .checked_mul(args.kernel as usize)
            .ok_or_else(|| SirenError::invalid_use("vulkan: conv1d c_in * kernel overflow"))?;
        if args.w_ref.n != args.c_out || args.w_ref.k_orig as usize != k_valid {
            return Err(SirenError::invalid_use(
                "vulkan: conv1d weight ref does not match layer dimensions",
            ));
        }

        let k_pad = args.w_ref.k_pad as usize;
        let col_row_bytes = k_pad
            .checked_mul(4)
            .ok_or_else(|| SirenError::invalid_use("vulkan: conv1d col row bytes overflow"))?;
        let y_row_bytes = (args.c_out as usize)
            .checked_mul(4)
            .ok_or_else(|| SirenError::invalid_use("vulkan: conv1d y row bytes overflow"))?;
        if col_row_bytes == 0 || y_row_bytes == 0 {
            return Ok(());
        }

        let max_rows_col = im2col_buf.size.min(MAX_SCRATCH_CHUNK_BYTES) / col_row_bytes;
        let max_rows_y = y_chunk_buf.size.min(MAX_SCRATCH_CHUNK_BYTES) / y_row_bytes;
        let max_rows = max_rows_col.min(max_rows_y);
        if max_rows == 0 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: conv1d scratch too small for 1 row (need col>={col_row_bytes}, y>={y_row_bytes})"
            )));
        }
        let t_chunk = (max_rows as u32).min(args.t_out);
        let gemm_flags = if args.b_f32_off.is_some() {
            GEMM_FLAG_BIAS
        } else {
            0
        };
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut t_start = 0u32;
        while t_start < args.t_out {
            let t_tile = (args.t_out - t_start).min(t_chunk);
            let total_col = t_tile * args.w_ref.k_pad;
            let mut push = [0u8; 40];
            push[0..4].copy_from_slice(&args.c_in.to_le_bytes());
            push[4..8].copy_from_slice(&args.t_in.to_le_bytes());
            push[8..12].copy_from_slice(&args.t_out.to_le_bytes());
            push[12..16].copy_from_slice(&t_start.to_le_bytes());
            push[16..20].copy_from_slice(&t_tile.to_le_bytes());
            push[20..24].copy_from_slice(&args.kernel.to_le_bytes());
            push[24..28].copy_from_slice(&args.stride.to_le_bytes());
            push[28..32].copy_from_slice(&args.padding.to_le_bytes());
            push[32..36].copy_from_slice(&args.dilation.to_le_bytes());
            push[36..40].copy_from_slice(&args.w_ref.k_pad.to_le_bytes());
            let gx = total_col.div_ceil(128);
            let meta = VkOpMeta {
                op: 3,
                op_name: "im2col_1d",
                m: t_tile,
                n: args.c_in,
                k: args.kernel,
                kernel: args.kernel,
                stride: args.stride,
                dilation: args.dilation,
                flags: 0,
            };
            batch.dispatch_labeled(meta, &self.im2col_1d, &[x_ct, im2col_buf], &push, gx, 1, 1)?;
            batch.barrier_compute();

            self.record_gemm(
                batch,
                w_buf,
                im2col_buf,
                b_buf,
                y_chunk_buf,
                GemmArgs {
                    m: t_tile,
                    n: args.c_out,
                    k_pad: args.w_ref.k_pad,
                    w_row_u4: args.w_ref.w_row_u4,
                    w_u4_off: args.w_ref.w_u4_off,
                    x_v4_off: 0,
                    y_f32_off: 0,
                    b_f32_off: b_off,
                    flags: gemm_flags,
                    use_fp16: args.use_fp16,
                },
            )?;
            batch.barrier_compute();

            self.record_elem_1d(
                batch,
                y_chunk_buf,
                y_chunk_buf,
                y_ct,
                Elem1dArgs {
                    op: ElemOp::CopyTcToCtSlice,
                    n: t_tile * args.c_out,
                    d0: args.c_out,
                    d1: args.t_out,
                    d2: t_start,
                    d3: 0,
                    param0: 0.0,
                    param1: 0.0,
                },
            )?;

            t_start += t_tile;
            if t_start < args.t_out {
                batch.barrier_compute();
            }
        }
        Ok(())
    }

    /// Records chunked ConvTranspose1d via `COPY_CT_SLICE_TO_TC` + tiled `GEMM` + `OLA`.
    pub fn record_conv_transpose1d_via_gemm(
        &self,
        batch: &mut VkBatch<'_>,
        w_buf: &VkBufferAlloc,
        x_ct: &VkBufferAlloc,
        x_pad_buf: &VkBufferAlloc,
        col_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_ct: &VkBufferAlloc,
        args: ConvT1dGemmArgs,
    ) -> SirenResult<()> {
        if args.c_out == 0 || args.t_out == 0 || args.t_in == 0 {
            return Ok(());
        }
        let ck = (args.c_out as usize)
            .checked_mul(args.kernel as usize)
            .ok_or_else(|| SirenError::invalid_use("vulkan: convT1d c_out * kernel overflow"))?;
        if args.w_ref.n as usize != ck || args.w_ref.k_orig != args.c_in {
            return Err(SirenError::invalid_use(
                "vulkan: convT1d weight ref does not match layer dimensions",
            ));
        }

        let x_row_bytes = (args.w_ref.k_pad as usize)
            .checked_mul(4)
            .ok_or_else(|| SirenError::invalid_use("vulkan: convT1d x row bytes overflow"))?;
        let col_row_bytes = ck
            .checked_mul(4)
            .ok_or_else(|| SirenError::invalid_use("vulkan: convT1d col row bytes overflow"))?;
        if x_row_bytes == 0 || col_row_bytes == 0 {
            return Ok(());
        }

        let max_rows_x = x_pad_buf.size.min(MAX_SCRATCH_CHUNK_BYTES) / x_row_bytes;
        let max_rows_col = col_buf.size.min(MAX_SCRATCH_CHUNK_BYTES) / col_row_bytes;
        let max_rows = max_rows_x.min(max_rows_col);
        if max_rows == 0 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: convT1d scratch too small for 1 row (need x>={x_row_bytes}, col>={col_row_bytes})"
            )));
        }

        let t_chunk = (max_rows as u32).min(args.t_in);
        let ola_flags = if args.b_f32_off.is_some() { 1u32 } else { 0u32 };
        let b_off = args.b_f32_off.unwrap_or(0);
        let ola_total = args.c_out * args.t_out;
        let ola_gx = ola_total.div_ceil(128);

        let mut t_in_start = 0u32;
        while t_in_start < args.t_in {
            let t_in_tile = (args.t_in - t_in_start).min(t_chunk);

            self.record_elem_1d(
                batch,
                x_ct,
                x_ct,
                x_pad_buf,
                Elem1dArgs {
                    op: ElemOp::CopyCtSliceToTc,
                    n: t_in_tile * args.w_ref.k_pad,
                    d0: args.c_in,
                    d1: args.w_ref.k_pad,
                    d2: args.t_in,
                    d3: t_in_start,
                    param0: 0.0,
                    param1: 0.0,
                },
            )?;
            batch.barrier_compute();

            self.record_gemm(
                batch,
                w_buf,
                x_pad_buf,
                b_buf,
                col_buf,
                GemmArgs {
                    m: t_in_tile,
                    n: ck as u32,
                    k_pad: args.w_ref.k_pad,
                    w_row_u4: args.w_ref.w_row_u4,
                    w_u4_off: args.w_ref.w_u4_off,
                    x_v4_off: 0,
                    y_f32_off: 0,
                    b_f32_off: 0,
                    flags: 0,
                    use_fp16: args.use_fp16,
                },
            )?;
            batch.barrier_compute();

            let mut push = [0u8; 40];
            push[0..4].copy_from_slice(&args.c_out.to_le_bytes());
            push[4..8].copy_from_slice(&args.t_out.to_le_bytes());
            push[8..12].copy_from_slice(&args.t_in.to_le_bytes());
            push[12..16].copy_from_slice(&t_in_start.to_le_bytes());
            push[16..20].copy_from_slice(&t_in_tile.to_le_bytes());
            push[20..24].copy_from_slice(&args.kernel.to_le_bytes());
            push[24..28].copy_from_slice(&args.stride.to_le_bytes());
            push[28..32].copy_from_slice(&args.padding.to_le_bytes());
            push[32..36].copy_from_slice(&b_off.to_le_bytes());
            push[36..40].copy_from_slice(&ola_flags.to_le_bytes());
            let meta = VkOpMeta {
                op: 4,
                op_name: "ola_convt1d",
                m: args.t_out,
                n: args.c_out,
                k: args.kernel,
                kernel: args.kernel,
                stride: args.stride,
                dilation: 1,
                flags: ola_flags,
            };
            batch.dispatch_labeled(
                meta,
                &self.ola_convt1d,
                &[col_buf, b_buf, y_ct],
                &push,
                ola_gx,
                1,
                1,
            )?;

            t_in_start += t_in_tile;
            if t_in_start < args.t_in {
                batch.barrier_compute();
            }
        }
        Ok(())
    }

    /// Records depthwise ConvTranspose1d (`k=3, stride=2, padding=1, output_padding=1`).
    pub fn record_dw_convt1d_k3_s2(
        &self,
        batch: &mut VkBatch<'_>,
        x_ct: &VkBufferAlloc,
        w_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_ct: &VkBufferAlloc,
        c: u32,
        t_in: u32,
        w_f32_off: u32,
        b_f32_off: Option<u32>,
    ) -> SirenResult<()> {
        if c == 0 || t_in == 0 {
            return Ok(());
        }
        let flags = if b_f32_off.is_some() { 1u32 } else { 0u32 };
        let b_off = b_f32_off.unwrap_or(0);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&c.to_le_bytes());
        push[4..8].copy_from_slice(&t_in.to_le_bytes());
        push[8..12].copy_from_slice(&w_f32_off.to_le_bytes());
        push[12..16].copy_from_slice(&b_off.to_le_bytes());
        push[16..20].copy_from_slice(&flags.to_le_bytes());
        let gx = (c * t_in * 2).div_ceil(128);
        let meta = VkOpMeta {
            op: 5,
            op_name: "dw_convt1d_k3_s2",
            m: t_in,
            n: c,
            k: 3,
            kernel: 3,
            stride: 2,
            dilation: 1,
            flags,
        };
        batch.dispatch_labeled(
            meta,
            &self.dw_convt1d_k3_s2,
            &[x_ct, w_buf, b_buf, y_ct],
            &push,
            gx,
            1,
            1,
        )
    }

    /// Records bidirectional multi-head attention (`[seq_len, num_heads, head_dim]`).
    pub fn record_bidir_attn(
        &self,
        batch: &mut VkBatch<'_>,
        q_buf: &VkBufferAlloc,
        k_buf: &VkBufferAlloc,
        v_buf: &VkBufferAlloc,
        o_buf: &VkBufferAlloc,
        seq_len: u32,
        num_heads: u32,
        head_dim: u32,
    ) -> SirenResult<()> {
        if seq_len == 0 || num_heads == 0 {
            return Ok(());
        }
        if head_dim == 0 || head_dim > 64 || !head_dim.is_multiple_of(4) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: bidir_attn head_dim ({head_dim}) must be in 4..=64 and divisible by 4"
            )));
        }
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&seq_len.to_le_bytes());
        push[4..8].copy_from_slice(&num_heads.to_le_bytes());
        push[8..12].copy_from_slice(&head_dim.to_le_bytes());
        push[12..16].copy_from_slice(&scale.to_le_bytes());
        let gx = seq_len.div_ceil(16);
        let gy = num_heads;
        let meta = VkOpMeta {
            op: 6,
            op_name: "bidir_attn",
            m: seq_len,
            n: num_heads,
            k: head_dim,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(
            meta,
            &self.bidir_attn,
            &[q_buf, k_buf, v_buf, o_buf],
            &push,
            gx,
            gy,
            1,
        )
    }

    /// Records row-wise LayerNorm with optional residual add and LeakyReLU.
    pub fn record_layernorm(
        &self,
        batch: &mut VkBatch<'_>,
        x_buf: &VkBufferAlloc,
        res_buf: &VkBufferAlloc,
        wb_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        args: LayerNormArgs,
    ) -> SirenResult<()> {
        if args.rows == 0 || args.cols == 0 {
            return Ok(());
        }
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&args.rows.to_le_bytes());
        push[4..8].copy_from_slice(&args.cols.to_le_bytes());
        push[8..12].copy_from_slice(&args.w_f32_off.to_le_bytes());
        push[12..16].copy_from_slice(&args.b_f32_off.to_le_bytes());
        push[16..20].copy_from_slice(&args.flags.to_le_bytes());
        push[20..24].copy_from_slice(&args.eps.to_le_bytes());
        push[24..28].copy_from_slice(&args.alpha.to_le_bytes());
        let meta = VkOpMeta {
            op: 7,
            op_name: "layernorm",
            m: args.rows,
            n: args.cols,
            flags: args.flags,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(
            meta,
            &self.layernorm,
            &[x_buf, res_buf, wb_buf, y_buf],
            &push,
            args.rows,
            1,
            1,
        )
    }

    /// Records channel-major Adaptive Instance Norm 1D with fused activation.
    pub fn record_adain_1d(
        &self,
        batch: &mut VkBatch<'_>,
        x_ct: &VkBufferAlloc,
        gb_buf: &VkBufferAlloc,
        alpha_buf: &VkBufferAlloc,
        y_ct: &VkBufferAlloc,
        args: Adain1dArgs,
    ) -> SirenResult<()> {
        if args.channels == 0 || args.t_len == 0 {
            return Ok(());
        }
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&args.channels.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_len.to_le_bytes());
        push[8..12].copy_from_slice(&args.g_f32_off.to_le_bytes());
        push[12..16].copy_from_slice(&args.b_f32_off.to_le_bytes());
        push[16..20].copy_from_slice(&args.a_f32_off.to_le_bytes());
        push[20..24].copy_from_slice(&(args.mode as u32).to_le_bytes());
        push[24..28].copy_from_slice(&args.eps.to_le_bytes());
        push[28..32].copy_from_slice(&args.leaky_alpha.to_le_bytes());
        let meta = VkOpMeta {
            op: 8,
            op_name: "adain_1d",
            m: args.t_len,
            n: args.channels,
            flags: args.mode as u32,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(
            meta,
            &self.adain_1d,
            &[x_ct, gb_buf, alpha_buf, y_ct],
            &push,
            args.channels,
            1,
            1,
        )
    }

    /// Records a direct TC4 Conv1d via uniform texel buffers (`TILE_CO=2`, `ACC_FP16=0`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_conv1d_direct_texel(
        &self,
        batch: &mut VkBatch<'_>,
        w_view: &VkBufferViewHandle,
        x_view: &VkBufferViewHandle,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: DirectConv1dArgs,
    ) -> SirenResult<()> {
        if args.t_out == 0 || args.w_ref.co4_cnt == 0 {
            return Ok(());
        }
        let pipe = if args.act_fp16 {
            self.conv1d_direct_texel_f16.as_ref()
        } else {
            self.conv1d_direct_texel_f32.as_ref()
        }
        .ok_or_else(|| {
            SirenError::hardware_failed("vulkan: conv1d_direct_texel pipeline unavailable")
        })?;

        let mut flags = 0u32;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        if args.add_y {
            flags |= DIRECT_FLAG_ADD_Y;
        }
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&args.t_in.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_out.to_le_bytes());
        push[8..12].copy_from_slice(&args.w_ref.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&args.w_ref.co4_cnt.to_le_bytes());
        push[16..20].copy_from_slice(&args.kernel.to_le_bytes());
        push[20..24].copy_from_slice(&args.stride.to_le_bytes());
        push[24..28].copy_from_slice(&args.padding.to_le_bytes());
        push[28..32].copy_from_slice(&args.dilation.to_le_bytes());
        push[32..36].copy_from_slice(&flags.to_le_bytes());
        push[36..40].copy_from_slice(&args.w_ref.w_off.to_le_bytes());
        push[40..44].copy_from_slice(&b_off.to_le_bytes());

        let (y16, y32) = if args.act_fp16 {
            (y_buf, dummy_buf)
        } else {
            (dummy_buf, y_buf)
        };
        let gx = args.t_out.div_ceil(16 * 4);
        let gy = args.w_ref.co4_cnt.div_ceil(4 * 2);
        let meta = VkOpMeta {
            op: 30,
            op_name: "conv1d_direct_texel",
            m: args.t_out,
            n: args.w_ref.c_out,
            k: args.w_ref.c_in,
            kernel: args.kernel,
            stride: args.stride,
            dilation: args.dilation,
            flags,
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_view),
                VkDescriptorBinding::UniformTexelBuffer(x_view),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            gx,
            gy,
            1,
        )
    }

    /// Records a direct TC4 ConvTranspose1d over SSBOs (`TILE_CO=2`, `ACC_FP16=0`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_convt1d_direct_ssbo(
        &self,
        batch: &mut VkBatch<'_>,
        w_buf: &VkBufferAlloc,
        x_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: DirectConvT1dArgs,
    ) -> SirenResult<()> {
        if args.t_in == 0 || args.t_out == 0 || args.w_ref.co4_cnt == 0 {
            return Ok(());
        }
        if args.stride == 0 {
            return Err(SirenError::invalid_use(
                "vulkan: convt1d_direct_ssbo stride must be > 0",
            ));
        }
        let pipe = if args.act_fp16 {
            self.convt1d_direct_ssbo_f16.as_ref()
        } else {
            self.convt1d_direct_ssbo_f32.as_ref()
        }
        .ok_or_else(|| {
            SirenError::hardware_failed("vulkan: convt1d_direct_ssbo pipeline unavailable")
        })?;

        let mut flags = 0u32;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        if args.add_y {
            flags |= DIRECT_FLAG_ADD_Y;
        }
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&args.t_in.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_out.to_le_bytes());
        push[8..12].copy_from_slice(&args.w_ref.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&args.w_ref.co4_cnt.to_le_bytes());
        push[16..20].copy_from_slice(&args.w_ref.kernel.to_le_bytes());
        push[20..24].copy_from_slice(&args.stride.to_le_bytes());
        push[24..28].copy_from_slice(&args.padding.to_le_bytes());
        push[28..32].copy_from_slice(&flags.to_le_bytes());
        push[32..36].copy_from_slice(&args.w_ref.w_off.to_le_bytes());
        push[36..40].copy_from_slice(&b_off.to_le_bytes());

        let (x16, x32, y16, y32) = if args.act_fp16 {
            (x_buf, dummy_buf, y_buf, dummy_buf)
        } else {
            (dummy_buf, x_buf, dummy_buf, y_buf)
        };
        let q_count = args
            .t_out
            .saturating_add(args.padding)
            .div_ceil(args.stride);
        let gx = q_count.div_ceil(16 * 4);
        let gy = args.w_ref.co4_cnt.div_ceil(4 * 2);
        let gz = args.stride;
        let meta = VkOpMeta {
            op: 32,
            op_name: "convt1d_direct_ssbo",
            m: args.t_out,
            n: args.w_ref.c_out,
            k: args.w_ref.c_in,
            kernel: args.w_ref.kernel,
            stride: args.stride,
            dilation: 1,
            flags,
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::StorageBuffer(w_buf),
                VkDescriptorBinding::StorageBuffer(x16),
                VkDescriptorBinding::StorageBuffer(x32),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            gx,
            gy,
            gz,
        )
    }

    /// Records a direct GEMM v2 dispatch via uniform texel buffers (`TILE_CO=2`, `ACC_FP16=0`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_v2_texel(
        &self,
        batch: &mut VkBatch<'_>,
        w_view: &VkBufferViewHandle,
        x_view: &VkBufferViewHandle,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: DirectGemmArgs,
    ) -> SirenResult<()> {
        if args.m == 0 || args.w_ref.co4_cnt == 0 {
            return Ok(());
        }
        let pipe = if args.act_fp16 {
            self.gemm_v2_texel_f16.as_ref()
        } else {
            self.gemm_v2_texel_f32.as_ref()
        }
        .ok_or_else(|| SirenError::hardware_failed("vulkan: gemm_v2_texel pipeline unavailable"))?;

        let mut flags = args.flags;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&args.m.to_le_bytes());
        push[4..8].copy_from_slice(&args.w_ref.co4_cnt.to_le_bytes());
        push[8..12].copy_from_slice(&args.w_ref.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&flags.to_le_bytes());
        push[16..20].copy_from_slice(&args.w_ref.w_off.to_le_bytes());
        push[20..24].copy_from_slice(&b_off.to_le_bytes());

        let (y16, y32) = if args.act_fp16 {
            (y_buf, dummy_buf)
        } else {
            (dummy_buf, y_buf)
        };
        let gx = args.m.div_ceil(16 * 4);
        let gy = args.w_ref.co4_cnt.div_ceil(4 * 2);
        let meta = VkOpMeta {
            op: 31,
            op_name: "gemm_v2_texel",
            m: args.m,
            n: args.w_ref.c_out,
            k: args.w_ref.c_in,
            flags,
            ..VkOpMeta::default()
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_view),
                VkDescriptorBinding::UniformTexelBuffer(x_view),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            gx,
            gy,
            1,
        )
    }

    /// Records vectorized TC4 Adaptive Instance Norm 1D with fused activation.
    #[allow(clippy::too_many_arguments)]
    pub fn record_adain_tc4(
        &self,
        batch: &mut VkBatch<'_>,
        x_buf: &VkBufferAlloc,
        gb_buf: &VkBufferAlloc,
        alpha_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: AdainTc4Args,
    ) -> SirenResult<()> {
        if args.c4_cnt == 0 || args.t_len == 0 {
            return Ok(());
        }
        let pipe = if args.act_fp16 {
            self.adain_tc4_f16.as_ref()
        } else {
            self.adain_tc4_f32.as_ref()
        }
        .ok_or_else(|| SirenError::hardware_failed("vulkan: adain_tc4 pipeline unavailable"))?;

        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&args.c4_cnt.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_len.to_le_bytes());
        push[8..12].copy_from_slice(&args.g_f32_off.to_le_bytes());
        push[12..16].copy_from_slice(&args.b_f32_off.to_le_bytes());
        push[16..20].copy_from_slice(&args.a_f32_off.to_le_bytes());
        push[20..24].copy_from_slice(&(args.mode as u32).to_le_bytes());
        push[24..28].copy_from_slice(&args.eps.to_le_bytes());
        push[28..32].copy_from_slice(&args.leaky_alpha.to_le_bytes());

        let (x16, x32, y16, y32) = if args.act_fp16 {
            (x_buf, dummy_buf, y_buf, dummy_buf)
        } else {
            (dummy_buf, x_buf, dummy_buf, y_buf)
        };
        let meta = VkOpMeta {
            op: 33,
            op_name: "adain_tc4",
            m: args.t_len,
            n: args.c4_cnt * 4,
            flags: args.mode as u32,
            ..VkOpMeta::default()
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::StorageBuffer(x16),
                VkDescriptorBinding::StorageBuffer(x32),
                VkDescriptorBinding::StorageBuffer(gb_buf),
                VkDescriptorBinding::StorageBuffer(alpha_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            args.c4_cnt,
            1,
            1,
        )
    }

    /// Records 1-pass shifted mean + variance AdaIN statistics over TC4 into `stats_buf`
    /// (`3` `vec4`s per `c4`: `[mu, scale, bias]`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_adain_stats_tc4(
        &self,
        batch: &mut VkBatch<'_>,
        x_buf: &VkBufferAlloc,
        gb_buf: &VkBufferAlloc,
        stats_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: AdainStatsTc4Args,
    ) -> SirenResult<()> {
        if args.c4_cnt == 0 || args.t_len == 0 {
            return Ok(());
        }
        let min_stats_bytes = (args.c4_cnt as u64) * 3 * 16;
        if (stats_buf.size as u64) < min_stats_bytes {
            return Err(SirenError::hardware_failed(format!(
                "vulkan: adain_stats stats_buf too small ({} < {min_stats_bytes} bytes for c4_cnt={})",
                stats_buf.size, args.c4_cnt
            )));
        }
        let pipe = if args.act_fp16 {
            self.adain_stats_tc4_f16.as_ref()
        } else {
            self.adain_stats_tc4_f32.as_ref()
        }
        .ok_or_else(|| {
            SirenError::hardware_failed("vulkan: adain_stats_tc4 pipeline unavailable")
        })?;

        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&args.c4_cnt.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_len.to_le_bytes());
        push[8..12].copy_from_slice(&args.g_f32_off.to_le_bytes());
        push[12..16].copy_from_slice(&args.b_f32_off.to_le_bytes());
        push[16..20].copy_from_slice(&args.eps.to_le_bytes());

        let (x16, x32) = if args.act_fp16 {
            (x_buf, dummy_buf)
        } else {
            (dummy_buf, x_buf)
        };
        let meta = VkOpMeta {
            op: 57,
            op_name: "adain_stats",
            m: args.t_len,
            n: args.c4_cnt * 4,
            ..VkOpMeta::default()
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::StorageBuffer(x16),
                VkDescriptorBinding::StorageBuffer(x32),
                VkDescriptorBinding::StorageBuffer(gb_buf),
                VkDescriptorBinding::StorageBuffer(stats_buf),
            ],
            &push,
            args.c4_cnt,
            1,
            1,
        )
    }

    /// Records a vectorized TC4 elementwise / layout / conversion / depthwise-upsample op.
    #[allow(clippy::too_many_arguments)]
    pub fn record_elem_tc4(
        &self,
        batch: &mut VkBatch<'_>,
        a_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        p_buf: &VkBufferAlloc,
        o_buf: &VkBufferAlloc,
        of32_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: ElemTc4Args,
    ) -> SirenResult<()> {
        if args.n == 0 {
            return Ok(());
        }
        let pipe = if args.act_fp16 {
            self.elem_tc4_f16.as_ref()
        } else {
            self.elem_tc4_f32.as_ref()
        }
        .ok_or_else(|| SirenError::hardware_failed("vulkan: elem_tc4 pipeline unavailable"))?;

        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(args.op as u32).to_le_bytes());
        push[4..8].copy_from_slice(&args.n.to_le_bytes());
        push[8..12].copy_from_slice(&args.d0.to_le_bytes());
        push[12..16].copy_from_slice(&args.d1.to_le_bytes());
        push[16..20].copy_from_slice(&args.d2.to_le_bytes());
        push[20..24].copy_from_slice(&args.d3.to_le_bytes());
        push[24..28].copy_from_slice(&args.param0.to_le_bytes());
        push[28..32].copy_from_slice(&args.param1.to_le_bytes());

        let (a16, a32, b16, b32, o16, o32) = if args.act_fp16 {
            (a_buf, dummy_buf, b_buf, dummy_buf, o_buf, dummy_buf)
        } else {
            (dummy_buf, a_buf, dummy_buf, b_buf, dummy_buf, o_buf)
        };
        let gx = args.n.div_ceil(256);
        let meta = VkOpMeta {
            op: 40 + args.op as u32,
            op_name: elem_tc4_op_name(args.op),
            m: args.d0,
            n: args.d1,
            k: args.n,
            ..VkOpMeta::default()
        };
        batch.dispatch_ex(
            meta,
            pipe,
            &[
                VkDescriptorBinding::StorageBuffer(a16),
                VkDescriptorBinding::StorageBuffer(a32),
                VkDescriptorBinding::StorageBuffer(b16),
                VkDescriptorBinding::StorageBuffer(b32),
                VkDescriptorBinding::StorageBuffer(p_buf),
                VkDescriptorBinding::StorageBuffer(o16),
                VkDescriptorBinding::StorageBuffer(o32),
                VkDescriptorBinding::StorageBuffer(of32_buf),
            ],
            &push,
            gx,
            1,
            1,
        )
    }

    /// Computes minimum `f16vec4` element count required for `wino_v` and `wino_m` scratch buffers.
    pub fn wino_scratch_c4_elems(t_len: u32, dilation: u32, w_ref: WinoWeightRef) -> usize {
        if t_len == 0 || dilation == 0 || w_ref.tile_m == 0 {
            return 0;
        }
        let max_stream = t_len.div_ceil(dilation);
        let tiles_per_stream = max_stream.div_ceil(w_ref.tile_m);
        let tiles_stride = tiles_per_stream.saturating_add(w_ref.n_blk.saturating_sub(1));
        let total_tiles = (dilation as usize).saturating_mul(tiles_stride as usize);
        let max_c4 = w_ref.ci4_cnt.max(w_ref.co4_cnt) as usize;
        (w_ref.n_pts as usize)
            .saturating_mul(total_tiles)
            .saturating_mul(max_c4)
    }

    /// Records a 3-stage 1D Winograd Conv1d (`F(6,3)` for `k=3`, tiled `F(4,4)` for `k=7,11`)
    /// with FP32 transforms, FP32 accumulation, and FP16 `V`/`M`/`X`/`Y` storage.
    #[allow(clippy::too_many_arguments)]
    pub fn record_conv1d_winograd_f16(
        &self,
        batch: &mut VkBatch<'_>,
        u_view: &VkBufferViewHandle,
        mat_buf: &VkBufferAlloc,
        x16_buf: &VkBufferAlloc,
        v16_buf: &VkBufferAlloc,
        v16_view: &VkBufferViewHandle,
        m16_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y16_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: WinoConv1dArgs,
    ) -> SirenResult<()> {
        self.record_conv1d_winograd_f16_fused(
            batch,
            u_view,
            mat_buf,
            x16_buf,
            v16_buf,
            v16_view,
            m16_buf,
            b_buf,
            y16_buf,
            dummy_buf,
            dummy_buf,
            dummy_buf,
            dummy_buf,
            WinoConv1dFusedArgs {
                t_len: args.t_len,
                dilation: args.dilation,
                w_ref: args.w_ref,
                b_f32_off: args.b_f32_off,
                add_y: args.add_y,
                fused_adain_alpha_off: None,
                add_res_scale: None,
            },
        )
    }

    /// Records a 3-stage 1D Winograd Conv1d (`F(6,3)` for `k=3`, tiled `F(4,4)` for `k=7,11`)
    /// with optional fused AdaIN+Snake in `wino_*_in` and optional fused residual add+scale in
    /// `wino_*_out`. Always FP32 transforms and FP32 accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn record_conv1d_winograd_f16_fused(
        &self,
        batch: &mut VkBatch<'_>,
        u_view: &VkBufferViewHandle,
        mat_buf: &VkBufferAlloc,
        x16_buf: &VkBufferAlloc,
        v16_buf: &VkBufferAlloc,
        v16_view: &VkBufferViewHandle,
        m16_buf: &VkBufferAlloc,
        b_buf: &VkBufferAlloc,
        y16_buf: &VkBufferAlloc,
        stats_buf: &VkBufferAlloc,
        alpha_buf: &VkBufferAlloc,
        res16_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: WinoConv1dFusedArgs,
    ) -> SirenResult<()> {
        if args.t_len == 0 || args.w_ref.co4_cnt == 0 {
            return Ok(());
        }
        let is_f63 = args.w_ref.n_pts == 8;
        let (in_pipe, out_pipe, gemm_pipe) = if is_f63 {
            (
                self.wino_f63_in_f16.as_ref(),
                self.wino_f63_out_f16.as_ref(),
                self.wino_gemm_t4x8_f16.as_ref(),
            )
        } else {
            (
                self.wino_f44_in_f16.as_ref(),
                self.wino_f44_out_f16.as_ref(),
                self.wino_gemm_t4x8_f16.as_ref(),
            )
        };
        let (Some(in_pipe), Some(out_pipe), Some(gemm_pipe)) = (in_pipe, out_pipe, gemm_pipe)
        else {
            return Err(SirenError::hardware_failed(
                "vulkan: winograd pipeline unavailable",
            ));
        };

        let w = args.w_ref;
        if args.dilation == 0 || w.tile_m == 0 || w.kernel == 0 || w.n_blk == 0 {
            return Err(SirenError::invalid_use(
                "vulkan: winograd requires dilation > 0, tile_m > 0, kernel > 0, n_blk > 0",
            ));
        }
        let pad_j = (w.kernel - 1) / 2;
        let max_stream = args.t_len.div_ceil(args.dilation);
        let tiles_per_stream = max_stream.div_ceil(w.tile_m);
        let tiles_stride = tiles_per_stream
            .checked_add(w.n_blk - 1)
            .ok_or_else(|| SirenError::invalid_use("vulkan: winograd tiles_stride overflow"))?;
        let total_tiles = args
            .dilation
            .checked_mul(tiles_stride)
            .ok_or_else(|| SirenError::invalid_use("vulkan: winograd total_tiles overflow"))?;

        let (a_f32_off, in_flags) = match args.fused_adain_alpha_off {
            Some(off) => (off, 1u32),
            None => (0u32, 0u32),
        };
        let mut push_in = [0u8; 36];
        push_in[0..4].copy_from_slice(&args.t_len.to_le_bytes());
        push_in[4..8].copy_from_slice(&w.ci4_cnt.to_le_bytes());
        push_in[8..12].copy_from_slice(&args.dilation.to_le_bytes());
        push_in[12..16].copy_from_slice(&pad_j.to_le_bytes());
        push_in[16..20].copy_from_slice(&tiles_per_stream.to_le_bytes());
        push_in[20..24].copy_from_slice(&tiles_stride.to_le_bytes());
        push_in[24..28].copy_from_slice(&total_tiles.to_le_bytes());
        push_in[28..32].copy_from_slice(&a_f32_off.to_le_bytes());
        push_in[32..36].copy_from_slice(&in_flags.to_le_bytes());
        let (stats_bind, alpha_bind) = if in_flags != 0 {
            (stats_buf, alpha_buf)
        } else {
            (dummy_buf, dummy_buf)
        };
        batch.dispatch_ex(
            VkOpMeta {
                op: 50,
                op_name: if is_f63 { "wino_f63_in" } else { "wino_f44_in" },
                m: args.t_len,
                n: w.c_in,
                k: total_tiles,
                kernel: w.kernel,
                dilation: args.dilation,
                flags: in_flags,
                ..VkOpMeta::default()
            },
            in_pipe,
            &[
                VkDescriptorBinding::StorageBuffer(x16_buf),
                VkDescriptorBinding::StorageBuffer(mat_buf),
                VkDescriptorBinding::StorageBuffer(dummy_buf),
                VkDescriptorBinding::StorageBuffer(v16_buf),
                VkDescriptorBinding::StorageBuffer(stats_bind),
                VkDescriptorBinding::StorageBuffer(alpha_bind),
            ],
            &push_in,
            w.ci4_cnt.div_ceil(32),
            total_tiles.div_ceil(4),
            1,
        )?;
        batch.barrier_compute();

        let mut push_g = [0u8; 24];
        push_g[0..4].copy_from_slice(&total_tiles.to_le_bytes());
        push_g[4..8].copy_from_slice(&w.ci4_cnt.to_le_bytes());
        push_g[8..12].copy_from_slice(&w.co4_cnt.to_le_bytes());
        push_g[12..16].copy_from_slice(&w.n_pts.to_le_bytes());
        push_g[16..20].copy_from_slice(&w.n_blk.to_le_bytes());
        push_g[20..24].copy_from_slice(&w.u_off.to_le_bytes());
        batch.dispatch_ex(
            VkOpMeta {
                op: 51,
                op_name: if is_f63 {
                    "wino_f63_gemm"
                } else {
                    "wino_f44_gemm"
                },
                m: total_tiles,
                n: w.c_out,
                k: w.c_in,
                kernel: w.kernel,
                dilation: args.dilation,
                ..VkOpMeta::default()
            },
            gemm_pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(u_view),
                VkDescriptorBinding::UniformTexelBuffer(v16_view),
                VkDescriptorBinding::StorageBuffer(dummy_buf),
                VkDescriptorBinding::StorageBuffer(m16_buf),
            ],
            &push_g,
            total_tiles.div_ceil(16 * 4),
            w.co4_cnt.div_ceil(4 * 2),
            w.n_pts,
        )?;
        batch.barrier_compute();

        let mut flags = 0u32;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        if args.add_y {
            flags |= DIRECT_FLAG_ADD_Y;
        }
        let (out_scale, res_bind) = match args.add_res_scale {
            Some(scale) => {
                flags |= 4u32;
                (scale, res16_buf)
            }
            None => (1.0f32, dummy_buf),
        };
        let b_off = args.b_f32_off.unwrap_or(0);
        let mut push_out = [0u8; 36];
        push_out[0..4].copy_from_slice(&args.t_len.to_le_bytes());
        push_out[4..8].copy_from_slice(&w.co4_cnt.to_le_bytes());
        push_out[8..12].copy_from_slice(&args.dilation.to_le_bytes());
        push_out[12..16].copy_from_slice(&tiles_per_stream.to_le_bytes());
        push_out[16..20].copy_from_slice(&tiles_stride.to_le_bytes());
        push_out[20..24].copy_from_slice(&total_tiles.to_le_bytes());
        push_out[24..28].copy_from_slice(&flags.to_le_bytes());
        push_out[28..32].copy_from_slice(&b_off.to_le_bytes());
        push_out[32..36].copy_from_slice(&out_scale.to_le_bytes());
        batch.dispatch_ex(
            VkOpMeta {
                op: 52,
                op_name: if is_f63 {
                    "wino_f63_out"
                } else {
                    "wino_f44_out"
                },
                m: args.t_len,
                n: w.c_out,
                k: total_tiles,
                kernel: w.kernel,
                dilation: args.dilation,
                flags,
                ..VkOpMeta::default()
            },
            out_pipe,
            &[
                VkDescriptorBinding::StorageBuffer(dummy_buf),
                VkDescriptorBinding::StorageBuffer(m16_buf),
                VkDescriptorBinding::StorageBuffer(mat_buf),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16_buf),
                VkDescriptorBinding::StorageBuffer(res_bind),
            ],
            &push_out,
            w.co4_cnt.div_ceil(32),
            total_tiles.div_ceil(4),
            1,
        )
    }

    /// Records a direct ConvTranspose1d via 64-bit `RGBA16F` samplerBuffer (`t4x8`, `sg64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_convt1d_direct_texel(
        &self,
        batch: &mut VkBatch<'_>,
        w_view: &VkBufferViewHandle,
        x_view: &VkBufferViewHandle,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: TexelConvT1dArgs,
    ) -> SirenResult<()> {
        if args.t_in == 0 || args.t_out == 0 || args.co4_cnt == 0 {
            return Ok(());
        }
        if args.stride == 0 {
            return Err(SirenError::invalid_use(
                "vulkan: convt1d_direct_texel stride must be > 0",
            ));
        }
        let pipe = if args.act_fp16 {
            self.convt1d_texel_f16.as_ref()
        } else {
            self.convt1d_texel_f32.as_ref()
        }
        .ok_or_else(|| {
            SirenError::hardware_failed("vulkan: convt1d_direct_texel pipeline unavailable")
        })?;

        let mut flags = 0u32;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        if args.add_y {
            flags |= DIRECT_FLAG_ADD_Y;
        }
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&args.t_in.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_out.to_le_bytes());
        push[8..12].copy_from_slice(&args.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&args.co4_cnt.to_le_bytes());
        push[16..20].copy_from_slice(&args.kernel.to_le_bytes());
        push[20..24].copy_from_slice(&args.stride.to_le_bytes());
        push[24..28].copy_from_slice(&args.padding.to_le_bytes());
        push[28..32].copy_from_slice(&flags.to_le_bytes());
        push[32..36].copy_from_slice(&args.w_off.to_le_bytes());
        push[36..40].copy_from_slice(&b_off.to_le_bytes());

        let (y16, y32) = if args.act_fp16 {
            (y_buf, dummy_buf)
        } else {
            (dummy_buf, y_buf)
        };
        let q_count = args
            .t_out
            .saturating_add(args.padding)
            .div_ceil(args.stride);
        batch.dispatch_ex(
            VkOpMeta {
                op: 53,
                op_name: "convt1d_direct_texel",
                m: args.t_out,
                n: args.c_out,
                k: args.c_in,
                kernel: args.kernel,
                stride: args.stride,
                dilation: 1,
                flags,
            },
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_view),
                VkDescriptorBinding::UniformTexelBuffer(x_view),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            q_count.div_ceil(16 * 4),
            args.co4_cnt.div_ceil(4 * 2),
            args.stride,
        )
    }

    /// Records a direct ConvTranspose1d via 128-bit `R32G32B32A32_UINT` `usamplerBuffer` weights
    /// (`t4x8`, `sg64`). `args.w_off` is in 16-byte `uvec4` texels.
    #[allow(clippy::too_many_arguments)]
    pub fn record_convt1d_utexel(
        &self,
        batch: &mut VkBatch<'_>,
        w_view_u32: &VkBufferViewHandle,
        x_view_u32: &VkBufferViewHandle,
        x_view_f32: &VkBufferViewHandle,
        b_buf: &VkBufferAlloc,
        y_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: TexelConvT1dArgs,
    ) -> SirenResult<()> {
        if args.t_in == 0 || args.t_out == 0 || args.co4_cnt == 0 {
            return Ok(());
        }
        if args.stride == 0 {
            return Err(SirenError::invalid_use(
                "vulkan: convt1d_utexel stride must be > 0",
            ));
        }
        if !args.ci4_cnt.is_multiple_of(2) {
            return Err(SirenError::invalid_use(format!(
                "vulkan: convt1d_utexel requires even ci4_cnt (got {})",
                args.ci4_cnt
            )));
        }
        let pipe = if args.act_fp16 {
            self.convt1d_utexel_f16.as_ref()
        } else {
            self.convt1d_utexel_f32.as_ref()
        }
        .ok_or_else(|| {
            SirenError::hardware_failed("vulkan: convt1d_utexel pipeline unavailable")
        })?;

        let mut flags = 0u32;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        if args.add_y {
            flags |= DIRECT_FLAG_ADD_Y;
        }
        let b_off = args.b_f32_off.unwrap_or(0);

        let mut push = [0u8; 40];
        push[0..4].copy_from_slice(&args.t_in.to_le_bytes());
        push[4..8].copy_from_slice(&args.t_out.to_le_bytes());
        push[8..12].copy_from_slice(&args.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&args.co4_cnt.to_le_bytes());
        push[16..20].copy_from_slice(&args.kernel.to_le_bytes());
        push[20..24].copy_from_slice(&args.stride.to_le_bytes());
        push[24..28].copy_from_slice(&args.padding.to_le_bytes());
        push[28..32].copy_from_slice(&flags.to_le_bytes());
        push[32..36].copy_from_slice(&args.w_off.to_le_bytes());
        push[36..40].copy_from_slice(&b_off.to_le_bytes());

        let (y16, y32) = if args.act_fp16 {
            (y_buf, dummy_buf)
        } else {
            (dummy_buf, y_buf)
        };
        let q_count = args
            .t_out
            .saturating_add(args.padding)
            .div_ceil(args.stride);
        batch.dispatch_ex(
            VkOpMeta {
                op: 54,
                op_name: "convt1d_utexel",
                m: args.t_out,
                n: args.c_out,
                k: args.c_in,
                kernel: args.kernel,
                stride: args.stride,
                dilation: 1,
                flags,
            },
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_view_u32),
                VkDescriptorBinding::UniformTexelBuffer(x_view_u32),
                VkDescriptorBinding::UniformTexelBuffer(x_view_f32),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(y16),
                VkDescriptorBinding::StorageBuffer(y32),
            ],
            &push,
            q_count.div_ceil(16 * 4),
            args.co4_cnt.div_ceil(4 * 2),
            args.stride,
        )
    }

    /// Records a 128-bit `usamplerBuffer`-weight GEMM v3 dispatch with exact FP32 activations and
    /// FP32 output (`t4x4` when `N <= 1024`, `t2x8` when `N > 1024`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_v3(
        &self,
        batch: &mut VkBatch<'_>,
        w_view_u32: &VkBufferViewHandle,
        x_view_f32: &VkBufferViewHandle,
        dummy_view_u32: &VkBufferViewHandle,
        b_buf: &VkBufferAlloc,
        y32_buf: &VkBufferAlloc,
        dummy_buf: &VkBufferAlloc,
        args: GemmV3Args,
    ) -> SirenResult<()> {
        if args.m == 0 || args.w_ref.co4_cnt == 0 {
            return Ok(());
        }
        let use_t2x8 = args.w_ref.c_out > 1024;
        let (pipe, tile_m, tile_co, op_name) = if use_t2x8 {
            (self.gemm_v3_t2x8_f32.as_ref(), 2u32, 2u32, "gemm_v3_t2x8")
        } else {
            (self.gemm_v3_t4x4_f32.as_ref(), 4u32, 1u32, "gemm_v3_t4x4")
        };
        let pipe = pipe
            .ok_or_else(|| SirenError::hardware_failed("vulkan: gemm_v3 pipeline unavailable"))?;

        let mut flags = args.flags;
        if args.b_f32_off.is_some() {
            flags |= DIRECT_FLAG_BIAS;
        }
        let b_off = args.b_f32_off.unwrap_or(0);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&args.m.to_le_bytes());
        push[4..8].copy_from_slice(&args.w_ref.co4_cnt.to_le_bytes());
        push[8..12].copy_from_slice(&args.w_ref.ci4_cnt.to_le_bytes());
        push[12..16].copy_from_slice(&flags.to_le_bytes());
        push[16..20].copy_from_slice(&args.w_ref.w_off_u128.to_le_bytes());
        push[20..24].copy_from_slice(&b_off.to_le_bytes());

        batch.dispatch_ex(
            VkOpMeta {
                op: 55,
                op_name,
                m: args.m,
                n: args.w_ref.c_out,
                k: args.w_ref.c_in,
                flags,
                ..VkOpMeta::default()
            },
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_view_u32),
                VkDescriptorBinding::UniformTexelBuffer(dummy_view_u32),
                VkDescriptorBinding::UniformTexelBuffer(x_view_f32),
                VkDescriptorBinding::StorageBuffer(b_buf),
                VkDescriptorBinding::StorageBuffer(dummy_buf),
                VkDescriptorBinding::StorageBuffer(y32_buf),
            ],
            &push,
            args.m.div_ceil(8 * tile_m),
            args.w_ref.co4_cnt.div_ceil(8 * tile_co),
            1,
        )
    }

    /// Records exact FP32 AdaLayerNorm (or pure copy when `flags == 0`) fused with style concat.
    pub fn record_ada_ln_concat(
        &self,
        batch: &mut VkBatch<'_>,
        y_buf: &VkBufferAlloc,
        gb_buf: &VkBufferAlloc,
        style_buf: &VkBufferAlloc,
        out_buf: &VkBufferAlloc,
        args: AdaLnConcatArgs,
    ) -> SirenResult<()> {
        if args.n_tok == 0 || (args.dim == 0 && args.style_dim == 0) {
            return Ok(());
        }
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&args.n_tok.to_le_bytes());
        push[4..8].copy_from_slice(&args.dim.to_le_bytes());
        push[8..12].copy_from_slice(&args.style_dim.to_le_bytes());
        push[12..16].copy_from_slice(&args.gb_f32_off.to_le_bytes());
        push[16..20].copy_from_slice(&args.style_f32_off.to_le_bytes());
        push[20..24].copy_from_slice(&args.eps.to_le_bytes());
        push[24..28].copy_from_slice(&args.flags.to_le_bytes());
        let meta = VkOpMeta {
            op: 58,
            op_name: "ada_ln_concat",
            m: args.n_tok,
            n: args.dim + args.style_dim,
            k: args.dim,
            flags: args.flags,
            ..VkOpMeta::default()
        };
        batch.dispatch_labeled(
            meta,
            &self.ada_ln_concat,
            &[y_buf, gb_buf, style_buf, out_buf],
            &push,
            args.n_tok.div_ceil(64),
            1,
            1,
        )
    }

    /// Records the persistent 2-WG GPU BiLSTM recurrent step kernel (`WG_X=256`, `h_dim=256`).
    pub fn record_bilstm_gpu(
        &self,
        batch: &mut VkBatch<'_>,
        w_hh_view_u32: &VkBufferViewHandle,
        gates_ih_f32: &VkBufferAlloc,
        y_f32: &VkBufferAlloc,
        t_len: u32,
        w_ref: BiLstmWhhRef,
    ) -> SirenResult<()> {
        if t_len == 0 {
            return Ok(());
        }
        if w_ref.h_dim != 256 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: bilstm_gpu requires h_dim=256, got {}",
                w_ref.h_dim
            )));
        }
        let pipe = self.bilstm_gpu.as_ref().ok_or_else(|| {
            SirenError::hardware_failed("vulkan: bilstm_gpu pipeline unavailable")
        })?;
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&t_len.to_le_bytes());
        push[4..8].copy_from_slice(&w_ref.h_dim.to_le_bytes());
        push[8..12].copy_from_slice(&w_ref.w_off_u128.to_le_bytes());
        batch.dispatch_ex(
            VkOpMeta {
                op: 56,
                op_name: "bilstm_gpu",
                m: t_len,
                n: w_ref.h_dim * 2,
                k: w_ref.h_dim,
                ..VkOpMeta::default()
            },
            pipe,
            &[
                VkDescriptorBinding::UniformTexelBuffer(w_hh_view_u32),
                VkDescriptorBinding::StorageBuffer(gates_ih_f32),
                VkDescriptorBinding::StorageBuffer(y_f32),
            ],
            &push,
            1,
            1,
            2,
        )
    }

    /// Records `vk_har_sinegen` (pure FP32 SineGen + linear merge + tanh, 1 thread/sample).
    #[allow(clippy::too_many_arguments)]
    pub fn record_har_sinegen(
        &self,
        batch: &mut VkBatch<'_>,
        f0_buf: &VkBufferAlloc,
        phase_buf: &VkBufferAlloc,
        lin_w_buf: &VkBufferAlloc,
        ext_noise_buf: &VkBufferAlloc,
        src_buf: &VkBufferAlloc,
        args: HarSineGenArgs,
    ) -> SirenResult<()> {
        if args.n_wav == 0 {
            return Ok(());
        }
        if args.n_f0 == 0 || args.ups == 0 {
            return Err(SirenError::invalid_use(format!(
                "vulkan: har_sinegen requires n_f0 > 0 and ups > 0 (got n_f0={}, ups={})",
                args.n_f0, args.ups
            )));
        }
        let seed_lo = args.seed as u32;
        let seed_hi = (args.seed >> 32) as u32;
        let flags = u32::from(args.use_ext_noise);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&args.n_f0.to_le_bytes());
        push[4..8].copy_from_slice(&args.n_wav.to_le_bytes());
        push[8..12].copy_from_slice(&args.ups.to_le_bytes());
        push[12..16].copy_from_slice(&seed_lo.to_le_bytes());
        push[16..20].copy_from_slice(&seed_hi.to_le_bytes());
        push[20..24].copy_from_slice(&flags.to_le_bytes());
        batch.dispatch_labeled(
            VkOpMeta {
                op: 59,
                op_name: "har_sinegen",
                m: args.n_wav,
                n: 9,
                k: args.n_f0,
                flags,
                ..VkOpMeta::default()
            },
            &self.har_sinegen,
            &[f0_buf, phase_buf, lin_w_buf, ext_noise_buf, src_buf],
            &push,
            args.n_wav.div_ceil(256),
            1,
            1,
        )
    }

    /// Records `vk_har_stft` (20-pt Hann-windowed reflect-padded STFT, row-major or TC4).
    pub fn record_har_stft(
        &self,
        batch: &mut VkBatch<'_>,
        src_buf: &VkBufferAlloc,
        out_row_buf: &VkBufferAlloc,
        out_tc4_f32_buf: &VkBufferAlloc,
        out_tc4_f16_buf: &VkBufferAlloc,
        args: HarStftArgs,
    ) -> SirenResult<()> {
        if args.n_har == 0 {
            return Ok(());
        }
        if args.n_wav == 0 {
            return Err(SirenError::invalid_use(
                "vulkan: har_stft requires n_wav > 0",
            ));
        }
        let use_f16 = args.to_tc4 && args.out_fp16;
        let (pipe, op, op_name) = if use_f16 {
            (&self.har_stft_f16, 61, "har_stft_f16")
        } else {
            (&self.har_stft_f32, 60, "har_stft_f32")
        };
        let flags = u32::from(args.to_tc4);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&args.n_wav.to_le_bytes());
        push[4..8].copy_from_slice(&args.n_har.to_le_bytes());
        push[8..12].copy_from_slice(&flags.to_le_bytes());
        push[12..16].copy_from_slice(&0u32.to_le_bytes());
        batch.dispatch_labeled(
            VkOpMeta {
                op,
                op_name,
                m: args.n_har,
                n: 22,
                k: 20,
                flags,
                ..VkOpMeta::default()
            },
            pipe,
            &[src_buf, out_row_buf, out_tc4_f32_buf, out_tc4_f16_buf],
            &push,
            args.n_har.div_ceil(256),
            1,
            1,
        )
    }

    /// Records `vk_istft_idft` (20-pt real IDFT + Hann window, row-major or TC4 input).
    pub fn record_istft_idft(
        &self,
        batch: &mut VkBatch<'_>,
        in_row_buf: &VkBufferAlloc,
        in_tc4_f32_buf: &VkBufferAlloc,
        in_tc4_f16_buf: &VkBufferAlloc,
        frames_buf: &VkBufferAlloc,
        args: IstftIdftArgs,
    ) -> SirenResult<()> {
        if args.n_frames == 0 {
            return Ok(());
        }
        let use_f16 = args.from_tc4 && args.in_fp16;
        let (pipe, op, op_name) = if use_f16 {
            (&self.istft_idft_f16, 63, "istft_idft_f16")
        } else {
            (&self.istft_idft_f32, 62, "istft_idft_f32")
        };
        let flags = u32::from(args.from_tc4) | (u32::from(args.logmag_sinphase) << 1);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&args.n_frames.to_le_bytes());
        push[4..8].copy_from_slice(&flags.to_le_bytes());
        push[8..12].copy_from_slice(&0u32.to_le_bytes());
        batch.dispatch_labeled(
            VkOpMeta {
                op,
                op_name,
                m: args.n_frames,
                n: 20,
                k: 22,
                flags,
                ..VkOpMeta::default()
            },
            pipe,
            &[in_row_buf, in_tc4_f32_buf, in_tc4_f16_buf, frames_buf],
            &push,
            args.n_frames.div_ceil(256),
            1,
            1,
        )
    }

    /// Records `vk_istft_ola` (gather Hann^2-normalized overlap-add, 1 thread/sample).
    pub fn record_istft_ola(
        &self,
        batch: &mut VkBatch<'_>,
        frames_buf: &VkBufferAlloc,
        pcm_buf: &VkBufferAlloc,
        args: IstftOlaArgs,
    ) -> SirenResult<()> {
        if args.out_len == 0 || args.n_frames <= 1 {
            return Ok(());
        }
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&args.n_frames.to_le_bytes());
        push[4..8].copy_from_slice(&args.out_len.to_le_bytes());
        batch.dispatch_labeled(
            VkOpMeta {
                op: 64,
                op_name: "istft_ola",
                m: args.out_len,
                n: 20,
                k: 5,
                ..VkOpMeta::default()
            },
            &self.istft_ola,
            &[frames_buf, pcm_buf],
            &push,
            args.out_len.div_ceil(256),
            1,
            1,
        )
    }
}

fn elem_tc4_op_name(op: ElemTc4Op) -> &'static str {
    match op {
        ElemTc4Op::AddScale => "elem_tc4_add_scale",
        ElemTc4Op::LeakyRelu => "elem_tc4_leaky_relu",
        ElemTc4Op::Interleave2x => "elem_tc4_interleave_2x",
        ElemTc4Op::ReflectPad1d => "elem_tc4_reflect_pad",
        ElemTc4Op::ConcatChTc4 => "elem_tc4_concat_ch",
        ElemTc4Op::TcToTc4 => "elem_tc4_from_tc",
        ElemTc4Op::Tc4ToTc => "elem_tc4_to_tc",
        ElemTc4Op::Axpy => "elem_tc4_axpy",
        ElemTc4Op::DwConvT1dK3S2 => "elem_tc4_dw_convt1d",
    }
}

fn elem_op_name(op: ElemOp) -> &'static str {
    match op {
        ElemOp::AddScale => "elem_add_scale",
        ElemOp::LeakyRelu => "elem_leaky_relu",
        ElemOp::Transpose2d => "elem_transpose_2d",
        ElemOp::Interleave2x => "elem_interleave_2x",
        ElemOp::ReflectPad1d => "elem_reflect_pad",
        ElemOp::ConcatCh => "elem_concat_ch",
        ElemOp::Axpy => "elem_axpy",
        ElemOp::CopyTcToCtSlice => "elem_copy_tc_to_ct",
        ElemOp::CopyCtSliceToTc => "elem_copy_ct_to_tc",
    }
}
