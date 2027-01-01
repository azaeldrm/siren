// SPDX-License-Identifier: MIT

//! Embedded SPIR-V compute shader blobs and operation selectors.

/// Compiled SPIR-V bytecode for `shaders/vk_elem_1d.comp` (Vulkan 1.1).
pub const SPV_ELEM_1D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_elem_1d.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_gemm_f32.comp` (Vulkan 1.1).
pub const SPV_GEMM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_gemm_f32.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_gemm_f16.comp` (Vulkan 1.2).
pub const SPV_GEMM_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_gemm_f16.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_im2col_1d.comp` (Vulkan 1.1).
pub const SPV_IM2COL_1D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_im2col_1d.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_ola_convt1d.comp` (Vulkan 1.1).
pub const SPV_OLA_CONVT1D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_ola_convt1d.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_dw_convt1d_k3_s2.comp` (Vulkan 1.1).
pub const SPV_DW_CONVT1D_K3_S2: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_dw_convt1d_k3_s2.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_bidir_attn.comp` (Vulkan 1.1).
pub const SPV_BIDIR_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_bidir_attn.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_layernorm.comp` (Vulkan 1.1).
pub const SPV_LAYERNORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_layernorm.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_adain_1d.comp` (Vulkan 1.1).
pub const SPV_ADAIN_1D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_adain_1d.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_ada_ln_concat.comp` (Vulkan 1.1).
pub const SPV_ADA_LN_CONCAT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_ada_ln_concat.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_conv1d_direct_ssbo.comp` (Vulkan 1.2).
pub const SPV_CONV1D_DIRECT_SSBO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_conv1d_direct_ssbo.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_conv1d_direct_texel.comp` (Vulkan 1.2).
pub const SPV_CONV1D_DIRECT_TEXEL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_conv1d_direct_texel.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_gemm_f16_v2_ssbo.comp` (Vulkan 1.2).
pub const SPV_GEMM_F16_V2_SSBO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_gemm_f16_v2_ssbo.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_gemm_f16_v2_texel.comp` (Vulkan 1.2).
pub const SPV_GEMM_F16_V2_TEXEL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_gemm_f16_v2_texel.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_convt1d_direct_ssbo.comp` (Vulkan 1.2).
pub const SPV_CONVT1D_DIRECT_SSBO: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_convt1d_direct_ssbo.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_adain_tc4.comp` (Vulkan 1.2).
pub const SPV_ADAIN_TC4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_adain_tc4.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_adain_stats_tc4.comp` (Vulkan 1.2).
pub const SPV_ADAIN_STATS_TC4: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_adain_stats_tc4.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_elem_tc4.comp` (Vulkan 1.2).
pub const SPV_ELEM_TC4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_elem_tc4.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_wino_f44_in.comp` (Vulkan 1.2).
pub const SPV_WINO_F44_IN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_wino_f44_in.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_wino_f44_out.comp` (Vulkan 1.2).
pub const SPV_WINO_F44_OUT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_wino_f44_out.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_wino_f63_in.comp` (Vulkan 1.2).
pub const SPV_WINO_F63_IN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_wino_f63_in.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_wino_f63_out.comp` (Vulkan 1.2).
pub const SPV_WINO_F63_OUT: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_wino_f63_out.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_wino_batched_gemm.comp` (Vulkan 1.2).
pub const SPV_WINO_BATCHED_GEMM: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_wino_batched_gemm.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_convt1d_direct_texel.comp` (Vulkan 1.2).
pub const SPV_CONVT1D_DIRECT_TEXEL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_convt1d_direct_texel.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_convt1d_margin_utexel.comp` (Vulkan 1.2).
pub const SPV_CONVT1D_MARGIN_UTEXEL: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_convt1d_margin_utexel.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_gemm_f16_v3_margin.comp` (Vulkan 1.2).
pub const SPV_GEMM_F16_V3_MARGIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/vk_gemm_f16_v3_margin.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_bilstm_gpu.comp` (Vulkan 1.2).
pub const SPV_BILSTM_GPU: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_bilstm_gpu.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_har_sinegen.comp` (Vulkan 1.1).
pub const SPV_HAR_SINEGEN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_har_sinegen.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_har_stft.comp` (Vulkan 1.1).
pub const SPV_HAR_STFT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_har_stft.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_istft_idft.comp` (Vulkan 1.1).
pub const SPV_ISTFT_IDFT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_istft_idft.spv"));
/// Compiled SPIR-V bytecode for `shaders/vk_istft_ola.comp` (Vulkan 1.1).
pub const SPV_ISTFT_OLA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/vk_istft_ola.spv"));

/// All compiled SPIR-V shader blobs hashed for pipeline cache invalidation.
pub const ALL_SHADER_SPVS: &[&[u8]] = &[
    SPV_ELEM_1D,
    SPV_GEMM_F32,
    SPV_GEMM_F16,
    SPV_IM2COL_1D,
    SPV_OLA_CONVT1D,
    SPV_DW_CONVT1D_K3_S2,
    SPV_BIDIR_ATTN,
    SPV_LAYERNORM,
    SPV_ADAIN_1D,
    SPV_ADA_LN_CONCAT,
    SPV_CONV1D_DIRECT_SSBO,
    SPV_CONV1D_DIRECT_TEXEL,
    SPV_GEMM_F16_V2_SSBO,
    SPV_GEMM_F16_V2_TEXEL,
    SPV_CONVT1D_DIRECT_SSBO,
    SPV_ADAIN_TC4,
    SPV_ADAIN_STATS_TC4,
    SPV_ELEM_TC4,
    SPV_WINO_F44_IN,
    SPV_WINO_F44_OUT,
    SPV_WINO_F63_IN,
    SPV_WINO_F63_OUT,
    SPV_WINO_BATCHED_GEMM,
    SPV_CONVT1D_DIRECT_TEXEL,
    SPV_CONVT1D_MARGIN_UTEXEL,
    SPV_GEMM_F16_V3_MARGIN,
    SPV_BILSTM_GPU,
    SPV_HAR_SINEGEN,
    SPV_HAR_STFT,
    SPV_ISTFT_IDFT,
    SPV_ISTFT_OLA,
];

/// Operation selector for `shaders/vk_elem_1d.comp`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemOp {
    AddScale = 0,
    LeakyRelu = 1,
    Transpose2d = 2,
    Interleave2x = 3,
    ReflectPad1d = 4,
    ConcatCh = 5,
    Axpy = 6,
    CopyTcToCtSlice = 7,
    CopyCtSliceToTc = 8,
}

/// Operation selector for `shaders/vk_elem_tc4.comp`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElemTc4Op {
    AddScale = 0,
    LeakyRelu = 1,
    Interleave2x = 2,
    ReflectPad1d = 3,
    ConcatChTc4 = 4,
    TcToTc4 = 5,
    Tc4ToTc = 6,
    Axpy = 7,
    DwConvT1dK3S2 = 8,
}
