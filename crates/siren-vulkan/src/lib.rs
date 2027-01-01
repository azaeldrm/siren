// SPDX-License-Identifier: MIT

//! Vulkan GPU loader, memory management, pipeline cache, and compute shaders.

pub mod bench;
pub mod buffer;
pub mod cache;
pub mod check;
pub mod command;
pub mod context;
pub mod ffi;
pub mod loader;
pub mod ops;
pub mod shaders;
pub mod winograd;

pub use bench::{GpuBenchConfig, GpuBenchReport, GpuBenchRow, run_gpu_bench};
pub use buffer::{MAX_GPU_BUFFER_BYTES, VkBufferAlloc, VkBufferViewHandle};
pub use cache::{
    CACHE_FILE_NAME, CACHE_HEADER_LEN, CACHE_MAGIC, CACHE_VERSION, CacheIdentity, CacheLoadOutcome,
    MAX_CACHE_FILE_BYTES, compute_shader_hash, decode_and_verify_cache_blob, encode_cache_blob,
    load_cache_file, save_cache_file,
};
pub use check::{
    GpuCheckConfig, GpuCheckReport, GpuKernelCheckResult, run_gpu_check,
    run_gpu_check_with_observer,
};
pub use command::{VkBatch, VkDescriptorBinding, VkOpMeta};
pub use context::{
    VkBindingKind, VkConfig, VkContext, VkDeviceInfo, VkDeviceRequirements, VkPipeline,
    VkPipelineSpec, VkProfileSnapshot, VkQueuePriorityMode, validate_buffer_view_request,
};
pub use ffi::{
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT,
    VK_PHYSICAL_DEVICE_TYPE_CPU, VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, VK_PHYSICAL_DEVICE_TYPE_OTHER,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU, vk_make_api_version,
};
pub use loader::{VulkanLibrary, library_open_count, open_library, open_library_named, probe_gpu};
pub use ops::{
    AdaLnConcatArgs, Adain1dArgs, AdainMode, AdainStatsTc4Args, AdainTc4Args, BiLstmWhhRef,
    Conv1dGemmArgs, ConvT1dGemmArgs, DIRECT_FLAG_ADD_Y, DIRECT_FLAG_BIAS, DIRECT_FLAG_GELU_TANH,
    DirectConv1dArgs, DirectConvT1dArgs, DirectGemmArgs, DirectWeightRef, Elem1dArgs, ElemTc4Args,
    F16WeightRef, F32ParamRef, GEMM_FLAG_ADD_Y, GEMM_FLAG_BIAS, GEMM_FLAG_GELU_TANH, GemmArgs,
    GemmV3Args, HarSineGenArgs, HarStftArgs, IstftIdftArgs, IstftOlaArgs, LN_FLAG_ADD_RES,
    LN_FLAG_BIAS, LN_FLAG_LEAKY_RELU, LN_FLAG_WEIGHT, LayerNormArgs, MAX_SCRATCH_CHUNK_BYTES,
    MAX_SLAB_BYTES, TexelConvT1dArgs, U128WeightRef, VkComputePipelines, WeightSlab,
    WeightSlabBuilder, WinoConv1dArgs, WinoConv1dFusedArgs, WinoWeightRef, align_up_8,
    pack_f16_pair,
};
pub use shaders::{
    ALL_SHADER_SPVS, ElemOp, ElemTc4Op, SPV_ADA_LN_CONCAT, SPV_ADAIN_1D, SPV_ADAIN_STATS_TC4,
    SPV_ADAIN_TC4, SPV_BIDIR_ATTN, SPV_BILSTM_GPU, SPV_CONV1D_DIRECT_SSBO, SPV_CONV1D_DIRECT_TEXEL,
    SPV_CONVT1D_DIRECT_SSBO, SPV_CONVT1D_DIRECT_TEXEL, SPV_CONVT1D_MARGIN_UTEXEL,
    SPV_DW_CONVT1D_K3_S2, SPV_ELEM_1D, SPV_ELEM_TC4, SPV_GEMM_F16, SPV_GEMM_F16_V2_SSBO,
    SPV_GEMM_F16_V2_TEXEL, SPV_GEMM_F16_V3_MARGIN, SPV_GEMM_F32, SPV_HAR_SINEGEN, SPV_HAR_STFT,
    SPV_IM2COL_1D, SPV_ISTFT_IDFT, SPV_ISTFT_OLA, SPV_LAYERNORM, SPV_OLA_CONVT1D,
    SPV_WINO_BATCHED_GEMM, SPV_WINO_F44_IN, SPV_WINO_F44_OUT, SPV_WINO_F63_IN, SPV_WINO_F63_OUT,
};
pub use winograd::{
    WinogradMats, pack_bilstm_whh_f16_words, pack_bilstm_wih_rows, pack_winograd_u_f16_words,
    winograd_f44_mats, winograd_f63_mats,
};
