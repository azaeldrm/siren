// SPDX-License-Identifier: MIT
// Adapted from Roar (MIT)

//! Shared `#[repr(C)]` wire contract matching `dsp/siren_wire.h` byte-for-byte.
//!
//! Every struct uses explicit 8-byte alignment for `u64` fields and zero implicit padding,
//! so layouts are byte-for-byte identical on ILP32 Hexagon and LP64 x86_64/aarch64 hosts.

use std::mem::{offset_of, size_of};

pub const SIREN_DSP_MAGIC: u32 = 0x5349_524E; // "SIRN"
pub const SIREN_DSP_WIRE_VER: u32 = 2;
pub const SIREN_DSP_MAX_SLABS: usize = 16;

// FastRPC method IDs (packed in sc = (method<<24)|(n_in<<16)|(n_out<<8))
pub const SIREN_DSP_METHOD_OPEN: u32 = 0;
pub const SIREN_DSP_METHOD_CLOSE: u32 = 1;
pub const SIREN_DSP_METHOD_PROBE: u32 = 2;
pub const SIREN_DSP_METHOD_INIT: u32 = 3;
pub const SIREN_DSP_METHOD_SHUTDOWN: u32 = 4;
pub const SIREN_DSP_METHOD_L2_DRAIN: u32 = 5;
pub const SIREN_DSP_METHOD_MMAP: u32 = 6;
pub const SIREN_DSP_METHOD_NOP: u32 = 7;
pub const SIREN_DSP_METHOD_BENCH_MEM: u32 = 8;
pub const SIREN_DSP_METHOD_SELFTEST: u32 = 9;
pub const SIREN_DSP_METHOD_EXEC_BATCH: u32 = 10;

pub const SIREN_MAX_BATCH_OPS: usize = 512;

// Init flags
pub const SIREN_INIT_HMX_ENABLE: u32 = 1 << 0;
pub const SIREN_INIT_HMX_DISABLE_ATTN: u32 = 1 << 1;

// DSP-side HAP_mmap2 / HAP_munmap2 ops (Method 6)
pub const SIREN_MMAP_OP_MAP: u32 = 0;
pub const SIREN_MMAP_OP_UNMAP: u32 = 1;

// Memory benchmark buffer sources (Method 8)
pub const SIREN_BENCH_SRC_VA: u32 = 0;
pub const SIREN_BENCH_SRC_INLINE_BUF: u32 = 1;
pub const SIREN_BENCH_SRC_DSP_HEAP: u32 = 2;
pub const SIREN_BENCH_SRC_VTCM: u32 = 3;

// Memory benchmark access modes (Method 8)
pub const SIREN_BENCH_ACCESS_HVX_READ: u32 = 0;
pub const SIREN_BENCH_ACCESS_HVX_WRITE: u32 = 1;
pub const SIREN_BENCH_ACCESS_HVX_READ_L2F: u32 = 2;
pub const SIREN_BENCH_ACCESS_SCALAR_READ: u32 = 3;
pub const SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS: u32 = 4;
pub const SIREN_BENCH_ACCESS_UDMA_D2V_CACHE: u32 = 5;
pub const SIREN_BENCH_ACCESS_UDMA_V2D_CACHE: u32 = 6;
pub const SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS: u32 = 7;

// Kernel selftest / micro-benchmark opcodes (Method 9)
pub const SIREN_OP_UDMA_COPY: u32 = 1;
pub const SIREN_OP_HMX_GEMM_F16: u32 = 2;
pub const SIREN_OP_HMX_CONV1D_F16: u32 = 3;
pub const SIREN_OP_HMX_CONVT1D_UPS: u32 = 4;
pub const SIREN_OP_HMX_BIDIR_ATTN: u32 = 5;
pub const SIREN_OP_HVX_LAYERNORM: u32 = 6;
pub const SIREN_OP_HVX_ADA_LAYERNORM: u32 = 7;
pub const SIREN_OP_HVX_ADAIN_1D: u32 = 8;
pub const SIREN_OP_HVX_SNAKE_1D: u32 = 9;
pub const SIREN_OP_HVX_LEAKY_RELU: u32 = 10;
pub const SIREN_OP_HVX_GELU_TANH: u32 = 11;
pub const SIREN_OP_HVX_REFLECT_PAD_1D: u32 = 12;
pub const SIREN_OP_HVX_INTERLEAVE_2X: u32 = 13;
pub const SIREN_OP_HVX_DW_CONVT1D_K3: u32 = 14;
pub const SIREN_OP_HVX_SIN: u32 = 15;
pub const SIREN_OP_HVX_ADAIN_SNAKE_1D: u32 = 16;
pub const SIREN_OP_HVX_ADAIN_LEAKY_1D: u32 = 17;
pub const SIREN_OP_HVX_ADD_SCALE: u32 = 18;
pub const SIREN_OP_HVX_CONCAT_CH: u32 = 19;
pub const SIREN_OP_HVX_BILSTM: u32 = 20;

/// Returns a stable static label for a DSP kernel opcode (used for op-level profiling).
pub const fn dsp_op_name(op: u32) -> &'static str {
    match op {
        SIREN_OP_UDMA_COPY => "udma_copy",
        SIREN_OP_HMX_GEMM_F16 => "hmx_gemm_f16",
        SIREN_OP_HMX_CONV1D_F16 => "hmx_conv1d_f16",
        SIREN_OP_HMX_CONVT1D_UPS => "hmx_convt1d_ups",
        SIREN_OP_HMX_BIDIR_ATTN => "hmx_bidir_attn",
        SIREN_OP_HVX_LAYERNORM => "hvx_layernorm",
        SIREN_OP_HVX_ADA_LAYERNORM => "hvx_ada_layernorm",
        SIREN_OP_HVX_ADAIN_1D => "hvx_adain_1d",
        SIREN_OP_HVX_SNAKE_1D => "hvx_snake_1d",
        SIREN_OP_HVX_LEAKY_RELU => "hvx_leaky_relu",
        SIREN_OP_HVX_GELU_TANH => "hvx_gelu_tanh",
        SIREN_OP_HVX_REFLECT_PAD_1D => "hvx_reflect_pad_1d",
        SIREN_OP_HVX_INTERLEAVE_2X => "hvx_interleave_2x",
        SIREN_OP_HVX_DW_CONVT1D_K3 => "hvx_dw_convt1d_k3",
        SIREN_OP_HVX_SIN => "hvx_sin",
        SIREN_OP_HVX_ADAIN_SNAKE_1D => "hvx_adain_snake_1d",
        SIREN_OP_HVX_ADAIN_LEAKY_1D => "hvx_adain_leaky_1d",
        SIREN_OP_HVX_ADD_SCALE => "hvx_add_scale",
        SIREN_OP_HVX_CONCAT_CH => "hvx_concat_ch",
        SIREN_OP_HVX_BILSTM => "hvx_bilstm",
        _ => "unknown",
    }
}

// Kernel status codes (<0 = error)
pub const SIREN_ERR_NONFINITE: i32 = -7;

// Kernel selftest / execution flags
pub const SIREN_KFLAG_FORCE_HVX: u32 = 1 << 0;
pub const SIREN_KFLAG_FORCE_NO_UDMA: u32 = 1 << 1;
pub const SIREN_KFLAG_ACT_F16: u32 = 1 << 2;
pub const SIREN_KFLAG_ADD_RESIDUAL: u32 = 1 << 3;
pub const SIREN_KFLAG_LEAKY_RELU: u32 = 1 << 4;
pub const SIREN_KFLAG_COMPUTE_STATS: u32 = 1 << 5;
pub const SIREN_KFLAG_FUSE_ADAIN_SNAKE: u32 = 1 << 6;
pub const SIREN_KFLAG_USE_PRECOMP_STATS: u32 = 1 << 7;
pub const SIREN_KFLAG_BROADCAST_B: u32 = 1 << 8;
pub const SIREN_KFLAG_DCACHE_CLEAN: u32 = 1 << 9;
pub const SIREN_KFLAG_TEST_NO_AUTO_DCACHE: u32 = 1 << 11;
pub const SIREN_KFLAG_NO_FAST_KERNELS: u32 = 1 << 12;
pub const SIREN_KFLAG_TEST_HF_UNPACK: u32 = 1 << 13;
pub const SIREN_KFLAG_TEST_INJECT_INF: u32 = 1 << 14;
pub const SIREN_KFLAG_TEST_INJECT_NAN: u32 = 1 << 15;
pub const SIREN_KFLAG_NO_B2_CONV: u32 = 1 << 16;
pub const SIREN_KFLAG_NO_C3: u32 = 1 << 17;

// Method 5: D-cache control ops
pub const SIREN_DCACHE_CTL_FLUSH_RANGE: u32 = 0;
pub const SIREN_DCACHE_CTL_REGISTER_RO: u32 = 1;
pub const SIREN_DCACHE_CTL_UNREGISTER_RO: u32 = 2;
pub const SIREN_DCACHE_CTL_CLEAR_ALL_RO: u32 = 3;

/// Method 5: D-cache control input (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDcacheCtlIn {
    pub op: u32,
    pub flags: u32,
    pub va: u64,
    pub size: u64,
}

/// Method 5: D-cache control output (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDcacheCtlOut {
    pub status: i32,
    pub elapsed_us: u32,
    pub flushed_kib: u32,
    pub reserved: u32,
}

/// Method 2: Probe output (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspProbeOut {
    pub magic: u32,
    pub wire_ver: u32,
    pub dsp_arch: u32,
    pub vtcm_total_bytes: u32,
    pub vtcm_avail_bytes: u32,
    pub hvx_units: u32,
    pub max_hthreads: u32,
    pub hmx_compiled: u32,
}

/// Method 3: Init input (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspInitIn {
    pub req_threads: u32,
    pub req_vtcm_bytes: u32,
    pub udma_mode: u32,
    pub hmx_flags: u32,
    pub reserved: [u32; 4],
}

/// Method 3: Init output (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspInitOut {
    pub status: i32,
    pub vtcm_bytes: u32,
    pub n_threads: u32,
    pub pwr_mask: u32,
    pub udma_ok: u32,
    pub udma_rc: i32,
    pub hmx_ok: u32,
    pub hmx_step: u32,
    pub hmx_rc: i32,
    pub reserved: [u32; 3],
}

/// Method 6: DSP-side `HAP_mmap2` / `HAP_munmap2` input (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspMmapIn {
    pub op: u32,
    pub fd: i32,
    pub flags: u32,
    pub reserved: u32,
    pub va: u64,
    pub size: u64,
}

/// Method 6: DSP-side `HAP_mmap2` / `HAP_munmap2` output (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspMmapOut {
    pub status: i32,
    pub reserved: u32,
    pub va: u64,
}

/// Method 7: Empty RPC round-trip latency test output (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenDspNopOut {
    pub qtimer_ticks: u64,
    pub status: u32,
    pub reserved: u32,
}

/// Method 8: Memory bandwidth micro-benchmark input (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenBenchMemIn {
    pub buf_source: u32,
    pub access_mode: u32,
    pub n_bytes: u32,
    pub iters: u32,
    pub buf_va: u64,
    pub warmup_iters: u32,
    pub reserved: u32,
}

/// Method 8: Memory bandwidth micro-benchmark output (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenBenchMemOut {
    pub status: i32,
    pub elapsed_us: u32,
    pub total_bytes: u64,
    pub checksum: u64,
}

/// Method 9: Kernel selftest / micro-benchmark dispatcher input (128 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SirenKernelIn {
    pub op: u32,
    pub flags: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub kernel: u32,
    pub stride: u32,
    pub pad: u32,
    pub dilation: u32,
    pub groups: u32,
    pub head_dim: u32,
    pub iters: u32,
    pub fparam0: f32,
    pub fparam1: f32,
    pub a_va: u64,
    pub b_va: u64,
    pub c_va: u64,
    pub d_va: u64,
    pub e_va: u64,
    pub f_va: u64,
    pub out_va: u64,
    pub aux_va: u64,
    pub reserved: u64,
}

/// Fused AdaIN + Snake1d descriptor passed via `SirenKernelIn.aux_va` when
/// `SIREN_OP_HMX_CONV1D_F16` has `SIREN_KFLAG_FUSE_ADAIN_SNAKE` set (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SirenAdainSnakeDesc {
    pub gamma_va: u64,
    pub beta_va: u64,
    pub alpha_va: u64,
    pub in_stats_va: u64,
    pub eps: f32,
    pub reserved: [u32; 7],
}

/// Method 9: Kernel selftest / micro-benchmark dispatcher output (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenKernelOut {
    pub status: i32,
    pub elapsed_us: u32,
    pub used_hmx: u32,
    pub used_udma: u32,
    pub out_t: u32,
    pub reserved: [u32; 3],
}

/// BiLSTM descriptor passed via `SirenKernelIn.b_va` for `SIREN_OP_HVX_BILSTM` (128 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenBiLstmDesc {
    pub w_ih_fwd_tiles_va: u64,
    pub sw_ih_fwd_va: u64,
    pub bias_fwd_va: u64,
    pub w_ih_bwd_tiles_va: u64,
    pub sw_ih_bwd_va: u64,
    pub bias_bwd_va: u64,
    pub w_hh_fwd_f16_va: u64,
    pub sw_hh_fwd_va: u64,
    pub w_hh_bwd_f16_va: u64,
    pub sw_hh_bwd_va: u64,
    pub gates_scratch_va: u64,
    pub reserved: [u64; 5],
}

/// Method 10: Batch executor output (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SirenBatchOut {
    pub status: i32,
    pub ops_run: u32,
    pub failed_op: u32,
    pub elapsed_us: u32,
    pub dcache_start_us: u32,
    pub dcache_end_us: u32,
    pub dcache_start_kib: u32,
    pub dcache_end_kib: u32,
}

const _: () = {
    assert!(size_of::<SirenDspProbeOut>() == 32);
    assert!(offset_of!(SirenDspProbeOut, magic) == 0);
    assert!(offset_of!(SirenDspProbeOut, wire_ver) == 4);
    assert!(offset_of!(SirenDspProbeOut, dsp_arch) == 8);
    assert!(offset_of!(SirenDspProbeOut, vtcm_total_bytes) == 12);
    assert!(offset_of!(SirenDspProbeOut, vtcm_avail_bytes) == 16);
    assert!(offset_of!(SirenDspProbeOut, hvx_units) == 20);
    assert!(offset_of!(SirenDspProbeOut, max_hthreads) == 24);
    assert!(offset_of!(SirenDspProbeOut, hmx_compiled) == 28);

    assert!(size_of::<SirenDspInitIn>() == 32);
    assert!(offset_of!(SirenDspInitIn, req_threads) == 0);
    assert!(offset_of!(SirenDspInitIn, req_vtcm_bytes) == 4);
    assert!(offset_of!(SirenDspInitIn, udma_mode) == 8);
    assert!(offset_of!(SirenDspInitIn, hmx_flags) == 12);
    assert!(offset_of!(SirenDspInitIn, reserved) == 16);

    assert!(size_of::<SirenDspInitOut>() == 48);
    assert!(offset_of!(SirenDspInitOut, status) == 0);
    assert!(offset_of!(SirenDspInitOut, vtcm_bytes) == 4);
    assert!(offset_of!(SirenDspInitOut, n_threads) == 8);
    assert!(offset_of!(SirenDspInitOut, pwr_mask) == 12);
    assert!(offset_of!(SirenDspInitOut, udma_ok) == 16);
    assert!(offset_of!(SirenDspInitOut, udma_rc) == 20);
    assert!(offset_of!(SirenDspInitOut, hmx_ok) == 24);
    assert!(offset_of!(SirenDspInitOut, hmx_step) == 28);
    assert!(offset_of!(SirenDspInitOut, hmx_rc) == 32);
    assert!(offset_of!(SirenDspInitOut, reserved) == 36);

    assert!(size_of::<SirenDspMmapIn>() == 32);
    assert!(offset_of!(SirenDspMmapIn, op) == 0);
    assert!(offset_of!(SirenDspMmapIn, fd) == 4);
    assert!(offset_of!(SirenDspMmapIn, flags) == 8);
    assert!(offset_of!(SirenDspMmapIn, reserved) == 12);
    assert!(offset_of!(SirenDspMmapIn, va) == 16);
    assert!(offset_of!(SirenDspMmapIn, size) == 24);

    assert!(size_of::<SirenDspMmapOut>() == 16);
    assert!(offset_of!(SirenDspMmapOut, status) == 0);
    assert!(offset_of!(SirenDspMmapOut, reserved) == 4);
    assert!(offset_of!(SirenDspMmapOut, va) == 8);

    assert!(size_of::<SirenDspNopOut>() == 16);
    assert!(offset_of!(SirenDspNopOut, qtimer_ticks) == 0);
    assert!(offset_of!(SirenDspNopOut, status) == 8);
    assert!(offset_of!(SirenDspNopOut, reserved) == 12);

    assert!(size_of::<SirenBenchMemIn>() == 32);
    assert!(offset_of!(SirenBenchMemIn, buf_source) == 0);
    assert!(offset_of!(SirenBenchMemIn, access_mode) == 4);
    assert!(offset_of!(SirenBenchMemIn, n_bytes) == 8);
    assert!(offset_of!(SirenBenchMemIn, iters) == 12);
    assert!(offset_of!(SirenBenchMemIn, buf_va) == 16);
    assert!(offset_of!(SirenBenchMemIn, warmup_iters) == 24);
    assert!(offset_of!(SirenBenchMemIn, reserved) == 28);

    assert!(size_of::<SirenBenchMemOut>() == 24);
    assert!(offset_of!(SirenBenchMemOut, status) == 0);
    assert!(offset_of!(SirenBenchMemOut, elapsed_us) == 4);
    assert!(offset_of!(SirenBenchMemOut, total_bytes) == 8);
    assert!(offset_of!(SirenBenchMemOut, checksum) == 16);

    assert!(size_of::<SirenKernelIn>() == 128);
    assert!(offset_of!(SirenKernelIn, op) == 0);
    assert!(offset_of!(SirenKernelIn, flags) == 4);
    assert!(offset_of!(SirenKernelIn, m) == 8);
    assert!(offset_of!(SirenKernelIn, n) == 12);
    assert!(offset_of!(SirenKernelIn, k) == 16);
    assert!(offset_of!(SirenKernelIn, kernel) == 20);
    assert!(offset_of!(SirenKernelIn, stride) == 24);
    assert!(offset_of!(SirenKernelIn, pad) == 28);
    assert!(offset_of!(SirenKernelIn, dilation) == 32);
    assert!(offset_of!(SirenKernelIn, groups) == 36);
    assert!(offset_of!(SirenKernelIn, head_dim) == 40);
    assert!(offset_of!(SirenKernelIn, iters) == 44);
    assert!(offset_of!(SirenKernelIn, fparam0) == 48);
    assert!(offset_of!(SirenKernelIn, fparam1) == 52);
    assert!(offset_of!(SirenKernelIn, a_va) == 56);
    assert!(offset_of!(SirenKernelIn, b_va) == 64);
    assert!(offset_of!(SirenKernelIn, c_va) == 72);
    assert!(offset_of!(SirenKernelIn, d_va) == 80);
    assert!(offset_of!(SirenKernelIn, e_va) == 88);
    assert!(offset_of!(SirenKernelIn, f_va) == 96);
    assert!(offset_of!(SirenKernelIn, out_va) == 104);
    assert!(offset_of!(SirenKernelIn, aux_va) == 112);
    assert!(offset_of!(SirenKernelIn, reserved) == 120);

    assert!(size_of::<SirenAdainSnakeDesc>() == 64);
    assert!(offset_of!(SirenAdainSnakeDesc, gamma_va) == 0);
    assert!(offset_of!(SirenAdainSnakeDesc, beta_va) == 8);
    assert!(offset_of!(SirenAdainSnakeDesc, alpha_va) == 16);
    assert!(offset_of!(SirenAdainSnakeDesc, in_stats_va) == 24);
    assert!(offset_of!(SirenAdainSnakeDesc, eps) == 32);
    assert!(offset_of!(SirenAdainSnakeDesc, reserved) == 36);

    assert!(size_of::<SirenKernelOut>() == 32);
    assert!(offset_of!(SirenKernelOut, status) == 0);
    assert!(offset_of!(SirenKernelOut, elapsed_us) == 4);
    assert!(offset_of!(SirenKernelOut, used_hmx) == 8);
    assert!(offset_of!(SirenKernelOut, used_udma) == 12);
    assert!(offset_of!(SirenKernelOut, out_t) == 16);
    assert!(offset_of!(SirenKernelOut, reserved) == 20);

    assert!(size_of::<SirenBiLstmDesc>() == 128);
    assert!(offset_of!(SirenBiLstmDesc, w_ih_fwd_tiles_va) == 0);
    assert!(offset_of!(SirenBiLstmDesc, sw_ih_fwd_va) == 8);
    assert!(offset_of!(SirenBiLstmDesc, bias_fwd_va) == 16);
    assert!(offset_of!(SirenBiLstmDesc, w_ih_bwd_tiles_va) == 24);
    assert!(offset_of!(SirenBiLstmDesc, sw_ih_bwd_va) == 32);
    assert!(offset_of!(SirenBiLstmDesc, bias_bwd_va) == 40);
    assert!(offset_of!(SirenBiLstmDesc, w_hh_fwd_f16_va) == 48);
    assert!(offset_of!(SirenBiLstmDesc, sw_hh_fwd_va) == 56);
    assert!(offset_of!(SirenBiLstmDesc, w_hh_bwd_f16_va) == 64);
    assert!(offset_of!(SirenBiLstmDesc, sw_hh_bwd_va) == 72);
    assert!(offset_of!(SirenBiLstmDesc, gates_scratch_va) == 80);
    assert!(offset_of!(SirenBiLstmDesc, reserved) == 88);

    assert!(size_of::<SirenDcacheCtlIn>() == 24);
    assert!(offset_of!(SirenDcacheCtlIn, op) == 0);
    assert!(offset_of!(SirenDcacheCtlIn, flags) == 4);
    assert!(offset_of!(SirenDcacheCtlIn, va) == 8);
    assert!(offset_of!(SirenDcacheCtlIn, size) == 16);

    assert!(size_of::<SirenDcacheCtlOut>() == 16);
    assert!(offset_of!(SirenDcacheCtlOut, status) == 0);
    assert!(offset_of!(SirenDcacheCtlOut, elapsed_us) == 4);
    assert!(offset_of!(SirenDcacheCtlOut, flushed_kib) == 8);
    assert!(offset_of!(SirenDcacheCtlOut, reserved) == 12);

    assert!(size_of::<SirenBatchOut>() == 32);
    assert!(offset_of!(SirenBatchOut, status) == 0);
    assert!(offset_of!(SirenBatchOut, ops_run) == 4);
    assert!(offset_of!(SirenBatchOut, failed_op) == 8);
    assert!(offset_of!(SirenBatchOut, elapsed_us) == 12);
    assert!(offset_of!(SirenBatchOut, dcache_start_us) == 16);
    assert!(offset_of!(SirenBatchOut, dcache_end_us) == 20);
    assert!(offset_of!(SirenBatchOut, dcache_start_kib) == 24);
    assert!(offset_of!(SirenBatchOut, dcache_end_kib) == 28);
};

/// Reinterpret a `Copy` `#[repr(C)]` wire struct reference as raw bytes.
#[inline]
pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    // SAFETY: Caller passes a valid reference to a plain-old-data `#[repr(C)]` wire struct
    // with no uninitialized padding; `size_of::<T>()` bytes are valid for reading.
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Reinterpret a mutable `Copy` `#[repr(C)]` wire struct reference as mutable raw bytes.
#[inline]
pub fn as_bytes_mut<T: Copy>(v: &mut T) -> &mut [u8] {
    // SAFETY: Caller passes a unique mutable reference to a `Copy` wire struct; writing any
    // valid bit pattern for its integer/float fields is sound for `size_of::<T>()` bytes.
    unsafe { std::slice::from_raw_parts_mut((v as *mut T).cast::<u8>(), size_of::<T>()) }
}

/// Reinterpret an `f32` slice as its little-endian raw byte representation.
#[inline]
pub fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding or invalid byte patterns for reading; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// Reinterpret a `u16` (IEEE FP16) slice as its raw byte representation.
#[inline]
pub fn f16_slice_as_bytes(s: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding or invalid byte patterns for reading; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// Copy raw bytes into an `f32` destination slice without requiring source alignment.
#[inline]
pub fn copy_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    let nbytes = std::mem::size_of_val(dst);
    assert!(src.len() >= nbytes, "source slice too short for f32 copy");
    // SAFETY: `src` has at least `nbytes` readable bytes, `dst` has exactly `nbytes` writable
    // bytes, and shared/mutable references cannot alias.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), nbytes);
    }
}

/// Copy raw bytes into a `u16` (IEEE FP16) destination slice without requiring source alignment.
#[inline]
pub fn copy_bytes_to_f16(src: &[u8], dst: &mut [u16]) {
    let nbytes = std::mem::size_of_val(dst);
    assert!(src.len() >= nbytes, "source slice too short for f16 copy");
    // SAFETY: `src` has at least `nbytes` readable bytes, `dst` has exactly `nbytes` writable
    // bytes, and shared/mutable references cannot alias.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), nbytes);
    }
}
