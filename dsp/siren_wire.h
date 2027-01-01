/* SPDX-License-Identifier: MIT
 * Shared host <-> Hexagon DSP wire contract for siren.
 * Every struct uses explicit 8-byte alignment for u64 fields and zero implicit padding,
 * so layouts are byte-for-byte identical on ILP32 Hexagon and LP64 x86_64/aarch64 hosts.
 */
#ifndef SIREN_DSP_WIRE_H
#define SIREN_DSP_WIRE_H

#include <stddef.h>
#include <stdint.h>

#define SIREN_DSP_MAGIC        0x5349524Eu /* "SIRN" */
#define SIREN_DSP_WIRE_VER     2u
#define SIREN_DSP_MAX_SLABS    16u

/* FastRPC method IDs (packed in sc = (method<<24)|(n_in<<16)|(n_out<<8)) */
enum {
    SIREN_DSP_METHOD_OPEN      = 0u,
    SIREN_DSP_METHOD_CLOSE     = 1u,
    SIREN_DSP_METHOD_PROBE     = 2u,
    SIREN_DSP_METHOD_INIT      = 3u,
    SIREN_DSP_METHOD_SHUTDOWN  = 4u,
    SIREN_DSP_METHOD_L2_DRAIN  = 5u,
    SIREN_DSP_METHOD_MMAP      = 6u,
    SIREN_DSP_METHOD_NOP       = 7u,
    SIREN_DSP_METHOD_BENCH_MEM = 8u,
    SIREN_DSP_METHOD_SELFTEST  = 9u,
    SIREN_DSP_METHOD_EXEC_BATCH = 10u,
};

#define SIREN_MAX_BATCH_OPS    512u

/* Init flags */
enum {
    SIREN_INIT_HMX_ENABLE       = 1u << 0,
    SIREN_INIT_HMX_DISABLE_ATTN = 1u << 1,
};

/* DSP-side HAP_mmap2 / HAP_munmap2 ops (Method 6) */
enum {
    SIREN_MMAP_OP_MAP   = 0u,
    SIREN_MMAP_OP_UNMAP = 1u,
};

/* Memory benchmark buffer sources (Method 8) */
enum {
    SIREN_BENCH_SRC_VA          = 0u, /* Caller-supplied DSP VA (remote_mem_map or HAP_mmap2) */
    SIREN_BENCH_SRC_INLINE_BUF  = 1u, /* FastRPC pra[1].buf.pv inline input/output buffer */
    SIREN_BENCH_SRC_DSP_HEAP    = 2u, /* DSP-internal memalign(4096, bytes) DDR buffer */
    SIREN_BENCH_SRC_VTCM        = 3u, /* VTCM scratch buffer (upper-bound reference) */
};

/* Memory benchmark access modes (Method 8) */
enum {
    SIREN_BENCH_ACCESS_HVX_READ        = 0u, /* 4-thread aligned 128B HVX sequential read */
    SIREN_BENCH_ACCESS_HVX_WRITE       = 1u, /* 4-thread aligned 128B HVX sequential write */
    SIREN_BENCH_ACCESS_HVX_READ_L2F    = 2u, /* 4-thread HVX read with l2fetch */
    SIREN_BENCH_ACCESS_SCALAR_READ     = 3u, /* 4-thread scalar u32 read */
    SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS = 4u, /* 4-thread UDMA 1D DDR->VTCM (src_bypass=1) */
    SIREN_BENCH_ACCESS_UDMA_D2V_CACHE  = 5u, /* 4-thread UDMA 1D DDR->VTCM (src_bypass=0) */
    SIREN_BENCH_ACCESS_UDMA_V2D_CACHE  = 6u, /* 4-thread UDMA 1D VTCM->DDR (dst_bypass=0) */
    SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS = 7u, /* 4-thread UDMA 1D VTCM->DDR (dst_bypass=1) */
};

/* Kernel selftest / micro-benchmark opcodes (Method 9) */
enum {
    SIREN_OP_UDMA_COPY          = 1u,
    SIREN_OP_HMX_GEMM_F16       = 2u,
    SIREN_OP_HMX_CONV1D_F16     = 3u,
    SIREN_OP_HMX_CONVT1D_UPS    = 4u,
    SIREN_OP_HMX_BIDIR_ATTN     = 5u,
    SIREN_OP_HVX_LAYERNORM      = 6u,
    SIREN_OP_HVX_ADA_LAYERNORM  = 7u,
    SIREN_OP_HVX_ADAIN_1D       = 8u,
    SIREN_OP_HVX_SNAKE_1D       = 9u,
    SIREN_OP_HVX_LEAKY_RELU     = 10u,
    SIREN_OP_HVX_GELU_TANH      = 11u,
    SIREN_OP_HVX_REFLECT_PAD_1D = 12u,
    SIREN_OP_HVX_INTERLEAVE_2X  = 13u,
    SIREN_OP_HVX_DW_CONVT1D_K3  = 14u,
    SIREN_OP_HVX_SIN            = 15u,
    SIREN_OP_HVX_ADAIN_SNAKE_1D = 16u,
    SIREN_OP_HVX_ADAIN_LEAKY_1D = 17u,
    SIREN_OP_HVX_ADD_SCALE      = 18u,
    SIREN_OP_HVX_CONCAT_CH      = 19u,
    SIREN_OP_HVX_BILSTM         = 20u,
};

/* Kernel status codes (<0 = error) */
enum {
    SIREN_ERR_NONFINITE = -7, /* HMX/FP16 output or weight contained exp==31 (Inf/NaN) */
};

/* Kernel selftest / execution flags */
enum {
    SIREN_KFLAG_FORCE_HVX         = 1u << 0, /* bypass HMX (reference/A-B) */
    SIREN_KFLAG_FORCE_NO_UDMA     = 1u << 1, /* bypass UDMA (direct DDR read A-B) */
    SIREN_KFLAG_ACT_F16           = 1u << 2, /* activations stored as IEEE FP16 instead of FP32 */
    SIREN_KFLAG_ADD_RESIDUAL      = 1u << 3, /* y += residual_va */
    SIREN_KFLAG_LEAKY_RELU        = 1u << 4, /* apply leaky_relu(alpha) on output */
    SIREN_KFLAG_COMPUTE_STATS     = 1u << 5, /* write channel sum[C] and sum_sq[C] to stats_va */
    SIREN_KFLAG_FUSE_ADAIN_SNAKE  = 1u << 6, /* optional fused norm+snake mode */
    SIREN_KFLAG_USE_PRECOMP_STATS = 1u << 7, /* read precomputed sum[C], sum_sq[C] from f_va */
    SIREN_KFLAG_BROADCAST_B       = 1u << 8, /* broadcast b_va row [1, c1] across T in concat */
    SIREN_KFLAG_DCACHE_CLEAN      = 1u << 9, /* clean D-cache for op output in exec_batch */
    SIREN_KFLAG_TEST_NO_AUTO_DCACHE = 1u << 11, /* internal test-only: emulate pre-fix 31c7c5d cache behavior */
    SIREN_KFLAG_NO_FAST_KERNELS   = 1u << 12, /* A/B switch: bypass v75 fast unpack, pipelining, halo reuse, VTCM GEMM/ups */
    SIREN_KFLAG_TEST_HF_UNPACK    = 1u << 13, /* internal test-only: run Q6_Wqf32_vmpy_VhfVhf on raw u16[m*64] */
    SIREN_KFLAG_TEST_INJECT_INF   = 1u << 14, /* internal test-only: inject FP16 +Inf (0x7c00) into HMX output tile before unpack */
    SIREN_KFLAG_TEST_INJECT_NAN   = 1u << 15, /* internal test-only: inject FP16 qNaN (0x7e00) into HMX output tile before unpack */
    SIREN_KFLAG_NO_B2_CONV        = 1u << 16, /* A/B switch: bypass Batch 2 concurrent HMX||HVX Conv1d + narrow-K HVX GEMM */
    SIREN_KFLAG_NO_C3             = 1u << 17, /* A/B switch: bypass Batch 2 C3 4-thread v75 BiLSTM */
};

/* Method 5: D-cache control & immutable RO weight slab registration (24B in, 16B out) */
enum {
    SIREN_DCACHE_CTL_FLUSH_RANGE   = 0u, /* clean+inval [va, va+size) */
    SIREN_DCACHE_CTL_REGISTER_RO   = 1u, /* clean+inval [va, va+size) AND track as immutable RO slab */
    SIREN_DCACHE_CTL_UNREGISTER_RO = 2u, /* clean+inval [va, va+size) AND remove from RO slab table */
    SIREN_DCACHE_CTL_CLEAR_ALL_RO  = 3u, /* clear RO slab table (no flush) */
};

typedef struct {
    uint32_t op;
    uint32_t flags;
    uint64_t va;
    uint64_t size;
} SirenDcacheCtlIn;
_Static_assert(sizeof(SirenDcacheCtlIn) == 24u, "SirenDcacheCtlIn size");

typedef struct {
    int32_t  status;
    uint32_t elapsed_us;
    uint32_t flushed_kib;
    uint32_t reserved;
} SirenDcacheCtlOut;
_Static_assert(sizeof(SirenDcacheCtlOut) == 16u, "SirenDcacheCtlOut size");

/* Method 2: Probe output (32 bytes) */
typedef struct {
    uint32_t magic;
    uint32_t wire_ver;
    uint32_t dsp_arch;
    uint32_t vtcm_total_bytes;
    uint32_t vtcm_avail_bytes;
    uint32_t hvx_units;
    uint32_t max_hthreads;
    uint32_t hmx_compiled;
} SirenDspProbeOut;
_Static_assert(sizeof(SirenDspProbeOut) == 32u, "SirenDspProbeOut size");

/* Method 3: Init input (32 bytes) and output (48 bytes) */
typedef struct {
    uint32_t req_threads;
    uint32_t req_vtcm_bytes;
    uint32_t udma_mode; /* 0=off, 1=src_bypass(default), 2=allocating */
    uint32_t hmx_flags; /* SIREN_INIT_HMX_* */
    uint32_t reserved[4];
} SirenDspInitIn;
_Static_assert(sizeof(SirenDspInitIn) == 32u, "SirenDspInitIn size");

typedef struct {
    int32_t  status; /* 0=ok, 1=retry(vtcm busy), <0=fatal */
    uint32_t vtcm_bytes;
    uint32_t n_threads;
    uint32_t pwr_mask;
    uint32_t udma_ok;
    int32_t  udma_rc;
    uint32_t hmx_ok;
    uint32_t hmx_step;
    int32_t  hmx_rc;
    uint32_t reserved[3];
} SirenDspInitOut;
_Static_assert(sizeof(SirenDspInitOut) == 48u, "SirenDspInitOut size");

/* Method 6: DSP-side HAP_mmap2 / HAP_munmap2 (32B in, 16B out) */
typedef struct {
    uint32_t op;       /* SIREN_MMAP_OP_* */
    int32_t  fd;
    uint32_t flags;
    uint32_t reserved;
    uint64_t va;       /* for unmap */
    uint64_t size;
} SirenDspMmapIn;
_Static_assert(sizeof(SirenDspMmapIn) == 32u, "SirenDspMmapIn size");

typedef struct {
    int32_t  status;
    uint32_t reserved;
    uint64_t va;
} SirenDspMmapOut;
_Static_assert(sizeof(SirenDspMmapOut) == 16u, "SirenDspMmapOut size");

/* Method 7: Empty RPC round-trip latency test (16B out) */
typedef struct {
    uint64_t qtimer_ticks;
    uint32_t status;
    uint32_t reserved;
} SirenDspNopOut;
_Static_assert(sizeof(SirenDspNopOut) == 16u, "SirenDspNopOut size");

/* Method 8: Memory bandwidth micro-benchmark (32B in, 24B out) */
typedef struct {
    uint32_t buf_source;   /* SIREN_BENCH_SRC_* */
    uint32_t access_mode;  /* SIREN_BENCH_ACCESS_* */
    uint32_t n_bytes;      /* bytes per iteration (multiple of 128) */
    uint32_t iters;        /* timed iterations */
    uint64_t buf_va;       /* used when buf_source == SIREN_BENCH_SRC_VA */
    uint32_t warmup_iters; /* untimed warmup iterations */
    uint32_t reserved;
} SirenBenchMemIn;
_Static_assert(sizeof(SirenBenchMemIn) == 32u, "SirenBenchMemIn size");

typedef struct {
    int32_t  status;
    uint32_t elapsed_us;
    uint64_t total_bytes;
    uint64_t checksum;
} SirenBenchMemOut;
_Static_assert(sizeof(SirenBenchMemOut) == 24u, "SirenBenchMemOut size");

/* Method 9: Kernel selftest / micro-benchmark dispatcher (128B in, 32B out)
 *
 * Conventions:
 *  - Pre-packed HMX FP16 weight layout:
 *      For GEMM (N rows, K cols):
 *        nt = (N + 31)/32, kt = (K + 31)/32
 *        w_tiles[nt_i][kt_i] is a 2048 B HMX FP16 weight tile where element (lk, ln)
 *        sits at uint16 index (lk >> 1) * 64 + ln * 2 + (lk & 1).
 *        Each output row n in [0..N) is pre-scaled by inv_sw[n] = 1/sw[n] (power of 2)
 *        so |W[n,k] / sw[n]| <= 2.0, preventing FP16 overflow and subnormal loss.
 *        sw_va points to float sw[N_pad] (32-padded, 0 for pad rows).
 *      For Conv1d (c_out, c_in, kernel):
 *        Same tile format with K_eff = kernel * c_in_pad (where c_in_pad = round_up_32(c_in)),
 *        stored tap-major within each nt_i: w_tiles[nt_i][tap][kc_i] (each 2048 B),
 *        with sw_va pointing to float sw[c_out_pad].
 *      For ConvTranspose1d Upsample (K = 2*stride, pad = stride/2, c_in -> c_out):
 *        Lowered to GEMM of N_mm = 2 * stride * c_out rows by K = c_in cols,
 *        ordered n = ((half * stride + r) * c_out + o) where k = half * stride + r.
 *        w_tiles[nt_i][kt_i] + sw[N_mm_pad] (or per-c_out sw[c_out_pad]).
 *  - Activations are time-major [T, C] row-major (C contiguous).
 */
typedef struct {
    uint32_t op;         /* SIREN_OP_* */
    uint32_t flags;      /* SIREN_KFLAG_* */
    uint32_t m;          /* M (rows / T_in) */
    uint32_t n;          /* N (out_dim / c_out) */
    uint32_t k;          /* K (in_dim / c_in) */
    uint32_t kernel;     /* conv kernel size */
    uint32_t stride;     /* conv stride */
    uint32_t pad;        /* conv left/symmetric pad */
    uint32_t dilation;   /* conv dilation (or right_pad for reflect_pad) */
    uint32_t groups;     /* conv groups (or n_heads for attention) */
    uint32_t head_dim;   /* head_dim for attention */
    uint32_t iters;      /* repeat count for micro-benchmarking (0 or 1 => run once) */
    float    fparam0;    /* eps / alpha / scale */
    float    fparam1;    /* secondary float param (e.g. leaky_relu slope) */
    uint64_t a_va;       /* primary input (x / q / src) */
    uint64_t b_va;       /* weight tiles / k / gamma */
    uint64_t c_va;       /* sw scales / v / beta / alpha */
    uint64_t d_va;       /* bias */
    uint64_t e_va;       /* residual_va */
    uint64_t f_va;       /* stats_va (2 * c_out floats: sum[c_out], sum_sq[c_out]) */
    uint64_t out_va;     /* output buffer */
    uint64_t aux_va;     /* optional op descriptor (e.g. SirenAdainSnakeDesc for fused conv1d) */
    uint64_t reserved;
} SirenKernelIn;
_Static_assert(sizeof(SirenKernelIn) == 128u, "SirenKernelIn size");

/* Fused AdaIN + Snake1d descriptor passed via SirenKernelIn.aux_va
 * when SIREN_OP_HMX_CONV1D_F16 has SIREN_KFLAG_FUSE_ADAIN_SNAKE set (64 bytes). */
typedef struct {
    uint64_t gamma_va;    /* [c_in] f32, optional (0 => 0) */
    uint64_t beta_va;     /* [c_in] f32, optional (0 => 0) */
    uint64_t alpha_va;    /* [c_in] f32, required */
    uint64_t in_stats_va; /* [2*c_in] f32 when USE_PRECOMP_STATS set; may alias in->f_va */
    float    eps;
    uint32_t reserved[7];
} SirenAdainSnakeDesc;
_Static_assert(sizeof(SirenAdainSnakeDesc) == 64u, "SirenAdainSnakeDesc size");

typedef struct {
    int32_t  status;
    uint32_t elapsed_us; /* total microseconds across iters */
    uint32_t used_hmx;   /* 1 if HMX path ran */
    uint32_t used_udma;  /* 1 if UDMA path ran */
    uint32_t out_t;      /* output length (e.g. T_out) */
    uint32_t reserved[3];
} SirenKernelOut;
_Static_assert(sizeof(SirenKernelOut) == 32u, "SirenKernelOut size");

/* BiLSTM descriptor passed via SirenKernelIn.b_va for SIREN_OP_HVX_BILSTM (128 bytes) */
typedef struct {
    uint64_t w_ih_fwd_tiles_va; /* HMX FP16 tiles [4*H, D_in] */
    uint64_t sw_ih_fwd_va;      /* [4*H_pad] f32 */
    uint64_t bias_fwd_va;       /* [4*H] f32 (bias_ih + bias_hh, gate order i, f, g, o) */
    uint64_t w_ih_bwd_tiles_va; /* HMX FP16 tiles [4*H, D_in] */
    uint64_t sw_ih_bwd_va;      /* [4*H_pad] f32 */
    uint64_t bias_bwd_va;       /* [4*H] f32 */
    uint64_t w_hh_fwd_f16_va;   /* transposed [H, 4*H] FP16 pre-scaled by inv_sw_hh_fwd */
    uint64_t sw_hh_fwd_va;      /* [4*H] f32 power-of-2 scales */
    uint64_t w_hh_bwd_f16_va;   /* transposed [H, 4*H] FP16 pre-scaled by inv_sw_hh_bwd */
    uint64_t sw_hh_bwd_va;      /* [4*H] f32 power-of-2 scales */
    uint64_t gates_scratch_va;  /* caller DDR scratch >= 2 * T * 4 * H * sizeof(float) */
    uint64_t reserved[5];
} SirenBiLstmDesc;
_Static_assert(sizeof(SirenBiLstmDesc) == 128u, "SirenBiLstmDesc size");

/* Method 10: Batch executor output (32 bytes) */
typedef struct {
    int32_t  status;
    uint32_t ops_run;
    uint32_t failed_op;
    uint32_t elapsed_us;
    uint32_t dcache_start_us;
    uint32_t dcache_end_us;
    uint32_t dcache_start_kib;
    uint32_t dcache_end_kib;
} SirenBatchOut;
_Static_assert(sizeof(SirenBatchOut) == 32u, "SirenBatchOut size");

#endif /* SIREN_DSP_WIRE_H */
