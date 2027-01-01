/* SPDX-License-Identifier: MIT
 * Internal C contracts for the single-TU siren Hexagon DSP library
 * (siren_layout, siren_math, siren_udma, siren_workers, siren_bench,
 *  siren_hmx_f16, siren_hmx_attn, siren_vec_ops, siren_dsp_skel).
 */
#ifndef SIREN_DSP_INTERNAL_H
#define SIREN_DSP_INTERNAL_H

#include "siren_wire.h"

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define SIREN_NOINLINE __attribute__((noinline))
#define SIREN_ALIGN128 __attribute__((aligned(128)))
#else
#include "hvx_host_emu.h"
#define SIREN_NOINLINE __attribute__((noinline))
#define SIREN_ALIGN128 __attribute__((aligned(128)))
#endif

/* FastRPC ILP32 / Host-sim buffer ABI */
typedef struct {
    void  *pv;
    size_t nLen;
} siren_remote_buf_t;

typedef union {
    siren_remote_buf_t buf;
    uint32_t           h;
    uint64_t           h64;
} siren_remote_arg_t;

#ifdef __hexagon__
_Static_assert(sizeof(siren_remote_buf_t) == 8u, "Hexagon remote_buf must be 8 B");
_Static_assert(offsetof(siren_remote_buf_t, nLen) == 4u, "Hexagon remote_buf.nLen offset 4");
_Static_assert(sizeof(siren_remote_arg_t) == 8u, "Hexagon remote_arg must be 8 B");
#endif

/* Forward declarations provided by siren_layout.inc / siren_workers.inc */
static uint8_t *siren_vtcm_ptr(uint32_t off);
static uint32_t siren_vtcm_bytes(void);
static const float *siren_f16_lut(void);
static uint64_t siren_qtimer_now(void);
static uint32_t siren_qtimer_us(uint64_t dt_ticks);
static int siren_hvx_enter(void);
static void siren_hvx_leave(void);
static void siren_hmx_enter(void);
static void siren_hmx_leave(void);
static void siren_parallel_for(
    uint32_t total,
    void (*fn)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg),
    void *arg);
static void siren_op_probe(SirenDspProbeOut *out);
static int32_t siren_op_init(const SirenDspInitIn *in, SirenDspInitOut *out);
static void siren_op_shutdown(void);
static int siren_hmx_is_ready(void);
static int siren_hmx_attn_enabled(void);
static int siren_udma_is_ready(void);

/* Forward declarations provided by siren_dcache.inc */
static void siren_dcache_ro_clear_all(void);
static void siren_dcache_unregister_and_flush(uint64_t va, uint64_t size);
static int32_t siren_dcache_ctl(const SirenDcacheCtlIn *in, SirenDcacheCtlOut *out);

/* Forward declarations provided by siren_udma.inc */
static int32_t siren_udma_copy_test(const void *src_ddr, void *dst_ddr, uint32_t n_bytes);

/* Forward declarations provided by siren_bench.inc */
static int32_t siren_op_mmap(const SirenDspMmapIn *in, SirenDspMmapOut *out);
static int32_t siren_op_nop(SirenDspNopOut *out);
static int32_t siren_op_bench_mem(
    uint32_t n_in,
    uint32_t n_out,
    siren_remote_arg_t *pra,
    const SirenBenchMemIn *in,
    SirenBenchMemOut *out);

/* Forward declarations provided by siren_hmx_f16.inc */
static int32_t siren_op_hmx_gemm_f16(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hmx_conv1d_f16(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hmx_convt1d_ups(const SirenKernelIn *in, SirenKernelOut *out);

/* Forward declarations provided by siren_hmx_attn.inc */
static void siren_bidir_attn_f32(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out,
    int allow_hmx);

/* Forward declarations provided by siren_vec_ops.inc */
static int32_t siren_op_hvx_layernorm(const SirenKernelIn *in, SirenKernelOut *out, int ada_mode);
static int32_t siren_op_hvx_adain_1d(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_snake_1d(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_leaky_relu(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_gelu_tanh(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_reflect_pad_1d(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_interleave_2x(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_dw_convt1d_k3(const SirenKernelIn *in, SirenKernelOut *out);
static int32_t siren_op_hvx_sin(const SirenKernelIn *in, SirenKernelOut *out);

#endif /* SIREN_DSP_INTERNAL_H */
