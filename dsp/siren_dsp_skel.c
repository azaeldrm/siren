/* SPDX-License-Identifier: MIT
 * Single translation unit for siren Hexagon v75 DSP skeleton (libsiren-htp-v75.so).
 * Exports ONLY siren_dsp_skel_handle_invoke.
 * Zero C++ static destructors, zero printf, zero spoken-text logging.
 */
#include "siren_internal.h"
#include "siren_layout.inc"
#include "siren_math.inc"
#include "siren_udma.inc"
#include "siren_workers.inc"
#include "siren_dcache.inc"
#include "siren_bench.inc"
#include "siren_vec_ops.inc"
#include "siren_hmx_f16.inc"
#include "siren_hmx_attn.inc"
#include "siren_bilstm.inc"

/* ============================================================================
 * Method 9 & Method 10: Kernel & Batch Dispatchers
 * ============================================================================ */

static inline int siren_op_needs_hmx(const SirenKernelIn *kin) {
    return (kin->op == SIREN_OP_HMX_GEMM_F16 ||
            kin->op == SIREN_OP_HMX_CONV1D_F16 ||
            kin->op == SIREN_OP_HMX_CONVT1D_UPS ||
            kin->op == SIREN_OP_HMX_BIDIR_ATTN ||
            kin->op == SIREN_OP_HVX_BILSTM) &&
           !(kin->flags & SIREN_KFLAG_FORCE_HVX);
}

static int32_t siren_exec_single_op(const SirenKernelIn *in, SirenKernelOut *out, int do_dcache_clean) {
    if (!in || !out) return -1;
    siren_memset_zero(out, sizeof(*out));
    if (!siren_kernel_in_vas_fit_uintptr(in)) {
        out->status = -2;
        return -2;
    }

    int32_t rc = 0;
    switch (in->op) {
    case SIREN_OP_UDMA_COPY: {
        const void *src = (const void *)(uintptr_t)in->a_va;
        void *dst = (void *)(uintptr_t)in->out_va;
        if (!src || !dst || in->m == 0u) { rc = -2; break; }
        if (!siren_udma_is_ready()) { rc = -5; break; }
        uint32_t iters = in->iters ? in->iters : 1u;
        uint64_t t0 = siren_qtimer_now();
        for (uint32_t it = 0u; it < iters; it++) {
            rc = siren_udma_copy_test(src, dst, in->m);
            if (rc != 0) break;
        }
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_udma = (rc == 0) ? 1u : 0u;
        break;
    }

    case SIREN_OP_HMX_GEMM_F16:
        rc = siren_op_hmx_gemm_f16(in, out);
        break;

    case SIREN_OP_HMX_CONV1D_F16:
        rc = siren_op_hmx_conv1d_f16(in, out);
        break;

    case SIREN_OP_HMX_CONVT1D_UPS:
        rc = siren_op_hmx_convt1d_ups(in, out);
        break;

    case SIREN_OP_HMX_BIDIR_ATTN: {
        if (!in->a_va || !in->b_va || !in->c_va || !in->out_va ||
            in->m == 0u || in->groups == 0u || in->head_dim == 0u) {
            rc = -2;
            break;
        }
        int allow_hmx = (!(in->flags & SIREN_KFLAG_FORCE_HVX) &&
                         siren_hmx_is_ready() && siren_hmx_attn_enabled()) ? 1 : 0;
        uint32_t iters = in->iters ? in->iters : 1u;
        uint64_t t0 = siren_qtimer_now();
        for (uint32_t it = 0u; it < iters; it++) {
            siren_bidir_attn_f32(
                (const float *)(uintptr_t)in->a_va,
                (const float *)(uintptr_t)in->b_va,
                (const float *)(uintptr_t)in->c_va,
                in->m, in->groups, in->head_dim,
                (float *)(uintptr_t)in->out_va,
                allow_hmx);
        }
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_hmx = 0u;
        out->out_t = in->m;
        break;
    }

    case SIREN_OP_HVX_LAYERNORM:
        rc = siren_op_hvx_layernorm(in, out, 0);
        break;

    case SIREN_OP_HVX_ADA_LAYERNORM:
        rc = siren_op_hvx_layernorm(in, out, 1);
        break;

    case SIREN_OP_HVX_ADAIN_1D:
        rc = siren_op_hvx_adain_1d(in, out);
        break;

    case SIREN_OP_HVX_SNAKE_1D:
        rc = siren_op_hvx_snake_1d(in, out);
        break;

    case SIREN_OP_HVX_LEAKY_RELU:
        rc = siren_op_hvx_leaky_relu(in, out);
        break;

    case SIREN_OP_HVX_GELU_TANH:
        rc = siren_op_hvx_gelu_tanh(in, out);
        break;

    case SIREN_OP_HVX_REFLECT_PAD_1D:
        rc = siren_op_hvx_reflect_pad_1d(in, out);
        break;

    case SIREN_OP_HVX_INTERLEAVE_2X:
        rc = siren_op_hvx_interleave_2x(in, out);
        break;

    case SIREN_OP_HVX_DW_CONVT1D_K3:
        rc = siren_op_hvx_dw_convt1d_k3(in, out);
        break;

    case SIREN_OP_HVX_SIN:
        rc = siren_op_hvx_sin(in, out);
        break;

    case SIREN_OP_HVX_ADAIN_SNAKE_1D:
        rc = siren_op_hvx_adain_snake_1d(in, out);
        break;

    case SIREN_OP_HVX_ADAIN_LEAKY_1D:
        rc = siren_op_hvx_adain_leaky_1d(in, out);
        break;

    case SIREN_OP_HVX_ADD_SCALE:
        rc = siren_op_hvx_add_scale(in, out);
        break;

    case SIREN_OP_HVX_CONCAT_CH:
        rc = siren_op_hvx_concat_ch(in, out);
        break;

    case SIREN_OP_HVX_BILSTM:
        rc = siren_op_hvx_bilstm(in, out);
        break;

    default:
        rc = -99;
        break;
    }

    if (rc == 0 && do_dcache_clean) {
        uint64_t elem_sz = (in->flags & SIREN_KFLAG_ACT_F16) ? 2u : 4u;
        uint64_t out_bytes = 0u;
        switch (in->op) {
        case SIREN_OP_UDMA_COPY:
            out_bytes = (uint64_t)in->m;
            break;
        case SIREN_OP_HMX_GEMM_F16:
            out_bytes = (uint64_t)in->m * (uint64_t)in->n * elem_sz;
            break;
        case SIREN_OP_HMX_CONV1D_F16:
        case SIREN_OP_HMX_CONVT1D_UPS:
            out_bytes = (uint64_t)out->out_t * (uint64_t)in->n * elem_sz;
            break;
        case SIREN_OP_HMX_BIDIR_ATTN:
            out_bytes = (uint64_t)in->m * (uint64_t)in->groups * (uint64_t)in->head_dim * sizeof(float);
            break;
        case SIREN_OP_HVX_LAYERNORM:
        case SIREN_OP_HVX_ADA_LAYERNORM:
        case SIREN_OP_HVX_ADAIN_1D:
        case SIREN_OP_HVX_SNAKE_1D:
        case SIREN_OP_HVX_ADAIN_SNAKE_1D:
        case SIREN_OP_HVX_ADAIN_LEAKY_1D:
            out_bytes = (uint64_t)in->m * (uint64_t)in->n * sizeof(float);
            break;
        case SIREN_OP_HVX_LEAKY_RELU:
        case SIREN_OP_HVX_GELU_TANH:
        case SIREN_OP_HVX_SIN:
        case SIREN_OP_HVX_ADD_SCALE:
            out_bytes = (uint64_t)in->m * (uint64_t)(in->n ? in->n : 1u) * sizeof(float);
            break;
        case SIREN_OP_HVX_CONCAT_CH:
            out_bytes = (uint64_t)in->m *
                        ((uint64_t)in->n + (uint64_t)in->k +
                         (uint64_t)in->kernel + (uint64_t)in->stride) * sizeof(float);
            break;
        case SIREN_OP_HVX_BILSTM:
            out_bytes = (uint64_t)in->m * (uint64_t)(2u * in->n) * sizeof(float);
            break;
        case SIREN_OP_HVX_REFLECT_PAD_1D:
        case SIREN_OP_HVX_INTERLEAVE_2X:
        case SIREN_OP_HVX_DW_CONVT1D_K3:
            out_bytes = (uint64_t)out->out_t * (uint64_t)in->n * sizeof(float);
            break;
        default:
            break;
        }
        if (in->out_va && out_bytes > 0u && out_bytes <= (uint64_t)SIZE_MAX) {
            siren_dcache_clean_range((const void *)(uintptr_t)in->out_va, (size_t)out_bytes);
        }
        if ((in->flags & SIREN_KFLAG_COMPUTE_STATS) && in->f_va && in->n > 0u) {
            uint64_t stat_bytes = 2u * (uint64_t)in->n * sizeof(float);
            if (stat_bytes <= (uint64_t)SIZE_MAX) {
                siren_dcache_clean_range((const void *)(uintptr_t)in->f_va, (size_t)stat_bytes);
            }
        }
    }

    out->status = rc;
    return rc;
}

/* ============================================================================
 * FastRPC Entry Point (Sole Exported Symbol)
 * ============================================================================ */

__attribute__((visibility("default")))
int siren_dsp_skel_handle_invoke(uint64_t handle, uint32_t sc, siren_remote_arg_t *pra) {
    if (!pra) return -1;

    uint32_t method = (sc >> 24) & 0x1fu;
    uint32_t n_in   = (sc >> 16) & 0xffu;
    uint32_t n_out  = (sc >> 8)  & 0xffu;
    uint32_t n_in_h = (sc >> 4)  & 0xfu;
    uint32_t n_out_h = sc & 0xfu;

    /* FastRPC handle64 lifecycle (handle == 0): method 0 opens a handle; method 1 closes. */
    if (handle == 0ULL && method == SIREN_DSP_METHOD_OPEN) {
        if (n_out_h < 1u) return -1;
        pra[n_in + n_out + n_in_h].h64 = (uint64_t)SIREN_DSP_MAGIC;
        return 0;
    }
    if (handle == 0ULL && method == SIREN_DSP_METHOD_CLOSE) {
        siren_op_shutdown();
        return 0;
    }

    switch (method) {
    case SIREN_DSP_METHOD_OPEN:
        if (n_out_h < 1u) return -1;
        pra[n_in + n_out + n_in_h].h64 = (uint64_t)SIREN_DSP_MAGIC;
        return 0;

    case SIREN_DSP_METHOD_CLOSE:
    case SIREN_DSP_METHOD_SHUTDOWN:
        siren_op_shutdown();
        return 0;

    case SIREN_DSP_METHOD_PROBE:
        if (n_out < 1u || !pra[n_in].buf.pv ||
            pra[n_in].buf.nLen < sizeof(SirenDspProbeOut)) {
            return -1;
        }
        siren_op_probe((SirenDspProbeOut *)pra[n_in].buf.pv);
        return 0;

    case SIREN_DSP_METHOD_INIT:
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(SirenDspInitIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(SirenDspInitOut)) {
            return -1;
        }
        return siren_op_init((const SirenDspInitIn *)pra[0].buf.pv,
                             (SirenDspInitOut *)pra[n_in].buf.pv);

    case SIREN_DSP_METHOD_L2_DRAIN: {
        if (n_in == 0u) {
            return 0;
        }
        if (!pra[0].buf.pv || pra[0].buf.nLen < sizeof(SirenDcacheCtlIn)) {
            return -1;
        }
        SirenDcacheCtlOut *out = NULL;
        if (n_out >= 1u) {
            if (!pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(SirenDcacheCtlOut)) {
                return -1;
            }
            out = (SirenDcacheCtlOut *)pra[n_in].buf.pv;
        }
        const SirenDcacheCtlIn *cin = (const SirenDcacheCtlIn *)pra[0].buf.pv;
        int hvx_entered = 0;
        if (g_ctx.initialized && cin->op != SIREN_DCACHE_CTL_CLEAR_ALL_RO) {
            hvx_entered = (siren_hvx_enter() == 0);
        }
        int32_t rc = siren_dcache_ctl(cin, out);
        if (hvx_entered) {
            siren_hvx_leave();
        }
        return rc;
    }

    case SIREN_DSP_METHOD_MMAP:
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(SirenDspMmapIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(SirenDspMmapOut)) {
            return -1;
        }
        return siren_op_mmap((const SirenDspMmapIn *)pra[0].buf.pv,
                             (SirenDspMmapOut *)pra[n_in].buf.pv);

    case SIREN_DSP_METHOD_NOP:
        if (n_out < 1u || !pra[n_in].buf.pv ||
            pra[n_in].buf.nLen < sizeof(SirenDspNopOut)) {
            return -1;
        }
        return siren_op_nop((SirenDspNopOut *)pra[n_in].buf.pv);

    case SIREN_DSP_METHOD_BENCH_MEM: {
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(SirenBenchMemIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(SirenBenchMemOut)) {
            return -1;
        }
        if (siren_hvx_enter() != 0) {
            return -6;
        }
        int32_t rc = siren_op_bench_mem(
            n_in, n_out, pra,
            (const SirenBenchMemIn *)pra[0].buf.pv,
            (SirenBenchMemOut *)pra[n_in].buf.pv);
        siren_hvx_leave();
        return rc;
    }

    case SIREN_DSP_METHOD_SELFTEST: {
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(SirenKernelIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(SirenKernelOut)) {
            return -1;
        }
        const SirenKernelIn *kin = (const SirenKernelIn *)pra[0].buf.pv;
        SirenKernelOut *kout = (SirenKernelOut *)pra[n_in].buf.pv;
        int need_hmx = siren_op_needs_hmx(kin);
        int no_auto_dcache = (kin->flags & SIREN_KFLAG_TEST_NO_AUTO_DCACHE) != 0u;
        if (siren_hvx_enter() != 0) {
            siren_memset_zero(kout, sizeof(*kout));
            kout->status = -6;
            return -6;
        }
        if (need_hmx) siren_hmx_enter();
        if (!no_auto_dcache) {
            siren_batch_dcache_start(kin, 1u, NULL, NULL);
        }
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
        if (g_sim_access_cb) {
            siren_sim_op_ctx_t sctx = { 0u, kin->op };
            siren_op_collect_io_ranges(kin, 1, 0, siren_sim_access_range_cb, &sctx);
        }
#endif
        int32_t rc = siren_exec_single_op(kin, kout, no_auto_dcache ? 1 : 0);
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
        if (rc == 0 && g_sim_access_cb) {
            siren_sim_op_ctx_t sctx = { 0u, kin->op };
            siren_op_collect_io_ranges(kin, 0, 1, siren_sim_access_range_cb, &sctx);
        }
#endif
        if (rc == 0 && !no_auto_dcache) {
            siren_batch_dcache_end(kin, 1u, NULL, NULL);
        }
        if (need_hmx) siren_hmx_leave();
        siren_hvx_leave();
        /* Return 0 at the FastRPC transport layer so Qualcomm FastRPC always marshals
         * `kout` (including non-zero kernel `kout->status` like -2) back to the host
         * instead of remapping negative skel returns to 0x200 and dropping out-buffers. */
        return 0;
    }

    case SIREN_DSP_METHOD_EXEC_BATCH: {
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || !pra[n_in].buf.pv ||
            pra[n_in].buf.nLen < sizeof(SirenBatchOut)) {
            return -1;
        }
        size_t in_bytes = pra[0].buf.nLen;
        if (in_bytes < sizeof(SirenKernelIn) || (in_bytes % sizeof(SirenKernelIn)) != 0u) {
            return -1;
        }
        size_t n_ops_sz = in_bytes / sizeof(SirenKernelIn);
        if (n_ops_sz == 0u || n_ops_sz > SIREN_MAX_BATCH_OPS) {
            return -1;
        }
        uint32_t n_ops = (uint32_t)n_ops_sz;
        const SirenKernelIn *ops = (const SirenKernelIn *)pra[0].buf.pv;
        SirenBatchOut *bout = (SirenBatchOut *)pra[n_in].buf.pv;
        uint8_t *op_us_bytes = NULL;
        if (n_out >= 2u) {
            size_t need_bytes = (size_t)n_ops * sizeof(uint32_t);
            if (!pra[n_in + 1u].buf.pv || pra[n_in + 1u].buf.nLen < need_bytes) {
                return -1;
            }
            op_us_bytes = (uint8_t *)pra[n_in + 1u].buf.pv;
            siren_memset_zero(op_us_bytes, need_bytes);
        }
        siren_memset_zero(bout, sizeof(*bout));

        int no_auto_dcache = (ops[0].flags & SIREN_KFLAG_TEST_NO_AUTO_DCACHE) != 0u;
        int need_hmx = 0;
        for (uint32_t i = 0u; i < n_ops; i++) {
            if (siren_op_needs_hmx(&ops[i])) {
                need_hmx = 1;
                break;
            }
        }
        if (siren_hvx_enter() != 0) {
            bout->status = -6;
            return -6;
        }
        if (need_hmx) siren_hmx_enter();

        uint64_t t0 = siren_qtimer_now();
        if (!no_auto_dcache) {
            siren_batch_dcache_start(ops, n_ops, &bout->dcache_start_us, &bout->dcache_start_kib);
        }
        int32_t rc = 0;
        uint32_t ops_done = 0u;
        for (uint32_t i = 0u; i < n_ops; i++) {
            SirenKernelOut kout;
            int do_clean = no_auto_dcache
                ? (((ops[i].flags & SIREN_KFLAG_DCACHE_CLEAN) != 0u) || (i + 1u == n_ops))
                : 0;
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
            if (g_sim_access_cb) {
                siren_sim_op_ctx_t sctx = { i, ops[i].op };
                siren_op_collect_io_ranges(&ops[i], 1, 0, siren_sim_access_range_cb, &sctx);
            }
#endif
            if (op_us_bytes) {
                uint64_t ot0 = siren_qtimer_now();
                rc = siren_exec_single_op(&ops[i], &kout, do_clean);
                uint64_t ot1 = siren_qtimer_now();
                uint32_t us = siren_qtimer_us(ot1 - ot0);
                __builtin_memcpy(op_us_bytes + (size_t)i * sizeof(uint32_t), &us, sizeof(uint32_t));
            } else {
                rc = siren_exec_single_op(&ops[i], &kout, do_clean);
            }
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
            if (rc == 0 && g_sim_access_cb) {
                siren_sim_op_ctx_t sctx = { i, ops[i].op };
                siren_op_collect_io_ranges(&ops[i], 0, 1, siren_sim_access_range_cb, &sctx);
            }
#endif
            if (rc != 0) {
                bout->status = rc;
                bout->ops_run = i;
                bout->failed_op = i;
                break;
            }
            ops_done = i + 1u;
        }
        if (!no_auto_dcache && ops_done > 0u) {
            siren_batch_dcache_end(ops, ops_done, &bout->dcache_end_us, &bout->dcache_end_kib);
        }
        uint64_t t1 = siren_qtimer_now();
        bout->elapsed_us = siren_qtimer_us(t1 - t0);
        if (rc == 0) {
            bout->status = 0;
            bout->ops_run = ops_done;
            bout->failed_op = 0u;
        }

        if (need_hmx) siren_hmx_leave();
        siren_hvx_leave();
        /* Return 0 at the FastRPC transport layer so Qualcomm FastRPC always marshals
         * `bout` (including `status`, `ops_run`, `failed_op`) and `op_us` back to host. */
        return 0;
    }

    default:
        return -1;
    }
}
