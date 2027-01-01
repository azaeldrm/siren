/* SPDX-License-Identifier: MIT
 * Hexagon DSP bring-up & micro-benchmark ops:
 *   Method 6 (SIREN_DSP_METHOD_MMAP):      HAP_mmap2 / HAP_munmap2 wrapper
 *   Method 7 (SIREN_DSP_METHOD_NOP):       empty qtimer round-trip
 *   Method 8 (SIREN_DSP_METHOD_BENCH_MEM): 4 buffer sources x 8 access modes
 */
#ifndef SIREN_DSP_BENCH_INC
#define SIREN_DSP_BENCH_INC

#ifdef __hexagon__
#include <HAP_mem.h>
#include <malloc.h>
#else
#include <stdlib.h>
#endif

/* Method 6: DSP-side HAP_mmap2 / HAP_munmap2 */
static int32_t siren_op_mmap(const SirenDspMmapIn *in, SirenDspMmapOut *out) {
    if (!in || !out) return -1;
    siren_memset_zero(out, sizeof(*out));
#ifdef __hexagon__
    if (in->op == SIREN_MMAP_OP_MAP) {
        if (in->size == 0u || in->size > (uint64_t)SIZE_MAX || in->fd < 0) {
            out->status = -2;
            return -2;
        }
        void *va = HAP_mmap2(NULL, (size_t)in->size,
                             HAP_PROT_READ | HAP_PROT_WRITE,
                             (int)in->flags, in->fd, 0);
        if (!va || va == (void *)-1) {
            out->status = -3;
            return -3;
        }
        out->va = (uint64_t)(uintptr_t)va;
        out->status = 0;
        return 0;
    } else if (in->op == SIREN_MMAP_OP_UNMAP) {
        if (in->va == 0u || in->size == 0u || in->size > (uint64_t)SIZE_MAX) {
            out->status = -2;
            return -2;
        }
        siren_dcache_unregister_and_flush(in->va, in->size);
        int rc = HAP_munmap2((void *)(uintptr_t)in->va, (size_t)in->size);
        out->status = rc;
        return rc;
    } else {
        out->status = -4;
        return -4;
    }
#else
    (void)in;
    out->status = -1;
    return -1;
#endif
}

/* Method 7: Empty RPC round-trip latency test */
static int32_t siren_op_nop(SirenDspNopOut *out) {
    if (!out) return -1;
    siren_memset_zero(out, sizeof(*out));
    out->qtimer_ticks = siren_qtimer_now();
    out->status = 0u;
    return 0;
}

/* Method 8: Memory bandwidth micro-benchmark */
typedef struct {
    uint8_t          *buf;
    uint32_t          n_bytes;
    uint32_t          access_mode;
    volatile uint64_t thr_sum[SIREN_MAX_WORKERS] __attribute__((aligned(64)));
    volatile int32_t  thr_rc[SIREN_MAX_WORKERS];
} siren_bench_mem_job_t;

SIREN_NOINLINE static void siren_bench_mem_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    siren_bench_mem_job_t *j = (siren_bench_mem_job_t *)arg;
    uint32_t off = start * 128u;
    uint32_t len = (end - start) * 128u;
    uint8_t *p = j->buf + off;
    uint32_t mode = j->access_mode;

    if (len == 0u) {
        j->thr_sum[tid] = 0u;
        return;
    }

    if (mode == SIREN_BENCH_ACCESS_HVX_READ) {
        uint32_t n_vec = len >> 7;
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = 0u; i < n_vec; i++) {
            HVX_Vector v = *(const HVX_UVector *)(const void *)(p + (size_t)i * 128u);
            acc = Q6_Vw_vadd_VwVw(acc, v);
        }
        uint32_t tmp[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)tmp) = acc;
        uint64_t s = 0u;
        for (uint32_t i = 0u; i < 32u; i++) s ^= ((uint64_t)tmp[i] << (i & 31u)) + tmp[i];
        j->thr_sum[tid] = s;
    } else if (mode == SIREN_BENCH_ACCESS_HVX_WRITE) {
        uint32_t n_vec = len >> 7;
        HVX_Vector pat = Q6_V_vsplat_R((int32_t)(0x5a5a0000u | tid));
        for (uint32_t i = 0u; i < n_vec; i++) {
            *((HVX_UVector *)(void *)(p + (size_t)i * 128u)) = pat;
            pat = Q6_Vw_vadd_VwVw(pat, Q6_V_vsplat_R(1));
        }
        j->thr_sum[tid] = (uint64_t)*(const volatile uint32_t *)(p + len - 4u);
    } else if (mode == SIREN_BENCH_ACCESS_HVX_READ_L2F) {
        uint32_t n_vec = len >> 7;
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = 0u; i < n_vec; i++) {
            if ((i & 31u) == 0u && i + 32u < n_vec) {
                uint32_t pf_vecs = n_vec - (i + 32u);
                if (pf_vecs > 32u) pf_vecs = 32u;
                siren_l2fetch(p + (size_t)(i + 32u) * 128u, pf_vecs * 128u, 1u, pf_vecs * 128u);
            }
            HVX_Vector v = *(const HVX_UVector *)(const void *)(p + (size_t)i * 128u);
            acc = Q6_Vw_vadd_VwVw(acc, v);
        }
        uint32_t tmp[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)tmp) = acc;
        uint64_t s = 0u;
        for (uint32_t i = 0u; i < 32u; i++) s ^= ((uint64_t)tmp[i] << (i & 31u)) + tmp[i];
        j->thr_sum[tid] = s;
    } else if (mode == SIREN_BENCH_ACCESS_SCALAR_READ) {
        uint32_t n_u32 = len >> 2;
        const uint32_t *w = (const uint32_t *)(const void *)p;
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < n_u32; i++) {
            acc += w[i];
        }
        j->thr_sum[tid] = (uint64_t)acc;
    } else if (mode == SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS ||
               mode == SIREN_BENCH_ACCESS_UDMA_D2V_CACHE ||
               mode == SIREN_BENCH_ACCESS_UDMA_V2D_CACHE ||
               mode == SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS) {
        uint8_t *slot = siren_udma_slot_ptr(tid, 0u);
        if (!slot) {
            j->thr_rc[tid] = -3;
            return;
        }
        int is_d2v = (mode == SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS ||
                      mode == SIREN_BENCH_ACCESS_UDMA_D2V_CACHE);
        uint32_t src_byp = (mode == SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS) ? 1u : 0u;
        uint32_t dst_byp = (mode == SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS) ? 1u : 0u;
        uint32_t pos = 0u;
        uint64_t chk = 0u;
        while (pos < len) {
            uint32_t chunk = len - pos;
            if (chunk > SIREN_UDMA_SLOT_BYTES) chunk = SIREN_UDMA_SLOT_BYTES;
            uint32_t st = 0u;
            int32_t rc;
            if (is_d2v) {
                rc = siren_udma_start_1d_ex(tid, p + pos, slot, chunk, src_byp, 0u);
            } else {
                rc = siren_udma_start_1d_ex(tid, slot, p + pos, chunk, 0u, dst_byp);
            }
            if (rc != 0) {
                j->thr_rc[tid] = rc;
                return;
            }
            rc = siren_udma_wait_bounded(SIREN_UDMA_DEFAULT_TIMEOUT, &st);
            if (rc != 0) {
                j->thr_rc[tid] = rc;
                return;
            }
            chk += (uint64_t)*(const volatile uint32_t *)(slot + chunk - 4u);
            pos += chunk;
        }
        j->thr_sum[tid] = chk;
    } else {
        j->thr_rc[tid] = -4;
    }
}

static int32_t siren_op_bench_mem(
    uint32_t n_in,
    uint32_t n_out,
    siren_remote_arg_t *pra,
    const SirenBenchMemIn *in,
    SirenBenchMemOut *out) {
    if (!in || !out) return -1;
    siren_memset_zero(out, sizeof(*out));

    if (in->access_mode > SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS) {
        out->status = -2;
        return -2;
    }
    uint32_t n_bytes = in->n_bytes & ~127u;
    if (n_bytes == 0u) {
        out->status = -2;
        return -2;
    }
    uint32_t iters = in->iters ? in->iters : 1u;
    int is_udma = (in->access_mode >= SIREN_BENCH_ACCESS_UDMA_D2V_BYPASS);

    uint8_t *buf = NULL;
    uint8_t *heap_alloc = NULL;

    switch (in->buf_source) {
    case SIREN_BENCH_SRC_VA:
        if (in->buf_va == 0u) {
            out->status = -2;
            return -2;
        }
        buf = (uint8_t *)(uintptr_t)in->buf_va;
        break;

    case SIREN_BENCH_SRC_INLINE_BUF: {
        int is_write = (in->access_mode == SIREN_BENCH_ACCESS_HVX_WRITE ||
                        in->access_mode == SIREN_BENCH_ACCESS_UDMA_V2D_CACHE ||
                        in->access_mode == SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS);
        if (is_write) {
            if (n_out >= 2u && pra &&
                pra[n_in + 1u].buf.pv && pra[n_in + 1u].buf.nLen >= n_bytes) {
                buf = (uint8_t *)pra[n_in + 1u].buf.pv;
            } else {
                out->status = -2;
                return -2;
            }
        } else {
            if (n_in >= 2u && pra && pra[1].buf.pv && pra[1].buf.nLen >= n_bytes) {
                buf = (uint8_t *)pra[1].buf.pv;
            } else {
                out->status = -2;
                return -2;
            }
        }
        break;
    }

    case SIREN_BENCH_SRC_DSP_HEAP: {
#ifdef __hexagon__
        heap_alloc = (uint8_t *)memalign(4096u, n_bytes);
#else
        void *tmp = NULL;
        if (posix_memalign(&tmp, 4096u, n_bytes) == 0) {
            heap_alloc = (uint8_t *)tmp;
        }
#endif
        if (!heap_alloc) {
            out->status = -3;
            return -3;
        }
        for (uint32_t i = 0u; i < n_bytes; i += 64u) {
            heap_alloc[i] = (uint8_t)(i * 17u + 3u);
        }
        siren_dcache_clean_range(heap_alloc, n_bytes);
        buf = heap_alloc;
        break;
    }

    case SIREN_BENCH_SRC_VTCM: {
        if (is_udma) {
            out->status = -4;
            return -4;
        }
        uint32_t vtcm_sz = siren_vtcm_bytes();
        uint32_t avail = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
        if (avail > VTCM_SCRATCH_BYTES) avail = VTCM_SCRATCH_BYTES;
        avail &= ~127u;
        if (avail == 0u) {
            out->status = -3;
            return -3;
        }
        if (n_bytes > avail) {
            n_bytes = avail;
        }
        buf = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, n_bytes);
        if (!buf) {
            out->status = -3;
            return -3;
        }
        break;
    }

    default:
        out->status = -2;
        return -2;
    }

    if (is_udma && !siren_udma_is_ready()) {
        if (heap_alloc) free(heap_alloc);
        out->status = -5;
        return -5;
    }

    uint32_t n_vecs = n_bytes >> 7;
    siren_bench_mem_job_t job;
    siren_memset_zero(&job, sizeof(job));
    job.buf = buf;
    job.n_bytes = n_bytes;
    job.access_mode = in->access_mode;

    /* Untimed warmup */
    for (uint32_t w = 0u; w < in->warmup_iters; w++) {
        siren_parallel_for(n_vecs, siren_bench_mem_worker, &job);
    }

    for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
        job.thr_sum[t] = 0u;
        job.thr_rc[t] = 0;
    }

    uint64_t t0 = siren_qtimer_now();
    uint64_t checksum = 0u;
    int32_t rc = 0;
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(n_vecs, siren_bench_mem_worker, &job);
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
            if (job.thr_rc[t] != 0) rc = job.thr_rc[t];
            checksum ^= job.thr_sum[t] + (uint64_t)it;
        }
        if (rc != 0) break;
    }
    uint64_t t1 = siren_qtimer_now();

    if (rc == 0 &&
        (in->access_mode == SIREN_BENCH_ACCESS_HVX_WRITE ||
         in->access_mode == SIREN_BENCH_ACCESS_UDMA_V2D_CACHE ||
         in->access_mode == SIREN_BENCH_ACCESS_UDMA_V2D_BYPASS) &&
        (in->buf_source == SIREN_BENCH_SRC_VA || in->buf_source == SIREN_BENCH_SRC_INLINE_BUF)) {
        siren_dcache_clean_range(buf, n_bytes);
    }

    if (heap_alloc) {
        free(heap_alloc);
    }

    out->status = rc;
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    out->total_bytes = (uint64_t)n_bytes * (uint64_t)iters;
    out->checksum = checksum;
    return rc;
}

#endif /* SIREN_DSP_BENCH_INC */
