/* SPDX-License-Identifier: MIT
 * Clean-room Hexagon power voting (HAP_power.h types 3, 2, 12, 13/14 ONLY — NEVER 1 or 6!),
 * unified compute_resource_* VTCM+HMX acquisition, persistent 4-thread HVX worker pool,
 * syncht barriers, and SIREN_JOB_HVX_SETTLE warmup.
 * Adapted from Roar snapshot roar_workers.inc (MIT).
 * Also supports x86_64 host-sim with real pthreads and 8 MiB 4096 B-aligned host VTCM.
 */
#ifndef SIREN_DSP_WORKERS_INC
#define SIREN_DSP_WORKERS_INC

#define SIREN_HVX_IDLE_SETTLE_TICKS 1920u /* 100 us at 19.2 MHz */

typedef void (*siren_par_fn_t)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg);

enum {
    SIREN_JOB_NONE       = 0u,
    SIREN_JOB_HVX_SETTLE = 1u,
    SIREN_JOB_PAR_FOR    = 2u,
};

typedef struct {
    volatile uint32_t epoch;
    volatile uint32_t stop;
    volatile uint32_t job_kind;
    uint32_t          total;
    uint32_t          n_threads;
    siren_par_fn_t    fn;
    void             *arg;
    volatile uint32_t done[SIREN_MAX_WORKERS] __attribute__((aligned(64)));
    volatile uint32_t settle_sink[SIREN_MAX_WORKERS];
} siren_worker_pool_t;

static siren_worker_pool_t g_pool __attribute__((aligned(64)));

static inline void siren_thread_handoff_sync(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static void siren_hvx_settle_touch(uint32_t tid) {
    if (tid >= SIREN_MAX_WORKERS) return;
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector a = Q6_V_vsplat_R((int32_t)(tid + 1u));
    HVX_Vector b = Q6_Vw_vadd_VwVw(z, a);
    uint8_t *slot = siren_vtcm_ptr_checked(VTCM_THR_OUT_OFF + tid * 128u, 128u);
    if (slot) {
        *((HVX_Vector *)slot) = b;
        g_pool.settle_sink[tid] = *(const volatile uint32_t *)slot;
    }
}

static void siren_fill_f16_lut(void) {
    float *lut = (float *)(void *)siren_vtcm_ptr_checked(VTCM_F16_LUT_OFF, VTCM_F16_LUT_BYTES);
    if (!lut) return;
    for (uint32_t i = 0u; i < 65536u; i++) {
        lut[i] = siren_f16_to_f32_ieee((uint16_t)i);
    }
}

static void siren_init_hmx_bias_tile(void) {
    uint8_t *pool = siren_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || siren_vtcm_bytes() < VTCM_HMX_POOL_OFF + 2048u) return;
    uint32_t *bias = (uint32_t *)(void *)pool;
    for (uint32_t i = 0u; i < 32u; i++) {
        bias[i] = 0x3c00u; /* FP16 1.0 scale, 0.0 bias */
    }
    for (uint32_t i = 32u; i < 512u; i++) {
        bias[i] = 0u;
    }
}

static void siren_exec_worker_job(uint32_t tid, uint32_t kind) {
    if (kind == SIREN_JOB_HVX_SETTLE) {
        siren_hvx_settle_touch(tid);
    } else if (kind == SIREN_JOB_PAR_FOR && g_pool.fn) {
        uint32_t n = g_pool.n_threads;
        uint32_t total = g_pool.total;
        uint32_t start = (uint32_t)(((uint64_t)total * tid) / n);
        uint32_t end   = (uint32_t)(((uint64_t)total * (tid + 1u)) / n);
        if (start < end) {
            g_pool.fn(tid, n, start, end, g_pool.arg);
        }
    }
}

#ifdef __hexagon__
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include <HAP_power.h>
#include <qurt_hvx.h>
#include <qurt_thread.h>

static uint8_t g_worker_stacks[SIREN_MAX_WORKERS][32768] __attribute__((aligned(128)));
static qurt_thread_t g_worker_tids[SIREN_MAX_WORKERS];
static int g_worker_started[SIREN_MAX_WORKERS];
static volatile int g_worker_hvx_ok[SIREN_MAX_WORKERS];

static uint64_t siren_qtimer_now(void) {
    return HAP_perf_get_qtimer_count();
}

static uint32_t siren_qtimer_us(uint64_t dt_ticks) {
    return (uint32_t)HAP_perf_qtimer_count_to_us(dt_ticks);
}

static void siren_pause_spin(void) {
    __asm__ volatile("pause(#32)" ::: "memory");
}

static void siren_worker_entry(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    int hvx_locked = (qurt_hvx_lock(QURT_HVX_MODE_128B) == 0);
    __atomic_store_n(&g_worker_hvx_ok[tid], hvx_locked ? 1 : -1, __ATOMIC_RELEASE);
    uint32_t last_epoch = 0u;

    for (;;) {
        uint32_t ep = __atomic_load_n(&g_pool.epoch, __ATOMIC_ACQUIRE);
        if (ep != last_epoch) {
            siren_thread_handoff_sync();
            last_epoch = ep;
            if (__atomic_load_n(&g_pool.stop, __ATOMIC_RELAXED)) {
                break;
            }
            if (hvx_locked) {
                siren_exec_worker_job(tid, g_pool.job_kind);
            }
            siren_thread_handoff_sync();
            __atomic_store_n(&g_pool.done[tid], ep, __ATOMIC_RELEASE);
        } else {
            if (__atomic_load_n(&g_pool.stop, __ATOMIC_RELAXED)) {
                break;
            }
            siren_pause_spin();
        }
    }

    if (hvx_locked) {
        (void)qurt_hvx_unlock();
    }
    qurt_thread_exit(0);
}

static void siren_dispatch_pool(uint32_t kind, uint32_t total, siren_par_fn_t fn, void *arg) {
    uint32_t n = g_ctx.n_threads;
    if (n == 0u) n = 1u;
    if (n > SIREN_MAX_WORKERS) n = SIREN_MAX_WORKERS;

    if (n == 1u) {
        g_pool.job_kind  = kind;
        g_pool.total     = total;
        g_pool.n_threads = 1u;
        g_pool.fn        = fn;
        g_pool.arg       = arg;
        siren_exec_worker_job(0u, kind);
        return;
    }

    g_pool.job_kind  = kind;
    g_pool.total     = total;
    g_pool.n_threads = n;
    g_pool.fn        = fn;
    g_pool.arg       = arg;
    siren_thread_handoff_sync();

    uint32_t next_ep = g_pool.epoch + 1u;
    if (next_ep == 0u) next_ep = 1u;
    __atomic_store_n(&g_pool.epoch, next_ep, __ATOMIC_RELEASE);
    siren_thread_handoff_sync();

    siren_exec_worker_job(0u, kind);

    for (uint32_t t = 1u; t < n; t++) {
        while (__atomic_load_n(&g_pool.done[t], __ATOMIC_ACQUIRE) != next_ep) {
            __asm__ volatile("pause(#16)" ::: "memory");
        }
    }
    siren_thread_handoff_sync();
}

static int siren_hvx_enter(void) {
    if (!g_ctx.hvx_master_locked) {
        if (qurt_hvx_lock(QURT_HVX_MODE_128B) != 0) {
            return -6;
        }
        g_ctx.hvx_master_locked = 1;
    }
    for (uint32_t t = 1u; t < g_ctx.n_threads; t++) {
        if (g_worker_started[t]) {
            int st;
            while ((st = __atomic_load_n(&g_worker_hvx_ok[t], __ATOMIC_ACQUIRE)) == 0) {
                siren_pause_spin();
            }
            if (st < 0) {
                (void)qurt_hvx_unlock();
                g_ctx.hvx_master_locked = 0;
                return -6;
            }
        }
    }
    uint64_t now = siren_qtimer_now();
    if (g_ctx.last_hvx_end == 0u || (now - g_ctx.last_hvx_end) > SIREN_HVX_IDLE_SETTLE_TICKS) {
        siren_dispatch_pool(SIREN_JOB_HVX_SETTLE, 0u, NULL, NULL);
    }
    return 0;
}

static void siren_hvx_leave(void) {
    g_ctx.last_hvx_end = siren_qtimer_now();
    if (g_ctx.hvx_master_locked) {
        (void)qurt_hvx_unlock();
        g_ctx.hvx_master_locked = 0;
    }
}

static void siren_hmx_enter(void) {
    if (g_ctx.hmx_ok && !g_ctx.hmx_locked && g_ctx.compute_res_ctx != 0u) {
        if (HAP_compute_res_hmx_lock(g_ctx.compute_res_ctx) == 0) {
            g_ctx.hmx_locked = 1;
            siren_init_hmx_bias_tile();
        }
    }
}

static void siren_hmx_leave(void) {
    if (g_ctx.hmx_locked && g_ctx.compute_res_ctx != 0u) {
        (void)HAP_compute_res_hmx_unlock(g_ctx.compute_res_ctx);
        g_ctx.hmx_locked = 0;
    }
}

static void siren_parallel_for(uint32_t total, siren_par_fn_t fn, void *arg) {
    if (total == 0u || !fn) return;
    siren_dispatch_pool(SIREN_JOB_PAR_FOR, total, fn, arg);
}

/* Clean-room HAP_power.h votes ONLY: types 3, 2, 12, 13/14 (NEVER types 1 or 6!) */
static uint32_t siren_power_up_clean(int want_hmx) {
    uint32_t mask = 0u;
    void *pctx = (void *)&g_ctx;
    HAP_power_request_t req;

    /* 1. apptype = HAP_POWER_COMPUTE_CLIENT_CLASS (type 3) */
    siren_memset_zero(&req, sizeof(req));
    req.type    = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if (HAP_power_set(pctx, &req) == 0) mask |= (1u << 0);

    /* 2. DCVS v3 BURST (type 12): dcvs_enable=0, bus/core MAX, sleep_disable=1 */
    siren_memset_zero(&req, sizeof(req));
    req.type                              = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable           = 1u;
    req.dcvs_v3.dcvs_enable               = 0u;
    req.dcvs_v3.set_bus_params            = 1u;
    req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params           = 1u;
    req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable         = 1u;
    req.dcvs_v3.sleep_disable             = 1u;
    if (HAP_power_set(pctx, &req) == 0) mask |= (1u << 2);

    /* 3. HVX power up (type 2) */
    siren_memset_zero(&req, sizeof(req));
    req.type         = HAP_power_set_HVX;
    req.hvx.power_up = 1u;
    if (HAP_power_set(pctx, &req) == 0) mask |= (1u << 1);

    /* 4. HMX power up + clock (type 14 on v75+, fallback type 13) */
    if (want_hmx) {
        int hmx_pwr_ok = 0;
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 75)
        siren_memset_zero(&req, sizeof(req));
        req.type                 = HAP_power_set_HMX_v2;
        req.hmx_v2.set_power     = 1u;
        req.hmx_v2.power_up      = 1u;
        req.hmx_v2.set_clock     = 1u;
        req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
        if (HAP_power_set(pctx, &req) == 0) {
            hmx_pwr_ok = 1;
            mask |= (1u << 4);
        }
#endif
        if (!hmx_pwr_ok) {
            siren_memset_zero(&req, sizeof(req));
            req.type         = HAP_power_set_HMX;
            req.hmx.power_up = 1u;
            if (HAP_power_set(pctx, &req) == 0) hmx_pwr_ok = 1;
        }
        if (hmx_pwr_ok) mask |= (1u << 3);
    }

    return mask;
}

static void siren_power_down_clean(void) {
    void *pctx = (void *)&g_ctx;
    HAP_power_request_t req;
    if (g_ctx.pwr_mask & (1u << 3)) {
        if (g_ctx.pwr_mask & (1u << 4)) {
            siren_memset_zero(&req, sizeof(req));
            req.type             = HAP_power_set_HMX_v2;
            req.hmx_v2.set_power = 1u;
            req.hmx_v2.power_up  = 0u;
            (void)HAP_power_set(pctx, &req);
        } else {
            siren_memset_zero(&req, sizeof(req));
            req.type         = HAP_power_set_HMX;
            req.hmx.power_up = 0u;
            (void)HAP_power_set(pctx, &req);
        }
    }
    if (g_ctx.pwr_mask & (1u << 1)) {
        siren_memset_zero(&req, sizeof(req));
        req.type         = HAP_power_set_HVX;
        req.hvx.power_up = 0u;
        (void)HAP_power_set(pctx, &req);
    }
    g_ctx.pwr_mask = 0u;
}

static void siren_op_probe(SirenDspProbeOut *out) {
    siren_memset_zero(out, sizeof(*out));
    out->magic    = SIREN_DSP_MAGIC;
    out->wire_ver = SIREN_DSP_WIRE_VER;
#ifdef __HVX_ARCH__
    out->dsp_arch = (uint32_t)__HVX_ARCH__;
#else
    out->dsp_arch = 75u;
#endif
    unsigned total = 0u, avail = 0u;
    compute_res_vtcm_page_t max_page, avail_page;
    siren_memset_zero(&max_page, sizeof(max_page));
    siren_memset_zero(&avail_page, sizeof(avail_page));
    if (HAP_compute_res_query_VTCM(0u, &total, &max_page, &avail, &avail_page) == 0) {
        out->vtcm_total_bytes = total;
        out->vtcm_avail_bytes = avail;
    }
    int units = qurt_hvx_get_units();
    out->hvx_units = (units > 0) ? (uint32_t)units : 4u;
    qurt_sysenv_max_hthreads_t mh;
    siren_memset_zero(&mh, sizeof(mh));
    if (qurt_sysenv_get_max_hw_threads(&mh) == 0 && mh.max_hthreads > 0u) {
        out->max_hthreads = mh.max_hthreads;
    } else {
        out->max_hthreads = SIREN_MAX_WORKERS;
    }
#ifdef __HMX__
    out->hmx_compiled = 1u;
#else
    out->hmx_compiled = 0u;
#endif
}

static void siren_op_shutdown(void) {
    if (!g_ctx.initialized) return;

    __atomic_store_n(&g_pool.stop, 1u, __ATOMIC_RELEASE);
    uint32_t next_ep = g_pool.epoch + 1u;
    if (next_ep == 0u) next_ep = 1u;
    __atomic_store_n(&g_pool.epoch, next_ep, __ATOMIC_RELEASE);
    siren_thread_handoff_sync();

    for (uint32_t t = 1u; t < g_ctx.n_threads; t++) {
        if (g_worker_started[t]) {
            int st = 0;
            (void)qurt_thread_join(g_worker_tids[t], &st);
            g_worker_started[t] = 0;
        }
    }
    g_pool.stop = 0u;

    if (g_ctx.hvx_master_locked) {
        (void)qurt_hvx_unlock();
        g_ctx.hvx_master_locked = 0;
    }

    if (g_ctx.hmx_locked && g_ctx.compute_res_ctx != 0u) {
        (void)HAP_compute_res_hmx_unlock(g_ctx.compute_res_ctx);
        g_ctx.hmx_locked = 0;
    }

    if (g_ctx.compute_res_ctx != 0u) {
        (void)HAP_compute_res_release(g_ctx.compute_res_ctx);
        g_ctx.compute_res_ctx = 0u;
    }

    siren_power_down_clean();
    siren_dcache_ro_clear_all();
    siren_memset_zero(&g_ctx, sizeof(g_ctx));
}

static int32_t siren_op_init(const SirenDspInitIn *in, SirenDspInitOut *out) {
    siren_memset_zero(out, sizeof(*out));
    if (g_ctx.initialized) {
        siren_op_shutdown();
    }
    siren_dcache_ro_clear_all();

    uint32_t req_vtcm = (in && in->req_vtcm_bytes) ? in->req_vtcm_bytes : VTCM_TOTAL_BYTES;
    if (req_vtcm > VTCM_TOTAL_BYTES) req_vtcm = VTCM_TOTAL_BYTES;
    int want_hmx = (in == NULL) ? 1 : ((in->hmx_flags & SIREN_INIT_HMX_ENABLE) != 0u);
    uint32_t min_vtcm = want_hmx
        ? req_vtcm
        : ((req_vtcm >= VTCM_HMX_POOL_OFF) ? VTCM_HMX_POOL_OFF : req_vtcm);
    int disable_attn = (in != NULL) && ((in->hmx_flags & SIREN_INIT_HMX_DISABLE_ATTN) != 0u);
    uint32_t udma_mode = in ? in->udma_mode : 1u;

    g_ctx.pwr_mask = siren_power_up_clean(want_hmx);
    out->pwr_mask  = g_ctx.pwr_mask;

    compute_res_attr_t attr;
    unsigned rctx = 0u;
    int got_hmx = 0;
    uint32_t hmx_step = 0u;
    int32_t hmx_rc = 0;

    if (want_hmx) {
        if (!(g_ctx.pwr_mask & (1u << 3))) {
            siren_power_down_clean();
            out->status   = -4;
            out->hmx_step = 5u;
            out->hmx_rc   = -1;
            return 0;
        }
        siren_memset_zero(&attr, sizeof(attr));
        if (HAP_compute_res_attr_init(&attr) != 0 ||
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, req_vtcm, min_vtcm, 1u) != 0 ||
            HAP_compute_res_attr_set_hmx_param(&attr, 1) != 0) {
            siren_power_down_clean();
            out->status   = -4;
            out->hmx_step = 6u;
            out->hmx_rc   = -1;
            return 0;
        }
        rctx = HAP_compute_res_acquire(&attr, 100000u);
        if (rctx == 0u) {
            /* Do NOT fall through to VTCM-only acquire when HMX was requested. */
            siren_power_down_clean();
            out->status   = 1; /* busy / retry */
            out->hmx_step = 8u;
            out->hmx_rc   = -1;
            return 0;
        }
        got_hmx = 1;
    } else {
        hmx_step = 1u;
        siren_memset_zero(&attr, sizeof(attr));
        if (HAP_compute_res_attr_init(&attr) != 0 ||
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, req_vtcm, min_vtcm, 1u) != 0) {
            siren_power_down_clean();
            out->status = -2;
            return -2;
        }
        rctx = HAP_compute_res_acquire(&attr, 100000u);
        if (rctx == 0u) {
            siren_power_down_clean();
            out->status = 1; /* busy / retry */
            return 0;
        }
    }

    void *vtcm_ptr = NULL;
    unsigned vtcm_sz = 0u;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &vtcm_sz) != 0 || !vtcm_ptr) {
        (void)HAP_compute_res_release(rctx);
        siren_power_down_clean();
        out->status = -3;
        return -3;
    }

    g_ctx.compute_res_ctx = rctx;
    g_ctx.vtcm_base       = (uint8_t *)vtcm_ptr;
    g_ctx.vtcm_bytes      = vtcm_sz;
    g_ctx.udma_mode       = udma_mode;
    g_ctx.hmx_step        = hmx_step;
    g_ctx.hmx_rc          = hmx_rc;
    g_ctx.hmx_attn_ok     = disable_attn ? 0 : 1;

    if (got_hmx) {
        int lrc = HAP_compute_res_hmx_lock(rctx);
        if (lrc == 0) {
            siren_init_hmx_bias_tile();
            (void)HAP_compute_res_hmx_unlock(rctx);
            g_ctx.hmx_locked = 0;
            g_ctx.hmx_ok     = 1;
            g_ctx.hmx_step   = 0u;
            g_ctx.hmx_rc     = 0;
        } else {
            (void)HAP_compute_res_release(rctx);
            g_ctx.compute_res_ctx = 0u;
            g_ctx.vtcm_base       = NULL;
            g_ctx.vtcm_bytes      = 0u;
            g_ctx.hmx_ok          = 0;
            siren_power_down_clean();
            out->status     = 1; /* busy / retry */
            out->vtcm_bytes = vtcm_sz;
            out->hmx_step   = 8u;
            out->hmx_rc     = lrc;
            return 0;
        }
    }

    siren_fill_f16_lut();

    uint32_t max_hw = SIREN_MAX_WORKERS;
    qurt_sysenv_max_hthreads_t mh;
    if (qurt_sysenv_get_max_hw_threads(&mh) == 0 && mh.max_hthreads > 0u) {
        max_hw = mh.max_hthreads;
    }
    uint32_t req_thr = (in && in->req_threads) ? in->req_threads : SIREN_MAX_WORKERS;
    if (req_thr > SIREN_MAX_WORKERS) req_thr = SIREN_MAX_WORKERS;
    if (req_thr > max_hw) req_thr = max_hw;
    if (req_thr == 0u) req_thr = 1u;

    int caller_prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (caller_prio < 1 || caller_prio > 250) caller_prio = 192;

    siren_memset_zero(&g_pool, sizeof(g_pool));
    g_ctx.n_threads = 1u;
    for (uint32_t t = 1u; t < SIREN_MAX_WORKERS; t++) {
        __atomic_store_n(&g_worker_hvx_ok[t], 0, __ATOMIC_RELAXED);
    }
    for (uint32_t t = 1u; t < req_thr; t++) {
        qurt_thread_attr_t tattr;
        qurt_thread_attr_init(&tattr);
        qurt_thread_attr_set_name(&tattr, "siren_hvx");
        qurt_thread_attr_set_stack_addr(&tattr, g_worker_stacks[t]);
        qurt_thread_attr_set_stack_size(&tattr, sizeof(g_worker_stacks[t]));
        qurt_thread_attr_set_priority(&tattr, caller_prio);
        if (qurt_thread_create(&g_worker_tids[t], &tattr, siren_worker_entry, (void *)(uintptr_t)t) == 0) {
            g_worker_started[t] = 1;
            g_ctx.n_threads++;
        } else {
            break;
        }
    }

    /* UDMA self-probe: 4 KiB DDR -> VTCM -> DDR roundtrip */
    if (udma_mode != 0u && g_ctx.vtcm_bytes >= VTCM_UDMA_BUF_OFF + SIREN_UDMA_SLOT_BYTES) {
        static uint8_t probe_src[4096] __attribute__((aligned(128)));
        static uint8_t probe_dst[4096] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 4096u; i++) {
            probe_src[i] = (uint8_t)((i * 37u + 13u) & 0xffu);
            probe_dst[i] = 0u;
        }
        int32_t urc = siren_hvx_enter();
        if (urc == 0) {
            urc = siren_udma_copy_test(probe_src, probe_dst, 4096u);
            siren_hvx_leave();
        }
        int match = (urc == 0);
        if (match) {
            for (uint32_t i = 0u; i < 4096u; i++) {
                if (probe_src[i] != probe_dst[i]) {
                    match = 0;
                    urc = -20;
                    break;
                }
            }
        }
        g_ctx.udma_ok = match ? 1 : 0;
        g_ctx.udma_rc = urc;
    } else {
        g_ctx.udma_ok = 0;
        g_ctx.udma_rc = 0;
    }

    g_ctx.initialized = 1;

    out->status     = 0;
    out->vtcm_bytes = g_ctx.vtcm_bytes;
    out->n_threads  = g_ctx.n_threads;
    out->udma_ok    = (uint32_t)g_ctx.udma_ok;
    out->udma_rc    = g_ctx.udma_rc;
    out->hmx_ok     = (uint32_t)g_ctx.hmx_ok;
    out->hmx_step   = g_ctx.hmx_step;
    out->hmx_rc     = g_ctx.hmx_rc;
    return 0;
}

#else /* !defined(__hexagon__) — x86_64 host-sim with real pthreads */

#include <pthread.h>
#include <stdlib.h>
#include <time.h>

static pthread_t g_host_threads[SIREN_MAX_WORKERS];
static int       g_host_started[SIREN_MAX_WORKERS];
static pthread_mutex_t g_host_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_host_cv = PTHREAD_COND_INITIALIZER;

static uint64_t siren_qtimer_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint32_t siren_qtimer_us(uint64_t dt_ticks) {
    return (uint32_t)(dt_ticks / 1000ull);
}

static void *siren_host_worker_entry(void *arg) {
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint32_t last_epoch = 0u;
    for (;;) {
        pthread_mutex_lock(&g_host_mu);
        while (g_pool.epoch == last_epoch && !g_pool.stop) {
            pthread_cond_wait(&g_host_cv, &g_host_mu);
        }
        if (g_pool.stop) {
            pthread_mutex_unlock(&g_host_mu);
            break;
        }
        uint32_t ep = g_pool.epoch;
        uint32_t kind = g_pool.job_kind;
        pthread_mutex_unlock(&g_host_mu);

        last_epoch = ep;
        siren_exec_worker_job(tid, kind);

        pthread_mutex_lock(&g_host_mu);
        g_pool.done[tid] = ep;
        pthread_cond_broadcast(&g_host_cv);
        pthread_mutex_unlock(&g_host_mu);
    }
    return NULL;
}

static void siren_dispatch_pool(uint32_t kind, uint32_t total, siren_par_fn_t fn, void *arg) {
    uint32_t n = g_ctx.n_threads;
    if (n == 0u) n = 1u;
    if (n > SIREN_MAX_WORKERS) n = SIREN_MAX_WORKERS;

    if (n == 1u) {
        g_pool.job_kind  = kind;
        g_pool.total     = total;
        g_pool.n_threads = 1u;
        g_pool.fn        = fn;
        g_pool.arg       = arg;
        siren_exec_worker_job(0u, kind);
        return;
    }

    pthread_mutex_lock(&g_host_mu);
    g_pool.job_kind  = kind;
    g_pool.total     = total;
    g_pool.n_threads = n;
    g_pool.fn        = fn;
    g_pool.arg       = arg;
    uint32_t next_ep = g_pool.epoch + 1u;
    if (next_ep == 0u) next_ep = 1u;
    g_pool.epoch = next_ep;
    pthread_cond_broadcast(&g_host_cv);
    pthread_mutex_unlock(&g_host_mu);

    siren_exec_worker_job(0u, kind);

    pthread_mutex_lock(&g_host_mu);
    for (uint32_t t = 1u; t < n; t++) {
        while (g_pool.done[t] != next_ep) {
            pthread_cond_wait(&g_host_cv, &g_host_mu);
        }
    }
    pthread_mutex_unlock(&g_host_mu);
}

static int siren_hvx_enter(void) {
    siren_dispatch_pool(SIREN_JOB_HVX_SETTLE, 0u, NULL, NULL);
    return 0;
}

static void siren_hvx_leave(void) {
    g_ctx.last_hvx_end = siren_qtimer_now();
}

static void siren_hmx_enter(void) {
    if (g_ctx.hmx_ok) {
        siren_init_hmx_bias_tile();
    }
}

static void siren_hmx_leave(void) {
}

static void siren_parallel_for(uint32_t total, siren_par_fn_t fn, void *arg) {
    if (total == 0u || !fn) return;
    siren_dispatch_pool(SIREN_JOB_PAR_FOR, total, fn, arg);
}

static void siren_op_probe(SirenDspProbeOut *out) {
    siren_memset_zero(out, sizeof(*out));
    out->magic            = SIREN_DSP_MAGIC;
    out->wire_ver         = SIREN_DSP_WIRE_VER;
    out->dsp_arch         = 75u;
    out->vtcm_total_bytes = VTCM_TOTAL_BYTES;
    out->vtcm_avail_bytes = VTCM_TOTAL_BYTES;
    out->hvx_units        = SIREN_MAX_WORKERS;
    out->max_hthreads     = SIREN_MAX_WORKERS;
#ifdef SIREN_HMX_HOST_SIM
    out->hmx_compiled     = 1u;
#else
    out->hmx_compiled     = 0u;
#endif
}

static void siren_op_shutdown(void) {
    if (!g_ctx.initialized) return;

    pthread_mutex_lock(&g_host_mu);
    g_pool.stop = 1u;
    pthread_cond_broadcast(&g_host_cv);
    pthread_mutex_unlock(&g_host_mu);

    for (uint32_t t = 1u; t < g_ctx.n_threads; t++) {
        if (g_host_started[t]) {
            pthread_join(g_host_threads[t], NULL);
            g_host_started[t] = 0;
        }
    }
    g_pool.stop = 0u;

    if (g_ctx.vtcm_base) {
        free(g_ctx.vtcm_base);
    }
    siren_dcache_ro_clear_all();
    siren_memset_zero(&g_ctx, sizeof(g_ctx));
}

static int32_t siren_op_init(const SirenDspInitIn *in, SirenDspInitOut *out) {
    siren_memset_zero(out, sizeof(*out));
    if (g_ctx.initialized) {
        siren_op_shutdown();
    }
    siren_dcache_ro_clear_all();

    void *vtcm = NULL;
    if (posix_memalign(&vtcm, 4096u, VTCM_TOTAL_BYTES) != 0 || !vtcm) {
        out->status = -1;
        return -1;
    }
    siren_memset_zero(vtcm, VTCM_TOTAL_BYTES);

    g_ctx.vtcm_base  = (uint8_t *)vtcm;
    g_ctx.vtcm_bytes = VTCM_TOTAL_BYTES;
    g_ctx.udma_mode  = in ? in->udma_mode : 1u;
    g_ctx.pwr_mask   = 0x0fu;

    int want_hmx = (in == NULL) ? 1 : ((in->hmx_flags & SIREN_INIT_HMX_ENABLE) != 0u);
    int disable_attn = (in != NULL) && ((in->hmx_flags & SIREN_INIT_HMX_DISABLE_ATTN) != 0u);
#ifdef SIREN_HMX_HOST_SIM
    g_ctx.hmx_ok      = want_hmx ? 1 : 0;
    g_ctx.hmx_attn_ok = disable_attn ? 0 : 1;
    g_ctx.hmx_step    = want_hmx ? 0u : 1u;
#else
    (void)want_hmx; (void)disable_attn;
    g_ctx.hmx_ok      = 0;
    g_ctx.hmx_attn_ok = 0;
    g_ctx.hmx_step    = 2u;
#endif

    siren_fill_f16_lut();
    siren_init_hmx_bias_tile();

    uint32_t req_thr = (in && in->req_threads) ? in->req_threads : SIREN_MAX_WORKERS;
    if (req_thr > SIREN_MAX_WORKERS) req_thr = SIREN_MAX_WORKERS;
    if (req_thr == 0u) req_thr = 1u;

    siren_memset_zero(&g_pool, sizeof(g_pool));
    g_ctx.n_threads = 1u;
    for (uint32_t t = 1u; t < req_thr; t++) {
        if (pthread_create(&g_host_threads[t], NULL, siren_host_worker_entry, (void *)(uintptr_t)t) == 0) {
            g_host_started[t] = 1;
            g_ctx.n_threads++;
        }
    }

#ifdef SIREN_HOST_UDMA_EMU
    if (g_ctx.udma_mode != 0u) {
        uint8_t src[4096], dst[4096];
        for (uint32_t i = 0u; i < 4096u; i++) {
            src[i] = (uint8_t)((i * 37u + 13u) & 0xffu);
            dst[i] = 0u;
        }
        int32_t urc = siren_udma_copy_test(src, dst, 4096u);
        g_ctx.udma_ok = (urc == 0 && memcmp(src, dst, 4096u) == 0) ? 1 : 0;
        g_ctx.udma_rc = urc;
    }
#else
    g_ctx.udma_ok = 0;
    g_ctx.udma_rc = 0;
#endif

    g_ctx.initialized = 1;

    out->status     = 0;
    out->vtcm_bytes = g_ctx.vtcm_bytes;
    out->n_threads  = g_ctx.n_threads;
    out->pwr_mask   = g_ctx.pwr_mask;
    out->udma_ok    = (uint32_t)g_ctx.udma_ok;
    out->udma_rc    = g_ctx.udma_rc;
    out->hmx_ok     = (uint32_t)g_ctx.hmx_ok;
    out->hmx_step   = g_ctx.hmx_step;
    out->hmx_rc     = g_ctx.hmx_rc;
    return 0;
}

#endif /* __hexagon__ */

#endif /* SIREN_DSP_WORKERS_INC */
