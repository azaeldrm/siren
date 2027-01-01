/* SPDX-License-Identifier: MIT
 * Clean-room buffer-list-driven 64-byte-line L1D/L2 cache coherency for siren Hexagon DSP.
 *
 * Uses ONLY dccleaninva + syncht (zero firmware cache APIs, zero malloc).
 * Supports sorted disjoint interval coalescing, overflow flush without bridging unmapped
 * holes, 4-thread parallel flush for >= 4 KiB, immutable RO weight slab tracking, and
 * central op I/O range collection covering every SIREN_OP_* opcode (1..20).
 */
#ifndef SIREN_DSP_DCACHE_INC
#define SIREN_DSP_DCACHE_INC

#define SIREN_DCACHE_LINE_SIZE     64u
#define SIREN_DCACHE_LINE_MASK     ((uintptr_t)(SIREN_DCACHE_LINE_SIZE - 1u))
#define SIREN_DCACHE_SET_CAP       64u
#define SIREN_DCACHE_RO_CAP        SIREN_DSP_MAX_SLABS
#define SIREN_DCACHE_PAR_THRESHOLD 4096u
#define SIREN_DCACHE_BLOCK_BYTES   512u

/* Overflow-safe outward alignment to 64-byte cache-line boundaries. */
static inline int siren_dcache_align_outward(uintptr_t addr, size_t bytes, uintptr_t *s_out, uintptr_t *e_out) {
    if (bytes == 0u) return 0;
    uintptr_t s = addr & ~SIREN_DCACHE_LINE_MASK;
    uintptr_t raw_end = (bytes > UINTPTR_MAX - addr) ? UINTPTR_MAX : (addr + bytes);
    uintptr_t max_aligned = UINTPTR_MAX & ~SIREN_DCACHE_LINE_MASK;
    uintptr_t e = (raw_end > max_aligned) ? max_aligned : ((raw_end + SIREN_DCACHE_LINE_MASK) & ~SIREN_DCACHE_LINE_MASK);
    if (e <= s) return 0;
    *s_out = s;
    *e_out = e;
    return 1;
}

/* Overflow-safe inward alignment to 64-byte cache-line boundaries (full lines only). */
static inline int siren_dcache_align_inward(uintptr_t addr, size_t bytes, uintptr_t *s_out, uintptr_t *e_out) {
    if (bytes < SIREN_DCACHE_LINE_SIZE) return 0;
    uintptr_t max_aligned = UINTPTR_MAX & ~SIREN_DCACHE_LINE_MASK;
    if (addr > max_aligned) return 0;
    uintptr_t s = (addr + SIREN_DCACHE_LINE_MASK) & ~SIREN_DCACHE_LINE_MASK;
    uintptr_t raw_end = (bytes > UINTPTR_MAX - addr) ? UINTPTR_MAX : (addr + bytes);
    uintptr_t e = raw_end & ~SIREN_DCACHE_LINE_MASK;
    if (e <= s) return 0;
    *s_out = s;
    *e_out = e;
    return 1;
}

/* Safe u64 multiplication/addition helpers for untrusted op shapes. */
static inline int siren_dcache_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static inline int siren_dcache_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
}

typedef struct {
    uintptr_t start;
    uintptr_t end;
} SirenDcacheRange;

/* Sorted, disjoint, non-adjacent 64B-aligned [start, end) range set. */
typedef struct {
    SirenDcacheRange items[SIREN_DCACHE_SET_CAP];
    uint32_t         len;
    uint32_t         cap;
    uint64_t         overflow_bytes;
} SirenDcacheSet;

typedef void (*siren_dcache_flush_cb_t)(const SirenDcacheSet *set, void *ctx);

static inline void siren_dcache_set_init(SirenDcacheSet *set, uint32_t cap) {
    if (cap > SIREN_DCACHE_SET_CAP) cap = SIREN_DCACHE_SET_CAP;
    set->len = 0u;
    set->cap = cap;
    set->overflow_bytes = 0u;
}

static inline uint64_t siren_dcache_set_total_bytes(const SirenDcacheSet *set) {
    uint64_t total = 0u;
    for (uint32_t i = 0u; i < set->len; i++) {
        total += (uint64_t)(set->items[i].end - set->items[i].start);
    }
    return total;
}

/* Insert an already-64B-aligned [s, e) range, coalescing overlaps and adjacency.
 * If full, invokes flush_cb(set, ctx) (if provided) and clears before inserting;
 * if flush_cb is NULL, drops the insert (used only for conservative hint sets). */
static inline int siren_dcache_set_insert_aligned(
    SirenDcacheSet *set,
    uintptr_t s,
    uintptr_t e,
    siren_dcache_flush_cb_t flush_cb,
    void *ctx) {
    if (e <= s) return 1;

    uint32_t first = 0u;
    while (first < set->len && set->items[first].end < s) {
        first++;
    }
    uint32_t last = first;
    while (last < set->len && set->items[last].start <= e) {
        if (set->items[last].start < s) s = set->items[last].start;
        if (set->items[last].end > e) e = set->items[last].end;
        last++;
    }

    if (last > first) {
        /* Replacing [first, last) with one merged range shrinks or preserves len. */
        set->items[first].start = s;
        set->items[first].end   = e;
        uint32_t removed = last - first - 1u;
        if (removed > 0u) {
            for (uint32_t i = last; i < set->len; i++) {
                set->items[i - removed] = set->items[i];
            }
            set->len -= removed;
        }
        return 1;
    }

    /* Disjoint insertion at index `first`. */
    if (set->len >= set->cap) {
        if (!flush_cb) {
            return 0;
        }
        set->overflow_bytes += siren_dcache_set_total_bytes(set);
        flush_cb(set, ctx);
        set->len = 0u;
        set->items[0].start = s;
        set->items[0].end   = e;
        set->len = 1u;
        return 1;
    }

    for (uint32_t i = set->len; i > first; i--) {
        set->items[i] = set->items[i - 1u];
    }
    set->items[first].start = s;
    set->items[first].end   = e;
    set->len++;
    return 1;
}

static inline int siren_dcache_set_add(
    SirenDcacheSet *set,
    uintptr_t addr,
    size_t bytes,
    siren_dcache_flush_cb_t flush_cb,
    void *ctx) {
    uintptr_t s, e;
    if (!siren_dcache_align_outward(addr, bytes, &s, &e)) return 1;
    return siren_dcache_set_insert_aligned(set, s, e, flush_cb, ctx);
}

/* Remove aligned [s, e) from a sorted disjoint set (may split an entry in two). */
static inline void siren_dcache_set_remove_aligned(SirenDcacheSet *set, uintptr_t s, uintptr_t e) {
    if (e <= s) return;
    uint32_t i = 0u;
    while (i < set->len && set->items[i].end <= s) {
        i++;
    }
    while (i < set->len && set->items[i].start < e) {
        uintptr_t is = set->items[i].start;
        uintptr_t ie = set->items[i].end;
        if (is < s && ie > e) {
            /* Split [is, ie) into [is, s) and [e, ie) if space permits; else keep left/right trimmed. */
            if (set->len < set->cap) {
                for (uint32_t k = set->len; k > i + 1u; k--) {
                    set->items[k] = set->items[k - 1u];
                }
                set->items[i].start = is;
                set->items[i].end   = s;
                set->items[i + 1u].start = e;
                set->items[i + 1u].end   = ie;
                set->len++;
            } else {
                /* RO table full: drop the entire overlapping entry (conservative for correctness). */
                for (uint32_t k = i + 1u; k < set->len; k++) {
                    set->items[k - 1u] = set->items[k];
                }
                set->len--;
                continue;
            }
            break;
        } else if (is < s) {
            set->items[i].end = s;
            i++;
        } else if (ie > e) {
            set->items[i].start = e;
            break;
        } else {
            for (uint32_t k = i + 1u; k < set->len; k++) {
                set->items[k - 1u] = set->items[k];
            }
            set->len--;
        }
    }
}

/* Remove any entry in `set` that overlaps [s, e) (defensive invalidation for RO slabs). */
static inline int siren_dcache_set_remove_overlapping(SirenDcacheSet *set, uintptr_t s, uintptr_t e) {
    if (e <= s) return 0;
    int removed = 0;
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < set->len; i++) {
        if (set->items[i].end > s && set->items[i].start < e) {
            removed = 1;
        } else {
            set->items[out++] = set->items[i];
        }
    }
    set->len = out;
    return removed;
}

/* Add [s, e) minus any sub-ranges covered by `cov1` and `cov2` into `dst`. */
static inline void siren_dcache_set_add_minus_one(
    SirenDcacheSet *dst,
    uintptr_t s,
    uintptr_t e,
    const SirenDcacheSet *cov,
    siren_dcache_flush_cb_t flush_cb,
    void *ctx) {
    if (e <= s) return;
    if (cov && cov->len > 0u) {
        for (uint32_t i = 0u; i < cov->len && s < e; i++) {
            uintptr_t cs = cov->items[i].start;
            uintptr_t ce = cov->items[i].end;
            if (ce <= s) continue;
            if (cs >= e) break;
            if (cs > s) {
                (void)siren_dcache_set_insert_aligned(dst, s, cs, flush_cb, ctx);
            }
            s = (ce >= e) ? e : ce;
        }
    }
    if (s < e) {
        (void)siren_dcache_set_insert_aligned(dst, s, e, flush_cb, ctx);
    }
}

static inline void siren_dcache_set_add_minus_two(
    SirenDcacheSet *dst,
    uintptr_t addr,
    size_t bytes,
    const SirenDcacheSet *cov1,
    const SirenDcacheSet *cov2,
    siren_dcache_flush_cb_t flush_cb,
    void *ctx) {
    uintptr_t s, e;
    if (!siren_dcache_align_outward(addr, bytes, &s, &e)) return;
    if (!cov1 || cov1->len == 0u) {
        siren_dcache_set_add_minus_one(dst, s, e, cov2, flush_cb, ctx);
        return;
    }
    for (uint32_t i = 0u; i < cov1->len && s < e; i++) {
        uintptr_t cs = cov1->items[i].start;
        uintptr_t ce = cov1->items[i].end;
        if (ce <= s) continue;
        if (cs >= e) break;
        if (cs > s) {
            siren_dcache_set_add_minus_one(dst, s, cs, cov2, flush_cb, ctx);
        }
        s = (ce >= e) ? e : ce;
    }
    if (s < e) {
        siren_dcache_set_add_minus_one(dst, s, e, cov2, flush_cb, ctx);
    }
}

/* ============================================================================
 * Host-Sim Cache Hook Registration (NEVER compiled under __hexagon__)
 * ============================================================================ */
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
typedef void (*siren_sim_dcache_cb_t)(uintptr_t start, size_t bytes);
typedef void (*siren_sim_access_cb_t)(uintptr_t addr, size_t bytes, int is_write, uint32_t op_idx, uint32_t op_code);

static siren_sim_dcache_cb_t g_sim_dcache_cb = NULL;
static siren_sim_access_cb_t g_sim_access_cb = NULL;

__attribute__((visibility("default")))
void siren_dsp_skel_set_sim_hooks(siren_sim_dcache_cb_t dcache_cb, siren_sim_access_cb_t access_cb) {
    g_sim_dcache_cb = dcache_cb;
    g_sim_access_cb = access_cb;
}

static inline void siren_sim_notify_dcache(uintptr_t start, size_t bytes) {
    if (g_sim_dcache_cb && bytes > 0u) {
        g_sim_dcache_cb(start, bytes);
    }
}

static inline void siren_sim_notify_access(
    uintptr_t addr, size_t bytes, int is_write, uint32_t op_idx, uint32_t op_code) {
    if (g_sim_access_cb && addr != 0u && bytes > 0u) {
        g_sim_access_cb(addr, bytes, is_write, op_idx, op_code);
    }
}
#endif /* SIREN_HMX_HOST_SIM */

/* ============================================================================
 * Runtime Flush Engine & RO Weight Slab Table
 * (Omitted when included standalone from dsp/test_rt.c)
 * ============================================================================ */
#ifndef SIREN_DCACHE_STANDALONE_TEST

static SirenDcacheSet g_ro_slabs = { .len = 0u, .cap = SIREN_DCACHE_RO_CAP, .overflow_bytes = 0u };

static inline void siren_dcache_syncht(void) {
#ifdef __hexagon__
    __asm__ volatile("syncht" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

/* Flush & invalidate an already-64B-aligned [s, e) range without trailing syncht. */
static inline void siren_dcache_clean_inval_lines(uintptr_t s, uintptr_t e) {
    if (e <= s) return;
#ifdef __hexagon__
    uintptr_t p = s;
    for (;;) {
        __asm__ volatile("dccleaninva(%0)" :: "r"(p) : "memory");
        if (e - p <= SIREN_DCACHE_LINE_SIZE) break;
        p += SIREN_DCACHE_LINE_SIZE;
    }
#elif defined(SIREN_HMX_HOST_SIM)
    siren_sim_notify_dcache(s, (size_t)(e - s));
#else
    (void)s; (void)e;
#endif
}

typedef struct {
    const SirenDcacheSet *set;
    uint32_t              cum_blocks[SIREN_DCACHE_SET_CAP + 1u];
} siren_dcache_par_job_t;

SIREN_NOINLINE static void siren_dcache_flush_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_dcache_par_job_t *j = (const siren_dcache_par_job_t *)arg;
    const SirenDcacheSet *set = j->set;
    uint32_t r = 0u;
    while (r < set->len && j->cum_blocks[r + 1u] <= start) {
        r++;
    }
    int did_any = 0;
    for (uint32_t blk = start; blk < end && r < set->len; ) {
        while (r < set->len && j->cum_blocks[r + 1u] <= blk) {
            r++;
        }
        if (r >= set->len) break;
        uint32_t r_start_blk = j->cum_blocks[r];
        uint32_t r_end_blk   = j->cum_blocks[r + 1u];
        uint32_t blk_hi      = (end < r_end_blk) ? end : r_end_blk;
        uintptr_t base       = set->items[r].start;
        uintptr_t rend       = set->items[r].end;
        size_t off_s         = (size_t)(blk - r_start_blk) * SIREN_DCACHE_BLOCK_BYTES;
        size_t off_e         = (size_t)(blk_hi - r_start_blk) * SIREN_DCACHE_BLOCK_BYTES;
        uintptr_t ss         = base + off_s;
        uintptr_t se         = (blk_hi == r_end_blk) ? rend : (base + off_e);
        if (se > ss) {
            siren_dcache_clean_inval_lines(ss, se);
            did_any = 1;
        }
        blk = blk_hi;
    }
    if (did_any) {
        siren_dcache_syncht();
    }
}

static uint64_t siren_dcache_flush_set(const SirenDcacheSet *set) {
    uint64_t total = siren_dcache_set_total_bytes(set);
    if (total == 0u) return 0u;
    int can_par = (total >= SIREN_DCACHE_PAR_THRESHOLD && g_ctx.initialized && g_ctx.n_threads > 1u);
#ifdef __hexagon__
    /* Only dispatch to worker threads after siren_hvx_enter() verified every worker's HVX lock. */
    can_par = can_par && (g_ctx.hvx_master_locked != 0);
#endif
    if (can_par && total <= (uint64_t)UINT32_MAX) {
        siren_dcache_par_job_t job;
        job.set = set;
        job.cum_blocks[0] = 0u;
        uint32_t total_blocks = 0u;
        for (uint32_t i = 0u; i < set->len; i++) {
            uint64_t len = (uint64_t)(set->items[i].end - set->items[i].start);
            uint32_t blks = (uint32_t)((len + SIREN_DCACHE_BLOCK_BYTES - 1u) / SIREN_DCACHE_BLOCK_BYTES);
            total_blocks += blks;
            job.cum_blocks[i + 1u] = total_blocks;
        }
        if (total_blocks > 1u) {
            siren_parallel_for(total_blocks, siren_dcache_flush_worker, &job);
            return total;
        }
    }
    for (uint32_t i = 0u; i < set->len; i++) {
        siren_dcache_clean_inval_lines(set->items[i].start, set->items[i].end);
    }
    siren_dcache_syncht();
    return total;
}

static void siren_dcache_flush_cb(const SirenDcacheSet *set, void *ctx) {
    (void)ctx;
    (void)siren_dcache_flush_set(set);
}

static void siren_dcache_ro_clear_all(void) {
    siren_dcache_set_init(&g_ro_slabs, SIREN_DCACHE_RO_CAP);
}

static uint64_t siren_dcache_flush_single_range(uint64_t va, uint64_t size) {
    if (va == 0u || size == 0u || va > (uint64_t)UINTPTR_MAX) return 0u;
    size_t sz = (size > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)size;
    SirenDcacheSet set;
    siren_dcache_set_init(&set, 1u);
    (void)siren_dcache_set_add(&set, (uintptr_t)va, sz, NULL, NULL);
    return siren_dcache_flush_set(&set);
}

static void siren_dcache_unregister_and_flush(uint64_t va, uint64_t size) {
    if (va == 0u || size == 0u || va > (uint64_t)UINTPTR_MAX) return;
    size_t sz = (size > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)size;
    uintptr_t s, e;
    if (siren_dcache_align_outward((uintptr_t)va, sz, &s, &e)) {
        siren_dcache_set_remove_aligned(&g_ro_slabs, s, e);
    }
    (void)siren_dcache_flush_single_range(va, size);
}

static int32_t siren_dcache_ctl(const SirenDcacheCtlIn *in, SirenDcacheCtlOut *out) {
    if (!in) return -1;
    if (out) siren_memset_zero(out, sizeof(*out));
    uint64_t t0 = siren_qtimer_now();
    uint64_t flushed_bytes = 0u;
    int32_t rc = 0;

    switch (in->op) {
    case SIREN_DCACHE_CTL_FLUSH_RANGE:
        if (in->va == 0u || in->size == 0u || in->va > (uint64_t)UINTPTR_MAX) {
            rc = -2;
            break;
        }
        flushed_bytes = siren_dcache_flush_single_range(in->va, in->size);
        break;

    case SIREN_DCACHE_CTL_REGISTER_RO: {
        if (in->va == 0u || in->size == 0u || in->va > (uint64_t)UINTPTR_MAX) {
            rc = -2;
            break;
        }
        size_t sz = (in->size > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)in->size;
        uintptr_t s, e;
        if (!siren_dcache_align_outward((uintptr_t)in->va, sz, &s, &e)) {
            rc = -2;
            break;
        }
        flushed_bytes = siren_dcache_flush_single_range(in->va, in->size);
        /* Insert into RO slab table; if full, leave untracked so future batches flush
         * conservatively (report status=-3 in out, but return 0 so RPC does not fail). */
        int32_t out_status = 0;
        if (!siren_dcache_set_insert_aligned(&g_ro_slabs, s, e, NULL, NULL)) {
            out_status = -3;
        }
        uint64_t t1 = siren_qtimer_now();
        if (out) {
            out->status = out_status;
            out->elapsed_us = siren_qtimer_us(t1 - t0);
            out->flushed_kib = (uint32_t)((flushed_bytes + 1023u) / 1024u);
        }
        return 0;
    }

    case SIREN_DCACHE_CTL_UNREGISTER_RO:
        if (in->va == 0u || in->size == 0u || in->va > (uint64_t)UINTPTR_MAX) {
            rc = -2;
            break;
        }
        {
            size_t sz = (in->size > (uint64_t)SIZE_MAX) ? SIZE_MAX : (size_t)in->size;
            uintptr_t s, e;
            if (siren_dcache_align_outward((uintptr_t)in->va, sz, &s, &e)) {
                siren_dcache_set_remove_aligned(&g_ro_slabs, s, e);
            }
        }
        flushed_bytes = siren_dcache_flush_single_range(in->va, in->size);
        break;

    case SIREN_DCACHE_CTL_CLEAR_ALL_RO:
        siren_dcache_ro_clear_all();
        break;

    default:
        rc = -2;
        break;
    }

    uint64_t t1 = siren_qtimer_now();
    if (out) {
        out->status = rc;
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->flushed_kib = (uint32_t)((flushed_bytes + 1023u) / 1024u);
    }
    return rc;
}

/* ============================================================================
 * Central Op Buffer-List Collector (covers ALL SIREN_OP_* 1..20)
 * ============================================================================ */
typedef void (*siren_io_range_cb_t)(uint64_t va, uint64_t bytes, int is_write, void *ctx);

static inline void siren_emit_range(siren_io_range_cb_t cb, uint64_t va, uint64_t bytes, int is_write, void *ctx) {
    if (va != 0u && bytes > 0u && va <= (uint64_t)UINTPTR_MAX && bytes <= (uint64_t)SIZE_MAX) {
        cb(va, bytes, is_write, ctx);
    }
}

static inline int siren_kernel_in_vas_fit_uintptr(const SirenKernelIn *in) {
    return in->a_va   <= (uint64_t)UINTPTR_MAX &&
           in->b_va   <= (uint64_t)UINTPTR_MAX &&
           in->c_va   <= (uint64_t)UINTPTR_MAX &&
           in->d_va   <= (uint64_t)UINTPTR_MAX &&
           in->e_va   <= (uint64_t)UINTPTR_MAX &&
           in->f_va   <= (uint64_t)UINTPTR_MAX &&
           in->out_va <= (uint64_t)UINTPTR_MAX &&
           in->aux_va <= (uint64_t)UINTPTR_MAX;
}

static inline int siren_op_conv1d_shape_valid(const SirenKernelIn *in, uint64_t *t_out_out) {
    uint64_t t_in = in->m, c_out = in->n, c_in = in->k, kernel = in->kernel;
    uint64_t stride = in->stride ? in->stride : 1u;
    uint64_t pad = in->pad;
    uint64_t dilation = in->dilation ? in->dilation : 1u;
    uint64_t groups = in->groups ? in->groups : 1u;
    if (groups != 1u || t_in == 0u || c_out == 0u || c_in == 0u || kernel == 0u ||
        t_in > 0x3fffffffu || c_out > 0x3fffffffu || c_in > 0x3fffffffu ||
        stride > 0xffffu || dilation > 0xffffu || kernel > 0xffffu || pad > 0x3fffffffu ||
        !in->a_va || !in->b_va || !in->c_va || !in->out_va) {
        return 0;
    }
    uint64_t tmp = 0u, eff_k = 0u, padded = 0u;
    if (!siren_dcache_mul_u64(dilation, kernel - 1u, &tmp) ||
        !siren_dcache_add_u64(tmp, 1u, &eff_k) ||
        !siren_dcache_mul_u64(pad, 2u, &tmp) ||
        !siren_dcache_add_u64(t_in, tmp, &padded) ||
        padded < eff_k) {
        return 0;
    }
    uint64_t t_out = (padded - eff_k) / stride + 1u;
    if (t_out == 0u || t_out > 0x3fffffffu) {
        return 0;
    }
    if (t_out_out) *t_out_out = t_out;
    return 1;
}

static inline int siren_op_adain_snake_desc_valid(const SirenKernelIn *in) {
    return in->op == SIREN_OP_HMX_CONV1D_F16 &&
           (in->flags & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0u &&
           (in->flags & SIREN_KFLAG_ACT_F16) == 0u &&
           in->m > 0u && in->n > 0u && in->k > 0u &&
           in->k <= 2048u && in->m <= 0x3fffffffu && in->n <= 0x3fffffffu &&
           in->aux_va != 0u &&
           (in->aux_va & 7u) == 0u &&
           in->aux_va <= (uint64_t)UINTPTR_MAX &&
           sizeof(SirenAdainSnakeDesc) <= (uint64_t)UINTPTR_MAX - in->aux_va;
}

static inline int siren_op_bilstm_desc_valid(const SirenKernelIn *in) {
    return in->op == SIREN_OP_HVX_BILSTM &&
           in->m > 0u && in->n > 0u && in->k > 0u &&
           in->n <= 2048u && in->m <= 0x3fffffffu && in->k <= 0x3fffffffu &&
           in->b_va != 0u &&
           (in->b_va & 7u) == 0u &&
           in->b_va <= (uint64_t)UINTPTR_MAX &&
           sizeof(SirenBiLstmDesc) <= (uint64_t)UINTPTR_MAX - in->b_va;
}

/* Collect input (emit_inputs != 0) and/or output+scratch (emit_outputs != 0) buffer ranges.
 * Caller MUST ensure SirenBiLstmDesc at b_va is coherent from DDR before calling when
 * in->op == SIREN_OP_HVX_BILSTM. */
static void siren_op_collect_io_ranges(
    const SirenKernelIn *in,
    int emit_inputs,
    int emit_outputs,
    siren_io_range_cb_t cb,
    void *ctx) {
    if (!in || !cb || !siren_kernel_in_vas_fit_uintptr(in)) return;
    uint64_t elem_sz = (in->flags & SIREN_KFLAG_ACT_F16) ? 2u : 4u;
    uint64_t t, sz, tmp;

    switch (in->op) {
    case SIREN_OP_UDMA_COPY:
        if (!in->a_va || !in->out_va || in->m == 0u) break;
        if (emit_inputs)  siren_emit_range(cb, in->a_va, (uint64_t)in->m, 0, ctx);
        if (emit_outputs) siren_emit_range(cb, in->out_va, (uint64_t)in->m, 1, ctx);
        break;

    case SIREN_OP_HMX_GEMM_F16: {
        if ((in->flags & SIREN_KFLAG_TEST_HF_UNPACK) != 0u) {
            uint64_t n_vecs = in->m;
            if (n_vecs == 0u || n_vecs > 4096u || !in->a_va || !in->out_va) {
                break;
            }
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, n_vecs * 128u, 0, ctx);
            }
            if (emit_outputs) {
                siren_emit_range(cb, in->out_va, n_vecs * 256u, 1, ctx);
            }
            break;
        }
        uint64_t M = in->m, N = in->n, K = in->k;
        if (M == 0u || N == 0u || K == 0u ||
            M > 0x3fffffffu || N > 0x3fffffffu || K > 0x3fffffffu ||
            (in->flags & SIREN_KFLAG_COMPUTE_STATS) != 0u ||
            !in->a_va || !in->b_va || !in->c_va || !in->out_va) {
            break;
        }
        uint64_t nt = (N + 31u) >> 5;
        uint64_t kt = (K + 31u) >> 5;
        uint64_t n_pad = nt * 32u;
        if (emit_inputs) {
            if (siren_dcache_mul_u64(M, K, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(nt, kt, &t) && siren_dcache_mul_u64(t, 2048u, &sz))
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(n_pad, 4u, &sz))
                siren_emit_range(cb, in->c_va, sz, 0, ctx);
            if (in->d_va && siren_dcache_mul_u64(N, 4u, &sz))
                siren_emit_range(cb, in->d_va, sz, 0, ctx);
            if ((in->flags & SIREN_KFLAG_ADD_RESIDUAL) && in->e_va &&
                siren_dcache_mul_u64(M, N, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->e_va, sz, 0, ctx);
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(M, N, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HMX_CONV1D_F16: {
        uint64_t t_in = in->m, c_out = in->n, c_in = in->k, kernel = in->kernel;
        uint64_t t_out = 0u;
        if (!siren_op_conv1d_shape_valid(in, &t_out)) {
            break;
        }
        const SirenAdainSnakeDesc *adain_desc = NULL;
        if ((in->flags & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0u) {
            if (!siren_op_adain_snake_desc_valid(in)) {
                break;
            }
            adain_desc = (const SirenAdainSnakeDesc *)(uintptr_t)in->aux_va;
            if (!adain_desc->alpha_va ||
                adain_desc->alpha_va > (uint64_t)UINTPTR_MAX ||
                (adain_desc->gamma_va && adain_desc->gamma_va > (uint64_t)UINTPTR_MAX) ||
                (adain_desc->beta_va && adain_desc->beta_va > (uint64_t)UINTPTR_MAX) ||
                ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && adain_desc->in_stats_va &&
                 adain_desc->in_stats_va > (uint64_t)UINTPTR_MAX)) {
                break;
            }
        }
        uint64_t nt = (c_out + 31u) >> 5;
        uint64_t kc = (c_in + 31u) >> 5;
        uint64_t c_out_pad = nt * 32u;
        if (emit_inputs) {
            if (siren_dcache_mul_u64(t_in, c_in, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(nt, kernel, &t) && siren_dcache_mul_u64(t, kc, &tmp) &&
                siren_dcache_mul_u64(tmp, 2048u, &sz))
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(c_out_pad, 4u, &sz))
                siren_emit_range(cb, in->c_va, sz, 0, ctx);
            if (in->d_va && siren_dcache_mul_u64(c_out, 4u, &sz))
                siren_emit_range(cb, in->d_va, sz, 0, ctx);
            if ((in->flags & SIREN_KFLAG_ADD_RESIDUAL) && in->e_va &&
                siren_dcache_mul_u64(t_out, c_out, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->e_va, sz, 0, ctx);
            if (adain_desc) {
                siren_emit_range(cb, in->aux_va, sizeof(SirenAdainSnakeDesc), 0, ctx);
                uint64_t cs = 0u;
                if (siren_dcache_mul_u64(c_in, 4u, &cs)) {
                    if (adain_desc->gamma_va) siren_emit_range(cb, adain_desc->gamma_va, cs, 0, ctx);
                    if (adain_desc->beta_va)  siren_emit_range(cb, adain_desc->beta_va, cs, 0, ctx);
                    if (adain_desc->alpha_va) siren_emit_range(cb, adain_desc->alpha_va, cs, 0, ctx);
                    if ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && adain_desc->in_stats_va) {
                        siren_emit_range(cb, adain_desc->in_stats_va, cs * 2u, 0, ctx);
                    }
                }
            }
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(t_out, c_out, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
            if ((in->flags & SIREN_KFLAG_COMPUTE_STATS) && in->f_va &&
                siren_dcache_mul_u64(c_out, 8u, &sz))
                siren_emit_range(cb, in->f_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HMX_CONVT1D_UPS: {
        uint64_t t_in = in->m, c_out = in->n, c_in = in->k;
        uint64_t kernel = in->kernel, stride = in->stride, pad = in->pad;
        uint64_t groups = in->groups ? in->groups : 1u;
        if (t_in == 0u || c_out == 0u || c_in == 0u || stride == 0u ||
            t_in > 0x3fffffffu || c_out > 0xffffu || c_in > 0x3fffffffu || stride > 0xffffu ||
            !in->a_va || !in->b_va || !in->c_va || !in->out_va ||
            groups != 1u || kernel != 2u * stride || pad != (stride >> 1) || (c_out & 31u) != 0u) {
            break;
        }
        uint64_t t_out = 0u;
        {
            uint64_t span = 0u, pad2 = 0u;
            if (siren_dcache_mul_u64(t_in - 1u, stride, &tmp) &&
                siren_dcache_add_u64(tmp, kernel, &span) &&
                siren_dcache_mul_u64(pad, 2u, &pad2) &&
                span >= pad2) {
                t_out = span - pad2;
            }
        }
        if (t_out == 0u || t_out > 0x3fffffffu) {
            break;
        }
        uint64_t n_mm = 0u, n_mm_plus = 0u;
        if (!siren_dcache_mul_u64(stride * 2u, c_out, &n_mm) ||
            n_mm > 0x3fffffffu ||
            !siren_dcache_add_u64(n_mm, 31u, &n_mm_plus)) {
            break;
        }
        uint64_t nt_mm = n_mm_plus >> 5;
        uint64_t kt = (c_in + 31u) >> 5;
        uint64_t n_mm_pad = nt_mm * 32u;
        if (emit_inputs) {
            if (siren_dcache_mul_u64(t_in, c_in, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(nt_mm, kt, &t) && siren_dcache_mul_u64(t, 2048u, &sz))
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(n_mm_pad, 4u, &sz))
                siren_emit_range(cb, in->c_va, sz, 0, ctx);
            if (in->d_va && siren_dcache_mul_u64(c_out, 4u, &sz))
                siren_emit_range(cb, in->d_va, sz, 0, ctx);
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(t_out, c_out, &t) && siren_dcache_mul_u64(t, elem_sz, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HMX_BIDIR_ATTN:
        if (!in->a_va || !in->b_va || !in->c_va || !in->out_va ||
            in->m == 0u || in->groups == 0u || in->head_dim == 0u) {
            break;
        }
        if (siren_dcache_mul_u64(in->m, in->groups, &t) &&
            siren_dcache_mul_u64(t, in->head_dim, &tmp) &&
            siren_dcache_mul_u64(tmp, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
                siren_emit_range(cb, in->c_va, sz, 0, ctx);
            }
            if (emit_outputs) {
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
            }
        }
        break;

    case SIREN_OP_HVX_LAYERNORM:
    case SIREN_OP_HVX_ADA_LAYERNORM:
        if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) break;
        if (siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                uint64_t cs = (uint64_t)in->n * 4u;
                if (in->b_va) siren_emit_range(cb, in->b_va, cs, 0, ctx);
                if (in->c_va) siren_emit_range(cb, in->c_va, cs, 0, ctx);
            }
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_ADAIN_1D:
    case SIREN_OP_HVX_ADAIN_LEAKY_1D:
        if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) break;
        if (siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                uint64_t cs = (uint64_t)in->n * 4u;
                if (in->b_va) siren_emit_range(cb, in->b_va, cs, 0, ctx);
                if (in->c_va) siren_emit_range(cb, in->c_va, cs, 0, ctx);
                if ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && in->f_va)
                    siren_emit_range(cb, in->f_va, cs * 2u, 0, ctx);
            }
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_SNAKE_1D:
        if (!in->a_va || !in->b_va || !in->out_va || in->m == 0u || in->n == 0u) break;
        if (siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                siren_emit_range(cb, in->b_va, (uint64_t)in->n * 4u, 0, ctx); /* alpha */
            }
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_ADAIN_SNAKE_1D:
        if (!in->a_va || !in->d_va || !in->out_va || in->m == 0u || in->n == 0u) break;
        if (siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                uint64_t cs = (uint64_t)in->n * 4u;
                if (in->b_va) siren_emit_range(cb, in->b_va, cs, 0, ctx); /* gamma */
                if (in->c_va) siren_emit_range(cb, in->c_va, cs, 0, ctx); /* beta */
                siren_emit_range(cb, in->d_va, cs, 0, ctx); /* alpha */
                if ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && in->f_va)
                    siren_emit_range(cb, in->f_va, cs * 2u, 0, ctx);
            }
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_LEAKY_RELU:
    case SIREN_OP_HVX_GELU_TANH:
    case SIREN_OP_HVX_SIN: {
        uint64_t col = in->n ? in->n : 1u;
        if (!in->a_va || !in->out_va || in->m == 0u) break;
        if (siren_dcache_mul_u64(in->m, col, &t) && t > 0u && t <= 0x7fffffffu &&
            siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs)  siren_emit_range(cb, in->a_va, sz, 0, ctx);
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HVX_ADD_SCALE: {
        uint64_t col = in->n ? in->n : 1u;
        if (!in->a_va || !in->out_va || in->m == 0u) break;
        if (siren_dcache_mul_u64(in->m, col, &t) && t > 0u && t <= 0x7fffffffu &&
            siren_dcache_mul_u64(t, 4u, &sz)) {
            if (emit_inputs) {
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
                if (in->b_va) siren_emit_range(cb, in->b_va, sz, 0, ctx);
            }
            if (emit_outputs) siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HVX_REFLECT_PAD_1D: {
        if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) break;
        uint64_t t_out = (uint64_t)in->m + (uint64_t)in->pad + (uint64_t)in->dilation;
        if (t_out > 0x7fffffffu) break;
        if (emit_inputs && siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            siren_emit_range(cb, in->a_va, sz, 0, ctx);
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(t_out, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HVX_INTERLEAVE_2X:
        if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u || in->m > 0x3fffffffu) break;
        if (emit_inputs && siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz)) {
            siren_emit_range(cb, in->a_va, sz, 0, ctx);
        }
        if (emit_outputs && siren_dcache_mul_u64((uint64_t)in->m * 2u, in->n, &t) &&
            siren_dcache_mul_u64(t, 4u, &sz)) {
            siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_DW_CONVT1D_K3:
        if (!in->a_va || !in->b_va || !in->out_va || in->m == 0u || in->n == 0u ||
            in->m > 0x3fffffffu || in->n > 0x3fffffffu) {
            break;
        }
        if (emit_inputs) {
            if (siren_dcache_mul_u64(in->m, in->n, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            if (siren_dcache_mul_u64(in->n, 12u, &sz))
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
            if (in->d_va && siren_dcache_mul_u64(in->n, 4u, &sz))
                siren_emit_range(cb, in->d_va, sz, 0, ctx);
        }
        if (emit_outputs && siren_dcache_mul_u64((uint64_t)in->m * 2u, in->n, &t) &&
            siren_dcache_mul_u64(t, 4u, &sz)) {
            siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;

    case SIREN_OP_HVX_CONCAT_CH: {
        uint64_t T = in->m, c0 = in->n, c1 = in->k, c2 = in->kernel, c3 = in->stride;
        uint64_t c_tot = c0 + c1 + c2 + c3;
        if (T == 0u || c0 == 0u || c1 == 0u || c_tot > 0x3fffffffu ||
            !in->a_va || !in->b_va || !in->out_va ||
            (c2 > 0u && !in->c_va) || (c3 > 0u && !in->d_va)) {
            break;
        }
        if (emit_inputs) {
            if (siren_dcache_mul_u64(T, c0, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            uint64_t tb = (in->flags & SIREN_KFLAG_BROADCAST_B) ? 1u : T;
            if (siren_dcache_mul_u64(tb, c1, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->b_va, sz, 0, ctx);
            if (c2 > 0u && siren_dcache_mul_u64(T, c2, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->c_va, sz, 0, ctx);
            if (c3 > 0u && siren_dcache_mul_u64(T, c3, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->d_va, sz, 0, ctx);
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(T, c_tot, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
        }
        break;
    }

    case SIREN_OP_HVX_BILSTM: {
        if (!siren_op_bilstm_desc_valid(in) || !in->a_va || !in->out_va) {
            break;
        }
        uint64_t T = in->m, H = in->n, D = in->k;
        uint64_t H4 = H * 4u;
        uint64_t gates_dir_bytes = 0u;
        const SirenBiLstmDesc *desc = (const SirenBiLstmDesc *)(uintptr_t)in->b_va;
        if (!desc->w_ih_fwd_tiles_va || !desc->sw_ih_fwd_va ||
            !desc->w_ih_bwd_tiles_va || !desc->sw_ih_bwd_va ||
            !desc->w_hh_fwd_f16_va   || !desc->sw_hh_fwd_va ||
            !desc->w_hh_bwd_f16_va   || !desc->sw_hh_bwd_va ||
            !desc->gates_scratch_va ||
            desc->w_ih_fwd_tiles_va > (uint64_t)UINTPTR_MAX ||
            desc->sw_ih_fwd_va      > (uint64_t)UINTPTR_MAX ||
            desc->bias_fwd_va       > (uint64_t)UINTPTR_MAX ||
            desc->w_ih_bwd_tiles_va > (uint64_t)UINTPTR_MAX ||
            desc->sw_ih_bwd_va      > (uint64_t)UINTPTR_MAX ||
            desc->bias_bwd_va       > (uint64_t)UINTPTR_MAX ||
            desc->w_hh_fwd_f16_va   > (uint64_t)UINTPTR_MAX ||
            desc->sw_hh_fwd_va      > (uint64_t)UINTPTR_MAX ||
            desc->w_hh_bwd_f16_va   > (uint64_t)UINTPTR_MAX ||
            desc->sw_hh_bwd_va      > (uint64_t)UINTPTR_MAX ||
            !siren_dcache_mul_u64(T, H4, &t) ||
            !siren_dcache_mul_u64(t, 4u, &gates_dir_bytes) ||
            gates_dir_bytes == 0u ||
            gates_dir_bytes > (uint64_t)SIZE_MAX / 2u ||
            desc->gates_scratch_va > (uint64_t)UINTPTR_MAX ||
            desc->gates_scratch_va > (uint64_t)UINTPTR_MAX - 2u * gates_dir_bytes) {
            break;
        }
        uint64_t nt = (H4 + 31u) >> 5;
        uint64_t kt = (D + 31u) >> 5;
        uint64_t h4_pad = nt * 32u;
        if (emit_inputs) {
            if (siren_dcache_mul_u64(T, D, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->a_va, sz, 0, ctx);
            siren_emit_range(cb, in->b_va, sizeof(SirenBiLstmDesc), 0, ctx);
            if (siren_dcache_mul_u64(nt, kt, &t) && siren_dcache_mul_u64(t, 2048u, &sz)) {
                siren_emit_range(cb, desc->w_ih_fwd_tiles_va, sz, 0, ctx);
                siren_emit_range(cb, desc->w_ih_bwd_tiles_va, sz, 0, ctx);
            }
            if (siren_dcache_mul_u64(h4_pad, 4u, &sz)) {
                siren_emit_range(cb, desc->sw_ih_fwd_va, sz, 0, ctx);
                siren_emit_range(cb, desc->sw_ih_bwd_va, sz, 0, ctx);
            }
            if (siren_dcache_mul_u64(H4, 4u, &sz)) {
                if (desc->bias_fwd_va) siren_emit_range(cb, desc->bias_fwd_va, sz, 0, ctx);
                if (desc->bias_bwd_va) siren_emit_range(cb, desc->bias_bwd_va, sz, 0, ctx);
                siren_emit_range(cb, desc->sw_hh_fwd_va, sz, 0, ctx);
                siren_emit_range(cb, desc->sw_hh_bwd_va, sz, 0, ctx);
            }
            if (siren_dcache_mul_u64(H, H4, &t) && siren_dcache_mul_u64(t, 2u, &sz)) {
                siren_emit_range(cb, desc->w_hh_fwd_f16_va, sz, 0, ctx);
                siren_emit_range(cb, desc->w_hh_bwd_f16_va, sz, 0, ctx);
            }
        }
        if (emit_outputs) {
            if (siren_dcache_mul_u64(T, H * 2u, &t) && siren_dcache_mul_u64(t, 4u, &sz))
                siren_emit_range(cb, in->out_va, sz, 1, ctx);
            siren_emit_range(cb, desc->gates_scratch_va, 2u * gates_dir_bytes, 1, ctx);
        }
        break;
    }

    default:
        break;
    }
}

/* ============================================================================
 * Batch-Start and Batch-End Automatic Cache Coherency
 * ============================================================================ */
typedef struct {
    SirenDcacheSet *target;
    SirenDcacheSet *written_so_far;
} siren_dcache_collect_ctx_t;

static void siren_dcache_start_in_cb(uint64_t va, uint64_t bytes, int is_write, void *ctx) {
    (void)is_write;
    siren_dcache_collect_ctx_t *c = (siren_dcache_collect_ctx_t *)ctx;
    siren_dcache_set_add_minus_two(
        c->target, (uintptr_t)va, (size_t)bytes,
        &g_ro_slabs, c->written_so_far,
        siren_dcache_flush_cb, NULL);
}

static void siren_dcache_start_out_cb(uint64_t va, uint64_t bytes, int is_write, void *ctx) {
    (void)is_write;
    siren_dcache_collect_ctx_t *c = (siren_dcache_collect_ctx_t *)ctx;
    uintptr_t s_out, e_out;
    if (siren_dcache_align_outward((uintptr_t)va, (size_t)bytes, &s_out, &e_out)) {
        /* Defensive safety: if an op writes into a supposedly RO slab, drop that RO entry. */
        (void)siren_dcache_set_remove_overlapping(&g_ro_slabs, s_out, e_out);
    }
    /* Track only fully-covered 64B lines so partial head/tail lines are never skipped at batch start. */
    uintptr_t s_in, e_in;
    if (siren_dcache_align_inward((uintptr_t)va, (size_t)bytes, &s_in, &e_in)) {
        (void)siren_dcache_set_insert_aligned(c->written_so_far, s_in, e_in, NULL, NULL);
    }
}

static void siren_dcache_end_cb_safe(uint64_t va, uint64_t bytes, int is_write, void *ctx) {
    (void)is_write;
    uintptr_t s, e;
    if (!siren_dcache_align_outward((uintptr_t)va, (size_t)bytes, &s, &e)) return;
    SirenDcacheSet *target = (SirenDcacheSet *)ctx;
    siren_dcache_set_add_minus_one(target, s, e, &g_ro_slabs, siren_dcache_flush_cb, NULL);
}

static void siren_batch_dcache_start(
    const SirenKernelIn *ops,
    uint32_t n_ops,
    uint32_t *elapsed_us_out,
    uint32_t *kib_out) {
    uint64_t t0 = siren_qtimer_now();
    SirenDcacheSet batch_in_set;
    SirenDcacheSet written_so_far;
    siren_dcache_set_init(&batch_in_set, SIREN_DCACHE_SET_CAP);
    siren_dcache_set_init(&written_so_far, SIREN_DCACHE_SET_CAP);

    uint64_t extra_bytes = 0u;
    siren_dcache_collect_ctx_t ctx = { &batch_in_set, &written_so_far };

    for (uint32_t i = 0u; i < n_ops; i++) {
        const SirenKernelIn *op = &ops[i];
        if (!siren_kernel_in_vas_fit_uintptr(op)) {
            continue;
        }
        /* For BiLSTM / fused AdaIN-Snake Conv1d, flush+invalidate desc struct BEFORE dereferencing its pointers. */
        if (siren_op_bilstm_desc_valid(op) && op->a_va && op->out_va) {
            SirenDcacheSet desc_set;
            siren_dcache_set_init(&desc_set, 2u);
            siren_dcache_set_add_minus_two(
                &desc_set, (uintptr_t)op->b_va, sizeof(SirenBiLstmDesc),
                &g_ro_slabs, &written_so_far, NULL, NULL);
            if (desc_set.len > 0u) {
                extra_bytes += siren_dcache_flush_set(&desc_set);
            }
        } else if (siren_op_adain_snake_desc_valid(op) &&
                   siren_op_conv1d_shape_valid(op, NULL)) {
            SirenDcacheSet desc_set;
            siren_dcache_set_init(&desc_set, 2u);
            siren_dcache_set_add_minus_two(
                &desc_set, (uintptr_t)op->aux_va, sizeof(SirenAdainSnakeDesc),
                &g_ro_slabs, &written_so_far, NULL, NULL);
            if (desc_set.len > 0u) {
                extra_bytes += siren_dcache_flush_set(&desc_set);
            }
        }
        siren_op_collect_io_ranges(op, 1, 0, siren_dcache_start_in_cb, &ctx);
        siren_op_collect_io_ranges(op, 0, 1, siren_dcache_start_out_cb, &ctx);
    }

    uint64_t total_bytes = extra_bytes + batch_in_set.overflow_bytes + siren_dcache_flush_set(&batch_in_set);
    uint64_t t1 = siren_qtimer_now();
    if (elapsed_us_out) *elapsed_us_out = siren_qtimer_us(t1 - t0);
    if (kib_out) *kib_out = (uint32_t)((total_bytes + 1023u) / 1024u);
}

static void siren_batch_dcache_end(
    const SirenKernelIn *ops,
    uint32_t n_ops,
    uint32_t *elapsed_us_out,
    uint32_t *kib_out) {
    uint64_t t0 = siren_qtimer_now();
    SirenDcacheSet end_set;
    siren_dcache_set_init(&end_set, SIREN_DCACHE_SET_CAP);

    for (uint32_t i = 0u; i < n_ops; i++) {
        siren_op_collect_io_ranges(&ops[i], 1, 1, siren_dcache_end_cb_safe, &end_set);
    }

    uint64_t total_bytes = end_set.overflow_bytes + siren_dcache_flush_set(&end_set);
    uint64_t t1 = siren_qtimer_now();
    if (elapsed_us_out) *elapsed_us_out = siren_qtimer_us(t1 - t0);
    if (kib_out) *kib_out = (uint32_t)((total_bytes + 1023u) / 1024u);
}

#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
typedef struct {
    uint32_t op_idx;
    uint32_t op_code;
} siren_sim_op_ctx_t;

static void siren_sim_access_range_cb(uint64_t va, uint64_t bytes, int is_write, void *ctx) {
    const siren_sim_op_ctx_t *sc = (const siren_sim_op_ctx_t *)ctx;
    siren_sim_notify_access((uintptr_t)va, (size_t)bytes, is_write, sc->op_idx, sc->op_code);
}
#endif

#endif /* !SIREN_DCACHE_STANDALONE_TEST */

#endif /* SIREN_DSP_DCACHE_INC */
