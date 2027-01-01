/* SPDX-License-Identifier: MIT
 * Exact 8 MiB VTCM static layout and DDR global context for siren Hexagon DSP.
 * Adapted from Roar snapshot roar_layout.inc (MIT).
 *
 * Page 0 [0 .. 4 MiB):
 *   - VTCM_F16_LUT_OFF  =    0 KiB ( 256 KiB): 65,536 IEEE FP32 entries
 *   - VTCM_THR_OUT_OFF  =  256 KiB (   1 KiB): per-thread HVX settle slots
 *   - VTCM_UDMA_BUF_OFF =  260 KiB (1024 KiB): 4 workers x 2 slots x 128 KiB
 *   - VTCM_SCRATCH_OFF  = 1284 KiB (2812 KiB): general HVX/conv/upsample VTCM scratch
 * Page 1 [4 MiB .. 8 MiB):
 *   - VTCM_HMX_POOL_OFF = 4096 KiB (4096 KiB): single contiguous 4 MiB TLB page
 *     so neither HVX vscatter nor HMX mxmem:deep can ever cross a page boundary!
 *
 * Global state g_ctx and scalar scale tables live strictly in DDR (never VTCM).
 */
#ifndef SIREN_DSP_LAYOUT_INC
#define SIREN_DSP_LAYOUT_INC

#define SIREN_MAX_WORKERS        4u
#define SIREN_UDMA_SLOT_BYTES    (128u * 1024u)
#define SIREN_UDMA_SLOTS_PER_THR 2u

/* 8 MiB VTCM static map (total = 8,192 KiB exact) */
#define VTCM_F16_LUT_OFF     0u
#define VTCM_F16_LUT_BYTES   (256u * 1024u)    /* 65,536 * sizeof(float) */

#define VTCM_THR_OUT_OFF     (256u * 1024u)
#define VTCM_THR_OUT_BYTES   (8u * 128u)       /* 1 KiB */

#define VTCM_UDMA_BUF_OFF    (260u * 1024u)
#define VTCM_UDMA_BUF_BYTES  (SIREN_MAX_WORKERS * SIREN_UDMA_SLOTS_PER_THR * SIREN_UDMA_SLOT_BYTES) /* 1,024 KiB */

#define VTCM_SCRATCH_OFF     (1284u * 1024u)
#define VTCM_SCRATCH_BYTES   (2812u * 1024u)   /* 2,812 KiB (~2.74 MiB in Page 0) */

#define VTCM_HMX_POOL_OFF    (4096u * 1024u)
#define VTCM_HMX_POOL_BYTES  (4096u * 1024u)   /* 4,096 KiB contiguous in Page 1 */

#define VTCM_TOTAL_BYTES     (8192u * 1024u)   /* 8,388,608 B exact */

_Static_assert((VTCM_F16_LUT_OFF % 128u) == 0u, "VTCM_F16_LUT 128B align");
_Static_assert((VTCM_THR_OUT_OFF % 128u) == 0u, "VTCM_THR_OUT 128B align");
_Static_assert((VTCM_UDMA_BUF_OFF % 128u) == 0u, "VTCM_UDMA_BUF 128B align");
_Static_assert((VTCM_SCRATCH_OFF % 128u) == 0u, "VTCM_SCRATCH 128B align");
_Static_assert((VTCM_HMX_POOL_OFF % 4096u) == 0u, "VTCM_HMX_POOL 4096B align");
_Static_assert(VTCM_F16_LUT_OFF + VTCM_F16_LUT_BYTES <= VTCM_THR_OUT_OFF, "LUT overlap");
_Static_assert(VTCM_THR_OUT_OFF + VTCM_THR_OUT_BYTES <= VTCM_UDMA_BUF_OFF, "THR_OUT overlap");
_Static_assert(VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_BYTES == VTCM_SCRATCH_OFF, "UDMA_BUF end");
_Static_assert(VTCM_SCRATCH_OFF + VTCM_SCRATCH_BYTES == VTCM_HMX_POOL_OFF, "SCRATCH end");
_Static_assert(VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES == VTCM_TOTAL_BYTES, "HMX_POOL total");
_Static_assert(VTCM_UDMA_BUF_BYTES == 1024u * 1024u, "UDMA_BUF == 1 MiB");
_Static_assert(VTCM_HMX_POOL_BYTES == 4096u * 1024u, "HMX_POOL == 4 MiB");

/* DDR global runtime state (never in VTCM). */
typedef struct {
    uint8_t *vtcm_base;
    uint32_t vtcm_bytes;
    uint32_t compute_res_ctx;
    uint32_t n_threads;
    uint32_t pwr_mask;
    uint32_t udma_mode;      /* 0=off, 1=src_bypass(default), 2=allocating */
    int      udma_ok;
    int32_t  udma_rc;
    int      hmx_ok;
    int      hmx_attn_ok;
    uint32_t hmx_step;
    int32_t  hmx_rc;
    int      hmx_locked;
    int      hvx_master_locked;
    int      initialized;
    uint64_t last_hvx_end;
} siren_dsp_ctx_t;

static siren_dsp_ctx_t g_ctx;

static inline uint8_t *siren_vtcm_ptr(uint32_t off) {
    return (g_ctx.vtcm_base && off <= g_ctx.vtcm_bytes) ? (g_ctx.vtcm_base + off) : NULL;
}

static inline uint8_t *siren_vtcm_ptr_checked(uint32_t off, uint32_t len) {
    if (!g_ctx.vtcm_base || off > g_ctx.vtcm_bytes || len > g_ctx.vtcm_bytes - off) {
        return NULL;
    }
    return g_ctx.vtcm_base + off;
}

static inline uint32_t siren_vtcm_bytes(void) {
    return g_ctx.vtcm_bytes;
}

static inline const float *siren_f16_lut(void) {
    return (const float *)(const void *)siren_vtcm_ptr_checked(VTCM_F16_LUT_OFF, VTCM_F16_LUT_BYTES);
}

static inline uint8_t *siren_udma_slot_ptr(uint32_t tid, uint32_t slot) {
    if (tid >= SIREN_MAX_WORKERS) return NULL;
    uint32_t off = VTCM_UDMA_BUF_OFF +
                   (tid * SIREN_UDMA_SLOTS_PER_THR + (slot & 1u)) * SIREN_UDMA_SLOT_BYTES;
    return siren_vtcm_ptr_checked(off, SIREN_UDMA_SLOT_BYTES);
}

static inline int siren_hmx_is_ready(void) {
#ifdef __hexagon__
    return (g_ctx.hmx_ok != 0) && (g_ctx.hmx_locked != 0);
#else
    return g_ctx.hmx_ok != 0;
#endif
}

static inline int siren_hmx_attn_enabled(void) {
    return (g_ctx.hmx_ok != 0) && (g_ctx.hmx_attn_ok != 0);
}

static inline int siren_udma_is_ready(void) {
    return (g_ctx.udma_ok != 0) && (g_ctx.udma_mode != 0u);
}

#endif /* SIREN_DSP_LAYOUT_INC */
