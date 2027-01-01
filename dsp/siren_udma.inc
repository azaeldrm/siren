/* SPDX-License-Identifier: MIT
 * Hexagon hardware UDMA (1D + 2D) driver with v73 (16-bit) and v75/v79 (24-bit)
 * descriptor support, DDR descriptor storage, configurable src_bypass & dst_bypass,
 * and bounded polling wait.
 * Adapted from Roar snapshot roar_udma.inc (MIT).
 *
 * Hardware invariants:
 *  - Descriptors ALWAYS reside in DDR (g_udma_desc_ddr), NEVER VTCM!
 *  - Publish descriptors with dccleaninva + syncht before Q6_dmstart_A.
 *  - NEVER call blocking Q6_R_dmwait — use siren_udma_wait_bounded() (dmpoll + dmpause).
 */
#ifndef SIREN_DSP_UDMA_INC
#define SIREN_DSP_UDMA_INC

#define SIREN_UDMA_DEFAULT_TIMEOUT 19200000u /* 1s at 19.2 MHz */

/* 16-byte 1D descriptor (type 0) */
typedef struct __attribute__((aligned(16))) {
    uint32_t next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} siren_udma_desc_1d_t;
_Static_assert(sizeof(siren_udma_desc_1d_t) == 16u, "siren_udma_desc_1d_t size");

/* 32-byte 2D descriptor (type 1): v73 (16-bit) vs v75/v79 (24-bit) */
#if defined(__hexagon__) && defined(__HVX_ARCH__) && (__HVX_ARCH__ < 75)
#define SIREN_UDMA_2D_IS_16BIT 1
#define SIREN_UDMA_MAX_2D_ROW  0xFFFFu
#define SIREN_UDMA_MAX_2D_STR  0xFFFFu
typedef struct __attribute__((aligned(32))) {
    uint32_t next;
    uint32_t reserved0:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved1:24;
    uint32_t row_size:16;
    uint32_t nrows:16;
    uint32_t src_stride:16;
    uint32_t dst_stride:16;
    uint32_t src_offset:16;
    uint32_t dst_offset:16;
} siren_udma_desc_2d_t;
#else
#define SIREN_UDMA_2D_IS_16BIT 0
#define SIREN_UDMA_MAX_2D_ROW  0x00FFFFFFu
#define SIREN_UDMA_MAX_2D_STR  0x00FFFFFFu
typedef struct __attribute__((aligned(32))) {
    uint32_t next;
    uint32_t dst_stride:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved0:24;
    uint32_t row_size:24;
    uint32_t nrows_lo:8;
    uint32_t nrows_hi:8;
    uint32_t src_stride:24;
    uint32_t offset:24;
    uint32_t reserved1:8;
} siren_udma_desc_2d_t;
#endif
_Static_assert(sizeof(siren_udma_desc_2d_t) == 32u, "siren_udma_desc_2d_t size");

typedef struct __attribute__((aligned(64))) {
    siren_udma_desc_2d_t d2[2]; /* 64 B: chainable pair */
    siren_udma_desc_1d_t d1[2]; /* 32 B */
    uint32_t             pad[8];
} siren_udma_desc_slot_t;

/* Descriptors MUST live in DDR — NEVER VTCM! */
static siren_udma_desc_slot_t g_udma_desc_ddr[SIREN_MAX_WORKERS] __attribute__((aligned(64), unused));

static inline void siren_udma_fill_1d_ex(
    siren_udma_desc_1d_t *d,
    uint32_t src,
    uint32_t dst,
    uint32_t n_bytes,
    uint32_t src_bypass,
    uint32_t dst_bypass,
    uint32_t next_addr) {
    siren_memset_zero(d, sizeof(*d));
    d->next       = next_addr;
    d->size       = n_bytes & 0x00FFFFFFu;
    d->desc_size  = 0u; /* type 0 = 1D */
    d->src_bypass = src_bypass ? 1u : 0u;
    d->dst_bypass = dst_bypass ? 1u : 0u;
    d->src        = src;
    d->dst        = dst;
}

static inline void siren_udma_fill_2d_ex(
    siren_udma_desc_2d_t *d,
    uint32_t src,
    uint32_t dst,
    uint32_t row_size,
    uint32_t nrows,
    uint32_t src_stride,
    uint32_t dst_stride,
    uint32_t src_bypass,
    uint32_t dst_bypass,
    uint32_t next_addr) {
    siren_memset_zero(d, sizeof(*d));
    d->next       = next_addr;
    d->desc_size  = 1u; /* type 1 = 2D */
    d->desc_type  = 0u;
    d->src_bypass = src_bypass ? 1u : 0u;
    d->dst_bypass = dst_bypass ? 1u : 0u;
    d->src        = src;
    d->dst        = dst;
#if SIREN_UDMA_2D_IS_16BIT
    d->row_size   = row_size & 0xFFFFu;
    d->nrows      = nrows & 0xFFFFu;
    d->src_stride = src_stride & 0xFFFFu;
    d->dst_stride = dst_stride & 0xFFFFu;
#else
    d->row_size   = row_size & 0x00FFFFFFu;
    d->nrows_lo   = nrows & 0xFFu;
    d->nrows_hi   = (nrows >> 8) & 0xFFu;
    d->src_stride = src_stride & 0x00FFFFFFu;
    d->dst_stride = dst_stride & 0x00FFFFFFu;
#endif
}

#ifdef __hexagon__
#include <hexagon_protos.h>

static inline void siren_udma_clean_desc(const void *desc, uint32_t bytes) {
    uintptr_t p = ((uintptr_t)desc) & ~(uintptr_t)31u;
    uintptr_t end = (uintptr_t)desc + (uintptr_t)bytes;
    while (p < end) {
        __asm__ volatile("dccleaninva(%0)" :: "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile("syncht" ::: "memory");
}

static inline int32_t siren_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    uint64_t t0 = siren_qtimer_now();
    for (;;) {
        uint32_t st = (uint32_t)Q6_R_dmpoll();
        uint32_t dstate = st & 3u;
        if (dstate == 0u) {
            if (status_out) *status_out = 0u;
            return 0;
        }
        if (dstate >= 2u) {
            if (status_out) *status_out = st;
            return -2;
        }
        if ((siren_qtimer_now() - t0) > timeout_ticks) {
            uint32_t pst = (uint32_t)Q6_R_dmpause();
            if (status_out) *status_out = pst ? pst : st;
            return -1;
        }
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

static inline void siren_udma_kick_desc(void *desc, uint32_t desc_bytes) {
    siren_udma_clean_desc(desc, desc_bytes);
    Q6_dmstart_A((void *)desc);
}

static inline int32_t siren_udma_start_1d_ex(
    uint32_t tid,
    const void *src,
    void *dst,
    uint32_t n_bytes,
    uint32_t src_bypass,
    uint32_t dst_bypass) {
    if (n_bytes == 0u || n_bytes > 0x00FFFFFFu) return -2;
    siren_udma_desc_1d_t *d = &g_udma_desc_ddr[tid].d1[0];
    siren_udma_fill_1d_ex(d, (uint32_t)(uintptr_t)src, (uint32_t)(uintptr_t)dst,
                          n_bytes, src_bypass, dst_bypass, 0u);
    siren_udma_kick_desc(d, sizeof(*d));
    return 0;
}

static inline int32_t siren_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    return siren_udma_start_1d_ex(tid, src, dst, n_bytes, bypass, 0u);
}

static inline int32_t siren_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    if (bytes0 == 0u || bytes0 > 0x00FFFFFFu || bytes1 > 0x00FFFFFFu) return -2;
    siren_udma_desc_1d_t *d0 = &g_udma_desc_ddr[tid].d1[0];
    siren_udma_desc_1d_t *d1 = &g_udma_desc_ddr[tid].d1[1];
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    uint32_t next0 = (bytes1 > 0u) ? (uint32_t)(uintptr_t)d1 : 0u;
    siren_udma_fill_1d_ex(d0, (uint32_t)(uintptr_t)src0, (uint32_t)(uintptr_t)dst0, bytes0, bypass, 0u, next0);
    if (bytes1 > 0u) {
        siren_udma_fill_1d_ex(d1, (uint32_t)(uintptr_t)src1, (uint32_t)(uintptr_t)dst1, bytes1, bypass, 0u, 0u);
    }
    siren_udma_kick_desc(d0, (bytes1 > 0u) ? (uint32_t)(2u * sizeof(*d0)) : (uint32_t)sizeof(*d0));
    return 0;
}

static inline int32_t siren_udma_start_2d_ex(
    uint32_t tid,
    const void *src, void *dst,
    uint32_t row_size, uint32_t nrows,
    uint32_t src_stride, uint32_t dst_stride,
    uint32_t src_bypass, uint32_t dst_bypass) {
    if (row_size > SIREN_UDMA_MAX_2D_ROW ||
        src_stride > SIREN_UDMA_MAX_2D_STR ||
        dst_stride > SIREN_UDMA_MAX_2D_STR) {
        return -2;
    }
    siren_udma_desc_2d_t *d = &g_udma_desc_ddr[tid].d2[0];
    siren_udma_fill_2d_ex(d, (uint32_t)(uintptr_t)src, (uint32_t)(uintptr_t)dst,
                          row_size, nrows, src_stride, dst_stride, src_bypass, dst_bypass, 0u);
    siren_udma_kick_desc(d, sizeof(*d));
    return 0;
}

#elif defined(SIREN_HOST_UDMA_EMU)

static inline void siren_udma_clean_desc(const void *desc, uint32_t bytes) {
    (void)desc; (void)bytes;
}

static inline int32_t siren_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    (void)timeout_ticks;
    if (status_out) *status_out = 0u;
    return 0;
}

static inline int32_t siren_udma_start_1d_ex(
    uint32_t tid,
    const void *src,
    void *dst,
    uint32_t n_bytes,
    uint32_t src_bypass,
    uint32_t dst_bypass) {
    (void)tid; (void)src_bypass; (void)dst_bypass;
    if (n_bytes == 0u || n_bytes > 0x00FFFFFFu) return -2;
    siren_memcpy_u8(dst, src, n_bytes);
    return 0;
}

static inline int32_t siren_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    return siren_udma_start_1d_ex(tid, src, dst, n_bytes, 1u, 0u);
}

static inline int32_t siren_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    (void)tid;
    if (bytes0 == 0u || bytes0 > 0x00FFFFFFu || bytes1 > 0x00FFFFFFu) return -2;
    siren_memcpy_u8(dst0, src0, bytes0);
    if (bytes1 > 0u) siren_memcpy_u8(dst1, src1, bytes1);
    return 0;
}

static inline int32_t siren_udma_start_2d_ex(
    uint32_t tid,
    const void *src, void *dst,
    uint32_t row_size, uint32_t nrows,
    uint32_t src_stride, uint32_t dst_stride,
    uint32_t src_bypass, uint32_t dst_bypass) {
    (void)tid; (void)src_bypass; (void)dst_bypass;
    const uint8_t *s = (const uint8_t *)src;
    uint8_t *d = (uint8_t *)dst;
    for (uint32_t i = 0u; i < nrows; i++) {
        siren_memcpy_u8(d + (size_t)i * dst_stride, s + (size_t)i * src_stride, row_size);
    }
    return 0;
}

#else

static inline void siren_udma_clean_desc(const void *desc, uint32_t bytes) {
    (void)desc; (void)bytes;
}
static inline int32_t siren_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    (void)timeout_ticks;
    if (status_out) *status_out = 0u;
    return -1;
}
static inline int32_t siren_udma_start_1d_ex(
    uint32_t tid, const void *src, void *dst, uint32_t n_bytes,
    uint32_t src_bypass, uint32_t dst_bypass) {
    (void)tid; (void)src; (void)dst; (void)n_bytes; (void)src_bypass; (void)dst_bypass;
    return -1;
}
static inline int32_t siren_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    (void)tid; (void)src; (void)dst; (void)n_bytes;
    return -1;
}
static inline int32_t siren_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    (void)tid; (void)src0; (void)dst0; (void)bytes0; (void)src1; (void)dst1; (void)bytes1;
    return -1;
}
static inline int32_t siren_udma_start_2d_ex(
    uint32_t tid, const void *src, void *dst,
    uint32_t row_size, uint32_t nrows,
    uint32_t src_stride, uint32_t dst_stride,
    uint32_t src_bypass, uint32_t dst_bypass) {
    (void)tid; (void)src; (void)dst; (void)row_size; (void)nrows;
    (void)src_stride; (void)dst_stride; (void)src_bypass; (void)dst_bypass;
    return -1;
}

#endif

/* Copy arbitrary-length DDR -> VTCM buffer with L2-coherent UDMA (src_bypass=0),
 * safe for DSP-produced activation buffers inside EXEC_BATCH without D-cache clean. */
static inline int32_t siren_udma_copy_ddr_to_vtcm_coherent(
    uint32_t tid, const void *src_ddr, void *dst_vtcm, uint32_t n_bytes) {
    if (!src_ddr || !dst_vtcm || n_bytes == 0u) return -1;
    const uint8_t *s = (const uint8_t *)src_ddr;
    uint8_t *d = (uint8_t *)dst_vtcm;
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chunk = n_bytes - off;
        if (chunk > 0x00F00000u) chunk = 0x00F00000u;
        uint32_t st = 0u;
        int32_t rc = siren_udma_start_1d_ex(tid, s + off, d + off, chunk, 0u, 0u);
        if (rc != 0) return rc;
        rc = siren_udma_wait_bounded(SIREN_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -10;
        off += chunk;
    }
    return 0;
}

/* Copy arbitrary-length DDR -> VTCM buffer (in <= 15 MiB chunks on one thread). */
static inline int32_t siren_udma_copy_ddr_to_vtcm(
    uint32_t tid, const void *src_ddr, void *dst_vtcm, uint32_t n_bytes) {
    if (!src_ddr || !dst_vtcm || n_bytes == 0u) return -1;
    const uint8_t *s = (const uint8_t *)src_ddr;
    uint8_t *d = (uint8_t *)dst_vtcm;
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chunk = n_bytes - off;
        if (chunk > 0x00F00000u) chunk = 0x00F00000u;
        uint32_t st = 0u;
        int32_t rc = siren_udma_start_1d(tid, s + off, d + off, chunk);
        if (rc != 0) return rc;
        rc = siren_udma_wait_bounded(SIREN_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -10;
        off += chunk;
    }
    return 0;
}

/* End-to-end UDMA health check: copies DDR -> VTCM -> DDR in <= 128 KiB chunks. */
static int32_t siren_udma_copy_test(const void *src_ddr, void *dst_ddr, uint32_t n_bytes) {
    if (!src_ddr || !dst_ddr || n_bytes == 0u) return -1;
    uint8_t *vtcm_buf = siren_udma_slot_ptr(0u, 0u);
    if (!vtcm_buf) return -2;

#ifdef __hexagon__
    siren_udma_clean_desc(src_ddr, n_bytes);
    siren_udma_clean_desc(dst_ddr, n_bytes);
#endif

    const uint8_t *s = (const uint8_t *)src_ddr;
    uint8_t *d = (uint8_t *)dst_ddr;
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chunk = n_bytes - off;
        if (chunk > SIREN_UDMA_SLOT_BYTES) chunk = SIREN_UDMA_SLOT_BYTES;
        uint32_t st = 0u;

        int32_t rc = siren_udma_start_1d(0u, s + off, vtcm_buf, chunk);
        if (rc != 0) return rc;
        rc = siren_udma_wait_bounded(SIREN_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -10;

        rc = siren_udma_start_1d_ex(0u, vtcm_buf, d + off, chunk, 0u, 0u);
        if (rc != 0) return rc;
        rc = siren_udma_wait_bounded(SIREN_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -11;

        off += chunk;
    }
#ifdef __hexagon__
    siren_udma_clean_desc(dst_ddr, n_bytes);
#endif
    return 0;
}

#endif /* SIREN_DSP_UDMA_INC */
