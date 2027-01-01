/* SPDX-License-Identifier: MIT
 * Clean-room Hexagon HMX FP16 32x32 tile matmul & pre-packed kernels:
 *   - SIREN_OP_HMX_GEMM_F16:    pre-packed FP16 GEMM (FP32 or FP16 activations)
 *   - SIREN_OP_HMX_CONV1D_F16:  direct HMX 1D convolution with fused epilogue + stats
 *   - SIREN_OP_HMX_CONVT1D_UPS: fused tiled HMX ConvTranspose1d upsampling (K=2S, P=S/2)
 *
 * HMX inline asm adapted from Roar snapshot roar_hmx_f16.inc (MIT).
 *
 * Hardware invariants:
 *  - Max 32 croutons per :deep packet (Rt[dC] is 5 bits).
 *  - art = ((chunk - 1) << 11) | 0x77c, wrt = chunk * 2048 - 1.
 *  - Volatile read of final uint32_t (+2044) before syncht (HMX runs asynchronously).
 *  - All HMX mxmem buffers reside in VTCM Page 1 [4 MiB .. 8 MiB), never crossing a 4 MiB page boundary.
 */
#ifndef SIREN_DSP_HMX_F16_INC
#define SIREN_DSP_HMX_F16_INC

#define SIREN_HMX_TILE_ROWS   32u
#define SIREN_HMX_TILE_COLS   32u
#define SIREN_HMX_TILE_ELMS   1024u
#define SIREN_HMX_TILE_BYTES  2048u
#define SIREN_HMX_MAX_BATCH     128u
#define SIREN_CONV_MAX_BATCH    512u
#define SIREN_HMX_MAX_DEEP      32u
#define SIREN_HMX_BIAS_BYTES    4096u
#define SIREN_MAX_STAT_CH        2048u
#define SIREN_CONV_MAX_WIN_ROWS  2048u
#define SIREN_CONV_MAX_HALO_ROWS 128u
#define SIREN_CONV_MAX_HALO_BYTES (128u * 1024u)

/* DDR per-row power-of-2 activation scale tables and conv staging/stats scratch (never VTCM). */
static float g_hmx_sa_db[2][SIREN_CONV_MAX_BATCH]                       __attribute__((aligned(64)));
static float g_hmx_inv_sa_db[2][SIREN_CONV_MAX_BATCH]                   __attribute__((aligned(64)));
static int   g_hmx_uniform_sa_db[2];
static float g_conv_row_amax[SIREN_CONV_MAX_WIN_ROWS]                   __attribute__((aligned(64)));
static float g_conv_halo_amax[SIREN_CONV_MAX_HALO_ROWS]                 __attribute__((aligned(64)));
static float g_conv_thr_sum[SIREN_MAX_WORKERS][SIREN_MAX_STAT_CH]       __attribute__((aligned(128)));
static float g_conv_thr_sq[SIREN_MAX_WORKERS][SIREN_MAX_STAT_CH]        __attribute__((aligned(128)));

#define g_hmx_sa     g_hmx_sa_db[0]
#define g_hmx_inv_sa g_hmx_inv_sa_db[0]

static inline void siren_hmx_wait_tiles(const uint16_t *out_base, uint32_t n_tiles) {
#ifdef __hexagon__
    for (uint32_t idx = 0u; idx < n_tiles; idx++) {
        const uint8_t *tile = (const uint8_t *)(out_base + (size_t)idx * SIREN_HMX_TILE_ELMS);
        (void)*(const volatile uint32_t *)(tile + (SIREN_HMX_TILE_BYTES - 4u));
    }
    __asm__ volatile("syncht" ::: "memory");
#else
    (void)out_base;
    (void)n_tiles;
#endif
}

static inline void siren_hmx_wait_tile(const void *out_tile) {
    siren_hmx_wait_tiles((const uint16_t *)out_tile, 1u);
}

static inline void siren_hmx_maybe_inject_nonfinite(uint16_t *out_base, uint32_t flags) {
    uint32_t inj = flags & (SIREN_KFLAG_TEST_INJECT_INF | SIREN_KFLAG_TEST_INJECT_NAN);
    if (inj != 0u && out_base != NULL) {
        out_base[0] = (inj & SIREN_KFLAG_TEST_INJECT_NAN) ? 0x7e00u : 0x7c00u;
    }
}

static inline void siren_hmx_matmul_tile_f16_async(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
#if defined(__hexagon__) && defined(__HMX__)
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias_tile) : "memory");
    __asm__ volatile("mxclracc.hf" ::: "memory");

    const uint8_t *ap = (const uint8_t *)act_tiles;
    const uint8_t *wp = (const uint8_t *)wgt_tiles;
    uint32_t rem = n_k_tiles;
    while (rem > 0u) {
        uint32_t chunk = (rem > SIREN_HMX_MAX_DEEP) ? SIREN_HMX_MAX_DEEP : rem;
        uint32_t art = ((chunk - 1u) << 11) | 0x77cu;
        uint32_t wrt = chunk * SIREN_HMX_TILE_BYTES - 1u;
        __asm__ volatile(
            "{ activation.hf = mxmem(%0, %1):deep\n"
            "  weight.hf = mxmem(%2, %3) }"
            :: "r"(ap), "r"(art), "r"(wp), "r"(wrt)
            : "memory");
        ap += chunk * SIREN_HMX_TILE_BYTES;
        wp += chunk * SIREN_HMX_TILE_BYTES;
        rem -= chunk;
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out_tile), "r"(0u) : "memory");
#elif defined(SIREN_HMX_HOST_SIM)
    (void)bias_tile;
    const uint16_t *a_all = (const uint16_t *)act_tiles;
    const uint16_t *w_all = (const uint16_t *)wgt_tiles;
    uint16_t *o = (uint16_t *)out_tile;
    const float *lut = siren_f16_lut();

    float acc[32][32];
    for (uint32_t lm = 0u; lm < 32u; lm++) {
        for (uint32_t ln = 0u; ln < 32u; ln++) acc[lm][ln] = 0.0f;
    }

    for (uint32_t kt = 0u; kt < n_k_tiles; kt++) {
        const uint16_t *at = a_all + (size_t)kt * SIREN_HMX_TILE_ELMS;
        const uint16_t *wt = w_all + (size_t)kt * SIREN_HMX_TILE_ELMS;
        for (uint32_t lm = 0u; lm < 32u; lm++) {
            uint32_t a_row_off = (lm >> 1) * 64u + (lm & 1u);
            for (uint32_t lk = 0u; lk < 32u; lk++) {
                float av = lut[at[a_row_off + lk * 2u]];
                uint32_t w_k_off = (lk >> 1) * 64u + (lk & 1u);
                for (uint32_t ln = 0u; ln < 32u; ln++) {
                    float wv = lut[wt[w_k_off + ln * 2u]];
                    acc[lm][ln] += av * wv;
                }
            }
        }
    }

    for (uint32_t lm = 0u; lm < 32u; lm++) {
        uint32_t o_row_off = (lm >> 1) * 64u + (lm & 1u);
        for (uint32_t ln = 0u; ln < 32u; ln++) {
            o[o_row_off + ln * 2u] = siren_f32_to_f16_rne(acc[lm][ln]);
        }
    }
#else
    (void)bias_tile; (void)act_tiles; (void)wgt_tiles; (void)out_tile; (void)n_k_tiles;
#endif
}

static inline void siren_hmx_matmul_tile_f16(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
    siren_hmx_matmul_tile_f16_async(bias_tile, act_tiles, wgt_tiles, out_tile, n_k_tiles);
    siren_hmx_wait_tile(out_tile);
}

static const int32_t __attribute__((aligned(128))) siren_hmx_scat_offsets[32] = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

static inline void siren_hmx_scatter_sync(void *vtcm_addr) {
#ifdef __hexagon__
    HVX_Vector dummy;
    __asm__ volatile("vmem(%1+#0):scatter_release\n"
                     "%0 = vmem(%1+#0)\n"
                     : "=v"(dummy)
                     : "r"(vtcm_addr)
                     : "memory");
#else
    (void)vtcm_addr;
#endif
}

static inline void siren_hmx_load_f32x64_partial(
    const float *src, uint32_t count, HVX_Vector *v0_out, HVX_Vector *v1_out) {
    float buf[64] __attribute__((aligned(128)));
    siren_memset_zero(buf, sizeof(buf));
    if (src && count > 0u) {
        if (count > 64u) count = 64u;
        for (uint32_t i = 0u; i < count; i++) buf[i] = src[i];
    }
    *v0_out = *(const HVX_Vector *)(const void *)(buf +  0u);
    *v1_out = *(const HVX_Vector *)(const void *)(buf + 32u);
}

static inline void siren_hmx_load_f16x64_partial(
    const uint16_t *src, uint32_t count, HVX_Vector *v0_out, HVX_Vector *v1_out) {
    uint16_t buf[64] __attribute__((aligned(128)));
    siren_memset_zero(buf, sizeof(buf));
    if (src && count > 0u) {
        if (count > 64u) count = 64u;
        for (uint32_t i = 0u; i < count; i++) buf[i] = src[i];
    }
    HVX_VectorPair p = siren_hvx_f16_to_f32_pair(*(const HVX_Vector *)(const void *)buf);
    *v0_out = Q6_V_lo_W(p);
    *v1_out = Q6_V_hi_W(p);
}

/* Load a row slice of activations (FP32 or FP16) into a pair of FP32 HVX vectors (up to 64 elems). */
static inline void siren_hmx_load_act_pair(
    const void *base,
    int act_f16,
    uint32_t row_off,
    uint32_t rem,
    HVX_Vector *v0_out,
    HVX_Vector *v1_out) {
    if (!base || rem == 0u) {
        *v0_out = Q6_V_vzero();
        *v1_out = Q6_V_vzero();
        return;
    }
    if (!act_f16) {
        const float *p = (const float *)base + row_off;
        if (rem >= 64u) {
            *v0_out = *(const HVX_UVector *)(const void *)(p +  0u);
            *v1_out = *(const HVX_UVector *)(const void *)(p + 32u);
        } else {
            siren_hmx_load_f32x64_partial(p, rem, v0_out, v1_out);
        }
    } else {
        const uint16_t *p = (const uint16_t *)base + row_off;
        if (rem >= 64u) {
            HVX_VectorPair vp = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)p);
            *v0_out = Q6_V_lo_W(vp);
            *v1_out = Q6_V_hi_W(vp);
        } else {
            siren_hmx_load_f16x64_partial(p, rem, v0_out, v1_out);
        }
    }
}

/* Pack one row-pair (lm, lm+1) of length cols into nk contiguous HMX activation tiles. */
static inline void siren_hmx_pack_act_rowpair(
    const void *x0_base,
    const void *x1_base,
    uint32_t    k0,
    uint32_t    k_valid,
    uint32_t    nk,
    int         act_f16,
    HVX_Vector  v_inv0,
    HVX_Vector  v_inv1,
    uint32_t    r1_half,
    uint16_t   *mt_base) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t kt = 0u;
    for (; kt + 1u < nk; kt += 2u) {
        uint32_t kc = kt * 32u;
        uint32_t rem = (kc < k_valid) ? (k_valid - kc) : 0u;
        HVX_Vector v0_hf = v_zero;
        HVX_Vector v1_hf = v_zero;
        if (x0_base && rem > 0u) {
            HVX_Vector a0, a1;
            siren_hmx_load_act_pair(x0_base, act_f16, k0 + kc, rem, &a0, &a1);
            v0_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0),
                Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0));
        }
        if (x1_base && rem > 0u) {
            HVX_Vector b0, b1;
            siren_hmx_load_act_pair(x1_base, act_f16, k0 + kc, rem, &b0, &b1);
            v1_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1),
                Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1));
        }
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 0u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 1u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
    }
    if (kt < nk) {
        uint32_t kc = kt * 32u;
        uint32_t rem = (kc < k_valid) ? (k_valid - kc) : 0u;
        if (rem > 32u) rem = 32u;
        HVX_Vector v0_hf = v_zero;
        HVX_Vector v1_hf = v_zero;
        if (x0_base && rem > 0u) {
            HVX_Vector a0, a1;
            siren_hmx_load_act_pair(x0_base, act_f16, k0 + kc, rem, &a0, &a1);
            v0_hf = siren_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0), v_zero);
        }
        if (x1_base && rem > 0u) {
            HVX_Vector b0, b1;
            siren_hmx_load_act_pair(x1_base, act_f16, k0 + kc, rem, &b0, &b1);
            v1_hf = siren_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1), v_zero);
        }
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)kt * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
    }
}

typedef struct {
    const void  *x;
    uint32_t     m_valid;
    uint32_t     cols;
    uint32_t     k0;
    uint32_t     k_chunk;
    uint32_t     nk;
    int          act_f16;
    uint16_t    *act_tiles;
    const float *inv_sa;
} siren_hmx_pack_act_job_t;

SIREN_NOINLINE static void siren_hmx_pack_act_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_hmx_pack_act_job_t *j = (const siren_hmx_pack_act_job_t *)arg;
    uint32_t cols = j->cols;
    uint32_t k0 = j->k0;
    uint32_t k_valid = (k0 < cols) ? (cols - k0) : 0u;
    if (k_valid > j->k_chunk) k_valid = j->k_chunk;
    size_t elem_sz = j->act_f16 ? 2u : 4u;

    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t r1_half = pair_idx & 15u;
        uint32_t m0 = mt * 32u + r1_half * 2u;
        uint32_t m1 = m0 + 1u;

        const void *x0 = (m0 < j->m_valid) ? (const uint8_t *)j->x + (size_t)m0 * cols * elem_sz : NULL;
        const void *x1 = (m1 < j->m_valid) ? (const uint8_t *)j->x + (size_t)m1 * cols * elem_sz : NULL;
        HVX_Vector v_inv0 = siren_hvx_vsplat_f32((m0 < j->m_valid) ? j->inv_sa[m0] : 0.0f);
        HVX_Vector v_inv1 = siren_hvx_vsplat_f32((m1 < j->m_valid) ? j->inv_sa[m1] : 0.0f);
        uint16_t *mt_base = j->act_tiles + (size_t)mt * j->nk * SIREN_HMX_TILE_ELMS;
        siren_hmx_pack_act_rowpair(x0, x1, k0, k_valid, j->nk, j->act_f16, v_inv0, v_inv1, r1_half, mt_base);
    }
}

/* Copy weight tiles from DDR into VTCM Page 1 (UDMA when enabled, else unrolled copy). */
typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       n_tiles;
    int            use_udma;
} siren_hmx_copy_tiles_job_t;

SIREN_NOINLINE static void siren_hmx_copy_tiles_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_hmx_copy_tiles_job_t *j = (const siren_hmx_copy_tiles_job_t *)arg;
    uint32_t off = start * SIREN_HMX_TILE_BYTES;
    uint32_t len = (end - start) * SIREN_HMX_TILE_BYTES;
    if (len == 0u) return;
    if (j->use_udma) {
        if (siren_udma_copy_ddr_to_vtcm(tid, j->src + off, j->dst + off, len) == 0) {
            return;
        }
    }
    siren_hvx_memcpy(j->dst + off, j->src + off, len);
}

static void siren_hmx_load_wgt_tiles(
    const uint16_t *src_ddr,
    uint16_t       *dst_vtcm,
    uint32_t        n_tiles,
    int             use_udma) {
    if (n_tiles == 0u) return;
    siren_hmx_copy_tiles_job_t j = {
        (const uint8_t *)src_ddr, (uint8_t *)dst_vtcm, n_tiles, use_udma
    };
    if (n_tiles >= 16u) {
        siren_parallel_for(n_tiles, siren_hmx_copy_tiles_worker, &j);
    } else {
        siren_hmx_copy_tiles_worker(0u, 1u, 0u, n_tiles, &j);
    }
}

/* Unpack 1 HMX output tile (32x32 FP16) into FP32/FP16 Y[m, n] with optional epilogue & stats. */
static void siren_hmx_unpack_out_tile_epilogue(
    const uint16_t *out_tile,
    uint32_t        m0,
    uint32_t        m_valid,
    uint32_t        n0,
    uint32_t        n_cols,
    uint32_t        out_stride,
    const float    *sa,
    const float    *sw,
    const float    *bias,
    const void     *residual,
    int             act_f16,
    int             use_leaky,
    float           leaky_slope,
    float          *stats_sum,
    float          *stats_sq,
    int             uniform_sa,
    int             no_fast,
    volatile int32_t *nonfinite_flag,
    void           *y) {
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
    uint32_t ln_end = (n0 + 32u <= n_cols) ? 32u : (n_cols - n0);
    if (lm_end == 0u || ln_end == 0u) return;

    const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const HVX_Vector v_exp_mask = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector v_odd_mask = Q6_V_vsplat_R(0x00007c00);
    HVX_VectorPred q_nf = siren_hvx_q_zero();

    if (ln_end == 32u) {
        HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
        HVX_Vector v_bias = bias ? *(const HVX_UVector *)(const void *)(bias + n0) : v_zero;
        HVX_Vector v_slope = siren_hvx_vsplat_f32(leaky_slope);
        HVX_Vector v_acc_s = v_zero;
        HVX_Vector v_acc_q = v_zero;

        if (!no_fast) {
            HVX_Vector vs_u_q = uniform_sa
                ? Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m0]))
                : v_zero;
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_Vector v_raw = tile_vecs[lm >> 1];
                HVX_Vector v_vm = (lm + 1u < lm_end) ? v_exp_mask : v_odd_mask;
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
                HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_raw, v_one_hf);
                for (uint32_t pair_i = 0u; pair_i < 2u; pair_i++) {
                    uint32_t lm_cur = lm + pair_i;
                    if (lm_cur >= lm_end) break;
                    uint32_t m_cur = m0 + lm_cur;
                    HVX_Vector v_s_q = uniform_sa
                        ? vs_u_q
                        : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m_cur]));
                    HVX_Vector v_val = Q6_Vqf32_vmpy_Vqf32Vqf32(
                        pair_i == 0u ? Q6_V_lo_W(pf) : Q6_V_hi_W(pf), v_s_q);
                    if (bias) {
                        v_val = Q6_Vqf32_vadd_Vqf32Vsf(v_val, v_bias);
                    }
                    if (residual) {
                        HVX_Vector v_res;
                        if (!act_f16) {
                            v_res = *(const HVX_UVector *)(const void *)((const float *)residual + (size_t)m_cur * out_stride + n0);
                        } else {
                            uint16_t tmp_r[64] __attribute__((aligned(128)));
                            siren_memset_zero(tmp_r, sizeof(tmp_r));
                            siren_memcpy_u8(tmp_r, (const uint16_t *)residual + (size_t)m_cur * out_stride + n0, 64u);
                            v_res = Q6_V_lo_W(siren_hvx_f16_to_f32_pair(*(const HVX_Vector *)(const void *)tmp_r));
                        }
                        v_val = Q6_Vqf32_vadd_Vqf32Vsf(v_val, v_res);
                    }
                    HVX_Vector v_sf = Q6_Vsf_equals_Vqf32(v_val);
                    if (use_leaky) {
                        HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_sf, v_zero);
                        HVX_Vector v_neg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sf, v_slope));
                        v_sf = Q6_V_vmux_QVV(q_pos, v_sf, v_neg);
                    }
                    if (stats_sum) {
                        v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, v_sf);
                        v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(v_sf, v_sf));
                    }
                    if (!act_f16) {
                        *((HVX_UVector *)(void *)((float *)y + (size_t)m_cur * out_stride + n0)) = v_sf;
                    } else {
                        HVX_Vector v_hf = siren_hvx_f32_to_f16(v_sf, v_zero);
                        uint16_t tmp_o[64] __attribute__((aligned(128)));
                        *((HVX_Vector *)(void *)tmp_o) = v_hf;
                        siren_memcpy_u8((uint16_t *)y + (size_t)m_cur * out_stride + n0, tmp_o, 64u);
                    }
                }
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_Vector v_raw = tile_vecs[lm >> 1];
                HVX_Vector v_vm = (lm + 1u < lm_end) ? v_exp_mask : v_odd_mask;
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
                HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(v_raw);
                HVX_VectorPair p_f32 = siren_hvx_f16_to_f32_pair(v_dealt);

                for (uint32_t pair_i = 0u; pair_i < 2u; pair_i++) {
                    uint32_t lm_cur = lm + pair_i;
                    if (lm_cur >= lm_end) break;
                    uint32_t m_cur = m0 + lm_cur;
                    HVX_Vector v_s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m_cur])));
                    HVX_Vector v_val = Q6_Vqf32_vmpy_VsfVsf(pair_i == 0u ? Q6_V_lo_W(p_f32) : Q6_V_hi_W(p_f32), v_s);
                    if (bias) {
                        v_val = Q6_Vqf32_vadd_Vqf32Vsf(v_val, v_bias);
                    }
                    HVX_Vector v_sf = Q6_Vsf_equals_Vqf32(v_val);
                    if (residual) {
                        HVX_Vector v_res;
                        if (!act_f16) {
                            v_res = *(const HVX_UVector *)(const void *)((const float *)residual + (size_t)m_cur * out_stride + n0);
                        } else {
                            uint16_t tmp_r[64] __attribute__((aligned(128)));
                            siren_memset_zero(tmp_r, sizeof(tmp_r));
                            siren_memcpy_u8(tmp_r, (const uint16_t *)residual + (size_t)m_cur * out_stride + n0, 64u);
                            v_res = Q6_V_lo_W(siren_hvx_f16_to_f32_pair(*(const HVX_Vector *)(const void *)tmp_r));
                        }
                        v_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sf, v_res));
                    }
                    if (use_leaky) {
                        HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_sf, v_zero);
                        HVX_Vector v_neg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sf, v_slope));
                        v_sf = Q6_V_vmux_QVV(q_pos, v_sf, v_neg);
                    }
                    if (stats_sum) {
                        v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, v_sf);
                        v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(v_sf, v_sf));
                    }
                    if (!act_f16) {
                        *((HVX_UVector *)(void *)((float *)y + (size_t)m_cur * out_stride + n0)) = v_sf;
                    } else {
                        HVX_Vector v_hf = siren_hvx_f32_to_f16(v_sf, v_zero);
                        uint16_t tmp_o[64] __attribute__((aligned(128)));
                        *((HVX_Vector *)(void *)tmp_o) = v_hf;
                        siren_memcpy_u8((uint16_t *)y + (size_t)m_cur * out_stride + n0, tmp_o, 64u);
                    }
                }
            }
        }
        if (stats_sum) {
            HVX_Vector v_ps = *(const HVX_UVector *)(const void *)(stats_sum + n0);
            HVX_Vector v_pq = *(const HVX_UVector *)(const void *)(stats_sq + n0);
            *((HVX_UVector *)(void *)(stats_sum + n0)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, v_ps));
            *((HVX_UVector *)(void *)(stats_sq + n0))  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_acc_q, v_pq));
        }
        if (nonfinite_flag && siren_hvx_q_any_set(q_nf)) {
            __atomic_store_n(nonfinite_flag, 1, __ATOMIC_RELAXED);
        }
        return;
    }

    HVX_Vector v_pm_both = siren_hmx_tile_exp_mask(ln_end, 1, 1);
    HVX_Vector v_pm_row0 = siren_hmx_tile_exp_mask(ln_end, 1, 0);

    /* Fast vectorized partial-channel FP32 path (e.g. c_out = 22) using v75 FP16 unpack. */
    if (!no_fast && !act_f16 && !use_leaky) {
        HVX_Vector v_sw, v_unused;
        siren_hmx_load_f32x64_partial(sw + n0, ln_end, &v_sw, &v_unused);
        HVX_Vector v_bias = v_zero;
        if (bias) {
            siren_hmx_load_f32x64_partial(bias + n0, ln_end, &v_bias, &v_unused);
        }
        HVX_Vector vs_u_q = uniform_sa
            ? Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m0]))
            : v_zero;
        HVX_Vector v_acc_s = v_zero;
        HVX_Vector v_acc_q = v_zero;
        float tmp0[32] __attribute__((aligned(128)));
        float tmp1[32] __attribute__((aligned(128)));
        float tmp_r[32] __attribute__((aligned(128)));
        size_t copy_bytes = (size_t)ln_end * sizeof(float);

        for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
            HVX_Vector v_raw = tile_vecs[lm >> 1];
            HVX_Vector v_vm = (lm + 1u < lm_end) ? v_pm_both : v_pm_row0;
            q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
            HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_raw, v_one_hf);
            HVX_Vector vs0_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m0 + lm]));
            HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pf), vs0_q);
            if (bias) q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, v_bias);
            if (residual) {
                siren_memset_zero(tmp_r, sizeof(tmp_r));
                siren_memcpy_u8(tmp_r, (const float *)residual + (size_t)(m0 + lm) * out_stride + n0, copy_bytes);
                q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, *(const HVX_Vector *)(const void *)tmp_r);
            }
            if (stats_sum) {
                v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q0);
                v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q0, q0));
            }
            *((HVX_Vector *)(void *)tmp0) = Q6_Vsf_equals_Vqf32(q0);
            siren_memcpy_u8((float *)y + (size_t)(m0 + lm) * out_stride + n0, tmp0, copy_bytes);

            if (lm + 1u < lm_end) {
                HVX_Vector vs1_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa[m0 + lm + 1u]));
                HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pf), vs1_q);
                if (bias) q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, v_bias);
                if (residual) {
                    siren_memset_zero(tmp_r, sizeof(tmp_r));
                    siren_memcpy_u8(tmp_r, (const float *)residual + (size_t)(m0 + lm + 1u) * out_stride + n0, copy_bytes);
                    q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, *(const HVX_Vector *)(const void *)tmp_r);
                }
                if (stats_sum) {
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q1);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q1, q1));
                }
                *((HVX_Vector *)(void *)tmp1) = Q6_Vsf_equals_Vqf32(q1);
                siren_memcpy_u8((float *)y + (size_t)(m0 + lm + 1u) * out_stride + n0, tmp1, copy_bytes);
            }
        }
        if (stats_sum) {
            *((HVX_Vector *)(void *)tmp0) = Q6_Vsf_equals_Vqf32(v_acc_s);
            *((HVX_Vector *)(void *)tmp1) = Q6_Vsf_equals_Vqf32(v_acc_q);
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                stats_sum[n0 + ln] += tmp0[ln];
                stats_sq[n0 + ln]  += tmp1[ln];
            }
        }
        if (nonfinite_flag && siren_hvx_q_any_set(q_nf)) {
            __atomic_store_n(nonfinite_flag, 1, __ATOMIC_RELAXED);
        }
        return;
    }

    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));
    for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
        HVX_Vector v_raw = tile_vecs[lm >> 1];
        HVX_Vector v_vm = (lm + 1u < lm_end) ? v_pm_both : v_pm_row0;
        q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
        if (!no_fast) {
            HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_raw, v_one_hf);
            *((HVX_Vector *)(void *)tmp0) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pf));
            *((HVX_Vector *)(void *)tmp1) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pf));
        } else {
            HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(v_raw);
            HVX_VectorPair p_f32 = siren_hvx_f16_to_f32_pair(v_dealt);
            *((HVX_Vector *)(void *)tmp0) = Q6_V_lo_W(p_f32);
            *((HVX_Vector *)(void *)tmp1) = Q6_V_hi_W(p_f32);
        }

        for (uint32_t pair_i = 0u; pair_i < 2u; pair_i++) {
            uint32_t lm_cur = lm + pair_i;
            if (lm_cur >= lm_end) break;
            uint32_t m_cur = m0 + lm_cur;
            float sm = sa[m_cur];
            const float *src = (pair_i == 0u) ? tmp0 : tmp1;
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                uint32_t c = n0 + ln;
                float v = src[ln] * (sm * sw[c]);
                if (bias) v += bias[c];
                if (residual) {
                    if (!act_f16) {
                        v += ((const float *)residual)[(size_t)m_cur * out_stride + c];
                    } else {
                        v += siren_f16_to_f32_ieee(((const uint16_t *)residual)[(size_t)m_cur * out_stride + c]);
                    }
                }
                if (use_leaky && v < 0.0f) v *= leaky_slope;
                if (!act_f16) {
                    ((float *)y)[(size_t)m_cur * out_stride + c] = v;
                } else {
                    ((uint16_t *)y)[(size_t)m_cur * out_stride + c] = siren_f32_to_f16_rne(v);
                }
                if (stats_sum) {
                    stats_sum[c] += v;
                    stats_sq[c] += v * v;
                }
            }
        }
    }
    if (nonfinite_flag && siren_hvx_q_any_set(q_nf)) {
        __atomic_store_n(nonfinite_flag, 1, __ATOMIC_RELAXED);
    }
}

/* Parallel output-tile unpack worker for batched async HMX execution. */
typedef struct {
    const uint16_t   *out_base;
    uint32_t          nt0;
    uint32_t          nm;
    uint32_t          m_valid;
    uint32_t          n_cols;
    uint32_t          out_stride;
    const float      *sa;
    const float      *sw;
    const float      *bias;
    const void       *residual;
    int               act_f16;
    int               use_leaky;
    float             leaky_slope;
    int               use_thr_stats;
    int               uniform_sa;
    int               no_fast;
    float            *stats_sum;
    float            *stats_sq;
    volatile int32_t *nonfinite_flag;
    void             *y;
} siren_hmx_unpack_batch_job_t;

SIREN_NOINLINE static void siren_hmx_unpack_batch_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_hmx_unpack_batch_job_t *j = (const siren_hmx_unpack_batch_job_t *)arg;
    float *ss = j->use_thr_stats ? g_conv_thr_sum[tid] : j->stats_sum;
    float *sq = j->use_thr_stats ? g_conv_thr_sq[tid]  : j->stats_sq;
    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t i  = idx / j->nm;
        uint32_t mt = idx - i * j->nm;
        const uint16_t *ot = j->out_base + (size_t)idx * SIREN_HMX_TILE_ELMS;
        uint32_t n0 = (j->nt0 + i) * 32u;
        siren_hmx_unpack_out_tile_epilogue(
            ot, mt * 32u, j->m_valid, n0, j->n_cols, j->out_stride,
            j->sa, j->sw, j->bias, j->residual, j->act_f16,
            j->use_leaky, j->leaky_slope, ss, sq, j->uniform_sa, j->no_fast,
            j->nonfinite_flag, j->y);
    }
}

static inline uint32_t siren_hmx_pick_out_nt_cap(
    uint32_t nt, uint32_t nm_bt, uint32_t k_tiles, uint32_t act_bytes, uint32_t avail) {
    uint64_t min_wgt_b = (uint64_t)k_tiles * SIREN_HMX_TILE_BYTES;
    uint64_t full_wgt_b = (uint64_t)nt * min_wgt_b;
    uint32_t max_tiles = 256u; /* up to 512 KiB output burst buffer */
    uint32_t cap = max_tiles / nm_bt;
    if (cap == 0u) cap = 1u;
    if (cap > nt) cap = nt;
    if ((uint64_t)act_bytes + full_wgt_b < avail) {
        uint32_t slack = (uint32_t)(avail - act_bytes - full_wgt_b);
        uint32_t slack_aligned = slack & ~4095u;
        uint32_t slack_cap = slack_aligned / (nm_bt * SIREN_HMX_TILE_BYTES);
        if (slack_cap >= cap) return cap;
        if (slack_cap >= 1u) return slack_cap;
    }
    while (cap > 1u) {
        uint32_t out_b = (cap * nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
        if ((uint64_t)act_bytes + out_b + min_wgt_b <= avail) {
            if (out_b <= (avail - act_bytes) / 4u || cap <= 4u) break;
        }
        cap = (cap + 1u) >> 1;
    }
    return cap;
}

/* Exact reference GEMM reading the same pre-packed w_tiles + sw (for FORCE_HVX A/B). */
static int32_t siren_gemm_ref_from_tiles(
    const void     *x,
    const uint16_t *w_tiles,
    const float    *sw,
    const float    *bias,
    const void     *residual,
    void           *y,
    uint32_t        m_len,
    uint32_t        n_len,
    uint32_t        k_len,
    int             act_f16,
    int             use_leaky,
    float           leaky_slope,
    uint32_t        inj_flags) {
    uint32_t kt_cnt = (k_len + 31u) >> 5;
    const float *lut = siren_f16_lut();
    int injected = 0;
    for (uint32_t m = 0u; m < m_len; m++) {
        for (uint32_t n = 0u; n < n_len; n++) {
            uint32_t nt_i = n >> 5;
            uint32_t ln = n & 31u;
            float acc = 0.0f;
            const uint16_t *wt_row = w_tiles + (size_t)nt_i * kt_cnt * SIREN_HMX_TILE_ELMS;
            for (uint32_t kt = 0u; kt < kt_cnt; kt++) {
                const uint16_t *wt = wt_row + (size_t)kt * SIREN_HMX_TILE_ELMS;
                uint32_t k_base = kt * 32u;
                uint32_t k_lim = (k_base + 32u <= k_len) ? 32u : (k_len - k_base);
                for (uint32_t lk = 0u; lk < k_lim; lk++) {
                    float xv;
                    if (act_f16) {
                        uint16_t x_bits = ((const uint16_t *)x)[(size_t)m * k_len + k_base + lk];
                        if ((x_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                        xv = lut[x_bits];
                    } else {
                        xv = ((const float *)x)[(size_t)m * k_len + k_base + lk];
                    }
                    uint16_t w_bits = wt[(lk >> 1) * 64u + ln * 2u + (lk & 1u)];
                    if ((w_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                    float wv = lut[w_bits];
                    acc += xv * wv;
                }
            }
            if (inj_flags != 0u && !injected) {
                acc = siren_u32_to_f32((inj_flags & SIREN_KFLAG_TEST_INJECT_NAN) ? 0x7fc00000u : 0x7f800000u);
                injected = 1;
            }
            if ((siren_f32_to_u32(acc) & 0x7f800000u) == 0x7f800000u) {
                return SIREN_ERR_NONFINITE;
            }
            float v = acc * sw[n];
            if (bias) v += bias[n];
            if (residual) {
                if (act_f16) {
                    uint16_t r_bits = ((const uint16_t *)residual)[(size_t)m * n_len + n];
                    if ((r_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                    v += lut[r_bits];
                } else {
                    v += ((const float *)residual)[(size_t)m * n_len + n];
                }
            }
            if (use_leaky && v < 0.0f) v *= leaky_slope;
            if ((siren_f32_to_u32(v) & 0x7f800000u) == 0x7f800000u) {
                return SIREN_ERR_NONFINITE;
            }
            if (act_f16) {
                ((uint16_t *)y)[(size_t)m * n_len + n] = siren_f32_to_f16_rne(v);
            } else {
                ((float *)y)[(size_t)m * n_len + n] = v;
            }
        }
    }
    return 0;
}

/* 4-thread parallel row amax worker (optional DDR -> VTCM staging before amax). */
typedef struct {
    const void *x;
    uint32_t    cols;
    int         act_f16;
    float      *sa_out;
    float      *inv_sa_out;
} siren_hmx_row_amax_job_t;

SIREN_NOINLINE static void siren_hmx_row_amax_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_hmx_row_amax_job_t *j = (const siren_hmx_row_amax_job_t *)arg;
    uint32_t cols = j->cols;
    if (j->act_f16) {
        const uint16_t *base = (const uint16_t *)j->x;
        for (uint32_t m = start; m < end; m++) {
            float amax = siren_hvx_row_amax_f16(base + (size_t)m * cols, cols);
            siren_pow2_scale_for_max(amax, &j->sa_out[m], &j->inv_sa_out[m]);
        }
    } else {
        const float *base = (const float *)j->x;
        for (uint32_t m = start; m < end; m++) {
            float amax = siren_hvx_row_amax_f32(base + (size_t)m * cols, cols);
            siren_pow2_scale_for_max(amax, &j->sa_out[m], &j->inv_sa_out[m]);
        }
    }
}

/* Forward declarations for VTCM unpack & UDMA helpers used by GEMM and ConvT1d. */
typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       row_bytes;
} siren_conv_udma_job_t;

SIREN_NOINLINE static void siren_conv_udma_d2v_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg);
SIREN_NOINLINE static void siren_conv_udma_v2d_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg);

typedef struct {
    const uint16_t   *out_base;
    float            *vtcm_out;
    uint32_t          nt0;
    uint32_t          nt;
    uint32_t          nm;
    uint32_t          m_valid;
    uint32_t          c_out;
    const float      *sa;
    const float      *sw;
    const float      *bias;
    int               has_residual;
    int               do_stats;
    int               uniform_sa;
    int               no_fast;
    volatile int32_t *nonfinite_flag;
} siren_hmx_unpack_f32_vtcm_job_t;

SIREN_NOINLINE static void siren_hmx_unpack_f32_vtcm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg);

static void siren_gemm_prepare_batch(
    const void *xb,
    uint32_t    m_valid,
    uint32_t    nm,
    uint32_t    K,
    uint32_t    kt,
    int         act_f16,
    int         use_udma,
    int         no_fast,
    uint8_t    *scratch_ptr,
    uint32_t    scratch_avail,
    uint16_t   *act_dst,
    float      *sa_dst,
    float      *inv_sa_dst,
    int        *uniform_sa_out) {
    size_t elem_sz = act_f16 ? 2u : 4u;
    const void *xb_use = xb;
    *uniform_sa_out = 0;

    if (!no_fast && scratch_ptr) {
        uint32_t row_bytes = K * (uint32_t)elem_sz;
        uint64_t stage_bytes64 = (uint64_t)m_valid * (uint64_t)row_bytes;

        /* Stage into unused VTCM Page 1 tail (never touches Page 0, so callers like
         * recurrent layers holding weights in VTCM_SCRATCH stay 100% intact!). */
        if (m_valid > 0u &&
            m_valid <= SIREN_CONV_MAX_WIN_ROWS &&
            stage_bytes64 > 0u &&
            stage_bytes64 <= (uint64_t)scratch_avail) {
            uint8_t *stage_buf = scratch_ptr;
            int stage_udma = use_udma && ((row_bytes & 127u) == 0u) && (((uintptr_t)xb & 127u) == 0u);
            siren_conv_udma_job_t cj = { (const uint8_t *)xb, stage_buf, row_bytes };
            if (stage_udma) {
                if (m_valid >= 4u) {
                    siren_parallel_for(m_valid, siren_conv_udma_d2v_worker, &cj);
                } else {
                    siren_conv_udma_d2v_worker(0u, 1u, 0u, m_valid, &cj);
                }
            } else {
                siren_hvx_memcpy(stage_buf, xb, (size_t)stage_bytes64);
            }
            xb_use = stage_buf;
        }
    }

    siren_hmx_row_amax_job_t aj = { xb_use, K, act_f16, sa_dst, inv_sa_dst };
    if (!no_fast && m_valid >= 64u) {
        siren_parallel_for(m_valid, siren_hmx_row_amax_worker, &aj);
    } else {
        siren_hmx_row_amax_worker(0u, 1u, 0u, m_valid, &aj);
    }

    if (!no_fast && m_valid >= 32u) {
        float sa0 = sa_dst[0];
        int same = 1;
        for (uint32_t m = 1u; m < m_valid; m++) {
            if (sa_dst[m] != sa0) {
                same = 0;
                break;
            }
        }
        *uniform_sa_out = same;
    }

    siren_hmx_pack_act_job_t pj = {
        xb_use, m_valid, K, 0u, K, kt, act_f16, act_dst, inv_sa_dst
    };
    if (nm * 16u >= 16u && (nm >= 2u || K >= 256u)) {
        siren_parallel_for(nm * 16u, siren_hmx_pack_act_worker, &pj);
    } else {
        siren_hmx_pack_act_worker(0u, 1u, 0u, nm * 16u, &pj);
    }
}

static void siren_gemm_unpack_batch(
    const uint16_t   *out_src,
    uint32_t          nt0,
    uint32_t          sub_cnt,
    uint32_t          nt_total,
    uint32_t          nm,
    uint32_t          m_valid,
    uint32_t          N,
    const float      *sa,
    const float      *sw,
    const float      *bias,
    const void       *rb,
    int               act_f16,
    int               use_leaky,
    float             slope,
    int               use_udma,
    uint8_t          *scratch_ptr,
    uint32_t          scratch_avail,
    int               uniform_sa,
    int               no_fast,
    volatile int32_t *nonfinite_flag,
    void             *yb) {
    uint32_t total_out_tiles = sub_cnt * nm;
    uint32_t out_row_bytes = N * (uint32_t)sizeof(float);
    uint64_t vtcm_out_bytes = (uint64_t)m_valid * (uint64_t)out_row_bytes;

    int can_vtcm_unpack = (!no_fast &&
                           scratch_ptr != NULL &&
                           !act_f16 &&
                           !use_leaky &&
                           (N & 31u) == 0u &&
                           nt0 == 0u &&
                           sub_cnt == nt_total &&
                           use_udma &&
                           ((out_row_bytes & 127u) == 0u) &&
                           (((uintptr_t)yb & 127u) == 0u) &&
                           (!rb || (((uintptr_t)rb & 127u) == 0u)) &&
                           vtcm_out_bytes > 0u &&
                           vtcm_out_bytes <= (uint64_t)scratch_avail);
    if (can_vtcm_unpack) {
        uint8_t *vtcm_out = scratch_ptr;
        if (rb) {
            siren_conv_udma_job_t dj = { (const uint8_t *)rb, vtcm_out, out_row_bytes };
            if (m_valid >= 4u) {
                siren_parallel_for(m_valid, siren_conv_udma_d2v_worker, &dj);
            } else {
                siren_conv_udma_d2v_worker(0u, 1u, 0u, m_valid, &dj);
            }
        }
        siren_hmx_unpack_f32_vtcm_job_t vj = {
            out_src, (float *)(void *)vtcm_out, 0u, sub_cnt, nm, m_valid, N,
            sa, sw, bias, (rb != NULL), 0, uniform_sa, 0, nonfinite_flag
        };
        if (total_out_tiles >= 2u) {
            siren_parallel_for(total_out_tiles, siren_hmx_unpack_f32_vtcm_worker, &vj);
        } else {
            siren_hmx_unpack_f32_vtcm_worker(0u, 1u, 0u, total_out_tiles, &vj);
        }
        siren_conv_udma_job_t vj_out = { vtcm_out, (uint8_t *)yb, out_row_bytes };
        if (m_valid >= 4u) {
            siren_parallel_for(m_valid, siren_conv_udma_v2d_worker, &vj_out);
        } else {
            siren_conv_udma_v2d_worker(0u, 1u, 0u, m_valid, &vj_out);
        }
        return;
    }

    siren_hmx_unpack_batch_job_t uj = {
        out_src, nt0, nm, m_valid, N, N,
        sa, sw, bias, rb, act_f16,
        use_leaky, slope, 0, uniform_sa, no_fast, NULL, NULL, nonfinite_flag, yb
    };
    if (total_out_tiles >= 2u) {
        siren_parallel_for(total_out_tiles, siren_hmx_unpack_batch_worker, &uj);
    } else {
        siren_hmx_unpack_batch_worker(0u, 1u, 0u, total_out_tiles, &uj);
    }
}

/* ============================================================================
 * Direct 4-Thread HVX VTCM Outer-Product GEMM for narrow-K FP32
 * (e.g. noise_convs_1: M=44161, N=128, K=22).
 * Weights are unpacked ONCE from HMX tiles into VTCM Page 0 as FP32 [K][N]
 * pre-scaled by sw[n], checking every valid weight halfword for exp==31.
 * ============================================================================ */
typedef struct {
    const float *x;
    const float *w_f32;
    const float *bias_vtcm;
    const float *residual;
    float       *y;
    uint8_t     *out_pool;
    uint32_t     out_thr_bytes;
    uint32_t     M;
    uint32_t     N;
    uint32_t     K;
    uint32_t     chunk_rows;
    int          use_leaky;
    float        slope;
    int          use_udma_out;
    int          use_udma_res;
} siren_gemm_narrow_k_job_t;

SIREN_NOINLINE static void siren_gemm_narrow_k_hvx_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_gemm_narrow_k_job_t *j = (const siren_gemm_narrow_k_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_slope = siren_hvx_vsplat_f32(j->slope);
    uint32_t N = j->N;
    uint32_t K = j->K;
    uint32_t row_bytes = N * (uint32_t)sizeof(float);
    uint32_t nt = N >> 5;
    float *out_thr = (float *)(void *)(j->out_pool + (size_t)tid * j->out_thr_bytes);

    HVX_Vector vb_q[8];
    const HVX_Vector *vb_src = (const HVX_Vector *)(const void *)j->bias_vtcm;
    for (uint32_t i = 0u; i < nt; i++) {
        vb_q[i] = Q6_Vqf32_vadd_VsfVsf(vb_src[i], v_zero);
    }

    for (uint32_t r0 = start; r0 < end; r0 += j->chunk_rows) {
        uint32_t r1 = r0 + j->chunk_rows;
        if (r1 > end) r1 = end;
        uint32_t cnt = r1 - r0;
        uint32_t chunk_bytes = cnt * row_bytes;

        if (j->residual && j->use_udma_res) {
            if (siren_udma_copy_ddr_to_vtcm_coherent(
                    tid, j->residual + (size_t)r0 * N, out_thr, chunk_bytes) != 0) {
                siren_hvx_memcpy(out_thr, j->residual + (size_t)r0 * N, chunk_bytes);
            }
        }

        if (N == 128u) {
            HVX_Vector b0 = vb_q[0], b1 = vb_q[1], b2 = vb_q[2], b3 = vb_q[3];
            for (uint32_t r = 0u; r < cnt; r++) {
                uint32_t m = r0 + r;
                const float *xr = j->x + (size_t)m * K;
                HVX_Vector a0 = b0, a1 = b1, a2 = b2, a3 = b3;
                const HVX_Vector *wk = (const HVX_Vector *)(const void *)j->w_f32;
                for (uint32_t k = 0u; k < K; k++) {
                    HVX_Vector vx = siren_hvx_vsplat_f32(xr[k]);
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx, wk[0]));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx, wk[1]));
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx, wk[2]));
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx, wk[3]));
                    wk += 4;
                }
                HVX_Vector *dst = (HVX_Vector *)(void *)(out_thr + (size_t)r * 128u);
                if (j->residual) {
                    if (j->use_udma_res) {
                        a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, dst[0]);
                        a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, dst[1]);
                        a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, dst[2]);
                        a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, dst[3]);
                    } else {
                        const float *rr = j->residual + (size_t)m * 128u;
                        a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, *(const HVX_UVector *)(const void *)(rr +  0u));
                        a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, *(const HVX_UVector *)(const void *)(rr + 32u));
                        a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, *(const HVX_UVector *)(const void *)(rr + 64u));
                        a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, *(const HVX_UVector *)(const void *)(rr + 96u));
                    }
                }
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(a0);
                HVX_Vector s1 = Q6_Vsf_equals_Vqf32(a1);
                HVX_Vector s2 = Q6_Vsf_equals_Vqf32(a2);
                HVX_Vector s3 = Q6_Vsf_equals_Vqf32(a3);
                if (j->use_leaky) {
                    s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s0, v_zero), s0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s0, v_slope)));
                    s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s1, v_zero), s1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s1, v_slope)));
                    s2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s2, v_zero), s2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s2, v_slope)));
                    s3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s3, v_zero), s3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s3, v_slope)));
                }
                dst[0] = s0;
                dst[1] = s1;
                dst[2] = s2;
                dst[3] = s3;
            }
        } else {
            for (uint32_t r = 0u; r < cnt; r++) {
                uint32_t m = r0 + r;
                const float *xr = j->x + (size_t)m * K;
                HVX_Vector acc[8];
                for (uint32_t i = 0u; i < nt; i++) acc[i] = vb_q[i];
                const HVX_Vector *wk = (const HVX_Vector *)(const void *)j->w_f32;
                for (uint32_t k = 0u; k < K; k++) {
                    HVX_Vector vx = siren_hvx_vsplat_f32(xr[k]);
                    for (uint32_t i = 0u; i < nt; i++) {
                        acc[i] = Q6_Vqf32_vadd_Vqf32Vqf32(acc[i], Q6_Vqf32_vmpy_VsfVsf(vx, wk[i]));
                    }
                    wk += nt;
                }
                HVX_Vector *dst = (HVX_Vector *)(void *)(out_thr + (size_t)r * N);
                const float *rr = j->residual ? (j->residual + (size_t)m * N) : NULL;
                for (uint32_t i = 0u; i < nt; i++) {
                    HVX_Vector a = acc[i];
                    if (rr) {
                        HVX_Vector vr = j->use_udma_res
                            ? dst[i]
                            : *(const HVX_UVector *)(const void *)(rr + i * 32u);
                        a = Q6_Vqf32_vadd_Vqf32Vsf(a, vr);
                    }
                    HVX_Vector s = Q6_Vsf_equals_Vqf32(a);
                    if (j->use_leaky) {
                        s = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(s, v_zero), s, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, v_slope)));
                    }
                    dst[i] = s;
                }
            }
        }

        float *y_dst = j->y + (size_t)r0 * N;
        if (j->use_udma_out) {
            if (siren_udma_copy_vtcm_to_ddr_coherent(tid, out_thr, y_dst, chunk_bytes) != 0) {
                siren_hvx_memcpy(y_dst, out_thr, chunk_bytes);
            }
        } else {
            siren_hvx_memcpy(y_dst, out_thr, chunk_bytes);
        }
    }
}

/* ============================================================================
 * SIREN_OP_HMX_GEMM_F16
 * ============================================================================ */
static int32_t siren_op_hmx_gemm_f16(const SirenKernelIn *in, SirenKernelOut *out) {
    if ((in->flags & SIREN_KFLAG_TEST_HF_UNPACK) != 0u) {
        /* Internal test-only probe: run native Q6_Wqf32_vmpy_VhfVhf(v, 0x3c00) unpack
         * on raw uint16_t[m * 64] inputs so real-chip tests verify all 65,536 binary16 values,
         * and run the exact same exp==31 non-finite detector used on HMX output tiles. */
        uint32_t n_vecs = in->m;
        if (n_vecs == 0u || n_vecs > 4096u || !in->a_va || !in->out_va) return -2;
        const uint16_t *src = (const uint16_t *)(uintptr_t)in->a_va;
        float *dst = (float *)(uintptr_t)in->out_va;
        const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
        const HVX_Vector v_exp_mask = Q6_Vh_vsplat_R(0x7c00);
        HVX_VectorPred q_nf = siren_hvx_q_zero();
        uint64_t t0 = siren_qtimer_now();
        for (uint32_t i = 0u; i < n_vecs; i++) {
            HVX_Vector v_in = *(const HVX_UVector *)(const void *)(src + (size_t)i * 64u);
            q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_in, v_exp_mask), v_exp_mask);
            HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_in, v_one_hf);
            HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pf));
            HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pf));
            *((HVX_UVector *)(void *)(dst + (size_t)i * 64u +  0u)) = lo;
            *((HVX_UVector *)(void *)(dst + (size_t)i * 64u + 32u)) = hi;
        }
        int has_nf = siren_hvx_q_any_set(q_nf);
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_hmx = 0u;
        out->used_udma = 0u;
        out->out_t = n_vecs * 64u;
        return has_nf ? SIREN_ERR_NONFINITE : 0;
    }

    uint32_t M = in->m;
    uint32_t N = in->n;
    uint32_t K = in->k;
    if (M == 0u || N == 0u || K == 0u) return -2;
    if (M > 0x3fffffffu || N > 0x3fffffffu || K > 0x3fffffffu) return -2;
    if ((in->flags & SIREN_KFLAG_COMPUTE_STATS) != 0u) return -2;
    if (!in->a_va || !in->b_va || !in->c_va || !in->out_va) return -2;

    const void *x = (const void *)(uintptr_t)in->a_va;
    const uint16_t *w_tiles = (const uint16_t *)(uintptr_t)in->b_va;
    const float *sw = (const float *)(uintptr_t)in->c_va;
    const float *bias = in->d_va ? (const float *)(uintptr_t)in->d_va : NULL;
    const void *residual = ((in->flags & SIREN_KFLAG_ADD_RESIDUAL) && in->e_va)
        ? (const void *)(uintptr_t)in->e_va : NULL;
    void *y = (void *)(uintptr_t)in->out_va;

    int act_f16    = (in->flags & SIREN_KFLAG_ACT_F16) != 0u;
    int use_leaky  = (in->flags & SIREN_KFLAG_LEAKY_RELU) != 0u;
    float slope    = in->fparam1;
    int force_hvx  = (in->flags & SIREN_KFLAG_FORCE_HVX) != 0u;
    int no_fast    = (in->flags & SIREN_KFLAG_NO_FAST_KERNELS) != 0u;
    int no_b2_conv = (in->flags & (SIREN_KFLAG_NO_B2_CONV | SIREN_KFLAG_NO_FAST_KERNELS)) != 0u;
    uint32_t inj_flags = in->flags & (SIREN_KFLAG_TEST_INJECT_INF | SIREN_KFLAG_TEST_INJECT_NAN);
    int use_hmx    = (!force_hvx) && siren_hmx_is_ready();
    int use_udma   = (!(in->flags & SIREN_KFLAG_FORCE_NO_UDMA)) && siren_udma_is_ready();
    uint32_t iters = in->iters ? in->iters : 1u;

    out->out_t = M;
    uint64_t t0 = siren_qtimer_now();

    if (!use_hmx) {
        for (uint32_t it = 0u; it < iters; it++) {
            int32_t rc = siren_gemm_ref_from_tiles(x, w_tiles, sw, bias, residual, y,
                                                   M, N, K, act_f16, use_leaky, slope, inj_flags);
            if (rc != 0) {
                uint64_t t1 = siren_qtimer_now();
                out->elapsed_us = siren_qtimer_us(t1 - t0);
                out->used_hmx = 0u;
                out->used_udma = 0u;
                return rc;
            }
        }
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_hmx = 0u;
        out->used_udma = 0u;
        return 0;
    }

    /* Direct 4-thread HVX VTCM outer-product GEMM for narrow-K FP32 (e.g. noise_convs_1). */
    if (!no_b2_conv && !force_hvx && !act_f16 && K <= 32u && (N & 31u) == 0u &&
        N <= 256u && M >= 64u && (in->flags & SIREN_KFLAG_COMPUTE_STATS) == 0u) {
        const float *lut = siren_f16_lut();
        uint32_t nt_nk = N >> 5;
        uint32_t chunk_rows = 64u;
        uint32_t w_bytes = ((K * N * (uint32_t)sizeof(float)) + 127u) & ~127u;
        uint32_t b_bytes = ((N * (uint32_t)sizeof(float)) + 127u) & ~127u;
        uint32_t out_thr_bytes = chunk_rows * N * (uint32_t)sizeof(float);
        uint32_t total_nk_bytes = w_bytes + b_bytes + SIREN_MAX_WORKERS * out_thr_bytes;
        uint8_t *nk_buf = lut ? siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, total_nk_bytes) : NULL;
        if (nk_buf) {
            if (inj_flags != 0u) {
                uint64_t t1 = siren_qtimer_now();
                out->elapsed_us = siren_qtimer_us(t1 - t0);
                out->used_hmx = 0u;
                out->used_udma = 0u;
                return SIREN_ERR_NONFINITE;
            }
            float *w_f32 = (float *)(void *)nk_buf;
            float *bias_vtcm = (float *)(void *)(nk_buf + w_bytes);
            uint8_t *out_pool = nk_buf + w_bytes + b_bytes;

            for (uint32_t nt_i = 0u; nt_i < nt_nk; nt_i++) {
                const uint16_t *wt = w_tiles + (size_t)nt_i * SIREN_HMX_TILE_ELMS;
                uint32_t n0 = nt_i * 32u;
                for (uint32_t lk = 0u; lk < K; lk++) {
                    uint32_t w_k_off = (lk >> 1) * 64u + (lk & 1u);
                    float *dst_row = w_f32 + (size_t)lk * N + n0;
                    for (uint32_t ln = 0u; ln < 32u; ln++) {
                        uint16_t h = wt[w_k_off + ln * 2u];
                        if ((h & 0x7c00u) == 0x7c00u) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 0u;
                            out->used_udma = 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                        dst_row[ln] = lut[h] * sw[n0 + ln];
                    }
                }
            }
            if (bias) {
                siren_hvx_memcpy(bias_vtcm, bias, (size_t)N * sizeof(float));
            } else {
                siren_memset_zero(bias_vtcm, (size_t)N * sizeof(float));
            }

            int use_udma_out = use_udma && (((uintptr_t)y & 127u) == 0u);
            int use_udma_res = use_udma && residual && (((uintptr_t)residual & 127u) == 0u);
            siren_gemm_narrow_k_job_t nkj = {
                (const float *)x, w_f32, bias_vtcm, (const float *)residual, (float *)y,
                out_pool, out_thr_bytes, M, N, K, chunk_rows,
                use_leaky, slope, use_udma_out, use_udma_res
            };
            for (uint32_t it = 0u; it < iters; it++) {
                siren_parallel_for(M, siren_gemm_narrow_k_hvx_worker, &nkj);
            }
            uint64_t t1 = siren_qtimer_now();
            out->elapsed_us = siren_qtimer_us(t1 - t0);
            out->used_hmx = 0u;
            out->used_udma = (use_udma_out || use_udma_res) ? 1u : 0u;
            return 0;
        }
    }

    uint8_t *pool = siren_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || siren_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) {
        return -3;
    }
    const void *bias_tile = pool;
    uint8_t *arena = pool + SIREN_HMX_BIAS_BYTES;
    uint32_t avail = VTCM_HMX_POOL_BYTES - SIREN_HMX_BIAS_BYTES;

    uint32_t nt = (N + 31u) >> 5;
    uint32_t kt = (K + 31u) >> 5;
    size_t elem_sz = act_f16 ? 2u : 4u;

    /* Choose BT and K-chunk fitting cleanly in VTCM Page 1.
     * For small K (e.g. K=22, M=44,161), raise BT up to SIREN_CONV_MAX_BATCH (512)
     * to slash batch/barrier overhead by 4x! */
    uint32_t max_bt_cap = (!no_fast && kt <= 4u && M > SIREN_HMX_MAX_BATCH)
        ? SIREN_CONV_MAX_BATCH : SIREN_HMX_MAX_BATCH;
    uint32_t bt = (M < max_bt_cap) ? ((M + 31u) & ~31u) : max_bt_cap;
    if (bt == 0u) bt = 32u;
    uint32_t nm_bt = bt >> 5;
    uint32_t out_bytes = (nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t max_kt_chunk = kt;
    while (max_kt_chunk > 1u) {
        uint64_t act_b64 = ((uint64_t)nm_bt * (uint64_t)max_kt_chunk * SIREN_HMX_TILE_BYTES + 4095u) & ~(uint64_t)4095u;
        uint64_t one_wgt_b64 = (uint64_t)max_kt_chunk * SIREN_HMX_TILE_BYTES;
        if (act_b64 + (uint64_t)out_bytes + one_wgt_b64 <= (uint64_t)avail) break;
        if (nm_bt > 1u) {
            nm_bt = (nm_bt + 1u) >> 1;
            bt = nm_bt << 5;
            out_bytes = (nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
        } else {
            max_kt_chunk = (max_kt_chunk + 1u) >> 1;
        }
    }

    uint32_t act_bytes = (nm_bt * max_kt_chunk * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t out_nt_cap = (max_kt_chunk == kt)
        ? siren_hmx_pick_out_nt_cap(nt, nm_bt, max_kt_chunk, act_bytes, avail)
        : 1u;
    out_bytes = (out_nt_cap * nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint64_t full_wgt_bytes64 = (uint64_t)nt * (uint64_t)kt * SIREN_HMX_TILE_BYTES;

    /* Enable HMX || HVX/UDMA double-buffering whenever 2*(act+out)+wgt fits in VTCM Page 1. */
    int use_double_buf = 0;
    uint16_t *act_db[2] = { NULL, NULL };
    uint16_t *out_db[2] = { NULL, NULL };
    uint16_t *wgt_base = NULL;
    uint32_t wgt_budget = 0u;
    uint32_t full_layer_fits = 0u;

    if (!no_fast && max_kt_chunk == kt && out_nt_cap == nt && M > bt) {
        uint64_t db_out_b64 = ((uint64_t)nt * (uint64_t)nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~(uint64_t)4095u;
        uint64_t need_db = 2u * (uint64_t)act_bytes + 2u * db_out_b64 + full_wgt_bytes64;
        if (need_db <= (uint64_t)avail) {
            use_double_buf = 1;
            out_bytes = (uint32_t)db_out_b64;
            act_db[0] = (uint16_t *)(void *)arena;
            act_db[1] = (uint16_t *)(void *)(arena + act_bytes);
            out_db[0] = (uint16_t *)(void *)(arena + 2u * act_bytes);
            out_db[1] = (uint16_t *)(void *)(arena + 2u * act_bytes + out_bytes);
            wgt_base  = (uint16_t *)(void *)(arena + 2u * act_bytes + 2u * out_bytes);
            wgt_budget = avail - 2u * act_bytes - 2u * out_bytes;
            full_layer_fits = 1u;
        }
    }

    if (!use_double_buf) {
        act_db[0] = (uint16_t *)(void *)arena;
        act_db[1] = act_db[0];
        out_db[0] = (uint16_t *)(void *)(arena + act_bytes);
        out_db[1] = out_db[0];
        wgt_base  = (uint16_t *)(void *)(arena + act_bytes + out_bytes);
        wgt_budget = avail - act_bytes - out_bytes;
        full_layer_fits = (max_kt_chunk == kt) && (full_wgt_bytes64 <= (uint64_t)wgt_budget);
    }

    uint16_t *act_base = act_db[0];
    uint16_t *out_base = out_db[0];
    uint8_t *gemm_scratch_ptr = NULL;
    uint32_t gemm_scratch_avail = 0u;
    if (full_layer_fits) {
        uint32_t wgt_used = ((uint32_t)full_wgt_bytes64 + 127u) & ~127u;
        if (wgt_used < wgt_budget) {
            gemm_scratch_ptr = (uint8_t *)(void *)wgt_base + wgt_used;
            gemm_scratch_avail = wgt_budget - wgt_used;
        }
    }

    if (full_layer_fits) {
        siren_hmx_load_wgt_tiles(w_tiles, wgt_base, nt * kt, use_udma);
    }

    volatile int32_t nf_flag = 0;

    for (uint32_t it = 0u; it < iters; it++) {
        int injected = 0;
        if (use_double_buf) {
            /* Pipelined double-buffered GEMM: overlap HMX(prev) with prepare(cur) & unpack(prev-1). */
            uint32_t prev_b0 = 0u;
            uint32_t prev_m_valid = M < bt ? M : bt;
            uint32_t prev_nm = ((prev_m_valid + 31u) & ~31u) >> 5;
            uint32_t prev_slot = 0u;

            siren_gemm_prepare_batch(
                x, prev_m_valid, prev_nm, K, kt, act_f16, use_udma, 0,
                gemm_scratch_ptr, gemm_scratch_avail,
                act_db[0], g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &g_hmx_uniform_sa_db[0]);

            for (uint32_t i = 0u; i < nt; i++) {
                const uint16_t *wt = wgt_base + (size_t)i * kt * SIREN_HMX_TILE_ELMS;
                for (uint32_t mt = 0u; mt < prev_nm; mt++) {
                    const uint16_t *at = act_db[0] + (size_t)mt * kt * SIREN_HMX_TILE_ELMS;
                    uint16_t *ot = out_db[0] + (size_t)(i * prev_nm + mt) * SIREN_HMX_TILE_ELMS;
                    siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, kt);
                }
            }

            for (uint32_t cur_b0 = bt; cur_b0 < M; cur_b0 += bt) {
                uint32_t cur_slot = prev_slot ^ 1u;
                uint32_t cur_m_valid = M - cur_b0;
                if (cur_m_valid > bt) cur_m_valid = bt;
                uint32_t cur_nm = ((cur_m_valid + 31u) & ~31u) >> 5;
                const void *cur_xb = (const uint8_t *)x + (size_t)cur_b0 * K * elem_sz;

                /* While HMX executes prev_b0 on Page 1, stage+amax+pack cur_b0 in Page 1 tail -> act_db[cur_slot]. */
                siren_gemm_prepare_batch(
                    cur_xb, cur_m_valid, cur_nm, K, kt, act_f16, use_udma, 0,
                    gemm_scratch_ptr, gemm_scratch_avail,
                    act_db[cur_slot], g_hmx_sa_db[cur_slot], g_hmx_inv_sa_db[cur_slot], &g_hmx_uniform_sa_db[cur_slot]);

                siren_hmx_wait_tiles(out_db[prev_slot], nt * prev_nm);
                if (!injected) {
                    siren_hmx_maybe_inject_nonfinite(out_db[prev_slot], inj_flags);
                    injected = 1;
                }

                /* Launch HMX for cur_b0 immediately so HMX stays busy while HVX/UDMA unpacks prev_b0! */
                for (uint32_t i = 0u; i < nt; i++) {
                    const uint16_t *wt = wgt_base + (size_t)i * kt * SIREN_HMX_TILE_ELMS;
                    for (uint32_t mt = 0u; mt < cur_nm; mt++) {
                        const uint16_t *at = act_db[cur_slot] + (size_t)mt * kt * SIREN_HMX_TILE_ELMS;
                        uint16_t *ot = out_db[cur_slot] + (size_t)(i * cur_nm + mt) * SIREN_HMX_TILE_ELMS;
                        siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, kt);
                    }
                }

                void *prev_yb = (uint8_t *)y + (size_t)prev_b0 * N * elem_sz;
                const void *prev_rb = residual ? (const uint8_t *)residual + (size_t)prev_b0 * N * elem_sz : NULL;
                siren_gemm_unpack_batch(
                    out_db[prev_slot], 0u, nt, nt, prev_nm, prev_m_valid, N,
                    g_hmx_sa_db[prev_slot], sw, bias, prev_rb, act_f16,
                    use_leaky, slope, use_udma, gemm_scratch_ptr, gemm_scratch_avail,
                    g_hmx_uniform_sa_db[prev_slot], 0, &nf_flag, prev_yb);

                prev_b0 = cur_b0;
                prev_m_valid = cur_m_valid;
                prev_nm = cur_nm;
                prev_slot = cur_slot;
            }

            siren_hmx_wait_tiles(out_db[prev_slot], nt * prev_nm);
            if (!injected) {
                siren_hmx_maybe_inject_nonfinite(out_db[prev_slot], inj_flags);
                injected = 1;
            }
            void *prev_yb = (uint8_t *)y + (size_t)prev_b0 * N * elem_sz;
            const void *prev_rb = residual ? (const uint8_t *)residual + (size_t)prev_b0 * N * elem_sz : NULL;
            siren_gemm_unpack_batch(
                out_db[prev_slot], 0u, nt, nt, prev_nm, prev_m_valid, N,
                g_hmx_sa_db[prev_slot], sw, bias, prev_rb, act_f16,
                use_leaky, slope, use_udma, gemm_scratch_ptr, gemm_scratch_avail,
                g_hmx_uniform_sa_db[prev_slot], 0, &nf_flag, prev_yb);
            if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                uint64_t t1 = siren_qtimer_now();
                out->elapsed_us = siren_qtimer_us(t1 - t0);
                out->used_hmx = 1u;
                out->used_udma = use_udma ? 1u : 0u;
                return SIREN_ERR_NONFINITE;
            }
            continue;
        }

        for (uint32_t b0 = 0u; b0 < M; b0 += bt) {
            uint32_t m_valid = M - b0;
            if (m_valid > bt) m_valid = bt;
            uint32_t m_pad = (m_valid + 31u) & ~31u;
            uint32_t nm = m_pad >> 5;
            const void *xb = (const uint8_t *)x + (size_t)b0 * K * elem_sz;
            void *yb = (uint8_t *)y + (size_t)b0 * N * elem_sz;
            const void *rb = residual ? (const uint8_t *)residual + (size_t)b0 * N * elem_sz : NULL;

            if (max_kt_chunk == kt) {
                int uniform_sa = 0;
                siren_gemm_prepare_batch(
                    xb, m_valid, nm, K, kt, act_f16, use_udma, no_fast,
                    gemm_scratch_ptr, gemm_scratch_avail,
                    act_base, g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &uniform_sa);

                uint32_t nt_batch = wgt_budget / (kt * SIREN_HMX_TILE_BYTES);
                if (nt_batch == 0u) nt_batch = 1u;
                for (uint32_t nt0 = 0u; nt0 < nt; nt0 += nt_batch) {
                    uint32_t cnt = nt - nt0;
                    if (cnt > nt_batch) cnt = nt_batch;
                    const uint16_t *w_src;
                    if (full_layer_fits) {
                        w_src = wgt_base + (size_t)nt0 * kt * SIREN_HMX_TILE_ELMS;
                    } else {
                        siren_hmx_load_wgt_tiles(
                            w_tiles + (size_t)nt0 * kt * SIREN_HMX_TILE_ELMS,
                            wgt_base, cnt * kt, use_udma);
                        w_src = wgt_base;
                    }
                    for (uint32_t sub = 0u; sub < cnt; sub += out_nt_cap) {
                        uint32_t sub_cnt = cnt - sub;
                        if (sub_cnt > out_nt_cap) sub_cnt = out_nt_cap;
                        uint32_t total_out_tiles = sub_cnt * nm;
                        for (uint32_t i = 0u; i < sub_cnt; i++) {
                            const uint16_t *wt = w_src + (size_t)(sub + i) * kt * SIREN_HMX_TILE_ELMS;
                            for (uint32_t mt = 0u; mt < nm; mt++) {
                                const uint16_t *at = act_base + (size_t)mt * kt * SIREN_HMX_TILE_ELMS;
                                uint16_t *ot = out_base + (size_t)(i * nm + mt) * SIREN_HMX_TILE_ELMS;
                                siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, kt);
                            }
                        }
                        siren_hmx_wait_tiles(out_base, total_out_tiles);
                        if (!injected) {
                            siren_hmx_maybe_inject_nonfinite(out_base, inj_flags);
                            injected = 1;
                        }
                        siren_gemm_unpack_batch(
                            out_base, nt0 + sub, sub_cnt, nt, nm, m_valid, N,
                            g_hmx_sa_db[0], sw, bias, rb, act_f16,
                            use_leaky, slope, use_udma, gemm_scratch_ptr, gemm_scratch_avail,
                            uniform_sa, no_fast, &nf_flag, yb);
                        if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 1u;
                            out->used_udma = use_udma ? 1u : 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                    }
                }
            } else {
                siren_hmx_row_amax_job_t aj = { xb, K, act_f16, g_hmx_sa_db[0], g_hmx_inv_sa_db[0] };
                if (!no_fast && m_valid >= 64u) {
                    siren_parallel_for(m_valid, siren_hmx_row_amax_worker, &aj);
                } else {
                    siren_hmx_row_amax_worker(0u, 1u, 0u, m_valid, &aj);
                }

                /* Large K > max_kt_chunk: accumulate each (mt, nt_i) tile in FP32 across K-chunks */
                const float *lut = siren_f16_lut();
                static float acc[32][32];
                for (uint32_t nt_i = 0u; nt_i < nt; nt_i++) {
                    uint32_t n0 = nt_i * 32u;
                    uint32_t ln_end = (n0 + 32u <= N) ? 32u : (N - n0);
                    for (uint32_t mt = 0u; mt < nm; mt++) {
                        uint32_t m0 = mt * 32u;
                        uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
                        siren_memset_zero(acc, sizeof(acc));

                        for (uint32_t kt0 = 0u; kt0 < kt; kt0 += max_kt_chunk) {
                            uint32_t ktc = kt - kt0;
                            if (ktc > max_kt_chunk) ktc = max_kt_chunk;
                            uint32_t k0 = kt0 * 32u;
                            uint32_t kc = ktc * 32u;

                            siren_hmx_pack_act_job_t pj = {
                                (const uint8_t *)xb + (size_t)m0 * K * elem_sz,
                                lm_end, K, k0, kc, ktc, act_f16, act_base, g_hmx_inv_sa_db[0] + m0
                            };
                            siren_hmx_pack_act_worker(0u, 1u, 0u, 16u, &pj);
                            siren_hmx_load_wgt_tiles(
                                w_tiles + ((size_t)nt_i * kt + kt0) * SIREN_HMX_TILE_ELMS,
                                wgt_base, ktc, use_udma);
                            siren_hmx_matmul_tile_f16(bias_tile, act_base, wgt_base, out_base, ktc);
                            if (!injected) {
                                siren_hmx_maybe_inject_nonfinite(out_base, inj_flags);
                                injected = 1;
                            }

                            for (uint32_t lm = 0u; lm < lm_end; lm++) {
                                uint32_t o_off = (lm >> 1) * 64u + (lm & 1u);
                                for (uint32_t ln = 0u; ln < ln_end; ln++) {
                                    uint16_t h = out_base[o_off + ln * 2u];
                                    if ((h & 0x7c00u) == 0x7c00u) {
                                        __atomic_store_n(&nf_flag, 1, __ATOMIC_RELAXED);
                                    }
                                    acc[lm][ln] += lut[h];
                                }
                            }
                        }
                        if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 1u;
                            out->used_udma = use_udma ? 1u : 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                        for (uint32_t lm = 0u; lm < lm_end; lm++) {
                            uint32_t m_cur = m0 + lm;
                            float sm = g_hmx_sa_db[0][m_cur];
                            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                                uint32_t c = n0 + ln;
                                float v = acc[lm][ln] * (sm * sw[c]);
                                if (bias) v += bias[c];
                                if (rb) {
                                    v += act_f16
                                        ? lut[((const uint16_t *)rb)[(size_t)m_cur * N + c]]
                                        : ((const float *)rb)[(size_t)m_cur * N + c];
                                }
                                if (use_leaky && v < 0.0f) v *= slope;
                                if (act_f16) {
                                    ((uint16_t *)yb)[(size_t)m_cur * N + c] = siren_f32_to_f16_rne(v);
                                } else {
                                    ((float *)yb)[(size_t)m_cur * N + c] = v;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    out->used_hmx = 1u;
    out->used_udma = use_udma ? 1u : 0u;
    return (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) ? SIREN_ERR_NONFINITE : 0;
}

/* ============================================================================
 * SIREN_OP_HMX_CONV1D_F16
 * Direct HMX 1D convolution (groups == 1) on time-major [T_in, C_in] -> [T_out, C_out].
 * Pre-packed weights: w_tiles[nt_i][tap][kc_i] (2048 B each), sw[C_out_pad].
 * ============================================================================ */
typedef struct {
    const float *alpha;
    const float *inv_alpha;
    int          use_affine;
} siren_conv_adain_ctx_t;

/* Lightweight 3-thread generation-counter spin barrier (used ONLY by threads 1..3
 * during concurrent Thread-0 HMX || Threads-1..3 HVX+UDMA Conv1d pipeline).
 * Never blocks on tid == 0, and generation counter prevents ABA wake-up races. */
typedef struct {
    volatile int32_t  arrived;
    volatile uint32_t gen;
    int32_t           n_threads;
} siren_bar3_t;

static inline void siren_bar3_init(siren_bar3_t *b, int32_t n_threads) {
    __atomic_store_n(&b->arrived, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&b->gen, 0u, __ATOMIC_RELAXED);
    b->n_threads = n_threads;
}

static inline void siren_bar3_wait(siren_bar3_t *b, uint32_t *local_gen) {
    if (b->n_threads <= 1) return;
    uint32_t g = *local_gen;
    if (__atomic_add_fetch(&b->arrived, 1, __ATOMIC_ACQ_REL) == b->n_threads) {
        __atomic_store_n(&b->arrived, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&b->gen, g + 1u, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&b->gen, __ATOMIC_ACQUIRE) == g) {
#ifdef __hexagon__
            __asm__ volatile("pause(#16)" ::: "memory");
#else
            __asm__ volatile("" ::: "memory");
#endif
        }
    }
    *local_gen = g + 1u;
}

/* Hoisted-param in-place AdaIN+Snake over rows [r_start, r_end):
 * loads the 8 param vectors (vs/vb/va_q/vi_q) ONCE per 64-channel block instead of per row.
 * Caller guarantees adain && adain->use_affine && (c_in & 63u) == 0u && 128B-aligned stage_buf. */
static inline void siren_conv_adain_snake_hoisted_chunk(
    float                        *stage_buf,
    uint32_t                      c_in,
    uint32_t                      r_start,
    uint32_t                      r_end,
    const siren_conv_adain_ctx_t *adain,
    float                        *amax_out) {
    if (r_start >= r_end) return;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    for (uint32_t c = 0u; c < c_in; c += 64u) {
        HVX_Vector vs0 = *(const HVX_Vector *)(const void *)(g_adain_sc + c +  0u);
        HVX_Vector vs1 = *(const HVX_Vector *)(const void *)(g_adain_sc + c + 32u);
        HVX_Vector vb0 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c +  0u);
        HVX_Vector vb1 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c + 32u);
        HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c +  0u), v_zero);
        HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c + 32u), v_zero);
        HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c +  0u), v_zero);
        HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c + 32u), v_zero);
        for (uint32_t r = r_start; r < r_end; r++) {
            float *row = stage_buf + (size_t)r * c_in + c;
            HVX_Vector vx0 = *(const HVX_Vector *)(const void *)(row +  0u);
            HVX_Vector vx1 = *(const HVX_Vector *)(const void *)(row + 32u);
            HVX_Vector vo0, vo1;
            siren_hvx_adain_snake_2v(vx0, vx1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
            *(HVX_Vector *)(void *)(row +  0u) = vo0;
            *(HVX_Vector *)(void *)(row + 32u) = vo1;
            HVX_Vector v_max = Q6_Vw_vmax_VwVw(
                Q6_V_vand_VV(vo0, v_abs_mask),
                Q6_V_vand_VV(vo1, v_abs_mask));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
            float tmp[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)tmp) = v_max;
            float m = tmp[0];
            if (c == 0u || m > amax_out[r]) amax_out[r] = m;
        }
    }
}

static inline float siren_conv_adain_snake_amax_row(
    float *row, uint32_t c_in, const siren_conv_adain_ctx_t *adain) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max = v_zero;
    uint32_t c = 0u;
    int aligned = (((uintptr_t)row & 127u) == 0u);

    if (adain->use_affine) {
        if (aligned) {
            for (; c + 64u <= c_in; c += 64u) {
                HVX_Vector vx0 = *(const HVX_Vector *)(const void *)(row + c +  0u);
                HVX_Vector vx1 = *(const HVX_Vector *)(const void *)(row + c + 32u);
                HVX_Vector vs0 = *(const HVX_Vector *)(const void *)(g_adain_sc + c +  0u);
                HVX_Vector vs1 = *(const HVX_Vector *)(const void *)(g_adain_sc + c + 32u);
                HVX_Vector vb0 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c +  0u);
                HVX_Vector vb1 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c + 32u);
                HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c +  0u), v_zero);
                HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c + 32u), v_zero);
                HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c +  0u), v_zero);
                HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c + 32u), v_zero);
                HVX_Vector vo0, vo1;
                siren_hvx_adain_snake_2v(vx0, vx1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
                *(HVX_Vector *)(void *)(row + c +  0u) = vo0;
                *(HVX_Vector *)(void *)(row + c + 32u) = vo1;
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo0, v_abs_mask));
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo1, v_abs_mask));
            }
        } else {
            for (; c + 64u <= c_in; c += 64u) {
                HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(row + c +  0u);
                HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(row + c + 32u);
                HVX_Vector vs0 = *(const HVX_Vector *)(const void *)(g_adain_sc + c +  0u);
                HVX_Vector vs1 = *(const HVX_Vector *)(const void *)(g_adain_sc + c + 32u);
                HVX_Vector vb0 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c +  0u);
                HVX_Vector vb1 = *(const HVX_Vector *)(const void *)(g_adain_eff_bias + c + 32u);
                HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c +  0u), v_zero);
                HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c + 32u), v_zero);
                HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c +  0u), v_zero);
                HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c + 32u), v_zero);
                HVX_Vector vo0, vo1;
                siren_hvx_adain_snake_2v(vx0, vx1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
                *(HVX_UVector *)(void *)(row + c +  0u) = vo0;
                *(HVX_UVector *)(void *)(row + c + 32u) = vo1;
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo0, v_abs_mask));
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo1, v_abs_mask));
            }
        }
    } else {
        for (; c + 64u <= c_in; c += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(row + c +  0u);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(row + c + 32u);
            HVX_Vector vm0 = *(const HVX_Vector *)(const void *)(g_adain_mean + c +  0u);
            HVX_Vector vm1 = *(const HVX_Vector *)(const void *)(g_adain_mean + c + 32u);
            HVX_Vector vs0 = *(const HVX_Vector *)(const void *)(g_adain_sc + c +  0u);
            HVX_Vector vs1 = *(const HVX_Vector *)(const void *)(g_adain_sc + c + 32u);
            HVX_Vector vb0 = *(const HVX_Vector *)(const void *)(g_adain_bias + c +  0u);
            HVX_Vector vb1 = *(const HVX_Vector *)(const void *)(g_adain_bias + c + 32u);
            HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c +  0u), v_zero);
            HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(adain->alpha + c + 32u), v_zero);
            HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c +  0u), v_zero);
            HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)(adain->inv_alpha + c + 32u), v_zero);
            HVX_Vector vo0, vo1;
            siren_hvx_adain_snake_nonaffine_2v(vx0, vx1, vm0, vm1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
            *(HVX_UVector *)(void *)(row + c +  0u) = vo0;
            *(HVX_UVector *)(void *)(row + c + 32u) = vo1;
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo0, v_abs_mask));
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vo1, v_abs_mask));
        }
    }

    float amax = 0.0f;
    if (c > 0u) {
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
        float tmp[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)tmp) = v_max;
        amax = tmp[0];
    }
    for (; c < c_in; c++) {
        float y = siren_adain_snake_eval_scalar(
            row[c], c, adain->use_affine, adain->alpha, adain->inv_alpha);
        row[c] = y;
        float a = siren_fabsf(y);
        if (a > amax) amax = a;
    }
    return amax;
}

typedef struct {
    const void                   *x;
    uint32_t                      t_in;
    uint32_t                      t_out;
    uint32_t                      c_in;
    uint32_t                      kc;
    uint32_t                      b0;
    uint32_t                      m_valid;
    uint32_t                      tap_start;
    uint32_t                      tap_cnt;
    uint32_t                      stride;
    uint32_t                      pad;
    uint32_t                      dilation;
    int32_t                       s_lo;
    int32_t                       s_hi;
    int                           act_f16;
    uint16_t                     *act_tiles;
    const float                  *inv_sa;
    const siren_conv_adain_ctx_t *adain;
} siren_hmx_pack_conv_job_t;

static inline void siren_hmx_pack_act_rowpair_adain(
    const float                  *x0_base,
    const float                  *x1_base,
    uint32_t                      c_in,
    uint32_t                      kc,
    HVX_Vector                    v_inv0,
    HVX_Vector                    v_inv1,
    uint32_t                      r1_half,
    uint16_t                     *mt_base,
    const siren_conv_adain_ctx_t *adain) {
    float buf0[64] __attribute__((aligned(128)));
    float buf1[64] __attribute__((aligned(128)));
    uint32_t kt = 0u;
    for (; kt + 1u < kc; kt += 2u) {
        uint32_t c0 = kt * 32u;
        uint32_t rem = (c0 < c_in) ? (c_in - c0) : 0u;
        if (rem > 64u) rem = 64u;
        HVX_Vector v0_hf = Q6_V_vzero();
        HVX_Vector v1_hf = Q6_V_vzero();
        if (x0_base && rem > 0u) {
            siren_memset_zero(buf0, sizeof(buf0));
            for (uint32_t i = 0u; i < rem; i++) {
                buf0[i] = siren_adain_snake_eval_scalar(
                    x0_base[c0 + i], c0 + i, adain->use_affine, adain->alpha, adain->inv_alpha);
            }
            v0_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(buf0 +  0u), v_inv0),
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(buf0 + 32u), v_inv0));
        }
        if (x1_base && rem > 0u) {
            siren_memset_zero(buf1, sizeof(buf1));
            for (uint32_t i = 0u; i < rem; i++) {
                buf1[i] = siren_adain_snake_eval_scalar(
                    x1_base[c0 + i], c0 + i, adain->use_affine, adain->alpha, adain->inv_alpha);
            }
            v1_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(buf1 +  0u), v_inv1),
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(buf1 + 32u), v_inv1));
        }
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 0u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 1u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
    }
    if (kt < kc) {
        uint32_t c0 = kt * 32u;
        uint32_t rem = (c0 < c_in) ? (c_in - c0) : 0u;
        if (rem > 32u) rem = 32u;
        HVX_Vector v0_hf = Q6_V_vzero();
        HVX_Vector v1_hf = Q6_V_vzero();
        if (x0_base && rem > 0u) {
            siren_memset_zero(buf0, 32u * sizeof(float));
            for (uint32_t i = 0u; i < rem; i++) {
                buf0[i] = siren_adain_snake_eval_scalar(
                    x0_base[c0 + i], c0 + i, adain->use_affine, adain->alpha, adain->inv_alpha);
            }
            v0_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)buf0, v_inv0),
                Q6_V_vzero());
        }
        if (x1_base && rem > 0u) {
            siren_memset_zero(buf1, 32u * sizeof(float));
            for (uint32_t i = 0u; i < rem; i++) {
                buf1[i] = siren_adain_snake_eval_scalar(
                    x1_base[c0 + i], c0 + i, adain->use_affine, adain->alpha, adain->inv_alpha);
            }
            v1_hf = siren_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)buf1, v_inv1),
                Q6_V_vzero());
        }
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)kt * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
    }
}

SIREN_NOINLINE static void siren_hmx_pack_conv_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_hmx_pack_conv_job_t *j = (const siren_hmx_pack_conv_job_t *)arg;
    size_t elem_sz = j->act_f16 ? 2u : 4u;
    uint32_t k_eff_tiles = j->tap_cnt * j->kc;

    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t r1_half = pair_idx & 15u;
        uint32_t m0 = mt * 32u + r1_half * 2u;
        uint32_t m1 = m0 + 1u;
        uint32_t to0 = j->b0 + m0;
        uint32_t to1 = j->b0 + m1;
        HVX_Vector v_inv0 = siren_hvx_vsplat_f32((m0 < j->m_valid) ? j->inv_sa[m0] : 0.0f);
        HVX_Vector v_inv1 = siren_hvx_vsplat_f32((m1 < j->m_valid) ? j->inv_sa[m1] : 0.0f);
        uint16_t *mt_base = j->act_tiles + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;

        for (uint32_t ti = 0u; ti < j->tap_cnt; ti++) {
            uint32_t tap = j->tap_start + ti;
            int32_t s0 = (m0 < j->m_valid) ? ((int32_t)(to0 * j->stride + tap * j->dilation) - (int32_t)j->pad) : (j->s_lo - 1);
            int32_t s1 = (m1 < j->m_valid) ? ((int32_t)(to1 * j->stride + tap * j->dilation) - (int32_t)j->pad) : (j->s_lo - 1);
            const void *x0 = (s0 >= j->s_lo && s0 < j->s_hi)
                ? (const uint8_t *)j->x + (size_t)(uint32_t)(s0 - j->s_lo) * j->c_in * elem_sz : NULL;
            const void *x1 = (s1 >= j->s_lo && s1 < j->s_hi)
                ? (const uint8_t *)j->x + (size_t)(uint32_t)(s1 - j->s_lo) * j->c_in * elem_sz : NULL;
            uint16_t *tap_dst = mt_base + (size_t)ti * j->kc * SIREN_HMX_TILE_ELMS;
            if (j->adain) {
                siren_hmx_pack_act_rowpair_adain(
                    (const float *)x0, (const float *)x1, j->c_in, j->kc,
                    v_inv0, v_inv1, r1_half, tap_dst, j->adain);
            } else {
                siren_hmx_pack_act_rowpair(x0, x1, 0u, j->c_in, j->kc, j->act_f16, v_inv0, v_inv1, r1_half, tap_dst);
            }
        }
    }
}

typedef struct {
    const uint8_t                *src;
    uint8_t                      *dst;
    uint32_t                      row_bytes;
    uint32_t                      c_in;
    int                           act_f16;
    int                           use_udma;
    int                           use_hoisted_adain;
    const siren_conv_adain_ctx_t *adain;
    float                        *amax_out;
} siren_conv_stage_amax_job_t;

static inline void siren_conv_stage_and_amax_range(
    uint32_t tid, uint32_t start, uint32_t end, const siren_conv_stage_amax_job_t *j) {
    uint32_t row_bytes = j->row_bytes;
    uint32_t off = start * row_bytes;
    uint32_t len = (end - start) * row_bytes;
    if (len == 0u) return;
    if (!j->use_udma || siren_udma_copy_ddr_to_vtcm_coherent(tid, j->src + off, j->dst + off, len) != 0) {
        siren_hvx_memcpy(j->dst + off, j->src + off, len);
    }
    uint32_t c_in = j->c_in;
    if (j->adain) {
        float *base = (float *)(void *)j->dst;
        if (j->use_hoisted_adain) {
            siren_conv_adain_snake_hoisted_chunk(base, c_in, start, end, j->adain, j->amax_out);
        } else {
            for (uint32_t r = start; r < end; r++) {
                j->amax_out[r] = siren_conv_adain_snake_amax_row(
                    base + (size_t)r * c_in, c_in, j->adain);
            }
        }
    } else if (j->act_f16) {
        const uint16_t *base = (const uint16_t *)(const void *)j->dst;
        for (uint32_t r = start; r < end; r++) {
            j->amax_out[r] = siren_hvx_row_amax_f16(base + (size_t)r * c_in, c_in);
        }
    } else {
        const float *base = (const float *)(const void *)j->dst;
        for (uint32_t r = start; r < end; r++) {
            j->amax_out[r] = siren_hvx_row_amax_f32(base + (size_t)r * c_in, c_in);
        }
    }
}

SIREN_NOINLINE static void siren_conv_stage_and_amax_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    siren_conv_stage_and_amax_range(tid, start, end, (const siren_conv_stage_amax_job_t *)arg);
}

typedef struct {
    const void *src;
    uint16_t   *dst_f16;
    uint32_t    c_in;
    uint32_t    c_in_pad;
    float       inv_sa;
    int         act_f16;
} siren_conv_preconv_job_t;

SIREN_NOINLINE static void siren_conv_preconv_f16_slow_worker(
    uint32_t start, uint32_t end, const siren_conv_preconv_job_t *j) {
    uint32_t c_in = j->c_in;
    uint32_t c_in_pad = j->c_in_pad;
    HVX_Vector v_inv = siren_hvx_vsplat_f32(j->inv_sa);

    if (!j->act_f16) {
        const float *src_base = (const float *)j->src;
        if (c_in <= 32u && c_in_pad >= 64u && (c_in_pad & 63u) == 0u) {
            /* Fast masked-HVX path for narrow channels (e.g. c_in = 22): avoids 256B memset
             * and scalar gather for all rows with >= 32 floats remaining in [r, end). */
            int32_t mask_arr[32] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 32u; i++) mask_arr[i] = (i < c_in) ? -1 : 0;
            HVX_Vector v_mask = *(const HVX_Vector *)(const void *)mask_arr;
            HVX_Vector v_zero = Q6_V_vzero();
            uint32_t r = start;
            for (; r < end && (size_t)(end - r) * (size_t)c_in >= 32u; r++) {
                const float *sr = src_base + (size_t)r * c_in;
                uint16_t *dr = j->dst_f16 + (size_t)r * c_in_pad;
                HVX_Vector a0 = Q6_V_vand_VV(*(const HVX_UVector *)(const void *)sr, v_mask);
                *((HVX_Vector *)(void *)dr) = siren_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, v_inv), v_zero);
            }
            for (; r < end; r++) {
                const float *sr = src_base + (size_t)r * c_in;
                uint16_t *dr = j->dst_f16 + (size_t)r * c_in_pad;
                HVX_Vector a0, a1;
                siren_hmx_load_f32x64_partial(sr, c_in, &a0, &a1);
                *((HVX_Vector *)(void *)dr) = siren_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
            }
            return;
        }
        for (uint32_t r = start; r < end; r++) {
            const float *sr = src_base + (size_t)r * c_in;
            uint16_t *dr = j->dst_f16 + (size_t)r * c_in_pad;
            uint32_t c = 0u;
            for (; c + 64u <= c_in; c += 64u) {
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(sr + c +  0u);
                HVX_Vector a1 = *(const HVX_UVector *)(const void *)(sr + c + 32u);
                HVX_Vector v_hf = siren_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
                *((HVX_Vector *)(void *)(dr + c)) = v_hf;
            }
            if (c < c_in) {
                HVX_Vector a0, a1;
                siren_hmx_load_f32x64_partial(sr + c, c_in - c, &a0, &a1);
                HVX_Vector v_hf = siren_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
                *((HVX_Vector *)(void *)(dr + c)) = v_hf;
            }
        }
    } else {
        const uint16_t *src_base = (const uint16_t *)j->src;
        int need_scale = (j->inv_sa != 1.0f);
        for (uint32_t r = start; r < end; r++) {
            const uint16_t *sr = src_base + (size_t)r * c_in;
            uint16_t *dr = j->dst_f16 + (size_t)r * c_in_pad;
            uint32_t c = 0u;
            for (; c + 64u <= c_in; c += 64u) {
                HVX_Vector v_in = *(const HVX_UVector *)(const void *)(sr + c);
                if (need_scale) {
                    HVX_VectorPair vp = siren_hvx_f16_to_f32_pair(v_in);
                    v_in = siren_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp), v_inv),
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp), v_inv));
                }
                *((HVX_Vector *)(void *)(dr + c)) = v_in;
            }
            if (c < c_in) {
                uint16_t buf[64] __attribute__((aligned(128)));
                siren_memset_zero(buf, sizeof(buf));
                siren_memcpy_u8(buf, sr + c, (size_t)(c_in - c) * 2u);
                HVX_Vector v_in = *(const HVX_Vector *)(const void *)buf;
                if (need_scale) {
                    HVX_VectorPair vp = siren_hvx_f16_to_f32_pair(v_in);
                    v_in = siren_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp), v_inv),
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp), v_inv));
                }
                *((HVX_Vector *)(void *)(dr + c)) = v_in;
            }
        }
    }
}

static inline void siren_conv_preconv_f16_range(
    uint32_t start, uint32_t end, const siren_conv_preconv_job_t *j) {
    uint32_t c_in = j->c_in;

    /* Spill-free, call-free hardware loop0 fast path for aligned FP32 C % 64 == 0. */
    if (!j->act_f16 && (c_in & 63u) == 0u &&
        ((((uintptr_t)j->src | (uintptr_t)j->dst_f16) & 127u) == 0u)) {
        HVX_Vector v_inv = siren_hvx_vsplat_f32(j->inv_sa);
        uint32_t n64 = c_in >> 6;
        const float *src_base = (const float *)j->src;
        uint16_t *dst_base = j->dst_f16;
        for (uint32_t r = start; r < end; r++) {
            const HVX_Vector *sr = (const HVX_Vector *)(const void *)(src_base + (size_t)r * c_in);
            HVX_Vector *dr = (HVX_Vector *)(void *)(dst_base + (size_t)r * c_in);
            for (uint32_t k = 0u; k < n64; k++) {
                HVX_Vector a0 = sr[k * 2u + 0u];
                HVX_Vector a1 = sr[k * 2u + 1u];
                dr[k] = siren_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
            }
        }
        return;
    }

    siren_conv_preconv_f16_slow_worker(start, end, j);
}

SIREN_NOINLINE static void siren_conv_preconv_f16_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    siren_conv_preconv_f16_range(start, end, (const siren_conv_preconv_job_t *)arg);
}

/* Pre-shuffle adjacent FP16 rows (r, r+1) ONCE per window row for stride == 1 convs.
 * Because s1 == s0 + 1 for ALL dilations when stride == 1, interior taps become pure aligned
 * 128B HVX copies with ZERO Q6_W_vshuff_VVR inside the tap loop.
 * Requires (c_in_pad & 63u) == 0u and 128B-aligned stage_f16 / pre_shuff. */
typedef struct {
    const uint16_t *stage_f16;
    HVX_Vector     *pre_shuff;
    uint32_t        c_in_pad;
    uint32_t        kc;
} siren_conv_preshuff_job_t;

static inline void siren_conv_preshuff_range(
    uint32_t start, uint32_t end, const siren_conv_preshuff_job_t *j) {
    uint32_t c_in_pad = j->c_in_pad;
    uint32_t kc = j->kc;
    for (uint32_t r = start; r < end; r++) {
        const uint16_t *p0 = j->stage_f16 + (size_t)r * c_in_pad;
        const uint16_t *p1 = p0 + c_in_pad;
        HVX_Vector *dst = j->pre_shuff + (size_t)r * kc;
        for (uint32_t kci = 0u; kci < kc; kci += 2u) {
            uint32_t c = kci * 32u;
            HVX_Vector v0 = *(const HVX_Vector *)(const void *)(p0 + c);
            HVX_Vector v1 = *(const HVX_Vector *)(const void *)(p1 + c);
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            dst[kci + 0u] = Q6_V_lo_W(vp);
            dst[kci + 1u] = Q6_V_hi_W(vp);
        }
    }
}

SIREN_NOINLINE static void siren_conv_preshuff_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    siren_conv_preshuff_range(start, end, (const siren_conv_preshuff_job_t *)arg);
}

typedef struct {
    const uint16_t   *stage_f16;
    const HVX_Vector *pre_shuff; /* NULL => standard vshuff path */
    uint32_t          c_in_pad;
    uint32_t          kc;
    uint32_t          b0;
    uint32_t          m_valid;
    uint32_t          tap_start;
    uint32_t          tap_cnt;
    uint32_t          stride;
    uint32_t          pad;
    uint32_t          dilation;
    int32_t           s_lo;
    int32_t           s_hi;
    uint16_t         *act_tiles;
} siren_hmx_pack_conv_preconv_job_t;

static inline void siren_hmx_pack_conv_preconv_range(
    uint32_t start, uint32_t end, const siren_hmx_pack_conv_preconv_job_t *j) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t kc = j->kc;
    uint32_t c_in_pad = j->c_in_pad;
    uint32_t k_eff_tiles = j->tap_cnt * kc;
    const HVX_Vector *pre_shuff = j->pre_shuff;
    int32_t s_lo = j->s_lo;
    int32_t s_hi = j->s_hi;

    if (pre_shuff && j->stride == 1u) {
        int32_t s_hi_m1 = s_hi - 1;
        uint32_t dil = j->dilation;
        int32_t pad_i = (int32_t)j->pad;
        for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
            uint32_t mt = pair_idx >> 4;
            uint32_t r1_half = pair_idx & 15u;
            uint32_t m0 = mt * 32u + r1_half * 2u;
            uint32_t m1 = m0 + 1u;
            uint32_t to0 = j->b0 + m0;
            uint16_t *mt_base = j->act_tiles + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;
            int both_valid = (m1 < j->m_valid);

            for (uint32_t ti = 0u; ti < j->tap_cnt; ti++) {
                uint32_t tap = j->tap_start + ti;
                int32_t s0 = (int32_t)(to0 + tap * dil) - pad_i;
                uint16_t *tap_dst = mt_base + (size_t)ti * kc * SIREN_HMX_TILE_ELMS;

                if (both_valid && s0 >= s_lo && s0 < s_hi_m1) {
                    const HVX_Vector *ps = pre_shuff + (size_t)(uint32_t)(s0 - s_lo) * kc;
                    for (uint32_t kci = 0u; kci < kc; kci++) {
                        ((HVX_Vector *)(void *)(tap_dst + (size_t)kci * SIREN_HMX_TILE_ELMS))[r1_half] = ps[kci];
                    }
                    continue;
                }

                int32_t s1 = s0 + 1;
                const uint16_t *p0 = (m0 < j->m_valid && s0 >= s_lo && s0 < s_hi)
                    ? j->stage_f16 + (size_t)(uint32_t)(s0 - s_lo) * c_in_pad : NULL;
                const uint16_t *p1 = (both_valid && s1 >= s_lo && s1 < s_hi)
                    ? j->stage_f16 + (size_t)(uint32_t)(s1 - s_lo) * c_in_pad : NULL;
                if (!p0 && !p1) {
                    for (uint32_t kci = 0u; kci < kc; kci++) {
                        ((HVX_Vector *)(void *)(tap_dst + (size_t)kci * SIREN_HMX_TILE_ELMS))[r1_half] = v_zero;
                    }
                    continue;
                }
                for (uint32_t kci = 0u; kci < kc; kci += 2u) {
                    uint32_t c = kci * 32u;
                    HVX_Vector v0 = p0 ? *(const HVX_Vector *)(const void *)(p0 + c) : v_zero;
                    HVX_Vector v1 = p1 ? *(const HVX_Vector *)(const void *)(p1 + c) : v_zero;
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                    ((HVX_Vector *)(void *)(tap_dst + (size_t)(kci + 0u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                    ((HVX_Vector *)(void *)(tap_dst + (size_t)(kci + 1u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
                }
            }
        }
        return;
    }

    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t r1_half = pair_idx & 15u;
        uint32_t m0 = mt * 32u + r1_half * 2u;
        uint32_t m1 = m0 + 1u;
        uint32_t to0 = j->b0 + m0;
        uint32_t to1 = j->b0 + m1;
        uint16_t *mt_base = j->act_tiles + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;

        for (uint32_t ti = 0u; ti < j->tap_cnt; ti++) {
            uint32_t tap = j->tap_start + ti;
            int64_t s0 = (m0 < j->m_valid)
                ? ((int64_t)((uint64_t)to0 * (uint64_t)j->stride + (uint64_t)tap * (uint64_t)j->dilation) - (int64_t)j->pad)
                : ((int64_t)s_lo - 1);
            int64_t s1 = (m1 < j->m_valid)
                ? ((int64_t)((uint64_t)to1 * (uint64_t)j->stride + (uint64_t)tap * (uint64_t)j->dilation) - (int64_t)j->pad)
                : ((int64_t)s_lo - 1);
            const uint16_t *p0 = (s0 >= (int64_t)s_lo && s0 < (int64_t)s_hi)
                ? j->stage_f16 + (size_t)(uint64_t)(s0 - (int64_t)s_lo) * c_in_pad : NULL;
            const uint16_t *p1 = (s1 >= (int64_t)s_lo && s1 < (int64_t)s_hi)
                ? j->stage_f16 + (size_t)(uint64_t)(s1 - (int64_t)s_lo) * c_in_pad : NULL;
            uint16_t *tap_dst = mt_base + (size_t)ti * kc * SIREN_HMX_TILE_ELMS;

            if (!p0 && !p1) {
                for (uint32_t kci = 0u; kci < kc; kci++) {
                    ((HVX_Vector *)(void *)(tap_dst + (size_t)kci * SIREN_HMX_TILE_ELMS))[r1_half] = v_zero;
                }
                continue;
            }

            uint32_t kci = 0u;
            for (; kci + 1u < kc; kci += 2u) {
                uint32_t c = kci * 32u;
                HVX_Vector v0 = p0 ? *(const HVX_Vector *)(const void *)(p0 + c) : v_zero;
                HVX_Vector v1 = p1 ? *(const HVX_Vector *)(const void *)(p1 + c) : v_zero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                ((HVX_Vector *)(void *)(tap_dst + (size_t)(kci + 0u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(tap_dst + (size_t)(kci + 1u) * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (kci < kc) {
                uint32_t c = kci * 32u;
                HVX_Vector v0 = p0 ? *(const HVX_Vector *)(const void *)(p0 + c) : v_zero;
                HVX_Vector v1 = p1 ? *(const HVX_Vector *)(const void *)(p1 + c) : v_zero;
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                ((HVX_Vector *)(void *)(tap_dst + (size_t)kci * SIREN_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        }
    }
}

SIREN_NOINLINE static void siren_hmx_pack_conv_preconv_f16_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    siren_hmx_pack_conv_preconv_range(start, end, (const siren_hmx_pack_conv_preconv_job_t *)arg);
}

typedef struct {
    uint8_t *buf;
    float   *amax;
    uint32_t max_rows;
    int32_t  saved_lo;
    int32_t  saved_hi;
    int      valid;
} siren_conv_halo_ctx_t;

static void siren_conv_prepare_window(
    const void                   *x,
    uint32_t                      t_in,
    uint32_t                      t_out,
    uint32_t                      c_in,
    uint32_t                      kc,
    uint32_t                      b0,
    uint32_t                      bt_step,
    uint32_t                      m_valid,
    uint32_t                      kernel,
    uint32_t                      stride,
    uint32_t                      pad,
    uint32_t                      dilation,
    int                           act_f16,
    int                           use_udma,
    int                           no_b2_conv,
    uint32_t                      scratch_avail,
    const siren_conv_adain_ctx_t *adain,
    siren_conv_halo_ctx_t        *halo,
    float                        *sa_dst,
    float                        *inv_sa_dst,
    int                          *uniform_sa_out,
    uint16_t                     *act_base) {
    size_t elem_sz = act_f16 ? 2u : 4u;
    uint32_t k_eff_tiles = kernel * kc;
    uint32_t nm = ((m_valid + 31u) & ~31u) >> 5;
    *uniform_sa_out = 0;

    int64_t s_lo_raw64 = (int64_t)((uint64_t)b0 * (uint64_t)stride) - (int64_t)pad;
    int64_t s_hi_raw64 = (int64_t)((uint64_t)(b0 + m_valid - 1u) * (uint64_t)stride +
                                   (uint64_t)(kernel - 1u) * (uint64_t)dilation) - (int64_t)pad + 1;
    int64_t s_lo64 = (s_lo_raw64 < 0) ? 0 : s_lo_raw64;
    int64_t s_hi64 = (s_hi_raw64 > (int64_t)t_in) ? (int64_t)t_in : s_hi_raw64;
    int32_t s_lo = (int32_t)s_lo64;
    int32_t s_hi = (int32_t)s_hi64;
    uint32_t win_rows = (s_hi > s_lo) ? (uint32_t)(s_hi - s_lo) : 0u;
    uint64_t win_bytes64 = (uint64_t)win_rows * (uint64_t)c_in * elem_sz;

    uint8_t *stage_buf = (win_rows > 0u &&
                          win_rows <= SIREN_CONV_MAX_WIN_ROWS &&
                          win_bytes64 <= (uint64_t)scratch_avail)
        ? siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, (uint32_t)win_bytes64)
        : NULL;

    if (stage_buf) {
        uint32_t row_bytes = c_in * (uint32_t)elem_sz;
        uint32_t reuse_rows = 0u;
        if (halo && halo->valid && s_lo >= halo->saved_lo && s_lo < halo->saved_hi) {
            uint32_t avail_halo = (uint32_t)(halo->saved_hi - s_lo);
            reuse_rows = (avail_halo < win_rows) ? avail_halo : win_rows;
            uint32_t h_off = (uint32_t)(s_lo - halo->saved_lo) * row_bytes;
            siren_hvx_memcpy(stage_buf, halo->buf + h_off, (size_t)reuse_rows * row_bytes);
            siren_memcpy_u8(g_conv_row_amax,
                            halo->amax + (uint32_t)(s_lo - halo->saved_lo),
                            (size_t)reuse_rows * sizeof(float));
        }

        uint32_t fetch_rows = win_rows - reuse_rows;
        if (fetch_rows > 0u) {
            /* H1/H3: disable concurrent UDMA staging unless both base pointer and row stride are 128B-aligned. */
            int stage_udma = use_udma && ((row_bytes & 127u) == 0u) && (((uintptr_t)x & 127u) == 0u);
            int use_hoisted = (!no_b2_conv && adain && adain->use_affine &&
                               (c_in & 63u) == 0u && (((uintptr_t)stage_buf & 127u) == 0u));
            siren_conv_stage_amax_job_t sj = {
                (const uint8_t *)x + (size_t)(uint32_t)(s_lo + (int32_t)reuse_rows) * row_bytes,
                stage_buf + (size_t)reuse_rows * row_bytes,
                row_bytes,
                c_in,
                act_f16,
                stage_udma,
                use_hoisted,
                adain,
                g_conv_row_amax + reuse_rows
            };
            if (fetch_rows >= 4u) {
                siren_parallel_for(fetch_rows, siren_conv_stage_and_amax_worker, &sj);
            } else {
                siren_conv_stage_and_amax_worker(0u, 1u, 0u, fetch_rows, &sj);
            }
        }

        /* Save overlapping post-adain_snake halo rows for the next b0 chunk before returning. */
        if (halo) {
            halo->valid = 0;
            if (b0 + bt_step < t_out) {
                int64_t next_s_lo_raw64 = (int64_t)((uint64_t)(b0 + bt_step) * (uint64_t)stride) - (int64_t)pad;
                int64_t next_s_lo64 = (next_s_lo_raw64 < 0) ? 0 : next_s_lo_raw64;
                if (next_s_lo64 >= (int64_t)s_lo && next_s_lo64 < (int64_t)s_hi) {
                    uint32_t save_cnt = (uint32_t)((int64_t)s_hi - next_s_lo64);
                    if (save_cnt > 0u && save_cnt <= halo->max_rows) {
                        uint32_t src_row = (uint32_t)(next_s_lo64 - (int64_t)s_lo);
                        siren_hvx_memcpy(halo->buf,
                                         stage_buf + (size_t)src_row * row_bytes,
                                         (size_t)save_cnt * row_bytes);
                        siren_memcpy_u8(halo->amax,
                                        g_conv_row_amax + src_row,
                                        (size_t)save_cnt * sizeof(float));
                        halo->saved_lo = (int32_t)next_s_lo64;
                        halo->saved_hi = s_hi;
                        halo->valid = 1;
                    }
                }
            }
        }

        float win_max = 0.0f;
        float min_nz = 0.0f;
        for (uint32_t r = 0u; r < win_rows; r++) {
            float a = g_conv_row_amax[r];
            if (a > win_max) win_max = a;
            if (a > 0.0f && (min_nz == 0.0f || a < min_nz)) min_nz = a;
        }
        int use_single_scale = (win_max == 0.0f) ||
                               (min_nz > 0.0f && min_nz >= win_max * 0.00390625f);

        if (use_single_scale) {
            float win_sa, win_inv_sa;
            siren_pow2_scale_for_max(win_max, &win_sa, &win_inv_sa);

            /* Direct zero-copy fast path when FP16 input is already 128B-row-aligned and unscaled */
            const uint16_t *preconv_f16 = NULL;
            uint32_t c_in_pad = (c_in + 63u) & ~63u;
            uint64_t ps_off64 = (win_bytes64 + 127u) & ~(uint64_t)127u;
            if (act_f16 && !adain && win_inv_sa == 1.0f && (c_in & 63u) == 0u) {
                preconv_f16 = (const uint16_t *)(const void *)stage_buf;
                c_in_pad = c_in;
            } else {
                uint64_t f16_off64 = (win_bytes64 + 127u) & ~(uint64_t)127u;
                uint64_t f16_bytes64 = (uint64_t)win_rows * (uint64_t)c_in_pad * 2u;
                if (f16_off64 <= (uint64_t)scratch_avail &&
                    f16_bytes64 <= (uint64_t)scratch_avail - f16_off64) {
                    uint16_t *dst_f16 = (uint16_t *)(void *)(stage_buf + (uint32_t)f16_off64);
                    siren_conv_preconv_job_t cvj = {
                        stage_buf, dst_f16, c_in, c_in_pad, win_inv_sa, act_f16
                    };
                    if (win_rows >= 4u) {
                        siren_parallel_for(win_rows, siren_conv_preconv_f16_worker, &cvj);
                    } else {
                        siren_conv_preconv_f16_worker(0u, 1u, 0u, win_rows, &cvj);
                    }
                    preconv_f16 = dst_f16;
                    ps_off64 = (f16_off64 + f16_bytes64 + 127u) & ~(uint64_t)127u;
                }
            }

            if (preconv_f16) {
                for (uint32_t m = 0u; m < m_valid; m++) {
                    sa_dst[m] = win_sa;
                    inv_sa_dst[m] = win_inv_sa;
                }
                *uniform_sa_out = 1;

                HVX_Vector *pre_shuff = NULL;
                if (!no_b2_conv && stride == 1u && (c_in & 63u) == 0u && win_rows >= 2u &&
                    (uint64_t)t_out + (uint64_t)(kernel - 1u) * (uint64_t)dilation <= 0x7fffffffull) {
                    uint64_t ps_bytes64 = (uint64_t)(win_rows - 1u) * (uint64_t)kc * 128u;
                    if (ps_off64 <= (uint64_t)scratch_avail &&
                        ps_bytes64 <= (uint64_t)scratch_avail - ps_off64) {
                        pre_shuff = (HVX_Vector *)(void *)(stage_buf + (uint32_t)ps_off64);
                        siren_conv_preshuff_job_t psj = { preconv_f16, pre_shuff, c_in_pad, kc };
                        if (win_rows - 1u >= 4u) {
                            siren_parallel_for(win_rows - 1u, siren_conv_preshuff_worker, &psj);
                        } else {
                            siren_conv_preshuff_range(0u, win_rows - 1u, &psj);
                        }
                    }
                }

                siren_hmx_pack_conv_preconv_job_t ppj = {
                    preconv_f16, pre_shuff, c_in_pad, kc, b0, m_valid,
                    0u, kernel, stride, pad, dilation, s_lo, s_hi, act_base
                };
                if (nm * 16u >= 16u && (nm >= 2u || k_eff_tiles >= 8u)) {
                    siren_parallel_for(nm * 16u, siren_hmx_pack_conv_preconv_f16_worker, &ppj);
                } else {
                    siren_hmx_pack_conv_preconv_f16_worker(0u, 1u, 0u, nm * 16u, &ppj);
                }
                return;
            }
        }

        for (uint32_t m = 0u; m < m_valid; m++) {
            uint32_t to = b0 + m;
            float amax = 0.0f;
            for (uint32_t tap = 0u; tap < kernel; tap++) {
                int32_t s = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
                if (s < s_lo || s >= s_hi) continue;
                float a = g_conv_row_amax[(uint32_t)(s - s_lo)];
                if (a > amax) amax = a;
            }
            siren_pow2_scale_for_max(amax, &sa_dst[m], &inv_sa_dst[m]);
        }

        /* stage_buf is already adain_snake-transformed in-place when adain != NULL */
        siren_hmx_pack_conv_job_t pj = {
            stage_buf, t_in, t_out, c_in, kc, b0, m_valid,
            0u, kernel, stride, pad, dilation, s_lo, s_hi, act_f16, act_base, inv_sa_dst, NULL
        };
        if (nm * 16u >= 16u && (nm >= 2u || k_eff_tiles >= 8u)) {
            siren_parallel_for(nm * 16u, siren_hmx_pack_conv_worker, &pj);
        } else {
            siren_hmx_pack_conv_worker(0u, 1u, 0u, nm * 16u, &pj);
        }
    } else {
        if (halo) halo->valid = 0;
        for (uint32_t m = 0u; m < m_valid; m++) {
            uint32_t to = b0 + m;
            float amax = 0.0f;
            for (uint32_t tap = 0u; tap < kernel; tap++) {
                int32_t s = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
                if (s < 0 || (uint32_t)s >= t_in) continue;
                float a = 0.0f;
                if (adain) {
                    const float *xr = (const float *)x + (size_t)(uint32_t)s * c_in;
                    for (uint32_t c = 0u; c < c_in; c++) {
                        float yv = siren_adain_snake_eval_scalar(
                            xr[c], c, adain->use_affine, adain->alpha, adain->inv_alpha);
                        float av = siren_fabsf(yv);
                        if (av > a) a = av;
                    }
                } else {
                    a = act_f16
                        ? siren_hvx_row_amax_f16((const uint16_t *)x + (size_t)(uint32_t)s * c_in, c_in)
                        : siren_hvx_row_amax_f32((const float *)x + (size_t)(uint32_t)s * c_in, c_in);
                }
                if (a > amax) amax = a;
            }
            siren_pow2_scale_for_max(amax, &sa_dst[m], &inv_sa_dst[m]);
        }

        siren_hmx_pack_conv_job_t pj = {
            x, t_in, t_out, c_in, kc, b0, m_valid,
            0u, kernel, stride, pad, dilation, 0, (int32_t)t_in, act_f16, act_base, inv_sa_dst, adain
        };
        if (nm * 16u >= 16u && (nm >= 2u || k_eff_tiles >= 8u)) {
            siren_parallel_for(nm * 16u, siren_hmx_pack_conv_worker, &pj);
        } else {
            siren_hmx_pack_conv_worker(0u, 1u, 0u, nm * 16u, &pj);
        }
    }
}

/* 4-thread coherent UDMA workers for VTCM-staged conv1d residual (d2v) and output (v2d). */
SIREN_NOINLINE static void siren_conv_udma_d2v_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_conv_udma_job_t *j = (const siren_conv_udma_job_t *)arg;
    uint32_t off = start * j->row_bytes;
    uint32_t len = (end - start) * j->row_bytes;
    if (len == 0u) return;
    if (siren_udma_copy_ddr_to_vtcm_coherent(tid, j->src + off, j->dst + off, len) != 0) {
        siren_hvx_memcpy(j->dst + off, j->src + off, len);
    }
}

SIREN_NOINLINE static void siren_conv_udma_v2d_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_conv_udma_job_t *j = (const siren_conv_udma_job_t *)arg;
    uint32_t off = start * j->row_bytes;
    uint32_t len = (end - start) * j->row_bytes;
    if (len == 0u) return;
    if (siren_udma_copy_vtcm_to_ddr_coherent(tid, j->src + off, j->dst + off, len) != 0) {
        siren_hvx_memcpy(j->dst + off, j->src + off, len);
    }
}

/* Dedicated, branch-free, spill-free FP32 VTCM-staged output tile unpack worker.
 * Uses native Hexagon v75 Q6_Wqf32_vmpy_VhfVhf unpack + hoisted uniform scale.
 * Expects vtcm_out 128B-aligned, c_out % 32 == 0, !act_f16, !use_leaky. */
static inline void siren_hmx_unpack_f32_vtcm_tile(
    const HVX_Vector *tile_vecs,
    float            *dst_base,
    uint32_t          c_out,
    uint32_t          lm_end,
    const float      *sa_m0,
    HVX_Vector        v_sw,
    HVX_Vector        v_bias,
    int               has_residual,
    int               do_stats,
    int               uniform_sa,
    int               no_fast,
    float            *ss_n0,
    float            *sq_n0,
    volatile int32_t *nonfinite_flag) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_exp_mask = Q6_Vh_vsplat_R(0x7c00);
    const HVX_Vector v_odd_mask = Q6_V_vsplat_R(0x00007c00);
    HVX_VectorPred q_nf = siren_hvx_q_zero();
    HVX_Vector v_acc_s = v_zero;
    HVX_Vector v_acc_q = v_zero;

    if (!no_fast) {
        const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
        HVX_Vector vs_u_q = uniform_sa
            ? Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[0]))
            : v_zero;
        if (lm_end == 32u) {
            for (uint32_t p = 0u; p < 16u; p++) {
                HVX_Vector v_raw = tile_vecs[p];
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_exp_mask), v_exp_mask);
                HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_raw, v_one_hf);
                float *d0 = dst_base + (size_t)(p * 2u + 0u) * c_out;
                float *d1 = dst_base + (size_t)(p * 2u + 1u) * c_out;
                HVX_Vector vs0_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[p * 2u + 0u]));
                HVX_Vector vs1_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[p * 2u + 1u]));
                HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pf), vs0_q), v_bias);
                HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pf), vs1_q), v_bias);
                if (has_residual) {
                    q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, *(const HVX_Vector *)(const void *)d0);
                    q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, *(const HVX_Vector *)(const void *)d1);
                }
                if (do_stats) {
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q0);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q0, q0));
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q1);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q1, q1));
                }
                *(HVX_Vector *)(void *)d0 = Q6_Vsf_equals_Vqf32(q0);
                *(HVX_Vector *)(void *)d1 = Q6_Vsf_equals_Vqf32(q1);
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_Vector v_raw = tile_vecs[lm >> 1];
                HVX_Vector v_vm = (lm + 1u < lm_end) ? v_exp_mask : v_odd_mask;
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
                HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_raw, v_one_hf);
                float *d0 = dst_base + (size_t)lm * c_out;
                HVX_Vector vs0_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[lm]));
                HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pf), vs0_q), v_bias);
                if (has_residual) {
                    q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, *(const HVX_Vector *)(const void *)d0);
                }
                if (do_stats) {
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q0);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q0, q0));
                }
                *(HVX_Vector *)(void *)d0 = Q6_Vsf_equals_Vqf32(q0);
                if (lm + 1u < lm_end) {
                    float *d1 = d0 + c_out;
                    HVX_Vector vs1_q = uniform_sa ? vs_u_q : Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[lm + 1u]));
                    HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pf), vs1_q), v_bias);
                    if (has_residual) {
                        q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, *(const HVX_Vector *)(const void *)d1);
                    }
                    if (do_stats) {
                        v_acc_s = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_s, q1);
                        v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_Vqf32Vqf32(q1, q1));
                    }
                    *(HVX_Vector *)(void *)d1 = Q6_Vsf_equals_Vqf32(q1);
                }
            }
        }
    } else {
        if (lm_end == 32u) {
            for (uint32_t p = 0u; p < 16u; p++) {
                HVX_Vector v_raw = tile_vecs[p];
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_exp_mask), v_exp_mask);
                HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(v_raw);
                HVX_VectorPair pf = siren_hvx_f16_to_f32_pair(v_dealt);
                float *d0 = dst_base + (size_t)(p * 2u + 0u) * c_out;
                float *d1 = dst_base + (size_t)(p * 2u + 1u) * c_out;
                HVX_Vector vs0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[p * 2u + 0u])));
                HVX_Vector vs1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[p * 2u + 1u])));
                HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), vs0), v_bias));
                HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), vs1), v_bias));
                if (has_residual) {
                    sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sf0, *(const HVX_Vector *)(const void *)d0));
                    sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sf1, *(const HVX_Vector *)(const void *)d1));
                }
                if (do_stats) {
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, sf0);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(sf0, sf0));
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, sf1);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(sf1, sf1));
                }
                *(HVX_Vector *)(void *)d0 = sf0;
                *(HVX_Vector *)(void *)d1 = sf1;
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_Vector v_raw = tile_vecs[lm >> 1];
                HVX_Vector v_vm = (lm + 1u < lm_end) ? v_exp_mask : v_odd_mask;
                q_nf = Q6_Q_vcmp_eqor_QVhVh(q_nf, Q6_V_vand_VV(v_raw, v_vm), v_exp_mask);
                HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(v_raw);
                HVX_VectorPair pf = siren_hvx_f16_to_f32_pair(v_dealt);
                float *d0 = dst_base + (size_t)lm * c_out;
                HVX_Vector vs0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[lm])));
                HVX_Vector sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), vs0), v_bias));
                if (has_residual) {
                    sf0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sf0, *(const HVX_Vector *)(const void *)d0));
                }
                if (do_stats) {
                    v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, sf0);
                    v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(sf0, sf0));
                }
                *(HVX_Vector *)(void *)d0 = sf0;
                if (lm + 1u < lm_end) {
                    float *d1 = d0 + c_out;
                    HVX_Vector vs1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, siren_hvx_vsplat_f32(sa_m0[lm + 1u])));
                    HVX_Vector sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), vs1), v_bias));
                    if (has_residual) {
                        sf1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(sf1, *(const HVX_Vector *)(const void *)d1));
                    }
                    if (do_stats) {
                        v_acc_s = Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, sf1);
                        v_acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc_q, Q6_Vqf32_vmpy_VsfVsf(sf1, sf1));
                    }
                    *(HVX_Vector *)(void *)d1 = sf1;
                }
            }
        }
    }

    if (do_stats) {
        HVX_Vector v_ps = *(const HVX_UVector *)(const void *)ss_n0;
        HVX_Vector v_pq = *(const HVX_UVector *)(const void *)sq_n0;
        *(HVX_UVector *)(void *)ss_n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_acc_s, v_ps));
        *(HVX_UVector *)(void *)sq_n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_acc_q, v_pq));
    }
    if (nonfinite_flag && siren_hvx_q_any_set(q_nf)) {
        __atomic_store_n(nonfinite_flag, 1, __ATOMIC_RELAXED);
    }
}

SIREN_NOINLINE static void siren_hmx_unpack_f32_vtcm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_hmx_unpack_f32_vtcm_job_t *j = (const siren_hmx_unpack_f32_vtcm_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t nm = j->nm;
    uint32_t c_out = j->c_out;
    uint32_t m_valid = j->m_valid;
    uint32_t nt0 = j->nt0;
    float *ss = g_conv_thr_sum[tid];
    float *sq = g_conv_thr_sq[tid];

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t nt_i = idx / nm;
        uint32_t mt = idx - nt_i * nm;
        uint32_t n0 = (nt0 + nt_i) * 32u;
        uint32_t m0 = mt * 32u;
        uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
        if (lm_end == 0u) continue;
        const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)(j->out_base + (size_t)idx * SIREN_HMX_TILE_ELMS);
        float *dst_base = j->vtcm_out + (size_t)m0 * c_out + n0;
        HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(j->sw + n0);
        HVX_Vector v_bias = j->bias ? *(const HVX_UVector *)(const void *)(j->bias + n0) : v_zero;
        if (j->has_residual) {
            if (j->do_stats) {
                siren_hmx_unpack_f32_vtcm_tile(tile_vecs, dst_base, c_out, lm_end, j->sa + m0, v_sw, v_bias, 1, 1, j->uniform_sa, j->no_fast, ss + n0, sq + n0, j->nonfinite_flag);
            } else {
                siren_hmx_unpack_f32_vtcm_tile(tile_vecs, dst_base, c_out, lm_end, j->sa + m0, v_sw, v_bias, 1, 0, j->uniform_sa, j->no_fast, NULL, NULL, j->nonfinite_flag);
            }
        } else {
            if (j->do_stats) {
                siren_hmx_unpack_f32_vtcm_tile(tile_vecs, dst_base, c_out, lm_end, j->sa + m0, v_sw, v_bias, 0, 1, j->uniform_sa, j->no_fast, ss + n0, sq + n0, j->nonfinite_flag);
            } else {
                siren_hmx_unpack_f32_vtcm_tile(tile_vecs, dst_base, c_out, lm_end, j->sa + m0, v_sw, v_bias, 0, 0, j->uniform_sa, j->no_fast, NULL, NULL, j->nonfinite_flag);
            }
        }
    }
}

/* Single-pass tiled unpack: each thread owns a disjoint set of mt row-tiles and runs
 * d2v(residual) -> unpack(all nt_i) -> v2d(y) inside its own 32*c_out*4 B VTCM buffer
 * with ZERO barriers between UDMA and HVX! */
static inline void siren_conv_unpack_tiled_range(
    uint32_t          tid,
    uint32_t          mt_start,
    uint32_t          mt_step,
    uint32_t          mt_end,
    uint32_t          nm,
    const uint16_t   *out_src,
    float            *vtcm_thr,
    uint32_t          nt,
    uint32_t          m_valid,
    uint32_t          c_out,
    const float      *sa,
    const float      *sw,
    const float      *bias,
    const uint8_t    *residual,
    int               do_stats,
    int               uniform_sa,
    int               no_fast,
    volatile int32_t *nonfinite_flag,
    uint8_t          *y) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t out_row_bytes = c_out * (uint32_t)sizeof(float);
    float *ss = g_conv_thr_sum[tid];
    float *sq = g_conv_thr_sq[tid];
    int has_res = (residual != NULL);

    for (uint32_t mt = mt_start; mt < mt_end; mt += mt_step) {
        uint32_t m0 = mt * 32u;
        uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
        if (lm_end == 0u) continue;
        uint32_t tile_bytes = lm_end * out_row_bytes;
        uint32_t ddr_off = m0 * out_row_bytes;
        if (has_res) {
            if (siren_udma_copy_ddr_to_vtcm_coherent(tid, residual + ddr_off, vtcm_thr, tile_bytes) != 0) {
                siren_hvx_memcpy(vtcm_thr, residual + ddr_off, tile_bytes);
            }
        }
        for (uint32_t nt_i = 0u; nt_i < nt; nt_i++) {
            uint32_t n0 = nt_i * 32u;
            const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)(
                out_src + (size_t)(nt_i * nm + mt) * SIREN_HMX_TILE_ELMS);
            HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
            HVX_Vector v_bias = bias ? *(const HVX_UVector *)(const void *)(bias + n0) : v_zero;
            siren_hmx_unpack_f32_vtcm_tile(
                tile_vecs, vtcm_thr + n0, c_out, lm_end, sa + m0, v_sw, v_bias,
                has_res, do_stats, uniform_sa, no_fast,
                do_stats ? (ss + n0) : NULL,
                do_stats ? (sq + n0) : NULL,
                nonfinite_flag);
        }
        if (siren_udma_copy_vtcm_to_ddr_coherent(tid, vtcm_thr, y + ddr_off, tile_bytes) != 0) {
            siren_hvx_memcpy(y + ddr_off, vtcm_thr, tile_bytes);
        }
    }
}

typedef struct {
    const uint16_t   *out_src;
    uint8_t          *vtcm_base;
    uint32_t          thr_tile_bytes;
    uint32_t          nt;
    uint32_t          nm;
    uint32_t          m_valid;
    uint32_t          c_out;
    const float      *sa;
    const float      *sw;
    const float      *bias;
    const uint8_t    *residual;
    int               do_stats;
    int               uniform_sa;
    int               no_fast;
    volatile int32_t *nonfinite_flag;
    uint8_t          *y;
} siren_conv_unpack_tiled_job_t;

SIREN_NOINLINE static void siren_conv_unpack_tiled_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_conv_unpack_tiled_job_t *j = (const siren_conv_unpack_tiled_job_t *)arg;
    float *vtcm_thr = (float *)(void *)(j->vtcm_base + (size_t)tid * j->thr_tile_bytes);
    siren_conv_unpack_tiled_range(
        tid, start, 1u, end, j->nm, j->out_src, vtcm_thr, j->nt, j->m_valid, j->c_out,
        j->sa, j->sw, j->bias, j->residual, j->do_stats, j->uniform_sa, j->no_fast,
        j->nonfinite_flag, j->y);
}

static void siren_conv_unpack_batch(
    const uint16_t   *out_src,
    uint32_t          nt0,
    uint32_t          sub_cnt,
    uint32_t          nt_total,
    uint32_t          nm,
    uint32_t          m_valid,
    uint32_t          c_out,
    const float      *sa,
    const float      *sw,
    const float      *bias,
    const void       *residual,
    int               act_f16,
    int               use_leaky,
    float             slope,
    int               do_stats,
    int               use_thr_stats,
    int               use_udma,
    uint32_t          scratch_avail,
    int               uniform_sa,
    int               no_fast,
    int               no_b2_conv,
    float            *stats_sum,
    float            *stats_sq,
    volatile int32_t *nonfinite_flag,
    void             *y) {
    uint32_t total_out_tiles = sub_cnt * nm;
    uint32_t out_row_bytes = c_out * (uint32_t)sizeof(float);
    uint64_t vtcm_out_bytes = (uint64_t)m_valid * (uint64_t)out_row_bytes;

    int can_vtcm_unpack = (!act_f16 &&
                           !use_leaky &&
                           (c_out & 31u) == 0u &&
                           nt0 == 0u &&
                           sub_cnt == nt_total &&
                           use_udma &&
                           ((out_row_bytes & 127u) == 0u) &&
                           (((uintptr_t)y & 127u) == 0u) &&
                           (!residual || (((uintptr_t)residual & 127u) == 0u)) &&
                           vtcm_out_bytes > 0u &&
                           vtcm_out_bytes <= (uint64_t)scratch_avail &&
                           (!do_stats || use_thr_stats));
    if (can_vtcm_unpack) {
        uint32_t thr_tile_bytes = 32u * out_row_bytes;
        uint64_t tiled_bytes = (uint64_t)SIREN_MAX_WORKERS * (uint64_t)thr_tile_bytes;
        if (!no_b2_conv && tiled_bytes <= (uint64_t)scratch_avail) {
            uint8_t *vtcm_base = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, (uint32_t)tiled_bytes);
            if (vtcm_base) {
                siren_conv_unpack_tiled_job_t tj = {
                    out_src, vtcm_base, thr_tile_bytes, sub_cnt, nm, m_valid, c_out,
                    sa, sw, bias, (const uint8_t *)residual, do_stats, uniform_sa, no_fast,
                    nonfinite_flag, (uint8_t *)y
                };
                if (nm >= 2u) {
                    siren_parallel_for(nm, siren_conv_unpack_tiled_worker, &tj);
                } else {
                    siren_conv_unpack_tiled_worker(0u, 1u, 0u, nm, &tj);
                }
                return;
            }
        }
        uint8_t *vtcm_out = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, (uint32_t)vtcm_out_bytes);
        if (vtcm_out) {
            if (residual) {
                siren_conv_udma_job_t dj = { (const uint8_t *)residual, vtcm_out, out_row_bytes };
                if (m_valid >= 4u) {
                    siren_parallel_for(m_valid, siren_conv_udma_d2v_worker, &dj);
                } else {
                    siren_conv_udma_d2v_worker(0u, 1u, 0u, m_valid, &dj);
                }
            }
            siren_hmx_unpack_f32_vtcm_job_t vj = {
                out_src, (float *)(void *)vtcm_out, 0u, sub_cnt, nm, m_valid, c_out,
                sa, sw, bias, (residual != NULL), do_stats, uniform_sa, no_fast, nonfinite_flag
            };
            if (total_out_tiles >= 2u) {
                siren_parallel_for(total_out_tiles, siren_hmx_unpack_f32_vtcm_worker, &vj);
            } else {
                siren_hmx_unpack_f32_vtcm_worker(0u, 1u, 0u, total_out_tiles, &vj);
            }
            siren_conv_udma_job_t vj_out = { vtcm_out, (uint8_t *)y, out_row_bytes };
            if (m_valid >= 4u) {
                siren_parallel_for(m_valid, siren_conv_udma_v2d_worker, &vj_out);
            } else {
                siren_conv_udma_v2d_worker(0u, 1u, 0u, m_valid, &vj_out);
            }
            return;
        }
    }

    siren_hmx_unpack_batch_job_t uj = {
        out_src, nt0, nm, m_valid, c_out, c_out,
        sa, sw, bias, residual, act_f16,
        use_leaky, slope,
        do_stats && use_thr_stats,
        uniform_sa, no_fast,
        do_stats ? stats_sum : NULL,
        do_stats ? stats_sq : NULL,
        nonfinite_flag,
        y
    };
    if (total_out_tiles >= 2u && (!do_stats || use_thr_stats)) {
        siren_parallel_for(total_out_tiles, siren_hmx_unpack_batch_worker, &uj);
    } else {
        siren_hmx_unpack_batch_worker(0u, 1u, 0u, total_out_tiles, &uj);
    }
}

static void siren_conv_run_sub_batches(
    const void       *bias_tile,
    const uint16_t   *act_base,
    const uint16_t   *w_src,
    uint16_t         *out_base,
    uint32_t          nt0,
    uint32_t          cnt,
    uint32_t          out_nt_cap,
    uint32_t          nm,
    uint32_t          m_valid,
    uint32_t          c_out,
    uint32_t          k_eff_tiles,
    const float      *sa,
    const float      *sw,
    const float      *bias,
    const void       *residual,
    int               act_f16,
    int               use_leaky,
    float             slope,
    int               do_stats,
    int               use_thr_stats,
    int               use_udma,
    uint32_t          nt_total,
    uint32_t          scratch_avail,
    int               uniform_sa,
    int               no_fast,
    int               no_b2_conv,
    uint32_t          inj_flags,
    int              *injected,
    float            *stats_sum,
    float            *stats_sq,
    volatile int32_t *nonfinite_flag,
    void             *y) {
    for (uint32_t sub = 0u; sub < cnt; sub += out_nt_cap) {
        uint32_t sub_cnt = cnt - sub;
        if (sub_cnt > out_nt_cap) sub_cnt = out_nt_cap;
        uint32_t total_out_tiles = sub_cnt * nm;
        for (uint32_t i = 0u; i < sub_cnt; i++) {
            const uint16_t *wt = w_src + (size_t)(sub + i) * k_eff_tiles * SIREN_HMX_TILE_ELMS;
            for (uint32_t mt = 0u; mt < nm; mt++) {
                const uint16_t *at = act_base + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;
                uint16_t *ot = out_base + (size_t)(i * nm + mt) * SIREN_HMX_TILE_ELMS;
                siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, k_eff_tiles);
            }
        }
        siren_hmx_wait_tiles(out_base, total_out_tiles);
        if (injected && !(*injected)) {
            siren_hmx_maybe_inject_nonfinite(out_base, inj_flags);
            *injected = 1;
        }
        siren_conv_unpack_batch(
            out_base, nt0 + sub, sub_cnt, nt_total, nm, m_valid, c_out,
            sa, sw, bias, residual, act_f16, use_leaky, slope,
            do_stats, use_thr_stats, use_udma, scratch_avail, uniform_sa, no_fast, no_b2_conv,
            stats_sum, stats_sq, nonfinite_flag, y);
        if (__atomic_load_n(nonfinite_flag, __ATOMIC_RELAXED) != 0) return;
    }
}

/* ============================================================================
 * True Concurrent Thread-0 HMX || Threads-1..3 HVX+UDMA Pipeline for Conv1d
 *
 * Strict memory disjointness invariant:
 *  - tid == 0 ONLY touches Page 1 (act_db[hmx_slot], wgt_base, bias_tile, out_db[hmx_slot]).
 *    NEVER touches Page 0 (VTCM_SCRATCH_OFF), HVX, UDMA, or other_slot.
 *  - tid == 1, 2, 3 ONLY touch Page 1 out_db[other_slot] (read Phase 1),
 *    Page 1 act_db[other_slot] (write Phase 2), and Page 0 (VTCM_SCRATCH_OFF).
 *    Synchronize ONLY via bar3 (NEVER wait on tid == 0).
 * ============================================================================ */
static inline void siren_split_range(
    uint32_t total, uint32_t wtid, uint32_t wn, uint32_t *s_out, uint32_t *e_out) {
    *s_out = (uint32_t)(((uint64_t)total * wtid) / wn);
    *e_out = (uint32_t)(((uint64_t)total * (wtid + 1u)) / wn);
}

typedef struct {
    /* Shared immutable layer params */
    const void                   *x;
    uint8_t                      *y;
    const uint8_t                *residual;
    const float                  *sw;
    const float                  *bias;
    const void                   *bias_tile;
    const uint16_t               *wgt_base;
    uint32_t                      t_in;
    uint32_t                      t_out;
    uint32_t                      c_in;
    uint32_t                      c_out;
    uint32_t                      kc;
    uint32_t                      nt;
    uint32_t                      k_eff_tiles;
    uint32_t                      bt;
    uint32_t                      kernel;
    uint32_t                      stride;
    uint32_t                      pad;
    uint32_t                      dilation;
    int                           do_stats;
    int                           use_udma;
    uint32_t                      scratch_avail;
    uint32_t                      inj_flags;
    const siren_conv_adain_ctx_t *adain;
    siren_conv_halo_ctx_t        *halo;
    volatile int32_t             *nonfinite_flag;

    /* Per-step HMX job (tid == 0, uses hmx_slot) */
    int             has_hmx;
    int             inject_this_hmx;
    uint32_t        hmx_nm;
    const uint16_t *hmx_act;
    uint16_t       *hmx_out;

    /* Per-step Phase 1 unpack job (tid == 1..3, uses other_slot) */
    int             has_prev_unpack;
    uint32_t        prev_b0;
    uint32_t        prev_m_valid;
    uint32_t        prev_nm;
    const uint16_t *prev_out;
    const float    *prev_sa;
    int             prev_uniform_sa;

    /* Per-step Phase 2 prepare job (tid == 1..3, uses other_slot) */
    int             has_next_prepare;
    uint32_t        next_b0;
    uint32_t        next_m_valid;
    uint16_t       *next_act;
    float          *next_sa;
    float          *next_inv_sa;
    int            *next_uniform_sa;

    siren_bar3_t    bar;
} siren_conv_concurrent_step_t;

static void siren_conv_prepare_window_3t(
    uint32_t                            tid,
    uint32_t                            wtid,
    uint32_t                           *local_gen,
    siren_conv_concurrent_step_t       *s) {
    const uint32_t wn = 3u;
    uint32_t c_in = s->c_in;
    uint32_t kc = s->kc;
    uint32_t b0 = s->next_b0;
    uint32_t m_valid = s->next_m_valid;
    uint32_t nm = ((m_valid + 31u) & ~31u) >> 5;
    uint32_t kernel = s->kernel;
    uint32_t stride = s->stride;
    uint32_t pad = s->pad;
    uint32_t dilation = s->dilation;
    uint32_t scratch_avail = s->scratch_avail;
    const siren_conv_adain_ctx_t *adain = s->adain;
    siren_conv_halo_ctx_t *halo = s->halo;

    int64_t s_lo_raw64 = (int64_t)((uint64_t)b0 * (uint64_t)stride) - (int64_t)pad;
    int64_t s_hi_raw64 = (int64_t)((uint64_t)(b0 + m_valid - 1u) * (uint64_t)stride +
                                   (uint64_t)(kernel - 1u) * (uint64_t)dilation) - (int64_t)pad + 1;
    int64_t s_lo64 = (s_lo_raw64 < 0) ? 0 : s_lo_raw64;
    int64_t s_hi64 = (s_hi_raw64 > (int64_t)s->t_in) ? (int64_t)s->t_in : s_hi_raw64;
    int32_t s_lo = (int32_t)s_lo64;
    int32_t s_hi = (int32_t)s_hi64;
    uint32_t win_rows = (s_hi > s_lo) ? (uint32_t)(s_hi - s_lo) : 0u;
    uint64_t win_bytes64 = (uint64_t)win_rows * (uint64_t)c_in * 4u;

    uint8_t *stage_buf = (win_rows > 0u &&
                          win_rows <= SIREN_CONV_MAX_WIN_ROWS &&
                          win_bytes64 <= (uint64_t)scratch_avail)
        ? siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, (uint32_t)win_bytes64)
        : NULL;

    if (!stage_buf) {
        /* Rare oversized window fallback: compute amax on wtid 0, pack across 3 threads. */
        if (wtid == 0u) {
            if (halo) halo->valid = 0;
            *s->next_uniform_sa = 0;
            for (uint32_t m = 0u; m < m_valid; m++) {
                uint32_t to = b0 + m;
                float amax = 0.0f;
                for (uint32_t tap = 0u; tap < kernel; tap++) {
                    int32_t sr = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
                    if (sr < 0 || (uint32_t)sr >= s->t_in) continue;
                    float a = 0.0f;
                    if (adain) {
                        const float *xr = (const float *)s->x + (size_t)(uint32_t)sr * c_in;
                        for (uint32_t c = 0u; c < c_in; c++) {
                            float yv = siren_adain_snake_eval_scalar(
                                xr[c], c, adain->use_affine, adain->alpha, adain->inv_alpha);
                            float av = siren_fabsf(yv);
                            if (av > a) a = av;
                        }
                    } else {
                        a = siren_hvx_row_amax_f32((const float *)s->x + (size_t)(uint32_t)sr * c_in, c_in);
                    }
                    if (a > amax) amax = a;
                }
                siren_pow2_scale_for_max(amax, &s->next_sa[m], &s->next_inv_sa[m]);
            }
        }
        siren_bar3_wait(&s->bar, local_gen);
        uint32_t ps, pe;
        siren_split_range(nm * 16u, wtid, wn, &ps, &pe);
        if (ps < pe) {
            siren_hmx_pack_conv_job_t pj = {
                s->x, s->t_in, s->t_out, c_in, kc, b0, m_valid,
                0u, kernel, stride, pad, dilation, 0, (int32_t)s->t_in, 0, s->next_act, s->next_inv_sa, adain
            };
            siren_hmx_pack_conv_worker(tid, wn, ps, pe, &pj);
        }
        return;
    }

    uint32_t row_bytes = c_in * 4u;
    /* Read old halo metadata on all 3 threads BEFORE wtid == 0 updates halo after the barrier. */
    uint32_t reuse_rows = 0u;
    int32_t h_saved_lo = 0;
    if (halo && halo->valid && s_lo >= halo->saved_lo && s_lo < halo->saved_hi) {
        uint32_t avail_halo = (uint32_t)(halo->saved_hi - s_lo);
        reuse_rows = (avail_halo < win_rows) ? avail_halo : win_rows;
        h_saved_lo = halo->saved_lo;
    }
    if (reuse_rows > 0u) {
        uint32_t rs, re;
        siren_split_range(reuse_rows, wtid, wn, &rs, &re);
        if (rs < re) {
            uint32_t h_off = (uint32_t)(s_lo - h_saved_lo + (int32_t)rs) * row_bytes;
            siren_hvx_memcpy(stage_buf + (size_t)rs * row_bytes, halo->buf + h_off, (size_t)(re - rs) * row_bytes);
            siren_memcpy_u8(g_conv_row_amax + rs,
                            halo->amax + (uint32_t)(s_lo - h_saved_lo) + rs,
                            (size_t)(re - rs) * sizeof(float));
        }
    }

    uint32_t fetch_rows = win_rows - reuse_rows;
    if (fetch_rows > 0u) {
        uint32_t fs, fe;
        siren_split_range(fetch_rows, wtid, wn, &fs, &fe);
        if (fs < fe) {
            int stage_udma = s->use_udma && ((row_bytes & 127u) == 0u) && (((uintptr_t)s->x & 127u) == 0u);
            int use_hoisted = (adain && adain->use_affine &&
                               (c_in & 63u) == 0u && (((uintptr_t)stage_buf & 127u) == 0u));
            siren_conv_stage_amax_job_t sj = {
                (const uint8_t *)s->x + (size_t)(uint32_t)(s_lo + (int32_t)reuse_rows) * row_bytes,
                stage_buf + (size_t)reuse_rows * row_bytes,
                row_bytes,
                c_in,
                0,
                stage_udma,
                use_hoisted,
                adain,
                g_conv_row_amax + reuse_rows
            };
            siren_conv_stage_and_amax_range(tid, fs, fe, &sj);
        }
    }

    /* Barrier 1: all 3 threads finished reading old halo and writing stage_buf + g_conv_row_amax. */
    siren_bar3_wait(&s->bar, local_gen);

    /* Safe for wtid == 0 to update halo now that all 3 threads completed Phase 2a. */
    if (wtid == 0u && halo) {
        halo->valid = 0;
        if (b0 + s->bt < s->t_out) {
            int64_t next_s_lo_raw64 = (int64_t)((uint64_t)(b0 + s->bt) * (uint64_t)stride) - (int64_t)pad;
            int64_t next_s_lo64 = (next_s_lo_raw64 < 0) ? 0 : next_s_lo_raw64;
            if (next_s_lo64 >= (int64_t)s_lo && next_s_lo64 < (int64_t)s_hi) {
                uint32_t save_cnt = (uint32_t)((int64_t)s_hi - next_s_lo64);
                if (save_cnt > 0u && save_cnt <= halo->max_rows) {
                    uint32_t src_row = (uint32_t)(next_s_lo64 - (int64_t)s_lo);
                    siren_hvx_memcpy(halo->buf,
                                     stage_buf + (size_t)src_row * row_bytes,
                                     (size_t)save_cnt * row_bytes);
                    siren_memcpy_u8(halo->amax,
                                    g_conv_row_amax + src_row,
                                    (size_t)save_cnt * sizeof(float));
                    halo->saved_lo = (int32_t)next_s_lo64;
                    halo->saved_hi = s_hi;
                    halo->valid = 1;
                }
            }
        }
    }

    /* All 3 threads compute identical win_max / min_nz / use_single_scale from read-only g_conv_row_amax. */
    float win_max = 0.0f;
    float min_nz = 0.0f;
    for (uint32_t r = 0u; r < win_rows; r++) {
        float a = g_conv_row_amax[r];
        if (a > win_max) win_max = a;
        if (a > 0.0f && (min_nz == 0.0f || a < min_nz)) min_nz = a;
    }
    int use_single_scale = (win_max == 0.0f) ||
                           (min_nz > 0.0f && min_nz >= win_max * 0.00390625f);

    if (use_single_scale) {
        uint32_t c_in_pad = (c_in + 63u) & ~63u;
        uint64_t f16_off64 = (win_bytes64 + 127u) & ~(uint64_t)127u;
        uint64_t f16_bytes64 = (uint64_t)win_rows * (uint64_t)c_in_pad * 2u;
        if (f16_off64 <= (uint64_t)scratch_avail &&
            f16_bytes64 <= (uint64_t)scratch_avail - f16_off64) {
            float win_sa, win_inv_sa;
            siren_pow2_scale_for_max(win_max, &win_sa, &win_inv_sa);
            uint16_t *dst_f16 = (uint16_t *)(void *)(stage_buf + (uint32_t)f16_off64);

            if (wtid == 0u) {
                for (uint32_t m = 0u; m < m_valid; m++) {
                    s->next_sa[m] = win_sa;
                    s->next_inv_sa[m] = win_inv_sa;
                }
                *s->next_uniform_sa = 1;
            }
            uint32_t cs, ce;
            siren_split_range(win_rows, wtid, wn, &cs, &ce);
            if (cs < ce) {
                siren_conv_preconv_job_t cvj = {
                    stage_buf, dst_f16, c_in, c_in_pad, win_inv_sa, 0
                };
                siren_conv_preconv_f16_range(cs, ce, &cvj);
            }
            /* Barrier 2: dst_f16 complete across all 3 threads. */
            siren_bar3_wait(&s->bar, local_gen);

            HVX_Vector *pre_shuff = NULL;
            uint64_t ps_off64 = (f16_off64 + f16_bytes64 + 127u) & ~(uint64_t)127u;
            if (stride == 1u && (c_in & 63u) == 0u && win_rows >= 2u &&
                (uint64_t)s->t_out + (uint64_t)(kernel - 1u) * (uint64_t)dilation <= 0x7fffffffull) {
                uint64_t ps_bytes64 = (uint64_t)(win_rows - 1u) * (uint64_t)kc * 128u;
                if (ps_off64 <= (uint64_t)scratch_avail &&
                    ps_bytes64 <= (uint64_t)scratch_avail - ps_off64) {
                    pre_shuff = (HVX_Vector *)(void *)(stage_buf + (uint32_t)ps_off64);
                    uint32_t ss, se;
                    siren_split_range(win_rows - 1u, wtid, wn, &ss, &se);
                    if (ss < se) {
                        siren_conv_preshuff_job_t psj = { dst_f16, pre_shuff, c_in_pad, kc };
                        siren_conv_preshuff_range(ss, se, &psj);
                    }
                    /* Barrier 3: pre_shuff complete across all 3 threads. */
                    siren_bar3_wait(&s->bar, local_gen);
                }
            }

            uint32_t ps, pe;
            siren_split_range(nm * 16u, wtid, wn, &ps, &pe);
            if (ps < pe) {
                siren_hmx_pack_conv_preconv_job_t ppj = {
                    dst_f16, pre_shuff, c_in_pad, kc, b0, m_valid,
                    0u, kernel, stride, pad, dilation, s_lo, s_hi, s->next_act
                };
                siren_hmx_pack_conv_preconv_range(ps, pe, &ppj);
            }
            return;
        }
    }

    /* Non-uniform scale fallback (rare): compute per-row scale across 3 threads, sync, pack. */
    if (wtid == 0u) *s->next_uniform_sa = 0;
    uint32_t ms, me;
    siren_split_range(m_valid, wtid, wn, &ms, &me);
    for (uint32_t m = ms; m < me; m++) {
        uint32_t to = b0 + m;
        float amax = 0.0f;
        for (uint32_t tap = 0u; tap < kernel; tap++) {
            int32_t sr = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
            if (sr < s_lo || sr >= s_hi) continue;
            float a = g_conv_row_amax[(uint32_t)(sr - s_lo)];
            if (a > amax) amax = a;
        }
        siren_pow2_scale_for_max(amax, &s->next_sa[m], &s->next_inv_sa[m]);
    }
    siren_bar3_wait(&s->bar, local_gen);

    uint32_t ps, pe;
    siren_split_range(nm * 16u, wtid, wn, &ps, &pe);
    if (ps < pe) {
        siren_hmx_pack_conv_job_t pj = {
            stage_buf, s->t_in, s->t_out, c_in, kc, b0, m_valid,
            0u, kernel, stride, pad, dilation, s_lo, s_hi, 0, s->next_act, s->next_inv_sa, NULL
        };
        siren_hmx_pack_conv_worker(tid, wn, ps, pe, &pj);
    }
}

SIREN_NOINLINE static void siren_conv_concurrent_step_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads; (void)start; (void)end;
    siren_conv_concurrent_step_t *s = (siren_conv_concurrent_step_t *)arg;

    if (tid == 0u) {
        if (s->has_hmx) {
            for (uint32_t i = 0u; i < s->nt; i++) {
                const uint16_t *wt = s->wgt_base + (size_t)i * s->k_eff_tiles * SIREN_HMX_TILE_ELMS;
                for (uint32_t mt = 0u; mt < s->hmx_nm; mt++) {
                    const uint16_t *at = s->hmx_act + (size_t)mt * s->k_eff_tiles * SIREN_HMX_TILE_ELMS;
                    uint16_t *ot = s->hmx_out + (size_t)(i * s->hmx_nm + mt) * SIREN_HMX_TILE_ELMS;
                    siren_hmx_matmul_tile_f16_async(s->bias_tile, at, wt, ot, s->k_eff_tiles);
                }
            }
            siren_hmx_wait_tiles(s->hmx_out, s->nt * s->hmx_nm);
            if (s->inject_this_hmx) {
                siren_hmx_maybe_inject_nonfinite(s->hmx_out, s->inj_flags);
            }
        }
        return;
    }

    uint32_t wtid = tid - 1u;
    uint32_t local_gen = 0u;

    if (s->has_prev_unpack) {
        uint32_t out_row_bytes = s->c_out * 4u;
        uint32_t tile_bytes = 32u * out_row_bytes;
        uint8_t *vtcm_base = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, 3u * tile_bytes);
        if (vtcm_base) {
            float *vtcm_thr = (float *)(void *)(vtcm_base + (size_t)wtid * tile_bytes);
            uint8_t *prev_yb = s->y + (size_t)s->prev_b0 * out_row_bytes;
            const uint8_t *prev_rb = s->residual ? (s->residual + (size_t)s->prev_b0 * out_row_bytes) : NULL;
            siren_conv_unpack_tiled_range(
                tid, wtid, 3u, s->prev_nm, s->prev_nm, s->prev_out, vtcm_thr,
                s->nt, s->prev_m_valid, s->c_out, s->prev_sa, s->sw, s->bias,
                prev_rb, s->do_stats, s->prev_uniform_sa, 0, s->nonfinite_flag, prev_yb);
        }
        if (s->has_next_prepare) {
            /* Ensure all 3 threads finish Phase 1 (Page 0 vtcm_thr v2d) before Phase 2 touches Page 0. */
            siren_bar3_wait(&s->bar, &local_gen);
        }
    }

    if (s->has_next_prepare) {
        siren_conv_prepare_window_3t(tid, wtid, &local_gen, s);
    }
}

static int32_t siren_conv1d_ref_from_tiles(
    const void                   *x,
    const uint16_t               *w_tiles,
    const float                  *sw,
    const float                  *bias,
    const void                   *residual,
    float                        *stats_sum,
    float                        *stats_sq,
    void                         *y,
    uint32_t                      t_in,
    uint32_t                      t_out,
    uint32_t                      c_in,
    uint32_t                      c_out,
    uint32_t                      kernel,
    uint32_t                      stride,
    uint32_t                      pad,
    uint32_t                      dilation,
    int                           act_f16,
    int                           use_leaky,
    float                         leaky_slope,
    const siren_conv_adain_ctx_t *adain,
    uint32_t                      inj_flags) {
    uint32_t kc = (c_in + 31u) >> 5;
    const float *lut = siren_f16_lut();
    int injected = 0;
    if (stats_sum) {
        siren_memset_zero(stats_sum, (size_t)c_out * sizeof(float));
        siren_memset_zero(stats_sq, (size_t)c_out * sizeof(float));
    }
    for (uint32_t to = 0u; to < t_out; to++) {
        for (uint32_t oc = 0u; oc < c_out; oc++) {
            uint32_t nt_i = oc >> 5;
            uint32_t ln = oc & 31u;
            float acc = 0.0f;
            for (uint32_t tap = 0u; tap < kernel; tap++) {
                int32_t ti = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
                if (ti < 0 || (uint32_t)ti >= t_in) continue;
                const uint16_t *wt_tap = w_tiles + ((size_t)nt_i * kernel + tap) * kc * SIREN_HMX_TILE_ELMS;
                for (uint32_t kci = 0u; kci < kc; kci++) {
                    const uint16_t *wt = wt_tap + (size_t)kci * SIREN_HMX_TILE_ELMS;
                    uint32_t c_base = kci * 32u;
                    uint32_t c_lim = (c_base + 32u <= c_in) ? 32u : (c_in - c_base);
                    for (uint32_t lk = 0u; lk < c_lim; lk++) {
                        uint32_t ch = c_base + lk;
                        float xv;
                        if (act_f16) {
                            uint16_t x_bits = ((const uint16_t *)x)[(size_t)(uint32_t)ti * c_in + ch];
                            if ((x_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                            xv = lut[x_bits];
                        } else {
                            xv = ((const float *)x)[(size_t)(uint32_t)ti * c_in + ch];
                        }
                        if (adain) {
                            xv = siren_adain_snake_eval_scalar(
                                xv, ch, adain->use_affine, adain->alpha, adain->inv_alpha);
                        }
                        uint16_t w_bits = wt[(lk >> 1) * 64u + ln * 2u + (lk & 1u)];
                        if ((w_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                        float wv = lut[w_bits];
                        acc += xv * wv;
                    }
                }
            }
            if (inj_flags != 0u && !injected) {
                acc = siren_u32_to_f32((inj_flags & SIREN_KFLAG_TEST_INJECT_NAN) ? 0x7fc00000u : 0x7f800000u);
                injected = 1;
            }
            if ((siren_f32_to_u32(acc) & 0x7f800000u) == 0x7f800000u) {
                return SIREN_ERR_NONFINITE;
            }
            float v = acc * sw[oc];
            if (bias) v += bias[oc];
            if (residual) {
                if (act_f16) {
                    uint16_t r_bits = ((const uint16_t *)residual)[(size_t)to * c_out + oc];
                    if ((r_bits & 0x7c00u) == 0x7c00u) return SIREN_ERR_NONFINITE;
                    v += lut[r_bits];
                } else {
                    v += ((const float *)residual)[(size_t)to * c_out + oc];
                }
            }
            if (use_leaky && v < 0.0f) v *= leaky_slope;
            if ((siren_f32_to_u32(v) & 0x7f800000u) == 0x7f800000u) {
                return SIREN_ERR_NONFINITE;
            }
            if (act_f16) {
                ((uint16_t *)y)[(size_t)to * c_out + oc] = siren_f32_to_f16_rne(v);
            } else {
                ((float *)y)[(size_t)to * c_out + oc] = v;
            }
            if (stats_sum) {
                stats_sum[oc] += v;
                stats_sq[oc] += v * v;
            }
        }
    }
    return 0;
}

static int32_t siren_op_hmx_conv1d_f16(const SirenKernelIn *in, SirenKernelOut *out) {
    uint32_t t_in = in->m;
    uint32_t c_out = in->n;
    uint32_t c_in = in->k;
    uint32_t kernel = in->kernel;
    uint32_t stride = in->stride ? in->stride : 1u;
    uint32_t pad = in->pad;
    uint32_t dilation = in->dilation ? in->dilation : 1u;
    uint32_t groups = in->groups ? in->groups : 1u;

    if (t_in == 0u || c_out == 0u || c_in == 0u || kernel == 0u) return -2;
    if (t_in > 0x3fffffffu || c_out > 0x3fffffffu || c_in > 0x3fffffffu ||
        kernel > 0xffffu || stride > 0xffffu || dilation > 0xffffu || pad > 0x3fffffffu) {
        return -2;
    }
    if (!in->a_va || !in->b_va || !in->c_va || !in->out_va) return -2;
    if (groups != 1u) return -3;

    int act_f16         = (in->flags & SIREN_KFLAG_ACT_F16) != 0u;
    int fuse_adain      = (in->flags & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0u;
    const SirenAdainSnakeDesc *adain_desc = NULL;
    if (fuse_adain) {
        uint64_t aux = in->aux_va;
        if (act_f16 || !aux || (aux & 7u) != 0u || c_in > SIREN_VEC_MAX_CH ||
            aux > (uint64_t)UINTPTR_MAX ||
            sizeof(SirenAdainSnakeDesc) > (uint64_t)UINTPTR_MAX - aux) {
            return -2;
        }
        adain_desc = (const SirenAdainSnakeDesc *)(uintptr_t)aux;
        if (!adain_desc->alpha_va ||
            adain_desc->alpha_va > (uint64_t)UINTPTR_MAX ||
            (adain_desc->gamma_va && adain_desc->gamma_va > (uint64_t)UINTPTR_MAX) ||
            (adain_desc->beta_va && adain_desc->beta_va > (uint64_t)UINTPTR_MAX) ||
            ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && adain_desc->in_stats_va &&
             adain_desc->in_stats_va > (uint64_t)UINTPTR_MAX)) {
            return -2;
        }
    }

    uint64_t eff_k64 = (uint64_t)dilation * (uint64_t)(kernel - 1u) + 1u;
    uint64_t padded64 = (uint64_t)t_in + 2u * (uint64_t)pad;
    if (padded64 < eff_k64) return -2;
    uint64_t t_out64 = (padded64 - eff_k64) / (uint64_t)stride + 1u;
    if (t_out64 == 0u || t_out64 > 0x3fffffffu) return -2;
    uint32_t t_out = (uint32_t)t_out64;
    out->out_t = t_out;

    const void *x = (const void *)(uintptr_t)in->a_va;
    const uint16_t *w_tiles = (const uint16_t *)(uintptr_t)in->b_va;
    const float *sw = (const float *)(uintptr_t)in->c_va;
    const float *bias = in->d_va ? (const float *)(uintptr_t)in->d_va : NULL;
    const void *residual = ((in->flags & SIREN_KFLAG_ADD_RESIDUAL) && in->e_va)
        ? (const void *)(uintptr_t)in->e_va : NULL;
    int want_stats = ((in->flags & SIREN_KFLAG_COMPUTE_STATS) != 0u) && (in->f_va != 0u);
    float *stats_sum = want_stats ? (float *)(uintptr_t)in->f_va : NULL;
    float *stats_sq  = want_stats ? (stats_sum + c_out) : NULL;
    void *y = (void *)(uintptr_t)in->out_va;

    int use_leaky  = (in->flags & SIREN_KFLAG_LEAKY_RELU) != 0u;
    float slope    = in->fparam1;
    int force_hvx  = (in->flags & SIREN_KFLAG_FORCE_HVX) != 0u;
    int no_fast    = (in->flags & SIREN_KFLAG_NO_FAST_KERNELS) != 0u;
    int no_b2_conv = (in->flags & (SIREN_KFLAG_NO_B2_CONV | SIREN_KFLAG_NO_FAST_KERNELS)) != 0u;
    uint32_t inj_flags = in->flags & (SIREN_KFLAG_TEST_INJECT_INF | SIREN_KFLAG_TEST_INJECT_NAN);
    int use_hmx    = (!force_hvx) && siren_hmx_is_ready();
    int use_udma   = (!(in->flags & SIREN_KFLAG_FORCE_NO_UDMA)) && siren_udma_is_ready();
    uint32_t iters = in->iters ? in->iters : 1u;

    uint64_t t0 = siren_qtimer_now();

    /* Compute fused AdaIN+Snake parameters ONCE before iters loop and BEFORE f_va is zeroed
     * (so desc->in_stats_va may safely alias in->f_va!). */
    siren_conv_adain_ctx_t adain_ctx = { NULL, NULL, 0 };
    const siren_conv_adain_ctx_t *adain_ptr = NULL;
    if (fuse_adain) {
        const float *g_ptr = adain_desc->gamma_va ? (const float *)(uintptr_t)adain_desc->gamma_va : NULL;
        const float *b_ptr = adain_desc->beta_va  ? (const float *)(uintptr_t)adain_desc->beta_va  : NULL;
        const float *a_ptr = (const float *)(uintptr_t)adain_desc->alpha_va;
        const float *st_ptr = ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && adain_desc->in_stats_va != 0u)
            ? (const float *)(uintptr_t)adain_desc->in_stats_va : NULL;
        adain_ctx.alpha = a_ptr;
        adain_ctx.inv_alpha = g_vec_inv_alpha;
        adain_ctx.use_affine = siren_adain_prepare_params(
            (const float *)x, g_ptr, b_ptr, a_ptr, st_ptr, t_in, c_in, adain_desc->eps, 1);
        adain_ptr = &adain_ctx;
    }

    if (!use_hmx) {
        for (uint32_t it = 0u; it < iters; it++) {
            int32_t rc = siren_conv1d_ref_from_tiles(
                x, w_tiles, sw, bias, residual,
                (it + 1u == iters) ? stats_sum : NULL,
                (it + 1u == iters) ? stats_sq : NULL,
                y, t_in, t_out, c_in, c_out, kernel, stride, pad, dilation,
                act_f16, use_leaky, slope, adain_ptr, inj_flags);
            if (rc != 0) {
                uint64_t t1 = siren_qtimer_now();
                out->elapsed_us = siren_qtimer_us(t1 - t0);
                out->used_hmx = 0u;
                out->used_udma = 0u;
                return rc;
            }
        }
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_hmx = 0u;
        out->used_udma = 0u;
        return 0;
    }

    uint8_t *pool = siren_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || siren_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) {
        return -3;
    }
    const void *bias_tile = pool;
    uint8_t *arena = pool + SIREN_HMX_BIAS_BYTES;
    uint32_t avail = VTCM_HMX_POOL_BYTES - SIREN_HMX_BIAS_BYTES;

    uint32_t nt = (c_out + 31u) >> 5;
    uint32_t kc = (c_in + 31u) >> 5;
    uint32_t k_eff_tiles = kernel * kc;
    size_t elem_sz = act_f16 ? 2u : 4u;

    /* Pick BT and tap_chunk so act_buf + out_buf + >=1 wgt nt_group fit in VTCM Page 1 */
    uint32_t bt = (t_out < SIREN_CONV_MAX_BATCH) ? ((t_out + 31u) & ~31u) : SIREN_CONV_MAX_BATCH;
    if (bt == 0u) bt = 32u;
    uint32_t tap_chunk = kernel;
    uint32_t nm_bt = bt >> 5;
    uint32_t out_bytes = (nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;

    while (tap_chunk >= 1u) {
        uint64_t tc_tiles64 = (uint64_t)tap_chunk * (uint64_t)kc;
        uint64_t act_b64 = ((uint64_t)nm_bt * tc_tiles64 * SIREN_HMX_TILE_BYTES + 4095u) & ~(uint64_t)4095u;
        uint64_t one_wgt_b64 = tc_tiles64 * SIREN_HMX_TILE_BYTES;
        if (act_b64 + (uint64_t)out_bytes + one_wgt_b64 <= (uint64_t)avail) break;
        if (nm_bt > 1u) {
            nm_bt = (nm_bt + 1u) >> 1;
            bt = nm_bt << 5;
            out_bytes = (nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
        } else if (tap_chunk > 1u) {
            tap_chunk = (tap_chunk + 1u) >> 1;
        } else {
            return -4;
        }
    }

    /* Cap bt when stride > 1 so win_rows fits in SIREN_CONV_MAX_WIN_ROWS (enables VTCM staging
     * + preconv_f16 for strided convs like noise_convs[0]: k=12, s=6 -> bt=320, win_rows=1926). */
    if (stride > 1u && tap_chunk == kernel) {
        uint64_t eff_k_span = (uint64_t)(kernel - 1u) * (uint64_t)dilation + 1u;
        if (eff_k_span < SIREN_CONV_MAX_WIN_ROWS) {
            uint32_t max_bt_win = (uint32_t)((SIREN_CONV_MAX_WIN_ROWS - eff_k_span) / stride + 1u);
            max_bt_win &= ~31u;
            if (max_bt_win < 32u) max_bt_win = 32u;
            if (bt > max_bt_win) {
                bt = max_bt_win;
                nm_bt = bt >> 5;
            }
        } else {
            bt = 32u;
            nm_bt = 1u;
        }
    }

    uint32_t tc_tiles_max = tap_chunk * kc;
    uint32_t act_bytes = (nm_bt * tc_tiles_max * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t out_nt_cap = (tap_chunk == kernel)
        ? siren_hmx_pick_out_nt_cap(nt, nm_bt, tc_tiles_max, act_bytes, avail)
        : 1u;
    out_bytes = (out_nt_cap * nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint64_t full_wgt_bytes64 = (uint64_t)nt * (uint64_t)k_eff_tiles * SIREN_HMX_TILE_BYTES;

    /* Try double-buffering act[2] + out[2] + wgt in VTCM Page 1 for HMX || HVX/UDMA overlap.
     * If bt == 512 doesn't fit double-buffered (e.g. c256_k7), try halving bt to 256! */
    int use_double_buf = 0;
    uint16_t *act_db[2] = { NULL, NULL };
    uint16_t *out_db[2] = { NULL, NULL };
    uint16_t *wgt_base = NULL;
    uint32_t wgt_budget = 0u;
    uint32_t full_layer_fits = 0u;

    if (!no_fast && tap_chunk == kernel && t_out > 256u) {
        uint32_t try_nm = nm_bt;
        while (try_nm >= 4u) {
            uint32_t try_bt = try_nm << 5;
            if (t_out <= try_bt && try_nm > 4u) {
                try_nm >>= 1;
                continue;
            }
            uint64_t db_act_b64 = ((uint64_t)try_nm * (uint64_t)k_eff_tiles * SIREN_HMX_TILE_BYTES + 4095u) & ~(uint64_t)4095u;
            uint64_t db_out_b64 = ((uint64_t)nt * (uint64_t)try_nm * SIREN_HMX_TILE_BYTES + 4095u) & ~(uint64_t)4095u;
            if (2u * db_act_b64 + 2u * db_out_b64 + full_wgt_bytes64 <= (uint64_t)avail) {
                use_double_buf = 1;
                nm_bt = try_nm;
                bt = try_bt;
                act_bytes = (uint32_t)db_act_b64;
                out_bytes = (uint32_t)db_out_b64;
                out_nt_cap = nt;
                act_db[0] = (uint16_t *)(void *)arena;
                act_db[1] = (uint16_t *)(void *)(arena + act_bytes);
                out_db[0] = (uint16_t *)(void *)(arena + 2u * act_bytes);
                out_db[1] = (uint16_t *)(void *)(arena + 2u * act_bytes + out_bytes);
                wgt_base  = (uint16_t *)(void *)(arena + 2u * act_bytes + 2u * out_bytes);
                wgt_budget = avail - 2u * act_bytes - 2u * out_bytes;
                full_layer_fits = 1u;
                break;
            }
            if (try_nm <= 8u) break;
            try_nm >>= 1;
        }
    }

    if (!use_double_buf) {
        act_db[0] = (uint16_t *)(void *)arena;
        act_db[1] = act_db[0];
        out_db[0] = (uint16_t *)(void *)(arena + act_bytes);
        out_db[1] = out_db[0];
        wgt_base  = (uint16_t *)(void *)(arena + act_bytes + out_bytes);
        wgt_budget = avail - act_bytes - out_bytes;
        full_layer_fits = (tap_chunk == kernel) && (full_wgt_bytes64 <= (uint64_t)wgt_budget);
    }

    uint16_t *act_base = act_db[0];
    uint16_t *out_base = out_db[0];

    if (full_layer_fits) {
        siren_hmx_load_wgt_tiles(w_tiles, wgt_base, nt * k_eff_tiles, use_udma);
    }

    /* Reserve a tiny halo cache at the top of VTCM Page 0 when consecutive b0 chunks overlap. */
    uint32_t vtcm_sz = siren_vtcm_bytes();
    uint32_t scratch_total = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
    if (scratch_total > VTCM_SCRATCH_BYTES) scratch_total = VTCM_SCRATCH_BYTES;
    uint32_t scratch_avail = scratch_total;
    siren_conv_halo_ctx_t halo_ctx = { NULL, g_conv_halo_amax, 0u, 0, 0, 0 };
    siren_conv_halo_ctx_t *halo_ptr = NULL;
    if (!no_fast && tap_chunk == kernel && full_layer_fits && t_out > bt && stride == 1u) {
        uint64_t halo_rows64 = (uint64_t)(kernel - 1u) * (uint64_t)dilation;
        if (halo_rows64 > 0u && halo_rows64 <= SIREN_CONV_MAX_HALO_ROWS) {
            uint64_t halo_bytes64 = ((halo_rows64 * (uint64_t)c_in * elem_sz) + 127u) & ~(uint64_t)127u;
            if (halo_bytes64 > 0u &&
                halo_bytes64 <= SIREN_CONV_MAX_HALO_BYTES &&
                halo_bytes64 < (uint64_t)(scratch_total / 4u)) {
                uint32_t halo_off = VTCM_SCRATCH_OFF + (scratch_total - (uint32_t)halo_bytes64);
                halo_off &= ~127u;
                uint32_t halo_len = (VTCM_SCRATCH_OFF + scratch_total) - halo_off;
                if (halo_len >= (uint32_t)halo_bytes64) {
                    uint8_t *hbuf = siren_vtcm_ptr_checked(halo_off, (uint32_t)halo_bytes64);
                    if (hbuf) {
                        halo_ctx.buf = hbuf;
                        halo_ctx.max_rows = (uint32_t)halo_rows64;
                        scratch_avail = halo_off - VTCM_SCRATCH_OFF;
                        halo_ptr = &halo_ctx;
                    }
                }
            }
        }
    }

    uint32_t nt_batch = wgt_budget / (tc_tiles_max * SIREN_HMX_TILE_BYTES);
    if (nt_batch == 0u) nt_batch = 1u;
    int use_thr_stats = want_stats && (c_out <= SIREN_MAX_STAT_CH);
    volatile int32_t nf_flag = 0;

    for (uint32_t it = 0u; it < iters; it++) {
        int injected = 0;
        int do_stats = want_stats && (it + 1u == iters);
        halo_ctx.valid = 0;
        if (do_stats) {
            if (use_thr_stats && tap_chunk == kernel) {
                for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
                    siren_memset_zero(g_conv_thr_sum[t], (size_t)c_out * sizeof(float));
                    siren_memset_zero(g_conv_thr_sq[t], (size_t)c_out * sizeof(float));
                }
            } else {
                siren_memset_zero(stats_sum, (size_t)c_out * sizeof(float));
                siren_memset_zero(stats_sq, (size_t)c_out * sizeof(float));
            }
        }

        if (tap_chunk == kernel) {
            int use_concurrent = (!no_b2_conv &&
                                  use_double_buf &&
                                  t_out > bt &&
                                  g_ctx.n_threads == 4u &&
                                  !act_f16 &&
                                  !use_leaky &&
                                  (c_out & 31u) == 0u &&
                                  use_udma &&
                                  ((c_out * 4u) & 127u) == 0u &&
                                  (((uintptr_t)y & 127u) == 0u) &&
                                  (!residual || (((uintptr_t)residual & 127u) == 0u)) &&
                                  (!do_stats || use_thr_stats) &&
                                  (3u * 32u * (uint64_t)c_out * 4u <= (uint64_t)scratch_avail));

            if (use_concurrent) {
                /* True concurrent Thread-0 HMX || Threads-1..3 HVX+UDMA pipeline! */
                uint32_t prev_b0 = 0u;
                uint32_t prev_m_valid = bt;
                uint32_t prev_nm = nm_bt;
                uint32_t prev_slot = 0u;
                int has_prev2 = 0;
                uint32_t prev2_b0 = 0u;
                uint32_t prev2_m_valid = 0u;
                uint32_t prev2_nm = 0u;
                uint32_t prev2_slot = 0u;

                /* Prologue: prepare chunk 0 into act_db[0]. */
                siren_conv_prepare_window(
                    x, t_in, t_out, c_in, kc, 0u, bt, prev_m_valid,
                    kernel, stride, pad, dilation, 0, use_udma, 0, scratch_avail, adain_ptr,
                    halo_ptr, g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &g_hmx_uniform_sa_db[0], act_db[0]);

                siren_conv_concurrent_step_t step;
                siren_memset_zero(&step, sizeof(step));
                step.x             = x;
                step.y             = (uint8_t *)y;
                step.residual      = (const uint8_t *)residual;
                step.sw            = sw;
                step.bias          = bias;
                step.bias_tile     = bias_tile;
                step.wgt_base      = wgt_base;
                step.t_in          = t_in;
                step.t_out         = t_out;
                step.c_in          = c_in;
                step.c_out         = c_out;
                step.kc            = kc;
                step.nt            = nt;
                step.k_eff_tiles   = k_eff_tiles;
                step.bt            = bt;
                step.kernel        = kernel;
                step.stride        = stride;
                step.pad           = pad;
                step.dilation      = dilation;
                step.do_stats      = do_stats;
                step.use_udma      = use_udma;
                step.scratch_avail = scratch_avail;
                step.inj_flags     = inj_flags;
                step.adain         = adain_ptr;
                step.halo          = halo_ptr;
                step.nonfinite_flag = &nf_flag;

                for (uint32_t cur_b0 = bt; cur_b0 < t_out; cur_b0 += bt) {
                    uint32_t cur_slot = prev_slot ^ 1u;
                    uint32_t cur_m_valid = t_out - cur_b0;
                    if (cur_m_valid > bt) cur_m_valid = bt;

                    siren_bar3_init(&step.bar, 3);
                    step.has_hmx         = 1;
                    step.inject_this_hmx = !injected;
                    injected             = 1;
                    step.hmx_nm          = prev_nm;
                    step.hmx_act         = act_db[prev_slot];
                    step.hmx_out         = out_db[prev_slot];

                    step.has_prev_unpack = has_prev2;
                    step.prev_b0         = prev2_b0;
                    step.prev_m_valid    = prev2_m_valid;
                    step.prev_nm         = prev2_nm;
                    step.prev_out        = out_db[prev2_slot];
                    step.prev_sa         = g_hmx_sa_db[prev2_slot];
                    step.prev_uniform_sa = g_hmx_uniform_sa_db[prev2_slot];

                    step.has_next_prepare = 1;
                    step.next_b0          = cur_b0;
                    step.next_m_valid     = cur_m_valid;
                    step.next_act         = act_db[cur_slot];
                    step.next_sa          = g_hmx_sa_db[cur_slot];
                    step.next_inv_sa      = g_hmx_inv_sa_db[cur_slot];
                    step.next_uniform_sa  = &g_hmx_uniform_sa_db[cur_slot];

                    siren_parallel_for(4u, siren_conv_concurrent_step_worker, &step);

                    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                        uint64_t t1 = siren_qtimer_now();
                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                        out->used_hmx = 1u;
                        out->used_udma = use_udma ? 1u : 0u;
                        return SIREN_ERR_NONFINITE;
                    }

                    prev2_b0      = prev_b0;
                    prev2_m_valid = prev_m_valid;
                    prev2_nm      = prev_nm;
                    prev2_slot    = prev_slot;
                    has_prev2     = 1;

                    prev_b0      = cur_b0;
                    prev_m_valid = cur_m_valid;
                    prev_nm      = ((cur_m_valid + 31u) & ~31u) >> 5;
                    prev_slot    = cur_slot;
                }

                /* Drain step: Thread 0 runs HMX for last chunk while Threads 1..3 unpack prev2. */
                siren_bar3_init(&step.bar, 3);
                step.has_hmx          = 1;
                step.inject_this_hmx  = !injected;
                injected              = 1;
                step.hmx_nm           = prev_nm;
                step.hmx_act          = act_db[prev_slot];
                step.hmx_out          = out_db[prev_slot];
                step.has_prev_unpack  = has_prev2;
                step.prev_b0          = prev2_b0;
                step.prev_m_valid     = prev2_m_valid;
                step.prev_nm          = prev2_nm;
                step.prev_out         = out_db[prev2_slot];
                step.prev_sa          = g_hmx_sa_db[prev2_slot];
                step.prev_uniform_sa  = g_hmx_uniform_sa_db[prev2_slot];
                step.has_next_prepare = 0;
                siren_parallel_for(4u, siren_conv_concurrent_step_worker, &step);

                if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                    uint64_t t1 = siren_qtimer_now();
                    out->elapsed_us = siren_qtimer_us(t1 - t0);
                    out->used_hmx = 1u;
                    out->used_udma = use_udma ? 1u : 0u;
                    return SIREN_ERR_NONFINITE;
                }

                /* Final unpack for last chunk using single-pass tiled unpack across 4 threads. */
                void *last_yb = (uint8_t *)y + (size_t)prev_b0 * c_out * elem_sz;
                const void *last_rb = residual ? (const uint8_t *)residual + (size_t)prev_b0 * c_out * elem_sz : NULL;
                siren_conv_unpack_batch(
                    out_db[prev_slot], 0u, nt, nt, prev_nm, prev_m_valid, c_out,
                    g_hmx_sa_db[prev_slot], sw, bias, last_rb, 0, 0, 0.0f,
                    do_stats, use_thr_stats, use_udma, scratch_avail,
                    g_hmx_uniform_sa_db[prev_slot], 0, 0, stats_sum, stats_sq, &nf_flag, last_yb);
                if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                    uint64_t t1 = siren_qtimer_now();
                    out->elapsed_us = siren_qtimer_us(t1 - t0);
                    out->used_hmx = 1u;
                    out->used_udma = use_udma ? 1u : 0u;
                    return SIREN_ERR_NONFINITE;
                }
            } else if (use_double_buf && t_out > bt) {
                /* Pipelined double-buffered Conv1d: HMX(prev) overlaps with unpack(prev-1) & prepare(cur)! */
                uint32_t prev_b0 = 0u;
                uint32_t prev_m_valid = bt;
                uint32_t prev_nm = nm_bt;
                uint32_t prev_slot = 0u;

                siren_conv_prepare_window(
                    x, t_in, t_out, c_in, kc, 0u, bt, prev_m_valid,
                    kernel, stride, pad, dilation, act_f16, use_udma, no_b2_conv, scratch_avail, adain_ptr,
                    halo_ptr, g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &g_hmx_uniform_sa_db[0], act_db[0]);

                for (uint32_t i = 0u; i < nt; i++) {
                    const uint16_t *wt = wgt_base + (size_t)i * k_eff_tiles * SIREN_HMX_TILE_ELMS;
                    for (uint32_t mt = 0u; mt < prev_nm; mt++) {
                        const uint16_t *at = act_db[0] + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;
                        uint16_t *ot = out_db[0] + (size_t)(i * prev_nm + mt) * SIREN_HMX_TILE_ELMS;
                        siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, k_eff_tiles);
                    }
                }

                for (uint32_t cur_b0 = bt; cur_b0 < t_out; cur_b0 += bt) {
                    uint32_t cur_slot = prev_slot ^ 1u;
                    uint32_t cur_m_valid = t_out - cur_b0;
                    if (cur_m_valid > bt) cur_m_valid = bt;
                    uint32_t cur_nm = ((cur_m_valid + 31u) & ~31u) >> 5;

                    /* Prepare cur_b0 on Page 0 -> act_db[cur_slot] while HMX executes prev_b0 on Page 1. */
                    siren_conv_prepare_window(
                        x, t_in, t_out, c_in, kc, cur_b0, bt, cur_m_valid,
                        kernel, stride, pad, dilation, act_f16, use_udma, no_b2_conv, scratch_avail, adain_ptr,
                        halo_ptr, g_hmx_sa_db[cur_slot], g_hmx_inv_sa_db[cur_slot],
                        &g_hmx_uniform_sa_db[cur_slot], act_db[cur_slot]);

                    siren_hmx_wait_tiles(out_db[prev_slot], nt * prev_nm);
                    if (!injected) {
                        siren_hmx_maybe_inject_nonfinite(out_db[prev_slot], inj_flags);
                        injected = 1;
                    }

                    /* Launch HMX for cur_b0 immediately so HMX runs while HVX/UDMA unpacks prev_b0! */
                    for (uint32_t i = 0u; i < nt; i++) {
                        const uint16_t *wt = wgt_base + (size_t)i * k_eff_tiles * SIREN_HMX_TILE_ELMS;
                        for (uint32_t mt = 0u; mt < cur_nm; mt++) {
                            const uint16_t *at = act_db[cur_slot] + (size_t)mt * k_eff_tiles * SIREN_HMX_TILE_ELMS;
                            uint16_t *ot = out_db[cur_slot] + (size_t)(i * cur_nm + mt) * SIREN_HMX_TILE_ELMS;
                            siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, k_eff_tiles);
                        }
                    }

                    void *prev_yb = (uint8_t *)y + (size_t)prev_b0 * c_out * elem_sz;
                    const void *prev_rb = residual ? (const uint8_t *)residual + (size_t)prev_b0 * c_out * elem_sz : NULL;
                    siren_conv_unpack_batch(
                        out_db[prev_slot], 0u, nt, nt, prev_nm, prev_m_valid, c_out,
                        g_hmx_sa_db[prev_slot], sw, bias, prev_rb, act_f16, use_leaky, slope,
                        do_stats, use_thr_stats, use_udma, scratch_avail,
                        g_hmx_uniform_sa_db[prev_slot], 0, no_b2_conv, stats_sum, stats_sq, &nf_flag, prev_yb);
                    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                        uint64_t t1 = siren_qtimer_now();
                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                        out->used_hmx = 1u;
                        out->used_udma = use_udma ? 1u : 0u;
                        return SIREN_ERR_NONFINITE;
                    }

                    prev_b0 = cur_b0;
                    prev_m_valid = cur_m_valid;
                    prev_nm = cur_nm;
                    prev_slot = cur_slot;
                }

                siren_hmx_wait_tiles(out_db[prev_slot], nt * prev_nm);
                if (!injected) {
                    siren_hmx_maybe_inject_nonfinite(out_db[prev_slot], inj_flags);
                    injected = 1;
                }
                void *prev_yb = (uint8_t *)y + (size_t)prev_b0 * c_out * elem_sz;
                const void *prev_rb = residual ? (const uint8_t *)residual + (size_t)prev_b0 * c_out * elem_sz : NULL;
                siren_conv_unpack_batch(
                    out_db[prev_slot], 0u, nt, nt, prev_nm, prev_m_valid, c_out,
                    g_hmx_sa_db[prev_slot], sw, bias, prev_rb, act_f16, use_leaky, slope,
                    do_stats, use_thr_stats, use_udma, scratch_avail,
                    g_hmx_uniform_sa_db[prev_slot], 0, no_b2_conv, stats_sum, stats_sq, &nf_flag, prev_yb);
                if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                    uint64_t t1 = siren_qtimer_now();
                    out->elapsed_us = siren_qtimer_us(t1 - t0);
                    out->used_hmx = 1u;
                    out->used_udma = use_udma ? 1u : 0u;
                    return SIREN_ERR_NONFINITE;
                }
            } else if (full_layer_fits) {
                /* Weights are VTCM-resident: stage/amax/pack each input window ONCE per b0! */
                for (uint32_t b0 = 0u; b0 < t_out; b0 += bt) {
                    uint32_t m_valid = t_out - b0;
                    if (m_valid > bt) m_valid = bt;
                    uint32_t nm = ((m_valid + 31u) & ~31u) >> 5;
                    void *yb = (uint8_t *)y + (size_t)b0 * c_out * elem_sz;
                    const void *rb = residual ? (const uint8_t *)residual + (size_t)b0 * c_out * elem_sz : NULL;
                    int uniform_sa = 0;

                    siren_conv_prepare_window(
                        x, t_in, t_out, c_in, kc, b0, bt, m_valid,
                        kernel, stride, pad, dilation, act_f16, use_udma, no_b2_conv, scratch_avail, adain_ptr,
                        halo_ptr, g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &uniform_sa, act_base);
                    siren_conv_run_sub_batches(
                        bias_tile, act_base, wgt_base, out_base,
                        0u, nt, out_nt_cap, nm, m_valid, c_out, k_eff_tiles,
                        g_hmx_sa_db[0], sw, bias, rb, act_f16, use_leaky, slope,
                        do_stats, use_thr_stats, use_udma, nt, scratch_avail, uniform_sa, no_fast, no_b2_conv,
                        inj_flags, &injected, stats_sum, stats_sq, &nf_flag, yb);
                    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                        uint64_t t1 = siren_qtimer_now();
                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                        out->used_hmx = 1u;
                        out->used_udma = use_udma ? 1u : 0u;
                        return SIREN_ERR_NONFINITE;
                    }
                }
            } else {
                /* Streaming weights: load each nt0 chunk once, with VTCM-staged input windows */
                for (uint32_t nt0 = 0u; nt0 < nt; nt0 += nt_batch) {
                    uint32_t cnt = nt - nt0;
                    if (cnt > nt_batch) cnt = nt_batch;
                    siren_hmx_load_wgt_tiles(
                        w_tiles + (size_t)nt0 * k_eff_tiles * SIREN_HMX_TILE_ELMS,
                        wgt_base, cnt * k_eff_tiles, use_udma);

                    for (uint32_t b0 = 0u; b0 < t_out; b0 += bt) {
                        uint32_t m_valid = t_out - b0;
                        if (m_valid > bt) m_valid = bt;
                        uint32_t nm = ((m_valid + 31u) & ~31u) >> 5;
                        void *yb = (uint8_t *)y + (size_t)b0 * c_out * elem_sz;
                        const void *rb = residual ? (const uint8_t *)residual + (size_t)b0 * c_out * elem_sz : NULL;
                        int uniform_sa = 0;

                        siren_conv_prepare_window(
                            x, t_in, t_out, c_in, kc, b0, bt, m_valid,
                            kernel, stride, pad, dilation, act_f16, use_udma, no_b2_conv, scratch_avail, adain_ptr,
                            NULL, g_hmx_sa_db[0], g_hmx_inv_sa_db[0], &uniform_sa, act_base);
                        siren_conv_run_sub_batches(
                            bias_tile, act_base, wgt_base, out_base,
                            nt0, cnt, out_nt_cap, nm, m_valid, c_out, k_eff_tiles,
                            g_hmx_sa_db[0], sw, bias, rb, act_f16, use_leaky, slope,
                            do_stats, use_thr_stats, use_udma, nt, scratch_avail, uniform_sa, no_fast, no_b2_conv,
                            inj_flags, &injected, stats_sum, stats_sq, &nf_flag, yb);
                        if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 1u;
                            out->used_udma = use_udma ? 1u : 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                    }
                }
            }

            if (do_stats && use_thr_stats) {
                uint32_t c = 0u;
                for (; c + 32u <= c_out; c += 32u) {
                    HVX_Vector vs = Q6_V_vzero();
                    HVX_Vector vq = Q6_V_vzero();
                    for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
                        vs = Q6_Vqf32_vadd_Vqf32Vsf(vs, *(const HVX_UVector *)(const void *)(g_conv_thr_sum[t] + c));
                        vq = Q6_Vqf32_vadd_Vqf32Vsf(vq, *(const HVX_UVector *)(const void *)(g_conv_thr_sq[t] + c));
                    }
                    *((HVX_UVector *)(void *)(stats_sum + c)) = Q6_Vsf_equals_Vqf32(vs);
                    *((HVX_UVector *)(void *)(stats_sq + c))  = Q6_Vsf_equals_Vqf32(vq);
                }
                for (; c < c_out; c++) {
                    float s = 0.0f, q = 0.0f;
                    for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
                        s += g_conv_thr_sum[t][c];
                        q += g_conv_thr_sq[t][c];
                    }
                    stats_sum[c] = s;
                    stats_sq[c] = q;
                }
            }
        } else {
            /* Very wide kernel/channel conv: split over tap_chunk and accumulate in FP32 */
            const float *lut = siren_f16_lut();
            static float acc[32][32];
            for (uint32_t b0 = 0u; b0 < t_out; b0 += 32u) {
                uint32_t m_valid = t_out - b0;
                if (m_valid > 32u) m_valid = 32u;
                void *yb = (uint8_t *)y + (size_t)b0 * c_out * elem_sz;
                const void *rb = residual ? (const uint8_t *)residual + (size_t)b0 * c_out * elem_sz : NULL;

                for (uint32_t m = 0u; m < m_valid; m++) {
                    uint32_t to = b0 + m;
                    float amax = 0.0f;
                    for (uint32_t tap = 0u; tap < kernel; tap++) {
                        int32_t s = (int32_t)(to * stride + tap * dilation) - (int32_t)pad;
                        if (s < 0 || (uint32_t)s >= t_in) continue;
                        float a = 0.0f;
                        if (adain_ptr) {
                            const float *xr = (const float *)x + (size_t)(uint32_t)s * c_in;
                            for (uint32_t c = 0u; c < c_in; c++) {
                                float yv = siren_adain_snake_eval_scalar(
                                    xr[c], c, adain_ptr->use_affine, adain_ptr->alpha, adain_ptr->inv_alpha);
                                float av = siren_fabsf(yv);
                                if (av > a) a = av;
                            }
                        } else {
                            a = act_f16
                                ? siren_hvx_row_amax_f16((const uint16_t *)x + (size_t)(uint32_t)s * c_in, c_in)
                                : siren_hvx_row_amax_f32((const float *)x + (size_t)(uint32_t)s * c_in, c_in);
                        }
                        if (a > amax) amax = a;
                    }
                    siren_pow2_scale_for_max(amax, &g_hmx_sa[m], &g_hmx_inv_sa[m]);
                }

                for (uint32_t nt_i = 0u; nt_i < nt; nt_i++) {
                    uint32_t n0 = nt_i * 32u;
                    uint32_t ln_end = (n0 + 32u <= c_out) ? 32u : (c_out - n0);
                    siren_memset_zero(acc, sizeof(acc));

                    for (uint32_t ts = 0u; ts < kernel; ts += tap_chunk) {
                        uint32_t tc = kernel - ts;
                        if (tc > tap_chunk) tc = tap_chunk;
                        uint32_t tc_tiles = tc * kc;
                        siren_hmx_pack_conv_job_t pj = {
                            x, t_in, t_out, c_in, kc, b0, m_valid,
                            ts, tc, stride, pad, dilation, 0, (int32_t)t_in, act_f16, act_base, g_hmx_inv_sa, adain_ptr
                        };
                        siren_hmx_pack_conv_worker(0u, 1u, 0u, 16u, &pj);
                        siren_hmx_load_wgt_tiles(
                            w_tiles + ((size_t)nt_i * kernel + ts) * kc * SIREN_HMX_TILE_ELMS,
                            wgt_base, tc_tiles, use_udma);
                        siren_hmx_matmul_tile_f16(bias_tile, act_base, wgt_base, out_base, tc_tiles);
                        if (!injected) {
                            siren_hmx_maybe_inject_nonfinite(out_base, inj_flags);
                            injected = 1;
                        }
                        for (uint32_t lm = 0u; lm < m_valid; lm++) {
                            uint32_t o_off = (lm >> 1) * 64u + (lm & 1u);
                            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                                uint16_t h = out_base[o_off + ln * 2u];
                                if ((h & 0x7c00u) == 0x7c00u) {
                                    __atomic_store_n(&nf_flag, 1, __ATOMIC_RELAXED);
                                }
                                acc[lm][ln] += lut[h];
                            }
                        }
                    }
                    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                        uint64_t t1 = siren_qtimer_now();
                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                        out->used_hmx = 1u;
                        out->used_udma = use_udma ? 1u : 0u;
                        return SIREN_ERR_NONFINITE;
                    }

                    for (uint32_t lm = 0u; lm < m_valid; lm++) {
                        float sm = g_hmx_sa[lm];
                        for (uint32_t ln = 0u; ln < ln_end; ln++) {
                            uint32_t c = n0 + ln;
                            float v = acc[lm][ln] * (sm * sw[c]);
                            if (bias) v += bias[c];
                            if (rb) {
                                v += act_f16
                                    ? lut[((const uint16_t *)rb)[(size_t)lm * c_out + c]]
                                    : ((const float *)rb)[(size_t)lm * c_out + c];
                            }
                            if (use_leaky && v < 0.0f) v *= slope;
                            if (act_f16) {
                                ((uint16_t *)yb)[(size_t)lm * c_out + c] = siren_f32_to_f16_rne(v);
                            } else {
                                ((float *)yb)[(size_t)lm * c_out + c] = v;
                            }
                            if (do_stats) {
                                stats_sum[c] += v;
                                stats_sq[c] += v * v;
                            }
                        }
                    }
                }
            }
        }
    }

    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    out->used_hmx = 1u;
    out->used_udma = use_udma ? 1u : 0u;
    return 0;
}

/* ============================================================================
 * SIREN_OP_HMX_CONVT1D_UPS
 * Fused tiled HMX ConvTranspose1d upsampling (kernel == 2*stride, pad == stride/2,
 * groups == 1, c_out % 32 == 0). Intermediate Z [BT, 2*stride, c_out] stays in VTCM!
 * ============================================================================ */
static inline void siren_ups_write_row(
    const float *z_cur,   /* NULL for final tail flush */
    const float *z_prev,  /* NULL for t == 0 */
    const float *bias,
    uint32_t     c_out,
    int          act_f16,
    int          use_leaky,
    float        leaky_slope,
    void        *dst_row) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_slope = siren_hvx_vsplat_f32(leaky_slope);
    for (uint32_t c = 0u; c < c_out; c += 32u) {
        HVX_Vector v = z_cur ? *(const HVX_UVector *)(const void *)(z_cur + c) : v_zero;
        if (z_prev) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                v, *(const HVX_UVector *)(const void *)(z_prev + c)));
        }
        if (bias) {
            v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(
                v, *(const HVX_UVector *)(const void *)(bias + c)));
        }
        if (use_leaky) {
            HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v, v_zero);
            HVX_Vector v_neg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, v_slope));
            v = Q6_V_vmux_QVV(q_pos, v, v_neg);
        }
        if (!act_f16) {
            *((HVX_UVector *)(void *)((float *)dst_row + c)) = v;
        } else {
            HVX_Vector v_hf = siren_hvx_f32_to_f16(v, v_zero);
            uint16_t tmp_o[64] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)tmp_o) = v_hf;
            siren_memcpy_u8((uint16_t *)dst_row + c, tmp_o, 64u);
        }
    }
}

typedef struct {
    const float *z_buf;
    const float *tail_buf;
    const float *bias;
    void        *y;
    uint32_t     b0;
    uint32_t     p_offset;
    uint32_t     t_out;
    uint32_t     c_out;
    uint32_t     stride;
    uint32_t     pad;
    uint32_t     n_mm;
    uint32_t     tail_floats;
    int          act_f16;
    int          use_leaky;
    float        slope;
    size_t       elem_sz;
} siren_ups_ola_job_t;

SIREN_NOINLINE static void siren_ups_ola_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_ups_ola_job_t *j = (const siren_ups_ola_job_t *)arg;
    for (uint32_t m = start; m < end; m++) {
        uint32_t gt = j->b0 + m;
        const float *zf = j->z_buf + (size_t)m * j->n_mm;
        const float *prev_h1 = (gt == 0u) ? NULL
            : ((m == 0u) ? j->tail_buf : (zf - j->n_mm + j->tail_floats));
        for (uint32_t r = 0u; r < j->stride; r++) {
            int32_t p = (int32_t)(gt * j->stride + r) - (int32_t)j->pad;
            if (p >= 0 && (uint32_t)p < j->t_out) {
                uint32_t p_idx = (uint32_t)p - j->p_offset;
                void *dst_row = (uint8_t *)j->y + (size_t)p_idx * j->c_out * j->elem_sz;
                siren_ups_write_row(
                    zf + (size_t)r * j->c_out,
                    prev_h1 ? (prev_h1 + (size_t)r * j->c_out) : NULL,
                    j->bias, j->c_out, j->act_f16, j->use_leaky, j->slope, dst_row);
            }
        }
    }
}

static int32_t siren_op_hmx_convt1d_ups(const SirenKernelIn *in, SirenKernelOut *out) {
    uint32_t t_in   = in->m;
    uint32_t c_out  = in->n;
    uint32_t c_in   = in->k;
    uint32_t kernel = in->kernel;
    uint32_t stride = in->stride;
    uint32_t pad    = in->pad;
    uint32_t groups = in->groups ? in->groups : 1u;

    if (t_in == 0u || c_out == 0u || c_in == 0u || stride == 0u) return -2;
    if (t_in > 0x3fffffffu || c_out > 0xffffu || c_in > 0x3fffffffu || stride > 0xffffu) return -2;
    if (!in->a_va || !in->b_va || !in->c_va || !in->out_va) return -2;
    if (groups != 1u || kernel != 2u * stride || pad != (stride >> 1) || (c_out & 31u) != 0u) return -2;

    uint64_t t_out64 = (uint64_t)(t_in - 1u) * (uint64_t)stride + (uint64_t)kernel - 2u * (uint64_t)pad;
    if (t_out64 == 0u || t_out64 > 0x3fffffffu) return -2;
    uint32_t t_out = (uint32_t)t_out64;
    out->out_t = t_out;

    const void *x = (const void *)(uintptr_t)in->a_va;
    const uint16_t *w_tiles = (const uint16_t *)(uintptr_t)in->b_va;
    const float *sw = (const float *)(uintptr_t)in->c_va;
    const float *bias = in->d_va ? (const float *)(uintptr_t)in->d_va : NULL;
    void *y = (void *)(uintptr_t)in->out_va;

    int act_f16   = (in->flags & SIREN_KFLAG_ACT_F16) != 0u;
    int use_leaky = (in->flags & SIREN_KFLAG_LEAKY_RELU) != 0u;
    float slope   = in->fparam1;
    int force_hvx = (in->flags & SIREN_KFLAG_FORCE_HVX) != 0u;
    int no_fast   = (in->flags & SIREN_KFLAG_NO_FAST_KERNELS) != 0u;
    uint32_t inj_flags = in->flags & (SIREN_KFLAG_TEST_INJECT_INF | SIREN_KFLAG_TEST_INJECT_NAN);
    int use_hmx   = (!force_hvx) && siren_hmx_is_ready();
    int use_udma  = (!(in->flags & SIREN_KFLAG_FORCE_NO_UDMA)) && siren_udma_is_ready();
    uint32_t iters = in->iters ? in->iters : 1u;

    uint64_t tail_floats64 = (uint64_t)stride * (uint64_t)c_out;
    uint64_t n_mm64 = 2u * tail_floats64;
    if (n_mm64 > 0x3fffffffu) return -2;
    uint32_t n_mm = (uint32_t)n_mm64;
    uint32_t nt = (n_mm + 31u) >> 5;
    uint32_t kt = (c_in + 31u) >> 5;
    size_t elem_sz = act_f16 ? 2u : 4u;

    uint32_t tail_floats = (uint32_t)tail_floats64;
    uint64_t tail_bytes64 = (tail_floats64 * sizeof(float) + 127u) & ~(uint64_t)127u;
    uint64_t frame_bytes64 = n_mm64 * sizeof(float);
    uint32_t vtcm_sz = siren_vtcm_bytes();
    uint32_t scratch_avail = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
    if (scratch_avail > VTCM_SCRATCH_BYTES) scratch_avail = VTCM_SCRATCH_BYTES;
    if (frame_bytes64 == 0u || tail_bytes64 + frame_bytes64 > (uint64_t)scratch_avail) return -4;
    uint32_t tail_bytes = (uint32_t)tail_bytes64;
    uint32_t frame_bytes = (uint32_t)frame_bytes64;

    uint32_t bt_max = (scratch_avail - tail_bytes) / frame_bytes;
    if (bt_max >= 64u) {
        bt_max = 64u;
    } else if (bt_max >= 32u) {
        bt_max = 32u;
    }
    if (bt_max == 0u) return -4;

    uint8_t *pool = use_hmx ? siren_vtcm_ptr(VTCM_HMX_POOL_OFF) : NULL;
    if (use_hmx && (!pool || siren_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES)) {
        return -3;
    }
    uint32_t avail = VTCM_HMX_POOL_BYTES - SIREN_HMX_BIAS_BYTES;
    if (use_hmx) {
        uint32_t nm_chk = (bt_max + 31u) >> 5;
        uint32_t need_act = (nm_chk * kt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint32_t need_out = (nm_chk * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
        if (bt_max > 32u && need_act + need_out + kt * SIREN_HMX_TILE_BYTES > avail) {
            bt_max = 32u;
        }
    }

    uint32_t z_and_tail_bytes = tail_bytes + bt_max * frame_bytes;
    uint8_t *scratch = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, z_and_tail_bytes);
    if (!scratch || !siren_f16_lut()) return -3;

    float *z_buf = (float *)(void *)scratch;
    float *tail_buf = (float *)(void *)(scratch + (size_t)bt_max * frame_bytes);
    uint32_t ola_off_aligned = (z_and_tail_bytes + 127u) & ~127u;
    uint32_t ola_avail = (scratch_avail > ola_off_aligned) ? (scratch_avail - ola_off_aligned) : 0u;
    uint8_t *ola_out_buf = (!no_fast && !act_f16 && use_udma &&
                            (((c_out * (uint32_t)sizeof(float)) & 127u) == 0u) &&
                            (((uintptr_t)y & 127u) == 0u) &&
                            ola_avail > 0u)
        ? siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF + ola_off_aligned, ola_avail)
        : NULL;

    uint64_t t0 = siren_qtimer_now();

    if (!use_hmx) {
        const float *lut = siren_f16_lut();
        for (uint32_t it = 0u; it < iters; it++) {
            int injected = 0;
            for (uint32_t b0 = 0u; b0 < t_in; b0 += bt_max) {
                uint32_t m_valid = t_in - b0;
                if (m_valid > bt_max) m_valid = bt_max;
                const void *xb = (const uint8_t *)x + (size_t)b0 * c_in * elem_sz;
                /* Compute Z in FP32 (always FP32 scratch) */
                for (uint32_t m = 0u; m < m_valid; m++) {
                    for (uint32_t n = 0u; n < n_mm; n++) {
                        uint32_t nt_i = n >> 5;
                        uint32_t ln = n & 31u;
                        float acc = 0.0f;
                        const uint16_t *wt_row = w_tiles + (size_t)nt_i * kt * SIREN_HMX_TILE_ELMS;
                        for (uint32_t kti = 0u; kti < kt; kti++) {
                            const uint16_t *wt = wt_row + (size_t)kti * SIREN_HMX_TILE_ELMS;
                            uint32_t k_base = kti * 32u;
                            uint32_t k_lim = (k_base + 32u <= c_in) ? 32u : (c_in - k_base);
                            for (uint32_t lk = 0u; lk < k_lim; lk++) {
                                float xv;
                                if (act_f16) {
                                    uint16_t x_bits = ((const uint16_t *)xb)[(size_t)m * c_in + k_base + lk];
                                    if ((x_bits & 0x7c00u) == 0x7c00u) {
                                        uint64_t t1 = siren_qtimer_now();
                                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                                        out->used_hmx = 0u;
                                        out->used_udma = 0u;
                                        return SIREN_ERR_NONFINITE;
                                    }
                                    xv = lut[x_bits];
                                } else {
                                    xv = ((const float *)xb)[(size_t)m * c_in + k_base + lk];
                                }
                                uint16_t w_bits = wt[(lk >> 1) * 64u + ln * 2u + (lk & 1u)];
                                if ((w_bits & 0x7c00u) == 0x7c00u) {
                                    uint64_t t1 = siren_qtimer_now();
                                    out->elapsed_us = siren_qtimer_us(t1 - t0);
                                    out->used_hmx = 0u;
                                    out->used_udma = 0u;
                                    return SIREN_ERR_NONFINITE;
                                }
                                float wv = lut[w_bits];
                                acc += xv * wv;
                            }
                        }
                        if (inj_flags != 0u && !injected) {
                            acc = siren_u32_to_f32((inj_flags & SIREN_KFLAG_TEST_INJECT_NAN) ? 0x7fc00000u : 0x7f800000u);
                            injected = 1;
                        }
                        float v = acc * sw[n];
                        if ((siren_f32_to_u32(acc) & 0x7f800000u) == 0x7f800000u ||
                            (siren_f32_to_u32(v) & 0x7f800000u) == 0x7f800000u) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 0u;
                            out->used_udma = 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                        z_buf[(size_t)m * n_mm + n] = v;
                    }
                }
                /* Overlap-add into y */
                for (uint32_t m = 0u; m < m_valid; m++) {
                    uint32_t gt = b0 + m;
                    const float *zf = z_buf + (size_t)m * n_mm;
                    const float *prev_h1 = (gt == 0u) ? NULL : ((m == 0u) ? tail_buf : (zf - n_mm + tail_floats));
                    for (uint32_t r = 0u; r < stride; r++) {
                        int32_t p = (int32_t)(gt * stride + r) - (int32_t)pad;
                        if (p >= 0 && (uint32_t)p < t_out) {
                            void *dst_row = (uint8_t *)y + (size_t)(uint32_t)p * c_out * elem_sz;
                            siren_ups_write_row(
                                zf + (size_t)r * c_out,
                                prev_h1 ? (prev_h1 + (size_t)r * c_out) : NULL,
                                bias, c_out, act_f16, use_leaky, slope, dst_row);
                            for (uint32_t c = 0u; c < c_out; c++) {
                                int nf = act_f16
                                    ? ((((const uint16_t *)dst_row)[c] & 0x7c00u) == 0x7c00u)
                                    : ((siren_f32_to_u32(((const float *)dst_row)[c]) & 0x7f800000u) == 0x7f800000u);
                                if (nf) {
                                    uint64_t t1 = siren_qtimer_now();
                                    out->elapsed_us = siren_qtimer_us(t1 - t0);
                                    out->used_hmx = 0u;
                                    out->used_udma = 0u;
                                    return SIREN_ERR_NONFINITE;
                                }
                            }
                        }
                    }
                }
                siren_memcpy_u8(tail_buf, z_buf + (size_t)(m_valid - 1u) * n_mm + tail_floats,
                                (size_t)tail_floats * sizeof(float));
            }
            /* Flush final tail half */
            for (uint32_t r = 0u; r < stride; r++) {
                int32_t p = (int32_t)(t_in * stride + r) - (int32_t)pad;
                if (p >= 0 && (uint32_t)p < t_out) {
                    void *dst_row = (uint8_t *)y + (size_t)(uint32_t)p * c_out * elem_sz;
                    siren_ups_write_row(NULL, tail_buf + (size_t)r * c_out,
                                        bias, c_out, act_f16, use_leaky, slope, dst_row);
                    for (uint32_t c = 0u; c < c_out; c++) {
                        int nf = act_f16
                            ? ((((const uint16_t *)dst_row)[c] & 0x7c00u) == 0x7c00u)
                            : ((siren_f32_to_u32(((const float *)dst_row)[c]) & 0x7f800000u) == 0x7f800000u);
                        if (nf) {
                            uint64_t t1 = siren_qtimer_now();
                            out->elapsed_us = siren_qtimer_us(t1 - t0);
                            out->used_hmx = 0u;
                            out->used_udma = 0u;
                            return SIREN_ERR_NONFINITE;
                        }
                    }
                }
            }
        }
        uint64_t t1 = siren_qtimer_now();
        out->elapsed_us = siren_qtimer_us(t1 - t0);
        out->used_hmx = 0u;
        out->used_udma = 0u;
        return 0;
    }

    const void *bias_tile = pool;
    uint8_t *arena = pool + SIREN_HMX_BIAS_BYTES;

    uint32_t nm_bt = (bt_max + 31u) >> 5;
    uint32_t act_bytes = (nm_bt * kt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t min_out_bytes = (nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    if (act_bytes + min_out_bytes + kt * SIREN_HMX_TILE_BYTES > avail) return -4;

    uint32_t out_nt_cap = siren_hmx_pick_out_nt_cap(nt, nm_bt, kt, act_bytes, avail);
    uint32_t out_bytes = (out_nt_cap * nm_bt * SIREN_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint16_t *act_base = (uint16_t *)(void *)arena;
    uint16_t *out_base = (uint16_t *)(void *)(arena + act_bytes);
    uint16_t *wgt_base = (uint16_t *)(void *)(arena + act_bytes + out_bytes);
    uint32_t wgt_budget = avail - act_bytes - out_bytes;
    uint32_t full_layer_fits = ((uint64_t)nt * kt * SIREN_HMX_TILE_BYTES <= wgt_budget);

    if (full_layer_fits) {
        siren_hmx_load_wgt_tiles(w_tiles, wgt_base, nt * kt, use_udma);
    }
    uint32_t nt_batch = wgt_budget / (kt * SIREN_HMX_TILE_BYTES);
    if (nt_batch == 0u) nt_batch = 1u;
    volatile int32_t nf_flag = 0;

    for (uint32_t it = 0u; it < iters; it++) {
        int injected = 0;
        for (uint32_t b0 = 0u; b0 < t_in; b0 += bt_max) {
            uint32_t m_valid = t_in - b0;
            if (m_valid > bt_max) m_valid = bt_max;
            uint32_t nm = (m_valid + 31u) >> 5;
            const void *xb = (const uint8_t *)x + (size_t)b0 * c_in * elem_sz;

            siren_hmx_row_amax_job_t aj = { xb, c_in, act_f16, g_hmx_sa_db[0], g_hmx_inv_sa_db[0] };
            if (!no_fast && m_valid >= 16u) {
                siren_parallel_for(m_valid, siren_hmx_row_amax_worker, &aj);
            } else {
                siren_hmx_row_amax_worker(0u, 1u, 0u, m_valid, &aj);
            }
            int uniform_sa = 0;
            if (!no_fast && m_valid >= 32u) {
                float sa0 = g_hmx_sa_db[0][0];
                int same = 1;
                for (uint32_t m = 1u; m < m_valid; m++) {
                    if (g_hmx_sa_db[0][m] != sa0) { same = 0; break; }
                }
                uniform_sa = same;
            }

            siren_hmx_pack_act_job_t pj = {
                xb, m_valid, c_in, 0u, c_in, kt, act_f16, act_base, g_hmx_inv_sa_db[0]
            };
            if (nm >= 2u || kt >= 8u) {
                siren_parallel_for(nm * 16u, siren_hmx_pack_act_worker, &pj);
            } else {
                siren_hmx_pack_act_worker(0u, 1u, 0u, nm * 16u, &pj);
            }

            for (uint32_t nt0 = 0u; nt0 < nt; nt0 += nt_batch) {
                uint32_t cnt = nt - nt0;
                if (cnt > nt_batch) cnt = nt_batch;
                const uint16_t *w_src;
                if (full_layer_fits) {
                    w_src = wgt_base + (size_t)nt0 * kt * SIREN_HMX_TILE_ELMS;
                } else {
                    siren_hmx_load_wgt_tiles(
                        w_tiles + (size_t)nt0 * kt * SIREN_HMX_TILE_ELMS,
                        wgt_base, cnt * kt, use_udma);
                    w_src = wgt_base;
                }
                for (uint32_t sub = 0u; sub < cnt; sub += out_nt_cap) {
                    uint32_t sub_cnt = cnt - sub;
                    if (sub_cnt > out_nt_cap) sub_cnt = out_nt_cap;
                    uint32_t total_out_tiles = sub_cnt * nm;
                    for (uint32_t i = 0u; i < sub_cnt; i++) {
                        const uint16_t *wt = w_src + (size_t)(sub + i) * kt * SIREN_HMX_TILE_ELMS;
                        for (uint32_t mt = 0u; mt < nm; mt++) {
                            const uint16_t *at = act_base + (size_t)mt * kt * SIREN_HMX_TILE_ELMS;
                            uint16_t *ot = out_base + (size_t)(i * nm + mt) * SIREN_HMX_TILE_ELMS;
                            siren_hmx_matmul_tile_f16_async(bias_tile, at, wt, ot, kt);
                        }
                    }
                    siren_hmx_wait_tiles(out_base, total_out_tiles);
                    if (!injected) {
                        siren_hmx_maybe_inject_nonfinite(out_base, inj_flags);
                        injected = 1;
                    }
                    if (!no_fast && (n_mm & 31u) == 0u) {
                        siren_hmx_unpack_f32_vtcm_job_t vj = {
                            out_base, z_buf, nt0 + sub, sub_cnt, nm, m_valid, n_mm,
                            g_hmx_sa_db[0], sw, NULL, 0, 0, uniform_sa, 0, &nf_flag
                        };
                        if (total_out_tiles >= 2u) {
                            siren_parallel_for(total_out_tiles, siren_hmx_unpack_f32_vtcm_worker, &vj);
                        } else {
                            siren_hmx_unpack_f32_vtcm_worker(0u, 1u, 0u, total_out_tiles, &vj);
                        }
                    } else {
                        siren_hmx_unpack_batch_job_t uj = {
                            out_base, nt0 + sub, nm, m_valid, n_mm, n_mm,
                            g_hmx_sa_db[0], sw, NULL, NULL, 0,
                            0, 0.0f, 0, uniform_sa, no_fast, NULL, NULL, &nf_flag, z_buf
                        };
                        if (total_out_tiles >= 2u) {
                            siren_parallel_for(total_out_tiles, siren_hmx_unpack_batch_worker, &uj);
                        } else {
                            siren_hmx_unpack_batch_worker(0u, 1u, 0u, total_out_tiles, &uj);
                        }
                    }
                    if (__atomic_load_n(&nf_flag, __ATOMIC_RELAXED) != 0) {
                        uint64_t t1 = siren_qtimer_now();
                        out->elapsed_us = siren_qtimer_us(t1 - t0);
                        out->used_hmx = 1u;
                        out->used_udma = use_udma ? 1u : 0u;
                        return SIREN_ERR_NONFINITE;
                    }
                }
            }

            /* 4-thread parallel overlap-add Z [m_valid, 2*stride, c_out] into VTCM (then UDMA v2d) or DDR */
            int64_t p_min_raw = (int64_t)((uint64_t)b0 * (uint64_t)stride) - (int64_t)pad;
            int64_t p_max_raw = (int64_t)((uint64_t)(b0 + m_valid) * (uint64_t)stride) - (int64_t)pad - 1;
            uint32_t p_lo = (p_min_raw < 0) ? 0u : (uint32_t)p_min_raw;
            uint32_t p_hi = (p_max_raw + 1 > (int64_t)t_out) ? t_out : (uint32_t)(p_max_raw + 1);
            uint32_t ola_rows = (p_hi > p_lo) ? (p_hi - p_lo) : 0u;
            uint32_t out_row_bytes = c_out * (uint32_t)sizeof(float);
            int use_ola_vtcm = (ola_out_buf != NULL) &&
                               (ola_rows > 0u) &&
                               ((uint64_t)ola_rows * (uint64_t)out_row_bytes <= (uint64_t)ola_avail);

            if (use_ola_vtcm) {
                siren_ups_ola_job_t ola_job = {
                    z_buf, tail_buf, bias, ola_out_buf, b0, p_lo, t_out, c_out, stride, pad,
                    n_mm, tail_floats, 0, use_leaky, slope, sizeof(float)
                };
                if (m_valid >= 4u) {
                    siren_parallel_for(m_valid, siren_ups_ola_worker, &ola_job);
                } else {
                    siren_ups_ola_worker(0u, 1u, 0u, m_valid, &ola_job);
                }
                siren_conv_udma_job_t vj_out = {
                    ola_out_buf,
                    (uint8_t *)y + (size_t)p_lo * out_row_bytes,
                    out_row_bytes
                };
                if (ola_rows >= 4u) {
                    siren_parallel_for(ola_rows, siren_conv_udma_v2d_worker, &vj_out);
                } else {
                    siren_conv_udma_v2d_worker(0u, 1u, 0u, ola_rows, &vj_out);
                }
            } else {
                siren_ups_ola_job_t ola_job = {
                    z_buf, tail_buf, bias, y, b0, 0u, t_out, c_out, stride, pad,
                    n_mm, tail_floats, act_f16, use_leaky, slope, elem_sz
                };
                if (m_valid >= 4u) {
                    siren_parallel_for(m_valid, siren_ups_ola_worker, &ola_job);
                } else {
                    siren_ups_ola_worker(0u, 1u, 0u, m_valid, &ola_job);
                }
            }
            siren_memcpy_u8(tail_buf, z_buf + (size_t)(m_valid - 1u) * n_mm + tail_floats,
                            (size_t)tail_floats * sizeof(float));
        }
        /* Flush final tail half */
        for (uint32_t r = 0u; r < stride; r++) {
            int32_t p = (int32_t)(t_in * stride + r) - (int32_t)pad;
            if (p >= 0 && (uint32_t)p < t_out) {
                void *dst_row = (uint8_t *)y + (size_t)(uint32_t)p * c_out * elem_sz;
                siren_ups_write_row(NULL, tail_buf + (size_t)r * c_out,
                                    bias, c_out, act_f16, use_leaky, slope, dst_row);
            }
        }
    }

    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    out->used_hmx = 1u;
    out->used_udma = use_udma ? 1u : 0u;
    return 0;
}

#endif /* SIREN_DSP_HMX_F16_INC */
