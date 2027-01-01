/* SPDX-License-Identifier: MIT
 * 4-thread HVX-vectorized vector-unit kernels on time-major [T, C] FP32 tensors:
 *   - SIREN_OP_HVX_LAYERNORM
 *   - SIREN_OP_HVX_ADA_LAYERNORM
 *   - SIREN_OP_HVX_ADAIN_1D
 *   - SIREN_OP_HVX_SNAKE_1D
 *   - SIREN_OP_HVX_LEAKY_RELU
 *   - SIREN_OP_HVX_GELU_TANH
 *   - SIREN_OP_HVX_REFLECT_PAD_1D
 *   - SIREN_OP_HVX_INTERLEAVE_2X
 *   - SIREN_OP_HVX_DW_CONVT1D_K3
 *   - SIREN_OP_HVX_SIN
 */
#ifndef SIREN_DSP_VEC_OPS_INC
#define SIREN_DSP_VEC_OPS_INC

#define SIREN_GELU_TWO_SQRT_2_OVER_PI 1.5957691216057308f
#define SIREN_GELU_COEFF              0.044715f

/* Coherent VTCM -> DDR transfer (dst_bypass=0, src_bypass=0), mirror of
 * siren_udma_copy_ddr_to_vtcm_coherent in siren_udma.inc. */
static inline int32_t siren_udma_copy_vtcm_to_ddr_coherent(
    uint32_t tid, const void *src_vtcm, void *dst_ddr, uint32_t n_bytes) {
    if (!src_vtcm || !dst_ddr || n_bytes == 0u) return -1;
    const uint8_t *s = (const uint8_t *)src_vtcm;
    uint8_t *d = (uint8_t *)dst_ddr;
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

/* ----------------------------------------------------------------------------
 * LayerNorm / AdaLayerNorm: x [T, C], gamma [C], beta [C], eps = fparam0
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *x;
    const float *gamma;
    const float *beta;
    float       *out;
    uint32_t     dim;
    float        eps;
    int          ada_mode;
} siren_ln_job_t;

SIREN_NOINLINE static void siren_ln_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_ln_job_t *j = (const siren_ln_job_t *)arg;
    uint32_t dim = j->dim;
    float inv_n = 1.0f / (float)dim;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one = siren_hvx_vsplat_f32(1.0f);

    for (uint32_t r = start; r < end; r++) {
        const float *xr = j->x + (size_t)r * dim;
        float *orow = j->out + (size_t)r * dim;

        HVX_Vector v_sum = v_zero;
        uint32_t c = 0u;
        for (; c + 32u <= dim; c += 32u) {
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, *(const HVX_UVector *)(const void *)(xr + c));
        }
        float sum = (c > 0u) ? siren_hvx_hsum_qf32(v_sum) : 0.0f;
        for (; c < dim; c++) sum += xr[c];
        float mean = sum * inv_n;

        HVX_Vector v_mean = siren_hvx_vsplat_f32(mean);
        HVX_Vector v_var = v_zero;
        c = 0u;
        for (; c + 32u <= dim; c += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + c);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
            v_var = Q6_Vqf32_vadd_Vqf32Vqf32(v_var, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
        }
        float var = (c > 0u) ? siren_hvx_hsum_qf32(v_var) : 0.0f;
        for (; c < dim; c++) {
            float d = xr[c] - mean;
            var += d * d;
        }
        float inv_std = siren_rsqrtf(var * inv_n + j->eps);
        HVX_Vector v_inv = siren_hvx_vsplat_f32(inv_std);

        c = 0u;
        for (; c + 32u <= dim; c += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + c);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
            HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, v_inv));
            if (j->gamma) {
                HVX_Vector vg = *(const HVX_UVector *)(const void *)(j->gamma + c);
                if (j->ada_mode) {
                    vg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, vg));
                }
                vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vn, vg));
            }
            if (j->beta) {
                HVX_Vector vb = *(const HVX_UVector *)(const void *)(j->beta + c);
                vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vn, vb));
            }
            *((HVX_UVector *)(void *)(orow + c)) = vn;
        }
        for (; c < dim; c++) {
            float v = (xr[c] - mean) * inv_std;
            if (j->gamma) {
                v *= j->ada_mode ? (1.0f + j->gamma[c]) : j->gamma[c];
            }
            if (j->beta) v += j->beta[c];
            orow[c] = v;
        }
    }
}

static int32_t siren_op_hvx_layernorm(const SirenKernelIn *in, SirenKernelOut *out, int ada_mode) {
    if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_ln_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        in->b_va ? (const float *)(uintptr_t)in->b_va : NULL,
        in->c_va ? (const float *)(uintptr_t)in->c_va : NULL,
        (float *)(uintptr_t)in->out_va,
        in->n,
        in->fparam0,
        ada_mode
    };
    out->out_t = in->m;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(in->m, siren_ln_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * AdaIN1d (and fused AdaIN+Snake1d / AdaIN+LeakyReLU) on time-major [T, C]:
 *   y[t, c] = (1 + gamma[c]) * ((x[t, c] - mean_t[c]) / sqrt(var_t[c] + eps)) + beta[c]
 *   mode 0: out = y
 *   mode 1: out = y + sin(alpha[c] * y)^2 / alpha[c]
 *   mode 2: out = (y > 0) ? y : y * slope
 * Fast path for C <= 2048 parallelizes contiguously over T (4 threads) and
 * optionally skips Pass 1 & Pass 2 when SIREN_KFLAG_USE_PRECOMP_STATS is set
 * (with automatic exact Pass 2 fallback if catastrophic cancellation is detected).
 * ---------------------------------------------------------------------------- */
#define SIREN_VEC_MAX_CH       2048u
#define SIREN_VEC_MAX_ALPHA_CH 4096u

static float g_vec_inv_alpha[SIREN_VEC_MAX_ALPHA_CH]               __attribute__((aligned(128)));
static float g_adain_thr_sum[SIREN_MAX_WORKERS][SIREN_VEC_MAX_CH]  __attribute__((aligned(128)));
static float g_adain_thr_var[SIREN_MAX_WORKERS][SIREN_VEC_MAX_CH]  __attribute__((aligned(128)));
static float g_adain_mean[SIREN_VEC_MAX_CH]                        __attribute__((aligned(128)));
static float g_adain_var[SIREN_VEC_MAX_CH]                         __attribute__((aligned(128)));
static float g_adain_sc[SIREN_VEC_MAX_CH]                          __attribute__((aligned(128)));
static float g_adain_bias[SIREN_VEC_MAX_CH]                        __attribute__((aligned(128)));
static float g_adain_eff_bias[SIREN_VEC_MAX_CH]                    __attribute__((aligned(128)));

static inline void siren_vec_fill_inv_alpha(const float *alpha, uint32_t C) {
    for (uint32_t c = 0u; c < C; c++) {
        float a = alpha[c];
        g_vec_inv_alpha[c] = (siren_fabsf(a) < 1e-12f) ? 0.0f : (1.0f / a);
    }
}

typedef struct {
    const float *x;
    const float *gamma;
    const float *beta;
    const float *alpha;
    const float *inv_alpha;
    float       *out;
    uint32_t     t_len;
    uint32_t     channels;
    float        eps;
    float        slope;
    int          mode;
    int          use_affine;
} siren_adain_job_t;

#define SIREN_ADAIN_QF32_CHUNK 32u

SIREN_NOINLINE static void siren_adain_pass1_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    if (start >= end) return;
    const siren_adain_job_t *j = (const siren_adain_job_t *)arg;
    uint32_t C = j->channels;
    float *acc = g_adain_thr_sum[tid];
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t c0 = 0u;

    /* Chunk qf32 accumulation every SIREN_ADAIN_QF32_CHUNK rows and flush to sf
     * (Von Neumann implied trailing 1) so truncation bias stays O(CHUNK * 2^-24)
     * instead of O(T * 2^-24), while keeping accumulators in HVX registers. */
    for (; c0 + 256u <= C; c0 += 256u) {
        HVX_Vector t0 = v_zero, t1 = v_zero, t2 = v_zero, t3 = v_zero;
        HVX_Vector t4 = v_zero, t5 = v_zero, t6 = v_zero, t7 = v_zero;
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            HVX_Vector a4 = v_zero, a5 = v_zero, a6 = v_zero, a7 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                const float *xr = j->x + (size_t)t * C + c0;
                a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, *(const HVX_UVector *)(const void *)(xr +   0u));
                a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, *(const HVX_UVector *)(const void *)(xr +  32u));
                a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, *(const HVX_UVector *)(const void *)(xr +  64u));
                a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, *(const HVX_UVector *)(const void *)(xr +  96u));
                a4 = Q6_Vqf32_vadd_Vqf32Vsf(a4, *(const HVX_UVector *)(const void *)(xr + 128u));
                a5 = Q6_Vqf32_vadd_Vqf32Vsf(a5, *(const HVX_UVector *)(const void *)(xr + 160u));
                a6 = Q6_Vqf32_vadd_Vqf32Vsf(a6, *(const HVX_UVector *)(const void *)(xr + 192u));
                a7 = Q6_Vqf32_vadd_Vqf32Vsf(a7, *(const HVX_UVector *)(const void *)(xr + 224u));
            }
            t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, t0));
            t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, t1));
            t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, t2));
            t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, t3));
            t4 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a4, t4));
            t5 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a5, t5));
            t6 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a6, t6));
            t7 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a7, t7));
        }
        *((HVX_UVector *)(void *)(acc + c0 +   0u)) = t0;
        *((HVX_UVector *)(void *)(acc + c0 +  32u)) = t1;
        *((HVX_UVector *)(void *)(acc + c0 +  64u)) = t2;
        *((HVX_UVector *)(void *)(acc + c0 +  96u)) = t3;
        *((HVX_UVector *)(void *)(acc + c0 + 128u)) = t4;
        *((HVX_UVector *)(void *)(acc + c0 + 160u)) = t5;
        *((HVX_UVector *)(void *)(acc + c0 + 192u)) = t6;
        *((HVX_UVector *)(void *)(acc + c0 + 224u)) = t7;
    }
    for (; c0 + 128u <= C; c0 += 128u) {
        HVX_Vector t0 = v_zero, t1 = v_zero, t2 = v_zero, t3 = v_zero;
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                const float *xr = j->x + (size_t)t * C + c0;
                a0 = Q6_Vqf32_vadd_Vqf32Vsf(a0, *(const HVX_UVector *)(const void *)(xr +  0u));
                a1 = Q6_Vqf32_vadd_Vqf32Vsf(a1, *(const HVX_UVector *)(const void *)(xr + 32u));
                a2 = Q6_Vqf32_vadd_Vqf32Vsf(a2, *(const HVX_UVector *)(const void *)(xr + 64u));
                a3 = Q6_Vqf32_vadd_Vqf32Vsf(a3, *(const HVX_UVector *)(const void *)(xr + 96u));
            }
            t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, t0));
            t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, t1));
            t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, t2));
            t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, t3));
        }
        *((HVX_UVector *)(void *)(acc + c0 +  0u)) = t0;
        *((HVX_UVector *)(void *)(acc + c0 + 32u)) = t1;
        *((HVX_UVector *)(void *)(acc + c0 + 64u)) = t2;
        *((HVX_UVector *)(void *)(acc + c0 + 96u)) = t3;
    }
    for (; c0 + 32u <= C; c0 += 32u) {
        HVX_Vector t0 = v_zero;
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                a0 = Q6_Vqf32_vadd_Vqf32Vsf(
                    a0, *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0));
            }
            t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, t0));
        }
        *((HVX_UVector *)(void *)(acc + c0)) = t0;
    }
    for (uint32_t c = c0; c < C; c++) {
        float s = 0.0f;
        for (uint32_t t = start; t < end; t++) {
            s += j->x[(size_t)t * C + c];
        }
        acc[c] = s;
    }
}

SIREN_NOINLINE static void siren_adain_pass2_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    if (start >= end) return;
    const siren_adain_job_t *j = (const siren_adain_job_t *)arg;
    uint32_t C = j->channels;
    float *acc = g_adain_thr_var[tid];
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t c0 = 0u;

    /* For 256-ch blocks, flush chunk sums directly to L1 acc[c0..] every CHUNK rows
     * to stay at 16 live HVX vectors (vm0..vm7 + a0..a7) with zero spills. */
    for (; c0 + 256u <= C; c0 += 256u) {
        HVX_Vector vm0 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 +   0u), v_zero);
        HVX_Vector vm1 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 +  32u), v_zero);
        HVX_Vector vm2 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 +  64u), v_zero);
        HVX_Vector vm3 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 +  96u), v_zero);
        HVX_Vector vm4 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 128u), v_zero);
        HVX_Vector vm5 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 160u), v_zero);
        HVX_Vector vm6 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 192u), v_zero);
        HVX_Vector vm7 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 224u), v_zero);
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            HVX_Vector a4 = v_zero, a5 = v_zero, a6 = v_zero, a7 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                const float *xr = j->x + (size_t)t * C + c0;
                HVX_Vector d;
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr +   0u), v_zero), vm0);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  32u), v_zero), vm1);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  64u), v_zero), vm2);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  96u), v_zero), vm3);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 128u), v_zero), vm4);
                a4 = Q6_Vqf32_vadd_Vqf32Vqf32(a4, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 160u), v_zero), vm5);
                a5 = Q6_Vqf32_vadd_Vqf32Vqf32(a5, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 192u), v_zero), vm6);
                a6 = Q6_Vqf32_vadd_Vqf32Vqf32(a6, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 224u), v_zero), vm7);
                a7 = Q6_Vqf32_vadd_Vqf32Vqf32(a7, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
            }
            *((HVX_UVector *)(void *)(acc + c0 +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, *(const HVX_UVector *)(const void *)(acc + c0 +   0u)));
            *((HVX_UVector *)(void *)(acc + c0 +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, *(const HVX_UVector *)(const void *)(acc + c0 +  32u)));
            *((HVX_UVector *)(void *)(acc + c0 +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, *(const HVX_UVector *)(const void *)(acc + c0 +  64u)));
            *((HVX_UVector *)(void *)(acc + c0 +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, *(const HVX_UVector *)(const void *)(acc + c0 +  96u)));
            *((HVX_UVector *)(void *)(acc + c0 + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a4, *(const HVX_UVector *)(const void *)(acc + c0 + 128u)));
            *((HVX_UVector *)(void *)(acc + c0 + 160u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a5, *(const HVX_UVector *)(const void *)(acc + c0 + 160u)));
            *((HVX_UVector *)(void *)(acc + c0 + 192u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a6, *(const HVX_UVector *)(const void *)(acc + c0 + 192u)));
            *((HVX_UVector *)(void *)(acc + c0 + 224u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a7, *(const HVX_UVector *)(const void *)(acc + c0 + 224u)));
        }
    }
    for (; c0 + 128u <= C; c0 += 128u) {
        HVX_Vector vm0 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 +  0u), v_zero);
        HVX_Vector vm1 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 32u), v_zero);
        HVX_Vector vm2 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 64u), v_zero);
        HVX_Vector vm3 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0 + 96u), v_zero);
        HVX_Vector t0 = v_zero, t1 = v_zero, t2 = v_zero, t3 = v_zero;
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                const float *xr = j->x + (size_t)t * C + c0;
                HVX_Vector d;
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  0u), v_zero), vm0);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 32u), v_zero), vm1);
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 64u), v_zero), vm2);
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
                d = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 96u), v_zero), vm3);
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
            }
            t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, t0));
            t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a1, t1));
            t2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a2, t2));
            t3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a3, t3));
        }
        *((HVX_UVector *)(void *)(acc + c0 +  0u)) = t0;
        *((HVX_UVector *)(void *)(acc + c0 + 32u)) = t1;
        *((HVX_UVector *)(void *)(acc + c0 + 64u)) = t2;
        *((HVX_UVector *)(void *)(acc + c0 + 96u)) = t3;
    }
    for (; c0 + 32u <= C; c0 += 32u) {
        HVX_Vector vm0 = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(g_adain_mean + c0), v_zero);
        HVX_Vector t0 = v_zero;
        for (uint32_t tb = start; tb < end; tb += SIREN_ADAIN_QF32_CHUNK) {
            uint32_t te = (tb + SIREN_ADAIN_QF32_CHUNK < end) ? (tb + SIREN_ADAIN_QF32_CHUNK) : end;
            HVX_Vector a0 = v_zero;
            for (uint32_t t = tb; t < te; t++) {
                HVX_Vector d = Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0), v_zero), vm0);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(d, d));
            }
            t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(a0, t0));
        }
        *((HVX_UVector *)(void *)(acc + c0)) = t0;
    }
    for (uint32_t c = c0; c < C; c++) {
        float m = g_adain_mean[c];
        float s = 0.0f;
        for (uint32_t t = start; t < end; t++) {
            float d = j->x[(size_t)t * C + c] - m;
            s += d * d;
        }
        acc[c] = s;
    }
}

SIREN_NOINLINE static void siren_adain_apply_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    if (start >= end) return;
    const siren_adain_job_t *j = (const siren_adain_job_t *)arg;
    uint32_t C = j->channels;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_slope = siren_hvx_vsplat_f32(j->slope);

    if (j->use_affine) {
        if (j->mode == 0) {
            uint32_t c0 = 0u;
            for (; c0 + 256u <= C; c0 += 256u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +   0u);
                HVX_Vector vs1 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  32u);
                HVX_Vector vs2 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  64u);
                HVX_Vector vs3 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  96u);
                HVX_Vector vs4 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 128u);
                HVX_Vector vs5 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 160u);
                HVX_Vector vs6 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 192u);
                HVX_Vector vs7 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 224u);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +   0u);
                HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  32u);
                HVX_Vector vb2 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  64u);
                HVX_Vector vb3 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  96u);
                HVX_Vector vb4 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 128u);
                HVX_Vector vb5 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 160u);
                HVX_Vector vb6 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 192u);
                HVX_Vector vb7 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 224u);
                for (uint32_t t = start; t < end; t++) {
                    const float *xr = j->x + (size_t)t * C + c0;
                    float *orow = j->out + (size_t)t * C + c0;
                    *((HVX_UVector *)(void *)(orow +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +   0u), vs0), vb0));
                    *((HVX_UVector *)(void *)(orow +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  32u), vs1), vb1));
                    *((HVX_UVector *)(void *)(orow +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  64u), vs2), vb2));
                    *((HVX_UVector *)(void *)(orow +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  96u), vs3), vb3));
                    *((HVX_UVector *)(void *)(orow + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 128u), vs4), vb4));
                    *((HVX_UVector *)(void *)(orow + 160u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 160u), vs5), vb5));
                    *((HVX_UVector *)(void *)(orow + 192u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 192u), vs6), vb6));
                    *((HVX_UVector *)(void *)(orow + 224u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 224u), vs7), vb7));
                }
            }
            for (; c0 + 128u <= C; c0 += 128u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  0u);
                HVX_Vector vs1 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 32u);
                HVX_Vector vs2 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 64u);
                HVX_Vector vs3 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 96u);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  0u);
                HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 32u);
                HVX_Vector vb2 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 64u);
                HVX_Vector vb3 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 96u);
                for (uint32_t t = start; t < end; t++) {
                    const float *xr = j->x + (size_t)t * C + c0;
                    float *orow = j->out + (size_t)t * C + c0;
                    *((HVX_UVector *)(void *)(orow +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  0u), vs0), vb0));
                    *((HVX_UVector *)(void *)(orow + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 32u), vs1), vb1));
                    *((HVX_UVector *)(void *)(orow + 64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 64u), vs2), vb2));
                    *((HVX_UVector *)(void *)(orow + 96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 96u), vs3), vb3));
                }
            }
            for (; c0 + 32u <= C; c0 += 32u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0);
                for (uint32_t t = start; t < end; t++) {
                    HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                    *((HVX_UVector *)(void *)(j->out + (size_t)t * C + c0)) = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vs0), vb0));
                }
            }
            for (uint32_t c = c0; c < C; c++) {
                float sc = g_adain_sc[c];
                float eb = g_adain_eff_bias[c];
                for (uint32_t t = start; t < end; t++) {
                    j->out[(size_t)t * C + c] = j->x[(size_t)t * C + c] * sc + eb;
                }
            }
            return;
        } else if (j->mode == 2) {
            uint32_t c0 = 0u;
            for (; c0 + 256u <= C; c0 += 256u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +   0u);
                HVX_Vector vs1 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  32u);
                HVX_Vector vs2 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  64u);
                HVX_Vector vs3 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  96u);
                HVX_Vector vs4 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 128u);
                HVX_Vector vs5 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 160u);
                HVX_Vector vs6 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 192u);
                HVX_Vector vs7 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 224u);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +   0u);
                HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  32u);
                HVX_Vector vb2 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  64u);
                HVX_Vector vb3 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  96u);
                HVX_Vector vb4 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 128u);
                HVX_Vector vb5 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 160u);
                HVX_Vector vb6 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 192u);
                HVX_Vector vb7 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 224u);
                for (uint32_t t = start; t < end; t++) {
                    const float *xr = j->x + (size_t)t * C + c0;
                    float *orow = j->out + (size_t)t * C + c0;
                    HVX_Vector vy;
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +   0u), vs0), vb0));
                    *((HVX_UVector *)(void *)(orow +   0u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  32u), vs1), vb1));
                    *((HVX_UVector *)(void *)(orow +  32u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  64u), vs2), vb2));
                    *((HVX_UVector *)(void *)(orow +  64u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  96u), vs3), vb3));
                    *((HVX_UVector *)(void *)(orow +  96u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 128u), vs4), vb4));
                    *((HVX_UVector *)(void *)(orow + 128u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 160u), vs5), vb5));
                    *((HVX_UVector *)(void *)(orow + 160u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 192u), vs6), vb6));
                    *((HVX_UVector *)(void *)(orow + 192u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 224u), vs7), vb7));
                    *((HVX_UVector *)(void *)(orow + 224u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                }
            }
            for (; c0 + 128u <= C; c0 += 128u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  0u);
                HVX_Vector vs1 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 32u);
                HVX_Vector vs2 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 64u);
                HVX_Vector vs3 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 96u);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  0u);
                HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 32u);
                HVX_Vector vb2 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 64u);
                HVX_Vector vb3 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 96u);
                for (uint32_t t = start; t < end; t++) {
                    const float *xr = j->x + (size_t)t * C + c0;
                    float *orow = j->out + (size_t)t * C + c0;
                    HVX_Vector vy;
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr +  0u), vs0), vb0));
                    *((HVX_UVector *)(void *)(orow +  0u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 32u), vs1), vb1));
                    *((HVX_UVector *)(void *)(orow + 32u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 64u), vs2), vb2));
                    *((HVX_UVector *)(void *)(orow + 64u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                    vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(xr + 96u), vs3), vb3));
                    *((HVX_UVector *)(void *)(orow + 96u)) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(vy, v_zero), vy, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope)));
                }
            }
            for (; c0 + 32u <= C; c0 += 32u) {
                HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0);
                for (uint32_t t = start; t < end; t++) {
                    HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                    HVX_Vector vy = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vs0), vb0));
                    HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(vy, v_zero);
                    HVX_Vector vneg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope));
                    *((HVX_UVector *)(void *)(j->out + (size_t)t * C + c0)) = Q6_V_vmux_QVV(q_pos, vy, vneg);
                }
            }
            for (uint32_t c = c0; c < C; c++) {
                float sc = g_adain_sc[c];
                float eb = g_adain_eff_bias[c];
                for (uint32_t t = start; t < end; t++) {
                    float y = j->x[(size_t)t * C + c] * sc + eb;
                    if (y < 0.0f) y *= j->slope;
                    j->out[(size_t)t * C + c] = y;
                }
            }
            return;
        } else {
            /* mode == 1: AdaIN + Snake1d using 2-vector interleaved lockstep qf32 kernel. */
            uint32_t c0 = 0u;
            if (j->inv_alpha) {
                int aligned_io = ((((uintptr_t)j->x | (uintptr_t)j->out) & 127u) == 0u) &&
                                 ((C & 31u) == 0u);
                for (; c0 + 64u <= C; c0 += 64u) {
                    HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 +  0u);
                    HVX_Vector vs1 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0 + 32u);
                    HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 +  0u);
                    HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0 + 32u);
                    HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(j->alpha + c0 +  0u), v_zero);
                    HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(j->alpha + c0 + 32u), v_zero);
                    HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(j->inv_alpha + c0 +  0u), v_zero);
                    HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(j->inv_alpha + c0 + 32u), v_zero);
                    if (aligned_io) {
                        for (uint32_t t = start; t < end; t++) {
                            const float *xr = j->x + (size_t)t * C + c0;
                            float *orow = j->out + (size_t)t * C + c0;
                            HVX_Vector vx0 = *(const HVX_Vector *)(const void *)(xr +  0u);
                            HVX_Vector vx1 = *(const HVX_Vector *)(const void *)(xr + 32u);
                            HVX_Vector vo0, vo1;
                            siren_hvx_adain_snake_2v(vx0, vx1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
                            *((HVX_Vector *)(void *)(orow +  0u)) = vo0;
                            *((HVX_Vector *)(void *)(orow + 32u)) = vo1;
                        }
                    } else {
                        for (uint32_t t = start; t < end; t++) {
                            const float *xr = j->x + (size_t)t * C + c0;
                            float *orow = j->out + (size_t)t * C + c0;
                            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr +  0u);
                            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + 32u);
                            HVX_Vector vo0, vo1;
                            siren_hvx_adain_snake_2v(vx0, vx1, vs0, vs1, vb0, vb1, va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
                            *((HVX_UVector *)(void *)(orow +  0u)) = vo0;
                            *((HVX_UVector *)(void *)(orow + 32u)) = vo1;
                        }
                    }
                }
                for (; c0 + 32u <= C; c0 += 32u) {
                    HVX_Vector va0 = *(const HVX_UVector *)(const void *)(j->alpha + c0);
                    HVX_Vector vi0 = *(const HVX_UVector *)(const void *)(j->inv_alpha + c0);
                    HVX_Vector vs0 = *(const HVX_UVector *)(const void *)(g_adain_sc + c0);
                    HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(g_adain_eff_bias + c0);
                    for (uint32_t t = start; t < end; t++) {
                        HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                        HVX_Vector vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vs0), vb0));
                        HVX_Vector vsin = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va0, vy)));
                        HVX_Vector vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsin, vsin));
                        *((HVX_UVector *)(void *)(j->out + (size_t)t * C + c0)) = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vs2, vi0), vy));
                    }
                }
            }
            for (uint32_t c = c0; c < C; c++) {
                float sc = g_adain_sc[c];
                float eb = g_adain_eff_bias[c];
                float a = j->alpha[c];
                float inv_a = j->inv_alpha ? j->inv_alpha[c] : ((siren_fabsf(a) < 1e-12f) ? 0.0f : (1.0f / a));
                for (uint32_t t = start; t < end; t++) {
                    float y = j->x[(size_t)t * C + c] * sc + eb;
                    if (siren_fabsf(a) >= 1e-12f) {
                        float s = siren_sinf(a * y);
                        y += (s * s) * inv_a;
                    }
                    j->out[(size_t)t * C + c] = y;
                }
            }
            return;
        }
    }

    for (uint32_t t = start; t < end; t++) {
        const float *xr = j->x + (size_t)t * C;
        float *orow = j->out + (size_t)t * C;
        uint32_t c = 0u;
        for (; c + 32u <= C; c += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + c);
            HVX_Vector vm = *(const HVX_UVector *)(const void *)(g_adain_mean + c);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                Q6_Vqf32_vadd_VsfVsf(vm, v_zero)));
            HVX_Vector vs = *(const HVX_UVector *)(const void *)(g_adain_sc + c);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(g_adain_bias + c);
            HVX_Vector vy = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vd, vs), vb));
            if (j->mode == 1) {
                HVX_Vector va = *(const HVX_UVector *)(const void *)(j->alpha + c);
                HVX_Vector vi = *(const HVX_UVector *)(const void *)(j->inv_alpha + c);
                HVX_Vector vsin = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vy)));
                HVX_Vector vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsin, vsin));
                vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vs2, vi), vy));
            } else if (j->mode == 2) {
                HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(vy, v_zero);
                HVX_Vector vneg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope));
                vy = Q6_V_vmux_QVV(q_pos, vy, vneg);
            }
            *((HVX_UVector *)(void *)(orow + c)) = vy;
        }
        for (; c < C; c++) {
            float y = (xr[c] - g_adain_mean[c]) * g_adain_sc[c] + g_adain_bias[c];
            if (j->mode == 1) {
                float a = j->alpha[c];
                if (siren_fabsf(a) >= 1e-12f) {
                    float s = siren_sinf(a * y);
                    y += (s * s) * j->inv_alpha[c];
                }
            } else if (j->mode == 2) {
                if (y < 0.0f) y *= j->slope;
            }
            orow[c] = y;
        }
    }
}

SIREN_NOINLINE static void siren_adain_worker_fallback(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_adain_job_t *j = (const siren_adain_job_t *)arg;
    uint32_t T = j->t_len;
    uint32_t C = j->channels;
    float inv_t = 1.0f / (float)T;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_slope = siren_hvx_vsplat_f32(j->slope);

    for (uint32_t blk = start; blk < end; blk++) {
        uint32_t c0 = blk * 32u;
        if (c0 + 32u <= C && j->mode != 1) {
            HVX_Vector v_sum = v_zero;
            for (uint32_t t = 0u; t < T; t++) {
                v_sum = Q6_Vqf32_vadd_Vqf32Vsf(
                    v_sum, *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0));
            }
            HVX_Vector v_mean = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(v_sum), siren_hvx_vsplat_f32(inv_t)));
            HVX_Vector v_var = v_zero;
            for (uint32_t t = 0u; t < T; t++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                    Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
                v_var = Q6_Vqf32_vadd_Vqf32Vqf32(v_var, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
            }
            float var_arr[32] __attribute__((aligned(128)));
            float sc_arr[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)var_arr) = Q6_Vsf_equals_Vqf32(v_var);
            for (uint32_t i = 0u; i < 32u; i++) {
                float g = j->gamma ? (1.0f + j->gamma[c0 + i]) : 1.0f;
                sc_arr[i] = g * siren_rsqrtf(var_arr[i] * inv_t + j->eps);
            }
            HVX_Vector v_sc = *(const HVX_Vector *)(const void *)sc_arr;
            HVX_Vector v_beta = j->beta ? *(const HVX_UVector *)(const void *)(j->beta + c0) : v_zero;
            for (uint32_t t = 0u; t < T; t++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                    Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
                HVX_Vector vy = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vd, v_sc), v_beta));
                if (j->mode == 2) {
                    HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(vy, v_zero);
                    HVX_Vector vneg = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vy, v_slope));
                    vy = Q6_V_vmux_QVV(q_pos, vy, vneg);
                }
                *((HVX_UVector *)(void *)(j->out + (size_t)t * C + c0)) = vy;
            }
        } else {
            uint32_t c_end = (c0 + 32u <= C) ? (c0 + 32u) : C;
            for (uint32_t c = c0; c < c_end; c++) {
                float sum = 0.0f;
                for (uint32_t t = 0u; t < T; t++) sum += j->x[(size_t)t * C + c];
                float mean = sum * inv_t;
                float var = 0.0f;
                for (uint32_t t = 0u; t < T; t++) {
                    float d = j->x[(size_t)t * C + c] - mean;
                    var += d * d;
                }
                float g = j->gamma ? (1.0f + j->gamma[c]) : 1.0f;
                float b = j->beta ? j->beta[c] : 0.0f;
                float sc = g * siren_rsqrtf(var * inv_t + j->eps);
                float a = (j->mode == 1) ? j->alpha[c] : 0.0f;
                float inv_a = (j->mode == 1 && siren_fabsf(a) >= 1e-12f) ? (1.0f / a) : 0.0f;
                for (uint32_t t = 0u; t < T; t++) {
                    float y = (j->x[(size_t)t * C + c] - mean) * sc + b;
                    if (j->mode == 1) {
                        if (inv_a != 0.0f) {
                            float s = siren_sinf(a * y);
                            y += (s * s) * inv_a;
                        }
                    } else if (j->mode == 2 && y < 0.0f) {
                        y *= j->slope;
                    }
                    j->out[(size_t)t * C + c] = y;
                }
            }
        }
    }
}

static void siren_adain_reduce_stats_pass1(uint32_t C, float inv_t) {
    uint32_t c = 0u;
    HVX_Vector v_inv = siren_hvx_vsplat_f32(inv_t);
    for (; c + 32u <= C; c += 32u) {
        HVX_Vector vs = Q6_V_vzero();
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
            vs = Q6_Vqf32_vadd_Vqf32Vsf(vs, *(const HVX_UVector *)(const void *)(g_adain_thr_sum[t] + c));
        }
        *((HVX_UVector *)(void *)(g_adain_mean + c)) = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vs), v_inv));
    }
    for (; c < C; c++) {
        float s = 0.0f;
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) s += g_adain_thr_sum[t][c];
        g_adain_mean[c] = s * inv_t;
    }
}

static void siren_adain_reduce_stats_pass2(uint32_t C, float inv_t) {
    uint32_t c = 0u;
    HVX_Vector v_inv = siren_hvx_vsplat_f32(inv_t);
    for (; c + 32u <= C; c += 32u) {
        HVX_Vector vv = Q6_V_vzero();
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
            vv = Q6_Vqf32_vadd_Vqf32Vsf(vv, *(const HVX_UVector *)(const void *)(g_adain_thr_var[t] + c));
        }
        *((HVX_UVector *)(void *)(g_adain_var + c)) = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vv), v_inv));
    }
    for (; c < C; c++) {
        float v = 0.0f;
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) v += g_adain_thr_var[t][c];
        g_adain_var[c] = v * inv_t;
    }
}

static inline float siren_adain_snake_eval_scalar(
    float xv, uint32_t c, int use_affine, const float *alpha, const float *inv_alpha) {
    float y = use_affine
        ? (xv * g_adain_sc[c] + g_adain_eff_bias[c])
        : ((xv - g_adain_mean[c]) * g_adain_sc[c] + g_adain_bias[c]);
    float a = alpha[c];
    if (siren_fabsf(a) >= 1e-12f) {
        float s = siren_sinf(a * y);
        y += (s * s) * inv_alpha[c];
    }
    return y;
}

/* Compute AdaIN stats/scale/bias into g_adain_* (and g_vec_inv_alpha when mode == 1).
 * Returns use_affine (1 if x*sc + eff_bias is safe from cancellation, else 0). */
static int siren_adain_prepare_params(
    const float *x,
    const float *gamma,
    const float *beta,
    const float *alpha,
    const float *stats,
    uint32_t     T,
    uint32_t     C,
    float        eps,
    int          mode) {
    float inv_t = 1.0f / (float)T;
    if (mode == 1) {
        siren_vec_fill_inv_alpha(alpha, C);
    }
    siren_adain_job_t j = {
        x, gamma, beta, alpha,
        (mode == 1 && C <= SIREN_VEC_MAX_ALPHA_CH) ? g_vec_inv_alpha : NULL,
        NULL, T, C, eps, 0.0f, mode, 0
    };
    int need_exact_var = 0;
    if (stats) {
        for (uint32_t c = 0u; c < C; c++) {
            float m = stats[c] * inv_t;
            float v = stats[C + c] * inv_t - m * m;
            g_adain_mean[c] = m;
            g_adain_var[c] = v;
            if (!(v >= 0.0f) || v < 1e-3f * m * m) {
                need_exact_var = 1;
            }
        }
        if (need_exact_var) {
            for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
                siren_memset_zero(g_adain_thr_sum[t], (size_t)C * sizeof(float));
            }
            siren_parallel_for(T, siren_adain_pass1_worker, &j);
            siren_adain_reduce_stats_pass1(C, inv_t);

            for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
                siren_memset_zero(g_adain_thr_var[t], (size_t)C * sizeof(float));
            }
            siren_parallel_for(T, siren_adain_pass2_worker, &j);
            siren_adain_reduce_stats_pass2(C, inv_t);
        }
    } else {
        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
            siren_memset_zero(g_adain_thr_sum[t], (size_t)C * sizeof(float));
        }
        siren_parallel_for(T, siren_adain_pass1_worker, &j);
        siren_adain_reduce_stats_pass1(C, inv_t);

        for (uint32_t t = 0u; t < SIREN_MAX_WORKERS; t++) {
            siren_memset_zero(g_adain_thr_var[t], (size_t)C * sizeof(float));
        }
        siren_parallel_for(T, siren_adain_pass2_worker, &j);
        siren_adain_reduce_stats_pass2(C, inv_t);
    }

    int use_affine = 1;
    for (uint32_t c = 0u; c < C; c++) {
        float g = gamma ? (1.0f + gamma[c]) : 1.0f;
        float b = beta ? beta[c] : 0.0f;
        float m = g_adain_mean[c];
        float v = g_adain_var[c];
        if (v < 0.0f) v = 0.0f;
        float ve = v + eps;
        float sc = g * siren_rsqrtf(ve);
        g_adain_sc[c] = sc;
        g_adain_bias[c] = b;
        g_adain_eff_bias[c] = b - m * sc;
        if (!(ve < 3.4e34f) || !(m * m <= 10000.0f * ve)) {
            use_affine = 0;
        }
    }
    return use_affine;
}

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       row_bytes;
    int            to_vtcm;
} siren_adain_udma_job_t;

SIREN_NOINLINE static void siren_adain_udma_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_adain_udma_job_t *j = (const siren_adain_udma_job_t *)arg;
    uint32_t off = start * j->row_bytes;
    uint32_t len = (end - start) * j->row_bytes;
    if (len == 0u) return;
    int32_t rc = j->to_vtcm
        ? siren_udma_copy_ddr_to_vtcm_coherent(tid, j->src + off, j->dst + off, len)
        : siren_udma_copy_vtcm_to_ddr_coherent(tid, j->src + off, j->dst + off, len);
    if (rc != 0) {
        siren_hvx_memcpy(j->dst + off, j->src + off, len);
    }
}

static int32_t siren_run_adain_mode(const SirenKernelIn *in, SirenKernelOut *out, int mode) {
    if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    if (mode == 1 && !in->d_va) return -2;

    uint32_t T = in->m;
    uint32_t C = in->n;
    uint32_t iters = in->iters ? in->iters : 1u;
    const float *stats = ((in->flags & SIREN_KFLAG_USE_PRECOMP_STATS) && in->f_va != 0u)
        ? (const float *)(uintptr_t)in->f_va : NULL;
    const float *alpha = (mode == 1) ? (const float *)(uintptr_t)in->d_va : NULL;

    siren_adain_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        in->b_va ? (const float *)(uintptr_t)in->b_va : NULL,
        in->c_va ? (const float *)(uintptr_t)in->c_va : NULL,
        alpha,
        (mode == 1 && C <= SIREN_VEC_MAX_ALPHA_CH) ? g_vec_inv_alpha : NULL,
        (float *)(uintptr_t)in->out_va,
        T,
        C,
        in->fparam0,
        in->fparam1,
        mode,
        0
    };
    out->out_t = T;

    uint64_t t0 = siren_qtimer_now();
    if (C <= SIREN_VEC_MAX_CH) {
        for (uint32_t it = 0u; it < iters; it++) {
            j.use_affine = siren_adain_prepare_params(
                j.x, j.gamma, j.beta, j.alpha, stats, T, C, j.eps, mode);

            uint64_t total_bytes = (uint64_t)T * (uint64_t)C * sizeof(float);
            uint32_t row_bytes = C * (uint32_t)sizeof(float);
            int can_stage = (mode == 1 &&
                             j.use_affine &&
                             (C & 63u) == 0u &&
                             total_bytes >= 262144u &&
                             !(in->flags & SIREN_KFLAG_FORCE_NO_UDMA) &&
                             siren_udma_is_ready() &&
                             ((row_bytes & 127u) == 0u) &&
                             ((((uintptr_t)j.x | (uintptr_t)j.out) & 127u) == 0u));
            if (can_stage) {
                uint32_t vtcm_sz = siren_vtcm_bytes();
                uint32_t scratch_avail = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
                if (scratch_avail > VTCM_SCRATCH_BYTES) scratch_avail = VTCM_SCRATCH_BYTES;
                uint32_t chunk_rows = scratch_avail / row_bytes;
                if (chunk_rows > 2048u) chunk_rows = 2048u;
                if (chunk_rows > T) chunk_rows = T;
                uint8_t *stage_buf = (chunk_rows > 0u)
                    ? siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, chunk_rows * row_bytes)
                    : NULL;
                if (stage_buf) {
                    const uint8_t *x_bytes = (const uint8_t *)j.x;
                    uint8_t *o_bytes = (uint8_t *)j.out;
                    siren_adain_job_t vj = j;
                    vj.x = (const float *)(const void *)stage_buf;
                    vj.out = (float *)(void *)stage_buf;
                    for (uint32_t r0 = 0u; r0 < T; r0 += chunk_rows) {
                        uint32_t cnt = T - r0;
                        if (cnt > chunk_rows) cnt = chunk_rows;
                        size_t off = (size_t)r0 * row_bytes;
                        siren_adain_udma_job_t uj_in = { x_bytes + off, stage_buf, row_bytes, 1 };
                        siren_parallel_for(cnt, siren_adain_udma_worker, &uj_in);
                        siren_parallel_for(cnt, siren_adain_apply_worker, &vj);
                        siren_adain_udma_job_t uj_out = { stage_buf, o_bytes + off, row_bytes, 0 };
                        siren_parallel_for(cnt, siren_adain_udma_worker, &uj_out);
                    }
                    out->used_udma = 1u;
                    continue;
                }
            }
            siren_parallel_for(T, siren_adain_apply_worker, &j);
        }
    } else {
        uint32_t n_blk = (C + 31u) >> 5;
        for (uint32_t it = 0u; it < iters; it++) {
            siren_parallel_for(n_blk, siren_adain_worker_fallback, &j);
        }
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

static int32_t siren_op_hvx_adain_1d(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_adain_mode(in, out, 0);
}

static int32_t siren_op_hvx_adain_snake_1d(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_adain_mode(in, out, 1);
}

static int32_t siren_op_hvx_adain_leaky_1d(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_adain_mode(in, out, 2);
}

/* ----------------------------------------------------------------------------
 * Snake1d on time-major [T, C]:
 *   out[t, c] = x + sin(alpha[c] * x)^2 / alpha[c]  (|alpha[c]| < 1e-12 -> unchanged)
 * Precomputes inv_alpha[C] once before parallel_for when C <= 4096.
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *x;
    const float *alpha;
    const float *inv_alpha;
    float       *out;
    uint32_t     t_len;
    uint32_t     channels;
} siren_snake_job_t;

SIREN_NOINLINE static void siren_snake_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    if (start >= end) return;
    const siren_snake_job_t *j = (const siren_snake_job_t *)arg;
    uint32_t C = j->channels;

    if (j->inv_alpha && C == 128u) {
        HVX_Vector va0 = *(const HVX_UVector *)(const void *)(j->alpha +  0u);
        HVX_Vector va1 = *(const HVX_UVector *)(const void *)(j->alpha + 32u);
        HVX_Vector va2 = *(const HVX_UVector *)(const void *)(j->alpha + 64u);
        HVX_Vector va3 = *(const HVX_UVector *)(const void *)(j->alpha + 96u);
        HVX_Vector vi0 = *(const HVX_UVector *)(const void *)(j->inv_alpha +  0u);
        HVX_Vector vi1 = *(const HVX_UVector *)(const void *)(j->inv_alpha + 32u);
        HVX_Vector vi2 = *(const HVX_UVector *)(const void *)(j->inv_alpha + 64u);
        HVX_Vector vi3 = *(const HVX_UVector *)(const void *)(j->inv_alpha + 96u);
        for (uint32_t t = start; t < end; t++) {
            const float *xr = j->x + (size_t)t * 128u;
            float *orow = j->out + (size_t)t * 128u;
            HVX_Vector vx, vs, vs2, vadd;

            vx = *(const HVX_UVector *)(const void *)(xr +  0u);
            vs = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va0, vx)));
            vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vs));
            vadd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs2, vi0));
            *((HVX_UVector *)(void *)(orow +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vadd));

            vx = *(const HVX_UVector *)(const void *)(xr + 32u);
            vs = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va1, vx)));
            vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vs));
            vadd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs2, vi1));
            *((HVX_UVector *)(void *)(orow + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vadd));

            vx = *(const HVX_UVector *)(const void *)(xr + 64u);
            vs = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va2, vx)));
            vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vs));
            vadd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs2, vi2));
            *((HVX_UVector *)(void *)(orow + 64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vadd));

            vx = *(const HVX_UVector *)(const void *)(xr + 96u);
            vs = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va3, vx)));
            vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vs));
            vadd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs2, vi3));
            *((HVX_UVector *)(void *)(orow + 96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vadd));
        }
        return;
    }

    for (uint32_t t = start; t < end; t++) {
        const float *xr = j->x + (size_t)t * C;
        float *orow = j->out + (size_t)t * C;
        uint32_t c = 0u;
        if (j->inv_alpha) {
            for (; c + 32u <= C; c += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + c);
                HVX_Vector va = *(const HVX_UVector *)(const void *)(j->alpha + c);
                HVX_Vector vi = *(const HVX_UVector *)(const void *)(j->inv_alpha + c);
                HVX_Vector vs = siren_hvx_sinf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vx)));
                HVX_Vector vs2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vs));
                HVX_Vector vadd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs2, vi));
                *((HVX_UVector *)(void *)(orow + c)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vadd));
            }
        }
        for (; c < C; c++) {
            float x = xr[c];
            float a = j->alpha[c];
            if (siren_fabsf(a) < 1e-12f) {
                orow[c] = x;
            } else {
                float s = siren_sinf(a * x);
                float inv = j->inv_alpha ? j->inv_alpha[c] : (1.0f / a);
                orow[c] = x + (s * s) * inv;
            }
        }
    }
}

static int32_t siren_op_hvx_snake_1d(const SirenKernelIn *in, SirenKernelOut *out) {
    if (!in->a_va || !in->b_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    uint32_t C = in->n;
    const float *alpha = (const float *)(uintptr_t)in->b_va;
    const float *inv_alpha = NULL;
    if (C <= SIREN_VEC_MAX_ALPHA_CH) {
        siren_vec_fill_inv_alpha(alpha, C);
        inv_alpha = g_vec_inv_alpha;
    }
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_snake_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        alpha,
        inv_alpha,
        (float *)(uintptr_t)in->out_va,
        in->m,
        C
    };
    out->out_t = in->m;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(in->m, siren_snake_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * Elementwise ops: LEAKY_RELU, GELU_TANH, SIN on length N = m * (n ? n : 1)
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *x;
    float       *out;
    uint32_t     total;
    float        param;
    uint32_t     op;
} siren_ew_job_t;

SIREN_NOINLINE static void siren_ew_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_ew_job_t *j = (const siren_ew_job_t *)arg;
    uint32_t i_start = start * 32u;
    uint32_t i_end = end * 32u;
    if (i_end > j->total) i_end = j->total;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one = siren_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_half = siren_hvx_vsplat_f32(0.5f);
    const HVX_Vector v_slope = siren_hvx_vsplat_f32(j->param);
    const HVX_Vector v_gk = siren_hvx_vsplat_f32(SIREN_GELU_TWO_SQRT_2_OVER_PI);
    const HVX_Vector v_gc = siren_hvx_vsplat_f32(SIREN_GELU_COEFF);
    const HVX_Vector v_lo = siren_hvx_vsplat_f32(-10.0f);
    const HVX_Vector v_hi = siren_hvx_vsplat_f32(10.0f);

    uint32_t i = i_start;
    if (j->op == SIREN_OP_HVX_LEAKY_RELU) {
        for (; i + 32u <= i_end; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + i);
            HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(vx, v_zero);
            HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_slope));
            *((HVX_UVector *)(void *)(j->out + i)) = Q6_V_vmux_QVV(q_pos, vx, vn);
        }
        for (; i < i_end; i++) {
            float v = j->x[i];
            j->out[i] = (v > 0.0f) ? v : (v * j->param);
        }
    } else if (j->op == SIREN_OP_HVX_GELU_TANH) {
        for (; i + 32u <= i_end; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + i);
            HVX_Vector vc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(vx, v_lo), v_hi);
            HVX_Vector v2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vc, vc));
            HVX_Vector v3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, vc));
            HVX_Vector va = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v3, v_gc), vc));
            HVX_Vector v2z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, v_gk));
            /* 0.5 * x * (1 + tanh(z)) = 0.5 * x * (1 + tanh(2z/2)) */
            HVX_Vector vt = siren_hvx_tanhf_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2z, v_half)));
            HVX_Vector v1pt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, vt));
            HVX_Vector vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_half)), v1pt));
            *((HVX_UVector *)(void *)(j->out + i)) = vy;
        }
        for (; i < i_end; i++) {
            float x = j->x[i];
            float xc = (x < -10.0f) ? -10.0f : ((x > 10.0f) ? 10.0f : x);
            float z = (0.5f * SIREN_GELU_TWO_SQRT_2_OVER_PI) * (xc + SIREN_GELU_COEFF * xc * xc * xc);
            j->out[i] = 0.5f * x * (1.0f + siren_tanhf(z));
        }
    } else if (j->op == SIREN_OP_HVX_SIN) {
        for (; i + 32u <= i_end; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + i);
            *((HVX_UVector *)(void *)(j->out + i)) = siren_hvx_sinf_sf(vx);
        }
        for (; i < i_end; i++) {
            j->out[i] = siren_sinf(j->x[i]);
        }
    }
}

static int32_t siren_run_ew(const SirenKernelIn *in, SirenKernelOut *out, uint32_t op, float param) {
    if (!in->a_va || !in->out_va || in->m == 0u) return -2;
    uint32_t n_col = in->n ? in->n : 1u;
    uint64_t total64 = (uint64_t)in->m * (uint64_t)n_col;
    if (total64 == 0u || total64 > 0x7fffffffu) return -2;
    uint32_t total = (uint32_t)total64;
    uint32_t n_vecs = (total + 31u) >> 5;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_ew_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        (float *)(uintptr_t)in->out_va,
        total,
        param,
        op
    };
    out->out_t = in->m;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(n_vecs, siren_ew_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

static int32_t siren_op_hvx_leaky_relu(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_ew(in, out, SIREN_OP_HVX_LEAKY_RELU, in->fparam0);
}

static int32_t siren_op_hvx_gelu_tanh(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_ew(in, out, SIREN_OP_HVX_GELU_TANH, 0.0f);
}

static int32_t siren_op_hvx_sin(const SirenKernelIn *in, SirenKernelOut *out) {
    return siren_run_ew(in, out, SIREN_OP_HVX_SIN, 0.0f);
}

/* ----------------------------------------------------------------------------
 * ReflectPad1d on time-major [T, C]:
 *   pad_left = in->pad, pad_right = in->dilation -> out [T + pad_left + pad_right, C]
 * ---------------------------------------------------------------------------- */
static inline uint32_t siren_reflect_index(int32_t idx, uint32_t len) {
    if (len <= 1u) return 0u;
    int32_t period = 2 * ((int32_t)len - 1);
    int32_t m = idx % period;
    if (m < 0) m += period;
    if (m >= (int32_t)len) m = period - m;
    return (uint32_t)m;
}

typedef struct {
    const float *x;
    float       *out;
    uint32_t     t_in;
    uint32_t     channels;
    uint32_t     pad_left;
} siren_rpad_job_t;

SIREN_NOINLINE static void siren_rpad_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_rpad_job_t *j = (const siren_rpad_job_t *)arg;
    size_t row_bytes = (size_t)j->channels * sizeof(float);
    for (uint32_t to = start; to < end; to++) {
        uint32_t src_t = siren_reflect_index((int32_t)to - (int32_t)j->pad_left, j->t_in);
        siren_hvx_memcpy(j->out + (size_t)to * j->channels,
                         j->x + (size_t)src_t * j->channels,
                         row_bytes);
    }
}

static int32_t siren_op_hvx_reflect_pad_1d(const SirenKernelIn *in, SirenKernelOut *out) {
    if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    uint64_t t_out64 = (uint64_t)in->m + (uint64_t)in->pad + (uint64_t)in->dilation;
    if (t_out64 > 0x7fffffffu) return -2;
    uint32_t t_out = (uint32_t)t_out64;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_rpad_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        (float *)(uintptr_t)in->out_va,
        in->m,
        in->n,
        in->pad
    };
    out->out_t = t_out;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(t_out, siren_rpad_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * Interleave2x on time-major [T, C] -> [2*T, C]:
 *   out[2*t] = out[2*t+1] = x[t]
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *x;
    float       *out;
    uint32_t     channels;
} siren_il2x_job_t;

SIREN_NOINLINE static void siren_il2x_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_il2x_job_t *j = (const siren_il2x_job_t *)arg;
    size_t row_bytes = (size_t)j->channels * sizeof(float);
    for (uint32_t t = start; t < end; t++) {
        const float *src = j->x + (size_t)t * j->channels;
        float *d0 = j->out + (size_t)(2u * t) * j->channels;
        float *d1 = d0 + j->channels;
        siren_hvx_memcpy(d0, src, row_bytes);
        siren_hvx_memcpy(d1, src, row_bytes);
    }
}

static int32_t siren_op_hvx_interleave_2x(const SirenKernelIn *in, SirenKernelOut *out) {
    if (!in->a_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    if (in->m > 0x3fffffffu) return -2;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_il2x_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        (float *)(uintptr_t)in->out_va,
        in->n
    };
    out->out_t = in->m * 2u;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(in->m, siren_il2x_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * Depthwise ConvTranspose1d k=3, s=2, p=1, op=1 on time-major [T, C]:
 *   w [C, 3] at b_va, optional bias [C] at d_va -> out [2*T, C]
 *   out[2*t,   c] = bias[c] + x[t, c] * w[c, 1]
 *   out[2*t+1, c] = bias[c] + x[t, c] * w[c, 2] + (t+1 < T ? x[t+1, c] * w[c, 0] : 0)
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *x;
    const float *w;
    const float *bias;
    float       *out;
    uint32_t     t_in;
    uint32_t     channels;
} siren_dw_ct1d_job_t;

SIREN_NOINLINE static void siren_dw_ct1d_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_dw_ct1d_job_t *j = (const siren_dw_ct1d_job_t *)arg;
    uint32_t T = j->t_in;
    uint32_t C = j->channels;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t blk = start; blk < end; blk++) {
        uint32_t c0 = blk * 32u;
        if (c0 + 32u <= C) {
            float w0_a[32] __attribute__((aligned(128)));
            float w1_a[32] __attribute__((aligned(128)));
            float w2_a[32] __attribute__((aligned(128)));
            for (uint32_t i = 0u; i < 32u; i++) {
                w0_a[i] = j->w[(size_t)(c0 + i) * 3u + 0u];
                w1_a[i] = j->w[(size_t)(c0 + i) * 3u + 1u];
                w2_a[i] = j->w[(size_t)(c0 + i) * 3u + 2u];
            }
            HVX_Vector vw0 = *(const HVX_Vector *)(const void *)w0_a;
            HVX_Vector vw1 = *(const HVX_Vector *)(const void *)w1_a;
            HVX_Vector vw2 = *(const HVX_Vector *)(const void *)w2_a;
            HVX_Vector vb  = j->bias ? *(const HVX_UVector *)(const void *)(j->bias + c0) : v_zero;

            for (uint32_t t = 0u; t < T; t++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->x + (size_t)t * C + c0);
                HVX_Vector v_even = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vw1), vb));
                HVX_Vector v_odd = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx, vw2), vb);
                if (t + 1u < T) {
                    HVX_Vector vxn = *(const HVX_UVector *)(const void *)(j->x + (size_t)(t + 1u) * C + c0);
                    v_odd = Q6_Vqf32_vadd_Vqf32Vqf32(v_odd, Q6_Vqf32_vmpy_VsfVsf(vxn, vw0));
                }
                *((HVX_UVector *)(void *)(j->out + (size_t)(2u * t) * C + c0)) = v_even;
                *((HVX_UVector *)(void *)(j->out + (size_t)(2u * t + 1u) * C + c0)) = Q6_Vsf_equals_Vqf32(v_odd);
            }
        } else {
            for (uint32_t c = c0; c < C; c++) {
                float w0 = j->w[(size_t)c * 3u + 0u];
                float w1 = j->w[(size_t)c * 3u + 1u];
                float w2 = j->w[(size_t)c * 3u + 2u];
                float b  = j->bias ? j->bias[c] : 0.0f;
                for (uint32_t t = 0u; t < T; t++) {
                    float xv = j->x[(size_t)t * C + c];
                    j->out[(size_t)(2u * t) * C + c] = b + xv * w1;
                    float odd = b + xv * w2;
                    if (t + 1u < T) odd += j->x[(size_t)(t + 1u) * C + c] * w0;
                    j->out[(size_t)(2u * t + 1u) * C + c] = odd;
                }
            }
        }
    }
}

static int32_t siren_op_hvx_dw_convt1d_k3(const SirenKernelIn *in, SirenKernelOut *out) {
    if (!in->a_va || !in->b_va || !in->out_va || in->m == 0u || in->n == 0u) return -2;
    if (in->m > 0x3fffffffu || in->n > 0x3fffffffu) return -2;
    uint32_t iters = in->iters ? in->iters : 1u;
    uint32_t n_blk = (in->n + 31u) >> 5;
    siren_dw_ct1d_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        (const float *)(uintptr_t)in->b_va,
        in->d_va ? (const float *)(uintptr_t)in->d_va : NULL,
        (float *)(uintptr_t)in->out_va,
        in->m,
        in->n
    };
    out->out_t = in->m * 2u;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(n_blk, siren_dw_ct1d_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * AddScale on length N = m * (n ? n : 1), safe in-place:
 *   out[i] = a[i] * fparam0 + (b_va ? b[i] * fparam1 : 0.0f)
 * ---------------------------------------------------------------------------- */
typedef struct {
    const float *a;
    const float *b;
    float       *out;
    uint32_t     total;
    float        scale_a;
    float        scale_b;
} siren_add_scale_job_t;

SIREN_NOINLINE static void siren_add_scale_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_add_scale_job_t *j = (const siren_add_scale_job_t *)arg;
    uint32_t i_start = start * 32u;
    uint32_t i_end = end * 32u;
    if (i_end > j->total) i_end = j->total;
    HVX_Vector v_sa = siren_hvx_vsplat_f32(j->scale_a);
    HVX_Vector v_sb = siren_hvx_vsplat_f32(j->scale_b);
    uint32_t i = i_start;
    if (j->b) {
        for (; i + 32u <= i_end; i += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(const void *)(j->a + i);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(j->b + i);
            HVX_Vector vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(va, v_sa),
                Q6_Vqf32_vmpy_VsfVsf(vb, v_sb)));
            *((HVX_UVector *)(void *)(j->out + i)) = vy;
        }
        for (; i < i_end; i++) {
            j->out[i] = j->a[i] * j->scale_a + j->b[i] * j->scale_b;
        }
    } else {
        for (; i + 32u <= i_end; i += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(const void *)(j->a + i);
            *((HVX_UVector *)(void *)(j->out + i)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(va, v_sa));
        }
        for (; i < i_end; i++) {
            j->out[i] = j->a[i] * j->scale_a;
        }
    }
}

static int32_t siren_op_hvx_add_scale(const SirenKernelIn *in, SirenKernelOut *out) {
    if (!in->a_va || !in->out_va || in->m == 0u) return -2;
    uint32_t n_col = in->n ? in->n : 1u;
    uint64_t total64 = (uint64_t)in->m * (uint64_t)n_col;
    if (total64 == 0u || total64 > 0x7fffffffu) return -2;
    uint32_t total = (uint32_t)total64;
    uint32_t n_vecs = (total + 31u) >> 5;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_add_scale_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        in->b_va ? (const float *)(uintptr_t)in->b_va : NULL,
        (float *)(uintptr_t)in->out_va,
        total,
        in->fparam0,
        in->fparam1
    };
    out->out_t = in->m;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(n_vecs, siren_add_scale_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

/* ----------------------------------------------------------------------------
 * ConcatCh on time-major [T, c0 + c1 + c2 + c3]:
 *   m=T, n=c0, k=c1, kernel=c2, stride=c3 (c0>0, c1>0; c2/c3 optional).
 *   SIREN_KFLAG_BROADCAST_B broadcasts b_va [1, c1] to every t in [0, T).
 * ---------------------------------------------------------------------------- */
static inline void siren_hvx_copy_f32(float *dst, const float *src, uint32_t n) {
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        *((HVX_UVector *)(void *)(dst + i)) = *(const HVX_UVector *)(const void *)(src + i);
    }
    for (; i < n; i++) dst[i] = src[i];
}

typedef struct {
    const float *s0;
    const float *s1;
    const float *s2;
    const float *s3;
    float       *dst;
    uint32_t     c0;
    uint32_t     c1;
    uint32_t     c2;
    uint32_t     c3;
    int          broadcast_b;
} siren_concat_ch_job_t;

SIREN_NOINLINE static void siren_concat_ch_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_concat_ch_job_t *j = (const siren_concat_ch_job_t *)arg;
    uint32_t c_tot = j->c0 + j->c1 + j->c2 + j->c3;
    for (uint32_t t = start; t < end; t++) {
        float *d = j->dst + (size_t)t * c_tot;
        siren_hvx_copy_f32(d, j->s0 + (size_t)t * j->c0, j->c0);
        d += j->c0;
        const float *p1 = j->broadcast_b ? j->s1 : (j->s1 + (size_t)t * j->c1);
        siren_hvx_copy_f32(d, p1, j->c1);
        d += j->c1;
        if (j->c2 > 0u) {
            siren_hvx_copy_f32(d, j->s2 + (size_t)t * j->c2, j->c2);
            d += j->c2;
        }
        if (j->c3 > 0u) {
            siren_hvx_copy_f32(d, j->s3 + (size_t)t * j->c3, j->c3);
        }
    }
}

static int32_t siren_op_hvx_concat_ch(const SirenKernelIn *in, SirenKernelOut *out) {
    uint32_t T = in->m;
    uint32_t c0 = in->n;
    uint32_t c1 = in->k;
    uint32_t c2 = in->kernel;
    uint32_t c3 = in->stride;
    if (T == 0u || c0 == 0u || c1 == 0u) return -2;
    uint64_t c_tot64 = (uint64_t)c0 + (uint64_t)c1 + (uint64_t)c2 + (uint64_t)c3;
    if (c_tot64 > 0x3fffffffu) return -2;
    if (!in->a_va || !in->b_va || !in->out_va) return -2;
    if (c2 > 0u && !in->c_va) return -2;
    if (c3 > 0u && !in->d_va) return -2;
    uint32_t iters = in->iters ? in->iters : 1u;
    siren_concat_ch_job_t j = {
        (const float *)(uintptr_t)in->a_va,
        (const float *)(uintptr_t)in->b_va,
        c2 > 0u ? (const float *)(uintptr_t)in->c_va : NULL,
        c3 > 0u ? (const float *)(uintptr_t)in->d_va : NULL,
        (float *)(uintptr_t)in->out_va,
        c0, c1, c2, c3,
        (in->flags & SIREN_KFLAG_BROADCAST_B) != 0u
    };
    out->out_t = T;
    uint64_t t0 = siren_qtimer_now();
    for (uint32_t it = 0u; it < iters; it++) {
        siren_parallel_for(T, siren_concat_ch_worker, &j);
    }
    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    return 0;
}

#endif /* SIREN_DSP_VEC_OPS_INC */
