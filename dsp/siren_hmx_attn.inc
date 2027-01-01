/* SPDX-License-Identifier: MIT
 * Bidirectional FlashAttention: 4-thread HVX VTCM-staged FP32 attention.
 *
 * Input / output layout: [t_valid, n_heads * head_dim] FP32.
 * For head_dim <= 256 and (head_dim % 32) == 0, each worker thread stages one
 * head's contiguous K_h[T, hd] and V_h[T, hd] into its own 128B-aligned slice
 * of VTCM_SCRATCH once per head, then computes 4-query tiled Q*K^T, HVX softmax,
 * and register-resident qf32 P*V with zero HMX serialization.
 * Non-multiple-of-32 head_dim or huge T exceeding per-thread VTCM cleanly
 * falls back to the multi-threaded DDR online-softmax worker.
 */
#ifndef SIREN_DSP_HMX_ATTN_INC
#define SIREN_DSP_HMX_ATTN_INC

#define SIREN_ATTN_MAX_HD 256u
#define SIREN_ATTN_QBLK   4u

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    uint32_t     t_valid;
    uint32_t     n_heads;
    uint32_t     head_dim;
    float        scale;
    float       *out;
    uint32_t     t_pad;      /* t_valid rounded up to 32 */
    uint32_t     vtcm_slice; /* 128B-aligned per-thread VTCM bytes (0 => DDR fallback) */
} siren_bidir_attn_job_t;

SIREN_NOINLINE static void siren_bidir_attn_fallback_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_bidir_attn_job_t *j = (const siren_bidir_attn_job_t *)arg;
    uint32_t T = j->t_valid;
    uint32_t D = j->n_heads * j->head_dim;
    uint32_t hd = j->head_dim;
    float scale = j->scale;
    float acc[SIREN_ATTN_MAX_HD];
    if (hd > SIREN_ATTN_MAX_HD) return;

    for (uint32_t h = start; h < end; h++) {
        uint32_t hoff = h * hd;
        for (uint32_t qi = 0u; qi < T; qi++) {
            const float *qr = j->q + (size_t)qi * D + hoff;
            float *orow = j->out + (size_t)qi * D + hoff;
            float m = -1e30f;
            float l = 0.0f;
            for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0f;

            for (uint32_t kj = 0u; kj < T; kj++) {
                const float *kr = j->k + (size_t)kj * D + hoff;
                const float *vr = j->v + (size_t)kj * D + hoff;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qr[d] * kr[d];
                float s = dot * scale;
                float m_new = (s > m) ? s : m;
                float alpha = (l == 0.0f) ? 0.0f : siren_expf(m - m_new);
                float beta  = siren_expf(s - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0u; d < hd; d++) {
                    acc[d] = acc[d] * alpha + beta * vr[d];
                }
                m = m_new;
            }
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < hd; d++) orow[d] = acc[d] * inv_l;
        }
    }
}

static inline HVX_Vector siren_attn_hsum_qf32_v(HVX_Vector v_acc) {
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 64));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 32));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 16));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 8));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 4));
    return v_acc;
}

/* Vectorized in-place softmax over a 128B-aligned score row scores[0..T]. */
static inline void siren_attn_hvx_softmax_row(float *srow, uint32_t T) {
    float m = -1e30f;
    uint32_t kj = 0u;
    if (T >= 32u) {
        HVX_Vector v_max = *(const HVX_Vector *)(const void *)srow;
        kj = 32u;
        for (; kj + 32u <= T; kj += 32u) {
            v_max = Q6_Vsf_vmax_VsfVsf(
                v_max, *(const HVX_Vector *)(const void *)(srow + kj));
        }
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, Q6_V_vror_VR(v_max, 64));
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, Q6_V_vror_VR(v_max, 32));
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, Q6_V_vror_VR(v_max, 16));
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, Q6_V_vror_VR(v_max, 8));
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, Q6_V_vror_VR(v_max, 4));
        float tmp[32] __attribute__((aligned(128)));
        *(HVX_Vector *)(void *)tmp = v_max;
        m = tmp[0];
    }
    for (; kj < T; kj++) {
        if (srow[kj] > m) m = srow[kj];
    }

    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg_m = siren_hvx_vsplat_f32(-m);
    HVX_Vector v_lacc = v_zero;
    kj = 0u;
    for (; kj + 32u <= T; kj += 32u) {
        HVX_Vector vs = *(const HVX_Vector *)(const void *)(srow + kj);
        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vs, v_neg_m));
        vd = Q6_Vsf_vmin_VsfVsf(vd, v_zero);
        HVX_Vector vp = siren_hvx_expf_le0_sf(vd);
        *(HVX_Vector *)(void *)(srow + kj) = vp;
        v_lacc = Q6_Vqf32_vadd_Vqf32Vsf(v_lacc, vp);
    }
    float l = (kj > 0u) ? siren_hvx_hsum_qf32(v_lacc) : 0.0f;
    for (; kj < T; kj++) {
        float pv = siren_expf(srow[kj] - m);
        srow[kj] = pv;
        l += pv;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const HVX_Vector v_inv_l = siren_hvx_vsplat_f32(inv_l);
    kj = 0u;
    for (; kj + 32u <= T; kj += 32u) {
        HVX_Vector vp = *(const HVX_Vector *)(const void *)(srow + kj);
        *(HVX_Vector *)(void *)(srow + kj) =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vp, v_inv_l));
    }
    for (; kj < T; kj++) {
        srow[kj] *= inv_l;
    }
}

/* Fast path for head_dim == 64 (2 HVX vectors/row, 4 queries in registers). */
SIREN_NOINLINE static void siren_attn_hvx_head_hd64(
    const siren_bidir_attn_job_t *j,
    uint32_t hoff,
    const HVX_Vector *kv,
    const HVX_Vector *vv,
    float *scores) {
    const uint32_t T = j->t_valid;
    const uint32_t D = j->n_heads * 64u;
    const uint32_t t_pad = j->t_pad;
    const HVX_Vector v_scale = siren_hvx_vsplat_f32(j->scale);

    float *s0 = scores + 0u * (size_t)t_pad;
    float *s1 = scores + 1u * (size_t)t_pad;
    float *s2 = scores + 2u * (size_t)t_pad;
    float *s3 = scores + 3u * (size_t)t_pad;

    for (uint32_t qi = 0u; qi < T; qi += SIREN_ATTN_QBLK) {
        uint32_t q_blk = T - qi;
        if (q_blk > SIREN_ATTN_QBLK) q_blk = SIREN_ATTN_QBLK;

        if (q_blk == SIREN_ATTN_QBLK) {
            const float *qr0 = j->q + (size_t)(qi + 0u) * D + hoff;
            const float *qr1 = j->q + (size_t)(qi + 1u) * D + hoff;
            const float *qr2 = j->q + (size_t)(qi + 2u) * D + hoff;
            const float *qr3 = j->q + (size_t)(qi + 3u) * D + hoff;

            HVX_Vector q0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr0 +  0u), v_scale));
            HVX_Vector q0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr0 + 32u), v_scale));
            HVX_Vector q1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr1 +  0u), v_scale));
            HVX_Vector q1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr1 + 32u), v_scale));
            HVX_Vector q2_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr2 +  0u), v_scale));
            HVX_Vector q2_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr2 + 32u), v_scale));
            HVX_Vector q3_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr3 +  0u), v_scale));
            HVX_Vector q3_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                *(const HVX_UVector *)(const void *)(qr3 + 32u), v_scale));

            /* Q * K^T: pack 32 keys per vector with zero stack spills. */
            uint32_t kb = 0u;
            for (; kb + 32u <= T; kb += 32u) {
                HVX_Vector vs0 = Q6_V_vzero();
                HVX_Vector vs1 = Q6_V_vzero();
                HVX_Vector vs2 = Q6_V_vzero();
                HVX_Vector vs3 = Q6_V_vzero();
                const HVX_Vector *kp = kv + (size_t)kb * 2u;
                for (uint32_t kt = 0u; kt < 32u; kt++) {
                    HVX_Vector k0 = kp[0];
                    HVX_Vector k1 = kp[1];
                    kp += 2;
                    HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q0_0, k0),
                        Q6_Vqf32_vmpy_VsfVsf(q0_1, k1));
                    HVX_Vector d1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q1_0, k0),
                        Q6_Vqf32_vmpy_VsfVsf(q1_1, k1));
                    HVX_Vector d2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q2_0, k0),
                        Q6_Vqf32_vmpy_VsfVsf(q2_1, k1));
                    HVX_Vector d3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q3_0, k0),
                        Q6_Vqf32_vmpy_VsfVsf(q3_1, k1));
                    vs0 = Q6_V_valign_VVR(siren_attn_hsum_qf32_v(d0), vs0, 4);
                    vs1 = Q6_V_valign_VVR(siren_attn_hsum_qf32_v(d1), vs1, 4);
                    vs2 = Q6_V_valign_VVR(siren_attn_hsum_qf32_v(d2), vs2, 4);
                    vs3 = Q6_V_valign_VVR(siren_attn_hsum_qf32_v(d3), vs3, 4);
                }
                *(HVX_Vector *)(void *)(s0 + kb) = Q6_Vsf_equals_Vqf32(vs0);
                *(HVX_Vector *)(void *)(s1 + kb) = Q6_Vsf_equals_Vqf32(vs1);
                *(HVX_Vector *)(void *)(s2 + kb) = Q6_Vsf_equals_Vqf32(vs2);
                *(HVX_Vector *)(void *)(s3 + kb) = Q6_Vsf_equals_Vqf32(vs3);
            }
            for (uint32_t kj = kb; kj < T; kj++) {
                HVX_Vector k0 = kv[(size_t)kj * 2u + 0u];
                HVX_Vector k1 = kv[(size_t)kj * 2u + 1u];
                HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q0_0, k0),
                    Q6_Vqf32_vmpy_VsfVsf(q0_1, k1));
                HVX_Vector d1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q1_0, k0),
                    Q6_Vqf32_vmpy_VsfVsf(q1_1, k1));
                HVX_Vector d2 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q2_0, k0),
                    Q6_Vqf32_vmpy_VsfVsf(q2_1, k1));
                HVX_Vector d3 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q3_0, k0),
                    Q6_Vqf32_vmpy_VsfVsf(q3_1, k1));
                s0[kj] = siren_hvx_hsum_qf32(d0);
                s1[kj] = siren_hvx_hsum_qf32(d1);
                s2[kj] = siren_hvx_hsum_qf32(d2);
                s3[kj] = siren_hvx_hsum_qf32(d3);
            }

            siren_attn_hvx_softmax_row(s0, T);
            siren_attn_hvx_softmax_row(s1, T);
            siren_attn_hvx_softmax_row(s2, T);
            siren_attn_hvx_softmax_row(s3, T);

            /* P * V: keep all 4 queries' 64-dim accumulators in qf32 registers. */
            HVX_Vector o0_0 = Q6_V_vzero(), o0_1 = Q6_V_vzero();
            HVX_Vector o1_0 = Q6_V_vzero(), o1_1 = Q6_V_vzero();
            HVX_Vector o2_0 = Q6_V_vzero(), o2_1 = Q6_V_vzero();
            HVX_Vector o3_0 = Q6_V_vzero(), o3_1 = Q6_V_vzero();
            const HVX_Vector *vp_row = vv;
            for (uint32_t kj = 0u; kj < T; kj++) {
                HVX_Vector v0 = vp_row[0];
                HVX_Vector v1 = vp_row[1];
                vp_row += 2;
                HVX_Vector p0 = siren_hvx_vsplat_f32(s0[kj]);
                HVX_Vector p1 = siren_hvx_vsplat_f32(s1[kj]);
                HVX_Vector p2 = siren_hvx_vsplat_f32(s2[kj]);
                HVX_Vector p3 = siren_hvx_vsplat_f32(s3[kj]);
                o0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_0, Q6_Vqf32_vmpy_VsfVsf(p0, v0));
                o0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_1, Q6_Vqf32_vmpy_VsfVsf(p0, v1));
                o1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_0, Q6_Vqf32_vmpy_VsfVsf(p1, v0));
                o1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_1, Q6_Vqf32_vmpy_VsfVsf(p1, v1));
                o2_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_0, Q6_Vqf32_vmpy_VsfVsf(p2, v0));
                o2_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o2_1, Q6_Vqf32_vmpy_VsfVsf(p2, v1));
                o3_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_0, Q6_Vqf32_vmpy_VsfVsf(p3, v0));
                o3_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o3_1, Q6_Vqf32_vmpy_VsfVsf(p3, v1));
            }
            float *or0 = j->out + (size_t)(qi + 0u) * D + hoff;
            float *or1 = j->out + (size_t)(qi + 1u) * D + hoff;
            float *or2 = j->out + (size_t)(qi + 2u) * D + hoff;
            float *or3 = j->out + (size_t)(qi + 3u) * D + hoff;
            *(HVX_UVector *)(void *)(or0 +  0u) = Q6_Vsf_equals_Vqf32(o0_0);
            *(HVX_UVector *)(void *)(or0 + 32u) = Q6_Vsf_equals_Vqf32(o0_1);
            *(HVX_UVector *)(void *)(or1 +  0u) = Q6_Vsf_equals_Vqf32(o1_0);
            *(HVX_UVector *)(void *)(or1 + 32u) = Q6_Vsf_equals_Vqf32(o1_1);
            *(HVX_UVector *)(void *)(or2 +  0u) = Q6_Vsf_equals_Vqf32(o2_0);
            *(HVX_UVector *)(void *)(or2 + 32u) = Q6_Vsf_equals_Vqf32(o2_1);
            *(HVX_UVector *)(void *)(or3 +  0u) = Q6_Vsf_equals_Vqf32(o3_0);
            *(HVX_UVector *)(void *)(or3 + 32u) = Q6_Vsf_equals_Vqf32(o3_1);
        } else {
            HVX_Vector qb0[SIREN_ATTN_QBLK], qb1[SIREN_ATTN_QBLK];
            for (uint32_t b = 0u; b < q_blk; b++) {
                const float *qr = j->q + (size_t)(qi + b) * D + hoff;
                qb0[b] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    *(const HVX_UVector *)(const void *)(qr +  0u), v_scale));
                qb1[b] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    *(const HVX_UVector *)(const void *)(qr + 32u), v_scale));
            }
            for (uint32_t kj = 0u; kj < T; kj++) {
                HVX_Vector k0 = kv[(size_t)kj * 2u + 0u];
                HVX_Vector k1 = kv[(size_t)kj * 2u + 1u];
                for (uint32_t b = 0u; b < q_blk; b++) {
                    HVX_Vector db = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(qb0[b], k0),
                        Q6_Vqf32_vmpy_VsfVsf(qb1[b], k1));
                    (scores + (size_t)b * t_pad)[kj] = siren_hvx_hsum_qf32(db);
                }
            }
            for (uint32_t b = 0u; b < q_blk; b++) {
                siren_attn_hvx_softmax_row(scores + (size_t)b * t_pad, T);
            }
            HVX_Vector ob0[SIREN_ATTN_QBLK], ob1[SIREN_ATTN_QBLK];
            for (uint32_t b = 0u; b < q_blk; b++) {
                ob0[b] = Q6_V_vzero();
                ob1[b] = Q6_V_vzero();
            }
            for (uint32_t kj = 0u; kj < T; kj++) {
                HVX_Vector v0 = vv[(size_t)kj * 2u + 0u];
                HVX_Vector v1 = vv[(size_t)kj * 2u + 1u];
                for (uint32_t b = 0u; b < q_blk; b++) {
                    HVX_Vector pb = siren_hvx_vsplat_f32((scores + (size_t)b * t_pad)[kj]);
                    ob0[b] = Q6_Vqf32_vadd_Vqf32Vqf32(ob0[b], Q6_Vqf32_vmpy_VsfVsf(pb, v0));
                    ob1[b] = Q6_Vqf32_vadd_Vqf32Vqf32(ob1[b], Q6_Vqf32_vmpy_VsfVsf(pb, v1));
                }
            }
            for (uint32_t b = 0u; b < q_blk; b++) {
                float *orow = j->out + (size_t)(qi + b) * D + hoff;
                *(HVX_UVector *)(void *)(orow +  0u) = Q6_Vsf_equals_Vqf32(ob0[b]);
                *(HVX_UVector *)(void *)(orow + 32u) = Q6_Vsf_equals_Vqf32(ob1[b]);
            }
        }
    }
}

/* Generic path for head_dim = 32, 96, 128, 160, 192, 224, 256. */
SIREN_NOINLINE static void siren_attn_hvx_head_generic(
    const siren_bidir_attn_job_t *j,
    uint32_t hoff,
    const HVX_Vector *kv,
    const HVX_Vector *vv,
    float *scores) {
    const uint32_t T = j->t_valid;
    const uint32_t hd = j->head_dim;
    const uint32_t n_vecs = hd >> 5;
    const uint32_t D = j->n_heads * hd;
    const uint32_t t_pad = j->t_pad;
    const float scale = j->scale;

    for (uint32_t qi = 0u; qi < T; qi += SIREN_ATTN_QBLK) {
        uint32_t q_blk = T - qi;
        if (q_blk > SIREN_ATTN_QBLK) q_blk = SIREN_ATTN_QBLK;

        /* Q * K^T: load K_h[kj] once across up to 4 queries. */
        for (uint32_t kj = 0u; kj < T; kj++) {
            const HVX_Vector *krow = kv + (size_t)kj * n_vecs;
            HVX_Vector d_acc[SIREN_ATTN_QBLK];
            for (uint32_t b = 0u; b < q_blk; b++) d_acc[b] = Q6_V_vzero();
            for (uint32_t dv = 0u; dv < n_vecs; dv++) {
                HVX_Vector k_v = krow[dv];
                uint32_t dc = dv * 32u;
                for (uint32_t b = 0u; b < q_blk; b++) {
                    const float *qr = j->q + (size_t)(qi + b) * D + hoff + dc;
                    HVX_Vector q_v = *(const HVX_UVector *)(const void *)qr;
                    d_acc[b] = Q6_Vqf32_vadd_Vqf32Vqf32(
                        d_acc[b], Q6_Vqf32_vmpy_VsfVsf(q_v, k_v));
                }
            }
            for (uint32_t b = 0u; b < q_blk; b++) {
                (scores + (size_t)b * t_pad)[kj] = siren_hvx_hsum_qf32(d_acc[b]) * scale;
            }
        }

        for (uint32_t b = 0u; b < q_blk; b++) {
            siren_attn_hvx_softmax_row(scores + (size_t)b * t_pad, T);
        }

        /* P * V: process 2 HVX vectors (64 dims) at a time with qf32 register accumulators. */
        uint32_t dv = 0u;
        for (; dv + 1u < n_vecs; dv += 2u) {
            uint32_t dc = dv * 32u;
            HVX_Vector o0[SIREN_ATTN_QBLK], o1[SIREN_ATTN_QBLK];
            for (uint32_t b = 0u; b < q_blk; b++) {
                o0[b] = Q6_V_vzero();
                o1[b] = Q6_V_vzero();
            }
            for (uint32_t kj = 0u; kj < T; kj++) {
                const HVX_Vector *vrow = vv + (size_t)kj * n_vecs + dv;
                HVX_Vector v0 = vrow[0];
                HVX_Vector v1 = vrow[1];
                for (uint32_t b = 0u; b < q_blk; b++) {
                    HVX_Vector pb = siren_hvx_vsplat_f32((scores + (size_t)b * t_pad)[kj]);
                    o0[b] = Q6_Vqf32_vadd_Vqf32Vqf32(o0[b], Q6_Vqf32_vmpy_VsfVsf(pb, v0));
                    o1[b] = Q6_Vqf32_vadd_Vqf32Vqf32(o1[b], Q6_Vqf32_vmpy_VsfVsf(pb, v1));
                }
            }
            for (uint32_t b = 0u; b < q_blk; b++) {
                float *orow = j->out + (size_t)(qi + b) * D + hoff + dc;
                *(HVX_UVector *)(void *)(orow +  0u) = Q6_Vsf_equals_Vqf32(o0[b]);
                *(HVX_UVector *)(void *)(orow + 32u) = Q6_Vsf_equals_Vqf32(o1[b]);
            }
        }
        if (dv < n_vecs) {
            uint32_t dc = dv * 32u;
            HVX_Vector o0[SIREN_ATTN_QBLK];
            for (uint32_t b = 0u; b < q_blk; b++) o0[b] = Q6_V_vzero();
            for (uint32_t kj = 0u; kj < T; kj++) {
                HVX_Vector v0 = vv[(size_t)kj * n_vecs + dv];
                for (uint32_t b = 0u; b < q_blk; b++) {
                    HVX_Vector pb = siren_hvx_vsplat_f32((scores + (size_t)b * t_pad)[kj]);
                    o0[b] = Q6_Vqf32_vadd_Vqf32Vqf32(o0[b], Q6_Vqf32_vmpy_VsfVsf(pb, v0));
                }
            }
            for (uint32_t b = 0u; b < q_blk; b++) {
                float *orow = j->out + (size_t)(qi + b) * D + hoff + dc;
                *(HVX_UVector *)(void *)orow = Q6_Vsf_equals_Vqf32(o0[b]);
            }
        }
    }
}

SIREN_NOINLINE static void siren_bidir_attn_hvx_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    const siren_bidir_attn_job_t *j = (const siren_bidir_attn_job_t *)arg;
    if (tid >= SIREN_MAX_WORKERS || j->vtcm_slice == 0u) {
        siren_bidir_attn_fallback_worker(tid, n_threads, start, end, arg);
        return;
    }

    uint32_t slice_off = VTCM_SCRATCH_OFF + tid * j->vtcm_slice;
    uint8_t *base = siren_vtcm_ptr_checked(slice_off, j->vtcm_slice);
    if (!base) {
        siren_bidir_attn_fallback_worker(tid, n_threads, start, end, arg);
        return;
    }

    uint32_t T = j->t_valid;
    uint32_t hd = j->head_dim;
    uint32_t n_vecs = hd >> 5;
    uint32_t D = j->n_heads * hd;

    uint64_t kv_bytes64   = (uint64_t)T * (uint64_t)hd * sizeof(float);
    uint64_t kv_aligned64 = (kv_bytes64 + 127ull) & ~127ull;
    uint64_t score_bytes64 = (uint64_t)SIREN_ATTN_QBLK * (uint64_t)j->t_pad * sizeof(float);
    if (kv_aligned64 * 2ull + score_bytes64 > (uint64_t)j->vtcm_slice) {
        siren_bidir_attn_fallback_worker(tid, n_threads, start, end, arg);
        return;
    }

    HVX_Vector *kv = (HVX_Vector *)(void *)base;
    HVX_Vector *vv = (HVX_Vector *)(void *)(base + kv_aligned64);
    float *scores  = (float *)(void *)(base + kv_aligned64 * 2ull);

    for (uint32_t h = start; h < end; h++) {
        uint32_t hoff = h * hd;

        /* Stage K_h[T, hd] and V_h[T, hd] from DDR into VTCM ONCE per head. */
        for (uint32_t t = 0u; t < T; t++) {
            const float *kr = j->k + (size_t)t * D + hoff;
            const float *vr = j->v + (size_t)t * D + hoff;
            HVX_Vector *kd = kv + (size_t)t * n_vecs;
            HVX_Vector *vd = vv + (size_t)t * n_vecs;
            for (uint32_t dv = 0u; dv < n_vecs; dv++) {
                uint32_t dc = dv * 32u;
                kd[dv] = *(const HVX_UVector *)(const void *)(kr + dc);
                vd[dv] = *(const HVX_UVector *)(const void *)(vr + dc);
            }
        }

        if (hd == 64u) {
            siren_attn_hvx_head_hd64(j, hoff, kv, vv, scores);
        } else {
            siren_attn_hvx_head_generic(j, hoff, kv, vv, scores);
        }
    }
}

static void siren_bidir_attn_f32(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out,
    int allow_hmx) {
    (void)allow_hmx;
    if (t_valid == 0u || n_heads == 0u || head_dim == 0u) return;

    siren_bidir_attn_job_t job;
    job.q          = q;
    job.k          = k;
    job.v          = v;
    job.t_valid    = t_valid;
    job.n_heads    = n_heads;
    job.head_dim   = head_dim;
    job.scale      = 1.0f / siren_sqrtf((float)head_dim);
    job.out        = out;
    job.t_pad      = 0u;
    job.vtcm_slice = 0u;

    if (head_dim <= SIREN_ATTN_MAX_HD && (head_dim & 31u) == 0u && t_valid <= 0xffffffe0u) {
        uint32_t t_pad = (t_valid + 31u) & ~31u;
        uint32_t vtcm_sz = siren_vtcm_bytes();
        uint32_t scratch_avail = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
        if (scratch_avail > VTCM_SCRATCH_BYTES) scratch_avail = VTCM_SCRATCH_BYTES;
        uint32_t per_thr = (scratch_avail / SIREN_MAX_WORKERS) & ~127u;

        uint64_t kv_bytes64    = (uint64_t)t_valid * (uint64_t)head_dim * sizeof(float);
        uint64_t kv_aligned64  = (kv_bytes64 + 127ull) & ~127ull;
        uint64_t score_bytes64 = (uint64_t)SIREN_ATTN_QBLK * (uint64_t)t_pad * sizeof(float);
        uint64_t need64        = kv_aligned64 * 2ull + score_bytes64;

        if (per_thr > 0u && need64 <= (uint64_t)per_thr &&
            siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, per_thr * SIREN_MAX_WORKERS) != NULL) {
            job.t_pad      = t_pad;
            job.vtcm_slice = per_thr;
            siren_parallel_for(n_heads, siren_bidir_attn_hvx_worker, &job);
            return;
        }
    }

    siren_parallel_for(n_heads, siren_bidir_attn_fallback_worker, &job);
}

#endif /* SIREN_DSP_HMX_ATTN_INC */
