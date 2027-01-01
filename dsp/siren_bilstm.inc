/* SPDX-License-Identifier: MIT
 * 4-thread (2 threads/direction) native v75 bidirectional LSTM kernel for
 * Hexagon v75 and host-sim:
 *   - SIREN_OP_HVX_BILSTM
 *
 * Precomputes input-to-hidden projections (x @ W_ih^T + bias) via HMX GEMM
 * (or HVX reference when SIREN_KFLAG_FORCE_HVX is set), stages both recurrent
 * weight matrices [H, 4*H] FP16 into 128B-aligned VTCM_SCRATCH when they fit,
 * checks w_hh for non-finite FP16 values and pre-shuffles each 64-halfword
 * vector via Q6_Vh_vshuff_Vh for 1-instruction Q6_Wqf32_vmpy_VhfVhf unpack,
 * then executes forward and backward directions concurrently on 4 HVX threads
 * (tid 0,2 = fwd, tid 1,3 = bwd) with per-direction sense-reversing barriers.
 * Falls back cleanly to the 2-thread reference path under SIREN_KFLAG_NO_C3.
 */
#ifndef SIREN_DSP_BILSTM_INC
#define SIREN_DSP_BILSTM_INC

#define SIREN_BILSTM_MAX_H 2048u

static float g_bilstm_h[2][SIREN_BILSTM_MAX_H]          __attribute__((aligned(128)));
static float g_bilstm_c[2][SIREN_BILSTM_MAX_H]          __attribute__((aligned(128)));
static float g_bilstm_gates[2][4u * SIREN_BILSTM_MAX_H] __attribute__((aligned(128)));

typedef struct {
    volatile uint32_t count;
    volatile uint32_t sense;
    uint32_t          pad[14];
} __attribute__((aligned(64))) siren_bilstm_bar_t;

static siren_bilstm_bar_t g_bilstm_bar[2];

static inline void siren_bilstm_spin_pause(void) {
#ifdef __hexagon__
    siren_pause_spin();
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline int siren_bilstm_q_any_set(HVX_VectorPred q) {
    HVX_Vector v = Q6_V_vmux_QVV(q, Q6_V_vsplat_R(-1), Q6_V_vzero());
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)(void *)tmp = v;
    return tmp[0] != 0u;
}

static inline void siren_bilstm_bar_reset(uint32_t dir) {
    g_bilstm_bar[dir].count = 0u;
    g_bilstm_bar[dir].sense = 0u;
}

static inline void siren_bilstm_bar_wait(siren_bilstm_bar_t *b, uint32_t *local_sense) {
    uint32_t my_sense = *local_sense ^ 1u;
    *local_sense = my_sense;
    siren_thread_handoff_sync();
    uint32_t prev = __atomic_fetch_add(&b->count, 1u, __ATOMIC_ACQ_REL);
    if (prev == 1u) {
        __atomic_store_n(&b->count, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&b->sense, my_sense, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&b->sense, __ATOMIC_ACQUIRE) != my_sense) {
            siren_bilstm_spin_pause();
        }
    }
    siren_thread_handoff_sync();
}

typedef struct {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       total_bytes;
    int            use_udma;
} siren_bilstm_copy_job_t;

SIREN_NOINLINE static void siren_bilstm_copy_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const siren_bilstm_copy_job_t *j = (const siren_bilstm_copy_job_t *)arg;
    uint32_t off = start * 4096u;
    if (off >= j->total_bytes) return;
    uint32_t len = (end - start) * 4096u;
    if (off + len > j->total_bytes) len = j->total_bytes - off;
    if (len == 0u) return;
    if (j->use_udma && siren_udma_copy_ddr_to_vtcm(tid, j->src + off, j->dst + off, len) == 0) {
        return;
    }
    siren_memcpy_u8(j->dst + off, j->src + off, len);
}

typedef struct {
    HVX_Vector       *w_fwd;
    HVX_Vector       *w_bwd;
    uint32_t          n_vecs_per_dir;
    volatile uint32_t nonfinite;
} siren_bilstm_preshuf_job_t;

SIREN_NOINLINE static void siren_bilstm_preshuf_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    siren_bilstm_preshuf_job_t *j = (siren_bilstm_preshuf_job_t *)arg;
    const HVX_Vector v_exp_mask = Q6_Vh_vsplat_R(0x7c00);
    HVX_VectorPred q_bad = Q6_Q_vsetq_R(0);
    const uint32_t n_dir = j->n_vecs_per_dir;

    for (uint32_t idx = start; idx < end; idx++) {
        HVX_Vector *vp = (idx < n_dir) ? (j->w_fwd + idx) : (j->w_bwd + (idx - n_dir));
        HVX_Vector v = *vp;
        q_bad = Q6_Q_vcmp_eqor_QVhVh(q_bad, Q6_V_vand_VV(v, v_exp_mask), v_exp_mask);
        *vp = Q6_Vh_vshuff_Vh(v);
    }
    if (siren_bilstm_q_any_set(q_bad)) {
        __atomic_store_n(&j->nonfinite, 1u, __ATOMIC_RELEASE);
    }
}

typedef struct {
    const float    *gates_ih_fwd;
    const float    *gates_ih_bwd;
    const uint16_t *w_hh_fwd;
    const float    *sw_hh_fwd;
    const uint16_t *w_hh_bwd;
    const float    *sw_hh_bwd;
    float          *out;
    uint32_t        t_len;
    uint32_t        hidden;
} siren_bilstm_job_t;

/* Native Hexagon v75 recurrent matvec using pre-shuffled 128B-aligned VTCM w_hh.
 * Preconditions: (H4 & 63u) == 0u, (g_start & 63u) == 0u, (g_end & 63u) == 0u,
 * and w_hh_v is 128B-aligned and pre-shuffled with Q6_Vh_vshuff_Vh. */
static inline void siren_bilstm_matvec_v75(
    const HVX_Vector *w_hh_v,
    const float      *h_state,
    const float      *sw_hh,
    const float      *g_ih,
    float            *gates,
    uint32_t          H,
    uint32_t          H4,
    uint32_t          g_start,
    uint32_t          g_end) {
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);
    const uint32_t   row_vecs = H4 >> 6;
    uint32_t g0 = g_start;

    /* 256-float chunks (8 HVX accumulators) to avoid register spills */
    for (; g0 + 256u <= g_end; g0 += 256u) {
        HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
        HVX_Vector a4 = v_zero, a5 = v_zero, a6 = v_zero, a7 = v_zero;
        const HVX_Vector *wr = w_hh_v + (g0 >> 6);
        for (uint32_t k = 0u; k < H; k++) {
            HVX_Vector vh_q = Q6_Vqf32_vadd_VsfVsf(siren_hvx_vsplat_f32(h_state[k]), v_zero);
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(wr[0], v_one_hf);
            HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(wr[1], v_one_hf);
            HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(wr[2], v_one_hf);
            HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(wr[3], v_one_hf);
            wr += row_vecs;
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p0), vh_q));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p0), vh_q));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p1), vh_q));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p1), vh_q));
            a4 = Q6_Vqf32_vadd_Vqf32Vqf32(a4, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p2), vh_q));
            a5 = Q6_Vqf32_vadd_Vqf32Vqf32(a5, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p2), vh_q));
            a6 = Q6_Vqf32_vadd_Vqf32Vqf32(a6, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p3), vh_q));
            a7 = Q6_Vqf32_vadd_Vqf32Vqf32(a7, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p3), vh_q));
        }
        const float *sp = sw_hh + g0;
        const float *ip = g_ih + g0;
        float *gp = gates + g0;
        *((HVX_Vector *)(void *)(gp +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0), *(const HVX_UVector *)(const void *)(sp +   0u)),
            *(const HVX_UVector *)(const void *)(ip +   0u)));
        *((HVX_Vector *)(void *)(gp +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1), *(const HVX_UVector *)(const void *)(sp +  32u)),
            *(const HVX_UVector *)(const void *)(ip +  32u)));
        *((HVX_Vector *)(void *)(gp +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a2), *(const HVX_UVector *)(const void *)(sp +  64u)),
            *(const HVX_UVector *)(const void *)(ip +  64u)));
        *((HVX_Vector *)(void *)(gp +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a3), *(const HVX_UVector *)(const void *)(sp +  96u)),
            *(const HVX_UVector *)(const void *)(ip +  96u)));
        *((HVX_Vector *)(void *)(gp + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a4), *(const HVX_UVector *)(const void *)(sp + 128u)),
            *(const HVX_UVector *)(const void *)(ip + 128u)));
        *((HVX_Vector *)(void *)(gp + 160u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a5), *(const HVX_UVector *)(const void *)(sp + 160u)),
            *(const HVX_UVector *)(const void *)(ip + 160u)));
        *((HVX_Vector *)(void *)(gp + 192u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a6), *(const HVX_UVector *)(const void *)(sp + 192u)),
            *(const HVX_UVector *)(const void *)(ip + 192u)));
        *((HVX_Vector *)(void *)(gp + 224u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a7), *(const HVX_UVector *)(const void *)(sp + 224u)),
            *(const HVX_UVector *)(const void *)(ip + 224u)));
    }
    for (; g0 + 64u <= g_end; g0 += 64u) {
        HVX_Vector a0 = v_zero, a1 = v_zero;
        const HVX_Vector *wr = w_hh_v + (g0 >> 6);
        for (uint32_t k = 0u; k < H; k++) {
            HVX_Vector vh_q = Q6_Vqf32_vadd_VsfVsf(siren_hvx_vsplat_f32(h_state[k]), v_zero);
            HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(wr[0], v_one_hf);
            wr += row_vecs;
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p0), vh_q));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p0), vh_q));
        }
        const float *sp = sw_hh + g0;
        const float *ip = g_ih + g0;
        float *gp = gates + g0;
        *((HVX_Vector *)(void *)(gp +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0), *(const HVX_UVector *)(const void *)(sp +  0u)),
            *(const HVX_UVector *)(const void *)(ip +  0u)));
        *((HVX_Vector *)(void *)(gp + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1), *(const HVX_UVector *)(const void *)(sp + 32u)),
            *(const HVX_UVector *)(const void *)(ip + 32u)));
    }
}

static inline void siren_bilstm_gate_update(
    const float *gates,
    float       *c_state,
    float       *h_state,
    float       *o_row,
    uint32_t     H,
    uint32_t     h_start,
    uint32_t     h_end) {
    uint32_t idx = h_start;
    for (; idx + 32u <= h_end; idx += 32u) {
        HVX_Vector vi = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + idx));
        HVX_Vector vf = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + H + idx));
        HVX_Vector vg = siren_hvx_tanhf_sf(*(const HVX_UVector *)(const void *)(gates + 2u * H + idx));
        HVX_Vector vo = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + 3u * H + idx));
        HVX_Vector vc = *(const HVX_UVector *)(const void *)(c_state + idx);
        HVX_Vector vc_new = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(vf, vc),
            Q6_Vqf32_vmpy_VsfVsf(vi, vg)));
        HVX_Vector vh_new = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(vo, siren_hvx_tanhf_sf(vc_new)));
        *((HVX_UVector *)(void *)(c_state + idx)) = vc_new;
        *((HVX_UVector *)(void *)(h_state + idx)) = vh_new;
        *((HVX_UVector *)(void *)(o_row + idx)) = vh_new;
    }
    for (; idx < h_end; idx++) {
        float gi = siren_sigmoidf(gates[idx]);
        float gf = siren_sigmoidf(gates[H + idx]);
        float gg = siren_tanhf(gates[2u * H + idx]);
        float go = siren_sigmoidf(gates[3u * H + idx]);
        float c_new = gf * c_state[idx] + gi * gg;
        float h_new = go * siren_tanhf(c_new);
        c_state[idx] = c_new;
        h_state[idx] = h_new;
        o_row[idx] = h_new;
    }
}

/* 4-thread native v75 worker: tid 0,2 = forward, tid 1,3 = backward.
 * Requires g_ctx.n_threads == 4u, H >= 64u, (H & 31u) == 0u, (H4 & 63u) == 0u,
 * and pre-shuffled 128B-aligned VTCM w_hh. */
SIREN_NOINLINE static void siren_bilstm_4t_v75_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads; (void)start; (void)end;
    const siren_bilstm_job_t *j = (const siren_bilstm_job_t *)arg;
    const uint32_t dir        = tid & 1u;
    const uint32_t half       = tid >> 1u;
    const uint32_t T          = j->t_len;
    const uint32_t H          = j->hidden;
    const uint32_t H4         = 4u * H;
    const uint32_t out_stride = 2u * H;
    const uint32_t out_off    = dir * H;

    const uint32_t half_h4 = (H4 / 2u) & ~63u;
    const uint32_t g_start = (half == 0u) ? 0u : half_h4;
    const uint32_t g_end   = (half == 0u) ? half_h4 : H4;

    const uint32_t h_half  = (H / 2u) & ~31u;
    const uint32_t h_start = (half == 0u) ? 0u : h_half;
    const uint32_t h_end   = (half == 0u) ? h_half : H;

    const float      *gates_ih = (dir == 0u) ? j->gates_ih_fwd : j->gates_ih_bwd;
    const HVX_Vector *w_hh_v   = (const HVX_Vector *)(const void *)((dir == 0u) ? j->w_hh_fwd : j->w_hh_bwd);
    const float      *sw_hh    = (dir == 0u) ? j->sw_hh_fwd    : j->sw_hh_bwd;
    float            *h_state  = g_bilstm_h[dir];
    float            *c_state  = g_bilstm_c[dir];
    float            *gates    = g_bilstm_gates[dir];
    siren_bilstm_bar_t *bar    = &g_bilstm_bar[dir];
    uint32_t local_sense = 0u;

    siren_memset_zero(h_state + h_start, (size_t)(h_end - h_start) * sizeof(float));
    siren_memset_zero(c_state + h_start, (size_t)(h_end - h_start) * sizeof(float));

    for (uint32_t step = 0u; step < T; step++) {
        uint32_t t = (dir == 0u) ? step : (T - 1u - step);
        const float *g_ih = gates_ih + (size_t)t * H4;

        if (step == 0u) {
            siren_memcpy_u8(gates + g_start, g_ih + g_start, (size_t)(g_end - g_start) * sizeof(float));
        } else {
            siren_bilstm_matvec_v75(w_hh_v, h_state, sw_hh, g_ih, gates, H, H4, g_start, g_end);
        }
        /* Barrier #1: all 4 gate segments [0..4H) visible before gate update. */
        siren_bilstm_bar_wait(bar, &local_sense);

        float *o_row = j->out + (size_t)t * out_stride + out_off;
        siren_bilstm_gate_update(gates, c_state, h_state, o_row, H, h_start, h_end);

        if (step + 1u < T) {
            /* Barrier #2: updated h_state[0..H) visible before next step's matvec. */
            siren_bilstm_bar_wait(bar, &local_sense);
        }
    }
}

/* 2-thread native v75 fallback when w_hh is pre-shuffled but n_threads < 4 or H < 64. */
SIREN_NOINLINE static void siren_bilstm_2t_v75_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_bilstm_job_t *j = (const siren_bilstm_job_t *)arg;
    const uint32_t T          = j->t_len;
    const uint32_t H          = j->hidden;
    const uint32_t H4         = 4u * H;
    const uint32_t out_stride = 2u * H;

    for (uint32_t dir = start; dir < end; dir++) {
        const float      *gates_ih = (dir == 0u) ? j->gates_ih_fwd : j->gates_ih_bwd;
        const HVX_Vector *w_hh_v   = (const HVX_Vector *)(const void *)((dir == 0u) ? j->w_hh_fwd : j->w_hh_bwd);
        const float      *sw_hh    = (dir == 0u) ? j->sw_hh_fwd    : j->sw_hh_bwd;
        float            *h_state  = g_bilstm_h[dir];
        float            *c_state  = g_bilstm_c[dir];
        float            *gates    = g_bilstm_gates[dir];
        const uint32_t    out_off  = dir * H;

        siren_memset_zero(h_state, (size_t)H * sizeof(float));
        siren_memset_zero(c_state, (size_t)H * sizeof(float));

        for (uint32_t step = 0u; step < T; step++) {
            uint32_t t = (dir == 0u) ? step : (T - 1u - step);
            const float *g_ih = gates_ih + (size_t)t * H4;

            if (step == 0u) {
                siren_memcpy_u8(gates, g_ih, (size_t)H4 * sizeof(float));
            } else {
                siren_bilstm_matvec_v75(w_hh_v, h_state, sw_hh, g_ih, gates, H, H4, 0u, H4);
            }
            float *o_row = j->out + (size_t)t * out_stride + out_off;
            siren_bilstm_gate_update(gates, c_state, h_state, o_row, H, 0u, H);
        }
    }
}

SIREN_NOINLINE static void siren_bilstm_dir_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const siren_bilstm_job_t *j = (const siren_bilstm_job_t *)arg;
    const uint32_t T = j->t_len;
    const uint32_t H = j->hidden;
    const uint32_t H4 = 4u * H;
    const uint32_t out_stride = 2u * H;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t dir = start; dir < end; dir++) {
        const float    *gates_ih = (dir == 0u) ? j->gates_ih_fwd : j->gates_ih_bwd;
        const uint16_t *w_hh     = (dir == 0u) ? j->w_hh_fwd     : j->w_hh_bwd;
        const float    *sw_hh    = (dir == 0u) ? j->sw_hh_fwd    : j->sw_hh_bwd;
        float          *h_state  = g_bilstm_h[dir];
        float          *c_state  = g_bilstm_c[dir];
        float          *gates    = g_bilstm_gates[dir];
        const uint32_t out_off   = dir * H;

        siren_memset_zero(h_state, (size_t)H * sizeof(float));
        siren_memset_zero(c_state, (size_t)H * sizeof(float));

        for (uint32_t step = 0u; step < T; step++) {
            uint32_t t = (dir == 0u) ? step : (T - 1u - step);
            const float *g_ih = gates_ih + (size_t)t * H4;

            if (step == 0u) {
                siren_memcpy_u8(gates, g_ih, (size_t)H4 * sizeof(float));
            } else {
                uint32_t g0 = 0u;
                /* 256-float chunks (8 HVX accumulators) to avoid register spills */
                for (; g0 + 256u <= H4; g0 += 256u) {
                    HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;
                    HVX_Vector a4 = v_zero, a5 = v_zero, a6 = v_zero, a7 = v_zero;
                    for (uint32_t k = 0u; k < H; k++) {
                        float hk = h_state[k];
                        HVX_Vector vh = siren_hvx_vsplat_f32(hk);
                        const uint16_t *wr = w_hh + (size_t)k * H4 + g0;
                        HVX_VectorPair p0 = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)(wr +   0u));
                        HVX_VectorPair p1 = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)(wr +  64u));
                        HVX_VectorPair p2 = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)(wr + 128u));
                        HVX_VectorPair p3 = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)(wr + 192u));
                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), vh));
                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), vh));
                        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), vh));
                        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), vh));
                        a4 = Q6_Vqf32_vadd_Vqf32Vqf32(a4, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p2), vh));
                        a5 = Q6_Vqf32_vadd_Vqf32Vqf32(a5, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p2), vh));
                        a6 = Q6_Vqf32_vadd_Vqf32Vqf32(a6, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p3), vh));
                        a7 = Q6_Vqf32_vadd_Vqf32Vqf32(a7, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p3), vh));
                    }
                    const float *sp = sw_hh + g0;
                    const float *ip = g_ih + g0;
                    float *gp = gates + g0;
                    *((HVX_UVector *)(void *)(gp +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0), *(const HVX_UVector *)(const void *)(sp +   0u)),
                        *(const HVX_UVector *)(const void *)(ip +   0u)));
                    *((HVX_UVector *)(void *)(gp +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1), *(const HVX_UVector *)(const void *)(sp +  32u)),
                        *(const HVX_UVector *)(const void *)(ip +  32u)));
                    *((HVX_UVector *)(void *)(gp +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a2), *(const HVX_UVector *)(const void *)(sp +  64u)),
                        *(const HVX_UVector *)(const void *)(ip +  64u)));
                    *((HVX_UVector *)(void *)(gp +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a3), *(const HVX_UVector *)(const void *)(sp +  96u)),
                        *(const HVX_UVector *)(const void *)(ip +  96u)));
                    *((HVX_UVector *)(void *)(gp + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a4), *(const HVX_UVector *)(const void *)(sp + 128u)),
                        *(const HVX_UVector *)(const void *)(ip + 128u)));
                    *((HVX_UVector *)(void *)(gp + 160u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a5), *(const HVX_UVector *)(const void *)(sp + 160u)),
                        *(const HVX_UVector *)(const void *)(ip + 160u)));
                    *((HVX_UVector *)(void *)(gp + 192u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a6), *(const HVX_UVector *)(const void *)(sp + 192u)),
                        *(const HVX_UVector *)(const void *)(ip + 192u)));
                    *((HVX_UVector *)(void *)(gp + 224u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a7), *(const HVX_UVector *)(const void *)(sp + 224u)),
                        *(const HVX_UVector *)(const void *)(ip + 224u)));
                }
                for (; g0 + 64u <= H4; g0 += 64u) {
                    HVX_Vector a0 = v_zero, a1 = v_zero;
                    for (uint32_t k = 0u; k < H; k++) {
                        HVX_Vector vh = siren_hvx_vsplat_f32(h_state[k]);
                        const uint16_t *wr = w_hh + (size_t)k * H4 + g0;
                        HVX_VectorPair p0 = siren_hvx_f16_to_f32_pair(*(const HVX_UVector *)(const void *)wr);
                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), vh));
                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), vh));
                    }
                    const float *sp = sw_hh + g0;
                    const float *ip = g_ih + g0;
                    float *gp = gates + g0;
                    *((HVX_UVector *)(void *)(gp +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0), *(const HVX_UVector *)(const void *)(sp +  0u)),
                        *(const HVX_UVector *)(const void *)(ip +  0u)));
                    *((HVX_UVector *)(void *)(gp + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1), *(const HVX_UVector *)(const void *)(sp + 32u)),
                        *(const HVX_UVector *)(const void *)(ip + 32u)));
                }
                if (g0 < H4) {
                    const float *lut = siren_f16_lut();
                    for (uint32_t g = g0; g < H4; g++) {
                        float acc = 0.0f;
                        for (uint32_t k = 0u; k < H; k++) {
                            float wv = lut
                                ? lut[w_hh[(size_t)k * H4 + g]]
                                : siren_f16_to_f32_ieee(w_hh[(size_t)k * H4 + g]);
                            acc += h_state[k] * wv;
                        }
                        gates[g] = acc * sw_hh[g] + g_ih[g];
                    }
                }
            }

            float *o_row = j->out + (size_t)t * out_stride + out_off;
            uint32_t idx = 0u;
            for (; idx + 32u <= H; idx += 32u) {
                HVX_Vector vi = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + idx));
                HVX_Vector vf = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + H + idx));
                HVX_Vector vg = siren_hvx_tanhf_sf(*(const HVX_UVector *)(const void *)(gates + 2u * H + idx));
                HVX_Vector vo = siren_hvx_sigmoid_sf(*(const HVX_UVector *)(const void *)(gates + 3u * H + idx));
                HVX_Vector vc = *(const HVX_UVector *)(const void *)(c_state + idx);
                HVX_Vector vc_new = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vf, vc),
                    Q6_Vqf32_vmpy_VsfVsf(vi, vg)));
                HVX_Vector vh_new = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vo, siren_hvx_tanhf_sf(vc_new)));
                *((HVX_UVector *)(void *)(c_state + idx)) = vc_new;
                *((HVX_UVector *)(void *)(h_state + idx)) = vh_new;
                *((HVX_UVector *)(void *)(o_row + idx)) = vh_new;
            }
            for (; idx < H; idx++) {
                float gi = siren_sigmoidf(gates[idx]);
                float gf = siren_sigmoidf(gates[H + idx]);
                float gg = siren_tanhf(gates[2u * H + idx]);
                float go = siren_sigmoidf(gates[3u * H + idx]);
                float c_new = gf * c_state[idx] + gi * gg;
                float h_new = go * siren_tanhf(c_new);
                c_state[idx] = c_new;
                h_state[idx] = h_new;
                o_row[idx] = h_new;
            }
        }
    }
}

static int32_t siren_bilstm_check_whh_finite(
    const uint16_t *w_fwd, const uint16_t *w_bwd, uint32_t H, uint32_t H4) {
    uint64_t total_elms = (uint64_t)H * (uint64_t)H4;
    const HVX_Vector v_exp_mask = Q6_Vh_vsplat_R(0x7c00);
    const uint16_t *dirs[2] = { w_fwd, w_bwd };
    for (int d = 0; d < 2; d++) {
        const uint16_t *p = dirs[d];
        uint64_t i = 0u;
        HVX_VectorPred q_bad = Q6_Q_vsetq_R(0);
        for (; i + 64u <= total_elms; i += 64u) {
            HVX_Vector v = *(const HVX_UVector *)(const void *)(p + i);
            q_bad = Q6_Q_vcmp_eqor_QVhVh(q_bad, Q6_V_vand_VV(v, v_exp_mask), v_exp_mask);
        }
        if (siren_bilstm_q_any_set(q_bad)) {
            return SIREN_ERR_NONFINITE;
        }
        for (; i < total_elms; i++) {
            if ((p[i] & 0x7c00u) == 0x7c00u) {
                return SIREN_ERR_NONFINITE;
            }
        }
    }
    return 0;
}

static int32_t siren_op_hvx_bilstm(const SirenKernelIn *in, SirenKernelOut *out) {
    uint32_t T = in->m;
    uint32_t H = in->n;
    uint32_t D = in->k;
    if (T == 0u || H == 0u || D == 0u) return -2;
    if (H > SIREN_BILSTM_MAX_H || T > 0x3fffffffu || D > 0x3fffffffu) return -4;
    if (!in->a_va || !in->b_va || !in->out_va) return -2;
    if ((in->b_va & 7u) != 0u || in->b_va > (uint64_t)UINTPTR_MAX) return -2;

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
        desc->sw_hh_bwd_va      > (uint64_t)UINTPTR_MAX) {
        return -2;
    }

    uint32_t H4 = 4u * H;
    uint64_t gates_dir_bytes = (uint64_t)T * (uint64_t)H4 * sizeof(float);
    if (gates_dir_bytes == 0u ||
        gates_dir_bytes > (uint64_t)SIZE_MAX / 2u ||
        desc->gates_scratch_va > (uint64_t)UINTPTR_MAX ||
        desc->gates_scratch_va > (uint64_t)UINTPTR_MAX - 2u * gates_dir_bytes) {
        return -2;
    }
    uint64_t gates_fwd_va = desc->gates_scratch_va;
    uint64_t gates_bwd_va = gates_fwd_va + gates_dir_bytes;

    uint32_t iters = in->iters ? in->iters : 1u;
    int no_c3 = (in->flags & (SIREN_KFLAG_NO_C3 | SIREN_KFLAG_NO_FAST_KERNELS)) != 0u;
    int use_udma = (!(in->flags & SIREN_KFLAG_FORCE_NO_UDMA)) && siren_udma_is_ready();
    uint32_t gemm_flags = in->flags & (SIREN_KFLAG_FORCE_HVX | SIREN_KFLAG_FORCE_NO_UDMA |
                                       SIREN_KFLAG_NO_FAST_KERNELS | SIREN_KFLAG_NO_B2_CONV);

    uint64_t t0 = siren_qtimer_now();
    uint32_t used_hmx = 0u;
    uint32_t used_udma = 0u;

    /* Stage recurrent weights in VTCM_SCRATCH when both directions fit */
    int can_preshuffle = (!no_c3 && (H4 & 63u) == 0u);
    int whh_staged = 0;
    int whh_preshuffled = 0;
    uint64_t whh_dir_bytes64  = (uint64_t)H * (uint64_t)H4 * sizeof(uint16_t);
    uint64_t whh_dir_stride64 = can_preshuffle
        ? ((whh_dir_bytes64 + 127ull) & ~127ull)
        : whh_dir_bytes64;
    uint64_t whh_total64 = 2ull * whh_dir_stride64;
    const uint16_t *w_hh_fwd = (const uint16_t *)(uintptr_t)desc->w_hh_fwd_f16_va;
    const uint16_t *w_hh_bwd = (const uint16_t *)(uintptr_t)desc->w_hh_bwd_f16_va;

    uint32_t vtcm_sz = siren_vtcm_bytes();
    uint32_t scratch_avail = (vtcm_sz > VTCM_SCRATCH_OFF) ? (vtcm_sz - VTCM_SCRATCH_OFF) : 0u;
    if (scratch_avail > VTCM_SCRATCH_BYTES) scratch_avail = VTCM_SCRATCH_BYTES;

    if (whh_total64 <= (uint64_t)scratch_avail) {
        uint8_t *stage = siren_vtcm_ptr_checked(VTCM_SCRATCH_OFF, (uint32_t)whh_total64);
        if (stage) {
            uint32_t dir_bytes  = (uint32_t)whh_dir_bytes64;
            uint32_t dir_stride = (uint32_t)whh_dir_stride64;
            uint32_t chunks = (dir_bytes + 4095u) / 4096u;
            siren_bilstm_copy_job_t c0 = {
                (const uint8_t *)w_hh_fwd, stage, dir_bytes, use_udma
            };
            siren_bilstm_copy_job_t c1 = {
                (const uint8_t *)w_hh_bwd, stage + dir_stride, dir_bytes, use_udma
            };
            if (chunks >= 4u) {
                siren_parallel_for(chunks, siren_bilstm_copy_worker, &c0);
                siren_parallel_for(chunks, siren_bilstm_copy_worker, &c1);
            } else {
                siren_bilstm_copy_worker(0u, 1u, 0u, chunks, &c0);
                siren_bilstm_copy_worker(0u, 1u, 0u, chunks, &c1);
            }
            if (use_udma) used_udma = 1u;

            if (can_preshuffle && (((uintptr_t)stage & 127u) == 0u)) {
                uint32_t n_vecs_per_dir = H * (H4 >> 6);
                uint32_t total_vecs = 2u * n_vecs_per_dir;
                siren_bilstm_preshuf_job_t pjob = {
                    (HVX_Vector *)(void *)stage,
                    (HVX_Vector *)(void *)(stage + dir_stride),
                    n_vecs_per_dir,
                    0u
                };
                if (total_vecs >= 4u) {
                    siren_parallel_for(total_vecs, siren_bilstm_preshuf_worker, &pjob);
                } else {
                    siren_bilstm_preshuf_worker(0u, 1u, 0u, total_vecs, &pjob);
                }
                if (__atomic_load_n(&pjob.nonfinite, __ATOMIC_ACQUIRE) != 0u) {
                    return SIREN_ERR_NONFINITE;
                }
                whh_preshuffled = 1;
            }
            w_hh_fwd = (const uint16_t *)(const void *)stage;
            w_hh_bwd = (const uint16_t *)(const void *)(stage + dir_stride);
            whh_staged = 1;
        }
    }

    if (whh_staged) {
        /* Keep nested gate GEMMs inside VTCM Page 1 so they never clobber staged w_hh. */
        gemm_flags |= SIREN_KFLAG_NO_B2_CONV;
    }
    if (!whh_preshuffled) {
        int32_t rc = siren_bilstm_check_whh_finite(w_hh_fwd, w_hh_bwd, H, H4);
        if (rc != 0) {
            return rc;
        }
    }

    int use_4t_v75 = (!no_c3 && whh_preshuffled && g_ctx.n_threads == 4u &&
                      H >= 64u && (H & 31u) == 0u && (H4 & 63u) == 0u);

    for (uint32_t it = 0u; it < iters; it++) {
        SirenKernelIn gf_in;
        SirenKernelIn gb_in;
        SirenKernelOut gout;
        siren_memset_zero(&gf_in, sizeof(gf_in));
        siren_memset_zero(&gb_in, sizeof(gb_in));

        gf_in.op = SIREN_OP_HMX_GEMM_F16;
        gf_in.flags = gemm_flags;
        gf_in.m = T;
        gf_in.n = H4;
        gf_in.k = D;
        gf_in.iters = 1u;
        gf_in.a_va = in->a_va;
        gf_in.b_va = desc->w_ih_fwd_tiles_va;
        gf_in.c_va = desc->sw_ih_fwd_va;
        gf_in.d_va = desc->bias_fwd_va;
        gf_in.out_va = gates_fwd_va;

        siren_memset_zero(&gout, sizeof(gout));
        int32_t rc = siren_op_hmx_gemm_f16(&gf_in, &gout);
        if (rc != 0) return rc;
        used_hmx |= gout.used_hmx;
        used_udma |= gout.used_udma;

        gb_in = gf_in;
        gb_in.b_va = desc->w_ih_bwd_tiles_va;
        gb_in.c_va = desc->sw_ih_bwd_va;
        gb_in.d_va = desc->bias_bwd_va;
        gb_in.out_va = gates_bwd_va;

        siren_memset_zero(&gout, sizeof(gout));
        rc = siren_op_hmx_gemm_f16(&gb_in, &gout);
        if (rc != 0) return rc;
        used_hmx |= gout.used_hmx;
        used_udma |= gout.used_udma;

        siren_bilstm_job_t job = {
            (const float *)(uintptr_t)gates_fwd_va,
            (const float *)(uintptr_t)gates_bwd_va,
            w_hh_fwd,
            (const float *)(uintptr_t)desc->sw_hh_fwd_va,
            w_hh_bwd,
            (const float *)(uintptr_t)desc->sw_hh_bwd_va,
            (float *)(uintptr_t)in->out_va,
            T,
            H
        };
        if (use_4t_v75) {
            siren_bilstm_bar_reset(0u);
            siren_bilstm_bar_reset(1u);
            siren_parallel_for(4u, siren_bilstm_4t_v75_worker, &job);
        } else if (whh_preshuffled) {
            siren_parallel_for(2u, siren_bilstm_2t_v75_worker, &job);
        } else {
            siren_parallel_for(2u, siren_bilstm_dir_worker, &job);
        }
    }

    uint64_t t1 = siren_qtimer_now();
    out->elapsed_us = siren_qtimer_us(t1 - t0);
    out->used_hmx = used_hmx;
    out->used_udma = used_udma;
    out->out_t = T;
    return 0;
}

#endif /* SIREN_DSP_BILSTM_INC */
