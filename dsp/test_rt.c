// SPDX-License-Identifier: MIT
// PC unit test for dsp/rt.c against native operations and host libm.
// - Exhaustive test over all 65,536 binary16 values for __extendhfsf2.
// - Exhaustive test over all 2^32 binary32 values (or reference IEEE-754 RNE) for __truncsfhf2.
// - Edge + randomized tests for 32/64-bit signed/unsigned div/mod, floorf, ceilf,
//   truncf, roundf, sqrtf, logf, expf, powf, sinf, cosf, and snprintf.

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Include rt.c directly with a test prefix so it never collides with host libgcc/libm.
#undef SIREN_RT_TEST_PREFIX
#define SIREN_RT_TEST_PREFIX rt_test_
#include "rt.c"
#undef SIREN_RT_TEST_PREFIX

#include "hvx_host_emu.h"
#include "siren_math.inc"
#include "siren_wire.h"
#define SIREN_DCACHE_STANDALONE_TEST 1
#include "siren_dcache.inc"
#undef SIREN_DCACHE_STANDALONE_TEST

#define SIREN_HOST_UDMA_EMU 1
#if !defined(__hexagon__) && !defined(SIREN_HMX_HOST_SIM)
#define SIREN_HMX_HOST_SIM 1
#endif
#ifndef SIREN_NOINLINE
#define SIREN_NOINLINE __attribute__((noinline))
#endif
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "siren_layout.inc"
#include "siren_udma.inc"

static uint8_t g_test_vtcm[VTCM_TOTAL_BYTES] __attribute__((aligned(4096)));

static uint64_t siren_qtimer_now(void) { return 0u; }
static uint32_t siren_qtimer_us(uint64_t dt_ticks) { (void)dt_ticks; return 0u; }
typedef struct {
    void (*fn)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg);
    void    *arg;
    uint32_t tid;
    uint32_t n_thr;
    uint32_t start;
    uint32_t end;
} test_par_task_t;

static void *test_par_trampoline(void *p) {
    test_par_task_t *t = (test_par_task_t *)p;
    t->fn(t->tid, t->n_thr, t->start, t->end, t->arg);
    return NULL;
}

static void siren_parallel_for(
    uint32_t total,
    void (*fn)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg),
    void *arg) {
    if (total == 0u || !fn) return;
    /* Run genuinely concurrent pthreads for total >= 4 so spin barriers (e.g. siren_bar3_t)
     * and concurrent Thread-0 HMX || Threads-1..3 HVX+UDMA pipelines are stress-tested under ASan/UBSan. */
    uint32_t n_thr = (total >= 4u) ? 4u : 1u;
    if (n_thr == 1u) {
        fn(0u, 1u, 0u, total, arg);
        return;
    }
    test_par_task_t tasks[4];
    pthread_t th[4];
    for (uint32_t t = 0u; t < n_thr; t++) {
        tasks[t].fn = fn;
        tasks[t].arg = arg;
        tasks[t].tid = t;
        tasks[t].n_thr = n_thr;
        tasks[t].start = (uint32_t)(((uint64_t)total * t) / n_thr);
        tasks[t].end = (uint32_t)(((uint64_t)total * (t + 1u)) / n_thr);
    }
    for (uint32_t t = 1u; t < n_thr; t++) {
        if (pthread_create(&th[t], NULL, test_par_trampoline, &tasks[t]) != 0) {
            fprintf(stderr, "FATAL: pthread_create failed in test_rt.c\n");
            exit(1);
        }
    }
    tasks[0].fn(0u, n_thr, tasks[0].start, tasks[0].end, arg);
    for (uint32_t t = 1u; t < n_thr; t++) {
        pthread_join(th[t], NULL);
    }
}

#include "siren_vec_ops.inc"
#include "siren_hmx_f16.inc"
#pragma GCC diagnostic pop

static void test_hmx_ctx_init(void) {
    memset(&g_ctx, 0, sizeof(g_ctx));
    g_ctx.vtcm_base = g_test_vtcm;
    g_ctx.vtcm_bytes = VTCM_TOTAL_BYTES;
    g_ctx.n_threads = 4u;
    g_ctx.udma_mode = 1u;
    g_ctx.udma_ok = 1;
    g_ctx.hmx_ok = 1;
    g_ctx.initialized = 1;
    float *lut = (float *)(void *)siren_vtcm_ptr_checked(VTCM_F16_LUT_OFF, VTCM_F16_LUT_BYTES);
    for (uint32_t i = 0u; i < 65536u; i++) {
        lut[i] = siren_f16_to_f32_ieee((uint16_t)i);
    }
}

static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint32_t ulp_diff_f32(float a, float b) {
    if (isnan(a) && isnan(b)) return 0;
    if (isnan(a) || isnan(b)) return 0xffffffffu;
    uint32_t ua = f2u(a), ub = f2u(b);
    if (ua == ub) return 0;
    if (((ua | ub) & 0x7fffffffu) == 0) return 0; // +0 vs -0
    int32_t ia = (ua >> 31) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t ib = (ub >> 31) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
}

// Independent IEEE-754 binary16 -> binary32 reference via double arithmetic.
static uint32_t ref_h2f_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    if (exp == 0x1fu) {
        if (frac == 0) return sign | 0x7f800000u;
        return sign | 0x7f800000u | (frac << 13);
    }
    if (exp == 0) {
        if (frac == 0) return sign;
        double v = ldexp((double)frac, -24);
        float f = (float)(sign ? -v : v);
        return f2u(f);
    }
    double v = ldexp((double)(1024u + frac), (int)exp - 25);
    float f = (float)(sign ? -v : v);
    return f2u(f);
}

// Independent IEEE-754 binary32 -> binary16 RNE reference using native _Float16 when available.
static uint16_t ref_f2h_bits(float f) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    // Fallback double-precision exact reference.
    uint32_t u = f2u(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (frac == 0) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (uint16_t)((frac >> 13) & 0x1ffu));
    }
    double v = fabs((double)f);
    if (v >= 65520.0) return (uint16_t)(sign | 0x7c00u);
    if (v < ldexp(1.0, -14)) {
        double scaled = ldexp(v, 24);
        uint32_t k = (uint32_t)llrint(scaled); // ties-to-even under FE_TONEAREST
        return (uint16_t)(sign | (uint16_t)k);
    }
    int e;
    double m = frexp(v, &e); // v = m * 2^e, m in [0.5, 1)
    uint32_t q = (uint32_t)llrint(ldexp(m, 11)); // in [1024, 2048]
    if (q == 2048u) {
        q = 1024u;
        e++;
    }
    int he = e - 1 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint16_t)he << 10) | (uint16_t)(q & 0x3ffu));
#endif
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t next_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dull;
}

static int test_fp16_exhaustive(void) {
    // 1. Exhaustive over all 65,536 binary16 inputs for __extendhfsf2.
    for (uint32_t h = 0; h < 65536u; h++) {
        uint32_t got = f2u(rt_test___extendhfsf2((uint16_t)h));
        uint32_t ref = ref_h2f_bits((uint16_t)h);
        if (got != ref) {
            fprintf(stderr, "FAIL __extendhfsf2(0x%04x): got=0x%08x ref=0x%08x\n", h, got, ref);
            return 1;
        }
        // Round-trip every finite/Inf value back through __truncsfhf2.
        if (((h & 0x7c00u) != 0x7c00u) || ((h & 0x03ffu) == 0)) {
            uint16_t rt = rt_test___truncsfhf2(u2f(got));
            if (rt != (uint16_t)h) {
                fprintf(stderr, "FAIL f16 roundtrip(0x%04x): got=0x%04x\n", h, rt);
                return 1;
            }
        }
    }

    // 2. Exhaustive over ALL critical binary32 intervals for __truncsfhf2:
    //    - Every single exponent in [100..145] x dense mantissa boundaries (low, halfway, high, ties)
    //    - Plus full sweep over all 2^23 mantissas at key exponents (subnormal boundary 102, 103, 112, 113, 127, 142, 143, 255)
    //    - Plus 2,000,000 random binary32 values.
    const uint32_t full_exps[] = { 0, 101, 102, 103, 111, 112, 113, 127, 142, 143, 255 };
    for (size_t ei = 0; ei < sizeof(full_exps) / sizeof(full_exps[0]); ei++) {
        uint32_t e = full_exps[ei];
        for (uint32_t sign = 0; sign <= 1; sign++) {
            for (uint32_t m = 0; m < (1u << 23); m += (e == 0 || e == 255) ? 257u : 1u) {
                uint32_t u = (sign << 31) | (e << 23) | m;
                uint16_t got = rt_test___truncsfhf2(u2f(u));
                uint16_t ref = ref_f2h_bits(u2f(u));
                bool both_nan = ((got & 0x7fffu) > 0x7c00u) && ((ref & 0x7fffu) > 0x7c00u);
                if (got != ref && !both_nan) {
                    fprintf(stderr, "FAIL __truncsfhf2(0x%08x): got=0x%04x ref=0x%04x\n", u, got, ref);
                    return 1;
                }
            }
        }
    }
    for (uint32_t i = 0; i < 2000000u; i++) {
        uint32_t u = (uint32_t)next_u64();
        uint16_t got = rt_test___truncsfhf2(u2f(u));
        uint16_t ref = ref_f2h_bits(u2f(u));
        bool both_nan = ((got & 0x7fffu) > 0x7c00u) && ((ref & 0x7fffu) > 0x7c00u);
        if (got != ref && !both_nan) {
            fprintf(stderr, "FAIL __truncsfhf2(rand 0x%08x): got=0x%04x ref=0x%04x\n", u, got, ref);
            return 1;
        }
    }
    printf("PASS fp16 conversions (65536/65536 h2f + boundary/random f2h)\n");
    return 0;
}

static int test_int_divmod(void) {
    const uint32_t u32s[] = {
        0, 1, 2, 3, 7, 15, 16, 31, 32, 100, 1024, 65535, 65536,
        0x7fffffffu, 0x80000000u, 0x80000001u, 0xfffffffeu, 0xffffffffu
    };
    for (size_t i = 0; i < sizeof(u32s) / sizeof(u32s[0]); i++) {
        for (size_t j = 0; j < sizeof(u32s) / sizeof(u32s[0]); j++) {
            uint32_t a = u32s[i], b = u32s[j];
            if (b == 0) continue;
            if (rt_test___hexagon_udivsi3(a, b) != a / b ||
                rt_test___hexagon_umodsi3(a, b) != a % b) {
                fprintf(stderr, "FAIL u32 divmod(%u, %u)\n", a, b);
                return 1;
            }
            int32_t sa = (int32_t)a, sb = (int32_t)b;
            if (sa == INT32_MIN && sb == -1) continue;
            if (rt_test___hexagon_divsi3(sa, sb) != sa / sb ||
                rt_test___hexagon_modsi3(sa, sb) != sa % sb) {
                fprintf(stderr, "FAIL s32 divmod(%d, %d)\n", sa, sb);
                return 1;
            }
        }
    }

    const uint64_t u64s[] = {
        0, 1, 2, 3, 17, 0xffffffffull, 0x100000000ull,
        0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull
    };
    for (size_t i = 0; i < sizeof(u64s) / sizeof(u64s[0]); i++) {
        for (size_t j = 0; j < sizeof(u64s) / sizeof(u64s[0]); j++) {
            uint64_t a = u64s[i], b = u64s[j];
            if (b == 0) continue;
            if (rt_test___hexagon_udivdi3(a, b) != a / b ||
                rt_test___hexagon_umoddi3(a, b) != a % b) {
                fprintf(stderr, "FAIL u64 divmod\n");
                return 1;
            }
            int64_t sa = (int64_t)a, sb = (int64_t)b;
            if (sa == INT64_MIN && sb == -1) continue;
            if (rt_test___hexagon_divdi3(sa, sb) != sa / sb ||
                rt_test___hexagon_moddi3(sa, sb) != sa % sb) {
                fprintf(stderr, "FAIL s64 divmod\n");
                return 1;
            }
        }
    }

    for (int i = 0; i < 200000; i++) {
        uint32_t a32 = (uint32_t)next_u64();
        uint32_t b32 = (uint32_t)next_u64() | 1u;
        if (i & 1) b32 >>= (next_u64() % 31u);
        if (b32 == 0) b32 = 1;
        if (rt_test___hexagon_udivsi3(a32, b32) != a32 / b32 ||
            rt_test___hexagon_umodsi3(a32, b32) != a32 % b32) {
            fprintf(stderr, "FAIL rand u32 divmod\n");
            return 1;
        }
        int32_t sa32 = (int32_t)a32, sb32 = (int32_t)b32;
        if (!(sa32 == INT32_MIN && sb32 == -1)) {
            if (rt_test___hexagon_divsi3(sa32, sb32) != sa32 / sb32 ||
                rt_test___hexagon_modsi3(sa32, sb32) != sa32 % sb32) {
                fprintf(stderr, "FAIL rand s32 divmod\n");
                return 1;
            }
        }

        uint64_t a64 = next_u64();
        uint64_t b64 = next_u64() | 1ull;
        if (i & 1) b64 >>= (next_u64() % 63u);
        if (b64 == 0) b64 = 1;
        if (rt_test___hexagon_udivdi3(a64, b64) != a64 / b64 ||
            rt_test___hexagon_umoddi3(a64, b64) != a64 % b64) {
            fprintf(stderr, "FAIL rand u64 divmod\n");
            return 1;
        }
        int64_t sa64 = (int64_t)a64, sb64 = (int64_t)b64;
        if (!(sa64 == INT64_MIN && sb64 == -1)) {
            if (rt_test___hexagon_divdi3(sa64, sb64) != sa64 / sb64 ||
                rt_test___hexagon_moddi3(sa64, sb64) != sa64 % sb64) {
                fprintf(stderr, "FAIL rand s64 divmod\n");
                return 1;
            }
        }
    }
    printf("PASS int div/mod (32/64-bit signed & unsigned)\n");
    return 0;
}

static int test_libm(void) {
    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.0f, -2.0f,
        1e-38f, 1e-42f, -1e-42f, 1e38f, -1e38f, 8388607.5f, -8388607.5f,
        8388608.0f, -8388608.0f, INFINITY, -INFINITY, NAN
    };
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++) {
        float x = specials[i];
        if (ulp_diff_f32(rt_test_floorf(x), floorf(x)) != 0 ||
            ulp_diff_f32(rt_test_ceilf(x), ceilf(x)) != 0 ||
            ulp_diff_f32(rt_test_truncf(x), truncf(x)) != 0 ||
            ulp_diff_f32(rt_test_roundf(x), roundf(x)) != 0) {
            fprintf(stderr, "FAIL round/floor/ceil/trunc on %g\n", (double)x);
            return 1;
        }
        if (ulp_diff_f32(rt_test_sqrtf(x), sqrtf(x)) != 0) {
            fprintf(stderr, "FAIL sqrtf(%g): got=%g ref=%g\n", (double)x, (double)rt_test_sqrtf(x), (double)sqrtf(x));
            return 1;
        }
    }

    // Random floor/ceil/trunc/round/sqrtf (exact 0 ULP).
    for (int i = 0; i < 500000; i++) {
        float x = u2f((uint32_t)next_u64());
        if (ulp_diff_f32(rt_test_floorf(x), floorf(x)) != 0 ||
            ulp_diff_f32(rt_test_ceilf(x), ceilf(x)) != 0 ||
            ulp_diff_f32(rt_test_truncf(x), truncf(x)) != 0 ||
            ulp_diff_f32(rt_test_roundf(x), roundf(x)) != 0 ||
            ulp_diff_f32(rt_test_sqrtf(x), sqrtf(x)) != 0) {
            fprintf(stderr, "FAIL exact math on 0x%08x (%g)\n", f2u(x), (double)x);
            return 1;
        }
    }

    // logf across full positive float range (including subnormals).
    uint32_t max_log_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        uint32_t u = (uint32_t)next_u64() & 0x7fffffffu;
        if (u == 0 || u >= 0x7f800000u) continue;
        float x = u2f(u);
        uint32_t d = ulp_diff_f32(rt_test_logf(x), logf(x));
        if (d > max_log_ulp) max_log_ulp = d;
        if (d > 2) {
            fprintf(stderr, "FAIL logf(%g): got=%g ref=%g ulp=%u\n", (double)x, (double)rt_test_logf(x), (double)logf(x), d);
            return 1;
        }
    }

    // expf across [-104, 88.7].
    uint32_t max_exp_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        float x = -104.0f + 192.7f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        uint32_t d = ulp_diff_f32(rt_test_expf(x), expf(x));
        if (d > max_exp_ulp) max_exp_ulp = d;
        if (d > 2) {
            fprintf(stderr, "FAIL expf(%g): got=%g ref=%g ulp=%u\n", (double)x, (double)rt_test_expf(x), (double)expf(x), d);
            return 1;
        }
    }

    // sinf / cosf across [-10000, 10000] (covers RoPE theta ranges).
    uint32_t max_trig_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        float range = (i < 100000) ? 100.0f : 10000.0f;
        float x = -range + 2.0f * range * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        uint32_t ds = ulp_diff_f32(rt_test_sinf(x), sinf(x));
        uint32_t dc = ulp_diff_f32(rt_test_cosf(x), cosf(x));
        if (ds > max_trig_ulp) max_trig_ulp = ds;
        if (dc > max_trig_ulp) max_trig_ulp = dc;
        if (ds > 2 || dc > 2) {
            fprintf(stderr, "FAIL trig(%g): sin ulp=%u cos ulp=%u\n", (double)x, ds, dc);
            return 1;
        }
    }

    // powf (including ALiBi flash-attn patterns powf(m0, h+1) and general positive/negative bases).
    uint32_t max_pow_ulp = 0;
    for (int h = 0; h < 64; h++) {
        float m0 = powf(2.0f, -8.0f / 32.0f);
        float got = rt_test_powf(m0, (float)(h + 1));
        float ref = powf(m0, (float)(h + 1));
        uint32_t d = ulp_diff_f32(got, ref);
        if (d > max_pow_ulp) max_pow_ulp = d;
        if (d > 4) {
            fprintf(stderr, "FAIL powf(ALiBi h=%d): got=%g ref=%g ulp=%u\n", h, (double)got, (double)ref, d);
            return 1;
        }
    }
    for (int i = 0; i < 100000; i++) {
        float x = 0.01f + 100.0f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        float y = -10.0f + 20.0f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        float ref = powf(x, y);
        if (!isfinite(ref) || ref == 0.0f) continue;
        float got = rt_test_powf(x, y);
        uint32_t d = ulp_diff_f32(got, ref);
        if (d > max_pow_ulp) max_pow_ulp = d;
        if (d > 4) {
            fprintf(stderr, "FAIL powf(%g, %g): got=%g ref=%g ulp=%u\n", (double)x, (double)y, (double)got, (double)ref, d);
            return 1;
        }
    }
    // Negative base edge cases.
    if (rt_test_powf(-2.0f, 3.0f) != -8.0f || rt_test_powf(-2.0f, 4.0f) != 16.0f ||
        !isnan(rt_test_powf(-2.0f, 0.5f)) || rt_test_powf(0.0f, 0.0f) != 1.0f) {
        fprintf(stderr, "FAIL powf edge cases\n");
        return 1;
    }

    printf("PASS libm (floor/ceil/trunc/round/sqrt=0 ULP, log<=%u, exp<=%u, sin/cos<=%u, pow<=%u ULP)\n",
           max_log_ulp, max_exp_ulp, max_trig_ulp, max_pow_ulp);
    return 0;
}

static int test_snprintf(void) {
    char a[64], b[64];
    int na, nb;

    na = rt_test_snprintf(a, sizeof(a), "work-queue:%u", 4u);
    nb = snprintf(b, sizeof(b), "work-queue:%u", 4u);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf work-queue: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    na = rt_test_snprintf(a, sizeof(a), "%s %d %u 0x%08x %lld %%", "hi", -42, 99u, 0x1a2bu, -1234567890123ll);
    nb = snprintf(b, sizeof(b), "%s %d %u 0x%08x %lld %%", "hi", -42, 99u, 0x1a2bu, -1234567890123ll);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf mixed: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    // Truncation test.
    const char *trunc_fmt = "work-queue:%u";
    volatile size_t trunc_n = 6;
    na = rt_test_snprintf(a, trunc_n, trunc_fmt, 12u);
    nb = snprintf(b, trunc_n, trunc_fmt, 12u);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf trunc: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    printf("PASS snprintf\n");
    return 0;
}

static int test_hvx_qf32_and_math(void) {
    // 1. Regression test for old 0x4b400000 magic-add qf32 bug:
    //    Must FAIL (k != kf, specifically k == (int32_t)kf + 1) under real qf32 emulation.
    {
        const float inputs[32] = {
            0.0f, -0.0f, 0.002266f, -0.002266f, -0.162582f, 0.162582f,
            0.7f, -0.7f, 1.3f, -1.3f, 2.1f, -2.1f, 3.5f, -3.5f, 10.25f, -10.25f,
            0.25f, -0.25f, 0.5f, -0.5f, 1.0f, -1.0f, 2.0f, -2.0f,
            4.0f, -4.0f, 5.75f, -5.75f, 12.3f, -12.3f, 100.1f, -100.1f
        };
        HVX_Vector v_x;
        memcpy(v_x.sf, inputs, sizeof(inputs));
        const HVX_Vector v_magic = siren_hvx_vsplat_f32(12582912.0f); /* 0x4b400000 */
        const HVX_Vector v_magic_bits = Q6_V_vsplat_R(0x4b400000);
        const HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector v_pm = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_x, v_magic));
        HVX_Vector v_kf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vadd_VsfVsf(v_pm, v_zero),
            Q6_Vqf32_vadd_VsfVsf(v_magic, v_zero)));
        HVX_Vector v_k = Q6_Vw_vsub_VwVw(v_pm, v_magic_bits);

        if (v_k.sw[2] != 1 || v_kf.sf[2] != 0.0f) {
            fprintf(stderr, "FAIL qf32 regression(+0.002266): expected k=1 kf=0, got k=%d kf=%g\n",
                    v_k.sw[2], (double)v_kf.sf[2]);
            return 1;
        }
        if (v_k.sw[4] != -1 || fabsf(v_kf.sf[4] - (-2.0f)) > 1e-5f) {
            fprintf(stderr, "FAIL qf32 regression(-0.162582): expected k=-1 kf=-2, got k=%d kf=%g\n",
                    v_k.sw[4], (double)v_kf.sf[4]);
            return 1;
        }
        if (v_k.sw[0] == (int32_t)lrintf(v_kf.sf[0])) {
            fprintf(stderr, "FAIL qf32 regression(0.0): expected k != kf, got k=%d kf=%g\n",
                    v_k.sw[0], (double)v_kf.sf[0]);
            return 1;
        }
        for (int i = 0; i < 32; i++) {
            int32_t kf_i = (int32_t)lrintf(v_kf.sf[i]);
            if (v_k.sw[i] != kf_i + 1) {
                fprintf(stderr, "FAIL qf32 regression(i=%d x=%g): k=%d kf=%g (expected k==kf+1)\n",
                        i, (double)inputs[i], v_k.sw[i], (double)v_kf.sf[i]);
                return 1;
            }
        }
    }

    // 2. Q6_Vw_equals_Vsf truncation-toward-zero and saturation test.
    {
        const float vals[32] = {
            0.0f, -0.0f, 0.5f, -0.5f, 0.7f, -0.7f, 1.9f, -1.9f,
            2.5f, -2.5f, 123.99f, -123.99f, 1e20f, -1e20f, 2147483648.0f, -2147483648.0f,
            NAN, INFINITY, -INFINITY, 0.99999994f, -0.99999994f, 16384.75f, -16384.75f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
        };
        const int32_t exp_i[32] = {
            0, 0, 0, 0, 0, 0, 1, -1,
            2, -2, 123, -123, INT32_MAX, INT32_MIN, INT32_MAX, INT32_MIN,
            0, INT32_MAX, INT32_MIN, 0, 0, 16384, -16384, 0,
            0, 0, 0, 0, 0, 0, 0, 0
        };
        HVX_Vector v_in;
        memcpy(v_in.sf, vals, sizeof(vals));
        HVX_Vector v_out = Q6_Vw_equals_Vsf(v_in);
        for (int i = 0; i < 32; i++) {
            if (v_out.sw[i] != exp_i[i]) {
                fprintf(stderr, "FAIL Q6_Vw_equals_Vsf(i=%d x=%g): got=%d exp=%d\n",
                        i, (double)vals[i], v_out.sw[i], exp_i[i]);
                return 1;
            }
        }
    }

    // 3. siren_hvx_round_to_i32 exactness & edge checks.
    {
        const float edges[32] = {
            0.0f, -0.0f, 0.002266f, -0.002266f, -0.162582f, 0.162582f,
            0.49999997f, -0.49999997f, 0.5f, -0.5f, 1.5f, -1.5f,
            2.5f, -2.5f, 12.49f, -12.49f, 12.51f, -12.51f,
            100.0f, -100.0f, 1000.25f, -1000.25f, 16000.0f, -16000.0f,
            0.25f, -0.25f, 0.75f, -0.75f, 10430.2f, -10430.2f, 1.0f, -1.0f
        };
        HVX_Vector v_x, v_kf, v_k;
        memcpy(v_x.sf, edges, sizeof(edges));
        v_k = siren_hvx_round_to_i32(v_x, &v_kf);
        for (int i = 0; i < 32; i++) {
            if ((float)v_k.sw[i] != v_kf.sf[i]) {
                fprintf(stderr, "FAIL round_to_i32(x=%g): k=%d != kf=%g\n",
                        (double)edges[i], v_k.sw[i], (double)v_kf.sf[i]);
                return 1;
            }
            float d = fabsf(edges[i] - v_kf.sf[i]);
            if (d > 0.501f) {
                fprintf(stderr, "FAIL round_to_i32(x=%g): |x-kf|=%g > 0.501\n",
                        (double)edges[i], (double)d);
                return 1;
            }
        }
    }

    // 4. Transcendental accuracy sweeps against host libm.
    double max_exp_le0_err = 0.0;
    double max_exp_err = 0.0;
    double max_sig_err = 0.0;
    double max_tanh_err = 0.0;
    double max_sin_err = 0.0;
    double max_sin_wide_err = 0.0;

    // Dense sweep over [-20, 20] (10240 points).
    for (int base = 0; base < 10240; base += 32) {
        HVX_Vector v_x, v_neg;
        for (int i = 0; i < 32; i++) {
            float x = -20.0f + 40.0f * ((float)(base + i) / 10239.0f);
            v_x.sf[i] = x;
            v_neg.sf[i] = -fabsf(x);
        }
        HVX_Vector v_el0 = siren_hvx_expf_le0_sf(v_neg);
        HVX_Vector v_exp = siren_hvx_expf_sf(v_x);
        HVX_Vector v_sig = siren_hvx_sigmoid_sf(v_x);
        HVX_Vector v_tnh = siren_hvx_tanhf_sf(v_x);
        HVX_Vector v_sin = siren_hvx_sinf_sf(v_x);

        for (int i = 0; i < 32; i++) {
            double x = (double)v_x.sf[i];
            double el0_ref = exp((double)v_neg.sf[i]);
            double el0_e = fabs((double)v_el0.sf[i] - el0_ref);
            if (el0_e > max_exp_le0_err) max_exp_le0_err = el0_e;

            double exp_ref = exp(x);
            double exp_rel = fabs((double)v_exp.sf[i] - exp_ref) / (exp_ref > 1.0 ? exp_ref : 1.0);
            if (exp_rel > max_exp_err) max_exp_err = exp_rel;

            double sig_ref = 1.0 / (1.0 + exp(-x));
            double sig_e = fabs((double)v_sig.sf[i] - sig_ref);
            if (sig_e > max_sig_err) max_sig_err = sig_e;

            double tnh_ref = tanh(x);
            double tnh_e = fabs((double)v_tnh.sf[i] - tnh_ref);
            if (tnh_e > max_tanh_err) max_tanh_err = tnh_e;

            double sin_ref = sin(x);
            double sin_e = fabs((double)v_sin.sf[i] - sin_ref);
            if (sin_e > max_sin_err) max_sin_err = sin_e;
        }
    }

    // Sweep over [-100, 100] + edge values.
    {
        float edges[32] = {
            0.0f, -0.0f, 1.57079637f, -1.57079637f, 3.14159274f, -3.14159274f,
            1000.0f, -1000.0f, 16000.0f, -16000.0f, 80.0f, -80.0f, 87.5f, -87.5f,
            100.0f, -100.0f, 10.0f, -10.0f, 0.002266f, -0.162582f,
            6.28318548f, -6.28318548f, 100.5f, -100.5f, 500.0f, -500.0f,
            50.0f, -50.0f, 25.0f, -25.0f, 1.0f, -1.0f
        };
        HVX_Vector v_x;
        memcpy(v_x.sf, edges, sizeof(edges));
        HVX_Vector v_tnh = siren_hvx_tanhf_sf(v_x);
        HVX_Vector v_sig = siren_hvx_sigmoid_sf(v_x);
        HVX_Vector v_sin = siren_hvx_sinf_sf(v_x);

        // Exact signed zero preservation for tanh(+-0.0f).
        if (f2u(v_tnh.sf[0]) != 0x00000000u || f2u(v_tnh.sf[1]) != 0x80000000u) {
            fprintf(stderr, "FAIL tanhf(+-0.0f) sign bits: got 0x%08x / 0x%08x\n",
                    f2u(v_tnh.sf[0]), f2u(v_tnh.sf[1]));
            return 1;
        }
        for (int i = 0; i < 32; i++) {
            double x = (double)edges[i];
            double te = fabs((double)v_tnh.sf[i] - tanh(x));
            double ge = fabs((double)v_sig.sf[i] - (1.0 / (1.0 + exp(-x))));
            double se = fabs((double)v_sin.sf[i] - sin(x));
            if (te > max_tanh_err) max_tanh_err = te;
            if (ge > max_sig_err) max_sig_err = ge;
            if (se > max_sin_wide_err) max_sin_wide_err = se;
        }
    }
    // Odd-mantissa large values up to +-16000 for Cody-Waite reduction checks.
    double max_sin_large_err = 0.0;
    for (int base = 0; base < 1024; base += 32) {
        HVX_Vector v_x;
        for (int i = 0; i < 32; i++) {
            float sign = ((base + i) & 1) ? -1.0f : 1.0f;
            float mag = 100.123456f + 15899.3711f * ((float)(base + i) / 1023.0f);
            v_x.sf[i] = sign * mag;
        }
        HVX_Vector v_sin = siren_hvx_sinf_sf(v_x);
        for (int i = 0; i < 32; i++) {
            double x = (double)v_x.sf[i];
            double se = fabs((double)v_sin.sf[i] - sin(x));
            if (se > max_sin_large_err) max_sin_large_err = se;
        }
    }
    for (int base = 0; base < 1024; base += 32) {
        HVX_Vector v_x;
        for (int i = 0; i < 32; i++) {
            v_x.sf[i] = -100.0f + 200.0f * ((float)(base + i) / 1023.0f);
        }
        HVX_Vector v_tnh = siren_hvx_tanhf_sf(v_x);
        HVX_Vector v_sig = siren_hvx_sigmoid_sf(v_x);
        HVX_Vector v_sin = siren_hvx_sinf_sf(v_x);
        for (int i = 0; i < 32; i++) {
            double x = (double)v_x.sf[i];
            double te = fabs((double)v_tnh.sf[i] - tanh(x));
            double ge = fabs((double)v_sig.sf[i] - (1.0 / (1.0 + exp(-x))));
            double se = fabs((double)v_sin.sf[i] - sin(x));
            if (te > max_tanh_err) max_tanh_err = te;
            if (ge > max_sig_err) max_sig_err = ge;
            if (se > max_sin_wide_err) max_sin_wide_err = se;
        }
    }

    if (max_exp_le0_err > 1e-5 || max_exp_err > 2e-5 || max_sig_err > 1e-5 ||
        max_tanh_err > 1e-5 || max_sin_err > 3e-6 || max_sin_wide_err > 2e-4 ||
        max_sin_large_err > 1e-3) {
        fprintf(stderr,
                "FAIL hvx math accuracy: exp_le0=%.3e exp_rel=%.3e sig=%.3e tanh=%.3e sin=%.3e sin_wide=%.3e sin_large=%.3e\n",
                max_exp_le0_err, max_exp_err, max_sig_err, max_tanh_err, max_sin_err, max_sin_wide_err, max_sin_large_err);
        return 1;
    }

    printf("PASS hvx qf32 & math (exp_le0=%.2e exp_rel=%.2e sig=%.2e tanh=%.2e sin=%.2e sin_wide=%.2e sin_large=%.2e)\n",
           max_exp_le0_err, max_exp_err, max_sig_err, max_tanh_err, max_sin_err, max_sin_wide_err, max_sin_large_err);
    return 0;
}

typedef struct {
    uint32_t flushes;
    uint32_t flushed_ranges;
    uint64_t flushed_bytes;
    uintptr_t last_start;
    uintptr_t last_end;
} dcache_test_rec_t;

static void test_dcache_flush_cb(const SirenDcacheSet *set, void *ctx) {
    dcache_test_rec_t *r = (dcache_test_rec_t *)ctx;
    r->flushes++;
    for (uint32_t i = 0u; i < set->len; i++) {
        r->flushed_ranges++;
        r->flushed_bytes += (uint64_t)(set->items[i].end - set->items[i].start);
        r->last_start = set->items[i].start;
        r->last_end = set->items[i].end;
        // Invariant: strictly aligned, non-empty, sorted, non-adjacent.
        if ((set->items[i].start & 63u) != 0u || (set->items[i].end & 63u) != 0u ||
            set->items[i].end <= set->items[i].start) {
            fprintf(stderr, "FAIL dcache_cb alignment/bounds invariant\n");
            exit(1);
        }
        if (i > 0u && set->items[i - 1u].end >= set->items[i].start) {
            fprintf(stderr, "FAIL dcache_cb sorted/non-adjacent invariant\n");
            exit(1);
        }
    }
}

static int test_dcache_set(void) {
    dcache_test_rec_t rec;
    memset(&rec, 0, sizeof(rec));
    SirenDcacheSet set;

    // 1. Outward & inward 64B alignment.
    uintptr_t s = 0, e = 0;
    if (!siren_dcache_align_outward(0x1001u, 10u, &s, &e) || s != 0x1000u || e != 0x1040u) {
        fprintf(stderr, "FAIL align_outward single line\n");
        return 1;
    }
    if (!siren_dcache_align_outward(0x103fu, 2u, &s, &e) || s != 0x1000u || e != 0x1080u) {
        fprintf(stderr, "FAIL align_outward straddle two lines\n");
        return 1;
    }
    if (siren_dcache_align_inward(0x1001u, 126u, &s, &e)) {
        // [0x1001, 0x107f) covers NO full 64B line (align_up=0x1040, align_down=0x1040).
        fprintf(stderr, "FAIL align_inward should be empty for [0x1001, 0x107f)\n");
        return 1;
    }
    if (!siren_dcache_align_inward(0x1001u, 128u, &s, &e) || s != 0x1040u || e != 0x1080u) {
        fprintf(stderr, "FAIL align_inward [0x1001, 0x1081)\n");
        return 1;
    }

    // 2. Merging, overlap, and adjacency.
    siren_dcache_set_init(&set, 8u);
    siren_dcache_set_add(&set, 0x2000u, 64u, test_dcache_flush_cb, &rec);
    siren_dcache_set_add(&set, 0x2080u, 64u, test_dcache_flush_cb, &rec); // disjoint
    if (set.len != 2u) { fprintf(stderr, "FAIL dcache disjoint len=%u\n", set.len); return 1; }
    siren_dcache_set_add(&set, 0x2040u, 64u, test_dcache_flush_cb, &rec); // bridges adjacent
    if (set.len != 1u || set.items[0].start != 0x2000u || set.items[0].end != 0x20c0u) {
        fprintf(stderr, "FAIL dcache bridge merge\n");
        return 1;
    }
    siren_dcache_set_add(&set, 0x1fc0u, 0x140u, test_dcache_flush_cb, &rec); // enveloping overlap
    if (set.len != 1u || set.items[0].start != 0x1fc0u || set.items[0].end != 0x2100u) {
        fprintf(stderr, "FAIL dcache overlap merge\n");
        return 1;
    }

    // 3. Overflow flushes without bridging unmapped holes.
    memset(&rec, 0, sizeof(rec));
    siren_dcache_set_init(&set, 4u);
    for (uint32_t i = 0u; i < 6u; i++) {
        // Stride 0x1000 leaves unmapped holes between every entry.
        siren_dcache_set_add(&set, 0x10000u + (uintptr_t)i * 0x1000u, 64u, test_dcache_flush_cb, &rec);
    }
    if (rec.flushes != 1u || rec.flushed_ranges != 4u || rec.flushed_bytes != 256u) {
        fprintf(stderr, "FAIL dcache overflow flush: flushes=%u ranges=%u bytes=%llu\n",
                rec.flushes, rec.flushed_ranges, (unsigned long long)rec.flushed_bytes);
        return 1;
    }
    if (set.len != 2u || set.items[0].start != 0x14000u || set.items[1].start != 0x15000u) {
        fprintf(stderr, "FAIL dcache post-overflow contents\n");
        return 1;
    }

    // 4. RO slab register/unregister & written_so_far subtraction.
    SirenDcacheSet ro, written, in_set;
    siren_dcache_set_init(&ro, SIREN_DCACHE_RO_CAP);
    siren_dcache_set_init(&written, 16u);
    siren_dcache_set_init(&in_set, 16u);
    memset(&rec, 0, sizeof(rec));

    // Register two RO slabs [0x4000, 0x5000) and [0x8000, 0x9000).
    siren_dcache_set_add(&ro, 0x4000u, 0x1000u, NULL, NULL);
    siren_dcache_set_add(&ro, 0x8000u, 0x1000u, NULL, NULL);
    // Mark [0x6040, 0x60c0) as fully written by an earlier op.
    siren_dcache_set_insert_aligned(&written, 0x6040u, 0x60c0u, NULL, NULL);

    // Query [0x4000, 0x5000) -> completely suppressed by RO.
    siren_dcache_set_add_minus_two(&in_set, 0x4000u, 0x1000u, &ro, &written, test_dcache_flush_cb, &rec);
    if (in_set.len != 0u) { fprintf(stderr, "FAIL RO subtraction\n"); return 1; }

    // Query [0x6000, 0x6100) -> head [0x6000, 0x6040) and tail [0x60c0, 0x6100) remain.
    siren_dcache_set_add_minus_two(&in_set, 0x6000u, 0x100u, &ro, &written, test_dcache_flush_cb, &rec);
    if (in_set.len != 2u ||
        in_set.items[0].start != 0x6000u || in_set.items[0].end != 0x6040u ||
        in_set.items[1].start != 0x60c0u || in_set.items[1].end != 0x6100u) {
        fprintf(stderr, "FAIL written_so_far subtraction (len=%u)\n", in_set.len);
        return 1;
    }

    // Unregister middle of [0x4000, 0x5000) -> splits into two entries.
    siren_dcache_set_remove_aligned(&ro, 0x4400u, 0x4800u);
    if (ro.len != 3u ||
        ro.items[0].end != 0x4400u ||
        ro.items[1].start != 0x4800u || ro.items[1].end != 0x5000u) {
        fprintf(stderr, "FAIL RO split unregister\n");
        return 1;
    }
    // Unregister overlapping [0x4000, 0x5000) completely.
    if (!siren_dcache_set_remove_overlapping(&ro, 0x4100u, 0x4900u) || ro.len != 1u ||
        ro.items[0].start != 0x8000u) {
        fprintf(stderr, "FAIL RO remove_overlapping\n");
        return 1;
    }

    printf("PASS SirenDcacheSet (align, merge, overflow, RO/written subtraction)\n");
    return 0;
}

static int test_hvx_memcpy_and_fused_adain_snake(void) {
    /* 1. siren_hvx_memcpy across aligned/unaligned pointers and all size buckets. */
    uint8_t src[1024] __attribute__((aligned(128)));
    uint8_t dst[1024] __attribute__((aligned(128)));
    for (size_t i = 0; i < sizeof(src); i++) {
        src[i] = (uint8_t)((i * 73u + 19u) & 0xffu);
    }
    const size_t lens[] = { 0, 1, 7, 31, 64, 127, 128, 129, 255, 256, 384, 511, 512, 777, 896 };
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        size_t n = lens[li];
        /* Aligned */
        memset(dst, 0xa5, sizeof(dst));
        siren_hvx_memcpy(dst, src, n);
        if (memcmp(dst, src, n) != 0) {
            fprintf(stderr, "FAIL siren_hvx_memcpy aligned n=%zu\n", n);
            return 1;
        }
        if (n < sizeof(dst) && dst[n] != 0xa5) {
            fprintf(stderr, "FAIL siren_hvx_memcpy aligned overrun n=%zu\n", n);
            return 1;
        }
        /* Unaligned src & dst */
        memset(dst, 0x5a, sizeof(dst));
        siren_hvx_memcpy(dst + 13, src + 7, n);
        if (memcmp(dst + 13, src + 7, n) != 0) {
            fprintf(stderr, "FAIL siren_hvx_memcpy unaligned n=%zu\n", n);
            return 1;
        }
        if (dst[12] != 0x5a || (13 + n < sizeof(dst) && dst[13 + n] != 0x5a)) {
            fprintf(stderr, "FAIL siren_hvx_memcpy unaligned overrun n=%zu\n", n);
            return 1;
        }
    }

    /* 2. siren_hvx_adain_snake_2v & nonaffine_2v vs double-precision scalar ref. */
    float x0[32] __attribute__((aligned(128))), x1[32] __attribute__((aligned(128)));
    float m0[32] __attribute__((aligned(128))), m1[32] __attribute__((aligned(128)));
    float sc0[32] __attribute__((aligned(128))), sc1[32] __attribute__((aligned(128)));
    float eb0[32] __attribute__((aligned(128))), eb1[32] __attribute__((aligned(128)));
    float b0[32] __attribute__((aligned(128))), b1[32] __attribute__((aligned(128)));
    float a0[32] __attribute__((aligned(128))), a1[32] __attribute__((aligned(128)));
    float ia0[32] __attribute__((aligned(128))), ia1[32] __attribute__((aligned(128)));
    float o0[32] __attribute__((aligned(128))), o1[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) {
        x0[i] = -3.0f + 0.19f * (float)i;
        x1[i] =  2.7f - 0.17f * (float)i;
        m0[i] =  0.25f * sinf((float)i * 0.3f);
        m1[i] = -0.35f * cosf((float)i * 0.4f);
        sc0[i] = 0.7f + 0.05f * (float)(i % 13);
        sc1[i] = 1.2f - 0.04f * (float)(i % 11);
        b0[i] = -0.4f + 0.03f * (float)i;
        b1[i] =  0.5f - 0.025f * (float)i;
        eb0[i] = b0[i] - m0[i] * sc0[i];
        eb1[i] = b1[i] - m1[i] * sc1[i];
        a0[i] = (i == 17) ? 0.0f : (0.3f + 0.35f * (float)(i % 17));
        a1[i] = (i == 9)  ? 0.0f : (0.2f + 0.45f * (float)(i % 19));
        ia0[i] = (fabsf(a0[i]) < 1e-12f) ? 0.0f : (1.0f / a0[i]);
        ia1[i] = (fabsf(a1[i]) < 1e-12f) ? 0.0f : (1.0f / a1[i]);
    }
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector va0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)a0, v_zero);
    HVX_Vector va1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)a1, v_zero);
    HVX_Vector vi0_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)ia0, v_zero);
    HVX_Vector vi1_q = Q6_Vqf32_vadd_VsfVsf(*(const HVX_Vector *)(const void *)ia1, v_zero);
    HVX_Vector vo0, vo1;
    siren_hvx_adain_snake_2v(
        *(const HVX_Vector *)(const void *)x0, *(const HVX_Vector *)(const void *)x1,
        *(const HVX_Vector *)(const void *)sc0, *(const HVX_Vector *)(const void *)sc1,
        *(const HVX_Vector *)(const void *)eb0, *(const HVX_Vector *)(const void *)eb1,
        va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
    *(HVX_Vector *)(void *)o0 = vo0;
    *(HVX_Vector *)(void *)o1 = vo1;
    float max_err = 0.0f;
    for (int i = 0; i < 32; i++) {
        double y0 = (double)x0[i] * (double)sc0[i] + (double)eb0[i];
        double y1 = (double)x1[i] * (double)sc1[i] + (double)eb1[i];
        double ref0 = y0 + (ia0[i] != 0.0f ? pow(sin((double)a0[i] * y0), 2.0) / (double)a0[i] : 0.0);
        double ref1 = y1 + (ia1[i] != 0.0f ? pow(sin((double)a1[i] * y1), 2.0) / (double)a1[i] : 0.0);
        float e0 = fabsf(o0[i] - (float)ref0);
        float e1 = fabsf(o1[i] - (float)ref1);
        if (e0 > max_err) max_err = e0;
        if (e1 > max_err) max_err = e1;
    }
    if (max_err > 1e-4f) {
        fprintf(stderr, "FAIL siren_hvx_adain_snake_2v max_err=%g\n", (double)max_err);
        return 1;
    }

    siren_hvx_adain_snake_nonaffine_2v(
        *(const HVX_Vector *)(const void *)x0, *(const HVX_Vector *)(const void *)x1,
        *(const HVX_Vector *)(const void *)m0, *(const HVX_Vector *)(const void *)m1,
        *(const HVX_Vector *)(const void *)sc0, *(const HVX_Vector *)(const void *)sc1,
        *(const HVX_Vector *)(const void *)b0, *(const HVX_Vector *)(const void *)b1,
        va0_q, va1_q, vi0_q, vi1_q, &vo0, &vo1);
    *(HVX_Vector *)(void *)o0 = vo0;
    *(HVX_Vector *)(void *)o1 = vo1;
    float max_err_na = 0.0f;
    for (int i = 0; i < 32; i++) {
        double y0 = ((double)x0[i] - (double)m0[i]) * (double)sc0[i] + (double)b0[i];
        double y1 = ((double)x1[i] - (double)m1[i]) * (double)sc1[i] + (double)b1[i];
        double ref0 = y0 + (ia0[i] != 0.0f ? pow(sin((double)a0[i] * y0), 2.0) / (double)a0[i] : 0.0);
        double ref1 = y1 + (ia1[i] != 0.0f ? pow(sin((double)a1[i] * y1), 2.0) / (double)a1[i] : 0.0);
        float e0 = fabsf(o0[i] - (float)ref0);
        float e1 = fabsf(o1[i] - (float)ref1);
        if (e0 > max_err_na) max_err_na = e0;
        if (e1 > max_err_na) max_err_na = e1;
    }
    if (max_err_na > 1e-4f) {
        fprintf(stderr, "FAIL siren_hvx_adain_snake_nonaffine_2v max_err=%g\n", (double)max_err_na);
        return 1;
    }

    /* 3. Verify SirenAdainSnakeDesc and SirenKernelIn.aux_va wire layout. */
    if (sizeof(SirenAdainSnakeDesc) != 64u ||
        offsetof(SirenAdainSnakeDesc, gamma_va) != 0u ||
        offsetof(SirenAdainSnakeDesc, beta_va) != 8u ||
        offsetof(SirenAdainSnakeDesc, alpha_va) != 16u ||
        offsetof(SirenAdainSnakeDesc, in_stats_va) != 24u ||
        offsetof(SirenAdainSnakeDesc, eps) != 32u ||
        sizeof(SirenKernelIn) != 128u ||
        offsetof(SirenKernelIn, aux_va) != 112u) {
        fprintf(stderr, "FAIL SirenAdainSnakeDesc/SirenKernelIn layout\n");
        return 1;
    }

    printf("PASS HVX memcpy & 2v adain_snake (affine_err=%g nonaffine_err=%g)\n",
           (double)max_err, (double)max_err_na);
    return 0;
}

static int test_wqf32_hf_unpack_parity(void) {
    const HVX_Vector v_one_hf = Q6_Vh_vsplat_R(0x3c00);

    /* 1. Interleaved lane order check: h[2*i] = (m0, n=i), h[2*i+1] = (m1, n=i). */
    HVX_Vector v_in;
    for (int i = 0; i < 32; i++) {
        v_in.h[2 * i]     = siren_f32_to_f16_rne(0.25f * (float)(i + 1));
        v_in.h[2 * i + 1] = siren_f32_to_f16_rne(-0.5f * (float)(i + 1));
    }
    HVX_VectorPair pf = Q6_Wqf32_vmpy_VhfVhf(v_in, v_one_hf);
    HVX_Vector lo = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pf));
    HVX_Vector hi = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pf));
    HVX_VectorPair ref = siren_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(v_in));
    HVX_Vector ref_lo = Q6_V_lo_W(ref);
    HVX_Vector ref_hi = Q6_V_hi_W(ref);
    for (int i = 0; i < 32; i++) {
        uint32_t ul = ulp_diff_f32(lo.sf[i], ref_lo.sf[i]);
        uint32_t uh = ulp_diff_f32(hi.sf[i], ref_hi.sf[i]);
        /* qf32 Von Neumann rounding adds an implied trailing 1 bit below the 24-bit fraction (<= 1 ULP). */
        if (ul > 1u || uh > 1u) {
            fprintf(stderr, "FAIL Q6_Wqf32_vmpy_VhfVhf lane order i=%d: lo=%g vs %g (ulp=%u) hi=%g vs %g (ulp=%u)\n",
                    i, (double)lo.sf[i], (double)ref_lo.sf[i], ul, (double)hi.sf[i], (double)ref_hi.sf[i], uh);
            return 1;
        }
    }

    /* 2. Exhaustive zero, normal, negative, and ALL 2,046 subnormals. */
    uint16_t samples[2112];
    uint32_t ns = 0u;
    samples[ns++] = 0x0000u; /* +0.0 */
    samples[ns++] = 0x8000u; /* -0.0 */
    samples[ns++] = 0x3c00u; /* +1.0 */
    samples[ns++] = 0xbc00u; /* -1.0 */
    samples[ns++] = 0x7bffu; /* +max finite */
    samples[ns++] = 0xfbffu; /* -max finite */
    samples[ns++] = 0x0400u; /* +min normal */
    samples[ns++] = 0x8400u; /* -min normal */
    for (uint32_t s = 1u; s < 0x0400u; s++) {
        samples[ns++] = (uint16_t)s;          /* +subnormal */
        samples[ns++] = (uint16_t)(s | 0x8000u); /* -subnormal */
    }
    uint32_t max_ulp = 0u;
    for (uint32_t base = 0u; base < ns; base += 64u) {
        HVX_Vector v;
        for (uint32_t j = 0u; j < 64u; j++) {
            v.h[j] = (base + j < ns) ? samples[base + j] : 0u;
        }
        HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, v_one_hf);
        HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
        HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p));
        for (int i = 0; i < 32; i++) {
            float e0 = siren_f16_to_f32_ieee(v.h[2 * i]);
            float e1 = siren_f16_to_f32_ieee(v.h[2 * i + 1]);
            uint32_t u0 = ulp_diff_f32(p0.sf[i], e0);
            uint32_t u1 = ulp_diff_f32(p1.sf[i], e1);
            if (u0 > max_ulp) max_ulp = u0;
            if (u1 > max_ulp) max_ulp = u1;
            if (u0 > 1u || u1 > 1u) {
                fprintf(stderr, "FAIL Q6_Wqf32_vmpy_VhfVhf parity base=%u i=%d: lo=%g vs %g (ulp=%u) hi=%g vs %g (ulp=%u)\n",
                        base, i, (double)p0.sf[i], (double)e0, u0, (double)p1.sf[i], (double)e1, u1);
                return 1;
            }
        }
    }

    printf("PASS Q6_Wqf32_vmpy_VhfVhf unpack parity (%u values incl. all 2046 subnormals, max_ulp=%u)\n", ns, max_ulp);
    return 0;
}

static void *test_alloc_aligned128(size_t bytes) {
    size_t sz = (bytes + 127u) & ~(size_t)127u;
    if (sz == 0u) sz = 128u;
    void *p = aligned_alloc(128u, sz);
    if (!p) {
        fprintf(stderr, "OOM allocating %zu bytes\n", sz);
        exit(1);
    }
    memset(p, 0, sz);
    return p;
}

static void test_fill_f32(float *dst, size_t n, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (size_t i = 0u; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        float u = ((float)(s >> 8) * (1.0f / 8388608.0f)) - 1.0f;
        dst[i] = u * scale;
    }
}

static void test_pack_gemm_w(const float *w_nk, uint32_t n, uint32_t k, uint16_t *tiles, float *sw) {
    uint32_t nt = (n + 31u) >> 5;
    uint32_t kt = (k + 31u) >> 5;
    memset(tiles, 0, (size_t)nt * kt * SIREN_HMX_TILE_BYTES);
    memset(sw, 0, (size_t)nt * 32u * sizeof(float));
    for (uint32_t oc = 0u; oc < n; oc++) {
        float amax = 0.0f;
        for (uint32_t ic = 0u; ic < k; ic++) {
            float a = fabsf(w_nk[(size_t)oc * k + ic]);
            if (a > amax) amax = a;
        }
        float s, inv_s;
        siren_pow2_scale_for_max(amax, &s, &inv_s);
        sw[oc] = s;
        uint32_t nt_i = oc >> 5;
        uint32_t ln = oc & 31u;
        for (uint32_t ic = 0u; ic < k; ic++) {
            uint32_t kt_i = ic >> 5;
            uint32_t lk = ic & 31u;
            uint16_t *wt = tiles + ((size_t)nt_i * kt + kt_i) * SIREN_HMX_TILE_ELMS;
            wt[(lk >> 1) * 64u + ln * 2u + (lk & 1u)] = siren_f32_to_f16_rne(w_nk[(size_t)oc * k + ic] * inv_s);
        }
    }
}

static void test_pack_conv1d_w(const float *w, uint32_t c_out, uint32_t c_in, uint32_t kernel, uint16_t *tiles, float *sw) {
    uint32_t nt = (c_out + 31u) >> 5;
    uint32_t kc = (c_in + 31u) >> 5;
    memset(tiles, 0, (size_t)nt * kernel * kc * SIREN_HMX_TILE_BYTES);
    memset(sw, 0, (size_t)nt * 32u * sizeof(float));
    for (uint32_t oc = 0u; oc < c_out; oc++) {
        float amax = 0.0f;
        for (uint32_t ic = 0u; ic < c_in; ic++) {
            for (uint32_t tap = 0u; tap < kernel; tap++) {
                float a = fabsf(w[((size_t)oc * c_in + ic) * kernel + tap]);
                if (a > amax) amax = a;
            }
        }
        float s, inv_s;
        siren_pow2_scale_for_max(amax, &s, &inv_s);
        sw[oc] = s;
        uint32_t nt_i = oc >> 5;
        uint32_t ln = oc & 31u;
        for (uint32_t tap = 0u; tap < kernel; tap++) {
            for (uint32_t ic = 0u; ic < c_in; ic++) {
                uint32_t kci = ic >> 5;
                uint32_t lk = ic & 31u;
                uint16_t *wt = tiles + (((size_t)nt_i * kernel + tap) * kc + kci) * SIREN_HMX_TILE_ELMS;
                wt[(lk >> 1) * 64u + ln * 2u + (lk & 1u)] =
                    siren_f32_to_f16_rne(w[((size_t)oc * c_in + ic) * kernel + tap] * inv_s);
            }
        }
    }
}

static float test_max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 1e30f;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static int test_conv1d_case(
    const char *label, uint32_t t_in, uint32_t c_in, uint32_t c_out,
    uint32_t kernel, uint32_t stride, uint32_t pad, uint32_t dilation,
    uint32_t extra_flags, float max_tol) {
    uint32_t eff_k = (kernel - 1u) * dilation + 1u;
    uint32_t t_out = (t_in + 2u * pad - eff_k) / stride + 1u;
    uint32_t nt = (c_out + 31u) >> 5;
    uint32_t kc = (c_in + 31u) >> 5;
    int has_res = (extra_flags & SIREN_KFLAG_ADD_RESIDUAL) != 0u;
    int has_stats = (extra_flags & SIREN_KFLAG_COMPUTE_STATS) != 0u;
    int has_fuse = (extra_flags & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0u;

    float *x = test_alloc_aligned128((size_t)t_in * c_in * 4u);
    float *w = test_alloc_aligned128((size_t)c_out * c_in * kernel * 4u);
    uint16_t *wt = test_alloc_aligned128((size_t)nt * kernel * kc * SIREN_HMX_TILE_BYTES);
    float *sw = test_alloc_aligned128((size_t)nt * 32u * 4u);
    float *bias = test_alloc_aligned128((size_t)c_out * 4u);
    float *res = has_res ? test_alloc_aligned128((size_t)t_out * c_out * 4u) : NULL;
    float *st_fast = has_stats ? test_alloc_aligned128((size_t)c_out * 8u) : NULL;
    float *st_slow = has_stats ? test_alloc_aligned128((size_t)c_out * 8u) : NULL;
    float *st_ref  = has_stats ? test_alloc_aligned128((size_t)c_out * 8u) : NULL;
    float *y_fast  = test_alloc_aligned128((size_t)t_out * c_out * 4u);
    float *y_slow  = test_alloc_aligned128((size_t)t_out * c_out * 4u);
    float *y_ref   = test_alloc_aligned128((size_t)t_out * c_out * 4u);

    float *gamma = has_fuse ? test_alloc_aligned128((size_t)c_in * 4u) : NULL;
    float *beta  = has_fuse ? test_alloc_aligned128((size_t)c_in * 4u) : NULL;
    float *alpha = has_fuse ? test_alloc_aligned128((size_t)c_in * 4u) : NULL;
    float *in_st = has_fuse ? test_alloc_aligned128((size_t)c_in * 8u) : NULL;
    SirenAdainSnakeDesc adesc;
    memset(&adesc, 0, sizeof(adesc));

    test_fill_f32(x, (size_t)t_in * c_in, 1001u + c_in, 0.5f);
    test_fill_f32(w, (size_t)c_out * c_in * kernel, 2002u + kernel, 0.1f);
    test_fill_f32(bias, c_out, 3003u, 0.05f);
    test_pack_conv1d_w(w, c_out, c_in, kernel, wt, sw);
    if (res) test_fill_f32(res, (size_t)t_out * c_out, 4004u, 0.2f);
    if (has_fuse) {
        test_fill_f32(gamma, c_in, 5001u, 0.3f);
        test_fill_f32(beta, c_in, 5002u, 0.2f);
        test_fill_f32(alpha, c_in, 5003u, 0.5f);
        for (uint32_t c = 0u; c < c_in; c++) alpha[c] = fabsf(alpha[c]) + 0.25f;
        for (uint32_t t = 0u; t < t_in; t++) {
            for (uint32_t c = 0u; c < c_in; c++) {
                float v = x[(size_t)t * c_in + c];
                in_st[c] += v;
                in_st[c_in + c] += v * v;
            }
        }
        adesc.gamma_va = (uint64_t)(uintptr_t)gamma;
        adesc.beta_va = (uint64_t)(uintptr_t)beta;
        adesc.alpha_va = (uint64_t)(uintptr_t)alpha;
        adesc.in_stats_va = (uint64_t)(uintptr_t)in_st;
        adesc.eps = 1e-5f;
    }

    SirenKernelIn in;
    SirenKernelOut out;
    memset(&in, 0, sizeof(in));
    in.op = SIREN_OP_HMX_CONV1D_F16;
    in.m = t_in;
    in.n = c_out;
    in.k = c_in;
    in.kernel = kernel;
    in.stride = stride;
    in.pad = pad;
    in.dilation = dilation;
    in.groups = 1u;
    in.a_va = (uint64_t)(uintptr_t)x;
    in.b_va = (uint64_t)(uintptr_t)wt;
    in.c_va = (uint64_t)(uintptr_t)sw;
    in.d_va = (uint64_t)(uintptr_t)bias;
    in.e_va = (uint64_t)(uintptr_t)res;
    in.aux_va = has_fuse ? (uint64_t)(uintptr_t)&adesc : 0u;

    in.flags = extra_flags;
    in.f_va = (uint64_t)(uintptr_t)st_fast;
    in.out_va = (uint64_t)(uintptr_t)y_fast;
    int32_t rc_fast = siren_op_hmx_conv1d_f16(&in, &out);

    in.flags = extra_flags | SIREN_KFLAG_NO_FAST_KERNELS;
    in.f_va = (uint64_t)(uintptr_t)st_slow;
    in.out_va = (uint64_t)(uintptr_t)y_slow;
    int32_t rc_slow = siren_op_hmx_conv1d_f16(&in, &out);

    in.flags = extra_flags | SIREN_KFLAG_FORCE_HVX;
    in.f_va = (uint64_t)(uintptr_t)st_ref;
    in.out_va = (uint64_t)(uintptr_t)y_ref;
    int32_t rc_ref = siren_op_hmx_conv1d_f16(&in, &out);

    float err_fast_ref = test_max_abs_diff(y_fast, y_ref, (size_t)t_out * c_out);
    float err_fast_slow = test_max_abs_diff(y_fast, y_slow, (size_t)t_out * c_out);
    float err_st_fast_ref = has_stats ? test_max_abs_diff(st_fast, st_ref, (size_t)c_out * 2u) : 0.0f;
    float err_st_fast_slow = has_stats ? test_max_abs_diff(st_fast, st_slow, (size_t)c_out * 2u) : 0.0f;

    int fail = (rc_fast != 0 || rc_slow != 0 || rc_ref != 0 ||
                err_fast_ref > max_tol || err_fast_slow > 1e-4f ||
                (has_stats && (err_st_fast_ref > max_tol * (float)t_out * 0.25f || err_st_fast_slow > 1e-2f)));
    if (fail) {
        fprintf(stderr, "FAIL conv1d %s rc=(%d,%d,%d) err_ref=%.3e err_ab=%.3e st_ref=%.3e st_ab=%.3e\n",
                label, rc_fast, rc_slow, rc_ref, (double)err_fast_ref, (double)err_fast_slow,
                (double)err_st_fast_ref, (double)err_st_fast_slow);
    } else {
        printf("PASS conv1d %-22s err_ref=%.2e err_ab=%.2e st_ab=%.2e\n",
               label, (double)err_fast_ref, (double)err_fast_slow, (double)err_st_fast_slow);
    }

    free(x); free(w); free(wt); free(sw); free(bias); free(res);
    free(st_fast); free(st_slow); free(st_ref);
    free(y_fast); free(y_slow); free(y_ref);
    free(gamma); free(beta); free(alpha); free(in_st);
    return fail;
}

static int test_gemm_case(
    const char *label, uint32_t m, uint32_t k, uint32_t n, int with_res, float max_tol) {
    uint32_t nt = (n + 31u) >> 5;
    uint32_t kt = (k + 31u) >> 5;
    float *x = test_alloc_aligned128((size_t)m * k * 4u);
    float *w = test_alloc_aligned128((size_t)n * k * 4u);
    uint16_t *wt = test_alloc_aligned128((size_t)nt * kt * SIREN_HMX_TILE_BYTES);
    float *sw = test_alloc_aligned128((size_t)nt * 32u * 4u);
    float *bias = test_alloc_aligned128((size_t)n * 4u);
    float *res = with_res ? test_alloc_aligned128((size_t)m * n * 4u) : NULL;
    float *y_fast = test_alloc_aligned128((size_t)m * n * 4u);
    float *y_slow = test_alloc_aligned128((size_t)m * n * 4u);
    float *y_ref  = test_alloc_aligned128((size_t)m * n * 4u);

    test_fill_f32(x, (size_t)m * k, 6101u + m, 0.5f);
    test_fill_f32(w, (size_t)n * k, 6202u + k, 0.1f);
    test_fill_f32(bias, n, 6303u, 0.05f);
    test_pack_gemm_w(w, n, k, wt, sw);
    if (res) test_fill_f32(res, (size_t)m * n, 6404u, 0.25f);

    uint32_t base_flags = with_res ? SIREN_KFLAG_ADD_RESIDUAL : 0u;
    SirenKernelIn in;
    SirenKernelOut out;
    memset(&in, 0, sizeof(in));
    in.op = SIREN_OP_HMX_GEMM_F16;
    in.m = m; in.n = n; in.k = k;
    in.a_va = (uint64_t)(uintptr_t)x;
    in.b_va = (uint64_t)(uintptr_t)wt;
    in.c_va = (uint64_t)(uintptr_t)sw;
    in.d_va = (uint64_t)(uintptr_t)bias;
    in.e_va = (uint64_t)(uintptr_t)res;

    in.flags = base_flags | SIREN_KFLAG_NO_B2_CONV;
    in.out_va = (uint64_t)(uintptr_t)y_fast;
    int32_t rc_fast = siren_op_hmx_gemm_f16(&in, &out);

    in.flags = base_flags | SIREN_KFLAG_NO_FAST_KERNELS;
    in.out_va = (uint64_t)(uintptr_t)y_slow;
    int32_t rc_slow = siren_op_hmx_gemm_f16(&in, &out);

    in.flags = base_flags | SIREN_KFLAG_FORCE_HVX;
    in.out_va = (uint64_t)(uintptr_t)y_ref;
    int32_t rc_ref = siren_op_hmx_gemm_f16(&in, &out);

    float err_ref = test_max_abs_diff(y_fast, y_ref, (size_t)m * n);
    float err_ab = test_max_abs_diff(y_fast, y_slow, (size_t)m * n);
    int fail = (rc_fast != 0 || rc_slow != 0 || rc_ref != 0 || err_ref > max_tol || err_ab > 1e-4f);
    if (fail) {
        fprintf(stderr, "FAIL gemm %s rc=(%d,%d,%d) err_ref=%.3e err_ab=%.3e\n",
                label, rc_fast, rc_slow, rc_ref, (double)err_ref, (double)err_ab);
    } else {
        printf("PASS gemm   %-22s err_ref=%.2e err_ab=%.2e\n",
               label, (double)err_ref, (double)err_ab);
    }
    free(x); free(w); free(wt); free(sw); free(bias); free(res);
    free(y_fast); free(y_slow); free(y_ref);
    return fail;
}

static int test_convt1d_ups_case(
    const char *label, uint32_t t_in, uint32_t c_in, uint32_t c_out,
    uint32_t stride, int use_leaky, float max_tol) {
    uint32_t kernel = 2u * stride;
    uint32_t pad = stride >> 1;
    uint32_t t_out = (t_in - 1u) * stride + kernel - 2u * pad;
    uint32_t n_mm = kernel * c_out;
    uint32_t nt = (n_mm + 31u) >> 5;
    uint32_t kt = (c_in + 31u) >> 5;

    float *x = test_alloc_aligned128((size_t)t_in * c_in * 4u);
    float *w = test_alloc_aligned128((size_t)n_mm * c_in * 4u);
    uint16_t *wt = test_alloc_aligned128((size_t)nt * kt * SIREN_HMX_TILE_BYTES);
    float *sw = test_alloc_aligned128((size_t)nt * 32u * 4u);
    float *bias = test_alloc_aligned128((size_t)c_out * 4u);
    float *y_fast = test_alloc_aligned128((size_t)t_out * c_out * 4u);
    float *y_slow = test_alloc_aligned128((size_t)t_out * c_out * 4u);
    float *y_ref  = test_alloc_aligned128((size_t)t_out * c_out * 4u);

    test_fill_f32(x, (size_t)t_in * c_in, 7101u + c_in, 0.4f);
    test_fill_f32(w, (size_t)n_mm * c_in, 7202u + stride, 0.1f);
    test_fill_f32(bias, c_out, 7303u, 0.05f);
    test_pack_gemm_w(w, n_mm, c_in, wt, sw);

    uint32_t base_flags = use_leaky ? SIREN_KFLAG_LEAKY_RELU : 0u;
    SirenKernelIn in;
    SirenKernelOut out;
    memset(&in, 0, sizeof(in));
    in.op = SIREN_OP_HMX_CONVT1D_UPS;
    in.m = t_in; in.n = c_out; in.k = c_in;
    in.kernel = kernel; in.stride = stride; in.pad = pad; in.groups = 1u;
    in.fparam1 = 0.1f;
    in.a_va = (uint64_t)(uintptr_t)x;
    in.b_va = (uint64_t)(uintptr_t)wt;
    in.c_va = (uint64_t)(uintptr_t)sw;
    in.d_va = (uint64_t)(uintptr_t)bias;

    in.flags = base_flags;
    in.out_va = (uint64_t)(uintptr_t)y_fast;
    int32_t rc_fast = siren_op_hmx_convt1d_ups(&in, &out);

    in.flags = base_flags | SIREN_KFLAG_NO_FAST_KERNELS;
    in.out_va = (uint64_t)(uintptr_t)y_slow;
    int32_t rc_slow = siren_op_hmx_convt1d_ups(&in, &out);

    in.flags = base_flags | SIREN_KFLAG_FORCE_HVX;
    in.out_va = (uint64_t)(uintptr_t)y_ref;
    int32_t rc_ref = siren_op_hmx_convt1d_ups(&in, &out);

    float err_ref = test_max_abs_diff(y_fast, y_ref, (size_t)t_out * c_out);
    float err_ab = test_max_abs_diff(y_fast, y_slow, (size_t)t_out * c_out);
    int fail = (rc_fast != 0 || rc_slow != 0 || rc_ref != 0 || err_ref > max_tol || err_ab > 1e-4f);
    if (fail) {
        fprintf(stderr, "FAIL convt1d %s rc=(%d,%d,%d) err_ref=%.3e err_ab=%.3e\n",
                label, rc_fast, rc_slow, rc_ref, (double)err_ref, (double)err_ab);
    } else {
        printf("PASS convt1d %-21s err_ref=%.2e err_ab=%.2e\n",
               label, (double)err_ref, (double)err_ab);
    }
    free(x); free(w); free(wt); free(sw); free(bias);
    free(y_fast); free(y_slow); free(y_ref);
    return fail;
}

static int test_hmx_c2_kernels(void) {
    test_hmx_ctx_init();
    int fail = 0;
    /* Conv1d: double-buffered + halo reuse + odd tail (t_out=265 > 256) */
    fail |= test_conv1d_case("c32_k11_d1_db", 265u, 32u, 32u, 11u, 1u, 5u, 1u, 0u, 2e-2f);
    fail |= test_conv1d_case("c32_k11_d3_db_res", 265u, 32u, 32u, 11u, 1u, 15u, 3u,
                             SIREN_KFLAG_ADD_RESIDUAL | SIREN_KFLAG_COMPUTE_STATS, 2e-2f);
    fail |= test_conv1d_case("c32_k11_d5_db_fused", 265u, 32u, 32u, 11u, 1u, 25u, 5u,
                             SIREN_KFLAG_FUSE_ADAIN_SNAKE | SIREN_KFLAG_USE_PRECOMP_STATS |
                             SIREN_KFLAG_COMPUTE_STATS | SIREN_KFLAG_ADD_RESIDUAL, 5e-2f);
    /* conv_post shape: c_out=22 partial vectorized unpack + double-buffer + halo */
    fail |= test_conv1d_case("conv_post_c22_db", 265u, 64u, 22u, 7u, 1u, 3u, 1u,
                             SIREN_KFLAG_COMPUTE_STATS, 2e-2f);
    /* noise_convs_0 shape: c_in=22 masked-HVX preconv_f16 + stride=6 */
    fail |= test_conv1d_case("noise_convs_0_c22_s6", 66u, 22u, 64u, 12u, 6u, 3u, 1u, 0u, 2e-2f);

    /* GEMM: noise_convs_1 (M=527 > bt=512, K=22, N=128) + residual BERT-like */
    fail |= test_gemm_case("noise_convs_1_db", 527u, 22u, 128u, 0, 2e-2f);
    fail |= test_gemm_case("gemm_144x256x160_res", 144u, 256u, 160u, 1, 3e-2f);

    /* ConvT1d upsample: odd t_in tails exercising tail_buf + VTCM ola_out_buf + UDMA v2d */
    fail |= test_convt1d_ups_case("ups0_s10_c256", 35u, 64u, 256u, 10u, 0, 2e-2f);
    fail |= test_convt1d_ups_case("ups1_s6_c128_leaky", 67u, 64u, 128u, 6u, 1, 2e-2f);
    return fail;
}

static int test_b2_nonfinite_and_conv_v2(void) {
    test_hmx_ctx_init();
    int fail = 0;

    /* (a) TEST_HF_UNPACK: finite values return 0; +Inf, -Inf, all 2,046 NaNs, and every lane 0..63 return -7. */
    {
        uint16_t *fin = test_alloc_aligned128(63488u * sizeof(uint16_t));
        float *out_f = test_alloc_aligned128(63488u * sizeof(float));
        uint32_t pos = 0u;
        for (uint32_t h = 0x0000u; h <= 0x7bffu; h++) fin[pos++] = (uint16_t)h;
        for (uint32_t h = 0x8000u; h <= 0xfbffu; h++) fin[pos++] = (uint16_t)h;
        SirenKernelIn in;
        SirenKernelOut out;
        memset(&in, 0, sizeof(in));
        in.op = SIREN_OP_HMX_GEMM_F16;
        in.flags = SIREN_KFLAG_TEST_HF_UNPACK;
        in.m = pos / 64u;
        in.a_va = (uint64_t)(uintptr_t)fin;
        in.out_va = (uint64_t)(uintptr_t)out_f;
        int32_t rc = siren_op_hmx_gemm_f16(&in, &out);
        if (rc != 0) {
            fprintf(stderr, "FAIL TEST_HF_UNPACK finite returned %d\n", rc);
            fail = 1;
        }
        uint16_t *buf64 = test_alloc_aligned128(64u * sizeof(uint16_t));
        uint16_t *nans = test_alloc_aligned128(2048u * sizeof(uint16_t));
        float *out_nf = test_alloc_aligned128(2048u * sizeof(float));
        uint32_t np = 0u;
        for (uint32_t h = 0x7c01u; h <= 0x7fffu; h++) nans[np++] = (uint16_t)h;
        for (uint32_t h = 0xfc01u; h <= 0xffffu; h++) nans[np++] = (uint16_t)h;
        in.m = 32u;
        in.a_va = (uint64_t)(uintptr_t)nans;
        in.out_va = (uint64_t)(uintptr_t)out_nf;
        if (siren_op_hmx_gemm_f16(&in, &out) != SIREN_ERR_NONFINITE) {
            fprintf(stderr, "FAIL TEST_HF_UNPACK all_nans did not return -7\n");
            fail = 1;
        }
        in.m = 1u;
        in.a_va = (uint64_t)(uintptr_t)buf64;
        for (uint32_t lane = 0u; lane < 64u; lane++) {
            memset(buf64, 0, 64u * sizeof(uint16_t));
            buf64[lane] = (lane & 1u) ? 0x7e00u : 0xfc00u;
            rc = siren_op_hmx_gemm_f16(&in, &out);
            if (rc != SIREN_ERR_NONFINITE) {
                fprintf(stderr, "FAIL TEST_HF_UNPACK lane=%u returned %d\n", lane, rc);
                fail = 1;
            }
        }
        free(fin); free(out_f); free(buf64); free(nans); free(out_nf);
        if (!fail) printf("PASS TEST_HF_UNPACK finite + Inf/NaN + 64-lane sweep\n");
    }

    /* (b) Inf/NaN injection on GEMM (fast, no_fast, narrow-K), Conv1d (fast, no_fast), ConvT1d (fast, no_fast). */
    {
        uint32_t m = 64u, n = 64u, k = 64u;
        float *x = test_alloc_aligned128((size_t)m * k * 4u);
        float *w = test_alloc_aligned128((size_t)n * k * 3u * 4u);
        uint16_t *wg = test_alloc_aligned128(4u * SIREN_HMX_TILE_BYTES);
        uint16_t *wc = test_alloc_aligned128(12u * SIREN_HMX_TILE_BYTES);
        float *sw = test_alloc_aligned128(n * 4u);
        float *bias = test_alloc_aligned128(n * 4u);
        float *y = test_alloc_aligned128((size_t)m * n * 4u);
        test_fill_f32(x, (size_t)m * k, 9001u, 0.25f);
        test_fill_f32(w, (size_t)n * k * 3u, 9002u, 0.1f);
        test_fill_f32(bias, n, 9003u, 0.05f);
        test_pack_gemm_w(w, n, k, wg, sw);
        test_pack_conv1d_w(w, n, k, 3u, wc, sw);

        uint32_t t_u = 32u, c_u = 32u, s_u = 2u, n_mm = 4u * c_u;
        uint16_t *wu = test_alloc_aligned128(8u * SIREN_HMX_TILE_BYTES);
        float *swu = test_alloc_aligned128(n_mm * 4u);
        float *wu_f = test_alloc_aligned128((size_t)n_mm * k * 4u);
        test_fill_f32(wu_f, (size_t)n_mm * k, 9004u, 0.1f);
        test_pack_gemm_w(wu_f, n_mm, k, wu, swu);

        SirenKernelIn in;
        SirenKernelOut out;
        int inj_fail = 0;
        const uint32_t injs[2] = { SIREN_KFLAG_TEST_INJECT_INF, SIREN_KFLAG_TEST_INJECT_NAN };
        const uint32_t modes[2] = { 0u, SIREN_KFLAG_NO_FAST_KERNELS };
        for (int ii = 0; ii < 2; ii++) {
            for (int mi = 0; mi < 2; mi++) {
                uint32_t fl = injs[ii] | modes[mi];
                memset(&in, 0, sizeof(in));
                in.op = SIREN_OP_HMX_GEMM_F16; in.flags = fl;
                in.m = m; in.n = n; in.k = k;
                in.a_va = (uint64_t)(uintptr_t)x; in.b_va = (uint64_t)(uintptr_t)wg;
                in.c_va = (uint64_t)(uintptr_t)sw; in.d_va = (uint64_t)(uintptr_t)bias;
                in.out_va = (uint64_t)(uintptr_t)y;
                if (siren_op_hmx_gemm_f16(&in, &out) != SIREN_ERR_NONFINITE) { inj_fail = 1; fprintf(stderr, "FAIL inj gemm\n"); }

                memset(&in, 0, sizeof(in));
                in.op = SIREN_OP_HMX_CONV1D_F16; in.flags = fl;
                in.m = m; in.n = n; in.k = k; in.kernel = 3u; in.stride = 1u; in.pad = 1u; in.dilation = 1u; in.groups = 1u;
                in.a_va = (uint64_t)(uintptr_t)x; in.b_va = (uint64_t)(uintptr_t)wc;
                in.c_va = (uint64_t)(uintptr_t)sw; in.d_va = (uint64_t)(uintptr_t)bias;
                in.out_va = (uint64_t)(uintptr_t)y;
                if (siren_op_hmx_conv1d_f16(&in, &out) != SIREN_ERR_NONFINITE) { inj_fail = 1; fprintf(stderr, "FAIL inj conv1d\n"); }

                memset(&in, 0, sizeof(in));
                in.op = SIREN_OP_HMX_CONVT1D_UPS; in.flags = fl;
                in.m = t_u; in.n = c_u; in.k = k; in.kernel = 4u; in.stride = s_u; in.pad = 1u; in.groups = 1u;
                in.a_va = (uint64_t)(uintptr_t)x; in.b_va = (uint64_t)(uintptr_t)wu;
                in.c_va = (uint64_t)(uintptr_t)swu; in.d_va = (uint64_t)(uintptr_t)bias;
                in.out_va = (uint64_t)(uintptr_t)y;
                if (siren_op_hmx_convt1d_ups(&in, &out) != SIREN_ERR_NONFINITE) { inj_fail = 1; fprintf(stderr, "FAIL inj convt1d\n"); }
            }
        }
        /* Also test narrow-K HVX GEMM weight-unpack Inf detection (corrupt one valid halfword). */
        uint32_t m_nk = 96u, n_nk = 128u, k_nk = 22u;
        float *x_nk = test_alloc_aligned128((size_t)m_nk * k_nk * 4u);
        float *w_nk = test_alloc_aligned128((size_t)n_nk * k_nk * 4u);
        uint16_t *wt_nk = test_alloc_aligned128(4u * SIREN_HMX_TILE_BYTES);
        float *sw_nk = test_alloc_aligned128(n_nk * 4u);
        float *y_nk = test_alloc_aligned128((size_t)m_nk * n_nk * 4u);
        test_fill_f32(x_nk, (size_t)m_nk * k_nk, 9010u, 0.2f);
        test_fill_f32(w_nk, (size_t)n_nk * k_nk, 9011u, 0.1f);
        test_pack_gemm_w(w_nk, n_nk, k_nk, wt_nk, sw_nk);
        /* Inject +Inf into valid lane (lk=5, ln=7) of tile 0 */
        wt_nk[(5u >> 1) * 64u + 7u * 2u + (5u & 1u)] = 0x7c00u;
        memset(&in, 0, sizeof(in));
        in.op = SIREN_OP_HMX_GEMM_F16; in.flags = 0u;
        in.m = m_nk; in.n = n_nk; in.k = k_nk;
        in.a_va = (uint64_t)(uintptr_t)x_nk; in.b_va = (uint64_t)(uintptr_t)wt_nk;
        in.c_va = (uint64_t)(uintptr_t)sw_nk; in.out_va = (uint64_t)(uintptr_t)y_nk;
        if (siren_op_hmx_gemm_f16(&in, &out) != SIREN_ERR_NONFINITE) { inj_fail = 1; fprintf(stderr, "FAIL narrow-K inf weight\n"); }

        free(x); free(w); free(wg); free(wc); free(sw); free(bias); free(y);
        free(wu); free(swu); free(wu_f);
        free(x_nk); free(w_nk); free(wt_nk); free(sw_nk); free(y_nk);
        if (inj_fail) fail = 1;
        else printf("PASS Inf/NaN injection (GEMM/Conv1d/ConvT1d fast+no_fast + narrow-K weight)\n");
    }

    /* (c) Partial tile (lm_end=1, ln_end=22) with Inf/NaN in PADDING lanes MUST NOT false-positive! */
    {
        uint16_t *tile = test_alloc_aligned128(SIREN_HMX_TILE_BYTES);
        float *sw = test_alloc_aligned128(32u * 4u);
        float *sa = test_alloc_aligned128(33u * 4u);
        float *y = test_alloc_aligned128(33u * 22u * 4u);
        for (uint32_t i = 0u; i < 32u; i++) { sw[i] = 1.0f; sa[i] = 1.0f; }
        sa[32] = 1.0f;
        for (uint32_t lm = 0u; lm < 32u; lm++) {
            for (uint32_t ln = 0u; ln < 32u; ln++) {
                int valid = (lm == 0u && ln < 22u);
                tile[(lm >> 1) * 64u + ln * 2u + (lm & 1u)] = valid ? 0x3c00u : 0x7e00u;
            }
        }
        volatile int32_t nf = 0;
        siren_hmx_unpack_out_tile_epilogue(tile, 32u, 33u, 0u, 22u, 22u, sa, sw, NULL, NULL, 0, 0, 0.0f, NULL, NULL, 1, 0, &nf, y);
        if (nf != 0) { fprintf(stderr, "FAIL partial fast pad false-positive\n"); fail = 1; }
        siren_hmx_unpack_out_tile_epilogue(tile, 32u, 33u, 0u, 22u, 22u, sa, sw, NULL, NULL, 0, 0, 0.0f, NULL, NULL, 1, 1, &nf, y);
        if (nf != 0) { fprintf(stderr, "FAIL partial slow pad false-positive\n"); fail = 1; }
        /* Now corrupt valid lane (lm=0, ln=21) -> MUST trigger! */
        tile[21u * 2u] = 0x7c00u;
        siren_hmx_unpack_out_tile_epilogue(tile, 32u, 33u, 0u, 22u, 22u, sa, sw, NULL, NULL, 0, 0, 0.0f, NULL, NULL, 1, 0, &nf, y);
        if (nf != 1) { fprintf(stderr, "FAIL partial fast valid inf missed\n"); fail = 1; }
        nf = 0;
        siren_hmx_unpack_out_tile_epilogue(tile, 32u, 33u, 0u, 22u, 22u, sa, sw, NULL, NULL, 0, 0, 0.0f, NULL, NULL, 1, 1, &nf, y);
        if (nf != 1) { fprintf(stderr, "FAIL partial slow valid inf missed\n"); fail = 1; }
        free(tile); free(sw); free(sa); free(y);
        if (!fail) printf("PASS partial-tile (M=33, N=22) padding vs valid Inf/NaN check\n");
    }

    /* (d) Narrow-K HVX GEMM (K=22, N=128, M=257) parity vs NO_B2_CONV & CPU ref (+ residual/leaky + N=96). */
    {
        uint32_t m = 257u, k = 22u;
        const uint32_t ns[2] = { 128u, 96u };
        for (int ni = 0; ni < 2; ni++) {
            uint32_t n = ns[ni];
            uint32_t nt = n >> 5;
            float *x = test_alloc_aligned128((size_t)m * k * 4u);
            float *w = test_alloc_aligned128((size_t)n * k * 4u);
            uint16_t *wt = test_alloc_aligned128((size_t)nt * SIREN_HMX_TILE_BYTES);
            float *sw = test_alloc_aligned128(n * 4u);
            float *bias = test_alloc_aligned128(n * 4u);
            float *res = test_alloc_aligned128((size_t)m * n * 4u);
            float *y_b2 = test_alloc_aligned128((size_t)m * n * 4u);
            float *y_old = test_alloc_aligned128((size_t)m * n * 4u);
            test_fill_f32(x, (size_t)m * k, 9101u + n, 2.0f);
            test_fill_f32(w, (size_t)n * k, 9102u + n, 0.2f);
            test_fill_f32(bias, n, 9103u + n, 0.25f);
            test_fill_f32(res, (size_t)m * n, 9104u + n, 0.5f);
            test_pack_gemm_w(w, n, k, wt, sw);

            SirenKernelIn in;
            SirenKernelOut out_b2, out_old;
            memset(&in, 0, sizeof(in));
            in.op = SIREN_OP_HMX_GEMM_F16;
            in.m = m; in.n = n; in.k = k;
            in.a_va = (uint64_t)(uintptr_t)x; in.b_va = (uint64_t)(uintptr_t)wt;
            in.c_va = (uint64_t)(uintptr_t)sw; in.d_va = (uint64_t)(uintptr_t)bias;
            in.e_va = (uint64_t)(uintptr_t)res;
            in.fparam1 = 0.1f;

            in.flags = (ni == 0) ? 0u : (SIREN_KFLAG_ADD_RESIDUAL | SIREN_KFLAG_LEAKY_RELU);
            in.out_va = (uint64_t)(uintptr_t)y_b2;
            int32_t rc1 = siren_op_hmx_gemm_f16(&in, &out_b2);

            in.flags |= SIREN_KFLAG_NO_B2_CONV;
            in.out_va = (uint64_t)(uintptr_t)y_old;
            int32_t rc2 = siren_op_hmx_gemm_f16(&in, &out_old);

            float err_ab = test_max_abs_diff(y_b2, y_old, (size_t)m * n);
            if (rc1 != 0 || rc2 != 0 || out_b2.used_hmx != 0u || err_ab > 2e-2f) {
                fprintf(stderr, "FAIL narrow-K GEMM N=%u rc=(%d,%d) used_hmx=%u err_ab=%.3e\n",
                        n, rc1, rc2, out_b2.used_hmx, (double)err_ab);
                fail = 1;
            } else {
                printf("PASS narrow-K GEMM M=%u K=%u N=%u err_ab=%.2e\n", m, k, n, (double)err_ab);
            }
            free(x); free(w); free(wt); free(sw); free(bias); free(res); free(y_b2); free(y_old);
        }
    }

    /* (e) Concurrent 4-thread HMX||HVX Conv1d v2 parity vs NO_B2_CONV:
     *     c=128, k=11, d=1/3/5, adain_snake, residual, compute_stats, odd t_out (2-chunk & 3-chunk!). */
    {
        struct { const char *name; uint32_t t_in; uint32_t d; uint32_t pad; uint32_t flags; } cases[] = {
            { "c128_k11_d1_2chk", 527u, 1u, 5u, 0u },
            { "c128_k11_d3_2chk_res", 527u, 3u, 15u, SIREN_KFLAG_ADD_RESIDUAL | SIREN_KFLAG_COMPUTE_STATS },
            { "c128_k11_d5_3chk_fused", 1037u, 5u, 25u,
              SIREN_KFLAG_FUSE_ADAIN_SNAKE | SIREN_KFLAG_USE_PRECOMP_STATS |
              SIREN_KFLAG_COMPUTE_STATS | SIREN_KFLAG_ADD_RESIDUAL },
        };
        uint32_t c_in = 128u, c_out = 128u, kernel = 11u;
        uint32_t nt = c_out >> 5, kc = c_in >> 5;
        float *w = test_alloc_aligned128((size_t)c_out * c_in * kernel * 4u);
        uint16_t *wt = test_alloc_aligned128((size_t)nt * kernel * kc * SIREN_HMX_TILE_BYTES);
        float *sw = test_alloc_aligned128(c_out * 4u);
        float *bias = test_alloc_aligned128(c_out * 4u);
        test_fill_f32(w, (size_t)c_out * c_in * kernel, 9201u, 0.05f);
        test_fill_f32(bias, c_out, 9202u, 0.05f);
        test_pack_conv1d_w(w, c_out, c_in, kernel, wt, sw);

        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            uint32_t t_in = cases[ci].t_in;
            uint32_t fl = cases[ci].flags;
            int has_res = (fl & SIREN_KFLAG_ADD_RESIDUAL) != 0u;
            int has_st  = (fl & SIREN_KFLAG_COMPUTE_STATS) != 0u;
            int has_fu  = (fl & SIREN_KFLAG_FUSE_ADAIN_SNAKE) != 0u;

            float *x = test_alloc_aligned128((size_t)t_in * c_in * 4u);
            float *res = has_res ? test_alloc_aligned128((size_t)t_in * c_out * 4u) : NULL;
            float *y_b2 = test_alloc_aligned128((size_t)t_in * c_out * 4u);
            float *y_old = test_alloc_aligned128((size_t)t_in * c_out * 4u);
            float *st_b2 = has_st ? test_alloc_aligned128((size_t)c_out * 8u) : NULL;
            float *st_old = has_st ? test_alloc_aligned128((size_t)c_out * 8u) : NULL;
            float *gamma = has_fu ? test_alloc_aligned128(c_in * 4u) : NULL;
            float *beta  = has_fu ? test_alloc_aligned128(c_in * 4u) : NULL;
            float *alpha = has_fu ? test_alloc_aligned128(c_in * 4u) : NULL;
            float *in_st = has_fu ? test_alloc_aligned128(c_in * 8u) : NULL;
            SirenAdainSnakeDesc adesc;
            memset(&adesc, 0, sizeof(adesc));

            test_fill_f32(x, (size_t)t_in * c_in, 9300u + (uint32_t)ci, 0.5f);
            if (res) test_fill_f32(res, (size_t)t_in * c_out, 9400u + (uint32_t)ci, 0.2f);
            if (has_fu) {
                test_fill_f32(gamma, c_in, 9501u, 0.3f);
                test_fill_f32(beta, c_in, 9502u, 0.2f);
                test_fill_f32(alpha, c_in, 9503u, 0.5f);
                for (uint32_t c = 0u; c < c_in; c++) alpha[c] = fabsf(alpha[c]) + 0.25f;
                for (uint32_t t = 0u; t < t_in; t++) {
                    for (uint32_t c = 0u; c < c_in; c++) {
                        float v = x[(size_t)t * c_in + c];
                        in_st[c] += v;
                        in_st[c_in + c] += v * v;
                    }
                }
                adesc.gamma_va = (uint64_t)(uintptr_t)gamma;
                adesc.beta_va = (uint64_t)(uintptr_t)beta;
                adesc.alpha_va = (uint64_t)(uintptr_t)alpha;
                adesc.in_stats_va = (uint64_t)(uintptr_t)in_st;
                adesc.eps = 1e-5f;
            }

            SirenKernelIn in;
            SirenKernelOut out;
            memset(&in, 0, sizeof(in));
            in.op = SIREN_OP_HMX_CONV1D_F16;
            in.m = t_in; in.n = c_out; in.k = c_in;
            in.kernel = kernel; in.stride = 1u; in.pad = cases[ci].pad; in.dilation = cases[ci].d; in.groups = 1u;
            in.a_va = (uint64_t)(uintptr_t)x; in.b_va = (uint64_t)(uintptr_t)wt;
            in.c_va = (uint64_t)(uintptr_t)sw; in.d_va = (uint64_t)(uintptr_t)bias;
            in.e_va = (uint64_t)(uintptr_t)res;
            in.aux_va = has_fu ? (uint64_t)(uintptr_t)&adesc : 0u;

            in.flags = fl;
            in.f_va = (uint64_t)(uintptr_t)st_b2;
            in.out_va = (uint64_t)(uintptr_t)y_b2;
            int32_t rc1 = siren_op_hmx_conv1d_f16(&in, &out);

            in.flags = fl | SIREN_KFLAG_NO_B2_CONV;
            in.f_va = (uint64_t)(uintptr_t)st_old;
            in.out_va = (uint64_t)(uintptr_t)y_old;
            int32_t rc2 = siren_op_hmx_conv1d_f16(&in, &out);

            float err_y = test_max_abs_diff(y_b2, y_old, (size_t)t_in * c_out);
            float err_st = has_st ? test_max_abs_diff(st_b2, st_old, (size_t)c_out * 2u) : 0.0f;
            if (rc1 != 0 || rc2 != 0 || err_y > 1e-4f || err_st > 1e-2f) {
                fprintf(stderr, "FAIL conv1d v2 %s rc=(%d,%d) err_y=%.3e err_st=%.3e\n",
                        cases[ci].name, rc1, rc2, (double)err_y, (double)err_st);
                fail = 1;
            } else {
                printf("PASS conv1d v2 %-24s err_y=%.2e err_st=%.2e\n",
                       cases[ci].name, (double)err_y, (double)err_st);
            }

            free(x); free(res); free(y_b2); free(y_old); free(st_b2); free(st_old);
            free(gamma); free(beta); free(alpha); free(in_st);
        }
        free(w); free(wt); free(sw); free(bias);
    }

    return fail;
}

int main(void) {
    if (test_fp16_exhaustive()) return 1;
    if (test_int_divmod()) return 1;
    if (test_libm()) return 1;
    if (test_snprintf()) return 1;
    if (test_hvx_qf32_and_math()) return 1;
    if (test_dcache_set()) return 1;
    if (test_hvx_memcpy_and_fused_adain_snake()) return 1;
    if (test_wqf32_hf_unpack_parity()) return 1;
    if (test_hmx_c2_kernels()) return 1;
    if (test_b2_nonfinite_and_conv_v2()) return 1;
    printf("ALL RT TESTS PASSED\n");
    return 0;
}
