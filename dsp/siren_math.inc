/* SPDX-License-Identifier: MIT
 * Freestanding single-precision math, IEEE-754 FP16 <-> FP32 conversion,
 * unrolled copy/zero helpers, and HVX vector math helpers for siren Hexagon DSP.
 * Adapted from Roar snapshot roar_math.inc and roar_q8_hvx.inc (MIT).
 * All helpers are static inline (no duplicates of dsp/rt.c global symbols).
 */
#ifndef SIREN_DSP_MATH_INC
#define SIREN_DSP_MATH_INC

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline uint32_t siren_f32_to_u32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float siren_u32_to_f32(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}

/* Exact IEEE-754 FP16 -> FP32 including all 2,046 subnormals. */
static inline float siren_f16_to_f32_ieee(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t frac = (uint32_t)(h & 0x3ffu);
    if (exp == 0u) {
        if (frac == 0u) {
            return siren_u32_to_f32(sign);
        }
        uint32_t e = 127u - 15u + 1u; /* 113 */
        while ((frac & 0x400u) == 0u) {
            frac <<= 1;
            e--;
        }
        frac &= 0x3ffu;
        return siren_u32_to_f32(sign | (e << 23) | (frac << 13));
    }
    if (exp == 0x1fu) {
        return siren_u32_to_f32(sign | 0x7f800000u | (frac << 13));
    }
    return siren_u32_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

/* Round-to-nearest-even FP32 -> FP16 clamping overflow to +-65504.0f (0x7bff/0xfbff)
 * and mapping NaN to 0, safe under -ffinite-math-only. */
static inline uint16_t siren_f32_to_f16_rne(float x) {
    uint32_t a = siren_f32_to_u32(x);
    uint16_t sign = (uint16_t)((a >> 16) & 0x8000u);
    uint32_t abs_a = a & 0x7fffffffu;
    uint32_t exp = abs_a >> 23;
    uint32_t frac = abs_a & 0x7fffffu;

    if (exp == 0xffu && frac != 0u) {
        return 0u;
    }
    if (abs_a >= 0x477fe000u) {
        return (uint16_t)(sign | 0x7bffu);
    }
    if (exp == 0u) {
        return sign;
    }
    int32_t he = (int32_t)exp - 112;
    if (he >= 1) {
        uint32_t mant = frac >> 13;
        uint32_t rem  = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
            mant++;
            if (mant >= 0x400u) {
                mant = 0u;
                he++;
                if (he >= 31) {
                    return (uint16_t)(sign | 0x7bffu);
                }
            }
        }
        return (uint16_t)(sign | ((uint32_t)he << 10) | mant);
    }
    int32_t shift = 1 - he;
    if (shift > 24) {
        return sign;
    }
    uint32_t sig = frac | 0x800000u;
    int32_t rshift = shift + 13;
    if (rshift > 31) {
        return sign;
    }
    uint32_t mant = sig >> rshift;
    uint32_t mask = (1u << rshift) - 1u;
    uint32_t rem  = sig & mask;
    uint32_t half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (mant & 1u))) {
        mant++;
        if (mant >= 0x400u) {
            return (uint16_t)(sign | 0x0400u);
        }
    }
    return (uint16_t)(sign | mant);
}

static inline float siren_fabsf(float x) {
    return siren_u32_to_f32(siren_f32_to_u32(x) & 0x7fffffffu);
}

static inline float siren_roundf(float x) {
    uint32_t u = siren_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if (e >= 23) return x;
    if (e < -1)  return siren_u32_to_f32(u & 0x80000000u);
    if (e == -1) return (u >> 31) ? -1.0f : 1.0f;
    uint32_t half = 1u << (22 - e);
    uint32_t mask = (1u << (23 - e)) - 1u;
    return siren_u32_to_f32((u + half) & ~mask);
}

static inline float siren_truncf(float x) {
    uint32_t u = siren_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if (e >= 23) return x;
    if (e < 0)   return siren_u32_to_f32(u & 0x80000000u);
    uint32_t mask = (1u << (23 - e)) - 1u;
    return siren_u32_to_f32(u & ~mask);
}

static inline float siren_ldexpf_pow2(float x, int32_t k) {
    if (k > 127) {
        x *= siren_u32_to_f32(0x7f000000u);
        k -= 127;
        if (k > 127) return siren_u32_to_f32(0x7f7fffffu);
    } else if (k < -126) {
        x *= siren_u32_to_f32(0x00800000u);
        k += 126;
        if (k < -126) return 0.0f;
    }
    return x * siren_u32_to_f32((uint32_t)(k + 127) << 23);
}

/* Exact IEEE-754 finite round-to-nearest-even sqrtf (pure integer, zero libm). */
static inline float siren_sqrtf(float x) {
    uint32_t u = siren_f32_to_u32(x);
    uint32_t sign = u >> 31;
    uint32_t exp  = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if ((exp == 0u && frac == 0u) || sign != 0u) {
        return 0.0f;
    }
    int32_t e;
    uint32_t m;
    if (exp == 0u) {
        int lz = __builtin_clz(frac) - 8;
        m = frac << lz;
        e = 1 - 127 - lz;
    } else {
        m = frac | 0x800000u;
        e = (int32_t)exp - 127;
    }
    if (e & 1) {
        m <<= 1;
        e -= 1;
    }
    int32_t out_exp = (e >> 1) + 127;
    uint64_t rem = (uint64_t)m << 27;
    uint64_t q = 0u;
    uint64_t bit = 1ull << 50;
    while (bit != 0u) {
        uint64_t trial = q + bit;
        if (rem >= trial) {
            rem -= trial;
            q = trial + bit;
        }
        q >>= 1;
        bit >>= 2;
    }
    uint32_t q32 = (uint32_t)q;
    uint32_t lsb = (q32 >> 2) & 1u;
    uint32_t grs = ((q32 & 3u) << 1) | (rem != 0u ? 1u : 0u);
    uint32_t mant = q32 >> 2;
    if (grs > 4u || (grs == 4u && lsb)) {
        mant++;
        if (mant == 0x1000000u) {
            mant >>= 1;
            out_exp++;
        }
    }
    return siren_u32_to_f32(((uint32_t)out_exp << 23) | (mant & 0x7fffffu));
}

static inline float siren_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    return 1.0f / siren_sqrtf(x);
}

/* Accurate single-precision expf (< 1e-6 rel error, safe under -ffinite-math-only). */
static inline float siren_expf(float x) {
    if (x >= 88.0f)   return siren_u32_to_f32(0x7f7fffffu);
    if (x <= -103.0f) return 0.0f;
    const float INV_LN2 = 1.4426950408889634f;
    const float LN2_HI  = 0.693145751953125f;
    const float LN2_LO  = 1.428606765330187e-6f;
    float kf = siren_roundf(x * INV_LN2);
    int32_t k = (int32_t)kf;
    float r = (x - kf * LN2_HI) - kf * LN2_LO;
    float r2 = r * r;
    float p = 1.0f + r + r2 * (0.5f + r * (0.1666666716337204f +
              r * (0.0416666679084301f + r * (0.008333333767950535f +
              r * (0.0013888889225199819f + r * 0.00019841270113829523f)))));
    return siren_ldexpf_pow2(p, k);
}

static inline float siren_tanhf(float x) {
    float ax = siren_fabsf(x);
    if (ax >= 10.0f) {
        return (x >= 0.0f) ? 1.0f : -1.0f;
    }
    float e = siren_expf(-2.0f * ax);
    float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

static inline float siren_sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = siren_expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = siren_expf(x);
    return e / (1.0f + e);
}

static inline float siren_siluf(float x) {
    return x * siren_sigmoidf(x);
}

/* Dekker split/two_sum helpers for accurate Cody-Waite trig without doubles. */
static inline void siren_split_f32(float a, float *hi, float *lo) {
    *hi = siren_u32_to_f32(siren_f32_to_u32(a) & 0xfffff000u);
    *lo = a - *hi;
}

static inline void siren_two_sum(float a, float b, float *s, float *e) {
    float t = a + b;
    float v = t - a;
    *s = t;
    *e = (a - (t - v)) + (b - v);
}

static inline int32_t siren_trig_reduce(float x, float *r_hi, float *r_lo) {
    const float INV_PI2 = 0.6366197723675814f;
    const float PI2_1   = 0x1.920000p+0f;
    const float PI2_2   = 0x1.fb0000p-12f;
    const float PI2_3   = 0x1.510000p-22f;
    const float PI2_4   = 0x1.0b4612p-34f;
    while (siren_fabsf(x) > 16384.0f) {
        float n2pi = siren_truncf(x * 0.15915494309189535f);
        float nh, nl;
        siren_split_f32(n2pi, &nh, &nl);
        x = (((((x - nh * (4.0f * PI2_1)) - nl * (4.0f * PI2_1))
               - nh * (4.0f * PI2_2)) - nl * (4.0f * PI2_2))
               - nh * (4.0f * PI2_3)) - nl * (4.0f * PI2_3)
               - n2pi * (4.0f * PI2_4);
    }
    float kf = siren_roundf(x * INV_PI2);
    int32_t k = (int32_t)kf;
    float t1 = x - kf * PI2_1;
    float t2 = t1 - kf * PI2_2;
    float s, e;
    siren_two_sum(t2, -(kf * PI2_3), &s, &e);
    siren_two_sum(s, e - kf * PI2_4, r_hi, r_lo);
    return k;
}

static inline float siren_sin_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r * r2 * (-0.1666666716337204f +
                 r2 * (0.008333333767950535f +
                 r2 * (-0.00019841270113829523f +
                 r2 * 2.7557318844628753e-6f)));
    return r + (r_lo + poly);
}

static inline float siren_cos_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r2 * (-0.5f +
                 r2 * (0.0416666679084301f +
                 r2 * (-0.0013888889225199819f +
                 r2 * (2.4801587642286904e-5f -
                 r2 * 2.7557318844628753e-7f))));
    return 1.0f + (poly - r * r_lo);
}

static inline float siren_sinf(float x) {
    uint32_t ax = siren_f32_to_u32(x) & 0x7fffffffu;
    if (ax == 0u) return x;
    float r, r_lo;
    int32_t k = siren_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  siren_sin_poly(r, r_lo);
        case 1:  return  siren_cos_poly(r, r_lo);
        case 2:  return -siren_sin_poly(r, r_lo);
        default: return -siren_cos_poly(r, r_lo);
    }
}

static inline float siren_cosf(float x) {
    float r, r_lo;
    int32_t k = siren_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  siren_cos_poly(r, r_lo);
        case 1:  return -siren_sin_poly(r, r_lo);
        case 2:  return -siren_cos_poly(r, r_lo);
        default: return  siren_sin_poly(r, r_lo);
    }
}

static inline float siren_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    uint32_t u = siren_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if ((u >> 23) == 0u) {
        float norm = x * 16777216.0f;
        u = siren_f32_to_u32(norm);
        e = (int32_t)((u >> 23) & 0xffu) - 127 - 24;
    }
    uint32_t mant = (u & 0x7fffffu) | 0x3f800000u;
    float m = siren_u32_to_f32(mant);
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 0.11111111f;
    p = p * t2 + 0.14285714f;
    p = p * t2 + 0.20000000f;
    p = p * t2 + 0.33333334f;
    p = p * t2 + 1.0f;
    return 2.0f * t * p + (float)e * 0.69314718056f;
}

static inline float siren_powf(float base, float exp_v) {
    if (exp_v == 0.0f) return 1.0f;
    if (base <= 0.0f) return 0.0f;
    return siren_expf(exp_v * siren_logf(base));
}

/* Exact power-of-2 scale s = 2^e so amax / s in [1.0, 2.0) (s=1, inv=1 if amax==0).
 * Clamps e to [-120, 120] so both s and inv_s are exact normal FP32 floats. */
static inline void siren_pow2_scale_for_max(float amax, float *scale_out, float *inv_scale_out) {
    uint32_t u = siren_f32_to_u32(amax) & 0x7fffffffu;
    if (u == 0u) {
        *scale_out = 1.0f;
        *inv_scale_out = 1.0f;
        return;
    }
    int32_t e = (int32_t)(u >> 23) - 127;
    if (u < 0x00800000u) {
        float norm = amax * 16777216.0f;
        e = (int32_t)((siren_f32_to_u32(norm) >> 23) & 0xffu) - 127 - 24;
    }
    if (e < -120) e = -120;
    if (e > 120)  e = 120;
    *scale_out     = siren_u32_to_f32((uint32_t)(e + 127) << 23);
    *inv_scale_out = siren_u32_to_f32((uint32_t)(-e + 127) << 23);
}

/* Unrolled copy/zero helpers preventing LLVM LoopIdiomRecognize from emitting
 * unexpected memcpy@plt / memset@plt calls in hot loops. */
static inline void siren_memcpy_u8(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n >= 32u) {
        uint64_t a0, a1, a2, a3;
        __builtin_memcpy(&a0, s +  0, 8);
        __builtin_memcpy(&a1, s +  8, 8);
        __builtin_memcpy(&a2, s + 16, 8);
        __builtin_memcpy(&a3, s + 24, 8);
        __builtin_memcpy(d +  0, &a0, 8);
        __builtin_memcpy(d +  8, &a1, 8);
        __builtin_memcpy(d + 16, &a2, 8);
        __builtin_memcpy(d + 24, &a3, 8);
        d += 32u;
        s += 32u;
        n -= 32u;
        __asm__ volatile("" : "+r"(d), "+r"(s) :: "memory");
    }
    while (n >= 8u) {
        uint64_t a0;
        __builtin_memcpy(&a0, s, 8);
        __builtin_memcpy(d, &a0, 8);
        d += 8u;
        s += 8u;
        n -= 8u;
    }
    while (n > 0u) {
        *d++ = *s++;
        n--;
    }
}

/* 128-byte HVX vector copy (non-overlapping) with unrolled 4x/2x loops and aligned
 * vmem fast path; falls back to siren_memcpy_u8 for the < 128-byte tail. */
static inline void siren_hvx_memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d | (uintptr_t)s) & 127u) == 0u) {
        while (n >= 512u) {
            HVX_Vector v0 = *(const HVX_Vector *)(const void *)(s +   0u);
            HVX_Vector v1 = *(const HVX_Vector *)(const void *)(s + 128u);
            HVX_Vector v2 = *(const HVX_Vector *)(const void *)(s + 256u);
            HVX_Vector v3 = *(const HVX_Vector *)(const void *)(s + 384u);
            *(HVX_Vector *)(void *)(d +   0u) = v0;
            *(HVX_Vector *)(void *)(d + 128u) = v1;
            *(HVX_Vector *)(void *)(d + 256u) = v2;
            *(HVX_Vector *)(void *)(d + 384u) = v3;
            s += 512u;
            d += 512u;
            n -= 512u;
        }
        while (n >= 256u) {
            HVX_Vector v0 = *(const HVX_Vector *)(const void *)(s +   0u);
            HVX_Vector v1 = *(const HVX_Vector *)(const void *)(s + 128u);
            *(HVX_Vector *)(void *)(d +   0u) = v0;
            *(HVX_Vector *)(void *)(d + 128u) = v1;
            s += 256u;
            d += 256u;
            n -= 256u;
        }
        while (n >= 128u) {
            *(HVX_Vector *)(void *)d = *(const HVX_Vector *)(const void *)s;
            s += 128u;
            d += 128u;
            n -= 128u;
        }
    } else {
        while (n >= 512u) {
            HVX_Vector v0 = *(const HVX_UVector *)(const void *)(s +   0u);
            HVX_Vector v1 = *(const HVX_UVector *)(const void *)(s + 128u);
            HVX_Vector v2 = *(const HVX_UVector *)(const void *)(s + 256u);
            HVX_Vector v3 = *(const HVX_UVector *)(const void *)(s + 384u);
            *(HVX_UVector *)(void *)(d +   0u) = v0;
            *(HVX_UVector *)(void *)(d + 128u) = v1;
            *(HVX_UVector *)(void *)(d + 256u) = v2;
            *(HVX_UVector *)(void *)(d + 384u) = v3;
            s += 512u;
            d += 512u;
            n -= 512u;
        }
        while (n >= 256u) {
            HVX_Vector v0 = *(const HVX_UVector *)(const void *)(s +   0u);
            HVX_Vector v1 = *(const HVX_UVector *)(const void *)(s + 128u);
            *(HVX_UVector *)(void *)(d +   0u) = v0;
            *(HVX_UVector *)(void *)(d + 128u) = v1;
            s += 256u;
            d += 256u;
            n -= 256u;
        }
        while (n >= 128u) {
            *(HVX_UVector *)(void *)d = *(const HVX_UVector *)(const void *)s;
            s += 128u;
            d += 128u;
            n -= 128u;
        }
    }
    if (n > 0u) {
        siren_memcpy_u8(d, s, n);
    }
}

static inline void siren_memset_zero(void *dst, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint64_t z = 0u;
    while (n >= 32u) {
        __builtin_memcpy(d +  0, &z, 8);
        __builtin_memcpy(d +  8, &z, 8);
        __builtin_memcpy(d + 16, &z, 8);
        __builtin_memcpy(d + 24, &z, 8);
        d += 32u;
        n -= 32u;
        __asm__ volatile("" : "+r"(d) :: "memory");
    }
    while (n >= 8u) {
        __builtin_memcpy(d, &z, 8);
        d += 8u;
        n -= 8u;
    }
    while (n > 0u) {
        *d++ = 0u;
        n--;
    }
}

/* Prefetch helper (real l2fetch on Hexagon, no-op on host-sim). */
static inline void siren_l2fetch(const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
#ifdef __hexagon__
    uint64_t cfg = ((uint64_t)(stride & 0xffffu) << 32) |
                   ((uint64_t)(width  & 0xffffu) << 16) |
                   ((uint64_t)(height & 0xffffu));
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(addr), "r"(cfg));
#else
    (void)addr; (void)width; (void)height; (void)stride;
#endif
}

/* Flush & invalidate 64-byte D-cache lines covering [ptr, ptr+bytes) so ARM64 host sees fresh DDR. */
#if defined(SIREN_HMX_HOST_SIM) && !defined(__hexagon__)
static inline void siren_sim_notify_dcache(uintptr_t start, size_t bytes);
#endif
static inline void siren_dcache_clean_range(const void *ptr, size_t bytes) {
#ifdef __hexagon__
    if (!ptr || bytes == 0u) return;
    uintptr_t p = ((uintptr_t)ptr) & ~(uintptr_t)63u;
    uintptr_t raw_end = (bytes > UINTPTR_MAX - (uintptr_t)ptr) ? UINTPTR_MAX : ((uintptr_t)ptr + bytes);
    uintptr_t max_aligned = UINTPTR_MAX & ~(uintptr_t)63u;
    uintptr_t end = (raw_end > max_aligned) ? max_aligned : ((raw_end + 63u) & ~(uintptr_t)63u);
    while (p < end) {
        __asm__ volatile("dccleaninva(%0)" :: "r"(p) : "memory");
        if (end - p <= 64u) break;
        p += 64u;
    }
    __asm__ volatile("syncht" ::: "memory");
#elif defined(SIREN_HMX_HOST_SIM)
    if (!ptr || bytes == 0u) return;
    uintptr_t s = ((uintptr_t)ptr) & ~(uintptr_t)63u;
    uintptr_t raw_end = (bytes > UINTPTR_MAX - (uintptr_t)ptr) ? UINTPTR_MAX : ((uintptr_t)ptr + bytes);
    uintptr_t max_aligned = UINTPTR_MAX & ~(uintptr_t)63u;
    uintptr_t e = (raw_end > max_aligned) ? max_aligned : ((raw_end + 63u) & ~(uintptr_t)63u);
    if (e > s) {
        siren_sim_notify_dcache(s, (size_t)(e - s));
    }
#else
    (void)ptr; (void)bytes;
#endif
}

/* ============================================================================
 * HVX Vector Helpers (work identically on Hexagon v75 and host-sim)
 * ============================================================================ */

static inline HVX_Vector siren_hvx_vsplat_f32(float x) {
    return Q6_V_vsplat_R((int32_t)siren_f32_to_u32(x));
}

/* Exact IEEE-754 FP16 (in u32 lanes) -> FP32 including all subnormals. */
static inline HVX_Vector siren_hvx_f16u32_to_sf(HVX_Vector v_u32) {
    HVX_Vector v_sign     = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_u32, Q6_V_vsplat_R(0x8000)), 16);
    HVX_Vector v_abs      = Q6_V_vand_VV(v_u32, Q6_V_vsplat_R(0x7fff));
    HVX_VectorPred is_sub = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x0400), v_abs);
    HVX_Vector v_norm     = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_abs, 13), Q6_V_vsplat_R(0x38000000));
    HVX_Vector v_sub      = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_abs), Q6_V_vsplat_R(0x33800000)));
    return Q6_V_vor_VV(v_sign, Q6_V_vmux_QVV(is_sub, v_sub, v_norm));
}

/* All-false HVX predicate (portable across Hexagon v75 and host-sim). */
static inline HVX_VectorPred siren_hvx_q_zero(void) {
    return Q6_Q_vcmp_eq_VwVw(Q6_V_vzero(), Q6_V_vsplat_R(1));
}

/* Returns non-zero if ANY predicate byte/lane in q is set (works for b/h/w predicates).
 * Uses Q6_V_vsplat_R(-1) so odd halfword/byte lanes (where byte 0 is 0) are never missed. */
static inline int siren_hvx_q_any_set(HVX_VectorPred q) {
    HVX_Vector v = Q6_V_vmux_QVV(q, Q6_V_vsplat_R(-1), Q6_V_vzero());
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 64));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 32));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 16));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 8));
    v = Q6_V_vor_VV(v, Q6_V_vror_VR(v, 4));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v;
    return tmp[0] != 0u;
}

/* Per-lane 0x7c00 mask for one interleaved HMX FP16 output vector (rows 2*p, 2*p+1; cols 0..31).
 * Compare (v_raw & valid_mask) == splat(0x7c00): padding lanes yield 0 != 0x7c00. */
static inline HVX_Vector siren_hmx_tile_exp_mask(uint32_t ln_end, int row0_valid, int row1_valid) {
    uint16_t mask[64] __attribute__((aligned(128)));
    uint16_t m0 = row0_valid ? 0x7c00u : 0x0000u;
    uint16_t m1 = row1_valid ? 0x7c00u : 0x0000u;
    if (ln_end > 32u) ln_end = 32u;
    for (uint32_t ln = 0u; ln < 32u; ln++) {
        mask[2u * ln + 0u] = (ln < ln_end) ? m0 : 0x0000u;
        mask[2u * ln + 1u] = (ln < ln_end) ? m1 : 0x0000u;
    }
    return *(const HVX_Vector *)(const void *)mask;
}

static inline HVX_VectorPair siren_hvx_f16_to_f32_pair(HVX_Vector v_hf) {
    HVX_VectorPair p_u32 = Q6_Wuw_vunpack_Vuh(v_hf);
    HVX_Vector f0 = siren_hvx_f16u32_to_sf(Q6_V_lo_W(p_u32));
    HVX_Vector f1 = siren_hvx_f16u32_to_sf(Q6_V_hi_W(p_u32));
    return Q6_W_vcombine_VV(f1, f0);
}

static inline HVX_Vector siren_hvx_qf32_to_f16(HVX_Vector q0, HVX_Vector q1) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
}

static inline HVX_Vector siren_hvx_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return siren_hvx_qf32_to_f16(q0, q1);
}

static inline float siren_hvx_hsum_qf32(HVX_Vector v_acc) {
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 64));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 32));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 16));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 8));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 4));
    HVX_Vector v_sf = Q6_Vsf_equals_Vqf32(v_acc);
    float out[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)out) = v_sf;
    return out[0];
}

static inline float siren_hvx_hsum_sf(HVX_Vector v_sf) {
    HVX_Vector z = Q6_V_vzero();
    return siren_hvx_hsum_qf32(Q6_Vqf32_vadd_VsfVsf(v_sf, z));
}

/* Round to nearest int32 (ties toward +inf under qf32 Von Neumann semantics;
 * |x - kf| <= 0.5 across |x| <= 16384) using Hexagon v73+ truncating Q6_Vw_equals_Vsf. */
static inline HVX_Vector siren_hvx_round_to_i32(HVX_Vector v_x, HVX_Vector *v_kf_out) {
    const HVX_Vector v_half = siren_hvx_vsplat_f32(0.5f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);
    HVX_Vector v_sign = Q6_V_vand_VV(v_x, v_sign_mask);
    HVX_Vector v_half_signed = Q6_V_vor_VV(v_sign, v_half);
    HVX_Vector v_biased = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_x, v_half_signed));
    HVX_Vector v_k = Q6_Vw_equals_Vsf(v_biased);
    if (v_kf_out) {
        *v_kf_out = Q6_Vsf_equals_Vw(v_k);
    }
    return v_k;
}

/* Pure-HVX IEEE FP32 exp(x) for x <= 0 (< 3e-7 rel error, clamps x < -80 -> 0). */
static inline HVX_Vector siren_hvx_expf_le0_sf(HVX_Vector v_neg_in) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one     = siren_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_inv_ln2 = siren_hvx_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2_hi  = siren_hvx_vsplat_f32(0.693145751953125f);
    const HVX_Vector v_ln2_lo  = siren_hvx_vsplat_f32(1.428606765330187e-6f);

    HVX_Vector v_abs = Q6_V_vand_VV(v_neg_in, Q6_V_vsplat_R(0x7fffffff));
    HVX_VectorPred q_tiny = Q6_Q_vcmp_gt_VwVw(v_abs, Q6_V_vsplat_R(0x42a00000)); /* |x| > 80 */
    v_abs = Q6_Vw_vmin_VwVw(v_abs, Q6_V_vsplat_R(0x42a00000));
    HVX_Vector v_neg = Q6_V_vor_VV(v_abs, Q6_V_vsplat_R((int32_t)0x80000000u));

    HVX_Vector v_z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_neg, v_inv_ln2));
    HVX_Vector v_kf;
    HVX_Vector v_k = siren_hvx_round_to_i32(v_z, &v_kf);

    HVX_Vector v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_neg, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_ln2_hi)));
    v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_r, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_ln2_lo)));

    HVX_Vector v_p = siren_hvx_vsplat_f32(0.0013888889225199819f);
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.008333333767950535f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.0416666679084301f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.1666666716337204f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.5f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));

    HVX_Vector v_pow2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_k, Q6_V_vsplat_R(127)), 23);
    HVX_Vector v_e    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_p, v_pow2));
    return Q6_V_vmux_QVV(q_tiny, v_zero, v_e);
}

/* Pure-HVX IEEE FP32 exp(x) for arbitrary finite x (clamps x <= -87 -> 0, x >= 88 -> FLT_MAX). */
static inline HVX_Vector siren_hvx_expf_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_one     = siren_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_inv_ln2 = siren_hvx_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2_hi  = siren_hvx_vsplat_f32(0.693145751953125f);
    const HVX_Vector v_ln2_lo  = siren_hvx_vsplat_f32(1.428606765330187e-6f);
    const HVX_Vector v_lo      = siren_hvx_vsplat_f32(-87.0f);
    const HVX_Vector v_hi      = siren_hvx_vsplat_f32(88.0f);

    HVX_VectorPred q_tiny = Q6_Q_vcmp_gt_VsfVsf(v_lo, v_x);
    HVX_VectorPred q_huge = Q6_Q_vcmp_gt_VsfVsf(v_x, v_hi);
    HVX_Vector v_xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(v_x, v_lo), v_hi);

    HVX_Vector v_z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_xc, v_inv_ln2));
    HVX_Vector v_kf;
    HVX_Vector v_k = siren_hvx_round_to_i32(v_z, &v_kf);

    HVX_Vector v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_xc, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_ln2_hi)));
    v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_r, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_ln2_lo)));

    HVX_Vector v_p = siren_hvx_vsplat_f32(0.0013888889225199819f);
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.008333333767950535f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.0416666679084301f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.1666666716337204f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), siren_hvx_vsplat_f32(0.5f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));

    HVX_Vector v_pow2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_k, Q6_V_vsplat_R(127)), 23);
    HVX_Vector v_e    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_p, v_pow2));
    v_e = Q6_V_vmux_QVV(q_tiny, v_zero, v_e);
    return Q6_V_vmux_QVV(q_huge, Q6_V_vsplat_R(0x7f7fffff), v_e);
}

/* Pure-HVX reciprocal 1/d for d in [1.0, 2.0] (3 Newton-Raphson steps -> full 24-bit accuracy). */
static inline HVX_Vector siren_hvx_rcp_1to2_sf(HVX_Vector v_d) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_two  = siren_hvx_vsplat_f32(2.0f);
    HVX_Vector v_y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), v_d);
    for (int it = 0; it < 3; it++) {
        HVX_Vector v_dy = Q6_Vqf32_vmpy_VsfVsf(v_d, v_y);
        HVX_Vector v_t  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vadd_VsfVsf(v_two, v_zero), v_dy));
        v_y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y, v_t));
    }
    return v_y;
}

/* Pure-HVX IEEE FP32 sigmoid(x) (< 3e-7 rel error across all finite x). */
static inline HVX_Vector siren_hvx_sigmoid_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = siren_hvx_vsplat_f32(1.0f);
    HVX_Vector v_e = siren_hvx_expf_le0_sf(v_x);
    HVX_Vector v_d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_e));
    HVX_Vector v_y = siren_hvx_rcp_1to2_sf(v_d);
    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VwVw(v_zero, v_x);
    HVX_Vector v_neg_sig = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_e, v_y));
    return Q6_V_vmux_QVV(q_neg, v_neg_sig, v_y);
}

/* Pure-HVX IEEE FP32 tanh(x) (< 1e-6 abs error across all finite x, overflow-safe). */
static inline HVX_Vector siren_hvx_tanhf_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = siren_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_abs_mask  = Q6_V_vsplat_R(0x7fffffff);

    HVX_Vector v_sign = Q6_V_vand_VV(v_x, v_sign_mask);
    HVX_Vector v_abs  = Q6_V_vand_VV(v_x, v_abs_mask);
    HVX_VectorPred q_sat = Q6_Q_vcmp_gt_VsfVsf(v_abs, siren_hvx_vsplat_f32(10.0f));
    HVX_Vector v_neg2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_abs, siren_hvx_vsplat_f32(-2.0f)));
    HVX_Vector v_e    = siren_hvx_expf_le0_sf(v_neg2);
    HVX_Vector v_num  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_one, v_zero),
        Q6_Vqf32_vadd_VsfVsf(v_e, v_zero)));
    v_num = Q6_Vsf_vmax_VsfVsf(v_num, v_zero);
    HVX_Vector v_den  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_e));
    HVX_Vector v_inv  = siren_hvx_rcp_1to2_sf(v_den);
    HVX_Vector v_t    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_num, v_inv));
    v_t = Q6_V_vmux_QVV(q_sat, v_one, v_t);
    return Q6_V_vor_VV(v_sign, v_t);
}

/* Pure-HVX IEEE FP32 sin(x) (~1 ULP of |x| under 23-bit signed qf32: < 8e-6 for |x| <= 100,
 * < 1e-3 for |x| <= 16000). Single odd minimax degree-9 polynomial on [-pi/2, +pi/2]
 * with 3-stage Cody-Waite reduction by pi (no cos poly, no mux). */
static inline HVX_Vector siren_hvx_sinf_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_inv_pi = siren_hvx_vsplat_f32(0.3183098861837907f);
    /* Exact binary split of pi: p1 has 16 trailing zero mantissa bits, p2 has 13,
     * so kf*p1 and kf*p2 are exact for |k| <= 8192 (|x| <= 25735); residual < 4e-15. */
    const HVX_Vector v_pi_1   = siren_hvx_vsplat_f32(0x1.920000p+1f);
    const HVX_Vector v_pi_2   = siren_hvx_vsplat_f32(0x1.fb4000p-11f);
    const HVX_Vector v_pi_3   = siren_hvx_vsplat_f32(0x1.4442d2p-23f);

    HVX_Vector v_z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x, v_inv_pi));
    HVX_Vector v_kf;
    HVX_Vector v_k = siren_hvx_round_to_i32(v_z, &v_kf);

    HVX_Vector v_rq = Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_x, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_pi_1));
    v_rq = Q6_Vqf32_vsub_Vqf32Vqf32(v_rq, Q6_Vqf32_vmpy_VsfVsf(v_kf, v_pi_2));
    v_rq = Q6_Vqf32_vsub_Vqf32Vqf32(v_rq, Q6_Vqf32_vmpy_VsfVsf(v_kf, v_pi_3));

    HVX_Vector v_r2 = Q6_Vqf32_vmpy_Vqf32Vqf32(v_rq, v_rq);

    /* Degree-9 odd minimax polynomial on [-pi/2, +pi/2] (f32 coeff err < 2e-8):
     * sin(r) ~= r + r * (r^2 * (c3 + r^2 * (c5 + r^2 * (c7 + r^2 * c9)))). */
    HVX_Vector v_p = Q6_Vqf32_vadd_VsfVsf(siren_hvx_vsplat_f32(0x1.5cf934p-19f), v_zero);
    v_p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_p, v_r2),
                                 siren_hvx_vsplat_f32(-0x1.9f5ff4p-13f));
    v_p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_p, v_r2),
                                 siren_hvx_vsplat_f32(0x1.110e6ap-7f));
    v_p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_p, v_r2),
                                 siren_hvx_vsplat_f32(-0x1.555548p-3f));
    v_p = Q6_Vqf32_vmpy_Vqf32Vqf32(v_p, v_r2);
    v_p = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(v_p, v_rq), v_rq);

    HVX_Vector v_res = Q6_Vsf_equals_Vqf32(v_p);
    /* sin(k*pi + r) = (-1)^k * sin(r): move bit 0 of k to FP32 sign bit 31. */
    return Q6_V_vxor_VV(v_res, Q6_Vw_vasl_VwR(v_k, 31));
}

/* 2-vector interleaved AdaIN + Snake1d in lockstep qf32:
 *   y = vy_q, out = y + sin(a * y)^2 * inv_a.
 * Since ((-1)^k * sin(r))^2 == sin(r)^2, the sign-flip and intermediate .qf32->.sf
 * roundtrip before squaring are completely eliminated!
 * va0_q/va1_q and vi0_q/vi1_q are pre-converted qf32 vectors (from sf via +0.0f). */
static inline void siren_hvx_snake_from_qf32_2v(
    HVX_Vector vy0_q, HVX_Vector vy1_q,
    HVX_Vector va0_q, HVX_Vector va1_q,
    HVX_Vector vi0_q, HVX_Vector vi1_q,
    HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector v_zero      = Q6_V_vzero();
    const HVX_Vector v_inv_pi    = siren_hvx_vsplat_f32(0.3183098861837907f);
    const HVX_Vector v_pi_1      = siren_hvx_vsplat_f32(0x1.920000p+1f);
    const HVX_Vector v_pi_2      = siren_hvx_vsplat_f32(0x1.fb4000p-11f);
    const HVX_Vector v_pi_3      = siren_hvx_vsplat_f32(0x1.4442d2p-23f);
    const HVX_Vector v_half      = siren_hvx_vsplat_f32(0.5f);
    const HVX_Vector v_sign_mask = Q6_V_vsplat_R((int32_t)0x80000000u);

    HVX_Vector vz0_q  = Q6_Vqf32_vmpy_Vqf32Vqf32(vy0_q, va0_q);
    HVX_Vector vz1_q  = Q6_Vqf32_vmpy_Vqf32Vqf32(vy1_q, va1_q);
    HVX_Vector vz0_sf = Q6_Vsf_equals_Vqf32(vz0_q);
    HVX_Vector vz1_sf = Q6_Vsf_equals_Vqf32(vz1_q);

    HVX_Vector zw0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vz0_sf, v_inv_pi));
    HVX_Vector zw1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vz1_sf, v_inv_pi));
    HVX_Vector hs0 = Q6_V_vor_VV(Q6_V_vand_VV(zw0, v_sign_mask), v_half);
    HVX_Vector hs1 = Q6_V_vor_VV(Q6_V_vand_VV(zw1, v_sign_mask), v_half);
    HVX_Vector bi0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(zw0, hs0));
    HVX_Vector bi1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(zw1, hs1));
    HVX_Vector kf0 = Q6_Vsf_equals_Vw(Q6_Vw_equals_Vsf(bi0));
    HVX_Vector kf1 = Q6_Vsf_equals_Vw(Q6_Vw_equals_Vsf(bi1));

    HVX_Vector rq0 = Q6_Vqf32_vsub_Vqf32Vqf32(vz0_q, Q6_Vqf32_vmpy_VsfVsf(kf0, v_pi_1));
    HVX_Vector rq1 = Q6_Vqf32_vsub_Vqf32Vqf32(vz1_q, Q6_Vqf32_vmpy_VsfVsf(kf1, v_pi_1));
    rq0 = Q6_Vqf32_vsub_Vqf32Vqf32(rq0, Q6_Vqf32_vmpy_VsfVsf(kf0, v_pi_2));
    rq1 = Q6_Vqf32_vsub_Vqf32Vqf32(rq1, Q6_Vqf32_vmpy_VsfVsf(kf1, v_pi_2));
    rq0 = Q6_Vqf32_vsub_Vqf32Vqf32(rq0, Q6_Vqf32_vmpy_VsfVsf(kf0, v_pi_3));
    rq1 = Q6_Vqf32_vsub_Vqf32Vqf32(rq1, Q6_Vqf32_vmpy_VsfVsf(kf1, v_pi_3));

    /* Degree-9 odd minimax polynomial via Estrin's scheme in qf32 so vmpy and vadd
     * overlap cleanly inside Hexagon v75 VLIW packets:
     *   a = c3 + c5 * r2
     *   b = c7 + c9 * r2
     *   sin(r) ~= rq + (rq * r2) * (a + b * r4) */
    HVX_Vector r2_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(rq0, rq0);
    HVX_Vector r2_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(rq1, rq1);

    const HVX_Vector v_c9_q = Q6_Vqf32_vadd_VsfVsf(siren_hvx_vsplat_f32(0x1.5cf934p-19f), v_zero);
    const HVX_Vector v_c7   = siren_hvx_vsplat_f32(-0x1.9f5ff4p-13f);
    const HVX_Vector v_c5_q = Q6_Vqf32_vadd_VsfVsf(siren_hvx_vsplat_f32(0x1.110e6ap-7f), v_zero);
    const HVX_Vector v_c3   = siren_hvx_vsplat_f32(-0x1.555548p-3f);

    HVX_Vector r4_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2_0, r2_0);
    HVX_Vector r4_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(r2_1, r2_1);

    HVX_Vector m9_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(v_c9_q, r2_0);
    HVX_Vector m9_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(v_c9_q, r2_1);
    HVX_Vector m5_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(v_c5_q, r2_0);
    HVX_Vector m5_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(v_c5_q, r2_1);

    HVX_Vector b0 = Q6_Vqf32_vadd_Vqf32Vsf(m9_0, v_c7);
    HVX_Vector b1 = Q6_Vqf32_vadd_Vqf32Vsf(m9_1, v_c7);
    HVX_Vector a0 = Q6_Vqf32_vadd_Vqf32Vsf(m5_0, v_c3);
    HVX_Vector a1 = Q6_Vqf32_vadd_Vqf32Vsf(m5_1, v_c3);

    HVX_Vector br0 = Q6_Vqf32_vmpy_Vqf32Vqf32(b0, r4_0);
    HVX_Vector br1 = Q6_Vqf32_vmpy_Vqf32Vqf32(b1, r4_1);
    HVX_Vector rq3_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(rq0, r2_0);
    HVX_Vector rq3_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(rq1, r2_1);

    HVX_Vector ab0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, br0);
    HVX_Vector ab1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, br1);

    HVX_Vector p0 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(ab0, rq3_0), rq0);
    HVX_Vector p1 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(ab1, rq3_1), rq1);

    /* Square eliminates sign; multiply by inv_alpha and add y entirely in qf32 */
    HVX_Vector s2_0 = Q6_Vqf32_vmpy_Vqf32Vqf32(p0, p0);
    HVX_Vector s2_1 = Q6_Vqf32_vmpy_Vqf32Vqf32(p1, p1);
    HVX_Vector t0 = Q6_Vqf32_vmpy_Vqf32Vqf32(s2_0, vi0_q);
    HVX_Vector t1 = Q6_Vqf32_vmpy_Vqf32Vqf32(s2_1, vi1_q);
    *out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t0, vy0_q));
    *out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t1, vy1_q));
}

static inline void siren_hvx_adain_snake_2v(
    HVX_Vector vx0, HVX_Vector vx1,
    HVX_Vector vs0, HVX_Vector vs1,
    HVX_Vector vb0, HVX_Vector vb1,
    HVX_Vector va0_q, HVX_Vector va1_q,
    HVX_Vector vi0_q, HVX_Vector vi1_q,
    HVX_Vector *out0, HVX_Vector *out1) {
    HVX_Vector vy0_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx0, vs0), vb0);
    HVX_Vector vy1_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vx1, vs1), vb1);
    siren_hvx_snake_from_qf32_2v(vy0_q, vy1_q, va0_q, va1_q, vi0_q, vi1_q, out0, out1);
}

static inline void siren_hvx_adain_snake_nonaffine_2v(
    HVX_Vector vx0, HVX_Vector vx1,
    HVX_Vector vm0, HVX_Vector vm1,
    HVX_Vector vs0, HVX_Vector vs1,
    HVX_Vector vb0, HVX_Vector vb1,
    HVX_Vector va0_q, HVX_Vector va1_q,
    HVX_Vector vi0_q, HVX_Vector vi1_q,
    HVX_Vector *out0, HVX_Vector *out1) {
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector vd0_q = Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(vx0, v_zero),
        Q6_Vqf32_vadd_VsfVsf(vm0, v_zero));
    HVX_Vector vd1_q = Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(vx1, v_zero),
        Q6_Vqf32_vadd_VsfVsf(vm1, v_zero));
    HVX_Vector vy0_q = Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_Vqf32Vqf32(vd0_q, Q6_Vqf32_vadd_VsfVsf(vs0, v_zero)), vb0);
    HVX_Vector vy1_q = Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_Vqf32Vqf32(vd1_q, Q6_Vqf32_vadd_VsfVsf(vs1, v_zero)), vb1);
    siren_hvx_snake_from_qf32_2v(vy0_q, vy1_q, va0_q, va1_q, vi0_q, vi1_q, out0, out1);
}

/* Pure-HVX max(|x[0..n)|) (positive FP32 bit patterns are int32-ordered). */
static inline float siren_hvx_row_amax_f32(const float *x, uint32_t n) {
    HVX_Vector v_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max  = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector v = Q6_V_vand_VV(*(const HVX_UVector *)(const void *)(x + i), v_mask);
        v_max = Q6_Vw_vmax_VwVw(v_max, v);
    }
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
    float tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v_max;
    float amax = tmp[0];
    for (; i < n; i++) {
        float a = siren_fabsf(x[i]);
        if (a > amax) amax = a;
    }
    return amax;
}

static inline float siren_hvx_row_amax_f16(const uint16_t *x, uint32_t n) {
    HVX_Vector v_mask = Q6_Vh_vsplat_R(0x7fff);
    HVX_Vector v_max  = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 64u <= n; i += 64u) {
        HVX_Vector v = Q6_V_vand_VV(*(const HVX_UVector *)(const void *)(x + i), v_mask);
        HVX_VectorPair p = Q6_Wuw_vunpack_Vuh(v);
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_Vw_vmax_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p)));
    }
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v_max;
    uint16_t amax_h = (uint16_t)tmp[0];
    for (; i < n; i++) {
        uint16_t u = (uint16_t)(x[i] & 0x7fffu);
        if (u > amax_h) amax_h = u;
    }
    return siren_f16_to_f32_ieee(amax_h);
}

#endif /* SIREN_DSP_MATH_INC */
