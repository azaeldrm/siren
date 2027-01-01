/* SPDX-License-Identifier: MIT
 * Pure-C x86_64/aarch64 host emulation of Hexagon HVX (128 B) intrinsics
 * used by dsp/siren_*.inc.
 * Adapted from Roar snapshot verify/hvx_host_emu.h (MIT).
 * Allows compiling and testing the exact DSP *.inc sources on PC before
 * deploying to Hexagon hardware.
 */
#ifndef SIREN_HVX_HOST_EMU_H
#define SIREN_HVX_HOST_EMU_H

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Always inlined: the DSP sources store intrinsic results through HVX_UVector (vmemu on hardware).
 * For a real call, GCC 15 passes that unaligned address as the return slot of a 128-byte-aligned
 * type, and the callee faults on an aligned store. */
#define SIREN_EMU_INLINE static inline __attribute__((always_inline))

typedef union __attribute__((aligned(128))) {
    uint8_t  b[128];
    int8_t   sb[128];
    uint16_t h[64];
    int16_t  sh[64];
    uint32_t w[32];
    int32_t  sw[32];
    float    sf[32];
} HVX_Vector;

typedef HVX_Vector HVX_UVector __attribute__((aligned(1)));

typedef struct __attribute__((aligned(128))) {
    HVX_Vector v[2];
} HVX_VectorPair;

typedef struct __attribute__((aligned(128))) {
    uint8_t b[128];
} HVX_VectorPred;

SIREN_EMU_INLINE uint32_t siren_emu_f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

SIREN_EMU_INLINE float siren_emu_u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

SIREN_EMU_INLINE float siren_emu_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t frac = (uint32_t)(h & 0x3ffu);
    if (exp == 0u) {
        if (frac == 0u) return siren_emu_u32_to_f32(sign);
        uint32_t e = 127u - 15u + 1u;
        while ((frac & 0x400u) == 0u) {
            frac <<= 1;
            e--;
        }
        frac &= 0x3ffu;
        return siren_emu_u32_to_f32(sign | (e << 23) | (frac << 13));
    }
    if (exp == 0x1fu) {
        return siren_emu_u32_to_f32(sign | 0x7f800000u | (frac << 13));
    }
    return siren_emu_u32_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

SIREN_EMU_INLINE uint16_t siren_emu_f32_to_f16_rne(float x) {
    uint32_t a = siren_emu_f32_to_u32(x);
    uint16_t sign = (uint16_t)((a >> 16) & 0x8000u);
    uint32_t abs_a = a & 0x7fffffffu;
    uint32_t exp = abs_a >> 23;
    uint32_t frac = abs_a & 0x7fffffu;
    if (exp == 0xffu && frac != 0u) return 0u;
    if (abs_a >= 0x477fe000u) return (uint16_t)(sign | 0x7bffu);
    if (exp == 0u) return sign;
    int32_t he = (int32_t)exp - 112;
    if (he >= 1) {
        uint32_t mant = frac >> 13;
        uint32_t rem  = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
            mant++;
            if (mant >= 0x400u) {
                mant = 0u;
                he++;
                if (he >= 31) return (uint16_t)(sign | 0x7bffu);
            }
        }
        return (uint16_t)(sign | ((uint32_t)he << 10) | mant);
    }
    int32_t shift = 1 - he;
    if (shift > 24) return sign;
    uint32_t sig = frac | 0x800000u;
    int32_t rshift = shift + 13;
    if (rshift > 31) return sign;
    uint32_t mant = sig >> rshift;
    uint32_t mask = (1u << rshift) - 1u;
    uint32_t rem  = sig & mask;
    uint32_t half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (mant & 1u))) {
        mant++;
        if (mant >= 0x400u) return (uint16_t)(sign | 0x0400u);
    }
    return (uint16_t)(sign | mant);
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vzero(void) {
    HVX_Vector v;
    memset(&v, 0, sizeof(v));
    return v;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vsplat_R(int32_t rt) {
    HVX_Vector v;
    for (int i = 0; i < 32; i++) v.sw[i] = rt;
    return v;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vb_vsplat_R(int32_t rt) {
    HVX_Vector v;
    memset(v.b, (uint8_t)(rt & 0xff), 128);
    return v;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vsplat_R(int32_t rt) {
    HVX_Vector v;
    uint16_t h = (uint16_t)(rt & 0xffff);
    for (int i = 0; i < 64; i++) v.h[i] = h;
    return v;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_lo_W(HVX_VectorPair p) { return p.v[0]; }
SIREN_EMU_INLINE HVX_Vector Q6_V_hi_W(HVX_VectorPair p) { return p.v[1]; }

SIREN_EMU_INLINE HVX_VectorPair Q6_W_vcombine_VV(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair p;
    p.v[0] = lo;
    p.v[1] = hi;
    return p;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vsetq_R(int32_t rt) {
    HVX_VectorPred q;
    int n = rt & 127;
    if (rt >= 128) n = 128;
    for (int i = 0; i < 128; i++) q.b[i] = (i < n) ? 0xffu : 0x00u;
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vsetq2_R(int32_t rt) {
    HVX_VectorPred q;
    int n = rt & 127;
    if (n == 0) n = (rt > 0) ? 128 : 0;
    for (int i = 0; i < 128; i++) q.b[i] = (i < n) ? 0xffu : 0x00u;
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_not_Q(HVX_VectorPred a) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)~a.b[i];
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_and_QQ(HVX_VectorPred a, HVX_VectorPred b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)(a.b[i] & b.b[i]);
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_or_QQ(HVX_VectorPred a, HVX_VectorPred b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)(a.b[i] | b.b[i]);
    return q;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] & b.w[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] | b.w[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] ^ b.w[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vnot_V(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = ~a.w[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vmux_QVV(HVX_VectorPred q, HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.b[i] = (q.b[i] & 1u) ? a.b[i] : b.b[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_valign_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    for (uint32_t i = 0; i < 128u; i++) {
        uint32_t idx = i + s;
        r.b[i] = (idx < 128u) ? vv.b[idx] : vu.b[idx - 128u];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vlalign_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    uint32_t split = 128u - s;
    for (uint32_t i = 0; i < 128u; i++) {
        uint32_t idx = i + split;
        r.b[i] = (idx < 128u) ? vv.b[idx] : vu.b[idx - 128u];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vror_VR(HVX_Vector vu, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    for (uint32_t i = 0; i < 128u; i++) {
        r.b[i] = vu.b[(i + s) & 127u];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vadd_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = (int32_t)((uint32_t)a.sw[i] + (uint32_t)b.sw[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vsub_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = (int32_t)((uint32_t)a.sw[i] - (uint32_t)b.sw[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vadd_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) r.sh[i] = (int16_t)((uint16_t)a.sh[i] + (uint16_t)b.sh[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vb_vadd_VbVb(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.b[i] = (uint8_t)(a.b[i] + b.b[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vasr_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] >> s;
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vasl_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] << s;
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vlsr_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] >> s;
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vmax_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] > b.sw[i] ? a.sw[i] : b.sw[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vmin_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] < b.sw[i] ? a.sw[i] : b.sw[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vrmpy_VbVb(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = 0;
        for (int j = 0; j < 4; j++) {
            s += (int32_t)vu.sb[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vrmpyacc_VwVbVb(HVX_Vector vx, HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = vx.sw[i];
        for (int j = 0; j < 4; j++) {
            s += (int32_t)vu.sb[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vrmpy_VubVb(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = 0;
        for (int j = 0; j < 4; j++) {
            s += (int32_t)(uint32_t)vu.b[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_vrmpyacc_VwVubVb(HVX_Vector vx, HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = vx.sw[i];
        for (int j = 0; j < 4; j++) {
            s += (int32_t)(uint32_t)vu.b[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair r;
    uint32_t s = (uint32_t)(-rt);
    if (s == 0u || s > 64u || (s & (s - 1u)) != 0u) {
        r.v[0] = vv;
        r.v[1] = vu;
        return r;
    }
    uint8_t dst[256];
    uint32_t n_chunks = 128u / s;
    for (uint32_t c = 0; c < n_chunks; c++) {
        memcpy(dst + (2u * c + 0u) * s, vv.b + c * s, s);
        memcpy(dst + (2u * c + 1u) * s, vu.b + c * s, s);
    }
    memcpy(r.v[0].b, dst, 128);
    memcpy(r.v[1].b, dst + 128, 128);
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_W_vdeal_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair r;
    uint32_t s = (uint32_t)(-rt);
    if (s == 0u || s > 64u || (s & (s - 1u)) != 0u) {
        r.v[0] = vv;
        r.v[1] = vu;
        return r;
    }
    uint8_t src[256];
    memcpy(src, vv.b, 128);
    memcpy(src + 128, vu.b, 128);
    uint32_t n_chunks = 128u / s;
    for (uint32_t c = 0; c < n_chunks; c++) {
        memcpy(r.v[0].b + c * s, src + (2u * c + 0u) * s, s);
        memcpy(r.v[1].b + c * s, src + (2u * c + 1u) * s, s);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vdeal_V(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[i] = v.b[2 * i];
        r.b[64 + i] = v.b[2 * i + 1];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_V_vshuff_V(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[2 * i] = v.b[i];
        r.b[2 * i + 1] = v.b[64 + i];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vdeal_Vh(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[i]      = v.h[2 * i];
        r.h[32 + i] = v.h[2 * i + 1];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vshuff_Vh(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[2 * i]     = v.h[i];
        r.h[2 * i + 1] = v.h[32 + i];
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_Wh_vunpack_Vb(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 64; i++) {
        r.v[0].sh[i] = (int16_t)v.sb[i];
        r.v[1].sh[i] = (int16_t)v.sb[64 + i];
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_Ww_vunpack_Vh(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        r.v[0].sw[i] = (int32_t)v.sh[i];
        r.v[1].sw[i] = (int32_t)v.sh[32 + i];
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_Wuw_vunpack_Vuh(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        r.v[0].w[i] = (uint32_t)v.h[i];
        r.v[1].w[i] = (uint32_t)v.h[32 + i];
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vpacke_VwVw(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[i]      = (uint16_t)(vv.w[i] & 0xffffu);
        r.h[32 + i] = (uint16_t)(vu.w[i] & 0xffffu);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vh_vpack_VwVw_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t a = vv.sw[i];
        int32_t b = vu.sw[i];
        if (a > 32767) a = 32767; else if (a < -32768) a = -32768;
        if (b > 32767) b = 32767; else if (b < -32768) b = -32768;
        r.sh[i]      = (int16_t)a;
        r.sh[32 + i] = (int16_t)b;
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vb_vpacke_VhVh(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[i]      = (uint8_t)(vv.h[i] & 0xffu);
        r.b[64 + i] = (uint8_t)(vu.h[i] & 0xffu);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vb_vpack_VhVh_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        int16_t a = vv.sh[i];
        int16_t b = vu.sh[i];
        if (a > 127) a = 127; else if (a < -128) a = -128;
        if (b > 127) b = 127; else if (b < -128) b = -128;
        r.sb[i]      = (int8_t)a;
        r.sb[64 + i] = (int8_t)b;
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_gt_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.sw[i] > b.sw[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_gt_VuwVuw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.w[i] > b.w[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_gt_VubVub(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = a.b[i] > b.b[i] ? 0xffu : 0x00u;
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_eq_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.w[i] == b.w[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_eq_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 64; i++) {
        uint8_t m = a.h[i] == b.h[i] ? 0xffu : 0x00u;
        q.b[2 * i]     = m;
        q.b[2 * i + 1] = m;
    }
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_eqor_QVhVh(HVX_VectorPred qx, HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 64; i++) {
        uint8_t m = a.h[i] == b.h[i] ? 0xffu : 0x00u;
        q.b[2 * i]     = (uint8_t)(qx.b[2 * i]     | m);
        q.b[2 * i + 1] = (uint8_t)(qx.b[2 * i + 1] | m);
    }
    return q;
}

SIREN_EMU_INLINE HVX_VectorPred Q6_Q_vcmp_gt_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.sf[i] > b.sf[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vsf_vmax_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] > b.sf[i] ? a.sf[i] : b.sf[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vsf_vmin_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] < b.sf[i] ? a.sf[i] : b.sf[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vsf_equals_Vw(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = (float)a.sw[i];
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vw_equals_Vsf(HVX_Vector a) {
    /* Hexagon v73+ V6_vconv_w_sf truncates toward zero with int32 saturation. */
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        float x = a.sf[i];
        if (isnan(x)) {
            r.sw[i] = 0;
        } else if (x >= 2147483648.0f) {
            r.sw[i] = INT32_MAX;
        } else if (x <= -2147483648.0f) {
            r.sw[i] = INT32_MIN;
        } else {
            r.sw[i] = (int32_t)x;
        }
    }
    return r;
}

/* ============================================================================
 * Real 32-bit Hexagon HVX qf32 format emulation:
 *   bits[31:8] = 24-bit signed two's-complement fraction (no implicit 1;
 *                normalized positive in [0x400000, 0x7fffff],
 *                normalized negative in [-0x800000, -0x400001])
 *   bits[7:0]  = 8-bit unsigned biased exponent (bias = 127)
 *   value      = (mant_s24 / 2^23) * 2^(exp - 127) = mant_s24 * 2^(exp - 150)
 *
 * Uses Von Neumann rounding per the Hexagon HVX Programmer's Reference:
 * arithmetic truncation (floor toward -inf) into the 24-bit signed fraction
 * combined with an implied trailing `1` bit below bit 0 when converting back
 * to IEEE-754 `sf` (for non-zero `m`). Flushes underflow/subnormals to
 * 0x00000000, and saturates overflow (no NaN/Inf).
 * ============================================================================ */

SIREN_EMU_INLINE void siren_emu_sf_to_qf32_raw(float x, int64_t *m_out, int32_t *e_out) {
    uint32_t u = siren_emu_f32_to_u32(x);
    uint32_t sign = u >> 31;
    uint32_t exp  = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0u) {
        /* Zero and IEEE subnormals flush to qf32 zero. */
        *m_out = 0;
        *e_out = 0;
        return;
    }
    if (exp == 0xffu) {
        if (frac != 0u) {
            *m_out = 0;
            *e_out = 0;
        } else {
            *m_out = sign ? -(int64_t)0x800000 : (int64_t)0x7fffff;
            *e_out = 255;
        }
        return;
    }
    int64_t mag = (int64_t)(0x800000u | frac);
    *m_out = sign ? -mag : mag;
    *e_out = (int32_t)exp;
}

SIREN_EMU_INLINE void siren_emu_qf32_unpack_raw(uint32_t q, int64_t *m_out, int32_t *e_out) {
    /* Sign-extend bits[31:8] to signed 24-bit portably (C99/C11 safe). */
    int32_t m = (int32_t)((q >> 8) | ((q & 0x80000000u) ? 0xff000000u : 0u));
    if (m == 0) {
        *m_out = 0;
        *e_out = 0;
        return;
    }
    *m_out = (int64_t)m;
    *e_out = (int32_t)(q & 0xffu);
}

SIREN_EMU_INLINE uint32_t siren_emu_qf32_norm_i64(int64_t m, int32_t e) {
    if (m == 0) {
        return 0u;
    }
    while (m > (int64_t)0x7fffff || m < -(int64_t)0x800000) {
        /* Two's-complement floor division by 2 (UB-free arithmetic shift right). */
        int64_t rem = m & 1;
        m = (m - rem) / 2;
        e++;
    }
    while (m >= -(int64_t)0x400000 && m < (int64_t)0x400000 && e > 0) {
        m *= 2;
        e--;
    }
    if (e <= 0) {
        return 0u;
    }
    if (e > 255) {
        return (m < 0) ? 0x800000ffu : 0x7fffffffu;
    }
    return (((uint32_t)(int32_t)m) << 8) | ((uint32_t)e & 0xffu);
}

SIREN_EMU_INLINE uint32_t siren_emu_sf_to_qf32(float x) {
    int64_t m;
    int32_t e;
    siren_emu_sf_to_qf32_raw(x, &m, &e);
    return siren_emu_qf32_norm_i64(m, e);
}

SIREN_EMU_INLINE float siren_emu_qf32_to_sf(uint32_t q) {
    int64_t m;
    int32_t e;
    siren_emu_qf32_unpack_raw(q, &m, &e);
    if (m == 0) {
        return 0.0f;
    }
    /* Implied trailing `1` bit below LSB of 24-bit signed qf32 fraction
     * (two's-complement Von Neumann midpoint: m_25 = (m * 2) | 1). */
    int64_t m2 = (int64_t)(((uint64_t)m * 2ull) | 1ull);
    e--;
    uint32_t sign = (m2 < 0) ? 0x80000000u : 0u;
    uint32_t mag  = (m2 < 0) ? (uint32_t)(-m2) : (uint32_t)m2;
    while (mag >= 0x1000000u) {
        mag >>= 1;
        e++;
    }
    while ((mag & 0x800000u) == 0u) {
        mag <<= 1;
        e--;
    }
    if (e <= 0) {
        return 0.0f;
    }
    if (e >= 255) {
        return siren_emu_u32_to_f32(sign | 0x7f7fffffu);
    }
    return siren_emu_u32_to_f32(sign | ((uint32_t)e << 23) | (mag & 0x7fffffu));
}

SIREN_EMU_INLINE uint32_t siren_emu_qf32_add_raw(int64_t ma, int32_t ea, int64_t mb, int32_t eb) {
    if (ma == 0) {
        return siren_emu_qf32_norm_i64(mb, eb);
    }
    if (mb == 0) {
        return siren_emu_qf32_norm_i64(ma, ea);
    }
    if (ea < eb) {
        int64_t tm = ma; ma = mb; mb = tm;
        int32_t te = ea; ea = eb; eb = te;
    }
    int32_t diff = ea - eb;
    if (diff <= 38) {
        int64_t sum = (ma * ((int64_t)1 << diff)) + mb;
        return siren_emu_qf32_norm_i64(sum, eb);
    }
    int64_t a_scaled = ma * ((int64_t)1 << 38);
    int32_t rshift = diff - 38;
    int64_t b_scaled;
    if (rshift >= 62) {
        b_scaled = (mb < 0) ? -1 : 0;
    } else {
        uint64_t mask = (1ull << rshift) - 1ull;
        int neg_rem = (mb < 0 && (((uint64_t)mb & mask) != 0ull)) ? 1 : 0;
        b_scaled = (mb / ((int64_t)1 << rshift)) - neg_rem;
    }
    return siren_emu_qf32_norm_i64(a_scaled + b_scaled, ea - 38);
}

SIREN_EMU_INLINE uint32_t siren_emu_qf32_mpy_raw(int64_t ma, int32_t ea, int64_t mb, int32_t eb) {
    if (ma == 0 || mb == 0) {
        return 0u;
    }
    return siren_emu_qf32_norm_i64(ma * mb, ea + eb - 150);
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_equals_Vsf(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = siren_emu_sf_to_qf32(a.sf[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vsf_equals_Vqf32(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = siren_emu_qf32_to_sf(a.w[i]);
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vadd_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_qf32_unpack_raw(a.w[i], &ma, &ea);
        siren_emu_qf32_unpack_raw(b.w[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vsub_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_qf32_unpack_raw(a.w[i], &ma, &ea);
        siren_emu_qf32_unpack_raw(b.w[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, -mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vsub_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_sf_to_qf32_raw(a.sf[i], &ma, &ea);
        siren_emu_sf_to_qf32_raw(b.sf[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, -mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vadd_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_sf_to_qf32_raw(a.sf[i], &ma, &ea);
        siren_emu_sf_to_qf32_raw(b.sf[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vmpy_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_sf_to_qf32_raw(a.sf[i], &ma, &ea);
        siren_emu_sf_to_qf32_raw(b.sf[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_mpy_raw(ma, ea, mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vmpy_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_qf32_unpack_raw(a.w[i], &ma, &ea);
        siren_emu_qf32_unpack_raw(b.w[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_mpy_raw(ma, ea, mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vadd_Vqf32Vsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_qf32_unpack_raw(a.w[i], &ma, &ea);
        siren_emu_sf_to_qf32_raw(b.sf[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vqf32_vsub_Vqf32Vsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int64_t ma, mb; int32_t ea, eb;
        siren_emu_qf32_unpack_raw(a.w[i], &ma, &ea);
        siren_emu_sf_to_qf32_raw(b.sf[i], &mb, &eb);
        r.w[i] = siren_emu_qf32_add_raw(ma, ea, -mb, eb);
    }
    return r;
}

SIREN_EMU_INLINE HVX_Vector Q6_Vhf_equals_Wqf32(HVX_VectorPair p) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[2 * i]     = siren_emu_f32_to_f16_rne(siren_emu_qf32_to_sf(p.v[0].w[i]));
        r.h[2 * i + 1] = siren_emu_f32_to_f16_rne(siren_emu_qf32_to_sf(p.v[1].w[i]));
    }
    return r;
}

SIREN_EMU_INLINE HVX_VectorPair Q6_Wqf32_vmpy_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        int64_t ma0, mb0, ma1, mb1;
        int32_t ea0, eb0, ea1, eb1;
        siren_emu_sf_to_qf32_raw(siren_emu_f16_to_f32(a.h[2 * i]),     &ma0, &ea0);
        siren_emu_sf_to_qf32_raw(siren_emu_f16_to_f32(b.h[2 * i]),     &mb0, &eb0);
        siren_emu_sf_to_qf32_raw(siren_emu_f16_to_f32(a.h[2 * i + 1]), &ma1, &ea1);
        siren_emu_sf_to_qf32_raw(siren_emu_f16_to_f32(b.h[2 * i + 1]), &mb1, &eb1);
        r.v[0].w[i] = siren_emu_qf32_mpy_raw(ma0, ea0, mb0, eb0);
        r.v[1].w[i] = siren_emu_qf32_mpy_raw(ma1, ea1, mb1, eb1);
    }
    return r;
}

SIREN_EMU_INLINE void Q6_vscatter_RMVwV(uintptr_t base, uint32_t mu, HVX_Vector voff, HVX_Vector vw) {
    uint8_t *dst = (uint8_t *)base;
    uint32_t max_off = mu;
    for (int i = 0; i < 32; i++) {
        uint32_t off = voff.w[i];
        if (off + 3u <= max_off) {
            memcpy(dst + off, &vw.w[i], 4);
        }
    }
}

SIREN_EMU_INLINE void Q6_vscatter_QRMVwV(HVX_VectorPred q, uintptr_t base, uint32_t mu, HVX_Vector voff, HVX_Vector vw) {
    uint8_t *dst = (uint8_t *)base;
    uint32_t max_off = mu;
    for (int i = 0; i < 32; i++) {
        if ((q.b[4 * i] & 1u) != 0u) {
            uint32_t off = voff.w[i];
            if (off + 3u <= max_off) {
                memcpy(dst + off, &vw.w[i], 4);
            }
        }
    }
}

#endif /* SIREN_HVX_HOST_EMU_H */
