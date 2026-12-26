/*
 * SPEAR fused SiLU / BF16 SwiGLU kernels (#11).
 *
 * Two layers, kept honest:
 *   - spear_silu_ref(): the scalar C99 fallback, x / (1 + expf(-x)).
 *   - spear_silu_fast(): OPT-IN approximation: exp2 range reduction
 *     (t = -x*log2(e), k = rint(t), f = t - k in [-0.5, 0.5]) with a degree-6
 *     polynomial for 2^f and exact 2^k scaling. Same overflow/underflow
 *     behaviour as expf: k >= 127 -> +inf, k <= -127 -> 0.
 * An AVX2+FMA version of the same math is compiled only under __AVX2__ and is
 * called only when the CPU reports both AVX2 and FMA at runtime, so an
 * unsupported CPU never executes AVX2 code.
 *
 * BF16: conversion is round-to-nearest-even on the 16 dropped bits; SwiGLU
 * accumulates in f32 and rounds the result to bf16 once.
 *
 * Precision is not claimed here: c99/test_fused.c measures it against a
 * double-precision reference (ULP, max abs, RMSE, BF16 bit-match).
 */
#ifndef SPEAR_FUSED_H
#define SPEAR_FUSED_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define SPEAR_LOG2E 1.4426950408889634f

/* ---------------------------------------------------------------- scalar */

static float spear_silu_ref(float x) { return x / (1.0f + expf(-x)); }

/* 2^t for the fast path; overflow/underflow mirrors expf. */
static float spear_exp2_fast(float t)
{
    float k = nearbyintf(t);
    float f = t - k;
    /* Taylor of 2^f to f^6 on [-0.5, 0.5]: max rel error ~1.2e-7. */
    float p = 1.0f + f * (0.6931471805599453f +
                f * (0.2402265069591007f +
                f * (0.05550410866482158f +
                f * (0.009618129107628477f +
                f * (0.001333355814642844f +
                f * 0.0001540353039338161f)))));
    if (k >= 127.0f) return INFINITY;
    if (k <= -127.0f) return 0.0f;
    return ldexpf(p, (int)k);
}

static float spear_silu_fast(float x)
{
    float e = spear_exp2_fast(-x * SPEAR_LOG2E);
    return x / (1.0f + e);
}

/* ---------------------------------------------------------------- AVX2 */

/* Runtime dispatch: returns 1 only when the CPU can execute AVX2+FMA. */
static int spear_have_avx2(void)
{
#if defined(__AVX2__) && defined(__GNUC__)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return 0;
#endif
}

#if defined(__AVX2__)
static __m256 spear_exp2_fast8(__m256 t)
{
    /* Clamp before the int conversion: CVTPS2DQ returns INT_MIN on
     * overflow, which would misclassify huge positive exponents as negative.
     * Outside +-127 the result is replaced by the overflow masks anyway. */
    __m256 tc = _mm256_min_ps(_mm256_max_ps(t, _mm256_set1_ps(-127.0f)), _mm256_set1_ps(127.0f));
    __m256 k = _mm256_round_ps(tc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_sub_ps(t, k);
    __m256 p = _mm256_set1_ps(0.0001540353039338161f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.001333355814642844f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009618129107628477f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.05550410866482158f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.2402265069591007f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.6931471805599453f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    /* 2^k by exponent bits, saturated exactly like the scalar path */
    __m256i ki = _mm256_cvtps_epi32(k);
    __m256i over = _mm256_cmpgt_epi32(ki, _mm256_set1_epi32(126));
    __m256i under = _mm256_cmpgt_epi32(_mm256_set1_epi32(-126), ki);
    __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    __m256 scale = _mm256_castsi256_ps(bits);
    __m256 r = _mm256_mul_ps(p, scale);
    r = _mm256_blendv_ps(r, _mm256_set1_ps(INFINITY), _mm256_castsi256_ps(over));
    r = _mm256_blendv_ps(r, _mm256_setzero_ps(), _mm256_castsi256_ps(under));
    return r;
}

static __m256 spear_silu8_avx2(__m256 x)
{
    __m256 e = spear_exp2_fast8(_mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), _mm256_set1_ps(SPEAR_LOG2E)));
    __m256 r = _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0f), e));
    /* NaN in, NaN out: the clamp above would otherwise turn it into 0 */
    return _mm256_blendv_ps(r, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}
#endif

/* Array level: the fast approximation is opt-in via `fast`. */
static void spear_silu_array(const float *in, float *out, size_t n, int fast)
{
    size_t i = 0;
#if defined(__AVX2__)
    if (fast && spear_have_avx2()) {
        for (; i + 8 <= n; i += 8) {
            __m256 r = spear_silu8_avx2(_mm256_loadu_ps(in + i));
            _mm256_storeu_ps(out + i, r);
        }
    }
#endif
    for (; i < n; i++) out[i] = fast ? spear_silu_fast(in[i]) : spear_silu_ref(in[i]);
}

/* ---------------------------------------------------------------- BF16 */

static uint16_t spear_f32_to_bf16(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    /* round-to-nearest-even on the 16 dropped bits; NaN stays NaN */
    uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}

static float spear_bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* out = bf16( silu(bf16(gate)) * bf16(up) ), f32 accumulation. */
static void spear_swiglu_scalar(const uint16_t *gate, const uint16_t *up, uint16_t *out, size_t n, int fast)
{
    for (size_t i = 0; i < n; i++) {
        float g = spear_bf16_to_f32(gate[i]);
        float u = spear_bf16_to_f32(up[i]);
        float s = fast ? spear_silu_fast(g) : spear_silu_ref(g);
        out[i] = spear_f32_to_bf16(s * u);
    }
}

#if defined(__AVX2__)
static __m256i spear_bf16_to_f32x8(__m128i b)
{
    return _mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16);
}

static __m128i spear_f32_to_bf16x8(__m256 x)
{
    __m256i u = _mm256_castps_si256(x);
    __m256i rounded = _mm256_add_epi32(
        _mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)),
        _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1)));
    __m256i hi = _mm256_srli_epi32(rounded, 16);
    __m128i lo16 = _mm256_castsi256_si128(hi);
    __m128i hi16 = _mm256_extracti128_si256(hi, 1);
    return _mm_packus_epi32(lo16, hi16);
}
#endif

static void spear_swiglu_bf16(const uint16_t *gate, const uint16_t *up, uint16_t *out, size_t n, int fast)
{
    size_t i = 0;
#if defined(__AVX2__)
    if (fast && spear_have_avx2()) {
        for (; i + 8 <= n; i += 8) {
            __m256 g = _mm256_castsi256_ps(spear_bf16_to_f32x8(_mm_loadu_si128((const __m128i *)(gate + i))));
            __m256 u = _mm256_castsi256_ps(spear_bf16_to_f32x8(_mm_loadu_si128((const __m128i *)(up + i))));
            __m256 s = spear_silu8_avx2(g);
            _mm_storeu_si128((__m128i *)(out + i), spear_f32_to_bf16x8(_mm256_mul_ps(s, u)));
        }
    }
#endif
    for (; i < n; i++) {
        float g = spear_bf16_to_f32(gate[i]);
        float u = spear_bf16_to_f32(up[i]);
        float s = fast ? spear_silu_fast(g) : spear_silu_ref(g);
        out[i] = spear_f32_to_bf16(s * u);
    }
}

#endif /* SPEAR_FUSED_H */
