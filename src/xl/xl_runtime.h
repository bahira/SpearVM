/* XL runtime v0.1 - small, dependency-free C99 helpers.
 *
 * Contract: XL is a fast-math language by default (the benchmark build uses
 * -ffast-math). Kernels that need IEEE semantics must avoid reassociation-
 * sensitive reductions or be compiled with --strict.
 */
#ifndef XL_RUNTIME_H
#define XL_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef XL_EXPORT
#if defined(_WIN32)
#define XL_EXPORT
#else
#define XL_EXPORT __attribute__((visibility("default")))
#endif
#endif

/* ---- bit reinterpretation (no UB through unions) ---- */
static inline uint32_t xl_bits_f32(float x) { uint32_t u; memcpy(&u, &x, 4); return u; }
static inline float xl_from_bits_f32(uint32_t u) { float x; memcpy(&x, &u, 4); return x; }

/* ---- deterministic PRNG (Numerical Recipes LCG) ---- */
static inline uint32_t xl_lcg_next(uint32_t s) { return s * 1664525u + 1013904223u; }

/* ---- integer helpers ---- */
static inline int xl_popcount(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int c = 0;
    while (x) { x &= x - 1; ++c; }
    return c;
#endif
}

/* ---- clamp ----
 * Typed inline functions behind a _Generic macro: each argument is evaluated
 * exactly once (a plain macro would evaluate it up to three times). Integer
 * arguments are promoted to int64_t, the widest type the macro can carry. */
static inline float xl_clamp_f(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline double xl_clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline int64_t xl_clamp_i(int64_t x, int64_t lo, int64_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
#define xl_clamp(x, lo, hi) _Generic((x), \
    float: xl_clamp_f, double: xl_clamp_d, \
    default: xl_clamp_i)(x, lo, hi)

/* ---- activations ---- */
static inline float xl_sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline double xl_sigmoid_d(double x) { return 1.0 / (1.0 + exp(-x)); }

/* ---- SuperSpear-derived AI primitives (f32 precision) ---- */
static inline float xl_softplus(float x) {
    float e = x > 30.0f ? x : logf(fmaxf(1.0f + expf(x), 1e-30f));
    return e < 0.0f ? 0.0f : e;
}
static inline float xl_mish(float x) { return x * tanhf(xl_softplus(x)); }
static inline float xl_swiglu(float g, float u) { return u * (g / (1.0f + expf(-g))); }
static inline float xl_normcdf(float x) { return 0.5f * (1.0f + erff(x * 0.7071067811865476f)); }
static inline float xl_huber(float x) {
    float a = fabsf(x), b = a < 1.0f ? a : 1.0f;
    return 0.5f * b * b + (a - b);
}
static inline float xl_smoothstep(float x) { return x * x * (3.0f - 2.0f * x); }
static inline float xl_smootherstep(float x) { return x * x * x * (x * (6.0f * x - 15.0f) + 10.0f); }
static inline float xl_lorentz(float beta) { return 1.0f / sqrtf(fabsf(1.0f - beta * beta)); }

/* ---- fast exp (degree-7 reduced-range polynomial, ~6e-9 relative) ----
 * Range reduction: exp(x) = 2^n * exp(r), r in [-ln2/2, ln2/2].
 * Unlike expf() this is pure arithmetic, so GCC can vectorize it.
 */
static inline float xl_exp_fast(float x) {
    /* branchless clamp (not early returns): keeps the kernel vectorizable */
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    float n = floorf(x * 1.4426950408889634f + 0.5f);
    float r = x - n * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666667f +
              r * (0.008333333f + r * (0.0013888889f + r * 0.0001984127f))))));
    union { uint32_t u; float f; } v;
    int k = (int)n;
    k = k < -126 ? -126 : (k > 127 ? 127 : k);
    v.u = (uint32_t)(k + 127) << 23;
    return p * v.f;}

static inline float xl_tanh_fast(float x) {
    x = x < -15.0f ? -15.0f : (x > 15.0f ? 15.0f : x);
    float e = xl_exp_fast(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}
static inline float xl_sigmoid_fast(float x) { return 1.0f / (1.0f + xl_exp_fast(-x)); }
static inline float xl_silu_fast(float x) { return x * xl_sigmoid_fast(x); }
static inline float xl_gelu_fast(float x) {
    float u = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + xl_tanh_fast(u));
}

#endif /* XL_RUNTIME_H */
