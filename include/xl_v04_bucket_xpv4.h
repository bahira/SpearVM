#ifndef XL_V04_BUCKET_XPV4_H
#define XL_V04_BUCKET_XPV4_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef XL_XPV4_D
#define XL_XPV4_D 64
#endif
#ifndef XL_XPV4_CHUNK_SZ
#define XL_XPV4_CHUNK_SZ 16
#endif
#define XL_MERSENNE_61 ((1ULL << 61) - 1ULL)

static inline uint64_t xl_mod61_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= XL_MERSENNE_61) ? (s - XL_MERSENNE_61) : s;
}

static inline uint64_t xl_mod61_mul(uint64_t a, uint64_t b) {
    __uint128_t prod = (__uint128_t)a * (__uint128_t)b;
    uint64_t lo = (uint64_t)(prod & XL_MERSENNE_61);
    uint64_t hi = (uint64_t)(prod >> 61);
    return xl_mod61_add(lo, hi);
}

typedef struct {
    int8_t  L_q[XL_XPV4_D];
    int8_t  U_q[XL_XPV4_D];
    int8_t  mu_q[XL_XPV4_D];
    float   scale;
    float   mu_scale;
    float   radius;
    int8_t  k_i8[XL_XPV4_CHUNK_SZ][XL_XPV4_D];
} xl_xpv4_chunk_t;

static inline float xl_xpv4_dual_ub_chunk(
    const xl_xpv4_chunk_t *c,
    const int16_t q_i16[XL_XPV4_D],
    float q_scale,
    float q_l1_err,
    float q_l2_norm,
    float inv_sqrt_d
) {
    int64_t box_acc = 0;
    int64_t ball_acc = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        int32_t qd = (int32_t)q_i16[d];
        int32_t edge = (qd >= 0) ? (int32_t)c->U_q[d] : (int32_t)c->L_q[d];
        box_acc  += (int64_t)qd * (int64_t)edge;
        ball_acc += (int64_t)qd * (int64_t)c->mu_q[d];
    }
    float slack_box  = (127.0f * q_l1_err * c->scale) * inv_sqrt_d;
    float slack_ball = (127.0f * q_l1_err * c->mu_scale + q_l2_norm * c->radius) * inv_sqrt_d;
    float ub_box  = (float)box_acc  * (q_scale * c->scale)    * inv_sqrt_d + slack_box;
    float ub_ball = (float)ball_acc * (q_scale * c->mu_scale) * inv_sqrt_d + slack_ball;
    float ub = (ub_box < ub_ball) ? ub_box : ub_ball;
    return ub + fabsf(ub) * 1.0e-5f;
}

static inline int64_t xl_bucket_dot_i8_i16_exact(
    const int8_t k[XL_XPV4_D],
    const int16_t q_i16[XL_XPV4_D]
) {
#if defined(__AVX2__) && (XL_XPV4_D % 16 == 0)
    __m256i sum_lo = _mm256_setzero_si256();
    __m256i sum_hi = _mm256_setzero_si256();
    for (int d = 0; d < XL_XPV4_D; d += 16) {
        __m128i k8 = _mm_loadu_si128((const __m128i *)(k + d));
        __m256i k16 = _mm256_cvtepi8_epi16(k8);
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q_i16 + d));
        __m256i prod = _mm256_madd_epi16(k16, q16);
        __m256i p_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
        __m256i p_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
        sum_lo = _mm256_add_epi64(sum_lo, p_lo);
        sum_hi = _mm256_add_epi64(sum_hi, p_hi);
    }
    __m256i sum = _mm256_add_epi64(sum_lo, sum_hi);
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sum);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
#else
    int64_t acc = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        acc += (int64_t)q_i16[d] * (int64_t)k[d];
    }
    return acc;
#endif
}

static inline int xl_freivalds_verify_dot(
    const int8_t k[XL_XPV4_D],
    const int16_t q_i16[XL_XPV4_D],
    int64_t claimed_acc
) {
    uint64_t lhs = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        uint64_t qm = (q_i16[d] >= 0) ? (uint64_t)q_i16[d] : (XL_MERSENNE_61 - (uint64_t)(-q_i16[d]));
        uint64_t km = (k[d] >= 0) ? (uint64_t)k[d] : (XL_MERSENNE_61 - (uint64_t)(-k[d]));
        lhs = xl_mod61_add(lhs, xl_mod61_mul(qm, km));
    }
    uint64_t rhs = (claimed_acc >= 0) ? ((uint64_t)claimed_acc % XL_MERSENNE_61)
                                      : (XL_MERSENNE_61 - ((uint64_t)(-claimed_acc) % XL_MERSENNE_61));
    return (lhs == rhs) ? 1 : 0;
}

typedef struct {
    int64_t best_acc;
    float   best_score;
    size_t  best_idx;
    size_t  chunks_opened;
    int     freivalds_ok;
} xl_xpv4_bucket_result_t;

static inline xl_xpv4_bucket_result_t xl_xpv4_bucket_argmax(
    const xl_xpv4_chunk_t *chunks,
    size_t num_chunks,
    const int16_t q_i16[XL_XPV4_D],
    float q_scale,
    float q_l1_err,
    float q_l2_norm
) {
    xl_xpv4_bucket_result_t res;
    res.best_acc = INT64_MIN;
    res.best_score = -1.0e30f;
    res.best_idx = 0;
    res.chunks_opened = 0;
    res.freivalds_ok = 0;
    const float inv_sqrt_d = 1.0f / sqrtf((float)XL_XPV4_D);
    for (size_t c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const xl_xpv4_chunk_t *c = &chunks[c_idx];
        float ub = xl_xpv4_dual_ub_chunk(c, q_i16, q_scale, q_l1_err, q_l2_norm, inv_sqrt_d);
        if (ub < res.best_score) continue;
        res.chunks_opened++;
        const float factor = (q_scale * c->scale) * inv_sqrt_d;
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            int64_t acc = xl_bucket_dot_i8_i16_exact(c->k_i8[t], q_i16);
            float score = (float)acc * factor;
            if (score > res.best_score) {
                res.best_score = score;
                res.best_acc   = acc;
                res.best_idx   = c_idx * XL_XPV4_CHUNK_SZ + (size_t)t;
            }
        }
    }
    if (num_chunks > 0) {
        size_t bc = res.best_idx / XL_XPV4_CHUNK_SZ;
        size_t bt = res.best_idx % XL_XPV4_CHUNK_SZ;
        res.freivalds_ok = xl_freivalds_verify_dot(chunks[bc].k_i8[bt], q_i16, res.best_acc);
    }
    return res;
}

#endif
