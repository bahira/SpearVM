/* SPDX-License-Identifier: MIT */
#ifndef XL_V04_BUCKET_XPV4_H
#define XL_V04_BUCKET_XPV4_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#include <limits.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#define XL_V04_BUCKET_XPV4_ABI_VERSION 0x00040101u

#ifndef XL_XPV4_D
#define XL_XPV4_D 64
#endif
#ifndef XL_XPV4_CHUNK_SZ
#define XL_XPV4_CHUNK_SZ 16
#endif
#ifndef XL_XPV4_SP_CHUNKS
#define XL_XPV4_SP_CHUNKS 16
#endif

#define XL_XPV4_SP_SZ (XL_XPV4_SP_CHUNKS * XL_XPV4_CHUNK_SZ)
#define XL_MERSENNE_61 ((1ULL << 61) - 1ULL)

/* --- Portable F_{2^61 - 1} Arithmetic (GCC/Clang/MSVC/Strict C99) --- */

static inline uint64_t xl_mod61_reduce_u64(uint64_t x) {
    uint64_t r = (x & XL_MERSENNE_61) + (x >> 61);
    return (r >= XL_MERSENNE_61) ? (r - XL_MERSENNE_61) : r;
}

static inline uint64_t xl_mod61_add(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= XL_MERSENNE_61) ? (s - XL_MERSENNE_61) : s;
}

static inline uint64_t xl_mod61_from_i64(int64_t v) {
    if (v >= 0) {
        return xl_mod61_reduce_u64((uint64_t)v);
    }
    /* Unsigned negation avoids signed overflow UB on INT64_MIN */
    uint64_t mag = (~(uint64_t)v) + 1ULL;
    uint64_t r = xl_mod61_reduce_u64(mag);
    return (r == 0ULL) ? 0ULL : (XL_MERSENNE_61 - r);
}

#if defined(__SIZEOF_INT128__) && !defined(XL_FORCE_PORTABLE_MOD61)
__extension__ typedef unsigned __int128 xl_u128_t;
#endif

static inline uint64_t xl_mod61_mul(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__) && !defined(XL_FORCE_PORTABLE_MOD61)
    xl_u128_t prod = (xl_u128_t)a * (xl_u128_t)b;
    uint64_t lo = (uint64_t)(prod & XL_MERSENNE_61);
    uint64_t hi = (uint64_t)(prod >> 61);
    return xl_mod61_reduce_u64(lo + hi);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(a, b, &hi);
    uint64_t lo61 = lo & XL_MERSENNE_61;
    uint64_t hi61 = (hi << 3) | (lo >> 61);
    return xl_mod61_reduce_u64(lo61 + hi61);
#else
    /* Pure ISO C99 fallback: a, b < 2^61 */
    uint64_t a_lo = a & ((1ULL << 30) - 1ULL);
    uint64_t a_hi = a >> 30;
    uint64_t b_lo = b & ((1ULL << 30) - 1ULL);
    uint64_t b_hi = b >> 30;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi + a_hi * b_lo;
    uint64_t p2 = a_hi * b_hi;
    /* p2 * 2^60 = (p2 >> 1) * 2^61 + (p2 & 1) * 2^60 == (p2 >> 1) + ((p2 & 1) << 60) mod (2^61-1) */
    uint64_t t2 = xl_mod61_reduce_u64((p2 >> 1) + ((p2 & 1ULL) << 60));
    /* p1 * 2^30: split p1 into top (>>31) and low (& (2^31-1)) */
    uint64_t t1 = xl_mod61_reduce_u64((p1 >> 31) + ((p1 & ((1ULL << 31) - 1ULL)) << 30));
    uint64_t t0 = xl_mod61_reduce_u64(p0);
    return xl_mod61_add(xl_mod61_add(t0, t1), t2);
#endif
}

/* --- Data Structures (AoS legacy + SoA 3-Tier Super-Page 256) --- */

typedef struct {
    int8_t  L_q[XL_XPV4_D];
    int8_t  U_q[XL_XPV4_D];
    int8_t  mu_q[XL_XPV4_D];
    float   scale;
    float   mu_scale;
    float   radius;
} xl_xpv4_meta_t;

typedef struct {
    int8_t  L_q[XL_XPV4_D];
    int8_t  U_q[XL_XPV4_D];
    int8_t  mu_q[XL_XPV4_D];
    float   scale;
    float   mu_scale;
    float   radius;
    int8_t  k_i8[XL_XPV4_CHUNK_SZ][XL_XPV4_D];
} xl_xpv4_chunk_t;

typedef struct {
    const xl_xpv4_meta_t *sp_meta;     /* Tier 1: ceil(num_chunks / XL_XPV4_SP_CHUNKS) super-pages */
    const xl_xpv4_meta_t *chunk_meta;  /* Tier 2: num_chunks contiguous chunk metadata */
    const int8_t         *k_payload;   /* Tier 3: num_chunks * XL_XPV4_CHUNK_SZ * XL_XPV4_D bytes (full/padded chunks) */
    size_t                num_chunks;
    size_t                num_sp;
} xl_xpv4_soa_index_t;

typedef struct {
    int16_t q_i16[XL_XPV4_D];
    int16_t q_pos_mask[XL_XPV4_D]; /* 0xFFFF if q_i16[d] >= 0, else 0x0000 */
    float   q_scale;
    float   q_l1_err;
    float   q_l2_norm;
    float   inv_sqrt_d;
} xl_xpv4_query_prep_t;

static inline void xl_xpv4_prep_query(
    xl_xpv4_query_prep_t *qp,
    const int16_t q_i16[XL_XPV4_D],
    float q_scale,
    float q_l1_err,
    float q_l2_norm
) {
    qp->q_scale = q_scale;
    qp->q_l1_err = q_l1_err;
    qp->q_l2_norm = q_l2_norm;
    qp->inv_sqrt_d = 1.0f / sqrtf((float)XL_XPV4_D);
    for (int d = 0; d < XL_XPV4_D; ++d) {
        qp->q_i16[d] = q_i16[d];
        qp->q_pos_mask[d] = (q_i16[d] >= 0) ? (int16_t)(-1) : (int16_t)0;
    }
}

/* --- Provably Bit-Exact Bucket-Factored Dot Product (AVX2 / NEON / Scalar) --- */

static inline int64_t xl_bucket_dot_i8_i16_exact(
    const int8_t k[XL_XPV4_D],
    const int16_t q_i16[XL_XPV4_D]
) {
#if defined(__AVX2__) && (XL_XPV4_D % 16 == 0) && (XL_XPV4_D <= 4080)
    /* Provably overflow-free in int32: max pair = 2*128*32768 = 8,388,608; 255*8,388,608 < INT32_MAX */
    __m256i sum32 = _mm256_setzero_si256();
    for (int d = 0; d < XL_XPV4_D; d += 16) {
        __m128i k8  = _mm_loadu_si128((const __m128i *)(k + d));
        __m256i k16 = _mm256_cvtepi8_epi16(k8);
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q_i16 + d));
        __m256i prod = _mm256_madd_epi16(k16, q16);
        sum32 = _mm256_add_epi32(sum32, prod);
    }
    __m256i s_lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32));
    __m256i s_hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(sum32, 1));
    __m256i sum64 = _mm256_add_epi64(s_lo, s_hi);
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sum64);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
#elif defined(__AVX2__) && (XL_XPV4_D % 16 == 0)
    __m256i sum_lo = _mm256_setzero_si256();
    __m256i sum_hi = _mm256_setzero_si256();
    for (int d = 0; d < XL_XPV4_D; d += 16) {
        __m128i k8  = _mm_loadu_si128((const __m128i *)(k + d));
        __m256i k16 = _mm256_cvtepi8_epi16(k8);
        __m256i q16 = _mm256_loadu_si256((const __m256i *)(q_i16 + d));
        __m256i prod = _mm256_madd_epi16(k16, q16);
        sum_lo = _mm256_add_epi64(sum_lo, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod)));
        sum_hi = _mm256_add_epi64(sum_hi, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1)));
    }
    __m256i sum64 = _mm256_add_epi64(sum_lo, sum_hi);
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, sum64);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && (XL_XPV4_D % 8 == 0) && (XL_XPV4_D <= 4080)
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    for (int d = 0; d < XL_XPV4_D; d += 8) {
        int8x8_t  k8  = vld1_s8(k + d);
        int16x8_t k16 = vmovl_s8(k8);
        int16x8_t q16 = vld1q_s16(q_i16 + d);
        acc0 = vmlal_s16(acc0, vget_low_s16(k16), vget_low_s16(q16));
        acc1 = vmlal_s16(acc1, vget_high_s16(k16), vget_high_s16(q16));
    }
    /* Widen BEFORE summing acc0+acc1 to stay overflow-free up to D<=4080 */
    int64x2_t s64 = vaddq_s64(vpaddlq_s32(acc0), vpaddlq_s32(acc1));
    return vgetq_lane_s64(s64, 0) + vgetq_lane_s64(s64, 1);
#else
    int64_t acc = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        acc += (int64_t)q_i16[d] * (int64_t)k[d];
    }
    return acc;
#endif
}

/* --- Vectorized Dual-Bound Upper Bound (Box + Ball) --- */

static inline float xl_xpv4_dual_ub_meta_prep(
    const xl_xpv4_meta_t *m,
    const xl_xpv4_query_prep_t *qp
) {
    int64_t box_acc = 0;
    int64_t ball_acc = 0;
#if defined(__AVX2__) && (XL_XPV4_D % 16 == 0) && (XL_XPV4_D <= 4080)
    __m256i box32  = _mm256_setzero_si256();
    __m256i ball32 = _mm256_setzero_si256();
    for (int d = 0; d < XL_XPV4_D; d += 16) {
        __m256i q16   = _mm256_loadu_si256((const __m256i *)(qp->q_i16 + d));
        __m256i mask  = _mm256_loadu_si256((const __m256i *)(qp->q_pos_mask + d));
        __m256i L16   = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(m->L_q + d)));
        __m256i U16   = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(m->U_q + d)));
        __m256i mu16  = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(m->mu_q + d)));
        __m256i edge  = _mm256_blendv_epi8(L16, U16, mask);
        box32  = _mm256_add_epi32(box32,  _mm256_madd_epi16(edge, q16));
        ball32 = _mm256_add_epi32(ball32, _mm256_madd_epi16(mu16, q16));
    }
    int64_t b_lanes[4], c_lanes[4];
    __m256i box64  = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(box32)),
                                      _mm256_cvtepi32_epi64(_mm256_extracti128_si256(box32, 1)));
    __m256i ball64 = _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(ball32)),
                                      _mm256_cvtepi32_epi64(_mm256_extracti128_si256(ball32, 1)));
    _mm256_storeu_si256((__m256i *)b_lanes, box64);
    _mm256_storeu_si256((__m256i *)c_lanes, ball64);
    box_acc  = b_lanes[0] + b_lanes[1] + b_lanes[2] + b_lanes[3];
    ball_acc = c_lanes[0] + c_lanes[1] + c_lanes[2] + c_lanes[3];
#else
    for (int d = 0; d < XL_XPV4_D; ++d) {
        int32_t qd = (int32_t)qp->q_i16[d];
        int32_t edge = (qd >= 0) ? (int32_t)m->U_q[d] : (int32_t)m->L_q[d];
        box_acc  += (int64_t)qd * (int64_t)edge;
        ball_acc += (int64_t)qd * (int64_t)m->mu_q[d];
    }
#endif
    const float factor_box  = (qp->q_scale * m->scale)    * qp->inv_sqrt_d;
    const float factor_ball = (qp->q_scale * m->mu_scale) * qp->inv_sqrt_d;
    const float slack_box   = (128.0f * qp->q_l1_err * m->scale) * qp->inv_sqrt_d;
    const float slack_ball  = (128.0f * qp->q_l1_err * m->mu_scale + qp->q_l2_norm * m->radius) * qp->inv_sqrt_d;
    const float ub_box      = (float)box_acc  * factor_box  + slack_box;
    const float ub_ball     = (float)ball_acc * factor_ball + slack_ball;
    const float ub          = (ub_box < ub_ball) ? ub_box : ub_ball;
    /* Outward rounding guard: relative + non-zero additive floor for ub ~ 0 */
    return ub + fabsf(ub) * 1.0e-5f + 1.0e-6f;
}

/* Legacy v0.4.0 compatible wrapper */
static inline float xl_xpv4_dual_ub_chunk(
    const xl_xpv4_chunk_t *c,
    const int16_t q_i16[XL_XPV4_D],
    float q_scale,
    float q_l1_err,
    float q_l2_norm,
    float inv_sqrt_d
) {
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, q_l1_err, q_l2_norm);
    qp.inv_sqrt_d = inv_sqrt_d;
    xl_xpv4_meta_t m;
    memcpy(&m, c, sizeof(m));
    return xl_xpv4_dual_ub_meta_prep(&m, &qp);
}

/* --- Freivalds Verification over F_{2^61 - 1} (Single & Batch) --- */

static inline int xl_freivalds_verify_dot(
    const int8_t k[XL_XPV4_D],
    const int16_t q_i16[XL_XPV4_D],
    int64_t claimed_acc
) {
    uint64_t lhs = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        uint64_t qm = xl_mod61_from_i64((int64_t)q_i16[d]);
        uint64_t km = xl_mod61_from_i64((int64_t)k[d]);
        lhs = xl_mod61_add(lhs, xl_mod61_mul(qm, km));
    }
    uint64_t rhs = xl_mod61_from_i64(claimed_acc);
    return (lhs == rhs) ? 1 : 0;
}

/* True O(M*D) Batch Freivalds certificate: checks r^T * claimed_accs == (r^T * K) * q mod (2^61 - 1) */
static inline int xl_freivalds_verify_batch(
    const int8_t *k_rows,          /* M x XL_XPV4_D row-major */
    size_t M,
    const int16_t q_i16[XL_XPV4_D],
    const int64_t *claimed_accs,   /* M accumulators */
    uint64_t seed
) {
    uint64_t rk[XL_XPV4_D];
    memset(rk, 0, sizeof(rk));
    uint64_t rhs = 0;
    uint64_t st = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < M; ++i) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        uint64_t r = xl_mod61_reduce_u64(st);
        if (r == 0ULL) r = 1ULL;
        rhs = xl_mod61_add(rhs, xl_mod61_mul(r, xl_mod61_from_i64(claimed_accs[i])));
        const int8_t *row = k_rows + i * (size_t)XL_XPV4_D;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            uint64_t km = xl_mod61_from_i64((int64_t)row[d]);
            rk[d] = xl_mod61_add(rk[d], xl_mod61_mul(r, km));
        }
    }
    uint64_t lhs = 0;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        lhs = xl_mod61_add(lhs, xl_mod61_mul(rk[d], xl_mod61_from_i64((int64_t)q_i16[d])));
    }
    return (lhs == rhs) ? 1 : 0;
}

/* --- Argmax (AoS Legacy + SoA 3-Tier Super-Page 256) --- */

typedef struct {
    int64_t best_acc;
    float   best_score;
    size_t  best_idx;
    size_t  sp_opened;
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
    res.best_score = -INFINITY;
    res.best_idx = 0;
    res.sp_opened = 0;
    res.chunks_opened = 0;
    res.freivalds_ok = (num_chunks == 0) ? 1 : 0;
    if (num_chunks == 0) return res;
    if (!chunks || !q_i16) return res;

    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, q_l1_err, q_l2_norm);
    int has_best = 0;

    for (size_t c_idx = 0; c_idx < num_chunks; ++c_idx) {
        const xl_xpv4_chunk_t *c = &chunks[c_idx];
        xl_xpv4_meta_t cm;
        memcpy(&cm, c, sizeof(cm));
        float ub = xl_xpv4_dual_ub_meta_prep(&cm, &qp);
        if (has_best && ub < res.best_score) continue;
        res.chunks_opened++;
        const float factor = (qp.q_scale * c->scale) * qp.inv_sqrt_d;
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            int64_t acc = xl_bucket_dot_i8_i16_exact(c->k_i8[t], qp.q_i16);
            float score = (float)acc * factor;
            if (!has_best || score > res.best_score) {
                has_best = 1;
                res.best_score = score;
                res.best_acc   = acc;
                res.best_idx   = c_idx * XL_XPV4_CHUNK_SZ + (size_t)t;
            }
        }
    }
    if (!has_best) return res;
    size_t bc = res.best_idx / XL_XPV4_CHUNK_SZ;
    size_t bt = res.best_idx % XL_XPV4_CHUNK_SZ;
    res.freivalds_ok = xl_freivalds_verify_dot(chunks[bc].k_i8[bt], qp.q_i16, res.best_acc);
    return res;
}

/* --- Best-First Super-Page Scheduler (O(num_sp), zero heap alloc up to 2048 SP = 512K tokens) --- */
#ifndef XL_XPV4_MAX_BF_SP
#define XL_XPV4_MAX_BF_SP 2048
#endif

typedef struct {
    float  ub;
    size_t sp;
} xl_xpv4_sp_cand_t;

static inline void xl_xpv4_sort_sp_desc(xl_xpv4_sp_cand_t *arr, size_t n) {
    /* Insertion sort is optimal for small n (e.g. 64..256 SP); shell/comb for larger */
    for (size_t gap = n >> 1; gap > 0; gap >>= 1) {
        for (size_t i = gap; i < n; ++i) {
            xl_xpv4_sp_cand_t tmp = arr[i];
            size_t j = i;
            while (j >= gap && arr[j - gap].ub < tmp.ub) {
                arr[j] = arr[j - gap];
                j -= gap;
            }
            arr[j] = tmp;
        }
    }
}

static inline xl_xpv4_bucket_result_t xl_xpv4_soa_argmax(
    const xl_xpv4_soa_index_t *idx,
    const xl_xpv4_query_prep_t *qp
) {
    xl_xpv4_bucket_result_t res;
    res.best_acc = INT64_MIN;
    res.best_score = -INFINITY;
    res.best_idx = 0;
    res.sp_opened = 0;
    res.chunks_opened = 0;
    res.freivalds_ok = 0;
    if (!idx || !qp) return res;
    if (idx->num_chunks == 0) {
        res.freivalds_ok = 1;
        return res;
    }
    if (!idx->sp_meta || !idx->chunk_meta || !idx->k_payload) return res;
    const size_t expected_sp = (idx->num_chunks + (size_t)XL_XPV4_SP_CHUNKS - 1u) / (size_t)XL_XPV4_SP_CHUNKS;
    if (idx->num_sp < expected_sp) return res;
    const size_t num_sp = expected_sp;

    xl_xpv4_sp_cand_t sp_cands[XL_XPV4_MAX_BF_SP];
    int use_bf = (num_sp <= XL_XPV4_MAX_BF_SP);
    if (use_bf) {
        for (size_t sp = 0; sp < num_sp; ++sp) {
            sp_cands[sp].ub = xl_xpv4_dual_ub_meta_prep(&idx->sp_meta[sp], qp);
            sp_cands[sp].sp = sp;
        }
        xl_xpv4_sort_sp_desc(sp_cands, num_sp);
    }

    int has_best = 0;
    for (size_t ord = 0; ord < num_sp; ++ord) {
        size_t sp;
        float sp_ub;
        if (use_bf) {
            sp = sp_cands[ord].sp;
            sp_ub = sp_cands[ord].ub;
            if (has_best && sp_ub < res.best_score) break; /* Sorted descending: all remaining SPs are provably pruned */
        } else {
            sp = ord;
            sp_ub = xl_xpv4_dual_ub_meta_prep(&idx->sp_meta[sp], qp);
            if (has_best && sp_ub < res.best_score) continue;
        }
        res.sp_opened++;

        size_t c_start = sp * (size_t)XL_XPV4_SP_CHUNKS;
        if (c_start >= idx->num_chunks) continue;
        size_t c_end   = c_start + (size_t)XL_XPV4_SP_CHUNKS;
        if (c_end > idx->num_chunks) c_end = idx->num_chunks;

        for (size_t c_idx = c_start; c_idx < c_end; ++c_idx) {
            const xl_xpv4_meta_t *cm = &idx->chunk_meta[c_idx];
            float c_ub = xl_xpv4_dual_ub_meta_prep(cm, qp);
            if (has_best && c_ub < res.best_score) continue;
            res.chunks_opened++;

            const float factor = (qp->q_scale * cm->scale) * qp->inv_sqrt_d;
            const int8_t *base = idx->k_payload + c_idx * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D;
            for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
                const int8_t *kt = base + (size_t)t * (size_t)XL_XPV4_D;
                int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
                float score = (float)acc * factor;
                if (!has_best || score > res.best_score) {
                    has_best = 1;
                    res.best_score = score;
                    res.best_acc   = acc;
                    res.best_idx   = c_idx * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
                }
            }
        }
    }
    if (!has_best) return res;
    const int8_t *win_k = idx->k_payload + res.best_idx * (size_t)XL_XPV4_D;
    res.freivalds_ok = xl_freivalds_verify_dot(win_k, qp->q_i16, res.best_acc);
    return res;
}

/* --- Exact Top-K with Best-First 3-Tier SoA Pruning + Freivalds Verification --- */

typedef struct {
    int64_t acc;
    float   score;
    size_t  idx;
} xl_xpv4_cand_t;

typedef struct {
    size_t sp_opened;
    size_t chunks_opened;
    size_t count;
    int    freivalds_ok;
} xl_xpv4_topk_stats_t;

static inline xl_xpv4_topk_stats_t xl_xpv4_soa_topk(
    const xl_xpv4_soa_index_t *idx,
    const xl_xpv4_query_prep_t *qp,
    xl_xpv4_cand_t *out_topk, /* caller-provided buffer of size >= K (kept sorted desc) */
    size_t K
) {
    xl_xpv4_topk_stats_t st;
    st.sp_opened = 0;
    st.chunks_opened = 0;
    st.count = 0;
    st.freivalds_ok = 0;
    if (!idx || !qp) return st;
    if (idx->num_chunks == 0 || K == 0) {
        st.freivalds_ok = 1;
        return st;
    }
    if (!out_topk || !idx->sp_meta || !idx->chunk_meta || !idx->k_payload) return st;
    const size_t expected_sp = (idx->num_chunks + (size_t)XL_XPV4_SP_CHUNKS - 1u) / (size_t)XL_XPV4_SP_CHUNKS;
    if (idx->num_sp < expected_sp) return st;
    const size_t num_sp = expected_sp;
    st.freivalds_ok = 1;

    xl_xpv4_sp_cand_t sp_cands[XL_XPV4_MAX_BF_SP];
    int use_bf = (num_sp <= XL_XPV4_MAX_BF_SP);
    if (use_bf) {
        for (size_t sp = 0; sp < num_sp; ++sp) {
            sp_cands[sp].ub = xl_xpv4_dual_ub_meta_prep(&idx->sp_meta[sp], qp);
            sp_cands[sp].sp = sp;
        }
        xl_xpv4_sort_sp_desc(sp_cands, num_sp);
    }

    float threshold = -INFINITY;

    for (size_t ord = 0; ord < num_sp; ++ord) {
        size_t sp;
        if (use_bf) {
            sp = sp_cands[ord].sp;
            if (st.count == K && sp_cands[ord].ub < threshold) break;
        } else {
            sp = ord;
            if (st.count == K && xl_xpv4_dual_ub_meta_prep(&idx->sp_meta[sp], qp) < threshold) continue;
        }
        st.sp_opened++;

        size_t c_start = sp * (size_t)XL_XPV4_SP_CHUNKS;
        if (c_start >= idx->num_chunks) continue;
        size_t c_end   = c_start + (size_t)XL_XPV4_SP_CHUNKS;
        if (c_end > idx->num_chunks) c_end = idx->num_chunks;

        for (size_t c_idx = c_start; c_idx < c_end; ++c_idx) {
            const xl_xpv4_meta_t *cm = &idx->chunk_meta[c_idx];
            if (st.count == K) {
                float c_ub = xl_xpv4_dual_ub_meta_prep(cm, qp);
                if (c_ub < threshold) continue;
            }
            st.chunks_opened++;

            const float factor = (qp->q_scale * cm->scale) * qp->inv_sqrt_d;
            const int8_t *base = idx->k_payload + c_idx * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D;
            for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
                const int8_t *kt = base + (size_t)t * (size_t)XL_XPV4_D;
                int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
                float score = (float)acc * factor;
                if (st.count < K || score > threshold) {
                    size_t pos = (st.count < K) ? st.count++ : (K - 1);
                    while (pos > 0 && score > out_topk[pos - 1].score) {
                        out_topk[pos] = out_topk[pos - 1];
                        pos--;
                    }
                    out_topk[pos].score = score;
                    out_topk[pos].acc   = acc;
                    out_topk[pos].idx   = c_idx * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
                    if (st.count == K) threshold = out_topk[K - 1].score;
                }
            }
        }
    }

    for (size_t i = 0; i < st.count; ++i) {
        const int8_t *ki = idx->k_payload + out_topk[i].idx * (size_t)XL_XPV4_D;
        if (!xl_freivalds_verify_dot(ki, qp->q_i16, out_topk[i].acc)) {
            st.freivalds_ok = 0;
            break;
        }
    }
    return st;
}

/* --- M10: XPv4-ADAPTIVE (probe top P<=2 SPs; fall back to sequential linear scan if pruning < 12.5%) --- */

static inline xl_xpv4_bucket_result_t xl_xpv4_flat_argmax_i8_i16(
    const int8_t *payload,
    size_t num_tokens,
    const xl_xpv4_query_prep_t *qp,
    float key_scale
) {
    xl_xpv4_bucket_result_t res;
    res.best_acc = INT64_MIN;
    res.best_score = -INFINITY;
    res.best_idx = 0;
    res.sp_opened = 0;
    res.chunks_opened = 0;
    res.freivalds_ok = 0;
    if (!qp) return res;
    if (num_tokens == 0) {
        res.freivalds_ok = 1;
        return res;
    }
    if (!payload) return res;

    const float factor = (qp->q_scale * key_scale) * qp->inv_sqrt_d;
    int has_best = 0;
    for (size_t tok = 0; tok < num_tokens; ++tok) {
        const int8_t *kt = payload + tok * (size_t)XL_XPV4_D;
        int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
        float score = (float)acc * factor;
        if (!has_best || score > res.best_score) {
            has_best = 1;
            res.best_score = score;
            res.best_acc = acc;
            res.best_idx = tok;
        }
    }
    res.chunks_opened = (num_tokens + (size_t)XL_XPV4_CHUNK_SZ - 1u) / (size_t)XL_XPV4_CHUNK_SZ;
    res.sp_opened = (res.chunks_opened + (size_t)XL_XPV4_SP_CHUNKS - 1u) / (size_t)XL_XPV4_SP_CHUNKS;
    const int8_t *win_k = payload + res.best_idx * (size_t)XL_XPV4_D;
    res.freivalds_ok = xl_freivalds_verify_dot(win_k, qp->q_i16, res.best_acc);
    return res;
}

static inline xl_xpv4_bucket_result_t xl_xpv4_soa_argmax_adaptive(
    const xl_xpv4_soa_index_t *idx,
    const xl_xpv4_query_prep_t *qp,
    int *out_used_flat
) {
    if (out_used_flat) *out_used_flat = 0;
    xl_xpv4_bucket_result_t res;
    res.best_acc = INT64_MIN;
    res.best_score = -INFINITY;
    res.best_idx = 0;
    res.sp_opened = 0;
    res.chunks_opened = 0;
    res.freivalds_ok = 0;
    if (!idx || !qp) return res;
    if (idx->num_chunks == 0) {
        res.freivalds_ok = 1;
        return res;
    }
    if (!idx->sp_meta || !idx->chunk_meta || !idx->k_payload) return res;
    const size_t expected_sp = (idx->num_chunks + (size_t)XL_XPV4_SP_CHUNKS - 1u) / (size_t)XL_XPV4_SP_CHUNKS;
    if (idx->num_sp < expected_sp) return res;
    const size_t num_sp = expected_sp;

    xl_xpv4_sp_cand_t sp_cands[XL_XPV4_MAX_BF_SP];
    int use_bf = (num_sp <= XL_XPV4_MAX_BF_SP);
    if (!use_bf) {
        return xl_xpv4_soa_argmax(idx, qp);
    }
    for (size_t sp = 0; sp < num_sp; ++sp) {
        sp_cands[sp].ub = xl_xpv4_dual_ub_meta_prep(&idx->sp_meta[sp], qp);
        sp_cands[sp].sp = sp;
    }
    xl_xpv4_sort_sp_desc(sp_cands, num_sp);

    const size_t P = (num_sp < 2u) ? num_sp : 2u;
    size_t probed_sp[2] = { SIZE_MAX, SIZE_MAX };
    size_t tested_probe = 0;
    size_t pruned_probe = 0;
    int has_best = 0;

    for (size_t ord = 0; ord < P; ++ord) {
        size_t sp = sp_cands[ord].sp;
        float sp_ub = sp_cands[ord].ub;
        probed_sp[ord] = sp;
        size_t c_start = sp * (size_t)XL_XPV4_SP_CHUNKS;
        if (c_start >= idx->num_chunks) continue;
        size_t c_end = c_start + (size_t)XL_XPV4_SP_CHUNKS;
        if (c_end > idx->num_chunks) c_end = idx->num_chunks;

        if (has_best && sp_ub < res.best_score) {
            tested_probe += (c_end - c_start);
            pruned_probe += (c_end - c_start);
            continue;
        }
        res.sp_opened++;
        for (size_t c_idx = c_start; c_idx < c_end; ++c_idx) {
            const xl_xpv4_meta_t *cm = &idx->chunk_meta[c_idx];
            tested_probe++;
            float c_ub = xl_xpv4_dual_ub_meta_prep(cm, qp);
            if (has_best && c_ub < res.best_score) {
                pruned_probe++;
                continue;
            }
            res.chunks_opened++;
            const float factor = (qp->q_scale * cm->scale) * qp->inv_sqrt_d;
            const int8_t *base = idx->k_payload + c_idx * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D;
            for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
                const int8_t *kt = base + (size_t)t * (size_t)XL_XPV4_D;
                int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
                float score = (float)acc * factor;
                if (!has_best || score > res.best_score) {
                    has_best = 1;
                    res.best_score = score;
                    res.best_acc = acc;
                    res.best_idx = c_idx * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
                }
            }
        }
    }

    if (num_sp > P && pruned_probe * 8u < tested_probe) {
        /* Pruning < 12.5%: switch to sequential flat scan over unvisited super-pages */
        if (out_used_flat) *out_used_flat = 1;
        for (size_t sp = 0; sp < num_sp; ++sp) {
            if (sp == probed_sp[0] || sp == probed_sp[1]) continue;
            size_t c_start = sp * (size_t)XL_XPV4_SP_CHUNKS;
            if (c_start >= idx->num_chunks) continue;
            size_t c_end = c_start + (size_t)XL_XPV4_SP_CHUNKS;
            if (c_end > idx->num_chunks) c_end = idx->num_chunks;
            res.sp_opened++;
            for (size_t c_idx = c_start; c_idx < c_end; ++c_idx) {
                const float factor = (qp->q_scale * idx->chunk_meta[c_idx].scale) * qp->inv_sqrt_d;
                const int8_t *base = idx->k_payload + c_idx * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D;
                res.chunks_opened++;
                for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
                    const int8_t *kt = base + (size_t)t * (size_t)XL_XPV4_D;
                    int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
                    float score = (float)acc * factor;
                    if (!has_best || score > res.best_score) {
                        has_best = 1;
                        res.best_score = score;
                        res.best_acc = acc;
                        res.best_idx = c_idx * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
                    }
                }
            }
        }
    } else {
        /* Pruning >= 12.5%: continue best-first SoA3 */
        for (size_t ord = P; ord < num_sp; ++ord) {
            size_t sp = sp_cands[ord].sp;
            float sp_ub = sp_cands[ord].ub;
            if (has_best && sp_ub < res.best_score) break;
            res.sp_opened++;
            size_t c_start = sp * (size_t)XL_XPV4_SP_CHUNKS;
            if (c_start >= idx->num_chunks) continue;
            size_t c_end = c_start + (size_t)XL_XPV4_SP_CHUNKS;
            if (c_end > idx->num_chunks) c_end = idx->num_chunks;
            for (size_t c_idx = c_start; c_idx < c_end; ++c_idx) {
                const xl_xpv4_meta_t *cm = &idx->chunk_meta[c_idx];
                float c_ub = xl_xpv4_dual_ub_meta_prep(cm, qp);
                if (has_best && c_ub < res.best_score) continue;
                res.chunks_opened++;
                const float factor = (qp->q_scale * cm->scale) * qp->inv_sqrt_d;
                const int8_t *base = idx->k_payload + c_idx * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D;
                for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
                    const int8_t *kt = base + (size_t)t * (size_t)XL_XPV4_D;
                    int64_t acc = xl_bucket_dot_i8_i16_exact(kt, qp->q_i16);
                    float score = (float)acc * factor;
                    if (!has_best || score > res.best_score) {
                        has_best = 1;
                        res.best_score = score;
                        res.best_acc = acc;
                        res.best_idx = c_idx * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
                    }
                }
            }
        }
    }

    if (!has_best) return res;
    const int8_t *win_k = idx->k_payload + res.best_idx * (size_t)XL_XPV4_D;
    res.freivalds_ok = xl_freivalds_verify_dot(win_k, qp->q_i16, res.best_acc);
    return res;
}

#endif
