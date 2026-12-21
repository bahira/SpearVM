/* Standalone parity test for include/xl_xpv4_spear_attn.h:
 * Checks Top-8 exact retrieval + online LSE2 attention denominator vs exhaustive brute force,
 * plus Freivalds F_{2^61-1} integrity verification. Zero change to spur.h ABI.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../include/xl_xpv4_spear_attn.h"

static uint64_t s_rng = 0x5350454152585034ULL;
static uint64_t next_u64(void) {
    uint64_t z = (s_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void build_meta_from_range(xl_xpv4_meta_t *dst, const int8_t *vecs, size_t n_vecs, float scale) {
    float max_r2 = 0.0f;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        int8_t lo = 127, hi = -128;
        int64_t sum = 0;
        for (size_t i = 0; i < n_vecs; ++i) {
            int8_t v = vecs[i * (size_t)XL_XPV4_D + (size_t)d];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            sum += (int64_t)v;
        }
        dst->L_q[d] = lo;
        dst->U_q[d] = hi;
        dst->mu_q[d] = (int8_t)(sum / (int64_t)n_vecs);
    }
    for (size_t i = 0; i < n_vecs; ++i) {
        float r2 = 0.0f;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            float diff = ((float)vecs[i * (size_t)XL_XPV4_D + (size_t)d] - (float)dst->mu_q[d]) * scale;
            r2 += diff * diff;
        }
        if (r2 > max_r2) max_r2 = r2;
    }
    dst->scale = scale;
    dst->mu_scale = scale;
    dst->radius = sqrtf(max_r2) * 1.0001f;
}

static int cmp_desc(const void *a, const void *b) {
    float fa = ((const xl_xpv4_cand_t *)a)->score;
    float fb = ((const xl_xpv4_cand_t *)b)->score;
    return (fa < fb) ? 1 : ((fa > fb) ? -1 : 0);
}

int main(void) {
    const size_t num_sp = 8;
    const size_t num_chunks = num_sp * (size_t)XL_XPV4_SP_CHUNKS;
    const size_t N = num_chunks * (size_t)XL_XPV4_CHUNK_SZ;
    const size_t K = 8;
    const float k_scale = 0.02f;
    const float q_scale = 0.0001f;

    xl_xpv4_meta_t *sp_meta = (xl_xpv4_meta_t *)calloc(num_sp, sizeof(*sp_meta));
    xl_xpv4_meta_t *ck_meta = (xl_xpv4_meta_t *)calloc(num_chunks, sizeof(*ck_meta));
    int8_t         *payload = (int8_t *)malloc(N * (size_t)XL_XPV4_D);
    xl_xpv4_cand_t *bf      = (xl_xpv4_cand_t *)malloc(N * sizeof(*bf));
    if (!sp_meta || !ck_meta || !payload || !bf) return 2;

    int16_t q_i16[XL_XPV4_D];
    float q_l2 = 0.0f;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        q_i16[d] = (int16_t)((int)(next_u64() % 20001u) - 10000);
        float qf = (float)q_i16[d] * q_scale;
        q_l2 += qf * qf;
    }
    q_l2 = sqrtf(q_l2);

    for (size_t i = 0; i < N * (size_t)XL_XPV4_D; ++i) {
        payload[i] = (int8_t)((int)(next_u64() % 65u) - 32);
    }
    /* Plant 8 needle tokens aligned with query sign across separate chunks */
    for (size_t n = 0; n < K; ++n) {
        size_t idx = (n * 197u + 13u) % N;
        int8_t mag = (int8_t)(80 + (int)(n * 5u));
        for (int d = 0; d < XL_XPV4_D; ++d) {
            payload[idx * (size_t)XL_XPV4_D + (size_t)d] = (q_i16[d] >= 0) ? mag : (int8_t)(-mag);
        }
    }
    for (size_t c = 0; c < num_chunks; ++c) {
        build_meta_from_range(&ck_meta[c],
                              payload + c * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D,
                              (size_t)XL_XPV4_CHUNK_SZ, k_scale);
    }
    for (size_t sp = 0; sp < num_sp; ++sp) {
        size_t c0 = sp * (size_t)XL_XPV4_SP_CHUNKS;
        build_meta_from_range(&sp_meta[sp],
                              payload + c0 * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D,
                              (size_t)XL_XPV4_SP_CHUNKS * (size_t)XL_XPV4_CHUNK_SZ, k_scale);
    }

    xl_xpv4_soa_index_t index = { sp_meta, ck_meta, payload, num_chunks, num_sp };
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, 0.0f, q_l2);

    xl_xpv4_cand_t topk[8];
    xl_xpv4_spear_attn_res_t res = xl_xpv4_spear_topk_lse(&index, &qp, topk, K, NULL);
    if (!res.stats.freivalds_ok || res.stats.count != K) {
        fprintf(stderr, "FAIL Freivalds or count=%zu\n", res.stats.count);
        return 1;
    }

    /* Brute-force exact reference */
    float inv_sd = 1.0f / sqrtf((float)XL_XPV4_D);
    for (size_t i = 0; i < N; ++i) {
        int64_t acc = 0;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            acc += (int64_t)payload[i * (size_t)XL_XPV4_D + (size_t)d] * (int64_t)q_i16[d];
        }
        bf[i].acc = acc;
        bf[i].score = (float)acc * (q_scale * k_scale * inv_sd);
        bf[i].idx = i;
    }
    qsort(bf, N, sizeof(*bf), cmp_desc);

    double lse_ref = (double)bf[0].score;
    for (size_t i = 0; i < K; ++i) {
        if (topk[i].idx != bf[i].idx || topk[i].acc != bf[i].acc) {
            fprintf(stderr, "FAIL Top-%zu mismatch at rank %zu: got idx=%zu acc=%lld vs ref idx=%zu acc=%lld\n",
                    K, i, topk[i].idx, (long long)topk[i].acc, bf[i].idx, (long long)bf[i].acc);
            return 1;
        }
        if (i > 0) lse_ref = xl_spear_lse2_default(lse_ref, (double)bf[i].score);
    }
    double diff = fabs(res.lse - lse_ref);
    if (diff > 1.0e-12) {
        fprintf(stderr, "FAIL LSE2 mismatch: got %.15g ref %.15g diff %.3e\n", res.lse, lse_ref, diff);
        return 1;
    }

    printf("PASS SpearVM XPv4+LSE2: D=%d N=%zu K=%zu sp_open=%zu/%zu ck_open=%zu/%zu lse=%.6f diff=%.2e Freivalds=OK\n",
           XL_XPV4_D, N, K, res.stats.sp_opened, num_sp, res.stats.chunks_opened, num_chunks, res.lse, diff);

    free(sp_meta); free(ck_meta); free(payload); free(bf);
    return 0;
}
