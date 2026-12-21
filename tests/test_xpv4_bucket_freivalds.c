#if !defined(_WIN32)
#define _POSIX_C_SOURCE 199309L
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <time.h>
#endif
#include "../include/xl_v04_bucket_xpv4.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

static double now_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1e9 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
#endif
}

static void build_meta_from_rows(
    xl_xpv4_meta_t *m,
    const int8_t *rows,
    size_t n_rows,
    float scale
) {
    m->scale = scale;
    m->mu_scale = scale;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        m->L_q[d] = 127;
        m->U_q[d] = -128;
    }
    float mean[XL_XPV4_D];
    for (int d = 0; d < XL_XPV4_D; ++d) mean[d] = 0.0f;
    for (size_t r = 0; r < n_rows; ++r) {
        const int8_t *v = rows + r * (size_t)XL_XPV4_D;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            if (v[d] < m->L_q[d]) m->L_q[d] = v[d];
            if (v[d] > m->U_q[d]) m->U_q[d] = v[d];
            mean[d] += (float)v[d] * scale;
        }
    }
    for (int d = 0; d < XL_XPV4_D; ++d) {
        mean[d] /= (float)n_rows;
        int qm = (int)lrintf(mean[d] / m->mu_scale);
        if (qm < -128) qm = -128;
        if (qm > 127) qm = 127;
        m->mu_q[d] = (int8_t)qm;
    }
    float max_r = 0.0f;
    for (size_t r = 0; r < n_rows; ++r) {
        const int8_t *v = rows + r * (size_t)XL_XPV4_D;
        float r2 = 0.0f;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            float diff = (float)v[d] * scale - (float)m->mu_q[d] * m->mu_scale;
            r2 += diff * diff;
        }
        float rad = sqrtf(r2);
        if (rad > max_r) max_r = rad;
    }
    m->radius = max_r;
}

int main(void) {
    /* 0. ABI version check */
    if (XL_V04_BUCKET_XPV4_ABI_VERSION != 0x00040101u) {
        fprintf(stderr, "FAIL: unexpected ABI version\n"); return 1;
    }
    /* 1. Adversarial edge cases for F_{2^61-1} */
    if (xl_mod61_from_i64(-(int64_t)XL_MERSENNE_61) != 0ULL) {
        fprintf(stderr, "FAIL: -P mod P != 0\n"); return 1;
    }
    if (xl_mod61_from_i64(INT64_MIN) != xl_mod61_reduce_u64(XL_MERSENNE_61 - ((1ULL << 63) % XL_MERSENNE_61))) {
        fprintf(stderr, "FAIL: INT64_MIN mod P mismatch\n"); return 1;
    }
    /* Extreme INT8_MIN * INT16_MIN parity */
    int8_t k_ext[XL_XPV4_D];
    int16_t q_ext[XL_XPV4_D];
    for (int d = 0; d < XL_XPV4_D; ++d) { k_ext[d] = INT8_MIN; q_ext[d] = INT16_MIN; }
    int64_t ext_acc = xl_bucket_dot_i8_i16_exact(k_ext, q_ext);
    int64_t ext_ref = (int64_t)XL_XPV4_D * (-128LL) * (-32768LL);
    if (ext_acc != ext_ref || !xl_freivalds_verify_dot(k_ext, q_ext, ext_acc)) {
        fprintf(stderr, "FAIL: INT8_MIN*INT16_MIN exact dot mismatch\n"); return 1;
    }

    /* 2. Empty index guard */
    xl_xpv4_bucket_result_t empty_r = xl_xpv4_bucket_argmax(NULL, 0, q_ext, 1.0f, 0.0f, 1.0f);
    if (empty_r.freivalds_ok != 1) { fprintf(stderr, "FAIL: empty guard\n"); return 1; }

    /* 3. Full 16,384-token (1,024 chunks, 64 super-pages) AoS vs 3-Tier SoA vs Brute-Force + Top-K + Batch Freivalds */
    const size_t num_chunks = 1024;
    const size_t num_tokens = num_chunks * (size_t)XL_XPV4_CHUNK_SZ;
    const size_t num_sp = (num_chunks + XL_XPV4_SP_CHUNKS - 1) / XL_XPV4_SP_CHUNKS;
    const float scale = 1.0f / 127.0f;

    xl_xpv4_chunk_t *aos = (xl_xpv4_chunk_t *)calloc(num_chunks, sizeof(xl_xpv4_chunk_t));
    xl_xpv4_meta_t  *sp_meta = (xl_xpv4_meta_t *)calloc(num_sp, sizeof(xl_xpv4_meta_t));
    xl_xpv4_meta_t  *ch_meta = (xl_xpv4_meta_t *)calloc(num_chunks, sizeof(xl_xpv4_meta_t));
    int8_t          *payload = (int8_t *)calloc(num_tokens * (size_t)XL_XPV4_D, sizeof(int8_t));
    if (!aos || !sp_meta || !ch_meta || !payload) return 1;

    /* Plant 8 high-scoring needles in different super-pages */
    size_t needles[8] = {173*16+7, 42*16+3, 511*16+12, 800*16+1, 999*16+15, 250*16+9, 640*16+4, 12*16+11};
    int8_t needle_amp[8] = {115, 110, 106, 102, 98, 94, 90, 86};

    for (size_t c = 0; c < num_chunks; ++c) {
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            size_t tok = c * (size_t)XL_XPV4_CHUNK_SZ + (size_t)t;
            int8_t *dst = payload + tok * (size_t)XL_XPV4_D;
            int8_t amp = 0;
            for (int n = 0; n < 8; ++n) if (tok == needles[n]) amp = needle_amp[n];
            for (int d = 0; d < XL_XPV4_D; ++d) {
                int8_t v = amp ? ((d % 2 == 0) ? amp : (int8_t)(-amp))
                               : (int8_t)((int)(xorshift32() % 41) - 20);
                dst[d] = v;
                aos[c].k_i8[t][d] = v;
            }
        }
        build_meta_from_rows(&ch_meta[c], payload + c * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D, XL_XPV4_CHUNK_SZ, scale);
        memcpy(&aos[c], &ch_meta[c], sizeof(xl_xpv4_meta_t));
    }
    for (size_t sp = 0; sp < num_sp; ++sp) {
        size_t tok_start = sp * (size_t)XL_XPV4_SP_SZ;
        size_t n_rows = (tok_start + (size_t)XL_XPV4_SP_SZ <= num_tokens) ? (size_t)XL_XPV4_SP_SZ : (num_tokens - tok_start);
        build_meta_from_rows(&sp_meta[sp], payload + tok_start * (size_t)XL_XPV4_D, n_rows, scale);
    }

    xl_xpv4_soa_index_t soa = { sp_meta, ch_meta, payload, num_chunks, num_sp };

    int16_t q_i16[XL_XPV4_D];
    const float q_scale = 1.0f / 32767.0f;
    float q_l2 = 0.0f;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        q_i16[d] = (d % 2 == 0) ? 30000 : -30000;
        float qf = (float)q_i16[d] * q_scale;
        q_l2 += qf * qf;
    }
    q_l2 = sqrtf(q_l2);
    xl_xpv4_query_prep_t qp;
    xl_xpv4_prep_query(&qp, q_i16, q_scale, 0.0f, q_l2);

    /* Brute force reference + Batch Freivalds */
    int64_t *all_accs = (int64_t *)malloc(num_tokens * sizeof(int64_t));
    size_t bf_idx = 0;
    float bf_score = -1.0e30f;
    int64_t bf_acc = INT64_MIN;
    const float factor = (q_scale * scale) * qp.inv_sqrt_d;
    double t0 = now_ns();
    for (size_t tok = 0; tok < num_tokens; ++tok) {
        int64_t acc = xl_bucket_dot_i8_i16_exact(payload + tok * (size_t)XL_XPV4_D, q_i16);
        all_accs[tok] = acc;
        float sc = (float)acc * factor;
        if (sc > bf_score) { bf_score = sc; bf_acc = acc; bf_idx = tok; }
    }
    double t_bf = now_ns() - t0;

    /* Verify Batch Freivalds accepts valid & rejects 1-LSB tamper */
    if (!xl_freivalds_verify_batch(payload, num_tokens, q_i16, all_accs, 0xCAFEBABEULL)) {
        fprintf(stderr, "FAIL: Batch Freivalds rejected valid result\n"); return 1;
    }
    all_accs[1234] += 1;
    if (xl_freivalds_verify_batch(payload, num_tokens, q_i16, all_accs, 0xCAFEBABEULL)) {
        fprintf(stderr, "FAIL: Batch Freivalds missed 1-LSB tamper\n"); return 1;
    }
    all_accs[1234] -= 1;

    /* Benchmark AoS vs 3-Tier SoA Argmax + Top-8 */
    const int ITERS = 200;
    xl_xpv4_bucket_result_t r_aos = {0}, r_soa = {0};
    double ta0 = now_ns();
    for (int it = 0; it < ITERS; ++it) r_aos = xl_xpv4_bucket_argmax(aos, num_chunks, q_i16, q_scale, 0.0f, q_l2);
    double t_aos = (now_ns() - ta0) / ITERS;

    double ts0 = now_ns();
    for (int it = 0; it < ITERS; ++it) r_soa = xl_xpv4_soa_argmax(&soa, &qp);
    double t_soa = (now_ns() - ts0) / ITERS;

    xl_xpv4_cand_t topk[8];
    xl_xpv4_topk_stats_t tk_st = {0};
    double tk0 = now_ns();
    for (int it = 0; it < ITERS; ++it) tk_st = xl_xpv4_soa_topk(&soa, &qp, topk, 8);
    double t_topk = (now_ns() - tk0) / ITERS;

    if (r_aos.best_idx != bf_idx || r_aos.best_acc != bf_acc || !r_aos.freivalds_ok) {
        fprintf(stderr, "FAIL: AoS mismatch\n"); return 1;
    }
    if (r_soa.best_idx != bf_idx || r_soa.best_acc != bf_acc || !r_soa.freivalds_ok) {
        fprintf(stderr, "FAIL: SoA mismatch\n"); return 1;
    }
    if (tk_st.count != 8 || !tk_st.freivalds_ok) {
        fprintf(stderr, "FAIL: TopK stats\n"); return 1;
    }
    for (int n = 0; n < 8; ++n) {
        if (topk[n].idx != needles[n]) {
            fprintf(stderr, "FAIL: TopK[%d] got %zu expected %zu\n", n, topk[n].idx, needles[n]); return 1;
        }
    }

    int used_flat_n = -1;
    xl_xpv4_bucket_result_t r_adapt = xl_xpv4_soa_argmax_adaptive(&soa, &qp, &used_flat_n);
    if (r_adapt.best_idx != bf_idx || r_adapt.best_acc != bf_acc || !r_adapt.freivalds_ok || used_flat_n != 0) {
        fprintf(stderr, "FAIL: Adaptive needles mismatch (flat=%d ok=%d)\n", used_flat_n, r_adapt.freivalds_ok); return 1;
    }

    /* Adaptive flat-fallback gate on uniform tokens */
    const size_t flat_n = 4096;
    const size_t flat_ch = flat_n / (size_t)XL_XPV4_CHUNK_SZ;
    const size_t flat_sp = flat_ch / (size_t)XL_XPV4_SP_CHUNKS;
    int8_t *flat_pay = (int8_t *)malloc(flat_n * (size_t)XL_XPV4_D);
    xl_xpv4_meta_t *flat_ch_m = (xl_xpv4_meta_t *)malloc(flat_ch * sizeof(xl_xpv4_meta_t));
    xl_xpv4_meta_t *flat_sp_m = (xl_xpv4_meta_t *)malloc(flat_sp * sizeof(xl_xpv4_meta_t));
    uint32_t frng = 0x13579BDFu;
    for (size_t i = 0; i < flat_n * (size_t)XL_XPV4_D; ++i) {
        frng ^= frng << 13; frng ^= frng >> 17; frng ^= frng << 5;
        flat_pay[i] = (int8_t)((int)(frng % 255u) - 127);
    }
    for (size_t c = 0; c < flat_ch; ++c)
        build_meta_from_rows(&flat_ch_m[c], flat_pay + c * (size_t)XL_XPV4_CHUNK_SZ * (size_t)XL_XPV4_D, (size_t)XL_XPV4_CHUNK_SZ, scale);
    for (size_t sp = 0; sp < flat_sp; ++sp)
        build_meta_from_rows(&flat_sp_m[sp], flat_pay + sp * (size_t)XL_XPV4_SP_SZ * (size_t)XL_XPV4_D, (size_t)XL_XPV4_SP_SZ, scale);
    size_t fbf_idx = 0; int64_t fbf_acc = INT64_MIN; float fbf_sc = -INFINITY;
    for (size_t tok = 0; tok < flat_n; ++tok) {
        int64_t acc = xl_bucket_dot_i8_i16_exact(flat_pay + tok * (size_t)XL_XPV4_D, q_i16);
        float sc = (float)acc * factor;
        if (sc > fbf_sc) { fbf_sc = sc; fbf_acc = acc; fbf_idx = tok; }
    }
    xl_xpv4_soa_index_t flat_soa = { flat_sp_m, flat_ch_m, flat_pay, flat_ch, flat_sp };
    int used_flat_u = -1;
    xl_xpv4_bucket_result_t r_flat = xl_xpv4_soa_argmax_adaptive(&flat_soa, &qp, &used_flat_u);
    if (r_flat.best_idx != fbf_idx || r_flat.best_acc != fbf_acc || !r_flat.freivalds_ok || used_flat_u != 1) {
        fprintf(stderr, "FAIL: Adaptive uniform mismatch (flat=%d ok=%d idx=%zu/%zu)\n",
                used_flat_u, r_flat.freivalds_ok, r_flat.best_idx, fbf_idx); return 1;
    }
    free(flat_sp_m); free(flat_ch_m); free(flat_pay);

    printf("D=%d N=%zu | BF=%.1f us | AoS=%.1f us (chunks=%zu/%zu) | SoA3=%.1f us (sp=%zu/%zu ch=%zu/%zu, %.1fx vs BF, %.1fx vs AoS) | Top8=%.1f us (sp=%zu/%zu ch=%zu/%zu) | Adaptive=PASS (flat=%d/%d) | Freivalds=PASS\n",
           XL_XPV4_D, num_tokens, t_bf / 1e3, t_aos / 1e3, r_aos.chunks_opened, num_chunks,
           t_soa / 1e3, r_soa.sp_opened, num_sp, r_soa.chunks_opened, num_chunks,
           t_bf / t_soa, t_aos / t_soa, t_topk / 1e3, tk_st.sp_opened, num_sp, tk_st.chunks_opened, num_chunks,
           used_flat_n, used_flat_u);

    free(all_accs); free(aos); free(sp_meta); free(ch_meta); free(payload);
    return 0;
}
