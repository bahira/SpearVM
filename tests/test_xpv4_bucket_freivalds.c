#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "../include/xl_v04_bucket_xpv4.h"

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}

int main(void) {
    const size_t num_chunks = 256;
    xl_xpv4_chunk_t *chunks = (xl_xpv4_chunk_t*)calloc(num_chunks, sizeof(xl_xpv4_chunk_t));
    if (!chunks) return 1;

    for (size_t c = 0; c < num_chunks; ++c) {
        chunks[c].scale = 1.0f / 127.0f;
        chunks[c].mu_scale = 1.0f / 127.0f;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            chunks[c].L_q[d] = 127;
            chunks[c].U_q[d] = -128;
        }
        float mean[XL_XPV4_D] = {0};
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            for (int d = 0; d < XL_XPV4_D; ++d) {
                int8_t v = (int8_t)((int)(xorshift32() % 41) - 20);
                if (c == 173 && t == 7) v = (d % 2 == 0) ? 110 : -110;
                chunks[c].k_i8[t][d] = v;
                if (v < chunks[c].L_q[d]) chunks[c].L_q[d] = v;
                if (v > chunks[c].U_q[d]) chunks[c].U_q[d] = v;
                mean[d] += (float)v * chunks[c].scale;
            }
        }
        float max_r = 0.0f;
        for (int d = 0; d < XL_XPV4_D; ++d) {
            mean[d] /= (float)XL_XPV4_CHUNK_SZ;
            int qm = (int)lrintf(mean[d] / chunks[c].mu_scale);
            if (qm < -128) qm = -128; if (qm > 127) qm = 127;
            chunks[c].mu_q[d] = (int8_t)qm;
        }
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            float r2 = 0.0f;
            for (int d = 0; d < XL_XPV4_D; ++d) {
                float diff = (float)chunks[c].k_i8[t][d] * chunks[c].scale - (float)chunks[c].mu_q[d] * chunks[c].mu_scale;
                r2 += diff * diff;
            }
            float r = sqrtf(r2);
            if (r > max_r) max_r = r;
        }
        chunks[c].radius = max_r;
    }

    int16_t q_i16[XL_XPV4_D];
    float q_l2 = 0.0f;
    const float q_scale = 1.0f / 32767.0f;
    for (int d = 0; d < XL_XPV4_D; ++d) {
        q_i16[d] = (d % 2 == 0) ? 30000 : -30000;
        float qf = (float)q_i16[d] * q_scale;
        q_l2 += qf * qf;
    }
    q_l2 = sqrtf(q_l2);

    size_t bf_idx = 0;
    float bf_score = -1.0e30f;
    int64_t bf_acc = INT64_MIN;
    const float inv_sqrt_d = 1.0f / sqrtf((float)XL_XPV4_D);
    for (size_t c = 0; c < num_chunks; ++c) {
        float factor = (q_scale * chunks[c].scale) * inv_sqrt_d;
        for (int t = 0; t < XL_XPV4_CHUNK_SZ; ++t) {
            int64_t acc = xl_bucket_dot_i8_i16_exact(chunks[c].k_i8[t], q_i16);
            float sc = (float)acc * factor;
            if (sc > bf_score) { bf_score = sc; bf_acc = acc; bf_idx = c * XL_XPV4_CHUNK_SZ + (size_t)t; }
        }
    }

    xl_xpv4_bucket_result_t res = xl_xpv4_bucket_argmax(chunks, num_chunks, q_i16, q_scale, 0.0f, q_l2);
    printf("bf_idx=%zu res_idx=%zu bf_acc=%lld res_acc=%lld opened=%zu/%zu freivalds_ok=%d\n",
           bf_idx, res.best_idx, (long long)bf_acc, (long long)res.best_acc,
           res.chunks_opened, num_chunks, res.freivalds_ok);

    free(chunks);
    if (res.best_idx != bf_idx || res.best_acc != bf_acc || res.freivalds_ok != 1) {
        fprintf(stderr, "FAIL: parity or Freivalds mismatch\n");
        return 1;
    }
    printf("PASS: SpearVM Bucket-Factored x XPv4 + Freivalds F_{2^61-1}\n");
    return 0;
}
