/* test_ternlog_jit.c — Exhaustive verification (all 256 imm8 + multi-gate DAG)
 * and throughput benchmark for SPUR-TERNLOG W^X JIT (AVX-512F / SWAR / C99).
 *
 * Build (portable, NO global -mavx512f):
 *   gcc -O3 -mavx2 -mfma -Wall -Wextra -Werror -Iinclude \
 *       tests/test_ternlog_jit.c -o /tmp/test_ternlog_jit -lm
 *   /tmp/test_ternlog_jit
 */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#include "spur_ternlog_jit.h"

static double now_sec(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER cnt;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(void) {
    uint64_t rng = 0x123456789abcdef0ULL;
    uint8_t in_planes[8 * SPUR_TL_PLANE_BYTES];
    for (size_t i = 0; i < sizeof(in_planes) / 8; i++) {
        uint64_t v = splitmix64(&rng);
        memcpy(in_planes + i * 8, &v, 8);
    }

    int has512 = spur_tl_has_avx512f();
    printf("SPUR-TERNLOG JIT | AVX-512F runtime=%d\n", has512);

    /* 1. Exhaustive imm8 = 0..255 bit-exact check across ALL backends */
    uint8_t sc_ref[SPUR_TL_PLANE_BYTES], ou_ref[SPUR_TL_PLANE_BYTES];
    uint8_t sc_jit[SPUR_TL_PLANE_BYTES], ou_jit[SPUR_TL_PLANE_BYTES];
    for (int imm = 0; imm < 256; imm++) {
        SpurTernGate g = { 0, 1, 2, (uint8_t)imm, 0 };
        uint32_t out_idx[1] = { 3 };
        SpurTernProgram p_c99, p_swar;
        assert(spur_ternlog_compile(&p_c99, &g, 1, 3, out_idx, 1, SPUR_TL_MODE_C99) == 0);
        spur_ternlog_run(&p_c99, in_planes, sc_ref, ou_ref);
        spur_ternlog_free(&p_c99);

        assert(spur_ternlog_compile(&p_swar, &g, 1, 3, out_idx, 1, SPUR_TL_MODE_SWAR_JIT) == 0);
        assert(p_swar.backend == SPUR_TL_MODE_SWAR_JIT);
        spur_ternlog_run(&p_swar, in_planes, sc_jit, ou_jit);
        assert(memcmp(ou_ref, ou_jit, SPUR_TL_PLANE_BYTES) == 0);
        spur_ternlog_free(&p_swar);

        if (has512) {
            SpurTernProgram p_512;
            assert(spur_ternlog_compile(&p_512, &g, 1, 3, out_idx, 1, SPUR_TL_MODE_AVX512) == 0);
            assert(p_512.backend == SPUR_TL_MODE_AVX512);
            spur_ternlog_run(&p_512, in_planes, sc_jit, ou_jit);
            assert(memcmp(ou_ref, ou_jit, SPUR_TL_PLANE_BYTES) == 0);
            spur_ternlog_free(&p_512);
        }
    }
    printf("PASS exhaustive imm8=0..255 (C99 == SWAR_JIT%s, memcmp==0)\n",
           has512 ? " == AVX512_JIT" : "");

    /* 2. Reject out-of-range DAG references */
    SpurTernGate bad = { 0, 1, 3, 0x96, 0 };
    uint32_t oi0[1] = { 0 };
    SpurTernProgram pbad;
    assert(spur_ternlog_compile(&pbad, &bad, 1, 3, oi0, 1, SPUR_TL_MODE_AUTO) == -1);

    /* 3. 32-gate CSA / MUX / arbitrary DAG bit-exact + benchmark */
    enum { N_IN = 8, N_GATES = 32, N_OUT = 2 };
    SpurTernGate dag[N_GATES];
    for (uint32_t g = 0; g < N_GATES; g++) {
        uint32_t lim = N_IN + g;
        uint8_t imm = (g % 3 == 0) ? 0x96u : (g % 3 == 1 ? 0xE8u : (uint8_t)((g * 37u + 13u) & 0xFFu));
        dag[g] = (SpurTernGate){
            (uint16_t)(splitmix64(&rng) % lim),
            (uint16_t)(splitmix64(&rng) % lim),
            (uint16_t)(splitmix64(&rng) % lim),
            imm, 0
        };
    }
    uint32_t dag_out[N_OUT] = { N_IN + N_GATES - 2, N_IN + N_GATES - 1 };
    uint8_t sc_dag_ref[N_GATES * SPUR_TL_PLANE_BYTES];
    uint8_t sc_dag_jit[N_GATES * SPUR_TL_PLANE_BYTES];
    uint8_t ou_dag_ref[N_OUT * SPUR_TL_PLANE_BYTES];
    uint8_t ou_dag_jit[N_OUT * SPUR_TL_PLANE_BYTES];

    SpurTernProgram d_c99, d_swar, d_512;
    assert(spur_ternlog_compile(&d_c99, dag, N_GATES, N_IN, dag_out, N_OUT, SPUR_TL_MODE_C99) == 0);
    assert(spur_ternlog_compile(&d_swar, dag, N_GATES, N_IN, dag_out, N_OUT, SPUR_TL_MODE_SWAR_JIT) == 0);
    spur_ternlog_run(&d_c99, in_planes, sc_dag_ref, ou_dag_ref);
    spur_ternlog_run(&d_swar, in_planes, sc_dag_jit, ou_dag_jit);
    assert(memcmp(ou_dag_ref, ou_dag_jit, sizeof(ou_dag_ref)) == 0);

    const int ITERS = 200000;
    double samples_total = (double)ITERS * 512.0 * (double)N_GATES;

    double t0 = now_sec();
    for (int i = 0; i < ITERS; i++) spur_ternlog_run(&d_c99, in_planes, sc_dag_ref, ou_dag_ref);
    double dt_c99 = now_sec() - t0;

    t0 = now_sec();
    for (int i = 0; i < ITERS; i++) spur_ternlog_run(&d_swar, in_planes, sc_dag_jit, ou_dag_jit);
    double dt_swar = now_sec() - t0;

    printf("32-gate DAG (%d iters, 0 B weight RAM):\n", ITERS);
    printf("  C99      : %.2f ms  (%.2f GGateSamples/s)\n", dt_c99 * 1e3, samples_total / dt_c99 / 1e9);
    printf("  SWAR JIT : %.2f ms  (%.2f GGateSamples/s, %.2fx vs C99)\n",
           dt_swar * 1e3, samples_total / dt_swar / 1e9, dt_c99 / dt_swar);

    if (has512) {
        assert(spur_ternlog_compile(&d_512, dag, N_GATES, N_IN, dag_out, N_OUT, SPUR_TL_MODE_AVX512) == 0);
        spur_ternlog_run(&d_512, in_planes, sc_dag_jit, ou_dag_jit);
        assert(memcmp(ou_dag_ref, ou_dag_jit, sizeof(ou_dag_ref)) == 0);
        t0 = now_sec();
        for (int i = 0; i < ITERS; i++) spur_ternlog_run(&d_512, in_planes, sc_dag_jit, ou_dag_jit);
        double dt_512 = now_sec() - t0;
        printf("  AVX512JIT: %.2f ms  (%.2f GGateSamples/s, %.2fx vs C99, %.2fx vs SWAR)\n",
               dt_512 * 1e3, samples_total / dt_512 / 1e9, dt_c99 / dt_512, dt_swar / dt_512);
        spur_ternlog_free(&d_512);
    }

    /* Quick MLP f32 baseline comparison (32-gate equivalent ~ 32*8*8 small MAC loop) */
    volatile float sink = 0.0f;
    float x[32], w[32 * 32], y[32];
    for (int i = 0; i < 32; i++) x[i] = (float)(i + 1) * 0.01f;
    for (int i = 0; i < 32 * 32; i++) w[i] = (float)((i % 17) - 8) * 0.01f;
    t0 = now_sec();
    const int MLP_ITERS = 200000;
    for (int it = 0; it < MLP_ITERS; it++) {
        for (int o = 0; o < 32; o++) {
            float s = 0.0f;
            for (int k = 0; k < 32; k++) s += w[o * 32 + k] * x[k];
            y[o] = s;
        }
        sink += y[0];
    }
    double dt_mlp = now_sec() - t0;
    (void)sink;
    printf("  MLP 32x32 f32 (4 KB weights, 1 sample/iter): %.2f ms (%.2f MInferences/s)\n",
           dt_mlp * 1e3, (double)MLP_ITERS / dt_mlp / 1e6);

    spur_ternlog_free(&d_c99);
    spur_ternlog_free(&d_swar);
    printf("PASS test_ternlog_jit\n");
    return 0;
}
