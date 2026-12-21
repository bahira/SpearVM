/* test_jit_bounds.c — Bounds, opcode validation, SIGMOID, and concurrency test
 * for SpearVM SPUR-64 POSIX JIT (src/spur_posix.c).
 *
 * Build & run with ASan/UBSan:
 *   gcc -O1 -g -fsanitize=address,undefined -Iinclude \
 *       tests/test_jit_bounds.c src/spur_posix.c -o /tmp/test_jit_bounds -lm -lpthread
 *   /tmp/test_jit_bounds
 */
#include <assert.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include "spur.h"

static int g_h;
static volatile int g_stop = 0;

static void *exec_thr(void *arg) {
    (void)arg;
    while (!g_stop) {
        double r = spur_exec(g_h, NULL);
        (void)r;
    }
    return NULL;
}

int main(void) {
    /* 1. OOB / invalid BNZ targets (forward, negative, fractional, NaN, Inf) */
    SpurIns p1[] = {{MOVI,0,0,0,1.0}, {BNZ,0,0,0,999.0}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p1, 3) == -1);
    SpurIns p2[] = {{MOVI,0,0,0,1.0}, {BNZ,0,0,0,-1.0}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p2, 3) == -1);
    SpurIns p3[] = {{MOVI,0,0,0,1.0}, {BNZ,0,0,0,0.5}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p3, 3) == -1);
    SpurIns p4[] = {{MOVI,0,0,0,1.0}, {BNZ,0,0,0,NAN}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p4, 3) == -1);
    SpurIns p4b[] = {{MOVI,0,0,0,1.0}, {BNZ,0,0,0,INFINITY}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p4b, 3) == -1);

    /* 2. Out-of-range virtual registers and MP_LD input index */
    SpurIns p5[] = {{MOVI,0,0,99,1.0}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p5, 2) == -1);
    SpurIns p5b[] = {{MOVI,0,0,-1,1.0}, {HALT,0,0,0,0}};
    assert(spur_jit_build(p5b, 2) == -1);
    SpurIns p6[] = {{MP_LD,9,0,0,0}, {MP_ST,0,0,0,0}};
    assert(spur_map_build(p6, 2) == -1);
    SpurIns p7[] = {{MP_LD,0,0,8,0}, {MP_ST,0,0,0,0}};
    assert(spur_map_build(p7, 2) == -1);
    SpurIns p7b[] = {{MP_LD,0,0,0,0}, {MP_ST,8,0,0,0}};
    assert(spur_map_build(p7b, 2) == -1);

    /* 3. More than MAX_FXC (64) BNZ fixups */
    SpurIns p8[70];
    p8[0] = (SpurIns){MOVI,0,0,0,0.0};
    for (int i = 1; i < 69; i++) p8[i] = (SpurIns){BNZ,0,0,0,0.0};
    p8[69] = (SpurIns){HALT,0,0,0,0};
    assert(spur_jit_build(p8, 70) == -1);

    /* 4. More than 45 unique constants (pool capacity 3..47) */
    SpurIns p9[50];
    for (int i = 0; i < 49; i++) p9[i] = (SpurIns){MOVI,0,0,0,(double)(i + 1)};
    p9[49] = (SpurIns){HALT,0,0,0,0};
    assert(spur_jit_build(p9, 50) == -1);

    /* 5. NULL program, unknown opcodes, cross-mode opcodes */
    assert(spur_jit_build(NULL, 1) == -1);
    assert(spur_map_build(NULL, 1) == -1);
    SpurIns p10[] = {{999,0,0,0,0.0}};
    assert(spur_jit_build(p10, 1) == -1);
    SpurIns p11[] = {{MP_LD,0,0,0,0}};
    assert(spur_jit_build(p11, 1) == -1);
    SpurIns p12[] = {{BNZ,0,0,0,0.0}};
    assert(spur_map_build(p12, 1) == -1);

    /* 6. Large code buffer stress (255 GELU instructions) */
    SpurIns p13[256];
    for (int i = 0; i < 255; i++) p13[i] = (SpurIns){GELU,0,0,0,1.0};
    p13[255] = (SpurIns){HALT,0,0,0,0};
    int h13 = spur_jit_build(p13, 256);
    if (h13 >= 0) spur_free(h13);

    /* 7. SIGMOID stores result instead of adding to dst */
    SpurIns psig[] = {
        {MOVI,0,0,0,0.0},
        {MOVI,0,0,1,100.0},
        {SIGMOID,0,0,1,1.0},
        {ACC,1,0,0,0.0},
        {HALT,0,0,0,0.0}
    };
    int hs = spur_jit_build(psig, 5);
    assert(hs >= 0);
    double sres = spur_exec(hs, NULL);
    spur_free(hs);
    assert(fabs(sres - 0.5) < 0.01);

    /* 8. Concurrent spur_exec + spur_free refcount stress */
    SpurIns ploop[] = {
        {MOVI,0,0,7,2000.0},
        {MOVI,0,0,0,1.0},
        {ACC,0,0,0,0.0},
        {SUBI,0,0,7,1.0},
        {BNZ,7,0,0,2.0},
        {HALT,0,0,0,0.0}
    };
    for (int iter = 0; iter < 50; iter++) {
        g_h = spur_jit_build(ploop, 6);
        assert(g_h >= 0);
        g_stop = 0;
        pthread_t th[2];
        pthread_create(&th[0], NULL, exec_thr, NULL);
        pthread_create(&th[1], NULL, exec_thr, NULL);
        spur_free(g_h);
        g_stop = 1;
        pthread_join(th[0], NULL);
        pthread_join(th[1], NULL);
    }

    printf("PASS test_jit_bounds (all bounds, SIGMOID=%.6f, concurrency 50x)\n", sres);
    return 0;
}
