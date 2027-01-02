/* spur_ternlog_jit.h — Clean-room W^X JIT compiler for ternary logic DAGs.
 *
 * Compiles a DAG of 3-input Boolean truth-table gates (imm8, 0..255) operating
 * on 512-sample bit-sliced planes (64 bytes = 1 zmm = 8 uint64_t words):
 *   - Gate index g writes to scratch_planes[g].
 *   - Operands a, b, c reference in_planes[idx] (idx < n_in) or
 *     scratch_planes[idx - n_in] (n_in <= idx < n_in + g).
 *   - Truth-table convention matches Intel vpternlogd / PTX lop3.b32:
 *     output bit = (imm8 >> (4*a + 2*b + c)) & 1  (T_a=0xF0, T_b=0xCC, T_c=0xAA).
 *
 * Backends (runtime CPU dispatch, ZERO global -mavx512f required):
 *   - x86-64 AVX-512F W^X JIT: emits real EVEX vpternlogd zmm0, zmm1, [reg+disp32], imm8
 *   - x86-64 GPR SWAR W^X JIT: 64-bit not/and/or loop (no AVX-512 needed, e.g. Zen 3)
 *   - Portable ISO C99 fallback: works on ARM64, RISC-V, MSVC, etc.
 *
 * ABI safety (SysV AMD64 & Win64):
 *   void fn(const void *in_planes, void *scratch_planes, void *out_planes);
 *   AVX-512 path touches only volatile registers (r9, r10, r11, zmm0, zmm1) +
 *   vzeroupper before ret (leaf frame). SWAR path saves/restores callee-saved
 *   r12..r15. On x86_64 both paths emit an `endbr64` landing pad (safe 4-byte
 *   NOP on pre-CET CPUs; required for Intel CET/IBT `__CET__ & 1`).
 *   On Win64, dynamic SWAR frames do not register SEH RUNTIME_FUNCTION /
 *   UNWIND_INFO via RtlAddFunctionTable; use SPUR_TL_MODE_C99 if structured
 *   exception unwinding across JIT frames is required.
 *   On macOS/ARM64, W^X helpers carry MAP_JIT / pthread_jit_write_protect_np /
 *   sys_icache_invalidate compile-time guards (AArch64 executes SPUR_TL_MODE_C99).
 *   If executable allocation or PROT_EXEC transition fails (e.g. SELinux/PaX),
 *   compilation degrades gracefully to SPUR_TL_MODE_C99 and returns 0.
 */
#ifndef SPUR_TERNLOG_JIT_H
#define SPUR_TERNLOG_JIT_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define SPUR_TL_PLANE_BYTES 64u
#define SPUR_TL_PLANE_U64   8u
#define SPUR_TL_MAX_PLANES  (1u << 20)
#define SPUR_TL_CODE_CAP    (4u * 1024u * 1024u)

enum {
    SPUR_TL_MODE_AUTO     = 0,
    SPUR_TL_MODE_AVX512   = 1,
    SPUR_TL_MODE_SWAR_JIT = 2,
    SPUR_TL_MODE_C99      = 3
};

typedef struct {
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint8_t  imm8;
    uint8_t  reserved;
} SpurTernGate;

typedef void (*spur_ternlog_fn)(const void *in_planes, void *scratch_planes, void *out_planes);

typedef struct {
    uint8_t        *code;
    size_t          code_cap;
    size_t          code_len;
    int             backend; /* 1=AVX-512 JIT, 2=SWAR JIT, 3=C99 fallback */
    uint32_t        n_in;
    uint32_t        n_gates;
    uint32_t        n_out;
    SpurTernGate   *gates_copy;
    uint32_t       *out_copy;
} SpurTernProgram;

static inline int spur_tl_has_avx512f(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx512f") ? 1 : 0;
#else
    return 0;
#endif
}

static inline uint64_t spur_tl_eval_u64(uint64_t a, uint64_t b, uint64_t c, uint8_t imm8) {
    uint64_t r = 0;
    if (imm8 & 0x01u) r |= (~a & ~b & ~c);
    if (imm8 & 0x02u) r |= (~a & ~b &  c);
    if (imm8 & 0x04u) r |= (~a &  b & ~c);
    if (imm8 & 0x08u) r |= (~a &  b &  c);
    if (imm8 & 0x10u) r |= ( a & ~b & ~c);
    if (imm8 & 0x20u) r |= ( a & ~b &  c);
    if (imm8 & 0x40u) r |= ( a &  b & ~c);
    if (imm8 & 0x80u) r |= ( a &  b &  c);
    return r;
}

static inline void spur_tl_exec_c99(
    const SpurTernProgram *p,
    const void *in_planes,
    void *scratch_planes,
    void *out_planes
) {
    const uint64_t *in_u = (const uint64_t *)in_planes;
    uint64_t *sc_u = (uint64_t *)scratch_planes;
    uint64_t *ou_u = (uint64_t *)out_planes;
    for (uint32_t g = 0; g < p->n_gates; g++) {
        const SpurTernGate *gt = &p->gates_copy[g];
        const uint64_t *pa = (gt->a < p->n_in) ? (in_u + (size_t)gt->a * 8u) : (sc_u + (size_t)(gt->a - p->n_in) * 8u);
        const uint64_t *pb = (gt->b < p->n_in) ? (in_u + (size_t)gt->b * 8u) : (sc_u + (size_t)(gt->b - p->n_in) * 8u);
        const uint64_t *pc = (gt->c < p->n_in) ? (in_u + (size_t)gt->c * 8u) : (sc_u + (size_t)(gt->c - p->n_in) * 8u);
        uint64_t *pd = sc_u + (size_t)g * 8u;
        for (uint32_t w = 0; w < 8u; w++) {
            pd[w] = spur_tl_eval_u64(pa[w], pb[w], pc[w], gt->imm8);
        }
    }
    for (uint32_t o = 0; o < p->n_out; o++) {
        uint32_t idx = p->out_copy[o];
        const uint64_t *src = (idx < p->n_in) ? (in_u + (size_t)idx * 8u) : (sc_u + (size_t)(idx - p->n_in) * 8u);
        memcpy(ou_u + (size_t)o * 8u, src, SPUR_TL_PLANE_BYTES);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
typedef struct {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    int      err;
} spur_tl_emit_t;

static inline void spur_tl_e8(spur_tl_emit_t *e, uint8_t b) {
    if (e->err || e->len + 1u > e->cap) { e->err = 1; return; }
    e->buf[e->len++] = b;
}
static inline void spur_tl_e32(spur_tl_emit_t *e, uint32_t v) {
    if (e->err || e->len + 4u > e->cap) { e->err = 1; return; }
    memcpy(e->buf + e->len, &v, 4u);
    e->len += 4u;
}

/* EVEX encodings verified against GNU as + objdump:
 *   vmovdqu32 zmm0, [r9/r10 + disp32]  : 62 D1 7E 48 6F (81|82) disp32
 *   vmovdqu32 zmm1, [r9/r10 + disp32]  : 62 D1 7E 48 6F (89|8A) disp32
 *   vmovdqu32 [r10/r11 + disp32], zmm0 : 62 D1 7E 48 7F (82|83) disp32
 *   vpternlogd zmm0, zmm1, [r9/r10 + disp32], imm8 : 62 D3 75 48 25 (81|82) disp32 imm8
 */
static inline void spur_tl_evex_load(spur_tl_emit_t *e, int dst_zmm1, uint32_t idx, uint32_t n_in) {
    int is_sc = (idx >= n_in);
    uint32_t disp = (is_sc ? (idx - n_in) : idx) * SPUR_TL_PLANE_BYTES;
    uint8_t modrm = (uint8_t)((dst_zmm1 ? 0x89u : 0x81u) + (is_sc ? 1u : 0u));
    spur_tl_e8(e, 0x62u); spur_tl_e8(e, 0xD1u); spur_tl_e8(e, 0x7Eu);
    spur_tl_e8(e, 0x48u); spur_tl_e8(e, 0x6Fu); spur_tl_e8(e, modrm);
    spur_tl_e32(e, disp);
}

static inline void spur_tl_evex_ternlog(spur_tl_emit_t *e, uint32_t c_idx, uint32_t n_in, uint8_t imm8) {
    int is_sc = (c_idx >= n_in);
    uint32_t disp = (is_sc ? (c_idx - n_in) : c_idx) * SPUR_TL_PLANE_BYTES;
    uint8_t modrm = (uint8_t)(is_sc ? 0x82u : 0x81u);
    spur_tl_e8(e, 0x62u); spur_tl_e8(e, 0xD3u); spur_tl_e8(e, 0x75u);
    spur_tl_e8(e, 0x48u); spur_tl_e8(e, 0x25u); spur_tl_e8(e, modrm);
    spur_tl_e32(e, disp);
    spur_tl_e8(e, imm8);
}

static inline void spur_tl_evex_store(spur_tl_emit_t *e, int to_out, uint32_t slot) {
    uint32_t disp = slot * SPUR_TL_PLANE_BYTES;
    uint8_t modrm = (uint8_t)(to_out ? 0x83u : 0x82u);
    spur_tl_e8(e, 0x62u); spur_tl_e8(e, 0xD1u); spur_tl_e8(e, 0x7Eu);
    spur_tl_e8(e, 0x48u); spur_tl_e8(e, 0x7Fu); spur_tl_e8(e, modrm);
    spur_tl_e32(e, disp);
}

static inline void spur_tl_emit_abi_setup(spur_tl_emit_t *e) {
#if defined(_WIN32)
    /* mov r9, rcx; mov r10, rdx; mov r11, r8 */
    spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xC9u);
    spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xD2u);
    spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xC3u);
#else
    /* mov r9, rdi; mov r10, rsi; mov r11, rdx */
    spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xF9u);
    spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xF2u);
    spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xD3u);
#endif
}

/* SWAR 64-bit GPR helpers: r9=in, r10=scratch, r11=out, rcx=word offset (0..56),
 * r12=a, r13=b, r14=c, r15=acc, rax=tmp. */
static inline void spur_tl_swar_load_reg(spur_tl_emit_t *e, int reg_id, uint32_t idx, uint32_t n_in) {
    /* mov r12/r13/r14/rax, [r9/r10 + rcx + disp32] */
    int is_sc = (idx >= n_in);
    uint32_t disp = (is_sc ? (idx - n_in) : idx) * SPUR_TL_PLANE_BYTES;
    uint8_t rex = (uint8_t)(reg_id < 3 ? 0x4Du : 0x49u); /* REX.W + R(r12..r14) + B(r9/r10) */
    uint8_t reg_f = (uint8_t)(reg_id < 3 ? (unsigned)((reg_id + 4) << 3) : 0x00u); /* r12=4,r13=5,r14=6,rax=0 */
    uint8_t base = (uint8_t)(is_sc ? 0x02u : 0x01u); /* r9=1, r10=2 */
    spur_tl_e8(e, rex); spur_tl_e8(e, 0x8Bu);
    spur_tl_e8(e, (uint8_t)(0x84u | reg_f)); /* mod=10 (disp32), rm=100 (SIB) */
    spur_tl_e8(e, (uint8_t)(0x08u | base));  /* scale=1, index=rcx(1), base=r9/r10 */
    spur_tl_e32(e, disp);
}

static inline void spur_tl_swar_store_rax(spur_tl_emit_t *e, int to_out, uint32_t slot, int use_r15) {
    /* mov [r10/r11 + rcx + disp32], r15/rax */
    uint32_t disp = slot * SPUR_TL_PLANE_BYTES;
    uint8_t rex = (uint8_t)(use_r15 ? 0x4Du : 0x49u);
    uint8_t reg_f = (uint8_t)(use_r15 ? (7 << 3) : 0);
    uint8_t base = (uint8_t)(to_out ? 0x03u : 0x02u); /* r10=2, r11=3 */
    spur_tl_e8(e, rex); spur_tl_e8(e, 0x89u);
    spur_tl_e8(e, (uint8_t)(0x84u | reg_f));
    spur_tl_e8(e, (uint8_t)(0x08u | base));
    spur_tl_e32(e, disp);
}

/* Emit minterm computation into r15 using r12(a), r13(b), r14(c), rax(tmp), r8(tmp2) */
static inline void spur_tl_swar_gate_body(spur_tl_emit_t *e, uint8_t imm8) {
    /* Fast paths for common gates */
    if (imm8 == 0x00u) {
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x31u); spur_tl_e8(e, 0xFFu); /* xor r15, r15 */
        return;
    }
    if (imm8 == 0xFFu) {
        spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0xC7u); spur_tl_e8(e, 0xC7u);
        spur_tl_e32(e, 0xFFFFFFFFu); /* mov r15, -1 */
        return;
    }
    if (imm8 == 0xF0u) { /* a */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE7u); /* mov r15, r12 */
        return;
    }
    if (imm8 == 0xCCu) { /* b */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xEFu); /* mov r15, r13 */
        return;
    }
    if (imm8 == 0xAAu) { /* c */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xF7u); /* mov r15, r14 */
        return;
    }
    if (imm8 == 0x96u) { /* a ^ b ^ c */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE7u); /* mov r15, r12 */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x31u); spur_tl_e8(e, 0xEFu); /* xor r15, r13 */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x31u); spur_tl_e8(e, 0xF7u); /* xor r15, r14 */
        return;
    }
    if (imm8 == 0xE8u) { /* majority: (a&b) | ((a|b)&c) */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE7u); /* mov r15, r12 */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xEFu); /* and r15, r13 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE0u); /* mov rax, r12 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x09u); spur_tl_e8(e, 0xE8u); /* or rax, r13 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xF0u); /* and rax, r14 */
        spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x09u); spur_tl_e8(e, 0xC7u); /* or r15, rax */
        return;
    }
    if (imm8 == 0xCAu) { /* mux: (a&b) | (~a&c) */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE7u); /* mov r15, r12 */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xEFu); /* and r15, r13 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE0u); /* mov rax, r12 */
        spur_tl_e8(e, 0x48u); spur_tl_e8(e, 0xF7u); spur_tl_e8(e, 0xD0u); /* not rax */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xF0u); /* and rax, r14 */
        spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x09u); spur_tl_e8(e, 0xC7u); /* or r15, rax */
        return;
    }
    /* General 8-minterm exact emission */
    spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x31u); spur_tl_e8(e, 0xFFu); /* xor r15, r15 */
    for (int m = 0; m < 8; m++) {
        if (!((imm8 >> m) & 1u)) continue;
        /* rax = (m&4 ? a : ~a) */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE0u); /* mov rax, r12 */
        if (!(m & 4)) { spur_tl_e8(e, 0x48u); spur_tl_e8(e, 0xF7u); spur_tl_e8(e, 0xD0u); } /* not rax */
        /* r8 = (m&2 ? b : ~b) */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xE8u); /* mov r8, r13 */
        if (!(m & 2)) { spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0xF7u); spur_tl_e8(e, 0xD0u); } /* not r8 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xC0u); /* and rax, r8 */
        /* r8 = (m&1 ? c : ~c) */
        spur_tl_e8(e, 0x4Du); spur_tl_e8(e, 0x89u); spur_tl_e8(e, 0xF0u); /* mov r8, r14 */
        if (!(m & 1)) { spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0xF7u); spur_tl_e8(e, 0xD0u); } /* not r8 */
        spur_tl_e8(e, 0x4Cu); spur_tl_e8(e, 0x21u); spur_tl_e8(e, 0xC0u); /* and rax, r8 */
        /* or r15, rax */
        spur_tl_e8(e, 0x49u); spur_tl_e8(e, 0x09u); spur_tl_e8(e, 0xC7u);
    }
}

static inline size_t spur_tl_page_size(void) {
#if defined(_WIN32)
    return 4096u;
#else
    long ps = sysconf(_SC_PAGESIZE);
    if (ps >= 4096 && ((unsigned long)ps & ((unsigned long)ps - 1u)) == 0u) {
        return (size_t)ps;
    }
    return 4096u;
#endif
}

static inline void spur_tl_emit_endbr64(spur_tl_emit_t *e) {
    /* Intel CET/IBT indirect-branch landing pad (F3 0F 1E FA).
     * Required when __CET__ & 1 or OS IBT enforcement is active; decodes as a
     * harmless 4-byte NOP on pre-CET x86-64 CPUs. */
#if defined(__CET__) && (__CET__ & 1)
    spur_tl_e8(e, 0xF3u); spur_tl_e8(e, 0x0Fu); spur_tl_e8(e, 0x1Eu); spur_tl_e8(e, 0xFAu);
#else
    spur_tl_e8(e, 0xF3u); spur_tl_e8(e, 0x0Fu); spur_tl_e8(e, 0x1Eu); spur_tl_e8(e, 0xFAu);
#endif
}

static inline uint8_t *spur_tl_alloc_rw(size_t cap) {
#if defined(_WIN32)
    return (uint8_t *)VirtualAlloc(NULL, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#elif defined(__APPLE__) && defined(MAP_JIT) && (defined(__arm64__) || defined(__aarch64__))
    /* Apple Silicon W^X contract: allocate MAP_JIT RWX and toggle write protection per-thread. */
    void *p = mmap(NULL, cap, PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    return (p == MAP_FAILED) ? NULL : (uint8_t *)p;
#elif defined(__APPLE__) && defined(MAP_JIT)
    void *p = mmap(NULL, cap, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    return (p == MAP_FAILED) ? NULL : (uint8_t *)p;
#else
    void *p = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return (p == MAP_FAILED) ? NULL : (uint8_t *)p;
#endif
}

static inline void spur_tl_write_begin(void) {
#if defined(__APPLE__) && defined(MAP_JIT) && (defined(__arm64__) || defined(__aarch64__))
    pthread_jit_write_protect_np(0);
#endif
}

static inline int spur_tl_protect_rx(uint8_t *buf, size_t cap, size_t len) {
#if defined(SPUR_TL_TEST_FAIL_PROTECT_RX)
    (void)buf; (void)cap; (void)len;
    return -1;
#elif defined(_WIN32)
    DWORD old = 0;
    if (!VirtualProtect(buf, cap, PAGE_EXECUTE_READ, &old)) return -1;
    FlushInstructionCache(GetCurrentProcess(), buf, len);
    return 0;
#elif defined(__APPLE__) && defined(MAP_JIT) && (defined(__arm64__) || defined(__aarch64__))
    (void)cap;
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(buf, len);
    return 0;
#elif defined(__APPLE__)
    if (mprotect(buf, cap, PROT_READ | PROT_EXEC) != 0) return -1;
    sys_icache_invalidate(buf, len);
    return 0;
#else
    if (mprotect(buf, cap, PROT_READ | PROT_EXEC) != 0) return -1;
    __builtin___clear_cache((char *)buf, (char *)(buf + len));
    return 0;
#endif
}

static inline void spur_tl_free_code(uint8_t *buf, size_t cap) {
    if (!buf) return;
#if defined(_WIN32)
    (void)cap;
    VirtualFree(buf, 0, MEM_RELEASE);
#else
    munmap(buf, cap);
#endif
}
#endif /* x86_64 */

static inline void spur_ternlog_free(SpurTernProgram *p) {
    if (!p) return;
#if defined(__x86_64__) || defined(_M_X64)
    spur_tl_free_code(p->code, p->code_cap);
#endif
    free(p->gates_copy);
    free(p->out_copy);
    memset(p, 0, sizeof(*p));
}

static inline int spur_ternlog_compile(
    SpurTernProgram *out,
    const SpurTernGate *gates,
    uint32_t n_gates,
    uint32_t n_in,
    const uint32_t *out_indices,
    uint32_t n_out,
    int mode
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (n_in == 0 || n_gates > SPUR_TL_MAX_PLANES || n_in > SPUR_TL_MAX_PLANES ||
        n_out > SPUR_TL_MAX_PLANES || (n_gates > 0 && !gates) || (n_out > 0 && !out_indices)) {
        return -1;
    }
    for (uint32_t g = 0; g < n_gates; g++) {
        uint32_t limit = n_in + g;
        if (gates[g].a >= limit || gates[g].b >= limit || gates[g].c >= limit) return -1;
    }
    for (uint32_t o = 0; o < n_out; o++) {
        if (out_indices[o] >= n_in + n_gates) return -1;
    }

    out->n_in = n_in;
    out->n_gates = n_gates;
    out->n_out = n_out;
    if (n_gates > 0) {
        out->gates_copy = (SpurTernGate *)malloc((size_t)n_gates * sizeof(SpurTernGate));
        if (!out->gates_copy) { spur_ternlog_free(out); return -1; }
        memcpy(out->gates_copy, gates, (size_t)n_gates * sizeof(SpurTernGate));
    }
    if (n_out > 0) {
        out->out_copy = (uint32_t *)malloc((size_t)n_out * sizeof(uint32_t));
        if (!out->out_copy) { spur_ternlog_free(out); return -1; }
        memcpy(out->out_copy, out_indices, (size_t)n_out * sizeof(uint32_t));
    }

    int chosen = mode;
    if (chosen == SPUR_TL_MODE_AUTO) {
#if defined(__x86_64__) || defined(_M_X64)
        chosen = spur_tl_has_avx512f() ? SPUR_TL_MODE_AVX512 : SPUR_TL_MODE_SWAR_JIT;
#else
        chosen = SPUR_TL_MODE_C99;
#endif
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (chosen == SPUR_TL_MODE_AVX512 && !spur_tl_has_avx512f()) {
        chosen = SPUR_TL_MODE_SWAR_JIT;
    }
    if (chosen == SPUR_TL_MODE_AVX512 || chosen == SPUR_TL_MODE_SWAR_JIT) {
        size_t page = spur_tl_page_size();
        size_t est = 128u + (size_t)(n_gates + n_out) * (chosen == SPUR_TL_MODE_AVX512 ? 40u : 220u);
        size_t cap = (est + (page - 1u)) & ~(page - 1u);
        if (cap > SPUR_TL_CODE_CAP) { spur_ternlog_free(out); return -1; }
        uint8_t *buf = spur_tl_alloc_rw(cap);
        if (!buf) {
            /* Graceful fallback (e.g. execmem/mmap restricted) to portable C99 backend. */
            out->backend = SPUR_TL_MODE_C99;
            return 0;
        }
        spur_tl_write_begin();
        spur_tl_emit_t e = { buf, 0u, cap, 0 };

        if (chosen == SPUR_TL_MODE_AVX512) {
            /* Leaf frame on SysV & Win64 (volatile r9..r11, zmm0..zmm1 only). */
            spur_tl_emit_endbr64(&e);
            spur_tl_emit_abi_setup(&e);
            for (uint32_t g = 0; g < n_gates && !e.err; g++) {
                spur_tl_evex_load(&e, 0, gates[g].a, n_in);
                spur_tl_evex_load(&e, 1, gates[g].b, n_in);
                spur_tl_evex_ternlog(&e, gates[g].c, n_in, gates[g].imm8);
                spur_tl_evex_store(&e, 0, g);
            }
            for (uint32_t o = 0; o < n_out && !e.err; o++) {
                spur_tl_evex_load(&e, 0, out_indices[o], n_in);
                spur_tl_evex_store(&e, 1, o);
            }
            spur_tl_e8(&e, 0xC5u); spur_tl_e8(&e, 0xF8u); spur_tl_e8(&e, 0x77u); /* vzeroupper */
            spur_tl_e8(&e, 0xC3u);                                     /* ret */
        } else {
#if defined(_WIN32) && defined(_M_X64)
            /* Win64 SEH note: pushes callee-saved r12..r15 without registering
             * RUNTIME_FUNCTION / UNWIND_INFO via RtlAddFunctionTable; safe for
             * branchless bit-logic that raises no exceptions. */
#endif
            spur_tl_emit_endbr64(&e);
            /* push r12..r15 */
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x54u);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x55u);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x56u);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x57u);
            spur_tl_emit_abi_setup(&e);
            /* xor ecx, ecx (word byte-offset 0, 8, ..., 56) */
            spur_tl_e8(&e, 0x31u); spur_tl_e8(&e, 0xC9u);
            size_t loop_top = e.len;
            for (uint32_t g = 0; g < n_gates && !e.err; g++) {
                spur_tl_swar_load_reg(&e, 0, gates[g].a, n_in);
                spur_tl_swar_load_reg(&e, 1, gates[g].b, n_in);
                spur_tl_swar_load_reg(&e, 2, gates[g].c, n_in);
                spur_tl_swar_gate_body(&e, gates[g].imm8);
                spur_tl_swar_store_rax(&e, 0, g, 1);
            }
            for (uint32_t o = 0; o < n_out && !e.err; o++) {
                spur_tl_swar_load_reg(&e, 3, out_indices[o], n_in);
                spur_tl_swar_store_rax(&e, 1, o, 0);
            }
            /* add rcx, 8; cmp rcx, 64; jb loop_top */
            spur_tl_e8(&e, 0x48u); spur_tl_e8(&e, 0x83u); spur_tl_e8(&e, 0xC1u); spur_tl_e8(&e, 0x08u);
            spur_tl_e8(&e, 0x48u); spur_tl_e8(&e, 0x83u); spur_tl_e8(&e, 0xF9u); spur_tl_e8(&e, 0x40u);
            spur_tl_e8(&e, 0x0Fu); spur_tl_e8(&e, 0x82u);
            int32_t rel = (int32_t)((ptrdiff_t)loop_top - (ptrdiff_t)(e.len + 4u));
            spur_tl_e32(&e, (uint32_t)rel);
            /* pop r15..r12; ret */
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x5Fu);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x5Eu);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x5Du);
            spur_tl_e8(&e, 0x41u); spur_tl_e8(&e, 0x5Cu);
            spur_tl_e8(&e, 0xC3u);
        }

        if (e.err) {
            spur_tl_free_code(buf, cap);
            spur_ternlog_free(out);
            return -1;
        }
        if (spur_tl_protect_rx(buf, cap, e.len) != 0) {
            /* Graceful fallback when PROT_EXEC / W^X transition fails (SELinux/PaX). */
            spur_tl_free_code(buf, cap);
            out->code = NULL;
            out->code_cap = 0u;
            out->code_len = 0u;
            out->backend = SPUR_TL_MODE_C99;
            return 0;
        }
        out->code = buf;
        out->code_cap = cap;
        out->code_len = e.len;
        out->backend = chosen;
        return 0;
    }
#endif
    out->backend = SPUR_TL_MODE_C99;
    return 0;
}

static inline void spur_ternlog_run(
    const SpurTernProgram *p,
    const void *in_planes,
    void *scratch_planes,
    void *out_planes
) {
    if (!p) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (p->code) {
        ((spur_ternlog_fn)p->code)(in_planes, scratch_planes, out_planes);
        return;
    }
#endif
    spur_tl_exec_c99(p, in_planes, scratch_planes, out_planes);
}

#ifdef __cplusplus
}
#endif
#endif /* SPUR_TERNLOG_JIT_H */
