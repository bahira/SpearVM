# xeno - techniques

Survey of the repository cloned at `C:\Users\Yuri\AppData\Local\Temp\opencode\survey\xeno` (read-only). Every number below was read from a file in that repo; the source path is given next to it. Where a number is a README/comment claim rather than a measurement file, that is stated.

Legend for "Transferable to SpearVM?": yes / no / partial, with the reason.

---

## 0. Two requested items that do NOT exist in this repo

- **FOULEK**: no occurrence of `FOULEK` (case-insensitive) was found in any text source searched (docs, core, xeno_py, papers, tests, benchmarks, tools, bindings, xl, osfs, cli, experiments, integrations, examples, charts, cloudflare, shor-cpu, usecases, video, real-kv-validation, .github, web); binary files (DLLs, `.git` packs, media) were not searched. The lossless BF16 codecs that actually exist here are XENO-BF16 v3 (`core/bf16/xeno_bf16_v3.c`), the v7/v7e/XN27 codec (`core/xeno_cross.h`, `core/xeno_lib.c`), the zero-aware tANS-11 storage tier (`core/bf16/xeno_tans11_storage.c`), and the `.xnt` shard container (`qwen4_xnt.py`, `docs/XNT_FORMAT.md`). Those are documented below with their real names.
- **Parseval bounds**: no occurrence of `Parseval` or `Plancherel` in the text sources searched (same list as above). The nearest ideas present are the *orthonormal* FWHT (scaled by `1/sqrt(d)`, `xeno_py/xeno_py/fwht.py`) used by the private-RAG / TFQ paths, and the *isometric L2 ball* bound of XPv4 (`ub_ball`). Both are recorded below; neither is called a Parseval bound in the repo.

---

## 1. XENO-BF16 v3: 9-mode adaptive lossless block codec

- **Mechanism**: BF16 words are split as `exp = (w>>7)&0xFF` and `sm = ((w>>8)&0x80)|(w&0x7F)` (sign bit + 7 mantissa bits). Each 256-weight block is planned by exactly costing every candidate mode in bytes and picking the smallest; the chosen mode is one of constant-exponent, 2-bit 4-exponent palette, 2-bit 4-full-value palette, 2-bit top-3-exp+escape, NF12 shift-nibble (contiguous 15-exponent window), 4-bit top-15+escape, sparse zero-mask, top7-3bit, or raw. Rows are packed in two OpenMP passes: `measure_row_v3` for all rows, prefix-sum of `row_offsets`, then `encode_row_v3` (independent rows, no cross-row state).
- **Block layout** (quoted from the source comment, `core/bf16/xeno_bf16_v3.c` lines 53-63; these are *code-comment* sizes, not measurement files):
  - `0x00 Const Exp [0x00][exp:1B][sm:256B] = 258 B (50.4%)`
  - `0x01 2-bit 4-exp [0x01][pal:4B][idx2b:64B][sm:256B] = 325 B (63.5%)`
  - `0x08 2-bit 4-value [0x08][pal16:8B][idx2b:64B] = 73 B (14.3%)`
  - `0x04 2-bit Top-3+Esc [0x04][pal:3B][n_esc:2B][idx2b:64B][sm:256B][esc] = 326+n_esc B (~67-73%)`
  - `0x06 NF12 Shift-Nib [0x06][base:1B][n_esc:2B][nib:128B][sm:256B][esc] = 388+n_esc B (~75.8%, AVX2)`
  - `0x02 4-bit Top-15+Esc [0x02][pal:16B][n_esc:2B][nib:128B][sm:256B][esc] = 403+n_esc B (~78.7%)`
  - `0x05 Sparse ZeroMask [0x05][mask:32B][nz:2B][nz_bf16:2*nz] = 35+2*nz B (~37% @70%z)`
  - `0x03 Raw Fallback [0x03][raw:512B] = 513 B`
  - `0x07 Top7-3Bit [mode:1][pal:7][n_esc:2][p3:96][sm:256][esc:n_esc] = 362 + n_esc B (~72.0%)` (line 164)
- **Tail handling**: non-multiple-of-256 rows fall back to 64-element adaptive sub-blocks (`plan_subblk64`, sizes `66 B` constant, `10 + 2*nz` sparse, `99 + n_esc` NF12, `129 B` raw), then a raw remainder.
- **Where**: `core/bf16/xeno_bf16_v3.c` (`plan_block_v3` l.74, `encode_block_v3`, `xeno_v3_pack_bf16` l.604), `core/bf16/xeno_bf16_v3.h`.
- **Measured numbers** (from `real-kv-validation/RESULTS.md` §1, real Qwen2.5-0.5B weights, 32 MiB slice): XENO `66.29%` ratio, encode `204.0 MB/s`, decode `164.8 MB/s`; zstd-19 `76.82%`, zlib-9 `79.22%`, lzma-6 `70.53%`, lzma-9 `70.34%`. The same doc warns the encode speed re-run measured `167.8 MB/s` (a `~186x-340x` band vs lzma-9), ratios deterministic. `docs/LOWBIT_WEIGHTS_RESULTS.md` measures `627.90 MiB` for `942.16 MiB` of BF16 (`0.666`, `10.66` bits/weight) over 493.961M weights, and a floor of `0.503` (`16488 B` for 16384 all-zero elements) because the low byte is stored essentially raw.
- **Transferable to SpearVM?** Yes. The core idea (exact per-block mode selection by byte cost, exponent plane separated from sign+mantissa plane, raw fallback that guarantees no expansion, row-independent packing) is simple, branch-light and parallelises per row. The 14.3% 2-bit full-value mode is also a cheap win for ternary/low-cardinality weights (`docs/XENO_INF_GPU_DECODE.md`: ternary weights land in mode 0x08, `73 B per 256 weights`, batch-128 speedup `12.59x`).

## 2. Zero-aware 5-lane GPR-only tANS-11 storage tier

- **Mechanism**: entropy-code only the exponent plane with a table-based ANS (TLOG=11, L=2048 states in [2048, 4095], spread `1283` chosen coprime to 2048). Sign+mantissa plane is stored raw. Absent symbols get `norm[s]=0` ("zero-aware"), so no states are wasted on symbols that never occur. Five interleaved lanes keep the bit stream in one 64-bit register: the comment states the bound `bpos + 5*11 = 62 < 64`, so one 64-bit load per 5 symbols suffices. Encoding runs backwards LSB-first over 5-lane steps of 5; the decoder rebuilds an 8 KiB `dt[2048]` table (fits L1). A raw-plane fallback guarantees never expanding.
- **Wire format** (`XNS1`, source comment `core/bf16/xeno_tans11_storage.c` l.20-36): magic, `u64 n_elems`, `u32 crc32` of raw BF16, `exp_mode` byte (`0x00` raw planes / `0xFF` constant exponent / `0x01` tANS), then per-symbol 3-byte `[sym][freq_lo][freq_hi]`, 5 initial states, initial bit position, stream length, stream + 8 zero guard bytes, and the raw sm plane.
- **Where**: `core/bf16/xeno_tans11_storage.c` (`xeno_v3_pack_bf16_storage` l.129, `xeno_v3_unpack_bf16_storage` l.308).
- **Measured numbers**:
  - `real-kv-validation/RESULTS.md` §7 (real Qwen planes, v6 5-lane engine): exp plane `67.1 MB -> 23.1 MB` = `34.49%`, s+m `100.58%`, total `134.2 MB -> 90.6 MB` = `67.53%`; decode `~265 MB/s` 1-thread, `~410 MB/s` 4-thread.
  - Same doc, 10-bit variant (`L=1024`, 4 KiB LUT): total `66.07%` but `98-127 MB/s` single-thread.
  - Zero-aware model builder improves the two-plane total `67.53% -> 66.39%`.
  - Bidirectional tANS with 16 CRC16 segments recovers `93.8%` (3750/4000 B) of a stream after one corrupted byte vs `57.4%` (2296/4000 B) for a 1-way stream.
  - Fractal-L1 4-table split buys nothing on real weights: `32.20%` vs `32.21%` on the exp plane (but `31.34%` vs `55.96%` on the shipped synthetic stream).
- **Transferable to SpearVM?** Yes, as an optional storage tier. The design is GPR-only (no FPU), the decoder table is 8 KiB, the plane split is generic to any 16-bit float, and the raw fallback keeps worst case safe. The honest limit: the low 8 bits stay uncompressed, so it can never beat ~50% on incompressible mantissas.

## 3. v7 / v7e block codec and per-block router (`.xnt` path)

- **Mechanism**: 16 384-element blocks (`XENO_V7_BLK`). Per block: `lut16[16]` exponent palette, nibble plane of exponent codes (`15 = escape`), raw sign+mantissa plane, and a per-block exception list `[u16 idx][u8 exp]`. A per-block router chooses `v7` (fixed), `v7e` (16-symbol range-coded stream) or `raw`, so incompressible data never expands. A 24-byte header (`XenoV7Hdr` = 16-byte LUT + `n_exc`, `exc_off`, `total_bytes`) makes the format decodable block-by-block, which is what the lazy VFS exploits.
- **Where**: `core/xeno_cross.h` (`xeno_v7_enc_blk` l.81, `XenoV7Hdr` l.75), `core/xeno_lib.c`, container `docs/XNT_FORMAT.md` (`XNT1` magic + JSON header + concatenated blobs, read via mmap and decoded on the fly).
- **Measured numbers** (`docs/XENO_SYSTEM.md` §0, this rig): BF16 mode on 8 MiB synthetic tensor `75.12%`; with the per-block v7/v7e/raw router on 8 MiB gaussian BF16 `66.17%` vs `75.13%` fixed v7, and `100.02%` on uniform random where fixed v7 expanded to `216%`. `docs/XENO_INF_GPU_DECODE.md`: `719` (pack of Qwen2.5-0.5B) `1260.3 -> 839.4 MB (66.6%)`, reload `291 tensors, 0 mismatched`.
- **Transferable to SpearVM?** Yes. "Per-block choose among fixed / entropy-coded / raw" plus a block index that allows random access is exactly what a memory-mapped weight store needs. Mode 3 (`XENO_V7E_NS = 4`) is also a cheap 2x decode speedup for `+0.06 pt` ratio (`xeno_py/README.md`: `~0.35 GB/s` -> `~0.70 GB/s`, `74.08%` vs `74.02%`).

## 4. Self-describing container: 64-byte header + row offset table + CRC32

- **Mechanism**: `[0..63] XenoFileHeader` (magic `XENO`, version, rows, cols, payload_bytes, IEEE CRC32 of payload, 24 pad bytes, compile-time `sizeof == 64` assertion), `[64..] uint64 row_offsets[rows+1]`, then payload. Row offsets make random access by row possible; header is 64-byte aligned for AVX2/AVX-512 loads.
- **Where**: `core/bf16/xeno_container.h`.
- **Numbers**: none (format only).
- **Transferable to SpearVM?** Yes. Minimal, zero-dependency, mmap-friendly, and the CRC gives a cheap integrity check.

## 5. XPv4: exact dual-bound page hierarchy (branch-and-bound retrieval)

- **Mechanism**: three tiers -- Super-Pages of 256 vectors, Chunks of 16, Tier-0 tokens quantized to INT8 (or INT4, 2 nibbles/byte). For every block the builder stores an INT8 AABB `[L_q, U_q]`, an INT8 centroid `mu_q`, and scales `s_B`, `s_mu`, radius `R_B`. A query is quantized to int16 (`q_s = max|Q|/32767 * eta`, `eps_q1 = eta * sum|Q - q16*q_s|`). Two certified upper bounds are evaluated with `vpmaddwd`:
  - box: `ub_box = dot(q16, B*) * q_s * s_B + 127*eps_q1*s_B`
  - ball: `ub_ball = dot(q16, mu_q)*q_s*s_mu + 127*eps_q1*s_mu + ||Q||*R_B`
  - pruned with `min(ub_box, ub_ball)`, guarded by `eta = 1.000001` on every scale and `nextafterf(..., FLT_MAX)` outward rounding; `-ffp-contract=off` is required so FMA contraction cannot break the bounds (`core/xeno_xpv4.h` header comment, `core/xpv4/xeno_xpv4.c` l.150-222, l.322-370, `core/xeno_xpv4.h` l.283-369).
- **Traversal**: Phase 1 scans all Super-Pages, takes Top-8 by UB as warm start, probes the best chunk in each to get `m_best`, then one pass over the hierarchy. Zero-skip threshold `21.0` (so a skipped page contributes at most `256*exp(-21) = 1.94e-7`), optional `delta_cut` fallback using block means, exact L0 evaluation only for surviving chunks. The same pass accumulates `log Z`, free energy `F`, `<E>` and entropy `S` (`xpv4_query_thermo`, `core/xpv4/xeno_xpv4.c` l.658-880).
- **Measured numbers**:
  - `docs/OPT_XPV4_FINDINGS.md`: N=1M clustered `10-15x` vs SIMD brute, `99.90%` chunks pruned; isotropic `0.88-1.05x`, `0.00%` pruned (memory-bandwidth bound, ~256 MB scan at ~41 GB/s).
  - `real-kv-validation/RESULTS.md` §3: 2^20 `0.348 ms` vs `27.26 ms` (`78.4x`), 2^22 `0.607 ms` vs `104.4 ms` (`172.1x`), 2^23 `1.177 ms` vs `246.5 ms` (`209.5x`), all `1 / 65,536 ... 1 / 524,288` chunks opened, argmax exact; the doc stresses the multiplier is a band (`117x-209x` at 8M on re-run) while query sublinearity (`1.7x` for `4x N`) and `0.0015%` chunks opened are reproducible.
  - Real Qwen KV: 24,576 keys -> `1.0x`; 196,608 keys -> `0.3x` (slower than BLAS), pruning still exact (`12/12288` chunks).
- **Transferable to SpearVM?** Yes. This is a generic exact nearest-neighbour / top-k skeleton: outward-rounded bounds over quantized boxes plus a centroid ball, a 256/16 page hierarchy, and exact re-rank only on survivors. Any numerical kernel project that needs exact search could reuse the structure; the pruning power is data-dependent and must be measured per workload.

## 6. INT8 pre-filter with a rigorous quantized bound, exact FP32 re-rank

- **Mechanism**: store a 1-byte/coord copy of keys with per-row scale `s` and `sum|k_int8|`; a true upper bound `ub_t = (qq.kk)*sq*sk + sq*sk/2*(SAq+SAk_t) + D*sq*sk/4 >= q.k_t` (derived from `|eq|<=sq/2, |ek|<=sk/2`) filters candidates; survivors are re-ranked on FP32 keys, so top-k stays exact. 4-row unrolled dot in the engine.
- **Where**: `docs/OPT_XPV4_FINDINGS.md` §"INT8 pre-filter", `core/xeno_xpv4.h` (`kq8/ks8/ksa8` fields, `xeno_xpv4_topk_i8`), `benchmarks/RESULTS_XPV4_INT8_MMAP.md`.
- **Measured numbers** (`docs/OPT_XPV4_FINDINGS.md`): isolated 1M prototype `46 ms` brute FP32 (268 MB) vs `20 ms` INT8 scan + re-rank (75 MB), `2.30x`, `0.015%` re-ranked, `3.56x` smaller key footprint, `0 mismatch` over uniform/clustered/gaussian x gamma 0/1 x 20 queries. Integrated engine: `1.50x` at N=1,048,576 (`21 ms` vs `14 ms`), `2.09x` uniform in `tests/test_topk_i8.c` (`23.0 ms` vs `11.0 ms`, `benchmarks/RESULTS_XPV4_INT8_MMAP.md`).
- **Transferable to SpearVM?** Yes. "Cheap narrow representation + provable bound + exact re-rank" is the standard way to keep exactness while cutting bandwidth, and the derivation is 3 lines.

## 7. XPv4Mmap: out-of-core index via mmap

- **Mechanism**: a 4 KiB page-aligned file with a validated header (magic, version, flags, dims, `block_stride`, section offsets, `file_size`, FNV-1a-64 header CRC). Only the Tier-2 Super-Page table (`block_stride * n_pages`, ~1.25 B/key) is read into RAM; chunks, key norms, FP32 keys and the optional INT8 tier are `MapViewOfFile` / `mmap` read-only and faulted in only for unpruned pages. Open validates every offset/size with overflow-checked uint64 arithmetic before mapping; query code is the unchanged engine, with a zero-copy view struct.
- **Where**: `core/xeno_xpv4_mmap.h` (save l.147, open l.350, validate l.258), `xeno_py/xeno_py/xpv4.py`, `real-kv-validation/RESULTS_MMAP.md`.
- **Measured numbers** (`real-kv-validation/RESULTS_MMAP.md`): 8.39M keys, index `1.23 GB (146.8 B/key)`, index RSS `1274 MiB -> ~10 MiB`, query band RAM `0.818 / 0.876 / 1.626 ms` vs mmap `0.796 / 0.864 / 1.577 ms` (no measurable overhead, bitwise identical, argmax 77 exact, `1 / 524,288` chunks); 16.78M keys `2.46 GB`, RSS `2348 MiB -> ~20 MiB`, mmap median `1.506 ms` *below* RAM median `2.350 ms` under memory pressure. `benchmarks/RESULTS_XPV4_INT8_MMAP.md`: `314x` RAM cut (`0.88 MiB` at 1M, `1.75 MiB` at 2M, `99.95%` pages untouched, EXACT).
- **Transferable to SpearVM?** Yes -- this is the closest thing in the repo to a "kernel runs from a mapped file" pattern: keep the tiny hot metadata resident, map everything else, validate the header completely, and measure no-overhead vs RAM. The build phase stays RAM-bound (`~657 B/key` peak) and the repo says a streaming build is not implemented.

## 8. VFS layer: lazy decode behind the filesystem (Linux + Windows)

- **Mechanism (Linux, `osfs/libxenofs.c`, LD_PRELOAD)**: `.xeno` container is mmap'd read-only and never fully decoded. Residency is a bounded FIFO window per file (`XENO_OS_LAZY_WINDOW_MB`, default 64). Eviction = re-guard every covering page `PROT_NONE` in all mappings, `FALLOC_FL_PUNCH_HOLE` at exact byte granularity, `MADV_DONTNEED` the compressed bytes -- ordering guarantees non-resident data is never readable. `mmap` is installed `PROT_NONE` and a `SIGSEGV` handler makes whole units resident then `mprotect(READ)`; decoding in the handler uses malloc-free replicas of the core decoders. `fopen`/`fdopen` are wrapped as `fopencookie` streams so all stdio goes through the lazy path (`fileno()` returns -1). Corrupt containers fail loudly (`EIO` on read, `SIGBUS` on mmap) via a `sigsetjmp` guard, never silent zeros.
- **Mechanism (Linux, `osfs/linux/xeno_uffd.c`)**: same idea with `userfaultfd` (`UFFDIO_REGISTER_MODE_MISSING` + handler thread + `UFFDIO_COPY` of the faulting 4 KiB slice; a 32 KiB XENO page = 8 system pages so 1 decode serves 8 faults) and an LRU window with `MADV_DONTNEED` eviction.
- **Mechanism (Windows, `osfs/win/xenofs_win.c`, `xeno_lazy.c`)**: IAT hooks on `CreateFileW/A`, `GetFileAttributes*`, `CreateFileMapping*`, `ReadFile`, `CloseHandle`; if `path` is missing but `path.xn27`/`path.xeno` exists, hand back a temp-file handle and fill requested v7 blocks on demand (`xl_pack`/`xl_open`/`xl_read` with a per-block `done` bitmap).
- **Measured numbers**:
  - `docs/XENO_OS_lazy.md` §3 (sandbox, 3.5 GB RAM): XN2G `4180 Mio` virtual read with `8 Mio` decoded memory at peak (8 MiB budget); XNF2 `4400 Mio` mmap scan `bit-exact`, memfd peak `8 Mio`; process RSS peak `508 Mo` at 64 MiB budget (3 GB before container release); corrupt chunk -> `pread EIO`, `mmap SIGBUS`; lazy decode `338 Mo/s` on dense BF16, `1.7 Go/s` on sparse tensors.
  - `osfs/linux/RESULTS.md` (WSL Alpine): 1 MiB and 8 MiB files sequential and random `BIT-EXACT (0 mismatch)`; sequential hit rate `87.5%` exactly = 32 KiB/4 KiB - 1; random 8 MiB with 1 MiB window thrashes (`decodes=4016`, `evictions=3984`, hit `49.3%`); decode throughput `5-23 MiB/s` through uffd in WSL; Windows-packed `_lazy.xlp` read by the Linux uffd VFS `BIT-EXACT`.
  - Bug fixed: blocking `poll` + spurious wakeup hung `xlf_close`; fix = `O_NONBLOCK` fd and treat `EAGAIN`/`EINTR` as "keep polling".
- **Transferable to SpearVM?** Partial-to-yes. The *design rules* are transferable to any out-of-core data store: bounded window with a defined eviction order, never expose non-resident bytes, fail loudly on corruption, keep the compressed container mapped instead of loaded. The specific hooks (LD_PRELOAD / IAT / userfaultfd) are OS plumbing and only worth it if SpearVM must be transparent to unmodified programs. `PROT_NONE`+`SIGSEGV` is the no-privilege fallback.

## 9. Certified decision pruning with an exact error bound

- **Mechanism**: weights are BF16, split into 7 mantissa planes; the exponent lives in the top plane, so the *exact* worst-case error of dropping the low `7-k` mantissa bits is `eps = (2^(7-k)-1) * 2^(e-127-7)` without decoding the mantissa. A candidate class `a` is certified at tier `k` iff for every competitor `j`: `L_aj - E_aj > 0` (j < a, strict) or `>= 0` (j > a), where `E_aj = sum_i (eps_a,i + eps_j,i) |x_i|`. Per-weight exceptions are allowed because the container already stores an exception list.
- **Where**: `usecases/cert_tiers.py` (docstring l.1-19, `err_bound` l.45, `status` l.70, `solve_exc` l.80), `docs/XENO_CERTIFIED.md`.
- **Measured numbers** (`docs/XENO_CERTIFIED.md` §1, Digits K=10 d=64): certified decode rate `15.7%` at k=2, `71.7%` at k=3, `90.1%` at k=4, `96.2%` at k=5, `100%` at k=7; `0 disagreement` with the dense argmax; `eps` verified exact against the reference BF16 model (`ratio max 1.0` over 10,000 random weights incl. subnormals and 65504); exception strategy `x2 to x4` cheaper than raising whole planes. On real Qwen2.5-0.5B lm_head rows: `pair` decodes `243/448` plans (`54.2%`), `exc` `205/448` (`45.8%`), argmax certified = dense in both.
- **Transferable to SpearVM?** Yes. "Bound the error of the truncated representation exactly, certify the decision against the worst competitor, fall back otherwise" is a clean way to make a lossy fast path *provably* correct, and it composes with any bit-plane format.

## 10. Freivalds verification over F_{2^61-1}

- **Mechanism**: verify `A B = C` without recomputing it by testing `A(B r) = C r` for random `r` in the Mersenne prime field `P = 2^61-1`: each trial has false-accept probability <= `1/P`, so `k` rounds give `2^{-61k}` (`2^-244` for the default 4 rounds). Mersenne reduction is folding: `hi*2^61 + lo ≡ hi + lo (mod P)`, implemented branch-free with `__uint128_t` products. Variants in C: matvec (`r^T y == (r^T W) x`), 1-D convolution via `O(N)` Horner evaluation at a random `alpha` (`Y(alpha) == X(alpha)*W(alpha)`), and squared-distance matrices (`(D r)_i == sum_r*||Q_i||^2 + sum_j r_j||K_j||^2 - 2<Q_i, K^T r>`). The Python ledger binds shard hashes into a SHA-256 Merkle root and the Freivalds verdict into one JSON certificate with a canonical `certificate_sha256`.
- **Where**: `core/exact/xeno_exact.c` l.463-590 (`xe_mul_m61` l.57, `xe_add_m61` l.37), `core/exact/xeno_exact.h`, `xeno_py/xeno_py/proof_ledger.py`, tests `tests/test_xeno_exact.c` l.130-210, `tests/test_proof_ledger.py`.
- **Measured numbers**: `tests/test_xeno_exact.c` expects `100/100/100` cheats caught for matvec/conv1d/dist2 (`eps=0`); `tests/test_proof_ledger.py` tampers one bit and asserts the round fails. No throughput number for verification was found.
- **Transferable to SpearVM?** Yes. It is ~40 lines per kernel, exact in the field, and turns "trust the fast kernel" into "prove the fast kernel" -- especially valuable for GPU or approximation-heavy kernels where you want a cheap CPU-side check.

## 11. Exact-arithmetic kernels (Kulisch buckets, bucket-factored BF16 GEMV, 9-bit split)

- **Mechanism**:
  - *Kulisch dot*: accumulate every FP32 product into one of 512 `__int128` buckets indexed by the sum of effective exponents (subnormals treated as exponent 1), then fold high-to-low with `ldexp(bucket, e-254-46)`. No cancellation possible.
  - *Bucket-factored BF16 GEMV*: split BF16 into signed 9-bit mantissa and exponent; bucket products by `(e_w, e_x)` pairs (Top-7 each -> 49 buckets), sum per bucket with `vpmaddwd` in int64, then one `ldexp` per bucket (`B = 16384*B_ss + 128*(B_smx+B_sxmw) + B_mm`, scaled by `2^(lutW+lutX-268)`). Result is bit-identical regardless of thread count (`1T == NT`).
  - *9-bit -> INT8 split*: `m = 2q + r` with `q in [-127,127]`, `r in {-1,0,1}`, so `m_W m_X = 4 q_W q_X + 2(q_W r_X + r_W q_X) + r_W r_X` -- all three terms are dp4a/VNNI-friendly int8 dots.
  - *15-bit dp4a decomposition* (XPv4): `q_hi = q>>7`, `q_lo = q - 128 q_hi in [0,127]`, dot `= 128*acc_hi + acc_lo`.
- **Where**: `core/exact/xeno_exact.c` l.89-460, `core/xpv4/xeno_xpv4.c` l.85-98, `docs/` and `real-kv-validation/RESULTS.md` §6.
- **Measured numbers** (`real-kv-validation/RESULTS.md` §6, 2-core): bucket-factored GEMV `261.2 ms` vs raw BF16 `10.4 ms` = `0.040x` (slow), footprint `3.0 B/weight`, exactness `max|err| 2.98e-08`, `bit-identical rows 131072 / 131072`, `argmax agreement 4096 / 4096`, Top-7 coverage `96.21%`.
- **Transferable to SpearVM?** Partial. The techniques buy *exactness and determinism*, not speed (25x slower here); they are worth porting only where a bit-reproducible result across thread counts matters more than latency (reference checkers, tests, certification).

## 12. Lean 4 proofs of the numerical invariants (no Mathlib)

- **Mechanism**: a single Lean file proves, over `Int`/`Nat` with `omega`, the facts the C code relies on: sign-safe outward slack (`x <= x + |x|*delta`), AABB-gap soundness (`aabbGap q L U ^ 2 <= (q-k)^2` for `k` in `[L,U]`), the moving-obstacle triangle bound and `hard_collision_prune_sound`, the quadratic-nulling lower bound via Cauchy-Schwarz, fold associativity (hence `1T == 8T` bucket invariance), Mersenne `2^61-1` reduction, and the 48-bit rANS reciprocal-division invariant (`(x * ((2^48+F-1)/F)) / 2^48 = x / F` under an explicit bound).
- **Where**: `proofs/AegisV10.lean` (theorems `sign_safe_outward_slack_int` l.7, `active_mask_aabb_1d_sound` l.32, `hard_collision_prune_sound` l.101, `quadratic_nulling_lower_bound` l.116, `bf16_associative_bucket_invariance` l.154, `mersenne61_reduction_exact` l.165, `rans_reciprocal_div_exact` l.172), `proofs/lean-toolchain`.
- **Measured numbers**: none (type-checking status only; `README.md` claims it type-checks with Lean `v4.36.0`).
- **Transferable to SpearVM?** Yes for the *pattern*: proving the 5-10 algebraic facts a kernel assumes (rounding direction, triangle inequality of the bound, modular reduction identity, reciprocal division) is cheap without Mathlib and catches the "bound is not actually a bound" class of bug.

## 13. CUDA kernels

- **Mechanism** (`core/cuda/*.cu`, extracted verbatim from a T4 notebook):
  - `xeno_top7_3bit_v2.cu`: warp-coalesced Top7-3bit GEMV, 1024-weight super-tiles, 3-bit codes packed in `uint32` planes, a 64-bit register LUT for exponent decode (`lut64 >> (code<<3)`), CSR exception patch, warp shuffle reduction.
  - `xeno_dp4a_exact.cu`: exact bucket GEMV on Turing `__dp4a`; the 49 bucket sums are accumulated in shared memory with atomics, then combined with `ldexp` by thread 0.
  - `xeno_holder_kv.cu` (Hölder KV pruning), `xeno_wave3d.cu` (compressed-space 3D PDE), `xeno_qwen_top15.cu` (Top15-4bit), `xeno_xpv4_dp4a.cu` (XPv4 dual bound + lock-free 64-bit `atomicMax` on the ordered float bijection), `xeno_vocab_horizon.cu` (fused exact LM-head branch-and-bound).
- **Where**: `core/cuda/`, `core/cuda/README.md`.
- **Measured numbers** (from `core/cuda/README.md`, i.e. README claims of T4 runs; the repo also has `docs/data/t4_repro_2026-12-16.json`): Top7 `0.209 ms` `320.38 GB/s` vs `0.685 ms` raw; dp4a exact `max|dy| = 6.77e-8..8.18e-8` vs FP64 on real `Qwen2.5-0.5B down_proj`; Hölder KV `97.50%` pruned, `100%` recall, `16.48x-19.15x`; Wave3D `98.61%` pruned, `1536 -> 24.3 MiB`, `55.67x-60.78x`; VocabHorizon `0.126 ms` vs `6.339 ms` (`50.17x`), `99.79%` pruned; XPv4 dp4a T4 `0.908 ms` B=1 / `2.105 ms` B=16.
- **Transferable to SpearVM?** Yes for the kernel idioms: pack sub-byte codes in 32-bit planes, keep the palette in a register, patch exceptions via CSR, use warp-coalesced super-tiles, and use the monotone float->uint32 bijection for a lock-free `atomicMax` argmax. Note the README's own caveat that never to fuse WMMA with on-the-fly decompression at large batch (`B=256` collapsed to `0.14x`).

## 14. Orthonormal FWHT (the Parseval-like property that exists here)

- **Mechanism**: in-place Walsh-Hadamard butterfly along the last axis, zero-padded to `d_pad`, scaled by `1/sqrt(d_pad)` so the transform is orthonormal (its own inverse). Preserves L2 norm and inner products exactly (up to rounding) -- this is what makes the rotated-index privacy trick work (`<Q_B, R K_A> = <R^T Q_B, K_A>`).
- **Where**: `xeno_py/xeno_py/fwht.py`, `core/xeno_bf16_v3.h` (FWHT / `ortho_seed` mentions), `real-kv-validation/RESULTS.md` (rotation invariance section).
- **Measured numbers**: rotated XPv4 query returns the same argmax and same chunks (`1/65536`) but `19.2x` slower at 1M (`18.176 ms` vs `0.945 ms`) because int8 quantization is not rotation-invariant; a separate dated run (2026-12-09, i7-7660U) measured `1.26x` (`0.551 ms` rotated vs `0.436 ms` plain) -- the two runs in the same doc disagree, which is why I quote both. Rotation hides direction but not norm.
- **Transferable to SpearVM?** Yes. An orthonormal Hadamard transform is O(d log d), allocation-free, and gives structured random rotations for free -- useful for quantization smoothing, privacy, and sketching. The measured caveat (bounds loosen after rotation in a quantized index) is worth remembering.

## 15. Micro-architectural findings that transfer to any SIMD kernel

- **Non-temporal stores on the decode path** (`real-kv-validation/RESULTS.md` §4): v7 decode `5.44 -> 8.04 GB/s` (RFO gain `1.48x`); clean re-runs median `1.58x` (paper claims `1.72x`). Top7 median `1.10x` when clean. Mechanism: NT stores avoid read-for-ownership traffic on the output buffer.
- **Register blocking is workload-specific**: int8 GEMV gained from 8-row blocking (`7b 2.01x prefill / 2.50x generation`), while the same trick on the v7 GEMV was a *loss* (`14.0 ms` vs `12.8 ms`, 2 rows) because v7's decode is register-bound (4 FMA accumulators + LUT + masks already exceed 16 YMM at 2 rows).
- **8-wide SIMD dot was a measured regression** (`docs/OPT_XPV4_FINDINGS.md`): `172 ns` baseline 4-wide vs `219 ns` 8-wide per 16-key chunk (`0.78x`), due to ymm spilling on Haswell.
- **maddubs saturation**: 7-bit activations are required on AVX2 (no VNNI); full 8-bit x gives `7.85e-02` max rel error vs `1.31e-02` for 7-bit (`RESULTS.md` §"VNNI check").
- **Transferable to SpearVM?** Yes -- these are exactly the "measure, don't assume" facts a kernel project needs: NT stores help the store-bound decode, wider SIMD can lose to spills, and register blocking must be re-measured per kernel.

---

## Top 3 ideas worth porting

1. **XPv4Mmap-style out-of-core layout with a tiny resident hot table** (`core/xeno_xpv4_mmap.h` + `core/xeno_xpv4.h`). Rationale: the Super-Page table is ~1.25 B/key and stays in RAM while the bulk is OS-mapped; measured `1274 MiB -> ~10 MiB` index RSS at 8.39M keys with mmap query median `0.864 ms` vs RAM `0.876 ms` (bitwise identical results), and `314x` RAM cut in the bench suite. It is the most directly reusable pattern for any kernel that must run on data larger than RAM, and the header-validation code is a ready-made template for safe mmap parsing.
2. **Zero-aware 5-lane tANS-11 exponent-plane storage tier** (`core/bf16/xeno_tans11_storage.c`). Rationale: best measured ratio among the codecs on real weights (`67.53%` two-plane, exp plane `34.49%`), GPR-only decode with an 8 KiB L1 table, a raw fallback that guarantees no expansion, and a format (`XNS1`) with CRC32. It is a compact, self-contained teaching example of a real ANS implementation with the non-obvious tricks (coprime spread, zero-aware normalization, 5 lanes to stay under one 64-bit load).
3. **Freivalds over F_{2^61-1} with a Merkle-bound certificate** (`core/exact/xeno_exact.c` §5, `xeno_py/xeno_py/proof_ledger.py`). Rationale: O(N^2) verification of an O(N^3) result with false-accept `2^{-61k}`, ~40 lines per kernel, exact modular arithmetic that already has a Lean proof of its reduction identity (`proofs/AegisV10.lean`). It gives SpearVM a cheap, principled integrity check for any approximate or GPU kernel.

Honourable mention: the certified-tier pruning criterion (`usecases/cert_tiers.py` + `docs/XENO_CERTIFIED.md`), which is the cleanest "lossy fast path with a proof of correctness" in the repo (`0 disagreement`, `71.7%` certified at k=3 on Digits).
