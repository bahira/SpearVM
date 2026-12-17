<div align="center">

# SpearVM

**CPU SIMD math and neural network kernels — no GPU required**

[![CI](https://github.com/bahira/SpearVM/actions/workflows/ci.yml/badge.svg)](https://github.com/bahira/SpearVM/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/spur-math?color=3fb950&label=PyPI%20spur-math)](https://pypi.org/project/spur-math/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![C99 / AVX2 / AVX-512](https://img.shields.io/badge/C99-AVX2%20%2F%20AVX--512-6366f1.svg)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Ko-fi](https://img.shields.io/badge/Support-Ko--fi-ff5e5b?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

**[Quickstart](#quickstart)** · **[Verified results](#verified-results)** · **[What's inside](#whats-inside)** · **[Honest limits](#honest-limits)** · **[Documentation](#documentation)**

Canonical repository: **`https://github.com/bahira/SpearVM`**

</div>

SpearVM is a small numerical runtime in C and Python: vectorized transcendental kernels, tiled matrix multiplication, a fused GELU feed-forward layer, a minimal MLP training loop with Adam, a character-level MiniGPT with KV-cache inference, and a portable x64 JIT. It targets x86-64 with AVX2 + FMA and selects AVX-512 automatically when available.

The interesting part is not raw speed. It is that a full training and serving path fits in one small library you can read end to end.

---

## Quickstart

### 1. Install

```sh
pip install spur-math
```

PyPI 0.5.3 may fail to import on Linux due to missing native sources. Build from this repository instead:

```sh
python build_package.py --install
```

### 2. Train a tiny net

```python
from spur_math.nn import SpearMLP, Adam, train_step

net = SpearMLP([64, 128, 10], seed=0)
opt = Adam(net, lr=3e-3)
for xb, yb in batches:
    loss = train_step(net, opt, xb, yb)
```

### 3. A character LM with cached decoding

```python
from spur_math.transformer import MiniGPT

m = MiniGPT.load("lm.npz")      # checkpoint: weights + architecture + vocabulary
text = m.generate("SpearVM ", n_tokens=120, temperature=0.8)

# variants: MiniGPT(..., attn="llllllls") for a 7:1 hybrid stack,
# attn="linear", window=32 for bounded local attention, kv_rank=8 for the
# MLA latent cache - see docs/MINI-GPT.md.
```

### 4. Build and test from source

```sh
make
make test
python -m pytest tests/ -q
```

---

## Verified results

### Documented benchmarks (as originally measured)

| Workload | SpearVM | Baseline |
|---|---:|---:|
| Digits MLP training | 0.41 s | PyTorch 0.71 s |
| Digits batch serving (1024) | 2.8M samples/s | PyTorch 2.3M/s |
| f32 matmul 512³ (AVX-512) | 1.8 ms | OpenBLAS 1.3 ms |
| Transformer encoder, batch 1 | 45.9 ms | PyTorch 36.4 ms; ONNX 31.5 ms |

These are historical documented measurements, not freshly reproduced. Plain GEMM and the transformer encoder tested here are slower than the baselines. See [`docs/USECASES.md`](docs/USECASES.md), [`docs/BENCH_ENCODER_E2E.md`](docs/BENCH_ENCODER_E2E.md) and the [original technical notes](docs/README-technical-original.md) for method and precision tables.

### Cross-ecosystem prototypes (CI-verified on `ubuntu-latest`)

From the technique-synthesis track ([`docs/goal/findings.md`](docs/goal/findings.md)): each row is a measured prototype with its test, not a claim.

| Prototype | Measured result | Status |
|---|---|---|
| KV cache + sliding-window fallback | bit-exact vs full recompute; decode 3.08x at ctx 256 (54.1 vs 166.7 ms) | wins |
| Linear attention O(N) + exact backward | exact vs the quadratic definition; 26.76x vs softmax at T=2048 | wins |
| Speculative decoding (MTP-style draft) | output identical to greedy; acceptance 24.1/12.0/6.0%, speedup 0.59x/0.44x/0.29x (K=2/4/8) | loses with this draft |
| Exact accumulation + Freivalds audit | order-free exact sums (`[1e16, 1, -1e16, 1] -> 2`), false accept `<= P^-rounds` | exact |
| MLA-style latent KV cache | exact at full rank in f64 (4.11e-15); cache 1-8x smaller; no CPU speed win | exact, no speed win |
| PHOTON-lite bounded window | quality parity at short context (2.7514 vs 2.8056); 8x cache bound; decode 18.8 vs 28.2 ms | wins |
| Hybrid linear/softmax stack | 2 layers: `ss` 2.7979 vs `ls` 3.6047 vs `ll` 3.6868 mean loss | 1:1 does not recover quality |
| Bernstein certificate of the erf rational | sup error on [0, 3.5] **proved <= 1.472e-4** (measured 2.337e-5; plain subdivision 7.7e5) | proved |

Quality numbers are mean final loss on a 37k-char corpus, 120 steps, 2 seeds - a 0.1M-parameter char LM, not a scale claim.

---

## What's inside

| Component | Path | Role |
|---|---|---|
| C kernels | [`src/spur_kernels.c`](src/spur_kernels.c) | AVX2/AVX-512 GELU, erf, tanh, sigmoid, softmax, layernorm, f32/f64 tiled GEMM, fused GEMM+GELU, Adam |
| Portable JIT | [`src/spur_posix.c`](src/spur_posix.c), [`spur_math/_jit.py`](spur_math/_jit.py) | x64 encoder/executor, per-kernel slots, thread-safe builds |
| Python API | [`spur_math/__init__.py`](spur_math/__init__.py) | ctypes bindings and numpy-friendly wrappers |
| NN + optimizer | [`spur_math/nn.py`](spur_math/nn.py) | `SpearMLP`, `Adam`, `train_step` |
| Graph runtime | [`spur_math/graph.py`](spur_math/graph.py) | small op graph with a fusion pass (`matmul_nt` + `gelu`) |
| MiniGPT | [`spur_math/transformer.py`](spur_math/transformer.py) | char LM: n-layer stack, per-layer softmax/linear attention, KV cache, MLA latent cache, bounded window, save/load |
| Linear attention | [`spur_math/linear_attn.py`](spur_math/linear_attn.py) | O(N) prefix-scan operator with exact backward |
| Speculative decoding | [`spur_math/spec_decode.py`](spur_math/spec_decode.py) | greedy draft/verify, exact output |
| Exact numerics | [`spur_math/exact.py`](spur_math/exact.py) | exponent-bucket exact sums/dots, Freivalds check, exact matmul audit |
| Certificates | [`spur_math/certify.py`](spur_math/certify.py) | exact rational intervals, erf series enclosure, Bernstein-hull certificate |
| Examples | [`examples/`](examples/) | training, serving, benches (`bench_kv`, `bench_linear_attn`, `bench_spec`, `bench_hybrid`, `bench_mla`, `bench_photon`) |

---

## Honest limits

- CPU only. There is no universal performance advantage, and the benchmark table above shows where SpearVM loses.
- The fused GELU approximation has a documented maximum error around 2e-5 (the erf rational is now certified `<= 1.472e-4` on [0, 3.5]).
- Published Linux packaging needs a new release.
- The transformer prototypes are measured on a 0.1M-parameter char LM at short context - the qualitative findings (linear-attention quality wall, spec-decode overhead) reproduce published results, but the absolute numbers do not transfer to scale.
- No bf16/fp16 kernels: there is no avx512_bf16 hardware here to verify them against, and every number in this repo is measured.

---

## Documentation

- [`docs/MINI-GPT.md`](docs/MINI-GPT.md): the character LM, its training and generation.
- [`docs/AUDIT-F32-TRAINING.md`](docs/AUDIT-F32-TRAINING.md): f32 training precision audit.
- [`docs/USECASES.md`](docs/USECASES.md), [`docs/BENCH_ENCODER_E2E.md`](docs/BENCH_ENCODER_E2E.md): use cases and end-to-end encoder benchmarks.
- [`docs/CHAMPIONS_SUPERSPEAR.md`](docs/CHAMPIONS_SUPERSPEAR.md): comparison against superspear's audited kernels.
- [`docs/goal/findings.md`](docs/goal/findings.md): the cross-ecosystem synthesis report (surveys, mapping, ranked combos, measured prototypes).
- [`docs/README-technical-original.md`](docs/README-technical-original.md): the original technical notes.

---

## License

MIT. Support development on [Ko-fi](https://ko-fi.com/bahira).
