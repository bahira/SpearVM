# SpearVM

**CPU-native SIMD math and neural network kernels — Python / C, no GPU required.**

![CPU](https://img.shields.io/badge/CPU-AVX2%20%2F%20AVX512-6366f1?style=flat-square) ![MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square) [![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?style=flat-square&logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

## Quick start

```sh
pip install spur-math
```

> PyPI 0.5.3 may fail to import on Linux due to missing native sources. Build from this repository with `python build_package.py --install`. Requires x86-64 AVX2 + FMA; AVX-512 is selected automatically when available.

## Capabilities

Vectorized transcendental kernels, tiled matrix multiplication, fused GELU feed-forward layers, MLP training, Adam, prepacked batch inference and a portable x64 JIT.

```python
from spur_math.nn import SpearMLP, Adam, train_step
net = SpearMLP([64, 128, 10], seed=0)
opt = Adam(net, lr=3e-3)
for xb, yb in batches:
    loss = train_step(net, opt, xb, yb)
```

## Documented benchmarks

| Workload | SpearVM | Baseline |
|---|---:|---:|
| Digits MLP training | 0.41 s | PyTorch 0.71 s |
| Digits batch serving (1024) | 2.8M samples/s | PyTorch 2.3M/s |
| f32 matmul 512³ (AVX-512) | 1.8 ms | OpenBLAS 1.3 ms |
| Transformer encoder, batch 1 | 45.9 ms | PyTorch 36.4 ms; ONNX 31.5 ms |

These are historical documented measurements, not newly reproduced. Pure GEMM and the tested Transformer are slower than the baselines. See [use cases](docs/USECASES.md), [encoder benchmark](docs/BENCH_ENCODER_E2E.md) and [original technical notes](docs/README-technical-original.md).

## Build and test

```sh
make
make test
python -m pytest tests/ -q
```

## Limitations

CPU only; no universal performance advantage. The fused GELU approximation has documented maximum error around 2e-5. Published Linux packaging requires a new release. Full precision tables, architecture and roadmap are preserved in the [original technical notes](docs/README-technical-original.md).

## Enterprise Support & Custom SIMD Kernel Engineering

Need custom AVX2 / AVX-512 / NEON C99 kernels, zero-`libm` transcendental approximations, or low-latency CPU inference optimization tailored to your production workload?

- **Custom Kernel Fusion & Tuning:** Tailored SIMD transcendental activations (`gelu`, `erf`, `silu`, `exp`), prepacked GEMM/GEMV micro-kernels, and x64 JIT specialization.
- **Cross-Platform Packaging & Integration:** Standalone C99 static/shared libraries and clean Python/C++ bindings with reproducible numerical parity suites.
- **Inference & Compression Consulting:** Full-stack CPU/GPU runtime optimization paired with [XENO](https://github.com/bahira/xeno-2765) lossless BF16 compression.

**Inquiries & Consulting:** Open an issue on [GitHub](https://github.com/bahira/SpearVM/issues) or support ongoing open-source development via [Ko-fi](https://ko-fi.com/bahira).

## License

MIT.
