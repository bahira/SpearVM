# SpearVM — CPU SIMD math and neural network kernels, no GPU required

SpearVM is a small numerical runtime in C and Python: vectorized transcendental
kernels, tiled matrix multiplication, a fused GELU feed-forward layer, a minimal MLP
training loop with Adam, and a portable x64 JIT. It targets x86-64 with AVX2 + FMA and
selects AVX-512 automatically when available.

The interesting part is not raw speed. It is that a full training and serving path
fits in one dependency-free library you can read end to end.

![CPU](https://img.shields.io/badge/CPU-AVX2%20%2F%20AVX512-6366f1?style=flat-square)
![MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)

## Install

```sh
pip install spur-math
```

PyPI 0.5.3 may fail to import on Linux due to missing native sources. Build from this
repository instead:

```sh
python build_package.py --install
```

## Usage

```python
from spur_math.nn import SpearMLP, Adam, train_step

net = SpearMLP([64, 128, 10], seed=0)
opt = Adam(net, lr=3e-3)
for xb, yb in batches:
    loss = train_step(net, opt, xb, yb)
```

## Benchmarks as originally measured

| Workload | SpearVM | Baseline |
|---|---:|---:|
| Digits MLP training | 0.41 s | PyTorch 0.71 s |
| Digits batch serving (1024) | 2.8M samples/s | PyTorch 2.3M/s |
| f32 matmul 512³ (AVX-512) | 1.8 ms | OpenBLAS 1.3 ms |
| Transformer encoder, batch 1 | 45.9 ms | PyTorch 36.4 ms; ONNX 31.5 ms |

These are historical documented measurements, not freshly reproduced. Plain GEMM and
the transformer encoder I tested are slower than the baselines. See
[`docs/USECASES.md`](docs/USECASES.md), [`docs/BENCH_ENCODER_E2E.md`](docs/BENCH_ENCODER_E2E.md)
and the [original technical notes](docs/README-technical-original.md) for method and
precision tables.

## Build and test

```sh
make
make test
python -m pytest tests/ -q
```

## Limits

- CPU only. There is no universal performance advantage, and the table above shows
  where SpearVM loses.
- The fused GELU approximation has a documented maximum error around 2e-5.
- Published Linux packaging needs a new release.

## License

MIT.
