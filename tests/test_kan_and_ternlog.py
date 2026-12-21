"""Tests for M9 (SPUR-KAN vs TEX-KAN) and M4 (SPUR-TERNLOG Python reference)."""
import time

import numpy as np

from spur_math import kan, ternlog


def test_ternlog_python_reference_common_gates():
    a = 0xF0F0F0F0F0F0F0F0
    b = 0xCCCCCCCCCCCCCCCC
    c = 0xAAAAAAAAAAAAAAAA
    assert ternlog.eval_ternlog_u64(a, b, c, ternlog.IMM8_XOR3) == (a ^ b ^ c)
    assert ternlog.eval_ternlog_u64(a, b, c, ternlog.IMM8_MAJ) == ((a & b) | (a & c) | (b & c))
    mask = (1 << 64) - 1
    assert ternlog.eval_ternlog_u64(a, b, c, ternlog.IMM8_MUX) == ((a & b) | ((a ^ mask) & c))
    planes = [bytes([0xF0]) * 64, bytes([0xCC]) * 64, bytes([0xAA]) * 64]
    sc, outs = ternlog.eval_dag_512(
        planes,
        [ternlog.TernGate(0, 1, 2, 0x96), ternlog.TernGate(0, 1, 2, 0xE8)],
        [3, 4],
    )
    assert len(sc) == 2 and outs[0] == bytes([0xF0 ^ 0xCC ^ 0xAA]) * 64


def test_kan_lut_and_cubic_psnr_and_speed():
    def target(v):
        return np.sin(3.0 * v) + 0.5 * v * np.tanh(v)

    rng = np.random.default_rng(0)
    x = rng.uniform(-2.0, 2.0, size=262144).astype(np.float32)
    ref = target(x.astype(np.float64)).astype(np.float32)

    lut = target(np.linspace(-2.0, 2.0, 256)).astype(np.float32)
    c0, c1, c2, c3 = kan.fit_cubic_hermite_1d(target, -2.0, 2.0, 64)

    y_lut = kan.kan_lut_f32(x, lut, -2.0, 2.0)
    y_cub = kan.kan_cubic_f32(x, c0, c1, c2, c3, -2.0, 2.0)
    p_lut = kan.psnr_db(ref, y_lut)
    p_cub = kan.psnr_db(ref, y_cub)
    assert p_lut > 55.0, p_lut
    assert p_cub > 110.0, p_cub

    # 3D trilinear 8x8x8 TEX-KAN CPU reference (vol layout: [z, y, x])
    g = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    vol = (0.3 * X + 0.5 * Y + 0.2 * Z).astype(np.float32)  # exact linear field
    qx = rng.uniform(0.0, 1.0, size=262144).astype(np.float32)
    qy = rng.uniform(0.0, 1.0, size=262144).astype(np.float32)
    qz = rng.uniform(0.0, 1.0, size=262144).astype(np.float32)
    y_tex = kan.kan_tex3d_ref_f32(qx, qy, qz, vol)
    ref_tex = 0.3 * qx + 0.5 * qy + 0.2 * qz
    p_tex = kan.psnr_db(ref_tex, y_tex)
    assert p_tex > 120.0, p_tex

    # Sanity timing (informational; asserts finite positive throughput)
    t0 = time.perf_counter()
    for _ in range(5):
        kan.kan_lut_f32(x, lut, -2.0, 2.0)
    assert (time.perf_counter() - t0) > 0.0
