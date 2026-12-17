"""GGUF sidecar: exact rebuild (sha256) for f32/f16/bf16/quantized tensors,
BF16 compression when it wins, corruption rejected by the container CRC."""
import hashlib

import numpy as np
import pytest

from spur_math.gguf_sidecar import pack, unpack

from test_gguf import _write_gguf


def _skewed_bf16(rng, n):
    """float32 randn -> bf16 bits: a skewed exponent histogram the codec likes."""
    return (rng.standard_normal(n).astype(np.float32).view(np.uint32) >> 16
            ).astype(np.uint16)


def _tiny_gguf(tmp_path, name="t.gguf"):
    rng = np.random.default_rng(0)
    w32 = rng.standard_normal((2, 3)).astype(np.float32)
    w16 = rng.standard_normal(4).astype(np.float16)
    wb = _skewed_bf16(rng, 4096)
    meta = [("general.name", 8, "sidecar-test"), ("n_layer", 4, 2)]
    p = _write_gguf(tmp_path / name, meta,
                    [("w32", (3, 2), 0, w32.tobytes()),
                     ("w16", (4,), 1, w16.tobytes()),
                     ("wb", (4096,), 30, wb.tobytes())])
    return p


def test_sidecar_roundtrip_is_exact(tmp_path):
    p = _tiny_gguf(tmp_path)
    orig = p.read_bytes()
    stats = pack(p)
    assert stats["bf16_compressed"] == 1        # the skewed bf16 tensor
    q = tmp_path / "rebuilt.gguf"
    out = unpack(stats["path"], q)
    assert q.read_bytes() == orig
    assert out["sha256"] == hashlib.sha256(orig).hexdigest()


def test_sidecar_stores_quantized_tensors_raw(tmp_path):
    # Q4_0 payload: the sidecar never decodes a tensor, it just roundtrips bytes
    q4 = bytes(range(18))
    p = _write_gguf(tmp_path / "q.gguf", [], [("q4", (32,), 2, q4)])
    stats = pack(p)
    assert stats["bf16_compressed"] == 0
    out = tmp_path / "q2.gguf"
    unpack(stats["path"], out)
    assert out.read_bytes() == p.read_bytes()


def test_sidecar_with_no_tensors(tmp_path):
    p = _write_gguf(tmp_path / "empty.gguf", [("general.name", 8, "x")], [])
    stats = pack(p)
    out = tmp_path / "empty2.gguf"
    unpack(stats["path"], out)
    assert out.read_bytes() == p.read_bytes()


def test_sidecar_corruption_rejected(tmp_path):
    p = _tiny_gguf(tmp_path)
    stats = pack(p)
    raw = bytearray((tmp_path / "t.gguf.gsck").read_bytes())
    raw[-5] ^= 0xFF
    (tmp_path / "bad.gsck").write_bytes(raw)
    with pytest.raises(ValueError, match="CRC"):
        unpack(tmp_path / "bad.gsck", tmp_path / "x.gguf")
