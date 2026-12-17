"""mmap checkpoint container: roundtrip, CRC/header corruption, mmap laziness,
MiniGPT save_mmap/load_mmap."""
import os

import numpy as np
import pytest

from spur_math.checkpoint import load, save
from spur_math.transformer import MiniGPT


def test_container_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {"a": rng.standard_normal((4, 5)).astype(np.float32),
              "b": np.arange(7, dtype=np.int64),
              "empty": np.zeros((0, 3), np.float32)}
    p = tmp_path / "ckpt.bin"
    save(p, arrays, meta={"note": "hi", "n": 3})
    for mmap in (True, False):
        got, meta = load(p, mmap=mmap, check=True)
        assert meta == {"note": "hi", "n": 3}
        for k, v in arrays.items():
            assert got[k].dtype == v.dtype and got[k].shape == v.shape
            np.testing.assert_array_equal(np.asarray(got[k]), v)
        if mmap:
            assert isinstance(got["a"], np.memmap)
    with open(p, "rb") as f:
        assert len(f.read(64)) == 64      # fixed 64-byte header


def test_container_detects_corruption(tmp_path):
    rng = np.random.default_rng(1)
    arrays = {"w": rng.standard_normal((16, 8)).astype(np.float32)}
    p = tmp_path / "ckpt.bin"
    save(p, arrays)
    raw = bytearray(p.read_bytes())

    bad = bytearray(raw)
    bad[64 + 10] ^= 0xFF                      # metadata byte
    q = tmp_path / "bad_meta.bin"
    q.write_bytes(bad)
    with pytest.raises(ValueError):
        load(q)

    bad = bytearray(raw)
    bad[-5] ^= 0xFF                           # payload byte
    q2 = tmp_path / "bad_payload.bin"
    q2.write_bytes(bad)
    with pytest.raises(ValueError, match="CRC"):
        load(q2, check=True)
    got, _ = load(q2, check=False)            # fast path skips the CRC
    assert got["w"].shape == (16, 8)

    bad = bytearray(raw)
    bad[0:7] = b"NOTMAGI"
    q3 = tmp_path / "bad_magic.bin"
    q3.write_bytes(bad)
    with pytest.raises(ValueError):
        load(q3)

    q4 = tmp_path / "truncated.bin"
    q4.write_bytes(raw[:100])
    with pytest.raises(ValueError):
        load(q4)


def test_mmap_is_zero_copy(tmp_path):
    rng = np.random.default_rng(2)
    arr = rng.standard_normal((64, 32)).astype(np.float32)
    p = tmp_path / "z.bin"
    save(p, {"x": arr})
    got, _ = load(p, mmap=True)
    assert isinstance(got["x"], np.memmap)
    np.testing.assert_array_equal(got["x"], arr)


def test_minigpt_save_mmap_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    m = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=5)
    m.chars = list("abcdefghi")
    idx = rng.integers(0, 9, (1, 6))
    p = tmp_path / "lm.spck"
    m.save_mmap(p)
    m2 = MiniGPT.load_mmap(p)
    assert m2.chars == m.chars and m2.config() == m.config()
    np.testing.assert_array_equal(m.predict_logits(idx), m2.predict_logits(idx))
    # a memmap-loaded model can still be trained (Adam copies the weights)
    from spur_math.transformer import Adam, train_step
    opt = Adam(m2, lr=1e-2)
    l = train_step(m2, opt, idx, idx)
    assert np.isfinite(l)
    # MLA bases survive the container too
    m3 = MiniGPT(vocab=9, ctx=6, d=8, heads=2, hidden=12, seed=5, kv_rank=2)
    m3.save_mmap(str(tmp_path / "mla.spck"))
    m4 = MiniGPT.load_mmap(str(tmp_path / "mla.spck"))
    assert np.array_equal(m3.Dk, m4.Dk) and np.array_equal(m3.Dv, m4.Dv)
