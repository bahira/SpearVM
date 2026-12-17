"""BF16 Top7-3Bit codec: bit-exact roundtrip, LUT choice, escape stream,
size behavior, malformed payload rejection."""
import numpy as np
import pytest

from spur_math.bf16_codec import N_LUT, compress, compressed_size, decompress


def _skewed(rng, n):
    """Real-looking bf16: float32 randn truncated to its top 16 bits."""
    f = rng.standard_normal(n).astype(np.float32)
    return (f.view(np.uint32) >> 16).astype(np.uint16)


def _roundtrip(x):
    x = np.asarray(x, dtype=np.uint16)
    y = decompress(compress(x))
    assert y.dtype == np.uint16
    assert y.shape == x.shape
    assert np.array_equal(y, x)


def test_bit_exact_roundtrip():
    rng = np.random.default_rng(0)
    _roundtrip(rng.integers(0, 1 << 16, 1000, dtype=np.uint32).astype(np.uint16))
    _roundtrip(_skewed(rng, 4096).reshape(64, 64))
    _roundtrip(np.zeros(64, np.uint16))
    _roundtrip(np.array([0xBFC0], np.uint16))
    # length not a multiple of 8: the packer's tail is zero-padded
    _roundtrip(_skewed(rng, 1003))
    # NaN / Inf bit patterns, both signs
    _roundtrip(np.array([0x7F80, 0xFF80, 0x7FC0, 0xFFC0, 0x7FFF, 0xFFFF],
                        np.uint16))


def test_lut_is_ascending_top7():
    rng = np.random.default_rng(1)
    x = _skewed(rng, 5000)
    p = compress(x)
    assert not p.get("raw")
    lut = p["lut"]
    counts = np.bincount((x >> 7) & 0xFF, minlength=256)
    assert len(lut) == N_LUT
    assert list(lut) == sorted(lut)
    # every kept exponent is at least as frequent as every rejected one
    assert counts[lut].min() >= np.delete(counts, lut).max()


def test_escape_stream_more_than_seven_exponents():
    exps = np.arange(120, 130, dtype=np.uint16)          # 10 distinct
    x = np.repeat(exps << 7, 9) | np.tile(np.arange(9, dtype=np.uint16), 10)
    p = compress(x)
    assert not p.get("raw")
    exp = (x >> 7) & 0xFF
    outside = ~np.isin(exp, p["lut"])
    assert outside.any()
    # escape exponents follow in element order
    assert np.array_equal(p["escape"], exp[outside].astype(np.uint8))
    assert np.array_equal(decompress(p), x)


def test_size_skewed_compresses_uniform_falls_back():
    rng = np.random.default_rng(2)
    n = 1 << 14
    p = compress(_skewed(rng, n))
    assert not p.get("raw")
    assert 8.0 * compressed_size(p) / n < 16.0            # measured, not assumed
    # uniform exponents: escapes dominate, so compress documents raw fallback
    uniform = ((rng.integers(0, 256, n, dtype=np.uint16) << 7)
               | rng.integers(0, 128, n, dtype=np.uint16))
    q = compress(uniform)
    assert q.get("raw") is True
    assert compressed_size(q) == uniform.nbytes


def test_decompress_rejects_truncated_codes():
    rng = np.random.default_rng(3)
    p = compress(_skewed(rng, 300))
    assert not p.get("raw")
    bad = dict(p)
    bad["codes"] = p["codes"][:-1]
    with pytest.raises(ValueError):
        decompress(bad)
