"""Cross-ISA integer invariant: the VNNI/AVX2/scalar paths of the i16 x i8
dot must return the same exact int64 for every input, tails included."""
import numpy as np

import spur_math as sm


def _ref(a, b):
    return int(np.dot(a.astype(np.int64), b.astype(np.int64)))


def test_dot_i16_i8_exact_over_many_shapes():
    rng = np.random.default_rng(0)
    for n in (0, 1, 7, 15, 16, 31, 32, 33, 64, 100, 1000, 8192, 8193):
        a = rng.integers(-32768, 32768, n, dtype=np.int32).astype(np.int16)
        b = rng.integers(-128, 128, n, dtype=np.int32).astype(np.int8)
        assert sm.dot_i16_i8(a, b) == _ref(a, b), n
    # extreme values: the whole int16 range against the whole int8 range
    a = np.array([32767, -32768, 32767, -32768], np.int16)
    b = np.array([127, -128, -128, 127], np.int8)
    assert sm.dot_i16_i8(a, b) == _ref(a, b)


def test_dot_i16_i8_invariant_protocol():
    """The protocol: 200 random cases, every length class, exact equality
    with the int64 reference - the same test either ISA path must pass."""
    rng = np.random.default_rng(1)
    assert isinstance(sm.has_vnni(), bool)
    for _ in range(200):
        n = int(rng.integers(1, 300))
        a = rng.integers(-32768, 32768, n, dtype=np.int32).astype(np.int16)
        b = rng.integers(-128, 128, n, dtype=np.int32).astype(np.int8)
        assert sm.dot_i16_i8(a, b) == _ref(a, b)
    with np.testing.assert_raises(ValueError):
        sm.dot_i16_i8(np.zeros(3, np.int16), np.zeros(4, np.int8))
