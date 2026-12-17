"""Orthonormal FWHT (xeno fwht.py): self-inverse, preserves L2 norm and inner
products, zero-pads to a power of two."""
import numpy as np

from spur_math.fwht import fwht_last_axis


def test_fwht_is_orthonormal_and_self_inverse():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 16))
    y = fwht_last_axis(x)
    assert y.shape == x.shape
    np.testing.assert_allclose(fwht_last_axis(y), x, atol=1e-12)
    np.testing.assert_allclose((y ** 2).sum(-1), (x ** 2).sum(-1), rtol=1e-12)
    z = rng.standard_normal((3, 16))
    fz = fwht_last_axis(z)
    np.testing.assert_allclose((y * fz).sum(-1), (x * z).sum(-1), atol=1e-11)


def test_fwht_zero_pads_to_next_power_of_two():
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    y = fwht_last_axis(x)
    assert y.shape == (1, 8)
    np.testing.assert_allclose(fwht_last_axis(y), np.pad(x, ((0, 0), (0, 3))),
                               atol=1e-12)
    # float32 stays float32; explicit d_pad works; non-power-of-two rejected
    assert fwht_last_axis(x.astype(np.float32)).dtype == np.float32
    assert fwht_last_axis(x, d_pad=16).shape == (1, 16)
    try:
        fwht_last_axis(x, d_pad=6)
        raise AssertionError("non-power-of-two d_pad accepted")
    except ValueError:
        pass
