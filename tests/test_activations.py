"""Algebraic activations (speararchitecture S1-S4): parity vs exact
references, exact identities, the fast-slot gate, and the centered-interval
certificates."""
import math

import numpy as np

from spur_math.activations import (ALU_COST, GELU, PHI, certify_rational_sqrt,
                                   fast_slot_admissible, gelu, phi, silu,
                                   softplus, softsign, tanh_indomain,
                                   wasserstein1)


def _erf(x):
    return np.vectorize(math.erf)(x)


def test_parity_against_exact_references():
    g = np.linspace(-8.0, 8.0, 40001)
    assert np.abs(silu(g) - g / (1.0 + np.exp(-g))).max() <= 4.5e-2
    true_gelu = 0.5 * g * (1.0 + _erf(g / np.sqrt(2.0)))
    assert np.abs(gelu(g) - true_gelu).max() <= 5.5e-2
    assert np.abs(softplus(g) - np.logaddexp(0.0, g)).max() <= 2.5e-4
    g4 = np.linspace(-4.0, 4.0, 20001)
    true_phi = 0.5 * (1.0 + _erf(g4 / np.sqrt(2.0)))
    assert np.abs(phi(g4) - true_phi).max() <= 5.0e-3
    assert np.abs(phi(g) - 0.5 * (1.0 + _erf(g / np.sqrt(2.0)))).max() <= 5.0e-2
    t = np.linspace(-1.0, 1.0, 20001)
    assert np.abs(tanh_indomain(t) - np.tanh(t)).max() <= 2.0e-5


def test_softsign_is_exact_and_bounded():
    x = np.linspace(-50.0, 50.0, 1001)
    y = softsign(x)
    assert np.allclose(y, x / (1.0 + np.abs(x)), rtol=0, atol=0)
    assert np.all(np.abs(y) < 1.0)


def test_wasserstein1_identity():
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.0, 0.5, 0.5])
    assert wasserstein1(p, q) == 1.0               # one bin of mass moved
    assert wasserstein1(p, p) == 0.0
    rng = np.random.default_rng(0)
    a = rng.random(32)
    a /= a.sum()
    b = rng.random(32)
    b /= b.sum()
    cdf = float(np.abs(np.cumsum(a) - np.cumsum(b)).sum())
    assert abs(wasserstein1(a, b) - cdf) < 1e-12


def test_fast_slot_gate():
    champ = {"err": 2e-5, "cost": ALU_COST["gelu_exact_erf"]}
    cand = {"err": 0.05, "cost": ALU_COST["gelu_rational"]}
    assert fast_slot_admissible(champ, cand)       # less accurate, cheaper
    assert not fast_slot_admissible(champ, dict(cand, err=1e-5))   # not worse
    assert not fast_slot_admissible(champ, dict(cand, cost=27))    # not cheaper
    assert not fast_slot_admissible(champ, dict(cand, err=float("nan")))


def test_gelu_rational_certificate():
    bound = certify_rational_sqrt(GELU, "gelu", -8, 8, nsub=128, n_erf=100)
    x = np.linspace(-8.0, 8.0, 20001)
    ref = 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))
    measured = float(np.abs(gelu(x) - ref).max())
    assert float(bound) >= measured
    assert float(bound) < measured * 10


def test_phi_rational_certificate():
    bound = certify_rational_sqrt(PHI, "phi", -4, 4, nsub=256, n_erf=40)
    x = np.linspace(-4.0, 4.0, 20001)
    ref = 0.5 * (1.0 + _erf(x / np.sqrt(2.0)))
    measured = float(np.abs(phi(x) - ref).max())
    assert float(bound) >= measured
    assert float(bound) < measured * 10
