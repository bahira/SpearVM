"""Margin certificates: exhaustive small-domain agreement with brute force,
box certification, tamper rejection, determinism, ties."""
import itertools

from spur_math.margins import MarginModel

WEIGHTS = (
    ((2, -1, 0), (-1, 2, 1), (0, 1, -2)),
    ((1, 1, 0), (1, -1, 0), (-1, 0, 1)),
    ((0, 0, 1), (0, 0, 1), (0, 1, 0)),   # duplicate rows: permanent tie
)


def _winners(weights, x):
    scores = [sum(w * v for w, v in zip(row, x)) for row in weights]
    best = max(scores)
    return [a for a, s in enumerate(scores) if s == best]


def test_exhaustive_small_domain():
    """Every observation subset/value on 3 classes x 3 features, values 0..3:
    a certificate exists iff exactly one class wins every completion."""
    domain = range(4)
    checked = 0
    for W in WEIGHTS:
        model = MarginModel(W)
        for states in itertools.product(*[("box",) + tuple(domain)] * 3):
            obs = {}
            boxed = []
            for j, st in enumerate(states):
                if st == "box":
                    obs[j] = (0, 3)
                    boxed.append(j)
                else:
                    obs[j] = st
            cert = model.certify(obs)
            completions = []
            for vals in itertools.product(domain, repeat=len(boxed)):
                x = [st for st in states]
                for j, v in zip(boxed, vals):
                    x[j] = v
                completions.append(x)
            certified = [a for a in range(len(W))
                         if all(_winners(W, x) == [a] for x in completions)]
            if cert is None:
                assert certified == []
            else:
                assert certified == [cert["winner"]]
                assert model.verify(cert)
            checked += 1
    assert checked == 375


def test_certify_box_matches_bruteforce():
    W = WEIGHTS[0]
    model = MarginModel(W)
    boxes = (
        ((0, 0, 0), (2, 2, 2)),
        ((0, 0, 0), (3, 3, 3)),
        ((1, -1, 0), (1, 1, 0)),          # single point
        ((-2, -2, -2), (2, 2, 2)),
    )
    for lo, hi in boxes:
        cert = model.certify_box(lo, hi)
        winners = {tuple(_winners(W, x))
                   for x in itertools.product(*[range(a, b + 1)
                                                for a, b in zip(lo, hi)])}
        expected = None
        if len(winners) == 1:
            only = next(iter(winners))
            expected = only[0] if len(only) == 1 else None
        assert (None if cert is None else cert["winner"]) == expected
        if cert is not None:
            assert model.verify(cert)


def test_verify_rejects_tampering():
    model = MarginModel(WEIGHTS[0])
    cert = model.certify({0: 3, 1: 0, 2: 2})
    assert cert is not None and model.verify(cert)

    assert not model.verify(dict(cert, winner=(cert["winner"] + 1) % 3))
    assert not model.verify(dict(cert, observations=cert["observations"][:-1]))
    j, lo, hi = cert["observations"][0]
    assert not model.verify(dict(cert, observations=((j, lo + 1, hi + 1),)
                                + cert["observations"][1:]))
    rows = [list(r) for r in cert["margins"]]
    rows[0][1] = (rows[0][1] or 0) + 1
    assert not model.verify(dict(cert, margins=tuple(map(tuple, rows))))


def test_deterministic():
    a, b = MarginModel(WEIGHTS[0]), MarginModel(WEIGHTS[0])
    obs = {0: 2, 2: (0, 3)}
    first = a.certify(obs)
    assert first == a.certify(obs) == b.certify(obs)
    if first is not None:
        assert a.verify(first)


def test_ties_are_not_certified():
    model = MarginModel(((1, 0), (-1, 0)))
    assert model.certify({0: 0}) is None             # exact tie
    assert model.certify({0: (0, 0)}) is None
    cert = model.certify({0: 1})
    assert cert is not None and cert["winner"] == 0
    assert MarginModel(((1, 0), (1, 0))).certify({0: 5}) is None   # identical classes


def test_absent_features_are_unbounded():
    model = MarginModel(((1, 0), (-1, 0)))
    assert model.certify({}) is None                 # feature 0 can flip the winner
    flat = MarginModel(((1, 5), (-1, 5)))            # feature 1 never changes a margin
    cert = flat.certify({0: 2})
    assert cert is not None and cert["winner"] == 0 and flat.verify(cert)
