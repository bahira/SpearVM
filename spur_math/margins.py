"""Exact integer margin certificates for argmax decisions.

A MarginModel scores class a on input x as sum_j weights[a][j] * x_j. An
observation fixes a feature exactly or bounds it to an integer interval; a
feature absent from the observation is unconstrained (any integer). A
certificate records the observations and the pairwise minimum margins
T[a][b] = min over completions of score(a) - score(b); class a is certified
only when T[a][b] > 0 for every b != a, so ties are never certified.

All arithmetic is exact Python ints; a margin of None means unbounded below.
"""


class MarginModel:
    def __init__(self, weights):
        rows = tuple(tuple(int(w) for w in row) for row in weights)
        if not rows or not rows[0] or len({len(r) for r in rows}) != 1:
            raise ValueError("weights must be a non-empty (n_classes, n_features) matrix")
        self.weights = rows
        self.n_classes = len(rows)
        self.n_features = len(rows[0])

    def _observations(self, obs):
        out = {}
        for j, val in obs.items():
            j = int(j)
            if not 0 <= j < self.n_features:
                raise ValueError(f"feature {j} out of range")
            if isinstance(val, (tuple, list)):
                if len(val) != 2:
                    raise ValueError("an interval is (lo, hi)")
                lo, hi = int(val[0]), int(val[1])
            else:
                lo = hi = int(val)
            if lo > hi:
                raise ValueError("empty interval")
            out[j] = (lo, hi)
        return out

    def _table(self, obs):
        """Pairwise minimum margins T[a][b]; None means unbounded below."""
        C = self.n_classes
        T = [[0] * C for _ in range(C)]
        for j in range(self.n_features):
            span = obs.get(j)
            col = [row[j] for row in self.weights]
            for a in range(C):
                Ta = T[a]
                wa = col[a]
                for b in range(C):
                    d = wa - col[b]
                    if not d:
                        continue
                    if span is None:
                        Ta[b] = None
                    elif Ta[b] is not None:
                        Ta[b] += d * (span[0] if d >= 0 else span[1])
        return T

    @staticmethod
    def _certified(T, a):
        row = T[a]
        return all(b == a or (row[b] is not None and row[b] > 0)
                   for b in range(len(row)))

    def _swing(self, T, j):
        """Cheap impact estimate for reading feature j: the pairwise margin
        movement it can still cause, weighted toward unresolved pairs."""
        col = [row[j] for row in self.weights]
        total = 0
        for a in range(self.n_classes):
            for b in range(a + 1, self.n_classes):
                d = col[a] - col[b]
                if not d:
                    continue
                m = T[a][b]
                if m is None or m <= 0:
                    total += abs(d)          # pair still open: full impact
                else:
                    total += abs(d) / (1 + m)  # already certified: only a nudge
        return total

    def certify(self, obs):
        """Certificate dict, or None when no class beats every other class on
        every completion consistent with obs."""
        rec = self._observations(obs)
        T = self._table(rec)
        for a in range(self.n_classes):
            if self._certified(T, a):
                return {"winner": a,
                        "observations": tuple((j, lo, hi)
                                              for j, (lo, hi) in sorted(rec.items())),
                        "margins": tuple(tuple(row) for row in T)}
        return None

    def verify(self, cert):
        """True iff cert's recorded margins match a recomputation from its
        observations and its winner beats every other class on every
        completion consistent with them."""
        if not isinstance(cert, dict):
            return False
        try:
            winner = cert["winner"]
            observations = cert["observations"]
            margins = cert["margins"]
        except KeyError:
            return False
        if not isinstance(winner, int) or isinstance(winner, bool) \
                or not 0 <= winner < self.n_classes:
            return False
        rec = {}
        try:
            for j, lo, hi in observations:
                j, lo, hi = int(j), int(lo), int(hi)
                if not 0 <= j < self.n_features or lo > hi or j in rec:
                    return False
                rec[j] = (lo, hi)
            T = self._table(rec)
            if tuple(tuple(row) for row in margins) != tuple(tuple(row) for row in T):
                return False
        except (TypeError, ValueError):
            return False
        return self._certified(T, winner)

    def certify_box(self, lo, hi):
        """Certify over every integer input with lo[j] <= x_j <= hi[j]."""
        lo = tuple(int(v) for v in lo)
        hi = tuple(int(v) for v in hi)
        if len(lo) != self.n_features or len(hi) != self.n_features:
            raise ValueError("lo/hi must have one bound per feature")
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError("empty box")
        return self.certify({j: (lo[j], hi[j]) for j in range(self.n_features)})

    def acquire(self, read, order="fixed", retained=None, invalidated=()):
        """Read features one at a time until a class is certified.

        read(j) -> the exact integer value of feature j (one read; may be
        expensive). retained: observations already known (dict j -> value),
        not re-read. invalidated: feature indices whose retained value must be
        re-read. order="fixed": features in increasing index; order="greedy":
        each step reads the feature with the largest swing (impact on the
        tightest pairwise margin, a cheap heuristic computed from the current
        bounds). Returns (cert or None, n_reads). The cert is a normal
        MarginModel cert (verify() must accept it)."""
        if order not in ("fixed", "greedy"):
            raise ValueError("order must be 'fixed' or 'greedy'")
        obs = self._observations({} if retained is None else retained)
        for j in invalidated:
            j = int(j)
            if not 0 <= j < self.n_features:
                raise ValueError(f"feature {j} out of range")
            obs.pop(j, None)     # the retained value is no longer trusted
        pending = [j for j in range(self.n_features) if j not in obs]
        n_reads = 0
        while True:
            cert = self.certify(obs)
            if cert is not None:
                return cert, n_reads
            if not pending:
                return None, n_reads
            if order == "fixed":
                j = pending.pop(0)
            else:
                T = self._table(obs)
                j = max(pending, key=lambda k: (self._swing(T, k), -k))
                pending.remove(j)
            obs[j] = (int(read(j)),) * 2
            n_reads += 1
