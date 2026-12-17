"""Byte-level BPE tokenizer (no dependency, ~80 lines).

Starts from the 256 raw byte tokens and greedily merges the most frequent
adjacent pair until `vocab_size` tokens exist. decode() is exact on arbitrary
bytes (any byte sequence, valid UTF-8 or not); encode() applies the learned
merges in rank order, the standard BPE greedy pass.

    tok = ByteBPE.train(open("README.md", "rb").read(), vocab_size=512)
    ids = tok.encode("SpearVM runs on AVX2")
    assert tok.decode(ids).decode() == "SpearVM runs on AVX2"
"""
import json


class ByteBPE:
    def __init__(self, merges=()):
        self.merges = [(int(a), int(b)) for a, b in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}

    @property
    def vocab_size(self):
        return 256 + len(self.merges)

    @classmethod
    def train(cls, data, vocab_size=512):
        """Greedy BPE on bytes (str is encoded as UTF-8). Deterministic: a tie
        picks the lexicographically smallest pair."""
        ids = list(data.encode() if isinstance(data, str) else data)
        merges = []
        while 256 + len(merges) < vocab_size and len(ids) > 1:
            counts = {}
            for a, b in zip(ids, ids[1:]):
                counts[(a, b)] = counts.get((a, b), 0) + 1
            pair = max(counts, key=lambda p: (counts[p], -p[0], -p[1]))
            new = 256 + len(merges)
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
            merges.append(pair)
        return cls(merges)

    def encode(self, text):
        """str or bytes -> list[int]."""
        # shortcut: O(n^2) worst case, heap-based pair queue when throughput matters
        ids = list(text.encode() if isinstance(text, str) else text)
        while len(ids) > 1:
            best, at = None, -1
            for i in range(len(ids) - 1):
                r = self.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            ids[at:at + 2] = [256 + best]
        return ids

    def decode(self, ids):
        """list[int] -> bytes."""
        out = bytearray()
        for i in ids:
            self._emit(int(i), out)
        return bytes(out)

    def _emit(self, i, out):
        if i < 256:
            out.append(i)
        else:
            a, b = self.merges[i - 256]
            self._emit(a, out)
            self._emit(b, out)

    def save(self, path):
        with open(path, "w") as f:
            json.dump({"merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
