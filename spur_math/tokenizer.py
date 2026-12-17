"""Byte-level BPE tokenizer (no dependency).

Starts from the 256 raw byte tokens and greedily merges the most frequent
adjacent pair until `vocab_size` tokens exist. decode() is exact on arbitrary
bytes (any byte sequence, valid UTF-8 or not); encode() applies the learned
merges in rank order, the standard BPE greedy pass, with a lazy heap over
adjacent pairs (O(n log n) typical, exact same output as the naive scan).

    tok = ByteBPE.train(open("README.md", "rb").read(), vocab_size=512)
    ids = tok.encode("SpearVM runs on AVX2")
    assert tok.decode(ids).decode() == "SpearVM runs on AVX2"
"""
import heapq
import json


def bytes_to_unicode():
    """GPT-2's byte -> str map: printable latin-1 bytes map to themselves,
    every other byte b to chr(256 + n) with n its index among them. It is a
    bijection, so a GPT-2 vocab token string is just unicode-escaped bytes."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _read_text(source):
    """Path or open text file -> str."""
    if hasattr(source, "read"):
        return source.read()
    with open(source, "r", encoding="utf-8") as f:
        return f.read()


def _parse_merges(text):
    """merges.txt -> [(token a, token b)] in rank order, header dropped."""
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    # "#version: ..." is the usual header; a merge line always has two fields
    # ("# a" is a valid merge of the '#' byte token, so do not drop all '#').
    if lines and (lines[0].startswith("#version") or len(lines[0].split()) != 2):
        lines = lines[1:]
    pairs = []
    for n, ln in enumerate(lines):
        parts = ln.split()
        if len(parts) != 2:
            raise ValueError(f"merges.txt line {n + 1}: expected 'a b', got {ln!r}")
        pairs.append((parts[0], parts[1]))
    return pairs


def _token_bytes(token, inv):
    """GPT-2 token string -> the byte string it stands for."""
    try:
        return bytes(inv[c] for c in token)
    except KeyError:
        raise ValueError(f"token {token!r} is not GPT-2 byte-encoded text") from None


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
        """str or bytes -> list[int]. Same merges as the naive scan: always
        the lowest-rank adjacent pair, leftmost on ties."""
        ids = list(text.encode() if isinstance(text, str) else text)
        if len(ids) < 2 or not self.ranks:
            return ids
        n = len(ids)
        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        nxt[-1] = -1

        def rank(i):
            j = nxt[i]
            return self.ranks.get((ids[i], ids[j])) if j >= 0 else None

        heap = []
        for i in range(n - 1):
            r = self.ranks.get((ids[i], ids[i + 1]))
            if r is not None:
                heap.append((r, i))
        heapq.heapify(heap)
        alive = [True] * n
        while heap:
            r, i = heapq.heappop(heap)
            j = nxt[i]
            if not alive[i] or j < 0 or not alive[j] or rank(i) != r:
                continue          # stale entry: the pair changed since
            ids[i] = 256 + r
            alive[j] = False
            nxt[i] = nxt[j]
            if nxt[j] >= 0:
                prev[nxt[j]] = i
            for c in (i, prev[i]):
                if c >= 0:
                    rr = rank(c)
                    if rr is not None:
                        heapq.heappush(heap, (rr, c))
        out, i = [], 0
        while i >= 0:
            out.append(ids[i])
            i = nxt[i]
        return out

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

    @classmethod
    def from_hf(cls, vocab_json, merges_txt=None):
        """Build from a GPT-2-style vocab.json (+ merges.txt).

        The token strings are unicode-escaped bytes (GPT-2's bytes_to_unicode),
        so each one maps back to a byte string. The id scheme must match ours
        (byte tokens 0..255, then one id per merge in rank order) - otherwise
        ValueError names the offending token. vocab_json / merges_txt are
        paths or open text files.

        Without merges.txt the merge pairs are rebuilt from the vocab by rank
        (id - 256 order); a token there that the earlier merges do not split
        into exactly two pieces makes it raise.

        Tokens that are neither bytes nor merges (special tokens such as
        "<|endoftext|>" at 50256) are accepted and ignored: ByteBPE has no
        special-token concept, encode() always produces bytes.
        """
        vocab = json.loads(_read_text(vocab_json))
        esc = bytes_to_unicode()
        inv = {c: b for b, c in esc.items()}
        for b in range(256):
            if vocab.get(esc[b]) != b:
                raise ValueError(
                    f"vocab.json maps byte token {esc[b]!r} to id "
                    f"{vocab.get(esc[b])!r}, expected {b}")

        if merges_txt is not None:
            pairs = _parse_merges(_read_text(merges_txt))
            for r, (a, b) in enumerate(pairs):
                for t in (a, b):
                    if t not in vocab:
                        raise ValueError(
                            f"merge {r} uses token {t!r}, missing from vocab.json")
                merged = a + b
                if merged not in vocab:
                    raise ValueError(
                        f"merge {r} ({a!r} + {b!r}) produces {merged!r}, "
                        f"missing from vocab.json")
                if vocab[merged] != 256 + r:
                    raise ValueError(
                        f"merge {r} produces token {merged!r} with id "
                        f"{vocab[merged]}, expected {256 + r}")
            return cls((vocab[a], vocab[b]) for a, b in pairs)

        by_id = {i: t for t, i in vocab.items()}
        merges = []
        # Grow one probe in place: rebuilding a ByteBPE per rank would be O(M^2).
        probe = cls()
        while 256 + len(merges) in by_id:
            token = by_id[256 + len(merges)]
            ids = probe.encode(_token_bytes(token, inv))
            if len(ids) != 2:
                raise ValueError(
                    f"cannot derive the merge for token {token!r} "
                    f"(id {256 + len(merges)}): earlier merges split it into "
                    f"{len(ids)} tokens, pass merges.txt")
            pair = tuple(ids)
            merges.append(pair)
            probe.merges.append(pair)
            probe.ranks[pair] = len(merges) - 1
        return cls(merges)
