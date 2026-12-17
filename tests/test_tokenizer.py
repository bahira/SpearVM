"""Byte-level BPE: exact byte roundtrip, determinism, save/load, compression,
and MiniGPT accepts BPE token ids."""
import numpy as np

from spur_math.tokenizer import ByteBPE


def test_bpe_roundtrip_and_compression():
    text = ("SpearVM is a small numerical runtime in C and Python. " * 30)
    tok = ByteBPE.train(text, vocab_size=300)
    assert tok.vocab_size == 300 and len(tok.merges) == 44
    ids = tok.encode(text)
    assert tok.decode(ids) == text.encode()
    assert len(ids) < len(text.encode()) * 0.7

    # arbitrary bytes, invalid UTF-8 included
    raw = bytes(range(256)) * 3 + b"\xff\xfe\x00\x80" * 10
    assert tok.decode(tok.encode(raw)) == raw


def test_bpe_deterministic_and_save_load(tmp_path):
    text = "abracadabra abracadabra abracadabra"
    a = ByteBPE.train(text, vocab_size=264)
    b = ByteBPE.train(text, vocab_size=264)
    assert a.merges == b.merges and a.encode(text) == b.encode(text)
    p = tmp_path / "bpe.json"
    a.save(p)
    c = ByteBPE.load(p)
    assert c.merges == a.merges and c.encode(text) == a.encode(text)
    assert c.decode(c.encode(text)).decode() == text


def test_bpe_heap_encode_equals_naive_scan():
    """The heap encode must apply exactly the same merges as the reference
    O(n^2) scan: lowest rank first, leftmost on ties."""
    def naive(tok, data):
        ids = list(data)
        while len(ids) > 1:
            best, at = None, -1
            for i in range(len(ids) - 1):
                r = tok.ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best, at = r, i
            if best is None:
                break
            ids[at:at + 2] = [256 + best]
        return ids

    text = (b"SpearVM is a small numerical runtime in C and Python. "
            b"the quick brown fox jumps over the lazy dog " * 6)
    tok = ByteBPE.train(text, vocab_size=320)
    rng = np.random.default_rng(0)
    samples = [text, text[:500], bytes(rng.integers(0, 256, 400, dtype=np.uint8)),
               b"aaaaaaaaaaaaaaaaaaaaaaaa", bytes(range(256))]
    for s in samples:
        assert tok.encode(s) == naive(tok, s), s[:20]
    # empty / single-byte / merge-free edge cases
    assert tok.encode(b"") == [] and tok.encode(b"\x00") == [0]
    assert ByteBPE().encode(b"abc") == [97, 98, 99]


def test_bpe_ids_train_minigpt():
    from spur_math.transformer import Adam, MiniGPT, train_step
    text = b"the quick brown fox jumps over the lazy dog " * 4
    tok = ByteBPE.train(text, vocab_size=280)
    ids = np.array(tok.encode(text), np.int64)
    ctx = 8
    X = np.stack([ids[i:i + ctx] for i in range(len(ids) - ctx - 1)])
    y = np.stack([ids[i + 1:i + 1 + ctx] for i in range(len(ids) - ctx - 1)])
    m = MiniGPT(vocab=tok.vocab_size, ctx=ctx, d=16, heads=2, hidden=24, seed=0)
    opt = Adam(m, lr=1e-2)
    l0 = train_step(m, opt, X[:32], y[:32])
    for _ in range(5):
        l1 = train_step(m, opt, X[:32], y[:32])
    assert np.isfinite(l1) and l1 < l0
