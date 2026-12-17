"""Byte-level BPE: exact byte roundtrip, determinism, save/load, compression,
GPT-2-style vocab loading, and MiniGPT accepts BPE token ids."""
import json

import numpy as np
import pytest

from spur_math.tokenizer import ByteBPE, bytes_to_unicode


def _write_hf(tmp_path, merge_pairs, specials=()):
    """Tiny GPT-2-style vocab.json + merges.txt for merge_pairs (id pairs in
    rank order). Returns (vocab path, merges path)."""
    esc = bytes_to_unicode()
    tokens = {b: esc[b] for b in range(256)}       # id -> escaped token
    vocab = {esc[b]: b for b in range(256)}
    lines = []
    for r, (a, b) in enumerate(merge_pairs):
        tokens[256 + r] = tokens[a] + tokens[b]
        vocab[tokens[256 + r]] = 256 + r
        lines.append(f"{tokens[a]} {tokens[b]}")
    for token, i in specials:
        vocab[token] = i
    vp, mp = tmp_path / "vocab.json", tmp_path / "merges.txt"
    vp.write_text(json.dumps(vocab))
    mp.write_text("\n".join(lines) + "\n")
    return vp, mp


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


def test_from_hf_matches_manual(tmp_path):
    pairs = [(97, 98), (256, 99), (98, 99), (104, 105)]   # ab, abc, bc, hi
    vp, mp = _write_hf(tmp_path, pairs)
    tok = ByteBPE.from_hf(vp, mp)
    manual = ByteBPE(pairs)
    assert tok.merges == manual.merges
    text = "abc hi cab abracadabra"
    assert tok.encode(text) == manual.encode(text)
    assert tok.decode(tok.encode(text)) == text.encode()
    raw = bytes(range(256))
    assert tok.decode(tok.encode(raw)) == raw
    # merges_txt omitted: the same merges are derived from the vocab by rank
    assert ByteBPE.from_hf(vp).merges == tok.merges


def test_from_hf_rejects_bad_merge_id(tmp_path):
    esc = bytes_to_unicode()
    vocab = {esc[b]: b for b in range(256)}
    vocab[esc[97] + esc[98]] = 256
    vocab[esc[97] + esc[98] + esc[99]] = 999          # rank 1 must be 257
    vp, mp = tmp_path / "vocab.json", tmp_path / "merges.txt"
    vp.write_text(json.dumps(vocab))
    mp.write_text(f"{esc[97]} {esc[98]}\n{esc[97] + esc[98]} {esc[99]}\n")
    with pytest.raises(ValueError, match="expected 257"):
        ByteBPE.from_hf(vp, mp)


def test_from_hf_ignores_special_tokens(tmp_path):
    # Documented policy: non-byte, non-merge ids are accepted and ignored.
    vp, _ = _write_hf(tmp_path, [(97, 98)],
                     specials=[("<|endoftext|>", 50256)])
    tok = ByteBPE.from_hf(vp)
    assert tok.merges == [(97, 98)] and tok.vocab_size == 257
    ids = tok.encode("<|endoftext|>")
    assert 50256 not in ids and max(ids) < 257
    assert tok.decode(ids) == b"<|endoftext|>"
