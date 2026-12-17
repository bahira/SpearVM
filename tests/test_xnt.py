"""xeno .xnt (XNT1) interop: roundtrip, raw-only policy, corruption, and -
when the xeno repo is present - a cross-check with xeno's own reader."""
import os

import numpy as np
import pytest

from spur_math.xnt import load_xnt, save_xnt

XENO = os.environ.get("XENO_REPO", r"C:\Users\Yuri\Documents\XENO-2765")


def test_xnt_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {"w": rng.standard_normal((4, 5)).astype(np.float32),
              "b": np.arange(7, dtype=np.int64),
              "flag": np.array([True, False]),
              "empty": np.zeros((0, 3), np.float32)}
    p = tmp_path / "s.xnt"
    save_xnt(p, arrays, shard="model-00001")
    for mmap in (True, False):
        got, shard = load_xnt(p, mmap=mmap, verify=True)
        assert shard == "model-00001"
        for k, v in arrays.items():
            assert got[k].dtype == v.dtype and got[k].shape == v.shape
            np.testing.assert_array_equal(np.asarray(got[k]), v)
    assert isinstance(load_xnt(p)[0]["w"], np.memmap)

    # the layout is exactly magic | u32 hlen | JSON | body
    raw = p.read_bytes()
    assert raw[:4] == b"XNT1"
    import json
    import struct
    (hlen,) = struct.unpack("<I", raw[4:8])
    h = json.loads(raw[8:8 + hlen])
    assert h["shard"] == "model-00001"
    assert [e["name"] for e in h["entries"]] == list(arrays)
    assert h["entries"][0]["method"] == "raw"


def test_xnt_refuses_bad_magic_method_and_truncation(tmp_path):
    p = tmp_path / "a.xnt"
    save_xnt(p, {"w": np.ones((2, 3), np.float32)})
    raw = p.read_bytes()

    q = tmp_path / "bad.xnt"
    q.write_bytes(b"XNT2" + raw[4:])
    with pytest.raises(ValueError, match="invalid magic"):
        load_xnt(q)

    q2 = tmp_path / "trunc.xnt"
    q2.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="truncated"):
        load_xnt(q2)

    # an entry with xeno's compressed method is refused by name, not misread
    import json
    import struct
    (hlen,) = struct.unpack("<I", raw[4:8])
    h = json.loads(raw[8:8 + hlen])
    h["entries"][0]["method"] = "bf16"
    hdr = json.dumps(h).encode()
    q3 = tmp_path / "bf16.xnt"
    q3.write_bytes(b"XNT1" + struct.pack("<I", len(hdr)) + hdr + raw[8 + hlen:])
    with pytest.raises(ValueError, match="bf16"):
        load_xnt(q3)


def test_xnt_sha256_matches_xeno_digest(tmp_path):
    """xeno's tensor_digest = sha256 of the tensor bytes; our header must
    match it byte for byte."""
    import hashlib
    a = np.arange(24, dtype=np.float32).reshape(4, 6)
    p = tmp_path / "d.xnt"
    save_xnt(p, {"a": a})
    import json
    import struct
    raw = p.read_bytes()
    (hlen,) = struct.unpack("<I", raw[4:8])
    e = json.loads(raw[8:8 + hlen])["entries"][0]
    assert e["sha256"] == hashlib.sha256(a.tobytes()).hexdigest()
    assert e["raw_len"] == e["stored_len"] == e["data_len"] == a.nbytes


def test_xnt_bf16_entry_decoder_hook(tmp_path):
    """A bf16 entry is decoded through an injected decoder, or refused by name."""
    import json
    import struct
    bits = np.arange(8, dtype=np.uint16)
    e = {"name": "w", "dtype": "bfloat16", "shape": [8], "raw_len": 16,
         "sha256": "0", "method": "bf16", "n": 8, "payload_len": 2,
         "off_len": 2, "offset": 0, "stored_len": 4}
    hdr = json.dumps({"shard": "s", "entries": [e]}).encode()
    p = tmp_path / "b.xnt"
    p.write_bytes(b"XNT1" + struct.pack("<I", len(hdr)) + hdr + b"pp" + b"oo")
    calls = []

    def dec(payload, offsets, n):
        calls.append((payload, offsets, n))
        return bits
    arrays, _ = load_xnt(p, bf16_decoder=dec)
    assert calls == [(b"pp", b"oo", 8)]
    np.testing.assert_array_equal(arrays["w"], bits)
    with pytest.raises(ValueError, match="bf16"):
        load_xnt(p)                 # no decoder and no xeno_py on the path


def test_xnt_bf16_write_with_encoder(tmp_path):
    """uint16 arrays become bf16 entries when an encoder is given, and the
    matching decoder reads them back."""
    bits = (np.arange(64, dtype=np.uint16) * 97)
    p = tmp_path / "w.xnt"
    save_xnt(p, {"w": bits, "f": np.arange(3, dtype=np.float32)},
             bf16_encoder=lambda b: (b.tobytes(), b""))
    arrays, _ = load_xnt(p, bf16_decoder=lambda pl, off, n: np.frombuffer(pl, np.uint16)[:n])
    np.testing.assert_array_equal(arrays["w"], bits)
    np.testing.assert_array_equal(arrays["f"], np.arange(3, dtype=np.float32))
    import json
    import struct
    raw = p.read_bytes()
    (hlen,) = struct.unpack("<I", raw[4:8])
    methods = [e["method"] for e in json.loads(raw[8:8 + hlen])["entries"]]
    assert methods == ["bf16", "raw"]


@pytest.mark.skipif(not os.path.isdir(XENO), reason="xeno repo not present")
def test_xnt_bf16_roundtrip_with_xeno_codec(tmp_path):
    """Local only (CI has no xeno_py): the real v7 codec through our container."""
    import sys
    sys.path.insert(0, XENO)
    try:
        from xeno_py.xeno_py import v7
    except ImportError:
        pytest.skip("xeno_py native codec not available")
    finally:
        sys.path.remove(XENO)
    w = np.random.default_rng(0).integers(0, 65536, 512, dtype=np.uint32
                                         ).astype(np.uint16)
    payload, off = v7.compress_bf16(w)
    payload, off = bytes(payload), bytes(off)
    back = v7.decompress_bf16(np.frombuffer(payload, np.uint8),
                             np.frombuffer(off, np.uint8), w.size)
    np.testing.assert_array_equal(back, w)      # the reference codec roundtrips
    n = int(w.size)
    e = {"name": "w", "dtype": "bfloat16", "shape": [n], "raw_len": 2 * n,
         "sha256": "0", "method": "bf16", "n": n, "payload_len": len(payload),
         "off_len": len(off), "offset": 0,
         "stored_len": len(payload) + len(off)}
    import json
    import struct
    hdr = json.dumps({"shard": "s", "entries": [e]}).encode()
    p = tmp_path / "x.xnt"
    p.write_bytes(b"XNT1" + struct.pack("<I", len(hdr)) + hdr + payload + off)
    arrays, _ = load_xnt(p)          # the default xeno_py decoder
    np.testing.assert_array_equal(arrays["w"], w)
    # and the write side with the real encoder
    sys.path.insert(0, XENO)
    try:
        p2 = tmp_path / "w2.xnt"
        save_xnt(p2, {"w": w})
        arrays2, _ = load_xnt(p2)
    finally:
        sys.path.remove(XENO)
    np.testing.assert_array_equal(arrays2["w"], w)


@pytest.mark.skipif(not os.path.isdir(XENO), reason="xeno repo not present")
def test_xnt_read_by_xeno_reader(tmp_path):
    """Cross-check: xeno's own qwen4_xnt reader opens our shard."""
    pytest.importorskip("torch")
    import sys
    sys.path.insert(0, XENO)
    try:
        import qwen4_xnt as qx
        try:
            import xeno_py  # noqa: F401
            has_xp = True
        except ImportError:
            has_xp = False
    finally:
        sys.path.remove(XENO)
    rng = np.random.default_rng(1)
    arrays = {"w": rng.standard_normal((3, 4)).astype(np.float32),
              "b": np.arange(5, dtype=np.int64)}
    p = tmp_path / "x.xnt"
    save_xnt(p, arrays, shard="s0")
    fp, mm, mv, entries, body = qx._open_shard(p)
    try:
        assert [e["name"] for e in entries] == ["w", "b"]
        for e in entries:
            lo = body + e["offset"]
            view = mv[lo:lo + e["stored_len"]]
            got = np.frombuffer(view, dtype=np.float32 if e["dtype"] == "float32"
                                else np.int64).reshape(e["shape"])
            np.testing.assert_array_equal(got, arrays[e["name"]])
        # and xeno's streaming reader yields the same tensors (raw path);
        # it needs xeno_py's native module, so only when that is installed
        if not has_xp:
            pytest.skip("xeno_py not installed: streaming reader not exercised")
        names = [n for n, _ in qx.iter_xnt_tensors(p)]
        assert names == ["w", "b"]
    finally:
        qx._close_mmap(mv, mm, fp)
