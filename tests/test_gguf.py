"""GGUF reader: hand-written v3 file roundtrip, memmap views, error paths."""
import struct

import numpy as np
import pytest

from spur_math.gguf import read_gguf

_MAGIC = 0x46554747
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(vtype, v):
    if vtype == 8:
        return _str(v)
    if vtype == 9:
        etype, elems = v
        return (struct.pack("<IQ", etype, len(elems))
                + b"".join(_value(etype, e) for e in elems))
    return struct.pack(_SCALAR[vtype], v)


def _write_gguf(path, meta, tensors, alignment=32):
    """Write a minimal GGUF v3 file.

    meta: [(key, value_type, value)]
    tensors: [(name, ggml_dims, ggml_type, payload bytes)]
    """
    head = struct.pack("<IIQQ", _MAGIC, 3, len(tensors), len(meta))
    head += b"".join(_str(k) + struct.pack("<I", t) + _value(t, v)
                     for k, t, v in meta)
    data, infos = bytearray(), bytearray()
    for name, dims, ttype, payload in tensors:
        data += b"\0" * ((-len(data)) % alignment)
        infos += _str(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ttype, len(data))
        data += payload
    head += infos
    head += b"\0" * ((-len(head)) % alignment)
    path.write_bytes(bytes(head) + bytes(data))
    return path


def test_roundtrip_metadata_and_tensors(tmp_path):
    w32 = np.arange(6, dtype=np.float32).reshape(2, 3)
    w16 = np.array([[1.5, -2.0], [0.25, 3.0]], dtype=np.float16)
    meta = [("general.name", 8, "tiny"), ("n_layer", 4, 2),
            ("shape", 9, (4, [2, 3])), ("tokens", 9, (8, ["a", "bc"]))]
    p = _write_gguf(
        tmp_path / "tiny.gguf", meta,
        [("w32", (3, 2), 0, w32.tobytes()),   # ggml dims are fastest-first
         ("w16", (2, 2), 1, w16.tobytes())])
    meta_out, tensors = read_gguf(p)
    assert meta_out["general.name"] == "tiny"
    assert meta_out["n_layer"] == 2
    assert meta_out["shape"] == [2, 3]
    assert meta_out["tokens"] == ["a", "bc"]
    assert set(tensors) == {"w32", "w16"}
    for name, ref, dt in (("w32", w32, np.float32), ("w16", w16, np.float16)):
        t = tensors[name]
        assert isinstance(t, np.memmap) and t.dtype == dt
        assert t.shape == ref.shape
        np.testing.assert_array_equal(t, ref)


def test_bad_magic_and_version(tmp_path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"NOPE" + struct.pack("<IQQ", 3, 0, 0))
    with pytest.raises(ValueError, match="magic"):
        read_gguf(p)
    p.write_bytes(struct.pack("<IIQQ", _MAGIC, 1, 0, 0))
    with pytest.raises(ValueError, match="version"):
        read_gguf(p)


def test_quantized_type_raises_by_name(tmp_path):
    p = _write_gguf(tmp_path / "q.gguf", [], [("q51", (32,), 7, b"\0" * 24)])
    with pytest.raises(ValueError, match=r"Q5_1 \(7\)"):
        read_gguf(p)


def _half_bytes(*xs):
    return np.array(xs, np.float16).tobytes()


def test_q8_0_and_q4_0_decode(tmp_path):
    qs = np.array([-128, -3, 0, 7, 127] + [1] * 27, np.int8)
    p = _write_gguf(tmp_path / "q8.gguf", [],
                    [("w", (32,), 8, _half_bytes(1.0) + qs.tobytes())])
    _, t = read_gguf(p)
    # d = 1: the values are exactly the int8 payload
    np.testing.assert_array_equal(t["w"], qs.astype(np.float32))

    d = np.float16(0.5)
    qs4 = np.arange(16, dtype=np.uint8) * 0x11
    p = _write_gguf(tmp_path / "q4.gguf", [],
                    [("w", (32,), 2, np.float16(d).tobytes() + qs4.tobytes())])
    _, t = read_gguf(p)
    want = np.empty(32, np.float32)
    for j in range(16):                  # independent per-element formula
        want[j] = (int(qs4[j]) & 0xF) - 8
        want[j + 16] = (int(qs4[j]) >> 4) - 8
    np.testing.assert_allclose(t["w"], want * np.float32(d), rtol=1e-7)

    p = _write_gguf(tmp_path / "bad.gguf", [], [("w", (100,), 2, b"\0" * 72)])
    with pytest.raises(ValueError, match="whole number of 32-element blocks"):
        read_gguf(p)


def test_q5_0_decode(tmp_path):
    d = np.float16(0.25)
    qh = np.array([0b1010_0101, 0, 0, 0], np.uint8)
    qs = np.arange(16, dtype=np.uint8) * 0x13
    blk = np.float16(d).tobytes() + qh.tobytes() + qs.tobytes()
    p = _write_gguf(tmp_path / "q5.gguf", [], [("w", (32,), 6, blk)])
    _, t = read_gguf(p)
    qhv = int.from_bytes(qh.tobytes(), "little")
    want = np.empty(32, np.float32)
    for j in range(16):
        xh0 = ((qhv >> j) << 4) & 0x10
        xh1 = (qhv >> (j + 12)) & 0x10
        want[j] = ((int(qs[j]) & 0xF) | xh0) - 16
        want[j + 16] = ((int(qs[j]) >> 4) | xh1) - 16
    np.testing.assert_allclose(t["w"], want * np.float32(d), rtol=1e-7)


def _ref_q4_K(blk):
    d = np.frombuffer(blk[0:2].tobytes(), np.float16)[0].astype(np.float32)
    dmin = np.frombuffer(blk[2:4].tobytes(), np.float16)[0].astype(np.float32)
    sc, qs = blk[4:16].astype(np.int32), blk[16:144].astype(np.int32)
    y = np.empty(256, np.float32)
    for it in range(4):
        for up in range(2):
            j = 2 * it + up
            if j < 4:
                s, m = sc[j] & 63, sc[j + 4] & 63
            else:
                s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)
                m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
            for l in range(32):
                q = qs[it * 32 + l]
                v = (q >> 4) if up else (q & 0xF)
                y[it * 64 + up * 32 + l] = d * s * v - dmin * m
    return y


def _ref_q6_K(blk):
    ql, qh = blk[0:128].astype(np.int32), blk[128:192].astype(np.int32)
    sc = blk[192:208].view(np.int8).astype(np.int32)
    d = np.frombuffer(blk[208:210].tobytes(), np.float16)[0].astype(np.float32)
    y = np.empty(256, np.float32)
    for n in range(2):
        for l in range(32):
            is_ = l // 16
            q1 = (ql[n * 64 + l] & 0xF) | (((qh[n * 32 + l] >> 0) & 3) << 4)
            q2 = (ql[n * 64 + l + 32] & 0xF) | (((qh[n * 32 + l] >> 2) & 3) << 4)
            q3 = (ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)
            q4 = (ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)
            y[n * 128 + l] = d * sc[is_] * (q1 - 32)
            y[n * 128 + l + 32] = d * sc[is_ + 2] * (q2 - 32)
            y[n * 128 + l + 64] = d * sc[is_ + 4] * (q3 - 32)
            y[n * 128 + l + 96] = d * sc[is_ + 6] * (q4 - 32)
    return y


def test_q4_K_q6_K_against_elementwise_reference(tmp_path):
    rng = np.random.default_rng(0)
    q4k = rng.integers(0, 256, 144, dtype=np.uint8)
    q6k = rng.integers(0, 256, 210, dtype=np.uint8)
    q4k[0:4] = np.frombuffer(_half_bytes(0.5, 0.25), np.uint8)
    q6k[208:210] = np.frombuffer(_half_bytes(0.5), np.uint8)
    p = _write_gguf(tmp_path / "qk.gguf", [],
                    [("a", (256,), 12, q4k.tobytes()),
                     ("b", (256,), 14, q6k.tobytes())])
    _, t = read_gguf(p)
    np.testing.assert_allclose(t["a"], _ref_q4_K(q4k), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(t["b"], _ref_q6_K(q6k), rtol=1e-6, atol=1e-6)


def test_bf16_raw_uint16_and_alignment(tmp_path):
    bits = np.array([0x3F80, 0x4000], dtype=np.uint16)   # 1.0, 2.0
    p = _write_gguf(tmp_path / "bf16.gguf",
                    [("general.alignment", 4, 16)],
                    [("bf16_weights", (2,), 30, bits.tobytes())],
                    alignment=16)
    meta, tensors = read_gguf(p)
    assert "bf16" in meta
    assert tensors["bf16_weights"].dtype == np.uint16
    np.testing.assert_array_equal(tensors["bf16_weights"], bits)


def test_truncated_tensor_raises(tmp_path):
    p = _write_gguf(tmp_path / "t.gguf", [], [("w", (4,), 0, b"\0" * 16)])
    p.write_bytes(p.read_bytes()[:-4])
    with pytest.raises(ValueError, match="truncated"):
        read_gguf(p)


def _ref_q2_K(blk):
    d = np.frombuffer(blk[80:82].tobytes(), np.float16)[0].astype(np.float32)
    dmin = np.frombuffer(blk[82:84].tobytes(), np.float16)[0].astype(np.float32)
    sc, q = blk[0:16].astype(np.int32), blk[16:80].astype(np.int32)
    y = np.empty(256, np.float32)
    k = 0
    for n in range(2):
        for j in range(4):
            for hf in range(2):
                s = sc[k]
                k += 1
                dl, ml = d * (s & 0xF), dmin * (s >> 4)
                for l in range(16):
                    y[n * 128 + (2 * j + hf) * 16 + l] = (
                        dl * ((q[n * 32 + hf * 16 + l] >> (2 * j)) & 3) - ml)
    return y


def _ref_q3_K(blk):
    d = np.frombuffer(blk[108:110].tobytes(), np.float16)[0].astype(np.float32)
    hm, q = blk[0:32], blk[32:96].astype(np.int32)
    aux = np.frombuffer(blk[96:108].tobytes(), np.uint32).copy()
    tmp, km1, km2 = aux[2], np.uint32(0x03030303), np.uint32(0x0f0f0f0f)
    a2 = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4)
    a3 = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    a0 = (aux[0] & km2) | (((tmp >> 0) & km1) << 4)
    a1 = (aux[1] & km2) | (((tmp >> 2) & km1) << 4)
    scales = np.frombuffer(np.array([a0, a1, a2, a3], np.uint32).tobytes(), np.int8)
    y = np.empty(256, np.float32)
    k, m = 0, 1
    for n in range(2):
        for j in range(4):
            for hf in range(2):
                dl = d * (int(scales[k]) - 32)
                k += 1
                for l in range(16):
                    low = (q[n * 32 + hf * 16 + l] >> (2 * j)) & 3
                    y[n * 128 + (2 * j + hf) * 16 + l] = dl * (
                        low - (0 if hm[hf * 16 + l] & m else 4))
            m <<= 1
    return y


def _ref_q5_K(blk):
    d = np.frombuffer(blk[0:2].tobytes(), np.float16)[0].astype(np.float32)
    dmin = np.frombuffer(blk[2:4].tobytes(), np.float16)[0].astype(np.float32)
    sc, qh, ql = blk[4:16].astype(np.int32), blk[16:48], blk[48:176]
    y = np.empty(256, np.float32)
    u1, u2 = 1, 2
    for it in range(4):
        for hf, uu in ((0, u1), (1, u2)):
            j = 2 * it + hf
            if j < 4:
                s, mm = sc[j] & 63, sc[j + 4] & 63
            else:
                s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4)
                mm = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)
            d1, m1 = d * s, dmin * mm
            for l in range(32):
                q = int(ql[it * 32 + l])
                v = (q >> 4) if hf else (q & 0xF)
                v += 16 if (qh[l] & uu) else 0
                y[it * 64 + hf * 32 + l] = d1 * v - m1
        u1 <<= 2
        u2 <<= 2
    return y


def test_q2_K_q3_K_q5_K_against_references(tmp_path):
    rng = np.random.default_rng(1)
    q2k = rng.integers(0, 256, 84, dtype=np.uint8)
    q2k[80:84] = np.frombuffer(_half_bytes(0.5, 0.25), np.uint8)
    q3k = rng.integers(0, 256, 110, dtype=np.uint8)
    q3k[108:110] = np.frombuffer(_half_bytes(0.5), np.uint8)
    q5k = rng.integers(0, 256, 176, dtype=np.uint8)
    q5k[0:4] = np.frombuffer(_half_bytes(0.5, 0.25), np.uint8)
    p = _write_gguf(tmp_path / "kk.gguf", [],
                    [("a", (256,), 10, q2k.tobytes()),
                     ("b", (256,), 11, q3k.tobytes()),
                     ("c", (256,), 13, q5k.tobytes())])
    _, t = read_gguf(p)
    np.testing.assert_allclose(t["a"], _ref_q2_K(q2k), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(t["b"], _ref_q3_K(q3k), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(t["c"], _ref_q5_K(q5k), rtol=1e-6, atol=1e-6)


def _ref_nibble_lut(blk, lut, scale, start=2):
    d = np.float32(scale)
    qs = blk[start:]
    y = np.empty(32, np.float32)
    for j in range(16):
        y[j] = d * lut[int(qs[j]) & 0xF]
        y[j + 16] = d * lut[int(qs[j]) >> 4]
    return y


def test_iq4_nl_and_mxfp4_decode(tmp_path):
    iq4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53,
                    69, 89, 113], np.float32)      # ggml-common.h
    mx4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                   np.float32)                    # e2m1 doubled
    rng = np.random.default_rng(2)
    iqb = rng.integers(0, 256, 18, dtype=np.uint8)
    iqb[0:2] = np.frombuffer(_half_bytes(0.25), np.uint8)
    mxb = rng.integers(0, 256, 17, dtype=np.uint8)
    mxb[0] = 127                                  # E8M0: 2^-1
    p = _write_gguf(tmp_path / "l.gguf", [],
                    [("iq", (32,), 20, iqb.tobytes()),
                     ("mx", (32,), 39, mxb.tobytes())])
    _, t = read_gguf(p)
    np.testing.assert_allclose(t["iq"], _ref_nibble_lut(iqb, iq4, 0.25), rtol=1e-7)
    np.testing.assert_allclose(t["mx"], _ref_nibble_lut(mxb, mx4, 0.5, start=1),
                               rtol=1e-7)
