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
    p = _write_gguf(tmp_path / "q.gguf", [], [("q4", (32,), 2, b"\0" * 18)])
    with pytest.raises(ValueError, match=r"Q4_0 \(2\)"):
        read_gguf(p)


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
