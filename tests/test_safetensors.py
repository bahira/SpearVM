import json

import numpy as np
import pytest

from spur_math.safetensors import load_safetensors, save_safetensors


def test_roundtrip_supported_dtypes(tmp_path):
    rng = np.random.default_rng(0)
    tensors = {
        "f32": rng.standard_normal((3, 4)).astype(np.float32),
        "f16": rng.standard_normal(5).astype(np.float16),
        "f64": rng.standard_normal(2),
        "i8": rng.integers(-128, 128, (2, 3), dtype=np.int8),
        "u8": rng.integers(0, 256, 7, dtype=np.uint8),
        "i32": rng.integers(-1000, 1000, 2, dtype=np.int32),
        "i64": rng.integers(-1000, 1000, 2, dtype=np.int64),
        "bool": rng.integers(0, 2, 4, dtype=bool),
        "empty": np.empty((0, 3), np.float32),
    }
    p = save_safetensors(tmp_path / "m.safetensors", tensors,
                         metadata={"format": "pt", "n": 1})
    for mmap in (True, False):
        got, meta = load_safetensors(p, mmap=mmap)
        assert meta == {"format": "pt", "n": "1"}
        assert set(got) == set(tensors)
        for k, a in tensors.items():
            assert got[k].dtype == a.dtype
            assert got[k].shape == a.shape
            np.testing.assert_array_equal(got[k], a)


def test_layout_matches_the_spec(tmp_path):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    p = save_safetensors(tmp_path / "l.safetensors", {"a": a}, metadata={"k": "v"})
    raw = p.read_bytes()
    hlen = int.from_bytes(raw[:8], "little")
    assert (8 + hlen) % 8 == 0            # data buffer 8-byte aligned
    h = json.loads(raw[8:8 + hlen])
    assert h["__metadata__"] == {"k": "v"}
    assert h["a"] == {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}
    assert len(raw) == 8 + hlen + 24      # header + body
    np.testing.assert_array_equal(
        np.frombuffer(raw[8 + hlen:], "<f4").reshape(2, 3), a)


def test_bf16_is_exposed_as_uint16_bits(tmp_path):
    bits = np.array([0x3F80, 0xC000, 0x0000], np.uint16)   # 1.0, -2.0, 0.0 bf16
    h = json.dumps({"w": {"dtype": "BF16", "shape": [3],
                          "data_offsets": [0, 6]}}).encode()
    h += b" " * (-len(h) % 8)
    p = tmp_path / "b.safetensors"
    p.write_bytes(len(h).to_bytes(8, "little") + h + bits.tobytes())
    got, _ = load_safetensors(p)
    assert got["w"].dtype == np.uint16
    np.testing.assert_array_equal(got["w"], bits)


@pytest.mark.parametrize("payload, msg", [
    (b"", "header length"),
    (b"\x10\x00\x00\x00\x00\x00\x00\x00short", "truncated safetensors header"),
    (b"\x02\x00\x00\x00\x00\x00\x00\x00[]", "not a JSON object"),
])
def test_truncated_or_wrong_headers_refused(tmp_path, payload, msg):
    p = tmp_path / "bad.safetensors"
    p.write_bytes(payload)
    with pytest.raises(ValueError, match=msg):
        load_safetensors(p)


def _craft(tmp_path, entry, body=b"\x00" * 8):
    h = json.dumps({"t": entry}).encode()
    h += b" " * (-len(h) % 8)
    p = tmp_path / "crafted.safetensors"
    p.write_bytes(len(h).to_bytes(8, "little") + h + body)
    return p


def test_shape_offset_mismatch_refused(tmp_path):
    p = _craft(tmp_path, {"dtype": "F32", "shape": [2], "data_offsets": [0, 4]})
    with pytest.raises(ValueError, match="do not match"):
        load_safetensors(p)


def test_out_of_bounds_refused(tmp_path):
    p = _craft(tmp_path, {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
               body=b"\x00" * 4)
    with pytest.raises(ValueError, match="truncated safetensors body"):
        load_safetensors(p)


def test_unknown_dtype_and_bad_entry_refused(tmp_path):
    p = _craft(tmp_path, {"dtype": "TF32", "shape": [2], "data_offsets": [0, 8]})
    with pytest.raises(ValueError, match="bad safetensors entry"):
        load_safetensors(p)
    p = _craft(tmp_path, {"dtype": "F32", "shape": [2]})
    with pytest.raises(ValueError, match="bad safetensors entry"):
        load_safetensors(p)


def test_unsupported_numpy_dtype_on_write(tmp_path):
    with pytest.raises(ValueError, match="not in the safetensors table"):
        save_safetensors(tmp_path / "c.safetensors",
                         {"z": np.zeros(2, np.complex64)})


def test_cross_check_with_the_official_library(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    rng = np.random.default_rng(1)
    tensors = {"a": rng.standard_normal((4, 5)).astype(np.float32),
               "b": rng.integers(0, 255, 6).astype(np.uint8)}
    p = save_safetensors(tmp_path / "x.safetensors", tensors)
    ref = st.load_file(str(p))                 # the official reader parses ours
    for k, a in tensors.items():
        np.testing.assert_array_equal(ref[k], a)
    q = str(tmp_path / "ref.safetensors")
    st.save_file(tensors, q)                   # we parse the official writer
    got, _ = load_safetensors(q, mmap=False)
    for k, a in tensors.items():
        np.testing.assert_array_equal(got[k], a)
