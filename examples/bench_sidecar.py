"""GGUF sidecar bench: pack/unpack a synthetic BF16-heavy GGUF, report the
size ratio, and assert the rebuild is bit-exact (sha256). Run on CI."""
import hashlib
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from spur_math.gguf_sidecar import pack, unpack

MAGIC = 0x46554747


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, alignment=32):
    """Minimal GGUF v3 writer: tensors = [(name, ggml_dims, type, payload)]."""
    head = struct.pack("<IIQQ", MAGIC, 3, len(tensors), 0)
    data, infos = bytearray(), bytearray()
    for name, dims, ttype, payload in tensors:
        data += b"\0" * ((-len(data)) % alignment)
        infos += _str(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", ttype, len(data))
        data += payload
    head += infos
    head += b"\0" * ((-len(head)) % alignment)
    with open(path, "wb") as f:
        f.write(head + data)


rng = np.random.default_rng(0)
# skewed bf16 weights (a real transformer's exponent histogram is skewed)
w = (rng.standard_normal((256, 256)) * np.exp(rng.normal(-2, 2, (256, 256)))
     ).astype(np.float32)
bf = (w.ravel().view(np.uint32) >> 16).astype(np.uint16)
f32 = rng.standard_normal(4096).astype(np.float32)

with tempfile.TemporaryDirectory() as d:
    src = str(Path(d) / "demo.gguf")
    write_gguf(src, [("w_bf16", (256, 256), 30, bf.tobytes()),
                     ("x_f32", (4096,), 0, f32.tobytes())])
    t = time.perf_counter()
    st = pack(src)
    t_pack = time.perf_counter() - t
    t = time.perf_counter()
    out = unpack(st["path"], str(Path(d) / "rebuilt.gguf"))
    t_unpack = time.perf_counter() - t
    ok = hashlib.sha256(Path(src).read_bytes()).hexdigest() == out["sha256"]

print(f"GGUF {st['gguf_size']} B -> sidecar {st['sidecar_size']} B "
      f"(ratio {st['ratio']:.3f}), bf16 tensors compressed: {st['bf16_compressed']}")
print(f"rebuild sha256 ok: {ok}  pack {t_pack * 1e3:.1f} ms  "
      f"unpack {t_unpack * 1e3:.1f} ms")
assert ok
