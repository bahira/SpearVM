"""Lossless GGUF sidecar: the GGUF prefix verbatim + the tensor data region
stored as named payloads in a spur_math.checkpoint container (64-byte header,
CRC32, mmap-ready). BF16 tensor bytes go through the Top7-3Bit codec when it
wins; every other tensor (quantized types included) is stored raw, so the
sidecar never needs to decode a tensor. `unpack` rebuilds the exact original
file and verifies its sha256 - the same idea as xeno's XENOSC1 sidecar.

    from spur_math.gguf_sidecar import pack, unpack
    pack("model.gguf")                      # -> model.gguf.gsck
    unpack("model.gguf.gsck", "rebuilt.gguf")
"""
import hashlib
import os

import numpy as np

from .bf16_codec import compress as _compress_bf16
from .bf16_codec import decompress as _decompress_bf16
from .checkpoint import load as _load
from .checkpoint import save as _save
from .gguf import read_gguf_header

MAGIC = "SPURGS1"
_BF16 = 30


def _tensor_nbytes(shape, ttype):
    """Byte size when the ggml type is unquantized, else None (stored raw)."""
    itemsize = {0: 4, 1: 2, _BF16: 2}.get(ttype)
    return None if itemsize is None else int(np.prod(shape)) * itemsize


def pack(path, out=None):
    """Write the sidecar (default path + ".gsck"). Returns a stats dict."""
    _, infos, data_start = read_gguf_header(path)
    with open(path, "rb") as f:
        head = f.read(data_start)
        data = f.read()
    size = data_start + len(data)
    sha = hashlib.sha256(head + data).hexdigest()
    arrays = {"prefix": np.frombuffer(head, np.uint8).copy()}
    entries = []

    def add_raw(a, b):
        if b > a:
            k = f"s{len(entries)}"
            arrays[k] = np.frombuffer(data, np.uint8, b - a, a - data_start)
            entries.append({"offset": a, "length": b - a, "kind": "raw", "key": k})

    spans = sorted((off, shape, ttype) for _, shape, ttype, off in infos)
    compressed = 0
    for i, (off, shape, ttype) in enumerate(spans):
        a = data_start + off
        b = data_start + spans[i + 1][0] if i + 1 < len(spans) else size
        nb = _tensor_nbytes(shape, ttype)
        if nb is not None and a + nb <= b:
            if ttype == _BF16 and nb >= 2:
                bits = np.frombuffer(data, np.uint16, nb // 2, a - data_start)
                p = _compress_bf16(bits)
                if not p.get("raw"):
                    k = len(entries)
                    arrays[f"s{k}.codes"] = p["codes"]
                    arrays[f"s{k}.sign"] = p["sign_mant"]
                    arrays[f"s{k}.esc"] = p["escape"]
                    entries.append({"offset": a, "length": nb, "kind": "bf16",
                                    "n": int(bits.size), "lut": p["lut"],
                                    "codes": f"s{k}.codes", "sign": f"s{k}.sign",
                                    "esc": f"s{k}.esc"})
                    compressed += 1
                    a += nb
        add_raw(a, b)
    out = out or f"{path}.gsck"
    _save(out, arrays, meta={"magic": MAGIC, "gguf_size": size, "sha256": sha,
                            "prefix_len": data_start, "entries": entries})
    raw = sum(e["length"] for e in entries)
    stats = {"path": out, "gguf_size": size, "sidecar_size": os.path.getsize(out),
             "ratio": os.path.getsize(out) / size, "bf16_compressed": compressed,
             "data_bytes": raw}
    return stats


def unpack(sidecar, out):
    """Rebuild the original GGUF into `out`; raises ValueError if the result
    does not match the recorded size/sha256. Returns a stats dict."""
    arrays, meta = _load(sidecar, mmap=False, check=True)
    if meta.get("magic") != MAGIC:
        raise ValueError(f"{sidecar}: not a GGUF sidecar ({meta.get('magic')!r})")
    pieces = []
    for e in meta["entries"]:
        if e["kind"] == "raw":
            pieces.append(np.asarray(arrays[e["key"]], np.uint8).tobytes())
        else:
            p = {"lut": e["lut"], "codes": arrays[e["codes"]],
                 "sign_mant": arrays[e["sign"]], "escape": arrays[e["esc"]],
                 "shape": (e["n"],)}
            pieces.append(_decompress_bf16(p).astype(np.uint16).tobytes())
    blob = np.asarray(arrays["prefix"], np.uint8).tobytes() + b"".join(pieces)
    if len(blob) != meta["gguf_size"]:
        raise ValueError(f"{sidecar}: rebuilt {len(blob)} bytes, expected "
                         f"{meta['gguf_size']}")
    sha = hashlib.sha256(blob).hexdigest()
    if sha != meta["sha256"]:
        raise ValueError(f"{sidecar}: sha256 mismatch on rebuild")
    with open(out, "wb") as f:
        f.write(blob)
    return {"path": out, "size": len(blob), "sha256": sha}
