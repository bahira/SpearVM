"""xeno `.xnt` shard container (XNT1): read/write interop with xeno's format.

Layout (docs/XNT_FORMAT.md in bahira/xeno, verified against qwen4_xnt.py):

    offset 0    magic b"XNT1"            (4 bytes)
    offset 4    header length           (u32, little-endian)
    offset 8    JSON header            {"shard": str, "entries": [...]}
    body        concatenated blobs     at each entry's ``offset``

Each entry carries ``name``, ``dtype`` (torch-style name), ``shape``,
``raw_len``, ``sha256`` of the tensor bytes, ``method``, ``offset`` and
``stored_len``. SpearVM writes and reads ``method == "raw"`` entries (the
XENO-compressed ``"bf16"`` entries need xeno_py's codec and are refused by
name). Unknown JSON keys are ignored on read, as the format's compatibility
policy requires; an unknown magic is refused by name.

    from spur_math.xnt import load_xnt, save_xnt
    save_xnt("lm.xnt", {"w": w, "b": b}, shard="model-00001")
    arrays, shard = load_xnt("lm.xnt")       # zero-copy np.memmap views
"""
import hashlib
import json
import os
import struct

import numpy as np

MAGIC = b"XNT1"

# numpy dtype -> the torch dtype name xeno stores in the header
_DTYPES = {"float32": "float32", "float16": "float16", "float64": "float64",
           "int8": "int8", "uint8": "uint8", "int16": "int16",
           "uint16": "uint16", "int32": "int32", "uint32": "uint32",
           "int64": "int64", "uint64": "uint64", "bool": "bool"}
_NP = {v: np.dtype(k) for k, v in _DTYPES.items()}


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save_xnt(path, arrays, shard=""):
    """Write ``arrays`` (name -> ndarray) as one XNT1 shard, all entries raw."""
    entries, body = [], bytearray()
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        dt = _DTYPES.get(a.dtype.name)
        if dt is None:
            raise ValueError(f"{name}: dtype {a.dtype} is not in the .xnt table")
        off, n = len(body), int(a.nbytes)
        body.extend(a.tobytes())
        entries.append({"name": name, "dtype": dt, "shape": list(a.shape),
                        "raw_len": n, "sha256": _digest(a), "method": "raw",
                        "data_len": n, "offset": off, "stored_len": n})
    header = json.dumps({"shard": shard, "entries": entries}).encode()
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(header)) + header)
        f.write(body)
    return path


def _parse(path):
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8 or head[:4] != MAGIC:
            got = head[:4] if len(head) >= 4 else head
            raise ValueError(f"{path}: invalid magic {got!r} (expected {MAGIC!r})")
        (hlen,) = struct.unpack("<I", head[4:])
        header = f.read(hlen)
    if len(header) != hlen:
        raise ValueError(f"{path}: truncated .xnt header")
    h = json.loads(header)
    base = 8 + hlen
    size = os.path.getsize(path)
    for e in h["entries"]:
        if base + e["offset"] + e["stored_len"] > size:
            raise ValueError(f"{path}: truncated .xnt body ({e['name']})")
    return h, base


def load_xnt(path, mmap=True, verify=False):
    """Read an XNT1 shard -> (arrays dict, shard name). With mmap the arrays
    are np.memmap views of the file; with verify each entry's sha256 is
    checked against the header."""
    h, base = _parse(path)
    arrays = {}
    for e in h["entries"]:
        if e["method"] != "raw":
            raise ValueError(
                f"{path}: entry {e['name']!r} uses .xnt method {e['method']!r}; "
                "SpearVM reads only 'raw' entries (bf16 needs xeno_py's codec)")
        dtype, shape = _NP[e["dtype"]], tuple(e["shape"])
        if int(np.prod(shape)) == 0:
            arrays[e["name"]] = np.empty(shape, dtype)
        elif mmap:
            arrays[e["name"]] = np.memmap(path, dtype=dtype, mode="r",
                                         offset=base + e["offset"], shape=shape)
        else:
            with open(path, "rb") as f:
                f.seek(base + e["offset"])
                arrays[e["name"]] = np.frombuffer(
                    f.read(e["stored_len"]), dtype=dtype).reshape(shape).copy()
        if verify and _digest(arrays[e["name"]]) != e["sha256"]:
            raise ValueError(f"{path}: sha256 mismatch on {e['name']!r}")
    return arrays, h.get("shard", "")
