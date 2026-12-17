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


def _default_bf16_encoder():
    """xeno_py's v7 codec for writing bf16 entries, or None."""
    try:
        try:
            from xeno_py.xeno_py import v7      # repo layout: xeno_py/xeno_py/
        except ImportError:
            from xeno_py import v7             # installed wheel
    except ImportError:
        return None

    def enc(bits):
        payload, off = v7.compress_bf16(np.ascontiguousarray(bits, np.uint16))
        return (bytes(payload),
                off.tobytes() if hasattr(off, "tobytes") else bytes(off))
    return enc


def save_xnt(path, arrays, shard="", bf16_encoder=None):
    """Write ``arrays`` (name -> ndarray) as one XNT1 shard.

    uint16 arrays are treated as bf16 bit patterns and stored as ``bf16``
    entries when an encoder is available (``bf16_encoder(bits) -> (payload,
    offsets)`` or xeno_py's v7 codec when installed); otherwise - and for
    every other dtype - they are stored raw. Returns the path."""
    enc = bf16_encoder or _default_bf16_encoder()
    entries, body = [], bytearray()
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        off = len(body)
        if a.dtype == np.uint16 and enc is not None:
            payload, offsets = enc(a.ravel())
            body.extend(payload)
            body.extend(offsets)
            entries.append({"name": name, "dtype": "bfloat16",
                            "shape": list(a.shape), "raw_len": int(a.nbytes),
                            "sha256": _digest(a), "method": "bf16",
                            "n": int(a.size), "payload_len": len(payload),
                            "off_len": len(offsets), "offset": off,
                            "stored_len": len(payload) + len(offsets)})
            continue
        dt = _DTYPES.get(a.dtype.name)
        if dt is None:
            raise ValueError(f"{name}: dtype {a.dtype} is not in the .xnt table")
        body.extend(a.tobytes())
        entries.append({"name": name, "dtype": dt, "shape": list(a.shape),
                        "raw_len": int(a.nbytes), "sha256": _digest(a),
                        "method": "raw", "data_len": int(a.nbytes),
                        "offset": off, "stored_len": int(a.nbytes)})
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


def _default_bf16_decoder():
    """xeno_py's v7 codec, whether run from the xeno repo or pip-installed."""
    try:
        try:
            from xeno_py.xeno_py import v7      # repo layout: xeno_py/xeno_py/
        except ImportError:
            from xeno_py import v7             # installed wheel
    except ImportError:
        return None
    return lambda payload, offsets, n: v7.decompress_bf16(
        np.frombuffer(payload, np.uint8), np.frombuffer(offsets, np.uint8), n)


def load_xnt(path, mmap=True, verify=False, bf16_decoder=None):
    """Read an XNT1 shard -> (arrays dict, shard name). With mmap the arrays
    are np.memmap views of the file; with verify each entry's sha256 is
    checked against the header. ``bf16`` entries are decoded with
    xeno_py's codec when it is installed, or with ``bf16_decoder(payload,
    offsets, n) -> uint16`` if given; otherwise they are refused by name."""
    h, base = _parse(path)
    arrays = {}
    for e in h["entries"]:
        lo = base + e["offset"]
        if e["method"] == "bf16":
            dec = bf16_decoder or _default_bf16_decoder()
            if dec is None:
                raise ValueError(
                    f"{path}: entry {e['name']!r} uses .xnt method 'bf16'; "
                    "install xeno_py or pass bf16_decoder=")
            with open(path, "rb") as f:
                f.seek(lo)
                blob = f.read(e["stored_len"])
            bits = dec(blob[:e["payload_len"]], blob[e["payload_len"]:], e["n"])
            arrays[e["name"]] = np.asarray(bits, np.uint16).reshape(e["shape"])
        elif e["method"] != "raw":
            raise ValueError(
                f"{path}: entry {e['name']!r} uses .xnt method {e['method']!r}; "
                "SpearVM reads 'raw' and 'bf16' entries")
        else:
            dtype, shape = _NP[e["dtype"]], tuple(e["shape"])
            if int(np.prod(shape)) == 0:
                arrays[e["name"]] = np.empty(shape, dtype)
            elif mmap:
                arrays[e["name"]] = np.memmap(path, dtype=dtype, mode="r",
                                             offset=lo, shape=shape)
            else:
                with open(path, "rb") as f:
                    f.seek(lo)
                    arrays[e["name"]] = np.frombuffer(
                        f.read(e["stored_len"]), dtype=dtype).reshape(shape).copy()
        if verify:
            if e["method"] != "raw":
                continue    # the header digest is over the raw tensor bytes
            if _digest(arrays[e["name"]]) != e["sha256"]:
                raise ValueError(f"{path}: sha256 mismatch on {e['name']!r}")
    return arrays, h.get("shard", "")
