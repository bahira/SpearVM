"""mmap-able checkpoint container with a CRC32 (xeno .xeno container shape).

Layout, little-endian:

    [0..64)    header: magic "SPURCKPT", version, n_arrays, meta_len,
               payload_len, payload_crc32, header_crc32, 24 bytes pad
    [64..)     JSON metadata: array table (name, dtype, shape, offset, nbytes)
               plus a free-form `meta` dict (e.g. MiniGPT config + vocab)
    payload    raw little-endian arrays, each 64-byte aligned

`load(..., mmap=True)` returns zero-copy np.memmap views - a multi-hundred-MB
checkpoint does not need to be read into RAM - and `check=True` validates the
CRC32 before handing anything out. A bad header, a truncated file or a
corrupted payload byte raises ValueError.
"""
import json
import os
import struct
import zlib

import numpy as np

MAGIC = b"SPURCKPT"
_HEADER = struct.Struct("<8sIIQQII24x")
_HCRC_SPAN = 36          # bytes covered by header_crc32 (all fields before it)


def _pack_header(n_arrays, meta_len, payload_len, payload_crc, hcrc):
    return _HEADER.pack(MAGIC, 1, n_arrays, meta_len, payload_len,
                        payload_crc, hcrc)


def save(path, arrays, meta=None, align=64):
    """Write `arrays` (name -> ndarray) and `meta` (JSON-serialisable dict)
    to `path`."""
    entries, payload = [], bytearray()
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        pad = (-len(payload)) % align
        payload.extend(b"\0" * pad)
        off = len(payload)
        payload.extend(a.tobytes())
        entries.append({"name": name, "dtype": a.dtype.str,
                        "shape": list(a.shape), "offset": off,
                        "nbytes": a.nbytes})
    md = json.dumps({"arrays": entries, "meta": meta or {}},
                    separators=(",", ":")).encode()
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    hdr = _pack_header(len(entries), len(md), len(payload), crc, 0)
    hcrc = zlib.crc32(hdr[:_HCRC_SPAN]) & 0xFFFFFFFF
    hdr = _pack_header(len(entries), len(md), len(payload), crc, hcrc)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(md)
        f.write(payload)
    return path


def load(path, mmap=True, check=True):
    """Read a checkpoint -> (arrays dict, meta dict). With mmap the arrays
    are np.memmap views; with check the payload CRC32 is verified first."""
    with open(path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) != 64:
        raise ValueError("truncated checkpoint header")
    magic, ver, n, mlen, plen, crc, hcrc = _HEADER.unpack(hdr)
    if magic != MAGIC or ver != 1:
        raise ValueError("not a SpearVM checkpoint")
    if (zlib.crc32(hdr[:_HCRC_SPAN]) & 0xFFFFFFFF) != hcrc:
        raise ValueError("corrupt checkpoint header (CRC mismatch)")
    base = 64 + mlen
    size = os.path.getsize(path)
    if size < base + plen:
        raise ValueError("truncated checkpoint payload")
    with open(path, "rb") as f:
        f.seek(64)
        md = json.loads(f.read(mlen))
        if len(md["arrays"]) != n:
            raise ValueError("corrupt checkpoint metadata (array count)")
        payload = None
        if check or not mmap:
            f.seek(base)
            payload = f.read(plen)
    if check and (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
        raise ValueError("corrupt checkpoint payload (CRC mismatch)")
    arrays = {}
    for e in md["arrays"]:
        shape = tuple(e["shape"])
        dtype = np.dtype(e["dtype"])
        if int(np.prod(shape)) == 0:
            arrays[e["name"]] = np.empty(shape, dtype)
        elif mmap:
            arrays[e["name"]] = np.memmap(path, dtype=dtype, mode="r",
                                          offset=base + e["offset"],
                                          shape=shape)
        else:
            arrays[e["name"]] = np.frombuffer(
                payload, dtype=dtype, count=int(np.prod(shape)),
                offset=e["offset"]).reshape(shape).copy()
    return arrays, md["meta"]
