"""Hugging Face safetensors container: read/write interop with the format.

Layout: u64 little-endian header length N, N bytes of JSON header (padded with
spaces so the data buffer starts 8-byte aligned), then the concatenated tensor
buffers. Each header entry is ``{"dtype", "shape", "data_offsets": [begin,
end]}`` with offsets relative to the start of the data buffer; the optional
``"__metadata__"`` key holds string -> string pairs.

BF16 and the FP8 types have no numpy dtype: their raw bytes are exposed as
uint16/uint8 bit patterns, and uint16 arrays are written as ``U16``.

    from spur_math.safetensors import load_safetensors, save_safetensors
    save_safetensors("m.safetensors", {"w": w}, metadata={"format": "pt"})
    tensors, meta = load_safetensors("m.safetensors")  # zero-copy memmap views
"""
import json
import os

import numpy as np

# safetensors dtype -> numpy dtype
_TO_NP = {"BOOL": "bool", "U8": "uint8", "I8": "int8", "I16": "int16",
          "U16": "uint16", "I32": "int32", "U32": "uint32", "I64": "int64",
          "U64": "uint64", "F16": "float16", "BF16": "uint16",
          "F32": "float32", "F64": "float64", "F8_E4M3": "uint8",
          "F8_E5M2": "uint8"}
# numpy dtype -> safetensors dtype to write (BF16/FP8 are read-only views)
_FROM_NP = {v: k for k, v in _TO_NP.items()
            if k not in ("BF16", "F8_E4M3", "F8_E5M2")}


def save_safetensors(path, tensors, metadata=None):
    """Write ``tensors`` (name -> ndarray) as one safetensors file. Returns
    the path."""
    header, body = {}, bytearray()
    for name, a in tensors.items():
        a = np.ascontiguousarray(a)
        dt = _FROM_NP.get(a.dtype.name)
        if dt is None:
            raise ValueError(
                f"{name}: dtype {a.dtype} is not in the safetensors table")
        begin = len(body)
        body.extend(a.tobytes())
        header[name] = {"dtype": dt, "shape": list(a.shape),
                        "data_offsets": [begin, len(body)]}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)    # the data buffer starts 8-byte aligned
    with open(path, "wb") as f:
        f.write(len(raw).to_bytes(8, "little"))
        f.write(raw)
        f.write(body)
    return path


def load_safetensors(path, mmap=True):
    """Read a safetensors file -> (tensors dict, metadata dict). With mmap the
    tensors are np.memmap views of the file; every entry's shape, dtype and
    data_offsets are validated against the file size (a corrupt or truncated
    file is refused by name)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) < 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hlen = int.from_bytes(head, "little")
        raw = f.read(hlen)
    if len(raw) != hlen:
        raise ValueError(f"{path}: truncated safetensors header")
    try:
        h = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid safetensors header JSON "
                         f"({exc})") from exc
    if not isinstance(h, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    base = 8 + hlen
    out = {}
    for name, e in h.items():
        if name == "__metadata__":
            continue
        try:
            dt = np.dtype(_TO_NP[e["dtype"]])
            shape = tuple(int(s) for s in e["shape"])
            begin, end = (int(x) for x in e["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: bad safetensors entry {name!r} "
                             f"({exc})") from exc
        nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if begin < 0 or end != begin + nbytes:
            raise ValueError(
                f"{path}: {name!r}: data_offsets {begin}..{end} do not match "
                f"shape {shape} x {dt}")
        if base + end > size:
            raise ValueError(f"{path}: truncated safetensors body ({name!r})")
        if mmap and nbytes:
            out[name] = np.memmap(path, dtype=dt, mode="r", offset=base + begin,
                                  shape=shape)
        else:
            with open(path, "rb") as f:
                f.seek(base + begin)
                out[name] = np.frombuffer(f.read(nbytes), dtype=dt).reshape(
                    shape).copy()
    return out, h.get("__metadata__", {})
