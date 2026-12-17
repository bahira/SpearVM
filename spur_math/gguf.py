"""Minimal mmap-friendly GGUF tensor-table reader (v2/v3, little-endian).

Layout: magic "GGUF", u32 version, u64 n_tensors, u64 n_kv, n_kv
key/type/value entries, n_tensors infos (name, n_dims, dims, ggml_type,
offset), padding to general.alignment (default 32), then tensor data at
data_start + offset. Only the header is read into RAM; F32/F16/BF16 tensors
come back as zero-copy np.memmap views. Dims are stored fastest-first (ggml
order) and are reversed to numpy shape.
"""
import math
import os
import struct

import numpy as np

MAGIC = 0x46554747      # b"GGUF" as a little-endian u32
DEFAULT_ALIGNMENT = 32

# ggml type id -> numpy dtype; only unquantized types decode to real arrays
_TYPES = {0: np.float32, 1: np.float16, 30: np.uint16}
_TYPE_NAMES = {2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
               9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
               14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
               18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
               22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
               27: "I64", 28: "F64", 29: "IQ1_M"}

# metadata value type -> struct format; 8 (string) and 9 (array) are special
_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read_string(f):
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8")


def _read_value(f, vtype):
    if vtype == 8:
        return _read_string(f)
    if vtype == 9:
        etype, n = struct.unpack("<IQ", f.read(12))
        if etype in _SCALAR:
            fmt = _SCALAR[etype]
            raw = f.read(n * struct.calcsize(fmt))
            return list(struct.unpack("<%d%s" % (n, fmt[1:]), raw))
        return [_read_value(f, etype) for _ in range(n)]
    fmt = _SCALAR.get(vtype)
    if fmt is None:
        raise ValueError("unknown GGUF metadata type %d" % vtype)
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]


def read_gguf_header(path):
    """Parse only the header -> (meta, infos, data_start) where infos is
    [(name, shape, ggml_type, offset)] and data_start is the aligned start
    of the tensor data."""
    with open(path, "rb") as f:
        magic, version = struct.unpack("<II", f.read(8))
        if magic != MAGIC:
            raise ValueError("not a GGUF file (bad magic)")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d" % version)
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        meta = {}
        for _ in range(n_kv):
            key = _read_string(f)
            meta[key] = _read_value(f, struct.unpack("<I", f.read(4))[0])
        infos = []
        for _ in range(n_tensors):
            name = _read_string(f)
            n_dims, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % n_dims, f.read(8 * n_dims))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            infos.append((name, tuple(reversed(dims)), ttype, offset))
        infos_end = f.tell()
    alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
    if alignment <= 0 or alignment & (alignment - 1):
        raise ValueError("invalid general.alignment %d" % alignment)
    return meta, infos, -(-infos_end // alignment) * alignment


def read_gguf(path):
    """Read a GGUF v2/v3 file -> (meta dict, tensors dict name -> np.ndarray).

    F32/F16 tensors are float32/float16 np.memmap views (zero-copy); BF16
    tensors are raw uint16 bit patterns and set meta["bf16"]. Quantized types
    raise ValueError.
    """
    meta, infos, data_start = read_gguf_header(path)
    size = os.path.getsize(path)
    tensors = {}
    for name, shape, ttype, offset in infos:
        if ttype not in _TYPES:
            raise ValueError("unsupported ggml type %s (%d) for tensor '%s'"
                             % (_TYPE_NAMES.get(ttype, "unknown"), ttype, name))
        if name in tensors:
            raise ValueError("duplicate tensor name '%s'" % name)
        dtype = _TYPES[ttype]
        if ttype == 30:
            meta["bf16"] = "BF16 tensors are raw uint16 bit patterns"
        n = math.prod(shape)
        start = data_start + offset
        if start + n * np.dtype(dtype).itemsize > size:
            raise ValueError("tensor '%s' is truncated" % name)
        if n:
            tensors[name] = np.memmap(path, dtype=dtype, mode="r",
                                     offset=start, shape=shape)
        else:
            tensors[name] = np.empty(shape, dtype)
    return meta, tensors
