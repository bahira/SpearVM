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

# quantized block layouts: type id -> (elements per block, bytes per block),
# ported from llama.cpp ggml-quants.c dequantize_row_* (QK_K = 256)
_BLOCKS = {2: (32, 18),        # Q4_0:  half d; u8 qs[16]
           6: (32, 22),        # Q5_0:  half d; u8 qh[4], u8 qs[16]
           8: (32, 34),       # Q8_0:  half d; i8 qs[32]
           10: (256, 84),     # Q2_K:  u8 scales[16], u8 qs[64], half d, half dmin
           11: (256, 110),    # Q3_K:  u8 hmask[32], u8 qs[64], u8 scales[12], half d
           12: (256, 144),    # Q4_K:  half d, half dmin, u8 scales[12], u8 qs[128]
           13: (256, 176),    # Q5_K:  half d, half dmin, u8 scales[12], u8 qh[32], u8 qs[128]
           14: (256, 210),    # Q6_K:  u8 ql[128], u8 qh[64], i8 scales[16], half d
           20: (32, 18),       # IQ4_NL: half d; u8 qs[16], 4-bit LUT values
           39: (32, 17)}       # MXFP4:  u8 e (E8M0); u8 qs[16], 4-bit LUT values

_IQ4NL = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53,
                   69, 89, 113], np.float32)          # ggml-common.h kvalues_iq4nl
_MXFP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                  np.float32)                        # e2m1 (doubled), kvalues_fp4


def _half_to_f32(h):
    """(nb, 2) uint8 little-endian fp16 pairs -> float32 (nb,)."""
    return np.ascontiguousarray(h).view(np.float16).astype(np.float32).ravel()


def _dequant(ttype, raw):
    """Whole ggml blocks (uint8) -> float32 values, block by block."""
    if ttype == 2:                                   # Q4_0
        b = raw.reshape(-1, 18)
        d = _half_to_f32(b[:, :2])
        qs = b[:, 2:]
        lo = (qs & 0x0F).astype(np.int8) - 8
        hi = (qs >> 4).astype(np.int8) - 8
        return (np.concatenate([lo, hi], axis=1) * d[:, None]).ravel()
    if ttype == 6:                                   # Q5_0
        b = raw.reshape(-1, 22)
        d = _half_to_f32(b[:, :2])
        qh = (b[:, 2:6].astype(np.uint32) * np.array([1, 1 << 8, 1 << 16,
                                                     1 << 24], np.uint32)
              ).sum(axis=1)
        qs = b[:, 6:].astype(np.uint32)
        j = np.arange(16, dtype=np.uint32)
        xh0 = ((qh[:, None] >> j) << 4) & 0x10
        xh1 = (qh[:, None] >> (j + 12)) & 0x10
        lo = ((qs & 0x0F) | xh0).astype(np.int32) - 16
        hi = ((qs >> 4) | xh1).astype(np.int32) - 16
        return (np.concatenate([lo, hi], axis=1) * d[:, None]).ravel()
    if ttype == 8:                                   # Q8_0
        b = raw.reshape(-1, 34)
        d = _half_to_f32(b[:, :2])
        qs = np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(np.float32)
        return (qs * d[:, None]).ravel()
    if ttype == 12:                                  # Q4_K
        b = raw.reshape(-1, 144)
        d = _half_to_f32(b[:, 0:2])
        dmin = _half_to_f32(b[:, 2:4])
        sc = b[:, 4:16].astype(np.int32)
        qs = b[:, 16:144].astype(np.int32)
        out = np.empty((b.shape[0], 256), np.float32)
        for j in range(8):                           # get_scale_min_k4
            if j < 4:
                s, m = sc[:, j] & 63, sc[:, j + 4] & 63
            else:
                s = (sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)
                m = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
            it, up = j // 2, j % 2
            q = qs[:, it * 32:(it + 1) * 32]
            v = (q >> 4) if up else (q & 0xF)
            out[:, it * 64 + up * 32:it * 64 + up * 32 + 32] = (
                (d * s.astype(np.float32))[:, None] * v
                - (dmin * m.astype(np.float32))[:, None])
        return out.ravel()
    if ttype == 14:                                  # Q6_K
        b = raw.reshape(-1, 210)
        ql = b[:, 0:128].astype(np.int32)
        qh = b[:, 128:192].astype(np.int32)
        sc = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.int32)
        d = _half_to_f32(b[:, 208:210])
        out = np.empty((b.shape[0], 256), np.float32)
        for n in range(2):
            qln = ql[:, n * 64:(n + 1) * 64]
            qhn = qh[:, n * 32:(n + 1) * 32]
            for l in range(32):
                is_ = l // 16
                q1 = (qln[:, l] & 0xF) | (((qhn[:, l] >> 0) & 3) << 4)
                q2 = (qln[:, l + 32] & 0xF) | (((qhn[:, l] >> 2) & 3) << 4)
                q3 = (qln[:, l] >> 4) | (((qhn[:, l] >> 4) & 3) << 4)
                q4 = (qln[:, l + 32] >> 4) | (((qhn[:, l] >> 6) & 3) << 4)
                base = n * 128
                out[:, base + l] = (d * sc[:, is_].astype(np.float32)) * (q1 - 32)
                out[:, base + l + 32] = (d * sc[:, is_ + 2].astype(np.float32)) * (q2 - 32)
                out[:, base + l + 64] = (d * sc[:, is_ + 4].astype(np.float32)) * (q3 - 32)
                out[:, base + l + 96] = (d * sc[:, is_ + 6].astype(np.float32)) * (q4 - 32)
        return out.ravel()
    if ttype == 10:                                  # Q2_K
        b = raw.reshape(-1, 84)
        sc = b[:, 0:16].astype(np.int32)
        qs = b[:, 16:80].astype(np.int32)
        d = _half_to_f32(b[:, 80:82])
        dmin = _half_to_f32(b[:, 82:84])
        out = np.empty((b.shape[0], 256), np.float32)
        k = 0
        for n in range(2):
            q = qs[:, n * 32:(n + 1) * 32]
            for j in range(4):
                for hf in range(2):
                    s = sc[:, k]
                    k += 1
                    dl = (d * (s & 0xF).astype(np.float32))[:, None]
                    ml = (dmin * (s >> 4).astype(np.float32))[:, None]
                    v = (q[:, hf * 16:(hf + 1) * 16] >> (2 * j)) & 3
                    o = n * 128 + (2 * j + hf) * 16
                    out[:, o:o + 16] = dl * v - ml
        return out.ravel()
    if ttype == 11:                                  # Q3_K
        b = raw.reshape(-1, 110)
        hm = b[:, 0:32].astype(np.int32)
        qs = b[:, 32:96].astype(np.int32)
        w = np.ascontiguousarray(b[:, 96:108]).view("<u4").astype(np.uint32)
        d = _half_to_f32(b[:, 108:110])
        km1, km2 = np.uint32(0x03030303), np.uint32(0x0f0f0f0f)
        a0 = (w[:, 0] & km2) | (((w[:, 2] >> 0) & km1) << 4)
        a1 = (w[:, 1] & km2) | (((w[:, 2] >> 2) & km1) << 4)
        a2 = ((w[:, 0] >> 4) & km2) | (((w[:, 2] >> 4) & km1) << 4)
        a3 = ((w[:, 1] >> 4) & km2) | (((w[:, 2] >> 6) & km1) << 4)
        words = np.stack([a0, a1, a2, a3], axis=1)   # (nb, 4) u32
        sc = np.empty((b.shape[0], 16), np.int32)    # int8 view, as the C
        for i in range(16):
            sc[:, i] = ((words[:, i // 4] >> np.uint32(8 * (i % 4)))
                        & np.uint32(0xFF)).astype(np.int8)
        out = np.empty((b.shape[0], 256), np.float32)
        k = 0
        m = 1
        for n in range(2):
            q = qs[:, n * 32:(n + 1) * 32]
            for j in range(4):
                for hf in range(2):
                    dl = d * (sc[:, k] - 32).astype(np.float32)
                    k += 1
                    low = (q[:, hf * 16:(hf + 1) * 16] >> (2 * j)) & 3
                    hb = (hm[:, hf * 16:(hf + 1) * 16] & m) != 0
                    v = low - np.where(hb, 0, 4)
                    o = n * 128 + (2 * j + hf) * 16
                    out[:, o:o + 16] = dl[:, None] * v
                m <<= 1
        return out.ravel()
    if ttype == 13:                                  # Q5_K
        b = raw.reshape(-1, 176)
        d = _half_to_f32(b[:, 0:2])
        dmin = _half_to_f32(b[:, 2:4])
        sc = b[:, 4:16].astype(np.int32)
        qh = b[:, 16:48].astype(np.int32)
        ql = b[:, 48:176].astype(np.int32)
        out = np.empty((b.shape[0], 256), np.float32)
        u = (1, 2)
        for it in range(4):
            for hf in range(2):
                j = 2 * it + hf
                if j < 4:
                    s, m = sc[:, j] & 63, sc[:, j + 4] & 63
                else:
                    s = (sc[:, j + 4] & 0xF) | ((sc[:, j - 4] >> 6) << 4)
                    m = (sc[:, j + 4] >> 4) | ((sc[:, j] >> 6) << 4)
                q = ql[:, it * 32:(it + 1) * 32]
                v = (q >> 4) if hf else (q & 0xF)
                v = v + np.where(qh & u[hf], 16, 0)   # qh does not advance
                out[:, it * 64 + hf * 32:it * 64 + hf * 32 + 32] = (
                    (d * s.astype(np.float32))[:, None] * v
                    - (dmin * m.astype(np.float32))[:, None])
            u = (u[0] << 2, u[1] << 2)
        return out.ravel()
    if ttype == 20:                                  # IQ4_NL
        b = raw.reshape(-1, 18)
        d = _half_to_f32(b[:, 0:2])
        qs = b[:, 2:]
        return (np.concatenate([_IQ4NL[qs & 0xF], _IQ4NL[qs >> 4]],
                              axis=1) * d[:, None]).ravel()
    if ttype == 39:                                  # MXFP4
        b = raw.reshape(-1, 17)
        d = np.ldexp(np.float32(1.0), b[:, 0].astype(np.int32) - 128)  # E8M0
        qs = b[:, 1:]
        return (np.concatenate([_MXFP4[qs & 0xF], _MXFP4[qs >> 4]],
                              axis=1) * d[:, None]).ravel()
    raise ValueError("not a quantized type")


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
    tensors are raw uint16 bit patterns and set meta["bf16"]. Q4_0, Q8_0,
    Q4_K and Q6_K are dequantized to float32 (a decoded copy, not a view);
    any other quantized type raises ValueError.
    """
    meta, infos, data_start = read_gguf_header(path)
    size = os.path.getsize(path)
    tensors = {}
    for name, shape, ttype, offset in infos:
        if ttype not in _TYPES and ttype not in _BLOCKS:
            raise ValueError("unsupported ggml type %s (%d) for tensor '%s'"
                             % (_TYPE_NAMES.get(ttype, "unknown"), ttype, name))
        if name in tensors:
            raise ValueError("duplicate tensor name '%s'" % name)
        n = math.prod(shape)
        start = data_start + offset
        if ttype in _BLOCKS:
            qk, bsz = _BLOCKS[ttype]
            if n % qk:
                raise ValueError("tensor '%s': %d elements is not a whole "
                                 "number of %d-element blocks" % (name, n, qk))
            nbytes = n // qk * bsz
            if start + nbytes > size:
                raise ValueError("tensor '%s' is truncated" % name)
            raw = np.memmap(path, dtype=np.uint8, mode="r", offset=start,
                            shape=(nbytes,))
            tensors[name] = _dequant(ttype, raw).reshape(shape)
            continue
        dtype = _TYPES[ttype]
        if ttype == 30:
            meta["bf16"] = "BF16 tensors are raw uint16 bit patterns"
        if start + n * np.dtype(dtype).itemsize > size:
            raise ValueError("tensor '%s' is truncated" % name)
        if n:
            tensors[name] = np.memmap(path, dtype=dtype, mode="r",
                                     offset=start, shape=shape)
        else:
            tensors[name] = np.empty(shape, dtype)
    return meta, tensors
