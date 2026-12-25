"""Lossless BF16 codec after xeno-u's Top7-3Bit (xeno_verify.c:34-126).

A bf16 value is a uint16 bit pattern ``sign 1 | exponent 8 | mantissa 7``.
Only the exponent is entropy-coded: the 7 most frequent exponents form an
ascending LUT, each element gets a 3-bit code (0..6 = LUT index, 7 = escape,
the exact exponent then follows in the escape stream, in element order), and
sign+mantissa stay raw in an 8-bit plane. That is 11 bits/element plus one
byte per escape, against 16 bits raw; ``compress`` falls back to raw when the
coded form is not smaller.

    from spur_math.bf16_codec import compress, decompress
    payload = compress(bf16_bits)        # bf16_bits: uint16 array
    bf16_bits = decompress(payload)      # bit-exact, original shape
"""
import numpy as np

N_LUT = 7
ESCAPE = 7


def write_bits(values, nbits):
    """Pack integers into a little-endian (LSB-first) bit stream -> uint8."""
    v = np.asarray(values, dtype=np.uint64).ravel()
    bits = (v[:, None] >> np.arange(nbits, dtype=np.uint64)) & 1
    flat = bits.astype(np.uint8).ravel()
    flat = np.concatenate([flat, np.zeros(-flat.size % 8, np.uint8)])
    weights = np.uint8(1) << np.arange(8, dtype=np.uint8)
    return (flat.reshape(-1, 8) * weights).sum(axis=1, dtype=np.uint16
                                             ).astype(np.uint8)


def read_bits(data, nbits, count):
    """Unpack ``count`` integers of ``nbits`` bits from an LSB-first stream."""
    d = np.asarray(data, dtype=np.uint8).ravel()
    need = (count * nbits + 7) // 8
    if d.size < need:
        raise ValueError(f"bit stream truncated: {d.size} bytes, need {need}")
    bits = ((d[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.uint8)
    fields = bits.ravel()[:count * nbits].reshape(count, nbits)
    weights = np.uint64(1) << np.arange(nbits, dtype=np.uint64)
    return (fields.astype(np.uint64) * weights).sum(axis=1, dtype=np.uint64)


def compress(x):
    """Encode bf16 bit patterns; returns the coded payload dict, or
    ``{'raw': True, 'bits': x}`` when the coded form is not smaller."""
    bits = np.ascontiguousarray(x, dtype=np.uint16)
    flat = bits.ravel()
    exp = ((flat >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exp, minlength=256)
    # stable order breaks frequency ties by the smaller exponent
    lut = np.sort(np.argsort(-counts, kind="stable")[:N_LUT]).astype(np.uint8)
    assert lut.size == N_LUT and np.all(np.diff(lut) > 0), \
        "LUT must be 7 ascending exponents"
    index = np.full(256, ESCAPE, np.uint8)
    index[lut] = np.arange(N_LUT, dtype=np.uint8)
    codes = index[exp]
    payload = {
        "lut": [int(e) for e in lut],
        "codes": write_bits(codes, 3),
        "sign_mant": (((flat >> 8) & 0x80) | (flat & 0x7F)).astype(np.uint8),
        "escape": exp[codes == ESCAPE],
        "shape": tuple(int(d) for d in bits.shape),
    }
    if compressed_size(payload) >= bits.nbytes:
        return {"raw": True, "bits": bits}
    return payload


def decompress(p):
    """Inverse of :func:`compress` -> uint16 bf16 bit patterns."""
    if p.get("raw"):
        return np.asarray(p["bits"], dtype=np.uint16)
    try:
        lut = np.asarray(p["lut"], dtype=np.uint16)
        codes_b = np.asarray(p["codes"], dtype=np.uint8)
        sign_mant = np.asarray(p["sign_mant"], dtype=np.uint8)
        escape = np.asarray(p["escape"], dtype=np.uint8)
        shape = tuple(int(d) for d in p["shape"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"malformed bf16 payload: {exc}") from exc
    if lut.size != N_LUT or np.any(lut > 0xFF) or not np.all(np.diff(lut) > 0):
        raise ValueError("malformed bf16 payload: LUT must be 7 ascending "
                         "exponents")
    if any(d < 0 for d in shape):
        raise ValueError(f"malformed bf16 payload: shape {shape}")
    n = int(np.prod(shape, dtype=np.int64))
    if sign_mant.size != n:
        raise ValueError(f"malformed bf16 payload: sign/mantissa plane has "
                         f"{sign_mant.size} elements, shape {shape} needs {n}")
    need = (n * 3 + 7) // 8
    if codes_b.size != need:
        raise ValueError(f"malformed bf16 payload: {codes_b.size} code bytes, "
                         f"need {need} for {n} elements")
    codes = read_bits(codes_b, 3, n)
    n_escape = int(np.count_nonzero(codes == ESCAPE))
    if escape.size != n_escape:
        raise ValueError(f"malformed bf16 payload: {escape.size} escape "
                         f"exponents, codes need {n_escape}")
    exp = np.empty(n, np.uint16)
    hit = codes != ESCAPE
    exp[hit] = lut[codes[hit]]
    exp[~hit] = escape
    sm = sign_mant.astype(np.uint16)
    out = ((sm & 0x80) << 8) | (exp << 7) | (sm & 0x7F)
    return out.astype(np.uint16).reshape(shape)


def compressed_size(p):
    """Stored payload size in bytes: LUT + 3-bit codes + sign/mantissa plane
    + escape exponents (the shape is metadata and not counted)."""
    if p.get("raw"):
        return int(np.asarray(p["bits"]).nbytes)
    return int(np.asarray(p["codes"]).nbytes
               + np.asarray(p["sign_mant"]).nbytes
               + np.asarray(p["escape"]).nbytes
               + len(p["lut"]))


def predict_top7_ratio(x):
    """Exact analytic Top7-3Bit size & ratio predictor (no bitstream packing).

    Matches ``compressed_size(compress(x))`` to the exact byte, including the
    raw fallback rule when coded bytes >= raw bytes.
    """
    bits = np.ascontiguousarray(x, dtype=np.uint16).ravel()
    raw_bytes = int(bits.nbytes)
    n = int(bits.size)
    if n == 0:
        raise ValueError("predict_top7_ratio expects a non-empty array")
    exp = ((bits >> 7) & 0xFF).astype(np.uint8)
    counts = np.bincount(exp, minlength=256).astype(np.int64)
    nz = counts[counts > 0].astype(np.float64) / float(n)
    entropy_bits = float(-np.sum(nz * np.log2(nz))) if nz.size else 0.0
    lut = np.sort(np.argsort(-counts, kind="stable")[:N_LUT]).astype(np.uint8)
    n_in_lut = int(counts[lut].sum())
    n_escape = n - n_in_lut
    code_bytes = (n * 3 + 7) // 8
    coded_bytes = code_bytes + n + n_escape + N_LUT
    fallback_raw = coded_bytes >= raw_bytes
    pred_bytes = raw_bytes if fallback_raw else coded_bytes
    return {
        "predicted_bytes": int(pred_bytes),
        "raw_bytes": raw_bytes,
        "predicted_ratio": float(pred_bytes) / float(raw_bytes),
        "coded_bytes": int(coded_bytes),
        "would_fallback_raw": bool(fallback_raw),
        "exponent_entropy_bits": entropy_bits,
        "escape_fraction": float(n_escape) / float(n),
        "lut": [int(e) for e in lut],
    }
