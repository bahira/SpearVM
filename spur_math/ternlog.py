"""Python reference and helpers for SpearVM SPUR-TERNLOG bit-sliced Boolean DAGs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

IMM8_ZERO = 0x00
IMM8_AND = 0x80      # a & b & c
IMM8_XOR3 = 0x96     # a ^ b ^ c  (CSA sum)
IMM8_C = 0xAA
IMM8_MUX = 0xCA      # (a & b) | (~a & c)
IMM8_B = 0xCC
IMM8_MAJ = 0xE8      # (a & b) | (a & c) | (b & c) (CSA carry)
IMM8_A = 0xF0
IMM8_OR3 = 0xFE      # a | b | c
IMM8_ONE = 0xFF


@dataclass(frozen=True)
class TernGate:
    a: int
    b: int
    c: int
    imm8: int


def eval_ternlog_u64(a: int, b: int, c: int, imm8: int) -> int:
    """Exact 64-bit bit-sliced evaluation matching vpternlogd / lop3.b32."""
    mask = (1 << 64) - 1
    a &= mask
    b &= mask
    c &= mask
    na, nb, nc = a ^ mask, b ^ mask, c ^ mask
    r = 0
    for m in range(8):
        if (imm8 >> m) & 1:
            ta = a if (m & 4) else na
            tb = b if (m & 2) else nb
            tc = c if (m & 1) else nc
            r |= ta & tb & tc
    return r & mask


def eval_dag_512(
    in_planes: Sequence[bytes],
    gates: Sequence[TernGate],
    out_indices: Sequence[int],
) -> Tuple[List[bytes], List[bytes]]:
    """Reference 512-sample (64-byte) bit-sliced DAG evaluator in pure Python."""
    n_in = len(in_planes)
    if any(len(p) != 64 for p in in_planes):
        raise ValueError("Each plane must be exactly 64 bytes (512 samples)")
    planes: List[List[int]] = [
        [int.from_bytes(p[i * 8 : (i + 1) * 8], "little") for i in range(8)]
        for p in in_planes
    ]
    scratch: List[bytes] = []
    for g_idx, g in enumerate(gates):
        limit = n_in + g_idx
        if not (0 <= g.a < limit and 0 <= g.b < limit and 0 <= g.c < limit):
            raise ValueError(f"Gate {g_idx} references out-of-range plane: {g}")
        if not (0 <= g.imm8 <= 255):
            raise ValueError(f"Gate {g_idx} imm8 out of range: {g.imm8}")
        pa, pb, pc = planes[g.a], planes[g.b], planes[g.c]
        dst = [eval_ternlog_u64(pa[w], pb[w], pc[w], g.imm8) for w in range(8)]
        planes.append(dst)
        scratch.append(b"".join(w.to_bytes(8, "little") for w in dst))
    outs: List[bytes] = []
    for oi in out_indices:
        if not (0 <= oi < len(planes)):
            raise ValueError(f"Output index {oi} out of range")
        outs.append(b"".join(w.to_bytes(8, "little") for w in planes[oi]))
    return scratch, outs
