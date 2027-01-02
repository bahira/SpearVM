"""Pure-NumPy XENO-HKV pager, tiered KV attention, layer-by-layer prefill,
and anti-saturation recall benchmark for SpearVM.

SPDX-License-Identifier: MIT

Reuses `spur_math.kv8` symmetric int8 quantization and exact `0.5 * s_k * ||q||_1`
score bounds alongside sound outward-rounded min-max boxes and certified B&B.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import tempfile
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kv8 import dequantize, quantize

_POSIX_FADV_DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", None)
_MAGIC = b"SHK1"
_O_BINARY = getattr(os, "O_BINARY", 0)
_IO_LOCK_FALLBACK = threading.Lock()


def _make_crc32c_table() -> Tuple[int, ...]:
    poly = 0x82F63B78
    tab = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if (c & 1) else (c >> 1)
        tab.append(c & 0xFFFFFFFF)
    return tuple(tab)


_CRC32C_TABLE = _make_crc32c_table()


def _crc32c(data: bytes) -> int:
    c = 0xFFFFFFFF
    tab = _CRC32C_TABLE
    for b in data:
        c = tab[(c ^ b) & 0xFF] ^ (c >> 8)
    return (c ^ 0xFFFFFFFF) & 0xFFFFFFFF


def _f32_up(x: float) -> np.float32:
    xf = float(x)
    f = np.float32(xf)
    if math.isfinite(xf) and float(f) < xf:
        f = np.nextafter(f, np.float32(np.inf))
    return f


def _fadvise_dontneed(fd: int, off: int, length: int) -> None:
    if _POSIX_FADV_DONTNEED is not None and hasattr(os, "posix_fadvise") and length > 0:
        try:
            os.posix_fadvise(fd, off, length, _POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _pread_all(
    fd: int, length: int, offset: int, lock: Optional[threading.Lock] = None
) -> bytes:
    parts: List[bytes] = []
    rem = length
    pos = offset
    if hasattr(os, "pread"):
        while rem > 0:
            chunk = os.pread(fd, rem, pos)
            if not chunk:
                raise ValueError(f"Truncated pread at {pos}")
            parts.append(chunk)
            rem -= len(chunk)
            pos += len(chunk)
    else:
        lk = _IO_LOCK_FALLBACK if lock is None else lock
        with lk:
            os.lseek(fd, pos, os.SEEK_SET)
            while rem > 0:
                chunk = os.read(fd, rem)
                if not chunk:
                    raise ValueError(f"Truncated read at {pos}")
                parts.append(chunk)
                rem -= len(chunk)
                pos += len(chunk)
    return b"".join(parts) if len(parts) > 1 else parts[0]


def _pwrite_all(
    fd: int, data: bytes, offset: int, lock: Optional[threading.Lock] = None
) -> None:
    mv = memoryview(data)
    done = 0
    if hasattr(os, "pwrite"):
        while done < len(data):
            w = os.pwrite(fd, mv[done:], offset + done)
            if w <= 0:
                raise OSError(f"Short pwrite at {offset + done}")
            done += w
    else:
        lk = _IO_LOCK_FALLBACK if lock is None else lock
        with lk:
            os.lseek(fd, offset, os.SEEK_SET)
            while done < len(data):
                w = os.write(fd, mv[done:])
                if w <= 0:
                    raise OSError(f"Short write at {offset + done}")
                done += w


def allocate_kv_groups(
    ret_scores: Sequence[Sequence[float]],
    exc_scores: Optional[Sequence[Sequence[float]]] = None,
    *,
    total_slots: int,
    min_k: int = 16,
    max_k: int = 1024,
    granularity: int = 16,
    ret_weight: float = 2.0,
    power: float = 1.3,
    top_l4_frac: float = 0.25,
) -> Dict[str, Any]:
    """Tomography-weighted power-law slot allocator + L4 retrieval-group mask."""
    n_layers = len(ret_scores)
    n_kv = len(ret_scores[0]) if n_layers > 0 else 0
    n_groups = n_layers * n_kv
    if n_groups == 0 or granularity <= 0:
        raise ValueError("ret_scores must be non-empty and granularity > 0")
    if total_slots < n_groups * min_k or total_slots > n_groups * max_k:
        raise ValueError("total_slots out of valid bounds")

    weights: List[float] = []
    for l in range(n_layers):
        for g in range(n_kv):
            exc = float(exc_scores[l][g]) if exc_scores is not None else 0.0
            ret = float(ret_scores[l][g])
            weights.append(max(1e-4, exc + ret_weight * ret) ** power)
    tot_w = sum(weights)
    ks = [
        max(min_k, min(max_k, int(round((total_slots * w / tot_w) / granularity)) * granularity))
        for w in weights
    ]
    while sum(ks) > total_slots:
        cands = [i for i in range(n_groups) if ks[i] - granularity >= min_k]
        if not cands:
            break
        ks[max(cands, key=lambda i: ks[i])] -= granularity
    while sum(ks) + granularity <= total_slots:
        cands = [i for i in range(n_groups) if ks[i] + granularity <= max_k]
        if not cands:
            break
        ks[max(cands, key=lambda i: weights[i] / (ks[i] + granularity))] += granularity

    flat = [(ks[l * n_kv + g], l, g) for l in range(n_layers) for g in range(n_kv)]
    n_on = max(1 if top_l4_frac > 0.0 else 0, int(round(n_groups * max(0.0, min(1.0, top_l4_frac)))))
    flat.sort(key=lambda t: (-t[0], t[1], t[2]))
    l4_mask = [[False] * n_kv for _ in range(n_layers)]
    for _, l, g in flat[:n_on]:
        l4_mask[l][g] = True
    return {
        "k_per_group": [[ks[l * n_kv + g] for g in range(n_kv)] for l in range(n_layers)],
        "l4_mask": l4_mask,
        "total_slots": int(sum(ks)),
    }


@dataclass
class PagerStats:
    blocks_total: int = 0
    blocks_opened: int = 0
    blocks_pruned: int = 0
    pread_calls: int = 0
    bytes_read: int = 0
    exact_cert: bool = True


class L4ColdPager:
    """Disk-backed B=16 int8 cold KV pager using `kv8` exact bounds + sound B&B."""

    def __init__(
        self,
        d_h: int,
        disk_prefix: str | Path,
        *,
        block_size: int = 16,
        unlink_on_close: bool = True,
    ) -> None:
        self.d_h = int(d_h)
        self.block_size = int(block_size)
        if self.d_h <= 0 or self.block_size <= 0:
            raise ValueError(f"d_h and block_size must be positive, got d_h={d_h}, block_size={block_size}")
        self.unlink_on_close = bool(unlink_on_close)
        self.disk_prefix = Path(disk_prefix)
        self.disk_prefix.parent.mkdir(parents=True, exist_ok=True)
        self.blk_path = Path(f"{self.disk_prefix}.blk")
        self._io_lock = threading.Lock()
        self._fd = os.open(
            str(self.blk_path),
            os.O_CREAT | os.O_RDWR | os.O_TRUNC | _O_BINARY,
            0o600,
        )

        # Header (magic + block_size) + kc + vc + ks + vs + pos + trailing CRC32C
        self._blk_bytes = 4 + 4 + 2 * self.block_size * self.d_h + 2 * self.block_size * 4 + self.block_size * 4 + 4
        self._n_blocks = 0
        self.n_tok = 0
        self._bmin: List[np.ndarray] = []
        self._bmax: List[np.ndarray] = []
        self._bscale: List[float] = []
        self._max_ks: List[float] = []
        self._tail_k: List[np.ndarray] = []
        self._tail_v: List[np.ndarray] = []
        self._tail_p: List[int] = []
        self._is_contiguous_pos: bool = True
        self._pos_to_g: Dict[int, int] = {}

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1
        if self.unlink_on_close:
            try:
                self.blk_path.unlink(missing_ok=True)
            except OSError:
                pass

    def __enter__(self) -> "L4ColdPager":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _materialize_pos_map(self) -> None:
        if not self._is_contiguous_pos:
            return
        self._pos_to_g.clear()
        B, D = self.block_size, self.d_h
        pos_off = 8 + 2 * B * D + 2 * B * 4
        for bid in range(self._n_blocks):
            raw = _pread_all(self._fd, self._blk_bytes, bid * self._blk_bytes, lock=self._io_lock)
            magic, blk_sz = struct.unpack_from("<4sI", raw, 0)
            if magic != _MAGIC or blk_sz != B:
                raise ValueError("Corrupt SHK1 pager block header")
            expected_crc = struct.unpack_from("<I", raw, self._blk_bytes - 4)[0]
            if _crc32c(raw[:-4]) != expected_crc:
                raise ValueError("Corrupt SHK1 pager block CRC32C")
            pb = np.frombuffer(raw[pos_off : pos_off + B * 4], dtype=np.int32)
            g0 = bid * B
            for slot in range(B):
                self._pos_to_g[int(pb[slot])] = g0 + slot
        base = self._n_blocks * B
        for i, pv in enumerate(self._tail_p):
            self._pos_to_g[int(pv)] = base + i
        self._is_contiguous_pos = False

    def _flush_block(self, k_blk: np.ndarray, v_blk: np.ndarray, p_blk: np.ndarray) -> None:
        if not (np.all(np.isfinite(k_blk)) and np.all(np.isfinite(v_blk))):
            raise ValueError("Non-finite KV block passed to L4ColdPager")
        kc, ks = quantize(k_blk.astype(np.float32), axis=-1)
        vc, vs = quantize(v_blk.astype(np.float32), axis=-1)
        k_hat = dequantize(kc, ks).astype(np.float64)
        xmin = k_hat.min(axis=0)
        xmax = k_hat.max(axis=0)
        amax = float(max(np.abs(xmin).max(), np.abs(xmax).max()))
        if not math.isfinite(amax):
            raise ValueError("Non-finite quantized key range in L4ColdPager")
        if amax == 0.0:
            bscale = 0.0
            bmin = np.zeros(self.d_h, dtype=np.int8)
            bmax = np.zeros(self.d_h, dtype=np.int8)
        else:
            bscale = float(_f32_up(amax / 127.0))
            if not math.isfinite(bscale) or bscale <= 0.0:
                raise ValueError("Non-finite or non-positive block scale in L4ColdPager")
            ql = np.clip(np.floor(xmin / bscale), -127.0, 127.0)
            qh = np.clip(np.ceil(xmax / bscale), -127.0, 127.0)
            while True:
                m_lo = (ql * bscale > xmin) & (ql > -127.0)
                if not np.any(m_lo):
                    break
                ql[m_lo] -= 1.0
            while True:
                m_hi = (qh * bscale < xmax) & (qh < 127.0)
                if not np.any(m_hi):
                    break
                qh[m_hi] += 1.0
            bmin = ql.astype(np.int8)
            bmax = qh.astype(np.int8)

        body = (
            struct.pack("<4sI", _MAGIC, self.block_size)
            + kc.tobytes()
            + vc.tobytes()
            + ks.astype(np.float32).tobytes()
            + vs.astype(np.float32).tobytes()
            + p_blk.astype(np.int32).tobytes()
        )
        blob = body + struct.pack("<I", _crc32c(body))
        off = self._n_blocks * self._blk_bytes
        _pwrite_all(self._fd, blob, off, lock=self._io_lock)
        _fadvise_dontneed(self._fd, off, len(blob))
        self._bmin.append(bmin)
        self._bmax.append(bmax)
        self._bscale.append(bscale)
        self._max_ks.append(float(ks.max()))
        self._n_blocks += 1

    def _read_blocks(self, bids: Sequence[int], stats: PagerStats) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not bids:
            return {}
        s_bids = sorted(set(int(b) for b in bids))
        B, D = self.block_size, self.d_h
        out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        i = 0
        while i < len(s_bids):
            start = s_bids[i]
            end = start
            while i + 1 < len(s_bids) and s_bids[i + 1] == end + 1:
                i += 1
                end = s_bids[i]
            run_len = end - start + 1
            raw = _pread_all(
                self._fd, run_len * self._blk_bytes, start * self._blk_bytes, lock=self._io_lock
            )
            _fadvise_dontneed(self._fd, start * self._blk_bytes, run_len * self._blk_bytes)
            stats.pread_calls += 1
            stats.bytes_read += len(raw)
            for r in range(run_len):
                rec = raw[r * self._blk_bytes : (r + 1) * self._blk_bytes]
                if len(rec) != self._blk_bytes:
                    raise ValueError("Truncated SHK1 pager block record")
                magic, blk_sz = struct.unpack_from("<4sI", rec, 0)
                if magic != _MAGIC:
                    raise ValueError("Corrupt SHK1 pager block magic")
                if blk_sz != B:
                    raise ValueError(f"SHK1 block_size mismatch: got {blk_sz}, expected {B}")
                expected_crc = struct.unpack_from("<I", rec, self._blk_bytes - 4)[0]
                actual_crc = _crc32c(rec[:-4])
                if actual_crc != expected_crc:
                    raise ValueError(
                        f"Corrupt SHK1 pager block CRC32C: got {actual_crc:#010x}, expected {expected_crc:#010x}"
                    )
                off = 8
                kc = np.frombuffer(rec[off : off + B * D], dtype=np.int8).reshape(B, D); off += B * D
                vc = np.frombuffer(rec[off : off + B * D], dtype=np.int8).reshape(B, D); off += B * D
                ks = np.frombuffer(rec[off : off + B * 4], dtype=np.float32).reshape(B, 1); off += B * 4
                vs = np.frombuffer(rec[off : off + B * 4], dtype=np.float32).reshape(B, 1); off += B * 4
                pos = np.frombuffer(rec[off : off + B * 4], dtype=np.int32).copy()
                out[start + r] = (dequantize(kc, ks), dequantize(vc, vs), pos)
            i += 1
        return out

    def append(self, k: np.ndarray, v: np.ndarray, positions: np.ndarray | Sequence[int]) -> None:
        k_arr = np.asarray(k, dtype=np.float32)
        v_arr = np.asarray(v, dtype=np.float32)
        p_arr = np.asarray(positions, dtype=np.int32).ravel()
        if k_arr.ndim == 1:
            k_arr = k_arr[None, :]
            v_arr = v_arr[None, :]
        if k_arr.ndim != 2 or v_arr.shape != k_arr.shape or k_arr.shape[1] != self.d_h:
            raise ValueError(f"Expected k/v shape (N, {self.d_h}), got {k_arr.shape} / {v_arr.shape}")
        if p_arr.size != k_arr.shape[0]:
            raise ValueError(f"Expected {k_arr.shape[0]} positions, got {p_arr.size}")
        if not (np.all(np.isfinite(k_arr)) and np.all(np.isfinite(v_arr))):
            raise ValueError("Non-finite values passed to L4ColdPager.append")
        for i in range(k_arr.shape[0]):
            g_cur = self.n_tok
            p_cur = int(p_arr[i])
            if self._is_contiguous_pos and p_cur != g_cur:
                self._materialize_pos_map()
            if not self._is_contiguous_pos:
                self._pos_to_g[p_cur] = g_cur
            self._tail_k.append(k_arr[i])
            self._tail_v.append(v_arr[i])
            self._tail_p.append(p_cur)
            self.n_tok += 1
            if len(self._tail_k) == self.block_size:
                self._flush_block(
                    np.stack(self._tail_k, axis=0),
                    np.stack(self._tail_v, axis=0),
                    np.asarray(self._tail_p, dtype=np.int32),
                )
                self._tail_k.clear()
                self._tail_v.clear()
                self._tail_p.clear()

    def query_exact_topk(
        self,
        q: np.ndarray,
        k: int = 8,
        *,
        expand_lo: int = 0,
        expand_hi: int = 0,
        exact_fp32_bound: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PagerStats]:
        stats = PagerStats(blocks_total=self._n_blocks)
        if self.n_tok == 0 or k <= 0:
            empty = np.empty((0, self.d_h), dtype=np.float32)
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.float32), empty, empty, stats
        qf = np.asarray(q, dtype=np.float64).ravel()
        if qf.shape != (self.d_h,) or not np.all(np.isfinite(qf)):
            raise ValueError(f"Query q must be finite with shape ({self.d_h},)")
        k_eff = min(int(k), self.n_tok)

        best_sc: List[float] = []
        best_g: List[int] = []
        best_p: List[int] = []
        best_k: Dict[int, np.ndarray] = {}
        best_v: Dict[int, np.ndarray] = {}

        def _push(scs: np.ndarray, gs: Sequence[int], ps: np.ndarray, kb: np.ndarray, vb: np.ndarray) -> None:
            for j, sc in enumerate(scs):
                sv = float(sc)
                gv = int(gs[j])
                if len(best_sc) < k_eff:
                    best_sc.append(sv); best_g.append(gv); best_p.append(int(ps[j]))
                    best_k[gv] = kb[j]; best_v[gv] = vb[j]
                else:
                    mi = min(range(len(best_sc)), key=lambda idx: (best_sc[idx], -best_g[idx]))
                    if sv > best_sc[mi] or (sv == best_sc[mi] and gv < best_g[mi]):
                        old_gv = best_g[mi]
                        best_sc[mi] = sv; best_g[mi] = gv; best_p[mi] = int(ps[j])
                        best_k.pop(old_gv, None)
                        best_v.pop(old_gv, None)
                        best_k[gv] = kb[j]; best_v[gv] = vb[j]

        if self._tail_k:
            tk_raw = np.stack(self._tail_k, axis=0)
            tv_raw = np.stack(self._tail_v, axis=0)
            kc, ks = quantize(tk_raw, axis=-1)
            vc, vs = quantize(tv_raw, axis=-1)
            tk = dequantize(kc, ks)
            tv = dequantize(vc, vs)
            base = self._n_blocks * self.block_size
            _push(tk.astype(np.float64) @ qf, [base + i for i in range(len(self._tail_k))],
                  np.asarray(self._tail_p, dtype=np.int32), tk, tv)

        blk_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if self._n_blocks > 0:
            bm = np.stack(self._bmin, axis=0).astype(np.float64)
            bx = np.stack(self._bmax, axis=0).astype(np.float64)
            bs = np.asarray(self._bscale, dtype=np.float64)
            qp = np.maximum(qf, 0.0)
            qn = np.minimum(qf, 0.0)
            ub = (bx @ qp + bm @ qn) * bs
            eps = (float(self.d_h) + 4.0) * 1.1920928955078125e-7
            ub = ub + np.abs(ub) * eps + 1e-12
            if exact_fp32_bound:
                q_l1 = float(np.abs(qf).sum())
                ub = ub + 0.5 * np.asarray(self._max_ks, dtype=np.float64) * q_l1
            order = np.argsort(-ub, kind="stable")

            cur = 0
            bsz = 16
            opened = 0
            while cur < self._n_blocks:
                tau = min(best_sc) if len(best_sc) >= k_eff else -math.inf
                if len(best_sc) >= k_eff and float(ub[order[cur]]) < tau:
                    break
                take: List[int] = []
                while cur < self._n_blocks and len(take) < bsz:
                    bid = int(order[cur])
                    if len(best_sc) >= k_eff and float(ub[bid]) < tau:
                        break
                    take.append(bid)
                    cur += 1
                if not take:
                    break
                fetched = self._read_blocks(take, stats)
                blk_cache.update(fetched)
                for bid in take:
                    kb, vb, pb = fetched[bid]
                    g0 = bid * self.block_size
                    _push(kb.astype(np.float64) @ qf, [g0 + t for t in range(self.block_size)], pb, kb, vb)
                    opened += 1
                bsz = min(64, bsz * 2)
            stats.blocks_opened = opened
            stats.blocks_pruned = self._n_blocks - opened

        ord_top = sorted(range(len(best_sc)), key=lambda i: (-best_sc[i], best_g[i]))
        if expand_lo == 0 and expand_hi == 0:
            return (
                np.asarray([best_p[i] for i in ord_top], dtype=np.int32),
                np.asarray([best_sc[i] for i in ord_top], dtype=np.float32),
                np.stack([best_k[best_g[i]] for i in ord_top], axis=0),
                np.stack([best_v[best_g[i]] for i in ord_top], axis=0),
                stats,
            )

        lo = min(0, int(expand_lo))
        hi = max(0, int(expand_hi))
        exp_pairs: Dict[int, int] = {}
        if self._is_contiguous_pos:
            for i in ord_top:
                bp = best_p[i]
                for off in range(lo, hi + 1):
                    tp = bp + off
                    if 0 <= tp < self.n_tok:
                        exp_pairs[tp] = tp
        else:
            for i in ord_top:
                bp = best_p[i]
                for off in range(lo, hi + 1):
                    tp = bp + off
                    gv = self._pos_to_g.get(tp)
                    if gv is not None:
                        exp_pairs[tp] = gv
        exp = [exp_pairs[tp] for tp in sorted(exp_pairs)]
        need = [g // self.block_size for g in exp if (g // self.block_size) < self._n_blocks and (g // self.block_size) not in blk_cache]
        if need:
            blk_cache.update(self._read_blocks(need, stats))
        base = self._n_blocks * self.block_size
        out_p, out_s, out_k, out_v = [], [], [], []
        for g in exp:
            bid = g // self.block_size
            slot = g % self.block_size
            if bid < self._n_blocks:
                kb, vb, pb = blk_cache[bid]
                kv, vv, pv = kb[slot], vb[slot], int(pb[slot])
            else:
                ti = g - base
                kc, ks = quantize(self._tail_k[ti][None, :], axis=-1)
                vc, vs = quantize(self._tail_v[ti][None, :], axis=-1)
                kv = dequantize(kc, ks)[0]
                vv = dequantize(vc, vs)[0]
                pv = self._tail_p[ti]
            out_p.append(pv)
            out_s.append(float(np.dot(kv.astype(np.float64), qf)))
            out_k.append(kv)
            out_v.append(vv)
        return (
            np.asarray(out_p, dtype=np.int32),
            np.asarray(out_s, dtype=np.float32),
            np.stack(out_k, axis=0),
            np.stack(out_v, axis=0),
            stats,
        )


class TieredAttentionKV:
    """Strictly disjoint L0/L1/L2/L4 KV store with attention forward."""

    def __init__(
        self,
        d_h: int,
        *,
        l0_sink: int = 8,
        l1_hot: int = 48,
        l2_cap: int = 72,
        pager: Optional[L4ColdPager] = None,
    ) -> None:
        self.d_h = int(d_h)
        self.l0_sink = max(0, int(l0_sink))
        self.l1_hot = max(1, int(l1_hot))
        self.l2_cap = max(0, int(l2_cap))
        self.pager = pager

        self.l0: List[Tuple[int, np.ndarray, np.ndarray]] = []
        self.l1: List[Tuple[int, np.ndarray, np.ndarray]] = []
        self.l2: List[Tuple[int, np.ndarray, np.ndarray, float]] = []
        self._l4_pos: set[int] = set()
        self.total_ingested = 0

    def append(self, k: np.ndarray, v: np.ndarray) -> None:
        ka = np.asarray(k, dtype=np.float32)
        va = np.asarray(v, dtype=np.float32)
        if ka.ndim == 1:
            ka = ka[None, :]; va = va[None, :]
        if ka.ndim != 2 or va.shape != ka.shape or ka.shape[1] != self.d_h:
            raise ValueError(f"Expected k/v shape (N, {self.d_h}), got {ka.shape} / {va.shape}")
        if not (np.all(np.isfinite(ka)) and np.all(np.isfinite(va))):
            raise ValueError("Non-finite values passed to TieredAttentionKV.append")
        for i in range(ka.shape[0]):
            p = self.total_ingested
            self.total_ingested += 1
            if len(self.l0) < self.l0_sink:
                self.l0.append((p, ka[i].copy(), va[i].copy()))
                continue
            self.l1.append((p, ka[i].copy(), va[i].copy()))
            if len(self.l1) > self.l1_hot:
                ep, ek, ev = self.l1.pop(0)
                sc = float(np.linalg.norm(ek))
                if self.l2_cap == 0:
                    if self.pager is not None:
                        self.pager.append(ek, ev, [ep])
                        self._l4_pos.add(ep)
                elif len(self.l2) < self.l2_cap:
                    self.l2.append((ep, ek, ev, sc))
                else:
                    mi = min(range(len(self.l2)), key=lambda j: (self.l2[j][3], self.l2[j][0]))
                    if sc > self.l2[mi][3]:
                        vp, vk, vv, _ = self.l2.pop(mi)
                        self.l2.append((ep, ek, ev, sc))
                        if self.pager is not None:
                            self.pager.append(vk, vv, [vp])
                            self._l4_pos.add(vp)
                    elif self.pager is not None:
                        self.pager.append(ek, ev, [ep])
                        self._l4_pos.add(ep)

    def verify_disjointness(self) -> bool:
        seen: set[int] = set()
        for item in self.l0 + self.l1:
            p = item[0]
            if p in seen or p in self._l4_pos:
                return False
            seen.add(p)
        for item in self.l2:
            p = item[0]
            if p in seen or p in self._l4_pos:
                return False
            seen.add(p)
        return True

    def hot_count(self) -> int:
        return len(self.l0) + len(self.l1) + len(self.l2)

    def attend(
        self,
        q: np.ndarray,
        *,
        l4_top_k: int = 8,
        expand_lo: int = 0,
        expand_hi: int = 0,
    ) -> Tuple[np.ndarray, Optional[PagerStats]]:
        qf = np.asarray(q, dtype=np.float64).ravel()
        if qf.shape != (self.d_h,) or not np.all(np.isfinite(qf)):
            raise ValueError(f"Query q must be finite with shape ({self.d_h},)")
        kl = [x[1] for x in self.l0] + [x[1] for x in self.l1] + [x[1] for x in self.l2]
        vl = [x[2] for x in self.l0] + [x[2] for x in self.l1] + [x[2] for x in self.l2]
        st: Optional[PagerStats] = None
        if self.pager is not None and self.pager.n_tok > 0 and l4_top_k > 0:
            _ps, _ss, lk, lv, st = self.pager.query_exact_topk(
                q, k=l4_top_k, expand_lo=expand_lo, expand_hi=expand_hi
            )
            for j in range(lk.shape[0]):
                kl.append(lk[j]); vl.append(lv[j])
        if not kl:
            raise ValueError("Cannot attend over empty TieredAttentionKV")
        K = np.stack(kl, axis=0).astype(np.float64)
        V = np.stack(vl, axis=0).astype(np.float64)
        logits = (K @ qf) / math.sqrt(float(self.d_h))
        logits -= logits.max()
        probs = np.exp(logits)
        probs /= probs.sum()
        return (probs @ V).astype(np.float32), st


def layer_by_layer_prefill(
    x: np.ndarray,
    layers_w: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Zero-drift Layer-by-Layer Flash Prefill keeping only `1/L` transient KV live.

    Each entry of `layers_w` is `(Wq, Wk, Wv, Wo)` of shape `(D, D)`.
    Returns `(hidden_out, {'peak_kv_tokens': T, 'full_kv_tokens': L * T, 'ratio_L': L})`.
    """
    h = np.asarray(x, dtype=np.float32)  # (T, D)
    T, D = h.shape
    scale = 1.0 / math.sqrt(float(D))
    tril = np.tril(np.ones((T, T), dtype=bool))
    for wq, wk, wv, wo in layers_w:
        q = h @ wq
        k = h @ wk
        v = h @ wv
        # Transient KV exists for only this single layer (`1/L` peak).
        scores = np.where(tril, (q @ k.T) * scale, -np.inf)
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= probs.sum(axis=-1, keepdims=True)
        h = h + (probs @ v) @ wo
        del k, v, scores, probs
    n_layers = len(layers_w)
    return h, {
        "peak_kv_tokens": int(T),
        "full_kv_tokens": int(n_layers * T),
        "ratio_L": int(n_layers),
    }


def run_anti_saturation_benchmark(
    seq_len: int = 2048,
    n_facts_list: Sequence[int] = (10, 50, 100),
    d_h: int = 64,
    hot_budget: int = 128,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare Full-KV Oracle vs HKV-L4 Certified B&B vs HKV O(1) vs SlidingWindow."""
    rng = np.random.default_rng(seed)
    results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="spearvm_hkv_") as tmpd:
        for n_facts in n_facts_list:
            # Generate background prose keys/values with smaller norm + orthogonal needle facts
            keys = rng.normal(0.0, 0.25, (seq_len, d_h)).astype(np.float32)
            vals = rng.normal(0.0, 0.25, (seq_len, d_h)).astype(np.float32)
            fact_positions = np.linspace(16, seq_len - 16, n_facts, dtype=int)
            fact_keys = rng.normal(0.0, 1.8, (n_facts, d_h)).astype(np.float32)
            fact_vals = rng.normal(0.0, 1.8, (n_facts, d_h)).astype(np.float32)
            for idx, fp in enumerate(fact_positions.tolist()):
                keys[fp] = fact_keys[idx]
                vals[fp] = fact_vals[idx]

            with L4ColdPager(d_h, Path(tmpd) / f"n{n_facts}", block_size=16) as pager:
                tiered_l4 = TieredAttentionKV(
                    d_h, l0_sink=8, l1_hot=48, l2_cap=max(0, hot_budget - 56), pager=pager
                )
                tiered_o1 = TieredAttentionKV(
                    d_h, l0_sink=8, l1_hot=48, l2_cap=max(0, hot_budget - 56), pager=None
                )
                tiered_l4.append(keys, vals)
                tiered_o1.append(keys, vals)
                assert tiered_l4.verify_disjointness()

                l4_hot_set = {x[0] for x in tiered_l4.l0} | {x[0] for x in tiered_l4.l1} | {x[0] for x in tiered_l4.l2}
                o1_hot_set = {x[0] for x in tiered_o1.l0} | {x[0] for x in tiered_o1.l1} | {x[0] for x in tiered_o1.l2}
                sw_set = set(range(max(0, seq_len - hot_budget), seq_len))

                hits_oracle = hits_l4 = hits_o1 = hits_sw = 0
                pruned_sum = total_blk_sum = preads_sum = opened_sum = 0
                for idx, fp in enumerate(fact_positions.tolist()):
                    q = fact_keys[idx]
                    # Full-KV oracle top-1
                    full_scores = keys @ q
                    if int(np.argmax(full_scores)) == fp:
                        hits_oracle += 1
                    # HKV-L4 certified B&B + hot union
                    l4_pos, _ls, _lk, _lv, st = pager.query_exact_topk(q, k=1, expand_lo=-1, expand_hi=4)
                    if fp in l4_hot_set or fp in set(l4_pos.tolist()):
                        hits_l4 += 1
                    pruned_sum += st.blocks_pruned
                    total_blk_sum += st.blocks_total
                    preads_sum += st.pread_calls
                    opened_sum += st.blocks_opened
                    # HKV O(1) (no L4)
                    if fp in o1_hot_set:
                        hits_o1 += 1
                    # Sliding window (same hot budget)
                    if fp in sw_set:
                        hits_sw += 1

                results.append(
                    {
                        "n_facts": int(n_facts),
                        "seq_len": int(seq_len),
                        "hot_budget": int(hot_budget),
                        "compression_x": round(float(seq_len) / float(hot_budget), 2),
                        "oracle_recall_pct": round(100.0 * hits_oracle / n_facts, 2),
                        "hkv_l4_recall_pct": round(100.0 * hits_l4 / n_facts, 2),
                        "hkv_o1_recall_pct": round(100.0 * hits_o1 / n_facts, 2),
                        "sliding_window_recall_pct": round(100.0 * hits_sw / n_facts, 2),
                        "pruned_pct": round(100.0 * pruned_sum / max(1, total_blk_sum), 2),
                        "avg_preads": round(preads_sum / float(n_facts), 2),
                        "avg_opened": round(opened_sum / float(n_facts), 2),
                    }
                )
    return {"benchmark": "spearvm_hkv_anti_saturation", "rows": results}
