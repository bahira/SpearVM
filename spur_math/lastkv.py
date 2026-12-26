"""Pure-NumPy LastKV primitives + LastKV x XENO-HKV L4 synergy benchmark.

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hkv_pager import L4ColdPager


def fused_blend_kv(
    src_k: np.ndarray,
    src_v: np.ndarray,
    loc_k: np.ndarray,
    loc_v: np.ndarray,
    alpha_logits: np.ndarray | float,
    v_scales: Optional[np.ndarray | float] = None,
    k_scales: Optional[np.ndarray | float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fused alpha-blend + per-head deep K/V scaling (fp32 math)."""
    al = np.asarray(alpha_logits, dtype=np.float64)
    a = 1.0 / (1.0 + np.exp(-np.clip(al, -60.0, 60.0)))
    sk = np.asarray(src_k, dtype=np.float64)
    sv = np.asarray(src_v, dtype=np.float64)
    lk = np.asarray(loc_k, dtype=np.float64)
    lv = np.asarray(loc_v, dtype=np.float64)
    if k_scales is not None:
        sk = sk * np.asarray(k_scales, dtype=np.float64)
    if v_scales is not None:
        sv = sv * np.asarray(v_scales, dtype=np.float64)
    return (a * sk + (1.0 - a) * lk).astype(np.float32), (a * sv + (1.0 - a) * lv).astype(np.float32)


def shared_v_online_attention(
    q: np.ndarray,                  # (T_q, D)
    old_k: Optional[np.ndarray],    # (n_old, D)
    old_v: Optional[np.ndarray],    # (n_old, D) raw unscaled final-layer V
    deep_v_scale: float,
    prev_k: Optional[np.ndarray],   # (n_prev, D)
    prev_v: Optional[np.ndarray],   # (n_prev, D)
    curr_k: np.ndarray,             # (n_curr, D)
    curr_v: np.ndarray,             # (n_curr, D)
    attn_scale: Optional[float] = None,
) -> np.ndarray:
    """Exact online-softmax merge over raw `old_v` + bottom-right causal `curr`."""
    t_q, d_h = q.shape
    scale = (1.0 / math.sqrt(float(d_h))) if attn_scale is None else float(attn_scale)
    curr_off = curr_k.shape[0] - t_q
    qf = np.asarray(q, dtype=np.float64)
    out = np.empty((t_q, d_h), dtype=np.float32)
    has_old = old_k is not None and old_k.shape[0] > 0
    has_prev = prev_k is not None and prev_k.shape[0] > 0

    for r in range(t_q):
        qr = qf[r]
        if has_old:
            s_old = (old_k.astype(np.float64) @ qr) * scale
            m_old = float(s_old.max())
            e_old = np.exp(s_old - m_old)
            l_old = float(e_old.sum())
            num_old = e_old @ old_v.astype(np.float64)
        else:
            m_old, l_old, num_old = -math.inf, 0.0, None

        ps = []
        pv = []
        if has_prev:
            ps.append((prev_k.astype(np.float64) @ qr) * scale)
            pv.append(prev_v.astype(np.float64))
        c_lim = curr_off + r + 1
        ps.append((curr_k[:c_lim].astype(np.float64) @ qr) * scale)
        pv.append(curr_v[:c_lim].astype(np.float64))
        s_loc = np.concatenate(ps, axis=0)
        v_loc = np.concatenate(pv, axis=0)
        m_loc = float(s_loc.max())
        e_loc = np.exp(s_loc - m_loc)
        l_loc = float(e_loc.sum())
        num_loc = e_loc @ v_loc

        m_all = max(m_old, m_loc)
        w_old = math.exp(m_old - m_all) if l_old > 0.0 else 0.0
        w_loc = math.exp(m_loc - m_all)
        denom = w_old * l_old + w_loc * l_loc
        if num_old is not None:
            out[r] = (((w_old * float(deep_v_scale)) * num_old + w_loc * num_loc) / denom).astype(np.float32)
        else:
            out[r] = ((w_loc * num_loc) / denom).astype(np.float32)
    return out


@dataclass
class LastKVCache:
    """Shared final-layer history + bounded 2-chunk per-layer ring."""

    num_layers: int
    chunk_size: int
    seen_tokens: int = 0
    deep: Optional[Tuple[np.ndarray, np.ndarray]] = None
    previous: List[Optional[Tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
    current: List[Optional[Tuple[np.ndarray, np.ndarray]]] = field(default_factory=list)
    l4_pager: Optional[L4ColdPager] = None
    offloaded_tokens: int = 0

    def __post_init__(self) -> None:
        if not self.previous:
            self.previous = [None] * self.num_layers
        if not self.current:
            self.current = [None] * self.num_layers

    def append_layer(self, layer_idx: int, k: np.ndarray, v: np.ndarray) -> None:
        cur = self.current[layer_idx]
        if cur is None:
            self.current[layer_idx] = (k.copy(), v.copy())
        else:
            self.current[layer_idx] = (
                np.concatenate([cur[0], k], axis=0),
                np.concatenate([cur[1], v], axis=0),
            )

    def commit_chunk(self) -> None:
        last_kv = self.current[-1]
        if last_kv is None:
            raise ValueError("Cannot commit empty chunk")
        if self.deep is None:
            self.deep = (last_kv[0].copy(), last_kv[1].copy())
        else:
            self.deep = (
                np.concatenate([self.deep[0], last_kv[0]], axis=0),
                np.concatenate([self.deep[1], last_kv[1]], axis=0),
            )
        if self.l4_pager is not None:
            dk, dv = self.deep
            old_len = dk.shape[0] - self.chunk_size
            if old_len > 0:
                pos = np.arange(self.offloaded_tokens, self.offloaded_tokens + old_len, dtype=np.int32)
                self.l4_pager.append(dk[:old_len], dv[:old_len], pos)
                self.offloaded_tokens += old_len
                self.deep = (dk[old_len:].copy(), dv[old_len:].copy())
        self.previous = list(self.current)
        self.current = [None] * self.num_layers
        self.seen_tokens += self.chunk_size


def run_lastkv_hkv_synergy_benchmark(
    context_lengths: Sequence[int] = (8192, 32768, 131072, 262144),
    n_layers: int = 32,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    chunk_size: int = 1024,
    elem_bytes: int = 2,
) -> Dict[str, Any]:
    """Analytical + live L=8 disk synergy benchmark: Standard vs LastKV vs HKV-L4 vs LastKVxHKV-L4."""
    bptl = 2 * n_kv_heads * head_dim * elem_bytes
    rows: List[Dict[str, Any]] = []
    for ctx in context_lengths:
        full_mib = (bptl * n_layers * ctx) / (1024.0 * 1024.0)
        hot_ring_mib = (bptl * n_layers * min(ctx, 2 * chunk_size)) / (1024.0 * 1024.0)
        old_toks = max(0, ctx - chunk_size)
        lastkv_cold_mib = (bptl * old_toks) / (1024.0 * 1024.0)
        lastkv_total_mib = hot_ring_mib + lastkv_cold_mib
        # int8 L4 disk (~1 byte/elem + 4B scale per row)
        int8_bptl = 2 * n_kv_heads * (head_dim + 4)
        per_layer_l4_disk_mib = (int8_bptl * n_layers * old_toks) / (1024.0 * 1024.0)
        lastkv_l4_disk_mib = (int8_bptl * old_toks) / (1024.0 * 1024.0)
        rows.append(
            {
                "ctx_tokens": int(ctx),
                "standard_full_kv_mib": round(full_mib, 2),
                "lastkv_ram_total_mib": round(lastkv_total_mib, 2),
                "lastkv_ram_ratio_x": round(full_mib / max(1e-9, lastkv_total_mib), 2),
                "hkv_per_layer_l4_disk_mib": round(per_layer_l4_disk_mib, 2),
                "lastkv_x_hkv_l4_hot_ram_mib": round(hot_ring_mib, 2),
                "lastkv_x_hkv_l4_disk_mib": round(lastkv_l4_disk_mib, 2),
                "cold_disk_savings_x": round(per_layer_l4_disk_mib / max(1e-9, lastkv_l4_disk_mib), 2),
            }
        )

    # Live measured L=8 disk savings & shared_v numerical error
    rng = np.random.default_rng(42)
    live_l, live_t, live_d = 8, 256, 64
    keys = rng.normal(0.0, 1.0, (live_l, live_t, live_d)).astype(np.float32)
    vals = rng.normal(0.0, 1.0, (live_l, live_t, live_d)).astype(np.float32)
    with tempfile.TemporaryDirectory(prefix="spearvm_lastkv_") as tmpd:
        # Per-layer L4: store all L layers
        per_layer_bytes = 0
        for li in range(live_l):
            with L4ColdPager(live_d, Path(tmpd) / f"pl_{li}", block_size=16, unlink_on_close=False) as p:
                p.append(keys[li], vals[li], np.arange(live_t, dtype=np.int32))
                per_layer_bytes += p.blk_path.stat().st_size
        # LastKV x L4: store ONLY final layer
        with L4ColdPager(live_d, Path(tmpd) / "lkv_shared", block_size=16, unlink_on_close=False) as p:
            p.append(keys[-1], vals[-1], np.arange(live_t, dtype=np.int32))
            lastkv_bytes = p.blk_path.stat().st_size

    # shared_v numerical parity check
    q = rng.normal(0.0, 1.0, (8, live_d)).astype(np.float32)
    dvs = 0.27
    out_sv = shared_v_online_attention(q, keys[-1, :128], vals[-1, :128], dvs, keys[0, 128:160], vals[0, 128:160], keys[0, 160:180], vals[0, 160:180])
    fk = np.concatenate([keys[-1, :128], keys[0, 128:160], keys[0, 160:180]], axis=0).astype(np.float64)
    fv = np.concatenate([vals[-1, :128] * dvs, vals[0, 128:160], vals[0, 160:180]], axis=0).astype(np.float64)
    sc = (q.astype(np.float64) @ fk.T) / math.sqrt(float(live_d))
    qpos = np.arange(8)[:, None] + (fk.shape[0] - 8)
    sc = np.where(np.arange(fk.shape[0])[None, :] <= qpos, sc, -np.inf)
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc); pr /= pr.sum(axis=-1, keepdims=True)
    out_ref = (pr @ fv).astype(np.float32)
    max_err = float(np.max(np.abs(out_sv - out_ref)))

    return {
        "benchmark": "lastkv_x_hkv_synergy",
        "rows": rows,
        "live_l8_per_layer_disk_bytes": int(per_layer_bytes),
        "live_l8_lastkv_disk_bytes": int(lastkv_bytes),
        "live_l8_disk_savings_x": round(float(per_layer_bytes) / float(lastkv_bytes), 2),
        "shared_v_max_abs_err": max_err,
    }
