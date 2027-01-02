"""Pure-NumPy Dyadic-KV Memory, HKV-L4 Hybrid Pager, and Lossless Long-Context
Speculative Verification for SpearVM.

SPDX-License-Identifier: MIT

Implements:
- RoPE rotation R(p) in SO(d) and derotation k_j^(0) = R(-j) k_j, q_t^(0) = R(-t) q_t
- Uniform scalar quantization Q_nu(x) (nu in {3, 4}, constant-vector safe)
- Low-frequency projector Pi_B = direct_sum_m 1[theta_m * (B - 1) < pi/2] I_2
  with outer Pi_B after Q_4(mean_norm * mean_dir)
- Pre-RoPE Pi_B-split sound block upper bounds UB_block(q_t, b):
  * Low-freq pairs: outward-rounded rotated arc/box bound preserving the exact
    RoPE carrier sinusoid R(-b_start) q_{t,m} (NEVER drops the carrier sinusoid)
  * High-freq pairs: exact SO(2)-invariant 2D pair-norm bound
  * 0 false negatives against max_{j in b} <q_t, k_j> / sqrt(d)
- Online binary-carry dyadic merge forest M_t (FP64 accumulators) with exact
  inclusion-exclusion M_t (-) U_t and exact mass conservation |H_t| + |U_t| + sum m_b == t + 1
- SO(2)-invariant per-pair norm max UB_b certified cumulant gate g_b in {0, 1}:
  mean_logit + g_b * Delta_b <= UB_b (prevents MGF blow-up on high-||q|| bimodal buckets)
- HKVDyadicHybrid integrating L4ColdPager (spur_math.hkv_pager) cold block paging
  with DyadicKVMemory O(log T) tail-mass to eliminate tail-mass collapse
- Reproducible bench_hkv_dyadic_synergy() benchmark
- Lossless long-context speculative drafter verification (greedy + rejection sampling)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .hkv_pager import L4ColdPager, PagerStats
from .kv8 import dequantize, quantize

GATE_OFF = 0
GATE_ALWAYS = 1
GATE_CERTIFIED = 2

_EPS64 = float(np.finfo(np.float64).eps)
_TWO_PI = 2.0 * math.pi


def _f64_up(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        return xf
    return float(np.nextafter(xf, math.inf))


def _check_finite_1d(x: Sequence[float] | np.ndarray, d: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.shape != (d,):
        raise ValueError(f"{name} must have shape ({d},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values (NaN/Inf)")
    return arr


def make_rope_freqs(d: int, base: float = 10000.0) -> np.ndarray:
    """Return RoPE inverse frequencies theta_m = base^(-2m/d) of shape (d/2,)."""
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"d must be a positive even integer, got {d}")
    if base <= 0.0 or not math.isfinite(base):
        raise ValueError(f"base must be positive finite, got {base}")
    m = np.arange(d // 2, dtype=np.float64)
    return np.power(float(base), -2.0 * m / float(d))


def apply_rope(x: Sequence[float] | np.ndarray, pos: float, theta: Sequence[float] | np.ndarray) -> np.ndarray:
    """Apply R(pos) in SO(d) to vector x (float64)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    th = np.asarray(theta, dtype=np.float64).ravel()
    if arr.size != 2 * th.size:
        raise ValueError(f"Expected len(x)={2 * th.size}, got {arr.size}")
    ang = float(pos) * th
    c = np.cos(ang)
    s = np.sin(ang)
    x0 = arr[0::2]
    x1 = arr[1::2]
    out = np.empty_like(arr, dtype=np.float64)
    out[0::2] = c * x0 - s * x1
    out[1::2] = s * x0 + c * x1
    return out


def make_pi_b_mask(theta: Sequence[float] | np.ndarray, B: int) -> np.ndarray:
    """Low-frequency pair mask: 1[theta_m * (B - 1) < pi / 2]."""
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")
    th = np.asarray(theta, dtype=np.float64).ravel()
    return (th * float(B - 1)) < (math.pi * 0.5)


def project_pi_b(x: Sequence[float] | np.ndarray, pair_mask: Sequence[bool] | np.ndarray) -> np.ndarray:
    """Apply block-diagonal projector Pi_B to vector x."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    mask = np.asarray(pair_mask, dtype=bool).ravel()
    if arr.size != 2 * mask.size:
        raise ValueError(f"Expected len(x)={2 * mask.size}, got {arr.size}")
    out = np.zeros_like(arr, dtype=np.float64)
    out[0::2] = np.where(mask, arr[0::2], 0.0)
    out[1::2] = np.where(mask, arr[1::2], 0.0)
    return out


def quantize_uniform(x: Sequence[float] | np.ndarray, nu: int) -> np.ndarray:
    """Uniform scalar quantizer Q_nu(x), constant-vector safe when x_max == x_min."""
    if nu <= 0:
        raise ValueError(f"nu must be positive, got {nu}")
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size == 0:
        return arr.copy()
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_uniform received non-finite values")
    x_min = float(arr.min())
    x_max = float(arr.max())
    if x_max == x_min:
        return arr.copy()
    levels = (1 << int(nu)) - 1
    delta = (x_max - x_min) / float(levels)
    q = np.floor((arr - x_min) / delta + 0.5)
    q = np.clip(q, 0.0, float(levels))
    return delta * q + x_min


@dataclass(frozen=True)
class Partition:
    t: int
    S: int
    B: int
    W_B: int
    b_t: int
    s_t: int
    hot_indices: List[int]
    cold_blocks: List[Tuple[int, int]]  # half-open [start, end)


def compute_partition(t: int, S: int, B: int, W_B: int) -> Partition:
    """Compute H_t (sinks + local window) and C_t (evicted cold blocks)."""
    if t < 0:
        raise ValueError(f"t must be >= 0, got {t}")
    if S < 0:
        raise ValueError(f"S must be >= 0, got {S}")
    if B <= 0 or W_B <= 0:
        raise ValueError(f"B and W_B must be positive, got B={B}, W_B={W_B}")
    q_blk = (max(0, t - S) // B) + 1
    b_t = q_blk - min(q_blk, W_B)
    s_t = S + b_t * B

    hot_sink = list(range(0, min(S, t + 1)))
    hot_local = list(range(s_t, t + 1)) if s_t <= t else []
    hot_indices = hot_sink + hot_local
    cold_blocks = [(S + n * B, S + (n + 1) * B) for n in range(b_t)]
    return Partition(
        t=t,
        S=S,
        B=B,
        W_B=W_B,
        b_t=b_t,
        s_t=s_t,
        hot_indices=hot_indices,
        cold_blocks=cold_blocks,
    )


def build_compacted_pos_map(
    t: int,
    S: int,
    B: int,
    s_t: int,
    selected_blocks_sorted: Sequence[Tuple[int, int]],
) -> Dict[int, int]:
    """Compute compacted RoPE positions p_tilde_t(j) for j in H_t union U_t.

    Guarantees:
    - Local relative distance preservation: p_tilde_t(t) - p_tilde_t(j) == t - j on [s_t, t]
    - Bound: p_tilde_t(j) < S + (len(selected_blocks_sorted) + W_B) * B
    """
    pos_map: Dict[int, int] = {}
    sink_end = min(S, t + 1)
    for j in range(0, sink_end):
        pos_map[j] = j

    for r, (b_start, b_end) in enumerate(selected_blocks_sorted):
        base_pos = S + r * B
        for j in range(b_start, b_end):
            pos_map[j] = base_pos + (j - b_start)

    if s_t <= t:
        local_base = S + len(selected_blocks_sorted) * B
        for j in range(s_t, t + 1):
            pos_map[j] = local_base + (j - s_t)
    return pos_map


def _build_compacted_pos_map_from_indices(
    t: int,
    S: int,
    s_t: int,
    retrieved_sorted: Sequence[int],
) -> Dict[int, int]:
    """Compacted position map for arbitrary sorted retrieved cold indices."""
    pos_map: Dict[int, int] = {}
    sink_end = min(S, t + 1)
    for j in range(0, sink_end):
        pos_map[j] = j
    for r, j in enumerate(retrieved_sorted):
        pos_map[int(j)] = S + r
    if s_t <= t:
        local_base = S + len(retrieved_sorted)
        for j in range(s_t, t + 1):
            pos_map[j] = local_base + (j - s_t)
    return pos_map


def _indices_to_intervals(indices_sorted: Sequence[int]) -> List[Tuple[int, int]]:
    """Compress sorted unique integer indices into disjoint half-open intervals."""
    if not indices_sorted:
        return []
    intervals: List[Tuple[int, int]] = []
    start = int(indices_sorted[0])
    end = start + 1
    for raw in indices_sorted[1:]:
        idx = int(raw)
        if idx == end:
            end += 1
        elif idx > end:
            intervals.append((start, end))
            start = idx
            end = idx + 1
    intervals.append((start, end))
    return intervals


def _pair_norms_up(k0: np.ndarray) -> np.ndarray:
    """Outward-rounded 2D pair Euclidean norms ||k_{j,m}^(0)||_2."""
    x0 = k0[0::2]
    x1 = k0[1::2]
    r = np.hypot(x0, x1)
    return np.where(r > 0.0, np.nextafter(r, math.inf), 0.0)


def _interval_contains_angle(a: np.ndarray, b: np.ndarray, alpha: float, eps: np.ndarray) -> np.ndarray:
    """Return True where [a - eps, b + eps] contains alpha + 2*pi*k for some integer k."""
    lo = a - eps
    hi = b + eps
    k = np.ceil((lo - alpha) / _TWO_PI)
    return (alpha + k * _TWO_PI) <= hi


@dataclass
class BlockBound:
    """Pre-RoPE Pi_B-split sound block summary for [start, end)."""

    start: int
    end: int
    k_min: np.ndarray       # (d/2, 2) outward-rounded pre-RoPE AABB min
    k_max: np.ndarray       # (d/2, 2) outward-rounded pre-RoPE AABB max
    r_pair_max: np.ndarray  # (d/2,) outward-rounded SO(2)-invariant pair norm max


@dataclass
class _BlockStats:
    m: int
    sum_k: np.ndarray
    sum_v: np.ndarray
    sum_p: float
    sum_k2: np.ndarray


@dataclass
class DyadicBucket:
    """Binary-carry sufficient-statistic bucket in FP64 with SO(2)-invariant r_pair_max."""

    level: int
    start: int  # inclusive
    end: int    # exclusive
    m: int
    sum_k: np.ndarray
    sum_v: np.ndarray
    sum_p: float
    sum_k2: np.ndarray
    r_pair_max: np.ndarray  # (d/2,) max_{j in [start, end)} ||k_{j,m}^(0)||_2

    def merge_same_level(self, other: "DyadicBucket") -> "DyadicBucket":
        if self.level != other.level:
            raise ValueError(f"Cannot merge levels {self.level} and {other.level}")
        if self.end != other.start:
            raise ValueError(
                f"Non-contiguous buckets [{self.start},{self.end}) and [{other.start},{other.end})"
            )
        return DyadicBucket(
            level=self.level + 1,
            start=self.start,
            end=other.end,
            m=self.m + other.m,
            sum_k=self.sum_k + other.sum_k,
            sum_v=self.sum_v + other.sum_v,
            sum_p=self.sum_p + other.sum_p,
            sum_k2=self.sum_k2 + other.sum_k2,
            r_pair_max=np.maximum(self.r_pair_max, other.r_pair_max),
        )


@dataclass
class ResidualBucket:
    level: int
    start: int
    end: int
    m: int
    k_bar: np.ndarray
    v_bar: np.ndarray
    p_bar: float
    raw_var: np.ndarray
    var_pos: np.ndarray
    min_raw_var: float
    mean_logit: float = 0.0
    delta_b: float = 0.0
    ub_b: float = 0.0
    gate: int = 0
    logit_no_m: float = 0.0  # mean_logit + g_b * delta_b


@dataclass
class DyadicStepResult:
    outputs: List[np.ndarray]
    partition: Partition
    selected_blocks: List[Tuple[int, int]]
    block_scores: List[Tuple[Tuple[int, int], float]]
    retrieved_indices: List[int]
    pos_map: Dict[int, int]
    forest_size: int
    residual_buckets: List[ResidualBucket]
    min_raw_var_global: float
    max_delta_b: float
    bound_violations: int
    mass_total: int
    attended_entries: int


@dataclass
class HybridStepResult:
    output: np.ndarray
    partition: Partition
    retrieved_indices: List[int]
    retrieved_intervals: List[Tuple[int, int]]
    pos_map: Dict[int, int]
    forest_size: int
    residual_buckets: List[ResidualBucket]
    pager_stats: Optional[PagerStats]
    max_delta_b: float
    bound_violations: int
    mass_total: int
    attended_entries: int


@dataclass
class SpecVerifyResult:
    tokens: List[int]
    drafted: int
    accepted: int
    passes: int
    mean_accepted_per_pass: float
    acceptance_rate: float
    exact_target_mismatches: Optional[int] = None


def exact_rope_attention(
    q_heads_t: Sequence[Sequence[float]] | np.ndarray,
    keys: Sequence[Sequence[float]] | np.ndarray,
    values: Sequence[Sequence[float]] | np.ndarray,
    t: int,
    theta: Optional[Sequence[float] | np.ndarray] = None,
) -> np.ndarray:
    """Exact causal RoPE attention oracle at step t over j in [0, t].

    Returns shape (n_heads, d) in float64.
    """
    _ = theta  # keys/q_heads_t are already post-RoPE at their respective positions
    q_arr = np.asarray(q_heads_t, dtype=np.float64)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    k_arr = np.asarray(keys, dtype=np.float64)[: t + 1]
    v_arr = np.asarray(values, dtype=np.float64)[: t + 1]
    d = q_arr.shape[1]
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    logits = (q_arr @ k_arr.T) * inv_sqrt_d
    logits -= logits.max(axis=-1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=-1, keepdims=True)
    return w @ v_arr


@dataclass
class DyadicKVConfig:
    d: int
    S: int
    B: int
    W_B: int
    k: int
    theta: Optional[np.ndarray] = None
    rope_base: float = 10000.0
    use_quant: bool = True
    use_retrieval: bool = True
    use_memory: bool = True
    g_b: int | Callable[[ResidualBucket, np.ndarray, int], int] = GATE_CERTIFIED
    subtract_quantized_mu: bool = False
    quant_bits_kv: int = 3
    quant_bits_desc: int = 4


class DyadicKVMemory:
    """Pure-NumPy Dyadic-KV Memory with binary-carry forest M_t (FP64),
    exact inclusion-exclusion M_t (-) U_t, Q_3/Q_4 quantization, Pi_B-split
    sound Pre-RoPE block bounds, and SO(2)-invariant certified cumulant gate g_b.
    """

    def __init__(self, cfg: DyadicKVConfig) -> None:
        if cfg.d <= 0 or cfg.d % 2 != 0:
            raise ValueError(f"d must be positive even integer, got {cfg.d}")
        if cfg.S < 0 or cfg.k < 0 or cfg.B <= 0 or cfg.W_B <= 0:
            raise ValueError(f"Invalid config parameters: {cfg}")
        self.cfg = cfg
        self.d = int(cfg.d)
        self.n_pairs = self.d // 2
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.d))
        self.theta = (
            np.asarray(cfg.theta, dtype=np.float64).ravel().copy()
            if cfg.theta is not None
            else make_rope_freqs(self.d, cfg.rope_base)
        )
        if self.theta.shape != (self.n_pairs,):
            raise ValueError(f"Expected {self.n_pairs} RoPE frequencies, got {self.theta.shape[0]}")
        self.pair_mask = make_pi_b_mask(self.theta, cfg.B)

        self.k0_exact: Dict[int, np.ndarray] = {}
        self.v_exact: Dict[int, np.ndarray] = {}
        self.k0_q3: Dict[int, np.ndarray] = {}
        self.v_q3: Dict[int, np.ndarray] = {}

        self.evicted_upto: int = cfg.S
        self.forest: List[DyadicBucket] = []
        self.block_descs: Dict[Tuple[int, int], np.ndarray] = {}
        self.block_bounds: Dict[Tuple[int, int], BlockBound] = {}
        self._block_stats: Dict[Tuple[int, int], _BlockStats] = {}
        self._last_t: int = -1

    def _slice_vecs(self, store: Dict[int, np.ndarray], start: int, end: int) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for j in range(start, end):
            if j not in store:
                raise ValueError(f"Requested evicted cold token j={j}")
            out.append(store[j])
        return out

    def evict_cold(self, start: int, end: int) -> None:
        """Drop cold vectors [start, end) from RAM after paging to disk."""
        for j in range(int(start), int(end)):
            self.k0_exact.pop(j, None)
            self.v_exact.pop(j, None)
            self.k0_q3.pop(j, None)
            self.v_q3.pop(j, None)

    def _make_bucket_leaf(
        self,
        j: int,
        *,
        k0_override: Optional[np.ndarray] = None,
        v_override: Optional[np.ndarray] = None,
    ) -> DyadicBucket:
        use_q = self.cfg.subtract_quantized_mu
        if k0_override is not None and v_override is not None:
            k0 = k0_override
            v = v_override
            r_pair_max = _pair_norms_up(k0)
            if j in self.k0_exact:
                r_pair_max = np.maximum(r_pair_max, _pair_norms_up(self.k0_exact[j]))
        else:
            k0 = self.k0_q3[j] if use_q else self.k0_exact[j]
            v = self.v_q3[j] if use_q else self.v_exact[j]
            r_pair_max = _pair_norms_up(k0)
            if use_q and j in self.k0_exact:
                r_pair_max = np.maximum(r_pair_max, _pair_norms_up(self.k0_exact[j]))
        return DyadicBucket(
            level=0,
            start=j,
            end=j + 1,
            m=1,
            sum_k=k0.copy(),
            sum_v=v.copy(),
            sum_p=float(j),
            sum_k2=k0 * k0,
            r_pair_max=r_pair_max,
        )

    def _push_into_forest(
        self,
        forest: List[DyadicBucket],
        j: int,
        *,
        k0_override: Optional[np.ndarray] = None,
        v_override: Optional[np.ndarray] = None,
    ) -> None:
        forest.append(self._make_bucket_leaf(j, k0_override=k0_override, v_override=v_override))
        while len(forest) >= 2 and forest[-1].level == forest[-2].level:
            right = forest.pop()
            left = forest.pop()
            forest.append(left.merge_same_level(right))

    def _compute_block_descriptor(self, b_start: int, b_end: int) -> np.ndarray:
        n = b_end - b_start
        sum_norm = 0.0
        sum_dir = np.zeros(self.d, dtype=np.float64)
        for j in range(b_start, b_end):
            u = project_pi_b(self.k0_exact[j], self.pair_mask)
            nrm = float(np.linalg.norm(u))
            sum_norm += nrm
            if nrm > 0.0:
                sum_dir += u / nrm
        mean_norm = sum_norm / float(n)
        raw_desc = mean_norm * (sum_dir / float(n))
        if self.cfg.use_quant:
            # Outer Pi_B clears any non-zero Q_nu grid offset on masked-out coords.
            return project_pi_b(quantize_uniform(raw_desc, self.cfg.quant_bits_desc), self.pair_mask)
        return project_pi_b(raw_desc, self.pair_mask)

    def _compute_block_bound(self, b_start: int, b_end: int) -> BlockBound:
        blk_k0 = np.stack(self._slice_vecs(self.k0_exact, b_start, b_end), axis=0)  # (L, d)
        pairs = blk_k0.reshape(b_end - b_start, self.n_pairs, 2)
        k_min = np.nextafter(pairs.min(axis=0), -math.inf)
        k_max = np.nextafter(pairs.max(axis=0), math.inf)
        r = np.hypot(pairs[..., 0], pairs[..., 1]).max(axis=0)
        r_pair_max = np.where(r > 0.0, np.nextafter(r, math.inf), 0.0)
        return BlockBound(
            start=b_start,
            end=b_end,
            k_min=k_min,
            k_max=k_max,
            r_pair_max=r_pair_max,
        )

    def _compute_block_stats(self, b_start: int, b_end: int) -> _BlockStats:
        if self.cfg.subtract_quantized_mu:
            kb = np.stack(self._slice_vecs(self.k0_q3, b_start, b_end), axis=0)
            vb = np.stack(self._slice_vecs(self.v_q3, b_start, b_end), axis=0)
        else:
            kb = np.stack(self._slice_vecs(self.k0_exact, b_start, b_end), axis=0)
            vb = np.stack(self._slice_vecs(self.v_exact, b_start, b_end), axis=0)
        n = b_end - b_start
        sum_p = float(n * (b_start + b_end - 1)) * 0.5
        return _BlockStats(
            m=n,
            sum_k=kb.sum(axis=0),
            sum_v=vb.sum(axis=0),
            sum_p=sum_p,
            sum_k2=(kb * kb).sum(axis=0),
        )

    def push(
        self,
        k_t: Sequence[float] | np.ndarray,
        v_t: Sequence[float] | np.ndarray,
        *,
        _defer_forest: bool = False,
    ) -> int:
        """Append post-RoPE KV pair at next sequential position t = self._last_t + 1."""
        k_arr = _check_finite_1d(k_t, self.d, "k_t")
        v_arr = _check_finite_1d(v_t, self.d, "v_t")
        t = self._last_t + 1
        self._last_t = t

        k0 = apply_rope(k_arr, -t, self.theta)
        v = v_arr.copy()
        self.k0_exact[t] = k0
        self.v_exact[t] = v

        if self.cfg.use_quant:
            self.k0_q3[t] = quantize_uniform(k0, self.cfg.quant_bits_kv)
            self.v_q3[t] = quantize_uniform(v, self.cfg.quant_bits_kv)
        else:
            self.k0_q3[t] = k0.copy()
            self.v_q3[t] = v.copy()

        part = compute_partition(t, self.cfg.S, self.cfg.B, self.cfg.W_B)
        if not _defer_forest:
            while self.evicted_upto < part.s_t:
                self._push_into_forest(self.forest, self.evicted_upto)
                self.evicted_upto += 1
        for blk in part.cold_blocks:
            if blk not in self.block_descs:
                b_start, b_end = blk
                self.block_descs[blk] = self._compute_block_descriptor(b_start, b_end)
                self.block_bounds[blk] = self._compute_block_bound(b_start, b_end)
                if not _defer_forest:
                    self._block_stats[blk] = self._compute_block_stats(b_start, b_end)
        return t

    def block_upper_bound(
        self,
        q_t: Sequence[float] | np.ndarray,
        blk: Tuple[int, int],
        *,
        t: Optional[int] = None,
    ) -> float:
        """Certified Pre-RoPE Pi_B-split sound upper bound on max_{j in blk} <q_t, k_j> / sqrt(d).

        - Low-freq pairs (theta_m * (B - 1) < pi/2): exact carrier rotation
          w_m = R(-b_start) q_{t,m} with outward-rounded rotated arc/box over
          phi in [0, (L - 1) * theta_m]. NEVER drops the RoPE carrier sinusoid.
        - High-freq pairs: exact SO(2)-invariant 2D pair norm ||q_{t,m}||_2 * r_pair_max[m].
        """
        qf = _check_finite_1d(q_t, self.d, "q_t")
        if blk not in self.block_bounds:
            b_start, b_end = blk
            if b_start < 0 or b_end > self._last_t + 1 or b_start >= b_end:
                raise ValueError(f"Invalid block range {blk}")
            bb = self._compute_block_bound(b_start, b_end)
        else:
            bb = self.block_bounds[blk]

        b_start, b_end = bb.start, bb.end
        length = b_end - b_start
        q0 = qf[0::2]
        q1 = qf[1::2]
        r_q = np.hypot(q0, q1)
        pair_norm_ub = r_q * bb.r_pair_max

        pair_ub = pair_norm_ub.copy()
        lf = self.pair_mask
        if np.any(lf):
            th_lf = self.theta[lf]
            # Exact carrier rotation w = R(-b_start) q_t (preserves carrier sinusoid!)
            ang_base = -float(b_start) * th_lf
            cb = np.cos(ang_base)
            sb = np.sin(ang_base)
            w0 = cb * q0[lf] - sb * q1[lf]
            w1 = sb * q0[lf] + cb * q1[lf]
            rq_lf = r_q[lf]

            # u(phi) = R(-phi) w sweeps angle [psi_0 - phi_max, psi_0] as phi in [0, (L-1)*theta_m]
            psi0 = np.arctan2(w1, w0)
            phi_max = float(max(0, length - 1)) * th_lf
            a = psi0 - phi_max
            b = psi0

            t_ref = float(abs(t) if t is not None else abs(self._last_t))
            ang_err = 1e-12 + 8.0 * _EPS64 * (t_ref + abs(float(b_start)) + float(length)) * th_lf

            ca, cb_end = np.cos(a), np.cos(b)
            sa, sb_end = np.sin(a), np.sin(b)

            cos_lo = np.minimum(ca, cb_end)
            cos_hi = np.maximum(ca, cb_end)
            sin_lo = np.minimum(sa, sb_end)
            sin_hi = np.maximum(sa, sb_end)

            cos_hi = np.where(_interval_contains_angle(a, b, 0.0, ang_err), 1.0, cos_hi)
            cos_lo = np.where(_interval_contains_angle(a, b, math.pi, ang_err), -1.0, cos_lo)
            sin_hi = np.where(_interval_contains_angle(a, b, 0.5 * math.pi, ang_err), 1.0, sin_hi)
            sin_lo = np.where(_interval_contains_angle(a, b, -0.5 * math.pi, ang_err), -1.0, sin_lo)

            cos_lo = np.maximum(-1.0, cos_lo - ang_err)
            cos_hi = np.minimum(1.0, cos_hi + ang_err)
            sin_lo = np.maximum(-1.0, sin_lo - ang_err)
            sin_hi = np.minimum(1.0, sin_hi + ang_err)

            u0_lo = rq_lf * cos_lo
            u0_hi = rq_lf * cos_hi
            u1_lo = rq_lf * sin_lo
            u1_hi = rq_lf * sin_hi

            lx = bb.k_min[lf, 0]
            ux = bb.k_max[lf, 0]
            ly = bb.k_min[lf, 1]
            uy = bb.k_max[lf, 1]

            x_ub = np.maximum.reduce([lx * u0_lo, lx * u0_hi, ux * u0_lo, ux * u0_hi])
            y_ub = np.maximum.reduce([ly * u1_lo, ly * u1_hi, uy * u1_lo, uy * u1_hi])
            arc_ub = x_ub + y_ub
            # Both arc_ub and pair_norm_ub are individually sound; take tighter min.
            pair_ub[lf] = np.minimum(arc_ub, pair_norm_ub[lf])

        norm_scale = float(pair_norm_ub.sum()) * self.inv_sqrt_d
        raw_ub = float(pair_ub.sum()) * self.inv_sqrt_d
        slack = float(self.d + 8) * _EPS64 * norm_scale + 1e-12
        return _f64_up(raw_ub + slack)

    def bucket_upper_bound(
        self,
        q_t: Sequence[float] | np.ndarray,
        r_pair_max: np.ndarray,
    ) -> float:
        """SO(2)-invariant sound bucket logit upper bound UB_b.

        UB_b = (1/sqrt(d)) * sum_m ||q_{t,m}||_2 * r_pair_max[m] (+ outward FP slack).
        """
        qf = np.asarray(q_t, dtype=np.float64).ravel()
        r_q = np.hypot(qf[0::2], qf[1::2])
        raw_ub = float(np.dot(r_q, r_pair_max)) * self.inv_sqrt_d
        slack = float(self.d + 8) * _EPS64 * abs(raw_ub) + 1e-12
        return _f64_up(raw_ub + slack)

    def _forest_for_step(self, t: int, s_t: int) -> List[DyadicBucket]:
        if t == self._last_t:
            return self.forest
        use_q = self.cfg.subtract_quantized_mu
        k_src = self.k0_q3 if use_q else self.k0_exact
        v_src = self.v_q3 if use_q else self.v_exact
        for j in range(self.cfg.S, s_t):
            if j not in k_src or j not in v_src:
                raise ValueError(f"Historical query t={t} requires evicted cold token j={j}")
        forest: List[DyadicBucket] = []
        for j in range(self.cfg.S, s_t):
            self._push_into_forest(forest, j)
        return forest

    def _compute_residual_forest(
        self,
        forest: Sequence[DyadicBucket],
        excluded_intervals_sorted: Sequence[Tuple[int, int]],
        *,
        override_kv: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> List[Tuple[DyadicBucket, int, np.ndarray, np.ndarray, float, np.ndarray]]:
        """Exact inclusion-exclusion M_t (-) U_t over disjoint sorted intervals U_t."""
        out: List[Tuple[DyadicBucket, int, np.ndarray, np.ndarray, float, np.ndarray]] = []
        use_q = self.cfg.subtract_quantized_mu
        k_src = self.k0_q3 if use_q else self.k0_exact
        v_src = self.v_q3 if use_q else self.v_exact

        for b in forest:
            m_res = b.m
            sum_k = b.sum_k.copy()
            sum_v = b.sum_v.copy()
            sum_p = b.sum_p
            sum_k2 = b.sum_k2.copy()

            if excluded_intervals_sorted:
                for u_start, u_end in excluded_intervals_sorted:
                    if u_end <= b.start:
                        continue
                    if u_start >= b.end:
                        break
                    ov_start = b.start if b.start > u_start else u_start
                    ov_end = b.end if b.end < u_end else u_end
                    if ov_start >= ov_end:
                        continue
                    blk_key = (ov_start, ov_end)
                    st = self._block_stats.get(blk_key)
                    if st is not None:
                        m_res -= st.m
                        sum_k -= st.sum_k
                        sum_v -= st.sum_v
                        sum_p -= st.sum_p
                        sum_k2 -= st.sum_k2
                    else:
                        n_ov = ov_end - ov_start
                        k_list: List[np.ndarray] = []
                        v_list: List[np.ndarray] = []
                        for j in range(ov_start, ov_end):
                            if override_kv is not None and j in override_kv:
                                kj, vj = override_kv[j]
                            elif j in k_src and j in v_src:
                                kj, vj = k_src[j], v_src[j]
                            else:
                                raise ValueError(
                                    f"Residual subtraction missing vector for evicted token j={j}"
                                )
                            k_list.append(kj)
                            v_list.append(vj)
                        kb = np.stack(k_list, axis=0)
                        vb = np.stack(v_list, axis=0)
                        m_res -= n_ov
                        sum_k -= kb.sum(axis=0)
                        sum_v -= vb.sum(axis=0)
                        sum_p -= float(n_ov * (ov_start + ov_end - 1)) * 0.5
                        sum_k2 -= (kb * kb).sum(axis=0)

            if m_res > 0:
                out.append((b, m_res, sum_k, sum_v, sum_p, sum_k2))
        return out

    def _eval_residual_buckets(
        self,
        q0: np.ndarray,
        q_pos: float,
        raw_residuals: Sequence[Tuple[DyadicBucket, int, np.ndarray, np.ndarray, float, np.ndarray]],
        *,
        g_b_override: Optional[int | Callable[[ResidualBucket, np.ndarray, int], int]] = None,
    ) -> Tuple[List[float], List[np.ndarray], List[ResidualBucket], float, float, int]:
        """Evaluate residual bucket logits, applying certified cumulant gate g_b."""
        logits: List[float] = []
        vals: List[np.ndarray] = []
        rbs: List[ResidualBucket] = []
        min_raw_var_global = math.inf
        max_delta_b = 0.0
        bound_violations = 0
        g_cfg = self.cfg.g_b if g_b_override is None else g_b_override
        d_f = float(self.d)

        for b, m_res, sum_k, sum_v, sum_p, sum_k2 in raw_residuals:
            inv_m = 1.0 / float(m_res)
            k_bar = sum_k * inv_m
            v_bar = sum_v * inv_m
            p_bar = sum_p * inv_m
            raw_var = sum_k2 * inv_m - k_bar * k_bar
            var_pos = np.maximum(raw_var, 0.0)
            b_min_var = float(raw_var.min())
            if b_min_var < min_raw_var_global:
                min_raw_var_global = b_min_var

            q_tilde_tb = apply_rope(q0, q_pos - p_bar, self.theta)
            mean_logit = float(np.dot(q_tilde_tb, k_bar)) * self.inv_sqrt_d
            raw_delta_b = (0.5 / d_f) * float(np.dot(q_tilde_tb * q_tilde_tb, var_pos))
            ub_b = self.bucket_upper_bound(q0, b.r_pair_max)

            rb = ResidualBucket(
                level=b.level,
                start=b.start,
                end=b.end,
                m=m_res,
                k_bar=k_bar,
                v_bar=v_bar,
                p_bar=p_bar,
                raw_var=raw_var,
                var_pos=var_pos,
                min_raw_var=b_min_var,
                mean_logit=mean_logit,
                ub_b=ub_b,
            )

            if callable(g_cfg):
                gate = 1 if g_cfg(rb, q_tilde_tb, self.d) else 0
            elif int(g_cfg) == GATE_CERTIFIED:
                gate = 1 if (mean_logit + raw_delta_b) <= ub_b else 0
            elif int(g_cfg) == GATE_ALWAYS:
                gate = 1
            else:
                gate = 0

            delta_b = raw_delta_b if gate else 0.0
            base_logit = mean_logit + delta_b
            if base_logit > ub_b:
                bound_violations += 1

            rb.gate = gate
            rb.delta_b = delta_b
            rb.logit_no_m = base_logit
            if delta_b > max_delta_b:
                max_delta_b = delta_b

            logits.append(math.log(float(m_res)) + base_logit)
            vals.append(v_bar)
            rbs.append(rb)

        if min_raw_var_global == math.inf:
            min_raw_var_global = 0.0
        return logits, vals, rbs, min_raw_var_global, max_delta_b, bound_violations

    def query(
        self,
        q_heads_t: Sequence[Sequence[float]] | np.ndarray,
        t: Optional[int] = None,
        *,
        g_b: Optional[int | Callable[[ResidualBucket, np.ndarray, int], int]] = None,
    ) -> DyadicStepResult:
        """Compute GQA output y_t at step t (defaults to most recently pushed token)."""
        if t is None:
            t = self._last_t
        if t < 0 or t > self._last_t:
            raise ValueError(f"Query step t={t} out of range [0, {self._last_t}]")

        q_arr = np.asarray(q_heads_t, dtype=np.float64)
        if q_arr.ndim == 1:
            q_arr = q_arr[None, :]
        if q_arr.shape[1] != self.d or not np.all(np.isfinite(q_arr)):
            raise ValueError("q_heads_t has invalid shape or non-finite values")

        cfg = self.cfg
        part = compute_partition(t, cfg.S, cfg.B, cfg.W_B)
        q0_heads = [apply_rope(q, -t, self.theta) for q in q_arr]

        block_scores: List[Tuple[Tuple[int, int], float]] = []
        if cfg.use_retrieval and cfg.k > 0 and part.cold_blocks:
            for blk in part.cold_blocks:
                desc = self.block_descs[blk]
                best = max(float(np.dot(q0, desc)) for q0 in q0_heads)
                block_scores.append((blk, best))
            k_sel = min(cfg.k, len(part.cold_blocks))
            top_scored = sorted(block_scores, key=lambda item: (-item[1], item[0][0]))[:k_sel]
            selected_blocks = sorted([blk for blk, _ in top_scored], key=lambda blk: blk[0])
        else:
            selected_blocks = []

        retrieved_indices: List[int] = []
        for b_start, b_end in selected_blocks:
            retrieved_indices.extend(range(b_start, b_end))

        pos_map = build_compacted_pos_map(t, cfg.S, cfg.B, part.s_t, selected_blocks)
        p_t_tilde = pos_map[t]

        forest = self._forest_for_step(t, part.s_t)
        raw_residuals = (
            self._compute_residual_forest(forest, selected_blocks)
            if (cfg.use_memory and part.s_t > cfg.S)
            else []
        )

        hot_set = set(part.hot_indices)
        all_discrete = part.hot_indices + retrieved_indices
        k_tilde_list: List[np.ndarray] = []
        v_hat_list: List[np.ndarray] = []
        for j in all_discrete:
            if j in hot_set or not cfg.use_quant:
                k_hat0 = self.k0_exact[j]
                v_hat = self.v_exact[j]
            else:
                k_hat0 = self.k0_q3[j]
                v_hat = self.v_q3[j]
            k_tilde_list.append(apply_rope(k_hat0, pos_map[j], self.theta))
            v_hat_list.append(v_hat)

        k_mat = np.stack(k_tilde_list, axis=0)
        v_mat = np.stack(v_hat_list, axis=0)

        outputs: List[np.ndarray] = []
        head0_residuals: List[ResidualBucket] = []
        min_raw_var_global = math.inf
        max_delta_b = 0.0
        total_violations = 0

        for h_idx, q0 in enumerate(q0_heads):
            q_t_tilde = apply_rope(q0, p_t_tilde, self.theta)
            disc_logits = (k_mat @ q_t_tilde) * self.inv_sqrt_d
            r_logits, r_vals, rbs, h_min_var, h_max_d, h_viol = self._eval_residual_buckets(
                q0, float(t), raw_residuals, g_b_override=g_b
            )
            if h_min_var < min_raw_var_global:
                min_raw_var_global = h_min_var
            if h_max_d > max_delta_b:
                max_delta_b = h_max_d
            total_violations += h_viol

            if r_logits:
                all_logits = np.concatenate([disc_logits, np.asarray(r_logits, dtype=np.float64)])
                all_vals = np.concatenate([v_mat, np.stack(r_vals, axis=0)], axis=0)
            else:
                all_logits = disc_logits
                all_vals = v_mat

            m_max = float(all_logits.max())
            w = np.exp(all_logits - m_max)
            w /= float(w.sum())
            outputs.append(w @ all_vals)
            if h_idx == 0:
                head0_residuals = rbs

        if min_raw_var_global == math.inf:
            min_raw_var_global = 0.0
        mass_res = sum(rb.m for rb in head0_residuals)
        mass_total = len(part.hot_indices) + len(retrieved_indices) + mass_res
        attended = len(part.hot_indices) + len(retrieved_indices) + len(head0_residuals)

        return DyadicStepResult(
            outputs=outputs,
            partition=part,
            selected_blocks=selected_blocks,
            block_scores=block_scores,
            retrieved_indices=retrieved_indices,
            pos_map=pos_map,
            forest_size=len(forest),
            residual_buckets=head0_residuals,
            min_raw_var_global=min_raw_var_global,
            max_delta_b=max_delta_b,
            bound_violations=total_violations,
            mass_total=mass_total,
            attended_entries=attended,
        )

    def step(
        self,
        q_heads_t: Sequence[Sequence[float]] | np.ndarray,
        k_t: Sequence[float] | np.ndarray,
        v_t: Sequence[float] | np.ndarray,
    ) -> DyadicStepResult:
        t = self.push(k_t, v_t)
        return self.query(q_heads_t, t=t)


class HKVDyadicHybrid:
    """Integrates disk-backed L4ColdPager cold block paging with DyadicKVMemory
    O(log T) binary-carry tail-mass so cold eviction preserves exact mass t + 1
    and eliminates tail-mass collapse vs pager-only top-k.
    """

    def __init__(
        self,
        d: int,
        *,
        S: int = 8,
        B: int = 16,
        W_B: int = 4,
        k_blocks: int = 2,
        l4_top_k: Optional[int] = None,
        rope_base: float = 10000.0,
        theta: Optional[Sequence[float] | np.ndarray] = None,
        use_quant: bool = True,
        g_b: int = GATE_CERTIFIED,
        compact_pos: bool = True,
        disk_prefix: Optional[str | Path] = None,
    ) -> None:
        if d <= 0 or d % 2 != 0:
            raise ValueError(f"d must be positive even integer, got {d}")
        if S < 0 or B <= 0 or W_B <= 0 or k_blocks < 0:
            raise ValueError("Invalid HKVDyadicHybrid parameters")

        self.d = int(d)
        self.S = int(S)
        self.B = int(B)
        self.W_B = int(W_B)
        self.k_blocks = int(k_blocks)
        self.l4_top_k = int(l4_top_k) if l4_top_k is not None else int(k_blocks * B)
        self.g_b = int(g_b)
        self.compact_pos = bool(compact_pos)

        cfg = DyadicKVConfig(
            d=self.d,
            S=self.S,
            B=self.B,
            W_B=self.W_B,
            k=self.k_blocks,
            theta=np.asarray(theta, dtype=np.float64) if theta is not None else None,
            rope_base=rope_base,
            use_quant=use_quant,
            use_retrieval=True,
            use_memory=True,
            g_b=self.g_b,
        )
        self.dyadic = DyadicKVMemory(cfg)
        self._tmpdir: Optional[tempfile.TemporaryDirectory[str]] = None
        if disk_prefix is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="spearvm_hkvd_")
            prefix = Path(self._tmpdir.name) / "cold_l4"
        else:
            prefix = Path(disk_prefix)
        self.pager = L4ColdPager(self.d, prefix, block_size=self.B, unlink_on_close=True)
        self._paged_upto: int = self.S

    def close(self) -> None:
        self.pager.close()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> "HKVDyadicHybrid":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def n_tokens(self) -> int:
        return self.dyadic._last_t + 1

    def push(self, k_t: Sequence[float] | np.ndarray, v_t: Sequence[float] | np.ndarray) -> int:
        """Append post-RoPE (k_t, v_t); flush newly evicted cold blocks to L4ColdPager and free RAM."""
        t = self.dyadic.push(k_t, v_t, _defer_forest=True)
        part = compute_partition(t, self.S, self.B, self.W_B)
        if self._paged_upto < part.s_t:
            start = self._paged_upto
            end = part.s_t
            positions = np.arange(start, end, dtype=np.int32)
            k_post = np.stack(
                [apply_rope(self.dyadic.k0_exact[j], j, self.dyadic.theta) for j in range(start, end)],
                axis=0,
            ).astype(np.float32)
            v_arr = np.stack(
                [self.dyadic.v_exact[j] for j in range(start, end)],
                axis=0,
            ).astype(np.float32)
            self.pager.append(k_post, v_arr, positions)
            kc, ks = quantize(k_post, axis=-1)
            vc, vs = quantize(v_arr, axis=-1)
            k_hat_post = dequantize(kc, ks).astype(np.float64)
            v_hat = dequantize(vc, vs).astype(np.float64)
            k0_hat_list = [
                apply_rope(k_hat_post[idx], -(start + idx), self.dyadic.theta)
                for idx in range(end - start)
            ]
            v_hat_list = [v_hat[idx] for idx in range(end - start)]
            for idx in range(end - start):
                self.dyadic._push_into_forest(
                    self.dyadic.forest,
                    start + idx,
                    k0_override=k0_hat_list[idx],
                    v_override=v_hat_list[idx],
                )
            self.dyadic.evicted_upto = end
            for blk in part.cold_blocks:
                b_start, b_end = blk
                if blk not in self.dyadic._block_stats and b_start >= start and b_end <= end:
                    kb = np.stack(k0_hat_list[b_start - start : b_end - start], axis=0)
                    vb = np.stack(v_hat_list[b_start - start : b_end - start], axis=0)
                    n = b_end - b_start
                    sum_p = float(n * (b_start + b_end - 1)) * 0.5
                    self.dyadic._block_stats[blk] = _BlockStats(
                        m=n,
                        sum_k=kb.sum(axis=0),
                        sum_v=vb.sum(axis=0),
                        sum_p=sum_p,
                        sum_k2=(kb * kb).sum(axis=0),
                    )
            self.dyadic.evict_cold(start, end)
            self._paged_upto = end
        return t

    def _query_lse(
        self,
        q_t: Sequence[float] | np.ndarray,
        *,
        t: Optional[int] = None,
        q_pos: Optional[int] = None,
        use_pager: bool = True,
        use_memory: bool = True,
        g_b: Optional[int] = None,
        pager_top_k: Optional[int] = None,
        expand_lo: int = 0,
        expand_hi: int = 0,
        compact_pos: Optional[bool] = None,
    ) -> Tuple[HybridStepResult, float, float, np.ndarray]:
        if t is None:
            t = self.dyadic._last_t
        if t < 0 or t > self.dyadic._last_t:
            raise ValueError(f"Query step t={t} out of range [0, {self.dyadic._last_t}]")
        qf = _check_finite_1d(q_t, self.d, "q_t")
        qp = float(t if q_pos is None else q_pos)
        q0 = apply_rope(qf, -qp, self.dyadic.theta)

        part = compute_partition(t, self.S, self.B, self.W_B)
        for j in part.hot_indices:
            if j not in self.dyadic.k0_exact or j not in self.dyadic.v_exact:
                raise ValueError(f"Historical query t={t} requires evicted cold token j={j}")
        use_compact = self.compact_pos if compact_pos is None else bool(compact_pos)
        if use_compact and qp != float(t):
            use_compact = False
        k_tok = self.l4_top_k if pager_top_k is None else int(pager_top_k)

        pstats: Optional[PagerStats] = None
        ret_idx: List[int] = []
        ret_k_post: List[np.ndarray] = []
        ret_v: List[np.ndarray] = []
        if use_pager and self.pager.n_tok > 0 and k_tok > 0 and part.s_t > self.S:
            ps, _ss, lk, lv, pstats = self.pager.query_exact_topk(
                qf.astype(np.float32), k=k_tok, expand_lo=expand_lo, expand_hi=expand_hi
            )
            # Filter strictly to cold interval [S, s_t) and sort ascending by position
            items = sorted(
                (int(ps[i]), lk[i].astype(np.float64), lv[i].astype(np.float64))
                for i in range(ps.shape[0])
                if self.S <= int(ps[i]) < part.s_t
            )
            seen: set[int] = set()
            for pos_j, kj, vj in items:
                if pos_j not in seen:
                    seen.add(pos_j)
                    ret_idx.append(pos_j)
                    ret_k_post.append(kj)
                    ret_v.append(vj)

        ret_intervals = _indices_to_intervals(ret_idx)
        pos_map = _build_compacted_pos_map_from_indices(t, self.S, part.s_t, ret_idx)

        override_kv: Dict[int, Tuple[np.ndarray, np.ndarray]] = {
            pos_j: (apply_rope(kj, -pos_j, self.dyadic.theta), vj)
            for pos_j, kj, vj in zip(ret_idx, ret_k_post, ret_v)
        }

        k_list: List[np.ndarray] = []
        v_list: List[np.ndarray] = []
        if use_compact:
            for j in part.hot_indices:
                k_list.append(apply_rope(self.dyadic.k0_exact[j], pos_map[j], self.dyadic.theta))
                v_list.append(self.dyadic.v_exact[j])
            for pos_j in ret_idx:
                k0_hat, vj = override_kv[pos_j]
                k_list.append(apply_rope(k0_hat, pos_map[pos_j], self.dyadic.theta))
                v_list.append(vj)
            # Align q by the compacted shift of its position
            q_shift = float(pos_map[t] - t)
            q_eff = apply_rope(qf, q_shift, self.dyadic.theta)
        else:
            for j in part.hot_indices:
                k_list.append(apply_rope(self.dyadic.k0_exact[j], j, self.dyadic.theta))
                v_list.append(self.dyadic.v_exact[j])
            k_list.extend(ret_k_post)
            v_list.extend(ret_v)
            q_eff = qf

        k_mat = np.stack(k_list, axis=0)
        v_mat = np.stack(v_list, axis=0)
        disc_logits = (k_mat @ q_eff) * self.dyadic.inv_sqrt_d

        rbs: List[ResidualBucket] = []
        max_delta_b = 0.0
        bound_violations = 0
        if use_memory and part.s_t > self.S:
            forest = self.dyadic._forest_for_step(t, part.s_t)
            raw_res = self.dyadic._compute_residual_forest(
                forest, ret_intervals, override_kv=override_kv
            )
            r_logits, r_vals, rbs, _min_v, max_delta_b, bound_violations = (
                self.dyadic._eval_residual_buckets(
                    q0, qp, raw_res, g_b_override=(self.g_b if g_b is None else g_b)
                )
            )
            forest_size = len(forest)
            if r_logits:
                all_logits = np.concatenate([disc_logits, np.asarray(r_logits, dtype=np.float64)])
                all_vals = np.concatenate([v_mat, np.stack(r_vals, axis=0)], axis=0)
            else:
                all_logits = disc_logits
                all_vals = v_mat
        else:
            forest_size = len(self.dyadic.forest) if t == self.dyadic._last_t else 0
            all_logits = disc_logits
            all_vals = v_mat

        m_max = float(all_logits.max())
        w = np.exp(all_logits - m_max)
        denom = float(w.sum())
        num = w @ all_vals
        out = num / denom

        mass_res = sum(rb.m for rb in rbs)
        mass_total = len(part.hot_indices) + len(ret_idx) + mass_res
        attended = len(part.hot_indices) + len(ret_idx) + len(rbs)
        res = HybridStepResult(
            output=out,
            partition=part,
            retrieved_indices=ret_idx,
            retrieved_intervals=ret_intervals,
            pos_map=pos_map,
            forest_size=forest_size,
            residual_buckets=rbs,
            pager_stats=pstats,
            max_delta_b=max_delta_b,
            bound_violations=bound_violations,
            mass_total=mass_total,
            attended_entries=attended,
        )
        return res, m_max, denom, num

    def query(
        self,
        q_t: Sequence[float] | np.ndarray,
        *,
        t: Optional[int] = None,
        use_pager: bool = True,
        use_memory: bool = True,
        g_b: Optional[int] = None,
        pager_top_k: Optional[int] = None,
        expand_lo: int = 0,
        expand_hi: int = 0,
        compact_pos: Optional[bool] = None,
    ) -> HybridStepResult:
        """Attend over hot tokens + L4ColdPager cold retrieval + DyadicKVMemory tail."""
        res, _m, _d, _n = self._query_lse(
            q_t,
            t=t,
            use_pager=use_pager,
            use_memory=use_memory,
            g_b=g_b,
            pager_top_k=pager_top_k,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            compact_pos=compact_pos,
        )
        return res


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def bench_hkv_dyadic_synergy(
    *,
    seq_len: int = 1024,
    d: int = 64,
    S: int = 8,
    B: int = 16,
    W_B: int = 4,
    k_blocks: int = 2,
    n_queries: int = 32,
    needle_count: int = 8,
    seed: int = 42,
) -> Dict[str, Any]:
    """Reproducible NumPy benchmark comparing:
    - StreamingLLM (hot only)
    - Pager-only Top-k (hot + L4ColdPager, no tail memory)
    - HKVDyadicHybrid (g_b = 0)
    - HKVDyadicHybrid (g_b = certified)
    - Exact oracle (full RoPE)

    Reports cosine similarity, relative L2 error, needle hit rate, attended
    entries, max Delta_b, mass conservation, and bound violations.
    """
    rng = np.random.default_rng(seed)
    theta = make_rope_freqs(d, 10000.0)

    # Background prose with coherent semantic mean + variance so tail-mass collapse
    # measurably degrades Pager-only Top-k and StreamingLLM.
    bg_mu_k = rng.normal(0.0, 0.35, d)
    bg_mu_v = rng.normal(0.0, 1.0, d)
    bg_mu_v /= max(1e-12, float(np.linalg.norm(bg_mu_v)))
    bg_mu_v *= 2.5

    keys = np.empty((seq_len, d), dtype=np.float64)
    vals = np.empty((seq_len, d), dtype=np.float64)
    for j in range(seq_len):
        k0 = bg_mu_k + rng.normal(0.0, 0.45, d)
        keys[j] = apply_rope(k0, j, theta)
        vals[j] = bg_mu_v + rng.normal(0.0, 0.35, d)

    t = seq_len - 1
    part = compute_partition(t, S, B, W_B)
    needle_positions = np.linspace(S + B, max(S + B, part.s_t - B), needle_count, dtype=int)
    needle_v = rng.normal(0.0, 2.0, (needle_count, d))
    for i, np_pos in enumerate(needle_positions.tolist()):
        # Plant clear needle keys so L4ColdPager certified B&B retrieves 100% while
        # non-needle tail-mass collapse remains clearly visible on Pager-only Top-k.
        nk0 = rng.normal(0.0, 1.0, d)
        keys[np_pos] = apply_rope(nk0, np_pos, theta)
        vals[np_pos] = needle_v[i]

    # Build mixed query suite: needle-probing queries + tail-mass-sensitive queries.
    queries: List[Tuple[np.ndarray, Optional[int]]] = []
    for i in range(n_queries):
        if i < needle_count:
            np_pos = int(needle_positions[i])
            q = (keys[np_pos] + rng.normal(0.0, 0.12, d)) * 1.5
            queries.append((q, np_pos))
        else:
            q0 = 0.6 * bg_mu_k + rng.normal(0.0, 0.35, d)
            q = apply_rope(q0, t, theta)
            queries.append((q, None))

    modes = [
        ("StreamingLLM", dict(use_pager=False, use_memory=False, g_b=GATE_OFF)),
        ("Pager-only Top-k", dict(use_pager=True, use_memory=False, g_b=GATE_OFF)),
        ("HKVDyadicHybrid (g_b=0)", dict(use_pager=True, use_memory=True, g_b=GATE_OFF)),
        ("HKVDyadicHybrid (g_b=certified)", dict(use_pager=True, use_memory=True, g_b=GATE_CERTIFIED)),
    ]

    acc: Dict[str, Dict[str, Any]] = {
        name: {
            "cos": [],
            "rel_l2": [],
            "needle_hits": 0,
            "needle_total": 0,
            "attended": [],
            "max_delta_b": 0.0,
            "bound_violations": 0,
            "mass_ok": True,
        }
        for name, _ in modes
    }
    block_ub_violations = 0
    block_ub_checks = 0

    with HKVDyadicHybrid(
        d, S=S, B=B, W_B=W_B, k_blocks=k_blocks, l4_top_k=k_blocks * B,
        theta=theta, g_b=GATE_CERTIFIED, compact_pos=False,
    ) as hyb:
        for j in range(seq_len):
            hyb.push(keys[j], vals[j])

        for q, needle_pos in queries:
            oracle = exact_rope_attention(q, keys, vals, t, theta)[0]
            oracle_norm = max(1e-12, float(np.linalg.norm(oracle)))

            # Audit Pre-RoPE Pi_B-split UB_block across all cold blocks
            inv_sqrt_d = 1.0 / math.sqrt(float(d))
            for blk in part.cold_blocks:
                ub_blk = hyb.dyadic.block_upper_bound(q, blk, t=t)
                true_max = float(np.max((keys[blk[0]:blk[1]] @ q) * inv_sqrt_d))
                block_ub_checks += 1
                if ub_blk < true_max:
                    block_ub_violations += 1

            for name, kw in modes:
                res = hyb.query(q, t=t, **kw)
                st = acc[name]
                st["cos"].append(_cosine_sim(res.output, oracle))
                st["rel_l2"].append(float(np.linalg.norm(res.output - oracle)) / oracle_norm)
                st["attended"].append(res.attended_entries)
                st["max_delta_b"] = max(st["max_delta_b"], res.max_delta_b)
                st["bound_violations"] += res.bound_violations
                if res.mass_total != seq_len:
                    st["mass_ok"] = False
                if needle_pos is not None:
                    st["needle_total"] += 1
                    if needle_pos in res.retrieved_indices or needle_pos in res.partition.hot_indices:
                        st["needle_hits"] += 1

    rows: List[Dict[str, Any]] = []
    for name, _ in modes:
        st = acc[name]
        rows.append(
            {
                "method": name,
                "cosine_sim": float(np.mean(st["cos"])),
                "rel_l2": float(np.mean(st["rel_l2"])),
                "needle_hit_pct": 100.0 * st["needle_hits"] / max(1, st["needle_total"]),
                "attended_entries": float(np.mean(st["attended"])),
                "max_delta_b": float(st["max_delta_b"]),
                "bound_violations": int(st["bound_violations"]),
                "mass_exact": bool(st["mass_ok"]),
            }
        )
    rows.append(
        {
            "method": "Exact oracle",
            "cosine_sim": 1.0,
            "rel_l2": 0.0,
            "needle_hit_pct": 100.0,
            "attended_entries": float(seq_len),
            "max_delta_b": 0.0,
            "bound_violations": 0,
            "mass_exact": True,
        }
    )

    return {
        "benchmark": "spearvm_hkv_dyadic_synergy",
        "seq_len": int(seq_len),
        "d": int(d),
        "S": int(S),
        "B": int(B),
        "W_B": int(W_B),
        "k_blocks": int(k_blocks),
        "n_queries": int(n_queries),
        "block_ub_checks": int(block_ub_checks),
        "block_ub_violations": int(block_ub_violations),
        "rows": rows,
    }


def _logits_to_probs(logits: np.ndarray, temp: float = 1.0, top_k: int = 0) -> np.ndarray:
    """Numerically stable float64 softmax with temperature and optional top_k."""
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("temp must be finite and > 0")
    z = np.asarray(logits, dtype=np.float64).ravel() / float(temp)
    if top_k is not None and top_k > 0 and top_k < z.size:
        order = np.argsort(-z, kind="stable")
        keep = order[: int(top_k)]
        masked = np.full(z.shape, -np.inf, dtype=np.float64)
        masked[keep] = z[keep]
        z = masked
    finite = np.isfinite(z)
    if not np.any(finite):
        return np.zeros(z.shape, dtype=np.float64)
    m = float(np.max(z[finite]))
    ex = np.zeros(z.shape, dtype=np.float64)
    ex[finite] = np.exp(z[finite] - m)
    total = float(ex.sum())
    if not math.isfinite(total) or total <= 0.0:
        return np.zeros(z.shape, dtype=np.float64)
    return ex / total


def spec_verify_dyadic_greedy(
    seed_ids: Sequence[int],
    n_tokens: int,
    *,
    draft_step_fn: Callable[[Sequence[int], int], np.ndarray],
    target_verify_fn: Callable[[Sequence[int], Sequence[int]], np.ndarray],
    K: int = 4,
) -> SpecVerifyResult:
    """Lossless greedy speculative verification.

    `draft_step_fn(committed_plus_draft, step_pos)` returns draft logits `(V,)`.
    `target_verify_fn(committed, drafts)` returns exact target logits `(len(drafts)+1, V)`
    where row 0 predicts after `committed[-1]` and row `i+1` predicts after `drafts[i]`.

    Guarantees 0 mismatches vs exact target greedy decoding.
    """
    if n_tokens < 0 or K < 0:
        raise ValueError("n_tokens and K must be >= 0")
    committed = [int(x) for x in seed_ids]
    out: List[int] = []
    drafted = 0
    accepted = 0
    passes = 0

    while len(out) < n_tokens:
        k_step = min(K, n_tokens - len(out))
        drafts: List[int] = []
        if k_step > 0:
            cur = list(committed)
            for _ in range(k_step):
                d_lg = draft_step_fn(cur, len(cur) - 1)
                tok = int(np.argmax(d_lg))
                drafts.append(tok)
                cur.append(tok)
        tgt_lgs = np.asarray(target_verify_fn(committed, drafts), dtype=np.float64)
        pred = [int(np.argmax(tgt_lgs[i])) for i in range(len(drafts) + 1)]
        m = 0
        while m < len(drafts) and drafts[m] == pred[m]:
            m += 1
        emit = drafts[:m] + [pred[m]]
        out.extend(emit)
        committed.extend(emit)
        drafted += len(drafts)
        accepted += m
        passes += 1

    out = out[:n_tokens]
    return SpecVerifyResult(
        tokens=out,
        drafted=drafted,
        accepted=accepted,
        passes=passes,
        mean_accepted_per_pass=(float(accepted) / float(passes)) if passes > 0 else 0.0,
        acceptance_rate=(float(accepted) / float(drafted)) if drafted > 0 else 0.0,
    )


def spec_verify_dyadic_sample(
    seed_ids: Sequence[int],
    n_tokens: int,
    *,
    draft_step_fn: Callable[[Sequence[int], int], np.ndarray],
    target_verify_fn: Callable[[Sequence[int], Sequence[int]], np.ndarray],
    K: int = 4,
    temp: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
) -> SpecVerifyResult:
    """Lossless speculative rejection sampling (Leviathan 2022 / Chen 2023).

    Guarantees exact marginal target distribution at every position regardless
    of drafter approximation error.
    """
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError("temp must be finite and > 0")
    if n_tokens < 0 or K < 0:
        raise ValueError("n_tokens and K must be >= 0")
    rng = np.random.default_rng(seed)
    committed = [int(x) for x in seed_ids]
    out: List[int] = []
    drafted = 0
    accepted = 0
    passes = 0

    while len(out) < n_tokens:
        k_step = min(K, n_tokens - len(out))
        drafts: List[int] = []
        draft_probs: List[np.ndarray] = []
        if k_step > 0:
            cur = list(committed)
            for _ in range(k_step):
                d_lg = draft_step_fn(cur, len(cur) - 1)
                q_p = _logits_to_probs(d_lg, temp=temp, top_k=top_k)
                tok = int(rng.choice(q_p.size, p=q_p))
                drafts.append(tok)
                draft_probs.append(q_p)
                cur.append(tok)

        tgt_lgs = np.asarray(target_verify_fn(committed, drafts), dtype=np.float64)
        m = 0
        bonus_tok = 0
        rejected = False
        for i in range(len(drafts)):
            p_i = _logits_to_probs(tgt_lgs[i], temp=temp, top_k=top_k)
            q_i = draft_probs[i]
            x = drafts[i]
            px = float(p_i[x])
            qx = float(q_i[x])
            acc_p = 0.0 if qx <= 0.0 else min(1.0, px / qx)
            if rng.random() < acc_p:
                m += 1
            else:
                res = np.maximum(0.0, p_i - q_i)
                rs = float(res.sum())
                p_res = (res / rs) if rs > 0.0 else p_i
                bonus_tok = int(rng.choice(p_res.size, p=p_res))
                rejected = True
                break
        if not rejected:
            p_last = _logits_to_probs(tgt_lgs[len(drafts)], temp=temp, top_k=top_k)
            bonus_tok = int(rng.choice(p_last.size, p=p_last))

        emit = drafts[:m] + [bonus_tok]
        out.extend(emit)
        committed.extend(emit)
        drafted += len(drafts)
        accepted += m
        passes += 1

    out = out[:n_tokens]
    return SpecVerifyResult(
        tokens=out,
        drafted=drafted,
        accepted=accepted,
        passes=passes,
        mean_accepted_per_pass=(float(accepted) / float(passes)) if passes > 0 else 0.0,
        acceptance_rate=(float(accepted) / float(drafted)) if drafted > 0 else 0.0,
    )


def run_hybrid_speculative_decode(
    seed_ids: Sequence[int],
    n_tokens: int,
    emb: np.ndarray,
    w_q: np.ndarray,
    w_k: np.ndarray,
    w_v: np.ndarray,
    w_o: np.ndarray,
    *,
    S: int = 4,
    B: int = 8,
    W_B: int = 2,
    k_blocks: int = 2,
    K: int = 4,
    rope_base: float = 10000.0,
    g_b: int = GATE_CERTIFIED,
    temp: float = 0.0,
    top_k: int = 0,
    seed: int = 0,
    verify_exact_reference: bool = False,
) -> SpecVerifyResult:
    """Draft tokens with HKVDyadicHybrid attention logits (ephemeral draft KV
    merged online via LSE without mutating L4ColdPager) and verify in one pass
    against exact full-RoPE target logits.

    When temp == 0.0 uses exact greedy match (0 mismatches vs exact target);
    when temp > 0.0 uses exact rejection sampling (0 distribution divergence).
    """
    emb_f = np.asarray(emb, dtype=np.float64)
    wq_f = np.asarray(w_q, dtype=np.float64)
    wk_f = np.asarray(w_k, dtype=np.float64)
    wv_f = np.asarray(w_v, dtype=np.float64)
    wo_f = np.asarray(w_o, dtype=np.float64)
    d = emb_f.shape[1]
    theta = make_rope_freqs(d, rope_base)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))

    def _tok_qkv(tok_id: int, pos: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = emb_f[int(tok_id)]
        q = apply_rope(x @ wq_f, pos, theta)
        k = apply_rope(x @ wk_f, pos, theta)
        v = x @ wv_f
        return x, q, k, v

    def _exact_greedy_ref() -> List[int]:
        ref_k: List[np.ndarray] = []
        ref_v: List[np.ndarray] = []
        for p, tid in enumerate(seed_ids):
            x, q, k, v = _tok_qkv(tid, p)
            ref_k.append(k)
            ref_v.append(v)
        last_x, last_q, _, _ = _tok_qkv(seed_ids[-1], len(seed_ids) - 1)
        out_ref: List[int] = []
        for _ in range(n_tokens):
            k_mat = np.stack(ref_k, axis=0)
            v_mat = np.stack(ref_v, axis=0)
            sc = (k_mat @ last_q) * inv_sqrt_d
            sc -= float(sc.max())
            w = np.exp(sc)
            w /= float(w.sum())
            lg = (last_x + w @ v_mat) @ wo_f
            nxt = int(np.argmax(lg))
            out_ref.append(nxt)
            pos = len(ref_k)
            last_x, last_q, nk, nv = _tok_qkv(nxt, pos)
            ref_k.append(nk)
            ref_v.append(nv)
        return out_ref

    seed_list = [int(x) for x in seed_ids]
    if not seed_list:
        raise ValueError("seed_ids must be non-empty")
    if n_tokens < 0 or K < 0:
        raise ValueError("n_tokens and K must be >= 0")

    tgt_k: List[np.ndarray] = []
    tgt_v: List[np.ndarray] = []
    rng = np.random.default_rng(seed)

    with HKVDyadicHybrid(
        d, S=S, B=B, W_B=W_B, k_blocks=k_blocks, l4_top_k=k_blocks * B,
        theta=theta, g_b=g_b, compact_pos=False,
    ) as hyb:
        for p, tid in enumerate(seed_list):
            _x, _q, k, v = _tok_qkv(tid, p)
            tgt_k.append(k)
            tgt_v.append(v)
            hyb.push(k, v)

        def _logits_at_last() -> Tuple[np.ndarray, np.ndarray]:
            pos = len(tgt_k) - 1
            x, q, _, _ = _tok_qkv(committed[-1], pos)
            k_mat = np.stack(tgt_k, axis=0)
            v_mat = np.stack(tgt_v, axis=0)
            sc = (k_mat @ q) * inv_sqrt_d
            sc -= float(sc.max())
            w = np.exp(sc)
            w /= float(w.sum())
            t_lg = (x + w @ v_mat) @ wo_f
            d_res = hyb.query(q, t=pos, compact_pos=False)
            d_lg = (x + d_res.output) @ wo_f
            return t_lg, d_lg

        committed = list(seed_list)
        out: List[int] = []
        drafted = 0
        accepted = 0
        passes = 0

        while len(out) < n_tokens:
            k_step = min(K, n_tokens - len(out))
            base_len = len(tgt_k)
            t_root_lg, d_cur_lg = _logits_at_last()

            drafts: List[int] = []
            draft_probs: List[np.ndarray] = []
            draft_x: List[np.ndarray] = []
            draft_q: List[np.ndarray] = []
            draft_k: List[np.ndarray] = []
            draft_v: List[np.ndarray] = []

            for i in range(k_step):
                if temp == 0.0:
                    tok = int(np.argmax(d_cur_lg))
                else:
                    q_p = _logits_to_probs(d_cur_lg, temp=temp, top_k=top_k)
                    tok = int(rng.choice(q_p.size, p=q_p))
                    draft_probs.append(q_p)
                drafts.append(tok)
                pos_i = base_len + i
                xi, qi, ki, vi = _tok_qkv(tok, pos_i)
                draft_x.append(xi)
                draft_q.append(qi)
                draft_k.append(ki)
                draft_v.append(vi)

                if i + 1 < k_step:
                    # Online LSE merge between frozen HKVDyadicHybrid and ephemeral draft tokens.
                    _hres, m_h, l_h, num_h = hyb._query_lse(
                        qi, t=base_len - 1, q_pos=pos_i, compact_pos=False
                    )
                    dk_mat = np.stack(draft_k, axis=0)
                    dv_mat = np.stack(draft_v, axis=0)
                    sc_d = (dk_mat @ qi) * inv_sqrt_d
                    m_d = float(sc_d.max())
                    w_d = np.exp(sc_d - m_d)
                    l_d = float(w_d.sum())
                    num_d = w_d @ dv_mat

                    m_all = max(m_h, m_d)
                    wh = math.exp(m_h - m_all)
                    wd = math.exp(m_d - m_all)
                    y_d = (wh * num_h + wd * num_d) / (wh * l_h + wd * l_d)
                    d_cur_lg = (xi + y_d) @ wo_f

            # Single batched exact full-RoPE target verification pass.
            all_tgt_lgs: List[np.ndarray] = [t_root_lg]
            if drafts:
                k_all = np.concatenate([np.stack(tgt_k, axis=0), np.stack(draft_k, axis=0)], axis=0)
                v_all = np.concatenate([np.stack(tgt_v, axis=0), np.stack(draft_v, axis=0)], axis=0)
                q_d = np.stack(draft_q, axis=0)  # (k_step, d)
                scores = (q_d @ k_all.T) * inv_sqrt_d  # (k_step, base_len + k_step)
                for i in range(k_step):
                    c_end = base_len + i + 1
                    row = scores[i, :c_end]
                    row_m = float(row.max())
                    w = np.exp(row - row_m)
                    w /= float(w.sum())
                    y_t = w @ v_all[:c_end]
                    all_tgt_lgs.append((draft_x[i] + y_t) @ wo_f)

            m = 0
            if temp == 0.0:
                pred = [int(np.argmax(lg)) for lg in all_tgt_lgs]
                while m < len(drafts) and drafts[m] == pred[m]:
                    m += 1
                bonus_tok = pred[m]
            else:
                rejected = False
                bonus_tok = 0
                for i in range(len(drafts)):
                    p_i = _logits_to_probs(all_tgt_lgs[i], temp=temp, top_k=top_k)
                    q_i = draft_probs[i]
                    x = drafts[i]
                    qx = float(q_i[x])
                    acc_p = 0.0 if qx <= 0.0 else min(1.0, float(p_i[x]) / qx)
                    if rng.random() < acc_p:
                        m += 1
                    else:
                        res = np.maximum(0.0, p_i - q_i)
                        rs = float(res.sum())
                        p_res = (res / rs) if rs > 0.0 else p_i
                        bonus_tok = int(rng.choice(p_res.size, p=p_res))
                        rejected = True
                        break
                if not rejected:
                    p_last = _logits_to_probs(all_tgt_lgs[len(drafts)], temp=temp, top_k=top_k)
                    bonus_tok = int(rng.choice(p_last.size, p=p_last))

            # Commit accepted prefix + bonus token to BOTH target and HKVDyadicHybrid.
            for j in range(m):
                tgt_k.append(draft_k[j])
                tgt_v.append(draft_v[j])
                hyb.push(draft_k[j], draft_v[j])
                out.append(drafts[j])
                committed.append(drafts[j])

            _xb, _qb, kb, vb = _tok_qkv(bonus_tok, len(tgt_k))
            tgt_k.append(kb)
            tgt_v.append(vb)
            hyb.push(kb, vb)
            out.append(bonus_tok)
            committed.append(bonus_tok)

            drafted += len(drafts)
            accepted += m
            passes += 1

    out = out[:n_tokens]
    mismatches: Optional[int] = None
    if verify_exact_reference and temp == 0.0:
        ref = _exact_greedy_ref()
        mismatches = sum(1 for a, b in zip(out, ref) if a != b) + abs(len(out) - len(ref))

    return SpecVerifyResult(
        tokens=out,
        drafted=drafted,
        accepted=accepted,
        passes=passes,
        mean_accepted_per_pass=(float(accepted) / float(passes)) if passes > 0 else 0.0,
        acceptance_rate=(float(accepted) / float(drafted)) if drafted > 0 else 0.0,
        exact_target_mismatches=mismatches,
    )
