"""
Time-gap detection and causal ATR precomputation helpers.

The core liquidity engine operates on gap-compressed sequential bar indices
(`0..N-1`). These helpers:
  1. Detect overnight, maintenance, weekend, or holiday timestamp gaps.
  2. Compute strictly causal lag-1 ATR(atr_len) and lagged ATR(atr_len)
     arrays (`PRE[i]`, `PREV[i]`) without leaking bar `i`'s H/L/C into its own
     pre-candle tolerance, with optional protection against opening-gap TR spikes.
"""

from typing import Dict, Optional, Tuple
import numpy as np


def _infer_expected_bar_seconds(timestamps: np.ndarray) -> float:
    if len(timestamps) < 2:
        return 300.0
    diffs = np.diff(timestamps.astype(np.float64))
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 300.0
    return float(np.median(pos))


def _classify_gap(gap_seconds: float, expected_bar_seconds: float) -> str:
    if gap_seconds >= 36 * 3600:
        return "weekend_or_holiday"
    if gap_seconds >= max(expected_bar_seconds * 3.0, 20 * 60):
        return "overnight_or_maintenance"
    return "short_gap"


def detect_time_gaps(
    timestamps: np.ndarray,
    expected_bar_seconds: Optional[float] = None,
    gap_multiplier: float = 1.5,
) -> Dict:
    """
    Detect non-contiguous timestamp jumps in an ascending Unix-seconds array.

    Returns a dict with:
      - expected_bar_seconds: inferred or provided bar spacing (seconds)
      - gap_multiplier: threshold factor above expected spacing
      - gap_count: total number of gap-open bars (bar i where dt[i] > threshold)
      - gap_mask: boolean array of shape (len(timestamps),); True at gap-open bar i
      - gaps: list of dicts with bar_idx, prev_time, curr_time, gap_seconds,
              missed_bars_est, kind
      - kind_counts: count per gap kind
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    n = len(ts)
    exp_s = float(expected_bar_seconds) if expected_bar_seconds else _infer_expected_bar_seconds(ts)
    gap_mask = np.zeros(n, dtype=bool)
    gaps = []
    kind_counts: Dict[str, int] = {}

    if n >= 2 and exp_s > 0:
        threshold = exp_s * float(gap_multiplier)
        diffs = np.diff(ts)
        gap_pos = np.where(diffs > threshold)[0] + 1  # bar index opening after gap
        for idx in gap_pos:
            dt = float(diffs[idx - 1])
            missed = max(0, int(round(dt / exp_s)) - 1)
            kind = _classify_gap(dt, exp_s)
            gap_mask[idx] = True
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
            gaps.append({
                "bar_idx": int(idx),
                "prev_time": int(ts[idx - 1]),
                "curr_time": int(ts[idx]),
                "gap_seconds": dt,
                "missed_bars_est": missed,
                "kind": kind,
            })

    return {
        "expected_bar_seconds": exp_s,
        "gap_multiplier": float(gap_multiplier),
        "gap_count": len(gaps),
        "gap_mask": gap_mask,
        "gaps": gaps,
        "kind_counts": kind_counts,
    }


def compute_causal_atr_features(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timestamps: Optional[np.ndarray] = None,
    atr_len: int = 14,
    lag_prev: int = 5,
    gap_mode: str = "standard",
    expected_bar_seconds: Optional[float] = None,
    gap_multiplier: float = 1.5,
    cap_gap_tr_mult: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """
    Compute strictly causal pre-candle ATR arrays matching V4's interface.

    At bar `i`:
      - `pre_atr[i]`  = mean(TR[max(0, i-atr_len) : i])   (lag=1, closed bars only!)
      - `prev_atr[i]` = mean(TR[max(0, i-atr_len-lag_prev) : i-lag_prev])
      - `atr_lag1[i]` = pre_atr[i] (alias used by TL pierce_atr check)

    `gap_mode`:
      - `'standard'`: classic True Range `max(H-L, |H-prevC|, |L-prevC|)`.
        Bit-for-bit identical to the 2024-2026 ETH V4 pipeline.
      - `'intrabar_on_gap'`: on gap-open bars (detected via `timestamps`), uses
        intrabar range `H-L` only, preventing overnight/weekend price jumps from
        inflating ATR(14) and dATR for 14+ subsequent bars.
      - `'cap_on_gap'`: on gap-open bars, caps TR at
        `max(H-L, cap_gap_tr_mult * pre_atr[i])` (uses causal pre_atr from prior
        bars, zero lookahead; falls back to `H-L` on bar 0 or zero prior ATR).

    Returns `(tr, pre_atr, prev_atr, gap_mask, gap_report)`.
    """
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)

    if timestamps is not None and len(timestamps) == n:
        gap_report = detect_time_gaps(
            timestamps,
            expected_bar_seconds=expected_bar_seconds,
            gap_multiplier=gap_multiplier,
        )
        gap_mask = gap_report["gap_mask"]
    else:
        gap_mask = np.zeros(n, dtype=bool)
        gap_report = {
            "expected_bar_seconds": expected_bar_seconds,
            "gap_multiplier": float(gap_multiplier),
            "gap_count": 0,
            "gap_mask": gap_mask,
            "gaps": [],
            "kind_counts": {},
        }

    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, gap_mask, gap_report

    intrabar = np.maximum(0.0, h - l)
    prev_c = np.roll(c, 1)
    prev_c[0] = c[0]
    tr_std = np.maximum(intrabar, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))

    if gap_mode == "standard" or not np.any(gap_mask):
        tr = tr_std
        pre_atr = np.empty(n, dtype=np.float64)
        prev_atr = np.empty(n, dtype=np.float64)
        cs = np.concatenate(([0.0], np.cumsum(tr)))
        pre_atr[0] = tr[0]
        prev_atr[0] = tr[0]
        for i in range(1, n):
            a = max(0, i - atr_len)
            pre_atr[i] = (cs[i] - cs[a]) / (i - a)
            if i > lag_prev:
                b0 = max(0, i - atr_len - lag_prev)
                b1 = max(1, i - lag_prev)
                prev_atr[i] = (cs[b1] - cs[b0]) / (b1 - b0)
            else:
                prev_atr[i] = pre_atr[i]
        return tr, pre_atr, prev_atr, gap_mask, gap_report

    if gap_mode == "intrabar_on_gap":
        tr = np.where(gap_mask, intrabar, tr_std)
        pre_atr = np.empty(n, dtype=np.float64)
        prev_atr = np.empty(n, dtype=np.float64)
        cs = np.concatenate(([0.0], np.cumsum(tr)))
        pre_atr[0] = tr[0]
        prev_atr[0] = tr[0]
        for i in range(1, n):
            a = max(0, i - atr_len)
            pre_atr[i] = (cs[i] - cs[a]) / (i - a)
            if i > lag_prev:
                b0 = max(0, i - atr_len - lag_prev)
                b1 = max(1, i - lag_prev)
                prev_atr[i] = (cs[b1] - cs[b0]) / (b1 - b0)
            else:
                prev_atr[i] = pre_atr[i]
        return tr, pre_atr, prev_atr, gap_mask, gap_report

    if gap_mode == "cap_on_gap":
        # Sequential because cap at bar i depends causally on pre_atr[i]
        tr = tr_std.copy()
        pre_atr = np.empty(n, dtype=np.float64)
        prev_atr = np.empty(n, dtype=np.float64)
        cs = np.zeros(n + 1, dtype=np.float64)
        cs[1] = tr[0]
        pre_atr[0] = tr[0]
        prev_atr[0] = tr[0]
        for i in range(1, n):
            a = max(0, i - atr_len)
            p_i = (cs[i] - cs[a]) / (i - a)
            pre_atr[i] = p_i
            if i > lag_prev:
                b0 = max(0, i - atr_len - lag_prev)
                b1 = max(1, i - lag_prev)
                prev_atr[i] = (cs[b1] - cs[b0]) / (b1 - b0)
            else:
                prev_atr[i] = p_i
            if gap_mask[i]:
                cap = max(intrabar[i], cap_gap_tr_mult * p_i) if p_i > 0 else intrabar[i]
                tr[i] = min(tr[i], cap)
            cs[i + 1] = cs[i] + tr[i]
        return tr, pre_atr, prev_atr, gap_mask, gap_report

    raise ValueError(f"Unsupported gap_mode: {gap_mode!r}")
