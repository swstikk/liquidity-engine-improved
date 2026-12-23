"""Public DataFrame runner, input validator, and preset loader for LiquidityEngineV4."""

import json
import os
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import numpy as np
import pandas as pd

from .config import EngineV4Config, TL_SPECS, TLSpec
from .engine_v4 import LiquidityEngineV4
from .gaps import compute_causal_atr_features


_REQUIRED_COLS = ("time", "open", "high", "low", "close")
_CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_preset(name_or_path: Union[str, os.PathLike]) -> EngineV4Config:
    """
    Load an `EngineV4Config` preset by name (e.g. 'crypto_24_7_ethusd',
    'us_indices_nasdaq_nq', 'fx_major_eurusd') or explicit JSON file path.
    """
    p = Path(name_or_path)
    if not p.exists():
        candidate = _CONFIGS_DIR / (f"{name_or_path}.json" if not str(name_or_path).endswith(".json") else str(name_or_path))
        if not candidate.exists():
            avail = sorted(f.stem for f in _CONFIGS_DIR.glob("*.json")) if _CONFIGS_DIR.exists() else []
            raise FileNotFoundError(f"Preset {name_or_path!r} not found. Available presets: {avail}")
        p = candidate
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # Strip documentation metadata keys starting with '_'
    clean = {k: v for k, v in raw.items() if not k.startswith("_")}
    if "tl_spec" in clean and isinstance(clean["tl_spec"], str):
        if clean["tl_spec"] not in TL_SPECS:
            raise ValueError(f"Unknown tl_spec {clean['tl_spec']!r} in {p}")
        clean["tl_spec"] = TLSpec(**TL_SPECS[clean["tl_spec"]].to_dict())
    return EngineV4Config(**clean)


def _normalize_timestamps(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(series):
        s = series
        if s.dt.tz is None:
            s = s.dt.tz_localize("UTC")
        else:
            s = s.dt.tz_convert("UTC")
        # Convert datetime64 to UTC Unix seconds cleanly across pandas resolutions
        return (s.astype("int64") // 10**9).to_numpy(dtype=np.int64)
    arr = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Column 'time' contains NaN or infinite values.")
    # Auto-detect Unix milliseconds
    if len(arr) > 0 and float(np.median(arr)) > 1e11:
        arr = arr / 1000.0
    return arr.astype(np.int64)


def validate_ohlcv_df(df: pd.DataFrame, strict_ohlc: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate and extract strictly sorted `(time, open, high, low, close)` arrays.

    Contract:
      - Required columns: `time`, `open`, `high`, `low`, `close` (`volume` optional).
      - Strictly increasing timestamps (no duplicates, no unsorted rows).
      - Finite numeric OHLC values (no NaN / inf).
      - When `strict_ohlc=True`: enforces `high >= max(open, close)` and `low <= min(open, close)` and `high >= low`.
    """
    if not isinstance(df, pd.DataFrame) or len(df) == 0:
        raise ValueError("Input must be a non-empty pandas DataFrame.")
    missing = [c for c in _REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}. Required: {list(_REQUIRED_COLS)}")

    ts = _normalize_timestamps(df["time"])
    if len(ts) >= 2:
        diffs = np.diff(ts)
        if np.any(diffs == 0):
            dup_idx = int(np.where(diffs == 0)[0][0]) + 1
            raise ValueError(f"Duplicate timestamp detected at row {dup_idx} (ts={int(ts[dup_idx])}).")
        if np.any(diffs < 0):
            bad_idx = int(np.where(diffs < 0)[0][0]) + 1
            raise ValueError(
                f"Timestamps must be strictly ascending UTC (out-of-order at row {bad_idx}: "
                f"{int(ts[bad_idx - 1])} -> {int(ts[bad_idx])})."
            )

    o = pd.to_numeric(df["open"], errors="raise").to_numpy(dtype=np.float64)
    h = pd.to_numeric(df["high"], errors="raise").to_numpy(dtype=np.float64)
    l = pd.to_numeric(df["low"], errors="raise").to_numpy(dtype=np.float64)
    c = pd.to_numeric(df["close"], errors="raise").to_numpy(dtype=np.float64)

    for name, arr in (("open", o), ("high", h), ("low", l), ("close", c)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Column {name!r} contains NaN or infinite values.")

    if strict_ohlc:
        eps = 1e-12
        if np.any(h + eps < l):
            i = int(np.where(h + eps < l)[0][0])
            raise ValueError(f"Invalid OHLC at row {i}: high ({h[i]}) < low ({l[i]}).")
        if np.any(h + eps < np.maximum(o, c)):
            i = int(np.where(h + eps < np.maximum(o, c))[0][0])
            raise ValueError(f"Invalid OHLC at row {i}: high ({h[i]}) < max(open, close) ({max(o[i], c[i])}).")
        if np.any(l - eps > np.minimum(o, c)):
            i = int(np.where(l - eps > np.minimum(o, c))[0][0])
            raise ValueError(f"Invalid OHLC at row {i}: low ({l[i]}) > min(open, close) ({min(o[i], c[i])}).")

    return ts, o, h, l, c


def run_dataframe(
    df: pd.DataFrame,
    config: Optional[EngineV4Config] = None,
    strict_ohlc: bool = True,
) -> Dict:
    """
    Run LiquidityEngineV4 end-to-end on an OHLCV DataFrame in strictly causal order.

    Returns a dict with:
      - `engine`: live LiquidityEngineV4 instance (for inspection)
      - `ml_swings`: list of detected ML swing dicts sorted by `swing_idx`
      - `ml_swings_df`: DataFrame view of `ml_swings`
      - `trendlines`: list of all TL group dicts (active/broken/breakout/swept)
      - `consolidation`: list of consolidation patterns (active + historical)
      - `lrlr`: list of deduplicated LRLR/HRLR/SRLR pattern dicts
      - `gaps`: time-gap diagnostic report from `detect_time_gaps()`
      - `summary`: aggregate counts, runtime, bars/sec, and config snapshot
    """
    cfg = config or EngineV4Config()
    ts, o, h, l, c = validate_ohlcv_df(df, strict_ohlc=strict_ohlc)
    n = len(c)

    t0 = time.perf_counter()
    tr, pre_atr, prev_atr, gap_mask, gap_report = compute_causal_atr_features(
        h,
        l,
        c,
        timestamps=ts,
        atr_len=cfg.atr_len,
        lag_prev=cfg.atr_lag_prev,
        gap_mode=cfg.atr_gap_mode,
        expected_bar_seconds=cfg.expected_bar_seconds,
        gap_multiplier=cfg.gap_multiplier,
        cap_gap_tr_mult=cfg.cap_gap_tr_mult,
    )

    eng = LiquidityEngineV4(cfg)
    eng.set_atr_array(pre_atr)

    for i in range(n):
        eng.update_with_deriv(float(pre_atr[i]), float(prev_atr[i]), float(c[i]))
        eng.process_candle(float(o[i]), float(h[i]), float(l[i]), float(c[i]), int(ts[i]))

    elapsed = max(time.perf_counter() - t0, 1e-9)

    ml_swings = eng.get_ml_swings_summary()
    for row in ml_swings:
        sw_i = row["swing_idx"]
        cf_i = row["confirm_idx"]
        row["is_gap_open_swing"] = bool(gap_mask[sw_i]) if 0 <= sw_i < n else False
        row["is_gap_open_confirm"] = bool(gap_mask[cf_i]) if 0 <= cf_i < n else False

    ml_df = pd.DataFrame(ml_swings) if ml_swings else pd.DataFrame(
        columns=[
            "swing_idx", "confirm_idx", "swing_time", "confirm_time", "side",
            "swing_price", "window", "strength", "is_big_window", "status",
            "swept_at_candle", "distance", "n_swept", "primary_engine",
            "primary_pattern", "primary_level", "primary_pattern_id",
            "has_tl", "has_cons", "has_lrlr", "tl_n_touches", "tl_r2",
            "tl_span", "swept_patterns", "is_gap_open_swing", "is_gap_open_confirm",
        ]
    )
    trendlines = eng.get_trendline_groups()
    consolidation = eng._cons_engine.extract_all_patterns()
    lrlr = eng._extract_lrlr_patterns()

    # Keep `consolidation` status accurate with compromised keys
    for co in consolidation:
        ckey = (co["pattern_type"], co["level"])
        if ckey in eng._compromised_keys and co["status"] == "active":
            co["status"] = "compromised"

    summary = {
        "n_bars": n,
        "elapsed_sec": round(elapsed, 4),
        "bars_per_sec": round(n / elapsed, 1),
        "n_ml_swings": len(ml_swings),
        "n_ml_tl": sum(1 for r in ml_swings if r["has_tl"]),
        "n_ml_cons": sum(1 for r in ml_swings if r["has_cons"]),
        "n_ml_lrlr": sum(1 for r in ml_swings if r["has_lrlr"]),
        "n_tl_groups": len(trendlines),
        "n_cons_patterns": len(consolidation),
        "n_lrlr_patterns": len(lrlr),
        "n_gaps": gap_report["gap_count"],
        "gap_kinds": gap_report["kind_counts"],
        "atr_gap_mode": cfg.atr_gap_mode,
        "bar_index_mode": cfg.bar_index_mode,
        "tl_spec": cfg.tl_spec.name,
        "price_decimals": cfg.price_decimals,
    }

    return {
        "engine": eng,
        "ml_swings": ml_swings,
        "ml_swings_df": ml_df,
        "trendlines": trendlines,
        "consolidation": consolidation,
        "lrlr": lrlr,
        "gaps": gap_report,
        "summary": summary,
    }
