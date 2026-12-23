"""
End-to-end quickstart demo using synthetic NASDAQ-style 5m OHLCV data
with BOTH overnight RTH closures and full weekend market-close gaps.

Run from the repository root:
    python examples/quickstart_synthetic_gaps.py
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Allow running directly without pip install
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liquidity_engine import load_preset, run_dataframe


def make_synthetic_nq_with_gaps(
    n_trading_days: int = 12,
    base_price: float = 20000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate realistic RTH NASDAQ (NQ) 5m bars:
      - 78 bars/day (09:30 -> 15:55 EST / 14:30 -> 20:55 UTC)
      - Overnight gap closures (17.5 hours)
      - Weekend gap closures (65.5 hours)
      - Structured oscillations so double tops/bottoms, trendlines, and sweeps form naturally
      - Realistic opening price jumps after overnight & weekend closures
    """
    rng = np.random.default_rng(seed)
    start_day = datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc)  # Monday
    rows = []
    price = float(base_price)
    day = start_day
    days_added = 0
    step = 0

    while days_added < n_trading_days:
        if day.weekday() >= 5:  # skip Saturday / Sunday
            day += timedelta(days=1)
            continue

        # Inject an overnight/weekend opening gap
        if days_added > 0:
            gap_sigma = 95.0 if day.weekday() == 0 else 45.0
            price += float(rng.normal(0.0, gap_sigma))

        for bar_in_day in range(78):
            ts = int((day + timedelta(minutes=5 * bar_in_day)).timestamp())
            # Combine multi-frequency wave + random walk so swings/TLs/equal highs form
            wave = 32.0 * np.sin(step / 9.5) + 18.0 * np.cos(step / 23.0)
            drift = 0.08 * wave + float(rng.normal(0.0, 14.0))
            o = price
            c = max(100.0, o + drift)
            wick_up = abs(float(rng.normal(0.0, 16.0)))
            wick_dn = abs(float(rng.normal(0.0, 16.0)))
            h = max(o, c) + wick_up
            l = min(o, c) - wick_dn
            vol = int(max(50, rng.normal(1800, 500) * (1.8 if bar_in_day < 4 else 1.0)))
            rows.append((ts, round(o, 2), round(h, 2), round(l, 2), round(c, 2), vol))
            price = c
            step += 1

        day += timedelta(days=1)
        days_added += 1

    return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])


def main():
    df = make_synthetic_nq_with_gaps(n_trading_days=12, base_price=20000.0, seed=42)
    cfg = load_preset("us_indices_nasdaq_nq")
    result = run_dataframe(df, config=cfg)

    s = result["summary"]
    print("=== LiquidityEngineV4 Quickstart (Synthetic NQ w/ Overnight + Weekend Gaps) ===")
    print(f"Bars processed : {s['n_bars']} ({s['elapsed_sec']:.3f}s -> {s['bars_per_sec']:.0f} bars/s)")
    print(f"Detected gaps  : {s['n_gaps']} {s['gap_kinds']}")
    print(f"ATR gap mode   : {s['atr_gap_mode']} | bar_index_mode: {s['bar_index_mode']}")
    print(f"TL spec        : {s['tl_spec']}")
    print(f"TL groups      : {s['n_tl_groups']}")
    print(f"Cons patterns  : {s['n_cons_patterns']}")
    print(f"LRLR patterns  : {s['n_lrlr_patterns']}")
    print(f"ML swings      : {s['n_ml_swings']} (TL={s['n_ml_tl']}, Cons={s['n_ml_cons']}, LRLR={s['n_ml_lrlr']})")

    if not result["ml_swings_df"].empty:
        cols = [
            "swing_idx", "confirm_idx", "side", "swing_price", "window",
            "primary_engine", "primary_pattern", "primary_level",
            "is_gap_open_swing", "is_gap_open_confirm",
        ]
        print("\nFirst 10 detected ML swings:")
        print(result["ml_swings_df"][cols].head(10).to_string(index=False))

    if result["gaps"]["gaps"]:
        print("\nFirst 5 detected market-closure gaps:")
        for g in result["gaps"]["gaps"][:5]:
            hrs = g["gap_seconds"] / 3600.0
            print(f"  bar {g['bar_idx']:>4}: +{hrs:5.1f}h (~{g['missed_bars_est']} missed 5m bars) [{g['kind']}]")


if __name__ == "__main__":
    main()
