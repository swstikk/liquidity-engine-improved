"""
Smoke, time-gap, causality, schema, scale-invariance, and speed tests
for LiquidityEngineV4.

Run:
    python -m unittest discover -s tests -v
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liquidity_engine import (
    EngineV4Config,
    LiquidityEngineV4,
    compute_causal_atr_features,
    detect_time_gaps,
    load_preset,
    run_dataframe,
    validate_ohlcv_df,
)


def make_gapped_ohlcv(
    n_days: int = 16,
    base_price: float = 2500.0,
    seed: int = 7,
    include_weekend_and_overnight: bool = True,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day = datetime(2026, 2, 2, 14, 30, tzinfo=timezone.utc)  # Monday
    rows = []
    price = float(base_price)
    added = 0
    step = 0
    while added < n_days:
        if include_weekend_and_overnight and day.weekday() >= 5:
            day += timedelta(days=1)
            continue
        if include_weekend_and_overnight and added > 0:
            pct_gap = 0.008 if day.weekday() == 0 else 0.004
            price *= 1.0 + float(rng.normal(0.0, pct_gap))
        bars_per_day = 78 if include_weekend_and_overnight else 120
        for b in range(bars_per_day):
            ts = int((day + timedelta(minutes=5 * b)).timestamp())
            wave = 0.004 * np.sin(step / 8.0) + 0.0025 * np.cos(step / 19.0)
            ret = 0.25 * wave + float(rng.normal(0.0, 0.0018))
            o = price
            c = o * (1.0 + ret)
            w_up = abs(float(rng.normal(0.0, 0.0015))) * o
            w_dn = abs(float(rng.normal(0.0, 0.0015))) * o
            h = max(o, c) + w_up
            l = max(1e-6, min(o, c) - w_dn)
            rows.append((ts, o, h, l, c, 1000.0))
            price = c
            step += 1
        day += timedelta(days=1)
        added += 1
    return pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "volume"])


class TestLiquidityEngineV4(unittest.TestCase):
    def test_gap_detection_and_gap_safe_atr(self):
        df = make_gapped_ohlcv(n_days=10, base_price=20000.0, seed=11)
        ts = df["time"].to_numpy()
        rep = detect_time_gaps(ts, expected_bar_seconds=300)
        self.assertEqual(rep["gap_count"], 9)
        self.assertIn("weekend_or_holiday", rep["kind_counts"])
        self.assertIn("overnight_or_maintenance", rep["kind_counts"])

        # Force an extreme Monday opening gap (+5%) and verify intrabar_on_gap blocks ATR spike
        df_spike = df.copy()
        monday_gap_idx = next(g["bar_idx"] for g in rep["gaps"] if g["kind"] == "weekend_or_holiday")
        shift = df_spike.loc[monday_gap_idx, "open"] * 0.05
        df_spike.loc[monday_gap_idx:, ["open", "high", "low", "close"]] += shift

        h = df_spike["high"].to_numpy()
        l = df_spike["low"].to_numpy()
        c = df_spike["close"].to_numpy()
        tr_std, pre_std, _, _, _ = compute_causal_atr_features(h, l, c, timestamps=ts, gap_mode="standard")
        tr_ig, pre_ig, _, _, _ = compute_causal_atr_features(h, l, c, timestamps=ts, gap_mode="intrabar_on_gap")
        tr_cap, pre_cap, _, _, _ = compute_causal_atr_features(
            h, l, c, timestamps=ts, gap_mode="cap_on_gap", cap_gap_tr_mult=2.0
        )

        # Standard TR blows up on gap bar; intrabar_on_gap stays equal to H-L; cap_on_gap is bounded
        self.assertGreater(tr_std[monday_gap_idx], tr_ig[monday_gap_idx] * 5.0)
        self.assertAlmostEqual(tr_ig[monday_gap_idx], h[monday_gap_idx] - l[monday_gap_idx], places=6)
        self.assertLessEqual(tr_cap[monday_gap_idx], max(h[monday_gap_idx] - l[monday_gap_idx], 2.0 * pre_cap[monday_gap_idx]) + 1e-9)
        # Lag=1 causality: pre_atr[monday_gap_idx] must NOT see bar monday_gap_idx's jump yet
        self.assertAlmostEqual(pre_std[monday_gap_idx], pre_ig[monday_gap_idx], places=9)
        # Bar after gap sees the inflated TR only in standard mode
        self.assertGreater(pre_std[monday_gap_idx + 1], pre_ig[monday_gap_idx + 1] * 1.2)

    def test_smoke_with_time_gaps_and_schema(self):
        df = make_gapped_ohlcv(n_days=14, base_price=20000.0, seed=13)
        cfg = load_preset("us_indices_nasdaq_nq")
        res = run_dataframe(df, config=cfg)

        expected_top = {"engine", "ml_swings", "ml_swings_df", "trendlines", "consolidation", "lrlr", "gaps", "summary"}
        self.assertEqual(set(res.keys()), expected_top)
        self.assertGreater(res["summary"]["n_gaps"], 0)
        self.assertGreater(res["summary"]["n_ml_swings"], 0)

        required_ml_cols = {
            "swing_idx", "confirm_idx", "swing_time", "confirm_time", "side",
            "swing_price", "window", "strength", "is_big_window", "status",
            "swept_at_candle", "distance", "n_swept", "primary_engine",
            "primary_pattern", "primary_level", "has_tl", "has_cons", "has_lrlr",
            "swept_patterns", "is_gap_open_swing", "is_gap_open_confirm",
        }
        self.assertTrue(required_ml_cols.issubset(set(res["ml_swings_df"].columns)))
        for row in res["ml_swings"]:
            self.assertGreaterEqual(row["confirm_idx"], row["swing_idx"])
            self.assertGreaterEqual(row["confirm_time"], row["swing_time"])
            self.assertIn(row["side"], ("high", "low"))
            self.assertIn(row["status"], ("active", "swept"))
            self.assertGreaterEqual(row["n_swept"], 1)
            if row["has_tl"]:
                for p in row["swept_patterns"]:
                    if p["engine"] == "tl":
                        # Strict causal guard: sweep must occur strictly after last touch
                        self.assertGreater(p["distance"], 0)

    def test_strict_causality_prefix_invariance(self):
        """
        ML swings confirmed strictly before cutoff `T` must be IDENTICAL whether
        we feed bars [0..T] or [0..T+300] (no future lookahead!).
        """
        df = make_gapped_ohlcv(n_days=14, base_price=2500.0, seed=21)
        cfg = load_preset("crypto_24_7_ethusd")
        cutoff = 650

        res_short = run_dataframe(df.iloc[:cutoff].copy(), config=cfg)
        res_full = run_dataframe(df.copy(), config=cfg)

        short_map = {
            (r["swing_idx"], r["side"]): (r["confirm_idx"], r["swing_price"], r["primary_engine"], r["primary_pattern"])
            for r in res_short["ml_swings"]
        }
        full_before_cutoff = {
            (r["swing_idx"], r["side"]): (r["confirm_idx"], r["swing_price"], r["primary_engine"], r["primary_pattern"])
            for r in res_full["ml_swings"]
            if r["confirm_idx"] < cutoff
        }
        self.assertGreater(len(full_before_cutoff), 0)
        self.assertEqual(short_map, full_before_cutoff)

    def test_scale_invariance_eth_nq_fx(self):
        """
        Scaling identical OHLC dynamics from ETH (2,500) -> NQ (20,000, 8x)
        and EURUSD (1.075, 0.00043x) must detect identical swing indices and sides
        when price-relative ATR floor, fallback, slope normalization, and high precision
        are enabled.
        """
        base_df = make_gapped_ohlcv(n_days=12, base_price=2500.0, seed=33)

        def make_cfg():
            return EngineV4Config(
                atr_denom_floor=None,
                atr_denom_floor_pct=0.0002,
                tl_atr_fallback=None,
                tl_atr_fallback_pct=0.002,
                normalize_slope_score=True,
                use_atr_tl_tolerances=True,
                price_decimals=8,
                atr_gap_mode="intrabar_on_gap",
                tl_spec="OptA_TL_Pierce010_Max300",
            )

        sig_sets = {}
        for label, mult in (("ETH_2500", 1.0), ("NQ_20000", 8.0), ("EURUSD_1.075", 1.075 / 2500.0)):
            df_s = base_df.copy()
            for col in ("open", "high", "low", "close"):
                df_s[col] = df_s[col] * mult
            res = run_dataframe(df_s, config=make_cfg())
            sig_sets[label] = [(r["swing_idx"], r["side"], r["confirm_idx"], r["primary_engine"]) for r in res["ml_swings"]]

        self.assertGreater(len(sig_sets["ETH_2500"]), 0)
        self.assertEqual(sig_sets["ETH_2500"], sig_sets["NQ_20000"])
        self.assertEqual(sig_sets["ETH_2500"], sig_sets["EURUSD_1.075"])

    def test_fx_preset_preserves_5_decimals(self):
        df = make_gapped_ohlcv(n_days=12, base_price=1.0850, seed=44)
        cfg = load_preset("fx_major_eurusd")
        res = run_dataframe(df, config=cfg)
        self.assertGreater(res["summary"]["n_ml_swings"], 0)
        # Ensure prices weren't collapsed to 2 decimals like 1.08 / 1.09
        unique_prices = {r["swing_price"] for r in res["ml_swings"]}
        self.assertGreater(len(unique_prices), 3)
        has_sub_cent = any(abs(p * 100 - round(p * 100)) > 1e-6 for p in unique_prices)
        self.assertTrue(has_sub_cent, "FX prices must retain >2 decimal precision.")

    def test_validation_rejects_bad_inputs(self):
        df = make_gapped_ohlcv(n_days=2, base_price=2500.0, seed=55)
        # Duplicate timestamp
        dup = pd.concat([df.iloc[:5], df.iloc[4:5], df.iloc[5:]], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_ohlcv_df(dup)
        # Unsorted timestamp
        unsorted = df.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(ValueError):
            validate_ohlcv_df(unsorted)
        # NaN value
        bad_nan = df.copy()
        bad_nan.loc[3, "close"] = np.nan
        with self.assertRaises(ValueError):
            validate_ohlcv_df(bad_nan)
        # Invalid high < low
        bad_hl = df.copy()
        bad_hl.loc[2, "high"] = bad_hl.loc[2, "low"] - 1.0
        with self.assertRaises(ValueError):
            validate_ohlcv_df(bad_hl)
        # Unsupported bar_index_mode
        with self.assertRaises(ValueError):
            EngineV4Config(bar_index_mode="calendar_padded")

    def test_speed_and_bounded_clustering_option(self):
        df = make_gapped_ohlcv(n_days=20, base_price=2500.0, seed=99, include_weekend_and_overnight=False)
        cfg = load_preset("crypto_24_7_ethusd")
        t0 = time.perf_counter()
        res = run_dataframe(df, config=cfg)
        dt = time.perf_counter() - t0
        # 2,400 bars should easily finish in well under 5 seconds
        self.assertLess(dt, 5.0, f"Engine too slow: {dt:.2f}s for {len(df)} bars")

        cfg_b = load_preset("crypto_24_7_ethusd")
        cfg_b.use_bounded_clustering = True
        res_b = run_dataframe(df, config=cfg_b)
        self.assertGreater(res_b["summary"]["n_cons_patterns"], 0)


if __name__ == "__main__":
    unittest.main()
