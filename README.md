# Liquidity Engine (Improved V4)

Standalone, pure-Python (`numpy` + `pandas`) implementation of the finalized **V4 Liquidity & Manipulation-Leg (ML) Swing Engine** — refactored with zero hardcoded paths, zero exchange/API dependencies, zero global monkey-patching, scale-invariant presets for **Crypto / NASDAQ / FX**, and built-in **time-gap diagnostics & gap-safe causal ATR**.

It detects four interacting market-structure layers incrementally, one closed candle at a time, with **strict zero-lookahead causality**:

1. **Equal Highs / Lows Consolidation Clusters** (BSL/SSL, `double_top/bottom`, `triple_top/bottom`, `equal_highs_N` / `equal_lows_N`) with split break tolerance, excursion-aware prefix pruning, and ultra-tight reserve double-top/bottom detection.
2. **Sloped Trendlines** (clean interior-fit resistance/support trendlines with projected-line sweep detection, broken-TL confirmation buffer, strict `last_touch < swing_idx` causality, and breakout vs sweep resolution).
3. **Multi-Window LRLR / HRLR / SRLR** liquidity structures across windows `(5, 10, 15, 20, 30, 40, 50)` and ratios `(20,5)`, `(30,10)`, `(40,15)`, `(50,20)`.
4. **Manipulation-Leg (ML) Swings** — confirmed swing highs/lows that sweep one or more active/buffered liquidity pools (`cons`, `tl`, `lrlr`), tracked with `confirm_idx`, `strength`, `window`, `distance`, and sweep lifecycle (`active` → `swept`).

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                 # Optional: editable package install
```

Requires **Python 3.10+**, `numpy>=1.24`, and `pandas>=2.0`.

---

## 10-Line Quickstart

```python
import pandas as pd
from liquidity_engine import load_preset, run_dataframe

df = pd.read_csv("your_5m_ohlcv.csv")  # columns: time, open, high, low, close [, volume]
cfg = load_preset("us_indices_nasdaq_nq")  # or "crypto_24_7_ethusd" / "fx_major_eurusd"
result = run_dataframe(df, config=cfg)

print(result["summary"])
print(result["ml_swings_df"].head(10))
```

Or run the self-contained synthetic demo (includes **overnight + weekend market-close gaps**):

```bash
python examples/quickstart_synthetic_gaps.py
```

---

## Presets & Asset-Class Adaptation

| Preset | File | Market Hours | `atr_gap_mode` | `price_decimals` | `tl_spec` | Scale-Invariant Flags |
| --- | --- | --- | --- | --- | --- | --- |
| **Crypto (24/7 ETHUSD 5m)** | `configs/crypto_24_7_ethusd.json` | 24/7 continuous | `standard` | `2` | `OptA_V4TL_Current` | Exact 2024–2026 parity (`atr_denom_floor=0.5`, `tl_atr_fallback=5.0`) |
| **US Indices (NQ/MNQ/QQQ 5m)** | `configs/us_indices_nasdaq_nq.json` | RTH / Globex (gapped) | `intrabar_on_gap` | `2` | `OptA_TL_Pierce010_Max300` | `atr_denom_floor=null`, `tl_atr_fallback=null`, `normalize_slope_score=true`, `use_atr_tl_tolerances=true` |
| **FX Majors (EURUSD/GBPUSD 5m)** | `configs/fx_major_eurusd.json` | 24/5 (weekend gaps) | `intrabar_on_gap` | `5` (use `3` for JPY) | `OptA_TL_Pierce010_Max300` | `atr_denom_floor=null`, `tl_atr_fallback=null`, `normalize_slope_score=true`, `use_atr_tl_tolerances=true` |

> **Important:** `crypto_24_7_ethusd.json` is calibrated and parity-verified on real 2024–2026 ETHUSD 5m bars (`288,037` total bars across lockbox + 2026 research). The NASDAQ and FX presets are **clean, scale-invariant starting points** — re-calibrate `%` caps, `lrlr_min_leg_pct`, and `tl_spec.max_age` out-of-sample on your target ticker and timeframe (see [`NASDAQ_AND_GAPS_GUIDE.md`](NASDAQ_AND_GAPS_GUIDE.md)).

---

## Time-Gap Behavior Summary

Markets like **NASDAQ, equities, futures, gold, and FX** close overnight, for daily maintenance, and on weekends.

- The core engine indexes bars sequentially (`bar_index_mode="gap_compressed"`, `0..N-1`) — it **does not insert synthetic flat candles** across closures, so swing windows and trendline slopes behave like a TradingView bar-axis chart.
- `run_dataframe()` automatically calls `detect_time_gaps()` and flags `is_gap_open_swing` / `is_gap_open_confirm` on every ML swing, plus returns full gap metadata in `result["gaps"]`.
- `atr_gap_mode="intrabar_on_gap"` (enabled in NASDAQ & FX presets) replaces opening-gap True Range `max(H-L, |H-prevC|, |L-prevC|)` with `H-L` on gap-open bars so a single weekend/overnight jump does **not** explode `ATR(14)` and `dATR` for the next 14+ candles.
- Read [`NASDAQ_AND_GAPS_GUIDE.md`](NASDAQ_AND_GAPS_GUIDE.md) for the exact bar-count-vs-wall-clock conversion table, session-open spike checklist, and FX decimal gotchas.

---

## Repository Layout

```text
liquidity-engine-improved/
├── liquidity_engine/
│   ├── __init__.py              # Public API exports (v4.0.0)
│   ├── config.py                # EngineV4Config, TLSpec, verified TL_SPECS
│   ├── gaps.py                  # detect_time_gaps & causal gap-safe ATR(14)
│   ├── runner.py                # validate_ohlcv_df, load_preset, run_dataframe
│   ├── engine_v4.py             # LiquidityEngineV4 & ExcurSplitConsEngine
│   ├── consolidation_detector.py# PatternEvent, fast_cluster_by_price, cluster_bounded
│   ├── cons_engine.py           # IncrementalConsEngine (base for ExcurSplitConsEngine)
│   ├── trendline_detector.py    # Trendline, TrendlineGroup, mitigation & scoring
│   ├── tl_engine.py             # Legacy V2 IncrementalTLEngine (reference only)
│   ├── lrlr_engine.py           # Multi-window LRLR / HRLR / SRLR engine
│   ├── swing_detector.py        # Incremental symmetric swing detector
│   ├── data_manager.py          # MLSwing (configurable price_decimals) & DataManager
│   └── base_engine.py           # Base LiquidityEngineV2 (reference only)
├── configs/
│   ├── crypto_24_7_ethusd.json
│   ├── us_indices_nasdaq_nq.json
│   └── fx_major_eurusd.json
├── examples/
│   └── quickstart_synthetic_gaps.py
├── tests/
│   └── test_smoke_and_gaps.py
├── AGENTS.md                    # Concise guide for AI coding agents
├── ARCHITECTURE.md              # Pipeline diagrams, config reference, V2->V4 fixes
├── NASDAQ_AND_GAPS_GUIDE.md     # Deep guide for NQ/MNQ/QQQ/FX/time gaps
├── pyproject.toml
└── requirements.txt
```

---

## Documentation Guide

- **Humans & researchers:** start with [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`NASDAQ_AND_GAPS_GUIDE.md`](NASDAQ_AND_GAPS_GUIDE.md).
- **AI coding agents (Cursor / Claude Code / Codex / Antigravity):** read [`AGENTS.md`](AGENTS.md) first.

---

## Verification Status

Run the test suite locally:

```bash
python examples/quickstart_synthetic_gaps.py
python -m unittest discover -s tests -v
```

Latest verified results:
- `examples/quickstart_synthetic_gaps.py`: exits `0` — 936 synthetic RTH NQ bars with 9 overnight + 2 weekend gaps processed in `0.446s` (`2,099 bars/s`).
- `tests/test_smoke_and_gaps.py`: `7/7` tests passed in `4.04s` (gap detection & gap-safe ATR, gap smoke + schema + causal TL distance, strict prefix causality invariance, ETH `2500` / NQ `20000` / EURUSD `1.075` scale invariance, 5-decimal FX precision, input validation, speed & `cluster_bounded`).
- **Real-data parity check** (vs reference `engine_v4_resumable.Eng` on 5,000 real ETHUSD 5m bars from Oct 2026):
  - `OptA_V4TL_Current`: `125 / 125` ML swings, **`EXACT_MATCH=True`** (`3.39s` vs `3.76s` original)
  - `OptA_TL_Pierce010_Max300`: `134 / 134` ML swings, **`EXACT_MATCH=True`** (`3.40s` vs `3.81s` original)
  - Exact tuple matched on every swing: `(swing_idx, confirm_idx, side, swing_price, window, n_swept, primary_engine, primary_pattern, primary_level)`.
