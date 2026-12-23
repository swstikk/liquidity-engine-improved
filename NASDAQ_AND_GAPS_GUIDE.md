# NASDAQ, Equities, Gold & FX Adaptation Guide (Time Gaps)

This engine was battle-tested on **24/7 continuous ETHUSD 5m** candles (`288` bars/day, `0` gaps). Adapting it to **NASDAQ (`NQ`/`MNQ`/`QQQ`/`NDX`)**, stocks, gold (`GC`/`XAUUSD`), or **FX (`EURUSD`/`GBPUSD`/`USDJPY`)** requires understanding **four exact things**:

1. **Bar-index compression across time gaps**
2. **Opening-gap TR / ATR(14) explosions**
3. **Price-scale, volatility, and decimal rounding differences**
4. **RTH vs ETH session choice & out-of-sample calibration**

---

## 1. Exact Time-Gap Behavior Inside the Engine

`process_candle(o, h, l, c, ts)` stores `ts` in `_ts_buf` and swing objects for reporting **only**. Every mathematical calculation runs on sequential integer bar index `idx` (`bar_index_mode="gap_compressed"`):

| Component | Internal Mechanism | Impact Across Overnight / Weekend Gaps |
| --- | --- | --- |
| `SwingDetector` & `LRLREngine` | Symmetric windows `5, 10, 15, 20, 30, 40, 50` in **bars** | Friday close bar and Monday open bar are adjacent (`idx` and `idx+1`). Swings near the close confirm using the next session's open bars. |
| Trendline projection | `proj = slope * idx + intercept` | Matches TradingView's compressed "bars" axis (straight lines across closures). Does **not** project by wall-clock elapsed seconds. |
| Trendline expiry (`max_age`) | `idx - lt > max_age` | See bar-count vs trading-day table below! |
| Broken-TL buffer (`_tl_buf`) | `idx - bc > 17`, confirm `>= 6`, `k_sw` window `[bc-1, bc+9)` | Can span across a daily maintenance break or RTH close if a level breaks in the last 15–30 minutes of a session. |
| Consolidation pending | `min_wait = 10` bars | Breaks in the last 50 minutes of RTH resolve at the next morning's open. |
| Zone cooldowns | `144` / `288` bars | Much longer in wall-clock days on RTH than on 24/7 crypto! |
| `LRLR` `RATIO_MAX_DIST` | `50, 75, 100, 125` bars | Pairs swings across overnight/weekend closures without reset. |
| Opening price jumps | `high > level + tol` / `low < level - tol` | An overnight gap can jump past an active `cons`, `tl`, or `ml` level on bar 1 of the session, immediately triggering `broken` / `swept` / `deep_swept` (even without trading through the level intrabar). |

### Bar-Count vs Wall-Clock Conversion (5m Bars)

| Parameter (bars) | ETHUSD 24/7 (`288`/day) | NQ Globex ~23/5 (`276`/day) | NQ/QQQ RTH (`78`/day) | EURUSD 24/5 (`288`/day) |
| --- | --- | --- | --- | --- |
| `swing_lookback = 5` | 25 min | 25 min | 25 min | 25 min |
| `cons_pending_min_wait = 10` | 50 min | 50 min | 50 min | 50 min |
| `zone_cooldown_bars = 144` | 12.0 h | ~12.5 h | **1.85 trading days** | 12.0 h |
| `comp_cooldown_bars = 288` | 24.0 h | ~25.0 h | **3.69 trading days** | 24.0 h |
| `max_age = 300` (`Pierce010_Max300`) | 25.0 h | ~26.1 h | **3.85 trading days** | 25.0 h |
| `max_age = 700` (`OptA_V4TL_Current`) | 58.3 h | ~2.54 trading days | **8.97 trading days** | 58.3 h |
| `LRLR window = 50` | 4.2 h | 4.3 h | **5.4 h (nearly full day!)** | 4.2 h |

> **Tip for RTH-only (`QQQ`, `NDX`, stocks):** If you want a `~1–2` trading-day cooldown instead of `3.7` days, consider reducing `zone_cooldown_bars` to `~78` (1 session), `comp_cooldown_bars` to `~156` (2 sessions), and `tl_spec.max_age` to `~156–234` (2–3 sessions). Always validate out-of-sample.

---

## 2. Opening-Gap TR & ATR(14) Spike Problem (And Our Fix)

Standard True Range is:

```text
TR[i] = max(high[i] - low[i], |high[i] - close[i-1]|, |low[i] - close[i-1]|)
```

Suppose `NQ` closes Friday at `20,000` with a normal 5m ATR of `20 pts` (`0.10%`), and opens Monday at `20,250` (`+250 pts` gap, `25 pt` candle range):
- **`atr_gap_mode="standard"`:** `TR[i] = 250` (`12.5×` normal!). For the next **14 bars (70 minutes)**, `ATR(14)` jumps from `20` to `~36.4 pts` (`+82%`), AND `d_atr` spikes violently — blowing out `cons_tol`, `break_tol`, and `ml_tol` right during the prime 09:30–10:40 ET New York open!
- **`atr_gap_mode="intrabar_on_gap"` (Recommended for NQ / FX / Stocks):** Uses `TR[i] = high[i] - low[i]` (`25 pts`) whenever `detect_time_gaps()` flags bar `i` as opening after a closure (`dt > expected_bar_seconds * gap_multiplier`). `ATR(14)` stays anchored to live intraday volatility.
- **`atr_gap_mode="cap_on_gap"`:** Keeps gap information bounded at `max(high-low, cap_gap_tr_mult * pre_atr[i])` (strictly causal — depends only on prior bars `< i`).

Every row returned in `result["ml_swings"]` also includes `is_gap_open_swing` and `is_gap_open_confirm` so downstream strategies can inspect or filter signals directly touching opening gaps.

---

## 3. Scale-Invariance Math (`$2,500` ETH vs `20,000` NQ vs `1.08` EURUSD)

Why naive defaults break on NASDAQ or FX — and how the presets fix every single one:

| Mechanism | Legacy / ETH Default | Why It Breaks on Other Assets | Fix in `us_indices_nasdaq_nq` / `fx_major_eurusd` |
| --- | --- | --- | --- |
| `atr_denom_floor` | `0.5` (absolute $) | On EURUSD (`ATR ≈ 0.0005`), `max(ATR, 0.5)` is **1,000× too large**, killing `d_atr / denom` scaling completely! | Set `atr_denom_floor: null`, use `atr_denom_floor_pct` (`0.0002` NQ, `0.0001` FX) |
| `tl_atr_fallback` | `5.0` (absolute $) | On EURUSD (`1.08`), `5.0` fallback = `50,000 pips`! | Set `tl_atr_fallback: null`, use `tl_atr_fallback_pct` (`0.002` NQ, `0.0008` FX) |
| `price_decimals` | `2` (`round(p, 2)`) | Collapses `1.0812` and `1.0849` into `1.08` (`37-pip` destruction!) | Set `5` for FX majors, `3` for JPY pairs, `2` for NQ/ETH |
| `compute_score` slope bonus | `0.01 < \|slope\| < 5.0` | Raw price/bar misses FX (`0.0001`) and steep NQ (`> 5.0`) | Set `normalize_slope_score: true` (`4e-6 < \|slope\|/avg_price < 2e-3`) |
| TL fit/over/close tolerances | Fixed `0.40% / 0.25% / 0.10%` | `0.40%` = `43 pips` on EURUSD & `80 pts` on NQ — far too wide in calm sessions | Set `use_atr_tl_tolerances: true` (scales off dynamic `cons_tolerance_pct`) |
| `lrlr_min_leg_pct` / `price_tol_pct` | `1.5% / 2.0%` | Suppresses intraday LRLR legs on lower-vol FX/indices | Lowered to `0.45% / 0.80%` (NQ) and `0.20% / 0.40%` (FX) |

With those flags enabled, `tests/test_smoke_and_gaps.py::test_scale_invariance_eth_nq_fx` confirms that multiplying an entire OHLCV series from **`2,500` → `20,000` (`8×`)** or **`1.075` (`0.00043×`)** produces **100% identical** ML swing indices, confirm indices, sides, and engines!

---

## 4. RTH vs ETH Choice (NQ / MNQ / ES / QQQ)

- **CME Globex (~23/5, `NQ` / `MNQ`):** Best match to the engine's continuous structure — London/Asia session highs & lows naturally become clean BSL/SSL liquidity pools swept during the 09:30 ET NY open! Use `expected_bar_seconds: 300`, `gap_multiplier: 1.5`, `atr_gap_mode: "intrabar_on_gap"`. Remember to use **continuous back-adjusted or ratio-adjusted futures** (do **not** feed raw unadjusted contract-roll price jumps without flagging roll bars!).
- **RTH Only (`09:30–16:00 ET`, `QQQ` / `NDX` / individual stocks):** Clean institutional flow, zero thin overnight wicks, **78 × 5m bars/day**. Adjust `zone_cooldown_bars`, `comp_cooldown_bars`, and `tl_spec.max_age` downward if you prefer shorter multi-day horizons.
- **FX (`24/5`, `EURUSD` / `GBPUSD` / `USDJPY`):** Watch the daily **17:00 ET rollover spread spike** (some feeds print fake wide wicks for 1–2 bars with near-zero volume). Either filter anomalous rollover wicks carefully or consider `use_bounded_clustering: true` + `atr_gap_mode: "intrabar_on_gap"`. Always set `price_decimals: 5` (`3` for JPY pairs).
- **DST (Daylight Saving Time):** Convert ALL timestamps to **UTC** before calling `run_dataframe()`. Never pass naive local exchange timestamps — DST fall-back creates duplicate timestamps that `validate_ohlcv_df()` will reject!

---

## 5. Recommended Validation Checklist Before Live Trading

1. **Gap & data hygiene audit:** Inspect `result["gaps"]` — verify gap counts match expected weekends/holidays/maintenance (no random missing provider outages masquerading as overnight gaps).
2. **Contract-roll audit (futures):** Ensure futures roll jumps aren't creating fake `equal_highs` breaks or massive swings.
3. **Visual sanity check:** Plot 2–4 weeks of detected `ml_swings` (marking `swing_idx` AND `confirm_idx` separately!), `trendlines`, and `consolidation` levels over candles on the target ticker. Check especially **09:30 ET opens** and **Monday opens**.
4. **Decoupled exit warning:** Never blindly exit reversal trades on every opposite `W=5` ML swing — prior 2026 ETH research showed denser high-sensitivity sweeps improve *standalone reversal accuracy* while prematurely cutting winners when used directly as trade exits. Test macro (`W>=15`) or HTF exits separately.
5. **Strict chronological walk-forward:** Split Train / Val / Blind Lockbox by date. Always enter at `>= confirm_idx + 1` open with realistic slippage/commissions (especially during 09:30 ET opening volatility on NQ or 17:00 ET rollover on FX).
