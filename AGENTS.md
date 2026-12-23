# AGENTS.md — AI Coding Agent Guide

Read this file before modifying anything in this repository.

## 1. What This Repo Is

A clean, standalone, pure-Python (`numpy` + `pandas`) **V4 Liquidity & Manipulation-Leg (ML) Swing Engine** (`liquidity_engine/`). It detects equal-high/low consolidation pools, sloped trendlines, LRLR/HRLR/SRLR structures, and the confirmed ML swings that sweep them — strictly incrementally, bar by bar, with zero lookahead.

## 2. Canonical Entry Points

| Task | Call |
| --- | --- |
| Run full DataFrame | `liquidity_engine.run_dataframe(df, config=load_preset("..."))` |
| Load preset | `liquidity_engine.load_preset("crypto_24_7_ethusd" \| "us_indices_nasdaq_nq" \| "fx_major_eurusd" \| path)` |
| Detect gaps only | `liquidity_engine.detect_time_gaps(timestamps, expected_bar_seconds=300, gap_multiplier=1.5)` |
| Causal gap-safe ATR | `liquidity_engine.compute_causal_atr_features(h, l, c, timestamps=ts, gap_mode="intrabar_on_gap")` |
| Low-level streaming | `eng = LiquidityEngineV4(cfg); eng.set_atr_array(pre_atr); eng.update_with_deriv(pre_atr[i], prev_atr[i], c[i]); eng.process_candle(o[i], h[i], l[i], c[i], ts[i])` |
| Core engine file | `liquidity_engine/engine_v4.py` |
| Config / presets | `liquidity_engine/config.py`, `configs/*.json` |
| Demo | `examples/quickstart_synthetic_gaps.py` |
| Regression suite | `python -m unittest discover -s tests -v` |

> **Do NOT edit `base_engine.py` or `tl_engine.py` expecting V4 changes.** Those are retained for reference only. V4 uses `LiquidityEngineV4` + `ExcurSplitConsEngine` + its internal `_tl_step` engine in `liquidity_engine/engine_v4.py`.

## 3. Input DataFrame Contract (`validate_ohlcv_df`)

| Column | Type / Unit | Rules |
| --- | --- | --- |
| `time` | Unix seconds, Unix ms (auto-scaled if median `> 1e11`), or `datetime64` (UTC-converted) | **Strictly ascending**, no duplicates, no NaN/inf |
| `open`, `high`, `low`, `close` | Finite floats | No NaN/inf; `high >= max(open, close)`, `low <= min(open, close)`, `high >= low` (when `strict_ohlc=True`) |
| `volume` | Optional | Not consumed by core detector |

**Do not forward-fill or insert synthetic flat bars across market closures** — keep real traded bars only (`bar_index_mode="gap_compressed"`).

## 4. Output Schema (`run_dataframe`)

Top-level dict keys:
- `engine`: live `LiquidityEngineV4` instance
- `ml_swings`: `list[dict]`, sorted by `swing_idx`
- `ml_swings_df`: `pd.DataFrame` view of `ml_swings`
- `trendlines`: `list[dict]` (all `TrendlineGroup`s: `group_id`, `side`, `status` in `active|broken|breakout|swept`, `n_touches`, `touch_indices`, `touch_prices`, `touch_timestamps`, `slope`, `intercept`, `r_squared`, `score`, `direction`, `candle_span`, `mitigated_at_candle`, `mitigated_reason`, `mitigated_swing_idx`, `mitigated_swing_price`)
- `consolidation`: `list[dict]` (`pattern_id`, `pattern_type` `bsl|ssl`, `pattern_name`, `level`, `avg_price`, `min_price`, `max_price`, `n_swings`, `swing_indices`, `swing_prices`, `candle_span`, `tightness`, `status` in `active|compromised|broken|swept|breakout`, `event_candle`)
- `lrlr`: `list[dict]` (deduplicated `lrlr|hrlr|srlr` patterns with `major_idx`, `major_price`, `minor_idx`, `minor_price`, `third_idx`, `ratio`, `points`, `status`, `overlap_with_cons`, `overlap_with_tl`, `is_sweeping`, `swept_targets`)
- `gaps`: dict from `detect_time_gaps()` (`expected_bar_seconds`, `gap_multiplier`, `gap_count`, `gap_mask`, `gaps`, `kind_counts`)
- `summary`: aggregate counts, `elapsed_sec`, `bars_per_sec`, active config fields

Each row in `ml_swings` / `ml_swings_df`:

| Field | Meaning |
| --- | --- |
| `swing_idx` | Bar index of the swing extreme itself (**NOT when it became known!**) |
| `confirm_idx` | **First causal bar index** when this ML swing was known (typically `>= swing_idx + 5`) — **always enter/act at `>= confirm_idx + 1`!** |
| `swing_time`, `confirm_time` | Unix UTC seconds at `swing_idx` and `confirm_idx` |
| `side` | `"high"` (BSL/resistance sweep) or `"low"` (SSL/support sweep) |
| `swing_price` | Extreme price rounded to `cfg.price_decimals` |
| `window` | Max confirmed LRLR swing window (`5, 10, 15, 20, 30, 40, 50`) — upgraded causally up to `swing_idx + 55` |
| `strength` | `min(3, n_swept + (1 if is_big_window else 0))` |
| `is_big_window` | `window >= cfg.ml_big_window_threshold` (default `20`) |
| `status`, `swept_at_candle` | `"active"` until a later bar breaks `swing_price`, then `"swept"` |
| `distance` | Bars from pattern's last touch / break to `swing_idx` (`> 0` for TL sweeps) |
| `n_swept`, `swept_patterns` | Count and list of swept pool dicts (`engine`, `pattern_id`, `pattern_name`, `level`, `distance`, plus `n_t`, `r2`, `span` for `tl`) |
| `primary_engine`, `primary_pattern`, `primary_level`, `primary_pattern_id` | Fields from `swept_patterns[0]` |
| `has_tl`, `has_cons`, `has_lrlr` | Boolean engine membership flags |
| `tl_n_touches`, `tl_r2`, `tl_span` | Metadata of first TL entry (0 if no TL) |
| `is_gap_open_swing`, `is_gap_open_confirm` | `True` if `swing_idx` or `confirm_idx` is the first traded bar after a detected time gap |

## 5. Strict Causality Rules (Do Not Violate!)

1. **Trade/signal timing:** Never reference `swing_idx` directly in backtests or live trading. A swing at `swing_idx` is only known at `confirm_idx` (and fillable at `confirm_idx + 1` open).
2. **Pre-candle ATR (`lag=1`):** `pre_atr[i]` must ONLY average closed bars `< i`. Never include bar `i`'s high/low/close in bar `i`'s tolerances.
3. **TL chronological guard:** Every TL sweep must satisfy `last_touch < swing_idx` (`distance > 0`).
4. **Window upgrades:** `ml.window` can upgrade asynchronously from `5` to `10..50` as future bars arrive (up to `swing_idx + 55`). For strict real-time backtests, record `window` at `confirm_idx`, not the final post-run value!
5. **Always re-run `test_strict_causality_prefix_invariance`** after ANY edit to detection logic.

## 6. Known Gotchas & Time-Gap Checklist

- **Bar index vs wall-clock:** `process_candle(..., ts)` stores `ts` for reporting only; ALL lookbacks, expiries, slopes (`slope * idx + intercept`), and cooldowns use gap-compressed bar count `idx`.
- **Opening-gap ATR spikes:** Use `atr_gap_mode="intrabar_on_gap"` (or `"cap_on_gap"`) for NASDAQ/futures/stocks/FX. Leave `"standard"` only for 24/7 crypto parity.
- **Hardcoded ETH floors & rounding:** Default `EngineV4Config` keeps `atr_denom_floor=0.5`, `tl_atr_fallback=5.0`, `price_decimals=2`, `normalize_slope_score=False`, `use_atr_tl_tolerances=False` for exact 2024–2026 ETH parity. For **any other asset**, set `atr_denom_floor=None`, `tl_atr_fallback=None`, `normalize_slope_score=True`, `use_atr_tl_tolerances=True`, and appropriate `price_decimals` (`5` for EURUSD, `3` for JPY, `2` for NQ/ETH).
- **LRLR `%` thresholds:** `lrlr_min_leg_pct=1.5` and `lrlr_price_tol_pct=2.0` are ETH-tuned; they suppress intraday LRLR patterns on lower-volatility FX/indices unless lowered (already adjusted in `configs/us_indices_nasdaq_nq.json` and `configs/fx_major_eurusd.json`).
- **Premature micro-exit trap:** Using dense V4 `W=5` opposite swings as trade exits cuts winner holding time drastically compared to macro (`W>=15`) or HTF exits. Keep entry detection and exit structure decoupled.
- **Secret hygiene:** Never commit `.env`, root `/config.py`, tokens, PATs, or large raw OHLC datasets (`.csv`, `.npz`, `.pkl`, large `.json`). Note `liquidity_engine/config.py` is safe pure-dataclass config.

## 7. Prioritized Improvement Backlog (Safe Next Experiments)

Run `python -m unittest discover -s tests -v` before and after every experiment, and evaluate any parameter change strictly out-of-sample (walk-forward / blind lockbox):

1. **Per-session reset / gap-aware swing & expiry option (High value for RTH NASDAQ):** Add an opt-in `session_reset_on_gap` or `max_gap_hours_for_tl` check so a Monday morning open does not immediately trigger stale Friday trendlines across a `65h` gap. Measure false-positive rate vs recall on real NQ/MNQ data.
2. **Gap-open sweep filter:** Add an optional flag/attribute measuring whether a level was crossed *purely by an opening price gap* (`open` jumped over `level` without continuous trade-through) vs traded through intrabar — useful for filtering overnight stop-runs vs opening imbalances.
3. **Closed-form OLS trendline refit:** Compare the current 2-point anchor line against OLS refit across the full touch set (tested experimentally in prior research; verify impact on `r_squared` and sweep timing on NASDAQ/FX).
4. **Soft vs hard `compromised` classification:** Currently any intermediate `close > level` (BSL) or `high > level + tol` permanently marks `(type, level)` compromised (mitigated partly by V3 excursion prefix pruning). Experiment with distinguishing `soft_compromised` (single marginal breach `< break_tol`) vs `hard_compromised` (sustained multi-bar acceptance), keyed by cluster swing set rather than rounded `(type, level)`.
5. **Bounded clustering (`use_bounded_clustering=True`) + max swing age:** Already wired as an opt-in flag (`cluster_bounded`). Test adding `max_swing_age` (e.g., `250–300` bars) to expire stale swings in `_active_highs` / `_active_lows` on multi-week FX/NQ charts.
6. **Point-in-time `window_at_confirm` snapshot:** Store `window_at_confirm` alongside the eventually-upgraded `window` so ML feature builders cannot accidentally leak post-confirm upgrades (`window=20..50` confirmed up to `55` bars later).
7. **ATR-native `trendline_detector` tolerances & `tl_spec` tuning:** Sweep `pierce_atr`, `max_age`, `fit_tol_pct`/`over_tol_pct`/`close_tol_pct`, and `use_atr_tl_tolerances=True` out-of-sample on NQ (RTH vs Globex) and EURUSD (London/NY sessions).
8. **Vectorized / Numba inner loop optimization:** `_clean_cluster_suffixes` and `_tl_step`'s pair search dominate CPU time on multi-year 1m/5m histories; benchmark on 200k+ bars before optimizing.
