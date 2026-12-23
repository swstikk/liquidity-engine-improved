# Architecture — Liquidity Engine V4

## 1. End-to-End Pipeline (Per Closed Bar `i`)

```mermaid
flowchart TD
    A["Causal pre-candle ATR update<br/>update_with_deriv(pre_atr[i], prev_atr[i], close[i])"] --> B["Store OHLC & ts<br/>bar_idx = _candle_count"]
    B --> C["SwingDetector.feed_candle(h, l, ts)<br/>symmetric window=5 + 2-bar equal-extreme tie-break"]
    C --> D{"New swing<br/>nh or nl?"}
    D -- Yes --> E["Reserve detector _check_res()<br/>ultra-tight <=0.05% double-top/bottom<br/>with 144/288-bar zone cooldowns"]
    D -- Yes --> F["ExcurSplitConsEngine.process_swing()<br/>deep_mult=2.0 + excursion prefix pruning<br/>+ fast_cluster_by_price / cluster_bounded"]
    D -- No --> G["LRLREngine.process_candle(o, h, l, c)<br/>windows 5..50, ratios (20,5)..(50,20)"]
    E --> F
    F --> G
    G --> H["_apply_compromised_fast()<br/>tol-independent OHLC span cache<br/>+ log newly compromised zones"]
    H --> I["_scan_ml_fast()<br/>active cons + active LRLR + _broken_pattern_buffer"]
    I --> J["ExcurSplitConsEngine.check_candle()<br/>uses split break_tolerance_pct<br/>buffers cons_broken / cons_swept / cons_breakout"]
    J --> K["Clean V4 Trendline _tl_step()<br/>1. Resolve _tl_buf broken TLs (strict lt < k_sw)<br/>2. Build interior TLs (max_search=12, R2>=0.70)<br/>3. Advance active/broken TLs (max_age, confirm_close)"]
    K --> L["_check_ml_sweep() & _update_ml_windows()<br/>active-only & pending-window-only lists"]
    L --> M["Record ml_confirm_idx[k] = i<br/>+ log cons zone cooldown"]
    M --> N{"New LRLR<br/>pattern?"}
    N -- Yes --> O["_check_overlap() & _check_lrlr_sweep()"]
    N -- No --> P["Done for bar i"]
    O --> P
```

---

## 2. Sub-Engines & Mechanics

### 2.1 Shared Swing Detection (`swing_detector.py` + V3 tie-break in `engine_v4.py`)
- Symmetric window `lookback = 5` (confirmed at bar `i + 5`).
- With `equal_extreme_tiebreak=True` (default in V3/V4), 2-candle flat-top or flat-bottom plateaus confirm on the **rightmost** bar (`count <= 2 and val not in right_slice`) rather than dropping both bars.

### 2.2 Causal ATR(14) + Derivative Scaling (`gaps.py` + `engine_v4.py`)
- Strictly lag-1: `pre_atr[i] = mean(TR[i-14 : i])`, `prev_atr[i] = mean(TR[i-19 : i-5])`.
- Expansion factor:
  - `d_atr = max(0, pre_atr - prev_atr)`
  - `denom = max(pre_atr, atr_denom_floor)` *(ETH parity: `0.5`)* **or** `max(pre_atr, close * atr_denom_floor_pct, 1e-12)` *(scale-invariant presets)*
  - `scale = 1.0 + deriv_gain * (d_atr / denom)`
- Separate tolerance bands (`%` of price, clamped to `[min_*, max_*]`):
  - `cons_tolerance_pct`: `k_cons * pre_atr / close * 100` (clustering width)
  - `break_tolerance_pct`: `k_break * scale * pre_atr / close * 100` (break/sweep trigger)
  - `_dynamic_ml_tol_pct`: `k_ml * scale * pre_atr / close * 100` (ML sweep pierce threshold)
  - `tl_tolerance_pct`: `k_tl * pre_atr / close * 100` (used directly when `use_atr_tl_tolerances=True` via scaled `fit/over/close` ratios)

### 2.3 Consolidation (`consolidation_detector.py`, `cons_engine.py`, `ExcurSplitConsEngine`)
- **Clustering:** `fast_cluster_by_price` (exact running-sum equivalent of greedy `cluster_by_price`) by default, or opt-in `cluster_bounded` (anchors each cluster to its seed price `cur[0].price` to prevent greedy chaining drift).
- **Deep-sweep exclusion:** `deep_mult = 2.0` (tightened from V2's `5.0`) removes swings deeply exceeded by newer swings.
- **Excursion-aware prefix pruning (`_clean_cluster_suffixes`):** If a cluster's full span had an intermediate close beyond its boundary, checks whether dropping stale prefix swing(s) leaves a clean suffix preceded by a genuine excursion (`> excur_mult * cons_tol`). Prevents stale old touches from poisoning a fresh double/triple top or bottom as `compromised`.
- **Span memoization (`_span_mm` & `_comp_span_cache`):** Caches `(max_h, min_l, max_c, min_c)` per `(start, end)` **without** `tol_pct` in the cache key.
- **Pending break resolution:** `check_candle` fires `cons_broken` at `break_tolerance_pct` and pushes into `_broken_pattern_buffer`; unresolved entries settle as `cons_swept` or `cons_breakout` after `cons_pending_min_wait = 10` bars (or on confirming swing).

### 2.4 Reserve Double-Top/Bottom (`_check_res`)
- Runs immediately when a new swing confirms, checking the last `reserve_pool_limit = 40` active swings on the same side for an ultra-tight pair within `reserve_pair_tol_pct = 0.05%` (`0.03%` NQ, `0.025%` FX) whose intermediate closes stayed clean.
- Requires the confirming bar's close to reject back inside (`close < lvl` for high, `close > lvl` for low) and suppresses repeats via `_zone_log_*` (`144` bars) and `_comp_log_*` (`288` bars at half tolerance).

### 2.5 Clean V4 Sloped-Line Trendline Engine (`_tl_step`)
Replaces legacy V2 `IncrementalTLEngine`, eliminating **all 5 legacy TL bugs**:

1. **Projected sloped line vs oldest touch extreme:** Evaluates `slope * k_sw + intercept` instead of `max(touch_prices)` / `min(touch_prices)`.
2. **Broken-TL confirmation buffer (`_tl_buf`):** Buffers broken trendlines for `buf_expire_bars = 17` bars so sweeps are matched when the LRLR swing confirms `5+` bars later; resolves un-swept lines to `breakout` vs `swept` after `breakout_confirm_bars = 6`.
3. **Strict chronological guard (`lt < k_sw`):** Searches `k_sw in range(max(lt + 1, bc - 1), min(idx - 4, bc + 9))`, eliminating `distance = 0` causal leaks.
4. **Skip dead groups during dedup:** `if g.status != "active" or g._max_end < tl_s: continue` prevents mitigated/swept groups from swallowing fresh valid trendlines.
5. **Projected-line break detection & expiry:** Breaks/expires lines against `b.slope * idx + b.intercept` with configurable `max_age` (`700` or `300` bars) instead of breaking on any historical touch price.

Verified `TLSpec` profiles:

| Spec | `confirm_close` | `pierce_atr` | `max_age` | `bl_pre` | 2026 ETH Reference (`94,789` bars) | 2024–2025 Lockbox (`193,248` bars) |
| --- | --- | --- | --- | --- | --- | --- |
| `OptA_V4TL_Current` | `False` | `0.00` | `700` | `False` | `2,517` ML (`804` TL), `599s` pre-refactor | `5,229` ML |
| `OptA_TL_Pierce010_Max300` | `True` | `0.10` | `300` | `True` | `2,648` ML (`1,005` TL), OOS TL MSS `66.7%` WR | `5,389` ML |

*(Note: 2026 numbers above are copied from the original reference `full2026_tl_final_review.json` benchmark; lockbox counts from `lockbox_health_report.txt`.)*

### 2.6 Multi-Window LRLR / HRLR / SRLR (`lrlr_engine.py`)
- Detects swings across windows `(5, 10, 15, 20, 30, 40, 50)` and forms `lrlr`, `hrlr`, and `srlr` patterns on ratios `(20,5)`, `(30,10)`, `(40,15)`, `(50,20)` with max minor distances `(50, 75, 100, 125)` bars.
- Invalidates HRLR on opposite trendline break, `50%` retracement, or active overlap with TL/consolidation.

### 2.7 O(N) Performance Optimizations (`engine_v4.py`)
- `_comp_span_cache` & `_span_mm`: removes `tol_pct` from OHLC scan cache key and eliminates repeated inner loops across ATR ticks.
- `_pat_ver` / `_pat_cache_ver`: rebuilds active consolidation dicts only when swings or breaks mutate clusters.
- `_lr_seen_len` / `_lr_live_pats`: incremental active-only LRLR tracking.
- `_active_ml_list` & `_pending_win_list`: avoids iterating all historical ML swings on every bar.
- `_lrlr_seen_counts_h/l` & `cons_sig`: skips rescanning old swings when active pool signature is unchanged.

---

## 3. Evolution Summary: V2 → V3 → Finalized V4 (Honest Scope)

| Feature | Legacy V2 | Adaptive V3 | Finalized V4 (This Repo) |
| --- | --- | --- | --- |
| Fixed `%` vs causal ATR(14) + dATR | Fixed `%` | **Shipped** | **Shipped** (+ relative `atr_denom_floor=None` option) |
| Split `cons` vs `break` tolerance | No | **Shipped** | **Shipped** |
| Excursion-aware prefix pruning + `deep_mult=2.0` | No (`5.0`) | **Shipped** | **Shipped** |
| 2-bar equal-extreme plateau tie-break | No | **Shipped** | **Shipped** |
| All 5 TL sweep bug fixes (`_tl_step`) | Broken | Broken | **Shipped** (`OptA_V4TL_Current` & `OptA_TL_Pierce010_Max300`) |
| Reserve tight double-top/bottom + zone cooldowns | No | No | **Shipped** (`_check_res`, `144`/`288` bars) |
| O(1)-amortized caching (no global monkey-patch) | `O(N^2)` | `O(N^2)` | **Shipped** natively in `LiquidityEngineV4` |
| Time-gap detector + gap-safe causal ATR | No | No | **Shipped** in `liquidity_engine/gaps.py` |
| Bounded clustering (`cluster_bounded`) | No | No | **Shipped as opt-in** (`use_bounded_clustering=True`, default `False` for V4 parity) |
| Scale-invariant slope bonus & FX decimal precision | No (`round(...,2)`) | No | **Shipped as opt-in** (`normalize_slope_score`, `price_decimals`) |
| Soft vs hard `compromised` classification | No | No | *Planned / Backlog* (not in finalized V4; see `AGENTS.md`) |
| OLS refit on TL touch sets | No | No | *Experimental only* (not in finalized V4; see `AGENTS.md`) |

---

## 4. Key `EngineV4Config` Parameters & Defaults

| Parameter | Default (ETH V4 Parity) | Role |
| --- | --- | --- |
| `swing_lookback` | `5` | Symmetric swing confirmation lag (bars) |
| `k_cons`, `min_cons`, `max_cons` | `1.80`, `0.12%`, `0.50%` | Clustering tolerance band |
| `k_break`, `min_break`, `max_break` | `1.40`, `0.10%`, `0.50%` | Break/sweep trigger band (scaled by dATR) |
| `k_ml`, `min_ml`, `max_ml` | `1.00`, `0.08%`, `0.30%` | ML sweep pierce threshold (scaled by dATR) |
| `k_tl`, `min_tl`, `max_tl` | `1.50`, `0.20%`, `1.00%` | Dynamic TL tolerance band |
| `deriv_gain` | `1.00` | ATR-expansion sensitivity (`1 + deriv_gain * dATR / denom`) |
| `atr_denom_floor` / `atr_denom_floor_pct` | `0.5` / `0.0002` | Set floor to `None` to use price-relative floor |
| `tl_atr_fallback` / `tl_atr_fallback_pct` | `5.0` / `0.002` | Set fallback to `None` to use price-relative fallback |
| `deep_mult`, `excur_mult` | `2.0`, `2.0` | Deep-sweep removal & prefix-pruning excursion multiples |
| `cons_pending_min_wait` | `10` | Bars before unresolved `cons_broken` settles via close |
| `enable_reserve`, `reserve_pair_tol_pct` | `True`, `0.05%` | Tight reserve double-top/bottom check |
| `zone_cooldown_bars`, `comp_cooldown_bars` | `144`, `288` | Reserve cooldown after sweep / compromised level |
| `tl_spec.fit_tol_pct`, `over_tol_pct`, `close_tol_pct` | `0.40%`, `0.25%`, `0.10%` | TL touch fit & interior wick/close tolerances |
| `use_atr_tl_tolerances` | `False` | Scale TL tolerances off dynamic `cons_tolerance_pct` |
| `normalize_slope_score` | `False` | Relative slope bonus (`|slope|/avg_price`) for multi-asset parity |
| `price_decimals` | `2` | Output/key rounding decimals (`5` FX, `3` JPY, `2` ETH/NQ) |
| `atr_gap_mode` | `"standard"` | `"standard"` \| `"intrabar_on_gap"` \| `"cap_on_gap"` |
| `bar_index_mode` | `"gap_compressed"` | Sequential bar indices `0..N-1` (no phantom bars) |
