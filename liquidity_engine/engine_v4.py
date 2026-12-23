"""
Liquidity Engine V4 — Clean, Standalone, O(1)-Amortized Incremental Engine
=========================================================================
Consolidates the exact finalized 2024-2026 V4 pipeline without global
monkey-patching, closures, or hardcoded paths:

  1. Base V2 engines: SwingDetector, LRLREngine, IncrementalConsEngine, DataManager.
  2. V3 adaptive upgrades:
     - Causal lag-1 ATR(14) + ATR derivative tolerance scaling
     - Split consolidation clustering vs break/sweep tolerance
     - Excursion-aware prefix pruning + configurable deep_mult (default 2.0)
     - 2-candle equal-extreme plateau tie-break in SwingDetector & LRLREngine
  3. V4 finalized upgrades:
     - Clean sloped projected-line trendline sweep engine (`_tl_step`) replacing
       legacy V2 TL detection (fixes all 5 TL bugs: sloped projection, broken-TL
       buffer, strict `lt < idx` causality, skipping dead groups in dedup,
       projected-line break detection + `max_age` expiry + optional `pierce_atr`,
       `confirm_close`, and `bl_pre`).
     - Ultra-tight double-top/bottom reserve detector (`_check_res`) with zone
       and compromised cooldowns (144 / 288 bars).
     - Native O(1)-amortized span memoization (`_span_mm`, `_comp_span_cache`),
       versioned active pattern caching, incremental LRLR swing/pattern tracking,
       and active-only ML sweep / window-upgrade lists.
"""

from collections import deque
from typing import Callable, Dict, List, Optional
import numpy as np

from .base_engine import LiquidityEngineV2
from .config import EngineV4Config, TLSpec
from .cons_engine import IncrementalConsEngine
from .consolidation_detector import (
    _pattern_name,
    cluster_bounded,
    fast_cluster_by_price,
)
from .data_manager import MLSwing
from .lrlr_engine import LRLREngine, LRSwing
from .swing_detector import SwingPoint
from .trendline_detector import (
    SwingHigh,
    SwingLow,
    Trendline,
    TrendlineGroup,
    check_mitigation,
    check_mitigation_lows,
    compute_score,
    same_group,
)


class ExcurSplitConsEngine(IncrementalConsEngine):
    """
    Consolidation engine with split break_tolerance_pct, deep_mult,
    excursion-aware prefix pruning, span memoization, and cached active patterns.
    """

    def __init__(
        self,
        tolerance_pct: float = 0.5,
        break_tolerance_pct: float = 0.10,
        deep_mult: float = 2.0,
        excur_mult: float = 2.0,
        pending_min_wait: int = 10,
        ohlc_ref: Optional[List[List[float]]] = None,
        cluster_fn: Optional[Callable] = None,
    ):
        fn = cluster_fn if cluster_fn is not None else fast_cluster_by_price
        super().__init__(tolerance_pct=tolerance_pct, cluster_fn=fn)
        self.break_tolerance_pct = break_tolerance_pct
        self.deep_mult = deep_mult
        self.excur_mult = excur_mult
        self.pending_min_wait = pending_min_wait
        self._ohlc_ref = ohlc_ref if ohlc_ref is not None else []
        self._pat_cache_ver = -1
        self._pat_ver = 0
        self._cached_active_pats: List[Dict] = []
        self._clean_span_cache: Dict[tuple, tuple] = {}

    def _span_mm(self, a: int, b: int) -> tuple:
        if a >= b:
            return (-1e18, 1e18, -1e18, 1e18)
        sc = self._clean_span_cache
        v = sc.get((a, b))
        if v is not None:
            return v
        ohlc = self._ohlc_ref
        mh = -1e18
        ml = 1e18
        mc = -1e18
        mnc = 1e18
        for j in range(a, b):
            r = ohlc[j]
            if r[1] > mh:
                mh = r[1]
            if r[2] < ml:
                ml = r[2]
            if r[3] > mc:
                mc = r[3]
            if r[3] < mnc:
                mnc = r[3]
        v = (mh, ml, mc, mnc)
        sc[(a, b)] = v
        return v

    def _exclude_deep_swept_highs(self, new_swing):
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * self.deep_mult
        kept, removed = [], set()
        for s in self._active_highs:
            if (
                s is new_swing
                or s.candle_idx >= new_swing.candle_idx
                or not (new_swing.price > s.price and (new_swing.price - s.price) > deep_tol)
            ):
                kept.append(s)
            else:
                removed.add(s.candle_idx)
        self._active_highs = kept
        return removed

    def _exclude_deep_swept_lows(self, new_swing):
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * self.deep_mult
        kept, removed = [], set()
        for s in self._active_lows:
            if (
                s is new_swing
                or s.candle_idx >= new_swing.candle_idx
                or not (new_swing.price < s.price and (s.price - new_swing.price) > deep_tol)
            ):
                kept.append(s)
            else:
                removed.add(s.candle_idx)
        self._active_lows = kept
        return removed

    def _clean_cluster_suffixes(self, clusters: list, side: str) -> list:
        if not clusters or not self._ohlc_ref:
            return clusters
        cleaned, drop_ids = [], set()
        n_ohlc = len(self._ohlc_ref)
        tol_base = self.tolerance_pct / 100.0
        em = self.excur_mult

        for cl in clusters:
            sws = sorted(cl["swings"], key=lambda s: s.candle_idx)
            n_sws = len(sws)
            if n_sws < 2:
                continue
            last_idx = min(sws[-1].candle_idx, n_ohlc - 1)
            chosen_start = 0
            lvl0 = max(s.price for s in sws) if side == "high" else min(s.price for s in sws)
            excur_tol = lvl0 * tol_base * em
            sw0_idx = sws[0].candle_idx
            _, _, mc0, mnc0 = self._span_mm(sw0_idx, last_idx + 1)
            full_viol = (mc0 > lvl0) if side == "high" else (mnc0 < lvl0)

            if full_viol:
                for st in range(1, n_sws - 1):
                    sub = sws[st:]
                    lvl = max(s.price for s in sub) if side == "high" else min(s.price for s in sub)
                    sub0 = sub[0].candle_idx
                    mh_e, ml_e, _, _ = self._span_mm(sw0_idx, sub0)
                    has_real_excur = (
                        (mh_e > lvl + excur_tol) if side == "high" else (ml_e < lvl - excur_tol)
                    )
                    if not has_real_excur:
                        continue
                    _, _, mc_s, mnc_s = self._span_mm(sub0, last_idx + 1)
                    sub_viol = (mc_s > lvl) if side == "high" else (mnc_s < lvl)
                    if not sub_viol:
                        chosen_start = st
                        break

            if chosen_start == 0:
                cleaned.append(cl)
            else:
                for old_s in sws[:chosen_start]:
                    drop_ids.add(old_s.candle_idx)
                cleaned.extend(
                    self._cluster_fn(sws[chosen_start:], self.tolerance_pct, side, min_cluster_size=2)
                )

        if drop_ids:
            if side == "high":
                self._active_highs = [s for s in self._active_highs if s.candle_idx not in drop_ids]
            else:
                self._active_lows = [s for s in self._active_lows if s.candle_idx not in drop_ids]
        return cleaned

    def process_swing(self, swing_point: SwingPoint, current_candle_idx: int = -1):
        events = super().process_swing(swing_point, current_candle_idx=current_candle_idx)
        if swing_point.side == "high" and self._active_bsl_clusters:
            self._active_bsl_clusters = self._clean_cluster_suffixes(self._active_bsl_clusters, "high")
        elif swing_point.side == "low" and self._active_ssl_clusters:
            self._active_ssl_clusters = self._clean_cluster_suffixes(self._active_ssl_clusters, "low")
        self._pat_ver += 1
        return events

    def check_candle(
        self,
        candle_idx: int,
        candle_high: float,
        candle_low: float,
        candle_close: float = 0.0,
    ) -> List[Dict]:
        events = []
        btol = self.break_tolerance_pct / 100.0

        for cl in list(self._active_bsl_clusters):
            level = cl["max_price"]
            tol = level * btol
            last_swing = cl["candle_range"][1]
            swing_idx_set = cl.get("idx_set")
            if swing_idx_set is None:
                swing_idx_set = frozenset(s.candle_idx for s in cl["swings"])
                cl["idx_set"] = swing_idx_set
            if self._is_already_pending_bsl(swing_idx_set) or candle_idx <= last_swing:
                continue
            if candle_high > level + tol:
                event = self._create_event(cl, "bsl", "broken", candle_idx)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, "high")
                self._pending_bsl.append({
                    "cluster_info": cl,
                    "level": level,
                    "tol": tol,
                    "penetration_candle": candle_idx,
                    "swing_indices": swing_idx_set,
                    "event_ref": event,
                    "first_swing_skipped": False,
                })
                events.append({
                    "type": "cons_broken",
                    "engine": "cons",
                    "pattern_type": "bsl",
                    "pattern_name": event.pattern_name,
                    "pattern_id": event.pattern_id,
                    "level": level,
                    "candle_idx": candle_idx,
                    "swing_indices": list(swing_idx_set),
                })
                if len(self._active_highs) >= 2:
                    raw_cl = self._cluster_fn(self._active_highs, self.tolerance_pct, "high", min_cluster_size=2)
                    self._active_bsl_clusters = self._clean_cluster_suffixes(raw_cl, "high")
                else:
                    self._active_bsl_clusters = []
                self._pat_ver += 1

        for cl in list(self._active_ssl_clusters):
            level = cl["min_price"]
            tol = level * btol
            last_swing = cl["candle_range"][1]
            swing_idx_set = cl.get("idx_set")
            if swing_idx_set is None:
                swing_idx_set = frozenset(s.candle_idx for s in cl["swings"])
                cl["idx_set"] = swing_idx_set
            if self._is_already_pending_ssl(swing_idx_set) or candle_idx <= last_swing:
                continue
            if candle_low < level - tol:
                event = self._create_event(cl, "ssl", "broken", candle_idx)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, "low")
                self._pending_ssl.append({
                    "cluster_info": cl,
                    "level": level,
                    "tol": tol,
                    "penetration_candle": candle_idx,
                    "swing_indices": swing_idx_set,
                    "event_ref": event,
                    "first_swing_skipped": False,
                })
                events.append({
                    "type": "cons_broken",
                    "engine": "cons",
                    "pattern_type": "ssl",
                    "pattern_name": event.pattern_name,
                    "pattern_id": event.pattern_id,
                    "level": level,
                    "candle_idx": candle_idx,
                    "swing_indices": list(swing_idx_set),
                })
                if len(self._active_lows) >= 2:
                    raw_cl = self._cluster_fn(self._active_lows, self.tolerance_pct, "low", min_cluster_size=2)
                    self._active_ssl_clusters = self._clean_cluster_suffixes(raw_cl, "low")
                else:
                    self._active_ssl_clusters = []
                self._pat_ver += 1

        if candle_close != 0.0 and (self._pending_bsl or self._pending_ssl):
            events.extend(
                self._resolve_pending_by_close(
                    candle_idx=candle_idx, close=candle_close, min_wait=self.pending_min_wait
                )
            )
        return events

    def get_active_patterns(self) -> List[Dict]:
        if self._pat_cache_ver == self._pat_ver:
            return self._cached_active_pats
        pats = []
        for cl in self._active_bsl_clusters:
            n = cl["n_swings"]
            sws = cl["swings"]
            sw_idxs = [s.candle_idx for s in sws]
            pats.append({
                "pattern_id": -1,
                "pattern_type": "bsl",
                "pattern_name": _pattern_name("high", n),
                "level": cl["max_price"],
                "avg_price": cl["avg_price"],
                "min_price": cl["min_price"],
                "max_price": cl["max_price"],
                "n_swings": n,
                "swing_indices": sw_idxs,
                "swing_prices": [s.price for s in sws],
                "candle_span": cl["candle_span"],
                "tightness": cl["tightness"],
                "status": "active",
                "event_candle": -1,
                "_first_sw": sw_idxs[0],
                "_last_sw": sw_idxs[-1],
                "_ckey": ("bsl", cl["max_price"]),
            })
        for cl in self._active_ssl_clusters:
            n = cl["n_swings"]
            sws = cl["swings"]
            sw_idxs = [s.candle_idx for s in sws]
            pats.append({
                "pattern_id": -1,
                "pattern_type": "ssl",
                "pattern_name": _pattern_name("low", n),
                "level": cl["min_price"],
                "avg_price": cl["avg_price"],
                "min_price": cl["min_price"],
                "max_price": cl["max_price"],
                "n_swings": n,
                "swing_indices": sw_idxs,
                "swing_prices": [s.price for s in sws],
                "candle_span": cl["candle_span"],
                "tightness": cl["tightness"],
                "status": "active",
                "event_candle": -1,
                "_first_sw": sw_idxs[0],
                "_last_sw": sw_idxs[-1],
                "_ckey": ("ssl", cl["min_price"]),
            })
        self._cached_active_pats = pats
        self._pat_cache_ver = self._pat_ver
        return pats


def _noop(*_args, **_kwargs):
    return None


class LiquidityEngineV4(LiquidityEngineV2):
    """
    Finalized V4 incremental Liquidity & ML-Swing detection engine.

    Calling convention per bar `i` (strictly causal):
        engine.update_with_deriv(pre_atr_i, prev_atr_i, close_i)
        engine.process_candle(open_i, high_i, low_i, close_i, timestamp_i)

    Notes on time gaps:
        All internal distances, swing windows, expiries, cooldowns, and trendline
        slopes operate on gap-compressed bar index (`0..N-1`). To prevent overnight
        or weekend opening gaps from inflating ATR-based tolerances, precompute
        `pre_atr` and `prev_atr` with `compute_causal_atr_features(..., gap_mode='intrabar_on_gap')`.
    """

    def __init__(self, config: Optional[EngineV4Config] = None):
        self.v4_config = config or EngineV4Config()
        super().__init__(self.v4_config.to_engine_config())

        # Override LRLR engine with configurable thresholds
        self._lrlr_engine = LRLREngine(
            min_leg_pct=self.v4_config.lrlr_min_leg_pct,
            price_tol_pct=self.v4_config.lrlr_price_tol_pct,
            max_minor_distance=self.v4_config.lrlr_max_minor_distance,
        )

        # Dynamic ATR parameters
        self.atr_len = self.v4_config.atr_len
        self.k_cons = self.v4_config.k_cons
        self.min_cons = self.v4_config.min_cons
        self.max_cons = self.v4_config.max_cons
        self.k_break = self.v4_config.k_break
        self.min_break = self.v4_config.min_break
        self.max_break = self.v4_config.max_break
        self.k_ml = self.v4_config.k_ml
        self.min_ml = self.v4_config.min_ml
        self.max_ml = self.v4_config.max_ml
        self.k_tl = self.v4_config.k_tl
        self.min_tl = self.v4_config.min_tl
        self.max_tl = self.v4_config.max_tl
        self.deriv_gain = self.v4_config.deriv_gain
        self.dynamic_cons = self.v4_config.dynamic_cons
        self.dynamic_ml = self.v4_config.dynamic_ml
        self.dynamic_tl = self.v4_config.dynamic_tl
        self._dynamic_ml_tol_pct = 0.3
        self._curr_atr_buf: List[float] = []  # optional per-bar pre_atr tracking

        # Replace consolidation engine with ExcurSplitConsEngine
        cluster_fn = cluster_bounded if self.v4_config.use_bounded_clustering else fast_cluster_by_price
        self._cons_engine = ExcurSplitConsEngine(
            tolerance_pct=self.config.cons_tolerance_pct,
            break_tolerance_pct=self.min_break,
            deep_mult=self.v4_config.deep_mult,
            excur_mult=self.v4_config.excur_mult,
            pending_min_wait=self.v4_config.cons_pending_min_wait,
            ohlc_ref=self._ohlc_buf,
            cluster_fn=cluster_fn,
        )

        # Disable legacy V2 TL engine (replaced by clean sloped-line _tl_step)
        self._tl_engine.process_swing = _noop

        # Fast-engine tracking state (replaces patch_fast_engine closures)
        self._recent_only = self.v4_config.recent_only
        self._lrlr_seen_counts_h: Dict[int, int] = {}
        self._lrlr_seen_counts_l: Dict[int, int] = {}
        self._cached_all_highs: Dict[int, tuple] = {}
        self._cached_all_lows: Dict[int, tuple] = {}
        self._prev_cons_sig = None
        self.ml_confirm_idx: Dict[int, int] = {}
        self._comp_span_cache: Dict[tuple, tuple] = {}
        self._active_ml_list: List[MLSwing] = []
        self._pending_win_list: List[MLSwing] = []
        self._tracked_ml_keys: set = set()
        self._lr_seen_len = 0
        self._lr_live_pats: list = []

        # V4 zone/compromised cooldown logs
        self._zone_log_h = deque()
        self._zone_log_l = deque()
        self._comp_log_h = deque()
        self._comp_log_l = deque()
        self._logged_comp: set = set()

        # V4 clean trendline engine state
        self._tl_lh: List[SwingHigh] = []
        self._tl_ll: List[SwingLow] = []
        self._tl_rh: Dict[int, float] = {}
        self._tl_rl: Dict[int, float] = {}
        self._tl_seen_sigs: set = set()
        self._tl_next_gid = 1
        self._tl_bl: set = set()
        self._tl_active: Dict[str, List[TrendlineGroup]] = {"high": [], "low": []}
        self._tl_all_groups: Dict[int, TrendlineGroup] = {}
        self._tl_buf: List[Dict] = []
        self._tl_brk_ids: set = set()
        self._tl_cons_tl: set = set()

        # External ATR array reference (optional; populated automatically if omitted)
        self._atr_arr: Optional[np.ndarray] = None

        # Install equal-extreme plateau tie-break on this instance only
        if self.v4_config.equal_extreme_tiebreak:
            self._install_equal_extreme_tiebreak()

    # ─── Helpers ──────────────────────────────────────────────────

    def _r(self, val: float) -> float:
        return round(float(val), self.v4_config.price_decimals)

    def _make_ml(
        self,
        swing_idx: int,
        swing_price: float,
        side: str,
        window: int,
        swept_patterns: List[Dict],
        distance: int,
    ) -> MLSwing:
        big_w = self.config.ml_big_window_threshold
        n_sw = len(swept_patterns)
        is_big = window >= big_w
        ml = MLSwing(
            swing_idx=swing_idx,
            swing_price=self._r(swing_price),
            side=side,
            window=window,
            swept_patterns=swept_patterns,
            n_swept=n_sw,
            strength=min(3, max(1, n_sw) + (1 if is_big else 0)),
            is_big_window=is_big,
            status="active",
            distance=distance,
            price_decimals=self.v4_config.price_decimals,
        )
        return ml

    def _record_ml(self, ml: MLSwing):
        self._data.on_ml_detected(ml)
        if ml.swing_idx not in self._tracked_ml_keys:
            self._tracked_ml_keys.add(ml.swing_idx)
            if ml.status == "active":
                self._active_ml_list.append(ml)
            if ml.window < 50:
                self._pending_win_list.append(ml)

    def set_atr_array(self, atr_arr: np.ndarray):
        """Attach precomputed causal lag-1 ATR array for TL pierce_atr checks."""
        self._atr_arr = atr_arr

    def _get_atr_at(self, bar_idx: int, ref_price: float) -> float:
        val = 0.0
        if self._atr_arr is not None and 0 <= bar_idx < len(self._atr_arr):
            val = float(self._atr_arr[bar_idx])
        elif 0 <= bar_idx < len(self._curr_atr_buf):
            val = float(self._curr_atr_buf[bar_idx])
        if val > 0:
            return val
        if self.v4_config.tl_atr_fallback is not None:
            return float(self.v4_config.tl_atr_fallback)
        return max(ref_price * self.v4_config.tl_atr_fallback_pct, 1e-12)

    def _get_ml_tol_pct(self) -> float:
        return self._dynamic_ml_tol_pct / 100.0

    # ─── Instance-scoped Equal-Extreme Tie-Break ──────────────────

    def _install_equal_extreme_tiebreak(self):
        sd = self._swing_det

        def feed_tie(high: float, low: float, timestamp: int = 0):
            sd.highs_buf.append(high)
            sd.lows_buf.append(low)
            sd.ts_buf.append(timestamp)
            sd.candle_count += 1
            new_high, new_low = None, None
            if sd.candle_count < sd.window_size:
                return None, None
            candidate_idx = sd.candle_count - 1 - sd.lookback
            buf_pos = len(sd.highs_buf) - 1 - sd.lookback
            win_start = buf_pos - sd.lookback
            win_end = buf_pos + sd.lookback + 1
            if win_start < 0:
                return None, None

            h_val = sd.highs_buf[buf_pos]
            h_win = sd.highs_buf[win_start:win_end]
            h_right = sd.highs_buf[buf_pos + 1 : win_end]
            if h_val == max(h_win) and h_win.count(h_val) <= 2 and h_val not in h_right:
                new_high = SwingPoint(idx=candidate_idx, price=h_val, timestamp=sd.ts_buf[buf_pos], side="high")
                sd.confirmed_highs.append(new_high)
                sd.last_high_idx = candidate_idx

            l_val = sd.lows_buf[buf_pos]
            l_win = sd.lows_buf[win_start:win_end]
            l_right = sd.lows_buf[buf_pos + 1 : win_end]
            if l_val == min(l_win) and l_win.count(l_val) <= 2 and l_val not in l_right:
                new_low = SwingPoint(idx=candidate_idx, price=l_val, timestamp=sd.ts_buf[buf_pos], side="low")
                sd.confirmed_lows.append(new_low)
                sd.last_low_idx = candidate_idx

            max_buf = sd.window_size * 4
            if len(sd.highs_buf) > max_buf:
                trim = len(sd.highs_buf) - max_buf
                sd.highs_buf = sd.highs_buf[trim:]
                sd.lows_buf = sd.lows_buf[trim:]
                sd.ts_buf = sd.ts_buf[trim:]
            return new_high, new_low

        sd.feed_candle = feed_tie
        lr = self._lrlr_engine

        def lr_high(current_idx: int, window: int):
            cand = current_idx - window
            if cand < window or cand in lr._confirmed_high_idx[window]:
                return None
            start, end = cand - window, cand + window + 1
            if end > len(lr.highs):
                return None
            val = lr.highs[cand]
            sl = lr.highs[start:end]
            right = lr.highs[cand + 1 : end]
            if val == max(sl) and sl.count(val) <= 2 and val not in right:
                lr._confirmed_high_idx[window].add(cand)
                return LRSwing(idx=cand, price=val, window=window, side="high")
            return None

        def lr_low(current_idx: int, window: int):
            cand = current_idx - window
            if cand < window or cand in lr._confirmed_low_idx[window]:
                return None
            start, end = cand - window, cand + window + 1
            if end > len(lr.lows):
                return None
            val = lr.lows[cand]
            sl = lr.lows[start:end]
            right = lr.lows[cand + 1 : end]
            if val == min(sl) and sl.count(val) <= 2 and val not in right:
                lr._confirmed_low_idx[window].add(cand)
                return LRSwing(idx=cand, price=val, window=window, side="low")
            return None

        lr._check_swing_high = lr_high
        lr._check_swing_low = lr_low

    # ─── Adaptive Causal ATR Update ───────────────────────────────

    def update_volatility_tolerances(self, curr_atr: float, close_price: float):
        if close_price <= 0 or curr_atr <= 0:
            return
        if self.dynamic_cons:
            cpct = max(self.min_cons, min(self.max_cons, (self.k_cons * curr_atr / close_price) * 100.0))
            self._cons_engine.tolerance_pct = cpct
            self.config.cons_tolerance_pct = cpct
        if self.dynamic_ml:
            self._dynamic_ml_tol_pct = max(
                self.min_ml, min(self.max_ml, (self.k_ml * curr_atr / close_price) * 100.0)
            )
        if self.dynamic_tl:
            tpct = max(self.min_tl, min(self.max_tl, (self.k_tl * curr_atr / close_price) * 100.0))
            self._tl_engine.tolerance_pct = tpct
            self._tl_engine._engine.tolerance_pct = tpct

    def update_with_deriv(self, pre_atr: float, prev_atr_5: float, close_price: float):
        """Update dynamic tolerances from strictly causal pre-candle ATR(14)."""
        self.update_volatility_tolerances(pre_atr, close_price)
        if close_price <= 0 or pre_atr <= 0:
            return
        if self._atr_arr is None:
            self._curr_atr_buf.append(float(pre_atr))
        d_atr = max(0.0, pre_atr - prev_atr_5)
        if self.v4_config.atr_denom_floor is not None:
            denom = max(pre_atr, float(self.v4_config.atr_denom_floor))
        else:
            denom = max(pre_atr, close_price * self.v4_config.atr_denom_floor_pct, 1e-12)
        scale = 1.0 + self.deriv_gain * (d_atr / denom)
        self._cons_engine.break_tolerance_pct = max(
            self.min_break, min(self.max_break, (self.k_break * scale * pre_atr / close_price) * 100.0)
        )
        self._dynamic_ml_tol_pct = max(
            self.min_ml, min(self.max_ml, (self.k_ml * scale * pre_atr / close_price) * 100.0)
        )

    # ─── Zone Cooldowns & Reserve Double-Top/Bottom ───────────────

    def _is_zone_recent(self, is_h: bool, lvl: float, tol: float, cur_idx: int) -> bool:
        cutoff = cur_idx - self.v4_config.zone_cooldown_bars
        zlog = self._zone_log_h if is_h else self._zone_log_l
        while zlog and zlog[0][0] < cutoff:
            zlog.popleft()
        for _, cl in zlog:
            if abs(lvl - cl) <= tol:
                return True
        clog = self._comp_log_h if is_h else self._comp_log_l
        ccut = cur_idx - self.v4_config.comp_cooldown_bars
        while clog and clog[0][0] < ccut:
            clog.popleft()
        htol = tol * 0.5
        for _, cl in clog:
            if abs(lvl - cl) <= htol:
                return True
        return False

    def _check_res(self, nh, nl, cur_idx: int, cur_close: float):
        ml_tol_pct = self._get_ml_tol_pct()
        pair_tol_pct = self.v4_config.reserve_pair_tol_pct
        pool_lim = self.v4_config.reserve_pool_limit
        ohlc = self._ohlc_buf

        for is_h, sw in ((True, nh), (False, nl)):
            if not sw or sw.idx in self._data.ml_swings:
                continue
            raw_p = self._cons_engine._active_highs if is_h else self._cons_engine._active_lows
            act_pool = [
                (
                    SwingHigh(p.candle_idx if hasattr(p, "candle_idx") else p.idx, p.price, 0)
                    if is_h
                    else SwingLow(p.candle_idx if hasattr(p, "candle_idx") else p.idx, p.price, 0)
                )
                for p in raw_p[-pool_lim:]
                if (p.candle_idx if hasattr(p, "candle_idx") else p.idx) < sw.idx
            ]
            if len(act_pool) < 2:
                continue
            tol = sw.price * ml_tol_pct
            ztol = tol
            su = sorted(act_pool, key=lambda s: s.price)
            best_p = None
            for a_i in range(len(su)):
                pa = su[a_i]
                for b_i in range(a_i + 1, len(su)):
                    pb = su[b_i]
                    avg_ab = 0.5 * (pa.price + pb.price)
                    if (pb.price - pa.price) / avg_ab * 100.0 > pair_tol_pct:
                        break
                    lvl = self._r(avg_ab)
                    if not ((is_h and sw.price > lvl + tol) or ((not is_h) and sw.price < lvl - tol)):
                        continue
                    if (is_h and cur_close >= lvl) or ((not is_h) and cur_close <= lvl):
                        continue
                    ck = ("bsl" if is_h else "ssl", lvl)
                    if ck in self._ml_consumed_keys or ck in self._compromised_keys:
                        continue
                    if self._is_zone_recent(is_h, lvl, ztol, cur_idx):
                        continue
                    pbi = max(pa.candle_idx, pb.candle_idx)
                    if sw.idx - pbi > 1:
                        if is_h and any(ohlc[k][3] > lvl * (1.0 + ml_tol_pct) for k in range(pbi + 1, sw.idx)):
                            continue
                        if (not is_h) and any(ohlc[k][3] < lvl * (1.0 - ml_tol_pct) for k in range(pbi + 1, sw.idx)):
                            continue
                    sc = (pbi, -abs(pa.price - pb.price))
                    if best_p is None or sc > best_p[0]:
                        best_p = (sc, lvl, pbi, "double_top" if is_h else "double_bottom", ck)

            if best_p:
                _, lvl, last_sw, pname, ck = best_p
                w = self.config.swing_lookback
                store = self._lrlr_engine.swing_highs if is_h else self._lrlr_engine.swing_lows
                for kw, lst in store.items():
                    for ls in reversed(lst[-10:]):
                        if ls.idx == sw.idx and kw > w:
                            w = kw
                ml = self._make_ml(
                    swing_idx=sw.idx,
                    swing_price=sw.price,
                    side="high" if is_h else "low",
                    window=w,
                    swept_patterns=[{
                        "engine": "cons",
                        "pattern_id": -98,
                        "pattern_name": pname,
                        "level": lvl,
                        "distance": sw.idx - last_sw,
                    }],
                    distance=sw.idx - last_sw,
                )
                self._record_ml(ml)
                self._ml_consumed_keys.add(ck)
                (self._zone_log_h if is_h else self._zone_log_l).append((cur_idx, float(lvl)))

    # ─── Fast Compromised Check (tol-independent span cache) ──────

    def _apply_compromised_fast(self):
        cons_pats = self._cons_engine.get_active_patterns()
        tol_pct = self.config.cons_tolerance_pct / 100.0
        ohlc = self._ohlc_buf
        n_ohlc = len(ohlc)
        scache = self._comp_span_cache

        for co in cons_pats:
            if co["status"] != "active" or co["n_swings"] < 2:
                continue
            ckey = co.get("_ckey") or (co["pattern_type"], co["level"])
            if ckey in self._compromised_keys:
                continue
            first_sw = co.get("_first_sw")
            if first_sw is None:
                sws = co["swing_indices"]
                first_sw, last_sw = min(sws), max(sws)
            else:
                last_sw = co["_last_sw"]
            if last_sw >= n_ohlc or first_sw >= n_ohlc:
                continue
            end_j = min(last_sw + 1, n_ohlc)
            if first_sw >= end_j:
                continue
            span = scache.get((first_sw, end_j))
            if span is None:
                mh = -1e18
                ml = 1e18
                mc = -1e18
                mnc = 1e18
                for j in range(first_sw, end_j):
                    r = ohlc[j]
                    if r[1] > mh:
                        mh = r[1]
                    if r[2] < ml:
                        ml = r[2]
                    if r[3] > mc:
                        mc = r[3]
                    if r[3] < mnc:
                        mnc = r[3]
                span = (mh, ml, mc, mnc)
                scache[(first_sw, end_j)] = span
            level = co["level"]
            tol = level * tol_pct
            pt = co["pattern_type"]
            if pt == "bsl":
                if span[0] > level + tol or span[2] > level:
                    self._compromised_keys.add(ckey)
            elif pt == "ssl":
                if span[1] < level - tol or span[3] < level:
                    self._compromised_keys.add(ckey)

    # ─── Fast Incremental ML Scan (includes broken pattern buffer) ─

    def _extract_active_lrlr_patterns(self) -> List[Dict]:
        all_p = self._lrlr_engine.patterns
        n_all = len(all_p)
        if n_all > self._lr_seen_len:
            for p in all_p[self._lr_seen_len :]:
                if p.status == "active":
                    self._lr_live_pats.append(p)
            self._lr_seen_len = n_all
        keep = []
        out = []
        dec = self.v4_config.price_decimals
        for pat in self._lr_live_pats:
            if pat.status != "active":
                continue
            keep.append(pat)
            out.append({
                "pattern_id": pat.pattern_id,
                "pattern_type": pat.pattern_type,
                "side": pat.side,
                "status": pat.status,
                "ratio": list(pat.ratio),
                "points": pat.points,
                "major_idx": pat.major_idx,
                "major_price": round(pat.major_price, dec),
                "minor_idx": pat.minor_idx,
                "minor_price": round(pat.minor_price, dec),
            })
        self._lr_live_pats = keep
        return out

    def _scan_ml_fast(self):
        if self._candle_count < 10:
            return
        ml_tol_pct = self._get_ml_tol_pct()

        new_h_indices = set()
        new_l_indices = set()
        for w, swings in self._lrlr_engine.swing_highs.items():
            prev_len = self._lrlr_seen_counts_h.get(w, 0)
            if len(swings) > prev_len:
                for sw in swings[prev_len:]:
                    if sw.idx not in self._cached_all_highs or w > self._cached_all_highs[sw.idx][1]:
                        self._cached_all_highs[sw.idx] = (sw.price, w)
                        new_h_indices.add(sw.idx)
                self._lrlr_seen_counts_h[w] = len(swings)

        for w, swings in self._lrlr_engine.swing_lows.items():
            prev_len = self._lrlr_seen_counts_l.get(w, 0)
            if len(swings) > prev_len:
                for sw in swings[prev_len:]:
                    if sw.idx not in self._cached_all_lows or w > self._cached_all_lows[sw.idx][1]:
                        self._cached_all_lows[sw.idx] = (sw.price, w)
                        new_l_indices.add(sw.idx)
                self._lrlr_seen_counts_l[w] = len(swings)

        cons_pats = self._cons_engine.get_active_patterns()
        lrlr_pats = self._extract_active_lrlr_patterns()

        cons_bsl = []
        cons_ssl = []
        for co in cons_pats:
            ckey = (co["pattern_type"], co["level"])
            if ckey in self._compromised_keys or ckey in self._ml_consumed_keys:
                continue
            last_sw = max(co["swing_indices"]) if co.get("swing_indices") else 0
            if co["pattern_type"] == "bsl" and co["status"] == "active":
                cons_bsl.append((co, ckey, last_sw))
            elif co["pattern_type"] == "ssl" and co["status"] in ("active", "broken"):
                cons_ssl.append((co, ckey, last_sw))

        lrlr_high = [
            lr for lr in lrlr_pats
            if lr.get("side") == "high" and lr.get("status") == "active" and lr["pattern_id"] not in self._ml_consumed_lrlr
        ]
        lrlr_low = [
            lr for lr in lrlr_pats
            if lr.get("side") == "low" and lr.get("status") == "active" and lr["pattern_id"] not in self._ml_consumed_lrlr
        ]

        cons_sig = (
            tuple(ck for _, ck, _ in cons_bsl),
            tuple(ck for _, ck, _ in cons_ssl),
            (),
            (),
            tuple(lr["pattern_id"] for lr in lrlr_high),
            tuple(lr["pattern_id"] for lr in lrlr_low),
        )
        check_all = cons_sig != self._prev_cons_sig
        self._prev_cons_sig = cons_sig

        min_idx_check = (self._candle_count - self.v4_config.recent_scan_bars) if self._recent_only else 0
        h_items = (
            [(k, v) for k, v in self._cached_all_highs.items() if k >= min_idx_check]
            if check_all
            else [(k, self._cached_all_highs[k]) for k in new_h_indices]
        )
        for idx, (price, window) in h_items:
            if idx in self._data.ml_swings:
                continue
            tol = price * ml_tol_pct
            swept = []
            min_dist = 999999
            for co, ckey, last_sw in cons_bsl:
                if ckey in self._ml_consumed_keys or last_sw >= idx:
                    continue
                if price > co["level"] + tol:
                    d = idx - last_sw
                    min_dist = min(min_dist, d)
                    swept.append({
                        "engine": "cons",
                        "pattern_id": co.get("pattern_id", -1),
                        "pattern_name": co["pattern_name"],
                        "level": co["level"],
                        "distance": d,
                    })
            for lr in lrlr_high:
                if lr["pattern_id"] in self._ml_consumed_lrlr or lr["major_idx"] >= idx:
                    continue
                if price > lr["major_price"] + tol:
                    d = idx - lr["major_idx"]
                    min_dist = min(min_dist, d)
                    swept.append({
                        "engine": "lrlr",
                        "pattern_id": lr["pattern_id"],
                        "pattern_name": lr["pattern_type"],
                        "level": lr["major_price"],
                        "distance": d,
                    })
            if swept:
                ml = self._make_ml(idx, price, "high", window, swept, min_dist if min_dist < 999999 else 0)
                self._record_ml(ml)
                for s in swept:
                    if s["engine"] == "cons":
                        self._ml_consumed_keys.add(
                            ("bsl" if "top" in s["pattern_name"] or "high" in s["pattern_name"] else "ssl", s["level"])
                        )
                    elif s["engine"] == "lrlr":
                        self._ml_consumed_lrlr.add(s["pattern_id"])

        l_items = (
            [(k, v) for k, v in self._cached_all_lows.items() if k >= min_idx_check]
            if check_all
            else [(k, self._cached_all_lows[k]) for k in new_l_indices]
        )
        for idx, (price, window) in l_items:
            if idx in self._data.ml_swings:
                continue
            tol = price * ml_tol_pct
            swept = []
            min_dist = 999999
            for co, ckey, last_sw in cons_ssl:
                if ckey in self._ml_consumed_keys or last_sw >= idx:
                    continue
                if price < co["level"] - tol:
                    d = idx - last_sw
                    min_dist = min(min_dist, d)
                    swept.append({
                        "engine": "cons",
                        "pattern_id": co.get("pattern_id", -1),
                        "pattern_name": co["pattern_name"],
                        "level": co["level"],
                        "distance": d,
                    })
            for lr in lrlr_low:
                if lr["pattern_id"] in self._ml_consumed_lrlr or lr["major_idx"] >= idx:
                    continue
                if price < lr["major_price"] - tol:
                    d = idx - lr["major_idx"]
                    min_dist = min(min_dist, d)
                    swept.append({
                        "engine": "lrlr",
                        "pattern_id": lr["pattern_id"],
                        "pattern_name": lr["pattern_type"],
                        "level": lr["major_price"],
                        "distance": d,
                    })
            if swept:
                ml = self._make_ml(idx, price, "low", window, swept, min_dist if min_dist < 999999 else 0)
                self._record_ml(ml)
                for s in swept:
                    if s["engine"] == "cons":
                        self._ml_consumed_keys.add(
                            ("bsl" if "top" in s["pattern_name"] or "high" in s["pattern_name"] else "ssl", s["level"])
                        )
                    elif s["engine"] == "lrlr":
                        self._ml_consumed_lrlr.add(s["pattern_id"])

        # Delayed buffer match for broken cons patterns awaiting LRLR confirmation
        if self._broken_pattern_buffer:
            all_highs = self._cached_all_highs
            all_lows = self._cached_all_lows
            max_age = self.v4_config.broken_buf_max_age
            idx_now = self._candle_count - 1
            remaining_buffer = []
            for buf in self._broken_pattern_buffer:
                bc = buf["candle_idx"]
                if max_age is not None and idx_now - bc > max_age:
                    continue
                blevel = buf["level"]
                bside = buf["side"]
                bname = buf["pattern_name"]
                bkey = ("ssl" if bside == "low" else "bsl", blevel)
                if bkey in self._ml_consumed_keys or bkey in self._breakout_keys:
                    continue
                swings_dict = all_lows if bside == "low" else all_highs
                matched_idx = None
                matched_price = None
                matched_window = None
                for check_idx in range(bc - 3, bc + 8):
                    if check_idx in swings_dict and check_idx not in self._data.ml_swings:
                        matched_idx = check_idx
                        matched_price, matched_window = swings_dict[check_idx]
                        break
                if matched_idx is not None:
                    tol = matched_price * ml_tol_pct
                    if bside == "low" and matched_price < blevel - tol:
                        d = abs(matched_idx - bc)
                        swept_list = [{"engine": "cons", "pattern_id": -1, "pattern_name": bname, "level": blevel, "distance": d}]
                        for buf2 in self._broken_pattern_buffer:
                            if buf2 is buf:
                                continue
                            if buf2["side"] == bside and abs(buf2["candle_idx"] - bc) <= 7:
                                b2key = ("ssl" if buf2["side"] == "low" else "bsl", buf2["level"])
                                if b2key not in self._ml_consumed_keys and matched_price < buf2["level"] - tol:
                                    swept_list.append({
                                        "engine": "cons",
                                        "pattern_id": -1,
                                        "pattern_name": buf2["pattern_name"],
                                        "level": buf2["level"],
                                        "distance": abs(matched_idx - buf2["candle_idx"]),
                                    })
                                    self._ml_consumed_keys.add(b2key)
                        self._record_ml(self._make_ml(matched_idx, matched_price, bside, matched_window, swept_list, d))
                        self._ml_consumed_keys.add(bkey)
                        continue
                    elif bside == "high" and matched_price > blevel + tol:
                        d = abs(matched_idx - bc)
                        swept_list = [{"engine": "cons", "pattern_id": -1, "pattern_name": bname, "level": blevel, "distance": d}]
                        for buf2 in self._broken_pattern_buffer:
                            if buf2 is buf:
                                continue
                            if buf2["side"] == bside and abs(buf2["candle_idx"] - bc) <= 7:
                                b2key = ("bsl" if buf2["side"] == "high" else "ssl", buf2["level"])
                                if b2key not in self._ml_consumed_keys and matched_price > buf2["level"] + tol:
                                    swept_list.append({
                                        "engine": "cons",
                                        "pattern_id": -1,
                                        "pattern_name": buf2["pattern_name"],
                                        "level": buf2["level"],
                                        "distance": abs(matched_idx - buf2["candle_idx"]),
                                    })
                                    self._ml_consumed_keys.add(b2key)
                        self._record_ml(self._make_ml(matched_idx, matched_price, bside, matched_window, swept_list, d))
                        self._ml_consumed_keys.add(bkey)
                        continue
                remaining_buffer.append(buf)
            self._broken_pattern_buffer = remaining_buffer

    # ─── Fast Active-Only ML Sweep & Window Upgrade ───────────────

    def _check_ml_sweep(self, candle_idx: int, candle_high: float, candle_low: float):
        if not self._active_ml_list:
            return
        keep = []
        for ml in self._active_ml_list:
            if ml.status != "active":
                continue
            if ml.side == "high" and candle_high > ml.swing_price:
                ml.status = "swept"
                ml.swept_at_candle = candle_idx
            elif ml.side == "low" and candle_low < ml.swing_price:
                ml.status = "swept"
                ml.swept_at_candle = candle_idx
            else:
                keep.append(ml)
        self._active_ml_list = keep

    def _update_ml_windows(self):
        if not self._pending_win_list:
            return
        big_w = self.config.ml_big_window_threshold
        cc = self._candle_count
        ch = self._lrlr_engine._confirmed_high_idx
        cl = self._lrlr_engine._confirmed_low_idx
        keep = []
        for ml in self._pending_win_list:
            if ml.window >= 50:
                continue
            sw_idx = ml.swing_idx
            confirmed = ch if ml.side == "high" else cl
            max_window = ml.window
            for w in (50, 40, 30, 20, 15, 10, 5):
                if w <= max_window:
                    break
                if sw_idx in confirmed.get(w, ()):
                    max_window = w
                    break
            if max_window > ml.window:
                ml.window = max_window
                ml.is_big_window = max_window >= big_w
                ml.strength = min(3, ml.n_swept + (1 if ml.is_big_window else 0))
            if max_window < 50 and cc <= sw_idx + 55:
                keep.append(ml)
        self._pending_win_list = keep

    # ─── V4 Clean Sloped-Line Trendline Engine ────────────────────

    def _tl_step(self, idx: int, nh, nl, h_i: float, l_i: float, c_i: float):
        sp: TLSpec = self.v4_config.tl_spec
        if nh:
            self._tl_lh.append(SwingHigh(nh.idx, nh.price, nh.timestamp))
            self._tl_rh[nh.idx] = nh.price
        if nl:
            self._tl_ll.append(SwingLow(nl.idx, nl.price, nl.timestamp))
            self._tl_rl[nl.idx] = nl.price

        p_atr = sp.pierce_atr
        max_age = sp.max_age
        brk_confirm = sp.breakout_confirm_bars

        # 1. Resolve broken trendlines waiting for swing confirmation
        if self._tl_buf:
            still = []
            for tb in self._tl_buf:
                gid = tb["gid"]
                if gid in self._tl_cons_tl or gid in self._tl_brk_ids:
                    continue
                bc = tb["bc"]
                if idx - bc > sp.buf_expire_bars:
                    continue
                side, sl, ic, lt = tb["side"], tb["slope"], tb["inter"], tb["lt"]
                proj_i = sl * idx + ic
                sw_map = self._tl_rh if side == "high" else self._tl_rl
                fired = None
                for k_sw in range(max(lt + 1, bc - sp.match_before_bars), min(idx - 4, bc + sp.match_after_bars)):
                    if k_sw not in sw_map:
                        continue
                    sw_p = sw_map[k_sw]
                    p_sw = sl * k_sw + ic
                    atr_sw = self._get_atr_at(k_sw, sw_p)
                    if not (
                        (side == "high" and sw_p > p_sw + p_atr * atr_sw)
                        or (side == "low" and sw_p < p_sw - p_atr * atr_sw)
                    ):
                        continue
                    c_sw = self._ohlc_buf[k_sw][3]
                    cond = (
                        ((c_i <= proj_i) if side == "high" else (c_i >= proj_i))
                        if sp.confirm_close
                        else (
                            (c_sw <= p_sw or c_i <= proj_i)
                            if side == "high"
                            else (c_sw >= p_sw or c_i >= proj_i)
                        )
                    )
                    if cond:
                        fired = (k_sw, sw_p, p_sw)
                        break

                if fired:
                    k_sw, sw_p, p_sw = fired
                    self._tl_cons_tl.add(gid)
                    self._tl_bl.add((side, k_sw))
                    self._tl_active[side] = [
                        g for g in self._tl_active[side] if k_sw not in g.best().touch_indices
                    ]
                    g_obj = self._tl_all_groups[gid]
                    g_obj.status = "swept"
                    g_obj.mitigated_at_candle = idx
                    g_obj.mitigated_reason = "swept_ml"
                    g_obj.mitigated_swing_idx = k_sw
                    g_obj.mitigated_swing_price = self._r(sw_p)
                    g_best = g_obj.best()
                    tl_entry = {
                        "engine": "tl",
                        "pattern_id": gid,
                        "pattern_name": f"TL_G{gid}",
                        "level": self._r(p_sw),
                        "distance": k_sw - lt,
                        "n_t": int(g_best.n_touches),
                        "r2": round(float(g_best.r_squared), 4),
                        "span": int(g_best.candle_span),
                    }
                    if k_sw in self._data.ml_swings:
                        ex = self._data.ml_swings[k_sw]
                        if ex.side == side:
                            ex.swept_patterns.append(tl_entry)
                            ex.n_swept = len(ex.swept_patterns)
                            ex.strength = min(3, ex.n_swept + (1 if ex.is_big_window else 0))
                    else:
                        w = self.config.swing_lookback
                        store = self._lrlr_engine.swing_highs if side == "high" else self._lrlr_engine.swing_lows
                        for kw, lst in store.items():
                            for ls in reversed(lst[-10:]):
                                if ls.idx == k_sw and kw > w:
                                    w = kw
                        self._record_ml(self._make_ml(k_sw, sw_p, side, w, [tl_entry], k_sw - lt))
                    continue
                still.append(tb)
            self._tl_buf = still

        # 2. Form new clean interior trendlines ending at newly confirmed swing
        ev = []
        if nh and ("high", nh.idx) not in self._tl_bl:
            unmit = check_mitigation(self._tl_lh)
            pool = (
                [s for s in unmit[-sp.tl_pool_prelimit :] if ("high", s.candle_idx) not in self._tl_bl][
                    -sp.tl_max_search :
                ]
                if sp.bl_pre
                else unmit[-sp.tl_max_search :]
            )
            if pool and pool[-1].candle_idx == nh.idx and len(pool) >= 3:
                ev.append(("high", nh, pool))
        if nl and ("low", nl.idx) not in self._tl_bl:
            unmit = check_mitigation_lows(self._tl_ll)
            pool = (
                [s for s in unmit[-sp.tl_pool_prelimit :] if ("low", s.candle_idx) not in self._tl_bl][
                    -sp.tl_max_search :
                ]
                if sp.bl_pre
                else unmit[-sp.tl_max_search :]
            )
            if pool and pool[-1].candle_idx == nl.idx and len(pool) >= 3:
                ev.append(("low", nl, pool))

        for side, _sw, pool in ev:
            n = len(pool)
            is_h = side == "high"
            xs = np.array([s.candle_idx for s in pool], dtype=np.float64)
            ys = np.array([s.price for s in pool], dtype=np.float64)
            ts_arr = np.array([s.timestamp for s in pool], dtype=np.int64)
            if ys.max() - ys.min() < 1e-12:
                continue
            avg_p = float(ys.mean())
            if self.v4_config.use_atr_tl_tolerances:
                base_pct = self._cons_engine.tolerance_pct / 100.0
                tol = avg_p * base_pct * 1.15
                over_tol = avg_p * base_pct * 0.72
                cls_tol = avg_p * base_pct * 0.30
            else:
                tol = avg_p * (sp.fit_tol_pct / 100.0)
                over_tol = avg_p * (sp.over_tol_pct / 100.0)
                cls_tol = avg_p * (sp.close_tol_pct / 100.0)
            total_span = float(xs.max() - xs.min())
            req_pos = n - 1
            cands, seen = [], set()
            for ii in range(n):
                for jj in range(ii + 1, n):
                    dx = xs[jj] - xs[ii]
                    if abs(dx) < 1e-8:
                        continue
                    slope = float((ys[jj] - ys[ii]) / dx)
                    inter = float(ys[ii] - slope * xs[ii])
                    if abs(ys[req_pos] - (slope * xs[req_pos] + inter)) > tol:
                        continue
                    pred = slope * xs + inter
                    t_pos = np.where(np.abs(ys - pred) <= tol)[0]
                    if len(t_pos) < 3:
                        continue
                    t_set = frozenset(t_pos.tolist())
                    if t_set in seen:
                        continue
                    seen.add(t_set)
                    ft_p, lt_p = int(t_pos.min()), int(t_pos.max())
                    b_ys, b_pred = ys[ft_p : lt_p + 1], pred[ft_p : lt_p + 1]
                    c0, c1 = int(xs[ft_p]), int(xs[lt_p])
                    if is_h:
                        if np.max(b_ys - b_pred) > over_tol:
                            continue
                        bad = False
                        for kk in range(c0 + 1, c1):
                            pk = slope * kk + inter
                            if self._ohlc_buf[kk][1] - pk > over_tol or self._ohlc_buf[kk][3] - pk > cls_tol:
                                bad = True
                                break
                        if bad:
                            continue
                    else:
                        if np.max(b_pred - b_ys) > over_tol:
                            continue
                        bad = False
                        for kk in range(c0 + 1, c1):
                            pk = slope * kk + inter
                            if pk - self._ohlc_buf[kk][2] > over_tol or pk - self._ohlc_buf[kk][3] > cls_tol:
                                bad = True
                                break
                        if bad:
                            continue
                    ss_res = float(np.sum((b_ys - b_pred) ** 2))
                    ss_tot = float(np.sum((b_ys - b_ys.mean()) ** 2))
                    r_sq = max(0.0, min(1.0, 1.0 - (ss_res / (ss_tot + 1e-12)) if ss_tot > 1e-12 else 1.0))
                    if r_sq < sp.min_r_squared:
                        continue
                    t_idx = [int(xs[kk]) for kk in t_pos]
                    if any((side, ti) in self._tl_bl for ti in t_idx):
                        continue
                    t_pr = [float(ys[kk]) for kk in t_pos]
                    t_ts = [int(ts_arr[kk]) for kk in t_pos]
                    span = max(t_idx) - min(t_idx)
                    cands.append(
                        Trendline(
                            slope=slope,
                            intercept=inter,
                            n_touches=len(t_idx),
                            touch_indices=t_idx,
                            touch_prices=t_pr,
                            touch_timestamps=t_ts,
                            r_squared=r_sq,
                            candle_range=(min(t_idx), max(t_idx)),
                            candle_span=span,
                            score=compute_score(
                                len(t_idx),
                                span,
                                r_sq,
                                slope,
                                total_span,
                                avg_price=avg_p,
                                normalize_slope_score=self.v4_config.normalize_slope_score,
                            ),
                            direction="descending" if slope < 0 else "ascending",
                            first_swing_time=min(t_ts),
                            last_swing_time=max(t_ts),
                        )
                    )

            cands.sort(key=lambda t: t.score, reverse=True)
            ag_list = self._tl_active[side]
            added = []
            for tl in cands:
                sig = (side, frozenset(tl.touch_indices))
                if sig in self._tl_seen_sigs:
                    continue
                tl_s = tl.candle_range[0]
                matched = False
                for g in ag_list:
                    if g.status != "active" or g._max_end < tl_s:
                        continue
                    if any(same_group(tl, v) for v in g.versions):
                        b = g.best()
                        if tl.n_touches > b.n_touches or tl.score > b.score * 1.02:
                            g.add_version(tl)
                            g._max_end = max(g._max_end, tl.candle_range[1])
                            self._tl_seen_sigs.add(sig)
                        matched = True
                        break
                if not matched:
                    ng = TrendlineGroup(group_id=self._tl_next_gid, side=side)
                    ng.add_version(tl)
                    ng._max_end = tl.candle_range[1]
                    ng._break_bar = None
                    ag_list.append(ng)
                    added.append(ng)
                    self._tl_all_groups[self._tl_next_gid] = ng
                    self._tl_seen_sigs.add(sig)
                    self._tl_next_gid += 1

            # Check whether newly formed TLs were already broken during confirmation lag
            for g in added:
                b = g.best()
                lt = max(b.touch_indices)
                for k in range(lt + 1, idx):
                    proj = b.slope * k + b.intercept
                    if (g.side == "high" and self._ohlc_buf[k][1] > proj) or (
                        g.side == "low" and self._ohlc_buf[k][2] < proj
                    ):
                        g.status = "broken"
                        g._break_bar = k
                        if (idx - 1) - k >= brk_confirm:
                            p_e = b.slope * (idx - 1) + b.intercept
                            if (g.side == "high" and self._ohlc_buf[idx - 1][3] > p_e) or (
                                g.side == "low" and self._ohlc_buf[idx - 1][3] < p_e
                            ):
                                g.status = "breakout"
                                self._tl_brk_ids.add(g.group_id)
                                break
                        self._tl_buf.append({
                            "gid": g.group_id,
                            "bc": k,
                            "side": g.side,
                            "slope": b.slope,
                            "inter": b.intercept,
                            "lt": lt,
                        })
                        break

        # 3. Advance active/broken TLs on bar idx
        for side in ("high", "low"):
            new_ag = []
            for g in self._tl_active[side]:
                if g.status in ("breakout", "swept") or g.group_id in self._tl_cons_tl:
                    continue
                b = g.best()
                lt = g._max_end
                if idx - lt > max_age:
                    continue
                if idx <= lt:
                    new_ag.append(g)
                    continue
                proj = b.slope * idx + b.intercept
                if g.status == "active":
                    if (side == "high" and h_i > proj) or (side == "low" and l_i < proj):
                        g.status = "broken"
                        g._break_bar = idx
                        self._tl_buf.append({
                            "gid": g.group_id,
                            "bc": idx,
                            "side": side,
                            "slope": b.slope,
                            "inter": b.intercept,
                            "lt": lt,
                        })
                    new_ag.append(g)
                elif g.status == "broken":
                    if idx - g._break_bar >= brk_confirm:
                        g.status = (
                            "breakout"
                            if ((side == "high" and c_i > proj) or (side == "low" and c_i < proj))
                            else "swept"
                        )
                        if g.status == "breakout":
                            self._tl_brk_ids.add(g.group_id)
                        continue
                    new_ag.append(g)
            self._tl_active[side] = new_ag

    # ─── Main Incremental Entry Point ─────────────────────────────

    def process_candle(self, o: float, h: float, l: float, c: float, ts: int = 0):
        idx = self._candle_count
        self._ohlc_buf.append([float(o), float(h), float(l), float(c)])
        self._ts_buf.append(int(ts))
        self._candle_count += 1

        nh, nl = self._swing_det.feed_candle(h, l, ts)
        if self.v4_config.enable_reserve and (nh or nl):
            self._check_res(nh, nl, idx, c)
        if nh:
            self._cons_engine.process_swing(nh, current_candle_idx=idx)
        if nl:
            self._cons_engine.process_swing(nl, current_candle_idx=idx)

        lr_ev = self._lrlr_engine.process_candle(float(o), float(h), float(l), float(c))

        self._apply_compromised_fast()
        if len(self._compromised_keys) != len(self._logged_comp):
            for ck in self._compromised_keys:
                if ck not in self._logged_comp:
                    self._logged_comp.add(ck)
                    (self._comp_log_h if ck[0] == "bsl" else self._comp_log_l).append((idx, float(ck[1])))

        self._scan_ml_fast()

        for evt in self._cons_engine.check_candle(idx, h, l, candle_close=c):
            et = evt.get("type", "")
            if et == "cons_broken":
                pt = evt.get("pattern_type", "ssl")
                ck = (pt, evt["level"])
                if ck not in self._compromised_keys and ck not in self._ml_consumed_keys:
                    self._broken_pattern_buffer.append({
                        "candle_idx": evt["candle_idx"],
                        "pattern_name": evt["pattern_name"],
                        "level": evt["level"],
                        "side": "low" if pt == "ssl" else "high",
                    })
            elif et == "cons_swept":
                pt = evt.get("pattern_type", "ssl")
                ck = (pt, evt["level"])
                if ck not in self._compromised_keys and ck not in self._ml_consumed_keys:
                    self._broken_pattern_buffer.append({
                        "candle_idx": evt.get("event_candle", evt.get("candle_idx", idx)),
                        "pattern_name": evt.get("pattern_name", ""),
                        "level": evt["level"],
                        "side": "high" if pt == "bsl" else "low",
                    })
            elif et == "cons_breakout":
                self._breakout_keys.add((evt.get("pattern_type", "ssl"), evt["level"]))

        self._tl_step(idx, nh, nl, h, l, c)
        self._check_ml_sweep(idx, h, l)
        self._update_ml_windows()

        for k in self._data.ml_swings:
            if k not in self.ml_confirm_idx:
                self.ml_confirm_idx[k] = idx
                ml_obj = self._data.ml_swings[k]
                if ml_obj.swept_patterns and ml_obj.swept_patterns[0].get("engine") == "cons":
                    lv = ml_obj.swept_patterns[0].get("level")
                    if lv is not None:
                        (self._zone_log_h if ml_obj.side == "high" else self._zone_log_l).append((idx, float(lv)))

        if any(e[0] == "new" for e in (lr_ev or [])):
            self._check_overlap()
            self._check_lrlr_sweep()

        return None

    # ─── Inspection / Export Helpers ──────────────────────────────

    def get_trendline_groups(self) -> List[Dict]:
        out = []
        dec = self.v4_config.price_decimals
        for gid in sorted(self._tl_all_groups):
            g = self._tl_all_groups[gid]
            b = g.best()
            out.append({
                "group_id": g.group_id,
                "side": g.side,
                "status": g.status,
                "n_touches": int(b.n_touches),
                "touch_indices": list(b.touch_indices),
                "touch_prices": [round(float(p), dec) for p in b.touch_prices],
                "touch_timestamps": list(b.touch_timestamps),
                "slope": float(b.slope),
                "intercept": float(b.intercept),
                "r_squared": round(float(b.r_squared), 4),
                "score": round(float(b.score), 4),
                "direction": b.direction,
                "candle_span": int(b.candle_span),
                "mitigated_at_candle": g.mitigated_at_candle,
                "mitigated_reason": g.mitigated_reason,
                "mitigated_swing_idx": g.mitigated_swing_idx,
                "mitigated_swing_price": round(float(g.mitigated_swing_price), dec),
            })
        return out

    def get_ml_swings_summary(self) -> List[Dict]:
        rows = []
        n_ts = len(self._ts_buf)
        for k in sorted(self._data.ml_swings):
            d = self._data.ml_swings[k].to_dict()
            sw_i = int(d["swing_idx"])
            cf_i = int(self.ml_confirm_idx.get(k, sw_i + self.config.swing_lookback))
            sp0 = d["swept_patterns"][0] if d["swept_patterns"] else {}
            tl_p = [p for p in d["swept_patterns"] if p["engine"] == "tl"]
            rows.append({
                "swing_idx": sw_i,
                "confirm_idx": cf_i,
                "swing_time": int(self._ts_buf[sw_i]) if 0 <= sw_i < n_ts else 0,
                "confirm_time": int(self._ts_buf[cf_i]) if 0 <= cf_i < n_ts else 0,
                "side": d["side"],
                "swing_price": float(d["swing_price"]),
                "window": int(d["window"]),
                "strength": int(d["strength"]),
                "is_big_window": bool(d["is_big_window"]),
                "status": d["status"],
                "swept_at_candle": int(d["swept_at_candle"]),
                "distance": int(d["distance"]),
                "n_swept": int(d["n_swept"]),
                "primary_engine": sp0.get("engine", ""),
                "primary_pattern": sp0.get("pattern_name", ""),
                "primary_level": float(sp0.get("level", 0.0)),
                "primary_pattern_id": int(sp0.get("pattern_id", -1)),
                "has_tl": len(tl_p) > 0,
                "has_cons": any(p["engine"] == "cons" for p in d["swept_patterns"]),
                "has_lrlr": any(p["engine"] == "lrlr" for p in d["swept_patterns"]),
                "tl_n_touches": int(tl_p[0].get("n_t", 0)) if tl_p else 0,
                "tl_r2": float(tl_p[0].get("r2", 0.0)) if tl_p else 0.0,
                "tl_span": int(tl_p[0].get("span", 0)) if tl_p else 0,
                "swept_patterns": d["swept_patterns"],
            })
        return rows
