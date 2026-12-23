"""
Trendline Detection Engine v3
=============================
- Swing HIGHS + LOWS support (resistance + support trendlines)
- Group-level mitigation with status tracking + event logging
- process_one_swing() for pipeline integration
- Improved scoring: SPAN primary → R² secondary → n_touches tertiary
- Trade lookup: find best trendline for a given trade time
- Grouped versioning with best selection
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import json


# ======================== DATA STRUCTURES ========================

@dataclass
class SwingHigh:
    candle_idx: int          # absolute candle index in the OHLC array
    price: float
    timestamp: int = 0       # unix timestamp of this candle (0 if unknown)

    def to_dict(self):
        return {'candle_idx': self.candle_idx, 'price': round(self.price, 2),
                'timestamp': self.timestamp}


@dataclass
class SwingLow:
    candle_idx: int
    price: float
    timestamp: int = 0

    def to_dict(self):
        return {'candle_idx': self.candle_idx, 'price': round(self.price, 2),
                'timestamp': self.timestamp}


@dataclass
class Trendline:
    slope: float
    intercept: float
    n_touches: int
    touch_indices: List[int]       # absolute candle indices of touching swings
    touch_prices: List[float]      # prices at those swings
    touch_timestamps: List[int]    # timestamps of touching swings
    r_squared: float
    candle_range: Tuple[int, int]  # (first_swing_candle, last_swing_candle)
    candle_span: int               # last - first
    score: float
    direction: str                 # "descending" / "ascending" / "flat"
    # Derived time fields
    first_swing_time: int = 0      # timestamp of first swing
    last_swing_time: int = 0       # timestamp of last swing

    @property
    def trading_element(self):
        return max(0, self.n_touches - 2)

    def to_dict(self):
        return {
            'slope': round(self.slope, 6),
            'intercept': round(self.intercept, 4),
            'n_touches': self.n_touches,
            'touch_indices': self.touch_indices,
            'touch_prices': [round(p, 2) for p in self.touch_prices],
            'touch_timestamps': self.touch_timestamps,
            'r_squared': round(self.r_squared, 4),
            'candle_range': list(self.candle_range),
            'candle_span': self.candle_span,
            'score': round(self.score, 4),
            'direction': self.direction,
            'trading_element': self.trading_element,
            'first_swing_time': self.first_swing_time,
            'last_swing_time': self.last_swing_time,
        }


@dataclass
class TrendlineGroup:
    group_id: int
    versions: List[Trendline] = field(default_factory=list)
    best_idx: int = 0
    side: str = "high"                  # "high" (resistance) or "low" (support)
    status: str = "active"              # "active" or "mitigated"
    mitigated_at_candle: int = -1       # candle index where mitigation happened
    mitigated_reason: str = ""          # e.g. "swing_swept"
    mitigated_swing_idx: int = -1       # which touch swing was swept
    mitigated_swing_price: float = 0.0  # price of the swept swing

    def best(self) -> Trendline:
        return self.versions[self.best_idx]

    def add_version(self, tl: Trendline):
        self.versions.append(tl)
        scores = [v.score for v in self.versions]
        self.best_idx = int(np.argmax(scores))

    def best_before(self, trade_timestamp: int) -> Optional[Trendline]:
        """Return best version whose last_swing_time < trade_timestamp."""
        valid = [v for v in self.versions if v.last_swing_time < trade_timestamp]
        if not valid:
            return None
        return max(valid, key=lambda v: v.score)

    def closest_before(self, trade_timestamp: int) -> Optional[Trendline]:
        """Return version whose last_swing_time is closest to (but before) trade_timestamp."""
        valid = [v for v in self.versions if v.last_swing_time < trade_timestamp]
        if not valid:
            return None
        return max(valid, key=lambda v: v.last_swing_time)

    def to_dict(self):
        d = {
            'group_id': self.group_id,
            'side': self.side,
            'status': self.status,
            'n_versions': len(self.versions),
            'best_idx': self.best_idx,
            'best': self.best().to_dict(),
            'all_versions': [v.to_dict() for v in self.versions],
        }
        if self.status == 'mitigated':
            d['mitigated_at_candle'] = self.mitigated_at_candle
            d['mitigated_reason'] = self.mitigated_reason
            d['mitigated_swing_idx'] = self.mitigated_swing_idx
            d['mitigated_swing_price'] = round(self.mitigated_swing_price, 2)
        return d


# ======================== SCORING ========================

def compute_score(n_touches: int, candle_span: int, r_squared: float,
                  slope: float, total_span: float,
                  avg_price: float = 0.0,
                  normalize_slope_score: bool = False) -> float:
    """
    Scoring hierarchy:
      1st priority: SPAN (wider trendline = better)
      2nd priority: R² (better fit = better)
      3rd priority: n_touches (more confirmations = better)
      4th priority: slope steepness (slight bonus for cleaner angle)

    Formula:
      score = span_norm * 100  +  r_squared * 10  +  n_touches * 1  +  slope_bonus

    When normalize_slope_score=True and avg_price > 0, checks relative slope
    (|slope| / avg_price) instead of raw price/bar so scoring is scale-invariant
    across crypto ($2,500), indices (20,000), and FX (1.08).
    """
    span_norm = candle_span / max(total_span, 1)

    abs_slope = abs(slope)
    if normalize_slope_score and avg_price > 0:
        rel_slope = abs_slope / avg_price
        slope_bonus = 0.5 if 4e-6 < rel_slope < 2e-3 else 0.0
    else:
        slope_bonus = 0.5 if 0.01 < abs_slope < 5.0 else 0.0

    score = (span_norm * 100.0) + (r_squared * 10.0) + (n_touches * 1.0) + slope_bonus

    return round(score, 4)


# ======================== CORE FUNCTIONS ========================

def detect_all_swings(ohlc: np.ndarray, lookback: int = 5,
                      timestamps: np.ndarray = None) -> List[SwingHigh]:
    """Detect ALL swing highs from OHLC. Returns sorted by candle_idx."""
    n = len(ohlc)
    highs = ohlc[:, 1]
    swings = []
    for i in range(lookback, n - lookback):
        window = highs[i - lookback: i + lookback + 1]
        if highs[i] == window.max() and (window == highs[i]).sum() == 1:
            ts = int(timestamps[i]) if timestamps is not None else 0
            swings.append(SwingHigh(candle_idx=i, price=float(highs[i]), timestamp=ts))
    return swings


def detect_all_swing_lows(ohlc: np.ndarray, lookback: int = 5,
                          timestamps: np.ndarray = None) -> List[SwingLow]:
    """Detect ALL swing lows from OHLC. Returns sorted by candle_idx."""
    n = len(ohlc)
    lows = ohlc[:, 2]
    swings = []
    for i in range(lookback, n - lookback):
        window = lows[i - lookback: i + lookback + 1]
        if lows[i] == window.min() and (window == lows[i]).sum() == 1:
            ts = int(timestamps[i]) if timestamps is not None else 0
            swings.append(SwingLow(candle_idx=i, price=float(lows[i]), timestamp=ts))
    return swings


def check_mitigation_lows(swings: List[SwingLow]) -> List[SwingLow]:
    """
    Filter: keep only UNMITIGATED swing lows.
    A swing low is mitigated if ANY later swing has price <= this swing's price.
    """
    if len(swings) <= 1:
        return list(swings)
    result = []
    running_min = np.inf
    for sw in reversed(swings):
        if sw.price <= running_min:
            result.append(sw)
            running_min = sw.price
    result.reverse()
    return result


def check_mitigation(swings: List[SwingHigh]) -> List[SwingHigh]:
    """
    Filter: keep only UNMITIGATED swings.
    A swing is mitigated if ANY later swing has price >= this swing's price.
    Uses ONLY swing index + price — no OHLC needed.
    """
    if len(swings) <= 1:
        return list(swings)

    result = []
    running_max = -np.inf
    for sw in reversed(swings):
        if sw.price >= running_max:
            result.append(sw)
            running_max = sw.price

    result.reverse()
    return result


def find_trendlines(swings: List[SwingHigh], tolerance_pct: float = 1.0,
                    min_touches: int = 3) -> List[Trendline]:
    """
    Brute-force: check all pairs, find lines with 3+ touches.
    tolerance_pct = 1.0 means 1% of price range.
    """
    n = len(swings)
    if n < min_touches:
        return []

    xs = np.array([s.candle_idx for s in swings], dtype=np.float64)
    ys = np.array([s.price for s in swings], dtype=np.float64)
    ts_arr = np.array([s.timestamp for s in swings], dtype=np.int64)

    price_range = ys.max() - ys.min()
    if price_range < 1e-8:
        return []

    # Tolerance = % of AVERAGE PRICE, not of (max-min) range
    # 1% of avg price (~3500) = 35 pts — sensible for line touch detection
    avg_price = ys.mean()
    tolerance = avg_price * (tolerance_pct / 100.0)
    total_span = float(xs.max() - xs.min())

    candidates = []
    seen_sets = set()

    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[j] - xs[i]
            if abs(dx) < 1e-8:
                continue

            slope = (ys[j] - ys[i]) / dx
            intercept = ys[i] - slope * xs[i]

            predicted = slope * xs + intercept
            errors = np.abs(ys - predicted)
            touches_mask = errors <= tolerance
            touch_idxs = np.where(touches_mask)[0]

            n_touches = len(touch_idxs)
            if n_touches < min_touches:
                continue

            touch_set = frozenset(touch_idxs.tolist())
            if touch_set in seen_sets:
                continue
            seen_sets.add(touch_set)

            # R² using ALL swings between first and last touch
            # This ensures lines with many deviant swings between touches
            # get penalized properly (not just cherry-picked touch points)
            first_touch = min(touch_idxs)
            last_touch = max(touch_idxs)
            between_mask = (np.arange(n) >= first_touch) & (np.arange(n) <= last_touch)
            all_xs = xs[between_mask]
            all_ys = ys[between_mask]
            all_predicted = slope * all_xs + intercept

            ss_res = np.sum((all_ys - all_predicted) ** 2)
            ss_tot = np.sum((all_ys - all_ys.mean()) ** 2)
            r_squared = 1.0 - (ss_res / (ss_tot + 1e-8)) if ss_tot > 1e-8 else 1.0
            r_squared = max(0.0, min(1.0, r_squared))

            # Reject poor-fit trendlines
            if r_squared < 0.7:
                continue

            # Build Trendline
            t_indices = [int(xs[k]) for k in touch_idxs]
            t_prices = [float(ys[k]) for k in touch_idxs]
            t_timestamps = [int(ts_arr[k]) for k in touch_idxs]
            first_c = min(t_indices)
            last_c = max(t_indices)
            span = last_c - first_c

            if slope < -1e-6:
                direction = "descending"
            elif slope > 1e-6:
                direction = "ascending"
            else:
                direction = "flat"

            score = compute_score(n_touches, span, r_squared, slope, total_span)

            tl = Trendline(
                slope=slope, intercept=intercept,
                n_touches=n_touches,
                touch_indices=t_indices, touch_prices=t_prices,
                touch_timestamps=t_timestamps,
                r_squared=r_squared,
                candle_range=(first_c, last_c), candle_span=span,
                score=score, direction=direction,
                first_swing_time=min(t_timestamps) if any(t_timestamps) else 0,
                last_swing_time=max(t_timestamps) if any(t_timestamps) else 0,
            )
            candidates.append(tl)

    candidates.sort(key=lambda t: t.score, reverse=True)
    return candidates


def same_group(tl1: Trendline, tl2: Trendline) -> bool:
    """Check if two trendlines belong to same group."""
    shared = set(tl1.touch_indices) & set(tl2.touch_indices)
    if len(shared) >= 2:
        return True

    if abs(tl1.slope) > 1e-8 and abs(tl2.slope) > 1e-8:
        slope_diff = abs(tl1.slope - tl2.slope) / max(abs(tl1.slope), abs(tl2.slope))
        if slope_diff < 0.15:
            s1, e1 = tl1.candle_range
            s2, e2 = tl2.candle_range
            overlap_start = max(s1, s2)
            overlap_end = min(e1, e2)
            if overlap_end > overlap_start:
                overlap_len = overlap_end - overlap_start
                union_len = max(e1, e2) - min(s1, s2)
                if overlap_len / max(union_len, 1) > 0.5:
                    return True
    return False


def update_store(groups: List[TrendlineGroup], new_trendlines: List[Trendline],
                 next_group_id: int, side: str = "high") -> int:
    """Add new trendlines to store, grouping with existing or creating new groups."""
    for tl in new_trendlines:
        matched = False
        for group in groups:
            if group.side != side:
                continue
            if any(same_group(tl, v) for v in group.versions):
                best = group.best()
                if tl.n_touches > best.n_touches or tl.score > best.score * 1.02:
                    group.add_version(tl)
                matched = True
                break

        if not matched:
            new_group = TrendlineGroup(group_id=next_group_id, side=side)
            new_group.add_version(tl)
            groups.append(new_group)
            next_group_id += 1

    return next_group_id


# ======================== TRADE LOOKUP v2 ========================

def find_trendlines_for_trade(groups: List[TrendlineGroup],
                              trade_timestamp: int,
                              trade_candle_idx: int,
                              ohlc: np.ndarray = None,
                              timestamps: np.ndarray = None,
                              max_groups: int = 5,
                              lookback: int = 300) -> List[Dict]:
    """
    Find the best trendlines for a given trade. Returns list of groups.

    Algorithm:
    1. Collect ALL versions from ALL groups whose last_swing_time < trade_timestamp
    2. Sort by last_swing_time descending (most recent first)
    3. Go through top-down, collecting until max_groups unique groups found
    4. For each collected version, check if its swings are still unmitigated at trade time
    5. Eliminate versions with mitigated swings
    6. Re-group remaining, pick best per group
    7. Return list of {group_id, best_trendline, all_valid_versions}
    """
    window_start = trade_candle_idx - lookback

    # Step 1: Collect ALL versions whose last_swing_time < trade_timestamp
    all_versions = []
    for group in groups:
        for vi, version in enumerate(group.versions):
            # Must be before trade
            if version.last_swing_time >= trade_timestamp:
                continue
            # Must overlap with lookback window (at least partially)
            tl_start, tl_end = version.candle_range
            if tl_end < window_start or tl_start > trade_candle_idx:
                continue
            all_versions.append({
                'group_id': group.group_id,
                'version_idx': vi,
                'version': version,
                'last_swing_time': version.last_swing_time,
            })

    if not all_versions:
        return []

    # Step 2: Sort by last_swing_time descending (most recent first)
    all_versions.sort(key=lambda v: v['last_swing_time'], reverse=True)

    # Step 3: Go top-down, collect until max_groups unique groups found
    seen_groups = set()
    collected = []
    for v in all_versions:
        collected.append(v)
        seen_groups.add(v['group_id'])
        if len(seen_groups) >= max_groups:
            break

    # Step 4: Check swing mitigation for each collected version
    # A swing is mitigated if any candle AFTER it (but before trade) has high >= swing price
    valid_versions = []
    for v in collected:
        tl = v['version']
        all_valid = True

        if ohlc is not None and timestamps is not None:
            # Check each touch swing: is it still unmitigated at trade time?
            for t_idx, t_price, t_ts in zip(tl.touch_indices, tl.touch_prices, tl.touch_timestamps):
                # Find candles between this swing and trade time
                # Check if any candle high >= this swing's price after the swing
                mask_after = (timestamps > t_ts) & (timestamps < trade_timestamp)
                if mask_after.any():
                    highs_after = ohlc[mask_after, 1]
                    if highs_after.max() >= t_price:
                        all_valid = False
                        break

        if all_valid:
            valid_versions.append(v)

    if not valid_versions:
        return []

    # Step 5: Re-group valid versions
    result_groups = {}
    for v in valid_versions:
        gid = v['group_id']
        if gid not in result_groups:
            result_groups[gid] = {
                'group_id': gid,
                'versions': [],
            }
        result_groups[gid]['versions'].append(v)

    # Step 6: Pick best per group (by score)
    output = []
    for gid, gdata in result_groups.items():
        versions = gdata['versions']
        best_v = max(versions, key=lambda v: v['version'].score)
        tl = best_v['version']
        output.append({
            'group_id': gid,
            'best_version_idx': best_v['version_idx'],
            'trendline': tl.to_dict(),
            'n_valid_versions': len(versions),
            'n_touches': tl.n_touches,
            'score': tl.score,
            'direction': tl.direction,
            'trading_element': tl.trading_element,
            'candle_span': tl.candle_span,
            'r_squared': tl.r_squared,
            'last_swing_time': tl.last_swing_time,
        })

    # Sort output by score descending
    output.sort(key=lambda x: x['score'], reverse=True)
    return output


# ======================== MAIN ENGINE ========================

class TrendlineEngine:
    def __init__(self, tf: str = '15m', tolerance_pct: float = 1.0,
                 min_touches: int = 3, swing_lookback: int = 5):
        self.tf = tf
        self.tolerance_pct = tolerance_pct
        self.min_touches = min_touches
        self.swing_lookback = swing_lookback

        self.trendline_groups: List[TrendlineGroup] = []
        self.next_group_id = 1
        self.all_swings_processed: List = []  # SwingHigh + SwingLow mixed
        self.processed_swings = 0
        self.history = []
        
        # Separate swing buffers for building trendlines
        self._local_highs: List[SwingHigh] = []
        self._local_lows: List[SwingLow] = []
    
    # ─── SINGLE SWING PROCESSING (for pipeline) ──────────────────
    
    def process_one_swing(self, swing, side: str = None):
        """
        Process a single new swing (high or low). Called by pipeline.
        
        Args:
            swing: SwingHigh or SwingLow
            side: "high" or "low". Auto-detected from swing type if None.
        
        Returns:
            dict with step info (new_groups, mitigated_groups, etc.)
        """
        if side is None:
            side = "high" if isinstance(swing, SwingHigh) else "low"
        
        self.all_swings_processed.append(swing)
        step_idx = self.processed_swings
        self.processed_swings += 1
        
        if side == "high":
            self._local_highs.append(swing)
            unmitigated = check_mitigation(self._local_highs)
        else:
            self._local_lows.append(swing)
            unmitigated = check_mitigation_lows(self._local_lows)
        
        step_info = {
            'step': step_idx, 'side': side,
            'swing_idx': swing.candle_idx, 'swing_ts': swing.timestamp,
            'n_local': len(self._local_highs if side == 'high' else self._local_lows),
            'n_unmit': len(unmitigated),
            'new_trendlines': 0, 'new_groups': 0,
            'total_groups': len(self.trendline_groups),
        }
        
        if len(unmitigated) < self.min_touches:
            self.history.append(step_info)
            return step_info
        
        # Cap to last N unmitigated swings for performance.
        # Old trendlines were already found in earlier steps.
        # New trendline can only form with the NEW swing + recent neighbors.
        MAX_SEARCH = 20
        search_swings = unmitigated[-MAX_SEARCH:] if len(unmitigated) > MAX_SEARCH else unmitigated
        
        new_tls = find_trendlines(
            search_swings,
            tolerance_pct=self.tolerance_pct,
            min_touches=self.min_touches
        )
        
        old_groups = len(self.trendline_groups)
        self.next_group_id = update_store(
            self.trendline_groups, new_tls, self.next_group_id, side=side
        )
        new_groups = len(self.trendline_groups) - old_groups
        
        step_info['n_candidates'] = len(new_tls)
        step_info['new_groups'] = new_groups
        step_info['total_groups'] = len(self.trendline_groups)
        self.history.append(step_info)
        return step_info

    # ─── GROUP-LEVEL MITIGATION ──────────────────────────────────
    
    def check_group_mitigation(self, candle_idx: int, candle_high: float, candle_low: float):
        """
        Check if any active trendline group got mitigated by this candle.
        
        For HIGH trendlines: mitigated if candle_high >= any touch swing's price
          (meaning the swing's level was reached/exceeded → liquidity taken)
        For LOW trendlines: mitigated if candle_low <= any touch swing's price
          (meaning the swing low's level was reached/broken)
        
        Returns list of (group_id, mitigated_swing_idx, mitigated_swing_price).
        """
        mitigated = []
        
        for group in self.trendline_groups:
            if group.status != "active":
                continue
            
            best = group.best()
            
            for t_idx, t_price in zip(best.touch_indices, best.touch_prices):
                if t_idx >= candle_idx:
                    continue  # only check past swings
                
                swept = False
                if group.side == "high" and candle_high >= t_price:
                    swept = True
                elif group.side == "low" and candle_low <= t_price:
                    swept = True
                
                if swept:
                    group.status = "mitigated"
                    group.mitigated_at_candle = candle_idx
                    group.mitigated_reason = "swing_swept"
                    group.mitigated_swing_idx = t_idx
                    group.mitigated_swing_price = t_price
                    mitigated.append((group.group_id, t_idx, t_price))
                    break  # one swept swing is enough to mitigate the group
        
        return mitigated
    
    # ─── BATCH MODE (backward compatible) ────────────────────────

    def run_quick(self, all_swings, side: str = "high") -> List[TrendlineGroup]:
        """QUICK MODE: all swings given, loop one by one incrementally."""
        for swing in all_swings:
            self.process_one_swing(swing, side=side)
        return self.trendline_groups
    
    def run_quick_both(self, swing_highs: List[SwingHigh], 
                       swing_lows: List[SwingLow],
                       ohlc: np.ndarray = None) -> List[TrendlineGroup]:
        """
        Process both swing highs and lows in time order.
        Optionally run group mitigation against OHLC candles.
        """
        # Merge and sort by candle_idx
        all_swings = [(sw, "high") for sw in swing_highs] + [(sw, "low") for sw in swing_lows]
        all_swings.sort(key=lambda x: x[0].candle_idx)
        
        for swing, side in all_swings:
            self.process_one_swing(swing, side=side)
            
            # Group mitigation: check all candles from previous step to this swing
            # (simplified: just check at swing candle)
            if ohlc is not None:
                idx = swing.candle_idx
                if idx < len(ohlc):
                    self.check_group_mitigation(idx, ohlc[idx, 1], ohlc[idx, 2])
        
        return self.trendline_groups

    def find_for_trade(self, trade_timestamp: int, trade_candle_idx: int,
                       ohlc: np.ndarray = None, timestamps: np.ndarray = None,
                       max_groups: int = 5, lookback: int = 300) -> List[Dict]:
        """Find best trendlines for a trade. Returns list of groups."""
        return find_trendlines_for_trade(
            self.trendline_groups, trade_timestamp, trade_candle_idx,
            ohlc=ohlc, timestamps=timestamps,
            max_groups=max_groups, lookback=lookback
        )

    def get_best_trendlines(self, active_only: bool = False) -> List[Trendline]:
        """Get best trendline from each group, sorted by score."""
        groups = self.trendline_groups
        if active_only:
            groups = [g for g in groups if g.status == 'active']
        bests = [g.best() for g in groups]
        bests.sort(key=lambda t: t.score, reverse=True)
        return bests

    def get_trading_elements(self) -> List[int]:
        return [t.trading_element for t in self.get_best_trendlines()]
    
    def get_active_groups(self) -> List[TrendlineGroup]:
        """Return only active (unmitigated) trendline groups."""
        return [g for g in self.trendline_groups if g.status == 'active']
    
    def get_mitigated_groups(self) -> List[TrendlineGroup]:
        """Return only mitigated trendline groups."""
        return [g for g in self.trendline_groups if g.status == 'mitigated']

    def save_state(self, path: str):
        state = {
            'tf': self.tf,
            'tolerance_pct': self.tolerance_pct,
            'min_touches': self.min_touches,
            'swing_lookback': self.swing_lookback,
            'processed_swings': self.processed_swings,
            'next_group_id': self.next_group_id,
            'all_swings': [s.to_dict() for s in self.all_swings_processed],
            'trendline_groups': [g.to_dict() for g in self.trendline_groups],
            'history': self.history,
        }
        with open(path, 'w') as f:
            json.dump(state, f, indent=2)

    def summary(self) -> str:
        n_high = sum(1 for g in self.trendline_groups if g.side == 'high')
        n_low = sum(1 for g in self.trendline_groups if g.side == 'low')
        n_active = sum(1 for g in self.trendline_groups if g.status == 'active')
        n_mitigated = sum(1 for g in self.trendline_groups if g.status == 'mitigated')
        
        lines = [f"TrendlineEngine v3 (tf={self.tf})"]
        lines.append(f"  Processed swings: {self.processed_swings}")
        lines.append(f"  Groups: {len(self.trendline_groups)} (HIGH:{n_high} LOW:{n_low})")
        lines.append(f"  Active: {n_active} | Mitigated: {n_mitigated}")
        
        for g in self.trendline_groups[:20]:  # show first 20
            b = g.best()
            status_str = f"[{g.status.upper()}]" if g.status == 'mitigated' else ""
            mit_str = f" @candle={g.mitigated_at_candle}" if g.mitigated_at_candle >= 0 else ""
            lines.append(f"  G{g.group_id}({g.side}): {len(g.versions)}ver, "
                        f"{b.n_touches}t, R²={b.r_squared:.3f}, "
                        f"score={b.score:.2f}, {b.direction}, "
                        f"span={b.candle_span} {status_str}{mit_str}")
            lines.append(f"    touches: {b.touch_indices}")
            lines.append(f"    prices:  {[round(p,2) for p in b.touch_prices]}")
        return '\n'.join(lines)


# ======================== CONVENIENCE ========================

def run_on_ohlc(ohlc: np.ndarray, tf: str = '15m', lookback: int = 5,
                tolerance_pct: float = 1.0, min_touches: int = 3,
                timestamps: np.ndarray = None,
                include_lows: bool = True) -> TrendlineEngine:
    """One-liner: OHLC → swings → trendlines (both highs and lows)."""
    swing_highs = detect_all_swings(ohlc, lookback=lookback, timestamps=timestamps)
    engine = TrendlineEngine(tf=tf, tolerance_pct=tolerance_pct,
                             min_touches=min_touches, swing_lookback=lookback)
    
    if include_lows:
        swing_lows = detect_all_swing_lows(ohlc, lookback=lookback, timestamps=timestamps)
        engine.run_quick_both(swing_highs, swing_lows, ohlc=ohlc)
    else:
        engine.run_quick(swing_highs, side="high")
    
    return engine
