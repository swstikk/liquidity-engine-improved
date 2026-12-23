"""
Consolidation & BSL/SSL Detection Engine v2
============================================
Incremental swing-by-swing processing with smart sweep/breakout detection.

Key improvements over v1:
- Sweep/breakout confirmed by NEXT SWING PRICE (guaranteed correct)
- Pattern extension: new swing within tolerance = extend, NOT sweep
- Dead patterns' swings removed → prevents ghost patterns
- Two features per pattern: (breakout, sweep)
- Pattern hierarchy preserved: double < triple < equal_highs_N

Uses same swing detection philosophy as trendline engine.
Pure math — no ML.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict
import json


# ======================== DATA STRUCTURES ========================

@dataclass
class SwingLow:
    candle_idx: int
    price: float
    timestamp: int = 0

    def to_dict(self):
        return {'candle_idx': self.candle_idx, 'price': round(self.price, 2),
                'timestamp': self.timestamp}


@dataclass
class PatternEvent:
    """A detected BSL/SSL pattern with lifecycle info."""
    pattern_id: int
    pattern_type: str          # "bsl" or "ssl"
    pattern_name: str          # "double_top", "triple_top", etc.
    level: float               # the price level (max_price for BSL, min_price for SSL)
    avg_price: float
    min_price: float
    max_price: float
    n_swings: int
    swing_indices: List[int]   # candle indices of swings
    swing_prices: List[float]
    swing_timestamps: List[int]
    candle_span: int           # first to last swing distance
    tightness: float           # cluster tightness %
    score: float

    # Lifecycle
    status: str = "active"     # "active", "broken", "swept", "breakout"
    event_candle_idx: int = -1 # candle where level was first broken
    formation_candle: int = 0  # candle where pattern formed (2nd swing added)

    @property
    def is_swept(self):
        return self.status == "swept"

    @property
    def is_breakout(self):
        return self.status == "breakout"

    @property
    def is_broken(self):
        return self.status == "broken"

    @property
    def is_dead(self):
        return self.status in ("swept", "breakout", "broken")

    def to_dict(self):
        return {
            'pattern_id': self.pattern_id,
            'pattern_type': self.pattern_type,
            'pattern_name': self.pattern_name,
            'level': round(self.level, 2),
            'avg_price': round(self.avg_price, 2),
            'min_price': round(self.min_price, 2),
            'max_price': round(self.max_price, 2),
            'n_swings': self.n_swings,
            'swing_indices': self.swing_indices,
            'swing_prices': [round(p, 2) for p in self.swing_prices],
            'swing_timestamps': self.swing_timestamps,
            'candle_span': self.candle_span,
            'tightness': round(self.tightness, 4),
            'score': round(self.score, 2),
            'status': self.status,
            'event_candle_idx': self.event_candle_idx,
            'formation_candle': self.formation_candle,
            'feature_breakout': 1 if self.is_breakout else 0,
            'feature_sweep': 1 if self.is_swept else 0,
        }


# ======================== SWING LOW DETECTION ========================

def detect_all_swing_lows(ohlc: np.ndarray, lookback: int = 5,
                          timestamps: np.ndarray = None) -> List[SwingLow]:
    """Detect ALL swing lows from OHLC. Mirror of detect_all_swings."""
    n = len(ohlc)
    lows = ohlc[:, 2]  # low column
    swings = []
    for i in range(lookback, n - lookback):
        window = lows[i - lookback: i + lookback + 1]
        if lows[i] == window.min() and (window == lows[i]).sum() == 1:
            ts = int(timestamps[i]) if timestamps is not None else 0
            swings.append(SwingLow(candle_idx=i, price=float(lows[i]), timestamp=ts))
    return swings


# ======================== PRICE CLUSTERING ========================

def cluster_by_price(swings, tolerance_pct: float = 1.0,
                     cluster_type: str = "high",
                     min_cluster_size: int = 2) -> list:
    """
    Group swings by price proximity using greedy merge.
    Returns list of dicts with cluster info (not PriceCluster objects).

    Algorithm:
    1. Sort swings by price
    2. tolerance = avg_price × tolerance_pct%
    3. Merge adjacent swings within tolerance
    4. Keep clusters with min_cluster_size+ swings
    """
    if len(swings) < min_cluster_size:
        return []

    # Sort by price (descending for highs, ascending for lows)
    if cluster_type == "high":
        sorted_swings = sorted(swings, key=lambda s: s.price, reverse=True)
    else:
        sorted_swings = sorted(swings, key=lambda s: s.price)

    avg_price = np.mean([s.price for s in swings])
    tolerance = avg_price * (tolerance_pct / 100.0)

    # Greedy merge
    clusters_raw = []
    current_cluster = [sorted_swings[0]]

    for i in range(1, len(sorted_swings)):
        cluster_avg = np.mean([s.price for s in current_cluster])
        if abs(sorted_swings[i].price - cluster_avg) <= tolerance:
            current_cluster.append(sorted_swings[i])
        else:
            clusters_raw.append(current_cluster)
            current_cluster = [sorted_swings[i]]

    clusters_raw.append(current_cluster)

    # Build cluster info dicts, filter by min size
    clusters = []
    for swings_in_cluster in clusters_raw:
        if len(swings_in_cluster) < min_cluster_size:
            continue

        prices = [s.price for s in swings_in_cluster]
        swings_in_cluster.sort(key=lambda s: s.candle_idx)

        avg_p = np.mean(prices)
        min_p = min(prices)
        max_p = max(prices)
        tightness = (max_p - min_p) / avg_p * 100 if avg_p > 0 else 0

        first_c = swings_in_cluster[0].candle_idx
        last_c = swings_in_cluster[-1].candle_idx
        span = last_c - first_c

        # Score: more touches + wider span + tighter = better
        span_norm = span / max(span, 1) if span > 0 else 0
        tight_score = max(0, 1 - tightness / 2)
        score = round(
            len(swings_in_cluster) * 10 + span_norm * 50 + tight_score * 30, 2
        )

        clusters.append({
            'swings': list(swings_in_cluster),
            'avg_price': avg_p,
            'min_price': min_p,
            'max_price': max_p,
            'n_swings': len(swings_in_cluster),
            'candle_range': (first_c, last_c),
            'candle_span': span,
            'tightness': tightness,
            'score': score,
            'type': cluster_type,
        })

    clusters.sort(key=lambda c: c['score'], reverse=True)
    return clusters


def fast_cluster_by_price(swings, tolerance_pct: float = 1.0,
                          cluster_type: str = "high",
                          min_cluster_size: int = 2) -> list:
    """
    Exact fast equivalent of cluster_by_price() using running sums and
    precomputed frozenset idx_set (eliminates repeated np.mean overhead).
    """
    n_sw = len(swings)
    if n_sw < min_cluster_size:
        return []
    if cluster_type == "high":
        sorted_swings = sorted(swings, key=lambda s: s.price, reverse=True)
    else:
        sorted_swings = sorted(swings, key=lambda s: s.price)

    total_p = 0.0
    for s in swings:
        total_p += s.price
    avg_price = total_p / n_sw
    tolerance = avg_price * (tolerance_pct / 100.0)

    clusters_raw = []
    s0 = sorted_swings[0]
    current_cluster = [s0]
    cur_sum = s0.price
    cur_len = 1

    for i in range(1, n_sw):
        sw = sorted_swings[i]
        cluster_avg = cur_sum / cur_len
        if abs(sw.price - cluster_avg) <= tolerance:
            current_cluster.append(sw)
            cur_sum += sw.price
            cur_len += 1
        else:
            clusters_raw.append(current_cluster)
            current_cluster = [sw]
            cur_sum = sw.price
            cur_len = 1
    clusters_raw.append(current_cluster)

    clusters = []
    for swings_in_cluster in clusters_raw:
        nc = len(swings_in_cluster)
        if nc < min_cluster_size:
            continue
        swings_in_cluster.sort(key=lambda s: s.candle_idx)
        p_sum = 0.0
        min_p = swings_in_cluster[0].price
        max_p = min_p
        idx_set = set()
        for s in swings_in_cluster:
            p = s.price
            p_sum += p
            if p < min_p:
                min_p = p
            if p > max_p:
                max_p = p
            idx_set.add(s.candle_idx)
        avg_p = p_sum / nc
        tightness = (max_p - min_p) / avg_p * 100.0 if avg_p > 0 else 0.0
        first_c = swings_in_cluster[0].candle_idx
        last_c = swings_in_cluster[-1].candle_idx
        span = last_c - first_c
        span_norm = span / max(span, 1) if span > 0 else 0
        tight_score = max(0, 1 - tightness / 2)
        score = round(nc * 10 + span_norm * 50 + tight_score * 30, 2)
        clusters.append({
            'swings': list(swings_in_cluster),
            'avg_price': avg_p,
            'min_price': min_p,
            'max_price': max_p,
            'n_swings': nc,
            'candle_range': (first_c, last_c),
            'candle_span': span,
            'tightness': tightness,
            'score': score,
            'type': cluster_type,
            'idx_set': frozenset(idx_set),
        })
    clusters.sort(key=lambda c: c['score'], reverse=True)
    return clusters


def cluster_bounded(swings, tolerance_pct: float = 1.0,
                    cluster_type: str = "high",
                    min_cluster_size: int = 2) -> list:
    """
    Bounded-spread price clustering (opt-in anti-chaining variant).

    Unlike greedy chaining against a drifting cluster_avg, anchors each cluster
    to its seed price (cur[0].price) so total cluster width stays bounded within
    tolerance_pct * avg_price.
    """
    n_sw = len(swings)
    if n_sw < min_cluster_size:
        return []
    if cluster_type == "high":
        sorted_swings = sorted(swings, key=lambda s: s.price, reverse=True)
    else:
        sorted_swings = sorted(swings, key=lambda s: s.price)

    avg_price = sum(s.price for s in swings) / n_sw
    tolerance = avg_price * (tolerance_pct / 100.0)

    clusters_raw = []
    cur = [sorted_swings[0]]
    anchor = cur[0].price
    for i in range(1, n_sw):
        sw = sorted_swings[i]
        if abs(sw.price - anchor) <= tolerance:
            cur.append(sw)
        else:
            clusters_raw.append(cur)
            cur = [sw]
            anchor = sw.price
    clusters_raw.append(cur)

    clusters = []
    for swc in clusters_raw:
        nc = len(swc)
        if nc < min_cluster_size:
            continue
        swc.sort(key=lambda s: s.candle_idx)
        prices = [s.price for s in swc]
        avg_p = sum(prices) / nc
        min_p = min(prices)
        max_p = max(prices)
        tightness = (max_p - min_p) / avg_p * 100.0 if avg_p > 0 else 0.0
        first_c = swc[0].candle_idx
        last_c = swc[-1].candle_idx
        span = last_c - first_c
        span_norm = span / max(span, 1) if span > 0 else 0
        tight_score = max(0, 1 - tightness / 2)
        score = round(nc * 10 + span_norm * 50 + tight_score * 30, 2)
        clusters.append({
            'swings': list(swc),
            'avg_price': avg_p,
            'min_price': min_p,
            'max_price': max_p,
            'n_swings': nc,
            'candle_range': (first_c, last_c),
            'candle_span': span,
            'tightness': tightness,
            'score': score,
            'type': cluster_type,
            'idx_set': frozenset(s.candle_idx for s in swc),
        })
    clusters.sort(key=lambda c: c['score'], reverse=True)
    return clusters


def _pattern_name(cluster_type: str, n_swings: int) -> str:
    """Get pattern name from type and count."""
    if cluster_type == "high":
        if n_swings == 2: return "double_top"
        if n_swings == 3: return "triple_top"
        return f"equal_highs_{n_swings}"
    else:
        if n_swings == 2: return "double_bottom"
        if n_swings == 3: return "triple_bottom"
        return f"equal_lows_{n_swings}"


# ======================== INCREMENTAL ENGINE ========================

class ConsolidationEngine:
    """
    Swing-by-swing incremental BSL/SSL detection engine.

    Key algorithm:
    1. Detect all swing highs + lows from OHLC
    2. Sort by candle_idx (time order)
    3. Process one by one:
       a. Check if this swing CONFIRMS any pending sweep/breakout
       b. Add swing to active list (or extend existing cluster)
       c. Re-cluster active swings → detect patterns
       d. Check if any pattern level was penetrated → add to pending queue
    4. Dead patterns' swings get removed → prevents ghost patterns
    """

    def __init__(self, tf: str = '15m', tolerance_pct: float = 0.5,
                 swing_lookback: int = 5):
        self.tf = tf
        self.tolerance_pct = tolerance_pct
        self.swing_lookback = swing_lookback

        # All detected swings (for reference)
        self.all_swing_highs = []
        self.all_swing_lows = []

        # ACTIVE swings (not part of dead patterns)
        self._active_highs = []
        self._active_lows = []

        # Pattern tracking
        self.all_events: List[PatternEvent] = []  # all events (active + dead)
        self._next_pattern_id = 1

        # Pending confirmation queue
        # Each entry: {'cluster_info': dict, 'level': float, 'type': 'bsl'/'ssl',
        #              'penetration_candle': int, 'swing_indices': set}
        self._pending_bsl = []  # waiting for next swing HIGH to confirm
        self._pending_ssl = []  # waiting for next swing LOW to confirm

        # Snapshot history (optional, for debugging)
        self.pattern_history = []

    def run(self, ohlc: np.ndarray, timestamps: np.ndarray = None):
        """
        Main entry point. Runs incremental processing on full OHLC.
        """
        from trendline_detector import detect_all_swings

        self.ohlc = ohlc
        self.timestamps = timestamps

        # Step 1: Detect all swings
        self.all_swing_highs = detect_all_swings(ohlc, self.swing_lookback, timestamps)
        self.all_swing_lows = detect_all_swing_lows(ohlc, self.swing_lookback, timestamps)

        # Step 2: Merge and sort by candle_idx
        all_swings = []
        for s in self.all_swing_highs:
            all_swings.append(('high', s))
        for s in self.all_swing_lows:
            all_swings.append(('low', s))
        all_swings.sort(key=lambda x: x[1].candle_idx)

        # Step 3: Process each swing
        prev_swing_idx = 0
        for swing_type, swing in all_swings:
            self._process_swing(swing_type, swing, prev_swing_idx)
            prev_swing_idx = swing.candle_idx

        # Step 4: Final state
        self._build_final_state()
        return self

    def _process_swing(self, swing_type: str, swing, prev_swing_idx: int):
        """Process a single swing in time order. Optimized for large datasets."""

        # ── STEP A: Check pending confirmations ──────────────────────
        if swing_type == 'high':
            self._check_pending_bsl(swing)
        if swing_type == 'low':
            self._check_pending_ssl(swing)

        # ── STEP B: Add swing to active list ──────────────────────────
        if swing_type == 'high':
            self._active_highs.append(swing)
            # Deep-sweep exclusion: remove older highs that this swing swept too deeply
            self._exclude_deep_swept_highs(swing)
        else:
            self._active_lows.append(swing)
            # Deep-sweep exclusion: remove older lows that this swing swept too deeply
            self._exclude_deep_swept_lows(swing)

        # ── STEP C+D: Only re-cluster the CHANGED side ───────────────
        # And only scan for new penetrations on that side
        if swing_type == 'high' and len(self._active_highs) >= 2:
            h_clusters = cluster_by_price(
                self._active_highs, self.tolerance_pct, "high", min_cluster_size=2
            )
            self._check_penetrations_bsl(h_clusters, swing.candle_idx)

        if swing_type == 'low' and len(self._active_lows) >= 2:
            l_clusters = cluster_by_price(
                self._active_lows, self.tolerance_pct, "low", min_cluster_size=2
            )
            self._check_penetrations_ssl(l_clusters, swing.candle_idx)
    
    def _exclude_deep_swept_highs(self, new_swing):
        """
        Only remove old swing HIGH if new swing goes ABOVE it by > DEEP_MULT * tolerance.
        This is a confirmed deep sweep: old swing's liquidity was taken and market 
        continued significantly beyond. That old level is no longer relevant.
        
        Does NOT remove swings at different (lower) levels — those are just 
        different price levels and clustering handles that naturally.
        """
        DEEP_MULT = 5.0
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
        
        to_keep = []
        for old_sw in self._active_highs:
            if old_sw is new_swing:
                to_keep.append(old_sw)
                continue
            if old_sw.candle_idx >= new_swing.candle_idx:
                to_keep.append(old_sw)
                continue
            
            # Only remove if new swing goes ABOVE old swing by deep_tol
            # (new_swing sweeps old_swing's liquidity and continues)
            if new_swing.price > old_sw.price and (new_swing.price - old_sw.price) > deep_tol:
                continue  # deep sweep confirmed
            
            to_keep.append(old_sw)
        
        self._active_highs = to_keep
    
    def _exclude_deep_swept_lows(self, new_swing):
        """
        Only remove old swing LOW if new swing goes BELOW it by > DEEP_MULT * tolerance.
        """
        DEEP_MULT = 5.0
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
        
        to_keep = []
        for old_sw in self._active_lows:
            if old_sw is new_swing:
                to_keep.append(old_sw)
                continue
            if old_sw.candle_idx >= new_swing.candle_idx:
                to_keep.append(old_sw)
                continue
            
            # Only remove if new swing goes BELOW old swing by deep_tol
            if new_swing.price < old_sw.price and (old_sw.price - new_swing.price) > deep_tol:
                continue  # deep sweep confirmed
            
            to_keep.append(old_sw)
        
        self._active_lows = to_keep

    def _check_penetrations_bsl(self, clusters, current_candle_idx):
        """Check if any BSL cluster level was penetrated by candles.
        Immediately marks as 'broken' (assumed swept until next swing confirms)."""
        for cl in clusters:
            level = cl['max_price']
            tol = level * (self.tolerance_pct / 100.0)
            last_swing = cl['candle_range'][1]
            swing_idx_set = frozenset(s.candle_idx for s in cl['swings'])

            if self._is_already_pending_bsl(swing_idx_set):
                continue

            # Vectorized scan: check if any candle HIGH > level + tol
            scan_start = last_swing + 1
            scan_end = min(current_candle_idx + 1, len(self.ohlc))
            if scan_start >= scan_end:
                continue

            highs = self.ohlc[scan_start:scan_end, 1]
            breach_mask = highs > level + tol
            if breach_mask.any():
                first_breach = scan_start + int(np.argmax(breach_mask))
                # Immediately create event as 'broken' and remove from active
                event = self._create_event(cl, 'bsl', 'broken', first_breach)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, 'high')
                self._pending_bsl.append({
                    'cluster_info': cl,
                    'level': level,
                    'tol': tol,
                    'penetration_candle': first_breach,
                    'swing_indices': swing_idx_set,
                    'event_ref': event,  # reference to upgrade later
                })

    def _check_penetrations_ssl(self, clusters, current_candle_idx):
        """Check if any SSL cluster level was penetrated by candles.
        Immediately marks as 'broken' (assumed swept until next swing confirms)."""
        for cl in clusters:
            level = cl['min_price']
            tol = level * (self.tolerance_pct / 100.0)
            last_swing = cl['candle_range'][1]
            swing_idx_set = frozenset(s.candle_idx for s in cl['swings'])

            if self._is_already_pending_ssl(swing_idx_set):
                continue

            scan_start = last_swing + 1
            scan_end = min(current_candle_idx + 1, len(self.ohlc))
            if scan_start >= scan_end:
                continue

            lows = self.ohlc[scan_start:scan_end, 2]
            breach_mask = lows < level - tol
            if breach_mask.any():
                first_breach = scan_start + int(np.argmax(breach_mask))
                # Immediately create event as 'broken' and remove from active
                event = self._create_event(cl, 'ssl', 'broken', first_breach)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, 'low')
                self._pending_ssl.append({
                    'cluster_info': cl,
                    'level': level,
                    'tol': tol,
                    'penetration_candle': first_breach,
                    'swing_indices': swing_idx_set,
                    'event_ref': event,  # reference to upgrade later
                })

    def _check_pending_bsl(self, swing_high):
        """
        A new swing HIGH arrived. Check all pending BSL confirmations.
        Upgrades existing 'broken' events to final status.

        Rules:
        - If swing.price < level → SWEEP (price came back below)
        - If |swing.price - level| ≤ tol → EXTEND (revert broken, add to cluster)
        - If swing.price > level + tol → BREAKOUT (price stayed above)
        """
        resolved = []
        for i, pending in enumerate(self._pending_bsl):
            level = pending['level']
            tol = pending['tol']
            event_ref = pending.get('event_ref')

            if abs(swing_high.price - level) <= tol:
                # EXTEND — new swing is at the same level
                # Revert the broken event: remove from all_events, re-add swings
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                    # Re-add swings to active
                    for s in pending['cluster_info']['swings']:
                        if s not in self._active_highs:
                            self._active_highs.append(s)
                resolved.append(i)

            elif swing_high.price < level:
                # SWEEP — next swing high is BELOW the level
                if event_ref:
                    event_ref.status = 'swept'
                else:
                    event = self._create_event(
                        pending['cluster_info'], 'bsl', 'swept',
                        pending['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(
                        pending['swing_indices'], 'high'
                    )
                resolved.append(i)

            else:
                # BREAKOUT — next swing high is ABOVE level + tolerance
                if event_ref:
                    event_ref.status = 'breakout'
                else:
                    event = self._create_event(
                        pending['cluster_info'], 'bsl', 'breakout',
                        pending['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(
                        pending['swing_indices'], 'high'
                    )
                resolved.append(i)

        # Remove resolved (reverse order to preserve indices)
        for i in sorted(resolved, reverse=True):
            self._pending_bsl.pop(i)

    def _check_pending_ssl(self, swing_low):
        """
        A new swing LOW arrived. Check all pending SSL confirmations.
        Upgrades existing 'broken' events to final status.

        Rules:
        - If swing.price > level → SWEEP (price came back above)
        - If |swing.price - level| ≤ tol → EXTEND (revert broken, add to cluster)
        - If swing.price < level - tol → BREAKOUT (price stayed below)
        """
        resolved = []
        for i, pending in enumerate(self._pending_ssl):
            level = pending['level']
            tol = pending['tol']
            event_ref = pending.get('event_ref')

            if abs(swing_low.price - level) <= tol:
                # EXTEND — revert broken, re-add swings
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                    for s in pending['cluster_info']['swings']:
                        if s not in self._active_lows:
                            self._active_lows.append(s)
                resolved.append(i)

            elif swing_low.price > level:
                # SWEEP — price came back above
                if event_ref:
                    event_ref.status = 'swept'
                else:
                    event = self._create_event(
                        pending['cluster_info'], 'ssl', 'swept',
                        pending['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(
                        pending['swing_indices'], 'low'
                    )
                resolved.append(i)

            else:
                # BREAKOUT — price went even lower
                if event_ref:
                    event_ref.status = 'breakout'
                else:
                    event = self._create_event(
                        pending['cluster_info'], 'ssl', 'breakout',
                        pending['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(
                        pending['swing_indices'], 'low'
                    )
                resolved.append(i)

        for i in sorted(resolved, reverse=True):
            self._pending_ssl.pop(i)

    def _create_event(self, cluster_info: dict, pattern_type: str,
                      status: str, event_candle: int) -> PatternEvent:
        """Create a PatternEvent from cluster info."""
        n = cluster_info['n_swings']
        ct = cluster_info['type']
        pid = self._next_pattern_id
        self._next_pattern_id += 1

        return PatternEvent(
            pattern_id=pid,
            pattern_type=pattern_type,
            pattern_name=_pattern_name(ct, n),
            level=cluster_info['max_price'] if ct == 'high' else cluster_info['min_price'],
            avg_price=cluster_info['avg_price'],
            min_price=cluster_info['min_price'],
            max_price=cluster_info['max_price'],
            n_swings=n,
            swing_indices=[s.candle_idx for s in cluster_info['swings']],
            swing_prices=[s.price for s in cluster_info['swings']],
            swing_timestamps=[s.timestamp for s in cluster_info['swings']],
            candle_span=cluster_info['candle_span'],
            tightness=cluster_info['tightness'],
            score=cluster_info['score'],
            status=status,
            event_candle_idx=event_candle,
            formation_candle=cluster_info['swings'][1].candle_idx if n >= 2 else cluster_info['swings'][0].candle_idx,
        )

    def _remove_swings_from_active(self, swing_indices: frozenset, side: str):
        """Remove dead pattern's swings from active list."""
        if side == 'high':
            self._active_highs = [
                s for s in self._active_highs
                if s.candle_idx not in swing_indices
            ]
        else:
            self._active_lows = [
                s for s in self._active_lows
                if s.candle_idx not in swing_indices
            ]

    def _is_already_pending_bsl(self, swing_idx_set: frozenset) -> bool:
        """Check if this cluster is already in pending BSL queue."""
        for p in self._pending_bsl:
            # If the pending entry's swings are a subset of (or equal to)
            # the current cluster, it's already being tracked
            if p['swing_indices'].issubset(swing_idx_set):
                return True
        return False

    def _is_already_pending_ssl(self, swing_idx_set: frozenset) -> bool:
        """Check if this cluster is already in pending SSL queue."""
        for p in self._pending_ssl:
            if p['swing_indices'].issubset(swing_idx_set):
                return True
        return False

    def _build_final_state(self):
        """After processing all swings, build final active patterns."""
        # FIRST: resolve any pending penetrations that didn't get a confirming swing
        self._resolve_remaining_pending()

        # SECOND: Final penetration scan — check ALL remaining active swings
        # against ALL candles up to the end of data. This catches breaks
        # that happen after the last swing was detected.
        last_candle_idx = len(self.ohlc) - 1
        if len(self._active_highs) >= 2:
            h_clusters = cluster_by_price(
                self._active_highs, self.tolerance_pct, "high", min_cluster_size=2
            )
            self._check_penetrations_bsl(h_clusters, last_candle_idx)
        if len(self._active_lows) >= 2:
            l_clusters = cluster_by_price(
                self._active_lows, self.tolerance_pct, "low", min_cluster_size=2
            )
            self._check_penetrations_ssl(l_clusters, last_candle_idx)

        # Resolve any new pending items from the final scan
        self._resolve_remaining_pending()

        # THEN: cluster remaining active swings into active patterns
        h_clusters = cluster_by_price(
            self._active_highs, self.tolerance_pct, "high", min_cluster_size=2
        ) if len(self._active_highs) >= 2 else []

        l_clusters = cluster_by_price(
            self._active_lows, self.tolerance_pct, "low", min_cluster_size=2
        ) if len(self._active_lows) >= 2 else []

        self.active_bsl = []
        for cl in h_clusters:
            event = self._create_event(cl, 'bsl', 'active', -1)
            self.active_bsl.append(event)

        self.active_ssl = []
        for cl in l_clusters:
            event = self._create_event(cl, 'ssl', 'active', -1)
            self.active_ssl.append(event)

    def _resolve_remaining_pending(self):
        """
        Resolve any pending sweep/breakout that didn't get a confirming swing.
        Uses last candle's close to decide. Upgrades existing broken events.
        """
        for p in self._pending_bsl:
            last_close = self.ohlc[-1, 3]
            level = p['level']
            event_ref = p.get('event_ref')
            if last_close > level:
                if event_ref:
                    event_ref.status = 'breakout'
                else:
                    event = self._create_event(
                        p['cluster_info'], 'bsl', 'breakout', p['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(p['swing_indices'], 'high')
            elif last_close < level:
                # Price came back below — treat as sweep
                if event_ref:
                    event_ref.status = 'swept'
                else:
                    event = self._create_event(
                        p['cluster_info'], 'bsl', 'swept', p['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(p['swing_indices'], 'high')
            # If close ≈ level, leave as 'broken' (ambiguous)

        for p in self._pending_ssl:
            last_close = self.ohlc[-1, 3]
            level = p['level']
            event_ref = p.get('event_ref')
            if last_close < level:
                if event_ref:
                    event_ref.status = 'breakout'
                else:
                    event = self._create_event(
                        p['cluster_info'], 'ssl', 'breakout', p['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(p['swing_indices'], 'low')
            elif last_close > level:
                if event_ref:
                    event_ref.status = 'swept'
                else:
                    event = self._create_event(
                        p['cluster_info'], 'ssl', 'swept', p['penetration_candle']
                    )
                    self.all_events.append(event)
                    self._remove_swings_from_active(p['swing_indices'], 'low')

    # ======================== QUERY METHODS ========================

    def find_for_trade(self, trade_timestamp: int, trade_candle_idx: int,
                       lookback: int = 300) -> Dict:
        """
        Find BSL/SSL patterns relevant to a trade.
        Returns all events (active + swept + broken) within the lookback window.
        """
        window_start = trade_candle_idx - lookback

        # All events whose swings formed before the trade
        relevant_events = []
        for e in self.all_events:
            # Pattern must have formed before trade
            if e.formation_candle >= trade_candle_idx:
                continue
            # At least some swings in the lookback window
            if max(e.swing_indices) < window_start:
                continue
            # All swings must be before trade time
            if any(idx >= trade_candle_idx for idx in e.swing_indices):
                continue
            relevant_events.append(e)

        # Active patterns at trade time
        for e in self.active_bsl + self.active_ssl:
            if e.formation_candle >= trade_candle_idx:
                continue
            if max(e.swing_indices) < window_start:
                continue
            if any(idx >= trade_candle_idx for idx in e.swing_indices):
                continue
            relevant_events.append(e)

        bsl_events = [e for e in relevant_events if e.pattern_type == 'bsl']
        ssl_events = [e for e in relevant_events if e.pattern_type == 'ssl']

        return {
            'bsl_events': [e.to_dict() for e in bsl_events],
            'ssl_events': [e.to_dict() for e in ssl_events],
            'n_bsl': len(bsl_events),
            'n_ssl': len(ssl_events),
            'n_bsl_swept': sum(1 for e in bsl_events if e.is_swept),
            'n_bsl_breakout': sum(1 for e in bsl_events if e.is_breakout),
            'n_bsl_active': sum(1 for e in bsl_events if e.status == 'active'),
            'n_ssl_swept': sum(1 for e in ssl_events if e.is_swept),
            'n_ssl_breakout': sum(1 for e in ssl_events if e.is_breakout),
            'n_ssl_active': sum(1 for e in ssl_events if e.status == 'active'),
            'has_double_top': any(e.n_swings == 2 for e in bsl_events),
            'has_triple_top': any(e.n_swings >= 3 for e in bsl_events),
            'has_double_bottom': any(e.n_swings == 2 for e in ssl_events),
            'has_triple_bottom': any(e.n_swings >= 3 for e in ssl_events),
        }

    def get_all_patterns(self) -> List[PatternEvent]:
        """Get all patterns: active + dead."""
        return self.all_events + self.active_bsl + self.active_ssl

    def summary(self) -> str:
        lines = [f"ConsolidationEngine v2 (tf={self.tf}, tol={self.tolerance_pct}%)"]
        lines.append(f"  Swing Highs: {len(self.all_swing_highs)} total")
        lines.append(f"  Swing Lows:  {len(self.all_swing_lows)} total")
        lines.append(f"  Active Highs: {len(self._active_highs)} swings → {len(self.active_bsl)} BSL patterns")
        lines.append(f"  Active Lows:  {len(self._active_lows)} swings → {len(self.active_ssl)} SSL patterns")

        swept = [e for e in self.all_events if e.is_swept]
        broken = [e for e in self.all_events if e.is_breakout]
        lines.append(f"  Dead Patterns: {len(self.all_events)} total "
                     f"({len(swept)} swept, {len(broken)} breakout)")

        if self.active_bsl:
            lines.append(f"\n  ACTIVE BSL:")
            for e in self.active_bsl:
                lines.append(f"    {e.pattern_name}: {e.n_swings}sw "
                            f"@ {e.level:.1f} span={e.candle_span} "
                            f"swings={e.swing_indices}")

        if self.active_ssl:
            lines.append(f"\n  ACTIVE SSL:")
            for e in self.active_ssl:
                lines.append(f"    {e.pattern_name}: {e.n_swings}sw "
                            f"@ {e.level:.1f} span={e.candle_span} "
                            f"swings={e.swing_indices}")

        if swept:
            lines.append(f"\n  SWEPT patterns:")
            for e in swept:
                lines.append(f"    {e.pattern_type.upper()} {e.pattern_name}: "
                            f"{e.n_swings}sw @ {e.level:.1f} → swept @candle {e.event_candle_idx}")

        if broken:
            lines.append(f"\n  BREAKOUT patterns:")
            for e in broken:
                lines.append(f"    {e.pattern_type.upper()} {e.pattern_name}: "
                            f"{e.n_swings}sw @ {e.level:.1f} → break @candle {e.event_candle_idx}")

        return '\n'.join(lines)


# ======================== CONVENIENCE ========================

def run_on_ohlc(ohlc: np.ndarray, tf: str = '15m', lookback: int = 5,
                tolerance_pct: float = 0.5,
                timestamps: np.ndarray = None) -> ConsolidationEngine:
    """One-liner: OHLC → swings → incremental processing → patterns."""
    engine = ConsolidationEngine(tf=tf, tolerance_pct=tolerance_pct,
                                 swing_lookback=lookback)
    engine.run(ohlc, timestamps)
    return engine
