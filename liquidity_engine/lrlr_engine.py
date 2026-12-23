"""
LRLR / HRLR / SRLR — Candle-by-Candle Engine (v2)
===================================================

Incremental engine: feed one candle at a time.
  - Detects swings at multiple windows (5, 10, 15, 20, 30, 40, 50)
  - Runs 4 ratio pairs: (20,5), (30,10), (40,15), (50,20)
  - Pattern lifecycle: HRLR → SRLR conversion on 3rd swing
  - Multi-ratio scoring: 1pt, 2pt, 3pt, 4pt  
  - Deduplication: same major swing → keep highest points
  - HRLR invalidity: 50% retrace check, trendline break check

Supports both Swing HIGHS and Swing LOWS.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import json


# ═══════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════

@dataclass
class LRSwing:
    """A detected swing high or low."""
    idx: int            # absolute candle index
    price: float
    window: int         # which lookback window detected it (5, 10, 15, 20, 30, 40, 50)
    side: str           # "high" or "low"
    
    
@dataclass 
class LRPattern:
    """A detected LRLR / HRLR / SRLR pattern."""
    pattern_id: int
    pattern_type: str            # "lrlr", "hrlr", "srlr"
    side: str                    # "high" or "low"
    status: str                  # "active", "invalid", "converted", "mitigated"
    
    # Ratio that detected this
    ratio: Tuple[int, int]       # (major_window, minor_window)
    points: int                  # 1-4 based on ratio
    
    # The swings  
    major_idx: int               # candle index of major swing
    major_price: float
    minor_idx: int               # candle index of minor swing (after or before)
    minor_price: float
    minor_position: str          # "before" or "after"
    
    # Sweep info
    sweep_direction: str         # "none", "major_sweeps_minor", "minor_sweeps_major", "both_sides"
    
    # SRLR third point
    third_idx: int = -1
    third_price: float = 0.0
    third_position: str = ""     # "before" or "after"
    
    peak_price: float = 0.0
    base_price: float = 0.0
    
    # Invalidity tracking
    invalid_reason: str = ""
    invalid_at_candle: int = -1
    
    # Mitigation tracking (LRLR/HRLR: minor swing swept)
    mitigated_at_candle: int = -1
    
    # Invalidation trendline (for HRLR)
    inv_slope: float = 0.0       # slope of invalidation line
    inv_origin_idx: int = -1     # candle index where inv line starts
    inv_origin_price: float = 0.0
    
    # 50% retrace tracking
    swing_low_after: int = -1    # candle idx of first swing low after HRLR
    swing_low_price: float = 0.0
    down_leg_size: float = 0.0   # peak_price - swing_low_price
    
    # Converted from
    converted_from_id: int = -1  # pattern_id of the HRLR this SRLR was born from
    
    # Cross-engine overlap tracking (for pipeline)
    overlap_checked: bool = False
    overlap_found: bool = False
    overlap_details: List = field(default_factory=list)
    # Each entry: {
    #   "source": "consolidation" or "trendline",
    #   "source_id": 5,
    #   "source_name": "equal_highs_2" or "G12(high)",
    #   "shared_swings": [100, 110],
    #   "source_status": "active" / "swept" / "mitigated",
    # }
    
    def to_dict(self):
        return {
            'pattern_id': self.pattern_id,
            'pattern_type': self.pattern_type,
            'side': self.side,
            'status': self.status,
            'ratio': list(self.ratio),
            'points': self.points,
            'major_idx': self.major_idx,
            'major_price': round(self.major_price, 2),
            'minor_idx': self.minor_idx,
            'minor_price': round(self.minor_price, 2),
            'minor_position': self.minor_position,
            'sweep_direction': self.sweep_direction,
            'third_idx': self.third_idx,
            'third_price': round(self.third_price, 2),
            'third_position': self.third_position,
            'peak_price': round(self.peak_price, 2),
            'base_price': round(self.base_price, 2),
            'invalid_reason': self.invalid_reason,
            'invalid_at_candle': self.invalid_at_candle,
            'mitigated_at_candle': self.mitigated_at_candle,
            'inv_slope': round(self.inv_slope, 6),
            'inv_origin_idx': self.inv_origin_idx,
            'inv_origin_price': round(self.inv_origin_price, 2),
            'swing_low_after': self.swing_low_after,
            'swing_low_price': round(self.swing_low_price, 2),
            'down_leg_size': round(self.down_leg_size, 2),
            'converted_from_id': self.converted_from_id,
            'overlap_checked': self.overlap_checked,
            'overlap_found': self.overlap_found,
            'overlap_details': self.overlap_details,
        }


# ═══════════════════════════════════════════════════════════════════
#  RATIO CONFIG
# ═══════════════════════════════════════════════════════════════════

RATIOS = [
    # (major_window, minor_window, points)
    (20, 5, 1),
    (30, 10, 2),
    (40, 15, 3),
    (50, 20, 4),
]

# Per-ratio max minor distance: bigger window → swings further apart
# Formula: int(major_window * 2.5)
RATIO_MAX_DIST = {(mw, nw): int(mw * 2.5) for mw, nw, _ in RATIOS}
# → {(20,5):50, (30,10):75, (40,15):100, (50,20):125}

RATIO_PRICE_TOL = {
    (20, 5): 2.0,
    (30, 10): 2.5,
    (40, 15): 3.0,
    (50, 20): 3.5,
}


# All unique window sizes we need swing detection for
ALL_WINDOWS = sorted(set(w for r in RATIOS for w in (r[0], r[1])))
# → [5, 10, 15, 20, 30, 40, 50]


# ═══════════════════════════════════════════════════════════════════
#  ENGINE
# ═══════════════════════════════════════════════════════════════════

class LRLREngine:
    """
    Candle-by-candle LRLR/HRLR/SRLR detection engine.
    
    Usage:
        engine = LRLREngine()
        for candle in ohlc_stream:
            events = engine.process_candle(candle)
            # events = list of (event_type, pattern) tuples
    """
    
    def __init__(self, min_leg_pct: float = 1.5, price_tol_pct: float = 2.0,
                 max_minor_distance: int = 30):
        self.min_leg_pct = min_leg_pct
        self.price_tol_pct = price_tol_pct
        self.max_minor_distance = max_minor_distance
        
        # Candle buffer (full history for lookback)
        self.highs: List[float] = []
        self.lows: List[float] = []
        self.candle_count = 0
        
        # Swing storage per window size
        # Key = window_size, Value = list of LRSwing
        self.swing_highs: Dict[int, List[LRSwing]] = {w: [] for w in ALL_WINDOWS}
        self.swing_lows: Dict[int, List[LRSwing]] = {w: [] for w in ALL_WINDOWS}
        
        # Already confirmed swing indices per window (to avoid re-emitting)
        self._confirmed_high_idx: Dict[int, set] = {w: set() for w in ALL_WINDOWS}
        self._confirmed_low_idx: Dict[int, set] = {w: set() for w in ALL_WINDOWS}
        
        # Pattern storage
        self.patterns: List[LRPattern] = []
        self.next_pid = 1
        
        # Track which major_idx already has a pattern per ratio+side
        # Key = (ratio_tuple, side, major_idx), prevents duplicate patterns
        self._pattern_keys: set = set()
    
    def process_candle(self, o: float, h: float, l: float, c: float) -> List[tuple]:
        """
        Process one new candle. Returns list of events:
          ("new", pattern)      — new pattern detected
          ("converted", pattern) — HRLR converted to SRLR
          ("invalid", pattern)   — pattern invalidated
        """
        self.highs.append(h)
        self.lows.append(l)
        idx = self.candle_count
        self.candle_count += 1
        
        events = []
        
        # ── 1. Check for new swings at all window sizes ──────────
        new_swing_highs = {}   # window → LRSwing (if newly confirmed)
        new_swing_lows = {}
        
        for w in ALL_WINDOWS:
            sh = self._check_swing_high(idx, w)
            if sh is not None:
                new_swing_highs[w] = sh
                self.swing_highs[w].append(sh)
            
            sl = self._check_swing_low(idx, w)
            if sl is not None:
                new_swing_lows[w] = sl
                self.swing_lows[w].append(sl)
        
        # ── 2. For each ratio pair, check if new patterns formed ─
        for major_w, minor_w, pts in RATIOS:
            ratio_key = (major_w, minor_w)
            
            # ── SWING HIGHS ──
            if major_w in new_swing_highs:
                ev = self._check_pattern_at_major(new_swing_highs[major_w], ratio_key, pts, "high")
                events.extend(ev)
            if minor_w in new_swing_highs:
                ev = self._check_srlr_conversion(new_swing_highs[minor_w], ratio_key, pts, "high")
                events.extend(ev)
            
            # ── SWING LOWS ──
            if major_w in new_swing_lows:
                ev = self._check_pattern_at_major(new_swing_lows[major_w], ratio_key, pts, "low")
                events.extend(ev)
            if minor_w in new_swing_lows:
                ev = self._check_srlr_conversion(new_swing_lows[minor_w], ratio_key, pts, "low")
                events.extend(ev)
        
        # ── 3. Run invalidity checks on active HRLR patterns ────
        ev = self._check_invalidations(idx)
        events.extend(ev)
        
        return events
    
    # ─── SWING DETECTION ──────────────────────────────────────────
    
    def _check_swing_high(self, current_idx: int, window: int) -> Optional[LRSwing]:
        """Check if candle at (current_idx - window) is a confirmed swing high."""
        candidate = current_idx - window
        if candidate < window:
            return None
        if candidate in self._confirmed_high_idx[window]:
            return None
        
        # Check if highs[candidate] is max in [candidate-window, candidate+window]
        start = candidate - window
        end = candidate + window + 1  # inclusive
        if end > len(self.highs):
            return None
        
        val = self.highs[candidate]
        window_slice = self.highs[start:end]
        
        if val == max(window_slice) and window_slice.count(val) == 1:
            self._confirmed_high_idx[window].add(candidate)
            return LRSwing(idx=candidate, price=val, window=window, side="high")
        
        return None
    
    def _check_swing_low(self, current_idx: int, window: int) -> Optional[LRSwing]:
        """Check if candle at (current_idx - window) is a confirmed swing low."""
        candidate = current_idx - window
        if candidate < window:
            return None
        if candidate in self._confirmed_low_idx[window]:
            return None
        
        start = candidate - window
        end = candidate + window + 1
        if end > len(self.lows):
            return None
        
        val = self.lows[candidate]
        window_slice = self.lows[start:end]
        
        if val == min(window_slice) and window_slice.count(val) == 1:
            self._confirmed_low_idx[window].add(candidate)
            return LRSwing(idx=candidate, price=val, window=window, side="low")
        
        return None
    
    # ─── EXTREMUM CHECK ───────────────────────────────────────────
    
    def _is_extremum(self, major_sw: LRSwing, major_window: int, side: str) -> bool:
        """
        Check if this major swing is a TRUE structural peak (high) or trough (low).
        Must have significant move on at least one side (left).
        """
        swings = self.swing_highs[major_window] if side == "high" else self.swing_lows[major_window]
        if len(swings) < 2:
            return True
        
        price = major_sw.price
        tol = price * (self.min_leg_pct / 100.0)
        
        left_ok = False
        count = 0
        for sw in reversed(swings):
            if sw.idx >= major_sw.idx:
                continue
            if side == "high" and sw.price < price - tol:
                left_ok = True
                break
            elif side == "low" and sw.price > price + tol:
                left_ok = True
                break
            count += 1
            if count >= 3:
                break
        
        return left_ok or len(swings) <= 2
    
    # ─── PATTERN DETECTION ────────────────────────────────────────
    
    def _check_pattern_at_major(self, major_sw: LRSwing, 
                                 ratio: Tuple[int, int], pts: int,
                                 side: str = "high") -> List[tuple]:
        """
        When a new major swing is confirmed, look for a minor swing
        BEFORE it. Works for both HIGH and LOW sides.
        """
        events = []
        major_w, minor_w = ratio
        
        if not self._is_extremum(major_sw, major_w, side):
            return events
        
        pkey = (ratio, side, major_sw.idx)
        if pkey in self._pattern_keys:
            return events
        
        max_dist = RATIO_MAX_DIST.get(ratio, self.max_minor_distance)
        minor_before = self._find_minor_before(major_sw, minor_w, side, max_dist=max_dist, ratio=ratio)
        if minor_before is None:
            return events
        
        # Classify sweep
        if side == "high":
            # For highs: major > minor → major swept minor
            if major_sw.price > minor_before.price:
                sweep, ptype = "major_sweeps_minor", "hrlr"
            else:
                sweep, ptype = "none", "lrlr"
        else:
            # For lows: major < minor → major went LOWER to sweep
            if major_sw.price < minor_before.price:
                sweep, ptype = "major_sweeps_minor", "hrlr"
            else:
                sweep, ptype = "none", "lrlr"
        
        pat = LRPattern(
            pattern_id=self.next_pid,
            pattern_type=ptype,
            side=side,
            status="active",
            ratio=ratio,
            points=pts,
            major_idx=major_sw.idx,
            major_price=major_sw.price,
            minor_idx=minor_before.idx,
            minor_price=minor_before.price,
            minor_position="before",
            sweep_direction=sweep,
            peak_price=max(major_sw.price, minor_before.price),
            base_price=min(major_sw.price, minor_before.price),
        )
        
        if ptype == "hrlr":
            self._compute_inv_trendline(pat)
        
        self.next_pid += 1
        self._pattern_keys.add(pkey)
        self.patterns.append(pat)
        events.append(("new", pat))
        
        return events
    
    def _get_swing_store(self, side: str):
        """Return (swing_dict, confirmed_dict) for the given side."""
        if side == "high":
            return self.swing_highs, self._confirmed_high_idx
        else:
            return self.swing_lows, self._confirmed_low_idx
    
    def _find_minor_before(self, major_sw: LRSwing, minor_w: int, side: str = "high",
                           max_dist: int = None, ratio: Tuple[int, int] = None) -> Optional[LRSwing]:
        """Find closest minor swing BEFORE major, within distance & price tolerance."""
        if max_dist is None:
            max_dist = self.max_minor_distance
        swings_dict, confirmed_dict = self._get_swing_store(side)
        minor_swings = swings_dict[minor_w]
        major_idx_set = confirmed_dict[major_sw.window]
        
        tol_pct = RATIO_PRICE_TOL.get(ratio, self.price_tol_pct) if ratio else self.price_tol_pct
        price_tol = major_sw.price * (tol_pct / 100.0)
        best = None
        best_dist = float('inf')
        
        for sw in reversed(minor_swings):
            if sw.idx >= major_sw.idx:
                continue
            dist = major_sw.idx - sw.idx
            if dist > max_dist:
                break
            if sw.idx in major_idx_set:
                continue
            if abs(sw.price - major_sw.price) > price_tol:
                continue
            if dist < best_dist:
                best = sw
                best_dist = dist
        
        return best
    
    # ─── SRLR CONVERSION ─────────────────────────────────────────
    
    def _check_srlr_conversion(self, new_minor: LRSwing,
                                ratio: Tuple[int, int], pts: int,
                                side: str = "high") -> List[tuple]:
        """
        When a new minor swing appears, check if it's the 3rd swing
        that converts an existing HRLR/LRLR into SRLR.
        Also check if this minor + existing major → new "after" pattern.
        Works for both HIGH and LOW sides.
        """
        events = []
        major_w, minor_w = ratio
        
        if new_minor.window != minor_w:
            return events
        
        # ── SRLR conversion check ──
        for pat in self.patterns:
            if pat.status != "active" or pat.side != side:
                continue
            if pat.ratio != ratio or pat.pattern_type != "hrlr":
                continue  # SRLR only from HRLR (not LRLR or existing SRLR)
            
            max_dist = RATIO_MAX_DIST.get(pat.ratio, self.max_minor_distance)
            dist = abs(new_minor.idx - pat.major_idx)
            if dist > max_dist:
                continue
            
            tol_pct = RATIO_PRICE_TOL.get(pat.ratio, self.price_tol_pct)
            price_tol = pat.major_price * (tol_pct / 100.0)
            if abs(new_minor.price - pat.major_price) > price_tol:
                continue
            
            if pat.minor_position == "before" and new_minor.idx > pat.major_idx:
                pat.pattern_type = "srlr"
                pat.third_idx = new_minor.idx
                pat.third_price = new_minor.price
                pat.third_position = "after"
                pat.sweep_direction = "both_sides"
                pat.peak_price = max(pat.major_price, pat.minor_price, new_minor.price)
                pat.base_price = min(pat.major_price, pat.minor_price, new_minor.price)
                pat.inv_slope = 0.0
                events.append(("converted", pat))
                
            elif pat.minor_position == "after" and new_minor.idx < pat.major_idx:
                pat.pattern_type = "srlr"
                pat.third_idx = new_minor.idx
                pat.third_price = new_minor.price
                pat.third_position = "before"
                pat.sweep_direction = "both_sides"
                pat.peak_price = max(pat.major_price, pat.minor_price, new_minor.price)
                pat.base_price = min(pat.major_price, pat.minor_price, new_minor.price)
                pat.inv_slope = 0.0
                events.append(("converted", pat))
        
        # ── New "after" pattern check ──
        swings_dict, confirmed_dict = self._get_swing_store(side)
        major_swings = swings_dict[major_w]
        
        for msw in reversed(major_swings):
            dist = new_minor.idx - msw.idx
            if dist < 0:
                continue
            max_dist = RATIO_MAX_DIST.get(ratio, self.max_minor_distance)
            if dist > max_dist:
                break
            
            pkey = (ratio, side, msw.idx)
            if pkey in self._pattern_keys:
                continue
            
            sw_obj = LRSwing(idx=msw.idx, price=msw.price, window=major_w, side=side)
            if not self._is_extremum(sw_obj, major_w, side):
                continue
            
            if new_minor.idx in confirmed_dict[major_w]:
                continue
            
            tol_pct = RATIO_PRICE_TOL.get(ratio, self.price_tol_pct)
            price_tol = msw.price * (tol_pct / 100.0)
            if abs(new_minor.price - msw.price) > price_tol:
                continue
            
            # Classify sweep
            if side == "high":
                if new_minor.price > msw.price:
                    sweep, ptype = "minor_sweeps_major", "hrlr"
                else:
                    sweep, ptype = "none", "lrlr"
            else:
                if new_minor.price < msw.price:
                    sweep, ptype = "minor_sweeps_major", "hrlr"
                else:
                    sweep, ptype = "none", "lrlr"
            
            pat = LRPattern(
                pattern_id=self.next_pid,
                pattern_type=ptype,
                side=side,
                status="active",
                ratio=ratio,
                points=pts,
                major_idx=msw.idx,
                major_price=msw.price,
                minor_idx=new_minor.idx,
                minor_price=new_minor.price,
                minor_position="after",
                sweep_direction=sweep,
                peak_price=max(msw.price, new_minor.price),
                base_price=min(msw.price, new_minor.price),
            )
            
            if ptype == "hrlr":
                self._compute_inv_trendline(pat)
            
            self.next_pid += 1
            self._pattern_keys.add(pkey)
            self.patterns.append(pat)
            events.append(("new", pat))
        
        return events
    
    # ─── INVALIDATION ─────────────────────────────────────────────
    
    def _compute_inv_trendline(self, pat: LRPattern):
        """
        Compute invalidation trendline for HRLR.
        For HIGHs: line from peak with slope = -1 * original
        For LOWs: line from trough with slope = -1 * original (goes up)
        """
        if pat.minor_position == "before":
            x1, y1 = pat.minor_idx, pat.minor_price
            x2, y2 = pat.major_idx, pat.major_price
        else:
            x1, y1 = pat.major_idx, pat.major_price
            x2, y2 = pat.minor_idx, pat.minor_price
        
        dx = x2 - x1
        if dx == 0:
            return
        
        original_slope = (y2 - y1) / dx
        inv_slope = -1.0 * original_slope
        
        # Origin = the extreme swing (highest for high, lowest for low)
        if pat.side == "high":
            if pat.major_price >= pat.minor_price:
                pat.inv_origin_idx = pat.major_idx
                pat.inv_origin_price = pat.major_price
            else:
                pat.inv_origin_idx = pat.minor_idx
                pat.inv_origin_price = pat.minor_price
        else:  # low
            if pat.major_price <= pat.minor_price:
                pat.inv_origin_idx = pat.major_idx
                pat.inv_origin_price = pat.major_price
            else:
                pat.inv_origin_idx = pat.minor_idx
                pat.inv_origin_price = pat.minor_price
        
        pat.inv_slope = inv_slope
    
    def _check_invalidations(self, current_idx: int) -> List[tuple]:
        """Check all active patterns for invalidation + mitigation."""
        events = []
        
        if current_idx < 1:
            return events
        
        # ── LRLR/HRLR/SRLR Mitigation: minor swing swept ──
        for pat in self.patterns:
            if pat.status != "active":
                continue
            
            # Minor swing = the 2nd swing (not the major structural one)
            # If ANY candle sweeps it even slightly → mitigated
            minor_p = pat.minor_price
            
            if pat.side == "high":
                # For HIGH patterns: minor is a swing high
                # Mitigated if any candle HIGH >= minor_price (swept the level)
                if self.highs[current_idx] >= minor_p:
                    pat.status = "mitigated"
                    pat.invalid_reason = "minor_swept"
                    pat.mitigated_at_candle = current_idx
                    events.append(("mitigated", pat))
                    continue
            else:
                # For LOW patterns: minor is a swing low
                # Mitigated if any candle LOW <= minor_price
                if self.lows[current_idx] <= minor_p:
                    pat.status = "mitigated"
                    pat.invalid_reason = "minor_swept"
                    pat.mitigated_at_candle = current_idx
                    events.append(("mitigated", pat))
                    continue
        
        # ── HRLR-specific invalidation checks ──
        for pat in self.patterns:
            if pat.status != "active" or pat.pattern_type != "hrlr":
                continue
            
            # ── Check 1: Invalidation trendline break ──
            if pat.inv_slope != 0.0 and pat.inv_origin_idx >= 0:
                dx = current_idx - pat.inv_origin_idx
                if dx > 0:
                    inv_price = pat.inv_origin_price + pat.inv_slope * dx
                    if pat.side == "high":
                        # Line goes down from peak → invalid if HIGH goes above
                        if self.highs[current_idx] > inv_price:
                            pat.status = "invalid"
                            pat.invalid_reason = "trendline_break"
                            pat.invalid_at_candle = current_idx
                            events.append(("invalid", pat))
                            continue
                    else:  # low
                        # Line goes up from trough → invalid if LOW goes below
                        if self.lows[current_idx] < inv_price:
                            pat.status = "invalid"
                            pat.invalid_reason = "trendline_break"
                            pat.invalid_at_candle = current_idx
                            events.append(("invalid", pat))
                            continue
            
            # ── Check 2: 50% retrace ──
            pattern_end = max(pat.major_idx, pat.minor_idx)
            
            if pat.side == "high":
                # Track swing low after HRLR high
                if pat.swing_low_after == -1:
                    for sl in reversed(self.swing_lows.get(5, [])):
                        if sl.idx <= pattern_end:
                            break
                        if sl.idx > current_idx:
                            continue
                        pat.swing_low_after = sl.idx
                        pat.swing_low_price = sl.price
                        pat.down_leg_size = pat.peak_price - sl.price
                        break
                
                if pat.swing_low_after > 0 and pat.down_leg_size > 0:
                    retrace_level = pat.swing_low_price + pat.down_leg_size * 0.5
                    if self.highs[current_idx] >= retrace_level:
                        pat.status = "invalid"
                        pat.invalid_reason = "50pct_retrace"
                        pat.invalid_at_candle = current_idx
                        events.append(("invalid", pat))
            else:  # low
                # Track swing high after HRLR low
                if pat.swing_low_after == -1:  # reuse field for "swing_high_after"
                    for sh in reversed(self.swing_highs.get(5, [])):
                        if sh.idx <= pattern_end:
                            break
                        if sh.idx > current_idx:
                            continue
                        pat.swing_low_after = sh.idx
                        pat.swing_low_price = sh.price
                        pat.down_leg_size = sh.price - pat.base_price  # up leg
                        break
                
                if pat.swing_low_after > 0 and pat.down_leg_size > 0:
                    retrace_level = pat.swing_low_price - pat.down_leg_size * 0.5
                    if self.lows[current_idx] <= retrace_level:
                        pat.status = "invalid"
                        pat.invalid_reason = "50pct_retrace"
                        pat.invalid_at_candle = current_idx
                        events.append(("invalid", pat))
        
        return events
    
    # ─── DEDUPLICATION & SCORING ──────────────────────────────────
    
    def get_deduplicated_patterns(self) -> List[LRPattern]:
        """
        Return patterns deduplicated by (major_idx, side).
        If same major_idx+side appears in multiple ratios → keep highest points.
        """
        by_key: Dict[tuple, List[LRPattern]] = {}
        for pat in self.patterns:
            key = (pat.major_idx, pat.side)
            if key not in by_key:
                by_key[key] = []
            by_key[key].append(pat)
        
        result = []
        for key, pats in sorted(by_key.items()):
            # Prefer SRLR (evolved form), then highest points
            srlr_versions = [p for p in pats if p.pattern_type == "srlr"]
            if srlr_versions:
                best = max(srlr_versions, key=lambda p: p.points)
            else:
                best = max(pats, key=lambda p: p.points)
            result.append(best)
        
        return result
    
    def summary(self) -> str:
        """Print summary of all detected patterns."""
        deduped = self.get_deduplicated_patterns()
        active = [p for p in deduped if p.status == "active"]
        invalid = [p for p in deduped if p.status == "invalid"]
        
        lrlr = [p for p in deduped if p.pattern_type == "lrlr"]
        hrlr = [p for p in deduped if p.pattern_type == "hrlr"]
        srlr = [p for p in deduped if p.pattern_type == "srlr"]
        
        highs_only = [p for p in deduped if p.side == "high"]
        lows_only = [p for p in deduped if p.side == "low"]
        
        lines = [
            f"LRLR Engine v2 — {len(deduped)} patterns (deduped from {len(self.patterns)} raw)",
            f"  HIGH side: {len(highs_only)}  |  LOW side: {len(lows_only)}",
            f"  LRLR: {len(lrlr)}  |  HRLR: {len(hrlr)}  |  SRLR: {len(srlr)}",
            f"  Active: {len(active)}  |  Invalid: {len(invalid)}",
            f"",
            f"  Points distribution:",
        ]
        for pts in [1, 2, 3, 4]:
            n = sum(1 for p in deduped if p.points == pts)
            lines.append(f"    {pts}pt: {n} patterns")
        
        lines.append(f"\n  Sample HRLR-HIGH (first 5):")
        for p in [p for p in hrlr if p.side == "high"][:5]:
            lines.append(f"    #{p.pattern_id} r={p.ratio} {p.points}pt "
                        f"maj@{p.major_idx}({p.major_price:.1f}) "
                        f"min@{p.minor_idx}({p.minor_price:.1f}) "
                        f"{p.status} {p.invalid_reason}")
        
        lines.append(f"\n  Sample HRLR-LOW (first 5):")
        for p in [p for p in hrlr if p.side == "low"][:5]:
            lines.append(f"    #{p.pattern_id} r={p.ratio} {p.points}pt "
                        f"maj@{p.major_idx}({p.major_price:.1f}) "
                        f"min@{p.minor_idx}({p.minor_price:.1f}) "
                        f"{p.status} {p.invalid_reason}")
        
        lines.append(f"\n  Sample SRLR (first 5):")
        for p in srlr[:5]:
            lines.append(f"    #{p.pattern_id} r={p.ratio} {p.points}pt side={p.side} "
                        f"maj@{p.major_idx}({p.major_price:.1f}) "
                        f"3rd@{p.third_idx}({p.third_price:.1f}) "
                        f"{p.status}")
        
        return '\n'.join(lines)

    # ─── Checkpoint / Resume ──────────────────────────────────────

    def to_checkpoint(self) -> dict:
        """Serialize full engine state for resume without replay."""
        def _swings_to_list(sw_dict):
            return {str(w): [{'idx': s.idx, 'price': s.price, 'window': s.window, 'side': s.side}
                             for s in swings]
                    for w, swings in sw_dict.items()}

        return {
            'min_leg_pct': self.min_leg_pct,
            'price_tol_pct': self.price_tol_pct,
            'max_minor_distance': self.max_minor_distance,
            'highs': list(self.highs),
            'lows': list(self.lows),
            'candle_count': self.candle_count,
            'swing_highs': _swings_to_list(self.swing_highs),
            'swing_lows': _swings_to_list(self.swing_lows),
            'confirmed_high_idx': {str(w): list(s) for w, s in self._confirmed_high_idx.items()},
            'confirmed_low_idx': {str(w): list(s) for w, s in self._confirmed_low_idx.items()},
            'patterns': [p.to_dict() for p in self.patterns],
            'next_pid': self.next_pid,
            'pattern_keys': [list(k) for k in self._pattern_keys],
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'LRLREngine':
        """Restore engine state from checkpoint. NO replay needed."""
        obj = cls(
            min_leg_pct=cp.get('min_leg_pct', 1.5),
            price_tol_pct=cp.get('price_tol_pct', 2.0),
            max_minor_distance=cp.get('max_minor_distance', 30),
        )
        obj.highs = list(cp['highs'])
        obj.lows = list(cp['lows'])
        obj.candle_count = cp['candle_count']
        obj.next_pid = cp['next_pid']

        # Restore swings
        for w_str, swings_data in cp['swing_highs'].items():
            w = int(w_str)
            if w in obj.swing_highs:
                obj.swing_highs[w] = [
                    LRSwing(idx=s['idx'], price=s['price'],
                            window=s['window'], side=s['side'])
                    for s in swings_data
                ]
        for w_str, swings_data in cp['swing_lows'].items():
            w = int(w_str)
            if w in obj.swing_lows:
                obj.swing_lows[w] = [
                    LRSwing(idx=s['idx'], price=s['price'],
                            window=s['window'], side=s['side'])
                    for s in swings_data
                ]

        # Restore confirmed sets
        for w_str, idx_list in cp['confirmed_high_idx'].items():
            w = int(w_str)
            if w in obj._confirmed_high_idx:
                obj._confirmed_high_idx[w] = set(idx_list)
        for w_str, idx_list in cp['confirmed_low_idx'].items():
            w = int(w_str)
            if w in obj._confirmed_low_idx:
                obj._confirmed_low_idx[w] = set(idx_list)

        # Restore patterns
        for pd in cp['patterns']:
            pat = LRPattern(
                pattern_id=pd['pattern_id'],
                pattern_type=pd['pattern_type'],
                side=pd['side'],
                status=pd['status'],
                ratio=tuple(pd['ratio']),
                points=pd['points'],
                major_idx=pd['major_idx'],
                major_price=pd['major_price'],
                minor_idx=pd['minor_idx'],
                minor_price=pd['minor_price'],
                minor_position=pd['minor_position'],
                sweep_direction=pd['sweep_direction'],
                third_idx=pd.get('third_idx', -1),
                third_price=pd.get('third_price', 0.0),
                third_position=pd.get('third_position', ''),
                peak_price=pd.get('peak_price', 0.0),
                base_price=pd.get('base_price', 0.0),
                invalid_reason=pd.get('invalid_reason', ''),
                invalid_at_candle=pd.get('invalid_at_candle', -1),
                mitigated_at_candle=pd.get('mitigated_at_candle', -1),
                inv_slope=pd.get('inv_slope', 0.0),
                inv_origin_idx=pd.get('inv_origin_idx', -1),
                inv_origin_price=pd.get('inv_origin_price', 0.0),
                swing_low_after=pd.get('swing_low_after', -1),
                swing_low_price=pd.get('swing_low_price', 0.0),
                down_leg_size=pd.get('down_leg_size', 0.0),
                converted_from_id=pd.get('converted_from_id', -1),
                overlap_checked=pd.get('overlap_checked', False),
                overlap_found=pd.get('overlap_found', False),
                overlap_details=pd.get('overlap_details', []),
            )
            obj.patterns.append(pat)

        # Restore pattern keys
        obj._pattern_keys = set()
        for k in cp.get('pattern_keys', []):
            if len(k) >= 3:
                obj._pattern_keys.add((tuple(k[0]) if isinstance(k[0], list) else k[0],
                                       k[1] if not isinstance(k[1], list) else tuple(k[1]),
                                       k[2]))

        return obj
