"""
Liquidity Engine v2 — Fully Incremental
=========================================
Single process_candle() entry point. No batch re-runs.

Architecture:
  1. SwingDetector → shared swing detection (window=5)
  2. IncrementalTLEngine → trendline groups, per-candle mitigation
  3. IncrementalConsEngine → BSL/SSL clusters, per-candle penetration
  4. LRLREngine → multi-window LRLR/HRLR/SRLR (already incremental)
  5. ML detection at sweep-time (not post-processing)
  6. Overlap check only when new LRLR pattern forms
  7. DataManager → active/history separation, checkpoint
"""

import sys
import os
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from .lrlr_engine import LRLREngine, LRPattern
from .swing_detector import SwingDetector, SwingPoint
from .tl_engine import IncrementalTLEngine
from .cons_engine import IncrementalConsEngine
from .data_manager import DataManager, MLSwing


# ═══════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════════════

@dataclass
class EngineConfig:
    swing_lookback: int = 5
    tl_tolerance_pct: float = 1.0
    tl_min_touches: int = 3
    cons_tolerance_pct: float = 0.5
    ml_big_window_threshold: int = 20
    overlap_tol_pct: float = 2.0


# ═══════════════════════════════════════════════════════════════════
#  MAIN ENGINE
# ═══════════════════════════════════════════════════════════════════

class LiquidityEngineV2:
    """
    Fully incremental liquidity detection engine.

    Usage:
        engine = LiquidityEngineV2()
        for o, h, l, c, ts in candles:
            result = engine.process_candle(o, h, l, c, ts)
            # result has: patterns, counts, events
    """

    def __init__(self, config: EngineConfig = None):
        self.config = config or EngineConfig()

        # Sub-engines
        self._swing_det = SwingDetector(lookback=self.config.swing_lookback)
        self._tl_engine = IncrementalTLEngine(
            tolerance_pct=self.config.tl_tolerance_pct,
            min_touches=self.config.tl_min_touches
        )
        self._cons_engine = IncrementalConsEngine(
            tolerance_pct=self.config.cons_tolerance_pct
        )
        self._lrlr_engine = LRLREngine()

        # Data Manager
        self._data = DataManager()

        # State
        self._candle_count = 0
        self._ohlc_buf: List[List[float]] = []  # for overlap price checks
        self._ts_buf: List[int] = []

        # ML tracking — keyed by (pattern_type, level) since active clusters lack unique IDs
        self._compromised_keys: set = set()    # (type, level) marked compromised
        self._ml_consumed_keys: set = set()    # (type, level) already swept by ML
        # Buffer: when check_candle breaks an SSL/BSL pattern, record it here.
        # When LRLR swing confirms later, we match against this buffer.
        # Format: list of {candle_idx, pattern_type, pattern_name, level, side}
        self._broken_pattern_buffer: List[Dict] = []
        self._ml_consumed_tl: set = set()    # TL group_ids already swept by ML
        self._ml_consumed_lrlr: set = set()  # LRLR pattern_ids already swept by ML
        self._breakout_keys: set = set()     # Patterns that resolved to breakout (buffer skip only)

    # ─── Main Entry Point ─────────────────────────────────────────

    def process_candle(self, o: float, h: float, l: float, c: float,
                       ts: int = 0) -> dict:
        """
        Process one new candle. Returns result dict.

        Flow:
        1. Store candle
        2. Shared swing detection
        3. Feed swings to TL + Cons
        4. LRLR process_candle
        5. Per-candle mitigation/penetration checks
        6. ML at sweep-time
        7. Overlap (if new LRLR pattern)
        8. Update DataManager → return result
        """
        idx = self._candle_count
        self._ohlc_buf.append([float(o), float(h), float(l), float(c)])
        self._ts_buf.append(int(ts))
        self._candle_count += 1

        all_events = []

        # ── Step 2: Shared swing detection ────────────────────────
        new_high, new_low = self._swing_det.feed_candle(h, l, ts)

        # ── Step 3: Feed swings to TL + Cons ──────────────────────
        if new_high:
            self._tl_engine.process_swing(new_high)
            cons_events = self._cons_engine.process_swing(new_high, current_candle_idx=idx)
            all_events.extend(cons_events)

        if new_low:
            self._tl_engine.process_swing(new_low)
            cons_events = self._cons_engine.process_swing(new_low, current_candle_idx=idx)
            all_events.extend(cons_events)

        # ── Step 4: LRLR (own multi-window swings) ────────────────
        lrlr_events = self._lrlr_engine.process_candle(
            float(o), float(h), float(l), float(c)
        )

        # ── Step 4.5a: Compromised check BEFORE ML scan ────────────
        self._apply_compromised_status()

        # ── Step 4.5b: ML scan BEFORE check_candle ─────────────────
        #    Patterns are still 'active' here (check_candle hasn't
        #    broken them yet). ML is PERSISTENT — only scan NEW swings.
        self._scan_ml_incremental()

        # ── Step 5: Per-candle checks (breaks/mitigations) ────────
        tl_events = self._tl_engine.check_candle(idx, h, l)
        cons_candle_events = self._cons_engine.check_candle(idx, h, l, candle_close=c)
        all_events.extend(tl_events)
        all_events.extend(cons_candle_events)

        # ── Step 5.1: Buffer broken cons patterns for delayed ML ──
        #    Both SSL/BSL broken events are buffered. The buffer match
        #    will create ML when the LRLR swing confirms. If the pattern
        #    resolves to breakout before the swing confirms, cons_breakout
        #    marks it consumed → no false ML.
        for evt in cons_candle_events:
            etype = evt.get('type', '')
            if etype == 'cons_broken':
                pt = evt.get('pattern_type', 'ssl')
                side = 'low' if pt == 'ssl' else 'high'
                ckey = (pt, evt['level'])
                if ckey not in self._compromised_keys and ckey not in self._ml_consumed_keys:
                    self._broken_pattern_buffer.append({
                        'candle_idx': evt['candle_idx'],
                        'pattern_name': evt['pattern_name'],
                        'level': evt['level'],
                        'side': side,
                    })
            elif etype == 'cons_swept':
                # Confirmed sweep — also buffer for ML matching
                side = 'high' if evt.get('pattern_type') == 'bsl' else 'low'
                pt = evt.get('pattern_type', 'ssl')
                ckey = (pt, evt['level'])
                if ckey not in self._compromised_keys and ckey not in self._ml_consumed_keys:
                    self._broken_pattern_buffer.append({
                        'candle_idx': evt.get('event_candle', evt.get('candle_idx', idx)),
                        'pattern_name': evt.get('pattern_name', ''),
                        'level': evt['level'],
                        'side': side,
                    })
            elif etype == 'cons_breakout':
                # Breakout = NOT manipulation. Only used by buffer to skip
                # broken entries that resolved to breakout. NOT added to
                # consumed_keys because breakout patterns may still be
                # swept by later ML from regular scan.
                pt = evt.get('pattern_type', 'ssl')
                ckey = (pt, evt['level'])
                self._breakout_keys.add(ckey)

        # ── Step 5.5: ML sweep check ─────────────────────────────
        self._check_ml_sweep(idx, h, l)

        # ── Step 6: Update ML windows from LRLR ──────────────────
        self._update_ml_windows()

        # ── Step 7: Overlap (if new LRLR pattern) ─────────────────
        new_lrlr_patterns = [e for e in (lrlr_events or []) if e[0] == 'new']
        if new_lrlr_patterns:
            self._check_overlap()
            self._check_lrlr_sweep()

        # ── Step 8: Build result ──────────────────────────────────
        tl_pats = self._tl_engine.extract_patterns()
        cons_pats = self._cons_engine.extract_all_patterns()
        lrlr_pats = self._extract_lrlr_patterns()

        self._data.update_from_engines(tl_pats, cons_pats, lrlr_pats)

        # Log events to data manager
        for evt in all_events:
            etype = evt.get('type', '')
            if etype == 'tl_mitigated':
                self._data.on_tl_mitigated(evt)
            elif etype == 'cons_swept':
                self._data.on_cons_swept(evt)
            elif etype == 'cons_breakout':
                self._data.on_cons_breakout(evt)

        return self._build_output(all_events, new_high, new_low)

    # ─── ML: Persistent Incremental Detection ──────────────────────

    def _scan_ml_incremental(self):
        """
        Scan ALL LRLR swings against ACTIVE patterns ONLY.
        PERSISTENT: once ML detected, it stays. Only new swings scanned.
        Runs BEFORE check_candle so patterns are still active.
        """
        if self._candle_count < 10:
            return

        ml_tol_pct = 0.3 / 100
        big_w = self.config.ml_big_window_threshold

        # Active patterns only (before check_candle breaks them)
        cons_pats = self._cons_engine.get_active_patterns()
        tl_pats = self._tl_engine.get_active_patterns()
        lrlr_pats = self._extract_active_lrlr_patterns()

        # Gather LRLR swings (max window per idx)
        all_highs = {}
        all_lows = {}
        for w, swings in self._lrlr_engine.swing_highs.items():
            for sw in swings:
                if sw.idx not in all_highs or w > all_highs[sw.idx][1]:
                    all_highs[sw.idx] = (sw.price, w)
        for w, swings in self._lrlr_engine.swing_lows.items():
            for sw in swings:
                if sw.idx not in all_lows or w > all_lows[sw.idx][1]:
                    all_lows[sw.idx] = (sw.price, w)

        # Scan highs (skip already-detected ML swings)
        for idx, (price, window) in all_highs.items():
            if idx in self._data.ml_swings:
                continue
            tol = price * ml_tol_pct
            swept = []
            min_dist = 999999

            for co in cons_pats:
                if co['pattern_type'] != 'bsl' or co['status'] != 'active':
                    continue
                ckey = (co['pattern_type'], co['level'])
                if ckey in self._compromised_keys or ckey in self._ml_consumed_keys:
                    continue
                last_sw = max(co['swing_indices']) if co.get('swing_indices') else 0
                if last_sw >= idx:
                    continue
                if price > co['level'] + tol:
                    d = idx - last_sw
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'cons', 'pattern_id': co.get('pattern_id', -1),
                                  'pattern_name': co['pattern_name'], 'level': co['level'], 'distance': d})

            for tl in tl_pats:
                if tl['side'] != 'high' or tl['status'] != 'active':
                    continue
                if tl['group_id'] in self._ml_consumed_tl:
                    continue
                max_tp = max(tl['touch_prices']) if tl.get('touch_prices') else 0
                lt = max(tl['touch_indices']) if tl.get('touch_indices') else 0
                if price > max_tp + tol:
                    d = idx - lt if lt < idx else 0
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'tl', 'pattern_id': tl['group_id'],
                                  'pattern_name': f"TL_G{tl['group_id']}", 'level': max_tp, 'distance': d})

            for lr in lrlr_pats:
                if lr.get('side') != 'high' or lr.get('status') != 'active':
                    continue
                if lr['pattern_id'] in self._ml_consumed_lrlr:
                    continue
                if lr['major_idx'] >= idx:
                    continue
                if price > lr['major_price'] + tol:
                    d = idx - lr['major_idx']
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'lrlr', 'pattern_id': lr['pattern_id'],
                                  'pattern_name': lr['pattern_type'], 'level': lr['major_price'], 'distance': d})

            if swept:
                self._data.on_ml_detected(MLSwing(
                    swing_idx=idx, swing_price=round(float(price), 2), side='high',
                    window=window, swept_patterns=swept, n_swept=len(swept),
                    strength=min(3, max(1, len(swept)) + (1 if window >= big_w else 0)),
                    is_big_window=window >= big_w, status='active',
                    distance=min_dist if min_dist < 999999 else 0))
                # Mark consumed: these patterns can't be swept by another ML
                for s in swept:
                    if s['engine'] == 'cons':
                        self._ml_consumed_keys.add(('bsl' if 'top' in s['pattern_name'] or 'high' in s['pattern_name'] else 'ssl', s['level']))
                    elif s['engine'] == 'tl':
                        self._ml_consumed_tl.add(s['pattern_id'])
                    elif s['engine'] == 'lrlr':
                        self._ml_consumed_lrlr.add(s['pattern_id'])

        # Scan lows (mirror)
        for idx, (price, window) in all_lows.items():
            if idx in self._data.ml_swings:
                continue
            tol = price * ml_tol_pct
            swept = []
            min_dist = 999999

            for co in cons_pats:
                if co['pattern_type'] != 'ssl' or co['status'] not in ('active', 'broken'):
                    continue
                ckey = (co['pattern_type'], co['level'])
                if ckey in self._compromised_keys or ckey in self._ml_consumed_keys:
                    continue
                last_sw = max(co['swing_indices']) if co.get('swing_indices') else 0
                if last_sw >= idx:
                    continue
                if price < co['level'] - tol:
                    d = idx - last_sw
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'cons', 'pattern_id': co.get('pattern_id', -1),
                                  'pattern_name': co['pattern_name'], 'level': co['level'], 'distance': d})

            for tl in tl_pats:
                if tl['side'] != 'low' or tl['status'] != 'active':
                    continue
                if tl['group_id'] in self._ml_consumed_tl:
                    continue
                min_tp = min(tl['touch_prices']) if tl.get('touch_prices') else 999999
                lt = max(tl['touch_indices']) if tl.get('touch_indices') else 0
                if price < min_tp - tol:
                    d = idx - lt if lt < idx else 0
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'tl', 'pattern_id': tl['group_id'],
                                  'pattern_name': f"TL_G{tl['group_id']}", 'level': min_tp, 'distance': d})

            for lr in lrlr_pats:
                if lr.get('side') != 'low' or lr.get('status') != 'active':
                    continue
                if lr['pattern_id'] in self._ml_consumed_lrlr:
                    continue
                if lr['major_idx'] >= idx:
                    continue
                if price < lr['major_price'] - tol:
                    d = idx - lr['major_idx']
                    min_dist = min(min_dist, d)
                    swept.append({'engine': 'lrlr', 'pattern_id': lr['pattern_id'],
                                  'pattern_name': lr['pattern_type'], 'level': lr['major_price'], 'distance': d})

            if swept:
                self._data.on_ml_detected(MLSwing(
                    swing_idx=idx, swing_price=round(float(price), 2), side='low',
                    window=window, swept_patterns=swept, n_swept=len(swept),
                    strength=min(3, max(1, len(swept)) + (1 if window >= big_w else 0)),
                    is_big_window=window >= big_w, status='active',
                    distance=min_dist if min_dist < 999999 else 0))
                # Mark consumed: these patterns can't be swept by another ML
                for s in swept:
                    if s['engine'] == 'cons':
                        self._ml_consumed_keys.add(('bsl' if 'top' in s['pattern_name'] or 'high' in s['pattern_name'] else 'ssl', s['level']))
                    elif s['engine'] == 'tl':
                        self._ml_consumed_tl.add(s['pattern_id'])
                    elif s['engine'] == 'lrlr':
                        self._ml_consumed_lrlr.add(s['pattern_id'])

        # ── Buffer match: LRLR swing just confirmed → check broken buffer ──
        #    A pattern broke at candle X but the swing wasn't confirmed yet.
        #    Now the swing is confirmed. Match swing to buffered breaks.
        remaining_buffer = []
        for buf in self._broken_pattern_buffer:
            bc = buf['candle_idx']
            blevel = buf['level']
            bside = buf['side']
            bname = buf['pattern_name']
            bkey = ('ssl' if bside == 'low' else 'bsl', blevel)

            # Skip if already consumed or resolved to breakout
            if bkey in self._ml_consumed_keys or bkey in self._breakout_keys:
                continue

            # Find the LRLR swing at the break candle (or near it)
            swings_dict = all_lows if bside == 'low' else all_highs
            matched_idx = None
            matched_price = None
            matched_window = None

            # Look for a swing near the break candle (within lookback range)
            for check_idx in range(bc - 3, bc + 8):
                if check_idx in swings_dict and check_idx not in self._data.ml_swings:
                    matched_idx = check_idx
                    matched_price, matched_window = swings_dict[check_idx]
                    break

            if matched_idx is not None:
                tol = matched_price * ml_tol_pct
                # Verify the swing actually goes beyond the level
                if bside == 'low' and matched_price < blevel - tol:
                    d = abs(matched_idx - bc)
                    swept_list = [{'engine': 'cons', 'pattern_id': -1,
                                   'pattern_name': bname, 'level': blevel, 'distance': d}]
                    # Check other buffered breaks at same candle to merge
                    for buf2 in self._broken_pattern_buffer:
                        if buf2 is buf:
                            continue
                        if buf2['side'] == bside and abs(buf2['candle_idx'] - bc) <= 7:
                            b2key = ('ssl' if buf2['side']=='low' else 'bsl', buf2['level'])
                            if b2key not in self._ml_consumed_keys:
                                if bside == 'low' and matched_price < buf2['level'] - tol:
                                    swept_list.append({'engine': 'cons', 'pattern_id': -1,
                                                       'pattern_name': buf2['pattern_name'],
                                                       'level': buf2['level'],
                                                       'distance': abs(matched_idx - buf2['candle_idx'])})
                                    self._ml_consumed_keys.add(b2key)

                    self._data.on_ml_detected(MLSwing(
                        swing_idx=matched_idx, swing_price=round(float(matched_price), 2),
                        side=bside, window=matched_window, swept_patterns=swept_list,
                        n_swept=len(swept_list),
                        strength=min(3, max(1, len(swept_list)) + (1 if matched_window >= big_w else 0)),
                        is_big_window=matched_window >= big_w, status='active',
                        distance=d))
                    self._ml_consumed_keys.add(bkey)
                    continue  # consumed, don't add back to remaining
                elif bside == 'high' and matched_price > blevel + tol:
                    d = abs(matched_idx - bc)
                    swept_list = [{'engine': 'cons', 'pattern_id': -1,
                                   'pattern_name': bname, 'level': blevel, 'distance': d}]
                    for buf2 in self._broken_pattern_buffer:
                        if buf2 is buf:
                            continue
                        if buf2['side'] == bside and abs(buf2['candle_idx'] - bc) <= 7:
                            b2key = ('bsl' if buf2['side']=='high' else 'ssl', buf2['level'])
                            if b2key not in self._ml_consumed_keys:
                                if bside == 'high' and matched_price > buf2['level'] + tol:
                                    swept_list.append({'engine': 'cons', 'pattern_id': -1,
                                                       'pattern_name': buf2['pattern_name'],
                                                       'level': buf2['level'],
                                                       'distance': abs(matched_idx - buf2['candle_idx'])})
                                    self._ml_consumed_keys.add(b2key)

                    self._data.on_ml_detected(MLSwing(
                        swing_idx=matched_idx, swing_price=round(float(matched_price), 2),
                        side=bside, window=matched_window, swept_patterns=swept_list,
                        n_swept=len(swept_list),
                        strength=min(3, max(1, len(swept_list)) + (1 if matched_window >= big_w else 0)),
                        is_big_window=matched_window >= big_w, status='active',
                        distance=d))
                    self._ml_consumed_keys.add(bkey)
                    continue  # consumed

            # Keep in buffer (swing not yet confirmed or no match)
            remaining_buffer.append(buf)
        self._broken_pattern_buffer = remaining_buffer

    def _check_ml_sweep(self, candle_idx: int, candle_high: float, candle_low: float):
        """
        Check if active ML swings are swept by current candle.
        High ML swept = price goes above → mitigated/inactive
        Low ML swept  = price goes below → mitigated/inactive
        """
        for key, ml in self._data.ml_swings.items():
            if ml.status != 'active':
                continue
            if ml.side == 'high' and candle_high > ml.swing_price:
                ml.status = 'swept'
                ml.swept_at_candle = candle_idx
            elif ml.side == 'low' and candle_low < ml.swing_price:
                ml.status = 'swept'
                ml.swept_at_candle = candle_idx

    def _update_ml_windows(self):
        """Update ML windows from latest LRLR confirmations."""
        big_w = self.config.ml_big_window_threshold
        for key, ml in self._data.ml_swings.items():
            if ml.window >= 50:
                continue
            sw_idx = ml.swing_idx
            confirmed = (self._lrlr_engine._confirmed_high_idx if ml.side == 'high'
                         else self._lrlr_engine._confirmed_low_idx)
            max_window = ml.window
            for w in (50, 40, 30, 20, 15, 10, 5):
                if w <= max_window:
                    break
                if sw_idx in confirmed.get(w, set()):
                    max_window = w
                    break
            if max_window > ml.window:
                ml.window = max_window
                ml.is_big_window = max_window >= big_w
                ml.strength = min(3, ml.n_swept + (1 if ml.is_big_window else 0))

    def _apply_compromised_status(self):
        """
        Mark active cons patterns as compromised if intermediate swings
        exceed the level. Runs BEFORE ML scan so compromised patterns
        are filtered out.
        """
        cons_pats = self._cons_engine.get_active_patterns()
        tol_pct = self.config.cons_tolerance_pct / 100
        ohlc = self._ohlc_buf

        for co in cons_pats:
            if co['status'] != 'active' or len(co.get('swing_indices', [])) < 2:
                continue
            first_sw = min(co['swing_indices'])
            last_sw = max(co['swing_indices'])
            level = co['level']
            tol = level * tol_pct
            if last_sw >= len(ohlc) or first_sw >= len(ohlc):
                continue

            compromised = False
            if co['pattern_type'] == 'bsl':
                for j in range(first_sw, min(last_sw + 1, len(ohlc))):
                    if ohlc[j][1] > level + tol:
                        compromised = True
                        break
                if not compromised:
                    for j in range(first_sw, min(last_sw + 1, len(ohlc))):
                        if ohlc[j][3] > level:
                            compromised = True
                            break
            elif co['pattern_type'] == 'ssl':
                for j in range(first_sw, min(last_sw + 1, len(ohlc))):
                    if ohlc[j][2] < level - tol:
                        compromised = True
                        break
                if not compromised:
                    for j in range(first_sw, min(last_sw + 1, len(ohlc))):
                        if ohlc[j][3] < level:
                            compromised = True
                            break

            if compromised:
                self._compromised_keys.add((co['pattern_type'], co['level']))

    def _check_lrlr_sweep(self):
        """
        Check if active LRLR patterns' major swings sweep any cons levels.
        Same logic as v1's cross-engine sweep detection.
        """
        cons_pats = self._cons_engine.extract_all_patterns()
        tol_pct = self.config.cons_tolerance_pct / 100.0

        for pat in self._lrlr_engine.patterns:
            if pat.status not in ('active', 'converted'):
                continue

            mp = pat.major_price
            mi = pat.major_idx
            side = pat.side
            swept = []

            for co in cons_pats:
                last_swing = max(co['swing_indices']) if co['swing_indices'] else 0
                if last_swing >= mi:
                    continue  # cons must form BEFORE the LRLR major

                level = co['level']
                ec = co.get('event_candle', -1)

                # Skip already-dead patterns that died before LRLR formed
                if co['status'] in ('swept', 'breakout', 'broken') and ec >= 0 and ec < mi:
                    continue

                if side == 'high' and co['pattern_type'] == 'bsl' and mp > level:
                    swept.append({
                        'what': 'cons_level',
                        'target_name': co['pattern_name'],
                        'target_id': co.get('pattern_id', -1),
                        'level': level,
                    })
                elif side == 'low' and co['pattern_type'] == 'ssl' and mp < level:
                    swept.append({
                        'what': 'cons_level',
                        'target_name': co['pattern_name'],
                        'target_id': co.get('pattern_id', -1),
                        'level': level,
                    })

            # Deduplicate
            seen = set()
            unique = []
            for s in swept:
                k = (s['what'], s.get('target_id', s.get('level', '')))
                if k not in seen:
                    seen.add(k)
                    unique.append(s)

            # Store on pattern (will be read by _extract_lrlr_patterns)
            pat.is_sweeping = len(unique) > 0
            pat.swept_targets = unique

    # ─── Overlap Detection (Bible Rules) ──────────────────────────

    def _check_overlap(self):
        """
        Check overlap between active LRLR patterns and active TL/Cons.
        Rules from engine_logic_bible.md (rules 1-7).
        """
        tl_pats = self._tl_engine.extract_patterns()
        cons_pats = self._cons_engine.get_active_patterns()
        tol_pct = self.config.overlap_tol_pct / 100.0

        for pat in self._lrlr_engine.patterns:
            if pat.status != 'active':
                continue

            mi = pat.major_idx
            mni = pat.minor_idx
            mp = pat.major_price
            mnp = pat.minor_price

            # Step 1: TL overlaps (ACTIVE only)
            tl_overlaps = []
            for tl in tl_pats:
                if tl['status'] != 'active':
                    continue

                tl_touches = set(tl['touch_indices'])
                shared = tl_touches & {mi, mni}

                if shared:
                    # Rule 3: First-touch skip
                    first_touch = min(tl['touch_indices']) if tl['touch_indices'] else -1
                    if shared == {first_touch} and len(shared) == 1:
                        continue
                    tl_overlaps.append({
                        'tl_group_id': tl['group_id'],
                        'tl_side': tl['side'],
                        'overlap_type': 'shared_swing',
                    })
                else:
                    # Price proximity
                    for check_idx, check_price in [(mi, mp), (mni, mnp)]:
                        if check_idx < 0 or check_idx >= len(self._ohlc_buf):
                            continue
                        tl_price = tl['intercept'] + tl['slope'] * check_idx
                        if check_price > 0 and abs(check_price - tl_price) / check_price <= tol_pct:
                            tl_overlaps.append({
                                'tl_group_id': tl['group_id'],
                                'tl_side': tl['side'],
                                'overlap_type': 'price_proximity',
                            })

            # Step 2: Cons overlaps (ACTIVE only)
            cons_overlaps = []
            has_tl_overlap = len(tl_overlaps) > 0

            for co in cons_pats:
                if co['status'] not in ('active', 'compromised'):
                    continue

                level = co['level']
                avg = co.get('avg_price', level)
                tol = (avg if avg > 0 else level) * tol_pct

                is_double = co['pattern_name'] in ('double_top', 'double_bottom')
                price_match = abs(mp - level) <= tol or abs(mnp - level) <= tol
                shared_idx = set(co['swing_indices']) & {mi, mni}

                if not price_match and not shared_idx:
                    continue

                # Rule 4: Skip double without TL overlap
                if is_double and not has_tl_overlap:
                    continue

                cons_overlaps.append({
                    'cons_name': co['pattern_name'],
                    'cons_level': level,
                    'overlap_type': 'shared_swing' if shared_idx else 'price',
                })

            # Store overlap info on pattern
            pat.overlap_tl = tl_overlaps
            pat.overlap_cons = cons_overlaps

            # Rule 7: HRLR invalidation
            if (tl_overlaps or cons_overlaps) and pat.pattern_type == 'hrlr':
                pat.status = 'invalid'
                pat.invalid_reason = 'overlap'

    # ─── LRLR Pattern Extraction ──────────────────────────────────

    def _extract_lrlr_patterns(self) -> List[Dict]:
        """Extract LRLR patterns as dicts for DataManager."""
        patterns = []
        for pat in self._lrlr_engine.get_deduplicated_patterns():
            d = {
                'pattern_id': pat.pattern_id,
                'pattern_type': pat.pattern_type,
                'side': pat.side,
                'status': pat.status,
                'ratio': list(pat.ratio),
                'points': pat.points,
                'major_idx': pat.major_idx,
                'major_price': round(pat.major_price, 2),
                'minor_idx': pat.minor_idx,
                'minor_price': round(pat.minor_price, 2),
                'overlap_with_cons': getattr(pat, 'overlap_cons', []),
                'overlap_with_tl': getattr(pat, 'overlap_tl', []),
                'is_sweeping': getattr(pat, 'is_sweeping', False),
                'swept_targets': getattr(pat, 'swept_targets', []),
            }

            # SRLR 3rd swing
            if hasattr(pat, 'third_idx') and pat.third_idx is not None and pat.third_idx >= 0:
                d['third_idx'] = pat.third_idx
                d['third_price'] = round(pat.third_price, 2) if hasattr(pat, 'third_price') else 0
            else:
                d['third_idx'] = -1
                d['third_price'] = 0

            if hasattr(pat, 'invalid_reason'):
                d['invalid_reason'] = pat.invalid_reason

            patterns.append(d)
        return patterns

    def _extract_active_lrlr_patterns(self) -> List[Dict]:
        """Extract ONLY active LRLR patterns as dicts for fast ML scanning."""
        patterns = []
        for pat in self._lrlr_engine.patterns:
            if pat.status != 'active':
                continue
            patterns.append({
                'pattern_id': pat.pattern_id,
                'pattern_type': pat.pattern_type,
                'side': pat.side,
                'status': pat.status,
                'ratio': list(pat.ratio),
                'points': pat.points,
                'major_idx': pat.major_idx,
                'major_price': round(pat.major_price, 2),
                'minor_idx': pat.minor_idx,
                'minor_price': round(pat.minor_price, 2),
            })
        return patterns

    # ─── Output Builder ───────────────────────────────────────────

    def _build_output(self, events: List[Dict],
                      new_high: Optional[SwingPoint],
                      new_low: Optional[SwingPoint]) -> dict:
        """Build the output dict returned by process_candle()."""
        # Get current engine patterns (not DataManager history)
        tl_current = self._tl_engine.extract_patterns()
        cons_current = self._cons_engine.extract_all_patterns()
        lrlr_current = self._extract_lrlr_patterns()

        counts = self._data.get_counts()
        all_pats = self._data.get_all()

        # ML is already handled by _scan_ml_incremental (persistent)
        # Just read current counts (includes ML)
        counts = self._data.get_counts()

        # ── Compromised: apply status from _compromised_keys ──
        for co in all_pats['consolidation']:
            ckey = (co['pattern_type'], co['level'])
            if ckey in self._compromised_keys and co['status'] == 'active':
                co['status'] = 'compromised'

        return {
            'candle_idx': self._candle_count - 1,
            'candle_count': self._candle_count,
            'new_high': new_high.to_dict() if new_high else None,
            'new_low': new_low.to_dict() if new_low else None,
            'events': events,
            'patterns': {
                'trendlines': all_pats['trendlines'],
                'consolidation': all_pats['consolidation'],
                'lrlr': all_pats['lrlr'],
                'manipulation_legs': sorted(
                    [ml.to_dict() for ml in self._data.ml_swings.values()],
                    key=lambda x: x['swing_idx']
                ),
            },
            'counts': counts,
        }

    # ─── Batch Mode (backward compatible) ─────────────────────────

    def process_batch(self, ohlc: np.ndarray, timestamps: np.ndarray = None) -> dict:
        """
        Process a batch of candles by calling process_candle() in a loop.
        Same result as old engine.process(), but internally incremental.
        """
        n = len(ohlc)
        ts = timestamps if timestamps is not None else np.zeros(n, dtype=np.int64)

        result = None
        for i in range(n):
            result = self.process_candle(
                float(ohlc[i, 0]), float(ohlc[i, 1]),
                float(ohlc[i, 2]), float(ohlc[i, 3]),
                int(ts[i])
            )

        # End-of-batch: resolve remaining pending cons patterns using last close
        if n > 0:
            last_close = float(ohlc[-1, 3])
            final_events = self._cons_engine.finalize(last_close)

            # ML is handled persistently by _scan_ml_incremental in process_candle

            # Rebuild output with finalized state
            if final_events:
                cons_pats = self._cons_engine.extract_all_patterns()
                lrlr_pats = self._extract_lrlr_patterns()
                tl_pats = self._tl_engine.extract_patterns()
                self._data.update_from_engines(tl_pats, cons_pats, lrlr_pats)
                for evt in final_events:
                    etype = evt.get('type', '')
                    if etype == 'cons_swept':
                        self._data.on_cons_swept(evt)
                    elif etype == 'cons_breakout':
                        self._data.on_cons_breakout(evt)
                result = self._build_output(final_events, None, None)

        return result

    # ─── Checkpoint / Resume ──────────────────────────────────────

    def to_checkpoint(self) -> dict:
        """Serialize full engine state. Resume = instant, no replay."""
        return {
            'config': {
                'swing_lookback': self.config.swing_lookback,
                'tl_tolerance_pct': self.config.tl_tolerance_pct,
                'tl_min_touches': self.config.tl_min_touches,
                'cons_tolerance_pct': self.config.cons_tolerance_pct,
                'ml_big_window_threshold': self.config.ml_big_window_threshold,
                'overlap_tol_pct': self.config.overlap_tol_pct,
            },
            'candle_count': self._candle_count,
            'swing_detector': self._swing_det.to_checkpoint(),
            'tl_engine': self._tl_engine.to_checkpoint(),
            'cons_engine': self._cons_engine.to_checkpoint(),
            'lrlr_engine': self._lrlr_engine.to_checkpoint(),
            'data_manager': self._data.to_checkpoint(),
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'LiquidityEngineV2':
        """Restore from checkpoint — NO replay needed."""
        cfg_data = cp.get('config', {})
        config = EngineConfig(
            swing_lookback=cfg_data.get('swing_lookback', 5),
            tl_tolerance_pct=cfg_data.get('tl_tolerance_pct', 1.0),
            tl_min_touches=cfg_data.get('tl_min_touches', 3),
            cons_tolerance_pct=cfg_data.get('cons_tolerance_pct', 0.5),
            ml_big_window_threshold=cfg_data.get('ml_big_window_threshold', 20),
            overlap_tol_pct=cfg_data.get('overlap_tol_pct', 2.0),
        )
        obj = cls(config=config)

        obj._candle_count = cp['candle_count']
        obj._swing_det = SwingDetector.from_checkpoint(cp['swing_detector'])
        obj._tl_engine = IncrementalTLEngine.from_checkpoint(cp['tl_engine'])
        obj._cons_engine = IncrementalConsEngine.from_checkpoint(cp['cons_engine'])

        # LRLR restore
        if 'lrlr_engine' in cp:
            obj._lrlr_engine = LRLREngine.from_checkpoint(cp['lrlr_engine'])

        # DataManager restore
        obj._data = DataManager.from_checkpoint(cp['data_manager'])

        return obj

    def save_checkpoint(self, path: str):
        """Save checkpoint to file."""
        cp = self.to_checkpoint()
        with open(path, 'w') as f:
            json.dump(cp, f)

    @classmethod
    def load_checkpoint(cls, path: str) -> 'LiquidityEngineV2':
        """Load checkpoint from file."""
        with open(path) as f:
            cp = json.load(f)
        return cls.from_checkpoint(cp)
