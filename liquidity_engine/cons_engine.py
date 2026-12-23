"""
Incremental Consolidation (BSL/SSL) Engine
===========================================
Wraps ConsolidationEngine internals for candle-by-candle operation.

Key changes from batch mode:
- Swing detection removed (handled by SwingDetector)
- Penetration check is per-candle (not batch ohlc slice scan)
- Pending confirmation resolved at swing arrival (same logic)
- _build_final_state() not needed (state is always live)

Receives confirmed swings from SwingDetector.
Runs penetration check on every candle.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from .consolidation_detector import (
    SwingLow as ConsSwingLow, PatternEvent,
    cluster_by_price, _pattern_name
)
from .trendline_detector import SwingHigh as TLSwingHigh

from .swing_detector import SwingPoint


class IncrementalConsEngine:
    """
    Incremental consolidation BSL/SSL detection engine.

    Per-swing: process_swing() → pending check → add to active → re-cluster → (no penetration scan)
    Per-candle: check_candle() → check active BSL/SSL levels against candle high/low

    State:
        - _active_highs / _active_lows: active unmitigated swings
        - all_events: all PatternEvent (active + dead)
        - _pending_bsl / _pending_ssl: pending confirmation queue
        - _active_bsl_clusters / _active_ssl_clusters: current active clusters (rebuilt on swing)
    """

    def __init__(self, tolerance_pct: float = 0.5, cluster_fn=None):
        self.tolerance_pct = tolerance_pct
        self._cluster_fn = cluster_fn if cluster_fn is not None else cluster_by_price

        # Active swings (not part of dead patterns)
        self._active_highs: List = []  # SwingHigh-like objects
        self._active_lows: List = []   # SwingLow-like objects

        # All pattern events (active + dead)
        self.all_events: List[PatternEvent] = []
        self._next_pattern_id = 1

        # Pending confirmation queues
        self._pending_bsl: List[dict] = []
        self._pending_ssl: List[dict] = []

        # Current active clusters (rebuilt every time a swing arrives)
        self._active_bsl_clusters: List[dict] = []
        self._active_ssl_clusters: List[dict] = []

        # Track previous swing index for each side
        self._prev_high_idx = 0
        self._prev_low_idx = 0

    # ─── Per-Swing Processing ─────────────────────────────────────

    def process_swing(self, swing_point: SwingPoint,
                      current_candle_idx: int = -1) -> List[Dict]:
        """
        Feed one confirmed swing. Returns list of events (swept/extend/breakout).

        current_candle_idx: the engine's real-time candle index when this swing
        was confirmed (not the swing's historical index). Used to guard against
        resolving pending patterns with the same swing that caused the break.
        """
        side = swing_point.side
        events = []

        # Convert SwingPoint to engine-compatible objects
        if side == 'high':
            swing = _SwingObj(swing_point.idx, swing_point.price, swing_point.timestamp)

            # Step A: Check pending BSL confirmations
            resolved_events = self._check_pending_bsl(swing, current_candle_idx)
            events.extend(resolved_events)

            # Step B: Add to active + deep-sweep exclusion
            self._active_highs.append(swing)
            removed_high_ids = self._exclude_deep_swept_highs(swing)

            # Step C: Re-cluster
            if len(self._active_highs) >= 2:
                self._active_bsl_clusters = self._cluster_fn(
                    self._active_highs, self.tolerance_pct, "high", min_cluster_size=2
                )
            else:
                self._active_bsl_clusters = []

            # Step C2: Clean up pending BSL breaks whose cluster swings
            # were deep-swept
            DEEP_MULT = 5.0
            deep_tol = swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
            deep_swept_ids = set(removed_high_ids)
            for p in self._pending_bsl:
                for sid in p.get('swing_indices', set()):
                    event_ref = p.get('event_ref')
                    if event_ref:
                        for si, sp in zip(event_ref.swing_indices, event_ref.swing_prices):
                            if si == sid and swing.price > sp and (swing.price - sp) > deep_tol:
                                deep_swept_ids.add(sid)
            if deep_swept_ids:
                self._cleanup_stale_pending_bsl(deep_swept_ids)

            self._prev_high_idx = swing_point.idx
        else:
            swing = _SwingObj(swing_point.idx, swing_point.price, swing_point.timestamp)

            # Step A: Check pending SSL confirmations
            resolved_events = self._check_pending_ssl(swing, current_candle_idx)
            events.extend(resolved_events)

            # Step B: Add to active + deep-sweep exclusion
            self._active_lows.append(swing)
            removed_low_ids = self._exclude_deep_swept_lows(swing)

            # Step C: Re-cluster
            if len(self._active_lows) >= 2:
                self._active_ssl_clusters = self._cluster_fn(
                    self._active_lows, self.tolerance_pct, "low", min_cluster_size=2
                )
            else:
                self._active_ssl_clusters = []

            # Step C2: Clean up pending SSL breaks whose cluster swings
            # were deep-swept (either removed from active now, or already
            # removed by check_candle but would have been deep-swept)
            DEEP_MULT = 5.0
            deep_tol = swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
            deep_swept_ids = set(removed_low_ids)  # swings removed from active
            # Also check pending cluster swings that check_candle already removed
            for p in self._pending_ssl:
                for sid in p.get('swing_indices', set()):
                    # Get the price from the event_ref's swing_prices
                    event_ref = p.get('event_ref')
                    if event_ref:
                        for si, sp in zip(event_ref.swing_indices, event_ref.swing_prices):
                            if si == sid and swing.price < sp and (sp - swing.price) > deep_tol:
                                deep_swept_ids.add(sid)
            if deep_swept_ids:
                self._cleanup_stale_pending_ssl(deep_swept_ids)

            self._prev_low_idx = swing_point.idx

        return events

    # ─── Per-Candle Penetration Check ─────────────────────────────

    def check_candle(self, candle_idx: int, candle_high: float, candle_low: float,
                     candle_close: float = 0.0) -> List[Dict]:
        """
        Check if this candle's high/low breaks any active BSL/SSL level.
        Also tries to resolve pending patterns using close price
        (matching V1's _resolve_remaining_pending logic).

        Returns list of events:
        [{'type': 'cons_broken', 'pattern_type': 'bsl'/'ssl', 'level': float, ...}]
        """
        events = []

        # Check BSL clusters (highs — buy-side liquidity)
        for cl in list(self._active_bsl_clusters):
            level = cl['max_price']
            tol = level * (self.tolerance_pct / 100.0)
            last_swing = cl['candle_range'][1]
            swing_idx_set = frozenset(s.candle_idx for s in cl['swings'])

            if self._is_already_pending_bsl(swing_idx_set):
                continue

            # Only check candles AFTER the last swing in the cluster
            if candle_idx <= last_swing:
                continue

            if candle_high > level + tol:
                # BROKEN — move to pending, wait for next swing HIGH to confirm
                event = self._create_event(cl, 'bsl', 'broken', candle_idx)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, 'high')
                self._pending_bsl.append({
                    'cluster_info': cl,
                    'level': level,
                    'tol': tol,
                    'penetration_candle': candle_idx,
                    'swing_indices': swing_idx_set,
                    'event_ref': event,
                    'first_swing_skipped': False,  # V1 compat: first swing discovers, second resolves
                })
                events.append({
                    'type': 'cons_broken',
                    'engine': 'cons',
                    'pattern_type': 'bsl',
                    'pattern_name': event.pattern_name,
                    'pattern_id': event.pattern_id,
                    'level': level,
                    'candle_idx': candle_idx,
                    'swing_indices': list(swing_idx_set),
                })
                # Re-cluster after removal
                if len(self._active_highs) >= 2:
                    self._active_bsl_clusters = self._cluster_fn(
                        self._active_highs, self.tolerance_pct, "high", min_cluster_size=2
                    )
                else:
                    self._active_bsl_clusters = []

        # Check SSL clusters (lows — sell-side liquidity)
        for cl in list(self._active_ssl_clusters):
            level = cl['min_price']
            tol = level * (self.tolerance_pct / 100.0)
            last_swing = cl['candle_range'][1]
            swing_idx_set = frozenset(s.candle_idx for s in cl['swings'])

            if self._is_already_pending_ssl(swing_idx_set):
                continue

            if candle_idx <= last_swing:
                continue

            if candle_low < level - tol:
                event = self._create_event(cl, 'ssl', 'broken', candle_idx)
                self.all_events.append(event)
                self._remove_swings_from_active(swing_idx_set, 'low')
                self._pending_ssl.append({
                    'cluster_info': cl,
                    'level': level,
                    'tol': tol,
                    'penetration_candle': candle_idx,
                    'swing_indices': swing_idx_set,
                    'event_ref': event,
                    'first_swing_skipped': False,
                })
                events.append({
                    'type': 'cons_broken',
                    'engine': 'cons',
                    'pattern_type': 'ssl',
                    'pattern_name': event.pattern_name,
                    'pattern_id': event.pattern_id,
                    'level': level,
                    'candle_idx': candle_idx,
                    'swing_indices': list(swing_idx_set),
                })
                if len(self._active_lows) >= 2:
                    self._active_ssl_clusters = self._cluster_fn(
                        self._active_lows, self.tolerance_pct, "low", min_cluster_size=2
                    )
                else:
                    self._active_ssl_clusters = []

        # Resolve pending breaks using this candle's close
        # min_wait=10: V1 waits ~10 candles (2 swing cycles) before resolving
        if candle_close != 0.0 and (self._pending_bsl or self._pending_ssl):
            resolve_events = self._resolve_pending_by_close(
                candle_idx=candle_idx, close=candle_close, min_wait=10
            )
            events.extend(resolve_events)

        return events

    def finalize(self, last_close: float) -> List[Dict]:
        """
        End-of-batch fallback: resolve remaining pending patterns using last close.
        Matches V1's _resolve_remaining_pending(). Only call at end of batch processing.
        """
        return self._resolve_pending_by_close(
            candle_idx=999999, close=last_close, min_wait=0
        )

    def _resolve_pending_by_close(self, candle_idx: int, close: float,
                                  min_wait: int) -> List[Dict]:
        """Resolve pending BSL/SSL using close price if waited long enough."""
        events = []

        # BSL pending: broken above → check if close came back below (swept)
        resolved_bsl = []
        for i, p in enumerate(self._pending_bsl):
            wait = candle_idx - p['penetration_candle']
            if wait < min_wait:
                continue
            level = p['level']
            event_ref = p.get('event_ref')
            if close < level:
                # Price came back below → SWEPT
                if event_ref:
                    event_ref.status = 'swept'
                events.append({
                    'type': 'cons_swept', 'engine': 'cons',
                    'pattern_type': 'bsl',
                    'pattern_name': event_ref.pattern_name if event_ref else 'unknown',
                    'pattern_id': event_ref.pattern_id if event_ref else -1,
                    'level': level,
                    'candle_idx': p['penetration_candle'],
                    'sweep_confirmed_at': candle_idx,
                })
                resolved_bsl.append(i)
            elif close > level:
                # Price stayed above → BREAKOUT
                if event_ref:
                    event_ref.status = 'breakout'
                events.append({
                    'type': 'cons_breakout', 'engine': 'cons',
                    'pattern_type': 'bsl', 'level': level,
                    'candle_idx': p['penetration_candle'],
                })
                resolved_bsl.append(i)
        for i in sorted(resolved_bsl, reverse=True):
            self._pending_bsl.pop(i)

        # SSL pending: broken below → check if close came back above (swept)
        resolved_ssl = []
        for i, p in enumerate(self._pending_ssl):
            wait = candle_idx - p['penetration_candle']
            if wait < min_wait:
                continue
            level = p['level']
            event_ref = p.get('event_ref')
            if close > level:
                # Price came back above → SWEPT
                if event_ref:
                    event_ref.status = 'swept'
                events.append({
                    'type': 'cons_swept', 'engine': 'cons',
                    'pattern_type': 'ssl',
                    'pattern_name': event_ref.pattern_name if event_ref else 'unknown',
                    'pattern_id': event_ref.pattern_id if event_ref else -1,
                    'level': level,
                    'candle_idx': p['penetration_candle'],
                    'sweep_confirmed_at': candle_idx,
                })
                resolved_ssl.append(i)
            elif close < level:
                # Price stayed below → BREAKOUT
                if event_ref:
                    event_ref.status = 'breakout'
                events.append({
                    'type': 'cons_breakout', 'engine': 'cons',
                    'pattern_type': 'ssl', 'level': level,
                    'candle_idx': p['penetration_candle'],
                })
                resolved_ssl.append(i)
        for i in sorted(resolved_ssl, reverse=True):
            self._pending_ssl.pop(i)

        return events

    # ─── Stale Pending Cleanup ────────────────────────────────────

    def _cleanup_stale_pending_bsl(self, removed_ids: set):
        """Remove pending BSL breaks whose cluster swings were removed by deep sweep.
        If ANY swing in the pending's cluster was deep-swept, the cluster is dissolved
        and the pending break is invalid."""
        if not self._pending_bsl or not removed_ids:
            return
        stale = []
        for i, p in enumerate(self._pending_bsl):
            cluster_swing_ids = set(p.get('swing_indices', set()))
            if cluster_swing_ids & removed_ids:
                # At least one swing was deep-swept — invalidate this pending
                event_ref = p.get('event_ref')
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                stale.append(i)
        for i in sorted(stale, reverse=True):
            self._pending_bsl.pop(i)

    def _cleanup_stale_pending_ssl(self, removed_ids: set):
        """Remove pending SSL breaks whose cluster swings were removed by deep sweep."""
        if not self._pending_ssl or not removed_ids:
            return
        stale = []
        for i, p in enumerate(self._pending_ssl):
            cluster_swing_ids = set(p.get('swing_indices', set()))
            if cluster_swing_ids & removed_ids:
                event_ref = p.get('event_ref')
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                stale.append(i)
        for i in sorted(stale, reverse=True):
            self._pending_ssl.pop(i)

    # ─── Pending Confirmation ─────────────────────────────────────

    def _check_pending_bsl(self, swing_high,
                           current_candle_idx: int = -1) -> List[Dict]:
        """Next swing HIGH arrived → resolve pending BSL.
        current_candle_idx: engine's real-time candle index when swing was confirmed.
        """
        events = []
        resolved = []

        for i, pending in enumerate(self._pending_bsl):
            level = pending['level']
            tol = pending['tol']
            event_ref = pending.get('event_ref')

            # V1 compatibility: In V1 batch mode, the FIRST swing after a break
            # is the one whose _process_swing discovers the break (step D).
            # It doesn't resolve the pending — only the SECOND swing does (step A).
            # In V2, check_candle discovers breaks, so we must skip the first
            # same-side swing that arrives after the break.
            if not pending.get('first_swing_skipped', False):
                pending['first_swing_skipped'] = True
                continue

            if abs(swing_high.price - level) <= tol:
                # EXTEND — revert broken, re-add swings
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                    for s in pending['cluster_info']['swings']:
                        if s not in self._active_highs:
                            self._active_highs.append(s)
                events.append({
                    'type': 'cons_extend', 'engine': 'cons',
                    'pattern_type': 'bsl', 'level': level,
                    'candle_idx': swing_high.candle_idx,
                })
                resolved.append(i)

            elif swing_high.price < level:
                # SWEPT — price came back below
                if event_ref:
                    event_ref.status = 'swept'
                events.append({
                    'type': 'cons_swept', 'engine': 'cons',
                    'pattern_type': 'bsl',
                    'pattern_name': event_ref.pattern_name if event_ref else 'unknown',
                    'pattern_id': event_ref.pattern_id if event_ref else -1,
                    'level': level,
                    'candle_idx': pending['penetration_candle'],
                    'sweep_confirmed_at': swing_high.candle_idx,
                })
                resolved.append(i)

            else:
                # BREAKOUT — price stayed above
                if event_ref:
                    event_ref.status = 'breakout'
                events.append({
                    'type': 'cons_breakout', 'engine': 'cons',
                    'pattern_type': 'bsl', 'level': level,
                    'candle_idx': pending['penetration_candle'],
                })
                resolved.append(i)

        for i in sorted(resolved, reverse=True):
            self._pending_bsl.pop(i)

        return events

    def _check_pending_ssl(self, swing_low,
                           current_candle_idx: int = -1) -> List[Dict]:
        """Next swing LOW arrived → resolve pending SSL.
        current_candle_idx: engine's real-time candle index when swing was confirmed.
        """
        events = []
        resolved = []

        for i, pending in enumerate(self._pending_ssl):
            level = pending['level']
            tol = pending['tol']
            event_ref = pending.get('event_ref')

            # V1 compatibility: skip the first same-side swing (see BSL comment)
            if not pending.get('first_swing_skipped', False):
                pending['first_swing_skipped'] = True
                continue

            if abs(swing_low.price - level) <= tol:
                # EXTEND
                if event_ref and event_ref in self.all_events:
                    self.all_events.remove(event_ref)
                    for s in pending['cluster_info']['swings']:
                        if s not in self._active_lows:
                            self._active_lows.append(s)
                events.append({
                    'type': 'cons_extend', 'engine': 'cons',
                    'pattern_type': 'ssl', 'level': level,
                    'candle_idx': swing_low.candle_idx,
                })
                resolved.append(i)

            elif swing_low.price > level:
                # SWEPT
                if event_ref:
                    event_ref.status = 'swept'
                events.append({
                    'type': 'cons_swept', 'engine': 'cons',
                    'pattern_type': 'ssl',
                    'pattern_name': event_ref.pattern_name if event_ref else 'unknown',
                    'pattern_id': event_ref.pattern_id if event_ref else -1,
                    'level': level,
                    'candle_idx': pending['penetration_candle'],
                    'sweep_confirmed_at': swing_low.candle_idx,
                })
                resolved.append(i)

            else:
                # BREAKOUT
                if event_ref:
                    event_ref.status = 'breakout'
                events.append({
                    'type': 'cons_breakout', 'engine': 'cons',
                    'pattern_type': 'ssl', 'level': level,
                    'candle_idx': pending['penetration_candle'],
                })
                resolved.append(i)

        for i in sorted(resolved, reverse=True):
            self._pending_ssl.pop(i)

        return events

    # ─── Deep-Sweep Exclusion ─────────────────────────────────────

    def _exclude_deep_swept_highs(self, new_swing):
        DEEP_MULT = 5.0
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
        kept = []
        removed_ids = set()
        for s in self._active_highs:
            if s is new_swing or s.candle_idx >= new_swing.candle_idx \
               or not (new_swing.price > s.price and (new_swing.price - s.price) > deep_tol):
                kept.append(s)
            else:
                removed_ids.add(s.candle_idx)
        self._active_highs = kept
        return removed_ids

    def _exclude_deep_swept_lows(self, new_swing):
        DEEP_MULT = 5.0
        deep_tol = new_swing.price * (self.tolerance_pct / 100.0) * DEEP_MULT
        kept = []
        removed_ids = set()
        for s in self._active_lows:
            if s is new_swing or s.candle_idx >= new_swing.candle_idx \
               or not (new_swing.price < s.price and (s.price - new_swing.price) > deep_tol):
                kept.append(s)
            else:
                removed_ids.add(s.candle_idx)
        self._active_lows = kept
        return removed_ids

    # ─── Helpers ──────────────────────────────────────────────────

    def _create_event(self, cluster_info, pattern_type, status, event_candle):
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
            swing_timestamps=[getattr(s, 'timestamp', 0) for s in cluster_info['swings']],
            candle_span=cluster_info['candle_span'],
            tightness=cluster_info['tightness'],
            score=cluster_info['score'],
            status=status,
            event_candle_idx=event_candle,
            formation_candle=(cluster_info['swings'][1].candle_idx
                              if n >= 2 else cluster_info['swings'][0].candle_idx),
        )

    def _remove_swings_from_active(self, swing_indices, side):
        if side == 'high':
            self._active_highs = [
                s for s in self._active_highs if s.candle_idx not in swing_indices
            ]
        else:
            self._active_lows = [
                s for s in self._active_lows if s.candle_idx not in swing_indices
            ]

    def _is_already_pending_bsl(self, swing_idx_set):
        return any(p['swing_indices'].issubset(swing_idx_set) for p in self._pending_bsl)

    def _is_already_pending_ssl(self, swing_idx_set):
        return any(p['swing_indices'].issubset(swing_idx_set) for p in self._pending_ssl)

    # ─── Pattern Extraction ───────────────────────────────────────

    def get_active_patterns(self) -> List[Dict]:
        """
        Return currently active BSL/SSL patterns from active clusters.
        These are NOT in all_events (they're live, not yet broken/swept).
        """
        patterns = []
        for cl in self._active_bsl_clusters:
            n = cl['n_swings']
            patterns.append({
                'pattern_id': -1,  # active clusters don't have IDs yet
                'pattern_type': 'bsl',
                'pattern_name': _pattern_name('high', n),
                'level': cl['max_price'],
                'avg_price': cl['avg_price'],
                'min_price': cl['min_price'],
                'max_price': cl['max_price'],
                'n_swings': n,
                'swing_indices': [s.candle_idx for s in cl['swings']],
                'swing_prices': [s.price for s in cl['swings']],
                'candle_span': cl['candle_span'],
                'tightness': cl['tightness'],
                'status': 'active',
                'event_candle': -1,
            })

        for cl in self._active_ssl_clusters:
            n = cl['n_swings']
            patterns.append({
                'pattern_id': -1,
                'pattern_type': 'ssl',
                'pattern_name': _pattern_name('low', n),
                'level': cl['min_price'],
                'avg_price': cl['avg_price'],
                'min_price': cl['min_price'],
                'max_price': cl['max_price'],
                'n_swings': n,
                'swing_indices': [s.candle_idx for s in cl['swings']],
                'swing_prices': [s.price for s in cl['swings']],
                'candle_span': cl['candle_span'],
                'tightness': cl['tightness'],
                'status': 'active',
                'event_candle': -1,
            })

        return patterns

    def get_all_events(self) -> List[PatternEvent]:
        """Return all events (active + dead) for history."""
        return list(self.all_events)

    def extract_all_patterns(self) -> List[Dict]:
        """Extract all patterns (active from clusters + historical from events)."""
        active = self.get_active_patterns()

        # Add compromised check: if an active pattern had any candle close above/below
        # between its swings, mark compromised
        # (This is a simplified version — full check happens in DataManager)

        historical = []
        for ev in self.all_events:
            historical.append({
                'pattern_id': ev.pattern_id,
                'pattern_type': ev.pattern_type,
                'pattern_name': ev.pattern_name,
                'level': ev.level,
                'avg_price': ev.avg_price,
                'min_price': ev.min_price,
                'max_price': ev.max_price,
                'n_swings': ev.n_swings,
                'swing_indices': ev.swing_indices,
                'swing_prices': ev.swing_prices,
                'candle_span': ev.candle_span,
                'tightness': ev.tightness,
                'status': ev.status,
                'event_candle': ev.event_candle_idx,
            })

        return active + historical

    # ─── State Serialization ──────────────────────────────────────

    def to_checkpoint(self) -> dict:
        return {
            'tolerance_pct': self.tolerance_pct,
            'next_pattern_id': self._next_pattern_id,
            'active_highs': [{'candle_idx': s.candle_idx, 'price': s.price,
                              'timestamp': getattr(s, 'timestamp', 0)} for s in self._active_highs],
            'active_lows': [{'candle_idx': s.candle_idx, 'price': s.price,
                             'timestamp': getattr(s, 'timestamp', 0)} for s in self._active_lows],
            'all_events': [e.to_dict() for e in self.all_events],
            'pending_bsl': [{
                'level': p['level'], 'tol': p['tol'],
                'penetration_candle': p['penetration_candle'],
                'swing_indices': list(p['swing_indices']),
                'event_pattern_id': p['event_ref'].pattern_id if p.get('event_ref') else -1,
            } for p in self._pending_bsl],
            'pending_ssl': [{
                'level': p['level'], 'tol': p['tol'],
                'penetration_candle': p['penetration_candle'],
                'swing_indices': list(p['swing_indices']),
                'event_pattern_id': p['event_ref'].pattern_id if p.get('event_ref') else -1,
            } for p in self._pending_ssl],
            'prev_high_idx': self._prev_high_idx,
            'prev_low_idx': self._prev_low_idx,
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'IncrementalConsEngine':
        obj = cls(tolerance_pct=cp['tolerance_pct'])
        obj._next_pattern_id = cp['next_pattern_id']
        obj._prev_high_idx = cp.get('prev_high_idx', 0)
        obj._prev_low_idx = cp.get('prev_low_idx', 0)

        # Restore active swings
        obj._active_highs = [
            _SwingObj(s['candle_idx'], s['price'], s.get('timestamp', 0))
            for s in cp['active_highs']
        ]
        obj._active_lows = [
            _SwingObj(s['candle_idx'], s['price'], s.get('timestamp', 0))
            for s in cp['active_lows']
        ]

        # Restore events
        for ed in cp['all_events']:
            ev = PatternEvent(
                pattern_id=ed['pattern_id'],
                pattern_type=ed['pattern_type'],
                pattern_name=ed['pattern_name'],
                level=ed['level'], avg_price=ed['avg_price'],
                min_price=ed['min_price'], max_price=ed['max_price'],
                n_swings=ed['n_swings'],
                swing_indices=ed['swing_indices'],
                swing_prices=ed['swing_prices'],
                swing_timestamps=ed.get('swing_timestamps', []),
                candle_span=ed['candle_span'],
                tightness=ed['tightness'],
                score=ed.get('score', 0),
                status=ed['status'],
                event_candle_idx=ed.get('event_candle_idx', -1),
                formation_candle=ed.get('formation_candle', 0),
            )
            obj.all_events.append(ev)

        # Restore pending queues (link event_ref back)
        event_map = {e.pattern_id: e for e in obj.all_events}
        for pd in cp.get('pending_bsl', []):
            obj._pending_bsl.append({
                'cluster_info': {'swings': [s for s in obj._active_highs
                                            if s.candle_idx in pd['swing_indices']],
                                 'max_price': pd['level'], 'n_swings': len(pd['swing_indices']),
                                 'type': 'high', 'avg_price': pd['level'], 'min_price': pd['level'],
                                 'candle_span': 0, 'tightness': 0, 'score': 0,
                                 'candle_range': (min(pd['swing_indices']), max(pd['swing_indices']))},
                'level': pd['level'], 'tol': pd['tol'],
                'penetration_candle': pd['penetration_candle'],
                'swing_indices': frozenset(pd['swing_indices']),
                'event_ref': event_map.get(pd.get('event_pattern_id', -1)),
            })
        for pd in cp.get('pending_ssl', []):
            obj._pending_ssl.append({
                'cluster_info': {'swings': [s for s in obj._active_lows
                                            if s.candle_idx in pd['swing_indices']],
                                 'min_price': pd['level'], 'n_swings': len(pd['swing_indices']),
                                 'type': 'low', 'avg_price': pd['level'], 'max_price': pd['level'],
                                 'candle_span': 0, 'tightness': 0, 'score': 0,
                                 'candle_range': (min(pd['swing_indices']), max(pd['swing_indices']))},
                'level': pd['level'], 'tol': pd['tol'],
                'penetration_candle': pd['penetration_candle'],
                'swing_indices': frozenset(pd['swing_indices']),
                'event_ref': event_map.get(pd.get('event_pattern_id', -1)),
            })

        # Re-cluster active swings
        if len(obj._active_highs) >= 2:
            obj._active_bsl_clusters = cluster_by_price(
                obj._active_highs, obj.tolerance_pct, "high", min_cluster_size=2)
        if len(obj._active_lows) >= 2:
            obj._active_ssl_clusters = cluster_by_price(
                obj._active_lows, obj.tolerance_pct, "low", min_cluster_size=2)

        return obj


# ─── Internal swing-like object (lightweight) ────────────────────

class _SwingObj:
    """Minimal swing object compatible with cluster_by_price()."""
    __slots__ = ('candle_idx', 'price', 'timestamp')

    def __init__(self, candle_idx: int, price: float, timestamp: int = 0):
        self.candle_idx = candle_idx
        self.price = price
        self.timestamp = timestamp
