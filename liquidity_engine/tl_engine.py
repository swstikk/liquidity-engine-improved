"""
Incremental Trendline Engine
==============================
Wraps TrendlineEngine's process_one_swing() and check_group_mitigation()
for candle-by-candle operation. No batch re-run.

Receives confirmed swings from SwingDetector.
Runs mitigation check on every candle.
"""

import sys
import os
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field

from .trendline_detector import (
    SwingHigh, SwingLow, Trendline, TrendlineGroup,
    TrendlineEngine, check_mitigation, check_mitigation_lows,
    find_trendlines, update_store, same_group, compute_score
)

from .swing_detector import SwingPoint


class IncrementalTLEngine:
    """
    Incremental trendline detection engine.

    Per-swing: process_swing() → unmitigated filter → find trendlines → group
    Per-candle: check_candle() → group-level mitigation check

    State:
        - _engine: TrendlineEngine instance (holds groups, local swings, etc.)
    """

    def __init__(self, tolerance_pct: float = 1.0, min_touches: int = 3):
        self.tolerance_pct = tolerance_pct
        self.min_touches = min_touches
        self._engine = TrendlineEngine(
            tf='15m',
            tolerance_pct=tolerance_pct,
            min_touches=min_touches,
            swing_lookback=5
        )

    # ─── Per-Swing Processing ─────────────────────────────────────

    def process_swing(self, swing_point: SwingPoint) -> dict:
        """
        Feed one confirmed swing into the TL engine.
        Internally calls TrendlineEngine.process_one_swing().

        Returns step_info dict with new_groups, total_groups, etc.
        """
        side = swing_point.side

        if side == 'high':
            swing = SwingHigh(
                candle_idx=swing_point.idx,
                price=swing_point.price,
                timestamp=swing_point.timestamp
            )
        else:
            swing = SwingLow(
                candle_idx=swing_point.idx,
                price=swing_point.price,
                timestamp=swing_point.timestamp
            )

        step_info = self._engine.process_one_swing(swing, side=side)
        return step_info

    # ─── Per-Candle Mitigation ────────────────────────────────────

    def check_candle(self, candle_idx: int, candle_high: float, candle_low: float
                     ) -> List[Dict]:
        """
        Check if any active TL group got mitigated by this candle.

        Returns list of mitigation events:
        [{'group_id': int, 'side': str, 'swing_idx': int, 'swing_price': float}]
        """
        mitigated_tuples = self._engine.check_group_mitigation(
            candle_idx, candle_high, candle_low
        )

        events = []
        for group_id, swing_idx, swing_price in mitigated_tuples:
            # Find the group to get the side
            grp = None
            for g in self._engine.trendline_groups:
                if g.group_id == group_id:
                    grp = g
                    break

            events.append({
                'type': 'tl_mitigated',
                'engine': 'tl',
                'group_id': group_id,
                'side': grp.side if grp else 'unknown',
                'swing_idx': swing_idx,
                'swing_price': swing_price,
                'candle_idx': candle_idx,
            })

        return events

    # ─── Pattern Extraction ───────────────────────────────────────

    def get_active_groups(self) -> List[TrendlineGroup]:
        """Return only active (unmitigated) trendline groups."""
        return [g for g in self._engine.trendline_groups if g.status == 'active']

    def get_all_groups(self) -> List[TrendlineGroup]:
        """Return all trendline groups."""
        return list(self._engine.trendline_groups)

    def extract_patterns(self) -> List[Dict]:
        """
        Extract all TL patterns as dicts for cross-engine analysis.
        Returns list matching the format expected by overlap/ML detection.
        """
        patterns = []
        for g in self._engine.trendline_groups:
            best = g.best()
            patterns.append({
                'group_id': g.group_id,
                'side': g.side,
                'status': g.status,
                'n_touches': best.n_touches,
                'touch_indices': list(best.touch_indices),
                'touch_prices': [round(p, 2) for p in best.touch_prices],
                'slope': best.slope,
                'intercept': best.intercept,
                'r_squared': round(best.r_squared, 4),
                'score': round(best.score, 4),
                'direction': best.direction,
                'candle_span': best.candle_span,
                'mitigated_at_candle': g.mitigated_at_candle,
                'mitigated_swing_idx': g.mitigated_swing_idx,
                'mitigated_swing_price': round(g.mitigated_swing_price, 2),
            })
        return patterns

    def get_active_patterns(self) -> List[Dict]:
        """Extract ONLY active TL patterns as dicts for fast ML scanning."""
        patterns = []
        for g in self._engine.trendline_groups:
            if g.status != 'active':
                continue
            best = g.best()
            patterns.append({
                'group_id': g.group_id,
                'side': g.side,
                'status': g.status,
                'n_touches': best.n_touches,
                'touch_indices': list(best.touch_indices),
                'touch_prices': [round(p, 2) for p in best.touch_prices],
                'slope': best.slope,
                'intercept': best.intercept,
                'r_squared': round(best.r_squared, 4),
                'score': round(best.score, 4),
                'direction': best.direction,
                'candle_span': best.candle_span,
                'mitigated_at_candle': g.mitigated_at_candle,
                'mitigated_swing_idx': g.mitigated_swing_idx,
                'mitigated_swing_price': round(g.mitigated_swing_price, 2),
            })
        return patterns

    # ─── State Serialization ──────────────────────────────────────

    def to_checkpoint(self) -> dict:
        """Serialize full state for resume."""
        eng = self._engine
        return {
            'tolerance_pct': self.tolerance_pct,
            'min_touches': self.min_touches,
            'next_group_id': eng.next_group_id,
            'processed_swings': eng.processed_swings,
            'trendline_groups': [g.to_dict() for g in eng.trendline_groups],
            'local_highs': [s.to_dict() for s in eng._local_highs],
            'local_lows': [s.to_dict() for s in eng._local_lows],
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'IncrementalTLEngine':
        """Restore from checkpoint — NO replay needed."""
        obj = cls(
            tolerance_pct=cp['tolerance_pct'],
            min_touches=cp['min_touches']
        )
        eng = obj._engine

        eng.next_group_id = cp['next_group_id']
        eng.processed_swings = cp['processed_swings']

        # Restore local swing buffers
        eng._local_highs = [
            SwingHigh(candle_idx=s['candle_idx'], price=s['price'],
                      timestamp=s.get('timestamp', 0))
            for s in cp['local_highs']
        ]
        eng._local_lows = [
            SwingLow(candle_idx=s['candle_idx'], price=s['price'],
                     timestamp=s.get('timestamp', 0))
            for s in cp['local_lows']
        ]

        # Restore trendline groups from dicts
        for gd in cp['trendline_groups']:
            group = TrendlineGroup(
                group_id=gd['group_id'],
                side=gd['side'],
                status=gd['status'],
                best_idx=gd['best_idx'],
            )
            if gd['status'] == 'mitigated':
                group.mitigated_at_candle = gd.get('mitigated_at_candle', -1)
                group.mitigated_reason = gd.get('mitigated_reason', '')
                group.mitigated_swing_idx = gd.get('mitigated_swing_idx', -1)
                group.mitigated_swing_price = gd.get('mitigated_swing_price', 0.0)

            # Rebuild Trendline versions
            for vd in gd['all_versions']:
                tl = Trendline(
                    slope=vd['slope'], intercept=vd['intercept'],
                    n_touches=vd['n_touches'],
                    touch_indices=vd['touch_indices'],
                    touch_prices=vd['touch_prices'],
                    touch_timestamps=vd.get('touch_timestamps', [0] * vd['n_touches']),
                    r_squared=vd['r_squared'],
                    candle_range=tuple(vd['candle_range']),
                    candle_span=vd['candle_span'],
                    score=vd['score'],
                    direction=vd['direction'],
                    first_swing_time=vd.get('first_swing_time', 0),
                    last_swing_time=vd.get('last_swing_time', 0),
                )
                group.versions.append(tl)

            eng.trendline_groups.append(group)

        return obj
