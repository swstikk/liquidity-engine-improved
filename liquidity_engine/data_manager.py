"""
Data Manager — Active/History Pattern Store
=============================================
Separates active vs historical patterns for:
1. State restoration on engine resume
2. Easy feeding to DL models (get_tensor)
3. Active-only queries for live trading
4. Full history for analysis
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, field
import json


@dataclass
class MLSwing:
    """A manipulation leg swing."""
    swing_idx: int
    swing_price: float
    side: str               # 'high' or 'low'
    window: int             # max confirmed window from LRLR
    swept_patterns: List[Dict] = field(default_factory=list)
    n_swept: int = 0
    strength: int = 1
    is_big_window: bool = False
    status: str = 'active'  # 'active' or 'swept'
    swept_at_candle: int = -1  # candle where ML was swept
    distance: int = 0       # distance from pattern to swing (GNN feature)
    price_decimals: int = 2 # rounding decimals for serialized output (default 2 for ETH parity; use 5 for FX)

    def to_dict(self) -> dict:
        return {
            'swing_idx': self.swing_idx,
            'swing_price': round(self.swing_price, self.price_decimals),
            'side': self.side,
            'window': self.window,
            'swept_patterns': self.swept_patterns,
            'n_swept': self.n_swept,
            'strength': self.strength,
            'is_big_window': self.is_big_window,
            'status': self.status,
            'swept_at_candle': self.swept_at_candle,
            'distance': self.distance,
        }


class DataManager:
    """
    Manages pattern data output from the liquidity engine.

    Active Store: patterns currently alive (for live trading)
    History Store: dead patterns (mitigated/swept/breakout/invalid)
    ML Store: manipulation leg swings
    """

    def __init__(self):
        # Active patterns (rebuilt every candle from engine states)
        self.active_tl: List[Dict] = []
        self.active_cons: List[Dict] = []
        self.active_lrlr: List[Dict] = []

        # History (append-only, never modified)
        self.history_tl: List[Dict] = []
        self.history_cons: List[Dict] = []
        self.history_lrlr: List[Dict] = []

        # ML swings (indexed by swing_idx for dedup/update)
        self.ml_swings: Dict[int, MLSwing] = {}

        # Event log (chronological)
        self.event_log: List[Dict] = []

    # ─── Event Handlers ───────────────────────────────────────────

    def on_tl_mitigated(self, event: dict):
        """TL group mitigated → move from active to history."""
        self.event_log.append(event)

    def on_cons_swept(self, event: dict):
        """Cons pattern swept → record in history + trigger ML check."""
        self.event_log.append(event)

    def on_cons_breakout(self, event: dict):
        """Cons pattern breakout."""
        self.event_log.append(event)

    def on_lrlr_new(self, event: dict):
        """New LRLR pattern formed."""
        self.event_log.append(event)

    def on_lrlr_invalid(self, event: dict):
        """LRLR pattern invalidated."""
        self.event_log.append(event)

    def on_ml_detected(self, ml: MLSwing):
        """ML swing detected or updated."""
        self.ml_swings[ml.swing_idx] = ml

    # ─── Update from Engine State ─────────────────────────────────

    def update_from_engines(self, tl_patterns: List[Dict],
                            cons_patterns: List[Dict],
                            lrlr_patterns: List[Dict]):
        """
        Rebuild active/history stores from current engine state.
        Called after each process_candle().
        """
        # TL: separate active vs mitigated
        self.active_tl = [p for p in tl_patterns if p['status'] == 'active']
        new_history = [p for p in tl_patterns if p['status'] == 'mitigated']
        # Only add new history items (avoid duplicates by group_id)
        existing_ids = {p['group_id'] for p in self.history_tl}
        for p in new_history:
            if p['group_id'] not in existing_ids:
                self.history_tl.append(p)
                existing_ids.add(p['group_id'])

        # Cons: separate active vs dead
        self.active_cons = [p for p in cons_patterns if p['status'] in ('active', 'compromised')]
        dead_cons = [p for p in cons_patterns if p['status'] in ('swept', 'breakout', 'broken')]

        # Build set of ALL pattern_ids currently in the engine output
        all_engine_pids = {p.get('pattern_id', -1) for p in cons_patterns}

        # Remove history entries that were reverted (e.g., by cons_extend)
        # If a pattern_id was in history as 'broken' but is no longer in engine output,
        # it was extended/reverted and should be removed
        self.history_cons = [
            p for p in self.history_cons
            if p['pattern_id'] in all_engine_pids or p['status'] not in ('broken',)
        ]

        existing_cons_map = {p['pattern_id']: i for i, p in enumerate(self.history_cons)}
        for p in dead_cons:
            pid = p.get('pattern_id', -1)
            if pid <= 0:
                continue
            if pid in existing_cons_map:
                # Update existing entry — status may have changed (broken → swept/breakout)
                old = self.history_cons[existing_cons_map[pid]]
                if old['status'] == 'broken' and p['status'] in ('swept', 'breakout'):
                    self.history_cons[existing_cons_map[pid]] = p
            else:
                self.history_cons.append(p)
                existing_cons_map[pid] = len(self.history_cons) - 1

        # LRLR: separate active vs dead
        self.active_lrlr = [p for p in lrlr_patterns if p['status'] == 'active']
        dead_lrlr = [p for p in lrlr_patterns if p['status'] in ('invalid', 'mitigated', 'converted')]
        existing_lr_ids = {p.get('pattern_id') for p in self.history_lrlr}
        for p in dead_lrlr:
            pid = p.get('pattern_id')
            if pid not in existing_lr_ids:
                self.history_lrlr.append(p)
                existing_lr_ids.add(pid)

    # ─── Query APIs ───────────────────────────────────────────────

    def get_active(self) -> dict:
        """For live trading — only active patterns."""
        return {
            'trendlines': self.active_tl,
            'consolidation': self.active_cons,
            'lrlr': self.active_lrlr,
            'ml_swings': [ml.to_dict() for ml in self.ml_swings.values()],
        }

    def get_all(self) -> dict:
        """For chart plotting — everything."""
        return {
            'trendlines': self.active_tl + self.history_tl,
            'consolidation': self.active_cons + self.history_cons,
            'lrlr': self.active_lrlr + self.history_lrlr,
            'ml_swings': [ml.to_dict() for ml in self.ml_swings.values()],
        }

    def get_counts(self) -> dict:
        """Summary counts."""
        return {
            'n_tl': len(self.active_tl) + len(self.history_tl),
            'n_tl_active': len(self.active_tl),
            'n_cons': len(self.active_cons) + len(self.history_cons),
            'n_cons_active': len(self.active_cons),
            'n_lrlr': len(self.active_lrlr) + len(self.history_lrlr),
            'n_lrlr_active': len(self.active_lrlr),
            'n_ml': len(self.ml_swings),
            'n_events': len(self.event_log),
        }

    def get_ml_swings_list(self) -> List[Dict]:
        """All ML swings sorted by index."""
        return sorted([ml.to_dict() for ml in self.ml_swings.values()],
                      key=lambda x: x['swing_idx'])

    # ─── Checkpoint ───────────────────────────────────────────────

    def to_checkpoint(self) -> dict:
        return {
            'history_tl': self.history_tl,
            'history_cons': self.history_cons,
            'history_lrlr': self.history_lrlr,
            'ml_swings': {str(k): v.to_dict() for k, v in self.ml_swings.items()},
            'event_log': self.event_log[-1000:],  # Keep last 1000 events
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'DataManager':
        dm = cls()
        dm.history_tl = cp.get('history_tl', [])
        dm.history_cons = cp.get('history_cons', [])
        dm.history_lrlr = cp.get('history_lrlr', [])
        dm.event_log = cp.get('event_log', [])

        for k, v in cp.get('ml_swings', {}).items():
            ml = MLSwing(
                swing_idx=v['swing_idx'],
                swing_price=v['swing_price'],
                side=v['side'],
                window=v['window'],
                swept_patterns=v.get('swept_patterns', []),
                n_swept=v.get('n_swept', 0),
                strength=v.get('strength', 1),
                is_big_window=v.get('is_big_window', False),
            )
            dm.ml_swings[int(k)] = ml

        return dm
