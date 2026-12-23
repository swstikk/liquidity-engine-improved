"""
Swing Detector — Shared Incremental Swing Detection
=====================================================
Single-candle incremental swing HIGH + LOW detection with configurable lookback.
Feeds confirmed swings to TL + Cons engines.

A swing at candle[i] is confirmed only when candle[i + lookback] arrives
(symmetric window: must be unique extremum in [i-lookback, i+lookback]).
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List


# ═══════════════════════════════════════════════════════════════════
#  DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════

@dataclass
class SwingPoint:
    """A confirmed swing high or low."""
    idx: int            # absolute candle index
    price: float
    timestamp: int = 0
    side: str = 'high'  # 'high' or 'low'

    def to_dict(self) -> dict:
        return {
            'idx': self.idx,
            'price': round(self.price, 2),
            'timestamp': self.timestamp,
            'side': self.side,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'SwingPoint':
        return cls(idx=d['idx'], price=d['price'],
                   timestamp=d.get('timestamp', 0), side=d.get('side', 'high'))


# ═══════════════════════════════════════════════════════════════════
#  INCREMENTAL SWING DETECTOR
# ═══════════════════════════════════════════════════════════════════

class SwingDetector:
    """
    Detects swing highs and lows incrementally, one candle at a time.

    Uses symmetric window of size (2 * lookback + 1).
    A candle at index [current - lookback] is confirmed as a swing
    when candle [current] arrives (providing the full right side of the window).

    State preserved across calls:
        - highs_buf / lows_buf: rolling price buffers
        - candle_count: total candles processed
        - confirmed_highs / confirmed_lows: all confirmed swings
        - last_high_idx / last_low_idx: index of last confirmed swing (for prev_swing tracking)
    """

    def __init__(self, lookback: int = 5):
        self.lookback = lookback
        self.window_size = 2 * lookback + 1  # e.g. 11 for lookback=5

        # Rolling buffers (only need last window_size candles)
        self.highs_buf: List[float] = []
        self.lows_buf: List[float] = []
        self.ts_buf: List[int] = []

        self.candle_count: int = 0

        # All confirmed swings (append-only)
        self.confirmed_highs: List[SwingPoint] = []
        self.confirmed_lows: List[SwingPoint] = []

        # Track last confirmed swing index for each side
        self.last_high_idx: int = 0
        self.last_low_idx: int = 0

    def feed_candle(self, high: float, low: float, timestamp: int = 0
                    ) -> Tuple[Optional[SwingPoint], Optional[SwingPoint]]:
        """
        Feed one new candle. Returns (new_high, new_low) if confirmed, else None.

        Confirmation happens at lag = lookback candles.
        E.g., with lookback=5, the candle at index [current - 5] is checked
        using the window [current - 10, current].
        """
        self.highs_buf.append(high)
        self.lows_buf.append(low)
        self.ts_buf.append(timestamp)
        self.candle_count += 1

        new_high = None
        new_low = None

        # Need at least window_size candles to confirm the first swing
        if self.candle_count < self.window_size:
            return None, None

        # The candidate index is lookback candles ago
        candidate_idx = self.candle_count - 1 - self.lookback  # absolute index

        # Extract the window from the buffer
        # In the buffer, the candidate is at position len(buf) - 1 - lookback
        buf_pos = len(self.highs_buf) - 1 - self.lookback

        # Window indices in buffer
        win_start = buf_pos - self.lookback
        win_end = buf_pos + self.lookback + 1  # exclusive

        if win_start < 0:
            return None, None

        # ─── Check Swing HIGH ───────────────────────────────────────
        h_val = self.highs_buf[buf_pos]
        h_window = self.highs_buf[win_start:win_end]

        h_max = max(h_window)
        if h_val == h_max and h_window.count(h_val) == 1:
            ts = self.ts_buf[buf_pos]
            new_high = SwingPoint(
                idx=candidate_idx, price=h_val,
                timestamp=ts, side='high'
            )
            self.confirmed_highs.append(new_high)
            self.last_high_idx = candidate_idx

        # ─── Check Swing LOW ───────────────────────────────────────
        l_val = self.lows_buf[buf_pos]
        l_window = self.lows_buf[win_start:win_end]

        l_min = min(l_window)
        if l_val == l_min and l_window.count(l_val) == 1:
            ts = self.ts_buf[buf_pos]
            new_low = SwingPoint(
                idx=candidate_idx, price=l_val,
                timestamp=ts, side='low'
            )
            self.confirmed_lows.append(new_low)
            self.last_low_idx = candidate_idx

        # Trim buffers to keep memory bounded (keep last window_size * 2)
        max_buf = self.window_size * 4
        if len(self.highs_buf) > max_buf:
            trim = len(self.highs_buf) - max_buf
            self.highs_buf = self.highs_buf[trim:]
            self.lows_buf = self.lows_buf[trim:]
            self.ts_buf = self.ts_buf[trim:]

        return new_high, new_low

    # ─── State Serialization ──────────────────────────────────────

    def to_checkpoint(self) -> dict:
        return {
            'lookback': self.lookback,
            'highs_buf': list(self.highs_buf),
            'lows_buf': list(self.lows_buf),
            'ts_buf': list(self.ts_buf),
            'candle_count': self.candle_count,
            'confirmed_highs': [s.to_dict() for s in self.confirmed_highs],
            'confirmed_lows': [s.to_dict() for s in self.confirmed_lows],
            'last_high_idx': self.last_high_idx,
            'last_low_idx': self.last_low_idx,
        }

    @classmethod
    def from_checkpoint(cls, cp: dict) -> 'SwingDetector':
        sd = cls(lookback=cp['lookback'])
        sd.highs_buf = list(cp['highs_buf'])
        sd.lows_buf = list(cp['lows_buf'])
        sd.ts_buf = list(cp.get('ts_buf', [0] * len(sd.highs_buf)))
        sd.candle_count = cp['candle_count']
        sd.confirmed_highs = [SwingPoint.from_dict(d) for d in cp['confirmed_highs']]
        sd.confirmed_lows = [SwingPoint.from_dict(d) for d in cp['confirmed_lows']]
        sd.last_high_idx = cp.get('last_high_idx', 0)
        sd.last_low_idx = cp.get('last_low_idx', 0)
        return sd
