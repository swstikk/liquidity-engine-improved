"""Configuration dataclasses and verified trendline specs for LiquidityEngineV4."""

from dataclasses import dataclass, field, asdict
from typing import Dict, Optional


@dataclass
class TLSpec:
    """Trendline sweep detection specification (V4 clean sloped-line engine)."""

    name: str = "OptA_V4TL_Current"
    confirm_close: bool = False
    pierce_atr: float = 0.00
    max_age: int = 700
    bl_pre: bool = False
    tl_max_search: int = 12
    tl_pool_prelimit: int = 16
    fit_tol_pct: float = 0.40
    over_tol_pct: float = 0.25
    close_tol_pct: float = 0.10
    min_r_squared: float = 0.70
    breakout_confirm_bars: int = 6
    buf_expire_bars: int = 17
    match_before_bars: int = 1
    match_after_bars: int = 9

    def to_dict(self) -> dict:
        return asdict(self)


# Verified finalized 2024-2026 trendline specs (see ARCHITECTURE.md)
TL_SPEC_DEFAULT = TLSpec(
    name="OptA_V4TL_Current",
    confirm_close=False,
    pierce_atr=0.00,
    max_age=700,
    bl_pre=False,
)

TL_SPEC_PIERCE010_MAX300 = TLSpec(
    name="OptA_TL_Pierce010_Max300",
    confirm_close=True,
    pierce_atr=0.10,
    max_age=300,
    bl_pre=True,
)

TL_SPECS: Dict[str, TLSpec] = {
    "OptA_V4TL_Current": TL_SPEC_DEFAULT,
    "OptA_TL_Pierce010_Max300": TL_SPEC_PIERCE010_MAX300,
}


@dataclass
class EngineConfig:
    """Base V2 configuration (kept for reference compatibility)."""

    swing_lookback: int = 5
    tl_tolerance_pct: float = 1.0
    tl_min_touches: int = 3
    cons_tolerance_pct: float = 0.5
    ml_big_window_threshold: int = 20
    overlap_tol_pct: float = 2.0


@dataclass
class EngineV4Config:
    """
    Full configuration for the finalized V4 Liquidity & ML-Swing Engine.

    Default values match the exact 2024-2026 verified ETHUSD 5m V4 engine
    (`OptA_V4TL_Current`). For NASDAQ / futures / stocks / FX, see `configs/`
    presets and `NASDAQ_AND_GAPS_GUIDE.md`.
    """

    # Base structural settings
    swing_lookback: int = 5
    tl_tolerance_pct: float = 1.0
    tl_min_touches: int = 3
    cons_tolerance_pct: float = 0.5
    ml_big_window_threshold: int = 20
    overlap_tol_pct: float = 2.0

    # LRLR / HRLR / SRLR settings
    lrlr_min_leg_pct: float = 1.5
    lrlr_price_tol_pct: float = 2.0
    lrlr_max_minor_distance: int = 30

    # Adaptive causal ATR(14) + ATR derivative tolerance scaling
    atr_len: int = 14
    atr_lag_prev: int = 5
    k_cons: float = 1.80
    min_cons: float = 0.12
    max_cons: float = 0.50
    k_break: float = 1.40
    min_break: float = 0.10
    max_break: float = 0.50
    k_ml: float = 1.00
    min_ml: float = 0.08
    max_ml: float = 0.30
    k_tl: float = 1.50
    min_tl: float = 0.20
    max_tl: float = 1.00
    deriv_gain: float = 1.00
    dynamic_cons: bool = True
    dynamic_ml: bool = True
    dynamic_tl: bool = True

    # Absolute ETH-parity denominator floor vs price-relative floor.
    # Set atr_denom_floor=None for scale-invariant NQ / FX / equities!
    atr_denom_floor: Optional[float] = 0.5
    atr_denom_floor_pct: float = 0.0002

    # Absolute ETH-parity TL ATR fallback vs price-relative fallback.
    # Set tl_atr_fallback=None for scale-invariant NQ / FX / equities!
    tl_atr_fallback: Optional[float] = 5.0
    tl_atr_fallback_pct: float = 0.002

    # Consolidation V3 excursion pruning & deep-sweep multiplier
    deep_mult: float = 2.0
    excur_mult: float = 2.0
    cons_pending_min_wait: int = 10
    use_bounded_clustering: bool = False
    equal_extreme_tiebreak: bool = True

    # Reserve tight double-top/bottom detector & zone cooldowns
    enable_reserve: bool = True
    reserve_pair_tol_pct: float = 0.05
    reserve_pool_limit: int = 40
    zone_cooldown_bars: int = 144
    comp_cooldown_bars: int = 288

    # Trendline V4 engine
    tl_spec: TLSpec = field(default_factory=lambda: TLSpec(**asdict(TL_SPEC_DEFAULT)))
    use_atr_tl_tolerances: bool = False
    normalize_slope_score: bool = False

    # Precision / scaling
    # Use 2 for ETH/NQ parity, 5 for major FX (EURUSD), 3 for JPY pairs.
    price_decimals: int = 2

    # Time-gap & indexing behavior
    # 'gap_compressed': bar index is sequential 0..N-1 (no synthetic empty bars).
    bar_index_mode: str = "gap_compressed"
    # ATR gap handling: 'standard' | 'intrabar_on_gap' | 'cap_on_gap'
    atr_gap_mode: str = "standard"
    expected_bar_seconds: Optional[float] = None
    gap_multiplier: float = 1.5
    cap_gap_tr_mult: float = 2.0

    # Optional housekeeping (None = exact V4 parity)
    broken_buf_max_age: Optional[int] = None
    recent_only: bool = True
    recent_scan_bars: int = 60

    def __post_init__(self):
        if self.bar_index_mode != "gap_compressed":
            raise ValueError(
                f"Unsupported bar_index_mode={self.bar_index_mode!r}. "
                "Only 'gap_compressed' is implemented because inserting synthetic "
                "flat bars across market closures distorts swing windows and TL slopes. "
                "See NASDAQ_AND_GAPS_GUIDE.md."
            )
        if self.atr_gap_mode not in ("standard", "intrabar_on_gap", "cap_on_gap"):
            raise ValueError(
                f"Unsupported atr_gap_mode={self.atr_gap_mode!r}. "
                "Expected 'standard', 'intrabar_on_gap', or 'cap_on_gap'."
            )
        if isinstance(self.tl_spec, dict):
            self.tl_spec = TLSpec(**self.tl_spec)
        elif isinstance(self.tl_spec, str):
            if self.tl_spec not in TL_SPECS:
                raise ValueError(f"Unknown tl_spec preset: {self.tl_spec!r}")
            self.tl_spec = TLSpec(**asdict(TL_SPECS[self.tl_spec]))

    def to_engine_config(self) -> EngineConfig:
        return EngineConfig(
            swing_lookback=self.swing_lookback,
            tl_tolerance_pct=self.tl_tolerance_pct,
            tl_min_touches=self.tl_min_touches,
            cons_tolerance_pct=self.cons_tolerance_pct,
            ml_big_window_threshold=self.ml_big_window_threshold,
            overlap_tol_pct=self.overlap_tol_pct,
        )

    def to_dict(self) -> dict:
        return asdict(self)
