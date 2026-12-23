"""Standalone improved V4 Liquidity & Manipulation-Leg Swing Engine."""

from .config import (
    EngineConfig,
    EngineV4Config,
    TLSpec,
    TL_SPECS,
    TL_SPEC_DEFAULT,
    TL_SPEC_PIERCE010_MAX300,
)
from .engine_v4 import ExcurSplitConsEngine, LiquidityEngineV4
from .gaps import compute_causal_atr_features, detect_time_gaps
from .runner import load_preset, run_dataframe, validate_ohlcv_df

__all__ = [
    "EngineConfig",
    "EngineV4Config",
    "TLSpec",
    "TL_SPECS",
    "TL_SPEC_DEFAULT",
    "TL_SPEC_PIERCE010_MAX300",
    "ExcurSplitConsEngine",
    "LiquidityEngineV4",
    "compute_causal_atr_features",
    "detect_time_gaps",
    "load_preset",
    "run_dataframe",
    "validate_ohlcv_df",
]

__version__ = "4.0.0"
