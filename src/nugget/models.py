from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class Bar:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat(),
            "open": self.open,
            "high": self.high,
            "low": self.low,
            "close": self.close,
            "volume": self.volume,
        }


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    yfinance_symbol: str
    tick_size: float
    tick_value: float
    dollar_per_point: float


MNQ_SPEC = InstrumentSpec(
    symbol="/MNQ",
    yfinance_symbol="MNQ=F",
    tick_size=0.25,
    tick_value=0.50,
    dollar_per_point=2.0,
)
