from __future__ import annotations

from datetime import UTC, datetime, timedelta

from nugget.config import DataConfig, NuggetConfig, RiskConfig, StrategyConfig
from nugget.market_data import HistoryResult
from nugget.models import Bar
from nugget.strategy import generate_plan


def test_generate_long_breakout_plan() -> None:
    config = make_test_config()
    bars = make_session_bars(
        open_price=100.0,
        drift_after_opening_range=1.2,
        final_close=112.0,
    )
    history = HistoryResult(symbol="MNQ=F", provider="test", payload={"source": "test", "payload": {"candles": []}}, bars=tuple(bars))

    plan = generate_plan(history, config, now=bars[-1].timestamp)

    assert plan["signal"]["side"] == "long"
    assert plan["risk"]["contracts"] > 0
    assert plan["risk"]["stop"] < plan["signal"]["entry_reference"]
    assert plan["risk"]["target"] > plan["signal"]["entry_reference"]


def test_generate_flat_when_opening_range_incomplete() -> None:
    config = make_test_config()
    bars = make_session_bars(open_price=100.0, count=3)
    history = HistoryResult(symbol="MNQ=F", provider="test", payload={"source": "test", "payload": {"candles": []}}, bars=tuple(bars))

    plan = generate_plan(history, config, now=bars[-1].timestamp)

    assert plan["signal"]["side"] == "flat"
    assert plan["signal"]["status"] == "opening_range_incomplete"


def test_generate_flat_after_new_entry_cutoff() -> None:
    config = make_test_config()
    bars = make_session_bars(open_price=100.0, count=76, drift_after_opening_range=1.0, final_close=120.0)
    history = HistoryResult(symbol="MNQ=F", provider="test", payload={"source": "test", "payload": {"candles": []}}, bars=tuple(bars))

    plan = generate_plan(history, config, now=bars[-1].timestamp)

    assert plan["signal"]["side"] == "flat"
    assert plan["signal"]["status"] == "after_new_entry_cutoff"


def make_test_config() -> NuggetConfig:
    return NuggetConfig(
        data=DataConfig(
            symbol="/MNQ",
            yfinance_symbol="MNQ=F",
            history_provider="test",
            fallback_history_provider="none",
            yfinance_period="5d",
            interval="5m",
            extended_hours=True,
            cache_dir=__import__("pathlib").Path("data/cache"),
            output_dir=__import__("pathlib").Path("data/exports"),
        ),
        strategy=StrategyConfig(
            session="RTH",
            opening_range_minutes=30,
            no_new_entry_after_et="15:30",
            ema_fast_period=3,
            ema_slow_period=5,
            atr_period=3,
            atr_stop_multiplier=1.0,
            min_stop_points=2.0,
            max_stop_points=10.0,
            target_r=1.5,
        ),
        risk=RiskConfig(
            account_equity=100_000,
            risk_per_trade_pct=0.0025,
            max_contracts=4,
            tick_size=0.25,
            tick_value=0.5,
            dollar_per_point=2.0,
        ),
    )


def make_session_bars(
    *,
    open_price: float,
    count: int = 18,
    drift_after_opening_range: float = 0.0,
    final_close: float | None = None,
) -> list[Bar]:
    start = datetime(2026, 6, 25, 13, 30, tzinfo=UTC)
    bars = []
    price = open_price
    for index in range(count):
        if index >= 6:
            price += drift_after_opening_range
        close = price
        if final_close is not None and index == count - 1:
            close = final_close
        bars.append(
            Bar(
                timestamp=start + timedelta(minutes=5 * index),
                open=price,
                high=max(price, close) + 0.5,
                low=min(price, close) - 0.5,
                close=close,
                volume=100 + index,
            )
        )
        price = close
    return bars
