from __future__ import annotations

import pytest

from scripts.mine_tqqq_scalps import Trade
from scripts.probe_tqqq_pct_native_soft_throttle import validation_monthly_rows
from scripts.scan_tqqq_snapback_multiobjective_selector import validation_average_monthly_net


def trade(session_date: str, net_pnl: float) -> Trade:
    return Trade(
        strategy_key="test",
        session_date=session_date,
        motif="snapback",
        side="long",
        entry_index=1,
        exit_index=2,
        entry_time=f"{session_date} 10:00:00-04:00",
        exit_time=f"{session_date} 10:05:00-04:00",
        entry=100.0,
        exit=100.0,
        stop=99.0,
        target=101.0,
        gross_per_share=0.0,
        commission_per_share=0.06,
        net_per_share=0.0,
        shares=100,
        notional=10000.0,
        equity_before=20000.0,
        equity_after=20000.0 + net_pnl,
        net_pnl=net_pnl,
        outcome="test",
        hold_minutes=5,
    )


def test_validation_average_monthly_net_excludes_pre_split_trade_pnl() -> None:
    dates = ["2025-10-27", "2025-10-30", "2025-11-03"]
    trades = [
        trade("2025-10-27", 300.0),
        trade("2025-11-03", 100.0),
    ]

    avg_monthly, months = validation_average_monthly_net(trades, dates, "2025-10-29")

    assert months == 2
    assert avg_monthly == pytest.approx(50.0)


def test_validation_average_monthly_net_keeps_only_post_split_part_of_split_month() -> None:
    dates = ["2025-10-27", "2025-10-30", "2025-11-03"]
    trades = [
        trade("2025-10-27", 300.0),
        trade("2025-10-30", 20.0),
        trade("2025-11-03", 100.0),
    ]

    avg_monthly, months = validation_average_monthly_net(trades, dates, "2025-10-29")

    assert months == 2
    assert avg_monthly == pytest.approx(60.0)


def test_soft_throttle_validation_monthly_rows_exclude_pre_split_trade_pnl() -> None:
    dates = ["2025-10-27", "2025-10-30", "2025-11-03"]
    trades = [
        trade("2025-10-27", 300.0),
        trade("2025-11-03", 100.0),
    ]

    rows = validation_monthly_rows(trades, dates, "2025-10-29")

    assert rows == [
        {"month": "2025-10", "net_pnl": 0.0},
        {"month": "2025-11", "net_pnl": 100.0},
    ]
