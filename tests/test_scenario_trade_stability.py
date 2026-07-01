from __future__ import annotations

import csv
from pathlib import Path

from scripts.audit_scenario_trade_stability import (
    cumulative_drawdown,
    parse_filters,
    read_trades,
    stability_summary,
)


def test_stability_summary_groups_months_and_recent_window() -> None:
    trades = [
        {"session_date": "2026-01-02", "net_pnl": 50.2, "won": True, "outcome": "target"},
        {"session_date": "2026-01-03", "net_pnl": -69.8, "won": False, "outcome": "stop"},
        {"session_date": "2026-02-04", "net_pnl": 50.2, "won": True, "outcome": "target"},
        {"session_date": "2026-03-05", "net_pnl": 10.0, "won": True, "outcome": "time_exit"},
        {"session_date": "2026-03-06", "net_pnl": -5.0, "won": False, "outcome": "time_cut"},
        {"session_date": "2026-03-07", "net_pnl": 2.0, "won": True, "outcome": "managed_stop"},
    ]

    monthly, metrics = stability_summary(trades)

    assert [row["month"] for row in monthly] == ["2026-01", "2026-02", "2026-03"]
    assert monthly[0]["trades"] == 2
    assert monthly[0]["net_pnl"] == -19.6
    assert metrics["trades"] == 6
    assert metrics["win_rate"] == 0.6667
    assert metrics["positive_months"] == 2
    assert metrics["negative_months"] == 1
    assert metrics["worst_month_net_pnl"] == -19.6
    assert metrics["target_exits"] == 2
    assert metrics["stop_exits"] == 1
    assert metrics["time_exits"] == 1
    assert metrics["time_cut_exits"] == 1
    assert metrics["managed_exits"] == 1
    assert metrics["managed_stop_exits"] == 1
    assert metrics["recent_30d_trades"] == 3


def test_cumulative_drawdown_uses_monthly_equity_path() -> None:
    assert cumulative_drawdown([100.0, -40.0, -80.0, 60.0]) == -120.0


def test_read_trades_filters_overlay_and_extra_columns(tmp_path: Path) -> None:
    trades_path = tmp_path / "trades.csv"
    with trades_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["scenario", "overlay", "bucket", "session_date", "net_pnl", "outcome"],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "scenario": "full_conservative",
                    "overlay": "no_overlay",
                    "bucket": "a",
                    "session_date": "2026-01-02",
                    "net_pnl": "10.0",
                    "outcome": "target",
                },
                {
                    "scenario": "full_conservative",
                    "overlay": "timecut_2m_plus4",
                    "bucket": "a",
                    "session_date": "2026-01-03",
                    "net_pnl": "-5.0",
                    "outcome": "time_cut",
                },
                {
                    "scenario": "full_conservative",
                    "overlay": "timecut_2m_plus4",
                    "bucket": "b",
                    "session_date": "2026-01-04",
                    "net_pnl": "20.0",
                    "outcome": "target",
                },
            ]
        )

    filters = parse_filters(["bucket=a"], overlay="timecut_2m_plus4")
    rows = read_trades(trades_path, scenario="full_conservative", filters=filters)

    assert rows == [
        {
            "session_date": "2026-01-03",
            "net_pnl": -5.0,
            "won": False,
            "outcome": "time_cut",
        }
    ]
