from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_intratrade_scalp_overlays import IntratradeOverlay, replay_trade  # noqa: E402


def candle_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-02T14:00:00Z"),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
            },
            {
                "timestamp": pd.Timestamp("2026-01-02T14:01:00Z"),
                "open": 100.0,
                "high": 100.0,
                "low": 60.0,
                "close": 70.0,
            },
            {
                "timestamp": pd.Timestamp("2026-01-02T14:02:00Z"),
                "open": 70.0,
                "high": 72.0,
                "low": 68.0,
                "close": 70.0,
            },
        ]
    )


def trade_dict() -> dict[str, object]:
    return {
        "scenario": "full_conservative",
        "session_date": "2026-01-02",
        "entry_time": pd.Timestamp("2026-01-02T14:00:00Z"),
        "exit_time": pd.Timestamp("2026-01-02T14:01:00Z"),
        "side": "short",
        "entry": 100.0,
        "stop": 132.0,
        "target": 76.0,
        "net_pnl": 42.2,
        "outcome": "target",
    }


def row_map(candles: pd.DataFrame) -> dict[pd.Timestamp, object]:
    return {row.timestamp: row for row in candles.itertuples(index=True)}


def test_trailing_stop_cannot_cross_fixed_short_target() -> None:
    candles = candle_frame()

    result = replay_trade(
        trade_dict(),
        candles,
        row_map(candles),
        IntratradeOverlay("trail", trail_trigger_points=16.0, trail_distance_points=8.0),
        max_hold_minutes=2,
        exit_slippage_points=0.25,
        no_same_bar_exit=True,
        stop_gap_to_open=False,
    )

    assert result is not None
    assert result["exit"] == 76.25
    assert result["points"] == 23.75
    assert result["net_pnl"] == 42.2


def test_time_cut_exits_when_trade_has_not_progressed() -> None:
    candles = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp("2026-01-02T14:00:00Z"),
                "open": 100.0,
                "high": 100.0,
                "low": 100.0,
                "close": 100.0,
            },
            {
                "timestamp": pd.Timestamp("2026-01-02T14:01:00Z"),
                "open": 100.0,
                "high": 101.0,
                "low": 98.0,
                "close": 99.0,
            },
            {
                "timestamp": pd.Timestamp("2026-01-02T14:02:00Z"),
                "open": 99.0,
                "high": 102.0,
                "low": 98.0,
                "close": 101.0,
            },
        ]
    )

    result = replay_trade(
        trade_dict(),
        candles,
        row_map(candles),
        IntratradeOverlay("timecut", time_cut_minutes=2, time_cut_min_progress_points=0.0),
        max_hold_minutes=3,
        exit_slippage_points=0.25,
        no_same_bar_exit=True,
        stop_gap_to_open=False,
    )

    assert result is not None
    assert result["outcome"] == "time_cut"
    assert result["hold_minutes"] == 2
    assert result["exit"] == 101.25
