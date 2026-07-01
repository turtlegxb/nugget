from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_trade_management_overlays import OverlayRule, apply_overlay  # noqa: E402


def sample_trades() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "scenario": "full_conservative",
                "session_date": "2026-01-02",
                "entry_time": pd.Timestamp("2026-01-02T14:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-02T14:01:00Z"),
                "net_pnl": -70.0,
                "outcome": "stop",
            },
            {
                "scenario": "full_conservative",
                "session_date": "2026-01-02",
                "entry_time": pd.Timestamp("2026-01-02T14:06:00Z"),
                "exit_time": pd.Timestamp("2026-01-02T14:07:00Z"),
                "net_pnl": 42.0,
                "outcome": "target",
            },
            {
                "scenario": "full_conservative",
                "session_date": "2026-01-02",
                "entry_time": pd.Timestamp("2026-01-02T14:25:00Z"),
                "exit_time": pd.Timestamp("2026-01-02T14:26:00Z"),
                "net_pnl": 42.0,
                "outcome": "target",
            },
            {
                "scenario": "full_conservative",
                "session_date": "2026-01-03",
                "entry_time": pd.Timestamp("2026-01-03T14:00:00Z"),
                "exit_time": pd.Timestamp("2026-01-03T14:01:00Z"),
                "net_pnl": 42.0,
                "outcome": "target",
            },
        ]
    )


def test_max_trades_per_day_keeps_first_trade_per_session() -> None:
    kept, skipped = apply_overlay(sample_trades(), OverlayRule("max1", max_trades_per_day=1))

    assert kept["net_pnl"].tolist() == [-70.0, 42.0]
    assert skipped == {"max_trades": 2}


def test_stop_after_first_loss_resets_next_session() -> None:
    kept, skipped = apply_overlay(
        sample_trades(),
        OverlayRule("stop_after_first_loss", stop_after_first_loss=True),
    )

    assert kept["net_pnl"].tolist() == [-70.0, 42.0]
    assert skipped == {"after_loss": 2}


def test_cooldown_after_loss_skips_only_entries_inside_window() -> None:
    kept, skipped = apply_overlay(
        sample_trades(),
        OverlayRule("cooldown", cooldown_after_loss_minutes=20),
    )

    assert kept["net_pnl"].tolist() == [-70.0, 42.0, 42.0]
    assert skipped == {"cooldown": 1}
