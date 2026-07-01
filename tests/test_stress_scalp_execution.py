from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from stress_scalp_execution import simulate_execution_trade


class FakeSession(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.open)


def test_simulate_execution_trade_applies_time_cut() -> None:
    session = FakeSession(
        open=[100.0, 100.0, 99.0],
        high=[100.0, 101.0, 102.0],
        low=[100.0, 98.0, 98.0],
        close=[100.0, 99.0, 101.0],
        timestamp=[
            "2026-01-02T14:00:00+00:00",
            "2026-01-02T14:01:00+00:00",
            "2026-01-02T14:02:00+00:00",
        ],
    )

    trade = simulate_execution_trade(
        session,
        "2026-01-02",
        {"side": "short", "motif": "prior_rth_breakout_impulse"},
        {
            "filter_key": "test",
            "target_points": 24.0,
            "stop_points": 32.0,
            "max_hold_minutes": 2,
            "time_cut_minutes": 2,
            "time_cut_min_progress_points": 0.0,
        },
        {
            "name": "full_conservative",
            "slippage_ticks_per_side": 0,
            "entry_delay_bars": 0,
            "no_same_bar_exit": True,
            "stop_gap_to_open": False,
        },
        0,
        "test|stress=full_conservative",
    )

    assert trade is not None
    assert trade.outcome == "time_cut"
    assert trade.exit_index == 2
    assert trade.exit == 101.0
    assert trade.points == -1.0
