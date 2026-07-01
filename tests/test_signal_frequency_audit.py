from __future__ import annotations

import numpy as np

from scripts.audit_tqqq_current_candidate_signal_frequency import (
    allowed_condition_hits,
    best_allowed_near_miss,
    nearest_allowed_reason,
)
from scripts.run_tqqq_futu_sub_paper_trade import RthSessionView


def test_allowed_condition_hits_require_drop_wick_and_green_body() -> None:
    snapshot = {
        "lookback": 5,
        "drop_bps": 18.0,
        "lower_wick": 0.04,
        "body_ok": True,
    }

    hits = allowed_condition_hits(snapshot)

    assert hits["lb5_move15bp_wick03c"] is True
    assert hits["lb5_move25bp_wick03c"] is False
    assert nearest_allowed_reason(snapshot) == "allowed_raw_condition_met"


def test_nearest_allowed_reason_lists_missing_parts() -> None:
    snapshot = {
        "lookback": 10,
        "drop_bps": 7.0,
        "lower_wick": 0.01,
        "body_ok": False,
    }

    assert nearest_allowed_reason(snapshot) == "body_not_green_or_flat+drop_lt_15bp+lower_wick_lt_3c"


def test_best_allowed_near_miss_prefers_allowed_lookback() -> None:
    session = RthSessionView(
        session_date="2099-01-02",
        timestamp=[f"2099-01-02T15:{minute:02d}:00+00:00" for minute in range(11)],
        minute=np.arange(600, 611),
        open=np.array([100.0] * 10 + [99.80]),
        high=np.array([100.1] * 11),
        low=np.array([99.95] * 10 + [99.70]),
        close=np.array([100.0] * 5 + [100.0] * 5 + [99.82]),
        vwap=np.array([100.0] * 11),
        ema={9: np.array([100.0] * 11), 21: np.array([100.0] * 11)},
        volume=np.array([1000.0] * 11),
        volume_ratio_20=np.array([1.0] * 11),
    )

    row = best_allowed_near_miss(session, 10)

    assert row["lookback"] in {5, 10}
    assert row["allowed_condition_met"] is True
    assert "move15bp" in row["allowed_condition_hits"]
