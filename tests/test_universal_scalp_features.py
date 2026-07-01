from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from scripts.mine_universal_scalp_features import (
    build_atomic_filters,
    build_filter_sets,
    build_universal_signals,
    failed_extreme_reversal,
    fresh_extreme_momentum,
    restrict_filter_sets,
    signal_features,
)


class FakeSession(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.close)


def make_session() -> FakeSession:
    return FakeSession(
        timestamp=[
            "2026-01-02T14:30:00+00:00",
            "2026-01-02T14:31:00+00:00",
            "2026-01-02T14:32:00+00:00",
            "2026-01-02T14:33:00+00:00",
        ],
        minute=[570, 571, 572, 573],
        open=[100.0, 102.0, 106.0, 104.0],
        high=[103.0, 105.0, 111.0, 108.0],
        low=[99.0, 101.0, 103.0, 102.0],
        close=[102.0, 104.0, 104.0, 107.0],
        vwap=[101.0, 102.0, 103.0, 104.0],
        body=[2.0, 2.0, 2.0, 3.0],
        lower_wick=[1.0, 1.0, 1.0, 2.0],
        upper_wick=[1.0, 1.0, 5.0, 1.0],
        volume_ratio_20=[1.0, 1.0, 1.0, 1.0],
        ema={9: [100.0, 101.0, 102.0, 103.0], 21: [99.0, 100.0, 101.0, 102.0]},
    )


def test_signal_features_marks_failed_session_high_sweep() -> None:
    session = make_session()
    features = signal_features(
        session,
        "2026-01-02",
        signal_index=2,
        entry_index=3,
        cumulative_high=[103.0, 105.0, 111.0, 111.0],
        cumulative_low=[99.0, 99.0, 99.0, 99.0],
    )

    assert features["fresh_high_break"] == 6.0
    assert features["failed_high_break"] == 6.0
    assert features["distance_to_prior_session_high"] == 1.0


def test_build_universal_signals_can_wait_for_confirmation_bar() -> None:
    signals = build_universal_signals(
        {"2026-01-02": make_session()},
        entry_start_minute=571,
        entry_cutoff_minute=574,
        confirmation_bars=1,
    )

    assert set(signals["signal_index"]) == {1}
    assert set(signals["confirmation_index"]) == {2}
    assert set(signals["entry_index"]) == {3}
    assert set(signals["confirmation_bars"]) == {1}
    assert set(signals["confirmation_time"]) == {"2026-01-02T14:32:00+00:00"}


def test_extreme_filters_split_breakout_from_failed_sweep() -> None:
    frame = pd.DataFrame(
        [
            {
                "side": "short",
                "fresh_high_break": 6.0,
                "fresh_low_break": 0.0,
                "failed_high_break": 6.0,
                "failed_low_break": 0.0,
                "distance_to_prior_session_high": 1.0,
                "distance_to_prior_session_low": 5.0,
            },
            {
                "side": "long",
                "fresh_high_break": 6.0,
                "fresh_low_break": 0.0,
                "failed_high_break": 0.0,
                "failed_low_break": 0.0,
                "distance_to_prior_session_high": -1.0,
                "distance_to_prior_session_low": 9.0,
            },
        ]
    )

    assert failed_extreme_reversal(4.0)(frame).tolist() == [True, False]
    assert fresh_extreme_momentum(4.0)(frame).tolist() == [False, True]


def test_restrict_filter_sets_keeps_requested_hypothesis_space() -> None:
    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=2)
    restricted = restrict_filter_sets(
        filter_sets,
        required_categories=["session_sweep"],
        required_name_contains=[],
    )

    assert restricted
    assert all(any(item["category"] == "session_sweep" for item in filter_set) for filter_set in restricted)


def test_confirmation_filters_are_side_aligned() -> None:
    by_name = {item["name"]: item for item in build_atomic_filters()}
    frame = pd.DataFrame(
        [
            {
                "side": "long",
                "confirmation_move": 5.0,
                "confirmation_body": 5.0,
                "confirmation_close_pos": 0.8,
            },
            {
                "side": "short",
                "confirmation_move": -5.0,
                "confirmation_body": 5.0,
                "confirmation_close_pos": 0.2,
            },
            {
                "side": "long",
                "confirmation_move": -5.0,
                "confirmation_body": 5.0,
                "confirmation_close_pos": 0.2,
            },
        ]
    )

    assert by_name["confirm_momo4"]["fn"](frame).tolist() == [True, True, False]
    assert by_name["confirm_strong_close"]["fn"](frame).tolist() == [True, True, False]
