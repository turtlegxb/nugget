from __future__ import annotations

import numpy as np
import pandas as pd

from nugget.strategy_research import SessionData
from scripts.mine_scalp_idea_lab import apply_feature_filter, build_signals


def test_daybias_uses_available_first_hour_move_when_present() -> None:
    frame = pd.DataFrame(
        [
            {
                "side": "long",
                "volume_ratio": 1.0,
                "opening_range_30": 100.0,
                "first_hour_move": 50.0,
                "available_opening_range": 20.0,
                "available_first_hour_move": -5.0,
                "ema_up": True,
                "close_ge_vwap": True,
            },
            {
                "side": "long",
                "volume_ratio": 1.0,
                "opening_range_30": 100.0,
                "first_hour_move": -50.0,
                "available_opening_range": 20.0,
                "available_first_hour_move": 5.0,
                "ema_up": True,
                "close_ge_vwap": True,
            },
        ]
    )
    feature = {
        "min_volume_ratio": 0.0,
        "min_opening_range": 0.0,
        "max_abs_first_hour": 999999.0,
        "require_trend_align": False,
        "require_vwap_align": False,
        "require_day_bias": True,
    }

    filtered = apply_feature_filter(frame, feature)

    assert len(filtered) == 1
    assert filtered.iloc[0]["available_first_hour_move"] == 5.0


def test_opening_range_filter_uses_available_range_when_present() -> None:
    frame = pd.DataFrame(
        [
            {
                "side": "long",
                "volume_ratio": 1.0,
                "opening_range_30": 100.0,
                "first_hour_move": 10.0,
                "available_opening_range": 20.0,
                "available_first_hour_move": 10.0,
                "ema_up": True,
                "close_ge_vwap": True,
            },
            {
                "side": "long",
                "volume_ratio": 1.0,
                "opening_range_30": 20.0,
                "first_hour_move": 10.0,
                "available_opening_range": 100.0,
                "available_first_hour_move": 10.0,
                "ema_up": True,
                "close_ge_vwap": True,
            },
        ]
    )
    feature = {
        "min_volume_ratio": 0.0,
        "min_opening_range": 80.0,
        "max_abs_first_hour": 999999.0,
        "require_trend_align": False,
        "require_vwap_align": False,
        "require_day_bias": False,
    }

    filtered = apply_feature_filter(frame, feature)

    assert len(filtered) == 1
    assert filtered.iloc[0]["available_opening_range"] == 100.0


def test_build_signals_keeps_early_post_open_scalps() -> None:
    minutes = np.array([571, 572, 573, 574, 575, 576, 577, 578, 579, 580, 581, 582])
    opens = np.array([100.0, 99.5, 99.0, 90.0, 99.0, 101.0, 101.2, 101.0, 100.8, 101.1, 101.0, 101.2])
    closes = np.array([99.5, 99.0, 90.0, 88.0, 101.0, 101.2, 101.0, 100.8, 101.1, 101.0, 101.2, 101.3])
    highs = np.maximum(opens, closes) + 1.0
    lows = np.minimum(opens, closes) - 1.0
    vwap = np.full(len(minutes), 100.0)
    body = np.abs(closes - opens)
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T14:{31 + index:02d}:00+00:00" for index in range(len(minutes))],
        minute=minutes,
        open=opens,
        high=highs,
        low=lows,
        close=closes,
        vwap=vwap,
        tr=highs - lows,
        atr={period: np.full(len(minutes), 10.0) for period in (10, 14, 20, 30)},
        ema={period: np.full(len(minutes), 100.0) for period in (5, 9, 13, 21, 34, 55)},
        volume=np.full(len(minutes), 100.0),
        body=body,
        upper_wick=highs - np.maximum(opens, closes),
        lower_wick=np.minimum(opens, closes) - lows,
        volume_ratio_20=np.full(len(minutes), 1.2),
    )

    signals = build_signals({"2026-01-02": session})
    early_reclaim = signals[
        (signals["motif"] == "vwap_reclaim")
        & (signals["side"] == "long")
        & (signals["minute"] == 575)
    ]

    assert not early_reclaim.empty
    assert set(early_reclaim["signal_index"]) == {4}
