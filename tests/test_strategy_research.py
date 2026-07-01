from __future__ import annotations

from dataclasses import replace

import numpy as np

from nugget.strategy_research import (
    SessionData,
    StrategyParams,
    Trade,
    apply_daily_floating_loss_cap,
    backtest_strategy,
    strategy_grid,
    summarize_trades,
)


def test_fixed_horizon_momentum_allows_overlapping_entries() -> None:
    minutes = np.arange(570, 670)
    close = np.concatenate([np.zeros(5), (np.arange(95, dtype=float) + 1.0) * 20.0])
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=close.copy(),
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="fixed_horizon_momentum",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=650,
        momentum_lookback=5,
        momentum_threshold=80.0,
        max_hold_minutes=10,
        max_trades_per_day=3,
        max_concurrent_positions=3,
        allow_overlap=True,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 3
    assert [trade.entry_index for trade in trades] == [9, 10, 11]
    assert [trade.exit_index for trade in trades] == [19, 20, 21]


def test_summarize_trades_reports_payoff_ratio() -> None:
    trades = [
        Trade(
            strategy_key="test",
            family="test",
            session_date="2026-01-02",
            entry_index=index,
            exit_index=index + 1,
            side="long",
            entry_time=f"2026-01-02T{index:02d}:00:00+00:00",
            exit_time=f"2026-01-02T{index + 1:02d}:00:00+00:00",
            entry=0.0,
            exit=0.0,
            stop=0.0,
            target=0.0,
            points=0.0,
            gross_pnl=net_pnl,
            commission=0.0,
            net_pnl=net_pnl,
            outcome="test",
            hold_minutes=1,
        )
        for index, net_pnl in enumerate((20.0, 10.0, -5.0))
    ]

    metrics = summarize_trades(trades)

    assert metrics["avg_win_net_pnl"] == 15.0
    assert metrics["avg_loss_net_pnl"] == -5.0
    assert metrics["payoff_ratio"] == 3.0


def test_summarize_trades_reports_single_trade_risk_reward() -> None:
    trades = [
        Trade(
            strategy_key="test",
            family="momentum_bracket",
            session_date="2026-01-02",
            entry_index=0,
            exit_index=1,
            side="long",
            entry_time="2026-01-02T00:00:00+00:00",
            exit_time="2026-01-02T00:01:00+00:00",
            entry=100.0,
            exit=104.0,
            stop=98.0,
            target=104.0,
            points=4.0,
            gross_pnl=8.0,
            commission=0.0,
            net_pnl=8.0,
            outcome="target",
            hold_minutes=1,
        ),
        Trade(
            strategy_key="test",
            family="momentum_bracket",
            session_date="2026-01-02",
            entry_index=2,
            exit_index=3,
            side="long",
            entry_time="2026-01-02T00:02:00+00:00",
            exit_time="2026-01-02T00:03:00+00:00",
            entry=100.0,
            exit=97.0,
            stop=97.0,
            target=106.0,
            points=-3.0,
            gross_pnl=-6.0,
            commission=0.0,
            net_pnl=-6.0,
            outcome="stop",
            hold_minutes=1,
        ),
    ]

    metrics = summarize_trades(trades)

    assert metrics["min_trade_rr"] == 2.0
    assert metrics["avg_trade_rr"] == 2.0


def test_theory_vwap_grid_uses_rr_targets() -> None:
    strategies = strategy_grid("theory_vwap")

    assert strategies
    assert {params.family for params in strategies} == {"vwap_mean_reversion"}
    assert min(params.target_r for params in strategies) > 1.0


def test_protective_momentum_grid_uses_explicit_wide_brackets() -> None:
    strategies = strategy_grid("protective_momentum")

    assert strategies
    assert {params.family for params in strategies} == {"momentum_bracket"}
    assert {params.side_mode for params in strategies} == {"long"}
    assert min(params.target_r for params in strategies) > 1.0
    assert {params.max_concurrent_positions for params in strategies} == {3}
    assert min(params.min_stop_points for params in strategies) >= 240.0
    assert max(params.max_stop_points for params in strategies) <= 360.0
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}


def test_barrier_composite_grid_encodes_daily_cap_and_branches() -> None:
    strategies = strategy_grid("barrier_composite")

    assert len(strategies) == 1
    params = strategies[0]
    assert params.family == "barrier_momentum_composite"
    assert params.max_daily_floating_loss == 300.0
    assert params.max_concurrent_positions == 3
    assert params.target_r > 1.0
    assert params.branch_target_r > 1.0
    assert params.trail_trigger_points > 0.0
    assert params.first_hour_move_max == 233.5


def test_scalp_grid_uses_short_holds_single_position_and_daily_cap() -> None:
    strategies = strategy_grid("scalp")

    assert strategies
    assert "rolling_breakout_scalp" in {params.family for params in strategies}
    assert max(params.max_hold_minutes for params in strategies) <= 15
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert max(params.max_trades_per_day for params in strategies) == 12
    assert min(params.min_stop_points for params in strategies) <= 12.0


def test_scalp_event_grid_uses_environment_filters() -> None:
    strategies = strategy_grid("scalp_event")

    assert strategies
    assert {"rolling_breakout_scalp", "orb_failed_break", "vwap_mean_reversion"} == {
        params.family for params in strategies
    }
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert min(params.context_min_or_points for params in strategies) >= 80.0
    assert any(params.first_hour_move_min >= 80.0 for params in strategies)
    assert any(params.first_hour_move_max <= -80.0 for params in strategies)


def test_scalp_event_refine_grid_focuses_long_failed_break_after_selloff() -> None:
    strategies = strategy_grid("scalp_event_refine")

    assert strategies
    assert {params.family for params in strategies} == {"rolling_breakout_scalp"}
    assert {params.side_mode for params in strategies} == {"long"}
    assert {params.momentum_mode for params in strategies} == {"reversal"}
    assert {params.entry_start_minute for params in strategies} == {12 * 60 + 30}
    assert {params.vwap_filter for params in strategies} == {True}
    assert max(params.first_hour_move_max for params in strategies) <= -80.0
    assert min(params.context_min_or_points for params in strategies) >= 80.0
    assert {params.max_concurrent_positions for params in strategies} == {1}


def test_scalp_micro_grid_adds_compression_and_vwap_reclaim() -> None:
    strategies = strategy_grid("scalp_micro")

    assert strategies
    assert {"range_compression_breakout", "vwap_reclaim_scalp"} == {
        params.family for params in strategies
    }
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert max(params.max_hold_minutes for params in strategies) <= 8
    assert max(params.max_trades_per_day for params in strategies) == 18


def test_scalp_fixed_grid_uses_short_fixed_horizon_single_position() -> None:
    strategies = strategy_grid("scalp_fixed")

    assert strategies
    assert {params.family for params in strategies} == {"fixed_horizon_momentum"}
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert min(params.max_hold_minutes for params in strategies) == 1
    assert max(params.max_hold_minutes for params in strategies) <= 10
    assert {"momentum", "reversal"} == {params.momentum_mode for params in strategies}


def test_scalp_fixed_event_grid_focuses_long_reversal_with_context_filters() -> None:
    strategies = strategy_grid("scalp_fixed_event")

    assert strategies
    assert {params.family for params in strategies} == {"fixed_horizon_momentum"}
    assert {params.side_mode for params in strategies} == {"long"}
    assert {params.momentum_mode for params in strategies} == {"reversal"}
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert max(params.max_hold_minutes for params in strategies) <= 10
    assert any(params.context_min_or_points >= 80.0 for params in strategies)
    assert any(params.first_hour_move_max <= -40.0 for params in strategies)
    assert any(params.prev_move_lookback == 30 for params in strategies)


def test_scalp_orderflow_grid_adds_volume_wick_and_vwap_quality() -> None:
    strategies = strategy_grid("scalp_orderflow")

    assert strategies
    assert {params.family for params in strategies} == {"micro_reversal_quality"}
    assert {params.side_mode for params in strategies} == {"long"}
    assert {params.momentum_mode for params in strategies} == {"reversal"}
    assert {params.max_concurrent_positions for params in strategies} == {1}
    assert {params.max_daily_floating_loss for params in strategies} == {300.0}
    assert any(params.min_volume_ratio >= 1.5 for params in strategies)
    assert any(params.min_reversal_wick_points >= 8.0 for params in strategies)
    assert any(params.min_vwap_excursion_points >= 8.0 for params in strategies)


def test_rolling_breakout_scalp_can_hit_target() -> None:
    minutes = np.arange(570, 630)
    open_ = np.full(len(minutes), 100.0)
    high = np.full(len(minutes), 101.0)
    low = np.full(len(minutes), 99.0)
    close = np.full(len(minutes), 100.0)
    open_[35] = 100.0
    high[35] = 114.0
    close[35] = 112.0
    open_[36] = 112.0
    high[36] = 125.0
    low[36] = 111.0
    close[36] = 123.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="rolling_breakout_scalp",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=620,
        atr_mult=0.0,
        target_r=1.0,
        min_stop_points=12.0,
        max_stop_points=12.0,
        momentum_lookback=5,
        momentum_mode="momentum",
        max_hold_minutes=5,
        max_trades_per_day=1,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 1
    assert trades[0].outcome == "target"
    assert trades[0].points == 12.0


def test_micro_reversal_quality_requires_volume_and_rejection_wick() -> None:
    minutes = np.arange(570, 630)
    open_ = np.full(len(minutes), 100.0)
    high = np.full(len(minutes), 101.0)
    low = np.full(len(minutes), 99.0)
    close = np.full(len(minutes), 100.0)
    vwap = np.full(len(minutes), 100.0)
    close[34] = 130.0
    open_[35] = 105.0
    high[35] = 106.0
    low[35] = 90.0
    close[35] = 100.0
    open_[36] = 100.0
    close[38] = 120.0
    high[38] = 121.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=vwap,
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
        volume=np.full(len(minutes), 100.0),
        body=np.abs(close - open_),
        upper_wick=np.maximum(high - np.maximum(open_, close), 0.0),
        lower_wick=np.maximum(np.minimum(open_, close) - low, 0.0),
        volume_ratio_20=np.ones(len(minutes)),
    )
    params = StrategyParams(
        family="micro_reversal_quality",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=620,
        momentum_lookback=1,
        momentum_threshold=24.0,
        momentum_mode="reversal",
        max_hold_minutes=2,
        max_trades_per_day=1,
        min_volume_ratio=1.5,
        min_reversal_wick_points=8.0,
        min_vwap_excursion_points=8.0,
    )

    rejected = backtest_strategy({"2026-01-02": session}, params)
    accepted_session = replace(session, volume_ratio_20=np.full(len(minutes), 2.0))
    trades = backtest_strategy({"2026-01-02": accepted_session}, params)

    assert rejected == []
    assert len(trades) == 1
    assert trades[0].side == "long"
    assert trades[0].net_pnl == 34.7


def test_range_compression_breakout_requires_tight_prior_range() -> None:
    minutes = np.arange(570, 640)
    open_ = np.full(len(minutes), 100.0)
    high = np.full(len(minutes), 101.0)
    low = np.full(len(minutes), 99.0)
    close = np.full(len(minutes), 100.0)
    open_[40] = 100.0
    high[40] = 106.0
    low[40] = 99.0
    close[40] = 105.0
    open_[41] = 105.0
    high[41] = 112.0
    low[41] = 104.0
    close[41] = 111.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=close.copy(),
        tr=np.full(len(minutes), 10.0),
        atr={period: np.full(len(minutes), 10.0) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="range_compression_breakout",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=630,
        atr_mult=0.0,
        target_r=0.5,
        min_stop_points=10.0,
        max_stop_points=10.0,
        momentum_lookback=5,
        dev_atr=0.5,
        buffer_points=1.0,
        max_hold_minutes=5,
        max_trades_per_day=1,
    )

    rejected = backtest_strategy(
        {"2026-01-02": session},
        replace(params, dev_atr=0.1),
    )
    trades = backtest_strategy({"2026-01-02": session}, params)

    assert rejected == []
    assert len(trades) == 1
    assert trades[0].side == "long"
    assert trades[0].outcome == "target"


def test_vwap_reclaim_scalp_can_hit_target() -> None:
    minutes = np.arange(570, 640)
    open_ = np.full(len(minutes), 100.0)
    high = np.full(len(minutes), 101.0)
    low = np.full(len(minutes), 99.0)
    close = np.full(len(minutes), 100.0)
    vwap = np.full(len(minutes), 100.0)
    open_[35] = 96.0
    low[35] = 94.0
    high[35] = 102.0
    close[35] = 101.0
    open_[36] = 101.0
    low[36] = 100.0
    high[36] = 107.0
    close[36] = 106.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=vwap,
        tr=np.full(len(minutes), 10.0),
        atr={period: np.full(len(minutes), 10.0) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="vwap_reclaim_scalp",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=630,
        atr_mult=0.0,
        target_r=0.5,
        min_stop_points=10.0,
        max_stop_points=10.0,
        dev_atr=0.2,
        max_hold_minutes=5,
        max_trades_per_day=1,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 1
    assert trades[0].side == "long"
    assert trades[0].outcome == "target"


def test_event_context_requires_first_hour_move_before_scalp_entry() -> None:
    minutes = np.arange(570, 670)

    def make_session(first_hour_close: float) -> SessionData:
        open_ = np.full(len(minutes), 100.0)
        high = np.full(len(minutes), 101.0)
        low = np.full(len(minutes), 99.0)
        close = np.full(len(minutes), 100.0)
        close[60] = first_hour_close
        high[60] = first_hour_close + 1.0
        open_[70] = 105.0
        high[70] = 110.0
        low[70] = 99.0
        close[70] = 100.0
        open_[71] = 100.0
        high[71] = 101.0
        low[71] = 80.0
        close[71] = 90.0
        return SessionData(
            session_date="2026-01-02",
            timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
            minute=minutes,
            open=open_,
            high=high,
            low=low,
            close=close,
            vwap=close.copy(),
            tr=np.ones_like(close),
            atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
            ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
        )

    params = StrategyParams(
        family="rolling_breakout_scalp",
        side_mode="short",
        entry_start_minute=630,
        entry_cutoff_minute=660,
        atr_mult=0.0,
        target_r=0.5,
        min_stop_points=20.0,
        max_stop_points=20.0,
        momentum_lookback=5,
        momentum_mode="reversal",
        buffer_points=2.0,
        max_hold_minutes=5,
        max_trades_per_day=1,
        first_hour_move_min=80.0,
    )

    assert backtest_strategy({"2026-01-02": make_session(120.0)}, params) == []
    trades = backtest_strategy({"2026-01-02": make_session(200.0)}, params)

    assert len(trades) == 1
    assert trades[0].side == "short"
    assert trades[0].outcome == "target"


def test_daily_floating_loss_cap_flattens_and_stops_trading() -> None:
    minutes = np.arange(570, 640)
    close = np.full(len(minutes), 1000.0)
    close[5:] = 1030.0
    close[20:] = 1100.0
    open_ = close.copy()
    high = close + 2.0
    low = close - 2.0
    low[8] = 800.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="momentum_bracket",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=630,
        momentum_lookback=1,
        momentum_threshold=20.0,
        atr_mult=0.0,
        target_r=2.0,
        min_stop_points=200.0,
        max_stop_points=200.0,
        max_hold_minutes=30,
        max_trades_per_day=999,
        max_concurrent_positions=3,
        allow_overlap=True,
        max_daily_floating_loss=300.0,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 1
    assert trades[0].outcome == "daily_loss_stop"
    assert round(trades[0].net_pnl, 2) == -300.0
    assert trades[0].exit_index == 8


def test_daily_floating_loss_cap_handles_mixed_active_positions() -> None:
    minutes = np.arange(570, 575)
    close = np.full(len(minutes), 1000.0)
    low = close - 2.0
    low[2] = 850.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=close.copy(),
        high=close + 2.0,
        low=low,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    trades = [
        Trade(
            strategy_key="test",
            family="mixed",
            session_date="2026-01-02",
            entry_index=1,
            exit_index=4,
            side=side,
            entry_time="2026-01-02T01:00:00+00:00",
            exit_time="2026-01-02T04:00:00+00:00",
            entry=1000.0,
            exit=1000.0,
            stop=0.0,
            target=0.0,
            points=0.0,
            gross_pnl=0.0,
            commission=5.3,
            net_pnl=-5.3,
            outcome="time",
            hold_minutes=3,
        )
        for side in ("long", "long", "short")
    ]

    capped = apply_daily_floating_loss_cap(session, trades, 300.0)

    assert len(capped) == 3
    assert {trade.outcome for trade in capped} == {"daily_loss_stop"}
    assert {trade.exit_index for trade in capped} == {2}
    assert round(sum(trade.net_pnl for trade in capped), 2) == -300.0


def test_fixed_horizon_momentum_respects_max_concurrent_positions() -> None:
    minutes = np.arange(570, 700)
    close = np.concatenate([np.zeros(5), (np.arange(125, dtype=float) + 1.0) * 20.0])
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=close.copy(),
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="fixed_horizon_momentum",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=680,
        momentum_lookback=5,
        momentum_threshold=80.0,
        max_hold_minutes=10,
        max_trades_per_day=5,
        max_concurrent_positions=2,
        allow_overlap=True,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 5
    assert [trade.entry_index for trade in trades] == [9, 10, 19, 20, 29]


def test_momentum_bracket_hits_target() -> None:
    minutes = np.arange(570, 620)
    close = np.arange(len(minutes), dtype=float) * 5.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=close.copy(),
        high=close + 10.0,
        low=close - 1.0,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="momentum_bracket",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=610,
        momentum_lookback=5,
        momentum_threshold=20.0,
        atr_mult=0.0,
        target_r=0.25,
        min_stop_points=40.0,
        max_stop_points=40.0,
        max_hold_minutes=30,
        max_trades_per_day=1,
        max_concurrent_positions=1,
        allow_overlap=True,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 1
    assert trades[0].outcome == "target"
    assert trades[0].points == 10.0
    assert trades[0].net_pnl == 14.7


def test_liquidity_sweep_reversal_creates_bracket_trade() -> None:
    minutes = np.arange(570, 630)
    open_ = np.full(len(minutes), 100.0)
    high = np.full(len(minutes), 101.0)
    low = np.full(len(minutes), 99.0)
    close = np.full(len(minutes), 100.0)
    open_[31] = 99.0
    high[31] = 100.0
    low[31] = 94.0
    close[31] = 99.5
    open_[32] = 99.5
    high[32] = 113.0
    low[32] = 99.0
    close[32] = 112.0
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=open_,
        high=high,
        low=low,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="liquidity_sweep_reversal",
        side_mode="long",
        opening_minutes=30,
        entry_cutoff_minute=620,
        target_r=2.0,
        min_stop_points=4.0,
        max_stop_points=10.0,
        max_hold_minutes=20,
        max_trades_per_day=1,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)
    metrics = summarize_trades(trades)

    assert len(trades) == 1
    assert trades[0].outcome == "target"
    assert metrics["min_trade_rr"] == 2.0


def test_momentum_bracket_respects_max_concurrent_positions() -> None:
    minutes = np.arange(570, 700)
    close = np.concatenate([np.zeros(5), (np.arange(125, dtype=float) + 1.0) * 20.0])
    session = SessionData(
        session_date="2026-01-02",
        timestamp=[f"2026-01-02T{i:02d}:00:00+00:00" for i in range(len(minutes))],
        minute=minutes,
        open=close.copy(),
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        vwap=close.copy(),
        tr=np.ones_like(close),
        atr={period: np.ones_like(close) for period in (10, 14, 20, 30)},
        ema={period: close.copy() for period in (5, 9, 13, 21, 34, 55)},
    )
    params = StrategyParams(
        family="momentum_bracket",
        side_mode="long",
        entry_start_minute=570,
        entry_cutoff_minute=680,
        momentum_lookback=5,
        momentum_threshold=80.0,
        atr_mult=0.0,
        target_r=0.5,
        min_stop_points=10000.0,
        max_stop_points=10000.0,
        max_hold_minutes=10,
        max_trades_per_day=5,
        max_concurrent_positions=2,
        allow_overlap=True,
    )

    trades = backtest_strategy({"2026-01-02": session}, params)

    assert len(trades) == 5
    assert [trade.entry_index for trade in trades] == [9, 10, 19, 20, 29]
