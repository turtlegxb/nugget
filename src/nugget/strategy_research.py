from __future__ import annotations

import csv
import itertools
import json
import math
import os
from dataclasses import asdict, dataclass, replace
from datetime import time
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


RTH_START = time(9, 30)
ENTRY_CUTOFF = time(15, 20)
FORCE_EXIT = time(15, 55)
RTH_START_MINUTE = RTH_START.hour * 60 + RTH_START.minute
ENTRY_CUTOFF_MINUTE = ENTRY_CUTOFF.hour * 60 + ENTRY_CUTOFF.minute
FORCE_EXIT_MINUTE = FORCE_EXIT.hour * 60 + FORCE_EXIT.minute
POINT_VALUE = 2.0
COMMISSION_PER_SIDE = 2.65


@dataclass(frozen=True)
class StrategyParams:
    family: str
    side_mode: str
    opening_minutes: int = 30
    signal_start_minutes: int = 0
    entry_cutoff_minute: int = ENTRY_CUTOFF_MINUTE
    buffer_points: float = 0.0
    atr_period: int = 20
    atr_mult: float = 1.0
    target_r: float = 0.75
    min_stop_points: float = 8.0
    max_stop_points: float = 60.0
    min_or_atr: float = 0.0
    max_or_atr: float = 999.0
    min_or_points: float = 0.0
    max_or_points: float = 9999.0
    entry_start_minute: int = RTH_START_MINUTE
    momentum_lookback: int = 10
    momentum_threshold: float = 50.0
    momentum_mode: str = "momentum"
    allow_overlap: bool = False
    vwap_filter: bool = False
    ema_filter: bool = False
    ema_fast: int = 9
    ema_slow: int = 21
    dev_atr: float = 1.0
    reversal_bars: int = 1
    max_hold_minutes: int = 180
    max_trades_per_day: int = 1
    max_concurrent_positions: int = 1
    cooldown_minutes: int = 0
    max_daily_floating_loss: float = 0.0
    trail_trigger_points: float = 0.0
    trail_distance_points: float = 0.0
    trail_lock_points: float = 0.0
    context_opening_minutes: int = 30
    context_min_or_points: float = 0.0
    context_max_or_points: float = 9999.0
    context_min_or_atr: float = 0.0
    context_max_or_atr: float = 999.0
    first_hour_move_min: float = -999999.0
    first_hour_move_max: float = 999999.0
    prev_move_lookback: int = 0
    prev_move_min: float = -999999.0
    prev_move_max: float = 999999.0
    min_volume_ratio: float = 0.0
    min_reversal_wick_points: float = 0.0
    min_reversal_wick_body_ratio: float = 0.0
    min_body_points: float = 0.0
    min_vwap_excursion_points: float = 0.0
    max_close_vwap_distance_points: float = 999999.0
    require_reversal_close: bool = False
    branch_entry_start_minute: int = 0
    branch_entry_cutoff_minute: int = 0
    branch_momentum_lookback: int = 0
    branch_momentum_threshold: float = 0.0
    branch_stop_points: float = 0.0
    branch_target_r: float = 0.0
    branch_hold_minutes: int = 0

    def key(self) -> str:
        parts = []
        for name, value in asdict(self).items():
            if value is not None:
                parts.append(f"{name}={value}")
        return "|".join(parts)


@dataclass(frozen=True)
class SessionData:
    session_date: str
    timestamp: list[str]
    minute: Any
    open: Any
    high: Any
    low: Any
    close: Any
    vwap: Any
    tr: Any
    atr: dict[int, Any]
    ema: dict[int, Any]
    volume: Any = None
    body: Any = None
    upper_wick: Any = None
    lower_wick: Any = None
    volume_ratio_20: Any = None

    def __len__(self) -> int:
        return len(self.close)


@dataclass(frozen=True)
class Trade:
    strategy_key: str
    family: str
    session_date: str
    entry_index: int
    exit_index: int
    side: str
    entry_time: str
    exit_time: str
    entry: float
    exit: float
    stop: float
    target: float
    points: float
    gross_pnl: float
    commission: float
    net_pnl: float
    outcome: str
    hold_minutes: int


def run_research(
    *,
    data_path: Path,
    output_dir: Path,
    min_validation_trades: int = 40,
    min_all_trades: int = 20,
    target_win_rate: float = 0.60,
    target_avg_net_pnl: float = 0.0,
    target_payoff_ratio: float | None = None,
    target_single_trade_rr: float | None = None,
    grid_mode: str = "coarse",
    max_concurrent_positions: int | None = None,
    max_daily_floating_loss: float | None = None,
) -> dict[str, Any]:
    sessions = load_rth_sessions(data_path)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {data_path}")

    split_date = split_sessions_by_date(sessions, split_at="2026-01-01")
    strategies = strategy_grid(grid_mode)
    if max_concurrent_positions is not None:
        strategies = [
            replace(strategy, max_concurrent_positions=max_concurrent_positions)
            for strategy in strategies
        ]
    if max_daily_floating_loss is not None:
        strategies = [
            replace(strategy, max_daily_floating_loss=max_daily_floating_loss)
            for strategy in strategies
        ]
    rows = []
    all_candidate_trades: dict[str, list[Trade]] = {}

    for strategy_index, params in enumerate(strategies, start=1):
        if strategy_index == 1 or strategy_index % 100 == 0:
            print(f"backtesting {strategy_index}/{len(strategies)} {params.family}", flush=True)
        strategy_key = params.key()
        trades = backtest_strategy(sessions, params)
        if len(trades) < 20:
            continue
        metrics_all = summarize_trades(trades)
        metrics_train = summarize_trades([trade for trade in trades if trade.session_date < split_date])
        metrics_valid = summarize_trades([trade for trade in trades if trade.session_date >= split_date])
        row = {
            "strategy_key": strategy_key,
            "family": params.family,
            "side_mode": params.side_mode,
            "params": asdict(params),
            "all": metrics_all,
            "train": metrics_train,
            "validation": metrics_valid,
        }
        rows.append(row)
        if (
            metrics_all["trades"] >= min_all_trades
            and metrics_valid["trades"] >= min_validation_trades
            and metrics_all["win_rate"] >= target_win_rate
            and metrics_all["avg_net_pnl"] >= target_avg_net_pnl
            and (
                target_payoff_ratio is None
                or metrics_all["payoff_ratio"] > target_payoff_ratio
            )
            and (
                target_single_trade_rr is None
                or metrics_all["min_trade_rr"] > target_single_trade_rr
            )
        ):
            all_candidate_trades[strategy_key] = trades

    rows.sort(
        key=lambda row: (
            row["validation"]["win_rate"],
            row["validation"]["avg_net_pnl"],
            row["validation"]["trades"],
            row["all"]["profit_factor"],
        ),
        reverse=True,
    )
    candidates = [row for row in rows if row["strategy_key"] in all_candidate_trades]
    candidates.sort(
        key=lambda row: (
            row["all"]["avg_net_pnl"],
            row["all"]["min_trade_rr"],
            row["all"]["payoff_ratio"],
            row["all"]["win_rate"],
            row["all"]["trades"],
            row["all"]["profit_factor"],
        ),
        reverse=True,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "mnq_strategy_search_summary.json"
    candidates_path = output_dir / "mnq_strategy_candidates.csv"
    all_results_path = output_dir / "mnq_strategy_all_results.csv"
    best_trades_path = output_dir / "mnq_strategy_best_trades.csv"

    report = {
        "data_path": str(data_path),
        "sessions": len(sessions),
        "first_session": min(sessions),
        "last_session": max(sessions),
        "split_date": split_date,
        "assumptions": {
            "point_value": POINT_VALUE,
            "commission_per_contract_per_side": COMMISSION_PER_SIDE,
            "round_trip_commission": COMMISSION_PER_SIDE * 2,
            "slippage": 0.0,
            "rth_start_et": RTH_START.isoformat(),
            "entry_cutoff_et": ENTRY_CUTOFF.isoformat(),
            "force_exit_et": FORCE_EXIT.isoformat(),
            "default_max_trades_per_day": 1,
            "max_concurrent_positions_override": max_concurrent_positions,
            "max_daily_floating_loss_override": max_daily_floating_loss,
        },
        "strategies_tested": len(strategies),
        "grid_mode": grid_mode,
        "max_concurrent_positions": max_concurrent_positions,
        "max_daily_floating_loss": max_daily_floating_loss,
        "strategies_with_trades": len(rows),
        "target_win_rate": target_win_rate,
        "target_avg_net_pnl": target_avg_net_pnl,
        "target_payoff_ratio": target_payoff_ratio,
        "target_single_trade_rr": target_single_trade_rr,
        "min_all_trades": min_all_trades,
        "min_validation_trades": min_validation_trades,
        "top_by_validation": rows[:25],
        "candidates": candidates[:25],
        "output_files": {
            "summary": str(summary_path),
            "candidates": str(candidates_path),
            "all_results": str(all_results_path),
            "best_trades": str(best_trades_path),
        },
    }
    summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_results_csv(all_results_path, rows)
    write_candidate_csv(candidates_path, candidates)
    if candidates:
        best_key = candidates[0]["strategy_key"]
        write_trades_csv(best_trades_path, all_candidate_trades[best_key])
    return report


def load_rth_sessions(path: Path) -> dict[str, pd.DataFrame]:
    frame = pd.read_csv(path, parse_dates=["timestamp"])
    frame = frame.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    frame["et"] = frame["timestamp"].dt.tz_convert("America/New_York")
    frame["session_date"] = frame["et"].dt.date.astype(str)
    frame["et_time"] = frame["et"].dt.time
    frame = frame[(frame["et_time"] >= RTH_START) & (frame["et_time"] <= FORCE_EXIT)].copy()
    frame["typical"] = (frame["high"] + frame["low"] + frame["close"]) / 3.0
    sessions: dict[str, SessionData] = {}
    for date, group in frame.groupby("session_date", sort=True):
        group = group.sort_values("timestamp").reset_index(drop=True)
        if len(group) < 120:
            continue
        sessions[str(date)] = make_session_data(str(date), add_session_features(group))
    return sessions


def make_session_data(session_date: str, frame: pd.DataFrame) -> SessionData:
    return SessionData(
        session_date=session_date,
        timestamp=[value.isoformat() for value in frame["timestamp"]],
        minute=(frame["et"].dt.hour * 60 + frame["et"].dt.minute).to_numpy(),
        open=frame["open"].to_numpy(dtype=float),
        high=frame["high"].to_numpy(dtype=float),
        low=frame["low"].to_numpy(dtype=float),
        close=frame["close"].to_numpy(dtype=float),
        vwap=frame["vwap"].to_numpy(dtype=float),
        tr=frame["tr"].to_numpy(dtype=float),
        atr={period: frame[f"atr_{period}"].to_numpy(dtype=float) for period in (10, 14, 20, 30)},
        ema={period: frame[f"ema_{period}"].to_numpy(dtype=float) for period in (5, 9, 13, 21, 34, 55)},
        volume=frame["volume"].to_numpy(dtype=float),
        body=frame["body"].to_numpy(dtype=float),
        upper_wick=frame["upper_wick"].to_numpy(dtype=float),
        lower_wick=frame["lower_wick"].to_numpy(dtype=float),
        volume_ratio_20=frame["volume_ratio_20"].to_numpy(dtype=float),
    )


def add_session_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    volume = frame["volume"].fillna(0).clip(lower=0)
    cumulative_volume = volume.cumsum()
    cumulative_notional = (frame["typical"] * volume).cumsum()
    frame["vwap"] = cumulative_notional / cumulative_volume.replace(0, pd.NA)
    frame["vwap"] = frame["vwap"].ffill().fillna(frame["close"])
    frame["body"] = (frame["close"] - frame["open"]).abs()
    frame["upper_wick"] = (
        frame["high"] - pd.concat([frame["open"], frame["close"]], axis=1).max(axis=1)
    ).clip(lower=0)
    frame["lower_wick"] = (
        pd.concat([frame["open"], frame["close"]], axis=1).min(axis=1) - frame["low"]
    ).clip(lower=0)
    rolling_volume = volume.rolling(20, min_periods=5).mean()
    frame["volume_ratio_20"] = (volume / rolling_volume.replace(0, pd.NA)).fillna(0.0)
    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    frame["tr"] = true_range
    for period in (10, 14, 20, 30):
        frame[f"atr_{period}"] = true_range.rolling(period, min_periods=max(3, period // 2)).mean()
    for period in (5, 9, 13, 21, 34, 55):
        frame[f"ema_{period}"] = frame["close"].ewm(span=period, adjust=False).mean()
    return frame


def split_sessions_by_date(sessions: dict[str, pd.DataFrame], *, split_at: str) -> str:
    dates = sorted(sessions)
    if any(date >= split_at for date in dates) and any(date < split_at for date in dates):
        return split_at
    return dates[int(len(dates) * 0.7)]


def strategy_grid(mode: str = "coarse") -> list[StrategyParams]:
    if mode == "refine":
        return refined_strategy_grid()
    if mode == "multi":
        return multi_trade_strategy_grid()
    if mode == "theory":
        return theory_strategy_grid()
    if mode == "theory_vwap":
        return theory_vwap_strategy_grid()
    if mode == "protective_momentum":
        return protective_momentum_strategy_grid()
    if mode == "barrier_composite":
        return barrier_composite_strategy_grid()
    if mode == "scalp":
        return scalp_strategy_grid()
    if mode == "scalp_refine":
        return scalp_refine_strategy_grid()
    if mode == "scalp_event":
        return scalp_event_strategy_grid()
    if mode == "scalp_event_refine":
        return scalp_event_refine_strategy_grid()
    if mode == "scalp_micro":
        return scalp_micro_strategy_grid()
    if mode == "scalp_fixed":
        return scalp_fixed_horizon_strategy_grid()
    if mode == "scalp_fixed_event":
        return scalp_fixed_event_strategy_grid()
    if mode == "scalp_orderflow":
        return scalp_orderflow_strategy_grid()
    if mode == "event":
        return event_strategy_grid()
    if mode == "event_bracket":
        return event_bracket_strategy_grid()
    if mode == "event_bracket_rr":
        return event_bracket_rr_strategy_grid()
    if mode not in {"coarse", "focused", "full"}:
        raise ValueError(f"Unsupported grid mode: {mode}")

    strategies: list[StrategyParams] = []
    side_modes = ("long", "short", "both")
    if mode == "full":
        opening_values = (15, 30, 45, 60)
        atr_values = (0.8, 1.0, 1.25, 1.5)
        target_values = (0.45, 0.6, 0.75, 1.0, 1.25)
        buffer_values = (0.0, 2.0, 4.0)
        vwap_values = (False, True)
        ema_values = (False, True)
        dev_values = (0.8, 1.0, 1.25, 1.5, 2.0)
        hold_values = (45, 90, 150)
    elif mode == "focused":
        opening_values = (15, 30, 45)
        atr_values = (0.8, 1.0, 1.25)
        target_values = (0.35, 0.45, 0.6, 0.75)
        buffer_values = (0.0, 2.0)
        vwap_values = (False, True)
        ema_values = (False, True)
        dev_values = (0.8, 1.0, 1.25, 1.5)
        hold_values = (45, 90)
    else:
        opening_values = (15, 30, 45)
        atr_values = (0.8, 1.0, 1.25)
        target_values = (0.45, 0.6, 0.75)
        buffer_values = (0.0, 2.0)
        vwap_values = (False, True)
        ema_values = (False, True)
        dev_values = (0.8, 1.0, 1.25, 1.5)
        hold_values = (45, 90)
    if mode == "full":
        stop_profiles = ((4.0, 16.0), (6.0, 24.0), (8.0, 40.0), (8.0, 60.0))
    elif mode == "focused":
        stop_profiles = ((4.0, 14.0), (4.0, 18.0), (6.0, 24.0), (8.0, 32.0))
    else:
        stop_profiles = ((4.0, 16.0), (6.0, 24.0), (8.0, 40.0))
    for family in ("orb_breakout", "orb_failed_break"):
        for side_mode, opening_minutes, atr_mult, target_r, buffer_points, vwap_filter, ema_filter, stop_profile in itertools.product(
            side_modes,
            opening_values,
            atr_values,
            target_values,
            buffer_values,
            vwap_values,
            ema_values,
            stop_profiles,
        ):
            strategies.append(
                StrategyParams(
                    family=family,
                    side_mode=side_mode,
                    opening_minutes=opening_minutes,
                    atr_mult=atr_mult,
                    target_r=target_r,
                    buffer_points=buffer_points,
                    vwap_filter=vwap_filter,
                    ema_filter=ema_filter,
                    min_stop_points=stop_profile[0],
                    max_stop_points=stop_profile[1],
                    max_hold_minutes=180,
                )
            )

    for side_mode, dev_atr, atr_mult, target_r, vwap_filter, ema_filter, max_hold, stop_profile in itertools.product(
        side_modes,
        dev_values,
        atr_values,
        target_values,
        (False,),
        ema_values,
        hold_values,
        stop_profiles,
    ):
        strategies.append(
            StrategyParams(
                family="vwap_mean_reversion",
                side_mode=side_mode,
                atr_mult=atr_mult,
                target_r=target_r,
                dev_atr=dev_atr,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                max_hold_minutes=max_hold,
            )
        )
    return strategies


def event_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    for (
        side_mode,
        hold_minutes,
        lookback,
        threshold,
        entry_start,
        entry_cutoff,
        vwap_filter,
        ema_filter,
        cooldown_minutes,
    ) in itertools.product(
        ("long", "short"),
        (30, 45, 60),
        (5, 10, 15, 30),
        (60.0, 80.0, 100.0),
        (11 * 60, 12 * 60),
        (13 * 60, 14 * 60, ENTRY_CUTOFF_MINUTE),
        (False, True),
        (False, True),
        (0, 5),
    ):
        if entry_cutoff <= entry_start + 15:
            continue
        strategies.append(
            StrategyParams(
                family="fixed_horizon_momentum",
                side_mode=side_mode,
                entry_start_minute=entry_start,
                entry_cutoff_minute=entry_cutoff,
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode="momentum",
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=999,
                max_concurrent_positions=999,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=True,
            )
        )
    return strategies


def event_bracket_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    for (
        side_mode,
        momentum_mode,
        hold_minutes,
        lookback,
        threshold,
        entry_start,
        entry_cutoff,
        ema_filter,
        target_points,
        stop_points,
        cooldown_minutes,
    ) in itertools.product(
        ("long", "short"),
        ("momentum", "reversal"),
        (45, 60, 90),
        (5, 10, 15),
        (60.0, 80.0, 100.0),
        (12 * 60 + 30, 13 * 60),
        (13 * 60 + 30, 14 * 60, 14 * 60 + 30),
        (False, True),
        (20.0, 30.0, 40.0),
        (120.0, 160.0, 200.0),
        (0, 5),
    ):
        if entry_cutoff <= entry_start + 15:
            continue
        strategies.append(
            StrategyParams(
                family="momentum_bracket",
                side_mode=side_mode,
                entry_start_minute=entry_start,
                entry_cutoff_minute=entry_cutoff,
                atr_mult=0.0,
                target_r=target_points / stop_points,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode=momentum_mode,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=999,
                max_concurrent_positions=999,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=True,
            )
        )
    return strategies


def event_bracket_rr_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    for (
        side_mode,
        momentum_mode,
        hold_minutes,
        lookback,
        threshold,
        entry_start,
        entry_cutoff,
        vwap_filter,
        ema_filter,
        stop_points,
        target_points,
        cooldown_minutes,
    ) in itertools.product(
        ("long", "short"),
        ("momentum", "reversal"),
        (45, 60),
        (5, 10, 15),
        (80.0, 100.0),
        (11 * 60, 12 * 60),
        (14 * 60, ENTRY_CUTOFF_MINUTE),
        (False, True),
        (False, True),
        (20.0, 40.0),
        (60.0, 100.0, 160.0),
        (0, 5),
    ):
        if entry_cutoff <= entry_start + 15 or target_points <= stop_points:
            continue
        strategies.append(
            StrategyParams(
                family="momentum_bracket",
                side_mode=side_mode,
                entry_start_minute=entry_start,
                entry_cutoff_minute=entry_cutoff,
                atr_mult=0.0,
                target_r=target_points / stop_points,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode=momentum_mode,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=999,
                max_concurrent_positions=999,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=True,
            )
        )
    return strategies


def protective_momentum_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    for (
        hold_minutes,
        entry_cutoff,
        stop_points,
        target_r,
        cooldown_minutes,
        ema_filter,
    ) in itertools.product(
        (45, 60, 75),
        (14 * 60, ENTRY_CUTOFF_MINUTE),
        (240.0, 280.0, 320.0, 360.0),
        (1.1, 1.25, 1.5, 2.0),
        (0, 5),
        (False, True),
    ):
        strategies.append(
            StrategyParams(
                family="momentum_bracket",
                side_mode="long",
                entry_start_minute=12 * 60,
                entry_cutoff_minute=entry_cutoff,
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=5,
                momentum_threshold=80.0,
                momentum_mode="momentum",
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=999,
                max_concurrent_positions=3,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=True,
                max_daily_floating_loss=300.0,
            )
        )
    return strategies


def barrier_composite_strategy_grid() -> list[StrategyParams]:
    return [
        StrategyParams(
            family="barrier_momentum_composite",
            side_mode="long",
            entry_start_minute=12 * 60 + 30,
            entry_cutoff_minute=14 * 60,
            momentum_lookback=5,
            momentum_threshold=60.0,
            momentum_mode="momentum",
            atr_mult=0.0,
            target_r=1.25,
            min_stop_points=240.0,
            max_stop_points=240.0,
            max_hold_minutes=60,
            max_trades_per_day=999,
            max_concurrent_positions=3,
            allow_overlap=True,
            max_daily_floating_loss=300.0,
            trail_trigger_points=40.0,
            trail_distance_points=50.0,
            trail_lock_points=10.0,
            min_or_points=125.0,
            first_hour_move_max=233.5,
            prev_move_lookback=30,
            prev_move_min=-62.25,
            branch_entry_start_minute=12 * 60,
            branch_entry_cutoff_minute=14 * 60,
            branch_momentum_lookback=10,
            branch_momentum_threshold=100.0,
            branch_stop_points=240.0,
            branch_target_r=1.25,
            branch_hold_minutes=60,
        )
    ]


def scalp_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    side_values = ("long", "short")
    time_windows = (
        (9 * 60 + 45, 11 * 60 + 30),
        (10 * 60, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filter_pairs = ((False, False), (True, False))
    stop_points_values = (12.0, 16.0, 24.0)
    target_r_values = (0.75, 1.0, 1.25)
    hold_values = (5, 10)
    cooldown_values = (3, 5)

    for (
        side_mode,
        momentum_mode,
        entry_window,
        lookback,
        threshold,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
    ) in itertools.product(
        side_values,
        ("momentum", "reversal"),
        time_windows,
        (2, 5),
        (8.0, 16.0),
        stop_points_values,
        target_r_values,
        (5, 10),
        cooldown_values,
        filter_pairs,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="momentum_bracket",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode=momentum_mode,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    for (
        side_mode,
        momentum_mode,
        entry_window,
        lookback,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
    ) in itertools.product(
        side_values,
        ("momentum", "reversal"),
        time_windows,
        (3, 10),
        (0.0, 2.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        filter_pairs,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="rolling_breakout_scalp",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_mode=momentum_mode,
                buffer_points=buffer_points,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    for (
        side_mode,
        entry_window,
        dev_atr,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        ema_filter,
    ) in itertools.product(
        side_values,
        time_windows,
        (0.6, 1.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        (False, True),
    ):
        strategies.append(
            StrategyParams(
                family="vwap_mean_reversion",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                dev_atr=dev_atr,
                ema_filter=ema_filter,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    for (
        side_mode,
        entry_window,
        momentum_lookback,
        momentum_threshold,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        vwap_filter,
    ) in itertools.product(
        side_values,
        time_windows,
        (5, 15),
        (12.0, 32.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        (False, True),
    ):
        strategies.append(
            StrategyParams(
                family="trend_pullback",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=momentum_lookback,
                momentum_threshold=momentum_threshold,
                vwap_filter=vwap_filter,
                ema_filter=True,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    for (
        family,
        side_mode,
        opening_minutes,
        entry_window,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
    ) in itertools.product(
        ("orb_breakout", "orb_failed_break"),
        side_values,
        (5, 15),
        time_windows,
        (0.0, 2.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        filter_pairs,
    ):
        opening_end = RTH_START_MINUTE + opening_minutes
        if entry_window[1] <= opening_end:
            continue
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family=family,
                side_mode=side_mode,
                opening_minutes=opening_minutes,
                signal_start_minutes=max(0, entry_window[0] - opening_end),
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                buffer_points=buffer_points,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    return strategies


def scalp_refine_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    time_windows = (
        (9 * 60 + 45, 11 * 60 + 30),
        (10 * 60, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filter_pairs = ((False, False), (True, False), (True, True))
    trail_profiles = (
        (0.0, 0.0, 0.0),
        (8.0, 8.0, 0.0),
        (12.0, 12.0, 2.0),
    )

    for (
        entry_window,
        lookback,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
        trail_profile,
    ) in itertools.product(
        time_windows,
        (5, 10, 15),
        (0.0, 2.0),
        (20.0, 24.0, 32.0),
        (0.75, 1.0, 1.25),
        (5, 10),
        (3, 5),
        filter_pairs,
        trail_profiles,
    ):
        vwap_filter, ema_filter = filter_pair
        trail_trigger, trail_distance, trail_lock = trail_profile
        strategies.append(
            StrategyParams(
                family="rolling_breakout_scalp",
                side_mode="short",
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_mode="reversal",
                buffer_points=buffer_points,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                trail_trigger_points=trail_trigger,
                trail_distance_points=trail_distance,
                trail_lock_points=trail_lock,
            )
        )

    for (
        opening_minutes,
        entry_window,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
        trail_profile,
    ) in itertools.product(
        (5, 15),
        time_windows,
        (0.0, 2.0),
        (12.0, 16.0, 20.0, 24.0),
        (0.75, 1.0, 1.25),
        (5, 10),
        (3, 5),
        filter_pairs,
        trail_profiles,
    ):
        opening_end = RTH_START_MINUTE + opening_minutes
        if entry_window[1] <= opening_end:
            continue
        vwap_filter, ema_filter = filter_pair
        trail_trigger, trail_distance, trail_lock = trail_profile
        strategies.append(
            StrategyParams(
                family="orb_failed_break",
                side_mode="short",
                opening_minutes=opening_minutes,
                signal_start_minutes=max(0, entry_window[0] - opening_end),
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                buffer_points=buffer_points,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                trail_trigger_points=trail_trigger,
                trail_distance_points=trail_distance,
                trail_lock_points=trail_lock,
            )
        )

    return strategies


def scalp_event_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    side_contexts = (
        ("short", 80.0, 999999.0),
        ("short", 120.0, 999999.0),
        ("long", -999999.0, -80.0),
        ("long", -999999.0, -120.0),
    )
    event_windows = (
        (10 * 60 + 30, 12 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    trail_profiles = (
        (0.0, 0.0, 0.0),
        (8.0, 8.0, 0.0),
    )

    for (
        side_context,
        context_min_or_points,
        entry_window,
        lookback,
        stop_points,
        target_r,
        cooldown_minutes,
        ema_filter,
        trail_profile,
    ) in itertools.product(
        side_contexts,
        (80.0, 120.0),
        event_windows,
        (10, 15),
        (24.0, 32.0),
        (0.75, 1.0),
        (3, 5),
        (False, True),
        trail_profiles,
    ):
        side, first_min, first_max = side_context
        trail_trigger, trail_distance, trail_lock = trail_profile
        strategies.append(
            StrategyParams(
                family="rolling_breakout_scalp",
                side_mode=side,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                momentum_mode="reversal",
                buffer_points=2.0,
                vwap_filter=True,
                ema_filter=ema_filter,
                max_hold_minutes=10,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                trail_trigger_points=trail_trigger,
                trail_distance_points=trail_distance,
                trail_lock_points=trail_lock,
                context_opening_minutes=30,
                context_min_or_points=context_min_or_points,
                first_hour_move_min=first_min,
                first_hour_move_max=first_max,
            )
        )

    for (
        side_context,
        context_min_or_points,
        opening_minutes,
        entry_window,
        stop_points,
        target_r,
        cooldown_minutes,
        ema_filter,
        trail_profile,
    ) in itertools.product(
        side_contexts,
        (80.0, 120.0),
        (5, 15),
        event_windows,
        (16.0, 24.0, 32.0),
        (0.75, 1.0),
        (3, 5),
        (False, True),
        trail_profiles,
    ):
        side, first_min, first_max = side_context
        opening_end = RTH_START_MINUTE + opening_minutes
        if entry_window[1] <= opening_end:
            continue
        trail_trigger, trail_distance, trail_lock = trail_profile
        strategies.append(
            StrategyParams(
                family="orb_failed_break",
                side_mode=side,
                opening_minutes=opening_minutes,
                signal_start_minutes=max(0, entry_window[0] - opening_end),
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                buffer_points=2.0,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                vwap_filter=True,
                ema_filter=ema_filter,
                max_hold_minutes=10,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                trail_trigger_points=trail_trigger,
                trail_distance_points=trail_distance,
                trail_lock_points=trail_lock,
                context_opening_minutes=30,
                context_min_or_points=context_min_or_points,
                first_hour_move_min=first_min,
                first_hour_move_max=first_max,
            )
        )

    for (
        side_context,
        context_min_or_points,
        entry_window,
        dev_atr,
        stop_points,
        target_r,
        max_hold_minutes,
        ema_filter,
        trail_profile,
    ) in itertools.product(
        side_contexts,
        (80.0, 120.0),
        event_windows,
        (0.8, 1.2),
        (24.0, 32.0),
        (0.75, 1.0),
        (5, 10),
        (False, True),
        trail_profiles,
    ):
        side, first_min, first_max = side_context
        trail_trigger, trail_distance, trail_lock = trail_profile
        strategies.append(
            StrategyParams(
                family="vwap_mean_reversion",
                side_mode=side,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                dev_atr=dev_atr,
                ema_filter=ema_filter,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=5,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                trail_trigger_points=trail_trigger,
                trail_distance_points=trail_distance,
                trail_lock_points=trail_lock,
                context_opening_minutes=30,
                context_min_or_points=context_min_or_points,
                first_hour_move_min=first_min,
                first_hour_move_max=first_max,
            )
        )

    return strategies


def scalp_event_refine_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    for (
        context_min_or_points,
        target_r,
        stop_points,
        first_hour_move_max,
        cooldown_minutes,
    ) in itertools.product(
        (80.0, 120.0),
        (0.55, 0.60, 0.65, 0.70),
        (30.0, 32.0, 34.0, 36.0, 38.0, 40.0),
        (-80.0, -120.0),
        (3, 5),
    ):
        strategies.append(
            StrategyParams(
                family="rolling_breakout_scalp",
                side_mode="long",
                entry_start_minute=12 * 60 + 30,
                entry_cutoff_minute=ENTRY_CUTOFF_MINUTE,
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=10,
                momentum_mode="reversal",
                buffer_points=2.0,
                vwap_filter=True,
                ema_filter=False,
                max_hold_minutes=10,
                max_trades_per_day=12,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                context_opening_minutes=30,
                context_min_or_points=context_min_or_points,
                first_hour_move_max=first_hour_move_max,
            )
        )
    return strategies


def scalp_micro_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    side_values = ("long", "short")
    time_windows = (
        (9 * 60 + 40, 11 * 60),
        (10 * 60, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    stop_points_values = (10.0, 16.0, 24.0)
    target_r_values = (0.45, 0.60, 0.75)
    hold_values = (3, 5)
    cooldown_values = (1, 3)
    filter_pairs = ((False, False), (True, False))

    for (
        side_mode,
        entry_window,
        lookback,
        compression_atr,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        filter_pair,
    ) in itertools.product(
        side_values,
        time_windows,
        (5, 10),
        (0.45, 0.65),
        (0.0, 1.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        filter_pairs,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="range_compression_breakout",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                momentum_lookback=lookback,
                dev_atr=compression_atr,
                buffer_points=buffer_points,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=18,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    for (
        side_mode,
        entry_window,
        reclaim_atr,
        buffer_points,
        stop_points,
        target_r,
        max_hold_minutes,
        cooldown_minutes,
        ema_filter,
    ) in itertools.product(
        side_values,
        time_windows,
        (0.20, 0.35),
        (0.0, 1.0),
        stop_points_values,
        target_r_values,
        hold_values,
        cooldown_values,
        (False, True),
    ):
        strategies.append(
            StrategyParams(
                family="vwap_reclaim_scalp",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                atr_mult=0.0,
                target_r=target_r,
                min_stop_points=stop_points,
                max_stop_points=stop_points,
                dev_atr=reclaim_atr,
                buffer_points=buffer_points,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=18,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )

    return strategies


def scalp_fixed_horizon_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    time_windows = (
        (9 * 60 + 35, 11 * 60),
        (10 * 60, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filter_pairs = ((False, False), (True, False), (False, True))

    for (
        side_mode,
        momentum_mode,
        hold_minutes,
        lookback,
        threshold,
        entry_window,
        filter_pair,
        cooldown_minutes,
    ) in itertools.product(
        ("long", "short"),
        ("momentum", "reversal"),
        (1, 2, 3, 5, 8, 10),
        (1, 2, 5, 10),
        (4.0, 8.0, 16.0, 32.0),
        time_windows,
        filter_pairs,
        (0, 2),
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="fixed_horizon_momentum",
                side_mode=side_mode,
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode=momentum_mode,
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=30,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
            )
        )
    return strategies


def scalp_fixed_event_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    time_windows = (
        (10 * 60, 14 * 60),
        (10 * 60 + 30, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filter_pairs = ((False, True), (True, False))
    context_profiles = (
        {},
        {"context_min_or_points": 80.0},
        {"context_min_or_points": 120.0},
        {"first_hour_move_max": -40.0},
        {"first_hour_move_max": -80.0},
        {"context_min_or_points": 80.0, "first_hour_move_max": -40.0},
        {"prev_move_lookback": 30, "prev_move_max": -20.0},
        {"context_min_or_points": 80.0, "prev_move_lookback": 30, "prev_move_max": -20.0},
    )

    for (
        entry_window,
        hold_minutes,
        lookback,
        threshold,
        filter_pair,
        cooldown_minutes,
        context_profile,
    ) in itertools.product(
        time_windows,
        (1, 2, 5, 10),
        (1, 2),
        (24.0, 28.0, 32.0, 36.0),
        filter_pairs,
        (0, 2),
        context_profiles,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="fixed_horizon_momentum",
                side_mode="long",
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode="reversal",
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=30,
                max_concurrent_positions=1,
                cooldown_minutes=cooldown_minutes,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                **context_profile,
            )
        )
    return strategies


def scalp_orderflow_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    time_windows = (
        (10 * 60, 14 * 60),
        (12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filter_pairs = ((False, True), (True, False))
    context_profiles = (
        {},
        {"context_min_or_points": 80.0},
        {"prev_move_lookback": 30, "prev_move_max": -20.0},
    )

    for (
        entry_window,
        hold_minutes,
        lookback,
        threshold,
        filter_pair,
        min_volume_ratio,
        min_reversal_wick_points,
        require_reversal_close,
        min_vwap_excursion_points,
        context_profile,
    ) in itertools.product(
        time_windows,
        (1, 2, 5),
        (1, 2),
        (24.0, 32.0, 36.0),
        filter_pairs,
        (0.0, 1.5),
        (0.0, 8.0),
        (False, True),
        (0.0, 8.0),
        context_profiles,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="micro_reversal_quality",
                side_mode="long",
                entry_start_minute=entry_window[0],
                entry_cutoff_minute=entry_window[1],
                momentum_lookback=lookback,
                momentum_threshold=threshold,
                momentum_mode="reversal",
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=hold_minutes,
                max_trades_per_day=30,
                max_concurrent_positions=1,
                cooldown_minutes=0,
                allow_overlap=False,
                max_daily_floating_loss=300.0,
                min_volume_ratio=min_volume_ratio,
                min_reversal_wick_points=min_reversal_wick_points,
                min_vwap_excursion_points=min_vwap_excursion_points,
                require_reversal_close=require_reversal_close,
                **context_profile,
            )
        )
    return strategies


def theory_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    side_values = ("long", "short")
    target_values = (1.25, 1.5, 2.0)
    stop_profiles = ((6.0, 40.0), (8.0, 60.0))
    filter_pairs = ((False, False), (True, False), (False, True))

    for (
        side_mode,
        opening_minutes,
        signal_start_minutes,
        entry_cutoff_minute,
        buffer_points,
        target_r,
        stop_profile,
        filter_pair,
        max_hold_minutes,
        cooldown_minutes,
    ) in itertools.product(
        side_values,
        (15, 30),
        (0, 30),
        (13 * 60, 14 * 60, ENTRY_CUTOFF_MINUTE),
        (0.0, 2.0),
        target_values,
        stop_profiles,
        filter_pairs,
        (30, 45, 60),
        (0, 5),
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family="liquidity_sweep_reversal",
                side_mode=side_mode,
                opening_minutes=opening_minutes,
                signal_start_minutes=signal_start_minutes,
                entry_cutoff_minute=entry_cutoff_minute,
                buffer_points=buffer_points,
                target_r=target_r,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=999,
                cooldown_minutes=cooldown_minutes,
            )
        )

    for (
        side_mode,
        entry_start_minute,
        entry_cutoff_minute,
        momentum_lookback,
        momentum_threshold,
        target_r,
        stop_profile,
        vwap_filter,
        max_hold_minutes,
        cooldown_minutes,
    ) in itertools.product(
        side_values,
        (10 * 60, 11 * 60, 12 * 60),
        (13 * 60, 14 * 60, ENTRY_CUTOFF_MINUTE),
        (10, 15, 30),
        (20.0, 40.0, 60.0),
        target_values,
        ((6.0, 40.0), (8.0, 60.0), (10.0, 80.0)),
        (False, True),
        (30, 45, 60),
        (0, 5),
    ):
        if entry_cutoff_minute <= entry_start_minute + 15:
            continue
        strategies.append(
            StrategyParams(
                family="trend_pullback",
                side_mode=side_mode,
                entry_start_minute=entry_start_minute,
                entry_cutoff_minute=entry_cutoff_minute,
                momentum_lookback=momentum_lookback,
                momentum_threshold=momentum_threshold,
                target_r=target_r,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                vwap_filter=vwap_filter,
                ema_filter=True,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=999,
                cooldown_minutes=cooldown_minutes,
            )
        )

    return strategies


def theory_vwap_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    side_values = ("long", "short")
    target_values = (1.25, 1.5, 2.0)
    atr_values = (0.8, 1.0, 1.25)
    stop_profiles = ((6.0, 40.0), (8.0, 60.0), (10.0, 80.0))

    for (
        side_mode,
        entry_cutoff_minute,
        dev_atr,
        atr_mult,
        target_r,
        stop_profile,
        ema_filter,
        max_hold_minutes,
        cooldown_minutes,
    ) in itertools.product(
        side_values,
        (13 * 60, 14 * 60, ENTRY_CUTOFF_MINUTE),
        (0.8, 1.0, 1.25, 1.5, 2.0),
        atr_values,
        target_values,
        stop_profiles,
        (False, True),
        (30, 45, 60),
        (0, 5),
    ):
        strategies.append(
            StrategyParams(
                family="vwap_mean_reversion",
                side_mode=side_mode,
                entry_cutoff_minute=entry_cutoff_minute,
                dev_atr=dev_atr,
                atr_mult=atr_mult,
                target_r=target_r,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=999,
                cooldown_minutes=cooldown_minutes,
            )
        )

    return strategies


def multi_trade_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []

    opening_values = (15, 30)
    side_values = ("long", "short")
    atr_values = (1.0, 1.25, 1.5)
    target_values = (1.0, 1.25, 1.5)
    buffer_values = (0.0, 2.0)
    stop_profiles = ((6.0, 24.0), (8.0, 32.0), (8.0, 48.0))
    filter_pairs = ((False, False), (True, False), (False, True))
    signal_start_values = (0, 15)
    entry_cutoff_values = (13 * 60, ENTRY_CUTOFF_MINUTE)
    hold_values = (45, 90)
    trade_limits = ((5, 10), (8, 15))

    for (
        family,
        side_mode,
        opening_minutes,
        atr_mult,
        target_r,
        buffer_points,
        stop_profile,
        filter_pair,
        signal_start_minutes,
        entry_cutoff_minute,
        max_hold_minutes,
        trade_limit,
    ) in itertools.product(
        ("orb_breakout", "orb_failed_break"),
        side_values,
        opening_values,
        atr_values,
        target_values,
        buffer_values,
        stop_profiles,
        filter_pairs,
        signal_start_values,
        entry_cutoff_values,
        hold_values,
        trade_limits,
    ):
        vwap_filter, ema_filter = filter_pair
        max_trades_per_day, cooldown_minutes = trade_limit
        strategies.append(
            StrategyParams(
                family=family,
                side_mode=side_mode,
                opening_minutes=opening_minutes,
                signal_start_minutes=signal_start_minutes,
                entry_cutoff_minute=entry_cutoff_minute,
                atr_mult=atr_mult,
                target_r=target_r,
                buffer_points=buffer_points,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=max_trades_per_day,
                cooldown_minutes=cooldown_minutes,
            )
        )

    for (
        side_mode,
        dev_atr,
        atr_mult,
        target_r,
        ema_filter,
        max_hold_minutes,
        stop_profile,
        trade_limit,
    ) in itertools.product(
        side_values,
        (1.0, 1.5, 2.0),
        atr_values,
        target_values,
        (False, True),
        hold_values,
        stop_profiles,
        trade_limits,
    ):
        max_trades_per_day, cooldown_minutes = trade_limit
        strategies.append(
            StrategyParams(
                family="vwap_mean_reversion",
                side_mode=side_mode,
                atr_mult=atr_mult,
                target_r=target_r,
                dev_atr=dev_atr,
                ema_filter=ema_filter,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                max_hold_minutes=max_hold_minutes,
                max_trades_per_day=max_trades_per_day,
                cooldown_minutes=cooldown_minutes,
            )
        )

    return strategies


def refined_strategy_grid() -> list[StrategyParams]:
    strategies: list[StrategyParams] = []
    opening_values = (30, 45)
    atr_values = (1.0, 1.25)
    target_values = (0.6, 0.75, 0.9)
    buffer_values = (0.0, 2.0)
    stop_profiles = ((6.0, 24.0), (8.0, 32.0), (8.0, 40.0))
    filter_pairs = ((False, False), (True, False), (False, True), (True, True))
    signal_start_values = (0, 15)
    entry_cutoff_values = (11 * 60 + 30, 13 * 60, ENTRY_CUTOFF_MINUTE)
    or_atr_ranges = ((0.0, 999.0), (0.5, 3.0), (0.75, 2.5))
    hold_values = (90, 180)

    for (
        family,
        opening_minutes,
        atr_mult,
        target_r,
        buffer_points,
        stop_profile,
        filter_pair,
        signal_start_minutes,
        entry_cutoff_minute,
        or_atr_range,
        max_hold_minutes,
    ) in itertools.product(
        ("orb_failed_break", "orb_breakout"),
        opening_values,
        atr_values,
        target_values,
        buffer_values,
        stop_profiles,
        filter_pairs,
        signal_start_values,
        entry_cutoff_values,
        or_atr_ranges,
        hold_values,
    ):
        vwap_filter, ema_filter = filter_pair
        strategies.append(
            StrategyParams(
                family=family,
                side_mode="short",
                opening_minutes=opening_minutes,
                signal_start_minutes=signal_start_minutes,
                entry_cutoff_minute=entry_cutoff_minute,
                atr_mult=atr_mult,
                target_r=target_r,
                buffer_points=buffer_points,
                min_stop_points=stop_profile[0],
                max_stop_points=stop_profile[1],
                min_or_atr=or_atr_range[0],
                max_or_atr=or_atr_range[1],
                vwap_filter=vwap_filter,
                ema_filter=ema_filter,
                max_hold_minutes=max_hold_minutes,
            )
        )

    return strategies


def backtest_strategy(sessions: dict[str, SessionData], params: StrategyParams) -> list[Trade]:
    trades = []
    strategy_key = params.key()
    for session_date, session in sessions.items():
        trades.extend(backtest_session(session, session_date, params, strategy_key))
    return trades


def backtest_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    if params.family in {"orb_breakout", "orb_failed_break"}:
        trades = backtest_opening_range_session(session, session_date, params, strategy_key)
    elif params.family == "liquidity_sweep_reversal":
        trades = backtest_liquidity_sweep_reversal_session(session, session_date, params, strategy_key)
    elif params.family == "vwap_mean_reversion":
        trades = backtest_vwap_mean_reversion_session(session, session_date, params, strategy_key)
    elif params.family == "trend_pullback":
        trades = backtest_trend_pullback_session(session, session_date, params, strategy_key)
    elif params.family == "fixed_horizon_momentum":
        trades = backtest_fixed_horizon_momentum_session(session, session_date, params, strategy_key)
    elif params.family == "micro_reversal_quality":
        trades = backtest_micro_reversal_quality_session(session, session_date, params, strategy_key)
    elif params.family == "momentum_bracket":
        trades = backtest_momentum_bracket_session(session, session_date, params, strategy_key)
    elif params.family == "rolling_breakout_scalp":
        trades = backtest_rolling_breakout_scalp_session(session, session_date, params, strategy_key)
    elif params.family == "range_compression_breakout":
        trades = backtest_range_compression_breakout_session(session, session_date, params, strategy_key)
    elif params.family == "vwap_reclaim_scalp":
        trades = backtest_vwap_reclaim_scalp_session(session, session_date, params, strategy_key)
    elif params.family == "barrier_momentum_composite":
        trades = backtest_barrier_momentum_composite_session(session, session_date, params, strategy_key)
    else:
        raise ValueError(f"Unsupported strategy family: {params.family}")

    if params.max_daily_floating_loss > 0.0:
        return apply_daily_floating_loss_cap(session, trades, params.max_daily_floating_loss)
    return trades


def backtest_opening_range_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    opening_end = RTH_START_MINUTE + params.opening_minutes
    opening_indices = session.minute < opening_end
    if not opening_indices.any():
        return []
    opening_high = float(session.high[opening_indices].max())
    opening_low = float(session.low[opening_indices].min())
    opening_width = opening_high - opening_low
    if not passes_opening_range_filter(session, opening_end, opening_width, params):
        return []
    start_minute = opening_end + params.signal_start_minutes

    broke_high = False
    broke_low = False
    trades: list[Trade] = []
    index = 0
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue
        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        if session.high[index] >= opening_high + params.buffer_points:
            broke_high = True
        if session.low[index] <= opening_low - params.buffer_points:
            broke_low = True

        long_signal = False
        short_signal = False
        if params.family == "orb_breakout":
            long_signal = session.close[index] >= opening_high + params.buffer_points
            short_signal = session.close[index] <= opening_low - params.buffer_points
        else:
            long_signal = broke_low and session.close[index] > opening_low and session.close[index] > session.open[index]
            short_signal = broke_high and session.close[index] < opening_high and session.close[index] < session.open[index]

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue
        entry_index = index + 1
        trade = create_managed_trade(session, session_date, params, strategy_key, entry_index, side, atr)
        trades.append(trade)
        if params.family == "orb_failed_break":
            if side == "short":
                broke_high = False
            else:
                broke_low = False
        index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_liquidity_sweep_reversal_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    opening_end = RTH_START_MINUTE + params.opening_minutes
    opening_indices = session.minute < opening_end
    if not opening_indices.any():
        return []
    opening_high = float(session.high[opening_indices].max())
    opening_low = float(session.low[opening_indices].min())
    start_minute = opening_end + params.signal_start_minutes

    trades: list[Trade] = []
    index = first_index_at_or_after(session, start_minute) or 0
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        swept_high = float(session.high[index]) >= opening_high + params.buffer_points
        swept_low = float(session.low[index]) <= opening_low - params.buffer_points
        short_signal = (
            swept_high
            and float(session.close[index]) < opening_high
            and float(session.close[index]) < float(session.open[index])
        )
        long_signal = (
            swept_low
            and float(session.close[index]) > opening_low
            and float(session.close[index]) > float(session.open[index])
        )
        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        entry_index = index + 1
        entry = float(session.open[entry_index])
        if side == "long":
            raw_stop_points = entry - (float(session.low[index]) - params.buffer_points)
        else:
            raw_stop_points = (float(session.high[index]) + params.buffer_points) - entry
        trade = create_bracket_trade_from_stop_points(
            session,
            session_date,
            params,
            strategy_key,
            entry_index,
            side,
            raw_stop_points,
        )
        if trade is None:
            index += 1
            continue
        trades.append(trade)
        index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_vwap_mean_reversion_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    index = 35
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue
        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        lower_band = float(session.vwap[index]) - params.dev_atr * atr
        upper_band = float(session.vwap[index]) + params.dev_atr * atr
        long_signal = (
            session.low[index] <= lower_band
            and session.close[index] > session.open[index]
            and session.close[index] > session.close[index - 1]
        )
        short_signal = (
            session.high[index] >= upper_band
            and session.close[index] < session.open[index]
            and session.close[index] < session.close[index - 1]
        )
        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue
        trade = create_managed_trade(session, session_date, params, strategy_key, index + 1, side, atr)
        trades.append(trade)
        index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_trend_pullback_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    index = max(35, params.momentum_lookback)
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue
        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue

        momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
        fast = float(session.ema[params.ema_fast][index])
        slow = float(session.ema[params.ema_slow][index])
        long_signal = (
            momentum >= params.momentum_threshold
            and fast >= slow
            and float(session.low[index]) <= fast
            and float(session.close[index]) > fast
            and float(session.close[index]) > float(session.open[index])
        )
        short_signal = (
            momentum <= -params.momentum_threshold
            and fast <= slow
            and float(session.high[index]) >= fast
            and float(session.close[index]) < fast
            and float(session.close[index]) < float(session.open[index])
        )
        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        trade = create_managed_trade(session, session_date, params, strategy_key, index + 1, side, atr)
        trades.append(trade)
        index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_fixed_horizon_momentum_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = params.momentum_lookback
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        exit_index = fixed_horizon_exit_index(session, entry_index, params.max_hold_minutes)
        if exit_index is None:
            index += 1
            continue
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
        if params.momentum_mode == "momentum":
            long_signal = momentum >= params.momentum_threshold
            short_signal = momentum <= -params.momentum_threshold
        elif params.momentum_mode == "reversal":
            long_signal = momentum <= -params.momentum_threshold
            short_signal = momentum >= params.momentum_threshold
        else:
            raise ValueError(f"Unsupported momentum mode: {params.momentum_mode}")

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        trades.append(create_fixed_horizon_trade(session, session_date, params, strategy_key, entry_index, exit_index, side))
        active_exit_indices.append(exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, exit_index, params.cooldown_minutes)
    return trades


def backtest_micro_reversal_quality_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = max(35, params.momentum_lookback)
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        exit_index = fixed_horizon_exit_index(session, entry_index, params.max_hold_minutes)
        if exit_index is None:
            index += 1
            continue
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
        if params.momentum_mode == "reversal":
            long_signal = momentum <= -params.momentum_threshold
            short_signal = momentum >= params.momentum_threshold
        elif params.momentum_mode == "momentum":
            long_signal = momentum >= params.momentum_threshold
            short_signal = momentum <= -params.momentum_threshold
        else:
            raise ValueError(f"Unsupported momentum mode: {params.momentum_mode}")

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None or not passes_micro_reversal_quality(session, index, side, params):
            index += 1
            continue

        trades.append(
            create_fixed_horizon_trade(
                session,
                session_date,
                params,
                strategy_key,
                entry_index,
                exit_index,
                side,
            )
        )
        active_exit_indices.append(exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, exit_index, params.cooldown_minutes)
    return trades


def backtest_momentum_bracket_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = params.momentum_lookback
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
        if params.momentum_mode == "momentum":
            long_signal = momentum >= params.momentum_threshold
            short_signal = momentum <= -params.momentum_threshold
        elif params.momentum_mode == "reversal":
            long_signal = momentum <= -params.momentum_threshold
            short_signal = momentum >= params.momentum_threshold
        else:
            raise ValueError(f"Unsupported momentum mode: {params.momentum_mode}")

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        trade = create_managed_trade(session, session_date, params, strategy_key, entry_index, side, atr)
        trades.append(trade)
        active_exit_indices.append(trade.exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_rolling_breakout_scalp_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = max(35, params.momentum_lookback)
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        lookback_start = max(0, index - params.momentum_lookback)
        prior_high = float(max(session.high[lookback_start:index]))
        prior_low = float(min(session.low[lookback_start:index]))
        current_open = float(session.open[index])
        current_close = float(session.close[index])
        if params.momentum_mode == "momentum":
            long_signal = (
                current_close >= prior_high + params.buffer_points
                and current_close > current_open
            )
            short_signal = (
                current_close <= prior_low - params.buffer_points
                and current_close < current_open
            )
        elif params.momentum_mode == "reversal":
            long_signal = (
                float(session.low[index]) <= prior_low - params.buffer_points
                and current_close > prior_low
                and current_close > current_open
            )
            short_signal = (
                float(session.high[index]) >= prior_high + params.buffer_points
                and current_close < prior_high
                and current_close < current_open
            )
        else:
            raise ValueError(f"Unsupported momentum mode: {params.momentum_mode}")

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        trade = create_managed_trade(session, session_date, params, strategy_key, entry_index, side, atr)
        trades.append(trade)
        active_exit_indices.append(trade.exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_range_compression_breakout_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = max(35, params.momentum_lookback)
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        lookback_start = max(0, index - params.momentum_lookback)
        prior_high = float(max(session.high[lookback_start:index]))
        prior_low = float(min(session.low[lookback_start:index]))
        prior_range = prior_high - prior_low
        if prior_range <= 0.0 or prior_range > params.dev_atr * atr:
            index += 1
            continue

        current_open = float(session.open[index])
        current_close = float(session.close[index])
        long_signal = current_close >= prior_high + params.buffer_points and current_close > current_open
        short_signal = current_close <= prior_low - params.buffer_points and current_close < current_open

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        trade = create_managed_trade(session, session_date, params, strategy_key, entry_index, side, atr)
        trades.append(trade)
        active_exit_indices.append(trade.exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_vwap_reclaim_scalp_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = 35
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        row_minute = int(session.minute[index])
        if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
            index += 1
            continue
        if not passes_event_context(session, index, params):
            index += 1
            continue

        entry_index = index + 1
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        atr = atr_value(session, index, params.atr_period)
        if not valid_atr(atr):
            index += 1
            continue
        reclaim_distance = max(params.buffer_points, params.dev_atr * atr)
        current_open = float(session.open[index])
        current_close = float(session.close[index])
        vwap = float(session.vwap[index])
        long_signal = (
            float(session.low[index]) <= vwap - reclaim_distance
            and current_close >= vwap
            and current_close > current_open
        )
        short_signal = (
            float(session.high[index]) >= vwap + reclaim_distance
            and current_close <= vwap
            and current_close < current_open
        )

        side = pick_side(session, index, params, long_signal, short_signal)
        if side is None:
            index += 1
            continue

        trade = create_managed_trade(session, session_date, params, strategy_key, entry_index, side, atr)
        trades.append(trade)
        active_exit_indices.append(trade.exit_index)
        if params.allow_overlap:
            index = next_overlapping_signal_index(session, index, params.cooldown_minutes)
        else:
            index = next_signal_index(session, trade.exit_index, params.cooldown_minutes)
    return trades


def backtest_barrier_momentum_composite_session(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
) -> list[Trade]:
    trades: list[Trade] = []
    active_exit_indices: list[int] = []
    index = max(35, params.momentum_lookback, params.branch_momentum_lookback)
    branch_params = replace(
        params,
        entry_start_minute=params.branch_entry_start_minute,
        entry_cutoff_minute=params.branch_entry_cutoff_minute,
        momentum_lookback=params.branch_momentum_lookback,
        momentum_threshold=params.branch_momentum_threshold,
        min_stop_points=params.branch_stop_points,
        max_stop_points=params.branch_stop_points,
        target_r=params.branch_target_r,
        max_hold_minutes=params.branch_hold_minutes,
    )
    while index < len(session) - 1 and len(trades) < params.max_trades_per_day:
        entry_index = index + 1
        active_exit_indices = [
            active_exit_index for active_exit_index in active_exit_indices if active_exit_index > entry_index
        ]
        if len(active_exit_indices) >= params.max_concurrent_positions:
            index += 1
            continue

        trade = None
        if composite_branch_signal(session, index, branch_params):
            atr = atr_value(session, index, branch_params.atr_period)
            if valid_atr(atr):
                trade = create_trade(
                    session,
                    session_date,
                    branch_params,
                    strategy_key,
                    entry_index,
                    "long",
                    atr,
                )
        elif composite_primary_signal(session, index, params):
            trade = create_trailing_trade(
                session,
                session_date,
                params,
                strategy_key,
                entry_index,
                "long",
            )

        if trade is None:
            index += 1
            continue
        trades.append(trade)
        active_exit_indices.append(trade.exit_index)
        index += 1
    return trades


def composite_branch_signal(session: SessionData, index: int, params: StrategyParams) -> bool:
    row_minute = int(session.minute[index])
    if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
        return False
    momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
    return momentum >= params.momentum_threshold


def composite_primary_signal(session: SessionData, index: int, params: StrategyParams) -> bool:
    row_minute = int(session.minute[index])
    if row_minute < params.entry_start_minute or row_minute >= params.entry_cutoff_minute:
        return False
    momentum = float(session.close[index] - session.close[index - params.momentum_lookback])
    if momentum < params.momentum_threshold:
        return False
    if opening_range_width(session, 30) < params.min_or_points:
        return False
    session_first_hour_move = first_hour_move(session)
    if session_first_hour_move < params.first_hour_move_min or session_first_hour_move > params.first_hour_move_max:
        return False
    if params.prev_move_lookback > 0:
        previous_index = max(0, index - params.prev_move_lookback)
        previous_move = float(session.close[index] - session.close[previous_index])
        if previous_move < params.prev_move_min or previous_move > params.prev_move_max:
            return False
    atr = atr_value(session, index, params.atr_period)
    return valid_atr(atr)


def opening_range_width(session: SessionData, opening_minutes: int) -> float:
    opening_end = RTH_START_MINUTE + opening_minutes
    end_index = first_index_at_or_after(session, opening_end)
    if end_index is None:
        end_index = min(len(session), opening_minutes)
    if end_index <= 0:
        return 0.0
    return float(max(session.high[:end_index]) - min(session.low[:end_index]))


def first_hour_move(session: SessionData) -> float:
    hour_index = first_index_at_or_after(session, RTH_START_MINUTE + 60)
    if hour_index is None:
        hour_index = min(len(session) - 1, 60)
    return float(session.close[hour_index] - session.open[0])


def passes_event_context(session: SessionData, index: int, params: StrategyParams) -> bool:
    context_or_active = (
        params.context_min_or_points > 0.0
        or params.context_max_or_points < 9999.0
        or params.context_min_or_atr > 0.0
        or params.context_max_or_atr < 999.0
    )
    if context_or_active:
        opening_end = RTH_START_MINUTE + params.context_opening_minutes
        opening_end_index = first_index_at_or_after(session, opening_end)
        if opening_end_index is None or index < opening_end_index:
            return False
        context_width = opening_range_width(session, params.context_opening_minutes)
        if context_width < params.context_min_or_points or context_width > params.context_max_or_points:
            return False
        if params.context_min_or_atr > 0.0 or params.context_max_or_atr < 999.0:
            atr = atr_value(session, opening_end_index, params.atr_period)
            if not valid_atr(atr):
                return False
            context_width_atr = context_width / atr
            if context_width_atr < params.context_min_or_atr or context_width_atr > params.context_max_or_atr:
                return False

    first_hour_active = params.first_hour_move_min > -999999.0 or params.first_hour_move_max < 999999.0
    if first_hour_active:
        hour_index = first_index_at_or_after(session, RTH_START_MINUTE + 60)
        if hour_index is None or index < hour_index:
            return False
        session_first_hour_move = first_hour_move(session)
        if session_first_hour_move < params.first_hour_move_min or session_first_hour_move > params.first_hour_move_max:
            return False

    if params.prev_move_lookback > 0:
        previous_index = max(0, index - params.prev_move_lookback)
        previous_move = float(session.close[index] - session.close[previous_index])
        if previous_move < params.prev_move_min or previous_move > params.prev_move_max:
            return False

    return True


def passes_micro_reversal_quality(
    session: SessionData,
    index: int,
    side: str,
    params: StrategyParams,
) -> bool:
    current_open = float(session.open[index])
    current_close = float(session.close[index])

    if params.require_reversal_close:
        if side == "long" and current_close <= current_open:
            return False
        if side == "short" and current_close >= current_open:
            return False

    body = optional_session_value(session.body, index)
    if params.min_body_points > 0.0 and (body is None or body < params.min_body_points):
        return False

    if params.min_volume_ratio > 0.0:
        volume_ratio = optional_session_value(session.volume_ratio_20, index)
        if volume_ratio is None or volume_ratio < params.min_volume_ratio:
            return False

    if side == "long":
        reversal_wick = optional_session_value(session.lower_wick, index)
    elif side == "short":
        reversal_wick = optional_session_value(session.upper_wick, index)
    else:
        raise ValueError(f"Unsupported trade side: {side}")

    if params.min_reversal_wick_points > 0.0 and (
        reversal_wick is None or reversal_wick < params.min_reversal_wick_points
    ):
        return False
    if params.min_reversal_wick_body_ratio > 0.0:
        if body is None or reversal_wick is None:
            return False
        if reversal_wick / max(body, 0.25) < params.min_reversal_wick_body_ratio:
            return False

    vwap = float(session.vwap[index])
    if params.min_vwap_excursion_points > 0.0:
        if side == "long" and float(session.low[index]) > vwap - params.min_vwap_excursion_points:
            return False
        if side == "short" and float(session.high[index]) < vwap + params.min_vwap_excursion_points:
            return False

    if params.max_close_vwap_distance_points < 999999.0:
        if abs(current_close - vwap) > params.max_close_vwap_distance_points:
            return False

    return True


def optional_session_value(values: Any, index: int) -> float | None:
    if values is None:
        return None
    value = float(values[index])
    if not math.isfinite(value):
        return None
    return value


def fixed_horizon_exit_index(session: SessionData, entry_index: int, hold_minutes: int) -> int | None:
    exit_minute = int(session.minute[entry_index]) + hold_minutes
    if exit_minute > FORCE_EXIT_MINUTE:
        return None
    return first_index_at_or_after(session, exit_minute)


def apply_daily_floating_loss_cap(
    session: SessionData,
    trades: list[Trade],
    max_daily_floating_loss: float,
) -> list[Trade]:
    if not trades or max_daily_floating_loss <= 0.0:
        return trades

    pending = sorted(trades, key=lambda trade: (trade.entry_index, trade.exit_index))
    completed: list[Trade] = []
    active: list[Trade] = []
    realized_net = 0.0
    pending_index = 0
    stop_trading = False

    for index in range(len(session)):
        still_active: list[Trade] = []
        for trade in active:
            if trade.exit_index < index:
                completed.append(trade)
                realized_net += trade.net_pnl
            else:
                still_active.append(trade)
        active = still_active

        if realized_net <= -max_daily_floating_loss:
            stop_trading = True

        if not stop_trading:
            while pending_index < len(pending) and pending[pending_index].entry_index == index:
                active.append(pending[pending_index])
                pending_index += 1

        cap_price = daily_loss_cap_exit_price(
            session,
            index,
            active,
            realized_net,
            max_daily_floating_loss,
        )
        if cap_price is not None:
            for trade in active:
                capped_trade = replace_trade_exit(
                    trade,
                    session,
                    index,
                    cap_price,
                    "daily_loss_stop",
                )
                completed.append(capped_trade)
                realized_net += capped_trade.net_pnl
            active = []
            stop_trading = True
            break

        still_active = []
        for trade in active:
            if trade.exit_index <= index:
                completed.append(trade)
                realized_net += trade.net_pnl
            else:
                still_active.append(trade)
        active = still_active

        if stop_trading:
            break

    if not stop_trading:
        for trade in active:
            completed.append(trade)

    return sorted(completed, key=lambda trade: (trade.entry_index, trade.exit_index, trade.entry_time))


def daily_loss_cap_exit_price(
    session: SessionData,
    index: int,
    active: list[Trade],
    realized_net: float,
    max_daily_floating_loss: float,
) -> float | None:
    if not active:
        return None

    net_contracts = 0
    signed_entry_sum = 0.0
    for trade in active:
        if trade.side == "long":
            net_contracts += 1
            signed_entry_sum += trade.entry
        elif trade.side == "short":
            net_contracts -= 1
            signed_entry_sum -= trade.entry
        else:
            raise ValueError(f"Unsupported trade side: {trade.side}")

    contract_count = len(active)
    commission_sum = COMMISSION_PER_SIDE * 2 * contract_count
    if net_contracts == 0:
        current_price = float(session.close[index])
        open_net = -POINT_VALUE * signed_entry_sum - commission_sum
        if realized_net + open_net <= -max_daily_floating_loss:
            return current_price
        return None

    cap_price = (
        -max_daily_floating_loss
        - realized_net
        + POINT_VALUE * signed_entry_sum
        + commission_sum
    ) / (POINT_VALUE * net_contracts)
    if net_contracts > 0 and float(session.low[index]) <= cap_price:
        return cap_price
    if net_contracts < 0 and float(session.high[index]) >= cap_price:
        return cap_price
    return None


def next_overlapping_signal_index(session: SessionData, signal_index: int, cooldown_minutes: int) -> int:
    if cooldown_minutes <= 0:
        return signal_index + 1
    next_minute = int(session.minute[signal_index]) + cooldown_minutes
    index = first_index_at_or_after(session, next_minute)
    if index is None:
        return len(session)
    return max(signal_index + 1, index)


def next_signal_index(session: SessionData, exit_index: int, cooldown_minutes: int) -> int:
    if cooldown_minutes <= 0:
        return exit_index + 1
    next_minute = int(session.minute[exit_index]) + cooldown_minutes
    index = first_index_at_or_after(session, next_minute)
    if index is None:
        return len(session)
    return max(exit_index + 1, index)


def passes_opening_range_filter(
    session: SessionData,
    opening_end: int,
    opening_width: float,
    params: StrategyParams,
) -> bool:
    if opening_width < params.min_or_points or opening_width > params.max_or_points:
        return False
    if params.min_or_atr <= 0.0 and params.max_or_atr >= 999.0:
        return True

    reference_index = first_index_at_or_after(session, opening_end)
    if reference_index is None:
        return False
    atr = atr_value(session, reference_index, params.atr_period)
    if not valid_atr(atr):
        return False
    opening_width_atr = opening_width / atr
    return params.min_or_atr <= opening_width_atr <= params.max_or_atr


def first_index_at_or_after(session: SessionData, minute: int) -> int | None:
    indices = session.minute >= minute
    if not indices.any():
        return None
    return int(indices.argmax())


def pick_side(session: SessionData, index: int, params: StrategyParams, long_signal: bool, short_signal: bool) -> str | None:
    if params.vwap_filter:
        long_signal = long_signal and session.close[index] >= session.vwap[index]
        short_signal = short_signal and session.close[index] <= session.vwap[index]
    if params.ema_filter:
        fast = session.ema[params.ema_fast][index]
        slow = session.ema[params.ema_slow][index]
        long_signal = long_signal and fast >= slow
        short_signal = short_signal and fast <= slow
    if params.side_mode == "long":
        return "long" if long_signal else None
    if params.side_mode == "short":
        return "short" if short_signal else None
    if long_signal and not short_signal:
        return "long"
    if short_signal and not long_signal:
        return "short"
    return None


def create_managed_trade(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    side: str,
    atr: float,
) -> Trade:
    if params.trail_trigger_points > 0.0 and params.trail_distance_points > 0.0:
        return create_trailing_trade(session, session_date, params, strategy_key, entry_index, side)
    return create_trade(session, session_date, params, strategy_key, entry_index, side, atr)


def create_trade(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    side: str,
    atr: float,
) -> Trade:
    entry = float(session.open[entry_index])
    stop_points = min(max(params.atr_mult * atr, params.min_stop_points), params.max_stop_points)
    stop_points = round_to_tick(stop_points)
    if side == "long":
        stop = round_to_tick(entry - stop_points)
        target = round_to_tick(entry + stop_points * params.target_r)
    else:
        stop = round_to_tick(entry + stop_points)
        target = round_to_tick(entry - stop_points * params.target_r)
    return simulate_exit(session, session_date, params, strategy_key, entry_index, side, entry, stop, target)


def create_bracket_trade_from_stop_points(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    side: str,
    raw_stop_points: float,
) -> Trade | None:
    if raw_stop_points <= 0.0 or raw_stop_points > params.max_stop_points:
        return None
    stop_points = min(max(raw_stop_points, params.min_stop_points), params.max_stop_points)
    stop_points = round_to_tick(stop_points)
    entry = float(session.open[entry_index])
    if side == "long":
        stop = round_to_tick(entry - stop_points)
        target = round_to_tick(entry + stop_points * params.target_r)
    else:
        stop = round_to_tick(entry + stop_points)
        target = round_to_tick(entry - stop_points * params.target_r)
    return simulate_exit(session, session_date, params, strategy_key, entry_index, side, entry, stop, target)


def create_fixed_horizon_trade(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    exit_index: int,
    side: str,
) -> Trade:
    entry = float(session.open[entry_index])
    exit_price = float(session.close[exit_index])
    signed_points = exit_price - entry if side == "long" else entry - exit_price
    gross = signed_points * POINT_VALUE
    commission = COMMISSION_PER_SIDE * 2
    net = gross - commission
    return Trade(
        strategy_key=strategy_key,
        family=params.family,
        session_date=session_date,
        entry_index=entry_index,
        exit_index=exit_index,
        side=side,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=entry,
        exit=exit_price,
        stop=entry,
        target=entry,
        points=signed_points,
        gross_pnl=gross,
        commission=commission,
        net_pnl=net,
        outcome="fixed_horizon",
        hold_minutes=max(0, exit_index - entry_index),
    )


def create_trailing_trade(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    side: str,
) -> Trade:
    entry = float(session.open[entry_index])
    stop_points = round_to_tick(params.min_stop_points)
    if side == "long":
        stop = round_to_tick(entry - stop_points)
        target = round_to_tick(entry + stop_points * params.target_r)
    elif side == "short":
        stop = round_to_tick(entry + stop_points)
        target = round_to_tick(entry - stop_points * params.target_r)
    else:
        raise ValueError(f"Unsupported trade side: {side}")
    active_stop = stop
    high_water = entry
    low_water = entry
    max_exit_index = min(len(session) - 1, entry_index + params.max_hold_minutes)

    for index in range(entry_index, max_exit_index + 1):
        if int(session.minute[index]) >= FORCE_EXIT_MINUTE:
            return make_trade_with_exit(
                session,
                session_date,
                params,
                strategy_key,
                entry_index,
                index,
                side,
                entry,
                float(session.close[index]),
                stop,
                target,
                "force_exit",
            )
        if side == "long":
            high_water = max(high_water, float(session.high[index]))
            if high_water - entry >= params.trail_trigger_points:
                active_stop = max(
                    active_stop,
                    round_to_tick(entry + params.trail_lock_points),
                    round_to_tick(high_water - params.trail_distance_points),
                )
            stop_hit = float(session.low[index]) <= active_stop
            target_hit = float(session.high[index]) >= target
        else:
            low_water = min(low_water, float(session.low[index]))
            if entry - low_water >= params.trail_trigger_points:
                active_stop = min(
                    active_stop,
                    round_to_tick(entry - params.trail_lock_points),
                    round_to_tick(low_water + params.trail_distance_points),
                )
            stop_hit = float(session.high[index]) >= active_stop
            target_hit = float(session.low[index]) <= target
        if stop_hit:
            if side == "long":
                outcome = "trail_stop" if active_stop > stop else "stop"
            else:
                outcome = "trail_stop" if active_stop < stop else "stop"
            return make_trade_with_exit(
                session,
                session_date,
                params,
                strategy_key,
                entry_index,
                index,
                side,
                entry,
                active_stop,
                stop,
                target,
                outcome,
            )
        if target_hit:
            return make_trade_with_exit(
                session,
                session_date,
                params,
                strategy_key,
                entry_index,
                index,
                side,
                entry,
                target,
                stop,
                target,
                "target",
            )

    return make_trade_with_exit(
        session,
        session_date,
        params,
        strategy_key,
        entry_index,
        max_exit_index,
        side,
        entry,
        float(session.close[max_exit_index]),
        stop,
        target,
        "time_exit",
    )


def make_trade_with_exit(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    exit_index: int,
    side: str,
    entry: float,
    exit_price: float,
    stop: float,
    target: float,
    outcome: str,
) -> Trade:
    signed_points = exit_price - entry if side == "long" else entry - exit_price
    gross = signed_points * POINT_VALUE
    commission = COMMISSION_PER_SIDE * 2
    net = gross - commission
    return Trade(
        strategy_key=strategy_key,
        family=params.family,
        session_date=session_date,
        entry_index=entry_index,
        exit_index=exit_index,
        side=side,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=entry,
        exit=round(exit_price, 10),
        stop=stop,
        target=target,
        points=round(signed_points, 10),
        gross_pnl=round(gross, 10),
        commission=commission,
        net_pnl=round(net, 10),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def replace_trade_exit(
    trade: Trade,
    session: SessionData,
    exit_index: int,
    exit_price: float,
    outcome: str,
) -> Trade:
    signed_points = exit_price - trade.entry if trade.side == "long" else trade.entry - exit_price
    gross = signed_points * POINT_VALUE
    commission = COMMISSION_PER_SIDE * 2
    net = gross - commission
    return replace(
        trade,
        exit_index=exit_index,
        exit_time=session.timestamp[exit_index],
        exit=round(exit_price, 10),
        points=round(signed_points, 10),
        gross_pnl=round(gross, 10),
        commission=commission,
        net_pnl=round(net, 10),
        outcome=outcome,
        hold_minutes=max(0, exit_index - trade.entry_index),
    )


def simulate_exit(
    session: SessionData,
    session_date: str,
    params: StrategyParams,
    strategy_key: str,
    entry_index: int,
    side: str,
    entry: float,
    stop: float,
    target: float,
) -> Trade:
    max_exit_index = min(len(session) - 1, entry_index + params.max_hold_minutes)
    exit_price = float(session.close[max_exit_index])
    exit_index = max_exit_index
    outcome = "time_exit"
    for index in range(entry_index, max_exit_index + 1):
        if int(session.minute[index]) >= FORCE_EXIT_MINUTE:
            exit_price = float(session.close[index])
            exit_index = index
            outcome = "force_exit"
            break
        if side == "long":
            stop_hit = session.low[index] <= stop
            target_hit = session.high[index] >= target
            if stop_hit and target_hit:
                exit_price = stop
                exit_index = index
                outcome = "ambiguous_stop"
                break
            if stop_hit:
                exit_price = stop
                exit_index = index
                outcome = "stop"
                break
            if target_hit:
                exit_price = target
                exit_index = index
                outcome = "target"
                break
        else:
            stop_hit = session.high[index] >= stop
            target_hit = session.low[index] <= target
            if stop_hit and target_hit:
                exit_price = stop
                exit_index = index
                outcome = "ambiguous_stop"
                break
            if stop_hit:
                exit_price = stop
                exit_index = index
                outcome = "stop"
                break
            if target_hit:
                exit_price = target
                exit_index = index
                outcome = "target"
                break
    signed_points = exit_price - entry if side == "long" else entry - exit_price
    gross = signed_points * POINT_VALUE
    commission = COMMISSION_PER_SIDE * 2
    net = gross - commission
    entry_time = session.timestamp[entry_index]
    exit_time = session.timestamp[exit_index]
    hold_minutes = max(0, exit_index - entry_index)
    return Trade(
        strategy_key=strategy_key,
        family=params.family,
        session_date=session_date,
        entry_index=entry_index,
        exit_index=exit_index,
        side=side,
        entry_time=entry_time,
        exit_time=exit_time,
        entry=entry,
        exit=exit_price,
        stop=stop,
        target=target,
        points=signed_points,
        gross_pnl=gross,
        commission=commission,
        net_pnl=net,
        outcome=outcome,
        hold_minutes=hold_minutes,
    )


def summarize_trades(trades: list[Trade]) -> dict[str, Any]:
    if not trades:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_net_pnl": 0.0,
            "avg_win_net_pnl": 0.0,
            "avg_loss_net_pnl": 0.0,
            "payoff_ratio": 0.0,
            "avg_trade_rr": 0.0,
            "min_trade_rr": 0.0,
            "total_net_pnl": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "avg_hold_minutes": 0.0,
        }
    pnls = [trade.net_pnl for trade in trades]
    wins = [pnl for pnl in pnls if pnl > 0]
    losses = [pnl for pnl in pnls if pnl <= 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    avg_win = gross_win / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    if wins and losses:
        payoff_ratio = avg_win / abs(avg_loss)
    elif wins:
        payoff_ratio = float("inf")
    else:
        payoff_ratio = 0.0
    trade_rrs = [trade_risk_reward_ratio(trade) for trade in trades]
    return {
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(trades), 4),
        "avg_net_pnl": round(sum(pnls) / len(pnls), 4),
        "avg_win_net_pnl": round(avg_win, 4),
        "avg_loss_net_pnl": round(avg_loss, 4),
        "payoff_ratio": round(payoff_ratio, 4),
        "avg_trade_rr": round(sum(trade_rrs) / len(trade_rrs), 4),
        "min_trade_rr": round(min(trade_rrs), 4),
        "median_net_pnl": round(float(pd.Series(pnls).median()), 4),
        "total_net_pnl": round(sum(pnls), 2),
        "profit_factor": round(gross_win / gross_loss, 4) if gross_loss > 0 else float("inf"),
        "max_drawdown": round(max_drawdown(pnls), 2),
        "avg_hold_minutes": round(sum(trade.hold_minutes for trade in trades) / len(trades), 2),
        "target_rate": round(sum(1 for trade in trades if trade.outcome == "target") / len(trades), 4),
        "stop_rate": round(
            sum(1 for trade in trades if trade.outcome in {"stop", "ambiguous_stop"}) / len(trades),
            4,
        ),
    }


def trade_risk_reward_ratio(trade: Trade) -> float:
    risk = abs(float(trade.entry) - float(trade.stop))
    reward = abs(float(trade.target) - float(trade.entry))
    if risk <= 0.0 or reward <= 0.0:
        return 0.0
    return reward / risk


def max_drawdown(pnls: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for pnl in pnls:
        equity += pnl
        peak = max(peak, equity)
        drawdown = min(drawdown, equity - peak)
    return drawdown


def atr_value(session: SessionData, index: int, period: int) -> float:
    value = session.atr[period][index]
    if pd.isna(value):
        return float(session.tr[index])
    return float(value)


def valid_atr(value: float) -> bool:
    return math.isfinite(value) and value > 0


def round_to_tick(value: float, tick_size: float = 0.25) -> float:
    return round(round(value / tick_size) * tick_size, 10)


def write_candidate_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "rank",
        "family",
        "side_mode",
        "validation_trades",
        "validation_win_rate",
        "validation_avg_net_pnl",
        "validation_payoff_ratio",
        "validation_min_trade_rr",
        "validation_total_net_pnl",
        "validation_profit_factor",
        "validation_max_drawdown",
        "train_trades",
        "train_win_rate",
        "train_avg_net_pnl",
        "train_payoff_ratio",
        "train_min_trade_rr",
        "all_trades",
        "all_win_rate",
        "all_avg_net_pnl",
        "all_payoff_ratio",
        "all_min_trade_rr",
        "all_avg_trade_rr",
        "all_avg_win_net_pnl",
        "all_avg_loss_net_pnl",
        "all_total_net_pnl",
        "all_profit_factor",
        "strategy_key",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": index,
                    "family": row["family"],
                    "side_mode": row["side_mode"],
                    "validation_trades": row["validation"]["trades"],
                    "validation_win_rate": row["validation"]["win_rate"],
                    "validation_avg_net_pnl": row["validation"]["avg_net_pnl"],
                    "validation_payoff_ratio": row["validation"]["payoff_ratio"],
                    "validation_min_trade_rr": row["validation"]["min_trade_rr"],
                    "validation_total_net_pnl": row["validation"]["total_net_pnl"],
                    "validation_profit_factor": row["validation"]["profit_factor"],
                    "validation_max_drawdown": row["validation"]["max_drawdown"],
                    "train_trades": row["train"]["trades"],
                    "train_win_rate": row["train"]["win_rate"],
                    "train_avg_net_pnl": row["train"]["avg_net_pnl"],
                    "train_payoff_ratio": row["train"]["payoff_ratio"],
                    "train_min_trade_rr": row["train"]["min_trade_rr"],
                    "all_trades": row["all"]["trades"],
                    "all_win_rate": row["all"]["win_rate"],
                    "all_avg_net_pnl": row["all"]["avg_net_pnl"],
                    "all_payoff_ratio": row["all"]["payoff_ratio"],
                    "all_min_trade_rr": row["all"]["min_trade_rr"],
                    "all_avg_trade_rr": row["all"]["avg_trade_rr"],
                    "all_avg_win_net_pnl": row["all"]["avg_win_net_pnl"],
                    "all_avg_loss_net_pnl": row["all"]["avg_loss_net_pnl"],
                    "all_total_net_pnl": row["all"]["total_net_pnl"],
                    "all_profit_factor": row["all"]["profit_factor"],
                    "strategy_key": row["strategy_key"],
                }
            )


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "rank",
        "family",
        "side_mode",
        "validation_trades",
        "validation_win_rate",
        "validation_avg_net_pnl",
        "validation_payoff_ratio",
        "validation_min_trade_rr",
        "validation_total_net_pnl",
        "validation_profit_factor",
        "train_trades",
        "train_win_rate",
        "train_avg_net_pnl",
        "train_payoff_ratio",
        "train_min_trade_rr",
        "train_total_net_pnl",
        "all_trades",
        "all_win_rate",
        "all_avg_net_pnl",
        "all_payoff_ratio",
        "all_min_trade_rr",
        "all_avg_trade_rr",
        "all_avg_win_net_pnl",
        "all_avg_loss_net_pnl",
        "all_total_net_pnl",
        "all_profit_factor",
        "strategy_key",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": index,
                    "family": row["family"],
                    "side_mode": row["side_mode"],
                    "validation_trades": row["validation"]["trades"],
                    "validation_win_rate": row["validation"]["win_rate"],
                    "validation_avg_net_pnl": row["validation"]["avg_net_pnl"],
                    "validation_payoff_ratio": row["validation"]["payoff_ratio"],
                    "validation_min_trade_rr": row["validation"]["min_trade_rr"],
                    "validation_total_net_pnl": row["validation"]["total_net_pnl"],
                    "validation_profit_factor": row["validation"]["profit_factor"],
                    "train_trades": row["train"]["trades"],
                    "train_win_rate": row["train"]["win_rate"],
                    "train_avg_net_pnl": row["train"]["avg_net_pnl"],
                    "train_payoff_ratio": row["train"]["payoff_ratio"],
                    "train_min_trade_rr": row["train"]["min_trade_rr"],
                    "train_total_net_pnl": row["train"]["total_net_pnl"],
                    "all_trades": row["all"]["trades"],
                    "all_win_rate": row["all"]["win_rate"],
                    "all_avg_net_pnl": row["all"]["avg_net_pnl"],
                    "all_payoff_ratio": row["all"]["payoff_ratio"],
                    "all_min_trade_rr": row["all"]["min_trade_rr"],
                    "all_avg_trade_rr": row["all"]["avg_trade_rr"],
                    "all_avg_win_net_pnl": row["all"]["avg_win_net_pnl"],
                    "all_avg_loss_net_pnl": row["all"]["avg_loss_net_pnl"],
                    "all_total_net_pnl": row["all"]["total_net_pnl"],
                    "all_profit_factor": row["all"]["profit_factor"],
                    "strategy_key": row["strategy_key"],
                }
            )


def write_trades_csv(path: Path, trades: list[Trade]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(trades[0]).keys()) if trades else [])
        if trades:
            writer.writeheader()
            for trade in trades:
                writer.writerow(asdict(trade))
