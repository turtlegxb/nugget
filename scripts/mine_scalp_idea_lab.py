from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nugget.strategy_research import (  # noqa: E402
    COMMISSION_PER_SIDE,
    ENTRY_CUTOFF_MINUTE,
    POINT_VALUE,
    RTH_START_MINUTE,
    Trade,
    load_rth_sessions,
    summarize_trades,
    write_trades_csv,
)
from mine_scalp_motifs import daily_pnl, positive_day_contribution, split_sessions_by_date  # noqa: E402
from stress_scalp_execution import backtest_execution_scenario, scenario_row  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_idea_lab"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine expanded MNQ scalp ideas with direct repriced execution stress."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--reuse-signals", action="store_true")
    parser.add_argument("--top-base", type=int, default=350)
    parser.add_argument("--min-raw-signals", type=int, default=40)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=8)
    parser.add_argument("--slippage-ticks-per-side", type=int, default=1)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = args.out_dir / "mnq_scalp_idea_signals.csv"
    if args.reuse_signals and signals_path.exists():
        signals = pd.read_csv(signals_path)
    else:
        signals = build_signals(sessions)
        signals.to_csv(signals_path, index=False)

    raw_rows = build_raw_base_rows(signals, split_date, recent_start, args.min_raw_signals)
    raw_rows.sort(key=raw_sort_key, reverse=True)
    raw_path = args.out_dir / "mnq_scalp_idea_raw_bases.csv"
    write_rows(raw_path, raw_rows)

    base_rows = select_base_rows(raw_rows, args.top_base)
    bracket_params = bracket_param_grid(
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )
    baseline_scenario = {
        "name": "baseline",
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    }
    stress_scenario = {
        "name": f"{args.slippage_ticks_per_side}tick_repriced",
        "slippage_ticks_per_side": args.slippage_ticks_per_side,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    }

    rows: list[dict[str, Any]] = []
    total_tests = len(base_rows) * len(bracket_params)
    test_count = 0
    grouped_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for base_row in base_rows:
        selected = apply_base_filter(signals, base_row)
        if len(selected) < args.min_raw_signals:
            continue
        grouped = group_signals(selected)
        grouped_cache[base_row["base_key"]] = grouped
        for params in bracket_params:
            test_count += 1
            if test_count == 1 or test_count % 1000 == 0:
                print(f"idea-lab bracket {test_count}/{total_tests}", flush=True)
            candidate = {**base_row, **params}
            candidate["filter_key"] = make_candidate_key(base_row, params)
            baseline_trades = backtest_execution_scenario(
                grouped,
                sessions,
                candidate,
                baseline_scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
            )
            stress_trades = backtest_execution_scenario(
                grouped,
                sessions,
                candidate,
                stress_scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
            )
            baseline_metrics = scenario_row(
                baseline_scenario,
                baseline_trades,
                split_date,
                recent_start,
            )
            stress_metrics = scenario_row(
                stress_scenario,
                stress_trades,
                split_date,
                recent_start,
            )
            if baseline_metrics["all_trades"] < 20 and stress_metrics["all_trades"] < 20:
                continue
            rows.append(
                combined_row(
                    candidate,
                    baseline_metrics,
                    stress_metrics,
                    stress_trades,
                    args,
                )
            )

    rows.sort(key=idea_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_scalp_idea_candidates.csv"
    write_rows(candidates_path, rows)

    best_trades_path = args.out_dir / "mnq_scalp_idea_best_stress_trades.csv"
    if rows:
        top = rows[0]
        grouped = grouped_cache.get(top["base_key"])
        if grouped is None:
            grouped = group_signals(apply_base_filter(signals, top))
        best_trades = backtest_execution_scenario(
            grouped,
            sessions,
            top,
            stress_scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
        )
        write_trades_csv(best_trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "split_date": split_date,
        "signals": len(signals),
        "raw_bases": len(raw_rows),
        "selected_bases": len(base_rows),
        "bracket_params": len(bracket_params),
        "tested_combinations": total_tests,
        "candidate_rows": len(rows),
        "stress_formal_passes": sum(1 for row in rows if row["stress_passes_target"]),
        "stress_formal_recent_positive_passes": sum(
            1
            for row in rows
            if row["stress_passes_target"] and row["stress_recent_total_net_pnl"] > 0
        ),
        "stress_300_plus_rows": sum(1 for row in rows if row["stress_all_trades"] >= 300),
        "stress_300_plus_win60_rows": sum(
            1 for row in rows if row["stress_all_trades"] >= 300 and row["stress_all_win_rate"] >= 0.60
        ),
        "stress_300_plus_positive_rows": sum(
            1
            for row in rows
            if row["stress_all_trades"] >= 300 and row["stress_all_avg_net_pnl"] > 0
        ),
        "stress_300_plus_win60_positive_rows": sum(
            1
            for row in rows
            if row["stress_all_trades"] >= 300
            and row["stress_all_win_rate"] >= 0.60
            and row["stress_all_avg_net_pnl"] > 0
        ),
        "target": {
            "min_raw_signals": args.min_raw_signals,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "max_stop_points": args.max_stop_points,
            "max_hold_minutes": args.max_hold_minutes,
            "slippage_ticks_per_side": args.slippage_ticks_per_side,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "setup_counts": dict(Counter(str(row["motif"]) for row in rows)),
        "top_candidates": rows[:20],
        "output_files": {
            "signals": str(signals_path),
            "raw_bases": str(raw_path),
            "candidates": str(candidates_path),
            "best_stress_trades": str(best_trades_path),
            "report": str(args.out_dir / "mnq_scalp_idea_lab_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_scalp_idea_lab_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_scalp_idea_lab_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def build_signals(sessions: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for session_date, session in sessions.items():
        or_high, or_low, opening_range_30 = opening_range_stats(session, 30)
        first_hour = first_hour_move(session)
        for index in range(3, len(session) - 2):
            minute = int(session.minute[index])
            if minute < RTH_START_MINUTE + 5 or minute >= ENTRY_CUTOFF_MINUTE:
                continue
            add_failed_micro_breakout(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_compression_breakout(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_opening_drive_pullback(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_or_breakout_impulse(
                rows,
                seen,
                session_date,
                session,
                index,
                or_high,
                or_low,
                opening_range_30,
                first_hour,
            )
            add_vwap_reject_trend(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_vwap_reclaim(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_ema_pullback_continuation(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_liquidity_sweep_reclaim(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_inside_bar_breakout(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_micro_momentum_burst(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_or_retest_continuation(
                rows,
                seen,
                session_date,
                session,
                index,
                or_high,
                or_low,
                opening_range_30,
                first_hour,
            )
            add_exhaustion_snapback(rows, seen, session_date, session, index, opening_range_30, first_hour)
            add_two_bar_reversal(rows, seen, session_date, session, index, opening_range_30, first_hour)
    return pd.DataFrame(rows)


def add_failed_micro_breakout(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    for lookback, buffer_points in product((5, 10, 20), (0.0, 2.0, 4.0, 8.0)):
        if index < lookback:
            continue
        prior_high = max_value(session.high, index - lookback, index)
        prior_low = min_value(session.low, index - lookback, index)
        if (
            float(session.high[index]) >= prior_high + buffer_points
            and current_close < prior_high
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "failed_micro_breakout",
                "short",
                f"lb{lookback}_buf{buffer_points:g}",
                session_date,
                session,
                index,
                lookback,
                buffer_points,
                opening_range_30,
                first_hour,
            )
        if (
            float(session.low[index]) <= prior_low - buffer_points
            and current_close > prior_low
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "failed_micro_breakout",
                "long",
                f"lb{lookback}_buf{buffer_points:g}",
                session_date,
                session,
                index,
                lookback,
                buffer_points,
                opening_range_30,
                first_hour,
            )


def add_compression_breakout(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    volume_ratio = safe_value(session.volume_ratio_20, index)
    if volume_ratio < 0.8:
        return
    for lookback, max_range_points, break_points in product(
        (8, 12, 20),
        (8.0, 12.0, 16.0, 24.0, 32.0),
        (0.0, 2.0, 4.0),
    ):
        if index < lookback:
            continue
        prior_high = max_value(session.high, index - lookback, index)
        prior_low = min_value(session.low, index - lookback, index)
        prior_range = prior_high - prior_low
        if prior_range > max_range_points:
            continue
        if current_close >= prior_high + break_points and current_close >= current_open:
            add_signal(
                rows,
                seen,
                "compression_breakout",
                "long",
                f"lb{lookback}_rng{max_range_points:g}_br{break_points:g}",
                session_date,
                session,
                index,
                lookback,
                max_range_points,
                opening_range_30,
                first_hour,
            )
        if current_close <= prior_low - break_points and current_close <= current_open:
            add_signal(
                rows,
                seen,
                "compression_breakout",
                "short",
                f"lb{lookback}_rng{max_range_points:g}_br{break_points:g}",
                session_date,
                session,
                index,
                lookback,
                max_range_points,
                opening_range_30,
                first_hour,
            )


def add_opening_drive_pullback(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    minute = int(session.minute[index])
    if minute >= RTH_START_MINUTE + 90:
        return
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    open_price = session_open_price(session)
    ema9 = float(session.ema[9][index])
    ema21 = float(session.ema[21][index])
    vwap = float(session.vwap[index])
    move_to_signal = current_close - open_price
    for drive_points, touch_points in product((16.0, 24.0, 36.0, 48.0, 64.0), (0.0, 2.0, 4.0, 8.0)):
        if (
            move_to_signal >= drive_points
            and ema9 >= ema21
            and float(session.low[index]) <= max(ema9, vwap) + touch_points
            and current_close >= max(ema9, vwap)
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "opening_drive_pullback",
                "long",
                f"drive{drive_points:g}_touch{touch_points:g}",
                session_date,
                session,
                index,
                0,
                drive_points,
                opening_range_30,
                first_hour,
            )
        if (
            move_to_signal <= -drive_points
            and ema9 <= ema21
            and float(session.high[index]) >= min(ema9, vwap) - touch_points
            and current_close <= min(ema9, vwap)
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "opening_drive_pullback",
                "short",
                f"drive{drive_points:g}_touch{touch_points:g}",
                session_date,
                session,
                index,
                0,
                drive_points,
                opening_range_30,
                first_hour,
            )


def add_or_breakout_impulse(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    or_high: float,
    or_low: float,
    opening_range_30: float,
    first_hour: float,
) -> None:
    if index < 1 or int(session.minute[index]) < RTH_START_MINUTE + 30:
        return
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    previous_close = float(session.close[index - 1])
    body = safe_value(session.body, index)
    volume_ratio = safe_value(session.volume_ratio_20, index)
    if volume_ratio < 0.8:
        return
    for buffer_points, min_body in product((0.0, 2.0, 4.0, 8.0, 12.0), (0.0, 4.0, 8.0)):
        if body < min_body:
            continue
        upper_trigger = or_high + buffer_points
        lower_trigger = or_low - buffer_points
        if previous_close <= upper_trigger and current_close > upper_trigger and current_close >= current_open:
            add_signal(
                rows,
                seen,
                "or_breakout_impulse",
                "long",
                f"buf{buffer_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                30,
                buffer_points,
                opening_range_30,
                first_hour,
            )
        if previous_close >= lower_trigger and current_close < lower_trigger and current_close <= current_open:
            add_signal(
                rows,
                seen,
                "or_breakout_impulse",
                "short",
                f"buf{buffer_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                30,
                buffer_points,
                opening_range_30,
                first_hour,
            )


def add_vwap_reject_trend(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    vwap = float(session.vwap[index])
    ema13 = float(session.ema[13][index])
    ema34 = float(session.ema[34][index])
    ema9 = float(session.ema[9][index])
    for touch_points, min_trend_points in product((0.0, 2.0, 4.0, 8.0), (0.0, 4.0, 8.0, 16.0)):
        if (
            ema13 >= ema34 + min_trend_points
            and float(session.low[index]) <= vwap + touch_points
            and current_close >= max(vwap, ema9)
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "vwap_reject_trend",
                "long",
                f"touch{touch_points:g}_trend{min_trend_points:g}",
                session_date,
                session,
                index,
                0,
                touch_points,
                opening_range_30,
                first_hour,
            )
        if (
            ema13 <= ema34 - min_trend_points
            and float(session.high[index]) >= vwap - touch_points
            and current_close <= min(vwap, ema9)
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "vwap_reject_trend",
                "short",
                f"touch{touch_points:g}_trend{min_trend_points:g}",
                session_date,
                session,
                index,
                0,
                touch_points,
                opening_range_30,
                first_hour,
            )


def add_vwap_reclaim(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    if index < 1:
        return
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    previous_close = float(session.close[index - 1])
    previous_vwap = float(session.vwap[index - 1])
    current_vwap = float(session.vwap[index])
    for excursion_points, min_body in product((8.0, 12.0, 16.0, 24.0, 32.0), (0.0, 4.0, 8.0)):
        if safe_value(session.body, index) < min_body:
            continue
        if (
            previous_close <= previous_vwap - excursion_points
            and current_close >= current_vwap
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "vwap_reclaim",
                "long",
                f"exc{excursion_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                1,
                excursion_points,
                opening_range_30,
                first_hour,
            )
        if (
            previous_close >= previous_vwap + excursion_points
            and current_close <= current_vwap
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "vwap_reclaim",
                "short",
                f"exc{excursion_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                1,
                excursion_points,
                opening_range_30,
                first_hour,
            )


def add_ema_pullback_continuation(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    ema9 = float(session.ema[9][index])
    ema21 = float(session.ema[21][index])
    ema34 = float(session.ema[34][index])
    for touch_points, min_trend_points in product((0.0, 2.0, 4.0, 8.0), (0.0, 4.0, 8.0, 16.0)):
        trend_up = ema9 >= ema21 >= ema34 and ema9 - ema34 >= min_trend_points
        trend_down = ema9 <= ema21 <= ema34 and ema34 - ema9 >= min_trend_points
        if (
            trend_up
            and float(session.low[index]) <= ema21 + touch_points
            and current_close >= ema9
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "ema_pullback_continuation",
                "long",
                f"touch{touch_points:g}_trend{min_trend_points:g}",
                session_date,
                session,
                index,
                0,
                touch_points,
                opening_range_30,
                first_hour,
            )
        if (
            trend_down
            and float(session.high[index]) >= ema21 - touch_points
            and current_close <= ema9
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "ema_pullback_continuation",
                "short",
                f"touch{touch_points:g}_trend{min_trend_points:g}",
                session_date,
                session,
                index,
                0,
                touch_points,
                opening_range_30,
                first_hour,
            )


def add_liquidity_sweep_reclaim(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    for lookback, buffer_points, wick_points in product((10, 20, 30, 60), (0.0, 2.0, 4.0, 8.0), (4.0, 8.0, 12.0)):
        if index < lookback:
            continue
        prior_high = max_value(session.high, index - lookback, index)
        prior_low = min_value(session.low, index - lookback, index)
        if (
            float(session.low[index]) <= prior_low - buffer_points
            and current_close >= prior_low
            and current_close >= current_open
            and safe_value(session.lower_wick, index) >= wick_points
        ):
            add_signal(
                rows,
                seen,
                "liquidity_sweep_reclaim",
                "long",
                f"lb{lookback}_buf{buffer_points:g}_wick{wick_points:g}",
                session_date,
                session,
                index,
                lookback,
                buffer_points,
                opening_range_30,
                first_hour,
            )
        if (
            float(session.high[index]) >= prior_high + buffer_points
            and current_close <= prior_high
            and current_close <= current_open
            and safe_value(session.upper_wick, index) >= wick_points
        ):
            add_signal(
                rows,
                seen,
                "liquidity_sweep_reclaim",
                "short",
                f"lb{lookback}_buf{buffer_points:g}_wick{wick_points:g}",
                session_date,
                session,
                index,
                lookback,
                buffer_points,
                opening_range_30,
                first_hour,
            )


def add_inside_bar_breakout(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    if index < 2:
        return
    previous_high = float(session.high[index - 1])
    previous_low = float(session.low[index - 1])
    anchor_high = float(session.high[index - 2])
    anchor_low = float(session.low[index - 2])
    if previous_high > anchor_high or previous_low < anchor_low:
        return
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    previous_range = previous_high - previous_low
    for max_inside_range, break_points, min_body in product((8.0, 12.0, 16.0, 24.0), (0.0, 2.0, 4.0), (0.0, 4.0, 8.0)):
        if previous_range > max_inside_range or safe_value(session.body, index) < min_body:
            continue
        if current_close >= previous_high + break_points and current_close >= current_open:
            add_signal(
                rows,
                seen,
                "inside_bar_breakout",
                "long",
                f"rng{max_inside_range:g}_br{break_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                2,
                max_inside_range,
                opening_range_30,
                first_hour,
            )
        if current_close <= previous_low - break_points and current_close <= current_open:
            add_signal(
                rows,
                seen,
                "inside_bar_breakout",
                "short",
                f"rng{max_inside_range:g}_br{break_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                2,
                max_inside_range,
                opening_range_30,
                first_hour,
            )


def add_micro_momentum_burst(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    volume_ratio = safe_value(session.volume_ratio_20, index)
    if volume_ratio < 1.0:
        return
    for lookback, move_points, min_body in product((2, 3, 5), (12.0, 20.0, 32.0, 48.0), (2.0, 4.0, 8.0)):
        if index < lookback or safe_value(session.body, index) < min_body:
            continue
        move = current_close - float(session.close[index - lookback])
        green_count = directional_bar_count(session, index, lookback, long=True)
        red_count = directional_bar_count(session, index, lookback, long=False)
        required = max(2, lookback - 1)
        prior_high = max_value(session.high, index - lookback, index)
        prior_low = min_value(session.low, index - lookback, index)
        if (
            move >= move_points
            and green_count >= required
            and current_close >= prior_high
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "micro_momentum_burst",
                "long",
                f"lb{lookback}_move{move_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                lookback,
                move_points,
                opening_range_30,
                first_hour,
            )
        if (
            move <= -move_points
            and red_count >= required
            and current_close <= prior_low
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "micro_momentum_burst",
                "short",
                f"lb{lookback}_move{move_points:g}_body{min_body:g}",
                session_date,
                session,
                index,
                lookback,
                move_points,
                opening_range_30,
                first_hour,
            )


def add_or_retest_continuation(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    or_high: float,
    or_low: float,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    if int(session.minute[index]) < RTH_START_MINUTE + 35:
        return
    prior_start = max(0, first_index_at_or_after(session, RTH_START_MINUTE + 30) or 0)
    prior_high = max_value(session.high, prior_start, index)
    prior_low = min_value(session.low, prior_start, index)
    for extension_points, touch_points in product((8.0, 16.0, 24.0, 32.0), (0.0, 2.0, 4.0, 8.0)):
        if (
            prior_high >= or_high + extension_points
            and float(session.low[index]) <= or_high + touch_points
            and current_close > or_high
            and current_close >= current_open
        ):
            add_signal(
                rows,
                seen,
                "or_retest_continuation",
                "long",
                f"ext{extension_points:g}_touch{touch_points:g}",
                session_date,
                session,
                index,
                30,
                extension_points,
                opening_range_30,
                first_hour,
            )
        if (
            prior_low <= or_low - extension_points
            and float(session.high[index]) >= or_low - touch_points
            and current_close < or_low
            and current_close <= current_open
        ):
            add_signal(
                rows,
                seen,
                "or_retest_continuation",
                "short",
                f"ext{extension_points:g}_touch{touch_points:g}",
                session_date,
                session,
                index,
                30,
                extension_points,
                opening_range_30,
                first_hour,
            )


def add_exhaustion_snapback(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    for lookback, move_points, wick_points in product((3, 5, 10), (24.0, 36.0, 48.0, 64.0), (4.0, 8.0, 12.0)):
        if index < lookback:
            continue
        move = current_close - float(session.close[index - lookback])
        if move >= move_points and safe_value(session.upper_wick, index) >= wick_points and current_close <= current_open:
            add_signal(
                rows,
                seen,
                "exhaustion_snapback",
                "short",
                f"lb{lookback}_move{move_points:g}_wick{wick_points:g}",
                session_date,
                session,
                index,
                lookback,
                move_points,
                opening_range_30,
                first_hour,
            )
        if move <= -move_points and safe_value(session.lower_wick, index) >= wick_points and current_close >= current_open:
            add_signal(
                rows,
                seen,
                "exhaustion_snapback",
                "long",
                f"lb{lookback}_move{move_points:g}_wick{wick_points:g}",
                session_date,
                session,
                index,
                lookback,
                move_points,
                opening_range_30,
                first_hour,
            )


def add_two_bar_reversal(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    session_date: str,
    session: Any,
    index: int,
    opening_range_30: float,
    first_hour: float,
) -> None:
    if index < 3:
        return
    body = safe_value(session.body, index)
    previous_body = safe_value(session.body, index - 1)
    current_open = float(session.open[index])
    current_close = float(session.close[index])
    previous_open = float(session.open[index - 1])
    previous_close = float(session.close[index - 1])
    for min_body, pullback_points in product((4.0, 8.0, 12.0), (12.0, 20.0, 32.0)):
        if body < min_body or previous_body < min_body:
            continue
        previous_move = previous_close - float(session.close[index - 3])
        if (
            previous_move <= -pullback_points
            and previous_close < previous_open
            and current_close > current_open
            and current_close >= previous_open
        ):
            add_signal(
                rows,
                seen,
                "two_bar_reversal",
                "long",
                f"body{min_body:g}_pb{pullback_points:g}",
                session_date,
                session,
                index,
                3,
                pullback_points,
                opening_range_30,
                first_hour,
            )
        if (
            previous_move >= pullback_points
            and previous_close > previous_open
            and current_close < current_open
            and current_close <= previous_open
        ):
            add_signal(
                rows,
                seen,
                "two_bar_reversal",
                "short",
                f"body{min_body:g}_pb{pullback_points:g}",
                session_date,
                session,
                index,
                3,
                pullback_points,
                opening_range_30,
                first_hour,
            )


def add_signal(
    rows: list[dict[str, Any]],
    seen: set[tuple[Any, ...]],
    motif: str,
    side: str,
    variant: str,
    session_date: str,
    session: Any,
    signal_index: int,
    lookback: int,
    threshold: float,
    opening_range_30: float,
    first_hour: float,
) -> None:
    entry_index = signal_index + 1
    if entry_index >= len(session):
        return
    key = (motif, side, variant, session_date, signal_index, entry_index)
    if key in seen:
        return
    seen.add(key)
    close = float(session.close[signal_index])
    vwap = float(session.vwap[signal_index])
    rth_open = session_open_price(session)
    available_opening_range = range_to_signal(session, signal_index, opening_minutes=30)
    available_first_hour_move = close - rth_open
    row = {
        "motif": motif,
        "side": side,
        "variant": variant,
        "session_date": session_date,
        "signal_time": session.timestamp[signal_index],
        "entry_time": session.timestamp[entry_index],
        "signal_index": signal_index,
        "entry_index": entry_index,
        "minute": int(session.minute[signal_index]),
        "lookback": lookback,
        "threshold": threshold,
        "entry": float(session.open[entry_index]),
        "body": safe_value(session.body, signal_index),
        "lower_wick": safe_value(session.lower_wick, signal_index),
        "upper_wick": safe_value(session.upper_wick, signal_index),
        "volume_ratio": safe_value(session.volume_ratio_20, signal_index),
        "vwap_distance": close - vwap,
        "vwap_excursion": abs(close - vwap),
        "close_ge_vwap": close >= vwap,
        "ema_diff": float(session.ema[9][signal_index] - session.ema[21][signal_index]),
        "ema_up": float(session.ema[9][signal_index]) >= float(session.ema[21][signal_index]),
        "green_bar": close >= float(session.open[signal_index]),
        "opening_range_30": opening_range_30,
        "first_hour_move": first_hour,
        "available_opening_range": available_opening_range,
        "available_first_hour_move": available_first_hour_move,
        "session_move_to_signal": available_first_hour_move,
        "prev_10_move": previous_move(session, signal_index, 10),
        "prev_30_move": previous_move(session, signal_index, 30),
    }
    for horizon in (1, 2, 3, 5, 8):
        row[f"h{horizon}_net_pnl"] = fixed_horizon_net(session, entry_index, side, horizon)
    rows.append(row)


def build_raw_base_rows(
    signals: pd.DataFrame,
    split_date: str,
    recent_start: date,
    min_raw_signals: int,
) -> list[dict[str, Any]]:
    if signals.empty:
        return []
    rows: list[dict[str, Any]] = []
    recent_start_text = recent_start.isoformat()
    group_columns = ["motif", "side", "variant", "lookback", "threshold"]
    groups = signals[group_columns].drop_duplicates().sort_values(group_columns)
    for _, group in groups.iterrows():
        base = signals
        for column in group_columns:
            base = base[base[column] == group[column]]
        if len(base) < min_raw_signals:
            continue
        for window_name, start_minute, cutoff_minute in windows():
            window = base[(base["minute"] >= start_minute) & (base["minute"] < cutoff_minute)]
            if len(window) < min_raw_signals:
                continue
            for feature in feature_specs():
                subset = apply_feature_filter(window, feature)
                if len(subset) < min_raw_signals:
                    continue
                horizon, metrics_all = best_horizon_metrics(subset)
                validation = subset[subset["session_date"] >= split_date]
                recent = subset[subset["session_date"] >= recent_start_text]
                _, metrics_validation = best_horizon_metrics(validation, horizon=horizon)
                _, metrics_recent = best_horizon_metrics(recent, horizon=horizon)
                row = {
                    "base_key": base_key(
                        str(group["motif"]),
                        str(group["side"]),
                        str(group["variant"]),
                        int(group["lookback"]),
                        float(group["threshold"]),
                        feature["name"],
                        window_name,
                        start_minute,
                        cutoff_minute,
                    ),
                    "motif": str(group["motif"]),
                    "side": str(group["side"]),
                    "variant": str(group["variant"]),
                    "lookback": int(group["lookback"]),
                    "threshold": float(group["threshold"]),
                    "feature_name": feature["name"],
                    "window_name": window_name,
                    "entry_start_minute": start_minute,
                    "entry_cutoff_minute": cutoff_minute,
                    "min_volume_ratio": feature["min_volume_ratio"],
                    "min_opening_range": feature["min_opening_range"],
                    "max_abs_first_hour": feature["max_abs_first_hour"],
                    "require_trend_align": feature["require_trend_align"],
                    "require_vwap_align": feature["require_vwap_align"],
                    "require_day_bias": feature["require_day_bias"],
                    "raw_best_horizon": horizon,
                    "raw_all_trades": metrics_all["trades"],
                    "raw_all_win_rate": metrics_all["win_rate"],
                    "raw_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                    "raw_all_total_net_pnl": metrics_all["total_net_pnl"],
                    "raw_validation_trades": metrics_validation["trades"],
                    "raw_validation_win_rate": metrics_validation["win_rate"],
                    "raw_validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                    "raw_validation_total_net_pnl": metrics_validation["total_net_pnl"],
                    "raw_recent_trades": metrics_recent["trades"],
                    "raw_recent_win_rate": metrics_recent["win_rate"],
                    "raw_recent_avg_net_pnl": metrics_recent["avg_net_pnl"],
                    "raw_recent_total_net_pnl": metrics_recent["total_net_pnl"],
                }
                rows.append(row)
    return rows


def select_base_rows(raw_rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    sort_plans = (
        lambda row: (
            row["raw_all_trades"] >= 300,
            row["raw_validation_trades"] >= 80,
            row["raw_all_win_rate"],
            row["raw_validation_win_rate"],
            row["raw_all_avg_net_pnl"],
        ),
        lambda row: (
            row["raw_all_trades"] >= 300,
            row["raw_all_avg_net_pnl"],
            row["raw_validation_avg_net_pnl"],
            row["raw_all_win_rate"],
        ),
        lambda row: (
            row["raw_validation_trades"] >= 80,
            row["raw_validation_win_rate"],
            row["raw_validation_avg_net_pnl"],
            row["raw_recent_total_net_pnl"],
        ),
        lambda row: (
            row["raw_recent_total_net_pnl"],
            row["raw_recent_win_rate"],
            row["raw_all_avg_net_pnl"],
        ),
        lambda row: (
            row["raw_all_trades"],
            row["raw_all_avg_net_pnl"],
            row["raw_all_win_rate"],
        ),
    )
    per_setup_limit = max(10, limit // 8)
    for sort_key in sort_plans:
        for row in sorted(raw_rows, key=sort_key, reverse=True)[: max(limit, 1)]:
            selected.setdefault(str(row["base_key"]), row)
    by_setup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(raw_rows, key=raw_sort_key, reverse=True):
        by_setup[str(row["motif"])].append(row)
    for setup_rows in by_setup.values():
        for row in setup_rows[:per_setup_limit]:
            selected.setdefault(str(row["base_key"]), row)
    return list(selected.values())[:limit]


def apply_base_filter(signals: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    subset = signals[
        (signals["motif"] == row["motif"])
        & (signals["side"] == row["side"])
        & (signals["variant"] == row["variant"])
        & (signals["lookback"] == int(row["lookback"]))
        & (signals["threshold"] == float(row["threshold"]))
        & (signals["minute"] >= int(row["entry_start_minute"]))
        & (signals["minute"] < int(row["entry_cutoff_minute"]))
    ]
    return apply_feature_filter(subset, row)


def apply_feature_filter(frame: pd.DataFrame, feature: dict[str, Any]) -> pd.DataFrame:
    if frame.empty:
        return frame
    opening_range_column = "available_opening_range" if "available_opening_range" in frame.columns else "opening_range_30"
    day_move_column = "available_first_hour_move" if "available_first_hour_move" in frame.columns else "first_hour_move"
    subset = frame[
        (frame["volume_ratio"] >= float(feature["min_volume_ratio"]))
        & (frame[opening_range_column] >= float(feature["min_opening_range"]))
        & (frame[day_move_column].abs() <= float(feature["max_abs_first_hour"]))
    ]
    if parse_bool(feature["require_trend_align"]):
        long_ok = (subset["side"] == "long") & subset["ema_up"]
        short_ok = (subset["side"] == "short") & ~subset["ema_up"]
        subset = subset[long_ok | short_ok]
    if parse_bool(feature["require_vwap_align"]):
        long_ok = (subset["side"] == "long") & subset["close_ge_vwap"]
        short_ok = (subset["side"] == "short") & ~subset["close_ge_vwap"]
        subset = subset[long_ok | short_ok]
    if parse_bool(feature["require_day_bias"]):
        long_ok = (subset["side"] == "long") & (subset[day_move_column] > 0)
        short_ok = (subset["side"] == "short") & (subset[day_move_column] < 0)
        subset = subset[long_ok | short_ok]
    return subset


def group_signals(signals: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in signals.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(
            key=lambda signal: (
                int(signal["entry_index"]),
                str(signal["motif"]),
                str(signal["variant"]),
            )
        )
    return grouped


def combined_row(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
    stress: dict[str, Any],
    stress_trades: list[Trade],
    args: argparse.Namespace,
) -> dict[str, Any]:
    stress_daily = daily_pnl(stress_trades)
    row = {
        **candidate,
        "target_stop_ratio": round(float(candidate["target_points"]) / float(candidate["stop_points"]), 4),
        "baseline_all_trades": baseline["all_trades"],
        "baseline_all_win_rate": baseline["all_win_rate"],
        "baseline_all_avg_net_pnl": baseline["all_avg_net_pnl"],
        "baseline_validation_trades": baseline["validation_trades"],
        "baseline_validation_win_rate": baseline["validation_win_rate"],
        "baseline_validation_avg_net_pnl": baseline["validation_avg_net_pnl"],
        "baseline_recent_trades": baseline["recent_trades"],
        "baseline_recent_win_rate": baseline["recent_win_rate"],
        "baseline_recent_total_net_pnl": baseline["recent_total_net_pnl"],
        "stress_all_trades": stress["all_trades"],
        "stress_all_win_rate": stress["all_win_rate"],
        "stress_all_avg_net_pnl": stress["all_avg_net_pnl"],
        "stress_all_total_net_pnl": stress["all_total_net_pnl"],
        "stress_all_profit_factor": stress["all_profit_factor"],
        "stress_all_max_drawdown": stress["all_max_drawdown"],
        "stress_validation_trades": stress["validation_trades"],
        "stress_validation_win_rate": stress["validation_win_rate"],
        "stress_validation_avg_net_pnl": stress["validation_avg_net_pnl"],
        "stress_validation_total_net_pnl": stress["validation_total_net_pnl"],
        "stress_recent_trades": stress["recent_trades"],
        "stress_recent_win_rate": stress["recent_win_rate"],
        "stress_recent_avg_net_pnl": stress["recent_avg_net_pnl"],
        "stress_recent_total_net_pnl": stress["recent_total_net_pnl"],
        "stress_target_exits": stress["target_exits"],
        "stress_stop_exits": stress["stop_exits"],
        "stress_time_exits": stress["time_exits"],
        "stress_ambiguous_stop_exits": stress["ambiguous_stop_exits"],
        "stress_positive_days": stress["positive_days"],
        "stress_negative_days": stress["negative_days"],
        "stress_worst_day": stress["worst_day"],
        "stress_largest_positive_day": stress["largest_positive_day"],
        "stress_max_day_contribution": round(positive_day_contribution(stress_daily), 4),
        "delta_avg_net_pnl": round(stress["all_avg_net_pnl"] - baseline["all_avg_net_pnl"], 4),
        "delta_win_rate": round(stress["all_win_rate"] - baseline["all_win_rate"], 4),
    }
    row["baseline_passes_target"] = passes_target(row, "baseline", args)
    row["stress_passes_target"] = passes_target(row, "stress", args)
    return row


def passes_target(row: dict[str, Any], prefix: str, args: argparse.Namespace) -> bool:
    return (
        row[f"{prefix}_all_trades"] >= args.min_all_trades
        and row[f"{prefix}_validation_trades"] >= args.min_validation_trades
        and row[f"{prefix}_all_win_rate"] >= args.target_win_rate
        and row[f"{prefix}_validation_win_rate"] >= args.target_win_rate
        and row[f"{prefix}_all_avg_net_pnl"] >= args.target_avg_net_pnl
        and row[f"{prefix}_validation_avg_net_pnl"] >= args.target_avg_net_pnl
    )


def bracket_param_grid(*, max_stop_points: float, max_hold_minutes: int) -> list[dict[str, Any]]:
    rows = []
    target_values = (6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)
    stop_values = (8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)
    hold_values = tuple(value for value in (1, 2, 3, 5, 8) if value <= max_hold_minutes)
    for target_points, stop_points, hold_minutes in product(target_values, stop_values, hold_values):
        if stop_points > max_stop_points:
            continue
        rows.append(
            {
                "target_points": target_points,
                "stop_points": stop_points,
                "max_hold_minutes": hold_minutes,
            }
        )
    return rows


def windows() -> tuple[tuple[str, int, int], ...]:
    return (
        ("post_open", RTH_START_MINUTE + 5, 10 * 60 + 30),
        ("morning", 9 * 60 + 50, 11 * 60 + 30),
        ("lunch", 11 * 60 + 30, 13 * 60 + 30),
        ("afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE),
        ("late", 13 * 60, ENTRY_CUTOFF_MINUTE),
        ("all", RTH_START_MINUTE + 5, ENTRY_CUTOFF_MINUTE),
    )


def feature_specs() -> tuple[dict[str, Any], ...]:
    return (
        feature("base", 0.0, 0.0, 999999.0, False, False, False),
        feature("vol12", 1.2, 0.0, 999999.0, False, False, False),
        feature("vol15", 1.5, 0.0, 999999.0, False, False, False),
        feature("vol20", 2.0, 0.0, 999999.0, False, False, False),
        feature("or80", 0.0, 80.0, 999999.0, False, False, False),
        feature("or120", 0.0, 120.0, 999999.0, False, False, False),
        feature("calm80", 0.0, 0.0, 80.0, False, False, False),
        feature("calm120", 0.0, 0.0, 120.0, False, False, False),
        feature("trend", 0.0, 0.0, 999999.0, True, False, False),
        feature("vwap", 0.0, 0.0, 999999.0, False, True, False),
        feature("daybias", 0.0, 0.0, 999999.0, False, False, True),
        feature("vol12_trend", 1.2, 0.0, 999999.0, True, False, False),
        feature("vol12_vwap", 1.2, 0.0, 999999.0, False, True, False),
        feature("vol15_trend", 1.5, 0.0, 999999.0, True, False, False),
        feature("vol15_vwap", 1.5, 0.0, 999999.0, False, True, False),
        feature("or80_trend", 0.0, 80.0, 999999.0, True, False, False),
        feature("calm120_trend", 0.0, 0.0, 120.0, True, False, False),
    )


def feature(
    name: str,
    min_volume_ratio: float,
    min_opening_range: float,
    max_abs_first_hour: float,
    require_trend_align: bool,
    require_vwap_align: bool,
    require_day_bias: bool,
) -> dict[str, Any]:
    return {
        "name": name,
        "min_volume_ratio": min_volume_ratio,
        "min_opening_range": min_opening_range,
        "max_abs_first_hour": max_abs_first_hour,
        "require_trend_align": require_trend_align,
        "require_vwap_align": require_vwap_align,
        "require_day_bias": require_day_bias,
    }


def best_horizon_metrics(frame: pd.DataFrame, horizon: int | None = None) -> tuple[int, dict[str, Any]]:
    if frame.empty:
        return horizon or 1, frame_metrics([])
    horizons = (horizon,) if horizon else (1, 2, 3, 5, 8)
    best_horizon = horizons[0]
    best_metrics = frame_metrics(frame[f"h{best_horizon}_net_pnl"].tolist())
    for candidate_horizon in horizons:
        metrics = frame_metrics(frame[f"h{candidate_horizon}_net_pnl"].tolist())
        if raw_horizon_sort_key(metrics) > raw_horizon_sort_key(best_metrics):
            best_horizon = candidate_horizon
            best_metrics = metrics
    return int(best_horizon), best_metrics


def frame_metrics(pnls: list[float]) -> dict[str, Any]:
    clean = [float(value) for value in pnls if math.isfinite(float(value))]
    if not clean:
        return {"trades": 0, "win_rate": 0.0, "avg_net_pnl": 0.0, "total_net_pnl": 0.0}
    wins = [value for value in clean if value > 0.0]
    total = sum(clean)
    return {
        "trades": len(clean),
        "win_rate": round(len(wins) / len(clean), 4),
        "avg_net_pnl": round(total / len(clean), 4),
        "total_net_pnl": round(total, 2),
    }


def raw_horizon_sort_key(metrics: dict[str, Any]) -> tuple[Any, ...]:
    return (
        metrics["trades"] >= 300,
        metrics["avg_net_pnl"] > 0,
        metrics["win_rate"],
        metrics["avg_net_pnl"],
        metrics["trades"],
    )


def raw_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["raw_all_trades"] >= 300,
        row["raw_validation_trades"] >= 80,
        row["raw_all_avg_net_pnl"] > 0,
        row["raw_validation_avg_net_pnl"] > 0,
        row["raw_all_win_rate"],
        row["raw_validation_win_rate"],
        row["raw_all_avg_net_pnl"],
        row["raw_recent_total_net_pnl"],
        row["raw_all_trades"],
    )


def idea_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["stress_passes_target"],
        row["stress_recent_total_net_pnl"] > 0,
        row["stress_all_trades"] >= 300,
        row["stress_validation_trades"] >= 80,
        row["stress_all_avg_net_pnl"] > 0,
        row["stress_validation_avg_net_pnl"] > 0,
        row["stress_all_win_rate"] >= 0.60,
        row["stress_recent_total_net_pnl"],
        row["stress_validation_win_rate"],
        row["stress_all_win_rate"],
        row["stress_all_avg_net_pnl"],
        row["stress_all_trades"],
    )


def fixed_horizon_net(session: Any, entry_index: int, side: str, horizon: int) -> float:
    exit_index = min(len(session) - 1, entry_index + horizon)
    entry = float(session.open[entry_index])
    exit_price = float(session.close[exit_index])
    points = exit_price - entry if side == "long" else entry - exit_price
    return round(points * POINT_VALUE - ROUND_TRIP_COMMISSION, 10)


def make_candidate_key(base_row: dict[str, Any], params: dict[str, Any]) -> str:
    return (
        f"{base_row['base_key']}|target={params['target_points']}|"
        f"stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )


def base_key(*values: Any) -> str:
    return "|".join(str(value) for value in values)


def opening_range_stats(session: Any, opening_minutes: int) -> tuple[float, float, float]:
    start = first_index_at_or_after(session, RTH_START_MINUTE)
    end = first_index_at_or_after(session, RTH_START_MINUTE + opening_minutes)
    if start is None or end is None or end <= start:
        high = max_value(session.high, 0, min(len(session), opening_minutes))
        low = min_value(session.low, 0, min(len(session), opening_minutes))
    else:
        high = max_value(session.high, start, end)
        low = min_value(session.low, start, end)
    return high, low, high - low


def first_hour_move(session: Any) -> float:
    start = first_index_at_or_after(session, RTH_START_MINUTE)
    end = first_index_at_or_after(session, RTH_START_MINUTE + 60)
    if start is None or end is None or end <= start:
        return 0.0
    return float(session.close[end] - session.open[start])


def session_open_price(session: Any) -> float:
    start = first_index_at_or_after(session, RTH_START_MINUTE)
    if start is None:
        return float(session.open[0])
    return float(session.open[start])


def range_to_signal(session: Any, signal_index: int, *, opening_minutes: int) -> float:
    start = first_index_at_or_after(session, RTH_START_MINUTE)
    if start is None:
        start = 0
    opening_end = first_index_at_or_after(session, RTH_START_MINUTE + opening_minutes)
    if opening_end is None:
        end = signal_index + 1
    else:
        end = min(signal_index + 1, opening_end)
    if end <= start:
        end = signal_index + 1
    return max_value(session.high, start, end) - min_value(session.low, start, end)


def first_index_at_or_after(session: Any, minute: int) -> int | None:
    matches = session.minute >= minute
    if not matches.any():
        return None
    return int(matches.argmax())


def previous_move(session: Any, index: int, lookback: int) -> float:
    previous_index = max(0, index - lookback)
    return float(session.close[index] - session.close[previous_index])


def directional_bar_count(session: Any, index: int, lookback: int, *, long: bool) -> int:
    start = max(0, index - lookback + 1)
    count = 0
    for bar_index in range(start, index + 1):
        if long and float(session.close[bar_index]) >= float(session.open[bar_index]):
            count += 1
        elif not long and float(session.close[bar_index]) <= float(session.open[bar_index]):
            count += 1
    return count


def max_value(values: Any, start: int, end: int) -> float:
    start = max(0, start)
    end = min(len(values), max(start + 1, end))
    return float(max(values[start:end]))


def min_value(values: Any, start: int, end: int) -> float:
    start = max(0, start)
    end = min(len(values), max(start + 1, end))
    return float(min(values[start:end]))


def safe_value(values: Any, index: int) -> float:
    if values is None:
        return 0.0
    value = float(values[index])
    if not math.isfinite(value):
        return 0.0
    return value


def parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() == "true"


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    formal = [row for row in rows if row["stress_passes_target"]]
    formal_recent_positive = sorted(
        [row for row in formal if row["stress_recent_total_net_pnl"] > 0],
        key=lambda row: (
            row["stress_recent_total_net_pnl"],
            row["stress_all_avg_net_pnl"],
            row["stress_all_win_rate"],
        ),
        reverse=True,
    )
    rows_300 = [row for row in rows if row["stress_all_trades"] >= 300]
    top_300_win = sorted(
        rows_300,
        key=lambda row: (row["stress_all_win_rate"], row["stress_all_avg_net_pnl"]),
        reverse=True,
    )[:12]
    top_300_avg = sorted(
        rows_300,
        key=lambda row: (row["stress_all_avg_net_pnl"], row["stress_all_win_rate"]),
        reverse=True,
    )[:12]
    setup_lines = format_setup_counts(summary["setup_counts"])
    lines = [
        "# MNQ Scalp Idea Lab Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(summary, rows, formal),
        "",
        "This branch expands the scalp search space and scores candidates directly under repriced one-tick execution stress. It tests failed micro breakouts, compression breakouts, opening-drive pullbacks, opening-range breakouts/retests, VWAP reject/reclaim, EMA pullbacks, liquidity sweeps, inside-bar breakouts, micro momentum bursts, exhaustion snapbacks, and two-bar reversals.",
        "",
        "## Summary",
        "",
        f"- Sessions: {summary['sessions']}",
        f"- Extracted signal rows: {summary['signals']}",
        f"- Raw base filters: {summary['raw_bases']}",
        f"- Selected base filters: {summary['selected_bases']}",
        f"- Bracket params per base: {summary['bracket_params']}",
        f"- Tested combinations: {summary['tested_combinations']}",
        f"- Stress formal passes: {summary['stress_formal_passes']}",
        f"- Stress formal passes with positive recent 30d PnL: {summary.get('stress_formal_recent_positive_passes', len(formal_recent_positive))}",
        f"- Stress 300+ rows: {summary['stress_300_plus_rows']}",
        f"- Stress 300+ rows with 60%+ win: {summary['stress_300_plus_win60_rows']}",
        f"- Stress 300+ rows with positive average: {summary['stress_300_plus_positive_rows']}",
        f"- Stress 300+ rows with both 60%+ win and positive average: {summary['stress_300_plus_win60_positive_rows']}",
        f"- Repriced slippage: {summary['target']['slippage_ticks_per_side']} tick(s) per side",
        f"- Round-trip commission: `${summary['target']['round_trip_commission']:.2f}`",
        "",
        "## Setup Coverage",
        "",
    ]
    lines.extend(setup_lines)
    lines.extend(["", "## Formal Stress Passes With Positive Recent 30d", ""])
    lines.extend(format_rows(formal_recent_positive[:12]))
    lines.extend(["", "## Formal Stress Passes", ""])
    lines.extend(format_rows(formal[:12]))
    lines.extend(["", "## 300+ Rows By Stressed Win Rate", ""])
    lines.extend(format_rows(top_300_win))
    lines.extend(["", "## 300+ Rows By Stressed Average Net", ""])
    lines.extend(format_rows(top_300_avg))
    lines.extend(["", "## Top Ranked Rows", ""])
    lines.extend(format_rows(rows[:12]))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. A one-minute OHLCV candidate must pay for entry selection, exit selection, spread, queue position, same-bar ambiguity, and the daily loss barrier.",
            "",
            "What can break: these motifs can cluster exactly when adverse selection is worst. Where hidden convexity lives: bracket exits and the daily cap are stopping-time rules, so small changes in fill path can flip the result.",
            "",
            "## Artifacts",
            "",
            f"- Signals: `{summary['output_files']['signals']}`",
            f"- Raw bases: `{summary['output_files']['raw_bases']}`",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Best stress trades: `{summary['output_files']['best_stress_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(
    summary: dict[str, Any],
    rows: list[dict[str, Any]],
    formal: list[dict[str, Any]],
) -> str:
    if formal:
        formal_recent_positive = sorted(
            [row for row in formal if row["stress_recent_total_net_pnl"] > 0],
            key=lambda row: (
                row["stress_recent_total_net_pnl"],
                row["stress_all_avg_net_pnl"],
                row["stress_all_win_rate"],
            ),
            reverse=True,
        )
        best = formal[0]
        if formal_recent_positive:
            recent = formal_recent_positive[0]
            return (
                f"{len(formal)} expanded scalp candidates passed the formal gates under repriced execution stress; "
                f"{len(formal_recent_positive)} also had positive recent 30d PnL. Best recent-positive row: "
                f"{recent['motif']} {recent['side']} {recent['window_name']} {recent['feature_name']}, "
                f"{recent['stress_all_trades']} trades, {recent['stress_all_win_rate']:.2%} win, "
                f"`${recent['stress_all_avg_net_pnl']:.2f}` average net/trade, recent "
                f"`${recent['stress_recent_total_net_pnl']:.2f}`."
            )
        return (
            f"{len(formal)} expanded scalp candidates passed the formal gates under repriced execution stress. "
            f"Best: {best['motif']} {best['side']} {best['window_name']} {best['feature_name']}, "
            f"{best['stress_all_trades']} trades, {best['stress_all_win_rate']:.2%} win, "
            f"`${best['stress_all_avg_net_pnl']:.2f}` average net/trade."
        )
    if not rows:
        return "No candidate rows were produced."
    rows_300 = [row for row in rows if row["stress_all_trades"] >= 300]
    if rows_300:
        best_win = max(rows_300, key=lambda row: (row["stress_all_win_rate"], row["stress_all_avg_net_pnl"]))
        best_avg = max(rows_300, key=lambda row: (row["stress_all_avg_net_pnl"], row["stress_all_win_rate"]))
        return (
            f"No expanded scalp candidate passed the formal gates under repriced execution stress across "
            f"{summary['tested_combinations']} combinations. Among 300+ rows, best win-rate row is "
            f"{best_win['stress_all_trades']} trades at {best_win['stress_all_win_rate']:.2%} with "
            f"`${best_win['stress_all_avg_net_pnl']:.2f}` average net/trade; best average-net row is "
            f"{best_avg['stress_all_trades']} trades at {best_avg['stress_all_win_rate']:.2%} with "
            f"`${best_avg['stress_all_avg_net_pnl']:.2f}` average net/trade."
        )
    best = rows[0]
    return (
        f"No expanded scalp candidate passed the formal gates. Best ranked row has "
        f"{best['stress_all_trades']} trades, {best['stress_all_win_rate']:.2%} win, and "
        f"`${best['stress_all_avg_net_pnl']:.2f}` average net/trade."
    )


def format_setup_counts(counts: dict[str, int]) -> list[str]:
    if not counts:
        return ["- None"]
    return [f"- {name}: {count}" for name, count in sorted(counts.items())]


def format_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    lines = []
    for index, row in enumerate(rows, start=1):
        formal = "pass" if row["stress_passes_target"] else "fail"
        lines.append(
            "- "
            f"{index}. {formal} {row['motif']} {row['side']} {row['variant']} "
            f"{row['window_name']} {row['feature_name']} target={row['target_points']} "
            f"stop={row['stop_points']} hold<={row['max_hold_minutes']}m "
            f"stress={row['stress_all_trades']}/{row['stress_all_win_rate']:.4f}/"
            f"${row['stress_all_avg_net_pnl']:.2f} valid={row['stress_validation_trades']}/"
            f"{row['stress_validation_win_rate']:.4f}/${row['stress_validation_avg_net_pnl']:.2f} "
            f"recent={row['stress_recent_trades']}/${row['stress_recent_total_net_pnl']:.2f} "
            f"baseline={row['baseline_all_trades']}/{row['baseline_all_win_rate']:.4f}/"
            f"${row['baseline_all_avg_net_pnl']:.2f} filter={row['filter_key']}"
        )
    return lines


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    raise SystemExit(main())
