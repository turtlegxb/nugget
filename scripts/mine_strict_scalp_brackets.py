from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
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
    POINT_VALUE,
    Trade,
    apply_daily_floating_loss_cap,
    load_rth_sessions,
    round_to_tick,
    summarize_trades,
    write_trades_csv,
)
from mine_scalp_motifs import (  # noqa: E402
    apply_feature_filter,
    build_events,
    daily_pnl,
    parse_bool,
    positive_day_contribution,
    search_raw_filters,
    split_sessions_by_date,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_SOURCE_DIR = ROOT_DIR / "data/research/scalp_motif_miner_wr60"
DEFAULT_EVENTS = DEFAULT_SOURCE_DIR / "mnq_scalp_motif_events.csv"
DEFAULT_RAW = DEFAULT_SOURCE_DIR / "mnq_scalp_motif_raw_candidates.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_strict_bracket_wr60"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
ONE_TICK_PER_SIDE_COST = POINT_VALUE * 0.25 * 2
TWO_TICKS_PER_SIDE_COST = ONE_TICK_PER_SIDE_COST * 2
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mine strict MNQ scalp brackets from broader motif signals."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--raw-candidates", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-base", type=int, default=250)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--min-target-stop-ratio", type=float, default=0.5)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=5)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    events = load_or_build_events(args.events, sessions)
    signals = unique_signals(events)
    raw_rows = load_or_build_raw(args.raw_candidates, events, split_date)
    base_rows = select_base_filters(raw_rows, args.top_base)

    rows: list[dict[str, Any]] = []
    bracket_params = strict_bracket_param_grid(
        min_target_stop_ratio=args.min_target_stop_ratio,
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )
    total_tests = len(base_rows) * len(bracket_params)
    test_count = 0

    for base_row in base_rows:
        selected = apply_base_filter(signals, base_row)
        if len(selected) < 20:
            continue
        grouped = group_signals(selected)
        base = base_summary(base_row, len(selected))
        for params in bracket_params:
            test_count += 1
            if test_count == 1 or test_count % 1000 == 0:
                print(f"backtesting strict bracket {test_count}/{total_tests}", flush=True)
            filter_key = make_filter_key(base_row, params)
            trades = backtest_grouped_signals(
                grouped,
                sessions,
                params,
                filter_key,
                args.max_daily_floating_loss,
            )
            metrics_all = summarize_trades(trades)
            if metrics_all["trades"] < 20:
                continue
            validation_trades = [trade for trade in trades if trade.session_date >= split_date]
            recent_trades = [
                trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start
            ]
            metrics_validation = summarize_trades(validation_trades)
            metrics_recent = summarize_trades(recent_trades)
            daily = daily_pnl(trades)
            recent_daily = daily_pnl(recent_trades)
            avg_after_1tick = round(metrics_all["avg_net_pnl"] - ONE_TICK_PER_SIDE_COST, 4)
            avg_after_2tick = round(metrics_all["avg_net_pnl"] - TWO_TICKS_PER_SIDE_COST, 4)
            row = {
                **base,
                **params,
                "filter_key": filter_key,
                "target_stop_ratio": round(
                    float(params["target_points"]) / float(params["stop_points"]), 4
                ),
                "path_all_trades": metrics_all["trades"],
                "path_all_win_rate": metrics_all["win_rate"],
                "path_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                "path_all_avg_net_after_1tick_side": avg_after_1tick,
                "path_all_avg_net_after_2tick_side": avg_after_2tick,
                "path_all_total_net_pnl": metrics_all["total_net_pnl"],
                "path_all_profit_factor": metrics_all["profit_factor"],
                "path_all_max_drawdown": metrics_all["max_drawdown"],
                "path_all_avg_hold_minutes": metrics_all["avg_hold_minutes"],
                "path_validation_trades": metrics_validation["trades"],
                "path_validation_win_rate": metrics_validation["win_rate"],
                "path_validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                "path_validation_total_net_pnl": metrics_validation["total_net_pnl"],
                "path_recent_trades": metrics_recent["trades"],
                "path_recent_win_rate": metrics_recent["win_rate"],
                "path_recent_avg_net_pnl": metrics_recent["avg_net_pnl"],
                "path_recent_total_net_pnl": metrics_recent["total_net_pnl"],
                "positive_days": sum(1 for value in daily.values() if value > 0),
                "negative_days": sum(1 for value in daily.values() if value < 0),
                "largest_positive_day": round(max([0.0, *daily.values()]), 2),
                "worst_day": round(min([0.0, *daily.values()]), 2),
                "max_day_contribution": round(positive_day_contribution(daily), 4),
                "recent_positive_days": sum(1 for value in recent_daily.values() if value > 0),
                "recent_negative_days": sum(1 for value in recent_daily.values() if value < 0),
                "recent_largest_positive_day": round(max([0.0, *recent_daily.values()]), 2),
                "recent_worst_day": round(min([0.0, *recent_daily.values()]), 2),
                "recent_max_day_contribution": round(positive_day_contribution(recent_daily), 4),
            }
            row["path_passes_target"] = passes_target(row, args)
            row["path_passes_1tick_stress"] = (
                row["path_passes_target"] and row["path_all_avg_net_after_1tick_side"] > 0.0
            )
            rows.append(row)

    rows.sort(key=strict_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_strict_scalp_bracket_candidates.csv"
    write_rows(candidates_path, rows)

    best_trades_path = args.out_dir / "mnq_strict_scalp_bracket_best_trades.csv"
    if rows:
        best_grouped = group_signals(apply_base_filter(signals, rows[0]))
        best_trades = backtest_grouped_signals(
            best_grouped,
            sessions,
            rows[0],
            rows[0]["filter_key"],
            args.max_daily_floating_loss,
        )
        write_trades_csv(best_trades_path, best_trades)

    recommended_row = choose_recommended_row(rows)
    recommended_trades_path = args.out_dir / "mnq_strict_scalp_bracket_recommended_trades.csv"
    if recommended_row:
        recommended_grouped = group_signals(apply_base_filter(signals, recommended_row))
        recommended_trades = backtest_grouped_signals(
            recommended_grouped,
            sessions,
            recommended_row,
            recommended_row["filter_key"],
            args.max_daily_floating_loss,
        )
        write_trades_csv(recommended_trades_path, recommended_trades)

    summary = {
        "data": str(args.data),
        "events": str(args.events),
        "raw_candidates": str(args.raw_candidates),
        "sessions": len(sessions),
        "split_date": split_date,
        "source_event_rows": len(events),
        "unique_signals": len(signals),
        "base_filters": len(base_rows),
        "bracket_params": len(bracket_params),
        "tested_combinations": total_tests,
        "candidates": len(rows),
        "passes": sum(1 for row in rows if row["path_passes_target"]),
        "passes_1tick_stress": sum(1 for row in rows if row["path_passes_1tick_stress"]),
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
            "max_stop_points": args.max_stop_points,
            "max_hold_minutes": args.max_hold_minutes,
            "min_target_stop_ratio": args.min_target_stop_ratio,
            "one_tick_per_side_cost": ONE_TICK_PER_SIDE_COST,
            "two_ticks_per_side_cost": TWO_TICKS_PER_SIDE_COST,
        },
        "output_files": {
            "candidates": str(candidates_path),
            "best_trades": str(best_trades_path),
            "recommended_trades": str(recommended_trades_path),
            "report": str(args.out_dir / "mnq_strict_scalp_bracket_report.md"),
        },
        "top_candidates": rows[:20],
        "recommended_candidate": recommended_row,
    }
    summary_path = args.out_dir / "mnq_strict_scalp_bracket_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_strict_scalp_bracket_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_or_build_events(path: Path, sessions: dict[str, Any]) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    events = build_events(sessions)
    path.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(path, index=False)
    return events


def load_or_build_raw(path: Path, events: pd.DataFrame, split_date: str) -> list[dict[str, Any]]:
    if path.exists():
        return pd.read_csv(path).to_dict("records")
    rows = search_raw_filters(events, split_date)
    rows.sort(
        key=lambda row: (
            row["raw_all_trades"] >= 300,
            row["raw_validation_trades"] >= 80,
            row["raw_all_win_rate"],
            row["raw_validation_win_rate"],
            row["raw_all_avg_net_pnl"],
            row["raw_recent_total_net_pnl"],
        ),
        reverse=True,
    )
    write_rows(path, rows)
    return rows


def unique_signals(events: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "motif",
        "side",
        "session_date",
        "signal_time",
        "entry_time",
        "signal_index",
        "entry_index",
        "minute",
        "lookback",
        "threshold",
        "entry",
        "body",
        "lower_wick",
        "upper_wick",
        "volume_ratio",
        "vwap_distance",
        "vwap_excursion",
        "close_ge_vwap",
        "ema_diff",
        "ema_up",
        "green_bar",
        "opening_range_30",
        "first_hour_move",
        "prev_10_move",
        "prev_30_move",
    ]
    subset = events[columns].copy()
    return subset.drop_duplicates(
        ["motif", "side", "session_date", "signal_index", "entry_index", "lookback", "threshold"]
    )


def select_base_filters(raw_rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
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
            row["raw_all_avg_net_pnl"],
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
    for sort_key in sort_plans:
        for row in sorted(raw_rows, key=sort_key, reverse=True)[: max(limit, 1)]:
            selected.setdefault(base_filter_key(row), row)
    return list(selected.values())[:limit]


def base_filter_key(row: dict[str, Any]) -> str:
    names = (
        "motif",
        "side",
        "lookback",
        "threshold",
        "feature_name",
        "window_name",
        "entry_start_minute",
        "entry_cutoff_minute",
        "min_volume_ratio",
        "min_opening_range",
        "max_abs_first_hour",
        "require_trend_align",
        "require_vwap_align",
    )
    return "|".join(str(row[name]) for name in names)


def make_filter_key(base_row: dict[str, Any], params: dict[str, Any]) -> str:
    return (
        f"{base_filter_key(base_row)}|target={params['target_points']}|"
        f"stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )


def base_summary(row: dict[str, Any], selected_signals: int) -> dict[str, Any]:
    names = (
        "motif",
        "side",
        "lookback",
        "threshold",
        "feature_name",
        "window_name",
        "entry_start_minute",
        "entry_cutoff_minute",
        "min_volume_ratio",
        "min_opening_range",
        "max_abs_first_hour",
        "require_trend_align",
        "require_vwap_align",
        "raw_all_trades",
        "raw_all_win_rate",
        "raw_all_avg_net_pnl",
        "raw_validation_trades",
        "raw_validation_win_rate",
        "raw_validation_avg_net_pnl",
        "raw_recent_trades",
        "raw_recent_win_rate",
        "raw_recent_total_net_pnl",
    )
    result = {name: row[name] for name in names}
    result["base_signal_count"] = selected_signals
    return result


def strict_bracket_param_grid(
    *,
    min_target_stop_ratio: float,
    max_stop_points: float,
    max_hold_minutes: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    target_values = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)
    stop_values = (6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)
    hold_values = tuple(value for value in (1, 2, 3, 5) if value <= max_hold_minutes)
    for target_points, stop_points, hold_minutes in product(target_values, stop_values, hold_values):
        if stop_points > max_stop_points:
            continue
        if target_points / stop_points < min_target_stop_ratio:
            continue
        rows.append(
            {
                "target_points": target_points,
                "stop_points": stop_points,
                "max_hold_minutes": hold_minutes,
            }
        )
    return rows


def apply_base_filter(signals: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    subset = signals[
        (signals["motif"] == row["motif"])
        & (signals["lookback"] == int(row["lookback"]))
        & (signals["threshold"] == float(row["threshold"]))
        & (signals["minute"] >= int(row["entry_start_minute"]))
        & (signals["minute"] < int(row["entry_cutoff_minute"]))
    ]
    if row["side"] != "both":
        subset = subset[subset["side"] == row["side"]]
    return apply_feature_filter(
        subset,
        min_volume_ratio=float(row["min_volume_ratio"]),
        min_opening_range=float(row["min_opening_range"]),
        max_abs_first_hour=float(row["max_abs_first_hour"]),
        require_trend_align=parse_bool(row["require_trend_align"]),
        require_vwap_align=parse_bool(row["require_vwap_align"]),
    )


def group_signals(signals: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in signals.to_dict("records"):
        grouped[str(row["session_date"])].append(row)
    for session_date in grouped:
        grouped[session_date].sort(
            key=lambda signal: (
                int(signal["entry_index"]),
                str(signal["motif"]),
                str(signal["side"]),
            )
        )
    return grouped


def backtest_grouped_signals(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    params: dict[str, Any],
    strategy_key: str,
    max_daily_floating_loss: float,
) -> list[Trade]:
    trades: list[Trade] = []
    for session_date in sorted(grouped):
        session = sessions[session_date]
        session_trades: list[Trade] = []
        last_exit_index = -1
        daily_count = 0
        for signal in grouped[session_date]:
            if int(signal["entry_index"]) <= last_exit_index:
                continue
            if daily_count >= 30:
                break
            trade = simulate_bracket_trade(session, session_date, signal, params, strategy_key)
            if trade is None:
                continue
            session_trades.append(trade)
            last_exit_index = trade.exit_index
            daily_count += 1
        if max_daily_floating_loss > 0.0 and session_trades:
            session_trades = apply_daily_floating_loss_cap(
                session,
                session_trades,
                max_daily_floating_loss,
            )
        trades.extend(session_trades)
    return sorted(trades, key=lambda trade: (trade.session_date, trade.entry_index, trade.exit_index))


def simulate_bracket_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    params: dict[str, Any],
    strategy_key: str,
) -> Trade | None:
    entry_index = int(signal["entry_index"])
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    entry = float(session.open[entry_index])
    target_points = float(params["target_points"])
    stop_points = float(params["stop_points"])
    if side == "long":
        stop = round_to_tick(entry - stop_points)
        target = round_to_tick(entry + target_points)
    else:
        stop = round_to_tick(entry + stop_points)
        target = round_to_tick(entry - target_points)
    max_exit_index = min(len(session) - 1, entry_index + int(params["max_hold_minutes"]))
    exit_index = max_exit_index
    exit_price = float(session.close[max_exit_index])
    outcome = "time_exit"
    for index in range(entry_index, max_exit_index + 1):
        if side == "long":
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = stop
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = stop
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = target
            outcome = "target"
            break
    points = exit_price - entry if side == "long" else entry - exit_price
    gross = points * POINT_VALUE
    net = gross - ROUND_TRIP_COMMISSION
    return Trade(
        strategy_key=strategy_key,
        family=f"strict_scalp_bracket_{signal['motif']}",
        session_date=session_date,
        entry_index=entry_index,
        exit_index=exit_index,
        side=side,
        entry_time=str(signal["entry_time"]),
        exit_time=session.timestamp[exit_index],
        entry=entry,
        exit=round(exit_price, 10),
        stop=stop,
        target=target,
        points=round(points, 10),
        gross_pnl=round(gross, 10),
        commission=ROUND_TRIP_COMMISSION,
        net_pnl=round(net, 10),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def passes_target(row: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        row["path_all_trades"] >= args.min_all_trades
        and row["path_validation_trades"] >= args.min_validation_trades
        and row["path_all_win_rate"] >= args.target_win_rate
        and row["path_validation_win_rate"] >= args.target_win_rate
        and row["path_all_avg_net_pnl"] >= args.target_avg_net_pnl
        and row["path_validation_avg_net_pnl"] >= args.target_avg_net_pnl
    )


def strict_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["path_passes_1tick_stress"],
        row["path_passes_target"],
        row["path_all_trades"] >= 300,
        row["path_validation_trades"] >= 80,
        row["path_all_avg_net_after_1tick_side"] > 0,
        row["target_stop_ratio"] >= 0.75,
        row["path_validation_win_rate"],
        row["path_all_win_rate"],
        row["path_all_avg_net_after_1tick_side"],
        row["path_validation_avg_net_pnl"],
        row["path_all_trades"],
    )


def choose_recommended_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [
        row
        for row in rows
        if row["path_passes_1tick_stress"]
        and row["path_all_avg_net_pnl"] > 2.0
        and row["path_validation_avg_net_pnl"] > 2.0
    ]
    if not eligible:
        eligible = [
            row
            for row in rows
            if row["path_passes_target"]
            and row["path_all_avg_net_pnl"] > 2.0
            and row["path_validation_avg_net_pnl"] > 2.0
        ]
    if not eligible:
        eligible = [row for row in rows if row["path_passes_target"]]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["path_all_avg_net_after_1tick_side"],
            row["target_stop_ratio"],
            row["path_validation_avg_net_pnl"],
            row["path_recent_total_net_pnl"],
            row["path_all_trades"],
        ),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    passes = [row for row in rows if row["path_passes_target"]][:12]
    stress_passes = [row for row in rows if row["path_passes_1tick_stress"]][:12]
    top_300 = [row for row in rows if row["path_all_trades"] >= summary["target"]["min_all_trades"]][:12]
    recommended = summary.get("recommended_candidate")
    lines = [
        "# MNQ Strict Scalp Bracket Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(summary),
        "",
        "This branch starts from the broader motif signal library but forces a stricter scalp shape: stop <= "
        f"{summary['target']['max_stop_points']} points, max hold <= {summary['target']['max_hold_minutes']} minutes, "
        f"and target/stop ratio >= {summary['target']['min_target_stop_ratio']}. Same-bar target+stop collisions are resolved against the strategy.",
        "",
        "## Summary",
        "",
        f"- Sessions: {summary['sessions']}",
        f"- Source event rows: {summary['source_event_rows']}",
        f"- Unique signals: {summary['unique_signals']}",
        f"- Base filters: {summary['base_filters']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested combinations: {summary['tested_combinations']}",
        f"- Candidate rows with 20+ trades: {summary['candidates']}",
        f"- Full target passes: {summary['passes']}",
        f"- Full target passes after fixed one tick/side cost proxy: {summary['passes_1tick_stress']}",
        f"- Round-trip commission: `${summary['target']['round_trip_commission']:.2f}`",
        f"- One tick/side proxy cost: `${summary['target']['one_tick_per_side_cost']:.2f}`",
        "",
        "## Recommended Review Candidate",
        "",
    ]
    lines.extend(format_rows([recommended] if recommended else []))
    lines.extend(["", "## One-Tick Cost Proxy Passes", ""])
    lines.extend(format_rows(stress_passes))
    lines.extend(["", "## Formal Target Passes", ""])
    lines.extend(format_rows(passes))
    lines.extend(["", "## Best 300+ Trade Rows", ""])
    lines.extend(format_rows(top_300))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is a better scalp test than the prior 64-point-stop branch because the stop and hold window are deliberately bounded. The one-tick column is only a fixed cost proxy; it does not reprice the entry, bracket, and exit path. It still remains a 1-minute OHLCV manufacturing test, not proof of queue priority or spread capture.",
            "",
            "What can break: one-tick fills, same-bar path uncertainty, event clustering after fast moves, and the daily floating-loss barrier. If repriced execution stress breaks the edge, the mark is too thin for live execution.",
            "",
            "Where hidden convexity lives: bracket exits are path-dependent, and the daily cap is a stopping-time option. A high win rate with small targets can still be short crash liquidity during volatility expansion.",
            "",
            "## Artifacts",
            "",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Best trades: `{summary['output_files']['best_trades']}`",
            f"- Recommended trades: `{summary['output_files']['recommended_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(summary: dict[str, Any]) -> str:
    if summary["passes_1tick_stress"]:
        best = summary["recommended_candidate"]
        return (
            "At least one strict scalp bracket survives the formal gates and a fixed one-tick/side cost proxy. "
            f"The recommended row has {best['path_all_trades']} trades, "
            f"{best['path_all_win_rate']:.2%} full-sample win rate, "
            f"{best['path_validation_win_rate']:.2%} validation win rate, and "
            f"`${best['path_all_avg_net_after_1tick_side']:.2f}` average net/trade after the proxy."
        )
    if summary["passes"]:
        best = summary["recommended_candidate"]
        return (
            "Strict scalp brackets can pass the no-slippage 60% gates, but none survived one tick per side "
            "in the selected search. "
            f"The recommended no-slippage row has {best['path_all_trades']} trades, "
            f"{best['path_all_win_rate']:.2%} full-sample win rate, and "
            f"`${best['path_all_avg_net_pnl']:.2f}` average net/trade."
        )
    return (
        "No selected strict scalp bracket passed the formal 60% full-sample and validation gates with "
        "300+ trades, 80+ validation trades, positive expectancy, commission, non-overlap, and the daily cap."
    )


def format_rows(rows: list[dict[str, Any] | None]) -> list[str]:
    filtered = [row for row in rows if row]
    if not filtered:
        return ["- None"]
    lines = []
    for index, row in enumerate(filtered, start=1):
        lines.append(
            "- "
            f"{index}. {row['motif']} {row['side']} {row['window_name']} {row['feature_name']} "
            f"lookback={row['lookback']} threshold={row['threshold']} "
            f"target={row['target_points']} stop={row['stop_points']} "
            f"rr={row['target_stop_ratio']} hold<={row['max_hold_minutes']}m "
            f"trades={row['path_all_trades']}, win={row['path_all_win_rate']:.4f}, "
            f"avg=${row['path_all_avg_net_pnl']:.2f}, "
            f"avg_1tick=${row['path_all_avg_net_after_1tick_side']:.2f}, "
            f"valid={row['path_validation_trades']}/{row['path_validation_win_rate']:.4f}/"
            f"${row['path_validation_avg_net_pnl']:.2f}, "
            f"recent={row['path_recent_trades']}/{row['path_recent_win_rate']:.4f}/"
            f"${row['path_recent_total_net_pnl']:.2f}, "
            f"dd=${row['path_all_max_drawdown']:.2f}, filter={row['filter_key']}"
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
