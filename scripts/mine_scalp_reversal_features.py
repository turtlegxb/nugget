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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from nugget.strategy_research import (  # noqa: E402
    COMMISSION_PER_SIDE,
    ENTRY_CUTOFF_MINUTE,
    POINT_VALUE,
    RTH_START_MINUTE,
    Trade,
    apply_daily_floating_loss_cap,
    first_hour_move,
    fixed_horizon_exit_index,
    load_rth_sessions,
    opening_range_width,
    summarize_trades,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_feature_miner"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine MNQ long-reversal scalp feature filters.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--top-reeval", type=int, default=250)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at="2026-01-01")
    events = build_events(sessions)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    events_path = args.out_dir / "mnq_scalp_reversal_events.csv"
    events.to_csv(events_path, index=False)

    raw_rows = search_raw_filters(events, split_date)
    raw_rows.sort(
        key=lambda row: (
            row["raw_all_trades"] >= args.min_all_trades,
            row["raw_all_win_rate"],
            row["raw_all_avg_net_pnl"],
            row["raw_validation_win_rate"],
            row["raw_validation_avg_net_pnl"],
        ),
        reverse=True,
    )
    raw_path = args.out_dir / "mnq_scalp_feature_raw_candidates.csv"
    write_rows(raw_path, raw_rows)

    reevaluated = []
    for row in select_for_reevaluation(raw_rows, args.top_reeval):
        trades = reevaluate_with_trade_path(events, sessions, row, args.max_daily_floating_loss)
        metrics_all = summarize_trades(trades)
        metrics_validation = summarize_trades(
            [trade for trade in trades if trade.session_date >= split_date]
        )
        recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
        metrics_recent = summarize_trades(
            [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
        )
        daily = daily_pnl(trades)
        recent_daily = daily_pnl(
            [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
        )
        reevaluated.append(
            {
                **row,
                "path_all_trades": metrics_all["trades"],
                "path_all_win_rate": metrics_all["win_rate"],
                "path_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                "path_all_total_net_pnl": metrics_all["total_net_pnl"],
                "path_all_profit_factor": metrics_all["profit_factor"],
                "path_all_max_drawdown": metrics_all["max_drawdown"],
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
                "path_passes_target": (
                    metrics_all["trades"] >= args.min_all_trades
                    and metrics_validation["trades"] >= args.min_validation_trades
                    and metrics_all["win_rate"] >= args.target_win_rate
                    and metrics_all["avg_net_pnl"] >= args.target_avg_net_pnl
                ),
            }
        )

    reevaluated.sort(
        key=lambda row: (
            row["path_passes_target"],
            row["path_all_trades"] >= args.min_all_trades,
            row["path_all_win_rate"],
            row["path_all_avg_net_pnl"],
            row["path_validation_win_rate"],
            row["path_recent_total_net_pnl"],
        ),
        reverse=True,
    )
    path_candidates_path = args.out_dir / "mnq_scalp_feature_path_candidates.csv"
    write_rows(path_candidates_path, reevaluated)

    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "split_date": split_date,
        "events": len(events),
        "raw_candidates": len(raw_rows),
        "reevaluated_candidates": len(reevaluated),
        "path_passes": sum(1 for row in reevaluated if row["path_passes_target"]),
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "slippage": 0.0,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "output_files": {
            "events": str(events_path),
            "raw_candidates": str(raw_path),
            "path_candidates": str(path_candidates_path),
            "report": str(args.out_dir / "mnq_scalp_feature_miner_report.md"),
        },
        "top_path_candidates": reevaluated[:15],
    }
    summary_path = args.out_dir / "mnq_scalp_feature_miner_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "mnq_scalp_feature_miner_report.md", summary, reevaluated)

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_events(sessions: dict[str, Any]) -> pd.DataFrame:
    rows = []
    lookbacks = (1, 2, 5)
    thresholds = (16.0, 24.0, 32.0, 36.0, 40.0)
    hold_values = (1, 2, 5, 10)
    for session_date, session in sessions.items():
        session_or_30 = opening_range_width(session, 30)
        session_first_hour_move = first_hour_move(session)
        start_index = max(35, max(lookbacks))
        for index in range(start_index, len(session) - 1):
            minute = int(session.minute[index])
            if minute < 10 * 60 or minute >= ENTRY_CUTOFF_MINUTE:
                continue
            for lookback in lookbacks:
                momentum = float(session.close[index] - session.close[index - lookback])
                if momentum > -min(thresholds):
                    continue
                for threshold in thresholds:
                    if momentum > -threshold:
                        continue
                    for hold_minutes in hold_values:
                        entry_index = index + 1
                        exit_index = fixed_horizon_exit_index(session, entry_index, hold_minutes)
                        if exit_index is None:
                            continue
                        entry = float(session.open[entry_index])
                        exit_price = float(session.close[exit_index])
                        points = exit_price - entry
                        net_pnl = points * POINT_VALUE - ROUND_TRIP_COMMISSION
                        close = float(session.close[index])
                        vwap = float(session.vwap[index])
                        rows.append(
                            {
                                "session_date": session_date,
                                "signal_time": session.timestamp[index],
                                "entry_time": session.timestamp[entry_index],
                                "exit_time": session.timestamp[exit_index],
                                "signal_index": index,
                                "entry_index": entry_index,
                                "exit_index": exit_index,
                                "minute": minute,
                                "lookback": lookback,
                                "threshold": threshold,
                                "hold_minutes": hold_minutes,
                                "entry": entry,
                                "exit": exit_price,
                                "points": points,
                                "net_pnl": net_pnl,
                                "win": net_pnl > 0,
                                "momentum": momentum,
                                "abs_momentum": -momentum,
                                "body": safe_value(session.body, index),
                                "lower_wick": safe_value(session.lower_wick, index),
                                "upper_wick": safe_value(session.upper_wick, index),
                                "volume_ratio": safe_value(session.volume_ratio_20, index),
                                "vwap_excursion": max(0.0, vwap - float(session.low[index])),
                                "close_vwap_distance": close - vwap,
                                "close_ge_vwap": close >= vwap,
                                "ema_diff": float(session.ema[9][index] - session.ema[21][index]),
                                "ema_up": float(session.ema[9][index]) >= float(session.ema[21][index]),
                                "green_bar": close > float(session.open[index]),
                                "opening_range_30": session_or_30,
                                "first_hour_move": session_first_hour_move,
                                "prev_10_move": previous_move(session, index, 10),
                                "prev_30_move": previous_move(session, index, 30),
                            }
                        )
    return pd.DataFrame(rows)


def search_raw_filters(events: pd.DataFrame, split_date: str) -> list[dict[str, Any]]:
    rows = []
    entry_windows = (
        ("midday", 10 * 60, 14 * 60),
        ("late_midday", 10 * 60 + 30, 14 * 60),
        ("afternoon", 12 * 60 + 30, ENTRY_CUTOFF_MINUTE),
    )
    filters = product(
        entry_windows,
        (1, 2),
        (24.0, 32.0, 36.0),
        (1, 2, 5),
        (0.0, 1.2, 1.5),
        (0.0, 4.0, 8.0),
        (0.0, 8.0),
        (0.0, 80.0),
        (999999.0, -20.0),
        (False, True),
        (False, True),
        (False, True),
    )
    for (
        entry_window,
        lookback,
        threshold,
        hold_minutes,
        min_volume_ratio,
        min_lower_wick,
        min_vwap_excursion,
        min_opening_range,
        prev_30_max,
        require_ema_up,
        require_close_ge_vwap,
        require_green_bar,
    ) in filters:
        window_name, entry_start, entry_cutoff = entry_window
        subset = events[
            (events["minute"] >= entry_start)
            & (events["minute"] < entry_cutoff)
            & (events["lookback"] == lookback)
            & (events["threshold"] == threshold)
            & (events["hold_minutes"] == hold_minutes)
            & (events["volume_ratio"] >= min_volume_ratio)
            & (events["lower_wick"] >= min_lower_wick)
            & (events["vwap_excursion"] >= min_vwap_excursion)
            & (events["opening_range_30"] >= min_opening_range)
            & (events["prev_30_move"] <= prev_30_max)
        ]
        if require_ema_up:
            subset = subset[subset["ema_up"]]
        if require_close_ge_vwap:
            subset = subset[subset["close_ge_vwap"]]
        if require_green_bar:
            subset = subset[subset["green_bar"]]
        if len(subset) < 20:
            continue
        metrics_all = simple_metrics(subset)
        validation = subset[subset["session_date"] >= split_date]
        metrics_validation = simple_metrics(validation)
        rows.append(
            {
                "window_name": window_name,
                "entry_start_minute": entry_start,
                "entry_cutoff_minute": entry_cutoff,
                "lookback": lookback,
                "threshold": threshold,
                "hold_minutes": hold_minutes,
                "min_volume_ratio": min_volume_ratio,
                "min_lower_wick": min_lower_wick,
                "min_vwap_excursion": min_vwap_excursion,
                "min_opening_range": min_opening_range,
                "prev_30_max": prev_30_max,
                "require_ema_up": require_ema_up,
                "require_close_ge_vwap": require_close_ge_vwap,
                "require_green_bar": require_green_bar,
                "raw_all_trades": metrics_all["trades"],
                "raw_all_win_rate": metrics_all["win_rate"],
                "raw_all_avg_net_pnl": metrics_all["avg_net_pnl"],
                "raw_all_total_net_pnl": metrics_all["total_net_pnl"],
                "raw_validation_trades": metrics_validation["trades"],
                "raw_validation_win_rate": metrics_validation["win_rate"],
                "raw_validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
                "raw_validation_total_net_pnl": metrics_validation["total_net_pnl"],
                "filter_key": filter_key(
                    window_name,
                    lookback,
                    threshold,
                    hold_minutes,
                    min_volume_ratio,
                    min_lower_wick,
                    min_vwap_excursion,
                    min_opening_range,
                    prev_30_max,
                    require_ema_up,
                    require_close_ge_vwap,
                    require_green_bar,
                ),
            }
        )
    return rows


def select_for_reevaluation(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    sort_plans = (
        lambda row: (row["raw_all_trades"] >= 300, row["raw_all_win_rate"], row["raw_all_avg_net_pnl"]),
        lambda row: (row["raw_all_avg_net_pnl"], row["raw_all_win_rate"], row["raw_all_trades"]),
        lambda row: (row["raw_validation_win_rate"], row["raw_validation_avg_net_pnl"], row["raw_validation_trades"]),
        lambda row: (row["raw_all_trades"], row["raw_all_win_rate"], row["raw_all_avg_net_pnl"]),
    )
    for sort_key in sort_plans:
        for row in sorted(rows, key=sort_key, reverse=True)[:limit]:
            selected[row["filter_key"]] = row
    return list(selected.values())[: limit * 3]


def reevaluate_with_trade_path(
    events: pd.DataFrame,
    sessions: dict[str, Any],
    row: dict[str, Any],
    max_daily_floating_loss: float,
) -> list[Trade]:
    selected = apply_filter(events, row)
    trades: list[Trade] = []
    strategy_key = row["filter_key"]
    for session_date, group in selected.groupby("session_date", sort=True):
        session_trades = []
        last_exit_index = -1
        daily_count = 0
        group = group.sort_values(["entry_index", "exit_index"])
        for _, event in group.iterrows():
            if int(event["entry_index"]) <= last_exit_index:
                continue
            if daily_count >= 30:
                break
            trade = Trade(
                strategy_key=strategy_key,
                family="feature_mined_reversal",
                session_date=session_date,
                entry_index=int(event["entry_index"]),
                exit_index=int(event["exit_index"]),
                side="long",
                entry_time=str(event["entry_time"]),
                exit_time=str(event["exit_time"]),
                entry=float(event["entry"]),
                exit=float(event["exit"]),
                stop=float(event["entry"]),
                target=float(event["entry"]),
                points=round(float(event["points"]), 10),
                gross_pnl=round(float(event["points"]) * POINT_VALUE, 10),
                commission=ROUND_TRIP_COMMISSION,
                net_pnl=round(float(event["net_pnl"]), 10),
                outcome="fixed_horizon",
                hold_minutes=int(row["hold_minutes"]),
            )
            session_trades.append(trade)
            last_exit_index = int(event["exit_index"])
            daily_count += 1
        if max_daily_floating_loss > 0.0 and session_trades:
            session_trades = apply_daily_floating_loss_cap(
                sessions[session_date],
                session_trades,
                max_daily_floating_loss,
            )
        trades.extend(session_trades)
    return sorted(trades, key=lambda trade: (trade.session_date, trade.entry_index, trade.exit_index))


def apply_filter(events: pd.DataFrame, row: dict[str, Any]) -> pd.DataFrame:
    subset = events[
        (events["minute"] >= int(row["entry_start_minute"]))
        & (events["minute"] < int(row["entry_cutoff_minute"]))
        & (events["lookback"] == int(row["lookback"]))
        & (events["threshold"] == float(row["threshold"]))
        & (events["hold_minutes"] == int(row["hold_minutes"]))
        & (events["volume_ratio"] >= float(row["min_volume_ratio"]))
        & (events["lower_wick"] >= float(row["min_lower_wick"]))
        & (events["vwap_excursion"] >= float(row["min_vwap_excursion"]))
        & (events["opening_range_30"] >= float(row["min_opening_range"]))
        & (events["prev_30_move"] <= float(row["prev_30_max"]))
    ]
    if bool(row["require_ema_up"]):
        subset = subset[subset["ema_up"]]
    if bool(row["require_close_ge_vwap"]):
        subset = subset[subset["close_ge_vwap"]]
    if bool(row["require_green_bar"]):
        subset = subset[subset["green_bar"]]
    return subset


def simple_metrics(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "trades": 0,
            "win_rate": 0.0,
            "avg_net_pnl": 0.0,
            "total_net_pnl": 0.0,
        }
    wins = int(frame["win"].sum())
    trades = len(frame)
    total = float(frame["net_pnl"].sum())
    return {
        "trades": trades,
        "win_rate": round(wins / trades, 4),
        "avg_net_pnl": round(total / trades, 4),
        "total_net_pnl": round(total, 2),
    }


def daily_pnl(trades: list[Trade]) -> dict[str, float]:
    values: dict[str, float] = defaultdict(float)
    for trade in trades:
        values[trade.session_date] += trade.net_pnl
    return {key: round(value, 2) for key, value in sorted(values.items())}


def positive_day_contribution(daily: dict[str, float]) -> float:
    total = sum(daily.values())
    if total <= 0:
        return 1.0
    positive_values = [value for value in daily.values() if value > 0]
    if not positive_values:
        return 1.0
    return max(positive_values) / total


def previous_move(session: Any, index: int, lookback: int) -> float:
    previous_index = max(0, index - lookback)
    return float(session.close[index] - session.close[previous_index])


def safe_value(values: Any, index: int) -> float:
    if values is None:
        return 0.0
    value = float(values[index])
    if not math.isfinite(value):
        return 0.0
    return value


def filter_key(*values: Any) -> str:
    return "|".join(str(value) for value in values)


def split_sessions_by_date(sessions: dict[str, Any], *, split_at: str) -> str:
    dates = sorted(sessions)
    if any(session_date >= split_at for session_date in dates) and any(
        session_date < split_at for session_date in dates
    ):
        return split_at
    return dates[int(len(dates) * 0.7)]


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if rows:
            writer.writeheader()
            writer.writerows(rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top_300 = [
        row for row in rows if row["path_all_trades"] >= summary["target"]["min_all_trades"]
    ][:10]
    top_sparse = [
        row
        for row in rows
        if row["path_all_win_rate"] >= summary["target"]["target_win_rate"]
        and row["path_all_avg_net_pnl"] >= summary["target"]["target_avg_net_pnl"]
    ][:10]
    lines = [
        "# MNQ Scalp Feature Miner Report",
        "",
        "## Conclusion",
        "",
        "No mined feature filter is production-acceptable yet.",
        "",
        "The feature miner confirms the same trade-off seen in the strategy grids: filters can raise hit rate, but once path, non-overlap, commission, and the daily floating-loss barrier are applied, high-win-rate rows are too sparse.",
        "",
        "## Summary",
        "",
        f"- Sessions: {summary['sessions']}",
        f"- Extracted event rows: {summary['events']}",
        f"- Raw filter candidates: {summary['raw_candidates']}",
        f"- Re-evaluated candidates: {summary['reevaluated_candidates']}",
        f"- Path-evaluated passes: {summary['path_passes']}",
        f"- Round-trip commission: `${summary['target']['round_trip_commission']:.2f}`",
        f"- Max daily floating-loss barrier: `${summary['target']['max_daily_floating_loss']:.2f}`",
        "",
        "## Best 300+ Trade Rows",
        "",
    ]
    lines.extend(format_rows(top_300))
    lines.extend(["", "## Best Sparse 60%+ Rows", ""])
    lines.extend(format_rows(top_sparse))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is still a manufacturing problem. The mined filters are behavioral, not deterministic. The daily loss cap is a path-dependent barrier, and the event-level edge is thin enough that one tick of slippage or worse queue priority can change the conclusion.",
            "",
            "The practical implication is to avoid promoting these rows as live strategies. The next useful step is either a different objective function, such as expectancy and drawdown instead of 60% win rate, or a richer data source closer to the tape and order book.",
            "",
            "## Artifacts",
            "",
            f"- Events: `{summary['output_files']['events']}`",
            f"- Raw candidates: `{summary['output_files']['raw_candidates']}`",
            f"- Path candidates: `{summary['output_files']['path_candidates']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    lines = []
    for index, row in enumerate(rows, start=1):
        lines.append(
            "- "
            f"{index}. trades={row['path_all_trades']}, "
            f"win_rate={row['path_all_win_rate']:.4f}, "
            f"avg_net=${row['path_all_avg_net_pnl']:.2f}, "
            f"validation={row['path_validation_trades']} trades/"
            f"{row['path_validation_win_rate']:.4f}/"
            f"${row['path_validation_avg_net_pnl']:.2f}, "
            f"recent={row['path_recent_trades']} trades/"
            f"${row['path_recent_total_net_pnl']:.2f}, "
            f"filter={row['filter_key']}"
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
