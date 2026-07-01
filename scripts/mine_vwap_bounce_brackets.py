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
    load_rth_sessions,
    opening_range_width,
    round_to_tick,
    summarize_trades,
    write_trades_csv,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_vwap_bracket_wr60"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mine MNQ VWAP-bounce bracket scalp exits.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals = build_signals(sessions)
    signals_path = args.out_dir / "mnq_vwap_bounce_signals.csv"
    write_rows(signals_path, signals)

    rows: list[dict[str, Any]] = []
    for params in bracket_param_grid():
        trades = backtest_params(signals, sessions, params, args.max_daily_floating_loss)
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
        row = {
            **params,
            "filter_key": filter_key(params),
            "target_stop_ratio": round(float(params["target_points"]) / float(params["stop_points"]), 4),
            "path_all_trades": metrics_all["trades"],
            "path_all_win_rate": metrics_all["win_rate"],
            "path_all_avg_net_pnl": metrics_all["avg_net_pnl"],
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
        row["path_passes_target"] = (
            row["path_all_trades"] >= args.min_all_trades
            and row["path_validation_trades"] >= args.min_validation_trades
            and row["path_all_win_rate"] >= args.target_win_rate
            and row["path_validation_win_rate"] >= args.target_win_rate
            and row["path_all_avg_net_pnl"] >= args.target_avg_net_pnl
            and row["path_validation_avg_net_pnl"] >= args.target_avg_net_pnl
        )
        rows.append(row)

    rows.sort(key=bracket_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_vwap_bounce_bracket_candidates.csv"
    write_rows(candidates_path, rows)

    best_trades_path = args.out_dir / "mnq_vwap_bounce_bracket_best_trades.csv"
    if rows:
        best_trades = backtest_params(signals, sessions, rows[0], args.max_daily_floating_loss)
        write_trades_csv(best_trades_path, best_trades)
    recommended_row = choose_recommended_row(rows)
    recommended_trades_path = args.out_dir / "mnq_vwap_bounce_bracket_recommended_trades.csv"
    if recommended_row:
        recommended_trades = backtest_params(
            signals,
            sessions,
            recommended_row,
            args.max_daily_floating_loss,
        )
        write_trades_csv(recommended_trades_path, recommended_trades)

    summary = {
        "data": str(args.data),
        "sessions": len(sessions),
        "split_date": split_date,
        "signals": len(signals),
        "candidates": len(rows),
        "passes": sum(1 for row in rows if row["path_passes_target"]),
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
        },
        "output_files": {
            "signals": str(signals_path),
            "candidates": str(candidates_path),
            "best_trades": str(best_trades_path),
            "recommended_trades": str(recommended_trades_path),
            "report": str(args.out_dir / "mnq_vwap_bounce_bracket_report.md"),
        },
        "top_candidates": rows[:20],
        "recommended_candidate": recommended_row,
    }
    summary_path = args.out_dir / "mnq_vwap_bounce_bracket_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "mnq_vwap_bounce_bracket_report.md", summary, rows)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_signals(sessions: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for session_date, session in sessions.items():
        opening_range_30 = opening_range_width(session, 30)
        first_hour = first_hour_move(session)
        for index in range(35, len(session) - 2):
            minute = int(session.minute[index])
            if minute < RTH_START_MINUTE + 20 or minute >= ENTRY_CUTOFF_MINUTE:
                continue
            current_open = float(session.open[index])
            current_close = float(session.close[index])
            vwap = float(session.vwap[index])
            for excursion in (8.0, 12.0, 16.0, 24.0, 32.0):
                if (
                    float(session.low[index]) <= vwap - excursion
                    and current_close >= vwap
                    and current_close >= current_open
                ):
                    rows.append(make_signal(session_date, session, index, "long", excursion, opening_range_30, first_hour))
                if (
                    float(session.high[index]) >= vwap + excursion
                    and current_close <= vwap
                    and current_close <= current_open
                ):
                    rows.append(make_signal(session_date, session, index, "short", excursion, opening_range_30, first_hour))
    return rows


def make_signal(
    session_date: str,
    session: Any,
    index: int,
    side: str,
    excursion: float,
    opening_range_30: float,
    first_hour: float,
) -> dict[str, Any]:
    close = float(session.close[index])
    vwap = float(session.vwap[index])
    return {
        "session_date": session_date,
        "side": side,
        "signal_index": index,
        "entry_index": index + 1,
        "minute": int(session.minute[index]),
        "signal_time": session.timestamp[index],
        "entry_time": session.timestamp[index + 1],
        "excursion": excursion,
        "entry": float(session.open[index + 1]),
        "signal_close": close,
        "vwap": vwap,
        "vwap_distance": close - vwap,
        "volume_ratio": safe_value(session.volume_ratio_20, index),
        "body": safe_value(session.body, index),
        "lower_wick": safe_value(session.lower_wick, index),
        "upper_wick": safe_value(session.upper_wick, index),
        "opening_range_30": opening_range_30,
        "first_hour_move": first_hour,
        "ema_up": float(session.ema[9][index]) >= float(session.ema[21][index]),
    }


def bracket_param_grid() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for side, window_name, start_minute, cutoff_minute, min_opening_range, min_volume_ratio in context_grid():
        for excursion, target_points, stop_points, max_hold_minutes in product(
            (8.0, 12.0, 16.0, 24.0, 32.0),
            (6.0, 8.0, 10.0, 12.0, 16.0, 24.0, 32.0),
            (8.0, 10.0, 12.0, 16.0, 24.0, 32.0, 48.0, 64.0),
            (1, 2, 3, 5, 10, 15),
        ):
            rows.append(
                {
                    "side": side,
                    "window_name": window_name,
                    "entry_start_minute": start_minute,
                    "entry_cutoff_minute": cutoff_minute,
                    "min_opening_range": min_opening_range,
                    "min_volume_ratio": min_volume_ratio,
                    "excursion": excursion,
                    "target_points": target_points,
                    "stop_points": stop_points,
                    "max_hold_minutes": max_hold_minutes,
                }
            )
    return rows


def context_grid() -> tuple[tuple[str, str, int, int, float, float], ...]:
    return (
        ("both", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 80.0, 0.0),
        ("both", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 80.0, 1.2),
        ("long", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 80.0, 0.0),
        ("short", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 80.0, 0.0),
        ("both", "late_midday", 10 * 60 + 30, 14 * 60, 80.0, 0.0),
        ("both", "all", 9 * 60 + 50, ENTRY_CUTOFF_MINUTE, 80.0, 0.0),
        ("both", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 0.0, 0.0),
        ("long", "afternoon", 12 * 60, ENTRY_CUTOFF_MINUTE, 0.0, 0.0),
    )


def backtest_params(
    signals: list[dict[str, Any]],
    sessions: dict[str, Any],
    params: dict[str, Any],
    max_daily_floating_loss: float,
) -> list[Trade]:
    selected = [signal for signal in signals if signal_matches(signal, params)]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for signal in selected:
        grouped[signal["session_date"]].append(signal)

    trades: list[Trade] = []
    strategy_key = filter_key(params)
    for session_date in sorted(grouped):
        session = sessions[session_date]
        session_trades: list[Trade] = []
        last_exit_index = -1
        daily_count = 0
        for signal in sorted(grouped[session_date], key=lambda item: (item["entry_index"], item["side"])):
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


def signal_matches(signal: dict[str, Any], params: dict[str, Any]) -> bool:
    if params["side"] != "both" and signal["side"] != params["side"]:
        return False
    return (
        int(signal["minute"]) >= int(params["entry_start_minute"])
        and int(signal["minute"]) < int(params["entry_cutoff_minute"])
        and float(signal["opening_range_30"]) >= float(params["min_opening_range"])
        and float(signal["volume_ratio"]) >= float(params["min_volume_ratio"])
        and float(signal["excursion"]) == float(params["excursion"])
    )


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
        family="vwap_bounce_bracket",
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
        points=round(points, 10),
        gross_pnl=round(gross, 10),
        commission=ROUND_TRIP_COMMISSION,
        net_pnl=round(net, 10),
        outcome=outcome,
        hold_minutes=max(0, exit_index - entry_index),
    )


def bracket_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["path_passes_target"],
        row["path_all_trades"] >= 300,
        row["path_validation_trades"] >= 80,
        row["path_all_avg_net_pnl"] > 0,
        row["path_validation_avg_net_pnl"] > 0,
        row["path_validation_win_rate"],
        row["path_all_win_rate"],
        row["path_recent_total_net_pnl"],
        row["path_all_avg_net_pnl"],
    )


def choose_recommended_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [
        row
        for row in rows
        if row["path_passes_target"]
        and row["target_stop_ratio"] >= 0.35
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
            row["path_all_avg_net_pnl"],
            row["path_validation_avg_net_pnl"],
            row["path_recent_total_net_pnl"],
            row["path_all_win_rate"],
            row["path_all_trades"],
        ),
    )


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


def safe_value(values: Any, index: int) -> float:
    if values is None:
        return 0.0
    value = float(values[index])
    if not math.isfinite(value):
        return 0.0
    return value


def split_sessions_by_date(sessions: dict[str, Any], *, split_at: str) -> str:
    dates = sorted(sessions)
    if any(session_date >= split_at for session_date in dates) and any(
        session_date < split_at for session_date in dates
    ):
        return split_at
    return dates[int(len(dates) * 0.7)]


def filter_key(params: dict[str, Any]) -> str:
    names = (
        "side",
        "window_name",
        "min_opening_range",
        "min_volume_ratio",
        "excursion",
        "target_points",
        "stop_points",
        "max_hold_minutes",
    )
    return "|".join(str(params[name]) for name in names)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top_300 = [row for row in rows if row["path_all_trades"] >= summary["target"]["min_all_trades"]][:12]
    passes = [row for row in rows if row["path_passes_target"]][:12]
    recommended = summary.get("recommended_candidate")
    top_avg_passes = sorted(
        [row for row in rows if row["path_passes_target"]],
        key=lambda row: (
            row["path_all_avg_net_pnl"],
            row["path_validation_avg_net_pnl"],
            row["path_recent_total_net_pnl"],
        ),
        reverse=True,
    )[:12]
    lines = [
        "# MNQ VWAP Bounce Bracket Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(summary, rows),
        "",
        "This branch keeps the VWAP-bounce signal but replaces fixed-horizon exit with small bracket targets/stops and a maximum hold time.",
        "",
        "## Summary",
        "",
        f"- Sessions: {summary['sessions']}",
        f"- Signals: {summary['signals']}",
        f"- Candidates: {summary['candidates']}",
        f"- Full target passes: {summary['passes']}",
        f"- Round-trip commission: `${summary['target']['round_trip_commission']:.2f}`",
        f"- Max daily floating-loss barrier: `${summary['target']['max_daily_floating_loss']:.2f}`",
        "",
        "## Full Target Passes",
        "",
    ]
    lines.extend(format_rows(passes))
    lines.extend(["", "## Recommended Review Candidate", ""])
    lines.extend(format_rows([recommended] if recommended else []))
    lines.extend(["", "## Target Passes By Average Net", ""])
    lines.extend(format_rows(top_avg_passes))
    lines.extend(["", "## Best 300+ Trade Rows", ""])
    lines.extend(format_rows(top_300))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is closer to a scalp manufacturing process than a fixed close-to-close sample, but the 1-minute data still cannot prove fill quality or intra-bar order. Same-bar stop/target ambiguity is resolved against the strategy.",
            "",
            "A small target with a larger stop can manufacture a high hit rate while hiding left-tail exposure. Positive expectancy after commission and validation stability matter more than the headline win rate.",
            "",
            "## Artifacts",
            "",
            f"- Signals: `{summary['output_files']['signals']}`",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Best trades: `{summary['output_files']['best_trades']}`",
            f"- Recommended trades: `{summary['output_files']['recommended_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    if summary["passes"]:
        best = summary.get("recommended_candidate") or next(row for row in rows if row["path_passes_target"])
        return (
            f"{summary['passes']} VWAP-bounce bracket candidates passed the formal target. "
            "The highest-hit-rate rows use very small targets against large stops, so the "
            "recommended review candidate is the more balanced row: "
            f"{best['path_all_trades']} trades, {best['path_all_win_rate']:.2%} "
            f"full-sample win rate, {best['path_validation_win_rate']:.2%} validation win rate, "
            f"`${best['path_all_avg_net_pnl']:.2f}` average net/trade, target "
            f"{best['target_points']} points vs stop {best['stop_points']} points."
        )
    return (
        "No VWAP-bounce bracket candidate passed the strict 60% full-sample and "
        "validation win-rate target with 300+ full-sample trades, 80+ validation "
        "trades, positive expectancy, commission, non-overlap, and the daily "
        "floating-loss barrier."
    )


def format_rows(rows: list[dict[str, Any]]) -> list[str]:
    if not rows:
        return ["- None"]
    lines = []
    for index, row in enumerate(rows, start=1):
        lines.append(
            "- "
            f"{index}. {row['side']} {row['window_name']} OR>={row['min_opening_range']} "
            f"vol>={row['min_volume_ratio']} excursion={row['excursion']} "
            f"target={row['target_points']} stop={row['stop_points']} "
            f"rr={row['target_stop_ratio']} hold<={row['max_hold_minutes']}m "
            f"trades={row['path_all_trades']}, "
            f"win={row['path_all_win_rate']:.4f}, avg=${row['path_all_avg_net_pnl']:.2f}, "
            f"valid={row['path_validation_trades']}/{row['path_validation_win_rate']:.4f}/"
            f"${row['path_validation_avg_net_pnl']:.2f}, recent={row['path_recent_trades']}/"
            f"{row['path_recent_win_rate']:.4f}/${row['path_recent_total_net_pnl']:.2f}, "
            f"dd=${row['path_all_max_drawdown']:.2f}, filter={row['filter_key']}"
        )
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
