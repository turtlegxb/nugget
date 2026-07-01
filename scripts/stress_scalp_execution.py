from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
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
)
from mine_scalp_motifs import daily_pnl, split_sessions_by_date  # noqa: E402
from mine_strict_scalp_brackets import (  # noqa: E402
    apply_base_filter,
    group_signals,
    load_or_build_events,
    unique_signals,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_EVENTS = ROOT_DIR / "data/research/scalp_motif_miner_wr60/mnq_scalp_motif_events.csv"
DEFAULT_CANDIDATES = (
    ROOT_DIR / "data/research/scalp_strict_bracket_wr60/mnq_strict_scalp_bracket_candidates.csv"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_execution_stress"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2
SPLIT_AT = "2026-01-01"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stress test MNQ scalp execution assumptions.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--filter-key")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=0.0)
    parser.add_argument("--max-trades-per-day", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    candidate = load_candidate(args.candidates, args.filter_key)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    events = load_or_build_events(args.events, sessions)
    signals = unique_signals(events)
    selected = apply_base_filter(signals, candidate)
    grouped = group_signals(selected)

    rows: list[dict[str, Any]] = []
    scenario_trades: dict[str, list[Trade]] = {}
    for scenario in execution_scenarios():
        trades = backtest_execution_scenario(
            grouped,
            sessions,
            candidate,
            scenario,
            max_daily_floating_loss=args.max_daily_floating_loss,
            realized_daily_loss_limit=args.realized_daily_loss_limit,
            max_trades_per_day=args.max_trades_per_day,
        )
        scenario_trades[scenario["name"]] = trades
        rows.append(scenario_row(scenario, trades, split_date, recent_start))

    rows.sort(
        key=lambda row: (
            row["entry_delay_bars"],
            row["slippage_ticks_per_side"],
            row["no_same_bar_exit"],
            row["stop_gap_to_open"],
        )
    )
    metrics_path = args.out_dir / "mnq_scalp_execution_stress.csv"
    write_rows(metrics_path, rows)

    trades_path = args.out_dir / "mnq_scalp_execution_stress_trades.csv"
    write_stress_trades(trades_path, scenario_trades)

    summary = {
        "data": str(args.data),
        "events": str(args.events),
        "candidates": str(args.candidates),
        "filter_key": candidate["filter_key"],
        "selected_signals": len(selected),
        "sessions": len(sessions),
        "split_date": split_date,
        "round_trip_commission": ROUND_TRIP_COMMISSION,
        "point_value": POINT_VALUE,
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "realized_daily_loss_limit": args.realized_daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
        "output_files": {
            "metrics": str(metrics_path),
            "trades": str(trades_path),
            "report": str(args.out_dir / "mnq_scalp_execution_stress_report.md"),
        },
        "baseline": next((row for row in rows if row["scenario"] == "baseline"), None),
        "worst_avg_net": min(rows, key=lambda row: row["all_avg_net_pnl"]) if rows else None,
        "best_avg_net": max(rows, key=lambda row: row["all_avg_net_pnl"]) if rows else None,
        "scenarios": rows,
    }
    summary_path = args.out_dir / "mnq_scalp_execution_stress_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_scalp_execution_stress_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def load_candidate(path: Path, filter_key: str | None) -> dict[str, Any]:
    frame = pd.read_csv(path)
    if filter_key:
        matches = frame[frame["filter_key"] == filter_key]
        if matches.empty:
            raise ValueError(f"filter_key not found in {path}: {filter_key}")
        return matches.iloc[0].to_dict()
    target = frame[
        (frame["path_passes_target"] == True)  # noqa: E712
        & (frame["path_all_trades"] >= 300)
        & (frame["path_validation_trades"] >= 80)
    ]
    if target.empty:
        target = frame
    return target.iloc[0].to_dict()


def execution_scenarios() -> list[dict[str, Any]]:
    scenarios = [
        {
            "name": "baseline",
            "slippage_ticks_per_side": 0,
            "entry_delay_bars": 0,
            "no_same_bar_exit": False,
            "stop_gap_to_open": False,
        },
        {
            "name": "no_same_bar_exit",
            "slippage_ticks_per_side": 0,
            "entry_delay_bars": 0,
            "no_same_bar_exit": True,
            "stop_gap_to_open": False,
        },
    ]
    for ticks in (1, 2, 4):
        scenarios.append(
            {
                "name": f"{ticks}tick_per_side",
                "slippage_ticks_per_side": ticks,
                "entry_delay_bars": 0,
                "no_same_bar_exit": False,
                "stop_gap_to_open": False,
            }
        )
    for delay in (1, 2):
        scenarios.append(
            {
                "name": f"delay_{delay}bar",
                "slippage_ticks_per_side": 0,
                "entry_delay_bars": delay,
                "no_same_bar_exit": False,
                "stop_gap_to_open": False,
            }
        )
        scenarios.append(
            {
                "name": f"delay_{delay}bar_1tick",
                "slippage_ticks_per_side": 1,
                "entry_delay_bars": delay,
                "no_same_bar_exit": False,
                "stop_gap_to_open": False,
            }
        )
    scenarios.extend(
        [
            {
                "name": "gap_stop_fill",
                "slippage_ticks_per_side": 0,
                "entry_delay_bars": 0,
                "no_same_bar_exit": False,
                "stop_gap_to_open": True,
            },
            {
                "name": "full_conservative",
                "slippage_ticks_per_side": 1,
                "entry_delay_bars": 1,
                "no_same_bar_exit": True,
                "stop_gap_to_open": True,
            },
        ]
    )
    return scenarios


def backtest_execution_scenario(
    grouped: dict[str, list[dict[str, Any]]],
    sessions: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    *,
    max_daily_floating_loss: float,
    realized_daily_loss_limit: float = 0.0,
    max_trades_per_day: int = 30,
) -> list[Trade]:
    trades: list[Trade] = []
    strategy_key = f"{params['filter_key']}|stress={scenario['name']}"
    for session_date in sorted(grouped):
        session = sessions[session_date]
        session_trades: list[Trade] = []
        last_exit_index = -1
        daily_count = 0
        realized_pnl = 0.0
        for signal in grouped[session_date]:
            delayed_entry_index = int(signal["entry_index"]) + int(scenario["entry_delay_bars"])
            if delayed_entry_index <= last_exit_index:
                continue
            if daily_count >= max_trades_per_day:
                break
            if realized_daily_loss_limit > 0.0 and realized_pnl <= -realized_daily_loss_limit:
                break
            trade = simulate_execution_trade(
                session,
                session_date,
                signal,
                params,
                scenario,
                delayed_entry_index,
                strategy_key,
            )
            if trade is None:
                continue
            session_trades.append(trade)
            last_exit_index = trade.exit_index
            daily_count += 1
            realized_pnl += trade.net_pnl
        if max_daily_floating_loss > 0.0 and session_trades:
            session_trades = apply_daily_floating_loss_cap(
                session,
                session_trades,
                max_daily_floating_loss,
            )
        trades.extend(session_trades)
    return sorted(trades, key=lambda trade: (trade.session_date, trade.entry_index, trade.exit_index))


def simulate_execution_trade(
    session: Any,
    session_date: str,
    signal: dict[str, Any],
    params: dict[str, Any],
    scenario: dict[str, Any],
    entry_index: int,
    strategy_key: str,
) -> Trade | None:
    if entry_index >= len(session):
        return None
    side = str(signal["side"])
    slippage_points = float(scenario["slippage_ticks_per_side"]) * 0.25
    raw_entry = float(session.open[entry_index])
    entry = raw_entry + slippage_points if side == "long" else raw_entry - slippage_points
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
    exit_price = apply_exit_slippage(float(session.close[max_exit_index]), side, slippage_points)
    outcome = "time_exit"
    first_check_index = entry_index + 1 if scenario["no_same_bar_exit"] else entry_index
    first_check_index = min(first_check_index, max_exit_index)
    time_cut_minutes = int(float(params.get("time_cut_minutes", 0) or 0))
    time_cut_min_progress_points = float(params.get("time_cut_min_progress_points", -999999.0))

    for index in range(first_check_index, max_exit_index + 1):
        open_price = float(session.open[index])
        if scenario["stop_gap_to_open"] and index > entry_index:
            if side == "long" and open_price <= stop:
                exit_index = index
                exit_price = open_price - slippage_points
                outcome = "stop_gap_open"
                break
            if side == "short" and open_price >= stop:
                exit_index = index
                exit_price = open_price + slippage_points
                outcome = "stop_gap_open"
                break

        if side == "long":
            stop_hit = float(session.low[index]) <= stop
            target_hit = float(session.high[index]) >= target
        else:
            stop_hit = float(session.high[index]) >= stop
            target_hit = float(session.low[index]) <= target
        if stop_hit and target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(stop, side, slippage_points)
            outcome = "ambiguous_stop"
            break
        if stop_hit:
            exit_index = index
            exit_price = apply_exit_slippage(stop, side, slippage_points)
            outcome = "stop"
            break
        if target_hit:
            exit_index = index
            exit_price = apply_exit_slippage(target, side, slippage_points)
            outcome = "target"
            break
        if time_cut_minutes > 0 and index - entry_index >= time_cut_minutes:
            close_price = float(session.close[index])
            progress = close_price - entry if side == "long" else entry - close_price
            if progress < time_cut_min_progress_points:
                exit_index = index
                exit_price = apply_exit_slippage(close_price, side, slippage_points)
                outcome = "time_cut"
                break

    points = exit_price - entry if side == "long" else entry - exit_price
    gross = points * POINT_VALUE
    net = gross - ROUND_TRIP_COMMISSION
    return Trade(
        strategy_key=strategy_key,
        family=f"execution_stress_{signal['motif']}",
        session_date=session_date,
        entry_index=entry_index,
        exit_index=exit_index,
        side=side,
        entry_time=session.timestamp[entry_index],
        exit_time=session.timestamp[exit_index],
        entry=round(entry, 10),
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


def apply_exit_slippage(price: float, side: str, slippage_points: float) -> float:
    if side == "long":
        return price - slippage_points
    return price + slippage_points


def scenario_row(
    scenario: dict[str, Any],
    trades: list[Trade],
    split_date: str,
    recent_start: date,
) -> dict[str, Any]:
    metrics_all = summarize_trades(trades)
    validation_trades = [trade for trade in trades if trade.session_date >= split_date]
    recent_trades = [trade for trade in trades if date.fromisoformat(trade.session_date) >= recent_start]
    metrics_validation = summarize_trades(validation_trades)
    metrics_recent = summarize_trades(recent_trades)
    daily = daily_pnl(trades)
    outcomes = Counter(trade.outcome for trade in trades)
    same_bar_exits = sum(1 for trade in trades if trade.hold_minutes == 0)
    validation_same_bar_exits = sum(1 for trade in validation_trades if trade.hold_minutes == 0)
    recent_same_bar_exits = sum(1 for trade in recent_trades if trade.hold_minutes == 0)
    return {
        "scenario": scenario["name"],
        "slippage_ticks_per_side": scenario["slippage_ticks_per_side"],
        "entry_delay_bars": scenario["entry_delay_bars"],
        "no_same_bar_exit": scenario["no_same_bar_exit"],
        "stop_gap_to_open": scenario["stop_gap_to_open"],
        "all_trades": metrics_all["trades"],
        "all_win_rate": metrics_all["win_rate"],
        "all_avg_net_pnl": metrics_all["avg_net_pnl"],
        "all_total_net_pnl": metrics_all["total_net_pnl"],
        "all_profit_factor": metrics_all["profit_factor"],
        "all_max_drawdown": metrics_all["max_drawdown"],
        "all_avg_hold_minutes": metrics_all["avg_hold_minutes"],
        "all_same_bar_exits": same_bar_exits,
        "all_same_bar_exit_rate": same_bar_exits / metrics_all["trades"] if metrics_all["trades"] else 0.0,
        "validation_trades": metrics_validation["trades"],
        "validation_win_rate": metrics_validation["win_rate"],
        "validation_avg_net_pnl": metrics_validation["avg_net_pnl"],
        "validation_total_net_pnl": metrics_validation["total_net_pnl"],
        "validation_same_bar_exits": validation_same_bar_exits,
        "validation_same_bar_exit_rate": (
            validation_same_bar_exits / metrics_validation["trades"] if metrics_validation["trades"] else 0.0
        ),
        "recent_trades": metrics_recent["trades"],
        "recent_win_rate": metrics_recent["win_rate"],
        "recent_avg_net_pnl": metrics_recent["avg_net_pnl"],
        "recent_total_net_pnl": metrics_recent["total_net_pnl"],
        "recent_same_bar_exits": recent_same_bar_exits,
        "recent_same_bar_exit_rate": (
            recent_same_bar_exits / metrics_recent["trades"] if metrics_recent["trades"] else 0.0
        ),
        "positive_days": sum(1 for value in daily.values() if value > 0),
        "negative_days": sum(1 for value in daily.values() if value < 0),
        "worst_day": round(min([0.0, *daily.values()]), 2),
        "largest_positive_day": round(max([0.0, *daily.values()]), 2),
        "target_exits": outcomes["target"],
        "stop_exits": outcomes["stop"] + outcomes["stop_gap_open"] + outcomes["ambiguous_stop"],
        "time_exits": outcomes["time_exit"] + outcomes["time_cut"],
        "time_cut_exits": outcomes["time_cut"],
        "ambiguous_stop_exits": outcomes["ambiguous_stop"],
        "stop_gap_open_exits": outcomes["stop_gap_open"],
        "passes_formal_60": (
            metrics_all["trades"] >= 300
            and metrics_all["win_rate"] >= 0.60
            and metrics_all["avg_net_pnl"] > 0
            and metrics_validation["trades"] >= 80
            and metrics_validation["win_rate"] >= 0.60
            and metrics_validation["avg_net_pnl"] > 0
        ),
    }


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(to_native(row) for row in rows)


def write_stress_trades(path: Path, scenario_trades: dict[str, list[Trade]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scenario",
        "session_date",
        "entry_time",
        "exit_time",
        "side",
        "entry",
        "exit",
        "stop",
        "target",
        "points",
        "net_pnl",
        "outcome",
        "hold_minutes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scenario, trades in scenario_trades.items():
            for trade in trades:
                writer.writerow(
                    {
                        "scenario": scenario,
                        "session_date": trade.session_date,
                        "entry_time": trade.entry_time,
                        "exit_time": trade.exit_time,
                        "side": trade.side,
                        "entry": trade.entry,
                        "exit": trade.exit,
                        "stop": trade.stop,
                        "target": trade.target,
                        "points": trade.points,
                        "net_pnl": trade.net_pnl,
                        "outcome": trade.outcome,
                        "hold_minutes": trade.hold_minutes,
                    }
                )


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    baseline = next((row for row in rows if row["scenario"] == "baseline"), None)
    one_tick = next((row for row in rows if row["scenario"] == "1tick_per_side"), None)
    full_conservative = next((row for row in rows if row["scenario"] == "full_conservative"), None)
    lines = [
        "# MNQ Scalp Execution Stress Report",
        "",
        "## Conclusion",
        "",
        conclusion_line(baseline, one_tick, full_conservative),
        "",
        "This report replays the same strict scalp candidate under execution assumptions that the base 1-minute OHLCV backtest cannot prove.",
        "",
        "## Candidate",
        "",
        f"- Filter: `{summary['filter_key']}`",
        f"- Selected signals: {summary['selected_signals']}",
        f"- Max daily floating-loss barrier: `${summary['max_daily_floating_loss']:.2f}`",
        "",
        "## Scenario Metrics",
        "",
    ]
    for row in rows:
        lines.append(format_row(row))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. The strict scalp has a real behavioral motif, but the edge is smaller than ordinary execution error.",
            "",
            "What can break: one tick per side, a one-bar entry delay, and same-minute exit assumptions. The mark is a story until liquidation proves it.",
            "",
            "Where hidden convexity lives: the bracket and daily cap are stopping-time rules. A tiny positive average PnL can be a short liquidity position if adverse selection appears exactly when the signal fires.",
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{summary['output_files']['metrics']}`",
            f"- Scenario trades: `{summary['output_files']['trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion_line(
    baseline: dict[str, Any] | None,
    one_tick: dict[str, Any] | None,
    full_conservative: dict[str, Any] | None,
) -> str:
    if not baseline:
        return "No baseline trades were produced, so the candidate could not be stress tested."
    if one_tick and one_tick["passes_formal_60"]:
        one_tick_text = (
            f"One tick per side still passes formally but only at "
            f"`${one_tick['all_avg_net_pnl']:.2f}` average net/trade."
        )
    elif one_tick:
        one_tick_text = (
            f"One tick per side breaks the formal pass: {one_tick['all_win_rate']:.2%} win rate, "
            f"`${one_tick['all_avg_net_pnl']:.2f}` average net/trade."
        )
    else:
        one_tick_text = "One tick per side was not tested."
    if full_conservative:
        conservative_text = (
            f"The full conservative scenario falls to {full_conservative['all_win_rate']:.2%} win rate "
            f"and `${full_conservative['all_avg_net_pnl']:.2f}` average net/trade."
        )
    else:
        conservative_text = ""
    return (
        f"Baseline is a thin formal pass: {baseline['all_trades']} trades, "
        f"{baseline['all_win_rate']:.2%} win rate, `${baseline['all_avg_net_pnl']:.2f}` average net/trade. "
        f"{one_tick_text} {conservative_text}"
    ).strip()


def format_row(row: dict[str, Any]) -> str:
    formal = "pass" if row["passes_formal_60"] else "fail"
    return (
        f"- {row['scenario']}: {formal}, trades={row['all_trades']}, "
        f"win={row['all_win_rate']:.4f}, avg=${row['all_avg_net_pnl']:.2f}, "
        f"valid={row['validation_trades']}/{row['validation_win_rate']:.4f}/"
        f"${row['validation_avg_net_pnl']:.2f}, recent={row['recent_trades']}/"
        f"{row['recent_win_rate']:.4f}/${row['recent_total_net_pnl']:.2f}, "
        f"same_bar={row['all_same_bar_exits']}/{row['all_same_bar_exit_rate']:.2%}, "
        f"dd=${row['all_max_drawdown']:.2f}, target/stop/time="
        f"{row['target_exits']}/{row['stop_exits']}/{row['time_exits']}"
    )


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
