from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable
from datetime import date, timedelta
from itertools import combinations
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_limit_order_scalp import (  # noqa: E402
    SCENARIOS,
    backtest_limit_orders,
    build_bracket_params,
    combined_row,
    group_orders,
    sort_key,
    to_native,
    write_rows,
    write_stress_trades,
)
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from stress_scalp_execution import scenario_row  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_ORDERS = ROOT_DIR / "data/research/scalp_limit_order_compact_daily65/mnq_limit_order_signals.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_limit_order_snapback_context_daily65"
DEFAULT_BASE_KEY = "snapback_limit|short|lb5_move24_wick8_off2_timeout2"
SPLIT_AT = "2026-01-01"

FilterFn = Callable[[pd.DataFrame], pd.Series]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refine a focused MNQ limit-order scalp with causal context filters."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-key", default=DEFAULT_BASE_KEY)
    parser.add_argument("--window-name", default="late")
    parser.add_argument("--entry-start-minute", type=int, default=780)
    parser.add_argument("--entry-cutoff-minute", type=int, default=920)
    parser.add_argument("--max-filter-depth", type=int, default=2)
    parser.add_argument("--min-signals", type=int, default=80)
    parser.add_argument("--min-all-trades", type=int, default=60)
    parser.add_argument("--min-validation-trades", type=int, default=20)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--review-min-win-rate", type=float, default=0.52)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--max-stop-points", type=float, default=32.0)
    parser.add_argument("--max-hold-minutes", type=int, default=5)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=65.0)
    parser.add_argument("--max-trades-per-day", type=int, default=2)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(args.orders)
    selected = orders[
        (orders["base_key"] == args.base_key)
        & (orders["minute"] >= args.entry_start_minute)
        & (orders["minute"] < args.entry_cutoff_minute)
    ].copy()
    if selected.empty:
        raise RuntimeError(f"No orders selected for {args.base_key}")
    selected = enrich_context(selected, sessions)
    signals_path = args.out_dir / "mnq_limit_order_context_signals.csv"
    selected.to_csv(signals_path, index=False)

    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=args.max_filter_depth)
    bracket_params = build_bracket_params(
        max_stop_points=args.max_stop_points,
        max_hold_minutes=args.max_hold_minutes,
    )

    rows: list[dict[str, Any]] = []
    best_trades: dict[str, Any] = {}
    best_key: tuple[Any, ...] | None = None
    total = len(filter_sets) * len(bracket_params)
    evaluated = 0
    skipped = 0
    for filter_index, filter_set in enumerate(filter_sets, start=1):
        filtered = apply_filter_set(selected, filter_set)
        if len(filtered) < args.min_signals:
            skipped += len(bracket_params)
            continue
        grouped = group_orders(filtered)
        filter_name = filter_set_name(filter_set)
        for params in bracket_params:
            evaluated += 1
            if evaluated == 1 or evaluated % 500 == 0:
                print(
                    f"limit-context {evaluated}/{total} "
                    f"(filter {filter_index}/{len(filter_sets)}, signals={len(filtered)})",
                    flush=True,
                )
            candidate = candidate_params(args, filter_name, filter_set, params, len(filtered))
            scenario_metrics: dict[str, dict[str, Any]] = {}
            scenario_trades: dict[str, Any] = {}
            for scenario in SCENARIOS:
                trades = backtest_limit_orders(
                    grouped,
                    sessions,
                    candidate,
                    scenario,
                    max_daily_floating_loss=args.max_daily_floating_loss,
                    realized_daily_loss_limit=args.realized_daily_loss_limit,
                    max_trades_per_day=args.max_trades_per_day,
                )
                scenario_trades[scenario["name"]] = trades
                scenario_metrics[scenario["name"]] = scenario_row(scenario, trades, split_date, recent_start)
            row = combined_row(candidate, scenario_metrics, args)
            rows.append(row)
            key = sort_key(row)
            if best_key is None or key > best_key:
                best_key = key
                best_trades = scenario_trades

    rows.sort(key=sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_limit_order_context_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_limit_order_context_top_trades.csv"
    if rows:
        top = rows[0]
        filtered = apply_filter_set(selected, parse_filter_set(top["filter_spec"]))
        grouped = group_orders(filtered)
        top_trades = {}
        for scenario in SCENARIOS:
            top_trades[scenario["name"]] = backtest_limit_orders(
                grouped,
                sessions,
                top,
                scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
                realized_daily_loss_limit=args.realized_daily_loss_limit,
                max_trades_per_day=args.max_trades_per_day,
            )
        write_stress_trades(trades_path, top_trades)
    elif best_trades:
        write_stress_trades(trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "orders": str(args.orders),
        "base_key": args.base_key,
        "window_name": args.window_name,
        "selected_signals": len(selected),
        "filter_sets": len(filter_sets),
        "bracket_params": len(bracket_params),
        "tested_candidates": len(rows),
        "skipped_candidates": skipped,
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "formal_robust_passes": sum(1 for row in rows if row["formal_robust_pass"]),
        "review_robust_passes": sum(1 for row in rows if row["review_robust_pass"]),
        "full_conservative_formal_passes": sum(1 for row in rows if row["full_conservative_formal_pass"]),
        "full_conservative_positive_rows": sum(1 for row in rows if row["positive_full_conservative"]),
        "all_scenario_positive_rows": sum(1 for row in rows if row["positive_all_scenarios"]),
        "target": {
            "entry_start_minute": args.entry_start_minute,
            "entry_cutoff_minute": args.entry_cutoff_minute,
            "max_filter_depth": args.max_filter_depth,
            "min_signals": args.min_signals,
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "review_min_win_rate": args.review_min_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "max_stop_points": args.max_stop_points,
            "max_hold_minutes": args.max_hold_minutes,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "realized_daily_loss_limit": args.realized_daily_loss_limit,
            "max_trades_per_day": args.max_trades_per_day,
        },
        "top_candidates": rows[:20],
        "output_files": {
            "signals": str(signals_path),
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_limit_order_context_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_limit_order_context_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.out_dir / "mnq_limit_order_context_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def enrich_context(orders: pd.DataFrame, sessions: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for row in orders.to_dict("records"):
        session = sessions[str(row["session_date"])]
        index = int(row["signal_index"])
        first_30_end = first_index_at_or_after(session, 600)
        first_hour_end = first_index_at_or_after(session, 630)
        first_30_slice_end = max(1, first_30_end if first_30_end is not None else min(len(session), 30))
        first_hour_index = first_hour_end if first_hour_end is not None else min(len(session) - 1, 60)
        running_high = max(float(session.high[item]) for item in range(0, index + 1))
        running_low = min(float(session.low[item]) for item in range(0, index + 1))
        bar_range = max(0.0, float(session.high[index]) - float(session.low[index]))
        close_pos = 0.5 if bar_range == 0.0 else (float(session.close[index]) - float(session.low[index])) / bar_range
        enriched = {
            **row,
            "opening_range_30": max(float(session.high[item]) for item in range(first_30_slice_end))
            - min(float(session.low[item]) for item in range(first_30_slice_end)),
            "first_hour_move": float(session.close[first_hour_index]) - float(session.open[0]),
            "day_range_to_signal": running_high - running_low,
            "distance_from_day_high": running_high - float(session.close[index]),
            "distance_from_day_low": float(session.close[index]) - running_low,
            "body": safe_value(session.body, index),
            "upper_wick": safe_value(session.upper_wick, index),
            "lower_wick": safe_value(session.lower_wick, index),
            "close_pos": close_pos,
        }
        rows.append(enriched)
    return pd.DataFrame(rows).sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def first_index_at_or_after(session: Any, minute: int) -> int | None:
    for index, value in enumerate(session.minute):
        if int(value) >= minute:
            return index
    return None


def safe_value(values: Any, index: int) -> float:
    if values is None:
        return 0.0
    value = float(values[index])
    if not math.isfinite(value):
        return 0.0
    return value


def build_atomic_filters() -> list[dict[str, Any]]:
    return [
        spec("late_early", "time", lambda f: f["minute"].between(780, 839)),
        spec("late_mid", "time", lambda f: f["minute"].between(840, 879)),
        spec("late_last40", "time", lambda f: f["minute"].between(880, 919)),
        spec("vol_ge100", "volume", lambda f: f["volume_ratio"] >= 1.00),
        spec("vol_ge120", "volume", lambda f: f["volume_ratio"] >= 1.20),
        spec("vol_ge150", "volume", lambda f: f["volume_ratio"] >= 1.50),
        spec("vol_le120", "volume", lambda f: f["volume_ratio"] <= 1.20),
        spec("vwap_above", "vwap", lambda f: f["vwap_distance"] >= 0.0),
        spec("vwap_below", "vwap", lambda f: f["vwap_distance"] < 0.0),
        spec("vwap_above80", "vwap", lambda f: f["vwap_distance"] >= 80.0),
        spec("vwap_below80", "vwap", lambda f: f["vwap_distance"] <= -80.0),
        spec("ema_up", "ema", lambda f: f["ema_diff"] >= 0.0),
        spec("ema_down", "ema", lambda f: f["ema_diff"] < 0.0),
        spec("session_up100", "session_move", lambda f: f["session_move"] >= 100.0),
        spec("session_down100", "session_move", lambda f: f["session_move"] <= -100.0),
        spec("session_abs200", "session_move", lambda f: f["session_move"].abs() >= 200.0),
        spec("first_hour_up80", "first_hour", lambda f: f["first_hour_move"] >= 80.0),
        spec("first_hour_down80", "first_hour", lambda f: f["first_hour_move"] <= -80.0),
        spec("or120", "opening_range", lambda f: f["opening_range_30"] >= 120.0),
        spec("or200", "opening_range", lambda f: f["opening_range_30"] >= 200.0),
        spec("day_range240", "day_range", lambda f: f["day_range_to_signal"] >= 240.0),
        spec("day_range360", "day_range", lambda f: f["day_range_to_signal"] >= 360.0),
        spec("near_day_high40", "day_location", lambda f: f["distance_from_day_high"] <= 40.0),
        spec("near_day_high80", "day_location", lambda f: f["distance_from_day_high"] <= 80.0),
        spec("far_from_day_low200", "day_location", lambda f: f["distance_from_day_low"] >= 200.0),
        spec("prev10_ge40", "prev10", lambda f: f["prev_10_move"] >= 40.0),
        spec("prev10_ge60", "prev10", lambda f: f["prev_10_move"] >= 60.0),
        spec("upper_wick12", "wick", lambda f: f["upper_wick"] >= 12.0),
        spec("upper_wick16", "wick", lambda f: f["upper_wick"] >= 16.0),
        spec("body_le16", "body", lambda f: f["body"] <= 16.0),
        spec("body_ge8", "body", lambda f: f["body"] >= 8.0),
        spec("weak_close", "close_pos", lambda f: f["close_pos"] <= 0.35),
        spec("mid_close", "close_pos", lambda f: f["close_pos"].between(0.35, 0.65)),
    ]


def spec(name: str, category: str, fn: FilterFn) -> dict[str, Any]:
    return {"name": name, "category": category, "fn": fn}


def build_filter_sets(filters: list[dict[str, Any]], max_depth: int) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = [[]]
    for depth in range(1, max(0, max_depth) + 1):
        for combo in combinations(filters, depth):
            categories = [item["category"] for item in combo]
            if len(categories) != len(set(categories)):
                continue
            rows.append(list(combo))
    return rows


def apply_filter_set(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    subset = frame
    for item in filters:
        subset = subset[item["fn"](subset)]
        if subset.empty:
            break
    return subset.sort_values(["session_date", "signal_index", "limit_price"]).reset_index(drop=True)


def filter_set_name(filters: list[dict[str, Any]]) -> str:
    if not filters:
        return "base"
    return "+".join(item["name"] for item in filters)


def parse_filter_set(value: str) -> list[dict[str, Any]]:
    if value == "base":
        return []
    by_name = {item["name"]: item for item in build_atomic_filters()}
    return [by_name[name] for name in value.split("+") if name in by_name]


def candidate_params(
    args: argparse.Namespace,
    filter_name: str,
    filters: list[dict[str, Any]],
    params: dict[str, Any],
    signal_count: int,
) -> dict[str, Any]:
    motif, side, variant = args.base_key.split("|", 2)
    filter_key = (
        f"limit_order_context|{args.base_key}|{args.window_name}|{filter_name}|"
        f"target={params['target_points']}|stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )
    return {
        "filter_key": filter_key,
        "filter_spec": filter_name,
        "filter_categories": "+".join(item["category"] for item in filters) if filters else "base",
        "base_key": args.base_key,
        "motif": motif,
        "variant": variant,
        "side": side,
        "window_name": args.window_name,
        "entry_start_minute": args.entry_start_minute,
        "entry_cutoff_minute": args.entry_cutoff_minute,
        "signal_count": signal_count,
        "target_points": params["target_points"],
        "stop_points": params["stop_points"],
        "max_hold_minutes": params["max_hold_minutes"],
        "target_stop_ratio": params["target_stop_ratio"],
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "realized_daily_loss_limit": args.realized_daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
    }


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top = rows[0] if rows else None
    positive_all = next((row for row in rows if row["positive_all_scenarios"]), None)
    full_formal = next((row for row in rows if row["full_conservative_formal_pass"]), None)
    lines = [
        "# MNQ Limit-Order Context Refinement Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top),
        "",
        "This focused refinement starts from one limit-order snapback base and applies only causal context filters known at the signal bar.",
        "",
        "## Summary",
        "",
        f"- Base key: `{summary['base_key']}`",
        f"- Selected signals: {summary['selected_signals']}",
        f"- Filter sets: {summary['filter_sets']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Formal robust passes: {summary['formal_robust_passes']}",
        f"- Review robust passes: {summary['review_robust_passes']}",
        f"- Full-conservative formal passes: {summary['full_conservative_formal_passes']}",
        f"- Full-conservative positive rows: {summary['full_conservative_positive_rows']}",
        f"- All-scenario positive rows: {summary['all_scenario_positive_rows']}",
        "",
        "## Top Candidate",
        "",
        format_candidate(top),
        "",
        "## First Full-Conservative Formal Candidate",
        "",
        format_candidate(full_formal),
        "",
        "## First All-Scenario Positive Candidate",
        "",
        format_candidate(positive_all),
        "",
        "## Top 15",
        "",
    ]
    for index, row in enumerate(rows[:15], start=1):
        lines.append(format_compact_candidate(index, row))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is still a manufacturing problem. Context filters can remove bad fills, but they can also overfit the few days where limit orders worked unusually well. The edge must survive full-conservative replay and remain present outside the recent window.",
            "",
            "## Artifacts",
            "",
            f"- Signals: `{summary['output_files']['signals']}`",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Top trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(summary: dict[str, Any], top: dict[str, Any] | None) -> str:
    if summary["full_conservative_formal_passes"] > 0:
        return "At least one context-filtered limit-order scalp survives full-conservative formal replay; inspect whether it is real or a thin recent-regime artifact."
    if summary["formal_robust_passes"] > 0:
        return "Core queue/no-same-bar stress improves, but full-conservative replay is still the binding gate."
    if top:
        return "Context filters did not promote the limit-order snapback into a deployable scalp."
    return "No context candidates were evaluated."


def format_candidate(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row['filter_key']}`",
            f"- Signals: {int(row['signal_count'])} | target/stop/hold: {row['target_points']}/{row['stop_points']}/{row['max_hold_minutes']}",
            f"- Flags: formal={row['formal_robust_pass']}, full_conservative_formal={row['full_conservative_formal_pass']}, positive_all={row['positive_all_scenarios']}",
            f"- Queue 1tick: {scenario_text(row, 'queue_1tick')}",
            f"- No same-bar: {scenario_text(row, 'no_same_bar')}",
            f"- Queue 2tick: {scenario_text(row, 'queue_2tick')}",
            f"- Full conservative: {scenario_text(row, 'full_conservative')}",
        ]
    )


def format_compact_candidate(index: int, row: dict[str, Any]) -> str:
    return (
        f"- {index}. `{row['filter_spec']}` target={row['target_points']}/"
        f"stop={row['stop_points']}/hold={row['max_hold_minutes']} "
        f"| formal={row['formal_robust_pass']} full_cons={row['full_conservative_formal_pass']} "
        f"| min_all_avg=${row['min_all_scenario_avg_net_pnl']:.2f} "
        f"full_cons={int(row['full_conservative_all_trades'])}/"
        f"{float(row['full_conservative_all_win_rate']):.2%}/"
        f"${float(row['full_conservative_all_avg_net_pnl']):.2f}"
    )


def scenario_text(row: dict[str, Any], prefix: str) -> str:
    return (
        f"{int(row[f'{prefix}_all_trades'])} trades, "
        f"{float(row[f'{prefix}_all_win_rate']):.2%} win, "
        f"${float(row[f'{prefix}_all_avg_net_pnl']):.2f} avg, "
        f"valid {int(row[f'{prefix}_validation_trades'])}/"
        f"{float(row[f'{prefix}_validation_win_rate']):.2%}/"
        f"${float(row[f'{prefix}_validation_avg_net_pnl']):.2f}, "
        f"recent ${float(row[f'{prefix}_recent_total_net_pnl']):.2f}"
    )


if __name__ == "__main__":
    raise SystemExit(main())
