from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterable
from datetime import date, timedelta
from itertools import combinations, product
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

from nugget.strategy_research import COMMISSION_PER_SIDE, Trade, load_rth_sessions  # noqa: E402
from mine_scalp_idea_lab import group_signals  # noqa: E402
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from stress_scalp_execution import backtest_execution_scenario, scenario_row, write_stress_trades  # noqa: E402


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_SIGNALS = ROOT_DIR / "data/research/scalp_idea_lab_broad_causal/mnq_scalp_idea_signals.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_liquidity_sweep_refine"
SPLIT_AT = "2026-01-01"
ROUND_TRIP_COMMISSION = COMMISSION_PER_SIDE * 2


SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "baseline",
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "one_tick",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "no_same_bar",
        "slippage_ticks_per_side": 0,
        "entry_delay_bars": 0,
        "no_same_bar_exit": True,
        "stop_gap_to_open": False,
    },
    {
        "name": "two_tick",
        "slippage_ticks_per_side": 2,
        "entry_delay_bars": 0,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "delay_1bar_1tick",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 1,
        "no_same_bar_exit": False,
        "stop_gap_to_open": False,
    },
    {
        "name": "full_conservative",
        "slippage_ticks_per_side": 1,
        "entry_delay_bars": 1,
        "no_same_bar_exit": True,
        "stop_gap_to_open": True,
    },
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refine the broad-causal OR120 liquidity-sweep scalp lead with causal subfilters."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--motif", default="liquidity_sweep_reclaim")
    parser.add_argument("--side", default="long")
    parser.add_argument("--variant", default="lb10_buf4_wick8")
    parser.add_argument("--lookback", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=4.0)
    parser.add_argument("--entry-start-minute", type=int, default=575)
    parser.add_argument("--entry-cutoff-minute", type=int, default=630)
    parser.add_argument("--min-opening-range", type=float, default=120.0)
    parser.add_argument("--max-stop-points", type=float, default=40.0)
    parser.add_argument("--max-filter-depth", type=int, default=2)
    parser.add_argument("--min-all-trades", type=int, default=180)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--review-min-win-rate", type=float, default=0.52)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=0.0)
    parser.add_argument("--max-trades-per-day", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    signals = pd.read_csv(args.signals)
    base = base_signals(signals, args)
    filter_sets = build_filter_sets(build_atomic_filters(), max_depth=args.max_filter_depth)
    bracket_params = build_bracket_params(max_stop_points=args.max_stop_points)

    rows: list[dict[str, Any]] = []
    best_trades: dict[str, list[Trade]] = {}
    best_row_key: tuple[Any, ...] | None = None

    total = len(filter_sets) * len(bracket_params)
    evaluated = 0
    skipped_thin = 0
    for filter_index, filter_set in enumerate(filter_sets, start=1):
        filtered = apply_filter_set(base, filter_set)
        if len(filtered) < args.min_all_trades:
            skipped_thin += len(bracket_params)
            continue
        grouped = group_signals(filtered)
        filter_name = filter_set_name(filter_set)
        for params in bracket_params:
            evaluated += 1
            if evaluated == 1 or evaluated % 500 == 0:
                print(
                    f"liquidity refine {evaluated}/{total} "
                    f"(filter {filter_index}/{len(filter_sets)}, rows={len(filtered)})",
                    flush=True,
                )
            candidate = candidate_params(args, filter_name, params, filter_set)
            scenario_metrics: dict[str, dict[str, Any]] = {}
            scenario_trades: dict[str, list[Trade]] = {}
            for scenario in SCENARIOS:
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
                scenario_metrics[scenario["name"]] = scenario_row(scenario, trades, split_date, recent_start)
            row = combined_row(candidate, scenario_metrics, args, signal_count=len(filtered))
            rows.append(row)
            key = refine_sort_key(row)
            if best_row_key is None or key > best_row_key:
                best_row_key = key
                best_trades = scenario_trades

    rows.sort(key=refine_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_liquidity_sweep_refine_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_liquidity_sweep_refine_top_trades.csv"
    if rows:
        top = rows[0]
        top_filter_set = parse_filter_set(top.get("filter_spec", ""))
        top_filtered = apply_filter_set(base, top_filter_set)
        grouped = group_signals(top_filtered)
        top_candidate = dict(top)
        best_trades = {
            scenario["name"]: backtest_execution_scenario(
                grouped,
                sessions,
                top_candidate,
                scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
                realized_daily_loss_limit=args.realized_daily_loss_limit,
                max_trades_per_day=args.max_trades_per_day,
            )
            for scenario in SCENARIOS
        }
        write_stress_trades(trades_path, best_trades)

    summary = {
        "data": str(args.data),
        "signals": str(args.signals),
        "base": {
            "motif": args.motif,
            "side": args.side,
            "variant": args.variant,
            "lookback": args.lookback,
            "threshold": args.threshold,
            "entry_start_minute": args.entry_start_minute,
            "entry_cutoff_minute": args.entry_cutoff_minute,
            "min_opening_range": args.min_opening_range,
            "signals": len(base),
        },
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "review_min_win_rate": args.review_min_win_rate,
            "round_trip_commission": ROUND_TRIP_COMMISSION,
            "max_daily_floating_loss": args.max_daily_floating_loss,
            "realized_daily_loss_limit": args.realized_daily_loss_limit,
            "max_trades_per_day": args.max_trades_per_day,
            "max_stop_points": args.max_stop_points,
        },
        "filter_sets": len(filter_sets),
        "bracket_params": len(bracket_params),
        "tested_candidates": len(rows),
        "skipped_thin_candidates": skipped_thin,
        "formal_robust_passes": sum(1 for row in rows if row["formal_robust_pass"]),
        "review_robust_passes": sum(1 for row in rows if row["review_robust_pass"]),
        "positive_core_rows": sum(1 for row in rows if row["positive_core"]),
        "positive_core_validation_rows": sum(1 for row in rows if row["positive_core_validation"]),
        "positive_full_conservative_rows": sum(1 for row in rows if row["positive_full_conservative"]),
        "top_candidates": rows[:20],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_liquidity_sweep_refine_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_liquidity_sweep_refine_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_liquidity_sweep_refine_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def base_signals(signals: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    frame = signals[
        (signals["motif"] == args.motif)
        & (signals["side"] == args.side)
        & (signals["variant"] == args.variant)
        & (signals["lookback"] == args.lookback)
        & (signals["threshold"] == args.threshold)
        & (signals["minute"] >= args.entry_start_minute)
        & (signals["minute"] < args.entry_cutoff_minute)
        & (signals["available_opening_range"] >= args.min_opening_range)
    ].copy()
    return frame.sort_values(["session_date", "entry_index"]).reset_index(drop=True)


def build_bracket_params(*, max_stop_points: float) -> list[dict[str, Any]]:
    rows = []
    for target_points, stop_points, max_hold_minutes in product(
        (20.0, 24.0, 28.0, 32.0, 40.0),
        (24.0, 28.0, 32.0, 40.0),
        (2, 3, 5, 8),
    ):
        if stop_points > max_stop_points:
            continue
        if target_points / stop_points < 0.60:
            continue
        rows.append(
            {
                "target_points": target_points,
                "stop_points": stop_points,
                "max_hold_minutes": max_hold_minutes,
                "target_stop_ratio": round(target_points / stop_points, 4),
            }
        )
    return rows


def build_atomic_filters() -> list[dict[str, Any]]:
    specs = [
        spec("m580_595", "minute", ("minute", ">=", 580), ("minute", "<", 595)),
        spec("m580_605", "minute", ("minute", ">=", 580), ("minute", "<", 605)),
        spec("m590_615", "minute", ("minute", ">=", 590), ("minute", "<", 615)),
        spec("m600_630", "minute", ("minute", ">=", 600), ("minute", "<", 630)),
        spec("m610_630", "minute", ("minute", ">=", 610), ("minute", "<", 630)),
        spec("or140", "or", ("available_opening_range", ">=", 140.0)),
        spec("or160", "or", ("available_opening_range", ">=", 160.0)),
        spec("or180", "or", ("available_opening_range", ">=", 180.0)),
        spec("or120_180", "or", ("available_opening_range", ">=", 120.0), ("available_opening_range", "<", 180.0)),
        spec("or140_220", "or", ("available_opening_range", ">=", 140.0), ("available_opening_range", "<", 220.0)),
        spec("or180_280", "or", ("available_opening_range", ">=", 180.0), ("available_opening_range", "<", 280.0)),
        spec("or220plus", "or", ("available_opening_range", ">=", 220.0)),
        spec("session_down40", "session_move", ("session_move_to_signal", "<=", -40.0)),
        spec("session_down80", "session_move", ("session_move_to_signal", "<=", -80.0)),
        spec(
            "session_down180_20",
            "session_move",
            ("session_move_to_signal", ">=", -180.0),
            ("session_move_to_signal", "<=", -20.0),
        ),
        spec(
            "session_down120_up40",
            "session_move",
            ("session_move_to_signal", ">=", -120.0),
            ("session_move_to_signal", "<=", 40.0),
        ),
        spec("prev10_down40", "prev10", ("prev_10_move", "<=", -40.0)),
        spec("prev10_down60", "prev10", ("prev_10_move", "<=", -60.0)),
        spec("prev10_not_crash", "prev10", ("prev_10_move", ">=", -90.0)),
        spec("prev30_down60", "prev30", ("prev_30_move", "<=", -60.0)),
        spec("prev30_down100", "prev30", ("prev_30_move", "<=", -100.0)),
        spec("prev30_not_crash", "prev30", ("prev_30_move", ">=", -170.0)),
        spec("below_vwap", "vwap", ("vwap_distance", "<=", 0.0)),
        spec("deep_below_vwap", "vwap", ("vwap_distance", "<=", -50.0)),
        spec("near_vwap", "vwap", ("vwap_distance", ">=", -60.0), ("vwap_distance", "<=", 20.0)),
        spec("ema_down", "ema", ("ema_diff", "<=", 0.0)),
        spec("strong_ema_down", "ema", ("ema_diff", "<=", -20.0)),
        spec("not_too_ema_down", "ema", ("ema_diff", ">=", -40.0)),
        spec("vol090", "volume", ("volume_ratio", ">=", 0.90)),
        spec("vol110", "volume", ("volume_ratio", ">=", 1.10)),
        spec("vol130", "volume", ("volume_ratio", ">=", 1.30)),
        spec("vol_calm120", "volume", ("volume_ratio", "<=", 1.20)),
        spec("vol_calm130", "volume", ("volume_ratio", "<=", 1.30)),
        spec("vol_calm140", "volume", ("volume_ratio", "<=", 1.40)),
        spec("wick12", "wick", ("lower_wick", ">=", 12.0)),
        spec("wick16", "wick", ("lower_wick", ">=", 16.0)),
        spec("wick20", "wick", ("lower_wick", ">=", 20.0)),
        spec("body4", "body", ("body", ">=", 4.0)),
        spec("body8", "body", ("body", ">=", 8.0)),
        spec("body_le16", "body", ("body", "<=", 16.0)),
        spec("body2_24", "body", ("body", ">=", 2.0), ("body", "<=", 24.0)),
    ]
    return specs


def spec(name: str, category: str, *conditions: tuple[str, str, Any]) -> dict[str, Any]:
    return {"name": name, "category": category, "conditions": list(conditions)}


def build_filter_sets(filters: list[dict[str, Any]], max_depth: int) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = [[]]
    max_depth = max(0, max_depth)
    for depth in range(1, max_depth + 1):
        for combo in combinations(filters, depth):
            categories = [item["category"] for item in combo]
            if len(categories) != len(set(categories)):
                continue
            rows.append(list(combo))
    return rows


def apply_filter_set(frame: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    subset = frame
    for item in filters:
        for column, operator, value in item["conditions"]:
            if operator == ">=":
                subset = subset[subset[column] >= value]
            elif operator == ">":
                subset = subset[subset[column] > value]
            elif operator == "<=":
                subset = subset[subset[column] <= value]
            elif operator == "<":
                subset = subset[subset[column] < value]
            elif operator == "==":
                subset = subset[subset[column] == value]
            else:
                raise ValueError(f"Unsupported operator {operator!r}")
            if subset.empty:
                break
        if subset.empty:
            break
    return subset


def filter_set_name(filters: list[dict[str, Any]]) -> str:
    if not filters:
        return "base"
    return "+".join(str(item["name"]) for item in filters)


def parse_filter_set(value: str) -> list[dict[str, Any]]:
    if not value or value == "base":
        return []
    by_name = {item["name"]: item for item in build_atomic_filters()}
    return [by_name[name] for name in value.split("+") if name in by_name]


def candidate_params(
    args: argparse.Namespace,
    filter_name: str,
    params: dict[str, Any],
    filter_set: list[dict[str, Any]],
) -> dict[str, Any]:
    filter_key = (
        f"{args.motif}|{args.side}|{args.variant}|{args.lookback}|{args.threshold}|"
        f"or{args.min_opening_range:g}|{args.entry_start_minute}|{args.entry_cutoff_minute}|"
        f"{filter_name}|target={params['target_points']}|stop={params['stop_points']}|hold={params['max_hold_minutes']}"
    )
    return {
        "filter_key": filter_key,
        "filter_spec": filter_name,
        "filter_conditions": json.dumps([item["conditions"] for item in filter_set], sort_keys=True),
        "motif": args.motif,
        "side": args.side,
        "variant": args.variant,
        "lookback": args.lookback,
        "threshold": args.threshold,
        "entry_start_minute": args.entry_start_minute,
        "entry_cutoff_minute": args.entry_cutoff_minute,
        "min_opening_range": args.min_opening_range,
        "target_points": params["target_points"],
        "stop_points": params["stop_points"],
        "max_hold_minutes": params["max_hold_minutes"],
        "target_stop_ratio": params["target_stop_ratio"],
    }


def combined_row(
    candidate: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    *,
    signal_count: int,
) -> dict[str, Any]:
    row = {key: to_native(value) for key, value in candidate.items()}
    row["signal_count"] = signal_count
    scenario_passes = {}
    for name, scenario_metrics in metrics.items():
        prefix_metrics(row, name, scenario_metrics)
        scenario_passes[name] = passes_targets(scenario_metrics, args)

    core_names = ("one_tick", "no_same_bar", "two_tick")
    extended_core_names = ("one_tick", "no_same_bar", "two_tick", "delay_1bar_1tick")
    row["formal_robust_pass"] = all(scenario_passes[name] for name in core_names)
    row["delay_resilient_pass"] = all(
        scenario_passes[name] for name in ("one_tick", "no_same_bar", "delay_1bar_1tick")
    )
    row["review_robust_pass"] = review_pass(metrics, args, core_names)
    row["delay_review_pass"] = review_pass(metrics, args, extended_core_names)
    row["full_conservative_formal_pass"] = scenario_passes["full_conservative"]
    row["min_core_avg_net_pnl"] = round(
        min(float(metrics[name]["all_avg_net_pnl"]) for name in extended_core_names),
        4,
    )
    row["min_core_win_rate"] = round(min(float(metrics[name]["all_win_rate"]) for name in extended_core_names), 4)
    row["min_core_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in extended_core_names),
        4,
    )
    row["min_core_validation_win_rate"] = round(
        min(float(metrics[name]["validation_win_rate"]) for name in extended_core_names),
        4,
    )
    row["min_core_recent_total_net_pnl"] = round(
        min(float(metrics[name]["recent_total_net_pnl"]) for name in extended_core_names),
        4,
    )
    row["positive_core"] = row["min_core_avg_net_pnl"] > 0
    row["positive_core_validation"] = (
        row["min_core_avg_net_pnl"] > 0
        and row["min_core_validation_avg_net_pnl"] > 0
        and row["min_core_recent_total_net_pnl"] > 0
    )
    row["positive_full_conservative"] = (
        float(metrics["full_conservative"]["all_avg_net_pnl"]) > 0
        and float(metrics["full_conservative"]["validation_avg_net_pnl"]) > 0
        and float(metrics["full_conservative"]["recent_total_net_pnl"]) > 0
    )
    row["scenario_pass_count"] = sum(1 for passed in scenario_passes.values() if passed)
    return row


def prefix_metrics(row: dict[str, Any], prefix: str, metrics: dict[str, Any]) -> None:
    for key, value in metrics.items():
        if key in {
            "scenario",
            "slippage_ticks_per_side",
            "entry_delay_bars",
            "no_same_bar_exit",
            "stop_gap_to_open",
        }:
            continue
        row[f"{prefix}_{key}"] = to_native(value)


def passes_targets(metrics: dict[str, Any], args: argparse.Namespace) -> bool:
    return (
        int(metrics["all_trades"]) >= args.min_all_trades
        and int(metrics["validation_trades"]) >= args.min_validation_trades
        and float(metrics["all_win_rate"]) >= args.target_win_rate
        and float(metrics["validation_win_rate"]) >= args.target_win_rate
        and float(metrics["all_avg_net_pnl"]) > 0
        and float(metrics["validation_avg_net_pnl"]) > 0
    )


def review_pass(
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    scenario_names: Iterable[str],
) -> bool:
    for name in scenario_names:
        item = metrics[name]
        if int(item["all_trades"]) < args.min_all_trades:
            return False
        if int(item["validation_trades"]) < args.min_validation_trades:
            return False
        if float(item["all_win_rate"]) < args.review_min_win_rate:
            return False
        if float(item["validation_win_rate"]) < args.review_min_win_rate:
            return False
        if float(item["all_avg_net_pnl"]) <= 0:
            return False
        if float(item["validation_avg_net_pnl"]) <= 0:
            return False
    return True


def refine_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("formal_robust_pass", False),
        row.get("delay_resilient_pass", False),
        row.get("delay_review_pass", False),
        row.get("review_robust_pass", False),
        row.get("positive_full_conservative", False),
        row.get("positive_core_validation", False),
        row.get("positive_core", False),
        row.get("scenario_pass_count", 0),
        row.get("full_conservative_all_avg_net_pnl", -999999.0),
        row.get("min_core_avg_net_pnl", -999999.0),
        row.get("min_core_validation_avg_net_pnl", -999999.0),
        row.get("min_core_recent_total_net_pnl", -999999.0),
        -float(row.get("one_tick_recent_same_bar_exit_rate", 1.0)),
        -float(row.get("one_tick_all_same_bar_exit_rate", 1.0)),
        row.get("one_tick_all_avg_net_pnl", -999999.0),
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(to_native(row))


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    top = rows[0] if rows else None
    positive_core = next((row for row in rows if row.get("positive_core_validation")), None)
    full_cons = next((row for row in rows if row.get("positive_full_conservative")), None)
    lines = [
        "# MNQ Liquidity Sweep Scalp Refine Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top, positive_core, full_cons),
        "",
        "This search starts from the broad-causal post-open long liquidity-sweep lead and adds only signal-time filters: time bucket, available opening range, session move to signal, prior 10/30-minute move, VWAP/EMA position, volume ratio, body, and lower wick.",
        "",
        "## Summary",
        "",
        f"- Base signals: {summary['base']['signals']}",
        f"- Filter sets: {summary['filter_sets']}",
        f"- Bracket params: {summary['bracket_params']}",
        f"- Tested candidates: {summary['tested_candidates']}",
        f"- Configured gate: all>={summary['target']['min_all_trades']} trades, validation>={summary['target']['min_validation_trades']} trades, win>={summary['target']['target_win_rate']:.0%}, avg>0, stop<={summary['target']['max_stop_points']:g}",
        f"- Path controls: max trades/day={summary['target']['max_trades_per_day']}, realized daily loss limit=${summary['target']['realized_daily_loss_limit']:g}, floating loss cap=${summary['target']['max_daily_floating_loss']:g}",
        f"- Formal robust passes under configured gate: {summary['formal_robust_passes']}",
        f"- Review robust passes: {summary['review_robust_passes']}",
        f"- Positive core rows: {summary['positive_core_rows']}",
        f"- Positive core + validation rows: {summary['positive_core_validation_rows']}",
        f"- Positive full-conservative rows: {summary['positive_full_conservative_rows']}",
        "",
        "## Top Candidate",
        "",
        format_candidate(top),
        "",
        "## Best Positive-Core Candidate",
        "",
        format_candidate(positive_core),
        "",
        "## Best Full-Conservative Candidate",
        "",
        format_candidate(full_cons),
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
            "This remains a path-dependent bracket scalp. The useful test is whether it still earns after no-same-bar, two-tick, and one-bar-delay replay. A high recent PnL number alone is not enough because the stop/target process can be flipped by queue priority and entry delay.",
            "",
            "## Artifacts",
            "",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Top scenario trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(
    summary: dict[str, Any],
    top: dict[str, Any] | None,
    positive_core: dict[str, Any] | None,
    full_cons: dict[str, Any] | None,
) -> str:
    if summary["formal_robust_passes"] > 0:
        return "At least one liquidity-sweep refinement survives the configured 60% robust gate; it needs stricter sample-size checks and visual trade review before promotion."
    if summary["review_robust_passes"] > 0:
        return "No 60% formal robust liquidity-sweep refinement exists, but at least one lower-threshold review candidate survives core execution checks."
    if positive_core:
        return "No deployable 60% refinement exists, but a lower-win positive-core liquidity-sweep structure remains useful as a research substrate."
    if full_cons:
        return "No core-positive refinement exists, but at least one row survives full-conservative average/validation/recent tests; inspect it for path artifacts."
    if top:
        return "The liquidity-sweep refinement did not find a robust candidate; the top row still loses in at least one core scenario."
    return "No candidates were evaluated."


def format_candidate(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row.get('filter_key', '')}`",
            f"- Signals: {row.get('signal_count', 0)} | target/stop/hold: {row.get('target_points')}/{row.get('stop_points')}/{row.get('max_hold_minutes')}",
            f"- Flags: formal={row.get('formal_robust_pass')}, review={row.get('review_robust_pass')}, delay_review={row.get('delay_review_pass')}, positive_core_validation={row.get('positive_core_validation')}, full_conservative_positive={row.get('positive_full_conservative')}",
            f"- Min core: avg=${float(row.get('min_core_avg_net_pnl', 0.0)):.2f}, valid_avg=${float(row.get('min_core_validation_avg_net_pnl', 0.0)):.2f}, recent=${float(row.get('min_core_recent_total_net_pnl', 0.0)):.2f}, win={float(row.get('min_core_win_rate', 0.0)):.2%}",
            f"- One tick: {scenario_text(row, 'one_tick')}",
            f"- No same-bar: {scenario_text(row, 'no_same_bar')}",
            f"- Two tick: {scenario_text(row, 'two_tick')}",
            f"- Delay 1bar + 1tick: {scenario_text(row, 'delay_1bar_1tick')}",
            f"- Full conservative: {scenario_text(row, 'full_conservative')}",
        ]
    )


def format_compact_candidate(index: int, row: dict[str, Any]) -> str:
    return (
        f"- {index}. `{row.get('filter_spec', 'base')}` target={row.get('target_points')}/"
        f"stop={row.get('stop_points')}/hold={row.get('max_hold_minutes')} | "
        f"signals={row.get('signal_count')} | formal={row.get('formal_robust_pass')} "
        f"review={row.get('review_robust_pass')} core_valid={row.get('positive_core_validation')} | "
        f"min_core_avg=${float(row.get('min_core_avg_net_pnl', 0.0)):.2f} "
        f"min_valid=${float(row.get('min_core_validation_avg_net_pnl', 0.0)):.2f} "
        f"full_cons=${float(row.get('full_conservative_all_avg_net_pnl', 0.0)):.2f}"
    )


def scenario_text(row: dict[str, Any], prefix: str) -> str:
    return (
        f"{int(row.get(f'{prefix}_all_trades', 0))} trades, "
        f"{float(row.get(f'{prefix}_all_win_rate', 0.0)):.2%} win, "
        f"${float(row.get(f'{prefix}_all_avg_net_pnl', 0.0)):.2f} avg, "
        f"valid {int(row.get(f'{prefix}_validation_trades', 0))}/"
        f"{float(row.get(f'{prefix}_validation_win_rate', 0.0)):.2%}/"
        f"${float(row.get(f'{prefix}_validation_avg_net_pnl', 0.0)):.2f}, "
        f"recent ${float(row.get(f'{prefix}_recent_total_net_pnl', 0.0)):.2f}, "
        f"samebar {int(row.get(f'{prefix}_all_same_bar_exits', 0))}/"
        f"{float(row.get(f'{prefix}_all_same_bar_exit_rate', 0.0)):.0%}"
    )


def to_native(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_native(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_native(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 10)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
