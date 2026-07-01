from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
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

from nugget.strategy_research import COMMISSION_PER_SIDE, Trade, load_rth_sessions  # noqa: E402
from mine_scalp_idea_lab import apply_base_filter, group_signals  # noqa: E402
from mine_scalp_motifs import split_sessions_by_date  # noqa: E402
from stress_scalp_execution import (  # noqa: E402
    backtest_execution_scenario,
    scenario_row,
    write_stress_trades,
)


DEFAULT_DATA = ROOT_DIR / "data/training/mnq_1m_730d_composite.csv"
DEFAULT_SIGNALS = ROOT_DIR / "data/research/scalp_idea_lab/mnq_scalp_idea_signals.csv"
DEFAULT_CANDIDATES = ROOT_DIR / "data/research/scalp_idea_lab/mnq_scalp_idea_candidates.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/scalp_idea_robustness"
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
        description="Rerank MNQ scalp idea-lab candidates by multi-scenario execution robustness."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--signals", type=Path, default=DEFAULT_SIGNALS)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--selection-mode", choices=("balanced", "robust_first"), default="balanced")
    parser.add_argument("--max-candidates", type=int, default=800)
    parser.add_argument("--per-motif", type=int, default=80)
    parser.add_argument("--min-all-trades", type=int, default=300)
    parser.add_argument("--min-validation-trades", type=int, default=80)
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--target-avg-net-pnl", type=float, default=0.0)
    parser.add_argument("--review-min-win-rate", type=float, default=0.58)
    parser.add_argument("--max-daily-floating-loss", type=float, default=300.0)
    parser.add_argument("--realized-daily-loss-limit", type=float, default=0.0)
    parser.add_argument("--max-trades-per-day", type=int, default=30)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No RTH sessions found in {args.data}")
    split_date = split_sessions_by_date(sessions, split_at=SPLIT_AT)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    signals = pd.read_csv(args.signals)
    candidates = pd.read_csv(args.candidates)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    selected = select_candidates(candidates, args.max_candidates, args.per_motif, mode=args.selection_mode)
    rows: list[dict[str, Any]] = []
    scenario_trades: dict[str, list[Trade]] = {}
    grouped_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for index, candidate in enumerate(selected, start=1):
        if index == 1 or index % 50 == 0:
            print(f"robust idea rerank {index}/{len(selected)}", flush=True)
        base_key = str(candidate.get("base_key", candidate.get("filter_key", index)))
        grouped = grouped_cache.get(base_key)
        if grouped is None:
            filtered = apply_base_filter(signals, candidate)
            grouped = group_signals(filtered)
            grouped_cache[base_key] = grouped
        scenario_metrics: dict[str, dict[str, Any]] = {}
        candidate_trades: dict[str, list[Trade]] = {}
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
            candidate_trades[scenario["name"]] = trades
            scenario_metrics[scenario["name"]] = scenario_row(scenario, trades, split_date, recent_start)
        row = combined_row(candidate, scenario_metrics, args)
        rows.append(row)
        if not scenario_trades or robust_sort_key(row) > robust_sort_key(rows[0]):
            scenario_trades = {
                f"{scenario_name}|{candidate['filter_key']}": trades
                for scenario_name, trades in candidate_trades.items()
            }

    rows.sort(key=robust_sort_key, reverse=True)
    candidates_path = args.out_dir / "mnq_scalp_idea_robustness_candidates.csv"
    write_rows(candidates_path, rows)

    trades_path = args.out_dir / "mnq_scalp_idea_robustness_top_trades.csv"
    if rows:
        top = rows[0]
        top_grouped = grouped_cache.get(str(top.get("base_key", top["filter_key"])))
        if top_grouped is None:
            top_grouped = group_signals(apply_base_filter(signals, top))
        scenario_trades = {}
        for scenario in SCENARIOS:
            scenario_trades[scenario["name"]] = backtest_execution_scenario(
                top_grouped,
                sessions,
                top,
                scenario,
                max_daily_floating_loss=args.max_daily_floating_loss,
                realized_daily_loss_limit=args.realized_daily_loss_limit,
                max_trades_per_day=args.max_trades_per_day,
            )
        write_stress_trades(trades_path, scenario_trades)

    summary = {
        "data": str(args.data),
        "signals": str(args.signals),
        "candidates": str(args.candidates),
        "sessions": len(sessions),
        "split_date": split_date,
        "selected_candidates": len(selected),
        "selection_mode": args.selection_mode,
        "evaluated_candidates": len(rows),
        "max_daily_floating_loss": args.max_daily_floating_loss,
        "realized_daily_loss_limit": args.realized_daily_loss_limit,
        "max_trades_per_day": args.max_trades_per_day,
        "round_trip_commission": ROUND_TRIP_COMMISSION,
        "target": {
            "min_all_trades": args.min_all_trades,
            "min_validation_trades": args.min_validation_trades,
            "target_win_rate": args.target_win_rate,
            "target_avg_net_pnl": args.target_avg_net_pnl,
            "review_min_win_rate": args.review_min_win_rate,
        },
        "formal_robust_passes": sum(1 for row in rows if row["formal_robust_pass"]),
        "review_robust_passes": sum(1 for row in rows if row["review_robust_pass"]),
        "delay_resilient_passes": sum(1 for row in rows if row["delay_resilient_pass"]),
        "full_conservative_formal_passes": sum(1 for row in rows if row["full_conservative_formal_pass"]),
        "full_conservative_positive_rows": sum(1 for row in rows if row["full_conservative_positive"]),
        "formal_robust_core_recent_positive": sum(
            1 for row in rows if row["formal_robust_pass"] and row["core_recent_positive"]
        ),
        "review_robust_core_recent_positive": sum(
            1 for row in rows if row["review_robust_pass"] and row["core_recent_positive"]
        ),
        "full_conservative_recent_positive": sum(
            1 for row in rows if row["full_conservative_recent_total_net_pnl"] > 0
        ),
        "two_tick_positive_rows": sum(1 for row in rows if row["two_tick_all_avg_net_pnl"] > 0),
        "no_same_bar_positive_rows": sum(1 for row in rows if row["no_same_bar_all_avg_net_pnl"] > 0),
        "top_candidates": rows[:20],
        "output_files": {
            "candidates": str(candidates_path),
            "top_trades": str(trades_path),
            "report": str(args.out_dir / "mnq_scalp_idea_robustness_report.md"),
        },
    }
    summary_path = args.out_dir / "mnq_scalp_idea_robustness_summary.json"
    summary_path.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n")
    write_report(args.out_dir / "mnq_scalp_idea_robustness_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def select_candidates(frame: pd.DataFrame, limit: int, per_motif: int, *, mode: str = "balanced") -> list[dict[str, Any]]:
    if mode == "robust_first":
        return select_robust_first_candidates(frame, limit, per_motif)
    return select_balanced_candidates(frame, limit, per_motif)


def select_balanced_candidates(frame: pd.DataFrame, limit: int, per_motif: int) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    selected: dict[str, dict[str, Any]] = {}

    def add_top(subset: pd.DataFrame, columns: list[str], *, n: int, ascending: bool = False) -> None:
        if subset.empty:
            return
        available = [column for column in columns if column in subset.columns]
        if not available:
            return
        for _, row in subset.sort_values(available, ascending=ascending).head(n).iterrows():
            selected.setdefault(str(row["filter_key"]), row.to_dict())

    liquid = frame[frame["stress_all_trades"] >= 150].copy()
    if liquid.empty:
        liquid = frame.copy()
    formal = liquid[liquid["stress_passes_target"] == True]  # noqa: E712
    positive = liquid[(liquid["stress_all_avg_net_pnl"] > 0) & (liquid["stress_validation_avg_net_pnl"] > 0)]
    high_avg = liquid[liquid["stress_all_trades"] >= 250]
    longer_hold = liquid[(liquid["max_hold_minutes"] >= 5) & (liquid["stress_all_trades"] >= 250)]

    add_top(formal, ["stress_recent_total_net_pnl", "stress_all_avg_net_pnl"], n=limit // 4 or 1)
    add_top(positive, ["stress_all_avg_net_pnl", "stress_validation_avg_net_pnl"], n=limit // 4 or 1)
    add_top(high_avg, ["target_stop_ratio", "stress_all_avg_net_pnl"], n=limit // 4 or 1)
    add_top(longer_hold, ["stress_validation_win_rate", "stress_all_avg_net_pnl"], n=limit // 4 or 1)
    add_top(liquid, ["stress_all_trades", "stress_all_avg_net_pnl"], n=limit // 4 or 1)

    if "motif" in liquid.columns:
        for _, motif_frame in liquid.groupby("motif"):
            add_top(
                motif_frame,
                ["stress_all_avg_net_pnl", "stress_validation_avg_net_pnl", "stress_all_win_rate"],
                n=per_motif,
            )
            add_top(
                motif_frame,
                ["stress_all_win_rate", "stress_all_avg_net_pnl"],
                n=max(10, per_motif // 2),
            )

    return list(selected.values())[:limit]


def select_robust_first_candidates(frame: pd.DataFrame, limit: int, per_motif: int) -> list[dict[str, Any]]:
    if frame.empty:
        return []
    selected: dict[str, dict[str, Any]] = {}
    work = frame.copy()
    numeric_columns = [
        "stress_all_trades",
        "stress_all_win_rate",
        "stress_all_avg_net_pnl",
        "stress_all_profit_factor",
        "stress_validation_trades",
        "stress_validation_win_rate",
        "stress_validation_avg_net_pnl",
        "stress_recent_total_net_pnl",
        "stress_max_day_contribution",
        "target_stop_ratio",
        "max_hold_minutes",
    ]
    for column in numeric_columns:
        if column in work.columns:
            work[column] = pd.to_numeric(work[column], errors="coerce")

    liquid = work[work["stress_all_trades"] >= 150].copy()
    if liquid.empty:
        liquid = work.copy()

    liquid["_robust_proxy_score"] = (
        percentile_rank(liquid, "stress_all_avg_net_pnl", weight=3.0)
        + percentile_rank(liquid, "stress_validation_avg_net_pnl", weight=2.2)
        + percentile_rank(liquid, "stress_recent_total_net_pnl", weight=1.6)
        + percentile_rank(liquid, "stress_all_profit_factor", weight=1.2)
        + percentile_rank(liquid, "target_stop_ratio", weight=1.2)
        + percentile_rank(liquid, "stress_all_trades", weight=0.7)
        + percentile_rank(liquid, "stress_all_win_rate", weight=0.7)
        + percentile_rank(liquid, "stress_validation_win_rate", weight=0.7)
        + percentile_rank(liquid, "stress_max_day_contribution", weight=1.2, ascending=False)
    )

    def add_top(subset: pd.DataFrame, columns: list[str], *, n: int, ascending: bool = False) -> None:
        if subset.empty or n <= 0:
            return
        available = [column for column in columns if column in subset.columns]
        if not available:
            return
        for _, row in subset.sort_values(available, ascending=ascending).head(n).iterrows():
            selected.setdefault(str(row["filter_key"]), row.to_dict())

    formal = liquid[liquid["stress_passes_target"] == True]  # noqa: E712
    positive_core = liquid[
        (liquid["stress_all_avg_net_pnl"] > 0)
        & (liquid["stress_validation_avg_net_pnl"] > 0)
        & (liquid["stress_recent_total_net_pnl"] > 0)
        & (liquid["stress_all_trades"] >= 250)
    ]
    robust_positive = liquid[
        (liquid["stress_all_avg_net_pnl"] > -2.0)
        & (liquid["stress_validation_avg_net_pnl"] > 0)
        & (liquid["stress_recent_total_net_pnl"] > 0)
        & (liquid["target_stop_ratio"] >= 0.75)
        & (liquid["stress_all_trades"] >= 250)
    ]
    low_concentration = liquid[
        (liquid["stress_validation_avg_net_pnl"] > 0)
        & (liquid["stress_max_day_contribution"] <= 0.35)
        & (liquid["stress_all_trades"] >= 250)
    ]
    higher_ratio = liquid[
        (liquid["target_stop_ratio"] >= 0.75)
        & (liquid["stress_validation_avg_net_pnl"] > 0)
        & (liquid["stress_all_trades"] >= 250)
    ]
    longer_hold = liquid[
        (liquid["max_hold_minutes"] >= 5)
        & (liquid["stress_validation_avg_net_pnl"] > 0)
        & (liquid["stress_all_trades"] >= 250)
    ]

    add_top(positive_core, ["_robust_proxy_score", "stress_all_avg_net_pnl"], n=max(25, limit // 8))
    add_top(robust_positive, ["_robust_proxy_score", "stress_validation_avg_net_pnl"], n=max(50, limit // 5))
    add_top(low_concentration, ["_robust_proxy_score", "stress_all_avg_net_pnl"], n=max(25, limit // 10))
    add_top(higher_ratio, ["_robust_proxy_score", "target_stop_ratio"], n=max(75, limit // 5))
    add_top(longer_hold, ["_robust_proxy_score", "stress_validation_avg_net_pnl"], n=max(50, limit // 8))
    add_top(formal, ["_robust_proxy_score", "stress_recent_total_net_pnl"], n=max(20, limit // 12))
    add_top(liquid, ["_robust_proxy_score", "stress_validation_avg_net_pnl"], n=max(100, limit // 4))

    if "base_key" in liquid.columns:
        base_diverse = liquid.sort_values(
            ["_robust_proxy_score", "stress_validation_avg_net_pnl", "stress_recent_total_net_pnl"],
            ascending=False,
        ).groupby("base_key", as_index=False).head(2)
        add_top(base_diverse, ["_robust_proxy_score", "stress_all_avg_net_pnl"], n=max(100, limit // 3))

    if "motif" in liquid.columns:
        for _, motif_frame in liquid.groupby("motif"):
            add_top(
                motif_frame,
                ["_robust_proxy_score", "stress_validation_avg_net_pnl", "stress_all_avg_net_pnl"],
                n=per_motif,
            )
            add_top(
                motif_frame[
                    (motif_frame["target_stop_ratio"] >= 0.75)
                    & (motif_frame["stress_validation_avg_net_pnl"] > 0)
                ],
                ["_robust_proxy_score", "target_stop_ratio"],
                n=max(10, per_motif // 2),
            )
            add_top(
                motif_frame[motif_frame["stress_recent_total_net_pnl"] > 0],
                ["_robust_proxy_score", "stress_recent_total_net_pnl"],
                n=max(10, per_motif // 2),
            )

    return list(selected.values())[:limit]


def percentile_rank(frame: pd.DataFrame, column: str, *, weight: float, ascending: bool = True) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(0.0, index=frame.index)
    values = pd.to_numeric(frame[column], errors="coerce")
    ranked = values.rank(pct=True, ascending=ascending)
    return ranked.fillna(0.0) * weight


def combined_row(
    candidate: dict[str, Any],
    metrics: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    row = {name: to_native(value) for name, value in candidate.items()}
    scenario_passes = {}
    avg_values = []
    win_values = []
    validation_avg_values = []
    validation_win_values = []
    for name, scenario_metrics in metrics.items():
        prefix_metrics(row, name, scenario_metrics)
        scenario_passes[name] = passes_targets(scenario_metrics, args)
        avg_values.append(float(scenario_metrics["all_avg_net_pnl"]))
        win_values.append(float(scenario_metrics["all_win_rate"]))
        validation_avg_values.append(float(scenario_metrics["validation_avg_net_pnl"]))
        validation_win_values.append(float(scenario_metrics["validation_win_rate"]))

    robust_names = ("one_tick", "no_same_bar", "two_tick")
    delay_names = ("one_tick", "no_same_bar", "delay_1bar_1tick")
    conservative_names = ("one_tick", "no_same_bar", "two_tick", "delay_1bar_1tick")
    row["formal_robust_pass"] = all(scenario_passes[name] for name in robust_names)
    row["delay_resilient_pass"] = all(scenario_passes[name] for name in delay_names)
    row["full_conservative_formal_pass"] = scenario_passes["full_conservative"]
    row["review_robust_pass"] = review_pass(metrics, args)
    row["min_core_avg_net_pnl"] = round(min(float(metrics[name]["all_avg_net_pnl"]) for name in conservative_names), 4)
    row["min_core_win_rate"] = round(min(float(metrics[name]["all_win_rate"]) for name in conservative_names), 4)
    row["min_core_validation_avg_net_pnl"] = round(
        min(float(metrics[name]["validation_avg_net_pnl"]) for name in conservative_names),
        4,
    )
    row["min_core_validation_win_rate"] = round(
        min(float(metrics[name]["validation_win_rate"]) for name in conservative_names),
        4,
    )
    row["min_all_scenario_avg_net_pnl"] = round(min(avg_values), 4)
    row["min_all_scenario_win_rate"] = round(min(win_values), 4)
    row["min_all_scenario_validation_avg_net_pnl"] = round(min(validation_avg_values), 4)
    row["min_all_scenario_validation_win_rate"] = round(min(validation_win_values), 4)
    row["min_core_recent_total_net_pnl"] = round(
        min(float(metrics[name]["recent_total_net_pnl"]) for name in ("one_tick", "no_same_bar", "two_tick")),
        4,
    )
    row["core_recent_positive"] = row["min_core_recent_total_net_pnl"] > 0
    row["full_conservative_positive"] = (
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
        and float(metrics["all_avg_net_pnl"]) >= args.target_avg_net_pnl
        and float(metrics["validation_avg_net_pnl"]) >= args.target_avg_net_pnl
    )


def review_pass(metrics: dict[str, dict[str, Any]], args: argparse.Namespace) -> bool:
    core_names = ("one_tick", "no_same_bar", "two_tick")
    for name in core_names:
        row = metrics[name]
        if int(row["all_trades"]) < args.min_all_trades:
            return False
        if int(row["validation_trades"]) < args.min_validation_trades:
            return False
        if float(row["all_win_rate"]) < args.review_min_win_rate:
            return False
        if float(row["validation_win_rate"]) < args.review_min_win_rate:
            return False
        if float(row["all_avg_net_pnl"]) <= 0:
            return False
        if float(row["validation_avg_net_pnl"]) <= 0:
            return False
    return True


def robust_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("formal_robust_pass", False),
        row.get("delay_resilient_pass", False),
        row.get("review_robust_pass", False),
        row.get("full_conservative_formal_pass", False),
        row.get("scenario_pass_count", 0),
        row.get("min_core_avg_net_pnl", -999999.0),
        row.get("min_core_validation_avg_net_pnl", -999999.0),
        row.get("min_core_win_rate", 0.0),
        row.get("one_tick_recent_total_net_pnl", -999999.0),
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
    recent_top = best_recent_core_candidate(rows)
    lines = [
        "# MNQ Scalp Idea Robustness Rerank Report",
        "",
        "## Conclusion",
        "",
        conclusion(summary, top),
        "",
        "This rerank starts from the expanded idea-lab candidate set, then replays each selected candidate under baseline, one-tick, no-same-bar, two-tick, one-bar-delay plus one tick, and full-conservative execution assumptions.",
        "",
        "## Summary",
        "",
        f"- Selection mode: {summary['selection_mode']}",
        f"- Selected candidates: {summary['selected_candidates']}",
        f"- Evaluated candidates: {summary['evaluated_candidates']}",
        f"- Path controls: max trades/day={summary['max_trades_per_day']}, realized daily loss limit=${summary['realized_daily_loss_limit']:g}, floating loss cap=${summary['max_daily_floating_loss']:g}",
        f"- Formal robust passes, requiring one-tick, no-same-bar, and two-tick formal 60% passes: {summary['formal_robust_passes']}",
        f"- Review robust passes, requiring one-tick/no-same-bar/two-tick positive expectancy and {summary['target']['review_min_win_rate']:.0%}+ win: {summary['review_robust_passes']}",
        f"- Delay-resilient formal passes, requiring one-tick, no-same-bar, and one-bar-delay plus one tick: {summary['delay_resilient_passes']}",
        f"- Full-conservative formal passes: {summary['full_conservative_formal_passes']}",
        f"- Full-conservative positive all/validation/recent rows: {summary['full_conservative_positive_rows']}",
        f"- Formal robust passes with positive one-tick/no-same-bar/two-tick recent PnL: {summary['formal_robust_core_recent_positive']}",
        f"- Review robust passes with positive one-tick/no-same-bar/two-tick recent PnL: {summary['review_robust_core_recent_positive']}",
        f"- Rows with positive full-conservative recent PnL: {summary['full_conservative_recent_positive']}",
        f"- Two-tick positive rows: {summary['two_tick_positive_rows']}",
        f"- No-same-bar positive rows: {summary['no_same_bar_positive_rows']}",
        "",
        "## Top Full-Sample Candidate",
        "",
        format_top(top),
        "",
        "## Best Recent-Core Positive Candidate",
        "",
        format_top(recent_top),
        "",
        "## Top 12 Near Misses",
        "",
    ]
    for index, row in enumerate(rows[:12], start=1):
        lines.append(format_candidate(index, row))
    lines.extend(
        [
            "",
            "## Risk Interpretation",
            "",
            "This is not a pricing problem; it is a manufacturing problem. A candidate that only survives the one-tick case but loses under no-same-bar or two-tick stress is still a path artifact, not a tradable scalp.",
            "",
            "What can break: same-minute target fills, queue priority after the signal bar, delayed entry after the move is already gone, and clustered signals that hit the daily loss barrier. Where hidden convexity lives: every bracket is a stopping-time rule, so small changes in fill path can flip the measured edge.",
            "",
            "## Artifacts",
            "",
            f"- Candidates: `{summary['output_files']['candidates']}`",
            f"- Top scenario trades: `{summary['output_files']['top_trades']}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def conclusion(summary: dict[str, Any], top: dict[str, Any] | None) -> str:
    if summary["formal_robust_passes"] > 0:
        if summary["delay_resilient_passes"] == 0 and summary["full_conservative_formal_passes"] == 0:
            return (
                "A nominal formal robust scalp exists, but no selected candidate survives one-bar-delay "
                "or full-conservative formal replay; this is still a research set, not a deployable scalp."
            )
        if summary["formal_robust_core_recent_positive"] > 0:
            return (
                "Formal robust scalp candidates exist, but recent execution behavior is the binding "
                "risk; only a small subset keeps positive recent PnL across one-tick, no-same-bar, "
                "and two-tick stress."
            )
        return (
            "At least one scalp idea survives one-tick, no-same-bar, and two-tick formal gates; "
            "it is now worth visual and execution-quality review."
        )
    if summary["review_robust_passes"] > 0:
        return (
            "No candidate clears all formal robust gates, but at least one remains positive under "
            "one-tick, no-same-bar, and two-tick stress; treat it as a near-miss review lead."
        )
    if not top:
        return "No candidates were evaluated."
    return (
        "No selected scalp idea survives the robust execution gate. The best near miss still loses "
        "under at least one core execution scenario."
    )


def best_recent_core_candidate(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [
        row
        for row in rows
        if row["core_recent_positive"] and (row["formal_robust_pass"] or row["review_robust_pass"])
    ]
    if not eligible:
        eligible = [row for row in rows if row["core_recent_positive"]]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["formal_robust_pass"],
            row["review_robust_pass"],
            row["full_conservative_formal_pass"],
            row["min_core_avg_net_pnl"],
            row["min_core_recent_total_net_pnl"],
            row["one_tick_recent_total_net_pnl"],
        ),
    )


def format_top(row: dict[str, Any] | None) -> str:
    if not row:
        return "- None"
    return "\n".join(
        [
            f"- Filter: `{row['filter_key']}`",
            f"- Robust flags: formal={row['formal_robust_pass']}, review={row['review_robust_pass']}, delay={row['delay_resilient_pass']}, full_conservative={row['full_conservative_formal_pass']}, core_recent_positive={row['core_recent_positive']}",
            f"- One tick: {scenario_text(row, 'one_tick')}",
            f"- No same-bar: {scenario_text(row, 'no_same_bar')}",
            f"- Two tick: {scenario_text(row, 'two_tick')}",
            f"- Delay 1bar + 1tick: {scenario_text(row, 'delay_1bar_1tick')}",
            f"- Full conservative: {scenario_text(row, 'full_conservative')}",
        ]
    )


def format_candidate(index: int, row: dict[str, Any]) -> str:
    return (
        f"- {index}. `{row['filter_key']}` | robust={row['formal_robust_pass']} "
        f"review={row['review_robust_pass']} | min_core_avg=${row['min_core_avg_net_pnl']:.2f} "
        f"min_core_win={row['min_core_win_rate']:.2%} | one_tick={scenario_text(row, 'one_tick')} | "
        f"no_same_bar={scenario_text(row, 'no_same_bar')} | two_tick={scenario_text(row, 'two_tick')}"
    )


def scenario_text(row: dict[str, Any], prefix: str) -> str:
    return (
        f"{int(row[f'{prefix}_all_trades'])} trades, "
        f"{float(row[f'{prefix}_all_win_rate']):.2%} win, "
        f"${float(row[f'{prefix}_all_avg_net_pnl']):.2f} avg, "
        f"valid {int(row[f'{prefix}_validation_trades'])}/"
        f"{float(row[f'{prefix}_validation_win_rate']):.2%}/"
        f"${float(row[f'{prefix}_validation_avg_net_pnl']):.2f}"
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
