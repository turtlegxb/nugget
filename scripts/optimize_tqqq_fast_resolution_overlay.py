from __future__ import annotations

import argparse
import json
import re
import sys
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

from nugget.strategy_research import load_rth_sessions  # noqa: E402
from mine_tqqq_quota_regime_ml import apply_gates  # noqa: E402
from mine_tqqq_scalps import to_native, validation_split_date, write_rows, write_trades  # noqa: E402
from optimize_tqqq_candidate_time_exit import (  # noqa: E402
    OverlaySpec,
    backtest_overlay,
    flatten_metrics,
    group_signal_records,
    parse_gates,
    pass_flags,
    read_trades,
    sort_key,
    summarize,
)


DEFAULT_DATA = ROOT_DIR / "data/training/tqqq_1m_730d_polygon.csv"
DEFAULT_FAST_DIR = ROOT_DIR / "data/research/tqqq_time_exit_reduction/fast_resolution_ml_long_hold_v1"
DEFAULT_BASELINE = ROOT_DIR / "data/research/tqqq_metric_reprobe/rerun_highval_no_recent_loss_trades.csv"
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_time_exit_reduction/fast_resolution_overlay"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Optimize true exits for a fast-resolution TQQQ candidate against the original baseline."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--fast-dir", type=Path, default=DEFAULT_FAST_DIR)
    parser.add_argument("--candidate-strategy-key", default="")
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--baseline-trades", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--initial-capital", type=float, default=20000.0)
    parser.add_argument("--commission-per-share-side", type=float, default=0.03)
    parser.add_argument("--daily-loss-limit", type=float, default=490.0)
    parser.add_argument("--max-trades-per-day", type=int, default=20)
    parser.add_argument("--max-time-exit-pct", type=float, default=0.20)
    parser.add_argument("--progress-every", type=int, default=5000)
    args = parser.parse_args(argv)

    sessions = load_rth_sessions(args.data)
    if not sessions:
        raise RuntimeError(f"No sessions in {args.data}")
    split_date = validation_split_date(sessions)
    recent_start = date.fromisoformat(max(sessions)) - timedelta(days=30)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    candidates = pd.read_csv(args.fast_dir / "candidates.csv")
    candidate = choose_candidate(candidates, args)
    selected = pd.read_csv(args.fast_dir / "selected_signals.csv")
    bracket = bracket_name(candidate)
    selection = selection_name(candidate)
    selected = selected[(selected["bracket"].eq(bracket)) & (selected["selection"].eq(selection))].copy()
    gates = parse_gates(str(candidate["gate_spec"]))
    filtered = apply_gates(selected, tuple(gates)).copy()
    filtered = filtered.sort_values(["session_date", "entry_index"]).reset_index(drop=True)
    filtered["motif"] = "fast_resolution_overlay"
    filtered["variant"] = selection
    grouped = group_signal_records(filtered)

    baseline = summarize(read_trades(args.baseline_trades), split_date, recent_start)
    specs = build_specs()
    rows: list[dict[str, Any]] = []
    best_trades = []
    best_row: dict[str, Any] | None = None
    best_goal_trades = []
    best_goal_row: dict[str, Any] | None = None
    label = compact_label(candidate)

    for index, spec in enumerate(specs, start=1):
        if index == 1 or (args.progress_every and index % args.progress_every == 0):
            print(f"fast overlay {index}/{len(specs)} {spec.key}", flush=True)
        trades = backtest_overlay(
            grouped,
            sessions,
            spec,
            candidate_label=label,
            initial_capital=args.initial_capital,
            commission_side=args.commission_per_share_side,
            daily_loss_limit=args.daily_loss_limit,
            max_trades_per_day=args.max_trades_per_day,
        )
        metrics = summarize(trades, split_date, recent_start)
        row = {
            "source_strategy_key": candidate["strategy_key"],
            "source_bracket": bracket,
            "source_selection": selection,
            "source_gate": candidate["gate_spec"],
            "signals_after_gate": len(filtered),
            "spec_key": spec.key,
            **spec.__dict__,
            **flatten_metrics(metrics),
        }
        row.update(pass_flags(row, baseline, args.max_time_exit_pct))
        rows.append(row)
        if best_row is None or sort_key(row) > sort_key(best_row):
            best_row = row
            best_trades = trades
        if row["goal_pass"] and (best_goal_row is None or goal_sort_key(row) > goal_sort_key(best_goal_row)):
            best_goal_row = row
            best_goal_trades = trades

    rows.sort(key=sort_key, reverse=True)
    pd.DataFrame(rows).to_csv(args.out_dir / "overlay_grid.csv", index=False)
    if best_trades:
        write_trades(args.out_dir / "overlay_best_trades.csv", best_trades)
    if best_goal_trades:
        write_trades(args.out_dir / "overlay_goal_trades.csv", best_goal_trades)

    summary = {
        "data": str(args.data),
        "fast_dir": str(args.fast_dir),
        "candidate": to_native(candidate.to_dict()),
        "bracket": bracket,
        "selection": selection,
        "gate": str(candidate["gate_spec"]),
        "signals_after_gate": len(filtered),
        "split_date": split_date,
        "recent_start": recent_start.isoformat(),
        "baseline": baseline,
        "tested_specs": len(rows),
        "pass_baseline_specs": sum(1 for row in rows if row["pass_baseline"]),
        "goal_specs": sum(1 for row in rows if row["goal_pass"]),
        "best_row": best_row,
        "best_goal_row": best_goal_row,
        "outputs": {
            "grid": str(args.out_dir / "overlay_grid.csv"),
            "best_trades": str(args.out_dir / "overlay_best_trades.csv"),
            "goal_trades": str(args.out_dir / "overlay_goal_trades.csv"),
            "report": str(args.out_dir / "overlay_report.md"),
        },
    }
    (args.out_dir / "overlay_summary.json").write_text(
        json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_report(args.out_dir / "overlay_report.md", summary, rows)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def choose_candidate(candidates: pd.DataFrame, args: argparse.Namespace) -> pd.Series:
    if args.candidate_strategy_key:
        matches = candidates[candidates["strategy_key"].eq(args.candidate_strategy_key)]
        if matches.empty:
            raise RuntimeError(f"No candidate strategy key {args.candidate_strategy_key}")
        return matches.iloc[0]
    ordered = candidates.sort_values(["pass_metric_count", "all_total_net_pnl"], ascending=[False, False])
    if args.candidate_rank < 1 or args.candidate_rank > len(ordered):
        raise RuntimeError(f"candidate-rank out of range: {args.candidate_rank}")
    return ordered.iloc[args.candidate_rank - 1]


def bracket_name(candidate: pd.Series) -> str:
    return (
        f"t{float(candidate['target_per_share']):.2f}_"
        f"s{float(candidate['stop_per_share']):.2f}_"
        f"h{int(candidate['max_hold_minutes'])}"
    )


def selection_name(candidate: pd.Series) -> str:
    text = str(candidate["filter_spec"])
    match = re.match(r"^(top\d+_floor\d+\.\d+)_", text)
    if not match:
        raise RuntimeError(f"Cannot parse selection from filter_spec {text}")
    return match.group(1)


def compact_label(candidate: pd.Series) -> str:
    return (
        f"fastres_{candidate['side']}_"
        f"t{float(candidate['target_per_share']):.2f}_"
        f"s{float(candidate['stop_per_share']):.2f}_"
        f"h{int(candidate['max_hold_minutes'])}_"
        f"{selection_name(candidate)}"
    )


def build_specs() -> list[OverlaySpec]:
    specs: list[OverlaySpec] = []
    targets = (0.60, 0.80, 1.00)
    stops = (0.25, 0.30, 0.35)
    holds = (34, 45, 55, 70)
    trail_configs = [(999.0, 999.0, 999, 0.0)]
    for trigger, distance, age, lock in product(
        (0.30, 0.45, 0.60),
        (0.15, 0.25, 0.35),
        (13, 21),
        (0.0, 0.10),
    ):
        if lock <= trigger:
            trail_configs.append((trigger, distance, age, lock))
    profit_configs = (
        (0, 999.0),
        (21, 0.10),
        (21, 0.20),
        (30, 0.10),
        (30, 0.25),
        (40, 0.20),
    )
    stall_configs = (
        (0, 999.0, 999.0),
        (21, 0.00, 0.25),
        (30, 0.05, 0.35),
        (40, 0.10, 0.45),
    )
    for target, stop, hold, trail, profit, stall in product(
        targets, stops, holds, trail_configs, profit_configs, stall_configs
    ):
        trigger, distance, trail_age, lock = trail
        profit_age, profit_min = profit
        stall_age, stall_gross, stall_mfe = stall
        specs.append(
            OverlaySpec(
                target=target,
                stop=stop,
                max_hold=hold,
                trail_trigger=trigger,
                trail_distance=distance,
                trail_min_age=trail_age,
                trail_lock=lock,
                profit_age=profit_age,
                profit_min_gross=profit_min,
                stall_age=stall_age,
                stall_max_gross=stall_gross,
                stall_max_mfe=stall_mfe,
            )
        )
    return specs


def goal_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["all_total_net_pnl"],
        row["validation_total_net_pnl"],
        row["recent_total_net_pnl"],
        -row["all_time_exit_pct"],
    )


def write_report(path: Path, summary: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# TQQQ Fast-Resolution Exit Overlay",
        "",
        "## Summary",
        "",
        f"- source candidate: `{summary['candidate']['strategy_key']}`",
        f"- selection: `{summary['selection']}`; bracket: `{summary['bracket']}`; gate: `{summary['gate']}`",
        f"- signals after gate: {summary['signals_after_gate']}",
        f"- tested specs: {summary['tested_specs']}",
        f"- pass-baseline specs: {summary['pass_baseline_specs']}",
        f"- goal specs: {summary['goal_specs']}",
        "",
        "## Top Rows",
        "",
    ]
    if rows:
        lines.append("| rank | goal | pass | all time | all trades | all win | all payoff | all net | valid win | valid net | recent win | recent net | spec |")
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for index, row in enumerate(rows[:20], start=1):
            lines.append(
                f"| {index} | {row['goal_pass']} | {row['pass_baseline']} | "
                f"{row['all_time_exit_pct']:.2%} | {row['all_trades']} | "
                f"{row['all_win_rate']:.2%} | {row['all_payoff_ratio']:.3f} | "
                f"${row['all_total_net_pnl']:,.2f} | {row['validation_win_rate']:.2%} | "
                f"${row['validation_total_net_pnl']:,.2f} | {row['recent_win_rate']:.2%} | "
                f"${row['recent_total_net_pnl']:,.2f} | `{row['spec_key']}` |"
            )
    else:
        lines.append("No specs evaluated.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
