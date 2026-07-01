from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_tqqq_low005_fragility import (  # noqa: E402
    bootstrap_days,
    bootstrap_row,
    bootstrap_trades,
    concentration_metrics,
    daily_frame,
    leave_one_day,
    load_trades,
    max_drawdown,
    queue_breakpoints,
    read_json,
    scope_metrics,
    to_native,
)


DEFAULT_TRADES = (
    ROOT_DIR
    / "data/research/tqqq_fastres_action_policy_extveto_beta_resid_keepabove_q010_q027_grid_fill_stress_20260628_v1"
    / "fill5c_part0_1pct_minfill0_25_exitadv5c_trades.csv"
)
DEFAULT_STRESS_SUMMARY = (
    ROOT_DIR
    / "data/research/tqqq_fastres_action_policy_extveto_beta_resid_keepabove_q010_q027_grid_fill_stress_20260628_v1"
    / "limit_fill_manufacturing_summary.json"
)
DEFAULT_OUT_DIR = ROOT_DIR / "data/research/tqqq_fastres_action_policy_beta_resid_q027_fragility_audit_20260628_v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generic fragility audit for a TQQQ trade CSV.")
    parser.add_argument("--trades", type=Path, default=DEFAULT_TRADES)
    parser.add_argument("--stress-summary", type=Path, default=DEFAULT_STRESS_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--strategy-label", default="tqqq_fastres_action_policy_beta_resid_q027_hard_partial")
    parser.add_argument("--split-date", default="")
    parser.add_argument("--recent-start", default="")
    parser.add_argument("--target-win-rate", type=float, default=0.60)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260628)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stress_summary = read_json(args.stress_summary) if args.stress_summary.exists() else {}
    split_date = args.split_date or str(stress_summary.get("split_date", ""))
    recent_start = args.recent_start or str(stress_summary.get("recent_start", ""))
    if not split_date or not recent_start:
        raise RuntimeError("split_date and recent_start must be supplied or present in --stress-summary.")

    trades = load_trades(args.trades)
    validation = trades[trades["session_date"] >= split_date].copy()
    recent = trades[trades["session_date"] >= recent_start].copy()
    if validation.empty:
        raise RuntimeError(f"No validation trades after split_date={split_date}.")

    validation_daily = daily_frame(validation)
    rng = np.random.default_rng(int(args.seed))
    trade_boot = bootstrap_trades(validation, args, rng)
    day_boot = bootstrap_days(validation_daily, args, rng)
    leave_one = leave_one_day(validation_daily, args)
    concentration = concentration_metrics(validation, validation_daily, args)
    queue = queue_breakpoints(stress_summary)

    daily_csv = args.out_dir / "validation_daily_pnl.csv"
    leave_one_csv = args.out_dir / "leave_one_day_fragility.csv"
    bootstrap_csv = args.out_dir / "bootstrap_summary.csv"
    summary_json = args.out_dir / "fragility_audit_summary.json"
    report_path = args.out_dir / "fragility_audit_report.md"

    validation_daily.to_csv(daily_csv, index=False)
    leave_one.to_csv(leave_one_csv, index=False)
    pd.DataFrame([trade_boot, day_boot]).to_csv(bootstrap_csv, index=False)

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "strategy_label": args.strategy_label,
        "trades": str(args.trades),
        "stress_summary": str(args.stress_summary),
        "split_date": split_date,
        "recent_start": recent_start,
        "target_win_rate": float(args.target_win_rate),
        "min_validation_trades": int(args.min_validation_trades),
        "iterations": int(args.iterations),
        "seed": int(args.seed),
        "metrics": {
            "all": scope_metrics(trades),
            "validation": scope_metrics(validation),
            "recent": scope_metrics(recent),
        },
        "bootstrap": {
            "trade_resample": trade_boot,
            "day_resample": day_boot,
        },
        "concentration": concentration,
        "queue_breakpoints": queue,
        "audit": {
            "uses_existing_stress_trades": True,
            "no_retraining_or_reselection": True,
            "bootstrap_resamples_validation_only": True,
            "day_bootstrap_preserves_intraday_clustering": True,
            "overall_no_future_function_added": True,
        },
        "outputs": {
            "daily_csv": str(daily_csv),
            "leave_one_csv": str(leave_one_csv),
            "bootstrap_csv": str(bootstrap_csv),
            "summary_json": str(summary_json),
            "report": str(report_path),
        },
    }
    summary_json.write_text(json.dumps(to_native(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(report_path, summary, leave_one)
    print(json.dumps(to_native(summary), indent=2, sort_keys=True))
    return 0


def write_report(path: Path, summary: dict[str, Any], leave_one: pd.DataFrame) -> None:
    validation = summary["metrics"]["validation"]
    recent = summary["metrics"]["recent"]
    trade_boot = summary["bootstrap"]["trade_resample"]
    day_boot = summary["bootstrap"]["day_resample"]
    concentration = summary["concentration"]
    queue = summary.get("queue_breakpoints", {})
    lines = [
        f"# {summary['strategy_label']} Fragility Audit",
        "",
        "## Conclusion",
        "",
        "- This audit uses the existing stressed trade file only; it does not retrain or reselect trades.",
        "- The key question is whether the validation pass survives resampling, leave-one-day removal, and concentration checks.",
        "",
        "## Validation Baseline",
        "",
        f"- trades: {validation['trades']}",
        f"- days: {validation['days']}",
        f"- win rate: {validation['win_rate']:.1%}",
        f"- net PnL: ${validation['total_net_pnl']:,.2f}",
        f"- max drawdown: ${validation['max_drawdown']:,.2f}",
        f"- worst day: ${validation['worst_day']:,.2f}",
        f"- profit factor: {validation['profit_factor']:.2f}" if validation["profit_factor"] else "- profit factor: n/a",
        "",
        "## Recent",
        "",
        f"- trades: {recent['trades']}",
        f"- win rate: {recent['win_rate']:.1%}",
        f"- net PnL: ${recent['total_net_pnl']:,.2f}",
        "",
        "## Bootstrap",
        "",
        "| method | win p05 | win p50 | win p95 | net p05 | net p50 | net p95 | prob win>=60 | prob net>0 | prob full pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        bootstrap_row(trade_boot),
        bootstrap_row(day_boot),
        "",
        "## Concentration",
        "",
        f"- top 1 day contribution: ${concentration['top_1_day_net_pnl']:,.2f} ({concentration['top_1_day_pct_of_total']:.1%} of validation net)",
        f"- top 3 day contribution: ${concentration['top_3_day_net_pnl']:,.2f} ({concentration['top_3_day_pct_of_total']:.1%} of validation net)",
        f"- top 1 trade contribution: ${concentration['top_1_trade_net_pnl']:,.2f} ({concentration['top_1_trade_pct_of_total']:.1%} of validation net)",
        f"- top 5 trade contribution: ${concentration['top_5_trade_net_pnl']:,.2f} ({concentration['top_5_trade_pct_of_total']:.1%} of validation net)",
        f"- leave-one-day failures: {concentration['leave_one_day_failures']}",
        f"- top winning days to break gate: {concentration['top_winning_days_to_break'].get('removed_count')}",
        f"- top winning trades to break gate: {concentration['top_winning_trades_to_break'].get('removed_count')}",
        "",
        "## Queue Boundary Snapshot",
        "",
    ]
    first_fill_fail = queue.get("first_failed_fill_depth", {})
    first_exit_fail = queue.get("first_failed_exit_adverse", {})
    first_participation_fail = queue.get("first_failed_participation", {})
    if first_fill_fail or first_exit_fail or first_participation_fail:
        lines.extend(
            [
                f"- first failed fill depth: {first_fill_fail.get('fill_through_cents', '')}c, validation win {float(first_fill_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_fill_fail.get('validation_trades', 0))}",
                f"- first failed exit adverse: {first_exit_fail.get('exit_adverse_cents', '')}c, validation win {float(first_exit_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_exit_fail.get('validation_trades', 0))}",
                f"- first failed participation cap: {float(first_participation_fail.get('entry_participation_pct', 0.0)):.2f}%, validation win {float(first_participation_fail.get('validation_win_rate', 0.0)):.1%}, trades {int(first_participation_fail.get('validation_trades', 0))}",
            ]
        )
    else:
        lines.append("- No queue frontier rows were present in the supplied stress summary.")
    lines.extend(
        [
            "",
            "## Worst Leave-One-Day Rows",
            "",
            "| removed day | removed net | remaining trades | remaining win | remaining net | remaining DD | pass |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for _, row in leave_one.head(10).iterrows():
        lines.append(
            f"| {row['removed_session_date']} | ${float(row['removed_net_pnl']):,.2f} | "
            f"{int(row['remaining_trades'])} | {float(row['remaining_win_rate']):.1%} | "
            f"${float(row['remaining_net_pnl']):,.2f} | ${float(row['remaining_max_drawdown']):,.2f} | "
            f"{bool(row['pass_after_removal'])} |"
        )
    lines.extend(["", "## Files", ""])
    for label, file_path in summary["outputs"].items():
        lines.append(f"- {label}: `{file_path}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
